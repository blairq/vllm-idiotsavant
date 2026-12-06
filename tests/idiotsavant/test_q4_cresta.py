# SPDX-License-Identifier: Apache-2.0
"""Las medidas de la fase 0 de Qwen4: cresta, ruteo y candidatos de tap.

``medir_cresta.py``, ``ruteo.py`` y ``taps.py`` (en tools/idiotsavant/qwen4_looped)
son observadores de la referencia capa por capa. Garantiza:

- la Hadamard rapida es la matriz de ``verificar_rotacion.py`` y ``rotar`` es su
  ``R^T x`` (misma semilla); cresta y curtosis dan lo sabido en vectores armados a mano
  (un canal masivo: sqrt(d) sin rotar y 1 rotado);
- ``cresta.tsv`` del modelo chico: las familias de cada capa, las filas de cada una
  (tokens; en ``down_proj``, token por experto), y la cresta y el maximo que salen de
  mirar las mismas entradas en el modelo entero de transformers;
- expertos distintos en R posiciones seguidas y tokens por experto: casos con
  respuesta conocida, fuerza bruta, y los del router del modelo entero;
- los ``taps_<i>.safetensors`` cumplen el contrato (``tokens``, ``siguiente`` y
  ``tap.<candidato>`` float16 [n, capas, oculto]) y cada candidato es el tensor del
  modelo entero que dice ser; con loop, el de la ultima pasada.

Todo con el modelo chico de ``test_q4_referencia.py``; nada con pesos reales.

    python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_q4_cresta.py
"""

import importlib.util
import math
import pathlib
import sys
import types

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_AQUI = pathlib.Path(__file__).resolve().parent


def _prueba(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, _AQUI / f"test_{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base = _prueba("q4_referencia")
con_loop = _prueba("q4_loop")
referencia = base.referencia
loop = base.herramienta("loop")
cresta = base.herramienta("medir_cresta")
ruteo = base.herramienta("ruteo")
taps = base.herramienta("taps")
rotacion = base.herramienta("verificar_rotacion")

N, L, K, EXPERTOS = 3, 40, 2, 8
# Las ventanas pasan de a MICRO: lo que se anota por lote tiene que caer en su lugar.
# Contra el modelo entero (un lote de N) cambia el orden de las sumas, no la cuenta.
MICRO = 2


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


@pytest.fixture(scope="module")
def chico(tmp_path_factory):
    d = tmp_path_factory.mktemp("q4_chico")
    modelo = base.modelo_chico()
    modelo.save_pretrained(d, max_shard_size="400KB")
    ids = base.ventanas()
    np.save(d / "ventanas.npy", ids)
    estados, lp = base.oraculo(modelo, ids)
    ad = con_loop.sidecar(d / "adaptador", 2)
    return types.SimpleNamespace(
        dir=d, modelo=modelo, ids=ids, estados=estados, lp=lp, adaptador=ad
    )


def cli(modulo, chico, monkeypatch, *extra):
    argv = [f"{modulo.__name__}.py", "--modelo", str(chico.dir)]
    argv += ["--ventanas", str(chico.dir / "ventanas.npy"), "--dispositivo", "cpu"]
    argv += ["--dtype", "fp32", "--micro", str(MICRO), *map(str, extra)]
    monkeypatch.setattr(sys, "argv", argv)
    modulo.main()


@torch.no_grad()
def mirar(modelo, ids, que):
    """Corre el modelo entero y devuelve {(capa, nombre): (entrada, salida)} de los
    submodulos de cada capa nombrados en `que`."""
    visto, asas = {}, []
    for i, capa in enumerate(modelo.model.layers):
        for nombre in que:
            try:
                sub = capa.get_submodule(nombre)
            except AttributeError:
                continue
            asas.append(
                sub.register_forward_hook(
                    lambda _m, a, sal, k=(i, nombre): visto.__setitem__(k, (a[0], sal))
                )
            )
    modelo(input_ids=torch.from_numpy(ids))
    for a in asas:
        a.remove()
    return visto


# --- cresta ---------------------------------------------------------------------


def test_fwht_es_la_hadamard_de_verificar_rotacion():
    g = torch.Generator().manual_seed(0)
    for n in (1, 2, 8, 64, 512):
        x = torch.randn(3, n, generator=g, dtype=torch.float64)
        h = torch.from_numpy(rotacion.hadamard(n))
        assert torch.allclose(cresta.fwht(x), x @ h, atol=1e-12)
        assert torch.allclose(cresta.fwht(x).norm(dim=-1), x.norm(dim=-1))
    with pytest.raises(ValueError):
        cresta.fwht(torch.zeros(2, 12))


def test_rotar_es_la_R_de_verificar_rotacion():
    n = rotacion.HS
    g = np.random.default_rng(rotacion.SEMILLA)
    R = rotacion.hadamard(n) * g.choice([-1.0, 1.0], n)
    assert cresta.SEMILLA == rotacion.SEMILLA
    x = np.random.default_rng(1).standard_normal((5, n))
    mio = cresta.rotar(torch.from_numpy(x), n)
    np.testing.assert_allclose(mio, x @ R, atol=1e-12)
    np.testing.assert_allclose(mio[2], R.T @ x[2], atol=1e-12)

    # Por bloques: cada bloque con su Hadamard, los signos sobre el ancho entero.
    ancho, bloque = 64, 16
    x = torch.randn(4, ancho, dtype=torch.float64)
    h = torch.from_numpy(rotacion.hadamard(bloque))
    esperado = torch.cat(
        [x[:, i : i + bloque] @ h for i in range(0, ancho, bloque)], -1
    )
    assert torch.allclose(cresta.rotar(x, bloque).abs(), esperado.abs(), atol=1e-12)
    assert torch.allclose(cresta.rotar(x, bloque), esperado * cresta.signos(ancho))


def test_cresta_y_curtosis_de_vectores_conocidos():
    d = 256
    masivo = torch.zeros(d)
    masivo[37] = 5.0
    parejo = torch.ones(d)
    parejo[::2] = -1.0
    assert float(cresta.cresta(masivo)) == pytest.approx(math.sqrt(d))
    assert float(cresta.cresta(parejo)) == pytest.approx(1.0)
    # Un canal masivo rotado se reparte parejo: la cresta baja de sqrt(d) a 1.
    assert float(cresta.cresta(cresta.rotar(masivo, d))) == pytest.approx(1.0)
    # Con bloques de 16 queda repartido solo en su bloque: sqrt(d / 16).
    assert float(cresta.cresta(cresta.rotar(masivo, 16))) == pytest.approx(4.0)
    assert math.isnan(float(cresta.cresta(torch.zeros(d))))

    g = torch.Generator().manual_seed(0)
    assert float(cresta.curtosis(parejo)) == pytest.approx(1.0)
    normal = torch.randn(200_000, generator=g, dtype=torch.float64)
    assert float(cresta.curtosis(normal)) == pytest.approx(3.0, abs=0.05)
    uniforme = torch.rand(200_000, generator=g, dtype=torch.float64)
    assert float(cresta.curtosis(uniforme + 7.0)) == pytest.approx(1.8, abs=0.02)
    # Un solo canal distinto de cero entre d: (d^2 - 3d + 3) / (d - 1).
    esperada = (d * d - 3 * d + 3) / (d - 1)
    assert float(cresta.curtosis(masivo.double())) == pytest.approx(esperada)


def test_acumulador():
    d = 64
    filas = torch.ones(100, d)
    filas[:10] = 0.0
    filas[:10, 3] = -7.0  # 10 filas con un canal masivo
    filas[10] = 0.0  # una fila de ceros no cuenta en los cuantiles
    ac = cresta.Acumulador(d)
    ac.agregar(filas[:40].reshape(4, 10, d))
    ac.agregar(filas[40:])
    ac.agregar(filas[:0])
    f = ac.fila()
    assert (f["filas"], f["dim"], f["bloque"]) == (100, d, d)
    assert f["max_abs"] == 7.0
    assert f["cresta_p50"] == pytest.approx(1.0)
    assert f["cresta_max"] == pytest.approx(8.0)
    assert f["had_p50"] == pytest.approx(8.0)  # un vector constante rotado es masivo
    assert f["had_max"] == pytest.approx(8.0)
    crestas = np.array([8.0] * 10 + [1.0] * 89)
    assert f["cresta_p99"] == pytest.approx(np.percentile(crestas, 99))

    # Un bloque que no es potencia de 2 (o no divide al ancho) no se rota.
    for bloque in (0, 24, 128):
        ac = cresta.Acumulador(bloque)
        ac.agregar(filas)
        f = ac.fila()
        assert math.isnan(f["had_p99"]) and math.isnan(f["curtosis_had"])
        assert f["cresta_max"] == pytest.approx(8.0)


def _tabla(ruta):
    filas = referencia.leer_tsv(ruta)
    return {(f["paso"], f["familia"], f["experto"]): f for f in filas}, filas


def test_cresta_tsv_del_modelo_chico(chico, tmp_path, monkeypatch, capsys):
    salida = tmp_path / "cresta.tsv"
    cli(cresta, chico, monkeypatch, "--trabajo", tmp_path / "t", "--salida", salida)
    assert "intermedios" in capsys.readouterr().out
    tabla, filas = _tabla(salida)
    assert list(filas[0]) == cresta.COLUMNAS
    cfg = chico.modelo.config
    bloques = cresta.bloques(cfg)
    assert (bloques["out_proj"], bloques["o_proj"], bloques["down_proj"]) == (8, 16, 32)
    assert bloques["xn_attn"] == bloques["moe"] == 64 and bloques["up_mlp"] == 8

    comunes = {"xn_attn", "up_attn", "xn_mlp", "up_mlp", "moe", "down_proj"}
    comunes |= {"down_proj_comp", "residuo", "intermedios"}
    for i, tipo in enumerate(cfg.layer_types):
        paso = f"c{i:02d}p0"
        familias = {f for p, f, _ in tabla if p == paso}
        propias = {"in_proj_qkvz", "out_proj"}
        if tipo != "linear_attention":
            propias = {"qkv_proj", "indexer", "o_proj"}
        assert familias == comunes | propias | ({"ple"} if i == 1 else set()), paso
        for familia in familias - {"intermedios", "down_proj"}:
            f = tabla[paso, familia, "-"]
            assert int(f["filas"]) == N * L and int(f["bloque"]) == bloques[familia]
            assert float(f["cresta_p50"]) <= float(f["cresta_p99"])
            assert float(f["cresta_p99"]) <= float(f["cresta_max"])
            assert 1.0 <= float(f["had_p50"]) <= math.sqrt(int(f["dim"]))
        # down_proj: una fila por (token, experto elegido), y el reparto por experto.
        assert int(tabla[paso, "down_proj", "-"]["filas"]) == N * L * K
        por_experto = [int(tabla[paso, "down_proj", str(e)]["filas"]) for e in range(8)]
        assert sum(por_experto) == N * L * K
        # G0b: el maximo del residuo es el del estado del modelo entero, y ningun
        # intermedio que se ve queda por debajo.
        tope = float(chico.estados[i].abs().max())
        residuo = float(tabla[paso, "residuo", "-"]["max_abs"])
        assert residuo == pytest.approx(tope, rel=1e-4)
        assert float(tabla[paso, "intermedios", "-"]["max_abs"]) >= residuo
        assert tabla[paso, "intermedios", "-"]["donde"]

    # Las mismas entradas, miradas en el modelo entero.
    lineales = {
        "moe": "mlp.gate",
        "in_proj_qkvz": "linear_attn.in_proj_z",
        "out_proj": "linear_attn.out_proj",
        "o_proj": "self_attn.o_proj",
        "indexer": "self_attn.indexer.index_qk_proj",
        "xn_mlp": "mlp_hyper_connection.block_inject_weight",
        "up_attn": "attn_hyper_connection.input_mix_weight_up",
        "down_proj_comp": "mlp.shared_expert.down_proj",
    }
    visto = mirar(chico.modelo, chico.ids, lineales.values())
    for (i, nombre), (x, _) in visto.items():
        familia = next(f for f, n in lineales.items() if n == nombre)
        f = tabla[f"c{i:02d}p0", familia, "-"]
        x = x.reshape(-1, x.shape[-1]).double()
        c = (x.abs().amax(-1) / x.square().mean(-1).sqrt()).numpy()
        for columna, q in (("cresta_p50", 50), ("cresta_p99", 99), ("cresta_max", 100)):
            assert float(f[columna]) == pytest.approx(np.percentile(c, q), rel=1e-3)
        assert float(f["max_abs"]) == pytest.approx(float(x.abs().max()), rel=1e-4)
        assert int(f["dim"]) == x.shape[-1]
        h = torch.from_numpy(rotacion.hadamard(bloques[familia]))
        xr = (x.unflatten(-1, (-1, len(h))) @ h).flatten(-2)
        cr = (xr.abs().amax(-1) / xr.square().mean(-1).sqrt()).numpy()
        assert float(f["had_p99"]) == pytest.approx(np.percentile(cr, 99), rel=1e-3)
        centrado = x - x.mean(-1, keepdim=True)
        k = centrado.pow(4).mean(-1) / centrado.square().mean(-1).square()
        assert float(f["curtosis"]) == pytest.approx(np.median(k.numpy()), rel=1e-3)

    # El paso final: mezclador de la HC y lm_head.
    assert {f for p, f, _ in tabla if p == "final"} == {
        *("xn_final", "up_final", "lm_head", "intermedios")
    }
    assert int(tabla["final", "lm_head", "-"]["filas"]) == N * L

    # Correr de nuevo sobre el mismo --trabajo no recalcula y da la misma tabla.
    otra = tmp_path / "otra.tsv"
    cli(cresta, chico, monkeypatch, "--trabajo", tmp_path / "t", "--salida", otra)
    assert "linear_attention" not in capsys.readouterr().out
    assert otra.read_text() == salida.read_text()


def test_cresta_con_loop(chico, tmp_path, monkeypatch):
    salida = tmp_path / "cresta.tsv"
    cli(
        cresta,
        chico,
        monkeypatch,
        *("--trabajo", tmp_path / "t", "--salida", salida, "--sin-expertos"),
        *("--adaptador", chico.adaptador),
    )
    tabla, filas = _tabla(salida)
    pasos = list(dict.fromkeys(f["paso"] for f in filas))
    assert pasos == [p.nombre for p in loop.plan(8, 2, 2, 6, [3, 5])] + ["final"]
    assert {f["pasada"] for f in filas if f["capa"] == "4"} == {"0", "1"}
    assert {f["pasada"] for f in filas if f["capa"] == "7"} == {"1"}
    # La entrada y los mezcladores dejan residuo, sin familias de lineales.
    for paso in ("e1", "m03p1", "m05p1"):
        assert {f for p, f, _ in tabla if p == paso} == {"residuo", "intermedios"}
        assert int(tabla[paso, "residuo", "-"]["filas"]) == N * L
    assert all(f["experto"] == "-" for f in filas)
    # Las dos pasadas de una capa del nucleo no ven lo mismo.
    a, b = tabla["c04p0", "moe", "-"], tabla["c04p1", "moe", "-"]
    assert a["cresta_p50"] != b["cresta_p50"]

    # Un --trabajo de otra corrida (aca, con expertos) no se mezcla.
    with pytest.raises(SystemExit):
        cli(cresta, chico, monkeypatch, "--trabajo", tmp_path / "t", "--salida", salida)


# --- ruteo ----------------------------------------------------------------------


def test_distintos_casos_conocidos():
    e = 16
    # La posicion p usa los expertos p y p + 1: r seguidas juntan r + 1.
    escalera = np.stack([np.arange(40) % e, (np.arange(40) + 1) % e], 1)
    for r in (1, 2, 4, 8, 9):
        d = ruteo.distintos(escalera, r, e)
        assert d.shape == (40 - r + 1,) and (d == r + 1).all()
    assert (ruteo.distintos(escalera, 30, e) == e).all()
    # Siempre los mismos k expertos: k, con cualquier r.
    fijos = np.tile([3, 7, 11], (25, 1))
    for r in (1, 2, 4, 8, 9):
        assert (ruteo.distintos(fijos, r, e) == 3).all()
    # Bloques de 4 posiciones con un experto propio cada uno, top-1.
    bloques = (np.arange(32) // 4)[:, None]
    assert ruteo.distintos(bloques, 4, e).tolist() == ([1, 2, 2, 2] * 8)[:29]
    assert ruteo.distintos(bloques, 9, e).max() == 3
    assert len(ruteo.distintos(escalera[:5], 8, e)) == 0


def test_distintos_contra_fuerza_bruta():
    g = np.random.default_rng(0)
    for largo, k, e in ((50, 8, 256), (33, 2, 8), (9, 3, 5)):
        indices = np.stack([g.permutation(e)[:k] for _ in range(largo)])
        for r in (1, 2, 4, 8, 9):
            esperado = [
                len(set(indices[p : p + r].reshape(-1))) for p in range(largo - r + 1)
            ]
            assert ruteo.distintos(indices, r, e).tolist() == esperado
            assert ruteo.distintos(indices.astype(np.int16), r, e).tolist() == esperado
    cuenta = ruteo.tokens_por_experto(np.array([[0, 3], [3, 5], [3, 0]]), 8)
    assert cuenta.tolist() == [2, 0, 0, 3, 0, 1, 0, 0]


def test_resumir():
    # Dos ventanas: una escalera (r + 1 distintos) y una fija (2 distintos).
    escalera = np.stack([np.arange(20), np.arange(20) + 1], 1)
    fija = np.tile([40, 41], (20, 1))
    filas = {f["R"]: f for f in ruteo.resumir(np.stack([escalera, fija]), 64)}
    assert sorted(filas) == [1, 2, 4, 8, 9]
    assert filas[1]["media"] == 2 and filas[1]["max"] == 2
    for r in (2, 4, 8, 9):
        f = filas[r]
        assert f["ventanas"] == 2 * (20 - r + 1)
        assert f["media"] == pytest.approx((r + 1 + 2) / 2)
        assert f["max"] == r + 1 and f["p99"] == r + 1
        assert f["p50"] == pytest.approx((r + 1 + 2) / 2)
    # Ventanas mas cortas que R: esa fila no sale.
    assert [f["R"] for f in ruteo.resumir(np.stack([escalera[:5]]), 64)] == [1, 2, 4]


def test_ruteo_tsv_del_modelo_chico(chico, tmp_path, monkeypatch, capsys):
    salida = tmp_path / "ruteo.tsv"
    cli(
        ruteo,
        chico,
        monkeypatch,
        *("--trabajo", tmp_path / "t", "--salida", salida),
        *("--adaptador", chico.adaptador),
    )
    assert "R=9" in capsys.readouterr().out
    dist = referencia.leer_tsv(salida)
    expertos = referencia.leer_tsv(tmp_path / "ruteo_expertos.tsv")
    assert list(dist[0]) == ruteo.COL_DISTINTOS
    assert list(expertos[0]) == ruteo.COL_EXPERTOS
    capas = [p for p in loop.plan(8, 2, 2, 6, [3, 5]) if p.tipo == "capa"]
    assert list(dict.fromkeys(f["paso"] for f in dist)) == [p.nombre for p in capas]
    assert len(dist) == len(capas) * 5 and len(expertos) == len(capas) * EXPERTOS
    for f in dist:
        r = int(f["R"])
        assert int(f["ventanas"]) == N * (L - r + 1)
        assert K <= float(f["media"]) <= min(EXPERTOS, r * K)
        assert float(f["p50"]) <= float(f["p99"]) <= int(f["max"]) <= min(8, r * K)
        if r == 1:
            assert float(f["media"]) == K  # top-k: k expertos distintos por posicion

    # En el preludio (que el loop no toca) son los expertos del modelo entero.
    visto = mirar(chico.modelo, chico.ids, ["mlp.gate"])
    for i in range(2):
        indices = visto[i, "mlp.gate"][1][2].reshape(N, L, K).numpy()
        anotado = np.load(tmp_path / "t" / f"ruteo_c{i:02d}p0.npz")["indices"]
        np.testing.assert_array_equal(anotado, indices)
        cuenta = np.bincount(indices.reshape(-1), minlength=EXPERTOS)
        mios = [int(f["tokens"]) for f in expertos if f["paso"] == f"c{i:02d}p0"]
        assert mios == cuenta.tolist() and sum(mios) == N * L * K
        for f in (f for f in dist if f["paso"] == f"c{i:02d}p0"):
            r = int(f["R"])
            bruta = [
                len(set(indices[s, p : p + r].reshape(-1)))
                for s in range(N)
                for p in range(L - r + 1)
            ]
            assert float(f["media"]) == pytest.approx(np.mean(bruta), rel=1e-5)
            assert float(f["p99"]) == pytest.approx(np.percentile(bruta, 99))
            assert int(f["max"]) == max(bruta)
    # Las dos pasadas de una capa del nucleo rutean distinto.
    a = [f["tokens"] for f in expertos if f["paso"] == "c04p0"]
    b = [f["tokens"] for f in expertos if f["paso"] == "c04p1"]
    assert a != b and sum(map(int, b)) == N * L * K


# --- taps -----------------------------------------------------------------------


def _leer_taps(d, s):
    ruta = str(pathlib.Path(d) / f"taps_{s}.safetensors")
    with safe_open(ruta, "pt") as f:
        meta = f.metadata()
    return load_file(ruta), meta


def _fp16(x):
    return x.float().half()


def test_taps_son_los_tensores_del_modelo_entero(chico, tmp_path, monkeypatch):
    capas = [0, 3, 6, 7]  # 0: la capa que sigue tiene PLE; 7: la ultima
    cli(
        taps,
        chico,
        monkeypatch,
        *("--trabajo", tmp_path / "t", "--salida", tmp_path / "taps"),
        *("--capas", ",".join(map(str, capas))),
    )
    assert sorted(p.name for p in (tmp_path / "taps").iterdir()) == [
        f"taps_{s}.safetensors" for s in range(N)
    ]
    modelo = chico.modelo
    visto = mirar(modelo, chico.ids, ["mlp", "attn_hyper_connection"])
    with torch.no_grad():
        mezcla = {
            c: modelo.model.hyper_connection_mixer(chico.estados[c]) for c in capas
        }
    siguiente = chico.lp.argmax(-1)
    for s in range(N):
        t, meta = _leer_taps(tmp_path / "taps", s)
        assert meta["capas"] == "0,3,6,7"
        assert set(t) == {"tokens", "siguiente", *(f"tap.{c}" for c in taps.CANDIDATOS)}
        assert t["tokens"].dtype == t["siguiente"].dtype == torch.int64
        assert torch.equal(t["tokens"], torch.from_numpy(chico.ids[s]))
        assert torch.equal(t["siguiente"], siguiente[s])
        for candidato in taps.CANDIDATOS:
            x = t[f"tap.{candidato}"]
            assert x.dtype == torch.float16 and x.shape == (L, len(capas), 64)
        for j, c in enumerate(capas):
            streams = chico.estados[c][s].unflatten(-1, (4, 64))
            esperado = {
                "media": streams.mean(-2),
                **{f"stream{i}": streams[:, i] for i in range(4)},
                "bloque": visto[c, "mlp"][1][s],
                "mezclador": mezcla[c][s],
                "entrada": mezcla[c][s]
                if c == 7
                else visto[c + 1, "attn_hyper_connection"][1][0][s],
            }
            assert set(esperado) == set(taps.CANDIDATOS)
            for candidato, e in esperado.items():
                mio = t[f"tap.{candidato}"][:, j]
                error = float((mio.float() - _fp16(e).float()).abs().max())
                assert error < 2e-3, (s, c, candidato, error)
    # Los candidatos no son el mismo tensor con otro nombre.
    t, _ = _leer_taps(tmp_path / "taps", 0)
    nombres = [f"tap.{c}" for c in taps.CANDIDATOS]
    for a in range(len(nombres)):
        for b in range(a + 1, len(nombres)):
            distinto = (t[nombres[a]][:, :3] != t[nombres[b]][:, :3]).float().mean()
            assert float(distinto) > 0.9, (nombres[a], nombres[b])
    # En la ultima capa, `entrada` es el mezclador final.
    assert torch.equal(t["tap.entrada"][:, 3], t["tap.mezclador"][:, 3])


def test_taps_con_loop_son_de_la_ultima_pasada(chico, tmp_path, monkeypatch):
    cli(
        taps,
        chico,
        monkeypatch,
        *("--trabajo", tmp_path / "t", "--salida", tmp_path / "taps"),
        *("--capas", "1,2,4,5", "--adaptador", chico.adaptador),
    )
    # La misma corrida, con todos los estados a mano.
    mod = referencia.Modelo(chico.dir, None, "cpu", "fp32")
    a = types.SimpleNamespace(adaptador=str(chico.adaptador), pasadas=0)
    pasos, extra, _ = loop.preparar(a, mod)
    c = referencia.Corrida(
        mod,
        chico.ids,
        tmp_path / "ref",
        pasos,
        micro=MICRO,
        extra=extra,
        conservar=[p.nombre for p in pasos],
    ).correr()

    def estado(nombre):
        return torch.from_numpy(np.array(c.estado(nombre)))

    capas = chico.modelo.model.layers
    with torch.no_grad():
        # Capa 2 en su ultima pasada; la que sigue (3) lee lo que deja su mezclador.
        entrada_2 = capas[3].attn_hyper_connection(estado("m03p1"))[0]
        # Capa 5: sale del nucleo y sigue la coda, sin mezclador en el medio.
        entrada_5 = capas[6].attn_hyper_connection(estado("c05p1"))[0]
        # Capa 1: es del preludio; la capa 2 de la ultima pasada lee la entrada e1.
        entrada_1 = capas[2].attn_hyper_connection(estado("e1"))[0]
    for s in range(N):
        t, meta = _leer_taps(tmp_path / "taps", s)
        assert meta["corrida"].startswith("T2:")
        for j, nombre in enumerate(("c01p0", "c02p1", "c04p1", "c05p1")):
            media = estado(nombre)[s].unflatten(-1, (4, 64)).mean(-2)
            assert torch.equal(t["tap.media"][:, j], _fp16(media))
        for j, e in ((0, entrada_1), (1, entrada_2), (3, entrada_5)):
            error = (t["tap.entrada"][:, j].float() - _fp16(e[s]).float()).abs().max()
            assert float(error) < 2e-3, j
    assert not torch.equal(estado("c04p1"), estado("c04p0"))
    siguiente = c.final(k=1)["siguiente"]
    for s in range(N):
        t, _ = _leer_taps(tmp_path / "taps", s)
        np.testing.assert_array_equal(t["siguiente"].numpy(), siguiente[s])


def test_taps_no_dejan_pasar_un_desborde_de_fp16():
    assert taps.a_fp16(torch.tensor([65000.0, -3.0])).dtype == np.float16
    with pytest.raises(FloatingPointError):
        taps.a_fp16(torch.tensor([1.0, -7e4]))
    with pytest.raises(ValueError, match="fuera de"):
        cfg = types.SimpleNamespace(hidden_size=64, num_hidden_layers=8)
        taps.Taps(cfg, "/nada", referencia.plan_base(8), [8], (1, 4))
