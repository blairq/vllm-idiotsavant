# SPDX-License-Identifier: Apache-2.0
"""El borrador DFlash2 de referencia de Qwen4, su evaluador de taps y su verificador.

Que garantizan:

* borrador_ref carga un checkpoint solo si usa todos sus tensores, no falta ninguno y
  las formas coinciden; dentro del bloque nada mira hacia adelante, nada lee fuera de
  la ventana, la conv agrupada es la del fork y no cruza bloques, y la tabla del
  selector es la forma bilineal sobre ids globales aunque el lm_head este recortado.
* evaluar_taps rechaza un volcado fuera de contrato y, con un volcado armado para que
  un candidato sea el tap, le da el largo aceptado maximo a ese y no al otro.
* borrador_config modela lo que transformers le hace al config y encuentra el tensor
  que falta, el que sobra, la forma distinta y la clave que el fork no lee; el tap de
  un target con hiperconexion le sale igual que a ``opciones.tap_hc`` del fork.

Las pruebas ``real`` usan el checkpoint de ejemplo (no esta en el repo) y se saltean
si no esta. El cruce con el DFlash2 en torch del 27B se corre solo si se pide:

    pytest -q --noconftest tests/idiotsavant/test_q4_borrador.py          # CPU
    Q4_BORRADOR_CKPT=/ruta/al/checkpoint                 # config.json + safetensors
    Q4_DFLASH2_TORCH=/ruta/a/entrenamiento/dflash2/dflash2_torch.py       # el cruce
"""

import importlib.util
import json
import os
import pathlib
import sys
import types

import pytest
import torch
from safetensors.torch import save_file

_REPO = pathlib.Path(__file__).resolve().parents[2]
_DIR = _REPO / "tools/idiotsavant/qwen4_looped"
CKPT = pathlib.Path(
    os.environ.get(
        "Q4_BORRADOR_CKPT", "/tmp/claude-0/s/377669440716/scratchpad/w_borrador/ckpt"
    )
)
DUENO = os.environ.get("Q4_DFLASH2_TORCH")
real = pytest.mark.skipif(
    not (CKPT / "model.safetensors").exists(), reason=f"no esta el checkpoint en {CKPT}"
)


def _herramienta(nombre):
    spec = importlib.util.spec_from_file_location(nombre, _DIR / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def _suelto(nombre, ruta):
    """Un modulo que solo define, cargado desde su ruta sin escribir a su lado."""
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    antes = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(modulo)
    finally:
        sys.dont_write_bytecode = antes
    return modulo


borrador_ref = _herramienta("borrador_ref")
evaluar_taps = _herramienta("evaluar_taps")
borrador_config = _herramienta("borrador_config")

DESLIZANTE, COMPLETA = "sliding_attention", "full_attention"
W, K = 6, 3
_SOLO_ABAJO = ("attention_value_scale", "swa_window_size", "use_swa", "causal")


def _config(**cambios):
    """Un borrador con la estructura del ejemplo y todo chico."""
    c = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 32,
        "vocab_size": 96,
        "num_hidden_layers": 2,
        "intermediate_size": 48,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 4096,
        "is_causal": True,
        "layer_types": [DESLIZANTE, DESLIZANTE],
        "sliding_window": W,
        "use_sliding_window": True,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "block_size": K + 1,
        "dflash_config": {
            "block_size": K + 1,
            "target_layer_ids": [1, 3, 5],
            "mask_token_id": 95,
            "conv_kernel_size": 2,
            "conv_group_size": 4,
            "selector_rank": 5,
            "selector_top_k": 4,
        },
    }
    for clave, valor in cambios.items():
        if clave in c["dflash_config"] or clave in _SOLO_ABAJO:
            c["dflash_config"][clave] = valor
        else:
            c[clave] = valor
    return c


def _pesos(c, semilla=0):
    g = torch.Generator().manual_seed(semilla)
    pesos = {}
    for nombre, forma in borrador_ref.formas_esperadas(c).items():
        if nombre.endswith("base_kernel"):
            t = 0.3 * torch.randn(forma, generator=g)
            t[:, 0] += 1.0
        elif len(forma) == 1:
            t = 1.0 + 0.1 * torch.randn(forma, generator=g)
        else:
            t = torch.randn(forma, generator=g) / forma[-1] ** 0.5
        pesos[nombre] = t
    return pesos


def _carpeta(tmp_path, c=None, pesos=None, nombre="borrador"):
    c = c or _config()
    d = tmp_path / nombre
    d.mkdir()
    (d / "config.json").write_text(json.dumps(c))
    save_file(pesos or _pesos(c), str(d / "model.safetensors"))
    return d


def _modelo(tmp_path, c=None, nombre="borrador"):
    d = _carpeta(tmp_path, c, nombre=nombre)
    m, c, _ = borrador_ref.cargar_borrador(str(d), dtype=torch.float32, device="cpu")
    g = torch.Generator().manual_seed(7)
    m.embed = torch.randn(c["vocab_size"], c["hidden_size"], generator=g)
    m.lm_head = torch.randn(c["vocab_size"], c["hidden_size"], generator=g)
    return m, c


def _pedido(m, anclas, n, T=K + 1, semilla=3):
    """Features de n posiciones y un bloque por ancla que ve todo lo anterior."""
    g = torch.Generator().manual_seed(semilla)
    H = m.norm.numel()
    feat = torch.randn(n, H, generator=g)
    pos = torch.arange(n)
    a = torch.tensor(anclas)
    b_pos = a[:, None] + torch.arange(T)
    ids = torch.full_like(b_pos, m.mask_id)
    ids[:, 0] = torch.randint(0, m.mask_id, (len(anclas),), generator=g)
    idx = torch.arange(max(anclas)).expand(len(anclas), -1).clone()
    idx[idx >= a[:, None]] = -1
    return feat, pos, ids, b_pos, idx


def _igual(a, b, tol=1e-5):
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


# ------------------------------- borrador_ref -------------------------------


def test_la_carga_usa_todos_los_tensores_del_archivo(tmp_path):
    c = _config()
    pesos = _pesos(c)
    m, _, informe = borrador_ref.cargar_borrador(
        str(_carpeta(tmp_path, c, pesos)), dtype=torch.float32, device="cpu"
    )
    estado = m.state_dict()
    assert informe["tensores_cargados"] == informe["tensores_archivo"] == len(pesos)
    assert informe["parametros_cargados"] == informe["parametros_archivo"]
    assert len(estado) == len(pesos)
    for nombre, t in pesos.items():
        assert torch.equal(estado[borrador_ref.nombre_interno(nombre)], t), nombre


@pytest.mark.parametrize("caso", ["falta", "sobra", "forma"])
def test_la_carga_rechaza_un_archivo_que_no_es_el_del_config(tmp_path, caso):
    c = _config()
    pesos = _pesos(c)
    if caso == "falta":
        del pesos["layers.1.mlp_conv.base_kernel"]
    elif caso == "sobra":
        pesos["layers.0.self_attn.attention_sink_bias"] = torch.zeros(4)
    else:
        pesos["fc.weight"] = torch.zeros(32, 64)
    with pytest.raises(ValueError, match="no es el borrador que describe su config"):
        borrador_ref.cargar_borrador(str(_carpeta(tmp_path, c, pesos)))


@pytest.mark.parametrize(
    "cambio",
    [
        {"attention_value_scale": 0.5},
        {"use_gemma_norm": True},
        {"hidden_act": "gelu"},
        {"is_neox_style": False},
    ],
)
def test_no_se_arma_con_un_config_que_el_fork_calcularia_distinto(cambio):
    with pytest.raises(NotImplementedError, match="fuera de la referencia"):
        borrador_ref.DFlash2(_config(**cambio))


def test_la_conv_por_bloque_es_la_del_fork_y_no_cruza_bloques():
    g = torch.Generator().manual_seed(0)
    B, T, G, gs, taps = 3, 4, 8, 4, 2
    h = torch.randn(B, T, G * gs, generator=g)
    delta = torch.randn(B, T, taps, G, generator=g)
    base = torch.randn(taps, G * gs, generator=g)
    por_bloque = borrador_ref.conv_bloque(h, delta, base, taps, G, gs)
    plano = borrador_ref.conv_aplanada(
        h.flatten(0, 1), delta.flatten(0, 1), base, T, G, gs, taps
    )
    _igual(por_bloque, plano.view(B, T, -1))
    # la primera fila de cada bloque no recibe nada de la ultima del anterior
    solo = (base[0].view(G, gs) + delta[:, 0, 0, :, None]).flatten(-2) * h[:, 0]
    _igual(por_bloque[:, 0], solo)
    # y la segunda si recibe de la primera: el corrimiento existe
    otro = h.clone()
    otro[:, 0] += 1.0
    cambiado = borrador_ref.conv_bloque(otro, delta, base, taps, G, gs)
    assert (cambiado[:, 1] - por_bloque[:, 1]).abs().max() > 1e-3
    _igual(cambiado[:, 2:], por_bloque[:, 2:])


def test_mascara_ventana_y_causalidad():
    b_pos = torch.tensor([[10, 11, 12]])
    ctx = torch.arange(3, 10)[None]
    hay = torch.ones_like(ctx, dtype=torch.bool)
    claves = torch.cat([ctx, b_pos], 1)[0]
    causal = borrador_ref.mascara(b_pos, ctx, hay, 4, True)[0]
    assert claves[causal[0]].tolist() == [7, 8, 9, 10]
    assert claves[causal[2]].tolist() == [9, 10, 11, 12]
    libre = borrador_ref.mascara(b_pos, ctx, hay, 4, False)[0]
    assert claves[libre[0]].tolist() == [7, 8, 9, 10, 11, 12]
    todo = borrador_ref.mascara(b_pos, ctx, hay, None, True)[0]
    assert claves[todo[1]].tolist() == [3, 4, 5, 6, 7, 8, 9, 10, 11]
    hay[0, -1] = False
    assert 9 not in claves[borrador_ref.mascara(b_pos, ctx, hay, 4, True)[0, 0]]


def test_dentro_del_bloque_nada_mira_hacia_adelante(tmp_path):
    m, _ = _modelo(tmp_path)
    feat, pos, ids, b_pos, idx = _pedido(m, [12, 9], 14)
    h = m(ids, b_pos, feat, pos, idx)
    for j in range(1, K + 1):
        otro = ids.clone()
        otro[:, j] = 5
        h2 = m(otro, b_pos, feat, pos, idx)
        _igual(h2[:, :j], h[:, :j])
        assert (h2[:, j] - h[:, j]).abs().max() > 1e-3


def test_con_is_causal_falso_el_bloque_se_ve_entero(tmp_path):
    m, _ = _modelo(tmp_path, _config(is_causal=False))
    feat, pos, ids, b_pos, idx = _pedido(m, [12], 14)
    otro = ids.clone()
    otro[:, K] = 5
    cambio = m(otro, b_pos, feat, pos, idx) - m(ids, b_pos, feat, pos, idx)
    assert cambio[:, 0].abs().max() > 1e-3


def test_no_se_lee_nada_fuera_de_la_ventana(tmp_path):
    m, _ = _modelo(tmp_path)
    a = 12
    feat, pos, ids, b_pos, idx = _pedido(m, [a], 14)
    h = m(ids, b_pos, feat, pos, idx)
    lejos = feat.clone()
    lejos[: a - W + 1] += 3.0
    _igual(m(ids, b_pos, lejos, pos, idx), h)
    borde = feat.clone()
    borde[a - W + 1] += 3.0
    assert (m(ids, b_pos, borde, pos, idx) - h)[:, 0].abs().max() > 1e-3
    # el evaluador solo le pasa al modelo lo que el ancla alcanza a leer
    assert evaluar_taps.alcance(m) == W - 1
    cerca = torch.arange(a - W + 1, a)[None]
    _igual(m(ids, b_pos, feat, pos, cerca), h)


def test_mas_mascaras_no_cambian_las_primeras_posiciones(tmp_path):
    m, _ = _modelo(tmp_path)
    feat, pos, ids, b_pos, idx = _pedido(m, [12], 14, T=K + 1)
    _, _, mas_ids, mas_pos, _ = _pedido(m, [12], 14, T=K + 3)
    largo = m(mas_ids, mas_pos, feat, pos, idx)
    _igual(largo[:, : K + 1], m(ids, b_pos, feat, pos, idx))


def test_kv_precalculado_da_lo_mismo(tmp_path):
    m, _ = _modelo(tmp_path)
    feat, pos, ids, b_pos, idx = _pedido(m, [12, 9], 14)
    kv = m.kv_contexto(feat, pos)
    _igual(m(ids, b_pos, None, pos, idx, kv=kv), m(ids, b_pos, feat, pos, idx))


def test_la_tabla_del_selector_es_la_forma_bilineal():
    g = torch.Generator().manual_seed(1)
    V, r, H, k, B, S = 20, 3, 6, 4, 2, 3
    pred, succ = torch.randn(V, r, generator=g), torch.randn(V, r, generator=g)
    w = torch.randn(r, H, generator=g)
    cand = torch.randint(0, V, (B, S, k), generator=g)
    unario = torch.randn(B, S, k, generator=g)
    hidden = torch.randn(B, S, H, generator=g)
    ancla = torch.tensor([7, 11])
    tabla = borrador_ref.Selector(pred, succ, w, k)(cand, unario, hidden, ancla)
    for b in range(B):
        for s in range(S):
            proy = w @ hidden[b, s]
            for p in range(k):
                previo = ancla[b] if s == 0 else cand[b, s - 1, p]
                for c in range(k):
                    par = (pred[previo] * proy * succ[cand[b, s, c]]).sum()
                    _igual(tabla[b, s, p, c], unario[b, s, c] + par)
    _igual(tabla[:, 0, 1:], tabla[:, 0, :1].expand(-1, k - 1, -1))
    camino, indices = borrador_ref.cadena(tabla, cand)
    for b in range(B):
        i = int(tabla[b, 0, 0].argmax())
        for s in range(S):
            assert int(indices[b, s]) == i and int(camino[b, s]) == int(cand[b, s, i])
            if s + 1 < S:
                i = int(tabla[b, s + 1, i].argmax())


def test_los_candidatos_se_eligen_antes_de_la_escala_y_el_tope():
    logits = torch.tensor([[0.5, -2.0, 3.0, 1.0]])
    ids, valores = borrador_ref.candidatos(logits, 2, 2.0, 4.0)
    assert ids.tolist() == [[2, 3]]
    _igual(valores, torch.tanh(torch.tensor([[6.0, 2.0]]) / 4.0) * 4.0)


def test_con_el_vocabulario_recortado_los_ids_siguen_siendo_globales(tmp_path):
    m, c = _modelo(tmp_path)
    feat, pos, ids, b_pos, idx = _pedido(m, [12, 9], 14)
    h = m(ids, b_pos, feat, pos, idx)
    entero = m.proponer(h[:, 1:], ids[:, 0])
    filas = torch.unique(torch.cat([entero.cand.flatten(), ids.flatten()]))
    embed, lm_head = m.embed, m.lm_head
    m.embed, m.ids_embed = embed[filas], filas
    m.lm_head, m.ids_lm_head = lm_head[filas], filas
    h2 = m(ids, b_pos, feat, pos, idx)
    _igual(h2, h)
    recortado = m.proponer(h2[:, 1:], ids[:, 0])
    assert torch.equal(recortado.cand, entero.cand)
    assert torch.equal(recortado.camino, entero.camino)
    _igual(recortado.tabla, entero.tabla)
    fuera = next(t for t in range(c["vocab_size"]) if t not in set(filas.tolist()))
    with pytest.raises(KeyError, match="fuera del embedding recortado"):
        m.embeber(torch.tensor([[fuera]]))


def test_los_logits_por_tramos_son_los_mismos(tmp_path, monkeypatch):
    m, _ = _modelo(tmp_path)
    hidden = torch.randn(2, 3, 32)
    directo = m.logits(hidden)
    monkeypatch.setattr(borrador_ref, "TROZO_VOCAB", 7)
    m.lm_head = m.lm_head.double()
    _igual(m.logits(hidden), directo)


# ------------------------------- evaluar_taps -------------------------------


def test_anclas_exactas_son_las_que_siguen_el_camino_del_target():
    tokens = torch.tensor([5, 1, 2, 3, 4, 9, 6, 7, 8, 0])
    siguiente = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 0, 0])
    # el target habria seguido 4 con 5 y la secuencia trae 9: falla tokens[5]
    assert evaluar_taps.anclas_exactas(tokens, siguiente, 3).tolist() == [1, 2, 5, 6, 7]
    assert evaluar_taps.anclas_exactas(tokens, siguiente, 1).tolist() == list(
        range(1, 10)
    )
    assert evaluar_taps.anclas_exactas(tokens, siguiente, 3, 6).tolist() == [6, 7]
    assert evaluar_taps.anclas_exactas(tokens[:3], siguiente[:3], 3).numel() == 0


def test_la_caminata_salta_aceptados_mas_uno():
    anclas = torch.tensor([10, 11, 12, 13, 14, 20, 21, 22])
    aceptados = torch.tensor([1, 0, 3, 0, 0, 0, 2, 0])
    # 10 acepta 1 -> 12; 12 acepta 3 -> 16, que no esta: la siguiente es 20; 20 -> 21
    assert evaluar_taps.caminar(anclas, aceptados).tolist() == [0, 2, 5, 6]


def _volcado(ruta, tokens, siguiente, **taps):
    datos = {"tokens": tokens, "siguiente": siguiente}
    datos.update({f"tap.{k}": v for k, v in taps.items()})
    save_file(datos, str(ruta), metadata={"capas": "1,3,5"})


@pytest.mark.parametrize(
    "caso", ["ids_int32", "tap_fp32", "tap_forma", "sin_siguiente"]
)
def test_un_volcado_fuera_de_contrato_se_rechaza(tmp_path, caso):
    n = 9
    tokens = torch.arange(n)
    siguiente = torch.arange(n)
    tap = torch.zeros(n, 3, 32, dtype=torch.float16)
    ruta = tmp_path / "taps_0.safetensors"
    if caso == "ids_int32":
        _volcado(ruta, tokens.int(), siguiente, media=tap)
    elif caso == "tap_fp32":
        _volcado(ruta, tokens, siguiente, media=tap.float())
    elif caso == "tap_forma":
        _volcado(ruta, tokens, siguiente, media=tap[:, :2].contiguous())
    else:
        save_file({"tokens": tokens, "tap.media": tap}, str(ruta))
    with pytest.raises(ValueError, match="taps_0.safetensors"):
        evaluar_taps.leer_ids(str(ruta), 3, 32, 96)


def test_el_evaluador_propone_lo_mismo_que_el_modelo_con_todo_el_contexto(tmp_path):
    m, _ = _modelo(tmp_path)
    g = torch.Generator().manual_seed(4)
    n = 20
    taps = torch.randn(n, 3, 32, generator=g).half()
    tokens = torch.randint(0, 95, (n,), generator=g)
    anclas = torch.tensor([3, 11, 16])
    unario, selector, cand = evaluar_taps.proponer_en(m, taps, tokens, anclas, K, 2)
    feat, pos = m.proyectar(taps), torch.arange(n)
    for i, a in enumerate(anclas.tolist()):
        ids = torch.tensor([[int(tokens[a])] + [m.mask_id] * K])
        b_pos = a + torch.arange(K + 1)[None]
        h = m(ids, b_pos, feat, pos, torch.arange(a)[None])
        p = m.proponer(h[:, 1:], ids[:, 0])
        assert torch.equal(cand[i], p.cand[0])
        assert torch.equal(selector[i], p.camino[0])
        assert torch.equal(unario[i], p.cand[0, :, 0])


def test_el_evaluador_encuentra_el_tap(tmp_path, capsys):
    """Volcado armado: la secuencia es lo que el borrador propone con el tap bueno."""
    m, c = _modelo(tmp_path)
    save_file(
        {"model.embed_tokens.weight": m.embed, "lm_head.weight": m.lm_head},
        str(tmp_path / "target.safetensors"),
    )
    dir_taps = tmp_path / "taps"
    dir_taps.mkdir()
    g = torch.Generator().manual_seed(5)
    n, primera = 40, 4
    for s in range(2):
        bueno = torch.randn(n, 3, 32, generator=g).half()
        malo = torch.randn(n, 3, 32, generator=g).half()
        tokens = torch.randint(0, 95, (n,), generator=g)
        for a in range(primera, n - K, K + 1):
            camino = evaluar_taps.proponer_en(
                m, bueno, tokens, torch.tensor([a]), K, 1
            )[1]
            tokens[a + 1 : a + 1 + K] = camino[0]
        siguiente = torch.cat([tokens[1:], tokens[:1]])
        _volcado(
            dir_taps / f"taps_{s}.safetensors",
            tokens,
            siguiente,
            bueno=bueno,
            malo=malo,
        )
    salida = tmp_path / "salida"
    codigo = evaluar_taps.main(
        [
            *("--borrador", str(tmp_path / "borrador")),
            *("--target", str(tmp_path / "target.safetensors")),
            *("--taps", str(dir_taps), "--salida", str(salida)),
            *("--min-contexto", str(primera), "--min-bloques", "10"),
            *("--dispositivo", "cpu", "--lote", "5"),
        ]
    )
    assert codigo == 0
    lineas = capsys.readouterr().out.splitlines()
    assert lineas[0] == (
        "2 volcados de las capas 1,3,5; el borrador espera [1, 3, 5]; K = 3"
    )
    assert lineas[1].startswith(f"bueno: AL {K + 1:.3f} en 18 pasos")
    assert lineas[1].endswith("-> PASA (umbral 3)")
    assert lineas[2].startswith("malo:") and lineas[2].endswith("-> NO PASA (umbral 3)")
    # la ultima linea ordena los candidatos por AL: el bueno primero
    assert lineas[3].startswith(f"orden: bueno {K + 1:.4f}, malo ")
    resumen = (salida / "resumen.tsv").read_text().splitlines()
    assert resumen[0].split("\t")[:4] == [
        "candidato",
        "secuencias",
        "anclas",
        "exactas",
    ]
    assert resumen[1].split("\t")[:4] == ["bueno", "2", "68", "68"]
    filas = [f.split("\t") for f in (salida / "bueno.tsv").read_text().splitlines()]
    assert filas[0][:3] == ["conjunto", "posicion", "bloques"]
    columna = filas[0].index("cadena_selector")
    caminata = [f for f in filas[1:] if f[0] == "caminata"]
    assert [f[1] for f in caminata] == ["1", "2", "3"]
    assert all(float(f[columna]) == 1.0 for f in caminata)


# ------------------------------ borrador_config ------------------------------


def _cabecera(c, pesos=None):
    pesos = pesos or _pesos(c)
    return {k: ("F32", tuple(v.shape)) for k, v in pesos.items()}


def test_el_verificador_y_la_referencia_arman_los_mismos_tensores():
    c = _config()
    cfg, _ = borrador_config.normalizar(c)
    pide, _ = borrador_config.tensores_del_fork(cfg, "qwen3_dflash2")
    assert pide == borrador_ref.formas_esperadas(c)
    assert borrador_config.atencion_de_capas(cfg) == borrador_ref.atencion_de_capas(c)
    lineas, errores = borrador_config.revisar(c, _cabecera(c), n_espec=K)
    assert errores == []
    assert "  el runner pide [2, 4, 6]  <- dflash_config.target_layer_ids + 1" in lineas
    assert "  no falta ni sobra ninguno y las formas coinciden" in lineas
    assert (
        "  architectures -> DFlash2DraftModel -> qwen3_dflash2.DFlash2Qwen3ForCausalLM"
        in lineas
    )


@pytest.mark.parametrize(
    ("cambio", "capas"),
    [
        ({}, [(W, True), (W, True)]),
        ({"layer_types": None, "max_window_layers": 1}, [(None, True), (W, True)]),
        ({"use_sliding_window": False, "swa_window_size": 9}, [(9, True), (9, True)]),
        ({"layer_types": [COMPLETA] * 2, "use_swa": True}, [(W, True), (W, True)]),
        (
            {"layer_types": [COMPLETA, DESLIZANTE], "is_causal": None},
            [(None, False), (W, True)],
        ),
        ({"is_causal": None, "causal": False}, [(W, False), (W, False)]),
    ],
)
def test_la_atencion_por_capa_sale_igual_del_json_y_del_config_normalizado(
    cambio, capas
):
    c = _config(**cambio)
    cfg, _ = borrador_config.normalizar(c)
    assert borrador_ref.atencion_de_capas(c) == capas
    assert borrador_config.atencion_de_capas(cfg) == capas


def _quitar(clave):
    def cambio(c, cab):
        (c["dflash_config"] if clave in c["dflash_config"] else c).pop(clave)

    return cambio


def _poner(clave, valor, abajo=False):
    def cambio(c, cab):
        (c["dflash_config"] if abajo else c)[clave] = valor

    return cambio


@pytest.mark.parametrize(
    ("cambio", "error"),
    [
        (lambda c, cab: cab.pop("fc.weight"), "falta el tensor fc.weight [32, 96]"),
        (
            lambda c, cab: cab.update({"layers.0.extra": ("F32", (1,))}),
            "sobra el tensor layers.0.extra",
        ),
        (
            lambda c, cab: cab.update({"norm.weight": ("F32", (31,))}),
            "forma distinta en norm.weight: archivo [31], el fork arma [32]",
        ),
        (_quitar("selector_rank"), "falta dflash_config.selector_rank"),
        (_quitar("num_key_value_heads"), "falta num_key_value_heads: entra el defecto"),
        (_quitar("rope_parameters"), "falta rope_theta"),
        (_quitar("mask_token_id"), "falta el id de la mascara"),
        (_quitar("target_layer_ids"), "faltan las capas del target"),
        (_quitar("use_sliding_window"), "la capa 0 es de ventana deslizante y no hay"),
        (_poner("attention_value_scale", 0.5, True), "y el fork no la lee"),
        (_poner("use_gemma_norm", True), "y el fork no la lee"),
        (_poner("rope_is_neox_style", False), "no coincide con is_neox_style"),
        (_poner("hidden_act", "gelu"), "Qwen2MLP solo acepta silu"),
        (_poner("architectures", ["OtroModelo"]), "ninguna arquitectura llega"),
        (_poner("block_size", K + 2, True), "el fork arma la conv con bloque"),
    ],
)
def test_el_verificador_encuentra_lo_que_el_fork_cargaria_mal(cambio, error):
    c = _config(is_causal=False)
    cabecera = _cabecera(c)
    cambio(c, cabecera)
    _, errores = borrador_config.revisar(c, cabecera, n_espec=K)
    assert any(error in e for e in errores), errores


def test_el_verificador_lista_lo_que_el_fork_ignora_y_lo_que_descarta():
    c = _config(specforge_artifact={"format": "sglang"}, use_gemma_norm=False)
    cabecera = _cabecera(c)
    cabecera["t2d"] = ("BOOL", (96,))
    cabecera["embed_tokens.weight"] = ("F32", (96, 32))
    lineas, errores = borrador_config.revisar(c, cabecera)
    assert errores == []
    assert '  specforge_artifact = {"format": "sglang"}' in lineas
    assert any(linea.startswith("  use_gemma_norm = false") for linea in lineas)
    assert "  el cargador los descarta sin avisar: ['t2d']" in lineas
    assert "  propios del borrador (no se comparten): ['embed_tokens.weight']" in lineas
    assert any("servir con num_speculative_tokens=3" in linea for linea in lineas)


def test_la_cabecera_se_lee_del_safetensors_y_de_su_json(tmp_path, capsys):
    c = _config()
    d = _carpeta(tmp_path, c)
    cabecera = borrador_config.leer_cabecera(str(d / "model.safetensors"))
    assert cabecera == _cabecera(c)
    crudo = {
        k: {"dtype": t, "shape": list(f), "data_offsets": [0, 0]}
        for k, (t, f) in cabecera.items()
    }
    crudo["__metadata__"] = {"format": "pt"}
    (tmp_path / "cabecera.json").write_text(json.dumps(crudo))
    assert borrador_config.leer_cabecera(str(tmp_path / "cabecera.json")) == cabecera
    assert borrador_config.main([str(d), "--num-speculative-tokens", str(K)]) == 0
    assert "== 0 errores ==" in capsys.readouterr().out
    assert borrador_config.main([str(d), "--capas-target", "5"]) == 1
    assert "ERROR se pide la capa 6 y el target tiene 5" in capsys.readouterr().out


def test_otro_bloque_solo_es_un_error_si_alguna_capa_no_es_causal():
    """Con capas causales, mas mascaras no cambian las primeras propuestas."""
    c = _config()
    lineas, errores = borrador_config.revisar(c, _cabecera(c), n_espec=K + 1)
    assert errores == []
    assert any("el fork arma la conv con bloque 5; con todas" in x for x in lineas)


@pytest.mark.parametrize(
    ("arriba", "abajo", "eagle", "tap"),
    [
        (None, None, None, "media"),
        ("stream2", None, None, "stream2"),
        (None, "bloque", None, "bloque"),
        (None, None, "entrada", "entrada"),
        ("stream1", "bloque", "entrada", "stream1"),
        (None, "mezclador", "entrada", "mezclador"),
    ],
)
def test_el_tap_del_target_sale_como_en_el_fork(arriba, abajo, eagle, tap):
    """``opciones.py`` del fork solo define: se carga suelto, sin instalar vLLM."""
    opciones = _suelto("q4_opciones", _REPO / "vllm/idiotsavant/opciones.py")
    c = _config(eagle_config={})
    partes = ((c, arriba), (c["dflash_config"], abajo), (c["eagle_config"], eagle))
    for donde, valor in partes:
        if valor is not None:
            donde["tap_hc"] = valor
    assert borrador_config.TAPS_HC == opciones.TAPS_HC
    assert opciones.tap_hc(types.SimpleNamespace(**c)) == tap
    assert borrador_config.tap_del_target(c)[0] == tap
    lineas, errores = borrador_config.revisar(c, _cabecera(c))
    assert errores == []
    assert any(f'se lee el tap "{tap}"' in x for x in lineas)


def test_un_tap_que_el_fork_no_conoce_es_un_error():
    c = _config(tap_hc="stream4")
    _, errores = borrador_config.revisar(c, _cabecera(c))
    assert any('tap_hc="stream4": opciones.tap_hc solo acepta' in e for e in errores)


@pytest.mark.parametrize(
    "cambio",
    [
        {},
        {"rope_scaling": {"rope_theta": 7.0}},
        {"rope_parameters": None, "rope_theta": 3.0, "partial_rotary_factor": 0.5},
        {"num_key_value_heads": None},
        {"layer_types": None, "max_window_layers": 1},
        {"use_sliding_window": False},
        {"head_dim": 16},
    ],
)
def test_normalizar_es_lo_que_hace_transformers(cambio):
    pytest.importorskip("transformers")
    _, distintas = borrador_config.contra_transformers(_config(**cambio))
    assert distintas == []


# ------------------------------ checkpoint real ------------------------------


@pytest.fixture(scope="module")
def ejemplo():
    m, c, informe = borrador_ref.cargar_borrador(
        str(CKPT), dtype=torch.float32, device="cpu"
    )
    return m, c, informe


@real
def test_real_la_carga_estricta_usa_los_81_tensores(ejemplo):
    m, c, informe = ejemplo
    assert informe == {
        "tensores_archivo": 81,
        "tensores_cargados": 81,
        "parametros_archivo": 395158784,
        "parametros_cargados": 395158784,
    }
    assert [(capa.ventana, capa.causal) for capa in m.layers] == [(2048, True)] * 5
    assert (m.theta, m.mask_id, m.top_k) == (1e7, 248077, 16)
    assert m.fc.weight.shape == (2048, 5 * 2048)
    assert all(torch.isfinite(t).all() for t in m.state_dict().values())


@real
def test_real_el_verificador_no_encuentra_nada(capsys):
    assert borrador_config.main([str(CKPT), "--num-speculative-tokens", "7"]) == 0
    salida = capsys.readouterr().out
    assert "el runner pide [20, 24, 28, 32, 36]" in salida
    assert "archivo: 81 tensores, 395158784 parametros, dtype ['BF16']" in salida


def _alterar(kv, filas):
    """Los K/V del contexto con esas posiciones cambiadas en todas las capas."""
    salida = []
    for k, v in kv:
        k, v = k.clone(), v.clone()
        k[filas], v[filas] = -k[filas], v[filas] + 1.0
        salida.append((k, v))
    return salida


@real
def test_real_el_bloque_es_finito_causal_y_no_lee_fuera_de_la_ventana(ejemplo):
    """Taps, embedding y lm_head al azar: se comprueba la estructura, no la calidad.

    El embedding y el lm_head traen 4096 filas del vocabulario con sus ids globales:
    los codigos del selector, que son del checkpoint, se indexan por esos ids. Por fc
    pasan 96 taps distintos, repartidos al azar entre las 2100 posiciones.
    """
    m, c, _ = ejemplo
    g = torch.Generator().manual_seed(0)
    ventana, T, a = 2048, 8, 2100
    filas = torch.randperm(c["vocab_size"], generator=g)[:4095]
    filas = torch.unique(torch.cat([filas, torch.tensor([m.mask_id])]))
    m.embed = 0.02 * torch.randn(filas.numel(), 2048, generator=g)
    m.lm_head = 0.02 * torch.randn(filas.numel(), 2048, generator=g)
    m.ids_embed = m.ids_lm_head = filas
    taps = torch.randn(96, 5, 2048, generator=g)
    pos = torch.arange(a)
    anclas = torch.tensor([a, a - 37])
    b_pos = anclas[:, None] + torch.arange(T)
    ids = torch.full_like(b_pos, m.mask_id)
    ids[:, 0] = filas[torch.tensor([10, 20])]
    idx = torch.arange(a).expand(2, -1).clone()
    idx[idx >= anclas[:, None]] = -1

    with torch.no_grad():
        feat = m.proyectar(taps)[torch.randint(0, 96, (a,), generator=g)]
        kv = m.kv_contexto(feat, pos)
        h = m(ids, b_pos, None, pos, idx, kv=kv)
        p = m.proponer(h[:, 1:], ids[:, 0])
        assert h.shape == (2, T, 2048) and torch.isfinite(h).all()
        assert p.tabla.shape == (2, T - 1, 16, 16) and torch.isfinite(p.tabla).all()
        assert torch.isfinite(p.unario).all()
        assert torch.isin(p.cand, filas).all() and torch.isin(p.camino, filas).all()

        # un ancla con las posiciones 0..a-2048 (no las ve) y a-2047 (la ultima)
        uno = (ids[:1], b_pos[:1], None, pos)
        ultima = a - ventana + 1
        hasta = torch.arange(ultima + 1)[None]
        h1 = m(*uno, hasta, kv=kv)
        lejos = _alterar(kv, torch.arange(ultima))
        _igual(m(*uno, hasta, kv=lejos), h1)
        _igual(m(*uno, torch.tensor([[ultima]]), kv=kv), h1)
        borde = _alterar(kv, torch.tensor([ultima]))
        assert (m(*uno, hasta, kv=borde) - h1)[:, 0].abs().max() > 1e-2

        for j in (1, 4, 7):
            otro = ids[:1].clone()
            otro[:, j] = filas[30]
            h2 = m(otro, *uno[1:], hasta, kv=kv)
            _igual(h2[:, :j], h1[:, :j])
            assert (h2[:, j] - h1[:, j]).abs().max() > 1e-2

        capa = m.layers[0]
        x = torch.randn(2, T, 2048, generator=g)
        delta = capa.attention_conv_proj(x).view(2, T, 2, capa.taps, capa.G)[:, :, 0]
        base = capa.attention_conv_base[0]
        args = (capa.G, capa.gs, capa.taps)
        por_bloque = borrador_ref.conv_bloque(x, delta, base, capa.taps, *args[:2])
        plano = borrador_ref.conv_aplanada(
            x.flatten(0, 1), delta.flatten(0, 1), base, T, *args
        )
        _igual(por_bloque, plano.view(2, T, -1))
        # con otro tamano de bloque la primera fila del segundo ya no es la misma
        mal = borrador_ref.conv_aplanada(
            x.flatten(0, 1), delta.flatten(0, 1), base, 2 * T, *args
        )
        assert (mal.view(2, T, -1)[1, 0] - por_bloque[1, 0]).abs().max() > 1e-3
    m.embed = m.lm_head = m.ids_embed = m.ids_lm_head = None


# --------------------- cruce con dflash2_torch.py del 27B ---------------------


def _cruzar(carpeta, n, anclas, T, tol):
    """El oculto y los logits de las dos implementaciones con los mismos pesos."""
    dueno = _suelto("dflash2_torch_27b", DUENO)
    m, c, _ = borrador_ref.cargar_borrador(carpeta, dtype=torch.float32, device="cpu")
    o, _, _ = dueno.cargar_borrador(carpeta, dtype=torch.float32, device="cpu")
    g = torch.Generator().manual_seed(11)
    filas = min(c["vocab_size"], 512)
    m.embed = o.embed = 0.05 * torch.randn(filas, c["hidden_size"], generator=g)
    m.lm_head = o.lm_head = 0.05 * torch.randn(filas, c["hidden_size"], generator=g)
    m.mask_id = o.mask_id = filas - 1
    feat, pos, ids, b_pos, idx = _pedido(m, anclas, n, T=T)
    with torch.no_grad():
        h_m, h_o = m(ids, b_pos, feat, pos, idx), o(ids, b_pos, feat, pos, idx)
        _igual(h_m, h_o, tol)
        _igual(m.logits(h_m), o.logits(h_o), tol)
    return float((h_m - h_o).abs().max()), float(h_o.abs().max())


@pytest.mark.skipif(not DUENO, reason="cruce opcional: falta Q4_DFLASH2_TORCH")
def test_cruce_con_el_dflash2_del_27b_en_un_borrador_no_causal(tmp_path):
    """dflash2_torch no tiene capas causales: se cruza con ``is_causal`` en falso."""
    d = _carpeta(tmp_path, _config(is_causal=False))
    _cruzar(str(d), 14, [12, 9], K + 1, 1e-5)


@real
@pytest.mark.skipif(not DUENO, reason="cruce opcional: falta Q4_DFLASH2_TORCH")
def test_cruce_con_el_dflash2_del_27b_con_los_pesos_del_ejemplo(tmp_path):
    """Los pesos reales con ``is_causal`` en falso: el config es lo unico que cambia."""
    c = json.loads((CKPT / "config.json").read_text())
    c["is_causal"] = False
    d = tmp_path / "no_causal"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(c))
    os.symlink(CKPT / "model.safetensors", d / "model.safetensors")
    _cruzar(str(d), 2100, [2090, 2050], 8, 1e-4)
