# SPDX-License-Identifier: Apache-2.0
"""La tuberia del checkpoint W4 de Qwen4 (PLAN fase 2).

``tools/idiotsavant/qwen4_looped/cuantizar_q4.py`` sobre el modelo chico fijo
(``tests/idiotsavant/datos/q4_chico``, 8 capas) escrito en tmp con la disposicion del
checkpoint publicado (``base.publicar``: prefijo ``model.language_model.``, expertos
fundidos, vision y MTP) y la tabla PLE en FP8 en otro directorio. Garantiza:

- lo que escribe se vuelve a leer con ``cuant.leer_lineal`` y ``cuant.leer_expertos``
  y da los pesos decuantizados que se midieron al cuantizar (el error de cada lineal
  y de cada experto del informe), con 9 tensores por experto, y que desrotados son el
  peso original con ese error; son los mismos bits que deja el simulador con la misma
  calibracion (las dos herramientas cuantizan con el mismo codigo);
- el resto va como en el BF16 (la PLE, los bytes FP8 con su escala), sin MTP, y el
  config.json es qwen4_exp con compressed-tensors (lo no cuantizado en ``ignore``),
  ``layer_types`` con ``full_attention`` (el nombre que conoce el fork) y el bloque de
  rotacion de entrada;
- cortar calibrar o cuantizar a mitad y relanzar da los mismos archivos que correr de
  corrido, y las Hessianas se borran al cuantizar cada capa;
- ``estado`` y ``ensayo`` no escriben nada, y ``ensayo`` falla con codigo 2 si algo
  no esta.

No prueba pesos reales, GPU, ni que vLLM cargue el checkpoint.

    python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_q4_cuantizar.py
"""

import importlib.util
import json
import pathlib
import sys
import types

import numpy as np
import pytest
import torch
from safetensors import safe_open

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_AQUI = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("q4_sim", _AQUI / "test_q4_simular.py")
pruebas = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pruebas)
base, sim, cuant = pruebas.base, pruebas.sim, pruebas.cuant
referencia = base.referencia
q4c = base.herramienta("cuantizar_q4")

N0 = "16"
CAPAS = pruebas.CAPAS_TOTAL
PREF = "model.language_model."


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


@pytest.fixture(scope="module")
def chico(tmp_path_factory):
    d = tmp_path_factory.mktemp("q4_cuant")
    modelo = base.modelo_chico()
    base.publicar(modelo, d / "bf16", d / "fp8")
    (d / "bf16" / "tokenizer.json").write_text("{}")
    servida(d)
    r = types.SimpleNamespace(dir=d, modelo=modelo)
    r.trabajo, r.salida = d / "trabajo", d / "salida"
    correr(r, "calibrar")
    correr(r, "cuantizar", "--conservar-hessianas")
    return r


def servida(d: pathlib.Path) -> pathlib.Path:
    """Un checkpoint "servido" como q4-w4: config y pesos propios, un archivo del
    procesador y el codigo del tokenizer como enlace a otro dir."""
    (d / "tok").mkdir()
    (d / "tok" / "tokenization_x.py").write_text("# tokenizer\n")
    s = d / "servida"
    s.mkdir()
    for n in ("config.json", "model.safetensors.index.json", "a.safetensors"):
        (s / n).write_text("{}")
    (s / "processor_config.json").write_text('{"p": 1}')
    (s / "tokenization_x.py").symlink_to(d / "tok" / "tokenization_x.py")
    return s


def comunes(chico, trabajo=None, salida=None):
    a = ["--modelo", str(chico.dir / "bf16"), "--ple", str(chico.dir / "fp8")]
    a += ["--servida-de", str(chico.dir / "servida")]
    a += ["--calib", str(pruebas.VENTANAS), "--dispositivo", "cpu"]
    a += ["--dtype", "fp32", "--micro", "1", "--apartar", "1", "--n0", N0]
    a += ["--trabajo", str(trabajo or chico.trabajo)]
    a += ["--adelanto", "99"]
    return a + ["--salida", str(salida or chico.salida), "--cada", "0.01"]


def correr(chico, etapa, *extra, trabajo=None, salida=None):
    return q4c.main([etapa, *comunes(chico, trabajo, salida), *extra])


def leer(ruta) -> dict:
    with safe_open(ruta, "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118


def test_el_checkpoint_se_relee_y_da_los_pesos_medidos(chico):
    cfg = chico.modelo.config
    pl = sim.Plan(sim.Receta(n0=float(N0)), cfg)
    capas = chico.modelo.model.layers
    for i, capa in enumerate(capas):
        t = leer(chico.salida / f"capa_{i:02d}.safetensors")
        info = json.loads(
            (chico.trabajo / f"capa_{i:02d}" / "informe.json").read_text()
        )
        pref = f"{PREF}layers.{i}."
        for nombre in pl.cuantizadas(cfg.layer_types[i]):
            if nombre in sim.EXPERTOS:
                continue
            Q, S = cuant.leer_lineal(t, pref + nombre)
            assert t[pref + nombre + ".weight_packed"].dtype == torch.int32
            W = capa.get_submodule(nombre).weight.detach()
            rot = pl.rotacion(nombre)
            Wr = W if rot is None else cuant.rotar(W, *rot)
            err = float(cuant.error_pesos(Wr, cuant.decuant(Q, S)))
            assert err == pytest.approx(info["error_pesos"][nombre], rel=1e-5)
            assert 0.02 < err < 0.3
            # Desrotado, el peso cuantizado es el original con el mismo error.
            Wd = cuant.decuant(Q, S)
            if rot is not None:
                Wd = cuant.desrotar(Wd, *rot)
            assert float(cuant.error_pesos(W, Wd)) == pytest.approx(err, rel=1e-4)
            assert pref + nombre + ".weight" not in t

        Qgu, Sgu, Qd, Sd = cuant.leer_expertos(t, pref + "mlp.experts")
        assert Qgu.shape == (8, 256, 128) and Qd.shape == (8, 128, 128)
        assert sum(".experts.3." in k for k in t) == 9
        for nombre, (Q, S), W in (
            ("mlp.experts.gate_up_proj", (Qgu, Sgu), capa.mlp.experts.gate_up_proj),
            ("mlp.experts.down_proj", (Qd, Sd), capa.mlp.experts.down_proj),
        ):
            Wr = cuant.rotar(W.detach(), *pl.rotacion(nombre))
            err = cuant.error_pesos(Wr, cuant.decuant(Q, S))
            medido = info["expertos"][nombre]["error_pesos"]
            np.testing.assert_allclose(err.numpy(), medido, rtol=1e-5)
        assert len(info["error_expertos"]) == 8
        assert 0 < info["error_capa"] < 1
        # Lo que no se cuantiza queda como en el BF16; el router y la compuerta del
        # compartido, como gate.R (leen la entrada rotada del MoE).
        compartido = capa.mlp.shared_expert_gate.weight.detach()
        rot = pl.rotacion("mlp.shared_expert_gate")
        esperado = cuant.rotar(compartido.float(), *rot).to(compartido.dtype)
        assert torch.equal(t[pref + "mlp.shared_expert_gate.weight"], esperado)
        hc = capa.attn_hyper_connection.input_mix_weight_up.weight.detach()
        assert torch.equal(
            t[pref + "attn_hyper_connection.input_mix_weight_up.weight"], hc
        )
        # Con --conservar-hessianas quedan; sin, se borran (ver retomar).
        assert (chico.trabajo / f"capa_{i:02d}" / "hess.pt").exists()


def test_mismos_bits_que_el_simulador(chico, tmp_path):
    """Con la misma calibracion, el simulador deja los mismos tensores W4."""
    mod = referencia.Modelo(chico.dir / "bf16", chico.dir / "fp8", "cpu", "fp32")
    r = sim.Receta(n0=float(N0))
    datos = sim.preparar_pesos(mod, chico.trabajo, tmp_path, r, range(CAPAS))
    for i in range(CAPAS):
        propio, _ = datos(i)
        t = leer(chico.salida / f"capa_{i:02d}.safetensors")
        assert len(propio) >= 3 * 5 + 3 * 3 + 9 * 8
        for k, v in propio.items():
            assert torch.equal(t[k], v), k


def test_resto_y_config(chico):
    salida = chico.salida
    indice = json.loads((salida / "model.safetensors.index.json").read_text())
    mapa = indice["weight_map"]
    assert not any(k.startswith("mtp.") for k in mapa)
    assert "model.visual.patch_embed.proj.weight" in mapa
    for k, f in mapa.items():
        assert (salida / f).exists(), k
    resto = {}
    for f in set(mapa.values()):
        if f.startswith("resto-"):
            resto.update(leer(salida / f))
    emb = chico.modelo.model.embed_tokens.weight.detach()
    assert torch.equal(resto[PREF + "embed_tokens.weight"], emb)
    assert torch.equal(resto["lm_head.weight"], chico.modelo.lm_head.weight.detach())
    # La PLE son los bytes FP8 oficiales con su escala, tal cual.
    ple = PREF + "layers.1.ple.ple_embedding.ngram_embedding."
    fp8 = leer(chico.dir / "fp8" / "ple-0.safetensors")
    clave = next(iter(fp8))
    assert resto[PREF + clave[len(PREF) :]].dtype == torch.float8_e4m3fn
    assert torch.equal(
        resto[PREF + clave[len(PREF) :]].view(torch.uint8), fp8[clave].view(torch.uint8)
    )
    assert ple + "weight_scale" in resto
    assert sum(k.startswith(ple + "shard_") for k in resto) == 4

    cfg = json.loads((salida / "config.json").read_text())
    assert cfg["model_type"] == "qwen4_exp"
    assert cfg["architectures"] == ["Qwen4ExpForConditionalGeneration"]
    assert cfg["text_config"]["model_type"] == "qwen4_exp_text"
    # El origen (guardado por transformers) dice indexed_attention; el fork, no.
    origen = json.loads((chico.dir / "bf16" / "config.json").read_text())
    assert "indexed_attention" in origen["text_config"]["layer_types"]
    fijo = json.loads((base.DATOS / "config.json").read_text())
    assert cfg["text_config"]["layer_types"] == fijo["layer_types"]
    qc = cfg["quantization_config"]
    assert qc["quant_method"] == "compressed-tensors"
    ign = set(qc["ignore"])
    assert {
        "lm_head",
        PREF + "layers.0.mlp.gate",
        PREF + "layers.1.ple.key_proj",
    } <= ign
    assert PREF + "layers.3.attn_hyper_connection.block_inject_weight" in ign
    assert "model.visual.patch_embed.proj" in ign
    assert not any("q_proj" in k or "experts" in k for k in ign)
    rot = cfg["residual_rotation"]
    assert rot["modo"] == "entrada_q4" and rot["semilla"] == cuant.SEMILLA
    assert rot["tp"] == 2 and rot["hc"] == "bf16"
    # Las claves que leen had_salidas.py y rot_down.py (27B) no aparecen.
    assert "had_entrada" not in rot and "bloque_down" not in rot
    bloques = {f: v["bloque"] for f, v in rot["familias"].items()}
    assert bloques == {
        "in_proj_qkvz": 128,
        "qkv_proj": 128,
        "indexer": 128,
        "moe": 128,
        "o_proj": 64,
        "out_proj": 64,
        "down_proj": 128,
    }
    pl = sim.Plan(sim.Receta(n0=float(N0)), chico.modelo.config)
    for fam, nombre in (("o_proj", "self_attn.o_proj"), ("moe", "mlp.gate")):
        b, sg = sim.rotacion_de_familia(rot["familias"][fam])
        b2, sg2 = pl.rotacion(nombre)
        assert b == b2 and torch.equal(sg, sg2)
    assert (salida / "tokenizer.json").exists()
    informe = json.loads((salida / "informe_q4.json").read_text())
    assert sorted(informe, key=int) == [str(i) for i in range(CAPAS)]


class Corta(referencia.Observador):
    def __init__(self, en):
        self.en = en

    def al_cargar(self, paso, modulo):
        if paso.nombre == self.en:
            raise KeyboardInterrupt


def _arbol(d: pathlib.Path) -> dict:
    return {
        str(p.relative_to(d)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(d.rglob("*"))
    }


def test_retomar_da_lo_mismo(chico, tmp_path, monkeypatch):
    trabajo, salida = tmp_path / "t", tmp_path / "s"
    a = q4c.argumentos().parse_args(["calibrar", *comunes(chico, trabajo, salida)])
    with pytest.raises(KeyboardInterrupt):
        q4c.calibrar(a, obs=[Corta("c02p0")])
    assert (trabajo / "ERROR_CALIBRAR").exists()
    assert sim.calibrada(trabajo, 1) and not sim.calibrada(trabajo, 2)
    # Cuantizar hace lo calibrado y para: la calibracion fallo.
    with pytest.raises(SystemExit, match="fallo"):
        correr(chico, "cuantizar", trabajo=trabajo, salida=salida)
    assert (trabajo / "capa_01" / "CUANTIZADA").exists()
    assert not (trabajo / "capa_01" / "hess.pt").exists()
    correr(chico, "calibrar", trabajo=trabajo, salida=salida)
    assert not (trabajo / "ERROR_CALIBRAR").exists()

    real = sim.cuantizar_capa

    def falla_en_3(capa, i, *args, **kw):
        if i == 3:
            raise RuntimeError("corte")
        return real(capa, i, *args, **kw)

    monkeypatch.setattr(sim, "cuantizar_capa", falla_en_3)
    with pytest.raises(RuntimeError, match="corte"):
        correr(chico, "cuantizar", trabajo=trabajo, salida=salida)
    monkeypatch.setattr(sim, "cuantizar_capa", real)
    correr(chico, "cuantizar", trabajo=trabajo, salida=salida)

    nuestros = sorted(p.name for p in salida.iterdir())
    assert nuestros == sorted(p.name for p in chico.salida.iterdir())
    for f in nuestros:
        if f.endswith(".safetensors"):
            a_, b_ = leer(salida / f), leer(chico.salida / f)
            assert a_.keys() == b_.keys()
            assert all(torch.equal(a_[k], b_[k]) for k in a_), f
        else:
            assert (salida / f).read_bytes() == (chico.salida / f).read_bytes(), f
    assert not any(trabajo.glob("capa_*/hess.pt"))


def test_estado_y_ensayo_no_escriben(chico, tmp_path, capsys):
    antes = {d: _arbol(d) for d in (chico.trabajo, chico.salida, chico.dir / "bf16")}
    q4c.main(["estado", "--trabajo", str(chico.trabajo), "--salida", str(chico.salida)])
    assert f"cuantizadas {CAPAS}/{CAPAS}" in capsys.readouterr().out
    q4c.main(["estado", "--json", "--trabajo", str(chico.trabajo)])
    e = json.loads(capsys.readouterr().out)
    assert e["calibradas"] == CAPAS and e["marcas"]["CALIBRACION_TERMINADA"]
    correr(chico, "ensayo")
    texto = capsys.readouterr().out
    assert "[ensayo] todo ok" in texto and "FALLA" not in texto
    assert texto.count("en memoria") == 2
    assert {d: _arbol(d) for d in antes} == antes

    # En directorios nuevos: no los crea. Con tokens fuera del vocabulario: codigo 2.
    nuevo_t, nuevo_s = tmp_path / "no" / "t", tmp_path / "no" / "s"
    q4c.main(["estado", "--trabajo", str(nuevo_t), "--salida", str(nuevo_s)])
    malo = tmp_path / "malo.npy"
    np.save(malo, np.full((3, 40), 10**6))
    argv = ["ensayo", *comunes(chico, nuevo_t, nuevo_s), "--calib", str(malo)]
    with pytest.raises(SystemExit) as fin:
        q4c.main(argv)
    assert fin.value.code == 2
    assert "FALLA calibracion" in capsys.readouterr().out
    assert not (tmp_path / "no").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["malo.npy"]


def test_lo_que_no_se_puede_servir_no_arranca(chico, tmp_path):
    t, s = tmp_path / "t", tmp_path / "s"
    for extra in (["--hc", "int8"], ["--router", "int8"]):
        with pytest.raises(SystemExit):
            correr(chico, "calibrar", *extra, trabajo=t, salida=s)
    argv = [x for x in comunes(chico, chico.trabajo, s) if x not in ("--n0", N0)]
    with pytest.raises(SystemExit, match="n0"):
        q4c.main(["cuantizar", *argv])


def test_la_clave_saltea_lo_hecho_y_rehace_lo_de_otra_receta(chico, tmp_path):
    """Retomar con la misma clave no reescribe nada; con otra receta (otro bloque de
    down_proj) rehace las capas, el armado y el config; sin Hessiana, corta."""
    t, s = tmp_path / "t", tmp_path / "s"
    correr(chico, "calibrar", trabajo=t, salida=s)
    correr(chico, "cuantizar", "--conservar-hessianas", trabajo=t, salida=s)
    clave = (t / "capa_00" / "CUANTIZADA").read_text()
    assert len(clave) == 64
    assert all(q4c.estado_capa(t, s, i, clave) == "hecha" for i in range(CAPAS))
    assert q4c.estado_capa(t, s, 0, "otra") == "rehacer"
    antes = _arbol(s)
    correr(chico, "cuantizar", "--conservar-hessianas", trabajo=t, salida=s)
    assert _arbol(s) == antes
    lm = safe_open(s / q4c.LM_HEAD, "pt")
    assert lm.metadata()["clave"] and lm.get_tensor("qweight").dtype == torch.int32

    correr(
        chico,
        "cuantizar",
        "--conservar-hessianas",
        "--bloque-down",
        "64",
        trabajo=t,
        salida=s,
    )
    nueva = (t / "capa_00" / "CUANTIZADA").read_text()
    assert nueva != clave
    despues = _arbol(s)
    for i in range(CAPAS):
        f = f"capa_{i:02d}.safetensors"
        assert despues[f] != antes[f], f
    assert despues[q4c.LM_HEAD] == antes[q4c.LM_HEAD]
    rot = json.loads((s / "config.json").read_text())["residual_rotation"]
    assert rot["familias"]["down_proj"]["bloque"] == 64

    (t / "capa_00" / "hess.pt").unlink()
    with pytest.raises(SystemExit, match="sin Hessiana"):
        correr(chico, "cuantizar", trabajo=t, salida=s)


def test_hc_w4a8_va_rotada_y_fuera_de_ignore(chico, tmp_path):
    """Con --hc w4a8 (apagado por defecto, G-HC) la HC se cuantiza con su R."""
    t, s = tmp_path / "t", tmp_path / "s"
    correr(chico, "calibrar", "--hc", "w4a8", trabajo=t, salida=s)
    correr(chico, "cuantizar", "--hc", "w4a8", trabajo=t, salida=s)
    cfg = json.loads((s / "config.json").read_text())
    ign = set(cfg["quantization_config"]["ignore"])
    assert not any("hyper_connection." in k for k in ign if ".layers." in k)
    fams = cfg["residual_rotation"]["familias"]
    assert fams["xn_attn"]["bloque"] == 512 and fams["up_attn"]["bloque"] == 128
    t0 = leer(s / "capa_00.safetensors")
    hc = f"{PREF}layers.0.attn_hyper_connection.input_mix_weight_down"
    Q, S = cuant.leer_lineal(t0, hc)
    W = chico.modelo.model.layers[0].attn_hyper_connection.input_mix_weight_down
    b, sg = sim.rotacion_de_familia(fams["xn_attn"])
    Wd = cuant.desrotar(cuant.decuant(Q, S), b, sg)
    assert 0.02 < float(cuant.error_pesos(W.weight.detach(), Wd)) < 0.3


def test_completar_trae_el_tokenizer_y_valida(chico, tmp_path, capsys):
    """El armado trae los no-pesos del servido (enlace como enlace, archivo copiado,
    sin pisar config ni pesos); `completar` lo hace sobre un checkpoint ya armado sin
    tocar pesos, indice ni clave, es idempotente y con un faltante da MAL y corta."""
    s, srv = chico.salida, chico.dir / "servida"
    tok = s / "tokenization_x.py"
    assert tok.is_symlink() and tok.resolve() == (chico.dir / "tok/tokenization_x.py")
    assert json.loads((s / "processor_config.json").read_text()) == {"p": 1}
    assert "residual_rotation" in json.loads((s / "config.json").read_text())
    assert not (s / "a.safetensors").exists()
    assert q4c.faltan(s, srv) == []

    copia = tmp_path / "s"
    copia.mkdir()
    for p in s.iterdir():
        if p.name not in ("tokenization_x.py", "processor_config.json"):
            (copia / p.name).symlink_to(p)
    antes = _arbol(copia)
    q4c.main(
        [
            "completar",
            "--trabajo",
            str(chico.trabajo),
            "--salida",
            str(copia),
            "--servida-de",
            str(srv),
        ]
    )
    assert "traidos ahora: processor_config.json tokenization_x.py" in (
        capsys.readouterr().out
    )
    despues = _arbol(copia)
    assert {k: despues[k] for k in antes} == antes
    assert (copia / "tokenization_x.py").read_text() == "# tokenizer\n"
    q4c.main(
        [
            "completar",
            "--trabajo",
            str(chico.trabajo),
            "--salida",
            str(copia),
            "--servida-de",
            str(srv),
        ]
    )
    assert "traidos ahora: ninguno" in capsys.readouterr().out
    assert _arbol(copia) == despues

    (copia / "processor_config.json").unlink()
    (copia / "processor_config.json").symlink_to(tmp_path / "no_existe")
    with pytest.raises(SystemExit, match="processor_config.json"):
        q4c.main(
            [
                "completar",
                "--trabajo",
                str(chico.trabajo),
                "--salida",
                str(copia),
                "--servida-de",
                str(srv),
            ]
        )
    with pytest.raises(SystemExit):
        q4c.main(["completar", "--trabajo", str(chico.trabajo), "--salida", str(copia)])


def test_fila_codigo(monkeypatch, capsys):
    """Arbol limpio: ok; sucio: AVISO y sigue; sucio con --exigir-limpio: corta."""
    import llaves_q4

    estado = {"commit": "abc1234", "sucio": 0, "cambios": []}
    monkeypatch.setattr(llaves_q4, "estado_codigo", lambda: estado)
    assert sim.revisar_codigo(None, True)["commit"] == "abc1234"
    assert "ok  commit abc1234 arbol limpio" in capsys.readouterr().out
    estado.update(sucio=1, cambios=["x.py"])
    sim.revisar_codigo(None, False)
    assert "AVISO commit abc1234 con cambios sin commitear: x.py" in (
        capsys.readouterr().out
    )
    with pytest.raises(SystemExit, match="exigir-limpio"):
        sim.revisar_codigo(None, True)


def test_calibrar_hasta_una_capa_guarda_entradas_y_tiempos(chico, tmp_path):
    """--capas-hasta calibra solo las primeras capas sin esperar a cuantizar;
    --guardar-entradas deja la entrada del MLP y el ruteo de las capas pedidas, y la
    entrada es la que ve el router (sus top-k salen de ella); tiempos.tsv tiene una
    fila por capa con la cuenta y la espera."""
    t = tmp_path / "t"
    correr(chico, "calibrar", "--capas-hasta", "2", "--guardar-entradas", "1:2",
           trabajo=t, salida=tmp_path / "s")
    assert (t / "capa_01" / "CALIBRADA").exists()
    assert not (t / "capa_01" / "hess.pt").exists()
    cuentas = json.loads((t / "capa_01" / "tokens_por_experto.json").read_text())
    assert sum(next(iter(cuentas.values()))) > 0
    assert not (t / "capa_02").exists()
    x = np.load(t / "entradas" / "c01_mlp.npy")
    idx = np.load(t / "entradas" / "c01_indices.npy")
    w = np.load(t / "entradas" / "c01_pesos.npy")
    cfg = chico.modelo.config.get_text_config()
    N, L = np.load(pruebas.VENTANAS).shape
    assert x.shape == (2, L, cfg.hidden_size) and np.isfinite(x).all()
    assert idx.shape == w.shape == (2, L, cfg.num_experts_per_tok)
    assert idx.min() >= 0 and idx.max() < cfg.num_experts
    gate = chico.modelo.model.layers[1].mlp.gate
    logits = torch.from_numpy(x.astype(np.float32)).reshape(-1, x.shape[-1]) @ \
        gate.weight.float().T
    top = logits.topk(cfg.num_experts_per_tok, -1).indices.sort(-1).values
    igual = (top.numpy() == np.sort(idx.reshape(-1, idx.shape[-1]), -1)).all(-1)
    assert igual.mean() > 0.9
    filas = (t / "tiempos.tsv").read_text().splitlines()
    assert filas[0].startswith("paso\t") and [f.split("\t")[0] for f in filas[1:]] == [
        "c00p0", "c01p0"]


def test_capa_expertos_con_entradas_guardadas(chico, tmp_path, capsys, monkeypatch):
    """capa_expertos_q4 sobre las entradas que deja calibrar --guardar-entradas:
    una fila por variante y grupo, errores en (0, 1), y rotar cambia el resultado."""
    t = tmp_path / "t"
    correr(chico, "calibrar", "--capas-hasta", "2", "--guardar-entradas", "1:3",
           trabajo=t, salida=tmp_path / "s")
    ce = base.herramienta("capa_expertos_q4")
    tsv = tmp_path / "c01.tsv"
    monkeypatch.setattr(sys, "argv", [
        "capa_expertos_q4", "--modelo", str(chico.dir / "bf16"),
        "--entradas", str(t / "entradas"), "--capa", "1", "--eval", "1",
        "--calib", "2", "--flacos", "2", "--al-azar", "2", "--tokens-todos", "40",
        "--variantes", "w4", "w4_est", "w4_propia", "r", "--salida", str(tsv)])
    ce.main()
    filas = referencia.leer_tsv(tsv)
    assert [(f["variante"], f["grupo"]) for f in filas] == [
        (v, g) for v in ("w4", "w4_est", "w4_propia", "r") for g in ("todos", "flacos")]
    for f in filas:
        for c in ("gate_up", "down", "bloque"):
            assert 0 < float(f[c]) < 1, f
    assert filas[0]["gate_up"] != filas[-2]["gate_up"]


def test_calibrar_dos_veces_da_los_mismos_bits(chico, tmp_path):
    """Nivel 1 de determinismo: dos calibraciones iguales dejan las mismas huellas
    de los estados de cada paso y de las Hessianas de cada capa."""
    huellas = []
    for k in range(2):
        t = tmp_path / f"t{k}"
        correr(chico, "calibrar", "--capas-hasta", "2", trabajo=t,
               salida=tmp_path / f"s{k}")
        hess = [(t / f"capa_{i:02d}" / "hess.sha256").read_text() for i in range(2)]
        estados = (t / "corrida" / "huellas.tsv").read_text()
        assert estados.count("\n") >= 3
        plan = json.loads((t / "plan.json").read_text())
        assert plan["determinismo"]["hilos"] == 8
        huellas.append((hess, estados))
    assert huellas[0] == huellas[1]


def test_calibrar_y_cuantizar_a_la_vez_dan_lo_mismo(chico, tmp_path):
    """El camino de la corrida completa: calibrar y cuantizar al mismo tiempo (la
    calibracion espera con --adelanto 1 a que se cuantice), con los ajustes de
    determinismo, dan los mismos tensores que uno despues del otro."""
    import threading

    t, s = tmp_path / "t", tmp_path / "s"
    args = [*comunes(chico, t, s)]
    args[args.index("--adelanto") + 1] = "1"
    hilo = threading.Thread(target=q4c.main, args=(["calibrar", *args],))
    hilo.start()
    q4c.main(["cuantizar", *args])
    hilo.join()
    for i in range(CAPAS):
        a = leer(s / f"capa_{i:02d}.safetensors")
        b = leer(chico.salida / f"capa_{i:02d}.safetensors")
        assert a.keys() == b.keys()
        for k in a:
            assert torch.equal(a[k], b[k]), (i, k)
        assert not (t / f"capa_{i:02d}" / "hess.pt").exists()
        assert (t / f"capa_{i:02d}" / "hess.sha256").exists()


def test_reusar_expertos_copia_los_w4_y_cuantiza_el_resto(chico, tmp_path):
    """``--reusar-expertos`` (vueltas del RSI del repo del modelo): los expertos de
    cada capa salen bit a bit del checkpoint dado, sin su GPTQ, y las demas lineales
    se cuantizan con la calibracion de ``--trabajo``. Con una fuente de expertos
    alterada se ve que se copian (no se recalculan); con la fuente original, la
    salida es la misma que la de la corrida completa. La clave cambia con la opcion:
    una capa hecha sin ella se rehace."""
    import shutil

    fuente = tmp_path / "fuente"
    shutil.copytree(chico.salida, fuente)
    pref = f"{PREF}layers.0.mlp.experts"
    tens = leer(fuente / "capa_00.safetensors")
    clave_e = sorted(k for k in tens if k.startswith(pref))[0]
    tens[clave_e] = torch.zeros_like(tens[clave_e])
    cuant.guardar(tens, str(fuente / "capa_00.safetensors"))
    for nombre, origen in (("alterada", fuente), ("original", chico.salida)):
        t, s = tmp_path / f"t_{nombre}", tmp_path / f"s_{nombre}"
        shutil.copytree(chico.trabajo, t)
        correr(chico, "cuantizar", "--conservar-hessianas", "--reusar-expertos",
               str(origen), trabajo=t, salida=s)
        for i in range(CAPAS):
            a = leer(s / f"capa_{i:02d}.safetensors")
            b = leer(origen / f"capa_{i:02d}.safetensors")
            c = leer(chico.salida / f"capa_{i:02d}.safetensors")
            assert a.keys() == c.keys()
            for k in a:
                if ".mlp.experts" in k:
                    assert torch.equal(a[k], b[k]), (nombre, i, k)
                else:
                    assert torch.equal(a[k], c[k]), (nombre, i, k)
            info = json.loads((t / f"capa_{i:02d}" / "informe.json").read_text())
            assert info["expertos"] == "reusados"
    assert not torch.equal(leer(tmp_path / "s_alterada" / "capa_00.safetensors")[
        clave_e], leer(chico.salida / "capa_00.safetensors")[clave_e])
