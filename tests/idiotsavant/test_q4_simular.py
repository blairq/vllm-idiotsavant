# SPDX-License-Identifier: Apache-2.0
"""Simulacion W4A8 de Qwen4 sobre la referencia capa por capa (PLAN fase 1).

``tools/idiotsavant/qwen4_looped/simular_w4a8.py`` sobre el modelo chico fijo
(``tests/idiotsavant/datos/q4_chico``: 8 capas, anchos de 128, el grupo de GPTQ), sus
ventanas guardadas y el sidecar de ``test_q4_loop.py`` (nucleo 2:6). La unica
excepcion es sk44, que necesita la QSA con la geometria literal de su kernel: se
deriva aparte del config fijo (``modelo_sk44``). Garantiza:

- con todo apagado la simulacion es la referencia, bit a bit; con solo la rotacion,
  la misma cuenta (la rotacion es exacta), tambien con el loop;
- cada interruptor cambia la entrada de las lineales que dice y de ninguna otra
  (rotacion por familia, router, indexer, HC, escala estatica, nucleo en fp16, int8);
- KV int8 deja igual todo lo anterior a la primera capa de atencion y mide su error;
  la atencion entera de sk44 emulada da la de float con un error del orden del de su
  emulador (geometria real de la QSA: 16 cabezas, 2 de KV, dim 256);
- la receta entera por la linea de comandos: calibra, cuantiza, simula, informa KL y
  NLL contra el .npz de la referencia y escribe la tabla por paso;
- con loop, las Hessianas del nucleo suman solo la pasada 0 o todas segun se pida.

No prueba pesos reales, GPU ni que los numeros de error sean los del 35B.

    python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_q4_simular.py
"""

import dataclasses
import importlib.util
import json
import pathlib
import sys
import types

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_AQUI = pathlib.Path(__file__).resolve().parent


def _prueba(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, _AQUI / f"test_{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base = _prueba("q4_referencia")
con_loop = _prueba("q4_loop")
q4 = base.q4
referencia = base.referencia
sim = base.herramienta("simular_w4a8")
loop = base.herramienta("loop")
cuant = sim.cuant

N, L, MICRO, APARTAR = 3, 40, 1, 1
NUCLEO, MEZCLA = (con_loop.INI, con_loop.FIN), con_loop.MEZCLA
CAPAS_TOTAL = 8
ULTIMA = f"c{CAPAS_TOTAL - 1:02d}p0"
VENTANAS = base.DATOS / "ventanas.npy"


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


@pytest.fixture(scope="module")
def chico(tmp_path_factory):
    d = tmp_path_factory.mktemp("q4_sim")
    ids = base.ventanas()
    mod = referencia.Modelo(base.DATOS, None, "cpu", "fp32")
    pasos = referencia.plan_base(CAPAS_TOTAL)
    todos = [p.nombre for p in pasos]
    ref = referencia.Corrida(mod, ids, d / "ref", pasos, micro=MICRO, conservar=todos)
    return types.SimpleNamespace(
        dir=d, mod=mod, ids=ids, pasos=pasos, todos=todos, ref=ref.correr()
    )


APAGADO = dict(pesos="fp", a8=False, rotar=(), kv="fp")


def simular(chico, trabajo, receta, datos=None, pasos=None, extra=None, obs=()):
    c, s = sim.simular(
        chico.mod,
        chico.ids,
        pasos or chico.pasos,
        extra or {},
        "T1",
        receta,
        trabajo,
        MICRO,
        datos,
        obs,
        conservar=[p.nombre for p in pasos or chico.pasos],
    )
    return c, s


def estado(c, nombre):
    return np.array(c.estado(nombre))


def test_todo_apagado_es_la_referencia_y_la_rotacion_es_exacta(chico, tmp_path):
    receta = sim.Receta(**APAGADO)
    c, _ = simular(chico, tmp_path / "a", receta)
    np.testing.assert_array_equal(estado(c, ULTIMA), estado(chico.ref, ULTIMA))
    np.testing.assert_array_equal(
        c.final(k=5)["top_lp"], chico.ref.final(k=5)["top_lp"]
    )

    # Rotar todas las familias (pesos W R, entradas R^T x) no cambia la cuenta.
    rotada = sim.Receta(**{**APAGADO, "rotar": sim.ROTABLES})
    c, _ = simular(chico, tmp_path / "r", rotada)
    for paso in chico.todos:
        ref = estado(chico.ref, paso)
        delta = np.abs(estado(c, paso) - ref).max() / np.abs(ref).max()
        assert 0 < delta < 1e-4, paso


def _nombres(cfg, i):
    """Cada lineal de la capa i con el ancho de su entrada."""
    with torch.device("meta"):
        capa = q4.Qwen4MoeTextDecoderLayer(cfg, i)
    tipo = cfg.layer_types[i]
    out = {"mlp.experts.gate_up_proj": cfg.hidden_size}
    out["mlp.experts.down_proj"] = cfg.moe_intermediate_size
    out["mlp.gate"] = cfg.hidden_size
    for n in sim.LINEALES[tipo] + sim.COMPARTIDO + sim.HC + ("mlp.shared_expert_gate",):
        out[n] = capa.get_submodule(n).in_features
    return out


CAPAS = (0, 1, 3, 7)
SALIDA_HC = {
    *sim.LINEALES["linear_attention"][:4],
    *sim.LINEALES["full_attention"][:3],
    sim.INDEXER,
    "mlp.experts.gate_up_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
}


@pytest.mark.parametrize(
    ("cambio", "esperado"),
    [
        (
            {"rotar": tuple(f for f in sim.ROTABLES if f != "moe")},
            {
                "mlp.experts.gate_up_proj",
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert.up_proj",
                # El router lee la misma entrada rotada (gate.R, sin int8).
                "mlp.gate",
                "mlp.shared_expert_gate",
            },
        ),
        (
            {"rotar": tuple(f for f in sim.ROTABLES if f != "down_proj")},
            {
                "mlp.experts.down_proj",
                "mlp.shared_expert.down_proj",
            },
        ),
        (
            {"rotar": tuple(f for f in sim.ROTABLES if f != "o_proj")},
            {
                "self_attn.o_proj",
            },
        ),
        ({"router": "int8"}, {"mlp.gate", "mlp.shared_expert_gate"}),
        ({"indexer": "fp16"}, {sim.INDEXER}),
        ({"hc": "int8"}, set(sim.HC)),
        ({"hc": "w4a8"}, set(sim.HC)),
        ({"escala_hc": "estatica"}, SALIDA_HC),
    ],
)
def test_cada_interruptor_cambia_lo_suyo(chico, cambio, esperado):
    """Misma x, receta con y sin el interruptor: cambia la entrada de esas lineales
    (en todas las capas que las tienen) y de ninguna otra."""
    cfg = chico.mod.cfg
    g = torch.Generator().manual_seed(0)
    escalas = {f: (3.0, 2.0) for f in ("in_proj_qkvz", "qkv_proj", "moe")}
    base_r = sim.Receta(pesos="fp", kv="fp")
    otra = sim.Receta(**{**dataclasses.asdict(base_r), **cambio})
    a, b = sim.Simulador(base_r, cfg), sim.Simulador(otra, cfg)
    a.escalas = b.escalas = escalas
    for i in CAPAS:
        cambian = set()
        for nombre, ancho in _nombres(cfg, i).items():
            x = torch.randn(6, ancho, generator=g)
            ya, yb = a.transformar(i, nombre, x), b.transformar(i, nombre, x)
            ya, yb = x if ya is None else ya, x if yb is None else yb
            if not torch.equal(ya, yb):
                cambian.add(nombre)
        assert cambian == esperado & set(_nombres(cfg, i)), (i, cambio)


def test_int8_por_token_estatico_y_nucleo_fp16(chico):
    cfg = chico.mod.cfg
    g = torch.Generator().manual_seed(1)
    x = 3 * torch.randn(5, 128, generator=g)
    x[0] *= 10

    # Por token: cada fila en su grilla, con su maximo en 127 escalones.
    s = sim.Simulador(sim.Receta(pesos="fp", kv="fp", rotar=()), cfg)
    y = s.transformar(0, "linear_attn.in_proj_qkv", x)
    e = x.abs().amax(-1, keepdim=True) / 127
    assert torch.allclose(y / e, (y / e).round(), atol=1e-4)
    assert torch.allclose(y.abs().amax(-1, keepdim=True), x.abs().amax(-1, True))

    # Estatica: una escala para todas las filas, la calibrada; satura arriba.
    r = sim.Receta(pesos="fp", kv="fp", rotar=(), escala_hc="estatica")
    s = sim.Simulador(r, cfg)
    s.escalas = {"in_proj_qkvz": (12.7, 99.0)}
    y = s.transformar(0, "linear_attn.in_proj_qkv", x)
    assert torch.allclose(y / 0.1, (y / 0.1).round(), atol=1e-4)
    assert float(y.abs().max()) == pytest.approx(12.7)
    # out_proj no lee la salida de la HC: sigue por token.
    y = s.transformar(0, "linear_attn.out_proj", x)
    assert torch.allclose(y.abs().amax(-1), x.abs().amax(-1))

    # Nucleo en fp16: sin int8 en sus capas (la rotacion sigue), int8 afuera.
    r = sim.Receta(pesos="fp", kv="fp", core_fp16=True, nucleo=NUCLEO)
    s = sim.Simulador(r, cfg)
    rot = s.plan.rotacion("linear_attn.in_proj_qkv")
    adentro = s.transformar(NUCLEO[0], "linear_attn.in_proj_qkv", x)
    assert torch.allclose(adentro, cuant.rotar(x, *rot))
    afuera = s.transformar(0, "linear_attn.in_proj_qkv", x)
    assert torch.allclose(afuera, cuant.q8(cuant.rotar(x, *rot), nucleo=True))
    with pytest.raises(ValueError, match="nucleo"):
        sim.Receta(pesos="fp", core_fp16=True)
    with pytest.raises(ValueError, match="n0"):
        sim.Receta()


def test_kv_int8_solo_toca_la_atencion(chico, tmp_path):
    c, s = simular(chico, tmp_path, sim.Receta(**{**APAGADO, "kv": "int8"}))
    for p in ("c00p0", "c01p0", "c02p0"):
        np.testing.assert_array_equal(estado(c, p), estado(chico.ref, p))
    assert not np.array_equal(estado(c, "c03p0"), estado(chico.ref, "c03p0"))
    fila = sim.tabla(s)[3]
    assert fila["tipo"] == "indexed_attention"
    assert 1e-4 < fila["error_atencion"] < 0.05
    # El indexer no cambio: su top-k es el de float.
    assert fila["solapamiento_topk"] == 1.0


def test_solapamiento():
    ref = torch.tensor([[[0, 1, 2, -1], [3, 4, -1, -1]]])
    otro = torch.tensor([[[2, 1, 5, -1], [-1, -1, -1, 4]]])
    assert sim.solapamiento(otro, ref, 6) == (3, 5)
    assert sim.solapamiento(ref, ref, 6) == (5, 5)


def modelo_sk44(d):
    """La QSA del modelo fijo con la geometria literal del kernel sk44 (16 cabezas,
    2 de KV, dim 256), que el fijo no tiene: unico modelo aparte, derivado de su
    config en 4 capas (3 GDN + 1 QSA) con pesos al azar y escrito en tmp."""
    d_cfg = base.config_chica().to_dict()
    d_cfg.update(
        num_hidden_layers=4,
        layer_types=d_cfg["layer_types"][:4],
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=64,
    )
    modelo = q4.Qwen4MoeForCausalLM(q4.Qwen4MoeTextConfig(**d_cfg)).eval()
    fijo = base.modelo_chico().state_dict()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for nombre, p in modelo.named_parameters():
            if nombre in fijo and fijo[nombre].shape == p.shape:
                p.copy_(fijo[nombre])
            else:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5)
    modelo.save_pretrained(d)
    return referencia.Modelo(d, None, "cpu", "fp32")


def test_sk44_contra_float(tmp_path):
    """La QSA con la geometria real y la atencion entera emulada de sk44."""
    mod = modelo_sk44(tmp_path / "m")
    ids = base.ventanas(1, 24)
    pasos = referencia.plan_base(4)
    receta = sim.Receta(**{**APAGADO, "kv": "sk44"})
    c, s = sim.simular(mod, ids, pasos, {}, "T1", receta, tmp_path / "s", 1, None)
    fila = sim.tabla(s)[3]
    # Del orden de lo medido en test_sk44_emu.py (cotas de 8e-3 a 3.5e-2 por fila).
    assert 1e-4 < fila["error_atencion"] < 3e-2
    ref = referencia.Corrida(mod, ids, tmp_path / "r", pasos, micro=1).correr()
    delta = np.abs(estado(c, "c03p0") - estado(ref, "c03p0")).max()
    assert 0 < delta < 0.5


def _calibrar(chico, base_dir, receta, pasos=None, extra=None, etiqueta="T1"):
    sim.calibrar(
        chico.mod,
        chico.ids,
        pasos or chico.pasos,
        extra or {},
        etiqueta,
        base_dir,
        receta,
        MICRO,
        APARTAR,
    )


def test_receta_entera_por_linea_de_comandos(chico, tmp_path, monkeypatch, capsys):
    ref = tmp_path / "ref.npz"
    argv = ["simular_w4a8.py", "--modelo", str(chico.mod.dir), "--dispositivo", "cpu"]
    argv += ["--ventanas", str(VENTANAS), "--dtype", "fp32"]
    argv += ["--micro", str(MICRO), "--k", "10"]
    monkeypatch.setattr(
        sys, "argv", ["referencia.py", *argv[1:], "--trabajo", str(tmp_path / "r")]
    )
    sys.argv += ["--salida", str(ref)]
    referencia.main()
    tabla = tmp_path / "capas.tsv"
    argv += ["--calib", str(VENTANAS), "--trabajo", str(tmp_path)]
    argv += ["--apartar", str(APARTAR)]
    argv += ["--ref", str(ref), "--tabla", str(tabla), "--n0", "16"]
    argv += ["--hc", "w4a8", "--escala-hc", "estatica", "--salida"]
    argv += [str(tmp_path / "sim.npz")]
    monkeypatch.setattr(sys, "argv", argv)
    sim.main()
    texto = capsys.readouterr().out
    kl = float(texto.split("KL(ref||esta) ")[1].split()[0])
    assert 1e-4 < kl < 2.0
    filas = referencia.leer_tsv(tabla)
    assert [f["paso"] for f in filas] == chico.todos
    for f in filas:
        assert 0 < float(f["error_local"]) < 1
        assert 0 < float(f["error_pesos_max"]) < 0.3
        assert 0 < float(f["expertos_mediana"]) <= float(f["expertos_max"])
    assert 0 < float(filas[3]["solapamiento_topk"]) <= 1
    assert float(filas[3]["error_atencion"]) > 0
    # La HC fue en W4 (tiene su Hessiana y sus pesos empaquetados).
    pesos = next(tmp_path.glob("pesos_*"))
    t = cuant.cargar(str(pesos / "pesos_00.safetensors"))
    hc = "attn_hyper_connection.input_mix_weight_up"
    assert f"{sim.PREF}layers.0.{hc}.weight_packed" in t
    assert np.load(tmp_path / "sim.npz")["top_ids"].shape == (N, L - 1, 10)

    # Sin --n0 no arranca (el encogimiento no tiene valor por defecto).
    monkeypatch.setattr(sys, "argv", [a for a in argv if a not in ("--n0", "16")])
    with pytest.raises(SystemExit):
        sim.main()


def test_hessianas_del_nucleo_con_loop(chico, tmp_path):
    ad = con_loop.sidecar(tmp_path / "ad", 2)
    a = types.SimpleNamespace(adaptador=str(ad), pasadas=0)
    pasos, extra, etiqueta = loop.preparar(a, chico.mod)
    assert sim.nucleo_de(pasos) == NUCLEO
    acs, cfg = {}, chico.mod.cfg
    for modo in ("0", "todas"):
        r = sim.Receta(pesos="fp", escala_hc="estatica", hess_pasadas=modo)
        _calibrar(chico, tmp_path / modo, r, pasos, extra, etiqueta)
        acs[modo] = {
            i: sim.Acumulador.cargar(sim.dir_capa(tmp_path / modo, i) / "hess.pt", cfg)
            for i in range(CAPAS_TOTAL)
        }
    for i in range(CAPAS_TOTAL):
        h0, ht = acs["0"][i], acs["todas"][i]
        en_nucleo = NUCLEO[0] <= i < NUCLEO[1]
        assert ht.pasos == ([f"c{i:02d}p0", f"c{i:02d}p1"] if en_nucleo else h0.pasos)
        n0, nt = h0.planas["moe"].n, ht.planas["moe"].n
        assert nt == (2 * n0 if en_nucleo else n0)
        assert torch.equal(h0.planas["moe"].H, ht.planas["moe"].H) != en_nucleo
        assert h0.apartada["x"].shape == (APARTAR, L, 4 * 128)
    # La coda calibra con la ultima pasada (la unica que la corre).
    assert acs["0"][7].pasos == ["c07p1"]

    # Con loop y todo apagado, la simulacion es la corrida de loop.py.
    ref = referencia.Corrida(
        chico.mod, chico.ids, tmp_path / "ref", pasos, micro=MICRO, extra=extra
    ).correr()
    c, _ = simular(
        chico, tmp_path / "sim", sim.Receta(**APAGADO), pasos=pasos, extra=extra
    )
    np.testing.assert_array_equal(estado(c, "c07p1"), estado(ref, "c07p1"))


def test_soltar_rompe_el_ciclo_de_los_expertos(chico):
    """`enganchar` deja a los expertos apuntandose a si mismos (C2 se quedo sin
    placa): sin `romper_ciclos` solo el gc los libera; con, se van al soltarlos."""
    import gc
    import weakref

    paso = referencia.Paso("c00p0", "capa", 0, 0, ())
    gc.disable()
    try:
        vivos = []
        for romper in (False, True):
            with torch.device("meta"):
                capa = q4.Qwen4MoeTextDecoderLayer(chico.mod.cfg, 0)
            referencia.enganchar(capa, paso, [])
            ref = weakref.ref(capa.mlp.experts)
            if romper:
                sim.romper_ciclos(capa)
            del capa
            vivos.append(ref() is not None)
    finally:
        gc.enable()
    gc.collect()
    assert vivos == [True, False]


def test_pesos_de_checkpoint_sin_rotar_y_rotado(chico, tmp_path):
    """--pesos-de acepta un checkpoint sin bloque de rotacion con la receta sin
    rotar (el servido hoy) y corta si la receta pide rotar."""
    import json

    cfg = chico.mod.cfg
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {}}))
    (tmp_path / "informe_q4.json").write_text("{}")
    sin = sim.Receta(n0=64.0, rotar=(), router_rot=False, kv="fp", a8=False)
    assert sim.bloque_rotacion(sim.Plan(sin, cfg))["familias"] == {}
    sim.datos_de_checkpoint(tmp_path, sin, cfg)
    with pytest.raises(SystemExit, match="residual_rotation"):
        sim.datos_de_checkpoint(tmp_path, sim.Receta(n0=64.0), cfg)


def test_mascara_de_respuesta_plana_pasa_tal_cual():
    """La mascara 2-D de mascara_respuesta_q4.py (bool [N, L-1]) pasa tal cual; la
    vieja por conteo sigue igual; una 2-D de otra forma es error."""
    m = np.zeros((2, 7), bool)
    m[0, 3:5] = m[1, 6] = True
    assert (referencia.mascara_respuesta(2, 8, m) == m).all()
    assert referencia.mascara_respuesta(2, 8, np.array([2, 0]))[0, 5:].all()
    with pytest.raises(ValueError):
        referencia.mascara_respuesta(2, 9, m)


def test_precision_mixta_y_lm_head(chico, tmp_path):
    """--pesos-bf16 todas con W4 en el resto (aca ninguno) es la referencia; int8
    toca los pesos y nada mas; --lm-head cambia solo los logits; las huellas de las
    recetas de antes no cambian."""
    vacio = lambda i: ({}, {})  # noqa: E731
    mixta = dict(APAGADO, pesos="w4", n0=16.0)
    r = sim.Receta(**mixta, pesos_bf16=("todas",))
    c, _ = simular(chico, tmp_path / "b", r, datos=vacio)
    np.testing.assert_array_equal(estado(c, ULTIMA), estado(chico.ref, ULTIMA))

    r = sim.Receta(**mixta, pesos_int8=("todas",))
    c, _ = simular(chico, tmp_path / "i", r, datos=vacio)
    # El modelo chico (pesos al azar) amplifica: 0,65 % de error de peso da ~30 %.
    ref = estado(chico.ref, ULTIMA)
    delta = np.linalg.norm(estado(c, ULTIMA) - ref) / np.linalg.norm(ref)
    assert 0 < delta < 0.6
    W = chico.mod.capa(0).mlp.experts.gate_up_proj.data
    fila = float((sim.rtn_int8_grupo(W, "fila") - W).norm() / W.norm())
    g128 = float((sim.rtn_int8_grupo(W, "128") - W).norm() / W.norm())
    assert 0 < g128 <= fila < 0.01
    with pytest.raises(ValueError):
        sim.Receta(**mixta, pesos_bf16=("qkv",), pesos_int8=("densas",))
    r = sim.Receta(**mixta, pesos_bf16=("o_proj",), pesos_capas="3:4")
    assert r.mixta_en(3) == ({"self_attn.o_proj"}, set())
    assert r.mixta_en(7) == (set(), set())

    r = sim.Receta(**APAGADO, lm_head="int4a8")
    c, _ = simular(chico, tmp_path / "l", r)
    np.testing.assert_array_equal(estado(c, ULTIMA), estado(chico.ref, ULTIMA))
    a, b = c.final(k=5)["top_lp"], chico.ref.final(k=5)["top_lp"]
    assert not np.array_equal(a, b)
    assert np.abs(a.astype(np.float32) - b).max() < 1.0

    assert sim.clave_receta(sim.Receta(n0=64.0)) == {
        k: v
        for k, v in dataclasses.asdict(sim.Receta(n0=64.0)).items()
        if k not in {"hc_lectura", "hc_lectura_capas", "hc_ruido", "hc_correccion",
                     "pesos_bf16", "pesos_int8", "int8_grupo", "pesos_capas",
                     "lm_head", "lm_head_pesos", "rotar_capas", "a8_servido",
                     "atencion_bf16", "ple", "ple_original", "ple_codigos",
                     "ple_proy"}
    }


def test_lm_head_servido():
    """La cuenta de lm_head_int4.py: q = round(w / (amax/7)) en [-8, 7] por grupo de
    128; int4a8 lleva la escala a int16 contra el maximo de cada placa."""
    g = torch.Generator().manual_seed(0)
    W = (torch.randn(512, 256, generator=g) * 0.02).to(torch.bfloat16)
    w4 = sim.lm_head_servido(W, "int4", 2)
    wf = W.float().reshape(512, 2, 128)
    e = wf.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 7
    q = (wf / e).round().clamp(-8, 7)
    esperado = (q * e.to(torch.bfloat16).float()).reshape(512, 256)
    torch.testing.assert_close(w4, esperado, rtol=1e-2, atol=1e-6)
    a8 = sim.lm_head_servido(W, "int4a8", 2)
    for p in range(2):
        filas = slice(256 * p, 256 * (p + 1))
        emax = e[filas].to(torch.bfloat16).float().max()
        tope = 8 * emax / 4096 + w4[filas].abs() * 2**-7
        assert bool(((a8[filas] - w4[filas]).abs() <= tope).all())
    assert not torch.equal(a8, w4)
    w8 = sim.lm_head_servido(W, "int8", 2)
    assert float((w8 - W.float()).norm() / W.float().norm()) < 0.01


def test_pesos_rotados_de_por_familia(chico, tmp_path):
    """Cada tensor W4 va a su familia de rotacion; la mezcla pide un --pesos-de sin
    rotar y un rotado con la misma R de cada familia que rota la receta."""
    import json

    p = "model.language_model.layers.3."
    casos = {
        "linear_attn.in_proj_b.weight_packed": "in_proj_qkvz",
        "self_attn.k_proj.weight_scale": "qkv_proj",
        "self_attn.indexer.index_qk_proj.weight_packed": "indexer",
        "self_attn.o_proj.weight_packed": "o_proj",
        "linear_attn.out_proj.weight_scale": "out_proj",
        "mlp.experts.17.up_proj.weight_packed": "moe",
        "mlp.shared_expert.gate_proj.weight_packed": "moe",
        "mlp.experts.0.down_proj.weight_scale": "down_proj",
        "mlp.shared_expert.down_proj.weight_packed": "down_proj",
        "mlp.gate.weight": None,
        "attn_hyper_connection.input_mix_weight_up.weight": None,
    }
    for k, fam in casos.items():
        assert sim.familia_de_tensor(p + k) == fam, k
    cfg = chico.mod.cfg
    r = sim.Receta(n0=64.0, rotar=("o_proj",), kv="fp", a8=False)
    bloque = sim.bloque_rotacion(sim.Plan(r, cfg))
    sin, rot = tmp_path / "sin", tmp_path / "rot"
    for d, b in ((sin, {}), (rot, bloque)):
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"residual_rotation": b}))
    sim.datos_mixtos(sin, rot, r, cfg)
    with pytest.raises(SystemExit, match="sin rotar"):
        sim.datos_mixtos(rot, rot, r, cfg)
    otra = sim.Receta(n0=64.0, rotar=("qkv_proj",), kv="fp", a8=False)
    with pytest.raises(SystemExit, match="qkv_proj"):
        sim.datos_mixtos(sin, rot, otra, cfg)


@pytest.mark.parametrize("lm_head", ["int4a8", "int8"])
def test_lm_head_de_punta_a_punta(chico, tmp_path, monkeypatch, capsys, lm_head):
    """La corrida entera por linea de comandos con --lm-head: la etapa final, la KL
    contra --ref (vuelve a llamar al lm_head despues del paso final) y el .npz."""
    ref = tmp_path / "ref.npz"
    argv = ["simular_w4a8.py", "--modelo", str(chico.mod.dir), "--dispositivo", "cpu"]
    argv += ["--ventanas", str(VENTANAS), "--dtype", "fp32"]
    argv += ["--micro", str(MICRO), "--k", "10"]
    monkeypatch.setattr(
        sys, "argv", ["referencia.py", *argv[1:], "--trabajo", str(tmp_path / "r")]
    )
    sys.argv += ["--salida", str(ref)]
    referencia.main()
    argv += ["--trabajo", str(tmp_path), "--ref", str(ref), "--pesos", "fp"]
    argv += ["--sin-a8", "--sin-rotar", "todas", "--kv", "fp", "--lm-head", lm_head]
    argv += ["--salida", str(tmp_path / "sim.npz")]
    monkeypatch.setattr(sys, "argv", argv)
    sim.main()
    texto = capsys.readouterr().out
    # El lm_head del modelo chico es chico (KL ~1e-5 o menos): que cambie los
    # logits, no cuanto.
    kl = float(texto.split("KL(ref||esta) ")[1].split()[0])
    assert abs(kl) < 0.5
    z, r = np.load(tmp_path / "sim.npz"), np.load(ref)
    assert z["kl"].shape == (N, L - 1) and np.isfinite(z["kl"]).all()
    assert not np.array_equal(z["top_lp"], r["top_lp"])


def test_rotar_capas(chico):
    """--rotar-capas: la entrada se rota solo en esas capas; la huella de las
    recetas sin rango no cambia."""
    cfg = chico.mod.cfg
    r = sim.Receta(pesos="fp", kv="fp", a8=False, rotar=("moe",), rotar_capas="3:4")
    s = sim.Simulador(r, cfg)
    x = torch.randn(4, cfg.hidden_size)
    assert s.transformar(3, "mlp.experts.gate_up_proj", x) is not None
    assert s.transformar(7, "mlp.experts.gate_up_proj", x) is None
    assert s.plan.rotacion("mlp.gate", 3) is not None
    assert s.plan.rotacion("mlp.gate", 7) is None
    assert "rotar_capas" not in sim.clave_receta(sim.Receta(n0=64.0))
    with pytest.raises(ValueError):
        sim.Receta(pesos="fp", rotar=(), rotar_capas="3:4")


def test_largo_inicio_toma_los_primeros_tokens():
    """--largo recorta al final de la ventana, --largo-inicio al principio (las
    posiciones quedan alineadas con un --ref de la ventana entera); no van juntos."""
    todo = np.load(VENTANAS)
    a = types.SimpleNamespace(ventanas=str(VENTANAS), muestras=2, largo=0,
                              largo_inicio=16)
    ids, _ = referencia.ventanas(a)
    np.testing.assert_array_equal(ids, todo[:2, :16])
    a.largo_inicio, a.largo = 0, 16
    np.testing.assert_array_equal(referencia.ventanas(a)[0], todo[:2, -16:])
    a.largo_inicio = 16
    with pytest.raises(SystemExit):
        referencia.ventanas(a)
    a.largo_inicio, a.ref = 0, "ref.npz"
    with pytest.raises(SystemExit, match="largo-inicio"):
        referencia.ventanas(a)
    a.largo_inicio, a.largo = 16, 0
    np.testing.assert_array_equal(referencia.ventanas(a)[0], todo[:2, :16])


@pytest.mark.parametrize("n", [8, 20])
def test_las_primeras_posiciones_no_dependen_del_largo(chico, tmp_path, n):
    """Causalidad: los estados de las primeras posiciones son los mismos con
    ventanas dentro del presupuesto del indexador (8) o de 20 y con 40 tokens
    (fp32, CPU), en cada capa."""
    corto = chico.ids[:, :n]
    c = referencia.Corrida(chico.mod, corto, tmp_path / "c", chico.pasos, micro=MICRO,
                           conservar=chico.todos).correr()
    peor = {}
    for paso in chico.todos:
        a = estado(c, paso)
        b = estado(chico.ref, paso)[:, :n]
        peor[paso] = float(np.abs(a - b).max() / np.abs(b).max())
    assert max(peor.values()) < 1e-5, peor


def _paginas_en_cache(ruta) -> int:
    """Paginas del archivo que estan en la cache (mincore sobre un mmap)."""
    import ctypes
    import mmap

    n = ruta.stat().st_size
    pag = mmap.PAGESIZE
    with open(ruta, "rb") as f:
        m = mmap.mmap(f.fileno(), n, access=mmap.ACCESS_COPY)
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
            buf = ctypes.create_string_buffer((n + pag - 1) // pag)
            base = ctypes.c_char.from_buffer(m)
            assert libc.mincore(ctypes.addressof(base), n, buf) == 0
            del base
            return sum(b & 1 for b in buf.raw)
        finally:
            m.close()


def test_soltar_paginas_saca_el_archivo_de_la_cache(tmp_path):
    """Un estado escrito y bajado deja de ocupar cache de paginas (lo que cuenta
    contra MemoryMax del scope); un archivo que no existe no es error."""
    ruta = tmp_path / "e.npy"
    mm = np.lib.format.open_memmap(ruta, "w+", np.float32, (64, 4096))
    mm[:] = 1.0
    mm.flush()
    del mm
    assert _paginas_en_cache(ruta) > 0
    referencia.soltar_paginas(ruta)
    assert _paginas_en_cache(ruta) == 0
    assert np.load(ruta)[3, 7] == 1.0
    referencia.soltar_paginas(tmp_path / "no_esta.npy")


def test_mascara_de_respuesta_del_asistente():
    """Turnos ChatML: cuenta el texto y las tool calls del asistente con su
    <|im_end|>, no la cabecera, el <think></think> vacio, el \\n de despues ni los
    turnos de tool; el turno cortado del principio no cuenta. La mascara 2-D pasa
    tal cual por referencia.mascara_respuesta."""
    masc = base.herramienta("mascara_respuesta_q4")
    t = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4,
         "<tool_call>": 5, "</tool_call>": 6, "assistant": 7, "tool": 8, "\n": 9}
    #        cortado     tool         asistente: think, texto, llamada, fin
    fila = [50, 51, 2, 9, 1, 8, 9, 60, 2, 9, 1, 7, 9, 3, 4, 70, 71, 5, 80, 6, 2, 9]
    incl, texto, cortado = masc.de_respuesta(np.array(fila), t)
    assert np.flatnonzero(incl).tolist() == [15, 16, 17, 18, 19, 20]
    assert np.flatnonzero(texto).tolist() == [15, 16, 20]
    assert cortado == 3
    m, _, _ = masc.mascaras(np.array([fila]), t)
    assert m.shape == (1, len(fila) - 1) and m[0, 14] and not m[0, 13]
    assert (referencia.mascara_respuesta(1, len(fila), m) == m).all()


def test_largo_capa_compara_cada_submodulo(chico, tmp_path, capsys, monkeypatch):
    """largo_capa_q4 pasa la ventana con dos largos y da una fila por tensor de la
    capa con su diferencia antes y despues del corte: en el modelo chico (CPU, fp32)
    todo queda en redondeo y el ruteo es el mismo."""
    lc = base.herramienta("largo_capa_q4")
    monkeypatch.setattr(sys, "argv", [
        "largo_capa_q4", "--modelo", str(_AQUI / "datos" / "q4_chico"),
        "--ventanas", str(_AQUI / "datos" / "q4_chico" / "ventanas.npy"),
        "--dispositivo", "cpu", "--dtype", "fp32", "--trabajo", str(tmp_path),
        "--largos", "20", "40", "--corte", "10", "--capas", "1"])
    lc.main()
    filas = [x.split("\t") for x in capsys.readouterr().out.splitlines() if "\t" in x]
    datos = {f[0]: f for f in filas[1:]}
    assert "c00p0.linear_attn.in_proj_qkv:lineal" in datos
    assert "c00p0.<capa>:salida" in datos
    assert float(datos["c00p0.router:indices"][2]) == 0
    assert max(float(f[1]) for f in datos.values() if len(f) > 2) < 1e-5


def test_soltar_leidos_saca_shards_y_tabla_de_la_cache():
    """Las filas de una Tabla (lectura sin readahead) y los shards leidos por
    Pesos.get quedan anotados y soltar_leidos los saca de la cache."""
    P = referencia.Pesos(_AQUI / "datos" / "q4_chico")
    clave = next(k for k in P.mapa if k.endswith("embed_tokens.weight"))
    ruta = pathlib.Path(P.ruta(clave))
    tabla = referencia.Tabla([(str(ruta), clave)])
    filas = tabla.filas(np.arange(4))
    assert np.isfinite(filas).all() and str(ruta) in referencia._LEIDOS
    P.get(clave)
    assert str(ruta) in referencia._LEIDOS and _paginas_en_cache(ruta) > 0
    referencia.soltar_leidos()
    assert _paginas_en_cache(ruta) == 0 and not referencia._LEIDOS


def test_cargar_saca_el_checkpoint_de_la_cache(tmp_path):
    """cuant.cargar (las capas de --pesos-de) deja los tensores en memoria y el
    archivo fuera de la cache de paginas."""
    ruta = tmp_path / "capa.safetensors"
    cuant.guardar({"w": torch.ones(256, 1024)}, str(ruta))
    np.fromfile(ruta, np.uint8).sum()
    assert _paginas_en_cache(ruta) > 0
    t = cuant.cargar(str(ruta))
    assert _paginas_en_cache(ruta) == 0 and float(t["w"].sum()) == 256 * 1024


def test_soltar_filas_de_un_memmap(tmp_path):
    """Filas escritas de un estado (open_memmap con cabecera) salen del mapeo y de la
    cache al soltarlas, y las leidas tambien; los datos quedan en el disco."""
    ruta = tmp_path / "e.npy"
    mm = np.lib.format.open_memmap(ruta, "w+", np.float32, (8, 64, 1024))
    for s in range(0, 8, 2):
        mm[s : s + 2] = s + 1.0
        referencia.soltar_filas(mm, s, s + 2, escrito=True)
    del mm
    assert _paginas_en_cache(ruta) <= 1
    lee = np.load(ruta, mmap_mode="r")
    assert float(lee[6, 3, 5]) == 7.0
    referencia.soltar_filas(lee, 0, 8)
    assert _paginas_en_cache(ruta) <= 1


def test_cada_capa_se_libera_al_terminar_su_paso(tmp_path, monkeypatch):
    """`enganchar` le pone a los expertos un forward que apunta al mismo modulo: sin
    romper ese ciclo, la capa (1,6 GB de expertos en la placa) quedaba viva hasta que
    corriera el gc, y la referencia de 16 ventanas se quedo sin placa en el lm_head.
    Terminado cada paso, ninguna capa sigue viva."""
    import gc
    import weakref

    gc.disable()  # el ciclo no lo puede romper el gc por su cuenta
    try:
        mod = referencia.Modelo(base.DATOS, None, "cpu", "fp32")
        vivas = []
        original = mod.capa

        def capa(i):
            c = original(i)
            vivas.extend(weakref.ref(m) for m in c.modules())
            return c

        monkeypatch.setattr(mod, "capa", capa)
        ids = base.ventanas(n=1, largo=12)
        referencia.Corrida(mod, ids, tmp_path / "r", referencia.plan_base(2),
                           micro=1).correr()
        assert vivas and [w() for w in vivas if w() is not None] == []
    finally:
        gc.enable()


def test_referencia_con_panel_anota_el_resultado(chico, tmp_path, monkeypatch):
    """Con --panel la corrida deja sus filas de resultado: todo (y KL con --ref),
    la salida con su forma y ninguna MAL (antes quedaban solo las de preparando)."""
    import panel_q4

    filas = []

    class Panel:
        def __init__(self, *a):
            pass

        def anotar(self, t):
            filas.append(t)

        def etapa(self, *a):
            pass

        def cerrar(self):
            pass

    monkeypatch.setattr(panel_q4, "Panel", Panel)
    monkeypatch.setattr("candado_gpu.tomar_en_panel", lambda *a: None, raising=False)
    salida = tmp_path / "r.npz"
    base = ["referencia.py", "--modelo", str(chico.mod.dir), "--dispositivo", "cpu",
            "--ventanas", str(VENTANAS), "--dtype", "fp32", "--micro", str(MICRO),
            "--k", "10"]
    monkeypatch.setattr(sys, "argv", base + ["--trabajo", str(tmp_path / "a"),
                                             "--salida", str(salida)])
    referencia.main()
    monkeypatch.setattr(sys, "argv", base + ["--trabajo", str(tmp_path / "b"),
                                             "--ref", str(salida), "--panel"])
    referencia.main()
    res = [f for f in filas if f.startswith(("ok ", "MAL"))]
    assert not [f for f in res if f.startswith("MAL")], res
    assert any(f.startswith("ok  todo") and "KL(ref||esta)" in f for f in res), res
    assert any(f"top-10 ({N}, {L - 1}, 10)" in f for f in res), res


def test_escalas_a8_servidas():
    """--a8-servido: las escalas de Marlin W4A8 al servir. Int16 contra el maximo de
    cada placa (la cuenta en bf16), out_proj partida por grupos, el compartido junto
    con los expertos, y los pares unificados salvo que una escala vaya a cero."""
    g = torch.Generator().manual_seed(0)

    def al_azar(*forma, k=1.0):
        return (torch.rand(*forma, generator=g) * 0.9 + 0.1) * k

    S = {
        "linear_attn.in_proj_qkv": al_azar(16, 4),  # q 4, k 4, v 8
        "linear_attn.in_proj_z": al_azar(8, 4),
        "linear_attn.in_proj_b": al_azar(4, 4, k=0.5),
        "linear_attn.in_proj_a": al_azar(4, 4, k=0.5),
        "linear_attn.out_proj": torch.cat([al_azar(8, 1), al_azar(8, 1, k=10)], 1),
        "mlp.experts.gate_up_proj": al_azar(3, 8, 4),
        "mlp.experts.down_proj": al_azar(3, 4, 2),
        "mlp.shared_expert.gate_proj": al_azar(4, 4, k=100),
        "mlp.shared_expert.up_proj": al_azar(4, 4),
        "mlp.shared_expert.down_proj": al_azar(4, 2),
    }
    S = {n: s.half() for n, s in S.items()}
    ef, informe = sim.escalas_a8_servidas(S, 2)
    assert set(ef) == set(S)

    # out_proj: cada placa con su maximo; el de cada mitad queda exacto (bf16).
    o = "linear_attn.out_proj"
    for cols in (slice(0, 1), slice(1, 2)):
        sb = S[o][:, cols].to(torch.bfloat16)
        m = sb.max()
        esperado = (sb / m * 4096).round().to(torch.int16).float() * float(m) / 4096
        torch.testing.assert_close(ef[o][:, cols], esperado, rtol=0, atol=0)

    # Expertos y compartido en el mismo tensor por placa: el maximo es el del
    # compartido (x100) y las escalas de los expertos quedan en su grilla gruesa.
    gu = ef["mlp.experts.gate_up_proj"]
    paso = float(S["mlp.shared_expert.gate_proj"][:2].to(torch.bfloat16).max()) / 4096
    filas = torch.cat([torch.arange(0, 2), torch.arange(4, 6)])
    q = gu[:, filas] / paso
    torch.testing.assert_close(q, q.round(), rtol=0, atol=1e-3)

    # Unificados: qkvz y ba con la misma escala global, el cambio chico.
    for fila in informe:
        hecho, peor = fila["qkvz+ba"]
        assert hecho and 0 < peor <= sim.TOPE_UNIFICAR
    rel = (ef["linear_attn.in_proj_b"] - S["linear_attn.in_proj_b"].float()).abs()
    assert float((rel / S["linear_attn.in_proj_b"].float()).max()) < 2**-5

    # Con ba diminuta (sus escalas irian a cero) el par queda suelto y exacto. b y a
    # son un solo tensor al servir (in_proj_ba): las dos chicas.
    for n in ("linear_attn.in_proj_b", "linear_attn.in_proj_a"):
        S[n] = (al_azar(4, 4) * 1e-4).half()
    ef, informe = sim.escalas_a8_servidas(S, 2)
    assert not any(f["qkvz+ba"][0] for f in informe)
    b = S["linear_attn.in_proj_b"].to(torch.bfloat16).float()
    assert float(((ef["linear_attn.in_proj_b"] - b).abs() / b).max()) < 2**-7


@pytest.mark.parametrize("interruptor", ["--a8-servido", "--atencion-bf16"])
def test_como_se_sirve_de_punta_a_punta(
    chico, tmp_path_factory, monkeypatch, capsys, interruptor
):
    """La corrida entera W4A8 + KV int8 por linea de comandos, con y sin cada
    interruptor (mismos pesos): el interruptor cambia la salida y no la rompe."""
    d = tmp_path_factory.getbasetemp() / "como_se_sirve"
    ref = d / "ref.npz"
    argv = ["simular_w4a8.py", "--modelo", str(chico.mod.dir), "--dispositivo", "cpu"]
    argv += ["--ventanas", str(VENTANAS), "--dtype", "bf16"]
    argv += ["--micro", str(MICRO), "--k", "10"]
    if not ref.exists():
        monkeypatch.setattr(
            sys, "argv", ["referencia.py", *argv[1:], "--trabajo", str(d / "r")]
        )
        sys.argv += ["--salida", str(ref)]
        referencia.main()
    argv += ["--calib", str(VENTANAS), "--trabajo", str(d / "t")]
    argv += ["--apartar", str(APARTAR), "--ref", str(ref), "--n0", "16"]
    salidas = {}
    for extra in ([], [interruptor]):
        npz = d / f"sim{len(extra)}{interruptor}.npz"
        monkeypatch.setattr(sys, "argv", argv + extra + ["--salida", str(npz)])
        sim.main()
        texto = capsys.readouterr().out
        kl = float(texto.split("KL(ref||esta) ")[1].split()[0])
        assert 0 <= kl < 2.0
        salidas[bool(extra)] = np.load(npz)["top_lp"]
    assert np.isfinite(salidas[True]).all()
    assert not np.array_equal(salidas[True], salidas[False])
    if interruptor == "--a8-servido":
        assert "a8-servido: 8 capas" in texto


def test_lm_head_desde_el_estado_guardado(chico, tmp_path):
    """--lm-head-variantes: desde el estado de la ultima capa de una corrida ya hecha,
    cada lm_head da lo mismo que correr la simulacion entera con ese --lm-head, sin
    escribir en la carpeta de la corrida; sin el estado, corta con un mensaje."""
    receta = sim.Receta(**APAGADO)
    dir_b = tmp_path / "b"
    c, _ = simular(chico, dir_b, receta)
    previo = c.final(k=5)
    antes = {p.name: p.stat().st_mtime_ns for p in dir_b.iterdir()}
    ref = chico.ref.final(k=5)
    todos = [p.nombre for p in chico.pasos]
    r = sim.variantes_lm_head(chico.mod, chico.ids, chico.pasos, {}, "T1", receta,
                              dir_b, ["bf16", "int4a8"], ref, k=5, conservar=todos)
    assert {p.name: p.stat().st_mtime_ns for p in dir_b.iterdir()} == antes
    for k in ("top_ids", "top_lp", "lp_real"):
        np.testing.assert_array_equal(r["bf16"][k], previo[k][:, : L - 1])
    # Igual a la referencia: la KL que queda es la del top-K guardado en fp16.
    assert np.abs(r["bf16"]["kl"]).max() < 1e-3
    c4, _ = simular(chico, tmp_path / "q", sim.Receta(**APAGADO, lm_head="int4a8"))
    entero = c4.final(k=5)
    for k in ("top_ids", "top_lp", "lp_real"):
        np.testing.assert_array_equal(r["int4a8"][k], entero[k])
    assert np.abs(r["int4a8"]["kl"]).mean() > 10 * np.abs(r["bf16"]["kl"]).mean()
    with pytest.raises(SystemExit, match="correr antes el brazo"):
        sim.variantes_lm_head(chico.mod, chico.ids, chico.pasos, {}, "T1", receta,
                              tmp_path / "vacio", ["bf16"], k=5)


def test_mismo_final_distingue_redondeo_de_otra_cuenta():
    """mismo_final: un top-1 distinto en un empate exacto y lp_real corrido un paso
    de bf16 en pocas posiciones es redondeo; un top-1 distinto con brecha no."""
    rng = np.random.default_rng(0)
    n, L, k = 2, 400, 3
    lp = (-np.sort(rng.uniform(0, 5, (n, L, k)), -1)).astype(np.float16)
    ids = np.tile(np.arange(k, dtype=np.int32), (n, L, 1))
    real = rng.uniform(-5, 0, (n, L)).astype(np.float32)
    previo = {"top_ids": ids, "top_lp": lp, "lp_real": real}
    nuevo = {k_: v.copy() for k_, v in previo.items()}
    nuevo["top_lp"][0, 5, 1] = nuevo["top_lp"][0, 5, 0]  # empate exacto
    nuevo["top_ids"][0, 5, :2] = [1, 0]
    nuevo["lp_real"][1, 7] += 0.125
    assert sim.mismo_final(previo, nuevo)[0]
    otro = {k_: v.copy() for k_, v in nuevo.items()}
    otro["top_ids"][1, 9, :2] = [1, 0]  # sin empate
    ok, texto = sim.mismo_final(previo, otro)
    assert not ok and "1 fuera de un empate exacto" in texto
    lejos = {k_: v.copy() for k_, v in nuevo.items()}
    lejos["lp_real"][1, 8] += 0.5
    assert not sim.mismo_final(previo, lejos)[0]


cabeza = base.herramienta("cabeza_q4")


def _x_correlada(n, k, semilla=0):
    g = torch.Generator().manual_seed(semilla)
    mezcla = torch.eye(k) + 0.3 * torch.randn(k, k, generator=g)
    return torch.randn(n, k, generator=g) @ mezcla


def test_gptq_fila_baja_el_error_de_salida():
    """gptq_fila: la misma escala por fila que rtn_fila (fijada sobre W), q en
    [-qmax, qmax], menos error de salida que RTN con entradas correladas, y lo mismo
    hecho por trozos de filas."""
    X = _x_correlada(2048, 128)
    H = X.T @ X
    W = 0.05 * torch.randn(64, 128, generator=torch.Generator().manual_seed(1))
    for qmax in (127, 7):
        qr, sr = cuant.rtn_fila(W, qmax)
        qg, sg = cuant.gptq_fila(W, H, qmax)
        torch.testing.assert_close(sr, sg)
        assert int(qg.abs().max()) <= qmax

        def err(q, s):
            return float((X @ (q.float() * s[:, None] - W).T).norm() / (X @ W.T).norm())

        assert err(qg, sg) < err(qr, sr)
        assert torch.equal(cuant.gptq_fila(W, H, qmax, trozo=10)[0], qg)


@pytest.mark.parametrize("nombre", list(cabeza.VARIANTES))
def test_variantes_de_cabeza_son_la_cuenta_del_kernel(nombre):
    """Cada variante de cabeza_q4 en el LmHeadServido del simulador da lo que daria el
    kernel entero (acumulacion entera exacta en fp64, escala de token por escala de
    fila o, en int4rg, escala int16 de Marlin W4A8 de cada placa), se parece a x W^T,
    y con GPTQ tiene menos error de salida que con RTN sobre las mismas entradas."""
    v = cabeza.VARIANTES[nombre]
    g = torch.Generator().manual_seed(2)
    W = (0.05 * torch.randn(256, 128, generator=g)).to(torch.bfloat16)
    X = _x_correlada(1024, 128)
    H = X.T @ X / X.shape[0]
    t = cabeza.cuantizar_variante(W, H, v, trozo=100)
    We = cabeza.peso_efectivo(t, v, 2, W.dtype)
    rot = cabeza.rotacion(128) if v.rotar else None
    x = X[:16]
    y = sim.LmHeadServido(We, v.a8, rot)(x)
    xr = cuant.rotar(x, *rot) if v.rotar else x
    if v.a8:
        qx, ex = cuant.int8_por_token(xr, nucleo=True)
    if v.bits == 8 and v.a8:
        esperado = (qx.double() @ t["q"].double().T) * ex.double() * t["s"].double()
    elif v.bits == 8:
        Wd = (t["q"].float() * t["s"][:, None]).to(torch.bfloat16).double()
        esperado = x.double() @ Wd.T
    else:
        partes = []
        for qp, sp in zip(t["q"].chunk(2), t["s"].chunk(2)):
            s16, f = cuant.escalas_w4a8(sp)
            wq = qp.double() * s16.double().repeat_interleave(cuant.G, -1)
            partes.append((qx.double() @ wq.T) * ex.double() * float(f))
        esperado = torch.cat(partes, -1)
    torch.testing.assert_close(y.double(), esperado, rtol=1e-5, atol=1e-6)
    exacto = x @ W.float().T
    assert float((y - exacto).norm() / exacto.norm()) < (0.03 if v.bits == 8 else 0.2)
    if v.gptq:
        otra = dataclasses.replace(v, gptq=False)
        tr = cabeza.cuantizar_variante(W, H, otra)
        yr = sim.LmHeadServido(cabeza.peso_efectivo(tr, otra, 2, W.dtype), v.a8,
                               rot)(X)
        yg = sim.LmHeadServido(We, v.a8, rot)(X)
        exacto = X @ W.float().T
        assert (yg - exacto).norm() < (yr - exacto).norm()


def test_hessiana_de_la_entrada_del_lm_head(chico):
    """cabeza_q4.hessiana: X^T X de la salida del mezclador final sobre el estado de la
    ultima capa, igual a armarla de una vez; cuenta todas las posiciones."""
    mezcla = chico.mod.final().hyper_connection_mixer.float()
    H, n = cabeza.hessiana(chico.ref, mezcla, trozo=7)
    assert n == N * L
    est = chico.ref.estado(ULTIMA)
    x = torch.cat([mezcla(chico.ref.a_torch(est[s]).float()) for s in range(N)])
    torch.testing.assert_close(H, (x.T @ x).double(), rtol=1e-4, atol=1e-4)


def test_lm_head_de_cabeza_desde_el_estado_guardado(chico, tmp_path):
    """--lm-head-variantes int8rg int4rg con --lm-head-pesos: lo mismo que la
    simulacion entera con ese --lm-head; los pesos de otro lm_head cortan."""
    receta = sim.Receta(**APAGADO)
    dir_b = tmp_path / "b"
    simular(chico, dir_b, receta)
    mezcla = chico.mod.final().hyper_connection_mixer.float()
    H, n = cabeza.hessiana(chico.ref, mezcla)
    W = cabeza.peso_fuente(chico.mod.dir)
    fuente = cabeza.huella(W)
    pesos = tmp_path / "cabeza"
    pesos.mkdir()
    for nombre in ("int8rg", "int4rg"):
        t = cabeza.cuantizar_variante(W, (H / n).float(), cabeza.VARIANTES[nombre])
        cabeza.guardar_variante(pesos, nombre, t, {"fuente": fuente})
    r = sim.variantes_lm_head(chico.mod, chico.ids, chico.pasos, {}, "T1", receta,
                              dir_b, ["int8rg", "int4rg"], k=5, conservar=chico.todos,
                              pesos_cabeza=str(pesos))
    for nombre in ("int8rg", "int4rg"):
        c, _ = simular(chico, tmp_path / nombre,
                       sim.Receta(**APAGADO, lm_head=nombre, lm_head_pesos=str(pesos)))
        entero = c.final(k=5)
        for k in ("top_ids", "top_lp", "lp_real"):
            np.testing.assert_array_equal(r[nombre][k], entero[k])
    cabeza.guardar_variante(pesos, "int8rg", t, {"fuente": "0" * 64})
    with pytest.raises(SystemExit, match="otro lm_head"):
        sim.variantes_lm_head(chico.mod, chico.ids, chico.pasos, {}, "T1", receta,
                              dir_b, ["int8rg"], k=5, conservar=chico.todos,
                              pesos_cabeza=str(pesos))


def test_filas_de_cabeza_no_parecen_falla():
    """El panel de pruebas del CLI marca fallida la prueba cuya ultima fila tiene MAL,
    Error, Traceback, tope... (sin distinguir mayusculas): `cabeza_q4 todo` termino
    bien y salio como fallida por "error de pesos" en su ultima fila."""
    import re

    malo = re.compile(r"\b(MAL|fallo|fall[oó]|murio|muri[oó]|colgado|tope|Error|"
                      r"Traceback)\b", re.I)
    assert not malo.search(cabeza.fila_variante("int4rg", 0.1259, 0.0569, 30))


def test_pico_ram_del_proceso():
    """pico_ram: GiB residentes maximos del proceso; crece al tocar 64 MiB nuevos."""
    antes = sim.pico_ram()
    x = np.ones(1 << 27, np.uint8) * 3  # 128 MiB tocados
    assert int(x[-1]) == 3
    assert sim.pico_ram() >= max(antes, 0.1)


def test_variantes_de_la_tabla_ple(chico, tmp_path, monkeypatch):
    """--ple-variantes: cada variante de la tabla de n-gramas cambia desde la capa 1
    (la 0 queda igual), el .npz de cada una es el de la simulacion entera con --ple
    y su carpeta se borra; con `cero` la salida de la capa PLE es cero."""
    import types

    est = sim.estudio_ple
    monkeypatch.setattr(est, "RUIDO_FP8", 0.035)
    variantes = [v for v in est.VARIANTES_PLE if v != "fp8"]
    tabla = chico.mod.tabla_ple(1)
    filas = torch.from_numpy(tabla.filas(np.arange(min(4096, tabla.filas_total))))
    codigos = tmp_path / "pq.pt"
    torch.save({v: est.ajustar_pq(filas, min(s, tabla.dim), iters=3)
                for v, s in est.PQ.items()}, codigos)
    salida = tmp_path / "s" / "brazo.npz"
    salida.parent.mkdir()
    a = types.SimpleNamespace(salida=str(salida), trabajo=str(tmp_path / "t"),
                              micro=MICRO, k=5, ref="", greedy=0,
                              ple_variantes=variantes, ple_original=str(chico.mod.dir),
                              ple_codigos=str(codigos),
                              volcar_indexador=str(tmp_path / "vol"), volcar_desde=8)
    receta = sim.Receta(**APAGADO)
    clave = {"receta": sim.clave_receta(receta), "pesos": "None", "etiqueta": "T1"}
    sim._ple_variantes(a, None, None, chico.mod, chico.ids, None, chico.pasos, {},
                       "T1", receta, clave, None)
    assert not any((tmp_path / "t").glob("sim_*"))
    # --volcar-indexador: solo el primer brazo
    assert json.loads((tmp_path / "vol" / "sel.json").read_text())["desde"] == 8
    assert sorted((tmp_path / "vol").glob("sel_c*.npy"))
    finales = {v: np.load(salida.parent / f"brazo+ple_{v}.npz") for v in variantes}
    referencia_lp = chico.ref.final(k=5)["lp_real"]
    for v, r in finales.items():
        # La "original" del modelo chico es la misma tabla: bf16c15 no cambia nada.
        igual = np.array_equal(r["lp_real"], referencia_lp)
        assert igual == (v == "bf16c15"), v
    for v in ("int8fh", "ruido2", "int4g32m"):
        r = finales[v]
        c, s = simular(chico, tmp_path / v, sim.Receta(**APAGADO, ple=v))
        assert s.ple_norma[1] == chico.ids.size
        np.testing.assert_array_equal(estado(c, "c00p0"), estado(chico.ref, "c00p0"))
        assert not np.array_equal(estado(c, "c01p0"), estado(chico.ref, "c01p0")), v
        entero = c.final(k=5)
        for k in ("top_ids", "top_lp", "lp_real"):
            np.testing.assert_array_equal(r[k], entero[k], err_msg=v)

    ple = base.modelo_chico().model.layers[1].ple
    ple.ple_embedding.ngram_embedding = sim.PleVariante(
        referencia.EmbeddingPerezosa(chico.mod.tabla_ple(1), torch.float32), "cero")
    h = torch.randn(1, chico.ids.shape[1], ple.hc_count * ple.hidden_size)
    out = ple(h, torch.from_numpy(chico.ids[:1].astype(np.int64)), None)
    assert torch.count_nonzero(out) == 0


def test_int4g32m_es_la_cuenta_entera_del_kernel():
    """int4g32m: los nibbles son los de int4g32, m_g = round(255 s_g / S) con la S
    exacta, S' = fp16(16 S / 255) guardada e int8 = (v m_g + 8) >> 4 hecho a mano
    entero por entero (la cuenta de la busqueda, sin punto flotante); la salida es ese
    int8 por S'. Fila toda cero: m y S' en cero. int4g32p: int8 = v << e_g con e_g la
    menor que cubre la escala del grupo."""
    est = sim.estudio_ple
    g = torch.Generator().manual_seed(3)
    x = torch.randn(64, 128, generator=g) * torch.rand(64, 1, generator=g)
    x[0, :32] *= 1e-3
    x[1] = 0
    q, m, Sp = est.int4g32_partes(x, "int4g32m")
    s = x.reshape(64, 4, 32).abs().amax(-1).clamp_min(1e-30) / 7
    S = s.amax(-1)
    ref = (x.reshape(64, 4, 32) / s[..., None]).round().clamp(-7, 7)
    assert torch.equal(q.reshape(64, 4, 32).float(), ref)
    assert Sp.dtype == torch.float16 and int(m[1].sum()) == 0 and float(Sp[1]) == 0
    assert torch.equal(Sp[2:], (16 * S[2:] / 255).half())
    q8, esc = est.int4g32_entero(x, "int4g32m")
    for i in (0, 2, 63):
        for j in (0, 31, 64, 127):
            v, mg = int(q[i, j]), int(m[i, j // 32])
            assert int(q8[i, j]) == (v * mg + 8) // 16
            assert mg == min(255, int(torch.tensor(255 * float(s[i, j // 32])
                                                   / float(S[i])).round()))
    assert int(q8.abs().max()) <= 127
    assert torch.equal(esc, Sp.float())
    y = est.variante_filas(x, "int4g32m")
    assert torch.equal(y, q8.float() * esc[:, None])
    assert float((y - x).norm() / x.norm()) < 1.02 * float(
        (est.variante_filas(x, "int4g32") - x).norm() / x.norm())
    q, e, S = est.int4g32_partes(x, "int4g32p")
    q8, esc = est.int4g32_entero(x, "int4g32p")
    assert int(e.max()) <= 4 and torch.equal(
        q8.int(), q.int() * (2 ** e.int()).repeat_interleave(32, -1))
    assert int(q8.abs().max()) <= 112


def test_volcado_del_indexador(chico, tmp_path, monkeypatch):
    """--volcar-indexador: por capa QSA, las marcas por grupo de 4 de lo que eligio el
    indexador de referencia en las filas `desde`.., con packbits; union_qsa.py lo lee
    tal cual (G de sel.json) y da las marcas de la salida del indexador."""
    import union_qsa

    crudos: dict[int, list] = {}
    agregar = sim.VolcadoIndexador.agregar

    def espiar(self, capa, sel, n):
        crudos.setdefault(capa, []).append((sel.detach().cpu().numpy().copy(), n))
        agregar(self, capa, sel, n)

    monkeypatch.setattr(sim.VolcadoIndexador, "agregar", espiar)
    vol = sim.VolcadoIndexador(tmp_path / "vol", desde=8)
    sim.simular(chico.mod, chico.ids, chico.pasos, {}, "T1", sim.Receta(**APAGADO),
                tmp_path / "t", MICRO, None, (), volcado=vol)
    sim.informar_volcado(vol, None)
    meta = json.loads((tmp_path / "vol" / "sel.json").read_text())
    assert meta["desde"] == 8
    rutas = sorted((tmp_path / "vol").glob("sel_c*.npy"))
    assert [int(r.stem[5:]) for r in rutas] == sorted(crudos)
    V, n = chico.ids.shape
    for r in rutas:
        bits = np.load(r)
        assert bits.dtype == np.uint8
        assert bits.shape == (V, n - 8, -(-meta["G"] // 8))
        marcas = np.unpackbits(bits, axis=-1, count=meta["G"]).astype(bool)
        partes = crudos[int(r.stem[5:])]
        sel = np.concatenate([s.reshape(-1, m, s.shape[-1]) for s, m in partes])
        esperado = union_qsa.marcas_grupos(sel[:, 8:], n)
        np.testing.assert_array_equal(marcas, esperado)
        assert marcas.any(-1).all()
        assert union_qsa.resumen(marcas, 4)["bloques"] > 0


def test_variantes_de_filas_ple():
    """Las recuantizaciones de una fila: el error crece con menos bits, la de norma
    restaurada deja la norma de la fila, int4 por grupo de 32 tiene menos error que
    por fila y el ruido fijo depende solo del id de la fila."""
    est = sim.estudio_ple
    g = torch.Generator().manual_seed(1)
    x = torch.randn(512, 128, generator=g) * torch.rand(512, 1, generator=g)
    ids = np.arange(512) * 7919
    e = {}
    for v in est.VARIANTES_PLE:
        if v == "int8fh" or v in est.POR_CABEZA or v in est.PQ:
            continue
        y = est.variante_filas(x, v, ids) if v != "ruido2" else None
        if y is not None:
            e[v] = float((y - x).norm() / x.norm())
    assert e["fp8"] == 0 and e["cero"] == 1
    assert e["int8f"] < 0.01 < e["int4g32"] < e["int4fn"]
    for v in ("int8fn", "int4fn", "int4frn"):
        y = est.variante_filas(x, v)
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
    H = torch.eye(128) + 0.5
    yh = est.variante_filas(x, "int8fh", H=H)
    yf = est.variante_filas(x, "int8f")
    eh = lambda y: float(((y - x) @ torch.linalg.cholesky(H)).norm())  # noqa: E731
    assert eh(yh) < eh(yf)
    assert [est.de_cabeza("int4c2", h, 16)[0] for h in (0, 7, 8, 15)] == [
        "int4g32n", "int4g32n", "int8f", "int8f"]
    assert [est.de_cabeza("int4mA", h, 16)[0] for h in (0, 3, 4, 8, 11, 12)] == [
        "int4g32n", "int4g32n", "int8f", "int4g32n", "int4g32n", "int8f"]
    assert est.de_cabeza("int8c15o", 15, 16) == ("int8f", True)
    assert est.de_cabeza("bf16c15", 14, 16) == ("fp8", False)
    r1 = est.ruido_fijo(np.array([5, 9, 5]), 128)
    np.testing.assert_array_equal(r1[0], r1[2])
    assert abs(float(r1.std()) - 1) < 0.1 and not np.array_equal(r1[0], r1[1])


def test_proyecciones_ple_int8(chico, tmp_path):
    """--ple-proy: key_proj y value_proj con el peso de ple_proy_int8_q4 (W.R int8
    por fila, las dos juntas). La capa 0 queda igual y la 1 cambia; int8r (entrada
    int8 por token) se aleja mas que w8r (solo el peso) y las dos poco; el peso
    rotado queda a menos de medio paso de int8 de W.R y desrotado cerca de W; la escala
    global doblada solo cambia s; y --ple-proy-variantes deja el .npz de la
    simulacion entera y borra su carpeta."""
    from vllm.idiotsavant import ple_proy_int8_q4 as pp

    ple = base.modelo_chico().model.layers[1].ple
    wk, wv = ple.key_proj.weight.data, ple.value_proj.weight.data
    d = pp.convertir(wk, wv)
    K = wk.shape[1]
    assert d["q"].dtype == torch.int8 and d["q"].shape == (wk.shape[0] + wv.shape[0], K)
    W0 = torch.cat([wk, wv]).double()
    Wr = cuant.rotar(W0, K, cuant.signos(K))
    err = (pp.peso_efectivo(d).double() - Wr).abs().amax(1)
    assert (err <= 0.5 * d["s"].double() * (1 + 1e-5)).all()
    W = cuant.desrotar(pp.peso_efectivo(d).double(), K, cuant.signos(K))
    assert float((W - W0).norm() / W0.norm()) < 0.01
    d2 = pp.convertir(wk, wv, g=0.37)
    assert torch.equal(d2["q"], d["q"])
    assert torch.equal(d2["s"], d["s"] * torch.tensor(0.37, dtype=torch.float32))
    assert pp.huella(wk, wv, 1.0) != pp.huella(wk, wv, 0.37)

    errores = {}
    for v in ("w8r", "int8r"):
        c, _ = simular(chico, tmp_path / v, sim.Receta(**APAGADO, ple_proy=v))
        np.testing.assert_array_equal(estado(c, "c00p0"), estado(chico.ref, "c00p0"))
        a, b = estado(c, "c01p0"), estado(chico.ref, "c01p0")
        assert not np.array_equal(a, b), v
        errores[v] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    print(f"\nerror relativo del estado de la capa 1 contra la referencia: {errores}")
    assert errores["w8r"] < errores["int8r"] < 0.02, errores

    salida = tmp_path / "s" / "brazo.npz"
    salida.parent.mkdir()
    a = types.SimpleNamespace(salida=str(salida), trabajo=str(tmp_path / "t"),
                              micro=MICRO, k=5, ref="", greedy=0, ple_variantes=[],
                              ple_proy_variantes=["int8r"])
    receta = sim.Receta(**APAGADO)
    clave = {"receta": sim.clave_receta(receta), "pesos": "None", "etiqueta": "T1"}
    sim._ple_variantes(a, None, None, chico.mod, chico.ids, None, chico.pasos, {},
                       "T1", receta, clave, None)
    assert not any((tmp_path / "t").glob("sim_*"))
    r = np.load(salida.parent / "brazo+pleproy_int8r.npz")
    c, _ = simular(chico, tmp_path / "e", sim.Receta(**APAGADO, ple_proy="int8r"))
    entero = c.final(k=5)
    for k in ("top_ids", "top_lp", "lp_real"):
        np.testing.assert_array_equal(r[k], entero[k])


def test_proyecciones_ple_int8_cuenta_de_la_placa():
    """La cuenta de la placa (SK-42bf emulada + SK-56 emulado sobre la matriz junta)
    contra la del simulador (rotacion fp32, int8 por token del nucleo, F.linear con el
    peso efectivo): la misma que el lm_head int8 (test_lm_head_int8_q4_cpu), aca con
    la forma de la PLE del 35B y la escala global doblada en s."""
    import sk42bf_emu
    from simular_w4a8 import LmHeadServido
    from vllm.idiotsavant import ple_proy_int8_q4 as pp

    g = torch.Generator().manual_seed(5)
    wk = (torch.randn(pp.KEY, pp.HS, generator=g) * 0.02).to(torch.bfloat16)
    wv = (torch.randn(pp.VALUE, pp.HS, generator=g) * 0.02).to(torch.bfloat16)
    escala = 0.0123
    d = pp.convertir(wk, wv, escala)
    assert d["q"].shape == (pp.FILAS, pp.HS)
    e = (torch.randn(8, pp.HS, generator=g) * 3).to(torch.float8_e4m3fn)
    x = e.to(torch.bfloat16)
    assert torch.equal(x.float(), e.float())  # e4m3 -> bf16 exacto
    xq, sx = sk42bf_emu.sk42bf_had_q8(x.view(torch.int16).numpy().view(np.uint16),
                                      pp.signos().numpy().astype(np.int32),
                                      np.float32(1.0))
    y = pp.emular(torch.from_numpy(xq), torch.from_numpy(sx), d)
    k, v = pp.partir(y)
    assert k.shape == (8, pp.KEY) and v.shape == (8, pp.VALUE)
    d1 = pp.convertir(wk, wv)
    W = pp.peso_efectivo(d1)
    ref = LmHeadServido(W, True, (pp.HS, cuant.signos(pp.HS)))(
        (e.float() * escala).to(torch.bfloat16))
    rms = ref.float().pow(2).mean(1, keepdim=True).sqrt()
    dist = float(((y.float() - ref.float()).abs() / rms).max())
    print(f"\nplaca emulada contra simulador: max |dy| / rms {dist:.4f}")
    assert dist < 0.05
