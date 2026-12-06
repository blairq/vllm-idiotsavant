# SPDX-License-Identifier: Apache-2.0
"""Simulacion W4A8 de Qwen4 sobre la referencia capa por capa (PLAN fase 1).

``tools/idiotsavant/qwen4_looped/simular_w4a8.py`` con un modelo chico de pesos al
azar (la estructura del de ``test_q4_referencia.py`` con anchos multiplos de 128, que
es el grupo de GPTQ). Garantiza:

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

N, L, MICRO = 4, 32, 2
NUCLEO, MEZCLA = (1, 3), (2,)


def config_q4(**cambios):
    """La chica de la referencia, en 4 capas (3 GDN + 1 QSA) y anchos de 128."""
    d = base.config_chica().to_dict()
    d.update(
        hidden_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        hc_lowrank=128,
        indexer_head_dim=32,
    )
    d.update(cambios)
    return q4.Qwen4MoeTextConfig(**d)


def modelo_q4(cfg=None, semilla: int = 1):
    modelo = q4.Qwen4MoeForCausalLM(cfg or config_q4()).eval()
    g = torch.Generator().manual_seed(semilla)
    with torch.no_grad():
        for nombre, p in modelo.named_parameters():
            if nombre.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(0.01, 16, generator=g).log())
            elif nombre.endswith("dt_bias"):
                p.copy_(1 + 0.5 * torch.randn(p.shape, generator=g))
            elif p.ndim == 1:
                p.add_(0.3 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5)
    return modelo


def sidecar(d, T: int = 2):
    """El sidecar chico de test_q4_loop.py con la geometria de este modelo."""
    for k, v in dict(OCULTO=128, ANCHO=512, INI=NUCLEO[0], FIN=NUCLEO[1]).items():
        setattr(con_loop, k, v)
    con_loop.MEZCLA = MEZCLA
    return con_loop.sidecar(d, T)


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


@pytest.fixture(scope="module")
def chico(tmp_path_factory):
    d = tmp_path_factory.mktemp("q4_sim")
    modelo_q4().save_pretrained(d / "m")
    ids = base.ventanas(N, L)
    np.save(d / "ventanas.npy", ids)
    mod = referencia.Modelo(d / "m", None, "cpu", "fp32")
    pasos = referencia.plan_base(4)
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
    np.testing.assert_array_equal(estado(c, "c03p0"), estado(chico.ref, "c03p0"))
    np.testing.assert_array_equal(
        c.final(k=5)["top_lp"], chico.ref.final(k=5)["top_lp"]
    )

    # Rotar todas las familias (pesos W R, entradas R^T x) no cambia la cuenta.
    rotada = sim.Receta(**{**APAGADO, "rotar": sim.ROTABLES})
    c, _ = simular(chico, tmp_path / "r", rotada)
    delta = np.abs(estado(c, "c03p0") - estado(chico.ref, "c03p0")).max()
    assert 0 < delta < 2e-4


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


CAPAS = (0, 1, 3)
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
    adentro = s.transformar(1, "linear_attn.in_proj_qkv", x)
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


def test_sk44_contra_float(tmp_path):
    """La QSA con la geometria real y la atencion entera emulada de sk44."""
    cfg = config_q4(
        num_attention_heads=16, num_key_value_heads=2, head_dim=256, indexer_head_dim=64
    )
    d = tmp_path / "m"
    modelo_q4(cfg).save_pretrained(d)
    mod = referencia.Modelo(d, None, "cpu", "fp32")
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
        2,
    )


def test_receta_entera_por_linea_de_comandos(chico, tmp_path, monkeypatch, capsys):
    ref = tmp_path / "ref.npz"
    argv = ["simular_w4a8.py", "--modelo", str(chico.mod.dir), "--dispositivo", "cpu"]
    argv += ["--ventanas", str(chico.dir / "ventanas.npy"), "--dtype", "fp32"]
    argv += ["--micro", str(MICRO), "--k", "10"]
    monkeypatch.setattr(
        sys, "argv", ["referencia.py", *argv[1:], "--trabajo", str(tmp_path / "r")]
    )
    sys.argv += ["--salida", str(ref)]
    referencia.main()
    tabla = tmp_path / "capas.tsv"
    argv += ["--calib", str(chico.dir / "ventanas.npy"), "--trabajo", str(tmp_path)]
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
    ad = sidecar(tmp_path / "ad", 2)
    a = types.SimpleNamespace(adaptador=str(ad), pasadas=0)
    pasos, extra, etiqueta = loop.preparar(a, chico.mod)
    assert sim.nucleo_de(pasos) == NUCLEO
    acs, cfg = {}, chico.mod.cfg
    for modo in ("0", "todas"):
        r = sim.Receta(pesos="fp", escala_hc="estatica", hess_pasadas=modo)
        _calibrar(chico, tmp_path / modo, r, pasos, extra, etiqueta)
        acs[modo] = {
            i: sim.Acumulador.cargar(sim.dir_capa(tmp_path / modo, i) / "hess.pt", cfg)
            for i in range(4)
        }
    for i in range(4):
        h0, ht = acs["0"][i], acs["todas"][i]
        en_nucleo = NUCLEO[0] <= i < NUCLEO[1]
        assert ht.pasos == ([f"c{i:02d}p0", f"c{i:02d}p1"] if en_nucleo else h0.pasos)
        n0, nt = h0.planas["moe"].n, ht.planas["moe"].n
        assert nt == (2 * n0 if en_nucleo else n0)
        assert torch.equal(h0.planas["moe"].H, ht.planas["moe"].H) != en_nucleo
        assert h0.apartada["x"].shape == (2, L, 4 * 128)
    # La coda calibra con la ultima pasada (la unica que la corre).
    assert acs["0"][3].pasos == ["c03p1"]

    # Con loop y todo apagado, la simulacion es la corrida de loop.py.
    ref = referencia.Corrida(
        chico.mod, chico.ids, tmp_path / "ref", pasos, micro=MICRO, extra=extra
    ).correr()
    c, _ = simular(
        chico, tmp_path / "sim", sim.Receta(**APAGADO), pasos=pasos, extra=extra
    )
    np.testing.assert_array_equal(estado(c, "c03p1"), estado(ref, "c03p1"))
