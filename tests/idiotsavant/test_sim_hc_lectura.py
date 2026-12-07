# SPDX-License-Identifier: Apache-2.0
"""``simular_w4a8.py --hc-lectura`` da lo mismo que ``estudio_hc_int8.py``.

Que garantiza
-------------
El gancho del simulador (``Simulador.al_cargar`` con ``Receta(hc_lectura=...)``)
cambia el ``forward`` de las GatedResidual de la capa y del mezclador final, y con
eso, sobre las mismas lecturas reales (residuos de ``datos/t/capas/base32``, ventana
1, un token de cada 4), el error de la entrada contra fp32 y el cambio maximo de las
compuertas de inject son los de ``datos/t/estudio_hc_int8/lecturas.tsv``. Lecturas:
attn de la capa 5 (GDN, sin PLE: su entrada es c04 tal cual) y el mezclador final
(c39). Solo CPU; se saltea sin los datos.
"""

import csv
import pathlib
import sys

import numpy as np
import pytest
import torch
import candado_gpu  # noqa: E402

QL = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(QL))

DATOS = candado_gpu.datos()
BASE32 = DATOS / "t" / "capas" / "base32"
TSV = DATOS / "t" / "estudio_hc_int8" / "lecturas.tsv"
EDICION = DATOS / "q4-ediciones" / "yanauto" / "edit_basis.safetensors"
CAPA = 5

pytestmark = pytest.mark.skipif(
    not (TSV.exists() and BASE32.exists() and (DATOS / "q4-bf16").exists()),
    reason="faltan base32, q4-bf16 o lecturas.tsv del estudio",
)


@pytest.fixture(scope="module")
def modelo():
    import referencia as ref

    return ref.Modelo(DATOS / "q4-bf16", DATOS / "q4-fp8", "cpu", "fp32", EDICION)


def _estudio():
    filas = list(csv.DictReader(open(TSV), delimiter="\t"))
    return {(f["lectura"], f["variante"]): f for f in filas}


def _residuo(paso):
    import estudio_hc_int8 as e

    h = np.load(BASE32 / f"{paso}.npy", mmap_mode="r")[e.VENTANA]
    return torch.from_numpy(np.array(h[:: e.PASO_TOKENS]))


def _modulos(modelo, combinar_y_nombres):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

    caja = torch.nn.Module()
    for nombre, pref, combinar in combinar_y_nombres:
        with torch.device("meta"):
            m = q4.Qwen4MoeTextGatedResidual(modelo.cfg, combinar)
        setattr(caja, nombre, modelo._cargar(m, pref, "", -1))
    return caja


@pytest.mark.parametrize("variante", ["bf16", "w8fh", "w8a8h16", "w8a8h"])
def test_igual_que_el_estudio(modelo, variante):
    import estudio_hc_int8 as e
    import simular_w4a8 as sim
    from referencia import Paso

    assert modelo.cfg.layer_types[CAPA] == "linear_attention"
    assert CAPA + 1 not in modelo.cfg.ple_layer_ids
    pref = modelo.P.pref
    estudio = _estudio()
    receta = sim.Receta(pesos="fp", rotar=(), hc_lectura=variante)
    s = sim.Simulador(receta, modelo.cfg)
    casos = (
        (Paso(f"c{CAPA:02d}p0", "capa", CAPA, 0), f"c{CAPA - 1:02d}p0",
         [("attn_hyper_connection", f"{pref}layers.{CAPA}.attn_hyper_connection.",
           True),
          ("mlp_hyper_connection", f"{pref}layers.{CAPA}.mlp_hyper_connection.",
           True)],
         "attn_hyper_connection", f"c{CAPA:02d}_attn"),
        (Paso("final", "final", 40), "c39p0",
         [("hyper_connection_mixer", f"{pref}hyper_connection_mixer.", False)],
         "hyper_connection_mixer", "final"),
    )
    with torch.no_grad():
        for paso, entrada, nombres, cual, lectura in casos:
            caja = _modulos(modelo, nombres)
            hc = getattr(caja, cual)
            ref = e.Lectura(hc, ()).cuenta(_residuo(entrada), "ref")
            s.al_cargar(paso, caja)
            sal = hc(_residuo(entrada)[None])
            ent = sal[0] if isinstance(sal, tuple) else sal
            fila = estudio[(lectura, variante)]
            err = e.rel(ent[0], ref[4])
            assert err == pytest.approx(float(fila["err_entrada"]), rel=1e-3), lectura
            if isinstance(sal, tuple):
                dg = float((sal[2][0] - ref[5]).abs().max())
                assert dg == pytest.approx(float(fila["g_max"]), rel=1e-3), lectura
                assert sal[1] is not None
            reg = s.hc_registro[lectura]
            assert reg["llamadas"] == 1 and reg["variante"] == variante
            assert (reg["err2"] / reg["ref2"]) ** 0.5 == pytest.approx(err, rel=1e-6)


def test_capas_fuera_del_rango_no_se_tocan(modelo):
    """--hc-lectura-capas 0:5 deja la capa 5 y el mezclador final con el forward
    de transformers."""
    import simular_w4a8 as sim
    from referencia import Paso

    pref = modelo.P.pref
    s = sim.Simulador(
        sim.Receta(pesos="fp", rotar=(), hc_lectura="w8a8h16", hc_lectura_capas="0:5"),
        modelo.cfg,
    )
    caja = _modulos(modelo, [
        ("attn_hyper_connection", f"{pref}layers.{CAPA}.attn_hyper_connection.", True),
        ("mlp_hyper_connection", f"{pref}layers.{CAPA}.mlp_hyper_connection.", True),
    ])
    s.al_cargar(Paso(f"c{CAPA:02d}p0", "capa", CAPA, 0), caja)
    fin = _modulos(modelo, [
        ("hyper_connection_mixer", f"{pref}hyper_connection_mixer.", False)])
    s.al_cargar(Paso("final", "final", 40), fin)
    for m in (caja.attn_hyper_connection, caja.mlp_hyper_connection,
              fin.hyper_connection_mixer):
        assert "forward" not in vars(m)
    assert not s.hc_registro


def test_ruido_en_la_capa_pedida(modelo):
    """--hc-ruido 5:1e-3 suma a la entrada de la HC de atencion de la capa 5 un ruido
    de norma relativa 1e-3 por token, fijo entre llamadas; la de mlp no cambia."""
    import simular_w4a8 as sim
    from referencia import Paso

    pref = modelo.P.pref
    salidas = {}
    for ruido in ("", f"{CAPA}:1e-3"):
        s = sim.Simulador(sim.Receta(pesos="fp", rotar=(), hc_lectura="bf16",
                                     hc_ruido=ruido), modelo.cfg)
        caja = _modulos(modelo, [
            ("attn_hyper_connection", f"{pref}layers.{CAPA}.attn_hyper_connection.",
             True),
            ("mlp_hyper_connection", f"{pref}layers.{CAPA}.mlp_hyper_connection.",
             True),
        ])
        s.al_cargar(Paso(f"c{CAPA:02d}p0", "capa", CAPA, 0), caja)
        h = _residuo(f"c{CAPA - 1:02d}p0")[None]
        with torch.no_grad():
            salidas[ruido] = (caja.attn_hyper_connection(h)[0],
                              caja.attn_hyper_connection(h)[0],
                              caja.mlp_hyper_connection(h)[0])
    a0, _, m0 = salidas[""]
    a1, a1b, m1 = salidas[f"{CAPA}:1e-3"]
    rel = ((a1 - a0).norm(dim=-1) / a0.norm(dim=-1)).mean()
    assert float(rel) == pytest.approx(1e-3, rel=1e-3)
    assert torch.equal(a1, a1b) and torch.equal(m0, m1)


def test_ruido_por_lectura_desde_archivo(modelo, tmp_path):
    """--hc-ruido archivo:TSV pone en cada lectura la REL de su fila (columna
    err_entrada, como el _hc.tsv de otra corrida), con un ruido distinto por
    lectura; el registro mide la entrada con el ruido. "todas:REL" usa las mismas
    semillas, "CAPA:REL" conserva la semilla 0, y una lectura sin fila es error."""
    import simular_w4a8 as sim
    from referencia import Paso

    tsv = tmp_path / "rel.tsv"
    tsv.write_text("lectura\terr_entrada\n"
                   f"c{CAPA:02d}_attn\t2e-3\nc{CAPA:02d}_mlp\t3e-3\n")
    assert sim.ruido_de_lectura(f"{CAPA}:1e-3", sim.ruidos_hc(f"{CAPA}:1e-3"),
                                f"c{CAPA:02d}_attn") == (1e-3, 0)
    assert (sim.ruido_de_lectura("todas:1e-3", {"*": 1e-3}, f"c{CAPA:02d}_mlp")[1]
            == sim.ruido_de_lectura(f"archivo:{tsv}", sim.ruidos_hc(f"archivo:{tsv}"),
                                    f"c{CAPA:02d}_mlp")[1])
    pref = modelo.P.pref
    salidas, regs = {}, {}
    for ruido in ("", f"archivo:{tsv}"):
        s = sim.Simulador(sim.Receta(pesos="fp", rotar=(), hc_lectura="bf16",
                                     hc_ruido=ruido), modelo.cfg)
        caja = _modulos(modelo, [
            ("attn_hyper_connection", f"{pref}layers.{CAPA}.attn_hyper_connection.",
             True),
            ("mlp_hyper_connection", f"{pref}layers.{CAPA}.mlp_hyper_connection.",
             True),
        ])
        s.al_cargar(Paso(f"c{CAPA:02d}p0", "capa", CAPA, 0), caja)
        h = _residuo(f"c{CAPA - 1:02d}p0")[None]
        with torch.no_grad():
            salidas[ruido] = (caja.attn_hyper_connection(h)[0],
                              caja.mlp_hyper_connection(h)[0])
        regs[ruido] = s.hc_registro
        if ruido:
            fin = _modulos(modelo, [
                ("hyper_connection_mixer", f"{pref}hyper_connection_mixer.", False)])
            with pytest.raises(KeyError, match="final"):
                s.al_cargar(Paso("final", "final", 40), fin)
    (a0, m0), (a1, m1) = salidas[""], salidas[f"archivo:{tsv}"]
    da, dm = a1 - a0, m1 - m0
    for d, x0, rel in ((da, a0, 2e-3), (dm, m0, 3e-3)):
        assert float((d.norm(dim=-1) / x0.norm(dim=-1)).mean()) == pytest.approx(
            rel, rel=1e-3)
    coseno = (da / da.norm(dim=-1, keepdim=True) * dm
              / dm.norm(dim=-1, keepdim=True)).sum(-1).abs().mean()
    assert float(coseno) < 0.05
    r = regs[f"archivo:{tsv}"][f"c{CAPA:02d}_attn"]
    err, total = (r["err2"] / r["ref2"]) ** 0.5, (r["err2_total"] / r["ref2"]) ** 0.5
    assert total == pytest.approx((err**2 + 2e-3**2) ** 0.5, rel=0.05)


def test_correccion_de_sesgo_y_guardado(modelo, tmp_path):
    """--hc-sesgo-guardar guarda por lectura la media por token del error de la
    entrada contra fp32; --hc-correccion con ese .npz se la resta a la entrada
    (en bf16), y el sesgo que queda medido en el registro es el de antes menos la
    correccion. w8a8h16_upbf deja Wu en BF16."""
    import types

    import estudio_hc_int8 as e
    import simular_w4a8 as sim
    from referencia import Paso

    pref = modelo.P.pref
    nombres = [("attn_hyper_connection",
                f"{pref}layers.{CAPA}.attn_hyper_connection.", True),
               ("mlp_hyper_connection",
                f"{pref}layers.{CAPA}.mlp_hyper_connection.", True)]
    h = _residuo(f"c{CAPA - 1:02d}p0")[None]
    npz = tmp_path / "sesgo.npz"
    corridas = {}
    for corr in ("", str(npz)):
        s = sim.Simulador(sim.Receta(pesos="fp", rotar=(), hc_lectura="w8a8h16",
                                     hc_correccion=corr), modelo.cfg)
        caja = _modulos(modelo, nombres)
        s.al_cargar(Paso(f"c{CAPA:02d}p0", "capa", CAPA, 0), caja)
        with torch.no_grad():
            corridas[corr] = caja.attn_hyper_connection(h)[0][0]
            caja.mlp_hyper_connection(h)
        if not corr:
            a = types.SimpleNamespace(tabla="", hc_sesgo_guardar=str(npz))
            sim.informar_hc(s, s.r, a, None)
            m = np.load(npz)[f"c{CAPA:02d}_attn"]
            ref = e.Lectura(caja.attn_hyper_connection, ()).cuenta(h[0], "ref")[4]
            assert np.allclose(m, (corridas[""] - ref).mean(0).numpy(), atol=1e-7)
        reg = s.hc_registro[f"c{CAPA:02d}_attn"]
        corridas[corr + "_media"] = reg["suma_e"] / reg["filas"]
    c = torch.from_numpy(m)
    lec = e.Lectura(caja.attn_hyper_connection, ("w8a8h16",))
    assert torch.equal(corridas[str(npz)], lec.cuenta(h[0], "w8a8h16", c)[4])
    resto = corridas[str(npz) + "_media"].float()
    print(f"sesgo antes {float(c.norm()):.4g} despues {float(resto.norm()):.4g}")
    assert float(resto.norm()) < 0.1 * float(c.norm())
    lec = e.Lectura(_modulos(modelo, nombres).attn_hyper_connection,
                    ("w8a8h16", "w8a8h16_upbf"))
    assert torch.equal(lec.pesos["w8a8h16_upbf"][0], lec.pesos["w8a8h16"][0])
    assert not torch.equal(lec.pesos["w8a8h16_upbf"][1], lec.pesos["w8a8h16"][1])


def test_emulacion_sk53_igual_que_el_gancho_w8fh(modelo):
    """La lectura int8 de los kernels (sk53_emu.py, bit a bit SK-53 + SK-54) da la
    entrada que mide el gancho del simulador con --hc-lectura w8fh (asi la medida de
    G-HC vale para el kernel): sobre 64 tokens reales de la capa 5, la diferencia
    entre los dos es chica al lado del error de w8fh contra fp32."""
    import estudio_hc_int8 as e
    import sk53_emu
    from sk41bf_emu import a_bf16

    from vllm.idiotsavant import hc_int8_q4 as h8

    pref = modelo.P.pref
    caja = _modulos(modelo, [
        ("attn_hyper_connection", f"{pref}layers.{CAPA}.attn_hyper_connection.", True)])
    hc = caja.attn_hyper_connection
    h = _residuo(f"c{CAPA - 1:02d}p0")[:64].float()
    lec = e.Lectura(hc, ("w8fh",))
    with torch.no_grad():
        _, _, _, _, ent_g, g_g = lec.cuenta(h, "w8fh")
        _, _, _, _, ent_r, _ = lec.cuenta(h, "ref")
        wd = torch.cat([hc.input_mix_weight_down.weight,
                        hc.block_inject_weight.weight]).bfloat16()
        pw = {k: v.numpy() for k, v in h8.convertir(
            wd, hc.input_mix_weight_up.weight.bfloat16()).items()}
    pw["sg_d"], pw["sg_u"] = h8.signos(8192).numpy(), h8.signos(256).numpy()
    bits = lambda x: a_bf16(x.float().numpy())  # noqa: E731
    cero = np.zeros((h.shape[0], 2048), np.uint16)
    _, _, ent_k, z_k = sk53_emu.lectura(
        bits(h), cero, cero[:, :4], bits(hc.hc_norm.weight.detach()), pw, float(lec.eps))
    from sk41bf_emu import a_f32

    ent_k = torch.from_numpy(a_f32(ent_k))
    dif = e.rel(ent_k, ent_g)
    err = e.rel(ent_g, ent_r)
    err_k = e.rel(ent_k, ent_r)
    g_k = 2 * torch.sigmoid(torch.from_numpy(a_f32(z_k[:, 256:260])) / 4)
    print(f"\nemulacion contra gancho {dif:.2e}; error contra fp32: gancho {err:.3e} "
          f"emulacion {err_k:.3e}; |g| max {float((g_k - g_g).abs().max()):.2e}")
    assert dif < 0.1 * err
    assert err_k == pytest.approx(err, rel=0.05)
