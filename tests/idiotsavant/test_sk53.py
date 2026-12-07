# SPDX-License-Identifier: Apache-2.0
"""SK-53 + SK-54 (lectura de la HC con pesos int8, w8fh) en la placa contra su
emulacion, y los tiempos de la lectura en frio.

Que garantiza
-------------
* ho, xn, la entrada y las 4 columnas de inject de z son bit a bit los de
  ``tools/idiotsavant/qwen4_looped/sk53_emu.py`` con 1 a 4 filas, con y sin escritura
  pendiente, con down/inject de 272 filas (C = 260) y con el mezclador final (256).
* ho y xn son bit a bit los de SK-40bbf (la norma no cambia al partirla por stream).
* Los pesos son los de ``hc_int8_q4.convertir`` (la cuenta del estudio y del simulador).
* ptxas no derrama registros en ninguno de los dos.
* ``test_tiempos``: us por lectura en frio (cada llamada con otros pesos, como en el
  modelo) y en tibio, con 1 a 4 filas, contra SK-40bbf + cuBLAS + SK-41bfm y contra
  SK-52bf + SK-41bfm; bytes de pesos leidos y GB/s efectivos. Imprime filas
  ``lectura_i8 filas N KERNEL frio X us tibio Y us``.
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import sk53_emu as emu  # noqa: E402
from sk41bf_emu import a_bf16, a_f32  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, HC, RANGO, EPS = 2048, 4, 256, 1e-6


def _datos(filas, filas_wd, semilla):
    g = np.random.default_rng(semilla)
    h = g.standard_normal((filas, HC, HS)) * np.array([1.0, 3.0, 0.5, 8.0])[:, None]
    h[:, :, g.choice(HS, 3, replace=False)] *= 40.0
    bf = lambda x: a_bf16(np.asarray(x, np.float32))  # noqa: E731
    return dict(
        h=bf(h.reshape(filas, -1)),
        w=bf(0.3 * g.standard_normal(HC * HS)),
        y=bf(2 * g.standard_normal((filas, HS))),
        iny=bf(3 * g.standard_normal((filas, HC))),
        wd=bf(0.02 * g.standard_normal((filas_wd, HC * HS))),
        wu=bf(0.05 * g.standard_normal((HC * HS, RANGO))),
    )


def _t(b):
    return torch.from_numpy(np.ascontiguousarray(b).view(np.int16)).to(DEV).view(
        torch.bfloat16
    )


def _np(t):
    return t.view(torch.int16).cpu().numpy().view(np.uint16)


def _bit_a_bit(a, ref, nombre):
    distintos = a != ref
    if distintos.any():
        dif = np.abs(a_f32(a) - a_f32(ref))[distintos].max()
        pytest.fail(f"{nombre}: {int(distintos.sum())} de {distintos.size} "
                    f"elementos distintos, max |dif| {dif:.3e}")


def _convertir(d):
    from vllm.idiotsavant import hc_int8_q4 as h8

    p = h8.convertir(_t(d["wd"]).cpu(), _t(d["wu"]).cpu())
    return {k: v.to(DEV) for k, v in p.items()}


@pytest.mark.parametrize("filas_wd", [272, 256])
@pytest.mark.parametrize("pendiente", [True, False])
@pytest.mark.parametrize("filas", [1, 2, 3, 4])
def test_bit_a_bit(filas, pendiente, filas_wd):
    from vllm.idiotsavant import hc_int8_q4 as h8

    d = _datos(filas, filas_wd, 5300 + filas)
    if not pendiente:
        d["y"] = np.zeros_like(d["y"])
        d["iny"] = np.zeros_like(d["iny"])
    pw = _convertir(d)
    t = {k: _t(v) for k, v in d.items()}
    ho, xn, ent, zi = h8.lectura_cuda(
        t["h"], t["y"] if pendiente else None, t["iny"] if pendiente else None,
        t["w"], pw["qd"], pw["sd"], pw["qu"], pw["su"], EPS,
    )
    torch.cuda.synchronize()
    pe = {k: v.cpu().numpy() for k, v in pw.items()}
    pe["sg_d"] = h8.signos(HC * HS).numpy()
    pe["sg_u"] = h8.signos(RANGO).numpy()
    ho_r, xn_r, ent_r, z_r = emu.lectura(d["h"], d["y"], d["iny"], d["w"], pe, EPS)
    _bit_a_bit(_np(ho), ho_r, "ho")
    _bit_a_bit(_np(xn), xn_r, "xn")
    _bit_a_bit(_np(ent), ent_r, "entrada")
    if filas_wd == 272:
        _bit_a_bit(_np(zi), z_r[:, RANGO : RANGO + HC], "z de inject")
    else:
        assert zi is None


def test_norma_igual_que_sk40bbf():
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant import hc_q4

    d = _datos(3, 272, 77)
    pw = _convertir(d)
    t = {k: _t(v) for k, v in d.items()}
    ho, xn, _, _ = h8.lectura_cuda(t["h"], t["y"], t["iny"], t["w"], pw["qd"],
                                   pw["sd"], pw["qu"], pw["su"], EPS)
    ho4, xn4 = hc_q4.norma_cuda(t["h"], t["y"], t["iny"], t["w"], EPS)
    torch.cuda.synchronize()
    _bit_a_bit(_np(ho), _np(ho4), "ho contra SK-40bbf")
    _bit_a_bit(_np(xn), _np(xn4), "xn contra SK-40bbf")


@pytest.mark.parametrize("cu,entrada,warps", [
    ("sk53_hc_norma_down_i8.cu", "sk53_hc_norma_down_i8", 8),
    ("sk54_hc_compuerta_i8.cu", "sk54_hc_compuerta_i8", 4),
])
def test_sin_derrame(cu, entrada, warps):
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    r = Kernel(cu, entrada, warps=warps).recursos()
    print(f"\n{entrada}: {r}")
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r


NU = 100  # juegos de pesos distintos para medir en frio (100 x 4,3 MB, mas que la L2)


def _us(llamadas, vueltas=5):
    """us por llamada: las llamadas en un grafo CUDA, la mejor de varias vueltas."""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for f in llamadas[:3]:
            f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for f in llamadas:
            f()
    g.replay()
    torch.cuda.synchronize()
    mejor = float("inf")
    for _ in range(vueltas):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        mejor = min(mejor, a.elapsed_time(b) * 1000 / len(llamadas))
    return mejor


def test_tiempos():
    """Una lectura entera en frio y en tibio, con 1 a 4 filas: SK-53 + SK-54 contra
    SK-40bbf + cuBLAS + SK-41bfm y contra SK-52bf + SK-41bfm."""
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant import hc_q4

    g = torch.Generator(device=DEV).manual_seed(53)
    pesos = []
    for _ in range(NU):
        wd = (torch.randn((272, HC * HS), generator=g, device=DEV) * 0.01).bfloat16()
        up = (torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05).bfloat16()
        c = h8.convertir(wd, up)
        pesos.append(dict(
            wd=wd, up=up, qd=c["qd"], sd=c["sd"], qu=c["qu"], su=c["su"],
            w=(torch.randn(HC * HS, generator=g, device=DEV) * 0.05).bfloat16(),
        ))
    h8.signos_placa(torch.device(DEV, torch.cuda.current_device()))
    hc_q4._cero(torch.device(DEV, torch.cuda.current_device()))
    bytes_i8 = 272 * HC * HS + HC * HS * RANGO + 4 * (272 + HC * HS)
    bytes_i8_leidos = 260 * HC * HS + HC * HS * RANGO + 4 * (260 + HC * HS)
    print()
    for filas in (1, 2, 3, 4):
        h = torch.randn((filas, HC * HS), generator=g, device=DEV).bfloat16()
        y = torch.randn((filas, HS), generator=g, device=DEV).bfloat16()
        z0 = torch.randn((filas, 272), generator=g, device=DEV).bfloat16()
        iny = z0[:, RANGO : RANGO + HC]
        ho, xn = torch.empty_like(h), torch.empty_like(h)
        z = torch.empty((filas, 272), dtype=torch.bfloat16, device=DEV)
        ent = torch.empty((filas, HS), dtype=torch.bfloat16, device=DEV)
        k40 = hc_q4._kernel("sk40bbf_hc_norma_at.cu", "sk40bbf_hc_norma_at", 8)

        def hoy(p):
            k40.lanzar((filas, HC), [h, ho, xn, y, iny, p["w"], HS, 272, EPS])
            zz = torch.nn.functional.linear(xn, p["wd"])
            hc_q4.compuerta_sk41bfm(zz, xn, p["up"], ent)

        def c1(p):
            hc_q4.norma_down_sk52bf(h, y, iny, HS, 272, p["w"], p["wd"], ho, xn, z, EPS)
            hc_q4.compuerta_sk41bfm(z, xn, p["up"], ent)

        def i8(p):
            h8.lectura_cuda(h, y, iny, p["w"], p["qd"], p["sd"], p["qu"], p["su"], EPS)

        sg_d, sg_u = h8.signos_placa(h.device)
        pp = torch.empty((filas, HC, h8.COL_PASO), dtype=torch.float32, device=DEV)
        zi = torch.empty((filas, HC), dtype=torch.bfloat16, device=DEV)
        k53 = hc_q4._kernel("sk53_hc_norma_down_i8.cu", "sk53_hc_norma_down_i8", 8)
        k54 = hc_q4._kernel("sk54_hc_compuerta_i8.cu", "sk54_hc_compuerta_i8", 4)
        paso = HC * h8.COL_PASO

        def s53(p):
            k53.lanzar((26, HC), [h, ho, xn, y, iny, p["w"], p["qd"], sg_d, pp, HS, 272,
                                  paso, h8.COL_PASO, 260, EPS, filas])

        def s54(p):
            k54.lanzar((HS // 8, 1), [pp, p["sd"], p["qu"], p["su"], sg_u, xn, ent, zi,
                                      paso, h8.COL_PASO, HC, 260, filas])

        res = {}
        for nombre, f in (("SK-40bbf+cuBLAS+SK-41bfm", hoy),
                          ("SK-52bf+SK-41bfm", c1), ("SK-53+SK-54", i8),
                          ("SK-53", s53), ("SK-54", s54)):
            frio = _us([lambda p=p, f=f: f(p) for p in pesos])
            tibio = _us([lambda f=f: f(pesos[0])] * NU)
            res[nombre] = (frio, tibio)
        f53, t53 = res["SK-53+SK-54"]
        for ref in ("SK-40bbf+cuBLAS+SK-41bfm", "SK-52bf+SK-41bfm"):
            print(f"lectura_i8 filas {filas} SK-53+SK-54 frio {f53:.2f} us tibio "
                  f"{t53:.2f} us | {ref} frio {res[ref][0]:.2f} us tibio "
                  f"{res[ref][1]:.2f} us")
        for k in ("SK-53", "SK-54"):
            print(f"lectura_i8 filas {filas} {k} solo frio {res[k][0]:.2f} us tibio "
                  f"{res[k][1]:.2f} us")
        print(f"lectura_i8 filas {filas} bytes de pesos {bytes_i8} guardados, "
              f"{bytes_i8_leidos} leidos; {bytes_i8_leidos / f53 / 1e3:.0f} GB/s "
              f"efectivos en frio; piso a 900 GB/s {bytes_i8_leidos / 900e3:.2f} us")


def test_ablaciones():
    """Atribucion del tiempo de SK-53 y SK-54 con 1 fila, por fase: builds de medida
    (-DABL53 / -DABL54, el kernel servido se compila sin ellos) que cortan fases.
    Imprime ``ablacion KERNEL NIVEL frio X us tibio Y us``."""
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant import hc_q4
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    g = torch.Generator(device=DEV).manual_seed(54)
    pesos = []
    for _ in range(NU):
        wd = (torch.randn((272, HC * HS), generator=g, device=DEV) * 0.01).bfloat16()
        up = (torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05).bfloat16()
        c = h8.convertir(wd, up)
        c["w"] = (torch.randn(HC * HS, generator=g, device=DEV) * 0.05).bfloat16()
        pesos.append(c)
    filas = 1
    h = torch.randn((filas, HC * HS), generator=g, device=DEV).bfloat16()
    y = torch.randn((filas, HS), generator=g, device=DEV).bfloat16()
    iny = torch.randn((filas, 272), generator=g, device=DEV).bfloat16()[:, 256:260]
    ho, xn = torch.empty_like(h), torch.empty_like(h)
    ent = torch.empty((filas, HS), dtype=torch.bfloat16, device=DEV)
    zi = torch.empty((filas, HC), dtype=torch.bfloat16, device=DEV)
    pp = torch.randn((filas, HC, h8.COL_PASO), generator=g, device=DEV)
    sg_d, sg_u = h8.signos_placa(h.device)
    paso = HC * h8.COL_PASO
    niveles53 = ((1, "vacio"), (2, "solo leer pesos"), (3, "pesos + GEMV"),
                 (4, "+ norma"), (0, "+ Hadamard 2048 (entero)"))
    niveles54 = ((1, "vacio"), (2, "solo leer pesos"), (3, "pesos + GEMV"),
                 (4, "+ compuertas y promedio"), (5, "+ SiLU"),
                 (0, "+ Hadamard 256 (entero)"))
    print()
    for nivel, nombre in niveles53:
        k = Kernel("sk53_hc_norma_down_i8.cu", "sk53_hc_norma_down_i8",
                   defs=[f"-DABL53={nivel}"] if nivel else [], warps=8)
        k.cargar()

        def f(p, k=k):
            k.lanzar((26, HC), [h, ho, xn, y, iny, p["w"], p["qd"], sg_d, pp, HS, 272,
                                paso, h8.COL_PASO, 260, EPS, filas])

        frio = _us([lambda p=p: f(p) for p in pesos])
        tibio = _us([lambda: f(pesos[0])] * NU)
        print(f"ablacion SK-53 {nivel} {nombre}: frio {frio:.2f} us tibio {tibio:.2f} us")
    for nivel, nombre in niveles54:
        k = Kernel("sk54_hc_compuerta_i8.cu", "sk54_hc_compuerta_i8",
                   defs=[f"-DABL54={nivel}"] if nivel else [], warps=4)
        k.cargar()

        def f(p, k=k):
            k.lanzar((HS // 8, 1), [pp, p["sd"], p["qu"], p["su"], sg_u, xn, ent, zi,
                                    paso, h8.COL_PASO, HC, 260, filas])

        frio = _us([lambda p=p: f(p) for p in pesos])
        tibio = _us([lambda: f(pesos[0])] * NU)
        print(f"ablacion SK-54 {nivel} {nombre}: frio {frio:.2f} us tibio {tibio:.2f} us")
