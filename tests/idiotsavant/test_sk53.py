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


# --- SK-55: la misma lectura de 1 fila en un lanzamiento persistente ---------------------


@pytest.mark.parametrize("filas_wd", [272, 256])
@pytest.mark.parametrize("pendiente", [True, False])
def test_sk55_bit_a_bit(pendiente, filas_wd):
    """SK-55 da bit a bit lo de la emulacion (la de SK-53 + SK-54) y no marca error."""
    from vllm.idiotsavant import hc_int8_q4 as h8

    d = _datos(1, filas_wd, 5500 + filas_wd + pendiente)
    if not pendiente:
        d["y"] = np.zeros_like(d["y"])
        d["iny"] = np.zeros_like(d["iny"])
    pw = _convertir(d)
    t = {k: _t(v) for k, v in d.items()}
    k, _, err, _ = h8._sk55_placa(t["h"].device)
    assert k is not None, "SK-55 no entra en la placa"
    err.zero_()
    ho, xn, ent, zi = h8.lectura_cuda1(
        t["h"], t["y"] if pendiente else None, t["iny"] if pendiente else None,
        t["w"], pw["qd"], pw["sd"], pw["qu"], pw["su"], EPS,
    )
    torch.cuda.synchronize()
    assert h8.error_sk55(t["h"].device) == 0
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


def test_sk55_recursos_y_coresidencia():
    """Sin derrame, y los 128 bloques entran a la vez: registros x hilos, shared y
    bloques por SM contra lo que la API de ocupacion dice de la placa."""
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    r = Kernel("sk55_hc_lectura_i8.cu", "sk55_hc_lectura_i8", warps=8).recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
    dev = torch.device(DEV, torch.cuda.current_device())
    k, _, _, lugares = h8._sk55_placa(dev)
    pr = torch.cuda.get_device_properties(dev)
    regs_warp = -(-r["registros"] * 32 // 256) * 256  # granularidad de 256 por warp
    por_regs = 65536 // (regs_warp * 8)
    por_smem = (100 * 1024) // (r["smem"] + 1024)  # 1 KB reservado por bloque en sm_86
    print(f"\nsk55: {r}; por SM: {por_regs} por registros, {por_smem} por shared, "
          f"{1536 // 256} por hilos; API {lugares // pr.multi_processor_count} x "
          f"{pr.multi_processor_count} SM = {lugares} lugares para {h8.BLOQUES_SK55} bloques")
    assert k is not None and lugares >= h8.BLOQUES_SK55
    assert min(por_regs, por_smem, 6) * pr.multi_processor_count >= h8.BLOQUES_SK55


VUELTAS_55 = 100  # x 1000 lanzamientos por grafo = 10^5


@pytest.mark.parametrize("ocupada", [False, True])
def test_sk55_grafo_1e5(ocupada):
    """10^5 lanzamientos en un grafo CUDA (1000 por grafo, 100 reproducciones); con
    ocupada, otro stream de la placa corre GEMM grandes a la vez. Ninguna barrera llega
    al tope y la salida queda bit a bit igual a la de un lanzamiento suelto."""
    from vllm.idiotsavant import hc_int8_q4 as h8

    d = _datos(1, 272, 5555)
    pw = _convertir(d)
    t = {k: _t(v) for k, v in d.items()}
    dev = t["h"].device
    k, ctr, err, _ = h8._sk55_placa(dev)
    assert k is not None
    ref = h8.lectura_cuda1(t["h"], t["y"], t["iny"], t["w"], pw["qd"], pw["sd"],
                           pw["qu"], pw["su"], EPS)
    torch.cuda.synchronize()
    ref = [_np(x) for x in ref]
    sg_d, sg_u = h8.signos_placa(dev)
    ho, xn = torch.empty_like(t["h"]), torch.empty_like(t["h"])
    pp = torch.empty((1, HC, h8.COL_PASO), dtype=torch.float32, device=DEV)
    ent = torch.empty((1, HS), dtype=torch.bfloat16, device=DEV)
    zi = torch.empty((1, HC), dtype=torch.bfloat16, device=DEV)

    def f():
        k.lanzar((h8.BLOQUES_SK55, 1),
                 [t["h"], ho, xn, t["y"], t["iny"], t["w"], pw["qd"], sg_d, pp, pw["sd"],
                  pw["qu"], pw["su"], sg_u, ent, zi, ctr, err, 1, 260, EPS])

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(1000):
            f()
    err.zero_()
    otro = torch.cuda.Stream()
    a = torch.randn((4096, 4096), device=DEV).bfloat16()
    torch.cuda.synchronize()
    ini = torch.cuda.Event(enable_timing=True)
    fin = torch.cuda.Event(enable_timing=True)
    distintas = 0
    ms = 0.0
    for _ in range(VUELTAS_55):
        ho.zero_()
        ent.zero_()
        torch.cuda.synchronize()
        if ocupada:
            with torch.cuda.stream(otro):
                for _ in range(40):
                    a @ a
        with torch.cuda.stream(s):
            ini.record()
            g.replay()
            fin.record()
        torch.cuda.synchronize()
        ms += ini.elapsed_time(fin)
        sal = [_np(x) for x in (ho, xn, ent, zi)]
        distintas += sum(int((x != r).any()) for x, r in zip(sal, ref))
    e = int(err.item())
    print(f"\nsk55 10^5 lanzamientos ocupada={ocupada}: error {e}, reproducciones con "
          f"salida distinta {distintas}, {ms * 1000 / (VUELTAS_55 * 1000):.2f} us por "
          f"lanzamiento (con la otra carga)")
    assert e == 0 and distintas == 0


def test_sk55_tiempos():
    """1 fila, frio y tibio: SK-55 y sus builds de medida (prefetch de up al entrar,
    espera con __nanosleep, barrera sola, grilla vacia, cada fase
    con la barrera), contra SK-53 +
    SK-54 y SK-40bbf + cuBLAS + SK-41bfm. Imprime ``lectura_i8 filas 1 KERNEL frio X us
    tibio Y us``."""
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant import hc_q4

    g = torch.Generator(device=DEV).manual_seed(55)
    pesos = []
    for _ in range(NU):
        wd = (torch.randn((272, HC * HS), generator=g, device=DEV) * 0.01).bfloat16()
        up = (torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05).bfloat16()
        c = h8.convertir(wd, up)
        c.update(wd=wd, up=up,
                 w=(torch.randn(HC * HS, generator=g, device=DEV) * 0.05).bfloat16())
        pesos.append(c)
    dev = torch.device(DEV, torch.cuda.current_device())
    sg_d, sg_u = h8.signos_placa(dev)
    hc_q4._cero(dev)
    h = torch.randn((1, HC * HS), generator=g, device=DEV).bfloat16()
    y = torch.randn((1, HS), generator=g, device=DEV).bfloat16()
    iny = torch.randn((1, 272), generator=g, device=DEV).bfloat16()[:, 256:260]
    ho, xn = torch.empty_like(h), torch.empty_like(h)
    ent = torch.empty((1, HS), dtype=torch.bfloat16, device=DEV)
    zi = torch.empty((1, HC), dtype=torch.bfloat16, device=DEV)
    pp = torch.empty((1, HC, h8.COL_PASO), dtype=torch.float32, device=DEV)
    k40 = hc_q4._kernel("sk40bbf_hc_norma_at.cu", "sk40bbf_hc_norma_at", 8)

    def hoy(p):
        k40.lanzar((1, HC), [h, ho, xn, y, iny, p["w"], HS, 272, EPS])
        zz = torch.nn.functional.linear(xn, p["wd"])
        hc_q4.compuerta_sk41bfm(zz, xn, p["up"], ent)

    def dos(p):
        h8.lectura_cuda(h, y, iny, p["w"], p["qd"], p["sd"], p["qu"], p["su"], EPS)

    variantes = (("SK-55", ()), ("SK-55-con-prefetch", ("-DPREF55=1",)),
                 ("SK-55-con-nanosleep", ("-DSUENO55=1",)),
                 ("SK-55-con-nanosleep-y-prefetch", ("-DSUENO55=1", "-DPREF55=1")),
                 ("SK-55-solo-barrera", ("-DABL55=1",)),
                 ("SK-55-solo-barrera-con-nanosleep", ("-DABL55=1", "-DSUENO55=1")),
                 ("SK-55-grilla-vacia", ("-DABL55=2",)),
                 ("SK-55-fase-A+barrera", ("-DABL55=3",)),
                 ("SK-55-barrera+fase-B", ("-DABL55=4",)))
    caminos = [("SK-40bbf+cuBLAS+SK-41bfm", hoy), ("SK-53+SK-54", dos)]
    errs = []
    for nombre, defs in variantes:
        k, ctr, err, _ = h8._sk55_placa(dev, defs)
        assert k is not None
        errs.append(err)

        def f(p, k=k, ctr=ctr, err=err):
            k.lanzar((h8.BLOQUES_SK55, 1),
                     [h, ho, xn, y, iny, p["w"], p["qd"], sg_d, pp, p["sd"], p["qu"],
                      p["su"], sg_u, ent, zi, ctr, err, 1, 260, EPS])

        caminos.append((nombre, f))
    print()
    for nombre, f in caminos:
        frio = _us([lambda p=p, f=f: f(p) for p in pesos])
        tibio = _us([lambda f=f: f(pesos[0])] * NU)
        print(f"lectura_i8 filas 1 {nombre} frio {frio:.2f} us tibio {tibio:.2f} us")
    torch.cuda.synchronize()
    assert all(int(e.item()) == 0 for e in errs)


def test_sk55_tope_marca_error():
    """Con la meta de la barrera inalcanzable (-DMETA55=1) el kernel no se cuelga: al tope
    de espera marca el bit 0 de la palabra de error y arma solo los parciales; con el
    error ya marcado, los lanzamientos siguientes van directo por ese camino. En los dos
    casos la salida es bit a bit la de la emulacion y el contador queda alineado. Con el
    tope servido (sin -DTOPE55_NS) mide cuanto tarda en rendirse (<= 10 ms) y cuanto
    cuesta un lanzamiento ya caido."""
    from vllm.idiotsavant import hc_int8_q4 as h8

    d = _datos(1, 272, 5501)
    pw = _convertir(d)
    t = {k: _t(v) for k, v in d.items()}
    dev = t["h"].device
    pe = {k: v.cpu().numpy() for k, v in pw.items()}
    pe["sg_d"] = h8.signos(HC * HS).numpy()
    pe["sg_u"] = h8.signos(RANGO).numpy()
    ref = emu.lectura(d["h"], d["y"], d["iny"], d["w"], pe, EPS)
    sg_d, sg_u = h8.signos_placa(dev)
    ho, xn = torch.empty_like(t["h"]), torch.empty_like(t["h"])
    pp = torch.empty((1, HC, h8.COL_PASO), dtype=torch.float32, device=DEV)
    ent = torch.empty((1, HS), dtype=torch.bfloat16, device=DEV)
    zi = torch.empty((1, HC), dtype=torch.bfloat16, device=DEV)
    print()
    for defs in (("-DMETA55=1", "-DTOPE55_NS=20000"), ("-DMETA55=1",)):
        k, ctr, err, _ = h8._sk55_placa(dev, defs)
        assert k is not None
        err.zero_()
        ms = []
        for _ in range(3):
            for x in (ho, xn, ent, zi):
                x.zero_()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            k.lanzar((h8.BLOQUES_SK55, 1),
                     [t["h"], ho, xn, t["y"], t["iny"], t["w"], pw["qd"], sg_d, pp,
                      pw["sd"], pw["qu"], pw["su"], sg_u, ent, zi, ctr, err, 1, 260, EPS])
            b.record()
            torch.cuda.synchronize()
            ms.append(a.elapsed_time(b))
            assert int(err.item()) & 1
            _bit_a_bit(_np(ho), ref[0], "ho")
            _bit_a_bit(_np(xn), ref[1], "xn")
            _bit_a_bit(_np(ent), ref[2], "entrada")
            _bit_a_bit(_np(zi), ref[3][:, RANGO : RANGO + HC], "z de inject")
        assert int(ctr[0].item()) == 3 * h8.BLOQUES_SK55
        print(f"sk55 caida {' '.join(defs)}: rendirse {ms[0]:.3f} ms, ya caido "
              f"{ms[1]:.3f} y {ms[2]:.3f} ms por lanzamiento")
        if defs == ("-DMETA55=1",):
            assert ms[0] <= 10.0


def test_op_lectura_i8_en_grafo():
    """El op del modelo (idiotsavant::q4_hc_lectura_i8): 1 fila por SK-55 dentro de un
    grafo CUDA, bit a bit la emulacion; 2 filas por el camino bf16 de hoy (SK-40bbf +
    cuBLAS + SK-41bfm), bit a bit esas mismas funciones llamadas a mano."""
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant import hc_q4

    d = _datos(2, 272, 5577)
    pw = _convertir(d)
    t = {k: _t(v) for k, v in d.items()}
    up = t["wu"].contiguous()
    wd = t["wd"].contiguous()

    def op(filas):
        return torch.ops.idiotsavant.q4_hc_lectura_i8(
            t["h"][:filas], t["y"][:filas], t["iny"][:filas], t["w"], wd, up, pw["qd"],
            pw["sd"], pw["qu"], pw["su"], EPS)

    op(1)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sal = op(1)
    for x in sal:
        x.zero_()
    g.replay()
    torch.cuda.synchronize()
    pe = {k: v.cpu().numpy() for k, v in pw.items()}
    pe["sg_d"] = h8.signos(HC * HS).numpy()
    pe["sg_u"] = h8.signos(RANGO).numpy()
    ho_r, _, ent_r, z_r = emu.lectura(d["h"][:1], d["y"][:1], d["iny"][:1], d["w"], pe, EPS)
    _bit_a_bit(_np(sal[0]), ho_r, "ho")
    _bit_a_bit(_np(sal[1]), ent_r, "entrada")
    _bit_a_bit(_np(sal[2]), z_r[:, RANGO : RANGO + HC], "z de inject")
    assert h8.error_sk55(t["h"].device) == 0
    ho2, ent2, zi2 = op(2)
    ho_b, xn_b = hc_q4.norma_cuda(t["h"], t["y"], t["iny"], t["w"], EPS)
    z_b = torch.nn.functional.linear(xn_b, wd)
    ent_b = hc_q4.compuerta_cuda(z_b, xn_b, up)
    torch.cuda.synchronize()
    _bit_a_bit(_np(ho2), _np(ho_b), "ho de 2 filas")
    _bit_a_bit(_np(ent2), _np(ent_b), "entrada de 2 filas")
    _bit_a_bit(_np(zi2), _np(z_b[:, RANGO : RANGO + HC].contiguous()), "inject de 2 filas")



def _ref_emu(d, filas=1):
    from vllm.idiotsavant import hc_int8_q4 as h8

    pw = _convertir(d)
    pe = {k: v.cpu().numpy() for k, v in pw.items()}
    pe["sg_d"] = h8.signos(HC * HS).numpy()
    pe["sg_u"] = h8.signos(RANGO).numpy()
    ho, _, ent, z = emu.lectura(d["h"][:filas], d["y"][:filas], d["iny"][:filas], d["w"],
                                pe, EPS)
    return pw, (ho, ent, z[:, RANGO : RANGO + HC])


def test_sk55_grafos_en_streams_laterales():
    """Como captura vLLM: por cada captura un stream nuevo, con una pasada en vivo y la
    captura en ese stream; despues los grafos se reproducen en el stream por defecto,
    intercalados con lecturas en vivo (otra ranura). 200 vueltas: bit a bit la
    emulacion, error 0, cada contador usado en su valor de reposo (multiplo de 128)."""
    from vllm.idiotsavant import hc_int8_q4 as h8

    d = _datos(1, 272, 5588)
    pw, ref = _ref_emu(d)
    t = {k: _t(v) for k, v in d.items()}
    dev = t["h"].device
    k, ctr, err, _ = h8._sk55_placa(dev)
    assert k is not None
    err.zero_()
    up, wd = t["wu"].contiguous(), t["wd"].contiguous()

    def op():
        return torch.ops.idiotsavant.q4_hc_lectura_i8(
            t["h"], t["y"], t["iny"], t["w"], wd, up, pw["qd"], pw["sd"], pw["qu"],
            pw["su"], EPS)

    grafos = []
    for _ in range(2):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            op()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                sal = op()
        torch.cuda.synchronize()
        grafos.append((g, sal))
    tabla = h8._ranuras[(dev.index, ())]
    assert len(set(tabla.values())) >= 3  # dos streams de captura y el de defecto
    for vuelta in range(200):
        salidas = []
        for g, sal in grafos:
            for x in sal:
                x.zero_()
            g.replay()
            salidas.append(sal)
        salidas.append(op())
        torch.cuda.synchronize()
        for sal in salidas:
            for x, r, nombre in zip(sal, ref, ("ho", "entrada", "z de inject")):
                _bit_a_bit(_np(x), r, f"{nombre} (vuelta {vuelta})")
    assert int(err.item()) == 0
    usados = sorted(set(tabla.values()))
    valores = [int(ctr[r].item()) for r in usados]
    print(f"\nranuras {usados}: contadores {valores}")
    assert all(v % h8.BLOQUES_SK55 == 0 for v in valores)


def test_sk55_dos_streams_a_la_vez():
    """Dos lecturas lanzadas a la vez en dos streams, cada una con su ranura (contador),
    300 vueltas: las dos salidas bit a bit su emulacion en TODAS las vueltas (con un
    contador compartido podian mezclar tickets y dar mal sin error). El error se pone en
    cero en cada vuelta; se cuenta en cuantas se marco (la barrera llego al tope y el
    bloque armo los parciales solo: lento, correcto)."""
    from vllm.idiotsavant import hc_int8_q4 as h8

    defs = ("-DDOS_STREAMS55=1",)  # misma cuenta; su propio juego de contadores y error
    da, db = _datos(1, 272, 5591), _datos(1, 272, 5592)
    pa, ra = _ref_emu(da)
    pb, rb = _ref_emu(db)
    ta = {k: _t(v) for k, v in da.items()}
    tb = {k: _t(v) for k, v in db.items()}
    dev = ta["h"].device
    k, ctr, err, _ = h8._sk55_placa(dev, defs)
    assert k is not None
    sg_d, sg_u = h8.signos_placa(dev)

    def salidas():
        return [torch.empty_like(ta["h"]), torch.empty_like(ta["h"]),
                torch.empty((1, HC, h8.COL_PASO), dtype=torch.float32, device=DEV),
                torch.empty((1, HS), dtype=torch.bfloat16, device=DEV),
                torch.empty((1, HC), dtype=torch.bfloat16, device=DEV)]

    oa, ob = salidas(), salidas()

    def lanzar(t, pw, o, r):
        k.lanzar((h8.BLOQUES_SK55, 1),
                 [t["h"], o[0], o[1], t["y"], t["iny"], t["w"], pw["qd"], sg_d, o[2],
                  pw["sd"], pw["qu"], pw["su"], sg_u, o[3], o[4], ctr[r : r + 1], err, 1,
                  260, EPS])

    sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
    marcadas = 0
    for vuelta in range(300):
        err.zero_()
        for o in (oa, ob):
            o[0].zero_()
            o[3].zero_()
        sa.wait_stream(torch.cuda.current_stream())
        sb.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(sa):
            lanzar(ta, pa, oa, 0)
        with torch.cuda.stream(sb):
            lanzar(tb, pb, ob, 1)
        torch.cuda.synchronize()
        marcadas += int(err.item()) & 1
        for o, r, nombre in ((oa, ra, "A"), (ob, rb, "B")):
            _bit_a_bit(_np(o[0]), r[0], f"ho {nombre} (vuelta {vuelta})")
            _bit_a_bit(_np(o[3]), r[1], f"entrada {nombre} (vuelta {vuelta})")
            _bit_a_bit(_np(o[4]), r[2], f"z de inject {nombre} (vuelta {vuelta})")
    print(f"\nsk55 dos streams a la vez: 300 vueltas bit a bit, error marcado en {marcadas}; "
          f"contadores {int(ctr[0].item())} y {int(ctr[1].item())}")
    assert int(ctr[0].item()) == int(ctr[1].item()) == 300 * h8.BLOQUES_SK55
