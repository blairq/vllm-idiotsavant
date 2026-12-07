# SPDX-License-Identifier: Apache-2.0
"""SK-60 (kernels/cuda/sk60_gemv_w4a8.cu, vllm/idiotsavant/gemv_q4.py) en la placa.

Que garantiza
-------------
* Bit a bit contra la emulacion (tools/idiotsavant/qwen4_looped/sk60_emu.py) con 1,
  2, 3, 5, 8 y 16 filas (m1, m2 y SK-42bf + q8/q16), en las formas del Qwen4 por
  placa (GDN juntas 6272, QSA juntas 5248, o_proj/out_proj 2048) y en una de un solo
  tramo (32), con pesos y escalas al azar, escalas en el tope (4096) y entradas con
  columnas grandes.
* Contra el camino de hoy (SK-42bf + Marlin W4A8 con los mismos pesos), 1, 2, 8 y 16
  filas: a lo sumo 1 ulp de bf16 por elemento (la unica diferencia es el redondeo de
  la suma fp32 entre bloques de Marlin); imprime cuantos elementos difieren.
* Escalas int16 hasta 32767, 1, 8 y 16 filas: bit a bit con la emulacion (cota int64).
* En un grafo CUDA (1 y 8 filas), repetido: siempre los mismos bits (el espacio de
  trabajo vuelve a cero en cada lanzamiento) e iguales a los de fuera del grafo.
* Tiempos (``test_tiempos``, T = 1, 2, 4, 8, 16): lineas ``SK60 tiempo T=t: forma |
  us X | sk42bf + marlin us Y`` (las lee tiempos_q4.py, fuente ``sk60``), con 16
  juegos de pesos distintos por llamada para que no queden en la L2.

    .venv/bin/python -m pytest -q -s --confcutdir=tests/idiotsavant \
        -p no:cacheprovider tests/idiotsavant/test_sk60.py
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

QL = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(QL))

import sk60_emu as emu  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("sin placa", allow_module_level=True)

DEV = "cuda"
HS, GRUPO = 2048, 128
FORMAS = {"tramo": 32, "o_proj/out_proj": 2048, "qsa juntas": 5248, "gdn juntas": 6272}
COPIAS = 16


def _signos():
    from vllm.idiotsavant import a8_q4

    return torch.from_numpy(a8_q4.signos_semilla(HS, 20260924)).to(DEV, torch.int32)


def _pesos(n, seed, smax=4096):
    g = torch.Generator(device=DEV).manual_seed(seed)
    wq = torch.randint(-(2**31), 2**31 - 1, (HS // 16, 2 * n), dtype=torch.int32,
                       generator=g, device=DEV)
    s = torch.randint(1, smax + 1, (HS // GRUPO, n), dtype=torch.int16, generator=g,
                      device=DEV)
    s[0, : min(n, 8)] = 4096
    return wq, s.view(torch.bfloat16)


def _x(T, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn((T, HS), generator=g, device=DEV) * torch.exp(
        torch.rand((T, 1), generator=g, device=DEV) * 6 - 3
    )
    x[:, torch.randint(0, HS, (8,), generator=g, device=DEV)] *= 40
    return x.bfloat16()


GS = 0.0123


def _gs():
    return torch.tensor([GS], dtype=torch.float32, device=DEV)


def _emu(x, sg, wq, ws):
    xb = x.view(torch.int16).cpu().numpy().view(np.uint16)
    return emu.sk60(xb, sg.cpu().numpy(), np.float32(GS), wq.cpu().numpy(),
                    ws.view(torch.int16).cpu().numpy())


def _bits(y):
    return y.view(torch.int16).cpu().numpy().view(np.uint16)


@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 16])
@pytest.mark.parametrize("forma", list(FORMAS))
def test_bit_a_bit(forma, T):
    from vllm.idiotsavant import gemv_q4

    n = FORMAS[forma]
    sg = _signos()
    wq, ws = _pesos(n, 10 + n + T)
    x = _x(T, 20 + T)
    y = gemv_q4.gemv_cuda(x, sg, _gs(), wq, ws)
    torch.cuda.synchronize()
    np.testing.assert_array_equal(_bits(y), _emu(x, sg, wq, ws))
    # otro reparto (1 bloque por SM): mismos bits, el espacio quedo en cero
    y1 = gemv_q4.gemv_cuda(x, sg, _gs(), wq, ws, por_sm=1)
    assert torch.equal(y.view(torch.int16), y1.view(torch.int16))
    sumas, cuenta = gemv_q4.espacio(x.device)
    assert int(sumas.abs().sum()) == 0 and int(cuenta.abs().sum()) == 0


_MARLIN: dict = {}


@pytest.mark.parametrize("T", [1, 8, 16])
def test_escalas_de_todo_el_rango(T):
    """Escalas int16 hasta 32767 (fuera de lo que deja procesar_escalas): el producto
    ancho y la suma int64 siguen exactos, bit a bit con la emulacion."""
    from vllm.idiotsavant import gemv_q4

    sg = _signos()
    wq, ws = _pesos(2048, 50 + T, smax=32767)
    x = _x(T, 60 + T)
    y = gemv_q4.gemv_cuda(x, sg, _gs(), wq, ws)
    np.testing.assert_array_equal(_bits(y), _emu(x, sg, wq, ws))


def _marlin(x, sg, wq, ws):
    """El camino de hoy: SK-42bf + Marlin W4A8 (espacio de Marlin reservado una vez:
    fuera de la cuenta del tiempo)."""
    from vllm import _custom_ops as ops
    from vllm.idiotsavant import a8_q4
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new,
    )
    from vllm.scalar_type import scalar_types

    if not _MARLIN:
        _MARLIN["vacio"] = torch.empty(0, dtype=torch.int32, device=DEV)
        _MARLIN["ws"] = marlin_make_workspace_new(torch.device(DEV), 4)
        _MARLIN["gs"] = _gs()
    v = _MARLIN["vacio"]
    q, esc = a8_q4.q8_cuda(x, sg, _MARLIN["gs"])
    return ops.marlin_gemm(
        q, None, wq, None, ws, esc, None, v, v, v, _MARLIN["ws"], scalar_types.uint4b8,
        size_m=x.shape[0], size_n=ws.shape[1], size_k=HS, is_k_full=True,
        use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False,
    )


@pytest.mark.parametrize("T", [1, 2, 8, 16])
@pytest.mark.parametrize("forma", [f for f, n in FORMAS.items() if n % 64 == 0])
def test_contra_marlin(forma, T):
    """SK-60 contra SK-42bf + Marlin con los mismos pesos. Las dos salidas se comparan
    con el valor exacto (la suma entera por esc, en float64): SK-60 redondea UNA vez
    (medio ulp de bf16, y el fp32 intermedio); Marlin pasa cada parcial de K a fp32 y
    los suma en fp32 entre bloques, asi que su error se mide contra la magnitud L1 del
    producto (esc * sum |q| |w4 - 8| s16), no contra el resultado: con cancelacion
    puede pasar de 1 ulp de bf16 sin estar mal. Imprime la mayor diferencia en ulp con
    fila, columna y los valores."""
    from vllm.idiotsavant import a8_q4, gemv_q4

    n = FORMAS[forma]
    sg, gs = _signos(), _gs()
    wq, ws = _pesos(n, 30 + n + T)
    x = _x(T, 40 + T)
    y = gemv_q4.gemv_cuda(x, sg, gs, wq, ws)
    ref = _marlin(x, sg, wq, ws)
    q, esc = a8_q4.q8_cuda(x, sg, gs)
    q = q.cpu().numpy().astype(np.float64)
    esc = esc.cpu().numpy().astype(np.float64).reshape(-1, 1)
    w4 = emu.desempacar(wq.cpu().numpy(), n).astype(np.float64) - 8
    s16 = emu.escalas(ws.view(torch.int16).cpu().numpy(), n).astype(np.float64)
    sw = np.repeat(s16, GRUPO, axis=0)
    exacto = (q @ (w4 * sw)) * esc
    l1 = (np.abs(q) @ (np.abs(w4) * sw)) * esc
    ys = y.float().cpu().numpy().astype(np.float64)
    ym = ref.float().cpu().numpy().astype(np.float64)
    a = y.view(torch.int16).int().cpu()
    b = ref.view(torch.int16).int().cpu()
    ulp = (a - b).abs().numpy()
    f, c = np.unravel_index(int(ulp.argmax()), ulp.shape)
    print(f"SK60 contra marlin {forma} T={T}: {int((ulp > 0).sum())} de {ulp.size} "
          f"distintos, {int((ulp > 1).sum())} con mas de 1 ulp; max {int(ulp[f, c])} "
          f"ulp en fila {f} columna {c}: sk60 {ys[f, c]:.6g} marlin {ym[f, c]:.6g} "
          f"exacto {exacto[f, c]:.6g} L1 {l1[f, c]:.6g}")
    # SK-60: medio ulp de bf16 del exacto mas el fp32 intermedio
    medio = np.ldexp(1.0, np.frexp(np.abs(exacto))[1] - 9)
    assert np.all(np.abs(ys - exacto) <= medio * (1 + 2.0**-15) + 1e-30)
    # Marlin: medio ulp de bf16 mas hasta 16 redondeos fp32 sobre la magnitud L1
    tope = np.ldexp(1.0, np.frexp(np.abs(ym))[1] - 9) + 16 * 2.0**-24 * l1 + 1e-30
    malos = np.abs(ym - exacto) > tope
    assert not malos.any(), (int(malos.sum()), np.argwhere(malos)[:4])


@pytest.mark.parametrize("T", [1, 8])
def test_en_grafo(T):
    from vllm.idiotsavant import gemv_q4

    sg, gs = _signos(), _gs()  # fuera de la captura: nada de copias CPU -> GPU adentro
    wq, ws = _pesos(6272, 7)
    x = _x(T, 8)
    fuera = gemv_q4.gemv_cuda(x, sg, gs, wq, ws).clone()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = gemv_q4.gemv_cuda(x, sg, gs, wq, ws)
        y2 = gemv_q4.gemv_cuda(x, sg, gs, wq, ws)
    for _ in range(5):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y.view(torch.int16), fuera.view(torch.int16))
        assert torch.equal(y2.view(torch.int16), fuera.view(torch.int16))


def _us(llamadas, veces=20) -> float:
    for f in llamadas:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in llamadas:
            f()
    g.replay()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(veces):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (veces * len(llamadas))


def test_tiempos():
    """SK-60 contra SK-42bf + Marlin W4A8, 1 a 16 filas (DFlash2 verifica ~8), formas
    del Qwen4 por placa. Con T >= 3 los dos lados incluyen SK-42bf."""
    from vllm.idiotsavant import gemv_q4

    sg, gs = _signos(), _gs()
    for T in (1, 2, 4, 8, 16):
        xs = [_x(T, 200 + i) for i in range(COPIAS)]
        for forma, n in FORMAS.items():
            if n < 2048:
                continue
            pesos = [_pesos(n, 300 + i) for i in range(COPIAS)]
            nuestro = _us([lambda x=x, p=p: gemv_q4.gemv_cuda(x, sg, gs, *p)
                           for x, p in zip(xs, pesos)])
            hoy = _us([lambda x=x, p=p: _marlin(x, sg, *p) for x, p in zip(xs, pesos)])
            mb = HS * n / 2 / 1e6
            print(f"SK60 tiempo T={T}: {forma} {HS}x{n} ({mb:.2f} MB, "
                  f"{mb * 1e3 / nuestro:.0f} GB/s) | us {nuestro:.2f} | "
                  f"sk42bf + marlin us {hoy:.2f}")


def test_tiempos_frio_tibio():
    """El numero que decide para DFlash2 (verifica hasta 8 filas): por forma y T = 1,
    2, 4, 8, us por llamada en frio (16 juegos de pesos distintos, mas que la L2) y en
    tibio (el mismo juego 16 veces) de SK-60, de SK-42bf + Marlin (el camino de hoy) y,
    con T = 1 y 8, de Marlin solo (con el int8 ya hecho: si su tiempo no depende de
    T). Imprime ``sk60 FORMA T=t CAMINO frio X us tibio Y us``."""
    from vllm import _custom_ops as ops
    from vllm.idiotsavant import a8_q4, gemv_q4
    from vllm.scalar_type import scalar_types

    sg, gs = _signos(), _gs()
    _marlin(_x(1, 0), sg, *_pesos(2048, 0))  # reserva el espacio de Marlin
    v = _MARLIN["vacio"]
    print()
    for forma, n in FORMAS.items():
        if n < 2048:
            continue
        pesos = [_pesos(n, 400 + i) for i in range(COPIAS)]
        for T in (1, 2, 4, 8):
            x = _x(T, 500 + T)
            q, esc = a8_q4.q8_cuda(x, sg, gs)

            def solo(p, q=q, esc=esc, T=T, n=n):
                ops.marlin_gemm(
                    q, None, p[0], None, p[1], esc, None, v, v, v, _MARLIN["ws"],
                    scalar_types.uint4b8, size_m=T, size_n=n, size_k=HS,
                    is_k_full=True, use_atomic_add=False, use_fp32_reduce=True,
                    is_zp_float=False)

            caminos = [
                ("SK-60", lambda p, x=x: gemv_q4.gemv_cuda(x, sg, gs, *p)),
                ("SK-42bf+Marlin", lambda p, x=x: _marlin(x, sg, *p)),
            ]
            if T in (1, 8):
                caminos.append(("Marlin-solo", solo))
            for nombre, f in caminos:
                frio = _us([lambda p=p, f=f: f(p) for p in pesos])
                tibio = _us([lambda f=f, p0=pesos[0]: f(p0)] * COPIAS)
                print(f"sk60 {forma} 2048x{n} T={T} {nombre} frio {frio:.2f} us "
                      f"tibio {tibio:.2f} us")
