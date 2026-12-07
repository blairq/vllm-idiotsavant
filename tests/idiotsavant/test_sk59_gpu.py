# SPDX-License-Identifier: Apache-2.0
"""sk59_ple_conv en la placa (la parte CPU: test_sk59.py).

Que garantiza: contra ``sk59_emu``, el estado nuevo bit a bit y la salida a 1 ulp de
bf16 (exp y division de fast-math), en verificacion (1 a 8 filas, vuelta atras, bloque
nulo), en decode (sin estado inicial, bloque nulo en cero) y en arbol (``padre`` y
``ventana``), con D = 8192 y el estado en las dos formas ([D][CAP] y [CAP][D]); y en la
placa, verificar T filas da los mismos bits que T pasos de una fila (aceptar todas).
``test_tiempos`` imprime sk59 contra el torch de hoy con T = 1, 2, 4 y 8 (``-s``).

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk59_gpu.py
"""

import ctypes
import importlib.util
import pathlib

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "sk59_emu", RAIZ / "tools/idiotsavant/qwen4_looped/sk59_emu.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
D = 8192
MAXL = 8
CAP = E.VEN + MAXL - 1
NULO = ctypes.c_uint64(0)


@pytest.fixture(scope="module")
def kernel():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk59_ple_conv.cu", "sk59_ple_conv", warps=4)


def _g(a, dtype=None):
    if a is None:
        return NULO
    t = torch.from_numpy(np.ascontiguousarray(a))
    if t.dtype == torch.uint16:
        t = t.view(torch.int16)
    return t.to(dtype).cuda() if dtype else t.cuda()


def _lanzar(kernel, x, estado, w, sidx, qsl=None, nacc=None, ventana=None,
            padre=None, inicial=None, cd_primero=True):
    """Devuelve (salida bits, estado bits [B, D, CAP])."""
    xg = _g(x)
    est = _g(estado) if cd_primero else _g(np.ascontiguousarray(
        estado.transpose(0, 2, 1))).transpose(1, 2)
    out = torch.full_like(xg, 0x5A5A)
    R = len(sidx)
    i32 = torch.int32
    kernel.lanzar(
        (D // 128, R),
        [xg, ctypes.c_int64(D), out, ctypes.c_int64(D), est,
         ctypes.c_int64(est.stride(0)), ctypes.c_int64(est.stride(1)),
         ctypes.c_int64(est.stride(2)), _g(w), _g(qsl, i32),
         _g(np.asarray(sidx), i32), 1, _g(nacc, i32), _g(ventana, i32),
         _g(padre, i32), _g(None if inicial is None else np.asarray(inicial, np.uint8)),
         R, D, MAXL], sync=True)
    return (out.cpu().numpy().view(np.uint16),
            est.contiguous().cpu().numpy().view(np.uint16))


def _azar(rng, forma, escala=1.0):
    return E.bf16((rng.standard_normal(forma) * escala).astype(np.float32))


def _ulp(a, b):
    fa, fb = E.f32(a).astype(np.float64), E.f32(b).astype(np.float64)
    return np.max(np.abs(fa - fb) / (np.maximum(np.abs(fb), 2.0 ** -126) * 2.0 ** -7))


@gpu
@pytest.mark.parametrize("cd_primero", [True, False])
def test_verificacion_contra_la_emulacion(kernel, cd_primero):
    rng = np.random.default_rng(1)
    largos, nacc, sidx = [8, 5, 1], [3, 1, 8], [1, 0, 2]
    qsl = np.concatenate([[0], np.cumsum(largos)]).astype(np.int32)
    x, w = _azar(rng, (qsl[-1] + 2, D)), _azar(rng, (D, 4), 0.5)
    estado = _azar(rng, (3, D, CAP))
    ref, ref_est = E.sk59_emu(x, estado, w, sidx, qsl=qsl, nacc=nacc, maxl=MAXL)
    out, est = _lanzar(kernel, x, estado, w, sidx, qsl=qsl, nacc=nacc,
                       cd_primero=cd_primero)
    assert _ulp(out[: qsl[-1]], ref[: qsl[-1]]) <= 1.0
    assert (out[qsl[-1]:] == 0x5A5A).all()            # filas de relleno: no se tocan
    assert np.array_equal(est, ref_est)


@gpu
def test_decode_contra_la_emulacion(kernel):
    rng = np.random.default_rng(2)
    sidx, inicial = [1, 0, 2, 3], [1, 1, 0, 1]
    x, w = _azar(rng, (4, D)), _azar(rng, (D, 4), 0.5)
    estado = _azar(rng, (4, D, CAP))
    ref, ref_est = E.sk59_emu(x, estado, w, sidx, inicial=inicial)
    out, est = _lanzar(kernel, x, estado, w, sidx, inicial=inicial)
    assert _ulp(out, ref) <= 1.0 and not out[1].any()
    assert np.array_equal(est, ref_est)


@gpu
def test_arbol_contra_la_emulacion(kernel):
    rng = np.random.default_rng(3)
    padre = np.array([-1, 0, 1, 0, 2, 3, 4, 1], np.int32)
    x, w = _azar(rng, (MAXL, D)), _azar(rng, (D, 4), 0.5)
    estado = _azar(rng, (2, D, CAP))
    ven = np.array([E.ventana_siguiente([0, 2, 5])], np.int32)  # una ventana cualquiera
    args = dict(qsl=np.array([0, MAXL], np.int32), ventana=ven, padre=padre)
    ref, ref_est = E.sk59_emu(x, estado, w, [1], maxl=MAXL, **args)
    out, est = _lanzar(kernel, x, estado, w, [1], **args)
    assert _ulp(out, ref) <= 1.0 and np.array_equal(est, ref_est)


@gpu
def test_t_filas_igual_a_t_pasos_de_una(kernel):
    rng = np.random.default_rng(4)
    x, w = _azar(rng, (MAXL, D)), _azar(rng, (D, 4), 0.5)
    estado = _azar(rng, (2, D, CAP))
    out, _ = _lanzar(kernel, x, estado, w, [1], qsl=np.array([0, MAXL], np.int32),
                     nacc=[1])
    est = estado
    for i in range(MAXL):
        o, est = _lanzar(kernel, x[i:i + 1], est, w, [1],
                         qsl=np.array([0, 1], np.int32), nacc=[1])
        assert np.array_equal(o[0], out[i]), i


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


@gpu
@pytest.mark.parametrize("T", [1, 2, 4, 8])
def test_tiempos(kernel, T):
    """Un pedido con T filas, D = 8192, en un grafo (tibio: el estado entra en la L2):
    sk59 contra el camino de torch de hoy (T = 1: decode,
    ``_short_conv_dilated_decode_batched``; T > 1: verificacion,
    ``_short_conv_dilated_spec_batched``). Antes de medir, las dos salidas a 2 ulp
    (torch en la placa suma la conv en otro orden; la exactitud la dan las otras)."""
    import types

    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer as P

    rng = np.random.default_rng(10 + T)
    falso = types.SimpleNamespace(conv_state_len=E.VEN, short_conv_dilation=E.DIL)
    xb, wb = _azar(rng, (T, D)), _azar(rng, (D, 4), 0.5)
    eb = _azar(rng, (2, D, CAP))
    x = _g(xb).view(torch.bfloat16)
    w = _g(wb).view(torch.bfloat16)
    est_t = _g(eb).view(torch.bfloat16)
    est_k = est_t.clone()
    sidx = torch.tensor([1], dtype=torch.int32, device="cuda")
    qsl = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    nacc = torch.tensor([1], dtype=torch.int32, device="cuda")
    ini = torch.ones(1, dtype=torch.bool, device="cuda")
    out = torch.empty_like(x)
    i32 = ctypes.c_int64
    args = [x, i32(D), out, i32(D), est_k, i32(est_k.stride(0)), i32(est_k.stride(1)),
            i32(est_k.stride(2)), w, qsl if T > 1 else NULO, sidx, 1,
            nacc if T > 1 else NULO, NULO, NULO,
            NULO if T > 1 else ini.view(torch.uint8), 1, D, MAXL]

    def sk59():
        kernel.lanzar((D // 128, 1), args)

    def hoy():
        if T == 1:
            return P._short_conv_dilated_decode_batched(falso, x, est_t, w, sidx, ini)
        return P._short_conv_dilated_spec_batched(falso, x, est_t, w, sidx, qsl, nacc,
                                                 MAXL)

    sk59()
    ref = hoy()
    torch.cuda.synchronize()
    a = out.view(torch.int16).cpu().numpy().view(np.uint16)
    b = ref.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    assert _ulp(a, b) <= 2.0
    us59 = _us([sk59] * 200)
    us_hoy = _us([hoy] * 200)
    print(f"\nsk59 T={T}: {us59:.2f} us por llamada; torch de hoy "
          f"({'decode' if T == 1 else 'verificacion'}): {us_hoy:.2f} us "
          f"({us_hoy / us59:.1f} veces)")
