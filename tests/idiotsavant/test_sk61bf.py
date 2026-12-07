# SPDX-License-Identifier: Apache-2.0
"""SK-61bf (compuerta de la QSA + H2048 + int8, VLLM_Q4_QSA_SIG) en la placa.

Que garantiza
-------------
* int8 y escala bit a bit iguales a ``tools/idiotsavant/qwen4_looped/sk61bf_emu.py``
  con 1, 2, 3, 8 y 300 filas, con filas de paso mayor que 2048 (vistas: la compuerta
  sale de un tensor mas ancho) y con bordes (gate de -90 a 90, a subnormal, ceros).
* Lo mismo dentro de un grafo CUDA (como se sirve).
* Contra el camino de hoy (``a * sigmoid(gate)`` compilado por Inductor y SK-42bf):
  imprime cuantos int8 difieren y el mayor salto (se espera 0 o 1 paso, en pocos).
* ``test_tiempos``: us por llamada (grafo, 16 juegos de entradas) de SK-61bf contra
  Inductor + SK-42bf, con 1, 2, 4 y 8 filas. Imprime ``sk61 T=t ...``.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s \
        --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_sk61bf.py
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

import sk61bf_emu as emu  # noqa: E402
from sk42bf_emu import bits_bf16  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, GSCALE, COPIAS = 2048, np.float32(0.0123), 16


def _signos():
    return np.random.default_rng(20260924).choice([-1, 1], HS).astype(np.int32)


def _ag(T, seed):
    r = np.random.default_rng(seed)
    a = r.standard_normal((T, HS)) * 10.0 ** r.integers(-3, 2, (T, 1))
    a[:, r.choice(HS, 3, replace=False)] *= 40.0
    g = r.standard_normal((T, HS)) * 4.0
    return bits_bf16(a), bits_bf16(g)


def _bordes():
    a, g = _ag(4, 11)
    g[0, :16] = bits_bf16(np.linspace(-90, 90, 16, dtype=np.float32))
    a[1, :] = 0x0001
    a[2, :] = 0
    g[3] = bits_bf16(np.random.default_rng(3).uniform(-85, 85, HS))
    return a, g


def _gpu(bits, paso=HS):
    base = torch.zeros((bits.shape[0], paso), dtype=torch.int16, device=DEV)
    base[:, :HS] = torch.from_numpy(bits.view(np.int16)).to(DEV)
    return base.view(torch.bfloat16)[:, :HS]


def _gs():
    return torch.tensor([GSCALE], dtype=torch.float32, device=DEV)


def _correr(a, g, paso_a=HS, paso_g=HS, grafo=False):
    from vllm.idiotsavant import sig_q4

    at, gt = _gpu(a, paso_a), _gpu(g, paso_g)
    sg = torch.from_numpy(_signos()).to(DEV)
    gs = _gs()
    if grafo:
        sig_q4.sig_q8_cuda(at, gt, sg, gs)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            q, esc = sig_q4.sig_q8_cuda(at, gt, sg, gs)
        gr.replay()
    else:
        q, esc = sig_q4.sig_q8_cuda(at, gt, sg, gs)
    torch.cuda.synchronize()
    q_r, e_r = emu.sk61bf_sig_had_q8(a, g, _signos(), GSCALE)
    distintos = int((q.cpu().numpy() != q_r).sum())
    assert distintos == 0, f"{distintos} de {q_r.size}"
    assert np.array_equal(
        esc.cpu().numpy().reshape(-1).view(np.uint32), e_r.view(np.uint32)
    )


@pytest.mark.parametrize("T", (1, 2, 3, 8, 300))
def test_bit_a_bit(T):
    _correr(*_ag(T, 600 + T))


def test_vistas_y_bordes():
    _correr(*_ag(8, 5), paso_a=HS + 64, paso_g=2 * HS)
    _correr(*_bordes())


def test_en_grafo():
    _correr(*_ag(8, 6), grafo=True)


def _hoy():
    return torch.compile(lambda a, g: a * torch.sigmoid(g), dynamic=False)


def test_contra_inductor():
    from vllm.idiotsavant import a8_q4, sig_q4

    sg = torch.from_numpy(_signos()).to(DEV)
    gs = _gs()
    f = _hoy()
    print()
    for T in (1, 8, 300):
        a, g = _ag(T, 700 + T)
        at, gt = _gpu(a), _gpu(g)
        q, esc = sig_q4.sig_q8_cuda(at, gt, sg, gs)
        x = f(at, gt)
        q2, esc2 = a8_q4.q8_cuda(x, sg, gs)
        torch.cuda.synchronize()
        dq = (q.int() - q2.int()).abs()
        dx = int((bits_bf16(x.float().cpu().numpy()) != emu.compuerta(a, g)).sum())
        de = int((esc != esc2).sum())
        print(
            f"sk61 contra Inductor T={T}: x distinto en {dx} de {T * HS}; int8 "
            f"distinto en {int((dq > 0).sum())} (salto max {int(dq.max())}); "
            f"escala distinta en {de} de {T} filas"
        )
        assert int(dq.max()) <= 1


def _us(llamadas, veces=20) -> float:
    for f in llamadas:
        f()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for f in llamadas:
            f()
    gr.replay()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(veces):
        gr.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (veces * len(llamadas))


def test_tiempos():
    """us por llamada: SK-61bf contra Inductor (a * sigmoid(g)) + SK-42bf."""
    from vllm.idiotsavant import a8_q4, sig_q4

    sg = torch.from_numpy(_signos()).to(DEV)
    gs = _gs()
    f = _hoy()
    print()
    for T in (1, 2, 4, 8):
        ent = [tuple(map(_gpu, _ag(T, 800 + i))) for i in range(COPIAS)]
        nuestro = _us([lambda e=e: sig_q4.sig_q8_cuda(e[0], e[1], sg, gs) for e in ent])
        hoy = _us([lambda e=e: a8_q4.q8_cuda(f(e[0], e[1]), sg, gs) for e in ent])
        solo = _us([lambda e=e: a8_q4.q8_cuda(e[0], sg, gs) for e in ent])
        print(
            f"sk61 T={T}: SK-61bf {nuestro:.2f} us | Inductor + SK-42bf {hoy:.2f} us"
            f" | SK-42bf solo {solo:.2f} us"
        )
