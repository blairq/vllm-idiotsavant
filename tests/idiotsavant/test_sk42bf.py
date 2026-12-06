# SPDX-License-Identifier: Apache-2.0
"""SK-42bf, SK-42bfr y SK-23bf en la placa contra sus emulaciones (VLLM_Q4_A8).

Que garantiza
-------------
* sk42bf_had_q8 y sk42bfr_had_q8: int8, escala y bf16 rotado bit a bit iguales a
  ``tools/idiotsavant/qwen4_looped/sk42bf_emu.py`` con 1, 9, 36 y 300 filas, con filas
  de paso mayor que 2048 (una vista) y con los bordes (ceros, subnormales, infinito,
  exponentes de 2^-120 a 2^100 en una fila).
* sk23bf: int8 y escala bit a bit iguales a ``sk23bf_emu.py`` con 1, 9, 144 y 2000
  filas y una fila de ceros.
* Lo mismo dentro de un grafo CUDA (como se sirve).
* ptxas no derrama registros.

ESTADO: escrito en una sesion sin GPU; NO corrio. En CPU pasan la emulacion contra
la simulacion y los pesos reales (test_sk42bf_emu.py) y la auditoria estricta.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q --noconftest \
        -p no:cacheprovider tests/idiotsavant/test_sk42bf.py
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

import sk23bf_emu as emu23  # noqa: E402
import sk42bf_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, GSCALE = 2048, 0.0123


def _k(archivo, entrada, warps):
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel(archivo, entrada, warps=warps)


def _signos():
    return np.random.default_rng(20260924).choice([-1, 1], HS).astype(np.int32)


def _x(filas, semilla):
    g = np.random.default_rng(semilla)
    x = g.standard_normal((filas, HS)) * 10.0 ** g.integers(-3, 3, (filas, 1))
    x[:, g.choice(HS, 3, replace=False)] *= 40.0
    return emu.bits_bf16(x)


def _bordes():
    x = np.zeros((4, HS), np.uint16)
    x[1, :] = 0x0001
    x[2, 7], x[2, 9] = 0x7F80, 0xFF80
    g = np.random.default_rng(3)
    x[3] = emu.bits_bf16(g.standard_normal(HS) * 2.0 ** g.integers(-120, 100, HS))
    return x


def _correr(xb, paso=HS, grafo=False):
    filas = xb.shape[0]
    sg = _signos()
    base = torch.zeros((filas, paso), dtype=torch.int16, device=DEV)
    base[:, :HS] = torch.from_numpy(xb.view(np.int16)).to(DEV)
    q = torch.zeros((filas, HS), dtype=torch.int8, device=DEV)
    esc = torch.zeros(filas, dtype=torch.float32, device=DEV)
    q2 = torch.zeros_like(q)
    esc2 = torch.zeros_like(esc)
    yb = torch.zeros((filas, HS), dtype=torch.int16, device=DEV)
    sgt = torch.from_numpy(sg).to(DEV)
    gs = torch.tensor([GSCALE], dtype=torch.float32, device=DEV)
    a = _k("sk42bf_had_q8.cu", "sk42bf_had_q8", 8)
    b = _k("sk42bfr_had_q8.cu", "sk42bfr_had_q8", 8)
    a.cargar(), b.cargar()

    def lanzar():
        a.lanzar((filas, 1), [base, sgt, q, esc, gs, paso])
        b.lanzar((filas, 1), [base, sgt, q2, esc2, gs, yb, paso])

    if grafo:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            lanzar()
        g.replay()
    else:
        lanzar()
    torch.cuda.synchronize()
    q_r, e_r, y_r = emu.sk42bfr_had_q8(xb, sg, GSCALE)
    for qq, ee in ((q, esc), (q2, esc2)):
        assert np.array_equal(qq.cpu().numpy(), q_r)
        assert np.array_equal(ee.cpu().numpy().view(np.uint32), e_r.view(np.uint32))
    assert np.array_equal(yb.cpu().numpy().view(np.uint16), y_r)


@pytest.mark.parametrize("filas", (1, 9, 36, 300))
def test_sk42bf_bit_a_bit(filas):
    _correr(_x(filas, 4200 + filas))


def test_sk42bf_vista_y_bordes():
    _correr(_x(9, 1), paso=HS + 64)
    _correr(_bordes())


def test_sk42bf_en_grafo():
    _correr(_x(9, 2), grafo=True)


def _gu(filas, semilla):
    g = np.random.default_rng(semilla)
    gu = g.standard_normal((filas, 512)) * 10.0 ** g.integers(-2, 2, (filas, 1))
    out = emu.bits_bf16(gu)
    out[0] = 0
    return out


@pytest.mark.parametrize("filas", (1, 9, 144, 2000))
def test_sk23bf_bit_a_bit(filas):
    gu = _gu(filas, 77 + filas)
    q = torch.zeros((filas, 256), dtype=torch.int8, device=DEV)
    esc = torch.zeros(filas, dtype=torch.float32, device=DEV)
    gs = torch.tensor([GSCALE], dtype=torch.float32, device=DEV)
    x = torch.from_numpy(gu.view(np.int16)).to(DEV)
    _k("sk23bf_silu_had_q8.cu", "sk23bf", 1).lanzar(
        (filas, 1), [x, q, esc, gs], sync=True
    )
    q_r, e_r = emu23.sk23bf_silu_had_q8(gu, GSCALE)
    distintos = int((q.cpu().numpy() != q_r).sum())
    assert distintos == 0, f"{distintos} de {q_r.size}"
    assert np.array_equal(esc.cpu().numpy().view(np.uint32), e_r.view(np.uint32))


def test_sin_derrame():
    for f, e, w in (
        ("sk42bf_had_q8.cu", "sk42bf_had_q8", 8),
        ("sk42bfr_had_q8.cu", "sk42bfr_had_q8", 8),
        ("sk23bf_silu_had_q8.cu", "sk23bf", 1),
    ):
        r = _k(f, e, w).recursos()
        assert r["derrame_st"] == 0 and r["derrame_ld"] == 0, (e, r)
