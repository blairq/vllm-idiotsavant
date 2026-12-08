# SPDX-License-Identifier: Apache-2.0
"""SK-56b (``VLLM_Q4_LM_HEAD_SK56B``): el lm_head int8 de 1 a 16 filas, bit a bit SK-56.

* El contrato de punto flotante del .cu (``PTX-FP``/``SASS-FP``) y sin derrames.
* Bit a bit igual a SK-56 (``lm_head_int8_q4.sk56`` con la llave apagada) y a
  ``lm_head_int8_q4.emular`` con 1 a 16 filas, y con la forma real (N = 124.160).
* ``test_tiempos``: us por llamada con la forma real, SK-56 contra SK-56b, 1, 2, 4, 8 y
  16 filas. Imprime filas ``sk56b``.
"""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
FUENTE = RAIZ / "vllm/idiotsavant/kernels/cuda/sk56b_cabeza_i8.cu"
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
toolkit = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")),
    reason="necesita nvcc, ptxas y cuobjdump")
DEV = "cuda"
K, N_PLACA = 2048, 124160


def _li8():
    os.environ.pop("VLLM_Q4_LM_HEAD_SK56B", None)
    from vllm.idiotsavant import lm_head_int8_q4

    return lm_head_int8_q4


def _datos(T, N, semilla):
    g = torch.Generator(device=DEV).manual_seed(semilla)
    xq = torch.randint(-127, 128, (T, K), generator=g, device=DEV, dtype=torch.int8)
    q = torch.randint(-127, 128, (N, K), generator=g, device=DEV, dtype=torch.int8)
    sx = torch.rand(T, generator=g, device=DEV) * 0.1 + 1e-3
    s = torch.rand(N, generator=g, device=DEV) * 1e-3 + 1e-5
    return xq, sx, q, s


@toolkit
def test_contrato_de_punto_flotante():
    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"), str(FUENTE)]
    r = subprocess.run(orden + ["--estricto"], capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sum("ptx ok, sass ok" in x for x in r.stdout.splitlines()) == 1, r.stdout


@toolkit
def test_sin_derrame():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    r = Kernel("sk56b_cabeza_i8.cu", "sk56b_cabeza_i8", warps=8).recursos()
    print(f"\nsk56b_cabeza_i8: {r}")
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r


@gpu
@pytest.mark.parametrize("T", [1, 2, 3, 7, 8, 9, 15, 16])
def test_bit_a_bit(T):
    li8 = _li8()
    xq, sx, q, s = _datos(T, 4096, 100 + T)
    y = li8.sk56b(xq, sx, q, s)
    torch.cuda.synchronize()
    assert torch.equal(y, li8.sk56(xq, sx, q, s))
    assert torch.equal(y, li8.emular(xq, sx, q, s))


@gpu
@pytest.mark.parametrize("T", [1, 8, 16])
def test_bit_a_bit_forma_real(T):
    li8 = _li8()
    xq, sx, q, s = _datos(T, N_PLACA, 7 + T)
    assert torch.equal(li8.sk56b(xq, sx, q, s), li8.sk56(xq, sx, q, s))


def _medir(fn, veces=50):
    for _ in range(3):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(veces):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / veces


@gpu
def test_tiempos():
    li8 = _li8()
    _, _, q, s = _datos(1, N_PLACA, 11)
    for T in (1, 2, 4, 8, 16):
        xq, sx, _, _ = _datos(T, 32, 20 + T)
        t56 = _medir(lambda xq=xq, sx=sx: li8.sk56(xq, sx, q, s))
        t56b = _medir(lambda xq=xq, sx=sx: li8.sk56b(xq, sx, q, s))
        gbs = q.numel() / 1e9
        print(f"\nsk56b filas {T}: SK-56 {t56:.1f} us ({gbs / (t56 * 1e-6):.0f} GB/s) "
              f"| "
              f"SK-56b {t56b:.1f} us ({gbs / (t56b * 1e-6):.0f} GB/s)")
