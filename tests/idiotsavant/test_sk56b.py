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


# --- Dentro del modelo (08-12): mismo hash, otra aceptacion del borrador con cada
# binario de SK-56b. Hipotesis a refutar: el resultado depende de memoria fuera de las
# T filas reales. Estas pruebas tienen que poder fallar: entradas y salida como vistas
# con basura alrededor, escalas no finitas fuera de las filas, pesos reales de las dos
# placas, todos los logits bit a bit y la basura de la salida intacta.

sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
import candado_gpu  # noqa: E402

# La primera version usaba RAIZ.parents[1] / "datos" (no existe) y caia en pesos
# sinteticos sin fallar: la corrida del 08-12 11:42 no probo los pesos reales.
CABEZA = candado_gpu.datos() / "q4-w4r368-cabeza/lm_head_int8rg.safetensors"
FILAS_MODELO = [1, 2, 7, 8, 9, 15, 16]
ANTES, DESPUES = 5, 7


def _pesos_placa(rango):
    """Las filas de vocabulario de la placa ``rango`` (TP=2) del lm_head int8rg real.
    Sin el archivo la prueba FALLA (no se reemplaza por pesos sinteticos)."""
    assert CABEZA.is_file(), f"falta {CABEZA}"
    from safetensors import safe_open

    with safe_open(str(CABEZA), "pt") as f:
        sl = slice(rango * N_PLACA, (rango + 1) * N_PLACA)
        q, s = f.get_slice("q")[sl].to(DEV), f.get_slice("s")[sl].to(DEV)
    assert q.shape == (N_PLACA, K) and s.shape[0] == N_PLACA, (q.shape, s.shape)
    return q, s, "reales"


def _basura_i8(filas, semilla):
    t = torch.full((filas, K), 127, dtype=torch.int8, device=DEV)
    t[:, 1::2] = -128
    t[(torch.arange(filas, device=DEV) + semilla) % 2 == 1] *= -1
    return t


def _entrada_con_basura(T, semilla):
    """xq [T, K] y sx [T, 1] como vistas en el medio de buferes con basura."""
    g = torch.Generator(device=DEV).manual_seed(semilla)
    xb = _basura_i8(ANTES + T + DESPUES, semilla)
    xb[ANTES:ANTES + T] = torch.randint(-127, 128, (T, K), generator=g, device=DEV,
                                        dtype=torch.int8)
    sb = torch.tensor([float("nan"), float("inf"), -float("inf"), 3e38, -3e38],
                      device=DEV).repeat((ANTES + T + DESPUES) // 5 + 1)[
        :ANTES + T + DESPUES].reshape(-1, 1).contiguous()
    sb[ANTES:ANTES + T, 0] = torch.rand(T, generator=g, device=DEV) * 0.1 + 1e-3
    xq, sx = xb[ANTES:ANTES + T], sb[ANTES:ANTES + T]
    assert xq.is_contiguous() and sx.is_contiguous()
    assert xq.data_ptr() != xb.data_ptr() and sx.data_ptr() != sb.data_ptr()
    return xq, sx


def _bits16(t):
    return t.contiguous().view(torch.int16)


@gpu
@pytest.mark.parametrize("rango", [0, 1])
@pytest.mark.parametrize("T", FILAS_MODELO)
def test_bit_a_bit_con_basura_alrededor(T, rango):
    li8 = _li8()
    q, s, origen = _pesos_placa(rango)
    xq, sx = _entrada_con_basura(T, 31 * T + rango)
    ref = li8.sk56(xq, sx, q, s)
    patron = torch.tensor([0x7FC1, -1, 0x7F80, 0x1234], dtype=torch.int16, device=DEV)
    yb = patron.repeat((ANTES + T + DESPUES) * N_PLACA // 4 + 1)[
        :(ANTES + T + DESPUES) * N_PLACA].view(torch.bfloat16).reshape(-1, N_PLACA)
    antes = _bits16(yb).clone()
    y = yb[ANTES:ANTES + T]
    li8.sk56b(xq, sx, q, s, y)
    torch.cuda.synchronize()
    distintos = int((_bits16(y) != _bits16(ref)).sum())
    fuera = torch.cat([_bits16(yb[:ANTES]), _bits16(yb[ANTES + T:])])
    tocados = int((fuera != torch.cat([antes[:ANTES], antes[ANTES + T:]])).sum())
    print(f"\nsk56b con basura T={T} placa {rango} (pesos {origen}): {distintos} "
          f"logits distintos de SK-56, {tocados} valores escritos fuera de la salida")
    assert distintos == 0
    assert tocados == 0
    assert torch.equal(ref, li8.emular(xq, sx, q, s))


@gpu
@pytest.mark.parametrize("T", [1, 8, 16])
def test_repetido_da_lo_mismo(T):
    """20 lanzamientos con la misma entrada, en dos streams del mismo proceso: todos los
    logits iguales (una carrera en la compartida o en la suma por warps daria
    resultados distintos entre lanzamientos)."""
    li8 = _li8()
    q, s, _ = _pesos_placa(0)
    xq, sx = _entrada_con_basura(T, 500 + T)
    primero = li8.sk56b(xq, sx, q, s)
    otro = torch.cuda.Stream()
    distintos = 0
    for i in range(20):
        with torch.cuda.stream(otro if i % 2 else torch.cuda.current_stream()):
            y = li8.sk56b(xq, sx, q, s)
        torch.cuda.synchronize()
        distintos += int((_bits16(y) != _bits16(primero)).sum())
    print(f"\nsk56b repetido T={T}: {distintos} logits distintos en 20 lanzamientos")
    assert distintos == 0
