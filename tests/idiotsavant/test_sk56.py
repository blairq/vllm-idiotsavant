# SPDX-License-Identifier: Apache-2.0
"""SK-56 (el lm_head int8 x int8 del Qwen4, ``VLLM_Q4_LM_HEAD_INT8``) en la placa.

Que garantiza
-------------
* La salida es bit a bit la de ``lm_head_int8_q4.emular`` (producto entero exacto,
  fp32 al par, dos productos, bf16 al par) con 1 a 100 filas y con la forma real (N =
  124.160 filas de vocabulario por placa, K = 2048) con 1 y 2048 filas.
* La ruta entera (SK-42bf + SK-56) con las filas de la placa 0 de
  ``datos/q4-w4r368-cabeza/lm_head_int8rg`` contra la cuenta del simulador
  (``simular_w4a8 --lm-head int8rg``, evaluada exacta en fp64): cuantos int8 de la
  entrada cambian, que parte de los logits sale igual en bf16 y el top-1.
* El contrato de punto flotante (``PTX-FP``/``SASS-FP`` del .cu, sin GPU) y que ptxas
  no derrama registros.
* ``test_tiempos``: us por llamada con 1, 4, 16, 17, 64 y 2048 filas, SK-42bf aparte,
  contra cuBLAS bf16 (el lm_head de ``--lm-head-bf16``). Imprime filas ``lm_head_i8``.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider tests/idiotsavant/test_sk56.py
"""

import pathlib
import shutil
import subprocess
import sys

import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
FUENTE = RAIZ / "vllm/idiotsavant/kernels/cuda/sk56_cabeza_i8.cu"
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
import candado_gpu  # noqa: E402

# Antes RAIZ.parents[1] / "datos" (no existe): la ruta entera se salteaba sin aviso.
CABEZA = candado_gpu.datos() / "q4-w4r368-cabeza"
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
# Como test_sk90: el contrato y los derrames compilan con el toolkit.
toolkit = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")),
    reason="necesita nvcc, ptxas y cuobjdump")
DEV = "cuda"
K, N_PLACA = 2048, 124160


def _li8():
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
    assert sum("ptx ok, sass ok" in x for x in r.stdout.splitlines()) == 2, r.stdout


@toolkit
@pytest.mark.parametrize("entrada", ["sk56_cabeza_i8_m1", "sk56_cabeza_i8_m2"])
def test_sin_derrame(entrada):
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    r = Kernel("sk56_cabeza_i8.cu", entrada, warps=4).recursos()
    print(f"\n{entrada}: {r}")
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r


@gpu
@pytest.mark.parametrize("T", [1, 3, 16, 17, 33, 100])
def test_bit_a_bit(T):
    li8 = _li8()
    xq, sx, q, s = _datos(T, 4096, T)
    y = li8.sk56(xq, sx, q, s)
    torch.cuda.synchronize()
    assert torch.equal(y, li8.emular(xq, sx, q, s))


@gpu
@pytest.mark.parametrize("T", [1, 2048])
def test_bit_a_bit_forma_real(T):
    li8 = _li8()
    xq, sx, q, s = _datos(T, N_PLACA, 7)
    y = li8.sk56(xq, sx, q, s)
    for v0 in range(0, N_PLACA, 31040):
        e = li8.emular(xq, sx, q[v0:v0 + 31040], s[v0:v0 + 31040])
        assert torch.equal(y[:, v0:v0 + 31040], e), v0


def _cabeza_placa0():
    from safetensors import safe_open

    st = CABEZA / "lm_head_int8rg.safetensors"
    if not st.is_file():
        pytest.skip(f"falta {st}")
    with safe_open(str(st), "pt") as f:
        return f.get_slice("q")[:N_PLACA].to(DEV), f.get_slice("s")[:N_PLACA].to(DEV)


@gpu
def test_ruta_entera_contra_el_simulador():
    """SK-42bf + SK-56 con los pesos reales de la placa 0 contra la cuenta int8rg del
    simulador (rotacion fp32, int8 por token del nucleo, producto exacto en fp64)."""
    import cuant

    li8 = _li8()
    q, s = _cabeza_placa0()
    g = torch.Generator(device=DEV).manual_seed(5)
    T = 64
    x = torch.randn(T, K, generator=g, device=DEV)
    x[:, torch.randperm(K, generator=g, device=DEV)[:6]] *= 25
    x = x.to(torch.bfloat16)
    sg = li8.signos().to(DEV)
    y = li8.adelante_cuda(x, q, s, sg, torch.ones(1, device=DEV))

    from vllm.idiotsavant import a8_q4

    xq, sx = a8_q4.q8_cuda(x, sg, torch.ones(1, device=DEV))
    xr = cuant.rotar(x.float(), K, cuant.signos(K).to(DEV))
    rq, re_ = cuant.int8_por_token(xr, 1, nucleo=True)
    dq = (xq.int() - rq.int()).abs()
    sim = ((rq.double() @ q.double().T) * re_.double() * s.double()[None]).to(
        torch.bfloat16)
    iguales = dq.amax(1) == 0
    pasos = ((y.float() - sim.float()).abs()
             / (sim.float().abs() * 2**-7).clamp_min(1e-30))
    top1 = (y.float().argmax(1) == sim.float().argmax(1)).float().mean()
    print(f"\nruta entera, {T} filas: int8 distintos {int((dq > 0).sum())} de "
          f"{dq.numel()} (max {int(dq.max())}); filas con el mismo int8 "
          f"{int(iguales.sum())}: logits iguales en bf16 "
          f"{float((pasos[iguales] == 0).float().mean()):.5f}, max "
          f"{float(pasos[iguales].max()):.2f} paso; todas: iguales "
          f"{float((pasos == 0).float().mean()):.5f}; top-1 igual {float(top1):.4f}")
    assert dq.max() <= 1
    assert float(pasos[iguales].max()) <= 1.0
    assert float((pasos[iguales] == 0).float().mean()) > 0.999


def _medir(fn, veces):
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
    from vllm.idiotsavant import a8_q4

    torch.backends.cuda.matmul.allow_tf32 = False
    _, _, q, s = _datos(1, N_PLACA, 11)
    w = (q.float() * 1e-3).to(torch.bfloat16)
    sg = li8.signos().to(DEV)
    uno = torch.ones(1, device=DEV)
    for T in (1, 4, 16, 17, 64, 2048):
        x = torch.randn(T, K, device=DEV).to(torch.bfloat16)
        xq, sx = a8_q4.q8_cuda(x, sg, uno)
        veces = 50 if T <= 64 else 10
        t56 = _medir(lambda: li8.sk56(xq, sx, q, s), veces)
        t42 = _medir(lambda: a8_q4.q8_cuda(x, sg, uno), veces)
        tbf = _medir(lambda: torch.nn.functional.linear(x, w), veces)
        gbs = (q.numel() + T * K) / (t56 * 1e-6) / 1e9
        tops = 2 * T * K * N_PLACA / (t56 * 1e-6) / 1e12
        print(f"\nlm_head_i8 filas {T} SK-56 {t56:.1f} us ({gbs:.0f} GB/s, {tops:.1f} "
              f"TOPS) SK-42bf {t42:.1f} us; cublas bf16 {tbf:.1f} us")
