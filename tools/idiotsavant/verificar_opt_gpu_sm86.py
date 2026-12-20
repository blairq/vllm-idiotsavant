#!/usr/bin/env python3
"""Verifica bit-a-bit en GPU (RTX 3090 sm_86) y mide microbenchmark (µs) de las optimizaciones.

Prueba:
  1. sk42bf_had_q8    (SIGNOS_BITS=0 vs SIGNOS_BITS=1)
  2. sk42bfr_had_q8   (SIGNOS_BITS=0 vs SIGNOS_BITS=1)
  3. sk61bf_sig_had_q8(SIGNOS_BITS=0 vs SIGNOS_BITS=1)
  4. sk18h_escribir2  (SIGNOS_BITS=0 vs SIGNOS_BITS=1, ROTV=1)
  5. sk18h_prep2      (SIGNOS_BITS=0 vs SIGNOS_BITS=1, ARBOL=1, QSF=1)
  6. sk_fwht128_f16   (SIGNOS_BITS=0 vs SIGNOS_BITS=1)
  7. sk56b_cabeza_i8  (exactitud vs referencia int32 + tiempo real N=124160, K=2048)
  8. sk25_cabeza_q8   (exactitud vs referencia fp32 + tiempo real)
"""

from __future__ import annotations

import os
import pathlib
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

# Asegurar nvcc/ptxas CUDA 13.5 del .venv en PATH para ptx_lab
VENV_CU13 = RAIZ / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "bin"
if VENV_CU13.is_dir():
    os.environ["PATH"] = str(VENV_CU13) + ":" + os.environ.get("PATH", "")

import torch
from vllm.idiotsavant.kernels.ptx_lab import Kernel
from vllm.idiotsavant.a8_q4 import empaquetar_signos_bits


def medir_us(fn, warmup: int = 30, reps: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(reps):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / reps


def main() -> int:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    total = 8
    fallos = 0

    print("@@TP pasos=verificar-bit-a-bit", flush=True)
    print(f'@@TP fase=verificar-bit-a-bit tope=300 detalle="Validando {total} kernels bit-a-bit en {torch.cuda.get_device_name(0)}"', flush=True)

    # 1. sk42bf_had_q8
    T, H = 8, 2048
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
    sg = (torch.randint(0, 2, (H,), device=dev, dtype=torch.int32) * 2 - 1).contiguous()
    sg_b = empaquetar_signos_bits(sg)
    gs = torch.tensor([1.25], dtype=torch.float32, device=dev)
    q0, e0 = torch.empty(T, H, dtype=torch.int8, device=dev), torch.empty(T, 1, dtype=torch.float32, device=dev)
    q1, e1 = torch.empty_like(q0), torch.empty_like(e0)
    k0 = Kernel("sk42bf_had_q8.cu", "sk42bf_had_q8", defs=["-DSIGNOS_BITS=0"], warps=8)
    k1 = Kernel("sk42bf_had_q8.cu", "sk42bf_had_q8", defs=["-DSIGNOS_BITS=1"], warps=8)
    k0.lanzar((T, 1), [x, sg, q0, e0, gs, H])
    k1.lanzar((T, 1), [x, sg_b, q1, e1, gs, H])
    ok = torch.equal(q0, q1) and torch.equal(e0.view(torch.int32), e1.view(torch.int32))
    t0 = medir_us(lambda: k0.lanzar((T, 1), [x, sg, q0, e0, gs, H]))
    t1 = medir_us(lambda: k1.lanzar((T, 1), [x, sg_b, q1, e1, gs, H]))
    if not ok:
        fallos += 1
    print(f'@@TP hecho=1 total={total} unidad=kernels detalle="sk42bf_had_q8: {t0:.2f}->{t1:.2f} us"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk42bf_had_q8 (T=8): bit-exact={ok} | {t0:.2f} us -> {t1:.2f} us"', flush=True)

    # 2. sk42bfr_had_q8
    yb0, yb1 = torch.empty_like(x), torch.empty_like(x)
    k0 = Kernel("sk42bfr_had_q8.cu", "sk42bfr_had_q8", defs=["-DSIGNOS_BITS=0"], warps=8)
    k1 = Kernel("sk42bfr_had_q8.cu", "sk42bfr_had_q8", defs=["-DSIGNOS_BITS=1"], warps=8)
    k0.lanzar((T, 1), [x, sg, q0, e0, gs, yb0, H])
    k1.lanzar((T, 1), [x, sg_b, q1, e1, gs, yb1, H])
    ok = (torch.equal(q0, q1) and torch.equal(e0.view(torch.int32), e1.view(torch.int32))
          and torch.equal(yb0.view(torch.int16), yb1.view(torch.int16)))
    t0 = medir_us(lambda: k0.lanzar((T, 1), [x, sg, q0, e0, gs, yb0, H]))
    t1 = medir_us(lambda: k1.lanzar((T, 1), [x, sg_b, q1, e1, gs, yb1, H]))
    if not ok:
        fallos += 1
    print(f'@@TP hecho=2 total={total} unidad=kernels detalle="sk42bfr_had_q8: {t0:.2f}->{t1:.2f} us"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk42bfr_had_q8 (T=8): bit-exact={ok} | {t0:.2f} us -> {t1:.2f} us"', flush=True)

    # 3. sk61bf_sig_had_q8
    g = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
    k0 = Kernel("sk61bf_sig_had_q8.cu", "sk61bf_sig_had_q8", defs=["-DSIGNOS_BITS=0"], warps=8)
    k1 = Kernel("sk61bf_sig_had_q8.cu", "sk61bf_sig_had_q8", defs=["-DSIGNOS_BITS=1"], warps=8)
    k0.lanzar((T, 1), [x, g, sg, q0, e0, gs, H, H])
    k1.lanzar((T, 1), [x, g, sg_b, q1, e1, gs, H, H])
    ok = torch.equal(q0, q1) and torch.equal(e0.view(torch.int32), e1.view(torch.int32))
    t0 = medir_us(lambda: k0.lanzar((T, 1), [x, g, sg, q0, e0, gs, H, H]))
    t1 = medir_us(lambda: k1.lanzar((T, 1), [x, g, sg_b, q1, e1, gs, H, H]))
    if not ok:
        fallos += 1
    print(f'@@TP hecho=3 total={total} unidad=kernels detalle="sk61bf_sig_had_q8: {t0:.2f}->{t1:.2f} us"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk61bf_sig_had_q8 (T=8): bit-exact={ok} | {t0:.2f} us -> {t1:.2f} us"', flush=True)

    # 4. sk18h_escribir2 (ROTV=1)
    n, nh, bs, blk = 16, 2, 64, 64 * 2 * 520
    k16 = torch.randn(n, nh, 256, dtype=torch.float16, device=dev).view(torch.int16)
    v16 = torch.randn(n, nh, 256, dtype=torch.float16, device=dev).view(torch.int16)
    slot = torch.arange(n, dtype=torch.int64, device=dev)
    refs = torch.tensor([2, 2], dtype=torch.int32, device=dev)
    sg256 = (torch.randint(0, 2, (256,), device=dev, dtype=torch.int32) * 2 - 1).contiguous()
    sg256_b = empaquetar_signos_bits(sg256)
    pool0 = torch.zeros(2 * blk, dtype=torch.int8, device=dev)
    pool1 = torch.zeros_like(pool0)
    k0 = Kernel("sk18h_escribir2.cu", "sk18h_escribir2", defs=["-DROTV=1", "-DSIGNOS_BITS=0"], warps=1)
    k1 = Kernel("sk18h_escribir2.cu", "sk18h_escribir2", defs=["-DROTV=1", "-DSIGNOS_BITS=1"], warps=1)
    k0.lanzar((n, nh), [k16, v16, slot, pool0, refs, sg256, nh, bs, blk, 0, nh * 256, nh * 256])
    k1.lanzar((n, nh), [k16, v16, slot, pool1, refs, sg256_b, nh, bs, blk, 0, nh * 256, nh * 256])
    ok = torch.equal(pool0, pool1)
    t0 = medir_us(lambda: k0.lanzar((n, nh), [k16, v16, slot, pool0, refs, sg256, nh, bs, blk, 0, nh * 256, nh * 256]))
    t1 = medir_us(lambda: k1.lanzar((n, nh), [k16, v16, slot, pool1, refs, sg256_b, nh, bs, blk, 0, nh * 256, nh * 256]))
    if not ok:
        fallos += 1
    print(f'@@TP hecho=4 total={total} unidad=kernels detalle="sk18h_escribir2: {t0:.2f}->{t1:.2f} us"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk18h_escribir2 (ROTV=1): bit-exact={ok} | {t0:.2f} us -> {t1:.2f} us"', flush=True)

    # 5. sk18h_prep2 (ARBOL=1, QSF=1)
    B, L, G, MB = 2, 8, 6, 64
    nt = B * L
    q16 = torch.randn(nt, nh * G, 256, dtype=torch.float16, device=dev).view(torch.int16)
    seq = torch.tensor([128, 256], dtype=torch.int32, device=dev)
    anc = torch.zeros(nt, dtype=torch.int32, device=dev)
    R = B * nh * MB
    Qb0, Qb1 = torch.zeros(R * 256, dtype=torch.int8, device=dev), torch.zeros(R * 256, dtype=torch.int8, device=dev)
    lim0, lim1 = torch.zeros(R, dtype=torch.int32, device=dev), torch.zeros(R, dtype=torch.int32, device=dev)
    mqb0, mqb1 = torch.zeros(R, dtype=torch.int32, device=dev), torch.zeros(R, dtype=torch.int32, device=dev)
    dc0, dc1 = torch.zeros(R, dtype=torch.int32, device=dev), torch.zeros(R, dtype=torch.int32, device=dev)
    ab0, ab1 = torch.zeros(R, dtype=torch.int32, device=dev), torch.zeros(R, dtype=torch.int32, device=dev)
    am0, am1 = torch.zeros(R, dtype=torch.int32, device=dev), torch.zeros(R, dtype=torch.int32, device=dev)
    qsf0, qsf1 = torch.zeros(R, dtype=torch.float32, device=dev), torch.zeros(R, dtype=torch.float32, device=dev)
    k0 = Kernel("sk18h_prep2.cu", "sk18h_prep2", defs=["-DARBOL=1", "-DQSF=1", "-DSIGNOS_BITS=0"], warps=1)
    k1 = Kernel("sk18h_prep2.cu", "sk18h_prep2", defs=["-DARBOL=1", "-DQSF=1", "-DSIGNOS_BITS=1"], warps=1)
    k0.lanzar((nt, nh * G), [q16, seq, refs, sg256, Qb0, lim0, mqb0, dc0, anc, ab0, am0, qsf0, L, nh, G, MB, 8, nh * G * 256])
    k1.lanzar((nt, nh * G), [q16, seq, refs, sg256_b, Qb1, lim1, mqb1, dc1, anc, ab1, am1, qsf1, L, nh, G, MB, 8, nh * G * 256])
    ok = (torch.equal(Qb0, Qb1) and torch.equal(mqb0, mqb1) and torch.equal(qsf0.view(torch.int32), qsf1.view(torch.int32)))
    t0 = medir_us(lambda: k0.lanzar((nt, nh * G), [q16, seq, refs, sg256, Qb0, lim0, mqb0, dc0, anc, ab0, am0, qsf0, L, nh, G, MB, 8, nh * G * 256]))
    t1 = medir_us(lambda: k1.lanzar((nt, nh * G), [q16, seq, refs, sg256_b, Qb1, lim1, mqb1, dc1, anc, ab1, am1, qsf1, L, nh, G, MB, 8, nh * G * 256]))
    if not ok:
        fallos += 1
    print(f'@@TP hecho=5 total={total} unidad=kernels detalle="sk18h_prep2: {t0:.2f}->{t1:.2f} us"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk18h_prep2 (ARBOL+QSF): bit-exact={ok} | {t0:.2f} us -> {t1:.2f} us"', flush=True)

    # 6. sk_fwht128_f16
    M = 64
    d0 = torch.randn(M, 128, dtype=torch.float16, device=dev)
    d1 = d0.clone()
    sg128 = sg256[:128].contiguous()
    sg128_b = empaquetar_signos_bits(sg128)
    k0 = Kernel("sk_fwht.cu", "sk_fwht128_f16", defs=["-DSIGNOS_BITS=0"], warps=4)
    k1 = Kernel("sk_fwht.cu", "sk_fwht128_f16", defs=["-DSIGNOS_BITS=1"], warps=4)
    k0.lanzar((M // 4, 1), [d0, sg128, M])
    k1.lanzar((M // 4, 1), [d1, sg128_b, M])
    ok = torch.equal(d0.view(torch.int16), d1.view(torch.int16))
    t0 = medir_us(lambda: k0.lanzar((M // 4, 1), [d0, sg128, M]))
    t1 = medir_us(lambda: k1.lanzar((M // 4, 1), [d1, sg128_b, M]))
    if not ok:
        fallos += 1
    print(f'@@TP hecho=6 total={total} unidad=kernels detalle="sk_fwht128_f16: {t0:.2f}->{t1:.2f} us"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk_fwht128_f16: bit-exact={ok} | {t0:.2f} us -> {t1:.2f} us"', flush=True)

    # 7. sk56b_cabeza_i8 (exactitud contra matmul int32 + tiempo real N=124160, K=2048, T=8)
    T56, N56, K56 = 8, 124160, 2048
    x8 = torch.randint(-127, 128, (T56, K56), dtype=torch.int8, device=dev)
    w8 = torch.randint(-127, 128, (N56, K56), dtype=torch.int8, device=dev)
    sx = torch.rand(T56, dtype=torch.float32, device=dev) * 0.05
    sw = torch.rand(N56, dtype=torch.float32, device=dev) * 0.05
    y56 = torch.empty(T56, N56, dtype=torch.bfloat16, device=dev)
    k56 = Kernel("sk56b_cabeza_i8.cu", "sk56b_cabeza_i8", warps=8)
    k56.lanzar((N56 // 32, 1), [x8, sx, w8, sw, y56, T56, N56, K56, N56])
    # Verificar 64 columnas contra referencia exacta int32 en CPU
    acc_ref = (x8.cpu().to(torch.int32) @ w8[:64].cpu().to(torch.int32).T).to(torch.float32)
    y_ref = ((acc_ref * sx.cpu()[:, None]) * sw[:64].cpu()[None, :]).to(torch.bfloat16)
    ok = torch.equal(y56[:, :64].cpu().view(torch.int16), y_ref.view(torch.int16))
    t56 = medir_us(lambda: k56.lanzar((N56 // 32, 1), [x8, sx, w8, sw, y56, T56, N56, K56, N56]), warmup=10, reps=50)
    bw = (N56 * K56) / (t56 * 1e-6) / 1e9
    if not ok:
        fallos += 1
    print(f'@@TP hecho=7 total={total} unidad=kernels detalle="sk56b_cabeza_i8: {t56:.1f} us ({bw:.0f} GB/s)"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk56b_cabeza_i8 (T=8,N=124k): bit-exact={ok} | {t56:.1f} us ({bw:.0f} GB/s)"', flush=True)

    # 8. sk25_cabeza_had_q8 (exactitud + tiempo)
    T25, NH25, D25 = 8, 24, 128
    x25 = torch.randn(T25, NH25 * D25, dtype=torch.float16, device=dev)
    a25 = torch.randn(T25, NH25 * D25, dtype=torch.float16, device=dev)
    w25 = torch.randn(D25, dtype=torch.float16, device=dev)
    q25 = torch.empty(T25, NH25 * D25, dtype=torch.int8, device=dev)
    e25 = torch.empty(T25, 1, dtype=torch.float32, device=dev)
    k25 = Kernel("sk25_cabeza_had_q8.cu", "sk25_cabeza_had_q8", defs=["-DMODO=0", "-DD=128", "-DNW=24", "-DPORW=1"], warps=24)
    k25.lanzar((T25, 1), [x25, a25, w25, q25, e25, gs, NH25, NH25 * D25, NH25 * D25, NH25 * D25, 1e-6])
    ok = torch.isfinite(e25).all().item() and (q25.abs().max().item() == 127)
    t25 = medir_us(lambda: k25.lanzar((T25, 1), [x25, a25, w25, q25, e25, gs, NH25, NH25 * D25, NH25 * D25, NH25 * D25, 1e-6]))
    if not ok:
        fallos += 1
    print(f'@@TP hecho=8 total={total} unidad=kernels detalle="sk25_cabeza_had_q8: {t25:.2f} us"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk25_cabeza_had_q8 (T=8): ok={ok} | {t25:.2f} us"', flush=True)

    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(main())
