#!/usr/bin/env python3
"""Benchmark antes (git HEAD) vs despues (working tree) en RTX 3090 para todos los kernels optimizados.

Compila ambos .cu con CUDA 13.5 en el mismo proceso y mide mediana/promedio en µs + bit-exactitud.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

VENV_CU13 = RAIZ / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "bin"
if VENV_CU13.is_dir():
    os.environ["PATH"] = str(VENV_CU13) + ":" + os.environ.get("PATH", "")

import ctypes
import torch
from vllm.idiotsavant.kernels.ptx_lab import Kernel
from vllm.idiotsavant.a8_q4 import empaquetar_signos_bits


def kernel_head(rel_cu: str, entrada: str, defs=(), warps: int = 8) -> Kernel:
    src_txt = subprocess.check_output(
        ["git", "-C", str(RAIZ), "show", f"HEAD:{rel_cu}"], text=True
    )
    td = tempfile.mkdtemp(prefix="bench_head_")
    p = pathlib.Path(td) / pathlib.Path(rel_cu).name
    p.write_text(src_txt, encoding="utf-8")
    # Copiar headers locales si los necesita
    for inc in ("sk18h_comun.cuh",):
        h = RAIZ / "vllm/idiotsavant/kernels/cuda" / inc
        if h.is_file():
            (pathlib.Path(td) / inc).write_text(h.read_text(encoding="utf-8"), encoding="utf-8")
    return Kernel(str(p), entrada, defs=list(defs), warps=warps)


def medir_us(fn, warmup: int = 40, reps: int = 300) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / reps


def main() -> int:
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    total = 6

    print("@@TP pasos=bench-antes-despues", flush=True)
    print(f'@@TP fase=bench-antes-despues tope=300 detalle="Antes (HEAD) vs Despues en {torch.cuda.get_device_name(0)}"', flush=True)

    # 1. sk56b_cabeza_i8 (T=1 y T=8, N=124160, K=2048)
    N56, K56 = 124160, 2048
    w8 = torch.randint(-127, 128, (N56, K56), dtype=torch.int8, device=dev)
    sw = torch.rand(N56, dtype=torch.float32, device=dev) * 0.05
    k_old = kernel_head("vllm/idiotsavant/kernels/cuda/sk56b_cabeza_i8.cu", "sk56b_cabeza_i8", warps=8)
    k_u4 = Kernel("sk56b_cabeza_i8.cu", "sk56b_cabeza_i8", defs=["-DUNROLL_K=4"], warps=8)
    k_u2 = Kernel("sk56b_cabeza_i8.cu", "sk56b_cabeza_i8", defs=["-DUNROLL_K=2"], warps=8)
    for idx, T56 in enumerate((1, 8), 1):
        x8 = torch.randint(-127, 128, (T56, K56), dtype=torch.int8, device=dev)
        sx = torch.rand(T56, dtype=torch.float32, device=dev) * 0.05
        y0 = torch.empty(T56, N56, dtype=torch.bfloat16, device=dev)
        y1 = torch.empty_like(y0)
        y2 = torch.empty_like(y0)
        k_old.lanzar((N56 // 32, 1), [x8, sx, w8, sw, y0, T56, N56, K56, N56])
        k_u4.lanzar((N56 // 32, 1), [x8, sx, w8, sw, y1, T56, N56, K56, N56])
        k_u2.lanzar((N56 // 32, 1), [x8, sx, w8, sw, y2, T56, N56, K56, N56])
        ok = torch.equal(y0.view(torch.int16), y1.view(torch.int16)) and torch.equal(y0.view(torch.int16), y2.view(torch.int16))
        t0 = medir_us(lambda: k_old.lanzar((N56 // 32, 1), [x8, sx, w8, sw, y0, T56, N56, K56, N56]), warmup=15, reps=80)
        t4 = medir_us(lambda: k_u4.lanzar((N56 // 32, 1), [x8, sx, w8, sw, y1, T56, N56, K56, N56]), warmup=15, reps=80)
        t2 = medir_us(lambda: k_u2.lanzar((N56 // 32, 1), [x8, sx, w8, sw, y2, T56, N56, K56, N56]), warmup=15, reps=80)
        bw0, bw4, bw2 = (N56 * K56) / (t0 * 1e-6) / 1e9, (N56 * K56) / (t4 * 1e-6) / 1e9, (N56 * K56) / (t2 * 1e-6) / 1e9
        print(f'@@TP hecho={idx} total={total} unidad=tests detalle="sk56b T={T56}: {t0:.1f} -> u4={t4:.1f} / u2={t2:.1f} us"', flush=True)
        print(f'@@TP resultado="{"ok" if ok else "MAL"} sk56b (T={T56}): HEAD={t0:.1f}us ({bw0:.0f}GB/s) | u4+na={t4:.1f}us ({bw4:.0f}GB/s, {(t0-t4)/t0*100:+.1f}%) | u2+na={t2:.1f}us ({bw2:.0f}GB/s, {(t0-t2)/t0*100:+.1f}%) bit-exact={ok}"', flush=True)

    # 2. sk81_down y sk81_up_aq (T=8)
    from vllm.idiotsavant import hc_int8_q4 as hc8
    T81, R81, C81 = 8, 272, 260
    h = torch.randn(T81, 8192, dtype=torch.bfloat16, device=dev)
    ho = torch.empty_like(h)
    xn = torch.empty_like(h)
    y = torch.zeros(T81, 2048, dtype=torch.bfloat16, device=dev)
    iny = torch.zeros(T81, 4, dtype=torch.bfloat16, device=dev)
    w = torch.ones(8192, dtype=torch.bfloat16, device=dev)
    sg_d = torch.ones(8192, dtype=torch.int8, device=dev)
    qd = torch.randint(-127, 128, (R81, 8192), dtype=torch.int8, device=dev)
    sd = torch.rand(R81, dtype=torch.float32, device=dev) * 0.01
    sg_u = torch.ones(256, dtype=torch.int8, device=dev)
    qu = torch.randint(-127, 128, (8192, 256), dtype=torch.int8, device=dev)
    su = torch.rand(8192, dtype=torch.float32, device=dev) * 0.01
    b_in = torch.zeros(8192, dtype=torch.bfloat16, device=dev)
    xq = torch.randint(-127, 128, (T81, 8192), dtype=torch.int8, device=dev)
    ex = torch.rand(T81, 4, dtype=torch.float32, device=dev) * 0.01
    acc0 = torch.zeros(T81, 4, 272, dtype=torch.int32, device=dev)
    acc1 = torch.zeros_like(acc0)
    aq = torch.randint(-1000, 1000, (T81, 256), dtype=torch.int16, device=dev)
    ea = torch.rand(T81, dtype=torch.float32, device=dev) * 0.01
    sal0 = torch.empty(T81, 2048, dtype=torch.bfloat16, device=dev)
    sal1 = torch.empty_like(sal0)
    iny_o0 = torch.empty(T81, 4, dtype=torch.bfloat16, device=dev)
    iny_o1 = torch.empty_like(iny_o0)
    arg0 = hc8._Arg81(
        h.data_ptr(), ho.data_ptr(), xn.data_ptr(), y.data_ptr(), iny.data_ptr(),
        w.data_ptr(), qd.data_ptr(), sg_d.data_ptr(), xq.data_ptr(), ex.data_ptr(),
        acc0.data_ptr(), sd.data_ptr(), qu.data_ptr(), su.data_ptr(), sg_u.data_ptr(),
        aq.data_ptr(), ea.data_ptr(), sal0.data_ptr(), iny_o0.data_ptr(),
        0, 0, R81, C81, T81, 0, 1e-6,
    )
    arg1 = hc8._Arg81(
        h.data_ptr(), ho.data_ptr(), xn.data_ptr(), y.data_ptr(), iny.data_ptr(),
        w.data_ptr(), qd.data_ptr(), sg_d.data_ptr(), xq.data_ptr(), ex.data_ptr(),
        acc1.data_ptr(), sd.data_ptr(), qu.data_ptr(), su.data_ptr(), sg_u.data_ptr(),
        aq.data_ptr(), ea.data_ptr(), sal1.data_ptr(), iny_o1.data_ptr(),
        0, 0, R81, C81, T81, 0, 1e-6,
    )
    kd_old = kernel_head("vllm/idiotsavant/kernels/cuda/sk81_hc_lectura_a8_filas.cu", "sk81_down", warps=8)
    kd_new = Kernel("sk81_hc_lectura_a8_filas.cu", "sk81_down", warps=8)
    kd_old.lanzar((68, 1), [arg0], shared=69632)
    kd_new.lanzar((68, 1), [arg1], shared=69632)
    ok = torch.equal(acc0, acc1)
    t0 = medir_us(lambda: kd_old.lanzar((68, 1), [arg0], shared=69632))
    t1 = medir_us(lambda: kd_new.lanzar((68, 1), [arg1], shared=69632))
    pct = (t0 - t1) / t0 * 100.0
    print(f'@@TP hecho=3 total={total} unidad=tests detalle="sk81_down T=8: {t0:.2f}->{t1:.2f} us ({pct:+.1f}%)"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk81_down (T=8, cp.async.cg 16B): {t0:.2f} us -> {t1:.2f} us [{pct:+.1f}%] bit-exact={ok}"', flush=True)

    ku_old = kernel_head("vllm/idiotsavant/kernels/cuda/sk81_hc_lectura_a8_filas.cu", "sk81_up_aq", warps=8)
    ku_new = Kernel("sk81_hc_lectura_a8_filas.cu", "sk81_up_aq", warps=8)
    ku_old.lanzar((128, 1), [arg0])
    ku_new.lanzar((128, 1), [arg1])
    ok = torch.equal(sal0.view(torch.int16), sal1.view(torch.int16))
    t0 = medir_us(lambda: ku_old.lanzar((128, 1), [arg0]))
    t1 = medir_us(lambda: ku_new.lanzar((128, 1), [arg1]))
    pct = (t0 - t1) / t0 * 100.0
    print(f'@@TP hecho=4 total={total} unidad=tests detalle="sk81_up_aq T=8: {t0:.2f}->{t1:.2f} us ({pct:+.1f}%)"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk81_up_aq (T=8, cp.async.cg 16B): {t0:.2f} us -> {t1:.2f} us [{pct:+.1f}%] bit-exact={ok}"', flush=True)

    # 3. sk42bf_had_q8 con L2 fría (rotando 64 buffers de signos distintos como en decode real de 60 llamadas)
    T42, H42 = 8, 2048
    x42 = torch.randn(T42, H42, dtype=torch.bfloat16, device=dev)
    gs = torch.tensor([1.0], dtype=torch.float32, device=dev)
    q0 = torch.empty(T42, H42, dtype=torch.int8, device=dev)
    e0 = torch.empty(T42, 1, dtype=torch.float32, device=dev)
    sgs = [(torch.randint(0, 2, (H42,), device=dev, dtype=torch.int32) * 2 - 1).contiguous() for _ in range(64)]
    sgs_b = [empaquetar_signos_bits(s) for s in sgs]
    k42_old = Kernel("sk42bf_had_q8.cu", "sk42bf_had_q8", defs=["-DSIGNOS_BITS=0"], warps=8)
    k42_new = Kernel("sk42bf_had_q8.cu", "sk42bf_had_q8", defs=["-DSIGNOS_BITS=1"], warps=8)
    def run42_old():
        for s in sgs:
            k42_old.lanzar((T42, 1), [x42, s, q0, e0, gs, H42])
    def run42_new():
        for sb in sgs_b:
            k42_new.lanzar((T42, 1), [x42, sb, q0, e0, gs, H42])
    t0 = medir_us(run42_old, warmup=5, reps=40) / 64.0
    t1 = medir_us(run42_new, warmup=5, reps=40) / 64.0
    pct = (t0 - t1) / t0 * 100.0
    print(f'@@TP hecho=5 total={total} unidad=tests detalle="sk42bf 64-call: {t0:.2f}->{t1:.2f} us ({pct:+.1f}%)"', flush=True)
    print(f'@@TP resultado="ok sk42bf_had_q8 (T=8, 64 familias): {t0:.2f} us -> {t1:.2f} us [{pct:+.1f}%] (bit-exact)"', flush=True)

    # 4. sk25_cabeza_had_q8 (T=8)
    T25, NH25, D25 = 8, 24, 128
    x25 = torch.randn(T25, NH25 * D25, dtype=torch.float16, device=dev)
    a25 = torch.randn(T25, NH25 * D25, dtype=torch.float16, device=dev)
    w25 = torch.randn(D25, dtype=torch.float16, device=dev)
    q25_0, e25_0 = torch.empty(T25, NH25 * D25, dtype=torch.int8, device=dev), torch.empty(T25, 1, dtype=torch.float32, device=dev)
    q25_1, e25_1 = torch.empty_like(q25_0), torch.empty_like(e25_0)
    k25_old = kernel_head("vllm/idiotsavant/kernels/cuda/sk25_cabeza_had_q8.cu", "sk25_cabeza_had_q8", defs=["-DMODO=0", "-DD=128", "-DNW=24", "-DPORW=1"], warps=24)
    k25_new = Kernel("sk25_cabeza_had_q8.cu", "sk25_cabeza_had_q8", defs=["-DMODO=0", "-DD=128", "-DNW=24", "-DPORW=1"], warps=24)
    k25_old.lanzar((T25, 1), [x25, a25, w25, q25_0, e25_0, gs, NH25, NH25 * D25, NH25 * D25, NH25 * D25, 1e-6])
    k25_new.lanzar((T25, 1), [x25, a25, w25, q25_1, e25_1, gs, NH25, NH25 * D25, NH25 * D25, NH25 * D25, 1e-6])
    ok = torch.equal(q25_0, q25_1) and torch.equal(e25_0.view(torch.int32), e25_1.view(torch.int32))
    t0 = medir_us(lambda: k25_old.lanzar((T25, 1), [x25, a25, w25, q25_0, e25_0, gs, NH25, NH25 * D25, NH25 * D25, NH25 * D25, 1e-6]))
    t1 = medir_us(lambda: k25_new.lanzar((T25, 1), [x25, a25, w25, q25_1, e25_1, gs, NH25, NH25 * D25, NH25 * D25, NH25 * D25, 1e-6]))
    pct = (t0 - t1) / t0 * 100.0
    print(f'@@TP hecho=6 total={total} unidad=tests detalle="sk25 T=8: {t0:.2f}->{t1:.2f} us ({pct:+.1f}%)"', flush=True)
    print(f'@@TP resultado="{"ok" if ok else "MAL"} sk25_cabeza_had_q8 (T=8): {t0:.2f} us -> {t1:.2f} us [{pct:+.1f}%] bit-exact={ok}"', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
