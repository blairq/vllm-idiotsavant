#!/usr/bin/env python3
"""Benchmark completo de los 38 kernels de decode en RTX 3090 (sm_86, CUDA 13.5).

- Compara Antes (git HEAD) vs Despues (working tree) en todos los kernels modificados,
  verificando bit-exact=True.
- Mide los 38 kernels con formas realistas de decode (Qwen4-35B-A3B / Qwen3.8-27B / DFlash2).
- Emite progreso lineal @@TP hecho=i total=38 unidad=kernels para testspane.
- Guarda bench_38.json e imprime la tabla completa ordenada de mayor a menor por tiempo (us).
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

venv_cu13 = RAIZ / ".venv/lib/python3.12/site-packages/nvidia/cu13/bin"
os.environ["PATH"] = f"{venv_cu13}:{os.environ.get('PATH', '')}"

from vllm.idiotsavant.kernels.ptx_lab import Kernel
from compilar_decode_ptx_sm86 import KERNELS_DECODE, DIR_CUDA, DIR_SALIDA

TMP_DIR = pathlib.Path(tempfile.mkdtemp(prefix="bench38_head_"))
for hdr in DIR_CUDA.glob("*.cuh"):
    (TMP_DIR / hdr.name).write_bytes(hdr.read_bytes())


def p(t: torch.Tensor | int) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if isinstance(t, int) else t.data_ptr())


def i32(v: int) -> ctypes.c_int:
    return ctypes.c_int(v)


def u32(v: int) -> ctypes.c_uint:
    return ctypes.c_uint(v)


def i64(v: int) -> ctypes.c_longlong:
    return ctypes.c_longlong(v)


def u64(v: int) -> ctypes.c_ulonglong:
    return ctypes.c_ulonglong(v)


def f32(v: float) -> ctypes.c_float:
    return ctypes.c_float(v)


BASE_REF = "9a702baafd~1"  # Baseline original antes de Olas 1-4


def archivo_modificado(archivo_cu: str) -> bool:
    rel = f"vllm/idiotsavant/kernels/cuda/{archivo_cu}"
    try:
        head_bytes = subprocess.check_output(["git", "show", f"{BASE_REF}:{rel}"], cwd=str(RAIZ))
        cur_bytes = (DIR_CUDA / archivo_cu).read_bytes()
        return head_bytes != cur_bytes
    except Exception:
        return False


def kernel_head(archivo_cu: str, entrada: str, defs: list[str] | None = None, warps: int = 8):
    rel = f"vllm/idiotsavant/kernels/cuda/{archivo_cu}"
    src = subprocess.check_output(["git", "show", f"{BASE_REF}:{rel}"], cwd=str(RAIZ))
    dst = TMP_DIR / archivo_cu
    dst.write_bytes(src)
    return Kernel(str(dst), entrada, defs=defs or [], warps=warps)


def kernel_new(archivo_cu: str, entrada: str, defs: list[str] | None = None, warps: int = 8):
    return Kernel(archivo_cu, entrada, defs=defs or [], warps=warps)


def medir_us(fn, warmup=15, batch=80, reps=11) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    # Auto-ajustar batch si el kernel es lento (>150 us)
    ev0.record()
    fn()
    ev1.record()
    ev1.synchronize()
    t1 = ev0.elapsed_time(ev1) * 1000.0
    if t1 > 200.0:
        batch = 10
    elif t1 > 60.0:
        batch = 30
    tiempos = []
    for _ in range(reps):
        ev0.record()
        for _ in range(batch):
            fn()
        ev1.record()
        ev1.synchronize()
        tiempos.append(ev0.elapsed_time(ev1) * 1000.0 / batch)
    tiempos.sort()
    return tiempos[len(tiempos) // 2]


def empaquetar_signos_bits(signos_i32: torch.Tensor) -> torch.Tensor:
    neg = (signos_i32.to(torch.int32) < 0).view(-1, 8).to(torch.uint8)
    pesos = (1 << torch.arange(8, device=signos_i32.device, dtype=torch.uint8))
    return (neg * pesos).sum(dim=-1).to(torch.uint8).contiguous()


# ---------- Benchmarks individuales (38 kernels) ----------

def b_sk90_ple_i4(cu="sk90_ple_i4.cu", ent="sk90_ple_i4"):
    R, L = 1, 8
    T = R * L
    ids = torch.randint(0, 1000, (T,), device="cuda", dtype=torch.int32)
    qsl = torch.tensor([0, T], device="cuda", dtype=torch.int32)
    ctx = torch.zeros((R, 2), device="cuda", dtype=torch.int32)
    tabla = torch.randint(0, 255, (1024, 256), device="cuda", dtype=torch.uint8)
    sal = torch.zeros((T, 64), device="cuda", dtype=torch.int32)  # uint4 x 16
    esc = torch.zeros((T, 16), device="cuda", dtype=torch.uint16)
    k = kernel_new(cu, ent, [], warps=4)
    args = [p(ids), p(qsl), p(ctx), p(0), p(tabla), u32(0), p(sal), p(esc), i32(R), i32(0), i32(1)]
    t = medir_us(lambda: k.lanzar((T, 1, 1), args))
    return ("T=8 (PLE i4)", None, t, t)


def b_sk99_ple_i4():
    return b_sk90_ple_i4("sk99_ple_i4.cu", "sk99_ple_i4")


def b_sk96_suma_u8():
    # Loopback P2P en GPU 0 (mide kernel sin latencia PCIe)
    T, D = 8, 8192
    n16 = (T * D * 2) // 16
    x = torch.randint(0, 255, (n16, 4), device="cuda", dtype=torch.int32)
    out = torch.zeros_like(x)
    ll = torch.zeros((2, n16 * 2, 4), device="cuda", dtype=torch.int32)
    ctl = torch.zeros(64, device="cuda", dtype=torch.int32)
    k = kernel_new("sk96_suma_u8.cu", "sk96_suma_u8", ["-DHILOS=256"], warps=8)
    args = [p(x), p(out), i32(n16), p(ll), p(ll), i32(n16), p(ctl)]
    t = medir_us(lambda: k.lanzar((8, 1, 1), args))
    return ("T=8,D=8192 (loopback)", None, t, t)


def b_ple_conv(cu: str, ent: str):
    R, L, D, CAP = 2, 8, 8192, 16
    N = R * L
    x = torch.randn(N, D, device="cuda", dtype=torch.bfloat16).contiguous()
    w = torch.randn(D, 4, device="cuda", dtype=torch.bfloat16).contiguous()
    est_init = torch.randn(4, CAP, D, device="cuda", dtype=torch.bfloat16).contiguous()
    est_a, est_b = est_init.clone(), est_init.clone()
    out_a, out_b = torch.zeros_like(x), torch.zeros_like(x)
    qsl = torch.tensor([0, L, 2 * L], device="cuda", dtype=torch.int32)
    sidx = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    nacc = torch.tensor([1, 1], device="cuda", dtype=torch.int32)
    sb, sc, sd = CAP * D, D, 1
    k_old = kernel_head(cu, ent, [], warps=4)
    k_new = kernel_new(cu, ent, [], warps=4)
    a_old = [p(x), i64(D), p(out_a), i64(D), p(est_a), i64(sb), i64(sd), i64(sc), p(w), p(qsl), p(sidx), i32(1), p(nacc), p(0), p(0), p(0), i32(R), i32(D), i32(8)]
    a_new = [p(x), i64(D), p(out_b), i64(D), p(est_b), i64(sb), i64(sd), i64(sc), p(w), p(qsl), p(sidx), i32(1), p(nacc), p(0), p(0), p(0), i32(R), i32(D), i32(8)]
    k_old.lanzar((D // 128, R, 1), a_old)
    k_new.lanzar((D // 128, R, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(out_a, out_b) and torch.equal(est_a, est_b)
    t0 = medir_us(lambda: k_old.lanzar((D // 128, R, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((D // 128, R, 1), a_new))
    return ("R=2,L=8,D=8192", exact, t0, t1)


def b_sk81_hc_a8():
    from vllm.idiotsavant import hc_int8_q4 as hc8
    T, H = 8, 2048
    R81, C81 = 16, 16
    dev = "cuda"
    h = torch.randn(T, 4, H, dtype=torch.bfloat16, device=dev)
    ho = torch.empty_like(h)
    xn = torch.empty(T, 4, H, dtype=torch.bfloat16, device=dev)
    y = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
    iny = torch.randn(T, 4, H, dtype=torch.bfloat16, device=dev)
    w = torch.randn(H, dtype=torch.bfloat16, device=dev)
    qd = torch.randint(-127, 127, (4, 272, H), dtype=torch.int8, device=dev)
    sg_d = torch.where(torch.randint(0, 2, (H,), device=dev) == 0, -1, 1).to(torch.int8)
    xq = torch.randint(-127, 127, (T, 4, H), dtype=torch.int8, device=dev)
    ex = torch.ones(T, 4, dtype=torch.float32, device=dev)
    acc0 = torch.zeros(T, 4, 272, dtype=torch.int32, device=dev)
    acc1 = torch.zeros_like(acc0)
    sd = torch.ones(4, 272, dtype=torch.float32, device=dev)
    qu = torch.randint(-127, 127, (4, 4 * H, 256), dtype=torch.int8, device=dev)
    su = torch.ones(4, 4 * H, dtype=torch.float32, device=dev)
    sg_u = torch.where(torch.randint(0, 2, (256,), device=dev) == 0, -1, 1).to(torch.int8)
    aq = torch.randint(-127, 127, (T, 256), dtype=torch.int16, device=dev)
    ea = torch.ones(T, dtype=torch.float32, device=dev)
    sal0 = torch.zeros(T, 4, H, dtype=torch.bfloat16, device=dev)
    sal1 = torch.zeros_like(sal0)
    iny_o0 = torch.zeros_like(sal0)
    iny_o1 = torch.zeros_like(sal0)
    arg0 = hc8._Arg81(
        h.data_ptr(), ho.data_ptr(), xn.data_ptr(), y.data_ptr(), iny.data_ptr(),
        w.data_ptr(), qd.data_ptr(), sg_d.data_ptr(), xq.data_ptr(), ex.data_ptr(),
        acc0.data_ptr(), sd.data_ptr(), qu.data_ptr(), su.data_ptr(), sg_u.data_ptr(),
        aq.data_ptr(), ea.data_ptr(), sal0.data_ptr(), iny_o0.data_ptr(),
        0, 0, R81, C81, T, 0, 1e-6,
    )
    arg1 = hc8._Arg81(
        h.data_ptr(), ho.data_ptr(), xn.data_ptr(), y.data_ptr(), iny.data_ptr(),
        w.data_ptr(), qd.data_ptr(), sg_d.data_ptr(), xq.data_ptr(), ex.data_ptr(),
        acc1.data_ptr(), sd.data_ptr(), qu.data_ptr(), su.data_ptr(), sg_u.data_ptr(),
        aq.data_ptr(), ea.data_ptr(), sal1.data_ptr(), iny_o1.data_ptr(),
        0, 0, R81, C81, T, 0, 1e-6,
    )
    k_old = kernel_head("sk81_hc_lectura_a8_filas.cu", "sk81_down", [], warps=8)
    k_new = kernel_new("sk81_hc_lectura_a8_filas.cu", "sk81_down", [], warps=8)
    k_old.lanzar((68, 1), [arg0], shared=69632)
    k_new.lanzar((68, 1), [arg1], shared=69632)
    torch.cuda.synchronize()
    exact = torch.equal(acc0, acc1)
    t0 = medir_us(lambda: k_old.lanzar((68, 1), [arg0], shared=69632))
    t1 = medir_us(lambda: k_new.lanzar((68, 1), [arg1], shared=69632))
    return ("T=8,H=2048 (down)", exact, t0, t1)


def b_sk55_hc_i8():
    H = 2048
    h = torch.randn(4, H, device="cuda", dtype=torch.bfloat16).contiguous()
    ho = torch.zeros_like(h)
    xn = torch.zeros(H, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(H, device="cuda", dtype=torch.bfloat16).contiguous()
    iny = torch.randn(4, H, device="cuda", dtype=torch.bfloat16).contiguous()
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16).contiguous()
    qd = torch.randint(-127, 127, (256, 8192), device="cuda", dtype=torch.int8).contiguous()
    sg_d = torch.where(torch.randint(0, 2, (256,), device="cuda") == 0, -1, 1).to(torch.int8).contiguous()
    pbuf = torch.zeros(256, device="cuda", dtype=torch.float32)
    sd = torch.randn(256, device="cuda", dtype=torch.float32).contiguous()
    qu = torch.randint(-127, 127, (16, 256), device="cuda", dtype=torch.int8).contiguous()
    su = torch.randn(16, device="cuda", dtype=torch.float32).contiguous()
    sg_u = sg_d.clone()
    ent = torch.zeros(256, device="cuda", dtype=torch.bfloat16)
    zi = torch.zeros(16, device="cuda", dtype=torch.bfloat16)
    ctr = torch.zeros(4, device="cuda", dtype=torch.int64)
    err = torch.zeros(4, device="cuda", dtype=torch.int32)
    k = kernel_new("sk55_hc_lectura_i8.cu", "sk55_hc_lectura_i8", [], warps=8)
    args = [p(h), p(ho), p(xn), p(y), p(iny), p(w), p(qd), p(sg_d), p(pbuf), p(sd), p(qu), p(su), p(sg_u), p(ent), p(zi), p(ctr), p(err), i32(0), i32(16), f32(1e-6)]
    t = medir_us(lambda: k.lanzar((16, 1, 1), args))
    return ("T=1,H=2048", None, t, t)


def b_sk42bf(cu: str, ent: str):
    T, K = 8, 2048
    x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16).contiguous()
    sg = torch.where(torch.randint(0, 2, (K,), device="cuda") == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    qa, qb = torch.zeros(T, K, device="cuda", dtype=torch.int8), torch.zeros(T, K, device="cuda", dtype=torch.int8)
    ea, eb = torch.zeros(T, device="cuda", dtype=torch.float32), torch.zeros(T, device="cuda", dtype=torch.float32)
    gs = torch.ones(1, device="cuda", dtype=torch.float32)
    k_old = kernel_head(cu, ent, [], warps=8)
    k_new = kernel_new(cu, ent, ["-DSIGNOS_BITS=1"], warps=8)
    if ent == "sk42bf_had_q8":
        a_old = [p(x), p(sg), p(qa), p(ea), p(gs), i32(K)]
        a_new = [p(x), p(sg_b), p(qb), p(eb), p(gs), i32(K)]
    else:
        yba = torch.zeros(T, K, device="cuda", dtype=torch.bfloat16)
        ybb = torch.zeros(T, K, device="cuda", dtype=torch.bfloat16)
        a_old = [p(x), p(sg), p(qa), p(ea), p(gs), p(yba), i32(K)]
        a_new = [p(x), p(sg_b), p(qb), p(eb), p(gs), p(ybb), i32(K)]
    k_old.lanzar((T, 1, 1), a_old)
    k_new.lanzar((T, 1, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(qa, qb) and torch.equal(ea, eb)
    t0 = medir_us(lambda: k_old.lanzar((T, 1, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((T, 1, 1), a_new))
    return ("T=8,K=2048", exact, t0, t1)


def b_sk61bf():
    T, K = 8, 2048
    x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16).contiguous()
    g = torch.randn(T, K, device="cuda", dtype=torch.bfloat16).contiguous()
    sg = torch.where(torch.randint(0, 2, (K,), device="cuda") == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    qa, qb = torch.zeros(T, K, device="cuda", dtype=torch.int8), torch.zeros(T, K, device="cuda", dtype=torch.int8)
    ea, eb = torch.zeros(T, device="cuda", dtype=torch.float32), torch.zeros(T, device="cuda", dtype=torch.float32)
    gs = torch.ones(1, device="cuda", dtype=torch.float32)
    k_old = kernel_head("sk61bf_sig_had_q8.cu", "sk61bf_sig_had_q8", [], warps=8)
    k_new = kernel_new("sk61bf_sig_had_q8.cu", "sk61bf_sig_had_q8", ["-DSIGNOS_BITS=1"], warps=8)
    a_old = [p(x), p(g), p(sg), p(qa), p(ea), p(gs), i32(K), i32(K)]
    a_new = [p(x), p(g), p(sg_b), p(qb), p(eb), p(gs), i32(K), i32(K)]
    k_old.lanzar((T, 1, 1), a_old)
    k_new.lanzar((T, 1, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(qa, qb) and torch.equal(ea, eb)
    t0 = medir_us(lambda: k_old.lanzar((T, 1, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((T, 1, 1), a_new))
    return ("T=8,K=2048", exact, t0, t1)


def b_sk70_gdn_dec1():
    B, HV, D = 1, 16, 128
    qkvz = torch.randn(B, 4 * HV * D, device="cuda", dtype=torch.bfloat16).contiguous()
    ba = torch.randn(B, 2 * HV, device="cuda", dtype=torch.bfloat16).contiguous()
    cw = torch.randn(3 * HV * D, 4, device="cuda", dtype=torch.bfloat16).contiguous()
    cs = torch.randn(4, 3 * HV * D, 4, device="cuda", dtype=torch.bfloat16).contiguous()
    st = torch.randn(4, HV, D, D, device="cuda", dtype=torch.float32).contiguous()
    sidx = torch.tensor([1], device="cuda", dtype=torch.int32)
    nega = torch.full((HV,), -0.5, device="cuda", dtype=torch.float32)
    dtb = torch.zeros(HV, device="cuda", dtype=torch.float32)
    nw = torch.ones(D, device="cuda", dtype=torch.float32)
    o32 = torch.zeros(B, HV, D, device="cuda", dtype=torch.float32)
    cnt = torch.zeros(B * HV, device="cuda", dtype=torch.int32)
    y = torch.zeros(B, HV * D, device="cuda", dtype=torch.bfloat16)
    k = kernel_new("sk70_gdn_decode1.cu", "sk70_gdn_decode1", [], warps=8)
    args = [p(qkvz), p(ba), i32(4 * HV * D), p(cw), p(cs), i32(3 * HV * D * 4), i32(4), i32(1), p(st), i32(HV * D * D), p(sidx), p(nega), p(dtb), p(nw), p(o32), p(cnt), p(y)]
    t = medir_us(lambda: k.lanzar((HV, B, 1), args))
    return ("B=1,HV=16,D=128", None, t, t)


def b_sk71_gdn(cu="sk71_gdn_verif.cu", ent="sk71_gdn_verif"):
    B, L, HV, D = 1, 8, 16, 128
    qkvz = torch.randn(B * L, 4 * HV * D, device="cuda", dtype=torch.bfloat16).contiguous()
    ba = torch.randn(B * L, 2 * HV, device="cuda", dtype=torch.bfloat16).contiguous()
    cu_t = torch.tensor([0, L], device="cuda", dtype=torch.int32)
    cw = torch.randn(3 * HV * D, 4, device="cuda", dtype=torch.bfloat16).contiguous()
    cs = torch.randn(4, 3 * HV * D, 12, device="cuda", dtype=torch.bfloat16).contiguous()
    st = torch.randn(4, HV, D, D, device="cuda", dtype=torch.float32).contiguous()
    sidx = torch.tensor([1], device="cuda", dtype=torch.int32)
    nacc = torch.tensor([1], device="cuda", dtype=torch.int32)
    camino = torch.arange(1, 9, device="cuda", dtype=torch.int32)
    padre = torch.arange(-1, L - 1, device="cuda", dtype=torch.int32)
    slots = torch.zeros(L, device="cuda", dtype=torch.int32)
    cinta = torch.zeros(16, HV, D, device="cuda", dtype=torch.float32)
    nega = torch.full((HV,), -0.5, device="cuda", dtype=torch.float32)
    dtb = torch.zeros(HV, device="cuda", dtype=torch.float32)
    nw = torch.ones(D, device="cuda", dtype=torch.float32)
    o32 = torch.zeros(B * L, HV, D, device="cuda", dtype=torch.float32)
    cnt = torch.zeros(B * HV * L, device="cuda", dtype=torch.int32)
    y = torch.zeros(B * L, HV * D, device="cuda", dtype=torch.bfloat16)
    sg = torch.ones(HV * D, device="cuda", dtype=torch.int32)
    q8 = torch.zeros(B * L, HV * D, device="cuda", dtype=torch.int8)
    esc8 = torch.zeros(B * L, device="cuda", dtype=torch.float32)
    gsc = torch.ones(1, device="cuda", dtype=torch.float32)
    cnt2 = torch.zeros(B * L, device="cuda", dtype=torch.int32)
    k = kernel_new(cu, ent, [], warps=8)
    args = [p(qkvz), p(ba), i32(4 * HV * D), p(cu_t), p(cw), p(cs), i32(3 * HV * D * 12), i32(12), i32(1), p(st), i32(HV * D * D), p(sidx), i32(1), p(nacc), p(camino), p(padre), p(slots), p(cinta), i32(HV * D), p(nega), p(dtb), p(nw), p(o32), p(cnt), p(y), p(sg), p(q8), p(esc8), p(gsc), p(cnt2)]
    t = medir_us(lambda: k.lanzar((HV, B, 1), args))
    return ("B=1,L=8,HV=16", None, t, t)


def b_sk97_gdn_arbol():
    return b_sk71_gdn("sk97_gdn_arbol.cu", "sk97_gdn_arbol")


def b_sk95_qsa_topk():
    T, N, K = 8, 32768, 512
    logits = torch.randn(T, N, device="cuda", dtype=torch.float32).contiguous()
    largos = torch.full((T,), N, device="cuda", dtype=torch.int32)
    sa = torch.zeros((T, K), device="cuda", dtype=torch.int32)
    sb = torch.zeros((T, K), device="cuda", dtype=torch.int32)
    k_old = kernel_head("sk95_qsa_topk.cu", "sk95_qsa_topk", [], warps=16)
    k_new = kernel_new("sk95_qsa_topk.cu", "sk95_qsa_topk", [], warps=16)
    a_old = [p(logits), p(largos), p(sa), i32(N), i32(N), i32(K), i32(K)]
    a_new = [p(logits), p(largos), p(sb), i32(N), i32(N), i32(K), i32(K)]
    k_old.lanzar((T, 1, 1), a_old)
    k_new.lanzar((T, 1, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(sa, sb)
    t0 = medir_us(lambda: k_old.lanzar((T, 1, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((T, 1, 1), a_new))
    return ("T=8,N=32768,K=512", exact, t0, t1)


def b_sk47_qsa_escr():
    T, BS = 8, 16
    BLK = BS * 256 * 2 + BS * 4
    q = torch.randn(T, 8 * 256, device="cuda", dtype=torch.bfloat16).contiguous()
    kv = torch.randn(T, 256, device="cuda", dtype=torch.bfloat16).contiguous()
    slot = torch.arange(T, device="cuda", dtype=torch.int64)
    pool = torch.zeros(4 * BLK, device="cuda", dtype=torch.int8)
    q8 = torch.zeros(T, 8, 256, device="cuda", dtype=torch.int8)
    mqb = torch.zeros(T, 8, device="cuda", dtype=torch.int32)
    k = kernel_new("sk47_qsa_escribir.cu", "sk47_qsa_escribir", [], warps=10)
    args = [p(q), p(kv), p(kv), p(slot), p(pool), p(q8), p(mqb), i32(8 * 256), i32(256), i32(256), i32(2), i32(BS), u64(1561327149), i32(BLK)]
    t = medir_us(lambda: k.lanzar((T, 1, 1), args))
    return ("T=8,8x256", None, t, t)


def b_sk46_qsa_partes():
    from vllm.idiotsavant import qsa_kv_int8_q4 as qsa
    T, S, BS, NB = 8, 2048, 16, 130
    TP, P = qsa.elegir_piezas(T, 82)
    MBS, _ = qsa.magias(BS)
    BLK = BS * 256 * 2 + BS * 4
    q8 = torch.randint(-127, 127, (T, 8, 256), device="cuda", dtype=torch.int8).contiguous()
    mqb = torch.full((T, 8), 1000, device="cuda", dtype=torch.int32)
    pool = torch.randint(-127, 127, (NB, BLK), device="cuda", dtype=torch.int8).contiguous()
    idx = torch.full((T, 2051), -1, device="cuda", dtype=torch.int32)
    idx[:, :S] = torch.arange(S, device="cuda", dtype=torch.int32)
    t2r = torch.zeros(T, device="cuda", dtype=torch.int32)
    bt = torch.arange(NB, device="cuda", dtype=torch.int32).unsqueeze(0).contiguous()
    oa = torch.zeros(T, 8, 256, device="cuda", dtype=torch.bfloat16)
    ob = torch.zeros_like(oa)
    mxa = torch.zeros(T, qsa.NT, 16, device="cuda", dtype=torch.int32)
    mxb = torch.zeros_like(mxa)
    acca = torch.zeros(T, 8 * 256 + 8, device="cuda", dtype=torch.int64)
    accb = torch.zeros_like(acca)
    conta = torch.zeros(T, device="cuda", dtype=torch.int32)
    contb = torch.zeros_like(conta)
    k_old = kernel_head("sk46_qsa_partes.cu", "sk46_qsa_partes", [], warps=4)
    k_new = kernel_new("sk46_qsa_partes.cu", "sk46_qsa_partes", [], warps=4)
    smem = qsa.SHARED_LECTOR
    def run_old():
        acca.zero_(); conta.zero_()
        base = [p(q8), p(mqb), p(pool), p(idx), p(t2r), p(bt), p(oa), p(mxa), p(acca), p(conta), i32(BS), u32(MBS), i32(BLK), i32(NB), i32(1), i32(NB), i32(TP), i32(P)]
        k_old.lanzar((T, P, 1), [*base, i32(0)], shared=smem)
        k_old.lanzar((T, P, 1), [*base, i32(1)], shared=smem)
    def run_new():
        accb.zero_(); contb.zero_()
        base = [p(q8), p(mqb), p(pool), p(idx), p(t2r), p(bt), p(ob), p(mxb), p(accb), p(contb), i32(BS), u32(MBS), i32(BLK), i32(NB), i32(1), i32(NB), i32(TP), i32(P)]
        k_new.lanzar((T, P, 1), [*base, i32(0)], shared=smem)
        k_new.lanzar((T, P, 1), [*base, i32(1)], shared=smem)
    run_old(); run_new()
    torch.cuda.synchronize()
    exact = torch.equal(oa, ob)
    t0 = medir_us(run_old)
    t1 = medir_us(run_new)
    return (f"T=8,S=2048,P={P}", exact, t0, t1)


def b_router(cu: str, ent: str):
    M, K = 8, 2048
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16).contiguous()
    w = torch.randn(257, K, device="cuda", dtype=torch.bfloat16).contiguous()
    lg = torch.zeros(M * 257, device="cuda", dtype=torch.int32)
    cuenta = torch.zeros(16, device="cuda", dtype=torch.int32)
    tk_ids = torch.zeros(M, 9, device="cuda", dtype=torch.int32)
    tk_w = torch.zeros(M, 9, device="cuda", dtype=torch.float32)
    sids = torch.zeros(4192, device="cuda", dtype=torch.int32)
    eids = torch.zeros(262, device="cuda", dtype=torch.int32)
    npp = torch.zeros(1, device="cuda", dtype=torch.int32)
    k = kernel_new(cu, ent, [], warps=8)
    args = [p(x), i32(K), p(w), p(lg), p(cuenta), p(tk_ids), p(tk_w), p(sids), p(eids), p(npp), i32(0), i32(M)]
    t = medir_us(lambda: k.lanzar((16, 1, 1), args))
    return ("M=8,257x2048", None, t, t)


def b_sk94_moe_entero():
    M, K, N, TOPK = 8, 2048, 512, 9
    q = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8).contiguous()
    esc = torch.ones(M, device="cuda", dtype=torch.float32)
    wq = torch.randint(-127, 127, (257, K // 32, N, 4), device="cuda", dtype=torch.int32).contiguous()
    ws = torch.ones((257, K // 128, N), device="cuda", dtype=torch.uint16).contiguous()
    # 72 slots repartidos en ~60 bloques
    orden = torch.full((4192,), M * TOPK, device="cuda", dtype=torch.int32)
    eids = torch.zeros(262, device="cuda", dtype=torch.int32)
    nb = 56
    for b in range(nb):
        eids[b] = b % 257
        orden[b * 16] = b % (M * TOPK)
    npp = torch.tensor([nb * 16], device="cuda", dtype=torch.int32)
    y = torch.zeros(M * TOPK, N, device="cuda", dtype=torch.bfloat16)
    k = kernel_new("sk94_moe_entero.cu", "sk94_moe_entero_gu", [], warps=8)
    args = [p(q), p(esc), p(wq), p(ws), p(orden), p(eids), p(npp), p(y), i32(M)]
    t = medir_us(lambda: k.lanzar((82, 1, 1), args))
    return ("M=8,nb=56,2048x512", None, t, t)


def b_sk23bf_silu():
    R, H = 72, 256
    gu = torch.randn(R, 2 * H, device="cuda", dtype=torch.bfloat16).contiguous()
    qa, qb = torch.zeros(R, H, device="cuda", dtype=torch.int8), torch.zeros(R, H, device="cuda", dtype=torch.int8)
    ea, eb = torch.zeros(R, device="cuda", dtype=torch.float32), torch.zeros(R, device="cuda", dtype=torch.float32)
    gs = torch.ones(1, device="cuda", dtype=torch.float32)
    k_old = kernel_head("sk23bf_silu_had_q8.cu", "sk23bf", [], warps=1)
    k_new = kernel_new("sk23bf_silu_had_q8.cu", "sk23bf", ["-DNW_BLK=1"], warps=1)
    a_old = [p(gu), p(qa), p(ea), p(gs)]
    a_new = [p(gu), p(qb), p(eb), p(gs)]
    k_old.lanzar((R, 1, 1), a_old)
    k_new.lanzar((R, 1, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(qa, qb) and torch.equal(ea, eb)
    t0 = medir_us(lambda: k_old.lanzar((R, 1, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((R, 1, 1), a_new))
    return ("R=72,H=256 (1w)", exact, t0, t1)


def b_sk24bfs_slots():
    T, H = 8, 2048
    n16 = (T * H * 2) // 16
    c3 = torch.randn(T, 9, H, device="cuda", dtype=torch.bfloat16).contiguous()
    out = torch.zeros(T, H, device="cuda", dtype=torch.bfloat16)
    rx = torch.zeros(2, n16, 4, device="cuda", dtype=torch.int32)
    flag = torch.zeros(4, device="cuda", dtype=torch.int32)
    ctl = torch.zeros(4, device="cuda", dtype=torch.int32)
    k = kernel_new("sk24bfs_ar_slots.cu", "sk24bfs_ar_slots", ["-DHILOS=256"], warps=8)
    args = [p(c3), p(out), i32(n16), p(rx), p(rx), i32(n16), p(flag), p(flag), p(ctl)]
    t = medir_us(lambda: k.lanzar((4, 1, 1), args))
    return ("T=8,9x2048 (loopback)", None, t, t)


def b_sk24ll_ar_ll():
    T, H = 8, 2048
    n16 = (T * H * 2) // 16
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16).contiguous()
    out = torch.zeros_like(x)
    ll = torch.zeros(2, 2 * n16, 4, device="cuda", dtype=torch.int32)
    ctl = torch.zeros(16, device="cuda", dtype=torch.int32)
    k = kernel_new("sk24ll_ar_ll.cu", "sk24ll_ar", ["-DHILOS=256"], warps=8)
    args = [p(x), p(out), i32(n16), p(ll), p(ll), i32(n16), p(ctl)]
    t = medir_us(lambda: k.lanzar((4, 1, 1), args))
    return ("T=8,H=2048 (loopback)", None, t, t)


def b_sk24_p2p(cu: str, ent: str):
    T, H = 8, 2048
    n16 = (T * H * 2) // 16
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16).contiguous()
    out = torch.zeros_like(x)
    rx = torch.zeros(2, n16, 4, device="cuda", dtype=torch.int32)
    flag = torch.zeros(4, device="cuda", dtype=torch.int32)
    ctl = torch.zeros(4, device="cuda", dtype=torch.int32)
    k = kernel_new(cu, ent, ["-DHILOS=256"], warps=8)
    args = [p(x), p(out), i32(n16), p(rx), p(rx), i32(n16), p(flag), p(flag), p(ctl)]
    t = medir_us(lambda: k.lanzar((4, 1, 1), args))
    return ("T=8,H=2048 (loopback)", None, t, t)


def b_sk56b_cabeza():
    T, K, V = 8, 2048, 124160  # V/2 por placa (248320 / 2)
    x = torch.randint(-127, 127, (T, K), device="cuda", dtype=torch.int8).contiguous()
    xs = torch.randn(T, device="cuda", dtype=torch.float32).contiguous()
    w = torch.randint(-127, 127, (V, K), device="cuda", dtype=torch.int8).contiguous()
    ws = torch.randn(V, device="cuda", dtype=torch.float32).contiguous()
    oa = torch.zeros(T, V, device="cuda", dtype=torch.bfloat16)
    ob = torch.zeros_like(oa)
    k_old = kernel_head("sk56b_cabeza_i8.cu", "sk56b_cabeza_i8", [], warps=8)
    k_new = kernel_new("sk56b_cabeza_i8.cu", "sk56b_cabeza_i8", [], warps=8)
    a_old = [p(x), p(xs), p(w), p(ws), p(oa), i32(T), i32(V), i32(K), i32(V)]
    a_new = [p(x), p(xs), p(w), p(ws), p(ob), i32(T), i32(V), i32(K), i32(V)]
    grid = (V // 32, 1, 1)
    k_old.lanzar(grid, a_old)
    k_new.lanzar(grid, a_new)
    torch.cuda.synchronize()
    exact = torch.equal(oa, ob)
    t0 = medir_us(lambda: k_old.lanzar(grid, a_old), warmup=5, batch=20, reps=9)
    t1 = medir_us(lambda: k_new.lanzar(grid, a_new), warmup=5, batch=20, reps=9)
    return ("T=8,124160x2048", exact, t0, t1)


def b_sk100():
    R, Z, T = 4, 60, 12
    buf_a = torch.randint(0, 255, (Z, 64 * 1024), device="cuda", dtype=torch.uint8)
    buf_b = buf_a.clone()
    sm = torch.arange(R * T, device="cuda", dtype=torch.int64) + 16
    tabla_a = torch.zeros((Z, 7), device="cuda", dtype=torch.int64)
    tabla_b = torch.zeros((Z, 7), device="cuda", dtype=torch.int64)
    for z in range(Z):
        tabla_a[z] = torch.tensor([buf_a[z].data_ptr(), sm.data_ptr(), 16 * 1024, 0, 1024, 16, 1024], device="cuda", dtype=torch.int64)
        tabla_b[z] = torch.tensor([buf_b[z].data_ptr(), sm.data_ptr(), 16 * 1024, 0, 1024, 16, 1024], device="cuda", dtype=torch.int64)
    hay = torch.ones(R, device="cuda", dtype=torch.uint8)
    L = torch.full((R,), 9, device="cuda", dtype=torch.int64)
    d = torch.full((R,), 3, device="cuda", dtype=torch.int64)
    idx = torch.arange(R, device="cuda", dtype=torch.int32)
    cam_a, cam_b = torch.zeros((R, 8), device="cuda", dtype=torch.int32), torch.zeros((R, 8), device="cuda", dtype=torch.int32)
    ven_a, ven_b = torch.zeros((R, 9), device="cuda", dtype=torch.int32), torch.zeros((R, 9), device="cuda", dtype=torch.int32)
    cnt_a, cnt_b = torch.zeros(2, device="cuda", dtype=torch.int64), torch.zeros(2, device="cuda", dtype=torch.int64)
    k_old = kernel_head("sk100_arbol_copia.cu", "sk100_arbol_copia", [], warps=8)
    k_new = kernel_new("sk100_arbol_copia.cu", "sk100_arbol_copia", [], warps=8)
    a_old = [p(tabla_a), i32(Z), p(hay), p(L), p(d), i32(T), p(idx), p(cam_a), p(ven_a), p(cnt_a)]
    a_new = [p(tabla_b), i32(Z), p(hay), p(L), p(d), i32(T), p(idx), p(cam_b), p(ven_b), p(cnt_b)]
    k_old.lanzar((Z + 1, R, 1), a_old)
    k_new.lanzar((Z + 1, R, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(buf_a, buf_b) and torch.equal(cam_a, cam_b) and torch.equal(ven_a, ven_b) and torch.equal(cnt_a, cnt_b)
    t0 = medir_us(lambda: k_old.lanzar((Z + 1, R, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((Z + 1, R, 1), a_new))
    return ("Z=60,R=4", exact, t0, t1)


def b_sk101():
    S, K, TK, NB = 4, 7, 16, 4
    scores = torch.randn(S, K, TK, device="cuda", dtype=torch.float32)
    cand = torch.randint(0, 1000, (S, K, TK), device="cuda", dtype=torch.int64)
    draft = torch.randint(0, 1000, (S, K), device="cuda", dtype=torch.int64)
    idx = torch.arange(S, device="cuda", dtype=torch.int32)
    ncomp = torch.ones(S, device="cuda", dtype=torch.int32)
    temp = torch.ones(S, device="cuda", dtype=torch.float32)
    F = torch.ones(NB, device="cuda", dtype=torch.float32)
    G = torch.ones(NB, device="cuda", dtype=torch.float32)
    hojas = torch.ones(NB, device="cuda", dtype=torch.int32)
    alt = torch.zeros(S, K, device="cuda", dtype=torch.int64)
    forma = torch.zeros(S, device="cuda", dtype=torch.int32)
    banda = torch.zeros(S, device="cuda", dtype=torch.int32)
    k = kernel_new("sk101_arbol_forma.cu", "sk101_arbol_forma", [], warps=1)
    args = [p(scores), p(cand), p(draft), p(idx), p(ncomp), p(temp), p(F), p(G), p(hojas), i32(S), i32(K), i32(TK), i32(NB), i32(1), p(alt), p(forma), p(banda)]
    t = medir_us(lambda: k.lanzar((S, 1, 1), args))
    return ("S=4,K=7,TK=16", None, t, t)


def b_sk102():
    R, T, K = 4, 12, 7
    forma = torch.zeros(R, device="cuda", dtype=torch.int32)
    idx = torch.arange(R, device="cuda", dtype=torch.int32)
    tpadre = torch.zeros(4, T, device="cuda", dtype=torch.int32)
    tsalto = torch.ones(4, T, device="cuda", dtype=torch.int32)
    tretro = torch.zeros(4, T, device="cuda", dtype=torch.int64)
    alt = torch.zeros(R, K, device="cuda", dtype=torch.int64)
    padre = torch.zeros(R * T, device="cuda", dtype=torch.int32)
    salto = torch.zeros(R * T, device="cuda", dtype=torch.int32)
    retro = torch.zeros(R * T, device="cuda", dtype=torch.int64)
    inp = torch.zeros(R * T, device="cuda", dtype=torch.int32)
    k = kernel_new("sk102_arbol_aplicar.cu", "sk102_arbol_aplicar", [], warps=1)
    args = [p(forma), p(idx), i32(R), i32(T), p(tpadre), p(tsalto), p(tretro), p(alt), i32(K), i32(0), p(padre), p(salto), p(retro), p(inp)]
    t = medir_us(lambda: k.lanzar((R, 1, 1), args))
    return ("R=4,T=12", None, t, t)


def b_sk26_norma_q8():
    T, H = 8, 5120
    x = torch.randn(T, H, device="cuda", dtype=torch.float16).contiguous()
    res = torch.randn(T, H, device="cuda", dtype=torch.float16).contiguous()
    res_o = torch.zeros_like(x)
    w = torch.randn(H, device="cuda", dtype=torch.float16).contiguous()
    q = torch.zeros(T, H, device="cuda", dtype=torch.int8)
    esc = torch.zeros(T, device="cuda", dtype=torch.float32)
    gsc = torch.ones(1, device="cuda", dtype=torch.float32)
    k = kernel_new("sk26_norma_q8.cu", "sk26_norma_q8", ["-DSUMA=3", "-DH=5120"], warps=20)
    args = [p(x), p(res), p(res_o), p(w), p(q), p(esc), p(gsc), i32(H), f32(1e-6)]
    t = medir_us(lambda: k.lanzar((T, 1, 1), args))
    return ("T=8,H=5120", None, t, t)


def b_sk23_silu_q8():
    T, N = 8, 8704
    x = torch.randn(T, 2 * N, device="cuda", dtype=torch.float16).contiguous()
    q = torch.zeros(T, N, device="cuda", dtype=torch.int8)
    esc = torch.zeros(T, device="cuda", dtype=torch.float32)
    gsc = torch.ones(1, device="cuda", dtype=torch.float32)
    k = kernel_new("sk23_silu_had_q8.cu", "sk23_silu_had_q8", ["-DNW=8", "-DPORW=1"], warps=8)
    args = [p(x), p(q), p(esc), p(gsc), i32(N), i32(2 * N), i32(N)]
    t = medir_us(lambda: k.lanzar((T, 1, 1), args))
    return ("T=8,N=8704", None, t, t)


def b_sk25_cabeza_q8():
    T, NH, H = 8, 40, 5120
    x = torch.randn(T, H, device="cuda", dtype=torch.float16).contiguous()
    a = torch.randn(T, H, device="cuda", dtype=torch.float16).contiguous()
    w = torch.randn(128, device="cuda", dtype=torch.float16).contiguous()
    qa, qb = torch.zeros(T, H, device="cuda", dtype=torch.int8), torch.zeros(T, H, device="cuda", dtype=torch.int8)
    ea, eb = torch.zeros(T, device="cuda", dtype=torch.float32), torch.zeros(T, device="cuda", dtype=torch.float32)
    gs = torch.ones(1, device="cuda", dtype=torch.float32)
    k_old = kernel_head("sk25_cabeza_had_q8.cu", "sk25_cabeza_had_q8", [], warps=8)
    k_new = kernel_new("sk25_cabeza_had_q8.cu", "sk25_cabeza_had_q8", [], warps=8)
    a_old = [p(x), p(a), p(w), p(qa), p(ea), p(gs), i32(NH), i32(H), i32(H), i32(H), f32(1e-6)]
    a_new = [p(x), p(a), p(w), p(qb), p(eb), p(gs), i32(NH), i32(H), i32(H), i32(H), f32(1e-6)]
    k_old.lanzar((T, 1, 1), a_old)
    k_new.lanzar((T, 1, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(qa, qb) and torch.equal(ea, eb)
    t0 = medir_us(lambda: k_old.lanzar((T, 1, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((T, 1, 1), a_new))
    return ("T=8,NH=40,H=5120", exact, t0, t1)


def b_arbol_conv():
    N, TOK, DIM = 2, 9, 4096
    x = torch.randn(N * TOK, DIM, device="cuda", dtype=torch.float16).contiguous()
    out = torch.zeros_like(x)
    cs = torch.randn(4, 12, DIM, device="cuda", dtype=torch.float16).contiguous()
    wt = torch.randn(DIM, 4, device="cuda", dtype=torch.float16).contiguous()
    cu = torch.tensor([0, TOK, 2 * TOK], device="cuda", dtype=torch.int32)
    sidx = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    nacc = torch.tensor([1, 1], device="cuda", dtype=torch.int32)
    anc3 = torch.zeros((N * TOK, 3), device="cuda", dtype=torch.int32)
    for r in range(N):
        for t in range(TOK):
            anc3[r * TOK + t, 0] = t - 1
            anc3[r * TOK + t, 1] = t - 2
            anc3[r * TOK + t, 2] = t - 3
    k = kernel_new("arbol_conv.cu", "arbol_conv", ["-DNHILOS=256"], warps=8)
    grid = (N, (DIM + 256 * 4 - 1) // (256 * 4), 1)
    args = [p(x), i32(DIM), p(out), i32(DIM), p(cs), i64(12 * DIM), i32(1), i32(DIM), p(wt), i32(4), i32(1), p(cu), p(sidx), p(nacc), p(anc3), i32(3), i32(DIM)]
    t = medir_us(lambda: k.lanzar(grid, args))
    return ("N=2,TOK=9,D=4096", None, t, t)


def b_gdn_arbol():
    N, TOK, HV, D = 1, 9, 24, 128
    A_log = torch.zeros(HV, device="cuda", dtype=torch.float32)
    a = torch.zeros(N * TOK, HV, device="cuda", dtype=torch.float16)
    b = torch.zeros(N * TOK, HV, device="cuda", dtype=torch.float16)
    dtb = torch.zeros(HV, device="cuda", dtype=torch.float32)
    q = torch.randn(N * TOK, HV, D, device="cuda", dtype=torch.float16)
    kv = torch.randn(N * TOK, HV, D, device="cuda", dtype=torch.float16)
    v = torch.randn(N * TOK, HV, D, device="cuda", dtype=torch.float16)
    o = torch.zeros_like(v)
    h = torch.zeros(4, HV, D, D, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, TOK], device="cuda", dtype=torch.int32)
    sidx = torch.tensor([1], device="cuda", dtype=torch.int32)
    nacc = torch.tensor([1], device="cuda", dtype=torch.int32)
    slots = torch.zeros(TOK, device="cuda", dtype=torch.int32)
    cinta = torch.zeros(16, HV, D, device="cuda", dtype=torch.float32)
    camino = torch.arange(1, 10, device="cuda", dtype=torch.int32)
    anc = torch.arange(-1, TOK - 1, device="cuda", dtype=torch.int32)
    k = kernel_new("gdn_arbol.cu", "gdn_arbol", [], warps=4)
    args = [p(A_log), p(a), p(b), p(dtb), p(q), p(kv), p(v), i64(HV * D), i64(HV * D), i64(HV * D), p(o), p(h), i64(HV * D * D), p(cu), p(sidx), p(nacc), p(slots), p(cinta), p(camino), p(anc), f32(128.0 ** -0.5), i32(N)]
    t = medir_us(lambda: k.lanzar((HV, N, 1), args))
    return ("N=1,TOK=9,HV=24", None, t, t)


def b_pn122_cinta():
    N, TOK, H_K, HV, D = 1, 9, 8, 24, 128
    TM = 8
    ROW = H_K * D + HV * D + 2 * HV
    A_log = torch.zeros(HV, device="cuda", dtype=torch.float32)
    a = torch.zeros(N * TOK, HV, device="cuda", dtype=torch.float16)
    b = torch.zeros(N * TOK, HV, device="cuda", dtype=torch.float16)
    dtb = torch.zeros(HV, device="cuda", dtype=torch.float32)
    kv = torch.randn(N * TOK, H_K, D, device="cuda", dtype=torch.float16).contiguous()
    v = torch.randn(N * TOK, HV, D, device="cuda", dtype=torch.float16).contiguous()
    cu = torch.tensor([0, TOK], device="cuda", dtype=torch.int32)
    sidx = torch.tensor([1], device="cuda", dtype=torch.int32)
    slots = torch.tensor([1], device="cuda", dtype=torch.int32)
    cinta = torch.zeros(16, TM, ROW, device="cuda", dtype=torch.float32)
    k = kernel_new("pn122_cinta.cu", "pn122_cinta", [], warps=8)
    args = [p(A_log), p(a), p(b), p(dtb), f32(1.0), f32(20.0), p(kv), p(v), i64(H_K * D), i64(HV * D), p(cu), p(sidx), p(slots), p(cinta), i32(N)]
    t = medir_us(lambda: k.lanzar((N, TM, 4), args))
    return ("N=1,TOK=9,HV=24", None, t, t)


def b_sk18h_escribir2():
    T, NH, QD, BS = 8, 2, 256, 880
    BLK = BS * NH * QD * 2 + BS * NH * 4
    key = torch.randn(T, NH, QD, device="cuda", dtype=torch.float16).contiguous()
    val = torch.randn(T, NH, QD, device="cuda", dtype=torch.float16).contiguous()
    slot = torch.arange(T, device="cuda", dtype=torch.int64) + 10
    refs = torch.tensor([2, 2], device="cuda", dtype=torch.int32)
    sg = torch.where(torch.randint(0, 2, (QD,), device="cuda") == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    pool_a, pool_b = torch.zeros(2 * BLK, device="cuda", dtype=torch.int8), torch.zeros(2 * BLK, device="cuda", dtype=torch.int8)
    k_old = kernel_head("sk18h_escribir2.cu", "sk18h_escribir2", ["-DROTV=1"], warps=1)
    k_new = kernel_new("sk18h_escribir2.cu", "sk18h_escribir2", ["-DROTV=1", "-DSIGNOS_BITS=1"], warps=1)
    a_old = [p(key), p(val), p(slot), p(pool_a), p(refs), p(sg), i32(NH), i32(BS), i32(BLK), i32(11), i32(NH * QD), i32(NH * QD)]
    a_new = [p(key), p(val), p(slot), p(pool_b), p(refs), p(sg_b), i32(NH), i32(BS), i32(BLK), i32(11), i32(NH * QD), i32(NH * QD)]
    k_old.lanzar((T, NH, 1), a_old)
    k_new.lanzar((T, NH, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(pool_a, pool_b)
    t0 = medir_us(lambda: k_old.lanzar((T, NH, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((T, NH, 1), a_new))
    return ("T=8,NH=2,ROTV=1", exact, t0, t1)


def b_sk18h_prep2():
    B, L, NH, G, QD, MB = 1, 8, 2, 8, 256, 64
    q = torch.randn(B * L, NH * G, QD, device="cuda", dtype=torch.float16).contiguous()
    seq = torch.tensor([1024], device="cuda", dtype=torch.int32)
    refs = torch.tensor([2, 2], device="cuda", dtype=torch.int32)
    sg = torch.where(torch.randint(0, 2, (QD,), device="cuda") == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    anc = torch.zeros(B * L, device="cuda", dtype=torch.int32)
    def mk():
        return (torch.zeros(B, NH, MB, QD, device="cuda", dtype=torch.int8),
                torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
                torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
                torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
                torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
                torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
                torch.zeros(B, NH, MB, device="cuda", dtype=torch.float32))
    oa, ob = mk(), mk()
    k_old = kernel_head("sk18h_prep2.cu", "sk18h_prep2", ["-DARBOL=1", "-DQSF=1"], warps=1)
    k_new = kernel_new("sk18h_prep2.cu", "sk18h_prep2", ["-DARBOL=1", "-DQSF=1", "-DSIGNOS_BITS=1"], warps=1)
    a_old = [p(q), p(seq), p(refs), p(sg), *(p(t) for t in oa[:4]), p(anc), *(p(t) for t in oa[4:]), i32(L), i32(NH), i32(G), i32(MB), i32(8), i32(NH * G * QD)]
    a_new = [p(q), p(seq), p(refs), p(sg_b), *(p(t) for t in ob[:4]), p(anc), *(p(t) for t in ob[4:]), i32(L), i32(NH), i32(G), i32(MB), i32(8), i32(NH * G * QD)]
    k_old.lanzar((B * L, NH * G, 1), a_old)
    k_new.lanzar((B * L, NH * G, 1), a_new)
    torch.cuda.synchronize()
    exact = all(torch.equal(x, y) for x, y in zip(oa, ob))
    t0 = medir_us(lambda: k_old.lanzar((B * L, NH * G, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((B * L, NH * G, 1), a_new))
    return ("L=8,G=8", exact, t0, t1)


def b_sk30_decode():
    B, NH, RB, QD, BS, GMAX = 1, 2, 64, 256, 880, 41
    CTX = 16384  # contexto realista 16k
    npag = (CTX + BS - 1) // BS
    BLK = BS * NH * QD * 2 + BS * NH * 4
    Qi = torch.randint(-127, 127, (B, NH, RB, QD), device="cuda", dtype=torch.int8).contiguous()
    qs = torch.full((B, NH, RB), 0.001, device="cuda", dtype=torch.float32)
    pool = torch.randint(-127, 127, (npag, BLK), device="cuda", dtype=torch.int8).contiguous()
    tabla = torch.arange(npag, device="cuda", dtype=torch.int32).unsqueeze(0).contiguous()
    seqlen = torch.tensor([CTX], device="cuda", dtype=torch.int32)
    lim = torch.full((B, NH, RB), CTX - 1, device="cuda", dtype=torch.int32)
    abase = torch.full((B, NH, RB), CTX - 1, device="cuda", dtype=torch.int32)
    amask = torch.zeros((B, NH, RB), device="cuda", dtype=torch.int32)
    refs = torch.tensor([2, 2], device="cuda", dtype=torch.int32)
    Op = torch.zeros(GMAX, B, NH, RB, QD, device="cuda", dtype=torch.float16)
    Mp = torch.zeros(GMAX, B, NH, RB, device="cuda", dtype=torch.float32)
    Lp = torch.zeros(GMAX, B, NH, RB, device="cuda", dtype=torch.float32)
    k = kernel_new("sk30_decode_1pasada.cu", "sk30_decode", ["-DNQ=2", "-DPV8=1", "-DPHL=1", "-DVCG=1", "-DPING=0"], warps=8)
    smem = 2 * 64 * 272 + 2 * 256 * 80 + 64 * 72 * 2 + 2 * 64 * 4 + 2 * 64 * 4
    args = [p(Qi), p(qs), p(pool), p(tabla), i32(npag), p(seqlen), p(lim), p(abase), p(amask), i32(NH), i32(BS), i64(BLK), p(refs), i32(GMAX), p(Op), p(Mp), p(Lp)]
    t = medir_us(lambda: k.lanzar((GMAX, B * NH, 1), args, shared=smem))
    return ("CTX=16k,RB=64", None, t, t)


def b_sk_fwht():
    R, D = 256, 128
    x = torch.randn(R, D, device="cuda", dtype=torch.float16).contiguous()
    xa, xb = x.clone(), x.clone()
    sg = torch.where(torch.randint(0, 2, (D,), device="cuda") == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    k_old = kernel_head("sk_fwht.cu", "sk_fwht128_f16", [], warps=4)
    k_new = kernel_new("sk_fwht.cu", "sk_fwht128_f16", ["-DSIGNOS_BITS=1"], warps=4)
    a_old = [p(xa), p(sg), i32(R)]
    a_new = [p(xb), p(sg_b), i32(R)]
    grid = ((R + 3) // 4, 1, 1)
    k_old.lanzar(grid, a_old)
    k_new.lanzar(grid, a_new)
    torch.cuda.synchronize()
    exact = torch.equal(xa, xb)
    t0 = medir_us(lambda: k_old.lanzar(grid, a_old))
    t1 = medir_us(lambda: k_new.lanzar(grid, a_new))
    return ("R=256,D=128", exact, t0, t1)


def b_sk43bfr_had_rtr():
    M = 4
    x = torch.randn(M, 2048, device="cuda", dtype=torch.bfloat16).contiguous()
    xr = torch.empty_like(x)
    w = torch.randn(257, 2048, device="cuda", dtype=torch.bfloat16).contiguous()
    sg = torch.where(torch.randint(0, 2, (2048,), device="cuda") == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    gs = torch.tensor([0.75], device="cuda", dtype=torch.float32)
    qa, qb = torch.empty(M, 2048, device="cuda", dtype=torch.int8), torch.empty(M, 2048, device="cuda", dtype=torch.int8)
    ea, eb = torch.empty(M, device="cuda", dtype=torch.float32), torch.empty(M, device="cuda", dtype=torch.float32)
    def mk():
        return (torch.zeros(36 * 264, device="cuda", dtype=torch.int32),
                torch.zeros(37, device="cuda", dtype=torch.int32),
                torch.zeros(M, 9, device="cuda", dtype=torch.int32),
                torch.zeros(M, 9, device="cuda", dtype=torch.float32),
                torch.zeros(4192, device="cuda", dtype=torch.int32),
                torch.zeros(272, device="cuda", dtype=torch.int32),
                torch.zeros(1, device="cuda", dtype=torch.int32))
    ba, bb = mk(), mk()
    k42 = kernel_new("sk42bfr_had_q8.cu", "sk42bfr_had_q8", ["-DSIGNOS_BITS=1"], warps=8)
    k43 = kernel_new("sk43bfm_router.cu", "sk43bfm_router", [], warps=8)
    kf = kernel_new("sk43bfr_had_router.cu", "sk43bfr_had_router", [], warps=8)
    def run_sep():
        k42.lanzar((M, 1), [x, sg_b, qa, ea, gs, xr, 2048])
        k43.lanzar((33, 1), [xr, 2048, w, *ba, 4, M])
    def run_fus():
        kf.lanzar((33, 1), [x, 2048, sg_b, qb, eb, gs, w, *bb, 4, M])
    run_sep(); run_fus(); torch.cuda.synchronize()
    exact = torch.equal(qa, qb) and torch.equal(ea, eb) and torch.equal(ba[2], bb[2]) and torch.equal(ba[3], bb[3])
    t0 = medir_us(run_sep)
    t1 = medir_us(run_fus)
    return ("M=4 (2->1)", exact, t0, t1)


def b_sk100_cop_cnt():
    R, Z, T, K, NB, S = 4, 60, 12, 7, 4, 8
    buf_a = torch.randint(0, 255, (Z, 64 * 1024), device="cuda", dtype=torch.uint8)
    buf_b = buf_a.clone()
    sm = torch.arange(R * T, device="cuda", dtype=torch.int64) + 16
    tabla_a = torch.zeros((Z, 7), device="cuda", dtype=torch.int64)
    tabla_b = torch.zeros((Z, 7), device="cuda", dtype=torch.int64)
    for z in range(Z):
        tabla_a[z] = torch.tensor([buf_a[z].data_ptr(), sm.data_ptr(), 16 * 1024, 0, 1024, 16, 1024], device="cuda", dtype=torch.int64)
        tabla_b[z] = torch.tensor([buf_b[z].data_ptr(), sm.data_ptr(), 16 * 1024, 0, 1024, 16, 1024], device="cuda", dtype=torch.int64)
    hay = torch.tensor([1, 0, 1, 1], device="cuda", dtype=torch.uint8)
    L = torch.tensor([9, 8, 10, 9], device="cuda", dtype=torch.int64)
    d = torch.tensor([3, 4, 2, 5], device="cuda", dtype=torch.int64)
    idx = torch.arange(R, device="cuda", dtype=torch.int32)
    forma = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int32)
    banda = torch.randint(0, NB, (R, 2 * K), device="cuda", dtype=torch.int32)
    hojas = torch.tensor([[2, -1], [3, 5], [1, 4], [4, -1], [0, -1], [1, -1], [2, 5], [-1, -1]], device="cuda", dtype=torch.int32)
    num = torch.tensor([4, 5, 3, 6], device="cuda", dtype=torch.int32)
    ncnt = 4 * K * NB + 2 * S + 3
    cam_a, cam_b = torch.zeros((R, 8), device="cuda", dtype=torch.int32), torch.zeros((R, 8), device="cuda", dtype=torch.int32)
    ven_a, ven_b = torch.zeros((R, 9), device="cuda", dtype=torch.int32), torch.zeros((R, 9), device="cuda", dtype=torch.int32)
    cnt_a, cnt_b = torch.zeros(2, device="cuda", dtype=torch.int64), torch.zeros(2, device="cuda", dtype=torch.int64)
    cf_a, cf_b = torch.zeros(ncnt, device="cuda", dtype=torch.int64), torch.zeros(ncnt, device="cuda", dtype=torch.int64)
    cc_a, cc_b = torch.zeros(ncnt, device="cuda", dtype=torch.int64), torch.zeros(ncnt, device="cuda", dtype=torch.int64)
    k100 = kernel_new("sk100_arbol_copia.cu", "sk100_arbol_copia", [], warps=8)
    k100c = kernel_new("sk100_arbol_copia.cu", "sk100_arbol_copia_cuenta", [], warps=8)
    k102c = kernel_new("sk102_arbol_aplicar.cu", "sk102_arbol_cuenta", [], warps=1)
    def run_sep():
        k100.lanzar((Z + 1, R), [tabla_a, Z, hay, L, d, T, idx, cam_a, ven_a, cnt_a])
        k102c.lanzar(((R + 31) // 32, 1), [forma, idx, R, banda, hojas, num, hay, d, K, NB, S, cf_a])
        k102c.lanzar(((R + 31) // 32, 1), [forma, idx, R, banda, hojas, num, hay, d, K, NB, S, cc_a])
    def run_fus():
        k100c.lanzar((Z + 1, R), [tabla_b, Z, hay, L, d, T, idx, cam_b, ven_b, cnt_b, forma, banda, hojas, num, K, NB, S, cf_b, cc_b])
    run_sep(); run_fus(); torch.cuda.synchronize()
    exact = torch.equal(buf_a, buf_b) and torch.equal(cf_a, cf_b) and torch.equal(cc_a, cc_b)
    t0 = medir_us(run_sep)
    t1 = medir_us(run_fus)
    return ("Z=60,R=4 (3->1)", exact, t0, t1)


def b_sk46_qsa_sig():
    from vllm.idiotsavant import qsa_kv_int8_q4 as qsa
    T, S, BS, NB = 8, 2048, 16, 130
    TP, P = qsa.elegir_piezas(T, 82)
    MBS, _ = qsa.magias(BS)
    BLK = BS * 256 * 2 + BS * 4
    q8 = torch.randint(-127, 127, (T, 8, 256), device="cuda", dtype=torch.int8).contiguous()
    mqb = torch.full((T, 8), 1000, device="cuda", dtype=torch.int32)
    pool = torch.randint(-127, 127, (NB, BLK), device="cuda", dtype=torch.int8).contiguous()
    idx = torch.full((T, 2051), -1, device="cuda", dtype=torch.int32)
    idx[:, :S] = torch.arange(S, device="cuda", dtype=torch.int32)
    t2r = torch.zeros(T, device="cuda", dtype=torch.int32)
    bt = torch.arange(NB, device="cuda", dtype=torch.int32).unsqueeze(0).contiguous()
    gate = torch.randn(T, 2048, device="cuda", dtype=torch.bfloat16).contiguous()
    sg = torch.where(torch.randint(0, 2, (2048,), device="cuda") == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    gs = torch.tensor([0.75], device="cuda", dtype=torch.float32)
    out_a = torch.zeros(T, 8, 256, device="cuda", dtype=torch.bfloat16)
    mxa, mxb = torch.zeros(T, qsa.NT, 16, device="cuda", dtype=torch.int32), torch.zeros(T, qsa.NT, 16, device="cuda", dtype=torch.int32)
    acca, accb = torch.zeros(T, 8 * 256 + 8, device="cuda", dtype=torch.int64), torch.zeros(T, 8 * 256 + 8, device="cuda", dtype=torch.int64)
    conta, contb = torch.zeros(T, device="cuda", dtype=torch.int32), torch.zeros(T, device="cuda", dtype=torch.int32)
    qa, qb = torch.zeros(T, 2048, device="cuda", dtype=torch.int8), torch.zeros(T, 2048, device="cuda", dtype=torch.int8)
    ea, eb = torch.zeros(T, device="cuda", dtype=torch.float32), torch.zeros(T, device="cuda", dtype=torch.float32)
    k46 = kernel_new("sk46_qsa_partes.cu", "sk46_qsa_partes", [], warps=4)
    k46s = kernel_new("sk46_qsa_partes.cu", "sk46_qsa_partes_sig", ["-DCON_SIG=1"], warps=4)
    k61 = kernel_new("sk61bf_sig_had_q8.cu", "sk61bf_sig_had_q8", ["-DSIGNOS_BITS=1"], warps=8)
    smem = qsa.SHARED_LECTOR
    ba = [q8, mqb, pool, idx, t2r, bt, out_a, mxa, acca, conta, BS, u32(MBS), BLK, NB, 1, NB, TP, P]
    bb = [q8, mqb, pool, idx, t2r, bt, out_a, mxb, accb, contb, BS, u32(MBS), BLK, NB, 1, NB, TP, P]
    def run_sep():
        k46.lanzar((T, P), [*ba, 0], shared=smem)
        k46.lanzar((T, P), [*ba, 1], shared=smem)
        k61.lanzar((T, 1), [out_a, gate, sg_b, qa, ea, gs, 2048, 2048])
    def run_fus():
        k46.lanzar((T, P), [*bb, 0], shared=smem)
        k46s.lanzar((T, P), [*bb, 1, gate, sg_b, qb, eb, gs, 2048], shared=smem)
    run_sep(); run_fus(); torch.cuda.synchronize()
    exact = torch.equal(qa, qb) and torch.equal(ea, eb)
    t0 = medir_us(run_sep)
    t1 = medir_us(run_fus)
    return ("T=8,S=2048 (2->1)", exact, t0, t1)


BENCH_MAP = {
    "sk90_ple_i4": b_sk90_ple_i4,
    "sk99_ple_i4": b_sk99_ple_i4,
    "sk96_suma_u8": b_sk96_suma_u8,
    "sk59_ple_conv": lambda: b_ple_conv("sk59_ple_conv.cu", "sk59_ple_conv"),
    "sk98_ple_conv": lambda: b_ple_conv("sk98_ple_conv.cu", "sk98_ple_conv"),
    "sk81_hc_a8": b_sk81_hc_a8,
    "sk55_hc_i8": b_sk55_hc_i8,
    "sk42bf_had_q8": lambda: b_sk42bf("sk42bf_had_q8.cu", "sk42bf_had_q8"),
    "sk42bfr_had_q8": lambda: b_sk42bf("sk42bfr_had_q8.cu", "sk42bfr_had_q8"),
    "sk70_gdn_dec1": b_sk70_gdn_dec1,
    "sk71_gdn_verif": b_sk71_gdn,
    "sk97_gdn_arbol": b_sk97_gdn_arbol,
    "sk95_qsa_topk": b_sk95_qsa_topk,
    "sk47_qsa_escr": b_sk47_qsa_escr,
    "sk46_qsa_partes": b_sk46_qsa_partes,
    "sk61bf_sig_q8": b_sk61bf,
    "sk43bfm_router": lambda: b_router("sk43bfm_router.cu", "sk43bfm_router"),
    "sk43bf_router": lambda: b_router("sk43bf_router.cu", "sk43bf_router"),
    "sk94_moe_entero": b_sk94_moe_entero,
    "sk23bf_silu_q8": b_sk23bf_silu,
    "sk24bfs_slots": b_sk24bfs_slots,
    "sk24ll_ar_ll": b_sk24ll_ar_ll,
    "sk24bf_ar_p2p": lambda: b_sk24_p2p("sk24bf_ar_p2p.cu", "sk24bf_ar"),
    "sk56b_cabeza_i8": b_sk56b_cabeza,
    "sk100_arbol_cop": b_sk100,
    "sk101_arbol_frm": b_sk101,
    "sk102_arbol_apl": b_sk102,
    "sk26_norma_q8": b_sk26_norma_q8,
    "sk23_silu_q8": b_sk23_silu_q8,
    "sk25_cabeza_q8": b_sk25_cabeza_q8,
    "sk24_ar_p2p": lambda: b_sk24_p2p("sk24_ar_p2p.cu", "sk24_ar"),
    "arbol_conv": b_arbol_conv,
    "gdn_arbol": b_gdn_arbol,
    "pn122_cinta": b_pn122_cinta,
    "sk18h_escribir2": b_sk18h_escribir2,
    "sk18h_prep2": b_sk18h_prep2,
    "sk30_decode": b_sk30_decode,
    "sk_fwht": b_sk_fwht,
    "sk43bfr_had_rtr": b_sk43bfr_had_rtr,
    "sk100_cop_cnt": b_sk100_cop_cnt,
    "sk46_qsa_sig": b_sk46_qsa_sig,
}


def main():
    resumen_ptx = {}
    rp_path = DIR_SALIDA / "resumen_ptx.json"
    if rp_path.is_file():
        data = json.loads(rp_path.read_text(encoding="utf-8"))
        for r in (data if isinstance(data, list) else data.get("kernels", [])):
            resumen_ptx[r["id"]] = r

    print("@@TP pasos=bench-38,tabla")
    print('@@TP fase=bench-38 tope=300 detalle="Midiendo 38 kernels decode en RTX 3090 (sm_86)"')

    resultados = []
    errores = []
    for idx, (kid, cu, ent, defs, warps, modelo, etapa) in enumerate(KERNELS_DECODE, 1):
        mod = archivo_modificado(cu) or modelo == "Q4-fus"
        try:
            forma, exact, t0, t1 = BENCH_MAP[kid]()
            pct = (t0 - t1) / t0 * 100.0 if (mod and t0 > 0) else 0.0
            meta = resumen_ptx.get(kid, {})
            item = {
                "id": kid,
                "archivo": cu,
                "modelo": modelo,
                "etapa": etapa,
                "forma": forma,
                "modificado": mod,
                "bit_exact": exact,
                "antes_us": round(t0, 2),
                "despues_us": round(t1, 2),
                "mejora_pct": round(pct, 2),
                "regs": meta.get("max_regs", meta.get("regs", 0)),
                "spill_b": meta.get("max_spill_stores", meta.get("spill_st_b", 0)),
                "smem_b": meta.get("max_smem", meta.get("smem_b", 0)),
                "lineas_ptx": meta.get("perfil", {}).get("lineas_ptx", meta.get("lineas_ptx", 0)),
                "ok": True,
            }
            resultados.append(item)
            tag = f"{t0:.2f}->{t1:.2f}us ({pct:+.1f}%)" if mod else f"{t1:.2f}us"
            print(f'@@TP hecho={idx} total={len(KERNELS_DECODE)} unidad=kernels detalle="{kid}: {tag}"')
            if mod and exact is False:
                errores.append(f"{kid}: bit-exact=False")
        except Exception as e:
            errores.append(f"{kid}: {type(e).__name__}: {e}")
            meta = resumen_ptx.get(kid, {})
            resultados.append({
                "id": kid, "archivo": cu, "modelo": modelo, "etapa": etapa,
                "forma": "ERROR", "modificado": mod, "bit_exact": None,
                "antes_us": -1.0, "despues_us": -1.0, "mejora_pct": 0.0,
                "regs": meta.get("regs", 0), "spill_b": meta.get("spill_st_b", 0),
                "smem_b": meta.get("smem_b", 0), "lineas_ptx": meta.get("lineas_ptx", 0),
                "ok": False, "error": str(e),
            })
            print(f'@@TP hecho={idx} total={len(KERNELS_DECODE)} unidad=kernels detalle="{kid}: ERROR {e}"')

    print('@@TP fase=tabla tope=30 detalle="Ordenando y guardando bench_38.json"')
    resultados.sort(key=lambda r: r["despues_us"], reverse=True)
    out_json = DIR_SALIDA / "bench_38.json"
    out_json.write_text(json.dumps({"kernels": resultados, "errores": errores}, indent=2), encoding="utf-8")
    print('@@TP hecho=1 total=1 unidad=archivo detalle="bench_38.json"')

    print("\n| # | Kernel | Mod | Forma | Antes (µs) | Después (µs) | Mejora | Exact | Regs | PTX loc |")
    print("|--:|---|---|---|---:|---:|---:|:---:|---:|---:|")
    for rank, r in enumerate(resultados, 1):
        mod_s = "OPT" if r["modificado"] else "—"
        ex_s = "SI" if r["bit_exact"] is True else ("NO" if r["bit_exact"] is False else "—")
        mej_s = f"{r['mejora_pct']:+.1f}%" if r["modificado"] else "—"
        a_s = f"{r['antes_us']:.2f}" if r["antes_us"] >= 0 else "ERR"
        d_s = f"{r['despues_us']:.2f}" if r["despues_us"] >= 0 else "ERR"
        print(f"| {rank} | `{r['id']}` | {r['modelo']} | {r['forma']} | {a_s} | {d_s} | {mej_s} | {ex_s} | {r['regs']} | {r['lineas_ptx']} |")

    if errores:
        print("\nERRORES:", errores)
        print(f'@@TP resultado="MAL {len(errores)} errores de 38"')
        sys.exit(1)
    print(f'@@TP resultado="ok 38/38 kernels medidos en RTX 3090"')


if __name__ == "__main__":
    main()
