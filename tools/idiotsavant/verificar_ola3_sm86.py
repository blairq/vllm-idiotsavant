#!/usr/bin/env python3
"""Verifica bit-exact y velocidad Antes (git HEAD) vs Despues de los 6 kernels de Ola 3."""
from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import sys
import tempfile
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

venv_cu13 = RAIZ / ".venv/lib/python3.12/site-packages/nvidia/cu13/bin"
os.environ["PATH"] = f"{venv_cu13}:{os.environ.get('PATH', '')}"

from vllm.idiotsavant.kernels.ptx_lab import Kernel

DIR_CUDA = RAIZ / "vllm/idiotsavant/kernels/cuda"
TMP_DIR = pathlib.Path(tempfile.mkdtemp(prefix="ola3_head_"))


def p(t: torch.Tensor | int) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if isinstance(t, int) else t.data_ptr())


def i32(v: int) -> ctypes.c_int:
    return ctypes.c_int(v)


def i64(v: int) -> ctypes.c_longlong:
    return ctypes.c_longlong(v)


def kernel_head(archivo_cu: str, entrada: str, defs: list[str] | None = None, warps: int = 8):
    rel = f"vllm/idiotsavant/kernels/cuda/{archivo_cu}"
    src = subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=str(RAIZ))
    dst = TMP_DIR / archivo_cu
    dst.write_bytes(src)
    for hdr in DIR_CUDA.glob("*.cuh"):
        hdst = TMP_DIR / hdr.name
        if not hdst.exists():
            hdst.write_bytes(hdr.read_bytes())
    return Kernel(str(dst), entrada, defs=defs or [], warps=warps)


def kernel_new(archivo_cu: str, entrada: str, defs: list[str] | None = None, warps: int = 8):
    return Kernel(archivo_cu, entrada, defs=defs or [], warps=warps)


def medir_us(fn, warmup=30, batch=200, reps=15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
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


def bench_sk18h_escribir2():
    T, NH, QD, BS = 8, 2, 256, 880
    BLK = BS * NH * QD * 2 + BS * NH * 4
    key = torch.randn(T, NH, QD, device="cuda", dtype=torch.float16).contiguous()
    val = torch.randn(T, NH, QD, device="cuda", dtype=torch.float16).contiguous()
    slot = torch.arange(T, device="cuda", dtype=torch.int64) + 10
    refs = torch.tensor([2, 2], device="cuda", dtype=torch.int32)
    sg = torch.where(torch.randint(0, 2, (QD,), device="cuda") == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)

    pool_a = torch.zeros(2 * BLK, device="cuda", dtype=torch.int8)
    pool_b = torch.zeros(2 * BLK, device="cuda", dtype=torch.int8)

    k_old = kernel_head("sk18h_escribir2.cu", "sk18h_escribir2", ["-DROTV=1"], warps=1)
    k_new = kernel_new("sk18h_escribir2.cu", "sk18h_escribir2", ["-DROTV=1", "-DSIGNOS_BITS=1"], warps=1)

    a_old = [p(key), p(val), p(slot), p(pool_a), p(refs), p(sg), i32(NH), i32(BS), i32(BLK), i32(11), i32(NH * QD), i32(NH * QD)]
    a_new = [p(key), p(val), p(slot), p(pool_b), p(refs), p(sg_b), i32(NH), i32(BS), i32(BLK), i32(11), i32(NH * QD), i32(NH * QD)]

    k_old.lanzar((T, NH, 1), a_old)
    k_new.lanzar((T, NH, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(pool_a, pool_b)
    t_old = medir_us(lambda: k_old.lanzar((T, NH, 1), a_old))
    t_new = medir_us(lambda: k_new.lanzar((T, NH, 1), a_new))
    return ("sk18h_escribir2 (T=8,ROTV=1)", exact, t_old, t_new)


def bench_sk18h_prep2():
    B, L, NH, G, QD, MB = 1, 8, 2, 8, 256, 64
    q = torch.randn(B * L, NH * G, QD, device="cuda", dtype=torch.float16).contiguous()
    seq = torch.tensor([1024], device="cuda", dtype=torch.int32)
    refs = torch.tensor([2, 2], device="cuda", dtype=torch.int32)
    sg = torch.where(torch.randint(0, 2, (QD,), device="cuda") == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    anc = torch.zeros(B * L, device="cuda", dtype=torch.int32)

    def make_out():
        return (
            torch.zeros(B, NH, MB, QD, device="cuda", dtype=torch.int8),
            torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
            torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
            torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
            torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
            torch.zeros(B, NH, MB, device="cuda", dtype=torch.int32),
            torch.zeros(B, NH, MB, device="cuda", dtype=torch.float32),
        )

    oa = make_out()
    ob = make_out()
    k_old = kernel_head("sk18h_prep2.cu", "sk18h_prep2", ["-DARBOL=1", "-DQSF=1"], warps=1)
    k_new = kernel_new("sk18h_prep2.cu", "sk18h_prep2", ["-DARBOL=1", "-DQSF=1", "-DSIGNOS_BITS=1"], warps=1)

    a_old = [p(q), p(seq), p(refs), p(sg), *(p(t) for t in oa[:4]), p(anc), *(p(t) for t in oa[4:]), i32(L), i32(NH), i32(G), i32(MB), i32(8), i32(NH * G * QD)]
    a_new = [p(q), p(seq), p(refs), p(sg_b), *(p(t) for t in ob[:4]), p(anc), *(p(t) for t in ob[4:]), i32(L), i32(NH), i32(G), i32(MB), i32(8), i32(NH * G * QD)]

    k_old.lanzar((B * L, NH * G, 1), a_old)
    k_new.lanzar((B * L, NH * G, 1), a_new)
    torch.cuda.synchronize()
    exact = all(torch.equal(x, y) for x, y in zip(oa, ob))
    t_old = medir_us(lambda: k_old.lanzar((B * L, NH * G, 1), a_old))
    t_new = medir_us(lambda: k_new.lanzar((B * L, NH * G, 1), a_new))
    return ("sk18h_prep2 (L=8,G=8)", exact, t_old, t_new)


def bench_sk100():
    R, Z, T = 4, 60, 12
    buf_a = torch.randint(0, 255, (Z, 64 * 1024), device="cuda", dtype=torch.uint8)
    buf_b = buf_a.clone()
    sm = torch.arange(R * T, device="cuda", dtype=torch.int64) + 16
    tabla_a = torch.zeros((Z, 7), device="cuda", dtype=torch.int64)
    tabla_b = torch.zeros((Z, 7), device="cuda", dtype=torch.int64)
    for z in range(Z):
        row_a = [buf_a[z].data_ptr(), sm.data_ptr(), 16 * 1024, 0, 1024, 16, 1024]
        row_b = [buf_b[z].data_ptr(), sm.data_ptr(), 16 * 1024, 0, 1024, 16, 1024]
        tabla_a[z] = torch.tensor(row_a, device="cuda", dtype=torch.int64)
        tabla_b[z] = torch.tensor(row_b, device="cuda", dtype=torch.int64)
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
    t_old = medir_us(lambda: k_old.lanzar((Z + 1, R, 1), a_old))
    t_new = medir_us(lambda: k_new.lanzar((Z + 1, R, 1), a_new))
    return ("sk100_arbol_copia (Z=60,R=4)", exact, t_old, t_new)


def bench_ple_conv(nombre_cu: str, entrada: str):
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

    k_old = kernel_head(nombre_cu, entrada, [], warps=4)
    k_new = kernel_new(nombre_cu, entrada, [], warps=4)
    sb, sc, sd = CAP * D, D, 1
    a_old = [p(x), i64(D), p(out_a), i64(D), p(est_a), i64(sb), i64(sd), i64(sc), p(w), p(qsl), p(sidx), i32(1), p(nacc), p(0), p(0), p(0), i32(R), i32(D), i32(8)]
    a_new = [p(x), i64(D), p(out_b), i64(D), p(est_b), i64(sb), i64(sd), i64(sc), p(w), p(qsl), p(sidx), i32(1), p(nacc), p(0), p(0), p(0), i32(R), i32(D), i32(8)]

    k_old.lanzar((D // 128, R, 1), a_old)
    k_new.lanzar((D // 128, R, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(out_a, out_b) and torch.equal(est_a, est_b)
    t_old = medir_us(lambda: k_old.lanzar((D // 128, R, 1), a_old))
    t_new = medir_us(lambda: k_new.lanzar((D // 128, R, 1), a_new))
    return (f"{entrada} (R=2,L=8,D=8192)", exact, t_old, t_new)


def bench_arbol_conv():
    N, TOK, DIM = 2, 9, 4096
    x = torch.randn(N * TOK, DIM, device="cuda", dtype=torch.float16).contiguous()
    out_a, out_b = torch.zeros_like(x), torch.zeros_like(x)
    cs_init = torch.randn(4, 12, DIM, device="cuda", dtype=torch.float16).contiguous()
    cs_a, cs_b = cs_init.clone(), cs_init.clone()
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

    k_old = kernel_head("arbol_conv.cu", "arbol_conv", ["-DNHILOS=256"], warps=8)
    k_new = kernel_new("arbol_conv.cu", "arbol_conv", ["-DNHILOS=256"], warps=8)
    grid = (N, (DIM + 256 * 4 - 1) // (256 * 4), 1)
    a_old = [p(x), i32(DIM), p(out_a), i32(DIM), p(cs_a), i64(12 * DIM), i32(1), i32(DIM), p(wt), i32(4), i32(1), p(cu), p(sidx), p(nacc), p(anc3), i32(3), i32(DIM)]
    a_new = [p(x), i32(DIM), p(out_b), i32(DIM), p(cs_b), i64(12 * DIM), i32(1), i32(DIM), p(wt), i32(4), i32(1), p(cu), p(sidx), p(nacc), p(anc3), i32(3), i32(DIM)]

    k_old.lanzar(grid, a_old)
    k_new.lanzar(grid, a_new)
    torch.cuda.synchronize()
    exact = torch.equal(out_a, out_b) and torch.equal(cs_a, cs_b)
    t_old = medir_us(lambda: k_old.lanzar(grid, a_old))
    t_new = medir_us(lambda: k_new.lanzar(grid, a_new))
    return ("arbol_conv (N=2,TOK=9,D=4096)", exact, t_old, t_new)


def main():
    pruebas = [
        bench_sk18h_escribir2,
        bench_sk18h_prep2,
        bench_sk100,
        lambda: bench_ple_conv("sk59_ple_conv.cu", "sk59_ple_conv"),
        lambda: bench_ple_conv("sk98_ple_conv.cu", "sk98_ple_conv"),
        bench_arbol_conv,
    ]
    print("@@TP pasos=verificar-ola3")
    print(f"@@TP fase=verificar-ola3 tope=180 detalle=\"Verificando 6 kernels Ola 3 en RTX 3090\"")
    print(f"\n{'Kernel':<34} {'Exact':<6} {'Antes(us)':>10} {'Desp(us)':>10} {'Mejora':>9}")
    print("-" * 74)
    fallos = 0
    for i, fn in enumerate(pruebas, 1):
        nombre, exact, t0, t1 = fn()
        pct = (t0 - t1) / t0 * 100.0
        if not exact:
            fallos += 1
        print(f"@@TP hecho={i} total={len(pruebas)} unidad=kernels detalle=\"{nombre}: {t0:.2f}->{t1:.2f}us ({pct:+.1f}%)\"")
        print(f"{nombre:<34} {str(exact):<6} {t0:10.2f} {t1:10.2f} {pct:+8.1f}%")
    if fallos:
        print(f"@@TP resultado=\"MAL {fallos} kernels no bit-exact\"")
        sys.exit(1)
    print(f"@@TP resultado=\"ok 6/6 kernels Ola 3 bit-exact\"")


if __name__ == "__main__":
    main()
