#!/usr/bin/env python3
"""Verifica bit-exact y velocidad Antes (git HEAD) vs Despues de los 4 kernels de Ola 4."""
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
from vllm.idiotsavant import qsa_kv_int8_q4 as qsa

DIR_CUDA = RAIZ / "vllm/idiotsavant/kernels/cuda"
TMP_DIR = pathlib.Path(tempfile.mkdtemp(prefix="ola4_head_"))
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


def f32(v: float) -> ctypes.c_float:
    return ctypes.c_float(v)


def kernel_head(archivo_cu: str, entrada: str, defs: list[str] | None = None, warps: int = 8):
    rel = f"vllm/idiotsavant/kernels/cuda/{archivo_cu}"
    src = subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=str(RAIZ))
    dst = TMP_DIR / archivo_cu
    dst.write_bytes(src)
    return Kernel(str(dst), entrada, defs=defs or [], warps=warps)


def kernel_new(archivo_cu: str, entrada: str, defs: list[str] | None = None, warps: int = 8):
    return Kernel(archivo_cu, entrada, defs=defs or [], warps=warps)


def medir_us(fn, warmup=20, batch=100, reps=15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record(); fn(); ev1.record(); ev1.synchronize()
    t1 = ev0.elapsed_time(ev1) * 1000.0
    if t1 > 120.0:
        batch = 20
    elif t1 > 50.0:
        batch = 50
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


def bench_sk95(N: int):
    T, K = 8, 512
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
    return (f"sk95_qsa_topk (T=8,N={N})", exact, t0, t1)


def bench_sk30(CTX: int):
    B, NH, RB, QD, BS, GMAX = 1, 2, 64, 256, 880, 41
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
    Opa, Opb = torch.zeros(GMAX, B, NH, RB, QD, device="cuda", dtype=torch.float16), torch.zeros(GMAX, B, NH, RB, QD, device="cuda", dtype=torch.float16)
    Mpa, Mpb = torch.zeros(GMAX, B, NH, RB, device="cuda", dtype=torch.float32), torch.zeros(GMAX, B, NH, RB, device="cuda", dtype=torch.float32)
    Lpa, Lpb = torch.zeros(GMAX, B, NH, RB, device="cuda", dtype=torch.float32), torch.zeros(GMAX, B, NH, RB, device="cuda", dtype=torch.float32)
    defs = ["-DNQ=2", "-DPV8=1", "-DPHL=1", "-DVCG=1", "-DPING=0"]
    k_old = kernel_head("sk30_decode_1pasada.cu", "sk30_decode", defs, warps=8)
    k_new = kernel_new("sk30_decode_1pasada.cu", "sk30_decode", defs, warps=8)
    smem = 2 * 64 * 272 + 2 * 256 * 80 + 64 * 72 * 2 + 2 * 64 * 4 + 2 * 64 * 4
    a_old = [p(Qi), p(qs), p(pool), p(tabla), i32(npag), p(seqlen), p(lim), p(abase), p(amask), i32(NH), i32(BS), i64(BLK), p(refs), i32(GMAX), p(Opa), p(Mpa), p(Lpa)]
    a_new = [p(Qi), p(qs), p(pool), p(tabla), i32(npag), p(seqlen), p(lim), p(abase), p(amask), i32(NH), i32(BS), i64(BLK), p(refs), i32(GMAX), p(Opb), p(Mpb), p(Lpb)]
    k_old.lanzar((GMAX, B * NH, 1), a_old, shared=smem)
    k_new.lanzar((GMAX, B * NH, 1), a_new, shared=smem)
    torch.cuda.synchronize()
    exact = torch.equal(Opa, Opb) and torch.equal(Mpa, Mpb) and torch.equal(Lpa, Lpb)
    t0 = medir_us(lambda: k_old.lanzar((GMAX, B * NH, 1), a_old, shared=smem))
    t1 = medir_us(lambda: k_new.lanzar((GMAX, B * NH, 1), a_new, shared=smem))
    return (f"sk30_decode (CTX={CTX//1024}k)", exact, t0, t1)


def bench_sk46():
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
    oa, ob = torch.zeros(T, 8, 256, device="cuda", dtype=torch.bfloat16), torch.zeros(T, 8, 256, device="cuda", dtype=torch.bfloat16)
    mxa, mxb = torch.zeros(T, qsa.NT, 16, device="cuda", dtype=torch.int32), torch.zeros(T, qsa.NT, 16, device="cuda", dtype=torch.int32)
    acca, accb = torch.zeros(T, 8 * 256 + 8, device="cuda", dtype=torch.int64), torch.zeros(T, 8 * 256 + 8, device="cuda", dtype=torch.int64)
    conta, contb = torch.zeros(T, device="cuda", dtype=torch.int32), torch.zeros(T, device="cuda", dtype=torch.int32)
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
    return (f"sk46_qsa_partes (T=8,S=2048)", exact, t0, t1)


def bench_gdn_arbol():
    N, TOK, HV, D = 1, 9, 24, 128
    A_log = torch.zeros(HV, device="cuda", dtype=torch.float32)
    a = torch.randn(N * TOK, HV, device="cuda", dtype=torch.float16)
    b = torch.randn(N * TOK, HV, device="cuda", dtype=torch.float16)
    dtb = torch.zeros(HV, device="cuda", dtype=torch.float32)
    q = torch.randn(N * TOK, HV, D, device="cuda", dtype=torch.float16)
    kv = torch.randn(N * TOK, HV, D, device="cuda", dtype=torch.float16)
    v = torch.randn(N * TOK, HV, D, device="cuda", dtype=torch.float16)
    oa, ob = torch.zeros_like(v), torch.zeros_like(v)
    h_init = torch.randn(4, HV, D, D, device="cuda", dtype=torch.float16)
    ha, hb = h_init.clone(), h_init.clone()
    cu = torch.tensor([0, TOK], device="cuda", dtype=torch.int32)
    sidx = torch.tensor([1], device="cuda", dtype=torch.int32)
    nacc = torch.tensor([4], device="cuda", dtype=torch.int32)
    slots = torch.zeros(TOK, device="cuda", dtype=torch.int32)
    cinta = torch.randn(16, 8, 8 * D + HV * D + 2 * HV, device="cuda", dtype=torch.float32)
    camino = torch.arange(0, 8, device="cuda", dtype=torch.int32)
    anc = torch.arange(-1, TOK - 1, device="cuda", dtype=torch.int32)
    k_old = kernel_head("gdn_arbol.cu", "gdn_arbol", [], warps=4)
    k_new = kernel_new("gdn_arbol.cu", "gdn_arbol", [], warps=4)
    a_old = [p(A_log), p(a), p(b), p(dtb), p(q), p(kv), p(v), i64(HV * D), i64(HV * D), i64(HV * D), p(oa), p(ha), i64(HV * D * D), p(cu), p(sidx), p(nacc), p(slots), p(cinta), p(camino), p(anc), f32(128.0 ** -0.5), i32(N)]
    a_new = [p(A_log), p(a), p(b), p(dtb), p(q), p(kv), p(v), i64(HV * D), i64(HV * D), i64(HV * D), p(ob), p(hb), i64(HV * D * D), p(cu), p(sidx), p(nacc), p(slots), p(cinta), p(camino), p(anc), f32(128.0 ** -0.5), i32(N)]
    k_old.lanzar((4, N * HV, 1), a_old)
    k_new.lanzar((4, N * HV, 1), a_new)
    torch.cuda.synchronize()
    exact = torch.equal(oa, ob) and torch.equal(ha, hb)
    t0 = medir_us(lambda: k_old.lanzar((4, N * HV, 1), a_old))
    t1 = medir_us(lambda: k_new.lanzar((4, N * HV, 1), a_new))
    return ("gdn_arbol (N=1,TOK=9,HV=24)", exact, t0, t1)


def main():
    pruebas = [
        lambda: bench_sk95(8192),
        lambda: bench_sk95(32768),
        lambda: bench_sk30(16384),
        lambda: bench_sk30(61440),
        bench_sk46,
        bench_gdn_arbol,
    ]
    print("@@TP pasos=verificar-ola4")
    print('@@TP fase=verificar-ola4 tope=180 detalle="Verificando 4 kernels Ola 4 en RTX 3090"')
    print(f"\n{'Kernel':<34} {'Exact':<6} {'Antes(us)':>10} {'Desp(us)':>10} {'Mejora':>9}")
    print("-" * 74)
    fallos = 0
    for i, fn in enumerate(pruebas, 1):
        nombre, exact, t0, t1 = fn()
        pct = (t0 - t1) / t0 * 100.0
        if not exact:
            fallos += 1
        print(f'@@TP hecho={i} total={len(pruebas)} unidad=casos detalle="{nombre}: {t0:.2f}->{t1:.2f}us ({pct:+.1f}%)"')
        print(f"{nombre:<34} {str(exact):<6} {t0:10.2f} {t1:10.2f} {pct:+8.1f}%")
    if fallos:
        print(f'@@TP resultado="MAL {fallos} casos no bit-exact"')
        sys.exit(1)
    print('@@TP resultado="ok 6/6 casos Ola 4 bit-exact"')


if __name__ == "__main__":
    main()
