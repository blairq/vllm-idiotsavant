#!/usr/bin/env python3
"""Verifica bit-exact y velocidad de Fusión #1: sk43bfr_had_router vs sk42bfr_had_q8 + sk43bfm_router."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

venv_cu13 = RAIZ / ".venv/lib/python3.12/site-packages/nvidia/cu13/bin"
os.environ["PATH"] = f"{venv_cu13}:{os.environ.get('PATH', '')}"

from vllm.idiotsavant.kernels.ptx_lab import Kernel
from vllm.idiotsavant.a8_q4 import empaquetar_signos_bits


def medir_us(fn, warmup=30, batch=150, reps=15) -> float:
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


def main():
    dev = "cuda"
    torch.empty(1, device=dev)
    print("@@TP pasos=compilar-f1,verificar-f1")
    print('@@TP fase=compilar-f1 tope=60 detalle="Compilando sk43bfr_had_router.cu en CUDA 13.5 sm_86"')
    k42 = Kernel("sk42bfr_had_q8.cu", "sk42bfr_had_q8", defs=["-DSIGNOS_BITS=1"], warps=8)
    k43 = Kernel("sk43bfm_router.cu", "sk43bfm_router", warps=8)
    kf = Kernel("sk43bfr_had_router.cu", "sk43bfr_had_router", warps=8)
    k42.cargar(); k43.cargar(); kf.cargar()
    print('@@TP hecho=1 total=1 unidad=kernel detalle="sk43bfr_had_router compilado OK"')

    # Verificar ptxas -v
    nvcc = str(venv_cu13 / "nvcc")
    res = subprocess.run(
        [nvcc, "-arch=sm_86", "-O3", "--use_fast_math", "--ptxas-options=-v", "-cubin",
         str(RAIZ / "vllm/idiotsavant/kernels/cuda/sk43bfr_had_router.cu"), "-o", "/tmp/sk43bfr.cubin"],
        capture_output=True, text=True
    )
    print("ptxas -v:\n" + res.stderr.strip())

    print('@@TP fase=verificar-f1 tope=120 detalle="Verificando bit-exact y velocidad M=1,2,4,8 en RTX 3090"')
    w = torch.randn(257, 2048, device=dev, dtype=torch.bfloat16).contiguous()
    sg = torch.where(torch.randint(0, 2, (2048,), device=dev) == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    gs = torch.tensor([0.75], device=dev, dtype=torch.float32)

    print(f"\n{'M':>3} | {'Exact':<5} | {'2 kernels (us)':>14} | {'Fusionado (us)':>14} | {'Ahorro (us)':>11} | {'Mejora':>8} | {'x40 capas':>10}")
    print("-" * 80)

    casos = [1, 2, 4, 6, 8]
    for idx, M in enumerate(casos, 1):
        x = torch.randn(M, 2048, device=dev, dtype=torch.bfloat16).contiguous()
        xr = torch.empty(M, 2048, device=dev, dtype=torch.bfloat16)
        q_a, q_b = torch.empty(M, 2048, device=dev, dtype=torch.int8), torch.empty(M, 2048, device=dev, dtype=torch.int8)
        e_a, e_b = torch.empty(M, device=dev, dtype=torch.float32), torch.empty(M, device=dev, dtype=torch.float32)

        def mk_router_bufs():
            return (
                torch.zeros(36 * 264, device=dev, dtype=torch.int32),
                torch.zeros(37, device=dev, dtype=torch.int32),
                torch.zeros(M, 9, device=dev, dtype=torch.int32),
                torch.zeros(M, 9, device=dev, dtype=torch.float32),
                torch.zeros(4192, device=dev, dtype=torch.int32),
                torch.zeros(272, device=dev, dtype=torch.int32),
                torch.zeros(1, device=dev, dtype=torch.int32),
            )

        ba = mk_router_bufs()
        bb = mk_router_bufs()

        def run_sep():
            k42.lanzar((M, 1), [x, sg_b, q_a, e_a, gs, xr, 2048])
            k43.lanzar((33, 1), [xr, 2048, w, ba[0], ba[1], ba[2], ba[3], ba[4], ba[5], ba[6], 4, M])

        def run_fus():
            kf.lanzar((33, 1), [x, 2048, sg_b, q_b, e_b, gs, w, bb[0], bb[1], bb[2], bb[3], bb[4], bb[5], bb[6], 4, M])

        run_sep()
        run_fus()
        torch.cuda.synchronize()

        npp_a = int(ba[6].item())
        npp_b = int(bb[6].item())
        exact = (
            torch.equal(q_a, q_b)
            and torch.equal(e_a, e_b)
            and torch.equal(ba[2], bb[2])
            and torch.equal(ba[3], bb[3])
            and npp_a == npp_b
            and torch.equal(ba[4][:npp_a], bb[4][:npp_b])
            and torch.equal(ba[5][:npp_a // 16], bb[5][:npp_b // 16])
        )
        if not exact:
            print(f"FALLO bit-exact en M={M}: q={torch.equal(q_a,q_b)} e={torch.equal(e_a,e_b)} ids={torch.equal(ba[2],bb[2])} w={torch.equal(ba[3],bb[3])} npp={npp_a}/{npp_b}")
            print('@@TP resultado="MAL bit-exact fallo"')
            sys.exit(1)

        t_sep = medir_us(run_sep)
        t_fus = medir_us(run_fus)
        ahorro = t_sep - t_fus
        pct = ahorro / t_sep * 100.0
        print(f'@@TP hecho={idx} total={len(casos)} unidad=casos detalle="M={M}: {t_sep:.2f}->{t_fus:.2f}us ({pct:+.1f}%)"')
        print(f"{M:>3} | {str(exact):<5} | {t_sep:14.2f} | {t_fus:14.2f} | {ahorro:+11.2f} | {pct:+7.1f}% | {-ahorro*40:+9.0f} us")

    print('@@TP resultado="ok Fusión #1 sk43bfr_had_router 4/4 bit-exact"')


if __name__ == "__main__":
    main()
