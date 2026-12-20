#!/usr/bin/env python3
"""Verifica bit-exact y velocidad de Fusión #3: sk46_qsa_partes_sig vs sk46_qsa_partes + sk61bf_sig_had_q8."""
from __future__ import annotations

import ctypes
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
from vllm.idiotsavant import qsa_kv_int8_q4 as qsa
from vllm.idiotsavant.a8_q4 import empaquetar_signos_bits


def medir_us(fn, warmup=20, batch=80, reps=15) -> float:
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
    print("@@TP pasos=compilar-f3,verificar-f3")
    print('@@TP fase=compilar-f3 tope=60 detalle="Compilando sk46_qsa_partes_sig (-DCON_SIG=1) en CUDA 13.5 sm_86"')

    k46 = Kernel("sk46_qsa_partes.cu", "sk46_qsa_partes", warps=4)
    k46s = Kernel("sk46_qsa_partes.cu", "sk46_qsa_partes_sig", defs=["-DCON_SIG=1"], warps=4)
    k61 = Kernel("sk61bf_sig_had_q8.cu", "sk61bf_sig_had_q8", defs=["-DSIGNOS_BITS=1"], warps=8)
    k46.cargar(); k46s.cargar(); k61.cargar()
    print('@@TP hecho=1 total=1 unidad=kernel detalle="sk46_qsa_partes_sig compilado OK"')

    nvcc = str(venv_cu13 / "nvcc")
    res = subprocess.run(
        [nvcc, "-arch=sm_86", "-O3", "--use_fast_math", "-DCON_SIG=1", "--ptxas-options=-v", "-cubin",
         str(RAIZ / "vllm/idiotsavant/kernels/cuda/sk46_qsa_partes.cu"), "-o", "/tmp/sk46s.cubin"],
        capture_output=True, text=True
    )
    print("ptxas -v:\n" + res.stderr.strip())

    print('@@TP fase=verificar-f3 tope=120 detalle="Verificando bit-exact y velocidad T=1,2,4,8 en RTX 3090"')
    print(f"\n{'T':>3} | {'P':>2} | {'Exact':<5} | {'Sep (us)':>10} | {'Fus (us)':>10} | {'Ahorro':>9} | {'Mejora':>8} | {'x10 capas':>10}")
    print("-" * 76)

    S, BS, NB = 2048, 16, 130
    MBS, _ = qsa.magias(BS)
    BLK = BS * 256 * 2 + BS * 4
    pool = torch.randint(-127, 127, (NB, BLK), device=dev, dtype=torch.int8).contiguous()
    bt = torch.arange(NB, device=dev, dtype=torch.int32).unsqueeze(0).contiguous()
    sg = torch.where(torch.randint(0, 2, (2048,), device=dev) == 0, -1, 1).to(torch.int32)
    sg_b = empaquetar_signos_bits(sg)
    gs = torch.tensor([0.75], device=dev, dtype=torch.float32)

    casos = [1, 2, 4, 8]
    for ci, T in enumerate(casos, 1):
        TP, P = qsa.elegir_piezas(T, 82)
        q8 = torch.randint(-127, 127, (T, 8, 256), device=dev, dtype=torch.int8).contiguous()
        mqb = torch.full((T, 8), 1000, device=dev, dtype=torch.int32)
        idx = torch.full((T, 2051), -1, device=dev, dtype=torch.int32)
        idx[:, :S] = torch.arange(S, device=dev, dtype=torch.int32)
        t2r = torch.zeros(T, device=dev, dtype=torch.int32)
        gate = torch.randn(T, 2048, device=dev, dtype=torch.bfloat16).contiguous()

        out_a = torch.zeros(T, 8, 256, device=dev, dtype=torch.bfloat16)
        mx_a = torch.zeros(T, qsa.NT, 16, device=dev, dtype=torch.int32)
        acc_a = torch.zeros(T, 8 * 256 + 8, device=dev, dtype=torch.int64)
        cont_a = torch.zeros(T, device=dev, dtype=torch.int32)
        q_a = torch.zeros(T, 2048, device=dev, dtype=torch.int8)
        e_a = torch.zeros(T, device=dev, dtype=torch.float32)

        mx_b = torch.zeros_like(mx_a)
        acc_b = torch.zeros_like(acc_a)
        cont_b = torch.zeros_like(cont_a)
        q_b = torch.zeros_like(q_a)
        e_b = torch.zeros_like(e_a)

        smem = qsa.SHARED_LECTOR
        base_a = [q8, mqb, pool, idx, t2r, bt, out_a, mx_a, acc_a, cont_a,
                  BS, ctypes.c_uint32(MBS), BLK, NB, 1, NB, TP, P]
        base_b = [q8, mqb, pool, idx, t2r, bt, out_a, mx_b, acc_b, cont_b,
                  BS, ctypes.c_uint32(MBS), BLK, NB, 1, NB, TP, P]

        def run_sep():
            if P > 1:
                k46.lanzar((T, P), [*base_a, 0], shared=smem)
            k46.lanzar((T, P), [*base_a, 1], shared=smem)
            k61.lanzar((T, 1), [out_a, gate, sg_b, q_a, e_a, gs, 2048, 2048])

        def run_fus():
            if P > 1:
                k46.lanzar((T, P), [*base_b, 0], shared=smem)
            k46s.lanzar((T, P), [*base_b, 1, gate, sg_b, q_b, e_b, gs, 2048], shared=smem)

        run_sep()
        run_fus()
        torch.cuda.synchronize()
        exact = torch.equal(q_a, q_b) and torch.equal(e_a, e_b)
        if not exact:
            print(f"FALLO bit-exact T={T}: q={torch.equal(q_a, q_b)} e={torch.equal(e_a, e_b)}")
            print('@@TP resultado="MAL bit-exact fallo"')
            sys.exit(1)

        t_sep = medir_us(run_sep)
        t_fus = medir_us(run_fus)
        ah = t_sep - t_fus
        pct = ah / t_sep * 100.0
        print(f'@@TP hecho={ci} total={len(casos)} unidad=casos detalle="T={T}: {t_sep:.2f}->{t_fus:.2f}us ({pct:+.1f}%)"')
        print(f"{T:>3} | {P:>2} | {str(exact):<5} | {t_sep:10.2f} | {t_fus:10.2f} | {ah:+9.2f} | {pct:+7.1f}% | {-ah*10:+9.0f} us")

    print('@@TP resultado="ok Fusión #3 sk46_qsa_partes_sig 4/4 bit-exact"')


if __name__ == "__main__":
    main()
