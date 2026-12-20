#!/usr/bin/env python3
"""Verifica bit-exact y velocidad de Fusión #2: sk100_arbol_copia_cuenta vs sk100 + 1/2x sk102_arbol_cuenta."""
from __future__ import annotations

import ctypes
import os
import pathlib
import sys
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

venv_cu13 = RAIZ / ".venv/lib/python3.12/site-packages/nvidia/cu13/bin"
os.environ["PATH"] = f"{venv_cu13}:{os.environ.get('PATH', '')}"

from vllm.idiotsavant.kernels.ptx_lab import Kernel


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


def main():
    dev = "cuda"
    torch.empty(1, device=dev)
    print("@@TP pasos=verificar-f2")
    print('@@TP fase=verificar-f2 tope=120 detalle="Verificando Fusión #2 sk100_arbol_copia_cuenta en RTX 3090"')

    k100 = Kernel("sk100_arbol_copia.cu", "sk100_arbol_copia", warps=8)
    k100c = Kernel("sk100_arbol_copia.cu", "sk100_arbol_copia_cuenta", warps=8)
    k102c = Kernel("sk102_arbol_aplicar.cu", "sk102_arbol_cuenta", warps=1)

    R, Z, T, K, NB, S = 4, 60, 12, 7, 4, 8
    buf_a = torch.randint(0, 255, (Z, 64 * 1024), device=dev, dtype=torch.uint8)
    buf_b = buf_a.clone()
    sm = torch.arange(R * T, device=dev, dtype=torch.int64) + 16
    tabla_a = torch.zeros((Z, 7), device=dev, dtype=torch.int64)
    tabla_b = torch.zeros((Z, 7), device=dev, dtype=torch.int64)
    for z in range(Z):
        tabla_a[z] = torch.tensor([buf_a[z].data_ptr(), sm.data_ptr(), 16 * 1024, 0, 1024, 16, 1024], device=dev, dtype=torch.int64)
        tabla_b[z] = torch.tensor([buf_b[z].data_ptr(), sm.data_ptr(), 16 * 1024, 0, 1024, 16, 1024], device=dev, dtype=torch.int64)

    hay = torch.tensor([1, 0, 1, 1], device=dev, dtype=torch.uint8)
    L = torch.tensor([9, 8, 10, 9], device=dev, dtype=torch.int64)
    d = torch.tensor([3, 4, 2, 5], device=dev, dtype=torch.int64)
    idx = torch.arange(R, device=dev, dtype=torch.int32)
    forma = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int32)
    banda = torch.randint(0, NB, (R, 2 * K), device=dev, dtype=torch.int32)
    hojas = torch.tensor([[2, -1], [3, 5], [1, 4], [4, -1], [0, -1], [1, -1], [2, 5], [-1, -1]], device=dev, dtype=torch.int32)
    num = torch.tensor([4, 5, 3, 6], device=dev, dtype=torch.int32)

    ncnt = 4 * K * NB + 2 * S + 3

    for idx_caso, con_cal in enumerate((False, True), 1):
        cam_a, cam_b = torch.zeros((R, 8), device=dev, dtype=torch.int32), torch.zeros((R, 8), device=dev, dtype=torch.int32)
        ven_a, ven_b = torch.zeros((R, 9), device=dev, dtype=torch.int32), torch.zeros((R, 9), device=dev, dtype=torch.int32)
        cnt_a, cnt_b = torch.zeros(2, device=dev, dtype=torch.int64), torch.zeros(2, device=dev, dtype=torch.int64)
        cf_a, cf_b = torch.zeros(ncnt, device=dev, dtype=torch.int64), torch.zeros(ncnt, device=dev, dtype=torch.int64)
        cc_a, cc_b = torch.zeros(ncnt, device=dev, dtype=torch.int64), torch.zeros(ncnt, device=dev, dtype=torch.int64)

        def run_sep():
            k100.lanzar((Z + 1, R), [tabla_a, Z, hay, L, d, T, idx, cam_a, ven_a, cnt_a])
            k102c.lanzar(((R + 31) // 32, 1), [forma, idx, R, banda, hojas, num, hay, d, K, NB, S, cf_a])
            if con_cal:
                k102c.lanzar(((R + 31) // 32, 1), [forma, idx, R, banda, hojas, num, hay, d, K, NB, S, cc_a])

        def run_fus():
            k100c.lanzar((Z + 1, R), [
                tabla_b, Z, hay, L, d, T, idx, cam_b, ven_b, cnt_b,
                forma, banda, hojas, num, K, NB, S, cf_b,
                cc_b if con_cal else ctypes.c_void_p(0),
            ])

        run_sep(); run_fus()
        torch.cuda.synchronize()
        exact = (
            torch.equal(buf_a, buf_b)
            and torch.equal(cam_a, cam_b)
            and torch.equal(ven_a, ven_b)
            and torch.equal(cnt_a, cnt_b)
            and torch.equal(cf_a, cf_b)
            and (not con_cal or torch.equal(cc_a, cc_b))
        )
        if not exact:
            print(f"FALLO bit-exact con_cal={con_cal}")
            print('@@TP resultado="MAL bit-exact fallo"')
            sys.exit(1)

        t_sep = medir_us(run_sep)
        t_fus = medir_us(run_fus)
        pct = (t_sep - t_fus) / t_sep * 100.0
        etq = "3->1 (con cal)" if con_cal else "2->1 (sin cal)"
        print(f'@@TP hecho={idx_caso} total=2 unidad=casos detalle="{etq}: {t_sep:.2f}->{t_fus:.2f}us ({pct:+.1f}%)"')
        print(f"{etq:<18} | Exact={exact} | Sep={t_sep:6.2f} us | Fus={t_fus:6.2f} us | Ahorro={t_sep-t_fus:+6.2f} us ({pct:+5.1f}%)")

    print('@@TP resultado="ok Fusión #2 sk100_arbol_copia_cuenta 2/2 bit-exact"')


if __name__ == "__main__":
    main()
