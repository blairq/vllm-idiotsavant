# SPDX-License-Identifier: Apache-2.0
"""Tiempo de SK-41i (entero) contra SK-41bf (presupuesto de punto flotante), aislados.

Mismas formas que en el modelo: z [T, 272], xn [T, 8192], up [8192, 256] (bf16 o int16
+ exponente int8). Para que up no quede en la L2 (6 MB en la 3090; up son 4 MB) se
rota entre 8 copias de los pesos, como pasa capa a capa. Corre en la placa 1 si hay dos.

    PATH=/usr/local/cuda/bin:$PATH \
        .venv/bin/python benchmarks/kernels/benchmark_sk41i.py
"""

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import sk41i_emu as emu  # noqa: E402

from vllm.idiotsavant.kernels.ptx_lab import Kernel  # noqa: E402

COPIAS, VUELTAS, REPES = 8, 200, 5
# grilla (filas, 64) de los dos: la de SK-41bf desde 0003653931 (test_sk41bf.py)
BLOQUES = 64


def _t(a, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev)


def medir(kern, args_por_copia, filas):
    """us de placa por lanzamiento: VUELTAS lanzamientos (rotando las copias de up)
    capturados en un grafo CUDA, como en el decode, sin el costo de lanzar desde Python
    (igual que _us de tests/idiotsavant/test_hc_q4.py)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for a in args_por_copia:
            kern.lanzar((filas, BLOQUES), a)
    torch.cuda.current_stream().wait_stream(s)
    grafo = torch.cuda.CUDAGraph()
    with torch.cuda.graph(grafo):
        for i in range(VUELTAS):
            kern.lanzar((filas, BLOQUES), args_por_copia[i % COPIAS])
    grafo.replay()
    torch.cuda.synchronize()
    tiempos = []
    for _ in range(REPES):
        ini, fin = torch.cuda.Event(enable_timing=True), torch.cuda.Event(True)
        ini.record()
        grafo.replay()
        fin.record()
        fin.synchronize()
        tiempos.append(ini.elapsed_time(fin) * 1000 / VUELTAS)
    return float(np.median(tiempos))


def main():
    dev = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    torch.cuda.set_device(dev)
    kf = Kernel("sk41bf_hc_compuerta.cu", "sk41bf_hc_compuerta", warps=4)
    ki = Kernel("sk41i_hc_compuerta.cu", "sk41i_hc_compuerta", warps=4)
    print(f"{torch.cuda.get_device_name(dev)}, {COPIAS} copias de up, grafo CUDA, "
          "us por lanzamiento")
    for filas in (1, 9):
        z, xn, _ = emu._sinteticos(filas, 4100 + filas)
        tz, txn = _t(z.view(np.int16), dev), _t(xn.view(np.int16), dev)
        ent = torch.empty((filas, 2048), dtype=torch.int16, device=dev)
        af, ai = [], []
        for c in range(COPIAS):
            up = emu._sinteticos(1, 900 + c)[2]
            U, eu = emu.preparar_up(up)
            af.append([tz, txn, _t(up.view(np.int16), dev), ent, 272])
            ai.append([tz, txn, _t(U, dev), _t(eu, dev), ent, 272])
        tf, ti = medir(kf, af, filas), medir(ki, ai, filas)
        print(f"T={filas}: sk41bf {tf:7.2f}  sk41i {ti:7.2f}  "
              f"(entero / float {ti / tf:.2f})")


if __name__ == "__main__":
    main()
