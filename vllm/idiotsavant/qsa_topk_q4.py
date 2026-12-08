# SPDX-License-Identifier: Apache-2.0
"""Qwen4: la seleccion de bloques del indexador QSA por SK-95 (kernels/cuda/sk95_qsa_topk.cu).

Lo mismo que ``topk_estable`` de ops/qsa.py (los k mayores de las primeras ``largos[f]``
columnas, empate por indice menor, en orden creciente, -1 al final; con ``largo <= k``,
0..largo-1) bit a bit, sin ordenar la fila: umbral por conteo entero y salida en orden
de indice. La emulacion es tools/idiotsavant/qwen4_looped/sk95_emu.py.
"""

from __future__ import annotations

import torch

HILOS = 512

_k: dict = {}


def _kernel():
    clave = torch.cuda.current_device()
    if clave not in _k:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk95_qsa_topk.cu", "sk95_qsa_topk", warps=HILOS // 32)
        k.cargar()
        _k[clave] = k
    return _k[clave]


def cargar() -> None:
    """Carga el kernel en la placa actual (antes de grabar un grafo)."""
    _kernel()


def topk(logits: torch.Tensor, largos: torch.Tensor, k: int,
         out: torch.Tensor) -> None:
    """``out[f]`` (k entradas) con la seleccion de la fila ``f``; filas = out.shape[0]."""
    filas = out.shape[0]
    if (logits.dtype != torch.float32 or largos.dtype != torch.int32
            or out.dtype != torch.int32):
        raise ValueError(f"SK-95: tipos {logits.dtype} {largos.dtype} {out.dtype}, se "
                         "esperan float32, int32 e int32")
    if logits.dim() != 2 or out.dim() != 2 or out.shape[1] < k or k < 1:
        raise ValueError(f"SK-95: formas {tuple(logits.shape)} {tuple(out.shape)} k {k}")
    if logits.shape[0] < filas or largos.numel() < filas:
        raise ValueError("SK-95: menos filas de logits o largos que de salida")
    if logits.stride(1) != 1 or out.stride(1) != 1 or not largos.is_contiguous():
        raise ValueError("SK-95: columnas no contiguas")
    if not (logits.is_cuda and largos.is_cuda and out.is_cuda):
        raise ValueError("SK-95: los tensores van en la placa")
    if not filas:
        return
    _kernel().lanzar((filas, 1), [logits, largos, out, logits.shape[1],
                                  logits.stride(0), out.stride(0), k])
