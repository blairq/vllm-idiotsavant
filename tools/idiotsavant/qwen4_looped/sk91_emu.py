# SPDX-License-Identifier: Apache-2.0
"""Especificacion de SK-91 (vllm/idiotsavant/kernels/cuda/sk91_orden.cu): el orden por
experto del MoE del Qwen4 con mas de 16 filas, lo que hoy arma ``moe_align_block_size``
(atomicAdd: el orden dentro de cada experto cambia de una pasada a otra), pero
determinista: dentro de cada experto, los indices planos en orden creciente.

Entrada: ``ids8`` [T][8] los 8 expertos de cada fila (0..255, los de ``fused_topk``) y
``B`` (el bloque de Marlin: 16, 32, 48 o 64). El experto compartido (256) va en el
slot 8 de todas las filas y no viene en la entrada. Un id fuera de 0..255 no se
cuenta ni se ubica (como ``moe_align_block_size`` con
``ignore_invalid_experts=True``).

Salida (el formato de SK-43bf y de moe_align_block_size con 257 expertos):

    sorted_ids [npp]      indices planos t*9 + k; experto por experto (0..256), cada
                          tramo en orden creciente y rellenado hasta multiplo de B con
                          el centinela 9*T
    expert_ids [npp / B]  el experto de cada bloque
    npp                   filas con relleno

Solo enteros.
"""

from __future__ import annotations

import numpy as np

EXPERTOS, TOPK, SLOTS = 256, 8, 9


def capacidad(T: int, b: int) -> tuple[int, int]:
    """(largo de sorted_ids, de expert_ids) que alcanza para cualquier ruteo."""
    orden = T * SLOTS + (EXPERTOS + 1) * (b - 1)
    return orden, -(-orden // b)


def sk91(ids8: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray, int]:
    ids8 = np.asarray(ids8, np.int64)
    T = ids8.shape[0]
    centinela = T * SLOTS
    plano = (np.arange(T)[:, None] * SLOTS + np.arange(TOPK)[None, :]).reshape(-1)
    expertos = ids8.reshape(-1)
    orden: list[int] = []
    eids: list[int] = []
    for e in range(EXPERTOS + 1):
        mios = (plano[expertos == e] if e < EXPERTOS
                else np.arange(T) * SLOTS + TOPK)        # ya en orden creciente
        if not mios.size:
            continue
        nb = -(-mios.size // b)
        orden += mios.tolist() + [centinela] * (nb * b - mios.size)
        eids += [e] * nb
    return np.array(orden, np.int32), np.array(eids, np.int32), len(orden)
