"""Emulacion de SK-95 (vllm/idiotsavant/kernels/cuda/sk95_qsa_topk.cu), paso por paso.

Por fila, con n = min(max(largo, 0), columnas):

* n <= k: 0, 1, ..., n-1 y -1 hasta k.
* n > k: clave de 32 bits de cada valor (``clave``: el orden de float32 en enteros, -0.0
  como +0.0, NaN arriba de todo); tres pasadas de conteo por cubeta (bits 31-21, 20-10,
  9-0) dan U, la clave del k-esimo, y r, cuantos iguales a U entran; salen, en orden de
  indice, los de clave > U y los primeros r de clave = U.

Es lo mismo que ``topk_estable`` (ops/qsa.py: sort estable descendente, empate por
indice menor, elegidos en orden creciente): la prueba de CPU lo compara.
"""

import numpy as np

PASADAS = ((21, 0x7FF), (10, 0x7FF), (0, 0x3FF))


def clave(valores: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(valores, dtype=np.float32).view(np.uint32).copy()
    b[b == 0x80000000] = 0
    nan = (b & 0x7FFFFFFF) > 0x7F800000
    neg = (b & 0x80000000) != 0
    u = np.where(neg, ~b, b | np.uint32(0x80000000)).astype(np.uint32)
    u[nan] = 0xFFFFFFFF
    return u


def umbral(claves: np.ndarray, k: int) -> tuple[int, int]:
    """(U, r) por las tres pasadas de conteo, como el kernel."""
    prefijo, mascara, resta = 0, 0, k
    for corr, m in PASADAS:
        vivos = claves[(claves & np.uint32(mascara)) == np.uint32(prefijo)]
        hist = np.bincount(((vivos >> np.uint32(corr)) & np.uint32(m)).astype(np.int64),
                           minlength=m + 1)
        encima = 0
        for c in range(m, -1, -1):
            if encima + hist[c] >= resta:
                break
            encima += hist[c]
        prefijo |= c << corr
        mascara |= m << corr
        resta -= encima
    return prefijo, resta


def fila(valores: np.ndarray, largo: int, k: int) -> np.ndarray:
    n = min(max(int(largo), 0), len(valores))
    out = np.full(k, -1, dtype=np.int32)
    if n <= k:
        out[:n] = np.arange(n, dtype=np.int32)
        return out
    claves = clave(valores[:n])
    u, r = umbral(claves, k)
    iguales = np.flatnonzero(claves == np.uint32(u))[:r]
    elegidos = np.union1d(np.flatnonzero(claves > np.uint32(u)), iguales)
    assert len(elegidos) == k, (len(elegidos), k)
    out[:] = elegidos
    return out


def seleccion(logits: np.ndarray, largos: np.ndarray, k: int) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    return np.stack([fila(logits[i], largos[i], k) for i in range(len(largos))])
