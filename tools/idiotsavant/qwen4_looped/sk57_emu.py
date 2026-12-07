"""Emulacion de sk57_qsa_causal y sk58_qsa_prefill: la especificacion bit a bit.

Los dos son la atencion de sk46 (P = 1) en el prefill de la QSA de Qwen4 con la KV int8
(``VLLM_Q4_QSA_PREFILL_SK``); la cuenta de cada fila es la de ``sk45_emu`` (importada,
no copiada). Lo que cambia es que lista atiende cada fila y que filas toca cada kernel:

- sk57 (causal): las filas con 0 <= pos <= CAUSAL_MAX (2050) con la lista 0..pos (y
  las de pos < 0, relleno, con la lista vacia: ceros, como sk46). La 0..pos es la
  que da el indexador: con pos + 1 <= 2051 hay a lo sumo 512 grupos visibles, el top-k
  (persistent_topk, caso trivial ``seq_len <= TopK``) los devuelve todos y la expansion
  (``_expand_qsa_indices_kernel``) da los 4 tokens de cada grupo y la cola abierta:
  exactamente 0..pos (``seleccion_del_indexador``, que porta esas dos reglas). Como
  sk45 suma enteros y toma maximos, el orden de la lista no cambia un bit.
- sk58 (lista): las filas con pos > causal_max (todas con causal_max = -1) con la lista
  del indexador, como sk46.

Las filas que un kernel no toca quedan como estaban (``previo``).
"""

import importlib.util
import pathlib

import numpy as np

_AQUI = pathlib.Path(__file__).resolve().parent


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, _AQUI / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _cargar("sk45_emu")
CAUSAL_MAX = R.NIDX - 1
RATIO = 4
BLOQUES_TOPK = 512


def seleccion_del_indexador(pos: int, seq_len: int) -> np.ndarray:
    """Los 2051 indices que el indexador da a una fila con grupos visibles <= 512.

    Top-k trivial de persistent_topk (``row_output[i] = i < seq_len ? i : -1``, con
    seq_len = grupos visibles) y la expansion de ``_expand_qsa_indices_kernel``.
    """
    visibles = min((pos + 1) // RATIO, seq_len // RATIO)
    if visibles > BLOQUES_TOPK:
        raise ValueError("con mas de 512 grupos visibles el top-k elige de verdad")
    bloques = np.where(np.arange(BLOQUES_TOPK) < visibles, np.arange(BLOQUES_TOPK), -1)
    cols = np.arange(R.NIDX)
    completos = min(visibles, BLOQUES_TOPK)
    expandidos = completos * RATIO
    cola_ini = ((pos + 1) // RATIO) * RATIO
    cola = (pos + 1) - cola_ini
    es_exp = cols < expandidos
    bloque = bloques[np.minimum(cols // RATIO, BLOQUES_TOPK - 1)]
    bloque = np.where(es_exp, bloque, -1)
    exp = bloque * RATIO + cols % RATIO
    desde = cols - expandidos
    es_cola = (cols >= expandidos) & (desde < cola) & (desde < RATIO - 1)
    tok = np.where(es_exp, exp, cola_ini + desde)
    valido = (es_exp | es_cola) & (tok >= 0) & (tok < seq_len)
    return np.where(valido, tok, -1).astype(np.int32)


def lista_causal(pos: int) -> np.ndarray:
    """0..pos y -1 hasta 2051 (pos <= CAUSAL_MAX)."""
    if not 0 <= pos <= CAUSAL_MAX:
        raise ValueError("pos fuera de [0, 2050]")
    return np.where(np.arange(R.NIDX) <= pos, np.arange(R.NIDX), -1).astype(np.int32)


def _fila(q8, mqb, pool, idx_fila, req, bt, bs, blk, nb):
    mbs = R.magia_bs(bs)
    val, base, off = R._direcciones(idx_fila, int(req), bt, bs, blk, nb, mbs)
    k, v, skf, svb = R._juntar(pool, val, base, off, bs)
    return R._atencion(q8, mqb.astype(np.int64), k, v, skf, svb, val)


def _previo(previo, t):
    return (np.zeros((t, R.G, R.QD), np.uint16) if previo is None
            else np.array(previo, np.uint16, copy=True))


def sk57_emu(q8, mqb, pool, pos, t2r, bt, bs, blk, nb=None, previo=None):
    """Bits bf16 [T, 8, 256] tras sk57: filas con 0 <= pos <= 2050, lista 0..pos; las
    de pos < 0 (relleno del lote) con la lista vacia, que da ceros."""
    pool = np.ascontiguousarray(pool).view(np.int8).reshape(-1)
    nb = pool.size // blk if nb is None else nb
    out = _previo(previo, q8.shape[0])
    for t in range(q8.shape[0]):
        p = int(pos[t])
        if p <= CAUSAL_MAX:
            lista = (lista_causal(p) if p >= 0
                     else np.full(R.NIDX, -1, np.int32))   # relleno: lista vacia
            out[t] = _fila(q8[t], mqb[t], pool, lista, t2r[t], bt, bs, blk, nb)
    return out


def sk58_emu(q8, mqb, pool, idx, t2r, bt, pos, bs, blk, causal_max, nb=None,
             previo=None):
    """Bits bf16 [T, 8, 256] tras sk58: filas con pos > causal_max, lista ``idx``."""
    pool = np.ascontiguousarray(pool).view(np.int8).reshape(-1)
    nb = pool.size // blk if nb is None else nb
    out = _previo(previo, q8.shape[0])
    for t in range(q8.shape[0]):
        if int(pos[t]) > causal_max:
            out[t] = _fila(q8[t], mqb[t], pool, idx[t], t2r[t], bt, bs, blk, nb)
    return out


def prefill_emu(q8, mqb, pool, idx, t2r, bt, pos, bs, blk, nb=None):
    """sk57 y despues sk58 con causal_max = 2050 (``atender_prefill``)."""
    out = sk57_emu(q8, mqb, pool, pos, t2r, bt, bs, blk, nb)
    return sk58_emu(q8, mqb, pool, idx, t2r, bt, pos, bs, blk, CAUSAL_MAX, nb, out)
