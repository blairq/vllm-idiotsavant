"""Emulacion de SK-90 (la busqueda de la tabla PLE en int4g32, sk90_ple_i4.cu).

Ids: los de ``sk51_emu`` (misma cuenta entera); con ``padre`` (arbol), los n-gramas por
el camino. Filas: 72 B (DECISIONES fila 32): nibbles en complemento a 2 con el bajo =
valor par, m_0..m_3 u8, S' = 16 S / 255 en fp16, 2 B de relleno; la salida es
int8 = (v m_g + 8) >> 4 y S' tal cual (bits). ``empaquetar`` arma filas desde lo que
guarda ``int4g32_partes`` del simulador (estudio_ple, variante int4g32m).
"""

from __future__ import annotations

import numpy as np
import sk51_emu

BYTES_FILA = 72
ESC_NAN = 0x7E00


def empaquetar(q, m, sp_bits) -> np.ndarray:
    """q int8 [n, 128] en -8..7, m u8 [n, 4], S' bits fp16 [n] -> uint8 [n, 72]."""
    q = np.asarray(q, np.int8).astype(np.uint8) & 0xF
    n = q.shape[0]
    fila = np.zeros((n, BYTES_FILA), np.uint8)
    fila[:, :64] = q[:, 0::2] | (q[:, 1::2] << 4)
    fila[:, 64:68] = np.asarray(m, np.uint8)
    sp = np.asarray(sp_bits, np.uint16)
    fila[:, 68] = sp & 0xFF
    fila[:, 69] = sp >> 8
    return fila


def desempaquetar(filas) -> tuple[np.ndarray, np.ndarray]:
    """filas uint8 [..., 72] -> (int8 [..., 128], S' bits uint16 [...])."""
    f = np.asarray(filas, np.uint8)
    lo = (f[..., :64] & 0xF).astype(np.int16)
    hi = (f[..., :64] >> 4).astype(np.int16)
    v = np.empty(f.shape[:-1] + (128,), np.int16)
    v[..., 0::2] = np.where(lo > 7, lo - 16, lo)
    v[..., 1::2] = np.where(hi > 7, hi - 16, hi)
    m = np.repeat(f[..., 64:68].astype(np.int32), 32, axis=-1)
    q8 = ((v.astype(np.int32) * m + 8) >> 4).astype(np.int8)
    sp = f[..., 68].astype(np.uint16) | (f[..., 69].astype(np.uint16) << 8)
    return q8, sp


def contexto_padre(ids, qsl, ctx, padre):
    """(t0, a1, a2) por fila con el camino por ``padre`` (fila dentro del pedido)."""
    ids = np.asarray(ids, np.int64).reshape(-1)
    qsl = np.asarray(qsl, np.int64)
    ctx = np.asarray(ctx, np.int64).reshape(-1, 2)
    padre = np.asarray(padre, np.int64)
    R = len(qsl) - 1
    t = np.arange(len(ids))
    r = np.clip(np.searchsorted(qsl, t, side="right") - 1, 0, R - 1)
    q0 = qsl[r]
    p1 = padre[t]
    p2 = np.where(p1 >= 0, padre[np.clip(q0 + p1, 0, len(ids) - 1)], -1)
    a1 = np.where(p1 >= 0, ids[np.clip(q0 + p1, 0, len(ids) - 1)], ctx[r, 1])
    a2 = np.where(p1 < 0, ctx[r, 0],
                  np.where(p2 >= 0, ids[np.clip(q0 + p2, 0, len(ids) - 1)], ctx[r, 1]))
    return ids, a1, a2


def ids_emu(K: sk51_emu.Constantes, ids, qsl, ctx, padre=None) -> np.ndarray:
    """Ids [T, 16] int64 de SK-90 (sin ``padre``, los de SK-51)."""
    if padre is None:
        return sk51_emu.ids_emu(K, ids, qsl, ctx)
    U64 = np.uint64
    t0, a1, a2 = contexto_padre(ids, qsl, ctx, padre)
    s2 = np.where(a1 == K.eos, K.eos, a2)
    with np.errstate(over="ignore"):
        x2 = (t0.astype(U64) * U64(K.mult[0])) ^ (a1.astype(U64) * U64(K.mult[1]))
        x3 = x2 ^ (s2.astype(U64) * U64(K.mult[2]))
    out = np.empty((len(t0), 2 * K.hpn), np.int64)
    for h in range(2 * K.hpn):
        x = x2 if h < K.hpn else x3
        out[:, h] = (sk51_emu.mod_piso(x, K.primos[h], K.mb[h])
                     + U64(K.desp[h])).astype(np.int64)
    return out


def fila_sintetica(filas) -> np.ndarray:
    """72 B por fila calculados de su numero (los de sk51_emu recortados, relleno 0)."""
    f = sk51_emu.fila_sintetica(filas)[..., :BYTES_FILA].copy()
    f[..., 70:] = 0
    return f


def salida_emu(ids_th: np.ndarray, tabla, inicio: int, fin: int,
               formatos: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(int8 [T, 16, 128], S' bits [T, 16]) de SK-90 en un rango."""
    propia = (ids_th >= inicio) & (ids_th < fin)
    fila = np.where(propia, ids_th - inicio, 0)
    f = tabla(fila) if callable(tabla) else np.asarray(tabla)[fila]
    q8, sp = desempaquetar(f)
    q8[~propia] = 0
    sp[~propia] = 0
    fmt = (int(formatos) >> (2 * np.arange(ids_th.shape[1]))) & 3
    q8[:, fmt != 0] = 0
    sp[:, fmt != 0] = ESC_NAN
    return q8, sp
