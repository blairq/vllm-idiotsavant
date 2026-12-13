"""Emulacion (numpy) de sk52bf_hc_norma_down: norma de la HC + GEMV down/inject.

La norma es la de SK-40bbf (sk40bbf_emu.py, mismas cuentas): ho y xn salen de ahi. La
GEMV, en el orden del kernel: el hilo i (256 por bloque) lleva k = s*2048 + 8i + j
(s = 0..3, j = 0..7); su parcial es la cadena de fma sobre (s, j) en ese orden desde 0,
con xn ya redondeada a bf16. Los 256 parciales se suman con mariposas xor
(16, 8, 4, 2, 1) en el warp y (4, 2, 1) entre los 8 warps; z = bf16(suma).
"""

import numpy as np
from sk40_emu import F32, HC, HS, fma32, red_xor
from sk40bbf_emu import sk40bbf_hc_norma_at
from sk41bf_emu import a_bf16, a_f32

COLUMNAS = 260


def sk52bf_hc_norma_down(h, y, iny, w, wd, eps):
    """h [T, 8192], y [T, 2048], iny [T, 4], w [8192], wd [>= 260, 8192], todos bits
    bf16 (uint16). Devuelve (ho, xn, z) en bits bf16; z [T, 260]."""
    ho, xn = sk40bbf_hc_norma_at(h, y, iny, w, eps)
    filas = h.shape[0]
    # [T, s, hilo, j] -> [T, hilo, s, j]: el orden de la cadena del hilo
    x = a_f32(xn).reshape(filas, HC, 256, 8).transpose(0, 2, 1, 3)
    x = x.reshape(filas, 256, 32)
    pw = a_f32(wd[:COLUMNAS]).reshape(COLUMNAS, HC, 256, 8)
    pw = pw.transpose(0, 2, 1, 3).reshape(COLUMNAS, 256, 32)
    acc = np.zeros((filas, COLUMNAS, 256), F32)
    for e in range(32):
        acc = fma32(pw[None, :, :, e], x[:, None, :, e], acc)
    v = red_xor(acc.reshape(filas, COLUMNAS, 8, 32), (16, 8, 4, 2, 1))
    z = red_xor(v, (4, 2, 1))
    return ho, xn, a_bf16(z)


def gemv_exacta(xn, wd):
    """z = wd[:260] @ xn en double, sin redondear: la referencia para medir el error."""
    return a_f32(xn).astype(np.float64) @ a_f32(wd[:COLUMNAS]).astype(np.float64).T


__all__ = ["COLUMNAS", "HS", "gemv_exacta", "sk52bf_hc_norma_down"]
