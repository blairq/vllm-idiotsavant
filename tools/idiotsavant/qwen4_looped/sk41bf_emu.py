"""Emulacion (numpy) de sk41bf_hc_compuerta: copia de sk41_emu.py para bf16.

Mismas cuentas y mismo orden que sk41_emu.py; cambia el tipo de z, xn, up y entrada.
numpy no tiene bf16: se guardan como uint16 con los bits del bf16. bf16 -> fp32 pone
esos bits arriba (exacto); fp32 -> bf16 redondea al par mas cercano, como
__float2bfloat16_rn.
"""

import numpy as np
from sk40_emu import F32, HC, HS, exp_det, fma32, rec_det, red_xor

RANGO = 256
_TROZO = 4


def a_f32(b):
    """bits bf16 (uint16) -> fp32."""
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(F32)


def a_bf16(x):
    """fp32 -> bits bf16 (uint16), al par mas cercano (sin NaN)."""
    u = np.asarray(x, F32).view(np.uint32)
    return ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)


def _fila(z, xn, up):
    filas = z.shape[0]
    q = a_f32(z[:, :RANGO]) * F32(0.25)
    a = (q * rec_det(F32(1) + exp_det(-q))).reshape(filas, 1, 32, 8)
    pesos = a_f32(up).reshape(1, HC * HS, 32, 8)
    acc = np.zeros((filas, HC * HS, 32), F32)
    for i in range(8):
        acc = fma32(pesos[..., i], a[..., i], acc)
    g = red_xor(acc, (16, 8, 4, 2, 1)).reshape(filas, HC, HS)
    comp = rec_det(F32(1) + exp_det(-g))
    x = a_f32(xn).reshape(filas, HC, HS)
    m = np.zeros((filas, HS), F32)
    for s in range(HC):
        m = fma32(comp[:, s], x[:, s], m)
    return a_bf16(m * F32(0.25))


def sk41bf_hc_compuerta(z, xn, up):
    """z [T, >= 256], xn [T, 8192], up [8192, 256], todos bits bf16 (uint16).
    Devuelve entrada [T, 2048] en bits bf16."""
    partes = [
        _fila(z[i : i + _TROZO], xn[i : i + _TROZO], up)
        for i in range(0, z.shape[0], _TROZO)
    ]
    return np.concatenate(partes) if partes else np.zeros((0, HS), np.uint16)
