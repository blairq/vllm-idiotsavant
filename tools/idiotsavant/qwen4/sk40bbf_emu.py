"""Emulacion (numpy) de sk40bbf_hc_norma_at: copia de la parte sk40b de sk40_emu.py
para bf16.

Mismas cuentas y mismo orden que sk40b_hc_norma_at en sk40_emu.py (ver su cabecera);
cambia el tipo de h, y, iny, w, ho y xn: bf16 en vez de fp16. numpy no tiene bf16: se
guardan como uint16 con los bits del bf16 (a_f32 / a_bf16 de sk41bf_emu.py).

    o      = y
    g[s]   = 2 * sigmoide(iny[s] / 4)
    ho     = bf16(h + o * g[s])             por stream s, canal c
    xn     = bf16(ho * rs[s] * (1 + w))     rs[s] = 1 / sqrt(media_c(ho^2) + eps)
"""

import numpy as np
from sk40_emu import F32, HC, HS, exp_det, fma32, red_xor, rec_det, rsq_det
from sk41bf_emu import a_bf16, a_f32


def sk40bbf_hc_norma_at(h, y, iny, w, eps):
    """h [T, 8192], y [T, 2048], iny [T, 4], w [8192], todos bits bf16 (uint16).
    Con y = 0 no hay escritura pendiente. Devuelve (ho, xn) [T, 8192] en bits bf16."""
    filas = h.shape[0]
    o = a_f32(y)
    q = a_f32(iny) * F32(0.25)
    r = rec_det(F32(1) + exp_det(-q))
    g = r + r
    hf = a_f32(h).reshape(filas, HC, HS)
    ho = a_bf16(fma32(o[:, None, :], g[:, :, None], hf))
    v = a_f32(ho)
    hilos = v.reshape(filas, HC, 8, 32, 8)
    ss = np.zeros(hilos.shape[:-1], F32)
    for j in range(8):
        ss = fma32(hilos[..., j], hilos[..., j], ss)
    ss = red_xor(red_xor(ss, (16, 8, 4, 2, 1)), (4, 2, 1))
    rs = rsq_det(ss * F32(1 / HS) + F32(eps))
    t = v * rs[:, :, None]
    xn = a_bf16(fma32(t, a_f32(w).reshape(HC, HS), t))
    return ho.reshape(filas, HC * HS), xn.reshape(filas, HC * HS)
