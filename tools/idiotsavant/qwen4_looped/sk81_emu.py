"""Emulacion (numpy) de SK-81: la lectura de la HC con entrada entera (receta w8a8h16
del estudio HC int8) de T filas, cada fila por separado. Es la especificacion del kernel
(vllm/idiotsavant/kernels/cuda/sk81_hc_lectura_a8_filas.cu; antes, hasta el 2026-12-07,
tambien de SK-80, la version de 1 fila ya borrada): las partes enteras son exactas y
las flotantes son operaciones IEEE fp32 al par en el orden del kernel, asi que se
compara bit a bit.

    ho, xn  = la norma de SK-55 / SK-40bbf (flotante: rsqrt), bits bf16
    por stream s (4 escalas por token):
      xq_s, ex_s = SK-42bf sobre xn_s con los signos sg_d[2048 s : 2048 (s + 1)]
                   (punto fijo, Hadamard 2048 entera, int8 al mas cercano;
                   ex_s = umax * C * 2^(E - 145), C = 1 / (127 sqrt(2048)))
      acc_s[c]   = sum_k qd[c, 2048 s + k] * xq_s[k]                      (int32)
    z[c]  = bf16((((f(acc_0) ex_0 + f(acc_1) ex_1) + f(acc_2) ex_2) + f(acc_3) ex_3) sd[c])
            f = int32 -> fp32 al par; cada termino un producto fp32
    a     = silu(z / 4) de SK-41bf (flotante)                             [256]
    aq, ea = int16 por token de H256 (sg_u . a) / 16, entera:
            punto fijo relativo al mayor exponente Ea de los 256 a (mantisa de 24 bits
            corrida a la derecha Ea - e + 2 lugares, al mas cercano con el medio lejos del
            cero: |v| < 2^22), Hadamard 256 entera (|u| < 2^30), umax = max(max|u|, 1),
            aq = redondeo de 32767 |u| / umax (piso de (65534 |u| + umax) / (2 umax)),
            ea = (f(umax) * C16) * 2^(Ea - 148), C16 = fp32(1 / (16 * 32767)), Ea >= 64
    acc[r] = sum_k qu[r, k] * aq[k]                (int32: 256 * 32767 * 127 < 2^31)
    lg[r] = (f(acc[r]) * ea) * su[r];  comp = 1 / (1 + exp(-lg)) (la de SK-41bf)
    ent   = bf16(0.25 * sum_s comp[s] xn[s]) (cadena de fma por s, como SK-54)

Con ``rep`` la entrada h es una sola fila [2048] repetida en los 4 streams (el
``repeat`` de la primera lectura del modelo, adentro): ho sale con las 4 copias.
"""

import numpy as np
import sk42bf_emu as e42
from sk40_emu import F32, HC, HS, exp_det, fma32, rec_det
from sk40bbf_emu import sk40bbf_hc_norma_at
from sk41bf_emu import a_bf16, a_f32

RANGO = 256
C16 = F32(1.0 / (16 * 32767))
EA_MIN = 64


def xq_por_stream(xn, sg_d):
    """(xq int8 [T, 4, 2048], ex fp32 [T, 4]) de xn bits bf16 [T, 8192]."""
    T = xn.shape[0]
    xs = xn.reshape(T * HC, HS)
    sg = np.tile(np.asarray(sg_d).reshape(HC, HS), (T, 1))
    v, E = e42.punto_fijo(xs, sg)
    u = e42.fwht(v)
    q, umax = e42.cuantizar(u)
    ex = (umax.astype(F32) * e42.C) * e42.potencia(E)
    return q.reshape(T, HC, HS), ex.reshape(T, HC)


def z_de(acc, ex, sd):
    """z bits bf16 [T, C] de los acumuladores int [T, 4, C] y las escalas."""
    t = [acc[:, s].astype(F32) * ex[:, s, None] for s in range(HC)]
    zc = ((t[0] + t[1]) + t[2]) + t[3]
    return a_bf16(zc * np.asarray(sd, F32))


def a_int16(a, sg_u):
    """(aq int16 [T, 256], ea fp32 [T]) de a fp32 [T, 256]: la parte entera de la fase B."""
    b = np.ascontiguousarray(a, F32).view(np.uint32).astype(np.int64)
    e = np.minimum((b >> 23) & 255, 254)
    mag = (((e + 255) >> 8) << 23) | (b & 0x7FFFFF)
    ee = np.maximum(e, 1)
    Ea = np.maximum(ee.max(-1), EA_MIN)
    k = np.minimum(Ea[:, None] - ee + 2, 31)
    m = (mag + (np.int64(1) << (k - 1))) >> k
    neg = (b >> 31) ^ (np.asarray(sg_u, np.int64) < 0)
    v = np.where(neg != 0, -m, m)
    assert np.abs(v).max(initial=0) <= 2**22
    u = e42.fwht(v)
    assert np.abs(u).max(initial=0) < 2**30
    au = np.abs(u)
    umax = np.maximum(au.max(-1, keepdims=True), 1)
    resto = 65534 * au + umax
    q = np.zeros_like(au)
    for bit in range(14, -1, -1):
        d = umax << (bit + 1)
        cabe = (resto >= d).astype(np.int64)
        resto = resto - cabe * d
        q = q | (cabe << bit)
    q = np.where(u < 0, -q, q).astype(np.int16)
    pot = ((Ea - 148 + 127) << 23).astype(np.uint32).view(F32)
    ea = (umax[:, 0].astype(F32) * C16) * pot
    return q, ea


def sk81(h, y, iny, w, qd, sd, qu, su, sg_d, sg_u, eps, C, rep=False):
    """h [T, 8192] (o [T, 2048] con rep), y [T, 2048], iny [T, 4], w [8192] bits bf16;
    qd int8 [>= C, 8192], sd fp32, qu int8 [8192, 256], su fp32 [8192], sg_d int8
    [8192], sg_u int8 [256]. Devuelve (ho, xn, entrada, z) en bits bf16 y lo intermedio
    (xq, ex, aq, ea)."""
    if rep:
        h = np.tile(h, (1, HC))
    ho, xn = sk40bbf_hc_norma_at(h, y, iny, w, eps)
    T = h.shape[0]
    xq, ex = xq_por_stream(xn, sg_d)
    q = np.asarray(qd[:C], np.int64).reshape(C, HC, HS)
    acc = np.einsum("tsk,csk->tsc", xq.astype(np.int64), q)
    assert np.abs(acc).max(initial=0) < 2**31
    z = z_de(acc, ex, sd[:C])
    v = a_f32(z[:, :RANGO]) * F32(0.25)
    a = v * rec_det(F32(1) + exp_det(-v))
    aq, ea = a_int16(a, sg_u)
    accu = aq.astype(np.int64) @ np.asarray(qu, np.int64).T
    lg = (accu.astype(F32) * ea[:, None]) * np.asarray(su, F32)
    comp = rec_det(F32(1) + exp_det(-lg)).reshape(T, HC, HS)
    x = a_f32(xn).reshape(T, HC, HS)
    m = np.zeros((T, HS), F32)
    for s in range(HC):
        m = fma32(comp[:, s], x[:, s], m)
    return ho, xn, a_bf16(m * F32(0.25)), z, (xq, ex, aq, ea)


def lectura(h, y, iny, w, pesos, eps, rep=False):
    """(ho, xn, entrada, z) con pesos = hc_int8_q4.convertir(...) en numpy mas sg_d y
    sg_u, como sk53_emu.lectura."""
    C = 260 if pesos["qd"].shape[0] >= 260 else RANGO
    ho, xn, ent, z, _ = sk81(h, y, iny, w, pesos["qd"], pesos["sd"], pesos["qu"],
                             pesos["su"], pesos["sg_d"], pesos["sg_u"], eps, C, rep)
    return ho, xn, ent, z


__all__ = ["a_int16", "lectura", "sk81", "xq_por_stream", "z_de"]
