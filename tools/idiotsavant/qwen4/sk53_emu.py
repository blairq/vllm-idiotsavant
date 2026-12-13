"""Emulacion (numpy) de SK-53 + SK-54: la lectura de la HC con pesos int8 (w8fh).

Es la especificacion de los dos kernels (ver las cabeceras de
vllm/idiotsavant/kernels/cuda/sk53_hc_norma_down_i8.cu y sk54_hc_compuerta_i8.cu): cada
paso es una operacion IEEE fp32 con redondeo al mas cercano en el orden del kernel, asi
se comparan bit a bit. bf16 como uint16 (a_f32 / a_bf16 de sk41bf_emu.py).

SK-53, por stream s: la norma de SK-40bbf (ho, xn bit a bit), u = Hadamard 2048 de
sg . xn sin normalizar (etapas de mariposa (a, b) -> (a + b, a - b) con distancia
1, 2, .., 1024: la suma es conmutativa en IEEE, asi que el reparto de las etapas entre
registros, shfl y shared no cambia el resultado) y los parciales
p[s][c] = sum_k qd[c][s*2048 + k] u[s][k] con el arbol del kernel: cadena de 8 fma por
hilo (k = 8i..8i+7) y mariposas xor (16, 8, 4, 2, 1) en el warp y (4, 2, 1) entre warps.

SK-54: z = bf16((((p0 + p1) + p2) + p3) * sd * 2^-5.5), a = silu(z / 4) (la de SK-41bf),
b = Hadamard 256 de sg . a por 1/16, logits = cadena de 8 fma por lane y mariposas xor,
por su; compuerta y promedio de streams como SK-41bf.
"""

import numpy as np
from sk40_emu import F32, HC, HS, exp_det, fma32, rec_det, red_xor
from sk40bbf_emu import sk40bbf_hc_norma_at
from sk41bf_emu import a_bf16, a_f32

RANGO = 256
INV2048 = F32(0.02209708691207961)


def hadamard(u):
    """Hadamard sin normalizar sobre la ultima dimension (potencia de 2), fp32, por
    etapas de distancia creciente."""
    u = np.array(u, F32)
    n = u.shape[-1]
    d = 1
    while d < n:
        v = u.reshape(*u.shape[:-1], n // (2 * d), 2, d)
        a, b = v[..., 0, :].copy(), v[..., 1, :].copy()
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        u = v.reshape(u.shape)
        d *= 2
    return u


def sk53(h, y, iny, w, qd, sg, eps, C):
    """h [T, 8192], y [T, 2048], iny [T, 4], w [8192] en bits bf16; qd int8 [>= C, 8192];
    sg int8 [8192]. Devuelve (ho, xn) en bits bf16 y los parciales p fp32 [T, 4, C]."""
    ho, xn = sk40bbf_hc_norma_at(h, y, iny, w, eps)
    filas = h.shape[0]
    u = hadamard(a_f32(xn).reshape(filas, HC, HS) * sg.astype(F32).reshape(HC, HS))
    # [T, s, hilo, j]: la cadena de 8 fma del hilo
    u = u.reshape(filas, HC, 256, 8)
    q = qd[:C].astype(F32).reshape(C, HC, 256, 8)
    acc = np.zeros((filas, HC, C, 256), F32)
    for j in range(8):
        acc = fma32(q[None, :, :, :, j].transpose(0, 2, 1, 3),
                    u[:, :, None, :, j], acc)
    v = red_xor(acc.reshape(filas, HC, C, 8, 32), (16, 8, 4, 2, 1))
    p = red_xor(v, (4, 2, 1))
    return ho, xn, p


def z_de(p, sd):
    """z en bits bf16 [T, C] desde los parciales [T, 4, C] y las escalas sd [C]."""
    zc = ((p[:, 0] + p[:, 1]) + p[:, 2]) + p[:, 3]
    return a_bf16((zc * sd.astype(F32)) * INV2048)


def sk54(p, sd, qu, su, sg, xn):
    """p [T, 4, C] fp32, sd [C], qu int8 [8192, 256], su [8192], sg int8 [256], xn bits
    bf16 [T, 8192]. Devuelve (entrada [T, 2048], z [T, C]) en bits bf16."""
    filas = p.shape[0]
    z = z_de(p, sd)
    v = a_f32(z[:, :RANGO]) * F32(0.25)
    a = v * rec_det(F32(1) + exp_det(-v))
    b = hadamard(a * sg.astype(F32)) * F32(0.0625)
    b = b.reshape(filas, 1, 32, 8)
    pesos = qu.astype(F32).reshape(1, HC * HS, 32, 8)
    acc = np.zeros((filas, HC * HS, 32), F32)
    for i in range(8):
        acc = fma32(pesos[..., i], b[..., i], acc)
    lg = red_xor(acc, (16, 8, 4, 2, 1)) * su.astype(F32)
    comp = rec_det(F32(1) + exp_det(-lg)).reshape(filas, HC, HS)
    x = a_f32(xn).reshape(filas, HC, HS)
    m = np.zeros((filas, HS), F32)
    for s in range(HC):
        m = fma32(comp[:, s], x[:, s], m)
    return a_bf16(m * F32(0.25)), z


def lectura(h, y, iny, w, pesos, eps):
    """La lectura entera: (ho, xn, entrada, z) con pesos = hc_int8_q4.convertir(...) en
    numpy (qd, sd, qu, su) mas los signos sg_d [8192] y sg_u [256]."""
    C = 260 if pesos["qd"].shape[0] >= 260 else RANGO
    ho, xn, p = sk53(h, y, iny, w, pesos["qd"], pesos["sg_d"], eps, C)
    ent, z = sk54(p, pesos["sd"][:C], pesos["qu"], pesos["su"], pesos["sg_u"], xn)
    return ho, xn, ent, z


__all__ = ["hadamard", "lectura", "sk53", "sk54", "z_de"]
