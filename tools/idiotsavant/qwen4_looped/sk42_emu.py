"""Emulacion (numpy) de sk42_had_q8: es su especificacion.

Rotacion de la entrada de una subcapa y cuantizacion a int8 por token (SK-26 sin la
norma). Se usa solo si la entrada va rotada o la escala del int8 es dinamica.

    y   = H (s * x) / sqrt(2048)     H de Sylvester, s el vector de signos (+-1)
    q   = redondear(y * 127 / max|y|)
    esc = max|y| / 127 * gscale

Convencion de signos: la del fork (sk_fwht.cu, sk18h_prep2.cu, rot_qk.py): los signos se
aplican a la entrada, antes de la transformada, y llegan como int32 [2048]. La lineal
consumidora lleva W' = W R^T con R = H diag(s) / sqrt(2048).

Todo el camino es entero salvo la escala, y exacto:

    1. cada fp16 se pasa a punto fijo Q24 en int64 desde sus bits (todo fp16 finito es
       multiplo de 2^-24; inf y nan se toman con exponente 30: quedan en [32768, 65504])
    2. el signo del fp16 y el de s se aplican juntos (xor)
    3. u = H (s * x) * 2^24 con mariposas en int64; |u| < 2^51, sin desborde. Al ser
       entera, la transformada no depende del orden de las etapas
    4. umax = max(max|u|, 1)
    5. q = piso((254 |u| + umax) / (2 umax)) con el signo de u: es el redondeo exacto de
       127 |u| / umax (el medio se aleja de cero). Sin dividir: 7 pasos de resta y
       desplazamiento, un bit del cociente por paso
    6. esc = fp32(umax) * C * gscale, C = 2^-24 / (127 sqrt(2048)) (unicas 3
       instrucciones flotantes: cvt.rn.f32.u64 y dos mul.rn)

El kernel se compara con esto bit a bit. Los numeros de paso estan en los comentarios
de sk42_had_q8.cu.
"""

import numpy as np

HS = 2048
ESCALA = np.float32(float.fromhex("0x1.6ce3aep-37"))


def fp16_a_q24(x):
    """(|x| * 2^24 en int64, signo) de los bits de un fp16."""
    b = np.ascontiguousarray(x, np.float16).view(np.uint16).astype(np.int64)
    e = np.minimum((b >> 10) & 31, 30)
    uno = (e + 31) >> 5
    mag = ((uno << 10) | (b & 1023)) << (e - uno)
    return mag, b >> 15


def fwht(v):
    """Walsh-Hadamard de Sylvester sin normalizar sobre el ultimo eje (entera)."""
    n = v.shape[-1]
    paso = 1
    while paso < n:
        w = v.reshape(*v.shape[:-1], n // (2 * paso), 2, paso)
        a, b = w[..., 0, :], w[..., 1, :]
        v = np.concatenate([a + b, a - b], -1).reshape(v.shape)
        paso *= 2
    return v


def rotar(x, signos):
    """u = H (s * x) * 2^24, exacto, en int64. x [T, 2048] fp16, signos [2048] +-1."""
    mag, neg = fp16_a_q24(x)
    neg = neg ^ (np.asarray(signos, np.int64) < 0)
    return fwht((mag ^ -neg) + neg)


def cuantizar(u):
    """(int8, umax) de u int64 [T, 2048]: pasos 4 y 5."""
    a = np.abs(u)
    umax = np.maximum(a.max(-1, keepdims=True), 1)
    resto = 254 * a + umax
    q = np.zeros_like(a)
    for bit in range(6, -1, -1):
        d = umax << (bit + 1)
        cabe = (resto >= d).astype(np.int64)
        resto = resto - cabe * d
        q = q | (cabe << bit)
    neg = (u < 0).astype(np.int64)
    return ((q ^ -neg) + neg).astype(np.int8), umax[..., 0]


def sk42_had_q8(x, signos, gscale):
    """x [T, 2048] fp16, signos [2048] int32 (+-1), gscale fp32 (la escala global de la
    lineal consumidora). Devuelve (q int8 [T, 2048], esc fp32 [T])."""
    q, umax = cuantizar(rotar(x, signos))
    esc = umax.astype(np.float32) * ESCALA * np.float32(gscale)
    return q, esc
