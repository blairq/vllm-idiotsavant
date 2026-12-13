"""Emulacion (numpy) de sk42bf_had_q8 y sk42bfr_had_q8: es su especificacion.

Copia de sk42_emu.py para la entrada bf16 del modelo servido (VLLM_Q4_A8,
vllm/idiotsavant/a8_q4.py). Rota la entrada de una lineal del checkpoint rotado
(datos/q4-w4r, `residual_rotation` modo entrada_q4) y la deja en int8 por token:

    y   = H (s * x) / sqrt(2048)     H de Sylvester, s los signos (+-1) de la familia
    q   = redondear(y * 127 / max|y|)
    esc = max|y| / 127 * gscale

Es la cuenta de `cuant.rotar` + `cuant.q8(..., nucleo=True)` de simular_w4a8.py
(`Simulador.transformar`): signos antes de la transformada, una escala por fila y el
medio lejos del cero.

Por que no es la de sk42: un bf16 no entra en un punto fijo de 64 bits (su exponente
va de 2^-133 a 2^127). Se usa un punto fijo RELATIVO al mayor exponente de la fila:

    1. de los bits de cada bf16: mag (8 bits, con el 1 implicito) y ee = max(e, 1)
       (e = 255, inf o nan, se toma como 254): x = mag * 2^(ee - 134)
    2. E = max(64, max ee de la fila)
    3. v = mag * 2^(ee - E + 11): corrimiento a la izquierda si ee - E + 11 >= 0; si
       no, a la derecha con redondeo (sumar la mitad y correr, el medio lejos del
       cero). |v| < 2^19. Lo que esta 2^-11 por debajo del maximo pierde bits: el
       error de un elemento es a lo sumo 2^-20 del maximo de la fila, contra el
       paso del int8, 2^-7 del maximo de y (que es >= el de x / sqrt(2048))
    4. el signo del bf16 y el de s juntos (xor)
    5. u = H (s * v) con mariposas en int32: |u| < 2^30, exacta y sin desborde
    6. umax = max(max|u|, 1); q = piso((254 |u| + umax) / (2 umax)) con el signo de u,
       sin dividir (7 pasos de comparar y restar, como sk42)
    7. esc = ((fp32(umax) * C) * 2^(E - 145)) * gscale, C = fp32(1 / (127 sqrt(2048)))

x = v * 2^(E - 145), asi que max|y| / 127 = umax * 2^(E - 145) * C. Todo es entero
salvo el paso 7 (una conversion y tres productos IEEE, sin subnormales: E >= 64).

sk42bfr ademas escribe y en bf16 para el router (que guarda gate.R en bf16):

    yb = bf16_rn((fp32(u) * fp32(1 / sqrt(2048))) * 2^(E - 145))

El kernel se compara con esto bit a bit (tests/idiotsavant/test_sk42bf.py). Los
numeros de paso estan en los comentarios de los .cu.
"""

import numpy as np

HS = 2048
F32 = np.float32
C = F32(float.fromhex("0x1.6ce3aep-13"))  # 1 / (127 sqrt(2048))
R = F32(float.fromhex("0x1.6a09e6p-6"))  # 1 / sqrt(2048)
E_MIN = 64


def bits_bf16(x) -> np.ndarray:
    """fp32 (o algo que numpy pase a fp32) -> bits bf16 (uint16), al par mas cercano.
    Para armar entradas de prueba; NaN no."""
    u = np.ascontiguousarray(x, F32).view(np.uint32)
    return ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)


def bf16_a_f32(b) -> np.ndarray:
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(F32)


def descomponer(b):
    """(mag int64, ee int64, signo int64) de los bits bf16, pasos 1."""
    b = np.asarray(b, np.uint16).astype(np.int64)
    e = np.minimum((b >> 7) & 255, 254)
    uno = (e + 255) >> 8
    mag = (uno << 7) | (b & 127)
    return mag, np.maximum(e, 1), b >> 15


def punto_fijo(b, signos):
    """(v int64 [T, n] con signo de x y de s, E int64 [T]): pasos 1-4."""
    mag, ee, neg = descomponer(b)
    E = np.maximum(ee.max(-1), E_MIN)
    s = ee - E[:, None] + 11
    izq = mag << np.maximum(s, 0)
    k = np.minimum(np.maximum(-s, 1), 16)
    der = (mag + (np.int64(1) << (k - 1))) >> k
    m = np.where(s >= 0, izq, der)
    neg = neg ^ (np.asarray(signos, np.int64) < 0)
    return (m ^ -neg) + neg, E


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


def cuantizar(u):
    """(int8, umax int64 [T]) de u int64: paso 6, el de sk42."""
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


def potencia(E) -> np.ndarray:
    """2^(E - 145) en fp32 desde los bits (E >= 64: normal)."""
    return ((np.asarray(E, np.int64) - 18) << 23).astype(np.uint32).view(F32)


def rotar(x_bits, signos):
    """(u int64 [T, 2048], E [T]): pasos 1-5."""
    v, E = punto_fijo(x_bits, signos)
    assert np.abs(v).max(initial=0) < 2**19
    u = fwht(v)
    assert np.abs(u).max(initial=0) < 2**30
    return u, E


def sk42bf_had_q8(x_bits, signos, gscale):
    """x_bits [T, 2048] bits bf16 (uint16), signos [2048] +-1, gscale fp32.
    Devuelve (q int8 [T, 2048], esc fp32 [T])."""
    u, E = rotar(x_bits, signos)
    q, umax = cuantizar(u)
    esc = ((umax.astype(F32) * C) * potencia(E)) * F32(gscale)
    return q, esc


def sk42bfr_had_q8(x_bits, signos, gscale):
    """Lo de sk42bf_had_q8 y ademas yb [T, 2048] bits bf16 de la entrada rotada."""
    u, E = rotar(x_bits, signos)
    q, umax = cuantizar(u)
    p = potencia(E)
    esc = ((umax.astype(F32) * C) * p) * F32(gscale)
    yb = bits_bf16((u.astype(F32) * R) * p[:, None])
    return q, esc, yb
