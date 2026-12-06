"""Emulacion (numpy) de sk41_hc_compuerta: es su especificacion.

Lectura de la hyper-connection de Qwen4, segunda parte: de z = down(xn) saca la entrada
de la subcapa.

    a       = silu(z / 4)                                 [256]
    comp    = sigmoide(up @ a)                            [4 streams, 2048]
    entrada = fp16(promedio_streams(comp * xn))           [2048]

Cada paso es una instruccion del .cu con redondeo IEEE al mas cercano (fma.rn, mul.rn,
add.rn en el PTX), en el mismo orden, y la exponencial y el reciproco son los de
sk40_emu.py: el kernel se compara con esto bit a bit. Unica diferencia posible: FTZ.

Precisiones: z, up, xn y entrada se guardan en fp16; a, los acumuladores de la GEMV, la
compuerta y el promedio, en fp32. La activacion a no pasa por fp16 entre el SiLU y la
GEMV (el camino de upstream si la redondea).

Pasos (los numeros estan en los comentarios de sk41_hc_compuerta.cu):

    1. a[k] = q * rec_det(1 + exp_det(-q)) con q = z[k] * 0.25
    2. GEMV por fila r = s * 2048 + c de up: el lane l acumula k = 8l..8l+7 con una
       cadena de fma desde 0, y los 32 lanes se suman con el arbol xor (16, 8, 4, 2, 1)
    3. comp = rec_det(1 + exp_det(-g))
    4. m = cadena de fma sobre s = 0..3 desde 0 de comp[s] * xn[s]
    5. entrada = fp16(m * 0.25)

Organizacion del kernel: grilla (filas, 16), 4 warps por bloque; cada warp lleva 32
canales con sus 4 streams.
"""

import numpy as np
from sk40_emu import F16, F32, HC, HS, exp_det, fma32, rec_det, red_xor

RANGO = 256
_TROZO = 4


def _fila(z, xn, up):
    filas = z.shape[0]
    q = z[:, :RANGO].astype(F32) * F32(0.25)
    a = (q * rec_det(F32(1) + exp_det(-q))).reshape(filas, 1, 32, 8)
    pesos = up.astype(F32).reshape(1, HC * HS, 32, 8)
    acc = np.zeros((filas, HC * HS, 32), F32)
    for i in range(8):
        acc = fma32(pesos[..., i], a[..., i], acc)
    g = red_xor(acc, (16, 8, 4, 2, 1)).reshape(filas, HC, HS)
    comp = rec_det(F32(1) + exp_det(-g))
    x = xn.astype(F32).reshape(filas, HC, HS)
    m = np.zeros((filas, HS), F32)
    for s in range(HC):
        m = fma32(comp[:, s], x[:, s], m)
    return (m * F32(0.25)).astype(F16)


def sk41_hc_compuerta(z, xn, up):
    """z [T, >= 256] fp16 (se usan las primeras 256 columnas), xn [T, 8192] fp16,
    up [8192, 256] fp16. Devuelve entrada [T, 2048] fp16."""
    partes = [
        _fila(z[i : i + _TROZO], xn[i : i + _TROZO], up)
        for i in range(0, z.shape[0], _TROZO)
    ]
    return np.concatenate(partes) if partes else np.zeros((0, HS), F16)
