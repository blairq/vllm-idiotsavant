"""Emulacion (numpy) de sk23bf_silu_had_q8: es su especificacion.

Lo que va entre los dos Marlin MoE con VLLM_Q4_A8 (vllm/idiotsavant/a8_q4.py): lee la
salida de gate_up de una fila (token, experto) en una placa, gate | up de 256 cada uno
en bf16 (TP=2 parte la intermedia de 512), y escribe la entrada de down rotada con la
H256 sin signos del checkpoint (familia down_proj de residual_rotation) en int8, con
su escala. Con TP=2 la fila de la placa ES el bloque: una escala por (token, experto,
placa), como `Plan.entrada` de simular_w4a8.py (down_proj en FILA: partes = tp).

    1. y = silu(g) * u en fp32 con exp_det / rec_det de SK-41bf: g * rec(1 + exp(-g))
       y despues por u (dos productos IEEE). FTZ: entradas y salidas subnormales a 0
    2. mx = max |y| como entero sobre los bits; Ec = max(exponente sesgado, 32)
       v = rni(y * 2^(148 - Ec)): |v| <= 2^22 (2^(148-Ec) desde los bits, exacto)
    3. h = H256 v sin normalizar, entera en int32: |h| <= 2^30
    4. hm1 = max(max|h|, 1); q = piso((254 |h| + hm1) / (2 hm1)) con el signo de h (los
       7 pasos de sk42)
    5. esc = ((fp32(hm1) * C) * 2^(Ec - 148)) * gscale, C = fp32(1 / (127 * 16))

Diferencia con la simulacion: alla silu(g) y el producto por u pasan por bf16 (el
SiluAndMul del modelo); aca y queda en fp32 y se lleva a un entero de 22 bits relativo
al maximo de la fila, mas fino que bf16.
"""

import numpy as np
from sk40_emu import exp_det, rec_det
from sk42bf_emu import bf16_a_f32, bits_bf16, cuantizar, fwht  # noqa: F401

F32 = np.float32
N = 256
C = F32(float.fromhex("0x1.020408p-11"))  # 1 / (127 * 16)
E_MIN = 32
CHICO = F32(2.0**-126)


def ftz(x):
    x = np.asarray(x, F32)
    return np.where(np.abs(x) < CHICO, x * F32(0), x).astype(F32)


def silu_mul(gu_bits):
    """y fp32 [R, 256] de gate | up en bits bf16 [R, 512]: paso 1."""
    g = ftz(bf16_a_f32(gu_bits[:, :N]))
    u = ftz(bf16_a_f32(gu_bits[:, N:]))
    s = ftz(g * rec_det(F32(1) + exp_det(-g)))
    return ftz(s * u)


def sk23bf_silu_had_q8(gu_bits, gscale):
    """gu_bits [R, 512] bits bf16 (gate | up), gscale fp32.
    Devuelve (q int8 [R, 256], esc fp32 [R])."""
    y = silu_mul(np.asarray(gu_bits, np.uint16))
    mx = (y.view(np.uint32) & 0x7FFFFFFF).max(-1)
    Ec = np.maximum((mx >> 23).astype(np.int64), E_MIN)
    p = ((275 - Ec) << 23).astype(np.uint32).view(F32)
    v = np.rint(y * p[:, None]).astype(np.int64)
    h = fwht(v)
    assert np.abs(h).max(initial=0) <= 2**30
    q, hm1 = cuantizar(h)
    p2 = ((Ec - 21) << 23).astype(np.uint32).view(F32)
    esc = ftz(ftz(ftz(hm1.astype(F32) * C) * p2) * F32(gscale))
    return q, esc
