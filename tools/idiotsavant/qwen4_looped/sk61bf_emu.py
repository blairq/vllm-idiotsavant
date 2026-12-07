"""Emulacion (numpy) de sk61bf_sig_had_q8: es su especificacion.

SK-61bf es SK-42bf con la compuerta de la QSA delante (VLLM_Q4_QSA_SIG,
vllm/idiotsavant/sig_q4.py):

    0. x = bf16_rn(fp32(a) * sig(fp32(gate))),  sig(t) = rec_det(1 + exp_det(-t))
    1-7. sk42bf_emu.sk42bf_had_q8 sobre los bits de x

exp_det y rec_det son los de sk40_emu (operaciones IEEE con redondeo al mas cercano).
exp_det recorta en |t| <= 80: con gate < -80, sig queda en sig(-80) ~ 1.8e-35.
El producto lleva FTZ (--use_fast_math): un a subnormal y un resultado subnormal van
a cero con su signo.
"""

import numpy as np
from sk40_emu import exp_det, rec_det
from sk42bf_emu import F32, bf16_a_f32, bits_bf16, sk42bf_had_q8

_NORMAL_MIN = F32(2.0**-126)


def _ftz(x):
    x = np.asarray(x, F32)
    return np.where(np.abs(x) < _NORMAL_MIN, np.copysign(F32(0), x), x).astype(F32)


def sigmoide(gate_bits) -> np.ndarray:
    """sig(fp32(gate)) en fp32, como el paso 0 del kernel."""
    t = bf16_a_f32(gate_bits)
    return rec_det(F32(1) + exp_det(-t))


def compuerta(a_bits, gate_bits) -> np.ndarray:
    """Paso 0: bits bf16 de a * sig(gate)."""
    p = _ftz(_ftz(bf16_a_f32(a_bits)) * sigmoide(gate_bits))
    return bits_bf16(p)


def sk61bf_sig_had_q8(a_bits, gate_bits, signos, gscale):
    """a_bits, gate_bits [T, 2048] bits bf16 (uint16), signos [2048] +-1, gscale fp32.
    Devuelve (q int8 [T, 2048], esc fp32 [T])."""
    return sk42bf_had_q8(compuerta(a_bits, gate_bits), signos, gscale)
