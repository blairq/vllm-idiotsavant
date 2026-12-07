"""Emulacion bit a bit de SK-60 (vllm/idiotsavant/kernels/cuda/sk60_gemv_w4a8.cu).

    q, esc = SK-42bf(x)                              (sk42bf_emu.sk42bf_had_q8)
    acc[t, n] = sum_g s16[g, n] * sum_{k en g} q[t, k] * (w4[k, n] - 8)   (int64 exacto)
    y[t, n] = bf16_rn(fp32_rn(fp32_rn(acc) * esc[t]))  (producto con ftz)

Los pesos y las escalas se leen del formato de Marlin W4A8 tal cual los lee el kernel
(``desempacar``, ``escalas``): la prueba de CPU los compara con lo que arma
``marlin_weights`` / ``marlin_permute_scales`` de vLLM con ``is_a_8bit``. Como la suma
es entera, el orden en que la hace el kernel no cambia el resultado: la emulacion
tiene que dar los mismos bits.
"""

import numpy as np
from sk42bf_emu import bf16_a_f32, bits_bf16, sk42bf_had_q8

HS, GRUPO = 2048, 128
F32 = np.float32


def desempacar(wq, n: int) -> np.ndarray:
    """w4 sin signo (0..15) [2048, n] de los pesos Marlin W4A8 [128, 2n] int32."""
    w = np.ascontiguousarray(np.asarray(wq, np.int32)).view(np.uint32)
    assert w.shape == (HS // 16, 2 * n) and n % 32 == 0
    # uint4 por (kb, cc, lane): [64, n/32, 32, 4 palabras]
    w = w.reshape(HS // 32, n // 32, 32, 4)
    out = np.zeros((HS, n), np.int64)
    lane = np.arange(32)
    g, t = lane // 4, lane % 4
    # nibble j de la palabra -> k dentro del bloque de 32
    kdel = np.array([0, 16, 1, 17, 2, 18, 3, 19])
    for kb in range(HS // 32):
        for b in range(4):
            col = (np.arange(n // 32)[:, None] * 32 + 8 * b + g[None, :])  # [cc, lane]
            pal = w[kb, :, :, b]  # [cc, lane]
            for j in range(8):
                k = kb * 32 + 4 * t + kdel[j]  # [lane]
                nib = (pal >> (4 * j)) & 15
                out[np.broadcast_to(k[None, :], col.shape), col] = nib
    return out


def escalas(ws, n: int) -> np.ndarray:
    """Escalas int16 [16, n] sin permutar, leidas como el kernel: la columna 8b + c
    del tramo de 32 en la posicion 8*(c >> 1) + (c & 1) + 2b."""
    s = np.asarray(ws).view(np.int16).astype(np.int64)
    assert s.shape == (HS // GRUPO, n)
    c = np.arange(8)
    b = np.arange(4)
    pos = (8 * (c[None, :] >> 1) + (c[None, :] & 1) + 2 * b[:, None]).reshape(-1)
    col = (8 * b[:, None] + c[None, :]).reshape(-1)
    out = np.empty_like(s)
    for cc in range(n // 32):
        out[:, cc * 32 + col] = s[:, cc * 32 + pos]
    return out


def acumular(q, w4, s16) -> np.ndarray:
    """acc int64 [T, n] = sum_g s16 * sum_k q (w4 - 8)."""
    q = np.asarray(q, np.int64)
    T, n = q.shape[0], w4.shape[1]
    acc = np.zeros((T, n), np.int64)
    for gr in range(HS // GRUPO):
        sl = slice(gr * GRUPO, (gr + 1) * GRUPO)
        p = q[:, sl] @ (w4[sl] - 8)
        assert np.abs(p).max(initial=0) <= 128 * 127 * 8
        acc += p * s16[gr][None, :]
    return acc


def salida(acc, esc) -> np.ndarray:
    """bits bf16 de fp32(acc) * esc, el producto con ftz."""
    a = np.asarray(acc, np.int64).astype(F32)
    r = (a * np.asarray(esc, F32)[:, None]).astype(F32)
    r = np.where(np.abs(r) < F32(2.0**-126), F32(0) * np.sign(r), r).astype(F32)
    return bits_bf16(r)


def sk60(x_bits, signos, gscale, wq, ws):
    """x_bits [T, 2048] bits bf16, signos [2048] +-1, gscale fp32, wq [128, 2n] int32
    Marlin W4A8, ws [16, n] int16 (o su vista bf16). Devuelve bits bf16 [T, n]."""
    n = np.asarray(ws).shape[1]
    q, esc = sk42bf_had_q8(np.asarray(x_bits, np.uint16), signos, gscale)
    acc = acumular(q, desempacar(wq, n), escalas(ws, n))
    return salida(acc, esc)


def referencia(x_bits, signos, gscale, w4, s16) -> np.ndarray:
    """La misma cuenta en float64 (sin el redondeo de la salida), para la prueba de
    que la lineal es la que se quiere."""
    q, esc = sk42bf_had_q8(np.asarray(x_bits, np.uint16), signos, gscale)
    wf = (np.asarray(w4, np.float64) - 8).reshape(HS // GRUPO, GRUPO, -1)
    wf = (wf * np.asarray(s16, np.float64)[:, None, :]).reshape(HS, -1)
    return (q.astype(np.float64) @ wf) * esc.astype(np.float64)[:, None]


__all__ = ["desempacar", "escalas", "acumular", "salida", "sk60", "referencia",
           "bf16_a_f32"]
