"""Emulacion (numpy) de sk24bfs_ar_slots: es su especificacion, y la de hoy.

Hoy (moe_sum de vLLM y despues sk24bf_ar) y SK-24bfs hacen la misma cuenta:

    y_r[t, j] = bf16_rn(((0 + c3_r[t, 0, j]) + c3_r[t, 1, j]) + ... + c3_r[t, 8, j])
                (suma fp32 IEEE en ese orden, sin FTZ)
    out[t, j] = bf16_rn(y_0[t, j] + y_1[t, j])   (un solo redondeo de la suma exacta)

La suma de dos bf16 se hace en float64 y se redondea una vez a bf16 por los bits: si
float64 no es exacta (exponentes a mas de 45 de distancia) el menor no llega a medio
ulp de bf16 del mayor y el resultado es el mismo. Solo valores normales (sin
subnormales ni inf en la salida; la prueba los arma asi).
"""

import numpy as np

F32 = np.float32
SLOTS, HS = 9, 2048


def bf16_a_f32(b) -> np.ndarray:
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(F32)


def f32_a_bf16(x) -> np.ndarray:
    u = np.ascontiguousarray(x, F32).view(np.uint32)
    return ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)


def f64_a_bf16(x) -> np.ndarray:
    """float64 -> bits bf16 al par mas cercano, con un solo redondeo (normales)."""
    u = np.ascontiguousarray(x, np.float64).view(np.uint64)
    signo = (u >> np.uint64(63)).astype(np.uint32)
    mag = u & np.uint64(0x7FFFFFFFFFFFFFFF)
    cero = mag == 0
    r = (
        mag + ((mag >> np.uint64(45)) & np.uint64(1)) + np.uint64((1 << 44) - 1)
    ) >> np.uint64(45)
    e = (r >> np.uint64(7)).astype(np.int64) - 1023 + 127
    assert ((e >= 1) & (e <= 254) | cero).all(), "fuera del rango normal de bf16"
    b = (np.where(cero, 0, e).astype(np.uint32) << 7) | (r & np.uint64(127)).astype(
        np.uint32
    )
    b = np.where(cero, 0, b)
    return ((signo << 15) | b).astype(np.uint16)


def slots(c3_bits) -> np.ndarray:
    """moe_sum: [T, 9, 2048] bits bf16 -> [T, 2048] bits bf16."""
    v = bf16_a_f32(c3_bits)
    acc = np.zeros(v.shape[:1] + v.shape[2:], F32)
    for k in range(v.shape[1]):
        acc = acc + v[:, k]
    return f32_a_bf16(acc)


def sumar_placas(y0_bits, y1_bits) -> np.ndarray:
    """__hadd2 de bf16: la suma exacta redondeada una vez."""
    s = bf16_a_f32(y0_bits).astype(np.float64) + bf16_a_f32(y1_bits).astype(np.float64)
    return f64_a_bf16(s)


def sk24bfs(c3_0_bits, c3_1_bits) -> np.ndarray:
    """La salida (igual en las dos placas) de las partes [T, 9, 2048] de cada placa."""
    return sumar_placas(slots(c3_0_bits), slots(c3_1_bits))
