"""Emulacion bit a bit de SK-92 (vllm/idiotsavant/kernels/cuda/sk92_moe_entero.cu).

Por posicion valida p de un bloque del MoE (16 seguidas de ``orden``, del experto
``eids[bloque]``; p >= M * topk es relleno), con f = p // topk:

    acc[n] = sum_g s16[e, g, n] * sum_{k en g} q[f, k] * (w4[e, k, n] - 8)   (int64)
    y[p, n] = bf16_rn(fp32_rn(fp32_rn(acc) * esc[f]))        (el producto con ftz)
    y[p, n] = bf16_rn(fp32(y[p, n]) * fp32(bf16_rn(peso[p])))   (solo con ``pesos``)

Los pesos y las escalas se leen del formato de Marlin W4A8 con los mismos indices que
el kernel (``desempacar``, ``escalas``); la prueba de CPU los compara con lo que arma
vLLM (``marlin_weights`` / ``marlin_permute_scales`` con ``is_a_8bit``) y la salida,
con una cuenta directa en enteros de Python. La suma es entera: el orden en que la
hace el kernel no cambia el resultado. ``envuelto32`` es lo que queda de ``acc`` en el
int32 de Marlin (mad.lo.s32: aritmetica modulo 2^32).
"""

import numpy as np
from sk42bf_emu import bf16_a_f32, bits_bf16

GRUPO, EXPERTOS, BLOQUE, BLOQUES_MAX = 128, 257, 16, 262
COTA_GRUPO = 128 * 128 * 8
F32 = np.float32


def desempacar(wq, k: int, n: int) -> np.ndarray:
    """w4 sin signo (0..15) [k, n] de los pesos Marlin W4A8 [k/16, 2n] int32 de UN
    experto, leidos como el kernel: uint4 (kb, cc, lane), palabra b, nibble j."""
    w = np.ascontiguousarray(np.asarray(wq, np.int32)).view(np.uint32)
    assert w.shape == (k // 16, 2 * n) and n % 32 == 0 and k % GRUPO == 0, w.shape
    w = w.reshape(k // 32, n // 32, 32, 4)
    out = np.full((k, n), -1, np.int64)
    lane = np.arange(32)
    g, t = lane // 4, lane % 4
    kdel = np.array([0, 16, 1, 17, 2, 18, 3, 19])
    for kb in range(k // 32):
        for b in range(4):
            col = np.arange(n // 32)[:, None] * 32 + 8 * b + g[None, :]
            pal = w[kb, :, :, b]
            for j in range(8):
                kk = kb * 32 + 4 * t + kdel[j]
                fil = np.broadcast_to(kk[None, :], col.shape)
                out[fil, col] = (pal >> (4 * j)) & 15
    assert out.min() >= 0
    return out


def escalas(ws, k: int, n: int) -> np.ndarray:
    """Escalas de 16 bits SIN signo [k/128, n] sin permutar de UN experto: la columna
    8b + c del tramo de 32 esta en la posicion 8*(c >> 1) + (c & 1) + 2b."""
    s = np.ascontiguousarray(np.asarray(ws)).view(np.uint16).astype(np.int64)
    assert s.shape == (k // GRUPO, n), s.shape
    c, b = np.arange(8), np.arange(4)
    pos = (8 * (c[None, :] >> 1) + (c[None, :] & 1) + 2 * b[:, None]).reshape(-1)
    col = (8 * b[:, None] + c[None, :]).reshape(-1)
    out = np.empty_like(s)
    for cc in range(n // 32):
        out[:, cc * 32 + col] = s[:, cc * 32 + pos]
    return out


def acumular(q, w4, s16) -> np.ndarray:
    """acc int64 [filas, n] = sum_g s16[g] * sum_{k en g} q (w4 - 8)."""
    q = np.asarray(q, np.int64)
    k = w4.shape[0]
    acc = np.zeros((q.shape[0], w4.shape[1]), np.int64)
    for gr in range(k // GRUPO):
        sl = slice(gr * GRUPO, (gr + 1) * GRUPO)
        p = q[:, sl] @ (w4[sl] - 8)
        assert np.abs(p).max(initial=0) <= COTA_GRUPO
        acc += p * s16[gr][None, :]
    return acc


def envuelto32(acc) -> np.ndarray:
    """acc como queda en un int32 que envuelve (el acumulador de grupos de Marlin)."""
    return ((np.asarray(acc, np.int64) + 2**31) % 2**32) - 2**31


def salida(acc, esc, peso=None) -> np.ndarray:
    """bits bf16 [filas, n] de fp32(acc) * esc (con ftz) y, con ``peso`` [filas], por
    bf16(peso) como __hmul (producto fp32 de dos bf16 y redondeo a bf16)."""
    a = np.asarray(acc, np.int64).astype(F32)
    r = (a * np.asarray(esc, F32).reshape(-1, 1)).astype(F32)
    r = np.where(np.abs(r) < F32(2.0**-126), F32(0) * np.sign(r), r).astype(F32)
    y = bits_bf16(r)
    if peso is None:
        return y
    pb = bf16_a_f32(bits_bf16(np.asarray(peso, F32).reshape(-1, 1)))
    return bits_bf16((bf16_a_f32(y) * pb).astype(F32))


def cota_int32(w4, s16) -> np.ndarray:
    """Por columna [n]: 128 * sum_g s16[g, n] * sum_{k en g} |w4[k, n] - 8|, el mayor
    |acc| posible con cualquier entrada int8. Menor que 2^31: el int32 no envuelve."""
    k = w4.shape[0]
    l1 = np.abs(np.asarray(w4, np.int64) - 8).reshape(k // GRUPO, GRUPO, -1).sum(1)
    return 128 * (l1 * np.asarray(s16, np.int64)).sum(0)


def expertos(q, esc, wq, ws, orden, eids, npp, topk: int, pesos=None, acc32=False,
             cache=None):
    """SK-92 entero. q int8 [M, k]; esc fp32 [M]; wq [257, k/16, 2n] int32; ws
    [257, k/128, n] de 16 bits; orden, eids, npp del router; pesos fp32 [M * topk] o
    None. Devuelve (bits bf16 [M * topk, n], escrita bool [M * topk]); las filas sin
    escribir quedan en 0xFFFF. Con ``acc32`` la suma pasa por ``envuelto32``.
    ``cache``: dict que guarda los pesos desempacados por experto entre llamadas."""
    acc, _, escrita = sumas(q, wq, ws, orden, eids, npp, topk, cache)
    if acc32:
        acc = envuelto32(acc)
    m = np.asarray(q).shape[0]
    y = np.full(acc.shape, 0xFFFF, np.uint16)
    ps = np.flatnonzero(escrita)
    y[ps] = salida(acc[ps], np.asarray(esc, F32).reshape(-1)[ps // topk],
                   None if pesos is None else np.asarray(pesos, F32).reshape(-1)[ps])
    assert y.shape[0] == m * topk
    return y, escrita


def sumas(q, wq, ws, orden, eids, npp, topk: int, cache=None):
    """La parte entera de ``expertos``: (acc int64 [M * topk, n], l1 int64 igual con
    sum_g s16 * sum_k |q| |w4 - 8| (la magnitud de la suma), escrita bool)."""
    q = np.asarray(q, np.int8)
    m, k = q.shape
    ws = np.asarray(ws)
    n = ws.shape[2]
    orden = np.asarray(orden, np.int64).reshape(-1)
    eids = np.asarray(eids, np.int64).reshape(-1)
    acc = np.zeros((m * topk, n), np.int64)
    l1 = np.zeros((m * topk, n), np.int64)
    escrita = np.zeros(m * topk, bool)
    nb = min(max(int(npp) >> 4, 0), BLOQUES_MAX)
    cache = {} if cache is None else cache
    for b in range(nb):
        e = int(eids[b])
        if not 0 <= e < EXPERTOS:
            continue
        ps = [int(p) for p in orden[b * BLOQUE:(b + 1) * BLOQUE] if 0 <= p < m * topk]
        if not ps:
            continue
        if e not in cache:
            cache[e] = (desempacar(wq[e], k, n), escalas(ws[e], k, n))
        w4, s16 = cache[e]
        f = [p // topk for p in ps]
        assert not escrita[ps].any(), "orden repite una posicion"
        acc[ps] = acumular(q[f], w4, s16)
        l1[ps] = np.abs(q[f].astype(np.int64)) @ (
            np.abs(w4 - 8) * np.repeat(s16, GRUPO, axis=0))
        escrita[ps] = True
    return acc, l1, escrita


__all__ = ["desempacar", "escalas", "acumular", "envuelto32", "salida", "cota_int32",
           "expertos", "bf16_a_f32", "bits_bf16"]
