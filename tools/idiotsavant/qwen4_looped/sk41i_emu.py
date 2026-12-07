"""Emulacion (numpy) de sk41i_hc_compuerta: es su especificacion. SK-41bf en enteros.

Misma cuenta que sk41bf_emu.py, sin punto flotante en ningun paso:

    a       = silu(z / 4)                                 [256]
    comp    = sigmoide(up @ a)                            [4 streams, 2048]
    entrada = bf16(promedio_streams(comp * xn))           [2048]

z, xn y entrada son bits bf16 (uint16): signo, exponente y mantisa se sacan con
desplazamientos. up es un peso fijo: se pasa UNA vez, al cargar, a int16 con un
exponente por fila (preparar_up). Todo lo que sigue es entero y bit a bit lo del .cu.

Formatos:

    up     U int16 por fila, up = U * 2^eu[fila], eu int8. eu = E - 14 con
           E = piso(log2 max|fila|): |U| < 2^15. Exacto para los elementos a menos de
           2^7 del maximo de su fila; el resto redondea con error <= 2^(E-15), 3e-5
           del maximo de la fila.
    q      z / 4 en Q16 int32 para la sigmoide, saturado a |q| <= 128.
    sig    sigmoide(x) de x en Q16 -> (C, n): sig = C * 2^-(30 + n), C <= 2^30.
           |x| * log2(e) en Q16 = t; 2^-frac(t) por polinomio de grado 6 en Q30 (Horner
           en 64 bits, error <= 6 / 2^30); e = 2^-t; 1 / (1 + e) por la recta y los tres
           pasos de Newton de sk44 (reciproco 32 x 32 -> 64, error relativo < 2^-28).
           x >= 0: C = 1/(1+e) en Q30, n = 0. x < 0: C = 2^-frac(t) / (1+e) en Q30 y
           n = piso(t): el exponente aparte, asi una compuerta chica no pierde bits.
           Error relativo < 2^-17 (medido 5.3e-6): lo fija redondear t a Q16, del mismo
           orden que tener x en Q16.
    a      a = q * sig(q) = M_z * C * 2^(ez - 166 - n) (M_z: mantisa de 8 bits de z).
           Exponente de a por token: L = max_k piso(log2 |a_k|) (maximo entero del
           bloque);
           A = a / 2^(L - 14) redondeado (medio hacia arriba en magnitud) y acotado a
           |A| <= 32767: int16. Se guarda en dos planos de bytes, A = 256 Ah + Al, Ah s8
           y Al u8, para dp2a (dos int16 de U por dos bytes de A, acumula en s32).
    GEMV   lane l: h = sum_{i<8} U * Ah (|h| < 2^25), l = sum_{i<8} U * Al (|l| < 2^26),
           s8 = h + ((l + 128) >> 8) = redondeo de (sum U * A) / 2^8 (aritmetico); suma
           de los 32 lanes por el arbol xor en int32 (|G| < 2^30).
           logit = G * 2^(8 + ea + eu) con ea = L - 14.
    g      el logit en Q16 para la sigmoide, saturado a |g| <= 128 (medio hacia arriba).
    salida P_s = C_s * M_x (int64) con exponente ex - 164 - n_s; los 4 se alinean al
           mayor con 20 bits de guarda (corrimiento truncado en magnitud) y se suman en
           int64; * 1/4 es restar 2 al exponente; bf16 al par mas cercano. Bajo el
           minimo normal de bf16 da +-0; por encima del maximo, +-inf.

Lo unico redondeado antes de la salida: A (int16), el corrimiento de 8 bits por lane de
la GEMV, g en Q16 y el 2^-17 relativo de la sigmoide. Lo que domina es A: con 13 bits
en vez de 16 los elementos distintos del kernel en float pasan de ~1 % a ~4 % (capa 12
real).

    python tools/idiotsavant/qwen4_looped/sk41i_emu.py           # error, sinteticos
    python tools/idiotsavant/qwen4_looped/sk41i_emu.py --reales  # + capas reales
"""

import numpy as np

HS, HC, RANGO = 2048, 4, 256
I64 = np.int64

A_MAX = 32767
A_SH = 14
LANE_SH = 8
G_SAT = 128 << 16
LOG2E_Q30 = 1549082005
POT2_Q30 = (1073741823, -744260975, 257938938, -59583045, 10286509, -1369790, 117454)
REC_C1, REC_C2 = 3031741621, 2021161081
GUARDA = 20
CERO_EXP = -(1 << 20)


def _bitlen(u):
    """piso(log2 u) + 1 para u >= 0 (0 para 0), int64 exacto."""
    u = np.asarray(u, I64)
    n = np.zeros(u.shape, I64)
    for b in (32, 16, 8, 4, 2, 1):
        m = (u >> b) != 0
        n += np.where(m, b, 0)
        u = np.where(m, u >> b, u)
    return n + (u != 0)


def _shr_red(u, sh):
    """round(u / 2^sh) para u >= 0 y sh >= 1 (medio hacia arriba); sh se acota a 63."""
    sh = np.minimum(sh, 63).astype(I64)
    return (u + (I64(1) << (sh - 1))) >> sh


def _bf16_campos(b):
    """bits bf16 -> (negativo, M, e): |x| = M * 2^(e - 134), M < 256 (0 si x es 0)."""
    b = np.asarray(b, np.uint16).astype(I64)
    neg = (b >> 15) == 1
    e = (b >> 7) & 0xFF
    m = b & 0x7F
    M = np.where(e > 0, m | 0x80, m)
    return neg, M, np.maximum(e, 1)


def preparar_up(up):
    """up bf16 [8192, 256] (bits) -> (U int16 [8192, 256], eu int8 [8192]).

    Se hace una vez al cargar el peso. up = U * 2^eu redondeando al mas cercano (medio
    hacia arriba en magnitud)."""
    neg, M, e = _bf16_campos(up)
    lead = np.where(M > 0, _bitlen(M) - 1 + e - 134, CERO_EXP)
    E = np.maximum(lead.max(axis=1), -110)
    eu = E - 14
    assert eu.max() <= 127, "fila de up fuera del rango de eu (int8)"
    sh = eu[:, None] - (e - 134)
    izq = M << np.clip(-sh, 0, 62)
    der = _shr_red(M, np.maximum(sh, 1))
    mag = np.where(sh <= 0, izq, der)
    assert mag.max() < (1 << 15)
    return np.where(neg, -mag, mag).astype(np.int16), eu.astype(np.int8)


def pot2neg_q30(f):
    """2^-(f / 2^16) en Q30 para f en [0, 2^16): polinomio de grado 6, Horner entero."""
    f = np.asarray(f, I64)
    p = np.full(f.shape, POT2_Q30[-1], I64)
    for c in POT2_Q30[-2::-1]:
        p = ((p * f) >> 16) + c
        assert np.abs(p).max(initial=0) < (1 << 31), "el .cu lo hace en int32"
    return p


def reciproco_q31(sn):
    """~2^62 / sn para sn en [2^31, 2^32): lo de sk44_reciproco (32 x 32 -> 64)."""
    sn = np.asarray(sn, I64)
    y = REC_C1 - ((REC_C2 * sn) >> 32)
    for _ in range(3):
        e = (1 << 31) - ((sn * y) >> 32)
        y = ((y * e) >> 30) & 0xFFFFFFFF
    return y


def sigmoide(x):
    """x en Q16 int, |x| <= 2^23 -> (C, n): sigmoide = C * 2^-(30 + n)."""
    x = np.asarray(x, I64)
    m = np.abs(x)
    t = (m * LOG2E_Q30 + (1 << 29)) >> 30
    n = t >> 16
    p = pot2neg_q30(t & 0xFFFF)
    e = p >> np.minimum(n, 31)
    sn = np.minimum(((1 << 30) + e) << 1, 0xFFFFFFFF)
    r = reciproco_q31(sn) >> 1
    neg = x < 0
    C = np.where(neg, (p * r) >> 30, r)
    return C, np.where(neg, n, 0)


def _a_q16(neg, M, e):
    """z/4 en Q16 saturado a |q| <= 128 (medio hacia arriba en magnitud)."""
    sh = e - 120
    izq = np.minimum(M << np.clip(sh, 0, 16), G_SAT)
    mag = np.where(sh >= 0, izq, _shr_red(M, np.maximum(-sh, 1)))
    return np.where(neg, -mag, mag)


def activacion(z):
    """z bits bf16 [T, 256] -> (A int64 [T, 256] con |A| <= 32767, ea [T])."""
    neg, M, e = _bf16_campos(z)
    C, n = sigmoide(_a_q16(neg, M, e))
    P = M * C
    ex = e - 166 - n
    lead = np.where(P > 0, _bitlen(P) - 1 + ex, CERO_EXP)
    L = lead.max(axis=1, keepdims=True)
    ea = np.maximum(L - A_SH, CERO_EXP)
    mag = np.minimum(_shr_red(P, np.clip(ea - ex, 1, 63)), A_MAX)
    return np.where(neg, -mag, mag), ea[:, 0]


def logits(A, ea, U, eu):
    """GEMV entera -> logit en Q16 [T, 8192], saturado a |g| <= 128."""
    T = A.shape[0]
    Ul = U.astype(I64).reshape(1, HC * HS, 32, 8)
    Al = A.reshape(T, 1, 32, 8)
    s = (Ul * Al).sum(axis=-1)
    G = ((s + (1 << (LANE_SH - 1))) >> LANE_SH).sum(axis=-1)
    assert np.abs(G).max(initial=0) < (1 << 30)
    sh = (LANE_SH + 16) + ea[:, None] + eu.astype(I64)[None, :]
    mag = np.abs(G)
    izq = np.minimum(mag << np.clip(sh, 0, 32), G_SAT)
    der = _shr_red(mag, np.maximum(-sh, 1))
    mag = np.where(sh >= 0, izq, der)
    return np.where(G < 0, -mag, mag)


def a_bf16(neg, u, eo):
    """(-1)^neg * u * 2^eo -> bits bf16 al par mas cercano. u int64 >= 0, < 2^62."""
    p = _bitlen(u) - 1
    sh = p - 7
    shd = np.clip(sh, 1, 62)
    mant_d = u >> shd
    resto = u & ((I64(1) << shd) - 1)
    medio = I64(1) << (shd - 1)
    sube = (resto > medio) | ((resto == medio) & ((mant_d & 1) == 1))
    mant = np.where(sh > 0, mant_d + sube, u << np.clip(-sh, 0, 7))
    p = p + (mant >> 8)
    mant = np.where(mant >> 8 != 0, mant >> 1, mant)
    ef = p + eo + 127
    r = (ef << 7) | (mant & 0x7F)
    r = np.where(ef >= 255, 0x7F80, r)
    r = np.where((ef <= 0) | (u == 0), 0, r)
    return (r | (neg.astype(I64) << 15)).astype(np.uint16)


def salida(g, xn):
    """g Q16 [T, 8192], xn bits bf16 [T, 8192] -> entrada bits bf16 [T, 2048]."""
    T = g.shape[0]
    C, n = sigmoide(g)
    neg, M, e = _bf16_campos(xn)
    P = (C * M).reshape(T, HC, HS)
    ex = (e - 164 - n).reshape(T, HC, HS)
    ex = np.where(P > 0, ex, CERO_EXP)
    emax = ex.max(axis=1, keepdims=True)
    mag = (P << GUARDA) >> np.minimum(emax - ex, 63)
    S = np.where(neg.reshape(T, HC, HS), -mag, mag).sum(axis=1)
    return a_bf16(S < 0, np.abs(S), emax[:, 0] - GUARDA - 2)


def sk41i_hc_compuerta(z, xn, U, eu):
    """z [T, >= 256] bits bf16, xn [T, 8192] bits bf16, (U, eu) = preparar_up(up).

    Devuelve entrada [T, 2048] en bits bf16."""
    partes = []
    for i in range(0, z.shape[0], 4):
        A, ea = activacion(z[i : i + 4, :RANGO])
        partes.append(salida(logits(A, ea, U, eu), xn[i : i + 4]))
    return np.concatenate(partes) if partes else np.zeros((0, HS), np.uint16)


# ---------------------------------------------------------------------------------
# Medicion del error (CPU). No es parte de la especificacion.
# ---------------------------------------------------------------------------------


def _f64(b):
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(
        np.float64
    )


def _bf(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)


def _sig(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def exacta(z, xn, up):
    """Referencia en fp64 sin redondeo final, con las entradas bf16 tal cual."""
    q = _f64(z[:, :RANGO]) / 4
    g = (q * _sig(q)) @ _f64(up).T
    c = _sig(g).reshape(-1, HC, HS)
    return (c * _f64(xn).reshape(-1, HC, HS)).mean(axis=1)


def camino_fork(z, xn, up):
    """El camino del fork: a y el logit pasan por bf16 entre kernels (resto en fp64)."""
    q = _f64(z[:, :RANGO]) / 4
    a = _f64(_bf(q * _sig(q)))
    g = _f64(_bf(a @ _f64(up).T))
    c = _sig(g).reshape(-1, HC, HS)
    return _bf((c * _f64(xn).reshape(-1, HC, HS)).mean(axis=1))


def _ulps(a, b):
    """Distancia en ulps de bf16 entre dos arreglos de bits (mismo signo o cero)."""
    def orden(x):
        x = np.asarray(x, np.uint16).astype(np.int64)
        return np.where(x >> 15 == 1, -(x & 0x7FFF), x)

    return np.abs(orden(a) - orden(b))


def medir(z, xn, up, nombre):
    """Una fila de la tabla de error por metodo, contra la exacta en fp64."""
    import sk41bf_emu

    U, eu = preparar_up(up)
    ref = exacta(z, xn, up)
    escala = np.sqrt(np.mean(ref**2))
    salidas = {
        "entero sk41i": sk41i_hc_compuerta(z, xn, U, eu),
        "float sk41bf": sk41bf_emu.sk41bf_hc_compuerta(z, xn, up),
        "fork (bf16 entre kernels)": camino_fork(z, xn, up),
        "bf16(exacta)": _bf(ref),
    }
    print(f"\n{nombre}: {z.shape[0]} filas, rms de la salida {escala:.4g}")
    print(f"  {'metodo':28s} {'max|e|/rms':>11s} {'rms(e)/rms':>11s} {'max rel':>9s}"
          f" {'>1ulp vs sk41bf':>16s} {'!= sk41bf':>10s}")
    fl = salidas["float sk41bf"]
    for k, s in salidas.items():
        e = _f64(s) - ref
        rel = np.abs(e) / np.maximum(np.abs(ref), escala * 1e-3)
        u = _ulps(s, fl)
        print(f"  {k:28s} {np.abs(e).max() / escala:11.3e} "
              f"{np.sqrt(np.mean(e**2)) / escala:11.3e} {rel.max():9.3e} "
              f"{np.mean(u > 1):16.2e} {np.mean(u > 0):10.2e}")
    return salidas


def _sinteticos(filas, semilla):
    g = np.random.default_rng(semilla)
    return (
        _bf(3 * g.standard_normal((filas, 272))),
        _bf(1.5 * g.standard_normal((filas, HC * HS))),
        _bf(0.25 * g.standard_normal((HC * HS, RANGO))),
    )


import candado_gpu  # noqa: E402
DATOS = str(candado_gpu.datos())
CAPAS_REALES = (4, 12, 20, 36)


def reales(capa, tokens=128):
    """HC de atencion de la capa con pesos reales y residuo capturado (base32).

    h = salida de la capa anterior (t/capas/base32/cNNp0.npy, ventana 0), xn = norma
    Gemma por stream con hc_norm, z = down(xn); cada uno redondeado a bf16 como en el
    fork. xn y z salen de h real, pero se recalculan aca (no son capturas)."""
    import torch
    from safetensors import safe_open

    pre = f"model.language_model.layers.{capa}.attn_hyper_connection."
    with safe_open(f"{DATOS}/q4-w4/capa_{capa:02d}.safetensors", "pt") as f:
        w, down, up = (
            f.get_tensor(pre + k).view(torch.int16).numpy().view(np.uint16)
            for k in ("hc_norm.weight", "input_mix_weight_down.weight",
                      "input_mix_weight_up.weight")
        )
    bits = lambda t: t  # noqa: E731
    h = np.load(f"{DATOS}/t/capas/base32/c{capa - 1:02d}p0.npy", mmap_mode="r")
    h = np.asarray(h[0, :tokens], np.float64).reshape(tokens, HC, HS)
    hn = h / np.sqrt(np.mean(h**2, axis=-1, keepdims=True) + 1e-6)
    xn = _bf((hn.reshape(tokens, -1) * (1 + _f64(bits(w)))).astype(np.float32))
    z = _bf((_f64(xn) @ _f64(bits(down)).T).astype(np.float32))
    return z, xn, bits(up).copy()


if __name__ == "__main__":
    import sys

    for filas in (1, 9, 36):
        medir(*_sinteticos(filas, 4100 + filas), f"sintetico (tests), {filas} filas")
    if "--reales" in sys.argv:
        for c in CAPAS_REALES:
            medir(*reales(c), f"REAL capa {c} attn_hc")
