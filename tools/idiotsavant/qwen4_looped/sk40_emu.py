"""Emulacion (numpy) de sk40_hc_norma y sk40b_hc_norma_at: es su especificacion.

Lectura de la hyper-connection de Qwen4, primera parte: aplica al residuo la escritura
pendiente de la subcapa anterior y calcula la norma por stream de la subcapa que lee.

    o      = sum_e p[e] * y[e]              (sk40: 8 expertos ruteados + el compartido)
    o      = y                              (sk40b: salida de la atencion o del GDN)
    g[s]   = 2 * sigmoide(iny[s] / 4)
    ho     = fp16(h + o * g[s])             por stream s, canal c
    xn     = fp16(ho * rs[s] * (1 + w))     rs[s] = 1 / sqrt(media_c(ho^2) + eps)

Cada paso es una instruccion del .cu con redondeo IEEE al mas cercano (los intrinsecos
__fmaf_rn, __fmul_rn y __fadd_rn salen en el PTX como fma.rn, mul.rn y add.rn), en el
mismo orden. La exponencial, el reciproco y la raiz inversa son cuentas propias hechas
con esas tres operaciones (exp_det, rec_det, rsq_det): nada de exp, division ni rsqrt
de la placa. Por eso el kernel se compara con esto bit a bit, sin tolerancia. La unica
diferencia posible es FTZ: el kernel lleva a cero un intermedio fp32 subnormal
(< 1.2e-38) y numpy no.

Precisiones: h, y, iny, w, ho y xn se guardan en fp16; p y todo intermedio, en fp32.
La norma se calcula sobre ho ya redondeado a fp16, asi la escritura demorada da lo
mismo que escribir el residuo y leerlo despues.

Pasos (los numeros estan en los comentarios de sk40_hc_norma.cu / sk40b_hc_norma_at.cu):

    1. o: cadena de fma sobre e = 0..8 desde 0 (sk40) o conversion de y (sk40b)
    2. g[s] = r + r con r = rec_det(1 + exp_det(-iny[s] * 0.25))
    3. ho = fp16(fma(o, g[s], h))
    4. suma de cuadrados de ho por stream: cadena de fma sobre los 8 canales del hilo,
       arbol xor (16, 8, 4, 2, 1) sobre los 32 lanes, arbol xor (4, 2, 1) sobre 8 warps
    5. rs[s] = rsq_det(ss * (1/2048) + eps)
    6. xn = fp16(fma(t, w, t)) con t = ho * rs[s]

Organizacion del kernel que fija el orden de las sumas: 256 hilos por fila, el hilo i
lleva los canales 8i..8i+7 de los 4 streams.

    python tools/idiotsavant/qwen4_looped/sk40_emu.py        # error de las tres cuentas
"""

import numpy as np

F16, F32 = np.float16, np.float32
HS, HC, NE = 2048, 4, 9

LOG2E = F32(1.4426950408889634)
LN2_A = F32(0.693145751953125)
LN2_B = F32(1.428606765330187e-06)
COEF = tuple(F32(1) / F32(d) for d in (5040, 720, 120, 24, 6, 2, 1, 1))
T_MAX = F32(80)


def fma32(a, b, c):
    """fma.rn.f32 exacta: producto exacto en double y suma con redondeo a impar."""
    a = np.asarray(a, F32).astype(np.float64)
    b = np.asarray(b, F32).astype(np.float64)
    c = np.asarray(c, F32).astype(np.float64)
    p = a * b
    s = p + c
    v = s - p
    err = (p - (s - v)) + (c - v)
    par = (s.view(np.int64) & 1) == 0
    vecino = np.nextafter(s, np.where(err > 0, np.inf, -np.inf))
    return np.where((err != 0) & par, vecino, s).astype(F32)


def exp_det(t):
    """exp(t) en fp32 solo con operaciones IEEE: 2^k por un polinomio de grado 7."""
    t = np.minimum(np.maximum(np.asarray(t, F32), -T_MAX), T_MAX)
    k = np.rint(t * LOG2E)
    r = fma32(k, -LN2_A, t)
    r = fma32(k, -LN2_B, r)
    p = np.full_like(r, COEF[0])
    for c in COEF[1:]:
        p = fma32(p, r, c)
    dos_k = ((k.astype(np.int32) + 127) << 23).view(F32)
    return p * dos_k


def rec_det(d):
    """1/d para d >= 1: semilla por resta de bits (error 5 %) y 3 pasos de Newton."""
    d = np.ascontiguousarray(d, F32)
    y = (np.int32(0x7EF311C7) - d.view(np.int32)).view(F32)
    for _ in range(3):
        y = fma32(y, fma32(-d, y, F32(1)), y)
    return y


def rsq_det(x):
    """1/sqrt(x), x > 0: semilla por resta de bits (error 3 %) y 3 pasos de Newton."""
    x = np.ascontiguousarray(x, F32)
    y = (np.int32(0x5F3759DF) - (x.view(np.int32) >> 1)).view(F32)
    medio = x * F32(0.5)
    for _ in range(3):
        y = y * fma32(-(medio * y), y, F32(1.5))
    return y


def red_xor(v, mascaras):
    """Reduccion por suma con mariposas xor: en cada etapa v[i] += v[i ^ m]."""
    idx = np.arange(v.shape[-1])
    for m in mascaras:
        v = v + v[..., idx ^ m]
    return v[..., 0]


def _inyectar_y_normar(h, o, iny, w, eps):
    filas = h.shape[0]
    q = iny.astype(F32) * F32(0.25)
    r = rec_det(F32(1) + exp_det(-q))
    g = r + r
    hf = h.astype(F32).reshape(filas, HC, HS)
    ho = fma32(o[:, None, :], g[:, :, None], hf).astype(F16)
    v = ho.astype(F32)
    hilos = v.reshape(filas, HC, 8, 32, 8)
    ss = np.zeros(hilos.shape[:-1], F32)
    for j in range(8):
        ss = fma32(hilos[..., j], hilos[..., j], ss)
    ss = red_xor(red_xor(ss, (16, 8, 4, 2, 1)), (4, 2, 1))
    rs = rsq_det(ss * F32(1 / HS) + F32(eps))
    t = v * rs[:, :, None]
    xn = fma32(t, w.astype(F32).reshape(HC, HS), t).astype(F16)
    return ho.reshape(filas, HC * HS), xn.reshape(filas, HC * HS)


def sk40_hc_norma(h, y, p, iny, w, eps):
    """Forma MoE. h [T, 8192] fp16, y [T, 9, 2048] fp16 (8 ruteados y el compartido),
    p [T, 9] fp32, iny [T, 4] fp16, w [8192] fp16. Devuelve (ho, xn) [T, 8192] fp16."""
    o = np.zeros((h.shape[0], HS), F32)
    for e in range(NE):
        o = fma32(p[:, e, None], y[:, e, :].astype(F32), o)
    return _inyectar_y_normar(h, o, iny, w, eps)


def sk40b_hc_norma_at(h, y, iny, w, eps):
    """Forma atencion/GDN: y [T, 2048] fp16. Con y = 0 no hay escritura pendiente."""
    return _inyectar_y_normar(h, y.astype(F32), iny, w, eps)


def main():
    t = np.linspace(-80, 80, 2_000_001).astype(F32)
    d = np.exp(np.linspace(0, 80, 2_000_001)).astype(F32)
    x = np.exp(np.linspace(-14, 22, 2_000_001)).astype(F32)
    casos = (
        ("exp_det", exp_det(t), np.exp(t.astype(np.float64))),
        ("rec_det", rec_det(d), 1 / d.astype(np.float64)),
        ("rsq_det", rsq_det(x), 1 / np.sqrt(x.astype(np.float64))),
    )
    for nombre, v, ref in casos:
        rel = np.abs(v.astype(np.float64) - ref) / ref
        print(f"{nombre} contra double: error relativo maximo {rel.max():.2e}")


if __name__ == "__main__":
    main()
