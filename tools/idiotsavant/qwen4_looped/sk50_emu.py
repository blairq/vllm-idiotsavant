"""Emulacion (numpy) de sk50_gdn_decode y sk50b_gdn_q8: especificacion de los kernels.

GDN de Qwen4 en decode: 16 cabezas K, 32 cabezas V, dimension 128, TP=1, de 1 a 9 tokens
nuevos por pedido (el aceptado mas hasta 8 de borrador) en cadena o en arbol. Hace las
mismas cuentas que vllm/idiotsavant/kernels/cuda/sk50_gdn_decode.cu y sk50b_gdn_q8.cu,
con las mismas operaciones y en el mismo orden. No necesita GPU ni torch.

Que calcula
-----------
La recurrencia del oraculo (transformers, torch_recurrent_gated_delta_rule), por cabeza
V ``hv`` y con la cabeza K ``hv // 2``::

    S <- e S ;  d = (v - S k) beta ;  S <- S + d k^T ;  o = S q

con ``k``, ``q`` normalizadas (l2, eps 1e-6), ``q`` por 128^-0.5,
``e = exp(-exp(A_log) softplus(a + dt_bias))`` y ``beta = sigmoid(b)``. El estado de
cada token sale del de SU padre (``padre[t]``, -1 = el estado del paso; la cadena es
``padre[t] = t - 1``). No se guarda un estado por nodo ni se rehacen ancestros: se usa
la forma cerrada del arbol (la del prototipo del dueno,
tests/proto/gdn_forma_cerrada.py), donde el arbol entra solo como coeficientes::

    d_t = beta_t (v_t - A_t (S k_t) - sum_j CRk[t,j] dr_j - sum_{i<t} CTk[t,i] d_i)
    o_t = A_t (S q_t) + sum_j CRq[t,j] dr_j + sum_{i<t} CTq[t,i] d_i + (k_t.q_t) d_t

``S`` es el estado que esta en memoria, ``dr_j`` las filas de cinta del camino aceptado
del paso anterior y los coeficientes son productos de ``e`` a lo largo del camino de
ancestros por los productos entre claves (matriz de Gram), cero si ``i`` no es ancestro.

Pasos (los mismos numeros que en el .cu)
----------------------------------------
[0] control: fila de cada token acotada con min/max, validez del pedido como mascara.
[1] prologo: ``k~ = fp16(k rsqrt(|k|^2 + 1e-6))``, ``q~`` igual por 128^-0.5, ``k~.q~``.
[2] escalares por cabeza V: ``e_t``, ``beta_t``; de la cinta, ``e`` de cada fila a
    reproducir, ``rho_j`` (producto de las ``e`` posteriores) y ``E_R``.
[3] tensor cores (m16n8k16, fp16 x fp16 -> fp32): ``U = S X^T`` por tile de 16 filas del
    estado y ``G = K X^T`` (Gram: 8 filas de cinta y los tokens 0..7), con ``X`` las 18
    columnas ``k~_0..8, q~_0..8``.
[4] caminos del arbol (``MX``: se sube por ``padre`` multiplicando ``e``), coeficientes.
[5] sistema triangular por fila del estado: ``d~_t = fp16(d_t)`` y ``o_t``.
[6] salida (SK-25 modo 0 con la compuerta de Qwen4): ``x = o (peso sigmoid(z))``,
    Hadamard de 128 por cabeza y norma RMS de ``o``. Escribe ``y`` en fp32.
[7] estado tras el token 0:
    ``S <- e_0 E_R S + sum_j e_0 rho_j dr_j kr_j^T + d~_0 k~_0^T``.
[8] cinta: fila ``t - 1`` = token ``t`` (1 <= t < T): ``k~_t``, ``d~_t`` y ``e_t``.
sk50b: maximo absoluto de la fila de 4096, int8 por token y su escala.

Precisiones
-----------
* fp16 en memoria: q, k, v, a, b, z (entradas), el estado y, en la cinta, ``k~`` y
  ``d~``.
* fp32 en memoria: A_log, dt_bias, peso de la norma, ``e`` de la cinta y la salida
  ``y``.
* fp32 en registros: todo lo demas, con redondeo IEEE al mas cercano operacion por
  operacion (``fma`` es una sola operacion). ``k~``, ``q~`` y ``d~`` son CANONICOS en
  fp16: se redondean una vez y esa version entra en todas las cuentas (son los operandos
  de los tensor cores) y va a la cinta.
* exp, softplus, sigmoide, 1/x y 1/sqrt son las cuentas ``*_det`` de abajo, hechas con
  fma, producto y suma: no dependen de la biblioteca ni del hardware.
* ``mma`` suma 16 productos exactos por paso; aca se modela con la suma en fp64 en orden
  de columna y UN redondeo a fp32 por paso. El orden y el redondeo de la HMMA real no
  estan especificados: es lo unico en que la GPU puede no coincidir bit a bit (entra en
  ``U`` y en la Gram, y de ahi en ``d~``, ``o``, el estado e ``y``). ``k~``, ``q~``,
  ``k~.q~``, ``e`` y ``beta`` no pasan por una mma: son exactos.
* El termino propio ``k~_t.q~_t`` sale siempre del prologo, nunca de la Gram: asi la
  cuenta de un token no depende de su posicion en el paso, y un arbol da bit a bit lo
  mismo que cada uno de sus caminos corrido como cadena.
* El kernel corre con FTZ: un operando o un resultado fp32 subnormal vale cero con su
  signo. Aca lo hacen ``mul``, ``suma`` y ``fma`` con el resultado y ``ftz`` con lo que
  se lee en fp32 (pasa cuando se multiplican varias ``e`` chicas: ``e`` llega a 1.8e-35).

Reproducir el camino aceptado en otro kernel (materializar un estado) es aplicar, en
orden, ``S <- e S + d~ k~^T`` con las filas de la cinta: sin productos con el estado.

Formas
------
``h`` [bloques, 32, 128 (v), 128 (k)] fp16 (el oraculo lo guarda traspuesto, [k, v]);
``cinta`` [slots, 8, 6208] uint16: ``k~`` [16, 128] fp16, ``d~`` [32, 128] fp16 y ``e``
[32] fp32 (dos palabras cada una); ``y`` [tokens, 4096] fp32.
"""

import numpy as np

H, HV, KD, VD = 16, 32, 128, 128
TMAX, TM = 9, 8
NVEC = 2 * TMAX
FILA = H * KD + HV * VD + 2 * HV
OFF_K, OFF_D, OFF_E = 0, H * KD, H * KD + HV * VD

_F = np.float32
EPS = _F(1e-6)
ESCALA_Q = _F(0.08838834764831845)
ABSMAX_MIN = _F(1e-10)
INV_127 = _F(1.0 / 127.0)
_UNO = _F(1.0)
_MIN_NORMAL = _F(2.0**-126)
_L32 = np.arange(32)
_L16 = np.arange(16)
# fila del tile (de 16) que resuelve el carril l: g + 8 (tq & 1), g = l >> 2, tq = l & 3
FILA_DE_CARRIL = (_L32 >> 2) + 8 * (_L32 & 1)
# signo de la Hadamard entre tiles de 16 filas: (-1)^popcount(w & w')
_SIGNO = np.array(
    [[1.0 - 2.0 * (bin(w & x).count("1") & 1) for x in range(8)] for w in range(8)],
    np.float32,
)


def a_f16(x):
    """cvt.rn.f16.f32 y vuelta: el valor fp16 mas cercano, en fp32."""
    with np.errstate(over="ignore"):
        return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def ftz(x):
    """Un fp32 subnormal pasa a cero con su signo (lo que hace ``.ftz``)."""
    x = np.asarray(x, np.float32)
    return np.where(np.abs(x) < _MIN_NORMAL, np.copysign(_F(0.0), x), x)


def mul(a, b):
    """mul.rn.ftz.f32."""
    return ftz(np.asarray(a, np.float32) * np.asarray(b, np.float32))


def suma(a, b):
    """add.rn.ftz.f32."""
    return ftz(np.asarray(a, np.float32) + np.asarray(b, np.float32))


def fma(a, b, c):
    """fma.rn.ftz.f32: producto exacto en fp64, suma redondeada a impar, fp32."""
    p = np.asarray(a, np.float32).astype(np.float64) * np.asarray(b, np.float32)
    c = np.asarray(c, np.float32).astype(np.float64)
    s = np.asarray(p + c)
    bb = s - p
    err = (p - (s - bb)) + (c - bb)
    par = (s.view(np.int64) & 1) == 0
    lado = np.where(err > 0, np.inf, -np.inf)
    s = np.where((err != 0) & par, np.nextafter(s, lado), s)
    return ftz(s.astype(np.float32))


def exp_det(t):
    """exp(t): t = k ln2 + r y Taylor de grado 7 en r (la de sk41). |t| <= 80."""
    t = np.minimum(np.maximum(np.asarray(t, np.float32), _F(-80.0)), _F(80.0))
    kf = np.rint(mul(t, _F(1.4426950408889634)))
    r = fma(kf, _F(-0.693145751953125), t)
    r = fma(kf, _F(-1.428606765330187e-06), r)
    p = _UNO / _F(5040.0)
    for den in (720.0, 120.0, 24.0, 6.0):
        p = fma(p, r, _UNO / _F(den))
    p = fma(p, r, _F(0.5))
    p = fma(p, r, _UNO)
    p = fma(p, r, _UNO)
    return mul(p, np.ldexp(_UNO, kf.astype(np.int32)).astype(np.float32))


def rec_det(d):
    """1/d para d >= 1: semilla por resta de bits y 3 pasos de Newton (la de sk41)."""
    d = np.asarray(d, np.float32)
    y = (np.int32(0x7EF311C7) - d.view(np.int32)).view(np.float32)
    for _ in range(3):
        y = fma(y, fma(-d, y, _UNO), y)
    return y


def rsqrt_det(x):
    """1/sqrt(x) para x > 0 normal: semilla por bits y 3 pasos de Newton."""
    x = np.asarray(x, np.float32)
    y = (np.int32(0x5F3759DF) - (x.view(np.int32) >> 1)).view(np.float32)
    nhx = mul(x, _F(-0.5))
    for _ in range(3):
        y = mul(y, fma(mul(nhx, y), y, _F(1.5)))
    return y


def softplus_det(x):
    """log(1 + exp(x)) = max(x, 0) + 2 atanh(s), s = u / (2 + u), u = exp(-|x|)."""
    x = np.asarray(x, np.float32)
    u = exp_det(-np.abs(x))
    s = mul(u, rec_det(suma(u, _F(2.0))))
    w = mul(s, s)
    p = _UNO / _F(15.0)
    for den in (13.0, 11.0, 9.0, 7.0, 5.0, 3.0):
        p = fma(p, w, _UNO / _F(den))
    p = fma(p, w, _UNO)
    return fma(mul(s, _F(2.0)), p, np.maximum(x, _F(0.0)))


def sigmoide_det(x):
    return rec_det(suma(exp_det(-np.asarray(x, np.float32)), _UNO))


def suma_warp(v):
    """Mariposa de shfl_xor 16, 8, 4, 2, 1 sobre los 32 carriles del ultimo eje."""
    v = np.asarray(v, np.float32)
    for m in (16, 8, 4, 2, 1):
        v = suma(v, v[..., _L32 ^ m])
    return v[..., 0]


def mma(a, b):
    """``C[m, n] = sum_k a[m, k] b[n, k]`` como 8 pasos m16n8k16 por tile (modelo).

    El paso ``2 cc + p`` suma las columnas ``32 cc + 8 tq + 4 p + (0..3)``, tq = 0..3
    (k permutado igual en los dos operandos, como sk28_anillo), en ese orden, en fp64, y
    redondea una vez a fp32.
    """
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    c = np.zeros((a.shape[0], b.shape[0]), np.float32)
    for cc in range(4):
        for p in range(2):
            acc = c.astype(np.float64)
            for tq in range(4):
                for i in range(4):
                    col = 32 * cc + 8 * tq + 4 * p + i
                    acc += np.multiply.outer(a64[:, col], b64[:, col])
            c = acc.astype(np.float32)
    return c


def _suma4(p):
    return suma(suma(suma(p[:, 0], p[:, 1]), p[:, 2]), p[:, 3])


def normalizar(x, escala=None):
    """[1] l2 de 128 fp16 (el carril l tiene 4l..4l+3), por ``escala``, a fp16."""
    x = x.astype(np.float32).reshape(32, 4)
    r = rsqrt_det(suma(suma_warp(_suma4(mul(x, x))), EPS))
    if escala is not None:
        r = mul(r, escala)
    return a_f16(mul(x, r)).reshape(KD)


def punto(x, y):
    """[1] producto de dos vectores canonicos de 128, con la reduccion del warp."""
    return suma_warp(_suma4(mul(x, y).reshape(32, 4)))


def cinta_k(cinta, slot, fila, ih):
    """Vista fp16 [128] de ``k~`` de la cabeza K ``ih`` en una fila de la cinta."""
    return cinta[slot, fila, OFF_K + ih * KD : OFF_K + (ih + 1) * KD].view(np.float16)


def cinta_d(cinta, slot, fila, hv):
    """Vista fp16 [128] de ``d~`` de la cabeza V ``hv`` en una fila de la cinta."""
    return cinta[slot, fila, OFF_D + hv * VD : OFF_D + (hv + 1) * VD].view(np.float16)


def cinta_e(cinta, slot, fila):
    """Vista fp32 [32] de ``e`` (una por cabeza V) en una fila de la cinta."""
    return cinta[slot, fila, OFF_E:].view(np.float32)


def caminos(ee, pp):
    """[4] ``MX[t, c]``: producto de ``e`` desde el nodo ``c`` (sin el) hasta ``t``.

    Nodo 0 = el estado del paso, nodo ``i + 1`` = token ``i``; ``MX[t, 0]`` es el
    producto de todo el camino y vale 0 lo que no es ancestro de ``t``. Diez pasos
    fijos: al llegar a la raiz se queda ahi (``ee[0] = 1``, ``pp[0] = 0``).
    """
    mx = np.zeros((TMAX, TMAX + 1), np.float32)
    for t in range(TMAX):
        c, acc = t + 1, _UNO
        for _ in range(TMAX + 1):
            mx[t, c] = acc
            acc = mul(acc, ee[c])
            c = pp[c]
    return mx


def _salida(o, x):
    """[6] ``o``, ``x`` [9, 128] -> y [9, 128]: Hadamard de x por la norma RMS de o."""
    xw = x.reshape(TMAX, 8, 16)
    for m in (1, 2, 4, 8):
        otro = xw[..., _L16 ^ m]
        xw = suma(otro, np.where(_L16 & m, -xw, xw))
    rot = np.empty_like(xw)
    for w in range(8):
        acc = _SIGNO[w, 0] * xw[:, 0]
        for x_ in range(1, 8):
            acc = suma(acc, _SIGNO[w, x_] * xw[:, x_])
        rot[:, w] = acc
    # suma de cuadrados: cada fila esta en dos carriles del warp (da el doble)
    o2 = mul(o, o).reshape(TMAX, 8, 16)
    parcial = suma_warp(o2[..., FILA_DE_CARRIL])
    tot = parcial[:, 0]
    for w in range(1, 8):
        tot = suma(tot, parcial[:, w])
    rsn = mul(rsqrt_det(suma(mul(tot, _F(1.0 / 256.0)), EPS)), ESCALA_Q)
    return mul(rot, rsn[:, None, None]).reshape(TMAX, VD)


def gdn_decode(
    A_log, dt_bias, peso, a, b, q, k, v, z, h, cu, sidx, nacc, slots, camino, padre,
    cinta, y,
):  # fmt: skip
    """Un lanzamiento de sk50_gdn_decode (grilla (16, N)). Modifica h, cinta e y.

    Args:
        A_log, dt_bias: [32] fp32. peso: [128] fp32, peso de la norma con compuerta.
        a, b: [tokens, 32] fp16. q, k: [tokens, 16, 128] fp16 (salida de la conv).
        v, z: [tokens, 32, 128] fp16.
        h: estado [bloques, 32, 128, 128] fp16; el pedido n usa el bloque sidx[n].
        cu: [N + 1] primera fila de cada pedido. nacc: aceptados del paso anterior
            contando el token 0 (se reproducen nacc - 1 filas de cinta).
        slots: slot de cinta de cada pedido. camino: [slots, 8], fila de cinta del
            j-esimo aceptado. padre: [tokens], padre local de cada token (-1 = raiz).
        cinta: [slots, 8, FILA] uint16. y: [tokens, 4096] fp32, salida.

    Returns:
        ``o`` [tokens, 32, 128] fp32, la salida de la recurrencia antes de la norma
        (el kernel no la escribe; sirve para comparar con el oraculo).
    """
    A_log, dt_bias, peso = ftz(A_log), ftz(dt_bias), ftz(peso)
    o_dep = np.zeros((a.shape[0], HV, VD), np.float32)
    for n in range(len(cu) - 1):
        # [0] control. El kernel hace la cuenta igual con un pedido invalido (indices
        # acotados) y no guarda nada; aca se saltea.
        bos, eos, s = int(cu[n]), int(cu[n + 1]), int(sidx[n])
        nt = eos - bos
        if s <= 0 or nt <= 0:
            continue
        nr = min(max(int(nacc[n]) - 1, 0), TM)
        slot = max(int(slots[n]), 0)
        filas = [max(min(bos + t, eos - 1), 0) for t in range(TMAX)]
        jj = [int(camino[slot, j]) & (TM - 1) for j in range(TM)]
        vale = np.array([j < nr for j in range(TM)])
        # nodo 0 = raiz; el token 0 siempre cuelga de la raiz
        pp = [0] + [min(max(int(padre[filas[t]]) + 1, 0), t) for t in range(TMAX)]
        for ih in range(H):
            # [1] vectores canonicos
            kt = np.stack([normalizar(k[filas[t], ih]) for t in range(TMAX)])
            qt = np.stack([normalizar(q[filas[t], ih], ESCALA_Q) for t in range(TMAX)])
            kq = np.array([punto(kt[t], qt[t]) for t in range(TMAX)], np.float32)
            xb = np.concatenate([kt, qt])
            kr = np.stack(
                [cinta_k(cinta, slot, jj[j], ih).astype(np.float32) for j in range(TM)]
            )
            kr = np.where(vale[:, None], kr, _F(0))
            # [3] Gram: filas 0..7 = cinta, 8..15 = tokens 0..7
            gr = mma(np.concatenate([kr, kt[:8]]), xb)
            for hvl in range(2):
                hv = 2 * ih + hvl
                # [2] escalares
                nea = mul(exp_det(A_log[hv]), _F(-1.0))
                av = np.array([a[filas[t], hv] for t in range(TMAX)], np.float32)
                e = exp_det(mul(nea, softplus_det(suma(av, dt_bias[hv]))))
                bv = np.array([b[filas[t], hv] for t in range(TMAX)], np.float32)
                beta = sigmoide_det(bv)
                ee = np.concatenate([[_UNO], e]).astype(np.float32)
                er = np.array(
                    [cinta_e(cinta, slot, jj[j])[hv] for j in range(TM)], np.float32
                )
                er = np.where(vale, ftz(er), _UNO)
                rho = np.ones(TM, np.float32)
                for j in range(TM - 2, -1, -1):
                    rho[j] = mul(rho[j + 1], er[j + 1])
                e_r = mul(rho[0], er[0])
                rho = np.where(vale, rho, _F(0))
                # [4] caminos y coeficientes
                mx = caminos(ee, pp)
                c_a = mul(mx[:, 0], e_r)
                pr = mul(mx[:, 0][:, None], rho[None, :])
                crk = mul(pr, gr[:8, :TMAX].T)
                crq = mul(pr, gr[:8, TMAX:].T)
                ctk = mul(mx[:, 1:9], gr[8:, :TMAX].T)
                ctq = mul(mx[:, 1:9], gr[8:, TMAX:].T)
                c0 = mul(ee[1], e_r)
                w3 = mul(ee[1], rho)
                # [3] productos con el estado
                sm = h[s, hv].astype(np.float32)
                u = mma(sm, xb)
                dr = np.stack(
                    [
                        cinta_d(cinta, slot, jj[j], hv).astype(np.float32)
                        for j in range(TM)
                    ]
                )
                dr = np.where(vale[:, None], dr, _F(0))
                vt = np.stack([v[filas[t], hv] for t in range(TMAX)]).astype(np.float32)
                zt = np.stack([z[filas[t], hv] for t in range(TMAX)]).astype(np.float32)
                # [5] sistema triangular, las 128 filas a la vez
                dt = np.zeros((TMAX, VD), np.float32)
                o = np.zeros((TMAX, VD), np.float32)
                for t in range(TMAX):
                    acc = fma(-c_a[t], u[:, t], vt[t])
                    for j in range(TM):
                        acc = fma(-crk[t, j], dr[j], acc)
                    for i in range(t):
                        acc = fma(-ctk[t, i], dt[i], acc)
                    dt[t] = a_f16(mul(beta[t], acc))
                    acc = mul(c_a[t], u[:, TMAX + t])
                    for j in range(TM):
                        acc = fma(crq[t, j], dr[j], acc)
                    for i in range(t):
                        acc = fma(ctq[t, i], dt[i], acc)
                    o[t] = fma(kq[t], dt[t], acc)
                # [6] salida
                yy = _salida(o, mul(o, mul(peso[None, :], sigmoide_det(zt))))
                # [7] estado tras el token 0
                sn = mul(sm, c0)
                for j in range(TM):
                    sn = fma(mul(w3[j], dr[j])[:, None], kr[j][None, :], sn)
                sn = fma(dt[0][:, None], kt[0][None, :], sn)
                with np.errstate(over="ignore"):
                    h[s, hv] = sn.astype(np.float16)
                # guardas con mascara: solo los tokens validos
                for t in range(nt):
                    y[filas[t], hv * VD : (hv + 1) * VD] = yy[t]
                    o_dep[filas[t], hv] = o[t]
                # [8] cinta
                for t in range(1, nt):
                    cinta_d(cinta, slot, t - 1, hv)[:] = dt[t].astype(np.float16)
                    cinta_e(cinta, slot, t - 1)[hv] = e[t]
            for t in range(1, nt):
                cinta_k(cinta, slot, t - 1, ih)[:] = kt[t].astype(np.float16)
    return o_dep


def rec_q8(d):
    """1/d para d > 0 normal (sk50b): la semilla de ``rec_det`` y 4 pasos de Newton."""
    d = np.asarray(d, np.float32)
    y = (np.int32(0x7EF311C7) - d.view(np.int32)).view(np.float32)
    for _ in range(4):
        y = fma(y, fma(-d, y, _UNO), y)
    return y


def gdn_q8(y, gscale):
    """sk50b_gdn_q8: int8 por token de la fila de 4096 y su escala.

    ``absmax = max(max|y|, 1e-10)``, ``q = rint(y * (127 * rec_q8(absmax)))`` (al par) y
    ``esc = (absmax * (1/127)) * gscale``: ``q * esc`` aproxima ``y * gscale``.

    Returns:
        (q int8 [tokens, 4096], esc fp32 [tokens]).
    """
    y = ftz(y)
    absmax = np.maximum(np.abs(y).max(axis=1), ABSMAX_MIN)
    mult = mul(_F(127.0), rec_q8(absmax))
    q8 = np.rint(mul(y, mult[:, None])).astype(np.int32).astype(np.int8)
    return q8, mul(mul(absmax, INV_127), ftz(gscale))


def reproducir(s, cinta, slot, filas, hv):
    """Aplica filas de la cinta a un estado [128, 128] fp32 de la cabeza V ``hv``.

    Es la regla con que otro kernel materializa el estado de un camino aceptado.
    """
    s = np.asarray(s, np.float32)
    for f in filas:
        e = cinta_e(cinta, slot, f)[hv]
        d = cinta_d(cinta, slot, f, hv).astype(np.float32)
        kk = cinta_k(cinta, slot, f, hv // 2).astype(np.float32)
        s = fma(d[:, None], kk[None, :], mul(s, e))
    return s


def cadena(nt):
    """``padre`` de una cadena de ``nt`` tokens."""
    return np.arange(-1, nt - 1, dtype=np.int32)
