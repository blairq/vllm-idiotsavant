"""Especificacion de SK-71: el GDN de Qwen4 con 1 a 8 filas por pedido (verificacion de
DFlash2 en cadena o en arbol; T = 1 es el decode de siempre), TP=2, bf16, estado fp32.

Lo que hace el fork hoy con varias filas (qwen_gdn_linear_attn.py:1397-1411 y
gdn_cinta.py, PN122) y que esta emulacion fija:

- Conv: el estado tiene L = 3 + K columnas (K = num_spec) y cada paso trae T = K + 1
  filas (el servidor verifica siempre K borradores; sin especular, K = 0 y T = 1). Con
  ``nacc`` aceptados en el paso anterior, la ventana del token 0 son las columnas
  ``nacc - 1 .. nacc + 1``; despues el estado queda ``viejo[nacc], viejo[nacc + 1]`` y
  los T tokens. Con arbol, la ventana de la raiz son las 3 ultimas entradas del camino
  aceptado (columnas 0, 1 y 2 + fila de cada aceptado) (lo de _causal_conv1d_update_kernel con IS_SPEC_DECODING, que solo es
  correcto con T = L - 2).
- Recurrencia: el estado guardado es el de DESPUES del token 0 del paso anterior. Se
  reproducen ``nacc - 1`` filas de la cinta (los tokens 1.. aceptados del paso
  anterior), se procesan los T tokens, se guarda el estado tras el token 0 y la cinta
  de los tokens 1..T-1.
- Diferencia con PN122: la fila de cinta guarda ``k~`` (fp32), ``v`` (bf16 en fp32),
  ``e = exp(g)`` y ``beta`` ya calculados (PN122 guarda g y rehace exp). Asi rehacer
  una fila hace las MISMAS operaciones que procesar ese token, y verificar T filas da
  bit a bit lo que dan T pasos de 1 fila (test_sk71_emu.py, tolerancia 0).

Cuentas por token: las de sk70_emu (mismas funciones, mismo orden).

Formas: qkvz [T, sq] uint16 (q | k | v | z, b | a desde 6144); cs [bloques, 4096, L]
uint16; st [bloques, 16, 128, 128] fp32; cinta [slots, K, FILA] fp32 con
FILA = 8*128 + 16*128 + 2*16 (k~ | v | e | beta).
"""

import importlib.util
import pathlib

import numpy as np

_ruta = pathlib.Path(__file__).resolve().parent / "sk70_emu.py"
_spec = importlib.util.spec_from_file_location("sk70_emu_base", _ruta)
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

H, NV, KD, VD, DIM = E.H, E.NV, E.KD, E.VD, E.DIM
OFF_K, OFF_V, OFF_Z, OFF_BA = E.OFF_K, E.OFF_V, E.OFF_Z, 6144
TMAX = 8
FILA = H * KD + NV * VD + 2 * NV
F_V, F_E, F_B = H * KD, H * KD + NV * VD, H * KD + NV * VD + NV
mul, suma, fma = E.mul, E.suma, E.fma


def _regla(s, k, v, e, beta):
    """Un paso de la regla delta para una cabeza V: s [128 v, 128 k] (como en sk70_emu:
    caida, h.k por fila, d, actualizacion). Devuelve el estado nuevo."""
    a = mul(s.reshape(VD, 32, 4), e)
    k4 = k.reshape(32, 4)
    hk = E.suma_warp(E.suma4(mul(a, k4)))
    d = mul(suma(v, -hk), beta)
    return fma(d[:, None, None], k4, a).reshape(VD, KD)


def _salida(s, q, z, nw):
    """o = S q~, redondeado a bf16, y la norma con compuerta (como sk70_emu)."""
    o = E.redondear_bf(E.suma_warp(E.suma4(mul(s.reshape(VD, 32, 4), q.reshape(32, 4)))))
    sq = E.suma_warp(mul(o, o).reshape(4, 32))
    var = mul(suma(suma(suma(sq[0], sq[1]), sq[2]), sq[3]), E.INV_VD)
    rstd = E.rsqrt_det(suma(var, E.EPS))
    return E.a_bf(mul(mul(mul(o, rstd), nw), E.sigmoide_det(z)))


def paso(qkvz, cw, cs, st, cinta, blq, slot, camino, nega, dtb, nw, padre=None):
    """Un pedido de T = len(qkvz) filas (1 <= T <= 8). Actualiza cs[blq], st[blq] y
    cinta[slot]; devuelve y [T, 16, 128] uint16.

    ``camino``: filas (>= 1) del paso ANTERIOR que se aceptaron despues de su fila 0,
    en orden (vacio en el primer paso y sin especular; en cadena, 1..nacc-1).
    ``padre``: padre local de cada fila; la fila 0 es la raiz (-1). None = cadena
    (padre[t] = t - 1). Con arbol, cada fila toma el estado de conv y de recurrencia
    de su padre; el estado guardado es el de la fila 0 y la cinta guarda las filas
    1..T-1, de donde el paso siguiente reproduce el camino aceptado.
    """
    T, L = qkvz.shape[0], cs.shape[2]
    padre = list(range(-1, T - 1)) if padre is None else list(padre)
    # de 1 a L - 2 filas: K + 1 en la verificacion entera, menos con borradores
    # recortados o sin borradores (PN122); el camino es del paso ANTERIOR, que pudo
    # traer mas filas que este
    assert 1 <= T <= min(TMAX, L - 2)
    assert len(padre) == T and padre[0] == -1
    assert all(-1 <= padre[t] < t for t in range(T)) and all(padre[t] >= 0
                                                            for t in range(1, T))
    assert all(1 <= c <= L - 3 for c in camino) and len(camino) <= cinta.shape[1]
    y = np.zeros((T, NV, VD), np.uint16)
    if blq <= 0:
        return y
    viejo = cs[blq].copy()
    x = qkvz[:, :DIM]
    # ventana de la raiz: las 3 ultimas entradas del camino aceptado del paso anterior
    cols = [0, 1, 2] + [2 + c for c in camino]
    raiz = [viejo[:, c] for c in cols[-3:]]
    ventana, xc = [None] * T, np.zeros((T, DIM), np.float32)
    for t in range(T):
        w = raiz if padre[t] < 0 else ventana[padre[t]][1:] + [x[padre[t]]]
        ventana[t] = w
        xc[t] = E.conv_silu(cw, w[0], w[1], w[2], x[t])
    nuevo = viejo.copy()
    nuevo[:, 0], nuevo[:, 1] = raiz[1], raiz[2]
    nuevo[:, 2:2 + T] = x.T
    cs[blq] = nuevo
    filas_prev = cinta[slot, [c - 1 for c in camino]].copy()
    for hv in range(NV):
        h = hv // 2
        s0 = st[blq, hv].copy()
        for f in filas_prev:  # [1] reproducir lo aceptado del paso anterior
            s0 = _regla(s0, f[h * KD:(h + 1) * KD], f[F_V + hv * VD:F_V + (hv + 1) * VD],
                        f[F_E + hv], f[F_B + hv])
        estados = [None] * T
        for t in range(T):  # [2] las T filas, cada una sobre el estado de su padre
            q = E.l2(xc[t, h * KD:(h + 1) * KD], E.ESCALA_Q)
            k = E.l2(xc[t, OFF_K + h * KD:OFF_K + (h + 1) * KD], E.UNO)
            v = xc[t, OFF_V + hv * VD:OFF_V + (hv + 1) * VD]
            g = mul(nega[hv], E.softplus_det(suma(E.bf(qkvz[t, OFF_BA + NV + hv]),
                                                  dtb[hv])))
            e, beta = E.exp_det(g), E.sigmoide_det(E.bf(qkvz[t, OFF_BA + hv]))
            estados[t] = _regla(s0 if padre[t] < 0 else estados[padre[t]], k, v, e, beta)
            z = E.bf(qkvz[t, OFF_Z + hv * VD:OFF_Z + (hv + 1) * VD])
            y[t, hv] = _salida(estados[t], q, z, nw)
            if t == 0:
                st[blq, hv] = estados[0]
            else:
                f = cinta[slot, t - 1]
                f[h * KD:(h + 1) * KD] = k
                f[F_V + hv * VD:F_V + (hv + 1) * VD] = v
                f[F_E + hv], f[F_B + hv] = e, beta
    return y
