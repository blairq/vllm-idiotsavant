"""Emulacion de sk59_ple_conv: la conv corta de la PLE de Qwen4 (decode y verificacion).

La suma de las 4 tomas es la del kernel bit a bit (productos de dos bf16 exactos en
fp32, sumas en fp32 en el orden k = 0..3, redondeo a bf16 al par); la SiLU se hace en
float64 y se redondea a bf16 (el kernel usa exp y division de fast-math: hasta 1 ulp
de bf16).

Estado por bloque en forma logica [D][CAP] (bits bf16 uint16). Filas: ``qsl`` (o una por
pedido), ``nacc`` (vuelta atras de upstream: ventana r..r+8 con r = nacc - 1), o
``ventana`` [R][9] (columnas explicitas: arbol compactado), ``padre`` [N] (arbol; nulo =
lista). ``ventana_siguiente`` arma la ventana del paso que sigue a partir del camino
aceptado, para lista y para arbol.
"""

import numpy as np

VEN = 9
DIL = 3
FMAX = 8
NULO = 0


def f32(bits):
    return (np.asarray(bits, np.uint32) << 16).view(np.float32)


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(nan, ((u >> 16) | 64).astype(np.uint16), r)


def silu_bf16(v_bits):
    v = f32(v_bits).astype(np.float64)
    return bf16((v / (1.0 + np.exp(-v))).astype(np.float32))


def lugares(i, padre_fila):
    """Lugares en la historia [9 de ventana, filas] de las tomas 0..3 de la fila i.

    ``padre_fila(j)`` da el padre de la fila j >= 1 (None = lista)."""
    h = VEN + i
    out = [0, 0, 0, h]
    for k in (2, 1, 0):
        for _ in range(DIL):
            if h > VEN and padre_fila is not None:
                h = VEN + padre_fila(h - VEN)
            else:
                h = max(h - 1, 0)
        out[k] = h
    return out


def sk59_emu(x, estado, w, sidx, qsl=None, nacc=None, ventana=None, padre=None,
             inicial=None, maxl=FMAX):
    """x bits [N, D], estado bits [B, D, CAP] (se copia), w bits [D, 4].

    Devuelve (salida bits [N, D], estado nuevo). Filas fuera de los pedidos: 0."""
    x = np.asarray(x, np.uint16)
    estado = np.array(estado, np.uint16, copy=True)
    N, D = x.shape
    R = len(sidx)
    out = np.zeros((N, D), np.uint16)
    wf = f32(w)
    for r in range(R):
        q0 = int(qsl[r]) if qsl is not None else r
        L = min(int(qsl[r + 1]) - q0, FMAX) if qsl is not None else 1
        if L <= 0:
            continue
        s = int(sidx[r])
        valido = s != NULO
        con_estado = valido and (inicial is None or bool(inicial[r]))
        off = min(max(int(nacc[r]) - 1, 0), maxl - 1) if nacc is not None else 0
        cols = (list(ventana[r]) if ventana is not None
                else list(range(off, off + VEN)))
        hb = np.zeros((VEN + FMAX, D), np.uint16)
        if con_estado:
            hb[:VEN] = estado[s][:, cols].T
        hb[VEN:VEN + L] = x[q0:q0 + L]
        hist = f32(hb)
        pf = (None if padre is None
              else (lambda j, q0=q0: int(padre[q0 + j])))
        for i in range(L):
            lg = lugares(i, pf)
            acc = np.zeros(D, np.float32)
            for k in range(4):
                acc = (acc + wf[:, k] * hist[lg[k]]).astype(np.float32)
            y = silu_bf16(bf16(acc))
            out[q0 + i] = 0 if (not valido and nacc is None) else y
        if valido:
            for j in range(VEN + L - 1):
                estado[s][:, j] = hb[j + 1]
    return out, estado


def ventana_siguiente(camino):
    """Columnas de la ventana del paso siguiente despues de aceptar ``camino`` (filas
    del paso, la 0 primero; en orden de raiz a hoja). Lista: camino = 0..m da m..m+8, la
    ventana de upstream con nacc = m + 1."""
    historia = list(range(VEN)) + [VEN + int(a) for a in camino]
    return [h - 1 for h in historia[-VEN:]]
