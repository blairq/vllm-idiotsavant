"""Emulacion entera de sk46_qsa_partes: sk45 partido en P piezas por token.

sk46_qsa_partes (vllm/idiotsavant/kernels/cuda/sk46_qsa_partes.cu) recorre la lista de
2051 indices de cada token en P piezas de TP tiles de 64 (la pieza p, los tiles
[p TP, min(p TP + TP, 33))). Esta emulacion hace la cuenta como el kernel, pieza por
pieza, y no llamando a sk45_emu, para que comparar las dos pruebe la union:

- fase 0: maximo de z por fila y XM de cada pieza (sus keys validas);
- fase 1: m y XM del token = max de las piezas; pesos, wp y O = wp . V de cada pieza con
  esos m y XM; O y S del token = suma entera de las piezas (en el kernel, red.add en
  int64: el orden de llegada no importa);
- epilogo de sk45 (H entera, signos, 1/S, bf16) sobre las sumas.

Con P = 1 es sk45 tal cual. Las funciones de direcciones, pesos y bf16 son las de
sk45_emu (importadas, no copiadas: es la misma especificacion).
"""

import importlib.util
import pathlib

import numpy as np

_AQUI = pathlib.Path(__file__).resolve().parent


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, _AQUI / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _cargar("sk45_emu")
TK, NT = 64, 33


def piezas(tp: int) -> int:
    """P para TP tiles por pieza."""
    if tp < 1:
        raise ValueError("TP >= 1")
    return -(-NT // tp)


def _fase0(q8, mq, k, skf, svb, val):
    """(m [8], XM) de una pieza; (MINIT, 0) si no tiene keys validas."""
    acc = q8.astype(np.int64) @ k.T
    z = np.where(val[None], (acc * skf[None]) >> R.ZSH, R.MINIT)
    m = z.max(1, initial=R.MINIT)
    ex = np.where(val, np.maximum(svb >> 10, 1), 0)
    return m, int(ex.max(initial=0))


def _fase1(q8, mq, k, v, skf, svb, val, m, xm):
    """(O int64 [8, 256] sin des-rotar, S int64 [8]) de una pieza, m y XM del token."""
    acc = q8.astype(np.int64) @ k.T
    z = np.where(val[None], (acc * skf[None]) >> R.ZSH, R.MINIT)
    t = np.clip(((m[:, None] - z) * mq[:, None] + 32768) >> 16, 0, R.TMAX)
    n, f = t >> 8, t & 255
    nn = np.minimum(n, 62)
    w = (R.TAB[f] + ((1 << nn) >> 1)) >> nn
    w = np.where(val[None] & (n < R.OCT), w, 0)
    e = svb >> 10
    sig = np.where(e > 0, 1024 | (svb & 1023), svb & 1023)
    sh = np.minimum(xm - np.maximum(e, 1) + 11, 63)
    wp = (w * sig[None] + (1 << (sh[None] - 1))) >> sh[None]
    if ((wp + 0x8080) >> 16).max(initial=0) > 127 or wp.min(initial=0) < 0:
        raise OverflowError("wp no entra en tres planos s8")
    return wp @ v, w.sum(1)


def _epilogo(o, s, xm):
    u = R.fwht(o) * R.signos()[None]
    bits = np.empty((R.G, R.QD), np.uint16)
    for r in range(R.G):
        sx = max(int(s[r]), 1)
        L = 64 - sx.bit_length()
        y = R.reciproco_q30((sx << L) >> 32)
        for dd in range(R.QD):
            a = abs(int(u[r, dd]))
            if a == 0:
                bits[r, dd] = 0
                continue
            p = 64 - a.bit_length()
            prod = ((a << p) * y) >> 32
            bits[r, dd] = R.a_bf16(prod, xm + L - p - 80, u[r, dd] < 0)
    return bits


def sk46_emu(q8, mqb, pool, idx, t2r, bt, bs, blk, tp, nb=None, sumas=False):
    """Bits bf16 [T, 8, 256] de sk46_qsa_partes con TP tiles por pieza.

    Mismos argumentos que `sk45_emu.sk45_emu` mas `tp`. Con `sumas=True` devuelve
    tambien, por token, la lista de (m, XM, O, S) de cada pieza (para las pruebas).
    """
    pool = np.ascontiguousarray(pool).view(np.int8).reshape(-1)
    nb = pool.size // blk if nb is None else nb
    mbs = R.magia_bs(bs)
    P = piezas(tp)
    t_tot = q8.shape[0]
    if idx.shape != (t_tot, R.NIDX) or q8.shape[1:] != (R.G, R.QD):
        raise ValueError("formas: q8 [T, 8, 256], idx [T, 2051]")
    mqb = mqb.astype(np.int64)
    out = np.zeros((t_tot, R.G, R.QD), np.uint16)
    detalle = []
    for t in range(t_tot):
        val, base, off = R._direcciones(idx[t], int(t2r[t]), bt, bs, blk, nb, mbs)
        k, v, skf, svb = R._juntar(pool, val, base, off, bs)
        cortes = [(p * tp * TK, min((p * tp + tp) * TK, R.NIDX)) for p in range(P)]
        f0 = [_fase0(q8[t], mqb[t], k[a:b], skf[a:b], svb[a:b], val[a:b])
              for a, b in cortes]
        m = np.max([x[0] for x in f0], 0)
        xm = max(x[1] for x in f0)
        f1 = [_fase1(q8[t], mqb[t], k[a:b], v[a:b], skf[a:b], svb[a:b], val[a:b], m, xm)
              for a, b in cortes]
        o = np.sum([x[0] for x in f1], 0, dtype=np.int64)
        s = np.sum([x[1] for x in f1], 0, dtype=np.int64)
        if np.abs(o).max(initial=0) >= 1 << 42:
            raise OverflowError("O fuera de la cota")
        out[t] = _epilogo(o, s, xm)
        detalle.append([(a[0], a[1], b[0], b[1]) for a, b in zip(f0, f1)])
    return (out, detalle) if sumas else out
