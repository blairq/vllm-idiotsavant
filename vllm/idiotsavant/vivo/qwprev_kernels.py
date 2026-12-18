# SPDX-License-Identifier: Apache-2.0
"""Kernels de la cola del Qwen4 para las senales ``qw_*`` de la capa (``qwprev.py``;
la referencia en torch esta alli). Fuera de los grafos, en todos los rangos, sin
sincronizar.

* ``qwprev_fila_kernel``: despues de ``rechazo_lse_kernel`` con ``ARG`` (maximo,
  suma de exp e indice del maximo por tramo del vocabulario), por fila de los
  logits del borrador: lse, la log p de los 16 candidatos de su posicion (la misma
  cuenta que ``rechazo_lp_kernel``) y el token mas probable con su log p, a la
  fila ``(ranura, fuente, paso)`` de lo provisorio (fuente 0: la cadena; 1: las
  hojas del arbol, en la posicion siguiente a su nodo) y la marca de fila escrita.
* ``qwprev_paso_kernel``: al verificar, por fila del lote: las filas de la cadena
  i = ns + j (i < nb y escritas en este paso) pasan a lo guardado de la ranura en
  j, ``n`` = cuantas seguidas desde j = 0; con el arbol (``ARBOL``), nb = largo
  de la cadena y, con la hoja del nodo del corte no aceptada, la fila de esa hoja
  (paso tau + 1) a la fuente extra de j = 0. Suma el control (filas, tokens, log p
  cuantizada, mas probable) y borra las marcas de lo provisorio de la ranura.
"""

from vllm.idiotsavant.vivo.corrector_kernels import _fila_borrador
from vllm.triton_utils import tl, triton

ENTERO_MAX = tl.constexpr(2147483647)
# log p cuantizada del control: trunc(max(lp, -1000) * 1024) en int64
PISO = tl.constexpr(-1000.0)
ESCALA = tl.constexpr(1024.0)


@triton.jit(do_not_specialize=["xs0", "V", "NREQ", "ks0", "ks1"])
def qwprev_fila_kernel(x_ptr, xs0, V, cu_ptr, NREQ, est_ptr, paso_ptr, part_ptr,
                       arg_ptr, cache_ptr, ks0, ks1, stok_ptr, slp_ptr, stop_ptr,
                       stoplp_ptr, sok_ptr, FUENTE: tl.constexpr, P: tl.constexpr,
                       K: tl.constexpr, NPART: tl.constexpr, BR: tl.constexpr):
    j = tl.program_id(0).to(tl.int64)
    borr, e, p = _fila_borrador(j, cu_ptr, NREQ, est_ptr, paso_ptr, P, BR)
    if borr:
        ot = tl.arange(0, NPART)
        m = tl.load(part_ptr + (j * NPART + ot) * 2)
        s = tl.load(part_ptr + (j * NPART + ot) * 2 + 1)
        M = tl.max(m, 0)
        S = tl.sum(tl.where(m > float("-inf"), s * tl.exp(m - M), 0.0), 0)
        lse = M + tl.log(S)
        # el primer tramo con el maximo; adentro, el primer indice
        a = tl.load(arg_ptr + j * NPART + ot)
        top = tl.min(tl.where(m == M, a, ENTERO_MAX), 0)
        top = tl.where(M > float("-inf"), top, -1)
        ok = tl.arange(0, K)
        ids = tl.load(cache_ptr + e * ks0 + p * ks1 + ok).to(tl.int64)
        ids = tl.minimum(tl.maximum(ids, 0), V - 1)
        v = tl.load(x_ptr + j * xs0 + ids).to(tl.float32)
        f = (e * 2 + FUENTE) * P + p
        tl.store(stok_ptr + f * K + ok, ids.to(tl.int32))
        tl.store(slp_ptr + f * K + ok, v - lse)
        tl.store(stop_ptr + f, top.to(tl.int32))
        tl.store(stoplp_ptr + f, M - lse)
        tl.store(sok_ptr + f, 1)


@triton.jit
def _sumas(t2, l2, tp, tlp, m1):
    """(tokens, log p cuantizada, mas probable) de las filas ``m1`` [R]."""
    m2 = m1[:, None]
    st = tl.sum(tl.sum(tl.where(m2, t2.to(tl.int64), 0), 1), 0)
    lq = (tl.maximum(l2, PISO) * ESCALA).to(tl.int64)
    lt = (tl.maximum(tlp, PISO) * ESCALA).to(tl.int64)
    sl = tl.sum(tl.sum(tl.where(m2, lq, 0), 1), 0) + tl.sum(tl.where(m1, lt, 0), 0)
    sp = tl.sum(tl.where(m1, tp.to(tl.int64), 0), 0)
    return st, sl, sp


@triton.jit
def qwprev_paso_kernel(idx_ptr, ns_ptr, stok_ptr, slp_ptr, stop_ptr, stoplp_ptr,
                       sok_ptr, qtok_ptr, qlp_ptr, qtop_ptr, qtoplp_ptr, qn_ptr,
                       qh_ptr, ctl_ptr, padre_ptr, tau_ptr, acepta_ptr,
                       P: tl.constexpr, K: tl.constexpr, PB: tl.constexpr,
                       ARBOL: tl.constexpr, T: tl.constexpr, TB: tl.constexpr):
    i = tl.program_id(0)
    r = tl.load(idx_ptr + i).to(tl.int64)
    if r >= 0:
        ns = tl.load(ns_ptr + i).to(tl.int64)
        o = tl.arange(0, PB).to(tl.int64)
        ok = tl.arange(0, K)
        lim = ns * 0 + P
        if ARBOL:
            f = tl.arange(0, TB)
            mf = f < T
            pad = tl.load(padre_ptr + r * T + f, mask=mf, other=-2).to(tl.int64)
            cad = ((pad == f - 1) | (f == 0)) & mf
            # nb: los tokens de la cadena (sus filas menos la del bono)
            lim = tl.minimum(lim, tl.sum(cad.to(tl.int64), 0) - 1)
        fila = ns + o
        dentro = (o < P) & (fila < lim) & (fila >= 0)
        src = (r * 2) * P + tl.where(dentro, fila, 0)
        vale = dentro & (tl.load(sok_ptr + src, mask=dentro, other=0) != 0)
        n = tl.min(tl.where(vale, PB, o), 0)
        usa = o < n
        m2 = usa[:, None]
        t2 = tl.load(stok_ptr + src[:, None] * K + ok[None, :], mask=m2, other=0)
        l2 = tl.load(slp_ptr + src[:, None] * K + ok[None, :], mask=m2, other=0.0)
        tp = tl.load(stop_ptr + src, mask=usa, other=0)
        tlp = tl.load(stoplp_ptr + src, mask=usa, other=0.0)
        dst = r * (P + 1) + o
        tl.store(qtok_ptr + dst[:, None] * K + ok[None, :], t2, mask=m2)
        tl.store(qlp_ptr + dst[:, None] * K + ok[None, :], l2, mask=m2)
        tl.store(qtop_ptr + dst, tp, mask=usa)
        tl.store(qtoplp_ptr + dst, tlp, mask=usa)
        tl.store(qn_ptr + r, n.to(tl.int32))
        st, sl, sp = _sumas(t2, l2, tp, tlp, usa)
        hoja = n * 0
        if ARBOL:
            # la hoja del nodo del corte, no aceptada: su fila (la posicion tau + 1
            # = ns) es la fuente extra de j = 0
            tau = tl.load(tau_ptr + r).to(tl.int64)
            ac = tl.load(acepta_ptr + r).to(tl.int32)
            hay = tl.sum(((~cad) & mf & (pad == tau)).to(tl.int32), 0) > 0
            q = tau + 1
            qc = tl.minimum(tl.maximum(q, 0), P - 1)
            sh = (r * 2 + 1) * P + qc
            okh = tl.load(sok_ptr + sh)
            hoja = ((ac == 0) & hay & (q >= 0) & (q < P) & (okh != 0)).to(tl.int64)
            if hoja != 0:
                th = tl.load(stok_ptr + sh * K + ok)
                lh = tl.load(slp_ptr + sh * K + ok)
                ph = tl.load(stop_ptr + sh)
                plh = tl.load(stoplp_ptr + sh)
                dh = r * (P + 1) + P
                tl.store(qtok_ptr + dh * K + ok, th)
                tl.store(qlp_ptr + dh * K + ok, lh)
                tl.store(qtop_ptr + dh, ph)
                tl.store(qtoplp_ptr + dh, plh)
                st += tl.sum(th.to(tl.int64), 0)
                sl += tl.sum((tl.maximum(lh, PISO) * ESCALA).to(tl.int64), 0)
                sl += (tl.maximum(plh, PISO) * ESCALA).to(tl.int64)
                sp += ph.to(tl.int64)
        tl.store(qh_ptr + r, hoja.to(tl.int32))
        # lo provisorio de la ranura, borrado: el paso que viene escribe lo suyo
        tl.store(sok_ptr + (r * 2) * P + o, 0, mask=o < P)
        tl.store(sok_ptr + (r * 2 + 1) * P + o, 0, mask=o < P)
        tl.atomic_add(ctl_ptr, n.to(tl.int64) + hoja)
        tl.atomic_add(ctl_ptr + 1, st)
        tl.atomic_add(ctl_ptr + 2, sl)
        tl.atomic_add(ctl_ptr + 3, sp)
