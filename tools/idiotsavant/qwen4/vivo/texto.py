"""Evaluador condicionado al TEXTO EMITIDO: aceptacion esperada de una variante del
borrador sin sortear ni pesar.

El texto que sale del modelo se distribuye segun p sea cual sea el borrador (el
rechazo no pierde nada). Para cada paso registrado, desde su ancla, el texto
emitido x*_1..x*_P (``emit`` de la fila y de las filas siguientes del mismo pedido)
tiene su p_t(x*_t | x*_<t) en la fila donde se emitio (posicion aceptada o bonus,
siempre en el prefijo verdadero), y la q' de la variante se evalua sobre la cadena
x* (si x*_i no esta entre los 16 candidatos del lugar i, q' = 0 y la cadena termina).
Con rho_m = q'_m(x*_m) / p_m(x*_m):

* token a token: P(L >= i | x*_1..i) = prod_{m <= i} min(1, rho_m);
* ``block``: P(L >= i | x*_1..i) = min(1, min_{k <= i} prod_{m <= k} rho_m) (con
  r_i = min(1, r_{i-1} p_i / q_i): P(L >= i | borrador x_1..i) = r_i, y
  q(x_1..i) r_i / p(x_1..i) da esa forma).

E[L] = sum_i E_{x*}[P(L >= i | x*_1..i)] con i <= n_prop. Supuestos: las anclas son
las de la corrida (otra aceptacion cortaria los pasos en otros puntos); p del modelo
con sus 16 mayores logits (``borrador.objetivo``: temperatura, penalizaciones y
filtros como el servidor; masa de afuera 0 donde no se conoce); q' con el estado de
penalizaciones inferido donde la cadena se aparta de lo registrado.
"""

from __future__ import annotations

import numpy as np

from vivo import borrador as B
from vivo import reproducir as Rp


def texto(ctx: Rp.Contexto) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x [N, P] tokens despues del ancla, -1 donde no hay; logp [N, P] log p del
    modelo de esos tokens, -inf si no esta entre sus 16; fin [N] el pedido termina
    antes de P tokens)."""
    m = ctx.meta
    emit = ctx.lote["emit"]
    N, P = ctx.lote["borr"].shape
    x = np.full((N, P), -1, np.int64)
    logp = np.full((N, P), -np.inf)
    fin = np.zeros(N, bool)
    obj = ctx.obj
    with np.errstate(divide="ignore"):
        lp_obj = np.log(obj.p)
    # log p del emitido registrada por el servidor (logit procesado menos lse)
    reg = None
    if "obj_emit" in ctx.lote.datos and "obj_lse" in ctx.lote.datos:
        reg = (ctx.lote["obj_emit"].astype(np.float64)
               - ctx.lote["obj_lse"].astype(np.float64))
    orden = np.lexsort((m["paso"], m["pedido"]))
    ped = m["pedido"][orden]
    cortes = np.flatnonzero(np.diff(ped)) + 1
    for grupo in np.split(orden, cortes):
        if m["pedido"][grupo[0]] < 0:
            continue
        # el texto del pedido como (token, fila, posicion) mientras las filas siguen
        # (la fila siguiente arranca del ultimo emitido de la anterior)
        tok, src_f, src_k, inicio = [], [], [], {}
        previo = None
        for f in grupo:
            ne = int(m["n_emit"][f])
            if previo is not None and (ctx.anclas[f] < 0 or ne == 0):
                tok.append(-2)            # corte: el texto no sigue
                src_f.append(-1)
                src_k.append(-1)
            inicio[f] = len(tok)
            for k in range(ne):
                tok.append(int(emit[f, k]))
                src_f.append(f)
                src_k.append(k)
            previo = f
        tok_a = np.asarray(tok + [-2] * P)
        for f in grupo:
            i0 = inicio[f]
            seg = tok_a[i0:i0 + P]
            corte = np.flatnonzero(seg == -2)
            n = int(corte[0]) if len(corte) else P
            if n < P and i0 + n >= len(tok):
                fin[f] = True
            for j in range(n):
                sf, sk = src_f[i0 + j], src_k[i0 + j]
                x[f, j] = seg[j]
                if reg is not None and not np.isnan(reg[sf, sk]):
                    logp[f, j] = reg[sf, sk]
                    continue
                i, hay = B._busca(obj.ids[sf, sk], np.asarray(seg[j]))
                logp[f, j] = lp_obj[sf, sk, int(i)] if bool(hay) else -np.inf
    return x, logp, fin


def evaluar(ctx: Rp.Contexto, estado, sel: np.ndarray,
            xt: tuple | None = None, trozo: int = 4000, ajuste=None) -> dict:
    """P(L >= i | x*) [N, P] con las reglas token a token y ``block`` para la
    variante ``estado`` (None = lo registrado) en las filas ``sel``; filas sin
    texto completo (fin del pedido o filas que faltan) con nan desde ahi.

    ``ajuste(lq, filas) -> lq'``: repesa la log q [R, P, K] de los 16 candidatos
    (conjunto fijo) despues del recorrido, solo en filas con sorteo; ``info``
    cuenta las posiciones donde x* tenia q > 0 y el ajuste la deja en 0
    (``corta_x``, y en la posicion 0 ``corta_x0``): ahi la cadena se corta."""
    m = ctx.meta
    x, logp, fin = texto(ctx) if xt is None else xt
    N, P = x.shape
    tok = np.full((N, P), np.nan)
    blk = np.full((N, P), np.nan)
    info: dict = {}
    for i0 in range(0, N, trozo):
        filas = np.flatnonzero(sel[i0:i0 + trozo]) + i0
        if not len(filas):
            continue
        tau, cand, pares, cb, pb, _ = Rp.variante(ctx, estado, filas, info)
        xs = x[filas]
        forz = np.where(xs >= 0, xs, 0)
        _, lq, s = B.recorrer(ctx.lote, ctx.penal, filas, tau,
                              np.zeros((1, *cand.shape)), cand, pares, ctx.tau_orden,
                              forzar=forz, delta=ctx.delta,
                              cuentas=info.setdefault("delta_texto", {}),
                              cand_base=cb, pares_base=pb, sin_nuevos=ctx.sin_nuevos,
                              minp_m=Rp.minp_de(ctx, estado, filas))
        lq, s = lq[0], s[0]
        i, hay = B._busca(cand, forz)
        if ajuste is not None:
            lq0 = lq
            lq = np.where(ctx.greedy[filas][:, None, None], lq, ajuste(lq, filas))
            x0 = np.where(hay, np.take_along_axis(lq0, i[..., None], -1)[..., 0],
                          -np.inf)
        lqx = np.where(hay, np.take_along_axis(lq, i[..., None], -1)[..., 0], -np.inf)
        if ajuste is not None:
            n_ = m["n_prop"][filas].astype(np.int64)
            den = (np.arange(P)[None] < n_[:, None]) & (xs >= 0)
            corta = den & np.isfinite(x0) & ~np.isfinite(lqx)
            info["corta_x"] = info.get("corta_x", 0) + int(corta.sum())
            info["corta_x0"] = info.get("corta_x0", 0) + int(corta[:, 0].sum())
            info["posiciones_x"] = info.get("posiciones_x", 0) + int(den.sum())
        greedy = ctx.greedy[filas]
        if greedy.any():
            am = np.take_along_axis(cand, np.argmax(np.where(np.isfinite(s), s,
                                                             -np.inf), -1)[..., None],
                                    -1)[..., 0]
            lqx = np.where(greedy[:, None], np.where(am == forz, 0.0, -np.inf), lqx)
        lpx = logp[filas]
        lpx = np.where(greedy[:, None] & np.isfinite(lpx), 0.0, lpx)
        with np.errstate(invalid="ignore"):
            lr = lqx - lpx                      # log rho
        lr = np.where(np.isfinite(lpx), lr, np.where(np.isfinite(lqx), np.nan,
                                                     -np.inf))
        hay_x = xs >= 0
        n = m["n_prop"][filas].astype(np.int64)
        dentro = np.arange(P)[None] < n[:, None]
        ok = np.cumprod(hay_x | ~dentro, 1).astype(bool)
        with np.errstate(invalid="ignore", over="ignore"):
            tok_i = np.exp(np.cumsum(np.minimum(lr, 0.0), 1))
            blk_i = np.exp(np.minimum(np.minimum.accumulate(np.cumsum(lr, 1), 1),
                                      0.0))
        tok[filas] = np.where(dentro, np.where(ok, tok_i, np.nan), 0.0)
        blk[filas] = np.where(dentro, np.where(ok, blk_i, np.nan), 0.0)
    info["sin_p_del_emitido"] = int((~np.isfinite(logp) & (x >= 0))[sel].sum())
    return {"token": tok, "block": blk, "info": info, "fin": fin}
