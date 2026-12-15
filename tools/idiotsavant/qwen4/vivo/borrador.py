"""Referencia en CPU del recorrido del borrador y del rechazo ``block``, desde lo que
registra la captura (``cand``, ``pares``, ``punt``, ``borr``, ``obj_*``, ``meta``).

Lo que replica, con su fuente:

* penalizaciones del borrador y del modelo: la aritmetica de ``_walk_q4_kernel``
  (``vllm/idiotsavant/borrador_muestreo_q4.py``) y de ``_penalties_kernel``:
  ``s * (1/rep si s > 0, rep si no)`` donde el token esta en el prompt o en la salida,
  ``- frec * cuenta - pres * (cuenta > 0)``; la cuenta suma lo generado y lo que el
  recorrido (o las filas anteriores de la verificacion) ya propuso;
* filtros del borrador (``_walk_q4_kernel``, ``FILTERS``): sobre ``s / T``, min_p,
  top_k (``>=`` el k-esimo) y top_p (orden ascendente, empates por indice, nunca el
  ultimo); con temperatura 0 no filtra;
* ``q = softmax(s / T)`` sobre los 16 candidatos (``draft_logits`` es -inf afuera);
* rechazo ``block`` (``rejection_sampler_utils.py``, ``_rejection_kernel`` con
  ``USE_BLOCK_VERIFICATION``): ``c_i = min(c_{i-1} + log p_i(x_i) - log q_i(x_i), 0)``,
  ``r_i = exp(c_i)``, ``R_i = sum_x max(r_i p_{i+1}(x) - q_{i+1}(x), 0)``,
  ``h_i = R_i / (R_i + 1 - r_i)`` (1 si el denominador no es positivo) y en la ultima
  ``h = r``; aceptados = el mayor ``i + 1`` con ``u_i <= h_i``. Con ``u_i``
  independientes, la esperanza sale cerrada: ``E[L] = sum_i (i+1) h_i prod_{m>i}
  (1 - h_m)``; no hace falta sortear ``u``. Temperatura 0: aceptados mientras el
  borrador coincide con el argmax del modelo.

Lo que NO se registra y por eso es aproximado (cada salida lo dice):

* el estado de penalizaciones (que tokens estan en el prompt, cuentas de la salida):
  se INFIERE de cada fila realizada comparando ``punt * tau`` con ``pares`` (fp16) de
  la fila elegida; lo que no se puede inferir (candidatos filtrados, tokens del modelo
  que no fueron candidatos) sale de la historia de la captura (lo emitido antes por
  el mismo pedido) y, del prompt, se supone que no esta;
* ``p`` del modelo: solo se registran sus 16 mayores logits. La masa de afuera se
  conoce (= 0) si min_p o top_k <= 16 la cortan; si no, se toma 0 y la fila se
  cuenta como ``cola_desconocida``;
* sesgos de logits, palabras prohibidas y el presupuesto de pensamiento no se
  modelan;
* una variante que propone otro token que el realizado en la posicion d: las filas
  del modelo despues de d estan condicionadas en el token realizado, no en el de la
  variante. Se dan dos cotas: ``truncar`` (el bloque termina en d) y ``reusar`` (se
  usan las filas registradas igual).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

# P (posiciones del borrador) sale siempre de las formas de los arreglos
# (``ficha.json: posiciones``); las filas verificadas son P + 1.
F32 = np.float32
NEG = -np.inf


@dataclass
class Params:
    temp: np.ndarray
    top_k: np.ndarray
    top_p: np.ndarray
    min_p: np.ndarray
    rep: np.ndarray
    frec: np.ndarray
    pres: np.ndarray

    @staticmethod
    def de(meta: np.ndarray) -> Params:
        return Params(*(np.asarray(meta[k], F32 if k != "top_k" else np.int64)
                        for k in ("temp", "top_k", "top_p", "min_p", "rep", "frec",
                                  "pres")))

    def fila(self, sel) -> Params:
        return Params(*(getattr(self, f)[sel] for f in self.__dataclass_fields__))

    def con_penal(self) -> np.ndarray:
        return (self.rep != 1.0) | (self.frec != 0.0) | (self.pres != 0.0)


def _b(x, nd):
    """Parametro por fila [R] -> [R, 1, ...] para ``nd`` dimensiones."""
    return np.asarray(x).reshape(-1, *([1] * (nd - 1)))


def penalizar(s, flag, n, rep, frec, pres):
    """La aritmetica de ``_walk_q4_kernel`` (float32). ``s, flag, n``: [R, ..., K];
    ``rep, frec, pres``: [R]."""
    s = np.asarray(s, F32)
    nd = s.ndim
    rep, frec, pres = _b(rep, nd).astype(F32), _b(frec, nd).astype(F32), \
        _b(pres, nd).astype(F32)
    usa_rep = rep != 1.0
    usa = usa_rep | (frec != 0.0) | (pres != 0.0)
    escala = np.where(flag, rep, F32(1.0)).astype(F32)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(usa_rep, s * np.where(s > 0, F32(1.0) / escala, escala), s)
        p = p - frec * n.astype(F32)
        p = p - pres * (n > 0).astype(F32)
    return np.where(usa, p, s).astype(F32)


def filtrar(s, temp, top_k, top_p, min_p):
    """Filtros del borrador sobre ``s`` [R, K] (float32): -inf donde se corta."""
    s = np.asarray(s, F32)
    R, k = s.shape
    temp = np.asarray(temp, F32)
    tk = np.asarray(top_k, np.int64)
    tk = np.where(tk <= 0, k, tk)  # top_k apagado (-1 o 0): no corta
    top_p = np.asarray(top_p, F32)
    min_p = np.asarray(min_p, F32)
    usa_min_p, usa_top_k, usa_top_p = min_p > 0, tk < k, top_p < 1.0
    filtra = (temp != 0) & (usa_min_p | usa_top_k | usa_top_p)
    if not filtra.any():
        return s
    t = np.where(temp != 0, temp, F32(1.0))[:, None]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = s / t
        vivo = x > NEG
        x = np.where(vivo, x, NEG)
        log_mp = np.log(np.where(usa_min_p, min_p, F32(1.0))).astype(F32)
        corte = np.where(usa_min_p, x.max(1) + log_mp, NEG)
        queda = vivo & ~(x < corte[:, None])
        xk = np.where(queda, x, NEG)
        mayores = ((xk[:, None, :] > xk[:, :, None]) & queda[:, None, :]).sum(2)
        queda = queda & ~(mayores >= tk[:, None])
        xp = np.where(queda, x, NEG)
        e = np.where(queda, np.exp(xp - xp.max(1, keepdims=True)), 0.0).astype(F32)
        p = e / e.sum(1, keepdims=True)
        ind = np.arange(k)
        igual = xp[:, None, :] == xp[:, :, None]
        antes = (xp[:, None, :] < xp[:, :, None]) | (igual & (ind[None, :] <=
                                                               ind[:, None]))
        despues = (xp[:, None, :] > xp[:, :, None]) | (igual & (ind[None, :] >
                                                                 ind[:, None]))
        cum = np.where(antes & queda[:, None, :], p[:, None, :], 0.0).sum(2)
        ultimo = (despues & queda[:, None, :]).sum(2) == 0
        lim = np.where(usa_top_p, F32(1.0) - top_p, F32(-1.0))[:, None]
        queda = queda & ~((cum <= lim) & ~ultimo)
    f = np.where(vivo & ~queda, NEG, s)
    return np.where(filtra[:, None], f, s).astype(F32)


def log_softmax(x, eje=-1):
    """Con todo en -inf (posiciones sin proponer, o todo filtrado) da -inf, no nan."""
    x = np.asarray(x, np.float64)
    m = np.max(x, axis=eje, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(x - m), axis=eje, keepdims=True)
    with np.errstate(divide="ignore"):
        lse = np.where(s > 0, np.log(np.where(s > 0, s, 1.0)), 0.0)
    return x - m - lse


def q_de_puntajes(punt, temp):
    """log q [.., K] de los puntajes finales (``realized_scores``) y la temperatura."""
    t = np.where(np.asarray(temp) != 0, temp, 1.0)
    return log_softmax(np.asarray(punt, np.float64) / _b(t, np.ndim(punt)))


# --- estado de penalizaciones ---------------------------------------------------------


def _antes_propuesto(cand, borr):
    """[N, P, K]: cuantas veces el candidato de la posicion j ya lo propuso el
    recorrido realizado en las posiciones < j."""
    eq = cand[:, :, :, None] == borr[:, None, None, :]
    j = np.arange(cand.shape[1])
    antes = j[None, :] < j[:, None]  # [j, m]: m < j
    return (eq & antes[None, :, None, :]).sum(-1)


class Penal:
    """Estado de penalizaciones inferido por fila (ver el docstring del modulo).

    ``base(tokens)`` da (flag, cuenta) ANTES del recorrido para cualquier token de la
    fila: primero lo inferido de las filas realizadas, despues la historia de la
    captura del mismo pedido (prompt: se supone afuera)."""

    def __init__(self, lote, tau_orden: str = "despues") -> None:
        m = lote.meta
        self.params = Params.de(m)
        self.activa = self.params.con_penal()
        N = len(m)
        cand = lote["cand"].astype(np.int64)
        self.cand = cand
        borr = lote["borr"].astype(np.int64)
        self.borr = borr
        self.n_inferidas = 0
        forma = cand.shape
        self.flag = np.zeros(forma, bool)
        self.cuenta = np.zeros(forma, np.int64)
        self.sabido = np.zeros(forma, bool)
        self._hist: list[Counter | None] = [None] * N
        self._historias(lote)
        self.registrado = "pen_prompt" in lote.datos and "pen_cuenta" in lote.datos
        if self.registrado:
            # lo que leyo el walk (marca del prompt y cuenta de la salida, antes de
            # lo que el mismo walk propone): exacto, nada que inferir
            cu = lote["pen_cuenta"].astype(np.int64)
            self.flag = (lote["pen_prompt"] != 0) | (cu > 0)
            self.cuenta = cu
            self.sabido = np.ones(forma, bool)
            self.n_inferidas = int(self.sabido.sum())
            return
        if not self.activa.any():
            return
        idx = np.flatnonzero(self.activa)
        punt = lote["punt"][idx].astype(F32)
        tau = m["tau"][idx].astype(F32)
        # punt * tau deshace tau en los dos ordenes (escalar no mueve los -inf)
        real = punt * tau[:, :, None]
        prev = _indice(cand[idx], borr[idx])
        prev = np.concatenate([np.zeros((len(idx), 1), np.int64), prev[:, :-1]], 1)
        pares = lote["pares"][idx].astype(F32)
        b = np.take_along_axis(pares, prev[:, :, None, None], 2)[:, :, 0]
        p = self.params.fila(idx)
        flag, n, ok = inferir(b, real, p.rep, p.frec, p.pres)
        ya = _antes_propuesto(cand[idx], borr[idx])
        n_base = np.maximum(n - ya, 0)
        flag_base = np.where(ya > 0, True, flag)  # supuesto: ya propuesto -> flag
        flag_base = np.where(n_base > 0, True, flag_base)
        self.flag[idx] = flag_base
        self.cuenta[idx] = n_base
        self.sabido[idx] = ok & (ya == 0)
        self.n_inferidas = int(self.sabido.sum())

    def _historias(self, lote) -> None:
        m = lote.meta
        orden = np.lexsort((m["paso"], m["pedido"]))
        emit = lote["emit"]
        hist: dict[int, Counter] = {}
        for i in orden:
            ped = int(m["pedido"][i])
            if ped < 0:
                continue
            h = hist.setdefault(ped, Counter())
            self._hist[i] = h.copy() if self.activa[i] else None
            ne = int(m["n_emit"][i])
            h.update(int(t) for t in emit[i, :ne] if t >= 0)

    def base(self, filas: np.ndarray, tokens: np.ndarray):
        """(flag, cuenta) [len(filas), ..., K] de ``tokens`` (mismas filas)."""
        tokens = np.asarray(tokens, np.int64)
        forma = tokens.shape
        t2 = tokens.reshape(len(filas), -1)
        conocidos = self.cand[filas].reshape(len(filas), -1)
        sab = self.sabido[filas].reshape(len(filas), -1)
        fl = self.flag[filas].reshape(len(filas), -1)
        cu = self.cuenta[filas].reshape(len(filas), -1)
        eq = (t2[:, :, None] == conocidos[:, None, :]) & sab[:, None, :]
        hay = eq.any(-1)
        primero = eq.argmax(-1)
        flag = np.take_along_axis(fl, primero, 1) & hay
        cuenta = np.where(hay, np.take_along_axis(cu, primero, 1), 0)
        falta = ~hay & self.activa[filas][:, None]
        for a, b in zip(*np.nonzero(falta)):
            h = self._hist[filas[a]]
            if h is None:
                continue
            c = h.get(int(t2[a, b]), 0)
            cuenta[a, b] = c
            flag[a, b] = c > 0
        return flag.reshape(forma), cuenta.reshape(forma)


def _indice(cand, tokens):
    """Indice de ``tokens[..., j]`` entre ``cand[..., j, :]`` (0 si no esta)."""
    return (cand == tokens[..., None]).argmax(-1)


def inferir(b, r, rep, frec, pres):
    """(flag, cuenta, sabido) [R, P, K] desde ``b`` (pares de la fila elegida, fp16
    como f32) y ``r`` (``punt * tau``, -inf donde se filtro)."""
    rep, frec, pres = _b(rep, 3), _b(frec, 3), _b(pres, 3)
    vivo = np.isfinite(r)
    tol = np.maximum(np.abs(b) * 2.0 ** -10, 1e-3)
    with np.errstate(invalid="ignore", divide="ignore"):
        pb = np.where(b > 0, b / rep, b * rep)
        d0, d1 = b - r, pb - r
        unidad = np.where(frec != 0, frec, 1.0)

        def cuenta_de(d):
            # d = frec * n + pres * (n > 0): n entero >= 0
            n = np.where(frec != 0, np.round((d - pres) / unidad), np.where(
                np.abs(d - pres) < np.abs(d), 1, 0))
            n = np.maximum(n, 0)
            err = np.abs(d - (frec * n + pres * (n > 0)))
            return n, err

        n0, e0 = cuenta_de(d0)
        n1, e1 = cuenta_de(d1)
    usa_rep = rep != 1.0
    elige1 = usa_rep & (e1 < e0)
    flag = np.where(elige1, True, n0 > 0)
    n = np.where(elige1, n1, n0).astype(np.int64)
    err = np.where(elige1, e1, e0)
    ok = vivo & (err <= tol)
    flag = flag & vivo
    n = np.where(vivo, n, 0)
    return flag, n, ok


# --- p del modelo ------------------------------------------------------------------


@dataclass
class Objetivo:
    ids: np.ndarray        # [N, P + 1, K]
    p: np.ndarray          # [N, P + 1, K] float64 (0 en lo cortado)
    argmax: np.ndarray     # [N, P + 1] token (temperatura 0)
    cola_conocida: np.ndarray  # [N, P + 1] bool
    # [N, P + 1] bool: p registrada por el servidor (``obj_cand_lp``, en los
    # candidatos del borrador; nada reconstruido) o None si la corrida no la tiene
    registrada: np.ndarray | None = None


def objetivo(lote, penal: Penal) -> Objetivo:
    """p del modelo por fila verificada: la registrada por el servidor en los
    candidatos del borrador (``obj_cand_lp``) donde esta, y si no, reconstruida desde
    sus 16 mayores logits crudos."""
    obj = _objetivo_crudo(lote, penal)
    if "obj_cand_lp" not in lote.datos:
        return obj
    clp = lote["obj_cand_lp"].astype(np.float64)            # [N, P, K]
    cand = lote["cand"].astype(np.int64)
    P = cand.shape[1]
    greedy = lote.meta["temp"] == 0
    ok = ~np.isnan(clp).any(-1) & ~greedy[:, None]           # [N, P]
    # un id repetido o -1 no suma dos veces: p solo en la primera aparicion
    primera = np.ones(cand.shape, bool)
    for k in range(1, cand.shape[2]):
        primera[..., k] = ~(cand[..., :k] == cand[..., k:k + 1]).any(-1)
    p = np.where(primera & (cand >= 0) & np.isfinite(clp), np.exp(clp), 0.0)
    obj.ids[:, :P] = np.where(ok[..., None], cand, obj.ids[:, :P])
    obj.p[:, :P] = np.where(ok[..., None], p, obj.p[:, :P])
    obj.cola_conocida[:, :P] |= ok
    reg = np.zeros(obj.cola_conocida.shape, bool)
    reg[:, :P] = ok
    obj.registrada = reg
    return obj


def _objetivo_crudo(lote, penal: Penal) -> Objetivo:
    """p del modelo por fila verificada desde sus 16 mayores logits."""
    ids = lote["obj_ids"].astype(np.int64)
    lg = lote["obj_logits"].astype(F32)
    pa = penal.params
    flag = np.zeros(ids.shape, bool)
    cuenta = np.zeros(ids.shape, np.int64)
    K = ids.shape[2]
    act = np.flatnonzero(penal.activa)
    if len(act):
        f, c = penal.base(act, ids[act])
        borr = penal.borr[act]
        j = np.arange(ids.shape[1])
        antes = j[:, None] > np.arange(borr.shape[1])[None, :]  # fila j: borr[:j]
        ya = ((ids[act][:, :, :, None] == borr[:, None, None, :])
              & antes[None, :, None, :]).sum(-1)
        cuenta[act] = c + ya
        flag[act] = f | (ya > 0)
    pen = penalizar(lg, flag, cuenta, pa.rep, pa.frec, pa.pres)
    temp = pa.temp
    t = np.where(temp != 0, temp, 1.0).astype(F32)[:, None, None]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        x = (pen / t).astype(np.float64)
        vivo = np.isfinite(x)
        x = np.where(vivo, x, NEG)
        mx = x.max(-1, keepdims=True)
        usa_mp = (pa.min_p > 0)[:, None, None]
        corte = np.where(usa_mp, mx + np.log(np.where(usa_mp, pa.min_p[:, None, None],
                                                      1.0)), NEG)
        queda = vivo & (x >= corte)
        cola = np.where(vivo, lg.astype(np.float64) / t, np.inf).min(-1)
        tk = pa.top_k[:, None, None]
        usa_tk = (tk > 0) & (tk <= K)
        orden = np.sort(np.where(queda, x, NEG), -1)[..., ::-1]
        kth = np.take_along_axis(orden, np.clip(tk - 1, 0, K - 1), -1)
        queda = queda & ~(usa_tk & (x < kth))
        xp = np.where(queda, x, NEG)
        p = np.exp(xp - xp.max(-1, keepdims=True))
        p = np.where(queda, p, 0.0)
        p = p / p.sum(-1, keepdims=True)
        usa_tp = (pa.top_p < 1.0)[:, None, None]
        o = np.argsort(np.where(queda, xp, np.inf), -1, kind="stable")
        ps = np.take_along_axis(p, o, -1)
        cum = np.cumsum(ps, -1)
        quedas = np.take_along_axis(queda, o, -1)
        ultimo = np.arange(K)[None, None, :] == (quedas.sum(-1, keepdims=True) - 1)
        lim = np.where(usa_tp, 1.0 - pa.top_p[:, None, None], -1.0)
        fuera_s = (cum <= lim) & ~ultimo & quedas
        fuera = np.zeros_like(queda)
        np.put_along_axis(fuera, o, fuera_s, -1)
        queda = queda & ~fuera
        p = np.where(queda, p, 0.0)
        s = p.sum(-1, keepdims=True)
        p = np.where(s > 0, p / np.where(s > 0, s, 1.0), 0.0)
    cortada = (cola[..., None] < corte).squeeze(-1) | usa_tk[..., 0] | (
        temp == 0)[:, None]
    am = np.take_along_axis(ids, np.argmax(np.where(vivo, pen, NEG), -1)[..., None],
                            -1)[..., 0]
    return Objetivo(ids, p, am, cortada | ~vivo.any(-1))


# --- aceptacion -----------------------------------------------------------------------


def _busca(ids_fila, tokens):
    """valor de ``tokens`` en una tabla de ids: indice y si esta. ids [.., 16],
    tokens [..]."""
    eq = ids_fila == tokens[..., None]
    return eq.argmax(-1), eq.any(-1)


def aceptacion(obj: Objetivo, filas: np.ndarray, x: np.ndarray, q_ids: np.ndarray,
               logq: np.ndarray, n_prop: np.ndarray, greedy: np.ndarray,
               divergencia: np.ndarray | None = None):
    """Aceptados esperados por paso con el rechazo ``block``.

    Args:
        obj: p del modelo (indexado por ``filas``).
        filas: [R] filas del lote.
        x: [R, P] tokens propuestos.
        q_ids: [R, P, K] candidatos de cada posicion; logq: [R, P, K] log q.
        n_prop: [R] propuestas verificadas.
        greedy: [R] temperatura 0.
        divergencia: [R] primera posicion donde ``x`` difiere del realizado (P si
            no difiere); None = no difiere.

    Returns:
        dict con ``truncar`` y ``reusar``: (E[L] [R], P(L > j) [R, P]).
    """
    R, NP = x.shape
    pid, pp = obj.ids[filas], obj.p[filas]
    lp = np.full((R, NP), NEG)
    lq = np.full((R, NP), NEG)
    for j in range(NP):
        i, hay = _busca(pid[:, j], x[:, j])
        pv = np.where(hay, np.take_along_axis(pp[:, j], i[:, None], 1)[:, 0], 0.0)
        with np.errstate(divide="ignore"):
            lp[:, j] = np.where(pv > 0, np.log(np.where(pv > 0, pv, 1.0)), NEG)
        i2, hay2 = _busca(q_ids[:, j], x[:, j])
        lq[:, j] = np.where(hay2, np.take_along_axis(logq[:, j], i2[:, None], 1)[:, 0],
                            NEG)
    r = np.zeros((R, NP))
    c = np.zeros(R)
    with np.errstate(invalid="ignore"):
        for j in range(NP):
            d = lp[:, j] - lq[:, j]
            c = np.where(np.isnan(d), NEG, np.minimum(c + d, 0.0))
            r[:, j] = np.exp(c)
    resid = np.zeros((R, NP))
    q = np.exp(logq)
    for j in range(NP - 1):
        eq = q_ids[:, j + 1, :, None] == pid[:, j + 1, None, :]
        p_en_q = (eq * pp[:, j + 1, None, :]).sum(-1)
        rr = r[:, j][:, None]
        resid[:, j] = np.maximum(rr * p_en_q - q[:, j + 1], 0).sum(-1) + r[:, j] * (
            1 - p_en_q.sum(-1))
    out = {}
    div = np.full(R, NP) if divergencia is None else divergencia
    for modo in ("truncar", "reusar"):
        n = n_prop.astype(np.int64)
        if modo == "truncar":
            n = np.minimum(n, div + 1)
        h = np.zeros((R, NP))
        for j in range(NP):
            den = resid[:, j] + 1 - r[:, j]
            with np.errstate(invalid="ignore", divide="ignore"):
                hm = np.where(den > 0, resid[:, j] / np.where(den > 0, den, 1), 1.0)
            h[:, j] = np.where(j < n - 1, hm, np.where(j == n - 1, r[:, j], 0.0))
        h = np.clip(np.nan_to_num(h, nan=0.0), 0.0, 1.0)
        # greedy: mientras coincide con el argmax del modelo
        am = obj.argmax[filas][:, :NP]
        coincide = (x == am) & (np.arange(NP)[None, :] < n[:, None])
        lg = np.cumprod(coincide, 1)
        p_mayor = np.zeros((R, NP))
        cola = np.ones(R)
        el = np.zeros(R)
        for j in range(NP - 1, -1, -1):
            el += (j + 1) * h[:, j] * cola
            cola = cola * (1 - h[:, j])
            p_mayor[:, j] = 1 - cola
        el = np.where(greedy, lg.sum(1), el)
        p_mayor = np.where(greedy[:, None], lg.astype(np.float64), p_mayor)
        out[modo] = (el, p_mayor)
    return out


# --- recorrido de una variante --------------------------------------------------------


def minp_efectivo(min_p: np.ndarray, m: np.ndarray) -> np.ndarray:
    """min_p de cada posicion con el multiplicador ``m`` [R, P] del borrador vivo,
    como el servidor (``_walk_q4_kernel``): ``min(min_p * m, 1)`` en float32; un
    pedido sin min_p (0) sigue sin min_p."""
    mp = np.asarray(min_p, F32)[:, None]
    return np.minimum(mp * np.asarray(m, F32), F32(1.0)).astype(F32)


def recorrer(lote, penal: Penal, filas: np.ndarray, tau: np.ndarray, gumbel: np.ndarray,
             cand: np.ndarray | None = None, pares: np.ndarray | None = None,
             tau_orden: str = "despues", forzar: np.ndarray | None = None,
             delta: bool = False, cuentas: dict | None = None,
             cand_base: np.ndarray | None = None, pares_base: np.ndarray | None = None,
             sin_nuevos: bool = False, minp_m: np.ndarray | None = None):
    """Recorrido del borrador sobre ``pares`` (los registrados o los de una variante
    que cambia el estado final) con ``tau`` [R, P] y el multiplicador del min_p
    ``minp_m`` [R, P] (None = el registrado por fila, 1 si la captura no lo trae; el
    min_p de la posicion j es ``min(min_p * m_j, 1)``, antes de tau como en el
    servidor).

    Con ``delta`` la variante se expresa como DIFERENCIA sobre lo registrado:
    mientras el prefijo de la muestra es el registrado, el puntaje (penalizado,
    antes de filtros y tau) de cada candidato que tambien estaba en lo registrado es
    ``punt * tau_reg + (s_variante - s_base)``. ``s_base`` es la reconstruccion de lo
    registrado por el MISMO camino que la variante: con una capa, la cabeza emulada
    sobre el ``h5`` sin capa (``cand_base``, ``pares_base``); sin capa, ``cand`` y
    ``pares`` registrados. Mismo estado de penalizaciones inferido y mismo prefijo:
    el error de la inferencia y el de emular la cabeza se cancelan en primer orden.
    Despues se aplican los filtros y la tau de la variante; lo que un filtro dejo en
    -inf en lo registrado queda -inf. Donde nada cambia sale ``punt`` tal cual
    ("sin cambios" da la q registrada exacta).

    Sin referencia: candidatos de la variante que no estaban en lo registrado
    (``nuevos``: la reconstruccion sola, o -inf con ``sin_nuevos``), candidatos
    registrados que la base emulada no tiene (``sin_base``: la reconstruccion
    sola) y posiciones despues de que la muestra se aparta del prefijo registrado.

    Args:
        gumbel: [M, R, P, K] ruido de Gumbel (numeros aleatorios comunes entre
            variantes: comparaciones apareadas).
        cand, pares: [R, P, K] y [R, P, K, K]; None = los registrados.
        forzar: [R, P] tokens a elegir en vez de sortear (para reconstruir la q del
            camino realizado).
        cuentas: si se da, suma ``exactas``, ``corregidas``, ``sin_prefijo``
            (posiciones x muestra), ``nuevos`` y ``sin_base`` (candidatos).

    Returns:
        (x [M, R, P] tokens, logq [M, R, P, K], punt [M, R, P, K]).
    """
    M = gumbel.shape[0]
    R = len(filas)
    p = penal.params.fila(filas)
    cand_reg = lote["cand"][filas].astype(np.int64)
    pares_reg = lote["pares"][filas].astype(F32)
    cand = cand_reg if cand is None else cand
    pares = pares_reg if pares is None else pares
    NP, K = cand.shape[1], cand.shape[2]
    act = penal.activa[filas]

    def estado0(c_):
        fl_ = np.zeros((R, NP, K), bool)
        n_ = np.zeros((R, NP, K), np.int64)
        if act.any():
            f, c = penal.base(filas[act], c_[act])
            fl_[act], n_[act] = f, c
        return fl_, n_

    flag0, n0 = estado0(cand)
    if delta:
        cb = cand_reg if cand_base is None else cand_base
        pb = pares_reg if pares_base is None else pares_base
        borr = lote["borr"][filas].astype(np.int64)
        tau_reg = lote.meta["tau"][filas].astype(F32)
        punt = lote["punt"][filas].astype(F32)
        flag0b, n0b = estado0(cb)
        hay_prev = np.ones((R, NP), bool)
        enb = cb == borr[..., None]
        hay_prev[:, 1:] = enb.any(-1)[:, :-1]
        prev_b = np.concatenate([np.zeros((R, 1), np.int64),
                                 enb.argmax(-1)[:, :-1]], 1)
        ya_b = _antes_propuesto(cb, borr)
        igual = np.ones((M, R), bool)   # prefijo de la muestra == registrado
    x = np.zeros((M, R, NP), np.int64)
    logq = np.zeros((M, R, NP, K))
    puntos = np.zeros((M, R, NP, K), F32)
    prev = np.zeros((M, R), np.int64)
    rep = np.tile(p.rep, M)
    frec, pres = np.tile(p.frec, M), np.tile(p.pres, M)
    temp = np.tile(p.temp, M)
    tk, tp = np.tile(p.top_k, M), np.tile(p.top_p, M)
    m_reg = lote.minp_m(filas)
    mp_reg = minp_efectivo(p.min_p, np.broadcast_to(m_reg, (R, NP)))
    mp_var = (mp_reg if minp_m is None else
              minp_efectivo(p.min_p, np.broadcast_to(minp_m, (R, NP))))
    ar = np.arange(K)[None]
    for j in range(NP):
        s = np.take_along_axis(np.broadcast_to(pares[None, :, j], (M, R, K, K)),
                               prev[:, :, None, None], 2)[:, :, 0]
        cj = cand[:, j]
        ya = np.zeros((M, R, K), np.int64)
        for m_ in range(j):
            ya += cj[None] == x[:, :, m_][..., None]
        n = n0[None, :, j] + ya
        fl = flag0[None, :, j] | (n > 0)
        s = penalizar(s.reshape(M * R, K), fl.reshape(M * R, K), n.reshape(M * R, K),
                      rep, frec, pres)
        tj = np.tile(tau[:, j], M).astype(F32)[:, None]
        if delta:
            # la base: lo registrado reconstruido por el camino de la variante, con
            # el prefijo registrado y el mismo estado de penalizaciones
            sb = pb[np.arange(R), j, prev_b[:, j]]
            nb = n0b[:, j] + ya_b[:, j]
            sb = penalizar(sb, flag0b[:, j] | (nb > 0), nb, p.rep, p.frec, p.pres)
            pj = punt[:, j]
            reg_pre = pj * tau_reg[:, j, None]          # -inf donde se filtro
            # cada candidato de la variante en lo registrado (ir) y en la base (ib);
            # la misma posicion primero (candidatos repetidos, p. ej. relleno)
            eqr = cj[:, :, None] == cand_reg[:, j][:, None, :]
            hay_r = eqr.any(-1)
            ir = np.where(cj == cand_reg[:, j], ar, eqr.argmax(-1))
            eqb = cj[:, :, None] == cb[:, j][:, None, :]
            hay_b = eqb.any(-1) & hay_prev[:, j, None]
            ib = np.where(cj == cb[:, j], ar, eqb.argmax(-1))
            sv = s.reshape(M, R, K)
            sbi = np.take_along_axis(sb, ib, 1)[None]
            regi = np.take_along_axis(reg_pre, ir, 1)[None]
            with np.errstate(invalid="ignore"):
                # iguales (tambien -inf contra -inf): delta 0 exacto
                dlt = np.where((sv == sbi) | (np.isnan(sv) & np.isnan(sbi)),
                               F32(0.0), sv - sbi)
            ref = (hay_r & hay_b)[None] & np.isfinite(sbi) & np.isfinite(regi)
            muerto = hay_r & ~np.isfinite(np.take_along_axis(reg_pre, ir, 1))
            usar = igual[..., None] & ref
            s = np.where(usar, regi + dlt, sv)
            if sin_nuevos:
                s = np.where(igual[..., None] & ~hay_r[None], NEG, s)
            s = s.reshape(M * R, K)
        mp = np.tile(mp_var[:, j], M)
        if tau_orden == "antes":
            s = filtrar(s / tj, temp, tk, tp, mp)
        else:
            s = filtrar(s, temp, tk, tp, mp) / tj
        s = s.reshape(M, R, K).astype(F32)
        if delta:
            s = np.where(igual[..., None] & muerto[None], NEG, s)
            exacta = igual & ((tau[:, j] == tau_reg[:, j])
                              & (mp_var[:, j] == mp_reg[:, j])
                              & (cj == cand_reg[:, j]).all(-1)
                              & (cb[:, j] == cand_reg[:, j]).all(-1))[None] & \
                (dlt == 0).all(-1)
            s = np.where(exacta[..., None], pj[None], s)
            if cuentas is not None:
                def sumar(k, v):
                    cuentas[k] = cuentas.get(k, 0) + int(v)

                sumar("exactas", exacta.sum())
                sumar("corregidas", (igual & ~exacta).sum())
                sumar("sin_prefijo", (~igual).sum())
                sumar("nuevos", (igual[..., None] & ~hay_r[None]).sum())
                sumar("sin_base", (igual[..., None] & (hay_r & ~hay_b)[None]).sum())
        lq = _lq(s, p.temp)
        greedy = (p.temp == 0)[None, :, None]
        if forzar is not None:
            elegido = np.broadcast_to(_indice(cj, forzar[:, j])[None], (M, R))
        else:
            ruido = np.where(greedy, 0.0, gumbel[:, :, j])
            elegido = np.argmax(np.where(np.isfinite(lq), np.where(
                greedy, s, lq) + ruido, NEG), -1)
        x[:, :, j] = np.take_along_axis(np.broadcast_to(cj[None], (M, R, K)),
                                        elegido[..., None], -1)[..., 0]
        logq[:, :, j] = lq
        puntos[:, :, j] = s
        prev = elegido
        if delta:
            igual = igual & (x[:, :, j] == borr[None, :, j])
    return x, logq, puntos


def _lq(s, temp):
    t = np.where(temp != 0, temp, 1.0)[None, :, None]
    return log_softmax(np.asarray(s, np.float64) / t)


def gumbel(semilla: int, pasos: np.ndarray, pedidos: np.ndarray, M: int, P: int,
           K: int) -> np.ndarray:
    """[M, R, P, K] Gumbel por fila con semilla de (semilla, paso, pedido): la
    misma fila recibe el mismo ruido en todas las variantes."""
    R = len(pasos)
    out = np.empty((M, R, P, K))
    for i in range(R):
        g = np.random.default_rng([semilla, int(pasos[i]) & 0x7FFFFFFF,
                                   int(pedidos[i]) & 0x7FFFFFFF])
        out[:, i] = g.gumbel(size=(M, P, K))
    return out
