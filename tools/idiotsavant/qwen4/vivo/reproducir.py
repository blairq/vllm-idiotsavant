"""Reproductor del borrador vivo: cuantos tokens habria aceptado una variante del
borrador sobre los mismos pasos registrados (seccion 5 de BORRADOR_VIVO.md).

    reproducir.py CORRIDA [--nombre N] [--tau T:v0,...,vP-1 ...]
                  [--capa T=ARCHIVO --alfa T=A ...] [--mc 8] [--semilla 0]
                  [--ventana 600] [--serie-cada 10] [--vocab reducido|completo]
                  [--fidelidad 200] [--modelo DIR] [--borrador DIR]

Primera fila, siempre: **autocontrol** (los tokens que el borrador realmente propuso,
con la q exacta de ``punt``, contra el ``n_acept`` registrado: diferencia e
intervalo del 95 % con error por pedido). Despues, ``sin cambios por recorrido``
(la q reconstruida desde ``pares`` con la tau registrada, por Monte Carlo) y la
variante pedida, las dos con los mismos numeros aleatorios por fila (comparacion
apareada). Cada fila dice que es aproximado (``borrador.py``, ``cabeza.py``).

Salida en ``CORRIDA/reproducciones/NOMBRE/``: ``serie/AAAAMMDD-HH.jsonl`` y
``eventos.jsonl`` con el formato de la corrida (los contadores ``aceptados`` y
``aceptados_pos`` son esperanzas, con decimales) y ``resumen.json``.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import borrador as B  # noqa: E402
from vivo import leer  # noqa: E402
from vivo.estado import (
    NT,
    TAU_MAX,
    TAU_MIN,
    TRAMOS,
    Estado,
    Orden,
    Registro,
    escribir_json,  # noqa: E402
    fila_evento,
)

GRUPOS = ("vivo", "control")
SIN_H5 = tuple(n for n in leer.PASOS + leer.OPCIONALES if n != "h5")
APROX = [
    "variantes como diferencia sobre la q registrada (punt): el error del estado de "
    "penalizaciones inferido se cancela en primer orden; sin cambios = la q registrada",
    "estado de penalizaciones inferido de punt/pares y de la historia de la captura "
    "(prompt: se supone afuera)",
    "p del modelo con sus 16 mayores logits; masa de afuera = 0 si min_p/top_k no la "
    "cortan (filas cola_desconocida)",
    "sin sesgos de logits, palabras prohibidas ni presupuesto de pensamiento",
    "variante que diverge del token realizado: cotas truncar (default) y reusar",
    "aceptados = esperanza cerrada sobre u; Monte Carlo solo sobre el sorteo del "
    "borrador",
]
APROX_CAPA = [
    "candidatos y selector recalculados desde h5 con el adaptador: lm_head int8 "
    "emulado bit a bit; selector con redondeos bf16 supuestos",
    "adaptador: h' = bf16(h + alfa*bf16(bf16(hA)B)) (supuesto sobre A2)",
    "filas sin ancla (primera del pedido, pedido -1): sin capa",
]


@dataclass
class Res:
    el: np.ndarray          # [N] E[L] (truncar)
    el_reusar: np.ndarray   # [N]
    pmayor: np.ndarray      # [N, P] P(L > j) (truncar)
    diverge: np.ndarray     # [N] fraccion de muestras que difieren del realizado
    metodo: np.ndarray      # [N] 0 realizado, 1 recorrido, 2 recorrido con capa
    # importancia sobre el camino registrado (ver ``importancia``); None = no se
    # calculo (filas sin evaluar: lo realizado)
    el_imp: np.ndarray | None = None        # [N] autonormalizado por tramo
    ess: dict | None = None                 # {tramo: n, ess, recortadas, ...}
    # juez del texto emitido (``texto.evaluar``, regla block): sum_j P(L > j | x*)
    # por fila; nan donde el texto no esta completo
    el_texto: np.ndarray | None = None

    def cota(self, nombre: str) -> np.ndarray:
        """E[L] con ``truncar``, ``reusar`` o ``importancia``."""
        if nombre == "truncar":
            return self.el
        if nombre == "reusar":
            return self.el_reusar
        if nombre == "importancia":
            # sin calcular = lo realizado (evaluar_real): ahi las tres son exactas
            return self.el if self.el_imp is None else self.el_imp
        if nombre == "texto":
            if self.el_texto is None:
                raise ValueError("cota texto: sin calcular (Contexto.juez = False)")
            return self.el_texto
        raise ValueError(f"cota {nombre!r}: {', '.join(COTAS)}")

    def concluyente(self, tramos=None) -> bool:
        """Con ``importancia``: el tamano efectivo de muestra alcanza en los tramos
        evaluados (o en ``tramos``)."""
        return all(v["concluyente"] for k, v in (self.ess or {}).items()
                   if tramos is None or k in tramos)


# La forma "por prefijo" (sum_j min(w_j, rho_j)) se probo y se descarto: supone
# P(L >= j) = sum min(p(x_1..j), q(x_1..j)), que la regla block NO cumple (por
# enumeracion exhaustiva, V = 3 y P = 2 y 3: hasta 0,156 de diferencia con la forma
# cerrada; y en la sintetica "sin cambios" daba +0,08 y +0,12 sobre lo real).
# "texto" es el juez principal (variante contra lo registrado sobre el mismo texto
# emitido: sin ruido del sorteo; calibrado contra la verdad del generador,
# conservador: 0,85-0,9 de la ganancia en efectos chicos); las otras, secundarias.
COTAS = ("truncar", "reusar", "importancia", "texto")
# Tope del peso de importancia (recorte) y tamano efectivo minimo: [reproductor]
# de algoritmos.toml.
TOPE_PESO, MIN_ESS, MIN_ESS_FRAC = 20.0, 200.0, 0.05


def _config_reproductor() -> dict:
    from vivo.algoritmos import leer_config

    return leer_config().get("reproductor", {})


class Contexto:
    """Un lote de pasos con lo que el reproductor necesita precalculado."""

    def __init__(self, lote: leer.Lote, tau_orden: str = "despues",
                 cabeza=None, vocab: str = "reducido",
                 anclas_: np.ndarray | None = None, tope_peso: float | None = None,
                 min_ess: float | None = None, delta: bool = True) -> None:
        from vivo.cabeza import anclas

        # variantes como diferencia sobre la q registrada (``B.recorrer``)
        self.delta = delta
        # candidatos que la variante agrega (sin referencia registrada): -inf
        self.sin_nuevos = False
        # con capa: "fijo" (reordena los 16 registrados; por defecto) o "emulado"
        # (top-16 de la cabeza emulada sobre h': entran candidatos sin q
        # registrada y la importancia se sesga, ver fuera_de_linea)
        self.conjunto = "fijo"
        cfg = _config_reproductor() if tope_peso is None or min_ess is None else {}
        self.tope_peso = float(tope_peso if tope_peso is not None
                               else cfg.get("tope_peso", TOPE_PESO))
        self.min_ess = float(min_ess if min_ess is not None
                             else cfg.get("min_ess", MIN_ESS))
        self.min_ess_frac = float(cfg.get("min_ess_frac", MIN_ESS_FRAC))
        self.lote = lote
        self.meta = lote.meta
        self.tau_orden = tau_orden
        self.penal = B.Penal(lote, tau_orden)
        self.obj = B.objetivo(lote, self.penal)
        self.valido = self.meta["n_prop"] > 0
        self.greedy = self.meta["temp"] == 0
        self.anclas = anclas(self.meta, lote["emit"]) if anclas_ is None else anclas_
        self.cabeza = cabeza
        self.vocab = vocab
        # el juez del texto emitido (cota "texto") en evaluar_real y evaluar
        self.juez = True
        self._xt = None

    def texto_emitido(self):
        """(x, logp, fin) de ``texto.texto``, una vez por contexto."""
        if self._xt is None:
            from vivo import texto as T

            self._xt = T.texto(self)
        return self._xt

    def suma_texto(self, estado, sel: np.ndarray) -> np.ndarray:
        """[N] sum_j P(L > j | x*) con la regla block para ``estado`` en las filas
        ``sel`` (nan fuera de ``sel`` y donde el texto no esta completo)."""
        from vivo import texto as T

        r = T.evaluar(self, estado, sel, self.texto_emitido())
        P = r["block"].shape[1]
        dentro = np.arange(P)[None] < self.meta["n_prop"][:, None]
        out = np.where(dentro, r["block"], 0.0).sum(1)
        out[~sel] = np.nan
        return out

    def __len__(self) -> int:
        return len(self.meta)


def evaluar_real(ctx: Contexto) -> Res:
    """Los tokens realizados con la q de ``punt`` (exacta)."""
    lote, N = ctx.lote, len(ctx)
    filas = np.arange(N)
    logq = B.q_de_puntajes(lote["punt"], ctx.meta["temp"])
    a = B.aceptacion(ctx.obj, filas, lote["borr"].astype(np.int64),
                     lote["cand"].astype(np.int64), logq, ctx.meta["n_prop"],
                     ctx.greedy)
    el_tx = None
    if ctx.juez:
        el_tx = ctx.suma_texto(None, ctx.valido & (ctx.meta["pedido"] >= 0))
    return Res(a["truncar"][0], a["reusar"][0], a["truncar"][1], np.zeros(N),
               np.zeros(N, np.int64), el_texto=el_tx)


def _extra(lote, filas):
    return np.concatenate([lote["cand"][filas].reshape(len(filas), -1),
                           lote["obj_ids"][filas].reshape(len(filas), -1),
                           lote["emit"][filas]], 1).astype(np.int64)


def minp_de(ctx: Contexto, estado: Estado | None, filas: np.ndarray):
    """Multiplicador del min_p [R, P] de la variante en ``filas``; None = el
    registrado por fila (sin estado, o con el atributo ``minp_registrada``, como
    ``tau_registrada`` para la tau)."""
    if estado is None or getattr(estado, "minp_registrada", False):
        return None
    if getattr(estado, "minp_filas", None) is not None:
        return np.asarray(estado.minp_filas[filas], np.float32)
    tr = ctx.meta["tramo"][filas].astype(np.int64)
    return estado.minp_tramo[tr].astype(np.float32)


def variante(ctx: Contexto, estado: Estado | None, filas: np.ndarray, info: dict):
    """(tau, cand, pares, cand_base, pares_base, metodo) de la variante en ``filas``
    (None = la tau registrada por fila, sin capa)."""
    m = ctx.meta
    tr = m["tramo"][filas].astype(np.int64)
    # ``tau_registrada``: el estado lleva capa pero la tau de cada fila es la suya
    tau = (m["tau"][filas].astype(np.float32)
           if estado is None or getattr(estado, "tau_registrada", False)
           else estado.tau_tramo[tr].astype(np.float32))
    if estado is not None and getattr(estado, "tau_filas", None) is not None:
        # tau por fila [N, P] (otra condicion en cada fila: analisis de sesion)
        tau = np.asarray(estado.tau_filas[filas], np.float32)
    cand = ctx.lote["cand"][filas].astype(np.int64)
    pares = ctx.lote["pares"][filas].astype(np.float32)
    cb, pb = cand.copy(), pares.copy()   # base de la delta: lo registrado
    metodo = np.ones(len(filas), np.int64)
    if estado is not None:
        for t in range(NT):
            capa = estado.capa_de_tramo(t)
            if capa is None:
                continue
            es_t = tr == t
            con = es_t & (ctx.anclas[filas] >= 0)
            info["sin_ancla"] = info.get("sin_ancla", 0) + int((es_t & ~con).sum())
            if not con.any():
                continue
            if ctx.cabeza is None:
                raise SystemExit("una capa pide la cabeza (--modelo/--borrador)")
            if "h5" not in ctx.lote.datos:
                raise SystemExit("una capa pide h5 en el lote")
            from vivo import cabeza as C

            fc = filas[con]
            A_, B_, alfa = capa
            # A_ llamable: una transformacion cualquiera de h5 (cotas fuera de linea:
            # rango completo, MLP), A_(h5 bits, alfa) -> bits; si no, la capa (A, B)
            h2 = (A_(ctx.lote["h5"][fc], alfa) if callable(A_)
                  else C.aplicar_capa(ctx.lote["h5"][fc], A_, B_, alfa))
            if ctx.conjunto == "fijo":
                # la capa solo reordena los 16 registrados: pares registrados
                # + (selector(h') - selector(h)) sobre esos ids; nunca entra un
                # candidato sin q registrada (la importancia sigue valiendo)
                h0 = ctx.lote["h5"][fc]
                creg = cand[con]
                an = ctx.anclas[fc]
                p0 = ctx.cabeza.selector(leer.bf16_a_f32(h0), creg, C.unario_de(
                    ctx.cabeza, h0, creg), an)
                p2 = ctx.cabeza.selector(leer.bf16_a_f32(h2), creg, C.unario_de(
                    ctx.cabeza, h2, creg), an)
                with np.errstate(invalid="ignore"):
                    d = np.where(p2 == p0, np.float32(0.0), p2 - p0)
                pares[con] = pares[con] + np.nan_to_num(d, nan=0.0)
                metodo[con] = 2
                continue
            c2, u2 = C.candidatos(ctx.cabeza, h2, ctx.vocab, _extra(ctx.lote, fc))
            p2 = ctx.cabeza.selector(leer.bf16_a_f32(h2), c2, u2, ctx.anclas[fc])
            cand[con], pares[con] = c2, p2
            # la base de la delta con capa: la misma cabeza emulada sobre el h5
            # sin capa (el error de emular se cancela)
            c0, u0 = C.candidatos(ctx.cabeza, ctx.lote["h5"][fc], ctx.vocab,
                                  _extra(ctx.lote, fc))
            cb[con] = c0
            pb[con] = ctx.cabeza.selector(leer.bf16_a_f32(ctx.lote["h5"][fc]),
                                          c0, u0, ctx.anclas[fc])
            metodo[con] = 2
    fn = getattr(ctx, "candidatos_fn", None)
    if fn is not None:
        # otra cabeza sobre el mismo h5 (p. ej. un empujon a los logits antes del
        # top-16): fn(filas, base) -> (cand, unario); base = la misma emulacion sin
        # el cambio (la base de la delta: el error de emular se cancela)
        con = ctx.anclas[filas] >= 0
        fc = filas[con]
        if len(fc):
            h0 = leer.bf16_a_f32(ctx.lote["h5"][fc])
            an = ctx.anclas[fc]
            c2, u2 = fn(fc, False)
            c0, u0 = fn(fc, True)
            cand[con], pares[con] = c2, ctx.cabeza.selector(h0, c2, u2, an)
            cb[con], pb[con] = c0, ctx.cabeza.selector(h0, c0, u0, an)
            metodo[con] = 2
    return tau, cand, pares, cb, pb, metodo


def evaluar(ctx: Contexto, estado: Estado | None, M: int, semilla: int,
            trozo: int = 4000, sel: np.ndarray | None = None,
            base: Res | None = None) -> tuple[Res, dict]:
    """Recorrido por Monte Carlo para el grupo vivo con el estado dado (None = la tau
    registrada por fila, sin capa); el grupo de control (y lo que ``sel`` deja
    afuera), con lo realizado."""
    N = len(ctx)
    m = ctx.meta
    base = evaluar_real(ctx) if base is None else base
    el, elr, pm = base.el.copy(), base.el_reusar.copy(), base.pmayor.copy()
    dv = np.zeros(N)
    met = np.zeros(N, np.int64)
    peso, el_v = np.ones(N), base.el.copy()
    info = {"sin_ancla": 0, "alfa_registrada_sin_pesos": 0}
    vivo = (m["grupo"] == 0) & ctx.valido
    if sel is not None:
        vivo &= sel
    if estado is None:
        info["alfa_registrada_sin_pesos"] = int(((m["alfa"] > 0) & vivo).sum())
    for i0 in range(0, N, trozo):
        filas = np.flatnonzero(vivo[i0:i0 + trozo]) + i0
        if not len(filas):
            continue
        tau, cand, pares, cb, pb, metodo = variante(ctx, estado, filas, info)
        NP = cand.shape[1]
        met[filas] = metodo
        mm = minp_de(ctx, estado, filas)
        peso[filas], el_v[filas] = importancia(ctx, filas, tau, cand, pares, cb, pb,
                                               info.setdefault("delta_camino", {}),
                                               minp_m=mm)
        if M == 0:  # solo importancia: las cotas del recorrido quedan en nan
            el[filas] = elr[filas] = dv[filas] = np.nan
            pm[filas] = np.nan
            continue
        g = B.gumbel(semilla, m["paso"][filas], m["pedido"][filas], M, NP,
                     cand.shape[2])
        x, logq, _ = B.recorrer(ctx.lote, ctx.penal, filas, tau, g, cand, pares,
                                ctx.tau_orden, delta=ctx.delta, cand_base=cb,
                                pares_base=pb, sin_nuevos=ctx.sin_nuevos,
                                cuentas=info.setdefault("delta", {}), minp_m=mm)
        R = len(filas)
        borr = ctx.lote["borr"][filas].astype(np.int64)
        dif = x != borr[None]
        div = np.where(dif.any(-1), dif.argmax(-1), NP)
        a = B.aceptacion(ctx.obj, np.tile(filas, M), x.reshape(M * R, NP),
                         np.tile(cand, (M, 1, 1)), logq.reshape(M * R, NP, -1),
                         np.tile(m["n_prop"][filas], M), np.tile(ctx.greedy[filas], M),
                         div.reshape(-1))
        el[filas] = a["truncar"][0].reshape(M, R).mean(0)
        elr[filas] = a["reusar"][0].reshape(M, R).mean(0)
        pm[filas] = a["truncar"][1].reshape(M, R, NP).mean(0)
        dv[filas] = (div < NP).mean(0)
    el_imp, ess = _autonormalizar(ctx, vivo, peso, el_v, base.el)
    info["importancia"] = ess
    el_tx = None
    if ctx.juez and base.el_texto is not None:
        el_tx = base.el_texto.copy()
        sel_tx = vivo & (m["pedido"] >= 0)
        if sel_tx.any():
            el_tx[sel_tx] = ctx.suma_texto(estado, sel_tx)[sel_tx]
    return Res(el, elr, pm, dv, met, el_imp, ess, el_tx), info


def _valor(ids, val, tok):
    """``val`` del token ``tok`` en la tabla ``ids`` ([R, P, K] y [R, P]); -inf o 0
    si no esta (segun ``val``)."""
    i, hay = B._busca(ids, tok)
    v = np.take_along_axis(val, i[..., None], -1)[..., 0]
    return v, hay


def importancia(ctx: Contexto, filas, tau, cand, pares, cand_base=None,
                pares_base=None, cuentas=None, minp_m=None):
    """Valor de una variante sobre el camino REGISTRADO (los tokens que el borrador
    sorteo de verdad, con la p del modelo condicionada a ese prefijo, conocida).

    El camino registrado es una muestra de la q vieja (la de ``punt``); la variante
    tiene q' (``recorrer`` forzado a los tokens registrados: la q' de cada posicion
    dado el prefijo registrado). Con W = prod_{j < n} q'(x_j) / q(x_j) (peso del
    camino entero, recortado a ``tope_peso``):

        E_{x ~ q'}[E[L | x]] = E_{x ~ q}[W(x) E[L | x; q', p]]

    donde E[L | x; q', p] es la forma cerrada de ``block`` (``B.aceptacion``) con la
    q' completa de cada posicion y la p registrada: exacta en el camino, porque ``h_i``
    usa la p y la q' de las posiciones del mismo camino (la regla ``block`` depende de
    los cocientes acumulados de todo el camino, por eso el peso es del camino entero
    y no por prefijo). Si la capa cambia los candidatos y el token registrado no esta,
    q' = 0 y W = 0. Sesgos que quedan: masa de q' donde q = 0 (filtros de la q vieja)
    no se ve; el recorte de W. La autonormalizacion es por tramo
    (``_autonormalizar``).

    Returns:
        (W [R], E[L | x; q', p] [R]); filas greedy: W = 1 si la variante
        elige el mismo camino (argmax), 0 si no.
    """
    m = ctx.meta
    R, NP, K = cand.shape
    borr = ctx.lote["borr"][filas].astype(np.int64)
    n = m["n_prop"][filas].astype(np.int64)
    _, lqv, sv = B.recorrer(ctx.lote, ctx.penal, filas, tau, np.zeros((1, R, NP, K)),
                            cand, pares, ctx.tau_orden, forzar=borr,
                            delta=ctx.delta, cuentas=cuentas, cand_base=cand_base,
                            pares_base=pares_base, sin_nuevos=ctx.sin_nuevos,
                            minp_m=minp_m)
    lqv, sv = lqv[0], sv[0]
    candr = ctx.lote["cand"][filas].astype(np.int64)
    lqr = B.q_de_puntajes(ctx.lote["punt"][filas], m["temp"][filas])
    greedy = ctx.greedy[filas]
    a = B.aceptacion(ctx.obj, filas, borr, cand, lqv, n, greedy)
    el_v = a["reusar"][0]
    lv, hay_v = _valor(cand, lqv, borr)
    lv = np.where(hay_v, lv, -np.inf)
    lr, _ = _valor(candr, lqr, borr)
    dentro = np.arange(NP)[None, :] < n[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(dentro, lv - lr, 0.0)
        d = np.where(np.isnan(d), -np.inf, d)
        logw = np.cumsum(d, 1)
    w_j = np.minimum(np.exp(logw), ctx.tope_peso)
    idx = np.clip(n - 1, 0, NP - 1)
    W = np.where(n > 0, np.take_along_axis(w_j, idx[:, None], 1)[:, 0], 1.0)
    if greedy.any():
        am = np.take_along_axis(cand, np.argmax(np.where(np.isfinite(sv), sv,
                                                         -np.inf), -1)[..., None],
                                -1)[..., 0]
        mismo = ((am == borr) | ~dentro).all(1)
        W = np.where(greedy, mismo.astype(np.float64), W)
    return W, el_v


def _autonormalizar(ctx: Contexto, vivo, peso, el_v, el_base):
    """W E[L | x; q'] / media(W) por tramo sobre las filas evaluadas, y el tamano
    efectivo de muestra (sum W)^2 / sum W^2 de cada tramo."""
    m = ctx.meta
    out = el_base.copy()
    ess = {}
    for t, tn in enumerate(TRAMOS):
        s = vivo & (m["tramo"] == t)
        n = int(s.sum())
        if not n:
            continue
        w = peso[s]
        sw = float(w.sum())
        e = sw * sw / max(float((w * w).sum()), 1e-300)
        out[s] = w * el_v[s] / (sw / n) if sw > 0 else 0.0
        ess[tn] = {"n": n, "ess": round(e, 1), "peso_medio": round(sw / n, 4),
                   "recortadas": int((w >= ctx.tope_peso).sum()),
                   "concluyente": bool(e >= ctx.min_ess
                                       and e >= ctx.min_ess_frac * n)}
    return out, ess


# --- estadisticas ---------------------------------------------------------------------


def dif_pareada(a: np.ndarray, b: np.ndarray, grupos: np.ndarray) -> dict:
    """Media de ``a - b`` con intervalo del 95 % (error agrupado por ``grupos``:
    filas del mismo pedido no son independientes; pedido -1 = cada fila sola). Los
    pares con nan (el juez sin texto completo) quedan afuera."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = ~(np.isnan(a) | np.isnan(b))
    if not ok.all():
        a, b, grupos = a[ok], b[ok], np.asarray(grupos)[ok]
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    n = len(d)
    if n == 0:
        return {"n": 0, "media_a": None, "media_b": None, "dif": None, "ic95": None}
    g = np.where(grupos >= 0, grupos, -1 - np.arange(n))
    mu = d.mean()
    _, inv = np.unique(g, return_inverse=True)
    sumas = np.bincount(inv, weights=d - mu)
    G = len(sumas)
    # error agrupado con la correccion de pocos grupos (G / (G - 1)) y t de Student
    # con G - 1 grados: con pocos pedidos la normal y el error sin corregir dan un
    # IC demasiado angosto
    se = float(np.sqrt((sumas ** 2).sum() * G / max(G - 1, 1)) / n)
    z = _t975(G - 1)
    return {"n": int(n), "media_a": float(np.mean(a)), "media_b": float(np.mean(b)),
            "dif": float(mu), "ic95": [float(mu - z * se), float(mu + z * se)],
            "grupos": int(G), "t": round(z, 3)}


_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def _t975(gl: int) -> float:
    """Cuantil 0,975 de la t de Student con ``gl`` grados (tabla hasta 30; despues
    1,96 + 2,4 / gl, error < 0,003). Sin grados (un solo grupo): infinito."""
    if gl < 1:
        return float("inf")
    return _T975[gl - 1] if gl <= 30 else 1.96 + 2.4 / gl


def _fmt(d: dict) -> str:
    if not d["n"]:
        return "sin pasos"
    lo, hi = d["ic95"]
    return (f"{d['media_a']:.4f} contra {d['media_b']:.4f}: dif {d['dif']:+.4f} "
            f"[{lo:+.4f}, {hi:+.4f}] ({d['n']} pasos, {d['grupos']} grupos)")


def _juntar_ess(lista: list[dict | None]) -> dict:
    """Suma por tramo n y ESS de varios fragmentos (cada uno se autonormaliza)."""
    out: dict = {}
    for e in lista:
        for tn, v in (e or {}).items():
            o = out.setdefault(tn, {"n": 0, "ess": 0.0, "recortadas": 0})
            o["n"] += v["n"]
            o["ess"] = round(o["ess"] + v["ess"], 1)
            o["recortadas"] += v["recortadas"]
    return out


def _sumar_cuentas(info: dict) -> dict:
    """Suma las cuentas de ``B.recorrer(delta=True)`` de varios fragmentos."""
    out: dict = {}
    for k, lista in info.items():
        tot: dict = {}
        for d in lista:
            for c, v in (d or {}).items():
                tot[c] = tot.get(c, 0) + v
        out[k] = tot
    return out


def _fmt_ess(d: dict) -> str:
    partes = [f"{tn} {v['ess']:.0f}/{v['n']}" for tn, v in d["ess"].items()]
    return ("ESS " + ", ".join(partes) if partes else "sin ESS") + (
        "" if d["concluyente"] else " NO CONCLUYENTE")


def tabla(meta, cols: dict[str, np.ndarray], pmayor: dict[str, np.ndarray],
          segundos: float) -> list[dict]:
    """Por ventana, tramo y grupo: pasos, aceptados por paso de cada columna y
    P(L > j) por posicion."""
    out = []
    val = meta["n_prop"] > 0
    for t0, t1, idx in leer.ventanas(meta, segundos):
        idx = idx[val[idx]]
        for t, tn in enumerate(TRAMOS):
            for g, gn in enumerate(GRUPOS):
                s = idx[(meta["tramo"][idx] == t) & (meta["grupo"][idx] == g)]
                if not len(s):
                    continue
                fila = {"t0": t0, "t1": t1, "tramo": tn, "grupo": gn, "pasos": len(s),
                        "tau": meta["tau"][s].mean(0).round(4).tolist(),
                        "alfa": float(meta["alfa"][s].mean())}
                for k, v in cols.items():
                    fila[k] = float(v[s].mean())
                for k, v in pmayor.items():
                    fila[k + "_pos"] = v[s].mean(0).round(4).tolist()
                out.append(fila)
    return out


def valores_serie(meta, el, pm, sel, acum: dict, estado: Estado | None) -> dict:
    """Suma al acumulado ``acum`` las filas ``sel`` y devuelve la fila de la serie
    (claves de ``metricas.clave``)."""
    for t, tn in enumerate(TRAMOS):
        for g, gn in enumerate(GRUPOS):
            s = sel[(meta["tramo"][sel] == t) & (meta["grupo"][sel] == g)]
            et = f"tramo={tn},grupo={gn}"
            for k, v in (("pasos", len(s)), ("propuestos", float(meta["n_prop"][s]
                                                                 .sum())),
                         ("aceptados", float(el[s].sum())),
                         ("aceptados_registrados", float(meta["n_acept"][s].sum()))):
                acum[f"{k}{{{et}}}"] = acum.get(f"{k}{{{et}}}", 0) + v
            for j in range(pm.shape[1]):
                c = f"aceptados_pos{{{et},posicion={j}}}"
                acum[c] = acum.get(c, 0) + float(pm[s, j].sum())
        if estado is not None:
            for j in range(pm.shape[1]):
                acum[f"temperatura{{tramo={tn},posicion={j}}}"] = float(
                    estado.tau_tramo[t, j])
            acum[f"alfa{{tramo={tn}}}"] = float(estado.alfa_tramo[t])
            acum[f"ranura_activa{{tramo={tn}}}"] = int(estado.ranura_tramo[t])
    if estado is not None:
        for r, v in enumerate(estado.version_ranura):
            acum[f"ranura_version{{ranura={r}}}"] = int(v)
    return dict(acum)


def escribir_serie(reg: Registro, meta, el, pm, segundos: float,
                   estado: Estado | None) -> None:
    acum: dict = {}
    val = np.flatnonzero(meta["n_prop"] > 0)
    for _, t1, idx in leer.ventanas(meta[val], segundos):
        reg.serie(t1, valores_serie(meta, el, pm, val[idx], acum, estado))


# --- fidelidad ------------------------------------------------------------------------


def _diagnostico(ctx: Contexto, filas, tv, dentro) -> dict:
    """De donde viene el error de reconstruir la q registrada (``tv`` [R, P], sin
    ``delta``): por tramo, por posicion, posiciones con el estado de penalizaciones
    de todos los candidatos vivos inferido exacto (desde punt/pares) contra las que
    usan la historia, y si la historia de la captura (lo emitido antes por el mismo
    pedido) alcanza para el estado: entre los candidatos inferidos exactos, cuantos
    tienen la marca de penalizacion sin aparecer en esa historia (prompt o salida de
    antes de la captura: no se registra)."""
    m = ctx.meta
    out: dict = {}
    tr = m["tramo"][filas]
    out["tv_por_tramo"] = {tn: round(float(tv[(tr == t)[:, None] & dentro].mean()), 4)
                           for t, tn in enumerate(TRAMOS)
                           if ((tr == t)[:, None] & dentro).any()}
    out["tv_por_posicion"] = [round(float(tv[:, j][dentro[:, j]].mean()), 4)
                              for j in range(tv.shape[1]) if dentro[:, j].any()]
    pn = ctx.penal
    vivo_c = np.isfinite(ctx.lote["punt"][filas].astype(np.float32))
    sab = pn.sabido[filas]
    todo = (sab | ~vivo_c).all(-1) & dentro
    falta = ~(sab | ~vivo_c).all(-1) & dentro
    out["tv_estado_inferido"] = {
        "posiciones": int(todo.sum()),
        "tv": round(float(tv[todo].mean()), 4) if todo.any() else None}
    out["tv_estado_de_historia"] = {
        "posiciones": int(falta.sum()),
        "tv": round(float(tv[falta].mean()), 4) if falta.any() else None}
    n_ok = n_prompt = n_cuenta = 0
    for a, f in enumerate(filas):
        h = pn._hist[f]
        if h is None:
            continue
        s = sab[a]
        for j, k in zip(*np.nonzero(s)):
            c = h.get(int(pn.cand[f, j, k]), 0)
            fl = bool(pn.flag[f, j, k])
            if fl and c == 0:
                n_prompt += 1
            elif fl != (c > 0) or (pn.params.frec[f] != 0 or pn.params.pres[f] != 0) \
                    and c != pn.cuenta[f, j, k]:
                n_cuenta += 1
            else:
                n_ok += 1
    tot = max(n_ok + n_prompt + n_cuenta, 1)
    out["historia_vs_inferido"] = {
        "candidatos": n_ok + n_prompt + n_cuenta,
        "coincide": round(n_ok / tot, 4),
        "marca_sin_historia": round(n_prompt / tot, 4),
        "cuenta_distinta": round(n_cuenta / tot, 4)}
    return out


def _causa_candidatos(cab, h, creg, ureg, c2, u2) -> dict:
    """Por que el top-16 emulado sobre h5 (``c2``, ``u2``, vocabulario completo)
    no es ``cand``: el unario emulado de los ids registrados contra el registrado
    (emulacion exacta o no) y, en los lugares con otro conjunto, si el registrado
    que falta empata con el 16.o emulado (empate) o queda debajo (emulacion)."""
    from vivo import cabeza as C

    ue = C.unario_de(cab, h, creg)
    vivo = np.isfinite(ureg)
    du = np.abs(ue - ureg)[vivo]
    distinto = ~(np.sort(c2, -1) == np.sort(creg, -1)).all(-1)
    falta = ~(creg[..., :, None] == c2[..., None, :]).any(-1) & distinto[..., None]
    dieciseis = u2.min(-1)
    gap = (dieciseis[..., None] - ue)[falta]
    return {"lugares": int(distinto.size), "conjunto_distinto": int(distinto.sum()),
            "unario_exacto": float((du == 0).mean()) if du.size else None,
            "unario_max_dif": float(du.max()) if du.size else None,
            "faltantes": int(falta.sum()),
            "faltante_empata_16": int((gap == 0).sum()),
            "faltante_por_encima_del_16": int((gap < 0).sum()),
            "faltante_debajo_max": float(gap.max()) if gap.size else None}


def fidelidad(ctx: Contexto, n: int, semilla: int) -> dict:
    """Cuanto se aparta la reconstruccion de lo registrado, en ``n`` filas al azar."""
    rng = np.random.default_rng(semilla)
    val = np.flatnonzero(ctx.valido)
    if not len(val):
        return {"filas": 0}
    filas = np.sort(rng.choice(val, min(n, len(val)), replace=False))
    m = ctx.meta
    borr = ctx.lote["borr"][filas].astype(np.int64)
    q2 = np.exp(B.q_de_puntajes(ctx.lote["punt"][filas], m["temp"][filas]))
    tvs = {}
    for d in (False, True):
        _, logq, _ = B.recorrer(ctx.lote, ctx.penal, filas, m["tau"][filas].astype(
            np.float32), np.zeros((1, *ctx.lote["cand"][filas].shape)),
            tau_orden=ctx.tau_orden, forzar=borr, delta=d)
        with np.errstate(invalid="ignore"):
            tvs[d] = 0.5 * np.nan_to_num(np.abs(np.exp(logq[0]) - q2)).sum(-1)
    tv = tvs[False]
    dentro = np.arange(tv.shape[1])[None] < m["n_prop"][filas][:, None]
    out = {"filas": int(len(filas)),
           "q_recorrido_vs_punt_tv_media": float(tv[dentro].mean()),
           "q_recorrido_vs_punt_tv_max": float(tv[dentro].max()),
           "q_delta_vs_punt_tv_max": float(tvs[True][dentro].max()),
           "penal_activa": float(ctx.penal.activa[filas].mean()),
           "cola_desconocida": float((~ctx.obj.cola_conocida[filas]).mean())}
    out.update(_diagnostico(ctx, filas, tv, dentro))
    cab = ctx.cabeza
    if cab is not None and "h5" in ctx.lote.datos:
        from vivo import cabeza as C

        h = ctx.lote["h5"][filas]
        c2, u2 = C.candidatos(cab, h, "completo")
        creg = ctx.lote["cand"][filas].astype(np.int64)
        ureg = ctx.lote["unario"][filas].astype(np.float32)
        out["cand_desde_h5"] = C.comparar_top16(c2, u2, creg, ureg)
        out["causa_candidatos"] = _causa_candidatos(cab, h, creg, ureg, c2, u2)
        cr, ur = C.candidatos(cab, h, "reducido", _extra(ctx.lote, filas))
        out["reducido_vs_completo"] = C.comparar_top16(cr, ur, c2, u2)
        con = ctx.anclas[filas] >= 0
        if con.any():
            fc = filas[con]
            p2 = cab.selector(leer.bf16_a_f32(ctx.lote["h5"][fc]),
                              ctx.lote["cand"][fc], ctx.lote["unario"][fc].astype(
                                  np.float32), ctx.anclas[fc])
            d = np.abs(p2.astype(np.float16).astype(np.float32)
                       - ctx.lote["pares"][fc].astype(np.float32))
            d = d[np.isfinite(d)]
            out["pares_desde_h5"] = {"filas": int(con.sum()),
                                     "max_dif": float(d.max()) if d.size else None,
                                     "media_dif": float(d.mean()) if d.size else None}
    return out


# --- linea de comandos ----------------------------------------------------------------


def estado_de_args(a, posiciones: int) -> Estado | None:
    if not a.tau and not a.capa:
        return None
    e = Estado(posiciones)
    for x in a.tau or []:
        t, v = x.split(":")
        vals = [float(y) for y in v.split(",")]
        if len(vals) != posiciones:
            raise SystemExit(f"--tau {x}: van {posiciones} valores (posiciones)")
        e.tau_tramo[_t(t)] = np.clip(vals, TAU_MIN, TAU_MAX)
    alfas = dict(x.split("=") for x in (a.alfa or []))
    for i, x in enumerate(a.capa or []):
        t, ruta = x.split("=", 1)
        ti = _t(t)
        r = 1 + ti
        e.aplicar(Orden("/vivo/ranura", {"ranura": r, "archivo": ruta, "version": 1}))
        e.aplicar(Orden("/vivo/alfa", {"tramo": ti, "alfa": float(alfas.get(t, 1.0)),
                                       "ranura": r}))
    return e


def cabeza_de(c: leer.Corrida, a):
    """La cabeza: ``--lm-head``/``--selector``, la de una corrida sintetica
    (``ficha.json: sintetica``) o la del modelo (``--modelo``/``--borrador``, por
    defecto el repo HF del Qwen4 en el host: la ruta de la ficha es la del
    contenedor)."""
    from vivo.cabeza import Cabeza

    if getattr(a, "lm_head", None) and getattr(a, "selector", None):
        return Cabeza(a.lm_head, a.selector)
    s = c.ficha.get("sintetica")
    if s:
        return Cabeza(c.ruta / s["lm_head"], c.ruta / s["selector"],
                      semilla=int(s.get("semilla_signos", 20260924)))
    return Cabeza.del_modelo(getattr(a, "modelo", None), getattr(a, "borrador", None))


def _t(t: str) -> int:
    return TRAMOS.index(t) if t in TRAMOS else int(t)


def principal(a) -> dict:
    c = leer.Corrida(a.corrida)
    P = c.posiciones
    estado = estado_de_args(a, P)
    con_capa = estado is not None and any(estado.capa_de_tramo(t) is not None
                                          for t in range(NT))
    cabeza = cabeza_de(c, a) if (con_capa or a.fidelidad_cabeza) else None
    nombres = leer.PASOS if (con_capa or a.fidelidad_cabeza) else SIN_H5
    nombre = a.nombre or time.strftime("%Y%m%d-%H%M%S")
    salida = c.ruta / "reproducciones" / nombre
    reg = Registro(salida)
    frs = [f for f in c.fragmentos() if f.n]
    if not frs:
        raise SystemExit(f"{c.ruta}: sin fragmentos con filas")
    print(f"fila reproducir {c.ruta.name}: {len(frs)} fragmentos, "
          f"{sum(f.n for f in frs)} filas; variante "
          f"{'registrada' if estado is None else estado.a_json()}", flush=True)
    metas, reales, sin_c, var, info_t = [], [], [], [], {}
    info_sc: dict = {}
    fid = None
    for fr in frs:
        lote = c.lote(nombres, [fr])
        if a.desde or a.hasta:
            t = lote.meta["t_ns"] / 1e9
            lote = lote.tomar((t >= (a.desde or 0)) & (t <= (a.hasta or np.inf)))
        if a.max_filas and len(lote) > a.max_filas:
            lote = lote.tomar(np.sort(np.random.default_rng(a.semilla).choice(
                len(lote), a.max_filas, replace=False)))
        if not len(lote):
            continue
        ctx = Contexto(lote, a.tau_orden, cabeza, a.vocab, tope_peso=a.tope_peso,
                       min_ess=a.min_ess, delta=not a.sin_delta)
        r0 = evaluar_real(ctx)
        r1, i1 = evaluar(ctx, None, a.mc, a.semilla)
        for k_ in ("delta", "delta_camino"):
            info_sc.setdefault(k_, []).append(i1.get(k_, {}))
        if estado is not None:
            r2, info = evaluar(ctx, estado, a.mc, a.semilla)
            for k, v in info.items():
                if isinstance(v, dict):
                    info_t.setdefault(k, []).append(v)
                else:
                    info_t[k] = info_t.get(k, 0) + v
            var.append(r2)
        if fid is None and a.fidelidad:
            fid = fidelidad(ctx, a.fidelidad, a.semilla)
        metas.append(lote.meta)
        reales.append(r0)
        sin_c.append(r1)
        print(f"fila reproducir fragmento {fr.carpeta.name}: {len(lote)} filas",
              flush=True)
    meta = np.concatenate(metas)

    def cat(rs, k):
        return np.concatenate([getattr(r, k) for r in rs])

    val = meta["n_prop"] > 0
    ped = meta["pedido"].astype(np.int64)
    real = meta["n_acept"].astype(np.float64)
    resumen = {"corrida": str(c.ruta), "nombre": nombre, "mc": a.mc,
               "semilla": a.semilla, "tau_orden": a.tau_orden,
               "variante": None if estado is None else estado.a_json(),
               "aproximaciones": APROX + (APROX_CAPA if con_capa else [])}
    el0 = cat(reales, "el")
    ac = dif_pareada(el0[val], real[val], ped[val])
    resumen["autocontrol"] = ac
    print(f"fila reproducir autocontrol (tokens realizados, q de punt) esperado "
          f"{_fmt(ac)} real", flush=True)
    por = {}
    for t, tn in enumerate(TRAMOS):
        for g, gn in enumerate(GRUPOS):
            s = val & (meta["tramo"] == t) & (meta["grupo"] == g)
            if s.any():
                por[f"{tn}/{gn}"] = dif_pareada(el0[s], real[s], ped[s])
                print(f"fila reproducir autocontrol {tn}/{gn}: "
                      f"{_fmt(por[f'{tn}/{gn}'])}",
                      flush=True)
    resumen["autocontrol_por_tramo"] = por
    pm0 = cat(reales, "pmayor")
    resumen["autocontrol_por_posicion"] = [
        dif_pareada(pm0[val, j], (real[val] > j).astype(np.float64), ped[val])
        for j in range(P)]
    print("fila reproducir autocontrol por posicion (esperado - real): " + ", ".join(
        f"{j}: {d['dif']:+.4f}"
        for j, d in enumerate(resumen["autocontrol_por_posicion"])
        if d["n"]), flush=True)
    el1 = cat(sin_c, "el")
    s1 = dif_pareada(el1[val], real[val], ped[val])
    resumen["sin_cambios_recorrido"] = s1
    resumen["sin_cambios_recorrido_reusar"] = dif_pareada(
        cat(sin_c, "el_reusar")[val], real[val], ped[val])
    resumen["sin_cambios_diverge"] = float(cat(sin_c, "diverge")[val].mean())
    print(f"fila reproducir sin cambios por recorrido (q desde pares, {a.mc} muestras) "
          f"{_fmt(s1)} real; muestras que difieren del token realizado "
          f"{resumen['sin_cambios_diverge']:.3f}", flush=True)
    # el juez del texto (principal) y la importancia (secundaria, con su ESS)
    for k in ("texto", "importancia"):
        di = dif_pareada(np.concatenate([r.cota(k) for r in sin_c])[val], real[val],
                         ped[val])
        di["ess"] = _juntar_ess([r.ess for r in sin_c]) if k != "texto" else {}
        di["concluyente"] = k == "texto" or all(r.concluyente() for r in sin_c)
        resumen[f"sin_cambios_{k}"] = di
        print(f"fila reproducir sin cambios ({k}, camino registrado) {_fmt(di)} real;"
              f" " + (_fmt_ess(di) if k != "texto" else "juez sin pesos"),
              flush=True)
        if k == "importancia":
            da = dif_pareada(np.concatenate([r.cota(k) for r in sin_c])[val],
                             el0[val], ped[val])
            resumen["sin_cambios_importancia_vs_autocontrol"] = da
            resumen["sin_cambios_delta"] = info_sc
            print(f"fila reproducir sin cambios (importancia) contra autocontrol: "
                  f"dif {da['dif']:+.6f} (tiene que ser 0 con la q registrada); "
                  f"delta {'si' if not a.sin_delta else 'no'}, posiciones "
                  f"{_sumar_cuentas(info_sc)}", flush=True)
    cols = {"real": real, "autocontrol": el0, "sin_cambios": el1}
    pms = {"real": np.stack([(real > j) for j in range(P)], 1).astype(np.float64),
           "autocontrol": pm0}
    serie_el, serie_pm = el1, cat(sin_c, "pmayor")
    if var:
        el2 = cat(var, "el")
        d = dif_pareada(el2[val], el1[val], ped[val])
        dr = dif_pareada(cat(var, "el_reusar")[val], cat(sin_c, "el_reusar")[val],
                         ped[val])
        resumen["variante_vs_sin_cambios"] = d
        resumen["variante_vs_sin_cambios_reusar"] = dr
        resumen["variante_info"] = info_t
        resumen["variante_diverge"] = float(cat(var, "diverge")[val].mean())
        print(f"fila reproducir variante contra sin cambios (apareado, truncar) "
              f"{_fmt(d)}", flush=True)
        print(f"fila reproducir variante contra sin cambios (reusar) {_fmt(dr)}; "
              f"info {info_t}", flush=True)
        for k in ("texto", "importancia"):
            di = dif_pareada(np.concatenate([r.cota(k) for r in var])[val],
                             np.concatenate([r.cota(k) for r in sin_c])[val],
                             ped[val])
            di["ess"] = _juntar_ess([r.ess for r in var]) if k != "texto" else {}
            di["concluyente"] = k == "texto" or all(r.concluyente() for r in var)
            resumen[f"variante_vs_sin_cambios_{k}"] = di
            print(f"fila reproducir variante contra sin cambios ({k}) {_fmt(di)}; "
                  + (_fmt_ess(di) if k != "texto" else "juez sin pesos"),
                  flush=True)
        cols["variante"] = el2
        pms["variante"] = cat(var, "pmayor")
        serie_el, serie_pm = el2, pms["variante"]
    if fid is not None:
        resumen["fidelidad"] = fid
        print(f"fila reproducir fidelidad {fid}", flush=True)
    resumen["tabla"] = tabla(meta, cols, pms, a.ventana)
    escribir_serie(reg, meta, serie_el, serie_pm, a.serie_cada, estado)
    o = Orden("/vivo/externo", {"origen": "reproductor", "tramo": 0, "valores": {
        "variante": None if estado is None else estado.a_json()},
        "motivo": "variante fija de la reproduccion"})
    t0 = float(meta["t_ns"].min()) / 1e9 if len(meta) else time.time()
    reg.evento(fila_evento(t0, "reproductor", o, None, o.cuerpo["valores"]))
    escribir_json(salida / "resumen.json", resumen)
    print(f"fila reproducir salida {salida}", flush=True)
    return resumen


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("corrida")
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--tau", action="append",
                    help="TRAMO:v0,...,vP-1 (una por posicion; P de la ficha)")
    ap.add_argument("--capa", action="append", help="TRAMO=ARCHIVO.safetensors")
    ap.add_argument("--alfa", action="append", help="TRAMO=ALFA (por defecto 1)")
    ap.add_argument("--mc", type=int, default=8, help="muestras del recorrido")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--ventana", type=float, default=600.0, help="s, tabla")
    ap.add_argument("--serie-cada", type=float, default=10.0, help="s, serie")
    ap.add_argument("--desde", type=float, default=None, help="segundos unix")
    ap.add_argument("--hasta", type=float, default=None)
    ap.add_argument("--max-filas", type=int, default=0,
                    help="por fragmento, al azar (0 = todas)")
    ap.add_argument("--tau-orden", choices=("despues", "antes"), default="despues",
                    help="tau despues de los filtros (default) o antes")
    ap.add_argument("--vocab", choices=("reducido", "completo"), default="reducido")
    ap.add_argument("--tope-peso", type=float, default=None,
                    help="recorte del peso de importancia ([reproductor] del TOML)")
    ap.add_argument("--min-ess", type=float, default=None,
                    help="tamano efectivo minimo para concluir ([reproductor])")
    ap.add_argument("--sin-delta", action="store_true",
                    help="variantes reconstruidas enteras, no como diferencia sobre "
                    "la q registrada (para medir el error de reconstruccion)")
    ap.add_argument("--fidelidad", type=int, default=200,
                    help="filas al azar para medir la reconstruccion (0 = no)")
    ap.add_argument("--fidelidad-cabeza", action="store_true",
                    help="medir tambien candidatos y pares desde h5 (carga el "
                    "lm_head)")
    ap.add_argument("--modelo", default=None, help="carpeta del modelo (cabeza/)")
    ap.add_argument("--borrador", default=None, help="carpeta del borrador")
    ap.add_argument("--lm-head", default=None, help="lm_head_int8rg.safetensors")
    ap.add_argument("--selector", default=None, help="safetensors del selector")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    principal(argumentos(argv))


if __name__ == "__main__":
    main()


def fuentes(ctx: Contexto) -> dict:
    """De donde sale cada magnitud que usan el reproductor y los evaluadores."""
    d = ctx.lote.datos
    reg = ctx.obj.registrada
    pct = (f"{100 * reg[:, :-1][ctx.valido].mean():.1f} % de las filas y "
           f"posiciones" if reg is not None and ctx.valido.any() else "")
    out = {
        "p_en_candidatos": (f"registrada (obj_cand_lp) en {pct}; el resto "
                            "reconstruida de obj_logits crudos" if reg is not None
                            else "reconstruida de obj_logits crudos (top-16)"),
        "p_del_emitido": ("registrada (obj_emit - obj_lse)" if "obj_emit" in d
                          and "obj_lse" in d else "reconstruida de obj_logits "
                          "crudos (-inf fuera del top-16)"),
        "penalizaciones": ("registradas (pen_prompt, pen_cuenta)"
                           if ctx.penal.registrado
                           else "inferidas (historia del pedido y punt)"),
        "q": "punt / T sobre los 16 candidatos",
        "lse_de_q_del_servidor": "bor_lse" if "bor_lse" in d else "no registrado",
        "rechazo_del_kernel": ("registrado (rch_c, rch_r, rch_u)"
                               if all(k in d for k in ("rch_c", "rch_r", "rch_u"))
                               else "no registrado"),
    }
    if reg is not None:
        out["sin_p_registrada"] = _sin_registrar(ctx)
    return out


def _sin_registrar(ctx: Contexto) -> str:
    """Posiciones verificadas (j < n_prop, filas validas) sin ``obj_cand_lp``
    usable, por causa."""
    m = ctx.lote.meta
    clp = ctx.lote["obj_cand_lp"]
    P = clp.shape[1]
    ver = ctx.valido[:, None] & (np.arange(P)[None] < m["n_prop"][:, None])
    greedy = np.broadcast_to((m["temp"] == 0)[:, None], ver.shape)
    nan_todo = np.isnan(clp).all(-1)
    nan_parte = np.isnan(clp).any(-1) & ~nan_todo
    falta = ver & ~ctx.obj.registrada[:, :P]
    causas = {"greedy (temp 0: se reconstruye a proposito)": falta & greedy,
              "obj_cand_lp todo NaN": falta & ~greedy & nan_todo,
              "obj_cand_lp NaN en parte de los 16": falta & ~greedy & nan_parte}
    otras = falta & ~np.logical_or.reduce(list(causas.values()))
    causas["otra"] = otras
    tot = int(ver.sum())
    fuera = ctx.valido[:, None] & ~ver
    f_sin = int((fuera & ~ctx.obj.registrada[:, :P]).sum())
    return (f"fuera de n_prop (no verificadas, no cuentan) {int(fuera.sum())} "
            f"posiciones, sin registrar {f_sin}"
            f"; {int(falta.sum())} de {tot} posiciones verificadas "
            f"({int(falta.any(1).sum())} filas): " + ", ".join(
                f"{k} {int(v.sum())} ({int(v.any(1).sum())} filas)"
                for k, v in causas.items()))
