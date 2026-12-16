"""Conjunto de entrenamiento del corrector de candidatos (DFlash2-plus, etapa 2).

Arma, desde capturas de nivel 1 ya guardadas (``leer.Corrida``), una fila por cada
token que el Qwen4 emitio en un lugar donde el borrador tenia 16 candidatos y el
prefijo era el verdadero. Por fila: los 16 candidatos, su puntaje SIN el empujon de
la lista, las senales de la lista del pedido en el momento de proponer, y la
etiqueta (cual de los 16 emitio el Qwen4, o 16 = «ninguno»).

Que filas entran
----------------
* Pedidos con indice >= 0 y ``tokens_salida`` >= ``--min-tokens`` (100) en
  ``pedidos.jsonl``; filas con ``n_prop`` > 0 y temperatura > 0 (las greedy no
  sortean).
* Solo pedidos EXACTOS: que entraron despues de empezar la captura en la que esta
  su primera fila (si no, la lista del principio no se conoce). Con
  ``--incluir-inexactos`` entran igual, con la columna ``exacto`` en 0.
* Las filas de un pedido van en orden de ``paso``; si dos filas seguidas no son de
  pasos consecutivos (un paso sin fila: descartado o sin propuesta), el texto tiene
  un hueco y las filas que siguen se dejan afuera (``cortadas`` en el resumen).
* Por fila de paso, las posiciones j < ``n_prop`` cuyo token emitido se conoce
  (x*_j, de esta fila o de las siguientes) y cuyo prefijo x*_0..x*_{j-1} estaba
  entre los candidatos de cada lugar (si no, el puntaje por pares no se puede
  evaluar sobre el prefijo verdadero). ``verificada`` = j <= ``n_acept``: los
  aceptados y la correccion del rechazo (lo pedido); las de mas alla del rechazo
  (``verificada`` = 0, x* sale de las filas siguientes, como el juez de
  ``texto.py``) se guardan para el juez de la aceptacion esperada y, con
  ``--con-texto`` del entrenador, para entrenar.

Puntaje sin empujon (``s_sin``)
--------------------------------
El puntaje con que el recorrido sortea la posicion j (``_walk_q4_kernel``) es
``pares[j, prev, k]`` penalizado (repeticion multiplicativa, frecuencia y
presencia), despues filtrado y dividido por tau; ``q = softmax(punt / T)``. El
empujon de la memoria entra antes, en el logit de la cabeza: ``unario`` y por lo
tanto ``pares`` ya lo traen, y ``mem_beta`` registra el w de cada candidato.

* Elegido: RESTAR el w registrado, como la variante ``fijo_sin`` del juez
  ``servido`` de ``fuera_de_linea.py``, con la diferencia sobre lo registrado de
  ``borrador.recorrer(delta=True)``: donde el prefijo es el registrado (j <=
  n_acept) y el candidato no fue filtrado, ``s_sin = punt * tau + pen(pares - w) -
  pen(pares)`` (base exacta en f32); si no (filtrado, o mas alla del rechazo),
  ``s_sin = pen(pares - w)`` (``pares`` es fp16: error <= 2^-11 relativo, ~0,008 en
  8-16). Estado de penalizaciones: ``pen_prompt``/``pen_cuenta`` registrados mas lo
  que el prefijo ya propuso, como ``recorrer``.
* Error que mete: el servidor suma w al logit bf16 y redondea (``memoria.py``: «w
  queda redondeado al paso de bf16 del logit»), asi que ``unario - w`` difiere del
  logit sin empujon en hasta medio paso bf16: 0,03 con logits en [8, 16), 0,06 en
  [16, 32). Solo en los candidatos con w > 0 (los de la lista); el resumen da la
  fraccion. La otra via (emular la cabeza sobre ``h5``, exacta en bits) pide el
  ``lm_head`` int8 y ~3 GB de ``h5``; no esta hecha aca.
* Los 16 son los SERVIDOS: con beta > 0 algunos entraron por el empujon (sin el no
  estarian). El corrector trabaja sobre los 16 que elige la cabeza con el empujon de
  entrada que tenia la captura; en el engine tiene que ser igual (ver
  ``corrector_entrenar``).
* Pagoda (20261215-210031) no trae ``mem_beta`` (memoria apagada): w = 0 y
  ``s_sin`` es lo servido, con la capa viva de esa sesion (alfa, casi identidad)
  incluida.
* ``emp_serv`` = pen(pares) - pen(pares - w): el empujon servido ya penalizado
  (``s_sin + emp_serv`` reproduce lo servido; fila ``autocontrol``).

Senales de la lista (en el momento de proponer)
-----------------------------------------------
La lista se reconstruye siguiendo el texto del pedido como el servidor con forma
plana y vida 0 (``memoria.py``): hasta N palabras DISTINTAS, vacia al empezar, sin
tokens especiales (ids >= ``opciones.ESPECIALES``), y llena sale la menos reciente.
Al proponer la fila con ancla a (indice en el texto del ultimo token emitido), la
lista tiene el texto hasta a inclusive (``anotar`` corre antes de ``propose``); lo
que el borrador propone en esta fila no esta. Por candidato:

* ``en_lista``; ``veces``: apariciones desde que entro a la lista (0 afuera);
  ``d``: tokens desde su ultima aparicion hasta el ancla (0 = el ancla; -1
  afuera); ``qwen``: la ultima vez la emitio el Qwen4 por su cuenta (correccion
  del rechazo o token extra), no como aceptado del borrador;
* ``suc``: la ultima vez que aparecio el token anterior (el ancla en j = 0, x*_{j-1}
  despues), lo siguio este candidato. Se guarda por palabra de la lista el token
  que la siguio; al ancla le queda el de su aparicion anterior.

Lo que NO es exacto y se dice: el primer token de salida (el del prefill) no esta en
ninguna fila (el ancla de la primera fila no se conoce): falta en la lista y ``suc``
de la posicion 0 de la primera fila es 0. La lista del servidor de cada captura
podia ser otra (N 512/1024, listas por tramo, bloques alternados): estas senales
son la definicion del corrector, no una copia de la lista servida.

Salida
------
``SALIDA/conjunto.npz`` (sin comprimir) y ``SALIDA/resumen.json``; filas ``fila
corrector ...``. Ver ``CAMPOS``.

Uso: ``corrector_datos.py --salida DIR [--capturas ID,...] [--n-lista 512]``
(por el panel: ``lanzar_q4.py herramienta vivo_corrector_datos --fondo -- ...``).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from collections import Counter, OrderedDict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import borrador as B  # noqa: E402
from vivo import leer  # noqa: E402

ESPECIALES = 248044     # = vllm/idiotsavant/vivo/opciones.py ESPECIALES
K = 16
NINGUNO = K
LARGO_MAX = 8         # largo de coincidencia: tope (8 = 8 o mas)
VENTANA_LARGO = 1024  # ventana de la lista del engine
CAPTURAS = ("20261215-210031", "20261216-010658", "20261216-014412",
            "20261216-015921")
# lo que se lee de cada captura (sin h5: no hace falta y pesa 28 KB por fila)
LEER = ("meta", "cand", "unario", "pares", "punt", "borr", "emit")
# columnas del conjunto: nombre -> (forma por fila, dtype)
CAMPOS = {
    "cand": ((K,), np.int32), "s_sin": ((K,), np.float32),
    "emp_serv": ((K,), np.float32), "en_lista": ((K,), np.bool_),
    "veces": ((K,), np.uint16), "d": ((K,), np.int32), "qwen": ((K,), np.bool_),
    "suc": ((K,), np.bool_), "cand_lp": ((K,), np.float32),
    "y": ((), np.uint8), "j": ((), np.uint8), "tramo": ((), np.uint8),
    "verificada": ((), np.bool_), "exacto": ((), np.bool_),
    "temp": ((), np.float32), "tau": ((), np.float32), "top_k": ((), np.int32),
    "top_p": ((), np.float32), "min_p": ((), np.float32),
    "logp_x": ((), np.float32), "fila": ((), np.int64), "pedido": ((), np.int64),
    "captura": ((), np.uint8), "n_prop": ((), np.uint8), "n_acept": ((), np.uint8),
    "prop": ((), np.int8),
    "par": ((K,), np.float32),
    "largo": ((K,), np.int8), "largo_v": ((K,), np.int8),
    "largo_x": ((), np.int8), "largo_xv": ((), np.int8),
    "veces_par": ((K,), np.uint16), "sig_n": ((K,), np.uint8),
    "sig_pri": ((K,), np.bool_), "sig_pri2": ((K,), np.bool_),
    "sig_qmax": ((K,), np.float32), "sig_ent": ((K,), np.float32),
    "sig_lse": ((K,), np.float32), "sig_hay": ((), np.bool_),
}


def _fila(texto: str) -> None:
    print(f"fila corrector {texto}", flush=True)


class Lista:
    """Lista de un pedido: hasta ``n`` palabras distintas, la menos reciente sale.
    Por palabra: [ultima posicion, veces desde que entro, la emitio el Qwen4]; y
    ``sig[w]``: el token que siguio a w la ultima vez (solo palabras en la lista)."""

    def __init__(self, n: int) -> None:
        self.n = int(n)
        self.d: OrderedDict[int, list] = OrderedDict()
        self.sig: dict[int, int] = {}
        self.ultimo: int | None = None

    def emitir(self, tok: int, t: int, qwen: bool) -> None:
        """El token ``tok`` en la posicion ``t`` del texto."""
        tok = int(tok)
        if self.ultimo is not None and self.ultimo in self.d:
            self.sig[self.ultimo] = tok
        self.ultimo = tok
        if tok >= ESPECIALES or tok < 0:
            return
        e = self.d.get(tok)
        if e is not None:
            e[0], e[1], e[2] = t, e[1] + 1, bool(qwen)
            self.d.move_to_end(tok)
            return
        if len(self.d) >= self.n:
            viejo, _ = self.d.popitem(last=False)
            self.sig.pop(viejo, None)
        self.d[tok] = [t, 1, bool(qwen)]

    def mirar(self, cand: np.ndarray, a: int):
        """Senales de ``cand`` [..] con el ancla en ``a``: (en_lista, veces, d,
        qwen, sig) con la misma forma; ``sig`` = el token que siguio a cada
        candidato la ultima vez (-1 si no hay)."""
        c = np.asarray(cand).ravel()
        en = np.zeros(c.shape, bool)
        veces = np.zeros(c.shape, np.uint16)
        d = np.full(c.shape, -1, np.int32)
        qw = np.zeros(c.shape, bool)
        sg = np.full(c.shape, -1, np.int64)
        cache: dict[int, tuple] = {}
        for i, w in enumerate(c.tolist()):
            r = cache.get(w)
            if r is None:
                e = self.d.get(w)
                r = (None if e is None else (min(e[1], 65535), a - e[0], e[2]),
                     self.sig.get(w, -1))
                cache[w] = r
            if r[0] is not None:
                en[i] = True
                veces[i], d[i], qw[i] = r[0]
            sg[i] = r[1]
        f = np.shape(cand)
        return (en.reshape(f), veces.reshape(f), d.reshape(f), qw.reshape(f),
                sg.reshape(f))

    def siguiente(self, tok: int | None) -> int:
        return -1 if tok is None else self.sig.get(int(tok), -1)


def _indice(cand: np.ndarray, tok: np.ndarray):
    """(indice del primer candidato igual a ``tok``, si esta) [..]."""
    eq = cand == tok[..., None]
    return eq.argmax(-1), eq.any(-1)


def pedidos_info(c: leer.Corrida) -> dict[int, dict]:
    return {int(p.get("indice", -1)): p for p in c.pedidos()}


def _captura_de(c: leer.Corrida, t_s: float) -> dict | None:
    for cap in c.ficha.get("capturas", []):
        if cap["inicio"] <= t_s <= (cap.get("fin") or np.inf):
            return cap
    return None


def recorrer_pedido(filas: np.ndarray, m, emit: np.ndarray, cand: np.ndarray,
                    n_lista: int, cuentas: Counter):
    """Sigue el texto de un pedido (``filas`` en orden de paso) con su lista.

    Returns:
        (usadas [R] filas, a [R] ancla en el texto, sen dict de [R, P, K] (con
        ``sig``: el token que siguio a cada candidato) o None, sig_ancla [R], texto
        [T], fuente [T, 2] (fila, k)).
    """
    lista = Lista(n_lista)
    texto: list[int] = []
    fuente: list[tuple[int, int]] = []
    usadas, anclas, sig_a = [], [], []
    sen = {k: [] for k in ("en_lista", "veces", "d", "qwen", "sig")}
    previo = None
    for f in filas:
        f = int(f)
        if previo is not None and int(m["paso"][f]) != int(m["paso"][previo]) + 1:
            cuentas["cortadas"] += len(filas) - len(usadas)
            break
        a = len(texto) - 1
        en, ve, d, qw, sg = lista.mirar(cand[f], a)
        for k, v in zip(sen, (en, ve, d, qw, sg)):
            sen[k].append(v)
        sig_a.append(lista.siguiente(texto[-1] if texto else None))
        usadas.append(f)
        anclas.append(a)
        ne, na = int(m["n_emit"][f]), int(m["n_acept"][f])
        for k in range(ne):
            tok = int(emit[f, k])
            lista.emitir(tok, len(texto), qwen=(k == na))
            texto.append(tok)
            fuente.append((f, k))
        previo = f
    return (np.asarray(usadas, np.int64), np.asarray(anclas, np.int64),
            {k: np.stack(v) for k, v in sen.items()} if usadas else None,
            np.asarray(sig_a, np.int64), np.asarray(texto, np.int64),
            np.asarray(fuente, np.int64).reshape(-1, 2))


def largos(texto: np.ndarray, t_q: np.ndarray, cands: np.ndarray,
           n_max: int = LARGO_MAX, ventana: int = VENTANA_LARGO,
           siguientes: np.ndarray | None = None,
           primeros: np.ndarray | None = None):
    """Largo de coincidencia por consulta y candidato, exacto (sin hash).

    Para la consulta q (el token en la posicion ``t_q[q]`` del texto) y el candidato
    k, L = el mayor n <= ``n_max`` tal que ``texto[t-n:t]`` seguido de k ya aparecio
    como secuencia contigua con k en una posicion < t (solo texto anterior); 0 si k
    nunca vino despues de ``texto[t-1]``. ``Lv``: lo mismo con k a lo sumo
    ``ventana`` tokens antes de t.

    Con ``siguientes`` [Q, S] (los candidatos de la posicion siguiente; -1 = no hay)
    y ``primeros`` [Q, C] (el primero de la posicion siguiente si se elige cada
    candidato), tambien, solo con texto < t: ``veces`` (cuantas veces se vio el par
    (texto[t-1], k)), ``sig_n`` (cuantos de ``siguientes`` ya vinieron despues de
    k), ``sig_pri`` (el primero ya vino despues de k) y ``sig_pri2`` (ya vino despues
    de (texto[t-1], k)).

    Args:
        texto: [T] tokens del pedido (todo lo emitido, especiales incluidos).
        t_q: [Q] posicion de cada consulta (0 <= t < T).
        cands: [Q, C] candidatos de cada consulta.

    Returns:
        (L, Lv) [Q, C] int8; con ``siguientes``, (L, Lv, dict de [Q, C]).
    """
    T = [int(v) for v in texto]
    Q, C = cands.shape
    L = np.zeros((Q, C), np.int8)
    Lv = np.zeros((Q, C), np.int8)
    con_sig = siguientes is not None
    if con_sig:
        ext = {"veces": np.zeros((Q, C), np.uint16),
               "sig_n": np.zeros((Q, C), np.uint8),
               "sig_pri": np.zeros((Q, C), bool), "sig_pri2": np.zeros((Q, C), bool)}
        sl = [set(v for v in fila if v >= 0) for fila in siguientes.tolist()]
        pl = primeros.tolist()
    veces: dict = {}
    tabla: list[dict] = [{} for _ in range(n_max + 1)]
    hecho = 0
    cl = cands.tolist()
    for q in np.argsort(t_q, kind="stable").tolist():
        t = int(t_q[q])
        while hecho < t:
            i, tok = hecho, T[hecho]
            for n in range(1, min(n_max, i) + 1):
                tabla[n].setdefault(tuple(T[i - n:i]), {})[tok] = i
            if i >= 1:
                par = (T[i - 1], tok)
                veces[par] = veces.get(par, 0) + 1
            hecho += 1
        cs = cl[q]
        for n in range(1, min(n_max, t) + 1):
            dd = tabla[n].get(tuple(T[t - n:t]))
            if dd is None:
                break
            for c, k in enumerate(cs):
                i = dd.get(k)
                if i is not None:
                    L[q, c] = n
                    if t - i <= ventana:
                        Lv[q, c] = n
        if not con_sig:
            continue
        prev = T[t - 1] if t >= 1 else None
        sq = sl[q]
        for c, k in enumerate(cs):
            if prev is not None:
                ext["veces"][q, c] = min(veces.get((prev, k), 0), 65535)
            seg = tabla[1].get((k,))
            if seg:
                if sq:
                    ext["sig_n"][q, c] = len(sq.intersection(seg))
                ext["sig_pri"][q, c] = pl[q][c] in seg
            if prev is not None and n_max >= 2:
                seg2 = tabla[2].get((prev, k))
                if seg2:
                    ext["sig_pri2"][q, c] = pl[q][c] in seg2
    return (L, Lv, ext) if con_sig else (L, Lv)


def senales_siguiente(pa: np.ndarray, tau: np.ndarray, temp: np.ndarray):
    """Por candidato k de la posicion j, la fila siguiente del borrador si se elige
    k: q = softmax_16(pares[j + 1, k, :] / (tau_{j+1} T)) (sin penalizaciones ni
    filtros). Devuelve [R, P, 16]: q maxima, entropia / log 16 y log-suma
    centrada en la media de los 16 k; 0 en la ultima posicion."""
    R, P = pa.shape[:2]
    qm = np.zeros((R, P, K), np.float32)
    en = np.zeros((R, P, K), np.float32)
    ls = np.zeros((R, P, K), np.float32)
    for j in range(P - 1):
        esc = (tau[:, j + 1] * temp).astype(np.float64)[:, None, None]
        x = pa[:, j + 1].astype(np.float64) / esc
        mx = x.max(-1, keepdims=True)
        lse = mx[..., 0] + np.log(np.exp(x - mx).sum(-1))
        lq = x - lse[..., None]
        q = np.exp(lq)
        qm[:, j] = q.max(-1)
        en[:, j] = -(q * lq).sum(-1) / np.log(K)
        ls[:, j] = lse - lse.mean(-1, keepdims=True)
    return qm, en, ls


def puntaje_sin(pares_prev, mb, flag, n, rep, frec, pres, punt_reg, tau_j, usa_reg):
    """(s_sin, emp_serv, diferencia del autocontrol) [R, K] (ver el docstring)."""
    s_con = B.penalizar(pares_prev, flag, n, rep, frec, pres)
    s_rec = B.penalizar(pares_prev - mb, flag, n, rep, frec, pres)
    reg = punt_reg * tau_j[:, None]
    base = usa_reg[:, None] & np.isfinite(reg)
    with np.errstate(invalid="ignore"):
        s_sin = np.where(base, reg + (s_rec - s_con), s_rec).astype(np.float32)
        dif = np.where(base, reg - s_con, np.nan)
    return s_sin, (s_con - s_rec).astype(np.float32), dif


def armar_captura(c: leer.Corrida, ic: int, a, cuentas: Counter,
                  autoc: list) -> dict[str, np.ndarray]:
    """Las filas del conjunto de una captura (ver el docstring del modulo)."""
    lote = c.lote(nombres=LEER)
    if not len(lote):
        return {}
    m = lote.meta
    P = c.posiciones
    for falta in ("pen_prompt", "pen_cuenta", "obj_emit", "obj_lse", "obj_cand_lp"):
        if falta not in lote.datos:
            raise SystemExit(f"{c.ruta}: la captura no trae {falta}")
    cuentas["filas_captura"] += len(m)
    info = pedidos_info(c)
    emit = lote["emit"].astype(np.int64)
    cand = lote["cand"].astype(np.int64)
    ped = m["pedido"].astype(np.int64)
    # las filas sin propuesta tambien emiten: siguen en el texto (sin posiciones)
    ok = ped >= 0
    cuentas["filas_pedido_-1"] += int((ped < 0).sum())
    cuentas["filas_sin_propuesta"] += int(((m["n_prop"] == 0) & ok).sum())
    orden = np.lexsort((m["paso"], ped))
    orden = orden[ok[orden]]
    cortes = np.flatnonzero(np.diff(ped[orden])) + 1
    # por fila usada: ancla, senales y x*
    R = len(m)
    usar = np.zeros(R, bool)
    exacto = np.zeros(R, bool)
    x = np.full((R, P), -1, np.int64)
    src = np.full((R, P, 2), -1, np.int64)
    sen = {"en_lista": np.zeros((R, P, K), bool),
           "veces": np.zeros((R, P, K), np.uint16),
           "d": np.full((R, P, K), -1, np.int32), "qwen": np.zeros((R, P, K), bool),
           "sig": np.full((R, P, K), -1, np.int64)}
    for k_ in ("largo", "largo_v"):
        sen[k_] = np.zeros((R, P, K), np.int8)
    for k_ in ("largo_x", "largo_xv"):
        sen[k_] = np.zeros((R, P), np.int8)
    sen["veces_par"] = np.zeros((R, P, K), np.uint16)
    sen["sig_n"] = np.zeros((R, P, K), np.uint8)
    for k_ in ("sig_pri", "sig_pri2"):
        sen[k_] = np.zeros((R, P, K), bool)
    pares_all = lote["pares"]
    sig_a = np.full(R, -1, np.int64)
    for grupo in np.split(orden, cortes):
        if not len(grupo):
            continue
        p_ = int(ped[grupo[0]])
        d_ = info.get(p_, {})
        tok_sal = d_.get("tokens_salida")
        if tok_sal is None or tok_sal < a.min_tokens:
            cuentas["filas_pedido_corto"] += len(grupo)
            cuentas["pedidos_cortos"] += 1
            continue
        cap = _captura_de(c, float(m["t_ns"][grupo[0]]) / 1e9)
        ex = cap is not None and float(d_.get("entrada", 0.0)) >= cap["inicio"]
        if not ex and not a.incluir_inexactos:
            cuentas["filas_pedido_inexacto"] += len(grupo)
            cuentas["pedidos_inexactos"] += 1
            continue
        cuentas["pedidos_exactos" if ex else "pedidos_inexactos_incluidos"] += 1
        us, an, s, sa, texto, fuente = recorrer_pedido(grupo, m, emit, cand,
                                                       a.n_lista, cuentas)
        if s is None:
            continue
        if ex:
            # tokens de salida que no estan en las filas: el del prefill (1) y los
            # de pasos sin fila; mas de 1 con el pedido terminado = hueco
            cuentas[f"faltan_tokens_{min(int(tok_sal) - len(texto), 5)}"] += 1
            # el planificador corta lo emitido despues de la parada
            # (``Scheduler._update_request_with_output``: ``del new_token_ids[...]``)
            # y ``tokens_salida`` (``num_generation_tokens``) no lo cuenta; la fila
            # del worker si (``num_sampled``). Esos tokens no son texto del pedido:
            # quedan afuera como x* (la lista ya no se usa despues de ellos).
            limite = int(tok_sal) - 1
            if len(texto) > limite >= 0:
                cuentas["tokens_tras_la_parada"] += len(texto) - limite
                texto, fuente = texto[:limite], fuente[:limite]
        usar[us], exacto[us], sig_a[us] = True, ex, sa
        for k_, v in s.items():
            sen[k_][us] = v
        for j in range(P):
            t = an + 1 + j
            hay = t < len(texto)
            x[us[hay], j] = texto[t[hay]]
            src[us[hay], j] = fuente[t[hay]]
        # largo de coincidencia de los 16 y del token real (texto anterior)
        tq = an[:, None] + 1 + np.arange(P)[None]
        rr, jj_ = np.nonzero((tq >= 0) & (tq < len(texto)))
        if len(rr):
            tt = tq[rr, jj_]
            ur = us[rr]
            cs = np.concatenate([cand[ur, jj_], texto[tt][:, None]], 1)
            # la posicion siguiente (solo lo del borrador): sus 16 y, por candidato
            # de j, el primero de pares[j + 1, k, :]
            hay_s = jj_ + 1 < P
            js = np.minimum(jj_ + 1, P - 1)
            sgt = np.where(hay_s[:, None], cand[ur, js], -1)
            arg = pares_all[ur, js].astype(np.float32).argmax(-1)
            pri = np.take_along_axis(cand[ur, js], arg, 1)
            pri = np.where(hay_s[:, None], pri, -1)
            pri = np.concatenate([pri, np.full((len(ur), 1), -1)], 1)
            L_, Lv_, ex_ = largos(texto, tt, cs, siguientes=sgt, primeros=pri)
            for k_ in ("sig_n", "sig_pri", "sig_pri2"):
                sen[k_][ur, jj_] = ex_[k_][:, :K]
            sen["veces_par"][ur, jj_] = ex_["veces"][:, :K]
            sen["largo"][ur, jj_], sen["largo_v"][ur, jj_] = L_[:, :K], Lv_[:, :K]
            sen["largo_x"][ur, jj_], sen["largo_xv"][ur, jj_] = L_[:, K], Lv_[:, K]
    filas = np.flatnonzero(usar)
    cuentas["filas_usadas"] += len(filas)
    greedy = m["temp"][filas] == 0
    cuentas["filas_greedy"] += int(greedy.sum())
    filas = filas[~greedy]
    if not len(filas):
        return {}
    return _posiciones(lote, c, ic, filas, x, src, sen, sig_a, exacto, cuentas,
                       autoc)


def _posiciones(lote, c, ic, filas, x, src, sen, sig_a, exacto, cuentas, autoc):
    m = lote.meta
    P = c.posiciones
    n_prop = m["n_prop"][filas].astype(np.int64)
    n_ac = m["n_acept"][filas].astype(np.int64)
    cand = lote["cand"][filas].astype(np.int64)
    xs = x[filas]
    idx, hay = _indice(cand, np.where(xs >= 0, xs, -7))
    # posicion j vale si j < n_prop, x*_j se conoce y x*_0..j-1 estaban entre los 16
    vivo = np.ones_like(hay)
    vivo[:, 1:] = np.cumprod(hay[:, :-1], 1).astype(bool)
    jj = np.arange(P)[None]
    vale = (jj < n_prop[:, None]) & (xs >= 0) & vivo
    cuentas["posiciones_sin_texto"] += int(((jj < n_prop[:, None]) & (xs < 0)
                                            & vivo).sum())
    prev = np.concatenate([np.zeros((len(filas), 1), np.int64), idx[:, :-1]], 1)
    pa = lote["pares"][filas]
    sq_, se_, sl_ = senales_siguiente(pa, m["tau"][filas].astype(np.float32),
                                      B.Params.de(m).fila(filas).temp)
    pares_prev = np.take_along_axis(pa, prev[:, :, None, None], 2)[:, :, 0] \
        .astype(np.float32)
    # termino de par del selector: pares[j, prev, k] - unario[j, k] (el empujon
    # de la memoria va en los dos y se cancela; sin unario, NaN)
    par = (pares_prev - lote["unario"][filas].astype(np.float32)
           if "unario" in lote.datos else np.full(pares_prev.shape, np.nan,
                                                    np.float32))
    mb = (np.nan_to_num(lote["mem_beta"][filas].astype(np.float32))
          if "mem_beta" in lote.datos else np.zeros(cand.shape, np.float32))
    pp = B.Params.de(m).fila(filas)
    pen_cu = lote["pen_cuenta"][filas].astype(np.int64)
    flag0 = (lote["pen_prompt"][filas] != 0) | (pen_cu > 0)
    tau = m["tau"][filas].astype(np.float32)
    punt = lote["punt"][filas].astype(np.float32)
    s_sin = np.zeros(cand.shape, np.float32)
    emp = np.zeros(cand.shape, np.float32)
    for j in range(P):
        ya = np.zeros((len(filas), K), np.int64)
        for q in range(j):
            ya += cand[:, j] == xs[:, q][:, None]
        n = pen_cu[:, j] + ya
        fl = flag0[:, j] | (n > 0)
        s, e, dif = puntaje_sin(pares_prev[:, j], mb[:, j], fl, n, pp.rep, pp.frec,
                                pp.pres, punt[:, j], tau[:, j], j <= n_ac)
        s_sin[:, j], emp[:, j] = s, e
        dd = dif[vale[:, j]]
        dd = dd[np.isfinite(dd)]
        if len(dd):
            autoc.append(np.abs(dd))
    # suc: el que siguio al token anterior
    sg = sen["sig"][filas]
    sig_prev = np.concatenate([sig_a[filas][:, None],
                               np.take_along_axis(sg[:, :-1], idx[:, :-1, None],
                                                  2)[..., 0]], 1)
    suc = (cand == sig_prev[..., None]) & (sig_prev[..., None] >= 0)
    clp = lote["obj_cand_lp"][filas].astype(np.float32)
    clp = np.where((jj <= n_ac[:, None])[..., None], clp, np.nan)
    oe, ol = lote["obj_emit"].astype(np.float64), lote["obj_lse"].astype(np.float64)
    s_ = src[filas]
    lpx = np.where(s_[..., 0] >= 0, oe[s_[..., 0], np.maximum(s_[..., 1], 0)]
                   - ol[s_[..., 0], np.maximum(s_[..., 1], 0)], np.nan)
    mp = B.minp_efectivo(pp.min_p, lote.minp_m(filas))
    # el propuesto por el borrador (indice entre los 16; -1 si no hay)
    pi, ph = _indice(cand, lote["borr"][filas].astype(np.int64))
    prop = np.where(ph & (jj < n_prop[:, None]), pi, -1)
    r, j = np.nonzero(vale)
    f_ = filas[r]
    pedido = m["pedido"][f_].astype(np.int64) + ic * 10_000_000
    out = {
        "cand": cand[r, j], "s_sin": s_sin[r, j], "emp_serv": emp[r, j],
        "en_lista": sen["en_lista"][f_, j], "veces": sen["veces"][f_, j],
        "d": sen["d"][f_, j], "qwen": sen["qwen"][f_, j], "suc": suc[r, j],
        "cand_lp": clp[r, j],
        "y": np.where(hay[r, j], idx[r, j], NINGUNO),
        "j": j, "tramo": m["tramo"][f_], "verificada": j <= n_ac[r],
        "exacto": exacto[f_], "temp": pp.temp[r], "tau": tau[r, j],
        "top_k": pp.top_k[r], "top_p": pp.top_p[r], "min_p": mp[r, j],
        "logp_x": lpx[r, j], "fila": f_.astype(np.int64) + ic * 100_000_000,
        "pedido": pedido, "captura": np.full(len(r), ic), "n_prop": n_prop[r],
        "n_acept": n_ac[r], "prop": prop[r, j], "par": par[r, j],
        "largo": sen["largo"][f_, j], "largo_v": sen["largo_v"][f_, j],
        "largo_x": sen["largo_x"][f_, j], "largo_xv": sen["largo_xv"][f_, j],
        "veces_par": sen["veces_par"][f_, j], "sig_n": sen["sig_n"][f_, j],
        "sig_pri": sen["sig_pri"][f_, j], "sig_pri2": sen["sig_pri2"][f_, j],
        "sig_qmax": sq_[r, j], "sig_ent": se_[r, j], "sig_lse": sl_[r, j],
        "sig_hay": j + 1 < P,
    }
    return {k: np.asarray(v).astype(CAMPOS[k][1]) for k, v in out.items()}


def _pct(a, b) -> float | None:
    return None if not b else round(100.0 * float(a) / float(b), 2)


def resumir(dat: dict[str, np.ndarray], capturas: list[str], cuentas: Counter,
            autoc: np.ndarray) -> dict:
    y, j, tr = dat["y"], dat["j"], dat["tramo"]
    ver = dat["verificada"]
    dentro = y < NINGUNO
    en_y = np.zeros(len(y), bool)
    en_y[dentro] = dat["en_lista"][np.flatnonzero(dentro), y[dentro]]
    res: dict = {"filas": int(len(y)), "verificadas": int(ver.sum()),
                 "cuentas": dict(sorted(cuentas.items())),
                 "autocontrol_punt_tau_menos_pen_pares": {
                     "n": int(len(autoc)),
                     "media": float(autoc.mean()) if len(autoc) else None,
                     "p99": float(np.quantile(autoc, 0.99)) if len(autoc) else None,
                     "max": float(autoc.max()) if len(autoc) else None},
                 "candidatos_con_empujon_servido": _pct(
                     (dat["emp_serv"] != 0).sum(), dat["emp_serv"].size),
                 "por_captura": {}, "por_tramo_posicion": {}}
    for ic, nom in enumerate(capturas):
        s = dat["captura"] == ic
        res["por_captura"][nom] = {
            "filas": int(s.sum()), "verificadas": int((s & ver).sum()),
            "pedidos": int(len(np.unique(dat["pedido"][s]))),
            "dentro_16_pct": _pct((s & ver & dentro).sum(), (s & ver).sum())}
    for t, tn in enumerate(leer.TRAMOS):
        for jj in range(int(j.max()) + 1 if len(j) else 0):
            s = (tr == t) & (j == jj) & ver
            if not s.any():
                continue
            res["por_tramo_posicion"][f"{tn}/{jj}"] = {
                "verificadas": int(s.sum()),
                "dentro_16_pct": _pct((s & dentro).sum(), s.sum()),
                "etiqueta_en_lista_pct": _pct((s & en_y).sum(), (s & dentro).sum()),
                "texto_mas_alla": int(((tr == t) & (j == jj) & ~ver).sum())}
    return res


def armar(base: pathlib.Path, capturas: list[str], a):
    """(conjunto, cuentas, autocontrol) de las ``capturas`` con las opciones ``a``
    (``n_lista``, ``min_tokens``, ``incluir_inexactos``)."""
    partes: list[dict] = []
    cuentas: Counter = Counter()
    autoc: list = []
    for ic, nom in enumerate(capturas):
        t1 = time.time()
        cu: Counter = Counter()
        d = armar_captura(leer.Corrida(base / nom), ic, a, cu, autoc)
        cuentas.update(cu)
        n = len(d.get("y", ()))
        _fila(f"captura {nom}: {n} posiciones ({int(d['verificada'].sum()) if n else 0}"
              f" verificadas) en {time.time() - t1:.0f} s; "
              + ", ".join(f"{k} {v}" for k, v in sorted(cu.items())))
        if n:
            partes.append(d)
    if not partes:
        raise SystemExit("ninguna posicion")
    dat = {k: np.concatenate([p[k] for p in partes]) for k in CAMPOS}
    return dat, cuentas, (np.concatenate(autoc) if autoc else np.zeros(0))


def opciones(ap: argparse.ArgumentParser) -> None:
    """Opciones de que capturas y pedidos entran (compartidas con corrector_largos)."""
    ap.add_argument("--base", default=None, help="carpeta de las corridas "
                    "(por defecto la de informe.base_corridas)")
    ap.add_argument("--capturas", default=",".join(CAPTURAS))
    ap.add_argument("--n-lista", type=int, default=512,
                    help="palabras distintas de la lista (como VLLM_Q4_VIVO_MEMORIA_N)")
    ap.add_argument("--min-tokens", type=int, default=100)
    ap.add_argument("--incluir-inexactos", action="store_true")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--salida", required=True, help="carpeta del conjunto")
    opciones(ap)
    a = ap.parse_args(argv)
    from vivo.informe import base_corridas

    base = pathlib.Path(a.base) if a.base else base_corridas()
    capturas = [x for x in a.capturas.split(",") if x]
    sal = pathlib.Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dat, cuentas, ac = armar(base, capturas, a)
    res = resumir(dat, capturas, cuentas, ac)
    res.update({"capturas": capturas, "n_lista": a.n_lista,
                "min_tokens": a.min_tokens, "incluir_inexactos": a.incluir_inexactos,
                "segundos": time.time() - t0})
    np.savez(sal / "conjunto.npz", **dat)
    (sal / "resumen.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    au = res["autocontrol_punt_tau_menos_pen_pares"]
    _fila(f"autocontrol |punt*tau - pen(pares)| en {au['n']} candidatos: media "
          f"{au['media']}, p99 {au['p99']}, max {au['max']} (pares es fp16)")
    for nom, v in res["por_captura"].items():
        _fila(f"por captura {nom}: {v}")
    for k, v in res["por_tramo_posicion"].items():
        _fila(f"tramo/posicion {k}: {v}")
    _fila(f"total {res['filas']} posiciones, {res['verificadas']} verificadas; "
          f"candidatos con empujon servido {res['candidatos_con_empujon_servido']} %; "
          f"{(sal / 'conjunto.npz').stat().st_size / 2**20:.0f} MiB en {sal} "
          f"({res['segundos']:.0f} s)")


if __name__ == "__main__":
    main()
