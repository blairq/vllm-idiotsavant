"""Ablacion por senal de la capa correctora (fuera de linea, CPU, sin engine).

Sobre una captura del arranque (``DIR``), solo las filas servidas con la version
>= ``--version-min`` y las posiciones con la tau del borrador = 1 (las de
``corrector_vivo.posiciones``: verificadas del grupo vivo, T > 0, con pedido), una
particion por pedidos enteros (los mas recientes apartados, ``--apartar``) y, para
cada variante, una capa de formato 1 entrenada desde los mismos pesos iniciales,
con los mismos pasos, lotes y semilla (``corrector_vivo.entrenar``); las columnas
que la variante saca van en cero al entrenar y al evaluar:

* (a) todas las de la version; (b) solo ``lq_sin`` (con el tramo y la posicion,
  que van siempre); (c) ``lq_sin``, ``par``, ``sig_qmax``, ``sig_ent``, ``sig_lse``;
  (d) todas menos las 7 de la lista; (e) todas menos ``suc``, ``largo``,
  ``veces_par``, ``sig_n``; (f) todas menos ``largo``; (j) todas y dos columnas
  calculadas aca: log q del
  candidato despues de penalizaciones y filtros (sin capa, como ``lq_sin``:
  max(log q, -30) / 10) y 1 si sobrevive a los filtros; (k) ``lq_sin``, ``par``,
  ``sig_qmax``, ``sig_ent``, ``sig_lse``, ``largo``; (l) las de (k) y ``veces_par``;
  (m) todas menos ``par``; (n) menos ``sig_qmax``; (o) menos ``sig_ent``; (p)
  menos ``sig_lse``; (q) menos las tres ``sig_*``; (r) solo ``lq_sin`` y ``par``;
  (t) todas menos ``qw_prev``, ``qw_prev_hay`` y ``qw_top`` (va despues de (a);
  la (s), sin la copia, salio con la version 6: la copia ya no es entrada).
  Una variante que nombra una senal que la version no trae se saltea, y tambien
  una con las mismas columnas en cero que otra anterior (con la version 6, de 9
  senales: (k) y (l) son (t); con la 4, de 6: (f) es (c), y (k) y (l) son (a)).
  La capa en cero es el competidor (0).

Una columna en cero es lo mismo que sacarla de la entrada: no aporta a g y su
columna de W1 recibe gradiente exactamente 0, asi que Adam no la mueve; la capa es
la reducida con W1 inicial = las columnas que quedan de la de la semilla.

Competidores sin parametros en las mismas posiciones apartadas: (0) la cruda (g =
0); (g) q toda en el primer candidato crudo (el de mayor q sin capa: su p); (h) el
min_p del borrador x 2, x 4, x 8 (sin capa); (i) la tau del borrador 0,5 y 0,7 (sin
capa); y la servida (la g capturada).

Una fila por variante: aceptacion esperada sum min(p, q) en lo apartado, diferencia
apareada contra (a) con IC95 por pedido, lo mismo por tramo, exactitud del primero
(el token de mayor q = el de mayor p entre los 16) y, donde su primero no es el
crudo, en que fraccion de esas posiciones acierta la variante y en cuantas el crudo.
Control: (a) contra la servida.

Uso (por el panel): ``lanzar_q4.py herramienta vivo_corrector_ablacion --fondo --tope
420 -- DIR [--version-min 9] [--semilla N] [--apartar-pedidos K]``.

``--estudio tokens DIR [DIR ...]`` (18-12, pedido del dueno): capas por VALOR de
token, por captura. Por posicion verificada: los ids de los 16 candidatos t_1..t_16
(``cand``), el token anterior x (``emit[j - 1]``; en j = 0 el ancla, el ultimo
emitido del paso anterior del mismo pedido, paso - 1) y el real y (``emit[j]``); de
la fila de la cadena i = ns + j del paso anterior, ``tok1``/``tok2`` (primer y
segundo token por la log p del Qwen4, ``lp``). g por candidato sale de tablas por
hash del id o del par de ids (``ESTUDIO``: R1 C[t_k] + sum_m A[t_m, t_k]; R2 + B[x,
t_k]; R3 MLP de vectores por valor; R4 A pesada por la q del borrador; R5 = R2 con
la perdida de aceptacion; R6 = R2 + D[tok1, t_k] + F[tok2, t_k]) y entra como hoy:
pares + tau T clip(g, -G, G), penalizaciones, filtros, softmax. Sin entradas de
posicion ni de tramo. Perdida -log q'(y) (y entre los 16; las otras sin gradiente)
salvo R5 y la referencia (la capa de 6 de hoy), con la aceptacion. Filas de enlace,
cobertura por j, particion (y dentro o fuera de los 16) y una por variante:
aceptacion total, por tramo y por j (informe) con IC por pedido contra la de 6,
fraccion en que el de mayor q' es el real, parametros, celdas tocadas y segundos.
Salida ``estudio_tokens.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import sys
import time

if __name__ == "__main__":
    # los hilos de numpy se fijan antes de importarlo (no compite con el engine)
    _h = "4"
    for _i, _x in enumerate(sys.argv):
        if _x == "--hilos" and _i + 1 < len(sys.argv):
            _h = sys.argv[_i + 1]
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, _h)

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import corrector_vivo as CV  # noqa: E402
from vivo.reproducir import dif_pareada  # noqa: E402

FMT = CV.FMT
K = CV.K
TRAMOS = CV.TRAMOS
SENALES = FMT.SENALES_VIVO
LISTA = ("en_lista", "veces", "lejania", "qwen", "lista_lq", "lista_masa",
         "lista_lmasa")
PARES = ("suc", "largo", "veces_par", "sig_n")
SOLO_C = ("lq_sin", "par", "sig_qmax", "sig_ent", "sig_lse")
SEIS = (*SOLO_C, "largo")
SIGS = ("sig_qmax", "sig_ent", "sig_lse")
QW = ("qw_prev", "qw_prev_hay", "qw_top")


def variantes(senales: tuple[str, ...]) -> tuple:
    """(clave, nombre, columnas en cero, columnas extra) de cada variante sobre las
    senales ``senales``."""
    n = len(senales)
    return (
        ("a", f"las {n}", (), False),
        ("t", "todas menos qw_prev, qw_prev_hay y qw_top", QW, False),
        ("b", "solo lq_sin + tramo + posicion",
         tuple(x for x in senales if x != "lq_sin"), False),
        ("c", "lq_sin, par, sig_qmax, sig_ent, sig_lse",
         tuple(x for x in senales if x not in SOLO_C), False),
        ("d", "todas menos las 7 de la lista", LISTA, False),
        ("e", "todas menos suc, largo, veces_par, sig_n", PARES, False),
        ("f", "todas menos largo", ("largo",), False),
        ("j", f"las {n} + log q filtrada y sobrevive al filtro", (), True),
        ("k", "las 6: lq_sin, par, sig_qmax, sig_ent, sig_lse, largo",
         tuple(x for x in senales if x not in SEIS), False),
        ("l", "las 6 + veces_par",
         tuple(x for x in senales if x not in (*SEIS, "veces_par")), False),
        ("m", "todas menos par", ("par",), False),
        ("n", "todas menos sig_qmax", ("sig_qmax",), False),
        ("o", "todas menos sig_ent", ("sig_ent",), False),
        ("p", "todas menos sig_lse", ("sig_lse",), False),
        ("q", "todas menos sig_qmax, sig_ent, sig_lse", SIGS, False),
        ("r", "solo lq_sin + par + tramo + posicion",
         tuple(x for x in senales if x not in ("lq_sin", "par")), False),
    )


VARIANTES = variantes(SENALES)
MINP_X = (2.0, 4.0, 8.0)
TAUS = (0.5, 0.7)
PARTE = 8192


def _fila(texto: str) -> None:
    print(f"fila corrector_ablacion {texto}", flush=True)


def cargar(raiz: pathlib.Path, version_min: int, G: float) -> tuple[dict, dict]:
    """(posiciones con tau del borrador = 1 de las filas con version >=
    ``version_min``, cuentas). Fragmento a fragmento, sin el campo h."""
    lector = CV.Lector(raiz)
    c: collections.Counter = collections.Counter()
    versiones: collections.Counter = collections.Counter()
    bloques = []
    while True:
        frs = lector.nuevos(tope=1)
        if not frs:
            break
        for fr in frs:
            fr.pop(FMT.CAMPO_H, None)
            d = CV.juntar([fr])
            m = d["meta"]
            n = len(m)
            c["filas"] += n
            for v, k in zip(*np.unique(m["version"], return_counts=True),
                            strict=True):
                versiones[int(v)] += int(k)
            sel = m["version"] >= version_min
            c["filas_version"] += int(sel.sum())
            if not sel.any():
                continue
            c["filas_tau_otra"] += int((sel & (m["tau"] != 1.0).any(1)).sum())
            d = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == n else v)
                 for k, v in d.items()}
            pos, sp = CV.posiciones(d, G)
            c["sin_pedido"] += sp
            if not len(pos["p"]):
                continue
            t1 = pos["tau"] == 1.0
            c["pos_version"] += len(t1)
            c["pos_tau_otra"] += int((~t1).sum())
            bloques.append(CV._tomar(pos, t1))
    c["salteados"] = lector.salteados
    return CV.concatenar(bloques), {"cuentas": dict(c),
                                    "versiones": dict(sorted(versiones.items()))}


def apartar_k(pos: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(entrenar, apartadas) con los ``k`` pedidos mas recientes (por su ultima
    fila) apartados enteros, como ``CV._apartar_pedidos`` con k fijo."""
    ped = pos["pedido"]
    u, inv = np.unique(ped, return_inverse=True)
    if not 1 <= k < len(u):
        raise SystemExit(f"--apartar-pedidos {k}: hay {len(u)} pedidos")
    ultimo = np.zeros(len(u), np.int64)
    np.maximum.at(ultimo, inv, pos["orden"])
    ap = np.isin(ped, u[np.argsort(ultimo)[-k:]])
    return ~ap, ap


def sin_columnas(pos: dict, nombres: tuple[str, ...]) -> dict:
    """La misma ``pos`` con esas senales en cero (``x`` copiado)."""
    if not nombres:
        return pos
    x = pos["x"].copy()
    x[..., [SENALES.index(n) for n in nombres]] = 0
    return {**pos, "x": x}


def columnas_filtradas(pos: dict) -> np.ndarray:
    """[M, 16, 2] float32: max(log q, -30) / 10 con q sin capa despues de
    penalizaciones y filtros (``CV.log_q`` con g = 0), y 1 si sobrevive a los
    filtros."""
    M = len(pos["p"])
    out = []
    for i in range(0, M, PARTE):
        b = CV._tomar(pos, slice(i, i + PARTE))
        lq = CV.log_q(b, np.zeros((len(b["p"]), K), np.float32))
        vivo = np.isfinite(lq)
        out.append(np.stack([np.maximum(np.where(vivo, lq, -30.0), -30.0) / 10.0,
                             vivo], -1).astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, K, 2), np.float32)


def medir(pos: dict, g_de) -> tuple[np.ndarray, np.ndarray]:
    """(aceptacion esperada [M], indice del primero [M]: el de mayor q) con
    ``g_de(b)`` -> g [m, 16] por partes."""
    M = len(pos["p"])
    acc, k = [], []
    for i in range(0, M, PARTE):
        b = CV._tomar(pos, slice(i, i + PARTE))
        lq = CV.log_q(b, g_de(b))
        acc.append(np.minimum(b["p"], np.exp(lq)).sum(-1))
        k.append(np.argmax(np.where(np.isfinite(lq), lq, -np.inf), 1))
    return (np.concatenate(acc).astype(np.float64), np.concatenate(k))


def _cero(b: dict) -> np.ndarray:
    return np.zeros((len(b["p"]), K), np.float32)


def _token(cand: np.ndarray, k: np.ndarray) -> np.ndarray:
    return cand[np.arange(len(k)), k]


class Medida:
    """Las metricas de una variante en lo apartado, contra (a) y el crudo."""

    def __init__(self, Pa: dict) -> None:
        self.ped = Pa["pedido"]
        self.tr = np.asarray(Pa["tramo"]).astype(np.int64)
        self.j = np.asarray(Pa["j"]).astype(np.int64)
        self.cand = Pa["cand"]
        p = Pa["p"].astype(np.float64)
        self.valido = p.max(1) > 0
        self.tok_p = _token(self.cand, p.argmax(1))
        self.acc_cero, k0 = medir(Pa, _cero)
        self.tok_crudo = _token(self.cand, k0)
        self.ref: np.ndarray | None = None

    def fila(self, acc: np.ndarray, tok: np.ndarray) -> dict:
        r = {"aceptacion": float(acc.mean())}
        if self.ref is not None:
            r["contra_a"] = dif_pareada(acc, self.ref, self.ped)
        r["por_tramo"] = {}
        for i, t in enumerate(TRAMOS):
            m_ = self.tr == i
            if not m_.any():
                continue
            x = {"aceptacion": float(acc[m_].mean()), "posiciones": int(m_.sum())}
            if self.ref is not None:
                x["contra_a"] = dif_pareada(acc[m_], self.ref[m_], self.ped[m_])
            r["por_tramo"][t] = x
        r["por_j"] = {}
        for j in range(FMT.P):
            m_ = self.j == j
            if not m_.any():
                continue
            x = {"aceptacion": float(acc[m_].mean()), "posiciones": int(m_.sum())}
            if self.ref is not None:
                x["contra_a"] = dif_pareada(acc[m_], self.ref[m_], self.ped[m_])
            r["por_j"][j] = x
        v = self.valido
        distinto = (tok != self.tok_crudo) & v
        nd = int(distinto.sum())
        r["exacto"] = float((tok == self.tok_p)[v].mean()) if v.any() else None
        r["distinto"] = float(nd / max(int(v.sum()), 1))
        r["distinto_n"] = nd
        r["acierta_variante"] = (float((tok == self.tok_p)[distinto].mean()) if nd
                                 else None)
        r["acierta_crudo"] = (float((self.tok_crudo == self.tok_p)[distinto].mean())
                              if nd else None)
        return r


def _ic(x: dict | None) -> str:
    if not x or x.get("dif") is None:
        return "-"
    c = x.get("ic95")
    return (f"{x['dif']:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]" if c
            else f"{x['dif']:+.4f} sin intervalo")


def _pc(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def texto(clave: str, nombre: str, r: dict) -> str:
    t = f"({clave}) {nombre}: aceptacion {r['aceptacion']:.4f}"
    if "contra_a" in r:
        g = r["contra_a"].get("grupos")
        t += f"; contra (a) {_ic(r['contra_a'])} ({g} pedidos)"
    t += "; por tramo " + ", ".join(
        f"{n} {x['aceptacion']:.4f}"
        + (f" {_ic(x['contra_a'])}" if "contra_a" in x else "")
        for n, x in r["por_tramo"].items())
    t += (f"; primero exacto {_pc(r['exacto'])} (token de mayor q = el de mayor p "
          f"entre los 16); primero distinto del crudo en {_pc(r['distinto'])} de "
          f"las posiciones ({r['distinto_n']}): ahi acierta la variante "
          f"{_pc(r['acierta_variante'])}, el crudo {_pc(r['acierta_crudo'])}")
    if "segundos" in r:
        t += f" ({r['segundos']} s)"
    return t


def ablacion(a, salida: pathlib.Path) -> dict:
    t0 = time.time()
    carpetas = a.carpeta if isinstance(a.carpeta, list) else [a.carpeta]
    if len(carpetas) != 1:
        _fila("MAL la ablacion toma una sola carpeta (varias: --estudio)")
        raise SystemExit(2)
    raiz = pathlib.Path(carpetas[0])
    if not FMT.fragmentos(raiz):
        _fila(f"MAL sin fragmentos en {raiz}")
        raise SystemExit(2)
    pos, info = cargar(raiz, a.version_min, a.G)
    c = info["cuentas"]
    M = len(pos.get("p", ()))
    _fila(f"datos {raiz}: filas {c['filas']} (por version servida "
          + ", ".join(f"v{v} {n}" for v, n in info["versiones"].items())
          + f"); con version >= {a.version_min} {c.get('filas_version', 0)} (de "
          f"esas con alguna tau del borrador distinta de 1 "
          f"{c.get('filas_tau_otra', 0)}); posiciones verificadas con pedido "
          f"{c.get('pos_version', 0)}, con tau distinta de 1 (dejadas) "
          f"{c.get('pos_tau_otra', 0)}; quedan {M}; dejadas por pedido -1 "
          f"{c.get('sin_pedido', 0)}; fragmentos salteados {c['salteados']} "
          f"({time.time() - t0:.0f} s)")
    if not M:
        raise SystemExit(2)
    ped = pos["pedido"]
    tr = np.asarray(pos["tramo"]).astype(np.int64)
    ent, ap = (apartar_k(pos, a.apartar_pedidos) if a.apartar_pedidos
               else CV._apartar_pedidos(pos, a.apartar))
    por_tramo = {t: {"filas": int(len(np.unique(pos["orden"][tr == i]))),
                     "posiciones": int((tr == i).sum()),
                     "pedidos": int(len(np.unique(ped[tr == i]))),
                     "entrenar": int((ent & (tr == i)).sum()),
                     "apartadas": int((ap & (tr == i)).sum())}
                 for i, t in enumerate(TRAMOS)}
    r: dict = {"carpeta": str(raiz), "version_min": a.version_min, **info,
               "posiciones": M, "filas": int(len(np.unique(pos["orden"]))),
               "pedidos": int(len(np.unique(ped))),
               "pedidos_apartados": int(len(np.unique(ped[ap]))),
               "apartadas": int(ap.sum()), "por_tramo": por_tramo}
    _fila(f"particion: {r['filas']} filas, {M} posiciones, {r['pedidos']} pedidos; "
          f"apartados los {r['pedidos_apartados']} pedidos mas recientes enteros "
          f"({r['apartadas']} posiciones, {100 * ap.mean():.1f} %); por tramo "
          "(filas/posiciones/pedidos, entrenar/apartadas) "
          + ", ".join(f"{t} {x['filas']}/{x['posiciones']}/{x['pedidos']}, "
                      f"{x['entrenar']}/{x['apartadas']}"
                      for t, x in por_tramo.items())
          + f"; las variantes: {a.pasos} pasos, lote {a.lote}, lr {a.lr}, semilla "
          f"{a.semilla}, oculta {a.oculta}, mismos pesos iniciales y lotes")
    if r["pedidos_apartados"] < 5 or ent.sum() < 1000:
        _fila("MAL pocos datos para comparar (menos de 5 pedidos apartados o de "
              "1000 posiciones para entrenar)")
        raise SystemExit(2)
    xa = pos["x"][ap].astype(np.float32)
    r["no_cero"] = {n: float((xa[..., i] != 0).mean()) for i, n in enumerate(SENALES)}
    del xa
    _fila("senales en lo apartado, fraccion de celdas distintas de 0: " + ", ".join(
        f"{n} {100 * v:.1f} %" for n, v in r["no_cero"].items()))
    Pa0 = CV._tomar(pos, ap)
    med = Medida(Pa0)
    filas: dict = {}
    accs: dict = {}
    vistas: dict = {}
    for clave, nombre, cero, extra in VARIANTES:
        faltan = CV.faltan_senales(cero)
        if faltan:
            # nombradas para la version 3: con otra, la variante no es la misma
            _fila(f"({clave}) {nombre}: salteada, la version {FMT.SENALES_VERSION} "
                  f"de las senales no trae {', '.join(faltan)}")
            continue
        igual = vistas.setdefault((frozenset(cero), extra), clave)
        if igual != clave:
            # mismas columnas en cero: la misma capa, no se entrena otra vez
            _fila(f"({clave}) {nombre}: salteada, con la version "
                  f"{FMT.SENALES_VERSION} de las senales es la misma que ({igual})")
            continue
        t1 = time.time()
        P_ = sin_columnas(pos, cero)
        if extra:
            P_ = {**P_, "xn": columnas_filtradas(P_)}
        w0 = CV.inicial_ext(a.semilla, a.oculta, 2 if extra else 0)
        w, hist = CV.entrenar(w0, CV._tomar(P_, ent), a.pasos, a.lote, a.lr,
                              a.semilla)
        Pa = CV._tomar(P_, ap)
        del P_
        acc, k = medir(Pa, lambda b, w=w: CV.g_de(w, b))
        accs[clave] = acc
        if clave == "a":
            med.ref = acc
        x = med.fila(acc, _token(Pa["cand"], k))
        x["perdida_cada_100"] = hist
        x["segundos"] = round(time.time() - t1, 1)
        filas[clave] = x
        _fila(texto(clave, nombre, x))
    comp = [("0", "cruda (g = 0)", med.acc_cero, med.tok_crudo)]
    p_tok = (Pa0["cand"] == med.tok_crudo[:, None]) * Pa0["p"].astype(np.float64)
    comp.append(("g", "q toda en el primer candidato crudo", p_tok.sum(1),
                 med.tok_crudo))
    for x_ in MINP_X:
        b = {**Pa0, "min_p": np.minimum(Pa0["min_p"] * np.float32(x_),
                                        np.float32(1.0)).astype(np.float32)}
        acc, k = medir(b, _cero)
        comp.append((f"h x{x_:g}", f"min_p del borrador x {x_:g}, sin capa", acc,
                     _token(Pa0["cand"], k)))
    for t_ in TAUS:
        b = {**Pa0, "tau": np.full(len(Pa0["p"]), t_, np.float32)}
        acc, k = medir(b, _cero)
        comp.append((f"i tau {t_:g}", f"tau del borrador {t_:g}, sin capa", acc,
                     _token(Pa0["cand"], k)))
    acc, k = medir(Pa0, lambda b: b["g_serv"].astype(np.float32))
    comp.append(("servida", "la servida (g capturada)", acc, _token(Pa0["cand"], k)))
    for clave, nombre, acc, tok in comp:
        x = med.fila(acc, tok)
        filas[clave] = x
        accs[clave] = acc
        _fila(texto(clave, nombre, x))
    ctl = dif_pareada(accs["a"], accs["servida"], med.ped)
    ctl_t = {t: dif_pareada(accs["a"][m_], accs["servida"][m_], med.ped[m_])
             for i, t in enumerate(TRAMOS) for m_ in [med.tr == i] if m_.any()}
    r["control"] = {"a_menos_servida": ctl, "por_tramo": ctl_t}
    _fila(f"control (a) reentrenada desde cero contra la servida (g capturada, "
          f"versiones >= {a.version_min}) en lo apartado: {_ic(ctl)} "
          f"({ctl.get('grupos')} pedidos); por tramo "
          + ", ".join(f"{t} {_ic(x)}" for t, x in ctl_t.items()))
    r["variantes"] = filas
    r["segundos"] = round(time.time() - t0, 1)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "ablacion.json").write_text(json.dumps(r, indent=1, default=float))
    _fila(f"fin: {r['segundos']} s; {salida / 'ablacion.json'}")
    return r


# --- estudio por valor de token (``--estudio tokens``, 18-12) ------------------------
# Por posicion verificada (pedido, paso, j): los ids de los 16 candidatos del
# borrador t_1..t_16, el token anterior x (j >= 1: el emitido en j - 1; j = 0: el
# ancla, el ultimo emitido del paso anterior del mismo pedido, paso - 1) y el token
# real y (el emitido en j). g por candidato sale de tablas por valor (hash del id o
# del par de ids, en cero al arrancar) y entra como hoy: pares + tau T clip(g, -G, G).
# Sin entradas de posicion ni de tramo ni de puesto entre los 16. La capa de 6 de hoy
# (las 6 senales leidas por nombre de capturas v3, v4, v5 o v6) es la referencia.
# R6 suma ``tok1``/``tok2``: el primer y el segundo token por la log p del Qwen4 en la
# fila de la cadena i = ns + j del paso anterior (i < nb). ``NO_HAY``: id reservado.
SEIS_ORDEN = ("lq_sin", "par", "largo", "sig_qmax", "sig_ent", "sig_lse")
# v3: las 17 de antes de la v4 (638d0c4471^), de donde salen las 6 por nombre
NOMBRES_V3 = ("lq_sin", "en_lista", "veces", "lejania", "qwen", "suc", "lista_lq",
              "lista_masa", "lista_lmasa", "par", "largo", "veces_par", "sig_qmax",
              "sig_ent", "sig_lse", "sig_n", "sig_hay")
NOMBRES_VERSION = {3: NOMBRES_V3, 4: SEIS_ORDEN, 5: (*SEIS_ORDEN, "copia", "copia_hay"),
                   6: tuple(FMT.SENALES_VIVO)}
VOCAB = 248320           # vocabulario del Qwen4
NO_HAY = VOCAB           # id reservado: sin dato
BITS = {"C": 18, "A": 20, "B": 18, "D": 18, "F": 18, "E": 16}
EMB_D = 16               # R3: vectores por valor, 2^16 lugares x 16
TABLAS = ("C", "A", "B", "D", "F", "E")
# (clave, descripcion, tablas, mlp de las 6, pesar A por q del borrador, perdida)
ESTUDIO = (
    ("seis", "la capa de 6 de hoy (referencia; aceptacion)",
     {"seis": True, "perdida": "acep"}),
    ("R1", "C[t_k] + sum_m A[t_m, t_k] (solo valores)",
     {"tablas": ("C", "A"), "perdida": "token"}),
    ("R2", "R1 + B[x, t_k] (token anterior real)",
     {"tablas": ("C", "A", "B"), "perdida": "token"}),
    ("R3", "MLP([E[t_k], media_m E[t_m], E[x]])",
     {"tablas": ("E",), "perdida": "token"}),
    ("R4", "R2 con A pesada por la q del borrador: sum_m q_m A[t_m, t_k]",
     {"tablas": ("C", "A", "B"), "pesar_q": True, "perdida": "token"}),
    ("R5", "R2 entrenada con la aceptacion sum min(p, q') (perdida de hoy)",
     {"tablas": ("C", "A", "B"), "perdida": "acep"}),
    ("R6", "R2 + D[tok1, t_k] + F[tok2, t_k] (Qwen4 del paso anterior)",
     {"tablas": ("C", "A", "B", "D", "F"), "perdida": "token"}),
)
_C1 = np.uint64(0x9E3779B97F4A7C15)
_C2 = np.uint64(0xBF58476D1CE4E5B9)


def _hash(a: np.ndarray, bits: int, b: np.ndarray | None = None) -> np.ndarray:
    """Lugar en una tabla de 2^bits de un id (o de un par de ids)."""
    x = np.asarray(a).astype(np.uint64) * _C1
    if b is not None:
        x = (x ^ np.asarray(b).astype(np.uint64)) * _C2
    x ^= x >> np.uint64(29)
    return (x >> np.uint64(64 - bits)).astype(np.int64)


def leer_estudio(d: pathlib.Path) -> dict:
    """Un fragmento con ``x`` = las 6 de ``SEIS_ORDEN`` sacadas por nombre segun la
    version de sus senales (``NOMBRES_VERSION``); ValueError si no se sabe."""
    fr = FMT.leer_fragmento(d, x_otra_version=True)
    w = fr["x"].shape[-1]
    ver = FMT.version_de_fragmento(d, w)
    nombres = NOMBRES_VERSION.get(ver)
    if nombres is None or len(nombres) != w:
        raise FMT.SenalesDeOtraVersion(f"{d}: senales version {ver} ({w})")
    fr["x"] = np.ascontiguousarray(fr["x"][..., [nombres.index(n)
                                                 for n in SEIS_ORDEN]])
    fr["_version_senales"] = ver
    return fr


def fragmento_estudio(d: pathlib.Path, version_min: int, G: float, c, vers_s,
                      versiones) -> tuple[dict | None, dict | None]:
    """(posiciones con tau 1 o None, filas con pedido para ``enlazar`` o None) de
    un fragmento; suma en las cuentas ``c``, ``vers_s`` y ``versiones``. Lo usa
    ``cargar_estudio`` y el entrenador en vivo de la tabla (``tabla_r2_vivo``)."""
    try:
        fr = leer_estudio(d)
    except (OSError, ValueError, EOFError):
        c["salteados"] += 1
        return None, None
    vers_s[int(fr.pop("_version_senales"))] += 1
    fr.pop(FMT.CAMPO_H, None)
    fr["_numero"] = int(d.name)
    dd = CV.juntar([fr])
    m = dd["meta"]
    n = len(m)
    c["filas"] += n
    con = m["pedido"] >= 0
    bono = ((dd["origen"] == FMT.ORIGEN_BONO).any(1) if "origen" in dd
            else np.zeros(n, bool))
    tabla = {"orden": dd["orden"][con], "pedido": m["pedido"][con],
             "paso": m["paso"][con], "ns": m["ns"][con].astype(np.int64),
             "nb": m["nb"][con].astype(np.int64), "cand": dd["cand"][con],
             "lp": dd["lp"][con], "emit": dd["emit"][con], "bono": bono[con]}
    for v, k in zip(*np.unique(m["version"], return_counts=True), strict=True):
        versiones[int(v)] += int(k)
    sel = m["version"] >= version_min
    if not sel.any():
        return None, tabla
    d2 = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == n else v)
          for k, v in dd.items()}
    pos, sp = CV.posiciones(d2, G)
    c["sin_pedido"] += sp
    if not len(pos["p"]):
        return None, tabla
    t1 = pos["tau"] == 1.0
    c["pos_tau_otra"] += int((~t1).sum())
    return CV._tomar(pos, t1), tabla


def cargar_estudio(raiz: pathlib.Path, version_min: int, G: float
                   ) -> tuple[dict, dict, dict]:
    """(posiciones como ``cargar`` con las 6 por nombre, tabla de todas las filas
    con pedido para buscar el paso anterior, cuentas)."""
    c: collections.Counter = collections.Counter()
    vers_s: collections.Counter = collections.Counter()
    versiones: collections.Counter = collections.Counter()
    bloques, tabla = [], []
    for d in FMT.fragmentos(raiz):
        b, t = fragmento_estudio(d, version_min, G, c, vers_s, versiones)
        if t is not None:
            tabla.append(t)
        if b is not None:
            bloques.append(b)
    T = ({k: np.concatenate([t[k] for t in tabla]) for k in tabla[0]} if tabla
         else {})
    return CV.concatenar(bloques), T, {
        "cuentas": dict(c), "versiones": dict(sorted(versiones.items())),
        "versiones_senales": dict(sorted(vers_s.items()))}


def enlazar(pos: dict, T: dict) -> dict:
    """Por posicion (paso t + 1, j): la fila del mismo pedido con paso - 1 (t) y de
    ella la fila de la cadena i = ns + j (i < nb, no toda NaN): ``tok1``, ``tok2``
    (``NO_HAY`` si no hay), el emitido en (t + 1, j) y las cuentas por motivo."""
    o = np.argsort(T["orden"], kind="stable")
    so = T["orden"][o]
    k_ = np.searchsorted(so, pos["orden"])
    if not (k_ < len(so)).all() or not (so[np.minimum(k_, len(so) - 1)]
                                        == pos["orden"]).all():
        raise SystemExit("posiciones sin su fila en la tabla")
    g = o[k_]
    lex = np.lexsort((T["paso"], T["pedido"]))
    a_, b_ = lex[:-1], lex[1:]
    mismo = T["pedido"][a_] == T["pedido"][b_]
    seguido = mismo & (T["paso"][b_] == T["paso"][a_] + 1)
    prev = np.full(len(T["orden"]), -1, np.int64)
    prev[b_[seguido]] = a_[seguido]
    j = pos["j"].astype(np.int64)
    src = prev[g]
    hay_prev = src >= 0
    s0 = np.maximum(src, 0)
    i = T["ns"][s0] + j
    en_cola = hay_prev & (i < np.minimum(T["nb"][s0], FMT.P))
    i0 = np.minimum(i, FMT.P - 1)
    L = T["lp"][s0, i0].astype(np.float64)
    C = T["cand"][s0, i0].astype(np.int64)
    Lf = np.where(np.isnan(L), -np.inf, L)
    hay = en_cola & np.isfinite(Lf).any(1)
    orden = np.argsort(-Lf, axis=1, kind="stable")
    Cs = np.take_along_axis(C, orden, 1)
    Ls = np.take_along_axis(Lf, orden, 1)
    tok1 = Cs[:, 0]
    m2 = (Cs != tok1[:, None]) & np.isfinite(Ls)
    hay2 = hay & m2.any(1)
    tok2 = Cs[np.arange(len(Cs)), np.argmax(m2, 1)]
    # el token anterior: j >= 1, el emitido en j - 1 (en una posicion verificada es
    # el camino); j = 0, el ancla = el ultimo emitido del paso anterior
    ns_prev = T["ns"][s0]
    ancla = T["emit"][s0, np.maximum(ns_prev - 1, 0)].astype(np.int64)
    hay_ancla = hay_prev & (ns_prev >= 1) & (ancla >= 0)
    x_prev = np.where(j >= 1, T["emit"][g, np.maximum(j - 1, 0)].astype(np.int64),
                      np.where(hay_ancla, ancla, NO_HAY))
    x_prev = np.where(x_prev >= 0, x_prev, NO_HAY)
    y = T["emit"][g, j].astype(np.int64)
    return {"tok1": np.where(hay, tok1, NO_HAY), "tok2": np.where(hay2, tok2, NO_HAY),
            "emit": y, "x": x_prev, "hay": hay, "hay2": hay2,
            "bono": hay & T["bono"][s0],
            "cuentas": {"posiciones": len(j),
                        "j0_sin_ancla": int(((j == 0) & ~hay_ancla).sum()),
                        "x_sin_dato": int((x_prev == NO_HAY).sum()),
                        "y_sin_dato": int((y < 0).sum()),
                        "sin_paso_anterior": int((~hay_prev).sum()),
                        "anterior_sin_cola": int((hay_prev & ~en_cola).sum()),
                        "cola_sin_lp": int((en_cola & ~hay).sum()),
                        "con_fuente": int(hay.sum()),
                        "fuente_con_hoja_aceptada": int((hay & T["bono"][s0]).sum()),
                        "filas_paso_repetido": int((mismo & (T["paso"][b_]
                                                             == T["paso"][a_])).sum())}}


def cobertura(pos: dict, e: dict) -> dict:
    """Por j y en total: fraccion con fila fuente; con fuente, fraccion con tok1
    (tok2) entre los 16 del paso t + 1; donde esta, fraccion en que es el token que
    el Qwen4 emitio en esa posicion (el techo de la idea); y, de referencia, tok1 ==
    emitido aunque no este entre los 16 y el emitido entre los 16."""
    cand = pos["cand"].astype(np.int64)
    j = pos["j"].astype(np.int64)
    en1 = (cand == e["tok1"][:, None]).any(1) & e["hay"]
    en2 = (cand == e["tok2"][:, None]).any(1) & e["hay2"]
    ok1 = e["tok1"] == e["emit"]
    ok2 = e["tok2"] == e["emit"]
    emit16 = (cand == e["emit"][:, None]).any(1)

    def frac(a, base):
        return float(a[base].mean()) if base.any() else None

    out = {}
    for clave, m_ in [("total", np.ones(len(j), bool))] + [
            (f"j{x}", j == x) for x in range(FMT.P)]:
        if not m_.any():
            continue
        h = e["hay"] & m_
        out[clave] = {"n": int(m_.sum()), "fuente": frac(e["hay"], m_),
                      "tok1_en_16": frac(en1, h), "tok2_en_16": frac(en2,
                                                                     e["hay2"] & m_),
                      "tok1_emitido_si_en_16": frac(ok1, en1 & m_),
                      "tok2_emitido_si_en_16": frac(ok2, en2 & m_),
                      "tok1_emitido": frac(ok1, h),
                      "emitido_en_16": frac(emit16, m_)}
    return out


def _primeros(cand: np.ndarray) -> np.ndarray:
    """[M, 16] bool: primera aparicion de cada id entre los 16."""
    igual = cand[:, :, None] == cand[:, None, :]
    return ~np.tril(igual, -1).any(2)


def _rasgos(b: dict, spec: dict) -> dict:
    """Las entradas de una variante para el lote ``b`` (numpy): lugares de tabla
    por valor de token (y, para la referencia, las 6 con tramo y j)."""
    cand = b["cand"].astype(np.int64)
    M = len(cand)
    ts = spec.get("tablas", ())
    r: dict = {}
    if spec.get("seis"):
        tr = np.eye(FMT.NT, dtype=np.float32)[np.asarray(b["tramo"], np.int64)]
        jj = np.eye(FMT.P, dtype=np.float32)[np.asarray(b["j"], np.int64)]
        oh = np.concatenate([tr, jj], -1)
        r["num"] = np.concatenate(
            [b["x"].astype(np.float32),
             np.broadcast_to(oh[:, None, :], (M, K, oh.shape[-1]))], -1)
    prim = _primeros(cand)
    r["prim"] = prim.astype(np.float32)
    xp = np.broadcast_to(b["xprev"][:, None], (M, K))
    if "C" in ts:
        r["C"] = _hash(cand, BITS["C"])
    if "A" in ts:
        # [M, m, k]: el par (t_m predicho, t_k candidato)
        r["A"] = _hash(cand[:, :, None], BITS["A"], cand[:, None, :])
        w = prim.astype(np.float32)
        if spec.get("pesar_q"):
            w = w * b["qb"].astype(np.float32)
        r["wA"] = w
    if "B" in ts:
        r["B"] = _hash(xp, BITS["B"], cand)
    if "D" in ts:
        r["D"] = _hash(np.broadcast_to(b["tok1"][:, None], (M, K)), BITS["D"], cand)
        r["F"] = _hash(np.broadcast_to(b["tok2"][:, None], (M, K)), BITS["F"], cand)
    if "E" in ts:
        r["E"] = _hash(cand, BITS["E"])
        r["Ex"] = _hash(b["xprev"], BITS["E"])
    return r


def modelo_inicial(spec: dict, semilla: int, oculta: int) -> dict:
    """Pesos numpy: las tablas por valor en cero (g = 0 al arrancar); R3, vectores
    al azar chicos y su MLP (ultima capa en cero); la referencia, la MLP de las 6
    con tramo y j (como la capa de hoy)."""
    r = np.random.default_rng(semilla)
    w: dict = {}
    ts = spec.get("tablas", ())
    n = (6 + FMT.NT + FMT.P if spec.get("seis") else 0) + (
        3 * EMB_D if "E" in ts else 0)
    if n:
        w["W1"] = (r.standard_normal((oculta, n)) * 0.1 / np.sqrt(n)).astype(
            np.float32)
        w["b1"] = np.zeros(oculta, np.float32)
        w["w2"] = np.zeros(oculta, np.float32)
        w["b2"] = np.zeros(1, np.float32)
    for t in ts:
        if t == "E":
            w["E"] = (np.random.default_rng(semilla + 1)
                      .standard_normal((1 << BITS["E"], EMB_D)) * 0.1).astype(
                np.float32)
        else:
            w[t] = np.zeros(1 << BITS[t], np.float32)
    return w


def _g_torch(W: dict, f: dict):
    """g [M, 16] sin recorte (torch)."""
    import torch

    g = None

    def sumar(t):
        return t if g is None else g + t

    if "W1" in W:
        if "E" in W:
            e = W["E"][torch.from_numpy(f["E"])]                  # [M, 16, d]
            pr = torch.from_numpy(f["prim"])[..., None]
            media = (e * pr).sum(1) / pr.sum(1).clamp(min=1.0)    # [M, d]
            ex = W["E"][torch.from_numpy(f["Ex"])]                # [M, d]
            z = torch.cat([e, media[:, None].expand(-1, K, -1),
                           ex[:, None].expand(-1, K, -1)], -1)
        else:
            z = torch.from_numpy(np.ascontiguousarray(f["num"]))
        h = torch.relu(z @ W["W1"].T + W["b1"])
        g = h @ W["w2"] + W["b2"][0]
    if "C" in W:
        g = sumar(W["C"][torch.from_numpy(f["C"])])
    if "A" in W:
        g = sumar((W["A"][torch.from_numpy(f["A"])]
                   * torch.from_numpy(f["wA"])[:, :, None]).sum(1))
    if "B" in W:
        g = sumar(W["B"][torch.from_numpy(f["B"])])
    if "D" in W:
        g = sumar(W["D"][torch.from_numpy(f["D"])] + W["F"][torch.from_numpy(f["F"])])
    return g


def _sp_torch(g, b: dict):
    """(puntajes recorridos con g, penalizados [M, 16]; tau T [M, 1]) (torch), el
    mismo orden que ``CV._adelante``."""
    import torch

    esc = torch.from_numpy((b["tau"] * b["temp"]).astype(np.float32))[:, None]
    s1 = torch.from_numpy(b["s"]) + esc * g
    rep = torch.from_numpy(b["rep"].astype(np.float32))[:, None]
    fl = torch.from_numpy(b["flag"]) & (rep != 1.0)
    sp = torch.where(fl, torch.where(s1 > 0, s1 / rep, s1 * rep), s1)
    nn_ = torch.from_numpy(b["n"].astype(np.float32))
    sp = sp - torch.from_numpy(b["frec"].astype(np.float32))[:, None] * nn_ \
        - torch.from_numpy(b["pres"].astype(np.float32))[:, None] * (nn_ > 0)
    return sp, esc


def acep_torch(g, b: dict):
    """sum_k min(p, q') [M] (torch) con g ya recortada: el mismo orden que
    ``CV._adelante`` sin mascara blanda ni mezcla (penalizaciones, filtros sin
    gradiente sobre los puntajes, softmax)."""
    import torch

    sp, esc = _sp_torch(g, b)
    with torch.no_grad():
        sf = CV.B.filtrar(sp.numpy(), b["temp"], b["top_k"], b["top_p"],
                          b["min_p"])
    vivo = torch.from_numpy(np.isfinite(sf))
    q = torch.softmax(torch.where(vivo, sp / esc, torch.tensor(-float("inf"))), -1)
    return torch.minimum(torch.from_numpy(b["p"]), q).sum(-1)


def perdida_token(g, b: dict):
    """(-mean log q'(y) en las posiciones con y entre los 16, cuantas): q' sin los
    filtros (como el termino ``mezcla`` de ``CV._adelante``; con los filtros, y
    filtrado daria -inf); y repetido entre los 16 suma sus lugares."""
    import torch

    sp, esc = _sp_torch(g, b)
    hit = torch.from_numpy(b["cand"].astype(np.int64) == b["y"][:, None])
    ok = hit.any(1)
    if not bool(ok.any()):
        return (sp * 0).sum(), 0
    ls = torch.log_softmax((sp / esc)[ok], -1)
    lpy = torch.logsumexp(torch.where(hit[ok], ls, torch.tensor(-float("inf"))), 1)
    return -lpy.mean(), int(ok.sum())


def _recortar(g, b: dict):
    import torch

    G = torch.from_numpy(b["G"])[:, None]
    return torch.maximum(torch.minimum(g, G), -G)


def entrenar_estudio(spec: dict, pos: dict, pasos: int, lote: int, lr: float,
                     lr_tabla: float, semilla: int, oculta: int
                     ) -> tuple[dict, list[float], dict, dict]:
    """Adam, lotes de la semilla (como ``CV.entrenar``), sobre la perdida de la
    variante: ``acep`` = -sum_k min(p, q'); ``token`` = -log q'(y) (``perdida_token``).
    Las tablas con ``lr_tabla``, la MLP con ``lr``. Devuelve (pesos, perdida cada
    100 pasos, celdas tocadas por tabla, posiciones con gradiente del token)."""
    import torch

    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    W = {k: torch.tensor(v, requires_grad=True)
         for k, v in modelo_inicial(spec, semilla, oculta).items()}
    tablas = [v for k, v in W.items() if k in TABLAS]
    resto = [v for k, v in W.items() if k not in TABLAS]
    opt = torch.optim.Adam(([{"params": resto, "lr": lr}] if resto else [])
                           + ([{"params": tablas, "lr": lr_tabla}] if tablas
                              else []))
    toc = {k: np.zeros(len(v), bool) for k, v in W.items() if k in TABLAS}
    M = len(pos["p"])
    hist, acum, con_y, vistas = [], 0.0, 0, 0
    for paso in range(1, pasos + 1):
        b = CV._tomar(pos, rng.integers(0, M, min(lote, M)))
        f = _rasgos(b, spec)
        g = _recortar(_g_torch(W, f), b)
        if spec["perdida"] == "token":
            loss, n_y = perdida_token(g, b)
            con_y += n_y
        else:
            loss = -acep_torch(g, b).mean()
        vistas += len(b["p"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        for k in toc:
            if k == "A":
                toc[k][f["A"][np.broadcast_to(f["wA"][:, :, None] > 0,
                                              f["A"].shape)]] = True
            elif k == "E":
                toc[k][f["E"]] = True
                toc[k][f["Ex"]] = True
            else:
                toc[k][f[k]] = True
        acum += float(loss.detach())
        if paso % 100 == 0:
            hist.append(round(acum / 100, 5))
            acum = 0.0
    return ({k: v.detach() for k, v in W.items()}, hist,
            {k: int(v.sum()) for k, v in toc.items()},
            {"vistas": vistas, "con_y_en_16": con_y})


def g_estudio(W: dict, spec: dict, b: dict) -> np.ndarray:
    """g recortada [M, 16] (numpy) de unos pesos del estudio."""
    import torch

    with torch.no_grad():
        return _recortar(_g_torch(W, _rasgos(b, spec)), b).numpy().astype(
            np.float32)


def _texto_cobertura(nombre: str, cob: dict) -> str:
    def un(x):
        return (f"n {x['n']}, fuente {_pc(x['fuente'])}, tok1 entre los 16 "
                f"{_pc(x['tok1_en_16'])}, tok2 entre los 16 {_pc(x['tok2_en_16'])}; "
                f"donde esta, es el emitido: tok1 {_pc(x['tok1_emitido_si_en_16'])}, "
                f"tok2 {_pc(x['tok2_emitido_si_en_16'])}; tok1 = emitido (este o no "
                f"entre los 16) {_pc(x['tok1_emitido'])}; emitido entre los 16 "
                f"{_pc(x['emitido_en_16'])}")
    return (f"[{nombre}] cobertura (techo) total: {un(cob['total'])}; por j: "
            + " | ".join(f"{k} {un(v)}" for k, v in cob.items() if k != "total"))


def _texto_estudio(nombre: str, clave: str, desc: str, r: dict) -> str:
    t = f"[{nombre}] ({clave}) {desc}: aceptacion {r['aceptacion']:.4f}"
    if "contra_a" in r:
        t += (f"; contra (seis) {_ic(r['contra_a'])} "
              f"({r['contra_a'].get('grupos')} pedidos)")
    t += "; por tramo " + ", ".join(
        f"{n} {x['aceptacion']:.4f}"
        + (f" {_ic(x['contra_a'])}" if "contra_a" in x else "")
        for n, x in r["por_tramo"].items())
    t += "; por j (solo informe) " + ", ".join(
        f"j{n} {x['aceptacion']:.4f}"
        + (f" {_ic(x['contra_a'])}" if "contra_a" in x else "")
        for n, x in r["por_j"].items())
    t += (f"; el de mayor q' es el token real en {_pc(r['real'])} de las "
          f"posiciones ({_pc(r['real_si_en_16'])} donde el real esta entre los 16)")
    if "parametros" in r:
        t += (f"; parametros {r['parametros']}, celdas de tabla tocadas "
              + (", ".join(f"{k} {v}" for k, v in r["tocadas"].items()) or "-")
              + f", entrenamiento {r['segundos']} s")
        if r.get("perdida") == "token":
            u = r["uso"]
            t += (f", perdida token: con el real entre los 16 {u['con_y_en_16']} de "
                  f"{u['vistas']} posiciones vistas (las otras sin gradiente)")
    return t


def estudio(a, salida: pathlib.Path) -> dict:
    """``--estudio tokens``: por captura, cobertura y las variantes de ``ESTUDIO``
    (cada una de cero, misma particion por pedidos, lotes y semilla) contra las 6
    de hoy, mas la cruda."""
    todo: dict = {}
    for carpeta in a.carpeta:
        t0 = time.time()
        raiz = pathlib.Path(carpeta)
        nombre = raiz.name
        if not FMT.fragmentos(raiz):
            _fila(f"[{nombre}] MAL sin fragmentos en {raiz}")
            raise SystemExit(2)
        pos, T, info = cargar_estudio(raiz, a.version_min, a.G)
        c = info["cuentas"]
        M = len(pos.get("p", ()))
        _fila(f"[{nombre}] datos {raiz}: filas {c.get('filas', 0)} (version de las "
              "senales por fragmento "
              + ", ".join(f"v{v} {n}" for v, n in info["versiones_senales"].items())
              + "; version de la capa por fila "
              + ", ".join(f"v{v} {n}" for v, n in info["versiones"].items())
              + f"); posiciones (version >= {a.version_min}, tau 1) {M}; con tau "
              f"distinta de 1 {c.get('pos_tau_otra', 0)}; fragmentos salteados "
              f"{c.get('salteados', 0)} ({time.time() - t0:.0f} s)")
        if not M:
            raise SystemExit(2)
        e = enlazar(pos, T)
        del T
        ce = e["cuentas"]
        _fila(f"[{nombre}] enlace paso t -> t + 1 (mismo pedido, paso + 1): "
              f"posiciones {ce['posiciones']}, sin paso anterior "
              f"{ce['sin_paso_anterior']}, paso anterior sin fila de cola (ns + j >= "
              f"nb) {ce['anterior_sin_cola']}, fila de cola sin log p "
              f"{ce['cola_sin_lp']}, con fuente {ce['con_fuente']} (de esas con la "
              f"hoja aceptada en el paso anterior {ce['fuente_con_hoja_aceptada']}); "
              f"filas con el mismo paso repetido en un pedido "
              f"{ce['filas_paso_repetido']}; token anterior x: j = 0 sin ancla "
              f"(sin paso anterior) {ce['j0_sin_ancla']}, x sin dato (id reservado) "
              f"{ce['x_sin_dato']}; token real y sin dato {ce['y_sin_dato']}")
        pos["tok1"], pos["tok2"] = e["tok1"], e["tok2"]
        pos["xprev"], pos["y"] = e["x"], e["emit"]
        cob = cobertura(pos, e)
        _fila(_texto_cobertura(nombre, cob))
        del e
        # q del borrador sin capa (penalizaciones y filtros; 0 en lo filtrado): R4
        pos["qb"] = np.concatenate([
            np.exp(CV.log_q(b, _cero(b))).astype(np.float32)
            for b in (CV._tomar(pos, slice(i, i + PARTE)) for i in range(0, M, PARTE))])
        y_en = (pos["cand"].astype(np.int64) == pos["y"][:, None]).any(1)
        ped = pos["pedido"]
        ent, ap = CV._apartar_pedidos(pos, a.apartar)
        np_ap = int(len(np.unique(ped[ap])))
        r_part = {"posiciones": M, "pedidos": int(len(np.unique(ped))),
                  "pedidos_apartados": np_ap, "apartadas": int(ap.sum()),
                  "y_en_16_entrenar": int((y_en & ent).sum()),
                  "y_fuera_entrenar": int((~y_en & ent).sum()),
                  "y_en_16_apartadas": int((y_en & ap).sum()),
                  "y_fuera_apartadas": int((~y_en & ap).sum()),
                  "pasos": a.pasos, "lote": a.lote, "lr": a.lr,
                  "lr_tabla": a.lr_tabla, "oculta": a.oculta, "semilla": a.semilla,
                  "bits": BITS, "emb_d": EMB_D}
        _fila(f"[{nombre}] particion: {M} posiciones, {r_part['pedidos']} pedidos; "
              f"apartados los {np_ap} mas recientes enteros ({int(ap.sum())} "
              f"posiciones); token real entre los 16: entrenar "
              f"{r_part['y_en_16_entrenar']} (fuera {r_part['y_fuera_entrenar']}), "
              f"apartadas {r_part['y_en_16_apartadas']} (fuera "
              f"{r_part['y_fuera_apartadas']}); {a.pasos} pasos, lote {a.lote}, lr "
              f"{a.lr} (MLP), lr de las tablas {a.lr_tabla}, oculta {a.oculta}, "
              f"semilla {a.semilla}; tablas 2^bits: "
              + ", ".join(f"{k} {v}" for k, v in BITS.items())
              + f" (E x {EMB_D})")
        if np_ap < 5 or ent.sum() < 1000:
            _fila(f"[{nombre}] MAL pocos datos para comparar")
            raise SystemExit(2)
        Pe, Pa = CV._tomar(pos, ent), CV._tomar(pos, ap)
        del pos
        med = Medida(Pa)
        y_ap = Pa["y"]
        y_ap_en = (Pa["cand"].astype(np.int64) == y_ap[:, None]).any(1)

        def real(tok, r_):
            r_["real"] = float((tok == y_ap).mean())
            r_["real_si_en_16"] = (float((tok == y_ap)[y_ap_en].mean())
                                   if y_ap_en.any() else None)

        filas: dict = {}
        for clave, desc, spec in ESTUDIO:
            if clave != "seis" and a.variantes and clave not in a.variantes:
                continue
            t1 = time.time()
            W, hist, toc, uso = entrenar_estudio(spec, Pe, a.pasos, a.lote, a.lr,
                                                 a.lr_tabla, a.semilla, a.oculta)
            seg = round(time.time() - t1, 1)
            acc, k = medir(Pa, lambda b, W=W, spec=spec: g_estudio(W, spec, b))
            if clave == "seis":
                med.ref = acc
            tok = _token(Pa["cand"], k)
            x = med.fila(acc, tok)
            real(tok, x)
            x["parametros"] = int(sum(v.numel() for v in W.values()))
            x["tocadas"] = toc
            x["uso"] = uso
            x["perdida"] = spec["perdida"]
            x["segundos"] = seg
            x["perdida_cada_100"] = hist
            filas[clave] = x
            _fila(_texto_estudio(nombre, clave, desc, x))
        x = med.fila(med.acc_cero, med.tok_crudo)
        real(med.tok_crudo, x)
        filas["0"] = x
        _fila(_texto_estudio(nombre, "0", "cruda (g = 0)", x))
        todo[nombre] = {"carpeta": str(raiz), **info, "enlace": ce,
                        "particion": r_part,
                        "cobertura": cob, "variantes": filas,
                        "segundos": round(time.time() - t0, 1)}
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "estudio_tokens.json").write_text(json.dumps(todo, indent=1,
                                                           default=float))
    _fila(f"fin del estudio: {salida / 'estudio_tokens.json'}")
    return todo


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("carpeta", nargs="+",
                    help="carpeta de la captura de un arranque (con --estudio, "
                         "una o mas: filas por captura)")
    ap.add_argument("--estudio", choices=("tokens",), default=None,
                    help="tokens: capas por valor de token (R1-R6) contra la capa "
                         "de 6 de hoy")
    ap.add_argument("--variantes", type=lambda s: [x for x in s.split(",") if x],
                    default=[],
                    help="--estudio: solo estas (p. ej. R2; la de 6 y la cruda van "
                         "siempre); sin la opcion, todas")
    ap.add_argument("--lr-tabla", type=float, default=0.05,
                    help="lr de las tablas del estudio (Adam)")
    ap.add_argument("--version-min", type=int, default=9,
                    help="solo filas servidas con esta version de la capa o mayor")
    ap.add_argument("--apartar", type=float, default=0.2,
                    help="fraccion de pedidos apartados (los mas recientes, enteros)")
    ap.add_argument("--apartar-pedidos", type=int, default=0,
                    help="cuantos pedidos apartar (los mas recientes, enteros); "
                         "reemplaza a --apartar")
    ap.add_argument("--pasos", type=int, default=300)
    ap.add_argument("--lote", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--oculta", type=int, default=FMT.OCULTA)
    ap.add_argument("--G", type=float, default=CV.G_DEFECTO,
                    help="recorte de g si la fila no trae el suyo")
    ap.add_argument("--salida", default="")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--prioridad", type=int, default=10)
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    a = argumentos(argv)
    import torch

    torch.set_num_threads(a.hilos)
    if a.prioridad:
        os.nice(a.prioridad)
    import candado_gpu

    salida = pathlib.Path(a.salida) if a.salida else (
        candado_gpu.datos() / "t" / "borrador_vivo" / "corrector_ablacion"
        / time.strftime("%Y%m%d-%H%M%S"))
    salida.mkdir(parents=True, exist_ok=True)
    if a.estudio == "tokens":
        return estudio(a, salida)
    return ablacion(a, salida)


if __name__ == "__main__":
    main()
