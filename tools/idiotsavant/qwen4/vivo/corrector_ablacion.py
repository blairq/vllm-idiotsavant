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
    raiz = pathlib.Path(a.carpeta)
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


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("carpeta", help="carpeta de la captura de un arranque")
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
    return ablacion(a, salida)


if __name__ == "__main__":
    main()
