"""Conteo de coincidencias por largo sobre las capturas (sin entrenamiento).

Generaliza el «sucesor» a contextos mas largos. Para cada posicion (pedido, paso,
j) con token real x* y cada uno de los 16 candidatos k, el largo L(k) es el mayor
n <= 8 tal que los n tokens anteriores del pedido, seguidos de k, ya aparecieron
antes como secuencia contigua en el mismo pedido (``corrector_datos.largos``,
exacto, sin hash). L = 0: k nunca vino despues del token anterior; L = 1 es el
par. El texto es lo emitido por el pedido (la lista del engine empieza vacia y no
mira el prompt); dos versiones: todo el pedido y una ventana de 1024 tokens.

Sin fuga: L(k) solo mira tokens anteriores a la posicion. En j >= 1 el contexto
incluye los tokens reales de 0..j-1 (como «sucesor»): en las posiciones
verificadas son los aceptados, lo mismo que el engine tiene al proponer j si
lleva el largo del camino que va eligiendo.

Filas (posiciones verificadas de pedidos exactos, por dominio Pagoda / noche, tramo
y grupo de j 0, 1, 2, 3-6; crudos «x % (a de b)»):

* ``COBERTURA``: el correcto con L >= 1, 2, 3, 4, 6, 8 (todo el pedido y ventana).
* ``PRECISION``: el candidato de mayor L (empate: el de mayor puntaje servido del
  borrador, s_sin + empujon servido; cuantos empates) por grupo de su L (0, 1, 2,
  3, 4-5, 6-7, 8+): posiciones, fraccion en que es el correcto y p media del
  Qwen4 sobre el (``obj_cand_lp``).
* ``CAMBIO``: en cada grupo, fraccion en que el de mayor L no es el primero del
  borrador y, ahi, cuantas tiene razon el de mayor L, cuantas el primero, ninguno.
* ``PROPUESTA``: la propuesta real por su L (0, 1, 2, 3, 4+): aceptacion real; y
  cuando el de mayor L no es la propuesta, quien tenia razon.
* ``RACHA``: j >= 1 con la posicion j - 1 del mismo paso: si el correcto de j - 1
  tenia L >= 1, cuantas veces el de j la continua (L_j = min(L_{j-1} + 1, 8)).
* ``CONTROL L1``: el correcto marcado como sucesor guardado (``suc``) contra
  L >= 1 (suc implica L >= 1; L >= 1 sin suc = el par aparecio pero no fue lo
  ultimo que siguio al token anterior, o salio de la lista).

Uso: ``corrector_largos.py --salida DIR [opciones de corrector_datos]`` (por el
panel: ``lanzar_q4.py herramienta vivo_corrector_largos --fondo -- ...``).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import corrector_datos as CD  # noqa: E402
from vivo.leer import TRAMOS  # noqa: E402

K = CD.K
GRUPOS_J = {"j0": (0, 0), "j1": (1, 1), "j2": (2, 2), "j3-6": (3, 6)}
GRUPOS_L = {"0": (0, 0), "1": (1, 1), "2": (2, 2), "3": (3, 3), "4-5": (4, 5),
            "6-7": (6, 7), "8+": (8, 99)}
GRUPOS_LP = {"0": (0, 0), "1": (1, 1), "2": (2, 2), "3": (3, 3), "4+": (4, 99)}
UMBRALES = (1, 2, 3, 4, 6, 8)


def _fila(texto: str) -> None:
    print(f"fila corrector {texto}", flush=True)


def _c(a, b) -> str:
    a, b = int(a), int(b)
    return f"{100.0 * a / b:.1f} % ({a} de {b})" if b else "- (0 de 0)"


def p_registrada(clp: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """p del Qwen4 por candidato (primera aparicion de cada id; -inf = 0; NaN si
    no esta registrada)."""
    p = np.exp(clp.astype(np.float64))  # -inf -> 0, NaN sigue NaN
    pr = np.zeros(cand.shape, bool)
    pr[:, 0] = True
    for i in range(1, cand.shape[1]):
        pr[:, i] = (cand[:, i:i + 1] != cand[:, :i]).all(-1)
    return np.where(pr, p, 0.0)


def mayor_largo(L: np.ndarray, serv: np.ndarray):
    """(indice del candidato de mayor L, desempatando por puntaje servido; L
    maximo; empates: cuantos candidatos comparten el maximo)."""
    lm = L.max(-1)
    tope = lm[:, None] == L
    s = np.where(tope, serv, -np.inf)
    return s.argmax(-1), lm, tope.sum(-1)


def anterior(d: dict) -> np.ndarray:
    """Indice de la fila (mismo paso, j - 1), o -1."""
    j = d["j"].astype(np.int64)
    clave = d["fila"].astype(np.int64) * 8 + j
    orden = np.argsort(clave, kind="stable")
    pos = np.minimum(np.searchsorted(clave[orden], clave - 1), len(j) - 1)
    return np.where((j > 0) & (clave[orden][pos] == clave - 1), orden[pos], -1)


def contar(d: dict, caps: list[str]) -> dict:
    y = d["y"].astype(np.int64)
    j = d["j"].astype(np.int64)
    L = d["largo"].astype(np.int64)
    Lx, Lxv = d["largo_x"].astype(np.int64), d["largo_xv"].astype(np.int64)
    serv = d["s_sin"].astype(np.float64) + d["emp_serv"].astype(np.float64)
    ii = np.arange(len(y))
    primero = serv.argmax(-1)
    top, lm, emp = mayor_largo(L, serv)
    p = p_registrada(d["cand_lp"], d["cand"].astype(np.int64))
    p_top = p[ii, top]
    ok_top, ok_pri = top == y, primero == y
    prop = d["prop"].astype(np.int64)
    hay_prop = (prop >= 0) & (j < d["n_prop"])
    acept = j < d["n_acept"]
    Lprop = np.where(hay_prop, L[ii, np.maximum(prop, 0)], -1)
    ant = anterior(d)
    suc_y = np.zeros(len(y), bool)
    dentro = y < K
    suc_y[dentro] = d["suc"][dentro.nonzero()[0], y[dentro]]
    base = d["verificada"] & d["exacto"]
    out: dict = {"empates": {}}
    for dom, m in ((caps[0], d["captura"] == 0), ("noche", d["captura"] != 0)):
        for t, tn in enumerate([*TRAMOS, "todos"]):
            mt = base & m & ((d["tramo"] == t) if tn != "todos" else True)
            for gj, (lo, hi) in GRUPOS_J.items():
                s = mt & (j >= lo) & (j <= hi)
                n = int(s.sum())
                if not n:
                    continue
                pre = f"{dom} {tn} {gj}"
                x: dict = {"posiciones": n}
                for nom, LL in (("todo el pedido", Lx), ("ventana 1024", Lxv)):
                    x[nom] = {u: int((s & (u <= LL)).sum()) for u in UMBRALES}
                    _fila(f"COBERTURA {pre} ({nom}): " + "; ".join(
                        f"L>={u} {_c(x[nom][u], n)}" for u in UMBRALES))
                e = s & (lm >= 1) & (emp > 1)
                x["empates"] = int(e.sum())
                partes, cambios = [], []
                x["precision"] = {}
                for gl, (a_, b_) in GRUPOS_L.items():
                    g = s & (lm >= a_) & (lm <= b_)
                    ng = int(g.sum())
                    if not ng:
                        continue
                    pm = p_top[g]
                    pm = float(np.nanmean(pm)) if np.isfinite(pm).any() else None
                    dist = g & (top != primero)
                    r = {"n": ng, "correcto": int((g & ok_top).sum()), "p_media": pm,
                         "distinto": int(dist.sum()),
                         "razon_largo": int((dist & ok_top).sum()),
                         "razon_primero": int((dist & ok_pri).sum())}
                    r["ninguno"] = r["distinto"] - r["razon_largo"] - r["razon_primero"]
                    x["precision"][gl] = r
                    partes.append(f"L {gl}: {ng} pos, correcto {_c(r['correcto'], ng)}"
                                  f", p media {pm if pm is None else round(pm, 4)}")
                    cambios.append(f"L {gl}: distinto del primero "
                                   f"{_c(r['distinto'], ng)} (el de L "
                                   f"{r['razon_largo']}, el primero "
                                   f"{r['razon_primero']}, ninguno {r['ninguno']})")
                _fila(f"PRECISION {pre} (mayor L; empates {x['empates']}): "
                      + "; ".join(partes))
                _fila(f"CAMBIO {pre}: " + "; ".join(cambios))
                sp = s & hay_prop
                partes = []
                x["propuesta"] = {}
                for gl, (a_, b_) in GRUPOS_LP.items():
                    g = sp & (Lprop >= a_) & (Lprop <= b_)
                    ng = int(g.sum())
                    if not ng:
                        continue
                    dist = g & (top != prop)
                    r = {"n": ng, "aceptada": int((g & acept).sum()),
                         "distinto": int(dist.sum()),
                         "razon_largo": int((dist & ok_top).sum()),
                         "razon_propuesta": int((dist & acept).sum())}
                    x["propuesta"][gl] = r
                    partes.append(f"L {gl}: aceptada {_c(r['aceptada'], ng)}; mayor L "
                                  f"distinto {r['distinto']} (el de L "
                                  f"{r['razon_largo']}, la propuesta "
                                  f"{r['razon_propuesta']})")
                _fila(f"PROPUESTA {pre}: " + "; ".join(partes))
                if lo >= 1:
                    sa = s & (ant >= 0)
                    la = np.where(ant >= 0, Lx[np.maximum(ant, 0)], -1)
                    con = sa & (la >= 1)
                    sigue = con & (Lx == np.minimum(la + 1, CD.LARGO_MAX))
                    nueva = sa & (la == 0) & (Lx >= 1)
                    x["racha"] = {"con_anterior": int(sa.sum()),
                                  "anterior_L1": int(con.sum()),
                                  "continua": int(sigue.sum()),
                                  "nueva": int(nueva.sum())}
                    _fila(f"RACHA {pre}: con L_(j-1) >= 1 {_c(con.sum(), sa.sum())}; "
                          "ahi continua (L_j = L_(j-1) + 1) "
                          f"{_c(sigue.sum(), con.sum())}"
                          f"; con L_(j-1) = 0 empieza una (L_j >= 1) "
                          f"{_c(nueva.sum(), (sa & (la == 0)).sum())}")
                if tn == "todos":
                    x["control_l1"] = {"suc": int((s & suc_y).sum()),
                                       "L1": int((s & (Lx >= 1)).sum()),
                                       "suc_sin_L1": int((s & suc_y & (Lx < 1)).sum())}
                    _fila(f"CONTROL L1 {pre}: correcto sucesor guardado "
                          f"{_c((s & suc_y).sum(), n)}; correcto con L >= 1 "
                          f"{_c((s & (Lx >= 1)).sum(), n)}; sucesor con L = 0 "
                          f"{int((s & suc_y & (Lx < 1)).sum())}")
                out[pre] = x
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--salida", required=True, help="carpeta del informe")
    CD.opciones(ap)
    a = ap.parse_args(argv)
    from vivo.informe import base_corridas

    base = pathlib.Path(a.base) if a.base else base_corridas()
    capturas = [x for x in a.capturas.split(",") if x]
    sal = pathlib.Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dat, _, _ = CD.armar(base, capturas, a)
    _fila(f"conjunto armado en {time.time() - t0:.0f} s: {len(dat['y'])} posiciones")
    res = {"capturas": capturas, "conteo": contar(dat, capturas),
           "segundos": time.time() - t0}
    (sal / "largos.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    _fila(f"salida {sal / 'largos.json'} ({res['segundos']:.0f} s)")


if __name__ == "__main__":
    main()
