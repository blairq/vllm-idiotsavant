"""Diagnostico de la forma del arbol por version de la capa, sobre una captura del
engine con el arbol (DECISIONES 84; CPU, sin placa ni servidor).

Por version servida y tramo (el de la posicion 0 de la fila, como ``[Q4 VIVO
TRAMO]``), sobre todas las filas guardables de la carpeta:

* ``forma``: reparto de la forma elegida por SK-101 (los nodos con hoja: las
  posiciones j con ``hoja_tok`` >= 0; ``c`` = cadena) y cuantas filas tienen hoja en
  cada j.
* ``corte``: la posicion tau donde se corta la cadena (propuestas de la cadena
  aceptadas: ns - 1 - hoja aceptada; tau = nb: todo aceptado).
* ``rescate j``: para j = 0..3, filas con corte en j (tau = j < nb), de esas cuantas
  tenian hoja en j, cuantas la evaluaron (``hoja_eval``) y cuantas se aceptaron.
* ``aceptacion j``: para j = 0..3, de las filas que llegaron a j (tau >= j), la
  cadena aceptada en j (tau > j), la rescatada por la hoja (``origen`` BONO en j) y
  el total; ademas la p1 media del token de la cadena en j con los puntajes que lee
  SK-101 (s + tau * T * g, la g servida recortada al tope) y con los crudos (s), con
  softmax(puntaje / T) (T = 1 si la temperatura es 0), como ``sk101_arbol_forma.cu``
  con las tablas iniciales (f = centro del tramo de p1).
* ``tabla f jN`` / ``tabla g jN``: las tablas medidas, en tramos de 0,1: la cadena
  aceptada en j dado que llego, por tramo de esa p1; la hoja de j aceptada dada
  evaluada, por tramo de q = p(hoja) / (1 - p1) con los mismos puntajes (lo que
  SK-101 con las tablas iniciales toma como el centro del tramo).
* ``control``: la hoja aceptada (``hoja_origen`` BONO en j) esta en tau y
  ``origen`` la marca en tau + 1; y pasos, hojas evaluadas y aceptadas, que se
  comparan con ``[Q4 VIVO TRAMO]``.

Uso (por el panel): ``lanzar_q4.py herramienta vivo_arbol_diag --fondo -- DIR
[DIR ...]``.
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import corrector_vivo as CV  # noqa: E402

FMT = CV.FMT
P, K = FMT.P, FMT.K
TRAMOS = CV.TRAMOS
JMAX = 4


def _fila(texto: str) -> None:
    print(f"fila arbol_diag {texto}", flush=True)


def _pc(a: float, b: float) -> str:
    return f"{100.0 * a / b:.1f} % ({int(a)} de {int(b)})" if b else "- (0 de 0)"


def p1_cadena(fr: dict, corregido: bool) -> np.ndarray:
    """[n, P] p1 del token de la cadena en cada j con softmax(puntaje / T)."""
    m = fr["meta"]
    temp = m["temp"].astype(np.float64)
    T_ = np.where(temp != 0, temp, 1.0)
    s = fr["s"].astype(np.float64)
    if corregido:
        tope = m["tope"].astype(np.float64)
        G = np.where(np.isfinite(tope) & (tope > 0), tope, np.inf)[:, None, None]
        g = np.clip(fr["g"].astype(np.float64), -G, G)
        s = s + (m["tau"].astype(np.float64) * T_[:, None])[..., None] * g
    x = s / T_[:, None, None]
    x = np.where(np.isfinite(x), x, -np.inf)
    mx = x.max(-1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    e = np.exp(x - mx)
    q = e / np.maximum(e.sum(-1, keepdims=True), 1e-300)
    idx = fr["idx"].astype(np.int64)
    if FMT.CAMPO_IDX_CADENA in fr:
        # con la hoja de j aceptada, ``idx[j]`` es el de la hoja y el de la cadena
        # queda en ``idx_cadena[j]``
        bono = fr["hoja_origen"] == FMT.HOJA_BONO
        idx = np.where(bono, fr[FMT.CAMPO_IDX_CADENA].astype(np.int64), idx)
    idx = np.clip(idx, 0, K - 1)
    p1 = np.take_along_axis(q, idx[..., None], -1)[..., 0]
    if not corregido:
        return p1
    # la de la hoja colgada en j dado que la cadena fallo ahi: p(hoja) / (1 - p1)
    hidx = np.clip(fr["hoja_idx"].astype(np.int64), 0, K - 1)
    ph = np.take_along_axis(q, hidx[..., None], -1)[..., 0]
    return p1, np.clip(ph / np.maximum(1.0 - p1, 1e-12), 0.0, 1.0)


NBC = 10  # tramos de la tabla medida (0,1 cada uno; SK-101 usa 20)


def _tramo(x: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(x * NBC, nan=0.0).astype(np.int64), 0, NBC - 1)


def acumular(fr: dict, acc: dict) -> None:
    m = fr["meta"]
    n = len(m)
    if n == 0 or "hoja_tok" not in fr:
        return
    ns = m["ns"].astype(np.int64)
    nb = np.minimum(m["nb"].astype(np.int64), P)
    # la hoja aceptada: ``hoja_origen[j]`` BONO en su nodo j; ``origen`` marca BONO
    # en j + 1 (la fila siguiente pasa a ser la de la hoja; no existe si j = P - 1)
    horig = fr["hoja_origen"]
    bono = horig == FMT.HOJA_BONO
    hay_bono = bono.any(1)
    pos_o = np.where((fr["origen"] == FMT.ORIGEN_BONO).any(1),
                     (fr["origen"] == FMT.ORIGEN_BONO).argmax(1) - 1, -1)
    tau = np.clip(ns - 1 - hay_bono, 0, None)
    tau = np.minimum(tau, nb)
    htok = fr["hoja_tok"]
    heval = fr["hoja_eval"].astype(bool)
    tramo = np.minimum(m["tramo"][:, 0].astype(np.int64), len(TRAMOS) - 1)
    (p1s, qh), p1c = p1_cadena(fr, True), p1_cadena(fr, False)
    bs, bh = _tramo(p1s), _tramo(qh)
    for v in np.unique(m["version"]):
        for t in np.unique(tramo):
            sel = (m["version"] == v) & (tramo == t)
            if not sel.any():
                continue
            a = acc[(int(v), int(t))]
            a["filas"] += int(sel.sum())
            a["nb_corto"] += int((sel & (nb < P)).sum())
            for fila in np.nonzero(sel)[0]:
                forma = tuple(int(j) for j in np.nonzero(htok[fila] >= 0)[0])
                a["forma"][forma] += 1
            for j in range(P):
                a[f"hoja_en_{j}"] += int((sel & (htok[:, j] >= 0)).sum())
            for c in range(P + 1):
                a[f"tau_{c}"] += int((sel & (tau == c)).sum())
            for j in range(JMAX):
                corte = sel & (tau == j) & (j < nb)
                a[f"corte_{j}"] += int(corte.sum())
                a[f"corte_hoja_{j}"] += int((corte & (htok[:, j] >= 0)).sum())
                a[f"corte_eval_{j}"] += int((corte & heval[:, j]).sum())
                a[f"corte_acep_{j}"] += int((corte & (horig[:, j]
                                                      == FMT.HOJA_BONO)).sum())
                llega = sel & (tau >= j) & (j < nb)
                a[f"llega_{j}"] += int(llega.sum())
                a[f"cadena_{j}"] += int((llega & (tau > j)).sum())
                a[f"rescate_{j}"] += int((llega & bono[:, j]).sum())
                ok = llega & np.isfinite(p1s[:, j]) & np.isfinite(p1c[:, j])
                a[f"p1_n_{j}"] += int(ok.sum())
                a[f"p1s_{j}"] += float(p1s[ok, j].sum())
                a[f"p1c_{j}"] += float(p1c[ok, j].sum())
                # tablas medidas: f = cadena aceptada en j dado que llego, por tramo
                # de p1; g = hoja de j aceptada dada evaluada, por tramo de q
                ev = sel & heval[:, j] & (htok[:, j] >= 0)
                for b in range(NBC):
                    mb = ok & (bs[:, j] == b)
                    a[f"fn_{j}_{b}"] += int(mb.sum())
                    a[f"fa_{j}_{b}"] += int((mb & (tau > j)).sum())
                    eb = ev & (bh[:, j] == b)
                    a[f"gn_{j}_{b}"] += int(eb.sum())
                    a[f"ga_{j}_{b}"] += int((eb & bono[:, j]).sum())
            # control
            # la hoja aceptada esta en tau y ``origen`` la marca en tau + 1 (salvo
            # una hoja en P - 1, sin fila siguiente)
            pos_b = np.where(hay_bono, bono.argmax(1), -1)
            a["bono_filas"] += int((sel & hay_bono).sum())
            a["bono_en_tau"] += int((sel & hay_bono & (pos_b == tau)
                                     & ((pos_o == tau) | (tau == P - 1))).sum())
            a["eval"] += int((heval & sel[:, None]).sum())
            a["eval_acep"] += int((heval & sel[:, None]
                                   & (horig == FMT.HOJA_BONO)).sum())
            a["emitidos"] += int(ns[sel].sum())


def informe(acc: dict, nombre: str, resumen: bool = False) -> None:
    for (v, t) in sorted(acc):
        a = {k: (x if k == "forma" else int(x) if not k.startswith("p1")
                 else x) for k, x in acc[(v, t)].items()}
        a = collections.defaultdict(int, a)
        n = a["filas"]
        pre = f"{nombre} v{v} {TRAMOS[t]}"
        if resumen:
            ll = a["llega_0"]
            _fila(f"resumen {pre}: pasos {n}, tok/paso "
                  f"{a['emitidos'] / max(n, 1):.3f}; solo cadena "
                  f"{_pc(a['forma'].get((), 0), n)}; hoja en j0 "
                  f"{_pc(a['hoja_en_0'], n)}; j0 cadena {_pc(a['cadena_0'], ll)}, "
                  f"rescate {_pc(a['rescate_0'], ll)}; p1 j0 que lee SK-101 "
                  f"{a['p1s_0'] / max(a['p1_n_0'], 1):.4f} contra la cadena real "
                  f"{a['cadena_0'] / max(ll, 1):.4f}")
            continue
        formas = sorted(a["forma"].items(), key=lambda x: -x[1])
        _fila(f"{pre} forma: filas {n} (nb < P {a['nb_corto']}), tok/paso "
              f"{a['emitidos'] / max(n, 1):.3f}; "
              + ", ".join(f"{'+'.join(map(str, f)) or 'c'} {_pc(c, n)}"
                          for f, c in formas[:8])
              + "; hoja en j: " + " ".join(
                  f"{j}:{100.0 * a[f'hoja_en_{j}'] / max(n, 1):.1f}%"
                  for j in range(P)))
        _fila(f"{pre} corte tau: " + " ".join(
            f"{c}:{100.0 * a[f'tau_{c}'] / max(n, 1):.1f}%" for c in range(P + 1)))
        for j in range(JMAX):
            c = a[f"corte_{j}"]
            _fila(f"{pre} rescate j{j}: corte en j {_pc(c, n)}; con hoja en j "
                  f"{_pc(a[f'corte_hoja_{j}'], c)}; evaluada "
                  f"{_pc(a[f'corte_eval_{j}'], c)}; aceptada "
                  f"{_pc(a[f'corte_acep_{j}'], a[f'corte_eval_{j}'])} de las "
                  f"evaluadas ({_pc(a[f'corte_acep_{j}'], c)} de los cortes)")
        for j in range(JMAX):
            ll = a[f"llega_{j}"]
            pn = max(a[f"p1_n_{j}"], 1)
            _fila(f"{pre} aceptacion j{j}: llegan {ll}; cadena "
                  f"{_pc(a[f'cadena_{j}'], ll)}; rescate "
                  f"{_pc(a[f'rescate_{j}'], ll)}; total "
                  f"{_pc(a[f'cadena_{j}'] + a[f'rescate_{j}'], ll)}; p1 media que "
                  f"lee SK-101 {a[f'p1s_{j}'] / pn:.4f}, cruda "
                  f"{a[f'p1c_{j}'] / pn:.4f}")
        for tabla, nom, que in (("f", "p1", "cadena aceptada"),
                                ("g", "q de la hoja", "hoja aceptada")):
            for j in range(JMAX):
                partes = []
                for b in range(NBC):
                    nn, aa = a[f"{tabla}n_{j}_{b}"], a[f"{tabla}a_{j}_{b}"]
                    if nn:
                        partes.append(f"{b / NBC:.1f}-{(b + 1) / NBC:.1f} "
                                      f"{aa / nn:.3f} ({nn})")
                _fila(f"{pre} tabla {tabla} j{j}: {que} por tramo de {nom} (la "
                      f"identidad: el centro del tramo): " + (" | ".join(partes)
                                                              or "-"))
        ok = a["bono_en_tau"] == a["bono_filas"]
        _fila(f"{pre} control {'ok ' if ok else 'MAL'} hoja aceptada en tau "
              f"{a['bono_en_tau']} de {a['bono_filas']}; pasos {n}; hojas evaluadas "
              f"{a['eval']} aceptadas {a['eval_acep']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("carpetas", nargs="+")
    ap.add_argument("--resumen", action="store_true",
                    help="una fila por version y tramo (la del cierre de "
                         "vivo_engine carga)")
    a = ap.parse_args(argv)
    malos = 0
    for c in a.carpetas:
        raiz = pathlib.Path(c)
        frs = FMT.fragmentos(raiz)
        if not frs:
            _fila(f"{raiz.name} MAL sin fragmentos en {raiz}")
            malos += 1
            continue
        acc: dict = collections.defaultdict(
            lambda: collections.defaultdict(float, forma=collections.Counter()))
        sin_arbol = 0
        for d in frs:
            fr = FMT.leer_fragmento(d, x_otra_version=True)
            if "hoja_tok" not in fr:
                sin_arbol += 1
                continue
            acumular(fr, acc)
        _fila(f"{raiz.name} fragmentos {len(frs)} (sin campos del arbol "
              f"{sin_arbol})")
        informe(acc, raiz.name, a.resumen)
        malos += any(acc[k]["bono_en_tau"] != acc[k]["bono_filas"] for k in acc)
    return 1 if malos else 0


if __name__ == "__main__":
    sys.exit(main())
