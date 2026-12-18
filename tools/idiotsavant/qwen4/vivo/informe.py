"""Informe posterior de una corrida o de una reproduccion del borrador vivo, y
limpieza de corridas viejas (secciones 5 y 9 de BORRADOR_VIVO.md).

    informe.py tabla RUTA [--ventana 600] [--json SALIDA]
    informe.py eventos RUTA
    informe.py comparar RUTA_A RUTA_B [--ventana 600]
    informe.py limpiar [BASE] [--conservar 5] [--activa-min 30] [--seco]

``RUTA`` es una corrida o una carpeta ``reproducciones/NOMBRE`` (mismo formato de
``serie/`` y ``eventos.jsonl``). La tabla va por ventana y tramo: aceptados por paso
del grupo vivo y del de control, tau media por posicion, alfa, ranura y su version.
Sale de la serie (contadores acumulados: se restan los bordes de la ventana); si una
corrida no tiene serie, de ``meta.npy``.

``limpiar`` borra las corridas mas viejas de ``BASE`` (por defecto
``<datos>/t/borrador_vivo/corridas``) y deja las ``--conservar`` mas nuevas; nunca
borra la mas nueva, ni una con algun archivo tocado en los ultimos ``--activa-min``
minutos (la que esta en curso), ni nada que no se llame ``AAAAMMDD-HHMMSS``: la
carpeta estable ``capas/`` queda fuera (esta al lado de ``corridas``).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import leer  # noqa: E402

TRAMOS, GRUPOS = leer.TRAMOS, leer.GRUPOS
NOMBRE_CORRIDA = re.compile(r"^\d{8}-\d{6}$")


def _clave(nombre, **et) -> str:
    return nombre + "{" + ",".join(f"{k}={v}" for k, v in et.items()) + "}"


def tabla_serie(serie: list[dict], ventana: float) -> list[dict]:
    """Filas por ventana y tramo desde la serie acumulada."""
    if not serie:
        return []
    out = []
    t_ini = serie[0]["t"]
    previo = {}
    grupos: dict[int, dict] = {}
    for fila in serie:
        k = int((fila["t"] - t_ini) // ventana)
        grupos[k] = fila
    for k in sorted(grupos):
        v = grupos[k]["valores"]
        for tn in TRAMOS:
            f = {"t0": t_ini + k * ventana, "t1": t_ini + (k + 1) * ventana,
                 "tramo": tn}
            hay = False
            for gn in GRUPOS:
                p = v.get(_clave("pasos", tramo=tn, grupo=gn), 0) or 0
                a = v.get(_clave("aceptados", tramo=tn, grupo=gn), 0) or 0
                dp = p - previo.get(("p", tn, gn), 0)
                da = a - previo.get(("a", tn, gn), 0)
                previo[("p", tn, gn)], previo[("a", tn, gn)] = p, a
                f[f"pasos_{gn}"] = dp
                f[f"acept_{gn}"] = (da / dp) if dp else None
                hay |= dp > 0
            taus = []
            while (x := v.get(_clave("temperatura", tramo=tn,
                                     posicion=len(taus)))) is not None:
                taus.append(round(x, 3))
            f["tau"] = taus or None
            f["alfa"] = v.get(_clave("alfa", tramo=tn))
            r = v.get(_clave("ranura_activa", tramo=tn))
            f["ranura"] = r
            f["version"] = None if r is None else v.get(_clave("ranura_version",
                                                                ranura=int(r)))
            if hay:
                out.append(f)
    return out


def tabla_meta(c: leer.Corrida, ventana: float) -> list[dict]:
    m = c.meta().meta
    out = []
    for t0, t1, idx in leer.ventanas(m, ventana):
        for t, tn in enumerate(TRAMOS):
            f = {"t0": t0, "t1": t1, "tramo": tn}
            hay = False
            for g, gn in enumerate(GRUPOS):
                s = idx[(m["tramo"][idx] == t) & (m["grupo"][idx] == g)
                        & (m["n_prop"][idx] > 0)]
                f[f"pasos_{gn}"] = len(s)
                f[f"acept_{gn}"] = float(m["n_acept"][s].mean()) if len(s) else None
                hay |= len(s) > 0
            s = idx[(m["tramo"][idx] == t) & (m["grupo"][idx] == 0)]
            f["tau"] = m["tau"][s].mean(0).round(3).tolist() if len(s) else None
            f["alfa"] = float(m["alfa"][s].mean()) if len(s) else None
            f["ranura"] = int(np.bincount(m["ranura"][s]).argmax()) if len(s) else None
            f["version"] = None
            if hay:
                out.append(f)
    return out


def tabla(ruta, ventana: float) -> tuple[list[dict], str]:
    c = leer.Corrida(ruta)
    serie = c.serie()
    if serie:
        return tabla_serie(serie, ventana), "serie"
    return tabla_meta(c, ventana), "meta"


def _hora(t: float) -> str:
    return time.strftime("%H:%M:%S", time.gmtime(t))


def _n(x, d=3) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def imprimir_tabla(filas: list[dict], origen: str) -> None:
    print(f"fila informe tabla desde {origen}: {len(filas)} filas (hora UTC)",
          flush=True)
    for f in filas:
        print(f"fila informe {_hora(f['t0'])} {f['tramo']:12s} vivo "
              f"{_n(f['acept_vivo'])} ({f['pasos_vivo']:.0f}) control "
              f"{_n(f['acept_control'])} ({f['pasos_control']:.0f}) tau {f['tau']} "
              f"alfa {_n(f['alfa'], 2)} ranura {f['ranura']} version {f['version']}",
              flush=True)


def eventos(ruta) -> list[dict]:
    c = leer.Corrida(ruta)
    ev = sorted(c.eventos(), key=lambda e: e.get("t", 0))
    for e in ev:
        print(f"fila informe evento {_hora(e.get('t', 0))} {e.get('origen')} "
              f"{e.get('tipo')}: {e.get('motivo', '')} | antes {e.get('antes')} "
              f"despues {e.get('despues')}", flush=True)
    return ev


def comparar(ra, rb, ventana: float) -> list[dict]:
    fa, _ = tabla(ra, ventana)
    fb, _ = tabla(rb, ventana)
    idx = {(round(f["t0"]), f["tramo"]): f for f in fb}
    out = []
    print(f"fila informe comparar A={ra} B={rb}", flush=True)
    for f in fa:
        g = idx.get((round(f["t0"]), f["tramo"]))
        if g is None:
            continue
        a, b = f["acept_vivo"], g["acept_vivo"]
        d = None if a is None or b is None else b - a
        out.append({"t0": f["t0"], "tramo": f["tramo"], "a": a, "b": b, "dif": d,
                    "pasos": f["pasos_vivo"], "tau_a": f["tau"], "tau_b": g["tau"],
                    "alfa_a": f["alfa"], "alfa_b": g["alfa"]})
        print(f"fila informe {_hora(f['t0'])} {f['tramo']:12s} vivo A {_n(a)} B "
              f"{_n(b)} dif {'-' if d is None else f'{d:+.3f}'} ({f['pasos_vivo']:.0f}"
              f" pasos) tau A {f['tau']} B {g['tau']} alfa A {_n(f['alfa'], 2)} B "
              f"{_n(g['alfa'], 2)}", flush=True)
    tot = [(x["a"], x["b"], x["pasos"]) for x in out
           if x["a"] is not None and x["b"] is not None and x["pasos"]]
    if tot:
        w = np.array([x[2] for x in tot], float)
        a = float(np.average([x[0] for x in tot], weights=w))
        b = float(np.average([x[1] for x in tot], weights=w))
        print(f"fila informe total vivo A {a:.4f} B {b:.4f} dif {b - a:+.4f} "
              f"(promedio pesado por pasos)", flush=True)
    return out


def _tocada(p: pathlib.Path) -> float:
    ult = p.stat().st_mtime
    for raiz, _, archivos in os.walk(p):
        for n in archivos:
            try:
                ult = max(ult, (pathlib.Path(raiz) / n).stat().st_mtime)
            except OSError:
                pass
    return ult


def limpiar(base, conservar: int = 5, activa_min: float = 30.0,
            seco: bool = False) -> list[pathlib.Path]:
    base = pathlib.Path(base)
    if not base.is_dir():
        raise SystemExit(f"no existe {base}")
    corridas = sorted(p for p in base.iterdir() if p.is_dir()
                      and NOMBRE_CORRIDA.match(p.name))
    if not corridas:
        print("fila informe limpiar: no hay corridas", flush=True)
        return []
    conservar = max(int(conservar), 1)
    ahora = time.time()
    viejas = corridas[:-conservar]
    borradas = []
    for p in viejas:
        if ahora - _tocada(p) < activa_min * 60:
            print(f"fila informe limpiar {p.name}: tocada hace menos de "
                  f"{activa_min:.0f} min, se deja (puede estar en curso)", flush=True)
            continue
        if seco:
            print(f"fila informe limpiar {p.name}: se borraria (--seco)", flush=True)
        else:
            shutil.rmtree(p)
            print(f"fila informe limpiar {p.name}: borrada", flush=True)
        borradas.append(p)
    print(f"fila informe limpiar: {len(corridas)} corridas, se conservan las "
          f"{min(conservar, len(corridas))} mas nuevas; "
          f"{'se borrarian' if seco else 'borradas'} {len(borradas)}", flush=True)
    return borradas


def base_corridas() -> pathlib.Path:
    if os.environ.get("VLLM_Q4_VIVO_DIR"):
        return pathlib.Path(os.environ["VLLM_Q4_VIVO_DIR"])
    datos = os.environ.get("DATOS") or str(
        pathlib.Path(__file__).resolve().parents[4].parent / "datos")
    return pathlib.Path(datos) / "t" / "borrador_vivo" / "corridas"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    t = sub.add_parser("tabla")
    t.add_argument("ruta")
    t.add_argument("--ventana", type=float, default=600.0)
    t.add_argument("--json", default=None)
    e = sub.add_parser("eventos")
    e.add_argument("ruta")
    c = sub.add_parser("comparar")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--ventana", type=float, default=600.0)
    lp = sub.add_parser("limpiar")
    lp.add_argument("base", nargs="?", default=None)
    lp.add_argument("--conservar", type=int, default=5)
    lp.add_argument("--activa-min", type=float, default=30.0)
    lp.add_argument("--seco", action="store_true")
    a = ap.parse_args(argv)
    if a.que == "tabla":
        filas, origen = tabla(a.ruta, a.ventana)
        imprimir_tabla(filas, origen)
        if a.json:
            pathlib.Path(a.json).write_text(json.dumps(filas, indent=1))
    elif a.que == "eventos":
        eventos(a.ruta)
    elif a.que == "comparar":
        comparar(a.a, a.b, a.ventana)
    else:
        limpiar(a.base or base_corridas(), a.conservar, a.activa_min, a.seco)


if __name__ == "__main__":
    main()
