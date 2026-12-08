"""Compara las huellas por paso de dos arranques (``--diag-huellas``,
vllm/idiotsavant/huellas_q4.py) y dice, por rango, el primer paso del motor y el
primer punto donde se separan.

    lanzar_q4.py herramienta comparar_huellas --fondo -- A B

A y B: carpetas ``datos/t/adj/SELLO_huellas`` (o sus sellos). Sin argumentos, las dos
ultimas por nombre. Una fila ``fila huellas`` por rango; sale con error si falta un
archivo o un rango (no si las huellas difieren: eso es el resultado).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402

TP = 2


def carpetas(args: list[str], adj: pathlib.Path) -> list[pathlib.Path]:
    if not args:
        todas = sorted(adj.glob("*_huellas"))
        if len(todas) < 2:
            raise SystemExit(f"hacen falta dos carpetas *_huellas en {adj}")
        return todas[-2:]
    salida = []
    for x in args:
        p = pathlib.Path(x)
        if not p.is_dir():
            p = adj / (x if x.endswith("_huellas") else f"{x}_huellas")
        if not p.is_dir():
            raise SystemExit(f"no existe {p}")
        salida.append(p)
    return salida


def _por_paso(d: dict, punto: str, reloj: int) -> list[list[int]]:
    """Las anotaciones de ``punto`` con ese reloj (puede haber varias en un paso)."""
    if punto not in d:
        return []
    filas = d[punto]["filas"]
    return filas[filas[:, 3] == reloj].tolist()


def todo_el_paso(a: dict, b: dict, desde: int, hasta: int, puntos) -> list[str]:
    """Una linea por paso del motor en [desde, hasta]: cada punto con anotaciones en
    ese paso, sus palabras y si las huellas (s1, s2, palabras) coinciden entre los
    dos arranques (``=``) o no (``DISTINTO``). De un tensor de una sola palabra s1 es
    su valor: va como ``v=`` (p. ej. filas muestreadas y rechazadas, longitud).
    ``puntos`` None: los de los dos volcados, en el orden de ``huellas_q4.orden``."""
    if puntos is None:
        from vllm.idiotsavant import huellas_q4

        puntos = huellas_q4.ordenados(a, b)
    salida = []
    for r in range(desde, hasta + 1):
        partes = []
        for p in puntos:
            fa, fb = _por_paso(a, p, r), _por_paso(b, p, r)
            if not fa and not fb:
                continue
            igual = [x[:3] for x in fa] == [x[:3] for x in fb]
            pal = "/".join(str(x[2]) for x in fa) or "-"
            if [x[2] for x in fa] != [x[2] for x in fb]:
                pal += " vs " + ("/".join(str(x[2]) for x in fb) or "-")
            if all(x[2] == 1 for x in fa + fb):
                va = "/".join(str(x[0]) for x in fa)
                vb = "/".join(str(x[0]) for x in fb)
                pal += f" v={va}" + ("" if va == vb else f" vs {vb}")
            partes.append(f"{p} {pal} {'=' if igual else 'DISTINTO'}")
        salida.append(f"paso {r}: " + ("; ".join(partes) or "sin anotaciones"))
    return salida


def prefills(a: dict, b: dict, ancho: int, punto: str = "tronco.hidden") -> list[str]:
    """Los pasos con mas de 8 filas en ``punto`` (lecturas de prompt): paso, filas,
    y si sus huellas coinciden entre los dos arranques."""
    salida = []
    for x in (a.get(punto, {}).get("filas", []) if punto in a else []):
        r, pal = int(x[3]), int(x[2])
        if pal > 8 * ancho:
            fb = _por_paso(b, punto, r)
            igual = [y[:3] for y in fb] == [x[:3].tolist()]
            salida.append(f"prefill paso {r}: {pal // ancho} filas "
                          f"{'=' if igual else 'DISTINTO'}")
    return salida


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("carpetas", nargs="*")
    ap.add_argument("--todo-el-paso", metavar="N[-M]",
                    help="lista todos los puntos de esos pasos en los dos arranques")
    ap.add_argument("--prefills", type=int, metavar="ANCHO", default=0,
                    help="lista los pasos de lectura de prompt (hidden con mas de 8 "
                         "filas de ANCHO palabras)")
    a = ap.parse_args(argv)
    from vllm.idiotsavant import huellas_q4

    ca, cb = carpetas(a.carpetas, candado_gpu.datos() / "t" / "adj")
    print(f"fila huellas comparadas {ca.name} contra {cb.name}")
    faltan = []
    for r in range(TP):
        fa, fb = ca / f"rango{r}.pt", cb / f"rango{r}.pt"
        if not (fa.is_file() and fb.is_file()):
            faltan.append(r)
            print(f"fila huellas r{r} MAL falta {fa if not fa.is_file() else fb}")
            continue
        da, db = huellas_q4.leer(fa), huellas_q4.leer(fb)
        donde, texto = huellas_q4.comparar(da, db)
        print(f"fila huellas r{r} {'iguales' if donde is None else 'distintas'}: "
              f"{texto}")
        if a.prefills:
            for ln in prefills(da, db, a.prefills):
                print(f"fila huellas r{r} {ln}")
        if a.todo_el_paso:
            desde, _, hasta = a.todo_el_paso.partition("-")
            for ln in todo_el_paso(da, db, int(desde), int(hasta or desde),
                                   None):
                print(f"fila huellas r{r} {ln}")
    if faltan:
        raise SystemExit(f"faltan rangos {faltan}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
