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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("carpetas", nargs="*")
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
        donde, texto = huellas_q4.comparar(huellas_q4.leer(fa), huellas_q4.leer(fb))
        print(f"fila huellas r{r} {'iguales' if donde is None else 'distintas'}: "
              f"{texto}")
    if faltan:
        raise SystemExit(f"faltan rangos {faltan}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
