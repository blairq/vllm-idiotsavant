"""Primer token generado distinto, por caso, entre dos corridas de ``pruebas_q4.py``.

Lee los adjuntos ``datos/t/adj/<sello>_ids_<caso>.txt`` (los escribe
``pruebas_q4.guardar_ids``). Cada corrida se nombra por su ``fecha`` de
``datos/t/pruebas.tsv`` (columna ``sello``) o directamente por el sello.

Como correr (por el panel):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py herramienta comparar_ids \
        --fondo -- "2026-12-17 01:36:48" "2026-12-17 02:10:00"
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import candado_gpu  # noqa: E402
import llaves_q4  # noqa: E402

CASOS = ("prosa", "codigo", "funcion", "10k", "opencode", "opencode_otra")


def sello_de(clave: str, registro: pathlib.Path) -> str:
    """El sello de la fila con esa ``fecha``, o la clave misma si ya es un sello."""
    if registro.exists():
        for f in llaves_q4.leer_filas(registro):
            if f.get("fecha") == clave:
                if not f.get("sello"):
                    raise SystemExit(f"{clave}: la fila no tiene sello (es de antes "
                                     "de los adjuntos de ids)")
                return f["sello"]
    return clave


def leer(adj: pathlib.Path, sello: str, caso: str) -> list[int] | None:
    ruta = adj / f"{sello}_ids_{caso}.txt"
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text())["ids"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", help="fecha de pruebas.tsv o sello")
    ap.add_argument("b", help="fecha de pruebas.tsv o sello")
    a = ap.parse_args()
    t = candado_gpu.datos() / "t"
    sa, sb = (sello_de(x, t / "pruebas.tsv") for x in (a.a, a.b))
    print(f"comparar ids: {a.a} (sello {sa}) contra {a.b} (sello {sb})")
    todos_ok = True
    vistos = 0
    for caso in CASOS:
        x, y = leer(t / "adj", sa, caso), leer(t / "adj", sb, caso)
        if x is None and y is None:
            continue
        vistos += 1
        if x is None or y is None:
            falta = "la primera" if x is None else "la segunda"
            print(f"{caso:14s} MAL falta en {falta}")
            todos_ok = False
            continue
        dif = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
        if dif is None and len(x) == len(y):
            print(f"{caso:14s} ok  iguales {len(x)}/{len(y)} tokens")
            continue
        todos_ok = False
        if dif is None:
            print(f"{caso:14s} MAL mismo prefijo, largo {len(x)} contra {len(y)}")
        else:
            print(f"{caso:14s} MAL primer distinto en el token {dif} de {len(x)}/"
                  f"{len(y)}: {x[dif]} contra {y[dif]}; antes "
                  f"{x[max(0, dif - 5):dif]}")
    if not vistos:
        print("MAL ningun adjunto de ids en las dos corridas")
        sys.exit(1)
    print(f"comparar ids {'ok' if todos_ok else 'MAL'}: {vistos} casos")
    sys.exit(0 if todos_ok else 1)


if __name__ == "__main__":
    main()
