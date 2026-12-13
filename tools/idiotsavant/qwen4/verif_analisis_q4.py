"""Lectura de un resultado de ``verif_exacta_q4.py`` (CPU, sin placa): las filas de
``verif_exacta_q4.analizar`` sobre ``datos/t/verif/verif_CONFIG.npz`` (KL y top-1 por
fila dentro del paso, la fila 0 segun el avance del paso anterior y tras pasos sin
borradores, y por cuarto de cada ventana), y el resumen por ventana.

    lanzar_q4.py herramienta verif_analisis --fondo -- datos/t/verif/verif_CONFIG.npz
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import verif_exacta_q4 as V  # noqa: E402

COLUMNAS = ("kl", "top1", "aceptada", "fila", "paso", "avance", "sin_borrador",
            "ventana", "cobertura")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("uso: verif_analisis_q4.py datos/t/verif/verif_CONFIG.npz")
    z = np.load(argv[0])
    faltan = [c for c in COLUMNAS if c not in z.files]
    if faltan:
        print(f"fila verif lectura MAL faltan {faltan} (resultado de antes del 08-12)")
        return 1
    todo = {c: z[c] for c in z.files}
    print(f"fila verif lectura ok {argv[0]}: {len(todo['kl'])} filas, "
          f"{len(set(todo['ventana'].tolist()))} ventanas")
    vara = "kl_vara" in todo
    for w in sorted(set(todo["ventana"].tolist())):
        sel = todo["ventana"] == w
        print("fila " + V.fila_panel(f"verif ventana {w + 1}", todo, sel, vara)[1])
    for f in V.veredicto(todo)[1]:
        print(f"fila {f}")
    for f in V.analizar(todo):
        print(f"fila verif {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
