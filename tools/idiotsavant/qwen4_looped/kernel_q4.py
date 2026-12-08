"""Alias de ``lanzar_q4.py pruebas`` (prueba de kernel en la placa, con el candado):

    .venv/bin/python tools/idiotsavant/qwen4_looped/kernel_q4.py test_sk91.py --fondo

es lo mismo que ``lanzar_q4.py pruebas test_sk91.py --fondo``. Ver lanzar_q4.py.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import lanzar_q4  # noqa: E402
from lanzar_q4 import resumen, veredicto  # noqa: E402,F401
from panel_q4 import principal  # noqa: E402


def main() -> None:
    lanzar_q4.main(["pruebas", *sys.argv[1:]])


if __name__ == "__main__":
    principal(main)
