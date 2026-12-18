"""Herramientas del borrador vivo fuera del servidor (seccion 5 de BORRADOR_VIVO.md).

Todo en CPU. Los scripts se lanzan por el panel
(``lanzar_q4.py herramienta vivo_NOMBRE --fondo -- ARGS``, ver COMO_PROBAR.md).
El ``vllm`` que se importa (formato de la captura) es el de este mismo arbol: la
raiz del repo va primera en ``sys.path``.
"""

import pathlib
import sys

_RAIZ = str(pathlib.Path(__file__).resolve().parents[4])
if _RAIZ not in sys.path:
    sys.path.insert(0, _RAIZ)
