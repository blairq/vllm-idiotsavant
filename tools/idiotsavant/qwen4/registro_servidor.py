"""Lectura del registro del servidor vLLM para las filas por rango de TP.

vLLM escribe el prefijo ``(Worker_TPn pid=…) `` aparte del texto de cada renglon. Con
los dos rangos escribiendo a la vez sale ``(Worker_TP0 …) (Worker_TP1 …) INFO <de TP0>``
y, en el renglon siguiente, ``INFO <de TP1>`` sin prefijo (visto el 07-12 en la carga
de SK-71: la fila ``llave GDN`` dio MAL con el rango 1 ausente). ``leer`` devuelve el
texto con cada renglon de log atribuido: el texto de un renglon con varios prefijos va
con el primero, y cada renglon de log sin prefijo que sigue toma, en orden, los que
sobraron. Todos los lectores de filas por rango leen el registro con ``leer``.
"""

from __future__ import annotations

import pathlib
import re

_PREFIJOS = re.compile(r"^((?:\(Worker_TP\d+ pid=\d+\) )+)")
_UNO = re.compile(r"\(Worker_TP\d+ pid=\d+\) ")
_NIVEL = re.compile(r"^(INFO|WARNING|ERROR|DEBUG) \d\d-\d\d ")


def con_rangos(texto: str) -> str:
    out: list[str] = []
    sobran: list[str] = []
    for linea in texto.splitlines():
        m = _PREFIJOS.match(linea)
        if m:
            prefijos = _UNO.findall(m.group(1))
            sobran = prefijos[1:]
            linea = prefijos[0] + linea[m.end():]
        elif sobran and _NIVEL.match(linea):
            linea = sobran.pop(0) + linea
        out.append(linea)
    return "\n".join(out) + ("\n" if texto.endswith("\n") else "")


def leer(log: pathlib.Path) -> str:
    return con_rangos(log.read_text(errors="replace"))
