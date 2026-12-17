"""Fila ``llave arbol`` (``--arbol``, VLLM_Q4_ARBOL; DECISIONES fila 81), con el
servidor arriba, leyendo su registro EN LOS DOS RANGOS de TP: el runner del arbol del
Qwen4 quedo instalado (``[Q4 ARBOL] instalado en el runner v2: forma con hojas de
...``), con la forma que se sirve.
"""

import pathlib
import re

import registro_servidor

TP = 2
_INSTALADO = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL\] instalado en el runner v2: "
                        r"forma con hojas de (.+)$", re.M)


def revisar_texto(texto: str) -> tuple[bool, str]:
    vistos = {int(r): forma.strip() for r, forma in _INSTALADO.findall(texto)}
    ok = sorted(vistos) == list(range(TP)) and len(set(vistos.values())) == 1
    partes = "; ".join(f"r{r}: {f}" for r, f in sorted(vistos.items()))
    return ok, (f"llave arbol {'ok ' if ok else 'MAL'} VLLM_Q4_ARBOL=1: "
                + (partes or "sin la linea [Q4 ARBOL] instalado"))


def revisar_arbol(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_ARBOL=1 no llego a los dos rangos: ver {log}")
