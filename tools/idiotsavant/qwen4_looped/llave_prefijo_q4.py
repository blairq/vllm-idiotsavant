"""Fila ``llave prefijo``: VLLM_Q4_PREFIJO llego al servidor (DECISIONES 58).

Con el servidor arriba, lee su registro y comprueba que el planificador valido la
rejilla (``vllm/idiotsavant/prefijo_q4.py``: ``[Q4 prefijo] cache de prefijos por la
rejilla de N: bloque B, ...``, una vez, en el EngineCore) con B multiplo de N. Si la
configuracion no da la rejilla, el servidor no arranca (el error lo dice).
"""

import pathlib
import re

import registro_servidor

_LINEA = re.compile(r"\[Q4 prefijo\] cache de prefijos por la rejilla de (\d+): "
                    r"bloque (\d+),")


def rejilla(texto: str) -> tuple[int, int] | None:
    """(tokens por paso, bloque) de la ultima linea de la validacion, o None."""
    vistos = _LINEA.findall(texto)
    return (int(vistos[-1][0]), int(vistos[-1][1])) if vistos else None


def revisar_texto(texto: str) -> tuple[bool, str]:
    r = rejilla(texto)
    ok = r is not None and r[1] % r[0] == 0
    detalle = f"rejilla {r[0]}, bloque {r[1]}" if r else "sin la linea [Q4 prefijo]"
    return ok, f"llave prefijo {'ok ' if ok else 'MAL'} VLLM_Q4_PREFIJO=1: {detalle}"


def revisar_prefijo(log: pathlib.Path, panel) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    ok, fila = revisar_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_PREFIJO=1 no llego al planificador: {log}")
