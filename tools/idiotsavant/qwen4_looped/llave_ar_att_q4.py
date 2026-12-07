"""Fila ``llave AR att`` de pruebas_q4.py: VLLM_Q4_AR_ATT llego entero al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP que el P2P
de vllm/idiotsavant/ar_q4.py quedo armado (``[Q4 AR MoE] P2P listo (rank R, ...``) y
que corrio la primera suma exacta de la atencion por P2P (``[Q4 AR att] primera suma
exacta por P2P (rank R, N filas, ...``, de vllm/idiotsavant/ar_int8.py) con menos de
64 filas. MAL tambien si el registro dice ``P2P desactivado``.
"""

import pathlib
import re

TP = 2
_LISTO = re.compile(r"\[Q4 AR MoE\] P2P listo \(rank (\d+),")
_PRIMERA = re.compile(r"\[Q4 AR att\] primera suma exacta por P2P \(rank (\d+), "
                      r"(\d+) filas, ancho (\d+)\)")


def revisar_texto(texto: str) -> tuple[bool, str]:
    listos = sorted({int(r) for r in _LISTO.findall(texto)})
    primera = {int(r): (int(m), int(h)) for r, m, h in _PRIMERA.findall(texto)}
    apagado = "[Q4 AR MoE] P2P desactivado" in texto
    ok = (listos == list(range(TP)) and sorted(primera) == list(range(TP))
          and all(m < 64 for m, _ in primera.values()) and not apagado)
    partes = [f"r{r}: {m} filas x {h}" for r, (m, h) in sorted(primera.items())]
    fila = (f"llave AR att {'ok ' if ok else 'MAL'} VLLM_Q4_AR_ATT=1: P2P listo en "
            f"{listos}; primera suma exacta "
            + ("; ".join(partes) if partes else "ninguna")
            + ("; P2P DESACTIVADO" if apagado else ""))
    return ok, fila


def revisar_ar_att(log: pathlib.Path, panel) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    ok, fila = revisar_texto(log.read_text(errors="replace"))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_AR_ATT=1 no llego entero al modelo: ver {log}")
