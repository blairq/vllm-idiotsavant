"""Fila ``llave slots`` de pruebas_q4.py: VLLM_Q4_SUMA_SLOTS llego entero al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP la linea
``[Q4 SUMA SLOTS] rango R: SK-24bfs en N capas MoE (menos de 64 filas)`` de
vllm/idiotsavant/suma_slots_q4.py con N = capas MoE del config del modelo servido
(q4-w4r368, o el de --modelo), y que corrio la primera suma por SK-24bfs
(``[Q4 SUMA SLOTS] rango R: primera suma de slots y placas por SK-24bfs (T filas)``).
MAL si el registro dice que SK-24bfs no sirve alguna capa (la carga falla).
"""

import json
import pathlib
import re

import llave_a8_q4
import registro_servidor

TP = 2
_CARGA = re.compile(
    r"\[Q4 SUMA SLOTS\] rango (\d+): SK-24bfs en (\d+) capas MoE "
    r"\(menos de (\d+) filas\)"
)
_NO_SIRVE = re.compile(r"\[Q4 SUMA SLOTS\] rango (\d+): SK-24bfs NO SIRVE (\d+) capas")
_PRIMERA = re.compile(
    r"\[Q4 SUMA SLOTS\] rango (\d+): primera suma de slots y placas por SK-24bfs "
    r"\((\d+) filas\)"
)


def revisar_texto(texto: str, cfg: dict) -> tuple[bool, str]:
    quiere = llave_a8_q4.esperado(cfg)["moe"]
    rangos = {int(r): int(n) for r, n, _ in _CARGA.findall(texto)}
    primera = {int(r): int(t) for r, t in _PRIMERA.findall(texto)}
    no_sirve = _NO_SIRVE.findall(texto)
    ok = (
        not no_sirve
        and sorted(rangos) == list(range(TP))
        and all(n == quiere for n in rangos.values())
        and sorted(primera) == list(range(TP))
    )
    partes = [
        f"r{r}: {n} capas, primera con {primera.get(r, '-')} filas"
        for r, n in sorted(rangos.items())
    ] + [f"r{r}: NO SIRVE {n} capas" for r, n in no_sirve]
    fila = (
        f"llave slots  {'ok ' if ok else 'MAL'} VLLM_Q4_SUMA_SLOTS=1 (quiere {quiere} "
        "capas): " + ("; ".join(partes) if partes else "sin linea de carga")
    )
    return ok, fila


def revisar_suma_slots(
    log: pathlib.Path, panel, datos: pathlib.Path, modelo: pathlib.Path | None
) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    carpeta = modelo if modelo is not None else datos / "q4-w4r368"
    cfg = json.loads((carpeta / "config.json").read_text())
    ok, fila = revisar_texto(registro_servidor.leer(log), cfg)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_SUMA_SLOTS=1 no llego entero al modelo: ver {log}")
