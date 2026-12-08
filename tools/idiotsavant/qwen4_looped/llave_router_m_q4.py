"""Fila ``llave router M`` de pruebas_q4.py: VLLM_Q4_ROUTER_M llego entero al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP que
vllm/idiotsavant/moe_q4.py cargo SK-43bfm (``[Q4 ROUTER M] rango R: SK-43bfm para 1 a
8 filas``) y que corrio el primer router por SK-43bfm (``[Q4 ROUTER M] rango R: primer
router por SK-43bfm (T filas)``) con 1 a 8 filas.
"""

import pathlib
import re

import registro_servidor

TP = 2
_CARGA = re.compile(r"\[Q4 ROUTER M\] rango (\d+): SK-43bfm para 1 a (\d+) filas")
_PRIMERA = re.compile(
    r"\[Q4 ROUTER M\] rango (\d+): primer router por SK-43bfm \((\d+)"
)


def revisar_texto(texto: str) -> tuple[bool, str]:
    carga = {int(r): int(n) for r, n in _CARGA.findall(texto)}
    primera = {int(r): int(t) for r, t in _PRIMERA.findall(texto)}
    ok = (
        sorted(carga) == list(range(TP))
        and all(n == 8 for n in carga.values())
        and sorted(primera) == list(range(TP))
        and all(1 <= t <= 8 for t in primera.values())
    )
    partes = [
        f"r{r}: hasta {n} filas, primero con {primera.get(r, '-')}"
        for r, n in sorted(carga.items())
    ]
    fila = f"llave router M {'ok ' if ok else 'MAL'} VLLM_Q4_ROUTER_M=1: " + (
        "; ".join(partes) if partes else "sin linea de carga"
    )
    return ok, fila


def revisar_router_m(log: pathlib.Path, panel) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    ok, fila = revisar_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_ROUTER_M=1 no llego entero al modelo: ver {log}")
