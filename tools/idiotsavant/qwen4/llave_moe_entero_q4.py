"""Fila ``llave moe entero`` de pruebas_q4.py: VLLM_Q4_MOE_ENTERO llego entero.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP que
vllm/idiotsavant/moe_entero_q4.py valido las capas MoE y cargo SK-94 (``[Q4 MOE
ENTERO] rango R: SK-94 en N capas MoE ...``) y que corrieron el primer gate_up y el
primer down por SK-94 (``primer SK-94 gu|down (M filas de entrada)``). La fila trae la
cota del int32 con los pesos y escalas reales: la mayor por rango y cuantas (experto,
columna) llegan a 2^31 (con cero, el int32 de Marlin no envuelve con ninguna entrada;
SK-94 suma en int64 y no depende de eso).
"""

import pathlib
import re

TP = 2
_CARGA = re.compile(
    r"\[Q4 MOE ENTERO\] rango (\d+): SK-94 en (\d+) capas MoE .*?gate_up max (\d+), "
    r"\(experto, columna\) >= 2\^31: (\d+) de (\d+), escala max (\d+); down max "
    r"(\d+), >= 2\^31: (\d+) de (\d+), escala max (\d+)"
)
_PRIMERA = re.compile(
    r"\[Q4 MOE ENTERO\] rango (\d+): primer SK-94 (gu|down) \((\d+) filas"
)


def revisar_texto(texto: str) -> tuple[bool, str]:
    carga = {int(m[0]): [int(x) for x in m[1:]] for m in _CARGA.findall(texto)}
    primera: dict[int, dict[str, int]] = {}
    for r, entrada, filas in _PRIMERA.findall(texto):
        primera.setdefault(int(r), {})[entrada] = int(filas)
    ok = (
        sorted(carga) == list(range(TP))
        and all(c[0] > 0 for c in carga.values())
        and len({c[0] for c in carga.values()}) == 1
        and sorted(primera) == list(range(TP))
        and all(set(p) == {"gu", "down"} for p in primera.values())
    )
    partes = []
    for r, c in sorted(carga.items()):
        p = primera.get(r, {})
        partes.append(
            f"r{r}: {c[0]} capas, gate_up cota max {c[1]} ({c[2]} de {c[3]} >= 2^31, "
            f"escala max {c[4]}), down cota max {c[5]} ({c[6]} de {c[7]} >= 2^31, "
            f"escala max {c[8]}), primero gu {p.get('gu', '-')} / down "
            f"{p.get('down', '-')} filas"
        )
    fila = f"llave moe entero {'ok ' if ok else 'MAL'} VLLM_Q4_MOE_ENTERO=1: " + (
        "; ".join(partes) if partes else "sin linea de carga"
    )
    return ok, fila


def revisar_moe_entero(log: pathlib.Path, panel) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    ok, fila = revisar_texto(log.read_text(errors="replace"))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_MOE_ENTERO=1 no llego entero al modelo: ver {log}")
