"""Fila ``llave PLE conv`` de pruebas_q4.py: VLLM_Q4_PLE_CONV_SK llego al servidor.

Lee el registro del servidor: en los dos rangos de TP (prefijo ``Worker_TPr``) la linea
``[Q4 PLE conv] <capa>: sk59 en decode y verificacion ...`` de
vllm/idiotsavant/ple_conv_q4.py en cada capa con PLE del config (``ple_layer_ids``), y
ningun ``VLLM_Q4_PLE_CONV_SK=1:`` (lo que sk59 no puede hacer es error, no repliegue).
"""

import pathlib
import re

import registro_servidor

TP = 2
_LINEA = re.compile(
    r"Worker_TP(\d+)[^\n]*\[Q4 PLE conv\] (\S+): sk59 en decode y verificacion "
    r"\(hasta (\d+) filas por pedido, (\d+) borradores\)")


def revisar_texto(texto: str, capas: int) -> tuple[bool, str]:
    vistas: dict[int, set[str]] = {r: set() for r in range(TP)}
    borradores = set()
    for r, capa, _, b in _LINEA.findall(texto):
        vistas.setdefault(int(r), set()).add(capa)
        borradores.add(int(b))
    errores = texto.count("VLLM_Q4_PLE_CONV_SK=1:")
    cuentas = [len(vistas[r]) for r in sorted(vistas)]
    ok = cuentas == [capas] * TP and errores == 0
    fila = (f"llave PLE conv {'ok ' if ok else 'MAL'} VLLM_Q4_PLE_CONV_SK=1: capas por "
            f"rango {cuentas} de {capas}, borradores {sorted(borradores)}, "
            f"{errores} errores de sk59")
    return ok, fila


def revisar_ple_conv(log: pathlib.Path, panel, datos: pathlib.Path,
                     modelo: pathlib.Path | None = None) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL.
    Las capas, del checkpoint servido (``llaves_q4.config_servido``)."""
    import llaves_q4

    capas = len(set(llaves_q4.config_servido(datos, modelo)["ple_layer_ids"]))
    ok, fila = revisar_texto(registro_servidor.leer(log), capas)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_PLE_CONV_SK=1 no llego entero al modelo: ver {log}")
