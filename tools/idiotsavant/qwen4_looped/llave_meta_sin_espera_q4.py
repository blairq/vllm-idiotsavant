"""Fila ``llave meta sin espera`` de pruebas_q4.py: VLLM_Q4_META_SIN_ESPERA llego al
servidor.

Con el servidor arriba, lee su registro y comprueba que en las dos placas
``short_conv_attn.py`` armo los indices del paso especulativo por copia fijada
(``[Q4 META SIN ESPERA] dispositivo D: ...``, una vez por proceso). Que la espera ya no
este se mide con ``perfil_q4.py esperas``, no aca.
"""

import pathlib
import re

import registro_servidor

TP = 2
_LINEA = re.compile(r"\[Q4 META SIN ESPERA\] dispositivo (\d+): ")


def revisar_texto(texto: str) -> tuple[bool, str]:
    vistos = sorted({int(d) for d in _LINEA.findall(texto)})
    ok = len(vistos) == TP
    fila = (f"llave meta sin espera {'ok ' if ok else 'MAL'} "
            f"VLLM_Q4_META_SIN_ESPERA=1: dispositivos {vistos or 'ninguno'}")
    return ok, fila


def revisar_meta_sin_espera(log: pathlib.Path, panel) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    ok, fila = revisar_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_META_SIN_ESPERA=1 no llego a las dos placas: {log}")
