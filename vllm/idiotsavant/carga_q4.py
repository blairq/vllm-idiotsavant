# SPDX-License-Identifier: Apache-2.0
"""Qwen4: soltar la cache de pagina de cada safetensors apenas se termino de leer
(``VLLM_Q4_SOLTAR_CARGA``, DECISIONES 59).

Hoy la cache del checkpoint (31,3 GiB el 08-12) queda cargada al scope hasta que
``pruebas_q4.soltar_checkpoint`` la suelta con el servidor arriba: el pico de la carga
fue 50,0 GiB. Con la llave, el iterador de safetensors de vLLM llama a ``soltar`` al
cerrar cada archivo (``posix_fadvise(DONTNEED)``): solo salen las paginas limpias y sin
mapear, asi que lo que el otro rango tenga mapeado queda, y si un rango atrasado
necesita una pagina ya soltada la vuelve a leer del disco (mismos bytes). Apagada, el
iterador no llama nada.
"""

from __future__ import annotations

import os

from vllm.logger import init_logger

log = init_logger(__name__)
_total = {"archivos": 0, "bytes": 0}


def soltar(ruta: str) -> None:
    fd = os.open(ruta, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        _total["bytes"] += os.fstat(fd).st_size
    finally:
        os.close(fd)
    _total["archivos"] += 1


def resumen() -> None:
    log.info("[Q4 soltar carga] DONTNEED al cerrar %d safetensors (%.1f GiB) durante "
             "la carga", _total["archivos"], _total["bytes"] / 2**30)
