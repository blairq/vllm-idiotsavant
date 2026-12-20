# SPDX-License-Identifier: Apache-2.0
"""Qwen4: soltar la cache de pagina del checkpoint mientras carga
(``VLLM_Q4_SOLTAR_CARGA``, DECISIONES 62).

Hoy la cache del checkpoint (31,3 GiB el 08-12) queda cargada al scope hasta que
``pruebas_q4.soltar_checkpoint`` la suelta con el servidor arriba: el pico de la carga
fue 50,0 GiB. Con la llave, ``load_weights`` del Qwen4 corre dentro de ``soltando``:
un hilo hace ``posix_fadvise(DONTNEED)`` sobre todos los safetensors del checkpoint
cada ``cada`` segundos y una vez al final. Solo salen las paginas limpias y sin mapear:
lo que un rango tiene mapeado (el archivo que esta leyendo) queda; una pagina ya
soltada que un rango atrasado necesita se vuelve a leer del disco (mismos bytes). Sin
tocar el iterador de safetensors de vLLM (compartido con el 27B). Apagada, ``soltando``
no hace nada.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import os
import pathlib
import threading

from vllm.logger import init_logger

log = init_logger(__name__)
_anidado = [False]
_libc = None


def _rss_mib() -> float:
    try:
        with open("/proc/self/statm", encoding="utf-8") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except Exception:
        return -1.0


def recortar_heap(etiqueta: str = "") -> None:
    """Devuelve al OS las paginas libres del heap glibc tras carga de pesos o captura
    de grafos (gc.collect + malloc_trim(0)). Corre 1 vez al iniciar: 0 ns en inferencia."""
    global _libc
    antes = _rss_mib()
    gc.collect()
    try:
        if _libc is None:
            _libc = ctypes.CDLL("libc.so.6")
            _libc.malloc_trim.argtypes = [ctypes.c_size_t]
            _libc.malloc_trim.restype = ctypes.c_int
        _libc.malloc_trim(0)
    except Exception:
        pass
    despues = _rss_mib()
    if antes > 0 and despues > 0:
        tag = f" ({etiqueta})" if etiqueta else ""
        log.info("[RAM trim%s] RSS %.0f -> %.0f MiB (liberados %.0f MiB)",
                 tag, antes, despues, antes - despues)


def soltar(carpeta: pathlib.Path) -> tuple[int, int]:
    """DONTNEED sobre cada ``*.safetensors`` de ``carpeta``: (archivos, bytes)."""
    n = total = 0
    for f in sorted(carpeta.glob("*.safetensors")):
        try:
            fd = os.open(f, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            total += os.fstat(fd).st_size
        finally:
            os.close(fd)
        n += 1
    return n, total


@contextlib.contextmanager
def soltando(modelo: str | os.PathLike | None, cada: float = 1.0,
             activa: bool | None = None):
    """Mientras dura el bloque, suelta la cache del checkpoint ``modelo`` cada
    ``cada`` segundos; al salir, una vez mas y una linea en el registro."""
    if activa is None:
        import vllm.envs as envs

        activa = envs.VLLM_Q4_SOLTAR_CARGA
    carpeta = pathlib.Path(modelo) if modelo else None
    if activa and _anidado[0]:
        # load_weights del envoltorio llama al del modelo de texto: un solo hilo.
        yield
        return
    if not activa or carpeta is None or not carpeta.is_dir():
        if activa:
            log.warning("VLLM_Q4_SOLTAR_CARGA=1: sin carpeta del checkpoint (%s), no "
                        "se suelta nada", modelo)
        try:
            yield
        finally:
            recortar_heap("fin load_weights")
        return
    parar = threading.Event()
    vueltas = [0]

    def vigilar() -> None:
        while not parar.wait(cada):
            soltar(carpeta)
            vueltas[0] += 1

    hilo = threading.Thread(target=vigilar, name="q4_soltar_carga", daemon=True)
    hilo.start()
    _anidado[0] = True
    try:
        yield
    finally:
        _anidado[0] = False
        parar.set()
        hilo.join()
        n, total = soltar(carpeta)
        log.info("[Q4 soltar carga] DONTNEED sobre %d safetensors (%.1f GiB) durante "
                 "la carga: %d vueltas cada %.1f s y una al final", n, total / 2**30,
                 vueltas[0], cada)
        recortar_heap("fin load_weights")
