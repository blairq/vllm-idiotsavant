# SPDX-License-Identifier: Apache-2.0
"""Donde vive la tabla PLE int4g32m del Qwen4 (DECISIONES 62): RAM fijada, placa o
disco. SK-90 (``sk90_ple_i4.cu``) no cambia: lee 72 B por fila desde un puntero, y
solo cambia a donde apunta.

* ``ram`` (``ple_en_ram``, lo de siempre): RAM fijada, leida por UVA. Se fija con
  ``fijada_exacta`` (``cudaHostRegister`` del tamano justo): ``pin_memory=True`` pasa
  por el CachingHostAllocator de torch, que redondea a la potencia de 2 siguiente
  (5,36 GiB -> 8 GiB por rango).
* ``placa`` (``VLLM_Q4_PLE_VRAM=1``): la VRAM de cada placa; la carga sube trozo por
  trozo del checkpoint (``copy_ple_embedding_shard_``, ~90 MB cada uno), sin una copia
  entera en el host. La KV se achica en lo que ocupa la tabla (el perfilado de vLLM la
  cuenta como pesos); si no entra ``max_model_len`` vLLM ya corta al arrancar
  (``check_enough_kv_cache_memory``), y la fila ``llave PLE VRAM`` del panel dice los
  tokens que quedan contra ``max_model_len x max_num_seqs``.
* ``disco`` (``VLLM_Q4_PLE_DISCO=1``, solo para probar): cada rango escribe una vez sus
  filas en un archivo plano (``TablaEnDisco``, en ``datos/t/ple_disco``, validado por
  huella) y SK-90 lee ese archivo mapeado, sin fijar, por HMM (la placa accede a la
  memoria paginable del proceso; las faltas de pagina las sirve el SSD). Un hilo mide
  lo residente y lo suelta pasado un tope. Los tiempos de prefill de esa corrida no
  valen.

Apagadas las dos llaves, nada de esto cambia lo de antes.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import mmap
import os
import pathlib
import shutil
import struct
import threading
import time
import warnings

import torch

from vllm.logger import init_logger

log = init_logger(__name__)

FORMATO_PLANO = "int4g32m-plano-1"
TOPE_RESIDENTE = 1 << 30
MARGEN_DISCO = 2 << 30
_PAGINA = mmap.PAGESIZE


def lugar(en_ram: bool, vram: bool, disco: bool) -> str:
    """'ram', 'placa' o 'disco'; error con las dos llaves."""
    if vram and disco:
        raise ValueError("VLLM_Q4_PLE_VRAM=1 y VLLM_Q4_PLE_DISCO=1: la tabla PLE va en "
                         "un solo lugar")
    if vram:
        return "placa"
    if disco:
        return "disco"
    return "ram" if en_ram else "placa"


def fijada_exacta(forma: tuple[int, ...]) -> torch.Tensor:
    """Tensor u8 en ceros en RAM del host fijada con el tamano justo (sin el redondeo a
    potencia de 2 de ``pin_memory=True``). Con UVA, ``cudaHostRegisterDefault`` la deja
    mapeada; se desregistra cuando se libera la memoria (el arreglo de numpy detras)."""
    import weakref

    import numpy as np

    arr = np.zeros(int(np.prod(forma)), dtype=np.uint8)
    t = torch.from_numpy(arr).view(forma)
    cudart = torch.cuda.cudart()
    ptr = arr.ctypes.data
    torch.cuda.check_error(cudart.cudaHostRegister(ptr, arr.nbytes, 0))
    weakref.finalize(arr, cudart.cudaHostUnregister, ptr)
    if not t.is_pinned():
        raise RuntimeError("tabla PLE: cudaHostRegister no dejo la tabla fijada")
    return t


def hmm(dispositivo: int) -> bool:
    """La placa lee memoria paginable del proceso (HMM: CUDA
    ``PAGEABLE_MEMORY_ACCESS``), lo que pide la tabla en disco."""
    from vllm.idiotsavant.kernels.ptx_lab import libcuda

    cu = libcuda()
    dev, v = ctypes.c_int(), ctypes.c_int()
    if cu.cuInit(0) or cu.cuDeviceGet(ctypes.byref(dev), dispositivo):
        return False
    if cu.cuDeviceGetAttribute(ctypes.byref(v), 88, dev):
        return False
    return bool(v.value)


def huella(modelo: pathlib.Path) -> str:
    """sha256 de config.json y de la cabecera de cada .safetensors (como
    ``receta_q4.huella_checkpoint``) mas el formato del archivo plano."""
    h = hashlib.sha256(FORMATO_PLANO.encode())
    h.update((modelo / "config.json").read_bytes())
    for f in sorted(modelo.glob("*.safetensors")):
        with f.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h.update(f.name.encode() + fh.read(n))
    return h.hexdigest()[:16]


def carpeta_cache(modelo: pathlib.Path) -> pathlib.Path:
    """``<datos>/t/ple_disco`` junto al checkpoint (o ``Q4_PLE_DISCO_DIR``); nunca
    dentro del checkpoint ni de una carpeta ``q4-*``."""
    d = pathlib.Path(os.environ.get("Q4_PLE_DISCO_DIR")
                     or modelo.resolve().parent / "t" / "ple_disco").resolve()
    m = modelo.resolve()
    if d == m or m in d.parents or any(p.startswith("q4-") for p in d.parts):
        raise ValueError(f"VLLM_Q4_PLE_DISCO: la cache {d} no puede ir dentro del "
                         f"checkpoint ni de una carpeta q4-*")
    return d


class TablaEnDisco:
    """Las filas [inicio, fin) de un rango en un archivo plano de ``bytes_fila`` B por
    fila: se escribe una vez durante la carga (trozo por trozo, con ``pwrite``) o, si
    ya esta y su huella coincide, se comprueba contra cada trozo (primera y ultima
    fila) y se usa."""

    def __init__(self, modelo: pathlib.Path, inicio: int, fin: int, bytes_fila: int,
                 carpeta: pathlib.Path | None = None) -> None:
        if not 0 <= inicio < fin:
            raise ValueError(f"VLLM_Q4_PLE_DISCO: rango [{inicio}, {fin}) vacio")
        self.modelo = pathlib.Path(modelo)
        self.inicio, self.fin, self.bf = inicio, fin, bytes_fila
        self.filas = fin - inicio
        self.bytes = self.filas * bytes_fila
        self.huella = huella(self.modelo)
        self.carpeta = carpeta if carpeta is not None else carpeta_cache(self.modelo)
        base = f"{self.huella}_{inicio}_{fin}_{bytes_fila}"
        self.ruta = self.carpeta / f"{base}.bin"
        self.ruta_meta = self.carpeta / f"{base}.json"
        self.valida = self._valida()
        self._fd: int | None = None
        self._tramos: list[tuple[int, int]] = []
        self._desde_sync = 0
        self.mapa: mmap.mmap | None = None
        self.tabla: torch.Tensor | None = None
        self.residente_max = 0
        self.soltadas = 0
        self._hilo: threading.Thread | None = None
        self._parar = threading.Event()

    def _valida(self) -> bool:
        try:
            meta = json.loads(self.ruta_meta.read_text())
        except (OSError, ValueError):
            return False
        return (meta.get("huella") == self.huella
                and meta.get("formato") == FORMATO_PLANO
                and meta.get("inicio") == self.inicio and meta.get("fin") == self.fin
                and meta.get("bytes_fila") == self.bf
                and self.ruta.is_file() and self.ruta.stat().st_size == self.bytes)

    def _abrir_escritura(self) -> None:
        self.carpeta.mkdir(parents=True, exist_ok=True)
        libre = shutil.disk_usage(self.carpeta).free
        if libre < self.bytes + MARGEN_DISCO:
            raise ValueError(
                f"VLLM_Q4_PLE_DISCO: {libre / 2**30:.1f} GiB libres en {self.carpeta}, "
                f"la tabla del rango pide {self.bytes / 2**30:.2f} GiB y "
                f"{MARGEN_DISCO >> 30} de margen")
        self._parte = self.ruta.with_suffix(f".parte{os.getpid()}")
        self._fd = os.open(self._parte, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(self._fd, self.bytes)
        log.info("[PLE disco] se escribe la tabla de este rango (filas %d-%d, "
                 "%.2f GiB) en %s", self.inicio, self.fin, self.bytes / 2**30,
                 self.ruta)

    def trozo(self, checkpoint_start: int, filas: torch.Tensor) -> int:
        """Un trozo del checkpoint (u8 [n, bytes_fila], filas desde
        ``checkpoint_start``): escribe (o comprueba) la parte de este rango. Devuelve
        las filas de este rango que tenia."""
        from vllm.models.qwen4_exp.common.ple import compute_ple_shard_overlap

        if filas.dtype != torch.uint8 or filas.dim() != 2 or filas.shape[1] != self.bf:
            raise ValueError(f"VLLM_Q4_PLE_DISCO: trozo {filas.dtype} "
                             f"{tuple(filas.shape)}, no u8 [n, {self.bf}]")
        o = compute_ple_shard_overlap(checkpoint_start=checkpoint_start,
                                      checkpoint_rows=filas.shape[0],
                                      tp_start=self.inicio, tp_end=self.fin)
        if o is None:
            return 0
        parte = filas.narrow(0, o.source_start, o.row_count).cpu().contiguous()
        datos = parte.numpy()
        if self.valida:
            self._comprobar(o.destination_start, datos)
            return o.row_count
        if self._fd is None:
            self._abrir_escritura()
        os.pwrite(self._fd, memoryview(datos).cast("B"), o.destination_start * self.bf)
        self._tramos.append((o.destination_start, o.row_count))
        self._desde_sync += datos.nbytes
        if self._desde_sync >= 512 << 20:
            # Lo escrito no queda en la cache de pagina: a disco y afuera.
            os.fdatasync(self._fd)
            os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_DONTNEED)
            self._desde_sync = 0
        return o.row_count

    def _comprobar(self, destino: int, datos) -> None:
        with self.ruta.open("rb") as fh:
            for i in sorted({0, len(datos) - 1}):
                fh.seek((destino + i) * self.bf)
                if fh.read(self.bf) != datos[i].tobytes():
                    raise ValueError(
                        f"VLLM_Q4_PLE_DISCO: {self.ruta} no coincide con el checkpoint "
                        f"en la fila {self.inicio + destino + i} (misma huella); "
                        "borrar el archivo para que se rehaga")

    def terminar(self) -> None:
        """Despues de la carga: cierra lo escrito (todas las filas, una vez cada una)
        o confirma la cache; error si faltan filas."""
        if self.valida:
            log.info("[PLE disco] tabla de este rango tomada de la cache %s "
                     "(huella %s)", self.ruta, self.huella)
            return
        if self._fd is None:
            raise ValueError("VLLM_Q4_PLE_DISCO: no llego ningun trozo de la tabla PLE")
        tramos = sorted(self._tramos)
        cubiertas, fin = 0, 0
        for a, n in tramos:
            if a != fin:
                os.close(self._fd)
                os.unlink(self._parte)
                raise ValueError(f"VLLM_Q4_PLE_DISCO: filas {self.inicio + fin}-"
                                 f"{self.inicio + a} sin escribir o repetidas")
            fin, cubiertas = a + n, cubiertas + n
        if cubiertas != self.filas:
            os.close(self._fd)
            os.unlink(self._parte)
            raise ValueError(f"VLLM_Q4_PLE_DISCO: {cubiertas} de {self.filas} filas")
        os.fdatasync(self._fd)
        os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(self._fd)
        self._fd = None
        os.replace(self._parte, self.ruta)
        meta = {"huella": self.huella, "formato": FORMATO_PLANO, "inicio": self.inicio,
                "fin": self.fin, "bytes_fila": self.bf, "modelo": str(self.modelo)}
        tmp = self.ruta_meta.with_suffix(f".parte{os.getpid()}")
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, self.ruta_meta)
        self.valida = True

    def mapear(self, tope: int = TOPE_RESIDENTE, cada: float = 2.0) -> torch.Tensor:
        """La tabla como tensor u8 [filas, bytes_fila] sobre el archivo mapeado de solo
        lectura (sin fijar ni precargar; lectura al azar) y el hilo que mide y suelta
        lo residente pasado ``tope``."""
        if not self.valida:
            raise ValueError(f"VLLM_Q4_PLE_DISCO: {self.ruta} sin escribir o sin "
                             "validar")
        fd = os.open(self.ruta, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            self.mapa = mmap.mmap(fd, self.bytes, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        self.mapa.madvise(mmap.MADV_RANDOM)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plano = torch.frombuffer(self.mapa, dtype=torch.uint8)
        self.tabla = plano.view(self.filas, self.bf)
        self.tope = tope
        log.info("[PLE disco] tabla de este rango en disco: %s, %d filas de %d B "
                 "(%.2f GiB), mapeada sin fijar (HMM), tope residente %d MiB; los "
                 "tiempos de prefill de esta corrida NO valen", self.ruta, self.filas,
                 self.bf, self.bytes / 2**30, tope >> 20)
        if cada > 0:
            self._hilo = threading.Thread(target=self._vigilar, args=(cada,),
                                          name="ple_disco", daemon=True)
            self._hilo.start()
        return self.tabla

    def residente(self) -> int:
        """Bytes del archivo en la cache de pagina (mincore sobre el mapa)."""
        assert self.tabla is not None
        n = (self.bytes + _PAGINA - 1) // _PAGINA
        vec = (ctypes.c_ubyte * n)()
        libc = ctypes.CDLL(None, use_errno=True)
        r = libc.mincore(ctypes.c_void_p(self.tabla.data_ptr()),
                         ctypes.c_size_t(self.bytes), vec)
        if r != 0:
            raise OSError(ctypes.get_errno(), "mincore")
        return (n - bytes(vec).count(0)) * _PAGINA

    def soltar(self) -> None:
        """Saca las paginas del mapa (la placa vuelve a faltar si las pide) y de la
        cache de pagina."""
        assert self.mapa is not None
        self.mapa.madvise(mmap.MADV_DONTNEED)
        fd = os.open(self.ruta, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        self.soltadas += 1

    def _vigilar(self, cada: float) -> None:
        ultimo = 0.0
        while not self._parar.wait(cada):
            r = self.residente()
            self.residente_max = max(self.residente_max, r)
            if r > self.tope:
                self.soltar()
            if time.time() - ultimo >= 60:
                ultimo = time.time()
                log.info("[PLE disco] residente %d MiB (max %d, tope %d), soltada %d "
                         "veces", r >> 20, self.residente_max >> 20, self.tope >> 20,
                         self.soltadas)

    def parar(self) -> None:
        self._parar.set()
        if self._hilo is not None:
            self._hilo.join()
