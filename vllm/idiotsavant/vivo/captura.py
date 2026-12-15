# SPDX-License-Identifier: Apache-2.0
"""Captura de pasos del borrador (seccion 4 del contrato), solo en el rango 0.

Tres piezas, ninguna frena el paso:

* ``Copias``: anillo de memoria fijada (pinned). Cada copia de la placa al host se
  lanza ``non_blocking`` sobre la corriente del paso y deja un evento; se cosecha en
  orden cuando el evento termino (``cosechar``), nunca esperando a la placa. Sin
  ranura libre se descarta (motivo ``anillo``). En CPU (pruebas) la copia es directa.
* ``Union``: junta cada propuesta del borrador (paso t) con su verificacion (el
  siguiente paso de ese pedido que trae borradores). Una propuesta que no llega a
  verificarse se descarta y se cuenta: ``sin_verificacion`` (llego otra propuesta
  antes), ``cortado`` (el pedido termino o se desalojo), ``vencido`` (mas de
  ``VENCE`` pasos esperando).
* ``Escritor``: hilo aparte con una cola acotada (``COLA_MAX`` filas; llena, se
  descarta con motivo ``cola``). Escribe fragmentos ``pasos/NNNNNN/`` (uno cada
  ``FRAGMENTO_PASOS`` filas o ``FRAGMENTO_SEGUNDOS``); mientras se escribe, la
  carpeta se llama ``NNNNNN.parcial`` y se renombra al cerrarse. Cada ``.npy`` se
  escribe de a pedazos con una cabecera de largo fijo que se reescribe al cerrar
  (formato npy 1.0 valido, ``np.load`` lo lee).

Arreglos de un fragmento (primera dimension N, un paso = una propuesta para un pedido
unida con su verificacion; P = posiciones del borrador, ``num_speculative_tokens``,
hasta 16, en ``ficha.json`` como ``posiciones``): ``meta.npy`` (estructurado,
``meta(P)``, ``tau`` [P]), ``h5.npy``
``[N,P,H]`` int16 (bits bf16 del estado final del borrador antes del adaptador),
``cand.npy`` ``[N,P,16]`` i4, ``unario.npy`` ``[N,P,16]`` f2, ``pares.npy``
``[N,P,16,16]`` f2 (puntajes del selector que lee el recorrido, despues del
corrector), ``punt.npy`` ``[N,P,16]`` f4 (``realized_scores``), ``borr.npy`` ``[N,P]``
i4, ``emit.npy`` ``[N,P+1]`` i4 (-1 de relleno), ``obj_ids.npy`` ``[N,P+1,16]`` i4 y
``obj_logits.npy`` ``[N,P+1,16]`` f4 (16 mayores logits del modelo antes de
penalizaciones por fila verificada; relleno -1 y -inf). Lo que leyo el muestreo por
rechazo (``Vivo.rechazo``; NaN o -1 donde no hay): ``obj_lse.npy`` y ``obj_emit.npy``
``[N,P+1]`` f4 (logsumexp de los logits procesados y logit procesado del token
emitido), ``obj_cand_lp.npy`` ``[N,P,16]`` f4 (log p procesada en ``cand``),
``bor_lse.npy`` ``[N,P]`` f4 (logsumexp de la fila de ``draft_logits`` entre la
temperatura) y ``rch_c.npy``, ``rch_r.npy``, ``rch_u.npy`` ``[N,P]`` f4 (del paso i
de la verificacion ``block``: ``cumulative_log_p`` tras su token, la masa residual
de la posicion siguiente que usa, NaN en el ultimo, y su uniforme;
``rechazo_kernel``). Nivel 2: ``fc.npy`` ``[M,H]``
int16 (bits bf16 de la salida del ``fc``, filas que quedaron: en un paso con
borradores, las ``num_sampled`` primeras de cada pedido; sin borradores, todas) y
``fc_idx.npy`` ``[M,2]`` i8 (pedido, posicion).
"""

from __future__ import annotations

import functools
import pathlib
import queue
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from vllm.idiotsavant.vivo import corrida, opciones
from vllm.logger import init_logger

log = init_logger(__name__)

NK = opciones.CANDIDATOS
# lo que leyo el muestreo por rechazo, por fila (Vivo.rechazo)
RECHAZO = ("obj_lse", "obj_emit", "obj_cand_lp", "bor_lse", "rch_c", "rch_r",
           "rch_u")
# memoria corta (memoria.py), por posicion: id propuesto (-1 nada), tipo (0 nada, 1
# par, 2 palabra sola) y beta aplicado. Sin la memoria: -1, 0 y NaN.
MEMORIA = ("mem_prop", "mem_tipo", "mem_beta")


@functools.cache
def meta(posiciones: int) -> np.dtype:
    """dtype de ``meta.npy`` para un borrador de ``posiciones`` (``tau`` [P])."""
    return np.dtype([
        ("t_ns", "<i8"), ("paso", "<i8"), ("pedido", "<i4"), ("tramo", "u1"),
        ("grupo", "u1"), ("ranura", "u1"), ("alfa", "<f4"),
        ("tau", "<f4", (posiciones,)),
        ("temp", "<f4"), ("top_k", "<i4"), ("top_p", "<f4"), ("min_p", "<f4"),
        ("rep", "<f4"), ("frec", "<f4"), ("pres", "<f4"), ("n_prop", "u1"),
        ("n_acept", "u1"), ("n_emit", "u1"),
    ])


# El de 5 posiciones (lo que sirven los compose por defecto). El servidor usa
# ``meta(P)`` con el P del borrador; quien lee una corrida, ``ficha["posiciones"]``.
META = meta(5)
# Pasos que una propuesta puede esperar su verificacion.
VENCE = 1000
# Cada cuanto (s) se reescriben las cabeceras de un fragmento abierto.
CABECERA_CADA = 5.0


def formas(oculto: int, posiciones: int) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    """{arreglo: (forma de una fila, dtype)} de un fragmento: P = ``posiciones``
    del borrador, filas verificadas P + 1."""
    p, nv = posiciones, posiciones + 1
    return {
        "meta": ((), meta(p)),
        "h5": ((p, oculto), np.dtype("<i2")), "cand": ((p, NK), np.dtype("<i4")),
        "unario": ((p, NK), np.dtype("<f2")),
        "pares": ((p, NK, NK), np.dtype("<f2")),
        "punt": ((p, NK), np.dtype("<f4")), "borr": ((p,), np.dtype("<i4")),
        # lo que leen las penalizaciones del recorrido (control.penalizaciones)
        "pen_prompt": ((p, NK), np.dtype("|u1")),
        "pen_cuenta": ((p, NK), np.dtype("<i2")),
        "emit": ((nv,), np.dtype("<i4")), "obj_ids": ((nv, NK), np.dtype("<i4")),
        "obj_logits": ((nv, NK), np.dtype("<f4")),
        # lo que leyo el muestreo por rechazo (Vivo.rechazo), por fila verificada
        "obj_lse": ((nv,), np.dtype("<f4")), "obj_emit": ((nv,), np.dtype("<f4")),
        "obj_cand_lp": ((p, NK), np.dtype("<f4")), "bor_lse": ((p,), np.dtype("<f4")),
        "rch_c": ((p,), np.dtype("<f4")), "rch_r": ((p,), np.dtype("<f4")),
        "rch_u": ((p,), np.dtype("<f4")),
        # multiplicador del min_p del borrador (minp_req) que uso el recorrido
        "minp_m": ((p,), np.dtype("<f4")),
        "mem_prop": ((p,), np.dtype("<i4")), "mem_tipo": ((p,), np.dtype("|u1")),
        "mem_beta": ((p,), np.dtype("<f4")),
        "fc": ((oculto,), np.dtype("<i2")), "fc_idx": ((2,), np.dtype("<i8")),
    }


def formas_ficha(oculto: int, posiciones: int) -> dict[str, dict]:
    """Lo mismo para ``ficha.json``: forma por fila y ``descr`` de numpy."""
    return {k: {"fila": list(f), "dtype": np.lib.format.dtype_to_descr(dt)}
            for k, (f, dt) in formas(oculto, posiciones).items()}


# --- npy de a pedazos -----------------------------------------------------------

_CABECERA = 1024  # bytes totales de la cabecera npy 1.0 (multiplo de 64)


class NpyCreciente:
    """Un ``.npy`` que crece de a filas. La cabecera ocupa siempre ``_CABECERA``
    bytes (el dict relleno con espacios) y se reescribe al cerrar con N."""

    def __init__(self, ruta: pathlib.Path, dtype: np.dtype,
                 fila: tuple[int, ...]) -> None:
        self.ruta, self.dtype, self.fila = ruta, np.dtype(dtype), tuple(fila)
        self.n = 0
        self._f = ruta.open("wb")
        corrida.ajustar_dueno(ruta)
        self._f.write(self._cabecera(0))

    def _cabecera(self, n: int) -> bytes:
        forma = (n, *self.fila)
        d = {"descr": np.lib.format.dtype_to_descr(self.dtype),
             "fortran_order": False, "shape": forma}
        texto = repr(d).encode("latin1")
        largo = _CABECERA - 10
        if len(texto) + 1 > largo:
            raise ValueError(f"cabecera npy de {self.ruta.name} no cabe: {texto!r}")
        texto = texto + b" " * (largo - len(texto) - 1) + b"\n"
        return (b"\x93NUMPY\x01\x00" + largo.to_bytes(2, "little") + texto)

    def agregar(self, a: np.ndarray) -> int:
        a = np.ascontiguousarray(a, dtype=self.dtype)
        if a.shape[1:] != self.fila:
            raise ValueError(f"{self.ruta.name}: fila {a.shape[1:]} != {self.fila}")
        b = a.tobytes()
        self._f.write(b)
        self.n += a.shape[0]
        return len(b)

    def al_dia(self) -> None:
        """Reescribe la cabecera con las filas ya escritas (despues de bajarlas a
        disco): un ``.parcial`` cortado de golpe queda legible hasta ahi."""
        self._f.flush()
        fin = self._f.tell()
        self._f.seek(0)
        self._f.write(self._cabecera(self.n))
        self._f.seek(fin)
        self._f.flush()

    def cerrar(self) -> int:
        self._f.seek(0)
        self._f.write(self._cabecera(self.n))
        self._f.close()
        return self.ruta.stat().st_size


class Fragmento:
    def __init__(self, base: pathlib.Path, numero: int,
                 formas_: dict[str, tuple[tuple[int, ...], np.dtype]]) -> None:
        self.numero = numero
        self.final = base / f"{numero:06d}"
        self.carpeta = base / f"{numero:06d}.parcial"
        corrida.crear_carpeta(base)
        self.carpeta.mkdir(exist_ok=False)
        corrida.ajustar_dueno(self.carpeta)
        self.formas = formas_
        self.archivos: dict[str, NpyCreciente] = {}
        self.filas = 0
        self.t0 = self.t_dia = time.monotonic()

    def _archivo(self, nombre: str) -> NpyCreciente:
        f = self.archivos.get(nombre)
        if f is None:
            fila, dt = self.formas[nombre]
            f = self.archivos[nombre] = NpyCreciente(
                self.carpeta / f"{nombre}.npy", dt, fila)
        return f

    def agregar(self, lote: dict[str, np.ndarray]) -> int:
        b = 0
        for nombre, a in lote.items():
            b += self._archivo(nombre).agregar(a)
        if "meta" in lote:
            self.filas += len(lote["meta"])
        if time.monotonic() - self.t_dia >= CABECERA_CADA:
            self.al_dia()
        return b

    def al_dia(self) -> None:
        for f in self.archivos.values():
            f.al_dia()
        self.t_dia = time.monotonic()

    def cerrar(self) -> pathlib.Path:
        for nombre in ("meta", "h5", "cand", "unario", "pares", "punt", "borr",
                       "pen_prompt", "pen_cuenta", "emit", "obj_ids", "obj_logits",
                       "minp_m", *MEMORIA, *RECHAZO):
            self._archivo(nombre)  # un fragmento sin filas igual trae todo
        for f in self.archivos.values():
            f.cerrar()
        self.carpeta.rename(self.final)
        return self.final


def recuperar_parcial(carpeta: pathlib.Path) -> pathlib.Path:
    """Cierra un ``NNNNNN.parcial`` que quedo abierto (corte abrupto): cada ``.npy``
    se recorta a las filas completas que tiene en disco y todos al minimo comun de
    los que van por paso (``fc``/``fc_idx`` aparte), con la cabecera al dia; despues
    se renombra a ``NNNNNN``. Devuelve la carpeta final."""
    if not carpeta.name.endswith(".parcial"):
        raise ValueError(f"{carpeta}: no es un fragmento .parcial")
    leidos = {}
    for ruta in sorted(carpeta.glob("*.npy")):
        with ruta.open("rb") as f:
            version = np.lib.format.read_magic(f)
            leer = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                    else np.lib.format.read_array_header_2_0)
            forma, _, dt = leer(f)
            ini = f.tell()
        fila = int(np.prod(forma[1:], dtype=np.int64)) * dt.itemsize
        completas = (ruta.stat().st_size - ini) // fila if fila else 0
        leidos[ruta] = (ini, fila, dt, tuple(forma[1:]), completas)
    por_paso = [v[4] for r, v in leidos.items() if not r.stem.startswith("fc")]
    con_fc = [v[4] for r, v in leidos.items() if r.stem.startswith("fc")]
    n_paso = min(por_paso, default=0)
    n_fc = min(con_fc, default=0)
    for ruta, (ini, fila, dt, resto, _) in leidos.items():
        n = n_fc if ruta.stem.startswith("fc") else n_paso
        with ruta.open("r+b") as f:
            f.truncate(ini + n * fila)
        a = NpyCreciente.__new__(NpyCreciente)
        a.ruta, a.dtype, a.fila, a.n = ruta, dt, resto, n
        cab = a._cabecera(n)
        if len(cab) != ini:
            raise ValueError(f"{ruta}: cabecera de {ini} bytes, se esperaban "
                             f"{len(cab)}")
        with ruta.open("r+b") as f:
            f.write(cab)
    final = carpeta.with_name(carpeta.name.removesuffix(".parcial"))
    carpeta.rename(final)
    return final


# --- escritor --------------------------------------------------------------------

# Proxima numeracion de fragmentos por carpeta ``pasos/`` (compartida entre
# escritores del mismo proceso).
_NUMEROS: dict[pathlib.Path, int] = {}
_NUMEROS_CANDADO = threading.Lock()


class Escritor:
    """Hilo que escribe los lotes. ``poner`` nunca bloquea."""

    def __init__(self, base: pathlib.Path, oculto: int, posiciones: int,
                 cola_max: int = opciones.COLA_MAX,
                 pasos: int = opciones.FRAGMENTO_PASOS,
                 segundos: float = opciones.FRAGMENTO_SEGUNDOS,
                 min_libre_gb: float = opciones.MIN_LIBRE_GB) -> None:
        self.base = base / "pasos"
        self.formas = formas(oculto, posiciones)
        self.cola_max, self.pasos, self.segundos = cola_max, pasos, segundos
        self.min_libre_gb = min_libre_gb
        self._q: queue.Queue = queue.Queue()
        self._candado = threading.Lock()
        self._en_cola = 0
        self._filas = self._bytes = 0
        self._descartes: dict[str, int] = {}
        self._frag: Fragmento | None = None
        self._libre_t = 0.0
        self._libre_ok = True
        self.error: str | None = None
        self._hilo = threading.Thread(target=self._bucle, name="q4-vivo-captura",
                                      daemon=True)
        self._hilo.start()

    def _siguiente_numero(self) -> int:
        """Reserva el numero del proximo fragmento. Los escritores de una misma
        carpeta comparten la cuenta: al parar e iniciar seguido, el viejo todavia
        puede abrir un fragmento con lo que le quedo en la cola."""
        with _NUMEROS_CANDADO:
            nums = ([int(p.name.split(".")[0]) for p in self.base.iterdir()
                     if p.name.split(".")[0].isdigit()]
                    if self.base.is_dir() else [])
            n = max(max(nums, default=-1) + 1, _NUMEROS.get(self.base, 0))
            _NUMEROS[self.base] = n + 1
            return n

    # --- del lado del paso (no bloquea) -------------------------------------------
    def poner(self, lote: dict[str, np.ndarray], filas: int) -> bool:
        with self._candado:
            if self.error is not None:
                self._descartar("error", filas)
                return False
            if self._en_cola + filas > self.cola_max:
                self._descartar("cola", filas)
                return False
            self._en_cola += filas
        self._q.put(("lote", lote, filas))
        return True

    def rotar(self) -> None:
        self._q.put(("rotar", None, 0))

    def parar(self, esperar: float = 30.0) -> None:
        self._q.put(("parar", None, 0))
        self._hilo.join(esperar)

    def en_cola(self) -> int:
        return self._en_cola

    def descartar(self, motivo: str, n: int = 1) -> None:
        with self._candado:
            self._descartar(motivo, n)

    def _descartar(self, motivo: str, n: int) -> None:
        self._descartes[motivo] = self._descartes.get(motivo, 0) + n

    def tomar_cuentas(self) -> tuple[int, int, dict[str, int]]:
        """(filas, bytes, descartes) desde la ultima vez."""
        return self.tomar_todo()[:3]

    def tomar_todo(self) -> tuple[int, int, dict[str, int], int]:
        """(filas, bytes, descartes) desde la ultima vez y las filas en la cola, en
        el mismo instante (una fila pasa de la cola a ``filas`` o a un descarte
        bajo este candado: la cuenta de cierre no ve una fila dos veces)."""
        with self._candado:
            out = (self._filas, self._bytes, self._descartes, self._en_cola)
            self._filas = self._bytes = 0
            self._descartes = {}
        return out

    def vivo(self) -> bool:
        return self._hilo.is_alive()

    # --- hilo ----------------------------------------------------------------------
    def _hay_disco(self) -> bool:
        ahora = time.monotonic()
        if ahora - self._libre_t > 10.0:
            self._libre_t = ahora
            corrida.crear_carpeta(self.base)
            libre = shutil.disk_usage(self.base).free / 1e9
            self._libre_ok = libre >= self.min_libre_gb
            if not self._libre_ok:
                log.warning("[Q4 VIVO] captura: %.1f GB libres (< %.0f): se descarta",
                            libre, self.min_libre_gb)
        return self._libre_ok

    def _cerrar_frag(self) -> None:
        if self._frag is not None:
            final = self._frag.cerrar()
            log.info("[Q4 VIVO] captura: fragmento %s cerrado (%d filas)", final.name,
                     self._frag.filas)
            self._frag = None

    def _bucle(self) -> None:
        while True:
            try:
                tipo, lote, filas = self._q.get(timeout=1.0)
            except queue.Empty:
                tipo, lote, filas = "nada", None, 0
            # Una fila sale de la cola en el mismo paso (bajo el candado) en que se
            # cuenta como escrita o descartada: ``tomar_todo`` nunca la ve en los
            # dos lados ni en ninguno.
            en_cola = tipo == "lote"
            try:
                if tipo == "lote":
                    if not self._hay_disco():
                        with self._candado:
                            self._en_cola -= filas
                            en_cola = False
                            self._descartar("disco", filas)
                    else:
                        if self._frag is None:
                            self._frag = Fragmento(self.base,
                                                   self._siguiente_numero(),
                                                   self.formas)
                        b = self._frag.agregar(lote)
                        with self._candado:
                            self._en_cola -= filas
                            en_cola = False
                            self._filas += filas
                            self._bytes += b
                elif (tipo == "nada" and self._frag is not None
                      and time.monotonic() - self._frag.t_dia >= CABECERA_CADA):
                    self._frag.al_dia()
                if tipo in ("rotar", "parar") or (
                        self._frag is not None
                        and (self._frag.filas >= self.pasos
                             or time.monotonic() - self._frag.t0 >= self.segundos)):
                    self._cerrar_frag()
                if tipo == "parar":
                    return
            except Exception as e:  # noqa: BLE001 - nunca tumba el servidor
                log.error("[Q4 VIVO] captura: el escritor fallo (%s: %s); la captura "
                          "se descarta desde aca", type(e).__name__, e)
                with self._candado:
                    self.error = f"{type(e).__name__}: {e}"
                    if en_cola:
                        self._en_cola -= filas
                        self._descartar("error", filas)
                if tipo == "parar":
                    return


# --- copias de la placa al host ---------------------------------------------------


@dataclass
class _Ranura:
    clase: str
    host: dict[str, torch.Tensor]
    evento: object | None = None
    info: dict = field(default_factory=dict)
    n: dict[str, tuple[int, ...]] = field(default_factory=dict)
    ocupada: bool = False


class Copias:
    """Anillos de memoria fijada por clase de copia y una fila de espera comun (las
    copias se cosechan en el orden en que se lanzaron)."""

    def __init__(self, en_placa: bool) -> None:
        self.en_placa = en_placa
        self._anillos: dict[str, list[_Ranura]] = {}
        self._fila: deque[_Ranura] = deque()

    def anillo(self, clase: str, formas_: dict[str, tuple[tuple[int, ...],
                                                         torch.dtype]],
               ranuras: int) -> None:
        if clase in self._anillos:
            return
        self._anillos[clase] = [
            _Ranura(clase, {k: torch.empty(f, dtype=dt, pin_memory=self.en_placa)
                            for k, (f, dt) in formas_.items()})
            for _ in range(ranuras)]

    def tiene(self, clase: str) -> bool:
        return clase in self._anillos

    def pendientes(self, clase: str) -> int:
        """Pedidos (``len(info["req_ids"])``) de las copias de ``clase`` lanzadas y
        todavia sin cosechar."""
        return sum(len(r.info.get("req_ids", ())) for r in self._fila
                   if r.clase == clase)

    def lanzar(self, clase: str, fuentes: dict[str, torch.Tensor],
               info: dict) -> bool:
        """Copia cada fuente al rincon de su arreglo fijado (mismo dtype, cada
        dimension <= la del arreglo). False si no hay ranura libre o una fuente no
        entra."""
        libre = next((r for r in self._anillos[clase] if not r.ocupada), None)
        if libre is None:
            return False
        for k, t in fuentes.items():
            h = libre.host[k]
            if (t.dim() != h.dim() or t.dtype != h.dtype
                    or any(a > b for a, b in zip(t.shape, h.shape))):
                return False
        for k, t in fuentes.items():
            forma = tuple(t.shape)
            libre.host[k][tuple(slice(0, s) for s in forma)].copy_(
                t, non_blocking=self.en_placa)
            libre.n[k] = forma
        if self.en_placa:
            ev = torch.cuda.Event()
            ev.record()
            libre.evento = ev
        libre.info = info
        libre.ocupada = True
        self._fila.append(libre)
        return True

    def cosechar(self, procesar: Callable[[str, dict, dict], None]) -> None:
        """Procesa en orden las copias terminadas; para en la primera que no."""
        while self._fila:
            r = self._fila[0]
            if r.evento is not None and not r.evento.query():
                return
            self._fila.popleft()
            try:
                procesar(r.clase, {
                    k: v[tuple(slice(0, s) for s in r.n[k])].numpy()
                    for k, v in r.host.items() if k in r.n}, r.info)
            finally:
                r.ocupada, r.evento, r.info, r.n = False, None, {}, {}


# --- union de propuesta y verificacion ---------------------------------------------


class Union:
    """Propuestas esperando su verificacion, por id de pedido."""

    def __init__(self, descartar: Callable[[str, int], None]) -> None:
        self._esperando: dict[str, tuple[int, dict]] = {}
        self._descartar = descartar
        # recibidas = unidas + sin_verificacion + cortado + vencido + esperando
        self.cuentas = {"recibidas": 0, "unidas": 0, "sin_verificacion": 0,
                        "cortado": 0, "vencido": 0}

    def __len__(self) -> int:
        return len(self._esperando)

    def _tirar(self, motivo: str, n: int) -> None:
        self.cuentas[motivo] += n
        self._descartar(motivo, n)

    def propuesta(self, req_id: str, paso: int, fila: dict) -> None:
        self.cuentas["recibidas"] += 1
        if self._esperando.pop(req_id, None) is not None:
            self._tirar("sin_verificacion", 1)
        self._esperando[req_id] = (paso, fila)

    def verificar(self, req_id: str) -> dict | None:
        x = self._esperando.pop(req_id, None)
        if x is None:
            return None
        self.cuentas["unidas"] += 1
        return x[1]

    def cortar(self, req_id: str) -> None:
        if self._esperando.pop(req_id, None) is not None:
            self._tirar("cortado", 1)

    def vencer(self, paso: int) -> None:
        viejos = [k for k, (p, _) in self._esperando.items() if paso - p > VENCE]
        for k in viejos:
            del self._esperando[k]
        if viejos:
            self._tirar("vencido", len(viejos))

    def vaciar(self) -> None:
        if self._esperando:
            self._tirar("cortado", len(self._esperando))
        self._esperando.clear()


def fila_meta(prop: dict, n_prop: int, n_acept: int, n_emit: int) -> np.ndarray:
    m = np.zeros(1, dtype=meta(len(prop["borr"])))
    for k in ("t_ns", "paso", "pedido", "tramo", "grupo", "ranura", "alfa", "tau",
              "temp", "top_k", "top_p", "min_p", "rep", "frec", "pres"):
        m[k] = prop[k]
    m["n_prop"], m["n_acept"], m["n_emit"] = n_prop, n_acept, n_emit
    return m


def unir(prop: dict, n_prop: int, n_emit: int, emitidos: np.ndarray,
         obj_ids: np.ndarray, obj_logits: np.ndarray,
         rechazo: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Una fila del fragmento (cada arreglo con primera dimension 1).

    Args:
        prop: la propuesta (``h5``, ``cand``, ``unario``, ``pares``, ``punt``,
            ``borr`` [P] y los campos de ``meta(P)``).
        n_prop: borradores de esta propuesta que se verificaron.
        n_emit: tokens que emitio la verificacion (``num_sampled``).
        emitidos: ``[>= n_emit]`` los tokens emitidos.
        obj_ids, obj_logits: ``[n_prop + 1, 16]`` los 16 mayores logits de cada fila
            verificada.
        rechazo: de ``Vivo.rechazo``, las ``n_prop + 1`` filas verificadas de cada
            campo de ``RECHAZO`` que haya; lo que falta va en NaN (-1 los enteros).
    """
    n_acept = max(0, min(n_emit - 1, n_prop))
    nv = len(prop["borr"]) + 1
    emit = np.full((1, nv), -1, np.int32)
    emit[0, :n_emit] = emitidos[:n_emit]
    ids = np.full((1, nv, NK), -1, np.int32)
    lg = np.full((1, nv, NK), -np.inf, np.float32)
    k = min(obj_ids.shape[0], nv)
    ids[0, :k] = obj_ids[:k]
    lg[0, :k] = obj_logits[:k]
    p = nv - 1
    r = rechazo or {}
    out = {"obj_lse": np.full((1, nv), np.nan, np.float32),
           "obj_emit": np.full((1, nv), np.nan, np.float32),
           "obj_cand_lp": np.full((1, p, NK), np.nan, np.float32),
           **{c: np.full((1, p), np.nan, np.float32)
              for c in ("bor_lse", "rch_c", "rch_r", "rch_u")}}
    hasta = {"obj_lse": nv, "obj_emit": n_emit, "obj_cand_lp": n_prop,
             "bor_lse": n_prop, "rch_c": n_prop, "rch_r": n_prop, "rch_u": n_prop}
    for c, tope in hasta.items():
        if c in r:
            k = min(len(r[c]), tope, out[c].shape[1])
            out[c][0, :k] = r[c][:k]
    return {
        "meta": fila_meta(prop, n_prop, n_acept, n_emit),
        "h5": prop["h5"][None], "cand": prop["cand"][None],
        "unario": prop["unario"][None], "pares": prop["pares"][None],
        "punt": prop["punt"][None], "borr": prop["borr"][None],
        "pen_prompt": prop["pen_prompt"][None], "pen_cuenta": prop["pen_cuenta"][None],
        "minp_m": (np.asarray(prop["minp_m"], np.float32)[None] if "minp_m" in prop
                   else np.full((1, p), np.nan, np.float32)),
        "mem_prop": (np.asarray(prop["mem_prop"], np.int32)[None] if "mem_prop" in prop
                     else np.full((1, p), -1, np.int32)),
        "mem_tipo": (np.asarray(prop["mem_tipo"], np.uint8)[None] if "mem_tipo" in prop
                     else np.zeros((1, p), np.uint8)),
        "mem_beta": (np.asarray(prop["mem_beta"], np.float32)[None]
                     if "mem_beta" in prop else np.full((1, p), np.nan, np.float32)),
        "emit": emit, "obj_ids": ids, "obj_logits": lg, **out,
    }


def juntar(filas: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([f[k] for f in filas]) for k in filas[0]}
