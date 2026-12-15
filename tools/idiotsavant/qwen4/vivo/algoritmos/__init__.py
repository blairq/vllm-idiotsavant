"""Algoritmos del borrador vivo: una interfaz unica para el reproductor (sin placa) y
el controlador en vivo.

    alg = crear("vigia", config, entorno)
    ordenes = alg.paso(ventana, estado)   # list[Orden]

* ``ventana``: los pasos nuevos desde la ultima llamada (``Ventana``), con la
  aceptacion por fila bajo el estado que tenia el servidor (en vivo, el ``n_acept``
  registrado; en ``--simular``, la reproducida bajo el estado simulado) y el alfa
  con el que corrio cada fila.
* ``estado``: ``vivo.estado.Estado`` (lo de ``GET /vivo/estado`` mas lo publicado por
  ``/vivo/externo``). No se modifica: el que llama aplica las ordenes.
* cada ``Orden`` es la ruta y el cuerpo de ``/vivo/temperatura``, ``/vivo/ranura``,
  ``/vivo/alfa`` o ``/vivo/externo`` (seccion 2 de BORRADOR_VIVO.md), con ``motivo``.

Parametros: ``vivo/algoritmos.toml`` (valores por defecto conservadores), una seccion
por algoritmo; ``--config OTRO.toml`` los pisa.
"""

from __future__ import annotations

import hashlib
import pathlib
import tomllib
from dataclasses import dataclass, field

import numpy as np

from vivo import leer

CONFIG = pathlib.Path(__file__).resolve().parents[1] / "algoritmos.toml"


@dataclass
class Ventana:
    t0: float
    t1: float
    lote: leer.Lote
    acept: np.ndarray            # [N] aceptados por fila (real o reproducido)
    alfa: np.ndarray             # [N] alfa con que corrio cada fila
    anclas: np.ndarray | None = None  # [N] (ver cabeza.anclas), -1 si no se sabe

    def __len__(self) -> int:
        return len(self.lote)


@dataclass
class Entorno:
    """Lo que un algoritmo necesita de afuera."""

    salida: pathlib.Path              # donde van las capas: <salida>/capas/<tramo>/
    cabeza_fn: object = None          # callable -> vivo.cabeza.Cabeza (perezoso)
    semilla: int = 0
    tau_orden: str = "despues"
    vocab: str = "reducido"
    # estimador de los aceptados de una variante: "texto" (el juez del texto
    # emitido, principal), "importancia", "truncar" (cota baja) o "reusar"
    cota: str = "texto"
    _cabeza: object = field(default=None, repr=False)

    def cabeza(self):
        if self._cabeza is None:
            if self.cabeza_fn is None:
                raise RuntimeError("este algoritmo pide la cabeza del borrador")
            self._cabeza = self.cabeza_fn()
        return self._cabeza


class Algoritmo:
    nombre = "base"
    necesita_h5 = False

    def __init__(self, config: dict, entorno: Entorno) -> None:
        self.cfg = config
        self.entorno = entorno

    def paso(self, ventana: Ventana, estado) -> list:
        raise NotImplementedError


class Historia:
    """Las ventanas de los ultimos ``segundos`` (y hasta ``max_filas`` filas)."""

    def __init__(self, segundos: float, max_filas: int = 200_000) -> None:
        self.segundos, self.max_filas = segundos, max_filas
        self.ventanas: list[Ventana] = []

    def agregar(self, v: Ventana) -> None:
        if len(v):
            self.ventanas.append(v)
        corte = v.t1 - self.segundos
        self.ventanas = [x for x in self.ventanas if x.t1 > corte]
        while (len(self.ventanas) > 1
               and sum(len(x) for x in self.ventanas) > self.max_filas):
            self.ventanas.pop(0)

    def junta(self) -> Ventana | None:
        if not self.ventanas:
            return None
        vs = self.ventanas
        if len(vs) == 1:  # sin copiar (una sola ventana: fuera de linea)
            return vs[0]
        an = None
        if all(x.anclas is not None for x in vs):
            an = np.concatenate([x.anclas for x in vs])
        return Ventana(vs[0].t0, vs[-1].t1, leer.Lote.juntar([x.lote for x in vs]),
                       np.concatenate([x.acept for x in vs]),
                       np.concatenate([x.alfa for x in vs]), an)

    def filas(self) -> int:
        return sum(len(x) for x in self.ventanas)


def leer_config(ruta=None) -> dict:
    cfg = tomllib.loads(CONFIG.read_text())
    if ruta:
        otro = tomllib.loads(pathlib.Path(ruta).read_text())
        for k, v in otro.items():
            if isinstance(v, dict):
                cfg.setdefault(k, {}).update(v)
            else:
                cfg[k] = v
    return cfg


def apartado(pedidos: np.ndarray, por_ciento: float, sal: str = "") -> np.ndarray:
    """Pedidos apartados (nunca se entrena con ellos): por el hash del indice local
    del pedido (con ``sal``, otro reparto independiente: la validacion interna). El
    pedido -1 (sin indice) nunca es apartado ni se entrena."""
    out = np.zeros(len(pedidos), bool)
    cache: dict[int, bool] = {}
    for i, p in enumerate(np.asarray(pedidos, np.int64)):
        p = int(p)
        if p not in cache:
            h = hashlib.blake2b((sal + str(p)).encode(), digest_size=8).digest()
            cache[p] = (int.from_bytes(h, "little") % 10000) < por_ciento * 100
        out[i] = cache[p]
    return out


def crear(nombre: str, cfg: dict, entorno: Entorno) -> Algoritmo:
    from vivo.algoritmos import adaptador_rapido, freno, tau_rejilla, vigia

    clases = {"tau_rejilla": tau_rejilla.TauRejilla,
              "adaptador_rapido": adaptador_rapido.AdaptadorRapido,
              "vigia": vigia.Vigia, "freno": freno.Freno}
    if nombre not in clases:
        raise SystemExit(f"algoritmo {nombre}: hay {', '.join(clases)}")
    return clases[nombre](cfg.get(nombre, {}), entorno)


NOMBRES = ("tau_rejilla", "adaptador_rapido", "vigia")
# freno: alfa 1 desde la identidad sin escalera (en lugar del vigia)
TODOS = (*NOMBRES, "freno")
