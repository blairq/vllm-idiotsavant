# SPDX-License-Identifier: Apache-2.0
"""Arbol reducido del borrador del Qwen4 (``VLLM_Q4_ARBOL``, desactivada por defecto).

Las mismas 8 filas de la cadena (ancla + 7): una cadena principal y hojas sin hijos al
final de las filas, cada hoja colgada de un nodo de la cadena (o del ancla) y nunca en
una posicion que cierre un grupo de 4 de QSA. Este modulo guarda, por placa, lo que
leen los kernels de arbol (copias con numero nuevo de los que sirven la cadena):

- SK-97 (= SK-71): ``padre`` [pedidos, 8] (fila local del padre, -1 la raiz) y
  ``camino`` [pedidos, 8] (filas del camino aceptado del paso anterior, sin la raiz);
- SK-98 (= SK-59) y SK-99 (= SK-90): ``salto`` [filas del lote] (fila - padre; 1 = la
  anterior) y, SK-98, ``ventana`` [pedidos, 9] relativa a nacc - 1.

Con la opcion los kernels de arbol reciben SIEMPRE estos buffers (direccion fija, aptos
para grafos CUDA); su contenido por defecto es la cadena, que da los mismos bits que los
kernels de siempre con NULL en cualquier lote. El armado del paso solo escribe el
contenido. Sin la opcion no se reservan ni se cargan las copias.
"""

from __future__ import annotations

import os

import torch

T = 8  # filas por pedido: ancla + 7 nodos
VEN = 9  # ventana de la conv corta de la PLE
RATIO = 4  # filas por grupo de la cache comprimida de QSA


# leida una vez al importar: apagada no hay costo por paso (ni lectura del entorno)
ACTIVO = os.environ.get("VLLM_Q4_ARBOL", "0") == "1"


def activo() -> bool:
    return ACTIVO


class _Placa:
    def __init__(self, pedidos: int, filas: int, dev: torch.device) -> None:
        i32 = dict(dtype=torch.int32, device=dev)
        self.padre = torch.arange(-1, T - 1, **i32).repeat(pedidos, 1).contiguous()
        # el kernel lee las primeras nacc - 1: 1, 2, ..., 7 es la cadena
        self.camino = torch.arange(1, T + 1, **i32).repeat(pedidos, 1).contiguous()
        self.salto = torch.ones(filas, **i32)
        self.ventana = torch.arange(VEN, **i32).repeat(pedidos, 1).contiguous()
        self.camino_cadena = torch.arange(1, T + 1, **i32)
        self.ventana_cadena = torch.arange(VEN, **i32)
        # QSA: fila - profundidad de cada fila del lote (0 en la cadena; > 0 en una
        # hoja) y la ranura logica propia de cada fila (la posicion por fila que arma
        # el metadato de QSA antes de restarle ``retro``)
        self.retro = torch.zeros(filas, dtype=torch.int64, device=dev)
        self.propio = torch.zeros(filas, dtype=torch.int64, device=dev)
        # ranuras del anillo de claves crudas del paso, por grupo de capas (las arma
        # el metadato de QSA); la compactacion copia ahi la entrada de la hoja
        # aceptada a la de su profundidad
        self.anillos: dict[str, tuple[list[str], torch.Tensor]] = {}


_placas: dict[int, _Placa] = {}


def reservar(pedidos: int, dev: torch.device, filas: int) -> _Placa | None:
    """Los buffers de la placa para ``pedidos`` pedidos y ``filas`` filas por lote;
    None sin la opcion."""
    if not activo():
        return None
    i = torch.device(dev).index or 0
    if i not in _placas:
        _placas[i] = _Placa(pedidos, filas, torch.device(dev))
        from vllm.idiotsavant import qsa_arbol_q4

        qsa_arbol_q4.calentar(torch.device(dev))
    return _placas[i]


def placa(dev: torch.device) -> _Placa | None:
    """Los buffers ya reservados de la placa (por la carga de SK-97); None sin la
    opcion. Con la opcion y sin reservar es error: el arbol pide SK-71/SK-97."""
    if not activo():
        return None
    p = _placas.get(torch.device(dev).index or 0)
    if p is None:
        raise RuntimeError("VLLM_Q4_ARBOL=1 pide VLLM_Q4_GDN_SK71=1 (SK-97 reserva "
                           "los buffers del arbol)")
    return p


def ajustar_qsa(dev: torch.device, logical: torch.Tensor,
                slots: torch.Tensor | None, posiciones: bool,
                capas: list[str] | None = None) -> None:
    """Despues de armar el metadato de una cache lateral de QSA (posicion logica por
    fila: base + fila): guarda esa posicion como la ranura propia de cada fila.

    - Con ``posiciones`` (la cache comprimida, que da las ``query_positions`` de la
      seleccion): deja en ``logical`` base + profundidad y pone -1 en las ranuras de
      las hojas (una hoja no cierra grupo).
    - Sin ``posiciones`` y con ``slots`` (el anillo de claves crudas): ``logical`` y
      las ranuras quedan por fila, porque el preindexador fusionado y el compresor
      sacan de ahi el tramo del paso (la ultima fila del pedido). Una hoja escribe su
      clave en la ranura de su fila (base + fila: despues del final de la cadena,
      dentro de lo que una cadena de 8 ya escribe; ningun grupo que cierre en el paso
      la lee) y, si se acepta, la compactacion la copia a la de su profundidad. Las
      ranuras se guardan por grupo de ``capas`` para eso.

    Con ``retro`` en cero (la cadena) no cambia nada."""
    a = placa(dev)
    n = logical.shape[0]
    a.propio[:n].copy_(logical)
    r = a.retro[:n]
    if posiciones:
        logical.sub_(r)
        if slots is not None:
            slots.masked_fill_(r > 0, -1)
    elif slots is not None and capas:
        a.anillos[capas[0]] = (list(capas), slots)


def propio_qsa(dev: torch.device, n: int) -> torch.Tensor | None:
    """La ranura logica propia de las ``n`` filas para la expansion de QSA del arbol;
    None sin la opcion (la expansion de siempre)."""
    a = placa(dev)
    return None if a is None else a.propio[:n]


def forma(base: int, hojas: list[int], filas: int = T,
          ratio: int = RATIO) -> list[int]:
    """Padres del arbol reducido de un pedido: la cadena 0..filas - len(hojas) - 1 y
    una hoja por cada nodo de ``hojas`` (en orden de prioridad), al final de las filas.
    ``base`` es la posicion de la fila 0 (el ancla). Se descarta la hoja que colgaria
    de un nodo fuera de la cadena o cuya posicion (base + profundidad) cerraria un
    grupo de ``ratio`` de QSA; las filas que quedan libres alargan la cadena."""
    elegidas: list[int] = []
    for d in hojas:
        c = filas - len(elegidas) - 1  # largo de la cadena si se agrega esta hoja
        # todas las hojas (las ya elegidas tambien) cuelgan de la cadena acortada y
        # no de su ultimo nodo (eso seria alargar la cadena)
        if (d >= 0 and (base + d + 2) % ratio
                and all(x < c - 1 for x in [*elegidas, d])):
            elegidas.append(d)
    c = filas - len(elegidas)
    return list(range(-1, c - 1)) + elegidas


def profundidades(padre: list[int]) -> list[int]:
    prof = [0] * len(padre)
    for f, p in enumerate(padre):
        prof[f] = 0 if p < 0 else prof[p] + 1
    return prof


# Forma elegida en la placa (``VLLM_Q4_ARBOL_FORMA``, etapa B): las formas fijas entre
# las que elige SK-101 por pedido y por paso; la 0 es la cadena.
FORMAS = ((), (0,), (1,), (2,), (3,), (0, 1), (0, 2), (1, 2))
NB = 20  # tramos de probabilidad de la calibracion (0,05 cada uno)


def padres_forma(hojas: tuple[int, ...], filas: int = T) -> list[int]:
    """Padres de una forma fija: la cadena acortada y las hojas al final, sin ajustar
    a la base (SK-101 no elige una forma con hoja en cierre de grupo)."""
    c = filas - len(hojas)
    if any(d < 0 or d >= c - 1 for d in hojas):
        raise ValueError(f"forma {hojas}: hoja fuera de la cadena de {c} filas")
    return list(range(-1, c - 1)) + list(hojas)


def tablas_formas(dev: torch.device) -> dict[str, torch.Tensor]:
    """Por forma: ``padre`` y ``salto`` int32 [S, T], ``retro`` int64 [S, T] y
    ``hojas`` int32 [S, 2] (nodo de cada hoja, -1 sin hoja)."""
    padre, salto, retro, hojas = [], [], [], []
    for h in FORMAS:
        p = padres_forma(h)
        prof = profundidades(p)
        padre.append(p)
        salto.append([f - p[f] for f in range(T)])
        retro.append([f - prof[f] for f in range(T)])
        hojas.append((list(h) + [-1, -1])[:2])
    i32 = dict(dtype=torch.int32, device=dev)
    return dict(padre=torch.tensor(padre, **i32), salto=torch.tensor(salto, **i32),
                retro=torch.tensor(retro, dtype=torch.int64, device=dev),
                hojas=torch.tensor(hojas, **i32))


def valor_forma(f: list[float], g: list[float], hojas: tuple[int, ...],
                filas: int = T) -> float:
    """Aceptados esperados de una forma (sin el bono). ``f[s]``: aceptacion del nodo
    s + 1 de la cadena dado que se llego a su padre; ``g[s]``: aceptacion de una hoja
    colgada del nodo s dado que se llego a s y el nodo s + 1 fallo. Referencia de
    SK-101 (mismo orden de sumas)."""
    c = filas - len(hojas)
    llegar = [1.0]
    for s in range(filas - 1):
        llegar.append(llegar[-1] * f[s])
    v = 0.0
    for i in range(1, c):
        v += llegar[i]
    for j in hojas:
        v += llegar[j] * (1.0 - f[j]) * g[j]
    return v
