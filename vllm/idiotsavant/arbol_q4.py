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


def activo() -> bool:
    return os.environ.get("VLLM_Q4_ARBOL", "0") == "1"


class _Placa:
    def __init__(self, pedidos: int, filas: int, dev: torch.device) -> None:
        i32 = dict(dtype=torch.int32, device=dev)
        self.padre = torch.arange(-1, T - 1, **i32).repeat(pedidos, 1).contiguous()
        # el kernel lee las primeras nacc - 1: 1, 2, ..., 7 es la cadena
        self.camino = torch.arange(1, T + 1, **i32).repeat(pedidos, 1).contiguous()
        self.salto = torch.ones(filas, **i32)
        self.ventana = torch.arange(VEN, **i32).repeat(pedidos, 1).contiguous()


_placas: dict[int, _Placa] = {}


def reservar(pedidos: int, dev: torch.device, filas: int) -> _Placa | None:
    """Los buffers de la placa para ``pedidos`` pedidos y ``filas`` filas por lote;
    None sin la opcion."""
    if not activo():
        return None
    i = torch.device(dev).index or 0
    if i not in _placas:
        _placas[i] = _Placa(pedidos, filas, torch.device(dev))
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
