# SPDX-License-Identifier: Apache-2.0
"""Arbol reducido del borrador del Qwen4 (``VLLM_Q4_ARBOL``, desactivada por defecto).

Las mismas 8 filas de la cadena (ancla + 7): una cadena principal y hojas sin hijos al
final de las filas, cada hoja colgada de un nodo de la cadena (o del ancla) y nunca en
una posicion que cierre un grupo de 4 de QSA. Este modulo guarda, por placa, los padres
y el camino aceptado del paso anterior que leen los kernels de arbol (copias con numero
nuevo; SK-97 = SK-71: ``padre`` [pedidos, 8] y ``camino`` [pedidos, 8]). Los escribe el
armado del paso. Sin la opcion no se reservan ni se cargan esas copias: la cadena sigue
por los kernels de hoy con NULL (mismos bits).
"""

from __future__ import annotations

import os

import torch

T = 8  # filas por pedido: ancla + 7 nodos


def activo() -> bool:
    return os.environ.get("VLLM_Q4_ARBOL", "0") == "1"


class _Placa:
    def __init__(self, pedidos: int, dev: torch.device) -> None:
        # padre local de cada fila (-1 la raiz); por defecto la cadena
        self.padre = torch.arange(-1, T - 1, dtype=torch.int32, device=dev).repeat(
            pedidos, 1).contiguous()
        # filas del camino aceptado del paso anterior (sin la raiz); por defecto la
        # cadena: 1, 2, ..., 7 (el kernel lee las primeras nacc - 1)
        self.camino = torch.cat([torch.arange(1, T, dtype=torch.int32),
                                 torch.zeros(1, dtype=torch.int32)]).to(dev).repeat(
            pedidos, 1).contiguous()
        # SK-98 (= SK-59): padre local de cada fila del lote [pedidos * 8] y las 9
        # columnas de la ventana del camino aceptado [pedidos, 9]. Solo se pasan con
        # ``lleno`` (los escribio el armado del paso); si no, NULL: la cadena.
        self.padre_fila = self.padre.view(-1)
        self.ventana = torch.zeros(pedidos, 9, dtype=torch.int32, device=dev)
        self.lleno = False


_placas: dict[int, _Placa] = {}


def reservar(pedidos: int, dev: torch.device) -> _Placa | None:
    """Los buffers de la placa (direccion fija, aptos para grafos); None sin la
    opcion."""
    if not activo():
        return None
    i = torch.device(dev).index or 0
    if i not in _placas:
        _placas[i] = _Placa(pedidos, torch.device(dev))
    return _placas[i]


def placa(dev: torch.device) -> _Placa | None:
    """Los buffers ya reservados de la placa (por la carga de SK-97); None sin la
    opcion. Con la opcion y sin reservar es error: el arbol pide SK-71/SK-97."""
    if not activo():
        return None
    p = _placas.get(torch.device(dev).index or 0)
    if p is None:
        raise RuntimeError("VLLM_Q4_ARBOL=1 pide VLLM_Q4_GDN_SK71=1 (SK-97 reserva "
                           "los padres y el camino del arbol)")
    return p
