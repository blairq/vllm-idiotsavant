# SPDX-License-Identifier: Apache-2.0
"""Tramo de cada pedido: 0 pensamiento, 1 respuesta, 2 herramienta.

* Estado inicial (al entrar el pedido, en el host): se recorren los ids del prompt
  desde el final; si el ultimo de {``<think>``, ``</think>``} es ``<think>``,
  pensamiento; si no (o no hay ninguno), respuesta. Si el pedido vuelve despues de un
  desalojo, sus ids traen tambien lo ya generado: sobre eso corren las transiciones.
* Transiciones sobre los tokens aceptados de cada paso (los ``num_sampled`` primeros
  de la fila), en orden: ``</think>`` -> respuesta; ``<tool_call>`` -> herramienta;
  ``</tool_call>`` -> respuesta; ``<think>`` -> pensamiento. Gana la ultima.
* El tramo de un paso es el de su primera posicion: el valor del tensor cuando se
  propone.

``actualizar`` corre en la placa, fuera de los grafos, con operaciones de torch sin
sincronizar; da lo mismo en los dos rangos porque los dos ven los mismos tokens
muestreados. ``transicion`` es la misma regla en el host (la usan el estado inicial y
la prueba).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

from vllm.idiotsavant.vivo.opciones import (
    ABRE_HERRAMIENTA,
    ABRE_PENSAR,
    CIERRA_HERRAMIENTA,
    CIERRA_PENSAR,
    HERRAMIENTA,
    PENSAMIENTO,
    RESPUESTA,
)

# token -> tramo al que lleva
DESTINO = {
    CIERRA_PENSAR: RESPUESTA,
    ABRE_HERRAMIENTA: HERRAMIENTA,
    CIERRA_HERRAMIENTA: RESPUESTA,
    ABRE_PENSAR: PENSAMIENTO,
}


def inicial(prompt_ids: Sequence[int]) -> int:
    for t in reversed(prompt_ids):
        if t == ABRE_PENSAR:
            return PENSAMIENTO
        if t == CIERRA_PENSAR:
            return RESPUESTA
    return RESPUESTA


def transicion(tramo: int, aceptados: Iterable[int]) -> int:
    for t in aceptados:
        tramo = DESTINO.get(int(t), tramo)
    return tramo


def al_entrar(ids: Sequence[int], prompt_len: int) -> int:
    """El estado de un pedido que entra con ``ids`` (prompt y, si vuelve de un
    desalojo, lo generado): la regla del prompt y las transiciones del resto."""
    return transicion(inicial(ids[:prompt_len]), ids[prompt_len:])


def actualizar(tramo_req: torch.Tensor, idx_mapping: torch.Tensor,
               muestreados: torch.Tensor, num_muestreados: torch.Tensor) -> None:
    """``tramo_req[idx] <- transicion(tramo_req[idx], muestreados[i, :n_i])`` para
    cada fila ``i`` del lote, sin sincronizar.

    Args:
        tramo_req: ``[max_num_reqs]`` int32, por ranura de pedido.
        idx_mapping: ``[num_reqs]`` ranura de cada fila (las negativas se saltan).
        muestreados: ``[num_reqs, C]`` tokens muestreados (relleno donde no vale).
        num_muestreados: ``[num_reqs]`` cuantos valen de cada fila.
    """
    n = idx_mapping.shape[0]
    if n == 0:
        return
    tok = muestreados[:n].to(torch.int64)
    cols = tok.shape[1]
    pos = torch.arange(cols, device=tok.device)
    vale = pos[None, :] < num_muestreados[:n, None].to(torch.int64)
    destino = torch.full_like(tok, -1)
    for token, t in DESTINO.items():
        destino = torch.where(tok == token, t, destino)
    destino = torch.where(vale, destino, -1)
    hay = destino >= 0
    # la ultima posicion con transicion: argmax de (pos + 1) donde hay, 0 si no
    ultima = torch.argmax(torch.where(hay, pos[None, :] + 1, 0), dim=1)
    nuevo_si_hay = destino.gather(1, ultima[:, None]).squeeze(1)
    alguno = hay.any(dim=1)
    idx = idx_mapping[:n].to(torch.int64)
    # Las filas sin pedido (ranura negativa) van a la ultima ranura, que es de
    # descarte (``tramo_req`` tiene ``max_num_reqs + 1``): sin sincronizar para
    # filtrarlas y sin pisar una ranura real.
    destino_idx = torch.where(idx >= 0, idx, tramo_req.shape[0] - 1)
    viejo = tramo_req[destino_idx]
    nuevo = torch.where(alguno, nuevo_si_hay.to(tramo_req.dtype), viejo)
    tramo_req.index_put_((destino_idx,), nuevo)
