# SPDX-License-Identifier: Apache-2.0
"""Los logprobs de salida de un paso en arbol salen de la fila que genero cada token.

vLLM supone que los borradores son una cadena: el token aceptado ``i`` de un pedido lo
genero su fila ``i``. En arbol lo genero la fila del nodo anterior del camino, y el
ultimo token (el bono), la del ultimo nodo aceptado.

Los logits no se copian: los puntajes se calculan en la fila de cada nodo, y despues se
reordenan solo los resultados, que tienen unas pocas columnas.
"""

from __future__ import annotations

import torch


def filas_que_generaron(
    num_logits: int, num_reqs: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(destino, orden)`` ``[num_logits]``, o None si estas filas no son de un arbol.

    ``destino[r * T + i]`` es la fila que genero el token ``i`` del pedido ``r``, o
    ``num_logits`` (un descarte) si ese token no existe. ``orden`` es lo mismo, pero ahi
    deja la fila como estaba. Va justo despues de aceptar, que es lo que deja el camino
    de estas filas.
    """
    from vllm.idiotsavant.arbol_runner import E

    camino = E.camino
    if not E.uniforme or camino is None:
        return None
    T = E.T
    if num_logits != num_reqs * T or camino.shape[0] != num_reqs:
        return None
    propia = torch.arange(num_logits, device=camino.device).view(num_reqs, T)
    ancla = propia[:, :1]
    genero = torch.cat([ancla, ancla + camino.clamp(min=0)], dim=1)
    existe = torch.cat([torch.ones_like(ancla, dtype=torch.bool), camino >= 0], dim=1)
    destino = torch.where(existe, genero, propia.new_full((), num_logits))
    return destino.reshape(-1), torch.where(existe, genero, propia).reshape(-1)


def a_su_fila(tokens: torch.Tensor, destino: torch.Tensor) -> torch.Tensor:
    """Cada token en la fila que lo genero. Las filas que no generaron ninguno, en 0."""
    n = tokens.shape[0]
    return tokens.new_zeros(n + 1).scatter_(0, destino, tokens)[:n].contiguous()
