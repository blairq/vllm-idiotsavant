# SPDX-License-Identifier: Apache-2.0
"""``bad_words`` en un paso en arbol: el prefijo de cada nodo es su camino.

``_bad_words_kernel`` lee los tokens anteriores de la fila, que en arbol pueden ser de
otra rama. Aca cada fila recibe los tokens de su camino y su profundidad.
"""

from __future__ import annotations

import torch


def caminos(
    input_ids: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    num_reqs: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """``(tokens, lugar, largo)``. En arbol: los caminos ``[R * T, T]``, la profundidad
    y ``T``. Si no, lo mismo que llego y 0.

    Los bits son los de ``arbol_borrador.bits_ancestros`` (el nodo ``j`` es el bit
    ``j - 1``). El padre va siempre antes que sus hijos: los indices de una rama, en
    orden, son su camino. Despues de la profundidad quedan ceros.
    """
    from vllm.idiotsavant.arbol_runner import E

    T = E.T
    if not E.uniforme or input_ids.shape[0] != num_reqs * T:
        return input_ids, expanded_local_pos, 0
    bits = E.bits_v[expanded_idx_mapping[::T].long()].long()
    nodo = torch.arange(1, T, device=bits.device)
    en_rama = torch.ones((num_reqs, T, T), dtype=torch.bool, device=bits.device)
    en_rama[:, :, 1:] = ((bits[:, :, None] >> (nodo - 1)) & 1).bool()
    lugar = en_rama.long().cumsum(-1) - 1
    # la columna T es un descarte: ahi van los que no son de la rama
    lugar = torch.where(en_rama, lugar, lugar.new_full((), T))
    tokens = input_ids.view(num_reqs, 1, T).expand(num_reqs, T, T)
    out = input_ids.new_zeros((num_reqs, T, T + 1)).scatter_(2, lugar, tokens)
    hondo = (en_rama.sum(-1) - 1).reshape(-1).to(expanded_local_pos.dtype)
    # el kernel lee la fila i desde i * T: sin contiguous() el paso seria T + 1
    return out[:, :, :T].contiguous(), hondo, T
