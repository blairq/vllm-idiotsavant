# SPDX-License-Identifier: Apache-2.0
"""``min_tokens`` en un paso en arbol: cuantos tokens hay hasta cada nodo.

``_bias_kernel`` cuenta con las posiciones del lote, que son la base mas el **indice**
del nodo. Los tokens que hay antes dependen de su **profundidad**. Esto es solo para
contar: ni las posiciones del lote ni las que siembran el ruido cambian.
"""

from __future__ import annotations

import torch


def posiciones_para_contar(
    pos: torch.Tensor, idx_mapping: torch.Tensor
) -> torch.Tensor:
    """Base mas profundidad si estas filas son de un arbol; si no, ``pos``."""
    from vllm.idiotsavant.arbol_runner import E

    if not E.uniforme or pos.shape[0] != idx_mapping.shape[0] * E.T:
        return pos
    # delta: profundidad - indice, por slot
    return pos + E.delta_v[idx_mapping.long()].reshape(-1).to(pos.dtype)
