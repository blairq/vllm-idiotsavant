# SPDX-License-Identifier: Apache-2.0
"""El GDN del Qwen4: ``QwenGatedDeltaNetAttention`` sin el kernel CUDA fundido de la
verificacion MTP.

Ese kernel de este build se separa del camino Triton en el Qwen4 (el texto greedy se
va con 2 borradores y entra en lazos con 3 o mas); el decode de un token sigue con el
kernel fundido. Va en una subclase y no en qwen_gdn_linear_attn.py: ese archivo lo
traza el 27B y su contenido entra en la huella de la compilacion (DECISIONES fila 35).
"""

from __future__ import annotations

from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)


class Qwen4GDN(QwenGatedDeltaNetAttention):
    def _can_use_fused_gdn_mtp_decode(self, attn_metadata) -> bool:
        return False
