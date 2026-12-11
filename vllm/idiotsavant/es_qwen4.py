# SPDX-License-Identifier: Apache-2.0
"""¿El modelo servido es el Qwen4? Y los enganches de una línea que los archivos
compartidos con el 27B llaman: con el 27B devuelven exactamente lo de antes."""
from __future__ import annotations

from typing import Any

# P66 con el Qwen4: grafos de verificación hasta max_num_seqs pedidos (tope 16).
P66_TOPE_Q4 = 16


def es_qwen4(model_config: Any) -> bool:
    """True si alguna arquitectura de ``model_config`` es ``Qwen4*``."""
    archs = getattr(model_config, "architectures", None) or ()
    return any(str(a).startswith("Qwen4") for a in archs)


def p66_pedidos(vllm_config: Any, n: int) -> int:
    """Pedidos con grafo de verificación (P66, ``config/vllm.py``).

    Con el 27B devuelve ``n`` (4); con el Qwen4, ``max_num_seqs`` entre 4 y 16.
    """
    if not es_qwen4(getattr(vllm_config, "model_config", None)):
        return n
    seqs = int(vllm_config.scheduler_config.max_num_seqs)
    return max(n, min(seqs, P66_TOPE_Q4))


def validar_spec_decode(params: Any, model_config: Any,
                        speculative_config: Any) -> None:
    """``SamplingParams._validate_spec_decode`` (PN147). Con el 27B, la misma
    llamada. Con el Qwen4 se conserva ``min_p``: su muestreo de rechazo V2 y
    ``borrador_muestreo_q4`` lo aplican; ``logit_bias`` se anula igual."""
    if not es_qwen4(model_config):
        params._validate_spec_decode(speculative_config)
        return
    min_p = params.min_p
    params._validate_spec_decode(speculative_config)
    params.min_p = min_p
