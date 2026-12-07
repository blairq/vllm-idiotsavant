"""Procesador de logits de vLLM V1 que fuerza la continuacion de un pedido.

Para ``pruebas_q4.py --kl-decode``: el pedido lleva ``vllm_xargs={"forzar": ids}`` y
en el paso t solo queda ``ids[t]`` (los demas a -inf), asi que el decode genera
exactamente la ventana. Los logprobs que devuelve el servidor son los crudos
(``logprobs_mode`` = raw_logprobs, el defecto): se toman antes de los procesadores y
son los del modelo, sin el forzado. Los pedidos sin "forzar" no se tocan.

    vllm serve ... --logits-processors forzar_q4:ForzarContinuacion

(con este directorio en PYTHONPATH; ``pruebas_q4.py`` lo pone).
"""

from __future__ import annotations

import torch

from vllm import SamplingParams
from vllm.v1.sample.logits_processor import (
    BatchUpdate,
    LogitsProcessor,
    MoveDirectionality,
)

CLAVE = "forzar"


class ForzarContinuacion(LogitsProcessor):
    @classmethod
    def validate_params(cls, sampling_params: SamplingParams):
        ids = (sampling_params.extra_args or {}).get(CLAVE)
        if ids is None:
            return
        if not isinstance(ids, list) or not all(isinstance(t, int) for t in ids):
            raise ValueError(f"{CLAVE}: una lista de ids enteros")

    def __init__(self, vllm_config, device: torch.device, is_pin_memory: bool):
        # fila del lote -> (ids a forzar, lista viva de los ids ya generados)
        self.filas: dict[int, tuple[list[int], list[int]]] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        if batch_update is None:
            return
        for i in batch_update.removed:
            self.filas.pop(i, None)
        for i, params, _prompt, salida in batch_update.added:
            ids = (params.extra_args or {}).get(CLAVE) if params else None
            if ids:
                self.filas[i] = ([int(t) for t in ids], salida)
            else:
                self.filas.pop(i, None)
        for a, b, sentido in batch_update.moved:
            fa, fb = self.filas.pop(a, None), self.filas.pop(b, None)
            if fa is not None:
                self.filas[b] = fa
            if sentido == MoveDirectionality.SWAP and fb is not None:
                self.filas[a] = fb

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        for i, (ids, salida) in self.filas.items():
            t = len(salida)
            if t < len(ids):
                logits[i] = float("-inf")
                logits[i, ids[t]] = 0.0
        return logits
