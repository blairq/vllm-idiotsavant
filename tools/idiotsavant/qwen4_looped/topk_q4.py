# SPDX-License-Identifier: Apache-2.0
"""La selección de grupos del indexador QSA del Qwen4 que usa el servidor, para
transformers (entrenar y comparar con lo servido).

El servidor (candidata, DECISIONES 56) elige con ``topk_estable`` de
``vllm/models/qwen4_exp/nvidia/ops/qsa.py`` o con SK-95, que da lo mismo bit a bit: los
``k`` mayores entre los grupos visibles, empate por índice menor. transformers usa
``scores.topk``, que rompe los empates de otra forma (y distinto según la forma del
tensor); como el puntaje es una suma de ReLU, empata en 0.0, y entrenar con un
desempate y servir con otro es entrenar contra otro modelo. ``instalar`` pone esta
función en ``modeling_qwen4_moe.select_topk_indices`` (la que llama
``select_compression_indices``); el conjunto elegido es el del servidor (el orden no
importa: arma una máscara).

Sin dependencias de vLLM: va tal cual a Colab. ``test_entrenar_ajuste_q4_cpu.py`` la
compara con ``topk_estable`` del servidor y con la emulación de SK-95, empates
incluidos.
"""

from __future__ import annotations

import torch

# consultas del indexador desde el último ``reiniciar``: cuántas tuvieron más grupos
# visibles que presupuesto (eligen) y en cuántas de esas el último elegido empata con
# el primero que queda afuera (ahí es donde el desempate decide)
EMPATES = {"consultas": 0, "eligen": 0, "empatan": 0}


def topk_estable(scores: torch.Tensor, budget: int,
                 deterministic: bool = False) -> torch.Tensor:
    """Misma firma y salida que ``select_topk_indices`` de transformers (índices de los
    ``budget`` mayores, -1 donde el puntaje es -inf), con el desempate del servidor:
    sort estable descendente, gana el índice menor. ``deterministic`` no cambia nada."""
    k = min(budget, scores.shape[-1])
    with torch.no_grad():
        orden = scores.detach().sort(dim=-1, descending=True, stable=True)
        top, idx = orden.values[..., :k], orden.indices[..., :k]
        EMPATES["consultas"] += scores[..., 0].numel()
        if scores.shape[-1] > k:
            afuera = orden.values[..., k]
            elige = afuera > float("-inf")
            EMPATES["eligen"] += int(elige.sum())
            EMPATES["empatan"] += int((elige & (top[..., k - 1] == afuera)).sum())
    return idx.masked_fill(top == float("-inf"), -1)


def reiniciar() -> None:
    for c in EMPATES:
        EMPATES[c] = 0


def _modulo():
    from transformers.models.qwen4_moe import modeling_qwen4_moe

    return modeling_qwen4_moe


def instalar() -> str:
    """Pone ``topk_estable`` en transformers y devuelve el texto para la fila."""
    _modulo().select_topk_indices = topk_estable
    return descripcion()


def instalada() -> bool:
    return _modulo().select_topk_indices is topk_estable


def descripcion() -> str:
    f = _modulo().select_topk_indices
    if f is topk_estable:
        return ("topk_q4.topk_estable (sort estable, empate por índice menor: la del "
                "servidor, ops/qsa.py topk_estable y SK-95)")
    nombre = f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', f)}"
    return f"{nombre} (NO es la del servidor)"


def texto_empates() -> str:
    e = EMPATES
    frac = e["empatan"] / e["eligen"] if e["eligen"] else 0.0
    return (f"indexador {e['eligen']:,} de {e['consultas']:,} consultas eligen, "
            f"{e['empatan']:,} ({frac:.3%}) con empate en el corte")
