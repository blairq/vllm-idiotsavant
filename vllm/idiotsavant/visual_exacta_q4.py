# SPDX-License-Identifier: Apache-2.0
"""Qwen4: la torre visual suma entre placas siempre con el all-reduce exacto.

``RowParallelLinear`` (compartido con el 27B) manda los parciales por PN120
(``ar_int8``) cuando esta prendido. La torre visual del Qwen4 no: va en full
precision (sin int8 en el ViT y sin recompilar por resolucion). En vez de
marcar la clase compartida, el Qwen4 cambia la clase de las
``RowParallelLinear`` de su torre a ``RowParallelLinearExacta``.
"""
from __future__ import annotations

from torch import nn

from vllm.distributed import (
    split_tensor_along_last_dim,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import RowParallelLinear


class RowParallelLinearExacta(RowParallelLinear):
    """``RowParallelLinear`` que suma con ``tensor_model_parallel_all_reduce``."""

    def forward(self, input_):
        if self.input_is_parallel:
            input_parallel = input_
        else:
            split_input = split_tensor_along_last_dim(
                input_, num_partitions=self.tp_size)
            input_parallel = split_input[self.tp_rank].contiguous()
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        output_parallel = self.quant_method.apply(self, input_parallel, bias_)
        if self.reduce_results and self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output_parallel)
        else:
            output = output_parallel
        if not self.return_bias:
            return output
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


def exactas(torre: nn.Module) -> int:
    """Pasa las ``RowParallelLinear`` de ``torre`` a ``RowParallelLinearExacta``.

    Returns:
        Cuantas cambio.
    """
    n = 0
    for m in torre.modules():
        if type(m) is RowParallelLinear:
            m.__class__ = RowParallelLinearExacta
            n += 1
    return n
