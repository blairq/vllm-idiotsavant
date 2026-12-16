# SPDX-License-Identifier: Apache-2.0
"""QSA del Qwen4 con el arbol reducido del borrador (``VLLM_Q4_ARBOL``, desactivada por
defecto): copias de los kernels de ``vllm/models/qwen4_exp/nvidia/ops/qsa.py``, que no
se tocan; sin la opcion el engine no las llama.

Arbol reducido: una hoja va en una fila del final (fila f del pedido) pero su posicion
es base + profundidad; su token propio no esta en la ranura logica de su posicion (esa
es del nodo de la cadena de la misma profundidad) sino en la de su fila, base + f.
Ninguna hoja cierra un grupo de 4: su token propio queda siempre en la cola abierta y
los bloques comprimidos que ve son todos de la cadena o de pasos anteriores.

- ``expandir``: la expansion de ``expand_qsa_block_indices_cuda`` con ``propio`` [filas]
  (la ranura logica del token propio de cada fila): la ultima entrada de la cola, que
  es la del token propio, apunta a ``propio``; el resto, igual. Con ``propio`` =
  ``query_positions`` da los mismos bits que la expansion de siempre.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _expandir_arbol_kernel(
    block_indices_ptr,
    query_positions_ptr,
    propio_ptr,
    sequence_lengths_ptr,
    token_to_req_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    rows,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    propio = tl.load(propio_ptr + row)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    sequence_length = tl.load(
        sequence_lengths_ptr + safe_request,
        mask=(request >= 0) & (request < num_requests),
        other=0,
    )
    complete_blocks = tl.minimum(
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            sequence_length // COMPRESS_RATIO,
        ),
        BLOCK_TOPK,
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_rank * stride_blocks_column,
        mask=(row < rows) & is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    # [arbol] el token propio (la ultima de la cola) va a su ranura: la de su fila
    cola = tl.where(tail_offset == tail_count - 1, propio, tail_start + tail_offset)
    token = tl.where(is_expanded, expanded, cola)
    valid = (
        (row < rows)
        & (columns < OUTPUT_WIDTH)
        & (is_expanded | is_tail)
        & (token >= 0)
        & (token < sequence_length)
    )
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=(row < rows) & (columns < OUTPUT_WIDTH),
    )


def expandir(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    propio: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``expand_qsa_block_indices_cuda`` con la ranura propia de cada fila."""
    if not block_indices.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA del arbol: la expansion pide Triton en la placa")
    if token_topk % compress_ratio:
        raise ValueError("QSA del arbol: token_topk no es multiplo de la compresion")
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    if block_indices.shape != (query_positions.numel(), block_topk):
        raise ValueError("QSA del arbol: forma del top-k comprimido")
    if (token_to_req.shape != query_positions.shape
            or propio.shape != query_positions.shape):
        raise ValueError("QSA del arbol: pedido o ranura propia de otra forma")
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA del arbol: largos de los pedidos vacios")
    if out is None:
        out = torch.empty((block_indices.shape[0], output_width), dtype=torch.int32,
                          device=block_indices.device)
    elif out.shape != (block_indices.shape[0], output_width):
        raise ValueError("QSA del arbol: forma de la salida de la expansion")
    if not block_indices.shape[0]:
        return out
    column_block = 256
    _expandir_arbol_kernel[
        (block_indices.shape[0], triton.cdiv(output_width, column_block))
    ](
        block_indices, query_positions, propio, sequence_lengths, token_to_req, out,
        block_indices.stride(0), block_indices.stride(1), out.stride(0),
        out.stride(1), block_indices.shape[0], sequence_lengths.shape[0],
        BLOCK_TOPK=block_topk, COMPRESS_RATIO=compress_ratio, TOKEN_TOPK=token_topk,
        OUTPUT_WIDTH=output_width, COLUMN_BLOCK=column_block, num_warps=4,
    )
    return out
