# SPDX-License-Identifier: Apache-2.0
"""Penalidades de repeticion, frecuencia y presencia por rama del arbol reducido del
Qwen4 (``VLLM_Q4_ARBOL_COINCIDENCIA`` con hojas; DECISIONES fila 81, etapa T1).

``_penalties_kernel`` de upstream (``vllm/v1/worker/gpu/sample/penalties.py``, que no
cambia) cuenta como salida ya emitida, en la fila de posicion local ``pos``, los
tokens de entrada de las filas 1..pos del pedido: supone cadena. En un paso con arbol
la historia de la fila f es su camino desde la raiz por ``padre`` (las filas del
camino sin la 0; la fila f incluida): una hoja no cuenta los nodos de la cadena que
cuelgan despues de su padre ni las otras hojas. Este kernel es una copia de
``_penalties_kernel`` con ese unico cambio (el bucle de la historia sigue ``padre``
[R, T] del paso, por pedido). Pasos uniformes de T filas por pedido.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _penal_arbol_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    token_ids_ptr,
    padre_ptr,
    repetition_penalty_ptr,
    frequency_penalty_ptr,
    presence_penalty_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    vocab_size,
    T: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx)
    freq_penalty = tl.load(frequency_penalty_ptr + req_state_idx)
    pres_penalty = tl.load(presence_penalty_ptr + req_state_idx)

    use_rep_penalty = rep_penalty != 1.0
    use_freq_penalty = freq_penalty != 0.0
    use_pres_penalty = pres_penalty != 0.0
    use_penalty = use_rep_penalty or use_freq_penalty or use_pres_penalty
    if not use_penalty:
        return

    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask)
    logits = logits.to(tl.float32)

    base_output_counts = tl.load(
        output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + block,
        mask=mask,
        other=0,
    )

    # [arbol] la historia de la fila es su camino desde la raiz por ``padre``
    req = token_idx // T
    fila = token_idx % T
    start_idx = req * T
    output_bin_counts = base_output_counts
    cur = fila
    for _ in tl.static_range(T - 1):
        if cur > 0:
            prev_token = tl.load(token_ids_ptr + start_idx + cur)
            token_match = block == prev_token
            output_bin_counts = output_bin_counts + token_match.to(tl.int32)
            cur = tl.load(padre_ptr + req * T + cur).to(tl.int64)
    output_bin_mask = output_bin_counts > 0

    if use_rep_penalty:
        packed_block = block_idx * BLOCK_SIZE // 32 + tl.arange(0, BLOCK_SIZE // 32)
        packed_mask = tl.load(
            prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + packed_block,
            mask=packed_block < tl.cdiv(vocab_size, 32),
            other=0,
        )
        prompt_bin_mask = (packed_mask[:, None] >> (tl.arange(0, 32)[None, :])) & 1
        prompt_bin_mask = prompt_bin_mask.to(tl.int1)
        prompt_bin_mask = prompt_bin_mask.reshape(BLOCK_SIZE)

        scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)
        logits *= tl.where(logits > 0, 1.0 / scale, scale)

    logits -= freq_penalty * output_bin_counts
    logits -= pres_penalty * output_bin_mask
    tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


_precompilado: set[torch.device] = set()


def precompilar(ps, vocab_size: int, idx_dtype: torch.dtype, tok_dtype: torch.dtype,
                padre: torch.Tensor, T: int) -> bool:
    """Compila ``_penal_arbol_kernel`` en el primer rechazo (el calentamiento del
    engine), para que el primer pedido con penalidades en un paso con arbol no pague la
    compilacion. ``ps``: el ``PenaltiesState`` del engine (sus tensores, con sus pasos);
    ``padre`` el de la placa. Lo que Triton especializa sale igual que en un paso de
    verdad: logits fp32 contiguos [filas, vocab] (la copia de
    ``apply_sampling_params``), mapeo y tokens de los mismos tipos en tensores propios
    (alineados a 16 bytes, como los del paso: el rechazo va en una sola parte que
    empieza en la fila 0), los mismos pasos y el mismo vocabulario. Escribe solo en sus
    logits propios. Una vez por placa; devuelve si compilo."""
    dev = padre.device
    if dev in _precompilado:
        return False
    logits = torch.zeros(T, vocab_size, dtype=torch.float32, device=dev)
    idx = torch.zeros(T, dtype=idx_dtype, device=dev)
    tok = torch.zeros(T, dtype=tok_dtype, device=dev)
    penalidades_arbol(logits, idx, tok, padre[:1], T, ps.repetition_penalty.gpu,
                      ps.frequency_penalty.gpu, ps.presence_penalty.gpu,
                      ps.prompt_bin_mask, ps.output_bin_counts)
    _precompilado.add(dev)
    return True


def penalidades_arbol(logits: torch.Tensor, expanded_idx_mapping: torch.Tensor,
                      token_ids: torch.Tensor, padre: torch.Tensor, T: int,
                      repetition_penalty: torch.Tensor,
                      frequency_penalty: torch.Tensor,
                      presence_penalty: torch.Tensor, prompt_bin_mask: torch.Tensor,
                      output_bin_counts: torch.Tensor) -> None:
    """En lugar de ``penalties.apply_penalties`` en un paso con arbol: ``logits``
    [R * T, V] en el lugar; ``token_ids`` las filas de entrada del paso (la fila f del
    pedido r en r * T + f); ``padre`` [R, T] int32."""
    num_tokens, vocab_size = logits.shape
    if num_tokens % T or padre.shape[0] * T < num_tokens:
        raise RuntimeError(f"penal_arbol_q4: {num_tokens} filas no son pedidos de {T}")
    BLOCK_SIZE = 8192
    num_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
    _penal_arbol_kernel[(num_tokens, num_blocks)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        token_ids,
        padre,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0),
        vocab_size,
        T=T,
        BLOCK_SIZE=BLOCK_SIZE,
    )
