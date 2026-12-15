# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Q4 vivo] c, R y u de la verificacion ``block``, fuera de ``rejection_sample``.

``rejection_sample`` no devuelve ``cumulative_log_p`` ni la masa residual (son
buffers locales) y el kernel de rechazo no se toca. ``medir`` repite, con los mismos
tensores de entrada, los mismos kernels jit y la misma grilla, la parte de
``rejection_sample`` que los calcula, y ``_rch_kernel`` hace por paso lo mismo que el
lazo de ``_rejection_kernel`` antes de decidir: ``u = tl_rand32(seed, pos)``,
``c = cumulative_log_p[i]`` y ``R = _compute_global_residual_mass`` de la posicion
siguiente. Solo corre con la captura prendida (``Vivo.rechazo``).
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import tl_rand32
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu


@triton.jit
def _rch_kernel(
    c_out_ptr,
    r_out_ptr,
    u_out_ptr,
    cumulative_log_p_ptr,
    local_residual_mass_ptr,
    local_residual_mass_stride,
    target_logits_ptr,
    target_logits_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        pos = tl.load(pos_ptr + logit_idx)
        u = tl_rand32(seed, pos, includes_zero=False)
        tl.store(u_out_ptr + logit_idx, u)
        if USE_BLOCK_VERIFICATION:  # noqa: SIM102 - constexpr aparte, como el kernel
            if temp != 0.0:
                c = tl.load(cumulative_log_p_ptr + logit_idx).to(tl.float32)
                tl.store(c_out_ptr + logit_idx, c)
                prefix_joint_ratio = tl.exp(c)
                next_draft_token = tl.load(
                    draft_sampled_ptr + logit_idx + 2,
                    mask=i < num_draft_tokens - 1,
                    other=-1,
                ).to(tl.int64)
                if next_draft_token >= 0:
                    residual_mass = rsu._compute_global_residual_mass(
                        local_residual_mass_ptr,
                        local_residual_mass_stride,
                        prefix_joint_ratio,
                        target_logits_ptr,
                        target_logits_stride,
                        target_local_max_ptr,
                        target_local_max_stride,
                        target_local_sumexp_ptr,
                        target_local_sumexp_stride,
                        next_draft_token,
                        logit_idx + 1,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                        HAS_DRAFT_LOGITS,
                    )
                    tl.store(r_out_ptr + logit_idx, residual_mass)


def medir(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor | None,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    use_block_verification: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Los argumentos de ``rejection_sample``. Devuelve ``c``, ``R`` y ``u`` por fila
    de logits [num_logits] float32: en la fila del paso i del borrador, c tras su
    token, la R que usa el paso i (la de la posicion siguiente) y su u; NaN donde el
    kernel no los calcula (fila extra, ultimo paso sin siguiente para R, greedy, o
    sin ``block`` para c y R)."""
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape
    nan = float("nan")
    c_out = torch.full((num_logits,), nan, dtype=torch.float32,
                       device=target_logits.device)
    r_out, u_out = torch.full_like(c_out, nan), torch.full_like(c_out, nan)
    draft_logits_stride_0 = draft_logits_stride_1 = 0
    if has_draft_logits := draft_logits is not None:
        draft_logits_stride_0 = draft_logits.stride(0)
        draft_logits_stride_1 = draft_logits.stride(1)
        vocab_size = min(vocab_size, draft_logits.size(-1))
    # lo mismo que rejection_sample hasta el lanzamiento de _rejection_kernel
    VOCAB_BLOCK_SIZE = 8192
    vocab_num_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
    padded_vocab_num_blocks = triton.next_power_of_2(vocab_num_blocks)
    target_local_argmax = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.int64)
    target_local_max = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32)
    target_local_sumexp = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32)
    draft_local_max = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32)
    draft_local_sumexp = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32)
    rsu._compute_local_logits_stats_kernel[(num_logits, vocab_num_blocks)](
        target_local_argmax, target_local_argmax.stride(0),
        target_local_max, target_local_max.stride(0),
        target_local_sumexp, target_local_sumexp.stride(0),
        draft_local_max, draft_local_max.stride(0),
        draft_local_sumexp, draft_local_sumexp.stride(0),
        target_logits, target_logits.stride(0),
        draft_logits, draft_logits_stride_0, draft_logits_stride_1,
        expanded_idx_mapping, expanded_local_pos, temperature, vocab_size,
        num_speculative_steps,
        BLOCK_SIZE=VOCAB_BLOCK_SIZE, HAS_DRAFT_LOGITS=has_draft_logits,
    )
    cumulative_log_p = local_residual_mass = None
    if use_block_verification:
        cumulative_log_p = target_logits.new_empty(num_logits, dtype=torch.float32)
        rsu._compute_cumulative_log_p_kernel[(num_reqs,)](
            cumulative_log_p, target_logits, target_logits.stride(0),
            target_local_max, target_local_max.stride(0),
            target_local_sumexp, target_local_sumexp.stride(0),
            draft_sampled, draft_logits, draft_logits_stride_0, draft_logits_stride_1,
            draft_local_max, draft_local_max.stride(0),
            draft_local_sumexp, draft_local_sumexp.stride(0),
            cu_num_logits, idx_mapping, temperature, vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
            HAS_DRAFT_LOGITS=has_draft_logits, num_warps=1,
        )
        if has_draft_logits:
            local_residual_mass = target_logits.new_empty(
                num_logits, vocab_num_blocks, dtype=torch.float32)
            rsu._compute_local_residual_mass_kernel[(num_logits, vocab_num_blocks)](
                local_residual_mass, local_residual_mass.stride(0),
                cumulative_log_p, target_logits, target_logits.stride(0),
                target_local_max, target_local_max.stride(0),
                target_local_sumexp, target_local_sumexp.stride(0),
                draft_logits, draft_logits_stride_0, draft_logits_stride_1,
                draft_local_max, draft_local_max.stride(0),
                draft_local_sumexp, draft_local_sumexp.stride(0),
                draft_sampled, expanded_idx_mapping, expanded_local_pos, temperature,
                vocab_size, num_speculative_steps, vocab_num_blocks,
                BLOCK_SIZE=VOCAB_BLOCK_SIZE,
                PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
            )
    _rch_kernel[(num_reqs,)](
        c_out, r_out, u_out, cumulative_log_p, local_residual_mass,
        local_residual_mass.stride(0) if local_residual_mass is not None else 0,
        target_logits, target_logits.stride(0),
        target_local_max, target_local_max.stride(0),
        target_local_sumexp, target_local_sumexp.stride(0),
        draft_sampled, cu_num_logits, idx_mapping, temperature, seed, pos,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
        HAS_DRAFT_LOGITS=has_draft_logits,
        USE_BLOCK_VERIFICATION=use_block_verification, num_warps=1,
    )
    return c_out, r_out, u_out
