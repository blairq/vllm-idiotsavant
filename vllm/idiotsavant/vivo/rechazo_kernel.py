# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Q4 vivo] c, R, u y los lse que leyo el rechazo, por paso del borrador.

``rejection_sample`` entrega sus buffers intermedios en ``vivo_buffers`` (solo con
la captura prendida): estadisticas por bloque de vocabulario del objetivo y del
borrador, ``cumulative_log_p`` y la masa residual local. ``_rch_kernel`` reduce esos
mismos buffers con las mismas funciones que ``_rejection_kernel`` (sin relanzar
nada sobre el vocabulario): por paso i, ``u = tl_rand32(seed, pos)``, el lse del
objetivo y el de ``draft_logits / T`` (``_compute_global_logsumexp``), ``c =
cumulative_log_p[i]`` y ``R = _compute_global_residual_mass`` de la posicion
siguiente. El kernel de rechazo no se toca.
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
    lse_t_out_ptr,
    lse_q_out_ptr,
    cumulative_log_p_ptr,
    local_residual_mass_ptr,
    local_residual_mass_stride,
    target_logits_ptr,
    target_logits_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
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
        # greedy: el kernel de estadisticas no deja sumas de exponenciales
        if temp != 0.0:
            target_lse = rsu._compute_global_logsumexp(
                target_local_max_ptr,
                target_local_max_stride,
                target_local_sumexp_ptr,
                target_local_sumexp_stride,
                logit_idx,
                vocab_num_blocks,
                PADDED_VOCAB_NUM_BLOCKS,
            )
            tl.store(lse_t_out_ptr + logit_idx, target_lse)
            if HAS_DRAFT_LOGITS:
                draft_lse = rsu._compute_global_logsumexp(
                    draft_local_max_ptr,
                    draft_local_max_stride,
                    draft_local_sumexp_ptr,
                    draft_local_sumexp_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                tl.store(lse_q_out_ptr + logit_idx, draft_lse)
            if USE_BLOCK_VERIFICATION:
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
    buffers: dict,
    target_logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    use_block_verification: bool,
) -> dict[str, torch.Tensor]:
    """``buffers``: los de ``rejection_sample(..., vivo_buffers=buffers)`` sobre los
    mismos argumentos. Devuelve por fila de logits [num_logits] float32 ``c``, ``r``
    (la R que usa el paso: la de la posicion siguiente), ``u``, ``lse_t`` (objetivo)
    y ``lse_q`` (``draft_logits / T``); NaN donde el kernel no los calcula (fila extra,
    greedy, ultimo paso para R, sin ``block`` para c y R, sin ``draft_logits``)."""
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits = target_logits.shape[0]
    out = {k: torch.full((num_logits,), float("nan"), dtype=torch.float32,
                         device=target_logits.device)
           for k in ("c", "r", "u", "lse_t", "lse_q")}
    lrm = buffers["local_residual_mass"]
    _rch_kernel[(num_reqs,)](
        out["c"], out["r"], out["u"], out["lse_t"], out["lse_q"],
        buffers["cumulative_log_p"], lrm, lrm.stride(0) if lrm is not None else 0,
        target_logits, target_logits.stride(0),
        buffers["target_local_max"], buffers["target_local_max"].stride(0),
        buffers["target_local_sumexp"], buffers["target_local_sumexp"].stride(0),
        buffers["draft_local_max"], buffers["draft_local_max"].stride(0),
        buffers["draft_local_sumexp"], buffers["draft_local_sumexp"].stride(0),
        draft_sampled, cu_num_logits, idx_mapping, temperature, seed, pos,
        buffers["vocab_num_blocks"],
        PADDED_VOCAB_NUM_BLOCKS=buffers["padded_vocab_num_blocks"],
        HAS_DRAFT_LOGITS=buffers["has_draft_logits"],
        USE_BLOCK_VERIFICATION=use_block_verification, num_warps=1,
    )
    return out
