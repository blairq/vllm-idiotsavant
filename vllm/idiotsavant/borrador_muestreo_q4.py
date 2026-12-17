# SPDX-License-Identifier: Apache-2.0
"""DFlash2 draft walk with the request's penalties and filters (Qwen4 only).

``VLLM_Q4_BORRADOR_PENAL``: the draft scores get the request's repetition, frequency
and presence penalties, with the same per-request state the target uses
(``PenaltiesState.prompt_bin_mask`` and ``output_bin_counts``) plus the tokens this
walk already drafted, as ``_penalties_kernel`` counts the draft tokens of the earlier
verification rows. ``VLLM_Q4_BORRADOR_FILTROS``: after temperature, min_p, then
top_k (``min(top_k, K)``) and top_p over the K candidates, in vLLM's order; only with
``draft_sample_method="probabilistic"`` (a greedy draft keeps its argmax under any
filter, so the option would do nothing).

Exactness. The walk draws ``token = argmax(s / T + gumbel)`` over the candidates, with
``s`` the penalized and filtered scores (-inf where filtered): a draw from
``q = softmax(s / T)``. Those same ``s`` go to ``_selector_scores``, which
``_cache_draft_logits_kernel`` writes to ``draft_logits`` (-inf elsewhere), and the
rejection kernels read ``draft_logits / T`` for the acceptance ratio, the block
residual mass and the residual ``max(p - q, 0)``. So the q of the rejection is the
distribution the token was drawn from, and the output follows the target. A greedy
draft (``draft_logits`` None) is a deterministic function of the prefix and the
request state, and the rejection treats it as one-hot: also exact.

Off (both variables unset, and ``VLLM_Q4_VIVO`` unset) nothing is installed.
``VLLM_Q4_VIVO`` alone installs the walk with both options compiled out plus the
borrador vivo's per-request tau (``_walk_q4_tau_kernel``, a copy of
``_walk_q4_kernel``, which stays as it was; ``vllm/idiotsavant/vivo/temperatura.py``).
On, with neutral parameters (repetition 1, frequency 0, presence 0, min_p 0,
top_k >= K, top_p 1) or temperature
0 for the filters, the scores are selected bit for bit from the unmodified ones.

Installed from ``Qwen4ExpModelState.custom_sampler`` (only Qwen4 processes), which
sees the sampler after it is built and before the draft CUDA graphs are captured. It
wraps two methods of ``DFlash2Speculator`` in this process: ``_sample_path`` (the
walk, inside the captured graph) and ``propose`` (copies the per-request parameters
from the sampler's UVA buffers, whose address changes per step, to fixed device
buffers, outside the graph). Tree drafting is an error.

Counters (to check on the served model that the walk really ran): per request slot,
the rows walked and the rows where the penalties or the filters changed a score,
written by the walk; the propose wrapper copies their sum to pinned memory every
``REPORT_EVERY`` calls and logs ``... contadores filas N, penalizaciones cambiaron
P, filtros cambiaron F`` once the copy's event has finished, never waiting on the
GPU. They also count the eager warm-up walks (dummy rows with a valid slot).
"""

from __future__ import annotations

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax

logger = init_logger(__name__)

# Rows of the float parameter buffer.
REP, FREQ, PRES, TOP_P, MIN_P = range(5)
NUM_PARAMS = 5


@triton.jit
def _copy_params_kernel(
    rep_ptr,
    freq_ptr,
    pres_ptr,
    top_p_ptr,
    min_p_ptr,
    top_k_ptr,
    params_ptr,
    params_stride,
    top_k_out_ptr,
    n,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(params_ptr + offs, tl.load(rep_ptr + offs, mask=m), mask=m)
    tl.store(params_ptr + params_stride + offs, tl.load(freq_ptr + offs, mask=m),
             mask=m)
    tl.store(params_ptr + 2 * params_stride + offs, tl.load(pres_ptr + offs, mask=m),
             mask=m)
    tl.store(params_ptr + 3 * params_stride + offs, tl.load(top_p_ptr + offs, mask=m),
             mask=m)
    tl.store(params_ptr + 4 * params_stride + offs, tl.load(min_p_ptr + offs, mask=m),
             mask=m)
    tl.store(top_k_out_ptr + offs, tl.load(top_k_ptr + offs, mask=m), mask=m)


@triton.jit
def _walk_q4_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    params_ptr,
    params_stride,
    top_k_ptr,
    prompt_mask_ptr,
    prompt_mask_stride,
    counts_ptr,
    counts_stride,
    stats_ptr,
    stats_stride,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    PENALTIES: tl.constexpr,
    FILTERS: tl.constexpr,
):
    """``_selector_walk_kernel`` of dflash2/speculator.py plus penalties and
    filters on each step's K scores, before the draw.

    The filters gate on their scalar options through ``tl.where`` (thresholds),
    never ``block & scalar_from_a_float_compare``: Triton's interpreter (the CPU
    test) labels such a scalar with the float dtype and its splat turns it into
    float data, which ``&`` rejects. Same result on the GPU either way."""
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    req64 = req_state.to(tl.int64)
    if PENALTIES:
        rep = tl.load(params_ptr + req_state, mask=valid, other=1.0)
        freq = tl.load(params_ptr + params_stride + req_state, mask=valid, other=0.0)
        pres = tl.load(params_ptr + 2 * params_stride + req_state, mask=valid,
                       other=0.0)
        use_rep = rep != 1.0
        use_pen = valid & (use_rep | (freq != 0.0) | (pres != 0.0))
        drafted = tl.full((BLOCK_S,), -1, tl.int64)
        step_offs = tl.arange(0, BLOCK_S)
    if FILTERS:
        top_p = tl.load(params_ptr + 3 * params_stride + req_state, mask=valid,
                        other=1.0)
        min_p = tl.load(params_ptr + 4 * params_stride + req_state, mask=valid,
                        other=0.0)
        req_top_k = tl.load(top_k_ptr + req_state, mask=valid, other=top_k)
        use_min_p = min_p > 0.0
        use_top_k = req_top_k < top_k
        use_top_p = top_p < 1.0
        filtering = (valid & (temperature != 0.0)
                     & (use_min_p | use_top_k | use_top_p))
        safe_temp = tl.where(temperature != 0.0, temperature, 1.0)
        log_min_p = tl.log(tl.where(use_min_p, min_p, 1.0))
    previous = 0
    pen_rows = 0
    fil_rows = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )
        if PENALTIES:
            # The arithmetic of _penalties_kernel (sample/penalties.py), on the K
            # candidates: counts = generated so far + tokens drafted at earlier
            # steps of this walk (the target's rows count earlier draft rows).
            ids = candidates.to(tl.int64)
            load = mask & use_pen
            counts = tl.load(counts_ptr + req64 * counts_stride + ids, mask=load,
                             other=0)
            counts += tl.sum((ids[:, None] == drafted[None, :]).to(tl.int32), axis=1)
            in_output = counts > 0
            word = tl.load(prompt_mask_ptr + req64 * prompt_mask_stride + ids // 32,
                           mask=load, other=0)
            in_prompt = ((word >> (ids % 32).to(tl.int32)) & 1) != 0
            scale = tl.where(in_prompt | in_output, rep, 1.0)
            penalized = tl.where(use_rep,
                                 scores * tl.where(scores > 0, 1.0 / scale, scale),
                                 scores)
            penalized -= freq * counts
            penalized -= pres * in_output
            penalized = tl.where(use_pen, penalized, scores)
            pen_rows += (tl.sum(((penalized != scores) & mask).to(tl.int32),
                                axis=0) > 0).to(tl.int32)
            scores = penalized
        if FILTERS and SAMPLE_PROBABILISTIC:
            x = scores.to(tl.float32) / safe_temp
            alive = mask & (x > float("-inf"))
            x = tl.where(alive, x, float("-inf"))
            # min_p (sample/min_p.py): drop below max + log(min_p); off, the
            # threshold is -inf and nothing alive is below it.
            min_p_cut = tl.where(use_min_p, tl.max(x, axis=0) + log_min_p,
                                 float("-inf"))
            keep = alive & ~(x < min_p_cut)
            # top_k as apply_top_k_top_p: keep everything >= the k-th value.
            # ``greater`` is at most K - 1, so with top_k >= K (off) nothing
            # goes.
            xk = tl.where(keep, x, float("-inf"))
            greater = tl.sum(((xk[None, :] > xk[:, None]) & keep[None, :])
                             .to(tl.int32), axis=1)
            keep = keep & ~(greater >= req_top_k)
            # top_p as apply_top_k_top_p: ascending order (ties by index),
            # drop while the inclusive cumulative probability <= 1 - top_p,
            # never the last one. Off, the limit is -1: no cumulative sum is
            # below it, not even one that underflowed to 0.
            xp = tl.where(keep, x, float("-inf"))
            e = tl.where(keep, tl.exp(xp - tl.max(xp, axis=0)), 0.0)
            p = e / tl.sum(e, axis=0)
            same = xp[None, :] == xp[:, None]
            before = ((xp[None, :] < xp[:, None])
                      | (same & (offsets[None, :] <= offsets[:, None])))
            after = ((xp[None, :] > xp[:, None])
                     | (same & (offsets[None, :] > offsets[:, None])))
            cum = tl.sum(tl.where(before & keep[None, :], p[None, :], 0.0),
                         axis=1)
            last = tl.sum((after & keep[None, :]).to(tl.int32), axis=1) == 0
            top_p_limit = tl.where(use_top_p, 1.0 - top_p, -1.0)
            keep = keep & ~((cum <= top_p_limit) & ~last)
            filtered = tl.where(alive & ~keep, float("-inf"), scores)
            filtered = tl.where(filtering, filtered, scores)
            fil_rows += (tl.sum(((filtered != scores) & mask).to(tl.int32),
                                axis=0) > 0).to(tl.int32)
            scores = filtered

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        _, index = gumbel_noised_argmax(
            scores,
            candidates,
            mask & valid,
            seed,
            sample_pos,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )

        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        if PENALTIES:
            drafted = tl.where(step_offs == step, token.to(tl.int64), drafted)
        previous = index

    # Counters of this request slot (one program per request: no race): rows
    # walked, rows where the penalties changed a score, rows where the filters
    # did. Read by the propose wrapper outside the graph, without a sync.
    which = tl.arange(0, 4)
    added = tl.where(which == 0, num_steps, tl.where(which == 1, pen_rows, fil_rows))
    slot = stats_ptr + req64 * stats_stride + which
    keep_stats = (which < 3) & valid
    old = tl.load(slot, mask=keep_stats, other=0)
    tl.store(slot, old + added.to(tl.int64), mask=keep_stats)


@triton.jit
def _walk_q4_tau_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    params_ptr,
    params_stride,
    top_k_ptr,
    prompt_mask_ptr,
    prompt_mask_stride,
    counts_ptr,
    counts_stride,
    stats_ptr,
    stats_stride,
    tau_ptr,
    tau_stride,
    minp_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    PENALTIES: tl.constexpr,
    FILTERS: tl.constexpr,
):
    """Copy of ``_walk_q4_kernel`` for the borrador vivo (``VLLM_Q4_VIVO``,
    ``vllm/idiotsavant/vivo/temperatura.py``), kept apart so the existing kernel
    stays byte for byte. Two changes:

    * min_p of step j is ``min(min_p * minp[req_state, j], 1)`` (``minp``: a
      multiplier with the stride of ``tau``; 1 gives the request's min_p bit for
      bit, and a request without min_p stays without it);
    * after the penalties and the filters, step j's scores are divided by
      ``tau[req_state, j]`` before the draw and before the store to
      ``realized_scores``, so the rejection reads the scores the token was drawn
      from. tau 1 divides exactly: the same bits as the original."""
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    req64 = req_state.to(tl.int64)
    if PENALTIES:
        rep = tl.load(params_ptr + req_state, mask=valid, other=1.0)
        freq = tl.load(params_ptr + params_stride + req_state, mask=valid, other=0.0)
        pres = tl.load(params_ptr + 2 * params_stride + req_state, mask=valid,
                       other=0.0)
        use_rep = rep != 1.0
        use_pen = valid & (use_rep | (freq != 0.0) | (pres != 0.0))
        drafted = tl.full((BLOCK_S,), -1, tl.int64)
        step_offs = tl.arange(0, BLOCK_S)
    if FILTERS:
        top_p = tl.load(params_ptr + 3 * params_stride + req_state, mask=valid,
                        other=1.0)
        min_p = tl.load(params_ptr + 4 * params_stride + req_state, mask=valid,
                        other=0.0)
        req_top_k = tl.load(top_k_ptr + req_state, mask=valid, other=top_k)
        use_min_p = min_p > 0.0
        use_top_k = req_top_k < top_k
        use_top_p = top_p < 1.0
        filtering = (valid & (temperature != 0.0)
                     & (use_min_p | use_top_k | use_top_p))
        safe_temp = tl.where(temperature != 0.0, temperature, 1.0)
    previous = 0
    pen_rows = 0
    fil_rows = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )
        if PENALTIES:
            ids = candidates.to(tl.int64)
            load = mask & use_pen
            counts = tl.load(counts_ptr + req64 * counts_stride + ids, mask=load,
                             other=0)
            counts += tl.sum((ids[:, None] == drafted[None, :]).to(tl.int32), axis=1)
            in_output = counts > 0
            word = tl.load(prompt_mask_ptr + req64 * prompt_mask_stride + ids // 32,
                           mask=load, other=0)
            in_prompt = ((word >> (ids % 32).to(tl.int32)) & 1) != 0
            scale = tl.where(in_prompt | in_output, rep, 1.0)
            penalized = tl.where(use_rep,
                                 scores * tl.where(scores > 0, 1.0 / scale, scale),
                                 scores)
            penalized -= freq * counts
            penalized -= pres * in_output
            penalized = tl.where(use_pen, penalized, scores)
            pen_rows += (tl.sum(((penalized != scores) & mask).to(tl.int32),
                                axis=0) > 0).to(tl.int32)
            scores = penalized
        if FILTERS and SAMPLE_PROBABILISTIC:
            mult = tl.load(minp_ptr + req64 * tau_stride + step, mask=valid,
                           other=1.0)
            min_p_j = tl.minimum(min_p * mult, 1.0)
            log_min_p = tl.log(tl.where(use_min_p, min_p_j, 1.0))
            x = scores.to(tl.float32) / safe_temp
            alive = mask & (x > float("-inf"))
            x = tl.where(alive, x, float("-inf"))
            min_p_cut = tl.where(use_min_p, tl.max(x, axis=0) + log_min_p,
                                 float("-inf"))
            keep = alive & ~(x < min_p_cut)
            xk = tl.where(keep, x, float("-inf"))
            greater = tl.sum(((xk[None, :] > xk[:, None]) & keep[None, :])
                             .to(tl.int32), axis=1)
            keep = keep & ~(greater >= req_top_k)
            xp = tl.where(keep, x, float("-inf"))
            e = tl.where(keep, tl.exp(xp - tl.max(xp, axis=0)), 0.0)
            p = e / tl.sum(e, axis=0)
            same = xp[None, :] == xp[:, None]
            before = ((xp[None, :] < xp[:, None])
                      | (same & (offsets[None, :] <= offsets[:, None])))
            after = ((xp[None, :] > xp[:, None])
                     | (same & (offsets[None, :] > offsets[:, None])))
            cum = tl.sum(tl.where(before & keep[None, :], p[None, :], 0.0),
                         axis=1)
            last = tl.sum((after & keep[None, :]).to(tl.int32), axis=1) == 0
            top_p_limit = tl.where(use_top_p, 1.0 - top_p, -1.0)
            keep = keep & ~((cum <= top_p_limit) & ~last)
            filtered = tl.where(alive & ~keep, float("-inf"), scores)
            filtered = tl.where(filtering, filtered, scores)
            fil_rows += (tl.sum(((filtered != scores) & mask).to(tl.int32),
                                axis=0) > 0).to(tl.int32)
            scores = filtered
        tau = tl.load(tau_ptr + req64 * tau_stride + step, mask=valid, other=1.0)
        scores = scores / tau.to(scores.dtype)

        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        _, index = gumbel_noised_argmax(
            scores,
            candidates,
            mask & valid,
            seed,
            sample_pos,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )

        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        if PENALTIES:
            drafted = tl.where(step_offs == step, token.to(tl.int64), drafted)
        previous = index

    which = tl.arange(0, 4)
    added = tl.where(which == 0, num_steps, tl.where(which == 1, pen_rows, fil_rows))
    slot = stats_ptr + req64 * stats_stride + which
    keep_stats = (which < 3) & valid
    old = tl.load(slot, mask=keep_stats, other=0)
    tl.store(slot, old + added.to(tl.int64), mask=keep_stats)


def copy_params(sampler, params: torch.Tensor, top_k: torch.Tensor) -> None:
    """Sampler parameters (UVA, the address changes per step) to fixed buffers."""
    ss, ps = sampler.sampling_states, sampler.penalties_state
    n = params.shape[1]
    block = 1024
    _copy_params_kernel[(triton.cdiv(n, block),)](
        ps.repetition_penalty.gpu,
        ps.frequency_penalty.gpu,
        ps.presence_penalty.gpu,
        ss.top_p.gpu,
        ss.min_p.gpu,
        ss.top_k.gpu,
        params,
        params.stride(0),
        top_k,
        n,
        BLOCK=block,
        num_warps=4,
    )


def walk(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    sample_pos: torch.Tensor,
    sample_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
    params: torch.Tensor,
    top_k: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    stats: torch.Tensor,
    num_reqs: int,
    num_steps: int,
    num_candidates: int,
    probabilistic: bool,
    use_fp64: bool,
    penalties: bool,
    filters: bool,
    tau: torch.Tensor | None = None,
    minp: torch.Tensor | None = None,
) -> None:
    """``tau`` and ``minp`` (min_p multiplier; None: 1): ``[max_num_reqs + 1,
    num_steps]`` float32 of the borrador vivo (``_walk_q4_tau_kernel``), or None
    (``_walk_q4_kernel``, untouched)."""
    extra: tuple = ()
    kernel = _walk_q4_kernel
    if tau is not None:
        assert tau.dtype == torch.float32 and tau.shape[1] == num_steps
        assert tau.stride(1) == 1
        if minp is None:
            minp = torch.ones_like(tau)
        assert (minp.dtype == torch.float32 and minp.shape == tau.shape
                and minp.stride() == tau.stride())
        extra = (tau, tau.stride(0), minp)
        kernel = _walk_q4_tau_kernel
    kernel[(num_reqs,)](
        scores.contiguous(),
        candidate_ids.contiguous(),
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        draft_tokens,
        realized_scores,
        params,
        params.stride(0),
        top_k,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0),
        stats,
        stats.stride(0),
        *extra,
        num_steps=num_steps,
        top_k=num_candidates,
        BLOCK_K=triton.next_power_of_2(num_candidates),
        BLOCK_S=triton.next_power_of_2(num_steps),
        SAMPLE_PROBABILISTIC=probabilistic,
        USE_FP64=use_fp64,
        PENALTIES=penalties,
        FILTERS=filters,
        num_warps=1,
    )


class _State:
    def __init__(self, sampler, penalties: bool, filters: bool,
                 device: torch.device) -> None:
        self.sampler = sampler
        self.penalties = penalties
        self.filters = filters
        n = sampler.sampling_states.max_num_reqs
        self.params = torch.zeros(NUM_PARAMS, n, dtype=torch.float32, device=device)
        self.params[REP].fill_(1.0)
        self.params[TOP_P].fill_(1.0)
        self.top_k = torch.full((n,), torch.iinfo(torch.int32).max,
                                dtype=torch.int32, device=device)
        self.device = device
        self.first_walk = True
        # Per request slot: rows walked, rows changed by the penalties, by the
        # filters (written by the walk inside the graph).
        self.stats = torch.zeros(n, 3, dtype=torch.int64, device=device)
        self.total = torch.zeros(3, dtype=torch.int64, device=device)
        on_gpu = device.type == "cuda"
        self.host = torch.zeros(3, dtype=torch.int64, pin_memory=on_gpu)
        self.event = torch.cuda.Event() if on_gpu else None
        self.pending = False
        self.calls = 0
        self.logged: list[int] | None = None
        self.vivo = False
        # VLLM_Q4_ARBOL_HOJA_UNICA: [ranuras, KMAX] del segundo candidato sin
        # filtros (hoja_unica_q4); None sin la opcion
        self.alt2: torch.Tensor | None = None


# Every how many propose calls the counters are copied back (no sync: the copy is
# read when its event says it finished).
REPORT_EVERY = 32


def counters_line(device_index, values) -> str:
    walked, penalized, filtered = values
    return (f"[Q4 BORRADOR MUESTREO] dispositivo {device_index}: contadores filas "
            f"{walked}, penalizaciones cambiaron {penalized}, filtros cambiaron "
            f"{filtered}")


def report(st: _State) -> None:
    """Called after each propose. Logs the counters when a previous copy has
    finished and they changed; starts a new copy every ``REPORT_EVERY`` calls.
    Never waits on the GPU."""
    st.calls += 1
    if st.event is None:  # CPU (tests): the tensors are already there.
        values = st.stats.sum(0).tolist()
    elif st.pending and st.event.query():
        st.pending = False
        values = st.host.tolist()
    else:
        values = None
    if values is not None and values != st.logged:
        st.logged = values
        logger.info(counters_line(st.device.index, values))
    if (st.event is not None and not st.pending and st.calls % REPORT_EVERY == 0
            and not torch.cuda.is_current_stream_capturing()):
        torch.sum(st.stats, 0, out=st.total)
        st.host.copy_(st.total, non_blocking=True)
        st.event.record()
        st.pending = True


_state: _State | None = None


def _is_dflash2(vllm_config) -> bool:
    spec = vllm_config.speculative_config
    return (spec is not None and spec.method == "dflash"
            and "DFlash2DraftModel" in (spec.draft_model_config.architectures or []))


def describe(device: torch.device, penalties: bool, filters: bool,
             draft_sample_method: str, tree_drafting: bool) -> str:
    return (f"[Q4 BORRADOR MUESTREO] dispositivo {device.index}: recorrido propio "
            f"instalado; penalizaciones {'si' if penalties else 'no'}, filtros "
            f"{'si' if filters else 'no'}, borrador {draft_sample_method}, arbol "
            f"{'si' if tree_drafting else 'no'}")


def check(vllm_config, penalties: bool, filters: bool, tree_drafting: bool,
          vivo: bool = False) -> None:
    """Startup errors: not DFlash2, tree drafting, filters with a greedy draft."""
    names = ", ".join(v for v, on in (("VLLM_Q4_BORRADOR_PENAL", penalties),
                                      ("VLLM_Q4_BORRADOR_FILTROS", filters),
                                      ("VLLM_Q4_VIVO", vivo)) if on)
    if not _is_dflash2(vllm_config):
        raise RuntimeError(f"{names}: only with the DFlash2 draft "
                           "(--speculative-config method dflash, DFlash2DraftModel)")
    if tree_drafting:
        raise RuntimeError(f"{names}: not with tree drafting (the walk replaced here "
                           "is the chain one; arbol_runner replaces it in a tree)")
    method = vllm_config.speculative_config.draft_sample_method
    if filters and method != "probabilistic":
        raise RuntimeError(
            "VLLM_Q4_BORRADOR_FILTROS: needs draft_sample_method='probabilistic' in "
            f"--speculative-config (it is {method!r}): a greedy draft keeps its "
            "argmax under min_p, top_k and top_p, so the filters would do nothing")


def tau_installed() -> bool:
    """The walk with the borrador vivo's tau (``TAU``) is installed here."""
    return _state is not None and _state.vivo


def minp_installed() -> bool:
    """The borrador vivo's min_p multiplier acts here: the walk with tau and the
    filters (``VLLM_Q4_BORRADOR_FILTROS``) compiled in."""
    return tau_installed() and bool(_state.filters)


def install(sampler, vllm_config) -> None:
    """Wraps ``DFlash2Speculator._sample_path`` and ``propose`` in this process.

    With ``VLLM_Q4_VIVO`` (borrador vivo) the walk is installed even with both
    options off (``PENALTIES`` and ``FILTERS`` compiled out: the same bits as
    ``_selector_walk_kernel``), to apply the per-request tau (``TAU``)."""
    global _state
    penalties = bool(envs.VLLM_Q4_BORRADOR_PENAL)
    filters = bool(envs.VLLM_Q4_BORRADOR_FILTROS)
    vivo = bool(envs.VLLM_Q4_VIVO)
    if not (penalties or filters or vivo):
        return
    from vllm.idiotsavant import opciones

    tree = bool(opciones.actual().tree_drafting)
    check(vllm_config, penalties, filters, tree, vivo)
    device = sampler.penalties_state.output_bin_counts.device
    _state = _State(sampler, penalties, filters, device)
    _state.vivo = vivo
    from vllm.idiotsavant import hoja_unica_q4

    if hoja_unica_q4.activa():
        if not filters:
            raise RuntimeError("VLLM_Q4_ARBOL_HOJA_UNICA: pide los filtros del "
                               "borrador (VLLM_Q4_BORRADOR_FILTROS=1): sin ellos "
                               "ningun paso queda con un solo candidato")
        _state.alt2 = hoja_unica_q4.reservar(
            sampler.sampling_states.max_num_reqs, device)
        logger.info("[Q4 BORRADOR MUESTREO] dispositivo %s: segundo candidato sin "
                    "filtros por paso (VLLM_Q4_ARBOL_HOJA_UNICA)", device.index)

    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as m

    cls = m.DFlash2Speculator
    if not getattr(cls, "_q4_walk", False):
        propose0 = cls.propose

        def propose(self, *args, **kwargs):
            st = _state
            assert st is not None
            copy_params(st.sampler, st.params, st.top_k)
            out = propose0(self, *args, **kwargs)
            report(st)
            return out

        def _sample_path(self, candidate_ids, scores, num_reqs):
            st = _state
            assert st is not None
            ps = st.sampler.penalties_state
            if st.first_walk:
                st.first_walk = False
                logger.info("[Q4 BORRADOR MUESTREO] dispositivo %s: primer recorrido "
                            "propio (%d pedidos, K=%d, %d pasos)", st.device.index,
                            num_reqs, self.selector_top_k,
                            self.num_speculative_steps)
            tau = minp = None
            if st.vivo:
                # [Q4 vivo] fixed-address per-request tau, armed before each
                # propose outside the graph (vivo/control.py, Vivo.armar)
                from vllm.idiotsavant.vivo import control as vivo_control

                v = vivo_control.actual()
                if v is None:
                    raise RuntimeError("VLLM_Q4_VIVO: the draft walk runs before "
                                       "the borrador vivo state exists")
                tau, minp = v.tau_req, v.minp_req
                if v.corr is not None:
                    # [Q4 vivo] capa correctora: pares + tau T g (float32), mismos
                    # valores con la ranura 0 (vivo/corrector.py)
                    scores = v.corr.aplicar(self, v, candidate_ids, scores, num_reqs)
            walk(scores, candidate_ids, self.sample_pos, self.sample_idx_mapping,
                 self.temperature, self.seeds, self.draft_tokens,
                 self._selector_scores, st.params, st.top_k, ps.prompt_bin_mask,
                 ps.output_bin_counts, st.stats, num_reqs,
                 self.num_speculative_steps,
                 self.selector_top_k, self.draft_logits is not None,
                 self.use_fp64_gumbel, st.penalties, st.filters, tau, minp)
            if st.alt2 is not None:
                # [Q4 arbol] VLLM_Q4_ARBOL_HOJA_UNICA: el segundo candidato de cada
                # paso por el puntaje antes de los filtros (hoja_unica_q4)
                from vllm.idiotsavant import hoja_unica_q4

                hoja_unica_q4.segundo(
                    scores, candidate_ids, self.draft_tokens,
                    self.sample_idx_mapping, st.params, ps.prompt_bin_mask,
                    ps.output_bin_counts, st.alt2, num_reqs,
                    self.num_speculative_steps, self.selector_top_k, st.penalties)

        cls.propose, cls._sample_path = propose, _sample_path
        cls._q4_walk = True
    logger.info(describe(device, penalties, filters,
                         vllm_config.speculative_config.draft_sample_method, tree))
    if vivo:
        logger.info("[Q4 BORRADOR MUESTREO] dispositivo %s: tau por pedido del "
                    "borrador vivo en el recorrido", device.index)
