# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable

import numpy as np
import torch

from vllm.config.model import LogprobsMode
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

logger = init_logger(__name__)

CHUNK_SIZE = 1024
# Cap rows x k per torch.topk call, whose workspace grows with both (~5.5 GiB
# for 1024 rows at a 152k vocab). Only splits chunks when k is very large.
# Port of upstream #64914.
TOPK_MAX_ELEMENTS = 64 << 20

# [prompt_logprobs por memoria libre] The prompt logits are not covered by the
# memory profile (profile_run computes one logits row per request), so a fixed
# chunk of CHUNK_SIZE rows can OOM-kill the engine at a high
# gpu_memory_utilization. The chunk is sized from the memory free at that
# moment instead; below MIN_CHUNK_SIZE rows the request fails on its own.
MIN_CHUNK_SIZE = 16
# Full-vocab logits buffers alive at once inside logits_fn: the TP-local shard,
# the all-gather output and its rearranged copy (tensor_model_parallel_all_gather
# along the last dim).
_LOGITS_COPIES = 3
# Fraction of the measured free memory a chunk may use, plus a fixed reserve
# for allocator rounding and small allocations made meanwhile.
_FREE_MEMORY_FRACTION = 0.8
_FREE_MEMORY_RESERVE = 64 << 20


class PromptLogprobsWorker:
    def __init__(
        self,
        max_num_reqs: int,
        logprobs_mode: LogprobsMode = "raw_logprobs",
        vocab_size: int = 0,
        logits_dtype: torch.dtype = torch.float32,
    ):
        self.max_num_reqs = max_num_reqs
        self.logprobs_mode = logprobs_mode
        # [prompt_logprobs por memoria libre] to estimate bytes per logits row.
        self.vocab_size = vocab_size
        self.logits_itemsize = logits_dtype.itemsize

        self.uses_prompt_logprobs = np.zeros(self.max_num_reqs, dtype=bool)
        self.num_prompt_logprobs = np.zeros(self.max_num_reqs, dtype=np.int32)
        # req_idx -> list of in-progress LogprobsTensors
        self.in_progress_prompt_logprobs: dict[str, list[LogprobsTensors]] = {}
        # [prompt_logprobs por memoria libre] Requests whose prompt logprobs
        # could not be computed; drained into ModelRunnerOutput.failed_req_ids.
        self.failed_req_ids: set[str] = set()
        self.logged_small_chunk = False

    def add_request(self, req_id: str, req_idx: int, sampling_params: SamplingParams):
        uses_prompt_logprobs = sampling_params.prompt_logprobs is not None
        self.uses_prompt_logprobs[req_idx] = uses_prompt_logprobs
        self.num_prompt_logprobs[req_idx] = sampling_params.prompt_logprobs or 0
        if uses_prompt_logprobs:
            self.in_progress_prompt_logprobs[req_id] = []

    def remove_request(self, req_id: str) -> None:
        self.in_progress_prompt_logprobs.pop(req_id, None)

    def pop_failed_req_ids(self) -> set[str] | None:
        # [prompt_logprobs por memoria libre]
        if not self.failed_req_ids:
            return None
        failed, self.failed_req_ids = self.failed_req_ids, set()
        return failed

    def _fail_requests(
        self, input_batch: InputBatch, needs_prompt_logprobs: np.ndarray, reason: str
    ) -> None:
        # [prompt_logprobs por memoria libre] The scheduler finishes these
        # requests with FINISHED_ERROR; later steps skip their prompt logprobs.
        req_ids = [
            req_id
            for i, req_id in enumerate(input_batch.req_ids)
            if needs_prompt_logprobs[i]
        ]
        for i in np.flatnonzero(needs_prompt_logprobs):
            self.uses_prompt_logprobs[input_batch.idx_mapping_np[i]] = False
        for req_id in req_ids:
            self.in_progress_prompt_logprobs.pop(req_id, None)
        self.failed_req_ids.update(req_ids)
        logger.error(
            "Failing request(s) %s: prompt logprobs over %d tokens %s. The "
            "request fails instead of risking an out-of-memory error that "
            "would stop the engine.",
            req_ids,
            input_batch.num_tokens,
            reason,
        )

    def compute_prompt_logprobs(
        self,
        logits_fn: Callable[[torch.Tensor], torch.Tensor],
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        # [max_num_reqs, max_model_len]
        all_token_ids: torch.Tensor,
        # [max_num_reqs]
        num_computed_tokens: torch.Tensor,
        # [max_num_reqs]
        prompt_lens: np.ndarray,
    ) -> dict[str, LogprobsTensors]:
        idx_mapping_np = input_batch.idx_mapping_np
        needs_prompt_logprobs = self.uses_prompt_logprobs[idx_mapping_np]
        if not np.any(needs_prompt_logprobs):
            # Common case: No request asks for prompt logprobs.
            return {}

        num_prompt_logprobs = self.num_prompt_logprobs[idx_mapping_np]
        prompt_lens = prompt_lens[idx_mapping_np]
        computed_prefill = input_batch.num_computed_prefill_tokens_np
        includes_prompt = computed_prefill < prompt_lens
        # NOTE(woosuk): If the request was resumed after preemption, its prompt
        # logprobs must have been computed before preemption. Skip.
        resumed_after_prompt = prompt_lens < input_batch.prefill_len_np
        needs_prompt_logprobs &= includes_prompt & ~resumed_after_prompt
        if not np.any(needs_prompt_logprobs):
            return {}

        # get the maximum number in this batch
        requested_num_prompt_logprobs = num_prompt_logprobs[needs_prompt_logprobs]
        max_num_prompt_logprobs = (
            -1
            if np.any(requested_num_prompt_logprobs == -1)
            else int(requested_num_prompt_logprobs.max())
        )

        # Get the prompt logprobs token_ids.
        prompt_logprobs_token_ids = get_prompt_logprobs_token_ids(
            input_batch.num_tokens,
            input_batch.query_start_loc,
            input_batch.idx_mapping,
            num_computed_tokens,
            all_token_ids,
        )
        # [prompt_logprobs por memoria libre]
        num_tokens = input_batch.num_tokens
        requested_num = (
            self.vocab_size
            if max_num_prompt_logprobs == -1
            else max_num_prompt_logprobs
        )
        bytes_per_row, fixed_bytes = estimate_prompt_logprobs_bytes(
            num_tokens, requested_num, self.vocab_size, self.logits_itemsize
        )
        chunk_size, available_bytes = _select_chunk_size_for(
            hidden_states.device, num_tokens, bytes_per_row, fixed_bytes
        )
        # Every TP rank must run the same chunks: logits_fn all-gathers.
        chunk_size = _min_across_tp(chunk_size)
        if chunk_size == 0:
            self._fail_requests(
                input_batch,
                needs_prompt_logprobs,
                f"needs at least {min(MIN_CHUNK_SIZE, num_tokens)} rows of "
                f"{bytes_per_row / 2**20:.1f} MiB plus {fixed_bytes / 2**20:.1f} "
                f"MiB of outputs; "
                f"{(available_bytes or 0) / 2**20:.0f} MiB free on this rank",
            )
            return {}
        if chunk_size < min(CHUNK_SIZE, num_tokens) and not self.logged_small_chunk:
            self.logged_small_chunk = True
            logger.info(
                "Prompt logprobs chunk reduced to %d rows (%.0f MiB free on this "
                "rank); logged once.",
                chunk_size,
                (available_bytes or 0) / 2**20,
            )
        try:
            prompt_token_ids, prompt_logprobs, prompt_ranks = (
                compute_prompt_logprobs_with_chunking(
                    prompt_logprobs_token_ids,
                    hidden_states[:num_tokens],
                    logits_fn,
                    max_num_prompt_logprobs,
                    self.logprobs_mode,
                    chunk_size=chunk_size,
                )
            )
        except torch.OutOfMemoryError:
            # Safe only without TP: with TP the other ranks are left waiting in
            # the all-gather of the next chunk, so the engine cannot go on.
            if _tp_world_size() > 1:
                raise
            self._fail_requests(
                input_batch,
                needs_prompt_logprobs,
                f"ran out of device memory with chunks of {chunk_size} rows",
            )
            return {}

        pos_after_step = computed_prefill + input_batch.num_scheduled_tokens
        is_prompt_chunked = pos_after_step < prompt_lens

        query_start_loc_np = input_batch.query_start_loc_np
        prompt_logprobs_dict: dict[str, LogprobsTensors] = {}
        for i, req_id in enumerate(input_batch.req_ids):
            if not needs_prompt_logprobs[i]:
                continue

            req_is_prompt_chunked = is_prompt_chunked[i]
            req_num_prompt_logprobs = int(num_prompt_logprobs[i])
            start_idx = query_start_loc_np[i]
            end_idx = query_start_loc_np[i + 1]
            assert start_idx < end_idx, (
                f"start_idx ({start_idx}) >= end_idx ({end_idx})"
            )
            if not req_is_prompt_chunked:
                end_idx -= 1

            width = (
                prompt_logprobs.shape[1]
                if req_num_prompt_logprobs == -1
                else req_num_prompt_logprobs + 1
            )
            # no logprobs if start_idx >= end_idx
            logprobs = (
                None
                if start_idx >= end_idx
                else LogprobsTensors(
                    logprob_token_ids=prompt_token_ids[start_idx:end_idx, :width],
                    logprobs=prompt_logprobs[start_idx:end_idx, :width],
                    selected_token_ranks=prompt_ranks[start_idx:end_idx],
                )
            )

            prompt_logprobs_list = self.in_progress_prompt_logprobs[req_id]
            if logprobs is not None and (req_is_prompt_chunked or prompt_logprobs_list):
                prompt_logprobs_list.append(logprobs)
            if req_is_prompt_chunked:
                # Prompt is chunked. Do not return the logprobs yet.
                continue

            if prompt_logprobs_list:
                # Merge the in-progress logprobs.
                logprobs = LogprobsTensors.cat(prompt_logprobs_list)
                prompt_logprobs_list.clear()

            if logprobs is None:
                continue

            prompt_logprobs_dict[req_id] = logprobs
        return prompt_logprobs_dict


@triton.jit
def _prompt_logprobs_token_ids_kernel(
    prompt_logprobs_token_ids_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)

    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - query_start

    num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)
    for i in range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        # NOTE(woosuk): We should shift the pos by one
        # because the logprob is computed for the next token.
        target_pos = num_computed_tokens + 1 + block
        token_ids = tl.load(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + target_pos,
            mask=mask,
        )
        tl.store(
            prompt_logprobs_token_ids_ptr + query_start + block, token_ids, mask=mask
        )


def get_prompt_logprobs_token_ids(
    num_tokens: int,
    query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    all_token_ids: torch.Tensor,
) -> torch.Tensor:
    token_ids = torch.empty(num_tokens, dtype=torch.int64, device=idx_mapping.device)
    num_reqs = idx_mapping.shape[0]
    _prompt_logprobs_token_ids_kernel[(num_reqs,)](
        token_ids,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_token_ids,
        all_token_ids.stride(0),
        BLOCK_SIZE=1024,
    )
    return token_ids


def compute_prompt_logprobs_with_chunking(
    prompt_token_ids: torch.Tensor,
    prompt_hidden_states: torch.Tensor,
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    num_prompt_logprobs: int,
    logprobs_mode: LogprobsMode = "raw_logprobs",
    chunk_size: int = CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Since materializing the full prompt logits can take too much memory,
    # we compute it in chunks. Outputs are preallocated instead of concatenated
    # (port of upstream #64841, keeping int64 token ids).
    assert chunk_size > 0
    num_tokens = prompt_token_ids.shape[0]
    token_ids: torch.Tensor | None = None
    scores: torch.Tensor | None = None
    ranks: torch.Tensor | None = None
    logits_mode = logprobs_mode in ("raw_logits", "processed_logits")
    prompt_token_ids = prompt_token_ids.to(torch.int64)
    for start_idx in range(0, num_tokens, chunk_size):
        end_idx = start_idx + chunk_size
        # NOTE(woosuk): logits_fn can be slow because it involves all-gather.
        prompt_logits = logits_fn(prompt_hidden_states[start_idx:end_idx])
        requested_num = (
            prompt_logits.shape[-1]
            if num_prompt_logprobs == -1
            else num_prompt_logprobs
        )
        rows_per_topk = max(1, TOPK_MAX_ELEMENTS // (requested_num + 1))
        for block_start in range(0, prompt_logits.shape[0], rows_per_topk):
            logits = prompt_logits[block_start : block_start + rows_per_topk]
            num_logits = len(logits)
            rows = slice(start_idx + block_start, start_idx + block_start + num_logits)
            result = compute_topk_scores(
                logits, requested_num, prompt_token_ids[rows], logits_mode=logits_mode
            )
            if num_logits == num_tokens:
                return (
                    result.logprob_token_ids,
                    result.logprobs,
                    result.selected_token_ranks,
                )
            if token_ids is None:
                size = num_tokens, result.logprobs.shape[1]
                token_ids = result.logprob_token_ids.new_empty(size)
                scores = result.logprobs.new_empty(size)
                ranks = result.selected_token_ranks.new_empty(num_tokens)
            assert scores is not None and ranks is not None
            token_ids[rows] = result.logprob_token_ids
            scores[rows] = result.logprobs
            ranks[rows] = result.selected_token_ranks
            # Free each block's results before ranking the next.
            del result
        del prompt_logits, logits

    assert token_ids is not None and scores is not None and ranks is not None
    return token_ids, scores, ranks


# [prompt_logprobs por memoria libre]
def estimate_prompt_logprobs_bytes(
    num_tokens: int, num_logprobs: int, vocab_size: int, logits_itemsize: int
) -> tuple[int, int]:
    """Upper bound of the device memory prompt logprobs take.

    Returns:
        (bytes per chunk row, bytes of the outputs for all num_tokens rows).
    """
    # One output row: int64 token ids, fp32 scores (and the logits gathered
    # before the fp32 cast in logits mode), int64 rank.
    out_row = (num_logprobs + 1) * (8 + 4 + logits_itemsize) + 8
    per_row = (
        _LOGITS_COPIES * vocab_size * logits_itemsize
        # torch.topk values and int64 indices
        + num_logprobs * (logits_itemsize + 8)
        # the chunk's own result before it is copied into the outputs
        + out_row
    )
    return per_row, num_tokens * out_row


def select_prompt_logprobs_chunk_size(
    num_tokens: int,
    bytes_per_row: int,
    fixed_bytes: int,
    available_bytes: int | None,
) -> int:
    """Rows per logits chunk, or 0 if not even the minimum chunk fits.

    available_bytes None means no limit (not a CUDA device).
    """
    max_rows = min(CHUNK_SIZE, num_tokens)
    if available_bytes is None:
        return max_rows
    usable = (
        int(available_bytes * _FREE_MEMORY_FRACTION)
        - _FREE_MEMORY_RESERVE
        - fixed_bytes
    )
    rows = min(max_rows, max(usable, 0) // max(bytes_per_row, 1))
    if rows < min(MIN_CHUNK_SIZE, num_tokens):
        return 0
    return rows


def available_device_memory(device: torch.device) -> int | None:
    """Free device memory in bytes, None if device is not CUDA.

    A lower bound of what a new allocation can get: blocks cached by the
    allocator are not counted, since some belong to CUDA graph pools or are
    holes in segments still in use (see _select_chunk_size_for).
    """
    if device.type != "cuda":
        return None
    free, _ = torch.cuda.mem_get_info(device)
    return free


def _select_chunk_size_for(
    device: torch.device, num_tokens: int, bytes_per_row: int, fixed_bytes: int
) -> tuple[int, int | None]:
    """Chunk size for device and the free bytes it was based on.

    If the free memory does not allow a full chunk, the allocator's unused
    cached blocks are released once and the free memory is measured again.
    Only prompt logprobs steps that are short of memory pay for it.
    """
    available_bytes = available_device_memory(device)
    chunk_size = select_prompt_logprobs_chunk_size(
        num_tokens, bytes_per_row, fixed_bytes, available_bytes
    )
    if available_bytes is not None and chunk_size < min(CHUNK_SIZE, num_tokens):
        torch.cuda.empty_cache()
        available_bytes = available_device_memory(device)
        chunk_size = select_prompt_logprobs_chunk_size(
            num_tokens, bytes_per_row, fixed_bytes, available_bytes
        )
    return chunk_size, available_bytes


def _tp_world_size() -> int:
    from vllm.distributed.parallel_state import (
        get_tp_group,
        model_parallel_is_initialized,
    )

    if not model_parallel_is_initialized():
        return 1
    return get_tp_group().world_size


def _min_across_tp(value: int) -> int:
    if _tp_world_size() == 1:
        return value
    from vllm.distributed.parallel_state import get_tp_group

    tensor = torch.tensor([value], dtype=torch.int64)
    torch.distributed.all_reduce(
        tensor, op=torch.distributed.ReduceOp.MIN, group=get_tp_group().cpu_group
    )
    return int(tensor.item())
