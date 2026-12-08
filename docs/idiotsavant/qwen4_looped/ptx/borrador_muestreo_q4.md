# DFlash2 draft walk with penalties and filters: PTX review

Review of 2026-12-08. CPU only: nothing here was measured on the GPU. Counts and costs
are labeled as such; times are estimates.

## What was reviewed

- Kernels: `_walk_q4_kernel` and `_copy_params_kernel` of
  `vllm/idiotsavant/borrador_muestreo_q4.py` (Triton), and for comparison the original
  `_selector_walk_kernel` of `vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py`.
- Tool: `tools/idiotsavant/qwen4_looped/ptx_triton_q4.py`, through the panel
  (`lanzar_q4.py herramienta ptx_triton --fondo`). It compiles with
  `triton.compile(ASTSource(...), target=GPUTarget("cuda", 86, 32))` and runs
  `ptxas -v --gpu-name=sm_86` on each PTX.
- Shape: K = 16 candidates (`selector_top_k`), 7 steps (`num_speculative_tokens` of
  `servir_q4.sh`), `BLOCK_S` 8, one warp (`num_warps=1`, as the original).
- Files, next to this note, written by the tool and not edited:

| variant | file | lines | PTX instructions | FP | registers | spill / stack | barriers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original walk, greedy | `borrador_muestreo_q4_original_sm86.ptx` | 457 | 82 | 3 | 21 | 0 / 0 | 0 |
| original walk, probabilistic | `borrador_muestreo_q4_original_sorteo_sm86.ptx` | 1024 | 368 | 48 | 46 | 0 / 0 | 0 |
| penalties, greedy draft (what `--borrador-penal` runs with `servir_q4.sh` today) | `borrador_muestreo_q4_penal_greedy_sm86.ptx` | 830 | 256 | 14 | 49 | 0 / 0 | 1 |
| penalties + filters, probabilistic draft | `borrador_muestreo_q4_penal_filtros_sorteo_sm86.ptx` | 3078 | 1467 | 299 | 128 | 0 / 0 | 1 |
| parameter copy | `borrador_muestreo_q4_copia_sm86.ptx` | 682 | 278 | 0 | 38 | 0 / 0 | 0 |

(Instruction counts are the tool's static count of the PTX body, unrolled by the
compiler; not executed instructions. "barriers" is what `ptxas` reports: one named
barrier, `bar.sync 0`, used by every shared-memory transpose.)

## Before and after the filter rewrite and the counters

Two changes since the first review: the four filters gate on their options through
`tl.where` thresholds instead of `block & scalar` (Triton's interpreter, the CPU test,
mistypes a scalar predicate from a float comparison when it is splatted; see the
kernel's docstring), and the walk counts, per request, the rows walked and the rows
where the penalties or the filters changed a score.

| variant | lines | instructions | FP | registers | barriers |
| --- | --- | --- | --- | --- | --- |
| penalties, greedy: before | 731 | 217 | 14 | 48 | 1 |
| penalties, greedy: after | 830 | 256 | 14 | 49 | 1 |
| penalties + filters, probabilistic: before | 2952 | 1437 | 309 | 128 | 1 |
| penalties + filters, probabilistic: after | 3078 | 1467 | 299 | 128 | 1 |

The original walks and the copy did not change (457/82, 1024/368, 682/278).

What changed, read line by line in the new files:

- Greedy, +39 instructions, all from the counters (the filters are compiled out):
  - 352–385, per step: `setp.neu.f32 %p20, penalized, raw` (352), `selp 1/0`, a
    4-round `shfl.bfly` + `add.s32` sum over the warp (357–378), `> 0`, and
    `add.s32 %r114` (385): the per-request register `pen_rows`.
  - 490–525, once after the loop: lanes 0–3 pick `which` = lane & 3; `which == 0`
    stores 7 (the steps, a constant), `which == 1` the register `pen_rows`, `which ==
    2` the constant 0 (`fil_rows` folds to 0 without filters). One `ld.global.b64`
    and one `st.global.b64` of `stats[req, which]`, predicated on `valid & which != 3`
    (510) and, for the store, on lanes 0–3 only (521–523): no two lanes write the
    same address, no atomics.
  - 350 is still `selp.f32 %r35, penalized, raw, %p10` with `%p10 = valid & use_pen`
    (113): with neutral parameters the score that reaches the argmax and the store is
    the loaded register, bit for bit. (Register names moved: `%p9` is now `valid`,
    recomputed at 160; it was `use_pen` before.)
- Probabilistic with filters, +30 instructions and −10 FP:
  - min_p (1229–1238): `%r21` is `log(min_p)` (hoisted, 234), `add.f32` with the
    max (1230), then `selp.f32 %r417, max + log(min_p), -inf, %p9` (1232, `%p9 = min_p
    > 0`, 157), and `setp.geu x, %r417` (1234, 1258–1265): `keep = alive & !(x <
    cut)`, unordered compares keep. Before it was a `setp.geu` against the sum and an
    `or` with `min_p <= 0`.
  - top_k (1476–1505): `setp.lt.s32 greater, %r18` (`%r18` = the request's top_k,
    153) and `and.pred` with keep. The `use_top_k` predicate is gone: `greater` is a
    count of at most 15. The row sums still go through shared memory; the compiler
    emits the transpose twice with the same data and address (1477–1494), one
    `bar.sync` + 2 `st.shared.v4` + `ld.shared` that a hand kernel would not have.
  - top_p (2088–2094): `%r22 = selp.f32 1 - top_p, -1.0, %p11` hoisted before the
    loop (251, `%p11 = top_p < 1`), then `setp.gtu.f32 cum, %r22` (2089), `or` with
    `last` (2091), `and` with keep (2093): `keep & !(cum <= limit & !last)`.
  - final (2095–2098): `xor.pred alive, keep` (= alive & !keep, since keep implies
    alive), `selp.f32 -inf, penalized` (2097) and `selp.f32 %r921, that, penalized,
    %p2` with `%p2` = filtering (225). **`%r921` is the value that goes both to the
    Gumbel draw and to the realized-score store**: the stored q is the distribution
    the token was drawn from, as before.
  - counters: `pen_rows` at 1157–1188 (as in the greedy variant), `fil_rows` at
    2100–2131 (`setp.neu %r921, penalized`, a 4-round sum, `> 0`); the store at
    2541–2579, the same as the greedy one with `which == 2` storing `fil_rows`.
  - FP count: 10 fewer. The gates are now selects of values computed before the loop
    (`%r21`, `%r22`); the diff was not traced instruction by instruction to account
    for each of the 10.

## Penalties, greedy draft (`penal_greedy`, read line by line)

- 41–113: parameters. `req_state` (one load, 68), then `rep`, `freq`, `pres` from the
  fixed `params` buffer, each predicated on `valid` (`%p1`), with the neutral value as
  the default (`mov.b32 %r6, 1065353216` = 1.0 for rep, 0 for the others).
- 104–113: `use_pen = valid & (rep != 1 | freq != 0 | pres != 0)` (`%p10`). The loads
  of the request state below are predicated on `%p10`: with neutral parameters there
  is no memory traffic to `output_bin_counts` or `prompt_bin_mask`.
- 155–202, per step: the 16 scores (one fp32 per lane, `-inf` default, 168) and the
  16 candidate ids (int64, the lane's own plus the four the count needs, 186–202).
- 210: `output_bin_counts[req, id]`, int32, predicated on `%p10`.
- 213–296: the count of earlier drafted tokens: `setp.eq.b64` of the ids against the
  `drafted` register vector, a butterfly sum of `shfl` per column, then one
  `st.shared.v4` / `ld.shared` to transpose (the only use of shared memory, and the
  `bar.sync 0` that `ptxas` reports as 1 barrier; with one warp it does not wait on
  anyone).
- 316–326: the prompt bit: word load predicated on `%p10`, `shr.u32` by `id % 32`,
  `and 1`.
- 328–350: the penalty, in the same order and with the same operations as
  `_penalties_kernel`: `scale` select, `div.full.f32 1/scale` (334; Triton's `/`, the
  same instruction the target kernel's `1.0 / scale` compiles to), select by `score >
  0`, `mul`, select by `use_rep` (`%p2`), `fma.rn` with `-freq` and the count (344),
  `fma.rn` with `-pres` and `count > 0` (348), then the select of line 350 above.
- 352–385: the counter (above).
- 388–457: the argmax, identical to the original: 4 rounds of `shfl` of value and
  index, ties to the lower index.
- 463: store of the realized scores, the value `%r35`.
- 466–482: token load, store, and `drafted[step] = token` (`selp.b64`).
- 490–525: the counter store (above).
- No host exchange is possible from a kernel; no atomics; no `local` memory; no FP
  besides the penalty arithmetic (14 FP instructions in all).

Floating point. The penalty is the target's expression and the same instructions as
the target kernel compiled by the same Triton: `div.full.f32` for `1.0 / scale`,
`mul.f32`, `fma.rn.f32` for `-= freq * counts` and `-= pres * mask` (the compiler fuses
the multiply and the subtraction in both kernels). The draft scores are not the
target's logits, so this is "the same function", not "the same numbers".

## Penalties + filters, probabilistic draft (`penal_filtros_sorteo`, read line by line)

- 39–251: parameters as above plus `top_p`, `min_p` and the request's `top_k` (int32
  buffer, default 16 when not valid), `log(min_p)` (`__nv_logf` inlined, an
  `fma.rn.ftz` polynomial with the `inf`/NaN branch, not `lg2.approx`), and the
  hoisted `filtering` (`%p2`, 225), `1/T` guard (`%r19`, 226), `log(min_p)` (`%r21`,
  234) and top_p limit (`%r22`, 251). The Philox key schedule is hoisted out of the 7
  steps by the compiler.
- 455–866, per step: score loads (the lane's own column plus its 8 matrix rows),
  candidate-id loads, `output_bin_counts` loads (predicated on valid & use_pen), and
  the drafted-token count, as in the greedy variant, for 9 values.
- 875–1159: prompt bit and penalty, 9 copies of the greedy sequence.
- 1157–1188: `pen_rows`.
- 1190–1203: `x = s / T` (`div.full.f32`) and `alive`.
- 1205–1275: min_p (above).
- 1284–1505: top_k: `greater` = row sums of `x[j] > x[i]` (8 rows per lane, `shfl`
  rounds, transposes through shared memory), then the cut (above).
- 1508–1600: top_p softmax: max (4 `shfl`), `ex2.approx.f32` of `(x - max) *
  log2(e)` (1553–1554, Triton's `tl.exp`), sum (4 `shfl`), `div.full.f32`.
- 1600–2087: the ascending cumulative sum with ties broken by index and the count of
  later elements for "never the last one", each a row reduction with a transpose
  through shared memory.
- 2088–2098: the top_p cut and the final select (above).
- 2100–2131: `fil_rows`.
- 2133 to the end of the loop: the Gumbel noise, the same code as the original
  probabilistic walk: `temp == 0` skips it, Philox rounds (`mul.hi.u32`, `xor`, the
  key constants), `u` from the int32, `log1p` inlined, the outer `log`, `logits / T`
  (`gumbel_noised_argmax`'s own division), `+ noise`, and the argmax; then the stores
  and the `drafted` update as in the greedy variant.
- 2541–2579: the counter store.

Floating point that differs from the target's filters (does not affect exactness, only
how close the draft distribution is to the filtered target):

- top_p's softmax uses `ex2.approx.f32` and `div.full.f32`; the target's
  `apply_top_k_top_p` uses torch's softmax. A candidate whose cumulative probability
  sits within a few ulp of `1 - top_p` can be kept by one and dropped by the other.
- min_p and top_p compare `x = s / T` computed with `div.full.f32`; the target divides
  the logits in `_temperature_kernel`.
- min_p's max is over the K candidates; the target's is over the whole vocabulary. When
  the target's argmax is not among the candidates the draft keeps more.
- `log(min_p)` is `__nv_logf`, the target's min_p (`sample/min_p.py`) is the same form
  (`x < max + log(min_p)`), compiled by the same Triton.
- top_p at 1 is "off" here (the limit is -1). vLLM's sampler skips top_p when no
  request in the batch uses it; in a batch where another request does, it runs this
  request with p = 1 and drops the candidates whose cumulative mass is exactly 0.
  Those have probability 0, so the distribution is the same (the CPU test checks it).

None of this touches exactness: the rejection reads back the stored `s`, whatever the
filter decided.

## Parameter copy (`copia`)

6 loads and 6 stores of 4 bytes per request, 1024 per program, 4 warps, no FP. With
`max_num_reqs` 256 or less it is one program. It runs outside the graph, in the
`propose` wrapper, as `prepare_dflash_inputs` copies temperature and seeds.

## Counters on the host

Every 32 `propose` calls the wrapper sums `stats` over the request slots
(`torch.sum(stats, 0, out=total)`, one small kernel), copies the 3 int64 to pinned
memory with `non_blocking=True` and records an event; at a later call, if
`event.query()` says it finished, it logs the line. No `.item()`, no `.cpu()`, no
synchronize; skipped while a graph is being captured. The line can lag ~64 steps.

## Cost per step (estimate, not measured)

- Original greedy walk: 7 steps of one load, one 4-round argmax and two stores; the
  loop is a chain of dependent global loads (`previous` selects the next row), so it is
  latency-bound: about 7 × (L2 load ~0.3–0.5 µs) ≈ 2–4 µs per step of the draft.
- `--borrador-penal`, greedy draft (what `servir_q4.sh` serves): two more dependent
  loads per step (counts, prompt word, both after the candidate ids) and ~14 more
  `shfl` rounds (10 for the count, 4 for the counter): estimate +2–4 µs per draft
  step, plus one launch of the copy (~2–3 µs, outside the graph) and, every 32 steps,
  a sum and a 24-byte copy. With neutral parameters the loads are predicated off: only
  the `shfl` rounds remain (estimate < 1 µs).
- `--borrador-filtros` with a probabilistic draft: about 40 dependent `shfl` rounds
  and 5 shared-memory transposes per step on top of the penalties: estimate +5–10 µs
  per draft step.
- Against a step of ~10 ms these are 0.05–0.15 %; whether the acceptance gain pays for
  it is what the model run has to show.

## Pending

- Placa: none of this ran on the GPU. A GPU test that compares this walk against the
  original with neutral parameters (bitwise) is not written; the CPU test does it under
  the Triton interpreter (`tests/idiotsavant/test_borrador_muestreo_q4_cpu.py`), which
  does not run this PTX.
- The libdevice `log1p` of the Gumbel noise is replaced by `log(1 + x)` in the CPU
  test (the interpreter has no libdevice); the PTX above uses the real one, the same
  for the original walk and this one.
- The duplicated top_k transpose (1477–1494) costs one extra shared-memory round per
  step; left as the compiler emits it.
