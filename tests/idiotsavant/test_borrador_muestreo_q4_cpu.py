# SPDX-License-Identifier: Apache-2.0
"""DFlash2 draft walk with penalties and filters
(vllm/idiotsavant/borrador_muestreo_q4.py), on CPU with the real Triton kernels in
the interpreter (TRITON_INTERPRET=1, set here before anything imports Triton).

What it guarantees
------------------
* Neutral parameters (repetition 1, frequency 0, presence 0, min_p 0, top_k >= K,
  top_p 1), or temperature 0 for the filters: the walk gives the same tokens and the
  same realized scores, bit for bit, as ``_selector_walk_kernel`` of
  dflash2/speculator.py, with the options compiled in or out, greedy or sampled.
* Same seeds, same draft; the noise still comes from (seed, position, token id).
* Penalties: the realized scores are, bit for bit, what vLLM's own
  ``_penalties_kernel`` gives on those candidates, counting the tokens drafted at the
  earlier steps of the walk like the verification rows do.
* Filters: the kept candidates are the ones vLLM's ``apply_min_p`` and
  ``apply_top_k_top_p_pytorch`` keep on the K tempered scores; the drawn token is
  always a kept one. Also at the edges: min_p off, top_k >= K, top_p 1 with mass
  0 by underflow, ties at the cut, a row with one finite candidate.
* Counters: rows walked and rows the penalties or the filters changed, per request
  slot; the end-of-run row of the model test reads them.
* Exactness (the statistical test): the walk, the real ``_cache_draft_logits_kernel``
  and the real ``rejection_sample`` (standard and block verification, sampled and
  greedy draft) give output tokens distributed as the target, with and without the
  options; a q that is not the one the token was drawn from (the bug this design
  avoids) is caught by the same test.
* Wiring: off, nothing is installed and ``Qwen4ExpModelState.custom_sampler`` does
  not call the module; on, ``install`` wraps ``_sample_path`` and ``propose`` of
  DFlash2Speculator and the wrapped walk reads the speculator's buffers; startup
  errors for tree drafting, a non-DFlash2 draft and filters with a greedy draft; the
  ``llave borrador ...`` rows.

What it does not cover: libdevice's log1p in the Gumbel noise and in the residual
(the interpreter has no libdevice; log(1 + x) stands in for it, for every kernel
alike); the GPU (the kernels' PTX is read in
docs/idiotsavant/qwen4_looped/ptx/borrador_muestreo_q4.md), the CUDA graph replay
and the served model (the confirmation run, COMO_PROBAR.md).
"""

import os

os.environ["TRITON_INTERPRET"] = "1"

import pathlib  # noqa: E402
import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]
                       / "tools/idiotsavant/qwen4_looped"))

from vllm.idiotsavant import borrador_muestreo_q4 as bm  # noqa: E402
from vllm.triton_utils import tl, triton  # noqa: E402
from vllm.v1.sample.ops.topk_topp_sampler import (  # noqa: E402
    apply_top_k_top_p_pytorch,
)
from vllm.v1.worker.gpu.sample.min_p import apply_min_p  # noqa: E402
from vllm.v1.worker.gpu.sample.penalties import apply_penalties  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as d2  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (  # noqa: E402
    rejection_sample,
)

NEG = float("-inf")


@triton.jit
def _log1p(x):
    return tl.log(1.0 + x)


@pytest.fixture(autouse=True)
def _libdevice_in_the_interpreter(monkeypatch):
    """The interpreter does not map libdevice (``tldevice.log1p`` of the Gumbel
    noise and of the residual is None there): log(1 + x) in its place, for the
    original walk, this walk and the rejection alike."""
    from vllm.v1.worker.gpu.sample import gumbel
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils

    shim = SimpleNamespace(log1p=_log1p)
    monkeypatch.setattr(gumbel, "tldevice", shim)
    monkeypatch.setattr(rejection_sampler_utils, "tldevice", shim)


class Batch:
    """Inputs of one walk: R requests, S steps, K candidates, vocabulary V."""

    def __init__(self, R, S, K, V, seed, temperature, scores=None, cand=None):
        g = torch.Generator().manual_seed(seed)
        self.R, self.S, self.K, self.V = R, S, K, V
        self.scores = (torch.randn(R, S, K, K, generator=g) * 2 if scores is None
                       else scores.expand(R, S, K, K).contiguous())
        if cand is None:
            cand = torch.stack([torch.randperm(V, generator=g)[:K]
                                for _ in range(R * S)]).view(R, S, K)
        else:
            cand = cand.expand(R, S, K).contiguous()
        self.cand = cand.to(torch.int64)
        self.sample_pos = (torch.arange(S).repeat(R) + 51).to(torch.int64)
        self.idx = torch.arange(R, dtype=torch.int32).repeat_interleave(S)
        t = torch.as_tensor(temperature, dtype=torch.float32)
        self.temp = (t.expand(R) if t.ndim == 0 else t).contiguous()
        self.seeds = torch.randint(0, 2**62, (R,), generator=g, dtype=torch.int64)
        self.params = torch.zeros(bm.NUM_PARAMS, R, dtype=torch.float32)
        self.params[bm.REP] = 1.0
        self.params[bm.TOP_P] = 1.0
        self.top_k = torch.full((R,), V, dtype=torch.int32)
        self.prompt = torch.zeros(R, triton.cdiv(V, 32), dtype=torch.int32)
        self.counts = torch.zeros(R, V, dtype=torch.int32)
        self.stats = torch.zeros(R, 3, dtype=torch.int64)

    def in_prompt(self, r, token):
        bit = torch.tensor(1, dtype=torch.int32) << (token % 32)
        self.prompt[r, token // 32] |= bit

    def original(self, probabilistic):
        toks = torch.zeros(self.R, self.S, dtype=torch.int64)
        real = torch.full((self.R, self.S, self.K), float("nan"))
        d2._selector_walk_kernel[(self.R,)](
            self.scores, self.cand, self.sample_pos, self.idx, self.temp,
            self.seeds, toks, real, num_steps=self.S, top_k=self.K,
            BLOCK_K=triton.next_power_of_2(self.K),
            SAMPLE_PROBABILISTIC=probabilistic, USE_FP64=False, num_warps=1)
        return toks, real

    def mine(self, probabilistic, penalties, filters):
        toks = torch.zeros(self.R, self.S, dtype=torch.int64)
        real = torch.full((self.R, self.S, self.K), float("nan"))
        bm.walk(self.scores, self.cand, self.sample_pos, self.idx, self.temp,
                self.seeds, toks, real, self.params, self.top_k, self.prompt,
                self.counts, self.stats, self.R, self.S, self.K, probabilistic,
                False,
                penalties, filters)
        return toks, real

    def raw_rows(self, toks):
        """The unmodified score row of each step along the walked path."""
        rows = torch.empty(self.R, self.S, self.K)
        for r in range(self.R):
            prev = 0
            for s in range(self.S):
                rows[r, s] = self.scores[r, s, prev]
                hit = (self.cand[r, s] == toks[r, s]).nonzero()
                assert hit.numel() == 1
                prev = int(hit[0, 0])
        return rows


def _bits(t):
    return t.contiguous().view(torch.int32)


def _neutral_batch(temperature, seed=1):
    b = Batch(R=12, S=4, K=16, V=300, seed=seed, temperature=temperature)
    # State that the neutral parameters must ignore.
    g = torch.Generator().manual_seed(seed + 100)
    b.counts.random_(0, 3, generator=g)
    for r in range(b.R):
        for t in (0, 31, 32, 63, int(b.cand[r, 0, 0])):
            b.in_prompt(r, t)
    b.top_k[::2] = b.K  # top_k == K is no filter
    b.top_k[1::2] = 20
    return b


@pytest.mark.parametrize("probabilistic", [True, False])
@pytest.mark.parametrize("temperature", [0.0, 0.35, 0.7, 1.0])
@pytest.mark.parametrize("options", [(False, False), (True, False), (False, True),
                                     (True, True)])
def test_neutral_parameters_give_the_original_bits(probabilistic, temperature,
                                                   options):
    b = _neutral_batch(temperature)
    toks0, real0 = b.original(probabilistic)
    toks1, real1 = b.mine(probabilistic, *options)
    assert torch.equal(toks0, toks1)
    assert torch.equal(_bits(real0), _bits(real1))


def test_filters_do_nothing_at_temperature_zero():
    b = _neutral_batch(0.0)
    b.params[bm.MIN_P] = 0.3
    b.params[bm.TOP_P] = 0.5
    b.top_k[:] = 2
    toks0, real0 = b.original(True)
    toks1, real1 = b.mine(True, False, True)
    assert torch.equal(toks0, toks1)
    assert torch.equal(_bits(real0), _bits(real1))


def test_inert_rows_are_not_written():
    b = _neutral_batch(0.7)
    b.idx[: b.S] = -1
    b.params[bm.PRES] = 1.5
    toks, real = b.mine(True, True, True)
    assert torch.equal(toks[0], torch.zeros(b.S, dtype=torch.int64))
    assert torch.isnan(real[0]).all()


def test_same_seed_same_draft_and_the_seed_matters():
    b = _neutral_batch(0.7, seed=3)
    b.params[bm.PRES] = 1.5
    b.params[bm.MIN_P] = 0.05
    b.params[bm.TOP_P] = 0.9
    a1 = b.mine(True, True, True)
    a2 = b.mine(True, True, True)
    assert torch.equal(a1[0], a2[0]) and torch.equal(_bits(a1[1]), _bits(a2[1]))
    b.seeds = b.seeds + 1
    a3 = b.mine(True, True, True)
    assert not torch.equal(a1[0], a3[0])


def _penalty_batch(temperature, seed):
    b = Batch(R=16, S=5, K=16, V=200, seed=seed, temperature=temperature)
    g = torch.Generator().manual_seed(seed + 7)
    reps = torch.tensor([1.0, 1.05, 1.3, 0.8])
    freqs = torch.tensor([0.0, 0.0, 0.4, 0.0])
    press = torch.tensor([0.0, 1.5, 0.0, 2.0])
    high_bit = (31, 63, 95)  # bit 31 of a prompt word (a negative int32)
    pool = torch.tensor([t for t in range(b.V) if t not in high_bit])
    for r in range(b.R):
        b.params[bm.REP, r] = reps[r % 4]
        b.params[bm.FREQ, r] = freqs[(r // 4) % 4]
        b.params[bm.PRES, r] = press[(r + 1) % 4]
        # The same candidates at every step, so drafted tokens come back.
        rest = pool[torch.randperm(len(pool), generator=g)[: b.K - 1]]
        b.cand[r] = torch.cat([torch.tensor([high_bit[r % 3]]), rest])[None]
        b.in_prompt(r, high_bit[r % 3])
        for j in range(3, b.K, 3):
            b.in_prompt(r, int(b.cand[r, 0, j]))
        b.counts[r, b.cand[r, 0, 1::4]] = torch.randint(1, 4, (4,), generator=g,
                                                        dtype=torch.int32)
    return b


@pytest.mark.parametrize("probabilistic,temperature",
                         [(False, 0.0), (True, 0.0), (True, 0.7)])
def test_penalties_are_vllms_penalties_kernel(probabilistic, temperature):
    b = _penalty_batch(temperature, seed=5)
    toks, real = b.mine(probabilistic, True, False)
    rows = b.raw_rows(toks)
    R, S, V = b.R, b.S, b.V
    logits = torch.full((R * S, V), NEG)
    for r in range(R):
        for s in range(S):
            logits[r * S + s, b.cand[r, s]] = rows[r, s]
    # Verification layout: row s of a request counts the draft tokens of rows < s.
    token_ids = torch.zeros(R * S, dtype=torch.int64)
    for r in range(R):
        token_ids[r * S + 1: r * S + S] = toks[r, : S - 1]
    apply_penalties(
        logits, torch.arange(R, dtype=torch.int32).repeat_interleave(S), token_ids,
        torch.arange(S, dtype=torch.int32).repeat(R), b.params[bm.REP].contiguous(),
        b.params[bm.FREQ].contiguous(), b.params[bm.PRES].contiguous(), b.prompt,
        b.counts)
    expected = torch.stack([logits[r * S + s, b.cand[r, s]]
                            for r in range(R) for s in range(S)]).view(R, S, -1)
    assert torch.equal(_bits(real), _bits(expected))
    assert not torch.equal(_bits(real), _bits(rows)), "no penalty applied at all"
    repeated = sum(int((b.cand[r, s] == toks[r, :s, None]).any())
                   for r in range(R) for s in range(1, S))
    assert repeated > 0, "the drafted-token count was never exercised"
    if not probabilistic:
        best = expected.argmax(-1, keepdim=True)
        assert torch.equal(toks, torch.gather(b.cand, 2, best)[..., 0])


def test_filters_are_vllms_min_p_top_k_top_p():
    R, S, K = 48, 3, 16
    temps = torch.tensor([0.35, 0.7, 1.0])[torch.arange(R) % 3]
    b = Batch(R=R, S=S, K=K, V=500, seed=11, temperature=temps)
    top_ks = torch.tensor([1, 3, K, 20, 500, 5], dtype=torch.int32)
    top_ps = torch.tensor([1.0, 0.8, 0.95, 0.5])
    min_ps = torch.tensor([0.0, 0.06, 0.08, 0.3])
    for r in range(R):
        b.top_k[r] = top_ks[r % 6]
        b.params[bm.TOP_P, r] = top_ps[(r // 6) % 4]
        b.params[bm.MIN_P, r] = min_ps[(r // 2) % 4]
    toks, real = b.mine(True, False, True)
    rows = b.raw_rows(toks)
    n = R * S
    expanded = torch.arange(R, dtype=torch.int32).repeat_interleave(S)
    x = (rows.view(n, K) / temps.repeat_interleave(S)[:, None]).contiguous()
    apply_min_p(x, expanded, b.params[bm.MIN_P].contiguous())
    k = torch.clamp(b.top_k, max=K).repeat_interleave(S).to(torch.long)
    p = b.params[bm.TOP_P].repeat_interleave(S)
    kept = apply_top_k_top_p_pytorch(x, k, p).isfinite().view(R, S, K)
    assert torch.equal(real.isfinite(), kept)
    assert torch.equal(_bits(real[kept]), _bits(rows[kept]))
    drawn = (b.cand == toks[..., None]) & kept
    assert drawn.any(-1).all(), "a drawn token was filtered out"
    assert (~kept).sum() > n, "the filters removed almost nothing"


def _edge_rows(K):
    """(name, row of K scores, temperature, min_p, top_k, top_p) at the edges."""
    ramp = torch.linspace(2.0, -2.0, K)
    under = torch.full((K,), -200.0)
    under[3] = 0.0
    tie = torch.tensor([3.0, 1.0, 3.0, 0.5, 3.0, -1.0, 2.0, 0.0])[:K]
    tie_p = torch.tensor([0.0, 1.0, 1.0, -9.0, 1.0, -9.0, 2.0, -9.0])[:K]
    # Exactly at the min_p threshold: max 0 and log(0.5), as both kernels compute it.
    at_min_p = torch.tensor([0.0, -0.5, -2.0, -0.6, -3.0, -0.7, -1.0, -0.69])[:K]
    at_min_p[4] = torch.log(torch.tensor(0.5))
    one = torch.full((K,), NEG)
    one[5] = 2.0
    return [
        ("min_p off, top_p on", ramp, 1.0, 0.0, K, 0.7),
        ("min_p off, top_k on", ramp, 1.0, 0.0, 3, 1.0),
        ("top_k = K", ramp, 1.0, 0.2, K, 1.0),
        ("top_k > K", ramp, 1.0, 0.2, 1000, 0.9),
        ("top_p 1, mass 0 by underflow", under, 0.25, 0.0, 4, 1.0),
        ("top_p 1, underflow, min_p tiny", under, 0.25, 1e-30, K, 1.0),
        ("top_p < 1, underflow", under, 0.25, 0.0, K, 0.9),
        ("top_k tie at the cut", tie, 1.0, 0.0, 2, 1.0),
        ("min_p tie at the cut", at_min_p, 1.0, 0.5, K, 1.0),
        ("top_p tie at the cut", tie_p, 1.0, 0.0, K, 0.5),
        ("one finite, all filters", one, 0.7, 0.3, 2, 0.5),
        ("one finite, top_p only", one, 1.0, 0.0, K, 0.1),
    ]


def test_filters_match_vllm_at_the_edges():
    """Each option at its edge against vLLM's own min_p and top_k/top_p, row by row.
    An option at its neutral value goes to vLLM as None, as vLLM's sampler does
    when no request of the batch uses it (sample/states.py get_top_k_top_p,
    min_p.py ``min_p == 0``)."""
    K = 8
    edges = _edge_rows(K)
    R = len(edges)
    temps = torch.tensor([e[2] for e in edges])
    b = Batch(R=R, S=1, K=K, V=64, seed=5, temperature=temps)
    for r, (_, row, _, min_p, top_k, top_p) in enumerate(edges):
        b.scores[r] = row
        b.params[bm.MIN_P, r] = min_p
        b.top_k[r] = top_k
        b.params[bm.TOP_P, r] = top_p
    toks, real = b.mine(True, False, True)
    changed = 0
    for r, (name, row, t, min_p, top_k, top_p) in enumerate(edges):
        x = (row / t)[None].contiguous()
        apply_min_p(x, torch.zeros(1, dtype=torch.int32),
                    torch.tensor([min_p], dtype=torch.float32))
        k = None if top_k >= K else torch.tensor([top_k])
        p = None if top_p == 1.0 else torch.tensor([top_p], dtype=torch.float32)
        kept = apply_top_k_top_p_pytorch(x, k, p)[0].isfinite()
        mine = real[r, 0].isfinite()
        print(f"fila borrador borde {name}: vllm {kept.int().tolist()}, "
              f"recorrido {mine.int().tolist()}")
        if "top_p tie" in name:
            # vLLM's sort orders ties as it pleases, the walk by candidate index:
            # the same number of each value survives, the same distribution.
            assert torch.equal(real[r, 0][mine].sort().values,
                               row[kept].sort().values), name
        else:
            assert torch.equal(mine, kept), name
        if top_p == 1.0:
            # In a batch where another request uses top_p, vLLM runs this row with
            # p = 1 and drops the candidates whose cumulative mass is 0: only ones
            # whose probability is exactly 0, so the distribution is the same.
            x1 = (row / t)[None].contiguous()
            apply_min_p(x1, torch.zeros(1, dtype=torch.int32),
                        torch.tensor([min_p], dtype=torch.float32))
            kept1 = apply_top_k_top_p_pytorch(
                x1.clone(), k, torch.ones(1))[0].isfinite()
            extra = mine & ~kept1
            probs = torch.softmax(torch.where(mine, row / t, NEG), -1)
            assert torch.all(probs[extra] == 0), name
        assert torch.equal(_bits(real[r, 0][mine]), _bits(row[mine])), name
        assert mine[(b.cand[r, 0] == toks[r, 0]).nonzero()[0, 0]], name
        changed += int(not torch.equal(mine, row.isfinite()))
    assert changed >= 6, "the edge cases hardly filter: they would prove little"
    # Counters: one row walked per request; the filters changed exactly the rows
    # where a finite score went to -inf; no penalties.
    assert b.stats[:, 0].tolist() == [1] * R
    assert int(b.stats[:, 1].sum()) == 0
    assert int(b.stats[:, 2].sum()) == changed


def test_counters_count_the_rows_the_penalties_change():
    b = Batch(R=8, S=4, K=16, V=200, seed=3, temperature=0.7)
    b.mine(False, True, False)
    neutral = b.stats.clone()
    assert neutral[:, 0].tolist() == [b.S] * b.R
    assert int(neutral[:, 1:].sum()) == 0
    # A repetition penalty on every first-step candidate: that row changes in
    # every request, and the counters add up across walks.
    b.params[bm.REP] = 1.3
    for r in range(b.R):
        for t in b.cand[r, 0].tolist():
            b.in_prompt(r, t)
    b.mine(False, True, False)
    added = b.stats - neutral
    assert added[:, 0].tolist() == [b.S] * b.R
    assert all(1 <= n <= b.S for n in added[:, 1].tolist())
    assert int(added[:, 2].sum()) == 0


# ----------------------------------------------------------------------------
# Exactness: output distribution == target distribution.

V_S, K_S, STEPS, N_S, T_S = 12, 8, 2, 2000, 0.7


def _chi2(observed, probs):
    """Chi-square statistic and degrees of freedom, cells with expected < 5 pooled."""
    n = observed.sum()
    exp = probs.double() * n
    big = exp >= 5
    obs_c = torch.cat([observed[big].double(), observed[~big].double().sum()[None]])
    exp_c = torch.cat([exp[big], exp[~big].sum()[None]])
    if exp_c[-1] < 5:
        obs_c, exp_c = obs_c[:-1], exp_c[:-1]
        obs_c[-1] += observed[~big].sum()
        exp_c[-1] += exp[~big].sum()
    return float(((obs_c - exp_c) ** 2 / exp_c).sum()), len(exp_c) - 1


def _p_value(chi2, df):
    return float(torch.special.gammaincc(torch.tensor(df / 2.0, dtype=torch.float64),
                                         torch.tensor(chi2 / 2.0,
                                                      dtype=torch.float64)))


REP_S, FREQ_S, PRES_S = 1.3, 0.5, 1.5


def _penalize(logits, in_prompt, counts):
    """The penalties of _penalties_kernel, on pre-temperature logits [..., V]."""
    in_output = counts > 0
    scale = torch.where(in_prompt | in_output, REP_S, 1.0)
    logits = torch.where(logits > 0, logits / scale, logits * scale)
    return logits - FREQ_S * counts - PRES_S * in_output.float()


def _target_and_draft(penalties):
    """The target as the verification sees it: pre-temperature logits L (penalized
    with the request's state when ``penalties``; the second step also counts the
    first token), then softmax(L / T). The draft scores are the same L on the
    candidates plus noise, so the draft (penalized by the walk with the same
    state) tracks the target, greedy argmax included."""
    g = torch.Generator().manual_seed(2026)
    cand0 = torch.randperm(V_S, generator=g)[:K_S]
    cand1 = torch.randperm(V_S, generator=g)[:K_S]
    base1 = torch.randn(V_S, generator=g)
    base1[cand0] += 3.0
    base2 = torch.randn(V_S, V_S, generator=g)
    base2[:, cand1] += 3.0
    t3 = torch.log_softmax(torch.randn(V_S, generator=g), -1)
    l1, l2 = T_S * base1, T_S * base2
    s = torch.empty(STEPS, K_S, K_S)
    s[0] = l1[cand0][None, :] + 0.3 * torch.randn(K_S, K_S, generator=g)
    s[1] = l2[cand0][:, cand1] + 0.3 * torch.randn(K_S, K_S, generator=g)
    state = None
    if penalties:
        in_prompt = torch.zeros(V_S, dtype=torch.bool)
        in_prompt[cand0[0]] = True
        counts = torch.zeros(V_S)
        counts[cand0[1]] = 2
        counts[cand1[2]] = 1
        l1 = _penalize(l1, in_prompt, counts)
        l2 = _penalize(l2, in_prompt, counts + torch.eye(V_S))
        state = (in_prompt, counts)
    t1 = torch.log_softmax(l1 / T_S, -1)
    t2 = torch.log_softmax(l2 / T_S, -1)
    return (t1, t2, t3), s, torch.stack([cand0, cand1]), state


def _run(probabilistic, penalties, filters, block, sabotage=False, seed=77):
    (t1, t2, t3), s, cand, state = _target_and_draft(penalties)
    b = Batch(R=N_S, S=STEPS, K=K_S, V=V_S, seed=seed, temperature=T_S,
              scores=s[None], cand=cand[None])
    if penalties:
        b.params[bm.REP] = REP_S
        b.params[bm.FREQ] = FREQ_S
        # Sabotage: the draft is penalized with another presence than the target.
        b.params[bm.PRES] = 3.0 if sabotage else PRES_S
        in_prompt, counts = state
        for t in in_prompt.nonzero()[:, 0].tolist():
            b.prompt[:, t // 32] |= torch.tensor(1, dtype=torch.int32) << (t % 32)
        b.counts[:] = counts.to(torch.int32)
    if filters:
        b.params[bm.MIN_P] = 0.05
        b.params[bm.TOP_P] = 0.9
        b.top_k[:] = 3
    toks, real = b.mine(probabilistic, penalties, filters)
    draft_logits = None
    if probabilistic:
        if sabotage:
            # The bug the design avoids: drawn from the penalized scores, verified
            # against the unpenalized ones.
            real = b.raw_rows(toks)
        draft_logits = torch.full((N_S, STEPS, V_S), NEG)
        cached = torch.zeros(N_S, STEPS, K_S, dtype=torch.int64)
        d2._cache_draft_logits_kernel[(N_S * STEPS,)](
            draft_logits, cached, b.cand, real.contiguous(), b.idx,
            draft_logits.stride(0), draft_logits.stride(1), num_steps=STEPS,
            top_k=K_S, BLOCK_K=triton.next_power_of_2(K_S), num_warps=1)
    rows = STEPS + 1
    target = torch.empty(N_S, rows, V_S)
    target[:, 0] = t1
    target[:, 1] = t2[toks[:, 0]]
    target[:, 2] = t3
    drafted = torch.cat([torch.zeros(N_S, 1, dtype=torch.int64), toks], 1)
    sampled, num_sampled = rejection_sample(
        target.view(-1, V_S).contiguous(), draft_logits, drafted.view(-1),
        torch.arange(0, (N_S + 1) * rows, rows, dtype=torch.int32),
        (torch.arange(rows) + 50).repeat(N_S).to(torch.int64),
        torch.arange(N_S, dtype=torch.int32),
        torch.arange(N_S, dtype=torch.int32).repeat_interleave(rows),
        torch.arange(rows, dtype=torch.int32).repeat(N_S),
        b.temp, b.seeds, STEPS, use_block_verification=block)
    # Second token of the sequence: from this step when it got there, otherwise
    # the next step's first token, drawn exactly from the target here.
    g = torch.Generator().manual_seed(seed + 22)
    first = sampled[:, 0]
    second = torch.where(
        num_sampled >= 2, sampled[:, 1],
        torch.multinomial(t2[first].exp(), 1, generator=g)[:, 0])
    chi1, df1 = _chi2(torch.bincount(first, minlength=V_S), t1.exp())
    chi2, df2 = 0.0, 0
    for a in range(V_S):
        sel = first == a
        if sel.sum() >= 20:
            c, d = _chi2(torch.bincount(second[sel], minlength=V_S), t2[a].exp())
            if d > 0:
                chi2, df2 = chi2 + c, df2 + d
    assert df1 > 0 and df2 > 0
    accepted = float((num_sampled - 1).float().mean())
    return _p_value(chi1, df1), _p_value(chi2, df2), accepted, toks


@pytest.mark.parametrize("probabilistic,penalties,filters,block,seed", [
    (True, False, False, False, 77),
    (True, True, True, False, 77),
    (True, True, True, True, 77),
    (False, True, False, True, 77),
    # A second fixed seed for the greedy block case (p 0.04 with seed 77): a
    # systematic bias would show again here.
    (False, True, False, True, 1077),
    (False, True, False, False, 77),
])
def test_output_follows_the_target(probabilistic, penalties, filters, block, seed):
    """Fixed seeds: the draw noise and the rejection (``seed``) and the
    replacement second token (``seed + 22``); the toy case itself, 2026."""
    p1, p2, accepted, toks = _run(probabilistic, penalties, filters, block,
                                  seed=seed)
    print(f"fila borrador exacto prob={probabilistic} penal={penalties} "
          f"filtros={filters} block={block} semilla={seed}: p primer {p1:.3g}, "
          f"p segundo {p2:.3g}, aceptados {accepted:.3f}")
    assert p1 > 1e-3 and p2 > 1e-3
    assert accepted > 0.2, "the draft is hardly accepted: the test would prove little"


def test_a_q_that_was_not_drawn_from_is_caught():
    p1, _, accepted, _ = _run(True, True, False, False, sabotage=True)
    print(f"fila borrador control q equivocada: p primer {p1:.3g}, "
          f"aceptados {accepted:.3f}")
    assert p1 < 1e-6


# ----------------------------------------------------------------------------
# Wiring.


def _config(method="dflash", arch="DFlash2DraftModel", sample="greedy"):
    return SimpleNamespace(speculative_config=SimpleNamespace(
        method=method, draft_sample_method=sample,
        draft_model_config=SimpleNamespace(architectures=[arch])))


def test_startup_errors():
    with pytest.raises(RuntimeError, match="DFlash2"):
        bm.check(_config(arch="DFlashDraftModel"), True, False, False)
    with pytest.raises(RuntimeError, match="DFlash2"):
        bm.check(SimpleNamespace(speculative_config=None), True, False, False)
    with pytest.raises(RuntimeError, match="tree"):
        bm.check(_config(), True, False, True)
    with pytest.raises(RuntimeError, match="probabilistic"):
        bm.check(_config(sample="greedy"), False, True, False)
    bm.check(_config(sample="greedy"), True, False, False)
    bm.check(_config(sample="probabilistic"), True, True, False)


@pytest.fixture
def speculator_class(monkeypatch):
    cls = d2.DFlash2Speculator
    monkeypatch.setattr(cls, "_sample_path", cls._sample_path)
    monkeypatch.setattr(cls, "propose", cls.propose)
    monkeypatch.setattr(cls, "_q4_walk", False, raising=False)
    monkeypatch.setattr(bm, "_state", None)
    for v in ("VLLM_Q4_BORRADOR_PENAL", "VLLM_Q4_BORRADOR_FILTROS"):
        monkeypatch.delenv(v, raising=False)
    return cls


def test_off_installs_nothing(speculator_class, monkeypatch):
    path0, propose0 = speculator_class._sample_path, speculator_class.propose
    bm.install(None, None)
    assert speculator_class._sample_path is path0
    assert speculator_class.propose is propose0
    assert bm._state is None

    from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState

    calls = []
    monkeypatch.setattr(bm, "install", lambda *a: calls.append(a))
    state = object.__new__(Qwen4ExpModelState)
    state.vllm_config = "config"
    assert state.custom_sampler("sampler") is None
    assert calls == []
    monkeypatch.setenv("VLLM_Q4_BORRADOR_PENAL", "1")
    assert state.custom_sampler("sampler") is None
    assert calls == [("sampler", "config")]


def _fake_sampler(b):
    def uva(t):
        return SimpleNamespace(gpu=t.contiguous())

    return SimpleNamespace(
        sampling_states=SimpleNamespace(
            max_num_reqs=b.R, top_p=uva(b.params[bm.TOP_P]),
            min_p=uva(b.params[bm.MIN_P]), top_k=uva(b.top_k)),
        penalties_state=SimpleNamespace(
            repetition_penalty=uva(b.params[bm.REP]),
            frequency_penalty=uva(b.params[bm.FREQ]),
            presence_penalty=uva(b.params[bm.PRES]),
            prompt_bin_mask=b.prompt, output_bin_counts=b.counts))


def test_install_wraps_the_walk_and_copies_the_parameters(speculator_class,
                                                          monkeypatch):
    from vllm.idiotsavant import opciones

    b = _penalty_batch(0.7, seed=9)
    b.params[bm.MIN_P] = 0.06
    b.params[bm.TOP_P] = 0.95
    b.top_k[:] = 5
    monkeypatch.setattr(opciones, "actual",
                        lambda: SimpleNamespace(tree_drafting=False))
    monkeypatch.setenv("VLLM_Q4_BORRADOR_PENAL", "1")
    monkeypatch.setenv("VLLM_Q4_BORRADOR_FILTROS", "1")
    calls = []

    def propose0(self, *a, **k):
        calls.append(a)
        return "draft"

    monkeypatch.setattr(speculator_class, "propose", propose0)
    sampler = _fake_sampler(b)
    bm.install(sampler, _config(sample="probabilistic"))
    assert speculator_class._q4_walk and speculator_class.propose is not propose0
    st = bm._state
    assert st.penalties and st.filters
    # The wrapped propose copies the per-request parameters to the fixed buffers,
    # then calls the original propose.
    st.params.zero_()
    st.top_k.zero_()
    assert speculator_class.propose(None, 1, 2) == "draft"
    assert calls == [(1, 2)]
    assert torch.equal(st.params, b.params)
    assert torch.equal(st.top_k, b.top_k)

    # The wrapped walk reads the speculator's buffers.
    spec = SimpleNamespace(
        sample_pos=b.sample_pos, sample_idx_mapping=b.idx, temperature=b.temp,
        seeds=b.seeds, draft_tokens=torch.zeros(b.R, b.S, dtype=torch.int64),
        _selector_scores=torch.full((b.R, b.S, b.K), float("nan")),
        num_speculative_steps=b.S, selector_top_k=b.K,
        draft_logits=torch.empty(1), use_fp64_gumbel=False)
    speculator_class._sample_path(spec, b.cand, b.scores, b.R)
    toks, real = b.mine(True, True, True)
    assert torch.equal(spec.draft_tokens, toks)
    assert torch.equal(_bits(spec._selector_scores), _bits(real))
    assert not st.first_walk
    # The walk wrote this process's counters; the next propose logs them.
    assert st.stats[:, 0].tolist() == [b.S] * b.R
    speculator_class.propose(None, 1, 2)
    assert st.logged == st.stats.sum(0).tolist() and st.logged[1] > 0


def test_startup_rows():
    import llave_rapidas_q4 as ll

    def lines(pen, fil, met, devices=(0, 1), first=(0, 1)):
        out = [bm.describe(SimpleNamespace(index=d), pen, fil, met, False)
               for d in devices]
        out += [f"[Q4 BORRADOR MUESTREO] dispositivo {d}: primer recorrido propio "
                "(1 pedidos, K=16, 7 pasos)" for d in first]
        return "\n".join(f"(Worker_TP{i} pid=1) INFO x.py:1] {x}"
                         for i, x in enumerate(out))

    ok, row = ll.revisar_borrador_penal_texto(lines(True, False, "greedy"))
    assert ok and row.startswith("llave borrador penal ok"), row
    assert not ll.revisar_borrador_penal_texto(lines(True, False, "greedy",
                                                     devices=(0,)))[0]
    assert not ll.revisar_borrador_penal_texto(lines(True, False, "greedy",
                                                     first=(1,)))[0]
    assert not ll.revisar_borrador_penal_texto(lines(False, True,
                                                     "probabilistic"))[0]
    ok, row = ll.revisar_borrador_filtros_texto(lines(False, True, "probabilistic"))
    assert ok and row.startswith("llave borrador filtros ok"), row
    assert not ll.revisar_borrador_filtros_texto(lines(False, True, "greedy"))[0]
    assert not ll.revisar_borrador_filtros_texto("")[0]


def test_counters_row():
    """The end-of-run row reads the last counter line of each device, as logged by
    ``report``."""
    import llave_rapidas_q4 as ll

    st = SimpleNamespace(stats=torch.tensor([[7, 2, 0], [14, 3, 5]]),
                         event=None, pending=False, calls=0, logged=None,
                         device=SimpleNamespace(index=1))
    bm.report(st)
    assert st.logged == [21, 5, 5] and st.calls == 1

    def text(*per_device):
        return "\n".join(
            f"(Worker_TP{d} pid=1) INFO x.py:1] {bm.counters_line(d, v)}"
            for d, v in per_device)

    early = text((0, (0, 0, 0)), (1, (0, 0, 0)))
    late = text((0, (700, 40, 90)), (1, (700, 40, 90)))
    ok, row = ll.revisar_borrador_contadores_texto(early + "\n" + late, True, True)
    assert ok and row.startswith("borrador contadores ok"), row
    assert "d1: filas 700, penalizaciones cambiaron 40, filtros cambiaron 90" in row
    assert not ll.revisar_borrador_contadores_texto(early, True, False)[0]
    no_filter = text((0, (700, 40, 0)), (1, (700, 40, 0)))
    assert ll.revisar_borrador_contadores_texto(no_filter, True, False)[0]
    assert not ll.revisar_borrador_contadores_texto(no_filter, True, True)[0]
    assert not ll.revisar_borrador_contadores_texto(text((0, (700, 40, 90))),
                                                    True, True)[0]
    assert not ll.revisar_borrador_contadores_texto("", True, False)[0]


def test_options_are_registered_off_the_candidate():
    import llaves_q4

    por_variable = {ll.variable: ll for ll in llaves_q4.LLAVES}
    pen = por_variable["VLLM_Q4_BORRADOR_PENAL"]
    fil = por_variable["VLLM_Q4_BORRADOR_FILTROS"]
    assert pen.opcion == "--borrador-penal" and pen.modos == ("dflash",)
    assert fil.opcion == "--borrador-filtros" and fil.modos == ("dflash",)
    assert ("BORRADOR_MUESTREO", "probabilistic") in fil.entorno
    # DECISIONES 69: penalties and filters (with the sampled draft the filters
    # bring) are in the candidate, dflash only; --borrador-sorteado alone stays off
    for s in ("borrador_penal", "borrador_filtros"):
        assert s in llaves_q4.CANDIDATA["llaves"]
        assert s in llaves_q4.candidata_para("dflash")
        assert s not in llaves_q4.candidata_para("base")
    assert "borrador_sorteado" not in llaves_q4.CANDIDATA["llaves"]
    servir = (pathlib.Path(llaves_q4.__file__).parent / "servir_q4.sh").read_text()
    assert '\\"draft_sample_method\\":\\"$BORRADOR_MUESTREO\\"' in servir


def test_sampled_draft_reference_option():
    """--borrador-sorteado: the reference of --borrador-filtros. Off by default and
    off the candidate, dflash only, asks servir_q4.sh for the probabilistic draft
    and turns on neither VLLM_Q4_BORRADOR_PENAL nor VLLM_Q4_BORRADOR_FILTROS. Its
    row reads the engine's non-default args and needs the own walk NOT installed."""
    import argparse

    import llave_rapidas_q4 as ll
    import llaves_q4

    sor = {x.sufijo: x for x in llaves_q4.LLAVES}["borrador_sorteado"]
    assert sor.opcion == "--borrador-sorteado" and sor.modos == ("dflash",)
    assert sor.variable == "BORRADOR_MUESTREO"
    assert sor.entorno == (("BORRADOR_MUESTREO", "probabilistic"),)
    assert sor.pide == () and "borrador_sorteado" not in llaves_q4.CANDIDATA["llaves"]
    ap = argparse.ArgumentParser()
    llaves_q4.agregar(ap)
    assert not getattr(ap.parse_args([]), llaves_q4.destino(sor))
    a = ap.parse_args(["--borrador-sorteado"])
    a.modo = "dflash"
    assert llaves_q4.esperadas(a) == {"BORRADOR_MUESTREO"}
    assert llaves_q4.valores_propios(a, pathlib.Path("/d")) == {
        "BORRADOR_MUESTREO": "probabilistic"}
    with pytest.raises(SystemExit, match="borrador_filtros"):
        b = ap.parse_args(["--borrador-sorteado", "--borrador-filtros"])
        b.modo = "dflash"
        llaves_q4.validar(b, False, pathlib.Path("/d"))
    c = ap.parse_args(["--borrador-sorteado", "--borrador-penal"])
    c.modo = "dflash"
    llaves_q4.validar(c, False, pathlib.Path("/d"))     # the candidate's penalties

    def args_line(extra):
        return ("(APIServer pid=1) INFO 12-08 17:15:59 [api_utils.py:286] non-default "
                "args: {'model_tag': '/m', 'speculative_config': {'method': 'dflash', "
                "'model': '/b', 'num_speculative_tokens': 7, "
                f"'rejection_sample_method': 'block'{extra}}}, 'port': 8010}}")

    sampled = args_line(", 'draft_sample_method': 'probabilistic'")
    ok, row = ll.revisar_borrador_sorteado_texto(sampled)
    assert ok and row.startswith("llave borrador sorteado ok"), row
    assert "filtros no" in row
    assert not ll.revisar_borrador_sorteado_texto(args_line(""))[0]
    assert not ll.revisar_borrador_sorteado_texto("")[0]

    def walk(pen, fil):
        return ("(Worker_TP0 pid=1) INFO x.py:1] "
                + bm.describe(SimpleNamespace(index=0), pen, fil, "probabilistic",
                              False))

    ok, row = ll.revisar_borrador_sorteado_texto(sampled + "\n" + walk(True, False))
    assert ok and "penalizaciones en [0]" in row, row
    assert not ll.revisar_borrador_sorteado_texto(sampled + "\n"
                                                  + walk(False, True))[0]
