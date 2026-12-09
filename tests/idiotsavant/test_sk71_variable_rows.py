# SPDX-License-Identifier: Apache-2.0
"""SK-71 (Qwen4 GDN, 1 to 8 rows per request) with a VARIABLE number of rows per
spec step, as DFlash2 + PN122 send it with the V2 runner (num_speculative_tokens = 7,
conv state of L = 10 columns):

- a decode without drafts goes down the spec path as ONE row (``mamba_hybrid.py``,
  PN122 "decode sin borradores"), right after a verification that accepted any
  number of drafts;
- a verification whose drafts were trimmed brings 2..7 rows;
- the full verification brings 8.

What it guarantees:

- Emulation (CPU): over a token stream, a schedule mixing T = 1, 2, 3, 4, 5 and 8 rows
  with 0..T-1 accepted drafts gives, on every accepted row, BIT FOR BIT the output of
  the one-row GDN at that position; at the end the recurrent state (replaying the
  tape) and the conv window are the one-row ones.
- Board: the unchanged ``sk71_gdn_verif`` kernel writes bit for bit what the emulation
  writes (output, fp32 state, conv state, tape) on that schedule, and with two
  requests of different T in one launch; the counter is left at zero.
- Dispatch (``gdn_sk70_q4.lanzar_sk71``, CPU, fake launcher): one request with 1, 3
  or 8 rows launches sk71_gdn_verif with its cu; what the kernel does not cover is
  still an error (more than K + 1 rows, two requests with different T, a conv state
  that is not K + 3 wide). The non-spec decode message is unchanged.

Run only through the panel (COMO_PROBAR):
    lanzar_q4.py pruebas test_sk71_variable_rows.py --fondo        (board + CPU)
    lanzar_q4.py pruebas test_sk71_variable_rows.py --cpu --fondo  (CPU part)
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk70_emu as b70  # noqa: E402
import test_sk71_emu as b71  # noqa: E402

E = b71.E
K = 7
L = K + 3
SLOT, BLQ = 2, 1

# (rows T, accepted drafts) per step; T = 1 is the draftless decode of PN122
SCHEDULE = [(8, 3), (1, 0), (8, 7), (1, 0), (8, 7), (3, 2), (1, 0), (1, 0), (5, 4),
            (8, 0), (2, 1), (8, 5), (4, 1), (8, 7), (1, 0), (8, 2)]

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _steps(rng, stream):
    """Rows, accepted path of the previous step, accepted count, per step."""
    p, path = 0, []
    for T, a in SCHEDULE:
        rows = np.concatenate([stream[p:p + 1 + a], b70.fila(rng, T - 1 - a)])
        yield rows, path, p, a
        p, path = p + 1 + a, list(range(1, 1 + a))


def test_emulation_variable_rows_equal_one_row_steps():
    rng = np.random.default_rng(171)
    par, nega = b71._par(rng)
    cs, st = b71._estado(rng, L)
    tape = np.zeros((b71.NSL, K, E.FILA), np.float32)
    one = b71.Una(par, nega, cs[:, :, :3], st, BLQ)
    stream = b70.fila(rng, 100)
    for i, (rows, path, p, a) in enumerate(_steps(rng, stream)):
        y = E.paso(rows, par["cw"], cs, st, tape, BLQ, SLOT, path, nega, par["dtb"],
                   par["nw"])
        for j in range(1 + a):
            assert np.array_equal(y[j], one.token(stream[p + j])), (i, j)
    nacc = SCHEDULE[-1][1] + 1
    s = b71._materializar(st, tape, BLQ, SLOT, nacc)
    assert np.array_equal(s.view(np.uint32), one.st[BLQ].view(np.uint32))
    assert np.array_equal(cs[BLQ][:, nacc - 1:nacc + 2], one.cs[BLQ])


@gpu
def test_board_variable_rows_bit_exact_with_emulation():
    import test_sk71 as g71

    rng = np.random.default_rng(172)
    par, nega = b71._par(rng)
    cs, st = b71._estado(rng, L)
    world = (cs, st, rng.normal(0, 0.1, (b71.NSL, K, E.FILA)).astype(np.float32))
    board = g71.Placa(par, nega, world)
    stream = b70.fila(rng, 100)
    for rows, path, _, _ in _steps(rng, stream):
        board.igual(par, nega, world, [(rows, BLQ, SLOT, path, None)], False)


@gpu
def test_board_two_requests_different_rows_in_one_launch():
    import test_sk71 as g71

    rng = np.random.default_rng(173)
    par, nega = b71._par(rng)
    cs, st = b71._estado(rng, L)
    world = (cs, st, rng.normal(0, 0.1, (b71.NSL, K, E.FILA)).astype(np.float32))
    board = g71.Placa(par, nega, world)
    paths = {1: [1, 2, 3, 4, 5, 6, 7], 3: []}
    for t1, t3, a1, a3 in ((1, 8, 0, 4), (8, 1, 7, 0), (3, 5, 1, 2)):
        board.igual(par, nega, world, [(b70.fila(rng, t1), 1, 0, paths[1], None),
                                       (b70.fila(rng, t3), 3, 2, paths[3], None)],
                    False)
        paths = {1: list(range(1, 1 + a1)), 3: list(range(1, 1 + a3))}


class _Layer:
    """What lanzar_sk71 reads from a Qwen4GDNJuntas with SK-71 on; records launches."""

    def __init__(self, cols=L):
        self.prefix = "model.layers.0.linear_attn"
        self._q4_sk71 = K + 1
        self._q4_juntas = (6144, 32)
        self._q4_sk70_par = (torch.zeros(16), torch.zeros(16), torch.zeros(128),
                             torch.zeros(4096, 4, dtype=torch.bfloat16))
        self.kv_cache = (torch.zeros(5, cols, 4096, dtype=torch.bfloat16),
                         torch.zeros(5, 16, 128, 128))
        self._g122_cinta = torch.zeros(4, K, 8 * 128 + 16 * 128 + 32)
        self._q4_gdn_placa = {"k": self, "o32": torch.zeros(16, 16, 128),
                              "cnt": torch.zeros(2, 8, dtype=torch.int32),
                              "unos": torch.ones(2, dtype=torch.int32), "pedidos": 2}
        self.launches = []

    def lanzar(self, grid, args, shared=0, sync=False):
        self.launches.append((grid, args))


def _md(lens):
    cu = torch.tensor([0, *np.cumsum(lens)], dtype=torch.int32)
    n = len(lens)
    return SimpleNamespace(
        num_spec_decodes=n, num_spec_decode_tokens=int(sum(lens)),
        spec_query_start_loc=cu,
        spec_state_indices_tensor=torch.arange(1, 1 + n * (K + 1), dtype=torch.int32
                                               ).view(n, K + 1),
        num_accepted_tokens=torch.full((n,), 3, dtype=torch.int32),
        g122_slots=torch.arange(n, dtype=torch.int32))


@pytest.mark.parametrize("rows", [1, 3, K + 1])
def test_dispatch_one_request_with_1_to_k_plus_1_rows(rows):
    layer = _Layer()
    out = torch.full((rows, 16, 128), 7.0, dtype=torch.bfloat16)
    juntas = torch.randn(rows, 6144 + 32 + 16).bfloat16()
    from vllm.idiotsavant import gdn_sk70_q4 as g70

    g70.lanzar_sk71(layer, juntas, _md([rows]), out, True)
    (grid, a), = layer.launches
    assert grid == (8, 8, 1) and len(a) == 30
    assert a[3].tolist() == [0, rows]  # cu: the kernel takes T from here
    assert a[6] == L * 4096  # conv state of K + 3 columns
    assert a[13].tolist() == [3]  # accepted of the previous step
    assert a[17] is layer._g122_cinta and a[24] is out


@pytest.mark.parametrize("lens", [[1, K + 1], [3, 5, K + 1]])
def test_dispatch_multi_request_with_variable_rows(lens):
    from vllm.idiotsavant import gdn_sk70_q4 as g70

    layer = _Layer()
    layer._q4_gdn_placa["pedidos"] = len(lens)
    total = sum(lens)
    out = torch.full((total, 16, 128), 7.0, dtype=torch.bfloat16)
    juntas = torch.randn(total, 6144 + 32 + 16).bfloat16()
    g70.lanzar_sk71(layer, juntas, _md(lens), out, True)
    (grid, a), = layer.launches
    assert grid == (8, 8, len(lens)) and len(a) == 30
    expected_cu = [0]
    for r in lens:
        expected_cu.append(expected_cu[-1] + r)
    assert a[3].tolist() == expected_cu


@pytest.mark.parametrize("lens, cols", [([K + 2], L), ([1], L + 1),
                                        ([K + 1], L - 1)])
def test_dispatch_uncovered_shapes_are_still_errors(lens, cols):
    from vllm.idiotsavant import gdn_sk70_q4 as g70

    layer = _Layer(cols)
    n = sum(lens)
    with pytest.raises(RuntimeError, match="de 1 a 8 filas por pedido"):
        g70.lanzar_sk71(layer, torch.zeros(n, 6192).bfloat16(), _md(lens),
                        torch.zeros(n, 16, 128).bfloat16(), True)
    assert layer.launches == []


def test_dispatch_non_spec_decode_message_unchanged():
    from vllm.idiotsavant import gdn_sk70_q4 as g70

    layer = _Layer()
    md = SimpleNamespace(num_decodes=1, num_decode_tokens=2,
                         non_spec_query_start_loc=torch.arange(2, dtype=torch.int32),
                         non_spec_state_indices_tensor=torch.ones(1, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="SK-71 pide T = 1 y L >= 3"):
        g70.lanzar_sk71(layer, torch.zeros(2, 6192).bfloat16(), md,
                        torch.zeros(2, 16, 128).bfloat16(), False)
    assert layer.launches == []
