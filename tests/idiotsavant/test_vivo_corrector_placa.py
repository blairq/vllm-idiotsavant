# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the corrector layer kernels (``corrector_kernels.py``): the compiled
Triton kernels on the card against the torch reference on the CPU, with the same
inputs as the interpreter tests in ``test_vivo_corrector_engine.py``.

* ``test_ngram_kernel_on_gpu``: the n-gram table (keys, counts, last tokens,
  overflow counter) is identical, also with a tiny table that overflows.
* ``test_signals_kernel_on_gpu``: the signals of ``SENALES_VIVO``, g (MLP) and the
  walked matrix agree with a loaded layer (hidden 16 padded into 64, and a full
  64); the request outside the live group and T = 0 give the scores bit for bit.
* ``test_identity_on_gpu``: slot 0, and a layer with its last layer at zero, give
  the draft scores converted to float32 bit for bit; a row with no request is left
  untouched.
* ``test_state_kernel_on_gpu``: with the DFlash2 state (format 2) the layer agrees
  with the reference, and a format-1 layer gives the same bits with the state on.
* ``test_light_capture_on_gpu``: the light capture (device blocks, one pinned copy
  per closed block on its own stream) gives the rows the corrector served.
* ``test_rejection_log_p_on_gpu``: the rejection log p kernels with a full-size
  vocabulary give the log softmax of the 16 candidates in the capture row.
* ``test_largo_context_rule_on_gpu``: ``largo`` with the exact context at j = 0 and 1
  and only prev for j >= 2 (synthetic request).
* ``test_warmup_on_gpu``: the startup warm-up compiles the kernels outside the
  graph without changing the state.
* ``test_qwprev_chain_alignment_on_gpu``, ``test_qwprev_leaf_second_source_on_gpu``,
  ``test_qwprev_new_request_is_empty_on_gpu`` and
  ``test_qwprev_ranks_bit_identical_on_gpu``: the Qwen4 tail (``qwprev.py``,
  signals ``qw_prev`` / ``qw_prev_hay`` / ``qw_top``) with the full vocabulary:
  i = ns + j by hand, the rejected leaf as a second source for j = 0, an empty
  store for a new request, and ranks 0 and 1 bit for bit.
* ``test_kernels_compiled_not_interpreted``: the kernels are compiled for the
  card (``JITFunction`` with compiled variants), not interpreted.

Run through the panel: ``lanzar_q4.py pruebas test_vivo_corrector_placa.py --fondo``.
"""

from __future__ import annotations

import os

os.environ["TRITON_INTERPRET"] = "0"

import pathlib  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import test_vivo_corrector_engine as T  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = "cuda"
P, K = T.P, T.K


def _cpu(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu()


@pytest.mark.parametrize("largo_n", [1024, 16])
def test_ngram_kernel_on_gpu(largo_n):
    ref, ker = T._par(0, largo_n, dev=DEV)
    T._anotar_pasos((ref, ker), 1)
    for a in ("nkey", "ncnt", "hist", "nh"):
        assert torch.equal(getattr(ref, a), _cpu(getattr(ker, a))), a
    assert int(ref.desbordes) == int(ker.desbordes)
    if largo_n == 16:
        assert int(ref.desbordes) > 0


@pytest.mark.parametrize("oculta", [16, 64])
def test_signals_kernel_on_gpu(oculta):
    ref, ker = T._par(3, dev=DEV)
    T._anotar_pasos((ref, ker), 4)
    for c in (ref, ker):
        assert "rechazo" not in c.orden(T._orden_cargar(T._pesos(oculta, 5), 7))
    o_ref = ref.aplicar(*T._paso(6), 4).clone()
    spec, vivo, cand, scores = T._paso(6, dev=DEV)
    o_ker = _cpu(ker.aplicar(spec, vivo, cand, scores, 4))
    s = _cpu(scores).reshape(4, P, K, K).float()
    torch.testing.assert_close(_cpu(ker.x).float(), ref.x.float(), atol=2e-3,
                               rtol=2e-3)
    torch.testing.assert_close(_cpu(ker.g).float(), ref.g.float(), atol=5e-3,
                               rtol=5e-3)
    torch.testing.assert_close(o_ker, o_ref, atol=5e-3, rtol=1e-3)
    assert torch.equal(o_ker[2], s[2]) and torch.equal(o_ker[3], s[3])
    assert not torch.equal(o_ker[0], s[0])


def test_identity_on_gpu():
    _, ker = T._par(8, dev=DEV)
    T._anotar_pasos((ker,), 9)
    spec, vivo, cand, scores = T._paso(10, dev=DEV)
    s = _cpu(scores).reshape(4, P, K, K).float()
    assert torch.equal(_cpu(ker.aplicar(spec, vivo, cand, scores, 4)), s)
    assert int(ker.g.abs().max()) == 0
    # last layer at zero in a work slot, and a batch row with no request
    pw = T.F.cero(semilla=3, oculta=32)
    assert "rechazo" not in ker.orden(T._orden_cargar(pw, 1))
    spec, vivo, cand, scores = T._paso(52, dev=DEV)
    spec.sample_idx_mapping[2 * P:3 * P] = -1
    ker.x.zero_()
    ker.g.fill_(1.0)
    s = _cpu(scores).reshape(4, P, K, K).float()
    assert torch.equal(_cpu(ker.aplicar(spec, vivo, cand, scores, 4)), s)
    escrito = torch.ones(P, K, dtype=torch.bool)
    escrito[0, 1:] = False
    g = _cpu(ker.g)
    for r in (0, 1, 3):
        assert int(g[r][escrito].abs().max()) == 0
    assert int(_cpu(ker.x[2]).abs().max()) == 0 and float(g[2].min()) == 1.0


def test_state_kernel_on_gpu():
    ref, ker = T._par(20, estado=8, dev=DEV)
    T._anotar_pasos((ref, ker), 21)
    for c in (ref, ker):
        assert "rechazo" not in c.orden(
            T._orden_cargar(T._pesos(16, 22, estado=4), 1))
    o_ref = ref.aplicar(*T._paso(23), 4).clone()
    o_ker = _cpu(ker.aplicar(*T._paso(23, dev=DEV), 4))
    # A h on the card and on the CPU round differently: close, not equal
    torch.testing.assert_close(_cpu(ker.r), ref.r, atol=1e-4, rtol=1e-4)
    assert int(_cpu(ker.r)[:4, :, 4:].abs().max()) == 0
    torch.testing.assert_close(_cpu(ker.g).float(), ref.g.float(), atol=5e-3,
                               rtol=5e-3)
    torch.testing.assert_close(o_ker, o_ref, atol=5e-3, rtol=1e-3)
    # a format-1 layer: same bits with and without the state
    outs = []
    for estado in (0, 8):
        _, c = T._par(30, estado=estado, dev=DEV)
        T._anotar_pasos((c,), 32)
        assert "rechazo" not in c.orden(T._orden_cargar(T._pesos(16, 31), 1))
        outs.append((_cpu(c.aplicar(*T._paso(33, dev=DEV), 4)), _cpu(c.g)))
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])


def test_light_capture_on_gpu(tmp_path, monkeypatch):
    """The light capture on the card: proposal, rejection log p and verification
    written device to device into the block, one pinned copy on its own stream with
    an event when the block closes, and the rows equal to the corrector's own
    buffers (same checks as the CPU test)."""
    c = T._corrector_principal(tmp_path, monkeypatch, 60, dev=DEV)
    assert c.cap.corriente is not None and c.cap.host[0]["i"].is_pinned()
    T._comprobar_captura(c, DEV)
    assert not c.cap.no_contiguo


def test_rejection_log_p_on_gpu(tmp_path, monkeypatch):
    """The rejection log p kernels on the card with a full-size vocabulary (masked
    logits included): the log softmax of the 16 candidates of each draft row in the
    capture row of its slot; the bonus rows and the other rows untouched."""
    import types

    from vllm.idiotsavant.vivo import control

    c = T._corrector_principal(tmp_path, monkeypatch, 80, dev=DEV)
    g = torch.Generator().manual_seed(81)
    vocab = 248320
    cache = torch.randint(0, vocab, (T.FILAS, P, K), generator=g).to(DEV)
    vivo = types.SimpleNamespace(
        spec=types.SimpleNamespace(_cached_candidate_ids=cache), P=P, corr=c)
    fila_de = {2: 10, 0: 20}
    for r, f in fila_de.items():
        c.cap.fila_de[r] = f
    req_state = torch.tensor([2, 2, 2, 2, 0, 0, 0], device=DEV)
    paso = torch.tensor([0, 1, 2, 3, 0, 1, 2], device=DEV)
    cu = torch.tensor([0, 4, 7], dtype=torch.int32, device=DEV)
    x = torch.randn(7, vocab + 64, generator=g).to(DEV) * 4
    x[0, :50000] = float("-inf")
    x[1, cache[2, 1, :4]] = float("-inf")
    control.Vivo._rechazo_corrector(vivo, x[:, :vocab], cu, req_state, paso)
    ls = torch.log_softmax(x[:, :vocab].double(), -1)
    lp = _cpu(c.cap.lp)
    for fila, (r, j) in enumerate(zip(req_state.tolist(), paso.tolist(),
                                      strict=True)):
        if j < (3 if r == 2 else 2):
            esperado = _cpu(ls[fila, cache[r, j]]).float()
            torch.testing.assert_close(lp[fila_de[r], j], esperado, atol=2e-5,
                                       rtol=1e-5)
    otras = [i for i in range(c.cap.sobra) if i not in fila_de.values()]
    assert bool(torch.isnan(lp[otras]).all())
    assert bool(torch.isnan(lp[10, 3]).all()) and bool(torch.isnan(lp[20, 2]).all())
    assert not c.cap.no_contiguo


def test_warmup_on_gpu(tmp_path, monkeypatch):
    """The startup warm-up compiles every kernel outside the graph on the card
    without changing the n-gram table, the capture rows or the slot -> row map."""
    c = T._corrector_principal(tmp_path, monkeypatch, 85, dev=DEV)
    r = T._comprobar_calentar(c, DEV)
    print(f"calentado: {r}")


def test_largo_context_rule_on_gpu():
    """``largo`` on the card: exact context at j = 0 and 1, only prev for j >= 2
    (the same hand case as the interpreter test)."""
    _, c = T._par(13, dev=DEV)
    print(f"largo: {T._comprobar_largo(c, DEV)}")


VOCAB_Q4 = 248320   # the Qwen4 vocabulary (full rows, as after the all-gather)


def test_qwprev_chain_alignment_on_gpu():
    """The Qwen4 tail on the card with the full vocabulary: anchor at 100, 7
    positions, 2 accepted -> ns = 3, rows i = 3 + j stored (n = 4) with their 16
    log p and the most probable (planted outside the 16 of row 3), and the three
    signals of the next step (hand case of the interpreter test)."""
    _, c = T._par(30, dev=DEV)
    r = T._comprobar_qwprev_cadena(c, DEV, vocab=VOCAB_Q4)
    print(f"qwprev cadena: n {r['n']}, top fuera de los 16 {r['top_fuera']}, "
          f"control {r['control']}")


def test_qwprev_leaf_second_source_on_gpu(monkeypatch):
    """With the tree on the card: a rejected leaf at the cut is a second source for
    j = 0 (the larger log p where both have the token); an accepted leaf gives
    the chain rows tau + 2 + j and no leaf."""
    _, c = T._par(31, dev=DEV)
    r = T._comprobar_qwprev_hoja(c, DEV, monkeypatch, vocab=VOCAB_Q4)
    print(f"qwprev hoja: n {r['n']}, hoja {r['hoja']} (ranuras 0 y 2)")


def test_qwprev_new_request_is_empty_on_gpu():
    """A new request in a slot starts with an empty store: every qw cell is 0."""
    _, c = T._par(32, dev=DEV)
    T._comprobar_qwprev_vacio(c, DEV)
    print("qwprev pedido nuevo: n 0, hoja 0, celdas qw en 0")


def test_qwprev_ranks_bit_identical_on_gpu(monkeypatch):
    """Rank 0 and rank 1 with the same full-vocabulary logits (a chain step and a
    tree step) keep bit-identical stores and the same control sums."""
    c = T._qwprev_paridad(DEV, monkeypatch, VOCAB_Q4)
    print(f"qwprev rangos 0 y 1 iguales bit a bit: {c}")



def test_kernels_compiled_not_interpreted():
    """Runs last: the kernels above went through the compiler for the card (a
    JITFunction with compiled variants), not through the interpreter."""
    from triton.runtime.jit import JITFunction

    from vllm.idiotsavant.vivo import corrector_kernels as CK
    from vllm.idiotsavant.vivo import qwprev_kernels as QK

    for nombre in ("ngramas_kernel", "senales_pos_kernel", "senales_prev_kernel",
                   "captura_propuesta_kernel", "captura_emitido_kernel",
                   "rechazo_lse_kernel", "rechazo_lp_kernel",
                   "qwprev_fila_kernel", "qwprev_paso_kernel"):
        k = getattr(QK if nombre.startswith("qwprev") else CK, nombre)
        assert isinstance(k, JITFunction), f"{nombre}: {type(k).__name__}"
        compilados = sum(len(c[0]) for c in k.device_caches.values())
        print(f"{nombre}: compilado para la placa, {compilados} variantes")
        assert compilados > 0, nombre
