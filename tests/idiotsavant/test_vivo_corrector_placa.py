# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the corrector layer kernels (``corrector_kernels.py``): the compiled
Triton kernels on the card against the torch reference on the CPU, with the same
inputs as the interpreter tests in ``test_vivo_corrector_engine.py``.

* ``test_ngram_kernel_on_gpu``: the n-gram table (keys, counts, last tokens,
  overflow counter) is identical, also with a tiny table that overflows.
* ``test_signals_kernel_on_gpu``: the 19 signals, g (MLP) and the walked matrix
  agree with a loaded layer (hidden 16 padded into 64, and a full 64); the request
  outside the live group and T = 0 give the scores bit for bit.
* ``test_identity_on_gpu``: slot 0, and a layer with its last layer at zero, give
  the draft scores converted to float32 bit for bit; a row with no request is left
  untouched.
* ``test_state_kernel_on_gpu``: with the DFlash2 state (format 2) the layer agrees
  with the reference, and a format-1 layer gives the same bits with the state on.
* ``test_light_capture_on_gpu``: the light capture (device blocks, one pinned copy
  per closed block on its own stream) gives the rows the corrector served.
* ``test_rejection_log_p_on_gpu``: the rejection log p kernels with a full-size
  vocabulary give the log softmax of the 16 candidates in the capture row.
* ``test_warmup_on_gpu``: the startup warm-up compiles the kernels outside the
  graph without changing the state.
* ``test_split_signals_same_bits``: the two signals kernels against the
  one-piece kernel (``vivo_senales_unido.py``): x same bits; slot 0 all same bits;
  with a layer, g within 1 ulp and out within 4e-06 (measured MLP rounding).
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


@pytest.mark.parametrize("caso", ["ranura0", "capa", "estado"])
def test_split_signals_same_bits(caso):
    """The two signals kernels (per position, then per prev in parallel) against
    the one-piece kernel that walked the 16 prev rows in a loop: the signals x with
    the same bits always; with slot 0 also out and g; with a loaded layer (with and
    without the DFlash2 state) g within 1 ulp and out within 4e-06 (the MLP
    rounds by an ulp, measured); one row per output with what differs. Same bits
    run after run."""
    from vivo_senales_unido import senales_unido_kernel

    from vllm.idiotsavant.vivo import opciones
    from vllm.idiotsavant.vivo.memoria import TOPE

    estado = 8 if caso == "estado" else 0
    _, c = T._par(40, estado=estado, dev=DEV)
    T._anotar_pasos((c,), 41)
    if caso != "ranura0":
        pw = T._pesos(16, 42, estado=4 if estado else 0)
        assert "rechazo" not in c.orden(T._orden_cargar(pw, 1))
    spec, vivo, cand, scores = T._paso(43, dev=DEV)
    n = 4
    out = c.aplicar(spec, vivo, cand, scores, n).clone()
    x, g = c.x.clone(), c.g.clone()
    mem = c.mem
    out1 = torch.zeros_like(out)
    x1, g1 = torch.zeros_like(c.x), torch.zeros_like(c.g)
    senales_unido_kernel[(n, P)](
        scores.reshape(n, P, K, K).contiguous(), out1, spec._q4_vivo["unario"][:n],
        cand.reshape(n, P, K).contiguous(),
        spec.input_buffers.input_ids[spec._anchor_indices[:n]],
        spec.sample_idx_mapping, spec.temperature, vivo.tau_req, vivo.tramo_req,
        vivo.grupo_req,
        mem.ids3, mem.ult3, mem.punt3, mem.veces3, mem.corr3, mem.beta_req,
        mem.dec_req, mem.forma_req, mem.vida_req, mem.largo, mem.modo_req,
        mem.cruce_req, mem.pkey, mem.psuc, max(mem.NK, 1),
        c.nkey, c.ncnt, c.hist, c.nh, c.NL,
        c.W1, c.b1, c.w2, c.b2, c.uso, c.tope_t, c.apag,
        x1, g1, c.r, mem.N, opciones.VIVO,
        P=P, K=K, NT=T.NT, D=T.F.D, OC=c.OC, ENT=c.ENT, BLOCK_C=128, TOPE=TOPE,
        ESPECIALES=opciones.ESPECIALES, PARES=mem.NK > 0, S=mem.S,
        DE=max(c.DE, 1), ESTADO=c.DE > 0, num_warps=4)
    # one row per output: elements that differ, max |difference|, max ulp (same
    # sign: distance between the bit patterns)
    for nombre, a, b in (("out", out, out1), ("x", x, x1), ("g", g, g1)):
        print(f"{caso} {nombre}: {_dif(a, b)}")
    # the signals do not depend on the layer: same bits always
    assert torch.equal(x, x1)
    if caso == "ranura0":
        assert torch.equal(out, out1) and torch.equal(g, g1)
    else:
        # the MLP rounds differently (sum order, fma) by an ulp. Measured on the
        # card (5b39742f86): g (f16) 0 and 3 of 7168 differ, by 1 ulp; out (f32)
        # 741 and 720 of 7168 differ, max |dif| 9.54e-07 (1 ulp at |out| in
        # [8, 16); the large ulp counts are values near 0). Allowed: g 1 ulp, out
        # 4e-06 absolute (2 ulp at |out| < 32, above the scores here)
        ulp_g = (g.view(torch.int16).int() - g1.view(torch.int16).int()).abs()
        assert int(ulp_g.max()) <= 1
        assert float((out - out1).abs().max()) <= 4e-6
        assert float(out.abs().max()) < 32
        assert not torch.equal(out, scores.reshape(n, P, K, K).float())
    # the same kernels on the same inputs (both ranks): same bits run after run
    out2 = c.aplicar(spec, vivo, cand, scores, n).clone()
    assert torch.equal(out, out2) and torch.equal(x, c.x) and torch.equal(g, c.g)
    assert float(x.abs().amax()) > 0


def _dif(a: torch.Tensor, b: torch.Tensor) -> str:
    entero = {torch.float32: torch.int32, torch.float16: torch.int16}[a.dtype]
    distintos = a != b
    n = int(distintos.sum())
    if n == 0:
        return "0 distintos"
    d = (a.float() - b.float()).abs()[distintos]
    ulp = (a.view(entero).long() - b.view(entero).long()).abs()[distintos]
    return (f"{n} distintos de {a.numel()}, max |dif| {float(d.max()):.3g}, "
            f"max ulp {int(ulp.max())}, mediana ulp {int(ulp.median())}")


def test_kernels_compiled_not_interpreted():
    """Runs last: the kernels above went through the compiler for the card (a
    JITFunction with compiled variants), not through the interpreter."""
    from triton.runtime.jit import JITFunction

    from vllm.idiotsavant.vivo import corrector_kernels as CK

    for nombre in ("ngramas_kernel", "senales_pos_kernel", "senales_prev_kernel",
                   "captura_propuesta_kernel", "captura_emitido_kernel",
                   "rechazo_lse_kernel", "rechazo_lp_kernel"):
        k = getattr(CK, nombre)
        assert isinstance(k, JITFunction), f"{nombre}: {type(k).__name__}"
        compilados = sum(len(c[0]) for c in k.device_caches.values())
        print(f"{nombre}: compilado para la placa, {compilados} variantes")
        assert compilados > 0, nombre
