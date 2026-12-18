# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the engine side of the live corrector layer
(``vllm/idiotsavant/vivo/corrector.py`` and ``corrector_kernels.py``).

The Triton kernels run in the interpreter against the torch reference that the
corrector uses on the CPU:

* ``test_ngram_kernel_matches_reference``: the per-request n-gram table (keys,
  counts, last tokens, overflow counter) is identical after several steps, also with
  a tiny table that overflows.
* ``test_signals_kernel_matches_reference``: the signals of ``SENALES_VIVO``, g and
  the walked matrix agree for every (request, j, prev, k), with a layer loaded
  (hidden 16 padded into a 64-wide slot, and a full 64).
* ``test_largo_context_rule``: ``largo`` uses the exact context at j = 0 and 1 and
  only prev for j >= 2 (synthetic request).
* ``test_copy_needs_the_copy_module`` and ``test_copy_signals_hand_case``: the
  version-5 signals ``copia`` / ``copia_hay`` need the copy module; hand case with
  literal tokens (j = 0, prev match at j = 1 and 3, no prev match, j >= lc).
* ``test_slot_zero_is_bitwise_identity``: with slot 0 in service the walked matrix
  is the draft scores converted to float32, bit for bit, and g is 0.
* ``test_padded_layer_equals_format_reference``: a smaller layer padded with zeros
  gives the format's own g on the stored signals.
* ``test_seamless_slots``: loads always go to the work slot not in service, the
  buffers keep their addresses, switching back needs no reload, bad weights are
  rejected without touching anything and the status block has the shape the live
  trainer reads.
* ``test_state_kernel_matches_reference``: with the DFlash2 state (format 2),
  ``r_j = relu(A h_j + a)`` enters the layer and kernel and reference agree.
* ``test_format1_in_state_engine_same_bits``: a format-1 layer gives the same g and
  walked matrix, bit for bit, in an engine with the state switched on.
* ``test_format2_files_and_fragments``: format-2 weights and the optional ``h``
  capture field round-trip; a format-2 layer is refused without the state.
* ``test_zero_last_layer_is_bitwise_identity``: a trained-shape layer with the
  last layer at zero, in a work slot, gives the scores bit for bit; a batch row with
  no request (``req_state`` -1) is left untouched.
* ``test_light_capture_path``: proposal -> rejection log p -> verification ->
  closed block -> fragment, through ``CapturaLiviana`` (rank 0), with the walked
  row, neutral sampling parameters, only live-group rows with something verified,
  and a failed write that leaves no ``.parcial`` behind.
* ``test_flush_without_wait``: ``volcar`` without waiting closes the open block at
  the next proposal (or in the order when idle), the writer writes on the mark
  alone, and a mark with nothing pending writes no empty fragment.
* ``test_light_rejection_hook``: without the full capture, the rejection gives the
  log p of the 16 candidates of each verified draft row, in the capture row of its
  slot's proposal.
* ``test_capture_blocks``: the two device blocks: one copy per full block, a full
  block discarded (and counted) while the other is not harvested, steps with no
  draft (nb = 0) not kept.
* ``test_capture_kernels_match_reference``: the capture kernels (proposal fields,
  emitted tokens, slot -> row map) write the bits of the torch path; a
  non-contiguous penalty table goes through the torch path, counted.
* ``test_warmup_leaves_state_untouched``: the startup warm-up runs every kernel
  outside the graph once without changing the n-gram table or the capture.
* ``test_trainer_bodies``: the bodies the live trainer sends go through the API
  validator and the worker order; a file outside ``datos/t/borrador_vivo`` is
  refused.
* ``test_engine_fragment_check``: the ``vivo_engine`` fragment row (no NaN log p
  where verified against a proposal, j < min(ns, nb)) and its NaN detail row.
* ``test_fragment_version1_and_verified_positions``: a version-1 fragment (no
  ``nb``) is read with nb = P; verified positions are j < min(ns, nb, P).
* ``test_measure_order``: the ``medir`` order switches signals, n-gram table and
  light capture (1 of every N) off and on, only to measure their cost.
* ``test_rotate_disk_cap``: orphan partial fragments are removed, the one being
  written is kept, and the oldest closed fragments go first until under the cap.

Run through the panel: ``lanzar_q4.py pruebas test_vivo_corrector_engine.py --cpu
--fondo``.
"""

from __future__ import annotations

import os

# the GPU file (test_vivo_corrector_placa.py) sets "0" before importing these helpers
os.environ.setdefault("TRITON_INTERPRET", "1")

import types  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from vllm.idiotsavant.vivo import corrector_formato as F  # noqa: E402
from vllm.idiotsavant.vivo import opciones  # noqa: E402
from vllm.idiotsavant.vivo.corrector import CapturaLiviana, Corrector  # noqa: E402
from vllm.idiotsavant.vivo.memoria import Memoria  # noqa: E402

# the real writer, before ``_corrector_principal`` stubs it out (run by hand)
_ESCRITOR = CapturaLiviana._escritor

P, K, NT = F.P, F.K, F.NT
FILAS = 5           # max_num_reqs = 4 plus the spare row
V = 12              # small vocabulary: lots of repeated n-grams and list hits


H = 32              # DFlash2 state width in the tests (2048 in the engine)


def _cfg(largo_n=1024, oculta=64, estado=0):
    return {"tope": 3.0, "largo_n": largo_n, "disco_gb": 1.0, "oculta": oculta,
            "estado": estado}


def _memoria(seed: int, dev: str = "cpu") -> Memoria:
    g = torch.Generator().manual_seed(seed)
    m = Memoria(FILAS - 1, P, 64, torch.device(dev), pares=256)
    n = m.N
    m.ids3.copy_(torch.randint(-1, V, (FILAS, NT, n), generator=g, dtype=torch.int32))
    m.ult3.copy_(torch.randint(0, 90, (FILAS, NT, n), generator=g, dtype=torch.int32))
    m.punt3.copy_(torch.rand(FILAS, NT, n, generator=g) * 4)
    m.veces3.copy_(torch.randint(0, 30, (FILAS, NT, n), generator=g,
                                 dtype=torch.int32))
    m.corr3.copy_(torch.randint(0, 2, (FILAS, NT, n), generator=g, dtype=torch.int8))
    m.beta_req.copy_(torch.rand(FILAS, P, generator=g) * 2)
    m.dec_req.copy_(torch.rand(FILAS, P, generator=g) * 50)
    m.forma_req.copy_(torch.arange(FILAS, dtype=torch.int32) % 3)
    m.vida_req.copy_(torch.rand(FILAS, generator=g) * 40)
    m.largo.fill_(100)
    m.modo_req.copy_(torch.arange(FILAS, dtype=torch.int32) % 2)
    m.cruce_req.fill_(0.5)
    for r in range(FILAS):
        for prev in range(V):
            hp = ((prev * 2654435761) % 4294967296) & (m.NK - 1)
            m.pkey[r, hp] = prev
            m.psuc[r, hp] = torch.randint(0, V, (m.S,), generator=g,
                                          dtype=torch.int32)
    return m


def _copia(seed: int, dev: str = "cpu") -> types.SimpleNamespace:
    """What ``copia.Copia`` leaves for the layer: per slot c[0 .. lc) (-1 past lc)
    and lc, random over the small vocabulary so that both copy signals fire."""
    g = torch.Generator().manual_seed(seed + 1000)
    lc = torch.randint(0, P + 1, (FILAS,), generator=g, dtype=torch.int32)
    cont = torch.randint(0, V, (FILAS, P), generator=g, dtype=torch.int32)
    cont[torch.arange(P)[None, :] >= lc[:, None].long()] = -1
    return types.SimpleNamespace(cont=cont.to(dev), lc=lc.to(dev))


def _par(seed: int, largo_n=1024, oculta=64, estado=0,
         dev: str = "cpu") -> tuple[Corrector, Corrector]:
    """(reference on the CPU, kernels on ``dev``) correctors over identical
    memories and copies."""
    cfg = _cfg(largo_n, oculta, estado)
    ref = Corrector(FILAS - 1, P, torch.device("cpu"), cfg, _memoria(seed),
                    principal=False, H=H, copia=_copia(seed))
    ker = Corrector(FILAS - 1, P, torch.device(dev), cfg, _memoria(seed, dev),
                    principal=False, H=H, copia=_copia(seed, dev))
    ref.kernels = False
    ker.kernels = True
    return ref, ker


def _anotar_pasos(corrs, seed: int, pasos: int = 6) -> None:
    g = torch.Generator().manual_seed(seed)
    idx = torch.tensor([0, 2, -1, 3], dtype=torch.int32)
    for _ in range(pasos):
        smp = torch.randint(0, V, (4, P + 1), generator=g, dtype=torch.int32)
        ns = torch.randint(0, P + 2, (4,), generator=g, dtype=torch.int32)
        for c in corrs:
            d = c.nkey.device
            c.anotar(idx.to(d), smp.to(d), ns.to(d))


def _comparar_tablas(a: Corrector, b: Corrector) -> None:
    assert torch.equal(a.nkey, b.nkey)
    assert torch.equal(a.ncnt, b.ncnt)
    assert torch.equal(a.hist, b.hist)
    assert torch.equal(a.nh, b.nh)
    assert int(a.desbordes) == int(b.desbordes)


@pytest.mark.parametrize("largo_n", [1024, 16])
def test_ngram_kernel_matches_reference(largo_n):
    ref, ker = _par(0, largo_n)
    _anotar_pasos((ref, ker), 1)
    _comparar_tablas(ref, ker)
    assert int(ref.ncnt.sum()) > 0
    if largo_n == 16:
        assert int(ref.desbordes) > 0
    ker.reiniciar(2)
    ref.reiniciar(2)
    _comparar_tablas(ref, ker)
    assert int(ker.nh[2]) == 0 and int(ker.ncnt[2].sum()) == 0


def _paso(seed: int, num_reqs: int = 4, dev: str = "cpu"):
    g = torch.Generator().manual_seed(seed)
    idx = torch.tensor([0, 2, 1, 3], dtype=torch.int32)[:num_reqs]
    cand = torch.randint(0, V, (num_reqs * P, K), generator=g, dtype=torch.int32)
    scores = (torch.randn(num_reqs * P, K, K, generator=g) * 3).half()
    spec = types.SimpleNamespace(
        input_buffers=types.SimpleNamespace(
            input_ids=torch.randint(0, V, (num_reqs * 2,), generator=g,
                                    dtype=torch.int32)),
        _anchor_indices=torch.arange(num_reqs, dtype=torch.int64) * 2,
        _q4_vivo={"unario": (torch.randn(num_reqs, P, K, generator=g) * 3).half(),
                  "h5": torch.randn(num_reqs, P, H, generator=g).bfloat16()},
        sample_idx_mapping=idx.repeat_interleave(P),
        temperature=torch.tensor([0.7, 0.3, 1.0, 0.0, 0.5]))
    grupo = torch.full((FILAS,), opciones.VIVO, dtype=torch.int32)
    grupo[1] = 1 - opciones.VIVO          # one request outside the live group
    vivo = types.SimpleNamespace(
        minp_req=1.0 + torch.rand(FILAS, P, generator=g),
        tau_req=0.5 + torch.rand(FILAS, P, generator=g),
        tramo_req=torch.tensor([0, 1, 2, 1, 0], dtype=torch.int32),
        grupo_req=grupo)
    # lo que deja el borrador fuera del grafo: candidatos, pares (f16) y lo propuesto
    c3 = cand.reshape(num_reqs, P, K)
    spec._q4_vivo["cand"] = c3.clone()
    spec._q4_vivo["pares"] = scores.reshape(num_reqs, P, K, K).clone()
    elegido = torch.randint(0, K, (num_reqs, P), generator=g)
    spec.draft_tokens = c3.gather(2, elegido[:, :, None])[:, :, 0].clone()
    spec._elegido = elegido
    if dev != "cpu":
        for ns_ in (spec, spec.input_buffers, vivo):
            for k, v in vars(ns_).items():
                if isinstance(v, torch.Tensor):
                    setattr(ns_, k, v.to(dev))
        spec._q4_vivo = {k: v.to(dev) for k, v in spec._q4_vivo.items()}
        cand, scores = cand.to(dev), scores.to(dev)
    return spec, vivo, cand, scores


def _pesos(oculta: int, seed: int, estado: int = 0) -> dict:
    r = np.random.default_rng(seed)
    pw = {"W1": (r.standard_normal((oculta, F.ENTRADA + estado)) * 0.5)
          .astype(np.float32),
          "b1": (r.standard_normal(oculta) * 0.1).astype(np.float32),
          "w2": (r.standard_normal(oculta) * 0.5).astype(np.float32),
          "b2": np.array([0.05], np.float32)}
    if estado:
        pw["A"] = (r.standard_normal((estado, H)) / np.sqrt(H)).astype(np.float32)
        pw["a"] = (r.standard_normal(estado) * 0.1).astype(np.float32)
    return pw


def _orden_cargar(pesos: dict, version: int) -> dict:
    return {"accion": "cargar", "version": version,
            "pesos": F.pesos_a_orden(pesos),
            "archivo": f"/x/v{version}.safetensors", "sha256": "0" * 64,
            "usar": True}


@pytest.mark.parametrize("oculta", [16, 64])
def test_signals_kernel_matches_reference(oculta):
    ref, ker = _par(3)
    _anotar_pasos((ref, ker), 4)
    for c in (ref, ker):
        assert "rechazo" not in c.orden(_orden_cargar(_pesos(oculta, 5), 7))
    spec, vivo, cand, scores = _paso(6)
    o_ref = ref.aplicar(spec, vivo, cand, scores, 4).clone()
    o_ker = ker.aplicar(spec, vivo, cand, scores, 4).clone()
    torch.testing.assert_close(ker.x.float(), ref.x.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(ker.g.float(), ref.g.float(), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(o_ker, o_ref, atol=5e-3, rtol=1e-3)
    # the request outside the live group (batch row 2 -> slot 1) is untouched, and
    # T = 0 (batch row 3 -> slot 3) gives the scores exactly with a layer loaded
    assert torch.equal(o_ker[2], scores.reshape(4, P, K, K)[2].float())
    assert torch.equal(o_ker[3], scores.reshape(4, P, K, K)[3].float())
    assert torch.equal(o_ref[3], scores.reshape(4, P, K, K)[3].float())
    # the layer moved the live rows
    assert not torch.equal(o_ker[0], scores.reshape(4, P, K, K)[0].float())
    assert float(ker.g.abs().max()) <= 3.0
    # both copy columns fire somewhere and are 0/1 values
    xc = ker.x[..., F.SENALES_VIVO.index("copia")].float()
    xh = ker.x[..., F.SENALES_VIVO.index("copia_hay")].float()
    assert float(xc.sum()) > 0 and float(xh.sum()) > float(xc.sum())
    assert set(xh.unique().tolist()) <= {0.0, 1.0} and bool((xc <= xh).all())


def test_copy_needs_the_copy_module():
    """Version 5 signals read the copy: no corrector without ``VLLM_Q4_VIVO_COPIA``."""
    with pytest.raises(ValueError, match="VLLM_Q4_VIVO_COPIA"):
        Corrector(FILAS - 1, P, torch.device("cpu"), _cfg(), _memoria(0),
                  principal=False, H=H)


def _comprobar_copia(c: Corrector, dev: str = "cpu") -> dict:
    """Hand case of ``copia`` / ``copia_hay`` (``corrector_formato.NORMALIZACION``):
    slot 0 with c = 40 41 42 43 44 (lc = 5). j = 0: k = 40 -> (1, 1), other k ->
    (0, 1). j = 1: prev 40, k = 41 -> (1, 1); prev 7 -> (0, 0) for every k. j = 3:
    prev 42, k = 43 (at index 9 of the 16) -> (1, 1). j = 5 >= lc: prev 44, k =
    40 -> (0, 0). Returns the x of the copy columns of those (j, prev) rows."""
    c.copia.cont[0] = torch.tensor([40, 41, 42, 43, 44] + [-1] * (P - 5),
                                   dtype=torch.int32)
    c.copia.lc[0] = 5
    spec, vivo, _, _ = _paso(12, num_reqs=1, dev=dev)
    cand = torch.arange(100, 100 + P * K, dtype=torch.int32).reshape(P, K)
    cand[0, 2] = 40          # j = 0: k index 2 is c[0]; row p = 2 of j = 1
    cand[0, 5] = 7           # prev 7 at j = 1 (row p = 5)
    cand[1, 4] = 41          # j = 1: k index 4 is c[1]
    cand[2, 6] = 42          # prev 42 at j = 3 (row p = 6)
    cand[3, 9] = 43          # j = 3: k index 9 is c[3]
    cand[4, 1] = 44          # prev 44 at j = 5 (row p = 1)
    cand[5, 0] = 40          # j = 5 >= lc
    pares = torch.zeros(P, K, K).half().to(dev)
    c.aplicar(spec, vivo, cand.to(dev), pares, 1)
    ic, ih = F.SENALES_VIVO.index("copia"), F.SENALES_VIVO.index("copia_hay")
    x = c.x[0].float().cpu()                              # [j, prev, k, D]
    filas = {"j0": (0, 0), "j1 prev 40": (1, 2), "j1 prev 7": (1, 5),
             "j3 prev 42": (3, 6), "j5 prev 44": (5, 1)}
    return {n: (x[j, p, :, ic].tolist(), x[j, p, :, ih].tolist())
            for n, (j, p) in filas.items()}


def _esperado_copia() -> dict:
    uno, cero = [1.0] * K, [0.0] * K

    def en(i):
        return [1.0 if m == i else 0.0 for m in range(K)]

    return {"j0": (en(2), uno), "j1 prev 40": (en(4), uno), "j1 prev 7": (cero, cero),
            "j3 prev 42": (en(9), uno), "j5 prev 44": (cero, cero)}


def test_copy_signals_hand_case():
    """j = 0 against c[0]; j >= 1 needs prev == c[j - 1]; nothing at j >= lc (also
    through the kernel in the interpreter)."""
    ref, ker = _par(4)
    for c in (ref, ker):
        assert _comprobar_copia(c) == _esperado_copia()


def _comprobar_largo(c: Corrector, dev: str = "cpu") -> dict:
    """One request whose emitted text is 20 21 22 23 24 30 31 25 20 21
    (``corrector_formato.CONTEXTO_LARGO``). j = 0 (context: the emitted text),
    k = 22: 21 -> 22 and 20 21 -> 22 appeared, 25 20 21 -> 22 did not: L = 2.
    j = 1, prev 22 (context: prev and the emitted text), k = 23: 20 21 22 -> 23
    appeared: L = 3. j = 2, prev 23 (context: prev only), k = 24: L = 1 (with the
    memory path it was 4: 20 21 22 23 -> 24); k = 25 never followed 23: L = 0.
    j = 3, prev 24, k = 30: L = 1. No row of j >= 2 has L above 1. Returns the
    four x."""
    idx = torch.tensor([0], dtype=torch.int32, device=dev)
    texto = [[20, 21, 22, 23, 24, 30, 31, 25], [20, 21, 0, 0, 0, 0, 0, 0]]
    for fila, ns in zip(texto, (8, 2)):
        c.anotar(idx, torch.tensor([fila + [0] * (P + 1 - 8)], dtype=torch.int32,
                                   device=dev), torch.tensor([ns], dtype=torch.int32,
                                                             device=dev))
    spec, vivo, _, _ = _paso(12, num_reqs=1, dev=dev)
    cand = torch.arange(100, 100 + P * K, dtype=torch.int32).reshape(P, K)
    cand[0, 3] = 22
    cand[1, 0] = 23
    cand[2, 0], cand[2, 1] = 24, 25
    cand[3, 0] = 30
    pares = torch.zeros(P, K, K).half().to(dev)
    c.aplicar(spec, vivo, cand.to(dev), pares, 1)
    col = F.SENALES_VIVO.index("largo")
    x = c.x[0, ..., col].float().cpu()                    # [j, prev, k]
    got = {"j0 22": float(x[0, 0, 3]), "j1 22->23": float(x[1, 3, 0]),
           "j2 23->24": float(x[2, 0, 0]), "j2 23->25": float(x[2, 0, 1]),
           "j3 24->30": float(x[3, 0, 0])}
    assert got == {"j0 22": 2 / 8, "j1 22->23": 3 / 8, "j2 23->24": 1 / 8,
                   "j2 23->25": 0.0, "j3 24->30": 1 / 8}, got
    assert float(x[2:].max()) <= 1 / 8
    return got


@pytest.mark.parametrize("kernels", [False, True])
def test_largo_context_rule(kernels):
    """``largo``: exact context at j = 0 and j = 1, only prev for j >= 2
    (``corrector_formato.CONTEXTO_LARGO``); reference and kernel."""
    ref, ker = _par(13)
    _comprobar_largo(ker if kernels else ref)


@pytest.mark.parametrize("kernels", [False, True])
def test_slot_zero_is_bitwise_identity(kernels):
    ref, ker = _par(8)
    c = ker if kernels else ref
    _anotar_pasos((c,), 9)
    spec, vivo, cand, scores = _paso(10)
    out = c.aplicar(spec, vivo, cand, scores, 4)
    assert torch.equal(out, scores.reshape(4, P, K, K).float())
    assert int(c.g.abs().max()) == 0
    # signals are still computed (for the capture) in the live rows
    assert float(c.x[0].abs().max()) > 0


def test_padded_layer_equals_format_reference():
    ref, ker = _par(11)
    _anotar_pasos((ker,), 12)
    pw = _pesos(16, 13)
    assert "rechazo" not in ker.orden(_orden_cargar(pw, 1))
    spec, vivo, cand, scores = _paso(14)
    ker.aplicar(spec, vivo, cand, scores, 4)
    r = 0                                # batch row 0 -> slot 0, tramo 0
    for j in range(P):
        z = F.entrada(ker.x[r, j].float().numpy(), np.zeros((K, K), np.int64),
                      np.full((K, K), j))
        esperado = np.clip(F.g(pw, z), -3.0, 3.0)
        filas = 1 if j == 0 else K
        np.testing.assert_allclose(ker.g[r, j, :filas].float().numpy(),
                                   esperado[:filas], atol=3e-2, rtol=2e-2)


def test_seamless_slots():
    _, c = _par(15)
    ptrs = [t.data_ptr() for t in (c.W1, c.b1, c.w2, c.b2, c.uso)]
    a, b = _pesos(16, 1), _pesos(64, 2)
    r1 = c.orden({**_orden_cargar(a, 1), "usar": False})
    assert r1["despues"]["usar"] == 0 and c.ranuras[1]["version"] == 1
    c.orden({"accion": "usar", "ranura": 1})
    assert int(c.uso[0]) == 1
    w1_servicio = c.W1[1].clone()
    c.orden(_orden_cargar(b, 2))                  # into slot 2, then in service
    assert c.usar == 2 and int(c.uso[0]) == 2 and c.ranuras[2]["version"] == 2
    assert torch.equal(c.W1[1], w1_servicio)      # previous layer intact
    c.orden({"accion": "usar", "ranura": 1})      # back without reloading
    assert c.usar == 1 and c.ranuras[1]["version"] == 1
    c.orden(_orden_cargar(a, 3))                  # slot 2 is the free one now
    assert c.usar == 2 and c.ranuras[2]["version"] == 3
    assert torch.equal(c.W1[1], w1_servicio)
    assert [t.data_ptr() for t in (c.W1, c.b1, c.w2, c.b2, c.uso)] == ptrs
    # rejected without touching anything
    antes = c.W1.clone()
    mal = _orden_cargar(_pesos(128, 4), 9)
    assert "rechazo" in c.orden(mal)
    nan = _pesos(16, 4)
    nan["b1"][0] = np.nan
    assert "rechazo" in c.orden(_orden_cargar(nan, 9))
    assert "rechazo" in c.orden({"accion": "usar", "ranura": 5})
    assert torch.equal(c.W1, antes) and c.usar == 2
    c.orden({"accion": "descartado", "version": 4,
             "prueba": {"nueva": 0.5, "anterior": 0.6, "filas": 10, "margen": 0.0}})
    c.orden({"accion": "tope", "tope": 2.0})
    assert float(c.tope_t[0]) == 2.0
    e = c.resumen()
    assert e["usar"] == 2
    assert e["ranuras"]["2"]["version"] == 3
    assert e["ranuras"]["2"]["archivo"] == "/x/v3.safetensors"
    assert e["cargados"] == 3 and e["descartados"] == 1
    assert e["historia"][-1]["que"] == "descartado"
    assert e["oculta_max"] == 64


def _fragmento(base, arranque: str, numero: int, filas: int):
    meta = np.zeros(filas, F.META)
    arr = {"meta": meta}
    for k, (forma, dt) in F.CAMPOS.items():
        arr[k] = np.zeros((filas, *forma), dt)
    return F.escribir_fragmento(base / arranque, numero, arr)


def test_rotate_disk_cap(tmp_path):
    viejos = [_fragmento(tmp_path, "a", i, 50) for i in range(3)]
    nuevos = [_fragmento(tmp_path, "b", i, 50) for i in range(2)]
    for i, d in enumerate(viejos + nuevos):
        t = 1_000_000 + i
        os.utime(d / "meta.npy", (t, t))
    huerfano = tmp_path / "a" / f"000009{F.PARCIAL}"
    huerfano.mkdir()
    (huerfano / "meta.npy").write_bytes(b"x" * 10)
    en_curso = tmp_path / "b" / f"000002{F.PARCIAL}"
    en_curso.mkdir()
    tam = sum(f.stat().st_size for f in viejos[0].iterdir())
    tope_gb = (2 * tam + tam // 2) / (1 << 30)    # room for two and a half
    out = F.rotar(tmp_path, tope_gb, en_curso=en_curso)
    assert out == {"fragmentos": 3, "bytes": 3 * tam, "parciales": 1,
                   "bytes_parciales": 10}
    assert not huerfano.exists() and en_curso.exists()
    assert [d.exists() for d in viejos + nuevos] == [False] * 3 + [True] * 2
    assert F.fragmentos(tmp_path / "b") == nuevos
    # a second pass with room changes nothing; without en_curso it is an orphan
    assert F.rotar(tmp_path, 1.0, en_curso=en_curso)["fragmentos"] == 0
    assert F.rotar(tmp_path, 1.0)["parciales"] == 1


def test_state_kernel_matches_reference():
    ref, ker = _par(20, estado=8)
    _anotar_pasos((ref, ker), 21)
    for c in (ref, ker):
        assert "rechazo" not in c.orden(_orden_cargar(_pesos(16, 22, estado=4), 1))
    spec, vivo, cand, scores = _paso(23)
    o_ref = ref.aplicar(spec, vivo, cand, scores, 4).clone()
    o_ker = ker.aplicar(spec, vivo, cand, scores, 4).clone()
    assert torch.equal(ref.r, ker.r) and float(ker.r[:4, :, :4].abs().max()) > 0
    assert int(ker.r[:4, :, 4:].abs().max()) == 0      # E = 4 padded into 8
    torch.testing.assert_close(ker.g.float(), ref.g.float(), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(o_ker, o_ref, atol=5e-3, rtol=1e-3)


def test_format1_in_state_engine_same_bits():
    _, sin = _par(30)
    _, con = _par(30, estado=8)
    pw = _pesos(16, 31)
    outs = []
    for c in (sin, con):
        _anotar_pasos((c,), 32)
        assert "rechazo" not in c.orden(_orden_cargar(pw, 1))
        spec, vivo, cand, scores = _paso(33)
        outs.append((c.aplicar(spec, vivo, cand, scores, 4).clone(), c.g.clone()))
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])


def test_format2_files_and_fragments(tmp_path):
    pw = _pesos(16, 40, estado=8)
    sha = F.escribir_pesos(tmp_path / "v3.safetensors", pw, 3)
    leido = F.leer_pesos((tmp_path / "v3.safetensors").read_bytes())
    assert leido["sha256"] == sha and leido["formato"] == F.FORMATO_ESTADO
    assert (leido["estado"], leido["H"], leido["oculta"]) == (8, H, 16)
    for k in pw:
        assert np.array_equal(leido["pesos"][k], pw[k])
    assert F.pesos_de_orden(F.pesos_a_orden(pw)).keys() == pw.keys()
    F.escribir_pesos(tmp_path / "v1.safetensors", _pesos(16, 41), 1)
    uno = F.leer_pesos((tmp_path / "v1.safetensors").read_bytes())
    assert uno["formato"] == F.FORMATO_SIN and uno["estado"] == 0
    _, sin = _par(42)
    assert "rechazo" in sin.orden(_orden_cargar(pw, 3))
    _, chico = _par(42, estado=8)
    assert "rechazo" in chico.orden(_orden_cargar(_pesos(16, 43, estado=16), 4))
    # optional h field
    filas = 3
    arr = {"meta": np.zeros(filas, F.META)}
    for k, (forma, dt) in F.CAMPOS.items():
        arr[k] = np.zeros((filas, *forma), dt)
    h = torch.randn(filas, P, H).bfloat16()
    arr[F.CAMPO_H] = h.view(torch.int16).numpy()
    d = F.escribir_fragmento(tmp_path / "c", 0, arr)
    back = F.leer_fragmento(d)
    assert np.array_equal(F.h_float32(back[F.CAMPO_H]), h.float().numpy())
    assert F.bytes_por_fila(H) - F.bytes_por_fila() == 2 * P * H


@pytest.mark.parametrize("kernels", [False, True])
def test_zero_last_layer_is_bitwise_identity(kernels):
    ref, ker = _par(50)
    c = ker if kernels else ref
    _anotar_pasos((c,), 51)
    assert "rechazo" not in c.orden(_orden_cargar(F.cero(semilla=3, oculta=32), 1))
    assert c.usar == 1
    spec, vivo, cand, scores = _paso(52)
    spec.sample_idx_mapping[2 * P:3 * P] = -1      # a batch row with no request
    c.x.zero_()
    c.g.fill_(1.0)
    out = c.aplicar(spec, vivo, cand, scores, 4)
    assert torch.equal(out, scores.reshape(4, P, K, K).float())
    # g is written only where the layer computes: j = 0 has a single row (p = 0),
    # j >= 1 all K rows; the other positions keep the 1.0 filled above
    escrito = torch.ones(P, K, dtype=torch.bool)
    escrito[0, 1:] = False
    for r in (0, 1, 3):
        assert int(c.g[r][escrito].abs().max()) == 0
        assert float(c.g[r][~escrito].min()) == 1.0
    # the empty row: neither signals nor g written
    assert int(c.x[2].abs().max()) == 0 and float(c.g[2].min()) == 1.0


def _corrector_principal(tmp_path, monkeypatch, seed: int,
                         dev: str = "cpu") -> Corrector:
    from vllm.idiotsavant.vivo import corrector as C

    monkeypatch.setenv("VLLM_Q4_VIVO_DIR", str(tmp_path / "corridas"))
    monkeypatch.setattr(C.CapturaLiviana, "_escritor", lambda self: None)
    c = Corrector(FILAS - 1, P, torch.device(dev), _cfg(), _memoria(seed, dev),
                  principal=True, H=H, copia=_copia(seed, dev))
    return c


def _comprobar_captura(c: Corrector, dev: str = "cpu") -> dict:
    """One proposal -> rejection log p -> verification -> closed block -> rows,
    checked against the corrector's own buffers; returns the rows."""
    cap = c.cap
    _anotar_pasos((c,), 61)
    assert "rechazo" not in c.orden(_orden_cargar(_pesos(16, 62), 4))
    spec, vivo, cand, scores = _paso(63, dev=dev)
    c.aplicar(spec, vivo, cand, scores, 4)
    idx_c = torch.tensor([0, 2, 1, 3], dtype=torch.int32)
    idx = idx_c.to(dev)
    cap.propuesto(spec, vivo, idx, None, None, idx_np=idx_c.numpy())
    # rejection: one verified row per (request, j < P) with its log p
    estado = idx.to(torch.int64).repeat_interleave(P)
    paso = torch.arange(P, device=dev).repeat(4)
    lp = torch.randn(4 * P, K).to(dev)
    cap.rechazo(lp, estado, paso, torch.ones(4 * P, dtype=torch.bool, device=dev))
    smp = torch.randint(0, V, (4, P + 1), dtype=torch.int32).to(dev)
    ns = torch.tensor([3, 2, 4, 0], dtype=torch.int32, device=dev)  # slot 3: none
    pedidos = np.array([10, 12, 11, 13], np.int64)
    cap.verificado(idx, idx_c.numpy(), smp, ns, pedidos, 7,
                   np.array([P, P, P, P]))
    cap.cerrar()
    filas = cap._armar(cap.cola.get_nowait())
    assert cap.libre == [True, True]
    # only the live group (slot 1 is control) with something verified (slot 3 not)
    assert filas["meta"]["pedido"].tolist() == [10, 12]
    m = filas["meta"]
    assert m["ns"].tolist() == [3, 2] and m["paso"].tolist() == [7, 7]
    assert m["nb"].tolist() == [P, P]
    assert m["version"].tolist() == [4, 4] and m["ranura"].tolist() == [1, 1]
    assert np.allclose(m["tope"], 3.0) and np.allclose(m["rep"], 1.0)
    assert np.all(m["top_k"] == 2 ** 24) and np.allclose(m["top_p"], 1.0)
    assert np.allclose(m["min_p"], 0.0) and np.allclose(m["temp"], [0.7, 1.0])
    for i, b in enumerate((0, 1)):                   # batch rows 0 and 1
        # the walked index: the first candidate equal to the proposed token
        c3 = spec._q4_vivo["cand"][b].cpu()
        el = (c3 == spec.draft_tokens[b].cpu()[:, None]).to(torch.int8).argmax(-1)
        el = el.numpy()
        assert filas["idx"][i].tolist() == el.tolist()
        fila = [0] + el[:-1].tolist()
        for j in range(P):
            s_ = c.s_srv[b, j, fila[j]].cpu().numpy()
            assert np.array_equal(filas["s"][i, j], s_)
            assert np.array_equal(filas["x"][i, j], c.x[b, j, fila[j]].cpu().numpy())
            assert np.array_equal(filas["g"][i, j], c.g[b, j, fila[j]].cpu().numpy())
        assert np.array_equal(filas["lp"][i], lp[b * P:(b + 1) * P].cpu().numpy())
        n_ = int(ns[b])
        assert filas["emit"][i, :n_].tolist() == smp[b, :n_].tolist()
        assert (filas["emit"][i, n_:] == -1).all()
    assert filas["pen_prompt"].dtype == np.uint8 and (filas["pen_prompt"] == 255).all()
    return filas


def test_light_capture_path(tmp_path, monkeypatch):
    c = _corrector_principal(tmp_path, monkeypatch, 60)
    cap = c.cap
    assert cap.carpeta.is_dir()                       # from startup (A4)
    filas = _comprobar_captura(c)
    # a failed write leaves no .parcial and the next one works (B6)
    estorbo = cap.carpeta / f"{cap.fragmentos:06d}{F.PARCIAL}"
    estorbo.mkdir()
    with pytest.raises(FileExistsError):
        cap._escribir([filas])
    assert not estorbo.exists()
    cap._escribir([filas])
    back = F.leer_fragmento(F.fragmentos(cap.carpeta)[0])
    for k in F.CAMPOS:
        assert np.array_equal(back[k], filas[k], equal_nan=True), k
    assert c.resumen()["captura"]["carpeta"] == str(cap.carpeta)


def test_flush_without_wait(tmp_path, monkeypatch):
    """``volcar`` with ``esperar`` false (the live trainer, every round) never blocks
    the step: with nothing open only the mark goes and the writer writes no empty
    fragment; while stepping, the next proposal closes the block (the previous step
    already verified) and queues the mark, and the writer writes exactly the
    verified rows; idle, the order closes the block itself."""
    import threading

    from vllm.idiotsavant.vivo import corrector as C

    c = _corrector_principal(tmp_path, monkeypatch, 64)
    cap = c.cap
    r = c.orden({"accion": "volcar", "esperar": False})
    assert r["volcado"]["modo"] == "sin filas abiertas" and r["volcado"]["marca"]
    assert r["antes"] == r["despues"]
    cap.cola.put(C._FIN)
    _ESCRITOR(cap)
    assert F.fragmentos(cap.carpeta) == []

    _anotar_pasos((c,), 65)
    assert "rechazo" not in c.orden(_orden_cargar(_pesos(16, 66), 4))
    spec, vivo, cand, scores = _paso(67)
    c.aplicar(spec, vivo, cand, scores, 4)
    idx = torch.tensor([0, 2, 1, 3], dtype=torch.int32)
    cap.propuesto(spec, vivo, idx, None, None, idx_np=idx.numpy())
    estado = idx.to(torch.int64).repeat_interleave(P)
    paso = torch.arange(P).repeat(4)
    cap.rechazo(torch.randn(4 * P, K), estado, paso,
                torch.ones(4 * P, dtype=torch.bool))
    cap.verificado(idx, idx.numpy(), torch.randint(0, V, (4, P + 1),
                                                   dtype=torch.int32),
                   torch.tensor([3, 2, 4, 0], dtype=torch.int32),
                   np.array([10, 12, 11, 13], np.int64), 7, np.array([P] * 4))
    r = c.orden({"accion": "volcar", "esperar": False})["volcado"]
    assert (r["modo"], r["filas_abiertas"], r["marca"]) == ("al proximo paso", 4,
                                                             False)
    assert cap.cola.empty() and cap.base == 4
    spec, vivo, cand, scores = _paso(68)
    c.aplicar(spec, vivo, cand, scores, 4)
    cap.propuesto(spec, vivo, idx, None, None, idx_np=idx.numpy())
    assert not cap.volcar_pendiente and cap.base == 4
    bloque = cap.cola.get_nowait()
    assert bloque[1] == 4 and cap.cola.get_nowait() == (C._VOLCAR, None)
    # the mark alone (no _FIN, no full fragment) makes the writer write
    escrito = threading.Event()
    cap.cola.put(bloque)
    cap.cola.put((C._VOLCAR, escrito))
    hilo = threading.Thread(target=_ESCRITOR, args=(cap,), daemon=True)
    hilo.start()
    assert escrito.wait(30)
    frs = F.fragmentos(cap.carpeta)
    assert len(frs) == 1
    pedidos = F.leer_fragmento(frs[0])["meta"]["pedido"].tolist()
    assert pedidos and set(pedidos) <= {10, 11, 12}
    cap.cola.put(C._FIN)
    hilo.join(30)
    assert len(F.fragmentos(cap.carpeta)) == 1

    monkeypatch.setattr(cap, "ultimo_propuesto", 0.0)
    r = c.orden({"accion": "volcar", "esperar": False})["volcado"]
    assert (r["modo"], r["filas_abiertas"], r["marca"]) == ("cerrado", 4, True)
    assert cap.base == 0 and cap.cola.get_nowait()[1] == 4
    assert cap.cola.get_nowait() == (C._VOLCAR, None)


@pytest.mark.parametrize("kernels,contiguo", [(False, True), (True, True),
                                              (True, False)])
def test_light_rejection_hook(tmp_path, monkeypatch, kernels, contiguo):
    """``contiguo`` False: logits not contiguous along the vocabulary go through
    the torch path (counted), with the same result."""
    from vllm.idiotsavant.vivo import control

    c = _corrector_principal(tmp_path, monkeypatch, 70)
    c.kernels = kernels
    g = torch.Generator().manual_seed(71)
    cache = torch.randint(0, 40, (FILAS, P, K), generator=g)
    vivo = types.SimpleNamespace(
        spec=types.SimpleNamespace(_cached_candidate_ids=cache), P=P, corr=c)
    # slots 2 and 0 proposed into capture rows 10 and 20
    fila_de = {2: 10, 0: 20}
    for r, f in fila_de.items():
        c.cap.fila_de[r] = f
    # two requests (slots 2 and 0): 3 and 2 draft rows plus the bonus row each
    req_state = torch.tensor([2, 2, 2, 2, 0, 0, 0])
    paso = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    cu = torch.tensor([0, 4, 7], dtype=torch.int32)
    x = torch.randn(7, 50, generator=g)
    # masked logits (top-k, top-p): a whole vocabulary part at -inf in row 0
    x[0, :8] = float("-inf")
    x[4, 3:9] = float("-inf")
    xs = x if contiguo else x.t().contiguous().t()
    control.Vivo._rechazo_corrector(vivo, xs[:, :40], cu, req_state, paso)
    assert c.cap.no_contiguo == ({} if contiguo or not kernels else {"logits": 1})
    ls = torch.log_softmax(x[:, :40], -1)
    for fila, (r, j) in enumerate(zip(req_state.tolist(), paso.tolist(),
                                      strict=True)):
        esperado = ls[fila, cache[r, j]]
        borr = j < (3 if r == 2 else 2)
        if borr:
            torch.testing.assert_close(c.cap.lp[fila_de[r], j], esperado,
                                       atol=1e-5, rtol=1e-5)
    assert bool(torch.isnan(c.cap.lp[10, 3]).all())    # the bonus row: not written
    assert bool(torch.isnan(c.cap.lp[20, 2]).all())
    # nothing else touched but the spare row
    otras = [i for i in range(c.cap.sobra) if i not in fila_de.values()]
    assert bool(torch.isnan(c.cap.lp[otras]).all())


def test_capture_blocks(tmp_path, monkeypatch):
    """Two blocks on the device: a full block is copied once on switching and its
    rows come out in order; with the other block still not harvested the full one is
    discarded and counted; a step with no draft (nb = 0) is not kept and counted."""
    from vllm.idiotsavant.vivo import corrector as C

    monkeypatch.setattr(C, "BLOQUE", 8)
    c = _corrector_principal(tmp_path, monkeypatch, 90)
    cap = c.cap
    spec, vivo, cand, scores = _paso(91)
    c.aplicar(spec, vivo, cand, scores, 4)
    idx = torch.tensor([0, 2, 1, 3], dtype=torch.int32)
    smp = torch.randint(0, V, (4, P + 1), dtype=torch.int32)
    ns = torch.tensor([3, 2, 4, 1], dtype=torch.int32)
    pedidos = np.array([10, 12, 11, 13], np.int64)
    nb = np.array([P, 0, P, P])            # slot 2: a step with no draft
    for paso in range(1, 6):
        cap.propuesto(spec, vivo, idx, None, None)
        cap.verificado(idx, idx.numpy(), smp, ns, pedidos, paso, nb)
        if paso == 3:     # the third proposal did not fit: block 0 copied
            assert cap.b == 1 and cap.libre == [False, True] and cap.llamadas == 1
    # the fifth did not fit in block 1 and block 0 was not harvested: block 1 is
    # discarded (its rows counted: the 4 verified rows of steps 3 and 4) and reused
    assert cap.descartadas["bloque"] == 2 * 4 and cap.b == 1 and cap.base == 4
    filas = cap._armar(cap.cola.get_nowait())
    assert cap.libre == [True, True]
    assert filas["meta"]["paso"].tolist() == [1, 1, 2, 2]
    assert filas["meta"]["pedido"].tolist() == [10, 13] * 2
    assert cap.descartadas["sin_borrador"] == 2
    assert cap.cola.empty()


@pytest.mark.parametrize("muestreo", ["no", "si", "no_contiguo"])
def test_capture_kernels_match_reference(tmp_path, monkeypatch, muestreo):
    """The capture kernels (proposal fields and emitted tokens) write the same bits
    into the block rows and the slot -> row map as the torch path, with and without
    penalties and draft filters, a batch row with no request and a proposed token
    that is not among the candidates. A penalty table not contiguous along the
    vocabulary goes through the torch path, counted."""
    c = _corrector_principal(tmp_path, monkeypatch, 95)
    cap = c.cap
    _anotar_pasos((c,), 96)
    assert "rechazo" not in c.orden(_orden_cargar(_pesos(16, 97), 3))
    spec, vivo, cand, scores = _paso(98)
    c.aplicar(spec, vivo, cand, scores, 4)
    spec.draft_tokens[1, 2] = V + 5
    g = torch.Generator().manual_seed(99)
    pen = st = None
    if muestreo != "no":
        mask = torch.randint(-2 ** 31, 2 ** 31 - 1, (FILAS, 4), generator=g,
                             dtype=torch.int32)
        pen = types.SimpleNamespace(
            prompt_bin_mask=mask[:, ::2] if muestreo == "no_contiguo" else mask,
            output_bin_counts=torch.randint(0, 40000, (FILAS, V), generator=g,
                                            dtype=torch.int32))
        st = types.SimpleNamespace(
            params=torch.rand(5, FILAS, generator=g), penalties=True, filters=True,
            top_k=torch.tensor([20, 2 ** 30, 5, 7, 1], dtype=torch.int32))
    idx = torch.tensor([0, -1, 1, 3], dtype=torch.int32)
    smp = torch.randint(0, V, (4, P + 1), generator=g, dtype=torch.int32)
    ns = torch.tensor([3, 2, 8, 0], dtype=torch.int32)
    pedidos = np.array([10, 12, 11, 13], np.int64)
    salida = []
    for kernels in (False, True):
        c.kernels = kernels
        for buf in (cap.bi, cap.b32, cap.b16):
            buf.zero_()
        cap.fila_de.fill_(cap.sobra)
        cap.base = 3
        cap.propuesto(spec, vivo, idx, pen, st, idx_np=idx.numpy())
        cap.verificado(idx, idx.numpy(), smp, ns, pedidos, 5, np.full(4, P))
        salida.append([t.clone() for t in (cap.bi, cap.b32, cap.b16, cap.fila_de)])
    enteros = {torch.float32: torch.int32, torch.float16: torch.int16}
    for a, b in zip(*salida, strict=True):
        assert torch.equal(a.view(enteros.get(a.dtype, a.dtype)),
                           b.view(enteros.get(b.dtype, b.dtype)))
    bi = salida[1][0]
    assert int(bi[3:7].abs().sum()) > 0
    assert int(bi[7:cap.sobra].abs().sum()) == 0
    assert salida[1][3].tolist()[:4] == [3, 5, cap.sobra, 6]
    assert cap.no_contiguo == ({"penalizaciones": 1} if muestreo == "no_contiguo"
                               else {})


def _comprobar_calentar(c: Corrector, dev: str = "cpu") -> dict:
    """``calentar`` runs every kernel outside the graph once and leaves the n-gram
    table, the capture rows and the slot -> row map as they were."""
    spec, vivo, _, _ = _paso(110, dev=dev)
    _anotar_pasos((c,), 111)
    cap = c.cap
    so = cap.sobra
    enteros = {torch.float32: torch.int32, torch.float16: torch.int16}

    def foto():
        t = [c.nkey, c.ncnt, c.hist, c.nh, c.desbordes, cap.bi[:so], cap.b32[:so],
             cap.b16[:so], cap.fila_de]
        return [x.clone().view(enteros.get(x.dtype, x.dtype)) for x in t]

    antes = foto()
    r = c.calentar(vivo, spec)
    # n-grams x2, proposal x8 (penalties x parameters), emitted x2, log p 2 x8
    # (slot and position int32/int64, logits float32/bf16)
    assert r["lanzamientos"] == 28 and cap.calentado == r
    for a, b in zip(antes, foto(), strict=True):
        assert torch.equal(a, b)
    assert not cap.no_contiguo
    return r


def test_warmup_leaves_state_untouched(tmp_path, monkeypatch):
    c = _corrector_principal(tmp_path, monkeypatch, 105)
    assert c.calentar(None) == {}            # torch path: nothing to compile
    c.kernels = True
    _comprobar_calentar(c)


def test_trainer_bodies(tmp_path, monkeypatch):
    from vllm.idiotsavant.vivo import rutas

    monkeypatch.setenv("VLLM_Q4_VIVO_DIR", str(tmp_path / "corridas"))
    _, c = _par(80)
    ruta = tmp_path / "entrenos" / "v5.safetensors"
    ruta.parent.mkdir()
    pw = _pesos(16, 81)
    sha = F.escribir_pesos(ruta, pw, 5)
    prueba = {"nueva": 0.52, "anterior": 0.48, "filas": 120, "margen": 0.01}
    cuerpos = [{"ranura": 1, "version": 5, "archivo": str(ruta), "sha256": sha,
                "prueba": prueba},
               {"usar": 1},
               {"descartado": {**prueba, "version": 6}}]
    assert c.capa_metricas()["anterior"] is None
    for cuerpo in cuerpos:
        o = rutas._validar_corrector(cuerpo)
        r = c.orden(o)
        assert "rechazo" not in r, (cuerpo, r)
    assert c.usar == 1 and c.ranuras[1]["version"] == 5
    # the Prometheus gauges read the same counters as /vivo/estado
    m, res = c.capa_metricas(), c.resumen()
    assert m["actual"]["version"] == res["version"] == 5
    assert m["anterior"]["version"] == res["anterior"]["version"] == 0
    for rol, bloque in (("actual", res["en_servicio"]), ("anterior", res["anterior"])):
        assert m[rol]["aceptacion"] == (bloque or {}).get("aceptacion")
    assert c.ranuras[1]["prueba"] == prueba and c.descartados == 1
    np.testing.assert_array_equal(c.W1[1, :16, :F.ENTRADA].numpy(), pw["W1"])
    # wrong version or sha, a slot that is not the free one, a file outside
    with pytest.raises(ValueError):
        rutas._validar_corrector({**cuerpos[0], "version": 9})
    with pytest.raises(ValueError):
        rutas._validar_corrector({**cuerpos[0], "sha256": "0" * 64})
    assert "rechazo" in c.orden(rutas._validar_corrector(cuerpos[0]))  # 1 in service
    afuera = tmp_path.parent / f"{tmp_path.name}_afuera.safetensors"
    F.escribir_pesos(afuera, pw, 5)
    with pytest.raises(ValueError):
        rutas._validar_corrector({**cuerpos[0], "archivo": str(afuera)})
    afuera.unlink()


def test_service_history_and_no_false_previous():
    """``usar`` toward what is already in service moves nothing (no false
    ``anterior``, no slot change); ``anterior`` only after a real version change;
    the service history (``vllm:q4_vivo_capa_historia``) keeps one entry per
    version, the one in service first, its load test and its counters, and only the
    last ``HISTORIA_SERVICIO`` versions."""
    from vllm.idiotsavant.vivo import corrector as C

    _, c = _par(90)
    c.orden({"accion": "usar", "ranura": 0})          # cero on cero
    m = c.capa_metricas()
    assert m["anterior"] is None and len(c.cambios) == 0
    assert [(x["version"], x["orden"]) for x in m["historia"]] == [(0, 0)]
    prueba = {"nueva": 0.6, "anterior": 0.55, "margen": 0.01, "superior": 0.03,
              "pedidos": 7, "posiciones": 900, "filas": 900, "contra": 0}
    c.orden({**_orden_cargar(_pesos(16, 91), 1), "prueba": prueba})
    c.orden({"accion": "usar", "ranura": 0})          # back to zero: anterior 1
    c.orden({"accion": "usar", "ranura": 0})          # again: nothing moves
    m = c.capa_metricas()
    assert m["actual"]["version"] == 0 and m["anterior"]["version"] == 1
    assert len(c.cambios) == 2
    h = {x["version"]: x for x in m["historia"]}
    assert [x["version"] for x in m["historia"]] == [0, 1]
    assert h[1]["orden"] == 1 and h[1]["contra"] == 0
    assert (h[1]["prueba_inferior"], h[1]["prueba_superior"]) == (0.01, 0.03)
    assert (h[1]["prueba_pedidos"], h[1]["prueba_posiciones"]) == (7, 900)
    assert h[0]["prueba_nueva"] is None and h[0]["cargada_s"] >= h[1]["cargada_s"]
    acept = c.resumen()["aceptacion_por_version"]
    assert h[1]["propuestas"] == acept["1"]["verificadas"]
    assert c.resumen()["servicio"] == c.historia_servicio()
    for v in range(2, 2 + C.HISTORIA_SERVICIO):
        c.orden(_orden_cargar(_pesos(16, 91 + v), v))
    vers = [x["version"] for x in c.capa_metricas()["historia"]]
    assert len(vers) == C.HISTORIA_SERVICIO and vers[0] == 1 + C.HISTORIA_SERVICIO
    assert 0 not in vers and 1 not in vers


def test_engine_fragment_check(tmp_path, monkeypatch):
    """``vivo_engine`` row ``fragmentos``: ok with closed fragments whose log p has
    no NaN where verified (j < ns; -inf is p = 0, fine; NaN beyond is fine), MAL
    with a NaN in a verified
    position or with no fragment at all."""
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"
                           / "idiotsavant" / "qwen4"))
    import vivo_engine as ve

    filas_ = []
    panel = types.SimpleNamespace(anotar=filas_.append)
    raiz = tmp_path / "arranque"
    assert not ve._corrector_fragmentos(panel, "t", {"carpeta": str(raiz)})
    filas = 4
    arr = {"meta": np.zeros(filas, F.META)}
    for k, (forma, dt) in F.CAMPOS.items():
        arr[k] = np.zeros((filas, *forma), dt)
    arr["meta"]["ns"] = [1, 3, P + 1, 2]
    arr["meta"]["nb"] = P
    arr["lp"][:] = -1.5
    arr["lp"][0, 1:] = np.nan                      # beyond ns: not checked
    arr["lp"][1, 0, 3:] = -np.inf                  # p = 0 (filters): legitimate
    arr["lp"][1, 1, :] = -np.inf                   # a verified position all at 0
    F.escribir_fragmento(raiz, 0, arr)
    assert ve._corrector_fragmentos(panel, "t", {"carpeta": str(raiz)}), filas_[-1]
    assert "1 cerrados" in filas_[-1] and "4 filas" in filas_[-1]
    # verified positions: 1 + 3 + P + 2; one of them with no candidate alive
    n_pos = 1 + 3 + P + 2
    assert f"({n_pos - 1} de {n_pos})" in filas_[-1]
    assert f"({n_pos * K - K - (K - 3)} de {n_pos * K})" in filas_[-1]
    # a trimmed draft (nb = 2) all accepted (ns = 3): j = 2 is the Qwen4's extra
    # token, with no proposal verified, and its NaN log p is not checked; a step
    # with no draft (nb = 0, ns = 1) has no verified position at all
    corto = {k: v.copy() for k, v in arr.items()}
    corto["meta"]["ns"] = [3, 1, P + 1, 2]
    corto["meta"]["nb"] = [2, 0, P, P]
    corto["lp"][0] = -1.5
    corto["lp"][0, 2:] = np.nan
    corto["lp"][1] = np.nan
    F.escribir_fragmento(tmp_path / "corto", 0, corto)
    assert ve._corrector_fragmentos(panel, "t", {"carpeta": str(tmp_path / "corto")})
    arr["lp"][1, 2, 5] = np.nan                    # j = 2 < ns = 3: verified
    F.escribir_fragmento(raiz, 1, arr)
    assert not ve._corrector_fragmentos(panel, "t", {"carpeta": str(raiz)})
    assert "MAL" in filas_[-2]
    # the detail row: where the NaN falls
    assert "fragmentos   nan" in filas_[-1] and "j 2, ns 3, nb 7" in filas_[-1]
    # capture off on purpose (tasas --sin-captura): no fragment is a dato, a NaN
    # in what was already written is still MAL
    vacio = {"carpeta": str(tmp_path / "vacio")}
    assert ve._corrector_fragmentos(panel, "t", vacio, captura_apagada=True)
    assert "dato (captura apagada" in filas_[-1]
    assert not ve._corrector_fragmentos(panel, "t", {"carpeta": str(raiz)},
                                        captura_apagada=True)
    assert "MAL" in filas_[-2]
    # row "metricas capa": the gauges against the corrector block of /vivo/estado
    corr = {"version": 3, "en_servicio": {"aceptacion": 0.6},
            "anterior": {"version": 0, "aceptacion": 0.5}}
    pre = "vllm:q4_vivo_capa_"
    bien = {(pre + "version", (("rol", "actual"),)): 3.0,
            (pre + "version", (("rol", "anterior"),)): 0.0,
            (pre + "aceptacion", (("rol", "actual"),)): 0.6004,
            (pre + "aceptacion", (("rol", "anterior"),)): 0.5}
    monkeypatch.setattr(ve, "http", lambda ruta, k, *a: {"corrector": corr})
    monkeypatch.setattr(ve, "CAPA_METRICAS_S", 0.0)
    for m, malos in ((bien, 0), ({**bien, (pre + "version", (("rol", "actual"),)):
                                  2.0}, 1),
                     ({x: v for x, v in bien.items() if "anterior" not in x[1][0]},
                      1)):
        monkeypatch.setattr(ve.vivo_carga, "metricas", lambda url, m=m: m)
        assert ve._capa_metricas(panel, "t", "k") == malos, filas_[-1]
    assert filas_[-1].startswith("metricas capa MAL")
    # _datos{tramo} adds up to the capture rows; _avance is only a dato
    corr["captura"] = {"filas": 37}
    datos = {(pre + "datos", (("tramo", t),)): v
             for t, v in (("pensamiento", 7.0), ("respuesta", 0.0),
                          ("herramienta", 30.0))}
    for m, malos in (({**bien, **datos, (pre + "avance", ()): 0.25}, 0),
                     ({**bien, **datos, (pre + "datos", (("tramo", "respuesta"),)):
                       1.0}, 1)):
        monkeypatch.setattr(ve.vivo_carga, "metricas", lambda url, m=m: m)
        assert ve._capa_metricas(panel, "t", "k") == malos, filas_[-1]
    assert "avance" in filas_[-2] and "0.250" in filas_[-2]
    # _historia{version, dato} against the servicio block of /vivo/estado: the
    # counters of the version in service move between reads (a dato), the rest
    # must match; a version left out of /metrics is MAL
    corr["servicio"] = [
        {"version": 3, "orden": 0, "cargada_s": 200.0, "contra": 0,
         "prueba_inferior": 0.004, "prueba_superior": None, "aceptadas": 90,
         "propuestas": 120},
        {"version": 0, "orden": 1, "cargada_s": 100.0, "contra": None,
         "aceptadas": 50, "propuestas": 80}]
    hi = {(pre + "historia", (("dato", d), ("version", v))): x
          for v, d, x in (("3", "orden", 0.0), ("3", "cargada_s", 200.0),
                          ("3", "contra", 0.0), ("3", "prueba_inferior", 0.004),
                          ("3", "aceptadas", 88.0), ("3", "propuestas", 118.0),
                          ("0", "orden", 1.0), ("0", "cargada_s", 100.0),
                          ("0", "aceptadas", 50.0), ("0", "propuestas", 80.0))}
    sin_v0 = {x: v for x, v in hi.items() if ("version", "0") not in x[1]}
    for m, malos in (({**bien, **datos, **hi}, 0), ({**bien, **datos, **sin_v0}, 1),
                     ({**bien, **datos, **hi, (pre + "historia", (
                         ("dato", "aceptadas"), ("version", "0"))): 49.0}, 1)):
        monkeypatch.setattr(ve.vivo_carga, "metricas", lambda url, m=m: m)
        assert ve._capa_metricas(panel, "t", "k") == malos, filas_[-1]
    assert "historia MAL" in filas_[-1]
    # row "orden cero" (tasas --cero): the dashboard order against the engine
    def respuesta(marca_ok, usar=(0, 0), estado=0):
        def h(ruta, k, cuerpo=None):
            if cuerpo is None:
                return {"corrector": {"usar": estado, "version": 0}}
            assert cuerpo["accion"] == "cero"
            return {"resultados": [{"antes": {"version": 3},
                                    "despues": {"usar": u, "version": u}}
                                   for u in usar],
                    "marca": {"ok": marca_ok, "ruta": "/x/cero.json"}}
        return h

    for h, malos in ((respuesta(True), 0), (respuesta(False), 1),
                     (respuesta(True, usar=(0, 1)), 1),
                     (respuesta(True, estado=1), 1)):
        monkeypatch.setattr(ve, "http", h)
        assert ve._orden_cero(panel, "t", "k") == malos, filas_[-1]
    assert filas_[-1].startswith("orden cero   MAL")
    # opencode row "lista": closed requests and words during the session
    campos = ["pedidos", "palabras", "llenas", "caidas", "sembradas"]
    antes = {"campos": campos, "vivo": {"cerrados": [2, 100, 0, 5, 0],
                                        "abiertos": [0, 0, 0, 0, 0]}}
    despues = {"campos": campos, "vivo": {"cerrados": [6, 2500, 1, 45, 0],
                                          "abiertos": [1, 300, 0, 0, 0]},
               "pedidos": {"a": {"grupo": "vivo", "palabras": 600, "caidas": 0},
                           "b": {"grupo": "vivo", "palabras": 10, "caidas": 0},
                           "c": {"grupo": "control", "palabras": 900}}}
    x = ve.fila_lista(antes, despues)
    assert x.startswith("lista        ok ") and "4 pedidos cerrados" in x
    assert "2400 palabras" in x and "media 600" in x and "1 pedidos: p50 600" in x
    assert ve.fila_lista(despues, despues).startswith("lista        MAL")
    assert ve.fila_lista(None, None).startswith("lista        MAL")
    # tasas and opencode: beta 0/0/0 unless --beta-lista says otherwise
    ap = types.SimpleNamespace
    assert ve.beta_lista(ap(beta_lista="0,0,0")) == (0.0, 0.0, 0.0)
    assert ve.beta_lista(ap(beta_lista="1,1,2")) == ve.BETA_LISTA
    for malo in ("1,1", "a,b,c", "-1,0,0"):
        with pytest.raises(SystemExit):
            ve.beta_lista(ap(beta_lista=malo))


def test_fragment_version1_and_verified_positions(tmp_path):
    """A version-1 fragment (no ``nb``) is read with nb = P; ``verificadas`` is
    j < min(ns, nb, P)."""
    filas = 3
    arr = {"meta": np.zeros(filas, F.META)}
    for k, (forma, dt) in F.CAMPOS.items():
        arr[k] = np.zeros((filas, *forma), dt)
    arr["meta"]["ns"] = [2, P + 1, 4]
    arr["meta"]["nb"] = [P, P, 3]
    d = F.escribir_fragmento(tmp_path, 0, arr)
    ver = F.verificadas(F.leer_fragmento(d)["meta"])
    assert ver.sum(1).tolist() == [2, P, 3]
    viejo = np.zeros(filas, F.META_V1)
    for k in F.META_V1.names:
        viejo[k] = arr["meta"][k]
    np.save(d / "meta.npy", viejo)
    back = F.leer_fragmento(d)["meta"]
    assert back.dtype == F.META and back["nb"].tolist() == [P] * filas
    assert F.verificadas(back).sum(1).tolist() == [2, P, 4]
    assert F.CAPTURA_VERSION == 2


@pytest.mark.parametrize("kernels", [False, True])
def test_measure_order(tmp_path, monkeypatch, kernels):
    """Order ``medir`` (only to measure each part's cost): validated in the API;
    ``senales`` false skips signals and MLP (scores bit for bit even with a layer in
    service), ``anotar`` false leaves the n-gram table as it was, ``captura`` false
    or ``cada`` N skip the light capture of the other proposals; back to all on."""
    from vllm.idiotsavant.vivo import rutas

    o = rutas._validar_corrector({"accion": "medir", "senales": False, "cada": 4})
    assert o == {"tipo": "corrector", "accion": "medir", "senales": False, "cada": 4}
    for mal in ({"accion": "medir", "senales": 1}, {"accion": "medir", "cada": 0}):
        with pytest.raises(ValueError):
            rutas._validar_corrector(mal)
    c = _corrector_principal(tmp_path, monkeypatch, 70)
    c.kernels = kernels
    _anotar_pasos((c,), 71)
    assert "rechazo" not in c.orden(_orden_cargar(_pesos(16, 72), 1))
    assert "rechazo" in c.orden({"accion": "medir", "anotar": "no"})
    r = c.orden({"accion": "medir", "senales": False, "anotar": False})
    assert r["despues"]["medir"]["senales"] is False and int(c.apag[0]) == 1
    spec, vivo, cand, scores = _paso(73)
    c.x.zero_()
    out = c.aplicar(spec, vivo, cand, scores, 4)
    assert torch.equal(out, scores.reshape(4, P, K, K).float())
    assert int(c.x.abs().max()) == 0
    antes = (c.nkey.clone(), c.ncnt.clone(), c.nh.clone())
    _anotar_pasos((c,), 74, pasos=2)
    assert all(torch.equal(a, b) for a, b in zip(antes, (c.nkey, c.ncnt, c.nh)))
    # capture 1 of every 2 proposals: the skipped one leaves nothing to harvest
    c.orden({"accion": "medir", "senales": True, "anotar": True, "cada": 2})
    idx = torch.tensor([0, 2, 1, 3], dtype=torch.int32)
    smp = torch.randint(0, V, (4, P + 1), dtype=torch.int32)
    ns = torch.tensor([3, 2, 4, 1], dtype=torch.int32)
    pedidos = np.array([10, -1, 11, 13], np.int64)    # -1: a health check
    for paso in range(4):
        c.aplicar(spec, vivo, cand, scores, 4)
        c.cap.propuesto(spec, vivo, idx, None, None)
        c.cap.verificado(idx, idx.numpy(), smp, ns, pedidos, paso)
    c.cap.cerrar()
    filas = c.cap._armar(c.cap.cola.get_nowait())
    assert sorted(set(filas["meta"]["paso"].tolist())) == [1, 3]
    assert c.cap.cola.empty()
    # the rows the trainer can use, by segment (vllm:q4_vivo_capa_datos): the
    # rows with request -1 (health checks) are saved but not counted
    con = filas["meta"]["pedido"] >= 0
    assert 0 < int((~con).sum()) == c.cap.filas_sin_pedido
    tr = filas["meta"]["tramo"][con, 0]
    datos = c.capa_metricas()["datos"]
    assert sum(datos.values()) == c.cap.filas - c.cap.filas_sin_pedido == len(tr)
    assert c.cap.resumen()["filas_sin_pedido"] == c.cap.filas_sin_pedido
    assert [datos[t] for t in ("pensamiento", "respuesta", "herramienta")] == [
        int((tr == i).sum()) for i in range(3)]
    c.orden({"accion": "medir", "captura": False, "cada": 1})
    c.cap.propuesto(spec, vivo, idx, None, None)
    c.cap.verificado(idx, idx.numpy(), smp, ns, pedidos, 9)
    c.cap.cerrar()
    assert c.cap.cola.empty() and c.cap.base == 0
    c.orden({"accion": "medir", "captura": True})
    assert c.medir == {"senales": True, "anotar": True, "captura": True, "cada": 1}
    assert int(c.apag[0]) == 0


def test_zero_order_marks_and_plain_use_zero_does_not(tmp_path, monkeypatch):
    """``{"accion": "cero"}`` (the dashboard button): strict body, sent to the
    ranks as ``usar`` 0, and leaves the ``cero.json`` mark with the version that was
    in service; a mark that cannot be written still answers (ok false). A plain
    ``usar`` 0 never writes the mark."""
    import asyncio
    import json as js
    import pathlib

    from fastapi import HTTPException

    from vllm.idiotsavant.vivo import rutas

    monkeypatch.setenv("VLLM_Q4_VIVO_DIR", str(tmp_path / "borrador_vivo" / "corridas"))
    mandadas = []

    async def mandar(request, tipo, cuerpo):
        mandadas.append((tipo, cuerpo))
        return {"tipo": tipo, "id": None,
                "resultados": [{"antes": {"version": 3}, "despues": {"version": 0}}]}

    monkeypatch.setattr(rutas, "mandar", mandar)

    class Pedido:
        def __init__(self, cuerpo):
            self._c = cuerpo

        async def json(self):
            return self._c

    def post(cuerpo):
        return asyncio.run(rutas._corrector(Pedido(cuerpo)))

    marca = rutas.marca_cero()
    r = post({"accion": "cero"})
    assert mandadas[-1][0] == "corrector"
    assert {k: v for k, v in mandadas[-1][1].items() if k != "motivo"} == {
        "accion": "usar", "ranura": 0}
    assert r["marca"]["ok"] and pathlib.Path(r["marca"]["ruta"]) == marca
    m = js.loads(marca.read_text())
    assert m["anterior"] == 3 and m["motivo"] == "orden cero" and m["t"] > 0
    for malo in ({"accion": "cero", "ranura": 0}, {"accion": "cero", "motivo": 1}):
        with pytest.raises(HTTPException) as e:
            post(malo)
        assert e.value.status_code == 400
    # plain usar 0 (tools, error fallback): no mark
    marca.unlink()
    post({"usar": 0})
    assert not marca.exists()
    # the mark cannot be written: the layer still goes to zero, the answer says so
    marca.parent.rmdir()
    marca.parent.write_text("no es carpeta")
    n = len(mandadas)
    r = post({"accion": "cero"})
    assert len(mandadas) == n + 1 and r["marca"]["ok"] is False


def test_tasas_layer_row_same_layer_whole_pass():
    """``tasas`` row ``capa``: ok only if version, slot and loads are the same at
    the start and at the end of the pass."""
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"
                           / "idiotsavant" / "qwen4"))
    import vivo_engine as ve

    filas_ = []
    panel = types.SimpleNamespace(anotar=filas_.append)
    c = {"version": 9, "usar": 2, "cargados": 2}
    assert ve._capa_en_pasada(panel, "t", c, dict(c)) == 0
    assert "ok" in filas_[-1] and "v9 ranura 2 al empezar y v9 ranura 2" in filas_[-1]
    for cambio in ({"version": 10}, {"usar": 1}, {"cargados": 3}):
        assert ve._capa_en_pasada(panel, "t", c, c | cambio) == 1
        assert "MAL" in filas_[-1]
