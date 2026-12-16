# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the engine side of the live corrector layer
(``vllm/idiotsavant/vivo/corrector.py`` and ``corrector_kernels.py``).

The Triton kernels run in the interpreter against the torch reference that the
corrector uses on the CPU:

* ``test_ngram_kernel_matches_reference``: the per-request n-gram table (keys,
  counts, last tokens, overflow counter) is identical after several steps, also with
  a tiny table that overflows.
* ``test_signals_kernel_matches_reference``: the 19 signals, g and the walked
  matrix agree for every (request, j, prev, k), with a layer loaded (hidden 16 padded
  into a 64-wide slot, and a full 64).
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
* ``test_rotate_disk_cap``: orphan partial fragments are removed, the one being
  written is kept, and the oldest closed fragments go first until under the cap.

Run through the panel: ``lanzar_q4.py pruebas test_vivo_corrector_engine.py --cpu
--fondo``.
"""

from __future__ import annotations

import os

os.environ["TRITON_INTERPRET"] = "1"

import types  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from vllm.idiotsavant.vivo import corrector_formato as F  # noqa: E402
from vllm.idiotsavant.vivo import opciones  # noqa: E402
from vllm.idiotsavant.vivo.corrector import Corrector  # noqa: E402
from vllm.idiotsavant.vivo.memoria import Memoria  # noqa: E402

P, K, NT = F.P, F.K, F.NT
FILAS = 5           # max_num_reqs = 4 plus the spare row
V = 12              # small vocabulary: lots of repeated n-grams and list hits


H = 32              # DFlash2 state width in the tests (2048 in the engine)


def _cfg(largo_n=1024, oculta=64, estado=0):
    return {"tope": 3.0, "largo_n": largo_n, "disco_gb": 1.0, "oculta": oculta,
            "estado": estado}


def _memoria(seed: int) -> Memoria:
    g = torch.Generator().manual_seed(seed)
    m = Memoria(FILAS - 1, P, 64, torch.device("cpu"), pares=256)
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


def _par(seed: int, largo_n=1024, oculta=64,
         estado=0) -> tuple[Corrector, Corrector]:
    """(reference, interpreter) correctors over identical memories."""
    cfg = _cfg(largo_n, oculta, estado)
    ref = Corrector(FILAS - 1, P, torch.device("cpu"), cfg, _memoria(seed),
                    principal=False, H=H)
    ker = Corrector(FILAS - 1, P, torch.device("cpu"), cfg, _memoria(seed),
                    principal=False, H=H)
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
            c.anotar(idx, smp, ns)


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


def _paso(seed: int, num_reqs: int = 4):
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
        tau_req=0.5 + torch.rand(FILAS, P, generator=g),
        tramo_req=torch.tensor([0, 1, 2, 1, 0], dtype=torch.int32),
        grupo_req=grupo)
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
    # the request outside the live group (batch row 2 -> slot 1) is untouched
    assert torch.equal(o_ker[2], scores.reshape(4, P, K, K)[2].float())
    # the layer moved the live rows
    assert not torch.equal(o_ker[0], scores.reshape(4, P, K, K)[0].float())
    assert float(ker.g.abs().max()) <= 3.0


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
