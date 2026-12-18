# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the R2 table of the draft (``VLLM_Q4_VIVO_TABLA``,
``vllm/idiotsavant/vivo/tabla_r2.py`` and ``tabla_r2_kernels.py``), on the card.

* ``test_hash_matches_the_study``: the engine's numpy hash is ``corrector_ablacion``'s
  (10, 18, 20 bits); its g with the default single shared 1024 table equals the
  direct formula, and with separate tables the study's R2 (``_g_torch``).
* ``test_kernel_matches_reference_on_gpu`` (shared 1024 and separate): the kernel against
  ``tabla_r2_formato.g_ref`` for every (request, j, prev) row: x is the anchor at
  j = 0 (only prev 0) and the previous candidate prev at j >= 1, g clipped to +-G,
  ``out = pares + tau * T * g``; rows of other groups, padding and j = 0 prev > 0
  untouched.
* ``test_slot0_keeps_bits_and_switch_inside_graph_on_gpu``: with slot 0 the rows
  are ``pares`` bit for bit; a CUDA graph recorded with slot 0 follows the slot
  read from the card (0 -> 1 -> 2 -> 0) without re-recording.

Run through the panel (``lanzar_q4.py pruebas``, ``--fondo``).
"""

from __future__ import annotations

import os
import pathlib
import sys

os.environ["TRITON_INTERPRET"] = "0"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from vllm.idiotsavant.vivo import tabla_r2_formato as TF  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

P, K, N, VIVO = 7, 16, 5, 0
G = 2.5


SEPARADAS = TF.Disposicion(False)


def _tabla(rng: np.random.Generator, d: TF.Disposicion = TF.DEFECTO) -> np.ndarray:
    """Shared 1024 table: every cell set (small, so g is not always clipped);
    separate tables: 400k random cells."""
    if d.compartida:
        return (0.2 * rng.standard_normal(d.ntot)).astype(np.float32)
    w = np.zeros(d.ntot, np.float32)
    i = rng.integers(0, d.ntot, 400_000)
    w[i] = rng.standard_normal(400_000).astype(np.float32)
    return w


def _entradas(rng: np.random.Generator) -> dict:
    cand = rng.integers(0, 3000, (N, P, K)).astype(np.int64)
    cand[0, 2, 5] = cand[0, 2, 1]                      # a repeated candidate
    cand[1, 3, :] = cand[1, 3, 0]                      # all equal
    return {
        "pares": torch.from_numpy(rng.standard_normal((N, P, K, K)).astype(
            np.float32)).cuda(),
        "cand": torch.from_numpy(cand).cuda(),
        "ancla": torch.tensor([17, -1, 2999, 5, 248000], dtype=torch.int64).cuda(),
        # request 3 is padding (-1); request 4 is in the control group
        "req": torch.tensor(np.repeat([0, 1, 2, -1, 4], P), dtype=torch.int32).cuda(),
        "temp": torch.tensor([0.7, 1.0, 0.0, 1.0, 0.5], dtype=torch.float32).cuda(),
        "tau": torch.from_numpy((0.5 + rng.random((N, P))).astype(np.float32)
                                .reshape(-1)).cuda(),
        "grupo": torch.tensor([VIVO, VIVO, VIVO, VIVO, 1], dtype=torch.int32).cuda(),
        "apag": torch.zeros(1, dtype=torch.int32).cuda(),
        "tope": torch.tensor([G], dtype=torch.float32).cuda(),
    }


def _capa(d: TF.Disposicion = TF.DEFECTO):
    from vllm.idiotsavant.vivo.tabla_r2 import TablaR2

    return TablaR2(torch.device("cuda"), d=d)


def _cargar(t, w: np.ndarray, version: int) -> None:
    r = t.orden({"accion": "cargar", "tabla": TF.a_orden(w, t.d), "version": version,
                 "usar": True, "crc32": TF.crc32(w)})
    assert "rechazo" not in r, r
    torch.cuda.synchronize()


def _correr(t, e: dict, out: torch.Tensor) -> None:
    out.copy_(e["pares"])
    t.aplicar(e["pares"], out, e["cand"], e["ancla"], e["req"], e["temp"], e["tau"],
              e["grupo"], e["apag"], e["tope"], N, P, K, VIVO)


def _esperado(e: dict, w: np.ndarray | None,
              d: TF.Disposicion = TF.DEFECTO) -> np.ndarray:
    pares = e["pares"].cpu().numpy()
    out = pares.copy()
    if w is None:
        return out
    cand = e["cand"].cpu().numpy()
    ancla = e["ancla"].cpu().numpy()
    temp = e["temp"].cpu().numpy()
    tau = e["tau"].cpu().numpy().reshape(N, P)
    for r in range(N):
        if r in (3, 4):
            continue
        for j in range(P):
            for p in range(K if j else 1):
                x = ancla[r] if j == 0 else cand[r, j - 1, p]
                x2 = TF.NO_HAY if j == 0 else (ancla[r] if j == 1 else cand[r, j - 2, 0])
                g = np.clip(TF.g_ref(w, cand[r, j][None], np.array([x]), d,
                                     np.array([x2]))[0], -G, G)
                out[r, j, p] = pares[r, j, p] + tau[r, j] * temp[r] * g
    return out


def test_hash_matches_the_study():
    import torch as th

    from vivo import corrector_ablacion as CA

    rng = np.random.default_rng(1)
    a = rng.integers(0, CA.VOCAB + 1, 10000)
    b = rng.integers(0, CA.VOCAB + 1, 10000)
    for bits in (10, 18, 20):
        assert np.array_equal(TF.hash_r2(a, bits), CA._hash(a, bits))
        assert np.array_equal(TF.hash_r2(a, bits, b), CA._hash(a, bits, b))
    assert TF.NO_HAY == CA.NO_HAY
    assert TF.DEFECTO.compartida and TF.DEFECTO.ntot == (1 << TF.BITS_DEFECTO)
    cand = rng.integers(0, 3000, (64, K))
    cand[3, 4] = cand[3, 0]
    x = rng.integers(0, CA.VOCAB + 1, 64)
    # shared default: one table T read by C, A/sqrt(N_prim), B and T (trigram)
    T = _tabla(rng)
    x2 = rng.integers(0, CA.VOCAB + 1, 64)
    g = np.zeros((64, K), np.float64)
    for i in range(64):
        for k in range(K):
            t = cand[i]
            prim = [m for m in range(K) if t[m] not in t[:m]]
            bd = TF.BITS_DEFECTO
            g[i, k] = (T[CA._hash(t[k], bd)]
                       + sum(T[CA._hash(t[m], bd, t[k])] for m in prim) / np.sqrt(len(prim))
                       + T[CA._hash(x[i], bd, t[k])]
                       + T[TF.hash_r3(x2[i], x[i], t[k], bd)])
    np.testing.assert_allclose(TF.g_ref(T, cand, x, x2=x2), g, rtol=1e-5, atol=1e-5)
    # separate tables: check norm_a + trigram formula matches g_ref
    w = _tabla(rng, SEPARADAS)
    o = SEPARADAS.offset
    g2 = np.zeros((64, K), np.float64)
    for i in range(64):
        for k in range(K):
            t = cand[i]
            prim = [m for m in range(K) if t[m] not in t[:m]]
            g2[i, k] = (w[o["C"] + CA._hash(t[k], 18)]
                        + sum(w[o["A"] + CA._hash(t[m], 20, t[k])] for m in prim) / np.sqrt(len(prim))
                        + w[o["B"] + CA._hash(x[i], 18, t[k])]
                        + w[o["B"] + TF.hash_r3(x2[i], x[i], t[k], 18)])
    np.testing.assert_allclose(TF.g_ref(w, cand, x, SEPARADAS, x2), g2,
                               rtol=1e-5, atol=1e-5)
    print("hash y g del engine = la formula con una tabla de 1024 y el R2 del "
          "estudio (separadas) en 64 posiciones")


@pytest.mark.parametrize("d", [TF.DEFECTO, SEPARADAS], ids=lambda d: d.texto())
def test_kernel_matches_reference_on_gpu(d):
    rng = np.random.default_rng(2)
    t = _capa(d)
    w = _tabla(rng, d)
    _cargar(t, w, 31)
    e = _entradas(rng)
    out = torch.empty_like(e["pares"])
    _correr(t, e, out)
    torch.cuda.synchronize()
    ref = _esperado(e, w, d)
    y = out.cpu().numpy()
    np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-5)
    pares = e["pares"].cpu().numpy()
    assert np.array_equal(y[3], pares[3]) and np.array_equal(y[4], pares[4])
    assert np.array_equal(y[:, 0, 1:], pares[:, 0, 1:])
    cambiadas = int((y != pares).any(-1).sum())
    print(f"tabla {d.texto()}: kernel = referencia en {N * P * K} filas "
          f"({cambiadas} cambiadas; padding, "
          "grupo de control y j = 0 prev > 0 sin tocar)")
    assert cambiadas > 0


def test_slot0_keeps_bits_and_switch_inside_graph_on_gpu():
    rng = np.random.default_rng(3)
    t = _capa()
    e = _entradas(rng)
    out = torch.empty_like(e["pares"])
    _correr(t, e, out)
    torch.cuda.synchronize()
    pares_bits = e["pares"].cpu().view(torch.int32)
    assert torch.equal(out.cpu().view(torch.int32), pares_bits)
    g = torch.cuda.CUDAGraph()
    corriente = torch.cuda.Stream()
    with torch.cuda.stream(corriente):
        _correr(t, e, out)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=corriente):
            _correr(t, e, out)
    w1, w2 = _tabla(rng), _tabla(rng)
    pasos = [(None, None), (w1, 41), (w2, 42), ("cero", 0)]
    for w, v in pasos:
        if w is not None and v:
            _cargar(t, w, v)
        elif w == "cero":
            t.orden({"accion": "usar", "ranura": 0})
            torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        if v:
            np.testing.assert_allclose(out.cpu().numpy(), _esperado(e, w),
                                       rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(out.cpu().view(torch.int32), pares_bits)
        assert int(t.version_t.item()) == (v or 0)
    print("ranura 0: los mismos bits que pares; el grafo sigue la ranura de la "
          "placa (0 -> 1 -> 2 -> 0) sin regrabar")
