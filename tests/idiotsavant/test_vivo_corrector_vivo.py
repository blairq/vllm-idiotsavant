# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the live trainer of the draft corrector layer (DFlash2-plus).

Fragments are written with the shared writer of the engine module
(``vllm/idiotsavant/vivo/corrector_formato.py``):

* weights and fragments survive a write/read round trip, and bad weights are
  rejected;
* the reproduced draft q matches a hand computation (layer, penalties, top_k, tau);
* a layer with ``w2 = b2 = 0`` gives exactly the q without the layer;
* the cycle learns and accepts on synthetic data with signal, and discards where the
  features carry none;
* a half-written (``.parcial``) or rotated-away fragment is skipped.

Run through the panel: ``lanzar_q4.py pruebas --tanda vivo_corrector --cpu --fondo``.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

from vivo import corrector_vivo as CV  # noqa: E402

torch = pytest.importorskip("torch")
FMT = CV.FMT
K, P, D = FMT.K, FMT.P, FMT.D


def _fragment(n: int, seed: int, signal: bool, first_request: int) -> dict:
    """Steps with s ~ N(0, 1) and one list flag (signal 1, ``en_lista``); the Qwen4 p
    is softmax(s + 2.5 * flag) with signal, or with an unrelated random flag."""
    rng = np.random.default_rng(seed)
    meta = np.zeros(n, FMT.META)
    meta["pedido"] = first_request + np.arange(n) // 50
    meta["paso"] = np.arange(n)
    meta["tramo"] = rng.integers(0, 3, (n, P))
    meta["ns"] = P
    meta["temp"] = 1.0
    meta["tau"] = 1.0
    meta["rep"] = 1.0
    meta["minp_mult"] = 1.0
    meta["top_k"] = -1
    meta["top_p"] = 1.0
    s = rng.standard_normal((n, P, K)).astype(np.float32)
    flag = (rng.random((n, P, K)) < 0.3).astype(np.float32)
    x = np.zeros((n, P, K, D), np.float16)
    x[..., 1] = flag
    other = (rng.random((n, P, K)) < 0.3).astype(np.float32)
    lg = s + 2.5 * (flag if signal else other)
    lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
    return {
        "meta": meta,
        "cand": np.broadcast_to(np.arange(100, 100 + K, dtype=np.int32),
                                (n, P, K)).copy(),
        "idx": np.zeros((n, P), np.int8), "s": s, "x": x,
        "g": np.zeros((n, P, K), np.float16),
        "pen_cuenta": np.zeros((n, P, K), np.int16),
        "pen_prompt": np.zeros((n, P, K), np.uint8),
        "lp": lp.astype(np.float32), "emit": np.full((n, P + 1), -1, np.int32),
    }


def test_weights_round_trip_and_rejects(tmp_path):
    w = FMT.cero(3)
    w["w2"][:] = 0.5
    sha = FMT.escribir_pesos(tmp_path / "w.safetensors", w, 7)
    data = (tmp_path / "w.safetensors").read_bytes()
    back = FMT.leer_pesos(data)
    assert back["version"] == 7 and back["sha256"] == sha
    for k in w:
        assert np.array_equal(back["pesos"][k], w[k])
    bad = dict(w, W1=np.zeros((FMT.OCULTA, FMT.ENTRADA + 1), np.float32))
    with pytest.raises(ValueError):
        FMT.escribir_pesos(tmp_path / "bad.safetensors", bad, 1)


def test_fragment_round_trip(tmp_path):
    fr = _fragment(30, 0, True, 0)
    d = FMT.escribir_fragmento(tmp_path, 1, fr)
    back = FMT.leer_fragmento(d)
    for k in ("meta", *FMT.CAMPOS):
        assert np.array_equal(back[k], fr[k]) or (
            k == "lp" and np.allclose(back[k], fr[k], equal_nan=True)), k


def test_q_matches_hand():
    """One position: layer, repetition/frequency/presence on candidate 0, top_k 3,
    tau 0.5, T 0.8."""
    s = np.array([[2.0, 1.5, 1.0, 0.5] + [-3.0] * (K - 4)], np.float32)
    g = np.zeros((1, K), np.float32)
    g[0, 2] = 5.0                      # clipped to 3 by g_de, used raw here: 3
    g = np.clip(g, -3, 3)
    pos = {"s": s, "tau": np.float32([0.5]), "temp": np.float32([0.8]),
           "flag": np.zeros((1, K), bool), "n": np.zeros((1, K), np.int64),
           "rep": np.float32([1.2]), "frec": np.float32([0.1]),
           "pres": np.float32([0.2]), "top_k": np.int32([3]),
           "top_p": np.float32([1.0]), "min_p": np.float32([0.0])}
    pos["flag"][0, 0] = True
    pos["n"][0, 0] = 1
    lq = CV.log_q(pos, g)
    s1 = s[0] + 0.5 * 0.8 * g[0]                 # 2, 1.5, 2.2, 0.5, ...
    s1[0] = s1[0] / 1.2 - 0.1 - 0.2              # 1.3667
    keep = np.argsort(-s1)[:3]                   # 2, 1, 0
    want = np.full(K, -np.inf)
    x = s1[keep] / (0.5 * 0.8)
    want[keep] = x - np.log(np.exp(x).sum())
    assert sorted(keep.tolist()) == [0, 1, 2]
    np.testing.assert_allclose(lq[0], want, rtol=1e-5)


def test_zero_layer_is_draft_q(tmp_path):
    FMT.escribir_fragmento(tmp_path, 1, _fragment(40, 1, True, 0))
    pos = CV.posiciones(CV.juntar(CV.Lector(tmp_path).nuevos()))
    g = CV.g_de(FMT.cero(5), pos["z"], 3.0)
    assert not g.any()
    lq = CV.log_q(pos, g)
    x = pos["s"].astype(np.float64)
    np.testing.assert_allclose(lq, x - np.log(np.exp(x).sum(-1, keepdims=True)),
                               atol=1e-5)


@pytest.mark.parametrize("signal", [True, False])
def test_cycle_accepts_signal_discards_noise(tmp_path, signal):
    src = tmp_path / "frag"
    for i in range(3):
        FMT.escribir_fragmento(src, i + 1, _fragment(1000, 10 + i, signal, 100 * i))
    hist = CV.main(["--fragmentos", str(src), "--salida", str(tmp_path / "out"),
                    "--cada", "3000", "--pasos", "300", "--lote", "2048",
                    "--minimo", "50", "--lr", "0.03"])
    assert len(hist) == 1 and hist[0]["entrenado"]
    r = hist[0]
    if signal:
        assert r["decision"].startswith("mejora"), r
        assert r["aceptacion_nueva"] > r["aceptacion_servida"] + 0.02
        w = FMT.leer_pesos(pathlib.Path(r["archivo"]).read_bytes())
        assert w["version"] == r["version"] == 1
    else:
        assert r["decision"] == "descartado", r
    # control: served g (zero) recomputed equals the captured g
    assert r["control_max"] == 0.0 and r["control_n"] > 0


def test_partial_and_rotated_fragments_are_skipped(tmp_path):
    FMT.escribir_fragmento(tmp_path, 1, _fragment(20, 2, True, 0))
    FMT.escribir_fragmento(tmp_path, 2, _fragment(20, 3, True, 10))
    (tmp_path / "000003.parcial").mkdir()
    (tmp_path / "000002" / "cand.npy").unlink()     # rotated away while reading
    lec = CV.Lector(tmp_path)
    frs = lec.nuevos()
    assert [f["_numero"] for f in frs] == [1] and lec.salteados == 1
    assert lec.nuevos() == []
