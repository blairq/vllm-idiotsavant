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

import http.server
import json
import os
import pathlib
import sys
import threading

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

from vivo import corrector_vivo as CV  # noqa: E402

torch = pytest.importorskip("torch")
FMT = CV.FMT
K, P, D = FMT.K, FMT.P, FMT.D
# the 17 signals of version 3: the diagnostics that read the list and pair signals
# by name (relation, push, list ablations, new signals) only run on such captures
SENALES_V3 = ("lq_sin", "en_lista", "veces", "lejania", "qwen", "suc", "lista_lq",
              "lista_masa", "lista_lmasa", "par", "largo", "veces_par", "sig_qmax",
              "sig_ent", "sig_lse", "sig_n", "sig_hay")


@pytest.fixture
def senales_v3(monkeypatch):
    """The shared format as it was in signal version 3 (17 signals), for the
    diagnostics that need it; everything else runs on the current version."""
    from vivo import corrector_ablacion as ca

    d = len(SENALES_V3)
    monkeypatch.setattr(FMT, "SENALES_VIVO", SENALES_V3)
    monkeypatch.setattr(FMT, "SENALES_VERSION", 3)
    monkeypatch.setattr(FMT, "D", d)
    monkeypatch.setattr(FMT, "ENTRADA", d + FMT.NT + P)
    monkeypatch.setitem(FMT.CAMPOS, "x", ((P, K, d), FMT.CAMPOS["x"][1]))
    monkeypatch.setattr(ca, "SENALES", SENALES_V3)
    monkeypatch.setattr(ca, "VARIANTES", ca.variantes(SENALES_V3))
    monkeypatch.setattr(sys.modules[__name__], "D", d)


def _fragment(n: int, seed: int, signal: bool, first_request: int, H: int = 0,
              other_group: float = 0.0) -> dict:
    """Steps with s ~ N(0, 1) and one flag in signal column 1 (``par`` in version
    4, the list flag ``en_lista`` under ``senales_v3``); the Qwen4 p
    is softmax(s + 2.5 * flag) with signal, or with an unrelated random flag. ``H``:
    adds the draft state field ``h`` (bf16 bits); ``other_group``: that fraction of
    rows comes from the control group."""
    rng = np.random.default_rng(seed)
    meta = np.zeros(n, FMT.META)
    meta["pedido"] = first_request + np.arange(n) // 50
    meta["paso"] = np.arange(n)
    meta["tramo"] = rng.integers(0, 3, (n, P))
    meta["ns"] = P
    meta["nb"] = P
    meta["temp"] = 1.0
    meta["tau"] = 1.0
    meta["rep"] = 1.0
    meta["minp_mult"] = 1.0
    meta["top_k"] = -1
    meta["top_p"] = 1.0
    if "tope" in meta.dtype.names:
        meta["tope"] = 3.0
    s = rng.standard_normal((n, P, K)).astype(np.float32)
    flag = (rng.random((n, P, K)) < 0.3).astype(np.float32)
    x = np.zeros((n, P, K, D), np.float16)
    x[..., 1] = flag
    other = (rng.random((n, P, K)) < 0.3).astype(np.float32)
    lg = s + 2.5 * (flag if signal else other)
    lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
    meta["grupo"] = rng.random(n) < other_group
    extra = {}
    if H:
        h = rng.standard_normal((n, P, H)).astype(np.float32)
        extra["h"] = (h.view(np.int32) >> 16).astype(np.int16)
    return {
        **extra,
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



def _pos(tmp_path, fr, G=3.0):
    FMT.escribir_fragmento(tmp_path, 1, fr)
    return CV.posiciones(CV.juntar(CV.Lector(tmp_path).nuevos()), G)


def test_zero_layer_is_draft_q(tmp_path):
    pos, _ = _pos(tmp_path, _fragment(40, 1, True, 0))
    g = CV.g_de(FMT.cero(5), pos)
    assert not g.any()
    lq = CV.log_q(pos, g)
    x = pos["s"].astype(np.float64)
    np.testing.assert_allclose(lq, x - np.log(np.exp(x).sum(-1, keepdims=True)),
                               atol=1e-5)


@pytest.mark.parametrize("top_k", [-1, 0])
def test_neutral_penalties_and_filters_change_nothing(tmp_path, top_k):
    """Neutral values (repetition 1, frequency and presence 0, top_k off, top_p 1,
    min_p 0), as the engine writes when it does not apply them, leave the layer's
    scores untouched even with counts and prompt bits set."""
    fr = _fragment(40, 2, True, 0)
    fr["meta"]["top_k"] = top_k
    fr["pen_cuenta"][:] = 3
    fr["pen_prompt"][:] = 1
    pos, _ = _pos(tmp_path, fr)
    g = np.random.default_rng(0).standard_normal(pos["s"].shape).astype(np.float32)
    lq = CV.log_q(pos, g)
    x = (pos["s"] + g).astype(np.float64)
    np.testing.assert_allclose(lq, x - np.log(np.exp(x).sum(-1, keepdims=True)),
                               atol=1e-5)


def test_filtered_out_positions_are_kept_unregistered_dropped(tmp_path):
    """A position whose 16 were all filtered by the Qwen4 (log p = -inf, p = 0) is a
    real position with zero acceptance; all-NaN (not registered) is dropped."""
    fr = _fragment(10, 3, True, 0)
    fr["lp"][0, 0] = -np.inf
    fr["lp"][1, 0] = np.nan
    pos, _ = _pos(tmp_path, fr)
    assert len(pos["p"]) == 10 * P - 1
    first = (pos["pedido"] == 0) & (pos["j"] == 0)
    assert (pos["p"][first].sum(-1) == 0).sum() == 1


def test_requests_without_id_are_dropped_and_counted(tmp_path):
    fr = _fragment(100, 4, True, 0)
    fr["meta"]["pedido"][:30] = -1
    pos, sin = _pos(tmp_path, fr)
    assert (pos["pedido"] >= 0).all() and len(pos["p"]) == 70 * P and sin == 30 * P


@pytest.mark.parametrize("signal", [True, False])
def test_cycle_accepts_signal_discards_noise(tmp_path, signal):
    src = tmp_path / "frag"
    for i in range(3):
        FMT.escribir_fragmento(src, i + 1, _fragment(1000, 10 + i, signal, 100 * i))
    hist = CV.main(["--fragmentos", str(src), "--salida", str(tmp_path / "out"),
                    "--cada", "3000", "--pasos", "300", "--lote", "2048",
                    "--minimo", "50", "--lr", "0.03", "--prioridad", "0"])
    assert len(hist) == 1 and hist[0]["entrenado"]
    r = hist[0]
    if signal:
        assert r["decision"].startswith("mejora"), r
        assert r["aceptacion_nueva"] > r["aceptacion_servida"] + 0.02
        w = FMT.leer_pesos(pathlib.Path(r["archivo"]).read_bytes())
        assert w["version"] == r["version"] == 1
    else:
        assert r["decision"].startswith("candidata 1 descartada ("), r
    # control: served g (zero) recomputed equals the captured g
    assert r["control_max"] == 0.0 and r["control_fuera"] == 0 and r["control_n"] > 0
    assert 0 < r["memoria_mb"] < 100


def test_grow_trains_a_bigger_layer_apart(tmp_path):
    """``--crecer``: with enough verified positions a bigger layer is trained on
    the same rows and compared against the served one; without it, no."""
    src = tmp_path / "frag"
    for i in range(3):
        FMT.escribir_fragmento(src, i + 1, _fragment(1000, 40 + i, True, 100 * i))
    base = ["--fragmentos", str(src), "--cada", "3000", "--pasos", "200",
            "--lote", "2048", "--minimo", "50", "--lr", "0.03", "--prioridad", "0"]
    r = CV.main([*base, "--salida", str(tmp_path / "a"), "--crecer",
                 "--crecer-min", "1000", "--crecer-oculta", "32"])[0]
    assert r["grande"]["oculta"] == 32 and r["elegida"] in ("chica", "grande")
    w = FMT.leer_pesos(pathlib.Path(r["archivo"]).read_bytes())
    assert w["oculta"] == (32 if r["elegida"] == "grande" else 16)
    r = CV.main([*base, "--salida", str(tmp_path / "b")])[0]
    assert "grande" not in r


def test_partial_and_rotated_fragments_are_skipped(tmp_path):
    FMT.escribir_fragmento(tmp_path, 1, _fragment(20, 2, True, 0))
    FMT.escribir_fragmento(tmp_path, 2, _fragment(20, 3, True, 10))
    (tmp_path / "000003.parcial").mkdir()
    (tmp_path / "000002" / "cand.npy").unlink()     # rotated away while reading
    lec = CV.Lector(tmp_path)
    frs = lec.nuevos()
    assert [f["_numero"] for f in frs] == [1] and lec.salteados == 1
    assert lec.nuevos() == []


def test_signals_version1_rejected(tmp_path, capsys):
    """Signals of another version: a layer of version 1 (19 signals, with the rank
    ones), 2 (``largo`` by the memory path), 3 (17 signals, before the pruning to
    6), 4 (the 6, before the copy) or 5 (the 8, before the Qwen4 tail) is refused
    at load with the reason; a captured fragment of version 1 (19 signals, no
    version file), 2 (17 signals, no version file: written before version 3), 3 (17
    signals, version file), 4 (6 signals, version file) or 5 (8 signals, version
    file) is skipped by the trainer and counted, with a row for the first one; no
    conversion. A fragment written now carries the version file."""
    from safetensors.numpy import save

    assert FMT.SENALES_VERSION == 6 and FMT.D == 9 and FMT.ENTRADA == 19
    w = {k: np.asarray(v, np.float32) for k, v in FMT.cero(3).items()}
    w["W1"] = np.zeros((w["W1"].shape[0], 19 + FMT.NT + P), np.float32)
    meta = dict(FMT.metadatos(3, w["W1"].shape[0]), senales_version="1")
    with pytest.raises(ValueError, match="version de senales '1'"):
        FMT.leer_pesos(save(w, metadata=meta))
    for ver in ("2", "3", "4", "5"):
        w = {k: np.asarray(v, np.float32) for k, v in FMT.cero(3).items()}
        meta = dict(FMT.metadatos(3, w["W1"].shape[0]), senales_version=ver)
        with pytest.raises(ValueError, match=f"version de senales '{ver}'"):
            FMT.leer_pesos(save(w, metadata=meta))
    for i in range(6):
        FMT.escribir_fragmento(tmp_path, i + 1, _fragment(20, 2 + i, True, 10 * i))
    assert (tmp_path / "000002" / FMT.SENALES_ARCHIVO).read_text().strip() == "6"
    x = np.load(tmp_path / "000001" / "x.npy")
    for n, d_ in ((1, FMT.D_POR_VERSION[1]), (3, FMT.D_POR_VERSION[2]),
                  (4, FMT.D_POR_VERSION[3]), (5, FMT.D_POR_VERSION[4]),
                  (6, FMT.D_POR_VERSION[5])):
        np.save(tmp_path / f"{n:06d}" / "x.npy",
                np.zeros((*x.shape[:3], d_), np.float16))
    (tmp_path / "000001" / FMT.SENALES_ARCHIVO).unlink()
    (tmp_path / "000003" / FMT.SENALES_ARCHIVO).unlink()
    (tmp_path / "000004" / FMT.SENALES_ARCHIVO).write_text("3\n")
    (tmp_path / "000005" / FMT.SENALES_ARCHIVO).write_text("4\n")
    (tmp_path / "000006" / FMT.SENALES_ARCHIVO).write_text("5\n")
    for n, v in ((1, 1), (3, 2), (4, 3), (5, 4), (6, 5)):
        with pytest.raises(FMT.SenalesDeOtraVersion, match=f"version {v}"):
            FMT.leer_fragmento(tmp_path / f"{n:06d}")
    lec = CV.Lector(tmp_path)
    frs = lec.nuevos()
    assert [f["_numero"] for f in frs] == [2]
    assert lec.salteados == 5 and lec.otra_version == 5
    fila = capsys.readouterr().out
    # one row, with the first skipped fragment (the others are counted)
    assert fila.count("fragmento salteado") == 1 and "version 1" in fila


def test_control_tolerates_f16_only():
    w = FMT.cero(4, escala=1.0)
    w["w2"][:] = 0.7
    w["b2"][:] = 0.3
    z = np.random.default_rng(0).standard_normal((500, K, FMT.ENTRADA))
    g = np.clip(FMT.g(w, z.astype(np.float32)), -3, 3).astype(np.float32)
    biggest, out = CV.control_g(g.astype(np.float16), g)
    assert 0 < biggest < 5e-3 and out == 0
    _, out = CV.control_g((g + 0.05).astype(np.float16), g)
    assert out > 0


def test_control_bound_covers_f16_input_rounding():
    """The engine computes g from the signals in float32 and the capture keeps them
    in f16: with a trained-size layer that rounding alone can exceed the output f16
    tolerance; ``cota_entrada`` bounds it, so only a real mismatch between kernel
    and reference stays outside."""
    rng = np.random.default_rng(5)
    w = FMT.cero(6, escala=1.0)
    w["W1"] *= 8.0
    w["w2"][:] = rng.standard_normal(w["w2"].shape).astype(np.float32) * 2.0
    M = 400
    x32 = (rng.standard_normal((M, K, D)) * 3.0).astype(np.float32)
    pos = {"s": np.zeros((M, K), np.float32), "x": x32.astype(np.float16),
           "tramo": rng.integers(0, 3, M), "j": rng.integers(0, P, M),
           "G": np.full(M, 3.0, np.float32)}
    z32 = FMT.entrada(x32, np.broadcast_to(pos["tramo"][:, None], (M, K)),
                      np.broadcast_to(pos["j"][:, None], (M, K)))
    servida = np.clip(FMT.g(w, z32), -3, 3).astype(np.float16)    # the engine
    calc = CV.g_de(w, pos)                                         # the trainer
    cota = CV.cota_entrada(w, pos)
    _, sin_cota = CV.control_g(servida, calc)
    _, con_cota = CV.control_g(servida, calc, cota)
    assert sin_cota > 0 and con_cota == 0, (sin_cota, con_cota)
    # a real mismatch, beyond each cell's bound, in the first 50 rows only: exactly
    # those cells are counted
    s32 = servida.astype(np.float32)
    delta = cota[:50] + 0.05 + 0.01 * (np.abs(s32[:50]) + cota[:50])
    s32[:50] += delta
    _, mal = CV.control_g(s32.astype(np.float16), calc, cota)
    assert mal == 50 * K, (mal, 50 * K)


def test_clip_follows_the_engine_cap(tmp_path):
    fr = _fragment(20, 5, True, 0)
    if "tope" in fr["meta"].dtype.names:
        fr["meta"]["tope"] = 0.0             # no per-row cap: the engine one
    pos, _ = _pos(tmp_path, fr, G=1.0)
    w = FMT.cero(4, escala=1.0)
    w["b2"][:] = 5.0
    assert np.allclose(CV.g_de(w, pos), 1.0)


class _Engine:
    """Fake ``/vivo/estado`` + ``/vivo/corrector`` (loads fail with ``falla``)."""

    def __init__(self):
        self.corrector = {"usar": 0, "ranuras": {}}
        self.posts: list[dict] = []
        self.falla: int | None = None
        self.falla_volcar: int | None = None
        self.marca_ok = True
        eng = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._reply(200, {"corrector": eng.corrector})

            def do_POST(self):
                n = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(n))
                eng.posts.append(body)
                if body.get("accion") == "volcar" and eng.falla_volcar:
                    return self._reply(eng.falla_volcar, {"error": "no"})
                if body.get("accion") == "cero":
                    eng.corrector["usar"] = 0
                    return self._reply(200, {
                        "resultados": [{"despues": {"usar": 0, "version": 0}}],
                        "marca": {"ok": eng.marca_ok, "ruta": "cero.json"}})
                if "ranura" in body:
                    if eng.falla:
                        return self._reply(eng.falla, {"error": "no"})
                    eng.corrector["ranuras"][str(body["ranura"])] = {
                        "version": body["version"], "archivo": body["archivo"]}
                    if body.get("usar") is True:
                        eng.corrector["usar"] = body["ranura"]
                self._reply(200, {})

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"


@pytest.fixture
def engine():
    e = _Engine()
    yield e
    e.srv.shutdown()


def _live_cycle(tmp_path, engine, H=0, extra=(), url=None):
    src = tmp_path / "frag"
    for i in range(3):
        FMT.escribir_fragmento(src, i + 1, _fragment(1000, 20 + i, True, 100 * i, H))
    a = CV.argumentos(["--salida", str(tmp_path / "out"), "--pasos", "300",
                       "--lote", "2048", "--minimo", "50", "--lr", "0.03", *extra])
    (tmp_path / "out").mkdir()
    ciclo = CV.Ciclo(a, tmp_path / "out",
                     CV.Servidor(url or engine.url, [], clave="x"))
    return ciclo, CV.Lector(src).nuevos()


def test_service_read_from_engine_and_free_slot(tmp_path, engine):
    """The served version/slot come from /vivo/estado (also when the engine changes
    it between cycles); the new weights go to the slot not in service, loaded and
    put in service with a single order."""
    ciclo, frs = _live_cycle(tmp_path, engine)
    assert (ciclo.ranura_serv, ciclo.version_serv, ciclo.serv) == (0, 0, None)
    w7 = FMT.cero(9)
    FMT.escribir_pesos(tmp_path / "v7.safetensors", w7, 7)
    engine.corrector = {"usar": 2, "ranuras": {"2": {
        "version": 7, "archivo": str(tmp_path / "v7.safetensors")}}}
    r = ciclo.correr(ciclo.agregar(frs))
    assert r["decision"].startswith("candidata 8 cargada en la ranura 1"), r
    assert "primera cargada" in r["decision"]
    assert r["version"] == ciclo.version_serv == 8 and ciclo.ranura_serv == 1
    load = engine.posts[-1]
    assert load["ranura"] == 1 and load["version"] == 8 and load["usar"] is True
    assert set(load["prueba"]) == {"nueva", "anterior", "filas", "margen",
                                   "superior", "pedidos", "posiciones", "contra"}
    assert load["prueba"]["contra"] == 7 and load["prueba"]["pedidos"] >= 5
    assert engine.corrector["usar"] == 1


def test_version_follows_everything_the_engine_knows(tmp_path, engine):
    """With slot 0 in service the next version is still above every version in the
    slots and the history (never reused, never below 1)."""
    engine.corrector = {"usar": 0, "ranuras": {"1": {"version": 4, "archivo": ""}},
                        "historia": [{"que": "descartado", "version": 6}]}
    ciclo, frs = _live_cycle(tmp_path, engine)
    r = ciclo.correr(ciclo.agregar(frs))
    assert r["decision"].startswith("candidata 7 cargada"), r
    assert engine.posts[-1]["version"] == 7


def test_failed_load_keeps_service_and_version(tmp_path, engine):
    ciclo, frs = _live_cycle(tmp_path, engine)
    engine.falla = 500
    r = ciclo.correr(ciclo.agregar(frs))
    assert r["decision"] == "carga fallida: 500 (ranura 1)", r
    assert (ciclo.version_serv, ciclo.ranura_serv, ciclo.serv) == (0, 0, None)
    assert r["version"] == 0 and engine.corrector["usar"] == 0
    engine.falla = None
    r = ciclo.correr(0)
    assert r["decision"].startswith("candidata 1 cargada en la ranura 1"), r
    assert engine.posts[-1]["version"] == 1 and ciclo.version_serv == 1
    assert isinstance(engine.posts[-1]["prueba"]["margen"], float)


def test_unreadable_served_weights_do_not_kill_the_cycle(tmp_path, engine):
    ciclo, frs = _live_cycle(tmp_path, engine)
    (tmp_path / "roto.safetensors").write_bytes(b"no es un safetensors")
    engine.corrector = {"usar": 1, "ranuras": {"1": {
        "version": 3, "archivo": str(tmp_path / "roto.safetensors")}}}
    r = ciclo.correr(ciclo.agregar(frs))
    assert r["decision"] == "estado ilegible: ValueError", r


def test_restart_starts_from_the_served_layer(tmp_path, engine):
    w = FMT.cero(11, escala=1.0)
    w["w2"][:] = 0.25
    FMT.escribir_pesos(tmp_path / "v5.safetensors", w, 5)
    engine.corrector = {"usar": 1, "ranuras": {"1": {
        "version": 5, "archivo": str(tmp_path / "v5.safetensors")}}}
    ciclo, frs = _live_cycle(tmp_path / "a", engine)
    ciclo.agregar(frs)
    assert all(np.array_equal(ciclo.cand[k], w[k]) for k in w)
    ciclo, frs = _live_cycle(tmp_path / "b", engine, extra=("--desde-cero",))
    ciclo.agregar(frs)
    assert not ciclo.cand["w2"].any()


def test_state_block_parsing():
    s = CV.servicio_de({"corrector": {
        "usar": 0, "ranuras": {"0": {"version": 0}}, "tope": 2.5,
        "captura": {"carpeta": "/c/x/20261216"}, "historia": [{"version": 9}]}},
        lambda p: p.replace("/c", "/h"))
    assert (s["tope"], s["carpeta"], s["version_max"]) == (2.5, "/h/x/20261216", 9)


def test_other_group_rows_are_dropped(tmp_path):
    """Rows outside the live group carry stale x and g: they never reach training."""
    fr = _fragment(200, 4, True, 0, other_group=0.5)
    pos, _ = _pos(tmp_path, fr)
    assert len(pos["p"]) == P * int((fr["meta"]["grupo"] == 0).sum())


@pytest.mark.parametrize("estado,formato", [(4, 2), (0, 1)])
def test_state_format_offline(tmp_path, estado, formato):
    """Fragments with h and ``--estado`` > 0 train a format 2 layer (r = relu(A h +
    a), last layer at zero at start); without ``--estado``, format 1 ignoring h."""
    src = tmp_path / "frag"
    for i in range(3):
        FMT.escribir_fragmento(src, i + 1, _fragment(1000, 30 + i, True, 100 * i, 8))
    hist = CV.main(["--fragmentos", str(src), "--salida", str(tmp_path / "out"),
                    "--cada", "3000", "--pasos", "300", "--lote", "2048",
                    "--minimo", "50", "--lr", "0.03", "--oculta", "32",
                    "--estado", str(estado), "--prioridad", "0"])
    r = hist[0]
    assert r["decision"].startswith("mejora"), r
    w = FMT.leer_pesos(pathlib.Path(r["archivo"]).read_bytes())
    assert (w["formato"], w["oculta"]) == (formato, 32)
    assert (w["estado"], w["H"]) == ((4, 8) if estado else (0, 0))


def test_state_layer_starts_at_zero(tmp_path):
    pos, _ = _pos(tmp_path, _fragment(20, 6, True, 0, H=8))
    w = CV.inicial(0, 16, 4, 8)
    assert w["A"].any() and not CV.g_de(w, pos).any()
    w1 = FMT.cero(2, escala=1.0)
    w1["w2"][:] = 0.3
    wide = CV.ampliar(w1, 4, 8, 0)
    np.testing.assert_allclose(CV.g_de(wide, pos), CV.g_de(w1, pos), atol=1e-6)


def test_live_state_from_engine_and_hidden_cap(tmp_path, engine):
    """The engine's ``estado_max`` turns on format 2 with h in the capture; a hidden
    size above the engine's maximum stops the trainer."""
    engine.corrector = {"usar": 0, "ranuras": {}, "estado_max": 4, "oculta_max": 64}
    ciclo, frs = _live_cycle(tmp_path, engine, H=8)
    r = ciclo.correr(ciclo.agregar(frs))
    assert r["decision"].startswith("candidata 1 cargada en la ranura 1"), r
    w = FMT.leer_pesos(pathlib.Path(r["archivo"]).read_bytes())
    assert (w["formato"], w["estado"], w["H"]) == (2, 4, 8)
    with pytest.raises(SystemExit):
        _live_cycle(tmp_path / "b", engine, extra=("--oculta", "128"))


class _RealEngine:
    """The engine's own order validator (``rutas._validar_corrector``) and
    ``Corrector.orden`` / ``resumen`` behind HTTP: the bodies the trainer sends must
    pass the real contract, not only the fake one."""

    def __init__(self, estado=0, H=0):
        os.environ.setdefault("TRITON_INTERPRET", "1")
        from vllm.idiotsavant.vivo import rutas
        from vllm.idiotsavant.vivo.corrector import Corrector
        from vllm.idiotsavant.vivo.memoria import Memoria

        mem = Memoria(4, P, 64, torch.device("cpu"), pares=256)
        cfg = {"tope": 3.0, "largo_n": 64, "disco_gb": 1.0, "oculta": 64,
               "estado": estado}
        self.corr = Corrector(4, P, torch.device("cpu"), cfg, mem, False, H)
        self.respuestas: list[tuple[int, dict]] = []
        eng = self

        class Hd(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, code, body):
                eng.respuestas.append((code, body))
                data = json.dumps(body, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._reply(200, {"corrector": eng.corr.resumen()})

            def do_POST(self):
                n = int(self.headers["Content-Length"])
                try:
                    o = rutas._validar_corrector(json.loads(self.rfile.read(n)))
                except ValueError as e:
                    return self._reply(400, {"error": str(e)})
                res = eng.corr.orden(o)
                self._reply(400 if "rechazo" in res else 200, res)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hd)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"


@pytest.mark.parametrize("H", [0, 8])
def test_bodies_pass_the_real_engine_contract(tmp_path, monkeypatch, H):
    """Load (with ``usar``) and discard orders go through the engine's validator and
    order handler, in format 1 and in format 2. The engine only loads files under
    its data folder (``VLLM_Q4_VIVO_DIR``'s parent): the weights go there."""
    base = tmp_path / "borrador_vivo"
    monkeypatch.setenv("VLLM_Q4_VIVO_DIR", str(base / "corridas"))
    real = _RealEngine(estado=4 if H else 0, H=H)
    try:
        ciclo, frs = _live_cycle(base / "entreno", None, H=H, url=real.url)
        r = ciclo.correr(ciclo.agregar(frs))
        assert r["decision"].startswith("candidata 1 cargada en la ranura 1"), (
            r, real.respuestas)
        assert real.corr.usar == 1 and real.corr.ranuras[1]["version"] == 1
        assert real.corr.ranuras[1]["estado"] == (4 if H else 0)
        ciclo.servidor.descartar({"nueva": 0.5, "anterior": 0.6, "filas": 10,
                                  "margen": -0.1}, 2)
        assert real.corr.descartados == 1
    finally:
        real.srv.shutdown()


def test_row_cap_wins_over_the_engine_cap(tmp_path):
    """The G stored per row (``META.tope``) is used; 0 means no data."""
    if "tope" not in FMT.META.names:
        pytest.skip("META without tope")
    fr = _fragment(20, 7, True, 0)
    fr["meta"]["tope"][:10] = 0.5
    fr["meta"]["tope"][10:] = 0.0
    pos, _ = _pos(tmp_path, fr, G=2.0)
    w = FMT.cero(4, escala=1.0)
    w["b2"][:] = 5.0
    g = CV.g_de(w, pos)
    rows = fr["meta"]["paso"][:10]
    first = np.isin(pos["orden"] % 100_000, rows)
    assert np.allclose(g[first], 0.5) and np.allclose(g[~first], 2.0)


def test_engine_back_to_zero_restarts_the_candidate(tmp_path, engine):
    """The engine goes from a served version to slot 0 (the ``cero`` order, a plain
    ``usar`` 0 or the error fallback): the candidate that followed the served layer
    starts from zero again and is compared against zero; with ``--desde-cero`` the
    candidate is its own line and is kept."""
    w = FMT.cero(11, escala=1.0)
    w["w2"][:] = 0.25
    FMT.escribir_pesos(tmp_path / "v5.safetensors", w, 5)
    servida = {"usar": 1, "ranuras": {"1": {
        "version": 5, "archivo": str(tmp_path / "v5.safetensors")}}}
    engine.corrector = servida
    ciclo, frs = _live_cycle(tmp_path / "a", engine)
    ciclo.agregar(frs)
    assert ciclo.cand["w2"].any() and ciclo.serv is not None
    engine.corrector = {"usar": 0, "ranuras": servida["ranuras"]}
    ciclo.sincronizar()
    assert ciclo.serv is None and (ciclo.ranura_serv, ciclo.version_serv) == (0, 0)
    assert not ciclo.cand["w2"].any()
    engine.corrector = servida
    ciclo, frs = _live_cycle(tmp_path / "b", engine, extra=("--desde-cero",))
    ciclo.agregar(frs)
    ciclo.cand["w2"][:] = 0.1
    engine.corrector = {"usar": 0, "ranuras": servida["ranuras"]}
    ciclo.sincronizar()
    assert ciclo.serv is None and np.allclose(ciclo.cand["w2"], 0.1)


def test_few_held_out_requests_never_load_and_send_finite_numbers(tmp_path, engine):
    """With fewer held-out requests than ``--min-pedidos`` the cycle does not load
    (the per-request interval is not reliable with few groups; with one request
    its final rows are held out, see ``apartar``); a single held-out
    request gives an infinite interval, sent to the engine as null (the API only
    takes finite numbers); the test carries the held-out requests and positions and
    the version compared against. Live mode asks for 0.2 points by default."""
    src = tmp_path / "frag"
    fr = _fragment(100, 3, True, 0)
    fr["meta"]["pedido"] = 0
    FMT.escribir_fragmento(src, 1, fr)
    a = CV.argumentos(["--salida", str(tmp_path / "out"), "--pasos", "50",
                       "--lote", "512", "--minimo", "50"])
    (tmp_path / "out").mkdir()
    ciclo = CV.Ciclo(a, tmp_path / "out", CV.Servidor(engine.url, [], clave="x"))
    assert ciclo.margen == CV.MARGEN_VIVO == 0.002
    assert CV.Ciclo(a, tmp_path / "out", None).margen == 0.0
    r = ciclo.correr(ciclo.agregar(CV.Lector(src).nuevos()))
    assert r["pedidos"] == 1 and r["pedidos_apartados"] == 1
    assert r["apartado_modo"] == "final de cada pedido"
    assert r["decision"] == "candidata 1 descartada (pocos pedidos apartados: 1 < 5)", r
    p = engine.posts[-1]["descartado"]
    assert p["margen"] is None and p["superior"] is None
    assert p["pedidos"] == 1 and p["posiciones"] == r["apartadas"] and p["contra"] == 0
    assert json.dumps(engine.posts[-1], allow_nan=False)


def test_unwritable_output_is_a_clear_row(tmp_path, capsys):
    """An output folder the trainer cannot write (the engine's, owned by root in
    the container) ends with a clear row, not a traceback."""
    malo = tmp_path / "archivo"
    malo.write_text("")
    with pytest.raises(SystemExit) as e:
        CV.main(["--fragmentos", str(tmp_path), "--salida", str(malo / "sub"),
                 "--prioridad", "0"])
    assert e.value.code == 2
    assert "fila corrector_vivo fin: no puedo escribir en" in capsys.readouterr().out


def test_cycle_row_counts_positions_per_segment(tmp_path):
    """The cycle record splits trained and held-out verified positions by
    segment (pensamiento / respuesta / herramienta)."""
    src = tmp_path / "frag"
    for i in range(2):
        FMT.escribir_fragmento(src, i + 1, _fragment(300, 20 + i, True, 100 * i))
    hist = CV.main(["--fragmentos", str(src), "--salida", str(tmp_path / "out"),
                    "--cada", "600", "--pasos", "5", "--minimo", "10",
                    "--prioridad", "0"])
    r = hist[0]
    pt = r["por_tramo"]
    assert set(pt) == set(CV.TRAMOS)
    assert sum(x["entrenar"] for x in pt.values()) == r["entrenar"]
    assert sum(x["apartadas"] for x in pt.values()) == r["apartadas"]


def _doble(tmp_path, name, extra=()):
    """Six fragments of 200 rows (7 verified positions each: 1400 per fragment),
    read one fragment at a time, under ``--ciclos doble`` with the first cycle at
    2000 positions."""
    src = tmp_path / "frag"
    if not src.exists():
        for i in range(6):
            FMT.escribir_fragmento(src, i + 1, _fragment(200, 70 + i, True, 100 * i))
    return CV.main(["--fragmentos", str(src), "--salida", str(tmp_path / name),
                    "--cada", "200", "--ventana", "300", "--ciclos", "doble",
                    "--ciclos-primero", "2000", "--pasos", "5", "--lote", "512",
                    "--minimo", "50", "--prioridad", "0", *extra])


def test_cycles_double_first_at_threshold_then_when_positions_double(tmp_path,
                                                                    capsys):
    """Hand count: cumulative verified positions 1400, 2800, 4200, 5600, 7000,
    8400. The first cycle runs at 2800 (>= 2000), the next one when 2 x 2800 = 5600
    is reached, and none after (11200 is never reached). The window is everything
    since startup (``--ventana 300`` is ignored): 400 rows, then 800."""
    hist = _doble(tmp_path, "o")
    assert [r["ciclos"]["verificadas_total"] for r in hist] == [2800, 5600]
    assert [r["ciclos"]["umbral"] for r in hist] == [2000, 5600]
    assert [r["ciclos"]["proximo"] for r in hist] == [5600, 11200]
    assert [r["filas_nuevas"] for r in hist] == [400, 400]
    assert [r["filas_ventana"] for r in hist] == [400, 800]
    assert [r["verificadas"] for r in hist] == [2800, 5600]
    assert all(r["entrenado"] for r in hist)
    assert all(r["ciclos"]["tirados"]["fragmentos"] == 0 for r in hist)
    out = capsys.readouterr().out
    assert ("ciclos doble: el primero a 2000 posiciones verificadas desde el "
            "arranque") in out
    assert ("fila corrector_vivo ciclo 2 ventana: ciclos doble, todo el arranque; "
            "posiciones verificadas leidas 5600 (umbral de este ciclo 5600, ultimo "
            "entrenamiento a 2800); proximo a 11200") in out


def test_cycles_double_memory_cap_drops_the_oldest_fragments(tmp_path):
    """With a cap of 2.5 fragments of positions, the window keeps the two newest:
    at the second cycle (after the 4th fragment) two fragments were dropped (400
    rows, 2800 positions), and the cycle trains on the 2800 that remain. The
    trigger still counts every position read since startup."""
    pos, _ = _pos(tmp_path / "uno", _fragment(200, 70, True, 0))
    tope = 2.5 * CV.bytes_de(pos) / 2 ** 20
    hist = _doble(tmp_path, "o", ("--ciclos-memoria", repr(tope)))
    assert [r["ciclos"]["verificadas_total"] for r in hist] == [2800, 5600]
    assert hist[0]["ciclos"]["tirados"] == {"fragmentos": 0, "filas": 0,
                                            "posiciones": 0}
    assert hist[1]["ciclos"]["tirados"] == {"fragmentos": 2, "filas": 400,
                                            "posiciones": 2800}
    assert [r["filas_ventana"] for r in hist] == [400, 400]
    assert [r["verificadas"] for r in hist] == [2800, 2800]
    assert hist[1]["memoria_mb"] <= tope + 0.1


def test_cycles_default_is_every_cada_rows_and_double_retries_only_with_new(
        tmp_path):
    """Default (``cada``): a cycle when the new rows reach ``--cada`` and the
    progress sent to the engine is (new rows, ``--cada``), as before. ``doble``: the
    progress is (verified positions, threshold); a cycle that did not train is not
    repeated until new positions arrive; after a trained one, the threshold
    doubles."""
    a = CV.argumentos(["--salida", str(tmp_path / "a"), "--cada", "300"])
    assert a.ciclos == "cada"
    c = CV.Ciclo(a, tmp_path / "a", None)
    assert not c.toca(299) and c.toca(300)
    assert c.avance(120) == (120, 300)
    a = CV.argumentos(["--salida", str(tmp_path / "b"), "--ciclos", "doble",
                       "--ciclos-primero", "100"])
    c = CV.Ciclo(a, tmp_path / "b", None)
    c.verif_total = 99
    assert not c.toca(10 ** 6) and c.avance(5) == (99, 100)
    c.verif_total = 150
    assert c.toca(0)
    c.verif_intento = 150          # a cycle ran at 150 and did not train
    assert not c.toca(0)
    c.verif_total = 151
    assert c.toca(0)
    c.verif_ultimo = 151           # it trained at 151
    assert c.umbral() == 302 and not c.toca(0) and c.avance(0) == (151, 302)
    with pytest.raises(SystemExit):
        CV.main(["--fragmentos", str(tmp_path), "--ciclos", "doble",
                 "--ciclos-primero", "0", "--prioridad", "0"])


def test_offline_diagnostic_matches_direct_computation(tmp_path, capsys):
    """Offline the cycle adds a diagnostic: trainable weights, new against served
    per segment on the held-out part (per-request interval), expected acceptance on
    everything trained and on the held-out part, and the gap between the two gains;
    all equal to the direct computation (the chunked pass included). Live, no
    diagnostic."""
    pos, _ = _pos(tmp_path / "f", _fragment(600, 41, True, 0, H=8))
    ent, ap = CV.apartar(pos, 0.2)
    Pe, Pa = CV._tomar(pos, ent), CV._tomar(pos, ap)
    w = CV.inicial(3, 16, 4, 8)
    w["w2"][:] = np.random.default_rng(2).standard_normal(16).astype(np.float32)
    a_new = CV.aceptacion(Pa, CV.g_de(w, Pa))
    a_srv = CV.aceptacion(Pa, CV.g_de(None, Pa))
    dg = CV.diagnostico(w, None, Pe, Pa, a_new, a_srv)
    assert dg["pesos"] == sum(v.size for v in w.values())
    tr = Pa["tramo"]
    for i, n in enumerate(CV.TRAMOS):
        m = tr == i
        d = dg["por_tramo"][n]
        assert d["posiciones"] == int(m.sum()) > 0
        assert np.isclose(d["dif"], float((a_new[m] - a_srv[m]).mean()))
        assert d["ic95"][0] <= d["dif"] <= d["ic95"][1]
    np.testing.assert_allclose(CV.aceptacion_por_partes(w, Pe, parte=37),
                               CV.aceptacion(Pe, CV.g_de(w, Pe)), rtol=1e-6)
    e_new = float(CV.aceptacion(Pe, CV.g_de(w, Pe)).mean())
    e_srv = float(CV.aceptacion(Pe, CV.g_de(None, Pe)).mean())
    assert np.isclose(dg["entrenado"]["nueva"], e_new)
    assert np.isclose(dg["entrenado"]["servida"], e_srv)
    assert np.isclose(dg["brecha"], (e_new - e_srv) - (a_new.mean() - a_srv.mean()))
    # through the offline cycle: the row is printed and kept in the history
    src = tmp_path / "frag"
    for i in range(3):
        FMT.escribir_fragmento(src, i + 1, _fragment(1000, 10 + i, True, 100 * i))
    hist = CV.main(["--fragmentos", str(src), "--salida", str(tmp_path / "out"),
                    "--cada", "3000", "--pasos", "100", "--lote", "1024",
                    "--minimo", "50", "--prioridad", "0"])
    assert "diagnostico" in hist[0]
    assert "ciclo 1 diagnostico: pesos entrenables" in capsys.readouterr().out


def test_live_cycle_has_no_diagnostic(tmp_path, engine):
    ciclo, frs = _live_cycle(tmp_path, engine)
    assert "diagnostico" not in ciclo.correr(ciclo.agregar(frs))


def test_state_weight_decay_only_on_the_projection(tmp_path):
    """``--decaimiento-a``: off (0) is the same Adam as always (same bits); on a
    format 1 layer it changes nothing (no A); on format 2 it keeps A smaller than
    training without it."""
    pos, _ = _pos(tmp_path, _fragment(400, 43, True, 0, H=8))
    w1 = CV.inicial(4, 16)
    base, _ = CV.entrenar(w1, pos, 60, 256, 0.03, 9)
    for dec in (0.0, 5.0):
        otra, _ = CV.entrenar(w1, pos, 60, 256, 0.03, 9, dec)
        assert all(np.array_equal(base[k], otra[k]) for k in base)
    w2 = CV.inicial(4, 16, 4, 8)
    sin, _ = CV.entrenar(w2, pos, 60, 256, 0.03, 9)
    cero, _ = CV.entrenar(w2, pos, 60, 256, 0.03, 9, 0.0)
    con, _ = CV.entrenar(w2, pos, 60, 256, 0.03, 9, 5.0)
    assert all(np.array_equal(sin[k], cero[k]) for k in sin)
    assert np.linalg.norm(con["A"]) < np.linalg.norm(sin["A"])


def _cross_setup(tmp_path, monkeypatch, r=3):
    """Fragment with h, a format 1 layer with nonzero g, and a small codebook for
    the candidate ids (100..115)."""
    pos, _ = _pos(tmp_path, _fragment(60, 47, True, 0, H=8))
    monkeypatch.setattr(CV, "CODEBOOK", torch.from_numpy(
        np.random.default_rng(3).standard_normal((128, 4)).astype(np.float32)
    ).to(torch.bfloat16))
    w = CV.inicial(4, 16)
    w["w2"][:] = np.random.default_rng(5).standard_normal(16).astype(np.float32)
    return pos, w, CV.con_cruzado(w, r, 8, 4)


def test_cross_term_with_zero_q_is_bit_identical(tmp_path, monkeypatch):
    """``--cruzado`` starts with Q = 0: g and the acceptance are the same bits as
    the layer without the term."""
    pos, w, wc = _cross_setup(tmp_path, monkeypatch)
    assert not wc["Q"].any() and wc["P"].any()
    g, gc = CV.g_de(w, pos), CV.g_de(wc, pos)
    assert g.any()
    assert np.array_equal(g.view(np.uint32), gc.view(np.uint32))
    a, ac = CV.aceptacion(pos, g), CV.aceptacion(pos, gc)
    assert np.array_equal(a.view(np.uint32), ac.view(np.uint32))


def test_cross_term_reorders_candidates_and_learns_from_zero(tmp_path,
                                                             monkeypatch):
    """A constructed term that only rewards candidate id 105 (k = 5) moves it to
    the top of every position; training from Q = 0 moves Q (the gradient reaches
    it)."""
    pos, w, wc = _cross_setup(tmp_path, monkeypatch, r=1)
    cb = torch.zeros((128, 4), dtype=torch.bfloat16)
    cb[105, 0] = 1.0
    monkeypatch.setattr(CV, "CODEBOOK", cb)
    wc["P"] = np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)
    pos = dict(pos, h=np.full_like(pos["h"], 0x3F80))     # h = 1.0 (bf16 bits)
    wc["Q"] = np.full((1, 8), 10.0, np.float32)
    ds = CV.ds_de(wc, pos)
    assert (ds[:, 5] == 80.0).all() and not np.delete(ds, 5, 1).any()
    big = dict(pos, G=np.full(len(pos["G"]), 1e4, np.float32))
    esc = (pos["tau"] * pos["temp"])[:, None]
    top0 = np.argmax(pos["s"] + esc * CV.g_de(w, big), -1)
    top1 = np.argmax(pos["s"] + esc * CV.g_de(wc, big), -1)
    assert (top0 != 5).any() and (top1 == 5).all()
    (tmp_path / "b").mkdir()
    pos, _, wz = _cross_setup(tmp_path / "b", monkeypatch)
    out, _ = CV.entrenar(wz, pos, 20, 128, 0.03, 9, 0.0, 1.0)
    assert out["Q"].any() and set(out) == set(wz)


def test_load_file_and_zero_order_modes(tmp_path, engine, capsys):
    """``--cargar-archivo`` rewrites trained weights with the next version the
    engine knows and puts them in the free slot; ``--orden-cero`` sends the zero
    order and is ok only if the mark was written and the engine is back at 0."""
    src = tmp_path / "w.safetensors"
    w = CV.inicial(4, 16)
    w["w2"][:] = 0.25
    FMT.escribir_pesos(src, w, 1)
    srv = CV.Servidor(engine.url, [], clave="x")
    a = CV.argumentos(["--cargar-archivo", str(src)])
    for version, ranura in ((1, 1), (2, 2)):
        out = tmp_path / f"o{version}"
        r = CV.cargar_archivo(a, out, srv)
        assert r["ok"] and (r["version"], r["ranura"]) == (version, ranura)
        assert engine.posts[-1]["version"] == version
        assert engine.posts[-1]["usar"] is True
        back = FMT.leer_pesos(pathlib.Path(r["archivo"]).read_bytes())
        assert back["version"] == version
        assert all(np.array_equal(back["pesos"][k], w[k]) for k in w)
    z = CV.orden_cero(CV.argumentos(["--orden-cero"]), tmp_path / "o2", srv)
    assert z["ok"] and z["antes"] == {"version": 2, "ranura": 2}
    assert z["despues"] == {"version": 0, "ranura": 0}
    assert engine.posts[-1]["accion"] == "cero"
    r = CV.cargar_archivo(a, tmp_path / "o3", srv)
    assert (r["version"], r["ranura"]) == (3, 1)
    engine.marca_ok = False
    with pytest.raises(SystemExit):
        CV.orden_cero(CV.argumentos(["--orden-cero"]), tmp_path / "o3", srv)
    # the expected MAL row stays in the test (captured): the panel counts any MAL
    filas = capsys.readouterr().out
    assert "orden cero ok: antes en servicio v2 ranura 2" in filas
    assert "orden cero MAL: antes en servicio v3 ranura 1" in filas
    assert "marca ok False" in filas


def test_contrast_real_expected_and_gain(tmp_path):
    """``--contrastar``: real acceptance is j < ns - 1 over the verified positions
    (hand count from the fragment); the gain is 0 where the served g is 0 and the
    expected acceptance with the captured g where it is not."""
    fr = _fragment(100, 53, True, 0)
    rng = np.random.default_rng(1)
    fr["meta"]["ns"] = rng.integers(1, P + 1, 100)
    fr["meta"]["version"] = np.where(np.arange(100) < 50, 0, 4)
    fr["g"][50:, :, 0] = 1.5
    pos, _ = _pos(tmp_path, fr)
    ns = fr["meta"]["ns"].astype(np.int64)
    assert len(pos["p"]) == ns.sum()
    out = {(r["version"], r["tramo"]): r for r in CV.contraste(pos)}
    for v, rows in ((0, slice(0, 50)), (4, slice(50, 100))):
        r = out[(v, "todos")]
        assert r["posiciones"] == ns[rows].sum()
        assert r["real"] == pytest.approx((ns[rows] - 1).sum() / ns[rows].sum())
        m = pos["version"] == v
        sub = CV._tomar(pos, m)
        e = CV.aceptacion(sub, sub["g_serv"].astype(np.float32)).mean()
        assert r["esperada_servida"] == pytest.approx(e, rel=1e-6)
    assert out[(0, "todos")]["ganancia"]["dif"] == 0.0
    assert out[(4, "todos")]["ganancia"]["dif"] != 0.0
    assert out[(0, "todos")]["esperada_cero"] == out[(0, "todos")]["esperada_servida"]


def test_contrast_by_position_on_whole_requests(tmp_path):
    """``--contrastar`` per position j: only requests served whole by one version
    (a request that crossed a layer load is left out of both), real acceptance of j
    given j was reached by hand, and the paired gain with the captured g."""
    fr = _fragment(100, 53, True, 0)
    rng = np.random.default_rng(2)
    fr["meta"]["ns"] = rng.integers(1, P + 1, 100)
    fr["meta"]["pedido"] = np.arange(100) // 10
    fr["meta"]["version"] = np.where(np.arange(100) < 45, 0, 4)
    fr["g"][45:, :, 0] = 1.5
    pos, _ = _pos(tmp_path, fr)
    ns = fr["meta"]["ns"].astype(np.int64)
    out = {(r["version"], r["tramo"]): r for r in CV.contraste(pos)}
    for v, rows in ((0, np.arange(0, 40)), (4, np.arange(50, 100))):
        r = out[(v, "todos")]
        assert r["pedidos_enteros"] == len(rows) // 10
        pp = r["por_posicion"]
        assert sum(x["posiciones"] for x in pp) == ns[rows].sum()
        for x in pp:
            j = x["j"]
            got = ns[rows] > j
            assert x["posiciones"] == got.sum()
            assert x["real"] == pytest.approx((ns[rows][got] - 1 > j).mean())
            m = (pos["version"] == v) & (pos["j"] == j) & (pos["pedido"] != 4)
            sub = CV._tomar(pos, m)
            assert x["esperada_servida"] == pytest.approx(
                CV.aceptacion(sub, sub["g_serv"].astype(np.float32)).mean(), rel=1e-6)
            assert (x["ganancia"]["dif"] == 0.0) == (v == 0)


def test_cross_normalized_fold(tmp_path, monkeypatch):
    """With ``--cruzado-normalizar`` the returned P and Q, on raw inputs, give the
    term the training saw on normalized inputs."""
    pos, _, wz = _cross_setup(tmp_path, monkeypatch)
    out, _ = CV.entrenar(wz, pos, 20, 128, 0.03, 9, 0.0, 1.0, 0.1, True)
    assert out["Q"].any()
    se, sh = CV.escala_e(), CV.escala_h(pos, semilla=9)
    assert se != 1.0 and sh != 1.0
    cand = torch.from_numpy(pos["cand"])
    h = torch.from_numpy(CV.h_de(pos))
    raw = CV.ds_de(out, pos)
    norm = CV.ds_torch(torch.from_numpy(out["P"] * se), torch.from_numpy(out["Q"] * sh),
                       cand, h, se, sh).numpy()
    np.testing.assert_allclose(raw, norm, rtol=1e-4, atol=1e-5)


def test_forced_cap_for_new_layer_reference_at_captured(tmp_path):
    """``--tope-forzado``: the new layer's positions carry the forced G and the
    reference is compared with the capture's G (3), as it was served."""
    src = tmp_path / "frag"
    FMT.escribir_fragmento(src, 1, _fragment(300, 57, True, 0))
    ref = CV.inicial(4, 16)
    # g = 5 where the list flag (signal 1) is on, 0 elsewhere: the cap (3 or 6)
    # changes the gap between candidates, not just a common shift
    ref["W1"][:] = 0.0
    ref["W1"][:, 1] = 1.0
    ref["b1"][:] = 0.0
    ref["w2"][:] = 5.0 / len(ref["w2"])
    ref["b2"][:] = 0.0
    a = CV.argumentos(["--fragmentos", str(src), "--tope-forzado", "6",
                       "--salida", str(tmp_path / "o")])
    ciclo = CV.Ciclo(a, tmp_path / "o", None)
    ciclo.agregar(CV.Lector(src).nuevos())
    pos = ciclo.bloques[0][1]
    assert (pos["G"] == 6).all() and (pos["G_captura"] == 3).all()
    a_new = CV.aceptacion(pos, CV.g_de(ref, pos))
    d = CV.diagnostico(ref, None, pos, pos, a_new, a_new, ref)
    cap3 = CV.aceptacion(dict(pos, G=pos["G_captura"]),
                         CV.g_de(ref, dict(pos, G=pos["G_captura"])))
    assert d["contra_referencia"]["media_b"] == pytest.approx(cap3.mean())
    assert d["contra_referencia"]["dif"] != 0.0


def _relation_case(tmp_path, monkeypatch, seed, cross: float, suc: bool = False):
    """Fragment with h where the Qwen4 p is softmax(s + 2.5 flag + cross * flag *
    h_0): the draft q0 = softmax(s) never sees the flag nor h."""
    monkeypatch.setattr(CV, "CODEBOOK", torch.from_numpy(
        np.random.default_rng(3).standard_normal((128, 4)).astype(np.float32)
    ).to(torch.bfloat16))
    fr = _fragment(1500, seed, True, 0, H=8)
    h = FMT.h_float32(fr["h"])
    if suc:
        # a pair seen on half of the listed candidates: p only depends on the
        # list flag, so the pair adds nothing of its own
        half = np.random.default_rng(seed + 1).random(fr["x"].shape[:-1]) < 0.5
        fr["x"][..., FMT.SENALES_VIVO.index("suc")] = fr["x"][..., 1] * half
    flag = fr["x"][..., 1].astype(np.float32)
    lg = fr["s"] + 2.5 * flag + cross * flag * h[..., :1]
    fr["lp"] = (lg - np.log(np.exp(lg).sum(-1, keepdims=True))).astype(np.float32)
    pos, _ = _pos(tmp_path, fr)
    return CV.relacion(pos, semilla=1)


@pytest.mark.usefixtures("senales_v3")
def test_relation_finds_a_known_h_cross(tmp_path, monkeypatch):
    """y = p - q0 depends on flag x h_0: the H x L cross has a clear own
    contribution and the formula with it explains more than without."""
    r = _relation_case(tmp_path, monkeypatch, 61, 3.0)
    hl = r["y_aporte"]["HxL1"]
    assert hl["ic95"][0] > 0.05, hl
    assert r["y_r2"]["todos"]["S+L+HxL1"] > r["y_r2"]["todos"]["S+L1+L2"] + 0.05
    assert abs(r["y_aporte"]["HxE"]["dif"]) < 0.02


@pytest.mark.usefixtures("senales_v3")
def test_relation_h_without_signal_adds_nothing(tmp_path, monkeypatch):
    """p does not depend on h: the h groups add about nothing to y and to a(j),
    while the list (L1) carries the signal and a pair seen only on listed
    candidates (L2) adds nothing of its own."""
    r = _relation_case(tmp_path, monkeypatch, 62, 0.0, suc=True)
    for g in ("HxS", "HxL1", "HxL2", "HxE"):
        assert abs(r["y_aporte"][g]["dif"]) < 0.01, (g, r["y_aporte"][g])
    assert r["y_aporte"]["L1"]["ic95"][0] > 0.05
    assert abs(r["y_aporte"]["L2"]["dif"]) < 0.01, r["y_aporte"]["L2"]
    assert set(r["y_aporte_tramo"]) == set(CV.TRAMOS)
    assert abs(r["a_aporte_H"]["dif"]) < 0.03, r["a_aporte_H"]
    assert not {"sig_pri", "sig_pri2"} & set(FMT.SENALES_VIVO)
    # ceiling: the synthetic p lives on the 16 and nothing is filtered
    tt = r["techo"]["todos"]
    assert tt["techo_16"] == pytest.approx(1.0, abs=1e-5)
    assert tt["p_filtrada"] == 0.0
    assert 0.0 < tt["sin_capa"] < tt["techo_16"]
    # the available mass splits into "the top-p is another candidate" and "the
    # same one with less mass"; the j cuts cover every verified position
    for d in r["techo"].values():
        assert d["disp_otro"] + d["disp_mismo"] == pytest.approx(
            d["techo_16"] - d["sin_capa"], abs=1e-9)
    assert 0.0 < tt["frac_otro"] < 1.0
    cj = ("j=0", "j=1", "j=2-3", "j=4-6")
    assert sum(r["techo"][c]["posiciones"] for c in cj) == tt["posiciones"]
    assert sum(r["pares"][c]["posiciones"] for c in cj) == tt["posiciones"]
    assert r["techo"]["j=0"]["posiciones"] * 7 == tt["posiciones"]
    # pair table: the listed candidates (with or without the pair) get more p
    # than q0, the rest less; half of the listed ones carry the pair
    pa = r["pares"]["todos"]
    for g in ("suc", "par_alguno", "lista_sin_par"):
        assert pa[g]["p_sobre_q0"] > 1.5, (g, pa[g])
    assert pa["ninguno"]["p_sobre_q0"] < 0.8, pa["ninguno"]
    assert pa["suc"]["frac_cand"] == pytest.approx(0.15, abs=0.01)
    assert pa["largo_1"]["frac_cand"] == 0.0
    assert pa["lista_sin_par"]["cubre_mayor_p"] + pa["suc"]["cubre_mayor_p"] \
        + pa["ninguno"]["cubre_mayor_p"] == pytest.approx(1.0, abs=1e-9)


def test_state_normalized_init_and_fold(tmp_path):
    """``--estado-normalizar``: A and a start from h's principal directions (A h + a
    centered, unit scale on the data); the scale trained on h / RMS(h) folds back
    so r = relu(A h + a) on raw h is what training saw. Without the option the
    call is the same as always."""
    pos, _ = _pos(tmp_path, _fragment(400, 71, True, 0, H=8))
    h = CV.h_de(pos)
    w = CV.inicial(4, 16, 4, 8)
    wi = CV.iniciar_estado(w, pos, 0)
    pre = h @ wi["A"].T + wi["a"]
    np.testing.assert_allclose(pre.mean(0), 0.0, atol=1e-4)
    np.testing.assert_allclose(pre.std(0, ddof=1), 1.0, rtol=1e-3)
    out, _ = CV.entrenar(wi, pos, 20, 128, 0.03, 9, lr_estado=0.1,
                         normalizar_estado=True)
    assert not np.array_equal(out["A"], wi["A"])
    sha = CV.escala_h(pos, semilla=9)
    assert sha > 0 and sha != 1.0
    np.testing.assert_allclose(
        FMT.estado_r(out, h),
        np.maximum((h / sha) @ (out["A"] * sha).T + out["a"], 0.0),
        rtol=1e-4, atol=1e-5)
    a, _ = CV.entrenar(w, pos, 20, 128, 0.03, 9)
    b, _ = CV.entrenar(w, pos, 20, 128, 0.03, 9, lr_estado=1.0,
                       normalizar_estado=False)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_filter_measure_by_hand():
    """``--filtro``: two equal positions with min_p 0.1 at T = 1 (cut at 4 + log
    0.1 = 1.697); candidate 0 (s 4, p 0.5) passes, candidate 5 (s 0, p 0.3) and
    the rest (p 0.2 over 14) are filtered. The one served by version 7 has g = G
    = 3 on candidate 5, which lets it in. Ceilings 1.0 free and 0.5 with the set
    fixed; candidate 5 has to rise 1.697 / 3 = 0.566 caps."""
    s = np.zeros((2, K), np.float32)
    s[:, 0] = 4.0
    p = np.full((2, K), 0.2 / 14, np.float32)
    p[:, 0], p[:, 5] = 0.5, 0.3
    g = np.zeros((2, K), np.float16)
    g[1, 5] = 3.0
    uno = np.ones(2, np.float32)
    pos = {"s": s, "p": p, "g_serv": g, "flag": np.zeros((2, K), bool),
           "n": np.zeros((2, K), np.int16), "temp": uno, "tau": uno,
           "G": 3 * uno, "rep": uno, "frec": 0 * uno, "pres": 0 * uno,
           "min_p": 0.1 * uno, "top_k": np.full(2, -1, np.int32),
           "top_p": uno, "version": np.array([0, 7], np.int32),
           "pedido": np.array([1, 2], np.int64)}
    r = CV.filtro(pos)
    assert r["techo_libre"] == pytest.approx(1.0, abs=1e-6)
    assert r["techo_fijo"] == pytest.approx(0.5, abs=1e-6)
    assert r["p_filtrada"] == pytest.approx(0.5, abs=1e-6)
    v0, v7 = r["versiones"][0], r["versiones"][7]
    assert v0["q_en_filtrados"] == 0 and v0["con_rescate"] == 0
    assert v7["q_en_filtrados"] > 0 and v7["con_rescate"] == 1
    assert v7["p_en_rescatados"] == pytest.approx(0.3, abs=1e-6)
    assert r["subir"]["posiciones"] == 2 and r["subir"]["llegan"] == 2
    assert r["subir"]["p50"] == pytest.approx((4 + np.log(0.1)) / 3, abs=1e-3)


def test_discarded_tail_against_later_text():
    """``--cola``: the draft's walked tokens after a rejection are compared with the
    text emitted later at the same place (and one place off); a step-number gap
    cuts the chain and those tail tokens are not compared."""
    d = _fragment(4, 81, True, 0)
    m = d["meta"]
    m["paso"] = [10, 11, 12, 20]
    m["ns"] = [3, 8, 2, 8]
    m["nb"] = P
    m["tramo"] = 0
    T = 1000 + np.arange(30)
    starts = [0, 3, 11, 13]
    d["emit"][:] = -1
    for i, (b0, n) in enumerate(zip(starts, m["ns"])):
        d["emit"][i, :n] = T[b0:b0 + n]
    d["idx"][:] = 0
    d["cand"][0, 3:, 0] = [T[3], T[5], 5, T[6]]
    d["lp"][0, 5:] = np.nan
    d["orden"] = np.arange(4)
    r = CV.cola(d)
    assert r["verificadas_por_paso"] == pytest.approx(4.75)
    assert r["sin_usar_por_paso"] == pytest.approx(2.25)
    assert r["pasos_con_cola"] == pytest.approx(0.5)
    assert r["lp_en_cola"] == pytest.approx(7 / 9)
    assert (r["cola_comparadas"], r["cola_cortadas"], r["cola_sin_texto"]) == (4, 5, 0)
    c = r["por_tramo"]["todos"]
    assert (c["1"]["n"], c["1"]["mismo_lugar"], c["1"]["corrido_1"]) == (1, 1.0, 0.0)
    assert (c["2"]["n"], c["2"]["mismo_lugar"], c["2"]["corrido_1"]) == (1, 0.0, 1.0)
    assert (c["3+"]["n"], c["3+"]["mismo_lugar"], c["3+"]["corrido_1"]) == (2, 0.5, 0.0)
    assert r["por_tramo"][CV.TRAMOS[0]] == c


def test_hold_out_request_ends_with_few_requests(tmp_path):
    """With round(0.2 x requests) < ``--min-pedidos`` the held-out part is the end
    of every request (its last rows, never splitting a row); with enough requests
    it is the same as always (whole recent requests)."""
    pos, _ = _pos(tmp_path / "a", _fragment(150, 91, True, 0))       # 3 requests
    ent, ap = CV.apartar(pos, 0.2, 5)
    assert set(np.unique(pos["pedido"][ap])) == set(np.unique(pos["pedido"]))
    for p_ in np.unique(pos["pedido"]):
        m_ = pos["pedido"] == p_
        filas = np.unique(pos["orden"][m_])
        held = np.unique(pos["orden"][m_ & ap])
        assert np.array_equal(held, filas[-10:])          # round(0.2 * 50) rows
        assert pos["orden"][m_ & ent].max() < held.min()
    assert not np.isin(pos["orden"][ent], pos["orden"][ap]).any()
    pos2, _ = _pos(tmp_path / "b", _fragment(1500, 92, True, 0))     # 30 requests
    for x, y in zip(CV.apartar(pos2, 0.2, 5), CV.apartar(pos2, 0.2)):
        assert np.array_equal(x, y)
    assert CV.apartar_modo(pos2, 0.2, 5) == "pedidos enteros"


def test_hold_out_ends_when_whole_requests_take_too_much(tmp_path):
    """Enough requests for whole ones (round(0.2 x 25) = 5), but the 5 most recent
    hold 2500 of 3500 positions (> 40 %): the held-out part is the end of every
    request instead."""
    src = tmp_path / "f"
    FMT.escribir_fragmento(src, 1, _fragment(1000, 93, True, 0))     # 20 x 50
    big = _fragment(2500, 94, True, 0)
    big["meta"]["pedido"] = 100 + np.arange(2500) // 500                # 5 x 500
    FMT.escribir_fragmento(src, 2, big)
    pos, _ = CV.posiciones(CV.juntar(CV.Lector(src).nuevos()))
    assert len(np.unique(pos["pedido"])) == 25
    _, whole = CV._apartar_pedidos(pos, 0.2)
    assert whole.mean() > CV.APARTAR_MAX
    assert CV.apartar_modo(pos, 0.2, 5) == "final de cada pedido"
    ent, ap = CV.apartar(pos, 0.2, 5)
    assert set(np.unique(pos["pedido"][ap])) == set(np.unique(pos["pedido"]))
    assert ap.mean() < CV.APARTAR_MAX and not (ent & ap).any()


def _offline(tmp_path, name, extra=(), pasos="100"):
    src = tmp_path / "frag"
    if not src.exists():
        for i in range(3):
            fr = _fragment(1000, 60 + i, True, 100 * i)
            fr["meta"]["min_p"] = 0.1
            FMT.escribir_fragmento(src, i + 1, fr)
    return CV.main(["--fragmentos", str(src), "--salida", str(tmp_path / name),
                    "--cada", "3000", "--pasos", pasos, "--lote", "1024",
                    "--minimo", "50", "--lr", "0.03", "--prioridad", "0", *extra])


def test_twins_are_split_and_g0_goes_to_the_engine(tmp_path, capsys):
    """``--filtro-gradiente`` and ``--tope-gradiente`` each add one twin trained on
    the same rows and batches (GF, GT); G0 is the one compared and sent, and it is
    bit for bit the layer trained without the options. ``--mezcla`` alone adds no
    twin."""
    plain = _offline(tmp_path, "a")[0]
    both = _offline(tmp_path, "b", ("--filtro-gradiente", "--tope-gradiente"))[0]
    assert "gemelas" not in plain
    assert both["va_al_engine"] == "G0"
    assert set(both["gemelas"]["por_gemela"]) == {"G0", "GF", "GT"}
    assert set(both["gemelas"]["difs"]) == {"GF - G0", "GT - G0"}
    for k in ("aceptacion_nueva", "dif", "perdida_cada_100"):
        assert both[k] == plain[k], k
    assert both["filtro_ancho"]["n"] > 0
    assert "ciclo 1 gemelas (mismos datos y lotes; GF = G0" in capsys.readouterr().out
    only_f = _offline(tmp_path, "c", ("--filtro-gradiente",))[0]
    assert set(only_f["gemelas"]["por_gemela"]) == {"G0", "GF"}
    mz = _offline(tmp_path, "d", ("--mezcla", "0.5"))[0]
    assert "gemelas" not in mz and mz["mezcla"]["alfa"] == 0.5
    assert mz["perdida_cada_100"] != plain["perdida_cada_100"]


def test_gradient_options_keep_the_value_of_q_and_g(tmp_path):
    """The soft filter mask and the inward clip change only the derivative: the
    expected acceptance of a batch is the same bits with and without them, and the
    derivative differs (filtered candidates with p > 0; every g over the cap)."""
    fr = _fragment(200, 71, True, 0)
    fr["meta"]["min_p"] = 0.1
    pos, _ = _pos(tmp_path, fr)
    w = FMT.cero(5, escala=1.0)
    w["w2"][:] = np.random.default_rng(1).standard_normal(len(w["w2"]))
    b = CV._tomar(pos, np.arange(512))
    assert not np.isfinite(CV.log_q(b, CV.g_de(w, b))).all()

    def run(op, ww):
        W, pl, se, sh, _ = CV._pesos_torch(ww, b, 0, False, False, False)
        acep, _, _ = CV._adelante(W, b, pl, se, sh, op)
        (-acep.mean()).backward()
        return acep.detach(), W["w2"].grad.clone()

    a0, d0 = run({}, w)
    a1, d1 = run({"ancho": 1.0}, w)
    assert torch.equal(a0, a1) and not torch.allclose(d0, d1)
    over = dict(w, b2=np.full_like(w["b2"], 10.0))
    a0, d0 = run({}, over)
    a1, d1 = run({"tope_pasa": True}, over)
    assert torch.equal(a0, a1)
    assert not d0.any() and d1.any()


def test_tail_weights_use_training_rows_only():
    """``pesos_cola`` with ``fuera`` measures on the training rows alone: changing
    the emitted text of a held-out row does not move the weights, and they equal
    the measure on the training rows taken apart."""
    rng = np.random.default_rng(5)
    d = _fragment(40, 82, True, 0)
    d["meta"]["ns"] = rng.integers(1, P, 40)
    d["meta"]["tramo"] = 0
    d["idx"][:] = rng.integers(0, 3, (40, P))
    d["emit"][:] = 100 + rng.integers(0, 3, (40, P + 1))
    d["orden"] = np.arange(40)
    fuera = np.zeros(40, bool)
    fuera[30:] = True
    w1, m1 = CV.pesos_cola([d], 2, fuera)
    d2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    d2["emit"][30:] = 100 + rng.integers(0, 3, (10, P + 1))
    w2, _ = CV.pesos_cola([d2], 2, fuera)
    w3, m3 = CV.pesos_cola([{k: d[k][:30] for k in CV.FILAS_COLA}], 2)
    assert np.array_equal(w1, w2) and np.array_equal(w1, w3)
    assert m1["filas"] == 30 and m1 == m3


def test_tail_positions_enter_training_not_the_held_out(tmp_path):
    """``--cola 2``: the cycle trains on the verified rows plus the tail positions
    (with their weights), and the held-out part is verified positions only."""
    src = tmp_path / "frag"
    rng = np.random.default_rng(6)
    for i in range(3):
        fr = _fragment(1000, 50 + i, True, 100 * i)
        fr["meta"]["ns"] = rng.integers(1, P, 1000)
        fr["emit"][:] = 100 + rng.integers(0, K, (1000, P + 1))
        fr["idx"][:] = rng.integers(0, K, (1000, P))
        FMT.escribir_fragmento(src, i + 1, fr)
    r = CV.main(["--fragmentos", str(src), "--salida", str(tmp_path / "o"),
                 "--cada", "3000", "--pasos", "20", "--lote", "512", "--minimo",
                 "50", "--prioridad", "0", "--cola", "2"])[0]
    assert r["cola"]["usadas"] > 0 and sum(r["cola"]["usadas_d"]) == r["cola"]["usadas"]
    assert all(0.0 <= x <= 1.0 for t in r["cola"]["w"] for x in t)
    ver = r["entrenar"] + r["apartadas"]
    assert ver == r["verificadas"]


def test_each_cycle_starts_from_the_served_layer(tmp_path, engine):
    """With ``--pasos 0`` the trained layer is the starting point: the served one
    (whatever the candidate held before) or, with nothing served, the zero start;
    ``--seguir-candidata`` keeps the candidate."""
    w = FMT.cero(11, escala=1.0)
    w["w2"][:] = 0.25
    FMT.escribir_pesos(tmp_path / "v5.safetensors", w, 5)
    engine.corrector = {"usar": 1, "ranuras": {"1": {
        "version": 5, "archivo": str(tmp_path / "v5.safetensors")}}}
    ciclo, frs = _live_cycle(tmp_path / "a", engine, extra=("--pasos", "0"))
    n = ciclo.agregar(frs)
    ciclo.cand = {k: np.full_like(v, 9.0) for k, v in ciclo.cand.items()}
    r = ciclo.correr(n)
    assert r["partida"] == "version 5"
    assert all(np.array_equal(ciclo.cand[k], w[k]) for k in w)
    ciclo, frs = _live_cycle(tmp_path / "b", engine,
                             extra=("--pasos", "0", "--seguir-candidata"))
    n = ciclo.agregar(frs)
    ciclo.cand = {k: np.full_like(v, 9.0) for k, v in ciclo.cand.items()}
    r = ciclo.correr(n)
    assert "partida" not in r and all((v == 9.0).all() for v in ciclo.cand.values())
    engine.corrector = {"usar": 0, "ranuras": {}}
    ciclo, frs = _live_cycle(tmp_path / "c", engine, extra=("--pasos", "0"))
    n = ciclo.agregar(frs)
    ciclo.cand = {k: np.full_like(v, 9.0) for k, v in ciclo.cand.items()}
    r = ciclo.correr(n)
    assert r["partida"] == "cero (sin capa en servicio)"
    z = CV.inicial(0, FMT.OCULTA)
    assert all(np.array_equal(ciclo.cand[k], z[k]) for k in z)


# --- the candidate signals N1..N5 (``corrector_nuevas``) ---------------------------

from vivo import corrector_nuevas as CN  # noqa: E402


def _nd(n: int) -> dict:
    """Rows of one request (pedido 0), steps 0..n-1 in a chain, every slot with the
    candidates 100..115, the draft picking candidate 0, no tail log p."""
    meta = np.zeros(n, FMT.META)
    meta["paso"] = np.arange(n)
    meta["ns"] = P
    meta["nb"] = P
    return {"meta": meta,
            "cand": np.broadcast_to(np.arange(100, 100 + K), (n, P, K)).copy(),
            "idx": np.zeros((n, P), np.int8),
            "emit": np.full((n, P + 1), -1, np.int64),
            "lp": np.full((n, P, K), np.nan, np.float32), "orden": np.arange(n)}


def _col_n(name: str) -> int:
    return CN.NUEVAS.index(name)


def _causal(d: dict, fila, j, p, q0, t: int) -> None:
    """Rows after step ``t`` and rows of another request, scrambled: the signals
    of the positions of request 0 up to step ``t`` do not move."""
    fila, j = np.asarray(fila), np.asarray(j)
    out = CN.senales_nuevas(d, fila, j, p, q0)
    rng = np.random.default_rng(0)
    e = {k: v.copy() for k, v in d.items()}
    m = e["meta"]
    otros = (m["paso"] > t) | (m["pedido"] != 0)
    nn = int(otros.sum())
    e["cand"][otros] = rng.integers(100, 100 + K, (nn, P, K))
    e["idx"][otros] = rng.integers(0, K, (nn, P))
    e["emit"][otros] = rng.integers(100, 100 + K, (nn, P + 1))
    e["lp"][otros] = np.log(rng.random((nn, P, K)))
    m["ns"][otros] = rng.integers(1, P + 1, nn)
    p2, q2 = p.copy(), q0.copy()
    mv = otros[fila]
    p2[mv] = rng.random((int(mv.sum()), K))
    q2[mv] = rng.random((int(mv.sum()), K))
    out2 = CN.senales_nuevas(e, fila, j, p2, q2)
    keep = ~mv
    assert keep.any() and np.array_equal(out[keep], out2[keep])


def _req1(d: dict, n_other: int = 2) -> dict:
    """``d`` plus ``n_other`` rows of request 1 interleaved by step."""
    o = _nd(n_other)
    o["meta"]["pedido"] = 1
    o["meta"]["paso"] = np.arange(n_other)
    out = {k: np.concatenate([d[k], o[k]]) for k in d}
    out["orden"] = np.arange(len(out["meta"]))
    return out


def test_new_signals_n1_n2_by_hand():
    """N1 (key: previous token, k) and N2 (key: k) average p and p - q0 over the
    earlier verified positions of the request; the row itself never counts."""
    d = _req1(_nd(3))
    d["emit"][0, 0] = 7
    d["emit"][1, :2] = [7, 8]
    fila, j = np.array([0, 1, 1, 2]), np.array([1, 1, 2, 1])
    p = np.full((4, K), 0.01, np.float32)
    q0 = np.full((4, K), 0.02, np.float32)
    p[0, 3], q0[0, 3] = 0.4, 0.1
    p[1, 3], q0[1, 3] = 0.2, 0.2
    out = CN.senales_nuevas(d, fila, j, p, q0)
    assert not out[0].any()                       # first row: nothing before
    o = out[1, 3]                                 # prev 7 (emit[1, 0]), k = 103
    assert o[_col_n("n1_p")] == pytest.approx(0.4)
    assert o[_col_n("n1_pq")] == pytest.approx(0.3)
    assert o[_col_n("n1_n")] == pytest.approx(np.log(2))
    assert o[_col_n("n2_p")] == pytest.approx(0.4)
    o = out[2, 3]                                 # prev 8: no N1, N2 from row 0
    assert o[_col_n("n1_n")] == 0
    assert o[_col_n("n2_p")] == pytest.approx(0.4)
    assert o[_col_n("n2_n")] == pytest.approx(np.log(2))
    o = out[3, 3]                                 # row 2, j = 1, prev emit[2, 0]
    assert o[_col_n("n2_p")] == pytest.approx(np.mean([0.4, 0.2, 0.01]))
    assert o[_col_n("n2_n")] == pytest.approx(np.log(4))
    _causal(d, fila, j, p, q0, 1)


def test_new_signals_n3_n4_by_hand():
    """N3 counts the walked tokens rejected (j = ns - 1 < nb) and accepted, by
    (previous token, k) and by k; N4 marks k when the Qwen4 emitted it in place of
    a rejected token after the same previous token."""
    d = _req1(_nd(3))
    d["meta"]["ns"][0] = 3
    d["idx"][0, :3] = [1, 2, 3]                   # walked 101, 102, 103
    d["emit"][0, :3] = [101, 102, 555]            # 103 rejected, 555 instead
    d["emit"][1, :2] = [102, 999]
    d["cand"][1, 1, 5] = 555
    fila, j = np.array([1, 1]), np.array([1, 2])
    p = np.full((2, K), 1 / K, np.float32)
    out = CN.senales_nuevas(d, fila, j, p, p)
    o = out[0]                                    # prev 102
    assert o[3, _col_n("n3_rech_prev")] == pytest.approx(np.log(2))
    assert o[3, _col_n("n3_acep_prev")] == 0
    assert o[3, _col_n("n3_rech")] == pytest.approx(np.log(2))
    assert o[2, _col_n("n3_acep")] == pytest.approx(np.log(2))
    assert o[2, _col_n("n3_rech")] == 0 and o[2, _col_n("n3_acep_prev")] == 0
    assert o[5, _col_n("n4_si")] == 1 and o[5, _col_n("n4_n")] == pytest.approx(
        np.log(2))
    o = out[1]                                    # prev 999
    assert o[3, _col_n("n3_rech_prev")] == 0
    assert o[3, _col_n("n3_rech")] == pytest.approx(np.log(2))
    assert not o[:, _col_n("n4_si")].any()
    _causal(d, np.array([0, 1, 1]), np.array([0, 1, 2]),
            np.full((3, K), 1 / K, np.float32), np.full((3, K), 1 / K, np.float32), 1)


def test_new_signals_n5_by_hand():
    """N5: the Qwen4 p in the previous step's discarded tail at the same text place
    (ns_prev + j), matched by token id (not by slot), NaN = absent, -inf = p 0;
    beyond the walked tail or after a step gap, nothing."""
    d = _req1(_nd(3))
    d["meta"]["ns"][0] = 2
    d["meta"]["paso"][:3] = [0, 1, 5]             # row 2 after a gap
    d["meta"]["ns"][1] = 2
    d["cand"][0, 2] = np.arange(100, 100 + K)[::-1]
    lp = np.log((np.arange(K) + 1) / 136.0).astype(np.float32)
    lp[K - 1 - 4] = np.nan                        # token 104 absent
    lp[K - 1 - 6] = -np.inf                       # token 106: p 0
    d["lp"][0, 2] = lp
    d["lp"][1, 2] = 0.0
    fila, j = np.array([1, 1, 2]), np.array([0, P - 2, 0])
    p = np.full((3, K), 1 / K, np.float32)
    out = CN.senales_nuevas(d, fila, j, p, p)
    o = out[0]
    c5p, c5s = _col_n("n5_p"), _col_n("n5_si")
    for c in range(K):
        if c == 4:
            assert o[c, c5s] == 0 and o[c, c5p] == 0
        elif c == 6:
            assert o[c, c5s] == 1 and o[c, c5p] == 0
        else:
            assert o[c, c5s] == 1 and o[c, c5p] == pytest.approx((K - c) / 136.0)
    assert not out[1, :, c5s].any()               # 2 + P - 2 = P: past the tail
    assert not out[2, :, c5s].any()               # step gap
    _causal(d, fila, j, p, p, 1)


@pytest.mark.usefixtures("senales_v3")
def test_new_signals_measure_runs_on_a_capture(tmp_path, capsys):
    """``--nuevas DIR``: the rows come out (coverage, R2 per cut, the three tables,
    the paired layers with G0 and GF) and the 17-signal layer equals one trained
    with zero extra columns."""
    src = tmp_path / "frag"
    rng = np.random.default_rng(8)
    for i in range(2):
        fr = _fragment(600, 30 + i, True, 100 * i)
        fr["meta"]["min_p"] = 0.1
        fr["meta"]["ns"] = rng.integers(1, P + 1, 600)
        fr["emit"][:] = 100 + rng.integers(0, K, (600, P + 1))
        fr["idx"][:] = rng.integers(0, K, (600, P))
        FMT.escribir_fragmento(src, i + 1, fr)
    r = CV.main(["--nuevas", str(src), "--salida", str(tmp_path / "o"),
                 "--pasos", "20", "--lote", "512", "--prioridad", "0"])[0]
    out = capsys.readouterr().out
    for row in ("fila corrector_vivo nuevas ", "nuevas r2 (todos)",
                "nuevas tabla (filtrados", "nuevas capa G0", "nuevas capa GF"):
        assert row in out, row
    assert set(r["cobertura"]) == set(CN.GRUPOS_N)
    assert 0 < r["cobertura"]["N2"]["posiciones"] <= 1
    assert set(r["capas"]["G0"]) >= {"17", "17+N"}
    w = CV.inicial_ext(0, 16, 3)
    z = CV.inicial(0, 16)
    assert np.array_equal(w["W1"][:, :z["W1"].shape[1]], z["W1"])
    assert not w["W1"][:, z["W1"].shape[1]:].any()


# --- ``--palancas`` (P1..P4) ----------------------------------------------------------

from vivo import corrector_palancas as CP  # noqa: E402


def _dist(rng, m, zeros=0.0, mass=1.0):
    x = rng.random((m, K)) ** 3
    x[rng.random((m, K)) < zeros] = 0.0
    x[:, 0] += 1e-3
    return x / x.sum(-1, keepdims=True) * mass


def test_palancas_multi_draft_by_hand():
    """P2 by hand: p = (1, 0, ...), q = (0.5, 0.5, 0, ...). One candidate: 0.5. If
    candidate 1 came first (p 0, always rejected), the residual is still p and the
    second proposal is candidate 0 alone: accepted. Two or three: 1."""
    p = np.zeros((1, K))
    p[0, 0] = 1.0
    q = np.zeros((1, K))
    q[0, :2] = 0.5
    acc, e = CP.multi_borrador(p, q, q, 3, emitida=True)
    np.testing.assert_allclose(acc[0], [0.5, 1.0, 1.0], atol=1e-15)
    np.testing.assert_allclose(e[0], CP.con_fuera(p)[0], atol=1e-15)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("variant", ["a", "b"])
def test_palancas_multi_draft_emits_exactly_p(n, variant):
    """Recursive rejection without replacement, enumerated: what is emitted
    (accepted candidates plus the final residual, including the mass outside the
    16) is exactly p, with filtered drafts (zeros, a single candidate, p = q) and
    unfiltered later proposals; acceptance grows with the number of candidates
    and one candidate gives sum min(p, q)."""
    rng = np.random.default_rng(10 + n)
    p = _dist(rng, 40, 0.3, 0.9)
    q = _dist(rng, 40, 0.6)
    q[0] = 0.0
    q[0, 3] = 1.0                                  # one candidate only
    p[1] = q[1]                                    # p = q on the 16
    qu = _dist(rng, 40)
    acc, e = CP.multi_borrador(p, q, q if variant == "a" else qu, n, emitida=True)
    np.testing.assert_allclose(e, CP.con_fuera(p), atol=1e-12)
    np.testing.assert_allclose(acc[:, 0], np.minimum(p, q).sum(-1), atol=1e-12)
    assert (np.diff(acc, axis=1) >= -1e-15).all() and (acc <= 1 + 1e-12).all()
    if variant == "a" and n > 1:
        assert np.allclose(acc[0], acc[0, 0])      # nothing left to propose


def test_palancas_relaxed_by_hand():
    """P4: p = (0.5, 0.5), q = (0.9, 0.1). lam 1: acceptance 0.6 and the output is
    p (distance 0). lam 0.5: everything is accepted, the output is q: distance
    0.4."""
    p = np.zeros((1, K))
    p[0, :2] = 0.5
    q = np.zeros((1, K))
    q[0, :2] = [0.9, 0.1]
    A, tv = CP.relajada(p, q, 1.0)
    assert A[0] == pytest.approx(0.6) and tv[0] == pytest.approx(0.0, abs=1e-15)
    A, tv = CP.relajada(p, q, 0.5)
    assert A[0] == pytest.approx(1.0) and tv[0] == pytest.approx(0.4)


def _pos_filtro():
    s = np.zeros((2, K), np.float32)
    s[:, 0] = 4.0
    p = np.full((2, K), 0.2 / 14, np.float32)
    p[:, 0], p[:, 5] = 0.5, 0.3
    uno = np.ones(2, np.float32)
    return {"s": s, "p": p, "flag": np.zeros((2, K), bool),
            "n": np.zeros((2, K), np.int16), "temp": uno, "tau": uno, "G": 3 * uno,
            "rep": uno, "frec": 0 * uno, "pres": 0 * uno, "min_p": 0.1 * uno,
            "min_p_ped": 0.1 * uno, "top_k": np.full(2, -1, np.int32),
            "top_p": uno, "pedido": np.array([1, 2], np.int64)}


def test_palancas_draft_filter_by_hand():
    """P3: with min_p 0.1 at T = 1 only candidate 0 (s 4) passes: q0 = (1, 0, ...),
    acceptance 0.5. With the multiplier at 0 and top_p 1 nothing is filtered:
    q0 = softmax(s) and the acceptance is sum min(p, softmax(s)). The current
    setting is the engine's q0."""
    pos = _pos_filtro()
    q = CV.q_filtro(pos, None, None)
    np.testing.assert_allclose(q, np.exp(CV.log_q(pos, np.zeros((2, K), np.float32))),
                               atol=1e-7)
    assert q[0, 0] == pytest.approx(1.0) and not q[0, 1:].any()
    assert np.minimum(pos["p"], q).sum(-1)[0] == pytest.approx(0.5)
    q = CV.q_filtro(pos, 1.0, 0.0)
    sm = np.exp(pos["s"][0] - pos["s"][0].max())
    sm /= sm.sum()
    np.testing.assert_allclose(q[0], sm, rtol=1e-5)
    assert np.minimum(pos["p"], q).sum(-1)[0] == pytest.approx(
        float(np.minimum(pos["p"][0], sm).sum()), rel=1e-5)
    q = CV.q_filtro(pos, None, 0.5)                # min_p 0.05: cut 4 + log 0.05
    assert (q[0] > 0).sum() == 1                   # 1.004 > 0: still only one


def test_palancas_largo_off_only_far(tmp_path):
    """P1: only ``largo`` at j >= 2 goes to 0; with ``largo`` already 0 the two
    paired layers are the same bits (difference exactly 0)."""
    fr = _fragment(300, 72, True, 0)
    fr["x"][..., CV._col("largo")] = 0.5
    pos, _ = _pos(tmp_path / "a", fr)
    off = CV.sin_largo_lejos(pos)
    far = pos["j"] >= 2
    col = CV._col("largo")
    assert not off["x"][far][..., col].any() and (off["x"][~far][..., col] == 0.5).all()
    keep = np.ones(FMT.D, bool)
    keep[col] = False
    assert np.array_equal(off["x"][..., keep], pos["x"][..., keep])
    fr["x"][..., col] = 0
    pos, _ = _pos(tmp_path / "b", fr)
    a = CV.argumentos(["--pasos", "20", "--lote", "256"])
    ent, ap = CV._apartar_pedidos(pos, 0.2)
    acc = CV._pareadas(a, {"17": pos, "sin": CV.sin_largo_lejos(pos)}, ent, ap)
    assert np.array_equal(acc["17"], acc["sin"])


def test_palancas_mode_runs_on_a_capture(tmp_path, capsys):
    """``--palancas DIR``: the rows of P1..P4 come out; one candidate in P2 is the
    expected acceptance with the captured g, and lam 1 in P4 is that same
    acceptance with distance 0."""
    src = tmp_path / "frag"
    for i in range(2):
        fr = _fragment(300, 33 + i, True, 100 * i)
        fr["meta"]["min_p"] = 0.1
        FMT.escribir_fragmento(src, i + 1, fr)
    r = CV.main(["--palancas", str(src), "--salida", str(tmp_path / "o"),
                 "--pasos", "20", "--lote", "256", "--prioridad", "0"])[0]
    out = capsys.readouterr().out
    for row in ("palancas P1 largo j>=2", "palancas P2a", "palancas P2b",
                "palancas P2 candidatos", "palancas P3 filtro", "palancas P3 las tres",
                "palancas P4 lam 0.5"):
        assert row in out, row
    pos, _ = CV.posiciones(CV.juntar(CV.Lector(src).nuevos()))
    want = float(CV.aceptacion(pos, pos["g_serv"].astype(np.float32)).mean())
    assert r["p2"]["a"]["todos"]["uno"] == pytest.approx(want, rel=1e-5)
    assert r["p4"]["1.0"]["aceptacion"]["todos"] == pytest.approx(want, rel=1e-5)
    assert r["p4"]["1.0"]["tv_media"]["todos"] < 1e-9
    assert len(r["p3"]["mejores"]) == 3
    for v in ("a", "b"):
        x = r["p2"][v]["todos"]
        assert x["uno"] <= x["dos"] + 1e-12 <= x["tres"] + 2e-12


def test_hold_out_by_whole_requests_once_a_layer_is_served(tmp_path, engine, capsys):
    """The end of each request is held out only while no layer is in service (the
    first load), and that estimate is marked provisional in the row; with a layer
    in service the split is always by whole requests, and with too few held-out
    requests the cycle is discarded as before."""
    src = tmp_path / "frag"
    FMT.escribir_fragmento(src, 1, _fragment(300, 3, True, 0))          # 6 requests
    args = ["--pasos", "20", "--lote", "512", "--minimo", "50"]

    def ciclo_en(nombre):
        out = tmp_path / nombre
        out.mkdir()
        a = CV.argumentos(["--salida", str(out), *args])
        c = CV.Ciclo(a, out, CV.Servidor(engine.url, [], clave="x"))
        return c.correr(c.agregar(CV.Lector(src).nuevos()))

    r = ciclo_en("sin")
    assert r["apartado_modo"] == "final de cada pedido" and r["provisional"]
    assert r["entrenado"] and r["pedidos_apartados"] == 6
    assert "estimacion PROVISIONAL" in capsys.readouterr().out
    w = FMT.cero(11, escala=1.0)
    FMT.escribir_pesos(tmp_path / "v5.safetensors", w, 5)
    engine.corrector = {"usar": 1, "ranuras": {"1": {
        "version": 5, "archivo": str(tmp_path / "v5.safetensors")}}}
    r = ciclo_en("con")
    assert r["apartado_modo"] == "pedidos enteros" and not r["provisional"]
    assert r["pedidos_apartados"] == 1
    assert r["decision"] == "candidata 6 descartada (pocos pedidos apartados: 1 < 5)", r
    assert "estimacion PROVISIONAL" not in capsys.readouterr().out


@pytest.mark.usefixtures("senales_v3")
def test_push_rebuilt_and_four_conditions(tmp_path):
    """``--empujon``: w is beta of the position's tramo on list members plus
    beta_pares on stored successors at j = 0 only; with beta 0 the four conditions
    coincide, and with a push towards the tokens the Qwen4 prefers, removing it
    lowers the expected acceptance (served g is 0 here, so (i) = (ii))."""
    pos = {"x": np.zeros((2, K, D), np.float16), "tramo": np.array([0, 2], np.uint8),
           "j": np.array([0, 1], np.uint8)}
    pos["x"][:, 0, CV._col("en_lista")] = 1
    pos["x"][:, 1, CV._col("suc")] = 1
    w = CV.empujon_w(pos, (1.0, 1.0, 2.0), 2.0)
    assert w[0, 0] == 1.0 and w[0, 1] == 2.0 and w[1, 0] == 2.0 and w[1, 1] == 0.0
    assert not w[:, 2:].any()
    src = tmp_path / "frag"
    FMT.escribir_fragmento(src, 1, _fragment(600, 5, True, 0))
    cero = CV.main(["--empujon", str(src), "--salida", str(tmp_path / "a"),
                    "--beta-lista", "0,0,0"])[0]
    a = cero["aceptacion"]
    assert a["i"] == a["ii"] == a["iii"] == a["iv"]
    r = CV.main(["--empujon", str(src), "--salida", str(tmp_path / "b"),
                 "--beta-lista", "1,1,1"])[0]
    assert r["aceptacion"]["i"] == r["aceptacion"]["ii"]
    assert r["difs"]["ii-iv (empujon solo)"]["todos"]["dif"] > 0
    assert r["candidatos"]["con_w"] > 0
    with pytest.raises(SystemExit):
        CV.main(["--empujon", str(src), "--salida", str(tmp_path / "c")])


def _live_main(tmp_path, engine, monkeypatch, extra=()):
    """The live loop (``main`` without ``--fragmentos``) against the fake engine,
    for about one round: the key is not read from any file."""
    import vivo_engine

    monkeypatch.setattr(vivo_engine, "clave", lambda: "x")
    src = tmp_path / "frag"
    for i in range(3):
        FMT.escribir_fragmento(src, i + 1, _fragment(1000, 70 + i, True, 100 * i))
    return CV.main(["--servidor", engine.url, "--raiz", str(src),
                    "--salida", str(tmp_path / "out"), "--minutos", "0.01",
                    "--espera", "0.1", "--cada", "2000", "--pasos", "20",
                    "--lote", "512", "--minimo", "50", "--prioridad", "0",
                    "--sin-cargar", *extra])


def test_live_round_flushes_before_reading_and_survives_errors(
        tmp_path, engine, monkeypatch, capsys):
    """Live mode asks the engine for ``volcar`` without waiting at the start of
    every round, before reading fragments; an engine error does not stop the
    cycle, which runs on what is on disk and says so in its row."""
    vistos = []
    leer = CV.Lector.nuevos

    def nuevos(self, tope=None):
        vistos.append(sum(p.get("accion") == "volcar" for p in engine.posts))
        return leer(self, tope)

    monkeypatch.setattr(CV.Lector, "nuevos", nuevos)
    engine.falla_volcar = 500
    hist = _live_main(tmp_path, engine, monkeypatch)
    volcados = [p for p in engine.posts if p.get("accion") == "volcar"]
    assert vistos and vistos[0] == 1
    assert volcados[0] == {"accion": "volcar", "esperar": False}
    assert len(hist) == 1 and hist[0]["volcado"]["error"] == 1
    assert hist[0]["volcado"]["ultimo_error"] == "500"
    assert "sin respuesta del engine, el ultimo 500" in capsys.readouterr().out


def test_live_round_without_flush_option(tmp_path, engine, monkeypatch):
    """``--sin-volcar``: the live loop asks for nothing and installs no handler."""
    import signal as sig

    antes = sig.getsignal(sig.SIGTERM)
    hist = _live_main(tmp_path, engine, monkeypatch, ["--sin-volcar"])
    assert not any(p.get("accion") == "volcar" for p in engine.posts)
    assert len(hist) == 1 and "volcado" not in hist[0]
    assert sig.getsignal(sig.SIGTERM) is antes


def test_exit_signal_flushes_with_wait_and_never_hangs(engine):
    """SIGTERM/SIGINT: one last ``volcar`` that waits, bounded by its own short
    timeout (an engine that no longer answers does not hang the exit)."""
    import time

    with pytest.raises(CV.Salida):
        CV.al_salir(CV.Servidor(engine.url, [], clave="x"))(15, None)
    assert engine.posts[-1] == {"accion": "volcar", "esperar": True}
    muerto = CV.Servidor("http://127.0.0.1:9", [], clave="x")
    t0 = time.monotonic()
    with pytest.raises(CV.Salida):
        CV.al_salir(muerto)(15, None)
    assert time.monotonic() - t0 < CV.VOLCAR_FINAL_S + 1


def test_offline_asks_nothing_and_small_fragments_change_nothing(tmp_path,
                                                                 monkeypatch):
    """Offline (``--fragmentos``) never talks to the engine; the same rows cut
    into fragments of 100 (what frequent flushes leave) give the same cycles as in
    fragments of 1000."""
    def sin_engine(*a, **k):
        raise AssertionError("offline must not build a Servidor")

    monkeypatch.setattr(CV.Servidor, "__init__", sin_engine)
    todo = [_fragment(1000, 80 + i, True, 100 * i) for i in range(3)]
    for nombre, paso in (("grandes", 1000), ("chicos", 100)):
        src = tmp_path / nombre
        n = 0
        for fr in todo:
            for i in range(0, 1000, paso):
                n += 1
                FMT.escribir_fragmento(src, n, {k: v[i:i + paso]
                                                for k, v in fr.items()})
    hist = {nombre: CV.main(["--fragmentos", str(tmp_path / nombre), "--salida",
                             str(tmp_path / f"out_{nombre}"), "--cada", "1000",
                             "--pasos", "50", "--lote", "1024", "--minimo", "50",
                             "--lr", "0.03", "--prioridad", "0"])
            for nombre in ("grandes", "chicos")}
    g, c = hist["grandes"], hist["chicos"]
    assert len(g) == len(c) == 3
    for a, b in zip(g, c):
        assert "volcado" not in a and "volcado" not in b
        for k in ("filas_nuevas", "verificadas", "apartadas", "decision",
                  "aceptacion_nueva", "aceptacion_servida"):
            assert a.get(k) == b.get(k), (k, a.get(k), b.get(k))


def test_tokens_merge_repeated_candidates():
    """A token repeated among the 16 counts once, at its first slot."""
    out = CV._por_token(np.array([5, 5, 7]), np.array([0.2, 0.3, 0.5]))
    np.testing.assert_allclose(out, [0.5, 0.0, 0.5])


def test_leaf_rule_matches_residue_sampling():
    """``regla_hoja`` gives the leaf acceptance of the residue rule: against an
    independent simulation over a vocabulary with Qwen4 mass outside the 16 (the
    leaf drawn from q without the chain token, accepted when u q'(x2) <= r(x2)),
    and the same q for both leaves gives the same expectation."""
    rng = np.random.default_rng(3)
    V, k1, p_tau = 40, 3, 0.7
    p_v = rng.dirichlet(np.ones(V))
    q = rng.dirichlet(np.ones(K))
    p = p_v[:K]
    e_s, e_0, r, qp = CV.regla_hoja(p_tau, p, q, q, k1)
    assert e_s == e_0
    # independent: residue over the whole vocabulary, draft mass only on the 16
    q_v = np.concatenate([q, np.zeros(V - K)])
    res = np.maximum(p_tau * p_v - q_v, 0.0)
    r_v = res / res.sum()
    np.testing.assert_allclose(r, r_v[:K], rtol=1e-12)
    q1 = np.where(np.arange(K) == k1, 0.0, q) / (1 - q[k1])
    n = 400_000
    x2 = rng.choice(K, size=n, p=q1)
    u = rng.random(n)
    freq = float((u * q1[x2] <= r_v[x2]).mean())
    assert abs(freq - e_s) < 4 * np.sqrt(e_s * (1 - e_s) / n), (freq, e_s)
    # another leaf distribution, same cut and r
    q_otra = rng.dirichlet(np.ones(K))
    _, e_o, _, _ = CV.regla_hoja(p_tau, p, q, q_otra, k1)
    q1o = np.where(np.arange(K) == k1, 0.0, q_otra) / (1 - q_otra[k1])
    assert np.isclose(e_o, np.minimum(q1o, r_v[:K]).sum())
    # not evaluated when the draft put all its mass on the chain token
    uno = np.zeros(K)
    uno[k1] = 1.0
    assert CV.regla_hoja(p_tau, p, uno, q, k1) is None


def test_raw_against_served_and_load_delay(tmp_path, engine, capsys):
    """With a layer in service the cycle row compares the raw draft (g = 0)
    against it on the held-out requests (a zero layer gives exactly the raw one);
    with ``--cargar-desde`` a candidate that improves is not loaded before then,
    and the row says why. Versions are named as candidates."""
    w7 = FMT.cero(9)
    FMT.escribir_pesos(tmp_path / "v7.safetensors", w7, 7)
    engine.corrector = {"usar": 2, "ranuras": {"2": {
        "version": 7, "archivo": str(tmp_path / "v7.safetensors")}}}
    ciclo, frs = _live_cycle(tmp_path, engine, extra=("--cargar-desde", "3600"))
    r = ciclo.correr(ciclo.agregar(frs))
    assert r["decision"].startswith("candidata 8 mejora pero no se carga"), r
    assert ciclo.version_serv == 7 and engine.corrector["usar"] == 2
    assert "descartado" in engine.posts[-1]
    c = r["cruda"]
    assert c["servida"] == r["aceptacion_servida"] and c["cruda"] == c["servida"]
    assert c["dif"]["dif"] == 0.0
    out = capsys.readouterr().out
    assert "cruda (g = 0) -> servida en lo apartado" in out
    assert "en servicio la version 7" in out


def test_by_origin_fields_are_named_after_what_they_hold():
    """The saved per-origin fields carry the name of what each one is: raw and
    served in the raw row, served and new in the candidate row."""
    pos = {"origen": np.array([0, 0, 1, 1], np.uint8)}
    ap = np.array([True, True, True, False])
    a, b = np.array([0.1, 0.3, 0.5]), np.array([0.2, 0.4, 0.9])
    po = CV.por_origen(pos, ap, a, b, ("cruda", "servida"))
    assert po["cadena"] == {"posiciones": 2, "apartadas": 2,
                            "cruda": pytest.approx(0.2),
                            "servida": pytest.approx(0.3)}
    assert po["bono"]["cruda"] == 0.5 and po["bono"]["servida"] == 0.9
    assert "nueva" not in po["cadena"]
    assert set(CV.por_origen(pos, ap, a, b)["cadena"]) >= {"servida", "nueva"}
    assert "cadena 0.2000 -> 0.3000" in CV._texto_cruda(
        {"cruda": 0.2, "servida": 0.3, "dif": {"dif": 0.1}, "por_origen": po})


def test_trainer_waits_while_engine_is_down(tmp_path, monkeypatch, capsys):
    """Started with the engine down, the live trainer waits and retries until its
    minutes run out instead of crashing."""
    import vivo_engine

    monkeypatch.setattr(vivo_engine, "clave", lambda: "x")
    hist = CV.main(["--servidor", "http://127.0.0.1:9", "--salida",
                    str(tmp_path / "out"), "--minutos", "0.005", "--espera", "0.1"])
    out = capsys.readouterr().out
    assert hist == []
    assert "engine sin respuesta al arrancar" in out
    assert "fin: el engine no respondio" in out


def test_no_minutes_runs_until_the_engine_stops_answering(
        tmp_path, engine, monkeypatch, capsys):
    """``--minutos 0`` has no time limit: the live loop ends when the flush of
    every round has failed for ``CAIDO_MIN`` minutes in a row, after training on
    what is on disk; without flushing it refuses to start."""
    monkeypatch.setattr(CV, "CAIDO_MIN", 0.005)
    engine.falla_volcar = 500
    hist = _live_main(tmp_path, engine, monkeypatch, ("--minutos", "0"))
    out = capsys.readouterr().out
    assert "mientras el engine conteste" in out
    assert "fin: el engine no contesta hace 0.005 min (500)" in out
    assert len(hist) == 1
    with pytest.raises(SystemExit):
        # another folder: ``_live_main`` writes fragments 1..3 again
        _live_main(tmp_path / "b", engine, monkeypatch,
                   ("--minutos", "0", "--sin-volcar"))


def test_disk_rows_for_the_shutdown_check(tmp_path):
    """``vivo_engine bajar`` counts the rows of the fragments on disk (and the
    empty ones) to compare with the rows the capture assembled."""
    import vivo_engine

    FMT.escribir_fragmento(tmp_path, 1, _fragment(3, 1, True, 0))
    FMT.escribir_fragmento(tmp_path, 2, _fragment(5, 2, True, 10))
    assert vivo_engine._filas_en_disco(tmp_path) == (8, 2, 0)
    assert vivo_engine._filas_en_disco(tmp_path / "no") == (0, 0, 0)


# --- ``--contrastar`` with the tree and the net against version 0 -------------------


def _with_tree(fr: dict, bono_rows: np.ndarray) -> dict:
    """Adds the tree fields: in ``bono_rows`` (ns >= 2) the leaf at j0 = ns - 2 was
    accepted (``hoja_origen`` BONO at j0, ``origen`` BONO at j0 + 1); elsewhere
    nothing went by the tree."""
    n = len(fr["meta"])
    z = np.zeros
    t = {"hoja_idx": np.full((n, P), -1, np.int8),
         "hoja_tok": np.full((n, P), -1, np.int32),
         "hoja_origen": z((n, P), np.uint8), "hoja_eval": z((n, P), np.uint8),
         "origen": z((n, P), np.uint8), "lp_hoja": z((n, P, K), np.float32),
         FMT.CAMPO_IDX_CADENA: z((n, P), np.int8)}
    ns = fr["meta"]["ns"].astype(np.int64)
    for r in bono_rows:
        j0 = int(ns[r]) - 2
        t["hoja_origen"][r, j0] = FMT.HOJA_BONO
        t["hoja_eval"][r, j0] = 1
        t["hoja_tok"][r, j0] = 101
        t["hoja_idx"][r, j0] = 1
        t["origen"][r, j0 + 1] = FMT.ORIGEN_BONO
    return {**fr, **t}


def test_contrast_real_counts_the_chain_and_net_against_v0(tmp_path, capsys):
    """``--contrastar`` with the tree: a step whose leaf was accepted at j0 has its
    chain rejected at j0 (real 0 there, the rescue is the leaf's), the leaf row at
    j0 + 1 is out, and a tree step's chain is P - 1 nodes. Each version > 0 also
    has the net against version 0: its expected acceptance with the captured g on
    its positions minus the expected one without layer on the positions of v0."""
    fr = _fragment(100, 53, True, 0)
    rng = np.random.default_rng(3)
    fr["meta"]["ns"] = rng.integers(2, P + 1, 100)
    fr["meta"]["pedido"] = np.arange(100) // 10
    fr["meta"]["version"] = np.where(np.arange(100) < 50, 0, 4)
    fr["g"][50:, :, 0] = 1.5
    bono = np.arange(0, 100, 3)
    FMT.escribir_fragmento(tmp_path / "src", 1, _with_tree(fr, bono))
    filas = CV.main(["--contrastar", str(tmp_path / "src"), "--salida",
                     str(tmp_path / "o"), "--prioridad", "0"])
    out = {(r["version"], r["tramo"]): r for r in filas}
    ns = fr["meta"]["ns"].astype(np.int64)
    es_b = np.isin(np.arange(100), bono)
    n_pos = np.where(es_b, np.minimum(ns - 1, P - 1), ns)
    n_real = np.where(es_b, ns - 2, ns - 1)
    for v, rows in ((0, slice(0, 50)), (4, slice(50, 100))):
        r = out[(v, "todos")]
        assert r["posiciones"] == n_pos[rows].sum()
        assert r["real"] == pytest.approx(n_real[rows].sum() / n_pos[rows].sum())
    pos, _ = CV.posiciones(CV.juntar(CV.Lector(tmp_path / "src").nuevos()))
    keep = (pos["origen"] != FMT.ORIGEN_BONO) & ~(
        es_b[pos["fila"]] & (pos["j"] >= P - 1))
    pos = CV._tomar(pos, keep)
    for t in ("todos", *CV.TRAMOS):
        m4 = (pos["version"] == 4) & (True if t == "todos"
                                      else pos["tramo"] == CV.TRAMOS.index(t))
        m0 = (pos["version"] == 0) & (True if t == "todos"
                                      else pos["tramo"] == CV.TRAMOS.index(t))
        a4, a0 = CV._tomar(pos, m4), CV._tomar(pos, m0)
        e4 = CV.aceptacion(a4, a4["g_serv"].astype(np.float32)).mean()
        e0 = CV.aceptacion(a0, np.zeros((m0.sum(), K), np.float32)).mean()
        n = out[(4, t)]["neto"]
        assert n["dif"] == pytest.approx(e4 - e0, rel=1e-6)
        assert n["ic95"][0] < n["dif"] < n["ic95"][1]
        assert n["posiciones"] == (int(m4.sum()), int(m0.sum()))
        assert out[(0, t)]["neto"] is None
    txt = capsys.readouterr().out
    assert "el rescate por la hoja no cuenta" in txt
    assert "contraste v4 todos:" in txt and "neto contra la version 0 por tramo" in txt


def test_net_sums_by_hand():
    """Unpaired difference of means with the per-request clustered errors of each
    side added in quadrature; without positions on a side, no difference."""
    con = {1: (3.0, 4), 2: (1.0, 2)}
    sin = {5: (1.0, 2), 6: (2.0, 4), 7: (0.5, 2)}
    x = CV.neto_sumas(con, sin)
    mu_a, mu_b = 4.0 / 6, 3.5 / 8
    se_a = np.sqrt(((3 - mu_a * 4) ** 2 + (1 - mu_a * 2) ** 2) * 2) / 6
    se_b = np.sqrt(((1 - mu_b * 2) ** 2 + (2 - mu_b * 4) ** 2
                    + (0.5 - mu_b * 2) ** 2) * 1.5) / 8
    assert x["dif"] == pytest.approx(mu_a - mu_b)
    half = 12.706 * np.sqrt(se_a ** 2 + se_b ** 2)
    assert x["ic95"] == pytest.approx([mu_a - mu_b - half, mu_a - mu_b + half])
    assert CV.neto_sumas(con, {})["dif"] is None


def test_cycle_row_has_the_net_against_v0(tmp_path, engine, capsys):
    """The live cycle row has, per segment, the served version with its captured g
    on its positions against version 0 without layer on its own, with everything
    read since the start."""
    FMT.escribir_pesos(tmp_path / "v7.safetensors", FMT.cero(9), 7)
    engine.corrector = {"usar": 2, "ranuras": {"2": {
        "version": 7, "archivo": str(tmp_path / "v7.safetensors")}}}
    src = tmp_path / "frag"
    for i in range(3):
        fr = _fragment(1000, 20 + i, True, 100 * i)
        if i:
            fr["meta"]["version"] = 7
            fr["g"][..., 0] = 1.0
        FMT.escribir_fragmento(src, i + 1, fr)
    a = CV.argumentos(["--salida", str(tmp_path / "out"), "--pasos", "30",
                       "--lote", "512", "--minimo", "50", "--sin-cargar"])
    (tmp_path / "out").mkdir()
    ciclo = CV.Ciclo(a, tmp_path / "out", CV.Servidor(engine.url, [], clave="x"))
    r = ciclo.correr(ciclo.agregar(CV.Lector(src).nuevos()))
    pos, _ = CV.posiciones(CV.juntar(CV.Lector(src).nuevos()))
    for i, t in enumerate(CV.TRAMOS):
        m7 = (pos["version"] == 7) & (pos["tramo"] == i)
        m0 = (pos["version"] == 0) & (pos["tramo"] == i)
        a7, a0 = CV._tomar(pos, m7), CV._tomar(pos, m0)
        e7 = CV.aceptacion(a7, a7["g_serv"].astype(np.float32)).mean()
        e0 = CV.aceptacion(a0, np.zeros((m0.sum(), K), np.float32)).mean()
        assert r["neto"][t]["dif"] == pytest.approx(e7 - e0, rel=1e-5)
        assert r["neto"][t]["posiciones"] == (int(m7.sum()), int(m0.sum()))
    out = capsys.readouterr().out
    assert ("neto contra la version 0 por tramo (esperada sin capa en las "
            "posiciones de la v0 -> con la capa en las de la v7") in out


# --- ablation (``corrector_ablacion``) ----------------------------------------------

from vivo import corrector_ablacion as CA  # noqa: E402


@pytest.mark.usefixtures("senales_v3")
def test_ablation_columns_and_filtered_signal(tmp_path):
    """A variant zeroes exactly its columns (copy); the extra column of (j) is
    max(log q, -30) / 10 of the draft q after penalties and filters, and 1 where the
    candidate survives them (top_k 4: 4 survive). A variant naming a signal this
    version does not carry is skipped, as ``ablacion`` does (``faltan_senales``)."""
    fr = _fragment(60, 5, True, 0)
    fr["x"][..., :] = 0.25
    fr["meta"]["top_k"] = 4
    pos, _ = _pos(tmp_path, fr)
    salteadas = []
    for clave, _n, cero, _e in CA.VARIANTES:
        if CV.faltan_senales(cero):
            salteadas.append(clave)
            continue
        x = CA.sin_columnas(pos, cero)["x"]
        quita = np.isin(np.arange(FMT.D), [FMT.SENALES_VIVO.index(c) for c in cero])
        assert not x[..., quita].any(), clave
        assert (x[..., ~quita] == 0.25).all(), clave
    # with the 17 signals of version 3, only (t) names signals it does not carry
    # (the Qwen4 tail); (s), without the copy, left with version 6
    assert salteadas == ["t"]
    assert "s" not in [v[0] for v in CA.VARIANTES]
    assert (pos["x"] == 0.25).all()
    xn = CA.columnas_filtradas(pos)
    lq = CV.log_q(pos, np.zeros((len(pos["p"]), K), np.float32))
    assert (xn[..., 1].sum(1) == 4).all()
    vivo = np.isfinite(lq)
    np.testing.assert_allclose(xn[..., 0][vivo], np.maximum(lq[vivo], -30) / 10,
                               rtol=1e-6)
    assert (xn[..., 0][~vivo] == -3.0).all()


@pytest.mark.usefixtures("senales_v3")
def test_ablation_zeroed_columns_never_move_so_it_is_the_reduced_layer(tmp_path):
    """A zeroed input column gets exactly zero gradient, so Adam leaves its W1
    column at the initial value and the layer is the reduced one (W1 restricted to
    the kept columns, same start): variant (k) after training keeps the dropped
    signal columns bit-identical to the start, and g equals the reduced layer's."""
    pos, _ = _pos(tmp_path, _fragment(300, 6, True, 0))
    cero = dict((c, z) for c, _n, z, _e in CA.VARIANTES)["k"]
    P_ = CA.sin_columnas(pos, cero)
    w0 = CV.inicial(0, FMT.OCULTA)
    w0["W1"] = w0["W1"] + 0.3        # the dropped columns are not zero at the start
    w, _ = CV.entrenar(w0, P_, 40, 256, 0.03, 0)
    quita = [FMT.SENALES_VIVO.index(n) for n in cero]
    assert np.array_equal(w["W1"][:, quita], w0["W1"][:, quita])
    assert not np.array_equal(w["W1"], w0["W1"])
    queda = np.setdiff1d(np.arange(FMT.ENTRADA), quita)
    z = CV.z_base(P_)
    h = np.maximum(z[..., queda] @ w["W1"][:, queda].T + w["b1"], 0.0)
    np.testing.assert_allclose(FMT.g(w, z), h @ w["w2"] + w["b2"][0], atol=1e-5)


def test_ablation_holds_out_the_k_most_recent_requests(tmp_path):
    """``--apartar-pedidos K``: exactly the K requests with the latest rows, whole."""
    pos, _ = _pos(tmp_path, _fragment(500, 8, True, 0))
    ent, ap = CA.apartar_k(pos, 3)
    assert set(np.unique(pos["pedido"][ap]).tolist()) == {7, 8, 9}
    assert not np.isin(pos["pedido"][ent], [7, 8, 9]).any()
    with pytest.raises(SystemExit):
        CA.apartar_k(pos, 10)


@pytest.mark.usefixtures("senales_v3")
def test_ablation_runs_on_a_capture(tmp_path, capsys):
    """The whole ablation on a capture: only rows served with version >= 9 and
    positions with draft tau 1 enter (hand count); the parameter-free rows are
    the expected acceptance by hand on the same held-out positions (raw, q all on
    the raw first = its p, min_p x 2, tau 0.5, served = captured g); the list
    carries the signal, so dropping it loses against (a); (a) against itself is 0."""
    src = tmp_path / "frag"
    for i in range(4):
        fr = _fragment(400, 40 + i, True, 100 * i)
        fr["meta"]["version"] = np.where(np.arange(400) < 40, 8, 9 + i)
        fr["meta"]["tau"][:20, 3] = 0.5
        fr["meta"]["tau"][100:130, 1] = 0.5
        fr["meta"]["min_p"] = 0.05
        fr["g"][..., 1] = 0.7
        FMT.escribir_fragmento(src, i + 1, fr)
    a = CA.argumentos([str(src), "--salida", str(tmp_path / "o"), "--pasos", "150",
                       "--lote", "1024", "--lr", "0.03", "--prioridad", "0"])
    r = CA.ablacion(a, tmp_path / "o")
    out = capsys.readouterr().out
    # hand count: 4 x 360 rows of v >= 9, 7 verified each, minus the 30 tau 0.5 ones
    assert r["posiciones"] == 4 * (360 * P - 30)
    assert r["cuentas"]["filas_version"] == 4 * 360
    assert r["cuentas"]["filas_tau_otra"] == 4 * 30
    assert r["cuentas"]["pos_tau_otra"] == 4 * 30
    pos, _ = CA.cargar(src, 9, 3.0)
    assert (pos["version"] >= 9).all() and (pos["tau"] == 1).all()
    _, ap = CV._apartar_pedidos(pos, 0.2)
    Pa = CV._tomar(pos, ap)
    z = np.zeros((len(Pa["p"]), K), np.float32)
    v = r["variantes"]
    assert v["0"]["aceptacion"] == pytest.approx(CV.aceptacion(Pa, z).mean(),
                                                 rel=1e-6)
    assert v["servida"]["aceptacion"] == pytest.approx(
        CV.aceptacion(Pa, Pa["g_serv"].astype(np.float32)).mean(), rel=1e-6)
    b = {**Pa, "min_p": np.minimum(Pa["min_p"] * 2, 1).astype(np.float32)}
    assert v["h x2"]["aceptacion"] == pytest.approx(CV.aceptacion(b, z).mean(),
                                                    rel=1e-6)
    b = {**Pa, "tau": np.full(len(Pa["p"]), 0.5, np.float32)}
    assert v["i tau 0.5"]["aceptacion"] == pytest.approx(CV.aceptacion(b, z).mean(),
                                                         rel=1e-6)
    lq = CV.log_q(Pa, z)
    k = np.argmax(np.where(np.isfinite(lq), lq, -np.inf), 1)
    assert v["g"]["aceptacion"] == pytest.approx(
        Pa["p"][np.arange(len(k)), k].astype(np.float64).mean(), rel=1e-6)
    assert v["a"]["contra_a"]["dif"] == 0.0
    assert v["d"]["contra_a"]["ic95"][1] < 0, v["d"]
    assert v["a"]["aceptacion"] > v["0"]["aceptacion"]
    assert v["0"]["distinto"] == 0.0 and v["0"]["acierta_variante"] is None
    for clave in ("a", "b", "c", "d", "e", "f", "j", "k", "l", "m", "n", "o", "p",
                  "q", "r", "t", "0", "g", "h x2", "h x4", "h x8", "i tau 0.5",
                  "i tau 0.7", "servida"):
        assert f"fila corrector_ablacion ({clave}) " in out, clave
    assert ("fila corrector_ablacion control (a) reentrenada desde cero contra la "
            "servida") in out
    assert (tmp_path / "o" / "ablacion.json").exists()


def test_diagnostics_by_signal_name_refuse_a_version_without_them(monkeypatch,
                                                                    capsys):
    """The diagnostics that read signals by name (relacion, nuevas, empujon) stop
    with a row naming what is missing when the signal version does not carry them,
    instead of reading another column."""
    seis = ("lq_sin", "par", "largo", "sig_qmax", "sig_ent", "sig_lse")
    assert CV.faltan_senales(seis) == []
    monkeypatch.setattr(FMT, "SENALES_VIVO", seis)
    assert CV.faltan_senales(("par", "suc", "en_lista")) == ["suc", "en_lista"]
    for modo, f in (("relacion", CV.relacionar), ("nuevas", CV.nuevas),
                    ("empujon", CV.empujon)):
        with pytest.raises(SystemExit):
            f(None, pathlib.Path("."))
        out = capsys.readouterr().out
        assert f"{modo}: la version {FMT.SENALES_VERSION} de las senales no trae" \
            in out, modo


def test_ablation_skips_a_variant_whose_signals_are_missing(tmp_path, capsys,
                                                             monkeypatch):
    """A variant naming a signal the version does not carry is skipped with its
    row; (a) and the rest still run."""
    src = tmp_path / "frag"
    for i in range(4):
        fr = _fragment(400, 40 + i, True, 100 * i)
        fr["meta"]["version"] = 9
        FMT.escribir_fragmento(src, i + 1, fr)
    monkeypatch.setattr(CA, "VARIANTES", (
        ("a", "todas", (), False),
        ("x", "sin una que no existe", ("no_existe",), False)))
    a = CA.argumentos([str(src), "--salida", str(tmp_path / "o"), "--pasos", "20",
                       "--lote", "256", "--prioridad", "0"])
    r = CA.ablacion(a, tmp_path / "o")
    out = capsys.readouterr().out
    assert ("fila corrector_ablacion (x) sin una que no existe: salteada, la "
            f"version {FMT.SENALES_VERSION} de las senales no trae no_existe") in out
    assert "x" not in r["variantes"] and "a" in r["variantes"]


def _tabla_estudio() -> dict:
    """Three captured steps: request 5 at steps 10 and 11, request 6 at step 11.
    Step 10 of request 5: ns 3, nb 7, emitted 70 71 72; its chain row 3 has the
    16 tokens 100..115 with the largest log p at 105 and the second at 109; row 4
    has 7 twice on top (tok2 must be another token)."""
    n = 3
    cand = np.broadcast_to(np.arange(100, 100 + K, dtype=np.int32),
                           (n, P, K)).copy()
    lp = np.full((n, P, K), -5.0, np.float32)
    lp[0, 3, 5], lp[0, 3, 9] = -0.1, -0.5
    cand[0, 4, :2] = 7
    lp[0, 4, :2] = -0.2
    lp[0, 4, 3] = -0.3
    emit = np.full((n, P + 1), -1, np.int32)
    emit[0, :3] = (70, 71, 72)
    emit[1, :2] = (80, 81)
    return {"orden": np.array([100, 101, 200]), "pedido": np.array([5, 5, 6]),
            "paso": np.array([10, 11, 11]), "ns": np.array([3, 2, 1]),
            "nb": np.array([7, 7, 7]), "cand": cand, "lp": lp, "emit": emit,
            "bono": np.zeros(n, bool)}


def test_token_study_links_the_previous_step_by_hand():
    """Position j of step t + 1 takes chain row i = ns + j of step t of the same
    request (paso - 1): j = 0 -> row 3 (tok1 105, tok2 109), j = 1 -> row 4 (tok1
    7, tok2 the next distinct token), j = 4 -> i = 7 >= nb: nothing; x is the
    anchor (step t's last emitted, 72) at j = 0 and the emitted j - 1 after; a
    request with no previous step has nothing and a reserved x at j = 0."""
    T = _tabla_estudio()
    pos = {"orden": np.array([101, 101, 101, 200]), "j": np.array([0, 1, 4, 0]),
           "cand": np.broadcast_to(np.arange(100, 100 + K), (4, K)).copy()}
    e = CA.enlazar(pos, T)
    assert e["tok1"].tolist() == [105, 7, CA.NO_HAY, CA.NO_HAY]
    assert e["tok2"].tolist() == [109, 103, CA.NO_HAY, CA.NO_HAY]
    # j = 4 here has no emitted j - 1 (only 2 emitted): reserved, like the
    # request with no previous step
    assert e["x"].tolist() == [72, 80, CA.NO_HAY, CA.NO_HAY]
    assert e["emit"].tolist() == [80, 81, -1, -1]
    c = e["cuentas"]
    assert c["sin_paso_anterior"] == 1 and c["anterior_sin_cola"] == 1
    assert c["con_fuente"] == 2 and c["j0_sin_ancla"] == 1


def test_token_study_hash_and_acceptance_match_the_trainer(tmp_path):
    """Table slots are deterministic and the pair hash is not symmetric; the
    study's acceptance in torch is ``CV._adelante``'s for the same g."""
    a = np.array([5, 7, CA.NO_HAY])
    assert (CA._hash(a, 18) == CA._hash(a.copy(), 18)).all()
    assert (CA._hash(a, 18) < (1 << 18)).all() and (CA._hash(a, 18) >= 0).all()
    assert CA._hash(np.array([5]), 20, np.array([7]))[0] != \
        CA._hash(np.array([7]), 20, np.array([5]))[0]
    pos, _ = _pos(tmp_path, _fragment(40, 3, True, 0))
    w = FMT.cero(2)
    w["w2"][:] = 0.3
    W = {k: torch.tensor(v) for k, v in w.items()}
    b = CV._tomar(pos, np.arange(64))
    ref, _, _ = CV._adelante(W, b, {}, 1.0, 1.0, {})
    g = CA._recortar(torch.from_numpy(CV.g_de(w, b)), b)
    torch.testing.assert_close(CA.acep_torch(g, b), ref, atol=1e-5, rtol=1e-5)
