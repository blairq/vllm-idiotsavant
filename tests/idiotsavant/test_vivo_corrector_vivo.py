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


def _fragment(n: int, seed: int, signal: bool, first_request: int, H: int = 0,
              other_group: float = 0.0) -> dict:
    """Steps with s ~ N(0, 1) and one list flag (signal 1, ``en_lista``); the Qwen4 p
    is softmax(s + 2.5 * flag) with signal, or with an unrelated random flag. ``H``:
    adds the draft state field ``h`` (bf16 bits); ``other_group``: that fraction of
    rows comes from the control group."""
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
    assert r["control_max"] == 0.0 and r["control_fuera"] == 0 and r["control_n"] > 0


def test_partial_and_rotated_fragments_are_skipped(tmp_path):
    FMT.escribir_fragmento(tmp_path, 1, _fragment(20, 2, True, 0))
    FMT.escribir_fragmento(tmp_path, 2, _fragment(20, 3, True, 10))
    (tmp_path / "000003.parcial").mkdir()
    (tmp_path / "000002" / "cand.npy").unlink()     # rotated away while reading
    lec = CV.Lector(tmp_path)
    frs = lec.nuevos()
    assert [f["_numero"] for f in frs] == [1] and lec.salteados == 1
    assert lec.nuevos() == []


def test_control_tolerates_f16_only():
    w = FMT.cero(4, escala=1.0)
    w["w2"][:] = 0.7
    w["b2"][:] = 0.3
    z = np.random.default_rng(0).standard_normal((500, K, FMT.ENTRADA))
    g = CV.g_de(w, z.astype(np.float32), 3.0)
    biggest, out = CV.control_g(g.astype(np.float16), g)
    assert 0 < biggest < 5e-3 and out == 0
    _, out = CV.control_g((g + 0.05).astype(np.float16), g)
    assert out > 0


class _Engine:
    """Fake ``/vivo/estado`` + ``/vivo/corrector`` (loads fail with ``falla``)."""

    def __init__(self):
        self.corrector = {"usar": 0, "ranuras": {}}
        self.posts: list[dict] = []
        self.falla: int | None = None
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
                if "ranura" in body:
                    if eng.falla:
                        return self._reply(eng.falla, {"error": "no"})
                    eng.corrector["ranuras"][str(body["ranura"])] = {
                        "version": body["version"], "archivo": body["archivo"]}
                elif "usar" in body:
                    eng.corrector["usar"] = body["usar"]
                self._reply(200, {})

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"


@pytest.fixture
def engine():
    e = _Engine()
    yield e
    e.srv.shutdown()


def _live_cycle(tmp_path, engine, H=0, extra=()):
    src = tmp_path / "frag"
    for i in range(3):
        FMT.escribir_fragmento(src, i + 1, _fragment(1000, 20 + i, True, 100 * i, H))
    a = CV.argumentos(["--salida", str(tmp_path / "out"), "--pasos", "300",
                       "--lote", "2048", "--minimo", "50", "--lr", "0.03", *extra])
    (tmp_path / "out").mkdir()
    ciclo = CV.Ciclo(a, tmp_path / "out", CV.Servidor(engine.url, [], clave="x"))
    return ciclo, CV.Lector(src).nuevos()


def test_service_read_from_engine_and_free_slot(tmp_path, engine):
    """The served version/slot come from /vivo/estado (also when the engine changes
    it between cycles); the new weights go to the slot not in service."""
    ciclo, frs = _live_cycle(tmp_path, engine)
    assert (ciclo.ranura_serv, ciclo.version_serv, ciclo.serv) == (0, 0, None)
    w7 = FMT.cero(9)
    FMT.escribir_pesos(tmp_path / "v7.safetensors", w7, 7)
    engine.corrector = {"usar": 2, "ranuras": {"2": {
        "version": 7, "archivo": str(tmp_path / "v7.safetensors")}}}
    r = ciclo.correr(ciclo.agregar(frs))
    assert r["decision"] == "cargado en la ranura 1", r
    assert r["version"] == ciclo.version_serv == 8 and ciclo.ranura_serv == 1
    load, use = engine.posts[-2:]
    assert load["ranura"] == 1 and load["version"] == 8
    assert set(load["prueba"]) == {"nueva", "anterior", "filas", "margen"}
    assert use == {"usar": 1} and engine.corrector["usar"] == 1


def test_failed_load_keeps_service_and_version(tmp_path, engine):
    ciclo, frs = _live_cycle(tmp_path, engine)
    engine.falla = 500
    r = ciclo.correr(ciclo.agregar(frs))
    assert r["decision"] == "carga fallida: 500 (ranura 1)", r
    assert (ciclo.version_serv, ciclo.ranura_serv, ciclo.serv) == (0, 0, None)
    assert r["version"] == 0 and engine.corrector["usar"] == 0
    engine.falla = None
    r = ciclo.correr(0)
    assert r["decision"] == "cargado en la ranura 1", r
    assert engine.posts[-2]["version"] == 1 and ciclo.version_serv == 1
    assert isinstance(engine.posts[-2]["prueba"]["margen"], float)


def test_other_group_rows_are_dropped(tmp_path):
    """Rows outside the live group carry stale x and g: they never reach training."""
    fr = _fragment(200, 4, True, 0, other_group=0.5)
    FMT.escribir_fragmento(tmp_path, 1, fr)
    pos = CV.posiciones(CV.juntar(CV.Lector(tmp_path).nuevos()))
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


def test_state_layer_starts_at_zero():
    w = CV.inicial(0, 16, 4, 8)
    z = np.ones((5, K, FMT.ENTRADA), np.float32)
    h = np.ones((5, 8), np.float32)
    assert w["A"].any() and not CV.g_de(w, z, 3.0, h).any()


def test_live_state_from_engine_and_hidden_cap(tmp_path, engine):
    """The engine's ``estado_max`` turns on format 2 with h in the capture; a hidden
    size above the engine's maximum stops the trainer."""
    engine.corrector = {"usar": 0, "ranuras": {}, "estado_max": 4, "oculta_max": 64}
    ciclo, frs = _live_cycle(tmp_path, engine, H=8)
    r = ciclo.correr(ciclo.agregar(frs))
    assert r["decision"] == "cargado en la ranura 1", r
    w = FMT.leer_pesos(pathlib.Path(r["archivo"]).read_bytes())
    assert (w["formato"], w["estado"], w["H"]) == (2, 4, 8)
    with pytest.raises(SystemExit):
        _live_cycle(tmp_path / "b", engine, extra=("--oculta", "128"))
