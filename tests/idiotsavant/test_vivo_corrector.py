# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the draft candidate corrector (DFlash2-plus stage 2).

Synthetic data with known answers:

* ``test_list_signals``: the per-request list (LRU of N distinct tokens, special
  tokens skipped) gives the expected in-list flag, count, distance, Qwen4 flag and
  successor.
* ``test_dataset_rows``: a three-step request through ``armar_captura`` yields the
  expected positions, labels, list signals at proposal time and the score without
  the served push (``s_sin`` equals the penalized unary exactly).
* ``test_initial_equals_fixed_push``: before training, the corrector delta is
  exactly ``beta[segment] * in_list`` (linear and MLP).
* ``test_training_recovers_push``: labels sampled from ``softmax(s + beta_t *
  in_list)`` plus a 10 % "none" rate; training from zero recovers the push per
  segment, the none rate and the oracle likelihood.
* ``test_list_mass_signal``: the list-mass signals on a hand-computed case.
* ``test_acceptance_helpers``: first-token acceptance and the block-rule judge on
  hand-computed cases.

Run through the panel: ``lanzar_q4.py pruebas --tanda vivo_corrector --cpu --fondo``.
"""

from __future__ import annotations

import pathlib
import sys
import types

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

from vivo import corrector_datos as CD  # noqa: E402
from vivo import corrector_entrenar as CE  # noqa: E402
from vivo import leer  # noqa: E402

torch = pytest.importorskip("torch")

K = 16


def test_list_signals():
    lst = CD.Lista(3)
    text = [101, 105, 101, CD.ESPECIALES + 3, 102, 103]
    for t, tok in enumerate(text):
        lst.emitir(tok, t, qwen=(t == 1))
    # LRU with N = 3 over distinct non-special tokens: 105 was evicted
    assert list(lst.d) == [101, 102, 103]
    en, veces, d, qw, sig = lst.mirar(np.array([[101, 105, 103, 102]]), a=5)
    assert en.tolist() == [[True, False, True, True]]
    assert veces.tolist() == [[2, 0, 1, 1]]
    assert d.tolist() == [[3, -1, 0, 1]]
    assert qw.tolist() == [[False, False, False, False]]
    # 101 was last followed by the special token, 102 by 103; 103 not followed yet
    assert sig.tolist() == [[CD.ESPECIALES + 3, -1, -1, 103]]


def _synthetic_run():
    P = 3
    R = 3
    meta_dt = [("t_ns", "<i8"), ("paso", "<i8"), ("pedido", "<i4"), ("tramo", "u1"),
               ("grupo", "u1"), ("tau", "<f4", (P,)), ("temp", "<f4"),
               ("top_k", "<i4"), ("top_p", "<f4"), ("min_p", "<f4"), ("rep", "<f4"),
               ("frec", "<f4"), ("pres", "<f4"), ("n_prop", "u1"), ("n_acept", "u1"),
               ("n_emit", "u1")]
    meta = np.zeros(R, meta_dt)
    meta["t_ns"] = 2_000_000_000
    meta["paso"] = [10, 11, 12]
    meta["tramo"] = 2
    meta["tau"] = 1.0
    meta["temp"] = 0.5
    meta["top_k"] = -1
    meta["top_p"] = 1.0
    meta["rep"] = 1.05
    meta["n_prop"] = P
    meta["n_acept"] = [1, 3, 0]
    meta["n_emit"] = [2, 4, 1]
    emit = np.full((R, P + 1), -1, np.int32)
    emit[0, :2] = [101, 105]
    emit[1, :4] = [101, 102, 103, 104]
    emit[2, :1] = [200]
    cand = np.broadcast_to(np.arange(100, 116, dtype=np.int32), (R, P, K)).copy()
    u = np.linspace(4.0, 0.25, K).astype(np.float32)            # fp16 exact
    unary = np.broadcast_to(u, (R, P, K)).copy()
    mb = np.zeros((R, P, K), np.float32)
    mb[:, :, [1, 5]] = 0.5                                       # served push
    pen_prompt = np.zeros((R, P, K), np.uint8)
    pen_prompt[:, :, :6] = 1   # every emitted candidate
    pares = np.broadcast_to((unary + mb)[:, :, None, :], (R, P, K, K)) \
        .astype(np.float16)
    flag = pen_prompt != 0
    punt = np.where(flag, (unary + mb) / np.float32(1.05), unary + mb) \
        .astype(np.float32)
    datos = {
        "meta": meta, "cand": cand, "pares": pares, "punt": punt,
        "borr": np.full((R, P), 101, np.int32), "emit": emit,
        "pen_prompt": pen_prompt, "pen_cuenta": np.zeros((R, P, K), np.int16),
        "unario": (unary + mb).astype(np.float16),
        "mem_beta": mb, "obj_emit": np.zeros((R, P + 1), np.float32),
        "obj_lse": np.ones((R, P + 1), np.float32),
        "obj_cand_lp": np.full((R, P, K), -3.0, np.float32),
    }
    lote = leer.Lote(datos, np.stack([np.zeros(R), np.arange(R)], 1).astype(np.int64))
    run = types.SimpleNamespace(
        posiciones=P, ruta=pathlib.Path("synthetic"),
        ficha={"capturas": [{"inicio": 0.0, "fin": 1e12}]},
        lote=lambda nombres: lote,
        pedidos=lambda: [{"indice": 0, "tokens_salida": 8, "entrada": 1.0}])
    return run, unary, flag


def test_dataset_rows():
    run, unary, flag = _synthetic_run()
    args = types.SimpleNamespace(min_tokens=1, incluir_inexactos=False, n_lista=3)
    cuentas: dict = __import__("collections").Counter()
    d = CD.armar_captura(run, 0, args, cuentas, [])
    # row 0: j 0,1 verified, j 2 from row 1's text; row 1: j 0..2; row 2: j 0 (none)
    assert d["fila"].tolist() == [0, 0, 0, 1, 1, 1, 2]
    assert d["j"].tolist() == [0, 1, 2, 0, 1, 2, 0]
    assert d["verificada"].tolist() == [True, True, False, True, True, True, True]
    assert d["y"].tolist() == [1, 5, 1, 1, 2, 3, CD.NINGUNO]
    assert d["exacto"].all()
    # score without push: the penalized unary, exactly
    want = CD.B.penalizar(unary[0, 0][None], flag[0, 0][None],
                          np.zeros((1, K), np.int64), np.float32([1.05]),
                          np.float32([0.0]), np.float32([0.0]))[0]
    np.testing.assert_allclose(d["s_sin"], np.broadcast_to(want, (7, K)), rtol=0,
                               atol=1e-5)
    assert (d["emp_serv"][:, [1, 5]] > 0).all()
    # row 1 (anchor 105): 101 in list at distance 1, 105 at 0 and emitted by Qwen4
    r1 = 3
    assert d["en_lista"][r1].nonzero()[0].tolist() == [1, 5]
    assert d["d"][r1, 1] == 1 and d["d"][r1, 5] == 0
    assert d["qwen"][r1, 5] and not d["qwen"][r1, 1]
    # row 1, j 1: previous true token 101 was last followed by 105
    assert d["suc"][r1 + 1].nonzero()[0].tolist() == [5]
    assert not d["suc"][r1].any()
    # row 2 (anchor 104), N = 3: list holds 102, 103, 104
    assert d["en_lista"][6].nonzero()[0].tolist() == [2, 3, 4]
    assert d["qwen"][6, 4] and d["veces"][6, 2] == 1
    # pair term of the selector: pares - unario (both carry the push), zero here
    assert np.array_equal(d["par"], np.zeros_like(d["par"]))
    # match length: text 101 105 101 102 ...; row 1 j 1 (after 101): only 105
    # ever followed 101 before, so L = 1 for candidate 105 and 0 for the rest
    want_l = np.zeros(K, np.int8)
    want_l[5] = 1
    assert np.array_equal(d["largo"][4], want_l) and d["largo_x"][4] == 0
    assert not d["largo"][3].any() and not d["largo"][0].any()
    # p registered only on the verified prefix
    assert np.isnan(d["cand_lp"][2]).all() and np.isfinite(d["cand_lp"][0]).all()


def _synthetic_set(M, P, beta, none_rate, seed):
    rng = np.random.default_rng(seed)
    d = {
        "s_sin": rng.normal(0, 2, (M, K)).astype(np.float32),
        "tau": np.ones(M, np.float32), "temp": np.ones(M, np.float32),
        "en_lista": rng.random((M, K)) < 0.3,
        "veces": rng.integers(0, 5, (M, K)).astype(np.uint16),
        "d": rng.integers(0, 300, (M, K)).astype(np.int32),
        "qwen": rng.random((M, K)) < 0.5, "suc": rng.random((M, K)) < 0.05,
        "tramo": rng.integers(0, 3, M).astype(np.uint8),
        "j": rng.integers(0, P, M).astype(np.uint8), "_P": P,
    }
    lg = d["s_sin"] + np.asarray(beta)[d["tramo"]][:, None] * d["en_lista"]
    q = np.exp(lg - lg.max(-1, keepdims=True))
    q /= q.sum(-1, keepdims=True)
    y = (q.cumsum(-1) > rng.random(M)[:, None]).argmax(-1)
    y = np.where(rng.random(M) < none_rate, CE.NINGUNO, y)
    d["y"] = y.astype(np.uint8)
    return d, lg


@pytest.mark.parametrize("tipo,oculta", [("lineal", 8), ("mlp", 8), ("mlp", (8, 4))])
def test_initial_equals_fixed_push(tipo, oculta):
    d, _ = _synthetic_set(2000, 2, (1.0, 1.0, 2.0), 0.1, 1)
    S = CE.senales(d, np.arange(2000))
    T = CE._tensores(S, d["y"], "cpu")
    m = CE.crear(tipo, 2, [1.0, 1.0, 2.0], oculta, np.zeros(6, np.float32), 0, "cpu")
    dl, pn = CE.predecir(m, T)
    want = np.asarray([1.0, 1.0, 2.0], np.float32)[S["tramo"]][:, None] * S["en"]
    assert np.array_equal(dl, want)
    np.testing.assert_allclose(pn, 0.5)


def test_training_recovers_push():
    beta = (0.5, 1.5, 2.5)
    d, lg = _synthetic_set(60000, 2, beta, 0.1, 2)
    tr, ev = np.arange(40000), np.arange(40000, 60000)
    Se, Sv = CE.senales(d, tr), CE.senales(d, ev)
    b0 = CE.tasa_ninguno(d["y"][tr].astype(np.int64), Se["ctx"], 6)
    m = CE.crear("lineal", 2, [0.0] * 3, 8, b0, 0, "cpu")
    CE.entrenar(m, CE._tensores(Se, d["y"][tr], "cpu"), 800, 8192, 0.05, 0)
    dl, pn = CE.predecir(m, CE._tensores(Sv, d["y"][ev], "cpu"))
    y = d["y"][ev].astype(np.int64)
    fit = np.nanmean(CE._nll16(Sv["s"] + dl, Sv["esc"], y))
    oracle = np.nanmean(CE._nll16(lg[ev], Sv["esc"], y))
    base = np.nanmean(CE._nll16(Sv["s"], Sv["esc"], y))
    assert fit - oracle < 0.01 < base - oracle
    # push recovered per segment: in-list minus not-in-list delta in each row
    en = Sv["en"] > 0
    for t, b in enumerate(beta):
        s = (Sv["tramo"] == t) & en.any(-1) & (~en).any(-1)
        dif = (np.where(en, dl, 0).sum(-1) / np.maximum(en.sum(-1), 1)
               - np.where(~en, dl, 0).sum(-1) / np.maximum((~en).sum(-1), 1))[s]
        assert abs(dif.mean() - b) < 0.2, (t, dif.mean(), b)
    assert abs(pn.mean() - 0.1) < 0.02


@pytest.mark.parametrize("loss", ["acept", "kl", "valor"])
def test_acceptance_loss_trains(loss):
    """The acceptance loss (sum_k min(p, q) against the registered target p), the
    soft-target KL and the per-candidate log p regression all raise the expected
    acceptance on unseen rows when p carries the list push the draft lacks,
    starting from zero."""
    beta = (0.5, 1.5, 2.5)
    d, lg = _synthetic_set(30000, 2, beta, 0.0, 3)
    lp = lg - lg.max(-1, keepdims=True)
    d["cand_lp"] = (lp - np.log(np.exp(lp).sum(-1, keepdims=True))).astype(
        np.float32)
    d["cand"] = np.tile(np.arange(K), (len(lg), 1))
    tr, ev = np.arange(20000), np.arange(20000, 30000)
    Se, Sv = CE.senales(d, tr), CE.senales(d, ev)
    b0 = np.zeros(6, np.float32)
    m = CE.crear("lineal", 2, [0.0] * 3, 8, b0, 0, "cpu")
    hist = CE.entrenar(m, CE._tensores(Se, d["y"][tr], "cpu"), 300, 4096, 0.05, 0,
                       tipo=loss)
    assert hist[-1] < hist[0]
    dl, _ = CE.predecir(m, CE._tensores(Sv, d["y"][ev], "cpu"))
    lq0 = CE._log_softmax(Sv["s"])
    lq1 = CE._log_softmax(Sv["s"] + dl)
    a0 = CE.acept0(lq0, d["cand_lp"][ev], d["cand"][ev]).mean()
    a1 = CE.acept0(lq1, d["cand_lp"][ev], d["cand"][ev]).mean()
    best = CE.acept0(d["cand_lp"][ev], d["cand_lp"][ev], d["cand"][ev]).mean()
    assert a1 > a0 + 0.5 * (best - a0), (a0, a1, best)


def test_beta_times_t_base():
    """With ``por_t`` the untrained corrector adds beta * T to in-list scores."""
    d, _ = _synthetic_set(500, 2, (1.0, 1.0, 2.0), 0.1, 4)
    d["temp"] = np.full(500, 0.5, np.float32)
    S = CE.senales(d, np.arange(500))
    m = CE.crear("lineal", 2, [1.0, 1.0, 2.0], 8, np.zeros(6, np.float32), 0,
                 "cpu", True)
    dl, _ = CE.predecir(m, CE._tensores(S, d["y"], "cpu"))
    want = 0.5 * np.asarray([1.0, 1.0, 2.0], np.float32)[S["tramo"]][:, None]
    np.testing.assert_allclose(dl, want * S["en"], rtol=1e-6)


def test_base_from_variant_name():
    """The fixed base is read from any trained variant name, with or without
    extra words in the loss part and suffixes after the base."""
    assert CE.base_de("mlp_acept_beta_tauT") == "beta_tauT"
    assert CE.base_de("mlp_llenar_suave_beta_tauT") == "beta_tauT"
    assert CE.base_de("lineal_acept_beta_T_r3") == "beta_T"
    assert CE.base_de("mlp_pasos_beta_tauT_p0") == "beta_tauT"
    assert CE.base_de("mlp_cuantil0.3_beta") == "beta"
    assert CE.base_de("lineal_ce_cero") == "cero"
    assert CE.base_de("sin") is None


def test_previous_position_signals():
    """Signals at j come from the draft's own choice (prop) at j - 1 of the same
    step, never from the label; j = 0 is the neutral real-prefix row."""
    s = np.zeros((4, K), np.float32)
    s[0, 3] = np.log(8.0)  # q at j 0: 8/23 on candidate 3, 1/23 elsewhere
    s[1, 2] = 50.0
    d = {"s_sin": s, "tau": np.ones(4, np.float32), "temp": np.ones(4, np.float32),
         "prop": np.array([3, 2, 0, 0], np.int8),
         "en_lista": np.zeros((4, K), bool), "suc": np.zeros((4, K), bool),
         "j": np.array([0, 1, 2, 1], np.uint8),
         "fila": np.array([7, 7, 7, 9], np.int64),
         "y": np.array([0, 0, 0, 0], np.uint8)}
    d["en_lista"][0, 3] = True
    X = CE.senales_anterior(d)
    lq0 = np.log(8 / 23)
    assert X[0].tolist() == [0, 0, 0, 0, 0, 0, 1]
    np.testing.assert_allclose(X[1, [0, 3, 5, 6]], [lq0 / 10, 1, lq0 / 10, 0],
                               rtol=1e-5)
    np.testing.assert_allclose(X[1, 1], 8 / 23, rtol=1e-5)
    # j 2: chosen at j 1 had q ~ 1, the chain sum keeps log q of j 0
    np.testing.assert_allclose(X[2, [0, 1, 5]], [0, 1, lq0 / 10], atol=1e-5)
    # step 9 has no j 0 row: everything zero
    assert not X[3].any()
    d2 = dict(d, y=np.array([5, 5, 5, 5], np.uint8))
    assert np.array_equal(CE.senales_anterior(d2), X)
    d["par"] = np.full((4, K), 2.0, np.float32)
    sel = np.arange(4)
    full = CE._extra_anterior(d, X, sel)
    assert full.shape == (4, K, len(CE.SENALES_ANTERIOR) + 1)
    assert np.array_equal(CE._extra_anterior(d, X, sel, "conf"), full[..., :-1])
    assert np.array_equal(CE._extra_anterior(d, X, sel, "par"), full[..., -1:])
    np.testing.assert_allclose(full[..., -1], 0.2)


def test_layer_comparisons():
    u = "mlp_acept_beta_tauT"
    v = {k: None for k in (u, u + "_ant", u + "_p0", u + "_p012", u + "_p12b_ant",
                           u + "_p12b_cad", "lineal_acept_beta_tauT")}
    assert CE.refs_capas(u + "_p12b_cad_ant", v) == [
        u + "_p12b_cad", u + "_p12b_ant", u, u + "_p0", u + "_p012",
        "lineal_acept_beta_tauT", u + "_ant"]
    assert CE.refs_capas(u + "_ant", v) == [u]
    assert CE.base_de(u + "_p12u_cad_ant") == "beta_tauT"


def _tiny_set(tmp_path):
    run, _, _ = _synthetic_run()
    args = types.SimpleNamespace(min_tokens=1, incluir_inexactos=False, n_lista=3)
    d0 = CD.armar_captura(run, 0, args, __import__("collections").Counter(), [])
    partes = []
    for i in range(60):
        x = {k: v.copy() for k, v in d0.items()}
        x["fila"] += 10 * i
        x["pedido"][:] = i
        x["captura"][:] = i % 3
        x["prop"] = np.where(x["prop"] < 0, 1, x["prop"]).astype(np.int8)
        partes.append(x)
    d = {k: np.concatenate([p[k] for p in partes]) for k in d0}
    np.savez(tmp_path / "conjunto.npz", **d)
    (tmp_path / "resumen.json").write_text('{"capturas": ["a", "b", "c"]}')


def test_main_runs_position_layers(tmp_path):
    """End to end on a tiny tiled set: per-position layers (rest from the fixed
    base, from the single layer, shared), chained or not, with and without the
    previous-position signals; every variant reaches the report."""
    _tiny_set(tmp_path)
    CE.main([str(tmp_path / "conjunto.npz"), "--nombre", "t", "--modelos",
             "lineal,mlp", "--perdidas", "acept", "--inicios", "beta_tauT",
             "--pasos", "3", "--lote", "64", "--sin-mitades", "--sin-terminos",
             "--anterior", "--por-j", "--anterior-versiones",
             "ant,conf,par,par+largo+largov+sig",
             "--por-posicion-perdidas", "acept",
             "--por-posicion-cortes", "0,1/1,2:bu", "--por-posicion-cadena",
             "no,si", "--anterior-cortes", "1,2:bu", "--solo-particiones", "0"])
    inf = __import__("json").loads(
        (tmp_path / "entrenos" / "t" / "informe.json").read_text())
    var = inf["particiones"]["a_a_resto"]["variantes"]
    u = "mlp_acept_beta_tauT"
    for k in (u, u + "_ant", u + "_conf", u + "_par", u + "_par_largo_largov_sig",
              u + "_p01", u + "_p01_cad", u + "_p12b",
              u + "_p12u_cad_ant", "lineal_acept_beta_tauT"):
        assert k in var, k
    assert "resto_a_a" not in inf["particiones"]
    assert "tercil_anterior" in inf
    pr = inf["particiones"]["a_a_resto"]["primero"]
    assert pr["cota/todos"]["todas"]["exactitud"] == 1.0
    assert pr[u + "_p12b/todos"]["todas"]["n"] > 0


def test_main_hidden_sizes_and_overfit_judge(tmp_path):
    """``--ocultas``: each size is its own variant compared against the default
    hidden size (same loss, base and signals); the lineal one too. The train-set
    judge is reported next to the unseen one, and ``--fraccion-pedidos`` trains on
    fewer requests."""
    _tiny_set(tmp_path)
    CE.main([str(tmp_path / "conjunto.npz"), "--nombre", "t", "--modelos",
             "lineal,mlp", "--perdidas", "acept", "--inicios", "beta_tauT",
             "--pasos", "3", "--lote", "64", "--sin-mitades", "--sin-terminos",
             "--anterior", "--anterior-modelos", "lineal,mlp",
             "--anterior-versiones", "par", "--sin-base-sola",
             "--oculta", "8", "--ocultas", "8,4-4", "--juez-entrenamiento", "5",
             "--fraccion-pedidos", "0.5", "--solo-particiones", "0"])
    inf = __import__("json").loads(
        (tmp_path / "entrenos" / "t" / "informe.json").read_text())
    rep = inf["particiones"]["a_a_resto"]
    u = "mlp_acept_beta_tauT_par"
    assert set(rep["sobreajuste"]) == {u, u + "_o4x4", "lineal_acept_beta_tauT_par"}
    assert "mlp_acept_beta_tauT" not in rep["variantes"]
    for k in (u + "_o4x4", "lineal_acept_beta_tauT_par"):
        assert f"el_juez_menos_{u}" in rep["variantes"][k]["todos"], k
    d = np.load(tmp_path / "conjunto.npz")
    full = (d["captura"] == 0) & d["exacto"] & d["verificada"]
    assert 2 * rep["entrenar"] == full.sum()
    x = rep["sobreajuste"][u + "_o4x4"]
    assert x["filas"] > 0 and x["juez_base"] is not None


def test_train_judge_uses_whole_steps(tmp_path):
    """The train-set judge takes every valid row of the chosen requests: with only
    the verified rows (cut at the rejection) the judge keeps just the fully
    accepted steps, a biased sample."""
    _tiny_set(tmp_path)
    d = dict(np.load(tmp_path / "conjunto.npz"))
    d["_P"] = int(d["j"].max()) + 1
    valid = d["exacto"] & (d["captura"] == 0)
    se = np.flatnonzero(valid & d["verificada"])
    a = types.SimpleNamespace(semilla=0, juez_entrenamiento=5, dispositivo="cpu")
    jz = CE.juez_entrenamiento_prep(a, d, se, valid, [1.0, 1.0, 1.0])
    assert (~d["verificada"][jz["sel"]]).any()
    S = jz["S"]
    _, n_all = CE._juez(d, jz["sel"], S, S["s"])
    ver = d["verificada"][jz["sel"]]
    _, n_ver = CE._juez(d, jz["sel"][ver], {k: v[ver] for k, v in S.items()},
                        S["s"][ver])
    assert n_all > n_ver


def test_match_length_by_hand():
    """L only looks at earlier text; the window keeps only recent occurrences."""
    texto = np.array([1, 2, 3, 9, 1, 2, 3, 4, 1, 2, 3])
    L, Lv = CD.largos(texto, np.array([10, 7, 8]),
                      np.array([[9, 4, 3], [9, 1, 4], [1, 9, 4]]), ventana=5)
    # t = 10 (context 4 1 2): 3 followed (1, 2) before, (4, 1, 2) never
    assert L[0].tolist() == [0, 0, 2]
    # t = 7 (context 9 1 2 3): 9 followed (1, 2, 3) at 3, 4 tokens back
    assert L[1].tolist() == [3, 0, 0] and Lv[1].tolist() == [3, 0, 0]
    # t = 8 (context ... 4): 4 had never been followed before t = 8
    assert not L[2].any()
    L2, Lv2 = CD.largos(np.append(texto, 0), np.array([11]),
                        np.array([[9, 4, 5]]), ventana=5)
    assert L2[0].tolist() == [3, 3, 0] and Lv2[0].tolist() == [0, 3, 0]


def test_next_position_signals_by_hand():
    """Pair counts and what follows each candidate, from earlier text only; the
    real tokens at and after the position do not change them (no leak)."""
    texto = np.array([1, 2, 3, 9, 1, 2, 3, 4, 1, 2, 3, 5, 6])
    args = (np.array([10]), np.array([[3, 9]]))
    kw = {"siguientes": np.array([[4, 9, 7]]), "primeros": np.array([[9, 2]])}
    L, _, ex = CD.largos(texto, *args, **kw)
    assert L[0].tolist() == [2, 0]
    assert ex["veces"][0].tolist() == [2, 0]      # (2, 3) seen at 2 and 6
    assert ex["sig_n"][0].tolist() == [2, 0]      # 3 was followed by 9 and 4
    assert ex["sig_pri"][0].tolist() == [True, False]
    assert ex["sig_pri2"][0].tolist() == [True, False]   # (2, 3) then 9
    otro = texto.copy()
    otro[10:] = [7, 7, 7]
    L2, _, ex2 = CD.largos(otro, *args, **kw)
    assert np.array_equal(L, L2)
    for k in ex:
        assert np.array_equal(ex[k], ex2[k]), k
    pa = np.zeros((2, 3, K, K), np.float16)
    qm, en, ls = CD.senales_siguiente(pa, np.ones((2, 3), np.float32),
                                      np.ones(2, np.float32))
    np.testing.assert_allclose(qm[:, :2], 1 / K, rtol=1e-6)
    np.testing.assert_allclose(en[:, :2], 1.0, rtol=1e-6)
    assert not ls.any() and not qm[:, 2].any()


def test_match_length_counts(tmp_path):
    """The counting tool runs end to end and every stored successor has L >= 1."""
    from vivo import corrector_largos as CL

    run, _, _ = _synthetic_run()
    args = types.SimpleNamespace(min_tokens=1, incluir_inexactos=False, n_lista=3)
    d = CD.armar_captura(run, 0, args, __import__("collections").Counter(), [])
    out = CL.contar(d, ["a"])
    x = out["a todos j0"]
    assert x["control_l1"]["suc_sin_L1"] == 0
    assert sum(r["n"] for r in x["precision"].values()) == x["posiciones"]


def test_fill_rule_by_hand():
    """Fill rule: sort by pi, give each candidate q = v until the sum reaches 1
    (the last one gets what is left); leftover mass goes to the highest pi. With
    the true p (pi = 1 where p > 0, v = p) the acceptance equals the p mass."""
    q = CE.llenar(np.array([[0.9, 0.5, 0.2, 0.1]]),
                  np.array([[0.5, 0.3, 0.4, 0.1]]))
    np.testing.assert_allclose(q, [[0.5, 0.3, 0.2, 0.0]])
    q = CE.llenar(np.array([[0.2, 0.8]]), np.array([[0.3, 0.4]]))
    np.testing.assert_allclose(q, [[0.3, 0.7]])
    rng = np.random.default_rng(9)
    p = rng.dirichlet(np.ones(K), 50) * rng.uniform(0.5, 1.0, (50, 1))
    p[p < 0.03] = 0.0
    q = CE.llenar((p > 0).astype(float), p)
    np.testing.assert_allclose(q.sum(-1), 1.0)
    np.testing.assert_allclose(np.minimum(p, q).sum(-1), p.sum(-1), atol=1e-12)


def test_pi_v_quantile_losses_train():
    """The per-candidate losses (``pi``, ``v``, ``cuantil0.5``) go down when
    training on rows whose registered p carries the list push."""
    d, lg = _synthetic_set(8000, 2, (0.5, 1.5, 2.5), 0.0, 10)
    lp = lg - lg.max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    lp[np.exp(lp) < 0.01] = -np.inf          # filtered by the target
    d["cand_lp"] = lp.astype(np.float32)
    d["cand"] = np.tile(np.arange(K), (len(lg), 1))
    S = CE.senales(d, np.arange(8000))
    for loss in ("pi", "v", "cuantil0.5"):
        m = CE.crear("mlp", 2, [0.0] * 3, 8, np.zeros(6, np.float32), 0, "cpu")
        hist = CE.entrenar(m, CE._tensores(S, d["y"], "cpu"), 300, 2048, 0.05, 0,
                           tipo=loss)
        assert hist[-1] < hist[0], (loss, hist)


def test_position_value_matches_equation():
    """w_j times the probability of reaching j is the derivative of tokens per
    step, 1 + sum_k prod_{j<=k} a_j, with respect to a_j."""
    a = np.array([0.6, 0.7, 0.5, 0.8, 0.4, 0.9, 0.3])

    def tokens(a):
        return 1.0 + sum(np.prod(a[:k + 1]) for k in range(len(a)))

    w = CE.valor_posiciones(a)
    reach = np.concatenate([[1.0], np.cumprod(a)[:-1]])
    eps = 1e-6
    for j in range(len(a)):
        b = a.copy()
        b[j] += eps
        assert (tokens(b) - tokens(a)) / eps == pytest.approx(reach[j] * w[j],
                                                              rel=1e-4)
    np.testing.assert_allclose(CE.valor_posiciones(np.full(3, 0.5)),
                               [1.75, 1.5, 1.0])


def test_steps_loss_is_weighted_acceptance():
    """The ``pasos`` loss is minus the w-weighted mean of sum_k min(p, q)."""
    import torch

    rng = np.random.default_rng(8)
    lg = torch.tensor(rng.normal(size=(5, K)), dtype=torch.float32)
    p = torch.tensor(rng.dirichlet(np.ones(K), 5) * 0.9, dtype=torch.float32)
    p[4] = 0.0                              # all 16 filtered: no weight
    w = torch.tensor([2.5, 1.5, 0.9, 0.3, 7.0])
    y = torch.zeros(5, dtype=torch.int64)
    got = CE.perdida(lg, torch.zeros(5), y, p, "pasos", peso=w)
    acc = torch.minimum(p, torch.softmax(lg, -1)).sum(-1)
    want = -(acc[:4] * w[:4]).sum() / w[:4].sum()
    assert float(got) == pytest.approx(float(want), rel=1e-6)


def test_registered_p_filtered_is_zero():
    """A candidate the target's filters removed (log p = -inf) is registered with
    p = 0; only NaN means not registered."""
    d, _ = _synthetic_set(3, 2, (1.0, 1.0, 2.0), 0.0, 7)
    clp = np.full((3, K), np.log(1.0 / 32), np.float32)
    clp[0, 5] = -np.inf
    clp[1, :] = np.nan
    clp[2, 3] = np.nan
    d["cand_lp"], d["cand"] = clp, np.tile(np.arange(K), (3, 1))
    S = CE.senales(d, np.arange(3))
    assert S["pfull"].tolist() == [True, False, False]
    assert S["p"][0, 5] == 0 and S["pm"][0, 5] == 1
    assert S["pm"][1].sum() == 0 and S["pm"][2, 3] == 0


def test_beta_times_tau_t_base():
    """With scale ``tauT`` the untrained corrector's push is beta in log q units
    in every row (beta * tau * T added to the score, then divided by tau * T)."""
    d, _ = _synthetic_set(300, 2, (1.0, 1.0, 2.0), 0.1, 5)
    d["temp"] = np.full(300, 0.5, np.float32)
    d["tau"] = np.full(300, 0.4, np.float32)
    S = CE.senales(d, np.arange(300))
    m = CE.crear("lineal", 2, [1.0, 1.0, 2.0], 8, np.zeros(6, np.float32), 0,
                 "cpu", "tauT")
    dl, _ = CE.predecir(m, CE._tensores(S, d["y"], "cpu"))
    want = np.asarray([1.0, 1.0, 2.0], np.float32)[S["tramo"]][:, None] * S["en"]
    np.testing.assert_allclose(dl / S["esc"][:, None], want, rtol=1e-5)


def test_stacked_corrector_runs():
    """The two-stage, two-round stacked corrector trains on disjoint request
    halves and adds both rounds as variants with one score per candidate."""
    d, lg = _synthetic_set(4000, 2, (0.5, 1.5, 2.5), 0.0, 6)
    lp = lg - lg.max(-1, keepdims=True)
    d["cand_lp"] = (lp - np.log(np.exp(lp).sum(-1, keepdims=True))).astype(
        np.float32)
    d["cand"] = np.tile(np.arange(K), (len(lg), 1))
    d["pedido"] = np.arange(4000) // 100
    se, sv = np.arange(3000), np.arange(3000, 4000)
    Se, Sv = CE.senales(d, se), CE.senales(d, sv)
    Te = CE._tensores(Se, d["y"][se], "cpu")
    Tv = CE._tensores(Sv, d["y"][sv], "cpu")
    a = types.SimpleNamespace(semilla=0, apilada="mlp", oculta=8, pasos=50,
                              lote=512, lr=0.05, lambda_ce=0.1,
                              dispositivo="cpu", apilada_prediccion="kl")
    var: dict = {}
    rep = CE.apilada(a, d, se, Te, Tv, Sv, np.zeros(6, np.float32), 2,
                     [1.0, 1.0, 2.0], "beta_tauT", "t", var)
    assert set(var) == {"apilada1_acept_beta_tauT", "apilada2_acept_beta_tauT"}
    assert rep["mitad1"] + rep["mitad2"] == len(se)
    for sp, pn in var.values():
        assert sp.shape == (len(sv), K) and np.isfinite(sp).all()
        assert pn.shape == (len(sv),)


def test_acceptance_helpers():
    p = np.log(np.full((1, K), 1.0 / K))
    cand = np.arange(K)[None]
    assert CE.acept0(p, p, cand)[0] == pytest.approx(1.0)
    # block rule: rho = 1, 1 -> E[L] = 2; rho = 0.5 then 1 -> 0.5 + 0.5
    fila = np.array([0, 0, 1, 1])
    j = np.array([0, 1, 0, 1])
    lqx = np.log(np.array([0.4, 0.2, 0.2, 0.3]))
    lpx = np.log(np.array([0.4, 0.2, 0.4, 0.3]))
    y = np.zeros(4, np.int64)
    f, el = CE.juez_block(fila, j, lqx, lpx, y, np.full(4, 2))
    assert f.tolist() == [0, 1]
    np.testing.assert_allclose(el, [2.0, 1.0])
    # a row whose text stops before n_prop - 1 without leaving the 16 is skipped
    f, _ = CE.juez_block(fila[:3], j[:3], lqx[:3], lpx[:3], y[:3], np.full(3, 2))
    assert f.tolist() == [0]


def test_list_mass_signal():
    """``lista_masa`` is the draft probability (no push) on in-list candidates,
    only on those candidates; ``lista_lmasa`` is its clipped log / 10."""
    s = np.zeros((2, K), np.float32)
    s[0, 0] = np.log(3.0)          # row 0: q = 3/18 on cand 0, 1/18 on the rest
    s[1, 0] = 30.0                 # row 1: almost all mass outside the list
    en = np.zeros((2, K), bool)
    en[0, [0, 1]] = True
    en[1, 5] = True
    d = {"s_sin": s, "tau": np.ones(2, np.float32), "temp": np.ones(2, np.float32),
         "en_lista": en, "veces": np.zeros((2, K), np.uint16),
         "d": np.zeros((2, K), np.int32), "qwen": np.zeros((2, K), bool),
         "suc": np.zeros((2, K), bool), "tramo": np.zeros(2, np.uint8),
         "j": np.zeros(2, np.uint8), "_P": 1}
    X = CE.senales(d, np.arange(2))["X"]
    im = CE.SENALES.index("lista_masa")
    il = CE.SENALES.index("lista_lmasa")
    np.testing.assert_allclose(X[0, [0, 1], im], 4.0 / 18.0, rtol=1e-5)
    assert (X[0, 2:, im] == 0).all() and (X[0, 2:, il] == 0).all()
    np.testing.assert_allclose(X[0, 0, il], np.log(4.0 / 18.0) / 10, rtol=1e-5)
    # row 1: mass ~ e^-30, the log is clipped at -10
    np.testing.assert_allclose(X[1, 5, il], -1.0, rtol=1e-6)
    assert X[1, 5, im] < 1e-10
