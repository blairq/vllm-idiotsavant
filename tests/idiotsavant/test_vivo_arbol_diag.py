# SPDX-License-Identifier: Apache-2.0
"""CPU tests for ``vivo/arbol_diag.py --politicas`` (offline value of tree-shape
policies over a capture):

* the whole call runs on a synthetic tree fragment written with the engine's
  writer, prints every policy row, and its control closes: with no leaf at the cut,
  the expected tokens per step of the served shape equal the emitted ones;
* the value of a shape past a fully accepted served chain is the hand-computed
  imputation (``valor_politica``).

Run through the panel: ``lanzar_q4.py pruebas test_vivo_arbol_diag.py --cpu --fondo``.
"""

from __future__ import annotations

import pathlib
import re
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

from vivo import arbol_diag as AD  # noqa: E402

FMT = AD.FMT
K, P, D = FMT.K, FMT.P, FMT.D
RESPUESTA = AD.TRAMOS.index("respuesta")


def _tree_fragment(n: int, seed: int, leaf_at_cut: bool = False) -> dict:
    """Answer-segment steps at T = 1 with a served shape from ``FORMAS``; the
    captured nb is P (the draft length, as the engine writes it) and the served
    chain has P - leaves nodes; tau uniform in 0..chain, ns = tau + 1, the Qwen4 row
    verified for j < ns. Without ``leaf_at_cut`` a shape with a leaf at the cut is
    replaced by the chain. With it, that leaf is evaluated and accepted one time in
    three (``hoja_origen`` BONO at tau, ``origen`` BONO at tau + 1, the chain index
    in ``idx_cadena``, ns = tau + 2)."""
    AQ = AD._arbol_q4()
    rng = np.random.default_rng(seed)
    meta = np.zeros(n, FMT.META)
    meta["pedido"] = np.arange(n) // 20
    meta["paso"] = np.arange(n)
    meta["tramo"] = RESPUESTA
    meta["temp"] = 1.0
    meta["tau"] = 1.0
    meta["rep"] = 1.0
    meta["minp_mult"] = 1.0
    meta["top_k"] = -1
    meta["top_p"] = 1.0
    meta["tope"] = 3.0
    s = (rng.standard_normal((n, P, K)) * 2.0).astype(np.float32)
    lg = s + rng.standard_normal((n, P, K)).astype(np.float32)
    lp = (lg - np.log(np.exp(lg).sum(-1, keepdims=True))).astype(np.float32)
    z = np.zeros
    hoja_tok = np.full((n, P), -1, np.int32)
    hoja_idx = np.full((n, P), -1, np.int8)
    hoja_origen = z((n, P), np.uint8)
    hoja_eval = z((n, P), np.uint8)
    origen = z((n, P), np.uint8)
    idx = z((n, P), np.int8)
    meta["nb"] = P
    for r in range(n):
        h = AQ.FORMAS[rng.integers(len(AQ.FORMAS))]
        cadena = P - len(h)
        tau = int(rng.integers(0, cadena + 1))
        ns = tau + 1
        if tau < cadena and tau in h:
            if not leaf_at_cut:
                h = ()
            else:
                hoja_eval[r, tau] = 1
                if rng.random() < 1 / 3:
                    hoja_origen[r, tau] = FMT.HOJA_BONO
                    origen[r, tau + 1] = FMT.ORIGEN_BONO
                    idx[r, tau] = 1
                    ns = tau + 2
        meta["ns"][r] = ns
        for j in h:
            hoja_tok[r, j] = 101
            hoja_idx[r, j] = 1
            # every served leaf of a tree step is verified (``_verif_kernel``)
            if hoja_origen[r, j] != FMT.HOJA_BONO:
                hoja_origen[r, j] = (FMT.HOJA_FUERA if j <= tau
                                     else FMT.HOJA_SIN_PADRE)
        lp[r, ns:] = np.nan
    return {
        "meta": meta,
        "cand": np.broadcast_to(np.arange(100, 100 + K, dtype=np.int32),
                                (n, P, K)).copy(),
        "idx": idx, "s": s, "x": z((n, P, K, D), np.float16),
        "g": z((n, P, K), np.float16), "pen_cuenta": z((n, P, K), np.int16),
        "pen_prompt": z((n, P, K), np.uint8), "lp": lp,
        "emit": np.full((n, P + 1), -1, np.int32),
        "hoja_idx": hoja_idx, "hoja_tok": hoja_tok,
        "hoja_origen": hoja_origen, "hoja_eval": hoja_eval,
        "origen": origen, "lp_hoja": z((n, P, K), np.float32),
        FMT.CAMPO_IDX_CADENA: z((n, P), np.int8),
    }


def test_policies_run_and_the_control_closes(tmp_path, capsys):
    FMT.escribir_fragmento(tmp_path, 1, _tree_fragment(400, 0))
    FMT.escribir_fragmento(tmp_path, 2, _tree_fragment(400, 1))
    assert AD.main([str(tmp_path), "--politicas", "respuesta"]) == 0
    out = capsys.readouterr().out
    for nom in ("servida", "cadena", "mejor fija", "SK-101 20 tramos leida",
                "(i) fina leida", "(ii) fina cruda", "(iii) 20 tramos cruda",
                AD.FILTRADA):
        assert f"politica {nom}: tok/paso esperado" in out, nom
    for nom in ("SK-101 20 tramos leida", AD.FILTRADA):
        assert f"coincidencia servida con {nom}: " in out, nom
    assert "fino j0 p1 leida por SK-101" in out and "fino j0 p1 cruda" in out
    assert "corte q1 < 1 hoja sin filtro" in out
    assert "corte q1 < 1 hoja determinista" in out
    assert "con la hoja determinista donde q1 = 1 politica servida" in out
    assert "techo con la hoja sin filtro donde q1 = 1 politica servida" in out
    m = re.search(r"control: tok/paso emitido real ([0-9.]+), esperado con la "
                  r"servida ([0-9.]+)", out)
    assert m and m.group(1) == m.group(2), out
    # steps with served leaves enter too (captured nb = P): all 800 steps
    assert "entran 800 de 800 pasos del tramo" in out, out
    # every cut has its verified row and chain index
    m = re.search(r"esperada de la hoja en el corte: cortes (\d+); calculada (\d+), "
                  r"sin la fila verificada 0, sin el indice de la cadena 0, "
                  r"Z = 0 (\d+), q de la cadena = 1 (\d+)", out)
    assert m and int(m.group(2)) > 0, out
    assert int(m.group(1)) == sum(int(m.group(i)) for i in (2, 3, 4)), out
    # without --politicas: the tail row (j >= 4, sampling, all segments together)
    assert AD.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert re.search(r"v0 cola con sorteo, todos los tramos: cadena aceptada dado "
                     r"que llego j4 [0-9.]+ \(\d+ de \d+\); j5 ", out), out


def test_tau_grid_rows_and_identity(tmp_path, capsys):
    """``--tau``: rows per version, segment and position with sum min(p, q_tau) for
    every tau, the best one with its gain against 1, the control against the real
    acceptance and the expected chain per step; at tau = 1 the expected acceptance
    is the one ``CV.aceptacion`` gives with the registered tau (1 here)."""
    FMT.escribir_fragmento(tmp_path, 1, _tree_fragment(400, 0))
    assert AD.main([str(tmp_path), "--tau", "0.5,1"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"tau: \d+ posiciones verificadas de la cadena con T > 0 .*"
                     r"distinta de 1 en 0\); taus 0.5, 1; limites", out), out
    m = re.search(r"v0 respuesta tau j0: (\d+) posiciones; sum min\(p, q_tau\) "
                  r"0.5=([0-9.]+) 1=([0-9.]+); mejor tau (\S+) ganancia contra 1 "
                  r"\S+.*; control tau 1 contra la aceptada real ([0-9.]+)", out)
    assert m and int(m.group(1)) > 0, out
    fr = FMT.leer_fragmento(tmp_path / "000001")
    fr["_numero"] = 1
    x = AD._posiciones_tau(fr, (1.0,))
    d = AD.CV.juntar([fr])
    pos, _ = AD.CV.posiciones(d)
    nh = AD.hojas_servidas(d).sum(1)
    cad = (pos["origen"] != FMT.ORIGEN_BONO) & (pos["j"] < P - nh[pos["fila"]])
    ref = AD.CV.aceptacion({k: v[cad] for k, v in pos.items()},
                           pos["g_serv"][cad].astype(np.float32))
    np.testing.assert_allclose(x["acc"][:, 0], ref, rtol=1e-6)
    np.testing.assert_allclose(x["servida"], ref, rtol=1e-6)
    # the ceiling over the 16 bounds the served acceptance and q = delta
    assert (x["suma_p"] >= x["servida"] - 1e-6).all()
    assert (x["suma_p"] >= x["p_primero"] - 1e-6).all()
    assert "tau cadena esperada por paso (solo cadena, sin hojas" in out
    assert AD.main([str(tmp_path), "--techo"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"v0 respuesta techo j0: \d+ posiciones; servida [0-9.]+; q = "
                     r"delta en el primero \(su p\) [0-9.]+; techo sobre los 16 "
                     r"[0-9.]+; argmax de p en el puesto del borrador 1 ", out), out


def test_sample_rows_are_written_whole(tmp_path, monkeypatch):
    """``--muestra`` picks an answer row at T > 0 cut at j = 1 or 2 with the leaf
    evaluated (accepted and not) and writes every field: META, the [P, K] fields
    one line per position, x one per position and signal, p = exp(lp)."""
    import csv

    import candado_gpu

    cap = tmp_path / "cap"
    FMT.escribir_fragmento(cap, 1, _tree_fragment(600, 2, leaf_at_cut=True))
    monkeypatch.setattr(candado_gpu, "datos", lambda *a: tmp_path / "datos")
    monkeypatch.setattr(AD, "_tokenizador", lambda: None)
    assert AD.main([str(cap), "--muestra"]) == 0
    fr = FMT.leer_fragmento(cap / "000001")
    for nombre, acept in (("hoja_aceptada", True), ("hoja_no_aceptada", False)):
        ruta = tmp_path / "datos" / "t" / "adj" / f"arbol_muestra_cap_{nombre}.csv"
        with ruta.open(newline="") as f:
            filas = {r[0]: r[1:] for r in csv.reader(f)}
        i = int(filas["#fila"][0])
        assert fr["meta"]["temp"][i] > 0 and fr["meta"]["tramo"][i, 0] == RESPUESTA
        corte = int(re.search(r"j = (\d)", filas["#eleccion"][0]).group(1))
        assert corte in (1, 2) and fr["hoja_eval"][i, corte]
        assert (fr["hoja_origen"][i, corte] == FMT.HOJA_BONO) == acept
        assert all(f"meta.{k}" in filas for k in FMT.META.names)
        for k in [*FMT.CAMPOS, *FMT.CAMPOS_ARBOL]:
            assert any(c == k or c.startswith(f"{k}[") for c in filas), k
        assert len(filas["cand[0]"]) == K
        assert f"x[{P - 1}][{FMT.SENALES_VIVO[-1]}]" in filas
        lp0 = fr["lp"][i, 0, 0]
        assert filas["p[0]"][0] == f"{np.exp(lp0):.4f}"


def test_filtered_signals_are_what_sk101_reads():
    """(c'): without draft filters or penalties the filtered signals equal the read
    ones; with a min_p that leaves only the top candidate, p1 / m1 are 1 where the
    chain token is that candidate and qm is 0 (g bin 0), as in the kernel."""
    fr = _tree_fragment(200, 3)
    fl, gl = AD._senales(fr, True)
    fF, gF = AD._senales_filtradas(fr)
    np.testing.assert_allclose(fF[:, :4], fl[:, :4], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gF, gl, rtol=1e-5, atol=1e-6)
    fr["meta"]["min_p"] = 0.999
    fF, gF = AD._senales_filtradas(fr)
    x = AD._logits(fr, True)
    top = x.argmax(-1)
    es_top = fr["idx"].astype(np.int64) == top
    assert es_top[:, :3].any() and (gF == 0).all()
    np.testing.assert_allclose(fF[:, :3][es_top[:, :3]], 1.0)
    np.testing.assert_allclose(fF[:, 3], 1.0)


def test_trainer_counts_deterministic_leaves_apart(tmp_path):
    """The trainer's leaf rows (``hojas_residuo``): leaves marked deterministic
    (``hoja_eval`` = 2) are counted under their own key with r(x2), not skipped."""
    FMT.escribir_fragmento(tmp_path, 1, _tree_fragment(600, 2, leaf_at_cut=True))
    fr = FMT.leer_fragmento(tmp_path / "000001")
    fr["_numero"] = 1
    d = AD.CV.juntar([fr])
    pos, _ = AD.CV.posiciones(d)
    antes = AD.CV.hojas_residuo(d, pos)
    n = sum(c["n"] for k, c in antes.items() if k[1] is not None)
    assert n > 20
    d["hoja_eval"] = np.where(d["hoja_eval"] != 0, 2, 0).astype(np.uint8)
    h = AD.CV.hojas_residuo(d, pos)
    salt = sum(c["saltadas"] for k, c in h.items() if k[1] is None)
    unica = sum(c["n"] for k, c in h.items() if k[1] == "unica")
    assert unica + salt == n + sum(c["saltadas"] for k, c in antes.items()
                                   if k[1] is None)
    assert unica >= n
    assert all(0 <= c["prob"] <= c["n"] for k, c in h.items() if k[1] == "unica")
    assert "deterministas (un solo candidato)" in AD.CV._texto_hojas(h)


def test_served_leaves_at_the_cut_enter_and_explain_the_control(tmp_path):
    """Served shapes with leaves, some at the cut (evaluated, a third accepted): every
    step enters with chain length P - leaves, and the served expected tokens per step
    differ from the emitted ones exactly by the expected minus the accepted leaves
    at the cut."""
    AQ = AD._arbol_q4()
    FMT.escribir_fragmento(tmp_path, 1, _tree_fragment(600, 2, leaf_at_cut=True))
    fr = FMT.leer_fragmento(tmp_path / "000001")
    fr["_numero"] = 1
    d = AD.filas_politicas(AD.CV.juntar([fr]), RESPUESTA)
    assert d["tramo"] == 600 and len(d["tau"]) == 600
    assert d["nb_P"] == 600
    assert d["hojas"].any(1).sum() > 100
    np.testing.assert_array_equal(d["nb"], P - d["hojas"].sum(1))
    assert d["ev"].sum() > 20 and 0 < d["ac"].sum() < d["ev"].sum()
    assert np.isfinite(d["e"][d["ev"]]).all()
    serv = np.array([AQ.FORMAS.index(tuple(np.nonzero(h)[0].tolist()))
                     for h in d["hojas"]])
    f = np.full((600, P), 0.5)
    # without draft filters the unfiltered leaf is today's leaf
    hecha = d["mot"] == 0
    assert hecha.sum() > 100
    np.testing.assert_allclose(d["e_sin_filtro"][hecha], d["e"][hecha], atol=1e-6)
    assert not np.nansum(d["q1_solo_min_p"])
    v, imp = AD.valor_politica(AQ, d, serv, f, f)
    assert not imp.any()
    np.testing.assert_allclose(v - d["ns"],
                               np.where(d["ev"], d["e"], 0.0) - d["ac"], atol=1e-12)


def test_leaves_count_only_in_tree_steps(tmp_path, capsys):
    """The engine leaves ``hoja_idx``/``hoja_tok`` written in steps that went by
    the chain. A step is a tree step only with a verified, evaluated or accepted
    leaf: the stale leaves of the other steps do not shorten the chain, ``--resumen``
    and ``--techo`` keep only tree steps and say how many they left out."""
    fr = _tree_fragment(400, 3)
    con = (fr["hoja_origen"] != FMT.HOJA_SIN).any(1)
    assert con.sum() > 100
    # stale leaves on every chain step, as the engine leaves them
    sin = ~con
    fr["hoja_tok"][sin, 0] = 101
    fr["hoja_idx"][sin, 0] = 1
    FMT.escribir_fragmento(tmp_path, 1, fr)
    back = FMT.leer_fragmento(tmp_path / "000001")
    back["_numero"] = 1
    np.testing.assert_array_equal(AD.con_arbol(back), con)
    hs = AD.hojas_servidas(back)
    assert not hs[sin].any() and hs[con].any(1).all()
    x = AD.posiciones_cadena(back)
    # the chain of a chain step keeps all its verified nodes (j < min(ns, P))
    ns = np.minimum(back["meta"]["ns"].astype(np.int64), P)
    filas = x["pos"]["fila"]
    assert (np.bincount(filas[~con[filas]], minlength=len(ns))[sin] == ns[sin]).all()
    np.testing.assert_array_equal(x["arbol"], con[filas])
    assert AD.main([str(tmp_path), "--resumen"]) == 0
    out = capsys.readouterr().out
    m = re.search(r"resumen \S+ v0 respuesta: solo pasos con el arbol .*sin arbol, "
                  r"dejados, (\d+);.*\): pasos (\d+),", out)
    assert m and int(m.group(1)) == sin.sum() and int(m.group(2)) == con.sum(), out
    assert AD.main([str(tmp_path), "--techo"]) == 0
    out = capsys.readouterr().out
    m = re.search(r"techo: (\d+) posiciones verificadas de la cadena con T > 0, solo "
                  r"de pasos con el arbol .*de pasos sin arbol, dejadas, (\d+);", out)
    assert m, out
    assert int(m.group(1)) == int(x["arbol"].sum())
    assert int(m.group(2)) == int((~x["arbol"]).sum())


def test_yield_per_verification_row_by_hand(tmp_path, capsys):
    """``--rinde``: per step, the chain accepted at j (j < ns - 1 - accepted leaf)
    and the leaf accepted at node j per tree step, counted row by row by hand; the
    sum per step equals the mean of ns - 1 (control ok). Two tables: every step,
    and only T > 0 steps of the live group (the trainer's)."""
    fr = _tree_fragment(400, 4, leaf_at_cut=True)
    fr["meta"]["temp"][:50] = 0.0
    fr["meta"]["grupo"][50:80] = 1
    FMT.escribir_fragmento(tmp_path, 1, fr)
    ns = fr["meta"]["ns"].astype(int)
    assert AD.main([str(tmp_path), "--rinde"]) == 0
    out = capsys.readouterr().out
    for que, filas in (("todos los pasos", range(400)),
                       ("T > 0 grupo vivo", range(80, 400))):
        cad = np.zeros(P)
        hoja = np.zeros(P)
        arbol = 0
        for r in filas:
            b = int((fr["hoja_origen"][r] == FMT.HOJA_BONO).any())
            for j in range(P):
                cad[j] += j < ns[r] - 1 - b
                hoja[j] += fr["hoja_origen"][r, j] == FMT.HOJA_BONO
            arbol += bool((fr["hoja_origen"][r] != FMT.HOJA_SIN).any()
                          or fr["hoja_eval"][r].any())
        n = len(filas)
        m = re.search(r"rinde \(" + re.escape(que) + r"\) v0 respuesta: pasos "
                      rf"{n} \(con el arbol (\d+)\); cadena j0\.\.j6 (\S+) \(suma "
                      r"[0-9.]+\); hoja j0\.\.j6 por paso con el arbol (\S+) \(.*"
                      r"aceptados por paso ([0-9.]+); control ok media de ns - 1 "
                      r"([0-9.]+)", out)
        assert m, (que, out)
        assert int(m.group(1)) == arbol
        assert m.group(2) == "/".join(f"{x / n:.3f}" for x in cad)
        assert m.group(3) == "/".join(f"{x / arbol:.3f}" for x in hoja)
        assert m.group(4) == m.group(5) == f"{(ns[list(filas)] - 1).mean():.3f}"
        assert f"rinde ({que}) todas las versiones respuesta: pasos {n}" in out


def test_value_past_a_fully_accepted_served_chain():
    """Served shape (0,) accepted whole (tau = nb = 6); the chain-only shape adds one
    node at f = 0.5: 6 + 0.5 + 1, with 0.5 imputed. Shape (2,) has the same 6-node
    chain, all accepted, and nothing imputed: 6 + 1."""
    AQ = AD._arbol_q4()
    d = {"tau": np.array([6, 6]), "nb": np.array([6, 6]),
         "e": np.array([np.nan, np.nan])}
    f = np.full((2, P), 0.5)
    g = np.full((2, P), 0.4)
    forma = np.array([AQ.FORMAS.index(()), AQ.FORMAS.index((2,))])
    v, imp = AD.valor_politica(AQ, d, forma, f, g)
    np.testing.assert_allclose(v, [7.5, 7.0])
    np.testing.assert_allclose(imp, [0.5, 0.0])


# --- --ecuacion: expected tokens per step against the counted ones ------------------


def _step(rows, k1, leaves=None, unica=False):
    """One step: ``rows`` = [(p, q)] per chain node (by token, first appearance),
    chain token index ``k1`` per node, ``leaves`` {node: leaf token index}."""
    n = len(rows)
    pt = np.zeros((1, P, K))
    qt = np.zeros((1, P, K))
    for j, (p, q) in enumerate(rows):
        pt[0, j, :len(p)] = p
        qt[0, j, :len(q)] = q
    kk = np.zeros((1, P), np.int64)
    kk[0, :n] = k1
    hk = np.full((1, P), -1)
    for j, k in (leaves or {}).items():
        hk[0, j] = k
    acep = np.minimum(pt, qt).sum(-1)
    e = AD.esperanza_paso(pt, qt, kk, np.array([n]), hk, unica, acep)
    return {k: v[0] for k, v in e.items()}


# two nodes, chain token a at both (Sigma p = 1):
# pi1 = min(1, .6/.8) = .75; R1 = max(.75*.5 - .9, 0) + max(.75*.5 - .1, 0) = .275
# h0 = R1 / (R1 + 1 - pi1) = .275/.525; pi2 = .75 * .5/.9 = 5/12 = h1
# P(L=0) = (1-h0)(1-h1) = 5/18, P(L=1) = h0 (1-h1) = 11/36, P(L=2) = 5/12
CHAIN2 = [((.6, .4), (.8, .2)), ((.5, .5), (.9, .1))]


def test_equation_chain_only_by_hand():
    """Block rule of upstream (last i with u_i <= h_i): 1 + 11/36 + 2 * 5/12; the
    reviewer's equation 1 + A0 + A1 with A1 = min(.9, .75*.5) + min(.1, .75*.5);
    today's count 1 + .8 + .8 * .6."""
    e = _step(CHAIN2, [0, 0])
    np.testing.assert_allclose(e["PL"][:3], [5 / 18, 11 / 36, 5 / 12])
    np.testing.assert_allclose(e["PL"][3:], 0.0, atol=1e-12)
    np.testing.assert_allclose(e["kernel"], 1 + 11 / 36 + 10 / 12)
    np.testing.assert_allclose(e["ecuacion"], 1 + 0.8 + 0.475)
    np.testing.assert_allclose(e["hoy"], 1 + 0.8 + 0.8 * 0.6)
    assert e["beta"] == 0.0 and e["kernel_cond"] == e["kernel"]


def test_pi_below_one_enters_the_min_and_is_capped_at_one():
    """pi < 1 multiplies p inside A_j and R_j (A1 = .475, not the .6 of pi = 1);
    p/q > 1 caps pi at 1: one node with p(a) = .8 > q(a) = .6 is always accepted."""
    e = _step(CHAIN2, [0, 0])
    np.testing.assert_allclose(e["ecuacion"] - 1 - 0.8, 0.475)
    e = _step([((.8, .2), (.6, .4))], [0])
    np.testing.assert_allclose(e["PL"][:2], [0.0, 1.0])
    np.testing.assert_allclose(e["kernel"], 2.0)


def test_leaf_at_the_cut_by_hand():
    """One node, p = (.5, .3, .1) and .1 outside the 16, q = (.3, .2, .5), chain
    token c: pi1 = .2 = P(L=1). Leaf b: r = max(p - q, 0) / Z = (.5, .25, 0) with Z
    = .2 + .1 + .1 (outside); q' = (.6, .4, 0); accepted with min(1, .25/.4) = .625:
    kernel 1 + .2 + .8 * .625. Equation: A0 = .6, Z0 = .4, b0 = min(.6, .5) +
    min(.4, .25) = .75: 1 + .6 + .4 * .75."""
    e = _step([((.5, .3, .1), (.3, .2, .5))], [2], {0: 1})
    np.testing.assert_allclose(e["a"][0], 0.625)
    np.testing.assert_allclose(e["kernel"], 1 + 0.2 + 0.8 * 0.625)
    np.testing.assert_allclose(e["ecuacion"], 1 + 0.6 + 0.4 * 0.75)
    np.testing.assert_allclose(e["hoy"], 1 + 0.6)
    assert e["beta"] == 0.0


def test_leaf_accepted_before_the_last_node_by_hand():
    """CHAIN2 with leaf b at node 0: q' = (0, 1), r = (0, .2)/.2, accepted with 1;
    the step gives 2 tokens with P(L=0) = 5/18. beta = 5/18 (node 0 < n - 1) and the
    conditional expectation without it is (2 * 11/36 + 3 * 5/12) / (1 - 5/18).
    Equation: + Z0 b0 = .2 * 1."""
    e = _step(CHAIN2, [0, 0], {0: 1})
    np.testing.assert_allclose(e["kernel"], 1 + 11 / 36 + 10 / 12 + 5 / 18)
    np.testing.assert_allclose(e["beta"], 5 / 18)
    np.testing.assert_allclose(e["kernel_cond"],
                               (2 * 11 / 36 + 3 * 5 / 12) / (1 - 5 / 18))
    np.testing.assert_allclose(e["ecuacion"], 1 + 0.8 + 0.475 + 0.2)
    # the same leaf at the last node: no beta
    e = _step(CHAIN2, [0, 0], {1: 1})
    np.testing.assert_allclose(e["kernel"], 1 + 11 / 36 + 10 / 12 + 11 / 36)
    assert e["beta"] == 0.0


def test_deterministic_leaf_by_hand():
    """p = (.5, .2, .2) and .1 outside, q = (.6, .4, 0), chain a: pi1 = 5/6. Leaf c
    has q = 0: with the option it is accepted with r(c) = .2 / (.2 + .1) and the
    equation adds pi0 * p(c) = .2; without the option it is never accepted."""
    rows = [((.5, .2, .2), (.6, .4, 0.0))]
    e = _step(rows, [0], {0: 2}, unica=True)
    np.testing.assert_allclose(e["a"][0], 2 / 3)
    np.testing.assert_allclose(e["kernel"], 1 + 5 / 6 + 1 / 6 * 2 / 3)
    np.testing.assert_allclose(e["ecuacion"], 1 + 0.7 + 0.2)
    e = _step(rows, [0], {0: 2}, unica=False)
    np.testing.assert_allclose(e["kernel"], 1 + 5 / 6)
    np.testing.assert_allclose(e["ecuacion"], 1 + 0.7)


def _simulated_fragment(n: int, seed: int) -> dict:
    """Answer steps at T = 1, no filters or layer (q = softmax(s)), Sigma p = .9 on
    the 16; half chain only (7 nodes), half with one leaf at a random node (6
    nodes). The path is drawn from q, the leaf from q' before verifying, and the
    step follows the kernels written out here: pi, R and h of the block, L = the
    last i with u_i <= h_i, the leaf at the cut accepted with min(1, r/q'). The
    capture conventions: rows past ns verified too (tail), and with the leaf
    accepted its row replaces the chain's at tau + 1 (``idx_cadena``)."""
    rng = np.random.default_rng(seed)
    fr = _tree_fragment(n, seed)
    m = fr["meta"]
    s = (rng.standard_normal((n, P, K)) * 1.5).astype(np.float32)
    lg = s + rng.standard_normal((n, P, K)).astype(np.float32)
    lp = (lg - np.log(np.exp(lg).sum(-1, keepdims=True)) + np.log(0.9))
    z = np.zeros
    fr.update(s=s, lp=lp.astype(np.float32), idx=z((n, P), np.int8),
              hoja_tok=np.full((n, P), -1, np.int32),
              hoja_idx=np.full((n, P), -1, np.int8),
              hoja_origen=z((n, P), np.uint8), hoja_eval=z((n, P), np.uint8),
              origen=z((n, P), np.uint8))
    fr[FMT.CAMPO_IDX_CADENA] = z((n, P), np.int8)
    q = np.exp(s - s.max(-1, keepdims=True))
    q /= q.sum(-1, keepdims=True)
    p = np.exp(lp)
    for r in range(n):
        hoja = int(rng.integers(0, P - 1)) if rng.random() < 0.5 else -1
        nn = P - (hoja >= 0)
        x = [int(rng.choice(K, p=q[r, j])) for j in range(nn)]
        pi = [1.0]
        for j in range(nn):
            pi.append(min(1.0, pi[-1] * p[r, j, x[j]] / q[r, j, x[j]]))
        res = [np.maximum(pi[j] * p[r, j] - q[r, j], 0.0) for j in range(nn)]
        Z = [res[j].sum() + pi[j] * (1 - p[r, j].sum()) for j in range(nn)]
        h = [Z[i + 1] / (Z[i + 1] + 1 - pi[i + 1]) for i in range(nn - 1)] + [pi[nn]]
        u = rng.random(nn)
        L = max([i + 1 for i in range(nn) if u[i] <= h[i]], default=0)
        ns = L + 1
        fr["idx"][r, :nn] = x
        if hoja >= 0:
            qp = q[r, hoja].copy()
            qp[x[hoja]] = 0.0
            qp /= qp.sum()
            x2 = int(rng.choice(K, p=qp))
            fr["hoja_tok"][r, hoja] = 100 + x2
            fr["hoja_idx"][r, hoja] = x2
            fr["hoja_origen"][r, hoja] = (FMT.HOJA_FUERA if hoja <= L
                                          else FMT.HOJA_SIN_PADRE)
            if hoja == L:
                fr["hoja_eval"][r, hoja] = 1
                if rng.random() <= min(1.0, res[hoja][x2] / Z[hoja] / qp[x2]):
                    ns += 1
                    fr["hoja_origen"][r, hoja] = FMT.HOJA_BONO
                    fr["origen"][r, hoja + 1] = FMT.ORIGEN_BONO
                    fr[FMT.CAMPO_IDX_CADENA][r, hoja] = x[hoja]
                    fr["idx"][r, hoja] = x2
                    fr["lp"][r, hoja + 1] = np.log(rng.dirichlet(np.ones(K)) * .9)
                    fr["s"][r, hoja + 1] = rng.standard_normal(K)
        m["ns"][r] = ns
    return fr


def test_equation_reproduces_a_simulated_capture(tmp_path, capsys):
    """``--ecuacion`` over steps drawn with the kernels' rule: the kernel rows close
    (all segments, and conditioned on whole rows), the leaf at the cut too, and
    every row has the agreed form."""
    FMT.escribir_fragmento(tmp_path, 1, _simulated_fragment(3000, 7))
    assert AD.main([str(tmp_path), "--ecuacion"]) == 0
    out = capsys.readouterr().out
    pre = f"{tmp_path.name} ecuacion v0 todos los tramos"
    assert f"{pre}: 3000 pasos; entran 3000" in out, out
    assert re.search(rf"{pre}: .*fuera: falta una fila de la cadena 0, hoja sin "
                     r"correspondencia 0, sin el indice de la cadena 0", out), out
    for nom in ("kernel", "kernel condicionada \\(solo filas enteras\\)",
                "hoja en el corte sorteadas"):
        assert re.search(rf"{pre} {nom} ok esperado [0-9.]+ contra contado "
                         r"[0-9.]+ \(dif [-+][0-9.]+ \[[-+][0-9.]+, [-+][0-9.]+\];",
                         out), (nom, out)
    for nom in ("ecuacion", "cuenta de hoy"):
        assert re.search(rf"{pre} {nom} (ok|MAL) esperado ", out), (nom, out)
    assert f"{pre} corte esperado/contado j0 " in out
    assert re.search(rf"{pre} forma \(\) kernel (ok|MAL) esperado ", out), out
