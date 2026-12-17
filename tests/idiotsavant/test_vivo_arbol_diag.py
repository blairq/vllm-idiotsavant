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


def _tree_fragment(n: int, seed: int) -> dict:
    """Answer-segment steps at T = 1 with a served shape from ``FORMAS`` that never
    hangs a leaf at the cut tau (so no leaf is evaluated or accepted): nb = P -
    leaves, tau uniform in 0..nb, ns = tau + 1, the Qwen4 row verified for j <
    min(ns, nb)."""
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
    hoja_tok = np.full((n, P), -1, np.int32)
    hoja_idx = np.full((n, P), -1, np.int8)
    for r in range(n):
        h = AQ.FORMAS[rng.integers(len(AQ.FORMAS))]
        nb = P - len(h)
        tau = int(rng.integers(0, nb + 1))
        if tau < nb and tau in h:
            h = ()
            nb = P
        meta["nb"][r] = nb
        meta["ns"][r] = tau + 1
        for j in h:
            hoja_tok[r, j] = 101
            hoja_idx[r, j] = 1
        lp[r, min(tau + 1, nb):] = np.nan
    z = np.zeros
    return {
        "meta": meta,
        "cand": np.broadcast_to(np.arange(100, 100 + K, dtype=np.int32),
                                (n, P, K)).copy(),
        "idx": z((n, P), np.int8), "s": s, "x": z((n, P, K, D), np.float16),
        "g": z((n, P, K), np.float16), "pen_cuenta": z((n, P, K), np.int16),
        "pen_prompt": z((n, P, K), np.uint8), "lp": lp,
        "emit": np.full((n, P + 1), -1, np.int32),
        "hoja_idx": hoja_idx, "hoja_tok": hoja_tok,
        "hoja_origen": z((n, P), np.uint8), "hoja_eval": z((n, P), np.uint8),
        "origen": z((n, P), np.uint8), "lp_hoja": z((n, P, K), np.float32),
        "s_hoja": z((n, P, K), np.float32), "x_hoja": z((n, P, K, D), np.float16),
        "g_hoja": z((n, P, K), np.float16),
        FMT.CAMPO_IDX_CADENA: z((n, P), np.int8),
    }


def test_policies_run_and_the_control_closes(tmp_path, capsys):
    FMT.escribir_fragmento(tmp_path, 1, _tree_fragment(400, 0))
    FMT.escribir_fragmento(tmp_path, 2, _tree_fragment(400, 1))
    assert AD.main([str(tmp_path), "--politicas", "respuesta"]) == 0
    out = capsys.readouterr().out
    for nom in ("servida", "cadena", "mejor fija", "SK-101 20 tramos leida",
                "(i) fina leida", "(ii) fina cruda", "(iii) 20 tramos cruda"):
        assert f"politica {nom}: tok/paso esperado" in out, nom
    assert "fino j0 p1 leida por SK-101" in out and "fino j0 p1 cruda" in out
    m = re.search(r"control: tok/paso emitido real ([0-9.]+), esperado con la "
                  r"servida ([0-9.]+)", out)
    assert m and m.group(1) == m.group(2), out
    # every cut has its verified row, so the leaf expectation is computed for all
    m = re.search(r"con la esperada de la hoja en el corte (\d+) de (\d+) cortes", out)
    assert m and m.group(1) == m.group(2) and int(m.group(2)) > 0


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
