# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the live corrector layer with the Qwen4 tree (``arbol_vivo.py``,
DECISIONES 84): the light capture of a tree step on the card, against the expected
rows built on the CPU from the same inputs.

One step of 4 requests per case, through the real hooks: the corrector serves the
proposal (``aplicar``), the capture takes it with the leaves chosen for the next
step (``E.forma`` / ``E.alt``), the tree acceptance is noted (``anotar_paso``), the
rejection log p goes through ``Vivo._rechazo_corrector`` (the light-rejection
kernels with the depth of each row) and ``verificado`` closes the step; the closed
block is assembled as the writer thread does.

* ``test_tree_capture_on_gpu[residuo]`` (residual acceptance: a greedy request does
  not evaluate its leaf): leaf accepted at node 1 (T > 0, bonus row swapped in),
  leaf at the cut rejected (evaluated) plus a leaf before the cut whose step row
  carries another token than the proposed one (no correspondence), cut at a node
  with no leaf (the leaf hangs below: no parent), and a greedy request whose leaf
  sits at the cut (not evaluated).
* ``test_tree_capture_on_gpu[greedy]`` (greedy tree acceptance, all requests
  evaluate): whole chain accepted, a leaf at the cut dropped by the QSA group close
  (origin CIERRE, never FUERA), a leaf at the cut rejected (evaluated) plus one
  before it at a closing position (CIERRE), and a greedy request with its leaf
  accepted at node 0. Greedy and T > 0 requests share the step in both cases.

Checked per request: leaf index / token / origin / evaluated flag, the leaf row
(``lp_hoja``, ``s_hoja``, ``x_hoja``, ``g_hoja``) at the position after its node,
the chain log p at the chain rows, and with the leaf accepted the swapped path
(``idx``, ``s``, ``x``, ``g``, ``lp`` at j + 1 and ``origen``). Then the per-version
counters (``contar``) and the trainer side (``origenes``, ``fuera_de_camino`` and
``posiciones`` with ``solo``).

* ``test_tree_warmup_on_gpu``: the startup warm-up compiles the tree kernels too
  without touching the state.
* ``test_off_without_tree``: with the tree off the capture has no tree part.

Run through the panel: ``lanzar_q4.py pruebas test_arbol_vivo_placa.py --fondo``.
"""

from __future__ import annotations

import os

os.environ["TRITON_INTERPRET"] = "0"

import pathlib  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

import test_vivo_corrector_engine as TE  # noqa: E402
from vivo import corrector_vivo as CV  # noqa: E402

from vllm.idiotsavant import arbol_q4, arbol_runner_q4  # noqa: E402
from vllm.idiotsavant.vivo import arbol_vivo as AV  # noqa: E402
from vllm.idiotsavant.vivo import control, opciones  # noqa: E402
from vllm.idiotsavant.vivo import corrector_formato as F  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = "cuda"
P, K = TE.P, TE.K
T = arbol_q4.T
VOCAB = 64
IDX = [0, 2, 1, 3]  # batch row -> slot (``TE._paso``); slot 3 is greedy (T = 0)

# per slot: (leaf nodes, tau, leaf accepted, base)
CASOS = {
    "residuo": {0: ((1,), 1, 1, 0), 2: ((0, 2), 2, 0, 1), 1: ((3,), 0, 0, 0),
                3: ((0,), 0, 0, 1)},
    "greedy": {0: ((), 7, 0, 0), 2: ((2,), 2, 0, 0), 1: ((0, 1), 1, 0, 2),
               3: ((0,), 0, 1, 1)},
}
# (slot, node): the step's leaf row carries a token other than the proposed one
OTRO_TOKEN = {"residuo": {(2, 0)}, "greedy": set()}


def _cpu(t):
    return t.detach().cpu()


def _preparar(tmp_path, monkeypatch, seed):
    monkeypatch.setattr(AV, "ACTIVO", True)
    monkeypatch.setattr(AV, "_estados", {})
    AV._cuentas["basura"] = {"pasos": 99}
    c = TE._corrector_principal(tmp_path, monkeypatch, seed, dev=DEV)
    assert c.cap.arbol is not None
    assert not AV._cuentas      # a new capture starts its counters at zero
    return c


def _esperado_origen(j, tau, acepta, base, otro=False):
    if otro:
        return F.HOJA_SIN_CORRESPONDENCIA
    if (base + j + 2) % arbol_q4.RATIO == 0:    # the leaf's real position closes
        return F.HOJA_CIERRE
    if acepta and j == tau:
        return F.HOJA_BONO
    return F.HOJA_FUERA if j <= tau else F.HOJA_SIN_PADRE


NOMBRE = {F.HOJA_BONO: "bono", F.HOJA_FUERA: "fuera", F.HOJA_SIN_PADRE: "sin_padre",
          F.HOJA_CIERRE: "cierre", F.HOJA_SIN_CORRESPONDENCIA: "sin_corr"}


@pytest.mark.parametrize("caso", ["residuo", "greedy"])
def test_tree_capture_on_gpu(tmp_path, monkeypatch, caso):
    residuo = caso == "residuo"
    c = _preparar(tmp_path, monkeypatch, 140)
    cap = c.cap
    TE._anotar_pasos((c,), 141)
    assert "rechazo" not in c.orden(TE._orden_cargar(TE._pesos(16, 142), 4))
    spec, vivo, cand, scores = TE._paso(143, dev=DEV)
    vivo.grupo_req[:] = opciones.VIVO
    # the served matrix (pares + tau T g, from the signals kernel) and the raw pares
    servida = _cpu(c.aplicar(spec, vivo, cand, scores, 4)).reshape(4, P, K, K).numpy()
    casos, otros_tok = CASOS[caso], OTRO_TOKEN[caso]
    g = torch.Generator().manual_seed(144)
    cand3 = _cpu(spec._q4_vivo["cand"]).long()          # [b, P, K]
    draft = _cpu(spec.draft_tokens).long()               # [b, P]
    # the leaves of the step: a candidate of the node other than the draft token
    tab = arbol_q4.tablas_formas(torch.device(DEV))
    forma = torch.zeros(TE.FILAS, dtype=torch.int32)
    alt = torch.zeros(TE.FILAS, P, dtype=torch.int64)
    khoja = {}
    for b, sl in enumerate(IDX):
        hojas = casos[sl][0]
        forma[sl] = arbol_q4.FORMAS.index(hojas)
        for j in hojas:
            otros = [k for k in range(K) if cand3[b, j, k] != draft[b, j]]
            k = otros[int(torch.randint(len(otros), (1,), generator=g))]
            tok = int(cand3[b, j, k])
            alt[sl, j] = tok
            khoja[(b, j)] = int((cand3[b, j] == tok).int().argmax())
    E = arbol_runner_q4.E
    monkeypatch.setattr(E, "forma", forma.to(DEV))
    monkeypatch.setattr(E, "alt", alt.to(DEV))
    monkeypatch.setattr(E, "tab", tab)
    monkeypatch.setattr(E, "en_arbol", True)
    idx_c = torch.tensor(IDX, dtype=torch.int32)
    idx = idx_c.to(DEV)
    cap.propuesto(spec, vivo, idx, None, None, idx_np=idx_c.numpy())

    # the tree step: rows of each request (chain, then leaves) and its acceptance
    padre = _cpu(tab["padre"][forma[IDX].long().to(DEV)]).long()   # [b, T]
    tokens = torch.zeros(4, T, dtype=torch.int64)
    num = torch.zeros(4, dtype=torch.int32)
    acepta = torch.zeros(4, dtype=torch.bool)
    pos = torch.zeros(4, T, dtype=torch.int64)
    for b, sl in enumerate(IDX):
        hojas, tau, ac, base = casos[sl]
        for t in range(1, T):
            j = int(padre[b, t])
            tokens[b, t] = draft[b, t - 1] if j == t - 1 else alt[sl, j]
            if j != t - 1 and (sl, j) in otros_tok:
                tokens[b, t] = (alt[sl, j] + 1) % TE.V
        num[b] = tau + 1 + ac
        acepta[b] = bool(ac)
        pos[b] = base + torch.arange(T)
    temp = spec.temperature
    # the kernels against their torch reference, same inputs, from the same state
    campos = ("padre", "tok", "tau", "acepta", "evalua", "base")
    dev_ = num.to(DEV).device
    previo = AV._estados.get(dev_)
    foto = None if previo is None else {k: getattr(previo, k).clone() for k in campos}
    AV.anotar_paso(idx, pos.view(-1).to(DEV), padre.to(torch.int32).to(DEV),
                   tokens.view(-1).to(DEV), num.to(DEV), acepta.to(DEV), temp,
                   residuo, T)
    st = AV._estados[dev_]
    ref = AV._Estado(st.padre.shape[0], T, st.padre.device)
    for k in campos if foto else ():
        getattr(ref, k).copy_(foto[k])
    AV._anotar_paso_torch(ref, idx, pos.view(-1).to(DEV),
                          padre.to(torch.int32).to(DEV), tokens.view(-1).to(DEV),
                          num.to(DEV), acepta.to(DEV), temp, residuo, T)
    for k in campos:
        assert torch.equal(getattr(st, k), getattr(ref, k)), k
    for est_dt, paso_dt in ((torch.int32, torch.int32), (torch.int64, torch.int64)):
        e_ = torch.cat([idx, torch.tensor([-1], device=DEV)]).to(est_dt)
        e_ = e_.repeat_interleave(T)
        p_ = torch.arange(T, device=DEV).repeat(5).to(paso_dt)
        for a_, b_ in zip(AV.pasos_rechazo(e_, p_), AV._pasos_rechazo_torch(st, e_, p_),
                          strict=True):
            assert torch.equal(a_, b_)

    # rejection: the processed logits of every row of the step
    cache = torch.zeros(TE.FILAS, P, K, dtype=torch.int64)
    for b, sl in enumerate(IDX):
        cache[sl] = cand3[b]
    x = torch.randn(4 * T, VOCAB, generator=g) * 3
    vivo_ns = types.SimpleNamespace(
        spec=types.SimpleNamespace(_cached_candidate_ids=cache.to(DEV)), P=P, corr=c)
    cu = torch.arange(0, 4 * T + 1, T, dtype=torch.int32, device=DEV)
    req_state = idx.repeat_interleave(T)
    paso = torch.arange(T, dtype=torch.int32, device=DEV).repeat(4)
    control.Vivo._rechazo_corrector(vivo_ns, x.to(DEV), cu, req_state, paso)
    ls = torch.log_softmax(x.double(), -1)

    smp = torch.randint(0, TE.V, (4, P + 1), dtype=torch.int32, generator=g)
    pedidos = np.array([20, 21, 22, 23], np.int64)
    cap.verificado(idx, idx_c.numpy(), smp.to(DEV), num.to(DEV), pedidos, 9,
                   np.full(4, P))
    cap.cerrar()
    filas = cap._armar(cap.cola.get_nowait())
    assert filas["meta"]["pedido"].tolist() == pedidos.tolist()
    for k in F.CAMPOS_ARBOL:
        assert filas[k].dtype == F.CAMPOS_ARBOL[k][1], k

    s_srv, xs, gs = _cpu(c.s_srv), _cpu(c.x), _cpu(c.g)
    esperado = {"bono": 0, "fuera": 0, "sin_padre": 0, "cierre": 0, "sin_corr": 0,
                "eval": 0, "eval_ac": 0, "arbol_t": 0, "corr_1": 0, "corr_2": 0,
                "corr_otro": 0, "crudo_1": 0, "crudo_2": 0, "crudo_otro": 0,
                "eval_cambio": 0, "eval_igual": 0, "acept_cambio": 0,
                "acept_igual": 0}
    for b, sl in enumerate(IDX):
        hojas, tau, ac, base = casos[sl]
        cad = T - len(hojas)
        idx_cad = (cand3[b] == draft[b][:, None]).int().argmax(-1)
        nombre = f"{caso} slot {sl}"
        for j in range(P):
            if j not in hojas:
                assert filas["hoja_idx"][b, j] == -1 and filas["hoja_tok"][b, j] == -1
                assert filas["hoja_origen"][b, j] == F.HOJA_SIN, nombre
                assert not filas["hoja_eval"][b, j], nombre
        for j in hojas:
            q, kh = j + 1, khoja[(b, j)]
            L = next(t for t in range(cad, T) if int(padre[b, t]) == j)
            assert filas["hoja_idx"][b, j] == kh
            assert filas["hoja_tok"][b, j] == alt[sl, j]
            otro = (sl, j) in otros_tok
            orig = _esperado_origen(j, tau, ac, base, otro)
            assert filas["hoja_origen"][b, j] == orig, (nombre, j)
            cierra = (base + tau + 2) % arbol_q4.RATIO == 0
            ev = (j == tau and not cierra and tau < cad - 1 and not otro
                  and not (residuo and float(temp[sl]) == 0))
            assert bool(filas["hoja_eval"][b, j]) == ev, (nombre, j)
            esperado["eval"] += ev
            esperado["eval_ac"] += ev and orig == F.HOJA_BONO
            esperado[NOMBRE[orig]] += 1
            # the leaf row: Qwen4 log p of row L and the draft row with prev = leaf
            lp_h = _cpu(ls[b * T + L, cache[sl, q]]).float().numpy()
            np.testing.assert_allclose(filas["lp_hoja"][b, q], lp_h, atol=2e-5,
                                       rtol=1e-5)
            assert np.array_equal(filas["s_hoja"][b, q], s_srv[b, q, kh].numpy())
            assert np.array_equal(filas["x_hoja"][b, q], xs[b, q, kh].numpy())
            assert np.array_equal(filas["g_hoja"][b, q], gs[b, q, kh].numpy())
            if orig == F.HOJA_BONO:
                assert filas["idx"][b, j] == kh
                # the chain index the leaf replaced, kept for the residue rule
                assert filas[F.CAMPO_IDX_CADENA][b, j] == idx_cad[j]
                assert filas["origen"][b, q] == F.ORIGEN_BONO
                assert np.array_equal(filas["lp"][b, q], filas["lp_hoja"][b, q])
                for k in ("s", "x", "g"):
                    assert np.array_equal(filas[k][b, q], filas[f"{k}_hoja"][b, q])
            else:
                assert filas["idx"][b, j] == idx_cad[j]
        # chain rows: log p at its own position; no other row of the step there
        esperado["arbol_t"] += bool(hojas) and float(temp[sl]) > 0
        bonos = {j + 1 for j in hojas
                 if _esperado_origen(j, tau, ac, base, (sl, j) in otros_tok)
                 == F.HOJA_BONO}
        for p in range(P):
            if p in bonos:
                continue
            assert filas["origen"][b, p] == F.ORIGEN_CADENA, (nombre, p)
            if p < cad:
                lp_c = _cpu(ls[b * T + p, cache[sl, p]]).float().numpy()
                np.testing.assert_allclose(filas["lp"][b, p], lp_c, atol=2e-5,
                                           rtol=1e-5)
            else:
                assert np.isnan(filas["lp"][b, p]).all(), (nombre, p)
        lph = [q for q in range(P) if q - 1 not in hojas]
        assert np.isnan(filas["lp_hoja"][b, lph]).all(), nombre
        assert filas["meta"]["ns"][b] == int(num[b])

    # expected ranks of the emitted token on the walked row of each path position
    # (prev = the captured idx, the leaf after a bono), served vs raw, and the
    # top-two change at the node of each evaluated leaf, from the served matrix
    crudo = s_srv.numpy()
    for b in range(4):
        lim_b = min(int(num[b]), P)
        for p in range(lim_b):
            prev = 0 if p == 0 else int(filas["idx"][b, p - 1])
            k = np.nonzero(cand3[b, p].numpy() == int(smp[b, p]))[0]
            for nombre, m_ in (("corr", servida), ("crudo", crudo)):
                fila_p = m_[b, p, prev]
                pz = int((fila_p > fila_p[k[0]]).sum()) if len(k) else 9
                esperado[f"{nombre}_" + ("1" if pz == 0 else "2" if pz == 1
                                         else "otro")] += 1
        for j in range(P):
            if filas["hoja_eval"][b, j]:
                prev = 0 if j == 0 else int(filas["idx"][b, j - 1])
                dos_c = np.argsort(-servida[b, j, prev], kind="stable")[:2]
                dos_s = np.argsort(-crudo[b, j, prev], kind="stable")[:2]
                cl = "cambio" if (dos_c != dos_s).any() else "igual"
                esperado[f"eval_{cl}"] += 1
                if filas["hoja_origen"][b, j] == F.HOJA_BONO:
                    esperado[f"acept_{cl}"] += 1

    # per-version counters: the ones the block assembly left (counted once)
    acum = cap.arbol.ultimo
    cuenta = acum[int(filas["meta"]["version"][0])]
    for nombre in ("corr_1", "corr_2", "corr_otro", "crudo_1", "crudo_2",
                   "crudo_otro"):
        assert cuenta[nombre] == esperado[nombre], (nombre, cuenta, esperado)
    for cl in ("cambio", "igual"):
        assert cuenta[f"hojas_eval_{cl}"] == esperado[f"eval_{cl}"], cl
        assert cuenta[f"hojas_acept_{cl}"] == esperado[f"acept_{cl}"], cl
    assert cuenta["pasos"] == 4 and cuenta["emitidos"] == int(num.sum())
    assert cuenta["pos_bono"] == esperado["bono"]
    assert cuenta["hojas_fuera"] == esperado["fuera"]
    assert cuenta["hojas_sin_padre"] == esperado["sin_padre"]
    assert cuenta["hojas_cierre"] == esperado["cierre"]
    assert cuenta["hojas_sin_corr"] == esperado["sin_corr"]
    assert cuenta["pasos_arbol_t"] == esperado["arbol_t"]
    assert cuenta["hojas_eval_cambio"] + cuenta["hojas_eval_igual"] == esperado["eval"]
    assert (cuenta["hojas_acept_cambio"] + cuenta["hojas_acept_igual"]
            == esperado["eval_ac"])
    lim = np.minimum(filas["meta"]["ns"].astype(int), P)
    total = int(lim.sum())
    assert cuenta["corr_1"] + cuenta["corr_2"] + cuenta["corr_otro"] == total
    assert cuenta["crudo_1"] + cuenta["crudo_2"] + cuenta["crudo_otro"] == total
    print(AV.linea(acum))

    # per version and tramo (the row's first position): steps, emitted, accepted at
    # each position (ns >= j + 2) and the leaves, adding up to the version counters
    v0 = int(filas["meta"]["version"][0])
    pt = {t: c for (v, t), c in AV.por_tramo().items() if v == v0}
    tr = filas["meta"]["tramo"][:, 0].astype(int)
    ns_ = filas["meta"]["ns"].astype(int)
    for t, c in pt.items():
        en = tr == t
        assert c["pasos"] == int(en.sum()) and c["emitidos"] == int(ns_[en].sum())
        for j in range(P):
            assert c[f"acept_{j}"] == int((ns_[en] >= j + 2).sum()), (t, j)
    for k in ("pasos", "emitidos", "hojas_eval_cambio", "hojas_acept_cambio",
              "hojas_eval_igual", "hojas_acept_igual"):
        assert sum(c[k] for c in pt.values()) == cuenta[k], k
    assert sum(c["acept_0"] for c in pt.values()) == cuenta["primer"]
    print(AV.linea_tramo(AV.por_tramo()))

    # trainer side: origins, and the off-path rows only with their position j + 1
    d = dict(filas)
    d["orden"] = np.arange(len(d["meta"]))
    o = CV.origenes(d)
    assert o["bono"] == esperado["bono"] and o["fuera"] == esperado["fuera"]
    assert o["sin_padre"] == esperado["sin_padre"]
    assert o["cierre"] == esperado["cierre"]
    assert o["sin_correspondencia"] == esperado["sin_corr"]
    df, solo = CV.fuera_de_camino(d)
    assert len(df["meta"]) == esperado["fuera"] and solo.sum() == esperado["fuera"]
    pf, _ = CV.posiciones(df, solo=solo)
    usables = sum(1 for b, sl in enumerate(IDX) for j in casos[sl][0]
                  if _esperado_origen(j, casos[sl][1], casos[sl][2], casos[sl][3],
                                      (sl, j) in otros_tok) == F.HOJA_FUERA
                  and float(temp[sl]) > 0)
    assert len(pf["p"]) == usables
    for i, (r, j) in enumerate(zip(*np.nonzero(solo), strict=True)):
        fila = np.nonzero(d["orden"] == df["orden"][r])[0][0]
        jh = j - 1
        assert df["idx"][r, jh] == d["hoja_idx"][fila, jh]
        assert np.array_equal(df["s"][r, j], d["s_hoja"][fila, j])
    print(f"{caso}: {esperado}, fuera de camino usables {usables}")


def test_tree_warmup_on_gpu(tmp_path, monkeypatch):
    """The warm-up with the tree on: the tree kernels and the rejection variants it
    uses are compiled at startup, the state untouched."""
    c = _preparar(tmp_path, monkeypatch, 150)
    spec, vivo, _, _ = TE._paso(151, dev=DEV)
    TE._anotar_pasos((c,), 152)
    a, so = c.cap.arbol, c.cap.sobra

    def foto():
        # the spare row is the warm-up's own scratch row
        return (a.ai[:so], a.a32[:so], a.a16[:so], c.cap.bi[:so], c.cap.b32[:so],
                c.cap.fila_de)

    antes = [t.clone() for t in foto()]
    r = c.calentar(vivo, spec)
    # chain: 12 + 2 x 2 x 2 x 2 rejection (slot and position int32/int64, logits
    # float32/bf16); tree: 2 proposal + 2 verification (idx int32/int64) + 2 step
    # notes (with and without residue) + 1 rejection steps + 2 x 2 x 3 rejection
    # (slot int32/int64, logits float32/bf16)
    assert r["lanzamientos"] == (12 + 16) + (2 + 2 + 2 + 1 + 12)
    despues = foto()
    for x, y in zip(antes, despues, strict=True):
        assert torch.equal(x.view(torch.int32) if x.dtype == torch.float32 else x,
                           y.view(torch.int32) if y.dtype == torch.float32 else y)
    print(f"calentado: {r}")


def test_off_without_tree(tmp_path, monkeypatch):
    """Tree off: the light capture has no tree part and the rejection takes the
    chain path."""
    monkeypatch.setattr(AV, "ACTIVO", False)
    c = TE._corrector_principal(tmp_path, monkeypatch, 160, dev=DEV)
    assert c.cap.arbol is None and not AV.en_arbol()
