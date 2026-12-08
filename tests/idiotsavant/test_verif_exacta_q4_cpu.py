# SPDX-License-Identifier: Apache-2.0
"""La prueba de exactitud de la verificacion (verif_exacta_q4.py) de punta a punta en
CPU, con el modelo chico (``q4_chico``, por transformers) en lugar de los dos
servidores.

Que garantiza:

* El volcado de verdad (``verif_volcado_q4.volcar``, el que llama el runner V2) con un
  lote armado como el de dflash: los archivos que lee el script, en lista y en arbol
  (``padre_filas``).
* Arranque A simulado: generacion greedy con borradores (algunos aciertan, otros no),
  verificacion de todas las filas con el modelo chico, aceptacion por el camino.
  Arranque B simulado: un servidor de trace replay que responde con el formato de
  completions (top-k por paso, ``token_ids``) y las metricas de pasos.
* Con el mismo modelo en los dos lados, todas las filas (aceptadas y rechazadas) dan
  ok, y ``decode uno por vez`` cuadra; si una fila rechazada del volcado tiene otros
  logits, la fila de la ventana y el resumen dan MAL.
* Lo que el script rechaza: raiz que no es el ultimo aceptado, mas de un pedido por
  paso, fila a otra profundidad que su posicion.

    VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_verif_exacta_q4_cpu.py
"""

import pathlib
import sys
import types

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
import verif_exacta_q4 as V  # noqa: E402

from vllm.idiotsavant import verif_volcado_q4  # noqa: E402

pytest.importorskip("transformers.models.qwen4_moe")
ARBOL = [-1, 0, 1, 2, 0, 4, 1, 6]       # dos ramas desde la raiz y una desde la fila 1
LISTA = [-1, 0, 1, 2, 3, 4, 5, 6]


@pytest.fixture(scope="module")
def modelo():
    import test_q4_vllm_vs_hf as hf

    oraculo = hf.armar_oraculo()

    def logits(ids):
        with torch.no_grad():
            return oraculo(input_ids=torch.tensor([ids])).logits[0, -1].float()

    return logits


class Panel:
    def __init__(self):
        self.filas, self.prueba = [], ""

    def anotar(self, fila):
        self.filas.append(fila)


class ServidorA:
    """dflash simulado: borradores en arbol (``padre``), todas las filas
    verificadas con el modelo y volcadas por ``verif_volcado_q4.volcar``; acepta
    el camino greedy."""

    def __init__(self, logits, carpeta, padre, semilla=0, arbol=False):
        self.logits, self.carpeta, self.padre = logits, str(carpeta), padre
        self.rng = np.random.default_rng(semilla)
        self.arbol = arbol

    def _paso(self, seq):
        p0, n = len(seq) - 1, len(self.padre)
        toks, filas_logits = [seq[-1]], []
        caminos = [[seq[-1]]]
        for i in range(1, n):
            base = caminos[self.padre[i]]
            greedy = int(self.logits(seq[:-1] + base).argmax())
            t = greedy if self.rng.random() < 0.6 else int(self.rng.integers(320))
            toks.append(t)
            caminos.append(base + [t])
        filas_logits = torch.stack([self.logits(seq[:-1] + c) for c in caminos])
        lote = types.SimpleNamespace(
            num_reqs=1, num_draft_tokens=n - 1, req_ids=[self.req],
            cu_num_logits_np=np.array([0, n]), logits_indices=torch.arange(n),
            positions=torch.tensor([p0 + len(c) - 1 for c in caminos]),
            input_ids=torch.tensor(toks))
        if self.arbol:
            lote.padre_filas = torch.tensor(self.padre, dtype=torch.int32)
        verif_volcado_q4.volcar(filas_logits, lote, self.carpeta)
        # aceptar: desde la raiz, el hijo cuyo token es el greedy de la fila actual
        actual, gen = 0, []
        while True:
            g = int(filas_logits[actual].argmax())
            gen.append(g)
            hijos = [i for i in range(n) if self.padre[i] == actual and toks[i] == g]
            if not hijos:
                return gen
            actual = hijos[0]

    def generar(self, nombre, ids, max_tokens, limite):
        self.req = nombre
        seq = list(ids)
        while len(seq) - len(ids) < max_tokens:
            seq += self._paso(seq)
        gen = seq[len(ids):]
        return {"ids": gen, "generados": len(gen)}


class ServidorB:
    """Trace replay simulado: cada token forzado es un paso de una fila del modelo."""

    def __init__(self, logits):
        self.logits = logits
        self.pasos = self.uno = self.tokens = 0

    def texto_metricas(self):
        return (f'vllm:iteration_tokens_total_bucket{{le="1.0"}} {self.uno}\n'
                f"vllm:iteration_tokens_total_count {self.pasos}\n"
                f"vllm:iteration_tokens_total_sum {self.tokens}\n")

    def _post(self, ruta, cuerpo, timeout):
        prompt = cuerpo["prompt"]
        forzado = cuerpo["vllm_xargs"]["trace_decode_token_ids"]
        k = cuerpo["logprobs"]
        tops, reales = [], []
        for t in range(len(forzado)):
            lp = torch.log_softmax(self.logits(prompt + forzado[:t]), -1)
            v, i = lp.topk(k)
            tops.append({f"token_id:{int(a)}": float(b) for a, b in zip(i, v)})
            reales.append(float(lp[forzado[t]]))
        self.pasos += len(forzado)
        self.uno += len(forzado) - 1
        self.tokens += len(prompt) + len(forzado) - 1
        return {"choices": [{"token_ids": list(forzado), "logprobs": {
            "top_logprobs": tops, "token_logprobs": reales}}]}


def test_vara_one_row_against_one_row_by_another_path(modelo, tmp_path):
    """--vara D: the same one-row references with the last D history tokens decoded
    one by one; on the exact model the two references agree row by row (the offset
    ``desp`` lines each row up with its own position)."""
    carpeta = tmp_path / "volcado"
    rng = np.random.default_rng(2)
    ventanas = [list(map(int, rng.integers(320, size=n))) for n in (24, 31)]
    panel = Panel()
    capt = V.generar_con_volcado(ServidorA(modelo, carpeta, LISTA), panel, ventanas,
                                 carpeta, V.MINIMO_GENERADOS, 60)
    res = V.referencias(ServidorB(modelo), panel, capt, 60, vara=[5, 9])
    todo = V.juntar(res)
    assert float(todo["kl_vara"].max()) < 1e-6 and todo["top1_vara"].all()
    assert (todo["kl_vara"] == todo["kl_vara_5"]).all()
    assert float(todo["kl_vara_9"].max()) < 1e-6 and todo["top1_vara_9"].all()
    assert any(f.startswith("vara ventana 2 (una fila con 9 ") for f in panel.filas)
    assert any(f.startswith("eco vara D=9 ventana 1 ok ") for f in panel.filas)
    assert any(f.startswith("vara por fila 7:") for f in V.analizar(todo))
    assert all(" ok " in f for f in panel.filas if f.startswith(("eco", "decode")))
    p = V.pedidos_vara([{"ids": list(range(10)), "P": 3, "filas": [0]}], 5)[0]
    assert (p["P"], p["desp"]) == (1, 2)


class ServidorBGenera(ServidorB):
    """El arranque B de --solo-vara tambien genera las filas (greedy, una por paso)."""

    def generar(self, nombre, ids, max_tokens, limite):
        seq = list(ids)
        for _ in range(max_tokens):
            seq.append(int(self.logits(seq).argmax()))
        self.pasos += max_tokens
        self.uno += max_tokens - 1
        return {"ids": seq[len(ids):], "generados": max_tokens}


def test_vara_by_length_without_the_verification_start(modelo):
    """--solo-vara --largos: per window, the greedy rows and one ``vara largo L (D=..)``
    row per D < L; on the exact model both paths agree and every forced token is a
    one-token step. D >= L is skipped with AVISO (08-12: L 2000 with D 2048 left a
    1-token prompt and the server answered nan in the logprobs)."""
    rng = np.random.default_rng(3)
    ventanas = [list(map(int, rng.integers(320, size=n))) for n in (20, 30)]
    panel = Panel()
    res = V.por_largos(ServidorBGenera(modelo), panel, ventanas, 4, [3, 25], 60)
    assert [int(m["largo"]) for m in res] == [20, 30]
    medidas = {(int(m["largo"]), d) for m in res for d in (3, 25) if f"kl_{d}" in m}
    assert medidas == {(20, 3), (30, 3), (30, 25)}
    for m in res:
        for d in (3, 25):
            if f"kl_{d}" in m:
                assert len(m[f"kl_{d}"]) == 4 and float(m[f"kl_{d}"].max()) < 1e-6
                assert m[f"top1_{d}"].all()
    assert any(f.startswith("vara largo 20 (D=25) AVISO salteada: D >= L")
               for f in panel.filas), panel.filas
    assert any(f.startswith("vara largo 30 (D=25): 4 filas, KL media ")
               for f in panel.filas), panel.filas
    for L, n in ((20, 2), (30, 3)):
        assert (f"eco largo {L} ok {n}/{n} pedidos con generados = forzados, 4 "
                "filas") in panel.filas
    assert any(f.startswith("decode uno por vez ok ") for f in panel.filas)
    # "ok " ocupa lo mismo que "MAL" (las filas del panel quedan alineadas)
    assert ("vara resumen ok  3 combinaciones medidas, 0 fallaron, 1 salteadas "
            "(D >= L)") in panel.filas


def test_http_error_row_carries_the_server_reason_and_lengths(modelo):
    """08-12: the length run died on «HTTP Error 400: Bad Request» with no reason in
    the row nor in the server log. The ``http MAL`` row carries the request lengths
    and the response body, where vLLM says why."""
    import io
    import urllib.error

    motivo = '{"error": {"message": "max_tokens too large", "code": 400}}'

    class Rechaza(ServidorBGenera):
        def __init__(self, logits, en):
            super().__init__(logits)
            self.en = en

        def _falla(self):
            raise urllib.error.HTTPError("http://x/v1/completions", 400, "Bad Request",
                                         {}, io.BytesIO(motivo.encode()))

        def generar(self, *args):
            if self.en == "generar":
                self._falla()
            return super().generar(*args)

        def _post(self, ruta, cuerpo, timeout):
            vara20 = self.en == "vara" and len(cuerpo["prompt"]) == 12
            if self.en == "_post" or vara20:
                self._falla()
            return super()._post(ruta, cuerpo, timeout)

    for en, que in (("generar", "generar largo 20: prompt 20 tokens, max_tokens 4"),
                    ("_post", "largo 20 referencia: prompt 20 tokens, 5 forzados")):
        panel = Panel()
        ids = list(range(1, 21))
        with pytest.raises(SystemExit):
            V.por_largos(Rechaza(modelo, en), panel, [ids], 4, [8], 60)
        assert f"http MAL {que}: HTTP 400: {motivo}" in panel.filas, panel.filas
        assert any(f.startswith("vara largo 20 MAL sin referencia: ")
                   for f in panel.filas), panel.filas
    # one failing (L, D) leaves its MAL row; the other lengths are still measured
    panel = Panel()
    with pytest.raises(SystemExit):
        V.por_largos(Rechaza(modelo, "vara"), panel,
                     [list(range(1, 21)), list(range(1, 31))], 4, [8], 60)
    assert (f"http MAL largo 20 vara D=8: prompt 12 tokens, 13 forzados: HTTP 400: "
            f"{motivo}") in panel.filas, panel.filas
    assert any(f.startswith("vara largo 20 (D=8) MAL ") for f in panel.filas)
    assert any(f.startswith("vara largo 30 (D=8): 4 filas, ") for f in panel.filas)
    assert ("vara resumen MAL 1 combinaciones medidas, 1 fallaron, 0 salteadas "
            "(D >= L)") in panel.filas


def test_windows_row_only_demands_the_indexer_for_the_fixed_windows():
    """Fixed windows: none past the indexer budget stops the run. With --largos the
    lengths are the launcher's choice (08-12: ``--largos 2000`` stopped here): only
    AVISO; it still stops if the built windows are not the requested lengths."""
    corta, fila = V.fila_ventanas([1299, 1296], 96, [])
    assert corta and fila.startswith("ventanas     MAL")
    assert not V.fila_ventanas([1299, 2499], 96, [])[0]
    corta, fila = V.fila_ventanas([2000], 4, [2000])
    assert not corta and fila.startswith("ventanas     AVISO")
    corta, fila = V.fila_ventanas([10000], 4, [10000])
    assert not corta and fila.startswith("ventanas     ok ")
    assert V.fila_ventanas([1999], 4, [2000])[0]


def test_window_of_exact_length_keeps_template_and_request():
    """--largos L: exactly L ids; the chat template head, the request and the template
    tail stay whole, only the repeated document is cut."""
    class Tk:
        def apply_chat_template(self, msgs, **_):
            return [1, 2] + [ord(c) for c in msgs[0]["content"]] + [3, 4]

    pedido = "resume"
    for largo in (40, 333):
        ids = V.ventana_de_largo(Tk(), largo, "documento de prueba", pedido)
        cola = [ord(c) for c in "\n---\n\n" + pedido] + [3, 4]
        assert len(ids) == largo and ids[:2] == [1, 2] and ids[-len(cola):] == cola
    with pytest.raises(ValueError):
        V.ventana_de_largo(Tk(), 10, "documento de prueba", pedido)


def test_vara_lengths_and_rows_arguments():
    """--vara 8,2048 takes several D (one int still works); --largos needs
    --solo-vara, which needs --vara; the longest window must fit the served length."""
    ap = V.parser()
    a = ap.parse_args(["dflash", "--vara", "8,2048", "--solo-vara", "--largos",
                       "2000,120000", "--filas", "4"])
    assert (a.vara, a.largos, a.filas) == ([8, 2048], [2000, 120000], 4)
    assert V.validar_vara(a) == "+vara8-2048+solo4+largos2000-120000"
    assert V.validar_vara(ap.parse_args(["dflash", "--vara", "8"])) == "+vara8"
    assert V.varas_de(8) == [8] and V.varas_de(0) == []
    for args in (["--largos", "2000"], ["--solo-vara"], ["--solo-vara", "--vara", "8",
                 "--largos", str(V.LARGO_MAXIMO - 10)]):
        with pytest.raises(SystemExit):
            V.validar_vara(ap.parse_args(["dflash", *args]))
    with pytest.raises(SystemExit):
        ap.parse_args(["dflash", "--vara", "8,0"])
    pref, dec = V.costo_largos([100], 4, [8, 2048])
    assert pref == 2 * 100 + 92 and dec == 2 * 4 + 1 + (8 + 5)      # D >= L: salteada


def _scored(kl, top1, kl_vara=None, top1_vara=None):
    n = len(kl)
    todo = {"kl": np.asarray(kl, np.float32), "top1": np.asarray(top1, bool),
            "aceptada": np.ones(n, bool), "cobertura": np.ones(n)}
    if kl_vara is not None:
        todo["kl_vara"] = np.asarray(kl_vara, np.float32)
        todo["top1_vara"] = np.asarray(top1_vara, bool)
    return todo


def test_verdict_relative_to_the_vara():
    """With --vara the verdict compares the accepted rows against the one-row vs
    one-row floor (DECISIONES 48): not worse than MARGEN_KL times its KL mean and
    MARGEN_TOP1 below its top-1; the absolute rows only warn."""
    n = 100
    hits = np.arange(n) >= 4                       # 96 %
    ok, filas = V.veredicto(_scored(np.full(n, 0.03), hits, np.full(n, 0.03), hits))
    assert ok and filas[1].startswith("verif contra vara ok")
    assert filas[0].startswith("verif resumen AVISO")   # absolute: only a warning
    ok, filas = V.veredicto(_scored(np.full(n, 0.03 * V.MARGEN_KL * 1.1), hits,
                                    np.full(n, 0.03), hits))
    assert not ok and "contra vara MAL" in filas[1]
    worse = np.arange(n) >= 4 + int(100 * V.MARGEN_TOP1) + 1
    ok, _ = V.veredicto(_scored(np.full(n, 0.03), worse, np.full(n, 0.03), hits))
    assert not ok


def test_verdict_without_vara_is_absolute_and_says_it_is_uncalibrated():
    ok, filas = V.veredicto(_scored(np.full(10, 1e-4), np.ones(10)))
    assert ok and filas[0].startswith("verif resumen ok")
    assert "sin calibrar" in filas[1] and "AVISO" in filas[1]
    ok, filas = V.veredicto(_scored(np.full(10, 0.03), np.ones(10)))
    assert not ok and filas[0].startswith("verif resumen MAL")


def _correr(modelo, tmp_path, padre, arbol, romper=False):
    carpeta = tmp_path / "volcado"
    rng = np.random.default_rng(1)
    ventanas = [list(map(int, rng.integers(320, size=n))) for n in (24, 31)]
    panel = Panel()
    capt = V.generar_con_volcado(ServidorA(modelo, carpeta, padre, arbol=arbol), panel,
                                 ventanas, carpeta, V.MINIMO_GENERADOS, 60)
    if romper:   # una fila rechazada con otros logits
        for cap in capt:
            filas = V.armar_filas(cap["pasos"], cap["secuencia"])
            f = next(f for f in filas if not f["aceptada"])
            cap["pasos"][f["paso"]]["top_ids"][f["fila"]] = np.roll(f["top_ids"], 1)
    res = V.referencias(ServidorB(modelo), panel, capt, 60)
    todo = {c: np.concatenate([m[c] for m in res]) for c in res[0]}
    return panel.filas, todo


@pytest.mark.parametrize("padre, arbol", [(LISTA, False), (ARBOL, True)],
                         ids=["lista", "arbol"])
def test_mismo_modelo_da_ok(modelo, tmp_path, padre, arbol):
    filas, todo = _correr(modelo, tmp_path, padre, arbol)
    assert all(" ok " in f for f in filas), filas
    assert todo["aceptada"].any() and not todo["aceptada"].all()
    assert float(todo["kl"].max()) < 1e-6 and todo["top1"].all()
    assert V.fila_panel("verif resumen", todo)[0]


def test_fila_rechazada_distinta_da_mal(modelo, tmp_path):
    filas, todo = _correr(modelo, tmp_path, LISTA, False, romper=True)
    assert any(f.startswith("verif ventana 1 MAL") for f in filas), filas
    ok, fila = V.fila_panel("verif resumen", todo)
    assert not ok and "MAL" in fila


def _paso(pos, tok, padre):
    return {"pos": np.array(pos), "tok": np.array(tok), "padre": np.array(padre),
            "top_ids": np.zeros((len(pos), 2), np.int32),
            "top_lp": np.zeros((len(pos), 2), np.float32)}


def test_lo_que_el_script_rechaza(tmp_path):
    seq = [5, 6, 7, 8]
    with pytest.raises(V.VolcadoMal, match="ultimo aceptado"):
        V.armar_filas([_paso([3, 4], [9, 1], [-1, 0])], seq)
    with pytest.raises(V.VolcadoMal, match="profundidad"):
        V.armar_filas([_paso([3, 5], [8, 1], [-1, 0])], seq)
    filas = V.armar_filas([_paso([3, 4, 4, 5], [8, 1, 2, 3], [-1, 0, 0, 2])], seq)
    pedidos = V.pedidos_referencia(filas, seq)
    assert sorted(p["filas"] for p in pedidos) == [[0, 1], [0, 2, 3]]
    np.savez(tmp_path / "r0_000000.npz", req_ids=np.array(["a", "b"]),
             **{c: v for c, v in _paso([3], [8], [-1]).items()})
    with pytest.raises(V.VolcadoMal, match="2 pedidos"):
        V.leer_volcado([tmp_path / "r0_000000.npz"])


def _step(req, p0, toks):
    p = _paso(list(range(p0, p0 + len(toks))), toks, list(range(-1, len(toks) - 1)))
    p["req"] = req
    return p


def test_late_dump_goes_back_to_its_window_and_is_not_scored():
    """The async scheduler can write a window's last step after its response came
    back (2026-12-08, window 3: "root (pos 1393) is not the last accepted"). Steps are
    regrouped by request; a step whose root is past the returned sequence is counted
    as surplus and not scored."""
    seq_a, seq_b = list(range(10)), list(range(100, 112))
    tandas = [[_step("a", 4, seq_a[4:8])],
              [_step("a", 10, [7, 7]), _step("b", 5, seq_b[5:9]),
               _step("b", 9, seq_b[9:12])]]
    a, b = V.repartir(tandas)
    assert [p["req"] for p in a] == ["a", "a"] and len(b) == 2
    assert V.sobra(a, seq_a) == 1 and V.sobra(b, seq_b) == 0
    filas = V.armar_filas(a, seq_a)
    assert {f["paso"] for f in filas} == {0}
    with pytest.raises(V.VolcadoMal, match="mismo pedido"):
        V.repartir([[_step("a", 4, [4])], [_step("a", 5, [5])]])


def test_rows_carry_step_history_for_the_breakdown():
    """avance = root advance since the previous dumped step; sin_borrador = steps
    without drafts in between (they are not dumped): advance minus accepted rows."""
    seq = list(range(20))
    pasos = [_step("a", 2, [2, 3, 4, 99]),        # accepts 3 rows -> next root 5
             _step("a", 6, [6, 98, 97, 96]),      # one draftless step in between
             _step("a", 7, [7, 8, 9, 10])]
    filas = V.armar_filas(pasos, seq)
    r0 = [f for f in filas if f["fila"] == 0]
    assert [(f["avance"], f["sin_borrador"]) for f in r0] == [(0, 0), (4, 1), (1, 0)]
    m = {c: np.array([f[c] for f in filas]) for c in
         ("fila", "paso", "avance", "sin_borrador", "aceptada")}
    m.update(kl=np.linspace(0, 1, len(filas)), top1=np.ones(len(filas), bool),
             ventana=np.zeros(len(filas), int))
    out = V.analizar(m)
    assert any(f.startswith("por fila 3: 3:") for f in out)
    assert any(f.startswith("fila 0 tras avance 4: 1:") for f in out)
    assert any(f.startswith("fila 0 tras pasos sin borradores: 1:") for f in out)


def test_padres_de_lista():
    cu = np.array([0, 3, 3, 5])
    assert verif_volcado_q4.padres_lista(cu).tolist() == [-1, 0, 1, -1, 3]


def _fila_llaves(entorno, esperadas, valores):
    import receta_q4
    import test_decisiones_q4 as td
    import llaves_q4

    c = llaves_q4.CANDIDATA
    filas = receta_q4.revisar_texto(td._registro(), entorno, c, esperadas, c["huella"],
                                    "int4g32m", valores)
    return next(f for f in filas if f[1].startswith("llaves"))


@pytest.mark.parametrize("arranque", ["A", "B"])
def test_receta_de_la_candidata_en_cada_arranque(arranque, tmp_path, monkeypatch):
    """verif_exacta con --candidata (08-12: el arranque A corto con «receta MAL llaves
    27 prendidas; de mas ['VLLM_Q4_VERIF_VOLCAR']»). Lo que la herramienta pone sola en
    cada arranque cuenta como pedido con su valor exacto; con otro valor falta, y otra
    VLLM_Q4_* sin pedir sigue siendo de mas. Las pruebas de antes no pasaban por
    llaves_q4.revisar con la candidata."""
    import llaves_q4
    import receta_q4

    a = V.parser().parse_args(["dflash", "--candidata", "--moe-entero", "--tap-hc",
                               "attn_in_next", "--vara", "8"]
                              + (["--solo-vara"] if arranque == "B" else []))
    # B (--solo-vara): el arranque de la medicion por largos del 08-12, que corto con
    # «llave meta sin espera MAL … dispositivos ninguno»: la candidata real de base.
    assert V.modo_solo_vara(a) == ([] if arranque == "A" else ["--tap-hc"])
    llaves_q4.aplicar_candidata(a, tmp_path)
    modo = "dflash" if arranque == "A" else "base"
    assert a.modo == modo
    prendidas = llaves_q4.prendidas(a)
    fuera = [ll.opcion for ll in prendidas if ll.modos and modo not in ll.modos]
    assert not fuera, f"llaves de otro modo en el arranque {arranque}: {fuera}"
    assert set(llaves_q4.candidata_para(modo)) <= {ll.sufijo for ll in prendidas}
    carpeta = tmp_path / "volcado"
    propias = V.propias_del_arranque(arranque, carpeta)
    assert propias == ({"VLLM_Q4_VERIF_VOLCAR": str(carpeta)} if arranque == "A"
                       else {})
    de_llaves = llaves_q4.esperadas(a)
    de_valores = llaves_q4.valores_propios(a, tmp_path)
    assert "VLLM_Q4_MOE_ENTERO" in de_llaves and "VLLM_Q4_PLE_VRAM" in de_llaves
    assert ("VLLM_Q4_META_SIN_ESPERA" in de_llaves) == (arranque == "A")
    visto = {}
    monkeypatch.setattr(receta_q4, "revisar", lambda *args: visto.update(
        esperadas=args[5], valores=args[6]))
    # Solo la receta: la revision de cada llave lee el registro del servidor (eso lo
    # cubren otras pruebas); esperadas y valores, los de las llaves pedidas.
    monkeypatch.setattr(llaves_q4, "prendidas", lambda _a: [])
    monkeypatch.setattr(llaves_q4, "esperadas", lambda _a: de_llaves)
    monkeypatch.setattr(llaves_q4, "valores_propios", lambda _a, _d=None: de_valores)
    llaves_q4.revisar(a, {}, tmp_path / "s.log", None, tmp_path, propias)
    esperadas, valores = visto["esperadas"], visto["valores"]
    entorno = {k: "1" for k in esperadas} | valores
    assert _fila_llaves(entorno, esperadas, valores)[0] == "ok "
    # lo que paso el 08-12: la variable puesta y la receta sin contarla
    if arranque == "A":
        sin = esperadas - set(propias)
        marca, fila = _fila_llaves(entorno, sin, {})
        assert marca == "MAL" and "de mas ['VLLM_Q4_VERIF_VOLCAR']" in fila
        marca, fila = _fila_llaves(entorno | {"VLLM_Q4_VERIF_VOLCAR": "/otra"},
                                   esperadas, valores)
        assert marca == "MAL" and "faltan ['VLLM_Q4_VERIF_VOLCAR']" in fila
    else:
        marca, fila = _fila_llaves(entorno | {"VLLM_Q4_VERIF_VOLCAR": str(carpeta)},
                                   esperadas, valores)
        assert marca == "MAL" and "de mas ['VLLM_Q4_VERIF_VOLCAR']" in fila
    marca, fila = _fila_llaves(entorno | {"VLLM_Q4_DIAG_HUELLAS": "1"}, esperadas,
                               valores)
    assert marca == "MAL" and "de mas ['VLLM_Q4_DIAG_HUELLAS']" in fila
