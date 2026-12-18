# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the copy counters (``vllm/idiotsavant/vivo/copia.py`` and
``copia_kernels.py``, ``VLLM_Q4_VIVO_COPIA``): the Triton kernels run in the
interpreter against the torch reference, and both against hand-computed counts.

* ``test_prompt_copy_hits_seven_while_draft_takes_two``: a copy from the prompt
  that matches the 7 tokens the model emits over three steps (the draft accepted 2
  in the first one) closes with m = 7 only when the 7 tokens are known; the two
  later steps add their own copies (m 4 and 2).
* ``test_thrown_step_counts_one_desync``: a step the counters saw but that never
  reached ``all_token_ids`` / ``total_len`` adds one ``desfases`` at the next step
  (``todos[L0 - 1]`` is not the last token sampled in the slot), and only one.
* ``test_hash_collision_is_not_a_copy``: with a 16-entry table, a different window
  in the same bucket is detected by comparing the 8 tokens: no copy, one collision.
* ``test_newer_occurrence_wins``: the same 8 tokens twice in the prompt with
  different continuations: the copy follows the newer one.
* ``test_copy_left_for_the_layer``: ``cont`` / ``lc`` (the copy the version-5 layer
  signals read): from the prompt, from prompt and emitted text, cut at the anchor,
  none for a new request.
* ``test_kernel_matches_reference_random``: random streams over a 5-token
  vocabulary (repeats, collisions, both origins, steps without draft, padding rows,
  requests leaving with copies still open): every table and counter is identical.
* ``test_inputs_untouched``: the step only reads what was sampled and
  ``all_token_ids``.
* ``test_switch_off_by_default``: ``VLLM_Q4_VIVO_COPIA`` unset is off; on without
  ``VLLM_Q4_VIVO`` is refused.
* ``test_log_lines_and_engine_rows``: the ``[Q4 VIVO COPIA]`` lines, and the rows
  ``vivo_engine carga`` builds from the last block (at most 140 characters; MAL
  with an open copy overwritten).

Run through the panel: ``lanzar_q4.py pruebas test_vivo_copia_cpu.py --cpu --fondo``.
"""

from __future__ import annotations

import os

# the GPU file (test_vivo_copia_placa.py) sets "0" before importing these helpers
os.environ.setdefault("TRITON_INTERPRET", "1")

import random  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from vllm.idiotsavant.vivo import copia as C  # noqa: E402
from vllm.idiotsavant.vivo import opciones  # noqa: E402

RANURAS = 4
LARGO_MAX = 512
RESPUESTA = opciones.RESPUESTA


class Sim:
    """A toy engine around one ``Copia``: ``all_token_ids`` (written after each
    step, as ``postprocess_sampled`` does), per-slot lengths and the tramo table."""

    def __init__(self, c: C.Copia, dev: str = "cpu", smp_dtype=torch.int64,
                 largo_max: int = LARGO_MAX, uva: bool = False):
        self.c = c
        self.dev = dev
        if uva:
            # like ``RequestState.all_token_ids``: pinned host memory seen from the
            # card
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

            self._cpu = torch.zeros(RANURAS, largo_max, dtype=torch.int32,
                                    pin_memory=True)
            self.tok = get_accelerator_view_from_cpu_tensor(self._cpu)
        else:
            self.tok = torch.zeros(RANURAS, largo_max, dtype=torch.int32, device=dev)
        self.largo = [0] * RANURAS
        # ``req_states.total_len`` (on the card in the engine)
        self.total = torch.zeros(RANURAS, dtype=torch.int32, device=dev)
        self.tramo = torch.full((RANURAS + 1,), RESPUESTA, dtype=torch.int32,
                                device=dev)
        self.smp_dtype = smp_dtype

    def entrar(self, r: int, ids: list[int], prompt_len: int | None = None) -> None:
        self.tok[r, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
        self.largo[r] = len(ids)
        self.total[r] = len(ids)
        self.c.entrar(r, len(ids), len(ids) if prompt_len is None else prompt_len)

    def paso(self, filas: list[tuple[int, list[int], int]],
             escribir: bool = True) -> None:
        """``filas``: (slot or -1, emitted tokens, verified draft length).
        ``escribir`` False: the step is seen by the counters but never reaches
        ``all_token_ids`` / ``total_len`` (a thrown step)."""
        n = len(filas)
        smp = torch.full((n, 8), -7, dtype=self.smp_dtype)
        for i, (_, e, _) in enumerate(filas):
            smp[i, :len(e)] = torch.tensor(e, dtype=self.smp_dtype)
        idx = torch.tensor([r for r, _, _ in filas], dtype=torch.int32)
        ns = torch.tensor([len(e) for _, e, _ in filas], dtype=torch.int32)
        nb = np.array([b for _, _, b in filas], dtype=np.int32)
        self.c.verificado(idx.to(self.dev), smp.to(self.dev), ns.to(self.dev), nb,
                          self.tok, self.total, self.tramo)
        if not escribir:
            return
        for r, e, _ in filas:
            if r >= 0 and e:
                L = self.largo[r]
                self.tok[r, L:L + len(e)] = torch.tensor(e, dtype=torch.int32)
                self.largo[r] = L + len(e)
                self.total[r] = L + len(e)

    def quitar(self, r: int) -> None:
        self.c.quitar(r)


def nueva(kernels: bool, dev: str = "cpu", bits: int = 16, P: int = 7) -> C.Copia:
    return C.Copia(RANURAS, P, torch.device(dev), bits=bits, kernels=kernels)


def celda(c: C.Copia, tramo: int, origen: int) -> list[int]:
    return c.cel[tramo, origen].tolist()


def estado(c: C.Copia) -> dict[str, torch.Tensor]:
    return {k: getattr(c, k).cpu() for k in ("tabla", "ultimo", "prompt", "anillo",
                                             "cuenta", "pasos", "cel", "glob",
                                             "cont", "lc", "capa")}


def iguales(a: C.Copia, b: C.Copia) -> None:
    ea, eb = estado(a), estado(b)
    for k in ea:
        assert torch.equal(ea[k], eb[k]), k


# --- the hand cases (shared with the GPU file) ---------------------------------------


def caso_siete_contra_dos(c: C.Copia, dev: str = "cpu", **kw) -> list[dict]:
    """Returns the counters after each step."""
    s = Sim(c, dev, **kw)
    s.entrar(0, list(range(100, 120)) + list(range(100, 108)))
    fotos = []
    for emitidos, a in (([108, 109, 110], 2), ([111, 112], 1),
                        ([113, 114, 500], 2)):
        assert len(emitidos) == a + 1
        s.paso([(0, emitidos, 7)])
        fotos.append({"prompt": celda(c, RESPUESTA, 0),
                      "emitido": celda(c, RESPUESTA, 1),
                      "pasos": c.pasos[RESPUESTA].tolist(),
                      "glob": c.glob.tolist()})
    return fotos


SIETE_ESPERADO = [
    # step 1: the copy 108..114 is open (3 of 7 known)
    {"prompt": [0, 0, 0, 0, 0], "pasos": [1, 2]},
    # step 2: still open (5 known); the step-2 copy (111..117) open too
    {"prompt": [0, 0, 0, 0, 0], "pasos": [2, 3]},
    # step 3: m 7 (a 2, +5), m 4 (a 1, +3), m 2 (a 2, +0)
    {"prompt": [3, 13, 5, 2, 8], "pasos": [3, 5]},
]


def ventanas_en_colision(bits: int) -> tuple[list[int], list[int]]:
    a = list(range(200, 208))
    lugar_a = C.lugar(C.plegar(a), 1 << bits)
    rnd = random.Random(5)
    while True:
        b = [rnd.randrange(300, 400) for _ in range(8)]
        if C.lugar(C.plegar(b), 1 << bits) == lugar_a and b != a:
            return a, b


def caso_colision(c: C.Copia, bits: int, dev: str = "cpu") -> None:
    a, b = ventanas_en_colision(bits)
    s = Sim(c, dev)
    s.entrar(1, a + b + a)
    s.paso([(1, [600, 601], 7)])


def caso_mas_nueva(c: C.Copia, dev: str = "cpu") -> None:
    x = list(range(10, 18))
    c1 = list(range(30, 37))
    c2 = list(range(40, 47))
    s = Sim(c, dev)
    s.entrar(2, x + c1 + x + c2 + [50, 51, 52] + x)
    s.paso([(2, c2 + [999], 7)])


def caso_emitido_cortado(c: C.Copia, dev: str = "cpu") -> None:
    """The emitted 1..8 twice, then 1, 2, 3: the copy of the second 1..8 (from what
    was emitted) has 3 of 7 known when the request leaves."""
    s = Sim(c, dev)
    s.entrar(0, list(range(50, 60)))
    uno_ocho = list(range(1, 9))
    s.paso([(0, uno_ocho, 7)])
    s.paso([(0, uno_ocho, 7)])
    s.paso([(0, [1, 2, 3], 7)])
    s.quitar(0)


def caso_paso_tirado(c: C.Copia, dev: str = "cpu") -> None:
    """The second step is counted but never reaches ``all_token_ids`` /
    ``total_len``: the next step finds ``todos[L0 - 1]`` (6) instead of the last
    sampled token (7)."""
    s = Sim(c, dev)
    s.entrar(3, list(range(60, 80)))
    s.paso([(3, [5, 6], 7)])
    s.paso([(3, [7], 7)], escribir=False)
    s.paso([(3, [8], 7)])
    s.paso([(3, [9], 7)])


def continuacion(c: C.Copia, r: int) -> list[int]:
    """c[0 .. lc) the copy left for the layer in slot ``r``."""
    return c.cont[r, :int(c.lc[r])].tolist()


def caso_continuacion_prompt(c: C.Copia, dev: str = "cpu") -> list[list[int]]:
    """The prompt is x c1 50 51 x[:7] (x = 10..17, c1 = 30..36); the prefill
    sample is 17 (no draft): the anchor ends x again, the copy is c1 (7 tokens,
    c[0] = 30, c[3] = 33). The next step emits 30 31 32: the anchor ends
    x[3:] 30 31 32, whose older occurrence ends at 32 in c1: c = 33 .. 36 then 50
    51 x[0] (cut at P = 7). Returns the copy after each step."""
    x = list(range(10, 18))
    c1 = list(range(30, 37))
    s = Sim(c, dev)
    s.entrar(2, x + c1 + [50, 51] + x[:7])
    s.paso([(2, [17], 0)])
    fotos = [continuacion(c, 2)]
    s.paso([(2, [30, 31, 32], 7)])
    fotos.append(continuacion(c, 2))
    return fotos


CONTINUACION_PROMPT = [list(range(30, 37)), [33, 34, 35, 36, 50, 51, 10]]


def caso_continuacion_cortada(c: C.Copia, dev: str = "cpu") -> list[list[int]]:
    """Period-3 text emitted after a 10-token prompt: 1 2 3 1 2 3 1 2, then 3 1 2.
    After the first step the 8 tokens ending at the anchor never appeared: no copy.
    After the second the same 8 tokens end 3 positions before the anchor: lc = 3
    (the copy stops at the anchor), c = 3 1 2. A request that leaves and a new one
    in its slot start with no copy."""
    s = Sim(c, dev)
    s.entrar(0, list(range(50, 60)))
    s.paso([(0, [1, 2, 3, 1, 2, 3, 1, 2], 7)])
    fotos = [continuacion(c, 0)]
    s.paso([(0, [3, 1, 2], 7)])
    fotos.append(continuacion(c, 0))
    s.quitar(0)
    s.entrar(0, list(range(70, 75)))
    fotos.append(continuacion(c, 0))
    return fotos


CONTINUACION_CORTADA = [[], [3, 1, 2], []]


def caso_al_azar(c: C.Copia, dev: str = "cpu", semilla: int = 0,
                 smp_dtype=torch.int64) -> None:
    """Two-token vocabulary: 8-token windows repeat all the time."""
    rnd = random.Random(semilla)
    s = Sim(c, dev, smp_dtype)
    for r in range(3):
        n = rnd.randrange(5, 60)
        s.entrar(r, [rnd.randrange(2) for _ in range(n)], prompt_len=n - r)
        s.tramo[r] = r
    for paso in range(14):
        filas = []
        for r in range(3):
            if rnd.random() < 0.2:
                continue
            ns = rnd.randrange(1, 9)
            filas.append((r, [rnd.randrange(2) for _ in range(ns)],
                          0 if rnd.random() < 0.15 else 7))
        if paso % 5 == 2:
            filas.append((-1, [1, 0, 1], 7))
        if filas:
            s.paso(filas)
        if paso == 9:
            # one request leaves with copies open and another one takes its slot
            s.quitar(1)
            s.entrar(1, [rnd.randrange(2) for _ in range(30)])
    for r in range(3):
        s.quitar(r)


# --- tests --------------------------------------------------------------------------


@pytest.mark.parametrize("kernels", [False, True])
def test_prompt_copy_hits_seven_while_draft_takes_two(kernels):
    c = nueva(kernels)
    fotos = caso_siete_contra_dos(c)
    for f, e in zip(fotos, SIETE_ESPERADO):
        assert f["prompt"] == e["prompt"]
        assert f["pasos"] == e["pasos"]
        assert f["emitido"] == [0, 0, 0, 0, 0]
        assert f["glob"] == [0, 0, 0, 0]


@pytest.mark.parametrize("kernels", [False, True])
def test_thrown_step_counts_one_desync(kernels):
    c = nueva(kernels)
    caso_paso_tirado(c)
    assert c.glob.tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize("kernels", [False, True])
def test_hash_collision_is_not_a_copy(kernels):
    c = nueva(kernels, bits=4)
    caso_colision(c, 4)
    assert c.glob.tolist() == [1, 0, 0, 0]
    assert c.cel.sum().item() == 0
    assert c.pasos[RESPUESTA].tolist() == [1, 1]
    # with a big table the same request finds its copy (b is not a)
    # (closed at once: 600 is not b[0]; m 0, a 1)
    c = nueva(kernels, bits=16)
    caso_colision(c, 4)
    assert c.glob.tolist() == [0, 0, 0, 0]
    assert celda(c, RESPUESTA, 0) == [1, 0, 1, 0, 0]


@pytest.mark.parametrize("kernels", [False, True])
def test_copy_from_emitted_cut_at_exit(kernels):
    c = nueva(kernels)
    caso_emitido_cortado(c)
    assert celda(c, RESPUESTA, 1) == [1, 3, 2, 1, 1]
    assert celda(c, RESPUESTA, 0) == [0, 0, 0, 0, 0]
    assert c.pasos[RESPUESTA].tolist() == [3, 16]
    assert c.glob.tolist() == [0, 0, 1, 0]


@pytest.mark.parametrize("kernels", [False, True])
def test_newer_occurrence_wins(kernels):
    c = nueva(kernels)
    caso_mas_nueva(c)
    assert celda(c, RESPUESTA, 0) == [1, 7, 7, 0, 0]
    assert c.glob.tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize("kernels", [False, True])
def test_copy_left_for_the_layer(kernels):
    """``cont`` / ``lc`` (the version-5 layer signals): copy from the prompt after
    the prefill sample and from a mix of prompt and emitted text after a draft step;
    a copy cut at the anchor (lc 3); nothing for a new request."""
    c = nueva(kernels)
    assert caso_continuacion_prompt(c) == CONTINUACION_PROMPT
    c = nueva(kernels)
    assert caso_continuacion_cortada(c) == CONTINUACION_CORTADA
    # the control sum the ranks compare: 2 rows through step 4, 1 with a copy
    # (lc 3); the new request has not been verified yet
    ctl = c.control()
    assert {k: ctl[k] for k in C.CAMPOS_CONTROL} == {
        "llamadas": 2, "pasos": 2, "desfases": 0, "filas": 2, "con_copia": 1,
        "suma_lc": 3}
    assert C.linea_control(ctl) == (
        "rango 0 llamadas 2: pasos 2, desfases 0, para la capa filas 2 con copia "
        "1 suma lc 3")


@pytest.mark.parametrize("semilla,bits,smp_dtype", [(0, 6, torch.int64),
                                                    (1, 16, torch.int32),
                                                    (2, 3, torch.int64)])
def test_kernel_matches_reference_random(semilla, bits, smp_dtype):
    ref, ker = nueva(False, bits=bits), nueva(True, bits=bits)
    caso_al_azar(ref, semilla=semilla, smp_dtype=smp_dtype)
    caso_al_azar(ker, semilla=semilla, smp_dtype=smp_dtype)
    iguales(ref, ker)
    assert ref.cel[:, :, 0].sum() > 0


def test_inputs_untouched():
    c = nueva(True)
    s = Sim(c)
    s.entrar(0, list(range(100, 120)) + list(range(100, 108)))
    tok = s.tok.clone()
    idx = torch.tensor([0], dtype=torch.int32)
    smp = torch.tensor([[108, 109, 110, 0, 0, 0, 0, 0]])
    ns = torch.tensor([3], dtype=torch.int32)
    copias = (idx.clone(), smp.clone(), ns.clone())
    total = s.total.clone()
    c.verificado(idx, smp, ns, np.array([7], np.int32), s.tok, s.total, s.tramo)
    assert torch.equal(s.tok, tok) and torch.equal(s.total, total)
    for x, y in zip((idx, smp, ns), copias):
        assert torch.equal(x, y)


def test_switch_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_Q4_VIVO_COPIA", raising=False)
    assert opciones.copia() is False
    monkeypatch.setenv("VLLM_Q4_VIVO_COPIA", "1")
    monkeypatch.setenv("VLLM_Q4_VIVO", "0")
    with pytest.raises(ValueError, match="pide VLLM_Q4_VIVO"):
        opciones.copia()
    monkeypatch.setenv("VLLM_Q4_VIVO", "1")
    assert opciones.copia() is True


def test_ranks_row_equal_ok_different_mal():
    """``vivo_engine`` row ``copia rangos`` from ``/vivo/estado``: two ranks that ran
    the same steps give the same control (ok); a rank whose copy did not get the
    steps, a different control sum, desfases, a rank without the copy (with the
    copy asked for or the layer on), or no verification at all when data is
    required: MAL."""
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"
                           / "idiotsavant" / "qwen4"))
    import vivo_engine as ve

    rangos = []
    for r in range(2):
        c = C.Copia(RANURAS, 7, torch.device("cpu"), kernels=False, rango=r)
        caso_continuacion_cortada(c)
        rangos.append({"rango": r, "copia": c.control()})
    est = {"rangos": rangos, "corrector": {"uso": 1}}
    ok, f = ve.filas_copia_rangos(est, True, exigir_datos=True)
    assert ok and f.startswith("copia rangos ok  2 rangos iguales: llamadas 2"), f
    assert "con copia 1 suma lc 3" in f

    def con(cambio: dict, r: int = 1) -> dict:
        rs = [dict(x, copia=dict(x["copia"])) for x in rangos]
        rs[r]["copia"].update(cambio)
        return {**est, "rangos": rs}

    # rank 1 never verified (its copy got no data): every field differs
    callado = C.Copia(RANURAS, 7, torch.device("cpu"), kernels=False, rango=1)
    for e in (con(callado.control()), con({"suma_lc": 4}), con({"con_copia": 0}),
              con({"pasos": 3}), con({"llamadas": 3})):
        ok, f = ve.filas_copia_rangos(e, True, exigir_datos=False)
        assert not ok and "no coinciden" in f, f
    ok, f = ve.filas_copia_rangos(con({"desfases": 1}, 0), True, False)
    assert not ok and "no coinciden" in f, f
    both = con({"desfases": 1}, 0)
    both["rangos"][1]["copia"]["desfases"] = 1
    ok, f = ve.filas_copia_rangos(both, True, False)
    assert not ok and "desfases 1" in f, f
    sin = {**est, "rangos": [rangos[0], {"rango": 1, "copia": None}]}
    ok, f = ve.filas_copia_rangos(sin, True, False)
    assert not ok and "sin la copia en el rango [1]" in f, f
    nada = {"rangos": [{"rango": 0, "copia": None}, {"rango": 1, "copia": None}],
            "corrector": None}
    assert ve.filas_copia_rangos(nada, False, False)[0]
    assert not ve.filas_copia_rangos(nada, True, False)[0]
    # since signal version 6 the layer does not read the copy: no copy with the
    # layer on and the counters not asked for is fine
    assert ve.filas_copia_rangos({**nada, "corrector": {}}, False, False)[0]
    cero = [{"rango": r, "copia": C.Copia(RANURAS, 7, torch.device("cpu"),
                                          kernels=False, rango=r).control()}
            for r in range(2)]
    assert ve.filas_copia_rangos({"rangos": cero}, True, False)[0]
    ok, f = ve.filas_copia_rangos({"rangos": cero}, True, True)
    assert not ok and "ningun rango recibio" in f, f


def test_log_lines_and_engine_rows():
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"
                           / "idiotsavant" / "qwen4"))
    import vivo_engine as ve

    c = nueva(False)
    caso_siete_contra_dos(c)
    lineas = c.lineas()
    assert lineas[0] == ("pasos 3; perdidas por colision 0 de 3 (0.00 %); pisadas 0, "
                         "cortadas 0, desfases 0")
    assert lineas[1].startswith("carga del prompt: 1 pedidos, 28 tokens por pedido")
    assert ("respuesta prompt: copias 3 m 13 a 5 m>a 2 ganancia 8; tramo: pasos 3 "
            "a 5") in lineas
    assert len(lineas) == 2 + 2 * len(opciones.TRAMOS)
    pre = "(EngineCore pid=1) WARNING 12-17 10:00:00 [copia.py:99] [Q4 VIVO COPIA] "
    # the control lines of every rank (``rango R ...``), interleaved with the
    # block of rank 0, do not enter the block rows
    ctl = pre + C.linea_control({**c.control(), "rango": 1}) + "\n"
    texto = (pre + "rango 0: instalada\n" + pre + "instalada: tabla\n" + pre
             + "pasos 1; perdidas por colision 0 de 0 (-); pisadas 0, cortadas 0, "
             "desfases 3\n" + "".join(pre + x + "\n" + ctl for x in lineas))
    ok, filas = ve.filas_copia(texto)
    assert ok
    assert filas[0] == "vivo copia   ok  " + lineas[0]
    assert len(filas) == len(lineas)
    big = C.Copia(RANURAS, 7, torch.device("cpu"), bits=4, kernels=False)
    # a day of traffic is ~1e5 steps per tramo
    big.pasos.fill_(10**6)
    big.cel.fill_(10**6)
    big.glob.fill_(10**6)
    assert all(len("vivo copia   ok  " + x) <= 140 for x in big.lineas())
    for viejo, nuevo_ in (("pisadas 0", "pisadas 2"), ("desfases 0", "desfases 1")):
        ok, filas = ve.filas_copia(texto.replace(viejo, nuevo_))
        assert not ok and filas[0].startswith("vivo copia   MAL")
    assert ve.filas_copia("") == (True, [])
    ok, filas = ve.filas_copia(pre + "instalada: tabla\n")
    assert not ok and "sin lineas" in filas[0]
