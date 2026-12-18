# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the copy counters (``copia_kernels.py``): the compiled kernels on
the card against the hand-computed counts and the torch reference on the CPU, with
the cases of ``test_vivo_copia_cpu.py``.

* ``test_hand_cases_on_gpu``: the prompt copy that hits 7 while the draft took 2,
  the hash collision, the thrown step (one ``desfases``), the newer occurrence, and
  the copy from the emitted tokens cut when the request leaves give the
  hand-computed counts.
* ``test_copy_left_for_the_layer_on_gpu``: the copy left for the layer signals
  (from the prompt, from prompt and emitted text, cut at the anchor, none for a new
  request).
* ``test_uva_tokens_on_gpu``: the same with ``all_token_ids`` in pinned host
  memory read from the card (UVA), as in the engine.
* ``test_random_matches_reference_on_gpu``: random streams: every table and counter
  equals the CPU reference.
* ``test_long_prompt_load_on_gpu``: a 40 000-token prompt into the engine-size
  table (2**20 entries): same table as the reference, and the load is timed.
* ``test_kernels_compiled_not_interpreted``: the kernels went through the compiler
  for the card.

Run through the panel: ``lanzar_q4.py pruebas test_vivo_copia_placa.py --fondo``.
"""

from __future__ import annotations

import os

os.environ["TRITON_INTERPRET"] = "0"

import pathlib  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import test_vivo_copia_cpu as T  # noqa: E402

from vllm.idiotsavant.vivo import copia as C  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = "cuda"
R = T.RESPUESTA


def test_hand_cases_on_gpu():
    c = T.nueva(True, DEV)
    for f, e in zip(T.caso_siete_contra_dos(c, DEV), T.SIETE_ESPERADO):
        assert f["prompt"] == e["prompt"] and f["pasos"] == e["pasos"]
        assert f["emitido"] == [0, 0, 0, 0, 0] and f["glob"] == [0, 0, 0, 0]

    c = T.nueva(True, DEV, bits=4)
    T.caso_colision(c, 4, DEV)
    assert c.glob.tolist() == [1, 0, 0, 0] and c.cel.sum().item() == 0

    c = T.nueva(True, DEV)
    T.caso_paso_tirado(c, DEV)
    assert c.glob.tolist() == [0, 0, 0, 1]

    c = T.nueva(True, DEV)
    T.caso_mas_nueva(c, DEV)
    assert T.celda(c, R, 0) == [1, 7, 7, 0, 0]

    c = T.nueva(True, DEV)
    T.caso_emitido_cortado(c, DEV)
    assert T.celda(c, R, 1) == [1, 3, 2, 1, 1]
    assert c.glob.tolist() == [0, 0, 1, 0]


def test_copy_left_for_the_layer_on_gpu():
    """``cont`` / ``lc`` for the layer signals on the card: copy from the prompt
    (c[0] = 30 and c[3] = 33 after the prefill sample), from prompt and emitted
    text after a draft step, cut at the anchor (lc 3), none for a new request."""
    c = T.nueva(True, DEV)
    got = T.caso_continuacion_prompt(c, DEV)
    assert got == T.CONTINUACION_PROMPT, got
    assert got[0][0] == 30 and got[0][3] == 33
    c = T.nueva(True, DEV)
    got2 = T.caso_continuacion_cortada(c, DEV)
    assert got2 == T.CONTINUACION_CORTADA, got2
    # the control sum the ranks compare (``vivo_engine`` row ``copia rangos``)
    ref = T.nueva(False)
    T.caso_continuacion_cortada(ref)
    assert c.control() == ref.control()
    assert {k: c.control()[k] for k in ("filas", "con_copia", "suma_lc")} == {
        "filas": 2, "con_copia": 1, "suma_lc": 3}
    print(f"copia para la capa: prompt {got}; cortada en el ancla {got2}")


def test_uva_tokens_on_gpu():
    c = T.nueva(True, DEV)
    fotos = T.caso_siete_contra_dos(c, DEV, uva=True)
    assert fotos[-1]["prompt"] == T.SIETE_ESPERADO[-1]["prompt"]


@pytest.mark.parametrize("semilla,bits", [(0, 6), (1, 16), (2, 3), (3, 20)])
def test_random_matches_reference_on_gpu(semilla, bits):
    ref, ker = T.nueva(False, bits=bits), T.nueva(True, DEV, bits=bits)
    T.caso_al_azar(ref, semilla=semilla)
    T.caso_al_azar(ker, DEV, semilla=semilla)
    T.iguales(ref, ker)
    assert ref.cel[:, :, 0].sum() > 0


def test_long_prompt_load_on_gpu():
    n = 40_000
    rnd = random.Random(7)
    ids = [rnd.randrange(50) for _ in range(n)]
    ref, ker = T.nueva(False, bits=C.BITS), T.nueva(True, DEV, bits=C.BITS)
    for c, dev in ((ref, "cpu"), (ker, DEV)):
        s = T.Sim(c, dev, largo_max=n + 64)
        s.entrar(3, ids)
        s.paso([(3, [1, 2], 7)])
    torch.cuda.synchronize()
    T.iguales(ref, ker)
    cu = ker.cuentas()
    assert cu["cargas"] == 1 and cu["ms_medidos"] == 1
    print(f"carga del prompt de {n} tokens: {cu['ms_medio']:.3f} ms en la placa")
    assert cu["ms_medio"] > 0


def test_kernels_compiled_not_interpreted():
    """Runs last: the kernels above were compiled for the card."""
    from triton.runtime.jit import JITFunction

    from vllm.idiotsavant.vivo import copia_kernels as CK

    for nombre in ("copia_cargar_kernel", "copia_paso_kernel", "copia_cerrar_kernel"):
        k = getattr(CK, nombre)
        assert isinstance(k, JITFunction), f"{nombre}: {type(k).__name__}"
        compilados = sum(len(x[0]) for x in k.device_caches.values())
        print(f"{nombre}: compilado para la placa, {compilados} variantes")
        assert compilados > 0, nombre
