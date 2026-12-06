# SPDX-License-Identifier: Apache-2.0
"""SK-43 (router del MoE de Qwen4 en un lanzamiento): el kernel contra su emulacion.

ESTE TEST NO SE PUDO CORRER: se escribio en una sesion sin GPU. El kernel compila,
ensambla para sm_86 y pasa la auditoria de punto flotante, pero nada de lo que sigue
esta comprobado en una placa hasta que alguien lo corra.

Que garantiza (cuando corre)
----------------------------
* Bit a bit igual a la emulacion (tools/idiotsavant/qwen4_looped/sk43_emu.py): los
  logits fp32 de los 256 expertos y de la compuerta (son operaciones IEEE en orden
  fijo), los 8 expertos elegidos y su orden, ``sorted_ids``, ``expert_ids`` y el
  total con relleno. No hay tolerancia: una diferencia es un error.
* ``topk_w`` (pesos y compuerta) a menos de ``sk43_emu.TOL_PESO`` de la emulacion: el
  kernel usa ex2 y rcp aproximadas y la emulacion las de numpy. Es la unica salida
  con tolerancia, y es una cota estimada (unos ulp de fp32), no medida en GPU.
* El paso de fase con contadores atomicos funciona con los bloques corriendo de
  verdad en paralelo: lanzamientos repetidos dan lo mismo y dejan los contadores en
  cero. Es lo que la emulacion y las pruebas en CPU no pueden ver.
* Los empates van al indice menor y los indices son los de
  ``moe_align_block_size`` (se comparan ademas con la reimplementacion en Python
  de tests/idiotsavant/test_sk43_emu.py).
* El kernel no derrama registros a memoria local.

Como correrlo (en la placa, con la imagen del fork)::

    pytest -q tests/idiotsavant/test_sk43.py
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk43_emu as base  # noqa: E402

emu = base.emu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

COLS_LG = 264
CENTINELA = -7
_K = None


def _kernel():
    global _K
    if _K is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        _K = Kernel("sk43_router.cu", "sk43_router", warps=8)
    return _K


def lanzar(x: np.ndarray, w: np.ndarray, veces: int = 1) -> list[dict]:
    """Lanza sk43_router ``veces`` veces sobre los mismos buffers de trabajo."""
    dev = torch.device("cuda")
    m = x.shape[0]
    xt = torch.from_numpy(x).to(dev)
    wt = torch.from_numpy(w).to(dev)
    lg = torch.zeros(emu.FILAS_MAX * COLS_LG, dtype=torch.int32, device=dev)
    cuenta = torch.zeros(emu.FILAS_MAX + 1, dtype=torch.int32, device=dev)
    salidas = []
    for _ in range(veces):
        ids = torch.full((m, emu.SLOTS), CENTINELA, dtype=torch.int32, device=dev)
        pesos = torch.full((m, emu.SLOTS), -7.0, dtype=torch.float32, device=dev)
        orden = torch.full((emu.CAP_ORDEN,), CENTINELA, dtype=torch.int32, device=dev)
        eid = torch.full((emu.CAP_EID,), CENTINELA, dtype=torch.int32, device=dev)
        npp = torch.full((1,), CENTINELA, dtype=torch.int32, device=dev)
        _kernel().lanzar(
            (33, m), [xt, wt, lg, cuenta, ids, pesos, orden, eid, npp], sync=True
        )
        salidas.append(
            dict(
                lg=lg.cpu().numpy().view(np.uint32).reshape(emu.FILAS_MAX, COLS_LG),
                cuenta=cuenta.cpu().numpy(),
                topk_ids=ids.cpu().numpy(),
                topk_w=pesos.cpu().numpy(),
                sorted_ids=orden.cpu().numpy(),
                expert_ids=eid.cpu().numpy(),
                npp=int(npp.item()),
            )
        )
    return salidas


def comparar(sal: dict, ref) -> float:
    """Lo que escribio el kernel contra la emulacion; devuelve el error de topk_w."""
    m = ref.topk_ids.shape[0]
    logits = sal["lg"][:m, : emu.EXPERTOS + 1]
    assert np.array_equal(logits, ref.logits.view(np.uint32)), "logits"
    assert np.array_equal(sal["topk_ids"], ref.topk_ids), "topk_ids"
    assert np.array_equal(sal["sorted_ids"], ref.sorted_ids), "sorted_ids"
    assert np.array_equal(sal["expert_ids"], ref.expert_ids), "expert_ids"
    assert sal["npp"] == ref.npp, "npp"
    assert not sal["cuenta"].any(), "los contadores no quedaron en cero"
    err = float(np.abs(sal["topk_w"] - ref.topk_w).max())
    assert err <= emu.TOL_PESO, err
    return err


@pytest.mark.parametrize("m", [1, 2, 7, 16, 17, 28, 29, 33, 36])
def test_igual_a_la_emulacion(m):
    peor = 0.0
    for semilla in (0, 1, 2):
        x, w = base._datos(100 * m + semilla, m)
        peor = max(peor, comparar(lanzar(x, w)[0], emu.sk43_router(x, w)))
    print(f"\nsk43_router M={m}: error de topk_w contra la emulacion {peor:.3g}")


def test_indices_de_moe_align_block_size():
    x, w = base._datos(7, emu.FILAS_MAX)
    sal = lanzar(x, w)[0]
    ref_s, ref_e, ref_npp = base._alinear_ref(
        sal["topk_ids"], emu.BLOQUE, emu.EXPERTOS + 1
    )
    assert sal["npp"] == ref_npp
    assert np.array_equal(sal["sorted_ids"][: ref_s.size], ref_s)
    assert (sal["sorted_ids"][ref_s.size :] == emu.FILAS_MAX * emu.SLOTS).all()
    assert np.array_equal(sal["expert_ids"][: ref_e.size], ref_e)
    assert (sal["expert_ids"][ref_e.size :] == -1).all()


def test_empates_y_fila_de_ceros():
    x, w = base._datos(8, 5)
    x = np.abs(x)
    x[4] = 0
    w[[200, 5, 17]] = np.float16(0.25)
    w[[40, 41]] = w[39]
    sal = lanzar(x, w)[0]
    comparar(sal, emu.sk43_router(x, w))
    assert (sal["topk_ids"][:4, :3] == [5, 17, 200]).all()
    assert sal["topk_ids"][4].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 256]
    uniforme = np.array([0.125] * 8 + [0.5], dtype=np.float32)
    assert np.abs(sal["topk_w"][4] - uniforme).max() <= emu.TOL_PESO


def test_lanzamientos_repetidos():
    x, w = base._datos(9, emu.FILAS_MAX)
    ref = emu.sk43_router(x, w)
    for sal in lanzar(x, w, veces=50):
        comparar(sal, ref)
    x1, w1 = base._datos(10, 1)
    ref1 = emu.sk43_router(x1, w1)
    for sal in lanzar(x1, w1, veces=50):
        comparar(sal, ref1)


def test_sin_derrame():
    r = _kernel().recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
