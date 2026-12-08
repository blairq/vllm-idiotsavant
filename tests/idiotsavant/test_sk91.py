# SPDX-License-Identifier: Apache-2.0
"""SK-91 (orden por experto determinista del MoE del Qwen4, VLLM_Q4_MOE_ORDEN_SK) en
la placa. Va por el panel, nunca con pytest suelto:

    .venv/bin/python tools/idiotsavant/qwen4_looped/kernel_q4.py test_sk91.py --fondo

Que garantiza
-------------
* Bit a bit igual a su emulacion (sk91_emu.py) en [0, npp) de sorted_ids, en
  [0, npp / B) de expert_ids y en npp, con 17, 100, 1000 (bloque 48), 1502 y 2048 filas
  y el bloque de Marlin de cada largo; con expertos concentrados (todas las filas al
  mismo 8) y con el ruteo real de una distribucion sesgada.
* Las mismas entradas dos veces dan los mismos bits (y lo mismo en un grafo CUDA).
* Lo mismo que moe_align_block_size de vLLM ordenado dentro de cada experto
  (moe_q4.orden_estable): el mismo formato que espera Marlin.
* ``test_tiempos``: us por llamada (eventos CUDA, 200 llamadas) de SK-91 contra
  moe_align_block_size con 1, 8, 17, 1502 y 2048 filas. Imprime ``fila sk91 ...``.
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import sk91_emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="sin placa")


def _bloque(T):
    from vllm.idiotsavant import moe_q4

    return moe_q4.bloque_marlin(T, 4)


def _ids8(T, semilla, concentrado=False):
    rng = np.random.default_rng(semilla)
    if concentrado:
        fila = rng.choice(256, 8, replace=False)
        return np.tile(fila, (T, 1)).astype(np.int32)
    # sesgada: unos pocos expertos populares, como un ruteo real
    pesos = rng.zipf(1.5, 256).astype(np.float64)
    pesos /= pesos.sum()
    return np.stack([rng.choice(256, 8, replace=False, p=pesos)
                     for _ in range(T)]).astype(np.int32)


def _sk91(ids8):
    from vllm.idiotsavant import moe_q4

    i8 = torch.from_numpy(ids8).cuda().contiguous()
    orden, eids, npp = moe_q4.orden_sk91(i8, _bloque(ids8.shape[0]))
    torch.cuda.synchronize()
    n = int(npp.item())
    b = _bloque(ids8.shape[0])
    return orden[:n].cpu().numpy(), eids[: n // b].cpu().numpy(), n


@pytest.mark.parametrize("T", [17, 100, 1000, 1502, 2048])
@pytest.mark.parametrize("concentrado", [False, True])
def test_bit_a_bit_con_la_emulacion_y_repetible(T, concentrado):
    ids8 = _ids8(T, T, concentrado)
    o, e, n = _sk91(ids8)
    ro, re_, rn = sk91_emu.sk91(ids8, _bloque(T))
    assert n == rn
    np.testing.assert_array_equal(o, ro)
    np.testing.assert_array_equal(e, re_)
    o2, e2, n2 = _sk91(ids8)
    assert n2 == n and np.array_equal(o2, o) and np.array_equal(e2, e)


def test_igual_a_moe_align_ordenado():
    from vllm.idiotsavant import moe_q4
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    T = 1502
    ids8 = _ids8(T, 7)
    b = _bloque(T)
    ids = torch.from_numpy(np.concatenate([ids8, np.full((T, 1), 256, np.int32)], 1))
    orden, eids, npp = moe_align_block_size(ids.cuda(), b, 257, None,
                                            ignore_invalid_experts=True)
    orden = moe_q4.orden_estable(orden, eids, npp, b, ids.numel())
    n = int(npp.item())
    o, e, n91 = _sk91(ids8)
    assert n91 == n
    np.testing.assert_array_equal(o, orden[:n].cpu().numpy())
    np.testing.assert_array_equal(e, eids[: n // b].cpu().numpy())


def test_en_grafo():
    from vllm.idiotsavant import moe_q4

    T = 1502
    ids8 = _ids8(T, 3)
    i8 = torch.from_numpy(ids8).cuda()
    moe_q4.orden_sk91(i8, _bloque(T))          # carga fuera de la captura
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        orden, eids, npp = moe_q4.orden_sk91(i8, _bloque(T))
    salidas = []
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        n = int(npp.item())
        salidas.append(orden[:n].cpu().numpy().copy())
    ro, _, rn = sk91_emu.sk91(ids8, _bloque(T))
    assert n == rn
    for s in salidas:
        np.testing.assert_array_equal(s, ro)


def _us(fn, veces=200):
    for _ in range(10):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(veces):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / veces


def test_tiempos():
    from vllm.idiotsavant import moe_q4
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    for T in (1, 8, 17, 1502, 2048):
        b = _bloque(T)
        ids8 = _ids8(T, T)
        i8 = torch.from_numpy(ids8).cuda()
        ids = torch.cat([i8, torch.full_like(i8[:, :1], 256)], 1)
        def sk91(i8=i8, b=b):
            return moe_q4.orden_sk91(i8, b)

        def alinear(ids=ids, b=b):
            return moe_align_block_size(ids, b, 257, None, ignore_invalid_experts=True)

        def cat_alinear(i8=i8, b=b):
            return alinear(torch.cat([i8, torch.full_like(i8[:, :1], 256)], 1), b)

        t91, tal, tcat = _us(sk91), _us(alinear), _us(cat_alinear)
        print(f"fila sk91 T={T} B={b}: SK-91 {t91:.1f} us, moe_align {tal:.1f} us, "
              f"cat + moe_align {tcat:.1f} us")
