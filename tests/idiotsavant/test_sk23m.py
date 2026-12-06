# SPDX-License-Identifier: Apache-2.0
"""SK-23m (silu*mul + Hadamard 512 entera + int8 por fila): el kernel contra su
emulacion.

ESTE TEST NO SE PUDO CORRER: se escribio en una sesion sin GPU. El kernel compila,
ensambla para sm_86 y pasa la auditoria de punto flotante, pero nada de lo que sigue
esta comprobado en una placa hasta que alguien lo corra.

Que garantiza (cuando corre)
----------------------------
* El int8 del kernel difiere del de la emulacion
  (tools/idiotsavant/qwen4_looped/sk23m_emu.py) a lo sumo en UN paso, en menos de
  FRACCION de los elementos, y la escala de la fila en menos de
  ``sk23m_emu.TOL_ESC`` relativo. No puede pedirse igualdad bit a bit: la SiLU usa
  ex2 y rcp aproximadas de la GPU, un ulp de silu*mul puede mover en 1 el entero de
  21 bits que entra a la Hadamard, y eso cambia el redondeo a int8 donde
  h * 127 / hm cae a ~1e-3 de un medio. Todo lo demas (Hadamard, maximos, redondeo)
  es entero. FRACCION y TOL_ESC son cotas estimadas, no medidas en GPU.
* Lo mismo contra la referencia en float64 (silu(g) * u, producto por H / sqrt(512),
  int8 por fila como ``per_token_quant_int8``): a lo sumo un paso, y descuantizado
  a menos de medio paso + HOLGURA.
* Fila de ceros -> q = 0 y escala 0. La escala global multiplica la escala y no
  toca el int8. Con una sola fila o con 324 el resultado de cada fila es el mismo.
* El kernel no derrama registros a memoria local.

Como correrlo (en la placa, con la imagen del fork)::

    pytest -q tests/idiotsavant/test_sk23m.py
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk23m_emu as base  # noqa: E402

emu = base.emu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

FRACCION = 2e-3
_K = None


def _kernel():
    global _K
    if _K is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        _K = Kernel("sk23m_silu_had_q8.cu", "sk23m", warps=1)
    return _K


def lanzar(x: np.ndarray, gscale: float):
    """Lanza sk23m sobre x fp16 [R][1024]; devuelve (q int8 [R][512], esc fp32 [R])."""
    dev = torch.device("cuda")
    r = x.shape[0]
    xt = torch.from_numpy(x).to(dev)
    q = torch.full((r, base.N), -99, dtype=torch.int8, device=dev)
    esc = torch.full((r,), -7.0, dtype=torch.float32, device=dev)
    gs = torch.tensor([gscale], dtype=torch.float32, device=dev)
    _kernel().lanzar((r, 1), [xt, q, esc, gs], sync=True)
    return q.cpu().numpy(), esc.cpu().numpy()


def comparar(q: np.ndarray, esc: np.ndarray, x: np.ndarray, gscale: float) -> dict:
    """Lo que escribio el kernel contra la emulacion y contra la referencia float64."""
    q_emu, esc_emu = emu.sk23m(x, gscale)
    z = base._rotado_ref(x)
    q_ref, esc_ref = base._int8_ref(z)
    nula = ~z.any(axis=1)
    assert not q[nula].any() and not esc[nula].any(), "fila de ceros"
    viva = ~nula
    dif_emu = q[viva].astype(np.int64) - q_emu[viva]
    dif_ref = q[viva].astype(np.int64) - q_ref[viva]
    deq = q[viva] * (esc[viva, None].astype(np.float64) / gscale)
    medido = dict(
        fraccion_emu=float((dif_emu != 0).mean()),
        fraccion_ref=float((dif_ref != 0).mean()),
        esc_emu=float(np.abs(esc[viva] / esc_emu[viva] - 1).max()),
        esc_ref=float(np.abs(esc[viva] / (esc_ref[viva] * gscale) - 1).max()),
        pasos_ref=float((np.abs(deq - z[viva]) / esc_ref[viva, None]).max()),
    )
    assert np.abs(dif_emu).max() <= 1 and np.abs(dif_ref).max() <= 1, medido
    assert medido["fraccion_emu"] < FRACCION, medido
    assert medido["fraccion_ref"] < base.FRACCION, medido
    assert medido["esc_emu"] < emu.TOL_ESC, medido
    assert medido["esc_ref"] < 2 * base.TOL_ESC_REF, medido
    assert medido["pasos_ref"] <= 0.5 + base.HOLGURA, medido
    return medido


@pytest.mark.parametrize("caso", base.CASOS)
def test_igual_a_la_emulacion_a_un_paso(caso):
    x = base._filas(caso, semilla=11)
    q, esc = lanzar(x, 1.0)
    print(f"\nsk23m {caso}:", comparar(q, esc, x, 1.0))


def test_escala_global_y_filas_independientes():
    x = base._filas("cresta", semilla=12, filas=40)
    x[7] = 0
    q1, e1 = lanzar(x, 1.0)
    q2, e2 = lanzar(x, 0.37)
    comparar(q2, e2, x, 0.37)
    assert np.array_equal(q1, q2)
    assert not q1[7].any() and e1[7] == 0
    for f in (0, 17, 39):
        qf, ef = lanzar(x[f : f + 1], 1.0)
        assert np.array_equal(qf[0], q1[f]) and ef[0] == e1[f]


def test_lanzamientos_repetidos():
    x = base._filas("normal", semilla=13)
    q0, e0 = lanzar(x, 1.0)
    for _ in range(20):
        q, e = lanzar(x, 1.0)
        assert np.array_equal(q, q0) and np.array_equal(e, e0)


def test_sin_derrame():
    r = _kernel().recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
