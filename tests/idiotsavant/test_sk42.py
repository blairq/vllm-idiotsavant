# SPDX-License-Identifier: Apache-2.0
"""SK-42 en la placa contra su emulacion.

Que garantiza
-------------
* El int8 y la escala por fila que escribe el kernel son bit a bit los de
  ``tools/idiotsavant/qwen4_looped/sk42_emu.py``, con 1, 9 y 36 filas de token. El
  camino del int8 es entero (sin modo de redondeo ni FTZ) y la escala son una conversion
  y dos productos IEEE: no hay tolerancia ni salvedad.
* Lo mismo con los casos de borde: fila de ceros, empates del redondeo, el fp16 mas
  grande, subnormales, infinito y cero negativo.
* ptxas no derrama registros.

ESTADO: este test NO se corrio. Se escribio en una sesion sin GPU. Ahi se comprobo que
el fuente compila, ensambla y pasa ``ptx_sin_fp.py --estricto``, y que la emulacion
pasa ``test_sk42_emu.py``. Falta lo que mide este archivo: que el SASS que corre en la
placa de lo mismo que la emulacion.

    pytest -q tests/idiotsavant/test_sk42.py        # en la placa, con nvcc en el PATH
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

import sk42_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, GSCALE = 2048, 0.0123
FILAS = (1, 9, 36)


def _kernel():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk42_had_q8.cu", "sk42_had_q8", warps=8)


def _signos():
    g = np.random.default_rng(20260924)
    return g.choice([-1, 1], HS).astype(np.int32)


def _comparar(x, signos):
    filas = x.shape[0]
    q_ref, esc_ref = emu.sk42_had_q8(x, signos, GSCALE)
    q = torch.zeros((filas, HS), dtype=torch.int8, device=DEV)
    esc = torch.zeros(filas, dtype=torch.float32, device=DEV)
    gscale = torch.tensor([GSCALE], dtype=torch.float32, device=DEV)
    args = [
        torch.from_numpy(x).to(DEV),
        torch.from_numpy(signos).to(DEV),
        q,
        esc,
        gscale,
    ]
    _kernel().lanzar((filas, 1), args, sync=True)
    q, esc = q.cpu().numpy(), esc.cpu().numpy()
    distintos = int((q != q_ref).sum())
    assert distintos == 0, f"int8: {distintos} de {q.size} distintos de la emulacion"
    assert np.array_equal(esc.view(np.uint32), esc_ref.view(np.uint32)), (esc, esc_ref)


@pytest.mark.parametrize("filas", FILAS)
def test_bit_a_bit(filas):
    g = np.random.default_rng(4200 + filas)
    x = g.standard_normal((filas, HS)) * 10.0 ** g.integers(-3, 3, (filas, 1))
    x[:, g.choice(HS, 3, replace=False)] *= 40.0
    _comparar(x.astype(np.float16), _signos())


def test_casos_de_borde():
    x = np.zeros((6, HS), np.float16)
    x[1, 0], x[1, 1] = 3, 1
    x[2, 7], x[2, 700] = 381, -127
    x[3] = np.float16(65504)
    x[4, :4] = [np.float16(2.0**-24), -np.float16(2.0**-24), np.inf, -0.0]
    x[5] = -x[0]
    _comparar(x, _signos())
    _comparar(x, np.ones(HS, np.int32))


def test_sin_derrame():
    r = _kernel().recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
