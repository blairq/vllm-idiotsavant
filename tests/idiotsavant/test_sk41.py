# SPDX-License-Identifier: Apache-2.0
"""SK-41 en la placa contra su emulacion.

Que garantiza
-------------
* La entrada de la subcapa que escribe el kernel es bit a bit la de
  ``tools/idiotsavant/qwen4_looped/sk41_emu.py``, con 1, 9 y 36 filas de token y z con
  el paso real (272 columnas: 256 de down, 4 de inject y relleno). No hay tolerancia:
  cada cuenta flotante del kernel es una operacion IEEE con redondeo al mas cercano y
  la emulacion las hace en el mismo orden (incluido el arbol de la GEMV).
* Lo que haya en las columnas 256 en adelante de z no cambia la salida.
* ptxas no derrama registros.

Unica diferencia admitida entre kernel y emulacion: FTZ (el kernel lleva a cero un
intermedio fp32 subnormal). Con estos datos no se espera ninguno; si aparece una
diferencia el test falla y dice cuantos elementos y por cuanto.

ESTADO: este test NO se corrio. Se escribio en una sesion sin GPU. Ahi se comprobo que
el fuente compila, ensambla y pasa ``ptx_sin_fp.py --estricto``, y que la emulacion
pasa ``test_sk41_emu.py``. Falta lo que mide este archivo: que el SASS que corre en la
placa de lo mismo que la emulacion.

    pytest -q tests/idiotsavant/test_sk41.py        # en la placa, con nvcc en el PATH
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

import sk41_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
F16 = np.float16
HS, HC, RANGO, PASO_Z = 2048, 4, 256, 272
BLOQUES_POR_FILA = 16
FILAS = (1, 9, 36)


def _kernel():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk41_hc_compuerta.cu", "sk41_hc_compuerta", warps=4)


def _datos(filas):
    g = np.random.default_rng(4100 + filas)
    return dict(
        z=(3 * g.standard_normal((filas, PASO_Z))).astype(F16),
        xn=(1.5 * g.standard_normal((filas, HC * HS))).astype(F16),
        up=(0.25 * g.standard_normal((HC * HS, RANGO))).astype(F16),
    )


def _lanzar(d):
    filas = d["z"].shape[0]
    t = {k: torch.from_numpy(v).to(DEV) for k, v in d.items()}
    ent = torch.zeros((filas, HS), dtype=torch.float16, device=DEV)
    args = [t["z"], t["xn"], t["up"], ent, PASO_Z]
    _kernel().lanzar((filas, BLOQUES_POR_FILA), args, sync=True)
    return ent.cpu().numpy()


def _bit_a_bit(a, ref, nombre):
    distintos = a.view(np.uint16) != ref.view(np.uint16)
    if distintos.any():
        dif = np.abs(a.astype(np.float64) - ref.astype(np.float64))[distintos].max()
        pytest.fail(
            f"{nombre}: {int(distintos.sum())} de {distintos.size} elementos "
            f"distintos de la emulacion, max |dif| {dif:.3e}"
        )


@pytest.mark.parametrize("filas", FILAS)
def test_bit_a_bit(filas):
    d = _datos(filas)
    _bit_a_bit(_lanzar(d), emu.sk41_hc_compuerta(d["z"], d["xn"], d["up"]), "entrada")


def test_el_relleno_de_z_no_entra():
    d = _datos(9)
    ref = _lanzar(d)
    d["z"][:, RANGO:] = F16(1000)
    _bit_a_bit(_lanzar(d), ref, "entrada con otro relleno")


def test_sin_derrame():
    r = _kernel().recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
