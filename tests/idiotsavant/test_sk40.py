# SPDX-License-Identifier: Apache-2.0
"""SK-40 y SK-40b en la placa contra su emulacion.

Que garantiza
-------------
* El residuo actualizado y la entrada normada que escriben los kernels son bit a bit los
  de ``tools/idiotsavant/qwen4_looped/sk40_emu.py``, con 1, 9 y 36 filas de token. No
  hay tolerancia: cada cuenta flotante del kernel es una operacion IEEE con redondeo al
  mas cercano y la emulacion las hace en el mismo orden.
* En sitio (``ho`` es ``h``) da lo mismo que con salida aparte.
* Sin nada pendiente (fila de ceros con paso 0) el residuo no cambia.
* ptxas no derrama registros.

Unica diferencia admitida entre kernel y emulacion: FTZ (el kernel lleva a cero un
intermedio fp32 subnormal). Con estos datos no se espera ninguno; si aparece una
diferencia el test falla y dice cuantos elementos y por cuanto.

ESTADO: este test NO se corrio. Se escribio en una sesion sin GPU. Ahi se comprobo que
los fuentes compilan, ensamblan y pasan ``ptx_sin_fp.py --estricto``, y que la emulacion
pasa ``test_sk40_emu.py``. Falta lo que mide este archivo: que el SASS que corre en la
placa de lo mismo que la emulacion.

    pytest -q tests/idiotsavant/test_sk40.py        # en la placa, con nvcc en el PATH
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

import sk40_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
F16 = np.float16
HS, HC, EPS = 2048, 4, 1e-6
PASO_Z, COL_INY = 272, 256
FILAS = (1, 9, 36)


def _kernel(nombre):
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel(f"{nombre}.cu", nombre, warps=8)


def _datos(filas):
    g = np.random.default_rng(4000 + filas)
    h = g.standard_normal((filas, HC, HS)) * np.array([1.0, 3.0, 0.5, 8.0])[:, None]
    h[:, :, g.choice(HS, 3, replace=False)] *= 40.0
    p = g.random((filas, 9)).astype(np.float32)
    p[:, :8] /= p[:, :8].sum(-1, keepdims=True)
    return dict(
        h=h.reshape(filas, -1).astype(F16),
        w=(0.3 * g.standard_normal(HC * HS)).astype(F16),
        y=(2 * g.standard_normal((filas, HS))).astype(F16),
        y9=(3 * g.standard_normal((filas, 9, HS))).astype(F16),
        p=p,
        z=(3 * g.standard_normal((filas, PASO_Z))).astype(F16),
    )


def _a_placa(d):
    return {k: torch.from_numpy(v).to(DEV) for k, v in d.items()}


def _bit_a_bit(salida, ref, nombre):
    a = salida.cpu().numpy()
    distintos = a.view(np.uint16) != ref.view(np.uint16)
    if distintos.any():
        dif = np.abs(a.astype(np.float64) - ref.astype(np.float64))[distintos].max()
        pytest.fail(
            f"{nombre}: {int(distintos.sum())} de {distintos.size} elementos "
            f"distintos de la emulacion, max |dif| {dif:.3e}"
        )


@pytest.mark.parametrize("filas", FILAS)
def test_sk40b_bit_a_bit(filas):
    d = _datos(filas)
    iny = np.ascontiguousarray(d["z"][:, COL_INY : COL_INY + HC])
    ho_ref, xn_ref = emu.sk40b_hc_norma_at(d["h"], d["y"], iny, d["w"], EPS)

    t = _a_placa(d)
    ho, xn = torch.zeros_like(t["h"]), torch.zeros_like(t["h"])
    iny_t = t["z"][0, COL_INY:]
    k = _kernel("sk40b_hc_norma_at")
    args = [t["h"], ho, xn, t["y"], iny_t, t["w"], HS, PASO_Z, EPS]
    k.lanzar((filas, 1), args, sync=True)
    _bit_a_bit(ho, ho_ref, "ho")
    _bit_a_bit(xn, xn_ref, "xn")

    xn.zero_()
    args = [t["h"], t["h"], xn, t["y"], iny_t, t["w"], HS, PASO_Z, EPS]
    k.lanzar((filas, 1), args, sync=True)
    _bit_a_bit(t["h"], ho_ref, "ho en sitio")
    _bit_a_bit(xn, xn_ref, "xn en sitio")


@pytest.mark.parametrize("filas", FILAS)
def test_sk40_bit_a_bit(filas):
    d = _datos(filas)
    iny = np.ascontiguousarray(d["z"][:, COL_INY : COL_INY + HC])
    ho_ref, xn_ref = emu.sk40_hc_norma(d["h"], d["y9"], d["p"], iny, d["w"], EPS)

    t = _a_placa(d)
    ho, xn = torch.zeros_like(t["h"]), torch.zeros_like(t["h"])
    iny_t = t["z"][0, COL_INY:]
    k = _kernel("sk40_hc_norma")
    args = [t["h"], ho, xn, t["y9"], t["p"], iny_t, t["w"], PASO_Z, EPS]
    k.lanzar((filas, 1), args, sync=True)
    _bit_a_bit(ho, ho_ref, "ho")
    _bit_a_bit(xn, xn_ref, "xn")

    xn.zero_()
    args = [t["h"], t["h"], xn, t["y9"], t["p"], iny_t, t["w"], PASO_Z, EPS]
    k.lanzar((filas, 1), args, sync=True)
    _bit_a_bit(t["h"], ho_ref, "ho en sitio")
    _bit_a_bit(xn, xn_ref, "xn en sitio")


def test_sk40b_sin_pendiente_no_toca_el_residuo():
    filas = 9
    d = _datos(filas)
    nada = np.zeros((filas, HS), F16), np.zeros((filas, HC), F16)
    _, xn_ref = emu.sk40b_hc_norma_at(d["h"], *nada, d["w"], EPS)

    t = _a_placa(d)
    ho, xn = torch.zeros_like(t["h"]), torch.zeros_like(t["h"])
    cero = torch.zeros(HS, dtype=torch.float16, device=DEV)
    args = [t["h"], ho, xn, cero, cero, t["w"], 0, 0, EPS]
    _kernel("sk40b_hc_norma_at").lanzar((filas, 1), args, sync=True)
    _bit_a_bit(ho, d["h"], "ho sin pendiente")
    _bit_a_bit(xn, xn_ref, "xn sin pendiente")


@pytest.mark.parametrize("nombre", ["sk40_hc_norma", "sk40b_hc_norma_at"])
def test_sin_derrame(nombre):
    r = _kernel(nombre).recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
