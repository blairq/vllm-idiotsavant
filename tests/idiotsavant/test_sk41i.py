# SPDX-License-Identifier: Apache-2.0
"""SK-41i (SK-41bf sin punto flotante) en la placa contra su emulacion entera.

Que garantiza
-------------
* La entrada de la subcapa que escribe el kernel es bit a bit la de
  ``tools/idiotsavant/qwen4_looped/sk41i_emu.py``, con 1, 9 y 36 filas de token y z
  con el paso real (272 columnas: 256 de down, 4 de inject y relleno).
* Lo que haya en las columnas 256 en adelante de z no cambia la salida.
* ptxas no derrama registros. (El contrato de punto flotante 0 lo revisa
  ``tools/idiotsavant/ptx_sin_fp.py --estricto``.)

Corre en la placa 1 si hay dos.

    pytest -q --noconftest tests/idiotsavant/test_sk41i.py   # con nvcc en el PATH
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

import sk41i_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

HS, HC, RANGO, PASO_Z = 2048, 4, 256, 272
BLOQUES_POR_FILA = 64
FILAS = (1, 9, 36)


def _dev():
    dev = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    torch.cuda.set_device(dev)
    return dev


def _kernel():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk41i_hc_compuerta.cu", "sk41i_hc_compuerta", warps=4)


def _datos(filas):
    z, xn, up = emu._sinteticos(filas, 4100 + filas)
    U, eu = emu.preparar_up(up)
    return dict(z=z, xn=xn, U=U, eu=eu)


def _t(a, dev):
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev)


def _lanzar(d):
    dev = _dev()
    filas = d["z"].shape[0]
    t = {
        "z": _t(d["z"].view(np.int16), dev),
        "xn": _t(d["xn"].view(np.int16), dev),
        "U": _t(d["U"], dev),
        "eu": _t(d["eu"], dev),
    }
    ent = torch.zeros((filas, HS), dtype=torch.int16, device=dev)
    args = [t["z"], t["xn"], t["U"], t["eu"], ent, PASO_Z]
    _kernel().lanzar((filas, BLOQUES_POR_FILA), args, sync=True)
    return ent.cpu().numpy().view(np.uint16)


def _bit_a_bit(a, ref, nombre):
    distintos = a != ref
    if distintos.any():
        dif = np.abs(emu._f64(a) - emu._f64(ref))[distintos].max()
        pytest.fail(
            f"{nombre}: {int(distintos.sum())} de {distintos.size} elementos "
            f"distintos de la emulacion, max |dif| {dif:.3e}"
        )


@pytest.mark.parametrize("filas", FILAS)
def test_bit_a_bit(filas):
    d = _datos(filas)
    ref = emu.sk41i_hc_compuerta(d["z"], d["xn"], d["U"], d["eu"])
    _bit_a_bit(_lanzar(d), ref, "entrada")


def test_bordes():
    """z toda en cero, z enorme (satura la sigmoide), xn con ceros, subnormales y
    valores grandes, y un up que hace logits muy negativos (compuerta ~2^-80)."""
    d = _datos(4)
    d["z"][0] = 0
    d["z"][1, :RANGO] = emu._bf(np.linspace(-3000, 3000, RANGO))
    d["xn"][2, ::7] = 0
    d["xn"][2, 1::7] = 0x0001
    d["xn"][2, 2::7] = 0x8040
    d["xn"][3, ::5] = emu._bf(np.full(d["xn"][3, ::5].shape, 3.0e30))
    up = emu._bf(-0.5 * np.abs(np.random.default_rng(7).standard_normal((8192, 256))))
    d["U"], d["eu"] = emu.preparar_up(up)
    ref = emu.sk41i_hc_compuerta(d["z"], d["xn"], d["U"], d["eu"])
    _bit_a_bit(_lanzar(d), ref, "bordes")


def test_el_relleno_de_z_no_entra():
    d = _datos(9)
    ref = _lanzar(d)
    d["z"][:, RANGO:] = emu._bf(np.full((9, PASO_Z - RANGO), 1000.0))
    _bit_a_bit(_lanzar(d), ref, "entrada con otro relleno")


def test_sin_derrame():
    r = _kernel().recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
