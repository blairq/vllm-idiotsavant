# SPDX-License-Identifier: Apache-2.0
"""SK-41bfm (compuerta de la HC, 1 a 16 filas por bloque) en la placa contra la
emulacion de SK-41bf.

Que garantiza
-------------
* Cada fila de la entrada que escribe el kernel es bit a bit la de
  ``tools/idiotsavant/qwen4_looped/sk41bf_emu.py``, con 1, 2, 3, 4, 8, 16, 17 y 36 filas
  (17 y 36: varios bloques de 16 filas, el ultimo incompleto), z con paso 272 (down +
  inject + relleno) y 256 (mezclador final).
* Con las mismas entradas da lo mismo, bit a bit, que SK-41bf: la llave VLLM_Q4_HC_SK
  no cambia ningun resultado al pasar de un kernel al otro.
* Lo que haya en las columnas 256 en adelante de z no cambia la salida, y las filas de
  ``ent`` fuera de las T pedidas no se tocan.
* ptxas no derrama registros.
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

import sk41bf_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, HC, RANGO = 2048, 4, 256
FILAS = (1, 2, 3, 4, 8, 16, 17, 36)


def _datos(filas, paso):
    g = np.random.default_rng(4110 + filas + paso)
    bf = lambda x: emu.a_bf16(x.astype(np.float32))  # noqa: E731
    return dict(
        z=bf(3 * g.standard_normal((filas, paso))),
        xn=bf(1.5 * g.standard_normal((filas, HC * HS))),
        up=bf(0.25 * g.standard_normal((HC * HS, RANGO))),
    )


def _t(b):
    return torch.from_numpy(b.view(np.int16)).to(DEV).view(torch.bfloat16)


def _np(t):
    return t.view(torch.int16).cpu().numpy().view(np.uint16)


def _lanzar(d, filas_ent=None):
    from vllm.idiotsavant import hc_q4

    filas = d["z"].shape[0]
    t = {k: _t(v) for k, v in d.items()}
    ent = torch.full((filas_ent or filas, HS), 7.0, dtype=torch.bfloat16, device=DEV)
    hc_q4.compuerta_sk41bfm(t["z"], t["xn"], t["up"], ent)
    torch.cuda.synchronize()
    return _np(ent)


def _bit_a_bit(a, ref, nombre):
    distintos = a != ref
    if distintos.any():
        dif = np.abs(emu.a_f32(a) - emu.a_f32(ref))[distintos].max()
        pytest.fail(
            f"{nombre}: {int(distintos.sum())} de {distintos.size} elementos "
            f"distintos, max |dif| {dif:.3e}"
        )


@pytest.mark.parametrize("paso", [272, 256])
@pytest.mark.parametrize("filas", FILAS)
def test_bit_a_bit(filas, paso):
    d = _datos(filas, paso)
    ref = emu.sk41bf_hc_compuerta(d["z"], d["xn"], d["up"])
    _bit_a_bit(_lanzar(d), ref, f"entrada {filas} filas, paso {paso}")


@pytest.mark.parametrize("filas", [1, 2, 9])
def test_igual_que_sk41bf(filas):
    from vllm.idiotsavant import hc_q4

    d = _datos(filas, 272)
    t = {k: _t(v) for k, v in d.items()}
    ent = torch.empty((filas, HS), dtype=torch.bfloat16, device=DEV)
    k = hc_q4._kernel("sk41bf_hc_compuerta.cu", "sk41bf_hc_compuerta", 4)
    k.lanzar((filas, HS // 32), [t["z"], t["xn"], t["up"], ent, 272], sync=True)
    _bit_a_bit(_lanzar(d), _np(ent), "contra SK-41bf")


def test_relleno_y_filas_de_mas():
    d = _datos(9, 272)
    ref = _lanzar(d, filas_ent=12)
    assert (ref[9:] == emu.a_bf16(np.float32(7.0))).all()
    d["z"][:, RANGO:] = emu.a_bf16(np.full((9, 272 - RANGO), 1000.0, np.float32))
    _bit_a_bit(_lanzar(d, filas_ent=12), ref, "entrada con otro relleno")


def test_sin_derrame():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    r = Kernel("sk41bfm_hc_compuerta.cu", "sk41bfm_hc_compuerta", warps=4).recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
