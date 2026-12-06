# SPDX-License-Identifier: Apache-2.0
"""SK-41bf (copia bf16 de SK-41) en la placa contra su emulacion.

Que garantiza
-------------
* La entrada de la subcapa que escribe el kernel es bit a bit la de
  ``tools/idiotsavant/qwen4_looped/sk41bf_emu.py``, con 1, 9 y 36 filas de token y z
  con el paso real (272 columnas: 256 de down, 4 de inject y relleno).
* Lo que haya en las columnas 256 en adelante de z no cambia la salida.
* Contra la HC del fork en bf16 (silu, GEMM de up, gate_mix) la diferencia es la del
  redondeo intermedio que el kernel no hace: se acota.
* ptxas no derrama registros.

    pytest -q tests/idiotsavant/test_sk41bf.py        # en la placa, con nvcc en el PATH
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
HS, HC, RANGO, PASO_Z = 2048, 4, 256, 272
BLOQUES_POR_FILA = 16
FILAS = (1, 9, 36)


def _kernel():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk41bf_hc_compuerta.cu", "sk41bf_hc_compuerta", warps=4)


def _bf(x):
    return emu.a_bf16(x.astype(np.float32))


def _datos(filas):
    g = np.random.default_rng(4100 + filas)
    return dict(
        z=_bf(3 * g.standard_normal((filas, PASO_Z))),
        xn=_bf(1.5 * g.standard_normal((filas, HC * HS))),
        up=_bf(0.25 * g.standard_normal((HC * HS, RANGO))),
    )


def _t(b):
    return torch.from_numpy(b.view(np.int16)).to(DEV).view(torch.bfloat16)


def _lanzar(d):
    filas = d["z"].shape[0]
    t = {k: _t(v) for k, v in d.items()}
    ent = torch.zeros((filas, HS), dtype=torch.bfloat16, device=DEV)
    args = [t["z"], t["xn"], t["up"], ent, PASO_Z]
    _kernel().lanzar((filas, BLOQUES_POR_FILA), args, sync=True)
    return ent.view(torch.int16).cpu().numpy().view(np.uint16)


def _bit_a_bit(a, ref, nombre):
    distintos = a != ref
    if distintos.any():
        dif = np.abs(emu.a_f32(a) - emu.a_f32(ref))[distintos].max()
        pytest.fail(
            f"{nombre}: {int(distintos.sum())} de {distintos.size} elementos "
            f"distintos de la emulacion, max |dif| {dif:.3e}"
        )


@pytest.mark.parametrize("filas", FILAS)
def test_bit_a_bit(filas):
    d = _datos(filas)
    _bit_a_bit(_lanzar(d), emu.sk41bf_hc_compuerta(d["z"], d["xn"], d["up"]), "entrada")


def test_el_relleno_de_z_no_entra():
    d = _datos(9)
    ref = _lanzar(d)
    d["z"][:, RANGO:] = _bf(np.full((9, PASO_Z - RANGO), 1000.0))
    _bit_a_bit(_lanzar(d), ref, "entrada con otro relleno")


def test_cerca_del_camino_del_fork():
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_silu

    d = _datos(9)
    t = {k: _t(v) for k, v in d.items()}
    lora = hc_silu(t["z"][:, :RANGO].contiguous(), HC)
    fork = hc_gate_mix(t["xn"], lora @ t["up"].T, HC).float()
    nuestro = torch.from_numpy(emu.a_f32(_lanzar(d))).to(DEV)
    dif = (nuestro - fork).abs().max().item()
    escala = fork.abs().max().item()
    assert dif <= 2e-2 * escala, (dif, escala)


def test_sin_derrame():
    r = _kernel().recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
