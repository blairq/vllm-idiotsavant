# SPDX-License-Identifier: Apache-2.0
"""SK-40bbf (copia bf16 de SK-40b) en la placa contra su emulacion.

Que garantiza
-------------
* El residuo actualizado y la entrada normada que escribe el kernel son bit a bit los
  de ``tools/idiotsavant/qwen4_looped/sk40bbf_emu.py``, con 1, 9 y 36 filas de token,
  con salida aparte y en sitio (``ho`` es ``h``). Los logits de inject se leen de z con
  su paso real (272).
* Sin nada pendiente (fila de ceros con paso 0) el residuo no cambia.
* Contra la HC del fork en bf16 (``hc_combine_norm`` y, sin nada pendiente,
  ``grouped_gemma_rmsnorm``) el residuo y la entrada normada difieren a lo sumo en
  1 ulp de bf16: lo que cambia es la sigmoide y la raiz inversa (las del kernel son
  cuentas propias), que mueven el valor en fp32 antes del mismo redondeo. Donde el
  residuo ya difiere en 1 ulp, la entrada normada puede diferir en 2.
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

import sk40bbf_emu as emu  # noqa: E402
from sk41bf_emu import a_bf16, a_f32  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, HC, EPS = 2048, 4, 1e-6
PASO_Z, COL_INY = 272, 256
FILAS = (1, 9, 36)


def _kernel():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk40bbf_hc_norma_at.cu", "sk40bbf_hc_norma_at", warps=8)


def _datos(filas):
    g = np.random.default_rng(4050 + filas)
    h = g.standard_normal((filas, HC, HS)) * np.array([1.0, 3.0, 0.5, 8.0])[:, None]
    h[:, :, g.choice(HS, 3, replace=False)] *= 40.0
    return dict(
        h=a_bf16(h.reshape(filas, -1).astype(np.float32)),
        w=a_bf16((0.3 * g.standard_normal(HC * HS)).astype(np.float32)),
        y=a_bf16((2 * g.standard_normal((filas, HS))).astype(np.float32)),
        z=a_bf16((3 * g.standard_normal((filas, PASO_Z))).astype(np.float32)),
    )


def _t(b):
    return torch.from_numpy(np.ascontiguousarray(b).view(np.int16)).to(DEV).view(
        torch.bfloat16
    )


def _np(t):
    return t.view(torch.int16).cpu().numpy().view(np.uint16)


def _bit_a_bit(salida, ref, nombre):
    a = _np(salida)
    distintos = a != ref
    if distintos.any():
        dif = np.abs(a_f32(a) - a_f32(ref))[distintos].max()
        pytest.fail(
            f"{nombre}: {int(distintos.sum())} de {distintos.size} elementos "
            f"distintos de la emulacion, max |dif| {dif:.3e}"
        )


def _ulps(a, b):
    """Distancia en ulps de bf16, elemento a elemento, entre dos tensores bf16."""
    ia = a.view(torch.int16).int()
    ib = b.view(torch.int16).int()
    # orden monotono de los bits: los negativos se reflejan
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return (ia - ib).abs()


@pytest.mark.parametrize("filas", FILAS)
def test_bit_a_bit(filas):
    d = _datos(filas)
    iny = np.ascontiguousarray(d["z"][:, COL_INY : COL_INY + HC])
    ho_ref, xn_ref = emu.sk40bbf_hc_norma_at(d["h"], d["y"], iny, d["w"], EPS)

    t = {k: _t(v) for k, v in d.items()}
    ho, xn = torch.zeros_like(t["h"]), torch.zeros_like(t["h"])
    iny_t = t["z"][0, COL_INY:]
    k = _kernel()
    k.lanzar((filas, HC), [t["h"], ho, xn, t["y"], iny_t, t["w"], HS, PASO_Z, EPS],
             sync=True)
    _bit_a_bit(ho, ho_ref, "ho")
    _bit_a_bit(xn, xn_ref, "xn")

    xn.zero_()
    k.lanzar((filas, HC),
             [t["h"], t["h"], xn, t["y"], iny_t, t["w"], HS, PASO_Z, EPS], sync=True)
    _bit_a_bit(t["h"], ho_ref, "ho en sitio")
    _bit_a_bit(xn, xn_ref, "xn en sitio")


def test_sin_pendiente_no_toca_el_residuo():
    filas = 9
    d = _datos(filas)
    nada = np.zeros((filas, HS), np.uint16), np.zeros((filas, HC), np.uint16)
    _, xn_ref = emu.sk40bbf_hc_norma_at(d["h"], *nada, d["w"], EPS)

    t = {k: _t(v) for k, v in d.items()}
    ho, xn = torch.zeros_like(t["h"]), torch.zeros_like(t["h"])
    cero = torch.zeros(HS, dtype=torch.bfloat16, device=DEV)
    args = [t["h"], ho, xn, cero, cero, t["w"], 0, 0, EPS]
    _kernel().lanzar((filas, HC), args, sync=True)
    _bit_a_bit(ho, d["h"], "ho sin pendiente")
    _bit_a_bit(xn, xn_ref, "xn sin pendiente")


def test_cerca_del_camino_del_fork():
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        grouped_gemma_rmsnorm,
        hc_combine_norm,
    )

    filas = 36
    t = {k: _t(v) for k, v in _datos(filas).items()}
    iny = t["z"][:, COL_INY : COL_INY + HC]
    ho_f, xn_f = hc_combine_norm(t["h"], t["y"], iny, t["w"], EPS, HC)
    ho, xn = torch.empty_like(t["h"]), torch.empty_like(t["h"])
    args = [t["h"], ho, xn, t["y"], iny, t["w"], HS, PASO_Z, EPS]
    _kernel().lanzar((filas, HC), args, sync=True)
    du = _ulps(ho, ho_f)
    assert du.max().item() <= 1
    # Donde ho ya difiere en 1 ulp, xn hereda esa diferencia y suma la suya: 2.
    dx = _ulps(xn, xn_f)
    assert dx[du == 0].max().item() <= 1
    assert dx.max().item() <= 2

    xn_f = grouped_gemma_rmsnorm(t["h"], t["w"], EPS, HC)
    cero = torch.zeros(HS, dtype=torch.bfloat16, device=DEV)
    args = [t["h"], ho, xn, cero, cero, t["w"], 0, 0, EPS]
    _kernel().lanzar((filas, HC), args, sync=True)
    assert _ulps(xn, xn_f).max().item() <= 1


def test_sin_derrame():
    r = _kernel().recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
