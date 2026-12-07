# SPDX-License-Identifier: Apache-2.0
"""SK-52bf (norma de la HC + GEMV down/inject) en la placa contra su emulacion y
contra cuBLAS.

Que garantiza
-------------
* ho, xn y z son bit a bit los de ``tools/idiotsavant/qwen4_looped/sk52bf_emu.py``
  con 1, 2, 3, 4, 8 y 16 filas, z con paso 272.
* ho y xn son bit a bit los de SK-40bbf (la norma no cambia al fundirla).
* Sin nada pendiente (fila de ceros, pasos 0) el residuo no cambia.
* z contra la cuenta exacta (double, redondeada una vez a bf16): SK-52bf no se aleja
  mas que cuBLAS (F.linear bf16 sobre la misma xn). Los dos suman en fp32 en otro
  orden: no se pide el mismo bit, se pide la misma calidad. Se imprime con ``-s``.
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

import sk52bf_emu as emu  # noqa: E402
from sk41bf_emu import a_bf16, a_f32  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, HC, EPS, PASO_Z, COL_INY = 2048, 4, 1e-6, 272, 256
FILAS = (1, 2, 3, 4, 8, 16)


def _datos(filas):
    g = np.random.default_rng(5200 + filas)
    h = g.standard_normal((filas, HC, HS)) * np.array([1.0, 3.0, 0.5, 8.0])[:, None]
    h[:, :, g.choice(HS, 3, replace=False)] *= 40.0
    bf = lambda x: a_bf16(np.asarray(x, np.float32))  # noqa: E731
    return dict(
        h=bf(h.reshape(filas, -1)),
        w=bf(0.3 * g.standard_normal(HC * HS)),
        y=bf(2 * g.standard_normal((filas, HS))),
        ziny=bf(3 * g.standard_normal((filas, PASO_Z))),
        wd=bf(0.02 * g.standard_normal((PASO_Z, HC * HS))),
    )


def _t(b):
    return torch.from_numpy(np.ascontiguousarray(b).view(np.int16)).to(DEV).view(
        torch.bfloat16
    )


def _np(t):
    return t.view(torch.int16).cpu().numpy().view(np.uint16)


def _lanzar(t, filas, pendiente=True):
    from vllm.idiotsavant import hc_q4

    ho, xn = torch.zeros_like(t["h"]), torch.zeros_like(t["h"])
    z = torch.zeros((filas, PASO_Z), dtype=torch.bfloat16, device=DEV)
    if pendiente:
        y, iny, sy, si = t["y"], t["ziny"][:, COL_INY:], HS, PASO_Z
    else:
        y = iny = torch.zeros(HS, dtype=torch.bfloat16, device=DEV)
        sy = si = 0
    hc_q4.norma_down_sk52bf(t["h"], y, iny, sy, si, t["w"], t["wd"], ho, xn, z, EPS)
    torch.cuda.synchronize()
    return ho, xn, z


def _bit_a_bit(a, ref, nombre):
    distintos = a != ref
    if distintos.any():
        dif = np.abs(a_f32(a) - a_f32(ref))[distintos].max()
        pytest.fail(f"{nombre}: {int(distintos.sum())} de {distintos.size} "
                    f"elementos distintos, max |dif| {dif:.3e}")


@pytest.mark.parametrize("filas", FILAS)
def test_bit_a_bit(filas):
    d = _datos(filas)
    iny = np.ascontiguousarray(d["ziny"][:, COL_INY : COL_INY + HC])
    ho_r, xn_r, z_r = emu.sk52bf_hc_norma_down(
        d["h"], d["y"], iny, d["w"], d["wd"], EPS
    )
    ho, xn, z = _lanzar({k: _t(v) for k, v in d.items()}, filas)
    _bit_a_bit(_np(ho), ho_r, "ho")
    _bit_a_bit(_np(xn), xn_r, "xn")
    _bit_a_bit(_np(z)[:, : emu.COLUMNAS], z_r, "z")


@pytest.mark.parametrize("pendiente", [True, False])
def test_norma_igual_que_sk40bbf(pendiente):
    from vllm.idiotsavant import hc_q4

    filas = 9
    t = {k: _t(v) for k, v in _datos(filas).items()}
    ho, xn, _ = _lanzar(t, filas, pendiente)
    ho4, xn4 = hc_q4.norma_cuda(
        t["h"],
        t["y"] if pendiente else None,
        t["ziny"][:, COL_INY : COL_INY + HC] if pendiente else None,
        t["w"],
        EPS,
    )
    torch.cuda.synchronize()
    _bit_a_bit(_np(ho), _np(ho4), "ho contra SK-40bbf")
    _bit_a_bit(_np(xn), _np(xn4), "xn contra SK-40bbf")
    if not pendiente:
        _bit_a_bit(_np(ho), _np(t["h"]), "ho sin pendiente")


def _ulps(a, ref):
    ia = a.astype(np.int32)
    ib = ref.astype(np.int32)
    ia = np.where(ia >= 0x8000, 0x8000 - ia, ia)
    ib = np.where(ib >= 0x8000, 0x8000 - ib, ib)
    return np.abs(ia - ib)


@pytest.mark.parametrize("filas", [1, 16])
def test_z_tan_cerca_como_cublas(filas):
    """Error de z contra la cuenta exacta (double), en ulps de bf16 del valor exacto
    redondeado y en |error| / max |z| de la fila (los ulps cerca de cero exageran)."""
    d = _datos(filas)
    t = {k: _t(v) for k, v in d.items()}
    _, xn, z = _lanzar(t, filas)
    cublas = torch.nn.functional.linear(xn, t["wd"])[:, : emu.COLUMNAS]
    exacta = emu.gemv_exacta(_np(xn), d["wd"])
    escala = np.abs(exacta).max(axis=1, keepdims=True)
    exacta_bf = a_bf16(exacta.astype(np.float32))
    res = {}
    for nombre, v in (("SK-52bf", _np(z)[:, : emu.COLUMNAS]), ("cuBLAS", _np(cublas))):
        u = _ulps(v, exacta_bf)
        rel = (np.abs(a_f32(v) - exacta) / escala).max()
        res[nombre] = (u.max(), int((u > 0).sum()), rel)
        print(f"\n{filas} filas  {nombre:8s} ulps max {u.max():6d}  distintos del "
              f"exacto redondeado {int((u > 0).sum()):5d} de {u.size}  "
              f"max |err| / max |z| {rel:.2e}", end="")
    print()
    assert res["SK-52bf"][2] <= res["cuBLAS"][2]
    assert res["SK-52bf"][1] <= res["cuBLAS"][1]


def test_sin_derrame():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    r = Kernel("sk52bf_hc_norma_down.cu", "sk52bf_hc_norma_down", warps=8).recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
