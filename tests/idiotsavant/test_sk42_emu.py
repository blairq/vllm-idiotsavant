# SPDX-License-Identifier: Apache-2.0
"""Emulacion de SK-42: rotacion de Hadamard con signos e int8 por token.

Que garantiza
-------------
* La conversion de fp16 a punto fijo Q24 es exacta para todos los fp16 finitos.
* La rotacion es el producto explicito por la matriz, exacto, con la convencion de
  signos del fork (sk_fwht.cu, rot_qk.py): ``y = H (s * x) / sqrt(2048)``, es decir
  ``R = H diag(s) / sqrt(2048)`` y la lineal lleva ``W R^T``.
* El int8 es el redondeo exacto de ``127 |u| / max|u|`` (el medio se aleja de cero), y
  coincide con el int8 por token de los kernels del fork
  (``cuant.int8_por_token(nucleo=True)``) sobre la entrada rotada en float64.
* La escala es ``max|y| / 127 * gscale`` y el error de volver del int8 no pasa de media
  escala.
* Una fila de ceros da int8 cero, sin dividir por cero.

Todo el camino menos la escala es entero: las comparaciones son por igualdad, sin
tolerancia. La escala es fp32: se compara a 1e-6 relativo (medido: 4.9e-8).

    pytest -q --noconftest tests/idiotsavant/test_sk42_emu.py        # sin GPU
"""

import pathlib
import sys

import numpy as np
import torch

_RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_RAIZ / "tools/idiotsavant/qwen4_looped"))

import cuant  # noqa: E402
import sk42_emu as emu  # noqa: E402

HS, GSCALE = 2048, 0.0123


def _hadamard():
    h = np.ones((1, 1), np.int64)
    while h.shape[0] < HS:
        h = np.block([[h, h], [h, -h]])
    return h


def _datos():
    g = np.random.default_rng(20260924)
    signos = g.choice([-1.0, 1.0], HS)
    x = g.standard_normal((7, HS)) * np.array([1, 3, 0.5, 8, 1, 100, 1e-3])[:, None]
    x[:, g.choice(HS, 3, replace=False)] *= 40.0
    x = x.astype(np.float16)
    x[4] = 0
    x[5, 7] = np.float16(65504)
    x[5, 9] = -np.float16(2.0**-24)
    return x, signos


def test_fp16_a_q24_exacta_en_todo_fp16():
    x = np.arange(65536, dtype=np.uint16).view(np.float16)
    mag, neg = emu.fp16_a_q24(x)
    finitos = np.isfinite(x)
    ref = np.abs(x[finitos].astype(np.float64)) * 2.0**24
    assert np.array_equal(mag[finitos], ref.astype(np.int64))
    assert np.array_equal(ref, np.round(ref))
    assert np.array_equal(neg[finitos], np.signbit(x[finitos]))
    assert mag[~finitos].min() >= 32768 << 24 and mag.max() == 65504 << 24


def test_rotar_es_el_producto_por_la_matriz():
    x, signos = _datos()
    u = emu.rotar(x, signos.astype(np.int32))
    q24 = (x.astype(np.float64) * 2.0**24).astype(np.int64)
    assert np.array_equal(u, (signos.astype(np.int64) * q24) @ _hadamard().T)

    r = _hadamard() * signos[None, :] / np.sqrt(HS)
    xf = x.astype(np.float64)
    y = u / 2.0**24 / np.sqrt(HS)
    assert np.allclose(y, xf @ r.T, rtol=0, atol=1e-9 * np.abs(y).max())
    w = np.random.default_rng(1).standard_normal((16, HS))
    assert np.allclose((w @ r.T) @ y.T, w @ xf.T, rtol=0, atol=1e-9 * np.abs(y).max())


def test_cuantizar_es_el_redondeo_exacto():
    g = np.random.default_rng(2)
    u = g.integers(-(1 << 50), 1 << 50, (64, HS))
    u[:32] >>= g.integers(0, 50, (32, 1))
    u[0, :8] = [254, 127, -127, 1, -1, 3, -3, 0]
    u[0, 8:] = 0
    q, umax = emu.cuantizar(u)
    a = np.abs(u)
    assert np.array_equal(umax, np.maximum(a.max(-1), 1))
    qa = np.abs(q.astype(np.int64))
    resto = 2 * (127 * a - qa * umax[:, None])
    assert np.all(np.abs(resto) <= umax[:, None])
    assert np.any(resto == -umax[:, None]), "los datos no tienen empates"
    assert not np.any(resto == umax[:, None]), "el medio tiene que alejarse de cero"
    assert np.array_equal(np.sign(q), np.sign(u) * (qa > 0))
    assert np.array_equal(qa.max(-1), np.where(a.max(-1) > 0, 127, 0))
    assert q[0, :8].tolist() == [127, 64, -64, 1, -1, 2, -2, 0]


def test_contra_el_int8_por_token_del_fork():
    x, signos = _datos()
    q, esc = emu.sk42_had_q8(x, signos.astype(np.int32), GSCALE)
    assert q.dtype == np.int8 and esc.dtype == np.float32

    r = _hadamard() * signos[None, :] / np.sqrt(HS)
    y = x.astype(np.float64) @ r.T
    q_ref, e_ref = cuant.int8_por_token(torch.from_numpy(y), nucleo=True)
    assert np.array_equal(q, q_ref.numpy())
    con_datos = np.abs(y).max(-1) > 0
    e_ref = e_ref.numpy()[con_datos, 0] * GSCALE
    assert np.allclose(esc[con_datos], e_ref, rtol=1e-6, atol=0)

    paso = esc.astype(np.float64) / GSCALE
    assert np.all(np.abs(q * paso[:, None] - y).max(-1) <= 0.5 * paso * (1 + 1e-6))


def test_fila_de_ceros():
    x = np.zeros((2, HS), np.float16)
    x[1] = -x[1]
    q, esc = emu.sk42_had_q8(x, np.ones(HS, np.int32), 1.0)
    assert not q.any()
    assert np.array_equal(esc, np.full(2, emu.ESCALA))


def test_constante_de_la_escala_es_la_del_fuente():
    literal = "0x1.6ce3aep-37"
    c = np.float32(float.fromhex(literal))
    assert c == emu.ESCALA and c == np.float32(2.0**-24 / (127 * np.sqrt(HS)))
    fuente = _RAIZ / "vllm/idiotsavant/kernels/cuda/sk42_had_q8.cu"
    assert literal + "f" in fuente.read_text()
