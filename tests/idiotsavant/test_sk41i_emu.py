# SPDX-License-Identifier: Apache-2.0
"""Emulacion entera de SK-41i (sk41i_emu.py) contra float, en CPU.

Que garantiza
-------------
* Cada pieza entera hace lo que dice su cabecera: 2^-f en Q30 (error <= 6), la
  sigmoide con error relativo < 2^-17, el empaquetado a bf16 igual al redondeo al par
  de fp32 -> bf16, y up en int16 exacto para los elementos a menos de 2^7 del maximo
  de su fila.
* Con los datos de los tests de SK-41bf, el error contra la cuenta exacta en fp64 no
  supera al del camino del fork (a y el logit en bf16 entre kernels) y menos del 5 % de
  las salidas difieren del kernel en float (sk41bf).

    pytest -q --noconftest tests/idiotsavant/test_sk41i_emu.py
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import sk41bf_emu  # noqa: E402
import sk41i_emu as emu  # noqa: E402


def test_pot2neg():
    f = np.arange(1 << 16, dtype=np.int64)
    ref = np.round(2.0 ** (-f / 65536) * 2**30)
    assert np.abs(emu.pot2neg_q30(f) - ref).max() <= 6


def test_sigmoide():
    x = np.concatenate([np.arange(-(1 << 23), 1 << 23, 997), [0, 1, -1, 1 << 23]])
    C, n = emu.sigmoide(x)
    sig = C.astype(np.float64) * 2.0 ** (-(30 + n.astype(np.float64)))
    ref = 1 / (1 + np.exp(-x / 65536.0))
    vale = ref > 1e-300
    rel = np.abs(sig[vale] - ref[vale]) / ref[vale]
    assert rel.max() < 2.0**-17, rel.max()
    assert C.max() <= 1 << 30


def test_bf16_al_par():
    g = np.random.default_rng(41)
    u = g.integers(0, 1 << 24, 200_000).astype(np.int64)
    eo = g.integers(-140, 100, u.size).astype(np.int64)
    neg = g.integers(0, 2, u.size).astype(bool)
    v = np.where(neg, -1.0, 1.0) * u * 2.0**eo
    normal = (np.abs(v) >= 2.0**-126) & (np.abs(v) < 3.0e38)
    ref = sk41bf_emu.a_bf16(v[normal].astype(np.float32))
    assert (emu.a_bf16(neg, u, eo)[normal] == ref).all()


def test_up_int16():
    g = np.random.default_rng(42)
    up = emu._bf(0.1 * g.standard_normal((emu.HC * emu.HS, emu.RANGO)))
    U, eu = emu.preparar_up(up)
    ref = emu._f64(up)
    rec = U.astype(np.float64) * 2.0 ** eu.astype(np.float64)[:, None]
    fila_max = np.abs(ref).max(axis=1, keepdims=True)
    cerca = np.abs(ref) >= fila_max * 2.0**-7
    assert (rec[cerca] == ref[cerca]).all()
    assert (np.abs(rec - ref) <= fila_max * 2.0**-14).all()


@pytest.mark.parametrize("filas", (1, 9))
def test_no_peor_que_el_fork(filas):
    z, xn, up = emu._sinteticos(filas, 4100 + filas)
    U, eu = emu.preparar_up(up)
    ref = emu.exacta(z, xn, up)
    ent = emu.sk41i_hc_compuerta(z, xn, U, eu)
    fork = emu.camino_fork(z, xn, up)
    e_ent = np.sqrt(np.mean((emu._f64(ent) - ref) ** 2))
    e_fork = np.sqrt(np.mean((emu._f64(fork) - ref) ** 2))
    assert e_ent <= e_fork, (e_ent, e_fork)
    distintos = np.mean(ent != sk41bf_emu.sk41bf_hc_compuerta(z, xn, up))
    assert distintos < 0.05, distintos
