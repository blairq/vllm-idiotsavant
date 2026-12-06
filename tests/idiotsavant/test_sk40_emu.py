# SPDX-License-Identifier: Apache-2.0
"""Emulacion de SK-40 y SK-40b: primera mitad de la lectura de la hyper-connection.

Que garantiza
-------------
* ``fma32`` es la fma IEEE de fp32: igual a la cuenta con fracciones exactas, tambien
  donde redondear dos veces (a double y despues a fp32) da otro valor.
* ``exp_det``, ``rec_det`` y ``rsq_det`` tienen el error que declaran los .cu, y las
  constantes de la emulacion son los literales del fuente.
* Sin nada pendiente SK-40b no toca el residuo y su norma es la del oraculo
  (``Qwen4MoeTextRMSNorm`` de transformers, por stream).
* La escritura pendiente (atencion y MoE) es la del oraculo:
  ``h + out * 2 sigmoide(iny / 4)`` por stream.
* Demorar la escritura hasta la lectura siguiente da bit a bit lo mismo que escribir el
  residuo y normarlo despues.

Tolerancia contra la cuenta exacta (float64): medio ulp de fp16 del valor exacto, porque
la salida se guarda en fp16, mas 8 * 2^-24 de la magnitud de los operandos por el ruido
de los intermedios fp32 (medido: hasta 2.2 * 2^-24). Contra el oraculo, que cuenta en
fp32 y suma su propio ruido, 16 * 2^-24 (medido: 4.9 * 2^-24). Medio ulp de fp16 son
4096 * 2^-24 del valor: la tolerancia es el redondeo de la salida y casi nada mas.

    pytest -q --noconftest tests/idiotsavant/test_sk40_emu.py        # sin GPU
"""

import fractions
import pathlib
import sys

import numpy as np
import pytest
import torch

_RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_RAIZ / "tools/idiotsavant/qwen4_looped"))

import sk40_emu as emu  # noqa: E402

F16, F32, F64 = np.float16, np.float32, np.float64
HS, HC, EPS = 2048, 4, 1e-6
EPS32 = 2.0**-24
_CUDA = _RAIZ / "vllm/idiotsavant/kernels/cuda"


def _ulp16(ref):
    e = np.floor(np.log2(np.maximum(np.abs(ref), 2.0**-14)))
    return 2.0 ** (e - 10)


def _exceso(salida, ref, magnitud):
    """Lo que el error pasa de medio ulp de fp16, relativo a la magnitud."""
    d = np.abs(salida.astype(F64) - ref) - 0.5 * _ulp16(ref)
    return float((d / magnitud).max())


def _datos(semilla, filas=6):
    g = np.random.default_rng(semilla)
    h = g.standard_normal((filas, HC, HS)) * np.array([1.0, 3.0, 0.5, 8.0])[:, None]
    h[:, :, g.choice(HS, 3, replace=False)] *= 40.0
    p = g.random((filas, 9)).astype(F32)
    p[:, :8] /= p[:, :8].sum(-1, keepdims=True)
    return dict(
        h=h.reshape(filas, -1).astype(F16),
        w=(0.3 * g.standard_normal(HC * HS)).astype(F16),
        y=(2 * g.standard_normal((filas, HS))).astype(F16),
        iny=(3 * g.standard_normal((filas, HC))).astype(F16),
        y9=(3 * g.standard_normal((filas, 9, HS))).astype(F16),
        p=p,
    )


def _fma_exacta(a, b, c):
    v = fractions.Fraction(float(a)) * fractions.Fraction(float(b))
    v += fractions.Fraction(float(c))
    cerca = F32(float(v))
    mejor = None
    for x in (
        np.nextafter(cerca, F32(-np.inf)),
        cerca,
        np.nextafter(cerca, F32(np.inf)),
    ):
        impar = int(np.asarray(x).view(np.int32)) & 1
        clave = (abs(fractions.Fraction(float(x)) - v), impar)
        if mejor is None or clave < mejor[0]:
            mejor = (clave, x)
    return mejor[1]


def test_fma32_es_la_fma_ieee():
    g = np.random.default_rng(0)
    n = 3000
    a = g.standard_normal(n).astype(F32) * F32(1e3)
    b = g.standard_normal(n).astype(F32) * F32(1e-2)
    casos = [(a, b, g.standard_normal(n).astype(F32))]
    lado = g.choice([-np.inf, np.inf], n).astype(F32)
    casos.append((a, b, np.nextafter(-(a * b), lado)))
    # producto de 26 bits a un bit del punto medio de fp32: el doble redondeo falla
    b3 = ((1 << 23) + 2 * g.integers(0, 1 << 21, n) + 1).astype(F32)
    c3 = (g.choice([-1.0, 1.0], n) * 2.0 ** g.integers(-40, 10, n)).astype(F32)
    casos.append((np.full(n, 3 << 21, F32), b3, c3))
    ingenua = 0
    for a, b, c in casos:
        r = emu.fma32(a, b, c)
        ref = np.array([_fma_exacta(*abc) for abc in zip(a, b, c)], F32)
        assert np.array_equal(r, ref)
        ingenua += int(((a.astype(F64) * b + c).astype(F32) != ref).sum())
    assert ingenua > 0, "los casos no ejercitan el doble redondeo"


def test_cuentas_propias_error_declarado():
    t = np.linspace(-80, 80, 400_001).astype(F32)
    d = np.exp(np.linspace(0, 80, 400_001)).astype(F32)
    x = np.exp(np.linspace(-14, 22, 400_001)).astype(F32)
    casos = (
        (emu.exp_det(t), np.exp(t.astype(F64)), 1e-7),
        (emu.rec_det(d), 1 / d.astype(F64), 1e-7),
        (emu.rsq_det(x), 1 / np.sqrt(x.astype(F64)), 2e-7),
    )
    for v, ref, cota in casos:
        assert np.isfinite(v).all()
        assert float((np.abs(v.astype(F64) - ref) / ref).max()) < cota


@pytest.mark.parametrize(
    "archivo", ["sk40_hc_norma.cu", "sk40b_hc_norma_at.cu", "sk41_hc_compuerta.cu"]
)
def test_constantes_son_las_del_fuente(archivo):
    fuente = (_CUDA / archivo).read_text()
    literales = {
        "1.4426950408889634f": emu.LOG2E,
        "-0.693145751953125f": -emu.LN2_A,
        "-1.428606765330187e-06f": -emu.LN2_B,
        "80.f": emu.T_MAX,
    }
    for texto, valor in literales.items():
        assert texto in fuente and F32(float(texto[:-1])) == valor, texto
    divisores = [int(1 / float(c) + 0.5) for c in emu.COEF]
    assert divisores == [5040, 720, 120, 24, 6, 2, 1, 1]
    for d in divisores[:5]:
        assert f"1.f / {d}.f" in fuente
    assert "0x7EF311C7" in fuente
    assert ("0x5F3759DF" in fuente) == ("rsq_det" in fuente)


@pytest.mark.parametrize("semilla", [1, 2])
def test_sin_pendiente_es_la_norma_del_oraculo(semilla):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm

    d = _datos(semilla)
    filas = d["h"].shape[0]
    norma = Qwen4MoeTextRMSNorm(HC * HS, group_size=HS, eps=EPS)
    with torch.no_grad():
        norma.weight.copy_(torch.from_numpy(d["w"].astype(F32)))
        ref = norma(torch.from_numpy(d["h"].astype(F32))).numpy().astype(F64)
    ho, xn = emu.sk40b_hc_norma_at(
        d["h"], np.zeros((filas, HS), F16), np.zeros((filas, HC), F16), d["w"], EPS
    )
    assert np.array_equal(ho, d["h"])
    assert _exceso(xn, ref, np.abs(ref)) < 16 * EPS32


@pytest.mark.parametrize("forma", ["atencion", "moe"])
@pytest.mark.parametrize("semilla", [3, 4])
def test_escritura_y_norma_contra_la_cuenta_exacta(forma, semilla):
    d = _datos(semilla)
    filas = d["h"].shape[0]
    h = d["h"].astype(F64).reshape(filas, HC, HS)
    g = 2 / (1 + np.exp(-d["iny"].astype(F64) / HC))
    if forma == "atencion":
        ho, xn = emu.sk40b_hc_norma_at(d["h"], d["y"], d["iny"], d["w"], EPS)
        o = d["y"].astype(F64)
        o_abs = np.abs(o)
    else:
        ho, xn = emu.sk40_hc_norma(d["h"], d["y9"], d["p"], d["iny"], d["w"], EPS)
        terminos = d["p"].astype(F64)[:, :, None] * d["y9"].astype(F64)
        o = terminos.sum(1)
        o_abs = np.abs(terminos).sum(1)
    ref = h + o[:, None, :] * g[:, :, None]
    mag = np.abs(h) + o_abs[:, None, :] * g[:, :, None]
    assert _exceso(ho.reshape(filas, HC, HS), ref, mag) < 8 * EPS32

    v = ho.astype(F64).reshape(filas, HC, HS)
    w = d["w"].astype(F64).reshape(HC, HS)
    t = v / np.sqrt((v * v).mean(-1, keepdims=True) + EPS)
    mag = np.abs(t) * (1 + np.abs(w))
    assert _exceso(xn.reshape(filas, HC, HS), t * (1 + w), mag) < 8 * EPS32


@pytest.mark.parametrize("forma", ["atencion", "moe"])
def test_demorada_igual_a_inmediata(forma):
    d = _datos(5)
    filas = d["h"].shape[0]

    def leer(w):
        if forma == "atencion":
            return emu.sk40b_hc_norma_at(d["h"], d["y"], d["iny"], w, EPS)
        return emu.sk40_hc_norma(d["h"], d["y9"], d["p"], d["iny"], w, EPS)

    escrito, _ = leer(np.zeros(HC * HS, F16))
    sin_cambio, xn_inmediata = emu.sk40b_hc_norma_at(
        escrito, np.zeros((filas, HS), F16), np.zeros((filas, HC), F16), d["w"], EPS
    )
    ho, xn_demorada = leer(d["w"])
    assert not np.array_equal(escrito, d["h"])
    assert np.array_equal(ho.view(np.uint16), escrito.view(np.uint16))
    assert np.array_equal(sin_cambio, escrito)
    assert np.array_equal(xn_demorada.view(np.uint16), xn_inmediata.view(np.uint16))
