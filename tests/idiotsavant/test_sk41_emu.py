# SPDX-License-Identifier: Apache-2.0
"""Emulacion de SK-41 y la cadena SK-40 -> GEMM -> SK-41 contra el oraculo.

Que garantiza
-------------
* La compuerta es la cuenta del oraculo sobre las mismas entradas fp16:
  ``promedio_streams(sigmoide(up @ silu(z / 4)) * xn)``.
* De z solo cuentan las primeras 256 columnas: las 4 de inject y el relleno no entran.
* Las tres lecturas de una capa encadenadas (hyper-connection de la atencion, la del
  MoE y el mezclador final) reproducen a ``Qwen4MoeTextGatedResidual`` de transformers
  con pesos al azar y las dimensiones reales (2048, 4 streams, rango 256). El oraculo
  escribe el residuo en el momento, como ``Qwen4MoeTextDecoderLayer.forward``, y cuenta
  en fp32; la emulacion demora la escritura hasta la lectura siguiente y guarda en fp16.

Tolerancias. Compuerta contra float64: medio ulp de fp16 del valor exacto mas
2 * 2^-24 de la magnitud de los operandos (medido: hasta 0.2 * 2^-24). Cadena: error
relativo por fila < 1e-3; cada redondeo a fp16 (residuo, xn, z, entrada) mete unos 2e-4
(medio ulp es a lo sumo 2^-11 del valor) y una salida acumula dos o tres. Medido: de
2.0e-4 (xn de la primera lectura) a 4.9e-4 (entrada de la segunda).

El GEMM down+inject no es de estos kernels: aca lo reemplaza un producto en fp32 con la
salida en fp16 y 272 columnas (256 + 4 + relleno), como el de
vllm/models/qwen4_exp/nvidia/hyperconnection.py.

    pytest -q --noconftest tests/idiotsavant/test_sk41_emu.py        # sin GPU
"""

import pathlib
import sys

import numpy as np
import torch

_RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_RAIZ / "tools/idiotsavant/qwen4_looped"))

import sk40_emu  # noqa: E402
import sk41_emu  # noqa: E402

F16, F32, F64 = np.float16, np.float32, np.float64
HS, HC, RANGO, ANCHO_Z = 2048, 4, 256, 272
EPS32 = 2.0**-24


def _ulp16(ref):
    e = np.floor(np.log2(np.maximum(np.abs(ref), 2.0**-14)))
    return 2.0 ** (e - 10)


def _relativo(a, ref):
    a, ref = np.asarray(a, F64), np.asarray(ref, F64)
    return float(
        (np.linalg.norm(a - ref, axis=-1) / np.linalg.norm(ref, axis=-1)).max()
    )


def _entradas(semilla, filas=6):
    g = np.random.default_rng(semilla)
    z = (3 * g.standard_normal((filas, ANCHO_Z))).astype(F16)
    xn = (g.standard_normal((filas, HC * HS)) * 1.5).astype(F16)
    up = (0.25 * g.standard_normal((HC * HS, RANGO))).astype(F16)
    return z, xn, up


def test_compuerta_contra_la_cuenta_exacta():
    z, xn, up = _entradas(11)
    filas = z.shape[0]
    ent = sk41_emu.sk41_hc_compuerta(z, xn, up)
    assert ent.shape == (filas, HS) and ent.dtype == F16

    q = z[:, :RANGO].astype(F64) / HC
    a = q / (1 + np.exp(-q))
    pesos = up.astype(F64)
    comp = (1 / (1 + np.exp(-(a @ pesos.T)))).reshape(filas, HC, HS)
    x = xn.astype(F64).reshape(filas, HC, HS)
    ref = (comp * x).mean(1)
    # el ruido fp32 del logit entra por la derivada de la sigmoide, que es <= 1/4
    ruido = 0.25 * (np.abs(a) @ np.abs(pesos).T).reshape(filas, HC, HS)
    mag = ((comp + ruido) * np.abs(x)).mean(1)
    exceso = (np.abs(ent.astype(F64) - ref) - 0.5 * _ulp16(ref)) / mag
    assert float(exceso.max()) < 2 * EPS32


def test_solo_cuentan_las_256_columnas_de_z():
    z, xn, up = _entradas(12, filas=5)
    otro = z.copy()
    otro[:, RANGO:] = F16(1000)
    a = sk41_emu.sk41_hc_compuerta(z, xn, up)
    b = sk41_emu.sk41_hc_compuerta(otro, xn, up)
    c = sk41_emu.sk41_hc_compuerta(np.ascontiguousarray(z[:, :RANGO]), xn, up)
    assert np.array_equal(a.view(np.uint16), b.view(np.uint16))
    assert np.array_equal(a.view(np.uint16), c.view(np.uint16))


def _modulo(g, config, combina):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextGatedResidual,
    )

    m = Qwen4MoeTextGatedResidual(config, use_combine=combina).eval()
    ancho = HC * HS
    pesos = dict(
        w=(0.3 * g.standard_normal(ancho)).astype(F16),
        down=(g.standard_normal((RANGO, ancho)) * 2 / np.sqrt(ancho)).astype(F16),
        up=(0.25 * g.standard_normal((ancho, RANGO))).astype(F16),
    )
    destinos = dict(
        w=m.hc_norm.weight,
        down=m.input_mix_weight_down.weight,
        up=m.input_mix_weight_up.weight,
    )
    if combina:
        pesos["iny"] = (g.standard_normal((HC, ancho)) * 3 / np.sqrt(ancho)).astype(F16)
        destinos["iny"] = m.block_inject_weight.weight
    with torch.no_grad():
        for nombre, destino in destinos.items():
            destino.copy_(torch.from_numpy(pesos[nombre].astype(F32)))
    return m, pesos


def _gemm(xn, pesos):
    """Sustituto del GEMM down+inject: fp32, salida fp16 con relleno hasta 272."""
    filas = [pesos["down"]] + ([pesos["iny"]] if "iny" in pesos else [])
    w = np.concatenate(filas).astype(F32)
    z = np.zeros((xn.shape[0], ANCHO_Z), F16)
    z[:, : w.shape[0]] = (xn.astype(F32) @ w.T).astype(F16)
    return z


def test_cadena_de_tres_lecturas_contra_el_oraculo():
    from transformers.models.qwen4_moe.configuration_qwen4_moe import (
        Qwen4MoeTextConfig,
    )

    g = np.random.default_rng(20260924)
    filas = 5
    config = Qwen4MoeTextConfig(hidden_size=HS, hc_count=HC, hc_lowrank=RANGO)
    eps = config.rms_norm_eps
    m_at, p_at = _modulo(g, config, True)
    m_moe, p_moe = _modulo(g, config, True)
    m_fin, p_fin = _modulo(g, config, False)

    h0 = g.standard_normal((filas, HC, HS)) * np.array([1.0, 3.0, 0.5, 8.0])[:, None]
    h0[:, :, g.choice(HS, 3, replace=False)] *= 40.0
    h0 = h0.reshape(filas, -1).astype(F16)
    sal_at = (2 * g.standard_normal((filas, HS))).astype(F16)
    y = (3 * g.standard_normal((filas, 9, HS))).astype(F16)
    p = g.random((filas, 9)).astype(F32)
    p[:, :8] /= p[:, :8].sum(-1, keepdims=True)

    def t(a):
        return torch.from_numpy(np.asarray(a, F32))

    with torch.no_grad():
        ent1, hiper, iny = m_at(t(h0))
        h1 = hiper + (t(sal_at).unsqueeze(-2) * iny.unsqueeze(-1)).flatten(-2)
        ent2, hiper, iny = m_moe(h1)
        sal_moe = (t(p).unsqueeze(-1) * t(y)).sum(1)
        h2 = hiper + (sal_moe.unsqueeze(-2) * iny.unsqueeze(-1)).flatten(-2)
        ent3 = m_fin(h2)
        xn1, xn2, xn3 = m_at.hc_norm(t(h0)), m_moe.hc_norm(h1), m_fin.hc_norm(h2)

    nada = np.zeros((filas, HS), F16), np.zeros((filas, HC), F16)
    ha, e_xn1 = sk40_emu.sk40b_hc_norma_at(h0, *nada, p_at["w"], eps)
    z1 = _gemm(e_xn1, p_at)
    e_ent1 = sk41_emu.sk41_hc_compuerta(z1, e_xn1, p_at["up"])
    iny1 = z1[:, RANGO : RANGO + HC]
    hb, e_xn2 = sk40_emu.sk40b_hc_norma_at(ha, sal_at, iny1, p_moe["w"], eps)
    z2 = _gemm(e_xn2, p_moe)
    e_ent2 = sk41_emu.sk41_hc_compuerta(z2, e_xn2, p_moe["up"])
    iny2 = z2[:, RANGO : RANGO + HC]
    hc, e_xn3 = sk40_emu.sk40_hc_norma(hb, y, p, iny2, p_fin["w"], eps)
    e_ent3 = sk41_emu.sk41_hc_compuerta(_gemm(e_xn3, p_fin), e_xn3, p_fin["up"])

    assert np.array_equal(ha, h0)
    pares = dict(
        xn1=(e_xn1, xn1),
        entrada1=(e_ent1, ent1),
        residuo1=(hb, h1),
        xn2=(e_xn2, xn2),
        entrada2=(e_ent2, ent2),
        residuo2=(hc, h2),
        xn3=(e_xn3, xn3),
        entrada3=(e_ent3, ent3),
    )
    errores = {k: _relativo(a, b.numpy()) for k, (a, b) in pares.items()}
    print("\n" + "  ".join(f"{k} {v:.2e}" for k, v in errores.items()))
    assert max(errores.values()) < 1e-3, errores
