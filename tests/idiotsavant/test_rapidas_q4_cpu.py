# SPDX-License-Identifier: Apache-2.0
"""Sin placa: el protocolo de lineas de SK-24ll (sk24ll_emu.py), por que SK-56b da los
bits de SK-56, y las filas del panel de VLLM_Q4_AR_LL y VLLM_Q4_LM_HEAD_SK56B. Los
kernels contra estas cuentas se prueban en test_ar_ll_q4.py y test_sk56b.py."""

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import llave_rapidas_q4 as ll  # noqa: E402
import sk24ll_emu as emu  # noqa: E402


def _bits(T, semilla):
    r = np.random.default_rng(semilla)
    x = r.standard_normal((T, 2048)) * np.exp(r.uniform(-8, 3, (T, 2048)))
    return emu.base.f32_a_bf16(x.astype(np.float32))


def test_lineas_ida_y_vuelta():
    x = _bits(3, 1)
    lin = emu.lineas(x, 41)
    assert lin.shape == (3 * 2048 // 4, 4)
    assert emu.aceptar(lin, 41).all()
    assert np.array_equal(emu.datos(lin).reshape(x.shape), x)


def test_linea_partida_no_se_acepta():
    """Una mitad nueva y otra vieja (epoca anterior de la misma ranura, o ceros al
    arrancar): la bandera vieja no es la de la epoca, la linea no se acepta."""
    nueva = emu.lineas(_bits(1, 2), 7)
    for vieja in (emu.lineas(_bits(1, 3), 5), np.zeros_like(nueva)):
        for mitad in (0, 1):
            assert not emu.aceptar(emu.partir(nueva, vieja, mitad), 7).any()


def test_la_bandera_vieja_de_la_ranura_nunca_es_la_nueva():
    """La ranura e & 1 guarda lo de la epoca e - 2: bandera e - 1, distinta de e + 1
    tambien al dar la vuelta el contador de 32 bits."""
    for e in (0, 1, 2, 2**32 - 2, 2**32 - 1):
        vieja = emu.lineas(_bits(1, 4), (e - 2) % 2**32)
        assert not emu.aceptar(vieja, e).any()
        assert not emu.aceptar(np.zeros((4, 4), np.uint32), e).any()


def test_la_suma_es_la_de_sk24bf_en_las_dos_placas():
    a, b = _bits(2, 5), _bits(2, 6)
    ra = emu.sumar_placas(a, emu.datos(emu.lineas(b, 0)).reshape(a.shape))
    rb = emu.sumar_placas(b, emu.datos(emu.lineas(a, 0)).reshape(a.shape))
    assert np.array_equal(ra, rb)


def test_sk56b_k_partida_da_el_mismo_acumulador():
    """El acumulador entero de SK-56b (8 partes de K sumadas en int32) es el de SK-56:
    con |acc| <= 127^2 K < 2^31 ningun parcial desborda."""
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-127, 128, (5, 2048), generator=g, dtype=torch.int64)
    w = torch.randint(-127, 128, (64, 2048), generator=g, dtype=torch.int64)
    entera = x @ w.T
    partes = sum(x[:, k:k + 256] @ w[:, k:k + 256].T for k in range(0, 2048, 256))
    assert torch.equal(entera, partes)
    assert 127 * 127 * 2048 < 2**31


def test_filas_del_panel():
    ok, fila = ll.revisar_ar_ll_texto(
        "[Q4 AR LL] rango 0: P2P listo (1024 KB por ranura)\n"
        "[Q4 AR LL] rango 1: P2P listo (1024 KB por ranura)\n"
        "[Q4 AR LL] rango 0: primera suma por SK-24ll (sk24ll_ar, 1 filas)\n"
        "[Q4 AR LL] rango 1: primera suma por SK-24ll (sk24ll_ar_slots, 1 filas)\n")
    assert ok and fila.startswith("llave ar ll ok "), fila
    ok, fila = ll.revisar_ar_ll_texto("[Q4 AR LL] rango 0: P2P listo\n")
    assert not ok and "MAL" in fila
    ok, fila = ll.revisar_sk56b_texto(
        "[Q4 LM HEAD SK56B] dispositivo 0: de 1 a 16 filas por SK-56b\n"
        "[Q4 LM HEAD SK56B] dispositivo 1: de 1 a 16 filas por SK-56b\n")
    assert ok, fila
    assert not ll.revisar_sk56b_texto("")[0]


def test_fila_diag_espera_y_su_llave():
    import llaves_q4

    ok, fila = ll.revisar_diag_espera_texto(
        "[Q4 DIAG ESPERA] dispositivo 0: 255000 ciclos despues del lm_head\n"
        "[Q4 DIAG ESPERA] dispositivo 1: 255000 ciclos despues del lm_head\n")
    assert ok, fila
    assert not ll.revisar_diag_espera_texto("")[0]
    llave = {x.variable: x for x in llaves_q4.LLAVES}["VLLM_Q4_DIAG_ESPERA_CICLOS"]
    assert dict(llave.entorno) == {"VLLM_Q4_DIAG_ESPERA_CICLOS": "255000"}
    assert llave.pide == ("lm_head_int8",) and llave.modos == ("dflash",)
