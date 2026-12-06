# SPDX-License-Identifier: Apache-2.0
"""Capacidad del anillo de claves crudas de la QSA (qsa_ring_capacity), en CPU.

Con grupos de 4 el anillo necesita 4 + K filas en grupos enteros (8 con K = 1..4, 12
con 5..8, 16 con 9) y tiene que dividir el bloque de atencion, que vLLM fija en
16 * ceil(pagina de la GDN / (16 * pagina de atencion por token)). Con la KV bf16 por
placa (1 cabeza, 256, K y V: 1024 B por token) y la GDN de q4 (1.073.152 + 8.192 K B)
sale 1056, 1072, 1088 o 1104 (lo que dicen los registros de base, mtp2, mtp5 y
dflash); con la KV int8 (516 B por token y cabeza, FORMATO_KV.md), el doble y algo.

Las K que ya arrancaban quedan con la misma capacidad; las que no (mtp5 y mtp8 en
bf16, mtp6 y mtp7 en int8) toman el siguiente multiplo de 4 que divide el bloque.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q --noconftest \\
        -p no:cacheprovider tests/idiotsavant/test_qsa_ring.py
"""

import math

import pytest

GRUPO = 4


def _bloque(k, bytes_por_token):
    pagina_gdn = 1_073_152 + 8_192 * k
    return 16 * math.ceil(pagina_gdn / (16 * bytes_por_token))


def _antes(k):
    return GRUPO * math.ceil((GRUPO + k) / GRUPO)


def _cap(k, bloque):
    from vllm.models.qwen4_exp.common.qsa_cache import qsa_ring_capacity

    return qsa_ring_capacity(GRUPO, k, bloque)


def test_bloques_de_los_registros():
    assert [_bloque(k, 1024) for k in (0, 2, 5, 7)] == [1056, 1072, 1088, 1104]


@pytest.mark.parametrize("bytes_por_token", [1024, 516])
@pytest.mark.parametrize("k", range(1, 10))
def test_capacidad(k, bytes_por_token):
    bloque = _bloque(k, bytes_por_token)
    cap = _cap(k, bloque)
    assert bloque % cap == 0 and cap % GRUPO == 0 and cap >= GRUPO + k
    if bloque % _antes(k) == 0:
        assert cap == _antes(k)  # lo que ya arrancaba no cambia
    else:
        assert cap == 16, (k, bloque)


@pytest.mark.parametrize("k", range(1, 10))
def test_contra_1088(k):
    cap = _cap(k, 1088)
    esperado = {**dict.fromkeys(range(1, 5), 8), **dict.fromkeys(range(5, 10), 16)}
    assert cap == esperado[k]


def test_tablas():
    bf16 = {k: (_bloque(k, 1024), _cap(k, _bloque(k, 1024))) for k in range(1, 10)}
    i8 = {k: (_bloque(k, 516), _cap(k, _bloque(k, 516))) for k in range(1, 10)}
    assert bf16[5] == (1088, 16) and bf16[8] == (1120, 16) and bf16[7] == (1104, 12)
    assert i8[6] == (2176, 16) and i8[7] == (2192, 16) and i8[5] == (2160, 12)


def test_sin_divisor():
    from vllm.models.qwen4_exp.common.qsa_cache import qsa_ring_capacity

    assert qsa_ring_capacity(4, 5, 12) == 12
    with pytest.raises(ValueError):
        qsa_ring_capacity(4, 9, 12)
