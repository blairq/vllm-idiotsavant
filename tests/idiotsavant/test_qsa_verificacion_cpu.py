# SPDX-License-Identifier: Apache-2.0
"""La QSA de Qwen4 en pasos de verificacion de T = 2..8 filas con rechazos, en CPU.

Que garantiza (con ``verif_qsa_emu``: KV int8 de sk47_emu, anillo y caché comprimida con
los slots de las funciones del fork, el indexador y sk45_emu):

* Verificar T filas y aceptar 0, 1, k o todas da, en cada fila aceptada, los mismos bits
  de atencion y la misma lista del indexador que procesar los tokens aceptados de a uno;
  al final la KV int8, el anillo (el grupo abierto) y la caché comprimida de las
  posiciones comprometidas son las mismas. O sea: lo que escribieron las filas
  rechazadas no lo lee nadie (se reescribe cuando el paso siguiente pasa por esa
  posicion; mientras, queda fuera de lo visible: pos > la de la fila, grupos con
  (pos + 1) // 4).
* Con un anillo mas chico que T + 2 la misma secuencia SI falla (control negativo: la
  prueba ve el error que la capacidad de ``qsa_ring_capacity`` evita).
* ``qsa_ring_capacity(4, S, bloque)`` >= S + 4 >= T + 3 para T = S + 1 <= 16.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_qsa_verificacion_cpu.py
"""

import importlib.util
import pathlib

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "verif_qsa_emu", RAIZ / "tools/idiotsavant/qwen4_looped/verif_qsa_emu.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

INICIO = 2100              # > 2051: el top-k elige de verdad (mas de 512 grupos)
# (T, aceptados): 2100 -> 2102 (n = 2 mod 4) -> 2103 (cierra un grupo con miembros
# del anillo) -> ... ; 0, 1, k y todos.
PASOS = [(8, 1), (8, 0), (8, 7), (8, 3), (2, 1), (5, 0), (8, 4), (3, 2)]


def _comparar(capacidad):
    c, filas, tokens = V.correr_verificacion(capacidad, INICIO, PASOS, semilla=3)
    ref, filas_ref = V.correr_de_a_uno(capacidad, tokens, INICIO)
    assert sorted(filas) == sorted(filas_ref) == list(range(INICIO, len(tokens)))
    malas = [p for p in filas
             if not (np.array_equal(filas[p][0], filas_ref[p][0])
                     and np.array_equal(np.sort(filas[p][1]),
                                        np.sort(filas_ref[p][1])))]
    return c, ref, tokens, malas


def test_verificar_y_rechazar_da_lo_mismo_que_de_a_uno():
    from vllm.models.qwen4_exp.common.qsa_cache import qsa_ring_capacity

    cap = qsa_ring_capacity(4, 7, 48)           # el anillo mas chico para T <= 8
    assert cap == 12
    c, ref, tokens, malas = _comparar(cap)
    assert malas == []
    fin = len(tokens)
    slots = ref.bt[0][np.arange(fin) // V.BS] * V.BS + np.arange(fin) % V.BS
    for s in slots:
        a = slice(s // V.BS * ref.blk, (s // V.BS + 1) * ref.blk)
        assert np.array_equal(c.pool[a], ref.pool[a])
    grupos = ref._slots_grupo(np.arange(fin // 4))
    assert np.array_equal(c.comp[grupos], ref.comp[grupos])
    abiertos = np.arange(fin // 4 * 4, fin) % cap
    assert np.array_equal(c.anillo[abiertos], ref.anillo[abiertos])


def test_control_negativo_anillo_chico():
    """Con 8 filas en el anillo (< T + 2) un borrador rechazado pisa un miembro
    comprometido del grupo abierto y las filas siguientes cambian."""
    _, _, _, malas = _comparar(8)
    assert malas


@pytest.mark.parametrize("S", range(1, 16))
def test_capacidad_del_anillo(S):
    from vllm.models.qwen4_exp.common.qsa_cache import qsa_ring_capacity

    for bloque in (48, 64, 1088, 2096 * 4):
        try:
            cap = qsa_ring_capacity(4, S, bloque)
        except ValueError:
            continue
        assert cap >= S + 4 and bloque % cap == 0
