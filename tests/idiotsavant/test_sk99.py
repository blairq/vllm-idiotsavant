# SPDX-License-Identifier: Apache-2.0
"""sk99_ple_i4 (copia de SK-90 para el arbol reducido del Qwen4) en la placa.

Que garantiza, contra sk90_ple_i4 sin tocar (``padre`` nulo, la cadena), en los dos
rangos de TP=2:

- ``padre`` explicito con forma de cadena da los mismos bits (int8 y S').
- Arbol reducido (cadena 0..5, hojas 6 y 7 colgadas de 2 y 4): las filas de la cadena
  dan los bits de SK-90 con la cadena de 6 filas y cada hoja los de la ultima fila de
  SK-90 con la cadena de su camino (mismo contexto del pedido).
- El arbol reducido bit a bit con ``sk90_emu``.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_sk99.py --fondo
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk90_gpu as g90  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
REDUCIDO = [-1, 0, 1, 2, 3, 4, 2, 4]
K = g90.CHICA


def _camino(padre, hoja):
    c = [hoja]
    while padre[c[-1]] >= 0:
        c.append(padre[c[-1]])
    return c[::-1]


def _correr(entrada, ids, ctx, padre=None):
    """[(int8, S') por rango] de un pedido con las filas ``ids``."""
    from vllm.idiotsavant import ple_i4_q4 as H

    T = len(ids)
    qsl = np.array([0, T], np.int32)
    out = []
    for inicio, fin in g90._rangos(K):
        _, sal, esc = H.salida_y_escala(T, DEV)
        sal.fill_(99)
        esc.fill_(7)
        H.sk90_cuda(torch.from_numpy(np.ascontiguousarray(ids)).to(DEV),
                    torch.from_numpy(qsl).to(DEV), torch.from_numpy(ctx).to(DEV),
                    g90._tabla(fin - inicio, inicio, False), sal, esc,
                    (K.mult, K.primos, K.desp, K.eos), inicio, fin, 0,
                    None if padre is None else torch.tensor(
                        padre, dtype=torch.int32, device=DEV), entrada)
        torch.cuda.synchronize()
        out.append((sal.cpu().numpy(), esc.cpu().numpy().view(np.uint16)))
    return out


def _lote(semilla):
    ids, _, ctx = g90._lote(np.random.default_rng(semilla), [8])
    return ids, ctx


def test_cadena_explicita_igual_a_sk90():
    ids, ctx = _lote(97)
    a = _correr("sk90_ple_i4", ids, ctx)
    b = _correr("sk99_ple_i4", ids, ctx, list(range(-1, 7)))
    for (q0, s0), (q1, s1) in zip(a, b):
        assert np.array_equal(q0, q1) and np.array_equal(s0, s1)


def test_hoja_igual_a_sk90_con_la_cadena_de_su_camino():
    ids, ctx = _lote(98)
    y = _correr("sk99_ple_i4", ids, ctx, REDUCIDO)
    yc = _correr("sk90_ple_i4", ids[:6], ctx)
    for (q, s), (qc, sc) in zip(y, yc):
        assert np.array_equal(q[:6], qc) and np.array_equal(s[:6], sc)
    for hoja in (6, 7):
        yh = _correr("sk90_ple_i4", ids[_camino(REDUCIDO, hoja)], ctx)
        for (q, s), (qh, sh) in zip(y, yh):
            assert np.array_equal(q[hoja], qh[-1]), hoja
            assert np.array_equal(s[hoja], sh[-1]), hoja


def test_arbol_reducido_contra_la_emulacion():
    ids, ctx = _lote(99)
    qsl = np.array([0, len(ids)], np.int32)
    th = g90.emu.ids_emu(K, ids, qsl, ctx, REDUCIDO)
    for (q8, sp), (inicio, fin) in zip(_correr("sk99_ple_i4", ids, ctx, REDUCIDO),
                                       g90._rangos(K)):
        rq, rsp = g90.emu.salida_emu(
            th, lambda f, i=inicio: g90.emu.fila_sintetica(f + i), inicio, fin, 0)
        np.testing.assert_array_equal(q8, rq)
        np.testing.assert_array_equal(sp, rsp)
