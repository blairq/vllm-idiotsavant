# SPDX-License-Identifier: Apache-2.0
"""sk98_ple_conv (copia de SK-59 para el arbol reducido del Qwen4) en la placa.

Que garantiza, contra sk59_ple_conv sin tocar (``padre`` y ``ventana`` nulos: cadena):

- los buffers por defecto de la opcion (salto 1, ventana relativa 0..8), con varios
  pedidos, rechazos y bloque nulo: los mismos bits (salida y estado) que SK-59.
- Arbol reducido (cadena 0..5, hojas 6 y 7 colgadas de 2 y 4): las filas de la cadena
  dan los bits de SK-59 con la cadena de 6 filas y cada hoja los de la ultima fila de
  SK-59 con la cadena de su camino, con la misma ventana.
- El arbol reducido con una ventana de camino aceptado: salida a 1 ulp de ``sk59_emu``
  y estado bit a bit (la tolerancia de SK-59: exp y division de fast-math).
- La ventana que arma el runner para el paso siguiente (``pendientes``, relativa a
  nacc - 1) da los bits de la ventana absoluta del camino de la hoja.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_sk98.py --fondo
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk59_gpu as g59  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

E, D, MAXL, CAP = g59.E, g59.D, g59.MAXL, g59.CAP
REDUCIDO = [-1, 0, 1, 2, 3, 4, 2, 4]


def _camino(padre, hoja):
    c = [hoja]
    while padre[c[-1]] >= 0:
        c.append(padre[c[-1]])
    return c[::-1]


@pytest.fixture(scope="module")
def k59():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk59_ple_conv.cu", "sk59_ple_conv", warps=4)


@pytest.fixture(scope="module")
def k98():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk98_ple_conv.cu", "sk98_ple_conv", warps=4)


def _datos(semilla, filas):
    rng = np.random.default_rng(semilla)
    return (g59._azar(rng, (filas, D)), g59._azar(rng, (D, 4), 0.5),
            g59._azar(rng, (2, D, CAP)))


def _qsl(n):
    return np.array([0, n], np.int32)


def _salto(padre):
    return (np.arange(len(padre)) - np.asarray(padre)).astype(np.int32)


def test_buffers_por_defecto_igual_a_sk59(k59, k98):
    """Salto 1 en todas las filas y ventana relativa 0..8 (lo que la opcion pasa
    siempre por defecto) dan los bits de SK-59 con NULL, con pedidos de 8, 5 y 1 filas,
    rechazos y el bloque nulo."""
    rng = np.random.default_rng(98)
    largos, nacc, sidx = [8, 5, 1], np.array([3, 1, 8], np.int32), [1, 0, 2]
    qsl = np.concatenate([[0], np.cumsum(largos)]).astype(np.int32)
    x, w = g59._azar(rng, (qsl[-1], D)), g59._azar(rng, (D, 4), 0.5)
    estado = g59._azar(rng, (3, D, CAP))
    ven = np.tile(np.arange(E.VEN, dtype=np.int32), (3, 1))
    a = g59._lanzar(k59, x, estado, w, sidx, qsl=qsl, nacc=nacc)
    b = g59._lanzar(k98, x, estado, w, sidx, qsl=qsl, nacc=nacc, ventana=ven,
                    padre=np.ones(qsl[-1], np.int32))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_hoja_igual_a_sk59_con_la_cadena_de_su_camino(k59, k98):
    x, w, estado = _datos(99, MAXL)
    ven = np.array([E.ventana_siguiente([0, 2, 5])], np.int32)
    y, _ = g59._lanzar(k98, x, estado, w, [1], qsl=_qsl(MAXL), ventana=ven,
                       padre=_salto(REDUCIDO))
    yc, _ = g59._lanzar(k59, x[:6], estado, w, [1], qsl=_qsl(6),
                        ventana=ven)
    assert np.array_equal(y[:6], yc)
    for hoja in (6, 7):
        cam = _camino(REDUCIDO, hoja)
        yh, _ = g59._lanzar(k59, x[cam], estado, w, [1], qsl=_qsl(len(cam)),
                            ventana=ven)
        assert np.array_equal(y[hoja], yh[-1]), hoja


def test_arbol_reducido_contra_la_emulacion(k98):
    x, w, estado = _datos(100, MAXL)
    ven = np.array([E.ventana_siguiente([0, 1, 4])], np.int32)
    args = dict(qsl=_qsl(MAXL), ventana=ven)
    ref, ref_est = E.sk59_emu(x, estado, w, [1], maxl=MAXL,
                              padre=np.array(REDUCIDO, np.int32), **args)
    # sin nacc la ventana relativa es la absoluta (nacc - 1 = 0)
    out, est = g59._lanzar(k98, x, estado, w, [1], padre=_salto(REDUCIDO), **args)
    assert g59._ulp(out, ref) <= 1.0 and np.array_equal(est, ref_est)


def test_ventana_de_pendientes_igual_a_la_absoluta(k98):
    """La ventana del paso siguiente tal como la arma el runner (``pendientes``:
    relativa a nacc - 1 = d, con nacc = d + 1) da los bits de la ventana absoluta del
    camino de la hoja (``ventana_siguiente``) con nacc = 1, en el arbol reducido."""
    from vllm.idiotsavant import arbol_runner_q4 as ar

    x, w, estado = _datos(101, MAXL)
    dev = "cuda"
    for hoja in (6, 7):
        cam = _camino(REDUCIDO, hoja)
        d = len(cam) - 1
        _, ven = ar.pendientes(torch.tensor([True], device=dev),
                               torch.tensor([hoja], device=dev),
                               torch.tensor([d], device=dev))
        rel = ven.cpu().numpy().astype(np.int32)
        a = g59._lanzar(k98, x, estado, w, [1], qsl=_qsl(MAXL),
                        nacc=np.array([d + 1], np.int32), ventana=rel,
                        padre=_salto(REDUCIDO))
        b = g59._lanzar(k98, x, estado, w, [1], qsl=_qsl(MAXL),
                        nacc=np.array([1], np.int32),
                        ventana=np.array([E.ventana_siguiente(cam)], np.int32),
                        padre=_salto(REDUCIDO))
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), hoja
