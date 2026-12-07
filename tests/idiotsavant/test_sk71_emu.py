# SPDX-License-Identifier: Apache-2.0
"""Especificacion de SK-71 (GDN de Qwen4 con 1 a 8 filas por pedido) en CPU.

Que garantiza:

- T = 1 es el decode de siempre: con una fila, sk71_emu da los bits de sk70_emu.
- Verificar T filas da BIT A BIT lo mismo que T pasos de 1 fila (tolerancia 0): sobre
  un flujo de tokens, con K = T - 1 borradores fijos por servidor (T = 2, 4, 8),
  pasos con 0, 1, k y todos los borradores aceptados (el resto, al azar, rechazados)
  dan, en las filas aceptadas, la salida de la GDN de 1 fila en esa posicion; y al
  final, reproduciendo la cinta, el estado de la recurrencia y la ventana de la conv
  son los de 1 fila.
- Dos pedidos alternados (bloques y slots propios) no se tocan; una fila de relleno
  (bloque <= 0) sale en cero y no escribe nada.

No prueba el kernel (todavia no existe) ni el modelo; ver COMO_PROBAR "SK-71".

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_sk71_emu.py
"""

import importlib.util
import pathlib

import numpy as np
import pytest

import test_sk70_emu as b70

RAIZ = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "sk71_emu", RAIZ / "tools/idiotsavant/qwen4_looped/sk71_emu.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

NB, NSL = 4, 3


def _par(rng):
    par = b70.parametros(rng)
    return par, b70.nega(par)


def _estado(rng, L):
    st = rng.normal(0, 0.05, (NB, 16, 128, 128)).astype(np.float32)
    cs = b70.a_bf16(rng.normal(0, 1, (NB, 4096, L)))
    return cs, st


class Una:
    """Referencia: pasos de 1 fila (estado de la conv de 3 columnas)."""

    def __init__(self, par, nega, cs3, st, blq):
        self.par, self.nega, self.blq = par, nega, blq
        self.cs, self.st = cs3.copy(), st.copy()
        self.cinta = np.zeros((NSL, 1, E.FILA), np.float32)

    def token(self, fila):
        return E.paso(fila[None], self.par["cw"], self.cs, self.st, self.cinta,
                      self.blq, 0, [], self.nega, self.par["dtb"], self.par["nw"])[0]


def test_una_fila_es_sk70():
    rng = np.random.default_rng(30)
    par, nega = _par(rng)
    cs, st = _estado(rng, 3)
    cs2, st2 = cs.copy(), st.copy()
    cinta = np.zeros((NSL, 1, E.FILA), np.float32)
    for _ in range(3):
        x = b70.fila(rng, 1)
        y = E.paso(x, par["cw"], cs, st, cinta, 2, 1, [], nega, par["dtb"], par["nw"])
        y70 = E.E.gdn_decode1(x, x[:, 6144:], par["cw"], cs2, st2,
                              np.array([2], np.int32), nega, par["dtb"], par["nw"])
        assert np.array_equal(y, y70)
    assert np.array_equal(cs, cs2) and np.array_equal(st.view(np.uint32),
                                                       st2.view(np.uint32))


def _materializar(st, cinta, blq, slot, nacc):
    """El estado al ultimo aceptado: estado guardado + nacc - 1 filas de cinta."""
    s = st[blq].copy()
    for f in cinta[slot, :nacc - 1]:
        for hv in range(16):
            h = hv // 2
            s[hv] = E._regla(s[hv], f[h * 128:(h + 1) * 128],
                             f[E.F_V + hv * 128:E.F_V + (hv + 1) * 128],
                             f[E.F_E + hv], f[E.F_B + hv])
    return s


def _aceptados(T, rng, n):
    """0, 1, k y todos los borradores aceptados, y el resto al azar."""
    fijos = [0, min(1, T - 1), (T - 1) // 2, T - 1]
    return fijos + [int(rng.integers(0, T)) for _ in range(n)]


def _correr(rng, par, nega, flujo, T, aceptados, blq, slot, cs, st, cinta, una,
            p=0, nacc=1):
    for a in aceptados:
        filas = np.concatenate([flujo[p:p + 1 + a], b70.fila(rng, T - 1 - a)])
        y = E.paso(filas, par["cw"], cs, st, cinta, blq, slot,
                   list(range(1, nacc)), nega, par["dtb"], par["nw"])
        for i in range(1 + a):
            assert np.array_equal(y[i], una.token(flujo[p + i])), (T, a, i)
        p, nacc = p + 1 + a, 1 + a
    return p, nacc


@pytest.mark.parametrize("T", [2, 4, 8])
def test_verificar_t_filas_igual_a_t_pasos_de_una(T):
    rng = np.random.default_rng(31 + T)
    par, nega = _par(rng)
    cs, st = _estado(rng, T + 2)
    cinta = np.zeros((NSL, T - 1, E.FILA), np.float32)
    una = Una(par, nega, cs[:, :, :3], st, 1)  # la misma historia de conv y estado
    flujo = b70.fila(rng, 10 * T + 10)
    p, nacc = _correr(rng, par, nega, flujo, T, _aceptados(T, rng, 4), 1, 2, cs, st,
                      cinta, una)
    s = _materializar(st, cinta, 1, 2, nacc)
    assert np.array_equal(s.view(np.uint32), una.st[1].view(np.uint32))
    assert np.array_equal(cs[1][:, nacc - 1:nacc + 2], una.cs[1])


def test_dos_pedidos_alternados_y_relleno():
    rng = np.random.default_rng(32)
    par, nega = _par(rng)
    T = 8
    cs, st = _estado(rng, T + 2)
    cinta = np.zeros((NSL, T - 1, E.FILA), np.float32)
    unas = {b: Una(par, nega, cs[:, :, :3], st, b) for b in (1, 3)}
    flujos = {1: b70.fila(rng, 100), 3: b70.fila(rng, 100)}
    estado = {1: (0, 1), 3: (0, 1)}
    slots = {1: 0, 3: 2}
    for i, a in enumerate(_aceptados(T, rng, 2)):
        blq = 1 if i % 2 == 0 else 3
        estado[blq] = _correr(rng, par, nega, flujos[blq], T, [a], blq, slots[blq], cs,
                              st, cinta, unas[blq], *estado[blq])
    antes = (cs.copy(), st.copy(), cinta.copy())
    y = E.paso(b70.fila(rng, T), par["cw"], cs, st, cinta, 0, 1, [], nega,
               par["dtb"], par["nw"])
    assert not y.any()
    assert all(np.array_equal(x, z) for x, z in zip(antes, (cs, st, cinta)))


# arbol de 8: 0 -> 1 -> 3 -> 6 ; 0 -> 2 -> 4 ; 2 -> 5 -> 7
ARBOL = [-1, 0, 0, 1, 2, 2, 3, 5]


def _camino_hasta(padre, hoja):
    c = [hoja]
    while padre[c[-1]] >= 0:
        c.append(padre[c[-1]])
    return c[::-1]


@pytest.mark.parametrize("hoja", [0, 6, 4, 7])
def test_arbol_igual_a_cada_camino_como_cadena(hoja):
    """Un paso en arbol da, en cada nodo del camino raiz-hoja aceptado, lo que da 1 fila
    por token sobre ese camino; el paso siguiente reproduce ese camino de la cinta y
    sigue igual que la referencia (estado y ventana de la conv, bit a bit)."""
    rng = np.random.default_rng(50 + hoja)
    par, nega = _par(rng)
    T = len(ARBOL)
    cs, st = _estado(rng, T + 2)
    cinta = np.zeros((NSL, T - 1, E.FILA), np.float32)
    una = Una(par, nega, cs[:, :, :3], st, 2)
    filas = b70.fila(rng, T)
    y = E.paso(filas, par["cw"], cs, st, cinta, 2, 1, [], nega, par["dtb"], par["nw"],
               padre=ARBOL)
    camino = _camino_hasta(ARBOL, hoja)
    for nodo in camino:
        assert np.array_equal(y[nodo], una.token(filas[nodo])), nodo
    # paso siguiente en cadena, reproduciendo el camino aceptado
    sig = b70.fila(rng, T)
    y2 = E.paso(sig, par["cw"], cs, st, cinta, 2, 1, camino[1:], nega, par["dtb"],
                par["nw"])
    assert np.array_equal(y2[0], una.token(sig[0]))
