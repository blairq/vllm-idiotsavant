# SPDX-License-Identifier: Apache-2.0
"""sk97_gdn_arbol (copia de SK-71 para el arbol reducido del Qwen4) en la GPU.

Que garantiza, contra sk71_gdn_verif sin tocar (padre NULL, la cadena de hoy):

- ``padre`` explicito con forma de cadena da los mismos bits (salida, estado de la
  conv, estado y cinta) que SK-71 en cadena.
- Arbol reducido (cadena 0..5, hojas 6 y 7 colgadas de 2 y 4): cada fila de la cadena
  da los bits de SK-71 con la cadena de 6 filas y cada hoja los de la ultima fila de
  SK-71 con la cadena de su camino, desde el mismo estado.
- Un paso en arbol y el siguiente con el camino de una hoja aceptado: bit a bit con
  ``sk71_emu`` (el rollback por la cinta sigue el camino, no la cadena).
- Hoja espejo (formas [0, 1] del modelo: hojas en 6 y 7 colgadas de 0 y 1, o una sola
  en 7 colgada de 1): con la entrada de la hoja igual a la de su gemelo de la cadena,
  la misma salida y la misma int8 de [5], tras un paso previo con nacc 1, 3 o una hoja.
- Capa GDN sin juntar (DECISIONES 82): con [qkvz | ba] de sus dos proyecciones
  (``gdn_sk70_q4.juntas_suelta``) los mismos bits que SK-71 con las juntas de siempre,
  y la hoja espejo igual a su gemelo.
- El paso siguiente a una hoja aceptada con el ``camino`` que arma el runner
  (``pendientes``, con la cola d + 1..8) da los bits del camino a mano.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_sk97.py --fondo
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk70_emu as b70  # noqa: E402
import test_sk71 as p71  # noqa: E402
import test_sk71_emu as b71  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

T = 8
REDUCIDO = [-1, 0, 1, 2, 3, 4, 2, 4]


class Placa97(p71.Placa):
    def __init__(self, par, nega, mundo):
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        super().__init__(par, nega, mundo)
        self.k = Kernel("sk97_gdn_arbol.cu", "sk97_gdn_arbol", warps=8)


def _suelta(a):
    """La entrada como la arma una capa GDN sin juntar (DECISIONES 82): [qkvz | ba]
    de sus dos proyecciones por ``juntas_suelta``, sin las columnas de ceros."""
    from vllm.idiotsavant.gdn_sk70_q4 import juntas_suelta

    x = a["x"]
    a["x"] = juntas_suelta(x[:, :6144].clone(), x[:, 6144:6176].clone())
    assert a["x"].stride() == (6176, 1)
    return a


def _correr(clase, par, nega, mundo, pedidos, con_padre, suelta=False):
    p = clase(par, nega, tuple(m.copy() for m in mundo))
    a = p.preparar(pedidos, con_padre)
    if suelta:
        _suelta(a)
    p.lanzar(a)
    torch.cuda.synchronize()
    assert not p.cnt.any()
    return p71._np16(p.y[:a["filas"]]), p


def _inicio(semilla):
    rng = np.random.default_rng(semilla)
    par, nega = b71._par(rng)
    return rng, par, nega, p71._mundo(rng, T)


def test_cadena_explicita_igual_a_sk71():
    rng, par, nega, mundo = _inicio(97)
    x = b70.fila(rng, T)
    y0, q0 = _correr(p71.Placa, par, nega, mundo, [(x, 2, 1, [], None)], False)
    y1, q1 = _correr(Placa97, par, nega, mundo,
                     [(x, 2, 1, [], list(range(-1, T - 1)))], True)
    assert np.array_equal(y0, y1)
    assert torch.equal(q0.cs_sd, q1.cs_sd) and torch.equal(q0.st, q1.st)
    assert torch.equal(q0.cinta, q1.cinta)


def test_hoja_igual_a_sk71_con_la_cadena_de_su_camino():
    rng, par, nega, mundo = _inicio(98)
    x = b70.fila(rng, T)
    y, _ = _correr(Placa97, par, nega, mundo, [(x, 2, 1, [], REDUCIDO)], True)
    yc, _ = _correr(p71.Placa, par, nega, mundo, [(x[:6], 2, 1, [], None)], False)
    assert np.array_equal(y[:6], yc)
    for hoja in (6, 7):
        cam = b71._camino_hasta(REDUCIDO, hoja)
        yh, _ = _correr(p71.Placa, par, nega, mundo, [(x[cam], 2, 1, [], None)], False)
        assert np.array_equal(y[hoja], yh[-1]), hoja


def test_hoja_aceptada_bit_a_bit_con_la_emulacion():
    rng, par, nega, mundo = _inicio(99)
    p = Placa97(par, nega, mundo)
    p.igual(par, nega, mundo, [(b70.fila(rng, T), 2, 1, [], REDUCIDO)], True)
    p.igual(par, nega, mundo, [(b70.fila(rng, T), 2, 1,
                                b71._camino_hasta(REDUCIDO, 7)[1:], REDUCIDO)], True)


def test_capa_sin_juntar_igual_a_sk71_con_las_mismas_juntas():
    """Capa sin juntar por SK-97 (DECISIONES 82): con [qkvz | ba] armado de las dos
    proyecciones (otro paso de fila, sin ceros), la cadena da los bits de SK-71 sobre
    las juntas con relleno (salida, conv, estado y cinta) y cada hoja del arbol los de
    SK-71 con la cadena de su camino."""
    rng, par, nega, mundo = _inicio(297)
    x = b70.fila(rng, T)
    y0, q0 = _correr(p71.Placa, par, nega, mundo, [(x, 2, 1, [], None)], False)
    y1, q1 = _correr(Placa97, par, nega, mundo,
                     [(x, 2, 1, [], list(range(-1, T - 1)))], True, suelta=True)
    assert np.array_equal(y0, y1)
    assert torch.equal(q0.cs_sd, q1.cs_sd) and torch.equal(q0.st, q1.st)
    assert torch.equal(q0.cinta, q1.cinta)
    y, _ = _correr(Placa97, par, nega, mundo, [(x, 2, 1, [], REDUCIDO)], True,
                   suelta=True)
    yc, _ = _correr(p71.Placa, par, nega, mundo, [(x[:6], 2, 1, [], None)], False)
    assert np.array_equal(y[:6], yc)
    for hoja in (6, 7):
        cam = b71._camino_hasta(REDUCIDO, hoja)
        yh, _ = _correr(p71.Placa, par, nega, mundo, [(x[cam], 2, 1, [], None)], False)
        assert np.array_equal(y[hoja], yh[-1]), hoja


def test_camino_de_pendientes_igual_al_camino_a_mano():
    """El paso siguiente a una hoja aceptada con el ``camino`` tal como lo arma el
    runner (``pendientes``: el camino de la hoja y despues d + 1..8, nacc = d + 1) da
    los mismos bits (salida, conv, estado y cinta) que con el camino a mano de
    ``test_hoja_aceptada_bit_a_bit_con_la_emulacion`` (igual a ``sk71_emu``)."""
    from vllm.idiotsavant import arbol_runner_q4 as ar

    rng, par, nega, mundo = _inicio(397)
    x1, x2 = b70.fila(rng, T), b70.fila(rng, T)
    camino = b71._camino_hasta(REDUCIDO, 7)
    d = len(camino) - 1
    cam, _ = ar.pendientes(torch.tensor([True], device="cuda"),
                           torch.tensor([7], device="cuda"),
                           torch.tensor([d], device="cuda"))
    salidas = []
    for del_runner in (False, True):
        p = Placa97(par, nega, tuple(m.copy() for m in mundo))
        p.lanzar(p.preparar([(x1, 2, 1, [], REDUCIDO)], True))
        a = p.preparar([(x2, 2, 1, camino[1:], REDUCIDO)], True)
        if del_runner:
            a["cam"][0] = cam[0]
        p.lanzar(a)
        torch.cuda.synchronize()
        assert not p.cnt.any()
        salidas.append((p71._np16(p.y[:T]), p.cs_sd.clone(), p.st.clone(),
                        p.cinta.clone()))
    (y0, c0, s0, t0), (y1, c1, s1, t1) = salidas
    assert np.array_equal(y0, y1)
    assert torch.equal(c0, c1) and torch.equal(s0, s1) and torch.equal(t0, t1)


ESPEJOS = ([-1, 0, 1, 2, 3, 4, 0, 1], [-1, 0, 1, 2, 3, 4, 5, 1])


def _gemelos(padre):
    """(hoja, gemelo): la fila de la cadena de la profundidad de cada hoja."""
    return [(f, p + 1) for f, p in enumerate(padre) if f and p != f - 1]


@pytest.mark.parametrize("padre", ESPEJOS)
@pytest.mark.parametrize("previo", ["nacc1", "nacc3", "hoja"])
@pytest.mark.parametrize("con_q8", [False, True])
@pytest.mark.parametrize("suelta", [False, True])
def test_hoja_espejo_igual_a_su_gemelo(padre, previo, con_q8, suelta):
    """Hoja espejo (``--arbol-espejo``): con la entrada de cada hoja igual a la de la
    fila de la cadena de su profundidad, la salida de la hoja es bit a bit la de su
    gemelo (y la int8 de [5]), con el estado y la conv que deja un paso anterior en
    cadena (nacc 1 o 3) o con una hoja aceptada; T = 8 y las formas del modelo; con
    ``suelta``, la entrada de una capa sin juntar (``juntas_suelta``)."""
    rng, par, nega, mundo = _inicio(197)
    p = Placa97(par, nega, mundo)
    a = p.preparar([(b70.fila(rng, T), 2, 1, [], REDUCIDO)], True)
    p.lanzar(a)                                  # un paso previo en arbol
    camino = {"nacc1": [], "nacc3": [1, 2],
              "hoja": b71._camino_hasta(REDUCIDO, 7)[1:]}[previo]
    x = b70.fila(rng, T)
    for hoja, gem in _gemelos(padre):
        x[hoja] = x[gem]
    a = p.preparar([(x, 2, 1, camino, padre)], True)
    if suelta:
        _suelta(a)
    extra = None
    if con_q8:
        signos = p71._t(rng.choice([-1, 1], 2048).astype(np.int32))
        q = torch.zeros(64, 2048, dtype=torch.int8, device="cuda")
        esc = torch.zeros(64, device="cuda")
        extra = (signos, q, esc, p71._t(np.array([0.37], np.float32)),
                 torch.zeros(8, dtype=torch.int32, device="cuda"))
    p.lanzar(a, extra)
    torch.cuda.synchronize()
    y = p71._np16(p.y[:T])
    for hoja, gem in _gemelos(padre):
        assert np.array_equal(y[hoja], y[gem]), (hoja, gem)
        if con_q8:
            assert torch.equal(extra[1][hoja], extra[1][gem]), ("q8", hoja, gem)
            assert torch.equal(extra[2][hoja], extra[2][gem]), ("esc", hoja, gem)
