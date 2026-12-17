# SPDX-License-Identifier: Apache-2.0
"""Placa: con la suma entera (SK-94, ``--moe-entero``) la salida del MoE de unas filas
no depende del resto del lote.

Solo kernels de la CADENA (ninguno del arbol): ``a8_q4.moe_nucleo`` como lo corre la
candidata (SK-42bfr, router SK-43bfm con ``router_m``, SK-23bf entre las dos etapas,
``moe_sum``), con los 257 expertos sinteticos de ``test_a8_q4._Moe`` (formas de un
rango con TP=2; los mismos que ``test_sk94.py``).

Las filas 0..4 son fijas; el lote tiene 5, 7, 8 o 16 filas y las que siguen a las
fijas cambian en 4 variantes de contenido. Se exige:

* Cada lote repetido da los mismos bits (determinista con las mismas entradas).
* En las filas fijas, el ruteo (ids y pesos) y la entrada int8 (q1, e1) son iguales en
  todos los lotes: lo que cambie despues es de los expertos, no de la entrada.
* ``test_sk94_...`` (la guarda): con SK-94 las filas fijas dan los mismos bits con
  cualquier cantidad y contenido de las demas filas. Linea ``MOE LOTE sk94``.
* ``test_marlin_...`` (solo anota, sin asercion): con Marlin, cuantos elementos de las
  filas fijas cambian. En este caso sintetico no cambio ninguno (16aa42e342 con 8
  filas, 118e197784 con 8, 16 y 32); la dependencia del lote de Marlin se vio en el
  modelo (DECISIONES fila 39 y la del arbol con ``--moe-entero``). Linea
  ``MOE LOTE marlin``.

    lanzar_q4.py pruebas tests/idiotsavant/test_moe_lote_q4.py --fondo
"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

if not torch.cuda.is_available():
    pytest.skip("sin placa", allow_module_level=True)

DEV = "cuda"
FIJAS = 5
LOTES = (5, 7, 8, 16)  # filas del lote; 16 es el tope de SK-94
VARIANTES = (201, 202, 203, 204)
REPETICIONES = 3


@pytest.fixture(scope="module")
def moe():
    import test_a8_q4 as ta

    from vllm.idiotsavant import moe_q4

    moe_q4.trabajo(torch.device(DEV))
    m = ta._Moe(31)
    m.sg = ta._signos()
    return m


def _x(filas, semilla):
    g = torch.Generator(device=DEV).manual_seed(semilla)
    x = torch.randn((filas, 2048), generator=g, device=DEV) * torch.exp(
        torch.rand((filas, 1), generator=g, device=DEV) * 4 - 2
    )
    return x.bfloat16()


def _lotes():
    """(filas, variante, lote): las fijas y despues otras de cada variante."""
    base = _x(FIJAS, 77)
    for filas in LOTES:
        for s in VARIANTES if filas > FIJAS else VARIANTES[:1]:
            resto = [_x(filas - FIJAS, s)] if filas > FIJAS else []
            yield filas, s, torch.cat([base, *resto]).contiguous()


def _correr(moe, monkeypatch, entero: bool):
    """{(filas, variante): elementos distintos de las filas fijas contra el primer
    lote}, y el npp de cada lote."""
    from vllm.idiotsavant import a8_q4, moe_entero_q4, moe_q4

    monkeypatch.setattr(moe_q4, "_ROUTER_M", [True])  # como la candidata (router_m)
    if entero:
        for e in ("gu", "down"):
            moe_entero_q4._kernel(e)
    monkeypatch.setattr(moe_entero_q4, "_ACTIVO", [True] if entero else [])
    primero = entrada0 = None
    distintos, npps = {}, {}
    for filas, s, x in _lotes():
        xr, q1, e1 = a8_q4.q8r_cuda(x, moe.sg, moe.g1)
        ids, pesos, _, _, npp = moe_q4.router_sk(xr, moe.wr, a8_q4.LB_INT8)
        torch.cuda.synchronize()
        entrada = [t[:FIJAS].clone() for t in (ids, pesos, q1, e1)]
        ys = []
        for _ in range(REPETICIONES):
            y = a8_q4.moe_nucleo(x, moe.wr, moe.a8, moe.sg, moe.g1, moe.g2)
            torch.cuda.synchronize()
            ys.append(y.clone().view(torch.int16))
        for y in ys[1:]:
            assert torch.equal(y, ys[0]), ("el mismo lote no repite los bits", filas)
        if primero is None:
            primero, entrada0 = ys[0][:FIJAS], entrada
        for a, b in zip(entrada, entrada0):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), \
                ("ruteo o entrada int8 de las filas fijas distinta", filas, s)
        distintos[(filas, s)] = int((ys[0][:FIJAS] != primero).sum())
        npps[(filas, s)] = int(npp.item())
    return distintos, npps, primero.numel()


def _linea(nombre, distintos, npps, n):
    print(f"\nMOE LOTE {nombre}: filas 0..{FIJAS - 1} distintas contra el lote de "
          f"{LOTES[0]} filas, por (filas, variante): {distintos} de {n} elementos; "
          f"npp {npps}")


def test_sk94_filas_fijas_no_cambian_con_el_resto_del_lote(moe, monkeypatch):
    distintos, npps, n = _correr(moe, monkeypatch, entero=True)
    _linea("sk94", distintos, npps, n)
    assert not any(distintos.values()), distintos


def test_marlin_solo_anota(moe, monkeypatch):
    distintos, npps, n = _correr(moe, monkeypatch, entero=False)
    _linea("marlin (sin asercion)", distintos, npps, n)
