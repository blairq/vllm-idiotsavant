# SPDX-License-Identifier: Apache-2.0
"""Placa: la salida del MoE de las filas 0..5 depende de las filas 6 y 7 del lote?

Solo kernels de la CADENA (ninguno del arbol): ``a8_q4.moe_nucleo`` como lo corre la
candidata (SK-42bfr, router SK-43bfm con ``router_m``, Marlin MoE W4A8 en las dos
etapas, SK-23bf entre ellas, ``moe_sum``), con los 257 expertos sinteticos de
``test_a8_q4._Moe`` (formas de un rango con TP=2; los mismos que ``test_sk94.py``).

Lotes de 8 a 64 filas: las filas 0..5 fijas, las demas cambian en 4 variantes. Se exige:

* Cada lote repetido da los mismos bits (determinista con las mismas entradas).
* En las filas 0..5, el ruteo (ids y pesos) y la entrada int8 (q1, e1) son iguales en
  todas las variantes: lo que cambie despues es de los expertos, no de la entrada.
* ``test_marlin_...``: la salida de las filas 0..5 CAMBIA en al menos una variante
  (confirma el hallazgo de DECISIONES fila 39 y ``docs/idiotsavant/qwen4/ptx/
  marlin_moe_wna16.md``: Marlin corta K entre bloques y la suma en fp32 depende de
  cuantos bloques de experto tiene el lote). Linea ``MOE LOTE marlin``.
* ``test_sk94_...``: con SK-94 (``--moe-entero``, fila 63, fuera de la candidata) las
  filas 0..5 dan los mismos bits en todas las variantes. Linea ``MOE LOTE sk94``.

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
FIJAS = 6
VARIANTES = (201, 202, 203, 204)
REPETICIONES = 5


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


def _lotes(filas: int = 8):
    base = _x(FIJAS, 77)
    return [torch.cat([base, _x(filas - FIJAS, s)]).contiguous() for s in VARIANTES]


def _correr(moe, monkeypatch, entero: bool, filas: int = 8):
    from vllm.idiotsavant import a8_q4, moe_entero_q4, moe_q4

    monkeypatch.setattr(moe_q4, "_ROUTER_M", [True])  # como la candidata (router_m)
    if entero:
        for e in ("gu", "down"):
            moe_entero_q4._kernel(e)
    monkeypatch.setattr(moe_entero_q4, "_ACTIVO", [True] if entero else [])
    salidas, entradas = [], []
    for x in _lotes(filas):
        xr, q1, e1 = a8_q4.q8r_cuda(x, moe.sg, moe.g1)
        ids, pesos, _, _, npp = moe_q4.router_sk(xr, moe.wr, a8_q4.LB_INT8)
        torch.cuda.synchronize()
        entradas.append((ids[:FIJAS].clone(), pesos[:FIJAS].clone(),
                         q1[:FIJAS].clone(), e1[:FIJAS].clone(), int(npp.item())))
        ys = []
        for _ in range(REPETICIONES):
            y = a8_q4.moe_nucleo(x, moe.wr, moe.a8, moe.sg, moe.g1, moe.g2)
            torch.cuda.synchronize()
            ys.append(y.clone().view(torch.int16))
        for y in ys[1:]:
            assert torch.equal(y, ys[0]), "el mismo lote no repite los bits"
        salidas.append(ys[0])
    for ent in entradas[1:]:
        for a, b in zip(ent[:4], entradas[0][:4]):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), \
                "ruteo o entrada int8 de las filas 0..5 distinta"
    distintos = [int((y[:FIJAS] != salidas[0][:FIJAS]).sum()) for y in salidas[1:]]
    npps = [e[4] for e in entradas]
    return distintos, npps, salidas[0][:FIJAS].numel()


# lotes de 8 (la verificacion de un pedido), 16, 32 y 64 filas: con mas filas varian
# mas los bloques por experto (npp) y con ellos el reparto de K de Marlin
LOTES_MARLIN = (8, 16, 32, 64)


def test_marlin_filas_0_a_5_cambian_con_las_otras_filas(moe, monkeypatch):
    """Guarda de por que ``--moe-entero`` es el criterio de «mismo texto»: con Marlin
    la salida de las filas 0..5 cambia con el resto del lote en al menos uno de los
    tamanos. Con lotes de 8 solos no cambio (16aa42e342, npp 864..928)."""
    por_lote = {}
    for filas in LOTES_MARLIN:
        distintos, npps, n = _correr(moe, monkeypatch, False, filas)
        por_lote[filas] = distintos
        print(f"\nMOE LOTE marlin {filas} filas: filas 0..5 distintas contra la "
              f"variante 0: {distintos} de {n} elementos; npp por variante {npps}")
    assert any(max(d) > 0 for d in por_lote.values()), (
        f"Marlin no cambio las filas 0..5 con ningun lote: {por_lote}")


@pytest.mark.parametrize("filas", [8, 16])
def test_sk94_filas_0_a_5_no_cambian(moe, monkeypatch, filas):
    distintos, npps, n = _correr(moe, monkeypatch, True, filas)
    print(f"\nMOE LOTE sk94 {filas} filas: filas 0..5 distintas contra la variante 0: "
          f"{distintos} de {n} elementos; npp por variante {npps}")
    assert max(distintos) == 0
