# SPDX-License-Identifier: Apache-2.0
"""Expansion de QSA del arbol reducido del Qwen4 (``qsa_arbol_q4.expandir``, copia de
``expand_qsa_block_indices_cuda``) en la placa.

Que garantiza:

- con la ranura propia de cada fila igual a su posicion (la cadena), los mismos bits
  que la expansion de siempre, con posiciones que cierran y que no cierran grupo y
  varios pedidos;
- arbol reducido (cadena 0..5, hojas 6 y 7 colgadas de 2 y 4, posicion = base +
  profundidad): cada nodo de la cadena da lo de la expansion de siempre y cada hoja lo
  del nodo de la cadena de su misma profundidad (su camino) con su token propio
  movido a la ranura de su fila, una sola vez; los demas, sus ancestros.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_qsa_arbol_q4.py --fondo
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
RATIO, TOPK = 4, 64
REDUCIDO = [-1, 0, 1, 2, 3, 4, 2, 4]


def _bloques(g, posiciones):
    """Top-k comprimido al azar: bloques completos distintos de cada fila, -1 al
    final."""
    filas = []
    for p in posiciones.tolist():
        n = (p + 1) // RATIO
        b = torch.randperm(n, generator=g)[: TOPK // RATIO].sort().values
        filas.append(torch.cat([b, torch.full((TOPK // RATIO - len(b),), -1)]))
    return torch.stack(filas).to(torch.int32).to(DEV)


def _de_siempre(bloques, pos, largos, req):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import expand_qsa_block_indices_cuda

    return expand_qsa_block_indices_cuda(bloques, pos, largos, req, RATIO, TOPK)


def test_cadena_igual_a_la_expansion_de_siempre():
    from vllm.idiotsavant import qsa_arbol_q4 as A

    g = torch.Generator().manual_seed(81)
    largos = torch.tensor([130, 37, 9], dtype=torch.int32, device=DEV)
    pos = torch.tensor([122 + i for i in range(8)] + [29 + i for i in range(8)]
                       + [1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32, device=DEV)
    req = torch.tensor([0] * 8 + [1] * 8 + [2] * 8, dtype=torch.int32, device=DEV)
    bl = _bloques(g, pos.cpu())
    a = _de_siempre(bl, pos, largos, req)
    b = A.expandir(bl, pos, pos.clone(), largos, req, RATIO, TOPK)
    torch.cuda.synchronize()
    assert torch.equal(a, b)


@pytest.mark.parametrize("base", [101, 1, 205])
def test_cada_nodo_contra_su_camino_en_cadena(base):
    from vllm.idiotsavant import qsa_arbol_q4 as A

    prof = [0] * 8
    for f in range(1, 8):
        prof[f] = prof[REDUCIDO[f]] + 1
    assert all((base + prof[f] + 1) % RATIO for f in (6, 7)), "hoja que cierra grupo"
    g = torch.Generator().manual_seed(base)
    largos = torch.tensor([base + 8], dtype=torch.int32, device=DEV)
    pos = torch.tensor([base + d for d in prof], dtype=torch.int32, device=DEV)
    propio = torch.arange(base, base + 8, dtype=torch.int32, device=DEV)
    req = torch.zeros(8, dtype=torch.int32, device=DEV)
    bl = _bloques(g, pos.cpu())
    for f in (6, 7):  # la hoja ve los bloques del nodo de su profundidad
        bl[f] = bl[prof[f]]
    arbol = A.expandir(bl, pos, propio, largos, req, RATIO, TOPK)
    cadena = _de_siempre(bl[:6], pos[:6], largos, req[:6])
    torch.cuda.synchronize()
    assert torch.equal(arbol[:6], cadena)
    for f in (6, 7):
        d = prof[f]
        esperado = torch.where(cadena[d] == base + d, base + f, cadena[d])
        assert torch.equal(arbol[f], esperado), f
        assert int((arbol[f] == base + f).sum()) == 1, f
        assert int((arbol[f] == base + d).sum()) == 0, f
