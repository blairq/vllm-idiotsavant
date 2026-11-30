# SPDX-License-Identifier: Apache-2.0
"""El plan del prefill de atencion (SK-18) es del paso que lo armo, y de ningun otro.

``sk18_attn`` planea una vez por paso y reusa el plan en las demas capas de atencion. La
clave era ``(id(md), num_actual_tokens, max_seq_len)``: si la metadata del paso anterior
ya se habia liberado, CPython le podia dar su direccion a la nueva, y un paso con los
mismos tamanos reusaba el plan viejo, con las PAGINAS DEL OTRO PEDIDO.

Dos pedidos del mismo largo en paginas distintas se turnan, cada paso con su metadata
propia, que se libera antes de armar la siguiente (como hace el motor). Cada salida
tiene que ser, bit a bit, la del mismo paso sin ningun plan guardado.

    pytest -q tests/idiotsavant/test_plan_prefill.py      # en la imagen del fork, 1 GPU

No levanta el motor: arma el paso con ``atencion_sintetica``.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

CTX, CHUNK, PASOS = 2000, 44, 40


def _olvidar_planes(A):
    for est in A._fi.values():
        est["clave"] = None
    for b in A._bufs_pf.values():
        b.clave = None


def _paso(esc, pedido, mixto, q):
    """Un paso de prefill de ``pedido`` (con un decode del pedido 0 adelante si
    ``mixto``). La metadata solo vive aca adentro."""
    filas = [0, pedido] if mixto else [pedido]
    largos = [esc.L, CHUNK] if mixto else [CHUNK]
    md = esc.metadata(largos, [CTX + esc.L] * len(filas))
    md.block_table = esc.block_table[filas]
    return esc.forward(q, md).clone(), id(md)


@pytest.mark.parametrize("entero", [False, True], ids=["flashinfer", "sk30"])
@pytest.mark.parametrize("mixto", [False, True], ids=["prefill", "mixto"])
def test_cada_paso_lee_sus_paginas(entero, mixto):
    import atencion_sintetica as S

    from vllm.idiotsavant import sk18_attn as A

    S.configurar(max_model_len=8192)
    esc = S.Escenario(ctx=[CTX] * 3, L=9)
    for b in range(3):
        esc.escribir(b, 0, CTX + esc.L)
    q = esc.query(CHUNK + (esc.L if mixto else 0))
    with S.variante(PREFILL_SK30=entero):
        limpia = {}
        for pedido in (1, 2):
            _olvidar_planes(A)
            limpia[pedido] = _paso(esc, pedido, mixto, q)[0]
        assert not torch.equal(limpia[1], limpia[2])
        _olvidar_planes(A)
        malas, direcciones = [], set()
        for i in range(PASOS):
            pedido = 1 + i % 2
            out, direccion = _paso(esc, pedido, mixto, q)
            direcciones.add(direccion)
            if not torch.equal(out, limpia[pedido]):
                malas.append(i)
    print(f"{len(direcciones)} direcciones de metadata en {PASOS} pasos")
    assert malas == []
