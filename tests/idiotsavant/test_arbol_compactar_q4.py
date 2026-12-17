# SPDX-License-Identifier: Apache-2.0
"""Compactacion del arbol reducido del Qwen4 al aceptar una hoja
(``arbol_runner_q4.copiar_kv8`` y ``copiar_ranuras``), en la placa.

Arbol de las pruebas de QSA (cadena 0..5, hojas 6 y 7 colgadas de 2 y 4, posicion =
base + profundidad). Para cada hoja aceptada (fila L, profundidad d), despues de
copiar la ranura de su fila a la de su profundidad, el estado que lee el paso
siguiente queda bit a bit como si el paso hubiera sido la cadena de su camino:

- KV int8 de la atencion (sk47 escribe cada fila en la ranura de su fila; por token
  K, V y dos escalas en tres zonas de la pagina, ``copiar_kv8``): los bytes de cada
  posicion 0..base + d (contexto y camino) iguales, y las paginas que el paso no toca;
- anillo de claves crudas de QSA del preindexador fusionado (con los metadatos de la
  opcion: la hoja escribe en la ranura de su fila): las posiciones base - 3..base + d
  iguales, y la cache comprimida igual en los grupos que cierran hasta base + d.

El GDN (``camino``, ``test_sk97``) y la conv de la PLE (``ventana``,
``test_sk98``) ya tienen su prueba del paso siguiente; ``pendientes`` arma esos
buffers (``test_arbol_aceptar_q4``).

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_arbol_compactar_q4.py --fondo
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_qsa_arbol_atencion_q4 as A  # noqa: E402
import test_qsa_arbol_int8_q4 as I8  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
BASE = A.BASE
REDUCIDO = A.REDUCIDO
HOJAS = (6, 7)
BS = I8.BS8
espacio = A.espacio  # fixture


def _prof():
    from vllm.idiotsavant import arbol_q4

    return arbol_q4.profundidades(REDUCIDO)


def test_kv_int8_hoja_compactada_igual_a_su_camino(espacio):
    from vllm.idiotsavant import arbol_runner_q4 as ar

    m = I8.Mundo8(torch.Generator().manual_seed(84))
    K8 = m.K8
    ranuras = m._ranuras(range(BASE + 8))
    rk, rv, rq = m.relleno8

    def escribir(k, v, q):
        kv = m.kv.clone()
        K8.escribir(q, k, v, ranuras[BASE:], kv, m.ek, m.esp, m.m64)
        return kv

    arbol = escribir(m.kf8, m.vf8, m.q8)
    prof = _prof()
    for L in HOJAS:
        d = prof[L]
        cam = A._camino(REDUCIDO, L)
        kv = arbol.clone()
        ar.copiar_kv8(kv, ranuras[BASE + L:BASE + L + 1],
                      ranuras[BASE + d:BASE + d + 1])
        n = len(cam)
        cadena = escribir(torch.cat([m.kf8[cam], rk[n:]]),
                          torch.cat([m.vf8[cam], rv[n:]]),
                          torch.cat([m.q8[cam], rq[n:]]))
        torch.cuda.synchronize()
        def token(c, p):  # los 516 B del token de la posicion p, en su pagina
            s = ranuras[p:p + 1]
            return ar.pagina_kv8(c)[s // BS, ar.columnas_kv8(BS, s % BS)[0]]

        # las paginas enteras de todo bloque que no toca el paso, y token por token
        # las posiciones 0..base + d (los bloques del paso tienen tambien las filas
        # rechazadas, distintas en el arbol y en la cadena)
        for p in range(BASE + d + 1):
            assert torch.equal(token(kv, p), token(cadena, p)), (L, p)
        assert not torch.equal(token(arbol, BASE + d), token(cadena, BASE + d))
        paso = {int(s) // BS for s in ranuras[BASE:]}
        otros = [b for b in range(kv.shape[0]) if b not in paso]
        assert torch.equal(ar.pagina_kv8(kv)[otros], ar.pagina_kv8(cadena)[otros])


def test_anillo_hoja_compactada_igual_a_su_camino(monkeypatch):
    from vllm.idiotsavant import arbol_q4
    from vllm.idiotsavant import arbol_runner_q4 as ar
    from vllm.models.qwen4_exp.common.qsa_cache import circular_qsa_slot_mapping

    monkeypatch.setattr(arbol_q4, "ACTIVO", True)
    monkeypatch.setattr(arbol_q4, "_placas", {})
    arbol_q4.reservar(1, torch.device(DEV), 64)
    pre = I8.Pre(torch.Generator().manual_seed(85))
    prof = _prof()
    _, anillo, comp = pre.correr(pre.filas, 8, [f - prof[f] for f in range(8)])
    t2r = torch.zeros(8, dtype=torch.int32, device=DEV)
    qsl = torch.tensor([0, 8], dtype=torch.int32, device=DEV)
    s = circular_qsa_slot_mapping(
        pre.tabla_anillo, t2r,
        torch.arange(BASE, BASE + 8, dtype=torch.int64, device=DEV), I8.ANILLO, qsl)
    for L in HOJAS:
        d = prof[L]
        cam = A._camino(REDUCIDO, L)
        an = anillo.clone()
        ar.copiar_ranuras(an, s[L:L + 1], s[d:d + 1])
        filas = torch.cat([pre.filas[cam], pre.relleno[len(cam):]])
        _, anc, compc = pre.correr(filas, 8)
        for p in range(BASE - 3, BASE + d + 1):
            i = p % I8.ANILLO
            assert torch.equal(an[0, i].view(torch.int16),
                               anc[0, i].view(torch.int16)), (L, p)
        # grupos que cierran hasta base + d: misma cache comprimida
        for p in range(BASE, BASE + d + 1):
            if (p + 1) % I8.CR == 0:
                g = p // I8.CR
                bloque = int(pre.tabla_c[0, g // I8.COMP_PAGE])
                assert torch.equal(comp[bloque, g % I8.COMP_PAGE],
                                   compc[bloque, g % I8.COMP_PAGE]), (L, p)
