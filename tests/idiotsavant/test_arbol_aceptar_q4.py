# SPDX-License-Identifier: Apache-2.0
"""Aceptacion del arbol reducido del Qwen4 (``arbol_runner_q4``), en la placa.

Que garantiza:

- ``aceptar`` (recorrido greedy en la placa, sin sincronizar) da lo mismo que el
  recorrido escrito en Python (la cadena primero, despues las hojas del nodo donde se
  corto, en orden de fila; una hoja termina el paso y el bono sale de su fila), en
  formas de ``arbol_q4.forma`` con varias bases y listas de hojas;
- el bono tras una hoja aceptada: su token es el argmax de la fila de la hoja y su
  logprob (``filas_hoja``, el reemplazo de ``arbol_logprobs.filas_que_generaron`` en
  los pasos con hojas) el de esa fila;
- con la forma de la cadena, lo mismo que ``rejection_sample`` de upstream en greedy
  (con logits del borrador y verificacion por bloque, como se sirve): los aceptados,
  el bono y la cantidad;
- ``pendientes`` (lo que lee el paso siguiente): ``camino`` = el camino de la hoja
  sin la raiz (el de ``test_sk97``) y ``ventana`` = ``sk59_emu.ventana_siguiente``
  del camino, relativa a nacc - 1 = d;
- ``alternativos``: el candidato de mayor puntaje que no es el elegido.
- una hoja cuya posicion REAL (la base de la placa, no la de la CPU con la que se
  eligio la forma) cierra un grupo de QSA no se acepta (DECISIONES 81).

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_arbol_aceptar_q4.py --fondo
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk59_gpu as g59  # noqa: E402
import test_sk71_emu as b71  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
T = 8
V = 64


def _recorrido(tok, obj, padre):
    """(salida, fila final, profundidad final): la referencia en Python."""
    cur, prof, salida = 0, 0, []
    while True:
        hijos = [j for j in range(1, T) if padre[j] == cur]
        sig = next((j for j in hijos if tok[j] == obj[cur]), None)
        if sig is None:
            salida.append(obj[cur])
            return salida, cur, prof
        salida.append(tok[sig])
        cur, prof = sig, prof + 1


def _formas():
    from vllm.idiotsavant import arbol_q4

    for base in range(8):
        for hojas in ([], [0, 1], [1, 3], [0, 2, 4], [2], [0, 1, 2, 3, 4, 5]):
            yield arbol_q4.forma(base, hojas)


def test_aceptar_igual_al_recorrido():
    from vllm.idiotsavant import arbol_runner_q4 as ar

    g = torch.Generator().manual_seed(91)
    formas = list(_formas())
    for vuelta in range(20):
        R = len(formas)
        padre = torch.tensor(formas, dtype=torch.int32)
        obj = torch.randint(0, 4, (R, T), generator=g)
        tok = torch.randint(0, 4, (R, T), generator=g)
        # mas coincidencias: la mitad de las filas toma el objetivo de su padre
        planta = torch.rand(R, T, generator=g) < 0.5
        tok = torch.where(planta, obj.gather(1, padre.long().clamp_min(0)), tok)
        s, n, (hay, L, d), _ = ar.aceptar(tok.to(DEV).int(), obj.to(DEV),
                                       padre.to(DEV))
        s, n = s.cpu(), n.cpu()
        for r in range(R):
            sal, fin, prof = _recorrido(tok[r].tolist(), obj[r].tolist(), formas[r])
            assert int(n[r]) == len(sal), (vuelta, r, formas[r])
            assert s[r, :len(sal)].tolist() == sal, (vuelta, r, formas[r])
            hoja = fin - prof > 0
            assert bool(hay[r]) == hoja
            if hoja:
                assert int(L[r]) == fin and int(d[r]) == prof


@pytest.mark.parametrize("bloque", [True, False])
def test_cadena_igual_a_upstream_greedy(bloque):
    from vllm.idiotsavant import arbol_runner_q4 as ar
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    g = torch.Generator().manual_seed(92)
    R, K = 6, T - 1
    logits = torch.randn(R * T, V, generator=g).to(DEV)
    obj = logits.argmax(-1).view(R, T).cpu()
    tok = torch.randint(0, V, (R, T), generator=g)
    for r in range(R):  # el pedido r acepta r borradores y falla el siguiente
        for j in range(1, T):
            tok[r, j] = obj[r, j - 1] if j <= r else (obj[r, j - 1] + 1) % V
    idx = torch.arange(R, dtype=torch.int32, device=DEV)
    cu = torch.arange(R + 1, dtype=torch.int32, device=DEV) * T
    borr = torch.randn(R, K, V, generator=g).to(DEV)
    up, nup = rejection_sample(
        logits, borr, tok.flatten().to(DEV).int(), cu,
        torch.arange(R * T, dtype=torch.int64, device=DEV), idx,
        idx.repeat_interleave(T), torch.arange(T, dtype=torch.int32,
                                               device=DEV).repeat(R),
        torch.zeros(R, dtype=torch.float32, device=DEV),
        torch.zeros(R, dtype=torch.int64, device=DEV), K,
        use_block_verification=bloque)
    cadena = torch.arange(-1, T - 1, dtype=torch.int32).repeat(R, 1).to(DEV)
    s, n, (hay, _, _), _ = ar.aceptar(tok.to(DEV).int(), obj.to(DEV), cadena)
    assert torch.equal(n, nup.int()) and not hay.any()
    for r in range(R):
        m = int(n[r])
        assert m == r + 1
        assert torch.equal(s[r, :m], up[r, :m].long()), r


def test_hoja_en_cierre_real_no_se_acepta():
    """La forma se elige con la base de la CPU (con el planificador asincrono, la
    optimista); ``aceptar`` decide con la base real de la placa: una hoja que coincide
    colgada del ultimo nodo aceptado no se acepta si su posicion real (base +
    profundidad) cierra un grupo de QSA (la cadena sigue: el bono es el objetivo del
    nodo), y se cuenta como descartada; si no cierra, se acepta. Sin ``base``, lo de
    antes (se acepta)."""
    from vllm.idiotsavant import arbol_q4
    from vllm.idiotsavant import arbol_runner_q4 as ar

    vistos = set()
    for b_cpu in range(8):
        padre = arbol_q4.forma(b_cpu, [0, 1])
        hojas = [j for j in range(1, T) if padre[j] != j - 1]
        for b_real in range(8):
            for j in hojas:
                p = padre[j]
                obj = torch.arange(100, 100 + T).view(1, T)
                tok = torch.full((1, T), 999)
                tok[0, 1:p + 1] = obj[0, :p]   # la cadena acepta hasta el nodo p
                tok[0, j] = obj[0, p]          # y la hoja j coincide colgada de p
                args = (tok.to(DEV).int(), obj.to(DEV),
                        torch.tensor([padre], dtype=torch.int32, device=DEV))
                s, n, (hay, L, d), desc = ar.aceptar(
                    *args, base=torch.tensor([b_real], device=DEV))
                cierra = (b_real + p + 2) % arbol_q4.RATIO == 0
                vistos.add(cierra)
                assert bool(hay[0]) is not cierra, (b_cpu, b_real, j)
                assert int(desc) == int(cierra)
                if cierra:
                    assert int(n[0]) == p + 1 and int(s[0, p]) == int(obj[0, p])
                else:
                    assert int(L[0]) == j and int(d[0]) == p + 1
                    assert int(n[0]) == p + 2 and int(s[0, p]) == int(obj[0, p])
                sv, nv, (hv, _, _), dv = ar.aceptar(*args)
                assert bool(hv[0]) and int(dv) == 0
    assert vistos == {True, False}


@pytest.mark.parametrize("hoja", [6, 7])
def test_pendientes_igual_a_las_emulaciones(hoja):
    from vllm.idiotsavant import arbol_runner_q4 as ar

    reducido = [-1, 0, 1, 2, 3, 4, 2, 4]
    camino = b71._camino_hasta(reducido, hoja)
    d = len(camino) - 1
    hay = torch.tensor([True, False], device=DEV)
    L = torch.tensor([hoja, 0], device=DEV)
    dd = torch.tensor([d, 0], device=DEV)
    cam, ven = ar.pendientes(hay, L, dd)
    assert cam[0, :d].tolist() == camino[1:]
    assert cam[0, d:].tolist() == list(range(d + 1, T + 1))
    absoluta = g59.E.ventana_siguiente(camino)
    assert ven[0].tolist() == [c - d for c in absoluta]
    # sin hoja: la cadena (lo de siempre)
    assert cam[1].tolist() == list(range(1, T + 1))
    assert ven[1].tolist() == list(range(9))
    for m in range(1, T):  # una cadena de m aceptados: la ventana de upstream
        assert [c - (m - 1) for c in g59.E.ventana_siguiente(list(range(m)))] == \
            list(range(9))


def test_alternativos():
    from vllm.idiotsavant import arbol_runner_q4 as ar

    cand = torch.tensor([[[5, 7, 9], [1, 2, 3]], [[4, 4, 4], [8, 6, 2]]], device=DEV)
    punt = torch.tensor([[[3.0, 2.0, 1.0], [0.5, 2.5, 1.5]],
                         [[1.0, 1.0, 1.0], [-np.inf, 1.0, -np.inf]]], device=DEV)
    eleg = torch.tensor([[5, 2], [4, 6]], device=DEV)
    alt = ar.alternativos(punt, cand, eleg)
    # el mejor que no es el elegido; si no hay otro (todo el elegido o -inf), el
    # elegido
    assert alt.tolist() == [[7, 3], [4, 6]]


def test_bono_de_la_hoja_token_y_logprob():
    """Con una hoja aceptada en la fila L a profundidad d: el TOKEN del bono es el
    argmax de la fila L (no el de la fila d de la cadena), y su logprob, por
    ``filas_hoja`` + ``arbol_logprobs.a_su_fila`` + ``compute_topk_scores`` como en
    ``RejectionSampler._get_logprobs_tensors``, es el de la fila L; los demas tokens,
    el de su propia fila."""
    from vllm.idiotsavant import arbol_logprobs as alp
    from vllm.idiotsavant import arbol_runner_q4 as ar
    from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

    g = torch.Generator().manual_seed(93)
    formas = [f for f in _formas() if any(p != i - 1 for i, p in enumerate(f))]
    R = len(formas)
    padre = torch.tensor(formas, dtype=torch.int32)
    logits = torch.randn(R * T, V, generator=g)
    obj = logits.argmax(-1).view(R, T)
    tok = torch.randint(0, V, (R, T), generator=g)
    tok = torch.where(torch.rand(R, T, generator=g) < 0.7,
                      obj.gather(1, padre.long().clamp_min(0)), tok)
    logits = logits.to(DEV)
    s, n, res, _ = ar.aceptar(tok.to(DEV).int(), obj.to(DEV), padre.to(DEV))
    hay, L, d = (x.cpu() for x in res)
    assert int(hay.sum()) >= 5
    vistos = 0
    for r in range(R):
        if hay[r]:
            assert int(s[r, d[r]]) == int(obj[r, L[r]])
            vistos += int(obj[r, L[r]]) != int(obj[r, d[r]])
    assert vistos >= 3  # casos donde la fila de la cadena daria otro token
    destino, orden = ar.filas_hoja(res, n, R * T)
    plano = torch.zeros(R * T, dtype=torch.int64, device=DEV)
    for r in range(R):
        plano[r * T:r * T + int(n[r])] = s[r, :int(n[r])]
    out = compute_topk_scores(logits, 0, alp.a_su_fila(plano, destino))
    lp = out.logprobs[orden][:, 0].cpu()
    ref = torch.log_softmax(logits.float(), -1).cpu()
    for r in range(R):
        for i in range(int(n[r])):
            fila = r * T + (int(L[r]) if hay[r] and i == int(d[r]) else i)
            esperado = float(ref[fila, int(s[r, i])])
            assert abs(float(lp[r * T + i]) - esperado) < 1e-5, (r, i, formas[r])


def test_espejo_acepta_la_hoja_en_lugar_del_nodo():
    """``espejo`` (``--arbol-espejo``): cada hoja lleva el token del nodo de la cadena
    de su profundidad. Si ese nodo se acepta, se acepta la primera hoja (la del padre
    mas bajo) en su lugar: los mismos tokens que la cadena hasta su profundidad, el
    bono de la fila de la hoja y el paso termina ahi. ``sin_hojas``: la cadena."""
    from vllm.idiotsavant import arbol_runner_q4 as ar

    g = torch.Generator().manual_seed(94)
    formas = [f for f in _formas() if any(p != i - 1 for i, p in enumerate(f))]
    R = len(formas)
    padre = torch.tensor(formas, dtype=torch.int32)
    vistos = 0
    for _ in range(10):
        obj = torch.randint(0, 6, (R, T), generator=g)
        tok = torch.randint(0, 6, (R, T), generator=g)
        tok = torch.where(torch.rand(R, T, generator=g) < 0.8,
                          obj.gather(1, padre.long().clamp_min(0)), tok)
        for r in range(R):  # la hoja copia el token del nodo de su profundidad
            for j in range(T):
                if formas[r][j] != j - 1:
                    tok[r, j] = tok[r, formas[r][j] + 1]
        args = (tok.to(DEV).int(), obj.to(DEV), padre.to(DEV))
        s, n, (hay, L, d), _ = ar.aceptar(*args, espejo=True)
        sc, nc, (hc, _, _), _ = ar.aceptar(*args, sin_hojas=True)
        s, n, hay, L, d = s.cpu(), n.cpu(), hay.cpu(), L.cpu(), d.cpu()
        assert not hc.any()
        for r in range(R):
            f = formas[r]
            k = 0
            while k + 1 < T and f[k + 1] == k and tok[r, k + 1] == obj[r, k]:
                k += 1
            hojas = sorted((f[j], j) for j in range(T) if f[j] != j - 1 and f[j] < k)
            if not hojas:
                assert not hay[r] and int(n[r]) == int(nc[r]), (r, f)
                continue
            p, fila = hojas[0]
            vistos += 1
            assert hay[r] and int(L[r]) == fila and int(d[r]) == p + 1, (r, f)
            assert int(n[r]) == p + 2
            assert s[r, :p + 1].tolist() == tok[r, 1:p + 2].tolist()
            assert int(s[r, p + 1]) == int(obj[r, fila])
    assert vistos >= 20


def test_comparacion_del_espejo(monkeypatch):
    """Diagnostico de ``--arbol-espejo``: ``_bytes`` acepta 0-dim (argmax), tensores no
    contiguos y cualquier dtype; ``_espejo_logits`` cuenta un paso por rubro con
    diferencias entre la fila hoja y su nodo gemelo y guarda la primera."""
    from vllm.idiotsavant import arbol_runner_q4 as ar

    x = torch.randn(4, 6, device=DEV).bfloat16()
    for t in (torch.tensor(3, device=DEV), x[:, ::2], x.int().to(torch.int8),
              torch.randn(3, device=DEV).argmax()):
        assert ar._bytes(t).dtype == torch.uint8
    monkeypatch.setattr(ar, "_esp", {"pasos": 0, "visto": -1,
                                     "cuenta": dict.fromkeys(ar.RUBROS, 0),
                                     "marcado": set(), "primera": None})
    R = 3
    logits = torch.randn(R * T, V, device=DEV)
    logits[0 * T + 6] = logits[0 * T + 1]          # pedido 0: hoja igual a su nodo
    hay = torch.tensor([True, True, False], device=DEV)
    L = torch.tensor([6, 7, 0], device=DEV)
    d = torch.tensor([1, 2, 0], device=DEV)
    monkeypatch.setattr(ar.E, "pasos", 5)
    ar._espejo_logits(logits, (hay, L, d), R)
    assert ar._esp["pasos"] == 1
    assert ar._esp["cuenta"]["logits"] == 1     # solo el pedido 1 difiere
    assert ar._esp["primera"][:5] == ("logits", 5, 1, 7, 2)
    logits[1 * T + 7] = logits[1 * T + 2]
    monkeypatch.setattr(ar.E, "pasos", 6)
    ar._espejo_logits(logits, (hay, L, d), R)
    assert ar._esp["pasos"] == 2 and ar._esp["cuenta"]["logits"] == 1
    ar._espejo_linea()


def test_pares_de_huellas(monkeypatch):
    """``--diag-pares``: ``huellas_q4._contar_pares`` en la placa, con los pares del paso
    (``fijar_pares``: 6 contra 1 y 7 contra 2, o los de otra forma)
    y solo con la marca del paso; ``qsa_ids`` como conjunto descontando uno."""
    from vllm.idiotsavant import huellas_q4 as H

    dev = torch.device(DEV)
    flag = torch.zeros((), dtype=torch.int64, device=DEV)
    monkeypatch.setattr(H, "_pares_flag", {dev.index or 0: flag})
    idx = torch.zeros((H.NPARES, 2), dtype=torch.int64, device=DEV)
    monkeypatch.setattr(H, "_pares_idx", {dev.index or 0: idx})
    c_att = torch.zeros(2, dtype=torch.int64, device=DEV)
    c_ids = torch.zeros(2, dtype=torch.int64, device=DEV)
    monkeypatch.setattr(H, "_pares", {(dev.index or 0, "tronco.capa03.att"): c_att,
                                      (dev.index or 0, "tronco.capa03.qsa_ids"): c_ids})
    x = torch.randn(8, 2, 5, device=DEV).bfloat16()
    x[6] = x[1]
    x[7] = x[2]
    x[7, 1, 3] += 1
    ids = torch.arange(8 * 4, device=DEV, dtype=torch.int32).view(8, 4)
    ids[6] = ids[1].flip(0)
    ids[6, 0] = 999                      # la ranura propia: se descuenta
    ids[7] = ids[2]
    ids[7, :2] = torch.tensor([500, 501], device=DEV)  # dos fuera: cuenta 1
    H._contar_pares("tronco.capa03.att", x)          # sin la marca: nada
    assert c_att.tolist() == [0, 0]
    d0 = torch.device("cuda", 0)
    H.fijar_pares(d0, [(6, 1), (7, 2)])
    H._contar_pares("tronco.capa03.att", x)
    H._contar_pares("tronco.capa03.qsa_ids", ids)
    assert c_att.tolist() == [1, 1]
    assert c_ids.tolist() == [1, 1]
    # otra forma (una sola hoja, la del nodo 0, en la fila 7): solo ese par
    x[7] = x[1]
    H.fijar_pares(d0, [(7, 1)])
    H._contar_pares("tronco.capa03.att", x)
    assert c_att.tolist() == [1, 1]
    H.fijar_pares(d0, [])                            # paso sin hojas: no cuenta
    H._contar_pares("tronco.capa03.att", torch.randn(8, 3, device=DEV))
    assert c_att.tolist() == [1, 1]
