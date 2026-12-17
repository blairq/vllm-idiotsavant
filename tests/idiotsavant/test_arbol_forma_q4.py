# SPDX-License-Identifier: Apache-2.0
"""Forma del arbol reducido del Qwen4 elegida en la placa (``VLLM_Q4_ARBOL_FORMA``,
DECISIONES 81, etapa B): SK-101 (elegir), SK-102 (aplicar y contar), en la placa.

Que garantiza:

- SK-101, con puntajes, candidatos, borradores, ranuras y bases sinteticas: el
  alternativo de cada paso es el de ``arbol_runner_q4.alternativos``; los tramos de p1
  y de p2 / (1 - p1) son los de una referencia en Python (salvo a 1e-4 de un borde de
  tramo); la forma elegida vale lo mismo que la mejor de las 8 con
  ``arbol_q4.valor_forma`` y las mismas f y g (a 1e-5), y nunca tiene una hoja en
  cierre de grupo con la base del pedido; con la base en cada resto modulo 4; con f = 1
  sale la cadena.
- SK-102 (aplicar): ``padre``, ``salto``, ``retro`` e ``input_ids`` iguales a los que
  arma ``armar`` con ``arbol_q4.forma`` para cada forma, con varios pedidos y formas
  distintas; las filas de pedidos de un paso anterior que este no cubre vuelven a la
  cadena; con espejo la hoja lleva el token de la fila de la cadena de su profundidad.
  ``aceptar`` sobre lo aplicado da el recorrido de referencia.
- SK-102 (cuenta): los contadores de f, g, formas y hojas iguales a los de una
  referencia en Python sobre lo que devuelve ``aceptar``.
- Recalibracion con RESIDUO: la cola (pasos >= COLA, donde SK-101 ``medible`` lee el
  promedio de la fila) a la tasa conjunta de la posicion, heredada de la anterior sin
  muestras; con las tablas del engine del 17-12 vuelve la cadena entera, y un cambio
  de version no la mueve.
- Con RESIDUO, sin recalibrar (DECISIONES 88): la cola de ``E.F`` nace en
  ``F_COLA`` y la usan solo los lotes todo de sorteo; greedy, mezclado y sin RESIDUO,
  las tablas de siempre; dos instalaciones, la misma tabla.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_arbol_forma_q4.py --fondo
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_arbol_aceptar_q4 as ACE  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
T = 8
K = 7
TK = 8


def _mods():
    from vllm.idiotsavant import arbol_q4, arbol_runner_q4

    return arbol_q4, arbol_runner_q4


def _entradas(g, R, slots, codicioso=True, enmascarar=True):
    """Puntajes [R, K, TK] (filas del lote), candidatos [slots, K, TK] distintos por
    paso, borrador [R, K] (el de mayor puntaje o uno cualquiera) e idx [R]."""
    sc = torch.randn(R, K, TK, generator=g) * 3
    if enmascarar:
        sc[torch.rand(R, K, TK, generator=g) < 0.15] = float("-inf")
        sc[:, :, 0] = sc[:, :, 0].clamp_min(-20.0)  # al menos uno finito
    cand = torch.stack([torch.randperm(1000, generator=g)[:TK]
                        for _ in range(slots * K)]).view(slots, K, TK)
    idx = torch.randperm(slots, generator=g)[:R].int()
    if codicioso:
        j = sc.argmax(-1)
    else:
        j = torch.randint(0, TK, (R, K), generator=g)
    draft = cand[idx.long()].gather(-1, j[..., None]).squeeze(-1)
    return sc, cand, draft, idx


def _tramos_ref(sc, cand, draft, idx, NB, temp=None):
    """(b1, b2, p1, q) [R, K] en float64; p de softmax(puntaje / T) con la T > 0 de
    la ranura (``temp`` [slots]; None o 0: softmax(puntaje))."""
    R = sc.shape[0]
    b1 = torch.zeros(R, K, dtype=torch.int64)
    b2 = torch.zeros(R, K, dtype=torch.int64)
    p1s = torch.zeros(R, K, dtype=torch.float64)
    qs = torch.zeros(R, K, dtype=torch.float64)
    for r in range(R):
        for s in range(K):
            x = sc[r, s].double()
            t = 0.0 if temp is None else float(temp[int(idx[r])])
            p = torch.softmax(x / t if t > 0 else x, 0)
            c = cand[int(idx[r]), s]
            es = c == draft[r, s]
            p1 = float(p[es][0]) if es.any() else 0.0
            otros = torch.where(es, torch.tensor(float("-inf"), dtype=torch.float64), x)
            p2 = float(p[otros.argmax()]) if not torch.isinf(
                otros.max()) else 0.0
            q = min(1.0, p2 / (1 - p1)) if 1 - p1 > 0 else 0.0
            p1s[r, s], qs[r, s] = p1, q
            b1[r, s] = min(int(p1 * NB), NB - 1)
            b2[r, s] = min(int(q * NB), NB - 1)
    return b1, b2, p1s, qs


def _cierra(base, hojas):
    return any((base + j + 2) % 4 == 0 for j in hojas)


def _sk101(g, R, slots, bases, F, G, codicioso=True, temp=None):
    aq, ar = _mods()
    sc, cand, draft, idx = _entradas(g, R, slots, codicioso)
    if temp is None:
        temp = torch.zeros(slots)
    ncomp = torch.zeros(slots, dtype=torch.int32)
    ncomp[idx.long()] = torch.tensor(bases, dtype=torch.int32)
    tab = aq.tablas_formas(DEV)
    alt = torch.zeros(slots, K, dtype=torch.int64, device=DEV)
    forma = torch.full((slots,), -1, dtype=torch.int32, device=DEV)
    banda = torch.zeros(slots, 2 * K, dtype=torch.int32, device=DEV)
    ar.elegir_forma(sc.to(DEV).contiguous(), cand.to(DEV).contiguous(),
                    draft.to(DEV).contiguous(), idx.to(DEV), ncomp.to(DEV),
                    temp.float().to(DEV).contiguous(), F.to(DEV).contiguous(),
                    G.to(DEV).contiguous(), tab["hojas"], alt, forma, banda)
    torch.cuda.synchronize()
    return sc, cand, draft, idx, alt.cpu(), forma.cpu(), banda.cpu()


def _revisar_sk101(sc, cand, draft, idx, bases, F, G, alt, forma, banda, temp=None):
    aq, ar = _mods()
    NB = aq.NB
    R = sc.shape[0]
    sl = idx.long()
    # alternativos: los mismos que la funcion de torch del arbol a mano
    ref_alt = ar.alternativos(sc, cand[sl], draft)
    assert torch.equal(alt[sl], ref_alt)
    b1, b2, p1, q = _tramos_ref(sc, cand, draft, idx, NB, temp)
    kb1, kb2 = banda[sl, :K].long(), banda[sl, K:].long()
    borde1 = ((p1 * NB) - (p1 * NB).round()).abs() < 1e-4
    borde2 = ((q * NB) - (q * NB).round()).abs() < 1e-4
    assert ((kb1 == b1) | borde1).all()
    assert ((kb2 == b2) | borde2).all()
    for r in range(R):
        f = [float(F[s, kb1[r, s]]) for s in range(K)]
        gg = [float(G[s, kb2[r, s]]) for s in range(K)]
        valores = {i: aq.valor_forma(f, gg, h) for i, h in enumerate(aq.FORMAS)
                   if not _cierra(bases[r], h)}
        t = int(forma[sl[r]])
        assert t in valores, (r, bases[r], aq.FORMAS[t])
        assert valores[t] >= max(valores.values()) - 1e-5, (r, valores, t)
    return [int(forma[sl[r]]) for r in range(R)]


@pytest.mark.parametrize("con_temperatura", [False, True])
@pytest.mark.parametrize("codicioso", [True, False])
def test_sk101_igual_a_la_referencia(codicioso, con_temperatura):
    """Tablas al azar: alternativos, tramos y la forma de mayor valor permitida; con
    temperatura (T1 de DECISIONES 81), una T por ranura (0 en algunas) y p1/p2 de
    softmax(puntaje / T)."""
    aq, _ = _mods()
    g = torch.Generator().manual_seed(101)
    elegidas = set()
    for vuelta in range(6):
        R, slots = 12, 16
        bases = torch.randint(0, 4000, (R,), generator=g).tolist()
        F = torch.rand(K, aq.NB, generator=g)
        G = torch.rand(K, aq.NB, generator=g)
        temp = None
        if con_temperatura:
            temp = torch.rand(slots, generator=g) * 1.2 + 0.2
            temp[::4] = 0.0
        out = _sk101(g, R, slots, bases, F, G, codicioso, temp)
        elegidas.update(_revisar_sk101(*out[:4], bases, F, G, *out[4:], temp))
    assert len(elegidas) > 1  # se ejercita la eleccion, no siempre la cadena


def test_sk101_base_en_cada_resto():
    """Con f baja y g alta las hojas convienen: en cada resto de la base modulo 4 la
    forma elegida es la mejor de las permitidas y ninguna hoja cierra grupo."""
    aq, _ = _mods()
    g = torch.Generator().manual_seed(102)
    F = torch.full((K, aq.NB), 0.3)
    G = torch.full((K, aq.NB), 0.9)
    bases = [400, 401, 402, 403] * 3
    out = _sk101(g, len(bases), 16, bases, F, G)
    elegidas = _revisar_sk101(*out[:4], bases, F, G, *out[4:])
    for b, t in zip(bases, elegidas):
        assert not _cierra(b, aq.FORMAS[t])
        assert aq.FORMAS[t], (b, t)  # con estas tablas siempre conviene alguna hoja


def test_sk101_con_f_uno_sale_la_cadena():
    aq, _ = _mods()
    g = torch.Generator().manual_seed(103)
    F = torch.ones(K, aq.NB)
    G = torch.ones(K, aq.NB)
    bases = list(range(8))
    out = _sk101(g, len(bases), 8, bases, F, G)
    sl = out[3].long()
    assert out[5][sl].tolist() == [0] * len(bases)


def _aplicar(formas, P=0, espejo=False, seed=104):
    aq, ar = _mods()
    g = torch.Generator().manual_seed(seed)
    R = len(formas)
    slots = R + 3
    idx = torch.randperm(slots, generator=g)[:R].int()
    forma = torch.zeros(slots, dtype=torch.int32)
    forma[idx.long()] = torch.tensor(formas, dtype=torch.int32)
    alt = torch.randint(5000, 6000, (slots, K), generator=g)
    n = max(R, P)
    padre = torch.full((n, T), 77, dtype=torch.int32)
    salto = torch.full((n * T,), 77, dtype=torch.int32)
    retro = torch.full((n * T,), 77, dtype=torch.int64)
    ids = torch.randint(0, 5000, (n * T,), generator=g).int()
    d = {k: v.to(DEV) for k, v in dict(forma=forma, idx=idx, alt=alt, padre=padre,
                                         salto=salto, retro=retro, ids=ids).items()}
    ar.aplicar_forma(d["forma"], d["idx"], R, P, aq.tablas_formas(DEV), d["alt"],
                     espejo, d["padre"], d["salto"], d["retro"], d["ids"])
    torch.cuda.synchronize()
    return idx, alt, ids, {k: v.cpu() for k, v in d.items()}


@pytest.mark.parametrize("espejo", [False, True])
def test_sk102_igual_a_armar(espejo):
    """Cada forma en un pedido distinto (8 pedidos, ranuras desordenadas): lo mismo
    que ``armar`` con ``arbol_q4.forma`` y una base que no cierra con ninguna hoja."""
    aq, _ = _mods()
    formas = list(range(len(aq.FORMAS)))
    idx, alt, ids0, out = _aplicar(formas, espejo=espejo)
    for r, t in enumerate(formas):
        h = aq.FORMAS[t]
        b = next(b for b in range(4) if not _cierra(b, h))
        pr = aq.forma(b, list(h))
        assert pr == aq.padres_forma(h)
        prof = aq.profundidades(pr)
        f = list(range(T))
        assert out["padre"][r].tolist() == pr
        assert out["salto"][r * T:(r + 1) * T].tolist() == [f[i] - pr[i] for i in f]
        assert out["retro"][r * T:(r + 1) * T].tolist() == [f[i] - prof[i] for i in f]
        for i in f:
            esperado = int(ids0[r * T + i])
            if i - prof[i] > 0:
                esperado = (int(ids0[r * T + pr[i] + 1]) if espejo
                            else int(alt[int(idx[r]), pr[i]]))
            assert int(out["ids"][r * T + i]) == esperado, (r, t, i)


def test_sk102_pedidos_sobrantes_a_la_cadena():
    """R = 2 pedidos con hojas y P = 5 del paso anterior: los pedidos 2..4 quedan en
    la cadena y sus input_ids no cambian; con R = 0 todos a la cadena."""
    aq, _ = _mods()
    for R in (2, 0):
        idx, alt, ids0, out = _aplicar([5, 7][:R], P=5)
        cad = list(range(-1, T - 1))
        for r in range(R, 5):
            assert out["padre"][r].tolist() == cad
            assert out["salto"][r * T:(r + 1) * T].tolist() == [1] * T
            assert out["retro"][r * T:(r + 1) * T].tolist() == [0] * T
        assert torch.equal(out["ids"][R * T:], ids0[R * T:])


def _cuenta_ref(formas, bandas, num, hay, d, NB, S):
    aq, _ = _mods()
    KN = K * NB
    c = [0] * (4 * KN + 2 * S + 3)
    for r, t in enumerate(formas):
        h = aq.FORMAS[t]
        nh = len(h)
        k = num[r] - 1 - int(hay[r])
        for i in range(1, K - nh + 1):
            if i > k + 1:
                break
            c[(i - 1) * NB + bandas[r][i - 1]] += 1
            if i <= k:
                c[KN + (i - 1) * NB + bandas[r][i - 1]] += 1
        for j in h:
            c[4 * KN + 2 * S] += 1
            if j == k:
                c[2 * KN + j * NB + bandas[r][K + j]] += 1
                c[4 * KN + 2 * S + 1] += 1
                if hay[r] and d[r] - 1 == j:
                    c[3 * KN + j * NB + bandas[r][K + j]] += 1
                    c[4 * KN + 2 * S + 2] += 1
        c[4 * KN + 2 * t] += 1
        c[4 * KN + 2 * t + 1] += num[r]
    return c


def _objetivos(g, tok, padre):
    """Objetivo de cada fila p: el token de un hijo de p (la cadena el 60 %, una hoja
    el resto) con probabilidad 0,75; si no, un token que ninguna fila tiene."""
    R = tok.shape[0]
    obj = torch.full((R, T), 99999, dtype=torch.int64)
    u = torch.rand(R, T, 2, generator=g)
    for r in range(R):
        for p in range(T):
            hijos = [f for f in range(1, T) if int(padre[r, f]) == p]
            if not hijos or u[r, p, 0] >= 0.75:
                continue
            cad = [f for f in hijos if f == p + 1]
            hojas = [f for f in hijos if f != p + 1]
            f = cad[0] if cad and (not hojas or u[r, p, 1] < 0.6) else hojas[0]
            obj[r, p] = tok[r, f]
    return obj


def test_sk102_aceptar_y_cuenta():
    """Formas aplicadas por SK-102 con tokens al azar: ``aceptar`` sobre ``padre`` de
    la placa da el recorrido de referencia, y la cuenta de SK-102 la de Python."""
    aq, ar = _mods()
    NB, S = aq.NB, len(aq.FORMAS)
    g = torch.Generator().manual_seed(105)
    cnt = torch.zeros(4 * K * NB + 2 * S + 3, dtype=torch.int64, device=DEV)
    ref = [0] * cnt.shape[0]
    for vuelta in range(10):
        formas = torch.randint(0, S, (24,), generator=g).tolist()
        idx, alt, ids0, out = _aplicar(formas, seed=200 + vuelta)
        R = len(formas)
        padre = out["padre"][:R]
        tok = out["ids"][:R * T].view(R, T).long()
        obj = _objetivos(g, tok, padre)
        s, n, (hay, L, d), _ = ar.aceptar(tok.to(DEV).int(), obj.to(DEV),
                                         padre.to(DEV))
        s, n = s.cpu(), n.cpu()
        for r in range(R):
            sal, _, _ = ACE._recorrido(tok[r].tolist(), obj[r].tolist(),
                                       padre[r].tolist())
            assert int(n[r]) == len(sal) and s[r, :len(sal)].tolist() == sal
        slots = idx.shape[0] + 3
        bandas = torch.randint(0, NB, (slots, 2 * K), generator=g).int()
        forma = torch.zeros(slots, dtype=torch.int32)
        forma[idx.long()] = torch.tensor(formas, dtype=torch.int32)
        ar.contar_forma(forma.to(DEV), idx.to(DEV), bandas.to(DEV),
                        aq.tablas_formas(DEV)["hojas"], n.to(DEV).int(), hay,
                        d, K, NB, cnt)
        sub = _cuenta_ref(formas, [bandas[int(i)].tolist() for i in idx],
                          n.tolist(), hay.cpu().tolist(), d.cpu().tolist(), NB, S)
        ref = [a + b for a, b in zip(ref, sub)]
    torch.cuda.synchronize()
    assert cnt.cpu().tolist() == ref
    assert ref[4 * K * NB + 2 * S + 2] > 0  # alguna hoja aceptada


def test_valor_forma_cadena():
    """La referencia de valor: la cadena con f constante es la suma geometrica."""
    aq, _ = _mods()
    f = [0.5] * K
    assert math.isclose(aq.valor_forma(f, [0.0] * K, ()),
                        sum(0.5 ** i for i in range(1, K + 1)))


def test_recalibrar_reinicia_con_otra_version_y_conserva_la_tabla(monkeypatch):
    """``RECALIBRAR``: las tablas salen de los contadores de los pasos de sorteo
    (``E.cnt_cal``) en los tramos con al menos ``MIN_MUESTRAS``; con otra version de
    la capa los contadores vuelven a cero y cada tramo conserva su valor vigente (no
    el inicial) hasta juntar muestras de la version nueva. La primera version vista no
    reinicia, la misma version tampoco."""
    aq, ar = _mods()
    NB = aq.NB
    centro = (torch.arange(NB, dtype=torch.float32, device=DEV) + 0.5) / NB
    F0 = centro.repeat(K, 1).contiguous()
    m = 4 * K * NB + 2 * len(aq.FORMAS) + 3
    for campo, valor in (("F0", F0), ("G0", F0.clone()), ("F", F0.clone()),
                         ("G", F0.clone()), ("version_cal", None), ("reinicios", 0),
                         ("recalibradas", 0),
                         ("cnt_cal", torch.zeros(m, dtype=torch.int64, device=DEV))):
        monkeypatch.setattr(ar.E, campo, valor)
    pf, af, pg, ag, _, _ = ar._vistas(ar.E.cnt_cal, K)
    b1, b2, MIN = 17, 12, ar.MIN_MUESTRAS
    assert not ar.reiniciar_si_cambio(0)  # la primera: sin reiniciar
    pf[0, b1], af[0, b1] = MIN + 8, (MIN + 8) // 4
    pf[0, b2], af[0, b2] = MIN - 1, 0  # pocas: queda la vigente
    pg[2, 3], ag[2, 3] = MIN, MIN // 2
    ar._recalibrar()
    F, G = ar.E.F.cpu(), ar.E.G.cpu()
    assert math.isclose(float(F[0, b1]), 0.25, rel_tol=1e-6)
    assert float(F[0, b2]) == float(centro[b2])
    assert math.isclose(float(G[2, 3]), 0.5, rel_tol=1e-6)
    assert not ar.reiniciar_si_cambio(0)
    assert int(ar.E.cnt_cal.sum()) > 0
    assert ar.reiniciar_si_cambio(4)
    assert int(ar.E.cnt_cal.sum()) == 0 and ar.E.reinicios == 1
    pf[0, b2], af[0, b2] = MIN, MIN * 3 // 4
    ar._recalibrar()
    F, G = ar.E.F.cpu(), ar.E.G.cpu()
    assert math.isclose(float(F[0, b1]), 0.25, rel_tol=1e-6)  # la de antes
    assert math.isclose(float(F[0, b2]), 0.75, rel_tol=1e-6)
    assert math.isclose(float(G[2, 3]), 0.5, rel_tol=1e-6)
    sin_tocar = torch.ones_like(F, dtype=torch.bool)
    sin_tocar[0, b1] = sin_tocar[0, b2] = False
    assert torch.equal(F[sin_tocar], F0.cpu()[sin_tocar])
    assert ar.version_capa() is None  # sin capa en este proceso


def _sk101_medible(F, G, bases):
    """SK-101 con la regla ``medible`` (T > 0 en todas las ranuras): las formas."""
    aq, ar = _mods()
    g = torch.Generator().manual_seed(105)
    R = len(bases)
    sc, cand, draft, idx = _entradas(g, R, R, codicioso=False)
    ncomp = torch.zeros(R, dtype=torch.int32)
    ncomp[idx.long()] = torch.tensor(bases, dtype=torch.int32)
    tab = aq.tablas_formas(DEV)
    alt = torch.zeros(R, K, dtype=torch.int64, device=DEV)
    forma = torch.full((R,), -1, dtype=torch.int32, device=DEV)
    banda = torch.zeros(R, 2 * K, dtype=torch.int32, device=DEV)
    ar.elegir_forma(sc.to(DEV).contiguous(), cand.to(DEV).contiguous(),
                    draft.to(DEV).contiguous(), idx.to(DEV), ncomp.to(DEV),
                    torch.full((R,), 0.7, device=DEV), F.contiguous(),
                    G.contiguous(), tab["hojas"], alt, forma, banda, medible=True)
    torch.cuda.synchronize()
    return forma.cpu()[idx.long()].tolist()


def test_recalibrar_cola_conjunta_con_residuo(monkeypatch):
    """RESIDUO: SK-101 lee en los pasos >= COLA el promedio simple de la fila de F,
    asi que ``_recalibrar`` pone cada fila de la cola entera a la tasa conjunta de la
    posicion; con menos de MIN_MUESTRAS hereda la de la posicion anterior. Caso del
    engine del 17-12 (tablas vigentes de la v4): f 0,72/0,756/0,792/0,854 en los
    pasos 0..3, g 0,307, la cola medida a 0,8 en 4 y 5 y la posicion 6 sin muestras.
    Con la cola en el promedio de los centros (0,5) SK-101 nunca elige la cadena
    entera; con la cola conjunta la elige siempre (0,19 contra 0,09 de la mejor
    hoja). Con otra version (contadores en cero) las tablas y la forma no cambian.
    ``E.G`` y ``E.F0`` no se tocan; sin RESIDUO, la cola queda por tramo."""
    aq, ar = _mods()
    NB, MIN, C = aq.NB, ar.MIN_MUESTRAS, ar.COLA
    centro = (torch.arange(NB, dtype=torch.float32, device=DEV) + 0.5) / NB
    F0 = centro.repeat(K, 1).contiguous()
    # la cola en los centros (0,5 de promedio), puesta a mano: el arranque con
    # RESIDUO (``F_COLA``) es ``test_cola_de_arranque_con_residuo``
    F = F0.clone()
    for s, v in enumerate((0.72, 0.756, 0.792, 0.854)):
        F[s] = v
    G = torch.full((K, NB), 0.307, device=DEV)
    m = 4 * K * NB + 2 * len(aq.FORMAS) + 3
    for campo, valor in (("F0", F0), ("G0", F0.clone()), ("F", F), ("G", G),
                         ("version_cal", None), ("reinicios", 0), ("recalibradas", 0),
                         ("cnt_cal", torch.zeros(m, dtype=torch.int64, device=DEV))):
        monkeypatch.setattr(ar.E, campo, valor)
    bases = [400, 401, 402, 403] * 4
    antes = _sk101_medible(ar.E.F, ar.E.G, bases)
    assert 0 not in antes, antes  # la cola en 0,5: siempre alguna hoja
    pf, af, _, _, _, _ = ar._vistas(ar.E.cnt_cal, K)
    # repartidas en tramos con menos de MIN cada uno: solo la conjunta las junta
    for s in (C, C + 1):
        pf[s, :10], af[s, :10] = 20, 16
    pf[C + 2, 3], af[C + 2, 3] = MIN - 1, 0  # pocas en la ultima: hereda
    G_antes, F0_antes = ar.E.G.clone(), ar.E.F0.clone()
    monkeypatch.setattr(ar, "RESIDUO", False)
    ar._recalibrar()
    assert torch.equal(ar.E.F[C:].cpu(), F0[C:].cpu())  # sin RESIDUO: por tramo
    monkeypatch.setattr(ar, "RESIDUO", True)
    assert not ar.reiniciar_si_cambio(0)
    ar._recalibrar()
    Fc = ar.E.F.cpu()
    for s in range(C, K):
        assert torch.allclose(Fc[s], torch.full((NB,), 0.8)), (s, Fc[s])
    assert torch.equal(Fc[:C], F[:C].cpu())
    assert torch.equal(ar.E.G, G_antes) and torch.equal(ar.E.F0, F0_antes)
    despues = _sk101_medible(ar.E.F, ar.E.G, bases)
    assert despues == [0] * len(bases), despues
    # otra version: contadores en cero, la tabla y la forma quedan
    assert ar.reiniciar_si_cambio(4) and int(ar.E.cnt_cal.sum()) == 0
    ar._recalibrar()
    assert torch.equal(ar.E.F.cpu(), Fc)
    assert _sk101_medible(ar.E.F, ar.E.G, bases) == despues
    # la ultima posicion vuelve a juntar muestras: toma su propia tasa
    pf[C + 2, 0], af[C + 2, 0] = MIN, MIN // 2
    ar._recalibrar()
    assert torch.allclose(ar.E.F[C + 2].cpu(), torch.full((NB,), 0.5))


_CAMPOS_FORMA = ("forma", "banda", "tab", "F0", "G0", "F", "G", "cnt_forma",
                 "cnt_cal", "h_cal", "h_FG", "h_forma", "todo_sorteo")


def _preparar(ar, monkeypatch, residuo, recalibrar=False):
    """``_preparar_forma`` con RESIDUO / RECALIBRAR dados (sin la hoja unica); el
    estado de ``E`` vuelve a lo de antes al terminar la prueba."""
    for campo in _CAMPOS_FORMA:
        monkeypatch.setattr(ar.E, campo, getattr(ar.E, campo, None), raising=False)
    monkeypatch.setattr(ar, "RESIDUO", residuo)
    monkeypatch.setattr(ar, "RECALIBRAR", recalibrar)
    monkeypatch.setattr(ar, "HOJA_UNICA", False)
    ar._preparar_forma(None, 4, K, torch.device(DEV))


def test_cola_de_arranque_con_residuo(monkeypatch):
    """DECISIONES 88: con RESIDUO, ``E.F`` (lotes de sorteo) nace con la cola (pasos
    >= COLA) en ``F_COLA`` y SK-101 la usa en un lote todo de sorteo aunque no se
    recalibre; ``E.F0``/``E.G0`` y ``E.G`` quedan en los centros.
    (a) Con las tablas de la manana en los pasos 0..3 (0,72/0,756/0,792/0,854, g
    0,307), a T = 0,7: con la cola de los centros nunca sale la cadena entera, con
    la de arranque sale siempre.
    (b) Lote con algun greedy (``todo_sorteo`` falso): las tablas son ``E.F0``/
    ``E.G0`` (el mismo tensor) y la forma, bit a bit la de pasarlas.
    (c) Sin RESIDUO: ``E.F`` = ``E.F0`` y, sin RECALIBRAR, un lote de sorteo tambien
    usa ``E.F0``/``E.G0``.
    (d) Dos instalaciones seguidas dan la misma tabla."""
    aq, ar = _mods()
    NB, C = aq.NB, ar.COLA
    _preparar(ar, monkeypatch, residuo=True)
    F1 = ar.E.F.clone()
    # armado como en el modulo: en la placa (la division de la placa puede diferir
    # en el ultimo bit de la de la CPU)
    centro = (torch.arange(NB, dtype=torch.float32, device=DEV) + 0.5) / NB
    assert torch.equal(ar.E.F0, centro.repeat(K, 1))
    assert torch.equal(ar.E.G.cpu(), ar.E.G0.cpu())
    assert torch.equal(ar.E.F[:C].cpu(), ar.E.F0[:C].cpu())
    for s in range(C, K):
        v = ar.F_COLA[min(s - C, len(ar.F_COLA) - 1)]
        assert torch.equal(ar.E.F[s].cpu(), torch.full((NB,), v)), s
    # (a)
    monkeypatch.setattr(ar.E, "todo_sorteo", True)
    F, G = ar._tablas_del_lote()
    assert F is ar.E.F and G is ar.E.G
    manana = F.clone()
    for s, v in enumerate((0.72, 0.756, 0.792, 0.854)):
        manana[s] = v
    G = torch.full((K, NB), 0.307, device=DEV)
    bases = [400, 401, 402, 403] * 4
    con_centros = manana.clone()
    con_centros[C:] = ar.E.F0[C:]
    assert 0 not in _sk101_medible(con_centros, G, bases)
    assert _sk101_medible(manana, G, bases) == [0] * len(bases)
    # (b)
    monkeypatch.setattr(ar.E, "todo_sorteo", False)
    F, G = ar._tablas_del_lote()
    assert F is ar.E.F0 and G is ar.E.G0
    g = torch.Generator().manual_seed(106)
    temp = torch.rand(16, generator=g) * 1.2 + 0.2
    temp[::3] = 0.0  # lote mezclado; y uno todo greedy
    for t in (temp, torch.zeros(16)):
        a = _sk101(torch.Generator().manual_seed(107), 12, 16, bases[:12], F, G,
                   False, t)
        b = _sk101(torch.Generator().manual_seed(107), 12, 16, bases[:12],
                   ar.E.F0.clone(), ar.E.G0.clone(), False, t)
        for x, y in zip(a[4:], b[4:]):
            assert torch.equal(x, y)
    # (c)
    _preparar(ar, monkeypatch, residuo=False)
    assert torch.equal(ar.E.F.cpu(), ar.E.F0.cpu())
    monkeypatch.setattr(ar.E, "todo_sorteo", True)
    F, G = ar._tablas_del_lote()
    assert F is ar.E.F0 and G is ar.E.G0
    # (d)
    _preparar(ar, monkeypatch, residuo=True)
    assert torch.equal(ar.E.F, F1)
    _preparar(ar, monkeypatch, residuo=True)
    assert torch.equal(ar.E.F, F1)
