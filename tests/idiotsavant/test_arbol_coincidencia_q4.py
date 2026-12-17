# SPDX-License-Identifier: Apache-2.0
"""Aceptacion por coincidencia del arbol reducido del Qwen4 (diagnostico
``VLLM_Q4_ARBOL_COINCIDENCIA``, DECISIONES 81, etapa T1), en la placa.

Que garantiza:

- (a) Cadena: lo que emite ``aceptar_cadena`` con el sorteo de ``sorteo_modelo`` es lo
  que sortea el muestreo sin borrador (``gumbel_sample``, misma semilla y posicion),
  fila por fila y aunque el lote sea otro: el sorteo depende solo de los logits, la
  semilla del pedido y la posicion. Con pedidos de distinta cantidad de filas.
- (b) Clave: el sorteo de una fila del arbol con su posicion real (fila - retro) es el
  de la fila de la cadena de la misma profundidad con los mismos logits.
- (c) Penalidades por rama (``penal_arbol_q4``): cada fila del arbol queda igual, bit a
  bit, a lo que da ``penalties.apply_penalties`` de upstream sobre la cadena del camino
  de esa fila (repeticion, frecuencia y presencia; prompt y salida previa).
- (d) Arbol contra cadena: lo que emite ``aceptar`` (con hojas) es lo que emite la
  cadena por coincidencia armada con las filas del camino aceptado (logits, borrador
  y posiciones): mismo texto, incluido el bono tras una hoja.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_arbol_coincidencia_q4.py --fondo
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
T = 8
V = 1000


def _mods():
    from vllm.idiotsavant import arbol_q4, arbol_runner_q4

    return arbol_q4, arbol_runner_q4


def _sorteo(logits, slots, temp, seed, pos):
    _, ar = _mods()
    return ar.sorteo_modelo(logits.to(DEV).contiguous(), slots.to(DEV).contiguous(),
                            temp.to(DEV), seed.to(DEV), pos.to(DEV).contiguous()).cpu()


def _procesados(g, n, temp_filas):
    """Logits [n, V] ya con la temperatura (como los de ``apply_sampling_params``)."""
    x = torch.randn(n, V, generator=g) * 2
    t = temp_filas.clone()
    t[t == 0] = 1.0
    return (x / t[:, None]).float()


def _pedidos(g, slots_n=6):
    temp = torch.rand(slots_n, generator=g) + 0.3
    temp[0] = 0.0  # un pedido greedy
    seed = torch.randint(0, 2**31, (slots_n,), generator=g)
    return temp.float(), seed.long()


def test_cadena_igual_al_muestreo_sin_borrador():
    """(a)"""
    _, ar = _mods()
    g = torch.Generator().manual_seed(811)
    temp, seed = _pedidos(g)
    for vuelta in range(10):
        n = torch.randint(1, T + 1, (5,), generator=g)
        R = len(n)
        slot = torch.randperm(len(temp), generator=g)[:R]
        cu = torch.cat([torch.zeros(1, dtype=torch.long), n.cumsum(0)])
        base = torch.randint(0, 5000, (R,), generator=g)
        exp = torch.repeat_interleave(slot, n).int()
        pos = torch.cat([base[r] + torch.arange(int(n[r])) for r in range(R)])
        logits = _procesados(g, int(cu[-1]), temp[exp.long()])
        y = _sorteo(logits, exp, temp, seed, pos)
        # el mismo sorteo fila por fila, cada una sola en el lote
        for i in range(int(cu[-1])):
            yi = _sorteo(logits[i:i + 1], exp[i:i + 1], temp, seed, pos[i:i + 1])
            assert int(yi[0]) == int(y[i])
        # borrador: el sorteo hasta un corte al azar, despues otro token
        draft = torch.zeros(int(cu[-1]), dtype=torch.long)
        cortes = []
        for r in range(R):
            a, m = int(cu[r]), int(n[r])
            c = int(torch.randint(0, m, (1,), generator=g))
            cortes.append(c)
            for i in range(1, m):
                draft[a + i] = y[a + i - 1] if i <= c else (y[a + i - 1] + 1) % V
        sampled, num = ar.aceptar_cadena(draft.to(DEV), y.to(DEV), cu.to(DEV), T)
        sampled, num = sampled.cpu(), num.cpu()
        for r in range(R):
            a, c = int(cu[r]), cortes[r]
            assert int(num[r]) == c + 1
            assert sampled[r, :c + 1].tolist() == y[a:a + c + 1].tolist()


def test_clave_por_posicion_real():
    """(b)"""
    aq, _ = _mods()
    g = torch.Generator().manual_seed(812)
    temp, seed = _pedidos(g)
    tab = aq.tablas_formas("cpu")
    for t in range(len(aq.FORMAS)):
        retro = tab["retro"][t]
        base = int(torch.randint(0, 5000, (1,), generator=g))
        sl = torch.full((T,), 1 + t % (len(temp) - 1), dtype=torch.int32)
        logits = _procesados(g, T, temp[sl.long()])
        pos = base + torch.arange(T)
        y = _sorteo(logits, sl, temp, seed, pos - retro)
        prof = torch.arange(T) - retro
        for f in range(T):
            yc = _sorteo(logits[f:f + 1], sl[:1], temp, seed, (base + prof[f:f + 1]))
            assert int(yc[0]) == int(y[f]), (aq.FORMAS[t], f)


def _camino(padre, f):
    c = []
    while f > 0:
        c.append(f)
        f = int(padre[f])
    return c[::-1]


def test_penalidades_por_rama_igual_a_upstream():
    """(c)"""
    aq, _ = _mods()
    from vllm.idiotsavant import penal_arbol_q4
    from vllm.v1.worker.gpu.sample import penalties as pn

    g = torch.Generator().manual_seed(813)
    S = len(aq.FORMAS)
    slots = S + 2
    rep = (torch.rand(slots, generator=g) * 0.3 + 1.0).float()
    freq = (torch.rand(slots, generator=g) * 0.5).float()
    pres = (torch.rand(slots, generator=g) * 2.0).float()
    rep[0], freq[0], pres[0] = 1.0, 0.0, 0.0  # un pedido sin penalidades
    palabras = (V + 31) // 32
    pmask = torch.randint(-2**31, 2**31 - 1, (slots, palabras), generator=g,
                          dtype=torch.int64).to(torch.int32)
    pmask = pmask & torch.randint(-2**31, 2**31 - 1, (slots, palabras), generator=g,
                                  dtype=torch.int64).to(torch.int32)
    cuentas = torch.randint(0, 3, (slots, V), generator=g, dtype=torch.int32)
    cuentas[torch.rand(slots, V, generator=g) < 0.8] = 0
    tab = aq.tablas_formas("cpu")
    R = S
    padre = tab["padre"].clone()  # pedido r con la forma r
    slot = torch.randperm(slots, generator=g)[:R]
    slot[0] = 0
    exp = torch.repeat_interleave(slot, T).int()
    tok = torch.randint(0, 40, (R * T,), generator=g)  # tokens repetidos a proposito
    logits = torch.randn(R * T, V, generator=g) * 3
    pena = [x.to(DEV) for x in (rep, freq, pres, pmask, cuentas)]
    arbol = logits.clone().to(DEV)
    penal_arbol_q4.penalidades_arbol(arbol, exp.to(DEV), tok.to(DEV),
                                     padre.to(DEV).contiguous(), T, *pena)
    arbol = arbol.cpu()
    for r in range(R):
        for f in range(T):
            cam = _camino(padre[r], f)
            k = len(cam)
            ids = torch.cat([tok[r * T:r * T + 1], tok[[r * T + c for c in cam]]])
            lg = logits[r * T + f].repeat(k + 1, 1).to(DEV)
            pn.apply_penalties(lg, torch.full((k + 1,), int(slot[r]), dtype=torch.int32,
                                              device=DEV), ids.to(DEV),
                               torch.arange(k + 1, device=DEV), *pena)
            assert torch.equal(arbol[r * T + f], lg[k].cpu()), (r, f, cam)


def test_arbol_igual_a_la_cadena_del_camino():
    """(d)"""
    aq, ar = _mods()
    g = torch.Generator().manual_seed(814)
    temp, seed = _pedidos(g)
    tab = aq.tablas_formas("cpu")
    S = len(aq.FORMAS)
    hojas_aceptadas = 0
    for vuelta in range(12):
        R = S
        padre = tab["padre"].clone()
        retro = tab["retro"].reshape(-1)
        slot = torch.randint(0, len(temp), (R,), generator=g)
        exp = torch.repeat_interleave(slot, T).int()
        base = torch.randint(0, 5000, (R,), generator=g)
        pos = (base[:, None] + torch.arange(T)).reshape(-1)
        logits = _procesados(g, R * T, temp[exp.long()])
        y = _sorteo(logits, exp, temp, seed, pos - retro).view(R, T)
        tok = torch.randint(0, V, (R, T), generator=g)
        for r in range(R):  # cada nodo y hoja coincide con su padre con prob. 1/2
            for f in range(1, T):
                if float(torch.rand(1, generator=g)) < 0.5:
                    tok[r, f] = y[r, int(padre[r, f])]
        sampled, num, (hay, L, d), _ = ar.aceptar(tok.to(DEV), y.to(DEV),
                                                  padre.to(DEV))
        sampled, num, hay = sampled.cpu(), num.cpu(), hay.cpu()
        hojas_aceptadas += int(hay.sum())
        for r in range(R):
            n = int(num[r])
            # la cadena del camino aceptado: filas raiz..ultima aceptada
            fin = int(L[r]) if bool(hay[r]) else n - 1
            cam = [0] + _camino(padre[r], fin)
            assert len(cam) == n
            filas = [r * T + c for c in cam]
            cu = torch.tensor([0, n])
            draft = torch.cat([tok[r, :1], tok[r, cam[1:]]])
            pc = base[r] + torch.arange(n)
            yc = _sorteo(logits[filas], exp[filas], temp, seed, pc)
            sc, nc = ar.aceptar_cadena(draft.to(DEV), yc.to(DEV), cu.to(DEV), T)
            assert int(nc[0]) == n
            assert sc[0, :n].cpu().tolist() == sampled[r, :n].tolist(), (r, cam)
    assert hojas_aceptadas > 0
