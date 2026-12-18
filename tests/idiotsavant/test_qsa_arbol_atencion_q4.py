# SPDX-License-Identifier: Apache-2.0
"""Atencion QSA de punta a punta con el arbol reducido del Qwen4 en la placa.

Que garantiza (seleccion por ``qsa_select_paged_tokens`` con la ranura propia, la de
``VLLM_Q4_ARBOL``, y ``qsa_sparse_paged_attention``; la KV y la cache comprimida
paginadas, al azar):

- cada nodo del arbol reducido (cadena 0..5, hojas 6 y 7 colgadas de 2 y 4; posicion =
  base + profundidad; la KV de cada fila en la ranura de su fila) da los mismos bits
  que la fila de su profundidad en una cadena de 8 filas que pasa por su camino (sus
  ancestros y el, mas relleno detras): las 8 filas en los dos lados, porque el reparto
  en tajadas de la atencion depende del numero de filas; bit a bit con la
  seleccion estable (SK-95), la de la candidata; con el top-k de siempre, que no es
  determinista, bit a bit si la cadena repite y si no el mismo conjunto de indices y
  la salida dentro de 2e-2;
- ``arbol_q4.ajustar_qsa`` (el paso que la opcion agrega al metadato de QSA): con el
  retro de la cadena (cero) no cambia nada; con hojas, en la comprimida posicion =
  base + profundidad y ranura -1 en las hojas; en el anillo posicion y ranura por
  fila, guardadas por grupo de capas; la ranura propia = base + fila;
- ``arbol_q4.forma``: ninguna hoja en una posicion que cierre un grupo de 4 y todas
  colgadas de la cadena.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_qsa_arbol_atencion_q4.py --fondo
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
RATIO, TOPK, PAG = 4, 2048, 16
BASE = 3001
REDUCIDO = [-1, 0, 1, 2, 3, 4, 2, 4]
QH, KVH, HD = 8, 2, 64  # atencion
IH, IHD = 4, 16  # indexador


def _camino(padre, f):
    c = [f]
    while padre[c[-1]] >= 0:
        c.append(padre[c[-1]])
    return c[::-1]


@pytest.fixture
def espacio():
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    init_workspace_manager(torch.device(0))
    yield
    reset_workspace_manager()


class Mundo:
    def __init__(self, g):
        n_kv = (BASE + 8) // PAG + 2
        n_c = (BASE + 8) // RATIO // PAG + 2

        def r(*s):
            return torch.randn(*s, generator=g).to(torch.bfloat16).to(DEV)

        self.k, self.v = r(n_kv, PAG, KVH, HD), r(n_kv, PAG, KVH, HD)
        self.tabla = torch.randperm(n_kv, generator=g).to(torch.int32)[None].to(DEV)
        self.comp = r(n_c, PAG, 1, IHD)
        self.tabla_c = torch.randperm(n_c, generator=g).to(torch.int32)[None].to(DEV)
        # lo de cada fila del paso: K y V, q de la atencion y q del indexador
        self.kf, self.vf = r(8, KVH, HD), r(8, KVH, HD)
        self.q, self.qi = r(8, QH, HD), r(8, IH, IHD)
        self.relleno = [r(8, KVH, HD), r(8, KVH, HD), r(8, QH, HD), r(8, IH, IHD)]

    def correr(self, filas_kv, qs, qis, posiciones, propio):
        """Escribe la KV del paso en las ranuras base + fila (copia de la cache) y
        corre seleccion + atencion de 8 filas."""
        from vllm.models.qwen4_exp.nvidia.ops import qsa

        k, v = self.k.clone(), self.v.clone()
        for f, (kf, vf) in enumerate(filas_kv):
            p = BASE + f
            b = int(self.tabla[0, p // PAG])
            k[b, p % PAG], v[b, p % PAG] = kf, vf
        req = torch.zeros(8, dtype=torch.int32, device=DEV)
        largos = torch.tensor([BASE + 8], dtype=torch.int32, device=DEV)
        pos = torch.tensor(posiciones, dtype=torch.int64, device=DEV)
        idx = qsa.qsa_select_paged_tokens(
            torch.stack(qis), self.comp, self.tabla_c, req, pos, largos, TOPK, RATIO,
            propio=None if propio is None else torch.tensor(
                propio, dtype=torch.int64, device=DEV))
        out = qsa.qsa_sparse_paged_attention(torch.stack(qs), k, v, idx, self.tabla,
                                             req)
        torch.cuda.synchronize()
        return out, idx


def _filas_del_camino(m, f):
    """Las 8 filas de la cadena que pasa por el camino de ``f`` (relleno detras)."""
    cam = _camino(REDUCIDO, f)
    rk, rv, rq, rqi = m.relleno
    kv = [(m.kf[x], m.vf[x]) for x in cam] + [
        (rk[i], rv[i]) for i in range(len(cam), 8)]
    qs = [m.q[x] for x in cam] + [rq[i] for i in range(len(cam), 8)]
    qis = [m.qi[x] for x in cam] + [rqi[i] for i in range(len(cam), 8)]
    return kv, qs, qis, [BASE + i for i in range(8)], None


def _arbol(m, prof):
    return m.correr([(m.kf[f], m.vf[f]) for f in range(8)],
                    [m.q[f] for f in range(8)], [m.qi[f] for f in range(8)],
                    [BASE + d for d in prof], [BASE + f for f in range(8)])


def test_cada_nodo_igual_a_su_camino_en_cadena(espacio, monkeypatch):
    """Con la seleccion estable (SK-95), la de la candidata (DECISIONES filas 56 y
    61: ``--qsa-topk-estable``), bit a bit."""
    from vllm.idiotsavant import arbol_q4

    monkeypatch.setenv("VLLM_Q4_QSA_TOPK_ESTABLE", "1")
    m = Mundo(torch.Generator().manual_seed(81))
    prof = arbol_q4.profundidades(REDUCIDO)
    assert all((BASE + prof[f] + 1) % RATIO for f in (6, 7))
    arbol, _ = _arbol(m, prof)
    for f in range(8):
        cadena, _ = m.correr(*_filas_del_camino(m, f))
        assert torch.equal(arbol[f], cadena[prof[f]]), f


def test_cada_nodo_con_el_topk_de_siempre(espacio, monkeypatch):
    """Con el top-k de siempre (``persistent_topk``/``cooperative_topk``, que la
    candidata no usa: DECISIONES fila 56, su orden no es determinista). Primero se
    corre dos veces la misma cadena: si repite bit a bit, el nodo tiene que dar los
    bits de su camino (si no, el fallo es del arbol); si no repite, la diferencia es
    del orden de la seleccion y se compara lo invariante: el mismo conjunto de indices
    (la ranura propia de la hoja en lugar de la de su profundidad) y la salida dentro
    de la tolerancia de la atencion de QSA (la prueba de upstream: 2e-2)."""
    from vllm.idiotsavant import arbol_q4

    monkeypatch.setenv("VLLM_Q4_QSA_TOPK_ESTABLE", "0")
    m = Mundo(torch.Generator().manual_seed(81))
    prof = arbol_q4.profundidades(REDUCIDO)
    arbol, ia = _arbol(m, prof)
    repite = []
    for f in range(8):
        d = prof[f]
        cadena, ic = m.correr(*_filas_del_camino(m, f))
        otra, ic2 = m.correr(*_filas_del_camino(m, f))
        repite.append(torch.equal(cadena, otra) and torch.equal(ic, ic2))
        if repite[-1]:
            assert torch.equal(arbol[f], cadena[d]), f
            continue
        propia = torch.where(ia[f] == BASE + f, BASE + d, ia[f])
        assert torch.equal(propia.sort().values, ic[d].sort().values), f
        torch.testing.assert_close(arbol[f], cadena[d], rtol=2e-2, atol=2e-2)
    print(f"[arbol QSA] top-k de siempre: la cadena repite bit a bit en {sum(repite)}"
          f" de 8 nodos ({repite})")


def test_ajustar_qsa(monkeypatch):
    from vllm.idiotsavant import arbol_q4

    monkeypatch.setattr(arbol_q4, "ACTIVO", True)
    monkeypatch.setattr(arbol_q4, "_placas", {})
    a = arbol_q4.reservar(1, torch.device(DEV), 64)
    log0 = torch.arange(BASE, BASE + 8, dtype=torch.int64, device=DEV)
    slots0 = torch.arange(100, 108, dtype=torch.int64, device=DEV)
    log, slots = log0.clone(), slots0.clone()
    arbol_q4.ajustar_qsa(log.device, log, slots, posiciones=True)
    assert torch.equal(log, log0) and torch.equal(slots, slots0)
    assert torch.equal(a.propio[:8], log0)
    prof = arbol_q4.profundidades(REDUCIDO)
    a.retro[:8] = torch.tensor([f - prof[f] for f in range(8)], device=DEV)
    hoja = torch.tensor([f - prof[f] > 0 for f in range(8)], device=DEV)
    # cache comprimida: base + profundidad y -1 en las hojas
    arbol_q4.ajustar_qsa(log.device, log, slots, posiciones=True)
    assert torch.equal(log, torch.tensor([BASE + d for d in prof], device=DEV))
    assert torch.equal(slots, torch.where(hoja, -1, slots0))
    assert torch.equal(a.propio[:8], log0)
    assert torch.equal(arbol_q4.propio_qsa(log.device, 8), log0)
    # anillo: la posicion y las ranuras quedan por fila (el preindexador saca el
    # tramo de la ultima; la hoja escribe su clave en la ranura de su fila) y las
    # ranuras quedan guardadas por grupo de capas para la compactacion
    log, slots = log0.clone(), slots0.clone()
    arbol_q4.ajustar_qsa(log.device, log, slots, posiciones=False,
                         capas=["c.0", "c.1"])
    assert torch.equal(log, log0) and torch.equal(slots, slots0)
    nombres, guardadas = a.anillos["c.0"]
    assert nombres == ["c.0", "c.1"] and guardadas is slots


@pytest.mark.parametrize("base", range(0, 12))
def test_forma_sin_hojas_que_cierren_grupo(base):
    from vllm.idiotsavant import arbol_q4

    for hojas in ([2, 4], [0, 1, 2, 3, 4, 5, 6], [6, 5, 0], [3, 3, 3], []):
        padre = arbol_q4.forma(base, hojas)
        assert len(padre) == 8
        prof = arbol_q4.profundidades(padre)
        c = next((f for f in range(1, 8) if padre[f] != f - 1), 8)
        assert padre[:c] == list(range(-1, c - 1))
        for f in range(c, 8):
            assert padre[f] < c and (base + prof[f] + 1) % RATIO, (base, hojas, f)
    assert arbol_q4.forma(BASE, [2, 4]) == REDUCIDO
