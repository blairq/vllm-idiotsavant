# SPDX-License-Identifier: Apache-2.0
"""``thinking_token_budget`` con el borrador en arbol.

Cada nodo tiene que contar solo los tokens de su camino: los confirmados, sus ancestros
y el mismo. Entra por el ``ThinkingBudgetState.apply`` de verdad. La referencia sigue
los padres y no usa ni los bits ni el kernel. Hay dos formas de correr los mismos casos:

- **En CPU** (``correr_presupuesto_cpu.sh``): ejecuta el codigo Python de los kernels
  (``triton_en_cpu``). No prueba el kernel compilado ni nada en GPU.
- **En GPU**, con ``PRESUPUESTO_GPU=1``: con los kernels de Triton compilados. Si no hay
  CUDA falla, no se saltea.
"""

import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referencia_presupuesto import fuerza_el_cierre  # noqa: E402
from triton_en_cpu import Kernel, TritonFalso  # noqa: E402

import vllm.triton_utils  # noqa: E402
from vllm.idiotsavant import arbol_borrador as ab  # noqa: E402
from vllm.idiotsavant import arbol_runner as ar  # noqa: E402
from vllm.v1.worker.gpu.sample import thinking_budget as TB  # noqa: E402

ABRE, CIERRA, FIN_A, FIN_B, FIN_C = 90, 91, 92, 93, 94
VOCAB, LARGO, SLOTS = 100, 64, 5
CONFIRMADOS = [1, ABRE, 10, 11]  # 2 tokens de pensamiento; el ancla es el 11
RAMAS = [-1, 0, 1, 2, 3, 0, 5, 6, 7]  # dos ramas de cuatro nodos
CADENA = list(range(-1, 8))
EN_GPU = os.environ.get("PRESUPUESTO_GPU") == "1"
DONDE = "cuda" if EN_GPU else "cpu"


@pytest.fixture(autouse=True)
def kernels(monkeypatch):
    if not EN_GPU:
        for k in ("_update_committed_marker_cache_kernel", "_thinking_budget_kernel"):
            monkeypatch.setattr(TB, k, Kernel(getattr(TB, k), TB))
        falso = TritonFalso()
        monkeypatch.setattr(vllm.triton_utils, "triton", falso)
        monkeypatch.setattr(vllm.triton_utils, "tl", falso.tl)
        # se define la primera vez que se usa
        monkeypatch.setattr(ab, "_k_arbol", None)
    # que lo que envuelva el arbol se deshaga al terminar
    monkeypatch.setattr(TB, "apply_thinking_budget", TB.apply_thinking_budget)
    # sin el arreglo no existe: asi los casos fallan por la cuenta, y no aca
    getattr(ar, "_envolver_presupuesto", lambda: None)()
    for campo in ("uniforme", "T", "bits_v"):
        monkeypatch.setattr(ar.E, campo, getattr(ar.E, campo))


def rama(padre, j):
    out = []
    while j >= 0:
        out.append(j)
        j = padre[j]
    return out[::-1]


def forzar(
    filas, presupuesto, arbol=True, fin=(CIERRA,), natural=(CIERRA,), bits_de=None
):
    """El token que fuerza cada nodo, o None: ``[[nodo, ...], ...]``.

    ``filas``: ``(confirmados, padres, tokens de los nodos)``. El token del ancla es el
    ultimo confirmado. Los slots no son el orden del lote. ``bits_de`` da los bits de
    cada fila; si no esta, los de ``bits_ancestros``."""
    T = len(filas[0][1])
    slots = [3, 0, 4, 1][: len(filas)]
    historia = torch.zeros((SLOTS, LARGO), dtype=torch.int32)
    largos = torch.zeros(SLOTS, dtype=torch.int32)
    bits = torch.zeros((SLOTS + 1, T), dtype=torch.int32)
    ids = []
    for r, (slot, (confirmados, padre, nodos)) in enumerate(zip(slots, filas)):
        historia[slot, : len(confirmados)] = torch.tensor(confirmados)
        # lo que sigue es de otro pedido o de nodos rechazados: no se puede leer
        historia[slot, len(confirmados) :] = CIERRA
        largos[slot] = len(confirmados)
        bits[slot] = (
            bits_de[r] if bits_de else ab.bits_ancestros(torch.tensor([padre]))[0]
        )
        ids += [confirmados[-1], *nodos]
    ar.E.uniforme, ar.E.T, ar.E.bits_v = arbol, T, bits.to(DONDE)

    def entero(x):
        return torch.tensor(x, dtype=torch.int32, device=DONDE)

    s = TB.ThinkingBudgetState.__new__(TB.ThinkingBudgetState)
    s.enabled = True
    s.use_thinking_budget = np.ones(SLOTS, bool)
    s.thinking_token_budget = SimpleNamespace(gpu=entero([presupuesto] * SLOTS))
    s.req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=historia.to(DONDE)),
        total_len=SimpleNamespace(gpu=largos.to(DONDE)),
    )
    s.cached_last_start = entero([-1] * SLOTS)
    s.cached_last_end = entero([-1] * SLOTS)
    s.cached_scan_pos = entero([0] * SLOTS)
    s.reasoning_start_token_ids = entero([ABRE])
    s.natural_reasoning_end_token_ids = entero(list(natural))
    s.reasoning_end_token_ids = entero(list(fin))

    logits = torch.zeros((len(ids), VOCAB), device=DONDE)
    s.apply(
        logits,
        entero([x for x in slots for _ in range(T)]),
        entero(slots),
        np.array(slots),
        entero(ids),
        entero([*range(T)] * len(filas)),
    )
    logits = logits.cpu()
    assert set(logits.unique().tolist()) <= {0.0, 1.0e9}
    elegidos = [
        next(iter(torch.nonzero(fila).flatten().tolist()), None) for fila in logits
    ]
    assert int((logits != 0).sum()) == sum(x is not None for x in elegidos)
    return [elegidos[i : i + T] for i in range(0, len(elegidos), T)]


def referencia(confirmados, padre, nodos, presupuesto):
    """Con marcadores de un token."""
    quiere = fuerza_el_cierre(confirmados, padre, nodos, presupuesto, ABRE, CIERRA)
    return [CIERRA if x else None for x in quiere]


F = CIERRA
# Escrito a mano. En RAMAS las profundidades son 0 1 2 3 4 1 2 3 4, y un nodo de
# profundidad d lleva 2 + d tokens de pensamiento: fuerza si 2 + d >= presupuesto.
A_MANO = {
    3: [None, F, F, F, F, F, F, F, F],
    4: [None, None, F, F, F, None, F, F, F],
    5: [None, None, None, F, F, None, None, F, F],
    6: [None, None, None, None, F, None, None, None, F],
    7: [None] * 9,
}


@pytest.mark.parametrize("presupuesto", A_MANO)
def test_la_referencia_da_los_casos_a_mano(presupuesto):
    nodos = [20 + k for k in range(8)]
    visto = referencia(CONFIRMADOS, RAMAS, nodos, presupuesto)
    assert visto == A_MANO[presupuesto]


@pytest.mark.parametrize("presupuesto", A_MANO)
def test_cada_rama_cuenta_su_profundidad(presupuesto):
    """Con 5 nodos adelante, el primero de la otra rama tiene profundidad 1 y no 5."""
    fila = (CONFIRMADOS, RAMAS, [20 + k for k in range(8)])
    assert forzar([fila], presupuesto) == [A_MANO[presupuesto]]


def test_un_cierre_en_otra_rama_no_cuenta():
    """``</think>`` en el nodo 1: su rama ya cerro y la otra sigue abierta."""
    fila = (CONFIRMADOS, RAMAS, [CIERRA, 21, 22, 23, 24, 25, 26, 27])
    assert forzar([fila], 4) == [[None] * 6 + [F, F, F]]


def test_un_inicio_en_otra_rama_no_reinicia_la_cuenta():
    """``<think>`` en el nodo 1 reinicia su rama y no la de al lado."""
    fila = (CONFIRMADOS, RAMAS, [ABRE, 21, 22, 23, 24, 25, 26, 27])
    assert forzar([fila], 5) == [[None] * 7 + [F, F]]


def test_justo_antes_y_justo_despues_con_hermanas_de_distinto_tamano():
    """El ancla tiene una rama de seis nodos, y dos hojas sueltas al final."""
    padre = [-1, 0, 1, 2, 3, 4, 5, 0, 0]
    fila = (CONFIRMADOS, padre, [20] * 8)
    # las hojas tienen profundidad 1: 3 tokens de pensamiento
    assert [forzar([fila], p)[0][7:] for p in (2, 3, 4)] == [
        [F, F],
        [F, F],
        [None, None],
    ]


def test_el_cierre_de_varios_tokens_sigue_el_camino():
    """El final forzado son tres tokens. El nodo 2 es el segundo, pero el primero esta
    en su hermana, el nodo 1: en su camino el final todavia no empezo. El nodo 4 si
    cuelga del 3 y lo sigue."""
    fin = (FIN_A, FIN_B, FIN_C)
    fila = (CONFIRMADOS, [-1, 0, 0, 0, 3], [FIN_A, FIN_B, FIN_A, FIN_B])
    visto = forzar([fila], 2, fin=fin, natural=fin)
    assert visto == [[FIN_A, FIN_B, FIN_A, FIN_B, FIN_C]]


def test_filas_con_arboles_distintos_contra_la_referencia():
    """Al azar: cada fila con su arbol, sus confirmados y marcadores en cualquier
    lado."""
    r = random.Random(7)
    ramificados = forzados = 0
    for _ in range(150):
        filas = []
        for _ in range(r.randint(1, 4)):
            previo = [r.choice((ABRE, CIERRA, 5, 6, 7)) for _ in range(r.randint(1, 8))]
            padre = [-1]
            for j in range(1, 9):  # en preorden, como los arma el borrador
                padre.append(r.choice(rama(padre, j - 1)))
            nodos = [r.choice((ABRE, CIERRA, *range(5, 25))) for _ in range(8)]
            filas.append(([1, ABRE, *previo], padre, nodos))
            ramificados += padre != CADENA
        presupuesto = r.randint(0, 10)
        quiere = [referencia(*f, presupuesto) for f in filas]
        assert forzar(filas, presupuesto) == quiere, (filas, presupuesto)
        forzados += sum(x is not None for f in quiere for x in f)
    assert ramificados > 200 and forzados > 300


def test_con_los_arboles_que_arma_el_kernel():
    """En produccion los bits los escribe el kernel que arma el arbol. Con ellos, cada
    decision es la de la referencia, que sigue los padres que escribio ese kernel."""
    distinguen = 0
    for semilla in range(8):
        g = torch.Generator().manual_seed(semilla)
        cand = torch.randint(5, 90, (3, 8, 16), generator=g).to(DONDE)
        puntajes = (torch.randn(3, 8, 16, 16, generator=g) * 2).to(DONDE)
        cadena = torch.arange(-1, 8, dtype=torch.int32, device=DONDE)
        padres = cadena[None].repeat(3, 1).contiguous()
        prof = torch.arange(9, device=DONDE)[None].repeat(3, 1).contiguous()
        bits = torch.zeros((3, 9), dtype=torch.int32, device=DONDE)
        tokens = torch.zeros((3, 8), dtype=torch.int64, device=DONDE)
        ab.construir_dfs_kernel(cand, puntajes, tokens, padres, prof, 8, bits)
        filas = [(CONFIRMADOS, p, t) for p, t in zip(padres.tolist(), tokens.tolist())]
        for presupuesto in range(2, 8):
            quiere = [referencia(*f, presupuesto) for f in filas]
            visto = forzar(filas, presupuesto, bits_de=list(bits.cpu()))
            assert visto == quiere, (semilla, presupuesto)
            como_cadena = [
                referencia(CONFIRMADOS, CADENA, f[2], presupuesto) for f in filas
            ]
            distinguen += quiere != como_cadena
    assert distinguen > 20


def test_los_caminos_y_el_maximo_de_nodos():
    """31 nodos, los que entran en los bits: en cadena, y con dos ramas."""
    n = 31
    for padre in (list(range(-1, n)), [-1, *range(15), 0, *range(16, n)]):
        tokens = torch.arange(100, 101 + n, dtype=torch.int32, device=DONDE)[None]
        bits = ab.bits_ancestros(torch.tensor([padre], device=DONDE))
        caminos, prof = ab.caminos_de_tokens(tokens, bits)
        assert caminos.dtype == tokens.dtype and prof.dtype == torch.int32
        # el kernel lee la fila i desde i * T: una vista con otro paso daria otra cosa
        assert caminos.is_contiguous() and caminos.stride() == (n + 1, 1)
        for j in range(n + 1):
            quiere = [100 + k for k in rama(padre, j)]
            assert int(prof[j]) == len(quiere) - 1
            assert caminos[j].tolist() == quiere + [0] * (n + 1 - len(quiere))


def test_otra_forma_del_lote_sigue_en_cadena(monkeypatch):
    """Si las filas no son R x T, no se tocan, aunque el paso siga marcado en arbol."""
    vistos = []
    monkeypatch.setattr(TB, "apply_thinking_budget", lambda *a, **kw: vistos.append(kw))
    ar._envolver_presupuesto()
    ar.E.uniforme, ar.E.T = True, 9
    slots = torch.zeros(2, dtype=torch.int32)
    args = [None, slots, None, None, None, None, torch.zeros(2), torch.zeros(2)]
    TB.apply_thinking_budget(*args)
    assert vistos == [{}]
    ar._envolver_presupuesto()  # otra vez no envuelve de nuevo
    TB.apply_thinking_budget(*args)
    assert vistos == [{}, {}]


@pytest.mark.parametrize("presupuesto", range(12))
def test_la_cadena_da_lo_mismo_con_y_sin_arbol(presupuesto):
    """Un arbol que es una cadena da lo mismo que el camino de siempre."""
    r = random.Random(presupuesto)
    for _ in range(10):
        nodos = [r.choice((ABRE, CIERRA, 5, 6, 7, 8)) for _ in range(8)]
        fila = (CONFIRMADOS, CADENA, nodos)
        con, sin = (forzar([fila], presupuesto, arbol=x) for x in (True, False))
        assert con == sin == [referencia(*fila, presupuesto)]


@pytest.mark.parametrize("presupuesto", range(1, 5))
def test_sin_borradores_da_lo_mismo(presupuesto):
    """Una fila de logits por pedido, aunque el paso anterior haya sido en arbol."""
    filas = [(CONFIRMADOS, [-1], []), ([1, ABRE, 5, CIERRA, 6], [-1], [])]
    quiere = [referencia(*f, presupuesto) for f in filas]
    assert forzar(filas, presupuesto, arbol=False) == quiere
