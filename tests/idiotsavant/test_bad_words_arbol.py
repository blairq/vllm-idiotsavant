# SPDX-License-Identifier: Apache-2.0
"""``bad_words`` con el borrador en arbol.

Entra por ``BadWordsState.apply_bad_words``. La regla de vLLM, en cadena: si la salida
termina con todos los tokens de una secuencia menos el ultimo, se prohibe el ultimo. El
prompt no cuenta. La referencia sigue los padres.

En CPU ejecuta el codigo Python del kernel (``triton_en_cpu``), sin compilar. Con
``PROCESADORES_GPU=1`` corre los mismos casos con el kernel compilado; si no hay CUDA
falla, no se saltea.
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
import triton_en_cpu_mas  # noqa: E402, F401
from triton_en_cpu import Kernel, TritonFalso  # noqa: E402

import vllm.triton_utils  # noqa: E402
from vllm.idiotsavant import arbol_borrador as ab  # noqa: E402
from vllm.idiotsavant import arbol_runner as ar  # noqa: E402
from vllm.v1.worker.gpu.sample import bad_words as BW  # noqa: E402

T, VOCAB, LARGO, MAX_PALABRAS = 9, 60, 40, 4
SLOTS = [3, 0, 4, 1]
RAMAS = [-1, 0, 1, 2, 3, 0, 5, 6, 7]  # dos ramas de cuatro nodos
CADENA = list(range(-1, 8))
EN_GPU = os.environ.get("PROCESADORES_GPU") == "1"
DONDE = "cuda" if EN_GPU else "cpu"


@pytest.fixture(autouse=True)
def entorno(monkeypatch):
    if not EN_GPU:
        kernel = Kernel(BW._bad_words_kernel, BW)
        monkeypatch.setattr(BW, "_bad_words_kernel", kernel)
        falso = TritonFalso()
        monkeypatch.setattr(vllm.triton_utils, "triton", falso)
        monkeypatch.setattr(vllm.triton_utils, "tl", falso.tl)
        monkeypatch.setattr(ab, "_k_acep", None)
    for k in ("uniforme", "T", "bits_v"):
        monkeypatch.setattr(ar.E, k, getattr(ar.E, k))


def rama(padre, j):
    out = []
    while j >= 0:
        out.insert(0, j)
        j = padre[j]
    return out


def procesar(filas, arbol=True, logits=None):
    """``filas``: ``(prompt, salida, padres, nodos, palabras)``. El ancla es el ultimo
    token de la salida, o del prompt si todavia no hay. Devuelve los logits."""
    R, por_pedido = len(filas), len(filas[0][3]) + 1
    slots = SLOTS[:R]

    def ceros(*forma):
        return torch.zeros(forma, dtype=torch.int32)

    historia, bits = ceros(6, LARGO), ceros(6, T)
    de_prompt, largos, cuantas = ceros(6), ceros(6), ceros(6)
    palabras, cortes = ceros(6, 40), ceros(6, MAX_PALABRAS + 1)
    ids = []
    for slot, (prompt, salida, padre, nodos, suyas) in zip(slots, filas):
        hecho = [*prompt, *salida]
        historia[slot] = 59  # lo que sigue es de otro pedido: no se puede leer
        historia[slot, : len(hecho)] = torch.tensor(hecho)
        de_prompt[slot], largos[slot] = len(prompt), len(hecho)
        cuantas[slot] = len(suyas)
        todas = [t for p in suyas for t in p]
        palabras[slot, : len(todas)] = torch.tensor(todas).int()
        fin = np.cumsum([0, *(len(p) for p in suyas)])
        cortes[slot, : len(fin)] = torch.from_numpy(fin).int()
        if por_pedido == T:
            bits[slot] = ab.bits_ancestros(torch.tensor([padre]))[0]
        ids += [hecho[-1], *nodos]
    ar.E.uniforme, ar.E.T, ar.E.bits_v = arbol, T, bits.to(DONDE)

    def uva(x):
        return SimpleNamespace(gpu=x.to(DONDE), np=x.numpy())

    s = BW.BadWordsState.__new__(BW.BadWordsState)
    s.num_bad_words, s.bad_word_token_ids = uva(cuantas), uva(palabras)
    s.bad_word_offsets = uva(cortes)
    s.req_states = SimpleNamespace(
        all_token_ids=uva(historia), prompt_len=uva(de_prompt), total_len=uva(largos)
    )

    def en(x):
        return torch.tensor(x, dtype=torch.int32, device=DONDE)

    if logits is None:
        logits = torch.zeros((len(ids), VOCAB), device=DONDE)
    s.apply_bad_words(
        logits,
        en([x for x in slots for _ in range(por_pedido)]),
        np.array(slots),
        en(ids),
        en([*range(por_pedido)] * R),
    )
    return logits


def prohibidos(filas, **kw):
    """Por pedido y nodo, los tokens prohibidos."""
    mal = (procesar(filas, **kw) == -float("inf")).cpu()
    n = len(mal) // len(filas)
    todos = [set(torch.nonzero(x).flatten().tolist()) for x in mal]
    return [todos[r * n : (r + 1) * n] for r in range(len(filas))]


def referencia(prompt, salida, padre, nodos, palabras):
    out = []
    for j in range(len(nodos) + 1):
        texto = [*salida, *(nodos[k - 1] for k in rama(padre, j) if k)]
        out.append(
            {p[-1] for p in palabras if len(p) == 1 or texto[-(len(p) - 1) :] == p[:-1]}
        )
    return out


PROMPT = [1, 2]
NODOS = [10, 11, 12, 13, 20, 21, 22, 23]


def en_que_nodos(palabra, padre=RAMAS, salida=(3, 40), nodos=NODOS, **kw):
    fila = (PROMPT, list(salida), padre, nodos, [palabra])
    visto = prohibidos([fila], **kw)[0]
    assert visto == referencia(*fila), palabra
    return [j for j, x in enumerate(visto) if x]


# Escrito a mano: la salida es [3, 40], el ancla es 40, y las ramas son 10 11 12 13 y
# 20 21 22 23. (secuencia, nodos en que se prohibe su ultimo token)
A_MANO = [
    ([50], list(range(T))),
    ([20, 50], [5]),
    ([40, 20, 50], [5]),  # cruza el salto: el anterior del 20 es el ancla
    ([13, 20, 50], []),  # el 13 es de la otra rama
    ([3, 40, 20, 50], [5]),
    ([12, 13, 20, 50], []),
    ([3, 40, 20, 21, 50], [6]),
    ([11, 12, 13, 20, 50], []),
    ([40, 10, 11, 12, 50], [3]),  # la primera rama, con el ancla
    ([20, 21, 22, 23, 50], [8]),
]


@pytest.mark.parametrize("palabra, nodos", A_MANO)
def test_de_1_a_5_tokens_a_mano(palabra, nodos):
    assert en_que_nodos(palabra) == nodos


def test_hermanas_con_el_mismo_prefijo():
    """Dos hijos del ancla con el mismo token (1 y 5), y otro que cuelga del 1."""
    padre = [-1, 0, 1, 1, 0, 0, 5, 6, 0]
    nodos = [20, 21, 20, 22, 20, 21, 20, 23]
    assert en_que_nodos([40, 20, 50], padre, nodos=nodos) == [1, 5]
    assert en_que_nodos([20, 20, 50], padre, nodos=nodos) == [3]
    assert en_que_nodos([21, 20, 50], padre, nodos=nodos) == [7]


@pytest.mark.parametrize("padre", [CADENA, RAMAS], ids=["cadena", "arbol"])
def test_el_prompt_no_cuenta(padre):
    """Con un solo token de salida (el ancla, 40) y el prompt [1, 2]."""
    una = {"padre": padre, "salida": (40,)}
    assert en_que_nodos([40, 10, 50], **una) == [1]
    # el 2 es del prompt, y una secuencia mas larga que lo que hay no se mira
    assert en_que_nodos([2, 40, 50], **una) == []
    assert en_que_nodos([1, 2, 40, 10, 50], **una) == []
    # en arbol, el 20 cuelga del ancla; en cadena, del 13
    assert en_que_nodos([40, 20, 50], **una) == ([5] if padre == RAMAS else [])


def test_lo_que_se_acepta_y_lo_que_se_rechaza():
    """El modelo quiere 20 (el nodo 5) y despues 50. Prohibida [40, 20, 50]: se acepta
    el nodo y sale lo segundo. Prohibida [13, 20, 50]: ese 50 esta permitido."""
    for palabra, ultimo in (([40, 20, 50], 30), ([13, 20, 50], 50)):
        logits = torch.zeros((T, VOCAB), device=DONDE)
        logits[0, 20], logits[5, 50], logits[5, 30] = 9.0, 9.0, 5.0
        fila = (PROMPT, [3, 40], RAMAS, NODOS, [palabra])
        out = procesar([fila], logits=logits)
        sampled, nacc, _, _ = ab.aceptar_kernel(
            torch.tensor([40, *NODOS], device=DONDE),
            out.argmax(-1),
            torch.tensor([0, T], device=DONDE),
            torch.tensor([RAMAS], dtype=torch.int32, device=DONDE),
            None,
            T,
            8,
        )
        assert sampled[0, : int(nacc[0])].tolist() == [20, ultimo]


def al_azar(r, cadena=False):
    """Pocos tokens distintos, para que las secuencias aparezcan."""
    padre = [-1]
    for j in range(1, T):
        padre.append(j - 1 if cadena else r.choice(rama(padre, j - 1)))

    def tokens(n):
        return [r.randrange(3, 6) for _ in range(n)]

    palabras = [
        [*tokens(r.randint(0, 4)), 50 + k] for k in range(r.randint(0, MAX_PALABRAS))
    ]
    return tokens(r.randint(1, 4)), tokens(r.randint(1, 6)), padre, tokens(8), palabras


def test_varios_pedidos_contra_la_referencia():
    r = random.Random(11)
    distintos = 0
    for _ in range(120):
        filas = [al_azar(r) for _ in range(r.randint(1, 4))]
        quiere = [referencia(*f) for f in filas]
        assert prohibidos(filas) == quiere, filas
        como_cadena = [referencia(*f[:2], CADENA, *f[3:]) for f in filas]
        distintos += quiere != como_cadena
    assert distintos > 60


def test_la_cadena_y_sin_borradores_no_cambian():
    r = random.Random(12)
    for _ in range(40):
        filas = [al_azar(r, cadena=True) for _ in range(r.randint(1, 4))]
        quiere = [referencia(*f) for f in filas]
        assert prohibidos(filas, arbol=False) == quiere
        assert prohibidos(filas) == quiere
        solas = [(p, s, [-1], [], w) for p, s, _, _, w in filas]
        visto = prohibidos(solas, arbol=False)
        assert visto == [referencia(*f) for f in solas]


def test_sin_usarlo_no_corre_nada(monkeypatch):
    from vllm.idiotsavant import arbol_bad_words

    def no(*a):
        raise AssertionError("nadie uso bad_words")

    monkeypatch.setattr(arbol_bad_words, "caminos", no)
    assert not procesar([(PROMPT, [3, 40], RAMAS, NODOS, [])]).any()


def test_los_caminos_van_contiguos_y_hasta_31_nodos():
    from vllm.idiotsavant import arbol_bad_words

    n = 31
    for padre in (list(range(-1, n)), [-1, *range(15), 0, *range(16, n)]):
        ar.E.uniforme, ar.E.T = True, n + 1
        ar.E.bits_v = ab.bits_ancestros(torch.tensor([padre], device=DONDE))
        ids = torch.arange(100, 101 + n, dtype=torch.int32, device=DONDE)
        slots = torch.zeros(n + 1, dtype=torch.int32, device=DONDE)
        caminos, hondo, largo = arbol_bad_words.caminos(ids, slots, slots, 1)
        assert caminos.is_contiguous() and caminos.shape == (1, n + 1, n + 1)
        assert largo == n + 1 and hondo.dtype == torch.int32
        for j in range(n + 1):
            quiere = [100 + k for k in rama(padre, j)]
            assert int(hondo[j]) == len(quiere) - 1
            assert caminos[0, j, : len(quiere)].tolist() == quiere
