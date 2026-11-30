# SPDX-License-Identifier: Apache-2.0
"""``min_tokens`` con el borrador en arbol.

Entra por ``Sampler.apply_sampling_params`` y ``LogitBiasState``. La regla de vLLM, en
cadena: un token de parada se prohibe mientras haya **menos de** ``min_tokens`` de
salida antes de el. El de parada no cuenta para el minimo. La referencia sigue los
padres.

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
from vllm.v1.core.sched.utils import check_stop  # noqa: E402
from vllm.v1.worker.gpu.sample import logit_bias as LB  # noqa: E402
from vllm.v1.worker.gpu.sample.sampler import Sampler  # noqa: E402

T, VOCAB, EOS, PARADA = 9, 60, 59, 58
SLOTS = [3, 0, 4, 1]
RAMAS = [-1, 0, 1, 2, 3, 0, 5, 6, 7]  # profundidades 0 1 2 3 4 1 2 3 4
CADENA = list(range(-1, 8))
EN_GPU = os.environ.get("PROCESADORES_GPU") == "1"
DONDE = "cuda" if EN_GPU else "cpu"


@pytest.fixture(autouse=True)
def entorno(monkeypatch):
    if not EN_GPU:
        monkeypatch.setattr(LB, "_bias_kernel", Kernel(LB._bias_kernel, LB))
        falso = TritonFalso()
        monkeypatch.setattr(vllm.triton_utils, "triton", falso)
        monkeypatch.setattr(vllm.triton_utils, "tl", falso.tl)
        monkeypatch.setattr(ab, "_k_acep", None)
    for k in ("uniforme", "T", "delta_v"):
        monkeypatch.setattr(ar.E, k, getattr(ar.E, k))


def en(x, tipo=torch.int32):
    return torch.tensor(x, dtype=tipo, device=DONDE)


def rama(padre, j):
    out = []
    while j >= 0:
        out.insert(0, j)
        j = padre[j]
    return out


def procesar(filas, arbol=True, por_pedido=T, logits=None, usa=True):
    """``filas``: ``(prompt, salida confirmada, min_tokens, padres)`` por pedido. El
    ancla es el ultimo token confirmado. Devuelve los logits ya procesados."""
    R = len(filas)
    slots = SLOTS[:R]
    delta = torch.zeros((6, T), dtype=torch.int64)
    min_lens = [0] * 6
    pos = []
    for slot, (prompt, salida, minimo, padre) in zip(slots, filas):
        prof = torch.tensor([len(rama(padre, j)) - 1 for j in range(T)])
        delta[slot] = prof - torch.arange(T)
        min_lens[slot] = prompt + minimo
        base = prompt + salida - 1
        pos += range(base, base + por_pedido)
    E = ar.E
    E.uniforme, E.T, E.delta_v = arbol, T, delta.to(DONDE)

    def uva(x):
        return SimpleNamespace(gpu=en(x), np=np.array(x))

    s = LB.LogitBiasState.__new__(LB.LogitBiasState)
    s.use_logit_bias = np.full(6, usa)
    s.num_allowed_token_ids = s.num_logit_bias = uva([0] * 6)
    s.allowed_token_ids = s.logit_bias_token_ids = uva([[0, 0]] * 6)
    s.logit_bias = SimpleNamespace(gpu=torch.zeros((6, 2), device=DONDE))
    s.min_lens, s.num_stop_token_ids = uva(min_lens), uva([2] * 6)
    s.restore_when_all_masked = uva([0] * 6)
    s.stop_token_ids = uva([[EOS, PARADA]] * 6)

    def nada(*a, **kw):
        return None

    m = Sampler.__new__(Sampler)
    m.needs_logits_processing = np.ones(6, bool)
    m.logit_bias_state = s
    m.penalties_state = SimpleNamespace(apply_penalties=nada)
    m.bad_words_state = SimpleNamespace(apply_bad_words=nada)
    m.thinking_budget_state = SimpleNamespace(apply=nada)
    m.sampling_states = SimpleNamespace(apply_temperature=nada, apply_min_p=nada)
    n = R * por_pedido
    if logits is None:
        logits = torch.zeros((n, VOCAB), device=DONDE)
    posiciones = en(pos, torch.int64)
    antes = posiciones.clone()
    out = m.apply_sampling_params(
        logits,
        en([x for x in slots for _ in range(por_pedido)]),
        en(slots),
        np.array(slots),
        posiciones,
        en([0] * n),
        en([*range(por_pedido)] * R),
        skip_top_k_top_p=True,
    )
    # las mismas posiciones siembran el ruido
    assert torch.equal(posiciones, antes)
    return out


def prohibidos(filas, **kw):
    """Por pedido, los nodos en que se prohiben los dos tokens de parada."""
    n = kw.get("por_pedido", T)
    mal = (procesar(filas, **kw) == -float("inf")).cpu()
    # los dos juntos, y nada mas
    assert torch.equal(mal[:, EOS], mal[:, PARADA])
    assert int(mal.sum()) == 2 * int(mal[:, EOS].sum())
    return [
        [j for j in range(n) if mal[r * n + j, EOS]] for r in range(len(filas))
    ]  # fmt: skip


def referencia(prompt, salida, minimo, padre):
    return [j for j in range(T) if salida + len(rama(padre, j)) - 1 < minimo]


# Escrito a mano. 4 de prompt y 3 de salida: antes de lo que sale del nodo de
# profundidad d hay 3 + d tokens, y se prohibe si son menos que min_tokens.
A_MANO = {
    3: [],
    4: [0],
    5: [0, 1, 5],
    6: [0, 1, 2, 5, 6],
    7: [0, 1, 2, 3, 5, 6, 7],
    8: list(range(T)),
}


@pytest.mark.parametrize("minimo", A_MANO)
def test_cada_nodo_cuenta_su_profundidad(minimo):
    fila = (4, 3, minimo, RAMAS)
    assert referencia(*fila) == A_MANO[minimo]
    assert prohibidos([fila]) == [A_MANO[minimo]]


@pytest.mark.parametrize("antes, se_prohibe", [(4, True), (5, False), (6, False)])
def test_el_limite_de_vllm_y_el_eos_no_cuenta(antes, se_prohibe):
    """``min_tokens=5`` sin borradores: con 4 tokens se prohibe y con 5 ya no. El EOS
    puede ser el sexto, o sea que no cuenta para el minimo."""
    fila = (4, antes, 5, CADENA)
    assert prohibidos([fila], arbol=False, por_pedido=1) == [[0] * se_prohibe]


@pytest.mark.parametrize("parada", [EOS, PARADA])
def test_la_respuesta_no_termina_antes_del_minimo(parada):
    """El modelo quiere el nodo 5 y despues parar. Hay 3 tokens y son 5 de minimo. El
    scheduler no lo frena: si el de parada sale, la respuesta termina ahi."""
    nodos = en([7, 10, 11, 12, 13, 20, 21, 22, 23], torch.int64)
    logits = torch.zeros((T, VOCAB), device=DONDE)
    logits[0, 20], logits[5, parada], logits[5, 30] = 9.0, 9.0, 5.0
    out = procesar([(4, 3, 5, RAMAS)], logits=logits)
    sampled, nacc, _, _ = ab.aceptar_kernel(
        nodos, out.argmax(-1), en([0, T]), en([RAMAS]), None, T, 8
    )
    salida = [1, 2, 3, *sampled[0, : int(nacc[0])].tolist()]
    assert salida == [1, 2, 3, 20, 30]

    def para(tokens):
        return check_stop(
            SimpleNamespace(
                pooling_params=None,
                output_token_ids=tokens,
                num_output_tokens=len(tokens),
                num_tokens=4 + len(tokens),
                max_tokens=100,
                sampling_params=SimpleNamespace(
                    eos_token_id=EOS,
                    stop_token_ids=[PARADA],
                    min_tokens=5,
                    repetition_detection=None,
                ),
            ),
            1000,
        )

    assert not para(salida) and para([1, 2, 3, 20, parada])


def test_varios_pedidos_contra_la_referencia():
    r = random.Random(5)
    distintos = 0
    for _ in range(80):
        filas = []
        for _ in range(r.randint(1, 4)):
            padre = [-1]
            for j in range(1, T):
                padre.append(r.choice(rama(padre, j - 1)))
            filas.append((r.randint(1, 9), r.randint(1, 6), r.randint(0, 12), padre))
        quiere = [referencia(*f) for f in filas]
        assert prohibidos(filas) == quiere, filas
        distintos += quiere != [referencia(*f[:3], CADENA) for f in filas]
    assert distintos > 40


@pytest.mark.parametrize("minimo", range(13))
def test_la_cadena_no_cambia(minimo):
    fila = (4, 3, minimo, CADENA)
    con, sin = (prohibidos([fila], arbol=x) for x in (True, False))
    assert con == sin == [referencia(*fila)]


def test_sin_usarlo_no_corre_nada(monkeypatch):
    from vllm.idiotsavant import arbol_min_tokens

    def no(*a):
        raise AssertionError("nadie uso min_tokens")

    monkeypatch.setattr(arbol_min_tokens, "posiciones_para_contar", no)
    assert not procesar([(4, 3, 5, RAMAS)], usa=False).any()
