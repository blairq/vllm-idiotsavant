# SPDX-License-Identifier: Apache-2.0
"""Presupuesto, ``min_tokens`` y ``bad_words`` a la vez, con el borrador en arbol.

Los tres estados de vLLM en un mismo ``Sampler.apply_sampling_params``. Cada pedido usa
los que le tocan. Se comparan **todos** los logits con la referencia, que sigue los
padres. En CPU corre el codigo Python de los kernels; con ``PROCESADORES_GPU=1``, los
compilados. Necesita los tres arreglos.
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
from referencia_presupuesto import fuerza_el_cierre  # noqa: E402
from triton_en_cpu import Kernel  # noqa: E402

from vllm.idiotsavant import arbol_borrador as ab  # noqa: E402
from vllm.idiotsavant import arbol_runner as ar  # noqa: E402
from vllm.v1.worker.gpu.sample import bad_words as BW  # noqa: E402
from vllm.v1.worker.gpu.sample import logit_bias as LB  # noqa: E402
from vllm.v1.worker.gpu.sample import thinking_budget as TB  # noqa: E402
from vllm.v1.worker.gpu.sample.sampler import Sampler  # noqa: E402

T, VOCAB, LARGO, N = 9, 60, 40, 6
ABRE, CIERRA, EOS = 56, 57, 59
SLOTS = [3, 0, 4, 1]
CADENA = list(range(-1, 8))
DONDE = "cuda" if os.environ.get("PROCESADORES_GPU") == "1" else "cpu"
INF = float("inf")


@pytest.fixture(autouse=True)
def entorno(monkeypatch):
    if DONDE == "cpu":
        for modulo, nombre in (
            (BW, "_bad_words_kernel"),
            (LB, "_bias_kernel"),
            (TB, "_thinking_budget_kernel"),
            (TB, "_update_committed_marker_cache_kernel"),
        ):
            k = Kernel(getattr(modulo, nombre), modulo)
            monkeypatch.setattr(modulo, nombre, k)
    monkeypatch.setattr(TB, "apply_thinking_budget", TB.apply_thinking_budget)
    ar._envolver_presupuesto()
    for k in ("uniforme", "T", "bits_v", "delta_v"):
        monkeypatch.setattr(ar.E, k, getattr(ar.E, k))


def rama(padre, j):
    out = []
    while j >= 0:
        out.insert(0, j)
        j = padre[j]
    return out


def ceros(*forma):
    return torch.zeros(forma, dtype=torch.int32)


def uva(x):
    return SimpleNamespace(gpu=x.to(DONDE), np=x.numpy())


def procesar(filas, arbol=True):
    R = len(filas)
    slots = SLOTS[:R]
    historia, bits = ceros(N, LARGO), ceros(N, T)
    delta = torch.zeros((N, T), dtype=torch.int64)
    de_prompt, largos, minimos, topes = (ceros(N) for _ in range(4))
    paradas, cuantas, palabras, cortes = ceros(N), ceros(N), ceros(N, 5), ceros(N, 2)
    topes.fill_(-1)
    ids, pos = [], []
    for slot, f in zip(slots, filas):
        hecho = [*f["prompt"], *f["salida"]]
        historia[slot, : len(hecho)] = torch.tensor(hecho)
        de_prompt[slot], largos[slot] = len(f["prompt"]), len(hecho)
        bits[slot] = ab.bits_ancestros(torch.tensor([f["padre"]]))[0]
        hondo = [len(rama(f["padre"], j)) - 1 for j in range(T)]
        delta[slot] = torch.tensor(hondo) - torch.arange(T)
        if f["minimo"] is not None:
            paradas[slot], minimos[slot] = 1, len(f["prompt"]) + f["minimo"]
        if f["palabra"]:
            cuantas[slot], cortes[slot, 1] = 1, len(f["palabra"])
            palabras[slot, : len(f["palabra"])] = torch.tensor(f["palabra"])
        if f["tope"] is not None:
            topes[slot] = f["tope"]
        ids += [hecho[-1], *f["nodos"]]
        pos += range(len(hecho) - 1, len(hecho) - 1 + T)
    ar.E.uniforme, ar.E.T = arbol, T
    ar.E.bits_v, ar.E.delta_v = bits.to(DONDE), delta.to(DONDE)
    estados = SimpleNamespace(
        all_token_ids=uva(historia), prompt_len=uva(de_prompt), total_len=uva(largos)
    )

    lb = LB.LogitBiasState.__new__(LB.LogitBiasState)
    lb.use_logit_bias = paradas.numpy() > 0
    lb.num_allowed_token_ids = lb.num_logit_bias = uva(ceros(N))
    lb.allowed_token_ids = lb.logit_bias_token_ids = uva(ceros(N, 1))
    lb.logit_bias = SimpleNamespace(gpu=torch.zeros((N, 1), device=DONDE))
    lb.min_lens, lb.num_stop_token_ids = uva(minimos), uva(paradas)
    lb.restore_when_all_masked = uva(ceros(N))
    lb.stop_token_ids = uva(ceros(N, 1) + EOS)

    bw = BW.BadWordsState.__new__(BW.BadWordsState)
    bw.req_states, bw.num_bad_words = estados, uva(cuantas)
    bw.bad_word_token_ids, bw.bad_word_offsets = uva(palabras), uva(cortes)

    tb = TB.ThinkingBudgetState.__new__(TB.ThinkingBudgetState)
    tb.enabled, tb.req_states = True, estados
    tb.use_thinking_budget, tb.thinking_token_budget = topes.numpy() >= 0, uva(topes)
    tb.cached_last_start, tb.cached_last_end = (
        (ceros(N) - 1).to(DONDE) for _ in range(2)
    )
    tb.cached_scan_pos = ceros(N).to(DONDE)
    tb.reasoning_start_token_ids = (ceros(1) + ABRE).to(DONDE)
    tb.natural_reasoning_end_token_ids = (ceros(1) + CIERRA).to(DONDE)
    tb.reasoning_end_token_ids = (ceros(1) + CIERRA).to(DONDE)

    def nada(*a, **kw):
        return None

    m = Sampler.__new__(Sampler)
    m.needs_logits_processing = np.ones(N, bool)
    m.logit_bias_state, m.bad_words_state, m.thinking_budget_state = lb, bw, tb
    m.penalties_state = SimpleNamespace(apply_penalties=nada)
    m.sampling_states = SimpleNamespace(apply_temperature=nada, apply_min_p=nada)

    def en(x, tipo=torch.int32):
        return torch.tensor(x, dtype=tipo, device=DONDE)

    entradas = (en(pos, torch.int64), en(ids), en([*range(T)] * R))
    antes = [x.clone() for x in entradas]
    out = m.apply_sampling_params(
        torch.zeros((R * T, VOCAB), device=DONDE),
        en([x for x in slots for _ in range(T)]),
        en(slots),
        np.array(slots),
        *entradas,
        skip_top_k_top_p=True,
    )
    # ninguno le cambia las entradas al que sigue, ni al ruido
    assert all(torch.equal(a, b) for a, b in zip(antes, entradas))
    return out.cpu()


def referencia(filas, como=None):
    out = torch.zeros((len(filas) * T, VOCAB))
    for r, f in enumerate(filas):
        padre = como or f["padre"]
        hecho = [*f["prompt"], *f["salida"]]
        cierra = [False] * T
        if f["tope"] is not None:
            args = (f["nodos"], f["tope"], ABRE, CIERRA)
            cierra = fuerza_el_cierre(hecho, padre, *args)
        for j in range(T):
            fila = out[r * T + j]
            texto = [*f["salida"], *(f["nodos"][k - 1] for k in rama(padre, j) if k)]
            if f["minimo"] is not None and len(texto) < f["minimo"]:
                fila[EOS] = -INF
            p = f["palabra"]
            if p and (len(p) == 1 or texto[-(len(p) - 1) :] == p[:-1]):
                fila[p[-1]] = -INF
            if cierra[j]:
                fila[CIERRA] = 1.0e9
    return out


def al_azar(r, con, cadena=False):
    padre = [-1]
    for j in range(1, T):
        padre.append(j - 1 if cadena else r.choice(rama(padre, j - 1)))

    def tokens(n):
        return [r.choice((3, 4, 3, 4, CIERRA)) for _ in range(n)]

    # la secuencia puede prohibir el EOS o el cierre: el presupuesto va despues
    ultimo = r.choice((50, EOS, CIERRA))
    return {
        "prompt": [1, ABRE],
        "salida": [r.choice((3, 4)) for _ in range(r.randint(1, 5))],
        "padre": padre,
        "nodos": tokens(8),
        "minimo": r.randint(1, 9) if "minimo" in con else None,
        "palabra": [*tokens(r.randint(0, 4)), ultimo] if "palabra" in con else [],
        "tope": r.randint(1, 8) if "tope" in con else None,
    }


TODAS = ("minimo", "palabra", "tope")


@pytest.mark.parametrize("cadena", [False, True], ids=["arbol", "cadena"])
def test_todas_juntas(cadena):
    """Todos los pedidos con las tres, y lotes donde cada uno usa las que le tocan."""
    r = random.Random(21)
    distintos = 0
    for vuelta in range(80):
        filas = []
        for _ in range(r.randint(1, 4)):
            con = TODAS if vuelta % 2 else r.sample(TODAS, r.randint(0, 3))
            filas.append(al_azar(r, con, cadena))
        quiere = referencia(filas)
        assert torch.equal(procesar(filas), quiere), filas
        if cadena:
            assert torch.equal(procesar(filas, arbol=False), quiere), filas
        distintos += not torch.equal(quiere, referencia(filas, CADENA))
    assert (distintos == 0) if cadena else (distintos > 40)
