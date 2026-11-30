# SPDX-License-Identifier: Apache-2.0
"""Los logprobs de salida con el borrador en arbol.

Corre ``RejectionSampler._verify_in_chunks`` entero, con la aceptacion de
``arbol_runner``. La referencia sigue los padres y, para cada token, llama a la misma
funcion de vLLM con **una sola fila**, la del nodo que lo genero: la comparacion es
exacta y lo que se prueba es de que fila sale cada dato.

En CPU ejecuta el codigo Python de los kernels (``triton_en_cpu``), sin compilar. Con
``PROCESADORES_GPU=1`` corre los mismos casos con los kernels compilados; si no hay
CUDA falla, no se saltea.
"""

import os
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
from vllm.v1.worker.gpu.sample import gumbel  # noqa: E402
from vllm.v1.worker.gpu.sample import logprob as LP  # noqa: E402
from vllm.v1.worker.gpu.spec_decode import rejection_sampler as RS  # noqa: E402

K, T, VOCAB = 8, 9, 50
SLOTS = [3, 0, 4, 1]
RAMAS = [-1, 0, 1, 2, 3, 0, 5, 6, 7]
CADENA = list(range(-1, K))
ARBOLES = [RAMAS, [-1, 0, 0, 2, 0, 4, 4, 6, 0], CADENA, [-1, 0, 1, 1, 3, 3, 0, 6, 6]]
assert all(a[j] < j for a in ARBOLES for j in range(T))  # el padre va siempre antes
EN_GPU = os.environ.get("PROCESADORES_GPU") == "1"
DONDE = "cuda" if EN_GPU else "cpu"


@pytest.fixture(autouse=True)
def entorno(monkeypatch):
    if not EN_GPU:
        for modulo, nombres in (
            (LP, ("_ranks_kernel", "_topk_log_softmax_kernel")),
            (RS, ("_flatten_sampled_kernel",)),
        ):
            for n in nombres:
                monkeypatch.setattr(modulo, n, Kernel(getattr(modulo, n), modulo))
        falso = TritonFalso()
        monkeypatch.setattr(vllm.triton_utils, "triton", falso)
        monkeypatch.setattr(vllm.triton_utils, "tl", falso.tl)
        monkeypatch.setattr(ab, "_k_acep", None)
    # decodificacion golosa, sin el ruido
    monkeypatch.setattr(gumbel, "gumbel_sample", lambda x, *a, **kw: x.argmax(-1))
    monkeypatch.setattr(RS, "rejection_sample", ar._rejection_sample)
    campos = ("listo", "T", "K", "uniforme", "padre_v", "corrida_v", "delta_v",
              "camino", "nacc", "filas")  # fmt: skip
    for k in campos:
        monkeypatch.setattr(ar.E, k, getattr(ar.E, k))


def en(x, tipo=torch.int32):
    return torch.tensor(x, dtype=tipo, device=DONDE)


def datos(padres, hasta, semilla=0):
    """Tokens y logits para que cada pedido acepte hasta el nodo ``hasta`` y despues
    saque un token que no propuso nadie."""
    g = torch.Generator().manual_seed(semilla)
    tokens = torch.zeros((len(padres), T), dtype=torch.int64)
    logits = torch.randn((len(padres), T, VOCAB), generator=g)
    for r, (padre, nodo) in enumerate(zip(padres, hasta)):
        tokens[r, 1:] = 10 + torch.randperm(K, generator=g)
        logits[r, :, 40 + r] += 20.0
        while nodo > 0:
            logits[r, padre[nodo], tokens[r, nodo]] += 40.0
            nodo = padre[nodo]
    return tokens.view(-1).to(DONDE), logits.view(-1, VOCAB).to(DONDE)


def verificar(padres, tokens, logits, uniforme=True, modo="logprobs", n_top=3,
              por_parte=10_000):  # fmt: skip
    R = len(padres)
    slots, E = SLOTS[:R], ar.E
    E.listo, E.K, E.T, E.uniforme = True, K, T, uniforme
    p = torch.tensor([CADENA] * 6, dtype=torch.int32)
    for slot, padre in zip(slots, padres):
        p[slot] = torch.tensor(padre, dtype=torch.int32)
    E.padre_v = p.to(DONDE)
    anterior = torch.arange(T, device=DONDE) - 1
    E.corrida_v = (E.padre_v == anterior).long().cumprod(1).bool().contiguous()
    E.delta_v = torch.zeros((6, T), dtype=torch.int64, device=DONDE)
    cu = [T * r for r in range(R + 1)]
    expandido = en([s for s in slots for _ in range(T)])
    lote = SimpleNamespace(
        num_reqs=R,
        cu_num_logits=en(cu),
        cu_num_logits_np=np.array(cu),
        idx_mapping=en(slots),
        idx_mapping_np=np.array(slots),
        expanded_idx_mapping=expandido,
        expanded_local_pos=en([*range(T)] * R),
    )
    s = RS.RejectionSampler.__new__(RS.RejectionSampler)
    s.enable_adaptive_verification = s.use_block_verification = False
    s.num_speculative_steps, s.synthetic_conditional_rates = K, None
    estados = SimpleNamespace(
        temperature=SimpleNamespace(gpu=None), seeds=SimpleNamespace(gpu=None)
    )
    s.sampler = SimpleNamespace(
        logprobs_mode=modo,
        use_fp64_gumbel=False,
        sampling_states=estados,
        apply_sampling_params=lambda x, *a: x,
    )
    pos = torch.arange(R * T, device=DONDE)
    sampled, nacc, lp = s._verify_in_chunks(
        logits, lote, None, tokens, pos, por_parte, n_top
    )
    return sampled, nacc.tolist(), lp


def referencia(padres, tokens, logits, uniforme=True):
    """``[[(fila, token), ...], ...]``: lo que se emite y de donde sale."""
    out = []
    for r, padre in enumerate(padres):
        ini, act, suyos = r * T, 0, []
        corrida = next((j for j in range(1, T) if padre[j] != j - 1), T)
        while True:
            token = int(logits[ini + act].argmax())
            suyos.append((ini + act, token))
            hijos = [
                j for j in range(1, T)
                if padre[j] == act and int(tokens[ini + j]) == token
                and (uniforme or j < corrida)
            ]  # fmt: skip
            if not hijos:
                break
            act = hijos[0]
        out.append(suyos)
    return out


def comprobar(padres, hasta, uniforme=True, semilla=0, **kw):
    tokens, logits = datos(padres, hasta, semilla)
    antes = logits.clone()
    sampled, nacc, lp = verificar(padres, tokens, logits, uniforme, **kw)
    quiere = referencia(padres, tokens, logits, uniforme)
    modo, n_top = kw.get("modo", "logprobs"), kw.get("n_top", 3)
    assert nacc == [len(q) for q in quiere]
    for r, suyos in enumerate(quiere):
        assert sampled[r, : nacc[r]].tolist() == [t for _, t in suyos]
        for i, (fila, token) in enumerate(suyos):
            una = LP.compute_topk_scores(
                logits[fila : fila + 1].contiguous(),
                n_top,
                torch.tensor([token], device=DONDE),
                logits_mode=modo in ("raw_logits", "processed_logits"),
            )
            lugar = r * T + i
            for campo in ("logprob_token_ids", "logprobs", "selected_token_ranks"):
                visto, bien = (getattr(x, campo) for x in (lp, una))
                assert torch.equal(visto[lugar], bien[0]), (r, i, campo)
    assert torch.equal(logits, antes)
    return quiere


MODO = pytest.mark.parametrize("modo", ["logprobs", "raw_logits"])


@MODO
@pytest.mark.parametrize("n_top", [0, 1, 5, 20])
def test_cada_dato_sale_de_la_fila_del_camino(modo, n_top):
    """Un pedido que acepta la segunda rama: el token, las alternativas y el puesto
    salen de las filas 0, 5 y 6. La 6 es la del ultimo token."""
    (suyos,) = comprobar([RAMAS], [6], modo=modo, n_top=n_top)
    assert [fila for fila, _ in suyos] == [0, 5, 6]


@pytest.mark.parametrize("hasta", range(T))
def test_rechazo_total_parcial_y_rama_entera(hasta):
    for padre in ARBOLES:
        comprobar([padre], [hasta], semilla=hasta)


@MODO
@pytest.mark.parametrize("por_parte", [10_000, 2 * T, T])
def test_varios_pedidos_y_lotes_en_partes(modo, por_parte):
    """Cada parte deja su propio camino. Hay rechazo total, parcial y una cadena."""
    for semilla, hasta in enumerate(([6, 0, 4, 8], [8, 3, 0, 5], [0, 0, 0, 0])):
        comprobar(ARBOLES, hasta, semilla=semilla, modo=modo, por_parte=por_parte)


@MODO
@pytest.mark.parametrize("por_parte", [10_000, T])
def test_en_cadena_no_cambia(modo, por_parte):
    """Un paso que no va en arbol: el token i sale de la fila i, como siempre. Los
    nodos con ramas solo aceptan la primera corrida."""
    for padres in ([CADENA] * 4, ARBOLES):
        quiere = comprobar(
            padres, [4, 0, 8, 2], uniforme=False, modo=modo, por_parte=por_parte
        )
        for r, suyos in enumerate(quiere):
            assert [f for f, _ in suyos] == [r * T + i for i in range(len(suyos))]


def test_sin_logprobs_no_corre_nada(monkeypatch):
    """Y los tokens son los mismos que pidiendolos."""
    tokens, logits = datos(ARBOLES, [6, 0, 4, 8])
    con = verificar(ARBOLES, tokens, logits)

    def no(*a):
        raise AssertionError("nadie pidio logprobs")

    monkeypatch.setattr(RS, "compute_topk_scores", no)
    sin = verificar(ARBOLES, tokens, logits, n_top=-1)
    assert sin[2] is None and sin[1] == con[1]
    for r, n in enumerate(con[1]):
        assert torch.equal(sin[0][r, :n], con[0][r, :n])


def test_un_camino_que_no_es_de_estas_filas_no_se_usa():
    """Un paso sin borradores despues de uno en arbol: una fila por pedido."""
    tokens, logits = datos([RAMAS], [6])
    verificar([RAMAS], tokens, logits)
    assert ar.E.camino is not None and ar.E.uniforme
    s = RS.RejectionSampler.__new__(RS.RejectionSampler)
    s.enable_adaptive_verification = False
    s.sampler = SimpleNamespace(logprobs_mode="raw_logits")
    r = s._get_logprobs_tensors(
        en([[4], [7]], torch.int64), en([1, 1]), logits[:2], en([0, 1, 2]),
        np.array([0, 1, 2]), 0,
    )  # fmt: skip
    assert r.logprobs[:, 0].tolist() == [float(logits[0, 4]), float(logits[1, 7])]
