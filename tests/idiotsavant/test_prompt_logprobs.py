# SPDX-License-Identifier: Apache-2.0
"""prompt_logprobs en trozos elegidos por la memoria libre (MRV2).

Prueba vllm/v1/worker/gpu/sample/prompt_logprob.py en CPU con los kernels Triton
reales en el interprete (TRITON_INTERPRET=1; lo pone correr_prompt_logprobs_cpu.sh).
Cubre: que el resultado sea bit a bit igual al de una sola pasada sin trozos para
cualquier tamano de trozo, la eleccion del trozo con una memoria libre fingida, y
que el worker marque el pedido como fallido en vez de calcular cuando no entra ni
el trozo minimo.

No cubre: la memoria real de la GPU (available_device_memory devuelve None en CPU
y aca se finge), el acuerdo del tamano entre rangos de TP (_min_across_tp no
corre: no hay grupo de TP), la captura de torch.OutOfMemoryError ni el orden de
los empates de torch.topk en CUDA (en CPU es determinista; por eso los logits de
la prueba estricta no tienen empates). Eso hay que verificarlo en GPU.
"""

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.sample import prompt_logprob as pl
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

VOCAB = 256


def _logits_sin_empates(n: int, seed: int = 0) -> torch.Tensor:
    # Valores distintos en cada fila: con empates torch.topk puede ordenar distinto los
    # ids empatados segun cuantas filas rankea juntas (en CUDA), y la prueba no seria
    # estricta.
    g = torch.Generator().manual_seed(seed)
    perm = torch.rand(n, VOCAB, generator=g).argsort(dim=-1)
    return (perm.to(torch.float32) / VOCAB * 8 - 4).to(torch.float16)


def _referencia(logits, token_ids, k, logits_mode):
    requested = logits.shape[-1] if k == -1 else k
    r = compute_topk_scores(logits, requested, token_ids, logits_mode=logits_mode)
    return r.logprob_token_ids, r.logprobs, r.selected_token_ranks


def _iguales(a, b):
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert torch.equal(x, y)


@pytest.mark.parametrize("mode", ["raw_logprobs", "raw_logits"])
@pytest.mark.parametrize("k", [0, 3, -1])
@pytest.mark.parametrize(
    ("num_tokens", "chunk"),
    [
        (5, 1024),  # prompt mas corto que el trozo
        (64, 64),  # exactamente un trozo
        (100, 64),  # ultimo trozo parcial
        (100, 1),  # trozo de una fila
        (37, 16),  # trozo minimo, ultimo parcial
    ],
)
def test_trozos_igual_a_una_pasada(num_tokens, chunk, k, mode):
    """Cualquier tamano de trozo da los mismos tensores (dtype, forma y bits)
    que calcular todas las filas juntas: la cuenta es por token."""
    logits = _logits_sin_empates(num_tokens)
    token_ids = torch.randint(VOCAB, (num_tokens,), generator=torch.Generator())
    logits_mode = mode == "raw_logits"
    llamadas = []

    def logits_fn(h):
        llamadas.append(h.shape[0])
        return h.clone()

    got = pl.compute_prompt_logprobs_with_chunking(
        token_ids, logits, logits_fn, k, mode, chunk_size=chunk
    )
    _iguales(got, _referencia(logits, token_ids, k, logits_mode))
    assert sum(llamadas) == num_tokens and max(llamadas) <= chunk


def test_topk_partido_dentro_del_trozo(monkeypatch):
    """El tope de filas por torch.topk (port de #64914) parte el trozo sin
    cambiar nada."""
    monkeypatch.setattr(pl, "TOPK_MAX_ELEMENTS", 7 * (VOCAB + 1))
    n = 50
    logits = _logits_sin_empates(n, seed=1)
    token_ids = torch.randint(VOCAB, (n,), generator=torch.Generator().manual_seed(1))
    got = pl.compute_prompt_logprobs_with_chunking(
        token_ids, logits, lambda h: h, -1, chunk_size=16
    )
    _iguales(got, _referencia(logits, token_ids, -1, False))


def test_con_empates_los_valores_y_rangos_no_cambian():
    """Con empates (fp16 con pocos valores distintos) los ids empatados pueden
    permutarse entre ellos, pero los logprobs y los rangos no dependen del orden:
    se comparan esos."""
    n = 40
    g = torch.Generator().manual_seed(2)
    logits = torch.randint(-3, 4, (n, VOCAB), generator=g).to(torch.float16)
    token_ids = torch.randint(VOCAB, (n,), generator=g)
    ref = _referencia(logits, token_ids, 5, False)
    for chunk in (1, 7, 16, 40):
        got = pl.compute_prompt_logprobs_with_chunking(
            token_ids, logits, lambda h: h, 5, chunk_size=chunk
        )
        assert torch.equal(got[1], ref[1]) and torch.equal(got[2], ref[2])
        assert torch.equal(got[0][:, 0], token_ids)


# Forma de produccion: vocabulario 248.320 en fp16, prefill de 8192 tokens y
# 20 logprobs.
V_PROD, N_PROD, K_PROD = 248_320, 8192, 20
MIB = 1 << 20
F = pl._FREE_MEMORY_FRACTION


def test_estimacion_cubre_el_trozo_que_rompio():
    """El trozo de 1024 filas que mato el motor pedia 486 MiB de un solo tensor
    (1024 x 248.320 fp16); la estimacion por fila cuenta al menos tres de esos."""
    por_fila, fijos = pl.estimate_prompt_logprobs_bytes(N_PROD, K_PROD, V_PROD, 2)
    assert por_fila * 1024 >= 3 * 1024 * V_PROD * 2
    assert fijos == N_PROD * ((K_PROD + 1) * (8 + 4 + 2) + 8)


def test_eleccion_del_trozo_con_memoria_fingida():
    por_fila, fijos = pl.estimate_prompt_logprobs_bytes(N_PROD, K_PROD, V_PROD, 2)
    elegir = pl.select_prompt_logprobs_chunk_size
    # Sin dato de memoria (no CUDA): como antes, hasta CHUNK_SIZE.
    assert elegir(N_PROD, por_fila, fijos, None) == pl.CHUNK_SIZE
    assert elegir(5, por_fila, fijos, None) == 5
    # Memoria de sobra: el trozo de siempre.
    assert elegir(N_PROD, por_fila, fijos, 20 << 30) == pl.CHUNK_SIZE
    # El caso observado: 363 MiB libres. Entra un trozo menor, que cabe con el
    # margen.
    libre = 363 * MIB
    trozo = elegir(N_PROD, por_fila, fijos, libre)
    assert pl.MIN_CHUNK_SIZE <= trozo < pl.CHUNK_SIZE
    usable = int(libre * pl._FREE_MEMORY_FRACTION) - pl._FREE_MEMORY_RESERVE - fijos
    assert trozo * por_fila <= usable < (trozo + 1) * por_fila
    # Sin lugar para el trozo minimo: 0 (el pedido falla).
    minimo = pl.MIN_CHUNK_SIZE * por_fila + fijos + pl._FREE_MEMORY_RESERVE
    assert elegir(N_PROD, por_fila, fijos, int(minimo / F) - MIB) == 0
    assert elegir(N_PROD, por_fila, fijos, int(minimo / F) + MIB) >= pl.MIN_CHUNK_SIZE
    assert elegir(N_PROD, por_fila, fijos, 0) == 0
    # Prompt mas corto que el minimo: alcanza con que entren sus filas.
    assert elegir(3, por_fila, 0, int((3 * por_fila + 64 * MIB) / F) + MIB) == 3


def _armar_worker(prompt_len, k=2):
    max_reqs = 2
    buffers = InputBuffers(max_reqs, prompt_len, torch.device("cpu"))
    batch = InputBatch.make_dummy(1, prompt_len, buffers)
    batch.prefill_len_np[0] = prompt_len
    worker = pl.PromptLogprobsWorker(max_reqs, vocab_size=VOCAB)
    req_id = batch.req_ids[0]
    worker.add_request(req_id, 0, SamplingParams(prompt_logprobs=k))
    prompt = torch.randint(VOCAB, (prompt_len,), generator=torch.Generator())
    all_ids = torch.zeros(max_reqs, prompt_len + 1, dtype=torch.int32)
    all_ids[0, :prompt_len] = prompt
    return worker, batch, req_id, prompt, all_ids


def _correr(worker, batch, hidden, all_ids, prompt_len):
    return worker.compute_prompt_logprobs(
        lambda h: h.clone(),
        hidden,
        batch,
        all_ids,
        torch.zeros(2, dtype=torch.int32),
        np.array([prompt_len, 0]),
    )


def test_worker_sin_memoria_falla_el_pedido(monkeypatch):
    """Si no entra ni el trozo minimo, no se calcula nada: el pedido queda en
    failed_req_ids (el scheduler lo termina con FINISHED_ERROR) y no vuelve a
    pedir prompt logprobs."""
    prompt_len = 30
    worker, batch, req_id, _, all_ids = _armar_worker(prompt_len)
    monkeypatch.setattr(pl, "available_device_memory", lambda device: 1 * MIB)
    hidden = _logits_sin_empates(prompt_len)
    llamadas = []
    out = worker.compute_prompt_logprobs(
        lambda h: llamadas.append(h) or h,
        hidden,
        batch,
        all_ids,
        torch.zeros(2, dtype=torch.int32),
        np.array([prompt_len, 0]),
    )
    assert out == {} and llamadas == []
    assert worker.pop_failed_req_ids() == {req_id}
    assert worker.pop_failed_req_ids() is None
    assert not worker.uses_prompt_logprobs[0]
    assert req_id not in worker.in_progress_prompt_logprobs


def test_worker_con_memoria_justa_usa_trozos_chicos(monkeypatch):
    """Con poca memoria libre el worker usa trozos chicos y devuelve lo mismo
    que sin limite."""
    prompt_len = 40
    hidden = _logits_sin_empates(prompt_len, seed=3)
    worker, batch, req_id, prompt, all_ids = _armar_worker(prompt_len)
    ref = _correr(worker, batch, hidden, all_ids, prompt_len)[req_id]

    worker, batch, req_id, _, all_ids2 = _armar_worker(prompt_len)
    all_ids2.copy_(all_ids)
    por_fila, fijos = pl.estimate_prompt_logprobs_bytes(prompt_len, 2, VOCAB, 4)
    libre = int((20 * por_fila + fijos + pl._FREE_MEMORY_RESERVE) / F) + 1
    monkeypatch.setattr(pl, "available_device_memory", lambda device: libre)
    elegidos = []
    original = pl.compute_prompt_logprobs_with_chunking

    def espiar(*args, **kwargs):
        elegidos.append(kwargs["chunk_size"])
        return original(*args, **kwargs)

    monkeypatch.setattr(pl, "compute_prompt_logprobs_with_chunking", espiar)
    assert not worker.logged_small_chunk
    got = _correr(worker, batch, hidden, all_ids2, prompt_len)[req_id]
    assert worker.logged_small_chunk  # el aviso de trozo reducido sale una vez
    assert elegidos and pl.MIN_CHUNK_SIZE <= elegidos[0] < prompt_len
    assert worker.pop_failed_req_ids() is None
    for x, y in zip(got[:3], ref[:3]):
        assert torch.equal(x, y)
    assert torch.equal(got.logprob_token_ids[:, 0], prompt[1:].to(torch.int64))
