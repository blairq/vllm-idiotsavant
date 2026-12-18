# SPDX-License-Identifier: Apache-2.0
"""Hoja determinista donde el filtro del borrador deja un solo candidato
(``VLLM_Q4_ARBOL_HOJA_UNICA``, desactivada por defecto; pide el arbol con el residuo,
``VLLM_Q4_ARBOL_RESIDUO``, y los filtros del borrador, ``VLLM_Q4_BORRADOR_FILTROS``).

Con temperatura, el min_p (o top_k / top_p) del borrador a veces deja vivo solo el
token de la cadena en un nodo: q(x1) = 1 y no hay de donde sortear la hoja
(``residuo_q4.sortear_hojas`` no encuentra candidato y el alternativo queda igual al
token de la cadena), asi que SK-104 no evalua la hoja ahi. Con la opcion:

- ``segundo`` (en ``_sample_path``, despues del recorrido, dentro del grafo del
  borrador): por pedido y paso, x2 = el candidato de mayor puntaje que no es el token
  de la cadena, con el puntaje que el recorrido usa ANTES de los filtros (pares de la
  fila recorrida con la capa y las penalizaciones, la misma aritmetica de
  ``_walk_q4_kernel``). Va a ``alt2`` [ranuras, KMAX].
- ``corregir`` (despues de ``sortear_hojas``): donde la fila del nodo no tiene otro
  candidato vivo (todo -inf salvo el de la cadena) y hay temperatura, el
  alternativo pasa a ser x2.
- SK-104 (``residuo_sk104_q4``, ``unica``) y la referencia (``residuo_q4``): una hoja
  cuyo token tiene q = 0 en el borrador filtrado (logit -inf: no pudo salir del
  sorteo, asi que es la de ``corregir``) es una propuesta determinista delta(x2): se
  acepta con probabilidad r(x2) y, si no, el token sale de r sin x2, renormalizado.

Exacto: el rechazo recursivo admite cualquier propuesta para el segundo candidato;
con delta(x2), P(sale y) = r(x2) [y = x2] + (1 - r(x2)) r(y) [y != x2] / (1 - r(x2))
= r(y). x2 depende solo de lo que hay antes de verificar (puntajes, penalizaciones y
los tokens de la cadena), no de lo sorteado en la verificacion.
"""

from __future__ import annotations

import os

import torch

from vllm.triton_utils import tl, triton

# leida una vez al importar: apagada no hay costo por paso
ACTIVA = os.environ.get("VLLM_Q4_ARBOL_HOJA_UNICA", "0") == "1"
KMAX = 32  # pasos del borrador por ranura en ``alt2``
# Valor inicial del tramo 0 de g de SK-101 con la opcion. Con la regla medible ese
# tramo (qm = m2 / (1 - m1) < 1 / NB) solo lo alcanza un nodo con un solo candidato
# vivo (qm = 0; con dos o mas, qm >= 1 / 15 con 16 candidatos): el inicial de siempre
# (el centro, 0,025) no deja colgar la hoja ahi y la recalibracion nunca junta
# muestras. 0,24: aceptacion esperada de la hoja determinista en esos cortes, fuera
# de linea, captura 20261217-173438 (``vivo_arbol_diag --politicas``, 9dfe276992):
# respuesta 0,2407 (v0) / 0,2595 (v4), pensamiento 0,2151 / 0,2427. La recalibracion
# (que la opcion exige) lo reemplaza al juntar MIN_MUESTRAS (DECISIONES 85).
G_TRAMO0 = 0.24

_alt2: dict = {}  # por placa: [ranuras, KMAX] int64


def activa() -> bool:
    return ACTIVA


def reservar(ranuras: int, dev: torch.device) -> torch.Tensor:
    """``alt2`` de la placa (direccion fija, apta para el grafo)."""
    i = torch.device(dev).index or 0
    if i not in _alt2:
        _alt2[i] = torch.zeros(ranuras, KMAX, dtype=torch.int64, device=dev)
    return _alt2[i]


def alt2(dev: torch.device) -> torch.Tensor:
    a = _alt2.get(torch.device(dev).index or 0)
    if a is None:
        raise RuntimeError("VLLM_Q4_ARBOL_HOJA_UNICA: alt2 sin reservar (el recorrido "
                           "del borrador no corrio con la opcion)")
    return a


@triton.jit
def _segundo_kernel(scores_ptr, candidate_ptr, tokens_ptr, req_state_ptr, params_ptr,
                    params_stride, prompt_mask_ptr, prompt_mask_stride, counts_ptr,
                    counts_stride, out_ptr, num_steps: tl.constexpr,
                    top_k: tl.constexpr, BLOCK_K: tl.constexpr,
                    BLOCK_S: tl.constexpr, KMAX_: tl.constexpr,
                    PENALTIES: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    if req_state < 0:
        return
    req64 = req_state.to(tl.int64)
    if PENALTIES:
        # la aritmetica de ``_walk_q4_kernel`` (y de ``_penalties_kernel``)
        rep = tl.load(params_ptr + req_state)
        freq = tl.load(params_ptr + params_stride + req_state)
        pres = tl.load(params_ptr + 2 * params_stride + req_state)
        use_rep = rep != 1.0
        use_pen = use_rep | (freq != 0.0) | (pres != 0.0)
        drafted = tl.full((BLOCK_S,), -1, tl.int64)
        step_offs = tl.arange(0, BLOCK_S)
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(scores_ptr + score_base + offsets, mask=mask,
                         other=float("-inf")).to(tl.float32)
        candidates = tl.load(candidate_ptr + flat * top_k + offsets, mask=mask,
                             other=0)
        token = tl.load(tokens_ptr + flat).to(tl.int64)
        ids = candidates.to(tl.int64)
        if PENALTIES:
            load = mask & use_pen
            counts = tl.load(counts_ptr + req64 * counts_stride + ids, mask=load,
                             other=0)
            counts += tl.sum((ids[:, None] == drafted[None, :]).to(tl.int32), axis=1)
            in_output = counts > 0
            word = tl.load(prompt_mask_ptr + req64 * prompt_mask_stride + ids // 32,
                           mask=load, other=0)
            in_prompt = ((word >> (ids % 32).to(tl.int32)) & 1) != 0
            scale = tl.where(in_prompt | in_output, rep, 1.0)
            penalized = tl.where(use_rep,
                                 scores * tl.where(scores > 0, 1.0 / scale, scale),
                                 scores)
            penalized -= freq * counts
            penalized -= pres * in_output
            scores = tl.where(use_pen, penalized, scores)
        # el indice del token de la cadena (la fila del paso siguiente)
        es = mask & (ids == token)
        index = tl.min(tl.where(es, offsets, BLOCK_K), axis=0)
        index = tl.where(index < top_k, index, 0)
        otros = mask & (ids != token) & (scores > float("-inf"))
        v = tl.where(otros, scores, float("-inf"))
        mejor = tl.max(v, axis=0)
        j = tl.min(tl.where(otros & (v == mejor), offsets, BLOCK_K), axis=0)
        alt = tl.sum(tl.where(offsets == j, ids, 0), axis=0)
        alt = tl.where(mejor > float("-inf"), alt, token)
        tl.store(out_ptr + req64 * KMAX_ + step, alt)
        if PENALTIES:
            drafted = tl.where(step_offs == step, token, drafted)
        previous = index


def segundo(scores: torch.Tensor, candidate_ids: torch.Tensor,
            draft_tokens: torch.Tensor, sample_idx_mapping: torch.Tensor,
            params: torch.Tensor, prompt_bin_mask: torch.Tensor,
            output_bin_counts: torch.Tensor, out: torch.Tensor, num_reqs: int,
            num_steps: int, num_candidates: int, penalties: bool) -> None:
    """``out`` [ranuras, KMAX]: x2 de cada paso de cada pedido del lote (ver el
    docstring del modulo). Mismos argumentos que ``borrador_muestreo_q4.walk``."""
    if num_reqs == 0:
        return
    if num_steps > KMAX:
        raise RuntimeError(f"VLLM_Q4_ARBOL_HOJA_UNICA: {num_steps} pasos (> {KMAX})")
    _segundo_kernel[(num_reqs,)](
        scores.contiguous(), candidate_ids.contiguous(), draft_tokens,
        sample_idx_mapping, params, params.stride(0), prompt_bin_mask,
        prompt_bin_mask.stride(0), output_bin_counts, output_bin_counts.stride(0),
        out, num_steps=num_steps, top_k=num_candidates,
        BLOCK_K=triton.next_power_of_2(num_candidates),
        BLOCK_S=triton.next_power_of_2(num_steps), KMAX_=KMAX, PENALTIES=penalties,
        num_warps=1)


@triton.jit
def _corregir_kernel(scores_ptr, cand_ptr, draft_ptr, idx_ptr, temp_ptr, alt2_ptr,
                     alt_ptr, K: tl.constexpr, TK: tl.constexpr,
                     BLOCK: tl.constexpr, KMAX_: tl.constexpr):
    r = tl.program_id(0)
    s = tl.program_id(1)
    sl = tl.load(idx_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + sl)
    if temp <= 0.0:
        return
    i = tl.arange(0, BLOCK)
    m = i < TK
    x = tl.load(scores_ptr + (r * K + s) * TK + i, mask=m, other=float("-inf"))
    cd = tl.load(cand_ptr + (sl * K + s) * TK + i, mask=m, other=-1)
    ch = tl.load(draft_ptr + r * K + s)
    vivos = tl.sum((m & (cd != ch) & (x > float("-inf"))).to(tl.int32), axis=0)
    a2 = tl.load(alt2_ptr + sl * KMAX_ + s)
    if (vivos == 0) & (a2 != ch):
        tl.store(alt_ptr + sl * K + s, a2)


def corregir(scores: torch.Tensor, cand: torch.Tensor, draft: torch.Tensor,
             idx: torch.Tensor, temp: torch.Tensor, alt2_: torch.Tensor,
             alt: torch.Tensor) -> None:
    """Despues de ``sortear_hojas``: ``alt`` [ranuras, K] = x2 de ``alt2_`` en los
    pasos con temperatura cuya fila de puntajes (``_selector_scores``, ya filtrada)
    no tiene otro candidato vivo que el de la cadena. Mismos argumentos que
    ``sortear_hojas``."""
    R = idx.shape[0]
    K, TK = scores.shape[1], scores.shape[2]
    if R == 0:
        return
    _corregir_kernel[(R, K)](scores, cand, draft, idx, temp, alt2_, alt, K=K, TK=TK,
                             BLOCK=triton.next_power_of_2(TK), KMAX_=KMAX,
                             num_warps=1)
