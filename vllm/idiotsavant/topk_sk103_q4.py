# SPDX-License-Identifier: Apache-2.0
"""SK-103: top-k / top-p del muestreo del Qwen4 con una grilla ancha
(``VLLM_Q4_TOPK_SK``, desactivada por defecto; DECISIONES fila 81, costo de T2).

Deja la MISMA mascara que ``apply_top_k_top_p_triton`` de upstream (Qrita: busqueda de
pivote, un programa por fila). No es otro algoritmo de top-k/top-p: upstream no es
exacto (pivotes con tolerancia 1e-9, tope de 18 iteraciones, ``max_sample`` sacado del
primer bloque de 8192, sumas por bloque); para dar sus mismos bits se repiten sus
mismas cuentas, con su mismo codigo por bloque (BLOCK_SIZE 8192, BLOCK_SIZE_TRUNC 4096,
8 warps: la misma reduccion), solo que repartidas en (fila, bloque) en vez de un
programa que recorre la fila 20 veces.

Lo que hace upstream con una fila cuyo numero de valores > -inf (``nfin``) no supera k:
la busqueda del pivote de top-k recorre el vocabulario 18 veces sin encontrarlo (pide k
valores y hay menos), deja ``final_pivot = -inf`` y la fila sin tocar; despues, si
p < 1, el top-p "solo" (``STANDALONE TOP-P``). Con min_p 0,08 (o 0,06) sobreviven a lo
sumo 12 (16) valores: con top_k 20 es siempre ese caso. Aca, por fila:

- fuera de alcance (k <= 0 o > KMAX, nfin > k, nfin = 0, algun NaN o +inf): upstream
  tal cual, con su k y su p;
- sin top-p o p >= 1: la fila no cambia (upstream tampoco la cambia);
- con p < 1: el top-p solo de upstream, con sus cuentas:
  - ``SK103_estad`` (fila x bloque): maximo, minimo de los finitos, cuantos, los
    finitos compactados (posicion y valor) y, en el bloque 0, la media y el desvio del
    primer bloque (el "zeroth pass");
  - ``SK103_sumexp`` (fila x bloque con finitos): la suma por bloque de
    exp(x - max_sample); se acumulan en orden de bloque, como el ``+=`` de upstream
    (un bloque sin finitos suma 0 exacto);
  - ``SK103_atipicos`` (fila x bloque con finitos): la suma por bloque de las probs
    sobre el pivote atipico y esas probs compactadas, en orden de vocabulario;
  - ``SK103_resolver`` (fila): si la suma de exp desbordo a +inf, upstream termina sin
    mascara (su pivote sale NaN): la fila no cambia; si la masa atipica supera p, la
    biseccion de upstream sobre el buffer de atipicos (su mismo codigo) y la pasada
    final (mayor que el pivote y los empates en orden de vocabulario) sobre los finitos;
    si no, la biseccion de upstream sobre todo el vocabulario, recorriendo solo los
    bloques con algun finito (los vacios no cambian ninguna cuenta: ver el
    comentario en el kernel), y la misma pasada final. Con min_p el primer bloque
    suele tener un solo sobreviviente: media = el, desvio 0, el pivote atipico es
    su logit y, si es el mayor, no hay atipicos (17-12: 81 % de las filas).
- al final, ``apply_top_k_top_p_triton`` de upstream con k = vocabulario y p = 1 en
  las filas resueltas (no hace nada en ellas) y lo de cada fila en las demas.

Valida contra ``apply_top_k_top_p`` de upstream:
``tests/idiotsavant/test_topk_sk103_q4.py``.

Contratos de punto flotante del PTX que genera Triton (lineas ``// PTX-FP`` de abajo;
los compara la prueba de placa con ``tools/idiotsavant/ptx_sin_fp.py``): se escriben
con lo medido en la primera corrida de la prueba (17-12, 294a1ef8f3). Un bloque de
8192 con 8 warps son 32 valores por hilo: cada operacion por elemento cuenta ~32.
``estad``: comparaciones = finito (32) + NaN (32) + +inf (32) + max y min (32 + 32 y
los saltos entre hilos); aritmetica = max/min, sumas y cuadrados del bloque 0,
division y raiz. ``atipicos``: conversiones = la mascara (bool) a float de
``outlier_mask * probs_blk`` (32) + p * 200 a entero (1); comparaciones = probs >
outlier_prob (32) + 1. ``sumexp``: exp por elemento (mul + ex2) y la suma.
``resolver``: p * 200, el ``cast`` a uint32 de num_keep y el conteo a float de la
biseccion de upstream.

// PTX-FP _sk103_estad: aritmetica=163 conversion=1 comparacion=162
// PTX-FP _sk103_sumexp: aritmetica=136 comparacion=30
// PTX-FP _sk103_atipicos: aritmetica=208 conversion=33 comparacion=33
``resolver`` crecio (17-12, 0e9fb4f513; antes 179 / 5 / 95) con la biseccion sobre
todo el vocabulario: el bloque entero (exp, division, comparacion con el pivote,
suma, minimo del bloque y su conteo) y los finitos compactados (lo mismo sobre 64),
y una segunda copia del ``num_min_larger * min_larger`` de upstream; las 16
conversiones nuevas son, por el codigo, la mascara (bool) y los conteos (uint32) a
float de esas dos copias (no revisado instruccion por instruccion).

// PTX-FP _sk103_resolver: aritmetica=490 conversion=21 comparacion=221
"""

from __future__ import annotations

import logging
import os

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.sample.ops.topk_topp_triton import (
    _NORMAL_CDF_TO_SIGMA_TABLE,
    _update_min_larger_stats,
    apply_top_k_top_p_triton,
)

log = logging.getLogger(__name__)

ACTIVO = os.environ.get("VLLM_Q4_TOPK_SK", "0") == "1"
KMAX = 64  # top_k mas grande que resuelve SK-103 (opencode usa 20)
BLOCK_SIZE = 8192  # los de upstream en CUDA: no se cambian (misma reduccion)
BLOCK_SIZE_TRUNC = 4096
NUM_WARPS = 8
FILAS_MIN = 8  # con menos filas upstream va por la version de torch (sort)
INFORME = 256  # llamadas entre lineas del contador (cada una lee la placa)
# rutas por fila (``ruta``): las cuenta la linea [Q4 TOPK SK-103]
# 3 (upstream con k = vocabulario) ya no se usa: la biseccion sobre todo el
# vocabulario es la 5
RUTAS = ("upstream", "sin_top_p", "desborde", "upstream_p", "propia", "propia_vocab")

_compilados: dict = {}
_tablas: dict = {}
_espacios: dict = {}
_cuenta = {"llamadas": 0, "upstream_lote": 0}
_rutas_gpu: dict = {}
_instalado = False


@triton.jit
def _alcance(row_id, K, P, TCNT, TRARA, NT: tl.constexpr, NT_P2: tl.constexpr,
             KMAX_: tl.constexpr, HAS_P: tl.constexpr):
    j = tl.arange(0, NT_P2)
    nfin = tl.sum(tl.load(TCNT + row_id * NT + j, mask=j < NT, other=0))
    rara = tl.sum(tl.load(TRARA + row_id * NT + j, mask=j < NT, other=0))
    k = tl.load(K + row_id)
    if HAS_P:
        p = tl.load(P + row_id)
    else:
        p = 1.0
    en = (k > 0) & (k <= KMAX_) & (nfin >= 1) & (nfin <= k) & (rara == 0)
    return en, k, p


@triton.jit
def _sk103_estad(LOGITS, LOGITS_STRIDE_0, TMAX, TMIN, TCNT, TRARA, FPOS, FVAL, B0,
                 VOCAB_SIZE: tl.constexpr, NT: tl.constexpr, BLOCK_SIZE: tl.constexpr,
                 KMAX_: tl.constexpr):
    row_id = tl.program_id(0)
    i = tl.program_id(1)
    LOGITS_ROW = LOGITS + row_id.to(tl.int64) * LOGITS_STRIDE_0
    offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < VOCAB_SIZE
    logits_blk = tl.load(LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf"))
    fin = (logits_blk > -float("inf")) & mask_n
    o = row_id * NT + i
    tl.store(TMAX + o, tl.max(logits_blk))
    tl.store(TMIN + o, tl.min(tl.where(fin, logits_blk, float("inf"))))
    tl.store(TCNT + o, tl.sum(fin.to(tl.int32)))
    rara = ((logits_blk != logits_blk) | (logits_blk == float("inf"))) & mask_n
    tl.store(TRARA + o, tl.sum(rara.to(tl.int32)))
    lugar = tl.cumsum(fin.to(tl.int32)) - 1
    w = fin & (lugar < KMAX_)
    tl.store(FPOS + o * KMAX_ + lugar, offs_n, mask=w)
    tl.store(FVAL + o * KMAX_ + lugar, logits_blk, mask=w)
    if i == 0:
        # el "zeroth pass" del top-p solo de upstream, tal cual
        offs = tl.arange(0, BLOCK_SIZE)
        mask_n = offs < VOCAB_SIZE
        logits_blk0 = tl.load(LOGITS_ROW + offs, mask=mask_n, other=-float("inf"))
        finite_mask = (logits_blk0 > -float("inf")) & mask_n
        num_finite = tl.sum(finite_mask)
        finite_logits = tl.where(finite_mask, logits_blk0, 0.0)
        avg_logit = tl.where(num_finite > 0, tl.sum(finite_logits) / num_finite, 0.0)
        sq_avg_logit = tl.where(
            num_finite > 0,
            tl.sum(finite_logits * finite_logits) / num_finite,
            0.0,
        )
        std_logit = tl.sqrt(tl.maximum(sq_avg_logit - avg_logit * avg_logit, 0.0))
        tl.store(B0 + row_id * 2, avg_logit)
        tl.store(B0 + row_id * 2 + 1, std_logit)


@triton.jit
def _sk103_sumexp(LOGITS, LOGITS_STRIDE_0, K, P, TCNT, TRARA, B0, PEXP,
                  VOCAB_SIZE: tl.constexpr, NT: tl.constexpr, NT_P2: tl.constexpr,
                  BLOCK_SIZE: tl.constexpr, KMAX_: tl.constexpr):
    row_id = tl.program_id(0)
    i = tl.program_id(1)
    en, k, p = _alcance(row_id, K, P, TCNT, TRARA, NT, NT_P2, KMAX_, True)
    if en & (p < 1.0):
        o = row_id * NT + i
        if tl.load(TCNT + o) == 0:
            tl.store(PEXP + o, 0.0)
        else:
            avg_logit = tl.load(B0 + row_id * 2)
            std_logit = tl.load(B0 + row_id * 2 + 1)
            max_sample = avg_logit + std_logit * 10.0
            LOGITS_ROW = LOGITS + row_id.to(tl.int64) * LOGITS_STRIDE_0
            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask_n = offs_n < VOCAB_SIZE
            logits_blk = tl.load(LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf"))
            probs_blk = tl.exp(logits_blk - max_sample)
            probs_blk = tl.where(mask_n, probs_blk, 0.0)
            tl.store(PEXP + o, tl.sum(probs_blk))


@triton.jit
def _suma_exp(PEXP, row_id, NT: tl.constexpr):
    # el "+=" de upstream, bloque por bloque y en orden
    sum_exp_logits = 0.0
    for t in range(NT):
        sum_exp_logits += tl.load(PEXP + row_id * NT + t)
    return sum_exp_logits


@triton.jit
def _sk103_atipicos(LOGITS, LOGITS_STRIDE_0, K, P, TCNT, TRARA, B0, PEXP, POUT, COUT,
                    OVAL, TABLE, VOCAB_SIZE: tl.constexpr, NT: tl.constexpr,
                    NT_P2: tl.constexpr, BLOCK_SIZE: tl.constexpr, KMAX_: tl.constexpr):
    row_id = tl.program_id(0)
    i = tl.program_id(1)
    en, k, p = _alcance(row_id, K, P, TCNT, TRARA, NT, NT_P2, KMAX_, True)
    if en & (p < 1.0):
        o = row_id * NT + i
        if tl.load(TCNT + o) == 0:
            tl.store(POUT + o, 0.0)
            tl.store(COUT + o, 0)
        else:
            avg_logit = tl.load(B0 + row_id * 2)
            std_logit = tl.load(B0 + row_id * 2 + 1)
            max_sample = avg_logit + std_logit * 10.0
            sum_exp_logits = _suma_exp(PEXP, row_id, NT)
            idx = tl.cast(p * 200, tl.int32)
            idx = tl.maximum(0, tl.minimum(idx, 199))
            sigma = tl.load(TABLE + idx)
            sigma = sigma + tl.abs(sigma) * -0.25
            outlier_pivot = avg_logit + std_logit * sigma
            outlier_prob = tl.exp(outlier_pivot - max_sample) / sum_exp_logits
            LOGITS_ROW = LOGITS + row_id.to(tl.int64) * LOGITS_STRIDE_0
            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask_n = offs_n < VOCAB_SIZE
            probs_blk = tl.load(LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf"))
            probs_blk = tl.exp(probs_blk - max_sample)
            probs_blk = probs_blk / sum_exp_logits
            outlier_mask = (probs_blk > outlier_prob) & mask_n
            tl.store(POUT + o, tl.sum(outlier_mask * probs_blk))
            tl.store(COUT + o, tl.sum(outlier_mask.to(tl.int32)))
            cumulative_pos = tl.cast(tl.cumsum(outlier_mask) - 1, tl.int32)
            w = outlier_mask & (cumulative_pos < KMAX_)
            tl.store(OVAL + o * KMAX_ + cumulative_pos, probs_blk, mask=w)


@triton.jit
def _sk103_resolver(LOGITS, LOGITS_STRIDE_0, K, P, KUP, PUP, RUTA, CUENTA, TMAX, TMIN,
                    TCNT, TRARA, FPOS, FVAL, B0, PEXP, POUT, COUT, OVAL, BUF, TABLE,
                    VOCAB_SIZE: tl.constexpr, NT: tl.constexpr, NT_P2: tl.constexpr,
                    KMAX_: tl.constexpr, BLOCK_SIZE: tl.constexpr,
                    BLOCK_SIZE_TRUNC: tl.constexpr,
                    HAS_P: tl.constexpr, MASK_VALUE: tl.constexpr):
    row_id = tl.program_id(0)
    en, k, p = _alcance(row_id, K, P, TCNT, TRARA, NT, NT_P2, KMAX_, HAS_P)
    ruta = 0
    k_up = k
    p_up = p
    if en:
        # nfin <= k: la busqueda de top-k de upstream no toca la fila
        k_up = VOCAB_SIZE
        if p < 1.0:
            j = tl.arange(0, NT_P2)
            max_logit = tl.max(tl.load(TMAX + row_id * NT + j, mask=j < NT,
                                       other=-float("inf")))
            min_logit = tl.min(tl.load(TMIN + row_id * NT + j, mask=j < NT,
                                       other=float("inf")))
            min_logit = tl.minimum(min_logit, max_logit)
            avg_logit = tl.load(B0 + row_id * 2)
            std_logit = tl.load(B0 + row_id * 2 + 1)
            max_sample = avg_logit + std_logit * 10.0
            sum_exp_logits = _suma_exp(PEXP, row_id, NT)
            if sum_exp_logits == float("inf"):
                # upstream: pivote NaN, sin mascara
                ruta = 2
                p_up = 1.0
            elif (sum_exp_logits > 0.0) & (tl.abs(max_sample) < float("inf")):
                idx = tl.cast(p * 200, tl.int32)
                idx = tl.maximum(0, tl.minimum(idx, 199))
                sigma = tl.load(TABLE + idx)
                sigma = sigma + tl.abs(sigma) * -0.25
                outlier_pivot = avg_logit + std_logit * sigma
                outlier_prob = tl.exp(outlier_pivot - max_sample) / sum_exp_logits
                sum_outlier_probs = 0.0
                num_outliers = tl.zeros((), dtype=tl.uint32)
                for t in range(NT):
                    sum_outlier_probs += tl.load(POUT + row_id * NT + t)
                    num_outliers += tl.load(COUT + row_id * NT + t).to(tl.uint32)
                max_range = tl.exp(max_logit - max_sample) / sum_exp_logits
                min_range = tl.exp(min_logit - max_sample) / sum_exp_logits
                jj = tl.arange(0, KMAX_)
                LOGITS_ROW = LOGITS + row_id.to(tl.int64) * LOGITS_STRIDE_0
                p_pivot = 1.0
                num_iters = 0
                min_larger_prob = 1.0
                num_min_larger = tl.zeros((), dtype=tl.uint32)
                p_pivots_sum = 0.0
                p_up = 1.0
                if sum_outlier_probs > p:
                    ruta = 4
                    BUFFER_ROW = BUF + row_id * BLOCK_SIZE_TRUNC
                    off = 0
                    for t in range(NT):
                        c = tl.load(COUT + row_id * NT + t)
                        v = tl.load(OVAL + (row_id * NT + t) * KMAX_ + jj, mask=jj < c,
                                    other=0.0)
                        tl.store(BUFFER_ROW + off + jj, v, mask=jj < c)
                        off += c
                    tl.debug_barrier()

                    # --- de upstream (top-p solo, rama de atipicos), tal cual ---
                    min_range = outlier_prob
                    search_range = tl.cast(num_outliers, tl.int32)
                    search_iters = tl.cast(
                        (num_outliers + BLOCK_SIZE_TRUNC - 1) // BLOCK_SIZE_TRUNC,
                        tl.int32,
                    )
                    found_pivot = 0
                    while found_pivot == 0:
                        p_pivot_0 = (max_range - min_range) * 0.5 + min_range
                        p_pivots_sum_0 = 0.0
                        min_larger_0 = 1.0
                        num_min_larger_0 = tl.zeros((), dtype=tl.uint32)
                        for ii in range(0, search_iters):
                            offs_n = ii * BLOCK_SIZE_TRUNC + tl.arange(
                                0, BLOCK_SIZE_TRUNC
                            )
                            mask_n_2 = offs_n < search_range
                            probs_blk = tl.load(
                                BUFFER_ROW + offs_n, mask=mask_n_2, other=0.0
                            )
                            above_0 = probs_blk > p_pivot_0
                            p_pivots_sum_0 += tl.sum(probs_blk * above_0)
                            min_larger_0, num_min_larger_0 = _update_min_larger_stats(
                                probs_blk,
                                above_0,
                                min_larger_0,
                                num_min_larger_0,
                                1.0,
                            )
                        if (
                            p_pivots_sum_0 >= p
                            and p_pivots_sum_0 - (min_larger_0 * num_min_larger_0) < p
                        ):
                            p_pivot = p_pivot_0
                            min_larger_prob = min_larger_0
                            num_min_larger = num_min_larger_0
                            p_pivots_sum = p_pivots_sum_0
                            found_pivot = 1
                        if p_pivots_sum_0 > p:
                            min_range = p_pivot_0
                        elif p_pivots_sum_0 < p:
                            max_range = p_pivot_0
                        num_iters += 1
                        if (max_range - min_range) < 1e-9 or num_iters >= 18:
                            p_pivot = (max_range + min_range) / 2.0
                            min_larger_prob = min_larger_0
                            num_min_larger = num_min_larger_0
                            p_pivots_sum = p_pivots_sum_0
                            found_pivot = 1
                else:
                    # --- de upstream (top-p solo, biseccion sobre todo el vocabulario
                    # con el buffer de probs completo), solo en los bloques con algun
                    # finito: en uno sin finitos todas las probs son 0, ninguna supera
                    # el pivote (>= min_range >= 0), suma 0,0 exacto y su minimo es el
                    # centinela 1,0, que no cambia (min_larger_0 <= 1). Bloque con 1 o
                    # 2 finitos: la suma del bloque es la de esos 1 o 2 (sumar ceros
                    # es exacto y a + b no depende del orden), con los finitos
                    # compactados; con 3 o mas, el bloque entero con el codigo de
                    # upstream (su misma reduccion) ---
                    ruta = 5
                    found_pivot = 0
                    while found_pivot == 0:
                        p_pivot_0 = (max_range - min_range) * 0.5 + min_range
                        p_pivots_sum_0 = 0.0
                        min_larger_0 = 1.0
                        num_min_larger_0 = tl.zeros((), dtype=tl.uint32)
                        for t in range(NT):
                            c = tl.load(TCNT + row_id * NT + t)
                            if c >= 3:
                                offs_n = t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                                mask_n = offs_n < VOCAB_SIZE
                                probs_blk = tl.load(LOGITS_ROW + offs_n, mask=mask_n,
                                                    other=-float("inf"))
                                probs_blk = tl.exp(probs_blk - max_sample)
                                probs_blk = probs_blk / sum_exp_logits
                                above_0 = probs_blk > p_pivot_0
                                p_pivots_sum_0 += tl.sum(probs_blk * above_0)
                                min_larger_0, num_min_larger_0 = (
                                    _update_min_larger_stats(
                                        probs_blk,
                                        above_0,
                                        min_larger_0,
                                        num_min_larger_0,
                                        1.0,
                                    )
                                )
                            elif c > 0:
                                probs_c = tl.load(
                                    FVAL + (row_id * NT + t) * KMAX_ + jj,
                                    mask=jj < c, other=-float("inf"))
                                probs_c = tl.exp(probs_c - max_sample)
                                probs_c = probs_c / sum_exp_logits
                                above_c = probs_c > p_pivot_0
                                p_pivots_sum_0 += tl.sum(probs_c * above_c)
                                min_larger_0, num_min_larger_0 = (
                                    _update_min_larger_stats(
                                        probs_c,
                                        above_c,
                                        min_larger_0,
                                        num_min_larger_0,
                                        1.0,
                                    )
                                )
                        if (
                            p_pivots_sum_0 >= p
                            and p_pivots_sum_0 - (min_larger_0 * num_min_larger_0) < p
                        ):
                            p_pivot = p_pivot_0
                            min_larger_prob = min_larger_0
                            num_min_larger = num_min_larger_0
                            p_pivots_sum = p_pivots_sum_0
                            found_pivot = 1
                        if p_pivots_sum_0 > p:
                            min_range = p_pivot_0
                        elif p_pivots_sum_0 < p:
                            max_range = p_pivot_0
                        num_iters += 1
                        if (max_range - min_range) < 1e-9 or num_iters >= 18:
                            p_pivot = (max_range + min_range) / 2.0
                            min_larger_prob = min_larger_0
                            num_min_larger = num_min_larger_0
                            p_pivots_sum = p_pivots_sum_0
                            found_pivot = 1
                duplicate_logit = tl.log(min_larger_prob * sum_exp_logits) + max_sample
                num_duplicate_logit = num_min_larger
                num_keep = num_duplicate_logit - tl.cast(
                    (p_pivots_sum - p) / min_larger_prob, tl.uint32
                )
                num_kept = tl.zeros((), dtype=tl.uint32)
                final_pivot = tl.log(p_pivot * sum_exp_logits) + max_sample
                # --- pasada final de upstream, solo sobre los finitos (los -inf
                # quedan -inf) y en orden de vocabulario ---
                if (final_pivot < max_logit) & (final_pivot != -float("inf")):
                    for t in range(NT):
                        c = tl.load(TCNT + row_id * NT + t)
                        m = jj < c
                        o = (row_id * NT + t) * KMAX_ + jj
                        logits_blk = tl.load(FVAL + o, mask=m, other=-float("inf"))
                        pos = tl.load(FPOS + o, mask=m, other=0)
                        keep_mask = (logits_blk > final_pivot) & m
                        if num_keep < num_duplicate_logit:
                            duplicate_mask = (
                                tl.abs(logits_blk - duplicate_logit) < 1e-9
                            ) & m
                            duplicate_count = tl.cumsum(duplicate_mask) + num_kept
                            duplicate_keep_mask = (
                                duplicate_count <= num_keep
                            ) & duplicate_mask
                            duplicate_remove_mask = (
                                duplicate_mask & ~duplicate_keep_mask
                            )
                            num_kept += tl.sum(duplicate_keep_mask)
                            keep_mask = keep_mask & (~duplicate_remove_mask)
                        tl.store(LOGITS_ROW + pos,
                                 tl.full([KMAX_], MASK_VALUE, tl.float32),
                                 mask=m & ~keep_mask)
        else:
            ruta = 1
            p_up = 1.0
    tl.store(KUP + row_id, k_up)
    if HAS_P:
        tl.store(PUP + row_id, p_up)
    tl.store(RUTA + row_id, ruta)
    tl.atomic_add(CUENTA + ruta, 1)


def _espacio(dev: torch.device, R: int, NT: int) -> dict:
    clave = (dev.index, NT)
    e = _espacios.get(clave)
    if e is None or e["R"] < R:
        f32, i32 = torch.float32, torch.int32
        e = {
            "R": R,
            "tmax": torch.empty(R, NT, dtype=f32, device=dev),
            "tmin": torch.empty(R, NT, dtype=f32, device=dev),
            "tcnt": torch.empty(R, NT, dtype=i32, device=dev),
            "trara": torch.empty(R, NT, dtype=i32, device=dev),
            "fpos": torch.empty(R, NT, KMAX, dtype=i32, device=dev),
            "fval": torch.empty(R, NT, KMAX, dtype=f32, device=dev),
            "b0": torch.empty(R, 2, dtype=f32, device=dev),
            "pexp": torch.empty(R, NT, dtype=f32, device=dev),
            "pout": torch.empty(R, NT, dtype=f32, device=dev),
            "cout": torch.empty(R, NT, dtype=i32, device=dev),
            "oval": torch.empty(R, NT, KMAX, dtype=f32, device=dev),
            "buf": torch.empty(R, BLOCK_SIZE_TRUNC, dtype=f32, device=dev),
            "kup": torch.empty(R, dtype=i32, device=dev),
            "pup": torch.empty(R, dtype=f32, device=dev),
            "ruta": torch.empty(R, dtype=i32, device=dev),
        }
        _espacios[clave] = e
    return e


def _tabla(dev: torch.device) -> torch.Tensor:
    t = _tablas.get(dev.index)
    if t is None:
        t = torch.tensor(_NORMAL_CDF_TO_SIGMA_TABLE, dtype=torch.float32, device=dev)
        _tablas[dev.index] = t
    return t


def rutas(dev: torch.device) -> torch.Tensor:
    """[len(RUTAS)] int32 en la placa: filas por ruta desde el arranque."""
    c = _rutas_gpu.get(dev.index)
    if c is None:
        c = torch.zeros(len(RUTAS), dtype=torch.int32, device=dev)
        _rutas_gpu[dev.index] = c
    return c


def aplicar(logits: torch.Tensor, k: torch.Tensor,
            p: torch.Tensor | None) -> torch.Tensor:
    """La mascara de ``apply_top_k_top_p_triton(logits, k, p)`` (en el lugar).
    ``logits`` [R, V] fp32 contiguo en la ultima dimension, ``k`` [R] (filas con k
    fuera de 1..KMAX van a upstream), ``p`` [R] o None. Deja ``ruta`` por fila en el
    espacio de la placa (lo lee la prueba)."""
    R, V = logits.shape
    dev = logits.device
    NT = triton.cdiv(V, BLOCK_SIZE)
    NT_P2 = triton.next_power_of_2(NT)
    e = _espacio(dev, R, NT)
    kk = k.to(torch.int32).contiguous()
    pp = p.to(torch.float32).contiguous() if p is not None else None
    tabla = _tabla(dev)
    s0 = logits.stride(0)
    _compilados["estad"] = _sk103_estad[(R, NT)](
        logits, s0, e["tmax"], e["tmin"], e["tcnt"], e["trara"], e["fpos"], e["fval"],
        e["b0"], VOCAB_SIZE=V, NT=NT, BLOCK_SIZE=BLOCK_SIZE, KMAX_=KMAX,
        num_warps=NUM_WARPS)
    if pp is not None:
        _compilados["sumexp"] = _sk103_sumexp[(R, NT)](
            logits, s0, kk, pp, e["tcnt"], e["trara"], e["b0"], e["pexp"],
            VOCAB_SIZE=V, NT=NT, NT_P2=NT_P2, BLOCK_SIZE=BLOCK_SIZE, KMAX_=KMAX,
            num_warps=NUM_WARPS)
        _compilados["atipicos"] = _sk103_atipicos[(R, NT)](
            logits, s0, kk, pp, e["tcnt"], e["trara"], e["b0"], e["pexp"], e["pout"],
            e["cout"], e["oval"], tabla, VOCAB_SIZE=V, NT=NT, NT_P2=NT_P2,
            BLOCK_SIZE=BLOCK_SIZE, KMAX_=KMAX, num_warps=NUM_WARPS)
    _compilados["resolver"] = _sk103_resolver[(R,)](
        logits, s0, kk, pp if pp is not None else kk, e["kup"], e["pup"], e["ruta"],
        rutas(dev), e["tmax"], e["tmin"], e["tcnt"], e["trara"], e["fpos"], e["fval"],
        e["b0"], e["pexp"], e["pout"], e["cout"], e["oval"], e["buf"], tabla,
        VOCAB_SIZE=V, NT=NT, NT_P2=NT_P2, KMAX_=KMAX,
        BLOCK_SIZE=BLOCK_SIZE, BLOCK_SIZE_TRUNC=BLOCK_SIZE_TRUNC, HAS_P=pp is not None,
        MASK_VALUE=float("-inf"), num_warps=NUM_WARPS)
    return apply_top_k_top_p_triton(logits, e["kup"][:R],
                                    e["pup"][:R] if pp is not None else None)


def en_alcance(logits: torch.Tensor, k_np: np.ndarray) -> bool:
    """Lo que se decide sin leer la placa: si no, el lote entero va a upstream."""
    return (logits.is_cuda and logits.dtype == torch.float32 and logits.ndim == 2
            and logits.shape[0] >= FILAS_MIN and logits.stride(1) == 1
            and bool((k_np > 0).all()) and bool((k_np <= KMAX).all()))


def _linea(dev: torch.device) -> None:
    c = rutas(dev).tolist()
    log.warning("[Q4 TOPK SK-103] llamadas %d, lotes enteros a upstream %d; filas por "
                "ruta: %s", _cuenta["llamadas"], _cuenta["upstream_lote"],
                " ".join(f"{n}={v}" for n, v in zip(RUTAS, c)))


def instalar() -> None:
    """Con ``VLLM_Q4_TOPK_SK=1``: ``SamplingStates.apply_top_k_top_p`` pasa por SK-103
    (cadena y arbol); sin la opcion no cambia nada."""
    global _instalado
    if not ACTIVO or _instalado:
        return
    from vllm.v1.worker.gpu.sample import states as sst

    def apply_top_k_top_p(self, logits, expanded_idx_mapping, idx_mapping_np):
        top_k, top_p = self.get_top_k_top_p(expanded_idx_mapping, idx_mapping_np)
        if top_k is None and top_p is None:
            return logits
        _cuenta["llamadas"] += 1
        if top_k is None or not en_alcance(logits, self.top_k.np[idx_mapping_np]):
            _cuenta["upstream_lote"] += 1
            out = sst.apply_top_k_top_p(logits, top_k, top_p)
        else:
            out = aplicar(logits, top_k, top_p)
        if _cuenta["llamadas"] % INFORME == 1:
            _linea(logits.device)
        return out

    sst.SamplingStates.apply_top_k_top_p = apply_top_k_top_p
    _instalado = True
    log.warning("[Q4 TOPK SK-103] instalado: top-k/top-p del muestreo con grilla "
                "ancha (top_k de 1 a %d; el resto, upstream)", KMAX)
