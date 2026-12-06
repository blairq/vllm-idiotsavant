"""Emulacion numpy de sk43bf_router: la especificacion del kernel.

sk43bf_router (vllm/idiotsavant/kernels/cuda/sk43bf_router.cu) es la copia bf16 de
sk43_router: el router del MoE de Qwen4 en un lanzamiento, con el experto compartido
como experto 256 (9 filas por token). Esta emulacion hace las mismas operaciones en
el mismo orden; todo sale BIT A BIT igual al kernel, sin tolerancia:

Paso de la emulacion   Parte del .cu            Precision
---------------------  -----------------------  ---------------------------------------
`logits`               fase 1 (GEMV)            bf16 -> fp32 exacto; mul/fma/add fp32
                                                con ftz, en el orden del kernel; el
                                                logit se redondea a bf16 (al par)
`claves`, `elegir`     fase 2, top-8            entero: clave de 24 bits y rango
`pesos`                fase 2, pesos y          fp32 con exp_det y rec_det (solo
                       compuerta                operaciones IEEE, las de sk40_emu)
`indices`              fase 3                   entero

numpy no tiene bf16: x y w son uint16 con los bits del bf16 (como sk41bf_emu). El
kernel se compila con --use_fast_math, asi que sus operaciones fp32 llevan .ftz: un
operando o un resultado subnormal vale cero. `_mul`, `_fma` y `_add` lo emulan;
exp_det y rec_det de sk40_emu no (sus argumentos estan acotados: |t| <= 80 y d >= 1,
y un intermedio subnormal adentro del polinomio pediria un r de menos de 1e-38).

El top-8 se decide sobre el logit bf16, como el fork (el router de vLLM devuelve bf16
y topk_softmax elige sobre eso): la clave ordena como fp32 con +0 = -0 y, a igualdad,
gana el experto de indice menor. Los pesos son el softmax sobre los 256
renormalizado sobre los 8 elegidos (norm_topk_prob = True en Qwen4): el denominador
de 256 se cancela y queda w_k = e_k / sum_j e_j, e_k = exp(l_k - l_0), l_0 el mayor.
El slot 8 es el compartido: id 256 y peso sigmoide(z), z el logit bf16 de la
compuerta, sin renormalizar.

Los indices son los de moe_align_block_size(topk_ids [M][9], B, 257) con las filas de
cada experto en orden creciente de indice plano (fila * 9 + slot). Solo la parte
valida: sorted_ids[:npp] y expert_ids[:npp // B].
"""

from typing import NamedTuple

import numpy as np
from sk40_emu import exp_det, fma32, rec_det

ANCHO, EXPERTOS, TOPK, SLOTS = 2048, 256, 8, 9
FILAS_MAX = 36
ANCHO_LG = 264
PARES = FILAS_MAX * TOPK
CAP_ORDEN, CAP_EID = 4192, 272
SIN_FILA = 0xFFFF
F32 = np.float32
MIN_NORMAL = F32(2.0**-126)


class Salida(NamedTuple):
    topk_ids: np.ndarray  # [M][9] int32
    topk_w: np.ndarray  # [M][9] fp32
    sorted_ids: np.ndarray  # [npp] int32
    expert_ids: np.ndarray  # [npp // B] int32
    npp: int
    logits: np.ndarray  # [M][257] uint32: bits fp32 del logit redondeado a bf16


def a_f32(b):
    """bits bf16 (uint16) -> fp32."""
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(F32)


def a_bf16_bits32(x):
    """fp32 -> fp32 redondeado a bf16 al par, en bits (uint32), como el kernel."""
    u = np.ascontiguousarray(x, F32).view(np.uint32)
    return (u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)


def _ftz(a):
    a = np.asarray(a, F32)
    return np.where(np.abs(a) < MIN_NORMAL, F32(0) * a, a).astype(F32)


def _mul(a, b):
    with np.errstate(over="ignore", under="ignore"):
        return _ftz(_ftz(a) * _ftz(b))


def _fma(a, b, c):
    return _ftz(fma32(_ftz(a), _ftz(b), _ftz(c)))


def _add(a, b):
    with np.errstate(over="ignore"):
        return _ftz(_ftz(a) + _ftz(b))


def logits(x, w):
    """Fase 1. x [M][2048] y w [257][2048] bits bf16 -> uint32 [M][257]."""
    x = np.ascontiguousarray(x, dtype=np.uint16)
    w = np.ascontiguousarray(w, dtype=np.uint16)
    m = x.shape[0]
    if x.shape != (m, ANCHO) or w.shape != (EXPERTOS + 1, ANCHO):
        raise ValueError(f"formas {x.shape} y {w.shape}")
    if not 1 <= m <= FILAS_MAX:
        raise ValueError(f"M = {m}: el kernel es de 1 a {FILAS_MAX} filas")
    # [fila, experto, lane, carga de 16 bytes, posicion]
    xf = a_f32(x).reshape(m, 1, 32, 8, 8)
    wf = a_f32(w).reshape(1, EXPERTOS + 1, 32, 8, 8)
    acc = _mul(xf[:, :, :, 0], wf[:, :, :, 0])
    for i in range(1, 8):
        acc = _fma(xf[:, :, :, i], wf[:, :, :, i], acc)
    s = _add(
        _add(_add(acc[..., 0], acc[..., 1]), _add(acc[..., 2], acc[..., 3])),
        _add(_add(acc[..., 4], acc[..., 5]), _add(acc[..., 6], acc[..., 7])),
    )
    lane = np.arange(32)
    for paso in (16, 8, 4, 2, 1):
        s = _add(s, s[..., lane ^ paso])
    return a_bf16_bits32(s[..., 0])


def claves(lb):
    """Clave de 24 bits de cada experto. lb uint32 [M][256]: bits del logit bf16."""
    h = (np.asarray(lb, np.uint32) >> 16).astype(np.int64)
    mag = h & 0x7FFF
    sv = np.where(h >> 15 == 1, -mag, mag) + 0x8000
    desempate = EXPERTOS - 1 - np.arange(EXPERTOS)
    return ((sv & 0xFFFF) << 8 | desempate).astype(np.uint32)


def elegir(lb):
    """Fase 2, top-8 entero. Devuelve (ids uint32 [M][8], bits de sus logits)."""
    lb = np.ascontiguousarray(lb, dtype=np.uint32)
    m = lb.shape[0]
    c = claves(lb)
    rango = (c[:, None, :] > c[:, :, None]).sum(-1)
    slot = np.minimum(rango, TOPK)
    filas = np.arange(m)[:, None]
    sel_id = np.zeros((m, TOPK + 1), dtype=np.uint32)
    sel_lb = np.zeros((m, TOPK + 1), dtype=np.uint32)
    sel_id[filas, slot] = np.arange(EXPERTOS, dtype=np.uint32)
    sel_lb[filas, slot] = lb
    return sel_id[:, :TOPK], sel_lb[:, :TOPK]


def pesos(sel_lb, lb_comp):
    """Fase 2, pesos de los 8 y compuerta. Bits fp32 -> (fp32 [M][8], fp32 [M])."""
    le = np.ascontiguousarray(sel_lb, dtype=np.uint32).view(F32)
    zneg = (
        np.ascontiguousarray(lb_comp, dtype=np.uint32) ^ np.uint32(0x80000000)
    ).view(F32)
    k = np.arange(TOPK)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        e = exp_det(_ftz(_ftz(le) - _ftz(le[:, :1])))
        suma = e
        for paso in (4, 2, 1):
            suma = _add(suma, suma[:, k ^ paso])
        peso = _mul(e, rec_det(suma))
        comp = rec_det(_add(F32(1), exp_det(zneg)))
    return peso, comp


def indices(topk_ids, lb):
    """Fase 3. topk_ids [M][9], B = 1 << lb -> (sorted_ids, expert_ids, npp)."""
    bloque = 1 << lb
    topk_ids = np.asarray(topk_ids, dtype=np.int64)
    m = topk_ids.shape[0]
    numel = m * SLOTS
    p = np.arange(PARES)
    fila, slot = p >> 3, p & 7
    valido = fila < m
    s_id = np.where(valido, topk_ids[np.minimum(fila, m - 1), slot], SIN_FILA)
    experto = np.arange(EXPERTOS)
    cnt = (s_id[None, :] == experto[:, None]).sum(1)
    rk = ((s_id[None, :] == s_id[:, None]) & (p[None, :] < p[:, None])).sum(1)
    pad = (cnt + (bloque - 1)) & ~(bloque - 1)
    ini = np.cumsum(pad) - pad
    tot = int(pad.sum())
    padm = (m + (bloque - 1)) & ~(bloque - 1)

    orden = np.full(CAP_ORDEN + 1, numel, dtype=np.int64)
    eid = np.full(CAP_EID + 1, -1, dtype=np.int64)
    destino = ini[np.minimum(s_id, EXPERTOS - 1)] + rk
    orden[np.where(valido, destino, CAP_ORDEN)] = fila * SLOTS + slot
    orden[np.where(experto < m, tot + experto, CAP_ORDEN)] = experto * SLOTS + TOPK
    nb, b0 = pad >> lb, ini >> lb
    for i in range(5):
        eid[np.where(i < nb, b0 + i, CAP_EID)] = experto
        eid[(tot >> lb) + i if i < (padm >> lb) else CAP_EID] = EXPERTOS
    total = tot + padm
    return (
        orden[:total].astype(np.int32),
        eid[: total >> lb].astype(np.int32),
        total,
    )


def sk43bf_router(x, w, lb=3) -> Salida:
    """Lo que escribe el kernel. x [M][2048], w [257][2048] bits bf16 (uint16)."""
    lg = logits(x, w)
    m = lg.shape[0]
    sel_id, sel_lb = elegir(lg[:, :EXPERTOS])
    peso, comp = pesos(sel_lb, lg[:, EXPERTOS])
    topk_ids = np.empty((m, SLOTS), dtype=np.int32)
    topk_ids[:, :TOPK] = sel_id
    topk_ids[:, TOPK] = EXPERTOS
    topk_w = np.empty((m, SLOTS), dtype=F32)
    topk_w[:, :TOPK] = peso
    topk_w[:, TOPK] = comp
    sorted_ids, expert_ids, npp = indices(topk_ids, lb)
    return Salida(topk_ids, topk_w, sorted_ids, expert_ids, npp, lg)
