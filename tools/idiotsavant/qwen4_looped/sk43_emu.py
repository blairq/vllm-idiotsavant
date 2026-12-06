"""Emulacion numpy de sk43_router: la especificacion del kernel.

sk43_router (vllm/idiotsavant/kernels/cuda/sk43_router.cu) es el router del MoE de
Qwen4 en un lanzamiento: la GEMV de los 256 expertos y de la compuerta del experto
compartido, el top-8, los pesos y los indices que piden los dos lanzamientos
moe_wna16_marlin_gemm con el compartido fundido como experto 256 (9 filas por token).
Esta emulacion hace las mismas operaciones en el mismo orden.

Paso de la emulacion   Parte del .cu            Precision
---------------------  -----------------------  ---------------------------------------
`logits`               fase 1 (GEMV)            fp16 -> fp32 exacto; productos fp32
                                                exactos (22 bits); sumas fp32 al mas
                                                cercano en el orden del kernel.
                                                BIT A BIT igual al kernel
`claves`, `elegir`     fase 2, top-8            entero: clave de 40 bits y rango por
                                                conteo. BIT A BIT
`pesos`                fase 2, pesos y          fp32, mismas operaciones y orden. El
                       compuerta                kernel usa ex2 y rcp aproximadas: ahi
                                                difiere en unos pocos ulp (TOL_PESO)
`indices`              fase 3                   entero. BIT A BIT

Por que `logits` es bit a bit: x y w son fp16 (11 bits significativos), asi que cada
producto tiene a lo sumo 22 bits y es exacto en fp32 (el menor no nulo es 2^-48: no
hay subnormales). Entonces fma.rn(a, b, c) = redondear(a*b + c) es lo mismo que una
suma fp32 del producto exacto, que es lo que hace numpy en float32. El orden es el
del kernel: 8 acumuladores por hilo (uno por posicion dentro de cada grupo de 8
valores), arbol ((0+1)+(2+3))+((4+5)+(6+7)) y reduccion del warp con xor 16, 8, 4,
2, 1.

El top-8 se decide sobre los logits (no sobre las probabilidades): la clave ordena
como fp32 con +0 = -0 y, a igualdad, gana el experto de indice menor. Los pesos son
el softmax sobre los 256 renormalizado sobre los 8 elegidos (norm_topk_prob, que en
Qwen4 queda en su valor por defecto, True): el denominador de 256 se cancela y queda
w_k = exp(l_k - l_0) / sum_j exp(l_j - l_0), con l_0 el mayor. El slot 8 es el
experto compartido: id 256 y peso sigmoid(x . w[256]), sin renormalizar.

Los indices son los de moe_align_block_size(topk_ids [M][9], 16, 257) con las filas
de cada experto en orden creciente de indice plano (fila * 9 + slot).
"""

from typing import NamedTuple

import numpy as np

ANCHO, EXPERTOS, TOPK, SLOTS = 2048, 256, 8, 9
FILAS_MAX = 36
BLOQUE = 16
PARES = FILAS_MAX * TOPK
CAP_ORDEN, CAP_EID = 4192, 262
SIN_FILA = 0xFFFF
LOG2E = np.uint32(0x3FB8AA3B).view(np.float32)
UNO = np.float32(1)
MIN_NORMAL = np.float32(2.0**-126)
# Cota del desacuerdo kernel-emulacion en topk_w (pesos <= 1): ex2 y rcp aproximadas.
# Estimada, no medida en GPU: el fuente corrido en CPU (otra libm) queda a 6e-8.
TOL_PESO = 2e-6


class Salida(NamedTuple):
    topk_ids: np.ndarray  # [M][9] int32
    topk_w: np.ndarray  # [M][9] fp32
    sorted_ids: np.ndarray  # [4192] int32
    expert_ids: np.ndarray  # [262] int32
    npp: int
    logits: np.ndarray  # [M][257] fp32


def _ftz(a):
    """Lo que hace .ftz con un resultado subnormal: cero."""
    return np.where(np.abs(a) < MIN_NORMAL, np.float32(0), a).astype(np.float32)


def logits(x, w):
    """Fase 1. x fp16 [M][2048], w fp16 [257][2048] -> logits fp32 [M][257]."""
    x = np.ascontiguousarray(x, dtype=np.float16)
    w = np.ascontiguousarray(w, dtype=np.float16)
    m = x.shape[0]
    if x.shape != (m, ANCHO) or w.shape != (EXPERTOS + 1, ANCHO):
        raise ValueError(f"formas {x.shape} y {w.shape}")
    if not 1 <= m <= FILAS_MAX:
        raise ValueError(f"M = {m}: el kernel es de 1 a {FILAS_MAX} filas")
    # [fila, experto, lane, carga de 16 bytes, posicion]
    xf = x.astype(np.float32).reshape(m, 1, 32, 8, 8)
    wf = w.astype(np.float32).reshape(1, EXPERTOS + 1, 32, 8, 8)
    acc = xf[:, :, :, 0] * wf[:, :, :, 0]
    for i in range(1, 8):
        acc = acc + xf[:, :, :, i] * wf[:, :, :, i]
    s = ((acc[..., 0] + acc[..., 1]) + (acc[..., 2] + acc[..., 3])) + (
        (acc[..., 4] + acc[..., 5]) + (acc[..., 6] + acc[..., 7])
    )
    lane = np.arange(32)
    for paso in (16, 8, 4, 2, 1):
        s = s + s[..., lane ^ paso]
    return np.ascontiguousarray(s[..., 0])


def claves(lb):
    """Clave de 40 bits de cada experto. lb uint32 [M][256]: bits fp32 del logit."""
    lb = np.ascontiguousarray(lb, dtype=np.uint32)
    sg = (lb.view(np.int32) >> 31).view(np.uint32)
    c32 = (((lb & np.uint32(0x7FFFFFFF)) ^ sg) - sg) ^ np.uint32(0x80000000)
    desempate = (EXPERTOS - 1 - np.arange(EXPERTOS)).astype(np.uint64)
    return (c32.astype(np.uint64) << np.uint64(8)) | desempate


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
    le = np.ascontiguousarray(sel_lb, dtype=np.uint32).view(np.float32)
    z = np.ascontiguousarray(lb_comp, dtype=np.uint32).view(np.float32)
    k = np.arange(TOPK)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        e = _ftz(np.exp2((le - le[:, :1]) * LOG2E))
        suma = e
        for paso in (4, 2, 1):
            suma = suma + suma[:, k ^ paso]
        peso = _ftz(e * (UNO / suma))
        comp = _ftz(UNO / (_ftz(np.exp2(z * -LOG2E)) + UNO))
    return peso, comp


def indices(topk_ids):
    """Fase 3. topk_ids [M][9] -> (sorted_ids [4192], expert_ids [262], npp)."""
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
    pad = (cnt + (BLOQUE - 1)) & ~(BLOQUE - 1)
    ini = np.cumsum(pad) - pad
    tot = int(pad.sum())
    padm = (m + (BLOQUE - 1)) & ~(BLOQUE - 1)

    orden = np.full(CAP_ORDEN + 1, numel, dtype=np.int64)
    eid = np.full(CAP_EID + 1, -1, dtype=np.int64)
    destino = ini[np.minimum(s_id, EXPERTOS - 1)] + rk
    orden[np.where(valido, destino, CAP_ORDEN)] = fila * SLOTS + slot
    orden[np.where(experto < m, tot + experto, CAP_ORDEN)] = experto * SLOTS + TOPK
    nb, b0 = pad >> 4, ini >> 4
    for i in range(3):
        eid[np.where(i < nb, b0 + i, CAP_EID)] = experto
        eid[(tot >> 4) + i if i < (padm >> 4) else CAP_EID] = EXPERTOS
    return (
        orden[:CAP_ORDEN].astype(np.int32),
        eid[:CAP_EID].astype(np.int32),
        tot + padm,
    )


def sk43_router(x, w) -> Salida:
    """Lo que escribe el kernel. x fp16 [M][2048], w fp16 [257][2048]."""
    lg = logits(x, w)
    lb = lg.view(np.uint32)
    m = lg.shape[0]
    sel_id, sel_lb = elegir(lb[:, :EXPERTOS])
    peso, comp = pesos(sel_lb, lb[:, EXPERTOS])
    topk_ids = np.empty((m, SLOTS), dtype=np.int32)
    topk_ids[:, :TOPK] = sel_id
    topk_ids[:, TOPK] = EXPERTOS
    topk_w = np.empty((m, SLOTS), dtype=np.float32)
    topk_w[:, :TOPK] = peso
    topk_w[:, TOPK] = comp
    sorted_ids, expert_ids, npp = indices(topk_ids)
    return Salida(topk_ids, topk_w, sorted_ids, expert_ids, npp, lg)
