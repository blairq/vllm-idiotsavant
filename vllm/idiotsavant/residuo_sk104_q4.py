# SPDX-License-Identifier: Apache-2.0
"""SK-104: la hoja contra el residuo del bloque (``VLLM_Q4_ARBOL_RESIDUO``, etapa T2 de
la fila 81 de DECISIONES) en dos lanzamientos, en lugar de las ~60 operaciones de
torch de ``residuo_q4.aceptar_residuo``. Esa version queda como referencia: la prueba
de placa compara las dos paso a paso.

Las cuentas son las mismas, en el mismo orden, para cada pedido que corta en un nodo
del que cuelga una hoja (``corte & hay & ~cierra & T > 0``). Los demas solo reciben
``L`` y su cuenta de ``desc``.

- ``_sk104_filas`` (pedido x fila; las que no hacen falta salen enseguida). Recorre
  una vez cada fila que hace falta:
  - las del objetivo 0..tau y la de la hoja L;
  - las del borrador 0..min(tau, K - 1), divididas por T con ``div_rn``, como el ``/``
    de torch.
  Por fila deja el maximo y la suma de exp(x - maximo), con el maximo acumulado
  (``logsumexp`` = maximo + log(suma)). De las filas tau y L deja ademas las
  posiciones de los valores > -inf en orden de vocabulario, hasta ``CAP``. Con min_p
  y top_k quedan a lo sumo k valores.
- ``_sk104_paso`` (pedido):
  - p_tau, con los mismos min(.) por paso;
  - Z = suma de max(P - q, 0) sobre esas posiciones. Fuera de ellas P = 0 y el
    termino es 0 exacto;
  - q1, q'(x2), r(x2), la uniforme de ``residuo_q4.uniforme`` (misma clave) y la
    prueba de aceptacion;
  - el remuestreo de max(r - q', 0): con r > 0, que pide P > 0, solo en esas
    posiciones;
  - el bono sobre los finitos de la fila L.
  Los dos Gumbel usan ``gumbel_noised_argmax`` de upstream con las mismas claves, el
  mismo valor por token y el ruido de esa funcion. Escribe ``sampled``, ``num``, la
  aceptacion, L, d y ``desc`` como la referencia.

Si una fila tau o L tiene mas de ``CAP`` finitos (sin min_p ni top_k) el paso la
recorre entera, de a ``CAP``: es lento pero da lo mismo.

Fuera de alcance va a la referencia tal cual:
- logits del objetivo que no son fp32 en la placa;
- ultima dimension no contigua;
- otro vocabulario en el borrador;
- ``use_fp64``.

Diferencias admitidas contra la referencia. Las sumas (Z, logsumexp, la suma del
softmax) van en otro orden, asi que los valores difieren en los ultimos bits. Por eso
una decision puede cambiar en dos casos:
- u * q'(x2) a un bit de r(x2);
- un empate en el argmax del remuestreo.
La prueba de placa (``tests/idiotsavant/test_residuo_sk104_q4.py``) cuenta cada
diferencia y falla con cualquier otra.

Contratos de punto flotante del PTX que genera Triton (lineas ``// PTX-FP`` de abajo,
``tools/idiotsavant/ptx_sin_fp.py``): se escriben con lo medido en la primera corrida
de la prueba de placa (17-12, eee7953d4e).

Las conversiones salen de la libreria de CUDA (libdevice), que esta usa para exp y
log como el ``exp`` y el ``log`` de torch, y de ``tl.rand``. Por el codigo (no se
reviso instruccion por instruccion):
- el exp redondea x / ln 2 a entero con un ``cvt.rni``, uno por exp;
- el log pasa el exponente a float, uno por log;
- ``tl.rand`` pasa el entero de philox a float.

``filas``: 34 = 2 pasadas (objetivo y borrador) x (16 exp por hilo, por 4096
valores en 256 hilos, + 1 exp del reescalado).

``paso``: unas 41:
- 11 exp: P y q de 2 valores por hilo (256 en 128 hilos) en la suma de Z y en el
  remuestreo, mas q1, q(x2) y P(x2);
- 15 log: 6 x 2 del p_tau, 1 del logsumexp de tau y 2 de log(max(r - q', 0));
- unas 5 de ``tl.rand``: la uniforme y el ruido de los dos Gumbel.

Comparaciones: maximos, maximos con 0, mascaras de -inf y los ``where``.
Aritmetica: las sumas de exp, los productos y divisiones (``div_rn``) y los
polinomios de exp y log de libdevice.

// PTX-FP _sk104_filas: aritmetica=388 conversion=34 comparacion=37
// PTX-FP _sk104_paso: aritmetica=613 conversion=41 comparacion=188

Con ``unica`` (``VLLM_Q4_ARBOL_HOJA_UNICA``, ``hoja_unica_q4``; constante de
compilacion ``UNICA``: apagada, el PTX de ``_sk104_paso`` es el de siempre) el paso
trata como propuesta determinista delta(x2) una hoja distinta del token de la cadena
con logit -inf en la fila del borrador: q'(x2) = 1 en la prueba de aceptacion, que
queda u <= r(x2), y q' = delta(x2) en el remuestreo (r sin x2). Suma una carga del
logit de x2, una comparacion con -inf, los ``where`` de q' y dos contadores
(``_contador`` 3 y 4: evaluadas y aceptadas). Contrato de esa variante (medido en la
primera corrida de la prueba de placa con la opcion, cb06bc9fbf: las mismas
aritmetica y conversion que ``_sk104_paso`` y 6 comparaciones mas):

// PTX-FP _sk104_paso_unica: aritmetica=613 conversion=41 comparacion=194
"""

from __future__ import annotations

import logging
from contextlib import nullcontext

import torch

from vllm.idiotsavant import residuo_q4
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax

log = logging.getLogger(__name__)

CAP = 256  # finitos por fila que se guardan (con top_k 20 sobran)
BLK = 4096  # bloque de la pasada por fila
TMAX = 64

INFORME = 256  # llamadas entre lineas del contador (cada una lee la placa)

_compilados: dict = {}
_cuenta = {"kernel": 0, "torch": 0}
_contador: dict = {}  # por placa: [pedidos con hoja en el corte, tau densas, L densas]
_precompilado: set = set()


@triton.jit
def _estado(r, num_ptr, padre_ptr, padre_s0, idx_ptr, temp_ptr, pos_ptr,
            T: tl.constexpr, TP: tl.constexpr):
    """Lo de ``aceptar_residuo`` antes del paso: tau, c, hay hoja, L, slot,
    temperatura, base, corte y cierre."""
    tau = tl.load(num_ptr + r).to(tl.int32) - 1
    f = tl.arange(0, TP)
    m = f < T
    pa = tl.load(padre_ptr + r * padre_s0 + f, mask=m, other=-2).to(tl.int32)
    cad = (m & ((pa == f - 1) | (f == 0))).to(tl.int32)
    c = tl.sum(cad, axis=0)
    hoja = m & (pa == tau) & (cad == 0)
    nh = tl.sum(hoja.to(tl.int32), axis=0)
    L = tl.min(tl.where(hoja, f, TP), axis=0)
    L = tl.where(nh > 0, L, 0)
    sl = tl.load(idx_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + sl).to(tl.float32)
    base = tl.load(pos_ptr + r * T).to(tl.int64)
    corte = tau < c - 1
    cierra = (base + tau + 2) % 4 == 0
    return tau, nh > 0, L, sl, temp, base, corte, cierra


@triton.jit
def _pasada(fila_ptr, V, tq, comprime, pos_out_ptr, DIVIDE: tl.constexpr,
            CAP_: tl.constexpr, BLK_: tl.constexpr):
    """Una pasada por la fila: maximo, suma de exp(x - maximo) y, si ``comprime``,
    las posiciones de los finitos (hasta CAP_) y cuantos son."""
    ar = tl.arange(0, BLK_)
    m_run = tl.full([], float("-inf"), tl.float32)
    s_run = tl.full([], 0.0, tl.float32)
    cnt = tl.full([], 0, tl.int32)
    for b in range(0, V, BLK_):
        offs = b + ar
        msk = offs < V
        x = tl.load(fila_ptr + offs, mask=msk, other=float("-inf")).to(tl.float32)
        if DIVIDE:
            x = tl.div_rn(x, tq)
        m_new = tl.maximum(m_run, tl.max(x, axis=0))
        sb = tl.sum(tldevice.exp(x - m_new), axis=0)
        s_run = tl.where(m_new > float("-inf"),
                         s_run * tldevice.exp(m_run - m_new) + sb, s_run)
        m_run = m_new
        fin = (x > float("-inf")).to(tl.int32)
        nb = tl.sum(fin, axis=0)
        if comprime & (nb > 0):
            slot = cnt + tl.cumsum(fin, axis=0) - 1
            tl.store(pos_out_ptr + slot, offs, mask=(fin > 0) & (slot < CAP_))
        cnt += nb
    return m_run, s_run, cnt


@triton.jit
def _sk104_filas(tgt_ptr, tgt_s0, dr_ptr, dr_s0, dr_s1, num_ptr, padre_ptr, padre_s0,
                 idx_ptr, temp_ptr, pos_ptr, max_ptr, sum_ptr, cnt_ptr, lista_ptr, V,
                 T: tl.constexpr, TP: tl.constexpr, K: tl.constexpr,
                 CAP_: tl.constexpr, BLK_: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1)
    tau, hay, L, sl, temp, base, corte, cierra = _estado(
        r, num_ptr, padre_ptr, padre_s0, idx_ptr, temp_ptr, pos_ptr, T, TP)
    if (corte & hay & (cierra == 0) & (temp > 0.0)) == 0:
        return
    NW = T + K
    if j < T:
        if (j > tau) & (j != L):
            return
        comprime = (j == tau) | (j == L)
        ranura = tl.where(j == tau, 0, 1)
        fila_t = tgt_ptr + (r * T + j).to(tl.int64) * tgt_s0
        m, s, n = _pasada(fila_t, V, temp, comprime,
                          lista_ptr + (r * 2 + ranura).to(tl.int64) * CAP_,
                          DIVIDE=False, CAP_=CAP_, BLK_=BLK_)
        if comprime:
            tl.store(cnt_ptr + r * 2 + ranura, n)
    else:
        i = j - T
        if i > tl.minimum(tau, K - 1):
            return
        fila_d = dr_ptr + sl * dr_s0 + i.to(tl.int64) * dr_s1
        m, s, n = _pasada(fila_d, V, temp, j < 0, lista_ptr, DIVIDE=True, CAP_=CAP_,
                          BLK_=BLK_)
    tl.store(max_ptr + r * NW + j, m)
    tl.store(sum_ptr + r * NW + j, s)


@triton.jit
def _posiciones(b, ar, n, denso, lista_ptr, V, CAP_: tl.constexpr):
    """Las posiciones del bloque b: de la lista de finitos o, si la fila es densa,
    el vocabulario de a CAP_."""
    pd = b * CAP_ + ar
    pc = tl.load(lista_ptr + ar, mask=(ar < n) & (denso == 0), other=0)
    return tl.where(denso, pd, pc), tl.where(denso, pd < V, ar < n)


@triton.jit
def _p_q(fila_t, fila_d, p, mk, lt, log_tau, tq, md, sd):
    """P = p_tau * p(.) y q(.) en las posiciones p, con las cuentas de la referencia:
    exp((lg - lse) + log_tau) y el softmax de torch, exp(x - max) / suma."""
    lg = tl.load(fila_t + p, mask=mk, other=float("-inf"))
    dv = tl.div_rn(tl.load(fila_d + p, mask=mk, other=float("-inf")).to(tl.float32),
                   tq)
    return tldevice.exp(lg - lt + log_tau), tl.div_rn(tldevice.exp(dv - md), sd)


@triton.jit
def _sk104_paso(tgt_ptr, tgt_s0, dr_ptr, dr_s0, dr_s1, ds_ptr, num_ptr, smp_ptr, smp_s0,
                n_cols, padre_ptr, padre_s0, idx_ptr, temp_ptr, seed_ptr, pos_ptr,
                max_ptr, sum_ptr, cnt_ptr, lista_ptr, acepta_ptr, l_ptr, d_ptr,
                desc_ptr, cont_ptr, V, T: tl.constexpr, TP: tl.constexpr,
                K: tl.constexpr, NI: tl.constexpr, CAP_: tl.constexpr,
                SAL_U: tl.constexpr, SAL_REM: tl.constexpr, SAL_BONO: tl.constexpr,
                UNICA: tl.constexpr = False):
    r = tl.program_id(0)
    tau, hay, L, sl, temp, base, corte, cierra = _estado(
        r, num_ptr, padre_ptr, padre_s0, idx_ptr, temp_ptr, pos_ptr, T, TP)
    tl.store(l_ptr + r, L.to(tl.int64))
    tl.store(desc_ptr + r, (corte & hay & cierra & (temp > 0.0)).to(tl.int64))
    tl.store(acepta_ptr + r, tl.full([], 0, tl.int8))
    tl.store(d_ptr + r, tl.full([], 0, tl.int64))
    if (corte & hay & (cierra == 0) & (temp > 0.0)) == 0:
        return
    NW = T + K
    tq = temp
    fila0 = r * T
    # p_tau: min(p_{i-1} * p(X_i) / q(X_i), 1) en log, filas 0..tau-1
    log_p = tl.full([], 0.0, tl.float32)
    log_tau = tl.full([], 0.0, tl.float32)
    for i in tl.static_range(NI):
        en_r = i < tau
        x = tl.maximum(tl.load(ds_ptr + fila0 + i + 1).to(tl.int64), 0)
        lse_t = tl.load(max_ptr + r * NW + i, mask=en_r, other=0.0) + tldevice.log(
            tl.maximum(tl.load(sum_ptr + r * NW + i, mask=en_r, other=1.0), 1e-30))
        lse_d = tl.load(max_ptr + r * NW + T + i, mask=en_r, other=0.0) + tldevice.log(
            tl.maximum(tl.load(sum_ptr + r * NW + T + i, mask=en_r, other=1.0), 1e-30))
        lp = tl.load(tgt_ptr + (fila0 + i).to(tl.int64) * tgt_s0 + x, mask=en_r, other=0.0) - lse_t
        lq = tl.div_rn(tl.load(dr_ptr + sl * dr_s0 + i * dr_s1 + x, mask=en_r, other=0.0).to(tl.float32),
                       tq) - lse_d
        cand_lp = log_p + lp - lq
        cand_lp = tl.where(cand_lp == cand_lp, cand_lp, -1e30)
        log_p = tl.where(en_r, tl.minimum(cand_lp, 0.0), log_p)
        log_tau = tl.where(tau == i + 1, log_p, log_tau)
    tix = tl.minimum(tau, K - 1)
    lt = tl.load(max_ptr + r * NW + tau) + tldevice.log(tl.load(sum_ptr + r * NW + tau))
    md = tl.load(max_ptr + r * NW + T + tix)
    sd = tl.load(sum_ptr + r * NW + T + tix)
    fila_t = tgt_ptr + (fila0 + tau).to(tl.int64) * tgt_s0
    fila_d = dr_ptr + sl * dr_s0 + tix.to(tl.int64) * dr_s1
    lista_t = lista_ptr + (r * 2).to(tl.int64) * CAP_
    n_t = tl.load(cnt_ptr + r * 2)
    denso = n_t > CAP_
    nblk = tl.where(denso, tl.cdiv(V, CAP_), 1)
    ar = tl.arange(0, CAP_)
    # Z = suma de max(P - q, 0)
    Z = tl.full([], 0.0, tl.float32)
    for b in range(0, nblk):
        p, mk = _posiciones(b, ar, n_t, denso, lista_t, V, CAP_)
        P, q = _p_q(fila_t, fila_d, p, mk, lt, log_tau, tq, md, sd)
        Z += tl.sum(tl.where(mk, tl.maximum(P - q, 0.0), 0.0), axis=0)
    Zc = tl.maximum(Z, 1e-30)
    x1 = tl.maximum(tl.load(ds_ptr + fila0 + tl.minimum(tau + 1, T - 1)).to(tl.int64),
                    0)
    x2 = tl.maximum(tl.load(ds_ptr + fila0 + L).to(tl.int64), 0)
    q1 = tl.div_rn(tldevice.exp(
        tl.div_rn(tl.load(fila_d + x1).to(tl.float32), tq) - md), sd)
    qx2 = tl.div_rn(tldevice.exp(
        tl.div_rn(tl.load(fila_d + x2).to(tl.float32), tq) - md), sd)
    den = tl.maximum(1.0 - q1, 1e-30)
    qp2 = tl.div_rn(tl.where(x2 == x1, 0.0, qx2), den)
    if UNICA:
        # la hoja determinista (hoja_unica_q4): x2 != x1 y con logit -inf en el
        # borrador filtrado (no pudo salir del sorteo): propuesta delta(x2), se
        # acepta con r(x2) y el remuestreo es r sin x2
        det = (x2 != x1) & (tl.load(fila_d + x2).to(tl.float32) == float("-inf"))
        activa = (Z > 0.0) & (det | ((q1 < 1.0) & (qp2 > 0.0)))
        qp2 = tl.where(det, 1.0, qp2)
    else:
        activa = (Z > 0.0) & (q1 < 1.0) & (qp2 > 0.0)
    P2 = tldevice.exp(tl.load(fila_t + x2) - lt + log_tau)
    r_x2 = tl.div_rn(tl.maximum(P2 - qx2, 0.0), Zc)
    seed = tl.load(seed_ptr + sl)
    pos_hoja = base + tau + 1
    u = tl.maximum(tl.rand(seed, pos_hoja + SAL_U), 4.6566127342e-10)
    acepta = activa & (u * qp2 <= r_x2)
    # remuestreo: Gumbel de log(max(r - q', 0)), solo si se rechaza la hoja
    mejor = tl.full([], float("-inf"), tl.float32)
    y = tl.full([], 0, tl.int64)
    pos_rem = base + tau + SAL_REM
    n_rem = tl.where(activa & (acepta == 0), nblk, 0)
    for b in range(0, n_rem):
        p, mk = _posiciones(b, ar, n_t, denso, lista_t, V, CAP_)
        P, q = _p_q(fila_t, fila_d, p, mk, lt, log_tau, tq, md, sd)
        rv = tl.div_rn(tl.maximum(P - q, 0.0), Zc)
        qp = tl.div_rn(tl.where(p.to(tl.int64) == x1, 0.0, q), den)
        if UNICA:
            qp = tl.where(det, tl.where(p.to(tl.int64) == x2, 1.0, 0.0), qp)
        res2 = tl.maximum(rv - qp, 0.0)
        log2 = tl.where(res2 > 0.0, tldevice.log(res2), float("-inf"))
        v, k = gumbel_noised_argmax(log2, p, mk, seed, pos_rem, temp,
                                    IS_DRAFTING=False, USE_FP64=False,
                                    APPLY_TEMPERATURE=False)
        tok = tl.sum(tl.where(ar == k, p, 0), axis=0).to(tl.int64)
        y = tl.where(v > mejor, tok, y)
        mejor = tl.maximum(mejor, v)
    # bono: Gumbel de la fila de la hoja, solo con la hoja aceptada
    lista_l = lista_ptr + (r * 2 + 1).to(tl.int64) * CAP_
    n_l = tl.load(cnt_ptr + r * 2 + 1)
    denso_l = n_l > CAP_
    fila_l = tgt_ptr + (fila0 + L).to(tl.int64) * tgt_s0
    n_bono = tl.where(acepta, tl.where(denso_l, tl.cdiv(V, CAP_), 1), 0)
    mejor_b = tl.full([], float("-inf"), tl.float32)
    bono = tl.full([], 0, tl.int64)
    for b in range(0, n_bono):
        p, mk = _posiciones(b, ar, n_l, denso_l, lista_l, V, CAP_)
        lg = tl.load(fila_l + p, mask=mk, other=float("-inf"))
        v, k = gumbel_noised_argmax(lg, p, mk, seed, pos_hoja + SAL_BONO, temp,
                                    IS_DRAFTING=False, USE_FP64=False,
                                    APPLY_TEMPERATURE=False)
        tok = tl.sum(tl.where(ar == k, p, 0), axis=0).to(tl.int64)
        bono = tl.where(v > mejor_b, tok, bono)
        mejor_b = tl.maximum(mejor_b, v)
    ty = smp_ptr.dtype.element_ty
    nuevo = tl.where(acepta, x2, y)
    tl.store(smp_ptr + r * smp_s0 + tau, nuevo.to(ty), mask=activa)
    tl.store(smp_ptr + r * smp_s0 + tau + 1, bono.to(ty),
             mask=acepta & (tau + 1 < n_cols))
    tl.store(num_ptr + r, (tau + 2).to(num_ptr.dtype.element_ty), mask=acepta)
    tl.store(acepta_ptr + r, acepta.to(tl.int8))
    # contador: pedidos con hoja en el corte, filas tau densas, filas L densas con
    # la hoja aceptada (las que recorren el vocabulario)
    tl.atomic_add(cont_ptr + 0, 1)
    tl.atomic_add(cont_ptr + 1, denso.to(tl.int64))
    tl.atomic_add(cont_ptr + 2, (acepta & denso_l).to(tl.int64))
    if UNICA:
        # hojas deterministas evaluadas (con un solo candidato vivo) y aceptadas
        tl.atomic_add(cont_ptr + 3, (activa & det).to(tl.int64))
        tl.atomic_add(cont_ptr + 4, (acepta & det).to(tl.int64))
    tl.store(d_ptr + r, tl.where(acepta, tau + 1, 0).to(tl.int64))


def en_alcance(target_logits: torch.Tensor, draft_logits: torch.Tensor | None, kw,
               T: int) -> bool:
    """Lo que resuelve SK-104 (sin leer la placa); lo demas va a la referencia."""
    return (draft_logits is not None and target_logits.is_cuda
            and target_logits.dtype == torch.float32 and target_logits.dim() == 2
            and target_logits.stride(1) == 1 and draft_logits.dim() == 3
            and draft_logits.stride(2) == 1
            and draft_logits.shape[2] == target_logits.shape[1]
            and draft_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and not kw.get("use_fp64", False) and 1 <= T <= TMAX)


def aceptar_residuo(rejection0, target_logits, draft_logits, draft_sampled,
                    cu_num_logits, pos, idx_mapping, padre, T: int, args, kw,
                    tramo=None, unica: bool = False):
    """``residuo_q4.aceptar_residuo`` por SK-104: mismos argumentos y mismas salidas
    (ver el docstring del modulo); fuera de alcance, la referencia. ``unica``: la
    hoja determinista (``hoja_unica_q4``; contadores 3 y 4 de ``_contador``)."""
    if not en_alcance(target_logits, draft_logits, kw, T):
        _cuenta["torch"] += 1
        return residuo_q4.aceptar_residuo(rejection0, target_logits, draft_logits,
                                          draft_sampled, cu_num_logits, pos,
                                          idx_mapping, padre, T, args, kw, tramo,
                                          unica=unica)
    if tramo is None:
        def tramo(nombre):
            return nullcontext()

    temperature, seeds = args[2], args[3]
    R = cu_num_logits.shape[0] - 1
    dev = target_logits.device
    if (target_logits.shape[0] != R * T or draft_sampled.numel() != R * T
            or padre.shape[1] != T or padre.shape[0] < R or pos.numel() != R * T):
        raise RuntimeError(
            f"residuo_sk104: paso de {R} pedidos de {T} filas con logits "
            f"{tuple(target_logits.shape)}, borrador {tuple(draft_sampled.shape)}, "
            f"padre {tuple(padre.shape)}, pos {tuple(pos.shape)}")
    if _cuenta["kernel"] == 0:
        log.info("[Q4 RESIDUO SK-104] la hoja contra el residuo por SK-104 (2 "
                 "lanzamientos por paso)")
    _cuenta["kernel"] += 1
    f = torch.arange(T, device=dev)
    pd = padre[:R]
    pl = pd.long()
    cadena = (pl == f - 1) | (f == 0)
    ds = draft_sampled.view(R, T)
    dmod = torch.where(cadena, ds, torch.full_like(ds, -1)).reshape(-1)
    sampled, num = rejection0(target_logits, draft_logits, dmod, cu_num_logits, pos,
                              idx_mapping, *args, **kw)
    out = _lanzar(target_logits, draft_logits, draft_sampled.contiguous(), num,
                  sampled, pd, idx_mapping, temperature, seeds, pos.contiguous(), T, R,
                  tramo, unica)
    if _cuenta["kernel"] % INFORME == 0:
        a, t, h, ue, ua = _contador[dev].tolist()
        log.info("[Q4 RESIDUO SK-104] llamadas %d: pedidos con hoja en el corte %d, "
                 "filas densas (> %d finitos) del corte %d y de la hoja aceptada %d%s",
                 _cuenta["kernel"], a, CAP, t, h,
                 f"; con un solo candidato vivo: hojas deterministas evaluadas {ue}, "
                 f"aceptadas {ua}" if unica else "")
    return out


def precompilar(target_logits, draft_logits, draft_sampled, pos, idx_mapping, padre,
                T: int, args, kw, unica: bool = False) -> None:
    """Compila los dos kernels con los tensores del engine (mismos tipos, pasos y
    alineacion), sin efecto: ``num`` = 0 (tau = -1), asi que todo pedido sale antes
    de leer los logits, y las salidas van a buffers propios. Una vez por placa, en
    el primer rechazo (el calentamiento del engine), para que el primer pedido con
    temperatura no pague la compilacion."""
    dev = target_logits.device
    if (dev in _precompilado or not en_alcance(target_logits, draft_logits, kw, T)
            or idx_mapping.numel() == 0 or pos.numel() == 0
            or draft_sampled.numel() == 0):
        return
    num = torch.zeros(1, dtype=torch.int32, device=dev)
    # como lo arma ``rejection_sample`` de upstream: int64, [pedidos, pasos + 1] (con
    # el tipo de ``draft_sampled`` el paso se compilaba otra vez en el primer pedido)
    sampled = torch.empty(1, int(args[4]) + 1, dtype=torch.int64, device=dev)
    _lanzar(target_logits, draft_logits, draft_sampled.contiguous(), num, sampled,
            padre[:1], idx_mapping, args[2], args[3], pos.contiguous(), T, 1, None,
            unica)
    _precompilado.add(dev)
    log.info("[Q4 RESIDUO SK-104] kernels compilados en el arranque")


def _lanzar(target_logits, draft_logits, ds_c, num, sampled, pd, idx_mapping,
            temperature, seeds, pos_c, T, R, tramo, unica: bool = False):
    if tramo is None:
        def tramo(nombre):
            return nullcontext()

    dev = target_logits.device
    if pd.stride(1) != 1:
        pd = pd.contiguous()
    if dev not in _contador:
        # pedidos con hoja en el corte, filas densas del corte y de la hoja
        # aceptada; con ``unica``, hojas deterministas evaluadas y aceptadas
        _contador[dev] = torch.zeros(5, dtype=torch.int64, device=dev)
    K = draft_logits.shape[1]
    V = target_logits.shape[1]
    TP = triton.next_power_of_2(T)
    with tramo("sk104_filas"):
        maxs = torch.empty(R, T + K, dtype=torch.float32, device=dev)
        sums = torch.empty(R, T + K, dtype=torch.float32, device=dev)
        cnt = torch.empty(R, 2, dtype=torch.int32, device=dev)
        lista = torch.empty(R, 2, CAP, dtype=torch.int32, device=dev)
        if R:
            _compilados["filas"] = _sk104_filas[(R, T + K)](
                target_logits, target_logits.stride(0), draft_logits,
                draft_logits.stride(0), draft_logits.stride(1), num, pd, pd.stride(0),
                idx_mapping, temperature, pos_c, maxs, sums, cnt, lista, V, T=T, TP=TP,
                K=K, CAP_=CAP, BLK_=BLK, num_warps=8)
    with tramo("sk104_paso"):
        acepta = torch.empty(R, dtype=torch.int8, device=dev)
        L = torch.empty(R, dtype=torch.int64, device=dev)
        d = torch.empty(R, dtype=torch.int64, device=dev)
        desc_r = torch.empty(R, dtype=torch.int64, device=dev)
        if R:
            _compilados["paso_unica" if unica else "paso"] = _sk104_paso[(R,)](
                target_logits, target_logits.stride(0), draft_logits,
                draft_logits.stride(0), draft_logits.stride(1), ds_c, num, sampled,
                sampled.stride(0), sampled.shape[1], pd, pd.stride(0), idx_mapping,
                temperature, seeds, pos_c, maxs, sums, cnt, lista, acepta, L, d,
                desc_r, _contador[dev], V, T=T, TP=TP, K=K, NI=min(K, T - 1),
                CAP_=CAP,
                SAL_U=residuo_q4.SAL_U, SAL_REM=residuo_q4.SAL_REMUESTREO,
                SAL_BONO=residuo_q4.SAL_BONO, UNICA=unica, num_warps=4)
        desc = desc_r.sum()
    return sampled, num, (acepta.view(torch.bool), L, d), desc

