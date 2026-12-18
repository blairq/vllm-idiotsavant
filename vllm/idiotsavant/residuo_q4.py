# SPDX-License-Identifier: Apache-2.0
"""Aceptacion de produccion con el arbol reducido del Qwen4 y temperatura
(``VLLM_Q4_ARBOL_RESIDUO``, DECISIONES fila 81, etapa T2; desactivada por defecto).

La cadena se verifica con el bloque de upstream sin cambios: las filas de hoja van a
``rejection_sample`` con borrador -1 (upstream corta ahi el bloque: es la cadena de
``c`` filas). Si el bloque corta en el nodo tau y de ese nodo cuelga una hoja (que no
cierra grupo), un paso de rechazo recursivo:

- r = max(p_tau * p(.|X<=tau) - q(.|X<=tau), 0) / Z, el residuo del bloque en tau;
- la hoja x2 es un sorteo de q' = q sin el token de la cadena x1, renormalizada
  (``sortear_hojas``, al proponer, con su propia clave);
- se acepta con probabilidad min(1, r(x2) / q'(x2)) (uniforme propia); si no, el token
  sale de max(r - q', 0) normalizado. Con la hoja aceptada, el bono sale de su fila.

P(sale y) = min(q'(y), r(y)) + max(r(y) - q'(y), 0) = r(y): el token del corte tiene
la ley del bloque. Exacto si la forma no depende de lo sorteado en los nodos que deja
dentro o fuera ni de x2 (la regla medible de SK-101, ``medible``).

Claves: las del bloque son ``tl_rand32(seed, pos)`` (u) y ``randint(seed, pos)`` (la
semilla del Gumbel del remuestreo); el borrador suma ``_DRAFT_NOISE_SALT`` = 2**30.
Las de aca suman a la posicion real una sal de 0x50000000 en adelante, de a 2**27:
cada sal es mayor que cualquier posicion posible (el contexto llega a ~450.000 <
2**19; el margen es 2**27), asi que el desplazamiento de cada sorteo cae en su propia
franja, [sal, sal + 2**27), disjunta de [0, 2**27) (u y semilla del Gumbel del
bloque, y el sorteo del modelo), de [2**30, 2**30 + 2**27) (el borrador) y de las
otras sales; todas quedan bajo 2**31 (el desplazamiento de philox es de 32 bits). El
bono tras una hoja aceptada lleva su sal: con la clave de su posicion sin sal
reusaria la uniforme que el bloque ya gasto ahi (``tl_rand32(seed, pos)`` y
``randint(seed, pos)`` son el mismo numero de philox).
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

SAL_SORTEO = 0x50000000  # el token de la hoja (al proponer)
SAL_U = 0x58000000  # la uniforme de la aceptacion de la hoja
SAL_REMUESTREO = 0x60000000  # el Gumbel de max(r - q', 0)
SAL_BONO = 0x68000000  # el Gumbel del bono tras la hoja


@triton.jit
def _sortear_hojas_kernel(scores_ptr, cand_ptr, draft_ptr, idx_ptr, ncomp_ptr, temp_ptr,
                          seed_ptr, alt_ptr, K: tl.constexpr, TK: tl.constexpr,
                          BLOCK: tl.constexpr, SAL: tl.constexpr):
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
    vivo = m & (cd != ch) & (x > float("-inf"))
    seed = tl.load(seed_ptr + sl)
    pos = tl.load(ncomp_ptr + sl).to(tl.int64) + s + SAL
    gs = tl.randint(seed, pos)
    u = tl.maximum(tl.rand(gs, cd), 4.6566127342e-10)
    g = -tl.log(-tl.log(u))
    v = tl.where(vivo, x / temp + g, float("-inf"))
    mejor, j = tl.max(v, axis=0, return_indices=True)
    tok = tl.sum(tl.where(i == j, cd, 0), axis=0)
    if mejor > float("-inf"):
        tl.store(alt_ptr + sl * K + s, tok)


def sortear_hojas(scores: torch.Tensor, cand: torch.Tensor, draft: torch.Tensor,
                  idx: torch.Tensor, ncomp: torch.Tensor, temp: torch.Tensor,
                  seeds: torch.Tensor, alt: torch.Tensor) -> None:
    """Con temperatura > 0, ``alt`` [slots, K] = un sorteo de q' de cada paso (q =
    softmax(puntaje / T) sobre los candidatos, sin el token de la cadena), clave
    (semilla, base real del paso siguiente + paso + ``SAL_SORTEO``) y el token del
    candidato. Sin candidato fuera de la cadena, ``alt`` queda como estaba. Con T = 0
    no toca nada (la hoja greedy de SK-101)."""
    R = idx.shape[0]
    K, TK = scores.shape[1], scores.shape[2]
    if R == 0:
        return
    _sortear_hojas_kernel[(R, K)](scores, cand, draft, idx, ncomp, temp, seeds, alt,
                                  K=K, TK=TK, BLOCK=triton.next_power_of_2(TK),
                                  SAL=SAL_SORTEO, num_warps=1)


@triton.jit
def _uniforme_kernel(idx_ptr, seed_ptr, pos_ptr, out_ptr, SAL: tl.constexpr):
    r = tl.program_id(0)
    sl = tl.load(idx_ptr + r).to(tl.int64)
    seed = tl.load(seed_ptr + sl)
    pos = tl.load(pos_ptr + r).to(tl.int64) + SAL
    tl.store(out_ptr + r, tl.maximum(tl.rand(seed, pos), 4.6566127342e-10))


def uniforme(idx: torch.Tensor, seeds: torch.Tensor, pos: torch.Tensor,
             sal: int) -> torch.Tensor:
    """[R] una uniforme en (0, 1) por pedido, clave (semilla, pos + sal)."""
    out = torch.empty(idx.shape[0], dtype=torch.float32, device=idx.device)
    if idx.shape[0]:
        _uniforme_kernel[(idx.shape[0],)](idx, seeds, pos.contiguous(), out, SAL=sal,
                                         num_warps=1)
    return out


def aceptar_residuo(rejection0, target_logits, draft_logits, draft_sampled,
                    cu_num_logits, pos, idx_mapping, padre, T: int, args, kw,
                    tramo=None, unica: bool = False):
    """El paso con arbol y temperatura (ver el docstring del modulo). ``padre`` [R, T]
    la forma (cadena primero, hojas al final). Devuelve ``sampled`` [R, n],
    ``num`` [R] int32, (hay hoja aceptada, fila L, profundidad d) y cuantas hojas
    del nodo de corte no se probaron por cerrar grupo (deben ser 0). ``tramo``:
    ``tramo(nombre)`` mide cada parte (``--arbol-tiempos``). ``unica``
    (``VLLM_Q4_ARBOL_HOJA_UNICA``, ``hoja_unica_q4``): una hoja distinta del token de
    la cadena con logit -inf en el borrador (no pudo salir del sorteo) es la propuesta
    determinista delta(x2): se acepta con r(x2) y, si no, el token sale de r sin x2."""
    from contextlib import nullcontext

    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    if tramo is None:
        def tramo(nombre):
            return nullcontext()

    temperature, seeds = args[2], args[3]
    use_fp64 = kw.get("use_fp64", False)
    R = cu_num_logits.shape[0] - 1
    dev = target_logits.device
    if (target_logits.shape[0] != R * T or draft_sampled.numel() != R * T
            or padre.shape[1] != T or padre.shape[0] < R or pos.numel() != R * T):
        raise RuntimeError(
            f"residuo_q4: paso de {R} pedidos de {T} filas con logits "
            f"{tuple(target_logits.shape)}, borrador {tuple(draft_sampled.shape)}, "
            f"padre {tuple(padre.shape)}, pos {tuple(pos.shape)}")
    f = torch.arange(T, device=dev)
    padre = padre[:R].long()
    cadena = (padre == f - 1) | (f == 0)
    c = cadena.sum(1)  # filas de la cadena (raiz incluida)
    ds = draft_sampled.view(R, T)
    # las hojas, -1: upstream termina el bloque en la ultima fila de la cadena
    dmod = torch.where(cadena, ds, torch.full_like(ds, -1)).reshape(-1)
    sampled, num = rejection0(target_logits, draft_logits, dmod, cu_num_logits, pos,
                              idx_mapping, *args, **kw)
    tau = num.long() - 1
    sl = idx_mapping.long()
    temp = temperature[sl]
    base = pos.view(R, T)[:, 0].long()
    hoja = (~cadena) & (padre == tau[:, None])
    hay = hoja.any(1)
    L = hoja.int().argmax(1)
    corte = tau < c - 1
    cierra = (base + tau + 2) % 4 == 0
    desc = (corte & hay & cierra & (temp > 0)).sum()
    activa = corte & hay & ~cierra & (temp > 0)
    filas = torch.arange(R, device=dev) * T
    # p_tau: el producto acumulado del bloque, min(p_{i-1} * p(X_i) / q(X_i), 1)
    with tramo("res_p"):
        lg = target_logits.float()
        lse = torch.logsumexp(lg, -1).view(R, T)
        K = draft_logits.shape[1]
        tq = torch.where(temp > 0, temp, torch.ones_like(temp))
        dl = draft_logits[sl].float() / tq[:, None, None]  # [R, K, V]
        lse_d = torch.logsumexp(dl, -1)  # [R, K]
        log_p = torch.zeros(R, device=dev)
        log_tau = torch.zeros(R, device=dev)
        for i in range(min(K, T - 1)):
            x = ds[:, i + 1].long().clamp_min(0)
            lp = lg[filas + i].gather(1, x[:, None]).squeeze(1) - lse[:, i]
            lq = dl[:, i].gather(1, x[:, None]).squeeze(1) - lse_d[:, i]
            log_p = torch.minimum(log_p + lp - lq, torch.zeros_like(log_p))
            log_tau = torch.where(tau == i + 1, log_p, log_tau)
    with tramo("res_dist"):
        t_ix = tau.clamp(max=K - 1)
        fila_tau = filas + tau
        P = torch.exp(lg[fila_tau] - lse.gather(1, tau[:, None]) + log_tau[:, None])
        q = torch.softmax(dl[torch.arange(R, device=dev), t_ix], -1)
        res = (P - q).clamp_min(0)
        Z = res.sum(1, keepdim=True)
        r = res / Z.clamp_min(1e-30)
        x1 = ds.gather(1, (tau + 1).clamp(max=T - 1)[:, None]).long().clamp_min(0)
        x2 = ds.gather(1, L[:, None].long()).long().clamp_min(0)
        q1 = q.gather(1, x1).squeeze(1)
        qp = q.scatter(1, x1, 0.0) / (1 - q1).clamp_min(1e-30)[:, None]
        qp2 = qp.gather(1, x2).squeeze(1)
        if unica:
            # la hoja determinista: x2 != x1 y fuera del borrador filtrado
            lx2 = dl[torch.arange(R, device=dev), t_ix].gather(1, x2).squeeze(1)
            det = (x2 != x1).squeeze(1) & (lx2 == float("-inf"))
            activa &= (Z.squeeze(1) > 0) & (det | ((q1 < 1) & (qp2 > 0)))
            qp = torch.where(det[:, None], torch.zeros_like(qp).scatter(1, x2, 1.0),
                             qp)
            qp2 = torch.where(det, torch.ones_like(qp2), qp2)
        else:
            activa &= (Z.squeeze(1) > 0) & (q1 < 1) & (qp2 > 0)
    with tramo("res_hoja"):
        pos_hoja = base + tau + 1
        u = uniforme(sl.to(torch.int32), seeds, pos_hoja, SAL_U)
        acepta = activa & (u * qp2 <= r.gather(1, x2).squeeze(1))
        res2 = (r - qp).clamp_min(0)
        log2 = torch.where(res2 > 0, res2.log(), torch.full_like(res2, float("-inf")))
        y = gumbel_sample(log2, sl.to(torch.int32), temperature, seeds,
                          base + tau + SAL_REMUESTREO, apply_temperature=False,
                          is_drafting=False, use_fp64=use_fp64)
    with tramo("bono"):
        bono = gumbel_sample(lg[filas + L.long()], sl.to(torch.int32), temperature,
                             seeds, pos_hoja + SAL_BONO, apply_temperature=False,
                             is_drafting=False, use_fp64=use_fp64)
    n = sampled.shape[1]
    cols = torch.arange(n, device=dev)
    en_tau = cols[None, :] == tau[:, None]
    tras = cols[None, :] == (tau + 1)[:, None]
    for t, nombre in ((acepta, "acepta"), (activa, "activa"), (y, "y"), (bono, "bono"),
                      (tau, "tau"), (qp2, "qp2"), (u, "u")):
        if t.shape != (R,):
            raise RuntimeError(f"residuo_q4: {nombre} con forma {tuple(t.shape)}")
    nuevo = torch.where(acepta, x2.squeeze(1), y).to(sampled.dtype)
    sampled = torch.where(en_tau & activa[:, None], nuevo[:, None], sampled)
    sampled = torch.where(tras & acepta[:, None], bono.to(sampled.dtype)[:, None],
                          sampled)
    num = num + acepta.to(num.dtype)
    d = torch.where(acepta, tau + 1, torch.zeros_like(tau))
    return sampled, num, (acepta, L, d), desc
