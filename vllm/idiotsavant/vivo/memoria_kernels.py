# SPDX-License-Identifier: Apache-2.0
"""Kernels de la memoria corta del borrador (``memoria.py``); la referencia en torch
de cada uno esta en ``memoria.py`` (es la que corre en la CPU).

* ``empujar``: en la cabeza del borrador, por fila (pedido, posicion), suma w a los
  logits bf16 de las palabras de la ventana que caen en este rango. beta 0 (control,
  neutro, relleno): la fila sale sin leer nada (los mismos bits). La ventana no tiene
  repetidos: escritura con mascara, sin atomicos.
* ``registrar``: guarda los 16 candidatos y sus valores (sin escala ni tope suave) en
  la fila del pedido.
* ``anotar``: despues de verificar, cuenta lo emitido contra la propuesta anterior y
  actualiza la ventana (sin repetidos, puntaje por palabra, desalojo).
"""

from vllm.triton_utils import tl, triton


@triton.jit
def _peso(beta, dec, forma, vida, punt, d, TOPE: tl.constexpr):
    """w de cada palabra de la ventana: forma 0 plana (beta), 1 beta * 2^(-d/dec)
    (dec 0: plana), 2 beta * min(punt * 2^(-d/vida), TOPE) / TOPE (vida 0: punt)."""
    caida = tl.where(dec > 0, tl.exp2(-d / tl.maximum(dec, 1e-6)), 1.0)
    s = punt * tl.where(vida > 0, tl.exp2(-d / tl.maximum(vida, 1e-6)), 1.0)
    lista = tl.minimum(s, TOPE) / TOPE
    f = tl.where(forma == 0, 1.0, tl.where(forma == 1, caida, lista))
    return beta * f


@triton.jit
def empujar_kernel(logits_ptr, stride_l, req_ptr, beta_ptr, dec_ptr, forma_ptr,
                   vida_ptr, ids_ptr, ult_ptr, punt_ptr, largo_ptr, ini, fin, P, N,
                   TOPE: tl.constexpr, BLOCK_N: tl.constexpr):
    fila = tl.program_id(0)
    r = tl.load(req_ptr + fila).to(tl.int64)
    rs = tl.where(r >= 0, r, 0)
    j = fila % P
    beta = tl.load(beta_ptr + rs * P + j)
    if (r >= 0) & (beta > 0):
        dec = tl.load(dec_ptr + rs * P + j)
        forma = tl.load(forma_ptr + rs)
        vida = tl.load(vida_ptr + rs)
        largo = tl.load(largo_ptr + rs)
        offs = tl.arange(0, BLOCK_N)
        m = offs < N
        wid = tl.load(ids_ptr + rs * N + offs, mask=m, other=-1)
        wult = tl.load(ult_ptr + rs * N + offs, mask=m, other=0)
        wpunt = tl.load(punt_ptr + rs * N + offs, mask=m, other=0.0)
        d = (largo - 1 - wult).to(tl.float32)
        w = _peso(beta, dec, forma, vida, wpunt, d, TOPE)
        ok = m & (wid >= ini) & (wid < fin) & (w > 0)
        loc = tl.where(ok, wid - ini, 0).to(tl.int64)
        ptr = logits_ptr + fila.to(tl.int64) * stride_l + loc
        orig = tl.load(ptr, mask=ok, other=0.0)
        nuevo = (orig.to(tl.float32) + w).to(logits_ptr.dtype.element_ty)
        tl.store(ptr, nuevo, mask=ok)


@triton.jit
def registrar_kernel(req_ptr, ids_ptr, val_ptr, cand_ptr, vreq_ptr, P,
                     K: tl.constexpr):
    fila = tl.program_id(0)
    r = tl.load(req_ptr + fila).to(tl.int64)
    rs = tl.where(r >= 0, r, 0)
    j = fila % P
    offs = tl.arange(0, K)
    m = (offs < K) & (r >= 0)
    c = tl.load(ids_ptr + fila.to(tl.int64) * K + offs).to(tl.int32)
    v = tl.load(val_ptr + fila.to(tl.int64) * K + offs).to(tl.float32)
    base = (rs * P + j) * K
    tl.store(cand_ptr + base + offs, c, mask=m)
    tl.store(vreq_ptr + base + offs, v, mask=m)


@triton.jit
def anotar_kernel(idx_ptr, smp_ptr, stride_s, ns_ptr, grupo_ptr, tramo_ptr,
                  cand_ptr, val_ptr, beta_ptr, dec_ptr, forma_ptr, vida_ptr,
                  ids_ptr, ult_ptr, punt_ptr, largo_ptr, cuentas_ptr, caidas_ptr,
                  n_ptr, KMAX, P, N, NT, NG,
                  TOPE: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_P: tl.constexpr):
    i = tl.program_id(0)
    r = tl.load(idx_ptr + i).to(tl.int64)
    if r >= 0:
        ns = tl.load(ns_ptr + i).to(tl.int32)
        largo = tl.load(largo_ptr + r)
        forma = tl.load(forma_ptr + r)
        vida = tl.load(vida_ptr + r)
        g = tl.minimum(tl.maximum(tl.load(grupo_ptr + r).to(tl.int32), 0), NG - 1)
        t = tl.minimum(tl.maximum(tl.load(tramo_ptr + r).to(tl.int32), 0), NT - 1)
        offs = tl.arange(0, BLOCK_N)
        m = offs < N
        # lugares en uso de este pedido (``n`` de la orden al entrar): los de mas
        # quedan vacios
        mu = offs < tl.load(n_ptr + r)
        wid = tl.load(ids_ptr + r * N + offs, mask=m, other=-1)
        wult = tl.load(ult_ptr + r * N + offs, mask=m, other=0)
        wpunt = tl.load(punt_ptr + r * N + offs, mask=m, other=0.0)
        d = (largo - 1 - wult).to(tl.float32)
        koffs = tl.arange(0, K)
        smp = smp_ptr + i.to(tl.int64) * stride_s
        # cuentas: la ventana y la propuesta de antes de este paso
        for j in range(0, KMAX):
            e = tl.load(smp + j).to(tl.int32)
            fila_c = (r * P + j) * K
            c0 = tl.load(cand_ptr + fila_c)
            if (j < ns) & (c0 >= 0):
                beta = tl.load(beta_ptr + r * P + j)
                dec = tl.load(dec_ptr + r * P + j)
                w = _peso(beta, dec, forma, vida, wpunt, d, TOPE)
                hit = m & (wid == e)
                en_ven = tl.max(hit.to(tl.int32), 0)
                w_e = tl.max(tl.where(hit, w, 0.0), 0)
                cands = tl.load(cand_ptr + fila_c + koffs)
                vals = tl.load(val_ptr + fila_c + koffs)
                eq = cands == e
                en16 = tl.max(eq.to(tl.int32), 0)
                v_e = tl.sum(tl.where(eq, vals, 0.0), 0)
                v16 = tl.load(val_ptr + fila_c + K - 1)
                con_beta = en16 * (w_e > 0).to(tl.int32)
                por_beta = con_beta * ((v_e - w_e) < v16).to(tl.int32)
                clase = (j >= ns - 1).to(tl.int32)
                base = ((((g * NT + t) * P + j) * 2 + clase) * 5).to(tl.int64)
                tl.atomic_add(cuentas_ptr + base, (c0 * 0 + 1).to(tl.int64))
                tl.atomic_add(cuentas_ptr + base + 1, en_ven.to(tl.int64))
                tl.atomic_add(cuentas_ptr + base + 2, en16.to(tl.int64))
                tl.atomic_add(cuentas_ptr + base + 3, con_beta.to(tl.int64))
                tl.atomic_add(cuentas_ptr + base + 4, por_beta.to(tl.int64))
        # propuesta consumida
        poffs = tl.arange(0, BLOCK_P)
        tl.store(cand_ptr + (r * P + poffs) * K, -1, mask=poffs < P)
        # ventana: cada emitida renueva su palabra o entra en lugar de la vacia o de
        # la de menor puntaje decaido (empate: la menos reciente)
        caidas = largo * 0
        for j in range(0, ns):
            tok = tl.load(smp + j).to(tl.int32)
            gi = largo + j
            hit = m & (wid == tok)
            hallada = tl.max(hit.to(tl.int32), 0) > 0
            dd = (gi - wult).to(tl.float32)
            renovado = tl.where(vida > 0, wpunt * tl.exp2(-dd / tl.maximum(vida, 1e-6)),
                                0.0) + 1.0
            dv = (gi - 1 - wult).to(tl.float32)
            decaido = tl.where(vida > 0, wpunt * tl.exp2(-dv / tl.maximum(vida, 1e-6)),
                               1.0)
            clave = tl.where(mu & (wid < 0), -1.0, decaido)
            clave = tl.where(mu, clave, float("inf"))
            minimo = tl.min(clave, 0)
            reciente = tl.where(mu & (clave == minimo), wult, 2147483647)
            s = tl.argmin(reciente, 0)
            ocupado = tl.max((mu & (offs == s) & (wid >= 0)).to(tl.int32), 0) > 0
            caidas += ((~hallada) & ocupado).to(tl.int64)
            sel = tl.where(hallada, hit, offs == s)
            wid = tl.where(sel, tok, wid)
            wpunt = tl.where(sel, tl.where(hallada, renovado, 1.0), wpunt)
            wult = tl.where(sel, gi.to(tl.int32), wult)
        tl.store(ids_ptr + r * N + offs, wid, mask=m)
        tl.store(ult_ptr + r * N + offs, wult, mask=m)
        tl.store(punt_ptr + r * N + offs, wpunt, mask=m)
        tl.store(largo_ptr + r, largo + ns)
        tl.store(caidas_ptr + r, tl.load(caidas_ptr + r) + caidas)
