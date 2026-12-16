# SPDX-License-Identifier: Apache-2.0
"""Kernels de la memoria corta del borrador (``memoria.py``); la referencia en torch
de cada uno esta en ``memoria.py`` (es la que corre en la CPU).

* ``empujar``: en la cabeza del borrador, por fila (pedido, posicion), suma w a los
  logits bf16 de las palabras de la lista que caen en este rango. beta 0 (control,
  neutro, relleno): la fila sale sin leer nada (los mismos bits). Una lista no tiene
  repetidos: escritura con mascara, sin atomicos. Con listas por tramo y cruce, la
  palabra que esta en varias listas queda con el maximo de sus w (tres escrituras
  en orden con ``max``).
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
def _lista_cruzada(logits_ptr, stride_l, fila, ids_ptr, ult_ptr, punt_ptr, base,
                   ini, fin, N, beta, dec, forma, vida, largo,
                   TOPE: tl.constexpr, BLOCK_N: tl.constexpr):
    """(mascara, punteros a los logits, w sin el factor de cruce) de la lista que
    empieza en ``base`` (``empujar_kernel`` con listas por tramo y cruce)."""
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    wid = tl.load(ids_ptr + base + offs, mask=m, other=-1)
    wult = tl.load(ult_ptr + base + offs, mask=m, other=0)
    wpunt = tl.load(punt_ptr + base + offs, mask=m, other=0.0)
    d = (largo - 1 - wult).to(tl.float32)
    w = _peso(beta, dec, forma, vida, wpunt, d, TOPE)
    ok = m & (wid >= ini) & (wid < fin) & (w > 0)
    loc = tl.where(ok, wid - ini, 0).to(tl.int64)
    return ok, logits_ptr + fila.to(tl.int64) * stride_l + loc, w


@triton.jit
def empujar_kernel(logits_ptr, stride_l, req_ptr, beta_ptr, dec_ptr, forma_ptr,
                   vida_ptr, ids_ptr, ult_ptr, punt_ptr, largo_ptr, modo_ptr,
                   cruce_ptr, tramo_ptr, ini, fin, P, N, NT: tl.constexpr,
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
        modo = tl.load(modo_ptr + rs)
        # la lista de la propuesta: la compartida (bloque 0) o la del tramo
        tp = tl.load(tramo_ptr + rs).to(tl.int64)
        propia = tl.where(modo == 1, tp, 0)
        cruce = tl.load(cruce_ptr + rs)
        if (modo == 1) & (cruce > 0):
            # listas por tramo con cruce: una palabra puede estar en varias listas
            # y vale el MAXIMO de sus w. Primero se leen los logits de antes del
            # empujon de las tres listas; despues se escribe lista por lista
            # max(lo que hay, antes + w) (w >= 0: lo que hay es >= antes).
            ok0, p0, w0 = _lista_cruzada(logits_ptr, stride_l, fila, ids_ptr,
                                         ult_ptr, punt_ptr, (rs * NT + 0) * N, ini,
                                         fin, N, beta, dec, forma, vida, largo,
                                         TOPE, BLOCK_N)
            ok1, p1, w1 = _lista_cruzada(logits_ptr, stride_l, fila, ids_ptr,
                                         ult_ptr, punt_ptr, (rs * NT + 1) * N, ini,
                                         fin, N, beta, dec, forma, vida, largo,
                                         TOPE, BLOCK_N)
            ok2, p2, w2 = _lista_cruzada(logits_ptr, stride_l, fila, ids_ptr,
                                         ult_ptr, punt_ptr, (rs * NT + 2) * N, ini,
                                         fin, N, beta, dec, forma, vida, largo,
                                         TOPE, BLOCK_N)
            w0 = w0 * tl.where(propia == 0, 1.0, cruce)
            w1 = w1 * tl.where(propia == 1, 1.0, cruce)
            w2 = w2 * tl.where(propia == 2, 1.0, cruce)
            a0 = tl.load(p0, mask=ok0, other=0.0).to(tl.float32)
            a1 = tl.load(p1, mask=ok1, other=0.0).to(tl.float32)
            a2 = tl.load(p2, mask=ok2, other=0.0).to(tl.float32)
            tl.debug_barrier()
            ty = logits_ptr.dtype.element_ty
            hay = tl.load(p0, mask=ok0, other=0.0)
            tl.store(p0, tl.maximum(hay.to(tl.float32), (a0 + w0).to(ty).to(
                tl.float32)).to(ty), mask=ok0)
            tl.debug_barrier()
            hay = tl.load(p1, mask=ok1, other=0.0)
            tl.store(p1, tl.maximum(hay.to(tl.float32), (a1 + w1).to(ty).to(
                tl.float32)).to(ty), mask=ok1)
            tl.debug_barrier()
            hay = tl.load(p2, mask=ok2, other=0.0)
            tl.store(p2, tl.maximum(hay.to(tl.float32), (a2 + w2).to(ty).to(
                tl.float32)).to(ty), mask=ok2)
        else:
            # una sola lista: la compartida o la del tramo (sin cruce); el camino
            # de siempre
            offs = tl.arange(0, BLOCK_N)
            m = offs < N
            base = (rs * NT + propia) * N
            wid = tl.load(ids_ptr + base + offs, mask=m, other=-1)
            wult = tl.load(ult_ptr + base + offs, mask=m, other=0)
            wpunt = tl.load(punt_ptr + base + offs, mask=m, other=0.0)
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
def _busca(ids_ptr, ult_ptr, punt_ptr, base, N, e, dft, beta, dec, forma, vida,
           largo, TOPE: tl.constexpr, BLOCK_N: tl.constexpr):
    """En la lista que empieza en ``base``: (``e`` esta, w de ``e``, w de ``dft``)
    con el peso de antes del paso."""
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    wid = tl.load(ids_ptr + base + offs, mask=m, other=-1)
    wult = tl.load(ult_ptr + base + offs, mask=m, other=0)
    wpunt = tl.load(punt_ptr + base + offs, mask=m, other=0.0)
    d = (largo - 1 - wult).to(tl.float32)
    w = _peso(beta, dec, forma, vida, wpunt, d, TOPE)
    hit = m & (wid == e)
    hd = m & (wid == dft)
    return (tl.max(hit.to(tl.int32), 0), tl.max(tl.where(hit, w, 0.0), 0),
            tl.max(tl.where(hd, w, 0.0), 0))


@triton.jit
def anotar_kernel(idx_ptr, smp_ptr, stride_s, ns_ptr, grupo_ptr, tramo_ptr,
                  borr_ptr, stride_b, cand_ptr, val_ptr, beta_ptr, dec_ptr,
                  forma_ptr, vida_ptr, ids_ptr, ult_ptr, punt_ptr, largo_ptr,
                  cuentas_ptr, caidas_ptr, n_ptr, modo_ptr, cruce_ptr, KMAX, P, N,
                  NG, NT: tl.constexpr, NC: tl.constexpr, ESPECIALES: tl.constexpr,
                  ABRE_PENSAR: tl.constexpr, CIERRA_PENSAR: tl.constexpr,
                  ABRE_HERR: tl.constexpr, CIERRA_HERR: tl.constexpr,
                  TOPE: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_P: tl.constexpr):
    i = tl.program_id(0)
    r = tl.load(idx_ptr + i).to(tl.int64)
    if r >= 0:
        ns = tl.load(ns_ptr + i).to(tl.int32)
        largo = tl.load(largo_ptr + r)
        forma = tl.load(forma_ptr + r)
        vida = tl.load(vida_ptr + r)
        modo = tl.load(modo_ptr + r)
        cruce = tl.load(cruce_ptr + r)
        g = tl.minimum(tl.maximum(tl.load(grupo_ptr + r).to(tl.int32), 0), NG - 1)
        t = tl.minimum(tl.maximum(tl.load(tramo_ptr + r).to(tl.int32), 0), NT - 1)
        koffs = tl.arange(0, K)
        smp = smp_ptr + i.to(tl.int64) * stride_s
        # cuentas: lo emitido y la propuesta del borrador contra las listas de
        # antes de este paso, con el w con que se empujo (el maximo sobre las
        # listas con su factor: compartida, la 0; por tramo, 1 la del tramo de la
        # propuesta y ``cruce`` las otras)
        for j in range(0, KMAX):
            e = tl.load(smp + j).to(tl.int32)
            fila_c = (r * P + j) * K
            c0 = tl.load(cand_ptr + fila_c)
            if (j < ns) & (c0 >= 0):
                beta = tl.load(beta_ptr + r * P + j)
                dec = tl.load(dec_ptr + r * P + j)
                dft = tl.load(borr_ptr + r * stride_b + j).to(tl.int32)
                en_ven = e * 0
                w_e = beta * 0.0
                w_d = beta * 0.0
                for bb in tl.static_range(NT):
                    f = tl.where(modo == 1, tl.where(t == bb, 1.0, cruce),
                                 tl.where(bb == 0, 1.0, 0.0))
                    if f > 0:
                        h, we, wd = _busca(ids_ptr, ult_ptr, punt_ptr,
                                           (r * NT + bb) * N, N, e, dft, beta, dec,
                                           forma, vida, largo, TOPE, BLOCK_N)
                        en_ven = tl.maximum(en_ven, h)
                        w_e = tl.maximum(w_e, we * f)
                        w_d = tl.maximum(w_d, wd * f)
                cands = tl.load(cand_ptr + fila_c + koffs)
                vals = tl.load(val_ptr + fila_c + koffs)
                eq = cands == e
                en16 = tl.max(eq.to(tl.int32), 0)
                v_e = tl.sum(tl.where(eq, vals, 0.0), 0)
                v16 = tl.load(val_ptr + fila_c + K - 1)
                con_beta = en16 * (w_e > 0).to(tl.int32)
                por_beta = con_beta * ((v_e - w_e) < v16).to(tl.int32)
                clase = (j >= ns - 1).to(tl.int32)
                # la palabra del borrador en esta posicion, empujada: aceptada
                # (igual a la emitida) o rechazada (distinta: el costo)
                emp = ((dft >= 0) & (w_d > 0)
                       & ((dft == e) == (clase == 0))).to(tl.int32)
                ic = ((((g * NT + t) * P + j) * 2 + clase) * NC).to(tl.int64)
                tl.atomic_add(cuentas_ptr + ic, (c0 * 0 + 1).to(tl.int64))
                tl.atomic_add(cuentas_ptr + ic + 1, en_ven.to(tl.int64))
                tl.atomic_add(cuentas_ptr + ic + 2, en16.to(tl.int64))
                tl.atomic_add(cuentas_ptr + ic + 3, con_beta.to(tl.int64))
                tl.atomic_add(cuentas_ptr + ic + 4, por_beta.to(tl.int64))
                tl.atomic_add(cuentas_ptr + ic + 5, emp.to(tl.int64))
        # propuesta consumida
        poffs = tl.arange(0, BLOCK_P)
        tl.store(cand_ptr + (r * P + poffs) * K, -1, mask=poffs < P)
        # ventana: cada emitida (sin los tokens especiales) renueva su palabra o
        # entra en lugar de la vacia o de la de menor puntaje decaido (empate: la
        # menos reciente) en la lista de SU tramo (los especiales cambian el tramo
        # como ``tramo.actualizar``)
        offs = tl.arange(0, BLOCK_N)
        m = offs < N
        tt = t
        b = tl.where(modo == 1, t, 0).to(tl.int64)
        base = (r * NT + b) * N
        wid = tl.load(ids_ptr + base + offs, mask=m, other=-1)
        wult = tl.load(ult_ptr + base + offs, mask=m, other=0)
        wpunt = tl.load(punt_ptr + base + offs, mask=m, other=0.0)
        mu = offs < tl.load(n_ptr + r * NT + b)
        caidas = largo * 0
        for j in range(0, ns):
            tok = tl.load(smp + j).to(tl.int32)
            gi = largo + j
            nt_ = tl.where(tok == CIERRA_PENSAR, 1, tl.where(
                tok == ABRE_HERR, 2, tl.where(tok == CIERRA_HERR, 1, tl.where(
                    tok == ABRE_PENSAR, 0, tt))))
            if nt_ != tt:
                tl.store(caidas_ptr + r * NT + tt,
                         tl.load(caidas_ptr + r * NT + tt) + caidas)
                caidas = largo * 0
                nb = tl.where(modo == 1, nt_, 0).to(tl.int64)
                if nb != b:
                    tl.store(ids_ptr + base + offs, wid, mask=m)
                    tl.store(ult_ptr + base + offs, wult, mask=m)
                    tl.store(punt_ptr + base + offs, wpunt, mask=m)
                    b = nb
                    base = (r * NT + b) * N
                    wid = tl.load(ids_ptr + base + offs, mask=m, other=-1)
                    wult = tl.load(ult_ptr + base + offs, mask=m, other=0)
                    wpunt = tl.load(punt_ptr + base + offs, mask=m, other=0.0)
                    mu = offs < tl.load(n_ptr + r * NT + b)
                tt = nt_
            normal = tok < ESPECIALES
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
            caidas += ((~hallada) & ocupado & normal).to(tl.int64)
            sel = tl.where(hallada, hit, offs == s) & normal
            wid = tl.where(sel, tok, wid)
            wpunt = tl.where(sel, tl.where(hallada, renovado, 1.0), wpunt)
            wult = tl.where(sel, gi.to(tl.int32), wult)
        tl.store(ids_ptr + base + offs, wid, mask=m)
        tl.store(ult_ptr + base + offs, wult, mask=m)
        tl.store(punt_ptr + base + offs, wpunt, mask=m)
        tl.store(largo_ptr + r, largo + ns)
        tl.store(caidas_ptr + r * NT + tt, tl.load(caidas_ptr + r * NT + tt) + caidas)
