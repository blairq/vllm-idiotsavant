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

Correcciones (``corr`` g por tramo): cada lugar de la lista lleva una marca (``corr3``
int8) «la ultima vez salio como correccion del rechazo»; ``empujar`` multiplica su w por
1 + g. Con g 0 la marca no se lee (carga con mascara apagada) y w * 1 = w: los mismos
bits; ``anotar`` solo lleva las marcas con ``CORR`` (constante: con g 0 en todo, el
kernel de antes mas una cuenta).

Pares (``PARES``, constante del arranque ``VLLM_Q4_VIVO_PARES_N``): por pedido una
tabla de dispersion directa (clave = token anterior, ``S`` sucesores con su ultima
aparicion); ``anotar`` agrega cada emitido como sucesor del anterior y ``empujar``,
solo en la posicion 0, suma ``beta_pares`` a los sucesores del ultimo token emitido,
DESPUES del empujon de la lista (se suman: son dos evidencias distintas).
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
def _hash(x, NK):
    """Lugar de la clave ``x`` (token >= 0) en una tabla de ``NK`` (potencia de 2)."""
    return ((x.to(tl.int64) * 2654435761) % 4294967296) & (NK - 1)


@triton.jit
def _map_col(wid, ini, fin, mapa_ptr, vocab_tot, USA_MAPA: tl.constexpr):
    """Traduce token global -> (en_rango, columna_local) con o sin mapa recortado."""
    if USA_MAPA:
        ok_id = (wid >= 0) & (wid < vocab_tot)
        col = tl.load(mapa_ptr + tl.where(ok_id, wid, 0), mask=ok_id, other=-1)
        ok = ok_id & (col >= 0)
        return ok, tl.where(ok, col, 0).to(tl.int64)
    ok = (wid >= ini) & (wid < fin)
    return ok, tl.where(ok, wid - ini, 0).to(tl.int64)


@triton.jit
def _lista_cruzada(logits_ptr, stride_l, fila, ids_ptr, ult_ptr, punt_ptr, corr_ptr,
                   base, ini, fin, mapa_ptr, vocab_tot, N, beta, dec, forma, vida,
                   largo, g, TOPE: tl.constexpr, BLOCK_N: tl.constexpr,
                   USA_MAPA: tl.constexpr):
    """(mascara, punteros a los logits, w sin el factor de cruce) de la lista que
    empieza en ``base`` (``empujar_kernel`` con listas por tramo y cruce)."""
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    wid = tl.load(ids_ptr + base + offs, mask=m, other=-1)
    wult = tl.load(ult_ptr + base + offs, mask=m, other=0)
    wpunt = tl.load(punt_ptr + base + offs, mask=m, other=0.0)
    # sin & con un escalar float en la mascara (el interprete de Triton no lo acepta)
    wc = tl.load(corr_ptr + base + offs, mask=m, other=0).to(tl.float32)
    wc = tl.where(g > 0, wc, 0.0)
    d = (largo - 1 - wult).to(tl.float32)
    w = _peso(beta, dec, forma, vida, wpunt, d, TOPE) * (1.0 + g * wc)
    en_r, loc = _map_col(wid, ini, fin, mapa_ptr, vocab_tot, USA_MAPA)
    ok = m & en_r & (w > 0)
    return ok, logits_ptr + fila.to(tl.int64) * stride_l + loc, w


@triton.jit
def empujar_kernel(logits_ptr, stride_l, req_ptr, beta_ptr, dec_ptr, forma_ptr,
                   vida_ptr, ids_ptr, ult_ptr, punt_ptr, largo_ptr, modo_ptr,
                   cruce_ptr, tramo_ptr, corr_ptr, g_ptr, bp_ptr, prev_ptr, pkey_ptr,
                   psuc_ptr, ini, fin, mapa_ptr, vocab_tot, P, N, NK, NT: tl.constexpr,
                   TOPE: tl.constexpr, BLOCK_N: tl.constexpr, PARES: tl.constexpr,
                   S: tl.constexpr, USA_MAPA: tl.constexpr = False):
    fila = tl.program_id(0)
    r = tl.load(req_ptr + fila).to(tl.int64)
    rs = tl.where(r >= 0, r, 0)
    j = fila % P
    beta = tl.load(beta_ptr + rs * P + j)
    g = tl.load(g_ptr + rs)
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
                                         ult_ptr, punt_ptr, corr_ptr,
                                         (rs * NT + 0) * N, ini, fin, mapa_ptr,
                                         vocab_tot, N, beta, dec, forma, vida, largo,
                                         g, TOPE, BLOCK_N, USA_MAPA)
            ok1, p1, w1 = _lista_cruzada(logits_ptr, stride_l, fila, ids_ptr,
                                         ult_ptr, punt_ptr, corr_ptr,
                                         (rs * NT + 1) * N, ini, fin, mapa_ptr,
                                         vocab_tot, N, beta, dec, forma, vida, largo,
                                         g, TOPE, BLOCK_N, USA_MAPA)
            ok2, p2, w2 = _lista_cruzada(logits_ptr, stride_l, fila, ids_ptr,
                                         ult_ptr, punt_ptr, corr_ptr,
                                         (rs * NT + 2) * N, ini, fin, mapa_ptr,
                                         vocab_tot, N, beta, dec, forma, vida, largo,
                                         g, TOPE, BLOCK_N, USA_MAPA)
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
            # marca de correccion: solo con g > 0 (si no, w * 1 = w)
            wc = tl.load(corr_ptr + base + offs, mask=m, other=0).to(tl.float32)
            wc = tl.where(g > 0, wc, 0.0)
            d = (largo - 1 - wult).to(tl.float32)
            w = _peso(beta, dec, forma, vida, wpunt, d, TOPE) * (1.0 + g * wc)
            en_r, loc = _map_col(wid, ini, fin, mapa_ptr, vocab_tot, USA_MAPA)
            ok = m & en_r & (w > 0)
            ptr = logits_ptr + fila.to(tl.int64) * stride_l + loc
            orig = tl.load(ptr, mask=ok, other=0.0)
            nuevo = (orig.to(tl.float32) + w).to(logits_ptr.dtype.element_ty)
            tl.store(ptr, nuevo, mask=ok)
    if PARES:
        bp = tl.load(bp_ptr + rs)
        if (r >= 0) & (bp > 0) & (j == 0):
            # despues de lo escrito por la lista (se suma encima)
            tl.debug_barrier()
            prev = tl.load(prev_ptr + rs)
            h = _hash(tl.maximum(prev, 0), NK)
            key = tl.load(pkey_ptr + rs * NK + h)
            soffs = tl.arange(0, S)
            suc = tl.load(psuc_ptr + (rs * NK + h) * S + soffs)
            en_r, loc = _map_col(suc, ini, fin, mapa_ptr, vocab_tot, USA_MAPA)
            ok = (prev >= 0) & (key == prev) & en_r
            ptr = logits_ptr + fila.to(tl.int64) * stride_l + loc
            orig = tl.load(ptr, mask=ok, other=0.0)
            tl.store(ptr, (orig.to(tl.float32) + bp).to(logits_ptr.dtype.element_ty),
                     mask=ok)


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
def _busca(ids_ptr, ult_ptr, punt_ptr, corr_ptr, base, N, e, dft, beta, dec, forma,
           vida, largo, g, TOPE: tl.constexpr, BLOCK_N: tl.constexpr,
           CORR: tl.constexpr):
    """En la lista que empieza en ``base``: (``e`` esta, w de ``e``, w de ``dft``,
    ``e`` marcada como correccion, ``dft`` marcada) con el peso y las marcas de
    antes del paso."""
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    wid = tl.load(ids_ptr + base + offs, mask=m, other=-1)
    wult = tl.load(ult_ptr + base + offs, mask=m, other=0)
    wpunt = tl.load(punt_ptr + base + offs, mask=m, other=0.0)
    if CORR:
        wc = tl.load(corr_ptr + base + offs, mask=m, other=0).to(tl.int32)
    else:
        wc = (offs * 0).to(tl.int32)
    d = (largo - 1 - wult).to(tl.float32)
    w = _peso(beta, dec, forma, vida, wpunt, d, TOPE) * (1.0 + g * wc.to(tl.float32))
    hit = m & (wid == e)
    hd = m & (wid == dft)
    return (tl.max(hit.to(tl.int32), 0), tl.max(tl.where(hit, w, 0.0), 0),
            tl.max(tl.where(hd, w, 0.0), 0), tl.max(tl.where(hit, wc, 0), 0),
            tl.max(tl.where(hd, wc, 0), 0))


@triton.jit
def _sumar(ptr, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10):
    """Las 11 cuentas de ``CUENTAS`` (en ese orden) a partir de ``ptr``."""
    tl.atomic_add(ptr, a0.to(tl.int64))
    tl.atomic_add(ptr + 1, a1.to(tl.int64))
    tl.atomic_add(ptr + 2, a2.to(tl.int64))
    tl.atomic_add(ptr + 3, a3.to(tl.int64))
    tl.atomic_add(ptr + 4, a4.to(tl.int64))
    tl.atomic_add(ptr + 5, a5.to(tl.int64))
    tl.atomic_add(ptr + 6, a6.to(tl.int64))
    tl.atomic_add(ptr + 7, a7.to(tl.int64))
    tl.atomic_add(ptr + 8, a8.to(tl.int64))
    tl.atomic_add(ptr + 9, a9.to(tl.int64))
    tl.atomic_add(ptr + 10, a10.to(tl.int64))


@triton.jit
def anotar_kernel(idx_ptr, smp_ptr, stride_s, ns_ptr, grupo_ptr, tramo_ptr,
                  borr_ptr, stride_b, cand_ptr, val_ptr, beta_ptr, dec_ptr,
                  forma_ptr, vida_ptr, ids_ptr, ult_ptr, punt_ptr, largo_ptr,
                  cuentas_ptr, caidas_ptr, n_ptr, modo_ptr, cruce_ptr, corr_ptr,
                  g_ptr, brazo_ptr, cbr_ptr, bp_ptr, prev_ptr, pkey_ptr, psuc_ptr,
                  pult_ptr, cpar_ptr, veces_ptr, KMAX, P, N, NK,
                  NG, NT: tl.constexpr, NC: tl.constexpr, NCP: tl.constexpr,
                  ESPECIALES: tl.constexpr,
                  ABRE_PENSAR: tl.constexpr, CIERRA_PENSAR: tl.constexpr,
                  ABRE_HERR: tl.constexpr, CIERRA_HERR: tl.constexpr,
                  TOPE: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_P: tl.constexpr, CORR: tl.constexpr, ALT: tl.constexpr,
                  PARES: tl.constexpr, S: tl.constexpr, VECES: tl.constexpr):
    """``CORR``: lleva las marcas de correccion (si no, no las toca y la cuenta
    ``marcado_corr`` queda en 0); ``ALT``: tambien cuenta por brazo de ``alternar``
    (``cbr``); ``PARES``: cuentas de la posicion 0 contra la tabla de pares y
    anotacion de cada emitido como sucesor del anterior; ``VECES``: lleva por lugar
    las apariciones desde que entro (``veces3``, para la capa correctora)."""
    i = tl.program_id(0)
    r = tl.load(idx_ptr + i).to(tl.int64)
    if r >= 0:
        ns = tl.load(ns_ptr + i).to(tl.int32)
        largo = tl.load(largo_ptr + r)
        forma = tl.load(forma_ptr + r)
        vida = tl.load(vida_ptr + r)
        modo = tl.load(modo_ptr + r)
        cruce = tl.load(cruce_ptr + r)
        if CORR:
            gc = tl.load(g_ptr + r)
            # hubo propuesta (antes de consumirla, abajo)
            hay = (tl.load(cand_ptr + r * P * K) >= 0).to(tl.int32)
        else:
            gc = tl.load(cruce_ptr + r) * 0.0
            hay = r.to(tl.int32) * 0
        if PARES:
            prev0 = tl.load(prev_ptr + r)
        else:
            prev0 = r.to(tl.int32) * 0 - 1
        g = tl.minimum(tl.maximum(tl.load(grupo_ptr + r).to(tl.int32), 0), NG - 1)
        t = tl.minimum(tl.maximum(tl.load(tramo_ptr + r).to(tl.int32), 0), NT - 1)
        if ALT:
            brazo = tl.load(brazo_ptr + r).to(tl.int32)
        else:
            brazo = t * 0 + 1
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
                marca = e * 0
                marca_d = e * 0
                w_e = beta * 0.0
                w_d = beta * 0.0
                for bb in tl.static_range(NT):
                    f = tl.where(modo == 1, tl.where(t == bb, 1.0, cruce),
                                 tl.where(bb == 0, 1.0, 0.0))
                    if f > 0:
                        h, we, wd, mc, md = _busca(ids_ptr, ult_ptr, punt_ptr, corr_ptr,
                                               (r * NT + bb) * N, N, e, dft, beta,
                                               dec, forma, vida, largo, gc, TOPE,
                                               BLOCK_N, CORR)
                        en_ven = tl.maximum(en_ven, h)
                        w_e = tl.maximum(w_e, we * f)
                        w_d = tl.maximum(w_d, wd * f)
                        marca = tl.maximum(marca, mc)
                        # solo donde la palabra del borrador tiene w (esta en esa
                        # lista con factor > 0)
                        marca_d = tl.maximum(marca_d, md * (wd * f > 0).to(tl.int32))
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
                # la emitida estaba en la lista marcada como correccion
                marcado = (en_ven * marca).to(tl.int32)
                # la palabra del borrador en esta posicion (aceptada en la clase
                # aceptada, rechazada en la de rechazo), y si estaba entre los 16
                # SOLO por el empujon (sin su w quedaba debajo del 16.o)
                prop = ((dft >= 0) & ((dft == e) == (clase == 0))).to(tl.int32)
                eqd = cands == dft
                v_d = tl.sum(tl.where(eqd, vals, 0.0), 0)
                prop_pb = (prop * tl.max(eqd.to(tl.int32), 0)
                           * (w_d > 0).to(tl.int32) * ((v_d - w_d) < v16).to(tl.int32))
                # la emitida estaba en la lista pero no entre los 16
                fuera = en_ven * (1 - en16)
                # la propuesta del borrador estaba en la lista marcada como
                # correccion (y empujada)
                prop_marc = (prop * (w_d > 0).to(tl.int32) * marca_d).to(tl.int32)
                ic = ((((g * NT + t) * P + j) * 2 + clase) * NC).to(tl.int64)
                _sumar(cuentas_ptr + ic, c0 * 0 + 1, en_ven, en16, con_beta, por_beta,
                       emp, marcado, prop, prop_pb, fuera, prop_marc)
                if ALT:
                    if g == 0:
                        # por brazo (solo el grupo vivo): [brazo, tramo, clase, NC]
                        ib = (((brazo * NT + t) * 2 + clase) * NC).to(tl.int64)
                        _sumar(cbr_ptr + ib, c0 * 0 + 1, en_ven, en16, con_beta,
                               por_beta, emp, marcado, prop, prop_pb, fuera,
                               prop_marc)
                if PARES:
                    if j == 0:
                        # posicion 0: el anterior es el ultimo token emitido
                        bp = tl.load(bp_ptr + r)
                        hp = _hash(tl.maximum(prev0, 0), NK)
                        key = tl.load(pkey_ptr + r * NK + hp)
                        soffs = tl.arange(0, S)
                        suc = tl.load(psuc_ptr + (r * NK + hp) * S + soffs)
                        vale = (prev0 >= 0) & (prev0 < ESPECIALES) & (key == prev0)
                        es_suc = (tl.max((suc == e).to(tl.int32), 0)
                                  * vale.to(tl.int32))
                        d_suc = (tl.max((suc == dft).to(tl.int32), 0)
                                 * vale.to(tl.int32))
                        empuje = (bp > 0).to(tl.int32)
                        con_p = en16 * es_suc * empuje
                        por_p = con_p * ((v_e - bp) < v16).to(tl.int32)
                        borr_p = ((dft >= 0) & (d_suc > 0) & (empuje > 0)
                                  & ((dft == e) == (clase == 0))).to(tl.int32)
                        # la del borrador entre los 16 solo por el empujon de pares
                        borr_pp = (borr_p * tl.max(eqd.to(tl.int32), 0)
                                   * ((v_d - bp) < v16).to(tl.int32))
                        fuera_p = es_suc * (1 - en16)
                        ip = ((((g * 2 + brazo) * NT + t) * 2 + clase)
                              * NCP).to(tl.int64)
                        tl.atomic_add(cpar_ptr + ip, (c0 * 0 + 1).to(tl.int64))
                        tl.atomic_add(cpar_ptr + ip + 1, es_suc.to(tl.int64))
                        tl.atomic_add(cpar_ptr + ip + 2, con_p.to(tl.int64))
                        tl.atomic_add(cpar_ptr + ip + 3, por_p.to(tl.int64))
                        tl.atomic_add(cpar_ptr + ip + 4, borr_p.to(tl.int64))
                        tl.atomic_add(cpar_ptr + ip + 5, prop.to(tl.int64))
                        tl.atomic_add(cpar_ptr + ip + 6, borr_pp.to(tl.int64))
                        tl.atomic_add(cpar_ptr + ip + 7, fuera_p.to(tl.int64))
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
        if CORR:
            wcor = tl.load(corr_ptr + base + offs, mask=m, other=0)
        if VECES:
            wvec = tl.load(veces_ptr + base + offs, mask=m, other=0)
        mu = offs < tl.load(n_ptr + r * NT + b)
        caidas = largo * 0
        prev = prev0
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
                    if CORR:
                        tl.store(corr_ptr + base + offs, wcor, mask=m)
                    if VECES:
                        tl.store(veces_ptr + base + offs, wvec, mask=m)
                    b = nb
                    base = (r * NT + b) * N
                    wid = tl.load(ids_ptr + base + offs, mask=m, other=-1)
                    wult = tl.load(ult_ptr + base + offs, mask=m, other=0)
                    wpunt = tl.load(punt_ptr + base + offs, mask=m, other=0.0)
                    if CORR:
                        wcor = tl.load(corr_ptr + base + offs, mask=m, other=0)
                    if VECES:
                        wvec = tl.load(veces_ptr + base + offs, mask=m, other=0)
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
            if VECES:
                wvec = tl.where(sel, tl.where(hallada, wvec + 1, 1), wvec)
            if CORR:
                # correccion: la emitida en la posicion del rechazo (j = ns - 1 < P,
                # con propuesta); aceptada: la borra; la bonificacion (j = P) y los
                # pasos sin propuesta no la cambian (una nueva entra sin marca)
                es_corr = (hay > 0) & (j == ns - 1) & (j < P)
                es_acept = (hay > 0) & (j < ns - 1)
                nueva = tl.where(es_corr, 1, tl.where(es_acept, 0, wcor))
                wcor = tl.where(sel, tl.where(hallada, nueva,
                                              es_corr.to(wcor.dtype)),
                                wcor).to(wcor.dtype)
            if PARES:
                # tok como sucesor de prev (los dos normales)
                if (prev >= 0) & (prev < ESPECIALES) & normal:
                    hp = _hash(prev, NK)
                    kp = pkey_ptr + r * NK + hp
                    sb = (r * NK + hp) * S
                    soffs = tl.arange(0, S)
                    key = tl.load(kp)
                    suc = tl.load(psuc_ptr + sb + soffs)
                    pu = tl.load(pult_ptr + sb + soffs)
                    otra = key != prev
                    suc = tl.where(otra, -1, suc)
                    pu = tl.where(otra, 0, pu)
                    hs = suc == tok
                    ya = tl.max(hs.to(tl.int32), 0) > 0
                    lugar = tl.argmin(tl.where(suc < 0, -1, pu), 0)
                    sel_s = tl.where(ya, hs, soffs == lugar)
                    suc = tl.where(sel_s, tok, suc)
                    pu = tl.where(sel_s, gi.to(tl.int32), pu)
                    tl.store(kp, prev)
                    tl.store(psuc_ptr + sb + soffs, suc)
                    tl.store(pult_ptr + sb + soffs, pu)
                prev = tok
        tl.store(ids_ptr + base + offs, wid, mask=m)
        tl.store(ult_ptr + base + offs, wult, mask=m)
        tl.store(punt_ptr + base + offs, wpunt, mask=m)
        if CORR:
            tl.store(corr_ptr + base + offs, wcor, mask=m)
        if VECES:
            tl.store(veces_ptr + base + offs, wvec, mask=m)
        if PARES:
            tl.store(prev_ptr + r, prev)
        tl.store(largo_ptr + r, largo + ns)
        tl.store(caidas_ptr + r * NT + tt, tl.load(caidas_ptr + r * NT + tt) + caidas)
