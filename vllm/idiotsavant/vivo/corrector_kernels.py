# SPDX-License-Identifier: Apache-2.0
"""Kernels de la capa correctora del borrador (``corrector.py``; formato y senales en
``corrector_formato.py``); la referencia en torch de cada uno esta en
``corrector.py`` (la que corre en la CPU).

* ``ngramas_kernel``: despues de verificar, fuera del grafo, por pedido: cada token
  emitido entra a la tabla de n-gramas del pedido como continuacion de los n = 1..8
  anteriores (``HIST`` ultimos tokens en ``hist``, el mas nuevo primero) y se corre
  ``hist``. La tabla es de direccion abierta con sondeo lineal de ``SONDEO``
  lugares: clave int64 (0 = vacio) y conteo int32; sin lugar, la insercion se
  pierde y suma ``desbordes``.
* ``senales_pos_kernel`` y ``senales_prev_kernel``: dentro del grafo, antes del
  recorrido, en dos lanzamientos: el primero por (pedido, posicion j) copia
  ``out = pares`` y calcula lo que no depende de prev (la lista del pedido, la
  posicion siguiente, el camino y la entrada de la oculta sin las senales); el
  segundo por (pedido, j, prev), en paralelo, las 19 senales de ``SENALES_VIVO``
  de cada (prev, k), la MLP y la fila de ``out = pares + tau_j * T * clip(g, -G,
  G)`` en float32 (con la ranura 0 en servicio, ``out = pares`` convertido: los
  mismos valores que lee el recorrido). Guarda x (f16) y g (f16) por fila para la
  captura. Con ``ESTADO`` (formato 2) suma ``W1[:, ENT - DE:] . r_j`` (r de
  ``corrector.Corrector._estado``) a la entrada de la oculta; sin ``ESTADO`` ese
  codigo no se compila. Las mismas cuentas que el kernel de un solo lanzamiento
  (que recorria los 16 prev en serie): los mismos bits.
* Captura liviana, fuera del grafo, un lanzamiento por parte en vez de una cadena
  de operaciones de torch: ``captura_propuesta_kernel`` (lo de la propuesta a la
  fila del bloque, los mismos bits que ``CapturaLiviana._propuesto_ref``),
  ``captura_emitido_kernel`` (lo emitido y ``ns``) y ``rechazo_lse_kernel`` +
  ``rechazo_lp_kernel`` (log p del Qwen4 en los K candidatos: log sum exp en
  float32 por tramos del vocabulario, sin copiar los logits).

Clave de un n-grama (n tokens de contexto, el mas nuevo c_1, y el token k): ``A_n =
sum_{m=1..n} (c_m + 1) * MUL^m`` (aritmetica int64 con vuelta), ``h = A_n + k + 1``
y ``clave = mezcla(h, n) | 1`` (``_mezcla``, splitmix64 con desplazamientos
aritmeticos, los mismos en torch). Lugar inicial ``(clave ^ (clave >> 33)) & (NL -
1)``.
"""

from vllm.triton_utils import tl, triton

# constexpr: un kernel compilado para la placa no lee globales comunes (el
# interprete si, por eso la prueba de CPU no lo veia)
MUL = tl.constexpr(1099511628211)
C1 = tl.constexpr(-7046029254386353131)   # 0x9E3779B97F4A7C15 en int64
C2 = tl.constexpr(-4658895280553007687)   # 0xBF58476D1CE4E5B9
C3 = tl.constexpr(-7723592293110705685)   # 0x94D049BB133111EB
HIST = tl.constexpr(8)
SONDEO = tl.constexpr(8)


@triton.jit
def _mezcla(h, n):
    z = h + (n.to(tl.int64) + 1) * C1
    z = (z ^ (z >> 30)) * C2
    z = (z ^ (z >> 27)) * C3
    z = z ^ (z >> 31)
    return z | 1


@triton.jit
def _buscar(nkey_ptr, ncnt_ptr, base, clave, NL):
    """(esta, conteo) de cada clave (cualquier forma) en la tabla de ``base``."""
    b0 = (clave ^ (clave >> 33)) & (NL - 1)
    esta = clave == 0
    cnt = (clave * 0).to(tl.int32)
    alto = clave == 0
    for i in tl.static_range(SONDEO):
        b = (b0 + i) & (NL - 1)
        kk = tl.load(nkey_ptr + base + b)
        hit = (kk == clave) & (~alto)
        cnt = tl.where(hit, tl.load(ncnt_ptr + base + b), cnt)
        esta = esta | hit
        alto = alto | hit | (kk == 0)
    return esta, cnt


@triton.jit(do_not_specialize=["stride_s", "KMAX"])
def ngramas_kernel(idx_ptr, smp_ptr, stride_s, ns_ptr, nkey_ptr, ncnt_ptr,
                   hist_ptr, nh_ptr, desb_ptr, NL, KMAX):
    i = tl.program_id(0)
    r = tl.load(idx_ptr + i).to(tl.int64)
    if r >= 0:
        ns = tl.load(ns_ptr + i).to(tl.int32)
        o = tl.arange(0, HIST)
        hist = tl.load(hist_ptr + r * HIST + o).to(tl.int64)
        nh = tl.load(nh_ptr + r)
        base = r * NL
        smp = smp_ptr + i.to(tl.int64) * stride_s
        perdidas = nh * 0
        for j in range(0, KMAX):
            if j < ns:
                tok = tl.load(smp + j).to(tl.int64)
                a = tok * 0
                pw = tok * 0 + 1
                for n in tl.static_range(1, HIST + 1):
                    if n <= nh:
                        c = tl.sum(tl.where(o == n - 1, hist, 0), 0)
                        pw = pw * MUL
                        a = a + (c + 1) * pw
                        clave = _mezcla(a + tok + 1, a * 0 + n)
                        b0 = (clave ^ (clave >> 33)) & (NL - 1)
                        hecho = clave == 0
                        for s in tl.static_range(SONDEO):
                            b = (b0 + s) & (NL - 1)
                            kk = tl.load(nkey_ptr + base + b)
                            igual = (kk == clave) & (~hecho)
                            vacio = (kk == 0) & (~hecho)
                            if igual:
                                tl.store(ncnt_ptr + base + b,
                                         tl.load(ncnt_ptr + base + b) + 1)
                            if vacio:
                                tl.store(nkey_ptr + base + b, clave)
                                tl.store(ncnt_ptr + base + b, 1)
                            hecho = hecho | igual | vacio
                        perdidas += (~hecho).to(tl.int32)
                # el mas nuevo primero
                corrida = tl.sum(tl.where(o[:, None] - 1 == o[None, :],
                                          hist[None, :], 0), 1)
                hist = tl.where(o == 0, tok, corrida)
                nh = tl.minimum(nh + 1, HIST)
        tl.store(hist_ptr + r * HIST + o, hist.to(tl.int32))
        tl.store(nh_ptr + r, nh)
        if perdidas > 0:
            tl.atomic_add(desb_ptr, perdidas.to(tl.int64))


@triton.jit
def _peso(beta, dec, forma, vida, punt, d, TOPE: tl.constexpr):
    caida = tl.where(dec > 0, tl.exp2(-d / tl.maximum(dec, 1e-6)), 1.0)
    s = punt * tl.where(vida > 0, tl.exp2(-d / tl.maximum(vida, 1e-6)), 1.0)
    lista = tl.minimum(s, TOPE) / TOPE
    f = tl.where(forma == 0, 1.0, tl.where(forma == 1, caida, lista))
    return beta * f


@triton.jit
def _capa(acc, x, w1_ptr, f, ENT: tl.constexpr, OC: tl.constexpr):
    oo = tl.arange(0, OC)
    col = tl.load(w1_ptr + oo * ENT + f)
    return acc + x[:, None] * col[None, :]


@triton.jit
def _guardar(x_ptr, base, x, f, D: tl.constexpr, K: tl.constexpr):
    ok = tl.arange(0, K)
    tl.store(x_ptr + base + ok * D + f, x.to(tl.float16))


# lo de ``senales_pos_kernel`` para ``senales_prev_kernel``, por (pedido, j): 11
# filas [K] float32 (``fa``), prim y el camino int64 (``ia``, K + 8) y la entrada
# de la oculta sin las senales (``ha``, OC)
FA = tl.constexpr(11)


@triton.jit
def senales_pos_kernel(
        pares_ptr, out_ptr, cand_ptr, req_ptr, temp_ptr, tau_ptr, tramo_ptr,
        grupo_ptr,
        ids_ptr, ult_ptr, punt_ptr, veces_ptr, corr_ptr, beta_ptr, dec_ptr,
        forma_ptr, vida_ptr, largo_ptr, modo_ptr, cruce_ptr,
        nkey_ptr, ncnt_ptr, NL,
        w1_ptr, b1_ptr, uso_ptr, apag_ptr, r_ptr,
        fa_ptr, ia_ptr, ha_ptr,
        N, VIVO,
        P: tl.constexpr, K: tl.constexpr, NT: tl.constexpr, D: tl.constexpr,
        OC: tl.constexpr, ENT: tl.constexpr, BLOCK_C: tl.constexpr,
        TOPE: tl.constexpr, DE: tl.constexpr, ESTADO: tl.constexpr):
    """Por (pedido, j): ``out = pares`` y lo que no depende de prev (la lista del
    pedido, la posicion siguiente, el camino y la entrada de la oculta) a
    ``fa``/``ia``/``ha``."""
    r = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    ok = tl.arange(0, K)
    base_sc = (r * P + j) * K * K
    m2 = ok[:, None] * K + ok[None, :]
    sc = tl.load(pares_ptr + base_sc + m2).to(tl.float32)
    tl.store(out_ptr + base_sc + m2, sc)
    rs = tl.load(req_ptr + r * P).to(tl.int64)
    rs0 = tl.maximum(rs, 0)
    # apag: la orden medir {"senales": false} (solo para medir el costo)
    vivo = ((rs >= 0) & (tl.load(grupo_ptr + rs0).to(tl.int32) == VIVO)
            & (tl.load(apag_ptr) == 0))
    if vivo:
        uso = tl.load(uso_ptr)
        t = tl.minimum(tl.maximum(tl.load(tramo_ptr + rs0).to(tl.int32), 0), NT - 1)
        temp = tl.load(temp_ptr + rs0)
        tsafe = tl.where(temp != 0.0, temp, 1.0)
        cand = tl.load(cand_ptr + (r * P + j) * K + ok).to(tl.int64)
        # --- la lista del pedido ------------------------------------------------
        beta = tl.load(beta_ptr + rs0 * P + j)
        dec = tl.load(dec_ptr + rs0 * P + j)
        forma = tl.load(forma_ptr + rs0)
        vida = tl.load(vida_ptr + rs0)
        largo = tl.load(largo_ptr + rs0)
        modo = tl.load(modo_ptr + rs0)
        cruce = tl.load(cruce_ptr + rs0)
        en = ok * 0
        veces = ok * 0
        qwen = ok * 0
        dmin = (ok * 0).to(tl.float32) + 3.0e38
        w = (ok * 0).to(tl.float32)
        oc = tl.arange(0, BLOCK_C)
        for bb in tl.static_range(NT):
            f = tl.where(modo == 1, tl.where(t == bb, 1.0, cruce),
                         tl.where(bb == 0, 1.0, 0.0))
            if f > 0:
                lb = (rs0 * NT + bb) * N
                for c0 in range(0, N, BLOCK_C):
                    mc = c0 + oc < N
                    ids = tl.load(ids_ptr + lb + c0 + oc, mask=mc, other=-1)
                    hit = (ids[None, :].to(tl.int64) == cand[:, None]) & (
                        ids[None, :] >= 0)
                    hay = tl.max(hit.to(tl.int32), 1)
                    ult = tl.load(ult_ptr + lb + c0 + oc, mask=mc, other=0)
                    pun = tl.load(punt_ptr + lb + c0 + oc, mask=mc, other=0.0)
                    vec = tl.load(veces_ptr + lb + c0 + oc, mask=mc, other=0)
                    cor = tl.load(corr_ptr + lb + c0 + oc, mask=mc,
                                  other=0).to(tl.int32)
                    u_k = tl.sum(tl.where(hit, ult[None, :], 0), 1)
                    p_k = tl.sum(tl.where(hit, pun[None, :], 0.0), 1)
                    v_k = tl.sum(tl.where(hit, vec[None, :], 0), 1)
                    c_k = tl.sum(tl.where(hit, cor[None, :], 0), 1)
                    d_k = (largo - 1 - u_k).to(tl.float32)
                    w_k = _peso(beta, dec, forma, vida, p_k, d_k, TOPE) * f
                    en = tl.maximum(en, hay)
                    veces = tl.where(hay > 0, tl.maximum(veces, v_k), veces)
                    qwen = tl.where(hay > 0, tl.maximum(qwen, c_k), qwen)
                    dmin = tl.where(hay > 0, tl.minimum(dmin, d_k), dmin)
                    w = tl.where(hay > 0, tl.maximum(w, w_k), w)
        enf = en.to(tl.float32)
        x_veces = tl.log2(1.0 + veces.to(tl.float32)) / 4.0 * enf
        x_lej = tl.where(en > 0, tl.log2(1.0 + tl.maximum(dmin, 0.0)) / 11.0, 0.0)
        x_qwen = (qwen > 0).to(tl.float32) * enf
        # --- la posicion siguiente ----------------------------------------------
        o8 = tl.arange(0, 8)
        nbase = rs0 * NL
        zero = (ok * 0).to(tl.float32)
        s_qmax = zero
        s_ent = zero
        s_lse = zero
        s_n = zero
        s_pri = zero
        s_hay = zero
        prim = cand * 0
        if j < P - 1:
            tau2 = tl.load(tau_ptr + rs0 * P + j + 1)
            nx = tl.load(pares_ptr + base_sc + K * K + m2).to(tl.float32) / (
                tau2 * tsafe)
            mx = tl.max(nx, 1)
            lse = mx + tl.log(tl.sum(tl.exp(nx - mx[:, None]), 1))
            lq2 = nx - lse[:, None]
            q2 = tl.exp(lq2)
            s_qmax = tl.max(q2, 1)
            s_ent = -tl.sum(q2 * lq2, 1) / 2.772588722239781
            lc = lse - tl.sum(lse, 0) / K
            s_lse = tl.minimum(tl.maximum(lc, -30.0), 30.0) / 10.0
            cand2 = tl.load(cand_ptr + (r * P + j + 1) * K + ok).to(tl.int64)
            # el primero de la fila de cada k (empates: el menor indice)
            es_max = nx == mx[:, None]
            ip = tl.min(tl.where(es_max, ok[None, :], K), 1)
            prim = tl.sum(tl.where(ok[None, :] == ip[:, None], cand2[None, :], 0), 1)
            a1 = (cand + 1) * MUL
            cl = _mezcla(a1[:, None] + cand2[None, :] + 1, a1[:, None] * 0 + 1)
            e2, _ = _buscar(nkey_ptr, ncnt_ptr, nbase, cl, NL)
            s_n = tl.sum(e2.to(tl.float32), 1) / 16.0
            ep, _ = _buscar(nkey_ptr, ncnt_ptr, nbase,
                            _mezcla(a1 + prim + 1, a1 * 0 + 1), NL)
            s_pri = ep.to(tl.float32)
            s_hay = zero + 1.0
        # --- camino de mayor puntaje hasta j - 2 -------------------------------
        camino = o8.to(tl.int64) * 0
        fila = 0
        for i in range(0, j - 1):
            rv = tl.load(pares_ptr + (r * P + i) * K * K + fila * K + ok).to(
                tl.float32)
            mv = tl.max(rv, 0)
            ix = tl.min(tl.where(rv == mv, ok, K), 0)
            ci = tl.load(cand_ptr + (r * P + i) * K + ix).to(tl.int64)
            camino = tl.where(o8 == i, ci, camino)
            fila = ix
        # --- la entrada de la oculta sin las senales; con el estado (formato 2),
        # mas W1[:, ENT - DE:] . r_j
        ws = uso.to(tl.int64) * OC
        oo = tl.arange(0, OC)
        w1 = w1_ptr + ws * ENT
        base_h = tl.load(b1_ptr + ws + oo) + tl.load(w1 + oo * ENT + D + t) + tl.load(
            w1 + oo * ENT + D + NT + j)
        if ESTADO:
            oe = tl.arange(0, DE)
            rv = tl.load(r_ptr + (r * P + j) * DE + oe)
            wr = tl.load(w1 + oo[:, None] * ENT + (ENT - DE) + oe[None, :])
            base_h = base_h + tl.sum(wr * rv[None, :], 1)
        fa = fa_ptr + (r * P + j) * FA * K + ok
        tl.store(fa, w)
        tl.store(fa + K, enf)
        tl.store(fa + 2 * K, x_veces)
        tl.store(fa + 3 * K, x_lej)
        tl.store(fa + 4 * K, x_qwen)
        tl.store(fa + 5 * K, s_qmax)
        tl.store(fa + 6 * K, s_ent)
        tl.store(fa + 7 * K, s_lse)
        tl.store(fa + 8 * K, s_n)
        tl.store(fa + 9 * K, s_pri)
        tl.store(fa + 10 * K, s_hay)
        ia = ia_ptr + (r * P + j) * (K + 8)
        tl.store(ia + ok, prim)
        tl.store(ia + K + o8, camino)
        tl.store(ha_ptr + (r * P + j) * OC + oo, base_h)


@triton.jit
def senales_prev_kernel(
        pares_ptr, out_ptr, unario_ptr, cand_ptr, ancla_ptr, req_ptr, temp_ptr,
        tau_ptr, grupo_ptr,
        pkey_ptr, psuc_ptr, NKP,
        nkey_ptr, ncnt_ptr, hist_ptr, nh_ptr, NL,
        w1_ptr, w2_ptr, b2_ptr, uso_ptr, tope_ptr, apag_ptr,
        x_ptr, g_ptr, fa_ptr, ia_ptr, ha_ptr,
        VIVO,
        P: tl.constexpr, K: tl.constexpr, D: tl.constexpr, OC: tl.constexpr,
        ENT: tl.constexpr, ESPECIALES: tl.constexpr, PARES: tl.constexpr,
        S: tl.constexpr):
    """Por (pedido, j, prev) (con j = 0, solo prev 0: el ancla): las 19 senales,
    la MLP, g, x y la fila ``prev`` de ``out`` (despues de ``senales_pos_kernel``,
    en la misma corriente)."""
    r = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    p = tl.program_id(2)
    ok = tl.arange(0, K)
    base_sc = (r * P + j) * K * K
    rs = tl.load(req_ptr + r * P).to(tl.int64)
    rs0 = tl.maximum(rs, 0)
    vivo = ((rs >= 0) & (tl.load(grupo_ptr + rs0).to(tl.int32) == VIVO)
            & (tl.load(apag_ptr) == 0) & ((j > 0) | (p == 0)))
    if vivo:
        uso = tl.load(uso_ptr)
        tope = tl.load(tope_ptr)
        temp = tl.load(temp_ptr + rs0)
        tsafe = tl.where(temp != 0.0, temp, 1.0)
        tau = tl.load(tau_ptr + rs0 * P + j)
        esc = tau * tsafe
        cand = tl.load(cand_ptr + (r * P + j) * K + ok).to(tl.int64)
        fa = fa_ptr + (r * P + j) * FA * K + ok
        w = tl.load(fa)
        enf = tl.load(fa + K)
        x_veces = tl.load(fa + 2 * K)
        x_lej = tl.load(fa + 3 * K)
        x_qwen = tl.load(fa + 4 * K)
        s_qmax = tl.load(fa + 5 * K)
        s_ent = tl.load(fa + 6 * K)
        s_lse = tl.load(fa + 7 * K)
        s_n = tl.load(fa + 8 * K)
        s_pri = tl.load(fa + 9 * K)
        s_hay = tl.load(fa + 10 * K)
        o8 = tl.arange(0, 8)
        ia = ia_ptr + (r * P + j) * (K + 8)
        prim = tl.load(ia + ok)
        camino = tl.load(ia + K + o8)
        hist = tl.load(hist_ptr + rs0 * 8 + o8).to(tl.int64)
        nh = tl.load(nh_ptr + rs0)
        nbase = rs0 * NL
        zero = (ok * 0).to(tl.float32)
        ancla = tl.load(ancla_ptr + r).to(tl.int64)
        unar = tl.load(unario_ptr + (r * P + j) * K + ok).to(tl.float32)
        ws = uso.to(tl.int64) * OC
        oo = tl.arange(0, OC)
        w1 = w1_ptr + ws * ENT
        base_h = tl.load(ha_ptr + (r * P + j) * OC + oo)
        # --- la fila prev -------------------------------------------------------
        s = tl.load(pares_ptr + base_sc + p * K + ok).to(tl.float32)
        if j == 0:
            prev = ancla
        else:
            prev = tl.load(cand_ptr + (r * P + j - 1) * K + p).to(tl.int64)
        xq = (s - w) / esc
        mq = tl.max(xq, 0)
        lse_q = mq + tl.log(tl.sum(tl.exp(xq - mq), 0))
        lq = xq - lse_q
        x_lq = tl.maximum(lq, -30.0) / 10.0
        masa = tl.sum(tl.exp(lq) * enf, 0)
        x_llq = enf * x_lq
        x_lmasa = enf * masa
        x_llmasa = enf * tl.maximum(tl.log(masa), -10.0) / 10.0
        x_suc = zero
        if PARES:
            hp = ((tl.maximum(prev, 0) * 2654435761) % 4294967296) & (NKP - 1)
            key = tl.load(pkey_ptr + rs0 * NKP + hp)
            so = tl.arange(0, S)
            sucv = tl.load(psuc_ptr + (rs0 * NKP + hp) * S + so).to(tl.int64)
            vale = (prev >= 0) & (prev < ESPECIALES) & (key.to(tl.int64) == prev)
            x_suc = (tl.max((sucv[None, :] == cand[:, None]).to(tl.int32), 1)
                     * vale.to(tl.int32)).to(tl.float32)
        x_par = (s - unar) / 10.0
        # contexto, el mas nuevo primero: j = 0, hist; j >= 1, prev, el camino
        # (c*_{j-2} .. c*_0) y hist
        ih = o8 - tl.where(j == 0, 0, j)
        hv = tl.sum(tl.where(o8[None, :] == ih[:, None], hist[None, :], 0), 1)
        cv = tl.sum(tl.where(o8[None, :] == (j - 1 - o8)[:, None],
                             camino[None, :], 0), 1)
        ctx = tl.where(j == 0, hv,
                       tl.where(o8 == 0, prev, tl.where(o8 <= j - 1, cv, hv)))
        nc = tl.where(j == 0, nh, tl.minimum(j + nh, 8))
        a = (cand * 0).to(tl.int64)
        pw = a + 1
        vivo_l = ok >= 0
        largo_k = ok * 0
        vp = ok * 0
        for n in tl.static_range(1, 9):
            c = tl.sum(tl.where(o8 == n - 1, ctx, 0), 0)
            pw = pw * MUL
            a = a + (c + 1) * pw
            e_n, c_n = _buscar(nkey_ptr, ncnt_ptr, nbase,
                               _mezcla(a + cand + 1, a * 0 + n), NL)
            vivo_l = vivo_l & e_n & (n <= nc)
            largo_k += vivo_l.to(tl.int32)
            if n == 1:
                vp = tl.where(e_n & (n <= nc), c_n, 0)
        x_largo = largo_k.to(tl.float32) / 8.0
        x_vpar = tl.log(1.0 + vp.to(tl.float32)) / 5.0
        x_pri2 = zero
        if j < P - 1:
            a2 = (cand + 1) * MUL + (prev + 1) * MUL * MUL
            e3, _ = _buscar(nkey_ptr, ncnt_ptr, nbase,
                            _mezcla(a2 + prim + 1, a2 * 0 + 2), NL)
            x_pri2 = (e3 & (nc >= 1)).to(tl.float32)
        # --- MLP ----------------------------------------------------------------
        acc = base_h[None, :] + zero[:, None]
        acc = _capa(acc, x_lq, w1, 0, ENT, OC)
        acc = _capa(acc, enf, w1, 1, ENT, OC)
        acc = _capa(acc, x_veces, w1, 2, ENT, OC)
        acc = _capa(acc, x_lej, w1, 3, ENT, OC)
        acc = _capa(acc, x_qwen, w1, 4, ENT, OC)
        acc = _capa(acc, x_suc, w1, 5, ENT, OC)
        acc = _capa(acc, x_llq, w1, 6, ENT, OC)
        acc = _capa(acc, x_lmasa, w1, 7, ENT, OC)
        acc = _capa(acc, x_llmasa, w1, 8, ENT, OC)
        acc = _capa(acc, x_par, w1, 9, ENT, OC)
        acc = _capa(acc, x_largo, w1, 10, ENT, OC)
        acc = _capa(acc, x_vpar, w1, 11, ENT, OC)
        acc = _capa(acc, s_qmax, w1, 12, ENT, OC)
        acc = _capa(acc, s_ent, w1, 13, ENT, OC)
        acc = _capa(acc, s_lse, w1, 14, ENT, OC)
        acc = _capa(acc, s_n, w1, 15, ENT, OC)
        acc = _capa(acc, s_pri, w1, 16, ENT, OC)
        acc = _capa(acc, x_pri2, w1, 17, ENT, OC)
        acc = _capa(acc, s_hay, w1, 18, ENT, OC)
        h = tl.maximum(acc, 0.0)
        gk = tl.sum(h * tl.load(w2_ptr + ws + oo)[None, :], 1) + tl.load(
            b2_ptr + uso)
        gk = tl.minimum(tl.maximum(gk, -tope), tope)
        gk = tl.where(uso > 0, gk, 0.0)
        if uso > 0:
            tl.store(out_ptr + base_sc + p * K + ok, s + tau * temp * gk)
        fb = ((r * P + j) * K + p) * K
        tl.store(g_ptr + fb + ok, gk.to(tl.float16))
        xb = fb * D
        _guardar(x_ptr, xb, x_lq, 0, D, K)
        _guardar(x_ptr, xb, enf, 1, D, K)
        _guardar(x_ptr, xb, x_veces, 2, D, K)
        _guardar(x_ptr, xb, x_lej, 3, D, K)
        _guardar(x_ptr, xb, x_qwen, 4, D, K)
        _guardar(x_ptr, xb, x_suc, 5, D, K)
        _guardar(x_ptr, xb, x_llq, 6, D, K)
        _guardar(x_ptr, xb, x_lmasa, 7, D, K)
        _guardar(x_ptr, xb, x_llmasa, 8, D, K)
        _guardar(x_ptr, xb, x_par, 9, D, K)
        _guardar(x_ptr, xb, x_largo, 10, D, K)
        _guardar(x_ptr, xb, x_vpar, 11, D, K)
        _guardar(x_ptr, xb, s_qmax, 12, D, K)
        _guardar(x_ptr, xb, s_ent, 13, D, K)
        _guardar(x_ptr, xb, s_lse, 14, D, K)
        _guardar(x_ptr, xb, s_n, 15, D, K)
        _guardar(x_ptr, xb, s_pri, 16, D, K)
        _guardar(x_ptr, xb, x_pri2, 17, D, K)
        _guardar(x_ptr, xb, s_hay, 18, D, K)


# --- captura liviana (``corrector.CapturaLiviana``), fuera del grafo ------------------


@triton.jit(do_not_specialize=[
    "cs0", "cs1", "bs0", "bs1", "NTEMP", "ms0", "cts0", "prs0", "NPAR", "BI", "B32",
    "B16", "g0", "MAXR", "SOBRA"])
def captura_propuesta_kernel(
        idx_ptr, cand_ptr, cs0, cs1, borr_ptr, bs0, bs1,
        ssrv_ptr, x_ptr, g_ptr,
        tramo_ptr, grupo_ptr, tau_ptr, minp_ptr, temp_ptr, NTEMP,
        mask_ptr, ms0, cuentas_ptr, cts0, params_ptr, prs0, NPAR, topk_ptr,
        rv_ptr, tope,
        bi_ptr, BI, b32_ptr, B32, b16_ptr, B16, fila_de_ptr, g0, MAXR, SOBRA,
        O_CAND: tl.constexpr, O_IDX: tl.constexpr, O_PC: tl.constexpr,
        O_PP: tl.constexpr, O_TRAMO: tl.constexpr, O_GRUPO: tl.constexpr,
        O_RV: tl.constexpr, O_S: tl.constexpr, O_LP: tl.constexpr,
        O_TAU: tl.constexpr, O_MINP: tl.constexpr, O_MP: tl.constexpr,
        O_X: tl.constexpr, O_G: tl.constexpr,
        P: tl.constexpr, K: tl.constexpr, D: tl.constexpr, KD: tl.constexpr,
        PEN: tl.constexpr, PENS: tl.constexpr, FILT: tl.constexpr):
    """Por (fila i del lote, j): lo de la propuesta a la fila ``g0 + i`` del
    bloque (campos de ``corrector._I32/_F32/_F16``); el programa j = 0 pone ademas
    lo de la fila entera y la ranura -> fila en ``fila_de``."""
    i = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    ok = tl.arange(0, K)
    r = tl.load(idx_ptr + i).to(tl.int64)
    seguro = tl.where(r >= 0, r, MAXR)
    fg = g0 + i
    cand = tl.load(cand_ptr + i * cs0 + j * cs1 + ok)
    borr = tl.load(borr_ptr + i * bs0 + j * bs1).to(tl.int64)
    pos = tl.min(tl.where(cand.to(tl.int64) == borr, ok, K), 0)
    pos = tl.where(pos == K, 0, pos)
    # la fila recorrida en j: la elegida en j - 1 (en j = 0, la 0)
    ja = tl.maximum(j - 1, 0)
    ca = tl.load(cand_ptr + i * cs0 + ja * cs1 + ok)
    ba = tl.load(borr_ptr + i * bs0 + ja * bs1).to(tl.int64)
    fila = tl.min(tl.where(ca.to(tl.int64) == ba, ok, K), 0)
    fila = tl.where((fila == K) | (j == 0), 0, fila)
    bi = bi_ptr + fg * BI
    tl.store(bi + O_CAND + j * K + ok, cand.to(tl.int32))
    tl.store(bi + O_IDX + j, pos.to(tl.int32))
    if PEN:
        rr = tl.where(r >= 0, r, 0)
        ids = cand.to(tl.int64)
        palabra = tl.load(mask_ptr + rr * ms0 + ids // 32)
        bit = (palabra >> (ids % 32).to(palabra.dtype)) & 1
        cnt = tl.minimum(tl.load(cuentas_ptr + rr * cts0 + ids), 32767)
        tl.store(bi + O_PC + j * K + ok, cnt.to(tl.int32))
        tl.store(bi + O_PP + j * K + ok, bit.to(tl.int32))
    else:
        tl.store(bi + O_PC + j * K + ok, ok * 0 - 1)
        tl.store(bi + O_PP + j * K + ok, ok * 0 + 255)
    tl.store(bi + O_TRAMO + j, tl.load(tramo_ptr + seguro).to(tl.int32))
    b32 = b32_ptr + fg * B32
    base = ((i * P + j) * K + fila) * K
    tl.store(b32 + O_S + j * K + ok, tl.load(ssrv_ptr + base + ok))
    tl.store(b32 + O_LP + j * K + ok, (ok * 0).to(tl.float32) + float("nan"))
    tl.store(b32 + O_TAU + j, tl.load(tau_ptr + seguro * P + j).to(tl.float32))
    tl.store(b32 + O_MINP + j, tl.load(minp_ptr + seguro * P + j).to(tl.float32))
    b16 = b16_ptr + fg * B16
    okd = tl.arange(0, KD)
    mx = okd < K * D
    tl.store(b16 + O_X + j * K * D + okd, tl.load(x_ptr + base * D + okd, mask=mx),
             mask=mx)
    tl.store(b16 + O_G + j * K + ok, tl.load(g_ptr + base + ok))
    if j == 0:
        tl.store(bi + O_GRUPO, tl.load(grupo_ptr + seguro).to(tl.int32))
        tl.store(bi + O_RV, tl.load(rv_ptr))
        tl.store(bi + O_RV + 1, tl.load(rv_ptr + 1))
        temp = tl.load(temp_ptr + tl.minimum(seguro, NTEMP - 1)).to(tl.float32)
        rep = 1.0
        frec = 0.0
        pres = 0.0
        min_p = 0.0
        top_k = 16777216.0
        top_p = 1.0
        sg = tl.minimum(seguro, NPAR - 1)
        if PENS:
            rep = tl.load(params_ptr + sg)
            frec = tl.load(params_ptr + prs0 + sg)
            pres = tl.load(params_ptr + 2 * prs0 + sg)
        if FILT:
            top_p = tl.load(params_ptr + 3 * prs0 + sg)
            min_p = tl.load(params_ptr + 4 * prs0 + sg)
            top_k = tl.minimum(tl.load(topk_ptr + sg), 16777216).to(tl.float32)
        mp = b32 + O_MP
        tl.store(mp, temp)
        tl.store(mp + 1, rep)
        tl.store(mp + 2, frec)
        tl.store(mp + 3, pres)
        tl.store(mp + 4, min_p)
        tl.store(mp + 5, top_k)
        tl.store(mp + 6, top_p)
        tl.store(mp + 7, tope)
        tl.store(fila_de_ptr + seguro, tl.where(r >= 0, fg, SOBRA))


@triton.jit(do_not_specialize=["ss0", "NCOL", "BI", "MAXR"])
def captura_emitido_kernel(idx_ptr, smp_ptr, ss0, NCOL, ns_ptr, fila_de_ptr, bi_ptr,
                           BI, MAXR, O_EMIT: tl.constexpr, P: tl.constexpr,
                           PB: tl.constexpr):
    """Por fila del lote: lo emitido ([P + 1], -1 despues de ``ns``) y ``ns`` a la
    fila de la propuesta de su ranura."""
    i = tl.program_id(0).to(tl.int64)
    r = tl.load(idx_ptr + i).to(tl.int64)
    fila = tl.load(fila_de_ptr + tl.where(r >= 0, r, MAXR))
    ns = tl.load(ns_ptr + i).to(tl.int32)
    o = tl.arange(0, PB)
    cols = tl.minimum(NCOL, P + 1)
    v = tl.load(smp_ptr + i * ss0 + o, mask=o < cols, other=-1).to(tl.int32)
    emit = tl.where((o < cols) & (o < ns), v, -1)
    emit = tl.where(o == P + 1, ns, emit)
    tl.store(bi_ptr + fila * BI + O_EMIT + o, emit, mask=o < P + 2)


@triton.jit
def _fila_borrador(j, cu_ptr, NREQ, est_ptr, paso_ptr, P: tl.constexpr,
                   BR: tl.constexpr):
    """(borrador, ranura, paso) de la fila j de los logits: si es una posicion del
    borrador (no la del token extra) de un pedido con ranura."""
    o = tl.arange(0, BR)
    cu1 = tl.load(cu_ptr + 1 + o, mask=o < NREQ, other=0)
    req = tl.sum(((cu1 <= j) & (o < NREQ)).to(tl.int32), 0)
    n = tl.load(cu_ptr + req + 1) - tl.load(cu_ptr + req)
    p = tl.load(paso_ptr + j).to(tl.int64)
    e = tl.load(est_ptr + j).to(tl.int64)
    return (p < n - 1) & (p < P) & (e >= 0), e, p


@triton.jit(do_not_specialize=["xs0", "V", "CH", "NREQ"])
def rechazo_lse_kernel(x_ptr, xs0, V, CH, cu_ptr, NREQ, est_ptr, paso_ptr, part_ptr,
                       P: tl.constexpr, NPART: tl.constexpr, BR: tl.constexpr,
                       BV: tl.constexpr):
    """Por (fila de los logits, tramo del vocabulario de ``CH``): maximo y suma de
    exp en float32 del tramo (solo las filas del borrador)."""
    j = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1)
    borr, _, _ = _fila_borrador(j, cu_ptr, NREQ, est_ptr, paso_ptr, P, BR)
    if borr:
        ov = tl.arange(0, BV)
        mv = tl.full([BV], float("-inf"), tl.float32)
        sv = tl.zeros([BV], tl.float32)
        lo = t * CH
        hi = tl.minimum(lo + CH, V)
        for c0 in range(lo, hi, BV):
            m = c0 + ov < hi
            v = tl.load(x_ptr + j * xs0 + c0 + ov, mask=m,
                        other=float("-inf")).to(tl.float32)
            nm = tl.maximum(mv, v)
            vale = nm > float("-inf")
            sv = tl.where(vale, sv * tl.exp(mv - nm) + tl.exp(v - nm), 0.0)
            mv = nm
        M = tl.max(mv, 0)
        S = tl.sum(tl.where(mv > float("-inf"), sv * tl.exp(mv - M), 0.0), 0)
        tl.store(part_ptr + (j * NPART + t) * 2, M)
        tl.store(part_ptr + (j * NPART + t) * 2 + 1, S)


@triton.jit(do_not_specialize=["xs0", "V", "NREQ", "ks0", "ks1", "LS"])
def rechazo_lp_kernel(x_ptr, xs0, V, cu_ptr, NREQ, est_ptr, paso_ptr, part_ptr,
                      cache_ptr, ks0, ks1, fila_de_ptr, lp_ptr, LS,
                      O_LP: tl.constexpr, P: tl.constexpr, K: tl.constexpr,
                      NPART: tl.constexpr, BR: tl.constexpr):
    """Por fila de los logits del borrador: lse = log sum exp de los tramos de
    ``rechazo_lse_kernel`` y la log p de los K candidatos de su posicion
    (``logits[id] - lse``) a la fila de la propuesta de su ranura."""
    j = tl.program_id(0).to(tl.int64)
    borr, e, p = _fila_borrador(j, cu_ptr, NREQ, est_ptr, paso_ptr, P, BR)
    if borr:
        ot = tl.arange(0, NPART)
        m = tl.load(part_ptr + (j * NPART + ot) * 2)
        s = tl.load(part_ptr + (j * NPART + ot) * 2 + 1)
        M = tl.max(m, 0)
        S = tl.sum(tl.where(m > float("-inf"), s * tl.exp(m - M), 0.0), 0)
        lse = M + tl.log(S)
        ok = tl.arange(0, K)
        ids = tl.load(cache_ptr + e * ks0 + p * ks1 + ok).to(tl.int64)
        ids = tl.minimum(tl.maximum(ids, 0), V - 1)
        v = tl.load(x_ptr + j * xs0 + ids).to(tl.float32)
        fila = tl.load(fila_de_ptr + e)
        tl.store(lp_ptr + fila * LS + O_LP + p * K + ok, v - lse)
