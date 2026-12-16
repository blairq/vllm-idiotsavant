# SPDX-License-Identifier: Apache-2.0
"""The signals kernel as it was in one piece (grid (pedido, j), the 16 prev rows in
a loop; ``corrector_kernels.py`` up to a9ce2cd67e), kept only so the GPU test
``test_vivo_corrector_placa.py::test_split_signals_same_bits`` can check that the
two-kernel version gives the same bits."""

from vllm.idiotsavant.vivo.corrector_kernels import (MUL, _buscar, _capa, _guardar,
                                                     _mezcla, _peso)
from vllm.triton_utils import tl, triton


@triton.jit
def senales_unido_kernel(
        pares_ptr, out_ptr, unario_ptr, cand_ptr, ancla_ptr, req_ptr, temp_ptr,
        tau_ptr, tramo_ptr, grupo_ptr,
        ids_ptr, ult_ptr, punt_ptr, veces_ptr, corr_ptr, beta_ptr, dec_ptr,
        forma_ptr, vida_ptr, largo_ptr, modo_ptr, cruce_ptr,
        pkey_ptr, psuc_ptr, NKP,
        nkey_ptr, ncnt_ptr, hist_ptr, nh_ptr, NL,
        w1_ptr, b1_ptr, w2_ptr, b2_ptr, uso_ptr, tope_ptr, apag_ptr,
        x_ptr, g_ptr, r_ptr,
        N, VIVO,
        P: tl.constexpr, K: tl.constexpr, NT: tl.constexpr, D: tl.constexpr,
        OC: tl.constexpr, ENT: tl.constexpr, BLOCK_C: tl.constexpr,
        TOPE: tl.constexpr, ESPECIALES: tl.constexpr, PARES: tl.constexpr,
        S: tl.constexpr, DE: tl.constexpr, ESTADO: tl.constexpr):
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
        tope = tl.load(tope_ptr)
        t = tl.minimum(tl.maximum(tl.load(tramo_ptr + rs0).to(tl.int32), 0), NT - 1)
        temp = tl.load(temp_ptr + rs0)
        tsafe = tl.where(temp != 0.0, temp, 1.0)
        tau = tl.load(tau_ptr + rs0 * P + j)
        esc = tau * tsafe
        cand = tl.load(cand_ptr + (r * P + j) * K + ok).to(tl.int64)
        # --- la lista del pedido (no depende de prev) ---------------------------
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
        # --- la posicion siguiente (no depende de prev) -------------------------
        o8 = tl.arange(0, 8)
        hist = tl.load(hist_ptr + rs0 * 8 + o8).to(tl.int64)
        nh = tl.load(nh_ptr + rs0)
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
        ancla = tl.load(ancla_ptr + r).to(tl.int64)
        unar = tl.load(unario_ptr + (r * P + j) * K + ok).to(tl.float32)
        npv = tl.where(j == 0, 1, K)
        # --- el estado de la posicion (formato 2): W1[:, ENT - DE:] . r_j, uno por
        # (pedido, j), el mismo en las celdas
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
        # --- por prev -----------------------------------------------------------
        for p in range(0, npv):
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
            # --- MLP ------------------------------------------------------------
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
