# SPDX-License-Identifier: Apache-2.0
"""Kernel de la tabla R2 del borrador (``tabla_r2.py``; formato, hash y referencia
en ``tabla_r2_formato.py``).

``tabla_r2_kernel``: dentro del grafo, despues de ``senales_prev_kernel`` de la
capa correctora (en la misma corriente), un lanzamiento por (pedido, j, prev) (con
j = 0, solo prev 0: el ancla). Con la ranura de la tabla en servicio > 0 escribe la
fila ``out[prev] = pares[prev] + tau_j * T * clip(g, -G, G)`` (G el tope de la
correctora); con la ranura 0 no escribe nada (``out`` queda como lo dejo la
correctora). El hash en enteros de 64 bits: los productos en int64 con desborde
(los mismos bits que uint64) y los corrimientos sobre la vista uint64 (logicos).
"""

from vllm.triton_utils import tl, triton

C1 = tl.constexpr(-7046029254386353131)   # 0x9E3779B97F4A7C15 en int64
C2 = tl.constexpr(-4658895280553007687)   # 0xBF58476D1CE4E5B9


@triton.jit
def _lugar(x, BITS: tl.constexpr):
    u = x.to(tl.uint64, bitcast=True)
    u = u ^ (u >> 29)
    return (u >> (64 - BITS)).to(tl.int64)


@triton.jit
def _h1(a, BITS: tl.constexpr):
    return _lugar(a * C1, BITS)


@triton.jit
def _h2(a, b, BITS: tl.constexpr):
    return _lugar((a * C1 ^ b) * C2, BITS)


@triton.jit
def _h3(a, b, c, BITS: tl.constexpr):
    return _lugar(((a * C1 ^ b) * C2 ^ c) * C1, BITS)


@triton.jit
def tabla_r2_kernel(pares_ptr, out_ptr, cand_ptr, ancla_ptr, req_ptr, temp_ptr,
                    tau_ptr, grupo_ptr, apag_ptr, uso_ptr, tope_ptr, w_ptr,
                    hist_ptr, nh_ptr, HAS_HIST, g_ptr, HAS_G: tl.constexpr, VIVO,
                    P: tl.constexpr, K: tl.constexpr, NTOT: tl.constexpr,
                    OFF_A: tl.constexpr, OFF_B: tl.constexpr, BC: tl.constexpr,
                    BA: tl.constexpr, BB: tl.constexpr, NO_HAY: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    p = tl.program_id(2)
    ok = tl.arange(0, K)
    rs = tl.load(req_ptr + r * P).to(tl.int64)
    rs0 = tl.maximum(rs, 0)
    uso = tl.load(uso_ptr)
    vivo = ((rs >= 0) & (tl.load(grupo_ptr + rs0).to(tl.int32) == VIVO)
            & (tl.load(apag_ptr) == 0) & ((j > 0) | (p == 0)) & (uso > 0))
    if vivo:
        base_sc = (r * P + j) * K * K
        temp = tl.load(temp_ptr + rs0)
        tsafe = tl.where(temp != 0.0, temp, 1.0)
        tau = tl.load(tau_ptr + rs0 * P + j)
        tope = tl.load(tope_ptr)
        cand = tl.load(cand_ptr + (r * P + j) * K + ok).to(tl.int64)
        ancla = tl.load(ancla_ptr + r).to(tl.int64)
        if j == 0:
            prev = ancla
            if HAS_HIST != 0:
                nh = tl.load(nh_ptr + rs0)
                h1 = tl.load(hist_ptr + rs0 * 8 + 1).to(tl.int64)
                prev2 = tl.where(nh >= 2, h1, NO_HAY)
            else:
                prev2 = tl.full([], NO_HAY, tl.int64)
        elif j == 1:
            prev = tl.load(cand_ptr + (r * P + j - 1) * K + p).to(tl.int64)
            prev2 = ancla
        else:
            prev = tl.load(cand_ptr + (r * P + j - 1) * K + p).to(tl.int64)
            prev2 = tl.load(cand_ptr + (r * P + j - 2) * K).to(tl.int64)
        prev = tl.where(prev >= 0, prev, NO_HAY)
        prev2 = tl.where(prev2 >= 0, prev2, NO_HAY)
        wb = w_ptr + uso.to(tl.int64) * NTOT
        gc = tl.load(wb + _h1(cand, BC))
        pv = cand * 0 + prev
        pv2 = cand * 0 + prev2
        gb = tl.load(wb + OFF_B + _h2(pv, cand, BB))
        gt = tl.load(wb + OFF_B + _h3(pv2, pv, cand, BB))
        # A[h(t_m, t_k)] [m, k], solo la primera aparicion de cada t_m,
        # normalizada por sqrt(N_prim)
        ha = _h2(cand[:, None], cand[None, :], BA)
        ga = tl.load(wb + OFF_A + ha)
        igual = (cand[:, None] == cand[None, :]) & (ok[None, :] < ok[:, None])
        prim = tl.max(igual.to(tl.int32), 1) == 0
        n_prim = tl.maximum(tl.sum(prim.to(tl.float32), 0), 1.0)
        ga = tl.sum(tl.where(prim[:, None], ga, 0.0), 0) / tl.sqrt(n_prim)
        g = gc + ga + gb + gt
        g = tl.minimum(tl.maximum(g, -tope), tope)
        s = tl.load(pares_ptr + base_sc + p * K + ok).to(tl.float32)
        tl.store(out_ptr + base_sc + p * K + ok, s + tau * tsafe * g)
        if HAS_G != 0:
            fb = ((r * P + j) * K + p) * K
            tl.store(g_ptr + fb + ok, g.to(tl.float16))
