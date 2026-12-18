# SPDX-License-Identifier: Apache-2.0
"""Kernel de la capa int8 de la cabeza del borrador (``cabeza_i8.py``; la cuenta y
su referencia entera en ``cabeza_i8_formato.emular``). Un programa por fila, la
ranura en servicio leida de la placa (``uso``): dentro del grafo del borrador, sin
sincronizar. Solo enteros: productos int8 x int8 sumados en int32, multiplicador y
corrimiento en int64, saturacion a [-127, 127]. Ninguna operacion de punto
flotante."""

from vllm.triton_utils import tl, triton


@triton.jit
def _redondear(v, m, s):
    """(v * m + medio(s)) >> s en int64, medio(s) = 2^(s - 1) si s > 0, 0 si no."""
    uno = tl.full(v.shape, 1, tl.int64)
    medio = tl.where(s > 0, uno << tl.maximum(s - 1, 0), 0)
    return (v * m + medio) >> s


@triton.jit
def capa_i8_kernel(x_ptr, y_ptr, V_ptr, b_ptr, mv_ptr, sv_ptr, U_ptr, mu_ptr,
                   su_ptr, uso_ptr, HS: tl.constexpr, R: tl.constexpr,
                   BK: tl.constexpr, BC: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    s = tl.load(uso_ptr).to(tl.int64)
    orr = tl.arange(0, R)
    acc = tl.zeros([R], dtype=tl.int32)
    for k0 in range(0, HS, BK):
        ok = k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + t * HS + ok).to(tl.int32)
        v = tl.load(V_ptr + (s * R + orr[:, None]) * HS + ok[None, :]).to(tl.int32)
        acc += tl.sum(v * x[None, :], axis=1)
    a = tl.maximum(acc + tl.load(b_ptr + s * R + orr), 0).to(tl.int64)
    mv = tl.load(mv_ptr + s * R + orr).to(tl.int64)
    sv = tl.load(sv_ptr + s * R + orr).to(tl.int64)
    z = tl.minimum(_redondear(a, mv, sv), 127).to(tl.int32)
    for c0 in range(0, HS, BC):
        oc = c0 + tl.arange(0, BC)
        u = tl.load(U_ptr + (s * HS + oc[:, None]) * R + orr[None, :]).to(tl.int32)
        d = tl.sum(u * z[None, :], axis=1).to(tl.int64)
        mu = tl.load(mu_ptr + s * HS + oc).to(tl.int64)
        su = tl.load(su_ptr + s * HS + oc).to(tl.int64)
        e = _redondear(d, mu, su)
        x = tl.load(x_ptr + t * HS + oc).to(tl.int64)
        y = tl.minimum(tl.maximum(x + e, -127), 127)
        tl.store(y_ptr + t * HS + oc, y.to(tl.int8))
