"""Emulacion de sk70_gdn_decode1 (GDN de Qwen4, decode de un token, TP=2) en CPU.

Es la especificacion del kernel: las mismas operaciones fp32 (mul, suma y fma con
redondeo al mas cercano y .ftz), en el mismo orden, con las funciones propias de
sk50_emu (exp, 1/x, 1/sqrt, softplus, sigmoide). El fuente compilado en CPU tiene que
dar estos bits (tests/idiotsavant/test_sk70_emu.py) y la placa tambien
(tests/idiotsavant/test_sk70.py).

Por placa: 8 cabezas K, 16 V, 128 x 128, conv de 4 sobre 4096 canales.

Formas (bf16 como uint16):
    qkvz [N, sq]  q [0, 1024) | k [1024, 2048) | v [2048, 4096) | z [4096, 6144)
    ba   [N, sq]  b [0, 16) | a [16, 32)
    cw   [4096, 4]; cs [bloques, 4096, 3] (token 0 = el mas viejo)
    st   [bloques, 16, 128 (v), 128 (k)] fp32; sidx [N] int32 (<= 0: relleno)
    nega, dtb [16] fp32 (-exp(A_log) y dt_bias); nw [128] fp32 (peso de la norma)
Salida: y [N, 16, 128] uint16; cs y st se actualizan en el lugar.

Sin dependencias de vllm: solo numpy y sk50_emu (al lado, por ruta).
"""

import importlib.util
import pathlib

import numpy as np

_ruta = pathlib.Path(__file__).resolve().parent / "sk50_emu.py"
_spec = importlib.util.spec_from_file_location("sk50_emu_base", _ruta)
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

H, NV, KD, VD = 8, 16, 128, 128
DIM = 2 * H * KD + NV * VD  # 4096 canales de la conv
OFF_K, OFF_V, OFF_Z = H * KD, 2 * H * KD, DIM
_F = np.float32
EPS = _F(1e-6)
ESCALA_Q = np.array(0x3DB504F3, np.uint32).view(np.float32)  # 128^-0.5 en fp32
INV_VD = _F(1.0 / 128.0)
UNO = _F(1.0)

mul, suma, fma = B.mul, B.suma, B.fma
exp_det, rec_det, rsqrt_det = B.exp_det, B.rec_det, B.rsqrt_det
softplus_det, sigmoide_det = B.softplus_det, B.sigmoide_det


def bf(u):
    """bf16 (uint16) -> fp32 por bits."""
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def a_bf(x):
    """fp32 -> bf16 al par sobre los bits (sin NaN)."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def redondear_bf(x):
    return bf(a_bf(x))


def suma4(p):
    """suma4 del kernel sobre el ultimo eje (4)."""
    return suma(suma(suma(p[..., 0], p[..., 1]), p[..., 2]), p[..., 3])


def suma_warp(v):
    """Mariposa 16, 8, 4, 2, 1 sobre el ultimo eje (32 carriles)."""
    return B.suma_warp(v)


def conv_silu(w, s0, s1, s2, x):
    """w [..., 4] uint16; s0, s1, s2, x uint16. Conv de 4 con SiLU, en bf16 (fp32)."""
    acc = mul(bf(w[..., 0]), bf(s0))
    acc = fma(bf(w[..., 1]), bf(s1), acc)
    acc = fma(bf(w[..., 2]), bf(s2), acc)
    acc = fma(bf(w[..., 3]), bf(x), acc)
    return redondear_bf(mul(acc, rec_det(suma(exp_det(-acc), UNO))))


def l2(x, escala):
    """x [128] -> x / |x| (con EPS) por escala, como el warp 0 o 1 del kernel."""
    x4 = x.reshape(32, 4)
    r = rsqrt_det(suma(suma_warp(suma4(mul(x4, x4))), EPS))
    return mul(mul(x4, r), escala).reshape(KD)


def gdn_decode1(qkvz, ba, cw, cs, st, sidx, nega, dtb, nw):
    n_tok = qkvz.shape[0]
    y = np.zeros((n_tok, NV, VD), np.uint16)
    for n in range(n_tok):
        blq = int(sidx[n])
        if blq <= 0:
            continue
        fila = qkvz[n]
        viejo = cs[blq].copy()  # [4096, 3]
        canales = np.arange(DIM)
        xc = conv_silu(cw[canales], viejo[:, 0], viejo[:, 1], viejo[:, 2],
                       fila[:DIM])
        cs[blq][:, :2] = viejo[:, 1:]
        cs[blq][:, 2] = fila[:DIM]
        for hv in range(NV):
            h = hv // 2
            q = l2(xc[h * KD:(h + 1) * KD], ESCALA_Q)
            k = l2(xc[OFF_K + h * KD:OFF_K + (h + 1) * KD], UNO)
            g = mul(nega[hv], softplus_det(suma(bf(ba[n, NV + hv]), dtb[hv])))
            e, beta = exp_det(g), sigmoide_det(bf(ba[n, hv]))
            v = xc[OFF_V + hv * VD:OFF_V + (hv + 1) * VD]
            a = mul(st[blq, hv].reshape(VD, 32, 4), e)
            k4, q4 = k.reshape(32, 4), q.reshape(32, 4)
            hk = suma_warp(suma4(mul(a, k4)))
            d = mul(suma(v, -hk), beta)
            a = fma(d[:, None, None], k4, a)
            o = redondear_bf(suma_warp(suma4(mul(a, q4))))
            st[blq, hv] = a.reshape(VD, KD)
            # norma: el warp lleva 32 filas seguidas, un valor por carril
            sq = suma_warp(mul(o, o).reshape(4, 32))
            var = mul(suma(suma(suma(sq[0], sq[1]), sq[2]), sq[3]), INV_VD)
            rstd = rsqrt_det(suma(var, EPS))
            z = bf(fila[OFF_Z + hv * VD:OFF_Z + (hv + 1) * VD])
            y[n, hv] = a_bf(mul(mul(mul(o, rstd), nw), sigmoide_det(z)))
    return y


def oraculo(qkvz, ba, cw, cs, st, sidx, a_log, dtb, nw, productos_bf16=False):
    """La cuenta de la cadena de hoy en fp64, con los redondeos a bf16 que hay entre los
    tres kernels Triton (salida de la conv, o, salida). Mismas formas; st se
    actualiza. ``productos_bf16``: ademas, como _causal_conv1d_update_kernel
    (``acc += matrix_x * matrix_w`` con los dos en bf16), cada producto de la conv
    redondeado a bf16 y sumado en fp32 en orden: la cuenta de Triton."""
    n_tok = qkvz.shape[0]
    y = np.zeros((n_tok, NV, VD), np.float64)
    def f(u):
        return bf(u).astype(np.float64)

    def r_bf(x):
        return f(a_bf(np.asarray(x, np.float64).astype(np.float32)))
    for n in range(n_tok):
        blq = int(sidx[n])
        if blq <= 0:
            continue
        fila = qkvz[n]
        ventana = np.concatenate([f(cs[blq]), f(fila[:DIM])[:, None]], 1)  # [4096, 4]
        if productos_bf16:
            p4 = a_bf((ventana * f(cw)).astype(np.float32))
            acc = np.zeros(DIM, np.float32)
            for j in range(4):
                acc = (acc + bf(p4[:, j])).astype(np.float32)
            acc = acc.astype(np.float64)
        else:
            acc = (ventana * f(cw)).sum(1)
        xc = r_bf(acc / (1.0 + np.exp(-acc)))
        cs[blq] = np.concatenate([cs[blq][:, 1:], fila[:DIM, None]], 1)
        for hv in range(NV):
            h = hv // 2
            q = xc[h * KD:(h + 1) * KD]
            k = xc[OFF_K + h * KD:OFF_K + (h + 1) * KD]
            q = q / np.sqrt((q * q).sum() + 1e-6) * KD**-0.5
            k = k / np.sqrt((k * k).sum() + 1e-6)
            x = f(ba[n, NV + hv]) + float(dtb[hv])
            g = -np.exp(float(a_log[hv])) * (np.log1p(np.exp(x)) if x <= 20 else x)
            beta = 1.0 / (1.0 + np.exp(-f(ba[n, hv])))
            v = xc[OFF_V + hv * VD:OFF_V + (hv + 1) * VD]
            s = st[blq, hv].astype(np.float64) * np.exp(g)
            d = (v - s @ k) * beta
            s = s + np.outer(d, k)
            o = r_bf(s @ q)
            st[blq, hv] = s.astype(np.float32)
            rstd = 1.0 / np.sqrt((o * o).mean() + 1e-6)
            z = f(fila[OFF_Z + hv * VD:OFF_Z + (hv + 1) * VD])
            y[n, hv] = o * rstd * nw.astype(np.float64) / (1.0 + np.exp(-z))
    return y
