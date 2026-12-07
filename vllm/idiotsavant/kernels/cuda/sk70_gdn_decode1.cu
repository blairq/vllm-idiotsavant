// SPDX-License-Identifier: Apache-2.0
//
// FORMA sk70_gdn_decode1: tp=2 dtype=bf16 filas=1 estado=fp32 conv=bf16 cabezas_k=8 cabezas_v=16
//
// SK-70: paso de decode del GDN de Qwen4 con UN token por pedido y TP=2 (8 cabezas K, 16 cabezas V,
// 128 x 128 por placa), en UN lanzamiento: todo lo que hay entre el Marlin de in_proj (qkvz | ba
// juntos, gdn_juntas.py) y el de out_proj.
//
//     conv causal de 4 con SiLU y su estado      (lo que hacia _causal_conv1d_update_kernel)
//   + l2 de q y k, compuerta g y beta, recurrencia delta con estado fp32
//                                                (fused_recurrent_gated_delta_rule_packed_decode)
//   + norma RMS con compuerta sigmoide            (layer_norm_fwd_kernel, norm_before_gate)
//   y sin los dos rellenos con ceros de la salida (torch.zeros del forward y el zero_ de PN163).
//
// Grilla (8, 8, N): bloque = (cabeza K h, tajada s de 16 filas de v, token n), 256 hilos = 8 warps. El
// bloque lleva las filas 16 s .. 16 s + 15 de las DOS cabezas V de h (2 h y 2 h + 1): 32 filas de
// estado de 128 fp32 (16 KB que se leen y se escriben), cuatro por warp.
//
// La conv de q y k (256 canales de h) la hacen los 8 bloques de h, cada uno para si; la de v la hace
// solo el bloque dueno de esas 32 filas. Por eso el estado de la conv de v lo escribe su dueno apenas
// lo lee, y el de q y k lo escribe el ULTIMO bloque de h en llegar (contador por (token, h), atomico):
// cuando llega, los otros 7 ya leyeron su estado viejo. El ultimo bloque hace ademas la norma de las
// dos cabezas V (necesita las 128 filas, que vienen de los 8 bloques por un buffer fp32 global) y
// vuelve el contador a cero (sirve igual en el grafo siguiente). Quien es el ultimo no cambia ninguna
// cuenta: el resultado no depende del orden de los bloques.
//
// Numerica (no es bit a bit con la cadena Triton; ver gdn_sk70_q4.py y COMO_PROBAR):
//   - bf16 <-> fp32 con enteros (desplazamiento y redondeo al par sobre los bits): sin cvt.
//   - la conv suma los 4 productos en fp32 con fma (Triton redondea cada producto bf16 x bf16 a bf16
//     antes de sumar); la salida de la conv, o y la salida final se redondean a bf16 en los mismos
//     puntos que la cadena de hoy (los tres kernels se pasan bf16 por memoria).
//   - todo lo demas es fp32 con __fmaf_rn, __fmul_rn y __fadd_rn (ptxas no los funde ni reordena) y
//     las funciones propias de sk50 (exp, 1/x, 1/sqrt, softplus): nada aproximado ni division. Asi el
//     kernel da los mismos bits que sk70_emu.py, que es la especificacion.
//   - -exp(A_log) y dt_bias en fp32, y el peso de la norma en fp32, se preparan al cargar.
//
// Formas (todo literal salvo los pasos, en elementos):
//   qkvz   bf16 [N][sq]: q [0, 1024) | k [1024, 2048) | v [2048, 4096) | z [4096, 6144); fila de 16 B
//   ba     bf16 [N][sq] desde su base: b [0, 16) | a [16, 32)
//   cw     bf16 [4096][4] (peso de la conv, la columna 0 multiplica al token mas viejo)
//   cs     bf16, canal c del token j (0 = el mas viejo) del bloque i en cs[i cs_seq + c cs_dim + j cs_tok]
//   st     fp32, fila r de la cabeza V hv del bloque i en st[i st_seq + (hv 128 + r) 128 ...], 16 B
//   sidx   int32 [N]: bloque del estado del pedido; <= 0 = fila de relleno (salida cero, no escribe
//          estado: lo mismo que la cadena de hoy)
//   o32    fp32 [N][16][128] intermedio (o redondeado a bf16) y cnt uint32 [N][8] (nace y queda en cero)
//   y      bf16 [N][16][128]: la entrada de out_proj
//
// Punto flotante del contrato (por clase del PTX):
//   aritmetica   conv (1 mul + 3 fma) y SiLU (exp_det y rec_det) de 288 canales; l2 de q y k
//                (cuadrados, suma del warp, rsqrt_det); softplus, exp y sigmoide de g y beta; la
//                recurrencia (4 mul de la caida, 2 productos de 4 + suma del warp, 4 fma); la norma
//                (cuadrados, sumas, rsqrt_det, 2 mul) y la sigmoide de z
//   movimiento   cargas y guardas fp32 (estado, shared, o32, parametros)
//   conversion   solo las de exp_det (6 sitios): rintf (cvt.rni.f32.f32) y el entero del exponente
//                (cvt.rzi.s32.f32). Los bf16 se abren y se redondean con enteros.
//   comparacion  0 (fminf/fmaxf de exp_det cuentan como aritmetica; la escala de q se elige por bits)
//
// PTX-FP sk70_gdn_decode1: aritmetica=328 conversion=12 movimiento=87
// SASS-FP sk70_gdn_decode1: aritmetica=331 conversion=12

#define NV 16                   // cabezas V por placa
#define KD 128
#define VD 128
#define NS 8                    // tajadas de filas de v por cabeza K
#define RS 16                   // filas de v por tajada y cabeza V
#define OFF_K 1024
#define OFF_V 2048
#define OFF_Z 4096
#define EPS 1e-6f               // el de l2norm y el de la norma (rms_norm_eps del modelo)
#define INV_VD 0.0078125f       // 1/128, exacto

__device__ __forceinline__ float shx(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
__device__ __forceinline__ float con_signo(float x, unsigned s) { return __uint_as_float(__float_as_uint(x) ^ s); }

// bf16 -> fp32 y fp32 -> bf16 (al par) sobre los bits; no hay NaN en estas cuentas.
__device__ __forceinline__ float bf(unsigned b) { return __uint_as_float((b & 0xffffu) << 16); }
__device__ __forceinline__ unsigned a_bf(float x) {
    const unsigned u = __float_as_uint(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float redondear_bf(float x) { return __uint_as_float(a_bf(x) << 16); }

__device__ __forceinline__ float suma_warp(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = __fadd_rn(v, shx(v, m));
    return v;
}
__device__ __forceinline__ float suma4(float a, float b, float c, float d) {
    return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
}

// Las de sk50 (exp_det y rec_det son las de sk41), sin cambios.
__device__ __forceinline__ float exp_det(float t) {
    t = fminf(fmaxf(t, -80.f), 80.f);
    const float kf = rintf(__fmul_rn(t, 1.4426950408889634f));
    float r = __fmaf_rn(kf, -0.693145751953125f, t);
    r = __fmaf_rn(kf, -1.428606765330187e-06f, r);
    float p = 1.f / 5040.f;
    p = __fmaf_rn(p, r, 1.f / 720.f);
    p = __fmaf_rn(p, r, 1.f / 120.f);
    p = __fmaf_rn(p, r, 1.f / 24.f);
    p = __fmaf_rn(p, r, 1.f / 6.f);
    p = __fmaf_rn(p, r, 0.5f);
    p = __fmaf_rn(p, r, 1.f);
    p = __fmaf_rn(p, r, 1.f);
    return __fmul_rn(p, __int_as_float(((int)kf + 127) << 23));
}
__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
    const float nd = con_signo(d, 0x80000000u);
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(nd, y, 1.f), y);
    return y;
}
__device__ __forceinline__ float rsqrt_det(float x) {
    float y = __int_as_float(0x5F3759DF - (__float_as_int(x) >> 1));
    const float nhx = __fmul_rn(x, -0.5f);
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmul_rn(y, __fmaf_rn(__fmul_rn(nhx, y), y, 1.5f));
    return y;
}
__device__ __forceinline__ float softplus_det(float x) {
    const float u = exp_det(__uint_as_float(__float_as_uint(x) | 0x80000000u));
    const float s = __fmul_rn(u, rec_det(__fadd_rn(u, 2.f)));
    const float w = __fmul_rn(s, s);
    float p = 1.f / 15.f;
    p = __fmaf_rn(p, w, 1.f / 13.f);
    p = __fmaf_rn(p, w, 1.f / 11.f);
    p = __fmaf_rn(p, w, 1.f / 9.f);
    p = __fmaf_rn(p, w, 1.f / 7.f);
    p = __fmaf_rn(p, w, 1.f / 5.f);
    p = __fmaf_rn(p, w, 1.f / 3.f);
    p = __fmaf_rn(p, w, 1.f);
    return __fmaf_rn(__fmul_rn(s, 2.f), p, fmaxf(x, 0.f));
}
__device__ __forceinline__ float sigmoide_det(float x) {
    return rec_det(__fadd_rn(exp_det(con_signo(x, 0x80000000u)), 1.f));
}

// Conv de 4 con SiLU de un canal, redondeada a bf16 (lo que la cadena de hoy deja en memoria).
__device__ __forceinline__ float conv_silu(uint2 w, unsigned s0, unsigned s1, unsigned s2, unsigned x) {
    float acc = __fmul_rn(bf(w.x), bf(s0));
    acc = __fmaf_rn(bf(w.x >> 16), bf(s1), acc);
    acc = __fmaf_rn(bf(w.y), bf(s2), acc);
    acc = __fmaf_rn(bf(w.y >> 16), bf(x), acc);
    return redondear_bf(__fmul_rn(acc, rec_det(__fadd_rn(exp_det(con_signo(acc, 0x80000000u)), 1.f))));
}

extern "C" __global__ void __launch_bounds__(256, 1)
sk70_gdn_decode1(const unsigned short* __restrict__ qkvz, const unsigned short* __restrict__ ba, int sq,
                 const unsigned short* __restrict__ cw, unsigned short* cs, int cs_seq, int cs_dim,
                 int cs_tok, float* st, int st_seq, const int* __restrict__ sidx,
                 const float* __restrict__ nega, const float* __restrict__ dtb,
                 const float* __restrict__ nw, float* o32, unsigned* cnt, unsigned short* y) {
    __shared__ float QK[2 * KD];       // q y k de la cabeza K, despues de la conv (bf16 en fp32)
    __shared__ __align__(16) float QN[KD];   // q~ (con la escala)
    __shared__ __align__(16) float KN[KD];   // k~
    __shared__ float VV[2 * RS];       // v de las 32 filas del bloque
    __shared__ float EB[4];            // e y beta de las dos cabezas V
    __shared__ float SQ[8];            // suma de cuadrados por warp (norma)
    __shared__ unsigned ULT;

    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int h = blockIdx.x, s = blockIdx.y, n = blockIdx.z;
    const int bloque = sidx[n];
    const unsigned short* fila = qkvz + (size_t)n * sq;

    if (bloque <= 0) {                 // relleno: todo el bloque sale junto, sin barreras pendientes
        if (t < 2 * RS) {
            const int hv = 2 * h + (t >> 4), r = RS * s + (t & 15);
            y[((size_t)n * NV + hv) * VD + r] = 0;
        }
        return;
    }

    // [1] conv de q y k (todos los bloques de h) y de v (warp 0, solo las filas del bloque)
    const int cqk = (t < KD) ? h * KD + t : OFF_K + h * KD + (t - KD);
    unsigned short* csqk = cs + (size_t)bloque * cs_seq + (size_t)cqk * cs_dim;
    const unsigned q0 = csqk[0], q1 = csqk[cs_tok], q2 = csqk[2 * cs_tok], qx = fila[cqk];
    QK[t] = conv_silu(*reinterpret_cast<const uint2*>(cw + 4 * cqk), q0, q1, q2, qx);
    if (t < 2 * RS) {
        const int cv = OFF_V + (2 * h + (t >> 4)) * VD + RS * s + (t & 15);
        unsigned short* csv = cs + (size_t)bloque * cs_seq + (size_t)cv * cs_dim;
        const unsigned v0 = csv[0], v1 = csv[cs_tok], v2 = csv[2 * cs_tok], vx = fila[cv];
        VV[t] = conv_silu(*reinterpret_cast<const uint2*>(cw + 4 * cv), v0, v1, v2, vx);
        csv[0] = (unsigned short)v1;
        csv[cs_tok] = (unsigned short)v2;
        csv[2 * cs_tok] = (unsigned short)vx;
    }
    __syncthreads();

    // [2] l2 de q (warp 0) y de k (warp 1); e y beta (warp 2, carriles 0 y 1)
    if (w < 2) {
        const float* x = QK + w * KD + 4 * l;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float tot = suma_warp(suma4(__fmul_rn(x0, x0), __fmul_rn(x1, x1), __fmul_rn(x2, x2),
                                          __fmul_rn(x3, x3)));
        const float r = rsqrt_det(__fadd_rn(tot, EPS));
        const float e = __uint_as_float(w == 0 ? 0x3DB504F3u : 0x3F800000u);  // 128^-0.5 o 1, sin selp.f32
        float* d = (w == 0 ? QN : KN) + 4 * l;
        d[0] = __fmul_rn(__fmul_rn(x0, r), e);
        d[1] = __fmul_rn(__fmul_rn(x1, r), e);
        d[2] = __fmul_rn(__fmul_rn(x2, r), e);
        d[3] = __fmul_rn(__fmul_rn(x3, r), e);
    } else if (w == 2 && l < 2) {
        const int hv = 2 * h + l;
        const unsigned short* fb = ba + (size_t)n * sq;
        const float g = __fmul_rn(nega[hv], softplus_det(__fadd_rn(bf(fb[NV + hv]), dtb[hv])));
        EB[l] = exp_det(g);
        EB[2 + l] = sigmoide_det(bf(fb[hv]));
    }
    __syncthreads();

    // [3] recurrencia: el warp w lleva las filas 4 w .. 4 w + 3 del bloque (cabeza local w >> 2)
    {
        const int hl = w >> 2, hv = 2 * h + hl;
        const float e = EB[hl], beta = EB[2 + hl];
        const float4 k4 = *reinterpret_cast<const float4*>(KN + 4 * l);
        const float4 q4 = *reinterpret_cast<const float4*>(QN + 4 * l);
        float4* base = reinterpret_cast<float4*>(st + (size_t)bloque * st_seq
                                                 + ((size_t)hv * VD + RS * s + 4 * (w & 3)) * KD) + l;
        float4 hh[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) hh[j] = base[j * (KD / 4)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 a = hh[j];
            a.x = __fmul_rn(a.x, e); a.y = __fmul_rn(a.y, e); a.z = __fmul_rn(a.z, e); a.w = __fmul_rn(a.w, e);
            const float hk = suma_warp(suma4(__fmul_rn(a.x, k4.x), __fmul_rn(a.y, k4.y),
                                             __fmul_rn(a.z, k4.z), __fmul_rn(a.w, k4.w)));
            const float d = __fmul_rn(__fadd_rn(VV[4 * w + j], con_signo(hk, 0x80000000u)), beta);
            a.x = __fmaf_rn(d, k4.x, a.x); a.y = __fmaf_rn(d, k4.y, a.y);
            a.z = __fmaf_rn(d, k4.z, a.z); a.w = __fmaf_rn(d, k4.w, a.w);
            const float o = suma_warp(suma4(__fmul_rn(a.x, q4.x), __fmul_rn(a.y, q4.y),
                                            __fmul_rn(a.z, q4.z), __fmul_rn(a.w, q4.w)));
            base[j * (KD / 4)] = a;
            if (l == 0) o32[((size_t)n * NV + hv) * VD + RS * s + 4 * (w & 3) + j] = redondear_bf(o);
        }
    }

    // [4] el ultimo bloque de (n, h): norma con compuerta de las dos cabezas y estado de la conv de q, k
    __threadfence();
    __syncthreads();
    if (t == 0) ULT = (atomicAdd(cnt + n * NS + h, 1u) == NS - 1) ? 1u : 0u;
    __syncthreads();
    if (ULT == 0u) return;
    __threadfence();
    if (t == 0) cnt[n * NS + h] = 0u;
    csqk[0] = (unsigned short)q1;
    csqk[cs_tok] = (unsigned short)q2;
    csqk[2 * cs_tok] = (unsigned short)qx;

    const int hl = t >> 7, r = t & (VD - 1), hv = 2 * h + hl;
    const float o = __ldcg(o32 + ((size_t)n * NV + hv) * VD + r);
    const float p = suma_warp(__fmul_rn(o, o));
    if (l == 0) SQ[w] = p;
    __syncthreads();
    const float var = __fmul_rn(suma4(SQ[4 * hl], SQ[4 * hl + 1], SQ[4 * hl + 2], SQ[4 * hl + 3]), INV_VD);
    const float rstd = rsqrt_det(__fadd_rn(var, EPS));
    const float yy = __fmul_rn(__fmul_rn(__fmul_rn(o, rstd), nw[r]), sigmoide_det(bf(fila[OFF_Z + hv * VD + r])));
    y[((size_t)n * NV + hv) * VD + r] = (unsigned short)a_bf(yy);
}
