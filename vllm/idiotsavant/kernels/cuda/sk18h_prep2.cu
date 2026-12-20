// SPDX-License-Identifier: Apache-2.0
//
// SK-18h/prep2 — como prep + rotacion Hadamard ENTERA de q (antes PN126 en fp16):
//   q~ = H (s * q) / 16 con los signos s de PN126, Walsh-Hadamard en lanes + mariposa.
// SK-18h/prep — queries del decode en UN lanzamiento, todo entero: q fp16 (bits) ->
// Q int8 por token-cabeza en las filas del kernel, lim (causal), mqb y dcap.
//   mqb = kref * sq * 2^ZSH * 2^24 / (32767 * 16 * ln2),  sq = max|q| / 127, kref = 2^ek
//       = (maxQ16 * MQ) >> (56 - (ZSH + 8) - ek),        MQ = round(2^56 / C)
//   dcap = ceil(2^28 / mqb)
// Filas: (b, kvh, j*G + g). Filas >= L*G de cada (b, kvh) quedan con lim = -1.
// Grilla: x = token (b*L + j), y = cabeza Q; 32 lanes = 32 grupos de 8 dimensiones.
#include <cuda_pipeline.h>
#include <stdint.h>
#include "sk18h_comun.cuh"

#define QD 256
#ifndef ARBOL
#define ARBOL 0
#endif
#ifndef MQ
#define MQ 1561327149LL
#endif
// QSF=1: ademas, la escala de fila en float para SK-30 (softmax en fp32, log2):
//   qs = (mx / 256 / 127) * 2^(ek-15) * (1/16) * log2(e)     (mx en Q8, 1/16 = 1/sqrt(256))
#ifndef QSF
#define QSF 0
#endif
#ifndef SIGNOS_BITS
#define SIGNOS_BITS 0
#endif

extern "C" __global__ void __launch_bounds__(32)
sk18h_prep2(
    const unsigned short* __restrict__ q,   // [B*L, NH*G, 256] bits fp16
    const int* __restrict__ seq,            // [B]
    const int* __restrict__ refs,           // [2] ek, ev
#if SIGNOS_BITS
    const unsigned char* __restrict__ signos, // [32] bitmask (1 bit/signo)
#else
    const int* __restrict__ signos,         // [256] +-1
#endif
    signed char* __restrict__ Qb,           // [B, NH, MB, 256]
    int* __restrict__ lim,                  // [B, NH, MB]
    int* __restrict__ mqb,
    int* __restrict__ dcap,
#if ARBOL
    const int* __restrict__ anc,            // [B*L] bits de ancestros de cada token (0 para el ancla)
    int* __restrict__ abase,                // [B, NH, MB]
    int* __restrict__ amask,
#endif
#if QSF
    float* __restrict__ qsf,                // [B, NH, MB]
#endif
    int L, int NH, int G, int MB, int ZSH, int QS)   // QS = paso de fila de q (elementos)
{
    const int t = blockIdx.x;
    const int qh = blockIdx.y;
    const int lane = threadIdx.x;
    const int b = t / L, j = t % L;
    const int kvh = qh / G, g = qh % G;
    const size_t base_bh = ((size_t)b * NH + kvh) * MB;
    const size_t row = base_bh + j * G + g;
    const size_t src = (size_t)t * QS + (size_t)qh * QD;

    // q en Q8 con signos, Walsh-Hadamard entero, / 16
    int x[8];
    unsigned short q_raw[8];
    const unsigned short* qp = q + src + lane * 8;
    if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0) {
        const uint4 qv4 = __ldg(reinterpret_cast<const uint4*>(qp));
        q_raw[0] = (unsigned short)(qv4.x & 0xffffu); q_raw[1] = (unsigned short)(qv4.x >> 16);
        q_raw[2] = (unsigned short)(qv4.y & 0xffffu); q_raw[3] = (unsigned short)(qv4.y >> 16);
        q_raw[4] = (unsigned short)(qv4.z & 0xffffu); q_raw[5] = (unsigned short)(qv4.z >> 16);
        q_raw[6] = (unsigned short)(qv4.w & 0xffffu); q_raw[7] = (unsigned short)(qv4.w >> 16);
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) q_raw[e] = __ldg(qp + e);
    }
#if SIGNOS_BITS
    const unsigned sg_bits = (unsigned)__ldg(signos + lane);
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = lane * 8 + e;
#if SIGNOS_BITS
        const int sg_n = -(int)((sg_bits >> e) & 1u);
        const int vq = fp16_a_q8s(q_raw[e]);
        x[e] = (vq ^ sg_n) - sg_n;
#else
        x[e] = fp16_a_q8s(q_raw[e]) * __ldg(signos + d);
#endif
    }
    fwht_lanes(x, lane);
    unsigned mx = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        x[e] = (x[e] + 8) >> 4;                             // / sqrt(256), redondeado (el truncado sesga q: b.k cambia con la key)
        const unsigned a = (unsigned)(x[e] < 0 ? -x[e] : x[e]);
        mx = mx > a ? mx : a;
    }
    mx = max_lanes(mx);                                     // Q8
    const long long rec = mx ? ((127LL << 24) / (long long)mx) : 0;
    unsigned pq0 = 0u, pq1 = 0u;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const long long a = x[e] < 0 ? -(long long)x[e] : (long long)x[e];
        long long v = (a * rec + (1LL << 23)) >> 24;
        v = v < 127 ? v : 127;
        const unsigned bv = (unsigned)(unsigned char)(signed char)(x[e] < 0 ? -v : v);
        if (e < 4) pq0 |= bv << (8 * e);
        else pq1 |= bv << (8 * (e - 4));
    }
    signed char* qdst = Qb + row * QD + lane * 8;
    if ((reinterpret_cast<uintptr_t>(qdst) & 7u) == 0) {
        *reinterpret_cast<uint2*>(qdst) = make_uint2(pq0, pq1);
    } else {
        qdst[0] = (signed char)(pq0 & 0xffu); qdst[1] = (signed char)((pq0 >> 8) & 0xffu);
        qdst[2] = (signed char)((pq0 >> 16) & 0xffu); qdst[3] = (signed char)(pq0 >> 24);
        qdst[4] = (signed char)(pq1 & 0xffu); qdst[5] = (signed char)((pq1 >> 8) & 0xffu);
        qdst[6] = (signed char)((pq1 >> 16) & 0xffu); qdst[7] = (signed char)(pq1 >> 24);
    }
    if (lane == 0) {
        const int ek = refs[0];
        const int sh = 56 - (ZSH + 8) - ek - 8;             // mx en Q8 (antes Q16)
        long long m = sh > 0 ? (((long long)mx * MQ) >> sh) : (((long long)mx * MQ) << (-sh));
        m = m < 1 ? 1 : (m > 2147483647LL ? 2147483647LL : m);
        long long dc = ((1LL << 28) + m - 1) / m;
        dc = dc < (1LL << 30) ? dc : (1LL << 30);
        lim[row] = seq[b] - L + j;
#if QSF
        qsf[row] = (float)mx * (1.f / (256.f * 127.f)) * exp2f((float)(ek - 15)) * (1.f / 16.f) * 1.4426950408889634f;
#endif
        mqb[row] = (int)m;
        dcap[row] = (int)dc;
#if ARBOL
        abase[row] = seq[b] - L;
        amask[row] = anc[t];
#endif
        if (j == L - 1 && g == G - 1)
            for (int r = L * G; r < MB; ++r) {
                lim[base_bh + r] = -1; mqb[base_bh + r] = 1; dcap[base_bh + r] = 0;
#if ARBOL
                abase[base_bh + r] = -1; amask[base_bh + r] = 0;
#endif
#if QSF
                qsf[base_bh + r] = 0.f;
#endif
            }
    }
}
