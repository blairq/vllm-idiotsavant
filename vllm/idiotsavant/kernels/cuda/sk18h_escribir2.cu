// SPDX-License-Identifier: Apache-2.0
//
// SK-18h/escribir2 — como escribir + rotacion Hadamard ENTERA de k (V sin rotar).
// SK-18h/escribir — escritura de la KV de PN131 en UN lanzamiento, todo entero.
// Entradas fp16 como bits. Por (token, cabeza): maximo |x| con mariposa entre lanes,
// reciproco una vez, int8 por dimension, escala int16 relativa a la referencia 2^ek.
// Layout del bloque: K [BS][NH][256] | V [NH][256][BS] | escalas int16 [BS][NH][2].
// Grilla: x = token, y = cabeza KV; 32 lanes = 32 grupos de 8 dimensiones.
#include <cuda_pipeline.h>
#include <stdint.h>
#include "sk18h_comun.cuh"

#define QD 256
// round(32767 / 127 * 2^16)
#define MESC 16908804LL
// ROTV=1: V tambien rotada con Hadamard (espejo int8 de la ventana del camino int4, cuya
// salida vive en el dominio rotado y se des-rota en sk18i_salida).
#ifndef ROTV
#define ROTV 0
#endif
#ifndef SIGNOS_BITS
#define SIGNOS_BITS 0
#endif

__device__ __forceinline__ unsigned q16(long long a) {
    const long long b = a >> 16;
    return b > 0xffffffffLL ? 0xffffffffu : (unsigned)b;
}

extern "C" __global__ void __launch_bounds__(32)
sk18h_escribir2(
    const unsigned short* __restrict__ key,     // [n, NH, 256] bits fp16
    const unsigned short* __restrict__ val,
    const long long* __restrict__ slot,         // [n]
    signed char* __restrict__ pool,
    const int* __restrict__ refs,               // [2] ek, ev (referencias 2^ek, 2^ev)
#if SIGNOS_BITS
    const unsigned char* __restrict__ signos,   // [32] bitmask (1 bit/signo, bit e = s[8*lane+e] < 0)
#else
    const int* __restrict__ signos,             // [256] +-1
#endif
    int NH, int BS, int BLK, int VSH, int KS, int VS)   // pasos de fila de k y v
{
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t fila = (size_t)t * KS + (size_t)h * QD;
    const size_t filav = (size_t)t * VS + (size_t)h * QD;

    int xk[8], xv[8];
    unsigned short kv_raw[8], vv_raw[8];
    const unsigned short* kp = key + fila + lane * 8;
    const unsigned short* vp = val + filav + lane * 8;
    if ((reinterpret_cast<uintptr_t>(kp) & 15u) == 0) {
        const uint4 vk4 = __ldg(reinterpret_cast<const uint4*>(kp));
        kv_raw[0] = (unsigned short)(vk4.x & 0xffffu); kv_raw[1] = (unsigned short)(vk4.x >> 16);
        kv_raw[2] = (unsigned short)(vk4.y & 0xffffu); kv_raw[3] = (unsigned short)(vk4.y >> 16);
        kv_raw[4] = (unsigned short)(vk4.z & 0xffffu); kv_raw[5] = (unsigned short)(vk4.z >> 16);
        kv_raw[6] = (unsigned short)(vk4.w & 0xffffu); kv_raw[7] = (unsigned short)(vk4.w >> 16);
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) kv_raw[e] = __ldg(kp + e);
    }
    if ((reinterpret_cast<uintptr_t>(vp) & 15u) == 0) {
        const uint4 vv4 = __ldg(reinterpret_cast<const uint4*>(vp));
        vv_raw[0] = (unsigned short)(vv4.x & 0xffffu); vv_raw[1] = (unsigned short)(vv4.x >> 16);
        vv_raw[2] = (unsigned short)(vv4.y & 0xffffu); vv_raw[3] = (unsigned short)(vv4.y >> 16);
        vv_raw[4] = (unsigned short)(vv4.z & 0xffffu); vv_raw[5] = (unsigned short)(vv4.z >> 16);
        vv_raw[6] = (unsigned short)(vv4.w & 0xffffu); vv_raw[7] = (unsigned short)(vv4.w >> 16);
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) vv_raw[e] = __ldg(vp + e);
    }

    unsigned mv = 0;
#if SIGNOS_BITS
    const unsigned sg_bits = (unsigned)__ldg(signos + lane);
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        int ng;
#if SIGNOS_BITS
        const int sg_n = -(int)((sg_bits >> e) & 1u);
        const int vk = fp16_a_q8s(kv_raw[e]);
        xk[e] = (vk ^ sg_n) - sg_n;
        if (ROTV) {
            const int vv = fp16_a_q8s(vv_raw[e]);
            xv[e] = (vv ^ sg_n) - sg_n;
        } else {
            const unsigned b = q16(fp16_a_q32(vv_raw[e], &ng));
            mv = mv > b ? mv : b;
        }
#else
        xk[e] = fp16_a_q8s(kv_raw[e]) * __ldg(signos + lane * 8 + e);
        if (ROTV) {
            xv[e] = fp16_a_q8s(vv_raw[e]) * __ldg(signos + lane * 8 + e);
        } else {
            const unsigned b = q16(fp16_a_q32(vv_raw[e], &ng));
            mv = mv > b ? mv : b;
        }
#endif
    }
    fwht_lanes(xk, lane);
    if (ROTV) {
        fwht_lanes(xv, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            xv[e] = (xv[e] + 8) >> 4;                        // redondeo, no truncado: el sesgo de >>4 (-1/2 LSB en todas las dims) no se promedia en la salida (O = sum p v) y el error crecia con el largo
            const unsigned a = (unsigned)(xv[e] < 0 ? -xv[e] : xv[e]);
            mv = mv > a ? mv : a;
        }
    }
    unsigned mk = 0;                                         // Q8 de k rotada
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        xk[e] = xk[e] >> 4;
        const unsigned a = (unsigned)(xk[e] < 0 ? -xk[e] : xk[e]);
        mk = mk > a ? mk : a;
    }
    mk = max_lanes(mk);
    mv = max_lanes(mv);

    const long long sl = slot[t];
    if (sl < 0) return;
    const int ek = refs[0], ev = refs[1];
    const size_t base = (size_t)(sl / BS) * (size_t)BLK;
    const int o = (int)(sl % BS);
    const size_t KOFF = (size_t)BS * NH * QD;
    const long long reck = mk ? ((127LL << 24) / (long long)mk) : 0;   // mk Q8
    const long long recv = mv ? ((127LL << 24) / (long long)mv) : 0;
    unsigned pk0 = 0u, pk1 = 0u;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = lane * 8 + e;
        int nk, nv;
        nk = xk[e] < 0;
        const long long akq8 = nk ? -(long long)xk[e] : (long long)xk[e];
        long long xvq;
        if (ROTV) { nv = xv[e] < 0; xvq = nv ? -(long long)xv[e] : (long long)xv[e]; }
        else xvq = fp16_a_q32(vv_raw[e], &nv);
        long long qk = (akq8 * reck + (1LL << 23)) >> 24;
        long long qv = ROTV ? ((xvq * recv + (1LL << 23)) >> 24)
                            : ((xvq * recv + (1LL << 39)) >> 40);
        qk = qk < 127 ? qk : 127;
        qv = qv < 127 ? qv : 127;
        const unsigned bk = (unsigned)(unsigned char)(signed char)(nk ? -qk : qk);
        if (e < 4) pk0 |= bk << (8 * e);
        else pk1 |= bk << (8 * (e - 4));
        pool[base + KOFF + ((size_t)h * QD + d) * BS + o] = (signed char)(nv ? -qv : qv);
    }
    signed char* kdst = pool + base + ((size_t)o * NH + h) * QD + lane * 8;
    if ((reinterpret_cast<uintptr_t>(kdst) & 7u) == 0) {
        *reinterpret_cast<uint2*>(kdst) = make_uint2(pk0, pk1);
    } else {
        kdst[0] = (signed char)(pk0 & 0xffu); kdst[1] = (signed char)((pk0 >> 8) & 0xffu);
        kdst[2] = (signed char)((pk0 >> 16) & 0xffu); kdst[3] = (signed char)(pk0 >> 24);
        kdst[4] = (signed char)(pk1 & 0xffu); kdst[5] = (signed char)((pk1 >> 8) & 0xffu);
        kdst[6] = (signed char)((pk1 >> 16) & 0xffu); kdst[7] = (signed char)(pk1 >> 24);
    }
    if (lane == 0) {
        long long skf = ((long long)mk * MESC + (1LL << (23 + ek))) >> (24 + ek);   // mk Q8
        long long svf = ROTV ? (((long long)mv * MESC + (1LL << (23 + ev))) >> (24 + ev))
                             : (((long long)mv * MESC + (1LL << (31 + ev))) >> (32 + ev));
        skf = skf < 32767 ? skf : 32767;
        svf = svf < (1LL << VSH) ? svf : (1LL << VSH);
        const size_t pe = base + 2 * KOFF + ((size_t)o * NH + h) * 4;
        const unsigned packed_e = (unsigned)(skf & 0xffffu) | ((unsigned)(svf & 0xffffu) << 16);
        signed char* edst = pool + pe;
        if ((reinterpret_cast<uintptr_t>(edst) & 3u) == 0) {
            *reinterpret_cast<unsigned*>(edst) = packed_e;
        } else {
            edst[0] = (signed char)(skf & 255);
            edst[1] = (signed char)((skf >> 8) & 255);
            edst[2] = (signed char)(svf & 255);
            edst[3] = (signed char)((svf >> 8) & 255);
        }
    }
}
