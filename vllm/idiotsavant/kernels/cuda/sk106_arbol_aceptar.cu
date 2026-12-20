// SPDX-License-Identifier: Apache-2.0
//
// SK-106: recorrido greedy del arbol reducido (aceptar() de arbol_runner_q4.py)
// en UN solo lanzamiento CUDA (1 warp) en vez de ~28 micro-kernels PyTorch eager
// (~153 us GPU / ~452 us CPU -> ~2 us GPU / ~15 us CPU).
//
// 100% bit-exact contra aceptar() de arbol_runner_q4.py para cualquier R, T <= 16,
// sin_hojas, espejo, base (NULL, int32 o int64), tok (int32 o int64) y padre (int32).

#include <stdint.h>

#define T_MAX 16

__device__ __forceinline__ int64_t leer_entero(const void* p, int idx, int es_i64) {
    return es_i64 ? reinterpret_cast<const int64_t*>(p)[idx]
                  : (int64_t)reinterpret_cast<const int32_t*>(p)[idx];
}

extern "C" __global__ void __launch_bounds__(32)
sk106_arbol_aceptar(
    const void* __restrict__ tok,          // [R, T] int32 o int64
    const int64_t* __restrict__ objetivo,  // [R, T] int64
    const int32_t* __restrict__ padre,     // [R, T] int32
    const void* __restrict__ base,         // [R] int32 o int64 (o NULL si sin base)
    int base_stride,                       // stride en elementos de base (ej. T si pos[:, 0])
    int64_t* __restrict__ sampled,         // [R, T] int64
    int32_t* __restrict__ num,             // [R] int32
    bool* __restrict__ hay_out,            // [R] bool
    int64_t* __restrict__ L_out,           // [R] int64
    int64_t* __restrict__ d_out,           // [R] int64
    int64_t* __restrict__ descartadas,     // [1] int64 (escrito por lane 0)
    int R,
    int T,
    int ratio,
    int sin_hojas,
    int espejo,
    int tok_i64,
    int base_i64)
{
    int64_t desc_local = 0;

    for (int r = (int)threadIdx.x; r < R; r += 32) {
        int32_t p[T_MAX];
        int64_t tk[T_MAX];
        int64_t obj[T_MAX];
        bool cad[T_MAX];
        bool coin[T_MAX];
        bool apta[T_MAX];

        const int off = r * T;
        for (int f = 0; f < T; ++f) {
            p[f] = padre[off + f];
            tk[f] = leer_entero(tok, off + f, tok_i64);
            obj[f] = objetivo[off + f];
        }

        for (int f = 0; f < T; ++f) {
            cad[f] = (p[f] == f - 1);
            const int pc = p[f] > 0 ? p[f] : 0;
            coin[f] = (tk[f] == obj[pc]);
        }

        // k = largo del prefijo aceptado en la cadena (f = 1..T-1)
        int k = 0;
        for (int f = 1; f < T; ++f) {
            if (coin[f] && cad[f]) {
                ++k;
            } else {
                break;
            }
        }

        for (int f = 0; f < T; ++f) {
            apta[f] = (!cad[f]) && coin[f];
        }

        if (base != nullptr) {
            const int64_t b = leer_entero(base, r * base_stride, base_i64);
            for (int f = 0; f < T; ++f) {
                const bool cierra = ((b + (int64_t)p[f] + 2) % ratio) == 0;
                if (apta[f] && cierra && p[f] == k) {
                    ++desc_local;
                }
                if (cierra) {
                    apta[f] = false;
                }
            }
        }

        if (espejo) {
            int min_p = T;
            for (int f = 0; f < T; ++f) {
                if (apta[f] && p[f] < k && p[f] < min_p) {
                    min_p = p[f];
                }
            }
            if (min_p < k) {
                k = min_p;
            }
        }

        bool hay = false;
        int L = 0;
        if (!sin_hojas) {
            for (int f = 0; f < T; ++f) {
                if (apta[f] && p[f] == k) {
                    hay = true;
                    L = f;
                    break;
                }
            }
        }

        const int d = hay ? (k + 1) : 0;
        const int64_t tk_L = tk[L];
        const int64_t obj_L = obj[L];
        const int64_t obj_k = obj[k];

        for (int f = 0; f < T; ++f) {
            int64_t val = 0;
            if (f < k) {
                val = (f + 1 < T) ? tk[f + 1] : 0;
            } else if (f == k) {
                val = hay ? tk_L : obj_k;
            } else if (f == k + 1 && hay) {
                val = obj_L;
            }
            sampled[off + f] = val;
        }

        num[r] = (int32_t)(k + 1 + (hay ? 1 : 0));
        hay_out[r] = hay;
        L_out[r] = (int64_t)L;
        d_out[r] = (int64_t)d;
    }

    // Reduccion en el warp de descartadas (32 hilos)
    unsigned long long d_u = (unsigned long long)desc_local;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        d_u += __shfl_xor_sync(0xffffffffu, d_u, m);
    }
    if (threadIdx.x == 0) {
        descartadas[0] = (int64_t)d_u;
    }
}
