// SPDX-License-Identifier: Apache-2.0
//
// SK-43bfr: fusion bit-exact de SK-42bfr (FWHT 2048 entera + cuantizacion int8) y
// SK-43bfm (router MoE bf16 257x2048 + top-8 + softmax + indices Marlin) en UN solo
// lanzamiento para M = 1..8 filas (decode y verificacion de Qwen4).
//
// Elimina por capa MoE (~40 capas/paso):
//   - 1 lanzamiento CUDA completo (sk42bfr_had_q8)
//   - La escritura y re-lectura en global del buffer intermedio xr [M, 2048] bf16 (32 KB)
//
// Misma memoria compartida que SK-43bfm (~46.9 KB): el scratch de FWHT (8.2 KB) comparte
// union con los buffers de Fase 2/3 (que corren despues de Fase 1).
// Los bloques r = 0..M-1 escriben q[r] y esc[r] en paralelo; los 33 bloques dejan la
// entrada rotada bf16 directamente en s_x[r] y corren la GEMV/top-8/Marlin de SK-43bfm.
//
// Resultado 100% bit-exact contra sk42bfr_had_q8 + sk43bfm_router en q, esc, topk_ids,
// topk_w, sorted_ids, expert_ids y npp.
#include <cuda_bf16.h>
#include <stdint.h>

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
    return ldexpf(p, (int)kf);
}

__device__ __forceinline__ float rec_det(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    y = __fmaf_rn(y, __fmaf_rn(-x, y, 1.f), y);
    y = __fmaf_rn(y, __fmaf_rn(-x, y, 1.f), y);
    return y;
}

__device__ __forceinline__ float bf(const unsigned* u, int i) {
    return __uint_as_float(((u[i >> 1] >> ((i & 1) << 4)) & 0xffffu) << 16);
}

#ifndef FASES
#define FASES 3
#endif

#define FILAS_M 8u
#define ANCHO_LG 264u
#define CAP_ORDEN 4192u
#define CAP_EID 272u
#define PASO_X 9u  // uint4 por tramo de lane en shared: 8 de datos + 1 de relleno

extern "C" __global__ void __launch_bounds__(256)
sk43bfr_had_router(
    const unsigned short* __restrict__ x,          // [M][sx] bf16 entrada sin rotar
    int sx,
    const unsigned char* __restrict__ signos_bits, // [256] bitmask 1 bit/signo (SIGNOS_BITS=1)
    int8_t* __restrict__ q,                        // [M][2048] int8 salida cuantizada
    float* __restrict__ esc,                       // [M] fp32 escala ya por gscale[0]
    const float* __restrict__ gscale,              // [1] fp32
    const unsigned short* __restrict__ w,          // [257][2048] bf16 router + compuerta
    unsigned* __restrict__ lg,                     // [36][264] trabajo
    int* __restrict__ cuenta,                      // [37] trabajo, en cero
    int* __restrict__ topk_ids,                    // [M][9]
    float* __restrict__ topk_w,                    // [M][9]
    int* __restrict__ sorted_ids,                  // [4192]
    int* __restrict__ expert_ids,                  // [272]
    int* __restrict__ npp,                         // [1]
    int lb,                                        // log2 bloque Marlin: 3 o 4
    int m_filas)                                   // M, 1..8
{
    const unsigned tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const unsigned M = (unsigned)m_filas;
    const unsigned c0 = tid * 8u;
    __shared__ int s_ord;
    __shared__ uint4 s_x[FILAS_M][32u * PASO_X];
    __shared__ union {
        struct {
            int su[8][256];
            unsigned sem[8];
            unsigned smx[8];
        } had;
        struct {
            __align__(16) unsigned short s_id[288];
            unsigned short s_ini[256];
            unsigned short s_orden[CAP_ORDEN + 1];
            short s_eid[CAP_EID + 1];
            unsigned s_wsum[8];
        } f23;
    } sh;

    // ---- prologo fusionado: cargar w en vuelo mientras FWHT 2048 entera -> s_x[r] ---------------
    const unsigned e_row = blockIdx.x * 8u + wid;
    const uint4* wp = reinterpret_cast<const uint4*>(w + (size_t)min(e_row, 256u) * 2048u + (lane << 6));
    uint4 w4[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w4[i] = __ldg(wp + i);

    {
        const unsigned sg_bits = (unsigned)__ldg(signos_bits + tid);
        const float gs0 = __ldg(gscale);
#pragma unroll 1
        for (unsigned r = 0; r < M; ++r) {
            const uint4 ux = __ldg(reinterpret_cast<const uint4*>(x + (size_t)r * (unsigned)sx + c0));
            const unsigned short* hx = reinterpret_cast<const unsigned short*>(&ux);

            unsigned mg[8], ee[8], em = 1u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned b = hx[i];
                const unsigned e = min((b >> 7) & 255u, 254u);
                mg[i] = (((e + 255u) >> 8) << 7) | (b & 127u);
                ee[i] = max(e, 1u);
                em = max(em, ee[i]);
            }
#pragma unroll
            for (int m = 16; m; m >>= 1) em = max(em, __shfl_xor_sync(0xffffffffu, em, m));
            sh.had.sem[wid] = em;
            __syncthreads();
            unsigned E = 64u;
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2) E = max(E, sh.had.sem[w2]);

            int v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int s = (int)ee[i] - (int)E + 11;
                const unsigned izq = mg[i] << max(s, 0);
                const unsigned k = (unsigned)min(max(-s, 1), 16);
                const unsigned der = (mg[i] + (1u << (k - 1))) >> k;
                const unsigned mag = s >= 0 ? izq : der;
                const unsigned neg = (hx[i] >> 15) ^ ((sg_bits >> i) & 1u);
                v[i] = (int)((mag ^ (0u - neg)) + neg);
            }

            // FWHT bits 0-2 en registros
#pragma unroll
            for (int h = 1; h < 8; h <<= 1)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (!(i & h)) {
                        const int a = v[i], b = v[i + h];
                        v[i] = a + b;
                        v[i + h] = a - b;
                    }
            // bits 3-7 entre lanes
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                const int n = -(int)((lane >> k) & 1u);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int o = __shfl_xor_sync(0xffffffffu, v[i], 1 << k);
                    v[i] = o + ((v[i] ^ n) - n);
                }
            }
            // bits 8-10 entre warps
#pragma unroll
            for (int i = 0; i < 8; ++i) sh.had.su[wid][lane * 8 + i] = v[i];
            __syncthreads();
            int u[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) u[i] = 0;
#pragma unroll
            for (unsigned w2 = 0; w2 < 8; ++w2) {
                const int n = -(int)(__popc(wid & w2) & 1);
#pragma unroll
                for (int i = 0; i < 8; ++i) u[i] += (sh.had.su[w2][lane * 8 + i] ^ n) - n;
            }

            const float p = __int_as_float((int)(E - 18u) << 23);

            // Salida bf16 rotada directo a s_x[r] (sin pasar por memoria global!)
            uint4 uy;
            __nv_bfloat16* hy = reinterpret_cast<__nv_bfloat16*>(&uy);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                hy[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn((float)u[i], 0x1.6a09e6p-6f), p));
            s_x[r][(tid >> 3) * PASO_X + (tid & 7u)] = uy;

            // Solo el bloque r escribe q[r] (int8) y esc[r] (fp32)
            if (blockIdx.x == r) {
                unsigned a[8], mx = 0u;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int n = u[i] >> 31;
                    a[i] = (unsigned)((u[i] ^ n) - n);
                    mx = max(mx, a[i]);
                }
#pragma unroll
                for (int m = 16; m; m >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, m));
                sh.had.smx[wid] = mx;
                __syncthreads();
                unsigned umax = 1u;
#pragma unroll
                for (int w2 = 0; w2 < 8; ++w2) umax = max(umax, sh.had.smx[w2]);

                unsigned long long pk = 0ull;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned long long resto = 254ull * a[i] + umax;
                    unsigned qq = 0u;
#pragma unroll
                    for (int bit = 6; bit >= 0; --bit) {
                        const unsigned long long d = (unsigned long long)umax << (bit + 1);
                        const unsigned long long cabe = resto >= d;
                        resto -= d & (0ull - cabe);
                        qq |= (unsigned)cabe << bit;
                    }
                    const unsigned neg = (unsigned)u[i] >> 31;
                    pk |= (unsigned long long)(((qq ^ (0u - neg)) + neg) & 255u) << (8 * i);
                }
                *reinterpret_cast<unsigned long long*>(q + (size_t)r * 2048u + c0) = pk;
                if (tid == 0)
                    esc[r] = __fmul_rn(__fmul_rn(__fmul_rn((float)umax, 0x1.6ce3aep-13f), p), gs0);
            }
            __syncthreads();
        }
    }

    // ---- fase 1: GEMV w @ s_x (identica a SK-43bfm) ---------------------------------------------
    {
        const unsigned e = e_row;
        const unsigned* wu = reinterpret_cast<const unsigned*>(w4);
#pragma unroll
        for (unsigned r = 0; r < FILAS_M; ++r) {
            if (r < M) {
                uint4 x4[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) x4[i] = s_x[r][lane * PASO_X + i];
                const unsigned* xu = reinterpret_cast<const unsigned*>(x4);
                float acc[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = __fmul_rn(bf(xu, j), bf(wu, j));
#pragma unroll
                for (int i = 1; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[j] = __fmaf_rn(bf(xu, 8 * i + j), bf(wu, 8 * i + j), acc[j]);
                float s = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), __fadd_rn(acc[2], acc[3])),
                                    __fadd_rn(__fadd_rn(acc[4], acc[5]), __fadd_rn(acc[6], acc[7])));
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, m));
                const unsigned b = __float_as_uint(s);
                if (lane == 0)
                    lg[r * ANCHO_LG + e] = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
            }
        }
    }
    if (FASES == 1) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_ord = atomicAdd(cuenta, 1);
    __syncthreads();
    if (s_ord != (int)gridDim.x - 1) return;
    __threadfence();

    // ---- fase 2: una fila por warp; top-8 por 8 maximos de warp ---------------------------------
#pragma unroll
    for (int i = 0; i < 2; ++i) sh.f23.s_id[min(tid + 256u * i, 287u)] = 0xFFFFu;
    __syncthreads();
    if (wid < M) {
        const unsigned fila = wid;
        unsigned clave[8], lbs[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned ex = lane + 32u * j;
            const unsigned lb32 = __ldcg(lg + fila * ANCHO_LG + ex);
            const unsigned h = lb32 >> 16;
            const unsigned mag = h & 0x7fffu;
            const unsigned neg = 0u - (h >> 15);
            const unsigned orden16 = ((mag ^ neg) - neg) + 0x8000u;
            clave[j] = ((orden16 & 0xffffu) << 8) | (255u - ex);
            lbs[j] = lb32;
        }
        const unsigned zb = __ldcg(lg + fila * ANCHO_LG + 256u) ^ 0x80000000u;
        unsigned mi_id = 0, mi_lb = 0;
#pragma unroll 1
        for (unsigned k = 0; k < 8u; ++k) {
            unsigned m = 0, ml = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bool mayor = clave[j] > m;
                ml = mayor ? lbs[j] : ml;
                m = mayor ? clave[j] : m;
            }
            unsigned wm = m;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) wm = max(wm, __shfl_xor_sync(0xffffffffu, wm, d));
            const unsigned gana = __ffs(__ballot_sync(0xffffffffu, m == wm)) - 1u;
            const unsigned lbk = __shfl_sync(0xffffffffu, ml, gana);
#pragma unroll
            for (int j = 0; j < 8; ++j) clave[j] = clave[j] == wm ? 0u : clave[j];
            if (lane == k) {
                mi_id = 255u - (wm & 255u);
                mi_lb = lbk;
            }
        }
        const float l0 = __uint_as_float(__shfl_sync(0xffffffffu, mi_lb, 0));
        const float ek = exp_det(__fsub_rn(__uint_as_float(mi_lb), l0));
        float suma = ek;
#pragma unroll
        for (int m = 4; m > 0; m >>= 1) suma = __fadd_rn(suma, __shfl_xor_sync(0xffffffffu, suma, m));
        const float peso = __fmul_rn(ek, rec_det(suma));
        const float comp = rec_det(__fadd_rn(1.f, exp_det(__uint_as_float(zb))));
        const unsigned pb = lane < 8u ? __float_as_uint(peso) : __float_as_uint(comp);
        if (lane < 9u) {
            topk_ids[fila * 9u + lane] = (int)(lane < 8u ? mi_id : 256u);
            reinterpret_cast<unsigned*>(topk_w)[fila * 9u + lane] = pb;
        }
        if (lane < 8u) sh.f23.s_id[fila * 8u + lane] = (unsigned short)mi_id;
    }
    if (FASES == 2) {
        if (tid == 0) cuenta[0] = 0;
        return;
    }
    __syncthreads();

    // ---- fase 3: indices de Marlin MoE ----------------------------------------------------------
    const unsigned B = 1u << lb, mB = 0u - B;
    const unsigned numel = M * 9u, npares = M * 8u;
    const unsigned p0 = tid, p1 = min(tid + 256u, 287u);
#pragma unroll
    for (int i = 0; i < 17; ++i)
        sh.f23.s_orden[min(tid + 256u * i, CAP_ORDEN - 1u)] = (unsigned short)numel;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        sh.f23.s_eid[min(tid + 256u * i, CAP_EID - 1u)] = (short)-1;
    __syncthreads();
    const unsigned id0 = sh.f23.s_id[p0], id1 = sh.f23.s_id[p1];
    unsigned cnt = 0, rk0 = 0, rk1 = 0;
    const uint4* id4 = reinterpret_cast<const uint4*>(sh.f23.s_id);
    for (unsigned j8 = 0; j8 < M; ++j8) {
        const uint4 v4 = id4[j8];
        const unsigned pal[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
        for (unsigned qk = 0; qk < 8; ++qk) {
            const unsigned v = (pal[qk >> 1] >> (16u * (qk & 1u))) & 0xffffu;
            const unsigned j = j8 * 8u + qk;
            cnt += (unsigned)(v == tid);
            rk0 += (unsigned)(v == id0) & (unsigned)(j < p0);
            rk1 += (unsigned)(v == id1) & (unsigned)(j < p1);
        }
    }
    const unsigned pad = (cnt + B - 1u) & mB;
    unsigned inc = pad;
#pragma unroll
    for (unsigned d = 1; d < 32; d <<= 1) {
        const unsigned n = __shfl_up_sync(0xffffffffu, inc, d);
        inc += lane >= d ? n : 0u;
    }
    if (lane == 31u) sh.f23.s_wsum[wid] = inc;
    __syncthreads();
    if (wid == 0) {
        unsigned ws = lane < 8u ? sh.f23.s_wsum[lane & 7u] : 0u;
#pragma unroll
        for (unsigned d = 1; d < 8; d <<= 1) {
            const unsigned n = __shfl_up_sync(0xffffffffu, ws, d);
            ws += lane >= d ? n : 0u;
        }
        __syncwarp();
        if (lane < 8u) sh.f23.s_wsum[lane] = ws;
    }
    __syncthreads();
    const unsigned ini = (wid ? sh.f23.s_wsum[(wid - 1u) & 7u] : 0u) + inc - pad;
    const unsigned tot = sh.f23.s_wsum[7];
    sh.f23.s_ini[tid] = (unsigned short)ini;
    __syncthreads();
    const unsigned padm = (M + B - 1u) & mB;
    const unsigned total = tot + padm;
    {
        const unsigned v0 = p0 < npares, v1 = p1 < npares, vc = tid < M;
        const unsigned d0 = sh.f23.s_ini[min(id0, 255u)] + rk0, d1 = sh.f23.s_ini[min(id1, 255u)] + rk1;
        sh.f23.s_orden[v0 ? d0 : CAP_ORDEN] = (unsigned short)((p0 >> 3) * 9u + (p0 & 7u));
        sh.f23.s_orden[v1 ? d1 : CAP_ORDEN] = (unsigned short)((p1 >> 3) * 9u + (p1 & 7u));
        sh.f23.s_orden[vc ? tot + tid : CAP_ORDEN] = (unsigned short)(tid * 9u + 8u);
        const unsigned nb = pad >> lb, b0 = ini >> lb;
        const unsigned nbm = padm >> lb, bm = tot >> lb;
#pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            sh.f23.s_eid[i < nb ? b0 + i : CAP_EID] = (short)tid;
            sh.f23.s_eid[i < nbm ? bm + i : CAP_EID] = (short)256;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 17; ++i) {
        const unsigned o = tid + 256u * i;
        if (o < total) sorted_ids[o] = (int)sh.f23.s_orden[o];
    }
    const unsigned nbt = total >> lb;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned o = tid + 256u * i;
        if (o < nbt) expert_ids[o] = (int)sh.f23.s_eid[o];
    }
    if (tid == 0) {
        npp[0] = (int)total;
        cuenta[0] = 0;
    }
}
