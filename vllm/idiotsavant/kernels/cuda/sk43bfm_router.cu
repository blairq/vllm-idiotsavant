// SK-43bfm: el router de SK-43bf (sk43bf_router.cu) para 1 a 8 filas (decode y la verificacion de
// FORMA-Q4: tp=* filas=1-8 entrada=bf16 estado=-
// DFlash2), con las mismas salidas bit a bit (la especificacion sigue siendo
// tools/idiotsavant/qwen4_looped/sk43bf_emu.py). SK-43bf queda como esta. Lo usa moe_q4.router_sk con
// VLLM_Q4_ROUTER_M (vllm/idiotsavant/moe_q4.py).
//
// FORMA
//   tp:     cualquiera (el router esta replicado: 257 x 2048 bf16 en cada placa)
//   dtype:  x y w bf16; logits bf16 (como fp32); topk_w fp32; indices int32
//   filas:  1 a 8 (un solo grupo); con mas, SK-43bf
//   estado: lg [36*264] y cuenta [37] de trabajo, como SK-43bf (cuenta[0] en cero al terminar)
//
// Donde se iba el tiempo en SK-43bf (test_sk43bf.py::test_tiempo_por_fase, us: M = 1 / 9 / 36):
// fase 1 3,9 / 10,3 / 26,7; fase 2 +3,0 / +11,1 / +15,9; fase 3 +1,9 / +2,6 / +9,2. Con 8 filas el
// perfil dflash le da 22,8 us por capa. Piso: los pesos (257 x 2048 bf16 = 1,05 MB) a ~700 GB/s son
// ~1,5 us, mas el lanzamiento.
//   * Fase 1: cada warp lee su fila de w una vez por GRUPO de 4 filas (con 8 filas, 2 veces) y la
//     fila de x de cada fila directo de la L2: 264 warps x 4 KB x M (8,4 MB de la L2 con 8 filas).
//   * Fase 2: el ultimo bloque de cada grupo hace sus filas UNA TRAS OTRA, y por fila el top-8 es un
//     rango por conteo: cada uno de los 256 hilos compara su clave con las 256 (64 lecturas de 16 B de
//     shared por hilo: 256 KB de shared por fila, ~1,2 us), con 3 barreras y la cadena de exp/rec.
//   * Fase 3: otro paso por contador (el ultimo de los ultimos bloques) y un solo bloque.
//
// Que cambia (las cuentas no: cada logit, la eleccion, los pesos y los indices son los mismos):
//   * Un solo grupo con todas las filas: 33 bloques. Las filas de x van UNA vez a shared (cada
//     bloque las copia: 33 x M x 4 KB de la L2), con paso de 144 B por tramo de lane (sin conflictos
//     de banco); w se lee una vez. El producto de cada fila es el de SK-43bf, en el mismo orden.
//   * Fase 2 en el ultimo bloque, una fila por WARP (las 8 a la vez): el warp tiene las 256 claves (8
//     por lane) y elige las 8 mayores en 8 rondas de maximo de warp (shfl_xor) en vez del rango por
//     conteo: las claves son distintas (llevan el indice), asi que salen las mismas 8 en el mismo
//     orden. Pesos y compuerta en el mismo warp, con las mismas operaciones que SK-43bf.
//   * Fase 3 en el MISMO bloque, despues de una barrera: un paso por contador menos. Los ids van de la
//     fase 2 a shared sin pasar por memoria global. El resto de la fase 3 es el de SK-43bf.
//
// Punto flotante del contrato: el de SK-43bf con la GEMV desenrollada para 8 filas en vez de 4
// (8 x 76) y los pesos igual (6 + 2 exp_det x 13 + 2 rec_det x 7) = 654; medido con ptx_sin_fp.py.
// ptxas (sm_86): 94 registros, 46.932 B de shared estatica (x de 8 filas: 36.864), sin derrame.
//
// PTX-FP sk43bfm_router: aritmetica=654 conversion=4 movimiento=13
// SASS-FP sk43bfm_router: aritmetica=654 conversion=4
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
    return __fmul_rn(p, __int_as_float(((int)kf + 127) << 23));
}

__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.f), y);
    return y;
}

__device__ __forceinline__ float bf(const unsigned* u, int i) {
    const unsigned v = u[i >> 1];
    return __uint_as_float((i & 1) ? (v & 0xffff0000u) : (v << 16));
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
sk43bfm_router(const unsigned short* __restrict__ x,  // [M][sx] bf16, se leen 2048 columnas
               int sx,
               const unsigned short* __restrict__ w,  // [257][2048] bf16: router (256) + compuerta
               unsigned* __restrict__ lg,             // [36][264] trabajo: logits bf16 como fp32
               int* __restrict__ cuenta,              // [37] trabajo: contadores, en cero
               int* __restrict__ topk_ids,            // [M][9]
               float* __restrict__ topk_w,            // [M][9]
               int* __restrict__ sorted_ids,          // [4192]
               int* __restrict__ expert_ids,          // [272]
               int* __restrict__ npp,                 // [1]
               int lb,                                // log2 del bloque de Marlin: 3 o 4
               int m_filas)                           // M, 1..8
{
    const unsigned tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const unsigned M = (unsigned)m_filas;
    __shared__ int s_ord;
    __shared__ uint4 s_x[FILAS_M][32u * PASO_X];

    // ---- fase 1: w una vez por warp, x de todas las filas en shared ----------------------------
    {
        const unsigned e = blockIdx.x * 8u + wid;
        const uint4* wp = reinterpret_cast<const uint4*>(w + (size_t)min(e, 256u) * 2048u + (lane << 6));
        uint4 w4[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w4[i] = wp[i];
#pragma unroll
        for (unsigned r = 0; r < FILAS_M; ++r)
            if (r < M)
                s_x[r][(tid >> 3) * PASO_X + (tid & 7u)] =
                    reinterpret_cast<const uint4*>(x + (size_t)r * (unsigned)sx)[tid];
        __syncthreads();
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

    // ---- fase 2: una fila por warp; top-8 por 8 maximos de warp ------------------------------------
    __shared__ __align__(16) unsigned short s_id[288];
#pragma unroll
    for (int i = 0; i < 2; ++i) s_id[min(tid + 256u * i, 287u)] = 0xFFFFu;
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
            clave[j] = ((orden16 & 0xffffu) << 8) | (255u - ex);  // >= 256: el 0 es "ya elegido"
            lbs[j] = lb32;
        }
        const unsigned zb = __ldcg(lg + fila * ANCHO_LG + 256u) ^ 0x80000000u;   // -z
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
        // pesos y compuerta: las operaciones de SK-43bf (lanes 0-7: pesos; lane 8: compuerta)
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
        if (lane < 8u) s_id[fila * 8u + lane] = (unsigned short)mi_id;
    }
    if (FASES == 2) {
        if (tid == 0) cuenta[0] = 0;
        return;
    }
    __syncthreads();

    // ---- fase 3: los indices de Marlin MoE, la de SK-43bf ---------------------------------------
    __shared__ unsigned short s_ini[256];
    __shared__ unsigned short s_orden[CAP_ORDEN + 1];      // el ultimo es el descarte
    __shared__ short s_eid[CAP_EID + 1];                   // el ultimo es el descarte
    __shared__ unsigned s_wsum[8];
    const unsigned B = 1u << lb, mB = 0u - B;
    const unsigned numel = M * 9u, npares = M * 8u;
    const unsigned p0 = tid, p1 = min(tid + 256u, 287u);
#pragma unroll
    for (int i = 0; i < 17; ++i)
        s_orden[min(tid + 256u * i, CAP_ORDEN - 1u)] = (unsigned short)numel;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        s_eid[min(tid + 256u * i, CAP_EID - 1u)] = (short)-1;
    __syncthreads();
    const unsigned id0 = s_id[p0], id1 = s_id[p1];
    unsigned cnt = 0, rk0 = 0, rk1 = 0;
    const uint4* id4 = reinterpret_cast<const uint4*>(s_id);
    for (unsigned j8 = 0; j8 < M; ++j8) {
        const uint4 v4 = id4[j8];
        const unsigned pal[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
        for (unsigned q = 0; q < 8; ++q) {
            const unsigned v = (pal[q >> 1] >> (16u * (q & 1u))) & 0xffffu;
            const unsigned j = j8 * 8u + q;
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
    if (lane == 31u) s_wsum[wid] = inc;
    __syncthreads();
    if (wid == 0) {
        unsigned ws = lane < 8u ? s_wsum[lane & 7u] : 0u;
#pragma unroll
        for (unsigned d = 1; d < 8; d <<= 1) {
            const unsigned n = __shfl_up_sync(0xffffffffu, ws, d);
            ws += lane >= d ? n : 0u;
        }
        __syncwarp();
        if (lane < 8u) s_wsum[lane] = ws;
    }
    __syncthreads();
    const unsigned ini = (wid ? s_wsum[(wid - 1u) & 7u] : 0u) + inc - pad;
    const unsigned tot = s_wsum[7];
    s_ini[tid] = (unsigned short)ini;
    __syncthreads();
    const unsigned padm = (M + B - 1u) & mB;
    const unsigned total = tot + padm;
    {
        const unsigned v0 = p0 < npares, v1 = p1 < npares, vc = tid < M;
        const unsigned d0 = s_ini[min(id0, 255u)] + rk0, d1 = s_ini[min(id1, 255u)] + rk1;
        s_orden[v0 ? d0 : CAP_ORDEN] = (unsigned short)((p0 >> 3) * 9u + (p0 & 7u));
        s_orden[v1 ? d1 : CAP_ORDEN] = (unsigned short)((p1 >> 3) * 9u + (p1 & 7u));
        s_orden[vc ? tot + tid : CAP_ORDEN] = (unsigned short)(tid * 9u + 8u);
        const unsigned nb = pad >> lb, b0 = ini >> lb;
        const unsigned nbm = padm >> lb, bm = tot >> lb;
#pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            s_eid[i < nb ? b0 + i : CAP_EID] = (short)tid;
            s_eid[i < nbm ? bm + i : CAP_EID] = (short)256;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 17; ++i) {
        const unsigned o = tid + 256u * i;
        if (o < total) sorted_ids[o] = (int)s_orden[o];
    }
    const unsigned nbt = total >> lb;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned o = tid + 256u * i;
        if (o < nbt) expert_ids[o] = (int)s_eid[o];
    }
    if (tid == 0) {
        npp[0] = (int)total;
        cuenta[0] = 0;
    }
}
