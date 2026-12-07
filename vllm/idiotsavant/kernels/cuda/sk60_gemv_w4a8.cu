// SK-60: GEMV W4A8 de decode (T <= 2) para las lineales densas int4 del Qwen4 con entrada int8
// rotada (VLLM_Q4_GEMV, vllm/idiotsavant/gemv_q4.py). Kernel nuevo; el prologo es una COPIA de la
// cuenta de SK-42bf (sk42bf_had_q8.cu, que no se toca) y los pesos son los MISMOS que lee Marlin
// W4A8: no hay reempaquetado ni memoria extra.
//
//   q, esc = SK-42bf(x)                     H2048 con signos, int8 por token (bit a bit SK-42bf)
//   acc[t, n] = sum_g s16[g, n] * sum_{k en g} q[t, k] * (w4[k, n] - 8)      (ENTERO, int64)
//   y[t, n] = bf16_rn( fp32_rn(acc[t, n]) * esc[t] )
//
// Lo que cambia contra Marlin (marlin_template.h): Marlin pasa cada parcial de K de un bloque a fp32
// (x esc) y suma los parciales en fp32 entre bloques, en serie y con candados; aca toda la suma es
// entera y hay UNA conversion por salida. Con un solo bloque por columna en Marlin, el resultado es el
// mismo bit a bit; con varios puede diferir en el redondeo de esa suma fp32 (a lo sumo unos ulp de
// bf16 en elementos sueltos). La suma entera no depende del orden: el resultado es determinista.
//
// Pesos (formato de gptq_marlin_repack con is_a_8bit, el de marlin_weights / get_weight_perm(4, True)
// de marlin_utils_test.py): uint4b8 empaquetado [K/16, 2N] int32. Por cada bloque de K de 32 (kb) y
// cada tramo de 32 columnas (cc) hay 512 bytes seguidos, en (kb * N + cc * 32) uint4: el lane i lee su
// uint4 (4 palabras). Palabra b del lane (b = 0..3) = columna cc*32 + 8b + i/4; sus 8 nibbles son las
// k = kb*32 + {4t, 16+4t, 4t+1, 16+4t+1, 4t+2, 16+4t+2, 4t+3, 16+4t+3}, t = i % 4. Asi
//   w & 0x0F0F0F0F         = los 4 bytes (sin signo, 0..15) de k = 4t..4t+3
//   (w >> 4) & 0x0F0F0F0F  = los de k = 16+4t..16+4t+3
// y dp4a.s32.u32 con los 4 int8 de q de esas k da sum q * w4; el -8 se resta una vez por grupo:
// sum q (w4 - 8) = sum q w4 - 8 sum q (csum, tabla del prologo).
//
// Escalas de grupo (marlin_permute_scales con is_a_8bit, procesadas a int16 relativas al maximo por
// marlin_act_int8_process_scales): [K/128, N] int16 (vista bf16), permutadas de a 32 columnas con
// scale_perm_single: la columna 8b + c del tramo esta en la posicion 8*(c>>1) + (c&1) + 2b. Se leen con
// signo (Marlin las lee sin signo: el host exige que sean >= 0, asi los dos caminos leen lo mismo).
//
// Cotas (sin desborde para cualquier escala int16): por lane y grupo |sum q (w4-8)| <= 32*127*8 =
// 32512; por la escala, <= 32512 * 32768 < 2^31 (un producto ancho a int64); la suma de grupos y de
// los 4 lanes y de los warps va en int64. Marlin acumula en int32 (gemv_q4.py cuenta al cargar las
// columnas donde su peor caso pasaria 2^31).
//
// Trabajo: unidad = (tramo cc de 32 columnas, grupo de 128 de K) = 2 KB de pesos; U = N/32 * 16. Cada
// bloque toma un rango seguido de unidades (cc primero) y lo parte en 8 rangos seguidos, uno por warp.
// Cada warp acumula en registros mientras no cambia cc; al cambiar (o al final) suma sus 4 lanes, hace
// un atomicAdd int64 por columna y fila en `sumas` y suma a `cuenta[cc]` cuantos grupos aporto. El
// warp que completa los 16 grupos del tramo lee y pone a cero las sumas (atomicExch), escribe las 32
// salidas y pone a cero la cuenta: el espacio de trabajo queda en cero para el proximo lanzamiento
// (va en un grafo CUDA tal cual). Las dos primeras unidades de cada warp se piden ANTES del prologo.
//
// Punto flotante del contrato (por fila: m1 una, m2 dos):
//   prologo      la escala de SK-42bf: umax (u32) -> fp32 y tres productos
//   salida       por columna: acc (s64) -> fp32, el producto por esc y fp32 -> bf16
//   movimiento   la carga de gscale, la escala en shared (escribir y leer) y constantes
//
// PTX-FP sk60_gemv_w4a8_m1: aritmetica=4 conversion=3 movimiento=4
// PTX-FP sk60_gemv_w4a8_m2: aritmetica=8 conversion=6 movimiento=8
// SASS-FP sk60_gemv_w4a8_m1: aritmetica=4 conversion=3
// SASS-FP sk60_gemv_w4a8_m2: aritmetica=8 conversion=6

#include <cuda_bf16.h>
#include <stdint.h>

#define HS 2048
#define GRUPOS 16
#define WARPS 8

__device__ __forceinline__ int dp4a_su(int a, unsigned b, int c) {
    int d;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint4 cargar(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// La cuenta de SK-42bf para la fila xf (256 hilos, el hilo i con los elementos 8i..8i+7): escribe el
// int8 en qf y la escala en *escf (hilo 0). Copia de sk42bf_had_q8.cu, pasos 1 a 7, sin cambios de
// aritmetica; la unica diferencia es que el int8 va a shared y no a global.
__device__ __forceinline__ void rotar_fila(const unsigned short* __restrict__ xf,
                                           const int* __restrict__ signos, int8_t* qf, float* escf,
                                           const float* __restrict__ gscale, int (*su)[256],
                                           unsigned* sem, unsigned* smx) {
    const unsigned lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;

    const uint4 ux = *reinterpret_cast<const uint4*>(xf + c0);
    const unsigned short* hx = reinterpret_cast<const unsigned short*>(&ux);
    uint4 us[2];
    us[0] = *reinterpret_cast<const uint4*>(signos + c0);
    us[1] = *reinterpret_cast<const uint4*>(signos + c0 + 4);
    const unsigned* sg = reinterpret_cast<const unsigned*>(us);

    unsigned mg[8], ee[8], em = 1;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const unsigned b = hx[r];
        const unsigned e = min((b >> 7) & 255u, 254u);
        mg[r] = (((e + 255u) >> 8) << 7) | (b & 127u);
        ee[r] = max(e, 1u);
        em = max(em, ee[r]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) em = max(em, __shfl_xor_sync(0xffffffffu, em, m));
    __syncthreads();  // la fila anterior termino de leer sem, su y smx
    sem[wp] = em;
    __syncthreads();
    unsigned E = 64;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) E = max(E, sem[w2]);

    int v[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int s = (int)ee[r] - (int)E + 11;
        const unsigned izq = mg[r] << max(s, 0);
        const unsigned k = (unsigned)min(max(-s, 1), 16);
        const unsigned der = (mg[r] + (1u << (k - 1))) >> k;
        const unsigned mag = s >= 0 ? izq : der;
        const unsigned neg = (hx[r] >> 15) ^ (sg[r] >> 31);
        v[r] = (int)((mag ^ (0u - neg)) + neg);
    }

#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & h)) {
                const int a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int n = -(int)((lane >> k) & 1u);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int o = __shfl_xor_sync(0xffffffffu, v[r], 1 << k);
            v[r] = o + ((v[r] ^ n) - n);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) su[wp][lane * 8 + r] = v[r];
    __syncthreads();
    int u[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) u[r] = 0;
#pragma unroll
    for (unsigned w2 = 0; w2 < 8; ++w2) {
        const int n = -(int)(__popc(wp & w2) & 1);
#pragma unroll
        for (int r = 0; r < 8; ++r) u[r] += (su[w2][lane * 8 + r] ^ n) - n;
    }

    unsigned a[8], mx = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int n = u[r] >> 31;
        a[r] = (unsigned)((u[r] ^ n) - n);
        mx = max(mx, a[r]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    smx[wp] = mx;
    __syncthreads();
    unsigned umax = 1;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) umax = max(umax, smx[w2]);

    unsigned long long pk = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned long long resto = 254ull * a[r] + umax;
        unsigned qq = 0;
#pragma unroll
        for (int bit = 6; bit >= 0; --bit) {
            const unsigned long long d = (unsigned long long)umax << (bit + 1);
            const unsigned long long cabe = resto >= d;
            resto -= d & (0ull - cabe);
            qq |= (unsigned)cabe << bit;
        }
        const unsigned neg = (unsigned)u[r] >> 31;
        pk |= (unsigned long long)(((qq ^ (0u - neg)) + neg) & 255u) << (8 * r);
    }
    *reinterpret_cast<unsigned long long*>(qf + c0) = pk;

    if (threadIdx.x == 0) {
        const float p = __int_as_float((int)(E - 18u) << 23);
        *escf = __fmul_rn(__fmul_rn(__fmul_rn((float)umax, 0x1.6ce3aep-13f), p), gscale[0]);
    }
}

__device__ __forceinline__ void pedir(uint4 (&b)[4], const uint4* __restrict__ wq, int N, int u,
                                      int lane) {
    const int cc = u >> 4, gr = u & 15;
    const uint4* p = wq + (size_t)(gr * 4) * N + cc * 32 + lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) b[j] = cargar(p + (size_t)j * N);
}

template <int MT>
__device__ __forceinline__ void cuerpo(const unsigned short* __restrict__ x, int sx,
                                       const int* __restrict__ signos,
                                       const float* __restrict__ gscale,
                                       const uint4* __restrict__ wq, const short* __restrict__ ws,
                                       __nv_bfloat16* __restrict__ y, int ldy,
                                       long long* __restrict__ sumas, unsigned* __restrict__ cuenta,
                                       int N, int base, int resto) {
    __shared__ int su[8][256];
    __shared__ unsigned sem[8], smx[8];
    __shared__ __align__(16) int8_t qs[MT][HS];
    __shared__ int csum[MT][GRUPOS][4];
    __shared__ float escs[MT];

    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    // rango del bloque: base unidades cada uno y una mas los primeros `resto` (lo calcula el host:
    // sin division por un valor que no es constante, que ptxas haria en punto flotante)
    const int blq = blockIdx.x;
    const int lo = blq * base + min(blq, resto);
    const int len = base + (blq < resto ? 1 : 0);
    const int u0 = lo + (len * wp) / WARPS;
    const int u1 = lo + (len * (wp + 1)) / WARPS;

    // Las dos primeras unidades del warp viajan mientras se rota la entrada.
    uint4 b0[4], b1[4];
    if (u0 < u1) pedir(b0, wq, N, u0, lane);
    if (u0 + 1 < u1) pedir(b1, wq, N, u0 + 1, lane);

#pragma unroll
    for (int f = 0; f < MT; ++f)
        rotar_fila(x + (size_t)f * (unsigned)sx, signos, qs[f], &escs[f], gscale, su, sem, smx);
    __syncthreads();
    // csum[f][grupo][t] = 8 * suma de los int8 de las k del lane t en el grupo
    for (int i = threadIdx.x; i < MT * GRUPOS * 4; i += WARPS * 32) {
        const int f = i / (GRUPOS * 4), gr = (i >> 2) & (GRUPOS - 1), tt = i & 3;
        const int* q32 = reinterpret_cast<const int*>(qs[f]);
        int s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kb = gr * 4 + j;
            s = dp4a_su(q32[kb * 8 + tt], 0x08080808u, s);
            s = dp4a_su(q32[kb * 8 + 4 + tt], 0x08080808u, s);
        }
        csum[f][gr][tt] = s;
    }
    __syncthreads();

    long long acc[MT][4];
#pragma unroll
    for (int f = 0; f < MT; ++f)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[f][b] = 0;
    int cc_act = -1;
    unsigned ng = 0;

    // Una vuelta de mas (u == u1) para volcar el ultimo tramo: el volcado esta en un solo lugar.
    for (int u = u0;; ++u) {
        const bool fin = u >= u1;
        const int cc = fin ? -2 : (u >> 4), gr = u & 15;
        if (cc != cc_act && cc_act >= 0) {
            // suma de los 4 lanes de la columna y atomicAdd int64 por columna y fila
#pragma unroll
            for (int f = 0; f < MT; ++f)
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    long long v = acc[f][b];
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    if (t == 0)
                        atomicAdd(reinterpret_cast<unsigned long long*>(
                                      sumas + (size_t)f * N + cc_act * 32 + 8 * b + g),
                                  (unsigned long long)v);
                    acc[f][b] = 0;
                }
            __threadfence();
            __syncwarp();
            unsigned ultimo = 0;
            if (lane == 0) ultimo = atomicAdd(cuenta + cc_act, ng) + ng == GRUPOS;
            ultimo = __shfl_sync(0xffffffffu, ultimo, 0);
            if (ultimo) {
                // el tramo esta completo: leer y poner a cero las sumas, escribir las 32 salidas
                __threadfence();
                const int col = cc_act * 32 + lane;
#pragma unroll
                for (int f = 0; f < MT; ++f) {
                    const long long v = (long long)atomicExch(
                        reinterpret_cast<unsigned long long*>(sumas + (size_t)f * N + col), 0ull);
                    y[(size_t)f * ldy + col] =
                        __float2bfloat16_rn(__fmul_rn(__ll2float_rn(v), escs[f]));
                }
                if (lane == 0) atomicExch(cuenta + cc_act, 0u);
            }
            ng = 0;
        }
        if (fin) break;
        cc_act = cc;

        // escalas de las 4 columnas del lane en este grupo
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(ws + (size_t)gr * N + cc * 32 +
                                                               8 * (g >> 1)));
        const unsigned sw[4] = {sv.x, sv.y, sv.z, sv.w};
        const int corr = (g & 1) * 16;
        int s[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) s[b] = (int)(short)(unsigned short)(sw[b] >> corr);

        int ga[MT][4];
#pragma unroll
        for (int f = 0; f < MT; ++f)
#pragma unroll
            for (int b = 0; b < 4; ++b) ga[f][b] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kb = gr * 4 + j;
            const unsigned w[4] = {b0[j].x, b0[j].y, b0[j].z, b0[j].w};
#pragma unroll
            for (int f = 0; f < MT; ++f) {
                const int* q32 = reinterpret_cast<const int*>(qs[f]);
                const int alo = q32[kb * 8 + t], ahi = q32[kb * 8 + 4 + t];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    ga[f][b] = dp4a_su(alo, w[b] & 0x0F0F0F0Fu, ga[f][b]);
                    ga[f][b] = dp4a_su(ahi, (w[b] >> 4) & 0x0F0F0F0Fu, ga[f][b]);
                }
            }
        }
#pragma unroll
        for (int f = 0; f < MT; ++f) {
            const int c = csum[f][gr][t];
#pragma unroll
            for (int b = 0; b < 4; ++b) acc[f][b] += (long long)(ga[f][b] - c) * s[b];
        }
        ++ng;

#pragma unroll
        for (int j = 0; j < 4; ++j) b0[j] = b1[j];
        if (u + 2 < u1) pedir(b1, wq, N, u + 2, lane);
    }
}

// x: [T, 2048] bf16 (bits) con paso de fila sx elementos (multiplo de 8, alineada a 16 bytes);
// signos [2048] int32 +-1; gscale [1] fp32; wq: pesos Marlin W4A8 [K/16, 2N] int32 (vista uint4);
// ws: escalas [K/128, N] int16; y: [T, N] bf16 con paso ldy; sumas: int64 [2, >= N] en CERO;
// cuenta: u32 [>= N/32] en CERO (los dos quedan en cero al terminar). N multiplo de 32. Con
// U = N/32 * 16 unidades y G bloques: base = U / G, resto = U % G.
extern "C" __global__ void __launch_bounds__(WARPS * 32)
sk60_gemv_w4a8_m1(const unsigned short* __restrict__ x, int sx, const int* __restrict__ signos,
                  const float* __restrict__ gscale, const uint4* __restrict__ wq,
                  const short* __restrict__ ws, __nv_bfloat16* __restrict__ y, int ldy,
                  long long* __restrict__ sumas, unsigned* __restrict__ cuenta, int N,
                  int base, int resto) {
    cuerpo<1>(x, sx, signos, gscale, wq, ws, y, ldy, sumas, cuenta, N, base, resto);
}

// m2 con dos bloques por SM: sin el tope ptxas usa 154 registros (uno por SM).
extern "C" __global__ void __launch_bounds__(WARPS * 32, 2)
sk60_gemv_w4a8_m2(const unsigned short* __restrict__ x, int sx, const int* __restrict__ signos,
                  const float* __restrict__ gscale, const uint4* __restrict__ wq,
                  const short* __restrict__ ws, __nv_bfloat16* __restrict__ y, int ldy,
                  long long* __restrict__ sumas, unsigned* __restrict__ cuenta, int N,
                  int base, int resto) {
    cuerpo<2>(x, sx, signos, gscale, wq, ws, y, ldy, sumas, cuenta, N, base, resto);
}
