// SK-60: GEMV W4A8 de decode y verificacion (T = 1..16 filas; objetivo DFlash2 hasta 8) para las
// lineales densas int4 del Qwen4 con entrada int8 rotada (VLLM_Q4_GEMV, vllm/idiotsavant/gemv_q4.py).
// Kernel nuevo; los pesos son los MISMOS que lee Marlin W4A8: no hay reempaquetado ni memoria extra.
//
// FORMA tp: 2 (N es el de una placa; K = 2048 entero en cada placa)
// FORMA dtype: entrada bf16 [T, 2048] (m1, m2) o int8 [T, 2048] + escala fp32 [T] de SK-42bf (q8,
//              q16); pesos uint4b8 grupo 128 en formato Marlin W4A8; escalas int16 >= 0; salida bf16
// FORMA filas: m1 1, m2 2, q8 3..8, q16 9..16
// FORMA estado: ninguno (espacio de trabajo int64 [16, >= N] y u32 [>= N/32] que el kernel deja en 0)
//
//   q, esc = SK-42bf(x)                     H2048 con signos, int8 por token (bit a bit SK-42bf)
//   acc[t, n] = sum_g s16[g, n] * sum_{k en g} q[t, k] * (w4[k, n] - 8)      (ENTERO)
//   y[t, n] = bf16_rn( fp32_rn(acc[t, n]) * esc[t] )
//
// mma.sync.m16n8k32.s8.s8.s32 con las FILAS como lado M (filas de relleno en cero): el formato
// is_a_8bit de Marlin es justo el fragmento B de esa mma, asi que cada palabra de pesos se usa tal cual
// (nibble -> int8 con el -8) para todas las filas a la vez; el costo por unidad no crece con T (hasta
// 8 filas usa la mitad de arriba del mosaico; 9..16 tambien la de abajo, la misma mma).
//
// Dos prologos:
//   m1, m2   cada bloque repite la cuenta de SK-42bf (COPIA de sk42bf_had_q8.cu, que no se toca) en
//            shared mientras ya vienen sus primeros pesos: un lanzamiento en vez de dos.
//   q8, q16  la rotacion ya la hizo SK-42bf (una vez, T bloques); cada bloque copia el int8 de las T
//            filas a shared. Rotar adentro cuesta ~0,6-0,9 us de SM por fila en CADA bloque (estimado).
//
// Contra Marlin (marlin_template.h): Marlin pasa cada parcial de K de un bloque a fp32 (x esc) y suma
// los parciales en fp32 entre bloques; aca toda la suma es entera y hay UNA conversion por salida. Con
// un solo bloque por columna en Marlin, bit a bit igual; con varios puede diferir en el redondeo de
// esa suma fp32. La suma entera no depende del orden: determinista.
//
// Pesos (formato de gptq_marlin_repack con is_a_8bit, el de marlin_weights / get_weight_perm(4, True)
// de marlin_utils_test.py): uint4b8 empaquetado [K/16, 2N] int32. Por cada bloque de K de 32 (kb) y
// cada tramo de 32 columnas (cc) hay 512 bytes seguidos, en (kb * N + cc * 32) uint4: el lane i lee su
// uint4 (4 palabras). Palabra b del lane (b = 0..3) = columna cc*32 + 8b + i/4; sus 8 nibbles son las
// k = kb*32 + {4t, 16+4t, 4t+1, 16+4t+1, 4t+2, 16+4t+2, 4t+3, 16+4t+3}, t = i % 4. Asi
//   w & 0x0F0F0F0F         = los 4 nibbles (0..15) de k = 4t..4t+3          (registro b0 de la mma)
//   (w >> 4) & 0x0F0F0F0F  = los de k = 16+4t..16+4t+3                     (registro b1)
// del mosaico n8 = columnas cc*32 + 8b .. 8b+7 (n = i/4), y ((v + 0x78787878) ^ 0x80808080) los pasa a
// int8 con el -8 (v + 0x78 <= 0x87: sin acarreo entre bytes).
// Fragmento A (filas): a0 = q[g][4t..], a1 = q[g+8][4t..], a2 = q[g][16+4t..], a3 = q[g+8][16+4t..]
// (g = i/4), de shared con paso de fila 2048 + 16 bytes (sin conflictos de banco).
// Fragmento C: c0, c1 = fila g, columnas 8b + 2t, 8b + 2t + 1; c2, c3 = fila g + 8, las mismas.
//
// Escalas de grupo (marlin_permute_scales con is_a_8bit, int16 relativas al maximo por
// marlin_act_int8_process_scales): [K/128, N] int16, permutadas de a 32 columnas con
// scale_perm_single: la columna 8b + c del tramo esta en 8*(c>>1) + (c&1) + 2b; las de las columnas
// 8b + 2t y 8b + 2t + 1 son los shorts 8t + 2b y 8t + 2b + 1: un uint4 por lane, la palabra b. Se
// leen con signo; el host exige >= 0 (Marlin las lee sin signo).
//
// Cotas: por grupo |sum q (w4-8)| <= 128*127*8 = 130048 (int32 de la mma, 4 bloques de K); por la
// escala, producto ancho a int64 (<= 130048 * 32768); la suma de grupos, warps y bloques en int64.
//
// Trabajo: unidad = (tramo cc de 32 columnas, grupo de 128 de K) = 2 KB de pesos; U = N/32 * 16. Cada
// bloque toma un rango seguido de unidades (cc primero) y lo parte en 8 rangos seguidos, uno por warp.
// Cada warp acumula en registros mientras no cambia cc; al cambiar (o al final) hace un atomicAdd int64
// por columna y fila en `sumas` y suma a `cuenta[cc]` cuantos grupos aporto. El warp que completa los
// 16 grupos del tramo lee y pone a cero las sumas (atomicExch), escribe las salidas y pone a cero la
// cuenta: el espacio de trabajo queda en cero para el proximo lanzamiento (va en un grafo CUDA tal
// cual). Las dos primeras unidades de cada warp se piden ANTES del prologo.
//
// Punto flotante del contrato (por fila admitida: m1 1, m2 2, q8 8, q16 16):
//   prologo m1/m2  la escala de SK-42bf: umax (u32) -> fp32 y tres productos
//   salida         por columna: acc (s64) -> fp32, el producto por esc y fp32 -> bf16
//   movimiento     escala de/a shared o global y constantes
//
// PTX-FP sk60_gemv_w4a8_m1: aritmetica=4 conversion=3 movimiento=4
// PTX-FP sk60_gemv_w4a8_m2: aritmetica=8 conversion=6 movimiento=8
// PTX-FP sk60_gemv_w4a8_q8: aritmetica=8 conversion=16 movimiento=11
// PTX-FP sk60_gemv_w4a8_q16: aritmetica=16 conversion=32 movimiento=19
// SASS-FP sk60_gemv_w4a8_m1: aritmetica=4 conversion=3
// SASS-FP sk60_gemv_w4a8_m2: aritmetica=8 conversion=6
// SASS-FP sk60_gemv_w4a8_q8: aritmetica=8 conversion=16
// SASS-FP sk60_gemv_w4a8_q16: aritmetica=16 conversion=32

#include <cuda_bf16.h>
#include <stdint.h>

#define HS 2048
#define GRUPOS 16
#define WARPS 8
#define PASO_Q (HS + 16)

__device__ __forceinline__ int con_signo(unsigned v) {
    return (int)((v + 0x78787878u) ^ 0x80808080u);
}

__device__ __forceinline__ void mma_s8(int (&d)[4], int a0, int a1, int a2, int a3, int b0,
                                       int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

// MT = 8 o 16 filas en shared (las de relleno en cero). ROTA = 1 o 2: x es bf16 y se rotan esas filas
// adentro; ROTA = 0: q8 [T, 2048] int8 y esc8 [T] fp32 de SK-42bf (T <= MT).
template <int MT, int ROTA>
__device__ __forceinline__ void cuerpo(const unsigned short* __restrict__ x, int sx,
                                       const int* __restrict__ signos,
                                       const float* __restrict__ gscale,
                                       const int8_t* __restrict__ q8, const float* __restrict__ esc8,
                                       int T, const uint4* __restrict__ wq,
                                       const short* __restrict__ ws, __nv_bfloat16* __restrict__ y,
                                       int ldy, long long* __restrict__ sumas,
                                       unsigned* __restrict__ cuenta, int N, int base, int resto) {
    constexpr int MITADES = MT / 8;  // 1: filas 0..7; 2: tambien 8..15
    __shared__ int su[ROTA ? 8 : 1][256];
    __shared__ unsigned sem[8], smx[8];
    __shared__ __align__(16) int8_t qs[MT * PASO_Q];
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

    // Las dos primeras unidades del warp viajan mientras se prepara la entrada.
    uint4 b0[4], b1[4];
    if (u0 < u1) pedir(b0, wq, N, u0, lane);
    if (u0 + 1 < u1) pedir(b1, wq, N, u0 + 1, lane);

    // filas en cero (las de relleno) y, sin rotar, el int8 de SK-42bf
    for (int i = threadIdx.x; i < MT * (HS / 16); i += WARPS * 32) {
        const int f = i / (HS / 16), c = i % (HS / 16);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (ROTA == 0 && f < T) v = __ldg(reinterpret_cast<const uint4*>(q8 + (size_t)f * HS) + c);
        reinterpret_cast<uint4*>(qs + f * PASO_Q)[c] = v;
    }
    if constexpr (ROTA == 0) {
        if (threadIdx.x < MT) escs[threadIdx.x] = (int)threadIdx.x < T ? esc8[threadIdx.x] : 0.f;
    } else {
        __syncthreads();
#pragma unroll
        for (int f = 0; f < ROTA; ++f)
            rotar_fila(x + (size_t)f * (unsigned)sx, signos, qs + f * PASO_Q, &escs[f], gscale,
                       reinterpret_cast<int(*)[256]>(su), sem, smx);
    }
    __syncthreads();

    long long acc[MITADES][4][2];
#pragma unroll
    for (int h = 0; h < MITADES; ++h)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[h][b][0] = acc[h][b][1] = 0;
    int cc_act = -1;
    unsigned ng = 0;

    // Una vuelta de mas (u == u1) para volcar el ultimo tramo: el volcado esta en un solo lugar.
    for (int u = u0;; ++u) {
        const bool fin = u >= u1;
        const int cc = fin ? -2 : (u >> 4), gr = u & 15;
        if (cc != cc_act && cc_act >= 0) {
            // atomicAdd int64 por fila (g, g + 8) y columna (8b + 2t + e)
#pragma unroll
            for (int h = 0; h < MITADES; ++h)
#pragma unroll
                for (int b = 0; b < 4; ++b)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int f = g + 8 * h;
                        if (f < T)
                            atomicAdd(reinterpret_cast<unsigned long long*>(
                                          sumas + (size_t)f * N + cc_act * 32 + 8 * b + 2 * t + e),
                                      (unsigned long long)acc[h][b][e]);
                        acc[h][b][e] = 0;
                    }
            __threadfence();
            __syncwarp();
            unsigned ultimo = 0;
            if (lane == 0) ultimo = atomicAdd(cuenta + cc_act, ng) + ng == GRUPOS;
            ultimo = __shfl_sync(0xffffffffu, ultimo, 0);
            if (ultimo) {
                // el tramo esta completo: leer y poner a cero las sumas, escribir las salidas
                __threadfence();
                const int col = cc_act * 32 + lane;
#pragma unroll
                for (int f = 0; f < (ROTA ? ROTA : MT); ++f) {
                    if (f < T) {
                        const long long v = (long long)atomicExch(
                            reinterpret_cast<unsigned long long*>(sumas + (size_t)f * N + col),
                            0ull);
                        y[(size_t)f * ldy + col] =
                            __float2bfloat16_rn(__fmul_rn(__ll2float_rn(v), escs[f]));
                    }
                }
                if (lane == 0) atomicExch(cuenta + cc_act, 0u);
            }
            ng = 0;
        }
        if (fin) break;
        cc_act = cc;

        // escalas de las columnas 8b + 2t y 8b + 2t + 1 del tramo: shorts 8t + 2b + e
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(ws + (size_t)gr * N + cc * 32 + 8 * t));
        const unsigned sw[4] = {sv.x, sv.y, sv.z, sv.w};

        int c[4][4];
#pragma unroll
        for (int b = 0; b < 4; ++b) c[b][0] = c[b][1] = c[b][2] = c[b][3] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kb = gr * 4 + j;
            const unsigned w[4] = {b0[j].x, b0[j].y, b0[j].z, b0[j].w};
            // mosaico M de 16: filas 0..7 arriba (a0, a2) y 8..15 abajo (a1, a3; en cero con MT = 8)
            const int* f0 = reinterpret_cast<const int*>(qs + g * PASO_Q) + kb * 8;
            const int a0 = f0[t], a2 = f0[4 + t];
            int a1 = 0, a3 = 0;
            if constexpr (MITADES == 2) {
                const int* f1 = reinterpret_cast<const int*>(qs + (g + 8) * PASO_Q) + kb * 8;
                a1 = f1[t];
                a3 = f1[4 + t];
            }
#pragma unroll
            for (int b = 0; b < 4; ++b)
                mma_s8(c[b], a0, a1, a2, a3, con_signo(w[b] & 0x0F0F0F0Fu),
                       con_signo((w[b] >> 4) & 0x0F0F0F0Fu));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) b0[j] = b1[j];
        if (u + 2 < u1) pedir(b1, wq, N, u + 2, lane);

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int s0 = (int)(short)(unsigned short)(sw[b] & 0xFFFFu);
            const int s1 = (int)(short)(unsigned short)(sw[b] >> 16);
            acc[0][b][0] += (long long)c[b][0] * s0;
            acc[0][b][1] += (long long)c[b][1] * s1;
            if constexpr (MITADES == 2) {
                acc[1][b][0] += (long long)c[b][2] * s0;
                acc[1][b][1] += (long long)c[b][3] * s1;
            }
        }
        ++ng;
    }
}

#define ARGS_COMUNES                                                                            \
    const uint4 *__restrict__ wq, const short *__restrict__ ws, __nv_bfloat16 *__restrict__ y, \
        int ldy, long long *__restrict__ sumas, unsigned *__restrict__ cuenta, int N, int base,  \
        int resto

// m1/m2: x [T, 2048] bf16 (bits) con paso de fila sx elementos (multiplo de 8, alineada a 16 bytes);
// signos [2048] int32 +-1; gscale [1] fp32.
// q8/q16: q8 [T, 2048] int8 contiguo y esc8 [T] fp32 (los de SK-42bf), T <= 8/16.
// Comun: wq pesos Marlin W4A8 [K/16, 2N] int32 (vista uint4); ws escalas [K/128, N] int16; y [T, N]
// bf16 con paso ldy; sumas int64 [16, >= N] en CERO; cuenta u32 [>= N/32] en CERO (quedan en cero al
// terminar). N multiplo de 32. Con U = N/32 * 16 unidades y G bloques: base = U / G, resto = U % G.
extern "C" __global__ void __launch_bounds__(WARPS * 32, 2)
sk60_gemv_w4a8_m1(const unsigned short* __restrict__ x, int sx, const int* __restrict__ signos,
                  const float* __restrict__ gscale, ARGS_COMUNES) {
    cuerpo<8, 1>(x, sx, signos, gscale, nullptr, nullptr, 1, wq, ws, y, ldy, sumas, cuenta, N, base,
                 resto);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, 2)
sk60_gemv_w4a8_m2(const unsigned short* __restrict__ x, int sx, const int* __restrict__ signos,
                  const float* __restrict__ gscale, ARGS_COMUNES) {
    cuerpo<8, 2>(x, sx, signos, gscale, nullptr, nullptr, 2, wq, ws, y, ldy, sumas, cuenta, N, base,
                 resto);
}

#define ENTRADA_Q(MT)                                                                             \
    extern "C" __global__ void __launch_bounds__(WARPS * 32, 2)                                 \
        sk60_gemv_w4a8_q##MT(const int8_t* __restrict__ q8, const float* __restrict__ esc8, int T, \
                             ARGS_COMUNES) {                                                     \
        cuerpo<MT, 0>(nullptr, 0, nullptr, nullptr, q8, esc8, T, wq, ws, y, ldy, sumas, cuenta,  \
                      N, base, resto);                                                           \
    }

ENTRADA_Q(8)
ENTRADA_Q(16)
