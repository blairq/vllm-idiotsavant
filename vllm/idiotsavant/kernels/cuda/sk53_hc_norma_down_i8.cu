// SK-53: lectura de la HC de Qwen4 con pesos int8 (variante w8fh de G-HC), primera mitad: norma +
// rotacion de xn + GEMV down/inject int8. Copia y particion de SK-52bf (sk52bf_hc_norma_down.cu),
// que queda como esta. La segunda mitad es SK-54 (sk54_hc_compuerta_i8.cu).
//
//     g[s]  = 2 * sigmoide(iny[s] / 4)
//     ho    = bf16(h + y * g[s])                          por stream s y canal c   (como SK-52bf)
//     xn    = bf16(ho * rs[s] * (1 + w))                  rs[s] = 1 / sqrt(media_c(ho^2) + eps)
//     u     = H2048 (sg . xn)                             por stream, fp32, SIN el 1/sqrt(2048)
//     p[s][c] = sum_k qd[c][s*2048 + k] * u[s][k]         c = 0..C-1, parcial del stream s
//
// La escala de la fila (sd[c]) y el 1/sqrt(2048) se aplican en SK-54, que suma los 4 parciales:
// z[c] = bf16((((p0 + p1) + p2) + p3) * sd[c] * 2^-5.5). Los pesos qd = round(Wd . diag(sg) . H /
// sd) los arma vllm/idiotsavant/hc_int8_q4.py (la misma cuenta que mide estudio_hc_int8.py).
//
// Organizacion: grilla (ceil(C / 10), 4), 256 hilos. El bloque (g, s) lleva las columnas 10g..10g+9
// y el stream s: K = 2048 (el bloque de la Hadamard), asi la norma y la rotacion son solo del
// stream s y no hay suma entre bloques dentro del stream. El hilo i lleva los canales 8i..8i+7.
//   1. Todas las cargas primero: los 10 uint2 de pesos del hilo (10 columnas x 8 k, int8) y los 8
//      signos; despues, por fila, h, y, w e iny.
//   2. Norma del stream como SK-52bf (mismas cuentas y mismo arbol de sumas: ho y xn bit a bit los
//      de SK-40bbf).
//   3. Rotacion: signos, Hadamard en fp32 por etapas de mariposa (a, b) -> (a + b, a - b):
//      distancias 1, 2, 4 en registros, 8..128 por shfl xor (1..16) y 256, 512, 1024 en shared
//      (el hilo i toma las posiciones i + 256 m, m = 0..7, y las devuelve).
//   4. GEMV de las 10 columnas: cadena de 8 fma por columna (int8 -> fp32 exacto), mariposas xor
//      en el warp y arbol xor (4, 2, 1) entre los 8 warps por shared, como SK-52bf.
//   5. Los hilos 0..9 escriben p. Los bloques g = 0 escriben ho y xn del stream.
// Las filas de token van en un bucle: los pesos quedan en registros para todas.
//
// Numerica: todo IEEE con redondeo al mas cercano en el orden de arriba; bit a bit igual a su
// emulacion (tools/idiotsavant/qwen4_looped/sk53_emu.py). Unica salvedad: FTZ.
// Contrato de punto flotante, el que tiene hoy (declarado despues, sin cambiar el codigo):
// PTX-FP sk53_hc_norma_down_i8: aritmetica=375 conversion=98 comparacion=17 movimiento=73
// SASS-FP sk53_hc_norma_down_i8: aritmetica=370 conversion=98
#include <cuda_bf16.h>
#include <stdint.h>

// exp(t) con operaciones IEEE: t = k ln2 + r, 2^k por el polinomio de Taylor de grado 7 en r.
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

// 1/d para d >= 1: semilla por resta de bits y 3 pasos de Newton.
__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.f), y);
    return y;
}

// 1/sqrt(x) para x > 0: semilla por resta de bits y 3 pasos de Newton.
__device__ __forceinline__ float rsq_det(float x) {
    float y = __int_as_float(0x5F3759DF - (__float_as_int(x) >> 1));
    const float medio = __fmul_rn(x, 0.5f);
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmul_rn(y, __fmaf_rn(-__fmul_rn(medio, y), y, 1.5f));
    return y;
}

#define NC 10

// Ablaciones de medida (solo test_sk53.py::test_ablaciones, nunca en el kernel servido, que se
// compila sin -DABL53): 1 = vacio (misma grilla), 2 = solo leer los pesos, 3 = pesos + GEMV sobre
// h sin norma ni rotacion, 4 = + norma (sin Hadamard). 0 = el kernel entero.
#ifndef ABL53
#define ABL53 0
#endif

// h: residuo [T, 8192]; ho, xn: [T, 8192]; y: salida pendiente, 2048 por fila con paso sy; iny: 4
// logits por fila con paso si (sy = si = 0 con una fila de ceros si no hay nada pendiente); w: peso
// de la norma [8192]; qd: pesos int8 [>= C, 8192]; sg: signos int8 [8192]; p: parciales fp32,
// p[t * sp + s * cp + c]. C columnas (260 o 256). Filas alineadas a 16 bytes (qd a 8).
extern "C" __global__ void __launch_bounds__(256)
sk53_hc_norma_down_i8(const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ ho,
                      __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ y,
                      const __nv_bfloat16* __restrict__ iny, const __nv_bfloat16* __restrict__ w,
                      const int8_t* __restrict__ qd, const int8_t* __restrict__ sg,
                      float* __restrict__ p, int sy, int si, int sp, int cp, int C, float eps,
                      int T)
{
    __shared__ float sm[8];
    __shared__ float sd[NC][8];
    __shared__ float buf[2048];
    const unsigned lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;
    const unsigned s = blockIdx.y;
    const unsigned col0 = blockIdx.x * NC;
#if ABL53 == 1
    return;
#endif

    // 1. pesos del hilo: columna col0 + q, k = s * 2048 + c0 .. + 7; y los signos
    uint2 uq[NC];
#pragma unroll
    for (int q = 0; q < NC; ++q)
        uq[q] = col0 + q < (unsigned)C
            ? *reinterpret_cast<const uint2*>(qd + (size_t)(col0 + q) * 8192 + s * 2048 + c0)
            : make_uint2(0u, 0u);
    const uint2 usg = *reinterpret_cast<const uint2*>(sg + s * 2048 + c0);
    const int8_t* hsg = reinterpret_cast<const int8_t*>(&usg);
    const uint4 uw = *reinterpret_cast<const uint4*>(w + s * 2048 + c0);
    const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
#if ABL53 == 2
    unsigned acc2 = usg.x ^ usg.y ^ uw.x;
#pragma unroll
    for (int q = 0; q < NC; ++q) acc2 ^= uq[q].x ^ uq[q].y;
    if (acc2 == 0x9e3779b9u && T < 0) p[threadIdx.x] = (float)acc2;
    return;
#endif

#pragma unroll 1
    for (unsigned t = 0; t < (unsigned)T; ++t) {
        const size_t fila = (size_t)t * 8192 + s * 2048 + c0;
#if ABL53 == 3
        float u[8];
        {
            const uint4 uh = *reinterpret_cast<const uint4*>(h + fila);
            const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&uh);
#pragma unroll
            for (int j = 0; j < 8; ++j) u[j] = __bfloat162float(hh[j]);
        }
#else
        // 2. norma del stream s, como SK-52bf
        const uint4 uy = *reinterpret_cast<const uint4*>(y + (size_t)t * (unsigned)sy + c0);
        const __nv_bfloat16* hy = reinterpret_cast<const __nv_bfloat16*>(&uy);
        const uint4 uh = *reinterpret_cast<const uint4*>(h + fila);
        const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&uh);
        const float qi = __fmul_rn(__bfloat162float(iny[(size_t)t * (unsigned)si + s]), 0.25f);
        const float r = rec_det(__fadd_rn(1.f, exp_det(-qi)));
        const float g = __fadd_rn(r, r);
        float v[8], ss = 0.f;
        uint4 un;
        __nv_bfloat16* hn = reinterpret_cast<__nv_bfloat16*>(&un);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            hn[j] = __float2bfloat16_rn(__fmaf_rn(__bfloat162float(hy[j]), g, __bfloat162float(hh[j])));
            v[j] = __bfloat162float(hn[j]);
            ss = __fmaf_rn(v[j], v[j], ss);
        }
        if (blockIdx.x == 0) *reinterpret_cast<uint4*>(ho + fila) = un;
#pragma unroll
        for (int m = 16; m; m >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m));
        sm[wp] = ss;
        __syncthreads();
        ss = sm[lane & 7];
#pragma unroll
        for (int m = 4; m; m >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m));
        const float rs = rsq_det(__fadd_rn(__fmul_rn(ss, 1.f / 2048.f), eps));
        uint4 ux;
        __nv_bfloat16* hx = reinterpret_cast<__nv_bfloat16*>(&ux);
        float u[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float tt = __fmul_rn(v[j], rs);
            hx[j] = __float2bfloat16_rn(__fmaf_rn(tt, __bfloat162float(hw[j]), tt));
            const float x = __bfloat162float(hx[j]);
            u[j] = hsg[j] < 0 ? -x : x;
        }
        if (blockIdx.x == 0) *reinterpret_cast<uint4*>(xn + fila) = ux;
#if ABL53 != 4

        // 3. Hadamard 2048 (sin normalizar): distancias 1, 2, 4 en registros
#pragma unroll
        for (int d = 1; d < 8; d <<= 1)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if ((j & d) == 0) {
                    const float a = u[j], b = u[j + d];
                    u[j] = __fadd_rn(a, b);
                    u[j + d] = __fsub_rn(a, b);
                }
        // distancias 8..128: lane xor 1..16
#pragma unroll
        for (int m = 1; m < 32; m <<= 1)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float o = __shfl_xor_sync(0xffffffffu, u[j], m);
                u[j] = (lane & m) ? __fsub_rn(o, u[j]) : __fadd_rn(u[j], o);
            }
        // distancias 256, 512, 1024: entre warps, por shared
#pragma unroll
        for (int j = 0; j < 8; ++j) buf[c0 + j] = u[j];
        __syncthreads();
        float e[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) e[m] = buf[threadIdx.x + 256 * m];
#pragma unroll
        for (int d = 1; d < 8; d <<= 1)
#pragma unroll
            for (int m = 0; m < 8; ++m)
                if ((m & d) == 0) {
                    const float a = e[m], b = e[m + d];
                    e[m] = __fadd_rn(a, b);
                    e[m + d] = __fsub_rn(a, b);
                }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < 8; ++m) buf[threadIdx.x + 256 * m] = e[m];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) u[j] = buf[c0 + j];
#endif
#endif

        // 4. GEMV de las columnas del bloque
        float dq[NC];
#pragma unroll
        for (int q = 0; q < NC; ++q) {
            const int8_t* hq = reinterpret_cast<const int8_t*>(&uq[q]);
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = __fmaf_rn((float)hq[j], u[j], acc);
            dq[q] = acc;
        }
#pragma unroll
        for (int m = 16; m; m >>= 1)
#pragma unroll
            for (int q = 0; q < NC; ++q) dq[q] = __fadd_rn(dq[q], __shfl_xor_sync(0xffffffffu, dq[q], m));
        if (lane == 0) {
#pragma unroll
            for (int q = 0; q < NC; ++q) sd[q][wp] = dq[q];
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < NC; ++q) dq[q] = sd[q][lane & 7];
#pragma unroll
        for (int m = 4; m; m >>= 1)
#pragma unroll
            for (int q = 0; q < NC; ++q) dq[q] = __fadd_rn(dq[q], __shfl_xor_sync(0xffffffffu, dq[q], m));

        // 5. parciales del stream
        float dz = dq[0];
#pragma unroll
        for (int q = 1; q < NC; ++q) dz = threadIdx.x == (unsigned)q ? dq[q] : dz;
        if (threadIdx.x < NC && col0 + threadIdx.x < (unsigned)C)
            p[(size_t)t * (unsigned)sp + s * (unsigned)cp + col0 + threadIdx.x] = dz;
        __syncthreads();
    }
}
