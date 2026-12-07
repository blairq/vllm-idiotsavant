// SK-54: lectura de la HC de Qwen4 con pesos int8 (variante w8fh de G-HC), segunda mitad: suma de
// los parciales de SK-53, SiLU, rotacion de a, GEMV de up int8, compuerta y promedio de streams.
// Copia y particion de SK-41bfm (sk41bfm_hc_compuerta.cu), que queda como esta.
//
//     z[k]    = bf16((((p0 + p1) + p2) + p3) * sd[k] * 2^-5.5)      k = 0..255 (y 256..259: inject)
//     a       = silu(z / 4)                                         [256]
//     b       = H256 (sg . a) / 16                                  fp32
//     lg[c]   = su[c] * sum_k qu[c][k] * b[k]                       c = 0..8191 (4 streams x 2048)
//     entrada = bf16(promedio_streams(sigmoide(lg) * xn))           [2048]
//
// Organizacion: grilla (256), 4 warps; el bloque lleva 8 canales (c0 = 8 * blockIdx.x) de los 4
// streams, el warp s el stream s (como SK-41bfm). Cada warp arma la a rotada de la fila entera
// (el lane l lleva k = 8l..8l+7: el reparto de la GEMV de SK-41bfm), sin shared:
//   1. Todas las cargas primero: las 8 filas de up del warp (8 bytes por lane), sus 8 escalas,
//      las 8 escalas sd y los 8 signos del lane y los 4 xn del epilogo.
//   2. Por fila de token: los 4 parciales de z del lane (de la L2), z, SiLU y Hadamard 256 (3
//      etapas en registros y 5 por shfl xor), * 1/16 (exacto).
//   3. GEMV: cadena de 8 fma por canal (int8 -> fp32 exacto), mariposas xor, * su.
//   4. Compuertas y epilogo como SK-41bfm (pasos 4 y 5).
// El bloque 0 (warp 0, lanes 0..3) escribe ademas las 4 columnas de inject de z en bf16 (zi), que
// lee la lectura siguiente como logits de la escritura pendiente.
//
// Numerica: todo IEEE con redondeo al mas cercano en el orden de arriba; bit a bit igual a su
// emulacion (tools/idiotsavant/qwen4_looped/sk53_emu.py). Unica salvedad: FTZ.
// Contrato de punto flotante, el que tiene hoy (declarado despues, sin cambiar el codigo):
// PTX-FP sk54_hc_compuerta_i8: aritmetica=562 conversion=99 comparacion=8 movimiento=137
// SASS-FP sk54_hc_compuerta_i8: aritmetica=538 conversion=99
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
    return __fmul_rn(p, __int_as_float(((int)kf + 127) << 23));
}

__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.f), y);
    return y;
}

#define INV2048 0.02209708691207961f   // 2^-5.5 redondeado a fp32
#define FMAX 16                        // filas de token por bloque (las del epilogo)

// Ablaciones de medida (solo test_sk53.py::test_ablaciones, nunca en el kernel servido, que se
// compila sin -DABL54): 1 = vacio (misma grilla), 2 = solo leer los pesos, 3 = pesos + GEMV sobre
// la suma de los parciales (sin SiLU ni Hadamard) y la entrada = el logit, 4 = 3 + compuertas y
// promedio, 5 = 4 + SiLU (sin Hadamard). 0 = el kernel entero.
#ifndef ABL54
#define ABL54 0
#endif

// z de la columna k de la fila t: los 4 parciales en orden fijo, escala de la fila y 2^-5.5
__device__ __forceinline__ float z_de(const float* __restrict__ p, unsigned t, int sp, int cp,
                                      unsigned k, float sdk) {
    const float* q = p + (size_t)t * (unsigned)sp + k;
    float zc = __fadd_rn(__fadd_rn(__fadd_rn(q[0], q[cp]), q[2 * cp]), q[3 * cp]);
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(zc, sdk), INV2048)));
}

// p: parciales de SK-53 (p[t * sp + s * cp + c]); sd: escalas de down [>= C]; qu: up int8 [8192,
// 256]; su: escalas de up [8192]; sg: signos int8 [256]; xn: [T, 8192]; ent: [T, 2048]; zi:
// inject en bf16, zi[t * szi + i], i = 0..3 (solo si C > 256). T <= 16.
extern "C" __global__ void __launch_bounds__(128)
sk54_hc_compuerta_i8(const float* __restrict__ p, const float* __restrict__ sd,
                     const int8_t* __restrict__ qu, const float* __restrict__ su,
                     const int8_t* __restrict__ sg, const __nv_bfloat16* __restrict__ xn,
                     __nv_bfloat16* __restrict__ ent, __nv_bfloat16* __restrict__ zi,
                     int sp, int cp, int szi, int C, int T)
{
    __shared__ float lg[FMAX][4][8];
    const unsigned th = threadIdx.x, s = th >> 5, lane = th & 31;
    const unsigned c0 = blockIdx.x * 8;
#if ABL54 == 1
    return;
#endif

    // 1. cargas
    uint2 uq[8];
    const int8_t* fila = qu + ((size_t)(s * 2048 + c0) * 256 + lane * 8);
#pragma unroll
    for (int j = 0; j < 8; ++j) uq[j] = *reinterpret_cast<const uint2*>(fila + (size_t)j * 256);
    float esu[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) esu[j] = su[s * 2048 + c0 + j];
    float esd[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) esd[i] = sd[lane * 8 + i];
    const uint2 usg = *reinterpret_cast<const uint2*>(sg + lane * 8);
    const int8_t* hsg = reinterpret_cast<const int8_t*>(&usg);
    const unsigned te = th >> 3, je = th & 7;
    float x[4];
    if (te < (unsigned)T) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
            x[q] = __bfloat162float(xn[(size_t)te * 8192 + q * 2048 + c0 + je]);
    }

#if ABL54 == 2
    unsigned acc2 = usg.x ^ __float_as_uint(esu[0]) ^ __float_as_uint(esd[0]);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc2 ^= uq[j].x ^ uq[j].y;
    if (acc2 == 0x9e3779b9u && T < 0) ent[th] = __float2bfloat16_rn((float)acc2);
    return;
#endif

#pragma unroll 1
    for (unsigned t = 0; t < (unsigned)T; ++t) {
        // 2. z, SiLU, signos y Hadamard 256
        float b[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = __fmul_rn(z_de(p, t, sp, cp, lane * 8 + i, esd[i]), 0.25f);
#if ABL54 == 3 || ABL54 == 4
            const float a = v;
#else
            const float a = __fmul_rn(v, rec_det(__fadd_rn(1.f, exp_det(-v))));
#endif
            b[i] = hsg[i] < 0 ? -a : a;
        }
#if ABL54 == 0
#pragma unroll
        for (int d = 1; d < 8; d <<= 1)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if ((i & d) == 0) {
                    const float a0 = b[i], a1 = b[i + d];
                    b[i] = __fadd_rn(a0, a1);
                    b[i + d] = __fsub_rn(a0, a1);
                }
#pragma unroll
        for (int m = 1; m < 32; m <<= 1)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float o = __shfl_xor_sync(0xffffffffu, b[i], m);
                b[i] = (lane & m) ? __fsub_rn(o, b[i]) : __fadd_rn(b[i], o);
            }
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = __fmul_rn(b[i], 0.0625f);
#endif

        // 3. GEMV del stream s: el lane j se queda con el logit del canal c0 + j
        float gs = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const int8_t* hq = reinterpret_cast<const int8_t*>(&uq[j]);
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = __fmaf_rn((float)hq[i], b[i], acc);
#pragma unroll
            for (int m = 16; m; m >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, m));
            gs = lane == j ? __fmul_rn(acc, esu[j]) : gs;
        }
        if (lane < 8) lg[t][s][lane] = gs;
        if (blockIdx.x == 0 && s == 0 && lane < 4 && C > 256)
            zi[(size_t)t * (unsigned)szi + lane] =
                __float2bfloat16_rn(z_de(p, t, sp, cp, 256 + lane, sd[256 + lane]));
    }
    __syncthreads();
#if ABL54 == 3
    if (te < (unsigned)T)
        ent[(size_t)te * 2048 + c0 + je] = __float2bfloat16_rn(lg[te][0][je] * x[0]);
    return;
#endif

    // 4. compuertas: (fila, stream, canal) = q / 32, (q / 8) % 4, q % 8
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const unsigned q = th + 128 * r;
        if (q < (unsigned)T * 32) {
            float* pl = &lg[q / 32][(q / 8) % 4][q % 8];
            *pl = rec_det(__fadd_rn(1.f, exp_det(-*pl)));
        }
    }
    __syncthreads();

    // 5. epilogo: promedio de los 4 streams y bf16, un canal de una fila por hilo
    if (te < (unsigned)T) {
        float m = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) m = __fmaf_rn(lg[te][q][je], x[q], m);
        ent[(size_t)te * 2048 + c0 + je] = __float2bfloat16_rn(__fmul_rn(m, 0.25f));
    }
}
