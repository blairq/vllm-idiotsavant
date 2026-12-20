// SPDX-License-Identifier: Apache-2.0
//
// SK-56b: el lm_head int8 x int8 del Qwen4 para 1 a 16 filas por token (decode, verificacion de DFlash2 y
// el borrador), con K partida entre los 8 warps del bloque (VLLM_Q4_LM_HEAD_SK56B, lm_head_int8_q4.py).
// Copia de la entrada m1 de SK-56 (sk56_cabeza_i8.cu, que queda como esta) con otro reparto del trabajo.
//
//     y[t, v] = bf16( (fp32(acc[t, v]) * sx[t]) * sw[v] ),   acc = sum_k x[t, k] * w[v, k]  (int32)
//
// FORMA
//   x int8 [T, K], sx fp32 [T], w int8 [N, K], sw fp32 [N], y bf16 [T, ldy]; K multiplo de 512, N de 32
//   filas: 1 a 16 por bloque en x (blockIdx.y recorre los tramos de 16 tokens si hay mas)
//
// Por que da los mismos bits que SK-56: el producto es entero (mma m16n8k32 s8 x s8 -> s32, exacto) y la
// suma de enteros no depende del orden, asi que repartir K entre warps y sumar las 8 partes en int32
// (|acc| <= 127^2 K < 2^31, sin desborde en ningun parcial) da el MISMO acc. El epilogo es el de SK-56
// letra por letra (cvt.rn s32 -> f32, dos mul.rn, cvt.rn.bf16x2), asi que y sale bit a bit igual.
//
// Medido (test_sk56b, 08-12, forma real N = 124.160, con derrame y __launch_bounds__(256, 3)): 1 fila 332
// contra 474 us de SK-56 (766 contra 536 GB/s), 16 filas 339 contra 476. Con (256, 2), sin derrame.
// Por que va mas rapido: SK-56 m1 da a cada warp 32 filas de vocabulario con la K
// entera (32 vueltas de 64 bytes, 2 desenrolladas) y la grilla de 970 bloques de 4 warps no llena una
// cantidad entera de olas. Aca un bloque de 8 warps toma 32 filas contiguas (64 KB seguidos de w), cada
// warp 256 bytes de K por fila (4 vueltas, todas las cargas emitidas antes de los mma) y la grilla es de
// N / 32 = 3880 bloques: mas bytes en vuelo por hilo y la cola de la ultima ola es chica. Los tokens que
// no existen no cargan nada (selp a cero), en SK-56 cargaban la fila T-1.
//
// Punto flotante del contrato (por hilo: una pareja de salidas):
//   conversion   2 s32 -> fp32 y 1 cvt.rn.bf16x2
//   aritmetica   los 2 x 2 productos
//   movimiento   las cargas de sx (1) y de sw (2)
//
// PTX-FP sk56b_cabeza_i8: aritmetica=4 conversion=3 movimiento=3
// SASS-FP sk56b_cabeza_i8: aritmetica=4 conversion=3

#include <cuda_bf16.h>
#include <stdint.h>

#define NW 8           // warps por bloque, cada uno con K / NW
#define NT 4           // fragmentos de 8 filas de vocabulario: 32 filas por bloque
#define PAD 17         // ints por hilo en la memoria compartida (16 + 1, sin conflictos de banco)

__device__ __forceinline__ void mma_s8(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 cargar16(const int8_t* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

// Pesos de streaming (250 MB de lm_head): bypass L1 en sm_86 para no expulsar x/escalas (como SK-94).
__device__ __forceinline__ uint4 cargar16_na(const int8_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

extern "C" __global__ void __launch_bounds__(NW * 32, 2)
sk56b_cabeza_i8(const int8_t* __restrict__ x, const float* __restrict__ sx,
                const int8_t* __restrict__ w, const float* __restrict__ sw,
                __nv_bfloat16* __restrict__ y, int T, int N, int K, int ldy) {
    __shared__ int red[NW][32 * PAD];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int n0 = blockIdx.x * (8 * NT);
    const int t0 = blockIdx.y * 16;
    const int kw = K / NW;                  // bytes de K de este warp (multiplo de 64)
    const int kb = wp * kw + tig * 16;

    // Misma permutacion de K que SK-56 dentro de cada tramo de 64 bytes (la de x y la de w).
    bool va[2];
    const int8_t* pa[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int t = t0 + g + 8 * h;
        va[h] = t < T;
        pa[h] = x + (size_t)min(t, T - 1) * K + kb;
    }
    const int8_t* pb[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) pb[j] = w + (size_t)(n0 + j * 8 + g) * K + kb;

    int acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[j][r] = 0;

#ifndef UNROLL_K
#define UNROLL_K 4
#endif
#if UNROLL_K == 2
#pragma unroll 2
#else
#pragma unroll 4
#endif
    for (int k = 0; k < kw; k += 64) {
        uint4 a[2], b[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) b[j] = cargar16_na(pb[j] + k);
#pragma unroll
        for (int h = 0; h < 2; ++h) a[h] = va[h] ? cargar16(pa[h] + k) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            mma_s8(acc[j], a[0].x, a[1].x, a[0].y, a[1].y, b[j].x, b[j].y);
            mma_s8(acc[j], a[0].z, a[1].z, a[0].w, a[1].w, b[j].z, b[j].w);
        }
    }

    // Las 8 partes de K se suman en int32 (exacto, el orden no importa).
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) red[wp][lane * PAD + j * 4 + r] = acc[j][r];
    __syncthreads();

    // Hilo (wp, lane): fragmento j = wp / 2, mitad h = wp % 2 (token g + 8 h), vocabulario n0 + 8 j + 2 tig.
    const int j = wp >> 1, h = wp & 1;
    const int t = t0 + g + 8 * h;
    if (t >= T) return;
    int c0 = 0, c1 = 0;
#pragma unroll
    for (int q = 0; q < NW; ++q) {
        c0 += red[q][lane * PAD + j * 4 + 2 * h];
        c1 += red[q][lane * PAD + j * 4 + 2 * h + 1];
    }
    const int v = n0 + j * 8 + tig * 2;
    const float st = sx[t];
    const float f0 = __fmul_rn(__fmul_rn(__int2float_rn(c0), st), sw[v]);
    const float f1 = __fmul_rn(__fmul_rn(__int2float_rn(c1), st), sw[v + 1]);
    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)t * ldy + v) = __floats2bfloat162_rn(f0, f1);
}
