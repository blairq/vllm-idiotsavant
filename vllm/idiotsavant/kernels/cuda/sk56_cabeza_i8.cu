// SK-56: el lm_head del Qwen4 en int8 x int8 (W8A8) con acumulador entero (VLLM_Q4_LM_HEAD_INT8,
// vllm/idiotsavant/lm_head_int8_q4.py). Kernel nuevo: no sale de ninguno del 27B.
//
//     y[t, v] = bf16( (fp32(acc[t, v]) * sx[t]) * sw[v] ),   acc = sum_k x[t, k] * w[v, k]  (int32)
//
//   x   int8 [T, K]  la entrada ya rotada (H2048 con signos) y en int8 por token (SK-42bf)
//   sx  fp32 [T]     su escala por token (la de SK-42bf, max|y| / 127)
//   w   int8 [N, K]  las filas de vocabulario de esta placa (lm_head_int8rg: W R, GPTQ)
//   sw  fp32 [N]     la escala de cada fila (absmax / 127 sobre W R)
//   y   bf16 [T, N]  con paso de fila ldy
//
// El producto es ENTERO (mma.sync m16n8k32 s8 x s8 -> s32, exacto: |acc| <= 127^2 K < 2^31). Lo
// unico flotante es el epilogo de cada salida: la conversion del acumulador, dos productos con
// redondeo al par (sin fma: la emulacion de CPU hace los mismos dos productos) y la conversion a
// bf16 al par.
//
// La K se recorre de a 64 bytes y cada hilo carga 16 bytes seguidos de una fila (uint4): los 64
// bytes de un tramo van a dos mma de k = 32 con una permutacion de K que es la MISMA para x y para
// w (el byte tig*16 + i va a la k virtual tig*4 + i del primer mma si i < 4, a 16 + tig*4 + i - 4 si
// 4 <= i < 8, y lo mismo con 8..15 en el segundo): la suma entera no cambia y no hace falta
// reempaquetar los pesos, que quedan como en el archivo [N, K].
//
// Organizacion: bloque de NW warps, cada warp NT fragmentos de 8 filas de vocabulario (8 NT filas)
// por MT fragmentos de 16 tokens. blockIdx.x recorre los tokens (el mas rapido: los bloques vecinos
// comparten las filas de w en L2), blockIdx.y las filas de vocabulario. Los tokens que no existen
// (T no multiplo de 16 MT) cargan la fila T-1 y la multiplican por cero (selp por indice); no se
// escriben. N tiene que ser multiplo de 8 NT y K de 64 (lo comprueba el host).
//
// Dos entradas: m1 (MT=1, 16 tokens; decode y pocas filas) y m2 (MT=2, 32 tokens; muchas filas).
//
// Punto flotante del contrato (por entrada; NT * MT * 4 salidas por hilo, desenrolladas):
//   conversion   el acumulador s32 -> fp32 (una por salida) y fp32 -> bf16 (de a pares: cvt.rn.bf16x2)
//   aritmetica   los dos productos de cada salida
//   movimiento   las cargas de sx y de sw
//
// PTX-FP sk56_cabeza_i8_m1: aritmetica=32 conversion=24 movimiento=10
// PTX-FP sk56_cabeza_i8_m2: aritmetica=64 conversion=48 movimiento=12
// SASS-FP sk56_cabeza_i8_m1: aritmetica=32 conversion=24
// SASS-FP sk56_cabeza_i8_m2: aritmetica=64 conversion=48

#include <cuda_bf16.h>
#include <stdint.h>

#ifndef NW
#define NW 4
#endif
#ifndef NT
#define NT 4
#endif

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

template <int MT>
__device__ __forceinline__ void cuerpo(const int8_t* __restrict__ x, const float* __restrict__ sx,
                                       const int8_t* __restrict__ w, const float* __restrict__ sw,
                                       __nv_bfloat16* __restrict__ y, int T, int N, int K, int ldy) {
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = blockIdx.x * (16 * MT);
    const int n0 = (blockIdx.y * NW + wp) * (8 * NT);
    if (n0 >= N) return;  // el warp entero: N es multiplo de 8 NT

    const int8_t* pa[MT][2];
    unsigned ma[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = t0 + m * 16 + g + 8 * h;
            ma[m][h] = t < T ? 0xffffffffu : 0u;
            pa[m][h] = x + (size_t)min(t, T - 1) * K + tig * 16;
        }
    const int8_t* pb[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) pb[j] = w + (size_t)(n0 + j * 8 + g) * K + tig * 16;

    int acc[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[m][j][r] = 0;

#pragma unroll 2
    for (int k = 0; k < K; k += 64) {
        uint4 a[MT][2], b[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) b[j] = cargar16(pb[j] + k);
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 v = cargar16(pa[m][h] + k);
                const unsigned mk = ma[m][h];
                a[m][h] = make_uint4(v.x & mk, v.y & mk, v.z & mk, v.w & mk);
            }
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                mma_s8(acc[m][j], a[m][0].x, a[m][1].x, a[m][0].y, a[m][1].y, b[j].x, b[j].y);
                mma_s8(acc[m][j], a[m][0].z, a[m][1].z, a[m][0].w, a[m][1].w, b[j].z, b[j].w);
            }
    }

    // Epilogo: c0, c1 en el token g, c2, c3 en g + 8; vocabulario n0 + 8 j + 2 tig (+1).
    float sv[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int v = n0 + j * 8 + tig * 2;
        sv[j][0] = sw[v];
        sv[j][1] = sw[v + 1];
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = t0 + m * 16 + g + 8 * h;
            if (t >= T) continue;
            const float st = sx[t];
            __nv_bfloat16* fila = y + (size_t)t * ldy;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int v = n0 + j * 8 + tig * 2;
                const float f0 = __fmul_rn(__fmul_rn(__int2float_rn(acc[m][j][2 * h]), st), sv[j][0]);
                const float f1 =
                    __fmul_rn(__fmul_rn(__int2float_rn(acc[m][j][2 * h + 1]), st), sv[j][1]);
                *reinterpret_cast<__nv_bfloat162*>(fila + v) = __floats2bfloat162_rn(f0, f1);
            }
        }
}

extern "C" __global__ void __launch_bounds__(NW * 32)
sk56_cabeza_i8_m1(const int8_t* __restrict__ x, const float* __restrict__ sx,
                  const int8_t* __restrict__ w, const float* __restrict__ sw,
                  __nv_bfloat16* __restrict__ y, int T, int N, int K, int ldy) {
    cuerpo<1>(x, sx, w, sw, y, T, N, K, ldy);
}

extern "C" __global__ void __launch_bounds__(NW * 32)
sk56_cabeza_i8_m2(const int8_t* __restrict__ x, const float* __restrict__ sx,
                  const int8_t* __restrict__ w, const float* __restrict__ sw,
                  __nv_bfloat16* __restrict__ y, int T, int N, int K, int ldy) {
    cuerpo<2>(x, sx, w, sw, y, T, N, K, ldy);
}
