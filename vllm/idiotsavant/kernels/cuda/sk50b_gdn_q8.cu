// SPDX-License-Identifier: Apache-2.0
//
// SK-50b: la pasada chica que deja sk50_gdn_decode. De la salida del GDN de Qwen4 ya con la norma con
// compuerta y la Hadamard por cabeza (y, fp32 [tokens][4096]) saca la entrada int8 de out_proj
// (Marlin W4A8) y su escala por token:
//
//     absmax = max(max_i |y_i|, 1e-10)
//     q_i    = redondeo al par de y_i * (127 * (1 / absmax))        int8, |q_i| <= 127
//     esc    = (absmax * (1/127)) * gscale                          q * esc aproxima y * gscale
//
// Es lo que hacia el final de SK-25 modo 0. No va dentro de sk50_gdn_decode porque el maximo es de
// las 32 cabezas V de la fila y alla cada bloque tiene dos.
//
// Grilla (tokens, 1), 256 hilos: el hilo i lleva los elementos 16 i .. 16 i + 15 de la fila (4 cargas
// de 16 bytes; quedan en registros para cuantizar). El maximo: 16 por hilo, mariposa en el warp,
// 8 parciales por shared y UNA barrera. Sin lazos ni saltos que dependan de los datos: una fila que
// no es de ningun pedido se cuantiza igual. Registros: 16 valores y poco mas (ver ptx_recursos.py).
//
// Numerica: |y| y los maximos son exactos; el reciproco es una cuenta propia (semilla por resta de
// bits y 4 pasos de Newton con fma, error relativo 6e-8 medido para absmax entre 1e-10 y 1e30) y los
// productos llevan redondeo IEEE al mas cercano: bit a bit igual a gdn_q8 de sk50_emu.py.
//
// Punto flotante del contrato (por clase del PTX):
//   aritmetica   |y| de los 16 valores y los maximos (15 del hilo, 5 de la mariposa, 7 de los
//                parciales y el piso 1e-10), el reciproco (8 fma), 127 * rec, los 16 productos y la
//                escala
//   conversion   fp32 -> entero con redondeo al par de los 16 valores
//   movimiento   constantes y cargas y guardas de fp32 (y, gscale, los parciales, esc)
// En el SASS los |y| se funden en los maximos (FMNMX con valor absoluto).
//
// PTX-FP sk50b_gdn_q8: aritmetica=71 conversion=16 movimiento=13
// SASS-FP sk50b_gdn_q8: aritmetica=55 conversion=16

#define D 4096                  // 32 cabezas V x 128

// 1/d para d > 0 normal: semilla por resta de bits (error 5 %) y 4 pasos de Newton.
__device__ __forceinline__ float rec_q8(float d) {
    float r = __int_as_float(0x7EF311C7 - __float_as_int(d));
    const float nd = __uint_as_float(__float_as_uint(d) ^ 0x80000000u);
#pragma unroll
    for (int i = 0; i < 4; ++i) r = __fmaf_rn(r, __fmaf_rn(nd, r, 1.f), r);
    return r;
}

__device__ __forceinline__ float max4(float4 x) {
    return fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
}

__device__ __forceinline__ unsigned a_q8(float4 x, float mult) {
    return ((unsigned)__float2int_rn(__fmul_rn(x.x, mult)) & 0xffu)
           | (((unsigned)__float2int_rn(__fmul_rn(x.y, mult)) & 0xffu) << 8)
           | (((unsigned)__float2int_rn(__fmul_rn(x.z, mult)) & 0xffu) << 16)
           | ((unsigned)__float2int_rn(__fmul_rn(x.w, mult)) << 24);
}

// y: [tokens][4096] fp32, filas alineadas a 16 bytes; gscale: [1]; q8: [tokens][4096]; esc: [tokens].
extern "C" __global__ void __launch_bounds__(256)
sk50b_gdn_q8(const float* __restrict__ y, const float* __restrict__ gscale,
             signed char* __restrict__ q8, float* __restrict__ esc)
{
    __shared__ __align__(16) float pm[8];
    const unsigned tid = threadIdx.x, w = tid >> 5, l = tid & 31u;
    const size_t fila = blockIdx.x;
    const float4* const p = reinterpret_cast<const float4*>(y + fila * D + 16u * tid);
    const float4 x0 = __ldg(p), x1 = __ldg(p + 1), x2 = __ldg(p + 2), x3 = __ldg(p + 3);
    float m = fmaxf(fmaxf(max4(x0), max4(x1)), fmaxf(max4(x2), max4(x3)));
#pragma unroll
    for (int k = 16; k >= 1; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    if (l == 0u) pm[w] = m;
    __syncthreads();
    const float4 a = *reinterpret_cast<const float4*>(&pm[0]);
    const float4 b = *reinterpret_cast<const float4*>(&pm[4]);
    const float am = fmaxf(fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w))),
                           1e-10f);
    const float mult = __fmul_rn(127.f, rec_q8(am));
    *reinterpret_cast<uint4*>(q8 + fila * D + 16u * tid) =
        make_uint4(a_q8(x0, mult), a_q8(x1, mult), a_q8(x2, mult), a_q8(x3, mult));
    if (tid == 0u) esc[fila] = __fmul_rn(__fmul_rn(am, 0.007874015748031496f), __ldg(gscale));
}
