// SPDX-License-Identifier: Apache-2.0
//
// SK-105: convolucion agrupada del borrador DFlash2 (_grouped_conv de qwen3_dflash2.py)
// en UN solo lanzamiento CUDA (reemplaza ~6 ops PyTorch x 20 llamadas/paso = ~345 us -> ~45 us).
// Soporta bf16 (Qwen4-35B) y fp16 (Qwen3.8-27B), cualquier taps >= 1 y delta con stride
// arbitrario en dim 0/1 (evita .contiguous() en prepare/finish).
//
// FORMA:
//   h:     [T, H] bf16 o fp16 contiguo (H multiplo de 8, group_size multiplo de 8)
//   delta: [T, taps, G] mismo dtype, contiguo en dim 2, strides (d_s0, d_s1, 1)
//   base:  [taps, H] mismo dtype contiguo
//   out:   [T, H] mismo dtype contiguo
//   grid:  (T, (H / 8 + 255) / 256), block: (256, 1)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

template <typename T2, typename T1>
__device__ __forceinline__ T2 splat2(T1 v);

template <>
__device__ __forceinline__ __nv_bfloat162 splat2<__nv_bfloat162, __nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162bfloat162(v);
}

template <>
__device__ __forceinline__ __half2 splat2<__half2, __half>(__half v) {
    return __half2half2(v);
}

// PyTorch fp16 add/mul opera en fp32 y redondea a fp16; en bf16 usa __hadd2/__hmul2 nativos.
__device__ __forceinline__ __nv_bfloat162 add_exact(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __hadd2(a, b);
}
__device__ __forceinline__ __nv_bfloat162 mul_exact(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __hmul2(a, b);
}
__device__ __forceinline__ __half2 add_exact(__half2 a, __half2 b) {
    float2 fa = __half22float2(a), fb = __half22float2(b);
    return __floats2half2_rn(__fadd_rn(fa.x, fb.x), __fadd_rn(fa.y, fb.y));
}
__device__ __forceinline__ __half2 mul_exact(__half2 a, __half2 b) {
    float2 fa = __half22float2(a), fb = __half22float2(b);
    return __floats2half2_rn(__fmul_rn(fa.x, fb.x), __fmul_rn(fa.y, fb.y));
}

template <typename T1, typename T2>
__device__ __forceinline__ void conv_impl(
    const T1* __restrict__ h,
    const T1* __restrict__ delta,
    const T1* __restrict__ base,
    T1* __restrict__ out,
    int T,
    int H,
    int block_size,
    int group_size,
    int taps,
    int d_s0,
    int d_s1)
{
    const int t = blockIdx.x;
    const int c8 = blockIdx.y * blockDim.x + threadIdx.x;
    const int col = c8 * 8;
    if (t >= T || col >= H) return;

    const int g = (group_size == 16) ? (col >> 4) : (col / group_size);
    const int pos = (block_size == 8)
                        ? (t & 7)
                        : (((block_size & (block_size - 1)) == 0)
                               ? (t & (block_size - 1))
                               : (t % block_size));

    const uint4 vh0 = __ldg(reinterpret_cast<const uint4*>(h + (size_t)t * H + col));
    const uint4 vb0 = __ldg(reinterpret_cast<const uint4*>(base + col));
    const T2 vd0 = splat2<T2, T1>(__ldg(delta + (size_t)t * d_s0 + g));

    const T2* ph0 = reinterpret_cast<const T2*>(&vh0);
    const T2* pb0 = reinterpret_cast<const T2*>(&vb0);
    uint4 vo;
    T2* po = reinterpret_cast<T2*>(&vo);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        po[i] = mul_exact(add_exact(pb0[i], vd0), ph0[i]);
    }

    for (int tap = 1; tap < taps; ++tap) {
        if (pos >= tap) {
            const uint4 vht = __ldg(reinterpret_cast<const uint4*>(h + (size_t)(t - tap) * H + col));
            const uint4 vbt = __ldg(reinterpret_cast<const uint4*>(base + (size_t)tap * H + col));
            const T2 vdt = splat2<T2, T1>(__ldg(delta + (size_t)t * d_s0 + (size_t)tap * d_s1 + g));
            const T2* pht = reinterpret_cast<const T2*>(&vht);
            const T2* pbt = reinterpret_cast<const T2*>(&vbt);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                po[i] = add_exact(po[i], mul_exact(add_exact(pbt[i], vdt), pht[i]));
            }
        }
    }

    *reinterpret_cast<uint4*>(out + (size_t)t * H + col) = vo;
}

extern "C" __global__ void __launch_bounds__(256)
sk105_dflash_conv_bf16(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int block_size, int group_size, int taps, int d_s0, int d_s1)
{
    conv_impl<__nv_bfloat16, __nv_bfloat162>(
        h, delta, base, out, T, H, block_size, group_size, taps, d_s0, d_s1);
}

extern "C" __global__ void __launch_bounds__(256)
sk105_dflash_conv_fp16(
    const __half* __restrict__ h,
    const __half* __restrict__ delta,
    const __half* __restrict__ base,
    __half* __restrict__ out,
    int T, int H, int block_size, int group_size, int taps, int d_s0, int d_s1)
{
    conv_impl<__half, __half2>(
        h, delta, base, out, T, H, block_size, group_size, taps, d_s0, d_s1);
}
