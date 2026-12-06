// SK-40bbf: copia de SK-40b (sk40b_hc_norma_at.cu) para el modelo servido en bf16. SK-40b queda
// como esta, para la ruta fp16.
//
//     g[s]  = 2 * sigmoide(iny[s] / 4)                    iny: los 4 logits de inject() de la lectura anterior
//     ho    = bf16(h + y * g[s])                          por stream s y canal c
//     xn    = bf16(ho * rs[s] * (1 + w))                  rs[s] = 1 / sqrt(media_c(ho^2) + eps)
//
// Reemplaza hc_combine_norm del fork (o grouped_gemma_rmsnorm si no hay nada pendiente: el
// lanzador pasa una fila de ceros con sy = 0 y si = 0, y h + 0 * 1 = h exacto salvo el signo de un
// cero). Misma organizacion, mismo orden de cuentas y mismas exp_det / rec_det / rsq_det que
// SK-40b (ver su cabecera); lo unico que cambia es el tipo de h, ho, xn, y, iny y w: bf16 en vez
// de fp16. bf16 -> fp32 es exacto (los 16 bits altos); fp32 -> bf16 redondea al par mas cercano.
// El kernel es bit a bit igual a su emulacion (tools/idiotsavant/qwen4_looped/sk40bbf_emu.py).
// Unica salvedad: FTZ.
//
// Peso de la norma: uno por elemento de la capa HC*H (hc_per_branch_norm, [8192]); el stream s usa
// w[s*2048 .. s*2048+2047]. El peso compartido [2048] que el fork tambien admite no es esta forma.
//
// Punto flotante del contrato: el de SK-40b menos las conversiones de entrada. bf16 -> fp32 es un
// corrimiento de 16 bits (entero en el PTX y en el SASS): salen de la cuenta las de y, iny, h, w y
// la relectura de ho, que en SK-40b son cvt (PTX) y HADD2.F32 (SASS). Quedan las fp32 -> bf16 de
// ho y de xn y las de exp_det. Cuenta: PTX cvt 72 = 32 de ho + 32 de xn + 8 de exp_det (180 de
// SK-40b menos 8 de y, 4 de iny, 32 de h, 32 de w y 32 de ho releido); SASS aritmetica 296 = 404 de
// SK-40b menos esos 108 HADD2.F32; SASS conversion 56 = 32 de ho + 16 F2FP de pares de xn + 8.
//
// PTX-FP sk40bbf_hc_norma_at: aritmetica=316 conversion=72 movimiento=25
// SASS-FP sk40bbf_hc_norma_at: aritmetica=296 conversion=56
#include <cuda_bf16.h>
#include <stdint.h>

// exp(t) con operaciones IEEE: t = k ln2 + r, 2^k por el polinomio de Taylor de grado 7 en r.
// Error relativo 7.6e-8 (medido en la emulacion). |t| <= 80: ni desborde ni subnormales.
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

// 1/d para d >= 1: semilla por resta de bits (error 5 %) y 3 pasos de Newton. Error relativo 6e-8.
__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.f), y);
    return y;
}

// 1/sqrt(x) para x > 0: semilla por resta de bits (error 3 %) y 3 pasos de Newton. Error 1.3e-7.
__device__ __forceinline__ float rsq_det(float x) {
    float y = __int_as_float(0x5F3759DF - (__float_as_int(x) >> 1));
    const float medio = __fmul_rn(x, 0.5f);
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmul_rn(y, __fmaf_rn(-__fmul_rn(medio, y), y, 1.5f));
    return y;
}

// h: residuo [T, 8192]; ho: residuo actualizado (puede ser h: cada hilo lee sus 32 valores antes de
// escribirlos, por eso van sin __restrict__); xn: [T, 8192]; y: salida pendiente, 2048 por fila con
// paso sy; iny: 4 logits por fila con paso si (pasos en elementos); w: peso de la norma [8192].
// Las filas de h, ho, xn, y y w alineadas a 16 bytes.
extern "C" __global__ void __launch_bounds__(256)
sk40bbf_hc_norma_at(const __nv_bfloat16* h, __nv_bfloat16* ho, __nv_bfloat16* __restrict__ xn,
                    const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ iny,
                    const __nv_bfloat16* __restrict__ w, int sy, int si, float eps)
{
    __shared__ float sm[4][8];
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;
    const size_t fila = (size_t)t * 8192;

    // 1. salida pendiente: 8 canales, comunes a los 4 streams
    const uint4 uy = *reinterpret_cast<const uint4*>(y + (size_t)t * (unsigned)sy + c0);
    const __nv_bfloat16* hy = reinterpret_cast<const __nv_bfloat16*>(&uy);
    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = __bfloat162float(hy[j]);

    float v[4][8], ss[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        // 2. compuerta de inyeccion del stream
        const float q = __fmul_rn(__bfloat162float(iny[(size_t)t * (unsigned)si + s]), 0.25f);
        const float r = rec_det(__fadd_rn(1.f, exp_det(-q)));
        const float g = __fadd_rn(r, r);
        // 3. residuo actualizado, redondeado a bf16
        const uint4 uh = *reinterpret_cast<const uint4*>(h + fila + s * 2048 + c0);
        const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&uh);
        uint4 un;
        __nv_bfloat16* hn = reinterpret_cast<__nv_bfloat16*>(&un);
        ss[s] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            hn[j] = __float2bfloat16_rn(__fmaf_rn(o[j], g, __bfloat162float(hh[j])));
            v[s][j] = __bfloat162float(hn[j]);
            // 4. suma de cuadrados del hilo
            ss[s] = __fmaf_rn(v[s][j], v[s][j], ss[s]);
        }
        *reinterpret_cast<uint4*>(ho + fila + s * 2048 + c0) = un;
    }

    // 4. reduccion en el warp y entre warps; todos los lanes escriben lo mismo (sin rama)
#pragma unroll
    for (int m = 16; m; m >>= 1)
#pragma unroll
        for (int s = 0; s < 4; ++s) ss[s] = __fadd_rn(ss[s], __shfl_xor_sync(0xffffffffu, ss[s], m));
#pragma unroll
    for (int s = 0; s < 4; ++s) sm[s][wp] = ss[s];
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 4; ++s) ss[s] = sm[s][lane & 7];
#pragma unroll
    for (int m = 4; m; m >>= 1)
#pragma unroll
        for (int s = 0; s < 4; ++s) ss[s] = __fadd_rn(ss[s], __shfl_xor_sync(0xffffffffu, ss[s], m));

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        // 5. norma del stream
        const float rs = rsq_det(__fadd_rn(__fmul_rn(ss[s], 1.f / 2048.f), eps));
        // 6. xn = ho * rs * (1 + w) = t + t * w
        const uint4 uw = *reinterpret_cast<const uint4*>(w + s * 2048 + c0);
        const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
        uint4 ux;
        __nv_bfloat16* hx = reinterpret_cast<__nv_bfloat16*>(&ux);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float tt = __fmul_rn(v[s][j], rs);
            hx[j] = __float2bfloat16_rn(__fmaf_rn(tt, __bfloat162float(hw[j]), tt));
        }
        *reinterpret_cast<uint4*>(xn + fila + s * 2048 + c0) = ux;
    }
}
