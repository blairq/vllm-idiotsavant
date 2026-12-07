// SK-52bf: lectura de la HC de Qwen4, norma + GEMV down/inject en UN kernel. Reemplaza SK-40bbf +
// el GEMM de cuBLAS (split-K 32 + splitKreduce): de 3 lanzamientos a 1. La compuerta sigue en
// SK-41bfm. Copia y particion de SK-40bbf (sk40bbf_hc_norma_at.cu), que queda como esta.
//
//     g[s]  = 2 * sigmoide(iny[s] / 4)
//     ho    = bf16(h + y * g[s])                          por stream s y canal c   (como SK-40bbf)
//     xn    = bf16(ho * rs[s] * (1 + w))                  rs[s] = 1 / sqrt(media_c(ho^2) + eps)
//     z[c]  = bf16(sum_k wd[c][k] * xn[k])                c = 0..259: 256 de down y 4 de inject
//
// Por que: en el modelo cada capa tiene sus pesos down/inject (272 x 8192 bf16, 4,4 MB) fuera de
// la L2. cuBLAS los lee en 10,9 us en frio (test_hc_q4.py::test_prefetch_l2, "solo GEMM down"),
// con 32 particiones de K y un segundo kernel que las suma.
//
// Organizacion: grilla (65), 256 hilos, un bloque por SM; el bloque b lleva las columnas 4b..4b+3
// de z con K entero, asi no hay suma entre bloques. Cada bloque rehace la norma de la fila (h, y y w vienen
// de la L2: 36 KB por fila, contra 64 KB de pesos propios que vienen de la DRAM) con la
// organizacion de SK-40b (un bloque por fila, los 4 streams): el hilo i lleva los canales
// 8i..8i+7 de cada stream. Asi ho y xn salen bit a bit iguales a SK-40bbf (mismas cuentas, mismo
// arbol de sumas) y el hilo ya tiene, en registros, las 32 xn de su trozo de K.
//   1. Todas las cargas primero: los 16 uint4 de pesos del hilo (4 columnas x 4 streams x 8 k), los
//      4 uint4 de w (peso de la norma) y, de la primera fila, h, y e iny.
//   2. La norma corre mientras llegan los pesos.
//   3. GEMV: por columna, cadena de 32 fma del hilo (s = 0..3, j = 0..7), mariposas xor en el
//      warp y arbol xor entre los 8 warps por shared, como la suma de cuadrados de la norma.
//   4. Los hilos 0..3 escriben las 4 columnas de z en bf16. El bloque 0 escribe ho y xn.
// Las filas de token van en un bucle: los pesos quedan en registros para todas.
//
// Numerica: como SK-40bbf; z acumula en fp32 y se redondea a bf16 (cuBLAS tambien acumula en fp32
// y escribe bf16, con otro orden de sumas: no se espera el mismo bit; test_sk52bf.py mide el error
// de los dos contra la cuenta en double). Bit a bit igual a su emulacion
// (tools/idiotsavant/qwen4_looped/sk52bf_emu.py). Unica salvedad: FTZ.
//
// Punto flotante del contrato: medido con ptx_sin_fp.py (cuenta estatica del PTX y del SASS). Por
// fila: la norma de SK-40b en bf16 (compuertas con exp_det + rec_det, 32 fma del residuo, 32 de
// cuadrados, arboles de suma, 4 rsq_det, 32 mul + 32 fma de xn), la GEMV (4 columnas x 32 fma) con
// sus arboles (4 x (5 + 3) sumas), y la conversion de salida de z. nvcc repite parte del cuerpo
// de la norma (56 fma de residuo y 56 de xn en vez de 32, 7 exp_det en vez de 4: --detalle) al
// partir el bucle de filas por la escritura condicional de ho y xn del bloque 0; es la cuenta
// estatica, no lo que corre. Conversiones: 113 cvt.rn.bf16.f32 (ho, xn y z) + 14 de exp_det.
// Comparacion: la seleccion de la columna que escribe cada hilo 0..3.
//
// PTX-FP sk52bf_hc_norma_down: aritmetica=689 conversion=127 comparacion=1 movimiento=38
// SASS-FP sk52bf_hc_norma_down: aritmetica=655 conversion=127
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


// h: residuo [T, 8192]; ho, xn: [T, 8192]; y: salida pendiente, 2048 por fila con paso sy; iny: 4
// logits por fila con paso si (pasos en elementos; sy = si = 0 con una fila de ceros si no hay
// nada pendiente); w: peso de la norma [8192]; wd: pesos down/inject [>= 260, 8192]; z: [T, sz],
// se escriben las columnas 0..259. Filas de h, ho, xn, y, w y wd alineadas a 16 bytes.
extern "C" __global__ void __launch_bounds__(256)
sk52bf_hc_norma_down(const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ ho,
                     __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ y,
                     const __nv_bfloat16* __restrict__ iny, const __nv_bfloat16* __restrict__ w,
                     const __nv_bfloat16* __restrict__ wd, __nv_bfloat16* __restrict__ z,
                     int sy, int si, int sz, float eps, int T)
{
    __shared__ float sm[4][8];
    __shared__ float sd[4][8];
    const unsigned lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;
    const unsigned col = blockIdx.x * 4;

    // 1. pesos del hilo: columna col + q, k = s * 2048 + c0 .. + 7
    uint4 uwd[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int s = 0; s < 4; ++s)
            uwd[q][s] = *reinterpret_cast<const uint4*>(wd + (size_t)(col + q) * 8192 + s * 2048 + c0);

#pragma unroll 1
    for (unsigned t = 0; t < (unsigned)T; ++t) {
        const size_t fila = (size_t)t * 8192;
        // 2. norma de la fila, como SK-40b: salida pendiente, compuertas, residuo, suma de cuadrados
        const uint4 uy = *reinterpret_cast<const uint4*>(y + (size_t)t * (unsigned)sy + c0);
        const __nv_bfloat16* hy = reinterpret_cast<const __nv_bfloat16*>(&uy);
        uint4 uh[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) uh[s] = *reinterpret_cast<const uint4*>(h + fila + s * 2048 + c0);
        uint4 uw[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) uw[s] = *reinterpret_cast<const uint4*>(w + s * 2048 + c0);
        float v[4][8], ss[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float q = __fmul_rn(__bfloat162float(iny[(size_t)t * (unsigned)si + s]), 0.25f);
            const float r = rec_det(__fadd_rn(1.f, exp_det(-q)));
            const float g = __fadd_rn(r, r);
            const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&uh[s]);
            uint4 un;
            __nv_bfloat16* hn = reinterpret_cast<__nv_bfloat16*>(&un);
            ss[s] = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                hn[j] = __float2bfloat16_rn(__fmaf_rn(__bfloat162float(hy[j]), g, __bfloat162float(hh[j])));
                v[s][j] = __bfloat162float(hn[j]);
                ss[s] = __fmaf_rn(v[s][j], v[s][j], ss[s]);
            }
            if (blockIdx.x == 0) *reinterpret_cast<uint4*>(ho + fila + s * 2048 + c0) = un;
        }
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

        // xn del trozo del hilo, redondeada a bf16 como la lee cuBLAS
        float (&x)[4][8] = v;   // xn reemplaza a ho en los mismos registros
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float rs = rsq_det(__fadd_rn(__fmul_rn(ss[s], 1.f / 2048.f), eps));
            const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw[s]);
            uint4 ux;
            __nv_bfloat16* hx = reinterpret_cast<__nv_bfloat16*>(&ux);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float tt = __fmul_rn(v[s][j], rs);
                hx[j] = __float2bfloat16_rn(__fmaf_rn(tt, __bfloat162float(hw[j]), tt));
                x[s][j] = __bfloat162float(hx[j]);
            }
            if (blockIdx.x == 0) *reinterpret_cast<uint4*>(xn + fila + s * 2048 + c0) = ux;
        }

        // 3. GEMV de las 4 columnas del bloque
        float d[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const __nv_bfloat16* hd = reinterpret_cast<const __nv_bfloat16*>(&uwd[q][s]);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc = __fmaf_rn(__bfloat162float(hd[j]), x[s][j], acc);
            }
            d[q] = acc;
        }
#pragma unroll
        for (int m = 16; m; m >>= 1)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[q] = __fadd_rn(d[q], __shfl_xor_sync(0xffffffffu, d[q], m));
#pragma unroll
        for (int q = 0; q < 4; ++q) sd[q][wp] = d[q];
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) d[q] = sd[q][lane & 7];
#pragma unroll
        for (int m = 4; m; m >>= 1)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[q] = __fadd_rn(d[q], __shfl_xor_sync(0xffffffffu, d[q], m));

        // 4. z en bf16
        const float dz = threadIdx.x == 0 ? d[0] : threadIdx.x == 1 ? d[1] : threadIdx.x == 2 ? d[2] : d[3];
        if (threadIdx.x < 4) z[(size_t)t * (unsigned)sz + col + threadIdx.x] = __float2bfloat16_rn(dz);
    }
}
