// LAB (experimento, no se sirve): SK-40bbf con bloques de mas que piden a la L2 los pesos que va a
// leer un kernel siguiente. Pregunta: si la lectura de la HC deja SM ociosos (con 1 fila SK-40bbf
// usa 4 bloques de 82 SM), ?alcanza con que esos SM pidan up (o down/inject) a la L2 para que el
// kernel que los lee los encuentre ahi? Se mide en tests/idiotsavant/test_hc_q4.py::test_prefetch_l2.
//
// La grilla es (T, 4 + P): los bloques y < 4 son SK-40bbf tal cual (mismas cuentas, mismo orden);
// los P bloques de mas recorren pf (n128 lineas de 128 bytes) con prefetch.global.L2 y terminan. El
// prefetch no devuelve nada: no hay cuentas ni dependencias, el bloque sale sin esperar.
//
// Lo que sigue es la cabecera de SK-40bbf.
//
// SK-40bbf: copia de SK-40b (sk40b_hc_norma_at.cu) para el modelo servido en bf16. SK-40b queda
// como esta, para la ruta fp16.
//
//     g[s]  = 2 * sigmoide(iny[s] / 4)                    iny: los 4 logits de inject() de la lectura anterior
//     ho    = bf16(h + y * g[s])                          por stream s y canal c
//     xn    = bf16(ho * rs[s] * (1 + w))                  rs[s] = 1 / sqrt(media_c(ho^2) + eps)
//
// Reemplaza hc_combine_norm del fork (o grouped_gemma_rmsnorm si no hay nada pendiente: el
// lanzador pasa una fila de ceros con sy = 0 y si = 0, y h + 0 * 1 = h exacto salvo el signo de un
// cero). Mismo orden de cuentas y mismas exp_det / rec_det / rsq_det que SK-40b (ver su cabecera);
// cambia el tipo de h, ho, xn, y, iny y w (bf16 en vez de fp16) y el reparto:
//
// Organizacion: grilla (filas de token, 4), un bloque por stream, 256 hilos; el hilo i lleva los
// canales 8i..8i+7 de SU stream (SK-40b: un bloque por fila con los 4 streams). La salida pendiente
// se lee 4 veces (una por bloque) en vez de una. La suma de cuadrados de un stream se reduce con
// el mismo arbol (mariposas xor en el warp, shared y xor entre los 8 warps), asi que cada valor
// sale con las mismas cuentas en el mismo orden. Medido en grafo CUDA con 1 fila: 3,1 us con un
// bloque por fila contra 2,0 us de hc_combine_norm; con un bloque por stream, 1,8 us
// (tests/idiotsavant/test_hc_q4.py). El kernel es bit a bit igual a su emulacion
// (tools/idiotsavant/qwen4_looped/sk40bbf_emu.py). Unica salvedad: FTZ.
//
// Peso de la norma: uno por elemento de la capa HC*H (hc_per_branch_norm, [8192]); el stream s usa
// w[s*2048 .. s*2048+2047]. El peso compartido [2048] que el fork tambien admite no es esta forma.
//
// Punto flotante del contrato: el de SK-40b dividido por stream y sin las conversiones de entrada.
// bf16 -> fp32 es un corrimiento de 16 bits (entero en el PTX y en el SASS): no hay cvt ni
// HADD2.F32 de y, iny, h, w ni de la relectura de ho. Por bloque: una compuerta (exp_det +
// rec_det), 8 fma de la inyeccion, 8 fma de cuadrados, las sumas de las reducciones, una rsq_det,
// 8 mul + 8 fma de xn. Conversiones: PTX 18 = 8 de ho + 8 de xn + 2 de exp_det; SASS 14 = 8 de ho
// + 4 F2FP de pares de xn + 2.
//
// PTX-FP lab_hc_l2_prefetch: aritmetica=79 conversion=18 movimiento=19
// SASS-FP lab_hc_l2_prefetch: aritmetica=74 conversion=14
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

// h: residuo [T, 8192]; ho: residuo actualizado (puede ser h: cada hilo lee sus 8 valores antes de
// escribirlos, por eso van sin __restrict__); xn: [T, 8192]; y: salida pendiente, 2048 por fila con
// paso sy; iny: 4 logits por fila con paso si (pasos en elementos); w: peso de la norma [8192].
// Las filas de h, ho, xn, y y w alineadas a 16 bytes.
extern "C" __global__ void __launch_bounds__(256)
lab_hc_l2_prefetch(const __nv_bfloat16* h, __nv_bfloat16* ho, __nv_bfloat16* __restrict__ xn,
                   const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ iny,
                   const __nv_bfloat16* __restrict__ w, int sy, int si, float eps,
                   const char* __restrict__ pf, int n128)
{
    if (blockIdx.y >= 4) {
        const unsigned paso = (gridDim.y - 4) * 256u * gridDim.x;
        for (unsigned i = ((blockIdx.y - 4) * gridDim.x + blockIdx.x) * 256u + threadIdx.x;
             i < (unsigned)n128; i += paso)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf + (size_t)i * 128));
        return;
    }
    __shared__ float sm[8];
    const unsigned t = blockIdx.x, s = blockIdx.y, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;
    const size_t fila = (size_t)t * 8192 + s * 2048;

    // 1. salida pendiente: 8 canales
    const uint4 uy = *reinterpret_cast<const uint4*>(y + (size_t)t * (unsigned)sy + c0);
    const __nv_bfloat16* hy = reinterpret_cast<const __nv_bfloat16*>(&uy);

    // 2. compuerta de inyeccion del stream
    const float q = __fmul_rn(__bfloat162float(iny[(size_t)t * (unsigned)si + s]), 0.25f);
    const float r = rec_det(__fadd_rn(1.f, exp_det(-q)));
    const float g = __fadd_rn(r, r);

    // 3. residuo actualizado, redondeado a bf16
    const uint4 uh = *reinterpret_cast<const uint4*>(h + fila + c0);
    const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&uh);
    uint4 un;
    __nv_bfloat16* hn = reinterpret_cast<__nv_bfloat16*>(&un);
    float v[8], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        hn[j] = __float2bfloat16_rn(__fmaf_rn(__bfloat162float(hy[j]), g, __bfloat162float(hh[j])));
        v[j] = __bfloat162float(hn[j]);
        // 4. suma de cuadrados del hilo
        ss = __fmaf_rn(v[j], v[j], ss);
    }
    *reinterpret_cast<uint4*>(ho + fila + c0) = un;

    // 4. reduccion en el warp y entre warps; todos los lanes escriben lo mismo (sin rama)
#pragma unroll
    for (int m = 16; m; m >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m));
    sm[wp] = ss;
    __syncthreads();
    ss = sm[lane & 7];
#pragma unroll
    for (int m = 4; m; m >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m));

    // 5. norma del stream
    const float rs = rsq_det(__fadd_rn(__fmul_rn(ss, 1.f / 2048.f), eps));
    // 6. xn = ho * rs * (1 + w) = t + t * w
    const uint4 uw = *reinterpret_cast<const uint4*>(w + s * 2048 + c0);
    const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
    uint4 ux;
    __nv_bfloat16* hx = reinterpret_cast<__nv_bfloat16*>(&ux);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float tt = __fmul_rn(v[j], rs);
        hx[j] = __float2bfloat16_rn(__fmaf_rn(tt, __bfloat162float(hw[j]), tt));
    }
    *reinterpret_cast<uint4*>(xn + fila + c0) = ux;
}
