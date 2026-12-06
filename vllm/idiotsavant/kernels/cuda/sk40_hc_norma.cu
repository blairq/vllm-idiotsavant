// SK-40: lectura de la hyper-connection de Qwen4, primera parte, forma MoE, en UN kernel.
//
// Reemplaza moe_sum + hc_combine_norm. La salida del MoE queda pendiente hasta la lectura siguiente
// (la de la atencion de la capa que sigue, o el mezclador final); aca se suma, se aplica al residuo
// y se calcula la norma por stream de la subcapa que lee:
//
//     o     = sum_e p[e] * y[e]                           8 expertos ruteados + el compartido
//     g[s]  = 2 * sigmoide(iny[s] / 4)                    iny: los 4 logits de inject() de la lectura anterior
//     ho    = fp16(h + o * g[s])                          por stream s y canal c
//     xn    = fp16(ho * rs[s] * (1 + w))                  rs[s] = 1 / sqrt(media_c(ho^2) + eps)
//
// La suma ponderada se hace en fp32 sobre las 9 filas fp16 que deja el Marlin de down_proj, sin
// pasar por un intermedio fp16 como moe_sum. Interfaz que supone: y [T, 9, 2048] con el experto
// compartido en la fila 8 (fundido como experto extra) y p [T, 9] fp32 con los 8 pesos del router
// y la sigmoide de la compuerta del compartido (los escribe sk43_router). Si Marlin ya multiplico
// por el peso, el lanzador pasa unos. La salida de la atencion o del GDN (una fila) es otra forma:
// va por SK-40b.
//
// Organizacion: un bloque por fila de token, 256 hilos. El hilo i lleva los canales 8i..8i+7 de los
// 4 streams (32 valores del residuo en registros): la suma de expertos se hace una vez y sirve a
// los 4 streams. La suma de cuadrados de cada stream se reduce en el warp (mariposas xor) y entre
// los 8 warps (shared + una barrera); los 4 streams van en la misma ronda.
//
// Numerica: residuo, y, iny, w y xn en fp16; p y todo intermedio en fp32. La norma se calcula sobre
// ho ya redondeado a fp16: da lo mismo que escribir el residuo y leerlo despues. Cada operacion
// flotante es un intrinseco con redondeo IEEE al mas cercano (__fmaf_rn, __fmul_rn, __fadd_rn:
// fma.rn, mul.rn, add.rn en el PTX; ptxas no funde ni reordena las que llevan .rn). La exponencial,
// el reciproco y la raiz inversa son cuentas propias hechas con esas tres (exp_det, rec_det,
// rsq_det): nada de __expf, rsqrtf ni division, que en el SASS son MUFU con una tabla que no se
// puede reproducir fuera de la placa, o una rutina con camino lento. Asi el kernel es bit a bit
// igual a su emulacion en numpy (tools/idiotsavant/qwen4_looped/sk40_emu.py) y el SASS no tiene
// saltos. Unica salvedad: FTZ (un intermedio fp32 subnormal va a 0).
//
// Punto flotante del contrato (por clase del PTX):
//   aritmetica   72 fma de la suma de expertos, las 4 compuertas (exp_det + rec_det), 32 fma de la
//                inyeccion, 32 fma de los cuadrados, las sumas de las dos reducciones, las 4
//                normas (rsq_det), 32 mul + 32 fma de xn
//   conversion   fp16 -> fp32 de y, iny, h, w y de ho releido; fp32 -> fp16 de ho y xn; el
//                redondeo y el entero de k en exp_det
//   movimiento   constantes, eps, los 9 pesos p, y la suma de cuadrados que pasa por shared
// En el SASS cada conversion fp16 -> fp32 es un HADD2.F32 (cuenta como aritmetica) y las
// fp32 -> fp16 son F2FP: una por valor de ho (se relee) y una por par de xn.
//
// PTX-FP sk40_hc_norma: aritmetica=388 conversion=244 movimiento=34
// SASS-FP sk40_hc_norma: aritmetica=540 conversion=56
#include <cuda_fp16.h>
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
// escribirlos, por eso van sin __restrict__); xn: [T, 8192]; y: [T, 9, 2048]; p: [T, 9] fp32;
// iny: 4 logits por fila con paso si (en elementos); w: peso de la norma [8192].
// Las filas de h, ho, xn, y y w alineadas a 16 bytes.
extern "C" __global__ void __launch_bounds__(256)
sk40_hc_norma(const __half* h, __half* ho, __half* __restrict__ xn,
              const __half* __restrict__ y, const float* __restrict__ p,
              const __half* __restrict__ iny, const __half* __restrict__ w, int si, float eps)
{
    __shared__ float sm[4][8];
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;
    const size_t fila = (size_t)t * 8192;

    // 1. suma ponderada de los 9 expertos: 8 canales, comunes a los 4 streams
    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = 0.f;
#pragma unroll
    for (int e = 0; e < 9; ++e) {
        const uint4 uy = *reinterpret_cast<const uint4*>(y + ((size_t)t * 9 + e) * 2048 + c0);
        const __half* hy = reinterpret_cast<const __half*>(&uy);
        const float pe = p[(size_t)t * 9 + e];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = __fmaf_rn(pe, __half2float(hy[j]), o[j]);
    }

    float v[4][8], ss[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        // 2. compuerta de inyeccion del stream
        const float q = __fmul_rn(__half2float(iny[(size_t)t * (unsigned)si + s]), 0.25f);
        const float r = rec_det(__fadd_rn(1.f, exp_det(-q)));
        const float g = __fadd_rn(r, r);
        // 3. residuo actualizado, redondeado a fp16
        const uint4 uh = *reinterpret_cast<const uint4*>(h + fila + s * 2048 + c0);
        const __half* hh = reinterpret_cast<const __half*>(&uh);
        uint4 un;
        __half* hn = reinterpret_cast<__half*>(&un);
        ss[s] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            hn[j] = __float2half_rn(__fmaf_rn(o[j], g, __half2float(hh[j])));
            v[s][j] = __half2float(hn[j]);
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
        const __half* hw = reinterpret_cast<const __half*>(&uw);
        uint4 ux;
        __half* hx = reinterpret_cast<__half*>(&ux);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float tt = __fmul_rn(v[s][j], rs);
            hx[j] = __float2half_rn(__fmaf_rn(tt, __half2float(hw[j]), tt));
        }
        *reinterpret_cast<uint4*>(xn + fila + s * 2048 + c0) = ux;
    }
}
