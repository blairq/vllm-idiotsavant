// SK-41: lectura de la hyper-connection de Qwen4, segunda parte, en UN kernel: de z = down(xn) saca
// la entrada de la subcapa.
//
//     a       = silu(z / 4)                               [256]            prologo
//     comp    = sigmoide(up @ a)                          [4 streams, 2048] GEMV 8192 x 256
//     entrada = fp16(promedio_streams(comp * xn))         [2048]           epilogo
//
// Reemplaza hc_silu + el GEMM de up + hc_gate_mix. La GEMV se reparte por CANAL, no por fila de up:
// el warp que lleva el canal c hace las filas c, 2048 + c, 4096 + c y 6144 + c, asi tiene las 4
// compuertas del canal y el promedio sale en su epilogo, sin reduccion entre bloques.
//
// Organizacion: grilla (filas de token, 16), 4 warps por bloque, 32 canales por warp. Cada bloque
// lee 256 KB de up y los 16 bloques de una fila se reparten en 16 SM con sus 4 planificadores
// ocupados. Dentro del warp la fila de up se reparte por k: el lane l lleva k = 8l..8l+7, asi una
// sola carga de 16 bytes por lane trae la fila entera (512 bytes contiguos) y las 8 activaciones
// del lane viven en registros: sin shared y sin barreras. Los 32 parciales se suman con mariposas
// xor y el lane j se queda con el total del canal j del warp.
// Una fila de token por bloque: con T filas, up se lee T veces (se espera que T - 1 salgan de L2).
// Si el perfil dice otra cosa, la forma con varias filas por bloque es otro kernel.
//
// Numerica: z, up, xn y entrada en fp16; las activaciones, los acumuladores, la compuerta y el
// promedio en fp32 (a no pasa por fp16 entre el SiLU y la GEMV). Cada operacion flotante es un
// intrinseco con redondeo IEEE al mas cercano (__fmaf_rn, __fmul_rn, __fadd_rn: fma.rn, mul.rn,
// add.rn en el PTX; ptxas no funde ni reordena las que llevan .rn), y la exponencial y el reciproco
// son cuentas propias hechas con esas tres (exp_det, rec_det): nada de __expf ni division. La GEMV
// va con fma escalar y no con mma: el orden y el redondeo de la suma dentro de una HMMA no estan
// especificados, y con 9 a 36 filas por paso el costo son los 4 MB de up, no las cuentas. Asi el
// kernel es bit a bit igual a su emulacion en numpy (tools/idiotsavant/qwen4_looped/sk41_emu.py)
// y el SASS no tiene mas salto que el del bucle de canales. Unica salvedad: FTZ.
//
// Punto flotante del contrato (por clase del PTX; el bucle de 32 canales cuenta una vez por stream):
//   aritmetica   8 SiLU del prologo (exp_det + rec_det), por stream 8 fma de la GEMV y 5 sumas de
//                la reduccion, 4 sigmoides del epilogo, 4 fma del promedio y el 1/4
//   conversion   fp16 -> fp32 de z, de up (8 por stream) y de xn; fp32 -> fp16 de entrada; el
//                redondeo y el entero de k en exp_det
//   comparacion  el select con que el lane j se queda con el total del canal j (uno por stream)
//   movimiento   constantes
// En el SASS cada conversion fp16 -> fp32 es un HADD2.F32 (cuenta como aritmetica).
//
// PTX-FP sk41_hc_compuerta: aritmetica=337 conversion=69 comparacion=4 movimiento=35
// SASS-FP sk41_hc_compuerta: aritmetica=357 conversion=25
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

// z: salida del GEMM down+inject, se usan las primeras 256 columnas de cada fila, paso sz (en
// elementos, multiplo de 8); xn: [T, 8192]; up: [8192, 256]; ent: [T, 2048].
// Las filas de z y de up alineadas a 16 bytes.
extern "C" __global__ void __launch_bounds__(128)
sk41_hc_compuerta(const __half* __restrict__ z, const __half* __restrict__ xn,
                  const __half* __restrict__ up, __half* __restrict__ ent, int sz)
{
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31;
    const unsigned c0 = (blockIdx.y * 4 + (threadIdx.x >> 5)) * 32;

    // 1. prologo: las 8 activaciones del lane
    const uint4 uz = *reinterpret_cast<const uint4*>(z + (size_t)t * (unsigned)sz + lane * 8);
    const __half* hz = reinterpret_cast<const __half*>(&uz);
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = __fmul_rn(__half2float(hz[i]), 0.25f);
        a[i] = __fmul_rn(q, rec_det(__fadd_rn(1.f, exp_det(-q))));
    }

    // 2. GEMV: 4 streams x 32 canales; el lane j guarda el logit del canal c0 + j
    float g[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const __half* fila = up + ((size_t)(s * 2048 + c0) * 256 + lane * 8);
        float gs = 0.f;
#pragma unroll 1
        for (unsigned j = 0; j < 32; ++j) {
            const uint4 uw = *reinterpret_cast<const uint4*>(fila + (size_t)j * 256);
            const __half* hw = reinterpret_cast<const __half*>(&uw);
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = __fmaf_rn(__half2float(hw[i]), a[i], acc);
#pragma unroll
            for (int m = 16; m; m >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, m));
            gs = lane == j ? acc : gs;
        }
        g[s] = gs;
    }

    // 3-5. epilogo: compuerta, promedio de los 4 streams y fp16
    const size_t col = (size_t)t * 8192 + c0 + lane;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float comp = rec_det(__fadd_rn(1.f, exp_det(-g[s])));
        m = __fmaf_rn(comp, __half2float(xn[col + s * 2048]), m);
    }
    ent[(size_t)t * 2048 + c0 + lane] = __float2half_rn(__fmul_rn(m, 0.25f));
}
