// SK-41bf: copia de SK-41 (sk41_hc_compuerta.cu) para el modelo servido en bf16. SK-41 queda como
// esta, para la ruta fp16.
//
//     a       = silu(z / 4)                               [256]            prologo
//     comp    = sigmoide(up @ a)                          [4 streams, 2048] GEMV 8192 x 256
//     entrada = bf16(promedio_streams(comp * xn))         [2048]           epilogo
//
// Reemplaza hc_silu + el GEMM de up + hc_gate_mix del fork. Mismo orden de cuentas y mismas
// exp_det / rec_det que SK-41 (ver su cabecera); cambia el tipo de z, xn, up y entrada (bf16 en vez
// de fp16) y el reparto de canales:
//
// Organizacion: grilla (filas de token, 64), 4 warps por bloque, 8 canales por warp (SK-41: 16
// bloques y 32 canales por warp). Con 16 bloques la fila lee los 4 MB de up desde 16 SM con un
// solo warp cargando por planificador y una carga en vuelo por warp: medido en grafo CUDA, 37,2 us
// con 1 fila contra 7,7 us de hc_silu + GEMM + hc_gate_mix (tests/idiotsavant/test_hc_q4.py). Con
// 64 bloques y las 8 filas de up de cada stream desenrolladas (8 cargas en vuelo por warp): 5,8 us.
// Dentro del warp nada cambia: el lane l lleva k = 8l..8l+7 de cada fila de up y las mariposas xor
// suman igual, asi que cada canal sale con las mismas cuentas en el mismo orden. El lane j < 8 se
// queda con el canal c0 + j; los 32 lanes hacen el epilogo (los lanes 8..31 el del canal lane & 7,
// sin salirse de la fila) y escriben los 8 primeros. bf16 -> fp32 es exacto (los 16 bits altos); fp32 ->
// bf16 redondea al par mas cercano. El kernel es bit a bit igual a su emulacion
// (tools/idiotsavant/qwen4_looped/sk41bf_emu.py). Unica salvedad: FTZ.
//
// Diferencia con el camino del fork: alla la salida del SiLU y la compuerta pasan por bf16 entre
// kernels; aca a y la compuerta quedan en fp32.
//
// Punto flotante del contrato: el de SK-41 menos las conversiones de entrada, con el bucle de
// canales desenrollado. bf16 -> fp32 es un corrimiento de 16 bits (entero en el PTX y en el SASS):
// no hay cvt ni HADD2.F32 de z, up y xn. Quedan la de salida (F2FP.BF16) y las de exp_det. Al
// desenrollar, el cuerpo de la GEMV (8 fma, 5 sumas de mariposa y la seleccion del lane) aparece
// 32 veces en el fuente compilado en vez de 4: de ahi la aritmetica y las 32 comparaciones (selp).
//
// PTX-FP sk41bf_hc_compuerta: aritmetica=701 conversion=25 comparacion=32 movimiento=14
// SASS-FP sk41bf_hc_compuerta: aritmetica=681 conversion=25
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

// z: salida del GEMM down+inject, se usan las primeras 256 columnas de cada fila, paso sz (en
// elementos, multiplo de 8); xn: [T, 8192]; up: [8192, 256]; ent: [T, 2048].
// Las filas de z y de up alineadas a 16 bytes.
extern "C" __global__ void __launch_bounds__(128)
sk41bf_hc_compuerta(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ xn,
                  const __nv_bfloat16* __restrict__ up, __nv_bfloat16* __restrict__ ent, int sz)
{
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31;
    const unsigned c0 = (blockIdx.y * 4 + (threadIdx.x >> 5)) * 8;

    // 1. prologo: las 8 activaciones del lane
    const uint4 uz = *reinterpret_cast<const uint4*>(z + (size_t)t * (unsigned)sz + lane * 8);
    const __nv_bfloat16* hz = reinterpret_cast<const __nv_bfloat16*>(&uz);
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = __fmul_rn(__bfloat162float(hz[i]), 0.25f);
        a[i] = __fmul_rn(q, rec_det(__fadd_rn(1.f, exp_det(-q))));
    }

    // 2. GEMV: 4 streams x 8 canales; el lane j (j < 8) guarda el logit del canal c0 + j.
    // Las 8 cargas de un stream van desenrolladas: 8 filas de up en vuelo por warp.
    float g[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const __nv_bfloat16* fila = up + ((size_t)(s * 2048 + c0) * 256 + lane * 8);
        float gs = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const uint4 uw = *reinterpret_cast<const uint4*>(fila + (size_t)j * 256);
            const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = __fmaf_rn(__bfloat162float(hw[i]), a[i], acc);
#pragma unroll
            for (int m = 16; m; m >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, m));
            gs = lane == j ? acc : gs;
        }
        g[s] = gs;
    }

    // 3-5. epilogo: compuerta, promedio de los 4 streams y bf16. Los 32 lanes hacen la
    // cuenta (los lanes 8..31 la del canal lane & 7, sin salirse de la fila) y escriben los 8
    // primeros.
    const size_t col = (size_t)t * 8192 + c0 + (lane & 7);
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float comp = rec_det(__fadd_rn(1.f, exp_det(-g[s])));
        m = __fmaf_rn(comp, __bfloat162float(xn[col + s * 2048]), m);
    }
    const __nv_bfloat16 e = __float2bfloat16_rn(__fmul_rn(m, 0.25f));
    if (lane < 8) ent[(size_t)t * 2048 + c0 + lane] = e;
}
