// SK-23bf: SiLU*mul + Hadamard 256 ENTERA + int8 por fila, entre los dos Marlin MoE del Qwen4 servido
// en bf16 con VLLM_Q4_A8 (vllm/idiotsavant/a8_q4.py). Hermano de SK-23m (fp16, H512, una placa): con
// TP=2 cada placa ve 256 de la intermedia de 512 de cada experto, y el checkpoint rotado (datos/q4-w4r,
// familia down_proj de residual_rotation) lleva down_proj con la H256 sin signos plegada: la fila de
// la placa ES el bloque, y su escala es la "por placa" de la simulacion (simular_w4a8.py, FILA).
//
// Lee la salida de gate_up de una fila (token, slot de experto): gate | up, 2 x 256 bf16. Escribe la
// entrada de down rotada en int8 [R][256] y su escala. Un bloque de UN warp por fila (grilla (R, 1),
// 32 hilos): sin mascara de filas, sin shared, sin barreras. El hilo lleva i = lane*8 + r.
//
// Cuenta, en orden (especificacion bit a bit: tools/idiotsavant/qwen4/sk23bf_emu.py):
//   1. y = (g * rec_det(1 + exp_det(-g))) * u            fp32, exp_det / rec_det de SK-41bf
//   2. mx = max |y| como entero sobre los bits (el orden de |fp32| es el de sus bits);
//      Ec = max(exponente sesgado de mx, 32); v = rni(y * 2^(148 - Ec)), |v| <= 2^22
//   3. h = H256 v: 3 mariposas dentro del hilo (bits 0-2 de i) y 5 con shfl_xor (bits 3-7 = lane).
//      ENTERA: |h| <= 2^30, sin desborde de int32
//   4. hm1 = max(max |h|, 1); q = piso((254 |h| + hm1) / (2 hm1)) con el signo de h: el redondeo de
//      127 |h| / hm1 con el medio lejos del cero, en 7 pasos de comparar y restar (como SK-42)
//   5. esc = ((fp32(hm1) * C) * 2^(Ec - 148)) * gscale, C = 1 / (127 * 16), ya por la escala global
//      de la entrada de down (a2_gscale de Marlin W4A8)
// El 2^k de 2 y 5 sale de los bits (Ec >= 32: normales). Fila de ceros: q = 0 y escala 0 (ftz).
// FTZ (--use_fast_math): las subnormales de entrada y de y valen 0; la emulacion hace lo mismo.
//
// Diferencia con la simulacion, a proposito: alla silu(g) y el producto por u pasan por bf16 (el
// SiluAndMul del modelo); aca y queda en fp32 y va directo a un entero de 22 bits relativo al maximo.
//
// Punto flotante pactado (medido con tools/idiotsavant/ptx_sin_fp.py; f64 = 0): por cada uno de los 8
// valores del hilo, la SiLU (exp_det: min, max, mul, rint y (int)k, 9 fma y el mul por 2^k; rec_det:
// 6 fma; la negacion, 1 add y 2 mul) y el paso a entero (mul por 2^k y cvt.rni); una vez, la escala
// (cvt de hm1 y 3 mul). Movimiento: constantes, la carga de gscale y la escritura de esc.
// Ningun salto depende de los datos; el unico es el del lane 0 que escribe la escala.
//
// PTX-FP sk23bf: aritmetica=203 conversion=25 movimiento=15
// SASS-FP sk23bf: aritmetica=187 conversion=25
// FORMA-Q4: tp=2 filas=* entrada=bf16 estado=-
#include <stdint.h>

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

__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.f), y);
    return y;
}

// gu: [R][512] bf16 (gate | up), filas contiguas; q: [R][256] int8; esc: [R] fp32; gscale: [1].
// Con -DNW_BLK=4 (4 warps/bloque, grilla (ceil(R/4), 1), parametro extra R) evita el tope de
// 16 bloques/SM (33% ocupacion) de sm_86 manteniendo 0 shared y 0 barreras.
#ifndef NW_BLK
#define NW_BLK 1
#endif
extern "C" __global__ void __launch_bounds__(NW_BLK * 32)
sk23bf(const unsigned short* __restrict__ gu, int8_t* __restrict__ q, float* __restrict__ esc,
       const float* __restrict__ gscale
#if NW_BLK > 1
       , unsigned R
#endif
)
{
#if NW_BLK > 1
    const unsigned fila = blockIdx.x * (unsigned)NW_BLK + (threadIdx.x >> 5);
    const unsigned lane = threadIdx.x & 31u;
    if (fila >= R) return;
#else
    const unsigned fila = blockIdx.x, lane = threadIdx.x;
#endif
    const unsigned short* xf = gu + (size_t)fila * 512u + lane * 8u;
    const uint4 g4 = *reinterpret_cast<const uint4*>(xf);
    const uint4 u4 = *reinterpret_cast<const uint4*>(xf + 256);
    const unsigned short* hg = reinterpret_cast<const unsigned short*>(&g4);
    const unsigned short* hu = reinterpret_cast<const unsigned short*>(&u4);

    // 1. SiLU * up en fp32, y el maximo de |y| sobre sus bits
    float y[8];
    unsigned mx = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float g = __uint_as_float((unsigned)hg[r] << 16);
        const float u = __uint_as_float((unsigned)hu[r] << 16);
        const float s = __fmul_rn(g, rec_det(__fadd_rn(1.f, exp_det(-g))));
        y[r] = __fmul_rn(s, u);
        mx = max(mx, __float_as_uint(y[r]) & 0x7fffffffu);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    const int ec = max((int)(mx >> 23), 32);

    // 2. a entero relativo al maximo de la fila
    const float p = __int_as_float((275 - ec) << 23);
    int v[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = __float2int_rn(__fmul_rn(y[r], p));

    // 3. H256: bits 0-2 en registros, 3-7 entre lanes
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & h)) {
                const int a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int n = -(int)((lane >> k) & 1u);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int o = __shfl_xor_sync(0xffffffffu, v[r], 1 << k);
            v[r] = o + ((v[r] ^ n) - n);
        }
    }

    // 4. int8
    unsigned a[8], hm = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int n = v[r] >> 31;
        a[r] = (unsigned)((v[r] ^ n) - n);
        hm = max(hm, a[r]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) hm = max(hm, __shfl_xor_sync(0xffffffffu, hm, m));
    const unsigned hm1 = max(hm, 1u);
    unsigned long long pk = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned long long resto = 254ull * a[r] + hm1;
        unsigned qq = 0;
#pragma unroll
        for (int bit = 6; bit >= 0; --bit) {
            const unsigned long long d = (unsigned long long)hm1 << (bit + 1);
            const unsigned long long cabe = resto >= d;
            resto -= d & (0ull - cabe);
            qq |= (unsigned)cabe << bit;
        }
        const unsigned neg = (unsigned)v[r] >> 31;
        pk |= (unsigned long long)(((qq ^ (0u - neg)) + neg) & 255u) << (8 * r);
    }
    *reinterpret_cast<unsigned long long*>(q + (size_t)fila * 256u + lane * 8u) = pk;

    // 5. escala
    if (lane == 0) {
        const float p2 = __int_as_float((ec - 21) << 23);
        esc[fila] = __fmul_rn(__fmul_rn(__fmul_rn((float)hm1, 0x1.020408p-11f), p2), gscale[0]);
    }
}
