// SK-42bf: copia de SK-42 (sk42_had_q8.cu) para la entrada bf16 del modelo servido. SK-42 queda como
// esta, para la ruta fp16.
//
// Rota la entrada de una lineal del checkpoint rotado (datos/q4-w4r, residual_rotation modo
// entrada_q4: W' = W diag(s) H por bloques de 2048, ya plegado) y la deja en int8 por token para
// Marlin W4A8 (VLLM_Q4_A8, vllm/idiotsavant/a8_q4.py):
//
//     y   = H (s * x) / sqrt(2048)          H de Sylvester, s los signos de la familia
//     q   = redondear(y * 127 / max|y|)
//     esc = max|y| / 127 * gscale
//
// Lo usan in_proj_qkvz (+ ba), qkv_proj (+ index_qk_proj) y, con la mitad de la entrada que ve cada
// placa (TP=2), out_proj y o_proj: las seis familias tienen un bloque de 2048 con signos.
//
// El camino es ENTERO; lo unico flotante es la escala (un valor por fila). La diferencia con SK-42:
// un bf16 no cabe en un punto fijo de 64 bits, asi que el punto fijo es relativo al mayor exponente
// de la fila (la especificacion bit a bit es tools/idiotsavant/qwen4/sk42bf_emu.py):
//   1. de los bits: mag (8 bits con el 1 implicito) y ee = max(e, 1) (e = 255 se toma como 254)
//   2. E = max(64, max ee de la fila): maximo en el warp y entre warps (primera barrera)
//   3. v = mag * 2^(ee - E + 11), a la derecha con redondeo (medio lejos del cero) si el
//      corrimiento es negativo. |v| < 2^19
//   4. el signo del bf16 y el de s juntos (xor)
//   5. u = H (s * v) con mariposas en int32: |u| < 2^30, exacta
//   6. umax = max(max|u|, 1); q = piso((254 |u| + umax) / (2 umax)) con el signo de u, en 7 pasos
//      de comparar y restar (sin division: ptxas la haria en punto flotante)
//   7. esc = ((fp32(umax) * C) * 2^(E - 145)) * gscale, C = 1 / (127 sqrt(2048))
// Lo que esta mas de 2^-11 por debajo del maximo de la fila pierde bits en 3: a lo sumo 2^-20 del
// maximo por elemento, contra un paso de int8 de 2^-7 del maximo de y.
//
// Organizacion: la de SK-42. Un bloque por fila, 256 hilos, el hilo i lleva los elementos 8i..8i+7
// (bits 0-2 en registros, 3-7 lane, 8-10 warp). 3 etapas de la transformada en registros, 5 con
// shuffle xor y 3 entre warps por shared tras una barrera. El maximo de |u| con otra barrera. El
// unico salto es el del hilo 0 que escribe la escala (por indice de hilo, no por dato).
//
// Punto flotante del contrato:
//   conversion   umax (u32) -> fp32
//   aritmetica   los tres productos de la escala
//   movimiento   la carga de gscale, la escritura de esc y una constante
//
// PTX-FP sk42bf_had_q8: aritmetica=3 conversion=1 movimiento=3
// SASS-FP sk42bf_had_q8: aritmetica=3 conversion=1
// FORMA-Q4: tp=2 filas=* entrada=bf16 estado=-
#include <stdint.h>

// x: entrada [T, 2048] bf16 (se leen sus bits), filas de paso sx elementos (multiplo de 8);
// signos: [2048] int32 +-1 (o uint8[256] bitmask con -DSIGNOS_BITS=1: bit r de byte tid = s[8*tid+r] < 0);
// q: int8 [T, 2048]; esc: [T] fp32 ya por gscale[0]. x, q y signos alineados a 16 bytes.
#ifndef SIGNOS_BITS
#define SIGNOS_BITS 0
#endif
extern "C" __global__ void __launch_bounds__(256)
sk42bf_had_q8(const unsigned short* __restrict__ x,
#if SIGNOS_BITS
              const unsigned char* __restrict__ signos,
#else
              const int* __restrict__ signos,
#endif
              int8_t* __restrict__ q, float* __restrict__ esc, const float* __restrict__ gscale,
              int sx)
{
    __shared__ int su[8][256];
    __shared__ unsigned sem[8];
    __shared__ unsigned smx[8];
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;

    const uint4 ux = *reinterpret_cast<const uint4*>(x + (size_t)t * (unsigned)sx + c0);
    const unsigned short* hx = reinterpret_cast<const unsigned short*>(&ux);
#if SIGNOS_BITS
    const unsigned sg_bits = (unsigned)__ldg(signos + threadIdx.x);
#else
    uint4 us[2];
    us[0] = *reinterpret_cast<const uint4*>(signos + c0);
    us[1] = *reinterpret_cast<const uint4*>(signos + c0 + 4);
    const unsigned* sg = reinterpret_cast<const unsigned*>(us);
#endif

    // 1. mag y exponente de cada bf16
    unsigned mg[8], ee[8], em = 1;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const unsigned b = hx[r];
        const unsigned e = min((b >> 7) & 255u, 254u);
        mg[r] = (((e + 255u) >> 8) << 7) | (b & 127u);
        ee[r] = max(e, 1u);
        em = max(em, ee[r]);
    }
    // 2. E de la fila
#pragma unroll
    for (int m = 16; m; m >>= 1) em = max(em, __shfl_xor_sync(0xffffffffu, em, m));
    sem[wp] = em;
    __syncthreads();
    unsigned E = 64;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) E = max(E, sem[w2]);

    // 3 y 4. punto fijo relativo a E, con el signo del dato y el de s
    int v[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int s = (int)ee[r] - (int)E + 11;
        const unsigned izq = mg[r] << max(s, 0);
        const unsigned k = (unsigned)min(max(-s, 1), 16);
        const unsigned der = (mg[r] + (1u << (k - 1))) >> k;
        const unsigned mag = s >= 0 ? izq : der;
#if SIGNOS_BITS
        const unsigned neg = (hx[r] >> 15) ^ ((sg_bits >> r) & 1u);
#else
        const unsigned neg = (hx[r] >> 15) ^ (sg[r] >> 31);
#endif
        v[r] = (int)((mag ^ (0u - neg)) + neg);
    }

    // 5. transformada: bits 0-2 en registros
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & h)) {
                const int a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
    // bits 3-7 entre lanes: el lane con el bit en 0 recibe a + b, el otro a - b
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int n = -(int)((lane >> k) & 1u);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int o = __shfl_xor_sync(0xffffffffu, v[r], 1 << k);
            v[r] = o + ((v[r] ^ n) - n);
        }
    }
    // bits 8-10 entre warps
#pragma unroll
    for (int r = 0; r < 8; ++r) su[wp][lane * 8 + r] = v[r];
    __syncthreads();
    int u[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) u[r] = 0;
#pragma unroll
    for (unsigned w2 = 0; w2 < 8; ++w2) {
        const int n = -(int)(__popc(wp & w2) & 1);
#pragma unroll
        for (int r = 0; r < 8; ++r) u[r] += (su[w2][lane * 8 + r] ^ n) - n;
    }

    // 6. maximo de |u| e int8 = redondeo de 127 |u| / umax, bit a bit del cociente
    unsigned a[8], mx = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int n = u[r] >> 31;
        a[r] = (unsigned)((u[r] ^ n) - n);
        mx = max(mx, a[r]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    smx[wp] = mx;
    __syncthreads();
    unsigned umax = 1;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) umax = max(umax, smx[w2]);

    unsigned long long pk = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned long long resto = 254ull * a[r] + umax;
        unsigned qq = 0;
#pragma unroll
        for (int bit = 6; bit >= 0; --bit) {
            const unsigned long long d = (unsigned long long)umax << (bit + 1);
            const unsigned long long cabe = resto >= d;
            resto -= d & (0ull - cabe);
            qq |= (unsigned)cabe << bit;
        }
        const unsigned neg = (unsigned)u[r] >> 31;
        pk |= (unsigned long long)(((qq ^ (0u - neg)) + neg) & 255u) << (8 * r);
    }
    *reinterpret_cast<unsigned long long*>(q + (size_t)t * 2048 + c0) = pk;

    // 7. escala de la fila
    if (threadIdx.x == 0) {
        const float p = __int_as_float((int)(E - 18u) << 23);
        esc[t] = __fmul_rn(__fmul_rn(__fmul_rn((float)umax, 0x1.6ce3aep-13f), p), gscale[0]);
    }
}
