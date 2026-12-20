// SK-61bf: la compuerta sigmoide de la salida de la QSA, la rotacion H2048 y el int8 de la entrada
// de o_proj en un lanzamiento (VLLM_Q4_QSA_SIG, vllm/idiotsavant/sig_q4.py). Copia de SK-42bf
// (sk42bf_had_q8.cu) con un paso 0 delante; SK-42bf queda como esta.
//
// FORMA
//   tp:     2 (cada placa ve su mitad de la atencion: 2048 = 16 cabezas x 128)
//   dtype:  entrada a (salida de la atencion) y gate en bf16; q int8, esc fp32 (ya por gscale)
//   filas:  cualquier T (un bloque por fila); pensado para el decode y DFlash2, 1 a 8
//   estado: ninguno
//
// Hoy (apagado) en qsa.py: flat = attn * sigmoid(gate) (un Triton de Inductor) y despues SK-42bf
// dentro de MarlinA8Q4Kernel. Con la llave:
//
//   0. x  = bf16_rn(fp32(a) * sig(fp32(gate))),  sig(t) = rec_det(1 + exp_det(-t))
//   1-7.  los de SK-42bf sobre los bits de x, bit a bit (ver su cabecera)
//
// exp_det y rec_det son los de SK-41bf (solo operaciones IEEE, sin ex2/rcp aproximadas): el paso 0
// es emulable bit a bit (tools/idiotsavant/qwen4/sk61bf_emu.py). Contra Inductor (que hace la
// sigmoide en fp32 con su exp y redondea una vez a bf16) x difiere a lo sumo en 1 ulp de bf16 cuando
// la sigmoide cae en el borde de un redondeo (error relativo de sig ~1e-7). Con gate < -80, exp_det
// recorta y sig queda en sig(-80) ~ 1,8e-35: error absoluto < 2e-35 |a|. FTZ: con --use_fast_math
// el producto lleva a cero un a subnormal y un resultado subnormal (la emulacion lo hace igual).
//
// Organizacion: la de SK-42bf. Un bloque por fila, 256 hilos, el hilo i lleva los elementos
// 8i..8i+7. Sin barreras de grilla; las tres de bloque de SK-42bf.
//
// Punto flotante del contrato (por hilo, 8 elementos desenrollados):
//   aritmetica   por elemento 23: el -gate, exp_det (min, max, 1 mul, 2 fma de la reduccion, 7 del
//                polinomio, 1 mul), 1 suma, rec_det (el -d y 6 fma) y el producto por a; mas los
//                tres productos de la escala de SK-42bf: 8 x 23 + 3 = 187 (en SASS 171)
//   conversion   por elemento 3: rint y f32 -> s32 de exp_det, f32 -> bf16 de x; mas umax -> fp32
//   movimiento   carga de gscale, escritura de esc y constantes (15)
//
// ptxas (sm_86): 48 registros, 8.256 B de shared estatica, sin derrame.
//
// PTX-FP sk61bf_sig_had_q8: aritmetica=187 conversion=25 movimiento=15
// SASS-FP sk61bf_sig_had_q8: aritmetica=171 conversion=25
#include <cuda_bf16.h>
#include <stdint.h>

// exp(t) con operaciones IEEE (copia de sk41bf_hc_compuerta.cu): t = k ln2 + r, 2^k por el
// polinomio de Taylor de grado 7 en r. |t| <= 80: ni desborde ni subnormales.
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

// 1/d para d >= 1 (copia de sk41bf_hc_compuerta.cu): semilla por resta de bits y 3 pasos de Newton.
__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.f), y);
    return y;
}

// a: salida de la atencion [T, 2048] bf16, filas de paso sa; g: compuerta [T, 2048] bf16, paso sg
// (pasos en elementos, multiplos de 8); signos: [2048] int32 +-1 (o uint8[256] bitmask con
// -DSIGNOS_BITS=1); q: int8 [T, 2048]; esc: [T] fp32 ya por gscale[0].
#ifndef SIGNOS_BITS
#define SIGNOS_BITS 0
#endif
extern "C" __global__ void __launch_bounds__(256)
sk61bf_sig_had_q8(const unsigned short* __restrict__ a, const unsigned short* __restrict__ g,
#if SIGNOS_BITS
                  const unsigned char* __restrict__ signos,
#else
                  const int* __restrict__ signos,
#endif
                  int8_t* __restrict__ q,
                  float* __restrict__ esc, const float* __restrict__ gscale, int sa, int sg)
{
    __shared__ int su[8][256];
    __shared__ unsigned sem[8];
    __shared__ unsigned smx[8];
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;

    const uint4 ua = *reinterpret_cast<const uint4*>(a + (size_t)t * (unsigned)sa + c0);
    const uint4 ug = *reinterpret_cast<const uint4*>(g + (size_t)t * (unsigned)sg + c0);
    const unsigned short* ha = reinterpret_cast<const unsigned short*>(&ua);
    const unsigned short* hg = reinterpret_cast<const unsigned short*>(&ug);
#if SIGNOS_BITS
    const unsigned sg_bits = (unsigned)__ldg(signos + threadIdx.x);
#else
    uint4 us[2];
    us[0] = *reinterpret_cast<const uint4*>(signos + c0);
    us[1] = *reinterpret_cast<const uint4*>(signos + c0 + 4);
    const unsigned* sgn = reinterpret_cast<const unsigned*>(us);
#endif

    // 0. compuerta: x = bf16(a * sig(gate))
    unsigned short hx[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float af = __int_as_float((int)((unsigned)ha[r] << 16));
        const float gf = __int_as_float((int)((unsigned)hg[r] << 16));
        const float s = rec_det(__fadd_rn(1.f, exp_det(-gf)));
        hx[r] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(af, s)));
    }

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
        const unsigned neg = ((unsigned)hx[r] >> 15) ^ ((sg_bits >> r) & 1u);
#else
        const unsigned neg = ((unsigned)hx[r] >> 15) ^ (sgn[r] >> 31);
#endif
        v[r] = (int)((mag ^ (0u - neg)) + neg);
    }

    // 5. transformada: bits 0-2 en registros
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & h)) {
                const int x0 = v[i], x1 = v[i + h];
                v[i] = x0 + x1;
                v[i + h] = x0 - x1;
            }
    // bits 3-7 entre lanes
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

    // 6. maximo de |u| e int8
    unsigned au[8], mx = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int n = u[r] >> 31;
        au[r] = (unsigned)((u[r] ^ n) - n);
        mx = max(mx, au[r]);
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
        unsigned long long resto = 254ull * au[r] + umax;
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
