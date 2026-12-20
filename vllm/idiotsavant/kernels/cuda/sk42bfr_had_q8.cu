// SK-42bfr: SK-42bf (sk42bf_had_q8.cu) que ademas escribe la entrada rotada en bf16. Es la entrada
// del MoE con VLLM_Q4_A8 (vllm/idiotsavant/a8_q4.py): el int8 va a gate_up de los 257 expertos
// (Marlin MoE W4A8) y el bf16 rotado al router SK-43bf, que guarda gate.R y shared_expert_gate.R en
// bf16 (residual_rotation: "router": "fp16/bf16 con gate.R"). Un solo lanzamiento para los dos.
//
// Las cuentas 1-7 son las de SK-42bf, sin cambios (ver su cabecera). Se agrega:
//   8. yb = bf16_rn((fp32(u) * fp32(1 / sqrt(2048))) * 2^(E - 145))
// fp32(u) redondea (|u| < 2^30); los productos son IEEE y el segundo es exacto (potencia de 2,
// resultado normal salvo filas de menos de 2^-100). La especificacion bit a bit es sk42bfr_had_q8 en
// tools/idiotsavant/qwen4/sk42bf_emu.py.
//
// Punto flotante del contrato: el de SK-42bf mas, por elemento, la conversion s32 -> fp32, los dos
// productos y la conversion a bf16 (8 de cada una por hilo; en el SASS 4 F2FP empaquetan dos bf16
// cada una), y la constante 1 / sqrt(2048).
//
// PTX-FP sk42bfr_had_q8: aritmetica=19 conversion=17 movimiento=4
// SASS-FP sk42bfr_had_q8: aritmetica=19 conversion=13
// FORMA-Q4: tp=2 filas=* entrada=bf16 estado=-
#include <cuda_bf16.h>
#include <stdint.h>

// x: entrada [T, 2048] bf16 (se leen sus bits), filas de paso sx elementos (multiplo de 8);
// signos: [2048] int32 +-1 (o uint8[256] bitmask con -DSIGNOS_BITS=1); q: int8 [T, 2048];
// esc: [T] fp32 ya por gscale[0]; yb: [T, 2048] bf16. x, q, yb y signos alineados a 16 bytes.
#ifndef SIGNOS_BITS
#define SIGNOS_BITS 0
#endif
extern "C" __global__ void __launch_bounds__(256)
sk42bfr_had_q8(const unsigned short* __restrict__ x,
#if SIGNOS_BITS
               const unsigned char* __restrict__ signos,
#else
               const int* __restrict__ signos,
#endif
               int8_t* __restrict__ q, float* __restrict__ esc, const float* __restrict__ gscale,
               __nv_bfloat16* __restrict__ yb, int sx)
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
    const float p = __int_as_float((int)(E - 18u) << 23);
    if (threadIdx.x == 0)
        esc[t] = __fmul_rn(__fmul_rn(__fmul_rn((float)umax, 0x1.6ce3aep-13f), p), gscale[0]);

    // 8. la entrada rotada en bf16, para el router
    uint4 uy;
    __nv_bfloat16* hy = reinterpret_cast<__nv_bfloat16*>(&uy);
#pragma unroll
    for (int r = 0; r < 8; ++r)
        hy[r] = __float2bfloat16_rn(__fmul_rn(__fmul_rn((float)u[r], 0x1.6a09e6p-6f), p));
    *reinterpret_cast<uint4*>(yb + (size_t)t * 2048 + c0) = uy;
}
