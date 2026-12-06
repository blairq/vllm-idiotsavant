// SK-42: rotacion de la entrada de una subcapa de Qwen4 e int8 por token, en UN kernel.
//
// Es SK-26 sin la norma (la norma de la hyper-connection ya la hizo SK-40): toma la entrada fp16 de
// la subcapa (salida de SK-41), la rota y la deja en int8 con su escala para Marlin W4A8. Se usa
// solo si la entrada va rotada o la escala del int8 es dinamica.
//
//     y   = H (s * x) / sqrt(2048)          H de Sylvester, s el vector de signos (+-1)
//     q   = redondear(y * 127 / max|y|)
//     esc = max|y| / 127 * gscale
//
// Convencion de signos: la del fork (sk_fwht.cu, sk18h_prep2.cu, rot_qk.py): los signos se aplican
// a la ENTRADA, antes de la transformada, y llegan como int32 [2048] con +-1. La lineal que consume
// lleva W' = W R^T con R = H diag(s) / sqrt(2048).
//
// Todo el camino es ENTERO y exacto; lo unico flotante es la escala (un valor por fila):
//   1. cada fp16 pasa a punto fijo Q24 en 64 bits desde sus bits (todo fp16 finito es multiplo de
//      2^-24; inf y nan se toman con exponente 30, quedan en [32768, 65504])
//   2. el signo del fp16 y el de s se aplican juntos (xor)
//   3. u = H (s * x) * 2^24 con mariposas en 64 bits: |u| < 2^51, no desborda y no redondea. Al
//      ser entera, no depende del orden de las etapas
//   4. umax = max(max|u|, 1) sobre la fila
//   5. q = piso((254 |u| + umax) / (2 umax)) con el signo de u: es el redondeo exacto de
//      127 |u| / umax (el medio se aleja de cero). SIN dividir: 7 pasos de comparar, restar y
//      desplazar, un bit del cociente por paso (ptxas convierte una division entera por un valor
//      no constante en reciproco de punto flotante)
//   6. esc = fp32(umax) * C * gscale con C = 2^-24 / (127 sqrt(2048))
// La normalizacion 1/sqrt(2048) no toca ningun elemento: se cancela en q y entra solo en C.
//
// Organizacion: un bloque por fila de token, 256 hilos. El hilo i lleva los elementos 8i..8i+7: los
// bits 0-2 del indice son la posicion en el hilo, 3-7 el lane y 8-10 el warp. Las etapas de la
// transformada salen en ese orden: 3 en registros, 5 con mariposas entre lanes (shuffle xor) y 3
// entre warps por shared (cada hilo escribe sus 8 valores y, tras UNA barrera, suma los 8 warps
// con el signo de la fila de H_8 que le toca). El maximo se reduce en el warp y entre warps con
// una segunda barrera. Todos los lanes escriben lo mismo en shared (sin rama); el unico salto del
// kernel es el del hilo 0 que escribe la escala (por indice de hilo, no por dato).
//
// Bit a bit igual a su emulacion en numpy (tools/idiotsavant/qwen4_looped/sk42_emu.py), sin
// salvedades: el camino entero no tiene modo de redondeo ni FTZ, y la escala son una conversion y
// dos productos IEEE (umax >= 1 y C * gscale normales: sin subnormales).
//
// Punto flotante del contrato:
//   conversion   umax (u64) -> fp32
//   aritmetica   los dos productos de la escala
//   movimiento   la carga de gscale y la escritura de esc
//
// PTX-FP sk42_had_q8: aritmetica=2 conversion=1 movimiento=3
// SASS-FP sk42_had_q8: aritmetica=2 conversion=1
#include <stdint.h>

// x: entrada [T, 2048] fp16 (se leen sus bits); signos: [2048] int32 +-1; q: int8 [T, 2048];
// esc: [T] fp32 ya por la escala global de la lineal consumidora (gscale[0]).
// Las filas de x y q y el vector de signos, alineados a 16 bytes.
extern "C" __global__ void __launch_bounds__(256)
sk42_had_q8(const unsigned short* __restrict__ x, const int* __restrict__ signos,
            int8_t* __restrict__ q, float* __restrict__ esc, const float* __restrict__ gscale)
{
    __shared__ long long su[8][256];
    __shared__ unsigned long long smx[8];
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;
    const size_t fila = (size_t)t * 2048 + c0;

    const uint4 ux = *reinterpret_cast<const uint4*>(x + fila);
    const unsigned short* hx = reinterpret_cast<const unsigned short*>(&ux);
    uint4 us[2];
    us[0] = *reinterpret_cast<const uint4*>(signos + c0);
    us[1] = *reinterpret_cast<const uint4*>(signos + c0 + 4);
    const unsigned* sg = reinterpret_cast<const unsigned*>(us);

    // 1 y 2. fp16 -> Q24 con el signo del dato y el de s
    long long v[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const unsigned b = hx[r];
        const unsigned e = min((b >> 10) & 31u, 30u);
        const unsigned uno = (e + 31u) >> 5;
        const long long mag = (long long)((uno << 10) | (b & 1023u)) << (e - uno);
        const long long neg = (long long)((b >> 15) ^ (sg[r] >> 31));
        v[r] = (mag ^ -neg) + neg;
    }

    // 3. transformada: bits 0-2 en registros
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & h)) {
                const long long a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
    // bits 3-7 entre lanes: el lane con el bit en 0 recibe a + b, el otro a - b
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const long long n = -(long long)((lane >> k) & 1u);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const long long o = __shfl_xor_sync(0xffffffffu, v[r], 1 << k);
            v[r] = o + ((v[r] ^ n) - n);
        }
    }
    // bits 8-10 entre warps
#pragma unroll
    for (int r = 0; r < 8; ++r) su[wp][lane * 8 + r] = v[r];
    __syncthreads();
    long long u[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) u[r] = 0;
#pragma unroll
    for (unsigned w2 = 0; w2 < 8; ++w2) {
        const long long n = -(long long)(__popc(wp & w2) & 1);
#pragma unroll
        for (int r = 0; r < 8; ++r) u[r] += (su[w2][lane * 8 + r] ^ n) - n;
    }

    // 4. maximo de |u| sobre la fila
    unsigned long long a[8], mx = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const long long n = u[r] >> 63;
        a[r] = (unsigned long long)((u[r] ^ n) - n);
        mx = max(mx, a[r]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    smx[wp] = mx;
    __syncthreads();
    unsigned long long umax = 1;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) umax = max(umax, smx[w2]);

    // 5. int8 = redondeo de 127 |u| / umax, bit a bit del cociente
    unsigned long long pk = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned long long resto = 254ull * a[r] + umax;
        unsigned qq = 0;
#pragma unroll
        for (int bit = 6; bit >= 0; --bit) {
            const unsigned long long d = umax << (bit + 1);
            const unsigned long long cabe = resto >= d;
            resto -= d & (0ull - cabe);
            qq |= (unsigned)cabe << bit;
        }
        const unsigned neg = (unsigned)((unsigned long long)u[r] >> 63);
        pk |= (unsigned long long)(((qq ^ (0u - neg)) + neg) & 255u) << (8 * r);
    }
    *reinterpret_cast<unsigned long long*>(q + fila) = pk;

    // 6. escala de la fila
    if (threadIdx.x == 0)
        esc[t] = __fmul_rn(__fmul_rn((float)umax, 0x1.6ce3aep-37f), gscale[0]);
}
