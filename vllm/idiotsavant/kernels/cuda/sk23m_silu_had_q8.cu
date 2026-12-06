// SK-23m: SiLU*mul + Hadamard 512 ENTERA + int8 por fila, para los expertos del MoE de Qwen4.
//
// Es lo que va entre los dos lanzamientos Marlin del MoE (ANALISIS 11.3, paso 3): lee la salida de
// gate_up (gate | up, 2 x 512 fp16) de una fila (token, experto) y escribe la entrada de down ya
// rotada y en int8, con su escala. Hermano de SK-23 con la forma de Qwen4: aca una fila ES un bloque
// de 512 (la intermedia del experto), y las filas son tokens x (8 expertos ruteados + el compartido).
//
// Un fuente, una forma: 512 de intermedia, filas [R][1024] contiguas a la entrada y [R][512] a la
// salida. Un bloque de hilos de UN warp por fila (grilla (R, 1), 32 hilos): no hay mascara de filas,
// ni memoria compartida, ni barreras. Cada hilo tiene 16 valores consecutivos: i = lane*16 + r.
//
// Cuenta, en orden (la especificacion bit a bit es tools/idiotsavant/qwen4_looped/sk23m_emu.py):
//   1. y = g / (1 + exp(-g)) * u                         fp32 (FRONTERA: SiLU)
//   2. mx = max |y| sobre la fila, como entero sobre los bits (el orden de |fp32| es el de sus bits)
//      E = exponente de mx;  v = rni(y * 2^(20-E))        int32, |v| <= 2^21 (FRONTERA: fp32 -> entero)
//   3. h = H512 v (Sylvester, sin normalizar): 4 mariposas dentro del hilo (bits 0-3 de i) y 5 con
//      shfl_xor (bits 4-8 = lane). ENTERA: |h| <= 512 * 2^21 = 2^30, no desborda int32.
//      Signos de rot_down.hadamard(): H[i][j] = (-1)^popcount(i & j).
//   4. hm = max |h| (entero), hm1 = max(hm, 1), nb = bits de hm1, S = nb + 23
//      rq = rni(127 / fp32(hm1) * 2^S)                    (FRONTERA: la escala de la cuantizacion)
//   5. q = signo(h) * min((|h| * rq + 2^(S-1)) >> S, 127)  ENTERO de 64 bits: redondeo al mas cercano,
//      medio alejado del cero (el de per_token_quant_int8). Sin division: un producto y un
//      desplazamiento. |h| * rq < 2^nb * 2^31 <= 2^62.
//   6. esc = fp32(hm1) / (127 * sqrt(512)) * 2^(E-20) * gscale   una por fila, ya por la escala global
//      de la entrada de down (a2_gscale de Marlin W4A8), igual que SK-23.
//
// Diferencias con SK-23, a proposito:
//   - La Hadamard y el redondeo a int8 son enteros. SK-23 los hace en fp32 (mariposas FADD/FSUB y
//     roundf por elemento). Aca el punto flotante queda en la SiLU, en el paso a entero y en la escala.
//   - y NO se redondea a fp16 antes de rotar (SK-23 lo hace para calcar al SiluAndMul de vLLM): se
//     pasa directo a un entero de 21 bits relativo al maximo de la fila, que es mas fino que fp16.
//   - Fila de ceros (o toda menor que 2^-107): escala 0, no el piso 1e-10 / 127 de
//     per_token_quant_int8. La fila de ceros sale con q = 0.
//   - Sin strides ni N por parametro: son literales.
// Con inf o NaN a la entrada (desborde de fp16 en gate_up) la fila sale con basura acotada (la
// conversion satura), igual que en el camino de referencia; no hay accesos fuera de rango.
//
// Estado: compila, ensambla para sm_86 y pasa la auditoria. El fuente, corrido en CPU con un hilo
// por lane, queda a un paso de int8 de la emulacion. NO corrio en GPU: tests/idiotsavant/test_sk23m.py.
//
// Punto flotante pactado (medido con tools/idiotsavant/ptx_sin_fp.py; f64 = 0):
//   PTX  aritmetica  101 = 16 x (mul por -log2 e, ex2, add 1, div, mul por u) de la SiLU, 16 x mul
//                    por 2^(20-E) (exacta), y la escala de la fila: div y mul (rq) y 3 mul (esc)
//        conversion  50 = 32 x fp16 -> fp32 (g, u), 16 x fp32 -> s32 (v), 1 x s32 -> fp32 (hm1),
//                    1 x fp32 -> s32 (rq)
//        movimiento  3 = la carga de gscale, la escritura de esc y una constante
//   SASS aritmetica  150 = 32 HADD2.F32 (la conversion fp16 -> fp32, que el SASS cuenta aca),
//                    16 MUFU.EX2, 17 MUFU.RCP (las divisiones salen como reciproco por producto),
//                    16 FADD y 69 FMUL
//        conversion  18 = 17 F2I (v, rq) y 1 I2F (hm1)
//   comparacion, tensor y division (entera): 0. La Hadamard, los maximos y el redondeo a int8 no
//   tienen punto flotante. Las divisiones son las aproximadas de --use_fast_math: la exactitud bit
//   a bit contra la emulacion ya la limita ex2 de la SiLU, y el criterio es "a un paso de int8".
// Control: un solo salto, el del hilo 0 que escribe la escala. Ninguno depende de los datos.
// PTX-FP sk23m: aritmetica=101 conversion=50 movimiento=3
// SASS-FP sk23m: aritmetica=150 conversion=18
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" __global__ void __launch_bounds__(32)
sk23m(const __half* __restrict__ x,          // [R][1024] fp16: gate | up
      int8_t* __restrict__ q,                // [R][512] int8
      float* __restrict__ esc,               // [R] fp32
      const float* __restrict__ gscale)      // [1] fp32
{
    const unsigned fila = blockIdx.x, lane = threadIdx.x;
    const __half* xf = x + (size_t)fila * 1024u + (lane << 4);
    uint4 g4[2], u4[2];
    g4[0] = *reinterpret_cast<const uint4*>(xf);
    g4[1] = *reinterpret_cast<const uint4*>(xf + 8);
    u4[0] = *reinterpret_cast<const uint4*>(xf + 512);
    u4[1] = *reinterpret_cast<const uint4*>(xf + 520);
    const __half* g = reinterpret_cast<const __half*>(g4);
    const __half* u = reinterpret_cast<const __half*>(u4);

    // 1. SiLU * up en fp32, y el maximo de |y| como entero sobre sus bits
    float y[16];
    unsigned mx = 0;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float gf = __half2float(g[r]);
        y[r] = gf / (1.f + __expf(-gf)) * __half2float(u[r]);
        mx = max(mx, __float_as_uint(y[r]) & 0x7fffffffu);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
        mx = max(mx, (unsigned)__shfl_xor_sync(0xffffffffu, mx, m));

    // 2. a entero de 21 bits relativo al maximo de la fila: v = rni(y * 2^(20-E))
    const unsigned se = min(274u - (mx >> 23), 254u);      // exponente sesgado de 2^(20-E)
    const float sfac = __uint_as_float(se << 23);
    int v[16];
#pragma unroll
    for (int r = 0; r < 16; ++r)
        v[r] = __float2int_rn(y[r] * sfac);

    // 3. Hadamard entera: bits 0-3 del indice dentro del hilo, bits 4-8 entre hilos
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int r = 0; r < 16; ++r)
            if (!(r & h)) {
                const int a = v[r], c = v[r + h];
                v[r] = a + c;
                v[r + h] = a - c;
            }
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        const int neg = -(int)((lane >> b) & 1u);          // -1 en la mitad alta: o - v
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int o = __shfl_xor_sync(0xffffffffu, v[r], 1 << b);
            v[r] = o + ((v[r] ^ neg) - neg);
        }
    }

    // 4. maximo entero de la fila y multiplicador de punto fijo de la cuantizacion
    unsigned hm = 0;
#pragma unroll
    for (int r = 0; r < 16; ++r)
        hm = max(hm, (unsigned)abs(v[r]));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1)
        hm = max(hm, (unsigned)__shfl_xor_sync(0xffffffffu, hm, m));
    const unsigned hm1 = max(hm, 1u);
    const unsigned nb = 32u - (unsigned)__clz((int)hm1);   // 1..31
    const unsigned S = nb + 23u;
    const float hmf = __int2float_rn((int)hm1);
    const float p2s = __uint_as_float((S + 127u) << 23);    // 2^S
    const unsigned rq = (unsigned)__float2int_rn(127.f / hmf * p2s);
    const unsigned long long medio = 1ull << (S - 1u);

    // 5. int8 entero: redondeo al mas cercano, medio alejado del cero
    uint4 o4;
    int8_t* ob = reinterpret_cast<int8_t*>(&o4);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int sg = v[r] >> 31;
        const unsigned a = (unsigned)((v[r] ^ sg) - sg);
        const unsigned qa = min((unsigned)(((unsigned long long)a * rq + medio) >> S), 127u);
        ob[r] = (int8_t)((int)(qa ^ (unsigned)sg) - sg);
    }
    *reinterpret_cast<uint4*>(q + (size_t)fila * 512u + (lane << 4)) = o4;

    // 6. escala de la fila: hm1 / (127 sqrt(512)) * 2^(E-20) * gscale
    const float p2e = __uint_as_float((254u - se) << 23);   // 2^(E-20); 0 si la fila es < 2^-107
    if (lane == 0)
        esc[fila] = hmf * 3.4798563e-4f * p2e * gscale[0];
}
