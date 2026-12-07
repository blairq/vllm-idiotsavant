// SK-41bfm: copia de SK-41bf (sk41bf_hc_compuerta.cu) para 1 a 16 filas de token por bloque: la
// compuerta de la HC en el decode (1 fila) y en la verificacion de MTP (1 + k) y DFlash (8).
// SK-41bf queda como esta.
//
//     a       = silu(z / 4)                               [256]            por fila
//     comp    = sigmoide(up @ a)                          [4 streams, 2048] GEMV 8192 x 256
//     entrada = bf16(promedio_streams(comp * xn))         [2048]
//
// Mismas cuentas, en el mismo orden, que SK-41bf (ver su cabecera): bit a bit igual, fila por fila,
// a su emulacion (tools/idiotsavant/qwen4_looped/sk41bf_emu.py). Unica salvedad: FTZ.
//
// Lo que cambia es el reparto, por dos medidas (tests/idiotsavant/test_hc_q4.py::test_umbral_de_filas,
// "frio" = cada llamada con otra matriz up, como en el modelo, donde cada capa tiene la suya):
// * SK-41bf con 1 fila: 9,3 us en frio (9,6 en el perfil del modelo) contra 5,7 con up en la L2.
//   Cada warp de SK-41bf hace 4 rondas seguidas (un stream por ronda: 8 cargas de up y la
//   reduccion que depende de ellas) mas la carga de z y la de xn: unas 6 latencias de DRAM en fila.
// * SK-41bf lee up entera por cada fila de token (grilla (T, 64)).
//
// Organizacion: grilla (bloques de 16 filas, 256), 4 warps por bloque. El bloque lleva 8 canales
// (c0 = 8 * blockIdx.y) de los 4 streams; el warp s lleva el stream s.
//   1. Todas las cargas primero: las 8 filas de up del warp (canal c0 + j del stream s), que se
//      leen UNA vez para todas las filas de token del bloque y quedan en registros; los trozos de z
//      y los 4 valores de xn que usa el hilo. Con 1 fila sale una sola ronda de cargas.
//   2. El SiLU de las filas del bloque, a shared: no depende de up, corre mientras up llega.
//   3. GEMV fila por fila: el lane l lleva k = 8l..8l+7 y las mariposas xor suman igual que en
//      SK-41bf; el lane j < 8 se queda con el logit del canal c0 + j.
//   4. Las compuertas (fila, stream, canal), repartidas entre los 128 hilos.
//   5. Epilogo: un hilo por (fila, canal), cadena de fma sobre s = 0..3 como SK-41bf.
//
// Costo por fila de token: el SiLU de la fila se repite en los 256 bloques y la GEMV lee de shared
// 256 activaciones por warp y por fila. Medido en frio: 7,1 us con 1 fila, 8,4 con 4, 13 con 8 y
// 23 con 16; el camino del fork (hc_silu + GEMM + hc_gate_mix) da ~10 us con cualquiera de esas.
// Con 8 o mas filas pierde; el lanzador (vllm/idiotsavant/hc_q4.py) elige por cantidad de filas.
// Se probo un bloque de 16 warps con 32 canales y 4 hilos por canal: mas lento con 1 a 4 filas
// (7,7 / 10,0 us con 1 / 4) y apenas mejor con 16 (20,2): lo limita la lectura de shared, 8 KB por
// warp y por fila.
//
// Punto flotante del contrato: medido con ptx_sin_fp.py (cuenta estatica). La aritmetica la llevan
// los 32 SiLU del paso 2 (4 trozos de 8 valores desenrollados: exp_det + rec_det cada uno), la GEMV
// (8 canales x (8 fma + 5 sumas de mariposa)), las 4 compuertas del paso 4 y el epilogo (4 fma + 1
// mul). Conversiones: 64 de los exp_det del SiLU (rint y entero de k) + 8 de los de la compuerta +
// la de salida a bf16 = 73. Comparaciones: las 8 selp de la seleccion del lane en la GEMV.
//
// PTX-FP sk41bfm_hc_compuerta: aritmetica=965 conversion=73 comparacion=8 movimiento=126
// SASS-FP sk41bfm_hc_compuerta: aritmetica=894 conversion=73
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
// elementos, multiplo de 8); xn: [T, 8192]; up: [8192, 256]; ent: [T, 2048]; T filas de token.
// Las filas de z y de up alineadas a 16 bytes.
extern "C" __global__ void __launch_bounds__(128)
sk41bfm_hc_compuerta(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ xn,
                     const __nv_bfloat16* __restrict__ up, __nv_bfloat16* __restrict__ ent,
                     int sz, int T)
{
    __shared__ float4 act[16][64];      // a de las filas del bloque: [fila][k / 4]
    __shared__ float lg[16][4][8];      // logit y despues compuerta: [fila][stream][canal]
    const unsigned th = threadIdx.x, s = th >> 5, lane = th & 31;
    const unsigned c0 = blockIdx.y * 8;
    const unsigned t0 = blockIdx.x * 16;
    const unsigned tn = min((unsigned)T - t0, 16u);

    // 1. todas las cargas juntas, antes de cualquier cuenta: las 8 filas de up del warp (canal
    //    c0 + j del stream s, k = 8 lane .. 8 lane + 7), los trozos de z del hilo (trozo q = 8
    //    valores: fila q / 32, k = 8 (q % 32)) y los 4 valores de xn del epilogo del hilo (fila
    //    th / 8, canal c0 + th % 8). El SiLU (paso 2) no depende de up: corre mientras llega.
    uint4 uw[8];
    const __nv_bfloat16* fila = up + ((size_t)(s * 2048 + c0) * 256 + lane * 8);
#pragma unroll
    for (int j = 0; j < 8; ++j) uw[j] = *reinterpret_cast<const uint4*>(fila + (size_t)j * 256);
    uint4 uz[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const unsigned q = th + 128 * r;
        if (q < tn * 32)
            uz[r] = *reinterpret_cast<const uint4*>(z + (size_t)(t0 + q / 32) * (unsigned)sz
                                                    + (q % 32) * 8);
    }
    const unsigned te = th >> 3, je = th & 7;
    float x[4];
    if (te < tn) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
            x[q] = __bfloat162float(xn[(size_t)(t0 + te) * 8192 + q * 2048 + c0 + je]);
    }

    // 2. activaciones a = silu(z / 4) de las filas del bloque, a shared
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const unsigned q = th + 128 * r;
        if (q < tn * 32) {
            const __nv_bfloat16* hz = reinterpret_cast<const __nv_bfloat16*>(&uz[r]);
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = __fmul_rn(__bfloat162float(hz[i]), 0.25f);
                a[i] = __fmul_rn(v, rec_det(__fadd_rn(1.f, exp_det(-v))));
            }
            act[q / 32][(q % 32) * 2] = make_float4(a[0], a[1], a[2], a[3]);
            act[q / 32][(q % 32) * 2 + 1] = make_float4(a[4], a[5], a[6], a[7]);
        }
    }
    __syncthreads();

    // 3. GEMV del stream s, fila por fila: el lane j guarda el logit del canal c0 + j (mismo
    //    reparto de k por lane y mismas mariposas xor que SK-41bf). Las filas de up pasan a fp32
    //    una vez (64 registros) y no en cada fila de token.
    float w[8][8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw[j]);
#pragma unroll
        for (int i = 0; i < 8; ++i) w[j][i] = __bfloat162float(hw[i]);
    }
#pragma unroll 1
    for (unsigned t = 0; t < tn; ++t) {
        const float4 a0 = act[t][lane * 2], a1 = act[t][lane * 2 + 1];
        const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        float gs = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = __fmaf_rn(w[j][i], a[i], acc);
#pragma unroll
            for (int m = 16; m; m >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, m));
            gs = lane == j ? acc : gs;
        }
        if (lane < 8) lg[t][s][lane] = gs;
    }
    __syncthreads();

    // 4. compuertas: (fila, stream, canal) = q / 32, (q / 8) % 4, q % 8
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const unsigned q = th + 128 * r;
        if (q < tn * 32) {
            float* p = &lg[q / 32][(q / 8) % 4][q % 8];
            *p = rec_det(__fadd_rn(1.f, exp_det(-*p)));
        }
    }
    __syncthreads();

    // 5. epilogo: promedio de los 4 streams y bf16, un canal de una fila por hilo
    if (te < tn) {
        float m = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) m = __fmaf_rn(lg[te][q][je], x[q], m);
        ent[(size_t)(t0 + te) * 2048 + c0 + je] = __float2bfloat16_rn(__fmul_rn(m, 0.25f));
    }
}
