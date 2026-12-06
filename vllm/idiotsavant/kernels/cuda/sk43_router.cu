// SK-43: router del MoE de Qwen4 en UN lanzamiento (ANALISIS 11.3, paso 1).
//
// Reemplaza a la GEMV del router (y la de la compuerta del experto compartido), a topk_softmax y a
// los dos lanzamientos de moe_align_block_size. Deja listo lo que piden los dos lanzamientos
// moe_wna16_marlin_gemm con el experto compartido fundido como experto 256 (9 filas por token):
//   topk_ids   [M][9] int32   los 8 expertos elegidos, de mayor a menor logit, y 256 en el slot 8
//   topk_w     [M][9] fp32    softmax renormalizado sobre los 8 (norm_topk_prob) y, en el slot 8,
//                             sigmoid(x . w[256]): la compuerta del compartido, sin renormalizar
//   sorted_ids [4192] int32   indices planos fila*9 + slot agrupados por experto en bloques de 16;
//                             relleno = 9*M (lo que Marlin descarta: idx >= size_m * top_k)
//   expert_ids [262]  int32   experto de cada bloque de 16; -1 en los que sobran
//   npp        [1]    int32   filas con relleno (num_tokens_post_padded)
// Es lo que arma moe_align_block_size(topk_ids [M][9], block_size=16, num_experts=257), con las
// filas de cada experto en orden creciente de indice plano (upstream las deja en el orden en que
// ganan un atomicAdd). 16 es el bloque de Marlin MoE con entrada int8 a estos tamanos.
//
// Un fuente, una forma: 2048 de ancho, 256 expertos + la compuerta, top-8, hasta 36 filas (decode).
// Grilla (33, M), 256 hilos. Las filas son gridDim.y: no hay parametro M ni mascara de filas.
//
// Fase 1, todos los bloques (bx, fila): GEMV. Cada warp hace UN producto punto de 2048: el experto
//   e = bx*8 + warp (0..263; de 257 en adelante repiten la fila 256 y caen en columnas de lg que
//   nadie lee). Cada hilo tiene 64 valores consecutivos de x y de w (8 cargas de 16 bytes), fp16 ->
//   fp32 exacto, y 8 acumuladores fp32: acc[j] = x[j]*w[j] (exacto: 22 bits) y despues 7 fma.rn con
//   x[8i+j]*w[8i+j]. Suma en arbol de los 8 y reduccion del warp con shfl_xor (16, 8, 4, 2, 1), todo
//   con add.rn. Son operaciones IEEE en un orden fijo: los logits salen bit a bit iguales a los de la
//   emulacion (tools/idiotsavant/qwen4_looped/sk43_emu.py), sin depender de contracciones ni de
//   funciones aproximadas. Los productos son multiplos de 2^-48: no hay subnormales y ftz no cambia nada.
//   El hilo 0 de cada warp escribe los bits del logit en lg[fila][e].
// Paso de fase sin lanzamiento cooperativo: __threadfence + contador atomico por fila. El bloque que
//   lee 32 en cuenta[fila] es el ultimo de la fila y ve los 264 logits (patron threadFenceReduction).
// Fase 2, el ultimo bloque de cada fila: top-8 ENTERO. hilo = experto. Clave de 40 bits:
//   (logit como entero con el orden de fp32, con +0 = -0) << 8 | (255 - experto); rango = cuantas
//   claves son mayores (256 comparaciones u64 contra shared); los de rango < 8 se anotan en su slot.
//   La decision usa solo los logits: exp() no entra, y los empates van al indice menor.
//   Pesos, en los hilos 0-7: e_k = exp(l_k - l_0), suma en arbol de los 8, w_k = e_k / suma. Es el softmax
//   de 256 renormalizado sobre los 8 (el denominador de 256 se cancela). Compuerta: 1 / (1 + exp(-z)).
//   Escribe topk_ids y topk_w de la fila, y con el mismo patron (cuenta[36]) el ultimo de estos
//   bloques pasa a la fase 3.
// Fase 3, un solo bloque: indices ENTEROS, todo por conteo con cotas fijas y sin division.
//   a. los 288 pares (fila, slot < 8) a shared; los de filas >= M valen 0xFFFF
//   b. hilo = experto: cuantos pares lo eligen; relleno a 16 con (c + 15) & ~15. Y para los dos pares
//      de cada hilo, cuantos pares anteriores van al mismo experto (su lugar dentro del experto)
//   c. inicio del experto = suma de los rellenos de los expertos menores (256 sumas con mascara)
//   d. sorted e expert_ids se arman en shared (relleno, barrera, dispersion con posicion de descarte
//      para lo invalido) y se copian. Dos hilos escriben una misma posicion solo si es un descarte o
//      si escriben el mismo valor (los recortes con min y los bloques del compartido)
//   El compartido es el experto 256: M filas (fila*9 + 8) despues de todos los ruteados.
//
// El lanzador: 1 <= M <= 36; cuenta [37] int32 en CERO antes del primer lanzamiento (el kernel la
// deja en cero); lg [36*264] uint32 de trabajo; x y w alineados a 16 bytes. Con M > 36 es otro kernel.
// NaN en x o w: los expertos siguen saliendo distintos y los indices validos (la clave lleva el
// indice); los pesos salen NaN. No se pone en 0 como hace topk_softmax de vLLM.
//
// Estado: compila, ensambla para sm_86 y pasa la auditoria. El fuente, corrido en CPU con un hilo
// por hilo del bloque, da lo mismo que la emulacion. NO corrio en GPU: tests/idiotsavant/test_sk43.py.
//
// Punto flotante pactado (medido con tools/idiotsavant/ptx_sin_fp.py; f64 = 0):
//   PTX  aritmetica  87 = GEMV 76 (8 mul.rn + 56 fma.rn + 7 add.rn del arbol + 5 add.rn del warp)
//                    + pesos 7 (sub, mul por log2 e, ex2, 3 add de la suma de los 8, div)
//                    + compuerta 4 (mul por -log2 e, ex2, add 1, rcp)
//        conversion  128 x fp16 -> fp32 (64 de x, 64 de w)
//        movimiento  5 = la escritura del logit en lg, las 2 lecturas de s_sel_lb, la lectura del
//                    logit de la compuerta y la escritura de topk_w
//   SASS aritmetica  216 = 128 HADD2.F32 (la conversion fp16 -> fp32, que el SASS cuenta aca),
//                    GEMV 76 (56 FFMA, 8 FMUL, 12 FADD) y 12 de pesos y compuerta (5 FADD, 3 FMUL,
//                    2 MUFU.EX2, 2 MUFU.RCP: la division sale como reciproco por producto)
//   comparacion, tensor y division (entera): 0. El top-8 y los indices no tienen punto flotante.
// Control: los saltos son de papel del hilo (hilo 0, lane 0, hilos 0-8), de lazos de cota fija y
// los dos "soy el ultimo bloque" (el contador atomico). Ninguno depende de los logits.
// PTX-FP sk43_router: aritmetica=87 conversion=128 movimiento=5
// SASS-FP sk43_router: aritmetica=216 conversion=0
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" __global__ void __launch_bounds__(256)
sk43_router(const __half* __restrict__ x,        // [M][2048] fp16
            const __half* __restrict__ w,        // [257][2048] fp16: router (256) + compuerta
            unsigned* __restrict__ lg,           // [36][264] trabajo: bits fp32 de los logits
            int* __restrict__ cuenta,            // [37] trabajo: contadores, en cero
            int* __restrict__ topk_ids,          // [M][9]
            float* __restrict__ topk_w,          // [M][9]
            int* __restrict__ sorted_ids,        // [4192]
            int* __restrict__ expert_ids,        // [262]
            int* __restrict__ npp)               // [1]
{
    const unsigned tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const unsigned fila = blockIdx.y, M = gridDim.y;
    __shared__ int s_ord;

    // ---- fase 1: un producto punto de 2048 por warp, acumulado en fp32 --------------------------
    {
        const unsigned e = blockIdx.x * 8u + wid;
        const __half* xp = x + (size_t)fila * 2048u + (lane << 6);
        const __half* wp = w + (size_t)min(e, 256u) * 2048u + (lane << 6);
        uint4 x4[8], w4[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x4[i] = *reinterpret_cast<const uint4*>(xp + 8 * i);
            w4[i] = *reinterpret_cast<const uint4*>(wp + 8 * i);
        }
        const __half* xh = reinterpret_cast<const __half*>(x4);
        const __half* wh = reinterpret_cast<const __half*>(w4);
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[j] = __fmul_rn(__half2float(xh[j]), __half2float(wh[j]));
#pragma unroll
        for (int i = 1; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = __fmaf_rn(__half2float(xh[8 * i + j]), __half2float(wh[8 * i + j]), acc[j]);
        float s = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), __fadd_rn(acc[2], acc[3])),
                            __fadd_rn(__fadd_rn(acc[4], acc[5]), __fadd_rn(acc[6], acc[7])));
#pragma unroll
        for (int m = 16; m > 0; m >>= 1)
            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, m));
        if (lane == 0) lg[fila * 264u + e] = __float_as_uint(s);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_ord = atomicAdd(cuenta + fila, 1);
    __syncthreads();
    if (s_ord != 32) return;

    // ---- fase 2: el ultimo bloque de la fila elige los 8 y calcula los pesos ---------------------
    __shared__ unsigned long long s_clave[256];
    __shared__ unsigned s_sel_id[9], s_sel_lb[9];          // el 8 es el descarte
    {
        const unsigned lb = lg[fila * 264u + tid];
        const unsigned sg = (unsigned)((int)lb >> 31);
        const unsigned clave32 = (((lb & 0x7fffffffu) ^ sg) - sg) ^ 0x80000000u;
        const unsigned long long clave = ((unsigned long long)clave32 << 8) | (255u - tid);
        s_clave[tid] = clave;
        __syncthreads();
        unsigned rango = 0;
#pragma unroll 8
        for (int j = 0; j < 256; ++j)
            rango += (unsigned)(s_clave[j] > clave);
        const unsigned slot = min(rango, 8u);
        s_sel_id[slot] = tid;
        s_sel_lb[slot] = lb;
        __syncthreads();

        const unsigned k = min(tid, 8u);
        const float ek = __expf(__uint_as_float(s_sel_lb[k]) - __uint_as_float(s_sel_lb[0]));
        float suma = ek;                                   // 4, 2, 1 no salen de los hilos 0-7
#pragma unroll
        for (int m = 4; m > 0; m >>= 1)
            suma = suma + __shfl_xor_sync(0xffffffffu, suma, m);
        const float peso = ek / suma;
        const float comp = 1.f / (1.f + __expf(-__uint_as_float(lg[fila * 264u + 256u])));
        const unsigned pb = tid < 8u ? __float_as_uint(peso) : __float_as_uint(comp);
        if (tid < 9u) {
            topk_ids[fila * 9u + tid] = (int)(tid < 8u ? s_sel_id[k] : 256u);
            topk_w[fila * 9u + tid] = __uint_as_float(pb);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        cuenta[fila] = 0;
        s_ord = atomicAdd(cuenta + 36, 1);
    }
    __syncthreads();
    if (s_ord != (int)M - 1) return;

    // ---- fase 3: el ultimo de esos bloques arma los indices de Marlin MoE -------------------------
    __shared__ unsigned short s_id[288];
    __shared__ unsigned short s_pad[256], s_ini[256];
    __shared__ unsigned short s_orden[4193];               // el 4192 es el descarte
    __shared__ short s_eid[263];                           // el 262 es el descarte
    const unsigned numel = M * 9u;
    const unsigned p0 = tid, p1 = min(tid + 256u, 287u);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned p = i ? p1 : p0;
        const unsigned rp = p >> 3;
        const unsigned id = (unsigned)topk_ids[min(rp, M - 1u) * 9u + (p & 7u)];
        s_id[p] = (unsigned short)(rp < M ? id : 0xFFFFu);
    }
    __syncthreads();
    const unsigned id0 = s_id[p0], id1 = s_id[p1];
    unsigned cnt = 0, rk0 = 0, rk1 = 0;
#pragma unroll 4
    for (int j = 0; j < 288; ++j) {
        const unsigned v = s_id[j];
        cnt += (unsigned)(v == tid);
        rk0 += (unsigned)(v == id0) & (unsigned)((unsigned)j < p0);
        rk1 += (unsigned)(v == id1) & (unsigned)((unsigned)j < p1);
    }
    s_pad[tid] = (unsigned short)((cnt + 15u) & ~15u);
#pragma unroll
    for (int i = 0; i < 17; ++i)
        s_orden[min(tid + 256u * i, 4191u)] = (unsigned short)numel;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        s_eid[min(tid + 256u * i, 261u)] = (short)-1;
    __syncthreads();
    unsigned ini = 0, tot = 0;
#pragma unroll 8
    for (int j = 0; j < 256; ++j) {
        const unsigned v = s_pad[j];
        tot += v;
        ini += v & (0u - (unsigned)((unsigned)j < tid));
    }
    s_ini[tid] = (unsigned short)ini;
    __syncthreads();
    const unsigned padm = (M + 15u) & ~15u;
    {
        const unsigned v0 = (p0 >> 3) < M, v1 = (p1 >> 3) < M, vc = tid < M;
        const unsigned d0 = s_ini[min(id0, 255u)] + rk0, d1 = s_ini[min(id1, 255u)] + rk1;
        s_orden[v0 ? d0 : 4192u] = (unsigned short)((p0 >> 3) * 9u + (p0 & 7u));
        s_orden[v1 ? d1 : 4192u] = (unsigned short)((p1 >> 3) * 9u + (p1 & 7u));
        s_orden[vc ? tot + tid : 4192u] = (unsigned short)(tid * 9u + 8u);
        const unsigned nb = (unsigned)s_pad[tid] >> 4, b0 = ini >> 4;
#pragma unroll
        for (unsigned i = 0; i < 3; ++i) {
            s_eid[i < nb ? b0 + i : 262u] = (short)tid;
            s_eid[i < (padm >> 4) ? (tot >> 4) + i : 262u] = (short)256;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 17; ++i) {
        const unsigned o = min(tid + 256u * i, 4191u);
        sorted_ids[o] = (int)s_orden[o];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned o = min(tid + 256u * i, 261u);
        expert_ids[o] = (int)s_eid[o];
    }
    if (tid == 0) {
        npp[0] = (int)(tot + padm);
        cuenta[36] = 0;
    }
}
