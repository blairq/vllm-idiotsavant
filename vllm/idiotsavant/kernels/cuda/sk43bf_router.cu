// SK-43bf: copia bf16 de SK-43 (sk43_router.cu) para el modelo servido en bf16. SK-43 queda como
// esta, para la ruta fp16.
//
// Router del MoE de Qwen4 en UN lanzamiento: la GEMV del router (256 expertos) y la de la compuerta
// del experto compartido, el top-8, los pesos y los indices que piden los dos moe_wna16_marlin_gemm
// con el compartido fundido como experto 256 (9 filas por token):
//   topk_ids   [M][9] int32   los 8 expertos elegidos, de mayor a menor logit, y 256 en el slot 8
//   topk_w     [M][9] fp32    softmax renormalizado sobre los 8 (norm_topk_prob) y, en el slot 8,
//                             sigmoide(logit de la compuerta), sin renormalizar
//   sorted_ids [4192] int32   indices planos fila*9 + slot agrupados por experto en bloques de B;
//                             relleno = 9*M (Marlin descarta idx >= size_m * top_k)
//   expert_ids [272]  int32   experto de cada bloque de B
//   npp        [1]    int32   filas con relleno (num_tokens_post_padded)
// Es lo que arma moe_align_block_size(topk_ids [M][9], B, 257), con las filas de cada experto en
// orden creciente de indice plano (upstream las deja en el orden en que ganan un atomicAdd: Marlin
// calcula cada fila por separado, el orden dentro del experto no cambia el resultado). B = 1 << lb:
// 8 con entrada bf16, 16 con entrada int8 (la regla de fused_marlin_moe a estos tamanos). Solo se
// escriben las posiciones validas: sorted_ids[0, npp) y expert_ids[0, npp / B), que es lo que
// lee Marlin; el resto del buffer queda como estaba.
//
// Que cambia contra SK-43:
//   * x y w son bf16 (bits en uint16). bf16 -> fp32 es poner los 16 bits arriba: un corrimiento o
//     una mascara entera, sin cvt ni HADD2.F32.
//   * El logit se redondea a bf16 (al par, en entero) antes de elegir: es lo que hace el fork, donde
//     el router (ReplicatedLinear) devuelve bf16 y topk_softmax elige sobre eso. Con eso los empates
//     de bf16 se resuelven igual que alla (gana el indice menor) y los pesos salen de los mismos
//     logits. La compuerta del compartido tambien: shared_expert_gate devuelve bf16.
//   * La clave del top-8 es de 24 bits (16 del logit bf16 con el orden de fp32 y +0 = -0, 8 del
//     indice invertido): comparaciones u32, no u64.
//   * Pesos y compuerta con exp_det y rec_det (las de sk40b / sk41bf): solo fma/mul/add IEEE, sin
//     MUFU. topk_w queda bit a bit igual a la emulacion, sin tolerancia.
//   * Los ultimos bloques leen lg y topk_ids con ld.global.cg (__ldcg, sin pasar por la L1): las
//     filas de lg (1056 bytes) comparten lineas de 128 bytes, y una lectura normal podia servir una
//     linea vieja que otro bloque del mismo SM dejo en su L1. Y un __threadfence despues de ganar el
//     contador (adquirir), no solo antes de sumarlo (liberar).
//   * El tamano de bloque B entra como parametro (lb) y el compartido puede ocupar hasta 5 bloques.
//
// Un fuente, una forma: 2048 de ancho, 256 expertos + la compuerta, top-8, de 1 a 36 filas.
// Grilla (33, M), 256 hilos. Las filas son gridDim.y.
//
// Fase 1, todos los bloques (bx, fila): GEMV. Cada warp hace UN producto punto de 2048: el experto
//   e = bx*8 + warp (0..263; de 257 en adelante repiten la fila 256 y caen en columnas de lg que
//   nadie lee). Cada hilo tiene 64 valores consecutivos de x y de w (8 cargas de 16 bytes) y 8
//   acumuladores fp32: acc[j] = x[j]*w[j] (mul.rn) y despues 7 fma.rn con x[8i+j]*w[8i+j]. Suma en
//   arbol de los 8 y reduccion del warp con shfl_xor (16, 8, 4, 2, 1), con add.rn. Operaciones IEEE
//   en orden fijo (con ftz, por --use_fast_math): bit a bit iguales a la emulacion
//   (tools/idiotsavant/qwen4_looped/sk43bf_emu.py). El hilo 0 del warp escribe el logit redondeado a
//   bf16 (como bits de fp32) en lg[fila][e].
// Paso de fase sin lanzamiento cooperativo: __threadfence + contador atomico por fila; el bloque que
//   lee gridDim.x - 1 es el ultimo de la fila y ve los 264 logits (patron threadFenceReduction).
// Fase 2, el ultimo bloque de cada fila: top-8 ENTERO. hilo = experto; rango = cuantas claves son
//   mayores (256 comparaciones u32 contra shared); los de rango < 8 se anotan en su slot. exp no
//   entra en la decision. Pesos, en el warp 0 (lanes 0-7): e_k = exp_det(l_k - l_0), suma en arbol
//   de los 8 (xor 4, 2, 1), w_k = e_k * rec_det(suma) (suma >= e_0 = 1). Es el softmax de 256
//   renormalizado sobre los 8: el denominador de 256 se cancela. Compuerta: rec_det(1 + exp_det(-z));
//   el cambio de signo es un xor entero del bit de signo. Escribe topk_ids y topk_w de la fila, y
//   con el mismo patron (cuenta[36]) el ultimo de estos bloques pasa a la fase 3.
// Fase 3, un solo bloque: indices ENTEROS, por conteo con cotas fijas y sin division (igual a SK-43
//   con B variable).
//
// El lanzador: 1 <= M <= 36; cuenta [37] int32 en CERO antes del primer lanzamiento (el kernel la
// deja en cero); lg [36*264] uint32 de trabajo; x (paso sx en elementos, multiplo de 8) y w alineados
// a 16 bytes; lb = 3 o 4. Los buffers de trabajo se comparten entre lanzamientos en el mismo stream:
// dos lanzamientos concurrentes (dos streams) con el mismo lg/cuenta se pisan.
// NaN en un logit: la clave lo pone arriba de todo (como un numero enorme) y los indices siguen
// siendo validos y distintos; los pesos salen NaN. topk_softmax de vLLM lo pone en 0. No se
// emparejo ese caso.
//
// Punto flotante del contrato (medido con tools/idiotsavant/ptx_sin_fp.py --detalle; f64 = 0):
//   PTX  aritmetica 122 = GEMV 76 (8 mul + 56 fma + 7 add del arbol + 5 add del warp)
//                    + pesos y compuerta 6 (sub l_k - l_0, 3 add de la suma de los 8, mul
//                      e_k * rec, add 1 + exp)
//                    + 2 exp_det x 13 (max, min, mul por log2 e, 9 fma, mul por 2^k)
//                    + 2 rec_det x 7 (neg y 6 fma). Sin ex2, rcp ni div: MUFU = 0.
//        conversion   4 = cvt.rni y cvt.rzi de k en cada exp_det. La de x y w es entera.
//        movimiento  15 = 12 constantes de exp_det, 2 lecturas de s_sel_lb y la escritura de
//                    topk_w
//   SASS aritmetica 121 = 86 FFMA, 13 FMUL, 18 FADD, 4 FMNMX (el neg entra en la FFMA)
//        conversion   4 = 2 FRND y 2 F2I.NTZ de exp_det
//   comparacion, tensor y division (entera): 0. El top-8 y los indices no tienen punto flotante.
// Control: los saltos son de papel del hilo (warp 0, lane 0, lanes 0-8), de lazos de cota fija, de
// los "soy el ultimo bloque" y de las posiciones validas de la salida. Ninguno depende del valor de
// un logit.
// PTX-FP sk43bf_router: aritmetica=122 conversion=4 movimiento=15
// SASS-FP sk43bf_router: aritmetica=121 conversion=4
#include <stdint.h>

// exp(t) con operaciones IEEE: t = k ln2 + r, 2^k por el polinomio de Taylor de grado 7 en r.
// Copia de sk41bf_hc_compuerta.cu. |t| <= 80: ni desborde ni subnormales.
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

// 1/d para d >= 1: semilla por resta de bits (error 5 %) y 3 pasos de Newton. Copia de sk41bf.
__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.f), y);
    return y;
}

// Elemento i (constante tras desenrollar) de 8 palabras con 16 bf16: bf16 -> fp32 en entero.
__device__ __forceinline__ float bf(const unsigned* u, int i) {
    const unsigned v = u[i >> 1];
    return __uint_as_float((i & 1) ? (v & 0xffff0000u) : (v << 16));
}

#define FILAS_MAX 36u
#define ANCHO_LG 264u
#define CAP_ORDEN 4192u
#define CAP_EID 272u

extern "C" __global__ void __launch_bounds__(256)
sk43bf_router(const unsigned short* __restrict__ x,  // [M][sx] bf16, se leen 2048 columnas
              int sx,
              const unsigned short* __restrict__ w,  // [257][2048] bf16: router (256) + compuerta
              unsigned* __restrict__ lg,             // [36][264] trabajo: logits bf16 como fp32
              int* __restrict__ cuenta,              // [37] trabajo: contadores, en cero
              int* __restrict__ topk_ids,            // [M][9]
              float* __restrict__ topk_w,            // [M][9]
              int* __restrict__ sorted_ids,          // [4192]
              int* __restrict__ expert_ids,          // [272]
              int* __restrict__ npp,                 // [1]
              int lb)                                // log2 del bloque de Marlin: 3 o 4
{
    const unsigned tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const unsigned fila = blockIdx.y, M = gridDim.y;
    __shared__ int s_ord;

    // ---- fase 1: un producto punto de 2048 por warp, acumulado en fp32 --------------------------
    {
        const unsigned e = blockIdx.x * 8u + wid;
        const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)fila * (unsigned)sx + (lane << 6));
        const uint4* wp = reinterpret_cast<const uint4*>(w + (size_t)min(e, 256u) * 2048u + (lane << 6));
        uint4 x4[8], w4[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x4[i] = xp[i];
            w4[i] = wp[i];
        }
        const unsigned* xu = reinterpret_cast<const unsigned*>(x4);
        const unsigned* wu = reinterpret_cast<const unsigned*>(w4);
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __fmul_rn(bf(xu, j), bf(wu, j));
#pragma unroll
        for (int i = 1; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = __fmaf_rn(bf(xu, 8 * i + j), bf(wu, 8 * i + j), acc[j]);
        float s = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), __fadd_rn(acc[2], acc[3])),
                            __fadd_rn(__fadd_rn(acc[4], acc[5]), __fadd_rn(acc[6], acc[7])));
#pragma unroll
        for (int m = 16; m > 0; m >>= 1)
            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, m));
        // fp32 -> bf16 al par, en entero, y de vuelta a fp32 (los 16 bits de abajo en cero).
        const unsigned b = __float_as_uint(s);
        if (lane == 0) lg[fila * ANCHO_LG + e] = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_ord = atomicAdd(cuenta + fila, 1);
    __syncthreads();
    if (s_ord != (int)gridDim.x - 1) return;
    __threadfence();

    // ---- fase 2: el ultimo bloque de la fila elige los 8 y calcula los pesos ---------------------
    __shared__ unsigned s_clave[256];
    __shared__ unsigned s_sel_id[9], s_sel_lb[9];          // el 8 es el descarte
    {
        const unsigned lb32 = __ldcg(lg + fila * ANCHO_LG + tid);
        const unsigned h = lb32 >> 16;
        const unsigned mag = h & 0x7fffu;
        const unsigned neg = 0u - (h >> 15);                // 0 o 0xffffffff
        const unsigned orden16 = ((mag ^ neg) - neg) + 0x8000u;   // +mag o -mag, corrido
        const unsigned clave = ((orden16 & 0xffffu) << 8) | (255u - tid);
        s_clave[tid] = clave;
        __syncthreads();
        unsigned rango = 0;
#pragma unroll 8
        for (int j = 0; j < 256; ++j) rango += (unsigned)(s_clave[j] > clave);
        const unsigned slot = min(rango, 8u);
        s_sel_id[slot] = tid;
        s_sel_lb[slot] = lb32;
        __syncthreads();

        if (wid == 0) {
            const unsigned k = min(lane, 8u);
            const float l0 = __uint_as_float(s_sel_lb[0]);
            const float ek = exp_det(__fsub_rn(__uint_as_float(s_sel_lb[k]), l0));
            float suma = ek;                                // 4, 2, 1 no salen de los lanes 0-7
#pragma unroll
            for (int m = 4; m > 0; m >>= 1)
                suma = __fadd_rn(suma, __shfl_xor_sync(0xffffffffu, suma, m));
            const float peso = __fmul_rn(ek, rec_det(suma));
            const unsigned zb = __ldcg(lg + fila * ANCHO_LG + 256u) ^ 0x80000000u;   // -z
            const float comp = rec_det(__fadd_rn(1.f, exp_det(__uint_as_float(zb))));
            const unsigned pb = lane < 8u ? __float_as_uint(peso) : __float_as_uint(comp);
            if (lane < 9u) {
                topk_ids[fila * 9u + lane] = (int)(lane < 8u ? s_sel_id[k] : 256u);
                reinterpret_cast<unsigned*>(topk_w)[fila * 9u + lane] = pb;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        cuenta[fila] = 0;
        s_ord = atomicAdd(cuenta + FILAS_MAX, 1);
    }
    __syncthreads();
    if (s_ord != (int)M - 1) return;
    __threadfence();

    // ---- fase 3: el ultimo de esos bloques arma los indices de Marlin MoE -------------------------
    __shared__ unsigned short s_id[288];
    __shared__ unsigned short s_pad[256], s_ini[256];
    __shared__ unsigned short s_orden[CAP_ORDEN + 1];      // el ultimo es el descarte
    __shared__ short s_eid[CAP_EID + 1];                   // el ultimo es el descarte
    const unsigned B = 1u << lb, mB = 0u - B;
    const unsigned numel = M * 9u;
    const unsigned p0 = tid, p1 = min(tid + 256u, 287u);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned p = i ? p1 : p0;
        const unsigned rp = p >> 3;
        const unsigned id = (unsigned)__ldcg(topk_ids + min(rp, M - 1u) * 9u + (p & 7u));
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
    s_pad[tid] = (unsigned short)((cnt + B - 1u) & mB);
#pragma unroll
    for (int i = 0; i < 17; ++i)
        s_orden[min(tid + 256u * i, CAP_ORDEN - 1u)] = (unsigned short)numel;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        s_eid[min(tid + 256u * i, CAP_EID - 1u)] = (short)-1;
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
    const unsigned padm = (M + B - 1u) & mB;
    const unsigned total = tot + padm;
    {
        const unsigned v0 = (p0 >> 3) < M, v1 = (p1 >> 3) < M, vc = tid < M;
        const unsigned d0 = s_ini[min(id0, 255u)] + rk0, d1 = s_ini[min(id1, 255u)] + rk1;
        s_orden[v0 ? d0 : CAP_ORDEN] = (unsigned short)((p0 >> 3) * 9u + (p0 & 7u));
        s_orden[v1 ? d1 : CAP_ORDEN] = (unsigned short)((p1 >> 3) * 9u + (p1 & 7u));
        s_orden[vc ? tot + tid : CAP_ORDEN] = (unsigned short)(tid * 9u + 8u);
        const unsigned nb = (unsigned)s_pad[tid] >> lb, b0 = ini >> lb;
        const unsigned nbm = padm >> lb, bm = tot >> lb;
#pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            s_eid[i < nb ? b0 + i : CAP_EID] = (short)tid;
            s_eid[i < nbm ? bm + i : CAP_EID] = (short)256;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 17; ++i) {
        const unsigned o = tid + 256u * i;
        if (o < total) sorted_ids[o] = (int)s_orden[o];
    }
    const unsigned nbt = total >> lb;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned o = tid + 256u * i;
        if (o < nbt) expert_ids[o] = (int)s_eid[o];
    }
    if (tid == 0) {
        npp[0] = (int)total;
        cuenta[FILAS_MAX] = 0;
    }
}
