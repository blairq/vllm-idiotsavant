// SK-94: los expertos del MoE W4A8 del Qwen4 (gate_up y down) con 1 a 16 filas, suma ENTERA y una
// sola conversion por salida (VLLM_Q4_MOE_ENTERO, vllm/idiotsavant/moe_entero_q4.py). Copia propia de
// la instancia de moe_wna16_marlin_gemm que corre hoy (s8 x u4b8 -> bf16, grupo 128, bloque del MoE
// de 16); el Marlin de vLLM no se toca y sigue con mas de 16 filas. Lee los MISMOS pesos y escalas
// que Marlin (no hay reempaquetado ni memoria extra) y los indices del router (SK-43bf / SK-43bfm).
//
// FORMA-Q4: tp=2 filas=1-16 entrada=int8 estado=-
// FORMA tp: 2 (N de una placa: gate_up 2 x 256 = 512 columnas, down K = 256)
// FORMA dtype: entrada int8 [M, K] + escala fp32 [M] (SK-42bfr en gate_up, SK-23bf en down); pesos
//              uint4b8 grupo 128 en formato Marlin W4A8 [257, K/16, 2N] int32; escalas int16 sin signo
//              [257, K/128, N]; pesos del top-k fp32 [M] (solo down); salida bf16 [M * TOPK, N]
// FORMA filas: 1 a 16 filas de token (gate_up: M = T, TOPK = 9; down: M = 9 T, TOPK = 1)
// FORMA estado: ninguno (sin espacio de trabajo, sin memoria compartida, sin atomicas)
//
// La cuenta, por posicion valida p de un bloque del MoE (16 posiciones seguidas de `orden`, todas del
// experto e = eids[bloque]; p >= M * TOPK es relleno), con f = p / TOPK la fila de la entrada:
//
//   acc[n] = sum_{g < K/128} s16[e, g, n] * sum_{k en g} q[f, k] * (w4[e, k, n] - 8)       (ENTERO)
//   y[p, n] = bf16_rn( fp32_rn(acc[n]) * esc[f] )                                          (gate_up)
//   y[p, n] = bf16_rn( bf16_rn( fp32_rn(acc[n]) * esc[f] ) * bf16_rn(pesos[p]) )           (down)
//
// Por que da los bits que da: acc es una suma de enteros exacta (ver Cotas), asi que no depende del
// orden en que se sume, ni de que otras filas haya en el bloque, ni de la posicion de la fila, ni de
// la grilla; despues hay UNA conversion s64 -> fp32, un producto fp32 y un redondeo a bf16 (en down,
// otro producto y otro redondeo, los de __hmul), todos funcion solo de (acc, esc[f], pesos[p]). El
// valor de una fila depende solo de su q, su esc, su peso y los pesos de su experto.
//
// Contra Marlin (marlin_template.h, revisado en docs/idiotsavant/qwen4_looped/ptx/
// marlin_moe_wna16.md): la misma formula, pero Marlin corta K entre bloques de CUDA, pasa cada
// parcial a fp32, lo escala y suma los parciales en fp32 (el corte depende de cuantos bloques del MoE
// hay y de la grilla), y acumula los grupos en int32 (mad.lo.s32, envuelve). Con un solo corte y sin
// envolver, los mismos bits; en general difiere en el redondeo de esa suma fp32. Otra diferencia: aca
// el fp32 se compila con --use_fast_math (ptx_lab): acc * esc con ftz (un resultado subnormal va a 0).
//
// Trabajo: tarea = (bloque del MoE b, tramo cc de 32 columnas), con TODOS los grupos de K, hecha por
// UN warp: el warp global w = warp * bloques_de_la_grilla + blockIdx toma las tareas w, w + W, w + 2W...
// (W = 8 * bloques_de_la_grilla), cc = tarea % (N/32), b = tarea / (N/32) (potencias de 2: sin
// division). Con pocas tareas trabaja el warp 0 de cada bloque (uno por bloque de CUDA, repartido
// entre los SM). Cada salida la escribe un solo hilo de un solo warp: no hay reduccion entre warps
// ni bloques, ni barreras; si `orden` no repite posiciones (el router no las repite), no hay carreras.
// Las filas son el lado M de mma.sync.m16n8k32 s8: las 16 posiciones del bloque del MoE son las 16
// filas del mosaico; el relleno entra en cero y no se escribe.
//
// Pesos, escalas, fragmentos: los de sk60_gemv_w4a8.cu (formato de gptq_marlin_repack con is_a_8bit),
// por experto: uint4 en e * (K/32 * N) + kb * N + cc * 32 + lane; palabra b del lane i = columna
// cc*32 + 8b + i/4, nibbles = k kb*32 + {4t, 16+4t, 4t+1, 16+4t+1, ...}, t = i % 4; escalas en
// e * (K/128 * N) + gr * N + cc * 32 + 8t (shorts), palabra b: mitad baja la columna 8b + 2t, alta la
// 8b + 2t + 1. Fragmento A: a0 = q[fila g][kb*32 + 4t..], a1 = q[fila g+8][igual], a2 = q[fila g][kb*32
// + 16 + 4t..], a3 = q[fila g+8][igual] (g = i/4), leidos de memoria global (quedan en la L1).
// Fragmento C: c0, c1 = fila g, columnas 8b + 2t y 8b + 2t + 1; c2, c3 = fila g + 8.
//
// Cotas (para CUALQUIER int8 y cualquier escala de 16 bits sin signo):
//   por grupo  |sum q (w4 - 8)| <= 128 * 128 * 8 = 131072 < 2^31 (int32 de la mma, 4 bloques de K)
//   por escala producto ancho s32 x s32 -> s64: <= 131072 * 65535 < 2^33
//   suma       K/128 <= 16 grupos: < 2^37, en int64 (no envuelve nunca)
// Marlin (int32): la suma de grupos entra si 131072 * sum_g s16[g, n] < 2^31; el host informa al
// cargar, con los pesos y escalas reales, la cota 128 * sum_g s16[g, n] * sum_{k en g} |w4 - 8|.
//
// Lecturas: orden[0 .. 16 nb), eids[0 .. nb) con nb = min(npp / 16, 262) (262 * 16 = 4192, el largo
// de `orden` que arma el router); un experto fuera de 0..256 saltea el bloque. La fila 0 de q se lee
// tambien para las posiciones de relleno (enmascarada a cero): T >= 1.
//
// Punto flotante del contrato (por tarea, 16 filas x 2 columnas por hilo, la tarea en un lazo):
//   gate_up  16 s64 -> fp32, 16 productos por esc, 16 fp32 -> bf16
//   down     lo mismo, mas 2 fp32 -> bf16 (el peso de cada fila) y 16 productos de __hmul, que en
//            sm_86 es fma.rn.bf16 con -0: el producto exacto de dos bf16 redondeado UNA vez a bf16
//            (lo mismo que el fma.rn.bf16x2 de Marlin)
//   movimiento  esc y el peso de cada fila, de memoria global
// Medido con ptx_kernel_q4.py (08-12; ptxas sm_86: gate_up 128 registros, down 126, sin derrame ni
// shared). El SASS junta de a dos los fp32 -> bf16 (F2FP.BF16.PACK_AB) y los productos bf16 (HFMA2).
//
//
// gate_up con K partida entre los 8 warps (sk94_moe_entero_gu8; no la usa el modelo: solo la
// prueba de placa, con fino=True; 08-12 en la placa: los bits de gate_up con 1, 2, 3, 8 y 16 filas,
// 118 registros, 32 KB de compartida): una tarea por BLOQUE de CUDA. Cada warp
// hace 2 de los 16 grupos y deja sus 16 enteros int32 por hilo y por grupo en memoria compartida
// (red[16][32][16], 32 KB; cada hilo lee solo la columna de su lane); una barrera; despues el warp
// w suma los 16 grupos por su escala en int64 para la fila h = w / 4 y la palabra bb = w % 4 de su
// lane y escribe ese par de salidas; otra barrera antes de la tarea siguiente (la compartida se
// vuelve a usar). La suma es la misma suma entera en otro orden: los MISMOS bits que gate_up. Con
// pocas tareas (1 fila: 144) trabajan los 8 warps de cada bloque en vez de 1.
// Punto flotante por hilo: 2 s64 -> fp32, 2 productos, 2 fp32 -> bf16 (medido: SASS conversion=3).
//
//
// Los PESOS como operando A (sk94_moe_entero_gua, sk94_moe_entero_downa; no las usa el modelo
// todavia: solo las pruebas, con variante="a"). En mma.sync.m16n8k32 el operando A es de 16 x 32 y
// el B de 32 x 8. Arriba las filas de la entrada van en A (16 posiciones) y los pesos en B (8
// columnas por mma: 4 mma por bloque de K para las 32 columnas del tramo). Con 8 filas o menos,
// ningun experto tiene mas de 8 posiciones y la segunda mitad de su bloque del MoE es relleno: se
// dan vuelta los operandos, 16 COLUMNAS de pesos en A y 8 posiciones en B: 2 mma por bloque de K.
// El formato de Marlin sirve tal cual: la palabra b del uint4 del lane (g, t) tiene la columna 8b + g
// con k = 4t..4t+3 en los nibbles pares y 16+4t.. en los impares, que es justo un registro de A
// (fila g del mosaico) y el de 16 mas adelante. Mosaico m (0 o 1), filas 0-7 = columnas 8(2m) + g,
// filas 8-15 = columnas 8(2m + 1) + g:
//   a0 = bajos(w[2m]), a1 = bajos(w[2m + 1]), a2 = altos(w[2m]), a3 = altos(w[2m + 1])
//   b0 = q[fila de la posicion g][kb*32 + 4t..], b1 = q[igual][kb*32 + 16 + 4t..]
//   c0, c1 = columna 8(2m) + g, posiciones 2t y 2t + 1; c2, c3 = columna 8(2m + 1) + g
// Las escalas de las columnas 8bb + g estan en el uint4 de shorts 8 (g >> 1): palabra bb, mitad
// baja si g es par. Un bloque del MoE se hace por mitades (posiciones 0-7 y 8-15); una mitad sin
// ninguna posicion valida se saltea (voto del warp), asi que con 9 a 16 filas tambien da bien
// (4 mma por bloque de K, como arriba). Misma suma entera, misma conversion: los MISMOS bits que
// gate_up y down (demostrado sin placa en sk94_emu.py: `fragmentos`, que hace cada mma con la
// disposicion de fragmentos de la instruccion, contra la cuenta directa).
// Los pesos se leen de a 2 bloques de K con 2 de adelanto (16 registros en vez de 32) y hay 8
// acumuladores s64 y 8 s32 por hilo en vez de 16 y 16. Cada salida la escribe un solo hilo (16 bits).
// Con __launch_bounds__(256, 3) ptxas las deja en 80 registros sin derrame (08-12): entran 3
// bloques de 256 hilos por SM (la grilla la elige el que lanza; cualquiera da los mismos bits).
// Punto flotante por mitad: 8 s64 -> fp32, 8 productos, 8 fp32 -> bf16; en down 2 pesos y 8 __hmul.
//
// PTX-FP sk94_moe_entero_gu: aritmetica=16 conversion=32 movimiento=2
// PTX-FP sk94_moe_entero_down: aritmetica=32 conversion=34 movimiento=4
// PTX-FP sk94_moe_entero_gu8: aritmetica=2 conversion=4 movimiento=1
// PTX-FP sk94_moe_entero_gua: aritmetica=8 conversion=16 movimiento=2
// PTX-FP sk94_moe_entero_downa: aritmetica=16 conversion=18 movimiento=4
// SASS-FP sk94_moe_entero_gu: aritmetica=16 conversion=24
// SASS-FP sk94_moe_entero_down: aritmetica=24 conversion=29
// SASS-FP sk94_moe_entero_gu8: aritmetica=2 conversion=4
// SASS-FP sk94_moe_entero_gua: aritmetica=8 conversion=16
// SASS-FP sk94_moe_entero_downa: aritmetica=16 conversion=18

#include <cuda_bf16.h>
#include <stdint.h>

#define EXPERTOS 257
#define WARPS 8
#define BLOQUES_MAX 262

__device__ __forceinline__ int con_signo(unsigned v) {
    return (int)((v + 0x78787878u) ^ 0x80808080u);
}

__device__ __forceinline__ void mma_s8(int (&d)[4], int a0, int a1, int a2, int a3, int b0,
                                       int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 cargar(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// los 4 bloques de K de 32 del grupo gr, para este lane (we ya apunta al experto, tramo y lane)
template <int N>
__device__ __forceinline__ void pedir(uint4 (&b)[4], const uint4* __restrict__ we, int gr) {
#pragma unroll
    for (int j = 0; j < 4; ++j) b[j] = cargar(we + (size_t)(gr * 4 + j) * N);
}

// K, N: de la instancia. LOG_NCC = log2(N / 32). TOPK: posiciones por fila de la entrada.
// CON_PESO: multiplica la salida bf16 por bf16(pesos[p]) (el mul_topk_weights de Marlin).
template <int K, int N, int LOG_NCC, int TOPK, int CON_PESO>
__device__ __forceinline__ void cuerpo(const int8_t* __restrict__ q, const float* __restrict__ esc,
                                       const uint4* __restrict__ wq,
                                       const unsigned short* __restrict__ ws,
                                       const int* __restrict__ orden, const int* __restrict__ eids,
                                       const int* __restrict__ npp, const float* __restrict__ pesos,
                                       unsigned short* __restrict__ y, int M) {
    constexpr int GRUPOS = K / 128, NCC = N / 32;
    static_assert((1 << LOG_NCC) == NCC && K % 128 == 0 && N % 32 == 0, "forma");
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    if (M <= 0) return;
    const int nb = min(max(__ldg(npp) >> 4, 0), BLOQUES_MAX);
    const int tareas = nb << LOG_NCC;
    const int paso = (int)gridDim.x * WARPS;
    const unsigned validas = (unsigned)M * TOPK;

    for (int tarea = wp * (int)gridDim.x + (int)blockIdx.x; tarea < tareas; tarea += paso) {
        const int b = tarea >> LOG_NCC, cc = tarea & (NCC - 1);
        const int e = __ldg(eids + b);
        if ((unsigned)e >= EXPERTOS) continue;

        // las filas g y g + 8 del mosaico: posiciones del bloque del MoE
        int p[2], mk[2];
        const int* fa[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            p[h] = __ldg(orden + b * 16 + g + 8 * h);
            const bool v = (unsigned)p[h] < validas;
            mk[h] = v ? -1 : 0;
            const int f = v ? p[h] / TOPK : 0;
            fa[h] = reinterpret_cast<const int*>(q + (size_t)f * K);
        }

        const uint4* we = wq + (size_t)e * (K / 32 * N) + cc * 32 + lane;
        const unsigned short* se = ws + (size_t)e * (GRUPOS * N) + cc * 32 + 8 * t;

        uint4 b0[4], b1[4];
        pedir<N>(b0, we, 0);
        if constexpr (GRUPOS > 1) pedir<N>(b1, we, 1);

        long long acc[2][4][2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) acc[h][bb][0] = acc[h][bb][1] = 0;

#pragma unroll 1
        for (int gr = 0; gr < GRUPOS; ++gr) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(se + (size_t)gr * N));
            const unsigned sw[4] = {sv.x, sv.y, sv.z, sv.w};

            int c[4][4];
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) c[bb][0] = c[bb][1] = c[bb][2] = c[bb][3] = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = gr * 4 + j;
                const unsigned w[4] = {b0[j].x, b0[j].y, b0[j].z, b0[j].w};
                const int a0 = __ldg(fa[0] + kb * 8 + t) & mk[0];
                const int a2 = __ldg(fa[0] + kb * 8 + 4 + t) & mk[0];
                const int a1 = __ldg(fa[1] + kb * 8 + t) & mk[1];
                const int a3 = __ldg(fa[1] + kb * 8 + 4 + t) & mk[1];
#pragma unroll
                for (int bb = 0; bb < 4; ++bb)
                    mma_s8(c[bb], a0, a1, a2, a3, con_signo(w[bb] & 0x0F0F0F0Fu),
                           con_signo((w[bb] >> 4) & 0x0F0F0F0Fu));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) b0[j] = b1[j];
            if (gr + 2 < GRUPOS) pedir<N>(b1, we, gr + 2);

#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                const int s0 = (int)(sw[bb] & 0xFFFFu), s1 = (int)(sw[bb] >> 16);
                acc[0][bb][0] += (long long)c[bb][0] * s0;
                acc[0][bb][1] += (long long)c[bb][1] * s1;
                acc[1][bb][0] += (long long)c[bb][2] * s0;
                acc[1][bb][1] += (long long)c[bb][3] * s1;
            }
        }

        // salida: columnas cc*32 + 8bb + 2t y la siguiente, de las filas p[0] y p[1]
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (!mk[h]) continue;
            const float es = __ldg(esc + p[h] / TOPK);
            __nv_bfloat16 peso;
            if constexpr (CON_PESO) peso = __float2bfloat16_rn(__ldg(pesos + p[h]));
            unsigned* dst =
                reinterpret_cast<unsigned*>(y + (size_t)p[h] * N + cc * 32 + 2 * t);
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                unsigned par = 0;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    __nv_bfloat16 v =
                        __float2bfloat16_rn(__fmul_rn(__ll2float_rn(acc[h][bb][k]), es));
                    if constexpr (CON_PESO) v = __hmul(v, peso);
                    par |= (unsigned)__bfloat16_as_ushort(v) << (16 * k);
                }
                dst[4 * bb] = par;  // 8 bb columnas de 2 bytes
            }
        }
    }
}

// K partida entre los WARPS warps del bloque (ver la cabecera): una tarea por bloque de CUDA, los
// int32 de cada grupo a memoria compartida, una barrera, y la suma int64 por escala repartida entre
// los warps (fila h = warp / 4, palabra bb = warp % 4). Sin CON_PESO: es para gate_up.
template <int K, int N, int LOG_NCC, int TOPK>
__device__ __forceinline__ void cuerpo8(const int8_t* __restrict__ q, const float* __restrict__ esc,
                                        const uint4* __restrict__ wq,
                                        const unsigned short* __restrict__ ws,
                                        const int* __restrict__ orden, const int* __restrict__ eids,
                                        const int* __restrict__ npp, unsigned short* __restrict__ y,
                                        int M) {
    constexpr int GRUPOS = K / 128, NCC = N / 32, GPW = GRUPOS / WARPS;
    static_assert((1 << LOG_NCC) == NCC && K % 128 == 0 && N % 32 == 0, "forma");
    static_assert(GPW == 2 && GRUPOS == GPW * WARPS && WARPS == 8, "2 grupos por warp, 8 warps");
    __shared__ int red[GRUPOS][32][16];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    if (M <= 0) return;
    const int nb = min(max(__ldg(npp) >> 4, 0), BLOQUES_MAX);
    const int tareas = nb << LOG_NCC;
    const unsigned validas = (unsigned)M * TOPK;

    for (int tarea = (int)blockIdx.x; tarea < tareas; tarea += (int)gridDim.x) {
        const int b = tarea >> LOG_NCC, cc = tarea & (NCC - 1);
        const int e = __ldg(eids + b);
        if ((unsigned)e >= EXPERTOS) continue;  // igual para todo el bloque: sin barrera a medias

        int p[2], mk[2];
        const int* fa[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            p[h] = __ldg(orden + b * 16 + g + 8 * h);
            const bool v = (unsigned)p[h] < validas;
            mk[h] = v ? -1 : 0;
            const int f = v ? p[h] / TOPK : 0;
            fa[h] = reinterpret_cast<const int*>(q + (size_t)f * K);
        }

        const uint4* we = wq + (size_t)e * (K / 32 * N) + cc * 32 + lane;
        const unsigned short* se = ws + (size_t)e * (GRUPOS * N) + cc * 32 + 8 * t;

        uint4 bw[GPW][4];
#pragma unroll
        for (int i = 0; i < GPW; ++i) pedir<N>(bw[i], we, wp * GPW + i);

#pragma unroll
        for (int i = 0; i < GPW; ++i) {
            const int gr = wp * GPW + i;
            int c[4][4];
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) c[bb][0] = c[bb][1] = c[bb][2] = c[bb][3] = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = gr * 4 + j;
                const unsigned w[4] = {bw[i][j].x, bw[i][j].y, bw[i][j].z, bw[i][j].w};
                const int a0 = __ldg(fa[0] + kb * 8 + t) & mk[0];
                const int a2 = __ldg(fa[0] + kb * 8 + 4 + t) & mk[0];
                const int a1 = __ldg(fa[1] + kb * 8 + t) & mk[1];
                const int a3 = __ldg(fa[1] + kb * 8 + 4 + t) & mk[1];
#pragma unroll
                for (int bb = 0; bb < 4; ++bb)
                    mma_s8(c[bb], a0, a1, a2, a3, con_signo(w[bb] & 0x0F0F0F0Fu),
                           con_signo((w[bb] >> 4) & 0x0F0F0F0Fu));
            }
#pragma unroll
            for (int bb = 0; bb < 4; ++bb)
#pragma unroll
                for (int v = 0; v < 4; ++v) red[gr][lane][bb * 4 + v] = c[bb][v];
        }
        __syncthreads();

        // este warp: la fila h del mosaico (g o g + 8) y la palabra bb; c[bb][2h], c[bb][2h + 1]
        // (ph y mkh por seleccion: con p[h] y mk[h] el compilador dejaba los dos arreglos en la pila)
        const int h = wp >> 2, bb = wp & 3;
        const int ph = h ? p[1] : p[0], mkh = h ? mk[1] : mk[0];
        if (mkh) {
            long long a0 = 0, a1 = 0;
#pragma unroll
            for (int gr = 0; gr < GRUPOS; ++gr) {
                const unsigned s =
                    __ldg(reinterpret_cast<const unsigned*>(se + (size_t)gr * N) + bb);
                a0 += (long long)red[gr][lane][bb * 4 + 2 * h] * (int)(s & 0xFFFFu);
                a1 += (long long)red[gr][lane][bb * 4 + 2 * h + 1] * (int)(s >> 16);
            }
            const float es = __ldg(esc + ph / TOPK);
            unsigned* dst =
                reinterpret_cast<unsigned*>(y + (size_t)ph * N + cc * 32 + 2 * t);
            const unsigned lo =
                __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__ll2float_rn(a0), es)));
            const unsigned hi =
                __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__ll2float_rn(a1), es)));
            dst[4 * bb] = lo | (hi << 16);
        }
        __syncthreads();  // la compartida se vuelve a escribir en la tarea siguiente
    }
}

// Los PESOS como operando A (ver la cabecera): por mitad del bloque del MoE (8 posiciones), dos mma
// por bloque de K para las 32 columnas del tramo. U = bloques de K por lectura adelantada (los
// pesos de la unidad siguiente quedan pedidos mientras se hace la actual).
template <int K, int N, int LOG_NCC, int TOPK, int CON_PESO, int U>
__device__ __forceinline__ void cuerpo_a(const int8_t* __restrict__ q, const float* __restrict__ esc,
                                         const uint4* __restrict__ wq,
                                         const unsigned short* __restrict__ ws,
                                         const int* __restrict__ orden, const int* __restrict__ eids,
                                         const int* __restrict__ npp,
                                         const float* __restrict__ pesos,
                                         unsigned short* __restrict__ y, int M) {
    constexpr int GRUPOS = K / 128, NCC = N / 32, UPG = 4 / U, UNIDADES = K / 32 / U;
    static_assert((1 << LOG_NCC) == NCC && K % 128 == 0 && N % 32 == 0, "forma");
    static_assert(U * UPG == 4 && UNIDADES >= 2, "U = 1, 2 o 4 bloques de K por lectura");
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    if (M <= 0) return;
    const int nb = min(max(__ldg(npp) >> 4, 0), BLOQUES_MAX);
    const int tareas = nb << LOG_NCC;
    const int paso = (int)gridDim.x * WARPS;
    const unsigned validas = (unsigned)M * TOPK;

    for (int tarea = wp * (int)gridDim.x + (int)blockIdx.x; tarea < tareas; tarea += paso) {
        const int b = tarea >> LOG_NCC, cc = tarea & (NCC - 1);
        const int e = __ldg(eids + b);
        if ((unsigned)e >= EXPERTOS) continue;
        const uint4* we = wq + (size_t)e * (K / 32 * N) + cc * 32 + lane;
        // las escalas de las columnas 8bb + g: un uint4, palabra bb, mitad baja si g es par
        const uint4* se = reinterpret_cast<const uint4*>(ws + (size_t)e * (GRUPOS * N) + cc * 32 +
                                                         8 * (g >> 1));
        const int corre = 16 * (g & 1);

#pragma unroll 1
        for (int mitad = 0; mitad < 2; ++mitad) {
            const int* ob = orden + b * 16 + mitad * 8;
            // operando B: la posicion g de la mitad (columna g del mosaico), k de este hilo
            const int pg = __ldg(ob + g);
            const bool vg = (unsigned)pg < validas;
            if (!__any_sync(0xFFFFFFFFu, vg)) continue;  // igual para todo el warp
            const int mkg = vg ? -1 : 0;
            const int* fa = reinterpret_cast<const int*>(q + (size_t)(vg ? pg / TOPK : 0) * K);

            uint4 w0[U], w1[U];
#pragma unroll
            for (int j = 0; j < U; ++j) {
                w0[j] = cargar(we + (size_t)j * N);
                w1[j] = cargar(we + (size_t)(U + j) * N);
            }

            long long acc[4][2];  // [columna 8bb + g][posicion 2t + k]
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) acc[bb][0] = acc[bb][1] = 0;

#pragma unroll 1
            for (int gr = 0; gr < GRUPOS; ++gr) {
                const uint4 sv = __ldg(se + (size_t)gr * (N / 8));
                int c[2][4];
#pragma unroll
                for (int m = 0; m < 2; ++m) c[m][0] = c[m][1] = c[m][2] = c[m][3] = 0;
#pragma unroll
                for (int u = 0; u < UPG; ++u) {
                    const int un = gr * UPG + u;
#pragma unroll
                    for (int j = 0; j < U; ++j) {
                        const int kb = un * U + j;
                        const int b0 = __ldg(fa + kb * 8 + t) & mkg;
                        const int b1 = __ldg(fa + kb * 8 + 4 + t) & mkg;
                        const uint4 w = w0[j];
                        // filas 0-7 del mosaico: columnas 8bb + g; filas 8-15: 8(bb + 1) + g
                        mma_s8(c[0], con_signo(w.x & 0x0F0F0F0Fu), con_signo(w.y & 0x0F0F0F0Fu),
                               con_signo((w.x >> 4) & 0x0F0F0F0Fu),
                               con_signo((w.y >> 4) & 0x0F0F0F0Fu), b0, b1);
                        mma_s8(c[1], con_signo(w.z & 0x0F0F0F0Fu), con_signo(w.w & 0x0F0F0F0Fu),
                               con_signo((w.z >> 4) & 0x0F0F0F0Fu),
                               con_signo((w.w >> 4) & 0x0F0F0F0Fu), b0, b1);
                    }
#pragma unroll
                    for (int j = 0; j < U; ++j) w0[j] = w1[j];
                    if (un + 2 < UNIDADES) {
#pragma unroll
                        for (int j = 0; j < U; ++j)
                            w1[j] = cargar(we + (size_t)((un + 2) * U + j) * N);
                    }
                }
                const unsigned sw[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int s0 = (int)((sw[2 * m] >> corre) & 0xFFFFu);
                    const int s1 = (int)((sw[2 * m + 1] >> corre) & 0xFFFFu);
                    acc[2 * m][0] += (long long)c[m][0] * s0;
                    acc[2 * m][1] += (long long)c[m][1] * s0;
                    acc[2 * m + 1][0] += (long long)c[m][2] * s1;
                    acc[2 * m + 1][1] += (long long)c[m][3] * s1;
                }
            }

            // salida: posiciones 2t y 2t + 1 de la mitad, columnas cc*32 + 8bb + g
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int p = __ldg(ob + 2 * t + k);
                if ((unsigned)p >= validas) continue;
                const float es = __ldg(esc + p / TOPK);
                __nv_bfloat16 peso;
                if constexpr (CON_PESO) peso = __float2bfloat16_rn(__ldg(pesos + p));
                unsigned short* dst = y + (size_t)p * N + cc * 32 + g;
#pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    __nv_bfloat16 v =
                        __float2bfloat16_rn(__fmul_rn(__ll2float_rn(acc[bb][k]), es));
                    if constexpr (CON_PESO) v = __hmul(v, peso);
                    dst[8 * bb] = __bfloat16_as_ushort(v);
                }
            }
        }
    }
}

// Comun: q int8 [M, K] contiguo, alineado a 4 bytes; esc fp32 [M]; wq pesos Marlin W4A8 de los 257
// expertos [257, K/16, 2N] int32, alineado a 16 bytes; ws escalas [257, K/128, N] de 16 bits, alineado
// a 16 bytes; orden int32 [>= 4192] (posiciones p = fila * TOPK + slot, relleno >= M * TOPK), eids
// int32 [>= 262] y npp int32 [1] del router; y bf16 [M * TOPK, N] contiguo: se escriben solo las
// filas de las posiciones validas. Grilla: (G, 1) con 256 hilos; cualquier G >= 1 da los mismos bits.
//
// gate_up: K = 2048, N = 512, TOPK = 9; M = T filas de token.
extern "C" __global__ void __launch_bounds__(WARPS * 32, 2)
sk94_moe_entero_gu(const int8_t* __restrict__ q, const float* __restrict__ esc,
                   const uint4* __restrict__ wq, const unsigned short* __restrict__ ws,
                   const int* __restrict__ orden, const int* __restrict__ eids,
                   const int* __restrict__ npp, unsigned short* __restrict__ y, int M) {
    cuerpo<2048, 512, 4, 9, 0>(q, esc, wq, ws, orden, eids, npp, nullptr, y, M);
}

// gate_up con K partida entre los 8 warps: mismos argumentos y mismos bits que sk94_moe_entero_gu.
extern "C" __global__ void __launch_bounds__(WARPS * 32, 2)
sk94_moe_entero_gu8(const int8_t* __restrict__ q, const float* __restrict__ esc,
                    const uint4* __restrict__ wq, const unsigned short* __restrict__ ws,
                    const int* __restrict__ orden, const int* __restrict__ eids,
                    const int* __restrict__ npp, unsigned short* __restrict__ y, int M) {
    cuerpo8<2048, 512, 4, 9>(q, esc, wq, ws, orden, eids, npp, y, M);
}

// down: K = 256, N = 2048, TOPK = 1; M = 9 T filas (una por posicion); pesos fp32 [M] (topk_w).
extern "C" __global__ void __launch_bounds__(WARPS * 32, 2)
sk94_moe_entero_down(const int8_t* __restrict__ q, const float* __restrict__ esc,
                     const uint4* __restrict__ wq, const unsigned short* __restrict__ ws,
                     const int* __restrict__ orden, const int* __restrict__ eids,
                     const int* __restrict__ npp, const float* __restrict__ pesos,
                     unsigned short* __restrict__ y, int M) {
    cuerpo<256, 2048, 6, 1, 1>(q, esc, wq, ws, orden, eids, npp, pesos, y, M);
}

// gate_up y down con los pesos como operando A: mismos argumentos y mismos bits que las de arriba.
extern "C" __global__ void __launch_bounds__(WARPS * 32, 3)
sk94_moe_entero_gua(const int8_t* __restrict__ q, const float* __restrict__ esc,
                    const uint4* __restrict__ wq, const unsigned short* __restrict__ ws,
                    const int* __restrict__ orden, const int* __restrict__ eids,
                    const int* __restrict__ npp, unsigned short* __restrict__ y, int M) {
    cuerpo_a<2048, 512, 4, 9, 0, 2>(q, esc, wq, ws, orden, eids, npp, nullptr, y, M);
}

extern "C" __global__ void __launch_bounds__(WARPS * 32, 3)
sk94_moe_entero_downa(const int8_t* __restrict__ q, const float* __restrict__ esc,
                      const uint4* __restrict__ wq, const unsigned short* __restrict__ ws,
                      const int* __restrict__ orden, const int* __restrict__ eids,
                      const int* __restrict__ npp, const float* __restrict__ pesos,
                      unsigned short* __restrict__ y, int M) {
    cuerpo_a<256, 2048, 6, 1, 1, 2>(q, esc, wq, ws, orden, eids, npp, pesos, y, M);
}
