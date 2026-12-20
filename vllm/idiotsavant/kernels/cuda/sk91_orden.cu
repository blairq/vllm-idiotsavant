// SK-91: el orden por experto del MoE del Qwen4 con mas de 16 filas (VLLM_Q4_MOE_ORDEN_SK), en lugar de
// moe_align_block_size de vLLM (csrc/libtorch_stable/moe/moe_align_sum_kernels.cu, que usa el 27B y no se
// toca). Aquel ubica cada token con atomicAdd(&cumsum[experto], 1): el orden dentro de cada experto, y en
// que bloque de Marlin cae cada token, cambia de una pasada a otra. El Marlin MoE no da lo mismo para un
// token segun su lugar (corta la reduccion en K por tile, vllm#46639), asi que el MoE de la candidata daba
// filas distintas con las mismas entradas (fila 17 del TODO). SK-91 es determinista por construccion: sin
// atomicos, cada experto con sus indices planos en orden creciente.
//
// Especificacion bit a bit: tools/idiotsavant/qwen4/sk91_emu.py.
//
// FORMA
//   entrada: ids8 [T][8] int32, los 8 expertos de cada fila (0..255) de fused_topk; el compartido (256)
//            va en el slot 8 de todas las filas y no viene en la entrada (sin el torch.cat de antes).
//            Un id fuera de 0..255 (la corrida de perfilado de vLLM con entradas de relleno puede dar
//            ids basura) no se cuenta ni se ubica, como moe_align_block_size con
//            ignore_invalid_experts=True: sin esto cnt[w][e] y sorted_ids se escriben fuera de rango.
//   salida:  sorted_ids [npp] int32  indices planos t*9 + k, experto por experto (0..256), cada tramo en
//                                    orden creciente y rellenado hasta multiplo de B con 9*T
//            expert_ids [npp / B]    el experto de cada bloque
//            npp [1]                 filas con relleno
//            Solo se escriben [0, npp) y [0, npp / B): lo que lee Marlin.
//   B: el bloque de Marlin (16, 32, 48 o 64: no siempre potencia de 2, y sin dividir: los bloques se
//   cuentan con inv_b = ceil(2^32 / B)); nbm = ceil(T / B), los bloques del compartido, lo pasa el
//   que llama. T sin tope propio (los buffers los dimensiona el que llama: sk91_emu.capacidad).
//
// GRILLA: un bloque de 1024 hilos (32 warps). Cada warp toma un tramo seguido de los T*8 pares del ruteo.
//   1) Conteo: por paso de 32 pares, __match_any_sync del experto; el lider de cada grupo suma popc en
//      cnt[warp][experto] (shared). Cada warp escribe solo su fila de cnt y en un paso los lideres tienen
//      expertos distintos: sin atomicos.
//   2) El hilo e (0..255) acumula cnt[.][e] sobre los warps (cnt pasa a ser la base de cada warp dentro
//      del experto), redondea a B y un scan de bloque da el inicio de cada experto. Escribe expert_ids,
//      el relleno de su tramo, el tramo del compartido (t*9 + 8 en orden) y npp.
//   3) Ubicacion: cada warp recorre otra vez su tramo; lugar = base[warp][e] + popc(grupo & lanes
//      anteriores); despues el lider suma el grupo a la base. Orden creciente dentro del experto: los
//      tramos de los warps van en orden y dentro de un paso las lanes tambien.
//
// Sin punto flotante.
//
// PTX-FP sk91_orden: aritmetica=0 conversion=0 movimiento=0
// SASS-FP sk91_orden: aritmetica=0 conversion=0
#include <stdint.h>

#define HILOS 1024
#define WARPS 32
#define EXPERTOS 256
#define TOPK 8
#define SLOTS 9

extern "C" __global__ void __launch_bounds__(HILOS)
sk91_orden(const int* __restrict__ ids8, int* __restrict__ sorted_ids, int* __restrict__ expert_ids,
           int* __restrict__ npp_out, int T, int B, int nbm, unsigned inv_b)
{
    __shared__ int cnt[WARPS][EXPERTOS];
    __shared__ int suma_warp[EXPERTOS / 32];
    __shared__ int s_tot;

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int pares = T * TOPK;
    const int tramo = (((pares + WARPS - 1) >> 5) + 31) & ~31;   // WARPS = 32
    const int ini = min(w * tramo, pares), fin = min(ini + tramo, pares);
    const unsigned menores = (1u << lane) - 1u;

    for (int i = tid; i < (WARPS * EXPERTOS) / 4; i += HILOS)
        reinterpret_cast<uint4*>(&cnt[0][0])[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    // 1) conteo por warp
    for (int s = ini; s < fin; s += 32) {
        const int p = s + lane;
        const int leido = p < fin ? __ldg(ids8 + p) : -1;
        const bool vale = (unsigned)leido < (unsigned)EXPERTOS;
        const int e = vale ? leido : -1 - lane;
        const unsigned grupo = __match_any_sync(0xffffffffu, e);
        if (vale && (grupo & menores) == 0u) cnt[w][e] += __popc(grupo);
        __syncwarp();
    }
    __syncthreads();

    // 2) bases por warp, inicio de cada experto (scan de bloque sobre 256), expert_ids y relleno
    int total = 0, pad = 0, incl = 0, nb = 0;
    if (tid < EXPERTOS) {
        for (int k = 0; k < WARPS; k++) {
            const int c = cnt[k][tid];
            cnt[k][tid] = total;
            total += c;
        }
        // bloques del experto sin dividir: inv_b = ceil(2^32 / B) del que llama, exacto para total <
        // 2^26 (el error de inv_b * B es < B)
        nb = (int)__umulhi((unsigned)(total + B - 1), inv_b);
        pad = nb * B;
        incl = nb;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, incl, d);
            if (lane >= d) incl += v;
        }
        if (lane == 31) suma_warp[w] = incl;
    }
    __syncthreads();
    if (tid < EXPERTOS) {
        int previo = 0;
        for (int k = 0; k < w; k++) previo += suma_warp[k];
        const int b0 = previo + incl - nb;
        const int inicio = b0 * B;
        for (int k = 0; k < WARPS; k++) cnt[k][tid] += inicio;
        for (int b = b0; b < b0 + nb; b++) expert_ids[b] = tid;
        for (int q = inicio + total; q < inicio + pad; q++) sorted_ids[q] = T * SLOTS;
        if (tid == EXPERTOS - 1) s_tot = b0 + nb;   // en bloques
    }
    __syncthreads();
    {
        const int tot = s_tot * B, padm = nbm * B;
        for (int q = tid; q < padm; q += HILOS)
            sorted_ids[tot + q] = q < T ? q * SLOTS + TOPK : T * SLOTS;
        for (int b = tid; b < nbm; b += HILOS) expert_ids[s_tot + b] = EXPERTOS;
        if (tid == 0) npp_out[0] = tot + padm;
    }

    // 3) ubicacion, en orden
    for (int s = ini; s < fin; s += 32) {
        const int p = s + lane;
        const int leido = p < fin ? __ldg(ids8 + p) : -1;
        const bool vale = (unsigned)leido < (unsigned)EXPERTOS;
        const int e = vale ? leido : -1 - lane;
        const unsigned grupo = __match_any_sync(0xffffffffu, e);
        int lugar = 0;
        if (vale) lugar = cnt[w][e] + __popc(grupo & menores);
        __syncwarp();
        if (vale) {
            sorted_ids[lugar] = (p >> 3) * SLOTS + (p & 7);
            if ((grupo & menores) == 0u) cnt[w][e] += __popc(grupo);
        }
        __syncwarp();
    }
}
