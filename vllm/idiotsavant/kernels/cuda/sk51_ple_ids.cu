// SK-51: la busqueda de la tabla PLE del Qwen4 en UN kernel entero (VLLM_Q4_PLE_SK=1).
//
// Reemplaza los 53 kernels de compute_ngram_ids (ple_layer.py:412-476), la mascara de
// VocabParallelEmbedding, el F.embedding y el masked_fill: por cada token y cada una de las
// 16 cabezas calcula el id de su 2-grama o 3-grama, decide si la fila es de este rango y
// copia sus 128 bytes F8_E4M3 (o 128 ceros si es de la otra placa). La suma entre placas
// (all-reduce int8, cada fila tiene un solo dueno) queda como esta.
//
// Contexto, igual que el fork: el token t de la peticion r (columna c = t - qsl[r]) ve
//   a1 = c >= 1 ? ids[t-1] : ctx[r][1]
//   a2 = c >= 2 ? ids[t-2] : ctx[r][c]
// y el EOS corta el n-grama: s1 = a1, s2 = (a1 == EOS) ? EOS : a2. (En el fork, el
// desplazado s es EOS si hay un EOS entre t-s y t-1; para s = 1 eso es a1 == EOS, que ya
// vale EOS, y para s = 2 es a1 == EOS o a2 == EOS.) r es el de searchsorted(qsl, t,
// right=True) - 1 recortado a [0, R-1]: los tokens de relleno de los grafos caen en la
// ultima peticion y leen los anteriores como en el fork.
//
//   x2 = t*M0 ^ s1*M1,  x3 = x2 ^ s2*M2   (int64 con desborde, como torch.long)
//   id = (x mod P[h]) + OFF[h]            (modulo de piso, como torch.remainder)
//
// Sin punto flotante: el modulo por P[h] (primo fijo de ~10^7) es Barrett con
// MB = floor((2^64-1)/P) plegado por el compilador; q = umulhi(a, MB) queda a lo sumo 1
// por debajo y se corrige con una resta. Los negativos (token < 0 o desborde) van por
// a = ~x: x mod P = P - 1 - (a mod P). Ninguna division ni resto en tiempo de ejecucion.
//
// Organizacion: un bloque por token, 128 hilos = 16 cabezas x 8 trozos de 16 bytes. Cada
// hilo calcula el id de su cabeza (8 hilos repiten la cuenta: son ~30 instrucciones
// enteras) y copia su trozo. Con ESCRIBIR_IDS el hilo 0 de cada cabeza escribe el id.
//
// PTX-FP sk51_ple_ids: 0
// SASS-FP sk51_ple_ids: 0
// FORMA-Q4: tp=2 filas=* entrada=ids estado=-
#include <stdint.h>

#ifndef IDS64
#define IDS64 0           // input_ids int64 (1) o int32 (0)
#endif
#ifndef CTX64
#define CTX64 0           // ngram_context int64 (1) o int32 (0)
#endif
#ifndef ESCRIBIR_IDS
#define ESCRIBIR_IDS 1  // 0: no escribe ids_out (servidor); 1: tambien los ids (pruebas)
#endif
#ifndef EOS
#define EOS 248044LL
#endif
// Multiplicadores y tabla de la capa PLE 0 del Qwen4-35B-A3B (los del checkpoint).
#ifndef M0
#define M0 23703573157769ULL
#define M1 20109073645365ULL
#define M2 8052911324071ULL
#endif
#ifndef P0
#define P0 10000019ULL
#define P1 10000079ULL
#define P2 10000103ULL
#define P3 10000121ULL
#define P4 10000139ULL
#define P5 10000141ULL
#define P6 10000169ULL
#define P7 10000189ULL
#define P8 10000223ULL
#define P9 10000229ULL
#define P10 10000247ULL
#define P11 10000253ULL
#define P12 10000261ULL
#define P13 10000271ULL
#define P14 10000303ULL
#define P15 10000339ULL
#endif
#ifndef O0
#define O0 0ULL
#define O1 10000019ULL
#define O2 20000098ULL
#define O3 30000201ULL
#define O4 40000322ULL
#define O5 50000461ULL
#define O6 60000602ULL
#define O7 70000771ULL
#define O8 80000960ULL
#define O9 90001183ULL
#define O10 100001412ULL
#define O11 110001659ULL
#define O12 120001912ULL
#define O13 130002173ULL
#define O14 140002444ULL
#define O15 150002747ULL
#endif

#define NH 16             // (ngram_size - 1) * heads_per_ngram
#define HPN 8             // cabezas por orden: 0-7 son 2-gramas, 8-15 3-gramas
#define TROZOS 8          // 128 bytes por fila = 8 x uint4

#define MB(p) (0xFFFFFFFFFFFFFFFFULL / (p))
__constant__ uint64_t c_p[NH] = {P0, P1, P2, P3, P4, P5, P6, P7,
                                 P8, P9, P10, P11, P12, P13, P14, P15};
__constant__ uint64_t c_mb[NH] = {MB(P0), MB(P1), MB(P2), MB(P3), MB(P4), MB(P5),
                                  MB(P6), MB(P7), MB(P8), MB(P9), MB(P10), MB(P11),
                                  MB(P12), MB(P13), MB(P14), MB(P15)};
__constant__ uint64_t c_off[NH] = {O0, O1, O2, O3, O4, O5, O6, O7,
                                   O8, O9, O10, O11, O12, O13, O14, O15};

#if IDS64
typedef int64_t ids_t;
#else
typedef int32_t ids_t;
#endif
#if CTX64
typedef int64_t ctx_t;
#else
typedef int32_t ctx_t;
#endif

// x mod p de piso (resultado en [0, p)), x como int64 en bits de uint64.
__device__ __forceinline__ uint64_t mod_piso(uint64_t x, uint64_t p, uint64_t mb) {
    const bool neg = (int64_t)x < 0;
    const uint64_t a = neg ? ~x : x;            // ~x = -(x+1) >= 0
    const uint64_t q = __umul64hi(a, mb);
    uint64_t r = a - q * p;
    r = r >= p ? r - p : r;
    return neg ? p - 1 - r : r;
}

extern "C" __global__ void __launch_bounds__(128)
sk51_ple_ids(const ids_t* __restrict__ ids,       // [T]
             const int32_t* __restrict__ qsl,     // [R + 1]
             const ctx_t* __restrict__ ctx,       // [>= R, 2]: (t-2, t-1) antes de la peticion
             const uint4* __restrict__ tabla,     // filas de este rango, 128 B cada una
             int64_t* __restrict__ ids_out,       // [T, 16]
             uint4* __restrict__ salida,          // [T, 16, 128] bytes
             int R, int inicio, int fin) {
    const int t = blockIdx.x;
    const int h = threadIdx.x >> 3;
    const int k = threadIdx.x & 7;

    // r = (cantidad de qsl[i] <= t) - 1, con qsl no decreciente; recortado a [0, R-1].
    int lo = 0, hi = R + 1;
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (qsl[m] <= t) lo = m + 1; else hi = m;
    }
    int r = lo - 1;
    r = r > R - 1 ? R - 1 : r;
    r = r < 0 ? 0 : r;
    const int c = t - qsl[r];

    const int64_t t0 = (int64_t)ids[t];
    const int64_t a1 = c >= 1 ? (int64_t)ids[t - 1] : (int64_t)ctx[2 * r + 1];
    const int64_t a2 = c >= 2 ? (int64_t)ids[t - 2] : (int64_t)ctx[2 * r + (c > 0 ? 1 : 0)];
    const int64_t s2 = a1 == EOS ? EOS : a2;

    uint64_t x = (uint64_t)t0 * M0 ^ (uint64_t)a1 * M1;
    if (h >= HPN) x ^= (uint64_t)s2 * M2;
    const uint64_t id = mod_piso(x, c_p[h], c_mb[h]) + c_off[h];

    const size_t sal = (size_t)t * NH + h;
#if ESCRIBIR_IDS
    if (k == 0) ids_out[sal] = (int64_t)id;
#endif
    const bool propia = id >= (uint64_t)inicio && id < (uint64_t)fin;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (propia) v = tabla[(size_t)(id - (uint64_t)inicio) * TROZOS + k];
    salida[sal * TROZOS + k] = v;
}
