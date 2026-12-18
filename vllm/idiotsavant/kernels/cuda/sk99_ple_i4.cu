// SPDX-License-Identifier: Apache-2.0
//
// FORMA sk99_ple_i4: tp=2 dtype=int4g32m filas=cualquiera estado=ninguno
//
// SK-99: copia de sk90_ple_i4 (SK-90) para el arbol reducido del borrador del Qwen4
// (VLLM_Q4_ARBOL, desactivada por defecto). Dos lineas cambian (marcadas [arbol]): ``padre``
// es el SALTO de cada fila del lote, fila - padre (1 = la cadena; c + 1 en la raiz), asi el
// host lo pasa SIEMPRE (vllm/idiotsavant/arbol_q4.py), con 1 por defecto en cualquier lote
// (prefill, decode, verificacion), sin ramas por paso. Sin la opcion el engine no carga esta
// copia. Abajo, donde la cabecera de SK-90 dice padre, aca es lo que da el salto.
//
// SK-90: la busqueda de la tabla PLE del Qwen4 con la tabla en int4g32 (copia de SK-51,
// que no se toca; VLLM_Q4_PLE_I4). Mismos ids de 2 y 3-gramas (multiplicadores, primos,
// Barrett, corte por EOS: ver sk51_ple_ids.cu), y en vez de copiar 128 bytes FP8 lee la
// fila int4g32 de 72 B (DECISIONES fila 32) y entrega int8 con una escala por cabeza:
//
//   fila: bytes 0..63 nibbles en complemento a 2 (nibble bajo = valor par), 64..67
//         m_0..m_3 (u8, uno por grupo de 32 valores), 68..69 S' = 16 S / 255 en fp16,
//         70..71 relleno.
//   int8[j] = (v[j] * m[j / 32] + 8) >> 4     (v en -8..7: de -127 a 112, cabe)
//   esc[t][h] = S' tal cual (bits fp16): el valor es int8 * S'.
//
// Las filas de otro rango dan int8 0 y S' 0: la suma entre placas (int8 por byte y
// fp16 como int16) es exacta, cada fila tiene un solo dueno.
//
// Formato por cabeza como argumento del lanzamiento (no -D): ``formatos`` lleva 2 bits
// por cabeza (cabeza h en los bits 2h..2h+1). 0 = int4g32m (72 B por fila); 1..3
// reservados (int8 por fila, mixto): una cabeza con otro codigo da int8 0 y esc =
// 0x7E00 (NaN de fp16), y el host rechaza esos codigos al cargar.
//
// Arbol (segunda etapa): con ``padre`` [T] (fila padre dentro del pedido, -1 = la raiz)
// los n-gramas de una fila son los de su camino: a1 = el padre (o ctx[r][1] en la raiz),
// a2 = el abuelo (ctx[r][1] si el padre es la raiz; ctx[r][0] en la raiz). Con
// ``padre`` nulo, la fila anterior: lo mismo que SK-51 bit a bit.
//
// Forma: TP cualquiera (cada rango sus filas [inicio, fin)); ids int32 o int64 y ctx
// int32 o int64 (-D IDS64 / CTX64, como SK-51); tabla de 72 B por fila alineada a 8
// (UVA o placa); salida int8 [T][16][128] alineada a 16 y esc [T][16] u16. Cualquier T
// (decode, verificacion de 1 a 8 filas, prefill); con ``padre`` el lote es de
// verificacion (el host lo exige). Sin punto flotante.
//
// Organizacion: un bloque por token, 128 hilos = 16 cabezas x 8 trozos. El hilo k lee 8
// B de nibbles (los valores 16k..16k+15, grupo k/2) y los 8 B de m y S', y escribe 16 B.
//
// PTX-FP sk99_ple_i4: 0
// SASS-FP sk99_ple_i4: 0
#include <stdint.h>

#ifndef IDS64
#define IDS64 0           // input_ids int64 (1) o int32 (0)
#endif
#ifndef CTX64
#define CTX64 0           // ngram_context int64 (1) o int32 (0)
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

#define BYTES_FILA 72
#define ESC_NAN 0x7E00u

// 8 nibbles de w (el bajo primero) -> 8 int8 (v * m + 8) >> 4 en dos palabras.
__device__ __forceinline__ uint2 sk90_ocho(uint32_t w, int m) {
    uint32_t o[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        uint32_t b = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = (int)(w << (28 - 4 * (4 * p + j))) >> 28;
            const int r = (v * m + 8) >> 4;
            b |= ((uint32_t)r & 0xFFu) << (8 * j);
        }
        o[p] = b;
    }
    return make_uint2(o[0], o[1]);
}

extern "C" __global__ void __launch_bounds__(128)
sk99_ple_i4(const ids_t* __restrict__ ids,       // [T]
            const int32_t* __restrict__ qsl,     // [R + 1]
            const ctx_t* __restrict__ ctx,       // [>= R, 2]: (t-2, t-1) antes del pedido
            const int32_t* __restrict__ padre,   // [T] o nulo (lista)
            const uint8_t* __restrict__ tabla,   // filas de este rango, 72 B cada una
            uint32_t formatos,                   // 2 bits por cabeza; 0 = int4g32m
            uint4* __restrict__ salida,          // [T, 16, 128] int8
            uint16_t* __restrict__ esc,          // [T, 16] S' (bits fp16)
            int R, int inicio, int fin) {
    const int t = blockIdx.x;
    const int h = threadIdx.x >> 3;
    const int k = threadIdx.x & 7;

    int lo = 0, hi = R + 1;
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (qsl[m] <= t) lo = m + 1; else hi = m;
    }
    int r = lo - 1;
    r = r > R - 1 ? R - 1 : r;
    r = r < 0 ? 0 : r;
    const int q0 = qsl[r];
    const int c = t - q0;

    const int64_t t0 = (int64_t)ids[t];
    int64_t a1, a2;
    if (padre == nullptr) {
        a1 = c >= 1 ? (int64_t)ids[t - 1] : (int64_t)ctx[2 * r + 1];
        a2 = c >= 2 ? (int64_t)ids[t - 2] : (int64_t)ctx[2 * r + (c > 0 ? 1 : 0)];
    } else {
        const int p1 = c - padre[t];  // [arbol] salto
        const int p2 = p1 >= 0 ? p1 - padre[q0 + p1] : -1;
        a1 = p1 >= 0 ? (int64_t)ids[q0 + p1] : (int64_t)ctx[2 * r + 1];
        a2 = p1 < 0 ? (int64_t)ctx[2 * r]
           : p2 >= 0 ? (int64_t)ids[q0 + p2] : (int64_t)ctx[2 * r + 1];
    }
    const int64_t s2 = a1 == EOS ? EOS : a2;

    uint64_t x = (uint64_t)t0 * M0 ^ (uint64_t)a1 * M1;
    if (h >= HPN) x ^= (uint64_t)s2 * M2;
    const uint64_t id = mod_piso(x, c_p[h], c_mb[h]) + c_off[h];

    const size_t sal = (size_t)t * NH + h;
    const uint32_t fmt = (formatos >> (2 * h)) & 3u;
    const bool propia = id >= (uint64_t)inicio && id < (uint64_t)fin;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    uint32_t s = 0;
    if (fmt != 0) {
        s = ESC_NAN;
    } else if (propia) {
        const uint2* f = reinterpret_cast<const uint2*>(
            tabla + (size_t)(id - (uint64_t)inicio) * BYTES_FILA);
        const uint2 nib = f[k];
        const uint2 me = f[8];                  // m0..m3 | S' | relleno
        const int m = (int)((me.x >> (8 * (k >> 1))) & 0xFFu);
        const uint2 a = sk90_ocho(nib.x, m), b = sk90_ocho(nib.y, m);
        v = make_uint4(a.x, a.y, b.x, b.y);
        s = me.y & 0xFFFFu;
    }
    salida[sal * 8 + k] = v;
    if (k == 0) esc[sal] = (uint16_t)s;
}
