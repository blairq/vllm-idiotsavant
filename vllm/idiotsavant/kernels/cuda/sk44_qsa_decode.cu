// SPDX-License-Identifier: Apache-2.0
//
// SK-44 - atencion de decode de la QSA de Qwen/Qwen4-35B-A3B sobre KV int8, entera de
// punta a punta y en un lanzamiento. Un kernel, una forma: las dimensiones son literales.
// Especificacion bit a bit: tools/idiotsavant/qwen4_looped/sk44_emu.py.
//
// PTX-FP sk44_qsa_decode: 0
// SASS-FP sk44_qsa_decode: 0
//
// Grilla: x = token de query (T tokens del paso), y = cabeza KV (2). 128 hilos (4 warps).
// Filas de query: 8 por bloque = las 8 cabezas Q de la cabeza KV para ESE token. Las 72
// filas por cabeza KV del analisis (9 tokens x 8 Q) son 9 bloques en x: en la QSA la lista
// de keys es POR TOKEN (topk_indices_buffer [tokens][2051], qsa.py:313-321, y la fila de la
// grilla de _qsa_sparse_paged_gqa_splitk_kernel es el token, ops/qsa.py:229-271), asi que
// solo las 8 cabezas Q de un token comparten keys y un tile de K sirve a 8 filas, no a 72.
//
// Keys: idx int32 [T][2051], posiciones logicas del pedido; -1 = sin key (el relleno de
// la QSA). No hay longitud ni mascara causal aparte: lo visible es la lista. Una key vale si
// idx >= 0, el pedido del token existe, la pagina entra en la tabla y el bloque fisico esta
// en [0, NB) (las mismas condiciones que ops/qsa.py:258-271, por aritmetica). Las keys que
// no valen no se leen (cp.async de 0 bytes), entran con z = MINIT y pesan 0. Una fila sin
// keys da +0, como en la QSA. La lista se recorre siempre entera: 33 tiles de 64 keys.
//
// Pagina y offset sin dividir: pag = (pos * MBS) >> 32 con MBS = 2^32 / BS + 1 calculado
// en el host (exacto para pos < 2^20 con BS <= 4096; sk44_emu.magia_bs lo comprueba),
// off = pos - pag * BS. Si off no cae en [0, BS) la key no vale: una posicion fuera de ese
// rango se descarta, no se lee de otro lado.
//
// Bloque fisico (BLK bytes, multiplo de 16; entra en la reserva de 520 B por token-cabeza):
//   [0, KOFF)          K int8 [BS][NH][256]            KOFF = BS * NH * 256
//   [KOFF, 2 KOFF)     V int8 [BS][NH][256]
//   [2 KOFF, ...)      escalas int16 [BS][NH][2] (skf, svf), relativas a la capa
// Diferencia con SK-18h: la V va POR TOKEN y no traspuesta ([NH][256][BS]). SK-18h lee
// paginas enteras y la traspuesta le da el operando de w.v listo para ldmatrix; aca las keys
// se juntan de a una por la lista (ops/qsa.py:258-299) y juntar un token de una V traspuesta
// son 256 bytes sueltos a stride BS, que no se pueden traer con cp.async. Por token son 16
// copias de 16 bytes, igual que la K, y la trasposicion se hace al leer de shared.
//
// Formatos (los de sk18h_batch2; q y escalas como sk18h_prep2 / sk18h_escribir2):
//   acc = Q.K           s8 x s8 -> s32, |acc| <= 256 * 127^2 < 2^22
//   z   = (acc * skf) >> 13         en 64 bits; skf int16 de la key; MINIT si no vale
//   m   = max z                     exacto, sobre toda la lista (pasada A)
//   d   = min(m - z, dcap);  t = (d * mqb + 2^15) >> 16     exponente en base 2, Q8
//   w   = (2^-(t/256) Q15 * 32639) >> 15                    0 desde t = 4096
//   S   = suma de w                 <= 2051 * 32639 < 2^27
//   wp  = (w * svf + 2^10) >> 11;   hi = (wp + 128) >> 8,  lo = wp - 256 * hi  (dos s8)
//   oh  = hi.V, ol = lo.V           s32, |oh|, |ol| <= 2051 * 128 * 127 < 2^25
//   O   = 256 * oh + ol             salida = O * 2^(ev + 11) / (32767 * S)
// Normalizacion sin dividir: S se normaliza con clz, 1/S sale de tres pasos de Newton en
// 32 x 32 -> 64 bits (error relativo < 2^-28) y 1/32767 es u + (u >> 15). Los bits fp16 se
// arman con clz y desplazamientos: redondeo al medio, satura en 65504, sin subnormales.
//
// Dos pasadas sobre la K (el maximo se conoce antes de pesar):
//   A: K, escalas y validez por tile; Q.K; maximo por fila, reducido entre warps.
//   B: K y V por tile; Q.K otra vez (mismos enteros), pesos a shared, P.V, suma de pesos.
// Por tile de 64 keys, el warp w hace Q.K de las keys 16w..16w+15 (8 mma, K como A por
// ldmatrix, Q como B fijo en registros) y P.V de las dims 64w..64w+63 (16 mma: V^T como A,
// planos hi y lo de los pesos como B).
//
// Layout de mma m16n8k32 s8 medido en sm_86 (mma_layout.py del repo de prototipos), hilo
// (gid = lane / 4, tig = lane % 4), sub-byte j del registro:
//   A reg r: fila 2 gid + (r & 1), k = 8 tig + 4 (r >> 1) + j
//   B reg r: col gid,              k = 8 tig + 4 r + j
//   C   e  : fila 2 gid + (e >> 1), col 2 tig + (e & 1)
// Q.K: fila 2 gid + b = key gid + 8 b del warp; k = 8 tig + 4 c + j = dim 16 c + 4 tig + j
//      del bloque de 32; col = fila de query.
// P.V: fila = dim 16 i + (2 gid + b); k = 8 tig + 4 c + j = key 16 c + 4 j + tig del bloque
//      de 32; col = fila de query. Un registro de A son 4 keys en una misma dim: se arma
//      con cargas de 16 bits (dims 2 gid y 2 gid + 1 de cada key). Los pesos se guardan ya
//      permutados (key R en el byte (R & 48) | (R & 3) << 2 | (R >> 2) & 3) para que un
//      registro de B sea una carga de 32 bits.
//
// Shared (dinamica, SK44_SHARED = 71936 bytes): K y V de 2 etapas [2][64][272] (stride 272
// = 17 * 16: ldmatrix alineado y sin choques de banco), escalas y validez [2][64], pesos
// [8][144] (planos hi y lo) y [4][8] enteros para reducir entre warps.
#define QD 256
#define NH 2
#define G 8
#define NIDX 2051
#define TK 64
#define NT 33
#define KST 272
#define WST 144
#define ZSH 13
#define VSH 11
#define WCAP 32639
#define QA 22474
#define QB 6090
#define TMAX 4096
#define MINIT (-(1 << 30))
#define REC_C1 3031741621u
#define REC_C2 2021161081u
#define OFF_K 0
#define OFF_V (2 * TK * KST)
#define OFF_E (4 * TK * KST)
#define OFF_F (OFF_E + 2 * TK * 4)
#define OFF_W (OFF_F + 2 * TK * 4)
#define OFF_M (OFF_W + G * WST)
#define SK44_SHARED (OFF_M + 4 * G * 4)

// PTX-INICIO: lo unico del fuente que no es C entero. test_sk44_emu.py reemplaza este
// tramo por un emulador de warp para correr el resto del fuente en CPU.
static __device__ __forceinline__ unsigned sk44_sdir(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ void sk44_cp16(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sk44_sdir(dst)), "l"(src), "r"(n) : "memory");
}
static __device__ __forceinline__ void sk44_cp4(void* dst, const void* src, int n) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(sk44_sdir(dst)), "l"(src), "r"(n) : "memory");
}
static __device__ __forceinline__ void sk44_cerrar() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
static __device__ __forceinline__ void sk44_esperar1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
static __device__ __forceinline__ void sk44_esperar0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
static __device__ __forceinline__ void sk44_ldmatrix(unsigned* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sk44_sdir(p)));
}
static __device__ __forceinline__ void sk44_mma(int* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
static __device__ __forceinline__ int sk44_bfly(int x, int mask) {
    int y;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;\n"
                 : "=r"(y) : "r"(x), "r"(mask));
    return y;
}
// PTX-FIN

// z de una key: producto por su escala en 64 bits; MINIT si la key no vale.
static __device__ __forceinline__ int sk44_z(int acc, int skf, int ok) {
    const int z = static_cast<int>((static_cast<long long>(acc) * skf) >> ZSH);
    return ok ? z : MINIT;
}

// 2^-(t/256) en Q15 (32768 = 1); 0 desde t = 16 * 256.
static __device__ __forceinline__ int sk44_pot2neg(int t) {
    const int n = t >> 8, f = t & 255;
    const int g = 32768 - ((f * QA + 128) >> 8) + ((f * f * QB + 32768) >> 16);
    const int nn = min(n, 15);
    const int r = (2 * g + (1 << nn)) >> (nn + 1);
    return n >= 16 ? 0 : r;
}

// ~2^62 / sn para sn en [2^31, 2^32): recta inicial y tres pasos de Newton, sin dividir.
static __device__ __forceinline__ unsigned sk44_reciproco(unsigned sn) {
    unsigned y = REC_C1 - __umulhi(REC_C2, sn);
    for (int i = 0; i < 3; ++i) {
        const unsigned e = 0x80000000u - __umulhi(sn, y);
        y = static_cast<unsigned>((static_cast<unsigned long long>(y) * e) >> 30);
    }
    return y;
}

// o * y * (1 + 2^-15) * 2^e0 -> bits fp16 (medio punto, satura a 65504, subflujo a 0).
static __device__ __forceinline__ unsigned short sk44_fp16(long long o, unsigned y, int e0) {
    const long long neg = o >> 63;
    unsigned long long u = static_cast<unsigned long long>((o ^ neg) - neg) * y;
    u += u >> 15;
    const int p = 63 - __clzll(static_cast<long long>(u | 1));
    const int sh = max(p, 11) - 10;
    int mant = static_cast<int>((u + (1ull << (sh - 1))) >> sh);
    const int sube = mant >> 11;
    const int e = p + e0 + 15 + sube;
    mant >>= sube;
    int r = e * 1024 + (mant & 1023);
    r = e >= 31 ? 0x7bff : r;
    r = e <= 0 ? 0 : r;
    r = u == 0 ? 0 : r;
    return static_cast<unsigned short>(r | (static_cast<int>(neg) & 0x8000));
}

// Mitad (128 bytes) que le toca al hilo de un vector de 256: 8 copias de 16 bytes.
static __device__ __forceinline__ void sk44_copiar8(unsigned char* dst, const signed char* src,
                                                    int n) {
#pragma unroll
    for (int c = 0; c < 8; ++c) sk44_cp16(dst + 16 * c, src + 16 * c, n);
}

extern "C" __global__ void __launch_bounds__(128)
sk44_qsa_decode(const signed char* Q,      // [T][16][256] int8, q rotada (cabeza Q = kvh*8 + g)
                const int* mqb,            // [T][16] z -> exponente base 2 Q8, por 2^16
                const int* dcap,           // [T][16] tope de m - z
                const signed char* pool,   // bloques de BLK bytes, alineado a 16
                const int* idx,            // [T][2051] posiciones logicas; -1 = sin key
                const int* t2r,            // [T] pedido de cada token
                const int* bt,             // [NREQ][BTS] tabla de bloques
                const int* refs,           // [2] ek, ev de la capa
                unsigned short* out,       // [T][16][256] bits fp16
                int BS, int MBS, int BLK, int BTS, int NREQ, int NB)
{
    extern __shared__ __align__(16) unsigned char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = blockIdx.x, h = blockIdx.y;
    const int fila0 = tok * (NH * G) + h * G;

    const int req = t2r[tok];
    const int reqok = (req >= 0) & (req < NREQ);
    const int* btr = bt + static_cast<long long>(min(max(req, 0), NREQ - 1)) * BTS;
    const int* idxr = idx + static_cast<long long>(tok) * NIDX;
    const long long koff = static_cast<long long>(BS) * (NH * QD);

    // Q como operando B de Q.K, fijo en registros: fila gid, dims 32 d + 16 r + 4 tig + j.
    unsigned qb[8][2];
    const signed char* qf = Q + static_cast<long long>(fila0 + gid) * QD + 4 * tig;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        qb[d][0] = *reinterpret_cast<const unsigned*>(qf + 32 * d);
        qb[d][1] = *reinterpret_cast<const unsigned*>(qf + 32 * d + 16);
    }
    const int mq[2] = {mqb[fila0 + 2 * tig], mqb[fila0 + 2 * tig + 1]};
    const int dc[2] = {dcap[fila0 + 2 * tig], dcap[fila0 + 2 * tig + 1]};

    // Carga: el hilo trae la mitad (tid & 1) de la key tid >> 1 del tile. Devuelve el byte
    // de la K de (key, cabeza) en el pool y deja en n los bytes por copia (16 o 0).
    const int lkey = tid >> 1, lmit = (tid & 1) * 128;
    const auto cargar_k = [&](int tile, int et, int& n) -> long long {
        const int col = tile * TK + lkey;
        const int pos = idxr[min(col, NIDX - 1)];
        const unsigned ps = static_cast<unsigned>(max(pos, 0));
        const unsigned pag = __umulhi(ps, static_cast<unsigned>(MBS));
        const unsigned off = ps - pag * static_cast<unsigned>(BS);
        const int pb = btr[min(pag, static_cast<unsigned>(BTS - 1))];
        const int ok = (col < NIDX) & (pos >= 0) & reqok & (pag < static_cast<unsigned>(BTS))
                     & (off < static_cast<unsigned>(BS)) & (pb >= 0) & (pb < NB);
        const int fh = static_cast<int>(off & -ok) * NH + h;
        const long long base = static_cast<long long>(pb & -ok) * BLK;
        const int ek = et * TK + lkey;
        n = ok << 4;
        sk44_copiar8(sm + OFF_K + ek * KST + lmit, pool + base + fh * QD + lmit, n);
        sk44_cp4(sm + OFF_E + ek * 4, pool + base + 2 * koff + fh * 4, ok << 2);
        *reinterpret_cast<int*>(sm + OFF_F + ek * 4) = ok;
        return base + fh * QD;
    };
    const auto cargar_kv = [&](int tile, int et) {
        int n;
        const long long dir = cargar_k(tile, et, n);
        sk44_copiar8(sm + OFF_V + (et * TK + lkey) * KST + lmit, pool + dir + koff + lmit, n);
    };

    // Q.K de las 16 keys del warp: c[2 f + b] = key gid + 8 f, fila de query 2 tig + b.
    const int lk = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), lc = 16 * (lane >> 4);
    const auto qk = [&](int et, int* c) {
        const unsigned char* fk = sm + OFF_K + (et * TK + lk) * KST + lc;
        c[0] = c[1] = c[2] = c[3] = 0;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            unsigned a[4];
            sk44_ldmatrix(a, fk + 32 * d);
            sk44_mma(c, a, qb[d]);
        }
    };

    // ---- Pasada A: maximo exacto de cada fila sobre toda la lista ----
    int m[2] = {MINIT, MINIT};
    int n0;
    cargar_k(0, 0, n0);
    sk44_cerrar();
    for (int it = 0; it < NT; ++it) {
        const int et = it & 1;
        cargar_k(it + 1, et ^ 1, n0);       // el tile NT no tiene keys: copias de 0 bytes
        sk44_cerrar();
        sk44_esperar1();
        __syncthreads();
        int c[4];
        qk(et, c);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int ek = et * TK + warp * 16 + gid + 8 * f;
            const int skf = *reinterpret_cast<const short*>(sm + OFF_E + ek * 4);
            const int ok = *reinterpret_cast<const int*>(sm + OFF_F + ek * 4);
            m[0] = max(m[0], sk44_z(c[2 * f], skf, ok));
            m[1] = max(m[1], sk44_z(c[2 * f + 1], skf, ok));
        }
        __syncthreads();                    // nadie lee la etapa cuando se la vuelve a cargar
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        m[b] = max(m[b], sk44_bfly(m[b], 4));
        m[b] = max(m[b], sk44_bfly(m[b], 8));
        m[b] = max(m[b], sk44_bfly(m[b], 16));
        *reinterpret_cast<int*>(sm + OFF_M + (warp * G + 2 * tig + b) * 4) = m[b];
    }
    __syncthreads();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int* pm = reinterpret_cast<const int*>(sm + OFF_M + (2 * tig + b) * 4);
        m[b] = max(max(pm[0], pm[G]), max(pm[2 * G], pm[3 * G]));
    }
    sk44_esperar0();
    __syncthreads();

    // ---- Pasada B: pesos, P.V y suma de pesos ----
    int S[2] = {0, 0};
    int oh[4][4], ol[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) oh[i][e] = ol[i][e] = 0;
    cargar_kv(0, 0);
    sk44_cerrar();
    for (int it = 0; it < NT; ++it) {
        const int et = it & 1;
        cargar_kv(it + 1, et ^ 1);
        sk44_cerrar();
        sk44_esperar1();
        __syncthreads();
        int c[4];
        qk(et, c);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int key = warp * 16 + gid + 8 * f;
            const int ek = et * TK + key;
            const int skf = *reinterpret_cast<const short*>(sm + OFF_E + ek * 4);
            const int svf = *reinterpret_cast<const short*>(sm + OFF_E + ek * 4 + 2);
            const int ok = *reinterpret_cast<const int*>(sm + OFF_F + ek * 4);
            const int sv = min(max(svf, 0), 1 << VSH) & -ok;
            const int lugar = (key & 48) | ((key & 3) << 2) | ((key >> 2) & 3);
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int d = min(m[b] - sk44_z(c[2 * f + b], skf, ok), dc[b]);
                const long long tq = (static_cast<long long>(d) * mq[b] + 32768) >> 16;
                const int t = static_cast<int>(min(max(tq, 0ll), static_cast<long long>(TMAX)));
                const int w = ((sk44_pot2neg(t) * WCAP) >> 15) & -ok;
                S[b] += w;
                const int wp = (w * sv + (1 << (VSH - 1))) >> VSH;
                const int hi = (wp + 128) >> 8;
                unsigned char* pw = sm + OFF_W + (2 * tig + b) * WST + lugar;
                pw[0] = static_cast<unsigned char>(hi);
                pw[TK] = static_cast<unsigned char>(wp - (hi << 8));
            }
        }
        __syncthreads();                    // los pesos del tile, de los 4 warps, en shared
#pragma unroll
        for (int kk = 0; kk < TK; kk += 32) {
            const unsigned char* pw = sm + OFF_W + gid * WST + kk + 4 * tig;
            const unsigned wh[2] = {*reinterpret_cast<const unsigned*>(pw),
                                    *reinterpret_cast<const unsigned*>(pw + 16)};
            const unsigned wl[2] = {*reinterpret_cast<const unsigned*>(pw + TK),
                                    *reinterpret_cast<const unsigned*>(pw + TK + 16)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned char* pv = sm + OFF_V + (et * TK + kk + tig) * KST
                                        + (warp * 4 + i) * 16 + 2 * gid;
                unsigned a[4];
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const unsigned char* px = pv + 16 * cc * KST;
                    const unsigned x0 = *reinterpret_cast<const unsigned short*>(px);
                    const unsigned x1 = *reinterpret_cast<const unsigned short*>(px + 4 * KST);
                    const unsigned x2 = *reinterpret_cast<const unsigned short*>(px + 8 * KST);
                    const unsigned x3 = *reinterpret_cast<const unsigned short*>(px + 12 * KST);
                    a[2 * cc] = (x0 & 255) | ((x1 & 255) << 8) | ((x2 & 255) << 16) | (x3 << 24);
                    a[2 * cc + 1] = (x0 >> 8) | (x1 & 0xff00) | ((x2 & 0xff00) << 8)
                                  | ((x3 & 0xff00) << 16);
                }
                sk44_mma(oh[i], a, wh);
                sk44_mma(ol[i], a, wl);
            }
        }
        __syncthreads();                    // etapa y pesos libres para el tile siguiente
    }

    // ---- Epilogo: S entre warps, 1/S sin dividir, bits fp16 ----
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        S[b] += sk44_bfly(S[b], 4);
        S[b] += sk44_bfly(S[b], 8);
        S[b] += sk44_bfly(S[b], 16);
        *reinterpret_cast<int*>(sm + OFF_M + (warp * G + 2 * tig + b) * 4) = S[b];
    }
    __syncthreads();
    const int ev = refs[1];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int* ps = reinterpret_cast<const int*>(sm + OFF_M + (2 * tig + b) * 4);
        const unsigned sx = static_cast<unsigned>(max(ps[0] + ps[G] + ps[2 * G] + ps[3 * G], 1));
        const int ls = __clz(static_cast<int>(sx));
        const unsigned y = sk44_reciproco(sx << ls) >> 1;
        const int e0 = ev + ls - 65;
        unsigned short* po = out + static_cast<long long>(fila0 + 2 * tig + b) * QD
                           + warp * 64 + 2 * gid;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const long long o = static_cast<long long>(oh[i][2 * f + b]) * 256
                                  + ol[i][2 * f + b];
                po[16 * i + f] = sk44_fp16(o, y, e0);
            }
    }
}
