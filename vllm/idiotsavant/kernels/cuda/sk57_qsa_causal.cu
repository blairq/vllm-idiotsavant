// SPDX-License-Identifier: Apache-2.0
// FORMA-Q4: tp=2 filas=* entrada=int8 estado=int8
//
// SK-57 - atencion causal completa de las filas de prefill de la QSA de Qwen4 con
// pos + 1 <= 2051, sobre la KV int8 de sk47 (FORMATO_KV.md). Archivo nuevo: sk45, sk46 y
// sk47 quedan como estaban; no lo usa el 27B.
//
// PTX-FP sk57_qsa_causal: 0
// SASS-FP sk57_qsa_causal: 0
//
// Forma: TP = 2 (por placa 8 cabezas Q, 1 KV, 256 dims; el host lo exige al construir la
// capa). Entra q int8 rotada [T][8][256] y mqb [T][8] de sk47, KV int8 de sk47 (516 B
// por token, FORMATO_KV.md), posiciones int64 [T]; sale bf16 [T][8][256] solo en las
// filas con pos <= 2050 (y ceros en las de pos < 0). Filas: cualquier T >= 1, de
// cualquier cantidad de pedidos; el host lo usa solo en el prefill (T > 41 con 82 SMs).
// Lista: la causal 0..pos (no sirve para filas de un arbol: ahi los anteriores de una
// fila no son 0..pos).
//
// Por que: con pos + 1 <= 2051 el indexador elige todos los grupos visibles (el top-k
// trivial, visibles <= 512) y la expansion da exactamente las posiciones 0..pos. sk46
// recorre esa lista con un bloque de 4 warps por token (uno por SM: 73.744 B de shared)
// y los 33 tiles aunque la mitad sean -1. Aca un bloque lleva NTB = 4 tokens seguidos
// (16 warps, 4 por token, cada grupo de 4 warps hace la cuenta de sk46 de su token) y las
// keys 0..maxpos del grupo se cargan UNA vez por tile para los 4 tokens; cada token cuenta
// solo las keys con posicion <= la suya.
//
// Mismos bits que sk46 sobre la lista del indexador (especificacion: sk57_emu.py, que es
// sk45_emu con la lista 0..pos): la union es exacta porque m y XM son maximos sobre el
// mismo conjunto de keys validas y O y S sumas enteras (el orden de las keys no cambia
// un bit). Las direcciones y la validez de cada key son las de sk46 con pos = j.
//
// Filas: las de pos en [0, 2050]; las de pos < 0 (relleno del lote: lista vacia) van en
// cero, como en sk46; las de pos > 2050 no se tocan: las atiende sk58 con su lista. Ranuras de un bloque con pedidos distintos: un grupo por
// pedido, uno detras de otro (con max_num_seqs 1, siempre uno).
//
// Lo de adentro (Q.K, pesos de 23 bits, tres planos, epilogo, H entera, 1/S, bf16) es el
// de sk46 linea por linea; ver la cabecera de sk45.
#define QD 256
#define G 8
#define NIDX 2051
#define CAUSAL_MAX (NIDX - 1)
#define NTB 4
#define HILOS (NTB * 128)
#define TK 64
#define KST 272
#define WST 208
#define ZSH 13
#define OCT 24
#define TMAX (OCT * 256)
#define MINIT (-(1 << 30))
#define REC_C1 3031741621u
#define REC_C2 2021161081u
#define SK57_SG0 0xffc80f27u
#define SK57_SG1 0x9d2b0362u
#define SK57_SG2 0x53b88c02u
#define SK57_SG3 0x6e4ce672u
#define SK57_SG4 0x707fcfe5u
#define SK57_SG5 0xaa78588cu
#define SK57_SG6 0x39bfb57eu
#define SK57_SG7 0x0465ef7eu
#define OFF_K 0
#define OFF_V (2 * TK * KST)
#define OFF_E (4 * TK * KST)
#define OFF_F (OFF_E + 2 * TK * 4)
#define OFF_W (OFF_F + 2 * TK * 4)
#define OFF_M (OFF_W + NTB * G * WST)
#define OFF_X (OFF_M + NTB * 4 * G * 4)
#define OFF_S (OFF_X + NTB * 4 * 4)
#define OFF_T (OFF_S + NTB * 4 * G * 8)
#define OFF_P (OFF_T + 256 * 4)
#define SK57_SHARED (OFF_P + 2 * NTB * 4)

// round(127 * 2^16 * 2^(-f/256)), f = 0..255 (sk57_emu.TAB; el test compara).
static __device__ const int SK57_TAB[256] = {
    8323072, 8300567, 8278123, 8255739, 8233416, 8211153, 8188951, 8166808,
    8144726, 8122703, 8100740, 8078836, 8056991, 8035205, 8013478, 7991810,
    7970201, 7948650, 7927157, 7905723, 7884346, 7863027, 7841766, 7820562,
    7799416, 7778327, 7757295, 7736319, 7715401, 7694539, 7673733, 7652984,
    7632291, 7611653, 7591072, 7570546, 7550076, 7529661, 7509301, 7488996,
    7468746, 7448551, 7428411, 7408325, 7388293, 7368316, 7348392, 7328523,
    7308707, 7288944, 7269235, 7249580, 7229977, 7210428, 7190931, 7171487,
    7152096, 7132757, 7113471, 7094236, 7075054, 7055923, 7036844, 7017817,
    6998841, 6979917, 6961044, 6942221, 6923450, 6904729, 6886059, 6867440,
    6848871, 6830352, 6811883, 6793464, 6775095, 6756775, 6738505, 6720285,
    6702113, 6683991, 6665918, 6647894, 6629918, 6611991, 6594113, 6576283,
    6558501, 6540767, 6523081, 6505443, 6487853, 6470310, 6452815, 6435367,
    6417966, 6400612, 6383305, 6366045, 6348832, 6331665, 6314544, 6297470,
    6280442, 6263460, 6246524, 6229634, 6212789, 6195990, 6179237, 6162528,
    6145865, 6129247, 6112674, 6096146, 6079662, 6063223, 6046828, 6030478,
    6014172, 5997910, 5981692, 5965518, 5949387, 5933301, 5917257, 5901257,
    5885301, 5869387, 5853517, 5837689, 5821904, 5806162, 5790463, 5774806,
    5759191, 5743618, 5728088, 5712599, 5697153, 5681748, 5666385, 5651063,
    5635783, 5620544, 5605347, 5590190, 5575075, 5560000, 5544966, 5529973,
    5515020, 5500108, 5485236, 5470404, 5455612, 5440861, 5426149, 5411477,
    5396844, 5382252, 5367698, 5353184, 5338710, 5324274, 5309878, 5295520,
    5281201, 5266921, 5252680, 5238477, 5224312, 5210186, 5196098, 5182048,
    5168036, 5154062, 5140126, 5126227, 5112366, 5098542, 5084756, 5071007,
    5057296, 5043621, 5029983, 5016383, 5002819, 4989291, 4975800, 4962346,
    4948928, 4935547, 4922201, 4908892, 4895618, 4882381, 4869179, 4856013,
    4842883, 4829788, 4816729, 4803704, 4790715, 4777762, 4764843, 4751959,
    4739110, 4726296, 4713516, 4700771, 4688060, 4675384, 4662742, 4650134,
    4637561, 4625021, 4612515, 4600043, 4587605, 4575200, 4562829, 4550491,
    4538187, 4525916, 4513678, 4501474, 4489302, 4477163, 4465057, 4452984,
    4440943, 4428935, 4416960, 4405016, 4393105, 4381227, 4369380, 4357566,
    4345783, 4334032, 4322313, 4310626, 4298970, 4287346, 4275753, 4264192,
    4252662, 4241163, 4229695, 4218258, 4206852, 4195477, 4184133, 4172819,
};

static __device__ __forceinline__ unsigned sk57_sdir(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ void sk57_cp16(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sk57_sdir(dst)), "l"(src), "r"(n) : "memory");
}
static __device__ __forceinline__ void sk57_cp4(void* dst, const void* src, int n) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(sk57_sdir(dst)), "l"(src), "r"(n) : "memory");
}
static __device__ __forceinline__ void sk57_cerrar() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
static __device__ __forceinline__ void sk57_esperar1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
static __device__ __forceinline__ void sk57_esperar0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
static __device__ __forceinline__ void sk57_ldmatrix(unsigned* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sk57_sdir(p)));
}
static __device__ __forceinline__ void sk57_mma(int* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// z de una key: producto por su escala en 64 bits; MINIT si la key no vale.
static __device__ __forceinline__ int sk57_z(int acc, int skf, int ok) {
    const int z = static_cast<int>((static_cast<long long>(acc) * skf) >> ZSH);
    return ok ? z : MINIT;
}

// ~2^62 / sn para sn en [2^31, 2^32): recta inicial y tres pasos de Newton (el de sk44).
static __device__ __forceinline__ unsigned sk57_reciproco(unsigned sn) {
    unsigned y = REC_C1 - __umulhi(REC_C2, sn);
    for (int i = 0; i < 3; ++i) {
        const unsigned e = 0x80000000u - __umulhi(sn, y);
        y = static_cast<unsigned>((static_cast<unsigned long long>(y) * e) >> 30);
    }
    return y;
}

// x * 2^e0 / S -> bits bf16, con y = 1/S normalizado (sk57_emu.a_bf16 y su llamada).
static __device__ __forceinline__ unsigned sk57_bf16(long long x, unsigned y, int e0) {
    const long long neg = x >> 63;
    const unsigned long long a = static_cast<unsigned long long>((x ^ neg) - neg);
    const int p = __clzll(static_cast<long long>(a | 1));
    const unsigned long long prod = __umul64hi(a << p, static_cast<unsigned long long>(y) << 32);
    const int pb = 63 - __clzll(static_cast<long long>(prod | 1));
    const int sh = max(pb - 7, 1);
    int mant = static_cast<int>((prod + (1ull << (sh - 1))) >> sh);
    const int sube = mant >> 8;
    const int e = pb + e0 - p + 127 + sube;
    mant >>= sube;
    int r = e * 128 + (mant & 127);
    r = e >= 255 ? 0x7f7f : r;
    r = e <= 0 ? 0 : r;
    r = a == 0 ? 0 : r;
    return static_cast<unsigned>(r) | (static_cast<unsigned>(neg) & 0x8000u);
}

// Los 8 signos del lane (bit r = signo negativo de la dim 8 lane + r).
static __device__ __forceinline__ unsigned sk57_signos(int lane) {
    const int w = lane >> 2;
    unsigned s = SK57_SG0;
    s = w == 1 ? SK57_SG1 : s;
    s = w == 2 ? SK57_SG2 : s;
    s = w == 3 ? SK57_SG3 : s;
    s = w == 4 ? SK57_SG4 : s;
    s = w == 5 ? SK57_SG5 : s;
    s = w == 6 ? SK57_SG6 : s;
    s = w == 7 ? SK57_SG7 : s;
    return (s >> (8 * (lane & 3))) & 255u;
}

// Mitad (128 bytes) que le toca al hilo de un vector de 256: 8 copias de 16 bytes.
static __device__ __forceinline__ void sk57_copiar8(unsigned char* dst, const signed char* src,
                                                    int n) {
#pragma unroll
    for (int c = 0; c < 8; ++c) sk57_cp16(dst + 16 * c, src + 16 * c, n);
}

// Las 4 filas de una ranura: m y XM de la fila del token. Una key cuenta si vale (sus
// direcciones, como en sk46) y si su posicion no pasa la del token.
extern "C" __global__ void __launch_bounds__(HILOS, 1)
sk57_qsa_causal(const signed char* Q,      // [T][8][256] int8, q rotada (de sk47)
                const int* mqb,            // [T][8] (de sk47)
                const signed char* pool,   // bloques de BLK bytes, alineado a 16
                const long long* posg,     // [T] posicion logica de cada token
                const int* t2r,            // [T] pedido de cada token
                const int* bt,             // [NREQ][BTS] tabla de bloques
                unsigned short* out,       // [T][8][256] bits bf16 (solo filas causales)
                int T, int BS, int MBS, int BLK, int BTS, int NREQ, int NB)
{
    extern __shared__ __align__(16) unsigned char sm[];
    const int tid = threadIdx.x, ranura = tid >> 7, th = tid & 127;
    const int warp = th >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok0 = blockIdx.x * NTB, tok = tok0 + ranura;

    int* tab = reinterpret_cast<int*>(sm + OFF_T);
    int* rpos = reinterpret_cast<int*>(sm + OFF_P);   // [NTB] posicion, -1 si no va
    int* rreq = rpos + NTB;                            // [NTB] pedido
    if (tid < 256) tab[tid] = SK57_TAB[tid];
    if (tid < NTB) {
        const int t = tok0 + tid;
        long long p = -1;
        int r = 0;
        if (t < T) {
            p = posg[t];
            r = t2r[t];
        }
        // -2: fila sin posicion (relleno del lote, pos -1): su lista es vacia y sk46
        // escribe ceros; aca tambien.
        rpos[tid] = (p >= 0 && p <= CAUSAL_MAX) ? static_cast<int>(p)
                  : (t < T && p < 0) ? -2 : -1;
        rreq[tid] = r;
    }
    __syncthreads();

    const int mipos = rpos[ranura], mireq = rreq[ranura];
    const long long fila0 = static_cast<long long>(tok) * G;
    if (mipos == -2) {
        uint4* o = reinterpret_cast<uint4*>(out + fila0 * QD);
        o[th] = make_uint4(0u, 0u, 0u, 0u);
        o[th + 128] = make_uint4(0u, 0u, 0u, 0u);
    }

    // Q como operando B de Q.K, fijo en registros (sk46): fila gid, dims 32 d + 16 r + 4 tig.
    unsigned qb[8][2];
    int mq[2] = {0, 0};
    if (mipos >= 0) {
        const signed char* qf = Q + (fila0 + gid) * QD + 4 * tig;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            qb[d][0] = *reinterpret_cast<const unsigned*>(qf + 32 * d);
            qb[d][1] = *reinterpret_cast<const unsigned*>(qf + 32 * d + 16);
        }
        mq[0] = mqb[fila0 + 2 * tig];
        mq[1] = mqb[fila0 + 2 * tig + 1];
    } else {
#pragma unroll
        for (int d = 0; d < 8; ++d) qb[d][0] = qb[d][1] = 0u;
    }

    const long long koff = static_cast<long long>(BS) * QD;
    const int lkey = th >> 1, lmit = (th & 1) * 128;
    const int lk = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), lc = 16 * (lane >> 4);
    const auto qk = [&](int et, int* c) {
        const unsigned char* fk = sm + OFF_K + (et * TK + lk) * KST + lc;
        c[0] = c[1] = c[2] = c[3] = 0;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            unsigned a[4];
            sk57_ldmatrix(a, fk + 32 * d);
            sk57_mma(c, a, qb[d]);
        }
    };
    int* pm = reinterpret_cast<int*>(sm + OFF_M) + ranura * 4 * G;
    int* px = reinterpret_cast<int*>(sm + OFF_X) + ranura * 4;
    long long* pss = reinterpret_cast<long long*>(sm + OFF_S) + ranura * 4 * G;
    unsigned char* pwr = sm + OFF_W + ranura * G * WST;

    for (int g = 0; g < NTB; ++g) {
        // Un grupo por pedido: las ranuras causales con el pedido de g (la primera vez).
        const int rg = rreq[g];
        if (rpos[g] < 0) continue;
        int visto = 0, maxpos = 0;
        for (int h = 0; h < NTB; ++h) {
            const int igual = (rpos[h] >= 0) & (rreq[h] == rg);
            if (h < g) visto |= igual;
            else if (igual) maxpos = max(maxpos, rpos[h]);
        }
        if (visto) continue;
        const int mia = (mipos >= 0) & (mireq == rg);
        const int ntiles = maxpos / TK + 1;
        const int reqok = (rg >= 0) & (rg < NREQ);
        const int* btr = bt + static_cast<long long>(min(max(rg, 0), NREQ - 1)) * BTS;

        // Direcciones de la key j (las de sk46 con pos = j); ok 0 pasado maxpos.
        const auto dir = [&](int j, int& ok, long long& base) -> int {
            const unsigned ps = static_cast<unsigned>(j);
            const unsigned pag = __umulhi(ps, static_cast<unsigned>(MBS));
            const unsigned off = ps - pag * static_cast<unsigned>(BS);
            const int pb = btr[min(pag, static_cast<unsigned>(BTS - 1))];
            ok = (j <= maxpos) & reqok & (pag < static_cast<unsigned>(BTS))
               & (off < static_cast<unsigned>(BS)) & (pb >= 0) & (pb < NB);
            base = static_cast<long long>(pb & -ok) * BLK;
            return static_cast<int>(off & -ok);
        };
        // ranura 0: K, escalas y validez; ranura 1: V (solo en la pasada B).
        const auto cargar_k = [&](int tile, int et) {
            if (ranura != 0) return;
            const int j = tile * TK + lkey;
            int ok;
            long long base;
            const int fh = dir(j, ok, base);
            const int ek = et * TK + lkey;
            sk57_copiar8(sm + OFF_K + ek * KST + lmit, pool + base + fh * QD + lmit, ok << 4);
            sk57_cp4(sm + OFF_E + ek * 4, pool + base + 2 * koff + fh * 4, ok << 2);
            *reinterpret_cast<int*>(sm + OFF_F + ek * 4) = ok;
        };
        const auto cargar_v = [&](int tile, int et) {
            if (ranura != 1) return;
            const int j = tile * TK + lkey;
            int ok;
            long long base;
            const int fh = dir(j, ok, base);
            sk57_copiar8(sm + OFF_V + (et * TK + lkey) * KST + lmit,
                         pool + base + koff + fh * QD + lmit, ok << 4);
        };

        // ---- Pasada A: maximo exacto de cada fila y XM sobre las keys 0..pos ----
        int m[2] = {MINIT, MINIT};
        int xm = 0;
        cargar_k(0, 0);
        sk57_cerrar();
        for (int it = 0; it < ntiles; ++it) {
            const int et = it & 1;
            cargar_k(it + 1, et ^ 1);           // it + 1 = ntiles: pasado maxpos, 0 bytes
            sk57_cerrar();
            sk57_esperar1();
            __syncthreads();
            if (mia) {
                int c[4];
                qk(et, c);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    const int key = warp * 16 + gid + 8 * f;
                    const int ek = et * TK + key;
                    const int skf = *reinterpret_cast<const short*>(sm + OFF_E + ek * 4);
                    const int svb =
                        *reinterpret_cast<const unsigned short*>(sm + OFF_E + ek * 4 + 2);
                    const int ok = *reinterpret_cast<const int*>(sm + OFF_F + ek * 4)
                                 & (it * TK + key <= mipos);
                    m[0] = max(m[0], sk57_z(c[2 * f], skf, ok));
                    m[1] = max(m[1], sk57_z(c[2 * f + 1], skf, ok));
                    xm = max(xm, max(svb >> 10, 1) & -ok);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            m[b] = max(m[b], __shfl_xor_sync(0xffffffffu, m[b], 4));
            m[b] = max(m[b], __shfl_xor_sync(0xffffffffu, m[b], 8));
            m[b] = max(m[b], __shfl_xor_sync(0xffffffffu, m[b], 16));
            pm[warp * G + 2 * tig + b] = m[b];
        }
#pragma unroll
        for (int s = 16; s; s >>= 1) xm = max(xm, __shfl_xor_sync(0xffffffffu, xm, s));
        px[warp] = xm;
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int r = 2 * tig + b;
            m[b] = max(max(pm[r], pm[G + r]), max(pm[2 * G + r], pm[3 * G + r]));
        }
        xm = max(max(px[0], px[1]), max(px[2], px[3]));
        sk57_esperar0();
        __syncthreads();

        // ---- Pasada B: pesos, P.V en tres planos y suma de pesos (sk46) ----
        long long S[2] = {0, 0};
        int oh[4][4], om[4][4], ol[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) oh[i][e] = om[i][e] = ol[i][e] = 0;
        cargar_k(0, 0);
        cargar_v(0, 0);
        sk57_cerrar();
        for (int it = 0; it < ntiles; ++it) {
            const int et = it & 1;
            cargar_k(it + 1, et ^ 1);
            cargar_v(it + 1, et ^ 1);
            sk57_cerrar();
            sk57_esperar1();
            __syncthreads();
            if (mia) {
                int c[4];
                qk(et, c);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    const int key = warp * 16 + gid + 8 * f;
                    const int ek = et * TK + key;
                    const int skf = *reinterpret_cast<const short*>(sm + OFF_E + ek * 4);
                    const int svb =
                        *reinterpret_cast<const unsigned short*>(sm + OFF_E + ek * 4 + 2);
                    const int ok = *reinterpret_cast<const int*>(sm + OFF_F + ek * 4)
                                 & (it * TK + key <= mipos);
                    const int ev = svb >> 10;
                    const long long sig = ev ? (1024 | (svb & 1023)) : (svb & 1023);
                    const int sh = min(xm - max(ev, 1) + 11, 63);
                    const int lugar = (key & 48) | ((key & 3) << 2) | ((key >> 2) & 3);
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const long long d =
                            static_cast<long long>(m[b]) - sk57_z(c[2 * f + b], skf, ok);
                        const long long tq = (d * mq[b] + 32768) >> 16;
                        const int t = static_cast<int>(min(max(tq, 0ll),
                                                           static_cast<long long>(TMAX)));
                        const int n = t >> 8;
                        int w = (tab[t & 255] + ((1 << n) >> 1)) >> n;
                        w = n >= OCT ? 0 : w;
                        w &= -ok;
                        S[b] += w;
                        const int wp = static_cast<int>((w * sig + (1ll << (sh - 1))) >> sh);
                        const int hi = (wp + 0x8080) >> 16;
                        const int rem = wp - (hi << 16);
                        const int mid = (rem + 128) >> 8;
                        unsigned char* pw = pwr + (2 * tig + b) * WST + lugar;
                        pw[0] = static_cast<unsigned char>(hi);
                        pw[TK] = static_cast<unsigned char>(mid);
                        pw[2 * TK] = static_cast<unsigned char>(rem - (mid << 8));
                    }
                }
            }
            __syncthreads();                // los pesos del tile, de los 4 warps, en shared
            if (mia) {
#pragma unroll
                for (int kk = 0; kk < TK; kk += 32) {
                    const unsigned char* pw = pwr + gid * WST + kk + 4 * tig;
                    const unsigned wh[2] = {*reinterpret_cast<const unsigned*>(pw),
                                            *reinterpret_cast<const unsigned*>(pw + 16)};
                    const unsigned wm[2] = {*reinterpret_cast<const unsigned*>(pw + TK),
                                            *reinterpret_cast<const unsigned*>(pw + TK + 16)};
                    const unsigned wl[2] = {
                        *reinterpret_cast<const unsigned*>(pw + 2 * TK),
                        *reinterpret_cast<const unsigned*>(pw + 2 * TK + 16)};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const unsigned char* pv = sm + OFF_V + (et * TK + kk + tig) * KST
                                                + (warp * 4 + i) * 16 + 2 * gid;
                        unsigned a[4];
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {
                            const unsigned char* pz = pv + 16 * cc * KST;
                            const unsigned x0 = *reinterpret_cast<const unsigned short*>(pz);
                            const unsigned x1 =
                                *reinterpret_cast<const unsigned short*>(pz + 4 * KST);
                            const unsigned x2 =
                                *reinterpret_cast<const unsigned short*>(pz + 8 * KST);
                            const unsigned x3 =
                                *reinterpret_cast<const unsigned short*>(pz + 12 * KST);
                            a[2 * cc] = (x0 & 255) | ((x1 & 255) << 8) | ((x2 & 255) << 16)
                                      | (x3 << 24);
                            a[2 * cc + 1] = (x0 >> 8) | (x1 & 0xff00) | ((x2 & 0xff00) << 8)
                                          | ((x3 & 0xff00) << 16);
                        }
                        sk57_mma(oh[i], a, wh);
                        sk57_mma(om[i], a, wm);
                        sk57_mma(ol[i], a, wl);
                    }
                }
            }
            __syncthreads();                // etapa y pesos libres para el tile siguiente
        }
        sk57_esperar0();
        __syncthreads();                    // la ultima carga (ceros) no pisa a so

        // ---- Epilogo de sk46 (sin partir) por ranura: so de la ranura en la etapa K ----
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            S[b] += __shfl_xor_sync(0xffffffffu, S[b], 4);
            S[b] += __shfl_xor_sync(0xffffffffu, S[b], 8);
            S[b] += __shfl_xor_sync(0xffffffffu, S[b], 16);
            pss[warp * G + 2 * tig + b] = S[b];
        }
        long long* so = reinterpret_cast<long long*>(sm + OFF_K) + ranura * G * QD;
        if (mia) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int fila = 2 * tig + (e & 1);
                    const int dim = warp * 64 + 16 * i + 2 * gid + (e >> 1);
                    so[fila * QD + dim] = (static_cast<long long>(oh[i][e]) << 16)
                                        + (static_cast<long long>(om[i][e]) << 8) + ol[i][e];
                }
        }
        __syncthreads();
        if (mia) {
            const unsigned signos = sk57_signos(lane);
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int fila = 2 * warp + rr;
                long long u[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) u[r] = so[fila * QD + 8 * lane + r];
#pragma unroll
                for (int h = 1; h < 8; h <<= 1)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        if (!(i & h)) {
                            const long long a = u[i], b = u[i + h];
                            u[i] = a + b;
                            u[i + h] = a - b;
                        }
#pragma unroll
                for (int s = 0; s < 5; ++s) {
                    const long long n = -static_cast<long long>((lane >> s) & 1);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const long long o = __shfl_xor_sync(0xffffffffu, u[r], 1 << s);
                        u[r] = o + ((u[r] ^ n) - n);
                    }
                }
                const long long sx = max(pss[fila] + pss[G + fila] + pss[2 * G + fila]
                                         + pss[3 * G + fila], 1ll);
                const int L = __clzll(sx);
                const unsigned y = sk57_reciproco(static_cast<unsigned>(
                    (static_cast<unsigned long long>(sx) << L) >> 32));
                const int e0 = xm + L - 80;
                unsigned pk[4];
#pragma unroll
                for (int r = 0; r < 8; r += 2) {
                    const long long n0 = -static_cast<long long>((signos >> r) & 1u);
                    const long long n1 = -static_cast<long long>((signos >> (r + 1)) & 1u);
                    const unsigned b0 = sk57_bf16((u[r] ^ n0) - n0, y, e0);
                    const unsigned b1 = sk57_bf16((u[r + 1] ^ n1) - n1, y, e0);
                    pk[r >> 1] = b0 | (b1 << 16);
                }
                *reinterpret_cast<uint4*>(out + (fila0 + fila) * QD + 8 * lane) =
                    make_uint4(pk[0], pk[1], pk[2], pk[3]);
            }
        }
        __syncthreads();                    // so vive en la etapa K del grupo siguiente
    }
}
