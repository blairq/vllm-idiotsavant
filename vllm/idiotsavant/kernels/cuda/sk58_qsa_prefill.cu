// SPDX-License-Identifier: Apache-2.0
// FORMA-Q4: tp=2 filas=* entrada=int8 estado=int8
//
// SK-58 - sk46_qsa_partes para el prefill (P = 1, un lanzamiento) con la latencia
// escondida. Archivo nuevo: sk45, sk46 y sk47 quedan como estaban; no lo usa el 27B.
//
// PTX-FP sk58_qsa_prefill: 0
// SASS-FP sk58_qsa_prefill: 0
//
// Forma: TP = 2 (por placa 8 cabezas Q, 1 KV, 256 dims; el host lo exige). Entra q int8
// [T][8][256] y mqb [T][8] de sk47, KV int8 de sk47, la lista del indexador int32
// [T][2051] (-1 = sin key) y posiciones int64 [T]; sale bf16 [T][8][256] en las filas con
// pos > causal_max. Un bloque por fila: cualquier T >= 1, cualquier lista (tambien la de
// una fila de arbol: la atencion es por lista). BS <= 4096 y menos de 2^19 bloques: con la
// llave, si no se cumple es error al ligar la cache (qsa_kv_int8.py), no se cae a sk46.
//
// Por que: sk46 con P = 1 tarda ~100 us por token con la KV en L2 o fuera de ella (mismo
// tiempo: lo limita la latencia). Un bloque de 4 warps por SM (73.744 B de shared), una
// cadena de tres cargas dependientes por tile (idx -> tabla de bloques -> cp.async) y dos
// etapas. Cambia, contra sk46:
//
// - Direcciones al principio: los 128 hilos traducen los 2051 indices a (bloque fisico,
//   offset) en una tabla de shared (int32: bloque << 12 | offset, -1 sin key) antes del
//   primer tile; adentro del bucle no hay cargas dependientes.
// - Tiles de 32 keys (NT = 65): K y V de dos etapas en 34.816 B; con todo, 48.544 B de
//   shared y dos bloques por SM (8 warps) en lugar de uno.
// - Q.K con las 8 filas de query como M (relleno a 16, la mitad del MMA en cero) y las
//   keys como N: cada warp 8 keys, sin cruzar warps; el resultado entero es el mismo.
// - La pasada A solo lee K: usa esos 34.816 B como cuatro etapas (tres tiles adelante).
// - Termina en el ultimo tile con alguna key valida (las listas con -1 al final).
// - Filas: si pos <= causal_max no hace nada (esas, y las de pos < 0, las escribe sk57);
//   causal_max = -1: todas las de pos >= 0.
//
// No se evito releer K en la pasada B: guardar z (8 filas x 2051 keys x 4 B = 66 KB por
// token) no entra en la shared de dos bloques; queda para despues de medir.
//
// Mismos bits que sk46 para toda lista (especificacion: sk45_emu): m y XM son maximos y
// O y S sumas enteras; los pesos, los tres planos, el epilogo y la H entera son los de
// sk46 linea por linea. Requisitos del host (los comprueba qsa_kv_int8_q4.py): BS <=
// 4096 y NB < 2^19 (la tabla empaquetada).
#define QD 256
#define G 8
#define NIDX 2051
#define TK 32
#define NT 65
#define NTAB (NT * TK)
#define ETA 4
#define KST 272
#define WST 112
#define ZSH 13
#define OCT 24
#define TMAX (OCT * 256)
#define MINIT (-(1 << 30))
#define REC_C1 3031741621u
#define REC_C2 2021161081u
#define SK58_SG0 0xffc80f27u
#define SK58_SG1 0x9d2b0362u
#define SK58_SG2 0x53b88c02u
#define SK58_SG3 0x6e4ce672u
#define SK58_SG4 0x707fcfe5u
#define SK58_SG5 0xaa78588cu
#define SK58_SG6 0x39bfb57eu
#define SK58_SG7 0x0465ef7eu
#define OFF_K 0
#define OFF_V (2 * TK * KST)
#define OFF_E (4 * TK * KST)
#define OFF_F (OFF_E + ETA * TK * 4)
#define OFF_W (OFF_F + ETA * TK * 4)
#define OFF_M (OFF_W + G * WST)
#define OFF_X (OFF_M + 4 * G * 4)
#define OFF_S (OFF_X + 4 * 4)
#define OFF_T (OFF_S + 4 * G * 8)
#define OFF_D (OFF_T + 256 * 4)
#define OFF_U (OFF_D + NTAB * 4)
#define SK58_SHARED (OFF_U + 16)

// round(127 * 2^16 * 2^(-f/256)), f = 0..255 (sk58_emu.TAB; el test compara).
static __device__ const int SK58_TAB[256] = {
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

static __device__ __forceinline__ unsigned sk58_sdir(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ void sk58_cp16(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sk58_sdir(dst)), "l"(src), "r"(n) : "memory");
}
static __device__ __forceinline__ void sk58_cp4(void* dst, const void* src, int n) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(sk58_sdir(dst)), "l"(src), "r"(n) : "memory");
}
static __device__ __forceinline__ void sk58_cerrar() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
static __device__ __forceinline__ void sk58_esperar1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
static __device__ __forceinline__ void sk58_esperar3() {
    asm volatile("cp.async.wait_group 3;\n" ::: "memory");
}
static __device__ __forceinline__ void sk58_esperar0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
static __device__ __forceinline__ void sk58_mma(int* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// z de una key: producto por su escala en 64 bits; MINIT si la key no vale.
static __device__ __forceinline__ int sk58_z(int acc, int skf, int ok) {
    const int z = static_cast<int>((static_cast<long long>(acc) * skf) >> ZSH);
    return ok ? z : MINIT;
}

// ~2^62 / sn para sn en [2^31, 2^32): recta inicial y tres pasos de Newton (el de sk44).
static __device__ __forceinline__ unsigned sk58_reciproco(unsigned sn) {
    unsigned y = REC_C1 - __umulhi(REC_C2, sn);
    for (int i = 0; i < 3; ++i) {
        const unsigned e = 0x80000000u - __umulhi(sn, y);
        y = static_cast<unsigned>((static_cast<unsigned long long>(y) * e) >> 30);
    }
    return y;
}

// x * 2^e0 / S -> bits bf16, con y = 1/S normalizado (sk58_emu.a_bf16 y su llamada).
static __device__ __forceinline__ unsigned sk58_bf16(long long x, unsigned y, int e0) {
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
static __device__ __forceinline__ unsigned sk58_signos(int lane) {
    const int w = lane >> 2;
    unsigned s = SK58_SG0;
    s = w == 1 ? SK58_SG1 : s;
    s = w == 2 ? SK58_SG2 : s;
    s = w == 3 ? SK58_SG3 : s;
    s = w == 4 ? SK58_SG4 : s;
    s = w == 5 ? SK58_SG5 : s;
    s = w == 6 ? SK58_SG6 : s;
    s = w == 7 ? SK58_SG7 : s;
    return (s >> (8 * (lane & 3))) & 255u;
}

// Cuatro copias de 16 bytes: el cuarto (64 bytes) de un vector de 256 que le toca al hilo.
static __device__ __forceinline__ void sk58_copiar4(unsigned char* dst, const signed char* src,
                                                    int n) {
#pragma unroll
    for (int c = 0; c < 4; ++c) sk58_cp16(dst + 16 * c, src + 16 * c, n);
}

extern "C" __global__ void __launch_bounds__(128, 2)
sk58_qsa_prefill(const signed char* Q,      // [T][8][256] int8, q rotada (de sk47)
                 const int* mqb,            // [T][8] (de sk47)
                 const signed char* pool,   // bloques de BLK bytes, alineado a 16
                 const int* idx,            // [T][2051] posiciones logicas; -1 = sin key
                 const int* t2r,            // [T] pedido de cada token
                 const int* bt,             // [NREQ][BTS] tabla de bloques
                 const long long* posg,     // [T] posicion logica de cada token
                 unsigned short* out,       // [T][8][256] bits bf16
                 int BS, int MBS, int BLK, int BTS, int NREQ, int NB, int causal_max)
{
    extern __shared__ __align__(16) unsigned char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = blockIdx.x;
    if (posg[tok] <= static_cast<long long>(causal_max)) return;   // la atiende sk57
    const long long fila0 = static_cast<long long>(tok) * G;

    int* tab = reinterpret_cast<int*>(sm + OFF_T);
    int* dirs = reinterpret_cast<int*>(sm + OFF_D);
    int* ultimo = reinterpret_cast<int*>(sm + OFF_U);
    tab[tid] = SK58_TAB[tid];
    tab[tid + 128] = SK58_TAB[tid + 128];
    if (tid == 0) *ultimo = -1;

    const int req = t2r[tok];
    const int reqok = (req >= 0) & (req < NREQ);
    const int* btr = bt + static_cast<long long>(min(max(req, 0), NREQ - 1)) * BTS;
    const int* idxr = idx + static_cast<long long>(tok) * NIDX;
    const long long koff = static_cast<long long>(BS) * QD;
    __syncthreads();

    // ---- Direcciones de la lista (las de sk46): bloque << 12 | offset, o -1 ----
    int mio = -1;
    for (int i = tid; i < NTAB; i += 128) {
        const int pos = i < NIDX ? idxr[i] : -1;
        const unsigned ps = static_cast<unsigned>(max(pos, 0));
        const unsigned pag = __umulhi(ps, static_cast<unsigned>(MBS));
        const unsigned off = ps - pag * static_cast<unsigned>(BS);
        const int pb = btr[min(pag, static_cast<unsigned>(BTS - 1))];
        const int ok = (i < NIDX) & (pos >= 0) & reqok & (pag < static_cast<unsigned>(BTS))
                     & (off < static_cast<unsigned>(BS)) & (pb >= 0) & (pb < NB);
        dirs[i] = ok ? ((pb << 12) | static_cast<int>(off)) : -1;
        mio = ok ? i : mio;
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) mio = max(mio, __shfl_xor_sync(0xffffffffu, mio, s));
    if (lane == 0) atomicMax(ultimo, mio);

    // Q como operando A de Q.K: fila gid (las filas 8..15 del MMA en cero),
    // dims 32 d + 16 r + 4 tig.
    unsigned qa[8][2];
    {
        const signed char* qf = Q + (fila0 + gid) * QD + 4 * tig;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            qa[d][0] = *reinterpret_cast<const unsigned*>(qf + 32 * d);
            qa[d][1] = *reinterpret_cast<const unsigned*>(qf + 32 * d + 16);
        }
    }
    const int mq = mqb[fila0 + gid];
    __syncthreads();
    const int ntiles = *ultimo >= 0 ? *ultimo / TK + 1 : 0;   // 0 si no hay keys

    // Carga: el hilo trae el cuarto (tid & 3) de la key tid >> 2 del tile.
    const int lkey = tid >> 2, lcua = (tid & 3) * 64;
    const auto entrada = [&](int tile, int& ok, long long& base) -> int {
        const int i = tile * TK + lkey;
        const int en = i < NTAB ? dirs[i] : -1;
        ok = en >= 0;
        base = static_cast<long long>((en >> 12) & -ok) * BLK;
        return en & 4095 & -ok;
    };
    const auto cargar_k = [&](int tile, int e) {
        int ok;
        long long base;
        const int fh = entrada(tile, ok, base);
        const int ek = e * TK + lkey;
        sk58_copiar4(sm + OFF_K + ek * KST + lcua, pool + base + fh * QD + lcua, ok << 4);
        if ((tid & 3) == 0) {
            sk58_cp4(sm + OFF_E + ek * 4, pool + base + 2 * koff + fh * 4, ok << 2);
            *reinterpret_cast<int*>(sm + OFF_F + ek * 4) = ok;
        }
    };
    const auto cargar_kv = [&](int tile, int e) {
        int ok;
        long long base;
        const int fh = entrada(tile, ok, base);
        const int ek = e * TK + lkey;
        sk58_copiar4(sm + OFF_K + ek * KST + lcua, pool + base + fh * QD + lcua, ok << 4);
        sk58_copiar4(sm + OFF_V + ek * KST + lcua, pool + base + koff + fh * QD + lcua,
                     ok << 4);
        if ((tid & 3) == 0) {
            sk58_cp4(sm + OFF_E + ek * 4, pool + base + 2 * koff + fh * 4, ok << 2);
            *reinterpret_cast<int*>(sm + OFF_F + ek * 4) = ok;
        }
    };

    // Q.K de las 8 keys del warp: c[j] = key 8 warp + 2 tig + j, fila gid.
    const auto qk = [&](int e, int* c) {
        const unsigned char* fk = sm + OFF_K + (e * TK + warp * 8 + gid) * KST + 4 * tig;
        int r[4] = {0, 0, 0, 0};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const unsigned a[4] = {qa[d][0], 0u, qa[d][1], 0u};
            const unsigned b[2] = {*reinterpret_cast<const unsigned*>(fk + 32 * d),
                                   *reinterpret_cast<const unsigned*>(fk + 32 * d + 16)};
            sk58_mma(r, a, b);
        }
        c[0] = r[0];
        c[1] = r[1];
    };

    // ---- Pasada A: maximo exacto de la fila gid y XM, cuatro etapas de K ----
    int m = MINIT, xm = 0;
#pragma unroll
    for (int s = 0; s < ETA - 1; ++s) {
        cargar_k(s, s);
        sk58_cerrar();
    }
    for (int it = 0; it < ntiles; ++it) {
        const int e = it & (ETA - 1);
        cargar_k(it + ETA - 1, (it + ETA - 1) & (ETA - 1));   // pasado ntiles: 0 bytes
        sk58_cerrar();
        sk58_esperar3();
        __syncthreads();
        int c[2];
        qk(e, c);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ek = e * TK + warp * 8 + 2 * tig + j;
            const int skf = *reinterpret_cast<const short*>(sm + OFF_E + ek * 4);
            const int svb = *reinterpret_cast<const unsigned short*>(sm + OFF_E + ek * 4 + 2);
            const int ok = *reinterpret_cast<const int*>(sm + OFF_F + ek * 4);
            m = max(m, sk58_z(c[j], skf, ok));
            xm = max(xm, max(svb >> 10, 1) & -ok);
        }
        __syncthreads();                    // nadie lee la etapa cuando se la vuelve a cargar
    }
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
    if (tig == 0) *reinterpret_cast<int*>(sm + OFF_M + (warp * G + gid) * 4) = m;
#pragma unroll
    for (int s = 16; s; s >>= 1) xm = max(xm, __shfl_xor_sync(0xffffffffu, xm, s));
    if (lane == 0) *reinterpret_cast<int*>(sm + OFF_X + warp * 4) = xm;
    sk58_esperar0();
    __syncthreads();
    {
        const int* pm = reinterpret_cast<const int*>(sm + OFF_M) + gid;
        m = max(max(pm[0], pm[G]), max(pm[2 * G], pm[3 * G]));
        const int* px = reinterpret_cast<const int*>(sm + OFF_X);
        xm = max(max(px[0], px[1]), max(px[2], px[3]));
    }

    // ---- Pasada B: pesos, P.V en tres planos y suma de pesos (sk46, tiles de 32) ----
    long long S = 0;
    int oh[4][4], om[4][4], ol[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) oh[i][e] = om[i][e] = ol[i][e] = 0;
    cargar_kv(0, 0);
    sk58_cerrar();
    for (int it = 0; it < ntiles; ++it) {
        const int e = it & 1;
        cargar_kv(it + 1, e ^ 1);
        sk58_cerrar();
        sk58_esperar1();
        __syncthreads();
        int c[2];
        qk(e, c);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int key = warp * 8 + 2 * tig + j;
            const int ek = e * TK + key;
            const int skf = *reinterpret_cast<const short*>(sm + OFF_E + ek * 4);
            const int svb = *reinterpret_cast<const unsigned short*>(sm + OFF_E + ek * 4 + 2);
            const int ok = *reinterpret_cast<const int*>(sm + OFF_F + ek * 4);
            const int ev = svb >> 10;
            const long long sig = ev ? (1024 | (svb & 1023)) : (svb & 1023);
            const int sh = min(xm - max(ev, 1) + 11, 63);
            const int lugar = (key & 48) | ((key & 3) << 2) | ((key >> 2) & 3);
            const long long d = static_cast<long long>(m) - sk58_z(c[j], skf, ok);
            const long long tq = (d * mq + 32768) >> 16;
            const int t = static_cast<int>(min(max(tq, 0ll), static_cast<long long>(TMAX)));
            const int n = t >> 8;
            int w = (tab[t & 255] + ((1 << n) >> 1)) >> n;
            w = n >= OCT ? 0 : w;
            w &= -ok;
            S += w;
            const int wp = static_cast<int>((w * sig + (1ll << (sh - 1))) >> sh);
            const int hi = (wp + 0x8080) >> 16;
            const int rem = wp - (hi << 16);
            const int mid = (rem + 128) >> 8;
            unsigned char* pw = sm + OFF_W + gid * WST + lugar;
            pw[0] = static_cast<unsigned char>(hi);
            pw[TK] = static_cast<unsigned char>(mid);
            pw[2 * TK] = static_cast<unsigned char>(rem - (mid << 8));
        }
        __syncthreads();                    // los pesos del tile, de los 4 warps, en shared
        {
            const unsigned char* pw = sm + OFF_W + gid * WST + 4 * tig;
            const unsigned wh[2] = {*reinterpret_cast<const unsigned*>(pw),
                                    *reinterpret_cast<const unsigned*>(pw + 16)};
            const unsigned wm[2] = {*reinterpret_cast<const unsigned*>(pw + TK),
                                    *reinterpret_cast<const unsigned*>(pw + TK + 16)};
            const unsigned wl[2] = {*reinterpret_cast<const unsigned*>(pw + 2 * TK),
                                    *reinterpret_cast<const unsigned*>(pw + 2 * TK + 16)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned char* pv = sm + OFF_V + (e * TK + tig) * KST
                                        + (warp * 4 + i) * 16 + 2 * gid;
                unsigned a[4];
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const unsigned char* pz = pv + 16 * cc * KST;
                    const unsigned x0 = *reinterpret_cast<const unsigned short*>(pz);
                    const unsigned x1 = *reinterpret_cast<const unsigned short*>(pz + 4 * KST);
                    const unsigned x2 = *reinterpret_cast<const unsigned short*>(pz + 8 * KST);
                    const unsigned x3 = *reinterpret_cast<const unsigned short*>(pz + 12 * KST);
                    a[2 * cc] = (x0 & 255) | ((x1 & 255) << 8) | ((x2 & 255) << 16) | (x3 << 24);
                    a[2 * cc + 1] = (x0 >> 8) | (x1 & 0xff00) | ((x2 & 0xff00) << 8)
                                  | ((x3 & 0xff00) << 16);
                }
                sk58_mma(oh[i], a, wh);
                sk58_mma(om[i], a, wm);
                sk58_mma(ol[i], a, wl);
            }
        }
        __syncthreads();                    // etapa y pesos libres para el tile siguiente
    }
    sk58_esperar0();
    __syncthreads();                        // la ultima carga (ceros) no pisa a so

    // ---- Epilogo de sk46 (sin partir): S entre lanes y warps, O a shared, H, 1/S, bf16 ----
    S += __shfl_xor_sync(0xffffffffu, S, 1);
    S += __shfl_xor_sync(0xffffffffu, S, 2);
    if (tig == 0) *reinterpret_cast<long long*>(sm + OFF_S + (warp * G + gid) * 8) = S;
    long long* so = reinterpret_cast<long long*>(sm + OFF_K);   // [8][256], etapas libres
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int fila = 2 * tig + (e & 1), dim = warp * 64 + 16 * i + 2 * gid + (e >> 1);
            so[fila * QD + dim] = (static_cast<long long>(oh[i][e]) << 16)
                                + (static_cast<long long>(om[i][e]) << 8) + ol[i][e];
        }
    __syncthreads();

    const unsigned signos = sk58_signos(lane);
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
        const long long* ps = reinterpret_cast<const long long*>(sm + OFF_S + fila * 8);
        const long long sx = max(ps[0] + ps[G] + ps[2 * G] + ps[3 * G], 1ll);
        const int L = __clzll(sx);
        const unsigned y = sk58_reciproco(static_cast<unsigned>(
            (static_cast<unsigned long long>(sx) << L) >> 32));
        const int e0 = xm + L - 80;
        unsigned pk[4];
#pragma unroll
        for (int r = 0; r < 8; r += 2) {
            const long long n0 = -static_cast<long long>((signos >> r) & 1u);
            const long long n1 = -static_cast<long long>((signos >> (r + 1)) & 1u);
            const unsigned b0 = sk58_bf16((u[r] ^ n0) - n0, y, e0);
            const unsigned b1 = sk58_bf16((u[r + 1] ^ n1) - n1, y, e0);
            pk[r >> 1] = b0 | (b1 << 16);
        }
        *reinterpret_cast<uint4*>(out + (fila0 + fila) * QD + 8 * lane) =
            make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
}
