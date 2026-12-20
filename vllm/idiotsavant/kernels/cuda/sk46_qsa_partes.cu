// SPDX-License-Identifier: Apache-2.0
//
// SK-46 - sk45_qsa_decode partido en P piezas por token (copia de sk45; sk45 y sk44 quedan
// como estaban). Mismos bits que sk45 para cualquier P: la especificacion es
// tools/idiotsavant/qwen4/sk45_emu.py y la de las piezas, sk46_emu.py. Formato de la
// KV: docs/idiotsavant/qwen4/FORMATO_KV.md.
//
// PTX-FP sk46_qsa_partes: 0
// SASS-FP sk46_qsa_partes: 0
// FORMA-Q4: tp=2 filas=* entrada=bf16 estado=int8
//
// Por que: sk45 usa un bloque por token, 1 SM de 82 con T = 1 (99 us por capa). Aca la
// grilla es (T, P) y la pieza p recorre los tiles [p TP, min(p TP + TP, 33)) de la lista
// (TP y P = ceil(33 / TP) los elige el host; sin divisiones en el kernel).
//
// Union exacta. Los pesos de sk45 dependen del maximo m de la fila y de XM sobre TODA la
// lista, y t = ((m - z) mqb + 2^15) >> 16 no se separa por piezas con redondeo. Por eso hay
// dos fases, y despues todo es suma de enteros (asociativa: el orden de llegada no cambia
// un bit):
//   fase 0 (solo P > 1): cada pieza hace la pasada A sobre sus tiles y escribe sus 8
//          maximos y su XM en mx [T][P][16] (int32).
//   fase 1: cada pieza junta m y XM de las P piezas (max), hace la pasada B sobre sus
//          tiles y suma O (int64 [8][256]) y S (int64 [8]) con red.add en acc [T][8 * 256 + 8];
//          el ultimo bloque del token (contador cont [T]) lee acc, lo vuelve a cero, pone
//          cont en 0 y hace el epilogo de sk45. Con P = 1 la fase 1 hace la pasada A adentro
//          y no toca mx, acc ni cont: es sk45 tal cual (un lanzamiento; prefill).
// Una sola fase con barrera entre bloques necesitaria que los T P bloques esten residentes
// a la vez (no hay garantia sin lanzamiento cooperativo, y el all-reduce entre placas
// tambien espera activo): se eligio un lanzamiento corto mas (fase 0) solo cuando P > 1.
// acc y cont arrancan en cero (los pone el host una vez) y quedan en cero despues de cada
// token; mx no hace falta limpiarlo (se escribe entero en cada fase 0).
//
// Lo de adentro (direcciones, Q.K, pesos de 23 bits, tres planos, epilogo, H entera, 1/S,
// bf16) es el de sk45, linea por linea; ver su cabecera.
#ifndef CON_SIG
#define CON_SIG 0
#endif
#if CON_SIG
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float sk46_exp_det(float t) {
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

__device__ __forceinline__ float sk46_rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.f), y);
    return y;
}
#endif
#define QD 256
#define G 8
#define NIDX 2051
#define TK 64
#define NT 33
#define KST 272
#define WST 208
#define ZSH 13
#define OCT 24
#define TMAX (OCT * 256)
#define MINIT (-(1 << 30))
#define REC_C1 3031741621u
#define REC_C2 2021161081u
#define SK46_SG0 0xffc80f27u
#define SK46_SG1 0x9d2b0362u
#define SK46_SG2 0x53b88c02u
#define SK46_SG3 0x6e4ce672u
#define SK46_SG4 0x707fcfe5u
#define SK46_SG5 0xaa78588cu
#define SK46_SG6 0x39bfb57eu
#define SK46_SG7 0x0465ef7eu
#define OFF_K 0
#define OFF_V (2 * TK * KST)
#define OFF_E (4 * TK * KST)
#define OFF_F (OFF_E + 2 * TK * 4)
#define OFF_W (OFF_F + 2 * TK * 4)
#define OFF_M (OFF_W + G * WST)
#define OFF_X (OFF_M + 4 * G * 4)
#define OFF_S (OFF_X + 4 * 4)
#define OFF_T (OFF_S + 4 * G * 8)
#define SK46_SHARED (OFF_T + 256 * 4)

// round(127 * 2^16 * 2^(-f/256)), f = 0..255 (sk46_emu.TAB; el test compara).
// En __constant__ (sm_86: broadcast 1 ciclo, ahorra 1 KB de shared y copia de prologo).
static __constant__ int SK46_TAB[256] = {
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

static __device__ __forceinline__ unsigned sk46_sdir(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ void sk46_cp16(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sk46_sdir(dst)), "l"(src), "r"(n) : "memory");
}
static __device__ __forceinline__ void sk46_cp4(void* dst, const void* src, int n) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(sk46_sdir(dst)), "l"(src), "r"(n) : "memory");
}
static __device__ __forceinline__ void sk46_cerrar() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
static __device__ __forceinline__ void sk46_esperar1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
static __device__ __forceinline__ void sk46_esperar0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
static __device__ __forceinline__ void sk46_ldmatrix(unsigned* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sk46_sdir(p)));
}
static __device__ __forceinline__ void sk46_mma(int* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// z de una key: producto por su escala en 64 bits; MINIT si la key no vale.
static __device__ __forceinline__ int sk46_z(int acc, int skf, int ok) {
    const int z = static_cast<int>((static_cast<long long>(acc) * skf) >> ZSH);
    return ok ? z : MINIT;
}

// ~2^62 / sn para sn en [2^31, 2^32): recta inicial y tres pasos de Newton (el de sk44).
static __device__ __forceinline__ unsigned sk46_reciproco(unsigned sn) {
    unsigned y = REC_C1 - __umulhi(REC_C2, sn);
    for (int i = 0; i < 3; ++i) {
        const unsigned e = 0x80000000u - __umulhi(sn, y);
        y = static_cast<unsigned>((static_cast<unsigned long long>(y) * e) >> 30);
    }
    return y;
}

// x * 2^e0 / S -> bits bf16, con y = 1/S normalizado (sk46_emu.a_bf16 y su llamada).
static __device__ __forceinline__ unsigned sk46_bf16(long long x, unsigned y, int e0) {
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
static __device__ __forceinline__ unsigned sk46_signos(int lane) {
    const int w = lane >> 2;
    unsigned s = SK46_SG0;
    s = w == 1 ? SK46_SG1 : s;
    s = w == 2 ? SK46_SG2 : s;
    s = w == 3 ? SK46_SG3 : s;
    s = w == 4 ? SK46_SG4 : s;
    s = w == 5 ? SK46_SG5 : s;
    s = w == 6 ? SK46_SG6 : s;
    s = w == 7 ? SK46_SG7 : s;
    return (s >> (8 * (lane & 3))) & 255u;
}

// Mitad (128 bytes) que le toca al hilo de un vector de 256: 8 copias de 16 bytes.
static __device__ __forceinline__ void sk46_copiar8(unsigned char* dst, const signed char* src,
                                                    int n) {
#pragma unroll
    for (int c = 0; c < 8; ++c) sk46_cp16(dst + 16 * c, src + 16 * c, n);
}

extern "C" __global__ void __launch_bounds__(128)
#if CON_SIG
sk46_qsa_partes_sig(
#else
sk46_qsa_partes(
#endif
                const signed char* Q,      // [T][8][256] int8, q rotada (de sk47)
                const int* mqb,            // [T][8] z -> exponente base 2 Q8, por 2^16
                const signed char* pool,   // bloques de BLK bytes, alineado a 16
                const int* idx,            // [T][2051] posiciones logicas; -1 = sin key
                const int* t2r,            // [T] pedido de cada token
                const int* bt,             // [NREQ][BTS] tabla de bloques
                unsigned short* out,       // [T][8][256] bits bf16 (sin uso si CON_SIG=1)
                int* mx,                   // [T][P][16]: maximos de las 8 filas y XM
                unsigned long long* acc,   // [T][8 * 256 + 8] int64, en cero entre tokens
                unsigned* cont,            // [T] piezas terminadas, en cero entre tokens
                int BS, int MBS, int BLK, int BTS, int NREQ, int NB,
                int TP, int P, int fase
#if CON_SIG
                , const unsigned short* __restrict__ gate,      // [T][sg] bf16
                const unsigned char* __restrict__ signos_bits,  // [256] bitmask 1b/signo
                int8_t* __restrict__ q_out,                     // [T][2048] int8
                float* __restrict__ esc_out,                    // [T] fp32
                const float* __restrict__ gscale,               // [1] fp32
                int sg
#endif
                )
{
    extern __shared__ __align__(16) unsigned char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int tok = blockIdx.x, pieza = blockIdx.y;
    const int fila0 = tok * G;
    const int t0 = pieza * TP, t1 = min(t0 + TP, NT);
    const int partida = P > 1;

    const int req = __ldg(t2r + tok);
    const int reqok = (req >= 0) & (req < NREQ);
    const int* btr = bt + static_cast<long long>(min(max(req, 0), NREQ - 1)) * BTS;
    const int* idxr = idx + static_cast<long long>(tok) * NIDX;
    const long long koff = static_cast<long long>(BS) * QD;

    // Q como operando B de Q.K, fijo en registros: fila gid, dims 32 d + 16 r + 4 tig + j.
    unsigned qb[8][2];
    const signed char* qf = Q + static_cast<long long>(fila0 + gid) * QD + 4 * tig;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        qb[d][0] = __ldg(reinterpret_cast<const unsigned*>(qf + 32 * d));
        qb[d][1] = __ldg(reinterpret_cast<const unsigned*>(qf + 32 * d + 16));
    }
    const int mq[2] = {__ldg(mqb + fila0 + 2 * tig), __ldg(mqb + fila0 + 2 * tig + 1)};

    // Carga: el hilo trae la mitad (tid & 1) de la key tid >> 1 del tile.
    const int lkey = tid >> 1, lmit = (tid & 1) * 128;
    const auto cargar_k = [&](int tile, int et, int& n) -> long long {
        const int col = tile * TK + lkey;
        const int pos = __ldg(idxr + min(col, NIDX - 1));
        const unsigned ps = static_cast<unsigned>(max(pos, 0));
        const unsigned pag = __umulhi(ps, static_cast<unsigned>(MBS));
        const unsigned off = ps - pag * static_cast<unsigned>(BS);
        const int pb = __ldg(btr + min(pag, static_cast<unsigned>(BTS - 1)));
        const int ok = (col < NIDX) & (pos >= 0) & reqok & (pag < static_cast<unsigned>(BTS))
                     & (off < static_cast<unsigned>(BS)) & (pb >= 0) & (pb < NB);
        const int fh = static_cast<int>(off & -ok);
        const long long base = static_cast<long long>(pb & -ok) * BLK;
        const int ek = et * TK + lkey;
        n = ok << 4;
        sk46_copiar8(sm + OFF_K + ek * KST + lmit, pool + base + fh * QD + lmit, n);
        sk46_cp4(sm + OFF_E + ek * 4, pool + base + 2 * koff + fh * 4, ok << 2);
        *reinterpret_cast<int*>(sm + OFF_F + ek * 4) = ok;
        return base + fh * QD;
    };
    const auto cargar_kv = [&](int tile, int et) {
        int n;
        const long long dir = cargar_k(tile, et, n);
        sk46_copiar8(sm + OFF_V + (et * TK + lkey) * KST + lmit, pool + dir + koff + lmit, n);
    };

    // Q.K de las 16 keys del warp: c[2 f + b] = key gid + 8 f, fila de query 2 tig + b.
    const int lk = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), lc = 16 * (lane >> 4);
    const auto qk = [&](int et, int* c) {
        const unsigned char* fk = sm + OFF_K + (et * TK + lk) * KST + lc;
        c[0] = c[1] = c[2] = c[3] = 0;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            unsigned a[4];
            sk46_ldmatrix(a, fk + 32 * d);
            sk46_mma(c, a, qb[d]);
        }
    };

    // ---- Pasada A: maximo exacto de cada fila y XM sobre los tiles de la pieza ----
    // (en la fase 1 partida, m y XM salen de las P piezas de la fase 0)
    int m[2] = {MINIT, MINIT};
    int xm = 0;
    if (fase == 0 || !partida) {
        int n0;
        cargar_k(t0, 0, n0);
        sk46_cerrar();
        for (int it = t0; it < t1; ++it) {
            const int et = (it - t0) & 1;
            // despues del ultimo tile de la pieza, el tile NT: sin keys, copias de 0 bytes
            cargar_k(it + 1 < t1 ? it + 1 : NT, et ^ 1, n0);
            sk46_cerrar();
            sk46_esperar1();
            __syncthreads();
            int c[4];
            qk(et, c);
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int ek = et * TK + warp * 16 + gid + 8 * f;
                const int skf = *reinterpret_cast<const short*>(sm + OFF_E + ek * 4);
                const int svb = *reinterpret_cast<const unsigned short*>(sm + OFF_E + ek * 4 + 2);
                const int ok = *reinterpret_cast<const int*>(sm + OFF_F + ek * 4);
                m[0] = max(m[0], sk46_z(c[2 * f], skf, ok));
                m[1] = max(m[1], sk46_z(c[2 * f + 1], skf, ok));
                xm = max(xm, max(svb >> 10, 1) & -ok);
            }
            __syncthreads();                    // nadie lee la etapa cuando se la vuelve a cargar
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            m[b] = max(m[b], __shfl_xor_sync(0xffffffffu, m[b], 4));
            m[b] = max(m[b], __shfl_xor_sync(0xffffffffu, m[b], 8));
            m[b] = max(m[b], __shfl_xor_sync(0xffffffffu, m[b], 16));
            *reinterpret_cast<int*>(sm + OFF_M + (warp * G + 2 * tig + b) * 4) = m[b];
        }
#pragma unroll
        for (int s = 16; s; s >>= 1) xm = max(xm, __shfl_xor_sync(0xffffffffu, xm, s));
        *reinterpret_cast<int*>(sm + OFF_X + warp * 4) = xm;
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int* pm = reinterpret_cast<const int*>(sm + OFF_M + (2 * tig + b) * 4);
            m[b] = max(max(pm[0], pm[G]), max(pm[2 * G], pm[3 * G]));
        }
        {
            const int* px = reinterpret_cast<const int*>(sm + OFF_X);
            xm = max(max(px[0], px[1]), max(px[2], px[3]));
        }
        sk46_esperar0();
        __syncthreads();
        if (fase == 0) {
            int* pm = mx + (static_cast<long long>(tok) * P + pieza) * 16;
            if (warp == 0 && gid == 0) {
                pm[2 * tig] = m[0];
                pm[2 * tig + 1] = m[1];
                if (tig == 0) pm[G] = xm;
            }
            return;
        }
    } else {
        const int* pm = mx + static_cast<long long>(tok) * P * 16;
        for (int j = 0; j < P; ++j, pm += 16) {
            m[0] = max(m[0], pm[2 * tig]);
            m[1] = max(m[1], pm[2 * tig + 1]);
            xm = max(xm, pm[G]);
        }
    }

    // ---- Pasada B: pesos, P.V en tres planos y suma de pesos ----
    long long S[2] = {0, 0};
    int oh[4][4], om[4][4], ol[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) oh[i][e] = om[i][e] = ol[i][e] = 0;
    cargar_kv(t0, 0);
    sk46_cerrar();
    for (int it = t0; it < t1; ++it) {
        const int et = (it - t0) & 1;
        cargar_kv(it + 1 < t1 ? it + 1 : NT, et ^ 1);
        sk46_cerrar();
        sk46_esperar1();
        __syncthreads();
        int c[4];
        qk(et, c);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int key = warp * 16 + gid + 8 * f;
            const int ek = et * TK + key;
            const int skf = *reinterpret_cast<const short*>(sm + OFF_E + ek * 4);
            const int svb = *reinterpret_cast<const unsigned short*>(sm + OFF_E + ek * 4 + 2);
            const int ok = *reinterpret_cast<const int*>(sm + OFF_F + ek * 4);
            const int ev = svb >> 10;
            const long long sig = ev ? (1024 | (svb & 1023)) : (svb & 1023);
            const int sh = min(xm - max(ev, 1) + 11, 63);
            const int lugar = (key & 48) | ((key & 3) << 2) | ((key >> 2) & 3);
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const long long d = static_cast<long long>(m[b]) - sk46_z(c[2 * f + b], skf, ok);
                const long long tq = (d * mq[b] + 32768) >> 16;
                const int t = static_cast<int>(min(max(tq, 0ll), static_cast<long long>(TMAX)));
                const int n = t >> 8;
                int w = (SK46_TAB[t & 255] + ((1 << n) >> 1)) >> n;
                w = n >= OCT ? 0 : w;
                w &= -ok;
                S[b] += w;
                const int wp = static_cast<int>((w * sig + (1ll << (sh - 1))) >> sh);
                const int hi = (wp + 0x8080) >> 16;
                const int rem = wp - (hi << 16);
                const int mid = (rem + 128) >> 8;
                unsigned char* pw = sm + OFF_W + (2 * tig + b) * WST + lugar;
                pw[0] = static_cast<unsigned char>(hi);
                pw[TK] = static_cast<unsigned char>(mid);
                pw[2 * TK] = static_cast<unsigned char>(rem - (mid << 8));
            }
        }
        __syncthreads();                    // los pesos del tile, de los 4 warps, en shared
#pragma unroll
        for (int kk = 0; kk < TK; kk += 32) {
            const unsigned char* pw = sm + OFF_W + gid * WST + kk + 4 * tig;
            const unsigned wh[2] = {*reinterpret_cast<const unsigned*>(pw),
                                    *reinterpret_cast<const unsigned*>(pw + 16)};
            const unsigned wm[2] = {*reinterpret_cast<const unsigned*>(pw + TK),
                                    *reinterpret_cast<const unsigned*>(pw + TK + 16)};
            const unsigned wl[2] = {*reinterpret_cast<const unsigned*>(pw + 2 * TK),
                                    *reinterpret_cast<const unsigned*>(pw + 2 * TK + 16)};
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
                sk46_mma(oh[i], a, wh);
                sk46_mma(om[i], a, wm);
                sk46_mma(ol[i], a, wl);
            }
        }
        __syncthreads();                    // etapa y pesos libres para el tile siguiente
    }

    // ---- Epilogo: S entre warps, O a shared, H entera, 1/S y bits bf16 ----
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        S[b] += __shfl_xor_sync(0xffffffffu, S[b], 4);
        S[b] += __shfl_xor_sync(0xffffffffu, S[b], 8);
        S[b] += __shfl_xor_sync(0xffffffffu, S[b], 16);
        *reinterpret_cast<long long*>(sm + OFF_S + (warp * G + 2 * tig + b) * 8) = S[b];
    }
    long long* so = reinterpret_cast<long long*>(sm + OFF_K);   // [8][256], etapa de K libre
    unsigned long long* at = acc + static_cast<long long>(tok) * (G * QD + G);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int fila = 2 * tig + (e & 1), dim = warp * 64 + 16 * i + 2 * gid + (e >> 1);
            const long long o = (static_cast<long long>(oh[i][e]) << 16)
                              + (static_cast<long long>(om[i][e]) << 8) + ol[i][e];
            if (partida)
                atomicAdd(at + fila * QD + dim, static_cast<unsigned long long>(o));
            else
                so[fila * QD + dim] = o;
        }
    __syncthreads();
    if (partida) {
        // Las sumas de la pieza a acc (red.add en L2, exacta en complemento a dos); el
        // ultimo bloque del token las lee, las deja en cero y sigue con el epilogo.
        int* ultimo = reinterpret_cast<int*>(sm + OFF_X);
        if (tid < G) {
            const long long* ps = reinterpret_cast<const long long*>(sm + OFF_S + tid * 8);
            atomicAdd(at + G * QD + tid,
                      static_cast<unsigned long long>(ps[0] + ps[G] + ps[2 * G] + ps[3 * G]));
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) *ultimo = atomicAdd(cont + tok, 1u) == static_cast<unsigned>(P - 1);
        __syncthreads();
        if (!*ultimo) return;
        __threadfence();
        for (int i = tid; i < G * QD; i += 128) {
            so[i] = static_cast<long long>(__ldcg(at + i));
            at[i] = 0;
        }
        if (tid < G) {
            long long* ps = reinterpret_cast<long long*>(sm + OFF_S + tid * 8);
            ps[0] = static_cast<long long>(__ldcg(at + G * QD + tid));
            ps[G] = ps[2 * G] = ps[3 * G] = 0;
            at[G * QD + tid] = 0;
        }
        if (tid == 0) cont[tok] = 0;
        __syncthreads();
    }

#if CON_SIG
    // Epilogo fusionado con SK-61bf (sigmoide + H2048 entera + cuantizacion int8):
    // Reusa sm[0..8256] (so ya fue consumido al terminar el bucle rr=0..1).
    unsigned short hx[2][8];
    unsigned mg[2][8], ee[2][8];
    unsigned em = 1u;
    const unsigned signos = sk46_signos(lane);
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
        const unsigned y = sk46_reciproco(static_cast<unsigned>(
            (static_cast<unsigned long long>(sx) << L) >> 32));
        const int e0 = xm + L - 80;
        const uint4 ug = __ldg(reinterpret_cast<const uint4*>(
            gate + static_cast<size_t>(tok) * (unsigned)sg + fila * QD + 8 * lane));
        const unsigned short* hg = reinterpret_cast<const unsigned short*>(&ug);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const long long nr = -static_cast<long long>((signos >> r) & 1u);
            const unsigned ba = sk46_bf16((u[r] ^ nr) - nr, y, e0);
            const float af = __int_as_float((int)(ba << 16));
            const float gf = __int_as_float((int)((unsigned)hg[r] << 16));
            const float sv = sk46_rec_det(__fadd_rn(1.f, sk46_exp_det(-gf)));
            const unsigned b = (unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(af, sv)));
            hx[rr][r] = (unsigned short)b;
            const unsigned e = min((b >> 7) & 255u, 254u);
            mg[rr][r] = (((e + 255u) >> 8) << 7) | (b & 127u);
            ee[rr][r] = max(e, 1u);
            em = max(em, ee[rr][r]);
        }
    }
    __syncthreads();  // todos terminaron de leer so/sm
    int* su_sh = reinterpret_cast<int*>(sm);                    // [8][256] = 8192 B
    unsigned* sem_sh = reinterpret_cast<unsigned*>(sm + 8192);  // [4]
    unsigned* smx_sh = reinterpret_cast<unsigned*>(sm + 8208);  // [4]
#pragma unroll
    for (int m = 16; m; m >>= 1) em = max(em, __shfl_xor_sync(0xffffffffu, em, m));
    if (lane == 0) sem_sh[warp] = em;
    __syncthreads();
    unsigned E = 64u;
#pragma unroll
    for (int w2 = 0; w2 < 4; ++w2) E = max(E, sem_sh[w2]);

#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int fila = 2 * warp + rr;
        const unsigned sg_b = (unsigned)__ldg(signos_bits + fila * 32 + lane);
        int v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int s = (int)ee[rr][r] - (int)E + 11;
            const unsigned izq = mg[rr][r] << max(s, 0);
            const unsigned k = (unsigned)min(max(-s, 1), 16);
            const unsigned der = (mg[rr][r] + (1u << (k - 1))) >> k;
            const unsigned mag = s >= 0 ? izq : der;
            const unsigned neg = (hx[rr][r] >> 15) ^ ((sg_b >> r) & 1u);
            v[r] = (int)((mag ^ (0u - neg)) + neg);
        }
#pragma unroll
        for (int h = 1; h < 8; h <<= 1)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (!(i & h)) {
                    const int a = v[i], b = v[i + h];
                    v[i] = a + b;
                    v[i + h] = a - b;
                }
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int n = -(int)((lane >> k) & 1u);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int o = __shfl_xor_sync(0xffffffffu, v[r], 1 << k);
                v[r] = o + ((v[r] ^ n) - n);
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) su_sh[fila * 256 + lane * 8 + r] = v[r];
    }
    __syncthreads();

    int uh[2][8];
    unsigned aabs[2][8];
    unsigned mx_loc = 0u;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const unsigned wp_eff = (unsigned)(2 * warp + rr);
#pragma unroll
        for (int r = 0; r < 8; ++r) uh[rr][r] = 0;
#pragma unroll
        for (unsigned w2 = 0; w2 < 8; ++w2) {
            const int n = -(int)(__popc(wp_eff & w2) & 1);
#pragma unroll
            for (int r = 0; r < 8; ++r)
                uh[rr][r] += (su_sh[w2 * 256 + lane * 8 + r] ^ n) - n;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int n = uh[rr][r] >> 31;
            aabs[rr][r] = (unsigned)((uh[rr][r] ^ n) - n);
            mx_loc = max(mx_loc, aabs[rr][r]);
        }
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) mx_loc = max(mx_loc, __shfl_xor_sync(0xffffffffu, mx_loc, m));
    if (lane == 0) smx_sh[warp] = mx_loc;
    __syncthreads();
    unsigned umax = 1u;
#pragma unroll
    for (int w2 = 0; w2 < 4; ++w2) umax = max(umax, smx_sh[w2]);

#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int fila = 2 * warp + rr;
        unsigned long long pk8 = 0ull;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            unsigned long long resto = 254ull * aabs[rr][r] + umax;
            unsigned qq = 0u;
#pragma unroll
            for (int bit = 6; bit >= 0; --bit) {
                const unsigned long long d = (unsigned long long)umax << (bit + 1);
                const unsigned long long cabe = resto >= d;
                resto -= d & (0ull - cabe);
                qq |= (unsigned)cabe << bit;
            }
            const unsigned neg = (unsigned)uh[rr][r] >> 31;
            pk8 |= (unsigned long long)(((qq ^ (0u - neg)) + neg) & 255u) << (8 * r);
        }
        *reinterpret_cast<unsigned long long*>(
            q_out + static_cast<size_t>(tok) * 2048u + fila * QD + lane * 8) = pk8;
    }
    if (tid == 0) {
        const float p = __int_as_float((int)(E - 18u) << 23);
        esc_out[tok] = __fmul_rn(__fmul_rn(__fmul_rn((float)umax, 0x1.6ce3aep-13f), p), __ldg(gscale));
    }
#else
    const unsigned signos = sk46_signos(lane);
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
        const unsigned y = sk46_reciproco(static_cast<unsigned>(
            (static_cast<unsigned long long>(sx) << L) >> 32));
        const int e0 = xm + L - 80;
        unsigned pk[4];
#pragma unroll
        for (int r = 0; r < 8; r += 2) {
            const long long n0 = -static_cast<long long>((signos >> r) & 1u);
            const long long n1 = -static_cast<long long>((signos >> (r + 1)) & 1u);
            const unsigned b0 = sk46_bf16((u[r] ^ n0) - n0, y, e0);
            const unsigned b1 = sk46_bf16((u[r + 1] ^ n1) - n1, y, e0);
            pk[r >> 1] = b0 | (b1 << 16);
        }
        *reinterpret_cast<uint4*>(out + static_cast<long long>(fila0 + fila) * QD + 8 * lane) =
            make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
#endif
}
