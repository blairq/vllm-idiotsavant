// SPDX-License-Identifier: Apache-2.0
//
// SK-47 - escritura de la KV int8 de una capa QSA de Qwen/Qwen4-35B-A3B y preparacion de
// la q del decode, en UN lanzamiento por capa y entero de punta a punta. Forma de una placa
// con TP=2: 1 cabeza KV y 8 cabezas Q de 256. Especificacion bit a bit:
// tools/idiotsavant/qwen4_looped/sk47_emu.py; formato: docs/idiotsavant/qwen4_looped/
// FORMATO_KV.md. Es el par de sk45_qsa_decode (el lector). No toca sk18h_escribir2 (27B).
//
// PTX-FP sk47_qsa_escribir: 0
// SASS-FP sk47_qsa_escribir: 0
// FORMA-Q4: tp=2 filas=* entrada=bf16 estado=int8
//
// Grilla: x = token. 320 hilos = 10 warps, un vector de 256 por warp: warp 0 la K, warp 1
// la V, warps 2..9 las 8 q. El lane l lleva los elementos 8l..8l+7 (una carga de 16 bytes).
// Todos los warps hacen la misma cuenta; solo cambia de donde leen y donde escriben (el
// papel es del warp, no del dato).
//
//   1. bf16 -> punto fijo por bloque: E = max exponente del vector (subnormal = 1, inf y
//      nan = 254), x = (significando << 24) >> (E - e), truncado. |x| < 2^32.
//   2. u = H (s * x): signos (literal SK47_SG*, semilla 126) y Walsh-Hadamard entera de 256,
//      3 etapas en registros y 5 con mariposas entre lanes; exacta, |u| < 2^40.
//   3. int8 = round(127 |u| / umax) bit a bit, sin dividir (7 pasos de comparar y restar,
//      como sk42_had_q8), con el signo de u.
//   4. escala real = umax / 127 * 2^(E - 162) (la 1/16 de H/16 entra aca):
//      K: skf = round(escala * 32767 / 2^ek), satura en 32767 (ek: referencia de la capa);
//      V: bits fp16 de la escala (con subnormales, satura en 65504; sin referencia);
//      q: mqb = umax * MQ * 2^(E + ek - 181) en [1, 2^31 - 1] (z del lector -> Q8 base 2).
//      Las divisiones son por el literal 127 (ptxas las hace con mul.hi).
//
// Bloque fisico (BLK bytes, multiplo de 16, >= BS * 516):
//   [0, KOFF)          K int8 [BS][256]         KOFF = BS * 256
//   [KOFF, 2 KOFF)     V int8 [BS][256]
//   [2 KOFF, ...)      escalas uint16 [BS][2] (skf, bits fp16 de la escala de V)
// Pagina y offset del slot sin dividir: pag = umulhi64(slot, M64), M64 = 2^64 / BS + 1
// calculado en el host (exacto para todo slot < 2^64 / BS). Un slot < 0 (relleno) no
// escribe K ni V; la q se escribe siempre. Es el unico salto que depende de un dato.
#define QD 256
#define HQ 8
#define MQ 1561327149ull
#define SK47_SG0 0xffc80f27u
#define SK47_SG1 0x9d2b0362u
#define SK47_SG2 0x53b88c02u
#define SK47_SG3 0x6e4ce672u
#define SK47_SG4 0x707fcfe5u
#define SK47_SG5 0xaa78588cu
#define SK47_SG6 0x39bfb57eu
#define SK47_SG7 0x0465ef7eu

// Los 8 signos del lane (bit r = signo negativo de la dim 8 lane + r).
static __device__ __forceinline__ unsigned sk47_signos(int lane) {
    const int w = lane >> 2;
    unsigned s = SK47_SG0;
    s = w == 1 ? SK47_SG1 : s;
    s = w == 2 ? SK47_SG2 : s;
    s = w == 3 ? SK47_SG3 : s;
    s = w == 4 ? SK47_SG4 : s;
    s = w == 5 ? SK47_SG5 : s;
    s = w == 6 ? SK47_SG6 : s;
    s = w == 7 ? SK47_SG7 : s;
    return (s >> (8 * (lane & 3))) & 255u;
}

static __device__ __forceinline__ int sk47_bitlen(unsigned long long x) {
    return 64 - __clzll(static_cast<long long>(x));
}

extern "C" __global__ void __launch_bounds__(320)
sk47_qsa_escribir(const unsigned short* __restrict__ q,   // [T][QS] bf16, 8 cabezas de 256
                  const unsigned short* __restrict__ k,   // [T][KS] bf16, 256
                  const unsigned short* __restrict__ v,   // [T][VS] bf16, 256
                  const long long* __restrict__ slot,     // [T]
                  signed char* __restrict__ pool,         // bloques de BLK bytes
                  signed char* __restrict__ q8,           // [T][8][256]
                  int* __restrict__ mqb,                  // [T][8]
                  int QS, int KS, int VS, int ek, int BS, unsigned long long M64, int BLK)
{
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hq = max(warp - 2, 0);
    const unsigned short* src = warp == 0 ? k + static_cast<long long>(t) * KS
                              : warp == 1 ? v + static_cast<long long>(t) * VS
                              : q + static_cast<long long>(t) * QS + hq * QD;
    const uint4 cx = *reinterpret_cast<const uint4*>(src + 8 * lane);
    const unsigned short* bx = reinterpret_cast<const unsigned short*>(&cx);

    // 1. punto fijo por bloque
    int ex[8], sg[8], E = 1;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int b = bx[r];
        const int e = min((b >> 7) & 255, 254);
        sg[r] = e ? (128 | (b & 127)) : (b & 127);
        ex[r] = max(e, 1);
        E = max(E, ex[r]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) E = max(E, __shfl_xor_sync(0xffffffffu, E, m));
    const unsigned signos = sk47_signos(lane);
    long long u[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const long long mag = (static_cast<long long>(sg[r]) << 24) >> min(E - ex[r], 63);
        const long long neg = static_cast<long long>(((bx[r] >> 15) ^ (signos >> r)) & 1u);
        u[r] = (mag ^ -neg) + neg;
    }

    // 2. Walsh-Hadamard: bits 0-2 en registros, 3-7 entre lanes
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

    // 3. int8 bit a bit del cociente
    unsigned long long a[8], umax = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const long long n = u[r] >> 63;
        a[r] = static_cast<unsigned long long>((u[r] ^ n) - n);
        umax = max(umax, a[r]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, m));
    const unsigned long long um1 = max(umax, 1ull);
    unsigned long long pk = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned long long resto = 254ull * a[r] + um1;
        unsigned qq = 0;
#pragma unroll
        for (int bit = 6; bit >= 0; --bit) {
            const unsigned long long d = um1 << (bit + 1);
            const unsigned long long cabe = resto >= d;
            resto -= d & (0ull - cabe);
            qq |= static_cast<unsigned>(cabe) << bit;
        }
        const unsigned neg = static_cast<unsigned>(static_cast<unsigned long long>(u[r]) >> 63);
        pk |= static_cast<unsigned long long>(((qq ^ (0u - neg)) + neg) & 255u) << (8 * r);
    }

    // 4. escalas (las tres se calculan igual en todos los warps; cada uno usa la suya)
    const unsigned long long rk = ((umax * 32767ull) << 8) / 127ull;
    const int s2 = 170 + ek - E;
    const int s2c = min(max(s2, 1), 63);
    unsigned long long kr = (rk + (1ull << (s2c - 1))) >> s2c;
    kr = s2 == 0 ? rk : kr;
    kr = s2 >= 64 ? 0ull : kr;
    kr = s2 < 0 ? (rk ? 32767ull : 0ull) : kr;
    const unsigned skf = static_cast<unsigned>(min(kr, 32767ull));

    const unsigned long long rv = (umax << 8) / 127ull;
    const int p = sk47_bitlen(rv) - 1;
    int e16 = p + E - 155;
    const int sh = p - 10;
    unsigned long long mant = sh <= 0 ? rv << min(max(-sh, 0), 63)
                                      : (rv + (1ull << (max(sh, 1) - 1))) >> max(sh, 1);
    const int sube = static_cast<int>(mant >> 11);
    mant >>= sube;
    const int en = e16 + sube;
    const unsigned vnorm = en >= 31 ? 0x7bffu
                                    : (static_cast<unsigned>(en) << 10) | (mant & 1023u);
    const int shs = max(146 - E, 1);
    const unsigned vsub = shs >= 64 ? 0u
                        : static_cast<unsigned>((rv + (1ull << (min(shs, 63) - 1))) >> min(shs, 63));
    unsigned svf = e16 >= 1 ? vnorm : vsub;
    svf = rv ? svf : 0u;

    const int dsh = max(sk47_bitlen(umax) - 32, 0);
    const unsigned long long pq = (umax >> dsh) * MQ;
    const int shq = 181 - E - ek - dsh;
    unsigned long long mq = pq >> min(max(shq, 0), 63);
    mq = shq >= 64 ? 0ull : mq;
    mq = shq < 0 ? (pq ? 0x7fffffffull : 0ull) : mq;
    const int mqv = static_cast<int>(min(max(mq, 1ull), 0x7fffffffull));

    // escritura
    if (warp >= 2) {
        *reinterpret_cast<unsigned long long*>(q8 + (static_cast<long long>(t) * HQ + hq) * QD
                                               + 8 * lane) = pk;
        if (lane == 0) mqb[t * HQ + hq] = mqv;
        return;
    }
    const long long sl = slot[t];
    if (sl < 0) return;
    const unsigned long long pag = __umul64hi(static_cast<unsigned long long>(sl), M64);
    const long long off = sl - static_cast<long long>(pag) * BS;
    const long long koff = static_cast<long long>(BS) * QD;
    signed char* base = pool + static_cast<long long>(pag) * BLK;
    *reinterpret_cast<unsigned long long*>(base + warp * koff + off * QD + 8 * lane) = pk;
    if (lane == 0)
        *reinterpret_cast<unsigned short*>(base + 2 * koff + off * 4 + 2 * warp) =
            static_cast<unsigned short>(warp ? svf : skf);
}
