// SK-41i: SK-41bf (sk41bf_hc_compuerta.cu) sin punto flotante. Un kernel, una forma.
//
//     a       = silu(z / 4)                               [256]            prologo
//     comp    = sigmoide(up @ a)                          [4 streams, 2048] GEMV 8192 x 256
//     entrada = bf16(promedio_streams(comp * xn))         [2048]           epilogo
//
// Especificacion bit a bit: tools/idiotsavant/qwen4_looped/sk41i_emu.py (los formatos y
// los topes de cada entero estan en su cabecera). Resumen:
//   - z, xn y entrada son bits bf16: signo, exponente y mantisa salen por desplazamientos.
//   - up llega ya convertido al cargar (sk41i_emu.preparar_up): U int16 [8192][256] y un
//     exponente int8 por fila, up = U * 2^eu. Mismos bytes que up en bf16 (+ 8 KB).
//   - sigmoide: |x| log2(e) en Q16, 2^-frac por polinomio de grado 6 en Q30 (int32 con
//     productos de 64 bits),
//     1/(1+e) por la recta y los tres pasos de Newton de sk44_reciproco. Da (C, n) con
//     sig = C * 2^-(30 + n): el exponente aparte para la compuerta negativa.
//   - a: exponente maximo del token por max entero del bloque; A int16 redondeado.
//   - GEMV: dp2a (dos int16 de U por dos bytes de A); A en dos planos de bytes, alto s8 y
//     bajo u8; s8 = h + ((l + 128) >> 8) por lane, arbol xor en int32.
//   - salida: los 4 productos C * M_x en int64 alineados al mayor (20 bits de guarda),
//     * 1/4 en el exponente, bf16 al par mas cercano armado con clz.
// Ni division ni resto: los corrimientos variables y clz son enteros.
//
// Organizacion la de SK-41bf desde 0003653931: grilla (filas, 64), 4 warps por bloque, 8 canales
// por warp con sus 4 streams y las 8 filas de cada stream desenrolladas (8 cargas en vuelo);
// el prologo se reparte en el bloque (2 activaciones por hilo, A por shared; SK-41bf lo
// rehace en cada warp). El lane l lleva k = 8l..8l+7 de cada fila; como todo es entero y sin
// desborde, el reparto no cambia el resultado salvo por el redondeo de 8 bits por lane, que
// la emulacion hace igual. Los 32 lanes hacen el epilogo del canal c0 + (lane & 7) y
// escriben los 8 primeros.
//
// PTX-FP sk41i_hc_compuerta: 0
// SASS-FP sk41i_hc_compuerta: 0
#include <stdint.h>

#define SK41I_G_SAT (128 << 16)
#define SK41I_LOG2E_Q30 1549082005ll
#define SK41I_REC_C1 3031741621u
#define SK41I_REC_C2 2021161081u
#define SK41I_CERO_EXP (-(1 << 20))
#define SK41I_A_MAX 32767ll

// PTX-INICIO: dp2a con el segundo operando sin signo (no hay intrinseco mixto).
static __device__ __forceinline__ int sk41i_dp2a_lo_su(int a, unsigned b, int c) {
    int d;
    asm("dp2a.lo.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
static __device__ __forceinline__ int sk41i_dp2a_hi_su(int a, unsigned b, int c) {
    int d;
    asm("dp2a.hi.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// PTX-FIN

// round(u / 2^sh), medio hacia arriba; sh en [1, 63].
static __device__ __forceinline__ long long sk41i_shr_red(long long u, int sh) {
    return (u + (1ll << (sh - 1))) >> sh;
}

// round(u / 2^sh) en 32 bits, medio hacia arriba; sh en [1, 31], u >= 0, u < 2^30.
static __device__ __forceinline__ int sk41i_shr_red32(int u, int sh) {
    return (u + (1 << (sh - 1))) >> sh;
}

// (p * f) >> 16 con el producto en 64 bits (una IMAD.WIDE).
static __device__ __forceinline__ int sk41i_mulsh16(int p, int f) {
    return static_cast<int>((static_cast<long long>(p) * f) >> 16);
}

// piso(log2 u) para u > 0.
static __device__ __forceinline__ int sk41i_log2(unsigned long long u) {
    return 63 - __clzll(static_cast<long long>(u));
}

// 2^-(f / 2^16) en Q30, f en [0, 2^16).
// Todos los intermedios caben en int32 (sk41i_emu.pot2neg_q30 lo comprueba para cada f).
static __device__ __forceinline__ int sk41i_pot2neg(int f) {
    int p = 117454;
    p = sk41i_mulsh16(p, f) - 1369790;
    p = sk41i_mulsh16(p, f) + 10286509;
    p = sk41i_mulsh16(p, f) - 59583045;
    p = sk41i_mulsh16(p, f) + 257938938;
    p = sk41i_mulsh16(p, f) - 744260975;
    return sk41i_mulsh16(p, f) + 1073741823;
}

// ~2^62 / sn para sn en [2^31, 2^32): como sk44_reciproco.
static __device__ __forceinline__ unsigned sk41i_reciproco(unsigned sn) {
    unsigned y = SK41I_REC_C1 - __umulhi(SK41I_REC_C2, sn);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const unsigned e = 0x80000000u - __umulhi(sn, y);
        y = static_cast<unsigned>((static_cast<unsigned long long>(y) * e) >> 30);
    }
    return y;
}

// sigmoide(x / 2^16), |x| <= 2^23 -> C con sig = C * 2^-(30 + n).
// p < 2^30, asi que (2^30 + e) * 2 < 2^32: el tope de la emulacion no actua.
static __device__ __forceinline__ int sk41i_sigmoide(int x, int& n) {
    const int m = abs(x);
    const int t = static_cast<int>((static_cast<long long>(m) * SK41I_LOG2E_Q30 + (1ll << 29)) >> 30);
    const int nt = t >> 16;
    const int p = sk41i_pot2neg(t & 0xFFFF);
    const int e = p >> min(nt, 31);
    const unsigned r = sk41i_reciproco(((1u << 30) + static_cast<unsigned>(e)) << 1) >> 1;
    n = x < 0 ? nt : 0;
    return x < 0 ? static_cast<int>((static_cast<unsigned long long>(p) * r) >> 30)
                 : static_cast<int>(r);
}

// bf16 -> (M, e): |x| = M * 2^(e - 134).
static __device__ __forceinline__ void sk41i_campos(unsigned b, int& M, int& e) {
    const int ex = (b >> 7) & 0xFF;
    const int m = b & 0x7F;
    M = ex > 0 ? (m | 0x80) : m;
    e = max(ex, 1);
}

// (-1)^neg * u * 2^eo -> bits bf16 al par mas cercano; u < 2^62.
static __device__ __forceinline__ unsigned short sk41i_bf16(int neg, unsigned long long u,
                                                            int eo) {
    int p = 63 - __clzll(static_cast<long long>(u));
    const int sh = p - 7;
    const int shd = min(max(sh, 1), 62);
    const unsigned long long md = u >> shd;
    const unsigned long long resto = u & ((1ull << shd) - 1);
    const unsigned long long medio = 1ull << (shd - 1);
    const int sube = (resto > medio) | ((resto == medio) & static_cast<int>(md & 1));
    unsigned long long mant = sh > 0 ? md + sube : u << max(min(-sh, 7), 0);
    const int c = static_cast<int>(mant >> 8);
    p += c;
    mant >>= c;
    const int ef = p + eo + 127;
    int r = (ef << 7) | static_cast<int>(mant & 0x7F);
    r = ef >= 255 ? 0x7F80 : r;
    r = (ef <= 0) | (u == 0) ? 0 : r;
    return static_cast<unsigned short>(r | (neg << 15));
}

// z: bits bf16, se usan las primeras 256 columnas de cada fila, paso sz (en elementos,
// multiplo de 8); xn: [T, 8192] bits bf16; U: [8192, 256] int16; eu: [8192] int8;
// ent: [T, 2048] bits bf16. Filas de z y de U alineadas a 16 bytes.
extern "C" __global__ void __launch_bounds__(128)
sk41i_hc_compuerta(const unsigned short* __restrict__ z, const unsigned short* __restrict__ xn,
                   const short* __restrict__ U, const signed char* __restrict__ eu,
                   unsigned short* __restrict__ ent, int sz)
{
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31;
    const unsigned c0 = (blockIdx.y * 4 + (threadIdx.x >> 5)) * 8, canal = c0 + (lane & 7);

    // 1. prologo, repartido en el bloque: el hilo h hace las activaciones 2h y 2h + 1
    //    (a = q * sig(q) como M_z * C * 2^ex), el exponente L es el maximo del bloque y A
    //    pasa por shared; despues el lane l lee las suyas, 8l..8l+7.
    __shared__ int Lw[4];
    __shared__ __align__(16) short As[256];
    const unsigned h = threadIdx.x;
    const unsigned pz = *reinterpret_cast<const unsigned*>(z + (size_t)t * (unsigned)sz + 2 * h);
    long long P[2];
    int ex[2], neg[2];
    int L = SK41I_CERO_EXP;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned b = (pz >> (16 * i)) & 0xFFFF;
        int M, e;
        sk41i_campos(b, M, e);
        neg[i] = b >> 15;
        const int sh = e - 120;
        const int izq = min(M << min(max(sh, 0), 16), SK41I_G_SAT);
        const int mq = sh >= 0 ? izq : sk41i_shr_red32(M, min(-sh, 31));
        int n;
        const int C = sk41i_sigmoide(neg[i] ? -mq : mq, n);
        P[i] = static_cast<long long>(M) * C;
        ex[i] = e - 166 - n;
        const int lead = P[i] > 0 ? sk41i_log2(P[i]) + ex[i] : SK41I_CERO_EXP;
        L = max(L, lead);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) L = max(L, __shfl_xor_sync(0xffffffffu, L, m));
    if (lane == 0) Lw[h >> 5] = L;
    __syncthreads();
    const int ea = max(max(max(Lw[0], Lw[1]), max(Lw[2], Lw[3])) - 14, SK41I_CERO_EXP);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const long long mag = min(sk41i_shr_red(P[i], min(max(ea - ex[i], 1), 63)),
                                  SK41I_A_MAX);
        As[2 * h + i] = static_cast<short>(neg[i] ? -mag : mag);
    }
    __syncthreads();

    // A del lane en dos planos de bytes: alto (s8) y bajo (u8), 4 por registro
    const uint4 ua = *reinterpret_cast<const uint4*>(As + lane * 8);
    const unsigned ah[2] = {__byte_perm(ua.x, ua.y, 0x7531), __byte_perm(ua.z, ua.w, 0x7531)};
    const unsigned al[2] = {__byte_perm(ua.x, ua.y, 0x6420), __byte_perm(ua.z, ua.w, 0x6420)};

    // 2. GEMV: 4 streams x 8 canales; el lane l guarda la suma G del canal c0 + (l & 7)
    int g[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const short* fila = U + ((size_t)(s * 2048 + c0) * 256 + lane * 8);
        int gs = 0;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const uint4 uw = *reinterpret_cast<const uint4*>(fila + (size_t)j * 256);
            int h = __dp2a_lo(static_cast<int>(uw.x), static_cast<int>(ah[0]), 0);
            h = __dp2a_hi(static_cast<int>(uw.y), static_cast<int>(ah[0]), h);
            h = __dp2a_lo(static_cast<int>(uw.z), static_cast<int>(ah[1]), h);
            h = __dp2a_hi(static_cast<int>(uw.w), static_cast<int>(ah[1]), h);
            int l = sk41i_dp2a_lo_su(static_cast<int>(uw.x), al[0], 0);
            l = sk41i_dp2a_hi_su(static_cast<int>(uw.y), al[0], l);
            l = sk41i_dp2a_lo_su(static_cast<int>(uw.z), al[1], l);
            l = sk41i_dp2a_hi_su(static_cast<int>(uw.w), al[1], l);
            int acc = h + ((l + 128) >> 8);
#pragma unroll
            for (int m = 16; m; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
            gs = (lane & 7) == j ? acc : gs;
        }
        g[s] = gs;
    }

    // 3-5. epilogo: logit en Q16, compuerta, producto por xn alineado y bf16
    const size_t col = (size_t)t * 8192 + canal;
    long long Pc[4];
    int ec[4], nx[4];
    int emax = SK41I_CERO_EXP;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int sh = 24 + ea + eu[s * 2048 + canal];
        // |g| < 2^30; con sh2 <= 23, |g| << sh2 pasa el tope sii |g| > tope >> sh2
        const int mg = abs(g[s]);
        const int sh2 = min(max(sh, 0), 24);
        const int izq = mg > (SK41I_G_SAT >> sh2) ? SK41I_G_SAT : mg << sh2;
        const int mq = sh >= 0 ? izq : sk41i_shr_red32(mg, min(-sh, 31));
        int n;
        const int C = sk41i_sigmoide(g[s] < 0 ? -mq : mq, n);
        const unsigned b = xn[col + s * 2048];
        int M, e;
        sk41i_campos(b, M, e);
        nx[s] = b >> 15;
        Pc[s] = static_cast<long long>(C) * M;
        ec[s] = Pc[s] > 0 ? e - 164 - n : SK41I_CERO_EXP;
        emax = max(emax, ec[s]);
    }
    long long S = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const long long mag = (Pc[s] << 20) >> min(emax - ec[s], 63);
        S += nx[s] ? -mag : mag;
    }
    const int sn = S < 0;
    const unsigned short r =
        sk41i_bf16(sn, static_cast<unsigned long long>(sn ? -S : S), emax - 22);
    if (lane < 8) ent[(size_t)t * 2048 + canal] = r;
}
