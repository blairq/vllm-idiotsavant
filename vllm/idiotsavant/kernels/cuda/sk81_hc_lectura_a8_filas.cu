// SK-81: la lectura de la HC de Qwen4 con ENTRADA ENTERA (receta w8a8h16) para 1 a 16 filas de
// token (el decode y la verificacion de DFlash2) en CUATRO lanzamientos comunes, sin barreras de
// grilla, sin persistencia y sin cuBLAS. Especificacion bit a bit:
// tools/idiotsavant/qwen4/sk81_emu.py (sk81 con T filas).
//   sk81_norma (4 T bloques), (t, s) = (b / 4, b % 4): la norma de SK-55 (ho, xn bit a bit) y
//       xn_s -> int8 con la cuenta entera de SK-42bf; escribe xq [T][8192] y ex [T][4].
//   sk81_down (68 bloques, tarea (s, par de columnas de 8), 69.632 B de shared dinamica): los
//       pesos de down y xq a shared por cp.async, todo pedido antes de esperar; down con mma.sync
//       m16n8k32 s8 x s8 -> s32 (M = filas de token, N = 8 columnas, cada warp un cuarto de la K
//       del stream); la suma de los 4 cuartos una vez por bloque en shared (entera: el orden no
//       cambia nada); escribe acc [T][4][272].
//   sk81_a16 (T bloques, uno por fila): z, silu y a -> int16 (Hadamard 256 entera) una vez por
//       fila; escribe aq [T][256], ea [T] y zi.
//   sk81_up_aq (128 bloques, 16 canales x 4 streams, un warp por stream y 8 canales): los pesos
//       de up y aq a shared por cp.async al entrar; up con mma u8/s8 x s8 (a int16 = 256 hi + lo,
//       hi s8 y lo u8: dos mma, exacto), lg = (f(acc) ea) su, sigmoide de cada elemento y
//       promedio de streams (cadena de fma por s).
// a int16 va aparte porque cada bloque de up necesita las T filas enteras (la Hadamard 256 y el
// maximo son de toda la fila): rehacerla en los 128 bloques (la variante sk81_up, borrada el
// 2026-12-07) llevaba up de 7,1 a 12,9 us de T=1 a T=8; aparte, de 7,2 a 7,8.
// La K de cada mma va con la misma permutacion en A y en B (cada hilo 8 bytes seguidos), como
// SK-56: los pesos quedan como en la conversion de hc_int8_q4.
// La version persistente de un lanzamiento con 3 barreras (commit 34f3aa4778) daba lo mismo pero
// perdia contra cuBLAS: las barreras y la grilla se llevaban ~13 us.
//
// PTX-FP sk81_norma: aritmetica=81 conversion=19 movimiento=21
// SASS-FP sk81_norma: aritmetica=76 conversion=19
// PTX-FP sk81_down: 0
// SASS-FP sk81_down: 0
// PTX-FP sk81_up_aq: aritmetica=101 conversion=13 movimiento=39
// SASS-FP sk81_up_aq: aritmetica=93 conversion=13
// PTX-FP sk81_a16: aritmetica=42 conversion=14 movimiento=25
// SASS-FP sk81_a16: aritmetica=40 conversion=14
// PTX-FP sk81_piso: 0
// SASS-FP sk81_piso: 0
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float exp_det(float t) {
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

__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.f), y);
    return y;
}

__device__ __forceinline__ float rsq_det(float x) {
    float y = __int_as_float(0x5F3759DF - (__float_as_int(x) >> 1));
    const float medio = __fmul_rn(x, 0.5f);
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmul_rn(y, __fmaf_rn(-__fmul_rn(medio, y), y, 1.5f));
    return y;
}

#define COLP 272
#define C16 0x1.0002p-19f  // fp32(1 / (16 * 32767))

template <bool CG>
__device__ __forceinline__ float z_de(const int* q, const float* ex, unsigned k, float sdk) {
    float t[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int a = CG ? __ldcg(q + s * COLP + k) : q[s * COLP + k];
        const float e = CG ? __ldcg(ex + s) : ex[s];
        t[s] = __fmul_rn(__int2float_rn(a), e);
    }
    const float zc = __fadd_rn(__fadd_rn(__fadd_rn(t[0], t[1]), t[2]), t[3]);
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(zc, sdk)));
}

#define DOWN0 60       // primer bloque de A2 (68 tareas: 4 streams x 17 pares de columnas de 8)
#define TAREAS_DOWN 68

__device__ __forceinline__ void cp8(void* dst, const void* src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void mma_s8(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_u8(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct Arg {
    const __nv_bfloat16* h;
    __nv_bfloat16* ho;
    __nv_bfloat16* xn;
    const __nv_bfloat16* y;
    const __nv_bfloat16* iny;
    const __nv_bfloat16* w;
    const int8_t* qd;
    const int8_t* sg_d;
    int8_t* xq;
    float* ex;
    int* acc;
    const float* sd;
    const int8_t* qu;
    const float* su;
    const int8_t* sg_u;
    short* aq;
    float* ea;
    __nv_bfloat16* ent;
    __nv_bfloat16* zi;
    int sy, si, R, C, T, rep;
    float eps;
};

struct CNorma {
    float sm[8];
    unsigned sem[8];
    int buf[2048];
};

struct CDown {                   // dinamica: 69.632 B (swizzle XOR por fila, 0 conflictos de banco)
    uint4 wd[8][8][32];          // fragmentos B de down: [warp][g=0..7][chunk16 ^ g] (512 B/fila)
    uint4 xa[2][4][8][32];       // fragmentos A (xq): [filas 0-7 / 8-15][cuarto de K][g=0..7][chunk16 ^ g]
    int red[2][4][16][8];
};

#define AQP 264  // paso de fila de aq en shared (en int16): sin conflictos de banco en up

struct CUp {
    uint4 wu[8][8][16];   // fragmentos B de up: [warp][g=0..7][chunk16 ^ g] (256 B/fila)
    short aq[16][AQP];
    float ea[16];
    float cs[16][4][16];  // sigmoides: [fila][stream][canal]
};

// A1 de la fila t, stream s (la norma de SK-55 y el int8 de SK-42bf).
__device__ __forceinline__ void norma_q8(const Arg& A, unsigned t, unsigned s, CNorma& S)
{
    const __nv_bfloat16* __restrict__ h = A.h;
    __nv_bfloat16* __restrict__ ho = A.ho;
    __nv_bfloat16* __restrict__ xn = A.xn;
    const __nv_bfloat16* __restrict__ y = A.y;
    const __nv_bfloat16* __restrict__ iny = A.iny;
    const __nv_bfloat16* __restrict__ w = A.w;
    const int8_t* __restrict__ sg_d = A.sg_d;
    int8_t* __restrict__ xq = A.xq;
    float* __restrict__ ex = A.ex;
    const int sy = A.sy, si = A.si, rep = A.rep;
    const float eps = A.eps;
    float* sm = S.sm;
    unsigned* sem = S.sem;
    int* buf = S.buf;
    __syncthreads();
    const unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const unsigned c0 = tid * 8;
    const uint2 usg = *reinterpret_cast<const uint2*>(sg_d + s * 2048 + c0);
    const unsigned sgw[2] = {usg.x, usg.y};
    const uint4 uw = *reinterpret_cast<const uint4*>(w + s * 2048 + c0);
    const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
    const size_t fila = (size_t)t * 8192 + s * 2048 + c0;
    const uint4 uy = *reinterpret_cast<const uint4*>(y + (size_t)t * (unsigned)sy + c0);
    const __nv_bfloat16* hy = reinterpret_cast<const __nv_bfloat16*>(&uy);
    const uint4 uh = *reinterpret_cast<const uint4*>(h + (rep ? (size_t)t * 2048 + c0 : fila));
    const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&uh);
    const float qi = __fmul_rn(__bfloat162float(iny[(size_t)t * (unsigned)si + (si ? s : 0u)]), 0.25f);
    const float r = rec_det(__fadd_rn(1.f, exp_det(-qi)));
    const float gg = __fadd_rn(r, r);
    float v[8], ss = 0.f;
    uint4 un;
    __nv_bfloat16* hn = reinterpret_cast<__nv_bfloat16*>(&un);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        hn[j] = __float2bfloat16_rn(__fmaf_rn(__bfloat162float(hy[j]), gg, __bfloat162float(hh[j])));
        v[j] = __bfloat162float(hn[j]);
        ss = __fmaf_rn(v[j], v[j], ss);
    }
    *reinterpret_cast<uint4*>(ho + fila) = un;
#pragma unroll
    for (int m = 16; m; m >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m));
    sm[wp] = ss;
    __syncthreads();
    ss = sm[lane & 7];
#pragma unroll
    for (int m = 4; m; m >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, m));
    const float rs = rsq_det(__fadd_rn(__fmul_rn(ss, 1.f / 2048.f), eps));
    uint4 ux;
    __nv_bfloat16* hx = reinterpret_cast<__nv_bfloat16*>(&ux);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float tt = __fmul_rn(v[j], rs);
        hx[j] = __float2bfloat16_rn(__fmaf_rn(tt, __bfloat162float(hw[j]), tt));
    }
    *reinterpret_cast<uint4*>(xn + fila) = ux;

    // xn_s -> int8: SK-42bf
    const unsigned short* bx = reinterpret_cast<const unsigned short*>(&ux);
    unsigned mg[8], ee[8], em = 1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned b = bx[j];
        const unsigned e = min((b >> 7) & 255u, 254u);
        mg[j] = (((e + 255u) >> 8) << 7) | (b & 127u);
        ee[j] = max(e, 1u);
        em = max(em, ee[j]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) em = max(em, __shfl_xor_sync(0xffffffffu, em, m));
    sem[wp] = em;
    __syncthreads();
    unsigned E = 64;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) E = max(E, sem[w2]);
    int vi[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int sh = (int)ee[j] - (int)E + 11;
        const unsigned izq = mg[j] << max(sh, 0);
        const unsigned k = (unsigned)min(max(-sh, 1), 16);
        const unsigned der = (mg[j] + (1u << (k - 1))) >> k;
        const unsigned mag = sh >= 0 ? izq : der;
        const unsigned neg = (bx[j] >> 15) ^ ((sgw[j >> 2] >> (8 * (j & 3) + 7)) & 1u);
        vi[j] = (int)((mag ^ (0u - neg)) + neg);
    }
#pragma unroll
    for (int d = 1; d < 8; d <<= 1)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (!(j & d)) {
                const int a = vi[j], b = vi[j + d];
                vi[j] = a + b;
                vi[j + d] = a - b;
            }
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int n = -(int)((lane >> k) & 1u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int o = __shfl_xor_sync(0xffffffffu, vi[j], 1 << k);
            vi[j] = o + ((vi[j] ^ n) - n);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) buf[wp * 256 + lane * 8 + j] = vi[j];
    __syncthreads();
    int u[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) u[j] = 0;
#pragma unroll
    for (unsigned w2 = 0; w2 < 8; ++w2) {
        const int n = -(int)(__popc(wp & w2) & 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) u[j] += (buf[w2 * 256 + lane * 8 + j] ^ n) - n;
    }
    unsigned au[8], mx = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = u[j] >> 31;
        au[j] = (unsigned)((u[j] ^ n) - n);
        mx = max(mx, au[j]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    __syncthreads();
    sem[wp] = mx;
    __syncthreads();
    unsigned umax = 1;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) umax = max(umax, sem[w2]);
    unsigned pk[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned long long resto = 254ull * au[j] + umax;
        unsigned qq = 0;
#pragma unroll
        for (int bit = 6; bit >= 0; --bit) {
            const unsigned long long d = (unsigned long long)umax << (bit + 1);
            const unsigned long long cabe = resto >= d;
            resto -= d & (0ull - cabe);
            qq |= (unsigned)cabe << bit;
        }
        const unsigned neg = (unsigned)u[j] >> 31;
        pk[j >> 2] |= (((qq ^ (0u - neg)) + neg) & 255u) << (8 * (j & 3));
    }
    *reinterpret_cast<uint2*>(xq + fila) = make_uint2(pk[0], pk[1]);
    if (tid == 0) {
        const float p = __int_as_float((int)(E - 18u) << 23);
        ex[t * 4 + s] = __fmul_rn(__fmul_rn((float)umax, 0x1.6ce3aep-13f), p);
    }
}

// Down de la tarea d (un bloque): los fragmentos B (pesos) y A (xq de las T filas; los warps
// 0-3 piden los de su cuarto de K, que comparten con los 4-7) a shared por cp.async, todo pedido
// antes de esperar nada; mma, suma de los 4 cuartos de K en shared; acc de las T filas.
extern "C" __global__ void __launch_bounds__(256)
sk81_down(Arg A)
{
    extern __shared__ __align__(16) unsigned char dyn[];
    CDown& S = *reinterpret_cast<CDown*>(dyn);
    const unsigned d = blockIdx.x;
    const unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, tg = lane & 3;
    const unsigned s = d / 17, kq = wp & 3;
    const int T = A.T;
    const unsigned m0 = g < (unsigned)T ? 0xffffffffu : 0u, m1 = g + 8 < (unsigned)T ? 0xffffffffu : 0u;
    const unsigned n0 = (2 * (d % 17) + (wp >> 2)) * 8;
    const unsigned n = n0 + g;
    const unsigned mn = n < (unsigned)A.R ? 0xffffffffu : 0u;
    const size_t base16 = (size_t)s * 2048 + kq * 512 + (size_t)lane * 16;
    // 8 x cp.async.cg 16 B por fila contigua de 512 B (bypass L1, mitad de instrucciones)
#pragma unroll
    for (unsigned r = 0; r < 8; ++r) {
        const unsigned nr = min(n0 + r, (unsigned)A.R - 1);
        cp16(&S.wd[wp][r][lane ^ r], A.qd + (size_t)nr * 8192 + base16);
    }
    if (wp < 4) {
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
            const unsigned tr = min(r, (unsigned)T - 1);
            cp16(&S.xa[0][kq][r][lane ^ r], A.xq + (size_t)tr * 8192 + base16);
        }
        if (T > 8) {
#pragma unroll
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned tr = min(r + 8, (unsigned)T - 1);
                cp16(&S.xa[1][kq][r][lane ^ r], A.xq + (size_t)tr * 8192 + base16);
            }
        }
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
    int c[4] = {0, 0, 0, 0};
    const unsigned tg_hi = tg >> 1, tg_lo = tg & 1;
#pragma unroll
    for (unsigned kk = 0; kk < 16; ++kk) {
        const unsigned ch = (kk * 2 + tg_hi) ^ g;
        const uint2 a0 = reinterpret_cast<const uint2*>(&S.xa[0][kq][g][ch])[tg_lo];
        const uint2 a1 = T > 8 ? reinterpret_cast<const uint2*>(&S.xa[1][kq][g][ch])[tg_lo] : make_uint2(0u, 0u);
        const uint2 b = reinterpret_cast<const uint2*>(&S.wd[wp][g][ch])[tg_lo];
        mma_s8(c, a0.x & m0, a1.x & m1, a0.y & m0, a1.y & m1, b.x & mn, b.y & mn);
    }
    S.red[wp >> 2][kq][g][tg * 2] = c[0];
    S.red[wp >> 2][kq][g][tg * 2 + 1] = c[1];
    S.red[wp >> 2][kq][g + 8][tg * 2] = c[2];
    S.red[wp >> 2][kq][g + 8][tg * 2 + 1] = c[3];
    __syncthreads();
    const unsigned u = tid >> 7, r = (tid >> 3) & 15, cc = tid & 7;
    const unsigned col = (2 * (d % 17) + u) * 8 + cc;
    if (r < (unsigned)T && col < (unsigned)A.C)
        A.acc[((size_t)r * 4 + s) * COLP + col] =
            ((S.red[u][0][r][cc] + S.red[u][1][r][cc]) + S.red[u][2][r][cc]) + S.red[u][3][r][cc];
}

// T filas (1 a 16). Ver Arg; xq, ex, acc: trabajo [T][8192] int8, [T][4], [T][4][272] int32 (aq y
// ea no se usan: quedan en shared). y e iny con pasos sy y si (0: la fila de ceros, sin pendiente).
// R: filas de qd (272 o 256); C: columnas de down/inject (260 o 256).
extern "C" __global__ void __launch_bounds__(256)
sk81_norma(Arg A)
{
    __shared__ __align__(16) CNorma S;
    norma_q8(A, blockIdx.x >> 2, blockIdx.x & 3, S);
}

extern "C" __global__ void __launch_bounds__(256)
sk81_up_aq(Arg A)
{
    __shared__ __align__(16) CUp S;
    const unsigned b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const unsigned g = lane >> 2, tg = lane & 3;
    const int T = A.T;
    // al entrar: los pesos de up del bloque a shared por cp.async.cg 16 B (4 emisiones en vez de 8)
    const unsigned sB = wp & 3, u = wp >> 2, c0 = b * 16;
    const unsigned r_sub = lane >> 4, ch16 = lane & 15;
    const int8_t* src0 = A.qu + (size_t)(sB * 2048 + c0 + u * 8 + r_sub) * 256 + ch16 * 16;
#pragma unroll
    for (unsigned rr = 0; rr < 8; rr += 2)
        cp16(&S.wu[wp][rr + r_sub][ch16 ^ (rr + r_sub)], src0 + (size_t)rr * 256);
    asm volatile("cp.async.commit_group;\n" ::);
    const float2 su2 = *reinterpret_cast<const float2*>(A.su + sB * 2048 + c0 + u * 8 + tg * 2);
    // aq [T][256] int16 de sk81_a16 (16 bytes por pedido) y ea
    for (unsigned i = tid; i < (unsigned)T * 32; i += 256)
        cp16(&S.aq[i >> 5][(i & 31) * 8], A.aq + (size_t)i * 8);
    if (tid < (unsigned)T) S.ea[tid] = __ldcg(A.ea + tid);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
    const short* a0p = S.aq[min(g, (unsigned)T - 1)] + tg * 8;
    const short* a1p = S.aq[min(g + 8, (unsigned)T - 1)] + tg * 8;
    const unsigned m0 = g < (unsigned)T ? 0xffffffffu : 0u, m1 = g + 8 < (unsigned)T ? 0xffffffffu : 0u;
    const unsigned tg_hi = tg >> 1, tg_lo = tg & 1;
#pragma unroll
    for (unsigned kk = 0; kk < 8; ++kk) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(a0p + kk * 32);
        const uint4 v1 = *reinterpret_cast<const uint4*>(a1p + kk * 32);
        const uint2 bw = reinterpret_cast<const uint2*>(&S.wu[wp][g][(kk * 2 + tg_hi) ^ g])[tg_lo];
        // bytes altos (s8) y bajos (u8) de los int16: 4 por registro, en el orden de k
        const unsigned h0 = __byte_perm(v0.x, v0.y, 0x7531) & m0, l0 = __byte_perm(v0.x, v0.y, 0x6420) & m0;
        const unsigned h2 = __byte_perm(v0.z, v0.w, 0x7531) & m0, l2 = __byte_perm(v0.z, v0.w, 0x6420) & m0;
        const unsigned h1 = __byte_perm(v1.x, v1.y, 0x7531) & m1, l1 = __byte_perm(v1.x, v1.y, 0x6420) & m1;
        const unsigned h3 = __byte_perm(v1.z, v1.w, 0x7531) & m1, l3 = __byte_perm(v1.z, v1.w, 0x6420) & m1;
        mma_s8(ch, h0, h1, h2, h3, bw.x, bw.y);
        mma_u8(cl, l0, l1, l2, l3, bw.x, bw.y);
    }
    // c0, c1: fila de token g, canales 2 tg, 2 tg + 1 del fragmento; c2, c3: fila g + 8
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const unsigned r = g + (e >> 1) * 8;
        if (r < (unsigned)T) {
            const int acc = ch[e] * 256 + cl[e];
            const float sue = (e & 1) ? su2.y : su2.x;
            const float lg = __fmul_rn(__fmul_rn(__int2float_rn(acc), S.ea[r]), sue);
            S.cs[r][sB][u * 8 + tg * 2 + (e & 1)] = rec_det(__fadd_rn(1.f, exp_det(-lg)));
        }
    }
    __syncthreads();
    const unsigned r = tid >> 4, cc = tid & 15;
    if (r < (unsigned)T) {
        float m = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            m = __fmaf_rn(S.cs[r][q][cc],
                          __bfloat162float(__ldcg(A.xn + (size_t)r * 8192 + q * 2048 + c0 + cc)), m);
        A.ent[(size_t)r * 2048 + c0 + cc] = __float2bfloat16_rn(__fmul_rn(m, 0.25f));
    }
}

// sk81_a16 (T bloques, uno por fila t): z, silu y a -> int16 de la fila con 256 hilos; aq, ea y
// zi a la global, una vez.
struct CA16 {
    unsigned sem[8];
    int buf[256];
};

extern "C" __global__ void __launch_bounds__(256)
sk81_a16(Arg A)
{
    __shared__ CA16 S;
    const unsigned t = blockIdx.x;
    const int* __restrict__ acc = A.acc;
    const float* __restrict__ ex = A.ex;
    const float* __restrict__ sd = A.sd;
    const int8_t* __restrict__ sg_u = A.sg_u;
    short* __restrict__ aq = A.aq;
    float* __restrict__ ea = A.ea;
    __nv_bfloat16* __restrict__ zi = A.zi;
    const int C = A.C;
    unsigned* sem = S.sem;
    int* buf = S.buf;
    const unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int* q = acc + (size_t)t * 4 * COLP;
    const float* e4 = ex + t * 4;
    const float zk = z_de<true>(q, e4, tid, sd[tid]);
    if (tid < 4 && C > 256)
        zi[t * 4 + tid] = __float2bfloat16_rn(z_de<true>(q, e4, 256 + tid, sd[256 + tid]));
    const float vv = __fmul_rn(zk, 0.25f);
    const float a = __fmul_rn(vv, rec_det(__fadd_rn(1.f, exp_det(-vv))));
    const unsigned ba = __float_as_uint(a);
    const unsigned e = min((ba >> 23) & 255u, 254u);
    const unsigned mag = (((e + 255u) >> 8) << 23) | (ba & 0x7FFFFFu);
    const unsigned eea = max(e, 1u);
    unsigned em = eea;
#pragma unroll
    for (int m = 16; m; m >>= 1) em = max(em, __shfl_xor_sync(0xffffffffu, em, m));
    if (lane == 0) sem[wp] = em;
    __syncthreads();
    unsigned Ea = 64;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) Ea = max(Ea, sem[w2]);
    const unsigned k = min(Ea - eea + 2u, 31u);
    const unsigned mm = (mag + (1u << (k - 1))) >> k;
    const unsigned nega = (ba >> 31) ^ (((unsigned)(int)sg_u[tid] >> 31) & 1u);
    int va = (int)((mm ^ (0u - nega)) + nega);
#pragma unroll
    for (int kk = 0; kk < 5; ++kk) {
        const int n = -(int)((lane >> kk) & 1u);
        const int o = __shfl_xor_sync(0xffffffffu, va, 1 << kk);
        va = o + ((va ^ n) - n);
    }
    buf[wp * 32 + lane] = va;
    __syncthreads();
    int ua = 0;
#pragma unroll
    for (unsigned w2 = 0; w2 < 8; ++w2) {
        const int n = -(int)(__popc(wp & w2) & 1);
        ua += (buf[w2 * 32 + lane] ^ n) - n;
    }
    const int na = ua >> 31;
    const unsigned aua = (unsigned)((ua ^ na) - na);
    unsigned mx = aua;
#pragma unroll
    for (int m = 16; m; m >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    __syncthreads();
    if (lane == 0) sem[wp] = mx;
    __syncthreads();
    unsigned umax = 1;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) umax = max(umax, sem[w2]);
    unsigned long long resto = 65534ull * aua + umax;
    unsigned qq = 0;
#pragma unroll
    for (int bit = 14; bit >= 0; --bit) {
        const unsigned long long d = (unsigned long long)umax << (bit + 1);
        const unsigned long long cabe = resto >= d;
        resto -= d & (0ull - cabe);
        qq |= (unsigned)cabe << bit;
    }
    const unsigned neg = (unsigned)ua >> 31;
    aq[t * 256 + tid] = (short)((qq ^ (0u - neg)) + neg);
    if (tid == 0)
        ea[t] = __fmul_rn(__fmul_rn((float)umax, C16), __int_as_float((int)(Ea - 21u) << 23));
}

// Solo medida (el piso de la prueba de kernel): lee n16 bloques de 16 bytes una vez, con la
// grilla que se le de, y escribe un xor por bloque (que no se elimine la lectura). n16 = 0: el
// costo de un lanzamiento vacio.
extern "C" __global__ void __launch_bounds__(256)
sk81_piso(const uint4* __restrict__ x, unsigned* __restrict__ out, int n16)
{
    unsigned a = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n16; i += gridDim.x * 256) {
        const uint4 v = __ldcs(x + i);
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) a ^= __shfl_xor_sync(0xffffffffu, a, m);
    if ((threadIdx.x & 31) == 0 && a == 0x9e3779b9u) out[blockIdx.x] = a;
}
