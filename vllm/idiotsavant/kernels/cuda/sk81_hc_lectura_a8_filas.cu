// SK-81: la lectura de la HC de Qwen4 con ENTRADA ENTERA (receta w8a8h16, la de SK-80) para 1 a 16
// filas de token (el decode y la verificacion de DFlash2) en UN lanzamiento persistente, sin
// cuBLAS. Especificacion bit a bit: tools/idiotsavant/qwen4_looped/sk80_emu.py (sk80 con T filas).
//
// Grilla de NB = 128 bloques de 256 hilos, todos residentes (2 por SM). Lo que no depende de nada
// se pide al entrar: los pesos de up a registros (fragmentos B de mma, 16 por hilo) y los de down
// a shared por cp.async (32 KB por bloque de down), en vuelo mientras corre la norma.
//   A1. bloques b < 4 T, (t, s) = (b / 4, b % 4): la norma de SK-55/SK-80 (ho, xn bit a bit) y
//       xn_s -> int8 con la cuenta entera de SK-42bf; escribe xq [T][8192] y ex [T][4].
//   barrera 1
//   A2. bloques 60..127, tarea (s, par de columnas de 8): down con mma.sync m16n8k32 s8 x s8 ->
//       s32 (M = filas de token, N = 8 columnas, cada warp un cuarto de la K del stream); la
//       suma de los 4 cuartos una vez por bloque en shared (entera: el orden no cambia nada);
//       escribe acc [T][4][272].
//   barrera 2
//   B0. bloques b < T: z de la fila b (4 conversiones por la escala del stream, en orden, * sd,
//       bf16), silu, a -> int16 con Hadamard 256 entera; aq [T][256], ea [T], zi [T][4].
//   barrera 3
//   B.  cada bloque, 16 canales x 4 streams (un warp por stream y 8 canales): up con mma
//       u8/s8 x s8 (a int16 = 256 hi + lo, hi s8 y lo u8: dos mma, exacto), lg = (f(acc) ea) su,
//       sigmoide de cada elemento en paralelo y promedio de streams (cadena de fma por s).
// La K de cada mma va con la misma permutacion en A y en B (cada hilo 8 bytes seguidos), como
// SK-56: los pesos quedan como en la conversion de hc_int8_q4.
// Barreras: las de SK-55 (contador de 64 bits por ranura, tope, error pegajoso, aviso en memoria
// fijada del host). Un bloque que llega al tope (o que entra con el error marcado) hace TODO solo
// (A1, A2 y B0 de todas las filas, con los pesos desde la global, escribiendo lo mismo que los
// demas) antes de sumar los boletos que le faltan, y despues su B: misma cuenta, mas lento.
//
// PTX-FP sk81_hc_lectura_a8: aritmetica=224 conversion=46 movimiento=85
// SASS-FP sk81_hc_lectura_a8: aritmetica=244 conversion=54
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

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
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

#define NB 128
#define DOWN0 60       // primer bloque de A2 (68 tareas: 4 streams x 17 pares de columnas de 8)
#define TAREAS_DOWN 68
#ifndef TOPE81_NS
#define TOPE81_NS 2000000ull
#endif
#ifndef META81
#define META81 0
#endif
// Medida (solo la prueba de kernel; el servido va sin defines): ABL81 = 1 solo las 3 barreras,
// 2 la grilla vacia, 3 sin B, 4 sin A1, 5 sin A2, 6 sin B0. Con ABL81 != 0 el resultado no vale.
#ifndef ABL81
#define ABL81 0
#endif

__device__ __forceinline__ unsigned long long reloj_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void cp8(void* dst, const void* src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src));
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

struct Compartida {
    float sm[8];
    unsigned sem[8];
    int buf[2048];
    int red[2][4][16][8];
    uint2 wd[8][16][32];  // fragmentos B de down del bloque: [warp][paso de k][lane]
    unsigned sc;
};

// A1 de la fila t, stream s (la norma y el int8 de SK-80).
__device__ __noinline__ void norma_q8(const Arg& A, unsigned t, unsigned s, Compartida& S)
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

    // xn_s -> int8: SK-42bf (la misma cuenta que SK-80)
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

// B0 de la fila t: z, silu y a -> int16 (la de SK-80); zi de inject.
__device__ __noinline__ void a16(const Arg& A, unsigned t, Compartida& S)
{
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
    __syncthreads();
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

// Pide a shared los fragmentos B de down de la tarea d (los 16 pasos de k del cuarto del warp).
__device__ __forceinline__ void pedir_down(const Arg& A, unsigned d, Compartida& S)
{
    const unsigned lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2, tg = lane & 3;
    const unsigned s = d / 17, j = 2 * (d % 17) + (wp >> 2), kq = wp & 3;
    const unsigned n = j * 8 + g;
    const int8_t* src = A.qd + (size_t)min(n, (unsigned)A.R - 1) * 8192 + s * 2048 + kq * 512 + tg * 8;
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) cp8(&S.wd[wp][kk][lane], src + kk * 32);
}

// A2 de la tarea d: B de shared (desde_s) o de la global; acc de las T filas.
template <bool DESDE_S>
__device__ __forceinline__ void down(const Arg& A, unsigned d, Compartida& S)
{
    const unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, tg = lane & 3;
    const unsigned s = d / 17, j = 2 * (d % 17) + (wp >> 2), kq = wp & 3;
    const unsigned n = j * 8 + g;
    const int T = A.T;
    const unsigned m0 = g < (unsigned)T ? 0xffffffffu : 0u, m1 = g + 8 < (unsigned)T ? 0xffffffffu : 0u;
    const unsigned mn = n < (unsigned)A.R ? 0xffffffffu : 0u;
    const size_t base = (size_t)s * 2048 + kq * 512 + tg * 8;
    const int8_t* x0 = A.xq + (size_t)min(g, (unsigned)T - 1) * 8192 + base;
    const int8_t* x1 = A.xq + (size_t)min(g + 8, (unsigned)T - 1) * 8192 + base;
    const int8_t* wq = A.qd + (size_t)min(n, (unsigned)A.R - 1) * 8192 + base;
    int c[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const uint2 a0 = __ldcg(reinterpret_cast<const uint2*>(x0 + kk * 32));
        uint2 a1 = make_uint2(0u, 0u);
        if (T > 8) a1 = __ldcg(reinterpret_cast<const uint2*>(x1 + kk * 32));
        const uint2 b = DESDE_S ? S.wd[wp][kk][lane] : *reinterpret_cast<const uint2*>(wq + kk * 32);
        mma_s8(c, a0.x & m0, a1.x & m1, a0.y & m0, a1.y & m1, b.x & mn, b.y & mn);
    }
    __syncthreads();  // red la uso la tarea anterior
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

// Barrera de grilla con tope (la de SK-55). ya: el bloque ya cayo, solo suma su boleto.
__device__ __forceinline__ bool barrera(unsigned long long* ctr, unsigned* err, unsigned* aviso,
                                        bool ya, Compartida& S)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned long long ticket = atomicAdd(ctr, 1ull);
        const unsigned long long meta = (ticket / NB + 1) * NB + META81;
        unsigned sc = ya ? 1u : (*(volatile unsigned*)err & 1u);
        if (!sc) {
            const unsigned long long t0 = reloj_ns();
            while (*(volatile unsigned long long*)ctr < meta) {
                if (reloj_ns() - t0 > TOPE81_NS) {
                    atomicOr(err, 1u);
                    *(volatile unsigned*)aviso = 1u;
                    sc = 1u;
                    break;
                }
            }
        }
        __threadfence();
        S.sc = sc;
    }
    __syncthreads();
    return S.sc != 0;
}

// T filas (1 a 16). Ver Arg; xq, ex, acc, aq, ea: trabajo [T][8192] int8, [T][4], [T][4][272]
// int32, [T][256] int16, [T]. y e iny con pasos sy y si (0: la fila de ceros, sin pendiente).
// R: filas de qd (272 o 256); C: columnas de down/inject (260 o 256).
extern "C" __global__ void __launch_bounds__(256, 2)
sk81_hc_lectura_a8(Arg A, unsigned long long* ctr, unsigned* err, unsigned* aviso)
{
    __shared__ __align__(16) Compartida S;
    const unsigned b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const unsigned g = lane >> 2, tg = lane & 3;
    const int T = A.T;
    const bool es_down = b >= DOWN0;

    // al entrar: down a shared (cp.async) y up a registros, sin esperar
    if (es_down) pedir_down(A, b - DOWN0, S);
    asm volatile("cp.async.commit_group;\n" ::);
    const unsigned sB = wp & 3, u = wp >> 2, c0 = b * 16;
    const unsigned fila_w = sB * 2048 + c0 + u * 8 + g;  // la fila de up del fragmento B
    uint2 bu[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
        bu[kk] = *reinterpret_cast<const uint2*>(A.qu + (size_t)fila_w * 256 + kk * 32 + tg * 8);
    const float2 su2 = *reinterpret_cast<const float2*>(A.su + sB * 2048 + c0 + u * 8 + tg * 2);

    bool caido = false;
    int hechas = 0;
#if ABL81 != 2
#if ABL81 != 4 && ABL81 != 1
    if (b < 4u * T) norma_q8(A, b >> 2, b & 3, S);
#endif
    caido = barrera(ctr, err, aviso, false, S);
    hechas = 1;
    if (!caido) {
#if ABL81 != 5 && ABL81 != 1
        if (es_down) {
            asm volatile("cp.async.wait_all;\n" ::);
            __syncwarp();
            down<true>(A, b - DOWN0, S);
        }
#endif
        caido = barrera(ctr, err, aviso, false, S);
        hechas = 2;
    }
    if (!caido) {
#if ABL81 != 6 && ABL81 != 1
        if (b < (unsigned)T) a16(A, b, S);
#endif
        caido = barrera(ctr, err, aviso, false, S);
        hechas = 3;
    }
    if (caido) {
        asm volatile("cp.async.wait_all;\n" ::);
#pragma unroll 1
        for (unsigned q = 0; q < 4u * T; ++q) norma_q8(A, q >> 2, q & 3, S);
        __syncthreads();
#pragma unroll 1
        for (unsigned d = 0; d < TAREAS_DOWN; ++d) down<false>(A, d, S);
        __syncthreads();
#pragma unroll 1
        for (unsigned t = 0; t < (unsigned)T; ++t) a16(A, t, S);
        for (; hechas < 3; ++hechas) barrera(ctr, err, aviso, true, S);
    }
#endif  // ABL81 != 2

#if ABL81 == 0 || ABL81 >= 4
    // B: up con mma (a int16 = 256 hi + lo), sigmoide y promedio de streams
    asm volatile("cp.async.wait_all;\n" ::);
    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
    const short* a0p = A.aq + (size_t)min(g, (unsigned)T - 1) * 256 + tg * 8;
    const short* a1p = A.aq + (size_t)min(g + 8, (unsigned)T - 1) * 256 + tg * 8;
    const unsigned m0 = g < (unsigned)T ? 0xffffffffu : 0u, m1 = g + 8 < (unsigned)T ? 0xffffffffu : 0u;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const uint4 v0 = __ldcg(reinterpret_cast<const uint4*>(a0p + kk * 32));
        uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
        if (T > 8) v1 = __ldcg(reinterpret_cast<const uint4*>(a1p + kk * 32));
        // bytes altos (s8) y bajos (u8) de los int16: 4 por registro, en el orden de k
        const unsigned h0 = __byte_perm(v0.x, v0.y, 0x7531) & m0, l0 = __byte_perm(v0.x, v0.y, 0x6420) & m0;
        const unsigned h2 = __byte_perm(v0.z, v0.w, 0x7531) & m0, l2 = __byte_perm(v0.z, v0.w, 0x6420) & m0;
        const unsigned h1 = __byte_perm(v1.x, v1.y, 0x7531) & m1, l1 = __byte_perm(v1.x, v1.y, 0x6420) & m1;
        const unsigned h3 = __byte_perm(v1.z, v1.w, 0x7531) & m1, l3 = __byte_perm(v1.z, v1.w, 0x6420) & m1;
        mma_s8(ch, h0, h1, h2, h3, bu[kk].x, bu[kk].y);
        mma_u8(cl, l0, l1, l2, l3, bu[kk].x, bu[kk].y);
    }
    // c0, c1: fila de token g, canales 2 tg, 2 tg + 1 del fragmento; c2, c3: fila g + 8
    float* cs = reinterpret_cast<float*>(S.buf);  // [16 filas][4 streams][16 canales]
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const unsigned r = g + (e >> 1) * 8;
        if (r < (unsigned)T) {
            const int acc = ch[e] * 256 + cl[e];
            const float sue = (e & 1) ? su2.y : su2.x;
            const float lg = __fmul_rn(__fmul_rn(__int2float_rn(acc), __ldcg(A.ea + r)), sue);
            cs[(r * 4 + sB) * 16 + u * 8 + tg * 2 + (e & 1)] = rec_det(__fadd_rn(1.f, exp_det(-lg)));
        }
    }
    __syncthreads();
    {
        const unsigned r = tid >> 4, cc = tid & 15;
        if (r < (unsigned)T) {
            float m = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                m = __fmaf_rn(cs[(r * 4 + q) * 16 + cc],
                              __bfloat162float(__ldcg(A.xn + (size_t)r * 8192 + q * 2048 + c0 + cc)), m);
            A.ent[(size_t)r * 2048 + c0 + cc] = __float2bfloat16_rn(__fmul_rn(m, 0.25f));
        }
    }
#endif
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
