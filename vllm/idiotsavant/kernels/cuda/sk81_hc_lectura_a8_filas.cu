// SK-81: la lectura de la HC de Qwen4 con ENTRADA ENTERA (receta w8a8h16, la de SK-80) para
// VARIAS filas de token (2 a 16: la verificacion de DFlash2), sin cuBLAS. Cada peso se lee una
// vez para las T filas. Misma cuenta que SK-80 fila por fila; especificacion bit a bit:
// tools/idiotsavant/qwen4_looped/sk80_emu.py (sk80 con T filas). Cuatro entradas, en orden:
//
//   sk81_norma_q8  grilla (T, 4): la norma de SK-55/SK-80 del stream s de la fila t (ho, xn) y
//                  xn_s -> int8 con la cuenta entera de SK-42bf; escribe xq [T][8192] y ex [T][4].
//                  Con rep, h es [T, 2048] para los 4 streams (el repeat de la primera lectura).
//   sk81_down      grilla (26, 4): las 10 filas de down/inject del grupo en registros (una vez) y,
//                  por fila de token, la GEMV con dp4a; acumuladores int32 [T][4][272].
//   sk81_a16       grilla (T): z (4 conversiones por la escala del stream, en orden, * sd, bf16),
//                  silu, a -> int16 con Hadamard 256 entera; aq [T][256], ea [T] y zi [T][4].
//   sk81_up        grilla (128): up y su escala del bloque a shared (una vez) y, por fila de token,
//                  la GEMV con dp2a, sigmoide y promedio de streams (como la fase B de SK-80).
//
// Diferencia con el diseno anotado: down va con dp4a y no con IMMA m16n8k32: con los pesos en
// registros y T <= 16 la cuenta entera no es el cuello (son los bytes y las reducciones); IMMA
// queda como mejora medible.
//
// PTX-FP sk81_norma_q8: aritmetica=81 conversion=19 movimiento=21
// SASS-FP sk81_norma_q8: aritmetica=76 conversion=19
// PTX-FP sk81_down: 0
// SASS-FP sk81_down: 0
// PTX-FP sk81_a16: aritmetica=42 conversion=14 movimiento=25
// SASS-FP sk81_a16: aritmetica=40 conversion=14
// PTX-FP sk81_up: aritmetica=43 conversion=11 movimiento=31
// SASS-FP sk81_up: aritmetica=41 conversion=11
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

#define NC 10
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

// T filas: h [T, 8192] (o [T, 2048] con rep); y [T, 2048] e iny [T, 4] con pasos sy y si (0 sin
// escritura pendiente: la fila de ceros); w [8192]; ho, xn [T, 8192]; xq int8 [T, 8192]; ex [T, 4].
extern "C" __global__ void __launch_bounds__(256)
sk81_norma_q8(const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ ho,
              __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ y,
              const __nv_bfloat16* __restrict__ iny, const __nv_bfloat16* __restrict__ w,
              const int8_t* __restrict__ sg_d, int8_t* __restrict__ xq, float* __restrict__ ex,
              int sy, int si, float eps, int rep)
{
    __shared__ float sm[8];
    __shared__ unsigned sem[8];
    __shared__ int buf[2048];
    const unsigned t = blockIdx.x, s = blockIdx.y;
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

// qd int8 [>= C, 8192]; xq [T, 8192]; acc int32 [T][4][272] (columnas < C).
extern "C" __global__ void __launch_bounds__(256)
sk81_down(const int8_t* __restrict__ qd, const int8_t* __restrict__ xq, int* __restrict__ acc,
          int C, int T)
{
    __shared__ int sr[2][NC][8];
    const unsigned g = blockIdx.x, s = blockIdx.y;
    const unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const unsigned c0 = tid * 8, col0 = g * NC;
    uint2 uq[NC];
#pragma unroll
    for (int q = 0; q < NC; ++q)
        uq[q] = col0 + q < (unsigned)C
            ? *reinterpret_cast<const uint2*>(qd + (size_t)(col0 + q) * 8192 + s * 2048 + c0)
            : make_uint2(0u, 0u);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const uint2 x = *reinterpret_cast<const uint2*>(xq + (size_t)t * 8192 + s * 2048 + c0);
        int dq[NC];
#pragma unroll
        for (int q = 0; q < NC; ++q)
            dq[q] = __dp4a((int)uq[q].y, (int)x.y, __dp4a((int)uq[q].x, (int)x.x, 0));
#pragma unroll
        for (int m = 16; m; m >>= 1)
#pragma unroll
            for (int q = 0; q < NC; ++q) dq[q] += __shfl_xor_sync(0xffffffffu, dq[q], m);
        if (lane == 0) {
#pragma unroll
            for (int q = 0; q < NC; ++q) sr[t & 1][q][wp] = dq[q];
        }
        __syncthreads();
        if (tid < NC && col0 + tid < (unsigned)C) {
            int a = 0;
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2) a += sr[t & 1][tid][w2];
            acc[((size_t)t * 4 + s) * COLP + col0 + tid] = a;
        }
    }
}

// acc [T][4][272], ex [T][4], sd fp32 [>= C]; aq int16 [T][256], ea [T]; zi [T][4] (C > 256).
extern "C" __global__ void __launch_bounds__(256)
sk81_a16(const int* __restrict__ acc, const float* __restrict__ ex, const float* __restrict__ sd,
         const int8_t* __restrict__ sg_u, short* __restrict__ aq, float* __restrict__ ea,
         __nv_bfloat16* __restrict__ zi, int C)
{
    __shared__ unsigned sem[8];
    __shared__ int buf[256];
    const unsigned t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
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

// qu int8 [8192, 256], su [8192], aq [T][256], ea [T], xn [T, 8192]; ent [T, 2048].
extern "C" __global__ void __launch_bounds__(256)
sk81_up(const int8_t* __restrict__ qu, const float* __restrict__ su, const short* __restrict__ aq,
        const float* __restrict__ ea, const __nv_bfloat16* __restrict__ xn,
        __nv_bfloat16* __restrict__ ent, int T)
{
    __shared__ __align__(16) int8_t wq[2][4][8][256];
    __shared__ __align__(16) float ssu[2][4][8];
    __shared__ float lg[2][4][8];
    const unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const unsigned u = wp >> 2, sB = wp & 3, c0B = (blockIdx.x * 2 + u) * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned q = lane + 32 * i, j = q >> 4, off = (q & 15) * 16;
        cp16(&wq[u][sB][j][off], qu + (size_t)(sB * 2048 + c0B + j) * 256 + off);
    }
    if (lane < 2) cp16(&ssu[u][sB][4 * lane], su + sB * 2048 + c0B + 4 * lane);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
    const unsigned th = tid & 127;
    const unsigned te = th >> 3, je = th & 7;
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int4 A = __ldcg(reinterpret_cast<const int4*>(aq + t * 256 + lane * 8));
        const float eat = __ldcg(ea + t);
        float x[4];
        if (te < 1) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                x[q] = __bfloat162float(__ldcg(xn + (size_t)t * 8192 + q * 2048 + c0B + je));
        }
        float gs = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const uint2 uq = *reinterpret_cast<const uint2*>(&wq[u][sB][j][lane * 8]);
            int a = __dp2a_lo(A.x, (int)uq.x, 0);
            a = __dp2a_hi(A.y, (int)uq.x, a);
            a = __dp2a_lo(A.z, (int)uq.y, a);
            a = __dp2a_hi(A.w, (int)uq.y, a);
#pragma unroll
            for (int m = 16; m; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            gs = lane == j ? __fmul_rn(__fmul_rn(__int2float_rn(a), eat), ssu[u][sB][j]) : gs;
        }
        if (lane < 8) lg[u][sB][lane] = gs;
        __syncthreads();
        if (th < 32) {
            float* pl = &lg[u][(th / 8) % 4][th % 8];
            *pl = rec_det(__fadd_rn(1.f, exp_det(-*pl)));
        }
        __syncthreads();
        if (te < 1) {
            float m = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) m = __fmaf_rn(lg[u][q][je], x[q], m);
            ent[(size_t)t * 2048 + c0B + je] = __float2bfloat16_rn(__fmul_rn(m, 0.25f));
        }
        __syncthreads();
    }
}
