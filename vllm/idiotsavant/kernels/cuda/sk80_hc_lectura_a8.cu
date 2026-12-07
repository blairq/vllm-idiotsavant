// SK-80: la lectura de la HC de Qwen4 con ENTRADA ENTERA (receta w8a8h16 del estudio HC int8:
// xn rotada en int8 con una escala por token y stream, a rotada en int16 por token, pesos int8 por
// fila rotados como w8fh) en UN lanzamiento, para 1 fila de token (el decode). Copia de SK-55
// (sk55_hc_lectura_i8.cu, que queda como esta): la misma grilla persistente, la misma barrera con
// tope y error pegajoso, el mismo camino sin barrera; cambia la cuenta. Especificacion bit a bit:
// tools/idiotsavant/qwen4_looped/sk80_emu.py.
//
// Grilla de NB = 128 bloques de 256 hilos, todos residentes (2 por SM, __launch_bounds__(256, 2)).
//   A. Bloques 0..103, unidad (g, s) = (b % 26, b / 26): la norma del stream s (flotante, la de
//      SK-55: ho y xn bit a bit), xn_s -> int8 con la cuenta entera de SK-42bf (punto fijo
//      relativo al mayor exponente, Hadamard 2048 entera con los signos del stream, int8 al mas
//      cercano sin division) y la GEMV de las columnas 10g..10g+9 con dp4a (int8 x int8, int32).
//      Escribe los acumuladores int32 [4][272] y la escala del stream (el bloque g = 0).
//   barrera de SK-55.
//   B. Cada bloque: up y escalas a shared por cp.async (como SK-55); el hilo k arma z[k] (4
//      conversiones int32 -> fp32 por la escala del stream, en orden) y a[k] = silu(z / 4); a ->
//      int16 entera (punto fijo de la mantisa de 24 bits relativo al mayor exponente del bloque,
//      Hadamard 256 entera: 5 etapas por shfl y 3 entre warps, int16 al mas cercano en 15 pasos
//      de comparar y restar); los warps 4u..4u+3 hacen 8 filas de up cada uno con dp2a (int16 x
//      int8, int32), lg = (f(acc) * ea) * su, compuerta y promedio de streams (flotante).
// Signos: por xor entero del bit de signo (sin selp de flotantes). Con rep = 1, h es UNA fila
// [2048] para los 4 streams (el repeat de la primera lectura del modelo, adentro).
//
// Punto flotante del contrato: la norma (rsqrt determinista, la de SK-55), la escala de cada
// stream, z (4 conversiones y productos, 3 sumas, * sd, bf16), silu y sigmoide (exp y reciproco
// deterministas de SK-55), la escala de a, lg (conversion y dos productos) y el promedio de
// streams. Ninguna conversion int8/int16 -> fp32 en los productos de las GEMV.
//
// PTX-FP sk80_hc_lectura_a8: aritmetica=263 conversion=73 movimiento=106
// SASS-FP sk80_hc_lectura_a8: aritmetica=249 conversion=73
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

#define NB 128
#define NG 26          // grupos de 10 columnas de down (260 o 256 columnas)
#define NC 10
#define COLP 272       // paso por stream de los acumuladores
#define C16 0x1.0002p-19f  // fp32(1 / (16 * 32767))

#ifndef TOPE80_NS
#define TOPE80_NS 2000000ull
#endif
#ifndef META80
#define META80 0
#endif
// Medida (solo la prueba de kernel; el servido va sin defines): ABL80 = 1 solo la barrera,
// 2 la grilla vacia, 3 fase A + barrera, 4 barrera + fase B, 5 todo menos la cuenta entera de
// xn (SK-42bf), 6 todo menos la de a (int16). Con ABL80 != 0 el resultado no vale.
#ifndef ABL80
#define ABL80 0
#endif

__device__ __forceinline__ unsigned long long reloj_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// z[k] en fp32 (valor bf16) de los acumuladores de los 4 streams y sus escalas; cg: de la L2.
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

// Una unidad de la fase A (stream s, columnas 10g..10g+9): norma, int8 rotado y GEMV; escribe
// dst[s * COLP + columna] (int32) y, si g == 0, dex[s]; con escribe, tambien ho y xn del stream.
__device__ __forceinline__ void unidad_a(
    unsigned s, unsigned g, bool escribe, int* dst, float* dex,
    const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ ho,
    __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ iny, const __nv_bfloat16* __restrict__ w,
    const int8_t* __restrict__ qd, const int8_t* __restrict__ sg_d, int pendiente, int C,
    float eps, int rep, float* sm, int (*sr)[8], int* buf, unsigned* sem)
{
    const unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const unsigned c0 = tid * 8, col0 = g * NC;
    uint2 uq[NC];
#pragma unroll
    for (int q = 0; q < NC; ++q)
        uq[q] = col0 + q < (unsigned)C
            ? *reinterpret_cast<const uint2*>(qd + (size_t)(col0 + q) * 8192 + s * 2048 + c0)
            : make_uint2(0u, 0u);
    const uint2 usg = *reinterpret_cast<const uint2*>(sg_d + s * 2048 + c0);
    const unsigned sgw[2] = {usg.x, usg.y};
    const uint4 uw = *reinterpret_cast<const uint4*>(w + s * 2048 + c0);
    const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
    const unsigned fila = s * 2048 + c0;
    const uint4 uy = *reinterpret_cast<const uint4*>(y + (pendiente ? c0 : 0u));
    const __nv_bfloat16* hy = reinterpret_cast<const __nv_bfloat16*>(&uy);
    const uint4 uh = *reinterpret_cast<const uint4*>(h + (rep ? c0 : fila));
    const __nv_bfloat16* hh = reinterpret_cast<const __nv_bfloat16*>(&uh);
    const float qi = __fmul_rn(__bfloat162float(iny[pendiente ? s : 0u]), 0.25f);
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
    if (escribe) *reinterpret_cast<uint4*>(ho + fila) = un;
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
    if (escribe) *reinterpret_cast<uint4*>(xn + fila) = ux;

#if ABL80 == 5
    unsigned pk[2] = {ux.x ^ ux.y, ux.z ^ ux.w};
#else
    // xn_s -> int8: la cuenta entera de SK-42bf (pasos 1-6)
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
    __syncthreads();  // buf lo uso la unidad anterior (camino sin barrera)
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
    if (g == 0 && tid == 0) {
        const float p = __int_as_float((int)(E - 18u) << 23);
        dex[s] = __fmul_rn(__fmul_rn((float)umax, 0x1.6ce3aep-13f), p);
    }
#endif

    // GEMV de down/inject: dp4a, int32
    int dq[NC];
#pragma unroll
    for (int q = 0; q < NC; ++q) dq[q] = __dp4a((int)uq[q].y, (int)pk[1], __dp4a((int)uq[q].x, (int)pk[0], 0));
#pragma unroll
    for (int m = 16; m; m >>= 1)
#pragma unroll
        for (int q = 0; q < NC; ++q) dq[q] += __shfl_xor_sync(0xffffffffu, dq[q], m);
    if (lane == 0) {
#pragma unroll
        for (int q = 0; q < NC; ++q) sr[q][wp] = dq[q];
    }
    __syncthreads();
    if (tid < NC && col0 + tid < (unsigned)C) {
        int a = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) a += sr[tid][w2];
        dst[s * COLP + col0 + tid] = a;
    }
}

__device__ __noinline__ void todo_a(
    int* ps, float* exs, const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ ho,
    __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ iny, const __nv_bfloat16* __restrict__ w,
    const int8_t* __restrict__ qd, const int8_t* __restrict__ sg_d, int pendiente, int C,
    float eps, int rep, float* sm, int (*sr)[8], int* buf, unsigned* sem)
{
#pragma unroll 1
    for (unsigned k = 0; k < 4 * NG; ++k) {
        unidad_a(k / NG, k % NG, k % NG == 0, ps, exs, h, ho, xn, y, iny, w, qd, sg_d, pendiente,
                 C, eps, rep, sm, sr, buf, sem);
        __syncthreads();
    }
}

// Una fila. h [8192] (o [2048] con rep), ho, xn [8192]; y [2048] e iny [4] (o la fila de ceros con
// pendiente = 0); w [8192]; qd int8 [>= C, 8192]; sg_d int8 [8192]; p: int32 [4 * 272] y fp32 [4]
// a continuacion (trabajo); sd fp32 [>= C]; qu int8 [8192, 256]; su fp32 [8192]; sg_u int8 [256];
// ent [2048]; zi [4] (si C > 256); ctr: contador de 64 bits (nunca se reinicia); err: bit 0 tope;
// aviso: palabra en memoria fijada del host (UVA) que el bloque que llega al tope pone en 1, para
// que el proceso lo vea sin sincronizar tambien dentro de los grafos.
extern "C" __global__ void __launch_bounds__(256, 2)
sk80_hc_lectura_a8(const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ ho,
                   __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ y,
                   const __nv_bfloat16* __restrict__ iny, const __nv_bfloat16* __restrict__ w,
                   const int8_t* __restrict__ qd, const int8_t* __restrict__ sg_d,
                   int* __restrict__ p, const float* __restrict__ sd,
                   const int8_t* __restrict__ qu, const float* __restrict__ su,
                   const int8_t* __restrict__ sg_u, __nv_bfloat16* __restrict__ ent,
                   __nv_bfloat16* __restrict__ zi, unsigned long long* ctr, unsigned* err,
                   unsigned* aviso,
                   int pendiente, int C, float eps, int rep)
{
    __shared__ float sm[8];
    __shared__ int sr[NC][8];
    __shared__ unsigned sem[8];
    __shared__ int buf[2048];
    __shared__ __align__(16) int8_t wq[2][4][8][256];
    __shared__ __align__(16) float ssd[256];
    __shared__ __align__(16) float ssu[2][4][8];
    __shared__ __align__(16) short as16[256];
    __shared__ float lg[2][4][8];
    __shared__ __align__(16) int ps[4 * COLP];
    __shared__ float exs[4];
    __shared__ unsigned sc;
    const unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const unsigned u = wp >> 2, sB = wp & 3, c0B = (blockIdx.x * 2 + u) * 8;
    float* pex = reinterpret_cast<float*>(p + 4 * COLP);
    bool caido = false;

    // A
#if ABL80 == 0 || ABL80 == 3 || ABL80 >= 5
    if (blockIdx.x < 4 * NG)
        unidad_a(blockIdx.x / NG, blockIdx.x % NG, blockIdx.x % NG == 0, p, pex, h, ho, xn, y, iny,
                 w, qd, sg_d, pendiente, C, eps, rep, sm, sr, buf, sem);
#endif

#if ABL80 != 2
    // barrera de grilla con tope (la de SK-55)
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned long long ticket = atomicAdd(ctr, 1ull);
        const unsigned long long meta = (ticket / NB + 1) * NB + META80;
        sc = *(volatile unsigned*)err & 1u;
        if (!sc) {
            const unsigned long long t0 = reloj_ns();
            while (*(volatile unsigned long long*)ctr < meta) {
                if (reloj_ns() - t0 > TOPE80_NS) {
                    atomicOr(err, 1u);
                    *(volatile unsigned*)aviso = 1u;
                    sc = 1u;
                    break;
                }
            }
        }
        __threadfence();
    }
    __syncthreads();
    caido = sc != 0;
    if (caido) todo_a(ps, exs, h, ho, xn, y, iny, w, qd, sg_d, pendiente, C, eps, rep, sm, sr, buf, sem);
#endif
#if ABL80 == 0 || ABL80 == 4 || ABL80 >= 5

    // B. pesos de up y escalas a shared
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned q = lane + 32 * i, j = q >> 4, off = (q & 15) * 16;
        cp16(&wq[u][sB][j][off], qu + (size_t)(sB * 2048 + c0B + j) * 256 + off);
    }
    if (lane < 2) cp16(&ssu[u][sB][4 * lane], su + sB * 2048 + c0B + 4 * lane);
    if (tid < 64) cp16(&ssd[4 * tid], sd + 4 * tid);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();

    // z, a = silu(z / 4) del hilo (k = tid)
    const float zk = caido ? z_de<false>(ps, exs, tid, ssd[tid]) : z_de<true>(p, pex, tid, ssd[tid]);
    const float vv = __fmul_rn(zk, 0.25f);
    const float a = __fmul_rn(vv, rec_det(__fadd_rn(1.f, exp_det(-vv))));
#if ABL80 == 6
    as16[tid] = (short)__float_as_int(a);
    const float ea = 1.f;
#else
    // a -> int16 rotada: punto fijo relativo al mayor exponente del bloque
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
    {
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
        as16[tid] = (short)((qq ^ (0u - neg)) + neg);
    }
    const float ea = __fmul_rn(__fmul_rn((float)umax, C16), __int_as_float((int)(Ea - 21u) << 23));
#endif
    if (blockIdx.x == 0 && tid < 4 && C > 256)
        zi[tid] = __float2bfloat16_rn(caido ? z_de<false>(ps, exs, 256 + tid, sd[256 + tid])
                                            : z_de<true>(p, pex, 256 + tid, sd[256 + tid]));
    __syncthreads();

    // GEMV de up: dp2a (dos int16 de a por dos int8 de up), int32
    const unsigned th = tid & 127;
    const unsigned te = th >> 3, je = th & 7;
    float x[4];
    if (te < 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) x[q] = __bfloat162float(__ldcg(xn + q * 2048 + c0B + je));
    }
    const int4 A = *reinterpret_cast<const int4*>(&as16[lane * 8]);
    float gs = 0.f;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const uint2 uq = *reinterpret_cast<const uint2*>(&wq[u][sB][j][lane * 8]);
        int acc = __dp2a_lo(A.x, (int)uq.x, 0);
        acc = __dp2a_hi(A.y, (int)uq.x, acc);
        acc = __dp2a_lo(A.z, (int)uq.y, acc);
        acc = __dp2a_hi(A.w, (int)uq.y, acc);
#pragma unroll
        for (int m = 16; m; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        gs = lane == j ? __fmul_rn(__fmul_rn(__int2float_rn(acc), ea), ssu[u][sB][j]) : gs;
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
        ent[c0B + je] = __float2bfloat16_rn(__fmul_rn(m, 0.25f));
    }
#endif  // B
}
