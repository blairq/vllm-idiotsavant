// SK-55: la lectura entera de la HC de Qwen4 con pesos int8 (variante w8fh de G-HC) en UN lanzamiento,
// para 1 fila de token (el decode). Une SK-53 (norma + rotacion de xn + GEMV down/inject) y SK-54
// (suma de parciales + SiLU + rotacion de a + GEMV de up + compuerta y promedio), que quedan como
// estan, con una barrera de grilla entre las dos fases. Mismas cuentas, en el mismo orden y con el
// mismo reparto por hilo que SK-53 y SK-54: bit a bit igual a sk53_emu.py.
//
// Grilla persistente de NB = 128 bloques de 256 hilos, todos residentes a la vez (2 por SM con
// __launch_bounds__(256, 2): 164 lugares en las 82 SM de la 3090; el lanzador lo comprueba con la
// API de ocupacion antes del primer uso y si no entra no lanza).
//   A. Bloques 0..103: la unidad (g, s) = (b % 26, b / 26) de SK-53 (pesos down en registros).
//      Los bloques 104..127 no tienen trabajo en A.
//   barrera: __syncthreads, __threadfence, atomicAdd de 64 bits sobre un contador que no se
//      reinicia (meta = (ticket / NB + 1) * NB, sirve igual dentro de un grafo CUDA), espera con
//      lecturas volatiles seguidas y TOPE de vueltas: si se pasa, marca err (bit 0) y sigue
//      (resultado invalido, nunca un cuelgue). Despues __threadfence.
//   B. Cada bloque pide por cp.async a shared sus pesos de up (2 unidades de SK-54: 8 filas por
//      warp, 16 KB) y las escalas; arma las 256 z una vez (hilo k = columna k, parciales con
//      ld.cg, de la L2) en shared; los warps 4u..4u+3 hacen la unidad 2b + u de SK-54 (8 canales
//      de los 4 streams).
// Restriccion: dos lecturas no pueden correr a la vez sobre el mismo contador (una por placa, en el
// stream del modelo).
// FORMA-Q4: tp=* filas=1 entrada=bf16 estado=-
// Contrato de punto flotante, el que tiene hoy (declarado despues, sin cambiar el codigo):
// PTX-FP sk55_hc_lectura_i8: aritmetica=1221 conversion=284 comparacion=42 movimiento=221
// SASS-FP sk55_hc_lectura_i8: aritmetica=1193 conversion=284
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
#define COLP 272       // paso por stream de los parciales
#define INV2048 0.02209708691207961f

// Medida y prueba (solo los tests; el kernel servido va sin defines): PREF55 = 1 pide los
// pesos de la fase B al entrar (en vuelo durante la fase A; medido: no gana, compite con las
// lecturas de la fase A); ABL55 = 1 deja solo la barrera (sin trabajo), 2 ni la barrera, 3 fase
// A + barrera (sin B), 4 barrera + fase B (sin A); SUENO55 = 1 espera con __nanosleep(32)
// entre lecturas (medido: mas lento que leer seguido); TOPE55_NS cambia el tope de espera
// (ns) y META55 suma a la meta de la barrera (con META55 = 1 nunca se llega: fuerza el error y
// el camino sin barrera).
#ifndef TOPE55_NS
#define TOPE55_NS 2000000ull   // 2 ms de espera en la barrera antes de darla por caida
#endif
#ifndef SUENO55
#define SUENO55 0
#endif
#ifndef META55
#define META55 0
#endif
#ifndef PREF55
#define PREF55 0
#endif
#ifndef ABL55
#define ABL55 0
#endif

__device__ __forceinline__ float z_ps(const float* ps, unsigned k, float sdk) {
    const float* q = ps + k;
    const float zc = __fadd_rn(__fadd_rn(__fadd_rn(q[0], q[COLP]), q[2 * COLP]), q[3 * COLP]);
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(zc, sdk), INV2048)));
}

__device__ __forceinline__ unsigned long long reloj_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ float z_de(const float* __restrict__ p, unsigned k, float sdk) {
    const float* q = p + k;
    const float zc = __fadd_rn(__fadd_rn(__fadd_rn(__ldcg(q), __ldcg(q + COLP)),
                                         __ldcg(q + 2 * COLP)), __ldcg(q + 3 * COLP));
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(zc, sdk), INV2048)));
}

// Una unidad de SK-53 (stream s, columnas 10g..10g+9): norma, rotacion, GEMV y los parciales a
// dst[s * COLP + columna] (global o shared); con escribe, tambien ho y xn del stream.
__device__ __forceinline__ void unidad_a(
    unsigned s, unsigned g, bool escribe, float* dst, const __nv_bfloat16* __restrict__ h,
    __nv_bfloat16* __restrict__ ho, __nv_bfloat16* __restrict__ xn,
    const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ iny,
    const __nv_bfloat16* __restrict__ w, const int8_t* __restrict__ qd,
    const int8_t* __restrict__ sg_d, int pendiente, int C, float eps, float* sm,
    float (*sr)[8], float* buf)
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
    const int8_t* hsg = reinterpret_cast<const int8_t*>(&usg);
    const uint4 uw = *reinterpret_cast<const uint4*>(w + s * 2048 + c0);
    const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
    const unsigned fila = s * 2048 + c0;
    const uint4 uy = *reinterpret_cast<const uint4*>(y + (pendiente ? c0 : 0u));
    const __nv_bfloat16* hy = reinterpret_cast<const __nv_bfloat16*>(&uy);
    const uint4 uh = *reinterpret_cast<const uint4*>(h + fila);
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
    float uu[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float tt = __fmul_rn(v[j], rs);
        hx[j] = __float2bfloat16_rn(__fmaf_rn(tt, __bfloat162float(hw[j]), tt));
        const float x = __bfloat162float(hx[j]);
        uu[j] = hsg[j] < 0 ? -x : x;
    }
    if (escribe) *reinterpret_cast<uint4*>(xn + fila) = ux;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if ((j & d) == 0) {
                const float a = uu[j], b = uu[j + d];
                uu[j] = __fadd_rn(a, b);
                uu[j + d] = __fsub_rn(a, b);
            }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, uu[j], m);
            uu[j] = (lane & m) ? __fsub_rn(o, uu[j]) : __fadd_rn(uu[j], o);
        }
#pragma unroll
    for (int j = 0; j < 8; ++j) buf[c0 + j] = uu[j];
    __syncthreads();
    float e[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) e[m] = buf[tid + 256 * m];
#pragma unroll
    for (int d = 1; d < 8; d <<= 1)
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if ((m & d) == 0) {
                const float a = e[m], b = e[m + d];
                e[m] = __fadd_rn(a, b);
                e[m + d] = __fsub_rn(a, b);
            }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < 8; ++m) buf[tid + 256 * m] = e[m];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) uu[j] = buf[c0 + j];
    float dq[NC];
#pragma unroll
    for (int q = 0; q < NC; ++q) {
        const int8_t* hq = reinterpret_cast<const int8_t*>(&uq[q]);
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc = __fmaf_rn((float)hq[j], uu[j], acc);
        dq[q] = acc;
    }
#pragma unroll
    for (int m = 16; m; m >>= 1)
#pragma unroll
        for (int q = 0; q < NC; ++q) dq[q] = __fadd_rn(dq[q], __shfl_xor_sync(0xffffffffu, dq[q], m));
    if (lane == 0) {
#pragma unroll
        for (int q = 0; q < NC; ++q) sr[q][wp] = dq[q];
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NC; ++q) dq[q] = sr[q][lane & 7];
#pragma unroll
    for (int m = 4; m; m >>= 1)
#pragma unroll
        for (int q = 0; q < NC; ++q) dq[q] = __fadd_rn(dq[q], __shfl_xor_sync(0xffffffffu, dq[q], m));
    float dz = dq[0];
#pragma unroll
    for (int q = 1; q < NC; ++q) dz = tid == (unsigned)q ? dq[q] : dz;
    if (tid < NC && col0 + tid < (unsigned)C) dst[s * COLP + col0 + tid] = dz;
}

// Sin barrera: el bloque arma solo todos los parciales (las 104 unidades) en shared. Camino
// lento pero correcto, para cuando la barrera no se cumple (bloques que no entran a la vez).
__device__ __noinline__ void todo_a(
    float* ps, const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ ho,
    __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ iny, const __nv_bfloat16* __restrict__ w,
    const int8_t* __restrict__ qd, const int8_t* __restrict__ sg_d, int pendiente, int C,
    float eps, float* sm, float (*sr)[8], float* buf)
{
#pragma unroll 1
    for (unsigned k = 0; k < 4 * NG; ++k) {
        unidad_a(k / NG, k % NG, k % NG == 0, ps, h, ho, xn, y, iny, w, qd, sg_d, pendiente,
                 C, eps, sm, sr, buf);
        __syncthreads();
    }
}

// Una fila. h, ho, xn [8192]; y [2048] e iny [4] (o la fila de ceros con pendiente = 0); w [8192];
// qd int8 [>= C, 8192]; sg_d int8 [8192]; p fp32 [4, 272] (trabajo); sd fp32 [>= C]; qu int8
// [8192, 256]; su fp32 [8192]; sg_u int8 [256]; ent [2048]; zi [4] (si C > 256); ctr: contador de
// 64 bits de la placa (nunca se reinicia); err: palabra de error (bit 0: tope de la barrera).
extern "C" __global__ void __launch_bounds__(256, 2)
sk55_hc_lectura_i8(const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ ho,
                   __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ y,
                   const __nv_bfloat16* __restrict__ iny, const __nv_bfloat16* __restrict__ w,
                   const int8_t* __restrict__ qd, const int8_t* __restrict__ sg_d,
                   float* __restrict__ p, const float* __restrict__ sd,
                   const int8_t* __restrict__ qu, const float* __restrict__ su,
                   const int8_t* __restrict__ sg_u, __nv_bfloat16* __restrict__ ent,
                   __nv_bfloat16* __restrict__ zi, unsigned long long* ctr, unsigned* err,
                   int pendiente, int C, float eps)
{
    __shared__ float sm[8];
    __shared__ float sr[NC][8];
    __shared__ float buf[2048];
    __shared__ __align__(16) int8_t wq[2][4][8][256];
    __shared__ __align__(16) float ssd[256];
    __shared__ __align__(16) float zs[256];
    __shared__ __align__(16) float ssu[2][4][8];
    __shared__ float lg[2][4][8];
    __shared__ __align__(16) float ps[4 * COLP];
    __shared__ unsigned sc;
    const unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const unsigned u = wp >> 2, sB = wp & 3, c0B = (blockIdx.x * 2 + u) * 8;
    bool caido = false;

#if ABL55 == 0 || ABL55 >= 3
    // 0. pesos de la fase B (y escalas) a shared, en vuelo durante la fase A
    auto pedir_b = [&]() {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned q = lane + 32 * i, j = q >> 4, off = (q & 15) * 16;
            cp16(&wq[u][sB][j][off], qu + (size_t)(sB * 2048 + c0B + j) * 256 + off);
        }
        if (lane < 2) cp16(&ssu[u][sB][4 * lane], su + sB * 2048 + c0B + 4 * lane);
        if (tid < 64) cp16(&ssd[4 * tid], sd + 4 * tid);
        asm volatile("cp.async.commit_group;\n" ::);
    };
#if PREF55
    pedir_b();
#endif

    // A. unidad de SK-53
    if (ABL55 != 4 && blockIdx.x < 4 * NG)
        unidad_a(blockIdx.x / NG, blockIdx.x % NG, blockIdx.x % NG == 0, p, h, ho, xn, y, iny, w,
                 qd, sg_d, pendiente, C, eps, sm, sr, buf);
#endif  // ABL55 == 0 || ABL55 >= 3

#if ABL55 != 2
    // barrera de grilla, con tope de tiempo (reloj global, ns). Todos los bloques suman al
    // contador (tambien los que ya vienen caidos: el contador queda multiplo de NB).
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned long long ticket = atomicAdd(ctr, 1ull);
        const unsigned long long meta = (ticket / NB + 1) * NB + META55;
        // Error de un lanzamiento anterior (bit 0, pegajoso): no se espera; el bloque arma
        // solo todos los parciales (lento, correcto) hasta que el proceso deje SK-55.
        sc = *(volatile unsigned*)err & 1u;
        if (!sc) {
            const unsigned long long t0 = reloj_ns();
            while (*(volatile unsigned long long*)ctr < meta) {
                if (reloj_ns() - t0 > TOPE55_NS) {
                    atomicOr(err, 1u);
                    sc = 1u;
                    break;
                }
#if SUENO55
                __nanosleep(32);
#endif
            }
        }
        __threadfence();
    }
    __syncthreads();
    caido = sc != 0;
#endif
#if ABL55 == 0
    if (caido) todo_a(ps, h, ho, xn, y, iny, w, qd, sg_d, pendiente, C, eps, sm, sr, buf);
#endif

#if ABL55 == 0 || ABL55 == 4
#if !PREF55
    pedir_b();
#endif
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();  // ssd y wq los copiaron otros hilos
    // z de las 256 columnas una vez por bloque (hilo k = columna k), a shared: los 1024
    // warps leyendo los mismos 4 KB de parciales de la L2 sin pasar por la L1 eran el cuello
    zs[tid] = caido ? z_ps(ps, tid, ssd[tid]) : z_de(p, tid, ssd[tid]);
    __syncthreads();

    // B. unidad 2b + u de SK-54, warp sB = stream
    const unsigned th = tid & 127;
    const unsigned te = th >> 3, je = th & 7;
    float x[4];
    if (te < 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) x[q] = __bfloat162float(__ldcg(xn + q * 2048 + c0B + je));
    }
    const uint2 usg = *reinterpret_cast<const uint2*>(sg_u + lane * 8);
    const int8_t* hsg = reinterpret_cast<const int8_t*>(&usg);
    float b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float vv = __fmul_rn(zs[lane * 8 + i], 0.25f);
        const float a = __fmul_rn(vv, rec_det(__fadd_rn(1.f, exp_det(-vv))));
        b[i] = hsg[i] < 0 ? -a : a;
    }
#pragma unroll
    for (int d = 1; d < 8; d <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if ((i & d) == 0) {
                const float a0 = b[i], a1 = b[i + d];
                b[i] = __fadd_rn(a0, a1);
                b[i + d] = __fsub_rn(a0, a1);
            }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, b[i], m);
            b[i] = (lane & m) ? __fsub_rn(o, b[i]) : __fadd_rn(b[i], o);
        }
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = __fmul_rn(b[i], 0.0625f);
    float gs = 0.f;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const uint2 uq = *reinterpret_cast<const uint2*>(&wq[u][sB][j][lane * 8]);
        const int8_t* hq = reinterpret_cast<const int8_t*>(&uq);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc = __fmaf_rn((float)hq[i], b[i], acc);
#pragma unroll
        for (int m = 16; m; m >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, m));
        gs = lane == j ? __fmul_rn(acc, ssu[u][sB][j]) : gs;
    }
    if (lane < 8) lg[u][sB][lane] = gs;
    if (blockIdx.x == 0 && wp == 0 && lane < 4 && C > 256)
        zi[lane] = __float2bfloat16_rn(caido ? z_ps(ps, 256 + lane, sd[256 + lane])
                                             : z_de(p, 256 + lane, sd[256 + lane]));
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
#endif
}
