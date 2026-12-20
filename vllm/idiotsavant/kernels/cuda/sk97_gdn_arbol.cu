// SPDX-License-Identifier: Apache-2.0
//
// FORMA sk97_gdn_arbol: tp=2 dtype=bf16 filas=1-8 estado=fp32 conv=bf16 cabezas_k=8 cabezas_v=16
//
// SK-97: copia de sk71_gdn_verif (SK-71) para el arbol reducido del borrador del Qwen4
// (VLLM_Q4_ARBOL, desactivada por defecto): el mismo cuerpo, con el host pasando padre y camino
// por fila del lote (vllm/idiotsavant/arbol_q4.py). Sin la opcion el engine no la carga ni la
// llama y la cadena sigue por SK-71. Lo que sigue es la descripcion de SK-71, que vale igual.
//
// SK-71: el GDN de Qwen4 con 1 a 8 filas por pedido (T = 1 es el decode de siempre; T = K + 1 es
// la verificacion de K borradores de DFlash2), TP=2 (8 cabezas K y 16 V de 128 x 128 por placa), en
// UN lanzamiento: conv causal de 4 con SiLU y su estado, l2 de q y k, g y beta, rollback por cinta,
// recurrencia delta con estado fp32 y norma RMS con compuerta sigmoide. La especificacion es
// tools/idiotsavant/qwen4/sk71_emu.py (la cuenta de cada fila es la de sk70; con T = 1 da los
// bits de sk70_gdn_decode1).
//
// Filas de un pedido y padres: el pedido n tiene las filas cu[n] .. cu[n+1]-1 (T <= 8). padre[t] es
// la fila local de la que cuelga t (padre[0] = -1). padre = NULL es la cadena (padre[t] = t - 1): la
// etapa 1, la lista lineal. Con arbol (etapa 2) cada fila toma la ventana de conv y el estado de su
// padre: la ventana se arma con los x de hasta 3 ancestros; el estado, si el padre no es la fila
// anterior, se rehace desde el de la raiz por el camino (mismas cuentas, mismos bits).
//
// Rollback (lo que PN122 hace con su cinta, con otro formato de fila): el estado guardado es el de
// DESPUES de la fila 0 del paso anterior; el pedido reproduce nacc[n] - 1 filas de la cinta (las del
// camino aceptado: camino[n][j], o j + 1 en cadena) y guarda otra vez el estado tras su fila 0 y la
// cinta de sus filas 1..T-1. Fila de cinta, fp32: k~ [8][128] | v [16][128] | e = exp(g) [16] |
// beta [16]; con e ya calculado, rehacer una fila son las mismas cuentas que procesarla.
// Estado de la conv: L = T + 2 columnas por canal. La ventana de la raiz son las 3 ultimas de
// [col 0, col 1, col 2, col 2 + c para cada c del camino]; despues quedan [ventana 1, ventana 2,
// x de las T filas].
//
// Grilla (8, 8, N): bloque = (cabeza K h, tajada s de 16 filas de v, pedido n), 256 hilos. Como en
// sk70: la conv de q y k la hacen los 8 bloques de h, la de v solo el dueno de las filas; el ULTIMO
// bloque de (n, h) en llegar (contador atomico que el mismo vuelve a cero) escribe el estado de la
// conv de q y k, las partes de la cinta que leen todos (k~, e, beta) y hace la norma de las T filas
// de las dos cabezas V. Asi ningun bloque pisa lo que otro todavia tiene que leer.
//
// Formas (elementos):
//   qkvz, ba, sq, cw, cs (cs_seq, cs_dim, cs_tok), st (st_seq), nega, dtb, nw: como en sk70, por fila
//   cu     int32 [N + 1]; sidx int32, el del pedido n en sidx[n sidx_paso] (la columna 0 de
//          spec_state_indices_tensor sin copiarla); <= 0: relleno, salida cero y no escribe nada
//   nacc   int32 [N] (>= 1); camino int32 [N][8] o NULL; padre int32 [N][8] o NULL
//   slots  int32 [N]; cinta fp32 con cin_slot elementos por slot y FILA por fila
//   o32    fp32 [filas][16][128]; cnt uint32 [N][8] (nace y queda en cero); y bf16 [filas][16][128]
//   q8     NULL o int8 [filas][2048] y esc8 fp32 [filas]: la entrada de out_proj W4A8 (VLLM_Q4_A8),
//          con signos int32 [2048] y gscale fp32 [1] de out_proj; cnt2 uint32 [N] (nace y queda en
//          cero). El ultimo de los 8 bloques de la norma del pedido rota sus T filas (paso [5]).
//
// Punto flotante del contrato: el de sk70 por fila (conv y SiLU, l2, softplus, exp, sigmoide,
// recurrencia, norma), con la recurrencia escrita una sola vez (regla) para el rollback, las filas
// y el rehacer del arbol. Conversiones: las de exp_det y la de la escala de [5] (umax a fp32, con sus
// tres productos: el contrato de SK-42bf). Nada aproximado ni division. Las
// cuentas son del texto del PTX (regla aparece 3 veces inline, conv_silu 2): el doble que sk70 no es
// mas punto flotante por fila.
// Recursos (ptxas, sm_86): 120 registros, sin derrame, 25.828 B de shared (con [5]; 94 y 17.572 sin).
//
// PTX-FP sk97_gdn_arbol: aritmetica=657 conversion=13 movimiento=197
// SASS-FP sk97_gdn_arbol: aritmetica=694 conversion=13

#define NV 16                   // cabezas V por placa
#define KD 128
#define VD 128
#define NS 8                    // tajadas de filas de v por cabeza K
#define RS 16                   // filas de v por tajada y cabeza V
#define OFF_K 1024
#define OFF_V 2048
#define OFF_Z 4096
#define EPS 1e-6f               // el de l2norm y el de la norma (rms_norm_eps del modelo)
#define INV_VD 0.0078125f       // 1/128, exacto

__device__ __forceinline__ float shx(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
__device__ __forceinline__ float con_signo(float x, unsigned s) { return __uint_as_float(__float_as_uint(x) ^ s); }

// bf16 -> fp32 y fp32 -> bf16 (al par) sobre los bits; no hay NaN en estas cuentas.
__device__ __forceinline__ float bf(unsigned b) { return __uint_as_float((b & 0xffffu) << 16); }
__device__ __forceinline__ unsigned a_bf(float x) {
    const unsigned u = __float_as_uint(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float redondear_bf(float x) { return __uint_as_float(a_bf(x) << 16); }

__device__ __forceinline__ float suma_warp(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = __fadd_rn(v, shx(v, m));
    return v;
}
__device__ __forceinline__ float suma4(float a, float b, float c, float d) {
    return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
}

// Las de sk50 (exp_det y rec_det son las de sk41), sin cambios.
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
    const float nd = con_signo(d, 0x80000000u);
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(nd, y, 1.f), y);
    return y;
}
__device__ __forceinline__ float rsqrt_det(float x) {
    float y = __int_as_float(0x5F3759DF - (__float_as_int(x) >> 1));
    const float nhx = __fmul_rn(x, -0.5f);
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmul_rn(y, __fmaf_rn(__fmul_rn(nhx, y), y, 1.5f));
    return y;
}
__device__ __forceinline__ float softplus_det(float x) {
    const float u = exp_det(__uint_as_float(__float_as_uint(x) | 0x80000000u));
    const float s = __fmul_rn(u, rec_det(__fadd_rn(u, 2.f)));
    const float w = __fmul_rn(s, s);
    float p = 1.f / 15.f;
    p = __fmaf_rn(p, w, 1.f / 13.f);
    p = __fmaf_rn(p, w, 1.f / 11.f);
    p = __fmaf_rn(p, w, 1.f / 9.f);
    p = __fmaf_rn(p, w, 1.f / 7.f);
    p = __fmaf_rn(p, w, 1.f / 5.f);
    p = __fmaf_rn(p, w, 1.f / 3.f);
    p = __fmaf_rn(p, w, 1.f);
    return __fmaf_rn(__fmul_rn(s, 2.f), p, fmaxf(x, 0.f));
}
__device__ __forceinline__ float sigmoide_det(float x) {
    return rec_det(__fadd_rn(exp_det(con_signo(x, 0x80000000u)), 1.f));
}

// Conv de 4 con SiLU de un canal, redondeada a bf16 (lo que la cadena de hoy deja en memoria).
__device__ __forceinline__ float conv_silu(uint2 w, unsigned s0, unsigned s1, unsigned s2, unsigned x) {
    float acc = __fmul_rn(bf(w.x), bf(s0));
    acc = __fmaf_rn(bf(w.x >> 16), bf(s1), acc);
    acc = __fmaf_rn(bf(w.y), bf(s2), acc);
    acc = __fmaf_rn(bf(w.y >> 16), bf(x), acc);
    return redondear_bf(__fmul_rn(acc, rec_det(__fadd_rn(exp_det(con_signo(acc, 0x80000000u)), 1.f))));
}

#define TM 8                    // filas por pedido, como mucho
#define FILA (8 * KD + NV * VD + 2 * NV)
#define F_V (8 * KD)
#define F_E (8 * KD + NV * VD)
#define F_B (8 * KD + NV * VD + NV)

// Un paso de la regla delta sobre las 4 filas del warp: caida, h.k, d = (v - h.k) beta, h += d k.
__device__ __forceinline__ void regla(float4 (&hh)[4], const float4 k4, const float* v, float e, float beta) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float4 a = hh[j];
        a.x = __fmul_rn(a.x, e); a.y = __fmul_rn(a.y, e); a.z = __fmul_rn(a.z, e); a.w = __fmul_rn(a.w, e);
        const float hk = suma_warp(suma4(__fmul_rn(a.x, k4.x), __fmul_rn(a.y, k4.y),
                                         __fmul_rn(a.z, k4.z), __fmul_rn(a.w, k4.w)));
        const float d = __fmul_rn(__fadd_rn(v[j], con_signo(hk, 0x80000000u)), beta);
        a.x = __fmaf_rn(d, k4.x, a.x); a.y = __fmaf_rn(d, k4.y, a.y);
        a.z = __fmaf_rn(d, k4.z, a.z); a.w = __fmaf_rn(d, k4.w, a.w);
        hh[j] = a;
    }
}

// [5] (opcional) la entrada int8 rotada de out_proj, la cuenta de SK-42bf (sk42bf_had_q8.cu) copiada
// sin cambios sobre la fila y bf16 de 2048: bit a bit lo que daria SK-42bf despues. Pasos en ese
// archivo; aca la fila la escribieron los otros bloques del pedido, por eso __ldcg.
__device__ __forceinline__ void rotar_q8(const unsigned short* __restrict__ x, const int* __restrict__ signos,
                                         signed char* __restrict__ q, float* __restrict__ esc,
                                         const float* __restrict__ gscale, int (&su)[8][256],
                                         unsigned (&sem)[8], unsigned (&smx)[8]) {
    const unsigned lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const unsigned c0 = threadIdx.x * 8;
    const uint4 ux = __ldcg(reinterpret_cast<const uint4*>(x + c0));  // lo escribieron otros bloques
    const unsigned short* hx = reinterpret_cast<const unsigned short*>(&ux);
    uint4 us[2];
    us[0] = *reinterpret_cast<const uint4*>(signos + c0);
    us[1] = *reinterpret_cast<const uint4*>(signos + c0 + 4);
    const unsigned* sg = reinterpret_cast<const unsigned*>(us);

    // 1. mag y exponente de cada bf16
    unsigned mg[8], ee[8], em = 1;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const unsigned b = hx[r];
        const unsigned e = min((b >> 7) & 255u, 254u);
        mg[r] = (((e + 255u) >> 8) << 7) | (b & 127u);
        ee[r] = max(e, 1u);
        em = max(em, ee[r]);
    }
    // 2. E de la fila
#pragma unroll
    for (int m = 16; m; m >>= 1) em = max(em, __shfl_xor_sync(0xffffffffu, em, m));
    sem[wp] = em;
    __syncthreads();
    unsigned E = 64;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) E = max(E, sem[w2]);

    // 3 y 4. punto fijo relativo a E, con el signo del dato y el de s
    int v[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int s = (int)ee[r] - (int)E + 11;
        const unsigned izq = mg[r] << max(s, 0);
        const unsigned k = (unsigned)min(max(-s, 1), 16);
        const unsigned der = (mg[r] + (1u << (k - 1))) >> k;
        const unsigned mag = s >= 0 ? izq : der;
        const unsigned neg = (hx[r] >> 15) ^ (sg[r] >> 31);
        v[r] = (int)((mag ^ (0u - neg)) + neg);
    }

    // 5. transformada: bits 0-2 en registros
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & h)) {
                const int a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
    // bits 3-7 entre lanes: el lane con el bit en 0 recibe a + b, el otro a - b
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int n = -(int)((lane >> k) & 1u);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int o = __shfl_xor_sync(0xffffffffu, v[r], 1 << k);
            v[r] = o + ((v[r] ^ n) - n);
        }
    }
    // bits 8-10 entre warps
#pragma unroll
    for (int r = 0; r < 8; ++r) su[wp][lane * 8 + r] = v[r];
    __syncthreads();
    int u[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) u[r] = 0;
#pragma unroll
    for (unsigned w2 = 0; w2 < 8; ++w2) {
        const int n = -(int)(__popc(wp & w2) & 1);
#pragma unroll
        for (int r = 0; r < 8; ++r) u[r] += (su[w2][lane * 8 + r] ^ n) - n;
    }

    // 6. maximo de |u| e int8 = redondeo de 127 |u| / umax, bit a bit del cociente
    unsigned a[8], mx = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int n = u[r] >> 31;
        a[r] = (unsigned)((u[r] ^ n) - n);
        mx = max(mx, a[r]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    smx[wp] = mx;
    __syncthreads();
    unsigned umax = 1;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) umax = max(umax, smx[w2]);

    unsigned long long pk = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned long long resto = 254ull * a[r] + umax;
        unsigned qq = 0;
#pragma unroll
        for (int bit = 6; bit >= 0; --bit) {
            const unsigned long long d = (unsigned long long)umax << (bit + 1);
            const unsigned long long cabe = resto >= d;
            resto -= d & (0ull - cabe);
            qq |= (unsigned)cabe << bit;
        }
        const unsigned neg = (unsigned)u[r] >> 31;
        pk |= (unsigned long long)(((qq ^ (0u - neg)) + neg) & 255u) << (8 * r);
    }
    *reinterpret_cast<unsigned long long*>(q + c0) = pk;

    // 7. escala de la fila
    if (threadIdx.x == 0) {
        const float p = __int_as_float((int)(E - 18u) << 23);
        *esc = __fmul_rn(__fmul_rn(__fmul_rn((float)umax, 0x1.6ce3aep-13f), p), gscale[0]);
    }
}

extern "C" __global__ void __launch_bounds__(256, 1)
sk97_gdn_arbol(const unsigned short* __restrict__ qkvz, const unsigned short* __restrict__ ba, int sq,
               const int* __restrict__ cu, const unsigned short* __restrict__ cw, unsigned short* cs,
               int cs_seq, int cs_dim, int cs_tok, float* st, int st_seq, const int* __restrict__ sidx, int sidx_paso,
               const int* __restrict__ nacc, const int* __restrict__ camino, const int* __restrict__ padre,
               const int* __restrict__ slots, float* cinta, int cin_slot,
               const float* __restrict__ nega, const float* __restrict__ dtb,
               const float* __restrict__ nw, float* o32, unsigned* cnt, unsigned short* y,
               const int* __restrict__ signos, signed char* q8, float* esc8,
               const float* __restrict__ gscale, unsigned* cnt2) {
    __shared__ float QK[TM][2 * KD];             // q y k de la cabeza K tras la conv, por fila
    __shared__ __align__(16) float QN[TM][KD];   // q~ (con la escala)
    __shared__ __align__(16) float KN[TM][KD];   // k~
    __shared__ float VV[TM][2 * RS];             // v de las 32 filas del bloque
    __shared__ float EB[TM][4];                  // e y beta de las dos cabezas V
    __shared__ float SQ[8];
    __shared__ unsigned ULT;

    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int h = blockIdx.x, s = blockIdx.y, n = blockIdx.z;
    const int bos = cu[n], T = cu[n + 1] - bos;
    if (T <= 0 || T > TM) return;
    const int bloque = sidx[(size_t)n * sidx_paso];
    if (bloque <= 0) {
        if (t < 2 * RS)
            for (int r = 0; r < T; ++r)
                y[((size_t)(bos + r) * NV + 2 * h + (t >> 4)) * VD + RS * s + (t & 15)] = 0;
        return;
    }
    const int* pp = padre ? padre + n * TM : nullptr;
    const int ncam = max(nacc[n] - 1, 0);
    const int* cm = camino ? camino + n * TM : nullptr;
    // columnas de la ventana de la raiz: las 3 ultimas de [0, 1, 2, 2 + camino...]
    int col[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int j = ncam + i;                  // indice en la lista de 3 + ncam
        col[i] = j < 3 ? j : 2 + (cm ? cm[j - 3] : j - 2);
    }

    // [1] conv de q y k (todos los bloques de h) y de v (warp 0, solo las filas del bloque)
    const int cqk = (t < KD) ? h * KD + t : OFF_K + h * KD + (t - KD);
    unsigned short* csqk = cs + (size_t)bloque * cs_seq + (size_t)cqk * cs_dim;
    const unsigned q0 = csqk[col[0] * cs_tok], q1 = csqk[col[1] * cs_tok], q2 = csqk[col[2] * cs_tok];
    const uint2 wqk = __ldg(reinterpret_cast<const uint2*>(cw + 4 * cqk));
    const int cv = OFF_V + (2 * h + ((t & 31) >> 4)) * VD + RS * s + (t & 15);
    unsigned short* csv = cs + (size_t)bloque * cs_seq + (size_t)cv * cs_dim;
    unsigned v0 = 0, v1 = 0, v2 = 0;
    uint2 wv = make_uint2(0u, 0u);
    if (t < 2 * RS) {
        v0 = csv[col[0] * cs_tok]; v1 = csv[col[1] * cs_tok]; v2 = csv[col[2] * cs_tok];
        wv = __ldg(reinterpret_cast<const uint2*>(cw + 4 * cv));
    }
    for (int r = 0; r < T; ++r) {
        // ventana de r: x de hasta 3 ancestros (el mas cercano primero) y la raiz detras
        const int a1 = pp ? pp[r] : r - 1;
        const int a2 = a1 >= 0 ? (pp ? pp[a1] : a1 - 1) : -1;
        const int a3 = a2 >= 0 ? (pp ? pp[a2] : a2 - 1) : -1;
        const unsigned short* xa1 = qkvz + (size_t)(bos + a1) * sq;
        const unsigned short* xa2 = qkvz + (size_t)(bos + a2) * sq;
        const unsigned short* xa3 = qkvz + (size_t)(bos + a3) * sq;
        const unsigned short* xr = qkvz + (size_t)(bos + r) * sq;
        {
            const unsigned c2 = a1 >= 0 ? xa1[cqk] : q2;
            const unsigned c1 = a1 >= 0 ? (a2 >= 0 ? xa2[cqk] : q2) : q1;
            const unsigned c0 = a1 >= 0 ? (a2 >= 0 ? (a3 >= 0 ? xa3[cqk] : q2) : q1) : q0;
            QK[r][t] = conv_silu(wqk, c0, c1, c2, xr[cqk]);
        }
        if (t < 2 * RS) {
            const unsigned c2 = a1 >= 0 ? xa1[cv] : v2;
            const unsigned c1 = a1 >= 0 ? (a2 >= 0 ? xa2[cv] : v2) : v1;
            const unsigned c0 = a1 >= 0 ? (a2 >= 0 ? (a3 >= 0 ? xa3[cv] : v2) : v1) : v0;
            VV[r][t] = conv_silu(wv, c0, c1, c2, xr[cv]);
        }
    }
    if (t < 2 * RS) {                            // el dueno escribe el estado de la conv de v
        csv[0] = (unsigned short)v1;
        csv[cs_tok] = (unsigned short)v2;
        for (int r = 0; r < T; ++r) csv[(2 + r) * cs_tok] = qkvz[(size_t)(bos + r) * sq + cv];
    }
    __syncthreads();

    // [2] l2 de q y k de cada fila (tarea i: fila i >> 1, q o k) y e, beta (hilos 0 .. 2T - 1)
    for (int i = w; i < 2 * T; i += 8) {
        const int r = i >> 1, qk = i & 1;
        const float* x = &QK[r][qk * KD + 4 * l];
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float tot = suma_warp(suma4(__fmul_rn(x0, x0), __fmul_rn(x1, x1), __fmul_rn(x2, x2),
                                          __fmul_rn(x3, x3)));
        const float rr = rsqrt_det(__fadd_rn(tot, EPS));
        const float e = __uint_as_float(qk == 0 ? 0x3DB504F3u : 0x3F800000u);
        float* d = (qk == 0 ? &QN[r][0] : &KN[r][0]) + 4 * l;
        d[0] = __fmul_rn(__fmul_rn(x0, rr), e);
        d[1] = __fmul_rn(__fmul_rn(x1, rr), e);
        d[2] = __fmul_rn(__fmul_rn(x2, rr), e);
        d[3] = __fmul_rn(__fmul_rn(x3, rr), e);
    }
    if (t < 2 * T) {
        const int r = t >> 1, hl = t & 1, hv = 2 * h + hl;
        const unsigned short* fb = ba + (size_t)(bos + r) * sq;
        const float g = __fmul_rn(__ldg(nega + hv), softplus_det(__fadd_rn(bf(__ldg(fb + NV + hv)), __ldg(dtb + hv))));
        EB[r][hl] = exp_det(g);
        EB[r][2 + hl] = sigmoide_det(bf(__ldg(fb + hv)));
    }
    __syncthreads();

    // [3] rollback, filas y salida: el warp w lleva las filas 4 w .. 4 w + 3 del bloque
    const int slot = slots[n];
    float* cin = cinta + (size_t)slot * cin_slot;
    {
        const int hl = w >> 2, hv = 2 * h + hl, f0 = RS * s + 4 * (w & 3);
        float4* base = reinterpret_cast<float4*>(st + (size_t)bloque * st_seq
                                                 + ((size_t)hv * VD + f0) * KD) + l;
        float4 hh[4], h0[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) hh[j] = base[j * (KD / 4)];
        for (int j = 0; j < ncam; ++j) {         // las filas aceptadas del paso anterior
            const float* fc = cin + (size_t)((cm ? cm[j] : j + 1) - 1) * FILA;
            regla(hh, *reinterpret_cast<const float4*>(fc + h * KD + 4 * l), fc + F_V + hv * VD + f0,
                  fc[F_E + hv], fc[F_B + hv]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) h0[j] = hh[j];
        for (int r = 0; r < T; ++r) {
            const int p = pp ? pp[r] : r - 1;
            if (r > 0 && p != r - 1) {           // arbol: rehacer el estado del padre desde la raiz
                unsigned m = 0;
                for (int a = p; a >= 0; a = pp[a]) m |= 1u << a;
#pragma unroll
                for (int j = 0; j < 4; ++j) hh[j] = h0[j];
                for (int i = 0; i < r; ++i)
                    if ((m >> i) & 1u)
                        regla(hh, *reinterpret_cast<const float4*>(&KN[i][4 * l]), &VV[i][4 * w],
                              EB[i][hl], EB[i][2 + hl]);
            }
            regla(hh, *reinterpret_cast<const float4*>(&KN[r][4 * l]), &VV[r][4 * w], EB[r][hl],
                  EB[r][2 + hl]);
            const float4 q4 = *reinterpret_cast<const float4*>(&QN[r][4 * l]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float o = suma_warp(suma4(__fmul_rn(hh[j].x, q4.x), __fmul_rn(hh[j].y, q4.y),
                                                __fmul_rn(hh[j].z, q4.z), __fmul_rn(hh[j].w, q4.w)));
                if (l == 0) o32[((size_t)(bos + r) * NV + hv) * VD + f0 + j] = redondear_bf(o);
            }
            if (r == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) base[j * (KD / 4)] = hh[j];
            } else if (l < 4) {                  // v de la fila en la cinta (solo lo lee este warp)
                cin[(size_t)(r - 1) * FILA + F_V + hv * VD + f0 + l] = VV[r][4 * w + l];
            }
        }
    }

    // [4] el ultimo bloque de (n, h): estado de la conv de q y k, cinta compartida y norma
    __threadfence();
    __syncthreads();
    if (t == 0) ULT = (atomicAdd(cnt + n * NS + h, 1u) == NS - 1) ? 1u : 0u;
    __syncthreads();
    if (ULT == 0u) return;
    __threadfence();
    if (t == 0) cnt[n * NS + h] = 0u;
    csqk[0] = (unsigned short)q1;
    csqk[cs_tok] = (unsigned short)q2;
    for (int r = 0; r < T; ++r) csqk[(2 + r) * cs_tok] = qkvz[(size_t)(bos + r) * sq + cqk];
    for (int r = 1; r < T; ++r) {
        if (t < KD) cin[(size_t)(r - 1) * FILA + h * KD + t] = KN[r][t];
        if (t < 2) {
            cin[(size_t)(r - 1) * FILA + F_E + 2 * h + t] = EB[r][t];
            cin[(size_t)(r - 1) * FILA + F_B + 2 * h + t] = EB[r][2 + t];
        }
    }
    const int hl = t >> 7, rr = t & (VD - 1), hv = 2 * h + hl;
    for (int r = 0; r < T; ++r) {
        const size_t i = ((size_t)(bos + r) * NV + hv) * VD + rr;
        const float o = __ldcg(o32 + i);
        const float p = suma_warp(__fmul_rn(o, o));
        if (l == 0) SQ[w] = p;
        __syncthreads();
        const float var = __fmul_rn(suma4(SQ[4 * hl], SQ[4 * hl + 1], SQ[4 * hl + 2], SQ[4 * hl + 3]), INV_VD);
        const float rstd = rsqrt_det(__fadd_rn(var, EPS));
        const unsigned short* xr = qkvz + (size_t)(bos + r) * sq;
        const float yy = __fmul_rn(__fmul_rn(__fmul_rn(o, rstd), __ldg(nw + rr)), sigmoide_det(bf(__ldg(xr + OFF_Z + hv * VD + rr))));
        y[i] = (unsigned short)a_bf(yy);
        __syncthreads();
    }

    // [5] el ultimo de los 8 bloques que hacen la norma del pedido: rotacion + int8 de sus T filas
    if (q8 == nullptr) return;
    __threadfence();
    __syncthreads();
    if (t == 0) ULT = (atomicAdd(cnt2 + n, 1u) == NS - 1) ? 1u : 0u;
    __syncthreads();
    if (ULT == 0u) return;
    __threadfence();
    if (t == 0) cnt2[n] = 0u;
    __shared__ int su[8][256];
    __shared__ unsigned sem[8], smx[8];
    for (int r = 0; r < T; ++r) {
        const size_t f = (size_t)(bos + r);
        rotar_q8(y + f * NV * VD, signos, q8 + f * NV * VD, esc8 + f, gscale, su, sem, smx);
        __syncthreads();
    }
}
