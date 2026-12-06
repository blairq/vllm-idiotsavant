// SPDX-License-Identifier: Apache-2.0
//
// SK-50: paso de decode del GDN de Qwen4 (16 cabezas K, 32 cabezas V, 128 x 128, TP=1) para 1 a 9
// tokens nuevos por pedido (el aceptado y hasta 8 de borrador, en cadena o en arbol), en UN kernel:
//
//     recurrencia en arbol        (lo que en el 27B hace gdn_arbol)
//   + filas de la cinta de rollback (pn122_cinta)
//   + norma con compuerta y Hadamard por cabeza (SK-25 modo 0, con la compuerta sigmoide de Qwen4)
//
// La pasada chica que queda afuera es sk50b_gdn_q8 (maximo absoluto de la fila de 4096 e int8 por
// token): necesita el maximo de las 32 cabezas, que aca estan en 16 bloques. La conv causal sigue en su
// lanzamiento (arbol_conv): su estado vive en la pagina de mamba de upstream, con el protocolo de
// compactacion del runner, y es bit a bit contra upstream; con ella afuera la capa ya queda en 5
// lanzamientos. Un bloque es dueno de q y k de su cabeza K y de sus dos cabezas V: si mas adelante se
// funde, la regla de quien escribe ya esta.
//
// La cuenta, por cabeza V hv (cabeza K ih = hv / 2), con S [128 filas de v, 128 columnas de k]:
//     S <- e S ;  d = (v - S k) beta ;  S <- S + d k^T ;  o = S q          por token, sobre el estado
//                                                                          de SU padre
// No se guarda un estado por nodo ni se rehacen los ancestros en un salto de rama (lo que hacia
// gdn_arbol con ramas): se usa la forma cerrada del arbol (tests/proto/gdn_forma_cerrada.py del repo
// de prototipos). Con S el estado en memoria, dr_j las filas de cinta del camino aceptado del paso
// anterior y d_i los tokens anteriores del paso:
//     d_t = beta_t (v_t - A_t (S k_t) - sum_j CRk[t][j] dr_j - sum_{i<t} CTk[t][i] d_i)
//     o_t =          A_t (S q_t) + sum_j CRq[t][j] dr_j + sum_{i<t} CTq[t][i] d_i + (k_t.q_t) d_t
//     S' = e_0 E_R S + sum_j (e_0 rho_j dr_j) kr_j^T + d_0 k_0^T          (estado tras el token 0)
// El arbol entra SOLO en los coeficientes (productos de e a lo largo del camino de ancestros por los
// productos entre claves; cero si i no es ancestro de t): no hay ni un salto que dependa de los datos.
// Lo pesado son dos productos de matrices, que van por tensor cores (m16n8k16, fp16 x fp16 -> fp32):
//     U = S X^T   [128, 18]  por cabeza V, con X = k~_0..8, q~_0..8
//     G = K X^T   [16, 18]   por cabeza K, con K = las 8 filas de cinta y los tokens 0..7
//
// Grilla (16, N): bloque = (cabeza K, pedido). 544 hilos = 17 warps, un bloque por SM.
//   warps 0..15  de estado: el warp w lleva el tile de 16 filas (w & 7) de la cabeza V 2 ih + (w >> 3).
//                El carril l (g = l >> 2, tq = l & 3) tiene en registros las filas g y g + 8 del tile,
//                columnas 32 cc + 8 tq + 0..7 para cc = 0..3: 8 cargas de 16 bytes, 32 registros, que
//                son tal cual los operandos A de la mma (k permutado igual en A y en B, como
//                sk28_anillo: el paso 0 de cc usa las mitades 0..3 de cada carril y el paso 1 las 4..7).
//                Cada fila del tile la resuelve un carril: fila = g + 8 (tq & 1); los carriles tq = 2, 3
//                repiten la cuenta de tq = 0, 1 y no escriben.
//   warp 16      Gram y escalares: mismo codigo de mma, con A = filas de cinta (g) y tokens (g + 8);
//                el carril (hl = l >> 4, t = l & 15) hace e, beta, el camino del arbol y los coeficientes
//                de (cabeza V hl, token t).
// Las operaciones colectivas (shfl, mma, barreras) estan fuera de toda condicion: los 17 warps
// ejecutan la misma secuencia, con indices acotados, y lo que un warp no tiene que escribir se apaga
// con el predicado de la guarda. Las unicas condiciones son de ROL (numero de warp o de carril) y
// adentro solo hay cargas, cuentas y guardas.
//
// Etapas (los numeros son los de sk50_emu.py) y barreras:
//   [0] control y carga del estado; [1] prologo: el warp min(w, 8) normaliza k y q de su token -> XB;
//       warp 16: k~ de la cinta (operandos de la Gram y KF), [2] e, beta, rho y [4] caminos MX
//                                                                                        -- barrera 1
//   [8] cinta: k~ y e de los tokens; [3] 24 mma por warp (3 tiles de 8 columnas de X, 4 trozos de 32
//       de k, 2 pasos): los de estado dejan U en shared y el warp 16 multiplica la Gram por los
//       caminos -> CO; cargas de la fila: d~ de la cinta, v y z                          -- barrera 2
//   [5] sistema triangular por fila, [8] d~ a la cinta, [6] compuerta, Hadamard dentro del warp
//       (4 mariposas) y suma de cuadrados; [7] estado nuevo y su guarda                  -- barrera 3
//   [6] Hadamard entre los 8 warps de la cabeza (suma con signo de 8), norma, guarda de y.
//
// Quien lee y quien escribe (sin duplicar nada por paridad): cada elemento del estado y de la cinta
// tiene UN bloque que lo lee y lo escribe (k~ es de la cabeza K, d~ y e de sus dos cabezas V). Dentro
// del bloque cada campo de la cinta se LEE antes de una barrera y se ESCRIBE despues de ella: k~ y e
// con la barrera 1, d~ con la 2 (lo leen los dos carriles de la fila y lo escribe uno). La carrera que
// anotaba el informe al fundir pn122 dentro de gdn_arbol (leer las filas del paso anterior mientras se
// escriben las de este en el mismo slot) no puede darse. Dos pedidos del lote no comparten slot.
//
// Formas (todo literal):
//   h      estado fp16 [bloques][32][128 v][128 k], paso entre bloques sh (elementos, multiplo de 8)
//   cinta  uint16 [slots][8][6208]; fila = k~ fp16 [16][128] | d~ fp16 [32][128] | e fp32 [32].
//          La fila t - 1 es el token t (1 <= t < T). Reproducir una fila es S <- e S + d~ k~^T, sin
//          productos con el estado; camino[slot][j] = fila del j-esimo aceptado del paso anterior.
//   y      fp32 [tokens][4096]: salida ya rotada (Hadamard de 128 por cabeza), entrada de sk50b
//   q, k   fp16 [tokens][16][128] (salida de la conv), v, z fp16 [tokens][32][128], a, b fp16
//          [tokens][32], cada uno con su paso de token (elementos); filas alineadas a 16 bytes
//   padre  [tokens] padre local de cada token (-1 = el estado del paso); el token 0 cuelga de la raiz
//   Un pedido con sidx <= 0 o sin tokens hace la cuenta con indices acotados y no escribe nada.
//
// Shared: 43.104 bytes (XB 4.608, KF 4.608, CO 2.592, MX 864, RH 64, W3 96, UU 20.480, HP 9.216,
// SS 576). Registros: a un bloque de 544 hilos ptxas le da 96 como mucho (el tope sale de .maxntid:
// 255 hasta 256 hilos, 128 hasta 512, 96 hasta 640; -maxrregcount no lo mueve) y el kernel entra en
// esos 96 sin spill. Mandan los 32 del estado, que viven desde la carga hasta la guarda del estado
// nuevo; por eso d~ de la cinta, v y z se cargan despues de las mma (v y z un token por delante), U y
// los coeficientes se releen de shared, la Gram se reparte dentro del lazo de las mma y k~ y e van a
// la cinta apenas pasa la barrera 1. Medido con ptxas: ver tools/idiotsavant/ptx_recursos.py.
//
// Numerica: k~, q~ y d~ son CANONICOS en fp16 (se redondean una vez; esa version entra en todas las
// cuentas y va a la cinta). Todo lo demas es fp32 con intrinsecos de redondeo IEEE al mas cercano
// (__fmaf_rn, __fmul_rn, __fadd_rn: ptxas no los funde ni reordena); exp, softplus, sigmoide, 1/x y
// 1/sqrt son cuentas propias hechas con esos tres (exp_det y rec_det son los de sk41). Nada de
// instrucciones aproximadas ni division. Asi el kernel es igual bit a bit a sk50_emu.py en todo MENOS
// en lo que sale de una mma: el orden y el redondeo de la suma dentro de una HMMA no estan
// especificados (la emulacion la modela como suma exacta redondeada una vez), y U y la Gram entran en
// d~, en o, en el estado y en y. k~, q~, k~.q~, e y beta si son exactos. Con claves de un solo
// elemento cada suma de la mma tiene un producto y todo es exacto (asi lo prueba test_sk50.py). Las
// operaciones llevan .ftz (un fp32 subnormal vale cero); la emulacion hace lo mismo.
//
// Punto flotante del contrato (por clase del PTX):
//   aritmetica   normas l2 y k.q del prologo; exp_det (con su max y su min), softplus y sigmoide de
//                e y beta; rho, caminos y coeficientes; el sistema triangular (fma); la compuerta (9
//                sigmoides por carril); las mariposas de la Hadamard y la suma de cuadrados; el estado
//                nuevo (fma); 1/sqrt
//   conversion   fp16 -> fp32 de q, k, v, z, a, b, el estado y la cinta; fp32 -> fp16 de k~, q~, d~ y
//                el estado; el redondeo y el entero de exp_det
//   comparacion  selp de valores fp32: e de las filas que no se reproducen, el recorrido del camino
//                (e y acumulado del nodo) y el reparto de pesos entre las dos filas del carril
//   tensor       las 24 mma m16n8k16 f16 del lazo (cuentan una vez por sitio del fuente)
//   movimiento   constantes y cargas y guardas de fp32 (shared, parametros, e de la cinta, y)
// En el SASS cada fp16 -> fp32 es un HADD2.F32 y cada selp un FSEL (cuentan como aritmetica), y las
// fp32 -> fp16 salen de a pares (F2FP.PACK_AB).
//
// PTX-FP sk50_gdn_decode: aritmetica=2027 conversion=296 comparacion=222 tensor=24 movimiento=450
// SASS-FP sk50_gdn_decode: aritmetica=2401 conversion=103 tensor=24

#define H 16
#define HV 32
#define KD 128
#define VD 128
#define TMAX 9                  // tokens por pedido: el aceptado y 8 de borrador
#define TM 8                    // filas de cinta por slot
#define NVEC 18                 // columnas de X: k~_0..8, q~_0..8
#define FILA 6208               // palabras de 16 bits por fila de cinta: 16*128 + 32*128 + 2*32
#define OFF_D 2048              // d~ en la fila de cinta
#define OFF_E 6144              // e en la fila de cinta
#define NCO 36                  // coeficientes por (cabeza V, token)
#define CO_RK 0                 // CRk[8]: P_t rho_j (kr_j . k_t)
#define CO_RQ 8                 // CRq[8]: P_t rho_j (kr_j . q_t)
#define CO_TK 16                // CTk[8]: M[i][t] (k_i . k_t)
#define CO_TQ 24                // CTq[8]: M[i][t] (k_i . q_t)
#define CO_A 32                 // A_t = P_t E_R
#define CO_B 33                 // beta_t
#define CO_KQ 34                // k_t . q_t
#define ESCALA_Q 0.08838834764831845f   // 128^-0.5
#define EPS 1e-6f               // el de l2norm y el de la norma RMS (rms_norm_eps)

// PTX-INICIO
#define SK50_SHARED(tipo, nombre) __shared__ tipo nombre
__device__ __forceinline__ float h2f(unsigned x) {
    float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((unsigned short)x)); return r;
}
__device__ __forceinline__ unsigned f2h(float x) {
    unsigned short r; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x)); return r;
}
// C += A B^T de un paso m16n8k16: a0, a2 = fila g; a1, a3 = fila g + 8; b0, b1 = columna g de X.
__device__ __forceinline__ void mma16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                      unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Guardas a memoria global con predicado: una instruccion, sin salto.
__device__ __forceinline__ void st_si_f32(unsigned p, float* d, float x) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %0, 0;\n\t@p st.global.f32 [%1], %2;\n\t}"
                 :: "r"(p), "l"(d), "f"(x) : "memory");
}
__device__ __forceinline__ void st_si_u16(unsigned p, unsigned short* d, unsigned x) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %0, 0;\n\t@p st.global.b16 [%1], %2;\n\t}"
                 :: "r"(p), "l"(d), "h"((unsigned short)x) : "memory");
}
__device__ __forceinline__ void st_si_u32x2(unsigned p, unsigned short* d, unsigned x, unsigned y) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %0, 0;\n\t@p st.global.v2.b32 [%1], {%2, %3};\n\t}"
                 :: "r"(p), "l"(d), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ void st_si_u32x4(unsigned p, unsigned short* d, uint4 x) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %0, 0;\n\t@p st.global.v4.b32 [%1], {%2, %3, %4, %5};\n\t}"
                 :: "r"(p), "l"(d), "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w) : "memory");
}
// PTX-FIN

struct __align__(16) Sk50Mem {
    unsigned XB[NVEC][KD / 2];      // k~ (0..8) y q~ (9..17): pares de fp16
    float KF[TM + 1][KD];           // k~ de las 8 filas de cinta (cero si no se reproduce) y del token 0
    float CO[2][TMAX][NCO];         // coeficientes por (cabeza V del bloque, token)
    float MX[2][TMAX][12];          // MX[t][c]: producto de e desde el nodo c (sin el) hasta t; 0 = raiz
    float RH[2][TM];                // rho_j, cero si la fila no se reproduce
    float W3[2][12];                // e_0 E_R y e_0 rho_j
    float UU[16][16][20];           // U por warp de estado y fila del tile
    float HP[2][TMAX][16][8];       // Hadamard parcial: [cabeza][token][fila del tile][tile]
    float SS[2][TMAX][8];           // suma de cuadrados de o por tile (el doble)
};

__device__ __forceinline__ float shx(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
__device__ __forceinline__ float con_signo(float x, unsigned s) { return __uint_as_float(__float_as_uint(x) ^ s); }

// Suma de un valor por carril sobre los 32 carriles (todos quedan con el total).
__device__ __forceinline__ float suma_warp(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = __fadd_rn(v, shx(v, m));
    return v;
}

// exp(t) con operaciones IEEE (la de sk41): t = k ln2 + r y el polinomio de Taylor de grado 7 en r.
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

// 1/d para d >= 1 (la de sk41): semilla por resta de bits y 3 pasos de Newton.
__device__ __forceinline__ float rec_det(float d) {
    float y = __int_as_float(0x7EF311C7 - __float_as_int(d));
    const float nd = con_signo(d, 0x80000000u);
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmaf_rn(y, __fmaf_rn(nd, y, 1.f), y);
    return y;
}

// 1/sqrt(x) para x > 0 normal: semilla por bits y 3 pasos de Newton.
__device__ __forceinline__ float rsqrt_det(float x) {
    float y = __int_as_float(0x5F3759DF - (__float_as_int(x) >> 1));
    const float nhx = __fmul_rn(x, -0.5f);
#pragma unroll
    for (int i = 0; i < 3; ++i) y = __fmul_rn(y, __fmaf_rn(__fmul_rn(nhx, y), y, 1.5f));
    return y;
}

// log(1 + exp(x)) = max(x, 0) + log1p(u), u = exp(-|x|); log1p(u) = 2 atanh(s), s = u / (2 + u).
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

// Cuatro fp16 de dos palabras.
__device__ __forceinline__ void abrir4(unsigned lo, unsigned hi, float (&x)[4]) {
    x[0] = h2f(lo & 0xffffu); x[1] = h2f(lo >> 16); x[2] = h2f(hi & 0xffffu); x[3] = h2f(hi >> 16);
}
__device__ __forceinline__ float suma4(float a, float b, float c, float d) {
    return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
}

extern "C" __global__ void __launch_bounds__(544, 1)
sk50_gdn_decode(const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                const float* __restrict__ peso,
                const unsigned short* __restrict__ a, const unsigned short* __restrict__ b,
                const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
                const unsigned short* __restrict__ v, const unsigned short* __restrict__ z,
                long long sab, long long sq, long long sk, long long sv, long long sz,
                unsigned short* __restrict__ h, long long sh,
                const int* __restrict__ cu, const int* __restrict__ sidx, const int* __restrict__ nacc,
                const int* __restrict__ slots, const int* __restrict__ camino,
                const int* __restrict__ padre,
                unsigned short* __restrict__ cinta, float* __restrict__ y)
{
    SK50_SHARED(Sk50Mem, sm);
    const unsigned tid = threadIdx.x, w = tid >> 5, l = tid & 31u, g = l >> 2, tq = l & 3u;
    const unsigned ih = blockIdx.x, n = blockIdx.y;
    const unsigned w16 = w >> 4;                         // 1 en el warp de la Gram
    const unsigned hvl = (w >> 3) & 1u, tile = w & 7u;   // el warp 16 repite el tile 0 y no escribe
    const unsigned hv = 2u * ih + hvl;
    const unsigned f16 = g + 8u * (tq & 1u);             // fila del tile que resuelve este carril
    const unsigned fr = 16u * tile + f16;                // fila de la cabeza V
    const unsigned dueno = (unsigned)(tq < 2u) & (w16 ^ 1u);
    const unsigned tok = min(w, 8u);                     // token que normaliza este warp

    // ---------------- [0] control: indices acotados, la validez es una mascara ----------------
    const int bos = __ldg(cu + n), eos = __ldg(cu + n + 1), s = __ldg(sidx + n);
    const int na = __ldg(nacc + n), slot = max(__ldg(slots + n), 0);
    const int T = eos - bos;
    const unsigned ok = (unsigned)(s > 0) & (unsigned)(T > 0);
    const unsigned okd = ok & dueno;                     // pedido valido y carril que escribe su fila
    const int R = min(max(na - 1, 0), TM);               // filas de cinta a reproducir
    const int ult = eos - 1;                             // fila del token t: max(min(bos + t, ult), 0)
    const int ftok = max(min(bos + (int)tok, ult), 0);

    // estado: filas g y g + 8 del tile, 8 fp16 por carga (quedan en vuelo durante el prologo)
    unsigned short* const hp = h + (size_t)max(s, 0) * sh + (size_t)hv * (VD * KD)
                               + (size_t)(16u * tile + g) * KD + 8u * tq;
    uint4 Sg[4], Sg8[4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        Sg[cc] = *reinterpret_cast<const uint4*>(hp + 32 * cc);
        Sg8[cc] = *reinterpret_cast<const uint4*>(hp + 8 * KD + 32 * cc);
    }
    unsigned short* const cs = cinta + (size_t)slot * (TM * FILA);
    const int* const cam = camino + (size_t)slot * TM;
    int jj[TM];
#pragma unroll
    for (int j = 0; j < TM; ++j) jj[j] = __ldg(cam + j) & (TM - 1);

    // ---------------- [1] prologo: k~ y q~ del token min(w, 8); el carril l tiene 4l..4l+3 ----------------
    const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(k + (size_t)ftok * sk + ih * KD + 4u * l));
    const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(q + (size_t)ftok * sq + ih * KD + 4u * l));
    float kx[4], qx[4];
    abrir4(kraw.x, kraw.y, kx);
    abrir4(qraw.x, qraw.y, qx);
    const float rk = rsqrt_det(__fadd_rn(suma_warp(suma4(__fmul_rn(kx[0], kx[0]), __fmul_rn(kx[1], kx[1]),
                                                         __fmul_rn(kx[2], kx[2]), __fmul_rn(kx[3], kx[3]))), EPS));
    const float rq = __fmul_rn(
        rsqrt_det(__fadd_rn(suma_warp(suma4(__fmul_rn(qx[0], qx[0]), __fmul_rn(qx[1], qx[1]),
                                            __fmul_rn(qx[2], qx[2]), __fmul_rn(qx[3], qx[3]))), EPS)),
        ESCALA_Q);
    unsigned kh[4], qh[4];
    float kc[4], pq[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        kh[j] = f2h(__fmul_rn(kx[j], rk));
        qh[j] = f2h(__fmul_rn(qx[j], rq));
        kc[j] = h2f(kh[j]);
        pq[j] = __fmul_rn(kc[j], h2f(qh[j]));
    }
    const float kq = suma_warp(suma4(pq[0], pq[1], pq[2], pq[3]));
    const unsigned kp0 = kh[0] | (kh[1] << 16), kp1 = kh[2] | (kh[3] << 16);
    if (w <= 8u) {
        *reinterpret_cast<uint2*>(&sm.XB[tok][2u * l]) = make_uint2(kp0, kp1);
        *reinterpret_cast<uint2*>(&sm.XB[TMAX + tok][2u * l]) =
            make_uint2(qh[0] | (qh[1] << 16), qh[2] | (qh[3] << 16));
        if (l == 0u) { sm.CO[0][tok][CO_KQ] = kq; sm.CO[1][tok][CO_KQ] = kq; }
    }
    if (w == 0u) *reinterpret_cast<float4*>(&sm.KF[TM][4u * l]) = make_float4(kc[0], kc[1], kc[2], kc[3]);

    // ---------------- warp 16: operandos de la Gram, [2] escalares y [4] caminos ----------------
    float e_mio = 0.f;                                    // e del token del carril, para la cinta
    if (w16) {
        // filas g de A: k~ de la fila de cinta camino[g]; tambien en fp32 para el estado nuevo
        const unsigned mg = 0u - (unsigned)((int)g < R);
        const unsigned short* const pk = cs + (size_t)(__ldg(cam + g) & (TM - 1)) * FILA + ih * KD + 8u * tq;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            uint4 x = *reinterpret_cast<const uint4*>(pk + 32 * cc);
            x.x &= mg; x.y &= mg; x.z &= mg; x.w &= mg;
            Sg[cc] = x;
            float lo[4], hi[4];
            abrir4(x.x, x.y, lo);
            abrir4(x.z, x.w, hi);
            float* const kf = &sm.KF[g][32 * cc + 8u * tq];
            *reinterpret_cast<float4*>(kf) = make_float4(lo[0], lo[1], lo[2], lo[3]);
            *reinterpret_cast<float4*>(kf + 4) = make_float4(hi[0], hi[1], hi[2], hi[3]);
        }
        const unsigned hl = l >> 4, lt = l & 15u, tt = min(lt, 8u), hw = 2u * ih + hl;
        // [2] filas de cinta: e de cada una (1 si no se reproduce), rho_j = producto de las posteriores
        const float nea = __fmul_rn(exp_det(__ldg(A_log + hw)), -1.f);
        const float db = __ldg(dt_bias + hw);
        float ee[TMAX + 1];
        ee[0] = 1.f;
        ee[1] = exp_det(__fmul_rn(nea, softplus_det(__fadd_rn(
            h2f(__ldg(a + (size_t)max(min(bos, ult), 0) * sab + hw)), db))));
        float rho[TM], er0 = 1.f;
        rho[TM - 1] = 1.f;
#pragma unroll
        for (int j = TM - 1; j >= 0; --j) {
            const float x = *reinterpret_cast<const float*>(cs + (size_t)jj[j] * FILA + OFF_E + 2u * hw);
            const float er = (j < R) ? x : 1.f;
            if (j > 0) rho[j - 1] = __fmul_rn(rho[j], er);
            else er0 = er;
        }
        const float ER = __fmul_rn(rho[0], er0);
        if (lt == 0u) {
            sm.W3[hl][0] = __fmul_rn(ee[1], ER);
#pragma unroll
            for (int j = 0; j < TM; ++j) {
                const float rj = (j < R) ? rho[j] : 0.f;
                sm.RH[hl][j] = rj;
                sm.W3[hl][1 + j] = __fmul_rn(ee[1], rj);
            }
        }
        // e de los otros tokens de mi cabeza V (cada carril los hace todos: el camino los necesita)
        e_mio = ee[1];
#pragma unroll
        for (int t = 1; t < TMAX; ++t) {
            const float av = h2f(__ldg(a + (size_t)max(min(bos + t, ult), 0) * sab + hw));
            ee[t + 1] = exp_det(__fmul_rn(nea, softplus_det(__fadd_rn(av, db))));
            e_mio = (t == (int)tt) ? ee[t + 1] : e_mio;
        }
        const float bet = sigmoide_det(h2f(__ldg(b + (size_t)max(min(bos + (int)tt, ult), 0) * sab + hw)));
        // [4] camino del token tt: nodo 0 = raiz, nodo i + 1 = token i; en la raiz se queda
        int pp[TMAX + 1];
        pp[0] = 0;
#pragma unroll
        for (int t = 0; t < TMAX; ++t) pp[t + 1] = min(max(__ldg(padre + max(min(bos + t, ult), 0)) + 1, 0), t);
        float mx[TMAX + 1];
#pragma unroll
        for (int i = 0; i <= TMAX; ++i) mx[i] = 0.f;
        int c = (int)tt + 1;
        float acc = 1.f;
#pragma unroll
        for (int p = 0; p <= TMAX; ++p) {
            float ec = 1.f;
            int pc = 0;
#pragma unroll
            for (int i = 0; i <= TMAX; ++i) {
                const bool es = (c == i);
                mx[i] = es ? acc : mx[i];
                ec = es ? ee[i] : ec;
                pc = es ? pp[i] : pc;
            }
            acc = __fmul_rn(acc, ec);
            c = pc;
        }
        if (lt < (unsigned)TMAX) {
            float* const co = sm.CO[hl][tt];
            co[CO_A] = __fmul_rn(mx[0], ER);
            co[CO_B] = bet;
#pragma unroll
            for (int i = 0; i <= TMAX; ++i) sm.MX[hl][tt][i] = mx[i];
        }
    }
    __syncthreads();

    // [8] e de mi token a la cinta (warp 16; el carril (hl, lt) lleva el token lt de la cabeza hl)
    st_si_f32(ok & w16 & (unsigned)((l & 15u) >= 1u) & (unsigned)((l & 15u) < (unsigned)TMAX)
                  & (unsigned)((int)(l & 15u) < T),
              reinterpret_cast<float*>(cs + (size_t)(max(l & 15u, 1u) - 1u) * FILA + OFF_E + 2u * (2u * ih + (l >> 4))),
              e_mio);
    // [8] k~ de mi token a la cinta (k~ y e de la cinta ya se leyeron antes de la barrera)
    st_si_u32x2(ok & (unsigned)(w >= 1u) & (unsigned)(w <= 8u) & (unsigned)((int)w < T),
                cs + (size_t)(max(tok, 1u) - 1u) * FILA + ih * KD + 4u * l, kp0, kp1);

    // ---------------- [3] U = S X^T (warp 16: G = K X^T), 24 mma ----------------
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        const unsigned xr = min(8u * nt + g, (unsigned)(NVEC - 1));
        uint4 F[4];
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) F[cc] = *reinterpret_cast<const uint4*>(&sm.XB[xr][16 * cc + 4u * tq]);
        if (nt == 0) {                                    // filas g + 8 de la Gram: k~ del token g
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                Sg8[cc].x = w16 ? F[cc].x : Sg8[cc].x; Sg8[cc].y = w16 ? F[cc].y : Sg8[cc].y;
                Sg8[cc].z = w16 ? F[cc].z : Sg8[cc].z; Sg8[cc].w = w16 ? F[cc].w : Sg8[cc].w;
            }
        }
        float C[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            mma16(C, Sg[cc].x, Sg8[cc].x, Sg[cc].y, Sg8[cc].y, F[cc].x, F[cc].y);
            mma16(C, Sg[cc].z, Sg8[cc].z, Sg[cc].w, Sg8[cc].w, F[cc].z, F[cc].w);
        }
        if (w16) {
            // la Gram por los caminos: el carril tiene las filas g (cinta) y g + 8 (token g) y las
            // columnas 8 nt + 2 tq + (0, 1) de X
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const unsigned x = 8u * nt + 2u * tq + e;
                if (x < (unsigned)NVEC) {
                    const unsigned esq = (unsigned)(x >= (unsigned)TMAX), t = x - TMAX * esq;
#pragma unroll
                    for (int hl = 0; hl < 2; ++hl) {
                        float* const co = sm.CO[hl][t];
                        const float pr = __fmul_rn(sm.MX[hl][t][0], sm.RH[hl][g]);
                        co[CO_RK + 8u * esq + g] = __fmul_rn(pr, C[e]);
                        co[CO_TK + 8u * esq + g] = __fmul_rn(sm.MX[hl][t][g + 1u], C[2 + e]);
                    }
                }
            }
        } else if (nt < 2 || tq < 2u) {
            *reinterpret_cast<float2*>(&sm.UU[w][g][8 * nt + 2u * tq]) = make_float2(C[0], C[1]);
            *reinterpret_cast<float2*>(&sm.UU[w][g + 8u][8 * nt + 2u * tq]) = make_float2(C[2], C[3]);
        }
    }
    // mi fila: d~ de las 8 filas de cinta (cero si no se reproduce) y v y z del token 0. Van aca y
    // no antes para no ocupar registros durante las mma; quedan en vuelo durante la barrera. v y z de
    // cada token se piden un token antes de usarlos. El unico que escribe d~ de esta fila es este
    // carril, mas abajo.
    unsigned dr[TM];
    unsigned vn = __ldg(v + ((size_t)max(min(bos, ult), 0) * sv + (hv * VD + fr)));
    unsigned zn = __ldg(z + ((size_t)max(min(bos, ult), 0) * sz + (hv * VD + fr)));
#pragma unroll
    for (int j = 0; j < TM; ++j)
        dr[j] = cs[(size_t)(__ldg(cam + j) & (TM - 1)) * FILA + OFF_D + hv * VD + fr] & (0u - (unsigned)(j < R));
    __syncthreads();

    // ---------------- [5] sistema triangular de mi fila, [6] salida, [7] estado ----------------
    const float* const uu = sm.UU[min(w, 15u)][f16];
    const float pz = __ldg(peso + fr);
    float drf[TM], dd[TMAX];
#pragma unroll
    for (int j = 0; j < TM; ++j) drf[j] = h2f(dr[j]);
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        const float* const co = sm.CO[hvl][t];
        const float4 esc = *reinterpret_cast<const float4*>(co + CO_A);       // A, beta, k.q
        const unsigned vt = vn, zt = zn;
        if (t + 1 < TMAX) {
            const size_t f1 = (size_t)max(min(bos + t + 1, ult), 0);
            vn = __ldg(v + (f1 * sv + (hv * VD + fr)));
            zn = __ldg(z + (f1 * sz + (hv * VD + fr)));
        }
        float acc = __fmaf_rn(con_signo(esc.x, 0x80000000u), uu[t], h2f(vt));
#pragma unroll
        for (int j = 0; j < TM; j += 4) {
            const float4 c4 = *reinterpret_cast<const float4*>(co + CO_RK + j);
            acc = __fmaf_rn(con_signo(c4.x, 0x80000000u), drf[j], acc);
            acc = __fmaf_rn(con_signo(c4.y, 0x80000000u), drf[j + 1], acc);
            acc = __fmaf_rn(con_signo(c4.z, 0x80000000u), drf[j + 2], acc);
            acc = __fmaf_rn(con_signo(c4.w, 0x80000000u), drf[j + 3], acc);
        }
#pragma unroll
        for (int i = 0; i < t; ++i) acc = __fmaf_rn(con_signo(co[CO_TK + i], 0x80000000u), dd[i], acc);
        const unsigned dh = f2h(__fmul_rn(esc.y, acc));
        dd[t] = h2f(dh);
        // [8] d~ a la cinta
        st_si_u16(okd & (unsigned)(t >= 1) & (unsigned)(t < T),
                  cs + (size_t)max(t - 1, 0) * FILA + OFF_D + hv * VD + fr, dh);
        acc = __fmul_rn(esc.x, uu[TMAX + t]);
#pragma unroll
        for (int j = 0; j < TM; j += 4) {
            const float4 c4 = *reinterpret_cast<const float4*>(co + CO_RQ + j);
            acc = __fmaf_rn(c4.x, drf[j], acc);
            acc = __fmaf_rn(c4.y, drf[j + 1], acc);
            acc = __fmaf_rn(c4.z, drf[j + 2], acc);
            acc = __fmaf_rn(c4.w, drf[j + 3], acc);
        }
#pragma unroll
        for (int i = 0; i < t; ++i) acc = __fmaf_rn(co[CO_TQ + i], dd[i], acc);
        const float o = __fmaf_rn(esc.z, dd[t], acc);
        // [6] compuerta y Hadamard dentro del warp: bits 0..2 de la fila = bits 2..4 del carril,
        // bit 3 = bit 0 del carril
        float x = __fmul_rn(o, __fmul_rn(pz, sigmoide_det(h2f(zt))));
        x = __fadd_rn(shx(x, 4), con_signo(x, (l & 4u) << 29));
        x = __fadd_rn(shx(x, 8), con_signo(x, (l & 8u) << 28));
        x = __fadd_rn(shx(x, 16), con_signo(x, (l & 16u) << 27));
        x = __fadd_rn(shx(x, 1), con_signo(x, (l & 1u) << 31));
        const float ss = suma_warp(__fmul_rn(o, o));
        if (tq < 2u && w16 == 0u) sm.HP[hvl][t][f16][tile] = x;
        if (l == 0u && w16 == 0u) sm.SS[hvl][t][tile] = ss;
    }

    // [7] estado tras el token 0: S' = c0 S + sum_j (e_0 rho_j dr_j) kr_j^T + d_0 k_0^T
    const float c0 = sm.W3[hvl][0];
    float wg[TM + 1], wg8[TM + 1];
#pragma unroll
    for (int j = 0; j <= TM; ++j) {
        const float mio = (j < TM) ? __fmul_rn(sm.W3[hvl][1 + min(j, TM - 1)], drf[min(j, TM - 1)]) : dd[0];
        const float otro = shx(mio, 1);
        wg[j] = (tq & 1u) ? otro : mio;
        wg8[j] = (tq & 1u) ? mio : otro;
    }
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        uint4 n0, n8;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float s0[4], s8[4];
            abrir4(hh ? Sg[cc].z : Sg[cc].x, hh ? Sg[cc].w : Sg[cc].y, s0);
            abrir4(hh ? Sg8[cc].z : Sg8[cc].x, hh ? Sg8[cc].w : Sg8[cc].y, s8);
#pragma unroll
            for (int i = 0; i < 4; ++i) { s0[i] = __fmul_rn(s0[i], c0); s8[i] = __fmul_rn(s8[i], c0); }
#pragma unroll
            for (int j = 0; j <= TM; ++j) {
                const float4 kf = *reinterpret_cast<const float4*>(&sm.KF[j][32 * cc + 8u * tq + 4 * hh]);
                s0[0] = __fmaf_rn(wg[j], kf.x, s0[0]); s8[0] = __fmaf_rn(wg8[j], kf.x, s8[0]);
                s0[1] = __fmaf_rn(wg[j], kf.y, s0[1]); s8[1] = __fmaf_rn(wg8[j], kf.y, s8[1]);
                s0[2] = __fmaf_rn(wg[j], kf.z, s0[2]); s8[2] = __fmaf_rn(wg8[j], kf.z, s8[2]);
                s0[3] = __fmaf_rn(wg[j], kf.w, s0[3]); s8[3] = __fmaf_rn(wg8[j], kf.w, s8[3]);
            }
            const unsigned a0 = f2h(s0[0]) | (f2h(s0[1]) << 16), a1 = f2h(s0[2]) | (f2h(s0[3]) << 16);
            const unsigned b0 = f2h(s8[0]) | (f2h(s8[1]) << 16), b1 = f2h(s8[2]) | (f2h(s8[3]) << 16);
            if (hh == 0) { n0.x = a0; n0.y = a1; n8.x = b0; n8.y = b1; }
            else { n0.z = a0; n0.w = a1; n8.z = b0; n8.w = b1; }
        }
        st_si_u32x4(ok & (w16 ^ 1u), hp + 32 * cc, n0);
        st_si_u32x4(ok & (w16 ^ 1u), hp + 8 * KD + 32 * cc, n8);
    }
    __syncthreads();

    // ---------------- [6] Hadamard entre los 8 tiles de la cabeza, norma RMS y guarda ----------------
    unsigned sg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) sg[i] = ((unsigned)__popc(tile & (unsigned)i) & 1u) << 31;
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        const float4 p0 = *reinterpret_cast<const float4*>(&sm.HP[hvl][t][f16][0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&sm.HP[hvl][t][f16][4]);
        float acc = con_signo(p0.x, sg[0]);
        acc = __fadd_rn(acc, con_signo(p0.y, sg[1]));
        acc = __fadd_rn(acc, con_signo(p0.z, sg[2]));
        acc = __fadd_rn(acc, con_signo(p0.w, sg[3]));
        acc = __fadd_rn(acc, con_signo(p1.x, sg[4]));
        acc = __fadd_rn(acc, con_signo(p1.y, sg[5]));
        acc = __fadd_rn(acc, con_signo(p1.z, sg[6]));
        acc = __fadd_rn(acc, con_signo(p1.w, sg[7]));
        const float4 q0 = *reinterpret_cast<const float4*>(&sm.SS[hvl][t][0]);
        const float4 q1 = *reinterpret_cast<const float4*>(&sm.SS[hvl][t][4]);
        const float tot = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(suma4(q0.x, q0.y, q0.z, q0.w), q1.x), q1.y), q1.z), q1.w);
        // cada fila esta en dos carriles: tot es el doble; 1/256 = (1/2) (1/128)
        const float rsn = __fmul_rn(rsqrt_det(__fadd_rn(__fmul_rn(tot, 0.00390625f), EPS)), ESCALA_Q);
        st_si_f32(okd & (unsigned)(t < T),
                  y + (size_t)max(min(bos + t, ult), 0) * (HV * VD) + hv * VD + fr, __fmul_rn(acc, rsn));
    }
}
