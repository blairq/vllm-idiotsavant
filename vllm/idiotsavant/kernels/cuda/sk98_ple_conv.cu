// SPDX-License-Identifier: Apache-2.0
//
// FORMA sk98_ple_conv: tp=2 dtype=bf16 filas=1-8 estado=bf16 canales=8192
//
// SK-98: copia de sk59_ple_conv (SK-59) para el arbol reducido del borrador del Qwen4
// (VLLM_Q4_ARBOL, desactivada por defecto). Dos lineas cambian (marcadas [arbol]), asi el
// host pasa SIEMPRE sus buffers (vllm/idiotsavant/arbol_q4.py) y el contenido por defecto
// es la cadena, en cualquier lote, sin ramas por paso:
//   ``padre`` es el SALTO de cada fila del lote: fila - padre (1 = la anterior, la cadena;
//   i + 1 en la raiz); ``ventana`` es RELATIVA a nacc - 1 (0..8 = la cadena). Abajo,
//   donde la cabecera de SK-59 dice padre[i] o columnas de la ventana, aca es lo que
//   dan el salto y nacc - 1 + ventana. Sin la opcion el engine no carga esta copia.
//
// SK-59 - conv corta dilatada de la PLE de Qwen4 en decode y en verificacion (1 a 8
// filas por pedido), con la vuelta atras de los rechazos y el estado corrido en su
// lugar. Archivo nuevo; reemplaza, con VLLM_Q4_PLE_CONV_SK, los ~15 lanzamientos de
// torch de ple_layer.py (_short_conv_dilated_decode_batched y
// _short_conv_dilated_spec_batched) por uno. No lo usa el 27B.
//
// PTX-FP sk98_ple_conv: aritmetica=120 movimiento=36
// SASS-FP sk98_ple_conv: aritmetica=135
//
// Forma: la PLE es replicada (cada placa hace los 8192 canales, cualquier TP). x y la
// salida bf16 [N][D] (D = hc_count * hidden = 8192), pesos bf16 [D][4], estado bf16 por
// bloque [D][CAP] o [CAP][D] (los tres strides vienen del host). Filas: de 1 a 8 por
// pedido (FMAX); el host rechaza lotes con prefill (esos van por torch, ver
// ple_conv_q4.py) y un pedido con mas de 8 filas es error.
//
// La cuenta (la de upstream, F.conv1d de 4 tomas con dilatacion 3 sobre la historia
// [9 de estado, filas del paso]):
//   h(fila i) = 9 + i en la historia; la toma k (0..3) lee el ancestro a distancia
//   3 (3 - k) del camino de la fila (k = 3 es la fila). Camino: con ``padre`` nulo, la
//   fila anterior (lista); con ``padre``, padre[i] (arbol, -1 = la raiz: la fila 0 sigue
//   en el estado); al salir del paso sigue por la ventana de 9 del estado.
//   acc = fma(w0, h0, fma ... ) en fp32 en el orden k = 0..3 (los productos de dos bf16
//   son exactos en fp32: la suma es la de sk59_emu bit a bit), v = bf16(acc),
//   salida = bf16(v / (1 + exp(-v))) (exp y division de fast-math: 1 ulp de bf16 de
//   tolerancia contra la emulacion).
// Estado: la ventana de 9 que se lee es la de las columnas r..r+8 con r = nacc - 1
// (upstream: rollback de los rechazos) o, con ``ventana``, esas 9 columnas (arbol: el
// camino aceptado ya compactado por el host). Se escriben las columnas
// j < 9 + L - 1 con h(j + 1) (upstream: candidate_state), salvo con el bloque nulo (0),
// que no se escribe (y en decode da salida 0, como upstream; en verificacion upstream la
// calcula con estado 0). Cada hilo lee sus 9 columnas antes de escribir.
#include <stdint.h>
#define FMAX 8
#define VEN 9
#define DIL 3
#define BLOQUE_NULO 0

static __device__ __forceinline__ float sk98_f(unsigned short b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16);
}

// float -> bf16 al par mas cercano (como torch); NaN queda NaN.
static __device__ __forceinline__ unsigned short sk98_bf16(float x) {
    const unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<unsigned short>((u >> 16) | 64u);
    return static_cast<unsigned short>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

extern "C" __global__ void __launch_bounds__(128)
sk98_ple_conv(const unsigned short* x, long long sx,          // [N][D]
              unsigned short* out, long long so,              // [N][D]
              unsigned short* est, long long sb, long long sd, long long sc,
              const unsigned short* w,                         // [D][4]
              const int* qsl,      // [R + 1] inicio de cada pedido; nulo: una fila cada uno
              const int* sidx, int ss,   // [R] bloque del estado (paso ss); 0 = nulo
              const int* nacc,     // [R] aceptados del paso anterior; nulo: r = 0
              const int* ventana,  // [R][9] columnas de la ventana; nulo: r..r+8
              const int* padre,    // [N] padre de cada fila en el paso; nulo: lista
              const unsigned char* inicial,   // [R] hay estado previo; nulo: si
              int R, int D, int MAXL)
{
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= D || r >= R) return;
    const int q0 = qsl ? __ldg(qsl + r) : r;
    const int L = qsl ? min(__ldg(qsl + r + 1) - q0, FMAX) : 1;
    if (L <= 0) return;
    const int s = __ldg(sidx + static_cast<long long>(r) * ss);
    const bool valido = s != BLOQUE_NULO;
    const bool con_estado = valido && (inicial == nullptr || __ldg(inicial + r) != 0);

    unsigned short hb[VEN + FMAX];
    unsigned short* eb = est + static_cast<long long>(valido ? s : 0) * sb
                       + static_cast<long long>(c) * sd;
    const int off = nacc ? min(max(__ldg(nacc + r) - 1, 0), MAXL - 1) : 0;
#pragma unroll
    for (int j = 0; j < VEN; ++j) {
        const int col = off + (ventana ? __ldg(ventana + r * VEN + j) : j);  // [arbol] relativa
        hb[j] = con_estado ? eb[static_cast<long long>(col) * sc] : 0;
    }
#pragma unroll
    for (int i = 0; i < FMAX; ++i)
        hb[VEN + i] = i < L ? __ldg(x + static_cast<long long>(q0 + i) * sx + c) : 0;

    float w0, w1, w2, w3;
    const unsigned short* wp = w + 4 * c;
    if ((reinterpret_cast<uintptr_t>(wp) & 7u) == 0) {
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wp));
        w0 = sk98_f(static_cast<unsigned short>(wv.x & 0xffffu));
        w1 = sk98_f(static_cast<unsigned short>(wv.x >> 16));
        w2 = sk98_f(static_cast<unsigned short>(wv.y & 0xffffu));
        w3 = sk98_f(static_cast<unsigned short>(wv.y >> 16));
    } else {
        w0 = sk98_f(__ldg(wp)); w1 = sk98_f(__ldg(wp + 1));
        w2 = sk98_f(__ldg(wp + 2)); w3 = sk98_f(__ldg(wp + 3));
    }
    // decode (nacc nulo): con el bloque nulo la salida es 0 (upstream la multiplica por
    // valid_state); en verificacion se calcula con estado 0 (upstream: valid_tokens).
    const bool salida_cero = !valido && nacc == nullptr;
#pragma unroll
    for (int i = 0; i < FMAX; ++i) {
        if (i >= L) break;
        float t0, t1, t2;
        if (padre == nullptr) {
            t0 = sk98_f(hb[i]);
            t1 = sk98_f(hb[i + DIL]);
            t2 = sk98_f(hb[i + 2 * DIL]);
        } else {
            // arbol: el camino por los padres (la fila 0 sigue en la ventana)
            int h = VEN + i, lugar[3];
#pragma unroll
            for (int k = 2; k >= 0; --k) {
#pragma unroll
                for (int p = 0; p < DIL; ++p)
                    h = h > VEN ? h - __ldg(padre + q0 + h - VEN) : max(h - 1, 0);  // [arbol] salto
                lugar[k] = h;
            }
            t0 = sk98_f(hb[lugar[0]]);
            t1 = sk98_f(hb[lugar[1]]);
            t2 = sk98_f(hb[lugar[2]]);
        }
        float acc = 0.f;
        acc = __fmaf_rn(w0, t0, acc);
        acc = __fmaf_rn(w1, t1, acc);
        acc = __fmaf_rn(w2, t2, acc);
        acc = __fmaf_rn(w3, sk98_f(hb[VEN + i]), acc);
        const float v = sk98_f(sk98_bf16(acc));
        const float y = __fdividef(v, 1.f + __expf(-v));
        out[static_cast<long long>(q0 + i) * so + c] = salida_cero ? 0 : sk98_bf16(y);
    }
    if (!valido) return;
#pragma unroll
    for (int j = 0; j < VEN + FMAX - 1; ++j)
        if (j < VEN + L - 1) eb[static_cast<long long>(j) * sc] = hb[j + 1];
}
