// SPDX-License-Identifier: Apache-2.0
//
// SK-96: la suma de BYTES entre las dos placas en un viaje por P2P, para la salida de la tabla de
// n-gramas del Qwen4 (VLLM_Q4_PLE_P2P, vllm/idiotsavant/cruces_q4.py). Reemplaza, con menos de 64 filas,
// el all-reduce int8 generico de ple_i4_q4.buscar (NCCL AllReduce_Sum sobre bytes). Kernel nuevo: SK-24ll
// queda como esta.
//
// FORMA
//   tp:     2
//   dtype:  x bytes [T * 2080] (int8 [T, 16, 128] + S' [T, 16] de 2 bytes, el buffer de
//           ple_i4_q4.salida_y_escala) -> out bytes [T * 2080]
//   filas:  1 a 63 (n16 = T * 130 palabras de 16 bytes)
//   estado: el de ar_ll_q4 (dos ranuras de lineas por IPC y una epoca POR BLOQUE en la GPU), compartido
//           con las dos entradas de SK-24ll: la grilla es la misma (BLOQUES de ar_ll_q4) y las dos placas
//           hacen la misma secuencia de sumas, asi que cuentan lo mismo.
//
// Protocolo: el de SK-24ll, copiado sin cambios (st_linea, ld_linea, recibir, bandera, mandar): cada
// linea de 16 bytes lleva 8 bytes de datos y la bandera (epoca + 1) dos veces, una por mitad de 8 bytes;
// el que recibe relee hasta que las dos banderas son las de su epoca. Ver sk24ll_ar_ll.cu para por que
// una mitad de 8 bytes llega entera y por que la bandera vieja de una ranura nunca es la nueva.
//
// La cuenta: out = x_mio + x_otro BYTE a BYTE con vuelta (modulo 256), que es lo que hace el all-reduce
// SUM de NCCL sobre int8 / uint8. Se hace de a 4 bytes en un registro de 32 bits sin que el acarreo pase
// de un byte al siguiente:
//
//     s = ((a & 0x7f7f7f7f) + (b & 0x7f7f7f7f)) ^ ((a ^ b) & 0x80808080)
//
// (los 7 bits bajos de cada byte se suman sin poder salir del byte; el bit alto es a7 ^ b7 ^ acarreo). Es
// conmutativa: las dos placas dan lo mismo. En el uso real cada fila tiene un solo dueno y la otra placa
// manda ceros, asi que la suma es la parte del dueno; la cuenta no depende de eso.
//
// Sin punto flotante.
//
// PTX-FP sk96_suma_u8: aritmetica=0 conversion=0 movimiento=0
// SASS-FP sk96_suma_u8: aritmetica=0 conversion=0

#include <stdint.h>

#ifndef HILOS
#define HILOS 256
#endif

__device__ __forceinline__ void st_linea(uint4* p, uint4 v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 ld_linea(const uint4* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// Las dos lineas (16 bytes de datos) de la palabra i, ya llegadas. Con -DTOPE_ESPERA_NS=N la espera tiene
// tope (__trap()), como en SK-24ll; sin la definicion, espera sin tope.
__device__ __forceinline__ uint4 recibir(const uint4* src, int i, unsigned f) {
    const uint4* p = src + 2 * (size_t)i;
#ifdef TOPE_ESPERA_NS
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
#endif
    uint4 a, b;
    for (;;) {
        a = ld_linea(p);
        b = ld_linea(p + 1);
        if (a.y == f && a.w == f && b.y == f && b.w == f) break;
#ifdef TOPE_ESPERA_NS
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > (unsigned long long)(TOPE_ESPERA_NS)) __trap();
#endif
    }
    return make_uint4(a.x, a.z, b.x, b.z);
}

// epoca + 1, salteando el 0 (la memoria arranca en ceros) cuando el contador de 32 bits da la vuelta.
__device__ __forceinline__ unsigned bandera(unsigned e) { const unsigned f = e + 1u; return f ? f : 1u; }

__device__ __forceinline__ void mandar(uint4* dst, int i, uint4 v, unsigned f) {
    uint4* p = dst + 2 * (size_t)i;
    st_linea(p, make_uint4(v.x, f, v.y, f));
    st_linea(p + 1, make_uint4(v.z, f, v.w, f));
}

// 4 sumas de bytes con vuelta en un registro, sin acarreo entre bytes.
__device__ __forceinline__ unsigned sumar_bytes(unsigned a, unsigned b) {
    return ((a & 0x7f7f7f7fu) + (b & 0x7f7f7f7fu)) ^ ((a ^ b) & 0x80808080u);
}

// x: n16 palabras de 16 bytes; out: igual. ll_local / ll_peer: dos ranuras de maxn16 * 2 lineas.
// ctl (local): la epoca de cada bloque.
extern "C" __global__ void __launch_bounds__(HILOS)
sk96_suma_u8(const uint4* __restrict__ x, uint4* __restrict__ out, int n16,
             const uint4* ll_local, uint4* ll_peer, int maxn16, int* ctl)
{
    const unsigned e = (unsigned)ctl[blockIdx.x], f = bandera(e);
    const size_t ranura = (size_t)(e & 1u) * 2 * maxn16;
    const int paso = gridDim.x * HILOS;
    const int i0 = blockIdx.x * HILOS + threadIdx.x;

#pragma unroll 1
    for (int i = i0; i < n16; i += paso) mandar(ll_peer + ranura, i, x[i], f);
#pragma unroll 1
    for (int i = i0; i < n16; i += paso) {
        const uint4 a = x[i], b = recibir(ll_local + ranura, i, f);
        out[i] = make_uint4(sumar_bytes(a.x, b.x), sumar_bytes(a.y, b.y),
                            sumar_bytes(a.z, b.z), sumar_bytes(a.w, b.w));
    }

    __syncthreads();
    if (threadIdx.x == 0) ctl[blockIdx.x] = (int)(e + 1u);
}
