// SPDX-License-Identifier: Apache-2.0
//
// SK-24ll: la suma bf16 exacta entre las dos placas (SK-24bf) y la de slots + placas (SK-24bfs) en UN
// solo viaje por P2P, con la bandera dentro de la palabra (VLLM_Q4_AR_LL, vllm/idiotsavant/ar_ll_q4.py).
// Kernel nuevo; SK-24bf y SK-24bfs quedan como estan. La idea (bandera junto al dato, como el protocolo
// LL de NCCL) es conocida; el codigo es propio.
//
// FORMA
//   tp:     2
//   dtype:  sk24ll_ar: x bf16 [T, 2048] -> out bf16 [T, 2048]
//           sk24ll_ar_slots: c3 bf16 [T, 9, 2048] -> out bf16 [T, 2048]
//   filas:  1 a 63 (el camino exacto de ar_q4; con 64 o mas sigue SK-24bf/i8)
//   estado: propio (ar_ll_q4): dos ranuras de lineas por IPC y una epoca POR BLOQUE en la GPU
//
// Protocolo. SK-24bf escribe los datos, hace __threadfence_system, cuenta bloques con un atomico y
// recien ahi escribe una bandera en la otra placa: dos idas por PCIe en serie (datos, despues bandera) y
// la espera de la bandera. Aca cada linea de 16 bytes lleva 8 bytes de datos (4 bf16) y la bandera dos
// veces:
//
//     linea = { d0 (bf16 x2), bandera, d1 (bf16 x2), bandera }      bandera = epoca + 1 (nunca 0)
//
// Se escribe con un solo st.volatile.v4.u32 en la ranura (epoca & 1) de la otra placa y el que recibe lee
// la linea con ld.volatile.v4.u32 hasta que LAS DOS banderas valen epoca + 1. Datos y bandera viajan
// juntos: no hace falta fence ni contador entre bloques, y el que recibe sabe que la linea llego entera.
//
// Palabras partidas. Una escritura P2P de 16 bytes por PCIe NO esta garantizada entera (NCCL apaga LL128
// por PCIe por eso). Lo que si se da por hecho, como hace NCCL LL por PCIe, es que 8 bytes alineados
// llegan enteros: por eso cada mitad de 8 bytes tiene su propia bandera, y una linea partida en dos
// mitades se ve con una bandera vieja y se vuelve a leer. test_ar_ll_q4.py::test_sin_palabras_partidas lo
// prueba en las dos 3090 (miles de lineas escritas mientras la otra placa lee; ninguna mitad aceptada con
// datos de otra epoca). Si 8 bytes no llegaran enteros, este protocolo no sirve y la llave no se usa.
//
// Epoca y reuso de ranuras. Cada bloque guarda su epoca en ctl[blockIdx.x] (memoria local, sin atomicos
// ni banderas cruzadas); la grilla es fija (BLOQUES de ar_ll_q4) para las dos entradas, asi que las dos
// placas, que hacen la misma secuencia de sumas, cuentan lo mismo. La ranura (e & 1) se vuelve a escribir
// en la suma e + 2; para entonces la otra placa ya termino de leerla: la suma e + 1 de esta placa
// termino, y para eso recibio lineas de la suma e + 1 de la otra, que en su stream va despues de que su
// suma e termino entera. Una bandera vieja en la ranura es e - 1 (o anterior, o 0 al arrancar), nunca
// e + 1.
//
// Por que da los mismos bits que SK-24bf / SK-24bfs: la suma es la misma instruccion en el mismo orden.
// sk24ll_ar: out = __hadd2(x_mio, x_otro), un redondeo y conmutativa (las dos placas dan lo mismo), igual
// que sumar8 de SK-24bf. sk24ll_ar_slots: y = bf16_rn(((0 + c3[0]) + c3[1]) + ... + c3[8]) en fp32 con
// add.rn.f32 explicito (sin FTZ, como moe_sum), cvt.rn.bf16x2, y despues el mismo __hadd2; es la funcion
// slots() de SK-24bfs copiada sin cambios.
//
// Punto flotante del contrato, por vuelta (8 salidas): sk24ll_ar, las 4 sumas bf16x2; sk24ll_ar_slots,
// ademas 72 add.rn.f32, 4 cvt bf16x2 y el 0.f (movimiento), como SK-24bfs.
//
// PTX-FP sk24ll_ar: aritmetica=4
// SASS-FP sk24ll_ar: aritmetica=4
// PTX-FP sk24ll_ar_slots: aritmetica=76 conversion=4 movimiento=1
// SASS-FP sk24ll_ar_slots: aritmetica=76 conversion=4

#include <cuda_bf16.h>
#include <stdint.h>

#ifndef HILOS
#define HILOS 256
#endif
#define SLOTS 9
#define HS16 256  // 2048 bf16 = 256 uint4 por fila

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

// Las dos lineas (16 bytes de datos) de la salida i, ya llegadas. Con -DTOPE_ESPERA_NS=N la espera tiene
// tope (__trap()), como en SK-24bf; sin la definicion, espera sin tope.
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

__device__ __forceinline__ float sumar_rn(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ unsigned a_bf16x2(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ uint4 sumar8(uint4 a, uint4 b) {
    uint4 r;
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    __nv_bfloat162* pr = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
    for (int i = 0; i < 4; i++) pr[i] = __hadd2(pa[i], pb[i]);
    return r;
}

// slots() de SK-24bfs, sin cambios: la cuenta de moe_sum de la salida i (uint4) de la fila i / 256.
__device__ __forceinline__ uint4 slots(const uint4* __restrict__ c3, int i) {
    const uint4* p = c3 + (size_t)(i >> 8) * (SLOTS * HS16) + (i & (HS16 - 1));
    uint4 v[SLOTS];
#pragma unroll
    for (int k = 0; k < SLOTS; ++k) v[k] = p[k * HS16];
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
#pragma unroll
    for (int k = 0; k < SLOTS; ++k) {
        const unsigned w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[2 * j] = sumar_rn(acc[2 * j], __uint_as_float(w[j] << 16));
            acc[2 * j + 1] = sumar_rn(acc[2 * j + 1], __uint_as_float(w[j] & 0xffff0000u));
        }
    }
    return make_uint4(a_bf16x2(acc[0], acc[1]), a_bf16x2(acc[2], acc[3]),
                      a_bf16x2(acc[4], acc[5]), a_bf16x2(acc[6], acc[7]));
}

// x: [T, 2048] bf16; out: igual; n16 = T * 256. ll_local / ll_peer: dos ranuras de maxn16 * 2 lineas.
// ctl (local): la epoca de cada bloque.
extern "C" __global__ void __launch_bounds__(HILOS)
sk24ll_ar(const uint4* __restrict__ x, uint4* __restrict__ out, int n16,
          const uint4* ll_local, uint4* ll_peer, int maxn16, int* ctl)
{
    const unsigned e = (unsigned)ctl[blockIdx.x], f = bandera(e);
    const size_t ranura = (size_t)(e & 1u) * 2 * maxn16;
    const int paso = gridDim.x * HILOS;
    const int i0 = blockIdx.x * HILOS + threadIdx.x;

#pragma unroll 1
    for (int i = i0; i < n16; i += paso) mandar(ll_peer + ranura, i, x[i], f);
#pragma unroll 1
    for (int i = i0; i < n16; i += paso) out[i] = sumar8(x[i], recibir(ll_local + ranura, i, f));

    __syncthreads();
    if (threadIdx.x == 0) ctl[blockIdx.x] = (int)(e + 1u);
}

// c3: [T, 9, 2048] bf16 contigua; out: [T, 2048] bf16; n16 = T * 256. Estado: el de sk24ll_ar.
extern "C" __global__ void __launch_bounds__(HILOS)
sk24ll_ar_slots(const uint4* __restrict__ c3, uint4* __restrict__ out, int n16,
                const uint4* ll_local, uint4* ll_peer, int maxn16, int* ctl)
{
    const unsigned e = (unsigned)ctl[blockIdx.x], f = bandera(e);
    const size_t ranura = (size_t)(e & 1u) * 2 * maxn16;
    const int paso = gridDim.x * HILOS;
    const int i0 = blockIdx.x * HILOS + threadIdx.x;

#pragma unroll 1
    for (int i = i0; i < n16; i += paso) {
        const uint4 y = slots(c3, i);
        mandar(ll_peer + ranura, i, y, f);
        out[i] = y;
    }
#pragma unroll 1
    for (int i = i0; i < n16; i += paso) out[i] = sumar8(out[i], recibir(ll_local + ranura, i, f));

    __syncthreads();
    if (threadIdx.x == 0) ctl[blockIdx.x] = (int)(e + 1u);
}
