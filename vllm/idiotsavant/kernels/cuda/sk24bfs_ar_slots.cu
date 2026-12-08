// SPDX-License-Identifier: Apache-2.0
// FORMA-Q4: tp=2 filas=1-63 entrada=bf16 estado=-
//
// SK-24bfs: la suma de los 9 slots del MoE y la suma entre placas en un lanzamiento (VLLM_Q4_SUMA_SLOTS,
// vllm/idiotsavant/suma_slots_q4.py). Copia de SK-24bf (sk24bf_ar_p2p.cu, entrada sk24bf_ar) con la
// suma de moe_sum delante; SK-24bf queda como esta.
//
// FORMA
//   tp:     2 (el protocolo P2P de SK-24bf: grilla entera a la vez, epoca en la GPU, doble buffer)
//   dtype:  c3 bf16 [T, 9, 2048] (salida del Marlin MoE down, ya por los pesos del top-k); out bf16
//   filas:  1 a 63 (el camino exacto de ar_q4; con 64 o mas sigue moe_sum + SK-24bf/i8); pensado 1 a 8
//   estado: el de ar_q4 (epoca, banderas, ranuras), compartido con SK-24bf
//
// Hoy (apagado): moe_sum (vllm::moe::moe_sum_vec_kernel<bf16, 9>) y despues sk24bf_ar:
//
//   y_r[t, j]  = bf16_rn(((0 + c3[t, 0, j]) + c3[t, 1, j]) + ... + c3[t, 8, j])   suma en fp32, en orden
//   out[t, j]  = __hadd2(y_r, y_otro)                                            un redondeo, conmutativa
//
// SK-24bfs hace lo mismo, en el mismo orden y con las mismas instrucciones: los bits salen iguales. Las
// sumas fp32 van en PTX explicito (add.rn.f32, sin .ftz): ptx_lab compila con --use_fast_math y moe_sum
// no lleva FTZ; asi un subnormal se suma igual que en moe_sum. bf16 -> fp32 es un corrimiento y
// fp32 -> bf16 es cvt.rn.bf16x2.f32, como static_cast<bf16> de moe_sum.
//
// Cada hilo hace su tramo de 8 salidas: lee los 9 slots, suma, manda y_r a la otra placa y lo guarda en
// out; despues de la bandera suma out con lo recibido en el MISMO indice (el mismo hilo), sin carreras.
//
// Punto flotante del contrato, por vuelta (8 salidas): 72 add.rn.f32 (desde 0, como moe_sum: ptxas no
// las pliega, 0 + (-0) = +0), 4 cvt bf16x2, las 4 sumas bf16x2 y el 0.f (movimiento). 46 registros.
//
// PTX-FP sk24bfs_ar_slots: aritmetica=76 conversion=4 movimiento=1
// SASS-FP sk24bfs_ar_slots: aritmetica=76 conversion=4

#include <cuda_bf16.h>
#include <stdint.h>

#ifndef HILOS
#define HILOS 256
#endif
#define SLOTS 9
#define HS16 256  // 2048 bf16 = 256 uint4 por fila

__device__ __forceinline__ int ld_vol(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ void st_vol(int* p, int v) { asm volatile("st.volatile.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }

__device__ __forceinline__ void esperar_bandera(const int* f, int v) {
#ifdef TOPE_ESPERA_NS
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (ld_vol(f) != v) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > (unsigned long long)(TOPE_ESPERA_NS)) __trap();
    }
#else
    while (ld_vol(f) != v) { }
#endif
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

// La suma de los 9 slots de la salida i (uint4) de la fila i / 256: la cuenta de moe_sum.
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

// c3: [T, 9, 2048] bf16 contigua; out: [T, 2048] bf16; n16 = T * 256. ctl, ranuras y banderas: las de
// SK-24bf (ar_q4._estado). ctl (local): [0] epoca, [1] bloques que terminaron de escribir, [2] terminaron.
extern "C" __global__ void __launch_bounds__(HILOS)
sk24bfs_ar_slots(const uint4* __restrict__ c3, uint4* __restrict__ out, int n16,
                 const uint4* rx_local, uint4* rx_peer, int maxn16,
                 const int* flag_local, int* flag_peer, int* ctl)
{
    __shared__ int e_s;
    if (threadIdx.x == 0) e_s = ld_vol(ctl);
    __syncthreads();
    const int e = e_s, slot = e & 1;
    const int paso = gridDim.x * HILOS;
    const int i0 = blockIdx.x * HILOS + threadIdx.x;

    uint4* dst = rx_peer + (size_t)slot * maxn16;
#pragma unroll 1
    for (int i = i0; i < n16; i += paso) {
        const uint4 y = slots(c3, i);
        dst[i] = y;
        out[i] = y;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(ctl + 1, 1) == (int)gridDim.x - 1) {
            ctl[1] = 0;
            __threadfence_system();
            st_vol(flag_peer + slot, e + 1);
        }
        esperar_bandera(flag_local + slot, e + 1);
    }
    __syncthreads();
    __threadfence();

    const uint4* src = rx_local + (size_t)slot * maxn16;
#pragma unroll 1
    for (int i = i0; i < n16; i += paso) out[i] = sumar8(out[i], src[i]);

    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(ctl + 2, 1) == (int)gridDim.x - 1) {
        ctl[2] = 0;
        st_vol(ctl, e + 1);
    }
}
