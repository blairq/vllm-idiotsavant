// SPDX-License-Identifier: Apache-2.0
//
// SK-24bf: copia bf16 de SK-24 (sk24_ar_p2p.cu) para la salida del MoE del Qwen4, que se sirve en bf16.
// SK-24 queda como esta, para la ruta fp16 de la 27B. La usa vllm/idiotsavant/ar_q4.py, y solo con
// VLLM_Q4_AR_MOE_I8=1.
//
// El protocolo es el de SK-24 sin cambios: cada rango ESCRIBE su parte en el buffer de recepcion de la
// otra placa (escrituras P2P "posted"), doble buffer por paridad de epoca, bandera con el numero de epoca
// escrita despues de los datos (con __threadfence_system entre medio) y la epoca en la GPU, asi que el
// mismo lanzamiento grabado en un grafo CUDA sirve para todos los pasos. La grilla tiene que caber entera
// a la vez (los bloques esperan la bandera).
//
// Que cambia contra SK-24:
//   * x y out son bf16. En sk24bf_ar la suma es __hadd2 de bf16 (fma.rn.bf16x2 con 1.0 en sm_86: un solo
//     redondeo, y conmutativa, asi que las dos placas dan lo mismo).
//   * sk24bf_ar_i8: el maximo del grupo se busca en ENTERO (|v| de bf16 son los 15 bits bajos y, sin
//     NaN, el orden de esos enteros es el de los valores), bf16 -> fp32 es un corrimiento, y q sale con
//     cvt.rni.s32 + recorte entero. Solo quedan en punto flotante la escala, v * (1/escala) y la suma.
//   * La escala va en fp32 (4 bytes por 64 valores, +6 % de bytes): con fp16 una escala de un grupo chico
//     (amax < ~7e-6) se iba a subnormal o a cero, y el rango de bf16 no entra en fp16.
//   * El numero de bloques lo elige el lanzador (los mensajes del prefill son de megabytes, no de KB).
//
// Cuenta del camino int8 (la de PN120 con grupo de 64, salvo la escala en fp32):
//   s = max(amax, 1e-20) / 127      q = redondeo_al_par(v / s) en [-127, 127]
//   out = bf16_rn(q0 * s0 + q1 * s1)  con los dos sumandos en ORDEN DE RANGO en las dos placas: cada una
//   recibe los bytes ya cuantizados de la otra y guarda los suyos en "mio", asi que el residuo queda
//   bit a bit igual en las dos.
//
// Buffers (por ranura): [q int8: ngrupos * 64 bytes][escalas fp32: ngrupos * 4 bytes]. Un grupo = 64
// valores = 8 hilos de 16 bytes (carga coalescida); las 4 escalas de un warp van en UNA escritura de 16
// bytes.
//
// Punto flotante que queda (ptx_sin_fp.py): sk24bf_ar, las 4 sumas bf16x2. sk24bf_ar_i8, por hilo: la
// escala (max con el piso, *1/127, reciproco), 8 v*inv con cvt.rni a entero, y la suma: 16 int8 -> fp32
// (I2F), 8 mul + 8 fma y 4 empaques a bf16x2. Las copias de sk24bf_ar van con "#pragma unroll 1": con el
// desenrollado nvcc calculaba las vueltas con una division entera que ptxas pasa a I2F/MUFU.RCP/F2I.
// Medido en las dos 3090 (benchmark_ar_q4.py, aislado): 2048 x 2048 en 422 us con 32 bloques (8: 508,
// 64: 428, 164: 454), contra 766 del cross_device_reduce_1stage sin registrar.
//
// PTX-FP sk24bf_ar: aritmetica=4
// SASS-FP sk24bf_ar: aritmetica=4
// PTX-FP sk24bf_ar_i8: aritmetica=27 conversion=28 movimiento=4
// SASS-FP sk24bf_ar_i8: aritmetica=27 conversion=28

// FORMA-Q4: tp=2 filas=* entrada=bf16 estado=-
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef HILOS
#define HILOS 256
#endif

__device__ __forceinline__ int ld_vol(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ void st_vol(int* p, int v) { asm volatile("st.volatile.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }

// Espera la bandera de la otra placa. Con -DTOPE_ESPERA_NS=N (variante, apagada por defecto) la espera
// tiene tope: pasados N ns del reloj global sin bandera, __trap() y el proceso cae con un error de CUDA
// en vez de quedar colgado (p. ej. si los dos rangos no hacen la misma cantidad de sumas). Sin la
// definicion el PTX es el mismo de antes, bit a bit; la cuenta es entera, no toca el punto flotante.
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

__device__ __forceinline__ uint4 sumar8(uint4 a, uint4 b) {
    uint4 r;
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    __nv_bfloat162* pr = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
    for (int i = 0; i < 4; i++) pr[i] = __hadd2(pa[i], pb[i]);
    return r;
}

// ctl (local): [0] epoca, [1] bloques que terminaron de escribir, [2] bloques que terminaron
extern "C" __global__ void __launch_bounds__(HILOS)
sk24bf_ar(const uint4* __restrict__ x, uint4* __restrict__ out, int n16,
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
    for (int i = i0; i < n16; i += paso) dst[i] = x[i];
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
    for (int i = i0; i < n16; i += paso) out[i] = sumar8(x[i], src[i]);

    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(ctl + 2, 1) == (int)gridDim.x - 1) {
        ctl[2] = 0;
        st_vol(ctl, e + 1);
    }
}

#define G 64

__device__ __forceinline__ unsigned shx8u(unsigned v, int m) { return __shfl_xor_sync(0xffffffffu, v, m, 8); }

extern "C" __global__ void __launch_bounds__(HILOS)
sk24bf_ar_i8(const uint4* __restrict__ x, uint4* __restrict__ out, int ngrupos, int rank,
             const unsigned char* rx_local, unsigned char* rx_peer, int maxbytes,
             unsigned char* mio, const int* flag_local, int* flag_peer, int* ctl)
{
    __shared__ int e_s;
    if (threadIdx.x == 0) e_s = ld_vol(ctl);
    __syncthreads();
    const int e = e_s, slot = e & 1;
    const unsigned lane = threadIdx.x & 31u, sub = lane & 7u;
    const int gw = (blockIdx.x * HILOS + threadIdx.x) >> 3;
    const int pasog = (gridDim.x * HILOS) >> 3;
    const size_t nq = (size_t)ngrupos * G;
    unsigned char* dq = rx_peer + (size_t)slot * maxbytes;
    float* ds = reinterpret_cast<float*>(dq + nq);
    float* ms = reinterpret_cast<float*>(mio + nq);
    const int ngr4 = (ngrupos + 3) & ~3;

    // 1) cuantizar (8 hilos por grupo) y mandar a la otra placa; copia propia en "mio"
    for (int gi = gw; gi < ngr4; gi += pasog) {
        const bool vale = gi < ngrupos;
        const int gc = vale ? gi : 0;
        const uint4 u = x[(size_t)gc * 8 + sub];
        const unsigned w[4] = {u.x, u.y, u.z, u.w};
        unsigned am = 0;                                   // |bf16| en entero: 15 bits bajos
#pragma unroll
        for (int j = 0; j < 4; j++) am = max(am, max(w[j] & 0x7fffu, (w[j] >> 16) & 0x7fffu));
        am = max(am, shx8u(am, 4)); am = max(am, shx8u(am, 2)); am = max(am, shx8u(am, 1));
        const float s = fmaxf(__uint_as_float(am << 16), 1e-20f) / 127.0f;
        const float inv = 1.0f / s;
        uint2 q;
        unsigned char* qb = reinterpret_cast<unsigned char*>(&q);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float lo = __uint_as_float(w[j] << 16), hi = __uint_as_float(w[j] & 0xffff0000u);
            const int a = min(max(__float2int_rn(lo * inv), -127), 127);
            const int b = min(max(__float2int_rn(hi * inv), -127), 127);
            qb[2 * j] = (unsigned char)a;
            qb[2 * j + 1] = (unsigned char)b;
        }
        if (vale) {
            reinterpret_cast<uint2*>(dq + (size_t)gi * G)[sub] = q;
            reinterpret_cast<uint2*>(mio + (size_t)gi * G)[sub] = q;
        }
        const unsigned sb = __float_as_uint(s);
        const unsigned s0 = __shfl_sync(0xffffffffu, sb, 0), s1 = __shfl_sync(0xffffffffu, sb, 8);
        const unsigned s2 = __shfl_sync(0xffffffffu, sb, 16), s3 = __shfl_sync(0xffffffffu, sb, 24);
        if (lane == 0) {
            const int g0 = gi;
            if (g0 + 3 < ngrupos) {
                const uint4 pk = make_uint4(s0, s1, s2, s3);
                *reinterpret_cast<uint4*>(ds + g0) = pk;
                *reinterpret_cast<uint4*>(ms + g0) = pk;
            } else {
                const unsigned sv[4] = {s0, s1, s2, s3};
                for (int k = 0; k < 4 && g0 + k < ngrupos; k++) {
                    ds[g0 + k] = __uint_as_float(sv[k]);
                    ms[g0 + k] = __uint_as_float(sv[k]);
                }
            }
        }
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

    // 2) out = q0*s0 + q1*s1 en orden de RANGO (igual en las dos placas)
    const unsigned char* rq = rx_local + (size_t)slot * maxbytes;
    const float* rs = reinterpret_cast<const float*>(rq + nq);
    for (int gi = gw; gi < ngrupos; gi += pasog) {
        const unsigned char* q0 = (rank == 0 ? mio : rq) + (size_t)gi * G;
        const unsigned char* q1 = (rank == 0 ? rq : mio) + (size_t)gi * G;
        const float f0 = rank == 0 ? ms[gi] : rs[gi];
        const float f1 = rank == 0 ? rs[gi] : ms[gi];
        const uint2 a = reinterpret_cast<const uint2*>(q0)[sub];
        const uint2 b = reinterpret_cast<const uint2*>(q1)[sub];
        const signed char* pa = reinterpret_cast<const signed char*>(&a);
        const signed char* pb = reinterpret_cast<const signed char*>(&b);
        uint4 o;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float r0 = __fmaf_rn((float)pb[2 * j], f1, __fmul_rn((float)pa[2 * j], f0));
            const float r1 = __fmaf_rn((float)pb[2 * j + 1], f1, __fmul_rn((float)pa[2 * j + 1], f0));
            po[j] = __floats2bfloat162_rn(r0, r1);
        }
        out[(size_t)gi * 8 + sub] = o;
    }
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(ctl + 2, 1) == (int)gridDim.x - 1) {
        ctl[2] = 0;
        st_vol(ctl, e + 1);
    }
}
