// SK-95: la seleccion de bloques del indexador QSA del Qwen4 (los k mayores de las primeras
// largos[f] columnas de cada fila), determinista y sin ordenar la fila. Reemplaza a topk_estable
// (ops/qsa.py: torch.sort estable de las 32768 columnas, DECISIONES 56 y 57) con el MISMO resultado
// bit a bit; persistent_topk de vLLM (csrc/libtorch_stable/persistent_topk.cuh) no se toca: reparte
// los empates del umbral con atomicAdd(&sFIN, -1) y el conjunto elegido cambia de una pasada a otra.
//
// Especificacion bit a bit: tools/idiotsavant/qwen4/sk95_emu.py (y topk_estable).
//
// FORMA
//   entrada: logits [filas][ld] float32, leidos como uint32 (solo bits); las columnas >= largo no se
//            leen (el indexador no las escribe: son memoria sin inicializar).
//            largos [filas] int32 (visible_blocks); n = min(max(largo, 0), columnas).
//   salida:  sal [filas][ld_sal] int32, k entradas por fila:
//            n <= k: 0, 1, ..., n-1 y despues -1 (sin leer los logits).
//            n >  k: los k indices de mayor valor, empate por indice menor, en orden creciente.
//   Orden de los valores (el de torch.sort estable descendente): -0.0 igual a +0.0; NaN por encima de
//   +inf (todos los NaN iguales entre si); -inf es un valor como cualquiera.
//   k de 1 a lo que se quiera (la QSA usa 512); columnas y ld sin tope propio.
//
// GRILLA: un bloque de 512 hilos (16 warps) por fila. Sin memoria global de trabajo.
//   1) Umbral por conteo (radix select de 3 pasadas sobre la clave de 32 bits: bits 31-21, 20-10 y
//      9-0): cada pasada cuenta en shared, por cubeta, los valores cuyo prefijo ya fijado coincide
//      (__match_any_sync: el lider de cada grupo de lanes con la misma cubeta suma popc con
//      atomicAdd en shared; con muchos empates en 0.0 un solo atomico por warp). Los conteos son
//      enteros: el resultado no depende del orden de llegada. Despues cada hilo suma sus cubetas
//      (4 u 2, contiguas), un scan de bloque da cuantos hay por encima y el unico hilo cuyo rango
//      contiene el k-esimo fija la cubeta y descuenta los de encima. Al final: U, la clave del
//      k-esimo, y r, cuantos iguales a U entran (1..los que hay).
//   2) Salida en orden de indice: por tramos de 512 columnas, ballot de "igual a U" -> su rango
//      entre los iguales (los de tramos anteriores + warps anteriores + lanes anteriores); entra la
//      columna si su clave es > U o si es = U con rango < r; ballot de "entra" -> su lugar en la
//      salida, igual. Exactamente k entran; se corta al llegar a k.
//
// Sin punto flotante: la clave sale de los bits (orden de float32 en enteros).
//
// PTX-FP sk95_qsa_topk: aritmetica=0 conversion=0 movimiento=0
// SASS-FP sk95_qsa_topk: aritmetica=0 conversion=0
#include <stdint.h>

#define HILOS 512
#define WARPS 16
#define CUBETAS 2048
#define TODOS 0xffffffffu

// Clave de 32 bits con el orden de los float32 (mayor valor, mayor clave).
__device__ __forceinline__ unsigned clave(unsigned b)
{
    if (b == 0x80000000u) b = 0u;                                  // -0.0 como +0.0
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;       // NaN: arriba de todo
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

extern "C" __global__ void __launch_bounds__(HILOS)
sk95_qsa_topk(const unsigned* __restrict__ logits, const int* __restrict__ largos,
              int* __restrict__ sal, int columnas, int ld, int ld_sal, int k)
{
    __shared__ int hist[CUBETAS];
    __shared__ int suma_a[WARPS];
    __shared__ int suma_b[WARPS];
    __shared__ int s_cubeta, s_encima;

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const unsigned menores = (1u << lane) - 1u;
    const unsigned* x = logits + (size_t)blockIdx.x * (size_t)ld;
    int* out = sal + (size_t)blockIdx.x * (size_t)ld_sal;
    int n = largos[blockIdx.x];
    n = n < 0 ? 0 : (n > columnas ? columnas : n);

    if (n <= k) {
        for (int j = tid; j < k; j += HILOS) out[j] = j < n ? j : -1;
        return;
    }

    // 1) umbral
    unsigned prefijo = 0u, mascara = 0u;
    int resta = k;
    const bool x_al16 = (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
    const int n4 = x_al16 ? (n & ~3) : 0;
#pragma unroll 1
    for (int pasada = 0; pasada < 3; ++pasada) {
        const int corr = pasada == 0 ? 21 : (pasada == 1 ? 10 : 0);
        const unsigned m = pasada == 2 ? 0x3ffu : 0x7ffu;
        const int por = (int)(m + 1u) / HILOS;
        *reinterpret_cast<uint4*>(&hist[tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        if (n4 > 0) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x);
            const int nv = n4 >> 2;
            for (int base = 0; base < nv; base += HILOS) {
                const int iv = base + tid;
                const bool ok = iv < nv;
                const uint4 v4 = ok ? __ldg(x4 + iv) : make_uint4(0u, 0u, 0u, 0u);
                const unsigned vs[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    int c = -1;
                    if (ok) {
                        const unsigned kv = clave(vs[e]);
                        if ((kv & mascara) == prefijo) c = (int)((kv >> corr) & m);
                    }
                    const unsigned grupo = __match_any_sync(TODOS, c);
                    if (c >= 0 && lane == __ffs(grupo) - 1) atomicAdd(&hist[c], __popc(grupo));
                }
            }
        }
        for (int base = n4; base < n; base += HILOS) {
            const int i = base + tid;
            int c = -1;
            if (i < n) {
                const unsigned kv = clave(__ldg(x + i));
                if ((kv & mascara) == prefijo) c = (int)((kv >> corr) & m);
            }
            const unsigned grupo = __match_any_sync(TODOS, c);
            if (c >= 0 && lane == __ffs(grupo) - 1) atomicAdd(&hist[c], __popc(grupo));
        }
        __syncthreads();
        const int b0 = tid * por;
        int mia = 0;
        for (int j = 0; j < por; ++j) mia += hist[b0 + j];
        int inc = mia;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(TODOS, inc, d);
            if (lane >= d) inc += v;
        }
        if (lane == 31) suma_a[w] = inc;
        __syncthreads();
        int antes = 0, total = 0;
#pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            const int v = suma_a[j];
            total += v;
            antes += j < w ? v : 0;
        }
        const int encima = total - (antes + inc);
        if (encima < resta && resta <= encima + mia) {
            int c = encima;
            for (int j = por - 1; j >= 0; --j) {
                const int h = hist[b0 + j];
                if (c + h >= resta) {
                    s_cubeta = b0 + j;
                    s_encima = c;
                    break;
                }
                c += h;
            }
        }
        __syncthreads();
        prefijo |= (unsigned)s_cubeta << corr;
        mascara |= m << corr;
        resta -= s_encima;
        __syncthreads();
    }

    // 2) salida en orden de indice (vectorizado uint4 __ldg: 4 elem/hilo, 1 barrera por 1024 elem)
    int lleva_eq = 0, lleva_sal = 0;
    if (n4 > 0) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        const int nv = n4 >> 2;
        for (int base = 0; base < nv && lleva_sal < k; base += HILOS) {
            const int iv = base + tid;
            unsigned eq_m = 0u, gt_m = 0u;
            if (iv < nv) {
                const uint4 v4 = __ldg(x4 + iv);
                const unsigned vs[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const unsigned kv = clave(vs[e]);
                    eq_m |= (unsigned)(kv == prefijo) << e;
                    gt_m |= (unsigned)(kv > prefijo) << e;
                }
            }
            const unsigned pack = ((unsigned)__popc(eq_m) << 16) | (unsigned)__popc(gt_m);
            unsigned inc = pack;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const unsigned v = __shfl_up_sync(TODOS, inc, d);
                if (lane >= d) inc += v;
            }
            if (lane == 31) suma_a[w] = (int)inc;
            __syncthreads();
            unsigned antes_w = 0u, tot_w = 0u;
#pragma unroll
            for (int j = 0; j < WARPS; ++j) {
                const unsigned v = (unsigned)suma_a[j];
                tot_w += v;
                antes_w += j < w ? v : 0u;
            }
            if (tot_w != 0u) {
                const unsigned antes_p = antes_w + (inc - pack);
                const int eq_antes = (int)(antes_p >> 16);
                const int gt_antes = (int)(antes_p & 0xffffu);
                const int eq_ya = min(lleva_eq, resta);
                int lugar = lleva_sal + gt_antes + (min(lleva_eq + eq_antes, resta) - eq_ya);
                int eq_cur = lleva_eq + eq_antes;
                if (eq_m | gt_m) {
                    const int i0 = iv << 2;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const bool is_eq = (eq_m >> e) & 1u;
                        const bool entra = ((gt_m >> e) & 1u) || (is_eq && eq_cur < resta);
                        if (is_eq) ++eq_cur;
                        if (entra && lugar < k) out[lugar++] = i0 + e;
                    }
                }
                const int tot_eq = (int)(tot_w >> 16);
                const int tot_gt = (int)(tot_w & 0xffffu);
                lleva_sal += tot_gt + (min(lleva_eq + tot_eq, resta) - eq_ya);
                lleva_eq += tot_eq;
            }
            __syncthreads();
        }
    }
    for (int base = n4; base < n && lleva_sal < k; base += HILOS) {
        const int i = base + tid;
        bool eq = false, gt = false;
        if (i < n) {
            const unsigned kv = clave(__ldg(x + i));
            eq = kv == prefijo;
            gt = kv > prefijo;
        }
        const unsigned bq = __ballot_sync(TODOS, eq);
        if (lane == 0) suma_a[w] = __popc(bq);
        __syncthreads();
        int antes = 0, tot = 0;
#pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            const int v = suma_a[j];
            tot += v;
            antes += j < w ? v : 0;
        }
        const bool entra = gt || (eq && lleva_eq + antes + __popc(bq & menores) < resta);
        lleva_eq += tot;
        const unsigned bt = __ballot_sync(TODOS, entra);
        if (lane == 0) suma_b[w] = __popc(bt);
        __syncthreads();
        antes = 0;
        tot = 0;
#pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            const int v = suma_b[j];
            tot += v;
            antes += j < w ? v : 0;
        }
        const int lugar = lleva_sal + antes + __popc(bt & menores);
        if (entra && lugar < k) out[lugar] = i;
        lleva_sal += tot;
    }
}
