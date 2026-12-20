// SPDX-License-Identifier: Apache-2.0
//
// SK-100: la compactacion del arbol reducido del Qwen4 en un lanzamiento (VLLM_Q4_ARBOL con
// hojas, vllm/idiotsavant/arbol_runner_q4.py). Kernel nuevo, solo de la opcion: no lo usa la
// cadena ni el 27B. Reemplaza los ~300 lanzamientos chicos de torch de ``compactar`` (por capa
// de atencion: indices, columnas y copia de la KV int8; por capa del anillo de QSA; los estados
// ocultos; ``pendientes`` y los contadores).
//
// PTX-FP sk100_arbol_copia: 0
//
// Por pedido r (blockIdx.y), con una hoja aceptada (hay[r]) en la fila L[r] y profundidad d[r]:
// cada zona z (blockIdx.x < Z) copia los bytes del token de la fila r*T + L a la de r*T + d.
// Una zona es un pedazo de un cache por token (tabla [Z][7] int64, armada por el host una vez
// y cuando cambia algun puntero):
//
//     base, sm, paso_bloque, off0, paso_token, bs, largo
//
// el token de la fila f esta en la ranura s = sm[f] (sm nulo: s = f) y sus bytes en
// base + (s / bs) * paso_bloque + off0 + (s % bs) * paso_token, ``largo`` bytes. Ranura < 0:
// no se copia. KV int8 (FORMATO_KV.md, sk47-v1): tres zonas por capa (K, V, escalas); anillo de
// QSA: una por capa (token contiguo); estados ocultos: una por tensor (sm nulo).
//
// El bloque x == Z hace lo del paso siguiente para el pedido r, en la ranura sl = idx[r] del
// pedido: ``camino`` [8] = 1..8 con la fila de la hoja en el lugar d - 1, y ``ventana`` [9] =
// 0..8 con 8 + L - d en el ultimo (relativa a nacc - 1 = d); sin hoja, la cadena. Y los
// contadores: cnt[0] += hojas aceptadas, cnt[1] += 1 (el pedido 0).
//
// Sin hoja la zona sale enseguida: el paso sin hoja aceptada no copia nada.

extern "C" __global__ void __launch_bounds__(256)
sk100_arbol_copia(const long long* tabla, int Z,
                  const unsigned char* hay, const long long* L, const long long* d, int T,
                  const int* idx, int* camino, int* ventana, long long* cnt)
{
    const int r = blockIdx.y;
    const int z = blockIdx.x;
    const bool h = hay[r] != 0;
    const long long l = L[r];
    const long long dd = d[r];
    if (z == Z) {
        const int sl = idx[r];
        const int i = threadIdx.x;
        if (i < 8)
            camino[sl * 8 + i] = (h && i == dd - 1) ? static_cast<int>(l) : i + 1;
        if (i < 9)
            ventana[sl * 9 + i] = (i == 8 && h) ? static_cast<int>(8 + l - dd) : i;
        if (i == 0) {
            if (h) atomicAdd(reinterpret_cast<unsigned long long*>(cnt), 1ull);
            if (r == 0) atomicAdd(reinterpret_cast<unsigned long long*>(cnt + 1), 1ull);
        }
        return;
    }
    if (!h) return;
    const long long* e = tabla + 7LL * z;
    unsigned char* base = reinterpret_cast<unsigned char*>(__ldg(e));
    const long long* sm = reinterpret_cast<const long long*>(__ldg(e + 1));
    const long long pb = __ldg(e + 2), off0 = __ldg(e + 3), pt = __ldg(e + 4);
    const long long bs = __ldg(e + 5), largo = __ldg(e + 6);
    const long long fs = static_cast<long long>(r) * T + l;
    const long long fd = static_cast<long long>(r) * T + dd;
    const long long ss = sm ? __ldg(sm + fs) : fs;
    const long long sd = sm ? __ldg(sm + fd) : fd;
    if (ss < 0 || sd < 0) return;
    long long b_s, o_s, b_d, o_d;
    if ((bs & (bs - 1)) == 0) {
        const int sh = __ffsll(bs) - 1;
        const long long mask = bs - 1;
        b_s = ss >> sh; o_s = ss & mask;
        b_d = sd >> sh; o_d = sd & mask;
    } else {
        b_s = ss / bs; o_s = ss % bs;
        b_d = sd / bs; o_d = sd % bs;
    }
    const unsigned char* src = base + b_s * pb + off0 + o_s * pt;
    unsigned char* dst = base + b_d * pb + off0 + o_d * pt;
    const unsigned long long al = reinterpret_cast<unsigned long long>(src) |
                                  reinterpret_cast<unsigned long long>(dst) |
                                  static_cast<unsigned long long>(largo);
    if ((al & 15ull) == 0) {
        const uint4* s16 = reinterpret_cast<const uint4*>(src);
        uint4* d16 = reinterpret_cast<uint4*>(dst);
        for (long long k = threadIdx.x; k < (largo >> 4); k += blockDim.x) d16[k] = s16[k];
    } else if ((al & 3ull) == 0) {
        const unsigned* s4 = reinterpret_cast<const unsigned*>(src);
        unsigned* d4 = reinterpret_cast<unsigned*>(dst);
        for (long long k = threadIdx.x; k < (largo >> 2); k += blockDim.x) d4[k] = s4[k];
    } else {
        for (long long k = threadIdx.x; k < largo; k += blockDim.x) dst[k] = src[k];
    }
}
