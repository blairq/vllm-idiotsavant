// SPDX-License-Identifier: Apache-2.0
//
// SK-102: aplicar y contar la forma del arbol reducido del Qwen4 elegida en la placa por SK-101
// (VLLM_Q4_ARBOL_FORMA, vllm/idiotsavant/arbol_runner_q4.py; DECISIONES fila 81, etapa B).
// Kernels nuevos, solo de la opcion: no los usa la cadena ni el 27B. Enteros.
//
// PTX-FP sk102_arbol_aplicar: 0
// PTX-FP sk102_arbol_cuenta: 0
//
// sk102_arbol_aplicar: en ``armar``, antes del forward de un paso de verificacion uniforme
// (T filas por pedido) y elegible. Un bloque por pedido r < P, hilo f < T. Para r < R, con la
// forma t = forma[idx[r]] (la que dejo SK-101 al proponer): ``padre`` [r][f], ``salto``
// [r*T + f] y ``retro`` [r*T + f] de las tablas de la forma; en una hoja (retro > 0) el token de
// entrada es alt[sl][padre] (el alternativo del paso del borrador de su padre) o, con
// ``espejo``, el de la fila de la cadena de su profundidad (padre + 1; esas filas no se
// escriben aca). Para R <= r < P (filas de un paso anterior que este no cubre): la cadena.
// Sin leer nada en el host: la CPU no sabe que forma se eligio.
//
// sk102_arbol_cuenta: despues de aceptar, un hilo por pedido r. Con la forma t del pedido, los
// tokens del paso num[r] y la hoja aceptada (hay[r], profundidad d[r]): k = num - 1 - hay nodos
// de la cadena aceptados. Contadores int64 (``cnt``):
//
//   [0, K*NB)          f propuestos: nodo i de la cadena al que se llego (i <= k + 1), tramo b1
//   [K*NB, 2*K*NB)     f aceptados (i <= k)
//   [2*K*NB, 3*K*NB)   g evaluadas: hoja en el nodo j == k (se llego a j y j + 1 fallo), tramo b2
//   [3*K*NB, 4*K*NB)   g aceptadas
//   [4*K*NB, +2*S)     por forma: pedidos-paso y tokens
//   [4*K*NB + 2*S, +3) hojas propuestas, evaluadas, aceptadas

extern "C" __global__ void __launch_bounds__(32)
sk102_arbol_aplicar(const int* forma, const int* idx, int R, int T,
                    const int* tpadre, const int* tsalto, const long long* tretro,
                    const long long* alt, int K, int espejo,
                    int* padre, int* salto, long long* retro, int* input_ids)
{
    const int r = blockIdx.x;
    const int f = threadIdx.x;
    if (f >= T) return;
    const long long fila = static_cast<long long>(r) * T + f;
    if (r >= R) {
        padre[fila] = f - 1;
        salto[fila] = 1;
        retro[fila] = 0;
        return;
    }
    const int sl = idx[r];
    const int t = forma[sl];
    const int p = tpadre[t * T + f];
    const long long re = tretro[t * T + f];
    padre[fila] = p;
    salto[fila] = tsalto[t * T + f];
    retro[fila] = re;
    if (re > 0)
        input_ids[fila] = espejo ? input_ids[static_cast<long long>(r) * T + p + 1]
                                 : static_cast<int>(alt[static_cast<long long>(sl) * K + p]);
}

extern "C" __global__ void __launch_bounds__(32)
sk102_arbol_cuenta(const int* forma, const int* idx, int R, const int* banda,
                   const int* hojas, const int* num, const unsigned char* hay,
                   const long long* d, int K, int NB, int S, long long* cnt)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    unsigned long long* c = reinterpret_cast<unsigned long long*>(cnt);
    const int sl = idx[r];
    const int t = forma[sl];
    const int* b = banda + static_cast<long long>(sl) * 2 * K;
    const int h0 = hojas[2 * t], h1 = hojas[2 * t + 1];
    const int nh = (h0 >= 0) + (h1 >= 0);
    const int n = num[r];
    const bool h = hay[r] != 0;
    const int k = n - 1 - (h ? 1 : 0);
    const int KN = K * NB;
    for (int i = 1; i <= K - nh && i <= k + 1; ++i) {
        atomicAdd(c + (i - 1) * NB + b[i - 1], 1ull);
        if (i <= k) atomicAdd(c + KN + (i - 1) * NB + b[i - 1], 1ull);
    }
    const int hs[2] = {h0, h1};
    for (int u = 0; u < 2; ++u) {
        const int j = hs[u];
        if (j < 0) continue;
        atomicAdd(c + 4 * KN + 2 * S, 1ull);
        if (j != k) continue;
        atomicAdd(c + 2 * KN + j * NB + b[K + j], 1ull);
        atomicAdd(c + 4 * KN + 2 * S + 1, 1ull);
        if (h && d[r] - 1 == j) {
            atomicAdd(c + 3 * KN + j * NB + b[K + j], 1ull);
            atomicAdd(c + 4 * KN + 2 * S + 2, 1ull);
        }
    }
    atomicAdd(c + 4 * KN + 2 * t, 1ull);
    atomicAdd(c + 4 * KN + 2 * t + 1, static_cast<unsigned long long>(n));
}
