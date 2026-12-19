// SPDX-License-Identifier: Apache-2.0
//
// SK-101: la forma del arbol reducido del Qwen4 elegida en la placa (VLLM_Q4_ARBOL_FORMA,
// vllm/idiotsavant/arbol_runner_q4.py; DECISIONES fila 81, etapa B). Kernel nuevo, solo de la
// opcion: no lo usa la cadena ni el 27B. Corre despues de proponer, fuera del forward: es logica
// de control y lleva coma flotante (softmax de los puntajes del borrador y el valor esperado de
// cada forma), en fp32 y sin atomicos (mismo resultado en cada corrida).
//
// PTX-FP sk101_arbol_forma: aritmetica=151 conversion=5 comparacion=66 movimiento=126
// SASS-FP sk101_arbol_forma: aritmetica=603 conversion=5
//
// Medido con ptx_kernel_q4.py (sm_86, -O3, --use_fast_math; 17-12, una sola entrada y sin
// llamadas; PTX en docs/idiotsavant/qwen4/ptx/sk101_arbol_forma_sm86.ptx), todo f32, nada en
// f64. SASS: FADD 203, FMUL 179, FSETP 102, MUFU.EX2 70, FMNMX 31, FSEL 12, MUFU.RCP 6,
// F2I 4, I2FP 1. Aritmetica: el softmax de los puntajes con la
// temperatura (ex2.approx 22, rcp/div.approx 6, max/min 7, mul/sub/add .ftz 91) y el valor de
// cada forma con redondeo fijado (__fadd_rn / __fmul_rn / __fsub_rn: add.rn 14, mul.rn 9,
// sub.rn 2); comparacion: maximo, alternativo y la forma ganadora (setp 54, selp 12);
// conversion: los tramos (cvt.rzi 4) y NB a float (cvt.rn 1); movimiento: puntajes y tablas F
// y G de la memoria global (ld.global 66), fs/gs compartidos (ld/st.shared 11), ``llegar``
// [KMAX + 1] en memoria local (ld/st.local 15) y mov.f32 34. Punto flotante a proposito: es
// la decision de control (que forma conviene), no el camino del modelo, y su resultado es un
// entero (forma, alternativo, tramos) con el mismo valor en cada corrida.
//
// Un bloque (un warp) por fila r del lote, en la ranura sl = idx[r] del pedido. El hilo s < K
// (paso s del borrador, que propone el nodo s + 1 de la cadena):
//
// - de los puntajes del paso (``_selector_scores`` [r][s][TK], logits del selector sobre sus TK
//   candidatos ``cand`` [sl][s][TK], condicionados al camino que eligio el borrador; con la
//   temperatura del pedido ``temp`` [sl] > 0, softmax(puntaje / temp); con 0, softmax(puntaje))
//   saca p1, la
//   probabilidad del token de la cadena (``draft`` [r][s]), y el alternativo: el candidato de
//   mayor puntaje que no es el de la cadena (el primero en empate; sin ninguno, el de la cadena
//   con p2 = 0), igual que ``arbol_runner_q4.alternativos``; p2 es su probabilidad;
// - tramos: b1 = tramo de p1 y b2 = tramo de q = min(1, p2 / (1 - p1)), calculado como
//   1 / suma de exp((x - x_alt) / T) fuera de la cadena (la aceptacion de la
//   hoja dado que el nodo s + 1 fallo), NB tramos de 1 / NB;
// - f[s] = F[s][b1] y g[s] = G[s][b2] (tablas de la placa; al arrancar, el centro del tramo);
// - escribe alt[sl][s] y banda[sl][s] = b1, banda[sl][K + s] = b2 (los lee la cuenta de SK-102).
//
// El hilo 0, con la base real del paso siguiente (``ncomp`` [sl], num_computed_tokens de la
// placa despues de ``post_update``), valora cada forma t de ``hojas`` [S][2] (nodo de cada hoja,
// -1 sin hoja; la cadena tiene K - hojas nodos):
//
//     llegar[0] = 1, llegar[i] = llegar[i - 1] * f[i - 1]
//     valor = sum(llegar[i], i = 1 .. K - hojas) + sum(llegar[j] * (1 - f[j]) * g[j], hoja j)
//
// y una forma con una hoja j en cierre de grupo de QSA ((base + j + 2) % 4 == 0) no se elige. La
// mayor gana; en empate, la de indice menor (la 0 es la cadena). Escribe forma[sl].
//
// ``medible`` != 0 (VLLM_Q4_ARBOL_RESIDUO, etapa T2) y temperatura > 0: la verificacion p/q del
// bloque se sesga si un nodo entra o sale segun su propio token sorteado o si la hoja cuelga
// segun la suya. Entonces la decision usa solo X_1..X_3 y las distribuciones q_1..q_4: f de los
// pasos 0..2 con p1 realizado, f del paso 3 con el tramo de m1 = max de q, f de los pasos 4..
// con el promedio de la tabla de su posicion, y g con el tramo de m2 / (1 - m1) de la
// distribucion (segundo maximo), no del alternativo. La banda de f escrita sigue siendo la de
// p1 realizado (la cuenta de SK-102 calibra F con ella); la de g, la de m2 / (1 - m1).

#define KMAX 32

extern "C" __global__ void __launch_bounds__(32)
sk101_arbol_forma(const float* scores, const long long* cand, const long long* draft,
                  const int* idx, const int* ncomp, const float* temp, const float* F,
                  const float* G,
                  const int* hojas, int S, int K, int TK, int NB, int medible,
                  long long* alt, int* forma, int* banda)
{
    __shared__ float fs[KMAX];
    __shared__ float gs[KMAX];
    const int r = blockIdx.x;
    const int s = threadIdx.x;
    const int sl = idx[r];
    if (s < K) {
        const float* sc = scores + (static_cast<long long>(r) * K + s) * TK;
        const long long* cd = cand + (static_cast<long long>(sl) * K + s) * TK;
        const long long ch = draft[static_cast<long long>(r) * K + s];
        const float tq = temp[sl] > 0.f ? temp[sl] : 1.f;
        const float inv = 1.f / tq;
        float m = -INFINITY;
        for (int i = 0; i < TK; ++i) m = fmaxf(m, sc[i]);
        float suma = 0.f;
        float s_ch = -INFINITY;
        bool visto = false;
        float s_alt = -INFINITY;
        int i_alt = -1;
        for (int i = 0; i < TK; ++i) {
            const float x = sc[i];
            if (x > -INFINITY) suma += __expf((x - m) * inv);
            if (cd[i] == ch) {
                if (!visto) { s_ch = x; visto = true; }
            } else if (i_alt < 0 || x > s_alt) {
                s_alt = x;
                i_alt = i;
            }
        }
        float p1 = 0.f, p2 = 0.f;
        long long a = ch;
        if (m > -INFINITY && suma > 0.f) {
            if (visto && s_ch > -INFINITY) p1 = __expf((s_ch - m) * inv) / suma;
            if (i_alt >= 0 && s_alt > -INFINITY) {
                p2 = __expf((s_alt - m) * inv) / suma;
                a = cd[i_alt];
            }
        }
        // q = p2 / (1 - p1) = 1 / sum(exp((x_i - s_alt) / T), i fuera de la cadena): sin
        // restar 1 - p1 en fp32 (con p1 cerca de 1, a temperatura baja, se pierden los
        // digitos) y sin subdesborde (el alternativo es el maximo de esos terminos)
        float q = 0.f;
        if (i_alt >= 0 && s_alt > -INFINITY) {
            float otros = 0.f;
            bool salto = false;
            for (int i = 0; i < TK; ++i) {
                if (!salto && visto && cd[i] == ch) { salto = true; continue; }
                if (sc[i] > -INFINITY) otros += __expf((sc[i] - s_alt) * inv);
            }
            q = fminf(1.f, 1.f / otros);
        }
        const int b1 = isfinite(p1) ? max(0, min(static_cast<int>(p1 * NB), NB - 1)) : 0;
        int b2 = isfinite(q) ? max(0, min(static_cast<int>(q * NB), NB - 1)) : 0;
        float fv = F[s * NB + b1];
        if (medible && temp[sl] > 0.f) {
            // [residuo] regla medible: nada de lo sorteado en el paso s >= 3 ni de la
            // hoja. Paso 3 (nodo 4): tramo de m1 = max de q; pasos 4.. (cola): promedio
            // de la tabla de la posicion; g: tramo de m2 / (1 - m1) de la distribucion
            // (segundo maximo), no del alternativo realizado
            int i1 = -1;
            for (int i = 0; i < TK; ++i)
                if (sc[i] > -INFINITY && (i1 < 0 || sc[i] > sc[i1])) i1 = i;
            int i2 = -1;
            for (int i = 0; i < TK; ++i)
                if (i != i1 && sc[i] > -INFINITY && (i2 < 0 || sc[i] > sc[i2])) i2 = i;
            float qm = 0.f;
            if (i2 >= 0) {
                float otros = 0.f;
                for (int i = 0; i < TK; ++i)
                    if (i != i1 && sc[i] > -INFINITY) otros += __expf((sc[i] - sc[i2]) * inv);
                qm = fminf(1.f, 1.f / otros);
            }
            b2 = isfinite(qm) ? max(0, min(static_cast<int>(qm * NB), NB - 1)) : 0;
            if (s == 3) {
                const float m1 = suma > 0.f ? 1.f / suma : 0.f;
                const int bm1 = isfinite(m1) ? max(0, min(static_cast<int>(m1 * NB), NB - 1)) : 0;
                fv = F[s * NB + bm1];
            } else if (s > 3) {
                float acc = 0.f;
                for (int b = 0; b < NB; ++b) acc = __fadd_rn(acc, F[s * NB + b]);
                fv = acc / NB;
            }
        }
        fs[s] = fv;
        gs[s] = G[s * NB + b2];
        alt[static_cast<long long>(sl) * K + s] = a;
        banda[static_cast<long long>(sl) * 2 * K + s] = b1;
        banda[static_cast<long long>(sl) * 2 * K + K + s] = b2;
    }
    __syncthreads();
    if (s != 0) return;
    const long long base = ncomp[sl];
    float llegar[KMAX + 1];
    llegar[0] = 1.f;
    for (int i = 1; i <= K; ++i) llegar[i] = __fmul_rn(llegar[i - 1], fs[i - 1]);
    int mejor = 0;
    float vmejor = -1.f;
    for (int t = 0; t < S; ++t) {
        const int h0 = hojas[2 * t], h1 = hojas[2 * t + 1];
        const int nh = (h0 >= 0) + (h1 >= 0);
        if ((h0 >= 0 && (base + h0 + 2) % 4 == 0) || (h1 >= 0 && (base + h1 + 2) % 4 == 0))
            continue;
        float v = 0.f;
        for (int i = 1; i <= K - nh; ++i) v = __fadd_rn(v, llegar[i]);
        if (h0 >= 0)
            v = __fadd_rn(v, __fmul_rn(__fmul_rn(llegar[h0], __fsub_rn(1.f, fs[h0])), gs[h0]));
        if (h1 >= 0)
            v = __fadd_rn(v, __fmul_rn(__fmul_rn(llegar[h1], __fsub_rn(1.f, fs[h1])), gs[h1]));
        if (v > vmejor) {
            vmejor = v;
            mejor = t;
        }
    }
    forma[sl] = mejor;
}
