# SK-95: PTX de la selección de la QSA

Lectura línea por línea del PTX de `vllm/idiotsavant/kernels/cuda/sk95_qsa_topk.cu`
(08-12). El PTX está al lado: `sk95_qsa_topk_sm86.ptx` (931 líneas, sha256
`3aa06772a9727f82…`, fuente `0b1b818cddd33843…`), la salida de
`lanzar_q4.py herramienta ptx_kernel --fondo -- sk95_qsa_topk.cu` sobre `c33a463b02`, sin
tocar (`nvcc -ptx -arch=sm_86 -O3 --use_fast_math`, CUDA 12.8.93).

| | `sk95_qsa_topk` |
| --- | --- |
| registros (`ptxas -v`) | 61 |
| derrame, pila | 0 |
| shared estática | 8.328 B (`hist` 8.192, `suma_a` 64, `suma_b` 64, `s_cubeta`, `s_encima`) |
| punto flotante (PTX y SASS) | 0 (los logits se leen como `u32`) |
| `bar.sync` | 7 en el texto: 4 por pasada del umbral, 2 por tramo de la salida |
| atómicas | `atom.shared.add.u32` (7 copias: el lazo de conteo desenrollado ×4 y su resto) |
| cargas globales | `ld.global.nc.u32` (largos y logits: solo lectura en el kernel) |

## Recorrido

- **46–74, parámetros y largo.** `ld` entra como `s32` a 64 bits (50) y los desplazamientos
  de fila son `mul.lo.s64` (62, 64): sin desborde con 32768 columnas y muchas filas.
  `n = largo < 0 ? 0 : min(largo, columnas)` (69–71). `n > k` va al umbral (`$L__BB0_6`);
  si no, al camino corto.
- **873–925, camino corto (`n <= k`).** Los hilos con `tid >= k` salen (874–875); el resto
  escribe `j < n ? j : -1` en `j = tid, tid+512, …` hasta `k` (desenrollado ×4). No lee los
  logits. Índices `cvt.s64.s32`: sin rangos fuera de la fila.
- **98–150, limpieza de `hist`.** Con 512 hilos, cada uno pone en cero `hist[tid]`,
  `[tid+512]`, `[tid+1024]` y `[tid+1536]` (142–145): las 2048 cubetas, en las tres
  pasadas (la tercera usa 1024; limpiar de más no cambia nada). `bar.sync` en 153 antes de
  contar: **no hay lectura de `hist` sin inicializar**.
- **164–452, conteo.** Trip count uniforme en el bloque (`%r16 = ((n-1) >> 9) + 1`
  tramos; desenrollado ×4 y resto), así que `match.any.sync.b32` con máscara llena (192,
  230, …) lo ejecutan las 32 lanes siempre. Clave (176–184): `-0.0 → 0`, NaN
  (`& 0x7fffffff > 0x7f800000`) a `0xffffffff`, negativos `not`, positivos `| 0x80000000`:
  la de la emulación. Prefijo con `and`/`setp.eq` (185–186), cubeta con `shr`/`and`
  (187–188), `-1` si no coincide o `i >= n`. Líder = lane más baja del grupo (`brev` +
  `bfind.shiftamt`, 196–198) y suma `popc` con `atom.shared.add.u32` (204). **Carreras:**
  las sumas son atómicas y enteras; el resultado no depende del orden.
- **455–523, suma por hilo y scan.** `bar.sync` 455 antes de leer `hist`. Cada hilo suma
  `por` cubetas desde `por * tid` (4 en las dos primeras pasadas, 2 en la tercera: 467–494).
  Scan inclusivo de warp con `shfl.sync.up` y `selp` por lane (500–523).
- **527–615, por encima y cubeta.** La lane 31 de cada warp escribe `suma_a[w]` (527);
  `bar.sync` 531; cada hilo lee las 16 (532–606): total y los warps anteriores (`tid > 32j
  - 1` ⇔ `j < w`; el de `j = 15` usa `tid > 511`, nunca cierto: bien). `encima = total -
  (antes + inc)` (609–610); entra solo el hilo con `encima < resta <= encima + mia`
  (611–615).
- **617–633, la cubeta.** Ese hilo recorre sus cubetas de la mayor a la menor sumando hasta
  alcanzar `resta` y escribe `s_cubeta` y `s_encima` (632–633). Un solo escritor por pasada:
  los rangos `(encima, encima + mia]` de los hilos son disjuntos y cubren `(0, total]`, y
  `1 <= resta <= total` (total = `n > k` en la primera; después, lo que hay en la cubeta
  elegida). **`s_cubeta`/`s_encima` se leen solo después de esa escritura** (636–642).
- **636–647, cierre de la pasada.** `bar.sync` 636, todos leen y actualizan prefijo,
  máscara y `resta`; `bar.sync` 644 antes de la pasada siguiente (que limpia `hist` y vuelve
  a escribir `suma_a`, `s_cubeta`): ninguna lectura pendiente.
- **662–870, salida.** Mismo trip count uniforme; `vote.sync.ballot.b32` con máscara llena
  (691, 779). Lane 0 escribe `popc` en `suma_a[w]` (696), `bar.sync` 699, lectura de las 16
  (700–761). `entra = gt || (eq && popc(bq & menores) + lleva_eq + antes < resta)`
  (762–774). Lane 0 escribe `suma_b[w]` (783), `bar.sync` 786, lectura (787–848). Escribe
  `out[lugar] = i` solo si `entra && lugar < k` (853–862): **sin escrituras fuera de las k
  de la fila**. El lazo sigue mientras `base < n` y `lleva_sal < k` (866–870), los dos
  uniformes. **Carreras entre tramos:** `suma_a` del tramo siguiente se escribe después de
  que todos pasaron el `bar.sync` 786 (las lecturas de `suma_a` son anteriores); `suma_b` del
  siguiente, después del 699 siguiente (las lecturas de `suma_b` son anteriores a llegar
  ahí). Entre la última pasada del umbral y la salida, `suma_a` se leyó antes del 636.

Nada más: sin `call`, sin memoria local, sin conversiones.

## Por qué crece con el largo, y mejora pendiente

Placa (08-12, 8 filas, k 512, en grafo): 516 → 8,1 us; 2732 → 14,2; 8514 → 30,7
(`persistent_topk` 11,5 / 12,1 / 15,3). En el PTX se ve el porqué:

1. **Un bloque por fila:** con 8 filas trabajan 8 de los 82 SM.
2. **La latencia de cada carga se paga en serie.** El lazo de conteo está desenrollado ×4,
   pero cada carga está dentro de su propio bloque condicional (`@%p26 bra`, 173; 211; …)
   y entre una y otra hay un `match.any.sync`: el compilador no adelanta las cargas. Por
   tramo de 512 columnas, una carga de L2 (~0,5 us) por pasada, y son cuatro recorridos
   enteros (tres pasadas y la salida): 8514 columnas = 17 tramos × 4 ≈ 68 cargas en serie
   ≈ 30 us, lo medido.

Mejora pendiente (no hecha; mismos bits, el contrato no cambia), estimada para 8514:

- **Leer una sola vez:** la primera pasada guarda las claves en shared (dinámica, hasta
  ~22.000 claves en 88 KB; más allá, como hoy) y las otras dos pasadas y la salida leen de
  shared: tres de los cuatro recorridos pasan de ~0,5 us a ~0,05 us por tramo. Con las
  cargas de la primera pasada sin condición (índice acotado, valor descartado fuera de
  `n`) y de 128 bits cuando la fila está alineada a 16 bytes (4 claves por hilo, 2048 por
  tramo: 5 tramos), la primera pasada baja de ~8,5 us a ~2,5 us. Estimado: **~5–7 us** a
  8514 (hoy 30,7), por debajo de `persistent_topk`.
- **Dos pasadas en vez de tres** (11 + 11 bits y desempate exacto de los 10 bits bajos
  solo entre los que quedan en la cubeta, con sus claves ya en shared): ahorra una pasada
  de conteo, ~1 us más con las claves en shared; sin shared, ~8 us.
- Con más de un bloque por fila haría falta una suma entre bloques (global y una segunda
  etapa); no hace falta para llegar a la meta.
