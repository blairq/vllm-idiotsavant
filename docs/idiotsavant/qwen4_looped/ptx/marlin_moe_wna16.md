# Marlin MoE de vLLM tal como corre en el Qwen4: revisión del PTX

Revisión del 2026-12-08. Solo CPU: nada de esto se midió en la placa. Lo que es cuenta
o estimación va rotulado como tal.

## Qué se revisó

- Instancia: `marlin_moe_wna16::Marlin<kS8, kU4B8, kBFloat16, kBFloat16, 128, 1, 8, 4,
  false, 4, 8, false>` (activación int8, peso uint4 con sesgo 8, salida y escala bf16,
  128 hilos, bloque de 16 filas, mosaico de 128 columnas de N y 64 de K, 4 etapas de
  `cp.async`, grupo de 128). Es la de grilla 328x1x1 del perfil (80 llamadas por paso).
- Fuentes: las del árbol instalado (`csrc/libtorch_stable/moe/marlin_moe_wna16/` y
  `csrc/libtorch_stable/quantization/marlin/`), sin tocar.
- Herramienta: `tools/idiotsavant/qwen4_looped/ptx_marlin_moe.py`, por el panel
  (`lanzar_q4.py herramienta ptx_marlin_moe --tope 3600 --fondo`). Salidas en
  `datos/t/ptx_marlin/`.
- Opciones: `nvcc` 12.8.93, `-O3 -DNDEBUG`, `-std=c++17`, `-DENABLE_FP8`,
  `-static-global-template-stub=false`, sin `--use_fast_math`.
- PTX: `datos/t/ptx_marlin/marlin_moe_wna16_sm86.ptx`, 4480 líneas, la entrada de la 16
  a la 4480, sha256 `e79ccf4c82843555cb3eccbf6f87eb45d3fcf0b43c90138618df2ce606e5aa8d`.
  Los números de línea de esta nota son de ese archivo. `anotado_sm86.txt` trae cada
  línea con su línea de `marlin_template.h`.

## Qué binario hay en la biblioteca

Filas de la corrida:

- La `.so` instalada (`vllm/_moe_C_stable_libtorch.abi3.so`, del wheel precompilado)
  trae esta función compilada para sm_80 y para sm_120. No hay binario sm_86 de ella.
- El SASS sm_80 de la biblioteca es igual al compilado acá: 3656 instrucciones, las
  3656 líneas iguales, 109 registros, sin pila ni derrames.
- El PTX compute_80 embebido en la biblioteca es igual al compilado acá (3364 líneas).
  La cabecera del embebido dice `.version 9.0` y la nuestra `.version 8.7`: otro
  compilador, mismo cuerpo.
- PTX para compute_80 y compute_86: iguales. Con `-O3` y con `-O2 -g`: iguales.
- SASS sm_86 contra sm_80, compilados acá: mismas 3656 instrucciones y 109 registros.
  Cambian 16 `I2F` por `I2FP.F32.S32` (la misma conversión con otra codificación) y 3
  `IMAD.MOV.U32` por `NOP`. Para este kernel sm_80 y sm_86 son equivalentes: compilar
  para sm_80 no deja sin usar ninguna instrucción de la 3090.
- sm_120 tiene 2872 instrucciones porque es otro código, no otra máquina: 8 `IMMA` en
  vez de 32, 4 `LDSM` en vez de 10 y 32 `LDGSTS` en vez de 43, o sea el lazo de 4
  etapas sin desenrollar. Además usa `HADD2.BF16`, `HMUL2.BF16` y `ATOM.E.ADD.BF16x2`
  donde sm_80 emula con `HFMA2.BF16` y lazos de `CAS`; eso está en la escritura y en
  el camino atómico, no en el lazo caliente. La `mma` es la misma
  (`IMMA.16832.S8.S8.SAT`).

Qué binario carga el driver en la 3090 no se puede ver desde CPU. Sin ELF sm_86, las
opciones son el ELF sm_80 o el PTX compute_80, y los dos dan el mismo código.

## Cuentas

2922 instrucciones PTX; 2184 dentro del lazo principal (L3, 1060-4474).

| tipo | total | en L3 |
|---|---|---|
| `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite` | 32 | 32 |
| `ldmatrix` | 10 | 9 |
| `cp.async` (16 B salvo 4 de 4 B) | 47 | 31 |
| `ld.global` | 39 | 32 |
| `st.global` | 35 | 29 |
| `ld.shared` | 107 | 86 |
| `st.shared` | 50 | 41 |
| `bar.sync` | 38 | 25 |
| `atom` / `red` | 18 | 18 |
| `fence` | 1 | 1 |
| `cvt.rn.f32.s32` | 16 | 16 |
| `mul.f32` / `add.f32` / `fma.rn.bf16x2` | 16 / 32 / 32 | 16 / 32 / 32 |

La herramienta no cuenta las instrucciones escritas en una sola línea entre llaves:
faltan en la tabla 68 `cvt.rn.bf16.f32` y los `mov.b32` que arman pares. Ninguna está
en el tramo de las `mma`.

De las 2184 del lazo, lo que se ejecuta por pasada en nuestro caso es el tramo
1060-1916 (unas 600 instrucciones por hilo, 32 `mma`). El resto es cierre de corte,
caminos que nuestras banderas no toman (reducción en fp16, suma atómica, sesgo) y el
arranque del corte siguiente.

## Tramos

| líneas PTX | fuente | qué hace |
|---|---|---|
| 50-129 | 251-463 | Parámetros y partición: bloques MoE (`npp/16`, 85-89), mosaicos de K y N (90-97), `gridDim` (98), parte 1 y parte 2 (99-110), vueltas por bloque (113-119) |
| 131-261 | 466-563, 647-663 | Primer corte: experto del bloque (156), ids de fila por `cp.async` (182), cuenta de filas válidas con `redux.sync` (212), peso top-k (234), 3 `bar.sync` |
| 265-632 | 566-614 | Cuántos bloques comparten el corte y qué lugar ocupa este (`slice_count` en `%r3159`, `slice_idx` en `%r3158`); puesta a cero de C (solo con suma atómica) y arranque del candado (632, hilo 0) |
| 635-775 | 617-658 | Paso al experto siguiente; escala de la activación por fila a shared (767) |
| 778-1023 | 665-1121, 1931-1946 | Índices; tres primeras etapas de la tubería: por etapa 16 B de A (solo filas válidas), 2 x 16 B de B por hilo y 16 B de escalas (hilos 0-15); `wait_group 2`, `bar.sync`, primer `ldmatrix` |
| 1028-1058 | 816, 926-930 | Punteros fijos y los 16 acumuladores enteros en cero |
| 1060-1916 | 1949-1984 | Lazo caliente, 4 etapas desenrolladas. Cada etapa: traer la etapa +3 (1107-1123), `commit`, `wait_group 2`, `bar.sync` (1138-1145), desempaquetar 4 palabras de pesos (9 operaciones enteras por palabra, 1146-1163), 8 `mma` (4 desde cero y 4 encadenadas), `ldmatrix` y `ld.shared.v4` de la etapa siguiente, y 16 `mad.lo.s32` que suman el parcial por la escala del grupo (1236-1243) |
| 1921-1978 | 2008-2056 | Fin del corte de este bloque: cada acumulador entero pasa a fp32 (`cvt.rn.f32.s32`) y se multiplica por la escala de la activación de su fila |
| 1980-2008 | 2058-2078 | `wait_group 0`; sesgo a shared si hay |
| 2010-2031 | 185-197, 2162-2164 | Candado: el hilo 0 gira en `ld.global.acquire.gpu` (2022) hasta que el contador vale su `slice_idx` (2025); `bar.sync` |
| 2034-2173 | 1722-1761 | Reducción global en fp32: si no es el primero lee `C_tmp` (4 `ld.global.v4`) y suma `add.f32`; si no es el último escribe `C_tmp` (4 `st.global.v4`) |
| 2175-2672 | 1606-1699 | Reducción global en fp16. No es nuestro camino (`use_fp32_reduce=True`) |
| 2675-2689, 3264-3276 | 201-213, 2170 | Soltar el candado: `bar.sync`; hilo 0: `fence.acq_rel.gpu` y `red ... add 1`, o un 0 si es el último |
| 2692-2737 | 2173-2183 | Sesgo; espera del camino atómico. No es nuestro camino |
| 2740-3559 | 1766-1907 | Escritura, solo el último bloque del corte: fp32 a bf16, a shared, `bar.sync`, por el peso top-k si corresponde (`fma.rn.bf16x2`), y `st.global.v4` sobre C. Los lazos de `atom.global.cas` son de la suma atómica |
| 3562-4470 | 2187-2237 | Corte siguiente: repite experto, ids, partición y arranque de la tubería |
| 4473-4477 | 1950, 2237 | Vuelta y `ret` |

`thread_block_reduce` (fuente 1535-1594) no deja código: con 128 hilos y mosaico de 128
no hay reducción dentro del bloque.

## Determinismo

Con las mismas entradas el resultado es el mismo bit a bit:

- La partición sale de `npp` (85), `gridDim` (98), K y N (90-97) y el número de bloque
  (120). Nada de eso depende del orden de llegada.
- La suma entre bloques tiene orden fijo: cada bloque espera a que el contador valga
  su `slice_idx` (2022-2026) y suma `C_tmp + propio` (2058-2064). Es una cadena 0, 1,
  2, ...
- `C_tmp` no se lee sin barrera: el que escribe hace `bar.sync` (2679), `fence` (3268)
  y recién entonces sube el contador (3273); el que lee esperó ese valor.
- No asume `C_tmp` ni C en cero: el primer bloque no lee `C_tmp` (2037-2038) y C se
  pisa con `st.global.v4` (3283, 3296, 3433, 3439).

El resultado de una fila sí depende de con quién comparte el lote:

- Cuando un corte de K se reparte entre bloques, cada bloque pasa su parcial entero a
  fp32 y lo escala (1929-1977) antes de la reducción (2058-2142). La fila queda como
  `fl(fl(I1*s) + fl(I2*s))` en vez de `fl((I1+I2)*s)`.
- Dónde cae el corte depende de `npp/16` (cuántos bloques de experto tiene el lote) y
  de la grilla, que el anfitrión elige según las filas. Entre un lote de 1 fila y uno
  de 8 cambian las dos cosas.
- También depende del orden de los bloques de experto: si `sorted_token_ids` o
  `expert_ids` cambian de orden, cambia qué tramo de K le toca a cada bloque.
- No depende de la posición de la fila dentro de su bloque de 16.

Con un solo bloque por corte (`slice_count` 1) todo es entero hasta una única
conversión y no hay diferencia. En `gate_up` con pocas filas siempre hay reparto: hay
más bloques de grilla que mosaicos.

## Uso de la placa

- `mma` entera `m16n8k32` s8 x s8: la más densa de sm_80/sm_86 para activación de 8
  bits. 8 por etapa y por hilo.
- De las 16 filas de cada `mma` solo valen las filas reales del experto en el lote. Con
  una fila por experto, 15 de 16 se calculan y se tiran (la escritura está guardada
  por la cuenta de filas válidas).
- Ocupación con 4 bloques por SM: 512 hilos de 1536 (33 %), 16 warps de 48; 109 x 512
  = 55.808 registros de 65.536 (85 %). El quinto bloque no entra por registros (4,68)
  y el anfitrión además topa en 4.
- Shared usada por bloque: 21.824 B (pesos 16.384, A 4.096, escalas 1.024, metadatos
  320).
- Grilla 328 sobre 82 SM: una sola tanda.
- Cargas: pesos y activaciones por `cp.async.cg` de 16 B alineados
  (`LDGSTS.E.BYPASS.128`), dos etapas de adelanto. `C_tmp` y C de a 16 B. No hay cargas
  angostas en el lazo caliente.
- Cada hilo lee de shared los mismos 32 B de pesos que trajo él. El `bar.sync` por
  etapa hace falta por A (`ldmatrix`), no por los pesos.
- Sin subir del lazo: unas 14 instrucciones de direcciones que solo dependen del hilo
  (1062-1075) y la relectura del índice de fila por etapa (1095-1100).

## Dónde se va el tiempo (estimación, no medido)

- Bytes de pesos por experto distinto: `gate_up` 2048 x 512 / 2 = 524.288 B; `down`
  256 x 2048 / 2 = 262.144 B. Por capa, 786.432 B por experto.
- Con E expertos distintos en el lote (de 9 a 65 con 8 filas): E x 0,79 MB por capa.
  Al ancho de banda nominal de la 3090 (936 GB/s, de hoja de datos) son E x 0,84 µs
  por capa.
- Los 21,49 µs por llamada son 43 µs por capa: eso alcanza para E de hasta 51 a ancho
  de banda nominal. El perfil no dice cuánto vale E.
- Reparto estimado de los 21,49 µs: espera de pesos 60-75 %, cómputo escalar y
  tensorial 15-25 %, coordinación (barreras, candado, cambio de corte) 5-10 %. El
  producto tensorial útil (filas reales) queda por debajo del 5 %.
- Piso para nuestras formas: los bytes de pesos de los expertos distintos sobre el
  ancho de banda. Con 1 fila (9 expertos), unos 3,8 µs por llamada.

## Conclusiones

1. Determinista con las mismas entradas; no con otra composición del lote. La causa
   está en 1929-1977 antes de 2058-2142.
2. El tiempo se va en traer pesos. El kernel está cerca de su piso para los bytes que
   lee; no hay ganancia grande de velocidad sin leer menos bytes.
3. Cambiar `thread_k`, `thread_n` o `blocks_per_sm` desde el anfitrión cambia los
   cortes y por lo tanto los últimos bits.
4. Kernel propio (copia): reducir entre bloques en int32 y convertir una sola vez al
   final. Mismo costo, y el valor de cada fila deja de depender del lote y de la
   grilla.

## Sin verificar

- Nada medido en la placa; qué binario carga el driver.
- E por paso de verificación.
- Shared por SM de la 3090 (se usó 99 KB de documentación) y el ancho de banda real.
- La grilla con 1 fila (82 bloques) sale de la fuente; el perfil no trae ese paso.
- Si `mad.lo.s32` (1236) puede desbordar con las escalas reales.
- `dequant.h` no se leyó como fuente; su código está en 1146-1163.
- El SASS de sm_120 solo se comparó por cuentas de opcodes.
