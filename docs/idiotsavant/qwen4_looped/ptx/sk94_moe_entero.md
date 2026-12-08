# SK-94: PTX de los expertos del MoE con la suma entera

Lectura línea por línea del PTX de `vllm/idiotsavant/kernels/cuda/sk94_moe_entero.cu`
(08-12). El PTX está al lado: `sk94_moe_entero_sm86.ptx` (2.636 líneas: `gu`, `gu8` y
`down`), generado por `lanzar_q4.py herramienta ptx_kernel --fondo --
sk94_moe_entero.cu` con las opciones de `ptx_lab` (`nvcc -ptx -arch=sm_86 -O3
--use_fast_math`, CUDA 12.8.93).

**La copia guardada es la salida de la herramienta, sin tocar.** Las entradas `gua` y
`downa` (los pesos como operando A) se retiraron del kernel; su PTX, de 3.855 líneas,
está en el commit `40d6cf26cc`. Hubo antes una copia con `sk92` cambiado a mano por
`sk94`; al regenerarla, el cuerpo de `gu` no cambió ninguna línea y el de `down` solo 12
etiquetas (`$L__BB1_*` pasó a `$L__BB2_*` porque `gu8` quedó en el medio del archivo).

**Números de línea.** Las secciones «gate_up, por tramos» y «down» se leyeron sobre la
copia anterior. En la copia actual `gu` está en 16–768 (cada número de esa sección, +1)
y `down` en 1851–2636 (cada número de esa sección, +1082). Comprobado en seis líneas
(41, 250, 637, 1890, 2378, 2385), no en todas.

## Las dos entradas

| | `sk94_moe_entero_gu` | `sk94_moe_entero_down` |
| --- | --- | --- |
| líneas del PTX (copia anterior) | 15–767 | 769–1553 |
| forma | K=2048, N=512, 9 posiciones por fila | K=256, N=2048, 1 posición por fila |
| registros (`ptxas -v`) | 128 | 126 |
| derrame, pila, shared | 0 | 0 |
| `mma.sync m16n8k32 s8` en el PTX | 16 (lazo de 16 grupos) | 16 (lazo de 2 grupos) |
| punto flotante del PTX | 16 `cvt.rn.f32.s64`, 16 `mul.rn.ftz.f32`, 16 `cvt.rn.bf16.f32` | lo mismo, más 2 `cvt.rn.bf16.f32` (el peso) y 16 `fma.rn.bf16` |
| divisiones, f64, comparaciones flotantes | 0 | 0 |
| `bar.sync`, atómicas, memoria compartida, `call` | 0 | 0 |

## gate_up, por tramos

- **36–56, entrada.** `M < 1` sale (40–41). `npp` se lee una vez (46), `>> 4`, se
  recorta a 0..262 (48–50) y `<< 4` da las tareas (51). Primera tarea del warp:
  `(tid >> 5) * nctaid + ctaid` (54). Sin tareas, sale (55–56).
- **61–70, experto.** `eids[tarea >> 4]` (63–67); fuera de 0..256 (comparación sin
  signo, 69) saltea la tarea. Es igual para los 32 hilos del warp.
- **72–103, las dos filas del mosaico.** `orden[(tarea & -16) | g]` (74–79) y el de 32
  bytes más adelante, la fila `g + 8` (93–95). Índice máximo 261·16 + 15 = 4.191.
  Válida si `p < 9 M` sin signo (82, 97); la fila de la entrada es `p / 9` por
  multiplicación (`mul.hi.s32` por 954437177 = ⌈2³³/9⌉, 87–90 y 100–103: entera, sin
  división); si no es válida queda 0 (83–84).
- **106–149, pesos de los dos primeros grupos.** Dirección: `(e · 32768 | cc·32 +
  lane) · 16` sobre `wq` (111–119); 8 cargas `ld.global.nc.L1::no_allocate.v4` con paso
  8.192 bytes (un bloque de K de 32): 4 del grupo 0 y 4 del grupo 1 (121–149).
- **151–175.** Base de las escalas `e · 8192 | cc·32 + 8t` (151–156); punteros de las
  dos filas de `q` (109–110, 157–158); los 16 acumuladores s64 a cero (160–175) **en
  cada tarea**.
- **177–596, lazo de grupos (16 vueltas, sin desenrollar).**
  - 179–194: copia de los 16 registros del grupo siguiente.
  - 199–204: las escalas del grupo, un `uint4` (`ld.global.nc.v4`).
  - por cada bloque de K (4 por vuelta; 206–236, 292–316, 357–381, 422–446): 4 cargas
    `ld.global.nc.s32` de `q` (2 por fila, índice `gr·32 + 8j + t` y `+4`), cada una con
    `and` de la máscara de su fila (`selp -1/0`, 214–215 y 229–230): el relleno entra
    en cero.
  - por cada palabra de pesos: `and 0x0F0F0F0F`, `add 0x78787878`, `xor 0x80808080`
    para los nibbles bajos y lo mismo tras `shr 4` para los altos (237–243 y
    siguientes), y la `mma` con el acumulador de su palabra (249, 263, 277, 290 la
    primera vez, con los 16 enteros en cero: 197, 244–247, 258–261, 272–275, 286–288).
    Las 4 `mma` de un bloque de K usan los mismos 4 registros de A.
  - 487–518: si quedan grupos, las 4 cargas del grupo `gr + 2` (saltea con `gr + 2 >
    15`; la rama es igual para todo el warp).
  - 522–577: por palabra, escala baja `and 65535` y alta `shr 16` (sin signo), y 4
    sumas s64: dos con `cvt.s64.s32` × `cvt.u64.u32` y `mul.lo.s64`, dos con
    `mul.wide.s32` (el multiplicador cabe en s32 positivo). Producto exacto en 64 bits.
  - 578–596: contador y rotación de los pesos (el grupo siguiente pasa a actual). Se
    comprobó registro por registro que cada palabra queda en su lugar.
- **598–678, salida de la fila `g`** (solo si es válida, 600–607): `esc[p / 9]` (616),
  dirección `y + 2 · (p · 512 | cc·32 + 2t)` (618–622), y por columna `cvt.rn.f32.s64`,
  `mul.rn.ftz.f32`, `cvt.rn.bf16.f32`; dos columnas por `st.global.u32` (636, 650, 664,
  678: desplazamientos 0, 16, 32 y 48 bytes = 8 columnas entre palabra y palabra).
- **680–755, salida de la fila `g + 8`**, igual con sus 8 acumuladores.
- **757–762.** `tarea += 8 · nctaid` y vuelta.

## down

La misma estructura (769–1553). Diferencias leídas: tareas `nb << 6` (808) y `cc =
tarea & 63` (835); la fila de la entrada es la posición (`selp p, 0`, 843–844, 852–853),
filas de 256 bytes (846, 854); pesos por experto 16.384 `uint4` (856) con paso de 32.768
bytes (867–893); escalas `e · 4096` (895) y grupo `<< 11` (926); lazo de 2 vueltas
(1265–1284); en la salida, además de `esc[p]` (1296, 1423), `pesos[p]` (1300, 1427) pasa
a bf16 (1303, 1430) y cada elemento, ya en bf16, se multiplica con `fma.rn.bf16` y
sumando `0x8000` (−0): el producto exacto de dos bf16 redondeado una vez (1318–1320 y
siguientes), como el `fma.rn.bf16x2` de Marlin.

## Lo que se buscó

- **Carreras.** No hay memoria compartida, atómicas ni barreras. Las únicas escrituras
  son los `st.global.u32` de la salida: la dirección es función de (posición `p`, tramo
  `cc`, palabra, `t`). Dentro de una tarea cada hilo tiene su (`g`, `t`); entre tareas
  cambia `cc` o el bloque del MoE. Dos hilos escriben el mismo lugar solo si `orden`
  repite una posición válida; el router no las repite (lo comprueba la emulación con
  un `assert`; el kernel no).
- **Memoria sin inicializar.** Los 16 acumuladores s64 se ponen a cero en cada tarea y
  los 16 s32 de la `mma` en cada grupo. Los pesos del «grupo siguiente» se cargan antes
  del lazo. Las filas de salida de posiciones no válidas no se escriben (quedan como
  estaban: igual que con Marlin).
- **Rangos de lectura.** `orden` hasta el índice 4.191 y `eids` hasta el 261, por el
  recorte de `npp` (el router reserva 4.192 y 272). Pesos y escalas: experto 0..256
  comprobado. `q`: fila `p / 9 < M` o la fila 0. `esc` y `pesos`: solo con `p` válida.
  El largo de los búferes lo comprueba el lado Python (`expertos_cuda`).
- **Orden de las sumas.** Toda la suma es entera: la `mma` acumula en s32 dentro del
  grupo (cota 131.072) y los grupos se suman en s64 tras el producto por la escala (cota
  2³⁷). No hay ninguna suma en punto flotante. Después: una conversión, un producto y un
  redondeo (y en down el producto por el peso), todos de un solo elemento.
- **Divergencia y `mma.sync`.** Las ramas por hilo (fila válida o no, 85, 98, 607, 684)
  se cierran antes de la `mma` siguiente; dentro del lazo de grupos la única rama es
  igual para todo el warp.

## Desborde

- SK-94 no envuelve con ninguna entrada: int8 cualquiera (incluido −128), escalas de 16
  bits sin signo cualesquiera, 16 grupos: |acc| ≤ 16 · 131.072 · 65.535 < 2³⁷.
- El `mad.lo.s32` de Marlin (suma de grupos en int32): con las escalas que deja
  `marlin_act_int8_process_scales` (≤ 4.096), **down no puede envolver** (2 grupos: ≤
  2 · 4.096 · 131.072 = 2³⁰) y **gate_up sí puede en el peor caso** (16 grupos: hasta
  2³³). No se puede demostrar en general que Marlin no envuelve en gate_up;
  `test_moe_entero_q4_cpu.py::test_down_no_puede_envolver_y_gate_up_si` construye el
  caso. Por eso SK-94 suma en s64. Con las escalas y los pesos REALES la cota por
  (experto, columna) la calcula `moe_entero_q4.cota_int32` al cargar y sale en la fila
  `llave moe entero`: **pendiente de la placa** (hace falta cargar el checkpoint).

## Uso del procesador (leído, no medido)

- 128 registros por hilo: con 256 hilos por bloque entran 2 bloques por SM (65.536
  registros por SM): 16 warps de 48, el mismo 33 % de Marlin. El tope son los registros
  (16 acumuladores s64 + 16 s32 de la `mma` + 32 de pesos).
- Versión simple, una tarea por warp. Tareas = bloques del MoE × N/32. Con 1 fila:
  gate_up 9 × 16 = 144 tareas (144 de los 1.312 warps de la grilla trabajan, uno por
  bloque de CUDA), down 9 × 64 = 576. Con 8 filas: hasta 1.040 y 4.160.
- De las 16 filas de cada `mma`, con una fila por experto 15 son relleno (como en
  Marlin). No se atacó en esta versión.
- Lo fino, las tres cosas probadas en la placa: (1) en gate_up, K partida entre los 8
  warps del bloque (`sk94_moe_entero_gu8`, abajo): gana con 1 y 2 filas y el modelo la
  usa ahí; (2) con ≤ 8 filas, los pesos como operando A de la `mma` (la mitad de las
  `mma`): mismos bits, sin ganancia, retirada; (3) 80 registros y 3 bloques por SM:
  sin ganancia, retirada con (2). El porqué está en la sección que sigue.

## El tope es la memoria: la cuenta (08-12)

Un bloque del MoE es un experto entero, y el kernel lo lee entero una vez:

| | bytes |
| --- | --- |
| pesos de gate_up, 2048 × 512 a 4 bits (`[128, 1024]` int32) | 524.288 |
| escalas de gate_up, 16 × 512 de 16 bits | 16.384 |
| pesos de down, 256 × 2048 a 4 bits (`[16, 4096]` int32) | 262.144 |
| escalas de down, 2 × 2048 de 16 bits | 8.192 |
| **por bloque del MoE** | **811.008** |

(Las entradas y las salidas son 3 a 5 órdenes de magnitud menos.) Con los tiempos de
gate_up + down de una capa de la corrida de `0959ec5efb` (4 capas de pesos distintos en
fila, así que nada queda en la caché L2), versión simple y Marlin:

| filas | bloques | MB leídos | simple us | simple GB/s | Marlin us | Marlin GB/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 al azar | 9 | 7,30 | 15,97 | 457 | 19,49 | 374 |
| 2 al azar | 16 | 12,98 | 22,64 | 573 | 25,24 | 514 |
| 4 al azar | 32 | 25,95 | 35,46 | 732 | 41,55 | 625 |
| 8 al azar | 57 | 46,23 | 60,54 | 764 | 67,20 | 688 |
| 16 al azar | 103 | 83,53 | 107,79 | 775 | 113,10 | 739 |
| 2 como el modelo | 14 | 11,35 | 25,05 | 453 | 27,79 | 409 |
| 4 como el modelo | 23 | 18,65 | 32,40 | 576 | 35,26 | 529 |
| 8 como el modelo | 37 | 30,01 | 42,16 | 712 | 48,90 | 614 |

La memoria de una 3090 da, en teoría, 384 bits × 19,5 Gbit/s / 8 = 936 GB/s. Lo que
sale de la tabla:

- **Con 4 filas o más el kernel simple anda al 76–83 % de ese tope contando todo el
  tiempo**, y el costo de cada bloque que se agrega es todavía más cercano: de 32 a 103
  bloques, 1,02 us por bloque = 796 GB/s (85 %); de 9 a 32, 0,85 us por bloque = 957
  GB/s (dentro del ruido del tope). Por eso ni la mitad de las `mma` ni un tercer
  bloque por SM cambiaron nada: el tiempo es el de traer los pesos.
- **Hay un costo fijo de unos 7 us por las dos etapas** (estimación: la recta por los
  puntos de 9 y 103 bloques da 7,2 us de ordenada y 0,98 us por bloque; los puntos del
  medio se apartan hasta 3 us, así que vale ± 1,5). Es lanzar dos kernels y la latencia
  de la primera lectura; no medí un lanzamiento vacío. Con 1 fila ese fijo es la mitad
  del tiempo: ahí el kernel no está limitado por la memoria (457 GB/s) sino por la
  cadena de un solo warp por tarea, y por eso `gu8` gana con 1 y 2 filas.
- **Lo que queda por ganar con 8 filas como el modelo:** 30,0 MB a 936 GB/s son 32,1
  us; más el fijo, unos 39 us contra 42,16 medidos: 3 us (7 %) en el mejor caso, sin
  ninguna idea concreta para sacarlos. Los 31–32 us solo saldrían quitando también el
  fijo (un solo lanzamiento para gate_up, SiLU y down), que es otro trabajo.
- Lo que ya tiene el kernel simple: cargas de 128 bits (`ld.global.nc.v4.u32`), un
  grupo de K (4 cargas) pedido por adelantado, y cada warp recorre su tramo de columnas
  de arriba abajo, con todos los tramos del experto en paralelo. No probé la
  instrucción de prebúsqueda del PTX; con la lectura adelantada ya hecha no espero que
  cambie nada (sin medir).

## Medido en la placa (08-12, `test_sk94.py`, 21 pruebas bien, commit `524388115c`)

- Bits iguales a la emulación; fila sola, en lote y con otro orden: 0 elementos
  distintos en 20 repeticiones (con Marlin, entre sola y lote: gate_up 1 de 36.864 y
  down 10 de 147.456).
- Contra Marlin, a lo sumo 1 ulp de bf16: gate_up T=1 2 de 4.608, down T=1 1 de 18.432,
  gate_up T=16 1 de 73.728; con T=2 y T=8, 0. El bloque entero con 8 filas: 0 de 16.384
  distintos de hoy.
- us de gate_up + down de una capa (solo los dos kernels; grafo CUDA con 4 capas de
  pesos distintos, 20 repeticiones entre dos eventos CUDA), SK-94 / Marlin: T=1 16,14 /
  19,70; T=2 23,54 / 26,12; T=4 35,29 / 40,88; T=8 61,21 / 66,20; T=16 106,23 / 113,47.
  Las filas son aleatorias: casi no comparten expertos (9, 17, 32, 58 y 103 bloques del
  MoE), que es el caso más caro.
- us de gate_up solo, una tarea por warp / K en 8 warps (`gu8`, la versión CON pila):
  T=1 10,48 / 8,40; T=2 14,66 / 13,73; T=4 21,96 / 22,66; T=8 40,56 / 41,20; T=16 66,91
  / 67,55.

## `sk94_moe_entero_gu8`: K partida entre los 8 warps

El modelo la usa para gate_up con 1 y 2 filas (`moe_entero_q4.FILAS_GU8`;
`a8_q4.moe_nucleo` pasa `fino=T <= 2`). En la placa (la de ahora, sin pila, commit
`0959ec5efb`): los bits de gate_up con 1, 2, 3, 8 y 16 filas, 4 grillas y 5
repeticiones; us de gate_up solo, una tarea por warp / K en 8 warps: T=1 11,38 / 8,77;
T=2 16,23 / 14,12; T=4 22,50 / 22,96; T=8 41,32 / 41,95; T=16 68,44 / 69,24. El
despacho en el modelo se escribió después de esa corrida: no corrió en la placa.

Qué hace: una tarea (bloque del MoE, tramo de 32 columnas) por bloque
de CUDA. Cada warp hace 2 de los 16 grupos de K (8 `mma` cada uno) y guarda sus 16
enteros s32 por hilo y por grupo en memoria compartida (`red[16][32][16]`, 32 KB; cada
hilo escribe y lee solo la columna de su lane). Una barrera. Después el warp `w` suma,
para la fila `h = w / 4` del mosaico y la palabra `bb = w % 4`, los 16 grupos por su
escala en s64, convierte y escribe ese par de salidas. Otra barrera antes de la tarea
siguiente. Es la misma suma entera en otro orden: tiene que dar los bits de gate_up
(`test_sk94.py::test_k_partida_en_8_warps_da_los_mismos_bits`). Con 1 fila hay 144
tareas para 164 bloques: trabajan los 8 warps de casi todos los bloques, en vez de 1.

Recursos (`ptxas -v`, filas de `ptx_kernel`): 128 registros (118 la versión con pila),
pila 0 B, derrame 0 B, 32.768 B de compartida, 845 instrucciones, 32 `mma`, 2
`bar.sync`; punto flotante del PTX 2 productos, 4 conversiones, 1 carga.

Lectura del PTX (770–1850 de la copia actual). La versión con pila se leyó línea por
línea de la entrada a la décima `mma`; el resto, y toda la versión de ahora, filtrando
saltos, barreras, memoria y punto flotante:

- **Saltos (7).** 796 y 807: sin filas o sin tareas, sale (`$L__BB1_12`). 895: experto
  fuera de 0..256, a `$L__BB1_11`, que saltea las DOS barreras: el experto depende solo
  de la tarea y la tarea es del bloque, así que saltan los 256 hilos o ninguno. 912 y
  925: fila del mosaico no válida, por hilo, cerradas (`$L__BB1_6`, `$L__BB1_8`) antes
  de la primera `mma` (1049). 1564: la fila que le toca al warp no es válida, a
  `$L__BB1_10`, que ES la segunda barrera (no la saltea). 1844: vuelta a la tarea
  siguiente.
- **Barreras.** 1560 y 1838, las dos fuera de toda rama por hilo.
- **Compartida.** 32 `st.shared` (1273–1559), todos antes de la primera barrera; 32
  `ld.shared` (1585–1798), todos después. En la versión leída, cada hilo escribe en
  `red + warp·4096 + lane·64` (y `+2048` el segundo grupo) y lee `red + lane·64 +
  4·(4·bb + 2·h)` con paso 2.048 por grupo: solo la columna de su lane.
- **Pila.** Ya no hay `st.local` ni `ld.local` (la versión anterior guardaba `p[2]` y
  `mk[2]`, 16 B); ahora son dos `selp` después de la barrera (1561–1562).
- **Punto flotante.** 1810 la escala (`ld.global.nc.f32`), 1820–1829 dos veces
  `cvt.rn.f32.s64`, `mul.rn.ftz.f32`, `cvt.rn.bf16.f32`; una `st.global.u32` (1835).

## Los pesos como operando A (`gua` y `downa`): mismos bits, sin ganancia, RETIRADAS

**No están en el kernel.** El código, las pruebas de placa y el PTX de esta sección son
los del commit `40d6cf26cc`; los números de línea de abajo son de ese PTX. Queda la
emulación: `sk94_emu.fragmentos` (cada `mma` hilo por hilo con la disposición de
fragmentos de la instrucción) y `test_moe_entero_q4_cpu.py::test_pesos_como_operando_a`.

Qué hacían: en `mma.m16n8k32` el operando A es de 16 × 32 y el B de 32 × 8. El kernel
simple pone las 16 posiciones del bloque del MoE en A y 8 columnas de pesos en B (4
`mma` por bloque de K para las 32 columnas del tramo). Con 8 filas o menos la segunda
mitad de todo bloque del MoE es relleno, y dando vuelta los operandos (16 columnas de
pesos en A, 8 posiciones en B) alcanzan 2 `mma`. El formato de Marlin sirve tal cual:
la palabra `b` del `uint4` del lane (g, t) es la columna `8b + g` con k = 4t..4t+3 en
los nibbles pares y 16+4t.. en los impares, o sea un registro de A.

Medido en la placa (`test_sk94.py`, 30 pruebas bien, commit `0959ec5efb`): los mismos
bits que gate_up y down con 1, 2, 3, 8 y 16 filas al azar y con 2, 4 y 8 filas que
comparten 13, 22 y 36 expertos, 5 grillas y 5 repeticiones. us de gate_up + down de una
capa:

| filas | bloques | simple | pesos en A, 2 bloques por SM | pesos en A, 3 bloques por SM | Marlin |
| --- | --- | --- | --- | --- | --- |
| 1 al azar | 9 | 15,97 | 19,94 | 19,96 | 19,49 |
| 2 al azar | 16 | 22,64 | 23,64 | 23,42 | 25,24 |
| 4 al azar | 32 | 35,46 | 36,39 | 37,68 | 41,55 |
| 8 al azar | 57 | 60,54 | 59,60 | 61,11 | 67,20 |
| 2 como el modelo | 14 | 25,05 | 25,83 | 26,07 | 27,79 |
| 4 como el modelo | 23 | 32,40 | 33,47 | 31,88 | 35,26 |
| 8 como el modelo | 37 | 42,16 | 42,85 | 43,40 | 48,90 |

No gana en ningún caso y con 1 fila pierde 4 us. Por qué pierde con 1 fila no lo
medí; lo que cambió ahí, además de las `mma`, es la lectura adelantada más corta (2
bloques de K en vez de 4) y el voto del warp por mitad.

Recursos (`ptxas -v`, filas de `ptx_kernel`): **80 registros** las dos, pila, derrame y
compartida 0; 442 y 450 instrucciones; 8 `mma` en el PTX cada una (lazo de grupos sin
desenrollar: 4 bloques de K × 2 mosaicos); punto flotante del PTX: `gua` 8 productos,
16 conversiones, 2 cargas; `downa` 16 (8 productos y 8 `fma.rn.bf16`), 18 y 4. Van con
`__launch_bounds__(256, 3)`: con 80 registros entran 3 bloques de 256 hilos por SM (24
warps en vez de 16). Compiladas con 2 bloques como mínimo daban 107 y 105 registros (el
compilador dejaba más valores en registros); con 3 los vuelve a calcular y no derrama.
Tres bloques por SM no rindieron más que dos (tabla de arriba).

Las dos compilaciones (la de 107 registros y la de 80) las leí enteras, línea por
línea. Los números de abajo son los de la que queda.

### `gua` (2637–3221)

- **2658–2679, entrada.** `M < 1` sale (2663–2664). `npp >> 4` recortado a 0..262, `<<
  4` las tareas (2669–2674); primera tarea `warp · nctaid + ctaid` (2677); sin tareas,
  sale.
- **2681–2701, tarea.** `eids[tarea >> 4]` (2683–2687); experto mayor que 256 sin signo
  saltea la tarea (2689–2690, igual para todo el warp). Pesos: `(e · 32768 | cc·32 +
  lane) · 16` sobre `wq` (2693–2700; `bfi` mete `cc` arriba del lane).
- **2703–2736, mitad** (lazo de 2, sin desenrollar). `orden[(b·16 + 8·mitad) | g]`
  (2707–2718; el `or` vale como suma porque lo otro es múltiplo de 8); válida si `p < 9
  M` sin signo (2720–2721); `vote.sync.any` con los 32 hilos (2722–2723): si ninguna lo
  es, a la mitad siguiente (2725, igual para todo el warp). Máscara −1/0 (2728); la
  fila de `q` es `p / 9` por `mul.hi.s32` por 954437177, o 0 (2729–2736; rama por hilo
  que cierra en 2738, antes de toda `mma`).
- **2738–2764.** Puntero de la fila de `q` (2740–2741). Cuatro cargas `uint4` de pesos:
  bloques de K 0 (2743), 2 (2747), 1 (2751) y 3 (2755), a 8.192 bytes uno de otro. Los 8
  acumuladores s64 a cero.
- **2766–3086, lazo de grupos (16 vueltas).**
  - 2768–2782: las escalas, `(e · 8192 | cc·32 | tid & 24) · 2 + grupo · 1024` sobre
    `ws`: el `uint4` de los shorts `8 · (g >> 1)`.
  - Cuatro bloques de K por vuelta (2784–2841, 2843–2890, 2922–2970, 2972–3019). En
    cada uno: dos cargas de `q` (palabras `grupo·32 + 8j + t` y `+ 4`), cada una con
    `and` de la máscara; y dos `mma`: la primera con las palabras x, y del `uint4`
    (nibbles bajos de x, bajos de y, altos de x, altos de y: `and 0x0F0F0F0F`, `add
    0x78787878`, `xor 0x80808080`), la segunda con z, w. Las dos usan los mismos dos
    registros de `q` como operando B. Los 8 enteros de las `mma` arrancan en cero en
    cada grupo (2815–2819, 2837–2839).
  - 2892–2919 y 3021–3047: lectura adelantada. Tras los bloques de K 4gr y 4gr+1 se
    piden 4gr+4 y 4gr+5 (2905–2918); tras 4gr+2 y 4gr+3, 4gr+6 y 4gr+7 (3033–3046);
    en el último grupo se saltea (2894, 3022: igual para todo el warp). Los `mov` de
    2895–2902 y 3023–3030 son la rotación; seguí cada registro: los que usa cada bloque
    de K son los que se cargaron para ese bloque.
  - 3050–3083: el corrimiento `16 · (g & 1)` (3050–3051); por palabra de escalas, `shr`
    y `and 65535`; 8 sumas s64 (4 con `cvt.s64.s32` × `cvt.u64.u32` y `mul.lo.s64`, 4
    con `mul.wide.s32`): las dos posiciones (2t, 2t+1) de la columna `8bb + g` llevan
    la escala de la palabra `bb`.
- **3088–3147, salida de la posición 2t.** `orden[b·16 + 8·mitad + 2t]` (3088–3095);
  si no es válida, nada (3097–3098). `esc[p / 9]` (3104–3111); dirección `y + 2 · (p ·
  512 + (cc·32 | g))` (3113–3125); cuatro veces `cvt.rn.f32.s64`, `mul.rn.ftz.f32`,
  `cvt.rn.bf16.f32` y `st.global.u16` en +0, +16, +32 y +48 bytes (columnas g, 8+g,
  16+g y 24+g).
- **3149–3204, salida de la posición 2t+1**, igual con sus cuatro acumuladores.
- **3206–3216.** Mitad siguiente; tarea siguiente (`+ 8 · nctaid`).

### `downa` (3223–3855)

La misma estructura. Diferencias: tareas `nb << 6` (3262), `cc = tarea & 63` (3282);
válida es `p < M` (3318) y la fila de `q` es `p` o 0 (`selp`, 3326; filas de 256 bytes,
3328); pesos por experto 16.384 `uint4` (3283) a 32.768 bytes por bloque de K (3333,
3337, 3341); escalas `e · 4096` (3290) y grupo `· 4096` bytes (3357–3358); lazo de 2
grupos (3661–3664); lectura adelantada solo en el primero (3472, 3598). En la salida,
además de `esc[p]` (3685), `pesos[p]` (3689) pasa a bf16 (3692) y cada elemento, ya en
bf16, va por `fma.rn.bf16` con sumando `0x8000` (3706–3708 y siguientes): lo mismo que
en `down`.

### Lo que se buscó

- **Carreras.** Sin memoria compartida, barreras ni atómicas. Cada `st.global.u16` va a
  (posición `p`, columna `cc·32 + 8bb + g`): dentro de una mitad, la posición la fija
  `t` y la paridad, y la columna `g` y `bb`; entre mitades y tareas cambian la posición
  o `cc`. Dos hilos escriben lo mismo solo si `orden` repite una posición válida.
- **Divergencia y `mma.sync`.** El salto del voto es igual para los 32 hilos. Las ramas
  por hilo son la de la fila de `q` (cierra antes de las cargas) y las dos de la salida
  (cierran en `$L__BB3_15` y `$L__BB3_17`, antes de volver al lazo de mitades).
- **Lecturas.** `orden` hasta `261·16 + 15`; `q` fila válida o la 0; `esc` y `pesos`
  solo con posición válida; pesos y escalas con experto 0..256.

## Sin verificar

- La cota de int32 con los pesos reales y todo lo del modelo (`--moe-entero` en el
  servidor, tokens por segundo con y sin la opción): no corrió.
- El despacho de `gu8` con 1 y 2 filas en `moe_nucleo`: probado sin placa (cableado);
  en la placa lo cubre `test_moe_nucleo_con_el_camino_activado` (cada fila sola, que va
  por `gu8`, contra el lote de 8, que va por gate_up), que no corrió desde el cambio.
- El costo de un lanzamiento vacío no está medido: el fijo de 7 us es una estimación.
- El SASS no se leyó instrucción por instrucción; solo sus cuentas de punto flotante
  (`FMUL.FTZ` 16, `I2F.S64` 16, `F2FP.BF16.PACK_AB` 8 en gate_up; en down además
  `HFMA2.BF16_V2` 8 y 13 `F2FP`).
- Resultados por debajo de 2⁻¹²⁶: el producto por `esc` va con ftz (a cero); el
  `fma.rn.bf16` de down no lleva ftz. La emulación no está especificada ahí para down.
