# SK-94: PTX de los expertos del MoE con la suma entera

Lectura línea por línea del PTX de `vllm/idiotsavant/kernels/cuda/sk94_moe_entero.cu`
(08-12, antes de pedir placa). El PTX está al lado: `sk94_moe_entero_sm86.ptx` (1.554
líneas), generado por `lanzar_q4.py herramienta ptx_kernel --fondo -- ARCHIVO.cu` con
las opciones de `ptx_lab` (`nvcc -ptx -arch=sm_86 -O3 --use_fast_math`, CUDA 12.8.93).

**La copia guardada no es, byte a byte, salida del compilador.** Se generó cuando el
kernel se llamaba SK-92 (sha256 `73374f2bc61d7a77…`); el número chocaba con otro kernel
y se renombró a SK-94. Con los lanzamientos en pausa, en la copia se cambió a mano
`sk92` por `sk94` (46 lugares: nombres de entradas y de parámetros) y nada más. Después
de generarla también cambió la cabecera de comentarios del `.cu` (los números del
contrato de punto flotante). Ninguna de las dos cosas debería cambiar una instrucción,
pero no está comprobado: hay que regenerarlo con la herramienta y mirar con `git diff`
que no cambie ninguna línea.

Nada de esto corrió en la placa. Lo que sigue sale de leer el PTX y de `ptxas`.

## Las dos entradas

| | `sk94_moe_entero_gu` | `sk94_moe_entero_down` |
| --- | --- | --- |
| líneas del PTX | 15–767 | 769–1553 |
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
- Lo fino: (1) en gate_up, K partida entre los 8 warps del bloque: **escrita**
  (`sk94_moe_entero_gu8`, abajo), sin compilar; (2) con ≤ 8 filas, usar los pesos como
  operando A de la `mma` (16 columnas por instrucción en vez de 8), que pide otro
  empaquetado de los pesos al cargar: sin escribir; (3) bajar registros para que entren
  más bloques por SM: sin hacer; en `gu8` los warps no llevan acumuladores s64 durante
  las `mma`, así que puede necesitar menos registros, pero eso lo dice `ptxas` y no se
  corrió.

## `sk94_moe_entero_gu8`: K partida entre los 8 warps (SIN COMPILAR, PTX SIN LEER)

Escrita el 08-12 con los lanzamientos del panel en pausa: no pasó por `nvcc` ni por
`ptxas`, no tiene PTX guardado y por lo tanto **no está leída**. Sus líneas de contrato
de punto flotante son una estimación. El modelo no la usa (solo `expertos_cuda(...,
fino=True)`, que llama la prueba de placa). Va en un commit aparte: si no compila, la
tanda de CPU `moe_entero` falla entera (compila el archivo) y alcanza con revertirlo.

Qué hace, según el fuente: una tarea (bloque del MoE, tramo de 32 columnas) por bloque
de CUDA. Cada warp hace 2 de los 16 grupos de K (8 `mma` cada uno) y guarda sus 16
enteros s32 por hilo y por grupo en memoria compartida (`red[16][32][16]`, 32 KB; cada
hilo escribe y lee solo la columna de su lane). Una barrera. Después el warp `w` suma,
para la fila `h = w / 4` del mosaico y la palabra `bb = w % 4`, los 16 grupos por su
escala en s64, convierte y escribe ese par de salidas. Otra barrera antes de la tarea
siguiente. Es la misma suma entera en otro orden: tiene que dar los bits de gate_up
(`test_sk94.py::test_k_partida_en_8_warps_da_los_mismos_bits`). Con 1 fila hay 144
tareas para 164 bloques: trabajan los 8 warps de casi todos los bloques, en vez de 1.

A leer cuando haya PTX: que las dos barreras queden fuera de toda rama por hilo, que la
compartida no se lea antes de la primera barrera, los registros, y que el salto del
experto inválido sea igual para todo el bloque.

## Sin verificar

- Nada corrió en la placa: ni bits, ni tiempos, ni la cota con los pesos reales.
- El SASS no se leyó instrucción por instrucción; solo sus cuentas de punto flotante
  (`FMUL.FTZ` 16, `I2F.S64` 16, `F2FP.BF16.PACK_AB` 8 en gate_up; en down además
  `HFMA2.BF16_V2` 8 y 13 `F2FP`).
- Resultados por debajo de 2⁻¹²⁶: el producto por `esc` va con ftz (a cero); el
  `fma.rn.bf16` de down no lleva ftz. La emulación no está especificada ahí para down.
