# SK-96: la suma de bytes entre las dos placas por P2P (`sk96_suma_u8.cu`)

PTX: `sk96_suma_u8_sm86.ptx` (159 líneas, generado con
`lanzar_q4.py herramienta ptx_kernel --fondo -- sk96_suma_u8.cu`, nvcc 12.8, sm_86,
`HILOS` = 256 por defecto, sin `TOPE_ESPERA_NS`). Lo usa `vllm/idiotsavant/cruces_q4.py`
con `VLLM_Q4_PLE_P2P=1`: la suma entre placas de la salida de la tabla de n-gramas
(bytes int8 + escala de 2 bytes por cabeza, 2080 bytes por fila) con 1 a 63 filas, en
lugar del all-reduce int8 genérico (NCCL `AllReduce_Sum` dentro del grafo capturado).

Filas de `ptx_kernel` (08-12): 32 registros, derrame 0 B, pila 0 B, shared 0 B; 102
instrucciones; punto flotante del PTX y del SASS en cero en todas las clases; ninguna
división.

## Lectura del PTX, línea por línea

| Líneas | Qué hace |
|---|---|
| 31-37 | Parámetros: `x`, `out`, `n16`, `ll_local`, `ll_peer`, `maxn16` (se lee con signo y se extiende a 64 bits), `ctl`. |
| 39-43 | `ctl + 4 * blockIdx.x` y lectura de la época del bloque (`ld.global.u32`, memoria local: una lectura por hilo). |
| 44-46 | `bandera = época + 1`; si da 0 (vuelta del contador de 32 bits), 1 (`setp.eq` + `selp`). |
| 47-50 | `(época << 1) & 2` = `2 * (época & 1)`, por `maxn16`: el desplazamiento de la ranura, en líneas de 16 bytes. |
| 51-57 | `paso = gridDim.x * 256`, `i0 = blockIdx.x * 256 + threadIdx.x`; si `i0 >= n16` el hilo salta al `bar.sync` del final (no manda ni espera). |
| 63-83 | Envío, una vuelta por palabra de 16 bytes (`.pragma "nounroll"`): lee `x[i]` (`ld.global.nc.v4.u32`) y escribe en la otra placa dos líneas con un `st.volatile.global.v4.u32` cada una: `{x.x, bandera, x.y, bandera}` en la línea `ranura + 2 i` y `{x.z, bandera, x.w, bandera}` en `ranura + 2 i + 1` (direcciones en 68-71 y 75-77). |
| 85-97 | Recepción, una vuelta por palabra: vuelve a leer `x[i]` (`ld.global.nc`; `x` no cambia y `out` es otro buffer) y calcula las direcciones de las dos líneas propias en `ll_local`. |
| 99-113 | La espera: dos `ld.volatile.global.v4.u32` y vuelve a leer mientras alguna de las cuatro banderas (`%r46`, `%r48`, `%r50`, `%r52`) no sea la de la época. Sin tope (sin `TOPE_ESPERA_NS`). |
| 116-139 | La suma, cuatro veces (una por registro de 32 bits): `and` con 2139062143 (0x7F7F7F7F) de los dos operandos, `add.s32`, `xor` de los operandos, `and` con -2139062144 (0x80808080) y `xor` final. Pares: `%r45`/`%r41` (línea 0 mitad 0 con `x.x`), `%r47`/`%r42` (línea 0 mitad 1 con `x.y`), `%r49`/`%r43` (línea 1 mitad 0 con `x.z`), `%r51`/`%r44` (línea 1 mitad 1 con `x.w`). |
| 140-142 | `st.global.v4.u32` de `{%r75, %r77, %r74, %r76}` en `out[i]`: en ese orden son las sumas de `x`, `y`, `z`, `w` (`%r75 = %r56 ^ %r58`, `%r77 = %r61 ^ %r63`, `%r74 = %r66 ^ %r68`, `%r76 = %r71 ^ %r73`). |
| 143-145 | Siguiente palabra del hilo. |
| 147-156 | `bar.sync 0` y el hilo 0 guarda `época + 1` en `ctl[blockIdx.x]`. |

Ninguna instrucción de punto flotante, ninguna conversión: solo enteros, cargas y
escrituras.

## Por qué da los bits del camino de hoy

El all-reduce de hoy suma int8 elemento a elemento (con vuelta, como toda suma int8).
`((a & 0x7f7f7f7f) + (b & 0x7f7f7f7f)) ^ ((a ^ b) & 0x80808080)` es esa suma en cada
uno de los cuatro bytes del registro: los 7 bits bajos de cada byte se suman sin que el
resultado (a lo sumo 0xFE) salga del byte, y el bit alto es `a7 ^ b7 ^ acarreo de los 7
bajos`. La prueba de CPU (`test_cruces_q4_cpu.py`) lo comprueba con todos los pares de
bytes en las cuatro posiciones y con vecinos que darían acarreo si cruzara de byte. En
el modelo cada fila tiene un solo dueño y la otra placa manda ceros: la suma es la
parte del dueño. La cuenta no depende de eso.

## Protocolo y estado

El de SK-24ll (`sk24ll_ar_ll.cu`), copiado sin cambios: datos y bandera en la misma
línea, una bandera por mitad de 8 bytes, dos ranuras por paridad de época, época por
bloque en memoria local. SK-96 usa el estado de `ar_ll_q4` (ranuras y épocas) con la
misma grilla (8 bloques): las dos placas hacen la misma secuencia de sumas (SK-24ll,
SK-24ll slots y SK-96), así que sus épocas coinciden. Las ranuras alcanzan: 63 filas
son 8.190 palabras de 16 bytes, y cada ranura tiene 16.128.

## Bytes y lanzamientos

Por paso de generación de T filas: T × 2.080 bytes por sentido (8 filas: 16.640
bytes), que viajan como T × 260 líneas de 16 bytes (el doble: la mitad de cada línea es
bandera). Un lanzamiento por paso, en lugar del all-reduce genérico. Los tiempos
contra NCCL los imprime `test_cruces_q4.py::test_tiempos` (filas `cruces T=t ...`).
