# KV int8 de la QSA de Qwen4: formato, sk47 (escritura) y sk45 (decode) — 2026-12-06

PLAN 4.3. Sigue a `ESTUDIO_A8.md` §2: KV int8 por token y cabeza, K **y V** rotadas
(signos + Hadamard 256 dentro de la cabeza). Acá se separa de dónde salía el error de la
ruta entera de `sk44`, se fija el formato y quedan escritos y probados el escritor
(`sk47_qsa_escribir`) y el lector (`sk45_qsa_decode`). **No está enchufado al servidor**:
el plan de conexión está en §6.

Nada de esto toca el camino del 27B ni `sk44` (que queda como estaba).

## 1. De dónde salía el error (datos reales)

`tools/idiotsavant/qwen4_looped/sk45_estudio.py` (CPU, ~40 s; resultado en
`datos/t/sk45/estudio.tsv`). Datos: las capturas del estudio A8 (`cap_c03/19/39.pt`,
ventana 1; la ventana 0 solo fija `ek`), las mismas 64 consultas de la segunda mitad que
`estudio_a8.comparar_kv`.

Es una emulación vectorizada de la ruta entera con una llave por cada paso que redondea.
Con las llaves de sk44 da **0 bits distintos** de `sk44_emu` en 4 consultas × 16 filas ×
256 por capa. Los errores son L2 relativos contra la atención exacta en fp64 sobre q, K y V
en fp32. La subcapa es atención · compuerta · `o_proj`.

**Error de P·V (%), capas 3 / 19 / 39:**

| Esquema | P·V | Subcapa |
| --- | --- | --- |
| float: K bf16, V bf16 | 0,13 / 0,08 / 0,14 | 0,15 / 0,28 / 0,20 |
| float: K thH, V thH = **el formato en float** (escalas exactas, q exacta) | **0,50 / 0,29 / 0,50** | **0,57 / 0,94 / 0,79** |
| float: formato, salida bf16 | 0,53 / 0,34 / 0,53 | 0,59 / 1,14 / 0,85 |
| float: formato + q int8 | 0,56 / 0,33 / 0,55 | 0,64 / 1,14 / 0,87 |
| **sk44 tal cual** | 1,04 / **1,88** / 1,03 | 1,26 / 3,18 / 1,38 |
| sk44 + VSH 15 (el arreglo propuesto) | 1,03 / 1,85 / 1,02 | 1,25 / 3,02 / 1,38 |
| sk44 + producto peso × escala de V con desplazamiento por fila, 16 bits | 0,89 / 0,71 / 0,85 | 1,06 / 1,82 / 1,21 |
| sk44 + ídem, 24 bits (3 planos) | 0,88 / 0,53 / 0,86 | 1,05 / 1,63 / 1,21 |
| sk44 + 2^-f por tabla Q15 | 1,02 / 1,88 / 1,01 | 1,23 / 3,18 / 1,37 |
| sk44 + peso sin truncar | 1,01 / 2,14 / 1,16 | 1,12 / 3,37 / 1,44 |
| escritor nuevo, entrada bf16 (resto sk44) | 1,11 / 1,91 / 1,09 | 1,33 / 3,22 / 1,46 |
| + escala de V de 11 bits (fp16) + producto por fila en 24 bits | 0,97 / 0,44 / 0,91 | 1,14 / 1,41 / 1,28 |
| + peso de 23 bits por tabla, 24 octavas | 0,66 / 0,35 / 0,65 | 0,73 / 1,18 / 1,05 |
| + V rotada = **sk45 con salida fp16** | **0,57 / 0,34 / 0,55** | **0,65 / 1,16 / 0,87** |
| **sk45 (formato final, salida bf16)** | **0,59 / 0,38 / 0,58** | **0,67 / 1,33 / 0,92** |

Sobre sk45 con salida fp16, una llave por vez:

| Cambio | P·V | Subcapa |
| --- | --- | --- |
| peso Q15 truncado (el de sk44) | 0,88 / 0,41 / 0,80 | 1,05 / 1,35 / 1,07 |
| peso de 23 bits con corte en 16 octavas | 0,58 / 0,34 / 0,56 | 0,67 / 1,17 / 0,88 |
| producto en 16 bits (2 planos) | 0,59 / 0,38 / 0,58 | 0,67 / 1,19 / 0,89 |
| t en Q10 en vez de Q8 | 0,57 / 0,34 / 0,55 | 0,65 / 1,16 / 0,87 |
| 2^-f y t exactos | 0,57 / 0,34 / 0,55 | 0,65 / 1,16 / 0,87 |
| escala de V VSH 15 relativa a 2^ev | 0,57 / 0,34 / 0,55 | 0,65 / 1,16 / 0,87 |
| escala de V exacta | 0,57 / 0,34 / 0,55 | 0,65 / 1,16 / 0,87 |
| escala de K exacta | 0,56 / 0,34 / 0,55 | 0,64 / 1,15 / 0,87 |
| q exacta | 0,51 / 0,30 / 0,51 | 0,57 / 0,96 / 0,79 |

**Lo que dicen los datos:**

- **El 5,7× de la capa 19 venía del producto peso × escala de V.**
  - sk44 lo baja con un desplazamiento fijo de 11 bits, y con `svf` ≈ 24 al peso le quedan
    ~9 bits.
  - Llevarlo a un desplazamiento por fila (el mayor exponente de la escala de V entre las
    keys válidas) baja el P·V de 1,88 a 0,71 %, y con 24 bits (3 planos s8), a 0,53 %.
  - **VSH 15 solo no sirve** (1,88 → 1,85): agranda la escala y el desplazamiento por
    igual, así que el peso sigue con los mismos bits. El cálculo en float de `extra.tsv`
    mostraba que 15 bits alcanzan para *la escala*; acá se ve que la pérdida estaba en el
    producto.
- **Lo segundo es el peso del softmax de 15 bits truncado.**
  - Es la pérdida mayor de sk44 en las capas 3 y 39, donde la atención está repartida.
  - El truncado sesga a la baja todos los pesos chicos: un peso sin truncar o de 23 bits
    baja el P·V de sk45 de 0,88 a 0,57 % en la capa 3 y de 0,80 a 0,55 % en la 39.
  - La resolución del exponente (Q8 contra Q10) y la cuadrática contra la tabla pesan poco:
    ≤ 3 %.
- **Rotar V**: 13–16 % menos en las capas 3 y 39, 2 % en la 19.
- **Lo que queda es la q int8.**
  - Con q exacta, la ruta entera queda a 1,02× del formato en float.
  - Con q int8, a 1,11–1,16× en P·V y a 1,10–1,24× en la subcapa (la peor, la capa 19).
  - Con la salida en bf16 de los dos lados, la ruta entera queda a 1,10–1,12× en P·V y a
    1,09–1,16× en la subcapa.
  - Bajarlo más pide q en dos planos (16 bits; el doble de `mma` en Q·K). No está hecho.
- **Objetivo ~1,2× del esquema en float**:
  - P·V: se cumple en las 3 capas.
  - Subcapa: 1,15 / **1,24** / 1,10 contra el formato con salida fp16, y
    1,14 / 1,16 / 1,09 comparando bf16 con bf16.

## 2. Formato en el caché

Una placa con TP=2 lleva 1 cabeza KV y 8 Q. **516 bytes por token y cabeza KV:**

| Bytes del bloque (BLK ≥ 516 · BS, múltiplo de 16) | Contenido |
| --- | --- |
| `[0, 256·BS)` | K int8 `[BS][256]`, rotada |
| `[256·BS, 512·BS)` | V int8 `[BS][256]`, rotada, **por token** (no traspuesta como PN131) |
| `[512·BS, 516·BS)` | escalas `uint16 [BS][2]`: `skf`, bits fp16 de la escala de V |

Los tests usan `BLK = 520 · BS`, la reserva de sk44. Cualquier `BLK` múltiplo de 16 que
sea ≥ 516 · BS sirve.

- **Rotación** de q, K y V:
  - `y = H (s ⊙ x) / 16`, con H la Hadamard de Sylvester de 256 en orden natural
    (`H[i][j] = (-1)^popcount(i & j)`), y `/16 = 1/√256`, ortonormal.
  - `s` es el vector de signos ±1 de `np.random.default_rng(126).integers(0, 2, 256)`, el
    mismo de `sk44_emu.signos_defecto`.
  - En los dos kernels va como 8 literales de 32 bits (`SK47_SG*`, `SK45_SG*`; bit d = signo
    negativo), y los tests los comparan con la semilla.
  - Q·K no cambia porque q y K se rotan igual. La salida se des-rota en sk45.
- **int8**: `round(127 · |u| / max|u|)` exacto, con el medio lejos de cero, sobre la
  rotada en enteros (exacta).
- **Escala de K** (`skf`): int16 lineal, `round(escala · 32767 / 2^ek)`, que satura en
  32767.
  - `ek` es una referencia por capa.
  - En el formato medido entra en `mqb` y sk45 no la ve.
- **Escala de V**: los bits fp16 (positivo, 11 bits de significando, con subnormales,
  satura en 65504) de `max|y| / 127`.
  - No tiene referencia.
  - Sobre datos reales las escalas de V rotada caen en 5·10⁻³–5·10⁻² (capas 3, 19 y 39),
    lejos de los subnormales (< 6,1·10⁻⁵).
  - Con 11 bits da lo mismo que la escala exacta (tabla de §1).
- **q** (no va al caché): int8 rotada por fila y `mqb` int32, que pasa las unidades de z a
  exponente en base 2 Q8 (por 2^16). Las escribe sk47 para sk45.

**Referencia `ek`: se fija una vez y se guarda.**

- Con la `k_norm` de Qwen4 (`GemmaRMSNorm`, factor `1 + γ`), `‖k‖₂ ≤ 16 · max|1 + γ_k|`.
  Como H/16 es ortonormal, `max|y| ≤ ‖k‖₂`, así que `escala_K ≤ 16 · max|1 + γ_k| / 127`
  sale **de los pesos, sin datos**.
- `ek = ceil(log2(esa cota))` garantiza que `skf` no satura nunca.
- Se calcula al cargar los pesos y va en la clave del caché de la capa: hash de
  `k_norm.weight` + `FORMATO`.
- **Sin verificar**: con esa cota, `skf` típico queda en ~1/(3 · max|1+γ|/rms) del rango.
  El estudio y los tests usaron `ek` de la ventana de calibración (`ceil(log2(16 · máx
  escala))`), y la escala de K exacta mejora < 1 % (tabla de §1). Falta medir `skf` con la
  cota de los pesos reales.
- No hay `ev`: la escala de V se describe sola.
- Lo único por paso es lo que depende del dato.

**Versión del formato.**

- `kv_formato.FORMATO` lo usa también el 27B (PN81), y **no se tocó**.
- El cambio que hace falta cuando esto se enchufe:
  - subir `FORMATO` a 3;
  - sumar a `componentes()` una entrada `"qsa_kv": "sk47-v1"` que diga lo de arriba: K y V
    rotadas H256 con semilla 126, `skf` relativa a `2^ek` de la `k_norm`, V en fp16, 516 B
    por token y cabeza.
- Así un caché en disco de antes no se lee con el significado nuevo.

## 3. Kernels

| Kernel | Lanzamiento | PTX-FP / SASS-FP | Registros | Derrame | Shared | Bloques por SM |
| --- | --- | --- | --- | --- | --- | --- |
| `sk47_qsa_escribir` | 1 por capa, grilla T, 10 warps (K, V y 8 q) | 0 / 0 | 58 | 0 | 0 | 3 |
| `sk45_qsa_decode` | 1 por capa, grilla T, 4 warps | 0 / 0 | 124 | 0 | 73.744 B | 1 (por shared) |
| `sk44_qsa_decode` (referencia) | grilla T × 2 | 0 / 0 | 96 | 0 | 71.936 B | 1 |

- **sk47** hace en un solo lanzamiento la K, la V y la q:
  - por vector: bf16 a punto fijo por bloque con desplazamientos, Hadamard entera, int8
    sin dividir (como sk42) y las escalas;
  - escribe el caché y además prepara la q del decode (`sk18h_escribir2` + `prep2`
    fundidos, PLAN 4.3).
- **sk45** es la copia de sk44 con lo de §1:
  - peso de 23 bits (tabla `SK45_TAB` de 256 enteros literal, en shared);
  - `XM` juntado en la pasada A;
  - `wp` en 3 planos s8 (24 `mma` por tile de P·V en vez de 16);
  - suma en 64 bits;
  - epílogo con la Hadamard entera de O en int64 y los signos, 1/S y salida en bf16.
  - Le sobra `dcap`: t se recorta después del producto en 64 bits.
  - No necesita referencias.

**Pruebas** (`tests/idiotsavant/test_sk47.py`, `test_sk45.py`, 27 en total, todas pasan
en la RTX 3090):

- **Bit a bit contra la emulación:**
  - sk47 con 1, 9 y 36 tokens, slots de relleno, BS = 528, filas con paso, ceros,
    subnormales, enormes e inf;
  - sk45 con listas de 1, 300 y 2051 índices, 9 tokens, BS = 528, un pico, fila plana, un
    sumidero de V ×40, keys que no valen y una fila vacía;
  - lanzamientos repetidos.
- **Ida y vuelta sk47 → sk45 en la placa sobre la capa 19 real**, 16 consultas por cabeza
  KV:
  - los bits son los de las emulaciones;
  - error contra la atención exacta: cabeza 0, 0,467 % (formato en float 0,420 %, 1,11×);
    cabeza 1, 0,328 % (0,292 %, 1,12×). El tope del test es 1,2×.

**Tiempo** (`sk45_tiempo.py --fondo`, `datos/t/sk45/tiempo.json`). Condiciones:

- grafo CUDA de 64 lanzamientos, mediana de 20;
- T = 1 y 2051 índices;
- placas libres antes de medir (1 MiB y 0 % en las dos).

| Kernel | KV en L2 | 24 KV distintas (fuera de L2) |
| --- | --- | --- |
| sk44, 1 cabeza KV | 109,4 µs | 95,8 µs |
| sk44, 2 cabezas KV | 94,6 µs | 95,4 µs |
| **sk45** | **99,2 µs** | **99,9 µs** |
| sk47 (T = 1) | 4,4 µs | 4,4 µs |

- Rotar V y la escala más ancha cuestan **~4,5 µs (+5 %)** sobre sk44.
- El 109 µs de sk44 en L2 fue la primera medida de la corrida: puede ser la placa subiendo
  el reloj; no se repitió.
- **Problema de fondo, igual en sk44 y sk45**: con un bloque por token, a T = 1 trabaja 1
  de los 82 SMs (33 tiles × 2 pasadas en serie), y ~100 µs por capa son ~1 ms por paso con
  10 capas QSA.
  - El Triton de hoy parte la lista en hasta 64 pedazos para pocos programas
    (`ops/qsa.py:860-878`); no lo medí en esta forma.
  - **Antes de enchufar sk45 al decode hace falta una versión partida**: S bloques por
    token sobre tramos de tiles y una unión entera, que con el máximo por tramo es la
    cuenta de `sk18h_union4`.
  - Con T ≥ ~80 (prefill o lotes grandes) la grilla ya llena la placa.

### 3b. sk46: sk45 partido en piezas (el que se enchufa)

`sk46_qsa_partes` es una copia de sk45 (sk45 y sk44 no se tocaron) con grilla (T, P): la
pieza p recorre los tiles [p·TP, min(p·TP + TP, 33)) de la lista. TP y P = ⌈33/TP⌉ los
pone el host; en el kernel no hay divisiones. Contrato PTX-FP 0 / SASS-FP 0; 126
registros, sin derrame, 73.744 B de shared (los de sk45), 1 bloque por SM
(`ptx_recursos.py`).

**Unión exacta: mismos bits que sk45 para cualquier P.** Los pesos de sk45 dependen de
m (máximo de z de la fila) y de XM sobre la lista **entera**, y
t = ((m − z)·mqb + 2^15) >> 16 no se separa por piezas con redondeo. Una unión con el
máximo de cada pieza y renormalización entera (como `sk18h_union4`) cambia bits, así que
se eligieron dos fases:

- **fase 0** (solo si P > 1): cada pieza hace la pasada A sobre sus tiles y escribe sus
  8 máximos y su XM en `mx [T][P][16]` int32.
- **fase 1**: cada pieza junta m y XM de las P piezas (máximo) y hace la pasada B sobre
  sus tiles. Suma O (int64 [8][256]) y S (int64 [8]) con `red.add` en
  `acc [T][8·256 + 8]` (17 `RED.E.ADD.64` en el SASS). El último bloque del token
  (contador `cont [T]`, `ATOMG`) lee `acc` con `ld.cg`, lo deja en cero, pone `cont` en 0
  y hace el epílogo de sk45.
- La suma entera es asociativa: el orden de llegada no cambia un bit, y `acc` y `cont`
  quedan en cero para el lanzamiento siguiente (y para los grafos CUDA).
- Con **P = 1** la fase 1 hace la pasada A adentro y no toca `mx`, `acc` ni `cont`: es
  sk45 tal cual, en un lanzamiento.

**Por qué no un solo lanzamiento.** Una barrera entre bloques necesita los T·P bloques
residentes a la vez. Sin lanzamiento cooperativo no hay garantía, y el all-reduce entre
placas (SK-24bf) también espera activo en la placa. El costo es un lanzamiento corto más
(fase 0) solo cuando P > 1.

**S (piezas por token)**, `qsa_kv_int8_q4.elegir_piezas`: P0 = clamp(sms // T, 1, 33),
TP = ⌈33/P0⌉, P = ⌈33/TP⌉ (con 82 SMs):

| T | TP | P | bloques | lanzamientos |
| --- | --- | --- | --- | --- |
| 1 (decode) | 1 | 33 | 33 | 2 |
| 2 | 1 | 33 | 66 | 2 |
| 3–4 | 2 | 17 | 51–68 | 2 |
| 5 | 3 | 11 | 55 | 2 |
| 9 (verificación de mtp8) | 4 | 9 | 81 | 2 |
| 16 | 7 | 5 | 80 | 2 |
| 41 | 17 | 2 | 82 | 2 |
| ≥ 42 (prefill) | 33 | 1 | T | 1 |

- La shared deja un bloque por SM, así que tantas piezas como SMs.
- El resultado de una fila no depende de P ni de cuántas filas trae el lote
  (verificación de la especulación).
**Medido** (`sk45_tiempo.py --fondo`, 2026-12-06; grafo de 64, mediana de 20, 2051
índices; las dos fases juntas; cada configuración dio antes los bits de sk45_emu y dejó
las sumas en cero):

| T | TP | P | KV en L2 | 24 KV distintas |
| --- | --- | --- | --- | --- |
| 1 | 1 | 33 | 12,85 µs | **13,26 µs** |
| 1 | 2 | 17 | 14,74 µs | 15,12 µs |
| 1 | 3 | 11 | 18,11 µs | 18,39 µs |
| 1 | 4 | 9 | 20,77 µs | 21,06 µs |
| 1 | 33 | 1 | 101,26 µs | 101,86 µs |
| 9 | 4 | 9 | 27,08 µs | **29,25 µs** |
| 9 | 33 | 1 | 101,96 µs | 102,18 µs |

- A T = 1 gana la regla (TP = 1, P = 33): 7,7× más rápido que sk45 (100,6 µs).
- Con sk47 (4,38 µs) son **~17,6 µs por capa QSA a T = 1**, contra los ~41 µs por capa
  (0,41 ms / 10) del camino bf16 según el coordinador. La estimación previa era 15–19 µs.
- A T = 9, 29,25 µs más sk47 con T = 9, que no está medido.
- No se midió TP < 4 con T = 9 (más bloques que SMs).

**Pruebas** (`tests/idiotsavant/test_sk46.py`):

- En CPU (pasan): `sk46_emu` hace la cuenta pieza por pieza y da los bits de `sk45_emu`
  con TP = 1, 2, 3, 4, 5, 11, 17 y 33, en los casos de test_sk45. Además:
  - la suma de las S de las piezas es la de la lista entera;
  - las macros, la tabla y los signos son los de sk45;
  - el contrato FP (con el toolkit).
- En la placa (**pendiente**, sin GPU por ahora):
  - bits de sk45_emu y de sk45 con cada TP en los 9 casos de test_sk45;
  - `acc` y `cont` en cero después de cada lanzamiento;
  - 20 repeticiones;
  - T = 1, 9 y 64.

## 4. Conexión (hecha en el código, sin correr en la placa)

**Hecho detrás de `VLLM_Q4_KV_INT8=1`** (apagada, el camino de siempre):

- `vllm/models/qwen4_exp/nvidia/qsa_kv_int8.py`: `Qwen4QSAKVInt8`, subclase de
  `Qwen4ExpQSAAttention`. `model.py` la elige con la llave, también para la capa del MTP.
  - `get_kv_cache_spec`: `FullAttentionSpec` int8 con `state_content_bytes = 516` (página
    BS·516).
  - `bind_kv_cache`: comprueba el bloque y fija `ek` y los multiplicadores de BS.
  - `_run_qsa`: el indexador igual, sk47 y sk46 (`vllm/idiotsavant/qsa_kv_int8_q4.py`).
    Lanzamientos por capa: sk47 + sk46 (2 a T ≥ 42; 3 a T ≤ 41), contra 4 de hoy.
- **Bloque de la híbrida.** `QSAStateBackend.customize_spec` (`common/qsa_cache.py`) da
  el spec de un token en int8 con la llave: ese backend es el primero que no es SSM y la
  alineación de vLLM saca de él la página de atención por token. Con 516 B el bloque es
  16·⌈página GDN / (16·516)⌉: 2080 con K = 0 y 2096–2224 con K = 1..9, lo que prueba
  `test_qsa_ring.py`. Los specs propios de esos cachés no cambian.
- **`ek`** = ⌈log2(16·max|1+γ_k|/127·(1 + 2^-6))⌉, de `k_norm.weight` al ligar el caché.
  - Queda en `~/.cache/vllm/idiotsavant/qsa_kv_int8/ek-<clave>.json`, con clave = sha256
    del formato (`sk47-v1`), el dtype y los bytes de los pesos.
  - Al releerlo se valida la clave, el formato y que el `ek` guardado sea el de la cuenta.
    Si no valida, se reescribe y se avisa.
  - En el paso no se calcula nada.
- **Indexador**: sin cambios, bf16.
- **MTP**: la misma subclase, con su propio `ek`.
- **Especulación**: filas independientes del lote (§3b).
- **Prefill**: opción (a) de abajo, sk46 con P = 1 (un lanzamiento por capa).
- **Memoria**: `pruebas_q4.py --kv-int8` anota los tokens de KV que reserva vLLM y el
  bloque, y `pruebas.tsv` los guarda en toda corrida.
- **No se tocó** `kv_formato.py`, porque lo usa el 27B. `FORMATO` no subió, así que un
  caché en disco de PN81 no distingue la KV int8. El camino int8 no usa ese caché.

El plan original sigue abajo como referencia.

### Plan original

Archivos de `vllm/models/qwen4_exp/nvidia/` (no son del 27B):

1. **Levantar la restricción de bf16**, solo cuando la llave nueva (`VLLM_Q4_KV_INT8=1`,
   propuesta) esté prendida:
   - `qsa.py:71` (`supported_kv_cache_dtypes`), `qsa.py:113` y `qsa.py:151` (impl);
   - `qsa.py:190` (`cache_dtype`) y `qsa.py:285` (`kv_cache_torch_dtype`).
   - La KV del dueño QSA es **otro spec**: `get_kv_cache_spec` (`qsa.py:335`) tiene que dar
     un `FullAttentionSpec` con dtype int8 y `head_size` tal que `page_size_bytes` sea
     `BS · 516` (o un spec propio con `page_size_bytes` explícito). Hoy el split
     `kv_cache.transpose(1, 2).split(head_size)` (`qsa.py:148`) supone K|V bf16
     intercalados por token.
2. **Escritura**: `impl.do_kv_cache_update` (`qsa.py:382`, que hoy es
   `reshape_and_cache_flash`) pasa a **sk47**.
   - Recibe la q, la k y la v que salen de `_project_qkv_gate` (`qsa.py:410`, después de
     `q_norm`/`k_norm` y RoPE, dentro de `fused_qk_rmsnorm_rope_gate`), `slot_mapping` y
     el `ek` de la capa.
   - Devuelve q8 y mqb (búferes por capa del tamaño de `max_num_batched_tokens`, como
     `topk_indices_buffer`).
   - **La q se rota en sk47, sin lanzamiento extra**: el mismo lanzamiento que escribe la
     KV.
   - No se puede plegar en `q_proj` porque va después de la norma y de RoPE. Tampoco en
     `fused_qk_rmsnorm_rope_gate`, que es de upstream y del 27B
     (`model_executor/layers`).
3. **Decode**: `impl.forward_qsa` (`qsa.py:389`, hoy `output.zero_()` +
   `qsa_sparse_paged_attention` = split-K + merge, `ops/qsa.py:812-952`) pasa a **sk45**
   con `topk_indices_buffer`, `token_to_req` y `block_table`.
   - Sale bf16 ya des-rotada: la compuerta (`qsa.py:439`) y `o_proj` no cambian.
   - Antes, la versión partida de §3.
4. **Prefill**: la QSA no tiene un camino denso aparte. Cada token, también en el prefill,
   atiende su lista de ≤ 2051 índices con el mismo kernel (`ops/qsa.py:229`). Dos
   opciones:
   - **(a)** sk45 también para el prefill. Con miles de tokens la grilla llena la placa y
     lee ~776 B por key (K dos veces, V y escalas) contra los 1.024 del bf16. Es lo más simple y no necesita decuantizar.
   - **(b)** Decuantizar a bf16 las páginas que toca el lote:
     - un kernel por capa: K queda rotada, V se des-rota al decuantizar;
     - después, el Triton de hoy con la q rotada en bf16 (sk47 puede dejarla también en
       bf16);
     - cuesta un lanzamiento y un búfer bf16 de las páginas tocadas.
   - Recomiendo **(a)**, midiendo pp contra hoy.
5. **Indexador** (`indexer_qsa.py`): no cambia. Su caché (`raw_key_cache` y
   `compressed_key_cache`, `indexer_qsa.py:155-171`, bf16, 64 B por token) es aparte y
   sigue en bf16.
6. **MTP**: la capa del MTP es `full_attention` (`mtp.py:208`) con el mismo
   `Qwen4ExpQSAAttention` (`model.py:261`). Lleva el mismo formato y el mismo cambio, y su
   `ek` sale de su propia `k_norm`. `compact_topk_indices` (`mtp.py:260`) no cambia.
7. `kv_formato.py`: el cambio de §2.

**Memoria** (por capa QSA, por placa, por token):

| | Hoy | Con la KV int8 |
| --- | --- | --- |
| KV principal | 1.024 B | 516 B |
| Indexador | 64 B | 64 B |
| **Total** | **1.088 B** | **580 B (−47 %, 1,88× más tokens)** |

Con las 10 capas QSA más la del MTP son 11,97 KB contra 6,38 KB por token y por placa.

**Lanzamientos por capa QSA y por paso de decode**, solo la parte de la atención; el
indexador y la compuerta no cambian:

| Paso | Hoy | Con sk47/sk45 |
| --- | --- | --- |
| escritura de la KV | `reshape_and_cache_flash` (1) | **sk47** (1, con la q) |
| salida a cero | `output.zero_()` (1) | — |
| atención | split-K + merge (2 con pocos programas; 1 si `num_splits == 1`) | **sk45** (1) |
| **Total** | **4** | **2** (3 con una sk45 partida y su unión) |

## 5. Atajos y lo que falta

- **El enchufe está escrito pero no corrió en la placa**: ni sk46 en la GPU, ni el
  servidor con `--kv-int8` (§4). Los tiempos de sk46 son estimados.
- **La cota de `ek` desde `k_norm` no está medida** con los pesos reales: el estudio usó la
  calibración. La prueba en CPU comprueba que no satura en el peor caso.
- **La q en int8 es lo que queda del exceso** (1,24× en la subcapa de la capa 19). Con q en
  dos planos bajaría a ~1,02×: no está hecho.
- **Lo enterizado, verificado en la placa**: sk44, sk45 y sk47, bit a bit contra sus
  emulaciones. Lo de §1 es una emulación vectorizada que reproduce sk44 bit a bit. Sus
  filas para sk45 son el modelo en float del formato, y su número coincide con la ida y
  vuelta real (capa 19: 0,377 % en 64 filas contra 0,33–0,47 % en 16 filas por cabeza).
