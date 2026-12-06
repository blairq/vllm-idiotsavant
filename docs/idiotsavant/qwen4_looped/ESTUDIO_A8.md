# Estudio A8: int8 de activaciones y KV int8 rotada en Qwen4 (2026-12-06)

Pregunta: con activaciones int8 y KV int8, ¿sirve Hadamard + int8 por token (por
token-cabeza en la KV)? ¿Hay algo mejor que entre en los kernels enteros de sm86?

**Respuesta.** Sí: con datos reales, la Hadamard baja el error int8 entre 1,25× y 4,5×
según la familia (salvo `o_proj` de la capa 19, donde la H por cabeza no gana nada), y ningún otro esquema que entre en los kernels le gana. Recorte,
SmoothQuant, μ-law y escala estática quedan todos atrás. Dos correcciones al plan:

- `o_proj` y `out_proj` piden una H más ancha que la de una cabeza.
- En la KV conviene rotar K y también V.

La ruta entera de `sk44` tiene un problema de resolución en la escala de V que hay que
arreglar antes de fijar el formato.

## Datos

**Reales** (`estudio_a8.py todo`, corrida del 2026-12-06, 4 min 26 s, registro
`datos/t/estudio_a8/avance.log`):

- Se recalcularon en CPU las capas 3, 4, 19, 20, 37 y 39 desde los residuos de
  `datos/t/capas/base32`: 2 ventanas × 2048 tokens de `calib.eval.npy`, pesos BF16
  editados.
- La ventana 0 calibra (escala estática, recorte, SmoothQuant) y todo se mide en la
  ventana 1.
- El error de salida se mide con los pesos W4 servidos (`datos/q4-w4`); la HC y el
  lm_head usan sus pesos BF16.
- Resultados: `lineales.tsv`, `kv.tsv`, `validacion.tsv` (todo en `datos/t/estudio_a8/`).

**Validación** (`validacion.tsv`): error relativo de la capa recalculada contra la
guardada en base32, ventanas v0 / v1, con tope 1e-4.

| Capa | v0 | v1 | Resultado |
| --- | --- | --- | --- |
| 3 | 3,3e-7 | 3,6e-7 | ok |
| 4 | 3,4e-7 | 3,5e-7 | ok |
| 19 | **1,1e-3** | **1,3e-3** | MAL |
| 20 | 2,5e-5 | 2,5e-5 | ok |
| 37 | **3,2e-4** | 2,2e-7 | MAL |
| 39 | **2,4e-4** | 5,0e-7 | MAL |

- **Capas 37 y 39**: la ventana de evaluación (v1) coincide a 1e-7, así que sus cifras
  son de las mismas activaciones que base32.
- **Capa 19**: CPU y placa difieren en un 0,1 % de la salida en las dos ventanas. La
  causa no está verificada; puede ser un empate en el top-k del router que cambia un
  experto en algún token.
- **Qué vale de la capa 19**: sus activaciones son un forward real del modelo sobre la
  misma entrada, y los errores que se miden (0,3–3 %) son 3 a 30 veces mayores que esa
  diferencia. Sirven para comparar esquemas, pero no son bit a bit las de base32.
- **Formas**: 2048 filas por familia (16.384 en `down_proj`, que son 8 expertos por
  token).
- **Máscara de la QSA**: causal en las 3 capas (0 entradas distintas). El indexador elige
  todo con 2048 tokens.

**Sintéticos** (cresta de B7 + pesos reales; ver Anexo): quedan solo como contraste. Lo
real los reemplaza.

## 1. Lineales: error relativo de la salida, datos reales

Columnas:

- **bf16**: la activación en bf16, que es como se sirve hoy.
- **token**: int8 por token, sin rotar.
- **plan**: int8 por token con la rotación de `cuant.rotacion_de`.
- **mejor H**: Hadamard del ancho entero de la fila.

Rangos sobre las capas medidas. Fuente: `lineales.tsv`.

| Familia (capas) | bf16 | token | plan | mejor H | plan / bf16 |
| --- | --- | --- | --- | --- | --- |
| `qkv_proj` (3, 19, 39) | 0,05–0,09 % | 0,57–0,93 % | **0,25–0,42 %** | = plan (H2048 s) | 4,5–4,8× |
| `indexer` (3, 19, 39) | 0,09–0,10 % | 0,82–0,97 % | 0,38–0,46 % | = plan | 4,0–4,6× |
| `in_proj_qkvz` (4, 20, 37) | 0,07–0,09 % | 0,55–0,74 % | 0,28–0,38 % | = plan | 4,2–4,8× |
| `moe` (todas) | 0,11–0,13 % | 0,84–1,15 % | 0,50–0,67 % | = plan | 4,7–5,0× |
| `down_proj` (todas) | 0,16–0,19 % | 2,15–2,85 % | 0,63–0,83 % | = plan (H512) | 4,0–4,5× |
| `down_proj_comp` (todas) | 0,13–0,20 % | 1,60–2,69 % | 0,56–0,87 % | = plan | 3,9–4,4× |
| `o_proj` c3 / c19 / c39 | 0,19 / 0,63 / 0,28 % | 2,28 / 3,53 / 3,26 % | **1,13 / 3,50 / 1,69 %** (H256) | 0,91 / 2,99 / 1,39 % (H4096) | 5,6–6,0× (plan), 4,8–4,9× (H4096) |
| `out_proj` c4 / c20 / c37 | 0,12 / 0,24 / 0,20 % | 2,04 / 2,83 / 7,47 % | **1,07 / 1,88 / 2,03 %** (H128) | 0,61 / 1,16 / 1,04 % (H4096) | 7,9–10× (plan), 4,9–5,2× (H4096) |
| `xn_attn`, `xn_mlp` (HC, 8192) | 0,05–0,08 % | 0,59–1,49 % | sin plan | 0,28–0,58 % (H8192) | ~5–7× |
| `up_attn`, `up_mlp` (HC, 256) | 0,08–0,13 % | 0,63–2,29 % | sin plan | 0,21–0,57 % (H256) | 1,6–4,7× |
| `xn_final` / `lm_head` | 0,06 / 0,18 % | 2,04 / 3,95 % | sin plan | 0,41 / 0,80 % (H8192 / H2048) | 6,8 / 4,4× |

**Lo que dicen los datos reales:**

- **La ganancia de rotar** es de 1,7–2,3× en `qkv_proj`/`in_proj`, 1,25–2,2× en `moe`,
  2,7–4,5× en `down_proj` y 1,5–3,7× en `out_proj`. Es menor que en lo sintético, pero real en
  todas las familias.
- **Con H, el error int8 queda en ~4–5× el de bf16** en casi todo.
- **Las únicas familias que pasan del 1 % con la rotación del plan** son `o_proj` y
  `out_proj`:
  - Su rotación por cabeza (H256 y H128) no iguala las cabezas entre sí.
  - La H del ancho entero (4096) baja el error un 14–19 % en `o_proj` y un 38–49 % en
    `out_proj`, y deja la relación con bf16
    igual que en el resto de las familias (~5×).
  - En `o_proj` c19 hasta bf16 da 0,63 %: la salida de esa capa se cancela y cualquier
    ruido pesa más. Ahí el 3 % es amplificación de los pesos, no una falla del int8.
- **H2048 por placa** (TP=2: cada placa rota sus 2048 con signos y tiene su escala;
  `estudio_a8.py extra`, `datos/t/estudio_a8/extra.tsv`, corrida de 17 s): **iguala o
  mejora la cota H4096** en las seis capas.

  | Capa | plan (H por cabeza) | H4096 | H4096, 2 escalas | **H2048 por placa, 2 escalas** | sin H, 2 escalas | bf16 |
  | --- | --- | --- | --- | --- | --- | --- |
  | `o_proj` c3 | 1,13 % | 0,91 % | 0,87 % | **0,87 %** | 1,93 % | 0,19 % |
  | `o_proj` c19 | 3,50 % | 2,99 % | 2,89 % | **2,91 %** | 3,02 % | 0,63 % |
  | `o_proj` c39 | 1,69 % | 1,39 % | 1,34 % | **1,29 %** | 2,83 % | 0,28 % |
  | `out_proj` c4 | 1,07 % | 0,61 % | 0,58 % | **0,57 %** | 1,70 % | 0,12 % |
  | `out_proj` c20 | 1,88 % | 1,16 % | 1,11 % | **1,11 %** | 2,51 % | 0,24 % |
  | `out_proj` c37 | 2,03 % | 1,04 % | 0,99 % | **0,96 %** | 5,59 % | 0,20 % |

  Con H2048 por placa, `o_proj` y `out_proj` quedan en 4,6–4,9× su bf16, como las demás
  familias (SQNR de la activación 41,7–42,3 dB). Frente al plan, el error baja un 17–24 %
  en `o_proj` y un 41–53 % en `out_proj`.
- **Recorte óptimo**: sale r = 1,0 en todo salvo `xn` (r = 0,95, gana ~1 %). No paga.
- **SmoothQuant α = 0,5**: peor que el plan en todas las filas y a menudo peor que sin
  rotar (`down_proj` 2,5–3,3 % contra 0,6–0,8 %). Además pide GPTQ nuevo. Descartado.
- **Escala estática por tensor**: 1,5–27 %. Descartada.
- **μ-law** (0,4–4,8 %): siempre peor que H y no entra en `mma` s8.
- **int16**: < 0,015 %, pero Marlin no tiene camino int16.
- **Dos escalas por token con H**: 4–6 % menos de error, y salen gratis en las lineales
  de fila con TP=2 (`o_proj`, `out_proj`, `down_proj`).
- **HC**: `xn` (8192) y `up` (256) no tienen rotación en el plan porque hoy van en BF16.
  Si la HC se cuantiza a int8 (G-HC), sin rotar daría 0,6–2,3 % y con H 0,2–0,6 %. O
  sea: **la HC en int8 necesita rotar sus entradas**:
  - una FWHT de 8192 (o de 2048 por stream: H512 por bloques da 0,36–0,39 % en c3 y c4,
    contra 0,28–0,32 % con H8192);
  - una FWHT de 256 dentro de `sk41`.

## 2. KV de la QSA, datos reales (`kv.tsv`)

Esquemas:

- **th**: int8 por (token, cabeza).
- **thH**: lo mismo, con signos + Hadamard 256 dentro de la cabeza.
- **subcapa**: atención + compuerta + o_proj, que es lo que llega al residuo.

Capas 3 / 19 / 39.

| Esquema | Logits | KL atención | P·V | Subcapa |
| --- | --- | --- | --- | --- |
| K bf16, V bf16 (hoy) | 0,080 / 0,066 / 0,092 % | 3,7 / 6,2 / 4,5e-6 | 0,13 / 0,08 / 0,12 % | 0,14 / 0,24 / 0,17 % |
| K th, V th | 0,34 / 0,29 / 0,40 % | 6,4 / 11,9 / 8,7e-5 | 0,63 / 0,39 / 0,62 % | 0,67 / 1,03 / 0,92 % |
| K thH, V th | 0,33 / 0,25 / 0,38 % | 5,3 / 7,5 / 5,8e-5 | 0,61 / 0,34 / 0,57 % | 0,65 / 0,94 / 0,90 % |
| **K thH, V thH** | 0,33 / 0,25 / 0,38 % | 5,3 / 7,5 / 5,8e-5 | **0,50 / 0,30 / 0,48 %** | **0,55 / 0,90 / 0,73 %** |
| K thH, V th + q int8 (lo que emula `sk44` en float) | 0,47 / 0,35 / 0,53 % | 8,6 / 11,2 / 9,5e-5 | 0,66 / 0,38 / 0,61 % | 0,72 / 1,14 / 0,95 % |
| Una escala por token para las 2 cabezas (K y V) | 0,37 / 0,31 / 0,43 % | | 0,70 / 0,43 / 0,73 % | 0,74 / 1,13 / 1,04 % |

**Por separado** (la otra mitad en fp32):

- **Rotar K baja**:
  - el error de logits un 3 / 15 / 6 %;
  - el KL de la atención un **16 / 37 / 34 %**;
  - el P·V que se debe a K un **11 / 28 / 31 %**;
  - el peor logit de la capa 19, de 0,21 a 0,09.
- **Rotar V** baja su P·V un **24 / 18 / 19 %**.
- **Equalizar K por canal** no agrega nada sobre la H.

Por el criterio que dejé escrito (no adoptar si la ganancia es < 10 %), **la rotación
paga para K y también para V**.

**Cresta real por token-cabeza** (`extra.tsv`, ventana 1), p99 sin rotar → con H256:

| Capa | K | V |
| --- | --- | --- |
| 3 | 4,45 → 4,00 (máx 5,27 → 4,77) | 6,05 → 3,98 (máx 8,02 → 4,74) |
| 19 | **9,03** → 3,92 (máx 10,5 → 4,6) | **11,66** → 3,89 (máx 13,7 → 4,4) |
| 39 | 4,62 → 4,10 (máx 7,30 → 4,68) | 7,92 → 3,95 (máx 9,48 → 4,62) |

Por el criterio (no rotar solo si la cresta es ≤ ~5 **y** la ganancia < 10 %):

- **K en las capas 3 y 39**: cresta ≤ 5, pero el KL de la atención baja 16 % y 34 %.
  Rotar paga, aunque menos.
- **K en la capa 19**: cresta 9, paga claramente.
- **V**: cresta 6–11,7 en las tres capas, y la H la deja en ~3,9. Paga.

La V real tiene más outliers que la K: a la K la contiene `k_norm`; la V no tiene norma.

**`sk44` entero contra el mismo esquema en float** (64 consultas de la segunda mitad,
mismas filas):

| Capa | sk44 entero | float | Relación | Mediana de `svf` |
| --- | --- | --- | --- | --- |
| 3 | 1,04 % | 0,63 % | 1,6× | 131 |
| 19 | 1,88 % | 0,33 % | **5,7×** | **24** |
| 39 | 1,03 % | 0,63 % | 1,6× | 121 |

- **Qué es `svf`**: la escala de V en 11 bits relativa a 2^ev, con margen 64
  (`sk44_emu.py:47`, `:53`, `:244`).
- **Efecto aislado en float** (fila `escala svf de sk44`): redondear la escala de V a esa
  grilla suma **+49 % en la capa 19** (P·V de 0,34 a 0,51 %) y +2 % en las capas 3 y 39.
- **El efecto en la ruta entera es mayor**:
  - el peso del softmax (Q15) se multiplica por `svf` y se baja 11 bits
    (`wp = (w·svf + 2^10) >> 11`, `sk44_emu.py:133`, `sk44_qsa_decode.cu:338`);
  - con `svf` ≈ 24 el producto queda con ~9 bits y los pesos chicos se van a 0.
- **Lo separado y lo no separado**: aislada en float, la escala de V explica ~1/9 del
  exceso de la capa 19 (+0,17 puntos de 1,55). El resto, ~1,4 puntos, es la pérdida de
  la multiplicación `w·svf >> 11` más el softmax en Q8 y q int8, y no está separado.
- **Causa**: en la capa 19 algún token (sumidero o activación masiva, sin verificar) pone
  el máximo de V de la capa ~10–20× por encima de la V típica de un token-cabeza.

**`VSH = 15` contra 11, en float** (`extra.tsv`; K exacta, V int8 por token-cabeza; el
error de P·V con la escala exacta es el piso):

| Capa | VSH = 11 | VSH = 15 | escala exacta | mediana de `svf` 11 → 15 |
| --- | --- | --- | --- | --- |
| 3 | 0,551 % | 0,538 % | 0,538 % | 131 → 2099 |
| 19 | **0,474 %** | 0,283 % | 0,282 % | 24 → 385 |
| 39 | 0,532 % | 0,516 % | 0,516 % | 121 → 1935 |

**Control.** Las filas con escala exacta coinciden con `K fp32 | V th` de `kv.tsv`
(5,382 / 2,819 / 5,161e-3), y el aumento por VSH = 11 es del mismo orden que la fila
`escala svf de sk44` de `kv.tsv`:

- en `kv.tsv` +1,7 / +49 / +2,2 %, medido con K rotada;
- en `extra.tsv` +2,4 / +68 / +3,1 %, medido con K exacta.

Las cifras absolutas difieren porque esa fila de `kv.tsv` lleva también el error de K.
La simulación de `svf` es coherente.

**En float, 15 bits cierran la parte de la escala**: queda a 0,5 % del piso en la capa 19
y a 0 % en las capas 3 y 39. Lo que queda del exceso entero de la capa 19 (1,88 % contra
0,33 %, ~1,4 puntos) no lo explica el redondeo de la escala en sí.

**Sin medir**: si subir `VSH` también arregla el producto entero `w·svf >> 11`. Es la
hipótesis principal, porque con `svf` ≈ 24 deja ~9 bits por peso. Probarlo pide
`sk44_emu` con VSH = 15, un archivo de kernels que no es mío.

**Arreglo propuesto (la parte entera sin medir):** subir `VSH` de 11 a 15.

- Qué cambia, en `sk44_emu.py:47` y `sk44_qsa_decode.cu:85`:
  - `svf` ocupa sus 15 bits, `≤ 32767`, guardado igual en int16;
  - en la escritura, el desplazamiento pasa de `>> (32 + ev)` a `>> (28 + ev)`
    (`sk44_emu.py:244`; en el escritor de Qwen4, que hoy es `sk18h_escribir2.cu:102-105`
    y será `sk47`);
  - el recorte pasa a `1 << 15` (`sk44_emu.py:132`, `sk44_qsa_decode.cu:329`);
  - el exponente del epílogo pasa de `ev + 11` a `ev + 15`.
- Rangos: `w·svf` ≤ 32639 · 32767 < 2^30 entra en int32, y `wp` sigue ≤ 32639, que
  cabe en los planos hi/lo s8.
- Resolución: la escala de V pasa de ~9 a ~13 bits en la capa 19.
- **No tocar el `sk18h_escribir2` del 27B en producción**: el cambio va en el camino de
  Qwen4.

## 3. Recomendación

### KV (prioridad del dueño)

**Predeterminado: int8 por token-cabeza con K rotada (signos + H256).** Es el formato que
ya escriben `sk18h_escribir2` y `sk44_emu` y que lee `sk44_qsa_decode`.

- **V también rotada.** Sobre K rotada gana 5–19 % en la subcapa; cuesta una FWHT 256
  en el epílogo de `sk44` antes de la compuerta, como `sk18i_salida` con `ROTV=1` en el
  27B.
- **Error esperado**: subcapa 0,55–0,90 % contra 0,14–0,24 % de bf16, unas 4× (en
  float, sin las pérdidas de la ruta entera).

Costo de la rotación:

| Dónde | Costo |
| --- | --- |
| Escritura | FWHT en registros dentro del mismo kernel; cero lanzamientos |
| Lectura de K en decode | 0 en `sk44`: la q se rota en el kernel que ya la cuantiza (`sk18h_prep2` / `preparar_q`). No se puede plegar en q_proj: va después de q_norm y de RoPE |
| Prefill | decuantizar a fp16 (K queda rotada) y rotar q, como `_rotar_q_prefill` (`sk18_attn.py:189`); en el 27B, −1,4 % de prefill a 10 mil tokens |
| Indexador | no cambia |
| Formato | subir `kv_formato.FORMATO`; la capa MTP usa el mismo formato |

**Condición previa: el arreglo de `svf`.** Sin él, la ruta entera da 1,6–5,7× el error
del mismo esquema en float, y eso borra la ganancia de rotar.

**Qué me haría no recomendarlo:** que el KL de punta a punta con la KV int8 supere el
tope de G1 aun con K y V rotadas y `svf` arreglado. En ese caso esa capa va en bf16.

### Por familia

| Familia | Esquema | Error real | ¿≤ 1 %? | Costo | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| `qkv_proj`, `indexer`, `in_proj_qkvz`, `moe` (+ router con gate·R) | token + H2048 con signos | 0,25–0,67 % | sí | 1 FWHT 2048 por subcapa (`sk42_had_q8`) | GPTQ con W·R |
| `down_proj`, `down_proj_comp` | token + H512 | 0,56–0,87 % | sí | dentro de `sk23m` | GPTQ con W·R |
| `o_proj` | token + **H2048 por placa** (en lugar de H256 por cabeza), 2 escalas | 0,87 / 2,91 / 1,29 % (4,6× su bf16) | no en c19 y c39, por la cancelación de la salida (bf16 ya da 0,63 / 0,28 %) | FWHT 2048 en vez de 8×256, mismo lanzamiento | GPTQ con la rotación nueva |
| `out_proj` | token + **H2048 por placa** (en lugar de H128 por cabeza), 2 escalas | 0,57 / 1,11 / 0,96 % (4,7–4,9× su bf16) | casi (c20 1,11 %) | ídem | GPTQ con la rotación nueva |
| HC `xn`, `up` | si G-HC la cuantiza: H8192 (o H2048 por stream) y H256 | 0,2–0,6 % | sí | FWHT 8192 + 256 (`sk42`, `sk41`) | pesos HC rotados |
| `lm_head` | entrada en bf16, como hoy | 0,18 % | — | — | — |
| KV QSA | th, K y V rotadas (V sujeta al epílogo) | subcapa 0,55–0,90 % | sí | 0 lanzamientos | no toca pesos |

**Qué tiene que llevar el checkpoint nuevo:**

1. GPTQ con la Hessiana rotada (`cuant.rotar_hessiana`, sin recalibrar) para todas las
   lineales W4, con estas rotaciones de entrada:
   - H2048 con signos para `in_proj_qkv/z/a/b`, `q/k/v_proj`, `index_qk_proj`, `gate_up`
     de los expertos y del compartido, y `shared_expert_gate`; el router en fp16, con
     `gate·R`;
   - H512 para los `down_proj`;
   - **H2048 por placa para `o_proj` y `out_proj`**, que cambia el plan.
2. **Sin calibración de A8**: la escala es dinámica por token, sin recorte ni estática.
3. HC en BF16, salvo que G-HC decida otra cosa: es otro trabajo. Si se cuantiza, rotar
   como se dijo arriba.
4. `lm_head`: este estudio solo mide la activación. Guardarlo en int4 es una cuestión de
   pesos que no medí.
5. El bloque `residual_rotation` (modo `entrada`, semilla, bloque por familia) que
   `opciones.py` todavía no lee (ANALISIS §15).

## 4. Lo que falta para decidir

1. **KL de punta a punta.**
   - La herramienta existe: `simular_w4a8.py`, con las opciones `--kv int8|sk44`, A8 y
     rotación (PLAN, bloque C):

         python tools/idiotsavant/qwen4_looped/simular_w4a8.py --modelo datos/q4-bf16 \
           --ple datos/q4-fp8 --edicion ... --ventanas eval.npy --ref datos/t/ref_ed.npz \
           --pesos fp --sin-a8 --sin-rotar todas --kv int8 --indexer fp16 --tabla c3.tsv

   - **Faltas**: no tiene una opción `thH` de K/V en float, ni H por placa para
     `o_proj`/`out_proj`; no está envuelta en `panel_q4.py` ni anotada en COMO_PROBAR; y
     C2 se quedó sin memoria en la placa.
   - Hay que agregarle esas opciones y su fila antes de correrla.
2. **`sk44_emu` con `VSH = 15`**, sobre las mismas 64 consultas de las capas 3, 19 y
   39: si el exceso entero de la capa 19 baja de 1,88 % hacia 0,33 %. Pide tocar
   `sk44_emu.py` y `sk44_qsa_decode.cu`, que son de otro trabajo.

## Anexo: estimación previa sin datos reales

`analitico.tsv` (cresta de B7 → SQNR) y `sint_lineales.tsv` / `sint_kv.tsv` (activaciones
sintéticas) se hicieron antes de la captura. Su ordenamiento de esquemas coincide con lo
real; sus magnitudes no:

- lo sintético daba ganancias de H de ~3× en `qkv_proj` (lo real, 1,8–2,3×);
- no veía la diferencia entre cabezas de `o_proj`/`out_proj`;
- daba la K casi gaussiana (ganancia de rotar de 4–7 %, contra 16–37 % en el KL real).

Lo real de este documento reemplaza esas estimaciones.
