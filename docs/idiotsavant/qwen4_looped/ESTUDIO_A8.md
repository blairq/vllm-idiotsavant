# Estudio A8: int8 de activaciones y KV int8 rotada en Qwen4 (2026-12-06)

Pregunta: con activaciones int8 y KV int8, ¿sirve Hadamard + int8 por token (por
token-cabeza en la KV)? ¿Hay algo mejor que entre en los kernels enteros de sm86?

**Estado de los datos.** No hay capturas reales de las entradas de cada subcapa ni de la
K/V de la QSA: `capas_q4.py` guarda solo el residuo de 4 streams y las salidas de la
atención y del MoE (`datos/t/capas/base32/`). La captura real está escrita y **sin
correr** (pide aprobación, abajo). Lo que sigue sale de:

- **real, Qwen4**: la cresta de B7 (`datos/t/cresta.tsv`) llevada a SQNR con
  `SQNR = 52,9 − 20·log10(cresta)` (int8 simétrico por fila, ruido de redondeo
  uniforme). Archivo: `datos/t/estudio_a8/analitico.tsv`.
- **sintético con pesos reales**: pesos W4 servidos (`datos/q4-w4`, capas 3, 19, 37 y
  39) y activaciones gaussianas con 4 outliers por fila ajustados a la cresta medida de
  esa capa y familia, en dos modelos (`canal`: canales fijos; `token`: al azar).
  Archivos: `sint_lineales.tsv`, `sint_kv.tsv` (mismo directorio). La fórmula vale por
  fila; el SQNR de todo el tensor lo mandan las filas de cresta alta: con la cresta
  mediana la fórmula queda a 0,2–0,5 dB del sintético donde p50 y p99 están cerca
  (`in_proj_qkvz`, `moe`, `out_proj` de la capa 37) y sobreestima 1,4–5,7 dB donde no
  (`qkv_proj` c3: 37,6 contra 31,9). Por eso las tablas usan la p99.
- **real, otro modelo (27B, Qwen3.8)**: la tabla de KV de
  `genesis-vllm-patches/README.md` §"What each KV format actually costs" (volcados
  reales, capas 3 y 35, 8.204 tokens).

Scripts: `tools/idiotsavant/qwen4_looped/estudio_a8_sint.py` (lo de hoy, solo pesos, ~2
min en CPU) y `estudio_a8.py` (la captura real, sin correr).

## 1. Lo que concluyó G0a y lo que agrega este estudio

B7 (PRUEBAS_GPU.md, `cresta.tsv`): cresta p99 sin rotar 14–38 en todas las familias; con
la rotación del plan 3,2–4,8, salvo `o_proj` 8,9 y `out_proj` 36,8 → "se rotan todas".
En SQNR int8 por token (`analitico.tsv`, mediana sobre capas de la cresta p99 de filas;
"peor" = peor capa):

| Familia | dim / bloque del plan | sin rotar p99 (peor) | con plan p99 (peor) |
| --- | --- | --- | --- |
| `in_proj_qkvz` | 2048 / 2048 s | 31,1 (24,1) dB | 39,7 (39,3) dB |
| `qkv_proj`, `indexer` | 2048 / 2048 s | 30,3 (22,1) | 39,7 (39,7) |
| `moe` (gate_up, router) | 2048 / 2048 s | 33,4 (26,6) | 39,7 (39,5) |
| `down_proj` (expertos) | 512 / 512 | 28,3 (26,0) | 40,6 (40,5) |
| `down_proj_comp` | 512 / 512 | 29,4 (27,1) | 40,6 (40,3) |
| `o_proj` | 4096 / **256 por cabeza** | 30,4 (24,4) | **36,6 (33,9)** |
| `out_proj` (GDN) | 4096 / **128 por cabeza** | 25,3 (21,2) | **33,2 (21,6)** |
| `lm_head` (hoy sin rotar) | 2048 / — | 25,6 | 39,8 si se rotara |
| bf16 (hoy, referencia) | — | ~55 dB (sintético, `sint_lineales.tsv`) | |

40 dB ≈ 1,0 % de error relativo; 33 dB ≈ 2,2 %; 21,6 dB ≈ 8,3 %. bf16 da 0,15–0,19 % en la
salida de la lineal (`sint_lineales.tsv`, filas `bf16 (hoy)`).

**Lo nuevo:** la rotación por cabeza de `o_proj` y `out_proj` deja la diferencia de
magnitud *entre* cabezas (cresta rotada p99 9,6 y hasta 36,8 en `out_proj`). Una Hadamard
del ancho entero de la fila (por placa: con TP=2 cada placa ve 8 o 16 cabezas = 2048)
la reparte; con Hadamard de cualquier vector las coordenadas salen casi gaussianas, así que
se espera cresta ~4–4,5 y ~40 dB. *Esto es un supuesto*: el sintético no modela la
disparidad entre cabezas (ahí H128 y H4096 empatan) y hay que confirmarlo con la captura.

## 2. Esquemas comparados (sintético, pesos reales; `sint_lineales.tsv`)

Error relativo de la salida de la lineal, capa 3 `qkv_proj` / capa 37 `out_proj`,
modelo `canal` (el `token` da lo mismo salvo donde se indica):

| Esquema | qkv_proj c3 | out_proj c37 | Comentario |
| --- | --- | --- | --- |
| bf16 (hoy) | 0,18 % | 0,18 % | |
| tensor, escala estática (calibrada en otra ventana) | 13,5 % | 9,3 % | descartado |
| por token | 2,55 % | 6,6 % | |
| por token, 2 escalas (mitades) | 2,55 % | 6,6 % | ≈ por token |
| por token + H del plan | **0,80 %** | **0,86 %** (H128) | |
| por token + H completa | 0,80 % | 0,71 % (H4096) | |
| por token + H completa, 2 escalas | 0,74 % | 0,56 % | gratis con TP=2 fila |
| recorte óptimo en MSE (con o sin H) | r = 1,0 siempre | r = 1,0 | no paga |
| SmoothQuant α=0,5 + token | 1,24 % (`token`: 5,3 %) | 1,28 % (`token`: 19 %) | peor que H; pide GPTQ nuevo |
| μ-law 8 bits | 1,12 % | 0,64 % | no entra en `mma` s8 |
| int16 por token | 0,01 % | 0,03 % | Marlin no tiene camino int16 |

Con H, el error de salida ≈ el de la activación (40–42 dB → 0,7–0,9 %), ~4–5× el piso de
bf16. Recorte, SmoothQuant y μ-law no le ganan a la Hadamard en ningún caso medido; el
SmoothQuant además empeora mucho si los outliers no caen siempre en los mismos canales.

## 3. KV de la QSA (prioridad del dueño)

Esquemas: `th` = int8 por (token, cabeza) sin rotar; `thH` = lo mismo con signos +
Hadamard 256 dentro de la cabeza (lo que hacen `sk18h_escribir2` y `sk44_emu`). Error
relativo de logits q·k, KL de la atención, error de P·V y de la subcapa entera
(compuerta + o_proj W4).

**Sintético** (`sint_kv.tsv`; entrada sintética por q/k/v_proj W4, q_norm/k_norm y RoPE
reales; la K sale casi gaussiana, cresta p50/p99 ≈ 3,2/4,5, y la atención es casi
uniforme, lo que infla el error relativo de P·V):

| Capa | K bf16 \| V bf16 (P·V) | K th \| V th | K thH \| V th | K thH \| V thH | + q int8 | sk44 entero (64 consultas) / float igual |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 0,11 % | 0,49 % | 0,49 % | 0,47 % | 0,55 % | 0,99 % / 0,46 % |
| 19 | 0,26 % | 1,12 % | 1,09 % | 1,09 % | 1,36 % | 1,82 % / 1,32 % |
| 39 | 0,22 % | 0,96 % | 0,93 % | 0,88 % | 1,08 % | 2,14 % / 1,06 % |

- Solo K: logits th 5,3e-3 → thH 5,0e-3 (capa 3), 6,6e-3 → 6,1e-3 (capa 39): la rotación
  gana 4–7 % sobre una K que ya es casi gaussiana. Por token (una escala para las 2
  cabezas) es ~7 % peor que por token-cabeza. La equalización por canal de K (plegable en
  q_norm/k_norm, costo 0) no agrega nada sobre thH.
- Solo V: th → thH 4,2e-3 → 4,0e-3 (capa 3), 7,1e-3 → 6,5e-3 (capa 39).
- **27B real** (otro modelo, misma forma de cabeza): error de la salida de atención th
  0,31 % / 0,79 % → thH **0,22 % / 0,39 %** (capas 3 / 35). Ahí la K real tiene outliers
  de canal y la rotación la parte a la mitad.
- **Hallazgo en sk44:** la emulación entera da 1,4–2,1× el error del mismo esquema en
  float, en las mismas consultas. Parte sale de la escala de V: `svf` es de 11 bits
  relativa a `2^ev` con margen 64 (`sk44_emu.MARGEN`, `VSH = 11`); su mediana es 69 en
  la capa 3 y 55 en la 39 (columna `escalas_sk44`), un escalón de ~1,6 % en la escala de
  cada token-cabeza. Aislado en float (fila `escala svf de sk44`): +11 % de error en P·V
  en la capa 3 y +13 % en la 39; en la 19, con mediana 278, +0,5 %. La K (`skf` ~1.000, 64 bits) no tiene ese problema. El resto
  de la diferencia (softmax en Q8, pesos Q15, planos hi/lo) está sin separar.

### Recomendación para la KV

**Adoptar como predeterminado: int8 por token-cabeza, K rotada (signos + H256 dentro de
la cabeza), V sin rotar.** Es el formato que ya escribe `sk18h_escribir2` (ROTV=0) y que
lee `sk44_qsa_decode`. Costo en los kernels:

- **Escritura** (`sk18h_escribir2`, o el `sk47` de Qwen4): la FWHT de 256 se hace en
  registros (`fwht_lanes`: 3 etapas por lane + 5 de shuffle) en el mismo lanzamiento que
  ya busca el máximo. Cero lanzamientos extra.
- **Lectura en decode** (`sk44_qsa_decode`): costo 0 en K. La q se rota con los mismos
  signos y la misma H (`sk18h_prep2` / `sk44_emu.preparar_q`, una FWHT 256 por cabeza Q
  en el kernel que ya cuantiza q). La rotación **no** se puede plegar en los pesos de
  q_proj: va después de q_norm y de RoPE, que dependen de la posición.
- **Prefill**: se decuantizan los bloques tocados a fp16 (la K queda rotada) y se rota q
  con la FWHT entera, como `_rotar_q_prefill` del 27B (`sk18_attn.py:189`). En el 27B
  esto costó −1,4 % de prefill a 10 mil tokens (README de genesis). El indexador usa su
  propia clave (`index_qk_proj`, 128) y no se entera.
- **V rotada** solo si la captura real muestra ganancia: obliga a des-rotar O antes de
  la compuerta sigmoide (elemento a elemento, no conmuta), una FWHT 256 en el epílogo de
  `sk44` (como `sk18i_salida`). En lo sintético gana 4–8 %.
- `kv_formato.FORMATO` sube con cualquier cambio de formato; la capa MTP (atención
  completa) tiene que usar el mismo.

**Qué me haría no recomendarlo:** (1) que en la K real de Qwen4 la cresta por
token-cabeza ya sea baja (≤ ~5) y thH gane < 10 % sobre th: entonces la FWHT de q en
prefill no se paga; (2) que el KL de punta a punta con KV int8 (rotada o no) supere el
tope de G1 en alguna capa: ahí va bf16 en esa capa, no otra rotación; (3) que el error
lo domine el formato de `sk44` (escala `svf` de 11 bits y softmax entero) y no el int8:
rotar no arregla eso. Antes de fijar el formato conviene darle a V una escala con más
resolución (p. ej. exponente propio por token-cabeza + mantisa de 11 bits, o el producto
de 64 bits que ya usa K): es una propuesta, sin medir.

## 4. Tabla de recomendación por familia

Costos: "FWHT" = una transformada entera fundida en el kernel que ya cuantiza (como
`sk42_had_q8` para 2048 o `sk23m` para 512); "nuevo ckpt" = repetir GPTQ con los pesos
rotados (`cuant.rotar_hessiana`, sin recalibrar).

| Familia | Esquema | Error esperado vs bf16 (0,15–0,19 %) | Costo por paso | ¿Checkpoint? |
| --- | --- | --- | --- | --- |
| `in_proj_qkvz`, `qkv_proj`, `indexer`, `moe` | token + H2048 con signos (plan) | ~1,0 % (39,7 dB p99) | 1 FWHT 2048 por subcapa (`sk42`), fundida con el int8 | nuevo (W·R) |
| `down_proj`, `down_proj_comp` | token + H512 (plan) | ~0,9 % (40,6 dB) | dentro de `sk23m` (SiLU·mul + H512 + int8) | nuevo |
| `o_proj` | token + **H del ancho por placa (2048)** en vez de H256 por cabeza | ~1,5 % hoy (36,6 dB) → ~1 % *estimado* | FWHT 2048 en vez de 8×256: mismo lanzamiento, 3 etapas más | nuevo (rotación distinta del plan) |
| `out_proj` | token + **H2048 por placa** en vez de H128 por cabeza | ~2,2 % hoy, 8,3 % en la peor capa → ~1 % *estimado* | ídem | nuevo |
| `lm_head` | bf16 (como hoy); si va W4A8: token + H2048 | 0,2 % / ~1 % | FWHT 2048 | nuevo si se cuantiza |
| HC (`xn`, `up`) | fuera de este estudio (G-HC, otro trabajo); con H por bloques 2048: 37,6 dB p99 | | | |
| KV QSA | int8 token-cabeza, K rotada H256, V sin rotar | logits ~4× bf16 (sintético); 27B real 0,22–0,39 % | 0 lanzamientos; FWHT en escritura y en q | no (no toca pesos) |

Lo que no recomiendo: escala estática por tensor (9–14 % sintético), recorte calibrado
(el óptimo dio r = 1,0 en todo), SmoothQuant (peor que H y pide GPTQ nuevo), μ-law (no
entra en `mma` s8), int16 (Marlin no lo tiene; solo tendría sentido en GEMV propias).
Dos escalas por token: +0,3–2 dB con H, y con TP=2 en las lineales de fila (`o_proj`,
`out_proj`, `down_proj`) salen gratis porque cada placa cuantiza su mitad.

## 5. Lo que falta correr (pide aprobación)

1. **Captura real** (CPU; `cuda:1` solo para las multiplicaciones del error), anotada en
   COMO_PROBAR:

       .venv/bin/python tools/idiotsavant/qwen4_looped/estudio_a8.py todo --fondo

   Recalcula las capas 3, 4, 19, 20, 37 y 39 desde `capas/base32` (no carga el modelo
   entero ni levanta vLLM), valida contra la salida guardada (fila `ok`/`MAL`) y deja
   `lineales.tsv`, `kv.tsv`, `validacion.tsv` y `cap_cXX.pt` en `datos/t/estudio_a8/`.
   Duración **sin medir**: estimado 20–40 min. Decide: la K real, si thH le gana a th y
   por cuánto, y si `o_proj`/`out_proj` piden H del ancho entero.
2. **KL de punta a punta** con KV int8: `simular_w4a8.py --pesos fp --sin-a8
   --sin-rotar todas --kv int8` (y `--kv sk44`). Hoy `--kv int8` no rota la K y `--kv
   sk44` emula todo entero a ~0,17 s por posición (horas): para comparar th y thH haría
   falta una opción `thH` en float en `simular_w4a8.py` y envolverlo con `panel_q4.py`.
   No lo toqué.
