# Decisiones del Qwen4 (registro único)

Lo decidido para el Qwen4-35B-A3B vive acá y solo acá. `ESTADO.md` cuenta cómo vamos;
`COMO_PROBAR.md`, cómo se prueba. Una decisión nueva o cambiada se escribe en este
archivo **en el mismo commit** que el código que la sirve o la vigila.

Estados: **servido** (lo sirve `--candidata` hoy), **decidido, en desarrollo** (se sabe
qué va; falta el kernel o el checkpoint), **pendiente de medir**. Guarda: lo que falla
solo si se rompe (fila del panel, test de CPU) o "sin guarda".

## La candidata

`pruebas_q4.py base --candidata` y `perfil_q4.py base --candidata` prenden las llaves y
sirven el checkpoint de este bloque. Es la misma tabla que `llaves_q4.CANDIDATA`
(`tests/idiotsavant/test_decisiones_q4.py` falla si difieren). Con el servidor arriba,
la fila `receta` (`receta_q4.py`) compara lo servido contra el resto del bloque: `ok`
si es lo decidido, `AVISO` si se sirve lo de antes a sabiendas (kernel en desarrollo,
`receta_q4.PENDIENTES`), `MAL` si no; un `MAL` corta la corrida.

```candidata
llaves: a8 kv_int8 hc_int8 gemm_juntas ar_moe_i8 ple_sk lm_head_bf16
modelo: q4-w4r368
huella: 8d9504a6135e
lm_head: bf16
hc: w8a8h16
kv: int8
ple: int8
```

`huella`: `receta_q4.huella_checkpoint` (sha256 de `config.json` y de las cabeceras de
los safetensors; 12 caracteres). Si se rehace el checkpoint, se cambia acá y en
`CANDIDATA` en el mismo commit. Sin `--candidata` las herramientas hacen lo de siempre.

La corrida de hoy (07-12, sin `--candidata`, mismas llaves; registro
`datos/t/servidor_base+hc_sk+…+a8+q4-w4r368.log`) pasada por la receta: lm_head ok, HC
AVISO (w8fh), checkpoint ok, KV ok, PLE AVISO (fp8), llaves ok.

## Registro

| # | qué | fecha | quién | evidencia | estado | guarda |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Checkpoint de trabajo `datos/q4-w4r368`. `q4-w4r` se borró; `--a8` sin `--modelo` sirve `q4-w4r368` | 07-12 | dueño | `llave_a8_q4.MODELO`, `llaves_q4` (entorno de `--a8`); commit 598ce31814 (lo de `wt/w4` 746b8b81f9) | servido | `receta`: checkpoint y huella; `test_llave_a8_q4.py`, `test_perfil_q4.py` |
| 2 | lm_head nunca int4 por redondeo. Hoy bf16 (`--lm-head-bf16`, clase `ParallelLMHeadQ4Bf16`) | 07-12 | dueño + medido | ESTADO "Cabeza de salida con rotación y Hessiana": int4rg cuesta +0,003 a +0,006 de KL, int8r/int8rg/int8g ≤ 0,00016 del bf16 | servido | `receta`: lm_head (MAL con PN139); fila `lm_head` de pruebas_q4 sin la llave; `test_decisiones_q4.py` (la clase escapa de PN77/PN139) |
| 3 | lm_head en `int8rg` (W·R, GPTQ int8 por fila, entrada rotada int8 por token, SK-56) cuando se mida | 07-12 | medido (CPU) | misma sección de ESTADO; kernel en `claude/qwen4-hc-fusion` 05314b2852 (`--lm-head-int8`) | decidido, en desarrollo | sin guarda en este árbol (la llave no está acá); al aprobarla, `lm_head: int8rg` en el bloque |
| 4 | Embedding (entrada) en bf16, a lo sumo rotado | 07-12 | dueño | memoria del dueño; no hay medición que pida otra cosa | servido | sin guarda (la receta no mira el embedding) |
| 5 | HC `w8a8h16`: pesos int8 por fila, entrada int8 con una escala por flujo, Hadamard con signos en down y up, activación intermedia en int16. `w8fh` (entrada fp16) fue un error | 07-12 | dueño + medido | `datos/t/estudio_hc_int8/lecturas.tsv` (familia `w8a8*`; c00_attn err_z w8fh 2,02e-3, w8a8 6,99e-3, w8a8h16 2,28e-3); kernel SK-80 en `claude/qwen4-hc-a8` 25a5f418b5 (`--hc-a8`), sin medir | decidido, en desarrollo; se sirve `w8fh` | `receta`: HC, AVISO hasta que el registro diga `1 fila por SK-80 (… w8a8h16)` |
| 6 | KV de la QSA en int8 (516 B por token) | 07-12 | medido | ESTADO "Configuración candidata del 07-12" (KL 0,0271 / 0,0329 / 0,0334) | servido | `receta`: KV; `revisar_kv_int8` de pruebas_q4 |
| 7 | Tabla PLE: int8 por fila como mínimo (kernels enteros puros) | 07-12 | dueño | `datos/t/estudio_ple.json`: int8 desde la FP8 suma 0,0008 al error relativo (0,0275 contra el original) | decidido, en desarrollo; se sirve FP8 | `receta`: PLE, AVISO mientras el checkpoint traiga `F8_E4M3` |
| 8 | Tabla PLE sin rotar | 07-12 | medido | `estudio_ple.json` `error_evaluacion_bf16`: int8_fila 0,006465, int8_fila_rotada 0,006464 | decidido | sin guarda |
| 9 | No bajar la tabla PLE original sin una medición que lo justifique | 07-12 | dueño | descarga cancelada por el dueño | decidido | sin guarda |
| 10 | int4 parcial de la tabla PLE: lo decide la corrida por cabezas (`simular_w4a8.py --ple-variantes`, en curso) | 07-12 | pendiente | `datos/t/sim/avance_hc_r368_a8kv8+ple.log` | pendiente de medir | sin guarda |
| 11 | Sin cabeza MTP; DFlash2 al final contra el checkpoint definitivo; nada a Hugging Face sin confirmar | 12-06 | dueño | memoria del dueño | decidido | sin guarda |
| 12 | `pp` se mide en caliente: todo `pp_prosa`/`pp_codigo` anterior al 07-12 12:48 no vale | 07-12 | medido | ESTADO "Configuración candidata del 07-12" | servido (pruebas_q4) | sin guarda que lo detecte en filas viejas |
| 13 | Una corrida por cambio; KL pareado por ventana sobre los tres textos (calib.eval, eval_27b, eval_charla) | 07-12 | dueño | COMO_PROBAR, skill `pruebas-q4` | decidido | sin guarda (es de proceso) |
| 14 | `marlin_s16` (PN130) no está en el camino del Qwen4 (los GEMM densos W4A8 llaman a `ops.marlin_gemm` directo) | 07-12 | leído en el código | `a8_q4.py` (`gemm_int8` → `ops.marlin_gemm`); nota en `claude/qwen4-w4` 47da4d899b. **Sin traza que lo confirme** | decidido | fila `marlin_s16` de pruebas_q4 (dice si cargó, no si corre) |
| 15 | El 27B no cambia ni un byte: lo del Qwen4 va detrás de llaves apagadas por defecto; no se tocan listas ni huellas compartidas (p. ej. `_attention_ops` de `vllm/config/compilation.py`) sin condición; kernels nuevos en archivos nuevos con contrato `// PTX-FP`; los del 27B se copian | 12-06 | dueño | memoria del dueño; ESTADO "Reglas del trabajo" | decidido | parcial: `test_decisiones_q4.py` (ganchos por nombre); el resto sin guarda |
| 16 | Base `yanauto/Qwen4-35B-A3B-Heretic`, rehecha desde el BF16 oficial con `edit_basis.safetensors` (`--edicion`); `edit_basis_v2` no se usa | 12-06 | dueño | ANALISIS §15.11 (movido de ESTADO) | servido | sin guarda |
| 17 | Loop T=1 (`sk48`/`sk49` no se escriben) | 12-06 | medido | G0c: el loop pierde 0,00075 nats (movido de ESTADO) | servido | sin guarda |
| 18 | Rotación en todas las familias; activaciones fp16 (hoy bf16 porque la QSA del fork solo acepta bf16) | 12-06 | medido | G0a/G0b (movido de ESTADO; PLAN 3.2) | servido (rotación), en desarrollo (fp16) | sin guarda |
| 19 | Tokenizer oficial; prompts con su `apply_chat_template` | 12-06 | medido | B3 (movido de ESTADO) | servido | sin guarda |
| 20 | Tabla PLE en RAM fijada, leída por UVA (`ple_en_ram`): ~9,5 GiB por placa para KV, 19 GiB de RAM | 12-06 | medido | movido de ESTADO | servido | `revisar_ram` de llaves_q4 (RAM libre antes de arrancar) |
| 21 | Vara del KL: el 27B, 0,00134; los topes G1 (0,03) y G-HC (0,003) se vuelven a fijar con la curva de la simulación | 12-06 | medido | movido de ESTADO | decidido | sin guarda |
| 22 | Un solo modelo chico para los tests: `tests/idiotsavant/datos/q4_chico` | 12-06 | dueño | movido de ESTADO | servido | los tests que lo usan |
| 23 | Rival: Mix-33G de orcarouter (llama.cpp) en la misma placa | 12-06 | dueño | movido de ESTADO | decidido | sin guarda |
| 24 | Un kernel no está hecho hasta que aparece corriendo en el perfil de la candidata. Cada kernel o llave lleva su etapa (ver «Etapas») | 07-12 | dueño | mensaje del dueño 07-12; auditoría de kernels escritos y nunca aplicados en curso (p. ej. `sk50_gdn_decode.cu`) | decidido | sin guarda todavía (la etapa se anota a mano) |
| 25 | Con una llave prendida, si su kernel no se puede usar es error al cargar: nunca repliegue silencioso a otra receta | 07-12 | dueño | mensaje del dueño 07-12. Hoy no se cumple en todas: p. ej. `hc_int8_q4.py` con `VLLM_Q4_HC_A8=1` y sin SK-80 avisa y sigue por SK-55 (rama hc-a8) | decidido, sin aplicar | `receta` lo ve en la HC (AVISO/MAL); el resto sin guarda |

### Etapas

`escrito` → `cpu` (probado en CPU) → `placa` (probado en la placa) → `aislado` (medido
aislado) → `modelo` (medido en el modelo servido) → `candidata` (corre en el perfil de
la candidata). Una etapa sin evidencia a mano se escribe con `?`.

### En evaluación (no entran en la candidata hasta medirse)

| llave | qué | rama | etapa | qué falta |
| --- | --- | --- | --- | --- |
| `--lm-head-int8` | lm_head int8rg por SK-56 | `claude/qwen4-hc-fusion` | cpu; placa ? | KL y tiempo servidos |
| `--qsa-prefill-sk` | QSA del prefill por SK-57/58 | `claude/qwen4-qsa-prefill` | cpu; placa ? | corrida servida |
| `--gemv` | GEMV W4A8 de decode en un lanzamiento (SK-60) | `claude/qwen4-w4` | cpu; placa ? | corrida servida |
| `--ar-att` | suma del decode entre placas por P2P exacta | `claude/qwen4-w4` | cpu; placa ? | corrida servida |
| `--gdn-sin-ceros` | GDN de decode sin rellenos | `claude/qwen4-micro` | cpu; placa ? | corrida servida |
| `--gdn-sk70` | GDN de decode en un kernel (SK-70) | `claude/qwen4-micro` | cpu; placa ? | corrida servida |
| `--ple-proy-int8` | `key_proj` y `value_proj` de la PLE juntas en int8 | `claude/qwen4-cublas` | cpu | corrida servida |
| `--hc-a8` | HC con entrada int8 (SK-80, receta `w8a8h16`) | `claude/qwen4-hc-a8` 25a5f418b5 | escrito; cpu ? | pruebas en la placa, corrida |

Cuando una se aprueba: se suma a `llaves` del bloque `candidata` y a
`llaves_q4.CANDIDATA`, se saca de esta tabla y, si cambia una pieza que mira la receta,
se actualiza `receta_q4.PENDIENTES`. Todo en un commit.

## Ganchos por nombre de clase

Código del fork que elige módulos por el nombre de su clase. Un gancho así agarra
cualquier clase nueva que se llame igual (así PN139 le ponía int4 al lm_head del Qwen4
por `*LMHead`). `test_decisiones_q4.py` falla si aparece uno que no esté en este bloque
(busca en `vllm/idiotsavant`, `vllm/models/qwen4_exp` y en líneas de parches `_gNN`/
`PNNN` del resto de `vllm/`).

```ganchos
vllm/idiotsavant/kernels_legacy/lm_head_fp8_method.py  PN77 y PN139: `_is_lm_head` por `*LMHead`, sin llave (`_is_enabled` da True), desde el recorrido de `process_weights_after_loading` (model_loader/utils.py)
vllm/idiotsavant/norma_q8.py  PN156: `GemmaRMSNorm`; el Qwen4 no llama a `norma_q8.norma` (gdn_juntas recibe `_q156=None`)
vllm/idiotsavant/gemm_juntas_q4.py  propio del Qwen4: `MarlinA8Q4Kernel`, detrás de VLLM_Q4_GEMM_JUNTAS
vllm/idiotsavant/kv_sparse_gdn.py  G95: `MambaSpec`, solo con offload de KV (el Qwen4 no lo usa)
vllm/idiotsavant/arbol_runner.py  árbol de borradores: `FullAttentionSpec`, solo con tree_drafting (apagado en el Qwen4)
vllm/v1/kv_offload/tiering/spec.py  G98: `Mamba*`, solo con KV en niveles (el Qwen4 no lo usa)
```

Estado:

- **PN77/PN139: riesgo abierto.** Sin `--lm-head-bf16` el Qwen4 usa `ParallelLMHead` y
  el recorrido del cargador le pone PN139 (int4 por redondeo, contra la decisión 2).
  Hoy lo frenan la llave (en la candidata), la fila `receta` y la fila `lm_head` de
  pruebas_q4. Cerrarlo del todo es tocar `lm_head_q4.py` o el modelo (que la clase
  propia sea la de siempre): está en manos de otro trabajo; no se hizo.
- PN156, G95, G98 y el árbol: no alcanzan al Qwen4 con su configuración de hoy
  (leído en el código; sin prueba que lo fije).
- `gemm_juntas_q4`: es del Qwen4 y va con su llave.
