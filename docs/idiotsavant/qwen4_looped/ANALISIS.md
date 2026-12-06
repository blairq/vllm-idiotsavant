# Looped-Qwen4-35B-A3B en sm86: análisis

Qué hace falta para llevar las técnicas de idiotSavant (rotación, GPTQ int4, activaciones
int8, KV int8, kernels PTX) a `sliderforthewin/Looped-Qwen4-35B-A3B` y servirlo con este fork
en 2× RTX 3090. El plan de trabajo está en [PLAN.md](PLAN.md).

Cada dato lleva su origen: *verificado* (leído del código de este árbol, de las cabeceras
safetensors o de los tensores del adaptador), *estimado* (cuenta mía a partir de las formas)
o *por medir*. Nada de este documento se corrió en GPU.

## 1. Resumen

- **Se puede**, pero no es un port: es un modelo distinto (MoE, residuo de 4 streams,
  atención dispersa, tabla PLE de 20 GB en FP8) con un adaptador de loop encima. El grueso del
  trabajo y del valor es **Qwen4-35B-A3B base en sm86**; el loop suma 22,8 MB de pesos y
  entre 1,4× (T=2) y 1,8× (T=3) de costo por token.
- **La rotación horneada en el residuo no se traslada.** La hyper-connection de Qwen4 mete
  una compuerta sigmoide por canal sobre el residuo, y eso no conmuta con una rotación. La
  alternativa exacta es rotar la **entrada de cada subcapa** en línea (Hadamard fundido con
  la lectura del residuo y la cuantización a int8) y hornear `W' = W·R` en la lineal.
  Verificado en CPU con `tools/idiotsavant/qwen4_looped/verificar_rotacion.py`.
- **El adaptador del loop no se toca**: como el residuo queda sin rotar, sus compuertas por
  canal siguen valiendo tal cual. Corre en fp32/fp16 sobre el residuo.
- **Memoria**: entra. Tronco int4 ≈ 16,2 GiB en una placa; la tabla PLE en FP8 (19,1 GiB) en
  la otra. La referencia BF16 (113,7 GB) o FP8 (60,2 GB) **no** se puede servir en esta
  máquina: la referencia se calcula capa por capa en torch, como en `reproducir/idiotsavant.py`.
- **Lo que ya existe en el fork** ayuda más de lo que dije en el chat: el modelo Qwen4 está en
  `vllm/models/qwen4_exp/`, reusa las capas GDN/atención/MoE de Qwen3-Next (donde ya están
  los ganchos PN/SK), y el MoE con Marlin ya acepta activaciones int8.
- **Lo que falta** para sm86: KV int8 en QSA (hoy es BF16 obligatorio), kernel de atención
  dispersa entera, HC fundida, PLE en la segunda placa, kernels propios para las formas de
  GDN/SK-30, y el pipeline de cuantización con Hessianas por experto.
- **Kernels**: especializados para las formas de Qwen4, sin condicionales, y con el PTX
  y el SASS auditados para comprobar que no quedó punto flotante donde el diseño es
  entero (§11.1). El auditor ya está: `tools/idiotsavant/ptx_sin_fp.py`.
- **Especulación**: borrador DFlash2. Hay un ejemplo para este target
  (`RadixArk/Qwen4-35B-A3B-Dflash2`) y el fork ya trae el cargador, el especulador y la
  receta para reajustarlo. Falta sacar los taps del target, que Qwen4 no tiene en este
  árbol, y no está documentado qué señal son (§12).
- **Tres incógnitas deciden el diseño** y se miden primero (fase 0 y 1 del plan): el factor
  de cresta de las entradas de subcapa (¿hace falta rotar?), si el residuo entra en fp16, y
  si la ganancia del loop (0,0075 nats) sobrevive a W4A8.

## 2. Fuentes

| Qué | De dónde |
| --- | --- |
| Formas de Qwen4-35B-A3B | cabeceras safetensors de `Qwen/Qwen4-35B-A3B` (1466 tensores, 33 archivos) y su `config.json` |
| Cuenta de la hyper-connection, QSA, indexer, PLE, MTP | `vllm/models/qwen4_exp/{common,nvidia}/` de este árbol |
| Adaptador del loop | tensores de `ckpt` paso 40 (`mlx_t3.safetensors`), `ckpt_best.json` y el plugin `vllm_looped_qwen38` de `jasontitus/loopedqwen` |
| Receta idiotSavant | `reproducir/idiotsavant.py`, `DECISIONES.md`, `config.json` de `BlairQ/qwen3.8_27b_idiotSavant_sm_86` |
| Kernels y ganchos | `vllm/idiotsavant/`, `docs/idiotsavant/INVENTARIO.md`, `informe_kernels_sm86.md` |
| Borrador DFlash2 de ejemplo | ficha, `config.json` y cabecera safetensors de `RadixArk/Qwen4-35B-A3B-Dflash2` |
| Taps del target en SGLang | `python/sglang/srt/models/qwen4_exp.py` y `dflash.py` de `sgl-project/sglang` (`main`) |
| DFlash2 en el fork | `vllm/model_executor/models/qwen3_dflash{,2}.py`, `vllm/v1/worker/gpu/spec_decode/`, `dflash2.sh` y DECISIONES E del 27B |

## 3. Qwen4-35B-A3B contra Qwen3.8-27B

Todo *verificado* salvo donde dice otra cosa.

| | Qwen3.8-27B (idiotSavant) | Qwen4-35B-A3B |
| --- | --- | --- |
| Capas | 64, 3 GDN + 1 atención | 40, 3 GDN + 1 QSA |
| `hidden_size` | 5120 | 2048 |
| Residuo | 1 stream, suma simple | **4 streams (8192) con hyper-connection** |
| MLP | denso, intermedia 17408 | **MoE: 256 expertos, top-8, intermedia 512** + experto compartido |
| Atención | completa, 24 Q / 4 KV, dim 256 | **QSA dispersa**: 16 Q / 2 KV, dim 256, top-k 2048 por indexer |
| GDN | 16 K / 48 V cabezas ×128 | 16 K / 32 V cabezas ×128 |
| Extras | — | **PLE**: tabla de 3-gramas, 128 trozos de [1.250.028, 128] = 20,48 B de parámetros |
| MTP | 1 capa | 1 capa (atención completa), ~0,85 B de parámetros (*estimado*) |
| Vocabulario | 248320 | 248320 |
| Parámetros cuantizables | ~27 B densos | ~33,6 B, de los cuales **32,2 B son expertos** |
| `model_type` | `qwen3_5` | `qwen4_moe` (este árbol registra `qwen4_exp`) |

Tensores por capa de Qwen4 (prefijo `model.language_model.layers.N`):

| Módulo | Tensor | Forma |
| --- | --- | --- |
| HC (`attn_`/`mlp_hyper_connection`) | `hc_norm` | [8192] |
| | `input_mix_weight_down` | [256, 8192] |
| | `input_mix_weight_up` | [8192, 256] |
| | `block_inject_weight` | [4, 8192] |
| GDN (`linear_attn`) | `in_proj_qkv` | [8192, 2048] |
| | `in_proj_z` | [4096, 2048] |
| | `in_proj_a`, `in_proj_b` | [32, 2048] |
| | `conv1d` | [8192, 1, 4] |
| | `out_proj` | [2048, 4096] |
| QSA (`self_attn`) | `q_proj` (4096 q + 4096 compuerta de salida) | [8192, 2048] |
| | `k_proj`, `v_proj` | [512, 2048] |
| | `o_proj` | [2048, 4096] |
| | `indexer.index_qk_proj` (4 cabezas q + 1 k, dim 128) | [640, 2048] |
| MoE (`mlp`) | `gate` (router) | [256, 2048] |
| | `experts.gate_up_proj` | [256, 1024, 2048] |
| | `experts.down_proj` | [256, 2048, 512] |
| | `shared_expert.{gate,up}_proj` / `down_proj` | [512, 2048] / [2048, 512] |

La PLE vive en `layers.1.ple` (`ple_layer_ids: [2]`), en los archivos 1 a 10 del repo BF16
(más una parte del 11).

**Tokenizer.** El vocabulario BPE, los merges y los 33 tokens agregados (248044 a
248076) son los del 27B: comparé `tokenizer-compat/tokenizer.json` de Qwen4 contra el
`tokenizer.json` del 27B y son iguales. Cambian dos cosas:

- La plantilla de chat. Abre con una línea de sistema con el esfuerzo de razonamiento
  (`reasoning_effort`: `xhigh`, `high`, `low`, `off`; por defecto `high`) y conserva el
  razonamiento de los turnos anteriores (`preserve_thinking`). El normalizador NFC del
  27B no está.
- El tokenizer oficial es `Qwen4Tokenizer` (`tokenization_qwen4.py`,
  `encoding_qwen4.py`, `tiktoken.model`): pide `trust_remote_code` y `tiktoken`.
  `tokenizer-compat/` trae `tokenizer.json` y la plantilla jinja "solo por
  compatibilidad"; su cabecera avisa que no reproduce todos los casos del oficial (orden
  de resultados de tools con medios, texto que parece un token de control).

En este árbol no hay nada específico para ese tokenizer (*leído*, `grep` sin
resultados). Con cuál se sirve es una decisión de la fase 3: `tokenizer-compat/`, el
oficial con `trust_remote_code`, o portar el encoding como renderer del fork. Los ids
de la calibración del 27B son válidos para Qwen4; el encuadre de chat no es el mismo.

### 3.1 La hyper-connection

De `vllm/models/qwen4_exp/common/hyperconnection.py` (`GatedResidual`), con `h` el residuo
[4, 2048]:

```text
xn      = rmsnorm_por_stream(h) * (1 + w)                    # w por canal, [4, 2048]
comp    = sigmoid(up(silu(down(xn) / 4)))                    # compuerta por (stream, canal)
entrada = promedio_streams(comp * xn)                        # [2048], entra a la subcapa
h      += salida[None, :] * (2 * sigmoid(inject(xn) / 4))[:, None]
```

La embedding se replica a los 4 streams antes de la capa 0 y `hyper_connection_mixer`
colapsa los 4 al final. En vLLM (`nvidia/hyperconnection.py`) las matrices de la HC se crean
con `quant_config=None` y `disable_tp=True`: **nunca se cuantizan y se replican con TP**. El
FP8 oficial de Qwen también las deja en BF16 (`modules_to_not_convert`), señal de que son
sensibles.

## 4. El adaptador del loop

*Verificado* sobre los tensores del checkpoint (paso 40, fase "Open-Channel A"):

- Prelude L0..11 una vez, **core L12..27 repetido T veces**, coda L28..39 una vez.
- Todos los LoRA tienen `B = 0`: no hay LoRA efectivo. Lo único entrenado:
    - `HCWorkspaceEntry` (rango 128): arma la entrada de la pasada `p ≥ 1` a partir del
      ancla (salida del prelude) y de la salida del core de la pasada anterior;
    - 4 `HCCrossPassMixer`: mensaje de bajo rango entre pasadas. Se aplica a la
      **entrada** de las capas 15, 19, 23 y 27 en las pasadas `p ≥ 1`, y no es
      solo aditivo: `x ← κ·x + γ·δ`, con `κ` entre 0,9969 y 1,0033 (sidecar T=3).
- Cuenta de la entrada (plugin, `HCPreFoldedWorkspaceEntry.forward`), en fp32:
  `x = a + gs·(ŝ − a) + gm·δ`, con `gs`, `gm` **por (stream, canal)**.
- Magnitudes: `|gs| ≤ 0,036` (máximo 0,03555 en el sidecar T=3; desvío ~0,017), `gm` ~0,002–0,005, mezcladores ~0,001–0,003.
  La pasada extra entra al core con el ancla más una perturbación de a lo sumo ~3,5 %.
- Validación publicada: NLL 0,16205 (base) → 0,15474 (T=2) → 0,15450 (T=3). **T=2 se lleva
  el 97 % de la ganancia** con 56 capas-pasada en vez de 72.
- Cada pasada extra tiene su propia KV de QSA, su caché de indexer y su estado GDN.
- El plugin exige `tensor_parallel_size == 1` y engancha sobre
  `vllm.models.qwen4_exp.nvidia.model`, que este árbol tiene.

## 5. Qué trae el fork y qué bloquea en sm86

*Verificado* leyendo este árbol (`f156762`).

### 5.1 A favor

- `Qwen4ExpDecoderLayer` reusa `QwenGatedDeltaNetAttention`, `Qwen3NextMLP` y
  `Qwen3NextSparseMoeBlock`, y su QSA hereda de `Qwen3NextAttention`: los ganchos
  PN126/PN154/PN155/PN156 viven en esas clases. `Qwen4ExpQSAAttention` redefine `forward`,
  así que en la atención hay que volver a engancharlos.
- `fused_moe/experts/marlin_moe.py::_fused_marlin_moe` ya cuantiza la entrada a int8 por
  token (`marlin_quant_input`, con `VLLM_MARLIN_INPUT_DTYPE=int8`) y llama dos veces a
  `moe_wna16_marlin_gemm`. Son **2 lanzamientos Marlin por capa para todos los expertos**.
- La PLE ya soporta FP8 con escala global (`Qwen4ExpPLEFp8EmbeddingMethod`) y se reparte
  por rango de vocabulario con TP (`PLEVocabParallelEmbedding`).
- El formato de SK-18 (`K int8 [BS][NH][256] | V int8 [NH][256][BS] | escalas`) usa dim de
  cabeza 256, igual que la QSA.
- `low_latency_gemm.py` (CuTe-DSL) solo se activa en sm103: en sm86 cae a la lineal común.

### 5.2 Bloqueos

| Bloqueo | Dónde |
| --- | --- |
| QSA exige `dtype` BF16 y KV BF16; "does not support KV quantization" | `nvidia/qsa.py`, `nvidia/indexer_qsa.py` |
| Los kernels PTX del fork trabajan en fp16 (`gdn_arbol` exige fp16) | `_arbol_ptx_motivo` en `vllm/idiotsavant/gdn_cinta.py` |
| La QSA no tiene KV connector (sin offload L2/L3) | `nvidia/qsa.py` |
| `pn122_cinta` en PTX exige `H ≤ 8` cabezas K; Qwen4 con TP=1 tiene 16 | `gdn_cinta.py:649` |
| SK-30 está armado para 6 Q por KV y atención densa; la QSA tiene 8 y es dispersa | `sk18_attn.py` |
| HC: 5 kernels Triton + 2 GEMV BF16 por lectura, sin cuantizar | `nvidia/hyperconnection.py`, `ops/hc.py` |
| `mamba_cache_mode == "all"` no soportado (usar `align`) | `nvidia/model.py` |
| El config del modelo dice `qwen4_moe` / `Qwen4MoeForConditionalGeneration`; el árbol registra `qwen4_exp` | `vllm/transformers_utils/config.py` |
| `lm_head_int4.py` y otros asumen formas del 27B | `vllm/idiotsavant/lm_head_int4.py` |

## 6. Qué se traslada

| Técnica idiotSavant | En Qwen4 | Nota |
| --- | --- | --- |
| Rotación horneada del residuo (`R` Hadamard 1024) | **No** | La compuerta por canal de la HC la rompe (§7) |
| Peso de la norma plegado en la lineal siguiente | **No** | `(1 + w)` alimenta también a la compuerta |
| Rotación de entrada en línea | **Nuevo** | Solo si la cresta lo pide (puerta G0) |
| GPTQ int4, grupo 128, escalas fp16 | Sí | Hessianas **por experto** (§9) |
| Hadamard por cabeza antes de `o_proj` (256) y `out_proj` (128) | Sí | Mismas formas: 16×256 y 32×128 |
| Hadamard 512 antes de `down_proj` | Sí | La intermedia del experto es exactamente 512 |
| `in_proj_a/b` dentro del Marlin de `in_proj_qkvz` (PN155) | Sí | 2×32 = 64 filas, justo un `TROZO` |
| W4A8 Marlin con escalas int16 (PN130) | Sí (lineales densas) | El MoE usa el op de upstream |
| Norma que escribe int8 (SK-26) | Reemplazo | Lo hace el kernel de lectura de la HC |
| KV `int8_per_token_head` + atención entera (SK-18/30) | Formato sí, kernel nuevo | La QSA lee una lista de índices, no todas las páginas |
| FWHT entera de q/k (PN126) | Sí | dim 256 |
| lm_head int4 W4A8 (PN139) | Sí | Kernel propio para N=248320, K=2048 |
| All-reduce int8 P2P (SK-24) | Solo con TP=2 | Con TP=1 no hay all-reduce |
| Borrador DFlash2 reajustado contra el modelo servido | Sí, con trabajo | Hay un borrador de ejemplo; faltan los taps del target (§12) |
| Borrador en base original sobre target rotado (PN149) | No hace falta | El residuo no se rota |
| Árbol de borradores | Sí, con costo | En MoE cada fila suma expertos distintos (§12.7) |
| Offload de KV a L2/L3 | No por ahora | La QSA no tiene connector |

## 7. Rotación: en la entrada, no en el residuo

En el 27B, `rmsnorm` conmuta con una rotación ortogonal y el peso de la norma se pliega en
la lineal siguiente, así que `R` se hornea en todos los pesos y el residuo vive rotado
gratis. En Qwen4 eso falla dos veces: `(1 + w)` y `comp` se aplican **por canal** sobre
`xn` antes del promedio. Con el residuo rotado no hay transformación de pesos que lo
compense.

`verificar_rotacion.py` (numpy, mismo cálculo que `GatedResidual.mix`, corrido en CPU):

```text
A. residuo rotado, con el peso de la norma: error relativo 0.822
A. residuo rotado, sin peso de la norma: error relativo 0.473
B. entrada rotada: error relativo 6.26e-16
C. cresta 13.1 -> 2.6; error int8 0.0260 -> 0.0056
```

Diseño:

- El residuo (4 streams) queda **sin rotar** en punto flotante.
- El kernel que lee el residuo calcula `entrada`, aplica `R^T` (Hadamard por bloques con
  signos, FWHT de 2048 en registros) y cuantiza a int8 por token. La lineal lleva `W·R`
  horneado. Es exacto y cuesta una FWHT por subcapa, no bytes. Los signos van **antes**
  de la Hadamard (`R^T x = H(s∘x)`, con `R = diag(s)·H`), como en el 27B: puestos
  después no cambian la cresta (§15.3).
- Entrada de `out_proj` / `o_proj`: Hadamard por cabeza, igual que hoy (`had_salidas.py`).
- Entrada de `down_proj` de cada experto: H512, igual que hoy (`rot_down.py`).
- Para GPTQ no hace falta recalibrar por la rotación: `H' = R^T H R`.
- Como la rotación ya no se comparte por el residuo, cada entrada puede tener la suya. Se
  empieza con una sola (misma semilla 20260924).

**No está dicho que haga falta.** `entrada` sale de una norma por stream multiplicada por
una compuerta en (0, 1) y promediada sobre 4 streams; su cresta puede ser mucho menor que
el 70 del residuo crudo del 27B. Si da ≤ ~4, la rotación de entrada se omite y el kernel es
más simple. Por eso es lo primero que se mide (G0).

## 8. Presupuestos

### 8.1 Memoria (TP=1, *estimado*)

int4 con escalas ≈ 0,516 B por parámetro.

| Placa 0 | GiB |
| --- | --- |
| Tronco int4 (33,6 B de parámetros) | 16,2 |
| HC en BF16 (40 capas + mezclador final) | 0,63 |
| Embedding BF16 | 0,95 |
| lm_head int4 | 0,24 |
| Borrador DFlash2 (o MTP int4; §12.6) | ~0,4 |
| Routers, normas, adaptador | ~0,06 |
| **Pesos** | **~18,5** |
| Contexto CUDA, buffers PTX/Triton, grafos | ~1–1,5 |
| **Libre para KV + estado GDN** | **~3,5–4** |

| Placa 1 | GiB |
| --- | --- |
| PLE en FP8 (tal cual el FP8 oficial) | 19,1 |
| Torre de visión | ~0,85 |
| **Libre** | **~3,5** |

KV por token (*estimado* de las formas): cada capa QSA guarda 2 cabezas × 256 × (K+V) y una
clave comprimida de 128 cada 4 tokens.

| | Capas-pasada QSA | BF16 | int8 (formato SK-18) |
| --- | --- | --- | --- |
| T=1 | 10 | 21 KB/token | ~10,7 KB/token |
| T=2 | 14 | 30 KB/token | ~15 KB/token |
| T=3 | 18 | 38 KB/token | ~19 KB/token |

Con ~3,5 GiB para KV y T=3: **~100 mil tokens en BF16 contra ~195 mil en int8** (sumando
todas las secuencias). En Qwen4 la KV int8 es una cuestión de **capacidad**, no de ancho de
banda: la atención lee como mucho 2051 tokens por capa (4,2 MB en BF16), poco al lado de
los pesos.

Estado GDN por secuencia: 32 × 128 × 128 × 2 B (fp16, lo que exige el fork y lo que lee
`sk50`) ≈ 1,05 MB por capa-pasada → 31 MB (T=1), 44 MB (T=2), 57 MB (T=3).

### 8.2 Bytes de pesos por token, lote 1 (*estimado*)

| Por capa | Parámetros leídos | MB (int4) |
| --- | --- | --- |
| GDN (qkv, z, a/b, out) | 33,7 M | 17,4 |
| QSA (q, k, v, o, indexer) | 28,6 M | 14,7 |
| MoE (8 expertos + compartido) | 28,3 M | 14,6 (+1,05 del router fp16) |
| HC (2 por capa) | 8,5 M | **16,9 en BF16** / 4,4 en int4 |

| | HC en BF16 | HC en int4 | Piso a ~640 GB/s |
| --- | --- | --- | --- |
| T=1 (40 capas + lm_head) | 2,23 GB | 1,73 GB | 3,5 / 2,7 ms |
| Cada pasada extra del core | +0,79 GB | +0,59 GB | +1,2 / +0,9 ms |
| T=2 | 3,02 GB | 2,32 GB | 4,7 / 3,6 ms |
| T=3 | 3,81 GB | 2,91 GB | 6,0 / 4,5 ms |

Tres consecuencias:

1. **El decode sigue acotado por bytes** con TP=1 (el piso de T=3 es ~6 ms). Además hay
   ~1200 lanzamientos por paso en T=1 y ~2160 en T=3 antes de fundir (§11): la latencia
   de lanzamiento pesa tanto como los bytes.
2. **La HC en BF16 es un tercio de los bytes de cada capa.** Cuantizarla es la palanca
   más grande después del tronco, y la más riesgosa (puerta G-HC).
3. **Las filas extra no son gratis en MoE.** Cada fila del lote o del árbol de borradores
   elige sus 8 expertos: hasta +13 MB por capa por fila. Con 4 filas (MTP K=3) los bytes
   de T=1 pasan de 2,2 a ~3,8 GB. La especulación sigue rindiendo, menos que en el 27B
   (cuenta para un bloque de 8 en §12.7).

### 8.3 Disco (300 GB, *estimado*)

| Qué | GB |
| --- | --- |
| BF16 sin la PLE (archivos 11 a 33; el 11 trae un resto de PLE) | ~75 |
| PLE desde `Qwen/Qwen4-35B-A3B-FP8` | ~20,5 |
| Estados de calibración: 256 × 4096 tokens × 8192 × 2 B = 17,2 GB cada uno; 2 vivos sin loop, 4 con loop | 34–69 |
| Hessianas (transitorias; un experto son 2048² fp32, 256 expertos ≈ 2,2 GB por capa en triángulo) | ~10 |
| Checkpoint de salida | ~42 |
| Borrador DFlash2: ejemplo BF16 y el nuestro cuantizado | ~1 |
| Captura para reajustar el borrador: 4 KB por token (salida de `fc`) o 20 KB (los 5 taps) | 4–21 por millón de tokens |
| **Total** (con una captura de un millón de tokens) | **~185–240** |

Entra. Con 128 muestras en vez de 256 los estados bajan a la mitad, y la captura del
borrador se hace cuando los estados de calibración ya se borraron.

## 9. Cuantización: lo que cambia con MoE y con el loop

- **Hessianas por experto.** Los 256 expertos comparten la entrada pero cada uno ve solo
  los tokens que le rutean. Con 256 × 4096 tokens y top-8, el promedio es ~33 mil tokens
  por experto para una Hessiana de dimensión 2048; los expertos raros van a ver menos de
  2048 y su Hessiana queda singular. Remedio: encoger hacia la Hessiana global de la capa,
  `H_e ← (1 − α)·H_e/n_e + α·H_global/n`, con `α = n0 / (n0 + n_e)`.
- **Costo** (*estimado*): 20.480 matrices de experto. Unas 3–6 horas de GPTQ con las dos
  placas, y unas horas de pasada BF16 capa por capa.
- **Router y `shared_expert_gate`**: quedan en fp16. Un error ahí cambia qué expertos
  corren. La entrada del router sí puede ser la int8 ya rotada (`gate·R`).
- **HC**: primero sin cuantizar. Después, variantes medidas: entrada int8 + pesos int8,
  y W4A8 con Hessiana propia.
- **Loop.** La pasada extra ve el ancla más ~3,5 %; sus Hessianas son casi las de la pasada
  0, así que se calibra el core con la pasada 0 y se verifica en una capa que agregar las
  pasadas 1–2 no cambia el error. El ruido de W4A8 pega igual en T=1 y en T=3 (mismos
  pesos, entradas casi iguales); lo que hay que medir es si la **diferencia** sobrevive:
  0,0075 nats de ganancia contra una KL de cuantización que en el 27B es 0,00134 con
  la última versión del fork (antes 0,0178): si la de Qwen4 queda en ese orden, el
  ruido de cuantizar es varias veces menor que la ganancia declarada.
- **PLE**: se usa la FP8 oficial. No se rota ni se recuantiza.
- **Embedding, visión**: sin tocar (no hay rotación de residuo que absorber).

## 10. Topología

| | TP=1 (recomendado para empezar) | TP=2 |
| --- | --- | --- |
| Plugin del loop | Funciona tal cual | Hay que levantar la restricción (con LoRA `B = 0` solo quedan módulos sobre el residuo, que está replicado: parece viable, *por verificar*) |
| All-reduce | Ninguno | 2 por capa: 80 (T=1) a 144 (T=3) por paso |
| Bytes por placa (T=3, HC BF16) | 3,81 GB | ~2,5 GB (la HC replicada no se divide) |
| PLE | Placa 1 entera; hace falta el gather entre placas | Partida por vocabulario, 9,5 GiB por placa; ya soportado |
| Memoria por placa | 18,5 / 20 GiB | ~19,9 GiB cada una; la KV queda partida en dos |
| Kernels GDN (los del 27B son `H ≤ 8`) | Kernel propio para 16 K / 32 V | Kernel propio para 8 K / 16 V |
| SK-30 (Q por KV) | 8 | 8 |

TP=1 primero: es lo que el plugin soporta, no tiene all-reduce y deja la KV junta. TP=2
queda como fase posterior, a decidir con mediciones: gana en bytes por placa y paga 144
all-reduce por paso.

## 11. Kernels: qué fundir y pasar a PTX

Las reglas de cómo se escriben están en 11.1: especializados, sin condicionales y con el
PTX y el SASS auditados para comprobar que no hay punto flotante donde no debe.

Conteo de lanzamientos de decode por subcapa, **leído del código de este árbol, no
perfilado** (el perfil real sale de la fase 3). "Hoy" es el camino de upstream para Qwen4
con Marlin W4A8; "meta" es después de fundir.

| Subcapa | Hoy | Qué lanza hoy | Meta |
| --- | --- | --- | --- |
| Lectura de la HC (2 por capa) | 5–6 | `hc_combine_norm`, GEMM `down`+`inject`, `hc_silu`, GEMM `up`, `hc_gate_mix`, y la cuantización a int8 | 3–4 |
| GDN | 6 | Marlin, `arbol_conv`, `gdn_arbol`, `pn122_cinta`, `sk25`, Marlin | 5 |
| QSA | ~14 | Marlin `qkv`, `index_qk_proj`, norma + RoPE de q/k, escritura de KV, `qsa_pre_indexer`, puntaje, top-k, expandir índices, atención split-K, merge, sigmoide·compuerta, Marlin `o_proj` | ~8 |
| MoE | ~10 | router, softmax + top-k, `moe_align_block_size`, int8, Marlin, SiLU·mul, int8, Marlin, suma; más el experto compartido si no va fundido | 4 |

| | Hoy | Meta |
| --- | --- | --- |
| Capa GDN | ~28 | ~15 |
| Capa QSA | ~36 | ~18 |
| Paso T=1 | ~1200 | ~630 |
| Paso T=2 | ~1680 | ~880 |
| Paso T=3 | ~2160 | ~1130 |

A unos pocos µs por lanzamiento, 1200 lanzamientos son 3–6 ms: lo mismo que el piso por
bytes de T=1. En Qwen4 las matrices son chicas (la más grande en int4 son 12,6 MB y un
experto es 1 MB), así que la cadena está más acotada por latencia que en el 27B. **Fundir
rinde tanto como bajar bytes.**

Dos restricciones mandan en qué se puede fundir:

- El int8 por token necesita el máximo de toda la fila, y Marlin reparte la fila entre
  bloques: por eso hay un kernel chico antes de cada lineal. Salida a probar en la fase 1:
  **escala estática** calibrada donde la entrada ya viene normalizada (salida de la HC).
  Si pasa, el int8 se escribe en el epílogo del productor y desaparece un lanzamiento por
  lineal.
- Una GEMV con MB de pesos necesita todos los SM y una reducción por fila necesita un
  bloque: no comparten lanzamiento, salvo con lanzamiento cooperativo (`grid.sync`).
  Upstream ya lo usa en `cooperative_topk`; con el cargador PTX del fork y dentro de un
  grafo CUDA está *por probar*.

### 11.1 Reglas de los kernels

Valen para todo kernel nuevo de Qwen4 y mandan sobre cualquier otra consideración de este
documento.

**Un kernel, una forma, un fuente.** Nada de kernels generales:

- Las dimensiones son literales del modelo (2048, 8192, 256 expertos, 16/32 cabezas, 512),
  no parámetros ni `-D`. Los bucles tienen cotas constantes.
- Sin `#if` de variantes y sin condicionales adentro. Lo que dependa de la forma o del
  modo se decide **en el lanzador**, que elige otro kernel. Lo que dependa de datos se
  resuelve con aritmética (máscaras, `min`/`max`), no con ramas.
- Si Qwen4 necesita lo que hoy hace un kernel del 27B con otra forma, se **reescribe** un
  kernel propio. No se toca ni se parametriza el del 27B.

**El PTX es el artefacto, y se audita junto con el SASS.** Los kernels se compilan a PTX
antes de cargarlos justamente para poder comprobar qué instrucciones quedaron. El punto
flotante entra en dos lugares, y ninguno da error:

- `nvcc`, al generar el PTX: un cast, una constante, un helper de `cuda_fp16.h`.
- `ptxas`, al ensamblar: una **división o resto entero por un valor que no es literal**
  (`div.u32`, `div.u64`, `rem`) sale en el SASS como recíproco flotante (`I2F`,
  `MUFU.RCP`, `F2I`). En el PTX se ve entera. Comprobado con un kernel de una línea.

Mirar el fuente no alcanza, y mirar solo el PTX tampoco: lo que corre es el SASS.

- Sin `/` ni `%` por un valor que no sea literal. Con las dimensiones literales el
  compilador los resuelve con desplazamientos o multiplicación entera; lo que dependa de
  datos lleva el recíproco entero calculado en el host.
- Cada kernel declara en su fuente cuánto admite, con dos líneas:
  `// PTX-FP sk44_qsa_decode: 0` y `// SASS-FP sk44_qsa_decode: 0` para un kernel entero,
  o un máximo por clase para uno de frontera (`aritmetica=24 conversion=16`).
- `tools/idiotsavant/ptx_sin_fp.py` compila y ensambla igual que `ptx_lab` y cuenta por
  entrada. En el PTX: instrucciones con tipo flotante (aritmética, `cvt`, comparaciones,
  `mma` con f16/f32, movimientos, las de f64) y las divisiones enteras. En el SASS
  (`cuobjdump`): aritmética y comparaciones (`FADD`, `FFMA`, `MUFU`, `FSET`, las `H*` y
  `D*`), conversiones (`I2F`, `F2I`, `F2F`) y `HMMA`. Falla si una entrada supera un
  contrato. Con `--detalle` dice de qué línea del fuente salió cada una. No necesita GPU.
  Las familias del SASS son las de `tests/proto/auditar_fp.py` de `genesis-vllm-patches`.
- Un kernel nuevo sin los dos contratos no entra (`--estricto`).
- Esto va **antes** de medir bit a bit o velocidad: es la primera condición de G3.

Estado de los kernels del 27B, medido con ese script (nvcc y ptxas 13.0.88, cuobjdump
13.0.85, mismos flags que `ptx_lab`, defines por defecto salvo donde se indica):

| Resultado | Entradas |
| --- | --- |
| 0 en el PTX y 0 en el SASS | `sk18h_decuant`, `sk18i_decuant`, `lab_mma_s8`, `lab_mma_s4` |
| 0 flotantes en el PTX, pero con divisiones enteras que el SASS resuelve en punto flotante (entre paréntesis, divisiones del PTX e instrucciones flotantes del SASS) | `sk18h_batch2` (3, 9), `sk18h_decuant_tile` (4, 12), `sk18h_escribir2` (4, 12), `sk18h_prep2` (5, 12), `sk18h_union4` (2, 6), `sk18i_batch` (4, 12), `sk18i_escribir` (10, 21), `sk18i_lado` (6, 15), `sk18i_prep` (5, 12), `sk18i_salida` (20, 36) |
| f64 a propósito (recíproco en double documentado en el fuente) | `sk18h_salida`: 26 de f64 en el PTX; 36 aritméticas y 21 conversiones en el SASS |
| `mma` entera y softmax en fp32 (así lo documenta su cabecera) | `sk30_decode` con `-DNQ=2 -DPV8=1 -DPHL=1 -DVCG=1 -DPING=0`: 0 `mma` flotantes y 346 aritméticas en el PTX; 0 `HMMA`, 387 aritméticas y 155 conversiones en el SASS |
| El mismo fuente sin los defines de producción | `sk30_decode`: 32 `mma` en f16, que son 32 `HMMA` |
| Con punto flotante (normas, SiLU, estado GDN, cuantización) | `sk23`, `sk25`, `sk26`, `gdn_arbol`, `pn122_cinta`, `arbol_conv`, `sk24_ar_i8` |

La segunda fila es lo que el PTX solo no deja ver. En `sk18h_batch2` las tres divisiones
son los índices de la grilla contra parámetros del kernel (`blockIdx.y / (NH * SUB)`,
`(blockIdx.y / SUB) % NH`, líneas 165 y 167): corren una vez por hilo, fuera del bucle de
claves. En el resto no revisé línea por línea dónde cae cada una. Es el argumento contra
los parámetros: con `NH`, `SUB` y el tamaño de bloque literales, esas divisiones
desaparecen y el contrato puede ser 0 en serio.

La quinta fila es el argumento contra los `#if`: el mismo archivo da un kernel con `mma`
entera o flotante según cómo se lo compile. Con un fuente por kernel, lo auditado es lo
que corre.

### 11.2 HC (prioridad 1)

Es el grupo más grande: 80 lecturas por paso en T=1 y 144 en T=3, a 5–6 lanzamientos cada
una son 400–860 lanzamientos, además de un tercio de los bytes.

1. `sk40_hc_norma` (PTX, un bloque por fila): suma ponderada de los expertos (reemplaza
   `moe_sum`) o salida de la atención, inyección pendiente en los 4 streams y norma por
   stream. Escribe el residuo y `xn`.
2. GEMM `down` + `inject` (260 × 8192). Marlin W4A8 si pasa G-HC; si no, BF16.
3. `sk41_hc_compuerta` (PTX): `silu(z/4)` en el prólogo, GEMV `up` (8192 × 256) repartida
   por canal para que cada bloque tenga los 4 streams de sus canales, y `sigmoid·xn` +
   promedio en el epílogo. Con escala estática escribe int8 directo.
4. Solo con rotación de entrada o escala dinámica: `sk42_had_q8` (FWHT de 2048 + máximo +
   int8; es SK-26 sin la norma).

### 11.3 MoE (prioridad 2)

1. `sk43_router` (PTX): GEMV 256 × 2048 con acumulador fp32 (`kernels/router_softmax.py`
   ya documenta que el top-k en bf16 no es determinista), softmax, top-8, compuerta del
   experto compartido y los índices que hoy arma `moe_align_block_size`. En decode son
   ≤ 36 filas. Un lanzamiento en vez de 3–4.
2. `moe_wna16_marlin_gemm` (gate_up) recibiendo la int8 ya hecha, sin
   `per_token_quant_int8`.
3. `sk23m` (variante de SK-23): SiLU·mul + H512 + int8 por fila (token, experto).
4. `moe_wna16_marlin_gemm` (down) con el experto compartido fundido como experto extra
   (`maybe_fuse_shared_experts`; cómo entra su compuerta está *por verificar*). La suma la
   hace `sk40_hc_norma` de la subcapa siguiente.

### 11.4 QSA (prioridad 3, obligatorio para la KV int8)

1. Marlin `qkv_proj` con `index_qk_proj` empaquetado, como PN155 hace con `a/b`.
2. `sk18h_escribir2` + `prep2` fundidos (ya recomendado en `informe_kernels_sm86.md`):
   norma de q/k, RoPE, FWHT y escritura int8.
3. `qsa_pre_indexer`: ya es un solo kernel Triton. Queda.
4. Puntaje, top-k y expansión: 3 lanzamientos de upstream. Quedan al principio. Con
   contexto largo el puntaje es memory-bound (64 B por token: 6,4 MB a 100 mil tokens);
   fundir puntaje y expansión alrededor del top-k solo si el perfil lo pide.
5. `sk44_qsa_decode` (PTX nuevo): atención sobre la lista de ≤ 2051 índices con 8 Q por
   KV, en un lanzamiento en vez de split-K + merge. **Entero de punta a punta** (decidido):
   contratos `// PTX-FP sk44_qsa_decode: 0` y `// SASS-FP sk44_qsa_decode: 0`.
   - `Q·K` con `mma` s8 → s32, como SK-18h y SK-30.
   - Softmax entero como `sk18h_batch2`: exponente en base 2 en punto fijo y pesos
     enteros. Los acumuladores entran en int32 (cotas en la cabecera del fuente); los 64
     bits quedan para el producto por la escala y la normalización. No se usa el softmax
     en línea de SK-30, que es fp32 (346 instrucciones flotantes en su PTX, §11.1).
   - `P·V` con `mma` entera. La de SK-30 es f16 → f32: tampoco sirve.
   - Normalización final con recíproco entero **sin dividir en el kernel**: una división
     entera por la suma de pesos sale en punto flotante en el SASS (§11.1). El recíproco
     en double de `sk18h_salida` (26 instrucciones f64) tampoco entra en un contrato 0.
     Se hace con `clz` y tres pasos de Newton en 32 × 32 → 64 bits (error relativo medido
     < 10⁻⁹), y los bits fp16 de la salida se arman con desplazamientos. La página y el
     offset de cada clave salen de multiplicar por `2^32 / BS + 1`, que calcula el host.
   - El softmax entero necesita el máximo exacto antes de pesar. SK-18h lo paga leyendo K
     dos veces, y SK-30 nació para evitarlo a 62 mil tokens. Acá K son ≤ 2051 tokens
     (~0,5 MB por cabeza KV): la segunda lectura cuesta poco. Alternativa también
     entera: una pasada reescalando el acumulado por tile como `sk18h_union4`
     (`(O·sc + 2^14) >> 15`). Se empieza por las dos lecturas, que dan un resultado que no
     depende del orden de los tiles y una emulación bit a bit más simple.
   - **La lista de claves es por token, no por secuencia** (`topk_indices_buffer`
     [tokens][2051], `nvidia/qsa.py:313`; la fila de la grilla del kernel de upstream es
     el token, `nvidia/ops/qsa.py:229`). Solo las 8 cabezas Q de un (token, cabeza KV)
     comparten claves: un tile de K sirve a 8 filas, no a 72. Las 72 filas de un paso con
     borradores son 9 bloques de la grilla, cada uno con su lista.
   - **La V va por token**, `[BS][NH][256]`, y no traspuesta como en PN131
     (`[NH][256][BS]`). Las claves se juntan de a una por la lista, y un token de una V
     traspuesta son 256 bytes sueltos a paso `BS`. El bloque queda
     `K [BS][NH][256] | V [BS][NH][256] | escalas int16 [BS][NH][2]`, dentro de los mismos
     520 B por token-cabeza. La trasposición para el `mma` se hace al leer de shared. El
     kernel de escritura (`sk47`) y `kv_formato.py` tienen que seguir este formato.
   - Sin máscara causal ni longitud: lo visible es la lista (relleno `-1`). Una fila sin
     claves da 0. Verificar un árbol de borradores pide que el indexer arme la lista de
     cada nodo con sus ancestros; el kernel no cambia.
   - La compuerta de salida (`sigmoid(gate)`, `qsa.py:430`) queda fuera del kernel.

   Estado: `sk44_qsa_decode.cu` y su emulación `sk44_emu.py` están escritos. El fuente
   compila, da 0 en el PTX y en el SASS, usa 96 registros sin derrame y 71.936 B de
   shared (1 bloque por SM, limitado por shared; para 2 hay que bajar de ~50 KB, con
   tiles de 32 claves por ejemplo). En CPU, el mismo fuente compilado con `g++` y con las
   instrucciones PTX reemplazadas por un emulador de warp da los mismos bits que la
   emulación en 7 escenarios. **No corrió en GPU.** Recorre siempre los 33 tiles, dos
   veces sobre la K; el costo está sin medir.

   Error de la emulación contra la atención en float64 sobre la misma K/V decuantizada
   (L2 relativo por fila, 2 tokens × 16 filas): máximo 3,3·10⁻³ a 4,1·10⁻³ con logits de
   desvío ≤ 0,8 nats, y 1,5·10⁻² con desvío 3,2. El piso de ~3·10⁻³ es la cuadrática de
   SK-18h para `2^-f` (hasta 0,75 % por peso): con una tabla exacta baja a ~1·10⁻³, pero
   cambia constantes compartidas con el 27B. El caso ancho lo limita el peso de 16 bits.
6. Salida de la atención → Hadamard por cabeza → int8 → Marlin `o_proj`. Hoy es `sk25`
   modo 1, en flotante. Con la atención entera, la salida puede escribirse directo en
   int8 sin pasar por fp16 (*por diseñar*; ahorra un lanzamiento).

SK-31 ya existe en el fork y es otra cosa: la atención del borrador del 27B
(`sk31_borrador_attn.cu`). Por eso este kernel lleva el 44.

### 11.5 GDN (prioridad 4)

Los del 27B son para 8 cabezas K y 24 V por placa. Para Qwen4 se escriben kernels propios
(16 K, 32 V, TP=1), ya con las dos fusiones que el informe anotó: `pn122_cinta` dentro de
`gdn_arbol`, y la norma con compuerta + Hadamard por cabeza de SK-25 dentro de `gdn_arbol`.

### 11.6 Loop (prioridad 5)

El plugin hace decenas de ops de torch por paso (2 entradas y 8 mezcladores en T=3, en
fp32). Meta: un kernel por entrada y uno por mezclador, con pesos en fp16. El mezclador es
de bajo rango 8192 → 128 → 8192; la entrada es **16384 → 128 → 8192**, porque lee el
estado anterior y el ancla, los dos normalizados y concatenados. El mezclador se puede
fundir con `sk40_hc_norma` de la capa donde entra.

### 11.7 Qué no conviene pasar a PTX

- Prefill (m ≥ 512): decuantizar y usar Triton/FlashInfer, como en el 27B.
- PLE (una sola capa), visión y MTP: upstream.
- `cooperative_topk` y `qsa_pre_indexer`: ya están fundidos.

## 12. Borrador DFlash2

El ejemplo es `RadixArk/Qwen4-35B-A3B-Dflash2`. Todo *verificado* contra su ficha, su
`config.json` y la cabecera de su safetensors, salvo donde dice otra cosa. El trabajo está
en la fase 5 del plan.

### 12.1 El ejemplo

| | |
| --- | --- |
| Arquitectura | `DFlash2DraftModel`, 5 capas causales GQA (`model_type: qwen3`) |
| Parámetros | 395.158.784 en 81 tensores BF16, un archivo de 0,79 GB |
| Oculto / intermedia | 2048 / 6144 |
| Cabezas | 16 Q / 2 KV, dim 128 (8 Q por KV) |
| Atención | ventana deslizante de 2048 en las 5 capas, `rope_theta` 10⁷ |
| Bloque | 8: ancla + 7 propuestas. Máscara `<\|MASK\|>` = 248077 |
| Taps del target | `target_layer_ids [19, 23, 27, 31, 35]`, 2048 cada uno (`fc.weight [2048, 10240]`) |
| Conv agrupada | 2 taps, 128 grupos de 16; una para la atención y otra para el MLP en cada capa (`base_kernel [2, 2, 2048]`, `kernel_projection [512, 2048]`) |
| Selector | rango 256, top-16: `hidden_projection [256, 2048]` y dos códigos `[248320, 256]` |
| Embedding y lm_head | no los trae: usa los del target |
| KV del borrador | 5.120 B por token en BF16 (5 capas × 2 cabezas × 128 × K y V × 2 B) |
| Formato | SGLang (`specforge_artifact.format: sglang`) |
| Licencia | **la ficha no declara ninguna** |

Reparto de parámetros (*estimado* de las formas): 5 capas × 49,3 M, `fc` 21 M y selector
127,7 M (casi todo, los dos códigos).

Aceptación publicada: tokens de salida sobre pasos de verificación, con el target
`RadixArk/Qwen4-35B-A3B-NVFP4`, TP1 en GB300, verificación por bloque de 8 y contexto de
40.960 tokens.

| Conjunto | T=1,0 | Greedy |
| --- | --- | --- |
| Seis conjuntos juntos (2.430 pedidos) | 4,354 | 4,664 |
| El mejor (GSM8K) | 5,535 | 5,800 |
| El peor (MT-Bench) | 2,785 | 3,008 |
| 80 pedidos de código de SPEED-Bench | 3,91 | — |

Son largos aceptados, no velocidad, y con otro target (NVFP4, sin loop) y otros datos.
Para nuestro tráfico de agente el número de partida está *por medir*; el de código (3,9) es
la referencia más cercana.

### 12.2 Qué trae el fork

- **Cargador.** `DFlash2DraftModel` → `qwen3_dflash2.DFlash2Qwen3ForCausalLM`. Las formas
  del ejemplo son las que arma ese módulo (`DFlashGroupedConv`: `base_kernel
  [2, taps, oculto]`, `kernel_projection [2·taps·grupos, oculto]`). Lee `is_causal`,
  `layer_types`, `sliding_window`, `mask_token_id` y las claves de `dflash_config`. Que
  los nombres de los pesos coincidan está *por verificar al cargar*.
- **Taps.** El runner le pide al target las capas `target_layer_ids + 1` por la interfaz
  EAGLE3 (`eagle3_utils.py`, `set_aux_hidden_state_layers`). En los modelos de este árbol
  el tap `i` es la salida de la capa `i − 1` contando desde 0 (`qwen3_next.py`). Para el
  ejemplo: salidas de las capas 19, 23, 27, 31 y 35, que son capas QSA.
- **Especulador**: `spec_decode/dflash2/speculator.py`, árbol de 8 nodos sobre 16
  candidatos (`arbol_borrador.py`, `arbol_runner.py`), vocabulario recortado (PN159),
  lineales del borrador en Marlin (PN157), pegamento en grafo CUDA (PN150), escala del
  residuo (PN144), corrector DCOCO (PN178).
- **Atención del borrador**: SK-31, hecha para el borrador del 27B (9 queries **no
  causales**, ventana simétrica, softmax fp32). Está apagada; corre Triton.
- **Receta para reajustarlo** contra el modelo servido: `dflash2.sh` y DECISIONES E del 27B.

### 12.3 Qué falta

1. **`vllm/models/qwen4_exp/` no tiene taps**: no implementa la interfaz EAGLE3.
2. **No sé qué señal es el tap.** Entre capas el estado de Qwen4 son 4 streams (8192) y
   `fc` espera 2048 por capa. La ficha pide un SGLang que "capture los taps DFlash de
   Qwen4" (`radixark/sglang-day0-qwen4`, commit `e5465283`), y ese repo no es accesible
   desde esta sesión. En el SGLang público (`sgl-project/sglang`, `main`) el modelo
   `qwen4_exp.py` le pasa `captured_last_layer_outputs` a las capas marcadas, pero las
   capas de Qwen4 no lo usan: la captura no está ahí. Candidatos: el promedio de los 4
   streams del residuo, un stream, la `entrada` con compuerta que lee la subcapa
   siguiente, la salida del bloque MoE, o el mezclador final aplicado a ese estado. Se
   decide con una prueba offline (plan 5.1, puerta G4).
3. En este árbol el residuo no se materializa entre capas: la suma queda pendiente hasta
   la lectura siguiente. Según cuál sea el tap, capturarlo es gratis (si es `entrada`) o
   cuesta un `combine` por capa tomada.
4. El plugin del loop recorre las capas por su cuenta: los taps hay que sacarlos también
   de ahí.
5. Diferencias con el borrador del 27B que el fork tiene que aceptar: capas causales,
   bloque de 8 en vez de 9, y embedding y lm_head compartidos con las clases `Qwen4Exp*`.

La ficha exige KV del borrador en BF16, pero por un problema de SGLang con la KV FP4 del
target. Acá no aplica: el borrador del 27B ya usa `int8_per_token_head`.

### 12.4 Lo que se simplifica contra el 27B

En el 27B el borrador vive en su base original sobre un target rotado, y eso costó tres
conversiones (DECISIONES E1): plegar la rotación en `fc`, des-rotar el embedding
compartido y des-rotar antes del lm_head (PN149). En Qwen4 el residuo queda sin rotar
(§7): **ninguna de las tres hace falta**. Taps, embedding y lm_head ya están en la base
del borrador, y PN149 queda apagado.

### 12.5 Con el loop

El core son las capas 12 a 27. Los taps 19 y 23 caen adentro y el 27 es su última capa; 31
y 35 están en la coda. Con T pasadas hay T versiones de los tres primeros: se toma la
**última**, que es la que alimenta la coda y la que coincide con el modelo sin loop cuando
T=1.

El borrador se entrenó contra un target sin loop. Las entradas del loop mueven poco el
estado (|gs| ≤ 0,036), pero las etiquetas cambian: el target con T=2 predice distinto.
Cuánto baja la aceptación está *por medir*. La salida es la misma que pide la
cuantización: reajustar el borrador contra el modelo servido.

### 12.6 Memoria (*estimado*)

| | BF16 | Servido |
| --- | --- | --- |
| 7 lineales por capa + `fc` (257 M) | 0,51 GB | 0,13 GB (W4A16, grupo 128) |
| Proyecciones de la conv (10,5 M) | 0,02 GB | 0,02 GB |
| Códigos del selector (127 M) | 0,25 GB | 0,25 GB |
| **Total** | **0,79 GB** | **~0,4 GB** |

Es lo que ocupa la cabeza MTP en int4 (§8.1): si el borrador la reemplaza, como en el 27B,
el presupuesto de la placa 0 no cambia.

KV del borrador: 5,12 KB por token en BF16 o 2,64 KB en int8 (264 B por slot y cabeza).
Sumada a la del target con T=2 en int8 (15 KB) son 17,6 KB por token: ~213 mil tokens en
3,5 GiB, contra ~250 mil sin borrador. El objetivo de 150 mil se mantiene. Como las 5 capas
tienen ventana de 2048, lo que queda atrás no se lee más: un anillo propio del borrador
(5,4 MB por secuencia) es la opción si falta memoria.

### 12.7 Cuánto puede rendir (*estimado*, piso por bytes)

Verificar 8 filas no cuesta 8 veces: los pesos densos se leen una vez por paso. El MoE no:
cada fila elige sus 8 expertos, de 1,62 MB cada uno en int4. Con D expertos distintos por
capa, T=1 y HC en BF16:

`bytes = 2,23 GB + (D − 8) × 1,62 MB × 40 capas + 0,41 GB del borrador`

| D con 8 filas | Bytes por paso | Paso | Por token con 4,5 aceptados | Contra 3,5 ms sin borrador |
| --- | --- | --- | --- | --- |
| 64 (ningún experto compartido) | 6,27 GB | 9,8 ms | 2,2 ms | 1,6× |
| 36 | 4,45 GB | 7,0 ms | 1,5 ms | 2,3× |
| 20 | 3,42 GB | 5,3 ms | 1,2 ms | 2,9× |

Los 0,41 GB del borrador son sus pesos más el lm_head entero en int4 (0,26 GB); con el
vocabulario recortado a 32 mil (PN159) bajan a ~0,19 GB. Con T=2 la proporción es
parecida, porque el MoE del core también se lee dos veces (D=64: 13,3 ms por paso, 1,6×).

Tres consecuencias:

1. D manda, y se mide en la fase 0 (expertos distintos por paso con 8 filas).
2. El ancho óptimo puede ser menor que 8: cada fila extra cuesta hasta 0,52 GB por paso
   y las últimas posiciones se aceptan poco. Se elige maximizando tokens aceptados por
   byte, con la aceptación por posición medida.
3. El 27B sacó más de su borrador porque su MLP es denso. Acá la ganancia esperable está
   entre 1,6× y 2,9× sobre el piso, sin contar lanzamientos.

### 12.8 Kernels del borrador

Valen las reglas de §11.1. SK-31 no se reusa ni se toca (otra forma, no causal, softmax
fp32). Para este borrador:

- `sk45_borrador_attn` (PTX, entero, contrato 0): 8 queries causales por bloque sobre una
  ventana contigua de 2048, 2 cabezas KV × 8 Q, dim 128, KV int8. Mismo diseño que
  `sk44_qsa_decode` con otra forma, así que es otro fuente.
- `sk46_borrador_ctx`: taps → `fc` → `hidden_norm` → K y V de las 5 capas → int8, sobre el
  GEMM fundido que ya hace `precompute_and_store_context_kv`. Es de frontera (entra
  fp16): contrato con máximos explícitos.
- Conv agrupada propia (128 grupos de 16, 2 taps, bloque 8). `arbol_conv` es del árbol
  del 27B.
- Lineales en Marlin W4A16, como el 27B. Selector y camino: Triton de upstream.

No es prioridad. El borrador lee ≤ 2048 tokens × 2 cabezas × 5 capas (5,4 MB en int8),
nada al lado de los pesos, y en el 27B SK-31 quedó apagado. Va después de los kernels del
target y solo si el perfil lo pide.

## 13. Correcciones a lo que dije en el chat

1. Dije que el decode "deja de estar acotado por ancho de banda". **Falso con TP=1**: el
   piso por bytes es 3,5 ms (T=1) y 6 ms (T=3).
2. Dije que hacía falta un kernel MoE W4A8 nuevo y ~720 lanzamientos. **Ya existe** en
   upstream (`moe_wna16_marlin_gemm` con entrada int8): 2 lanzamientos por capa. Lo que
   falta es fundir la activación + H512 + int8 del medio y pasarle la int8 ya hecha.
3. La HC se **replica** con TP (no se divide) y hoy no admite cuantización.
4. En este árbol la QSA es **BF16 obligatorio** (pesos y KV) y no tiene offload: la KV int8
   de QSA y sus cachés de indexer hay que construirlas.
5. Dije que con TP=2 la PLE no entraba por estar replicada. **Se reparte por vocabulario**
   (`PLEVocabParallelEmbedding`): con TP=2 son 9,5 GiB por placa.
6. Propuse generalizar los kernels del 27B y compartir fuentes por `-D`. **Descartado**:
   kernels especializados, un fuente por forma, sin condicionales, y el PTX auditado
   (§11.1).
7. Describí el decode de la QSA como "SK-30 sobre la lista de índices". SK-30 hace el
   softmax en fp32 y `P·V` con `mma` flotante. **Decidido: sin punto flotante**, softmax
   entero como SK-18h y contrato 0 (§11.4).
8. Llamé `sk31_qsa_decode` a ese kernel. **SK-31 ya existe** en el fork (atención del
   borrador del 27B). Pasa a `sk44_qsa_decode`.

## 14. Riesgos

| Riesgo | Cómo se detecta | Salida |
| --- | --- | --- |
| El residuo no entra en fp16 (BF16 tiene más rango) | G0: máximo absoluto del residuo y de los intermedios | Residuo en BF16/fp32 dentro de los kernels de la HC; las lineales siguen en int8 |
| La ganancia del loop no aparece ni en BF16: un tercero midió ~0 sobre el Qwen4 original (§15.11) | G0c: NLL con T=1, 2 y 3 sobre las ventanas apartadas (plan 0.3b) | Servir T=1; el resto del trabajo no depende del loop |
| La ganancia del loop se pierde con W4A8 | G1 en simulación torch | Activaciones fp16 en el core, o reentrenar las compuertas del adaptador sobre la base cuantizada, o servir T=1 |
| La HC no tolera cuantización | G-HC | Queda en BF16 (cuesta ~0,5 GB por paso en T=1) |
| El int8 cambia el top-k del indexer | Solapamiento de índices contra BF16 | Indexer en BF16 (64 B/token) |
| Expertos raros mal calibrados | Error local por experto contra cantidad de tokens | Más encogimiento, más muestras, o RTN con escala fina |
| El modelo no carga en este árbol (`qwen4_moe`, nombres de pesos) | Fase 3, primer arranque | Config propio con `model_type: qwen4_exp` y mapeo de nombres |
| PLE entre placas dentro de un grafo CUDA | Fase 3 | Buscar la PLE antes del grafo; o PLE en RAM fijada si hay ≥ 48 GB |
| MTP entrenado sobre el oculto de T=1 | Tasa de aceptación con T>1 | Borradores sin loop o DFlash2 |
| No se sabe qué señal de 2048 es el tap del borrador (§12.3) | G4: acierto por posición con cada candidato | Leer el SGLang de RadixArk si se publica; si ningún candidato da, MTP |
| El borrador acepta poco sobre el modelo cuantizado y con loop | Aceptados por paso con T=1 y T=2 (plan 5.3, 5.4) | Reajustarlo contra el modelo servido; destrabar `fc` |
| La especulación no paga por el costo del MoE por fila | G5: tok/s con y sin borrador | Bloque más corto; si no alcanza, sin especulación |
| La plantilla jinja de `tokenizer-compat/` no da los mismos ids que el tokenizer oficial en el tráfico de agente | Tokenizar la calibración con los dos y comparar (fase 0) | Servir con el oficial (`trust_remote_code`) o portar el encoding |
| El top-k del indexador empata en cero y cada implementación desempata distinto (§15.9) | Contar grupos con puntaje > 0 por consulta en contextos largos; comparar los índices del fork con los de la referencia | Mismo desempate en el fork que en la referencia (gana el índice menor) |
| El softmax entero de la QSA pierde precisión contra el fp32 | Emulación entera contra la atención en float (plan 1.1) | Más bits en el exponente de punto fijo; el contrato sigue en 0 |

Licencias: Qwen4-35B-A3B es Apache-2.0 y el adaptador es MIT (según sus fichas). Falta
mirar la licencia del plugin antes de copiar código suyo a este árbol. El borrador de
RadixArk **no declara licencia** en su ficha (su target NVFP4 es Apache-2.0): hay que
aclararla antes de publicar un borrador derivado.

## 15. Lo que cambió al escribir el código

Correcciones y precisiones que salieron al programar cada pieza. Mandan sobre el texto de
las secciones que citan. Nada de esto corrió en GPU.

### 15.1 Modelo del fork en CPU y taps (§12.2, §12.3; plan 3.1 y 5.1e)

- El modelo de texto del fork (`Qwen4ExpForCausalLM` y el envoltorio
  `Qwen4ExpForConditionalGeneration`) corre en CPU con un config chico y da lo mismo que
  `Qwen4MoeForCausalLM` de transformers en cada capa, en el estado final y en los logits
  (diferencia relativa ~10⁻⁶, `tests/idiotsavant/test_q4_vllm_vs_hf.py`). Los kernels
  (HC, GDN, MoE, QSA) van sustituidos por torch: lo que se comprueba es el armado del
  modelo, la carga de pesos y el recorrido de capas, no los kernels. El indexer de la
  QSA no se ejercita.
- **Nombres de pesos**: el `load_weights` del fork consume todos los nombres de texto del
  índice real sin renombres nuevos. Para cargar el checkpoint tal cual falta registrar
  `model_type: qwen4_moe` y `Qwen4MoeForConditionalGeneration` (el fork solo conoce
  `qwen4_exp` y `Qwen4Exp*`), o usar un `config.json` propio.
- **Taps**: implementados en `vllm/models/qwen4_exp/nvidia/model.py` con la interfaz
  EAGLE3 (marca `[PN179]`). El id `i` es la salida de la capa `i − 1`; probado también en
  la frontera de la PLE. Los 8 candidatos están detrás de la clave `tap_hc` del
  `config.json` del borrador (por defecto `media`); cada uno coincide con la misma
  cantidad calculada con transformers (`tests/idiotsavant/test_q4_taps.py`).
- §12.3 decía que capturar el tap cuesta un `combine` por capa. No: la capa siguiente ya
  materializa ese residuo. Solo `mezclador` cuesta una pasada del mezclador por tap.
- Sin cubrir: el camino con `torch.compile` y grafos CUDA con la tupla de retorno, la
  integración con el runner, el paralelismo de pipeline, la variante AMD y el plugin del
  loop (recorre las capas por su cuenta y hoy no entrega taps: plan 5.1f).
- **`lm_head`**: en el servido el fork lo pasa a FP8 (PN77) o a int4 (PN139, Marlin, no
  depende de la forma). Los logits del fork no son los de transformers bit a bit por
  construcción. El plan 4.6 pedía un "kernel propio" para el `lm_head`: no hace falta,
  falta comprobar en la placa que el enganche lo toma con K=2048.
- **Tokenizer** (§3): sin nada específico, el fork carga con `AutoTokenizer` y renderiza
  con jinja. Con `--tokenizer <dir>/tokenizer-compat` funciona sin `trust_remote_code`,
  pero no es el encoding oficial: el texto del usuario o de una tool que parezca un token
  de control se tokeniza como token de control. Servir el oficial sin
  `trust_remote_code` pide portar `encoding_qwen4.py` como renderer del fork (patrón de
  `vllm/renderers/inkling.py`) y mirar antes su licencia.
- Hay un import circular previo entre `nvidia/qsa.py` y `nvidia/model.py`: importar
  `qsa` primero falla.

### 15.2 Kernels de la HC (§3.1, §11.2; plan 4.1)

Escritos `sk40_hc_norma` (lectura con 9 filas de expertos pendientes), `sk40b_hc_norma_at`
(una fila pendiente: atención o GDN), `sk41_hc_compuerta` y `sk42_had_q8`, con sus
emulaciones y tests. Compilan, sin derrame, y pasan el auditor con `--estricto`.

| Entrada | PTX arit / cvt | SASS arit / cvt | Registros | Bloques por SM |
| --- | --- | --- | --- | --- |
| `sk40_hc_norma` | 388 / 244 | 540 / 56 | 62 | 4 |
| `sk40b_hc_norma_at` | 316 / 180 | 404 / 56 | 60 | 4 |
| `sk41_hc_compuerta` | 337 / 69 | 357 / 25 | 40 | 12 |
| `sk42_had_q8` | 2 / 1 | 2 / 1 | 48 | 5 |

- **sk40, sk40b y sk41 llevan punto flotante de verdad**, declarado en los contratos: la
  norma es una raíz inversa de una suma de cuadrados y las compuertas piden una
  exponencial. Para que la prueba en la placa pueda exigir igualdad de bits y no una
  tolerancia, todas las operaciones son IEEE con redondeo al más cercano, y la
  exponencial, el recíproco y la raíz inversa son propias (sin `MUFU` ni llamadas). El
  `mma` flotante no se usa porque su orden de acumulación no está especificado.
- **sk42 es entero** salvo la escala por fila (1 conversión, 2 multiplicaciones): FWHT
  exacta en punto fijo y redondeo sin dividir.
- Los fuentes, compilados con `g++` y un simulador de bloque, dan los mismos bits que las
  emulaciones (comprobación del agente, fuera del repo). No comprueba el PTX ni el SASS.
- Error de la cadena de tres lecturas contra `Qwen4MoeTextGatedResidual` de transformers:
  2·10⁻⁴ a 5·10⁻⁴ por fila, que son los redondeos a fp16 del residuo.
- §11.2 decía "un lanzamiento por lectura". **No siempre**: en la capa de la PLE el
  modelo materializa la escritura pendiente, suma la PLE y recién ahí norma
  (`nvidia/model.py:290`). Ese sitio pide dos lanzamientos o un kernel de solo escritura.
- La GEMM `down` + `inject` saca 272 columnas, no 260: el fork rellena a múltiplo de 16.
- La compuerta del experto compartido (§11.3, "por verificar") es un noveno término con
  peso `sigmoid(gate)`: así lo hacen `sk40_hc_norma` y la ranura 8 de `sk43_router`.
- La escala estática con int8 directo (§11.2) no está hecha: `sk41` escribe fp16.
- **Signos de la rotación: van antes de la Hadamard.** §7 y `verificar_rotacion.py` los
  tenían después de la transformada. Los kernels del fork (`rot_qk.py`, `sk_fwht.cu`),
  `sk42` y `cuant.py` calculan `H(s∘x)`. No es solo convención: ver §15.3. Corregido en
  §7 y en `verificar_rotacion.py`.
- Sin medir: tiempos, el residuo en fp16 (sk40 no satura: es el riesgo de G0b) y FTZ
  (un intermedio fp32 subnormal va a 0 en la placa).

### 15.3 Biblioteca de cuantización (§7, §9; plan 1.1, 1.2 y 2.2)

`tools/idiotsavant/qwen4_looped/cuant.py`: GPTQ, RTN, Hessianas por experto con
encogimiento, rotaciones, int8 por token y estático, KV int8, escalas W4A8 de Marlin,
empaquetado compressed-tensors y errores locales. Probada sobre tensores sintéticos
(41 tests); `gptq`, `empaquetar` y el int8 por token dan los mismos bits que una copia
literal de las funciones de `genesis-vllm-patches`. No corrió con pesos reales ni en GPU.

- **Los signos después de la Hadamard no sirven.** No cambian ni la cresta ni el error
  int8: con una entrada de todos unos la cresta es 45,25 sin signos previos y 3,67 con
  `signos(2048)`. La rotación de la biblioteca reproduce `sk42_had_q8` sin diferencias en
  1.048.576 valores. El kernel tiene que recibir `cuant.signos(2048)` (semilla 20260924,
  generador de torch en CPU; son las primeras 2048 entradas de los `signos(5120)` del
  27B).
- **Plan 2.2 nombraba mal el método del MoE.** `CompressedTensorsW4A8Int8MoEMethod` es
  solo para CPU. En GPU el camino es `CompressedTensorsWNA16MoEMethod` con Marlin y
  `VLLM_MARLIN_INPUT_DTYPE=int8`.
- **Los expertos cuantizados van de a uno.** El tensor 3D `experts.gate_up_proj` no puede
  llevar pesos empaquetados: son 9 tensores por experto (`gate_proj`, `up_proj` y
  `down_proj`, cada uno con `weight_packed`, `weight_scale` y `weight_shape`), 2.304 por
  capa y 92.160 en total. Los nombres que escribe la biblioteca resuelven contra el mapa
  del cargador del fork (extraído del fuente); el cargador real no se corrió.
- **Escalas de Marlin W4A8**: las normaliza a int16 con un solo máximo por tensor, y en
  el MoE el tensor son los 256 expertos de la capa juntos. Una escala por debajo de
  máx/8192 queda en 0 y una en máx/3000 se desvía más de 20 %. `escalas_w4a8` lo simula;
  falta medirlo con escalas reales (entra en el plan 1.1).
- **Encogimiento de las Hessianas (§9)**: ayuda cuando el experto vio pocos tokens y se
  parece a la capa (error 0,69 a 0,76 del crudo con 32 tokens y `n0` = 64), y empeora un
  poco cuando el experto tiene direcciones propias y suficientes tokens. Un experto con
  cero tokens sin encogimiento queda en cero. `n0` no tiene valor por defecto: sale del
  barrido de 1.2.
- **Piso de la escala**: un grupo de 128 columnas muerto da escala 0 en fp16 con el
  cuantizador del 27B y después 0/0. La biblioteca pone un piso de 2⁻²⁴; es la única
  diferencia con el del 27B y solo cambia esos grupos.
- **Costo de GPTQ (§9, 3 a 6 horas)**: parece pesimista. En esta CPU de 4 núcleos, con
  datos sintéticos, son 0,3 s por matriz [1024, 2048] y 0,1 s por [2048, 512]. Sin medir
  en GPU.

### 15.4 Borrador DFlash2 (§12; plan 5.1a–c y 5.2)

- `borrador_ref.py` es el borrador en torch puro. **Carga estricta el checkpoint de
  ejemplo**: 81 de 81 tensores, 395.158.784 parámetros, nombres y formas iguales a los
  que arma el cargador del fork (por lectura del código; la carga real en vLLM no se
  hizo). Una pasada en CPU con los pesos reales da todo finito. Con la configuración no
  causal da los mismos números que `dflash2_torch.py` de `genesis-vllm-patches`
  (diferencia 0,0); la máscara causal, `fc` y el selector no tienen contra qué cruzarse.
- `borrador_config.py` revisa un `config.json` de borrador contra lo que lee el fork.
  Para el ejemplo: ninguna clave necesaria falta, ningún valor que el fork no sirva, y
  los 81 tensores coinciden.
- `evaluar_taps.py` es el evaluador de G4 sobre los volcados de `taps.py`. **La
  aceptación no se midió**: no hay taps del target en esta máquina. Encuentra el tap
  plantado en datos sintéticos. Su largo aceptado sale de anclas donde la continuación
  real coincide con el greedy del target, así que está sesgado hacia arriba: sirve para
  ordenar candidatos, no para citarlo como aceptación servida.
- **Hay que servir con `num_speculative_tokens: 7`.** El fork arma la conv con
  `1 + num_speculative_tokens` e ignora el `block_size: 8` del config; SGLang lo lee del
  config.
- **Memoria al cargar (falta en §12.6)**: la tabla de RoPE del borrador ocupa 256 MiB en
  BF16 (`max_position_embeddings` 1.048.576 × 128), y el fork arma un `embed_tokens` y un
  `lm_head` propios de ~970 MiB cada uno antes de cambiarlos por los del target.
- **La carga del fork no es estricta**: un tensor que falte queda sin inicializar y no
  avisa (`qwen3_dflash.py:837`); uno de más corta.
- Sin resolver por falta de fuentes de SGLang: si la ventana es `W` o `W + 1` tokens y
  si la captura de capas tiene un corrimiento de uno. G4 tiene que probar también los
  conjuntos de capas ±1.
- Claves del ejemplo que el fork ignora y SGLang lee: `rope_is_neox_style`,
  `attention_value_scale`, `use_gemma_norm`, `projector_type`. En el ejemplo valen lo
  mismo que el defecto del fork.
- Los archivos del borrador de RadixArk no están en el repo: los tests leen el
  checkpoint de la ruta de `Q4_BORRADOR_CKPT` y se saltean si no está.

### 15.5 Kernels del MoE (§11.3; plan 4.2)

Escritos `sk43_router` y `sk23m` (fuente `sk23m_silu_had_q8.cu`), con emulaciones y
tests. Compilan, sin derrame, y pasan el auditor con `--estricto`.

| Entrada | PTX arit / cvt | SASS arit / cvt | Registros | Bloques por SM |
| --- | --- | --- | --- | --- |
| `sk43_router` | 87 / 128 | 216 / 0 | 78 | 3 |
| `sk23m` | 101 / 50 | 150 / 18 | 65 | 16 |

- **`sk43_router`**: GEMV 257 × 2048 con acumulador fp32 (los logits salen iguales bit a
  bit: el producto de dos fp16 es exacto en fp32), top-8 **entero** sobre los bits de los
  logits (la exponencial no decide; los empates van al índice menor), pesos renormalizados
  sobre los 8, y los índices que hoy arma `moe_align_block_size`, en el formato que lee
  Marlin. La ranura 8 es el experto compartido con peso `sigmoid(compuerta)`. Tope duro
  de 36 filas.
- **`sk23m`**: SiLU·mul en fp32 y, desde ahí, Hadamard 512, máximos y redondeo a int8
  **enteros**. Diferencias a propósito con SK-23: no redondea a fp16 antes de rotar y una
  fila de ceros da escala 0.
- El punto flotante que queda está declarado: la GEMV del router, las exponenciales del
  softmax, la sigmoide y la SiLU, y una escala por fila.
- Contra `Qwen4MoeTextTopKRouter` de transformers: mismo conjunto de expertos en 181 de
  181 filas; pesos a 5·10⁻⁷. La cadena completa del bloque MoE con `sk23m` da 0,8 % de
  error por fila, que es el int8 de la entrada de `down`, no la ruta entera del kernel
  (sin int8, 3·10⁻⁴).
- Los dos fuentes corrieron en CPU sin modificar, compilados con `g++` (comprobación del
  agente, fuera del repo): sin accesos fuera de rango, y `sk43` igual a la emulación.
- **La fusión del experto compartido no está activa en CUDA.** Upstream solo la prende
  en ROCm (`fused_moe/utils.py:55`). Para el paso 4 de §11.3 el fork tiene que
  habilitarla (E = 257, top-k 9).
- Marlin redondea el peso de ruteo a fp16 en el lanzamiento de `down`; la prueba de la
  cadena no lo modela.
- `sk43_router` usa 78 registros (3 bloques por SM). Dos variantes de carga dan 64 y 57
  registros (4 bloques); cuál es más rápida se mide en la placa.
- Sin probar: el relevo entre fases con bloques realmente concurrentes (`__threadfence`
  y contador atómico), las tolerancias de las funciones aproximadas de la GPU, y Marlin
  consumiendo estos índices con E = 257.

### 15.6 Referencia capa por capa, loop y mediciones de la fase 0 (§4, §11.6; plan 0.2, 0.4, 0.5 y 5.1b)

Escritos `referencia.py`, `loop.py`, `medir_cresta.py`, `ruteo.py` y `taps.py`. Todo lo
verificado es sobre un config chico con pesos al azar, en CPU. **Nada corrió con los
pesos reales ni en la placa**: 0.3a, 0.3b y los números de G0 siguen abiertos.

- **Referencia contra el modelo entero de transformers** (config chico): diferencia 0
  en fp32 cuando el micro-lote es el del oráculo y hasta 2,6·10⁻⁵ si no; bit a bit en
  BF16 y fp16. Lee los dos formatos de checkpoint (el de `save_pretrained`, con una
  clave por experto, y el publicado, con claves 3D) y la tabla PLE desde otro
  directorio, también en FP8. Reanuda, y expone ganchos por subcapa que usan las otras
  herramientas.
- **Nombres del checkpoint real**: todas las claves de texto del índice real las
  consumen módulos armados con el config real. El formato de la tabla PLE en FP8 sale
  solo de los metadatos públicos del encabezado; sin probar con datos.
- **El oráculo de 0.3a se arma con `from_pretrained(dtype=...)`**, no con
  `model.to(torch.bfloat16)`: lo segundo también pasa a BF16 el buffer `inv_freq` del
  RoPE y en el modelo chico movió 0,047 un log-prob.
- **Loop**, reescrito desde la cuenta (el plugin no declara licencia): T=1 es igual a
  no tener adaptador, un adaptador neutro es igual a T=1, y la corrida capa por capa
  coincide con una composición en memoria para T=2 y T=3. El sidecar real de T=3 carga
  entero (54 de 54 tensores) en módulos con la geometría real.
- **Supuestos del loop que la placa confirma o tira**:
    - los pesos de las normas del sidecar se usan como `1 + w` (vienen centrados en
      cero, desvío 1,4·10⁻⁴ a 4,8·10⁻⁴; el `.json` no lo dice). Si está mal, 0.3b lo
      muestra enseguida;
    - `--pasadas` solo puede confirmar el T del sidecar o valer 1: las compuertas
      vienen plegadas por T, y T=2 y T=3 son archivos distintos;
    - solo se acepta `loop_cd_omega == 0`, que se trata como identidad;
    - el sidecar real de T=2 no se bajó ni se probó.
- **`medir_cresta.py`** rota con `cuant.rotar` y toma bloque y signos de
  `cuant.rotacion_de`. Para lo que `cuant.py` no rota (`xn` y `up` de la HC, PLE,
  `lm_head`, residuo) igual escribe la columna con Hadamard, con la misma convención, y
  la marca `supuesta` en la columna `rotacion` para que no se confunda con una rotación
  que algún kernel aplique.
- **`taps.py`** escribe un `taps_<i>.safetensors` por ventana, que es lo que lee
  `evaluar_taps.py`. El tap `mezclador` es la entrada de `lm_head`: entre el mezclador
  final de la HC y `lm_head` no hay norma.
- Correcciones a secciones anteriores que salieron de leer el sidecar y el índice,
  ya aplicadas arriba: la entrada del loop es 16384 → 128 → 8192 (§11.6); el mezclador
  entra **antes** de las capas 15, 19, 23 y 27 y lleva un `κ` (§4); el máximo de `|gs|`
  es 0,03555 (§4); la tabla PLE pesa 40,96 GB en BF16 y 20 GB en FP8 (§1).

### 15.7 Kernel de la GDN (§11.5; plan 4.4)

Escritos `sk50_gdn_decode` y `sk50b_gdn_q8`, con emulación (`sk50_emu.py`) y tests.
Compilan, sin derrame, y pasan el auditor con `--estricto`. **No corrieron en la placa:
ni siquiera está probado que `sk50_gdn_decode` lance** (544 hilos × 96 registros, 43 KB
de memoria compartida).

| Entrada | PTX arit / cvt / mma | SASS arit / cvt / mma | Registros | Bloques por SM |
| --- | --- | --- | --- | --- |
| `sk50_gdn_decode` | 2027 / 296 / 24 | 2401 / 103 / 24 | 96 | 1 |
| `sk50b_gdn_q8` | 71 / 16 / 0 | 55 / 16 / 0 | 35 | 6 |

- **Qué funde `sk50_gdn_decode`**: la recurrencia sobre el árbol en forma cerrada (el
  árbol entra solo por coeficientes: no hay ramas que dependan de los datos ni estado
  por nodo), las filas de la cinta, la actualización del estado con el token 0 y la
  reproducción de las filas aceptadas del paso anterior, la norma con compuerta y la
  Hadamard 128 por cabeza. Salida en fp32. Grilla (16, N): un bloque por (cabeza K,
  pedido), dueño de 2 cabezas V; 17 warps, 24 `mma` de fp16 cada uno.
- **No es entero**: la GDN es flotante por naturaleza (estado fp16, productos en
  núcleos tensoriales). El punto flotante está declarado; toda la aritmética fuera del
  `mma` va con operaciones IEEE de redondeo fijo y funciones propias (exp, softplus,
  sigmoide, recíproco, raíz inversa), sin instrucciones aproximadas ni división.
- **El int8 queda en un segundo lanzamiento chico** (`sk50b_gdn_q8`): el máximo por
  token abarca las 32 cabezas V, que viven en 16 bloques distintos. La convolución
  causal (`arbol_conv`) tampoco se fundió: su estado vive en la página de mamba de
  upstream. La capa queda en 5 lanzamientos (Marlin, `arbol_conv`, `sk50`, `sk50b`,
  Marlin), que es la meta de §11.
- **La compuerta de salida de Qwen4 es sigmoide, no SiLU** (`output_gate_type:
  sigmoid` en el config real; el 27B trae `swish`). `had_salidas.py` solo toma el
  camino de SK-25 cuando la activación es `silu`: para Qwen4 no engancharía. `sk50`
  ya lleva la sigmoide.
- **La cinta tiene otro formato que la de `pn122_cinta`**: `[ranuras][8][6208]` uint16
  con k̃ (fp16), d̃ (fp16) y e (fp32); reproducir es `S ← e·S + d̃·k̃ᵀ`, sin productos
  contra el estado. El materializador del 27B no la lee: **falta escribir el de
  Qwen4**.
- **El estado tiene que ser fp16.** El fork ya lo exige (`gdn_cinta.py`), pero el
  defecto de vLLM (`mamba_ssm_cache_dtype: auto`) sigue al dtype de la conv; hay que
  fijarlo al servir. Con 2 B por elemento el estado pesa la mitad de lo que decía §8.
- **Guarda de forma**: `gdn_cinta.py` solo acepta `H <= 8`; con TP=1 Qwen4 pone 16
  cabezas K en una placa. Es parte de la integración (no se tocó).
- Error de la emulación contra transformers (`torch_recurrent_gated_delta_rule` y
  `Qwen4MoeTextGatedDeltaNet`, geometría real, pesos al azar): 3,6·10⁻⁴ en salida y
  estado por paso, sin crecer en 300 tokens; 6,9·10⁻⁴ en la capa entera; 1,6·10⁻² ya
  decuantizado de int8. Árbol contra cada camino corrido como cadena: bit a bit.
- Los dos fuentes corren en CPU en los tests (`g++` con un emulador de warp por
  fibras, memoria compartida envenenada y tres órdenes de planificación): estado,
  cinta, salida, int8 y escalas bit a bit contra la emulación.
- Sin probar: el redondeo y el orden de suma del `mma` real (la emulación supone una
  suma exacta redondeada una vez; d̃, estado y salida dependen de eso), la disposición
  de fragmentos en el hardware, carreras con concurrencia real, y los tiempos. Las
  tolerancias de `test_sk50.py` no son mediciones de GPU.
- `ptxas` limita a 96 registros un bloque de 544 hilos e ignora `-maxrregcount`; el
  kernel entra justo, sin derrame.

### 15.8 Simulador W4A8 y tubería de cuantización (§9; plan fases 1 y 2)

Escritos `simular_w4a8.py` y `cuantizar_q4.py`, verificados en CPU sobre el modelo
chico. **Nada corrió con los pesos reales, en la placa ni cargado por vLLM.**

- **Simulador**: calibra sobre la referencia sin cuantizar (como el 27B), cuantiza con
  `cuant.gptq` sobre `W·R` y simula con un observador sobre los ganchos de la
  referencia. Con todo apagado da la referencia bit a bit, también con el loop; cada
  interruptor cambia la entrada solo de las lineales que dice. `--n0` (encogimiento de
  las Hessianas por experto) no tiene valor por defecto: hay que barrerlo.
- **Cuantizador**: `calibrar` / `cuantizar` / `estado` / `ensayo`, reanudable y con las
  dos etapas a la par. El checkpoint se relee con `cuant.leer_lineal` y
  `cuant.leer_expertos` y da los pesos medidos; cortar y retomar deja los mismos
  archivos. Comparte todo el código común con el simulador.
- **El cargador del fork no va a tomar la PLE en FP8 de un checkpoint
  compressed-tensors.** `nvidia/ple_layer.py` solo usa la tabla FP8 con su escala
  cuando la cuantización del modelo es `Fp8Config`. El punto 2.4 del plan (copiar los
  trozos FP8 oficiales) necesita ese cambio en el fork. Leído en el fuente, no corrido.
- **HC y router cuantizados necesitan código del lado del servidor.** Las lineales de
  la HC se construyen con `quant_config=None` (`nvidia/hyperconnection.py`). La
  simulación de HC en int8 o W4A8 y de router en int8 se puede medir, pero servirla no
  es solo cambiar el checkpoint; `cuantizar_q4.py` rechaza esas opciones.
- **`opciones.py` no lee todavía el bloque de rotación nuevo.** El checkpoint lo
  escribe bajo `residual_rotation` con `modo: entrada`, `semilla`, `bloque_entrada`,
  `entrada` (familias), `had_entrada` y `bloque_down`. Hoy se toman `bloque_down` y
  `had_entrada`; faltan `modo`, `semilla`, `bloque_entrada` y `entrada`, que nada
  suponga un residuo rotado cuando `modo` es `entrada` (el borrador rotado de PN149
  pide campos que este bloque no trae), y que `gdn_gates_in_qkvz` quede en falso. Los
  signos no van en el config: salen de la semilla con `cuant.signos`.
- **Nombre de la capa de atención.** transformers 5.26 renombra `full_attention` a
  `indexed_attention` al cargar y así lo guarda; el fork solo conoce `full_attention`,
  que es lo que dice el config publicado. El config de salida escribe siempre
  `full_attention`.
- **La emulación entera de `sk44` es lenta en CPU**: unos 0,17 s por posición. Sirve
  para medir su error con pocas ventanas cortas, no para la calibración entera.
- Estimado, sin medir: las Hessianas de una capa ocupan ~2,4 GB en disco, casi todo
  por las de `gate_up` por experto.
- Conviene simular en fp32 (`--dtype fp32`): en BF16 el producto del int8 por su
  escala se redondea y ensucia la medición.

### 15.9 Modelo chico fijo y desempate del indexador

**Modelo.** Los tests que corren un modelo entero usan uno solo, guardado en
`tests/idiotsavant/datos/q4_chico` (15 MB): 8 capas = 2 × [3 GDN + 1 QSA], ancho 128,
4 flujos, 8 expertos de a 2 más el compartido, PLE en la capa 1, indexador con
presupuesto 8, vocabulario 320. Los anchos son múltiplos de 128 (el grupo de GPTQ y
lo que pide Marlin), así que el mismo modelo se cuantiza con `cuantizar_q4.py` y se
puede servir. Pesos al azar en BF16, en varios shards y con las claves del config
publicado. Junto a él van unas ventanas de tokens y lo que transformers da con ellas
(estado después de cada capa y log p). `modelo_chico.py` lo arma, revisa las sumas y
dice si una máquina lo rehace con los mismos bytes.

- Con pesos al azar sirve para comprobar que las cuentas coinciden, no para medir
  calidad: crestas, KL y aceptación del borrador no dicen nada del 35B.
- Los kernels tienen las dimensiones del 35B escritas: sus tests arman módulos sueltos
  con la geometría real, no salen de este modelo.
- El arnés del fork en CPU sube `indexer_budget` en memoria, porque su sustituto de
  QSA es denso. Los pesos son los mismos.

**Desempate del indexador.** El puntaje de cada grupo de claves es una suma de ReLU:
vale exactamente cero cuando ninguna cabeza del indexador da positivo, y entonces
varios grupos empatan. `torch.topk` no fija cuál gana, y eligió distinto con la
secuencia entera que token por token: en el modelo chico, `generate` y la pasada
entera de transformers sobre la misma secuencia difirieron hasta 0,5 en los logits
desde la primera posición con selección rala (29 de 32 tokens greedy iguales). Con
desempate estable coinciden a 2,5·10⁻⁵.

- `referencia.py` fija el desempate: **gana el grupo de índice menor** (el modo
  `deterministic` que transformers trae y no usa por defecto). Las salidas guardadas
  del modelo chico son con esa regla.
- En el 35B la selección rala empieza pasados los ~2056 tokens de contexto (512
  grupos de 4 más la cola). Si a una consulta le quedan menos de 512 grupos con
  puntaje positivo, el resto de la lista se llena con grupos empatados en cero. **Cuán
  seguido pasa con los pesos reales no se sabe**: hay que contarlo en la placa.
- El kernel de selección del fork (`qsa_select_paged_tokens`) tiene su propia regla
  de empate, que no determiné. Si no es la misma, la KL servida contra la referencia
  en ventanas de 4096 tokens mezcla ese ruido con el de la cuantización (G2), y el
  solapamiento del top-k con el indexador en int8 (plan 1.3) también.
- El oráculo de 0.3a (`generate` de transformers) usa el `topk` sin fijar: la
  comparación greedy tiene que ser con una secuencia que entre en el presupuesto.

### 15.10 Mix-33G de orcarouter: vara de comparación, no base

`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`, archivo `Mix-33G` (33,1 GB). Según su
ficha (el repo pide login; no se abrió el archivo): Qwen4-35B-A3B abliterado y
cuantizado para llama.cpp con precisión mixta e imatrix, tabla PLE en IQ4_NL
(11,5 GB), solo texto, con la cabeza MTP. Contra su BF16 abliterado: KLD 0,080,
91,5 % de coincidencia del token siguiente. Entra en una placa de 24 GB (22,5 GB con
32K de contexto, tabla en disco).

- **No sirve de base para cuantizar**: ya gastó 0,080 de KL contra un umbral nuestro
  de 0,03 (G1); su BF16 abliterado no está publicado, así que no hay referencia para
  calibrar ni medir; y es GGUF, que ni la referencia ni el fork leen.
- **Sirve de rival** en la misma placa: velocidad y KL que el sm86 tiene que superar.
- Datos útiles de su ficha: la tabla PLE a 4,5 bits no les rompió la medición global
  (vale medir en la fase 1 si se puede bajar de FP8), y su MTP acepta 71–75 % con 2
  tokens de borrador en un prompt de código.
- Una base abliterada que sí entra en la tubería tiene que ser BF16 en safetensors.
  El adaptador del loop se entrenó sobre el Qwen4 original: sobre otra base hay que
  volver a medir si sigue ganando.

### 15.11 Bases sin censura y el loop medido por un tercero

Tres repos publican el Qwen4-35B-A3B con una ablación de direcciones, en BF16 y
safetensors con la disposición del oficial, Apache-2.0 y sin login. Se leyeron las
fichas y los archivos chicos; los pesos no se bajaron.

| | `cryptobandit/…-Uncensored` | `OpenUncensored/…-Uncensored` | `yanauto/…-Heretic` |
| --- | --- | --- | --- |
| Capas | 19–38 | 8–33 | 8–33 |
| Qué toca | salida de atención y experto compartido | salida de atención, compartido y los 256 ruteados | salida de atención y los 256 ruteados; compartido intacto |
| Edición | Heretic, rango 50 | proyección de rango 2, fuerza 1,5 | proyección de rango 3 que conserva la norma de cada columna; atención 1,31–1,60, una fuerza por experto de 0,16 a 3,60 (media 1,47) |
| Archivo de edición | no | `edit.safetensors` (1,3 MB) | `edit_basis.safetensors` (0,67 MB) y su script |
| KL que declara | 0,031 en los prompts de la búsqueda; 0,115 en el primer token (85 % de coincidencia) | ninguno | 0,068 de media contra el original sobre WikiText (mediana 0,026, p90 0,157, 89,2 % de coincidencia), los dos en NVFP4 |

- **Entran en la tubería sin otra descarga.** `edicion.py` lee los dos formatos
  publicados y rehace los pesos desde el BF16 oficial al cargarlos (cuenta en fp32,
  redondeo a BF16). `--edicion` está en la referencia, el loop, las mediciones, el
  simulador y el cuantizador. Que dé bit a bit el checkpoint publicado no está
  comprobado: `edicion.py --oficial --editado` lo compara tensor por tensor (plan 0.7).
- **La de OpenUncensored se puede aplicar al servir.** Usa la misma base y la misma
  fuerza en los tres escritores de la capa (mirado en las capas 8, 11, 20 y 33), así
  que editar los pesos es restarle a la salida de cada bloque su parte en la base,
  `y' = y − 1,5·B·(Bᵀy)`: dos productos punto de 2048 por bloque (probado en el modelo
  chico). Queda exacta después de cuantizar y un mismo checkpoint int4 sirve las dos
  variantes. Su ficha avisa que cuantizar los expertos a 4 bits puede debilitar la
  edición horneada; no lo midieron.
- **La de yanauto hay que hornearla antes de GPTQ.** Conservar la norma reescala cada
  columna de entrada: deja de ser una proyección de la salida.
- Los dos subespacios se parecen sin ser el mismo: cosenos principales 0,94–0,96 y
  0,60–0,90 entre la base de rango 3 y la de rango 2 (capas 8, 12, 20, 27 y 33).
- **Los KL de las fichas no son G1.** G1 se mide contra el BF16 de la misma base. El
  0,068 de yanauto dice cuánto se aleja la base editada del original en texto común:
  más del doble del tope de cuantización (0,03) y unas 50 veces lo que da el 27B
  (0,00134). Acá se mide con
  `referencia.py --edicion … --ref` sobre las ventanas apartadas.
- **Capacidad**, según la medición de yanauto (BF16): MMLU 77,2 % → 71,0 %
  (OpenUncensored) y 72,0 % (la suya) en 400 preguntas; MMLU-Pro 50,7 → 44,6 / 49,3;
  C-Eval 78,0 → 73,7 / 76,7; HumanEval 92,1 → 92,1 / 94,5. La ficha de OpenUncensored
  no ve cambio en MMLU con su muestra. Con 400 preguntas el error estándar es de ~2
  puntos: indicio, no prueba.
- Las tres tocan capas del núcleo del loop (12–27), y el adaptador se entrenó sobre el
  original.

**El loop medido por un tercero.** El repo de yanauto trae
`benchmarks/exp_w2_04_looped_report.json`: el adaptador de
`sliderforthewin/Looped-Qwen4-35B-A3B` sobre el Qwen4 original en BF16, con una
implementación propia (núcleo 12–27, mezcladores en 15, 19, 23 y 27; T=1 igual al modelo
sin ganchos; el script no se leyó).

| Texto | Tokens | NLL T=1 | T=2 | T=3 |
| --- | --- | --- | --- | --- |
| WikiText-2 | 16 368 | 1,9114 | 1,9123 | 1,9147 |
| Chat con razonamiento | 3 296 | 0,8622 | 0,8684 | 0,8617 |
| Razonamiento generado por el modelo | 1 499 | 0,0904 | 0,0882 | 0,0879 |

La ganancia de T=3 es −0,003, +0,0005 y +0,002 nats; la ficha del adaptador declara
0,0075 (0,162 → 0,155). Solo aparece algo, y menos, en el texto que generó el propio
modelo, y las muestras son chicas. Sobre su variante editada T52 tampoco ganó, y
MMLU-Pro bajó de 42,9 % a 35,7 % con T=3 (56 preguntas).

**Base elegida (2026-12-06): la de yanauto.** Publica la edición, deja intacto el
experto compartido y, en su propia medición, es la que menos capacidad pierde. Se
hornea antes de GPTQ con `--edicion`.

Consecuencia de la medición del loop: la ganancia en BF16 sobre nuestro tráfico pasa a
ser una puerta propia (G0c, plan 0.3b) antes de escribir nada más del loop. `sk48` y
`sk49` siguen sin escribirse. Lo demás (rotación, GPTQ, W4A8, KV int8, kernels,
borrador) no depende del loop.

### 15.12 Tabla PLE de n-gramas: cuánto cuesta y si conviene una caché en la placa

Pregunta: ¿medir el ancho de banda de los n-gramas y cachear parte de la tabla en VRAM?
Todo en CPU, con las trazas del perfil base (`datos/t/perfil/trazas_base`, W4A16, T=1,
sin especular) y `tools/idiotsavant/qwen4_looped/ple_filas.py` (`traza` y `filas`).

**Qué es.** Una sola capa (`ple_layer_ids: [2]`, `layers.1.ple`). Por token, 16
búsquedas: 8 cabezas de 2-gramas y 8 de 3-gramas (`ngram_size` 3, `heads_per_ngram` 8).
El id es `(t·m0 ⊕ t₋₁·m1 [⊕ t₋₂·m2]) mod pₕ + offₕ`, con pₕ el primo h-ésimo después de
10⁷ (`ple_layer.py:412-476`); las 8 cabezas de un orden buscan el mismo n-grama con otro
módulo. Tabla 160.003.584 × 128 F8_E4M3 con una escala global bf16 (0,005127), 20,5 GB.
Las 16 filas de 128 se concatenan (2048), se descuantizan y pasan por `key_proj`
(2048→8192) y `value_proj` (2048→2048), bf16 y replicadas, más compuerta, normas y una
conv corta (`ple_layer.py:1196-1229`).

**Dónde vive.** `ple_en_ram` (`servir_q4.sh`): cada rango aloja su mitad de filas en RAM
fijada y la placa la lee por UVA (`ple_layer.py:109-125`), 80.001.792 filas = 9,54 GiB
por proceso, 19,1 GiB de RAM. El corte TP cae en la fila 80.001.792: la placa 0 tiene
las cabezas de 2-gramas (y las primeras 832 filas de la cabeza 8, de 3-gramas), la 1 las de
3-gramas. `VocabParallelEmbedding` enmascara, busca (`F.embedding` sobre la vista UVA:
`vectorized_gather_kernel`), pone a cero las filas ajenas y hace un all-reduce int8
(`vocab_parallel_embedding.py:519-536`). Los ids salen de una op propia que corta el
grafo por partes (`compilation.py:771`); en decode todo va en el grafo completo.

**Costo medido** (mediana por paso, µs de kernel, las dos placas dan lo mismo salvo la
lectura en prefill):

| Tramo | Decode (T=1) | Prefill, trozo de 2048 |
| --- | --- | --- |
| Ids (53 kernels elementales de torch) | 70 | 125 |
| Lectura de la tabla por UVA | 3,0 | 368 (placa 0) / 485 (placa 1) |
| Máscaras | 2,2 | 10-12 |
| All-reduce int8 de [T,16,128] | 8,6-9,3 | 486 / 376 (espera a la otra placa) |
| `key_proj` + `value_proj` bf16 (40 MB) | 55 | 1.488 |
| Resto (descuantizar, compuerta, normas, conv) | 34 | 1.683 |
| **Total del camino PLE** | **173 (2,2 % de 8.023)** | **4.160 (1,45 % de 286.000)** |

La lectura de la tabla en sí: 3 µs por paso de decode (8 filas propias de 128 B, más 8
lecturas de la fila 0 por las máscaras: manda la latencia del PCIe, no los bytes) y
0,37-0,49 ms por trozo de 2048 (16.384 filas propias, 2 MB: 4,3-5,7 GB/s efectivos
sobre un enlace PCIe 4.0 x8 en las dos placas). El perfil por categorías no tiene una
categoría para esto: el camino cae en la capa 1 (369 µs contra 180 de una GDN), las
GEMM en "Proyecciones HC" y los ids en "Resto".

**Filas calientes** (`ple_filas.py filas`; top N de la calibración, 1,05 M tokens;
fracción de búsquedas de la placa servidas desde la caché):

| Por placa | Filas | 2-gramas: eval / batería | 3-gramas: eval / batería |
| --- | --- | --- | --- |
| 64 MB | 524.288 | 65,2 % / 17,6 % | 46,9 % / 8,2 % |
| 256 MB | 2,1 M | 69,1 % / 19,9 % | 52,5 % / 11,2 % |
| 1 GB y 2 GB | 8,4 M / 16,8 M | 69,1 % / 19,9 % (techo) | 52,8 % / 11,3 % (techo) |

Con 1 M tokens de calibración solo aparecen 1,2 M filas de 2-gramas y 2,2 M de
3-gramas: arriba de 256 MB la caché no se llena y el techo sube ~5 puntos por cada vez
que se duplica el texto. Sobre los prompts de la batería (castellano) cubre muy poco.
Dentro de un mismo pedido de 4096, el 58-69 % de los n-gramas ya apareció antes.

**Conclusión: no conviene cachear la tabla en VRAM.** Aunque acertara siempre, ahorra a
lo sumo ~1,5 µs por paso de decode (0,02 %; además, con 8 búsquedas por placa basta un
fallo para pagar la latencia del PCIe) y ~0,2-0,4 ms por trozo de prefill (≤ 0,15 %),
y cada GiB que use le quita ~94 mil tokens a la KV (9,0 GiB = 846.926 tokens). La
tabla entera en la placa ya se midió: 9,4 GiB menos de KV y no fue más rápida
(PRUEBAS_GPU "Velocidad"). Pasar las filas FP8 a int8 no cambia los bytes (1 por
elemento) y agrega error: 0,65 % de L2 relativo por fila con escala por fila (p99
0,88 %), 1,06 % con escala global (60.000 filas reales de tres trozos).

**Lo que sí pesa en el mismo camino** (estimado, sin medir): (1) fundir el cálculo de
ids en un kernel Triton, ~-65 µs por paso de decode (~0,8 % de tg) y ~-0,1 ms por trozo;
(2) `key_proj`/`value_proj` están en el `ignore` y van en bf16 replicadas (40 MB por
placa y paso): en W4 o int8 bajarían ~35-40 µs por paso, con KL a medir; (3) fundir
descuantizar, compuerta y normas, ~-25 µs; (4) el all-reduce suma ceros: un all-gather
de la mitad de los bytes o leer las 16 cabezas en cada placa desde una sola copia en RAM
compartida le sacaría ~5-9 µs por paso y parte de los ~0,4 ms por trozo.

**SK-51.** `VLLM_Q4_PLE_SK=1` reemplaza
los ids, la máscara, el `F.embedding` y el `masked_fill` por un kernel entero
(`kernels/cuda/sk51_ple_ids.cu`, `vllm/idiotsavant/ple_q4.py`): un bloque de 128 hilos
por token (16 cabezas x 8 trozos de 16 B), módulo por los primos con Barrett (cero
punto flotante en PTX y SASS, `ptx_sin_fp.py --estricto`), 20 registros, sin derrame.
Sale por la misma op que ya cortaba el grafo (`qwen4_exp_compute_ple_ngram_ids`, cuyo
`output` pasa a ser la salida [T, 16, 128]): la lista de ops que cortan el grafo y la
config del 27B no cambian. La emulación es igual al fork bit a bit en CPU
(`test_sk51_emu.py`). Ganancia *estimada*: ~65-70 µs por paso de decode, ~0,13 ms
por trozo de prefill (la lectura de la tabla ya no lee la fila 0 de las búsquedas
ajenas). En la placa (2026-12-06): `test_sk51.py` pasa entero (25 casos: bit a bit contra la
emulación y contra `compute_ngram_ids` del fork en la placa, tabla fijada leída por UVA,
grafo CUDA reproducido con otros tokens y otro `qsl`). Aislado, en grafo CUDA, con 1 GiB
de tabla fijada y constantes escaladas (`benchmark_ple_q4.py --gib 1`, una corrida):

| Filas | Fork (ids + máscara + búsqueda + `masked_fill`) | SK-51 |
| --- | --- | --- |
| 1 | 88,2 µs | 4,3 µs |
| 8 | 84,5 µs | 5,3 µs |
| 2048 | 450,4 µs | 207,8 µs |

Sin medir todavía dentro del modelo servido (`pruebas_q4.py base --ple-sk`).

Lo que queda descrito y no se hizo:

- **El all-reduce int8 de [T,16,128]**: la mitad de los bytes son ceros. Un all-gather
  exacto no sale directo porque el corte cae dentro de la cabeza 8 (832 filas en la
  placa 0). Sale exacto y simétrico si las dos placas leen las 16 cabezas de una sola
  copia de la tabla en memoria compartida del host (`/dev/shm` registrada con
  `cudaHostRegister` en los dos procesos, 20,5 GB en vez de 2 x 9,54 GiB). Así no hay
  comunicación (-9 µs por paso de decode, -0,4 ms por trozo), pero cada placa lee el
  doble de filas (prefill +~0,4 ms por trozo, *estimado*) y el cargador cambia (un
  rango escribe y el otro espera). No es simple: no se hizo.
- **Descuantizar + compuerta + normas** (~34 µs por paso de decode, 1,7 ms por trozo):
  un kernel por token que tome los 2048 bytes F8 ya sumados, los escale (escala global),
  y después de las dos GEMM haga las normas agrupadas de key y query, la compuerta
  `sigmoid(sign·sqrt|k·q|/sqrt(2048))` y la norma de la conv. Cae a 2-3 kernels si las
  GEMM quedan afuera.
- **`key_proj` (2048→8192) y `value_proj` (2048→2048)**: bf16 replicadas, 40 MB por
  placa y paso (55 µs). Juntas son una sola GEMM de 2048→10240 sobre la misma entrada.
  En W4 (Marlin, como el resto) o en int8 bajarían a ~10-15 µs. Es del checkpoint (hoy
  están en el `ignore` de `cuantizar_q4.py`) y pide medir la KL.

