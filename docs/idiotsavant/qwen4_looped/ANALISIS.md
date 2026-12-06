# Looped-Qwen4-35B-A3B en sm86: análisis

Qué hace falta para llevar las técnicas de idiotSavant (rotación, GPTQ int4, activaciones
int8, KV int8, kernels PTX) a `sliderforthewin/Looped-Qwen4-35B-A3B` y servirlo con este fork
en 2× RTX 3090. El plan de trabajo está en [PLAN.md](PLAN.md).

Cada dato lleva su origen: *verificado* (leído del código de este árbol, de las cabeceras
safetensors o de los tensores del adaptador), *estimado* (cuenta mía a partir de las formas)
o *por medir*. Nada de este documento se corrió en GPU.

## 1. Resumen

- **Se puede**, pero no es un port: es un modelo distinto (MoE, residuo de 4 streams,
  atención dispersa, tabla PLE de 20 GB) con un adaptador de loop encima. El grueso del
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
  auditado para comprobar que no quedó punto flotante donde el diseño es entero (§11.1).
  El auditor ya está: `tools/idiotsavant/ptx_sin_fp.py`.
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
    - 4 `HCCrossPassMixer` (L15, 19, 23, 27): mensaje de bajo rango entre pasadas.
- Cuenta de la entrada (plugin, `HCPreFoldedWorkspaceEntry.forward`), en fp32:
  `x = a + gs·(ŝ − a) + gm·δ`, con `gs`, `gm` **por (stream, canal)**.
- Magnitudes: `|gs| ≤ 0,035` (desvío ~0,017), `gm` ~0,002–0,005, mezcladores ~0,001–0,003.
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
| Árbol de borradores (DFlash2 / MTP) | Sí, con costo | En MoE cada fila suma expertos distintos (§8.2) |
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
  horneado. Es exacto y cuesta una FWHT por subcapa, no bytes.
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
| MTP int4 | ~0,4 |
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

Estado GDN por secuencia: 32 × 128 × 128 × 4 B ≈ 2,1 MB por capa-pasada → 63 MB (T=1),
88 MB (T=2), 113 MB (T=3).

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
   de T=1 pasan de 2,2 a ~3,8 GB. La especulación sigue rindiendo, menos que en el 27B.

### 8.3 Disco (300 GB, *estimado*)

| Qué | GB |
| --- | --- |
| BF16 sin la PLE (archivos 11 a 33; el 11 trae un resto de PLE) | ~75 |
| PLE desde `Qwen/Qwen4-35B-A3B-FP8` | ~20,5 |
| Estados de calibración: 256 × 4096 tokens × 8192 × 2 B = 17,2 GB cada uno; 2 vivos sin loop, 4 con loop | 34–69 |
| Hessianas (transitorias; un experto son 2048² fp32, 256 expertos ≈ 2,2 GB por capa en triángulo) | ~10 |
| Checkpoint de salida | ~42 |
| **Total** | **~180–215** |

Entra con margen. Con 128 muestras en vez de 256 los estados bajan a la mitad.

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
  0,0075 nats de ganancia contra una KL de cuantización que en el 27B fue 0,0178.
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
PTX auditado para comprobar que no hay punto flotante donde no debe.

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

**El PTX es el artefacto, y se audita.** Los kernels se compilan a PTX antes de cargarlos
justamente para poder comprobar qué instrucciones quedaron. El compilador mete punto
flotante donde el fuente parece entero (una división, un cast, una constante, un helper de
`cuda_fp16.h`), y una sola de esas rompe el diseño entero sin dar ningún error. Mirar el
fuente no alcanza: hay que mirar el PTX.

- Cada kernel declara en su fuente cuántas instrucciones flotantes admite:
  `// PTX-FP sk31_qsa_decode: 0` para un kernel entero, o un máximo por clase para uno de
  frontera (`aritmetica=24 conversion=16`).
- `tools/idiotsavant/ptx_sin_fp.py` compila igual que `ptx_lab`, cuenta en el PTX las
  instrucciones con tipo flotante de cada entrada (aritmética, `cvt`, comparaciones, `mma`
  con f16/f32, movimientos, y aparte las de f64) y falla si una entrada supera su
  contrato. Con `--detalle` dice de qué línea del fuente salió cada una. No necesita GPU.
- Un kernel nuevo sin contrato no entra (`--estricto`).
- Esto va **antes** de medir bit a bit o velocidad: es la primera condición de G3.

Estado de los kernels del 27B, medido con ese script (nvcc 13.0.88, mismos flags que
`ptx_lab`, defines por defecto salvo donde se indica):

| Resultado | Entradas |
| --- | --- |
| 0 instrucciones flotantes | `sk18h_batch2`, `sk18h_decuant`, `sk18h_decuant_tile`, `sk18h_escribir2`, `sk18h_prep2`, `sk18h_union4`, las 6 de `sk18i_*`, `lab_mma_s8`, `lab_mma_s4` |
| Solo f64, a propósito (recíproco en double documentado en el fuente) | `sk18h_salida`: 26 |
| `mma` entera y softmax en fp32 (así lo documenta su cabecera) | `sk30_decode` con `-DNQ=2 -DPV8=1 -DPHL=1 -DVCG=1 -DPING=0`: 0 `mma` flotantes, 346 aritméticas |
| El mismo fuente sin los defines de producción | `sk30_decode`: 32 `mma` en f16 |
| Con punto flotante (normas, SiLU, estado GDN, cuantización) | `sk23`, `sk25`, `sk26`, `gdn_arbol`, `pn122_cinta`, `arbol_conv`, `sk24_ar_i8` |

La cuarta fila es el argumento contra los `#if`: el mismo archivo da un kernel con `mma`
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
5. `sk31_qsa_decode` (PTX nuevo): SK-30 sobre la lista de ≤ 2051 índices con 8 Q por KV.
   Son ~1 MB de K y ~1 MB de V por fila en int8: un lanzamiento en vez de split-K + merge.
6. `sk25` modo 1 → Marlin `o_proj`.

### 11.5 GDN (prioridad 4)

Los del 27B son para 8 cabezas K y 24 V por placa. Para Qwen4 se escriben kernels propios
(16 K, 32 V, TP=1), ya con las dos fusiones que el informe anotó: `pn122_cinta` dentro de
`gdn_arbol`, y la norma con compuerta + Hadamard por cabeza de SK-25 dentro de `gdn_arbol`.

### 11.6 Loop (prioridad 5)

El plugin hace decenas de ops de torch por paso (2 entradas y 8 mezcladores en T=3, en
fp32). Meta: un kernel por entrada y uno por mezclador (bajo rango 8192 → 128 → 8192, pesos
en fp16). El mezclador se puede fundir con `sk40_hc_norma` de la capa donde entra.

### 11.7 Qué no conviene pasar a PTX

- Prefill (m ≥ 512): decuantizar y usar Triton/FlashInfer, como en el 27B.
- PLE (una sola capa), visión y MTP: upstream.
- `cooperative_topk` y `qsa_pre_indexer`: ya están fundidos.

## 12. Correcciones a lo que dije en el chat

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

## 13. Riesgos

| Riesgo | Cómo se detecta | Salida |
| --- | --- | --- |
| El residuo no entra en fp16 (BF16 tiene más rango) | G0: máximo absoluto del residuo y de los intermedios | Residuo en BF16/fp32 dentro de los kernels de la HC; las lineales siguen en int8 |
| La ganancia del loop se pierde con W4A8 | G1 en simulación torch | Activaciones fp16 en el core, o reentrenar las compuertas del adaptador sobre la base cuantizada, o servir T=1 |
| La HC no tolera cuantización | G-HC | Queda en BF16 (cuesta ~0,5 GB por paso en T=1) |
| El int8 cambia el top-k del indexer | Solapamiento de índices contra BF16 | Indexer en BF16 (64 B/token) |
| Expertos raros mal calibrados | Error local por experto contra cantidad de tokens | Más encogimiento, más muestras, o RTN con escala fina |
| El modelo no carga en este árbol (`qwen4_moe`, nombres de pesos) | Fase 3, primer arranque | Config propio con `model_type: qwen4_exp` y mapeo de nombres |
| PLE entre placas dentro de un grafo CUDA | Fase 3 | Buscar la PLE antes del grafo; o PLE en RAM fijada si hay ≥ 48 GB |
| MTP entrenado sobre el oculto de T=1 | Tasa de aceptación con T>1 | Borradores sin loop o DFlash2 |

Licencias: Qwen4-35B-A3B es Apache-2.0 y el adaptador es MIT (según sus fichas). Falta
mirar la licencia del plugin antes de copiar código suyo a este árbol.
