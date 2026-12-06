# Looped-Qwen4-35B-A3B en sm86: plan de trabajo

El porqué de cada decisión está en [ANALISIS.md](ANALISIS.md). Este archivo es la lista de
trabajo: fases, entregables, puertas de decisión y comandos.

## Objetivo

Servir `Qwen/Qwen4-35B-A3B` con el adaptador `sliderforthewin/Looped-Qwen4-35B-A3B` en
2× RTX 3090 con este fork, con pesos int4, activaciones int8 y KV int8.

Criterios de éxito, en orden:

1. **Calidad**: KL(BF16‖servido) sobre posiciones de asistente ≤ 0,03 nats en T=1 (el 27B
   quedó en 0,0178), y NLL servido en T=2 menor que en T=1.
2. **Capacidad**: ≥ 150 mil tokens de contexto total con T=2.
3. **Velocidad**: paso de decode ≤ 2× el piso por bytes (ANALISIS §8.2).

## Máquina

2× RTX 3090 (24 GiB), 300 GB de disco. Anotar acá antes de empezar, porque cambia la fase 3:

- RAM: ___ GB (con ≥ 48 GB la PLE puede vivir en RAM fijada como alternativa)
- Disco: NVMe / SATA, ruta de trabajo: ___
- Driver / CUDA / `nvcc`: ___
- ¿Mismo tope de potencia y P2P que en el 27B?: ___

## Orden y puertas

```text
Fase 0  referencia + mediciones ──G0──┐
Fase 1  simulación W4A8 en torch ─G1, G-HC─┐
Fase 2  cuantizar y armar el checkpoint    │
Fase 3  servir sin kernels nuevos ────G2───┤
Fase 4  kernels int8 sm86 ────────────G3───┤
Fase 5  especulación con loop              │
Fase 6  TP=2 (opcional)                    │
Fase 7  publicar                           ┘
```

| Puerta | Qué se mide | Decide |
| --- | --- | --- |
| **G0a** | Cresta (máx/rms) de cada entrada de subcapa, con y sin Hadamard | ≤ ~4 sin rotar: esa familia va sin rotación de entrada. Si no, con rotación |
| **G0b** | Máximo absoluto del residuo y de los intermedios | < ~3·10⁴: modelo en fp16. Si no, residuo en BF16/fp32 dentro de los kernels de la HC |
| **G1** | NLL y KL en T=1, 2, 3 con W4A8 simulado | KL(T=1) ≤ 0,03 para seguir. Loop: si retiene ≥ 50 % de la ganancia BF16 se sirve con loop y se elige T; si no, T=1 y se evalúa reentrenar el adaptador |
| **G-HC** | KL extra al cuantizar la HC | ≤ 0,003 nats: se cuantiza. Si no, queda en BF16 |
| **G2** | Servido contra simulación | KL servida dentro de +10 % de la simulada y mismo texto greedy en la batería |
| **G3** | Cada kernel nuevo, en este orden: contrato `PTX-FP` (`ptx_sin_fp.py`), registros y derrame (`ptx_recursos.py`), emulación entera | Sin punto flotante fuera del contrato, sin derrame y bit a bit igual; recién después se mide velocidad |

## Fase 0 — Referencia y mediciones

Todo en torch, capa por capa, una placa. Sin vLLM.

- [ ] **0.1 Descargas** (~100 GB). Ver "Primer día".
- [ ] **0.2 `tools/idiotsavant/qwen4_looped/referencia.py`**: pasada BF16 capa por capa
  (misma mecánica que `calibrar` de `reproducir/idiotsavant.py`: una capa en GPU, estados
  en disco). Oráculo: `modeling_qwen4_moe.py` de transformers. Incluye PLE (capa 1, tabla
  FP8 en la placa 1 o por mmap) y el loop (`HCWorkspaceEntry` y mezcladores, cuenta del
  plugin en fp32).
- [ ] **0.3 Validar la referencia**: (a) continuación greedy de una secuencia corta igual a
  la de transformers con el modelo entero descargado a disco; (b) NLL(T=2) < NLL(T=1) sobre
  texto apartado, del orden publicado (0,162 → 0,155).
- [ ] **0.4 `medir_cresta.py`** → `cresta.tsv`. Por capa y por familia: entrada de
  `in_proj_qkvz`, de `qkv_proj`, del MoE, de `out_proj`, de `o_proj`, de `down_proj` (por
  experto), `xn` (entrada de la HC), entrada de `up`, entrada del indexer. Columnas: cresta
  p50/p99/máx sin rotar y con Hadamard, curtosis, máximo absoluto.
- [ ] **0.5 Conteo de ruteo**: tokens por experto y por capa (dimensiona el encogimiento
  de las Hessianas) y expertos distintos por paso con 1, 4 y 9 filas (dimensiona el costo
  del árbol de borradores).

Calibración: el mismo tráfico agéntico del 27B (256 × 4096), retokenizado con la plantilla
de Qwen4. Apartar 16 secuencias para evaluar.

**Salida: G0.** Se anota el resultado en este archivo.

## Fase 1 — Simulación W4A8 en torch

- [ ] **1.1 `simular_w4a8.py`** sobre la referencia: pesos con `gptq()` de
  `idiotsavant.py`, activaciones con int8 por token simulado en los mismos puntos donde lo
  harán los kernels, KV int8 por token-cabeza simulada, rotaciones según G0.
- [ ] **1.2 Hessianas por experto** con encogimiento hacia la global; barrer `n0`.
- [ ] **1.3 Ablaciones** (KL y NLL en T=1, 2, 3): rotación sí/no por familia; HC en BF16,
  int8 y W4A8; router con entrada fp16 o int8; indexer int8 (solapamiento del top-k); core
  con activaciones fp16; **escala int8 estática** contra por token en la salida de la HC
  (si pasa, ahorra un lanzamiento por lineal, ANALISIS §11).
- [ ] **1.4 Loop**: Hessianas del core con la pasada 0 sola contra pasadas 0–2 en una capa.

**Salida: G1 y G-HC.** Queda fijada la receta: qué se rota, qué se cuantiza, qué T.

## Fase 2 — Cuantizar y armar

- [ ] **2.1 `cuantizar_q4.py`** (hija de `idiotsavant.py`: `calibrar` / `cuantizar` en
  paralelo, reanudable, `estado`, `ensayo`). Las Hessianas se borran al cuantizar la capa.
- [ ] **2.2 Formato**: compressed-tensors pack-quantized como el 27B. Expertos con los
  nombres que espera `CompressedTensorsW4A8Int8MoEMethod` / `CompressedTensorsWNA16MoEMethod`.
- [ ] **2.3 `config.json`** propio: `model_type: qwen4_exp`, arquitectura registrada en
  este árbol, y bloque de rotación nuevo (`modo: entrada`, semilla, `had_entrada`,
  `bloque_down: 512`) leído por `vllm/idiotsavant/opciones.py`.
- [ ] **2.4** PLE: copiar los trozos FP8 oficiales. Embedding, visión, HC: BF16.
- [ ] **2.5 `error_local`** por capa y por experto, como en el 27B.

## Fase 3 — Servir sin kernels nuevos

Primero correcto, después rápido. TP=1, activaciones fp16 o BF16 según G0b, KV sin
cuantizar, HC en BF16, kernels Triton de upstream.

- [ ] **3.1** Cargar el checkpoint en `Qwen4ExpForConditionalGeneration` (T=1). Resolver
  nombres de pesos y config.
- [ ] **3.2** dtype: si G0b da fp16, levantar las exigencias de BF16 de `qsa.py` e
  `indexer_qsa.py` y probar los kernels Triton de QSA en fp16.
- [ ] **3.3** PLE en la placa 1: mover `Qwen4ExpNGramEmbedding` y hacer la búsqueda fuera
  del grafo (los ids ya se calculan fuera, `qwen4_exp_compute_ple_ngram_ids`). Visión en
  la placa 1.
- [ ] **3.4** MoE con Marlin en sm86 (`moe_wna16_marlin_gemm`, entrada fp16).
- [ ] **3.5** Loop: plugin `vllm_looped_qwen38` sin tocar (`LoopedQwen4Moe*`,
  `VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_CD_OMEGA=0`). Verificar que T=1 con plugin da lo
  mismo que sin plugin.
- [ ] **3.6** `tools/idiotsavant/bateria.py` y KL servida.
- [ ] **3.7** Perfil del paso de decode por kernel (lanzamientos y µs, como en
  `informe_kernels_sm86.md`). Corrige el conteo de ANALISIS §11, que es de lectura de
  código, y fija el orden de la fase 4.

**Salida: G2.** Primer número de tok/s, sin optimizar: es la línea base.

## Fase 4 — Kernels int8 sm86

Orden según ANALISIS §11 (lanzamientos y bytes por paso); se confirma con el perfil de
3.7.

Reglas (ANALISIS §11.1), sin excepciones:

- **Un kernel, una forma, un fuente.** Dimensiones literales de Qwen4, sin `-D`, sin `#if`
  de variantes y sin condicionales adentro. Se reescribe; no se generaliza ni se toca el
  kernel del 27B. Lo que cambia con el modo lo decide el lanzador eligiendo otro kernel.
- **El PTX se audita antes que nada.** Cada fuente lleva su contrato `// PTX-FP nombre: 0`
  (o el máximo por clase si es de frontera) y `ptx_sin_fp.py --estricto` tiene que pasar.
  Si aparece una instrucción flotante que no estaba pactada, se arregla el fuente
  (`--detalle` dice la línea) antes de medir nada.
- Después: `ptx_recursos.py` (registros, derrame 0), test bit a bit contra la emulación
  entera en `tests/idiotsavant/`, y recién ahí la velocidad.

- [ ] **4.1 HC** (400–860 lanzamientos por paso hoy): `sk40_hc_norma`, `sk41_hc_compuerta`
  y, si hay rotación o escala dinámica, `sk42_had_q8`. Si G-HC pasó: `down`/`up` en
  Marlin W4A8. Probar el lanzamiento cooperativo con el cargador PTX y dentro del grafo.
- [ ] **4.2 MoE**: `sk43_router` (GEMV fp32 + softmax + top-8 + índices); Marlin con la
  int8 ya hecha (`VLLM_MARLIN_INPUT_DTYPE=int8`); `sk23m` (SiLU·mul + H512 + int8);
  experto compartido fundido; la suma pasa a `sk40_hc_norma`.
- [ ] **4.3 QSA con KV int8**: `index_qk_proj` empaquetado en el Marlin de `qkv_proj`;
  `sk18h_escribir2` + `prep2` fundidos (dim 256); `sk31_qsa_decode` (lista de ≤ 2051
  índices, 8 Q por KV); prefill decuantizando las páginas que toca; levantar la
  restricción de KV en `qsa.py`; subir `FORMATO` en `kv_formato.py`. Una KV por pasada.
- [ ] **4.4 GDN**: kernels propios para 16 cabezas K y 32 V (no se tocan los del 27B),
  ya con `pn122_cinta` y la parte de norma + Hadamard de SK-25 dentro; PN155.
- [ ] **4.5 Indexer int8** (clave comprimida), solo si 1.3 dio solapamiento suficiente.
- [ ] **4.6 lm_head int4** (PN139): kernel propio para N=248320, K=2048.
- [ ] **4.7 Loop**: entrada y mezcladores como un kernel cada uno; portarlos a
  `vllm/idiotsavant/` (mirar antes la licencia del plugin).
- [ ] **4.8 Grafo CUDA** completo para el decode uniforme con loop.

**Salida: G3** por kernel y `informe_kernels` del modelo nuevo.

## Fase 5 — Especulación con loop

- [ ] MTP de Qwen4 (`Qwen4ExpMTP`) en int4 sobre el oculto de T>1: medir aceptación.
- [ ] Árbol: SK-30/31 con 8 Q por KV (9 tokens × 8 = 72 filas, hoy el tope es 64).
- [ ] Costo real por fila en MoE (0.5) contra aceptación: elegir K.
- [ ] Alternativa: borradores con T=1 y verificación con T=2.

## Fase 6 — TP=2 (opcional)

Solo si la fase 4 queda lejos del objetivo y el perfil dice que son bytes y no
lanzamientos. Trabajo: restricción de TP del plugin, SK-24 para 80–144 all-reduce por paso,
HC replicada (cuantizarla pasa a ser casi obligatorio).

## Fase 7 — Publicar

Repo en HF con `reproducir/`, ficha con las mediciones, imagen del fork, entradas en
`docs/idiotsavant/INVENTARIO.md`, `CAMBIOS_SM86.md` y `variables.tsv`.

## Sin GPU: lo que se puede programar ya

Trabajo que se puede escribir y verificar en CPU, antes de tener el modelo en la placa:

- [x] Auditor de PTX y su test: `tools/idiotsavant/ptx_sin_fp.py`,
  `tests/idiotsavant/test_ptx_sin_fp.py`.
- [ ] Referencia torch capa por capa con loop (0.2), verificada contra el modelo de
  transformers y los módulos del plugin en un config chico con pesos al azar.
- [ ] `medir_cresta.py` (0.4) y conteo de ruteo (0.5), probados sobre ese config chico.
- [ ] Simulador W4A8 (1.1): cuantización simulada, GPTQ con Hessianas por experto,
  rotaciones horneadas con chequeo de exactitud, empaquetado del checkpoint.
- [ ] Emulación entera de cada kernel nuevo (la especificación bit a bit contra la que
  se prueba el PTX en la placa).
- [ ] Fuentes `.cu` de los kernels nuevos: acá se compilan a PTX, se auditan y se miran
  registros y derrame con `ptxas`. Correrlos y medirlos, solo en la placa.

## Primer día en la PC

Bajar la rama y correr el chequeo de la rotación (CPU, segundos):

```bash
git fetch origin claude/qwen4-looped-sm86
```

```bash
git checkout claude/qwen4-looped-sm86
```

```bash
uv run --no-project --with numpy python tools/idiotsavant/qwen4_looped/verificar_rotacion.py
```

Auditoría del PTX de los kernels actuales (dentro de la imagen del fork, sin GPU):

```bash
python3 tools/idiotsavant/ptx_sin_fp.py
```

Descargas (cambiar `/datos` por la ruta de trabajo). BF16 sin los 10 archivos que son solo
PLE:

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir /datos/q4-bf16 \
  --exclude "model-0000[1-9]-of-00033.safetensors" "model-00010-of-00033.safetensors"
```

Índice del FP8, para ver qué archivos traen la PLE:

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 model.safetensors.index.json config.json \
  --local-dir /datos/q4-fp8
```

```bash
python3 -c "
import json
m = json.load(open('/datos/q4-fp8/model.safetensors.index.json'))['weight_map']
print(' '.join(sorted({v for k, v in m.items() if 'ngram_embedding' in k})))"
```

Bajar esos archivos con `hf download Qwen/Qwen4-35B-A3B-FP8 <archivos> --local-dir /datos/q4-fp8`.

Adaptador:

```bash
hf download sliderforthewin/Looped-Qwen4-35B-A3B --local-dir /datos/q4-loop
```

Después: fase 0.2 en adelante. Lo primero que hay que tener es `cresta.tsv`.

## Fuera de alcance por ahora

- Offload de KV a L2/L3 para QSA (no hay connector).
- Recuantizar la PLE por debajo de FP8.
- Reentrenar el adaptador (solo si G1 lo pide).
- Camino AMD (`vllm/models/qwen4_exp/amd/`).
