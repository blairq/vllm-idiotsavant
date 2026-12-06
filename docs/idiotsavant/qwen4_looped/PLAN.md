# Looped-Qwen4-35B-A3B en sm86: plan de trabajo

El porqué de cada decisión está en [ANALISIS.md](ANALISIS.md). Este archivo es la lista de
trabajo: fases, entregables, puertas de decisión y comandos.

## Objetivo

Servir `Qwen/Qwen4-35B-A3B` con el adaptador `sliderforthewin/Looped-Qwen4-35B-A3B` en
2× RTX 3090 con este fork, con pesos int4, activaciones int8 y KV int8.

La base que se cuantiza es `yanauto/Qwen4-35B-A3B-Heretic` (decidido el 2026-12-06): el
BF16 oficial con su edición aplicada al cargar (0.7, ANALISIS §15.11). La referencia,
las Hessianas y G1 van contra ese BF16 editado.

Criterios de éxito, en orden:

1. **Calidad**: KL(BF16‖servido) sobre posiciones de asistente ≤ 0,03 nats en T=1 como
   tope para seguir. La vara es el 27B, que con la última versión del fork da 0,00134
   (antes 0,0178). NLL servido en T=2 menor que en T=1.
2. **Capacidad**: ≥ 150 mil tokens de contexto total con T=2.
3. **Velocidad**: paso de decode ≤ 2× el piso por bytes (ANALISIS §8.2).
4. **Especulación**: borrador DFlash2 propio, reajustado contra el modelo servido, con
   ≥ 1,3× de tok/s sobre servir sin borrador (fase 5).

## Avance (2026-12-06)

Detalle y números en `PRUEBAS_GPU.md` (Resultados) y en ESTADO ("Cómo vamos").

| Punto | Estado | Qué se hizo |
| --- | --- | --- |
| 0.1 | hecho | Descargas en `~/proyectos/vllm-IdiotSavant/datos` |
| 0.2 | hecho | Referencia corrida (B5) |
| 0.3 | parcial | (a) pospuesta (B4); la referencia coincide con transformers en el modelo chico |
| 0.4, 0.5 | hecho | Cresta y ruteo (B7): G0a rotar todo, G0b fp16 |
| 0.6 | no | — |
| 0.7 | hecho | Base = checkpoint de yanauto (B1) |
| G0c | hecho | T=1: el loop no gana sobre la base (B6) |
| 1.1–1.4 | no | La simulación C2 se quedó sin memoria; se saltó para llegar a servir |
| 2.1, 2.2 | parcial | `cuantizar_q4.py` armó un W4A16 **sin rotar ni A8**, 64 secuencias, `n0` 64 |
| 2.3, 2.4, 2.5 | hecho | Config propio, PLE FP8 copiada (marca `ple_fp8`), error local mediano 0,1625 |
| 3.1 | hecho | Sirve con texto coherente, TP=2 (no TP=1) |
| 3.2 | no | La QSA del fork sigue exigiendo bf16 |
| 3.3 | hecho, distinto | PLE en RAM fijada con UVA (`ple_en_ram`), no en la placa 1: KV de 91 mil a 851 mil tokens |
| 3.4 | parcial | Marlin WNA16 con entrada bf16 (no fp16, no int8) |
| 3.5 | no aplica | T=1 |
| 3.6 | no | Sin KL servida |
| 3.7 | no | Sin perfil por kernel; pp ~6.300 y tg ~141 tok/s de punta a punta |
| Fase 4 | no | Ningún `sk*` enchufado al servir |
| 5.0 | parcial | Borrador bajado; licencia sin aclarar |
| 5.2 | en curso | Destrabada la guarda de método y el runner; falta la primera corrida |
| 5.10 | parcial | MTP BF16 (no int4): tg 182–216 con 1–2 tokens; con 3+ arreglado el GDN de verificación (pasa a Triton), sin medir velocidad |

## Cómo se prueba (vale para todas las fases)

Una sola forma de probar el modelo servido, con dos herramientas:

- `tools/idiotsavant/qwen4_looped/servir_q4.sh MODO` levanta vLLM (`base`, `mtpN`,
  `dflash`): TP=2, un pedido por vez, tabla PLE en RAM, 131.072 tokens de contexto.
- `tools/idiotsavant/qwen4_looped/pruebas_q4.py MODO` lo levanta con ese guion, espera
  a que responda y corre la batería; al terminar lo baja (`--dejar-arriba` lo deja,
  `--ya-arriba` usa uno que ya está).

El avance lo muestra `panel_q4.py`, común a todos los scripts de prueba: en una
terminal, una sola línea que se reescribe (tiempo total, fase, tiempo en la fase contra su
tope, lo último que pasó); fuera de una terminal, solo los resultados. Siempre deja la
tabla entera en un registro (`datos/t/avance_MODO.log`, `datos/t/capas/avance.log`) y
publica la línea en `datos/t/estado_q4.json`, que lee la extensión `avance-q4` del CLI
(línea de estado y el panel `/avance`). Se corre solo, sin `timeout` ni tuberías:

    .venv/bin/python tools/idiotsavant/qwen4_looped/pruebas_q4.py base

Tiempos:

- **Arranque: tope de 5 min.** El script mira `/health`; si vLLM muere al cargar,
  muestra el final del registro; si no respondió en 5 min, lo da por colgado, lo baja y
  avisa. El registro queda en `datos/t/servidor_MODO.log`.
- **Batería: tope de 30 s, contados desde que vLLM respondió.** Lo que no entra se
  corta (el pedido en curso se mide con lo que llegó).

La batería, en ese orden: coherencia (3 preguntas con respuesta conocida), velocidad
(prompt de ~1.500 tokens, prosa y código: pp y tg del stream), consistencia (relee 300
tokens de la prosa con prefill y cuenta los que no son el argmax por más de 0,5 nats:
sin especular da ~2 de 100; un decode o una verificación rotos dan varias veces más) y,
si hay especulación, aceptación por posición. Cada corrida suma una fila a
`datos/t/pruebas.tsv`; los números que van a PRUEBAS_GPU salen de ahí.

Cachés: torch.compile y los grafos de vLLM (`~/.cache/vllm`), los kernels Triton
(`~/.triton/cache`) y el JIT de FlashInfer (`~/.cache/flashinfer`) quedan en el disco
entre arranques; el guion los fija. Con la misma config y el mismo código, el segundo
arranque no recompila; si el código cambió, el registro dice "Source code has changed"
y recompila una vez (~20 s). Cambiar un archivo que entra en el grafo compilado (modelo,
capas) invalida solo esa compilación. Si un día se sirve en contenedor, se montan esos
mismos directorios.

Reglas: una corrida por cambio; no encadenar arranques sin avisar; los kernels se
prueban aparte, con un test corto en la GPU. Nada de suites grandes.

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
Fase 5  borrador DFlash2 ─────────G4, G5───┤
Fase 6  TP=2 (opcional)                    │
Fase 7  publicar                           ┘
```

| Puerta | Qué se mide | Decide |
| --- | --- | --- |
| **G0a** | Cresta (máx/rms) de cada entrada de subcapa, con y sin Hadamard | ≤ ~4 sin rotar: esa familia va sin rotación de entrada. Si no, con rotación |
| **G0b** | Máximo absoluto del residuo y de los intermedios | < ~3·10⁴: modelo en fp16. Si no, residuo en BF16/fp32 dentro de los kernels de la HC |
| **G0c** | NLL en BF16 con T=1, 2 y 3 sobre las ventanas apartadas (0.3b) | Ganancia de al menos la mitad de la publicada (0,0075 nats) y mayor que la dispersión entre ventanas: el loop sigue en el plan. Si no, se sirve T=1 y no se escriben `sk48` ni `sk49`. Un tercero midió ~0 (ANALISIS §15.11) |
| **G1** | NLL y KL en T=1, 2, 3 con W4A8 simulado | KL(T=1) ≤ 0,03 para seguir (tope; la vara es el 27B, 0,00134). Loop: si retiene ≥ 50 % de la ganancia BF16 se sirve con loop y se elige T; si no, T=1 y se evalúa reentrenar el adaptador |
| **G-HC** | KL extra al cuantizar la HC | ≤ 0,003 nats: se cuantiza. Si no, queda en BF16 |
| **G2** | Servido contra simulación | KL servida dentro de +10 % de la simulada y mismo texto greedy en la batería |
| **G3** | Cada kernel nuevo, en este orden: contratos `PTX-FP` y `SASS-FP` (`ptx_sin_fp.py`), registros y derrame (`ptx_recursos.py`), emulación entera | Sin punto flotante fuera del contrato, sin derrame y bit a bit igual; recién después se mide velocidad |
| **G4** | Taps del borrador: acierto por posición del borrador BF16 sobre la referencia BF16, con cada candidato de tap | Un candidato da un largo aceptado ≥ ~3: ese es el tap. Ninguno: falta la definición; se sigue con MTP hasta tenerla |
| **G5** | Servido: tok/s con borrador contra sin borrador, mismo T, y que el texto greedy no cambie | ≥ 1,3×: queda. Si no: bloque más corto; si tampoco, sin especulación |

## Fase 0 — Referencia y mediciones

Todo en torch, capa por capa, una placa. Sin vLLM.

- [x] **0.1 Descargas** (~100 GB). Ver "Primer día".
- [x] **0.2 `tools/idiotsavant/qwen4_looped/referencia.py`** (escrita; falta correrla
  con los pesos): pasada BF16 capa por capa
  (misma mecánica que `calibrar` de `reproducir/idiotsavant.py`: una capa en GPU, estados
  en disco). Oráculo: `modeling_qwen4_moe.py` de transformers. Incluye PLE (capa 1, tabla
  FP8 en la placa 1 o por mmap) y el loop (`HCWorkspaceEntry` y mezcladores, cuenta del
  plugin en fp32).
- [ ] **0.3 Validar la referencia**: (a) continuación greedy de una secuencia corta igual a
  la de transformers con el modelo entero descargado a disco (`referencia.py --greedy`;
  el oráculo se arma con `from_pretrained(dtype=...)`, no con `.to(bfloat16)`, y con la
  misma tabla PLE que la referencia); (b) NLL(T=2) < NLL(T=1) sobre texto apartado, del
  orden publicado (0,162 → 0,155), con `loop.py --ref`. (b) también valida el supuesto
  `1 + w` de las normas del sidecar (ANALISIS §15.6).
- [x] **0.4 `medir_cresta.py`** → `cresta.tsv`. Por capa y por familia: entrada de
  `in_proj_qkvz`, de `qkv_proj`, del MoE, de `out_proj`, de `o_proj`, de `down_proj` (por
  experto), `xn` (entrada de la HC), entrada de `up`, entrada del indexer. Columnas: cresta
  p50/p99/máx sin rotar y con Hadamard, curtosis, máximo absoluto.
- [x] **0.5 Conteo de ruteo**: tokens por experto y por capa (dimensiona el encogimiento
  de las Hessianas) y expertos distintos por capa con 1, 2, 4, 8 y 9 filas consecutivas
  (es el D de ANALISIS §12.7: dimensiona el costo de verificar un bloque o un árbol de
  borradores).
- [ ] **0.6 Empates del indexador** (ANALISIS §15.9): con ventanas de 4096, contar por
  consulta cuántos grupos tienen puntaje positivo y cuántas listas se completan con
  grupos empatados en cero. Si pasa, el fork tiene que desempatar como la referencia
  (gana el índice menor) antes de medir G2. `referencia.py` lo informa al final de la
  corrida: consultas que eligen entre más grupos que el presupuesto y cuántas empatan
  en el corte.

- [x] **0.7 Base editada (ANALISIS §15.11)**. La base es la de yanauto. Con su
  archivo de edición: (a) `edicion.py <archivo> --oficial /datos/q4-bf16 --editado
  <dir> --capas 8` con el índice y los shards de esa capa del checkpoint publicado: lo
  rehecho tiene que dar sus mismos bytes; (b) `referencia.py --edicion <archivo> --ref
  ref.npz`: KL(original ‖ editada) sobre las ventanas apartadas; (c) 0.3b con
  `--edicion`: si el loop gana algo sobre la base editada. La receta, las Hessianas y G1 se rehacen contra el BF16 editado; contra
  el original, lo servido no baja del KL de la edición.

Calibración: el mismo tráfico agéntico del 27B (256 × 4096), vuelto a encuadrar con la
plantilla de Qwen4, y 16 secuencias apartadas para evaluar:
`tools/idiotsavant/qwen4_looped/calibracion_q4.py`. El vocabulario es el del 27B, así que
sus ids sirven para una primera pasada (`--desde-npy`), pero la plantilla es otra
(ANALISIS §3). Antes de calibrar en serio: tokenizar las mismas conversaciones con
`tokenizer-compat/` y con el tokenizer oficial (`--remoto`) y comparar los ids.

**Salida: G0.** Se anota el resultado en este archivo.

## Fase 1 — Simulación W4A8 en torch

- [ ] **1.1 `simular_w4a8.py`** sobre la referencia: pesos con `gptq()` de
  `idiotsavant.py`, activaciones con int8 por token simulado en los mismos puntos donde lo
  harán los kernels, KV int8 por token-cabeza simulada, rotaciones según G0. La atención
  de la QSA va con el softmax **entero** emulado (el de `sk44_qsa_decode`, 4.3): se mide
  su error contra la atención en float antes de escribir el kernel.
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
- [ ] **2.2 Formato**: compressed-tensors pack-quantized como el 27B. Expertos de a uno
  (9 tensores por experto), con los nombres que espera `CompressedTensorsWNA16MoEMethod`
  (Marlin con `VLLM_MARLIN_INPUT_DTYPE=int8`); el método `W4A8Int8MoE` es solo de CPU
  (ANALISIS §15.3). `cuant.tensores_expertos` ya los escribe así.
- [x] **2.3 `config.json`** propio: `model_type: qwen4_exp`, arquitectura registrada en
  este árbol, y bloque de rotación nuevo (`modo: entrada`, semilla, `had_entrada`,
  `bloque_down: 512`) leído por `vllm/idiotsavant/opciones.py`.
- [x] **2.4** PLE: copiar los trozos FP8 oficiales. Embedding, visión, HC: BF16. El
  cuantizador ya los copia, pero el cargador del fork solo toma la PLE FP8 con
  `Fp8Config`: hay que cambiarlo (ANALISIS §15.8).
- [x] **2.5 `error_local`** por capa y por experto, como en el 27B.

## Fase 3 — Servir sin kernels nuevos

Primero correcto, después rápido. TP=1, activaciones fp16 o BF16 según G0b, KV sin
cuantizar, HC en BF16, kernels Triton de upstream.

- [x] **3.1** Cargar el checkpoint en `Qwen4ExpForConditionalGeneration` (T=1). Resolver
  nombres de pesos y config, y con qué tokenizer se sirve (ANALISIS §3): el oficial pide
  `trust_remote_code`; `tokenizer-compat/` es jinja.
- [ ] **3.2** dtype: si G0b da fp16, levantar las exigencias de BF16 de `qsa.py` e
  `indexer_qsa.py` y probar los kernels Triton de QSA en fp16.
- [x] **3.3** PLE en la placa 1: mover `Qwen4ExpNGramEmbedding` y hacer la búsqueda fuera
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
- **El PTX y el SASS se auditan antes que nada.** Cada fuente lleva sus contratos
  `// PTX-FP nombre: 0` y `// SASS-FP nombre: 0` (o el máximo por clase si es de
  frontera) y `ptx_sin_fp.py --estricto` tiene que pasar. Sin `/` ni `%` por un valor que
  no sea literal: `ptxas` los resuelve en punto flotante aunque el PTX se vea entero. Si
  aparece una instrucción flotante que no estaba pactada, se arregla el fuente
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
  `sk18h_escribir2` + `prep2` fundidos (dim 256); `sk44_qsa_decode` (lista de ≤ 2051
  índices por token, 8 Q por KV; un bloque de la grilla por token y cabeza KV); prefill
  decuantizando las páginas que toca; levantar la restricción de KV en `qsa.py`; subir
  `FORMATO` en `kv_formato.py`. Una KV por pasada. El bloque de KV lleva la V por token
  (`K | V | escalas`, ANALISIS §11.4), no traspuesta como en PN131: el kernel de escritura
  y el de decuantizar para el prefill son propios.
  **`sk44_qsa_decode` es entero de punta a punta** (decidido): `// PTX-FP
  sk44_qsa_decode: 0` y `// SASS-FP sk44_qsa_decode: 0`. Softmax entero como `sk18h_batch2`, `P·V` con `mma` entera y
  recíproco entero; nada del softmax fp32 de SK-30 ni del recíproco en double de
  `sk18h_salida` (ANALISIS §11.4). Primero la emulación entera y su error contra la
  atención en float (entra en 1.1); después el fuente.
- [ ] **4.4 GDN**: kernels propios para 16 cabezas K y 32 V (no se tocan los del 27B),
  ya con `pn122_cinta` y la parte de norma + Hadamard de SK-25 dentro; PN155. Fuente
  escrito (`sk50_gdn_decode`, `sk50b_gdn_q8`). Falta: probarlo en la placa, el
  materializador de la cinta nueva, levantar la guarda `H <= 8` de `gdn_cinta.py`,
  el enganche con compuerta sigmoide y fijar el estado en fp16 (ANALISIS §15.7).
- [ ] **4.5 Indexer int8** (clave comprimida), solo si 1.3 dio solapamiento suficiente.
- [ ] **4.6 lm_head int4** (PN139): es Marlin y no depende de la forma; comprobar que el
  enganche toma el `lm_head` de `qwen4_exp` con N=248320, K=2048 (ANALISIS §15.1).
- [ ] **4.7 Loop**: entrada y mezcladores como un kernel cada uno; portarlos a
  `vllm/idiotsavant/` (mirar antes la licencia del plugin).
- [ ] **4.8 Grafo CUDA** completo para el decode uniforme con loop.

**Salida: G3** por kernel y `informe_kernels` del modelo nuevo.

## Fase 5 — Borrador DFlash2

Dos metas, en este orden:

1. **Hacer andar** el ejemplo `RadixArk/Qwen4-35B-A3B-Dflash2` sobre nuestro target en este
   fork.
2. **Armar el nuestro**: reajustado contra el modelo servido (W4A8, con loop), cuantizado
   y con sus kernels.

Datos del ejemplo, lo que el fork ya trae y las cuentas: ANALISIS §12. Lo que cambia contra
el 27B: no hay base rotada que convertir (PN149 apagado), el borrador es causal y de bloque
8, y cada fila que se verifica le suma expertos al MoE.

5.1 a–c solo necesitan la referencia de la fase 0. El resto empieza cuando la fase 3 sirve
el modelo (G2).

- [ ] **5.0 Ejemplo y licencia.** Bajar el borrador (0,79 GB, ver "Primer día"). Su ficha
  no declara licencia: aclararla antes de la fase 7. Decide si se publica el borrador
  reajustado o solo la receta para armarlo.
- [ ] **5.1 Taps del target → G4.** Es lo único que no se sabe (ANALISIS §12.3).
    - a. `tools/idiotsavant/qwen4_looped/borrador_ref.py`: el borrador en torch puro (5
      capas causales con ventana, conv agrupada, selector), con el embedding y el lm_head
      del target en BF16.
    - b. Con la referencia de 0.2, sacar los candidatos de 2048 para las salidas de las
      capas 19, 23, 27, 31 y 35 (y las de índice ±1, por si la convención es otra):
      promedio de los 4 streams, cada stream, `entrada` de la subcapa siguiente, salida del
      bloque MoE, mezclador final sobre ese estado.
    - c. Con cada candidato, acierto por posición del borrador contra el siguiente token
      del target: bloques de 8 con el prefijo real, sobre las 16 secuencias apartadas. El
      tap correcto da un largo aceptado del orden de la ficha (3 a 5); uno equivocado, ~1.
    - d. Si RadixArk publica su SGLang (`radixark/sglang-day0-qwen4`, commit `e5465283`),
      leer el tap ahí y dejar b–c como confirmación.
    - e. Implementarlo en `vllm/models/qwen4_exp/nvidia/model.py` con la interfaz EAGLE3
      (`set_aux_hidden_state_layers`; el runner pide 20, 24, 28, 32 y 36, que son
      `target_layer_ids + 1`) y devolver `(oculto, taps)`. Sin materializar el residuo de
      más: la suma de la HC queda pendiente entre capas.
    - f. Lo mismo en el recorrido de capas del plugin del loop: para 20, 24 y 28 se toma la
      **última pasada** del core.
- [ ] **5.2 Cargar el ejemplo.** `--speculative-config` con `method: dflash`, el borrador
  como modelo, `num_speculative_tokens: 7` (bloque 8) y `rejection_sample_method: block`,
  que es como lo evaluó la ficha. Resolver lo que falle al cargar: nombres de pesos,
  config en formato SGLang, embedding y lm_head compartidos con las clases `Qwen4Exp*`,
  `mask_token_id` 248077, capas causales. `draft_residual_scale` (PN144) según G0b.
- [ ] **5.3 Primer número, T=1.** Borrador BF16, su KV sin cuantizar, atención Triton,
  cadena de 8 sin árbol. Aceptados por paso y tok/s con y sin borrador en el banco de
  pedidos de agente, con totales y no medianas (DECISIONES A4). Referencia: 3,9 en código
  según la ficha, con otro target. Guardar la aceptación **por posición**.
- [ ] **5.4 Con loop.** Lo mismo con el T que eligió G1. Anotar cuánto baja la aceptación
  contra T=1.
- [ ] **5.5 Elegir el ancho.** Con D por cantidad de filas (0.5) y la aceptación por
  posición (5.3, 5.4): el bloque que maximiza tokens aceptados por byte leído (ANALISIS
  §12.7). Puede ser menor que 8.
- [ ] **5.6 Armar el nuestro**: `dflash2_q4.sh`, hijo del `dflash2.sh` del 27B, con su
  misma receta (DECISIONES E). No hay paso de plegar la rotación.
  1. Cuantizar la base: RTN W4A16 grupo 128 en las 7 lineales de cada capa y en `fc`.
  2. Captura contra el modelo **servido** (W4A8, T elegido, ancho elegido): salida de
     `fc` y top-16 del target por posición. Instancia aislada y tope de disco.
  3. Entrenar: LoRA r=64 en las 7 lineales, 1 época, lr 1e-4, lote 32, pérdida 0,9 TV +
     0,1 CE contra el top-16, AUF. Conv, `fc` y selector congelados.
  4. Fundir el LoRA y cuantizar otra vez (RTN W4A16 grupo 128).
  5. A/B servido, 3 réplicas: aceptados por paso y tok/s antes y después.
    - Solo si con loop la aceptación queda lejos de la de T=1 después del paso 5: destrabar
      `fc`. Pide capturar los 5 taps (20 KB por token en vez de 4).
- [ ] **5.7 KV del borrador en int8** (`int8_per_token_head`, 2,64 KB por token). Si
  falta memoria, anillo propio de 2048 tokens.
- [ ] **5.8 Árbol**, después de que la cadena pague (G5). `tree_drafting` del fork más lo
  que Qwen4 agrega:
    - PLE: los ids de 3-grama de un nodo salen de su camino de ancestros, no de su
      posición en el lote.
    - GDN: estado por rama y cinta, con los kernels propios de 4.4.
    - QSA: máscara de ancestros sobre la lista de índices. Cómo entra un bloque sin
      confirmar en la clave comprimida del indexer (una cada 4 tokens) está por leer en
      `indexer_qsa.py`.
    - Compactar después de aceptar, una vez por pasada: KV de QSA, caché del indexer y
      estado GDN.
    - Volver a elegir el tamaño del árbol como en 5.5.
- [ ] **5.9 Kernels del borrador** (ANALISIS §12.8), con las reglas de la fase 4:
  `sk45_borrador_attn` entero con contrato 0, `sk46_borrador_ctx`, conv agrupada propia.
  Después de los kernels del target y solo si el perfil lo pide.
- [ ] **5.10 MTP como línea base.** `Qwen4ExpMTP` en int4 con el T elegido: aceptación y
  tok/s. Si DFlash2 gana se saca, como en el 27B, y libera los ~0,4 GiB que ocupa el
  borrador.
- [ ] **5.11 Extras del 27B**, medidos de a uno: vocabulario recortado
  (`draft_vocab_size`, PN159), corrector DCOCO (`dcoco`, PN178, pide entrenar la cabeza),
  pegamento del borrador en grafo CUDA (PN150).

**Salida: G4 y G5.** Aceptados por paso y tok/s del borrador de ejemplo y del nuestro, con
T=1 y con loop.

## Fase 6 — TP=2 (opcional)

Solo si la fase 4 queda lejos del objetivo y el perfil dice que son bytes y no
lanzamientos. Trabajo: restricción de TP del plugin, SK-24 para 80–144 all-reduce por paso,
HC replicada (cuantizarla pasa a ser casi obligatorio).

## Fase 7 — Publicar

Repo en HF con `reproducir/`, ficha con las mediciones, imagen del fork, entradas en
`docs/idiotsavant/INVENTARIO.md`, `CAMBIOS_SM86.md` y `variables.tsv`.

El borrador reajustado va en su propio repo, como el `_dflash2` del 27B, si la licencia
del ejemplo lo permite (5.0). Si no, se publica `dflash2_q4.sh` y quien lo quiera lo arma.

## Sin GPU: lo que se puede programar ya

Trabajo que se puede escribir y verificar en CPU, antes de tener el modelo en la placa:

- [x] Auditor de PTX y SASS y su test: `tools/idiotsavant/ptx_sin_fp.py`,
  `tests/idiotsavant/test_ptx_sin_fp.py`.
- [x] Calibración de Qwen4 con secuencias apartadas: `calibracion_q4.py`, probada con
  el tokenizer `tokenizer-compat/` real sobre conversaciones sintéticas.
- [x] Referencia torch capa por capa con loop (0.2): `referencia.py` y `loop.py`,
  verificadas contra el modelo de transformers en un config chico con pesos al azar, y
  el loop contra la cuenta escrita aparte en numpy y el sidecar real de T=3.
- [x] `medir_cresta.py` (0.4), `ruteo.py` (0.5) y `taps.py` (5.1b), probados sobre ese
  config chico contra ganchos puestos en el modelo entero.
- [x] Biblioteca de cuantización (`cuant.py`): GPTQ, Hessianas por experto, rotaciones,
  int8 simulado, escalas de Marlin, empaquetado del checkpoint. Probada con sintéticos.
- [x] Simulador W4A8 (1.1) y `cuantizar_q4.py` (2.1) sobre la referencia y `cuant.py`,
  probados sobre el modelo chico. Falta en el fork: leer el bloque de rotación nuevo en
  `opciones.py` y cargar la PLE FP8 de un checkpoint compressed-tensors (ANALISIS §15.8).
- [x] Modelo chico fijo y único para los tests (`tests/idiotsavant/datos/q4_chico`,
  `modelo_chico.py`), con las salidas de transformers guardadas (ANALISIS §15.9).
- [x] Ediciones publicadas de los pesos (`edicion.py`, `--edicion` en las herramientas):
  los dos formatos, probados sobre el modelo chico con ediciones sintéticas y leídos
  los dos archivos reales. Con los pesos: 0.7.
- [x] `sk44_qsa_decode`: emulación entera (`sk44_emu.py`), fuente con contrato 0 en PTX
  y SASS, y el fuente corrido en CPU con un emulador de warp (`test_sk44_emu.py`). En la
  placa falta todo: `test_sk44.py` (bit a bit contra la emulación, 50 lanzamientos
  repetidos para buscar carreras) y el tiempo.
- [ ] Emulación entera del resto de los kernels nuevos (la especificación bit a bit
  contra la que se prueba el PTX en la placa).
- [x] `borrador_ref.py` (5.1a): el borrador DFlash2 en torch puro; carga estricta el
  checkpoint de ejemplo (81 de 81 tensores). `evaluar_taps.py` (5.1c) listo para los
  volcados de `taps.py`; la aceptación se mide en la placa.
- [x] Interfaz de taps en `vllm/models/qwen4_exp/` (5.1e) con los candidatos de tap detrás
  de la clave `tap_hc` del config del borrador, probada sobre el config chico contra
  transformers. Cuál es el correcto lo decide G4 en la placa.
- [x] Modelo del fork contra transformers en CPU, con los kernels sustituidos por torch
  (`test_q4_vllm_vs_hf.py`): carga de pesos y recorrido de capas.
- [x] Kernels de la HC (`sk40`, `sk40b`, `sk41`, `sk42`): fuente, emulación y tests. En
  la placa: `test_sk40.py`, `test_sk41.py`, `test_sk42.py` y los tiempos.
- [x] Kernels de la GDN (`sk50_gdn_decode`, `sk50b_gdn_q8`): fuente, emulación y tests,
  con el fuente corrido en CPU contra la emulación. En la placa: `test_sk50.py` (lo
  primero, que lance) y los tiempos.
- [x] Kernels del MoE (`sk43_router`, `sk23m`): fuente, emulación y tests. En la placa:
  `test_sk43.py`, `test_sk23m.py`, los tiempos, y habilitar la fusión del experto
  compartido en CUDA (ANALISIS §15.5).
- [x] `borrador_config.py`: qué claves del `config.json` del ejemplo (formato SGLang)
  lee `qwen3_dflash2` y cuáles le faltan (5.2). Para el ejemplo no falta ninguna.
- [ ] Fuentes `.cu` de los kernels nuevos: acá se compilan a PTX, se auditan y se miran
  registros y derrame con `ptxas`. Correrlos y medirlos, solo en la placa.

## Primer día en la PC

El orden de las pruebas en la placa, con sus comandos, está en `PRUEBAS_GPU.md`; el
estado del trabajo y las reglas, en `ESTADO.md`.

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

Auditoría del PTX y del SASS de los kernels actuales (dentro de la imagen del fork, sin
GPU; necesita `nvcc`, `ptxas` y `cuobjdump` en el PATH):

```bash
python3 tools/idiotsavant/ptx_sin_fp.py
```

Descargas (cambiar `/datos` por la ruta de trabajo). BF16 sin los 10 archivos que son solo
PLE:

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir /datos/q4-bf16 \
  $(for i in $(seq 11 33); do printf "model-%05d-of-00033.safetensors " $i; done) \
  "*.json" "tokenizer-compat/*"
```

Con `hf` 2.6 no sirve `--exclude` con dos patrones: el segundo se toma como nombre de
archivo, la exclusión se ignora y baja solo ese archivo (el shard 10, que es de PLE).
Por eso se nombran los shards 11 a 33: el 1 al 10 son solo PLE y el 11 es mixto.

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

Borrador DFlash2 de ejemplo (0,79 GB):

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /datos/q4-dflash2
```

La edición de la base (yanauto, 0,67 MB):

```bash
hf download yanauto/Qwen4-35B-A3B-Heretic edit_basis.safetensors \
  --local-dir /datos/q4-ediciones/yanauto
```

Para comprobar que lo rehecho es su checkpoint (0.7a) alcanzan el índice y dos shards
(5 GB): el 33 trae la salida de atención de la capa 8 y el 15 sus expertos.

```bash
hf download yanauto/Qwen4-35B-A3B-Heretic model.safetensors.index.json config.json \
  model-00015-of-00033.safetensors model-00033-of-00033.safetensors \
  --local-dir /datos/q4-heretic
```

Después: fase 0.2 en adelante. Lo primero que hay que tener es `cresta.tsv`.

## Fuera de alcance por ahora

- Offload de KV a L2/L3 para QSA (no hay connector).
- Recuantizar la PLE por debajo de FP8.
- Reentrenar el adaptador (solo si G1 lo pide).
- Camino AMD (`vllm/models/qwen4_exp/amd/`).
