# Pruebas en la máquina con GPU (borrador)

Orden de trabajo para la PC de 2× RTX 3090 y 300 GB de disco. Es un borrador para
ajustar: nada de lo que sigue corrió en una placa ni con los pesos reales. Va de lo más
barato a lo más caro, y primero lo que decide el resto. Las puertas (G0a, G1, …) son
las de `PLAN.md`; las descargas, las de su sección "Primer día en la PC". El estado
general y las reglas están en `ESTADO.md`.

No hay tiempos: ninguno está medido. Cada bloque anota el suyo al correr, junto al
resultado.

Convenciones: `/datos` es el disco de trabajo, `python` es el del entorno del fork (con
torch CUDA y un transformers que traiga `qwen4_moe`), y

```bash
Q=tools/idiotsavant/qwen4_looped
M="--modelo /datos/q4-bf16 --ple /datos/q4-fp8"
ED=/datos/q4-ediciones/yanauto/edit_basis.safetensors
```

**La base es `yanauto/Qwen4-35B-A3B-Heretic`**: el BF16 oficial más `--edicion $ED`. Lo
que no lleva `--edicion` corre sobre el Qwen4 original, a propósito.

## Presupuesto de KL

Son tres números distintos y no se mezclan:

| KL | Contra qué | Meta | Dónde se mide |
| --- | --- | --- | --- |
| Cuantización | BF16 de la base (el editado) | tope G1: ≤ 0,03 en T=1. Vara orientativa: el 27B, 0,00134 con la última versión del fork (no está anotado cómo se midió) | Bloque C |
| Edición de la base | Qwen4 original en BF16 | no hay meta: es el precio de la base. yanauto declara 0,068 de media sobre WikiText | B5 |
| Total servido | Qwen4 original en BF16 | lo domina la edición: ~0,07 si la cuantización queda en el orden del 27B | B5 + C |

Los topes G1 (0,03) y G-HC (0,003 extra) se pusieron cuando el número del 27B era
0,0178. Con 0,00134 quedan flojos: el de la HC sola es más del doble de todo el KL del
27B. Se vuelven a fijar con la curva del bloque C, que dice cuánto KL cuesta cada cosa
que se cuantiza (HC, KV, indexador, router).

## A. Sin el modelo (primera hora)

- [x] **A1. Rama y suites de CPU.** Todo tiene que pasar igual que acá.

  ```bash
  python -m pytest -q --noconftest -p no:cacheprovider tests/idiotsavant/test_q4_*.py \
    tests/idiotsavant/test_sk*_emu.py
  ```

- [x] **A2. El modelo chico en la placa.** La referencia en CPU y en CUDA sobre el modelo
  fijo del repo; la segunda con `--ref` de la primera. Pasa si en fp32 el KL es ~0 y la
  coincidencia 1,0. Repetir con `--dtype bf16` y `fp16` y anotar el KL: es el piso de
  cada dtype.

  ```bash
  D=tests/idiotsavant/datos/q4_chico
  python $Q/referencia.py --modelo $D --ventanas $D/ventanas.npy --dtype fp32 \
    --dispositivo cpu --trabajo /datos/t/chico_cpu --salida /datos/t/chico.npz
  python $Q/referencia.py --modelo $D --ventanas $D/ventanas.npy --dtype fp32 \
    --dispositivo cuda --trabajo /datos/t/chico_gpu --ref /datos/t/chico.npz
  ```

- [x] **A3. Auditoría de los kernels** (sin GPU, con `nvcc`, `ptxas` y `cuobjdump`):
  contratos `PTX-FP` y `SASS-FP`, registros y derrame.

  ```bash
  python tools/idiotsavant/ptx_sin_fp.py
  python tools/idiotsavant/ptx_recursos.py
  ```

- [x] **A4. Los kernels en la placa, bit a bit contra su emulación.** Primero
  `test_sk50.py`: `sk50_gdn_decode` nunca se lanzó (544 hilos por bloque, 96 registros).
  Después el resto. Es la primera mitad de G3; los tiempos van después de D.

  ```bash
  python -m pytest -q --noconftest -p no:cacheprovider tests/idiotsavant/test_sk50.py
  python -m pytest -q --noconftest -p no:cacheprovider tests/idiotsavant/test_sk40.py \
    tests/idiotsavant/test_sk41.py tests/idiotsavant/test_sk42.py \
    tests/idiotsavant/test_sk43.py tests/idiotsavant/test_sk23m.py \
    tests/idiotsavant/test_sk44.py
  ```

## B. Fase 0 con los pesos (decide casi todo)

Antes: descargas del "Primer día" (~100 GB, con la edición de yanauto y dos shards de
su checkpoint) y `calibracion_q4.py` (256 × 4096 de calibración, `calib.npy`, y 16
apartadas, `eval.npy`).

- [x] **B1. La base se rehace bien.** Qué trae la edición, y lo rehecho contra los dos
  shards bajados: tiene que decir 0 tensores con diferencias. Si no, se anota cuántos
  elementos y cuánto difieren, y la base pasa a ser su checkpoint: un directorio con
  sus 17 shards tocados (~55 GB) y enlaces a los del oficial, usado como `--modelo` sin
  `--edicion`.

  ```bash
  python $Q/edicion.py $ED --oficial /datos/q4-bf16 --editado /datos/q4-heretic --capas 8
  ```

- [x] **B2. Ensayo.** Valida checkpoint, tabla PLE, calibración, adaptador, cuentas y
  una capa de cada tipo de punta a punta, sin escribir. Si falla acá, no se sigue.

  ```bash
  python $Q/cuantizar_q4.py ensayo $M --edicion $ED --calib calib.npy \
    --trabajo /datos/q4w --salida /datos/q4-w4
  ```

- [x] **B3. Tokenizer.** Las mismas conversaciones con `tokenizer-compat/` y con el
  oficial (`--remoto`): mismos ids. Si no, se sirve con el oficial.
- [ ] **B4 (pospuesta). La referencia es transformers (0.3a)**, sobre el Qwen4 original: continuación
  greedy corta de transformers con el modelo entero descargado a disco, y
  `referencia.py --greedy P` sobre esa ventana: todos los tokens iguales.
- [x] **B5. Las dos referencias, T=1.** La del original (`ref.npz`) y la de la base
  (`ref_ed.npz`), que con `--ref` de la primera da el KL de la edición. Cada una
  informa los empates del indexador (0.6): cuántas consultas eligen entre más grupos
  que el presupuesto y cuántas empatan en el corte.

  ```bash
  python $Q/referencia.py $M --ventanas eval.npy --trabajo /datos/t/ref \
    --salida /datos/t/ref.npz
  python $Q/referencia.py $M --edicion $ED --ventanas eval.npy \
    --trabajo /datos/t/ref_ed --ref /datos/t/ref.npz --salida /datos/t/ref_ed.npz
  ```

- [x] **B6. G0c: ¿el loop gana algo?** T=2 y T=3 sobre la base (cada T con su sidecar:
  `default_t2`, `default_t3`). Un tercero midió ~0 sobre el original (ANALISIS §15.11).
  Si la ganancia no llega a la mitad de la publicada (0,0075 nats), todo lo que sigue
  va con T=1 y los bloques marcados "loop" se saltean. La misma corrida sin `--edicion`
  y con `--ref /datos/t/ref.npz` dice si la ganancia publicada aparece sobre el
  original: si tampoco, puede ser nuestra cuenta del loop (supuesto `1 + w`, ANALISIS
  §15.6) y hay que mirarla antes de descartarlo.

  ```bash
  python $Q/loop.py $M --edicion $ED --ventanas eval.npy \
    --adaptador /datos/q4-loop/mlx/default_t2 --trabajo /datos/t/t2 \
    --ref /datos/t/ref_ed.npz
  ```

- [x] **B7. G0a y G0b: cresta y máximos** (`medir_cresta.py` → `cresta.tsv`), y el
  conteo de ruteo (`ruteo.py` → `ruteo.tsv`), los dos con `--edicion $ED`. Decide qué
  familias se rotan y si el residuo entra en fp16.

**Al terminar B se sabe:** que la base es la publicada, cuánto cuesta en KL, si hay
loop, qué se rota, si va fp16 y cuánto empata el indexador.

## C. Fase 1: simulación W4A8 (fija la receta)

Todo con `--edicion $ED` y `--ref /datos/t/ref_ed.npz`. Cada corrida suma un
interruptor, para ver cuánto KL cuesta cada cosa:

| Corrida | Interruptores | Mide |
| --- | --- | --- |
| C1 | `--pesos w4 --sin-a8 --kv fp`, barriendo `--n0` | pesos int4 solos; elige `n0` |
| C2 | + activaciones int8 (sin `--sin-a8`) | W4A8 |
| C3 | + `--kv int8`, después `--kv sk44` | KV int8 y el softmax entero |
| C4 | `--indexer int8`, `--router int8` | de a uno: solapamiento del top-k, ruteo |
| C5 | `--hc int8`, `--hc w4a8`, `--escala-hc estatica` | G-HC |
| C6 | `--sin-rotar <familia>` por cada familia que G0a dejó en duda | si la rotación paga |
| C7 (loop) | C2 con `--adaptador` y T=2, 3; `--core-fp16`; `--hess-pasadas todas` | si la ganancia sobrevive |

```bash
python $Q/simular_w4a8.py $M --edicion $ED --calib calib.npy --ventanas eval.npy \
  --trabajo /datos/sim/c1 --ref /datos/t/ref_ed.npz --n0 64 --pesos w4 --sin-a8 \
  --kv fp --tabla c1.tsv
```

**Salida: G1 y G-HC**, y la tabla de KL por interruptor. Acá se fijan los topes de KL.

## D. Fase 2 y 3: cuantizar y servir

- [ ] **D1. Cuantizar** (hecho un primer W4A16 sin rotar, ver Resultados) con la receta de C y `--edicion $ED`: `calibrar` en una placa y
  `cuantizar` en la otra, a la par; `estado` para mirar. Deja el checkpoint en
  `/datos/q4-w4`, con la edición ya puesta en los pesos.
- [ ] **D2. Cambios del fork para servirlo** (hecha la carga de la PLE FP8) (se escriben con la receta ya fija; hoy
  faltan): leer el bloque de rotación nuevo en `opciones.py`, cargar la PLE FP8 de un
  checkpoint compressed-tensors, registrar el modelo, materializador de la cinta de la
  GDN y su guarda `H <= 8`, compuerta sigmoide, estado de la GDN en fp16, fusión del
  experto compartido en CUDA y el desempate del indexador igual al de la referencia.
- [ ] **D3. G2: servido contra simulado.** KL servida dentro de +10 % de la simulada y
  el mismo texto greedy en la batería.

## E. Fase 4 y 5: velocidad

- [ ] **E1. Tiempos de cada kernel** (segunda mitad de G3) y tok/s de punta a punta.
- [ ] **E2. El rival en la misma placa**: Mix-33G con llama.cpp (pide login en
  Hugging Face), mismo prompt y contexto: tok/s y memoria.
- [ ] **E3. Borrador DFlash2**: `taps.py` + `evaluar_taps.py` (G4), y servido con y sin
  borrador (G5). El MTP y el borrador de ejemplo se entrenaron sobre el original: la
  aceptación se mide sobre la base.

## Disco (*estimado*)

| Qué | GB |
| --- | --- |
| BF16 oficial sin los shards de la tabla PLE | ~73 |
| Tabla PLE FP8 | ~20 |
| Dos shards del checkpoint de yanauto, para B1 | 5 |
| Estados de la calibración (256 × 4096, uno o dos a la vez) | 17 cada uno |
| Hessianas (se borran al cuantizar cada capa) | ~2,4 por capa |
| Checkpoint W4 de salida | ~40 |

## Resultados

Se anotan acá a medida que salen: bloque, fecha, número medido, tiempo y decisión.

### Bloque A — 2026-12-06

Máquina: 2× RTX 3090. Entorno: `.venv` del repo con Python 3.12, torch 2.13.0+cu130,
transformers 5.26.0 y el fork editable (vllm 0.29.1.dev98, precompilado); `nvcc`,
`ptxas` y `cuobjdump` de CUDA 12.8. `/datos` es `~/proyectos/vllm-IdiotSavant/datos`.

| Prueba | Resultado | Tiempo | Decisión |
| --- | --- | --- | --- |
| A1 | 306 pasan, **1 falla**, 7 saltados | 80 s | ver abajo; se sigue |
| A2 fp32 | CUDA contra CPU: KL 0,00001, coincidencia 1,0000 | 2,7 s CPU, 3,7 s CUDA | pasa |
| A2 bf16 | piso: KL 0,00197, coincidencia 0,8547 | 3,8 s | anotado |
| A2 fp16 | piso: KL 0,00017, coincidencia 0,9744 | 4,0 s | anotado |
| A3 | `ptx_sin_fp` y `ptx_recursos` salen con 0; los 9 contratos dan `ptx ok, sass ok`; derrame 0 en todos | 17 s y 11 s | pasa |
| A4 `test_sk50.py` | 8 de 8 en su primer lanzamiento (`sk50` y `sk50b`) | 10,7 s | pasa |
| A4 resto | 50 de 50 (`sk40`, `sk40b`, `sk41`, `sk42`, `sk43`, `sk23m`, `sk44`) | 10,0 s | pasa |

**A1, el fallo**: `test_q4_referencia.py::test_las_salidas_guardadas_son_las_de_transformers`
da `assert 0.00014007091522216797 <= 0.0001`. Los pesos del modelo chico están bien
(`modelo_chico.py --salidas`: "sumas: bien", diferencia máxima 1,386e-04). La diferencia
contra las salidas guardadas crece con la capa: 2,2e-6 en la 0, 4,5e-5 en la 2, 9,8e-5 en
la 4, 1,40e-4 en la 6 y 1,54e-4 en la 7, sobre valores de hasta 9,12 (~1,7e-5 relativo).
Da casi igual con 1 y con 32 hilos. Los logprobs quedan en 6e-5. Lectura: redondeo fp32
de esta CPU y este torch contra los de la máquina que guardó las salidas, no un error de
lógica. El test no se tocó; queda para el dueño subir la tolerancia de los estados o
regenerar las salidas acá.

**A1, los saltados**: piden datos opcionales que no están (checkpoint del borrador,
adaptador `mlx_t3`, índice y config del modelo real, `Q4_DFLASH2_TORCH`).

**A2, empates del indexador** (modelo chico, 240 consultas): 174 eligen entre más grupos
que el presupuesto; con empate en el corte, 4 (2,30 %) en fp32 y fp16, 3 (1,72 %) en bf16.

### Bloque B — 2026-12-06

La noche del 06/12 el dueño pidió seguir sin parar con el mejor criterio, al pie del plan,
y después: no perfeccionar el KL, que compile y tire cosas coherentes. Las decisiones de
las puertas de abajo son mías, con el criterio escrito en el plan.

Datos en `~/proyectos/vllm-IdiotSavant/datos/`: BF16 oficial sin PLE (71 GB, 66 min),
PLE FP8 (20 GB, 21 min), 17 shards de yanauto (~50 GB), adaptador del loop, borrador
DFlash2 y la edición. `q4-base/` es la base: enlaces a los 17 shards de yanauto y a los 6
oficiales sin tocar (11-14, 29, 30), con la PLE de `q4-fp8/`.

Calibración: `calib.npy` 256 × 4096 y `calib.eval.npy` 16 × 4096 desde
`nebius/SWE-rebench-openhands-trajectories`, con el tokenizer **oficial** (ver B3). Sin
descartes. La versión con `tokenizer-compat` quedó en `archivo/`.

| Prueba | Resultado | Tiempo | Decisión |
| --- | --- | --- | --- |
| B1 capa 8 | `out_proj` 2.589 de 8,4 M distintos (2.573 a 1 ULP), `down_proj` 94.819 de 268 M (94.004 a 1 ULP); el resto son valores ≤ 3,6e-6 | 5 s | no da 0 |
| B1 todas | 52 tensores, 2.597.538 de 7.197 M elementos distintos (0,036 %), dif máx 1,95e-3 | 96 s | **base = checkpoint de yanauto**, como dice el plan |
| B2 | todo ok: 40 capas y 1.466 tensores, PLE 160.003.584 × 128 F8, GPTQ int4 0,119, una capa de cada tipo | 100 s | se sigue |
| B3 | 19 de 20 conversaciones con ids distintos | 5 s | **se sirve con el tokenizer oficial** |
| B4 | no corrida | — | pospuesta (abajo) |
| B5 original | NLL 3,680, top-1 0,601; indexador: 327.200 de 655.360 consultas eligen, 41 (0,01 %) empatan | 218 s | `ref.npz` |
| B5 base | NLL 3,706, top-1 0,596, KL de la edición 0,317 (mediana 0,0072), acuerdo 0,888; 38 empatan | 583 s | `ref_ed.npz` |
| B6 base T=2 | NLL 3,70703: el loop pierde 0,00075 nats; KL 0,135 | 530 s | **G0c: T=1** |
| B6 original T=2 | NLL 3,67592: gana 0,00367 nats (menos de la mitad de 0,0075) | 812 s | la cuenta del loop hace algo; sobre la base no |
| B6 base T=3 | se queda sin memoria (24 GB), también con `expandable_segments` | — | no hace falta para la puerta |
| B7 ruteo | expertos distintos con 9 filas seguidas: media 51,0, p99 64 (de 72) | 305 s | `ruteo.tsv` |
| B7 cresta (4 ventanas) | cresta p99 sin rotar entre 14 y 38 en todas las familias; con Hadamard ~3,2 a 4,8, salvo `o_proj` 8,9 y `out_proj` 36,8 | 136 s | **G0a: se rotan todas** |
| B7 máximos | entrada de `down_proj` 13.248 (c37), residuo e intermedios 2.144 | — | **G0b: fp16** |

**B3**: la diferencia es real, no un corrimiento. `tokenizer-compat` junta `"\t\n\n"` en
un token (15334) y el oficial lo parte en `"\t\n"` + `"\n"`. El código del tokenizer
oficial (`tokenization_qwen4.py`, `encoding_qwen4.py`) se leyó antes de correrlo: solo
importa tiktoken, tokenizers, transformers y xgrammar.

**B4 pospuesta**: el oráculo de transformers pide el modelo entero con la PLE en BF16
(~100 GB contra 48 de VRAM y 40 de RAM libres) y no hay herramienta que lo arme con la PLE
FP8. En su lugar: (a) la tabla PLE FP8 descuantizada contra la BF16 oficial (2.000 filas
del shard 0): correlación 0,99964, error relativo por fila mediana 3,4 %, máx 6,1 %;
(b) la referencia contra transformers en el modelo chico con 1.300 tokens: dif máx 3,3e-6;
(c) greedy con la referencia sobre el original, prompt "¿Cuál es la capital de Francia?
Respondé en una oración.": "The user asks in Spanish (with a Argentine/Uruguayan
"Respondé" voseo imperative). Answer in one sentence" (26 tokens, ~50 s cada uno).

**Por qué el NLL de B5 es alto**: en estas trayectorias, después de cada
`</tool_call><|im_end|>\n` el modelo predice `<|endoftext|>` con NLL de 10 a 32 para el
`<|im_start|>` real, y le cuesta recuperarse (ventana 15: NLL ~9 desde la posición 540).
Se descartó: fuga de causalidad (el indexador no da índices futuros y las consultas
tempranas ven todo su pasado), precisión (la capa 36 da lo mismo en fp32), la GDN y la PLE.
Los |h| de miles en las capas 36-39 son activaciones masivas de 5 tokens, iguales en fp32.
Queda abierto si es comportamiento aprendido (en SFT el turno del asistente suele cerrar
la conversación) o algo del encuadre. No cambia el KL: referencia y cuantizado ven el
mismo texto.

### Bloques C y D — 2026-12-06

Por pedido del dueño esta noche ("hacé que el código compile y tire cosas coherentes,
después vemos") se saltó la receta fina de C y se fue directo a un checkpoint servible.
**Esto no cierra C ni G1, G-HC ni G2.**

| Paso | Medido | Tiempo | Decisión |
| --- | --- | --- | --- |
| C2 (W4A8, `--n0 64`, 32 muestras de calibración) | OOM en la placa al cargar las Hessianas de la capa 2 (`Acumulador.cargar`, 2 GiB con 1,96 libres) | 2.143 s hasta el fallo | C queda pendiente; las Hessianas de la corrida (96 GB) se borraron por disco |
| D1 `calibrar` (64 secuencias de `calib.npy`, fp16) | 40 capas | 1.539 s | Con 256 secuencias la capa 4 tardaba 765 s y el disco bajó a 61 GB: se cortó y se relanzó con `--muestras 64` |
| D1 `cuantizar` (`--n0 64 --sin-rotar todas --sin-a8`) | 94.156 tensores, 41,54 GB, error local mediano 0,1625 | a la par de `calibrar`, ~25 s por capa | Checkpoint W4A16 sin rotar en `datos/q4-w4`, sobre `datos/q4-base` (el de yanauto, ya editado, B1) |
| Servido (vLLM del fork, TP=2, bf16, eager, `max_num_batched_tokens=1024`) | modelo 20,45 GiB por placa, KV para 28.858 tokens | carga 62 s | Sirve |
| Greedy, 4 preguntas en paralelo, `reasoning_effort=low` | 918 tokens | 22,7 s | **Texto coherente** (abajo) |

Respuestas (el razonamiento sale pegado porque el detokenizado saca `</think>`):

- "¿Cuál es la capital de Francia? Respondé en una oración." → "La capital de Francia
  es París."
- Fibonacci: versión iterativa correcta, recursiva y con `lru_cache`, explicadas en
  castellano.
- "Explain in two sentences why the sky is blue." → dos oraciones correctas sobre la
  dispersión de Rayleigh.
- "¿Cuánto es 17 por 23?" → 17 × 20 + 17 × 3 = 340 + 51 = 391, con verificación.

Lo que hubo que arreglar para llegar:

- **Binarios del fork**: `VLLM_USE_PRECOMPILED=1` había bajado los `.so` de un nightly
  más nuevo que la base (con ops que el fuente no tiene y un `gptq_marlin_repack` de 4
  argumentos contra los 6 de `_custom_ops.py`). La base es v0.29.0 más 3 commits que no
  tocan `csrc`, así que se pusieron los `.so` y `vllm_flash_attn/` de la imagen
  `vllm/vllm-openai:v0.29.0` (copiados con `docker create`/`docker cp`, sin arrancarla).
  Los del nightly quedaron en `archivo/so-nightly-precompilado/`.
- `ninja` en el entorno: flashinfer compila su muestreo al vuelo.
- `cuantizar_q4.py` marca `ple_fp8` en el `text_config` cuando la tabla PLE es FP8, y no
  escribe el bloque de rotación si no hay familias rotadas; `ple_layer.py` usa el método
  FP8 cuando el config trae esa marca.
- El tokenizer oficial no trae plantilla Jinja: los prompts se arman con su
  `apply_chat_template` y se pasan como ids.

Abierto:

- QSA del fork exige bf16 (`NotImplementedError: Qwen4Exp QSA currently requires BF16`),
  y G0b pidió fp16: está en la lista de D2.
- Con 8.192 tokens por lote no entra la corrida de perfilado (20,45 GiB de pesos por
  placa).
- Falta la rotación, A8 y la KL servida (D3).

### Velocidad — 2026-12-06

`tools/idiotsavant/qwen4_looped/velocidad.py` (hoy `pruebas_q4.py`): documento de diseño de un RPG (1.502
tokens de prompt) con dos pedidos, prosa y el juego en Python; un pedido por vez, 3
corridas, sin caché de prefijos, greedy, `reasoning_effort=low`. Checkpoint
`datos/q4-w4` (W4A16 sin rotar, T=1, **sin loop ni DFlash2**), TP=2, bf16, CUDA graphs.

| Tabla PLE | Contexto / lote | Pesos por placa | KV | pp prosa | pp código | tg prosa | tg código |
| --- | --- | --- | --- | --- | --- | --- | --- |
| En VRAM, sin visión | 16.384 / 1.024 | 19,88 GiB | 91.282 tokens | 5.911 | 5.920 | 131,4 | 130,6 |
| En RAM fijada (UVA), con visión | 131.072 / 2.048 | 10,49 GiB | 850.959 tokens | 6.341 | 6.284 | 141,1 | 140,0 |

Medianas en tok/s. Las corridas varían menos del 1 %, salvo la primera de código con la
tabla en RAM (pp 1.673; las otras dos, ~6.290). La tabla PLE en RAM es `ple_en_ram` en
el `text_config` (`--hf-overrides '{"text_config": {"ple_en_ram": true}}'`): el
parámetro nace como vista UVA de memoria fijada, así `device_loading_context` no lo
mueve. Usa 19 GiB de RAM entre los dos procesos.

En código, con 12.000 tokens de tope, el modelo razona entre 3.200 y 12.000 tokens antes
de escribir; de 6 corridas, una sola cerró el juego, y compila. Con temperatura 0 los
largos cambian entre corridas (la prosa, de 1.221 a 1.923 tokens): no es determinista.

**MTP** (`--mtp N`, checkpoint `datos/q4-w4-mtp`: el de `q4-w4` más los 31 tensores de
la cabeza MTP de la base en BF16, 1,6 GiB, con `re:.*mtp.*` en el `ignore`). Tabla PLE
en RAM; la KV baja a 693.248 tokens con N=3.

| N | Corridas | pp prosa | pp código | tg prosa | tg código | Texto |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 (tope 3.000) | 6.505 | 1.652 | 188,2 | 211,1 | coherente; la prosa cierra en 1.319 tokens, como sin MTP |
| 3 | 3 | 6.405 | 6.306 | 279,8 | 269,6 | **degenera en bucles**: no vale el número |

Con N=3 el texto se repite ("El tren llega a las once y veinte…" una y otra vez), y un
bucle es fácil de predecir: por eso sube tg. En greedy la especulación no tendría que
cambiar el texto, así que con más de un token propuesto hay un error en el camino
especulativo de Qwen4 (sospechosos: retroceso del estado GDN, ids de 3-grama de la PLE
para los tokens propuestos, HC en el MTP recursivo). Hay que encontrarlo antes de DFlash2,
que propone 7. El pp de 1.6xx en la primera corrida de código se repite en todas las
mediciones: no se miró.

**Arreglo de MTP con más de un token.** El kernel CUDA fundido de verificación del GDN
(`fused_gdn_decode_post_conv_mtp`, el de los binarios de v0.29.0) calcula mal en Qwen4.
Prueba: releer con prefill lo generado y contar tokens que no son el argmax por más de
0,5 nats (prosa / copia, 600 tokens):

| | sin especular | MTP 2 kernel CUDA | MTP 2 Triton | MTP 3 Triton |
| --- | --- | --- | --- | --- |
| no argmax por > 0,5 nats | 27 / 2 | 74 / 5 | 30 / 2 | 28 / 1 |

Con Triton (`VLLM_GDN_DECODE_KERNEL=triton`) MTP 3 deja de caer en bucles (repetición
de 12-gramas 0,000 contra 0,705). El arreglo apaga solo ese kernel para `qwen4_exp`
(`enable_fused_gdn_mtp_decode`); el decode de un token sigue con el kernel CUDA.

Velocidad con el arreglo, tabla PLE en RAM, 3 corridas, tope 4.000 tokens (medianas):

| MTP | pp prosa | tg prosa | tg código |
| --- | --- | --- | --- |
| 1 | 6.407 | 182,0 | 198,1 |
| 2 | 6.405 | 178,5 | 215,6 |

MTP 3 y 4 con el arreglo no se midieron (se cortó la tanda por larga).


### DFlash2, primera corrida — 2026-12-06

`pruebas_q4.py dflash` (borrador de ejemplo, 7 tokens, rechazo por bloque, tap "media"),
una corrida. Arranque 256 s (pesos 57 s, torch.compile ~34 s); batería 30 s.

| Coherencia | pp prosa | tg prosa | pp código | tg código | No argmax (de 300) | Tokens por paso |
| --- | --- | --- | --- | --- | --- | --- |
| 3/3 | 150 | 127,1 | 1.669 | 168,9 | 17 | 1,79 |

Aceptación por posición: 0,46 0,18 0,08 0,04 0,02 0,01 0,01. Carga y genera texto
coherente, pero acepta poco (1,79 tokens por paso, menos que MTP) y la prosa sale más
lenta que sin especular (127 contra ~141). Los 17 de 300 que no son el argmax son más que
lo visto sin especular (~2 de 100, medido con otro prompt): no está comparado en igualdad
de condiciones. El pp del primer pedido largo (150) es bajo en todas las corridas; no se
investigó. Sigue: el tap (G4) y una corrida `base` con la misma batería como referencia.

Referencia sin especular con la misma batería (`pruebas_q4.py base`, arranque 132 s con
una recompilación por código cambiado):

| Modo | Coherencia | pp prosa | tg prosa | pp código | tg código | No argmax (de 300) |
| --- | --- | --- | --- | --- | --- | --- |
| base | 3/3 | 1.693 | 142,0 | 4.771 | 141,8 | 7 |
| dflash | 3/3 | 150 | 127,1 | 1.669 | 168,9 | 17 |

DFlash2 con el tap "media" gana en código (+19 %) y pierde en prosa (−10 %); el doble de
tokens fuera del argmax sugiere que la verificación no es exacta. El pp de los primeros
pedidos largos es bajo en las dos (el de ~6.300 de antes salía de la tercera corrida).

### Capa por capa: kernels, bf16 y cuantización — 2026-12-06

`capas_q4.py todo`: dos ventanas de 2.048 tokens (prefill) en cuatro versiones (base fp32,
W4 fp32, W4 bf16 de torch, W4 servido por vLLM). Detalle y gráficos en la página
"Qwen4 capa por capa".

| Comparación | KL final | Mismo token top |
| --- | --- | --- |
| Kernels: vLLM contra W4 fp32 | 0,230 | 93,2 % |
| Piso: torch bf16 contra W4 fp32 | 0,226 | 93,0 % |
| Cuantización: W4 contra base, fp32 | 0,319 | 90,4 % |
| Total: vLLM contra base fp32 | 0,338 | 90,2 % |
| Base bf16 (B5) contra base fp32, top-20 | 0,158 | 93,5 % |

Error del residuo, kernels sobre piso: 0,999 de media en las 40 capas (0,986 a 1,056).
Los kernels del prefill calculan como torch en bf16. Lo que diverge es el bf16: el MoE se
aparta primero (capa 1: 7,6 % contra 1,1 % de la atención) y el error crece capa a capa
hasta ~30 % del residuo. Sigue: router en fp32 en la referencia; el decode no está medido.
