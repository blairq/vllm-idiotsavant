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

- [ ] **B1. La base se rehace bien.** Qué trae la edición, y lo rehecho contra los dos
  shards bajados: tiene que decir 0 tensores con diferencias. Si no, se anota cuántos
  elementos y cuánto difieren, y la base pasa a ser su checkpoint: un directorio con
  sus 17 shards tocados (~55 GB) y enlaces a los del oficial, usado como `--modelo` sin
  `--edicion`.

  ```bash
  python $Q/edicion.py $ED --oficial /datos/q4-bf16 --editado /datos/q4-heretic --capas 8
  ```

- [ ] **B2. Ensayo.** Valida checkpoint, tabla PLE, calibración, adaptador, cuentas y
  una capa de cada tipo de punta a punta, sin escribir. Si falla acá, no se sigue.

  ```bash
  python $Q/cuantizar_q4.py ensayo $M --edicion $ED --calib calib.npy \
    --trabajo /datos/q4w --salida /datos/q4-w4
  ```

- [ ] **B3. Tokenizer.** Las mismas conversaciones con `tokenizer-compat/` y con el
  oficial (`--remoto`): mismos ids. Si no, se sirve con el oficial.
- [ ] **B4. La referencia es transformers (0.3a)**, sobre el Qwen4 original: continuación
  greedy corta de transformers con el modelo entero descargado a disco, y
  `referencia.py --greedy P` sobre esa ventana: todos los tokens iguales.
- [ ] **B5. Las dos referencias, T=1.** La del original (`ref.npz`) y la de la base
  (`ref_ed.npz`), que con `--ref` de la primera da el KL de la edición. Cada una
  informa los empates del indexador (0.6): cuántas consultas eligen entre más grupos
  que el presupuesto y cuántas empatan en el corte.

  ```bash
  python $Q/referencia.py $M --ventanas eval.npy --trabajo /datos/t/ref \
    --salida /datos/t/ref.npz
  python $Q/referencia.py $M --edicion $ED --ventanas eval.npy \
    --trabajo /datos/t/ref_ed --ref /datos/t/ref.npz --salida /datos/t/ref_ed.npz
  ```

- [ ] **B6. G0c: ¿el loop gana algo?** T=2 y T=3 sobre la base (cada T con su sidecar:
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

- [ ] **B7. G0a y G0b: cresta y máximos** (`medir_cresta.py` → `cresta.tsv`), y el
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

- [ ] **D1. Cuantizar** con la receta de C y `--edicion $ED`: `calibrar` en una placa y
  `cuantizar` en la otra, a la par; `estado` para mirar. Deja el checkpoint en
  `/datos/q4-w4`, con la edición ya puesta en los pesos.
- [ ] **D2. Cambios del fork para servirlo** (se escriben con la receta ya fija; hoy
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
