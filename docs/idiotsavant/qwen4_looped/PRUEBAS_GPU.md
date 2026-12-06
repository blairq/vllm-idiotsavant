# Pruebas en la máquina con GPU (borrador)

Orden de trabajo para la PC de 2× RTX 3090 y 300 GB de disco. Es un borrador para
ajustar: nada de lo que sigue corrió en una placa ni con los pesos reales. Va de lo más
barato a lo más caro, y primero lo que decide el resto. Las puertas (G0a, G1, …) son
las de `PLAN.md`; las descargas, las de su sección "Primer día en la PC".

No hay tiempos: ninguno está medido. Cada bloque anota el suyo al correr.

Convenciones: `/datos` es el disco de trabajo, `python` es el del entorno del fork (con
torch CUDA y un transformers que traiga `qwen4_moe`), `Q=tools/idiotsavant/qwen4_looped`.

## Presupuesto de KL

Son tres números distintos y no se mezclan:

| KL | Contra qué | Meta | Dónde se mide |
| --- | --- | --- | --- |
| Cuantización | BF16 de la misma base | tope G1: ≤ 0,03 en T=1. Vara: el 27B, 0,00134 con la última versión del fork | Bloque C |
| Edición de la base | Qwen4 original en BF16 | no hay meta: es el precio de la base. yanauto declara 0,068 de media sobre WikiText | B7 |
| Total servido | Qwen4 original en BF16 | con base editada lo domina la edición: ~0,07 si la cuantización queda en el orden del 27B | B7 + C |

Los topes G1 (0,03) y G-HC (0,003 extra) se pusieron cuando el número del 27B era
0,0178. Con 0,00134 quedan flojos: el de la HC sola es más del doble de todo el KL del
27B. Se vuelven a fijar con la curva del bloque C, que dice cuánto KL cuesta cada cosa
que se cuantiza (HC, KV, indexador, router).

## A. Sin el modelo (primera hora)

- [ ] **A1. Rama y suites de CPU.** Todo tiene que pasar igual que acá.

  ```bash
  python -m pytest -q --noconftest -p no:cacheprovider tests/idiotsavant/test_q4_*.py \
    tests/idiotsavant/test_sk*_emu.py
  ```

- [ ] **A2. El modelo chico en la placa.** La referencia en CPU y en CUDA sobre el modelo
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

- [ ] **A3. Auditoría de los kernels** (sin GPU, con `nvcc`, `ptxas` y `cuobjdump`):
  contratos `PTX-FP` y `SASS-FP`, registros y derrame.

  ```bash
  python tools/idiotsavant/ptx_sin_fp.py
  python tools/idiotsavant/ptx_recursos.py
  ```

- [ ] **A4. Los kernels en la placa, bit a bit contra su emulación.** Primero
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

Antes: descargas del "Primer día" (~95 GB) y `calibracion_q4.py` (256 × 4096 de
calibración y 16 apartadas). Las de abajo usan las 16 apartadas (`eval.npy`).

- [ ] **B1. Ensayo.** Valida checkpoint, tabla PLE, calibración, adaptador, cuentas y
  una capa de cada tipo de punta a punta, sin escribir. Si falla acá, no se sigue.

  ```bash
  python $Q/cuantizar_q4.py ensayo --modelo /datos/q4-bf16 --ple /datos/q4-fp8 \
    --calib calib.npy --trabajo /datos/q4w --salida /datos/q4-w4
  ```

- [ ] **B2. Tokenizer.** Las mismas conversaciones con `tokenizer-compat/` y con el
  oficial (`--remoto`): mismos ids. Si no, se sirve con el oficial.
- [ ] **B3. La referencia es transformers (0.3a).** Continuación greedy corta de
  transformers con el modelo entero descargado a disco, y `referencia.py --greedy P`
  sobre esa ventana: todos los tokens iguales.
- [ ] **B4. Referencia BF16, T=1**, sobre `eval.npy` → `ref.npz`. De paso informa los
  empates del indexador (0.6): cuántas consultas eligen entre más grupos que el
  presupuesto y cuántas empatan en el corte.

  ```bash
  python $Q/referencia.py --modelo /datos/q4-bf16 --ple /datos/q4-fp8 \
    --ventanas eval.npy --trabajo /datos/t/ref --salida /datos/t/ref.npz
  ```

- [ ] **B5. G0c: ¿el loop gana algo?** T=2 y T=3 contra `ref.npz` (cada T con su
  sidecar: `default_t2`, `default_t3`). Un tercero midió ~0 (ANALISIS §15.11). Si la
  ganancia no llega a la mitad de la publicada (0,0075 nats), todo lo que sigue va con
  T=1 y los bloques marcados "loop" se saltean.

  ```bash
  python $Q/loop.py --modelo /datos/q4-bf16 --ple /datos/q4-fp8 --ventanas eval.npy \
    --adaptador /datos/q4-loop/mlx/default_t2 --trabajo /datos/t/t2 \
    --ref /datos/t/ref.npz
  ```

- [ ] **B6. G0a y G0b: cresta y máximos** (`medir_cresta.py` → `cresta.tsv`), y el
  conteo de ruteo (`ruteo.py` → `ruteo.tsv`). Decide qué familias se rotan y si el
  residuo entra en fp16.
- [ ] **B7. Base editada (opcional, 0.7).** Solo si se va a cuantizar una base sin
  censura. (a) lo rehecho da los bytes del checkpoint publicado; (b) KL contra el
  original; (c) B5 con `--edicion`.

  ```bash
  python $Q/edicion.py /datos/q4-ediciones/yanauto/edit_basis.safetensors \
    --oficial /datos/q4-bf16 --editado /datos/q4-heretic --capas 8
  python $Q/referencia.py --modelo /datos/q4-bf16 --ple /datos/q4-fp8 \
    --edicion /datos/q4-ediciones/yanauto/edit_basis.safetensors \
    --ventanas eval.npy --trabajo /datos/t/ref_ed --ref /datos/t/ref.npz \
    --salida /datos/t/ref_ed.npz
  ```

**Al terminar B se sabe:** si hay loop, qué se rota, si va fp16, cuánto empata el
indexador y, si interesa, cuánto cuesta la base editada.

## C. Fase 1: simulación W4A8 (fija la receta)

Con `--ref` del BF16 de la base que se va a cuantizar (`ref.npz`, o `ref_ed.npz` y
`--edicion` en cada comando). Cada corrida suma un interruptor, para ver cuánto KL
cuesta cada cosa:

| Corrida | Interruptores | Mide |
| --- | --- | --- |
| C1 | `--pesos w4 --sin-a8 --kv fp`, barriendo `--n0` | pesos int4 solos; elige `n0` |
| C2 | + activaciones int8 (sin `--sin-a8`) | W4A8 |
| C3 | + `--kv int8`, después `--kv sk44` | KV int8 y el softmax entero |
| C4 | `--indexer int8`, `--router int8` | de a uno: solapamiento del top-k, ruteo |
| C5 | `--hc int8`, `--hc w4a8`, `--escala-hc estatica` | G-HC (≤ 0,003 nats extra) |
| C6 | `--sin-rotar <familia>` por cada familia que G0a dejó en duda | si la rotación paga |
| C7 (loop) | C2 con `--adaptador` y T=2, 3; `--core-fp16`; `--hess-pasadas todas` | si la ganancia sobrevive |

```bash
python $Q/simular_w4a8.py --modelo /datos/q4-bf16 --ple /datos/q4-fp8 \
  --calib calib.npy --ventanas eval.npy --trabajo /datos/sim/c1 \
  --ref /datos/t/ref.npz --n0 64 --pesos w4 --sin-a8 --kv fp --tabla c1.tsv
```

**Salida: G1 y G-HC**, y la tabla de KL por interruptor. Acá se revisa la meta de KL.

## D. Fase 2 y 3: cuantizar y servir

- [ ] **D1. Cuantizar** con la receta de C: `calibrar` en una placa y `cuantizar` en la
  otra, a la par; `estado` para mirar. Deja el checkpoint en `/datos/q4-w4`.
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
  borrador (G5).

## Disco (*estimado*)

| Qué | GB |
| --- | --- |
| BF16 oficial sin los shards de la tabla PLE | ~73 |
| Tabla PLE FP8 | ~20 |
| Estados de la calibración (256 × 4096, uno o dos a la vez) | 17 cada uno |
| Hessianas (se borran al cuantizar cada capa) | ~2,4 por capa |
| Checkpoint W4 de salida | ~40 |
| Dos shards de una base editada, para B7a | 5 |
