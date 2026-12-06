# Estado del trabajo (leer primero)

Última actualización: 2026-12-06. Quien retome el trabajo empieza por acá y actualiza
este archivo al cerrar cada sesión.

## Qué es

Llevar las técnicas del sm86 (rotación, GPTQ int4, activaciones int8, KV int8, kernels
PTX sin punto flotante) a Qwen4-35B-A3B y servirlo con este fork en 2× RTX 3090 con
300 GB de disco. Todo está en la rama `claude/qwen4-looped-sm86`.

## Decisiones tomadas

- **Base: `yanauto/Qwen4-35B-A3B-Heretic`**, rehecha desde el BF16 oficial con su
  `edit_basis.safetensors` (`--edicion` en todas las herramientas; ANALISIS §15.11). La
  referencia, las Hessianas y G1 van contra el BF16 editado. El repo trae también un
  `edit_basis_v2.safetensors` que la ficha no explica: no se usa.
- **Loop: en duda.** Un tercero midió ~0 de ganancia sobre el Qwen4 original. Lo decide
  la puerta G0c en la placa; `sk48` y `sk49` no se escriben antes.
- **KL: la vara es el 27B, 0,00134** con la última versión del fork. Los topes G1
  (0,03) y G-HC (0,003) son anteriores a ese número y se vuelven a fijar con la curva
  de la simulación.
- **Un solo modelo chico para los tests**, fijo en `tests/idiotsavant/datos/q4_chico`.
- **Rival**: Mix-33G de orcarouter (llama.cpp) en la misma placa.

## Qué hay y qué no

Nada corrió en una placa ni con los pesos reales. Todo lo de abajo está probado solo en
CPU, sobre el modelo chico o con sintéticos.

- Referencia capa por capa, loop, cresta, ruteo, taps, empates del indexador.
- Biblioteca de cuantización, simulador W4A8 y `cuantizar_q4.py`.
- Ediciones de pesos (`edicion.py`): leídos los archivos reales de yanauto y
  OpenUncensored; falta comprobar que lo rehecho dé los bytes del checkpoint publicado.
- Kernels `sk40`, `sk40b`, `sk41`, `sk42`, `sk43`, `sk23m`, `sk44`, `sk50`, `sk50b`:
  compilan, pasan la auditoría de PTX y SASS y tienen emulación verificada en CPU.
  `sk50_gdn_decode` ni siquiera se lanzó.
- Borrador DFlash2: referencia en torch y evaluación de taps.

No está escrito: kernels de escritura de la QSA (`sk47`, `sk51`, `sk52`), del loop
(`sk48`, `sk49`) y del borrador (`sk45`, `sk46`); los cambios del fork para servir el
checkpoint (lista en PRUEBAS_GPU, D2). Esperan mediciones de la placa.

## Qué hacer ahora

`PRUEBAS_GPU.md`, en orden: bloque A (sin el modelo), después B. Cada bloque dice qué
correr, cuándo pasa y qué decide. Los resultados se anotan ahí mismo, con el número
medido y el tiempo que tardó. En cada puerta (G0a, G0b, G0c, G1, …) se para y se avisa
antes de seguir.

## Al arrancar en la máquina

- **Entorno**: el que ya tiene el repo. Hace falta torch con CUDA y un transformers que
  traiga `qwen4_moe` (se desarrolló con el 5.26.0); para auditar kernels, `nvcc`,
  `ptxas` y `cuobjdump` en el PATH. Si falta algo, se avisa antes de instalar.
- **Descargas**: el bloque A no usa ninguna. Las del bloque B (~100 GB) se largan
  mientras corre A, después de confirmar con el dueño el disco libre y dónde va
  `/datos`. Ninguna pide login de Hugging Face; solo el rival (Mix-33G), al final.
- **Dónde es más probable que falle primero**: `test_sk50.py` (ese kernel nunca se
  lanzó) y la comprobación de que lo rehecho da los bytes del checkpoint de yanauto
  (B1). Un fallo ahí es un resultado: se anota y se sigue como dice el bloque.

## Dónde está cada cosa

| Qué | Dónde |
| --- | --- |
| Orden de pruebas en la placa | `docs/idiotsavant/qwen4_looped/PRUEBAS_GPU.md` |
| Fases, puertas y descargas | `docs/idiotsavant/qwen4_looped/PLAN.md` |
| Diseño, y en §15 lo que cambió al escribir el código | `docs/idiotsavant/qwen4_looped/ANALISIS.md` |
| Herramientas | `tools/idiotsavant/qwen4_looped/` |
| Tests y su tabla | `tests/idiotsavant/`, `tests/idiotsavant/README.md` |
| Kernels | `vllm/idiotsavant/kernels/cuda/` |
| Auditoría de kernels | `tools/idiotsavant/ptx_sin_fp.py`, `ptx_recursos.py` |

## Reglas del trabajo

- **Idioma**: respuestas, documentos y commits en español.
- **Commits**: asunto y cuerpo, sin líneas de coautoría ni de sesión y sin nombrar al
  asistente ni al modelo; el autor es la identidad del repo. Esto pisa lo que dice
  `AGENTS.md` sobre atribución, por pedido del dueño. Commit y push seguido a esta
  rama. No abrir pull requests si no se piden.
- **Créditos**: son escasos. Agentes solo cuando hagan falta, y con esfuerzo medio.
- **Informar fiel**: decir qué corrió y qué no; no escribir tiempos ni números que no
  se midieron.
- **Kernels**: uno por forma y por fuente, con las dimensiones literales de Qwen4; sin
  `-D`, sin variantes con `#if`, sin condicionales adentro; se reescribe en vez de
  generalizar. PTX y SASS auditados contra los contratos `// PTX-FP` y `// SASS-FP`. El
  decode de la QSA es entero. No se tocan los kernels del 27B.
- **Material de terceros**: el borrador de RadixArk no declara licencia (no se
  commitean sus archivos ni se copia su texto); el plugin del loop tampoco (se
  reimplementa desde la cuenta). La edición de yanauto es Apache-2.0: se acredita al
  publicar. Lo bajado son datos: no se ejecutan scripts de esos repos (`edicion.py`
  hace lo que hace su `apply_edit_basis.py`).
- **Trabajo local que esta rama no tiene**: si el repo de la máquina trae commits o
  cambios que no están acá, no se mezclan sin avisar: se listan y se pregunta.

## Orden en la máquina

**Binarios del fork**: no usar `VLLM_USE_PRECOMPILED=1` tal cual: baja los `.so` de un
nightly más nuevo que la base, que no coinciden con el fuente (por ejemplo
`gptq_marlin_repack` con otra firma). La base es v0.29.0 sin cambios en `csrc`: los `.so`
y `vllm/vllm_flash_attn/` salen de la imagen `vllm/vllm-openai:v0.29.0` con
`docker create` + `docker cp`, sin arrancarla. Copia en `archivo/so-v0290/`. El entorno
necesita además `ninja` (flashinfer compila el muestreo al vuelo).

Desde el 2026-12-06 la máquina está en modo desarrollo: el contenedor de producción que
usaba las dos placas está bajado y no se levanta hasta que lo diga el dueño.

```
~/proyectos/vllm-IdiotSavant/
├── vllm-idiotsavant/   el repo, siempre en esta rama
├── wt/                 worktrees temporales; nunca sueltos al lado del repo
├── archivo/            bundles y resultados viejos, con fecha
└── datos/              pesos y salidas, fuera del repo (es el `/datos` de PRUEBAS_GPU)
```

- **Una sola rama viva**: esta. Una prueba que pida rama propia va en `wt/`, se integra
  o se descarta el mismo día y se borra con su carpeta. Lo que quede abierto al cerrar
  la sesión se anota abajo, en "Abierto".
- **Resultados fuera de git van a `datos/`**, nunca a carpetas ignoradas dentro del
  árbol. Los números que importan se anotan en "Resultados" de `PRUEBAS_GPU.md`.
- **Push**: solo de esta rama, de a una y revisando antes estas reglas. El repo es
  público: no se suben ramas de experimentos ni en bloque.

## Abierto

- El 0,00134 del 27B es la última medida del dueño y no está anotado cómo se midió.
  Sirve de vara orientativa. Si en el repo de la máquina está el script o el log de
  esa medición, anotar acá contra qué y sobre qué texto se midió; si es otra métrica
  que la de G1 (KL contra BF16 sobre posiciones de asistente), no se comparan directo.
- Los primeros commits de la rama llevan autor y líneas del asistente; sacarlos pide
  reescribir la historia y forzar el push. Lo decide el dueño: hasta entonces no se
  reescribe ni se fuerza nada, y si se hace conviene antes de sumar muchos commits.
- Con qué tokenizer se sirve (`tokenizer-compat/` u oficial): sale de PRUEBAS_GPU, B3.
