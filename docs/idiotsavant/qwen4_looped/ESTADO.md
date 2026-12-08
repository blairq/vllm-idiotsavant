# Estado del trabajo (leer primero)

> Los comandos con `pytest` suelto de las secciones de abajo son el registro de cómo se
> midió en su momento. Desde el 07-12 toda prueba va por el panel (`COMO_PROBAR.md`,
> regla 0; `lanzar_q4.py pruebas … [--cpu] --fondo`).

Última actualización: 2026-12-06. Quien retome el trabajo empieza por acá y actualiza
este archivo al cerrar cada sesión.

### Candidata nueva y determinismo entre arranques (2026-12-07, noche)

- La candidata (`llaves_q4.CANDIDATA`, DECISIONES) es desde cbffbea33a la corrida final
  «todo junto»: tanda B sobre `q4-w4r368-ple4` (HC w8a8h16 por SK-81, GDN SK-71 sin
  rellenos, PLE int4g32m por SK-90, lm_head int8rg por SK-42bf + SK-56, router SK-43bfm,
  suma de slots, compuerta QSA, QSA de prefill SK-57/58, conv PLE SK-59, AR de la
  atención por P2P) con SK-91 como único orden del MoE (sin llave, DECISIONES fila 41).
- Corrida final (790bbf2c2b): tg 170,5 / 170,3 / 168,1, pp 9.356 / 9.336 / 8.846,
  consistencia 8, `repite lp ok … dif max 0`. Hash de prosa 4bb720dd19 y de código
  e1ec3d5d3c, **los mismos que C2** (9ab53b7d23), otro arranque y con la rotación fundida
  de SK-71 (`--gdn-sk71-q8`): la salida repite entre arranques y la rotación fundida da
  los mismos bits que la separada (q8 empata en velocidad y queda apagada, TODO fila 14).
- Confirmada con `pruebas_q4.py base --candidata --igual-que 790bbf2c2b` (ed25b382aa):
  receta 6/6 ok, `igual-que ok` (mismos hashes, tercer arranque), `repite lp ok`.
- Las corridas con `--autotune` dan la fila `autotune MAL` (diagnóstico viejo): las
  corridas siguientes van sin esa llave.
- DFlash2 en inglés desde la rama `claude/qwen4-dflash2-ingles` (DECISIONES fila 42): los
  hashes y números de dflash anteriores (castellano, p. ej. el 2,41 de tokens por paso con
  `low`) no se comparan con los nuevos.
- Calidad del lm_head int8rg: solo simulada (KL extra ≤ 0,00016 de respuesta; sección
  «Cabeza de salida con rotación y Hessiana»); no hay KL servida.

## Qué es

Llevar las técnicas del sm86 (rotación, GPTQ int4, activaciones int8, KV int8, kernels
PTX sin punto flotante) a Qwen4-35B-A3B y servirlo con este fork en 2× RTX 3090 con
300 GB de disco. Todo está en la rama `claude/qwen4-looped-sm86`.

## Decisiones tomadas

Están en [`DECISIONES.md`](DECISIONES.md), con su evidencia y su guarda (también las
que estaban acá: base, loop, rotación, tokenizer, tabla en RAM, vara del KL, modelo
chico de los tests, rival). Este archivo cuenta cómo vamos; no se anotan decisiones
acá.

## Cómo vamos (2026-12-06)

Ya sirve, con texto coherente: `datos/q4-w4`, W4A16 **sin rotar ni A8** (un primer
checkpoint para llegar a servir; la receta de la simulación, C, no se hizo), TP=2,
bf16, CUDA graphs. Un pedido por vez, prompt de 1.500 tokens (medido con el `velocidad.py` de entonces, hoy `pruebas_q4.py`):

| Modo | pp (tok/s) | tg (tok/s) | KV |
| --- | --- | --- | --- |
| Sin especular | ~6.300 | ~141 | 851 mil tokens (131 mil por pedido) |
| MTP 1 | ~6.400 | 182 prosa / 198 código | |
| MTP 2 | ~6.400 | 178 prosa / 216 código | |

MTP usa la cabeza BF16 de la base (`datos/q4-w4-mtp`). La aceptación es baja (68 %, 30 %,
9 % por posición con 3): la cabeza se entrenó sobre el original, no sobre la base
editada ni sobre W4. Más tokens no pagan hasta reajustarla.

**En curso: DFlash2** con el borrador de ejemplo. Arreglados al cargar: la guarda que
solo dejaba MTP y n-gramas, y el runner pedía los estados de MTP aunque el método fuera
`dflash`. Falta la primera corrida. La toma del borrador va a ser `attn_in_next` (la entrada de la atencion
de la capa siguiente en bf16, releida con la HC int8; rama `claude/qwen4-dflash-toma` 34eac512d6, que
se une antes de la fila 16 del TODO), no el tap de G4 de antes.

### Kernels que se usan hoy al servir

Sin llaves, ninguno de los propios (`sk*`). Con la candidata corren 10 (sk23bf, sk24bf,
sk40bbf solo en prefill, sk42bf, sk42bfr, sk43bf, sk46, sk47, sk51, sk55; auditoría del
07-12, por los registros del servidor: no hay perfil de la candidata). Qué está escrito,
enchufado, medido o reemplazado: el embudo de [`DECISIONES.md`](DECISIONES.md). La tabla
de abajo es la del camino sin llaves.

| Pieza | Kernel | De dónde |
| --- | --- | --- |
| Lineales W4A16 | Marlin (`MarlinLinearKernel`) | binarios de v0.29.0 |
| Expertos del MoE W4A16 | Marlin MoE (`MarlinExperts`) | binarios de v0.29.0 |
| MoE de la cabeza MTP (BF16) | Triton (`TritonExperts`) | vLLM |
| GDN, prefill | Triton/FLA | vLLM |
| GDN, decode de un token | Triton/FLA (los tres Triton; el CUDA fundido no corre en el Qwen4: auditoría del 07-12, sin perfil) | vLLM |
| GDN, verificación especulativa | **Triton/FLA**: el CUDA fundido (`fused_gdn_decode_post_conv_mtp`) calcula mal en Qwen4 y se apaga solo para `qwen4_exp` | vLLM |
| QSA e indexador | Triton del fork (`nvidia/ops/qsa.py`) | fork |
| Hiperconexión (HC) | Triton del fork (`nvidia/ops/hc.py`) | fork |
| PLE | `F.embedding` sobre FP8 en RAM fijada (UVA) | torch |
| Visión | FlashAttention 2 | vLLM |
| Muestreo | FlashInfer top-k/top-p (JIT, pide `ninja`) | flashinfer |

Qwen4 solo se sirve con el runner V2: un procesador de logits propio
(`--logits-processors`) obliga al V1 y el PLE se rompe ("PLE inputs were not
prepared", 2026-12-07); nunca se sirvió con más de un pedido (`--max-num-seqs 1`).

### Qué falta

- Simulación W4A8 (C) y el checkpoint rotado con A8; QSA en fp16; KL servida (D3).
- DFlash2: primera corrida, tap (G4), después reajustarlo contra el modelo servido.
- Kernels propios: ver el embudo de `DECISIONES.md` (los de arriba se reemplazaron o
  quedaron sin enchufar; `sk50`/`sk50b` los rehace SK-70).
- El camino de n-gramas especulativo no prepara las entradas de la PLE (no arranca).
- Un test de A1 falla por tolerancia de redondeo fp32: decide el dueño.

### W4A8 (`VLLM_Q4_A8`, 2026-12-06, kernels probados en la placa, modelo sin correr)

Qué sirve cada llave: sin llaves, `datos/q4-w4` (W4A16 sin rotar); `VLLM_Q4_HC_SK`,
`VLLM_Q4_GEMM_JUNTAS`, `VLLM_Q4_ROUTER_SK` y `VLLM_Q4_AR_MOE_I8` cambian kernels del
mismo checkpoint; `VLLM_Q4_A8=1` (con `VLLM_Q4_ROUTER_SK=1`) sirve `datos/q4-w4r`, el
rotado, con int8 en todas las int4 del tronco (`vllm/idiotsavant/a8_q4.py`; diseño y
cuentas en su cabecera). `q4-w4r` con la llave apagada se rechaza al cargar (sus pesos
son W·R).

| Familia | Quién rota e int8 | Escala |
| --- | --- | --- |
| in_proj_qkvz (+ba), qkv_proj (+index_qk), o_proj, out_proj | SK-42bf, lanzado por la lineal (`MarlinA8Q4Kernel`) | por token (por placa en o/out) |
| MoE gate_up de los 257 | SK-42bfr, que da también el bf16 rotado del router (gate·R) | por token |
| MoE down de los 257 | SK-23bf (SiLU·mul + H256 + int8) en vez de act_and_mul | por fila y placa |

Lanzamientos de lineales y MoE por capa en decode, con HC_SK + ROUTER_SK +
GEMM_JUNTAS: 7 → 10 (+2 en el GDN o la QSA, +1 en el MoE; +120 por paso). El int8 de
vLLM (sin rotar) serían +8 por capa. Lo que sigue, en
orden: (1) correr las pruebas de kernel y la batería (comandos abajo); (2) la rotación
de la entrada de cada subcapa dentro de SK-41bf (patrón "último bloque": 64 bloques
por fila, el último hace la H2048) y SK-42bfr fundido igual del lado MLP: −2; (3)
o_proj y out_proj: la norma con compuerta del GDN y el sigmoide de la QSA que escriban
el int8 rotado por placa (como SK-25 en la 27B): −2; (4) lm_head int4
(`q4-w4r/lm_head_int4.safetensors`, no lo lee nadie todavía); (5) `q4-w4r-mtp` para
mtpN; (6) prefill: medir Marlin W4A8 contra W4A16 con 2048 filas.

Enganche en la batería (lo escribe quien lleva `pruebas_q4.py`/`servir_q4.sh`,
que se están rehaciendo en `llaves_q4.py`): una fila de `LLAVES` con `--a8`,
`VLLM_Q4_A8`, sufijo `a8` y la revisión `llave_a8_q4.revisar_a8` (args log, panel,
datos, modo); y en `servir_q4.sh`, `modelo=${MODELO:-$D/q4-w4}` con `--a8` exportando
`MODELO=$D/q4-w4r` (y prendiendo `--router-sk`).

En la placa (06-12): `test_sk42bf.py` (SK-42bf, SK-42bfr y SK-23bf bit a bit con
la emulación, en grafo, sin spill) y `test_a8_q4.py` pasan. El Marlin del binario
corre s8 x uint4b8 con salida bf16, denso (error 2,7e-3 contra la simulación) y MoE
(1,5e-2 a 1,7e-2 contra el MoE bf16 rotado). Salieron dos fallas: la escala de una
fila nula de SK-23bf sale 0 por ftz (la emulación daba un subnormal; arreglada la
emulación) y las GEMM juntas con int8 daban error 1.0: con `is_a_8bit` el tile es de
32 filas de K y ocupa dos filas empaquetadas, `gemm_juntas_q4.pegar_columnas` pega
por bloque de 32 (juntas = separadas, 7,8e-3 de bf16). `gptq_marlin_repack(is_a_8bit)`
da el mismo formato que `marlin_quantize`.

Pendiente: el modelo,

    .venv/bin/python tools/idiotsavant/qwen4_looped/pruebas_q4.py base --hc-sk --gemm-juntas --router-sk --a8 --fondo

### SK-60: GEMV W4A8 de 1 a 16 filas (`VLLM_Q4_GEMV`, 2026-12-07, etapa: aislado: pierde)

Las lineales del tronco con 1 a 16 filas (decode y la verificación de DFlash2, lista y
después árbol: hasta 8; sin estado entre filas, el árbol no cambia nada aquí) van por
SK-60 (`kernels/cuda/sk60_gemv_w4a8.cu`, `vllm/idiotsavant/gemv_q4.py`, llave `--gemv`
que prende `--a8`); con más filas, SK-42bf + Marlin W4A8 como antes.

- `mma.sync.m16n8k32.s8` con las FILAS como lado M (relleno en cero): el formato
  `is_a_8bit` de Marlin (por bloque de 32 de K y tramo de 32 columnas, 512 B seguidos,
  un uint4 por lane) es justo el fragmento B de esa mma: cada palabra de pesos, con el
  nibble pasado a int8 con el −8 (`(v + 0x78787878) ^ 0x80808080`), sirve a todas las
  filas en una mma; el costo por unidad no crece con T (hasta 8 filas, la mitad de
  arriba del mosaico; 9 a 16, también la de abajo, misma mma). Advertencia de la HC
  (dp4a con reducción por fila: crece lineal con T y perdió con cuBLAS) tenida en
  cuenta: la primera versión de SK-60 de 1 a 16 filas (commit `64e24b8419`) era así y
  quedó reemplazada.
- Fragmento A de shared con paso de fila 2048 + 16 B (sin conflictos de banco). Las
  escalas de las dos columnas de salida del lane (8b + 2t, 8b + 2t + 1) son un uint4
  por grupo.
- Suma entera: int32 por grupo en la mma (cota 128·127·8), por la escala en producto
  ancho a int64 (cualquier int16), int64 entre grupos, warps y bloques con atomicAdd;
  el último de cada tramo de 32 columnas convierte una vez (`bf16(fp32(acc) · esc)`)
  y deja el espacio de trabajo en cero (va en el grafo). Determinista; contra Marlin,
  a lo sumo 1 ulp de bf16 (Marlin suma en fp32 los parciales de sus bloques).
- Prólogo: con 1 o 2 filas (m1, m2) cada bloque repite la rotación de SK-42bf (bit a
  bit) mientras vienen los pesos: un lanzamiento en vez de dos. Con 3 a 16 (q8, q16)
  SK-42bf va antes (otro lanzamiento) y el GEMV copia el int8: rotar adentro cuesta
  ~0,6–0,9 us de SM por fila (≈750 instrucciones por hilo, estimado) en CADA uno de
  los 164 bloques; con 8 filas, ~5 us, más que el lanzamiento que ahorra.
- Con la llave no hay repliegue: una lineal del tronco que se llama y que SK-60 no
  sirve (escala negativa, forma con relleno) es error de carga; la fila `llave GEMV`
  da MAL. Las chicas juntadas (in_proj_ba, index_qk_proj) no se miran.

ptxas (sm_86), registros / shared estática / bloques por SM: m1 112 /
24.800 B / 2; m2 128 / 24.800 / 2; q8 98 / 16.544 / 2; q16 112 / 33.088 / 2; sin
derrame. Contrato FP (`ptx_sin_fp.py --estricto` ok): por fila 1 cvt + 3 mul en m1/m2
(escala de SK-42bf) y por salida s64→f32, 1 mul y f32→bf16.

**Medido en la placa (2026-12-07, commit `ff98ae6cbb`, `test_sk60.py::test_tiempos_frio_tibio`,
us por llamada en frío, 16 juegos de pesos; salida en
`datos/t/kernels/sk60/placa_sk60_2026-12-07.log`): SK-60 no gana.** Pruebas: 49 pasaron (bit a bit
contra la emulación con 1 a 16 filas, contra el exacto, grafo, AR att).

| forma | T | SK-60 | SK-42bf + Marlin | Marlin solo |
| --- | --- | --- | --- | --- |
| o_proj/out_proj 2048×2048 | 1 / 2 / 4 / 8 | 10,18 / 15,32 / 11,10 / 13,58 | 10,73 / 10,52 / 10,69 / 10,53 | 7,00 (T=1) / 6,84 (T=8) |
| QSA juntas 2048×5248 | 1 / 2 / 4 / 8 | 14,42 / 20,29 / 16,23 / 19,87 | 14,43 / 14,80 / 14,91 / 14,91 | 10,76 / 10,99 |
| GDN juntas 2048×6272 | 1 / 2 / 4 / 8 | 15,95 / 21,74 / 18,73 / 21,57 | 16,20 / 16,33 / 16,55 / 16,36 | 12,15 / 12,18 |

Marlin no depende de T (1 contra 8 filas: igual). SK-42bf cuesta ~3,7–4,2 us por
lineal. El GEMV de SK-60 va a ~400 GB/s (Marlin ~530): pierde contra Marlin; la
rotación dentro de cada bloque (m2) cuesta ~5–6 us de más por fila (mucho más que
lo estimado). Causa del ancho de banda bajo sin diagnosticar. Contra el exacto:
SK-60 a medio ulp de bf16 siempre; Marlin difiere en 0 a 7 elementos de hasta
100.352, uno a 6 ulp por cancelación (exacto 0,00217, L1 2,4e5), dentro de su cota.
Decisión (coordinador, 07-12): SK-60 apagado, etapa "aislado: pierde"; `--gemv` queda
como experimento, no para servir. Lo que sigue es la rotación + int8 en el productor
(diseño abajo).

Qué haría falta para que SK-60 valga la pena (sin hacerlo): las dos cosas juntas.
1. Que su GEMV lea los pesos al menos tan rápido como Marlin (~530 GB/s medidos; hoy
   ~400). Antes, diagnosticar por qué no llega (Nsight Compute: cargas en vuelo con 2
   bloques por SM, costo de las atomicAdd int64 y del volcado del último bloque por
   tramo, cola del reparto en 164 bloques).
2. Que la entrada llegue ya rotada en int8 del productor (sin SK-42bf ni rotación
   adentro). Pero con eso Marlin también se ahorra SK-42bf, así que SK-60 solo gana si
   su GEMV solo le gana a Marlin solo (7,0 / 10,8 / 12,2 us en las tres formas,
   iguales con 1 y 8 filas). Hoy pierde por 3–4 us en las tres formas.
Si las dos no se dan, no hay caso en que convenga.

Pruebas: CPU (`test_gemv_q4_cpu.py`, `test_llave_gemv_q4.py`) y placa (`test_sk60.py`)
pasan; la batería con `--gemv` sin correr (no hace falta: queda apagado). La cuenta
previa a la medida (SK-60 a 830 GB/s, ganando ~3 us con 1 o 2 filas) quedó mal y se
borró de esta nota; está en el commit `05815247e9`.

### Diseño: rotación + int8 en el productor (para DFlash2, 2026-12-07, sin escribir)

La medida de `test_sk60.py::test_tiempos_frio_tibio` dio que SK-60 no gana con
ninguna T; la pieza para DFlash2 es quitar los lanzamientos de SK-42bf (y de
SK-42bfr) por paso haciendo la rotación H2048 + int8 por token en el kernel que ya
produce esa entrada, y dejar Marlin W4A8. Contrato común a los tres puntos:

- El productor escribe, además (o en vez) de su salida bf16, `q` int8 [T, 2048] y
  `esc` fp32 [T] con la cuenta de SK-42bf bit a bit (pasos 1–7 de
  `sk42bf_had_q8.cu`, enteros), con los signos y el `input_global_scale` de la lineal
  que consume. Hace falta la fila ENTERA de 2048 de la placa en un bloque, o un
  segundo paso: el último bloque que termina la fila (contador, como el volcado de
  SK-60) hace la rotación; la suma de la H2048 es entera, el orden no cambia nada.
- La lineal consume `(q, esc)` ya hechos: `MarlinA8Q4Kernel.apply_weights` con una
  entrada int8 adjunta (op nueva `idiotsavant::q4_a8_lineal_q8(q, esc, clave)`, que
  llama a `a8_q4.gemm_int8`); la marca va por capa al cargar, como `_q4_gemv`, y el
  modelo pasa `(q, esc)` en vez de la bf16 donde el productor los da. Apagado: nada.
- Emulación: la de `sk42bf_emu` sobre la salida bf16 del productor, bit a bit; la
  prueba es "productor fundido = productor + SK-42bf" en bits.

Puntos, dueño y estimado (sin medir; ~3–4 us por lanzamiento quitado en el grafo):

| punto | productor hoy | lineal | dueño | lanzamientos por paso |
| --- | --- | --- | --- | --- |
| entrada de la atención | `attn_hc.mix` / `combine_and_mix` (HC, SK-41bfm; `model.py:367-372`) | in_proj_qkvz (GDN) o qkv_proj (QSA), juntadas | `wt/hc-a8` | 40 |
| entrada del MoE | `mlp_hc.combine_and_mix` (`model.py:385-387`) → SK-42bfr (int8 y bf16 rotada para el router) | expertos y router | `wt/hc-a8` (la HC) con w4 (SK-42bfr) | 40 |
| salida del GDN | norma con compuerta (SK-70 en `wt/micro`, `gdn_juntas.py:62`) | out_proj | `wt/micro` | 30 |
| salida de la QSA | `flat_output * sigmoid(gate)` (Triton fundido, `qsa.py:437-440`) | o_proj | w4: SK-61bf (escrito, ver abajo) | 10 |

Total: hasta ~120 lanzamientos por paso, ~0,4 ms de 11,5 (estimado). El de la QSA es
el único dentro de esta rama; los de la HC y el GDN van con su dueño. Sin tocar sus
archivos desde aquí.

### SK-61bf: compuerta de la QSA + H2048 + int8 (`VLLM_Q4_QSA_SIG`, 2026-12-07, kernel medido en la placa, modelo sin correr)

`kernels/cuda/sk61bf_sig_had_q8.cu`, `vllm/idiotsavant/sig_q4.py`, llave `--qsa-sig`
(prende `--a8`). Con A8, la salida de la QSA hacía `attn * sigmoid(gate)` (Triton de
Inductor) y o_proj lanzaba SK-42bf; SK-61bf hace las dos cosas en un lanzamiento y
o_proj sigue con el mismo Marlin W4A8 y la misma suma entre placas
(`sig_q4.o_proj`, copia del final de `RowParallelLinear.forward`). Un lanzamiento menos
por capa QSA (10 por paso), con cualquier cantidad de filas.

- Forma: TP=2, a y gate bf16 [T, 2048] por placa (filas con paso), int8 + escala fp32;
  cualquier T (un bloque de 256 hilos por fila, como SK-42bf; pensado para 1 a 8); sin
  estado; sin barreras de grilla.
- Cuenta: paso 0 `x = bf16_rn(fp32(a) · rec_det(1 + exp_det(−gate)))` (exp_det y
  rec_det de SK-41bf, solo IEEE, emulables) y después los pasos 1–7 de SK-42bf bit a
  bit. Emulación `sk61bf_emu.py`. Contra el exacto, x a lo sumo 1 ulp de bf16 (en CPU,
  0 de 16.376 distintos del redondeo del exacto); con gate < −80 la sigmoide queda en
  sig(−80) ≈ 1,8e−35 (recorte de exp_det): error absoluto < 2e−35·|a|. Contra Inductor
  (`test_sk61bf.py::test_contra_inductor`, sin correr) se espera a lo sumo 1 paso de
  int8 en pocos elementos.
- ptxas: 48 registros, 8.256 B de shared, sin derrame. Contrato FP (`--estricto` ok):
  PTX aritmética 187, conversión 25, movimiento 15; SASS 171 / 25.
- Sin repliegue: una capa QSA del tronco cuyo o_proj no es W4A8, va por SK-60, tiene
  otro ancho o no tiene compuerta es error de carga; fila `llave QSA sig` MAL. El MTP
  no se toca (se informa cuántas).

Estimado (sin medir): SK-61bf ≈ SK-42bf (~4 us; el paso 0 son ~23 operaciones FP por
elemento y una carga más de 4 KB por fila) y se quita el Triton (~2–3 us en grafo):
~25 us por paso. Pruebas: CPU (`test_sig_q4_cpu.py`, `test_llave_qsa_sig_q4.py`)
pasan; placa (`test_sk61bf.py`: bit a bit, grafo, contra Inductor, tiempos con 1, 2,
4 y 8 filas; fuente `sk61` de `tiempos_q4.py`) corrió; la batería
(`pruebas_q4.py base --router-sk --a8 --qsa-sig --fondo`) sin correr.

**Medido en la placa (07-12)** (commit `3f94f33b5d`, las dos 3090, `PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s --confcutdir=tests/idiotsavant -p no:cacheprovider tests/idiotsavant/test_sk61bf.py`, salida `datos/t/kernels/sk60/placa_sk61bf_2026-12-07.log`):
9 pasan; contra Inductor con 1, 8 y 300 filas, 0 distintos en x, en int8 y en la
escala (mejor que el paso de int8 que se esperaba). En grafo, us: 1 fila SK-61bf 4,53 |
Inductor + SK-42bf 5,29 | SK-42bf solo 4,15; 8 filas 4,56 | 5,38 | 4,19. Ahorra ~0,8 us
por capa QSA (~8 us por paso con 10 capas), no los ~25 estimados: el Triton de la
compuerta costaba ~1,1 us en grafo, no 2–3.

### B (MoE en dos lanzamientos): la cuenta dice que no (2026-12-07, sin escribir)

Hoy con A8, por capa MoE y placa (`datos/t/tiempos`, 06-12, T = 1, grafo): SK-42bfr
4,1 + router SK-43bf 9–10 + Marlin MoE gate_up 12,4 + SK-23bf 2,3 + Marlin MoE down
8,4 + moe_sum 2,4 ≈ 40,6 us, 6 lanzamientos. Pesos por experto y placa: gate_up
2048×512 int4 = 512 KB, down 256×2048 = 256 KB; con T = 1, 9 expertos = 6,9 MB (Marlin
MoE a ~330 GB/s contando su costo fijo).

B haría gate_up + SiLU + H256 + int8 en un lanzamiento (el último bloque de cada
experto y fila, por contador) y down + la suma de los 9 slots en otro, con mma s8 como
SK-60. Con lo medido de SK-60 (~400 GB/s en la forma grande, ~300 en 2048×2048; Marlin
~530 en la grande):

| T | expertos distintos (al azar) | MB por capa | hoy, solo lo que B reemplaza | B a 300–400 GB/s + 2 × ~2 us |
| --- | --- | --- | --- | --- |
| 1 | 9 | 6,9 | 25,5 us (Marlin ×2, SK-23bf, moe_sum) | 21–27 us |
| 8 | ~58 (DFlash2 con borradores parecidos: menos) | ~45 | Marlin MoE con T = 8 sin medir | ~115–150 us |

Con T = 1 empata dentro del error de la cuenta (lo que gana son los 2 lanzamientos que
quita, ~4,7 us). Con T = 8 (lo de DFlash2) manda el ancho de banda: los bytes crecen
con los expertos distintos y la mma s8 que logré lee ~25 % más lento que Marlin, así
que pierde decenas de us por capa si Marlin MoE llega a su ancho de banda denso. No se
escribe. Lo que sí conviene, sin tocar Marlin MoE:

1. SK-42bfr dentro del productor (la HC, fila "entrada del MoE" del diseño de arriba,
   `wt/hc-a8`): −1 lanzamiento, ~4 us.
2. D: la suma de los 9 slots dentro de la suma entre placas (SK-24bf lee c3 [T, 9,
   2048] y suma slots y placas en un paso): −1 lanzamiento (moe_sum, ~2,4 us). Rama w4
   (`ar_q4.py`).
3. El router (SK-43bf, 9–10 us por 1 MB de pesos bf16) es el paso más lento fuera de
   Marlin: revisar por qué (a 530 GB/s serían ~2 us).

Para cerrar la duda con T > 1 hace falta medir Marlin MoE W4A8 (`a8_q4.moe_nucleo`)
con 1, 2, 4 y 8 filas y pesos fríos (prueba sin escribir).

### D: suma de los 9 slots dentro de la suma entre placas (`VLLM_Q4_SUMA_SLOTS`, 2026-12-07, kernel medido en la placa, modelo sin correr)

SK-24bfs (`kernels/cuda/sk24bfs_ar_slots.cu`, `vllm/idiotsavant/suma_slots_q4.py`,
llave `--suma-slots`, pide A8 y `--ar-moe-i8`): con menos de 64 filas, la op del MoE
A8 (`idiotsavant::q4_a8_moe_ar`) deja los 9 slots sin sumar (`moe_nucleo(...,
sumar=False)`) y SK-24bfs los suma (fp32 en orden desde 0, `add.rn.f32` sin FTZ, como
`moe_sum` compilado sin fast-math) y suma entre placas con el protocolo de SK-24bf
(mismas ranuras y época de `ar_q4`): un lanzamiento menos por capa MoE (`moe_sum`,
~2,4 us en el perfil del 06-12; 40 por paso, ~0,1 ms, estimado). Los mismos bits que
hoy (emulación `sk24bfs_emu.py`; la prueba de la placa compara contra `moe_sum` +
SK-24bf). Con 64 filas o más, moe_sum + SK-24bf/i8 como sin la llave. El decoder pierde
`q4_ar_moe` en esas capas (la suma ya va adentro). Sin P2P: error (no hay repliegue).
FP: 72 add + 4 cvt + 4 sumas bf16x2 por vuelta, `--estricto` ok, 46 registros.
Pruebas CPU pasan.

**Medido en la placa (07-12)** (commit `3f94f33b5d`, las dos 3090, `PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s --confcutdir=tests/idiotsavant -p no:cacheprovider tests/idiotsavant/test_suma_slots_q4.py`, salida `datos/t/kernels/sk60/placa_suma_slots_2026-12-07.log`):
7 pasan; 0 distintos de hoy (moe_sum + SK-24bf) con 1, 2, 4, 8 y 63 filas en los dos
rangos, también en grafo. us por capa en grafo (rango 0; el 1 igual a 0,02): 1 fila
hoy 8,95 / SK-24bfs 7,67; 2 filas 9,32 / 8,22; 4 filas 10,32 / 9,02; 8 filas 12,34 /
11,29. Ahorra 1,0–1,3 us por capa MoE (~0,05 ms por paso en 40 capas; se estimaban
~2,4 us).

### Router de 1 a 8 filas: SK-43bfm (`VLLM_Q4_ROUTER_M`, 2026-12-07, kernel medido en la placa, modelo sin correr)

**Dónde se va el tiempo de SK-43bf** (medido el 06-12 por fases, us con 1 / 9 / 36
filas: fase 1 3,9 / 10,3 / 26,7; fase 2 +3,0 / +11,1 / +15,9; fase 3 +1,9 / +2,6 / +9,2;
total 8,8 / 24,0 / 51,8). Piso: 1,05 MB de pesos del router a ~700 GB/s ≈ 1,5 us más
el lanzamiento (~2 us). Con 8 filas la grilla es (33, 2): los pesos se leen 2 veces y
cada uno de los 264 warps relee de la L2 las filas de x de su grupo (~8 MB de lecturas
de L2 con 8 filas); la fase 2 hace las filas de su grupo una tras otra, cada una con
el top-8 por conteo de rangos (64 LDS.128 por hilo, ~256 KB de shared por fila,
~1,2 us), 3 barreras y la cadena exp/rec; y hay un segundo traspaso por contador a la
fase 3.

**SK-43bfm** (`kernels/cuda/sk43bfm_router.cu`, copia aparte; SK-43bf no se toca):
grilla (33, 1), hasta 8 filas. Fase 1: las filas de x una vez a shared (`s_x[8][288]`
con relleno), los pesos una vez, el mismo orden de sumas que SK-43bf; un solo contador.
Fase 2: una fila por warp (256 claves, 8 por hilo), top-8 en 8 vueltas de máximo por
warp (`shfl_xor` + ballot, el menor índice en empates como SK-43bf), y las mismas
cuentas de pesos y compuerta. Fase 3 en el mismo bloque (copia de la de SK-43bf).
Mismas salidas bit a bit por construcción (claves únicas → el mismo orden de los 8);
falta verlo en la placa. FP: `aritmetica=654 conversion=4 movimiento=13` (PTX y SASS),
`--estricto` ok, 94 registros, 46.932 B de shared, sin derrame. **Estimado**, sin
medir: ~7-8 us con 8 filas (hoy 22,8 por capa en el perfil dflash) y ~6 con 1 (hoy
8,8): ~15 us x 40 capas ≈ 0,6 ms por paso de verificación. Cableado: `moe_q4.router_sk`
con `VLLM_Q4_ROUTER_M` (pide `VLLM_Q4_ROUTER_SK`; el kernel se compila al cargar, si
no, error), llave `--router-m`, fila `llave router M`. Pruebas CPU pasan;
`test_sk43bfm.py` corrió.

**Medido en la placa (07-12)** (commit `3f94f33b5d`, las dos 3090, `PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s --confcutdir=tests/idiotsavant -p no:cacheprovider tests/idiotsavant/test_sk43bfm.py`, salida `datos/t/kernels/sk60/placa_sk43bfm_2026-12-07.log`):
16 pasan: bit a bit con la emulación de SK-43bf (1, 2, 3, 5 y 8 filas, bloque 8 y 16),
con empates y la fila de ceros, igual a SK-43bf con las mismas entradas, 50 lanzamientos
y grafo. us por llamada en grafo con 16 routers fríos, SK-43bfm / SK-43bf: 1 fila
7,88 / 9,36; 2 filas 8,40 / 12,96; 4 filas 9,73 / 20,35; 8 filas 12,70 / 21,29. Peor que
lo estimado (7–8 us con 8 filas): ahorra 8,6 us por capa con 8 filas (~0,34 ms por paso
de verificación en 40 capas) y 1,5 us con 1.

### Expertos del MoE A8 con 1 a 8 filas (2026-12-07, medido en la placa)

`test_moe_a8_filas.py` (fuente `moe8` de `tiempos_q4.py`): el dato que falta para el
costo de los expertos en la verificación (1,74 ms por paso en el perfil dflash) y para
saber si juntar filas que comparten experto ayudaría: con 1, 2, 4 y 8 filas y pesos
fríos, el MoE A8 entero contra solo los 2 Marlin + SK-23bf, con filas distintas y con
las T filas iguales (los mismos 9 expertos: lo más que puede dar juntar). Si con 8 filas
iguales cuesta casi lo de 1, el costo es leer pesos y juntar filas sirve en la medida en
que los borradores compartan expertos; si cuesta lo de 8 distintas, el Marlin no
aprovecha el bloque y no.

**Medido en la placa (07-12)** (commit `3f94f33b5d`, las dos 3090, `PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s --confcutdir=tests/idiotsavant -p no:cacheprovider tests/idiotsavant/test_moe_a8_filas.py`, salida `datos/t/kernels/sk60/placa_moe8_2026-12-07.log`),
us por llamada en grafo, 4 capas frías:

| T | MoE A8 entero | 2 Marlin + SK-23bf, filas distintas | ídem, filas iguales |
|---|---|---|---|
| 1 | 40,60 | 24,33 (9 expertos) | 24,37 (9) |
| 2 | 50,33 | 30,43 (17) | 25,88 (9) |
| 4 | 72,27 | 44,60 (32) | 28,92 (9) |
| 8 | 97,79 | 69,45 (59) | 30,91 (9) |

El costo es leer pesos: ~0,9 us por experto distinto de más ((69,45 − 24,33) / 50), y
con 8 filas iguales cuesta casi lo de 1 (+6,6 us). Juntar filas que comparten experto
ya lo hace el Marlin (el bloque); lo que se puede ganar depende de cuántos expertos
compartan de verdad los borradores de la verificación, no del kernel.

### Suma de la atención del decode por P2P (`VLLM_Q4_AR_ATT`, 2026-12-07, bit a bit con NCCL en la placa; modelo sin correr)

Por qué no se graba hoy un kernel propio: la suma de `o_proj`/`out_proj` (y de toda
`RowParallelLinear`) entra por PN120 (`linear.py:1768-1777` → `ar_int8._impl`); con
menos de 512 filas prueba PN152 (`ar_p2p`), que solo sirve fp16
(`ar_p2p.py:112-115`): el Qwen4 es bf16 y cae a `tensor_model_parallel_all_reduce`,
donde el custom AR de vLLM se saltea durante la captura por el parche B3
(`custom_all_reduce.py:411-414`). Queda NCCL (~11 us por suma en el perfil).

Con la llave (`--ar-att`), desde el 07-12 del lado del Qwen4 (`vllm/idiotsavant/placas_q4.py`;
`ar_int8.py`, que usa el 27B, volvió a ser el de la base): al cargar, `placas_q4.al_cargar`
arma el P2P de `ar_q4` (si no se arma: error de carga y fila MAL, sin repliegue a
NCCL), pone `reduce_results = False` en o_proj y out_proj de cada capa del tronco (el MTP
no) y marca el decoder (`q4_ar_att`); el decoder suma la salida de la atención con el op
`vllm::idiotsavant_q4_ar_att`: menos de 64 filas bf16 por `ar_q4.all_reduce_exacto`
(SK-24bf, la suma bf16 exacta del MoE; 6,6 us en el perfil), y si no, el camino de
RowParallelLinear (PN120 o NCCL). Apagada: `q4_ar_att` en False, la rama no se traza
(misma lista de ops) y nada toca la lista ni la huella de la compilación
(`test_ar_att_q4_cpu.py`). El P2P es el mismo de `--ar-moe-i8` (mismo protocolo de
época: las dos placas llaman en el mismo orden).

Para la unión: **una sola función del Qwen4 para sumar entre placas**,
`placas_q4.sumar(lin, y)` (el final de `RowParallelLinear.forward`: PN120 o NCCL, nada
si `reduce_results` es False). La usan `sig_q4.o_proj` (SK-61bf) y la tiene que usar
`gdn_sk70_q4.out_proj_q8` de `wt/micro` en vez de su copia de la reducción; con
`--ar-att` las dos devuelven la parte sin sumar y suma el decoder. Con 2 placas la suma es un solo redondeo de a+b
(conmutativo): tiene que dar los mismos bits que NCCL. **Medido en la placa (07-12, las
dos 3090, commit `ff98ae6cbb`, el kernel; el gancho de entonces estaba en `ar_int8`; vuelta a correr el 07-12 con el commit `3f94f33b5d`, ya con la suma en `placas_q4`: 6 pasan, salida `datos/t/kernels/sk60/placa_ar_att_2026-12-07b.log`):** `test_ar_att_q4.py` da 0 elementos distintos de NCCL
y de la suma de torch en los dos rangos con 1, 2, 7 y 63 filas de 2048 y 5 de 192, y
lo mismo grabado en un grafo CUDA y repetido 3 veces (corrida junto con
`test_sk60.py`: 49 pasaron en 13 s). Comando: `PATH=/usr/local/cuda/bin:$PATH
.venv/bin/python -m pytest -q -s --confcutdir=tests/idiotsavant -p no:cacheprovider
tests/idiotsavant/test_sk60.py tests/idiotsavant/test_ar_att_q4.py`; salida en
`datos/t/kernels/sk60/placa_sk60_2026-12-07.log`. Afecta solo a o_proj y out_proj del tronco (antes: a toda RowParallel con menos de 64
filas, también el MTP y el 27B pasaba por el gancho). Apagada: `ar_int8._impl` como siempre (el 27B no
pone la variable). Estimado (sin medir): ~4,5 us × 40 sumas ≈ 0,18 ms por paso.

### Simulación de `q4-w4r` contra `q4-w4` (2026-12-06, `simular_w4a8.py`)

Las dos contra `datos/t/ref_ed.npz` (bf16 editado, 16 x 4095 pos, top-20), sobre
`q4-base`. c2r = `q4-w4r` (W4 rotado + A8 + KV int8 rotado); d1 = `q4-w4` (W4 sin
rotar, activaciones y KV bf16). Tabla: `datos/t/sim/comparacion_c2r_d1.tsv`.

| | KL todo | top-1 acuerdo | NLL | ppl | top-1 = real |
| --- | --- | --- | --- | --- | --- |
| c2r | 0,425 | 0,876 | 3,704 | 40,6 | 0,595 |
| d1 | 0,488 | 0,863 | 3,636 | 37,9 | 0,598 |

La NLL de la referencia es 3,706. Solapamiento del indexador: c2r 0,989–0,993, d1
0,980–0,991. KL de d1 por posición: mediana 0,012, p90 1,13, p99 8,7; el 10,9 % de
las posiciones con KL > 1 lleva el 83 % de la media. No es la G1 (sin máscara de
asistente). Varios factores cambian a la vez; c2r no guardó KL por posición.

### Simulación contra servido (2026-12-07, `q4-w4r368`, calib.eval 16 ventanas)

KL recortada (top-20) contra `ref_ed32` (referencia fp32), pareada por ventana con el
servido de K1 (`servido_base+router_sk+kv_int8+a8+q4-w4r368+calib.eval.npz`); tablas
en `datos/t/sim/kl_ref_ed32_servido_r368_srv.txt` y `kl_ref_ed_servido_r368_srv.txt`.

| brazo | respuesta | solo texto | todas |
| --- | --- | --- | --- |
| servido (K1) | 0,0380 | 0,0560 | 0,343 |
| simulación r368 | 0,0288 | 0,0357 | 0,330 |
| simulación r368 `--a8-servido --atencion-bf16` | 0,0279 | 0,0349 | 0,325 |
| simulación como se sirve − servido | −0,0101 ± 0,0012 (16/16) | −0,0210 ± 0,0015 (16/16) | −0,018 ± 0,004 |

Contra `ref_ed` (bf16) da lo mismo (respuesta −0,0104 ± 0,0012). Lo que queda:

- El servido es tan preciso como torch bf16 con los mismos W4, capa por capa
  (`capas_q4`: vllm ≈ w4_16 en cada capa y en los logits).
- La simulación es ~0,01 optimista en respuesta contra el servido (~0,02 en solo texto).
- Ni las escalas int16 de Marlin W4A8 por placa (`--a8-servido`) ni la atención en bf16
  (`--atencion-bf16`) lo explican: el brazo como se sirve queda igual o mejor.
- Sin emular: la atención entera de sk46 (KV int8), el kernel FLA del GDN y los kernels
  servidos de la HC y del PLE.
- Con A8 algunas escalas de `in_proj_a` de las capas 0 y 1 quedan en cero (b y a son un
  solo tensor al servir y las de a son diminutas contra el máximo de b); están en el
  brazo como se sirve y no se ve que cuesten.

Causa (2026-12-07): el lm_head. Las simulaciones tenían el lm_head en bf16 (`--lm-head`
por defecto) y el servidor usa PN139 (RTN int4 g128 con entrada int8, `lm_head_int4.py`).
Con `simular_w4a8.py --lm-head-variantes` (el final recalculado en CPU desde el estado de
la última capa de `hc_r368_a8kv8*`) y la recortada contra el servido de K1, por ventana,
error entre ventanas, ventanas con menos de 16:

| texto | sim bf16 − servido, respuesta | sim int4a8 − servido, respuesta | ídem solo texto (bf16 → int4a8) |
| --- | --- | --- | --- |
| calib.eval (nebius) | −0,0089 ± 0,0016 (15) | +0,0009 ± 0,0014 (7) | −0,0203 ± 0,0030 → −0,0009 ± 0,0025 |
| eval_27b | −0,0120 ± 0,0024 (15) | −0,0022 ± 0,0019 (9) | −0,0163 ± 0,0035 → −0,0019 ± 0,0025 |
| eval_charla | −0,0163 ± 0,0015 (15) | +0,0001 ± 0,0009 (9) | igual (la máscara de texto es la de respuesta) |

Con el lm_head como se sirve la distancia queda en el ruido: el lm_head explica entre
~80 % (27B) y ~100 % de ella. Lo que cuesta el lm_head servido (pareado contra bf16, en
respuesta): +0,0100 ± 0,0010 / +0,0100 ± 0,0010 / +0,0166 ± 0,0011 (0, 1 y 0 ventanas
de 16 con menos); en solo texto +0,0199 / +0,0146. El lm_head int8 RTN por fila cuesta
+0,00002 / +0,00004 / +0,00013. Decisión: el lm_head del Qwen4 se sirve en bf16
(`--lm-head-bf16`, `VLLM_Q4_LM_HEAD_BF16=1`).

Servido con `--lm-head-bf16` (2026-12-07, todos los interruptores, `q4-w4r368`, 16
ventanas por texto; la fila `lm_head` del panel, leída del objeto cargado en los dos
rangos: `ParallelLMHeadQ4Bf16`, `UnquantizedEmbeddingMethod`, peso [124160, 2048] bf16,
PN139 no). KL recortada de respuesta (solo texto) y pareadas por ventana:

| texto | respuesta (texto) | − la misma sin la llave | sim bf16 − servido |
| --- | --- | --- | --- |
| calib.eval | 0,0272 (0,0338) | −0,0107 ± 0,0011, 16/16 mejor (texto −0,0212 ± 0,0030) | +0,0015 ± 0,0013 |
| eval_27b | 0,0313 (0,0288) | −0,0086 ± 0,0016, 15/16 (texto −0,0128 ± 0,0073) | −0,0019 ± 0,0016 |
| eval_charla | 0,0333 (igual) | −0,0157 ± 0,0012, 16/16 | −0,0000 ± 0,0006 |

La simulación con el lm_head bf16 queda a la par del servido: la distancia de ~0,01 era
el lm_head. Costo en memoria (registros): carga del modelo 11,18 GiB por placa contra
10,83 (+0,35 GiB, lo que pesa el bf16 [124160, 2048] contra el int4 g128 con sus
escalas: 0,474 contra 0,122 GiB); memoria para KV 8,33 GiB contra 9,02 (−0,69: la otra
mitad sale del pico de la pasada de perfilado, sin aislar) y 1.407.599 tokens contra
1.523.474 (−115.875, −7,6 %). Velocidad (batería `base`, mismos interruptores, sin
`marlin_s16`): prosa 156,5 tok/s y 6,39 ms/paso (prefill 2816 tok/s), código 156,0 /
6,41 (3293), 10k prefill 8573 tok/s y decode 154,3 / 6,48 ms; sin la llave 170,4 / 5,87
y 10k 8624 / 168,6: el lm_head bf16 cuesta ~0,5 ms por paso de decode (−8 %) y nada
medible en prefill.

**`marlin_s16` (PN130) compilado** (no lo estaba en este árbol: `build/` no va a git y
todos los registros del 06-12 y 07-12 decían `falta=3`; se arma con el comando de
`COMO_PROBAR.md` en ~32 s). **Corrección (07-12, leyendo el código, sin traza):** en el
Qwen4 el kernel de la extensión NO corre en los GEMM densos W4A8: `a8_q4.gemm_int8`
llama a `ops.marlin_gemm` de vLLM directo (`vllm/idiotsavant/a8_q4.py:381`) y no pasa
por `apply_gptq_marlin_linear`, que es donde se elige `_g130.marlin_gemm`
(`marlin_utils.py:753-755`); el MoE fundido tampoco. Lo único de PN130 que toca el
camino del Qwen4 es: `procesar_escalas` (`marlin_s16.py:139`, llamado desde
`marlin_act_int8_process_scales`, `marlin_utils.py:492-493`, que usa
`MarlinLinearKernel.process_weights_after_loading`, `mixed_precision/marlin.py:167`):
normaliza por `|s|.max()` y conserva el signo; y `positivizar` (PN125,
`marlin_w4a8_escalas.py:78-83`), que con la extensión no corrige las escalas negativas.
Si un checkpoint trajera escalas de grupo negativas, el Marlin de vLLM las leería sin
signo y daría basura; con escalas positivas (GPTQ propio) todo es igual con o sin la
extensión, que cuadra con la calidad igual de abajo. El kernel de la extensión sí
corre en el lm_head servido como PN139 con entrada int8 (`lm_head_int4.py:152`, por
`apply_gptq_marlin_linear`), no con `--lm-head-bf16`. Falta verificarlo con una traza
(nombres de kernel en el perfil) y contar escalas negativas en q4-w4r (`gemv_q4.al_cargar`
las cuenta por rango con `--gemv`). Lo que sigue se escribió creyendo que todos los
GEMM densos W4A8 iban por su kernel; los números valen, la atribución no.
 Mismos interruptores y `--lm-head-bf16`:
decode igual (prosa 156,3 / 6,40 ms, código 156,0 / 6,41, 10k 154,2 / 6,48), 10k
prefill 8541 (igual). Calidad, pareada por ventana contra la corrida sin la extensión
(con − sin, KL recortada; ventanas en que da menos):

| texto | respuesta | solo texto | todas las posiciones |
| --- | --- | --- | --- |
| calib.eval | −0,0001 ± 0,0008, 9/16 | −0,0007 ± 0,0024, 10/16 | +0,0045 ± 0,0044 |
| eval_27b | +0,0016 ± 0,0023, 6/16 | +0,0009 ± 0,0043, 5/16 | −0,0060 ± 0,0034 |
| eval_charla | +0,0000 ± 0,0005, 5/16 | (igual) | +0,0001 ± 0,0022 |

Todo dentro de un error estándar: la extensión no cambia la calidad de forma medible.
Compilada, se carga sola (no hay interruptor; la fila `marlin_s16` del panel lo dice)
y con ella `positivizar` no toca los pesos al cargar.

**El pp de ~1.500 tokens de todas las filas de `pruebas.tsv` hasta el 07-12 no sirve
para comparar**: se medía en frío, sin calentamiento, y con la misma configuración dio
~2.800–3.400 en unas corridas y ~4.300–6.000 en otras (06-12 21:00 2757 contra 21:45
5111, sin `--a8` ni `marlin_s16`; 07-12 12:29 2816 contra 12:35 5727) mientras `pp_10k`
(calentado) no se movió. El ×2 de la corrida con `marlin_s16` no es de la extensión.
La primera versión del arreglo calentaba con el mismo prompt (2899245fbe): prosa
calentamiento 0,26 s y pp 8577, código 0,25 s y 8550, 10k 8610. Ese 8.5k puede esconder
un costo que depende del contenido (filas PLE por n-grama en la RAM del host, leídas
por UVA: TLB de la GPU e IOMMU, L2), así que desde ahora el calentamiento de las tres
filas es otro documento del mismo tipo y del mismo largo en tokens, y
`pp_calentamiento` guarda su pp (primer pedido de cada largo). Con eso (973e037b47):
prosa calentamiento 0,29 s y pp 8594, código 0,25 s y 8557, 10k 1,29 s y 8576. El
contenido no importa; el primer pedido de cada largo sigue costando ~0,1 s más, también
el de código (1506) después de prosa (1502). Si el costo es por largo exacto, el
prefill corto de uso real (cada prompt de otro largo) es ~5.500 tok/s y no 8.600: lo
mide la fila `largos nuevos` (`COMO_PROBAR.md`).

Corrida con esa fila y el registro detallado de compilaciones (3c12cbc5ef,
`--jit-detalle`): largos nuevos sin calentar 1403 → 7.763 tok/s, 1611 → 8.116, 1789 →
8.488, y 1403 otra vez 8.056. Los tres primeros caen en una recta de tiempo al primer
token con un **fijo por pedido de 0,072 s** y 12.800 tok/s marginales (residuos ≤ 1 ms):
el pp sube con el largo por ese fijo, **no hay costo por largo exacto** (la repetición
de 1403 sale 7 ms más rápida, ~4 %). Los pedidos medidos de 1,5k (0,175 s) quedan ~14 ms
debajo de esa recta (un pedido de 1502 de largo nuevo daría ~7.950). Compilaciones
después del arranque (6 por rango, las mismas en los dos): en la primera pregunta de
coherencia `layer_norm_fwd_kernel` y `_qsa_mqa_paged_kernel`; en el **calentamiento de
prosa** (primer prefill largo) `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`,
`_expand_qsa_indices_kernel` y otra variante de `_qsa_mqa_paged_kernel` (mismas
constantes; difiere en la especialización de argumentos que el registro corta); en el
calentamiento de 10k otra de `_qsa_mqa_paged_kernel` (`TILES_PER_PROG=1`). **En el
calentamiento de código y en los largos nuevos, ninguna.** El extra del primer pedido
de prosa (0,26 s; pp de calentamiento 5.801) y del de 10k (1,29 s; 7.654) se explica por
esas compilaciones; el del de código (0,25 s; 5.954, ~0,064 s sobre la recta) no: no
compila nada y el largo nuevo no cuesta. Lo único distinto antes de ese pedido es la
relectura de la consistencia (1802 tokens con `prompt_logprobs`); sin verificar.

### Configuración candidata del 07-12

Todos los interruptores de velocidad y `--lm-head-bf16`, con `marlin_s16` compilada
(`pruebas_q4.py base --a8 --kv-int8 --hc-int8 --gemm-juntas --ar-moe-i8 --ple-sk
--lm-head-bf16 --modelo DATOS/q4-w4r368`; `--hc-int8` prende `--hc-sk` y `--a8` el
router):

| medida | valor |
| --- | --- |
| KL de respuesta (calib.eval / eval_27b / eval_charla) | 0,0271 / 0,0329 / 0,0334 (sin `marlin_s16` 0,0272 / 0,0313 / 0,0333: diferencia dentro del ruido) |
| decode | 156,5 tok/s, 6,39 ms por paso (prosa); 10k 154,7 |
| prefill tibio | ~8.600 tok/s a 1,5k (8.594 / 8.566) y a 10k (8.609) |
| prefill de largo nuevo, sin calentar | 7.763–8.488 tok/s (1403–1789 tokens): 0,072 s fijo por pedido + 12.800 tok/s |
| primeros pedidos largos de la sesión | ~0,1 s más (compilaciones de Triton del primer prefill largo y del primero de 10k) |
| KV | 1.407.599 tokens (8,33 GiB por placa) |

**Todo `pp_prosa` / `pp_codigo` de `pruebas.tsv` anterior al 07-12 12:48 no vale**: se
midió en frío, con el primer prefill largo de la sesión y sus compilaciones adentro.

### lm_head int8rg servido (`--lm-head-int8`)

`VLLM_Q4_LM_HEAD_INT8=1` (`lm_head_int8_q4.py`) sirve `q4-w4r368-cabeza/lm_head_int8rg`
(W R con la H2048 de A8, GPTQ int8 con escala fp32 por fila; en simulación a la par de
bf16) con camino entero: SK-42bf (la misma de A8: bf16 → H2048 con signos → int8 por
token) y SK-56 (kernel nuevo, `sk56_cabeza_i8.cu`: mma.sync m16n8k32 s8, acumulador
s32; flotante solo el epílogo: s32 → fp32, dos productos y bf16, con contrato
`PTX-FP`/`SASS-FP`). En este árbol no había W8A8: Marlin solo lleva entrada int8 con
pesos de 4 bits, `marlin_s16` es W4A8 y `cutlass_scaled_mm` no está compilado. Peso por
placa 242,5 MiB + 0,5 de escalas; el bf16 se libera al cargar. Contra el simulador: la
salida de SK-56 es la de su cuenta, bit a bit con la emulación; el int8 de la entrada
(punto fijo de SK-42bf) difiere del fp32 del simulador en 1 en ~1 de cada 10⁴ elementos
(`test_lm_head_int8_q4_cpu.py`, `test_sk56.py`). Pendiente: fundir la rotación y el
int8 en el mezclador final de la HC (SK-55 con C = 256) para ahorrar el lanzamiento de
SK-42bf; las corridas de velocidad y de calidad.

El registro de PN139 (`logging.getLogger("idiotsavant.pn139")`) no aparece en el del
servidor sin que se sepa por qué; la fila `lm_head` lo reemplaza mirando el objeto.

### HC con entrada entera (`--hc-a8`, SK-81, 2026-12-07)

`--hc-int8` sirvió la variante `w8fh` (pesos int8, activación en flotante) por un error
de elección. La receta prevista es la de activación entera del estudio HC int8:
`w8a8h16`, que va con `--hc-a8` (`VLLM_Q4_HC_A8=1`, pide `--hc-int8`). Sufijos de las
variantes del estudio: `w8` pesos int8 por fila; `a8` xn int8 por token (por defecto una
escala por stream, 4 por token); `h` Hadamard con signos en las dos proyecciones (pesos
rotados al cargar, la activación al vuelo); `16` la activación de up (`a = silu(z/4)`)
en int16 en vez de int8; `t` una sola escala de xn para los 8.192 del token. Se toma
`w8a8h16`: `w8a8h` (a en int8) da más error de entrada (mediana 7,3e-3 contra 5,8e-3) y
`w8a8h16t` más cambio de compuertas (máx. 0,24 contra 0,13); con una escala por stream
cada bloque cuantiza su stream sin esperar a los otros.

- Un solo kernel para la receta: SK-81 (`sk81_hc_lectura_a8_filas.cu`), de 1 a 16 filas.
  Con 17 o más filas (prefill) va el camino bf16 de hoy, y se anota. Apagada (`--hc-a8` sin
  prender) no cambia nada: el despacho mira una bandera que fija `al_cargar`.
- Historia de SK-80: era la lectura de 1 fila, copia de SK-55, con la grilla
  persistente de 128 bloques y barrera con tope, aviso al host e hilo centinela.
  - Medida en la placa: 16,4 / 15,2 us (frío / tibio) con T=1. SK-81 da 15,7 / 13,2 con
    T=1, sin barreras.
  - Se borró el 2026-12-07 con aprobación del dueño: archivo, camino en
    `hc_int8_q4.py`, barrera, aviso, centinela, `ErrorHcA8`, builds de ablación y
    pruebas. El último commit que lo contiene es e23a65a731.
  - SK-53/54/55 (receta `w8fh`, la que sirve hoy la candidata) no se tocan. Se retiran
    cuando SK-81 esté medido en el modelo.
  - La fila `barreras` de `pruebas_q4.py` queda para SK-55.
- Especificación bit a bit: `tools/idiotsavant/qwen4_looped/sk81_emu.py` (antes
  `sk80_emu.py`; la función `sk81` con T filas). Contra la receta del estudio da el mismo
  error contra fp32 (pruebas de CPU).
- SK-53/54/55 tienen ahora su contrato PTX-FP/SASS-FP declarado en el comentario. El PTX
  sale igual que antes.
- Falta: la KL de punta a punta con `--hc-lectura w8a8h16` sobre `hc_r368_a8kv8` y una
  corrida servida con `--hc-a8`.
- Varias filas (1 a 16; la verificación de DFlash2 lee 8): SK-81
  (`sk81_hc_lectura_a8_filas.cu`), la misma cuenta fila por fila
  (`sk81_emu.sk81` con T filas). Hubo tres versiones; todas dieron bit a bit.
  - Medidas en la placa el 2026-12-07, desde `wt/hc-a8`, con el candado de la placa:

        PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s \
          --confcutdir=tests/idiotsavant -p no:cacheprovider \
          tests/idiotsavant/test_sk80.py -k "sk81 and not tiempos"        # corrección
                                     # (hoy tests/idiotsavant/test_sk81.py)
        ... -k "ablacion or sk81_tiempos"                                  # tiempos y fases

    La primera versión se midió con `tiempos_q4.py --solo hc_a8`. Las salidas están
    copiadas en `datos/t/kernels/sk81/`.
  - **v1, cuatro lanzamientos con dp4a/dp2a** (commit 5a688b340d): norma más int8; down
    con dp4a y los pesos en registros; z, silu y a int16; up con dp2a y los pesos en
    shared. Daba bit a bit (22 filas de la prueba), pero perdía. Salida:
    `v1_cuatro_lanzamientos_tiempos.log`. La de corrección y la ablación por fase de
    esta versión no se guardaron.

    | T | v1 frío / tibio | SK-40bbf + cuBLAS frío / tibio |
    |---|---|---|
    | 2 | 24,30 / 21,83 | 20,30 / 20,44 |
    | 4 | 29,27 / 26,73 | 22,04 / 21,91 |
    | 8 | 41,62 / 39,48 | 23,20 / 23,42 |
    | 16 | 60,94 / 60,90 | 24,19 / 24,16 |

  - **v2, un lanzamiento persistente con 3 barreras de grilla y mma entero** (commit
    34f3aa4778). Corrección: 28 passed (bit a bit con T = 1, 2, 3, 8, 9 y 16; tope
    forzado; `rep`). 128 registros, 45.128 B de shared, 164 lugares para los 128
    bloques. Salidas: `v2_persistente_correccion.txt` y `v2_persistente_tiempos.txt`.
    Perdía:

    | T | v2 frío / tibio | Referencia frío / tibio |
    |---|---|---|
    | 1 | 28,61 / 28,52 | SK-55 14,11 / 12,43 |
    | 2 | 33,09 / 33,18 | cuBLAS 20,29 / 20,32 |
    | 4 | 33,38 / 33,36 | cuBLAS 22,02 / 22,06 |
    | 8 | 36,27 / 36,49 | cuBLAS 23,14 / 23,22 |
    | 16 | 45,72 / 46,45 | cuBLAS 24,51 / 24,22 |

    Por fase (builds `-DABL81=N`, frío, us):

    | T | entero | solo 3 barreras | grilla vacía | sin B | sin A1 | sin A2 | sin B0 |
    |---|---|---|---|---|---|---|---|
    | 1 | 28,63 | 13,38 | 3,88 | 20,50 | 27,48 | 29,54 | 28,59 |
    | 2 | 35,95 | 13,80 | 4,06 | 20,75 | 30,22 | 32,04 | 31,32 |
    | 8 | 35,98 | 13,43 | 3,91 | 20,34 | 33,21 | 34,51 | 34,59 |
    | 16 | 45,83 | 13,43 | 3,90 | 22,87 | 41,77 | 43,08 | 44,02 |

    El piso: lanzamiento vacío 0,80; leer los 4,3 MB de pesos, 6,45 (164 bloques) y
    6,17 (328). Las barreras y la grilla se llevaban unos 13 us.
  - **v3, tres lanzamientos comunes, sin barreras ni persistencia** (commit
    16c59cab72):
    - `sk81_norma`, con 4T bloques;
    - `sk81_down`, con 68 bloques y los pesos y xq a shared por cp.async;
    - `sk81_up`, con 128 bloques y los pesos a shared por cp.async. Mientras llegan,
      cada warp hace z, silu y a int16 de una fila.

    Corrección: 26 passed (bit a bit con T = 1, 2, 3, 8, 9 y 16, con y sin pendiente,
    272 y 256 filas, y `rep`), sin derrame. Salidas:
    `v3_tres_lanzamientos_correccion.txt` y `v3_tres_lanzamientos_tiempos.txt`. Gana
    hasta 8 filas:

    | T | v3 frío / tibio | Referencia frío / tibio |
    |---|---|---|
    | 1 | 15,74 / 13,16 | SK-80 16,38 / 15,17; SK-55 14,03 / 12,36 |
    | 2 | 16,70 / 14,06 | cuBLAS 20,21 / 20,29 |
    | 4 | 17,41 / 15,18 | cuBLAS 22,12 / 22,14 |
    | 8 | 21,45 / 19,57 | cuBLAS 23,13 / 23,20 |
    | 16 | 28,22 / 29,02 | cuBLAS 24,49 / 24,35 |

    Por lanzamiento (cada uno solo, frío / tibio, us):

    | T | entero | norma | down | up (con a int16) |
    |---|---|---|---|---|
    | 1 | 15,78 / 13,49 | 4,15 / 4,15 | 4,62 / 3,05 | 7,03 / 6,12 |
    | 2 | 16,79 / 14,77 | 4,14 / 4,14 | 4,61 / 3,04 | 8,01 / 7,62 |
    | 4 | 17,35 / 15,08 | 4,14 / 4,23 | 4,65 / 3,12 | 8,68 / 8,00 |
    | 8 | 21,40 / 19,38 | 4,35 / 4,31 | 4,65 / 3,16 | 12,62 / 11,88 |
    | 16 | 28,50 / 28,58 | 4,66 / 4,66 | 5,12 / 3,70 | 19,24 / 18,61 |

    Lo que crece con T es up. Cada bloque necesita las T filas enteras de a int16, porque
    la Hadamard 256 y el máximo son de toda la fila y la K de up es 256. Por eso los 128
    bloques rehacían la cuenta.
  - **v4, cuatro lanzamientos** (commit 9f812bd9ca, medido en la placa el 2026-12-07 con
    `test_sk81.py`, los mismos dos comandos). `sk81_a16` (T bloques) hace a int16 una
    vez por fila y `sk81_up_aq` la lee. Corrección: 51 passed (las dos variantes, a16
    dentro de up y aparte, con T = 1, 2, 3, 8, 9 y 16, con y sin pendiente, 272/256 y
    `rep`), sin derrame. Salidas en `datos/t/kernels/sk81/`:
    `v4_a16_aparte_correccion.txt` y `v4_a16_aparte_tiempos.txt`. Entero, frío / tibio
    (us):

    | T | a16 dentro de up | a16 aparte | Referencia frío / tibio |
    |---|---|---|---|
    | 1 | 16,07 / 13,55 | 16,06 / 12,88 | SK-55 14,15 / 12,50 |
    | 2 | 16,87 / 14,85 | 16,18 / 13,72 | cuBLAS 20,28 / 20,31 |
    | 4 | 17,44 / 15,20 | 16,29 / 13,79 | cuBLAS 22,14 / 22,34 |
    | 8 | 21,33 / 19,89 | 16,91 / 14,73 | cuBLAS 23,32 / 23,40 |
    | 16 | 29,18 / 28,43 | 20,01 / 18,17 | cuBLAS 24,42 / 24,77 |

    Solo up (frío, T = 1 / 2 / 4 / 8 / 16):
    - con a16 dentro: 7,06 / 8,06 / 8,68 / 12,87 / 19,35;
    - `sk81_a16` + `sk81_up_aq`: 7,20 / 7,35 / 7,50 / 7,75 / 9,64.

    Norma y down, igual que en v3. Decisión: queda solo a16 aparte; la variante dentro
    de up (`sk81_up` y `a16_warp`) se borró. Con T=1 empatan en frío y aparte gana en
    tibio. El SASS de las cuatro entradas que quedan es idéntico al medido. SK-81 sirve
    de 1 a 16 filas: con 16 también le gana a cuBLAS.
- Con `--hc-a8`, las lecturas de 1 a 16 filas van por SK-81 (`FILAS_SK81 = 16` en
  `hc_int8_q4.py`); las de 17 o más (prefill), por el camino bf16 de hoy. El registro y
  la fila `llave HC a8` dicen "1 fila por SK-81" y "varias filas por SK-81 (1 a 16; más
  por bf16)". La fila da MAL si el número no es 16.
- Consolidación: con T=1, SK-81 le gana a SK-80 (15,7 contra 16,4 us en frío), así que la
  receta `w8a8h16` tiene un solo kernel; SK-80 se borró (ver arriba). Como SK-81 no usa
  barreras de grilla, `--hc-a8` ya no es error con DBO.
- Rotación más int8 de la salida de la HC hacia qkvz/qkv y hacia el MoE (quitar
  SK-42bf/SK-42bfr; diseño en el ESTADO de `wt/w4`, commit 7f0fa4b204): analizado, por
  ahora no conviene.
  - Por qué: SK-42bf necesita la fila entera de 2048. El máximo exponente E se fija antes
    de la transformada y el máximo de |u| después, y cada bloque de `sk81_up` tiene solo
    16 canales de cada fila. Hay tres formas de hacerlo y ninguna conviene:
    - (a) Los últimos bloques de up que terminan rotan la fila. Vuelve a meter fence,
      atómicos y una espera; ganaría 1–2 us por punto (estimado).
    - (b) El último bloque hace todas las filas: en serie, T veces la latencia.
    - (c) Rotar en el prólogo del consumidor: ya se midió que es caro.
  - Alternativa evaluada solo en la cuenta: fundir SK-42bf con otro lanzamiento por fila
    que ya exista. Da 0 us, porque no hay ninguno entre `sk81_up` y la lineal que consume:
    - `sk81_norma` de la lectura siguiente corre después de la atención (o del MoE), que
      ya necesitó el int8;
    - `sk81_a16` corre antes de que exista la salida.

    Sin barreras, no aparece nada que dé 3 us o más por punto.
  Lo despacha un op propio (`idiotsavant::q4_hc_lectura_a8`). El op de `--hc-int8` sin
  `--hc-a8` no cambió.
- El repeat de los embeddings va dentro de la primera lectura (`hc_rep` del modelo).
  `al_cargar` lo prende solo si la capa 0 lee por la HC int8 y no tiene PLE; la fila
  `llave HC a8` dice "repeat adentro" o "repeat afuera".

### DFlash2: el paso de verificación con 8 filas (2026-12-07, inventario)

Fuente: el perfil `dflash+hc_sk+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_sk+tap_entrada`
del 06-12 (sin A8 ni HC int8, checkpoint q4-w4) y `datos/t/pruebas.tsv`.

- Con DFlash2 el objetivo no corre 1 fila en decode: cada paso verifica 8. SK-55 no se
  usa ahí; la lectura que cuenta es la de 8 filas (SK-81).
- Perfil: período de 11,5 ms. La HC por cuBLAS cuesta 1,67 ms (GEMM bf16) más 0,39 ms.
  Tokens por paso 2,41; tg de prosa 168,8 contra 173,0 sin especular; tg de código 262,8.
- Piezas que van por un camino genérico solo por tener más de una fila:
  - HC: SK-81 bajo `--hc-a8` (1 a 16 filas). Con T=8, 16,9 us contra 23,3 de cuBLAS.
  - GDN: `_k_spec` (Triton) y la cinta.
  - Conv corta del PLE: en torch, con vuelta atrás.
  - Muestreo: rechazo por bloque en Triton.
  - El borrador: lineales bf16 por cuBLAS (PN157 no se arma) y atención flash. La
    atención crece de 57 a 500 us con 31k de contexto aunque el config pide ventana de
    2048; hay que verificar que la ventana se aplique.
- PN149 (rotación del borrador) está apagado con el Qwen4: el config del borrador no
  trae `residual_rotation`. Con un objetivo rotado (q4-w4r368) dflash no se probó.
- El prefill (17 filas o más) sigue por la HC bf16, también con `--hc-a8`. Los taps que
  el borrador lee del prefill y los de la verificación salen de cuentas distintas.
- Los hashes de prosa de la misma configuración cambian entre corridas en `pruebas.tsv`.
  No sirven para probar que la verificación es exacta: hace falta una prueba con los
  logits por token.

### DFlash2: qué toma lee el borrador (2026-12-07, rama `claude/qwen4-dflash-toma`, sin placa)

Fuente pública de la toma: SGLang, rama `qiaolin/qwen4-split-auxcap` (commit
`a2cda17034`, `qwen4_exp.py` `_prepare_attn_stage` captura lo que devuelve la lectura de
atención, PLE incluida; `qwen3_vl.py` pide `target_layer_ids + 1`), y el parche de
quant-mind para vLLM 0.34 (`attn_in_next` 3,26 tokens por paso; mezclador final 2,40;
media 2,36; misma capa 2,04; dos capas después 1,99).

- **Nuestra `entrada` ya es esa toma.** El runner pide `target_layer_ids + 1` = 20, 24,
  28, 32, 36 (`eagle3_utils.py:46`); el tap del id i en `model.py` es el `block_input`
  de `attn_hyper_connection` de la capa i (después de sumar la PLE, normas por stream,
  compuerta y promedio), igual que SGLang y que `attn_in_next` de quant-mind. La prueba
  CPU contra transformers (`test_q4_taps.py`) lo confirma por id, sin corrimiento.
- Los demás candidatos: `media` y `streamK` son el residuo de 4 streams que deja la capa
  i−1 sin norma ni compuerta (media = `sum` de quant-mind / 4); `bloque` es la salida del
  MoE de la capa i−1 (`mlp_out`); `mezclador` es el mezclador final sobre ese residuo
  (`final_mix`, 2,40). El 1,79–1,94 servido con `media` y el 2,34–2,41 con `entrada`
  repiten el orden de la tabla de quant-mind (`mean` 2,36 < `attn_in_next` 3,26).
- **Lo que difiere del entrenamiento** no es el punto de la toma sino la cuenta: con
  `--hc-int8` la lectura de 1 fila va por SK-55 (w8fh) y con `--hc-a8` la de 1 a 16
  filas por SK-81 (w8a8h16), así que en la verificación (8 filas) `entrada` sale de la
  receta int8 y en el prefill (más de 16 filas) de la bf16. El borrador se entrenó con
  la HC bf16. La toma nueva `attn_in_next` la relee en bf16 desde el residuo en toda T
  con la HC int8 (`GatedResidual.lectura_bf16`, la cuenta del prefill: SK-40bbf + cuBLAS
  + SK-41bfm), solo en las 5 capas de toma; sin HC int8 es `entrada` tal cual, gratis.
  Costo *estimado*: ~0,1 ms por paso de 8 filas (5 lecturas de ~23 us, la medida de
  cuBLAS con T=8 de arriba), ~1 % de un paso de 11 ms.
- **Rotación**: ninguna. `q4-w4r368` declara `residual_rotation.modo = entrada_q4` con
  `"hc": "bf16"`: la rotación está plegada en los pesos de cada lineal y SK-42bf rota
  la entrada adentro; el residuo y la lectura de la HC salen sin rotar. (COMO_PROBAR
  decía lo contrario para dflash con `q4-w4r`; corregido.)
- **Default**: `tap_hc` sigue en `media` si el borrador no declara otro. Con la toma ya
  identificada conviene que pase a `attn_in_next`; es decisión (DECISIONES), no se cambió.
- **El 2,41 contra 3,26**: como la toma ya era la buena, la diferencia sale de otra
  parte (lm_head int4 con entrada int8 en todas las corridas dflash del 06-12, objetivo
  editado y cuantizado por nosotros, pedidos en español con razonamiento bajo,
  verificación sin probar). La corrida con `--candidata --tap-hc attn_in_next` y su
  control con `--tap-hc entrada` (COMO_PROBAR) separan la parte de la HC int8.
- `verif_exacta_q4.py` no aplicaba `--candidata` ni `--tap-hc` (el borrador quedaba con
  `media` aunque el nombre de la configuración dijera `+tap_X`): ahora arma el borrador
  como `pruebas_q4.py` y corre la fila `llave tap`.
- Offline: `taps.py` vuelca `attn_in_next`, `attn_in`, `attn_in_next2` y, con `--a8`,
  `attn_in_next_a8` (receta w8a8h16 emulada con `estudio_hc_int8.Lectura`, no bit a bit
  con SK-81); `evaluar_taps.py` termina con el orden por largo aceptado. Sin correr.

### Cabeza de salida con rotación y Hessiana (2026-12-07, simulación en CPU)

`cabeza_q4.py todo` (Hessiana de la entrada del lm_head sobre las 368 ventanas de
calibración, 1.501.440 tokens) y `simular_w4a8.py --lm-head-variantes` sobre el brazo
`hc_r368_a8kv8` (16 ventanas por texto). Variantes: `int8r` (W·R, RTN int8 por fila,
entrada rotada int8 por token), `int8rg` (lo mismo con GPTQ y R H Rᵀ), `int8g` (GPTQ
int8 por fila sin rotar, W8A16), `int4rg` (W·R, GPTQ g128, escalas int16 de Marlin,
entrada rotada int8). Pareado por ventana contra `+lm_bf16` (KL extra ± error de las
ventanas, ventanas en que la variante tiene menos KL); en charla la máscara de
respuesta y la de solo texto son la misma.

| texto | máscara | int8r | int8rg | int8g | int4rg | int4rg contra int4a8 |
| --- | --- | --- | --- | --- | --- | --- |
| calib.eval | respuesta | +0,00005 ± 0,00004, 7/16 | +0,00003 ± 0,00004, 5/16 | +0,00001 ± 0,00004, 10/16 | +0,00257 ± 0,00037, 0/16 | −0,00747 ± 0,00070, 16/16 |
| calib.eval | solo texto | +0,00016 ± 0,00007, 4/16 | +0,00009 ± 0,00011, 8/16 | +0,00016 ± 0,00009, 7/16 | +0,00568 ± 0,00043, 1/16 | −0,01423 ± 0,00124, 16/16 |
| eval_27b | respuesta | +0,00009 ± 0,00005, 4/16 | +0,00009 ± 0,00007, 4/16 | +0,00002 ± 0,00016, 6/16 | +0,00274 ± 0,00056, 1/16 | −0,00723 ± 0,00071, 16/16 |
| eval_27b | solo texto | +0,00010 ± 0,00014, 4/16 | +0,00009 ± 0,00018, 5/16 | +0,00008 ± 0,00032, 6/16 | +0,00384 ± 0,00067, 1/16 | −0,01080 ± 0,00160, 16/16 |
| eval_charla | respuesta = texto | +0,00013 ± 0,00004, 3/16 | +0,00010 ± 0,00003, 4/16 | +0,00004 ± 0,00003, 6/16 | +0,00591 ± 0,00060, 0/16 | −0,01070 ± 0,00058, 16/16 |

KL de respuesta de base (`+lm_bf16`): 0,03004 / 0,03085 / 0,03426. Las tres int8 quedan a
≤ 0,00016 del bf16 (del orden del ruido de reinicio, ~0,0007). `int4rg` recupera
72–74 % de lo que pierde el `int4a8` servido (64 % en charla), pero sigue lejos del bf16
en todas las ventanas.

**Decisión propuesta**: cabeza en `int8rg` (W·R, GPTQ int8 por fila, entrada rotada
int8 por token: un GEMM W8A8 por canal, 0,237 GiB por placa). `int4rg` queda como
opción de velocidad con costo conocido (+0,003 a +0,006 de KL de respuesta, 0,122 GiB).
El camino servido de `int8rg` lo implementa otro worktree.

### Tabla PLE: pareado de las variantes (2026-12-07, simulación en CPU)

`simular_w4a8.py --ple-variantes` sobre `hc_r368_a8kv8` (calib.eval, 16 ventanas de
4.096; 1:54:37, 19 variantes, ninguna fila MAL), pareado con `analizar_hc_kl.py` contra
el brazo base (tabla FP8 servida). KL extra (variante − base): en respuesta (máscara
`calib.eval_resp.npy`, 23.092 posiciones) y en todo el texto (65.520 posiciones; entre
paréntesis sin el 2,5 % de posiciones de más KL), error estándar entre ventanas y
ventanas en que la variante da menos.

| variante | respuesta | ventanas | todo el texto | (sin 2,5 %) | ventanas |
| --- | --- | --- | --- | --- | --- |
| ruido2 (vara: FP8 + otro ruido del tamaño del de FP8) | −0,00040 ± 0,00092 | 9/16 | +0,00096 ± 0,00484 | (−0,00092 ± 0,00177) | 8/16 |
| int8f | −0,00059 ± 0,00114 | 10/16 | −0,00309 ± 0,00396 | (−0,00132 ± 0,00240) | 9/16 |
| int8fr | −0,00186 ± 0,00132 | 11/16 | −0,00053 ± 0,00296 | (+0,00177 ± 0,00184) | 9/16 |
| int8fn | −0,00089 ± 0,00121 | 11/16 | −0,00767 ± 0,00306 | (−0,00303 ± 0,00214) | 12/16 |
| int8fh | −0,00162 ± 0,00094 | 12/16 | −0,00306 ± 0,00463 | (−0,00266 ± 0,00299) | 11/16 |
| bf16c15 | −0,00148 ± 0,00065 | 9/16 | −0,00153 ± 0,00483 | (+0,00101 ± 0,00225) | 7/16 |
| int8c15o | −0,00037 ± 0,00123 | 7/16 | −0,00113 ± 0,00393 | (−0,00171 ± 0,00236) | 9/16 |
| int4fr | −0,00011 ± 0,00146 | 8/16 | +0,00675 ± 0,00452 | (+0,00425 ± 0,00217) | 5/16 |
| int4g32 | +0,00022 ± 0,00069 | 6/16 | +0,00338 ± 0,00451 | (+0,00277 ± 0,00235) | 7/16 |
| int4g32n | −0,00003 ± 0,00112 | 8/16 | +0,00739 ± 0,00421 | (+0,00490 ± 0,00175) | 3/16 |
| int4fn | +0,00002 ± 0,00142 | 6/16 | +0,01026 ± 0,00515 | (+0,00431 ± 0,00171) | 6/16 |
| int4frn | +0,00039 ± 0,00159 | 8/16 | +0,01301 ± 0,00571 | (+0,00616 ± 0,00321) | 3/16 |
| int4c2 | −0,00058 ± 0,00118 | 8/16 | −0,00018 ± 0,00574 | (+0,00063 ± 0,00279) | 8/16 |
| int4c3 | +0,00031 ± 0,00119 | 8/16 | −0,00035 ± 0,00328 | (+0,00118 ± 0,00258) | 8/16 |
| int4mA | −0,00057 ± 0,00097 | 10/16 | +0,00350 ± 0,00525 | (+0,00418 ± 0,00231) | 7/16 |
| int4mB | −0,00096 ± 0,00100 | 9/16 | +0,00435 ± 0,00500 | (+0,00036 ± 0,00363) | 6/16 |
| pq2 | +0,00712 ± 0,00267 | 3/16 | +0,05898 ± 0,00937 | (+0,03567 ± 0,00532) | 0/16 |
| pq1 | +0,02122 ± 0,00361 | 0/16 | +0,16649 ± 0,02453 | (+0,09876 ± 0,01142) | 0/16 |
| cero | +0,64677 ± 0,05194 | 0/16 | +3,90078 ± 0,52537 | (+3,41818 ± 0,45878) | 0/16 |

Base: KL de respuesta 0,03006 ± 0,00458. Pareados directos: `bf16c15` → `int8c15o`
+0,00111 ± 0,00091 (5/16) en respuesta, +0,00040 ± 0,00488 en todo el texto; `int8f` →
`int8fh` −0,00102 ± 0,00075 (10/16); `int8f` → `int8fn` −0,00030 ± 0,00075 (9/16).
`|salida de la PLE| / |h|` = 0,268 en todas (0,267 pq2, 0,265 pq1, 0 cero);
`bf16c15` e `int8c15o`: 65.535 búsquedas de la cabeza 15 desde la original y 1 en FP8.

Lectura:

1. **Ruido.** Con la vara `ruido2` (±0,0009 en respuesta) ninguna variante int8 ni
   int4 se separa de la base en respuesta: todas entre −0,0019 y +0,0004, a menos de 2
   errores. La tabla importa entera (sin ella +0,65) y casi nada su precisión.
2. **int4.** En respuesta, defendible (no se mide costo). En todo el texto recortado,
   las cuatro de toda la tabla (`int4fr`, `g32n`, `fn`, `frn`) suben +0,004 a +0,006
   con 2 a 3 errores y 3–6/16 ventanas, y las int8 no: es un costo chico pero del mismo
   signo en todas. Por mitades (`c2`, `c3`, `mA`, `mB`) no se separa del ruido.
   **Corregido el mismo 07-12 por el dueño**: int4 es una opción válida por memoria
   (DECISIONES fila 10); finalistas `int4g32`, `int4g32n` e `int4c2`, a confirmar en
   eval_27b y eval_charla.
3. **Original.** `bf16c15` contra `int8c15o` (la misma cabeza exacta o en int8 desde la
   original): +0,0011 ± 0,0009 en respuesta y nada en todo el texto; y `int8c15o` no se
   separa de `int8f`. No justifica bajar los 38,4 GB.
4. **Formato.** `int8f`: int8 por fila con una escala por fila, RTN desde la FP8, sin
   rotar ni GPTQ. `int8fh` y `int8fn` no le ganan más allá del ruido; `int8fn` es el
   mismo formato con otra escala (gratis al convertir) por si se quiere.

### Tabla PLE: confirmación en eval_27b (2026-12-07, simulación en la placa, pareado en CPU)

`simular_w4a8.py --ple-variantes` sobre eval_27b (16 ventanas de 4.096; 40:15, commit
001d2f8d62, árbol limpio, 7 variantes, ninguna fila MAL/AVISO; registro
`datos/t/sim/avance_hc_r368_a8kv8_27b+ple.log`), pareado con `analizar_hc_kl.py --ref
DATOS/t/ref_base_27b.npz --tokens DATOS/mezcla/eval_27b.npy --mascara
DATOS/mezcla/eval_27b_resp.npy DATOS/mezcla/eval_27b_resp_texto.npy` contra el brazo
base `hc_r368_a8kv8_27b.npz` (03:46; tabla FP8; su carpeta `sim_cee320fa29` es la de la
misma receta; salida entera en `datos/t/sim/pareo_ple_27b.txt`). KL extra (variante − base) ± error estándar entre ventanas, y ventanas en
que la variante da menos. Respuesta: 14.431 posiciones; todo el texto: 65.264 (entre
paréntesis, sin el 2,5 % de posiciones de más KL).

| variante | KL resp. | extra respuesta | ventanas | todo el texto | (sin 2,5 %) | ventanas |
| --- | --- | --- | --- | --- | --- | --- |
| base (FP8) | 0,03090 ± 0,00431 | — | — | — | — | — |
| ruido2 (vara) | 0,03185 | +0,00095 ± 0,00179 | 7/16 | −0,00166 ± 0,00495 | (−0,00049 ± 0,00252) | 9/16 |
| int8f | 0,03333 | +0,00243 ± 0,00292 | 6/16 | +0,00088 ± 0,00477 | (+0,00104 ± 0,00227) | 6/16 |
| int4c2 | 0,03239 | +0,00149 ± 0,00249 | 7/16 | +0,01009 ± 0,00567 | (+0,00460 ± 0,00356) | 4/16 |
| int4g32m | 0,03252 | +0,00162 ± 0,00147 | 6/16 | +0,01367 ± 0,00728 | (+0,00925 ± 0,00301) | 4/16 |
| int4g32n | 0,03303 | +0,00213 ± 0,00174 | 6/16 | +0,01694 ± 0,00561 | (+0,00940 ± 0,00320) | 5/16 |
| int4g32 | 0,03357 | +0,00267 ± 0,00314 | 7/16 | +0,01704 ± 0,00600 | (+0,01308 ± 0,00356) | 2/16 |
| int4g32p | 0,03451 | +0,00361 ± 0,00210 | 5/16 | +0,02583 ± 0,00627 | (+0,01413 ± 0,00394) | 2/16 |

Respuesta sin el 2,5 % de más KL (error de conglomerados): todas entre +0,00022 (ruido2)
y +0,00075 (int4g32m), ± 0,0002. Respuesta-texto (`eval_27b_resp_texto`, 5.242
posiciones): int8f −0,00084 ± 0,00162, ruido2 +0,00061, int4c2 +0,00054, int4g32
+0,00011, int4g32n +0,00020, int4g32m +0,00163 ± 0,00308, int4g32p +0,00227 ± 0,00369.
La peor ventana en respuesta es v12 en cinco de los siete pares (+0,012 a +0,033).

Lectura:

1. **«Todas por encima del base en respuesta» es lo esperado y no se separa del ruido.**
   Cada variante es la tabla FP8 del base más un error (recuantizada desde el FP8, o FP8
   más ruido en `ruido2`): en promedio solo puede sumar KL. Sumado en respuesta va de
   +0,0010 (ruido2) a +0,0036 (int4g32p), todas a menos de 1,8 errores entre ventanas,
   con 5 a 7 de 16 ventanas a favor de la variante y llevado por v12. Recortado, todas
   suben lo mismo que la vara (+0,0002 a +0,0008).
2. **No indica que el base sea de otra versión** (comprobado de forma indirecta; sin
   volver a correr el base). Un base corrido distinto daría un corrimiento común a todas
   las variantes en todo el texto. No lo hay: int8f +0,0009 y ruido2 −0,0017, con signos
   opuestos y dentro del error. El final del base recalculado desde su estado guardado
   (`+lm_bf16`, 12:13) da 0,03085 contra 0,03090. `VERSION` del simulador no cambió desde
   el 06-12, y la receta del base es la carpeta `sim_cee320fa29`. Prueba directa, si hace
   falta: correr de nuevo el brazo base (~6 min de placa) y compararlo bit a bit.
3. **En todo el texto, int4 cuesta, y más que en calib.eval.** Las int4 de toda la tabla
   suben +0,014 a +0,026 (2,3 a 4,1 errores; 2–5/16 ventanas a favor). Recortado,
   +0,009 a +0,014. En calib.eval eran +0,003 a +0,007. Las int8 (int8f) y la vara no
   suben. int4c2 (int4 solo en las cabezas de 2-gramas) es la int4 más barata:
   +0,0101 ± 0,0057, recortado +0,0046 ± 0,0036.
4. **int4g32m ≈ int4g32**, como se esperaba (0,6 % de error de tabla entre las dos).
   En todo el texto da +0,0137 contra +0,0170, dentro del error. **int4g32p** es la peor
   en las tres medidas: confirma el descarte.

### Tabla PLE: confirmación en eval_charla (2026-12-07, simulación en la placa, pareado en CPU)

Misma corrida sobre eval_charla (43:49, commit fcc0d4df42, árbol limpio, 7 variantes,
ninguna fila MAL; registro `datos/t/sim/avance_hc_r368_a8kv8_charla+ple.log`), pareada
contra `hc_r368_a8kv8_charla.npz` con `analizar_hc_kl.py --ref
DATOS/t/ref_base_charla.npz --tokens DATOS/mezcla/eval_charla.npy --mascara
DATOS/mezcla/eval_charla_resp.npy DATOS/mezcla/eval_charla_resp_texto.npy`. La salida
entera está en `datos/t/sim/pareo_ple_charla.txt`. En este texto las dos máscaras son
la misma (42.878 posiciones, iguales una a una). Todo el texto: 65.264 posiciones.
Mismas columnas que eval_27b: KL extra ± error estándar entre ventanas, y ventanas en
que la variante da menos.

| variante | KL resp. | extra respuesta | ventanas | todo el texto | (sin 2,5 %) | ventanas |
| --- | --- | --- | --- | --- | --- | --- |
| base (FP8) | 0,03429 ± 0,00252 | — | — | — | — | — |
| ruido2 (vara) | 0,03389 | −0,00040 ± 0,00067 | 6/16 | −0,00213 ± 0,00203 | (+0,00063 ± 0,00065) | 11/16 |
| int8f | 0,03364 | −0,00065 ± 0,00051 | 8/16 | −0,00127 ± 0,00309 | (−0,00110 ± 0,00066) | 10/16 |
| int4c2 | 0,03412 | −0,00017 ± 0,00050 | 7/16 | −0,00216 ± 0,00365 | (+0,00005 ± 0,00058) | 10/16 |
| int4g32m | 0,03404 | −0,00025 ± 0,00076 | 7/16 | +0,00191 ± 0,00392 | (+0,00049 ± 0,00068) | 6/16 |
| int4g32 | 0,03416 | −0,00013 ± 0,00086 | 6/16 | −0,00055 ± 0,00239 | (+0,00111 ± 0,00066) | 5/16 |
| int4g32n | 0,03485 | +0,00056 ± 0,00063 | 6/16 | +0,00135 ± 0,00261 | (+0,00226 ± 0,00073) | 6/16 |
| int4g32p | 0,03394 | −0,00035 ± 0,00053 | 8/16 | +0,00745 ± 0,00331 | (+0,00174 ± 0,00052) | 5/16 |

Lectura:

1. **Respuesta:** ninguna variante se separa del base ni de la vara. Todas quedan entre
   −0,0007 y +0,0006, a menos de 1,3 errores.
2. **Todo el texto:** aquí no se repite el costo de int4 que dio eval_27b.
   - int4g32m da +0,0019 ± 0,0039 y, recortado, +0,0005 ± 0,0007.
   - int4c2 queda igual que la vara.
   - Solo se separan int4g32p (+0,0075 ± 0,0033; recortado +0,0017 ± 0,0005) e
     int4g32n recortada (+0,0023 ± 0,0007).
3. **Los tres textos juntos** (todo el texto, int4 de tabla entera):
   - calib.eval: +0,003 a +0,007;
   - eval_27b: +0,014 a +0,026;
   - eval_charla: −0,001 a +0,002 (int4g32p +0,007).

   El costo de int4 depende del texto y eval_27b es el caso malo. En los tres, int4c2
   es la int4 más barata e int4g32p la más cara.

Falta la corrida de calib.eval con int4g32m e int4g32p.

**RAM de int4c2** (cuenta, con las filas de la tabla de abajo; GiB = 2³⁰ B):
160.003.584 filas; las 8 cabezas de 2-gramas tienen 80.000.960 filas y las de 3-gramas
80.002.624.

| formato | cuenta | total |
| --- | --- | --- |
| FP8 | 160.003.584 × 128 B | 19,07 GiB |
| int4g32m | 160.003.584 × 72 B | 10,73 GiB |
| int4c2 medida (int4 en 2-gramas, int8f de 130 B en 3-gramas) | 80.000.960 × 72 + 80.002.624 × 130 | 15,05 GiB |
| int4c2 con las 3-gramas en FP8 | 80.000.960 × 72 + 80.002.624 × 128 | 14,90 GiB |

- int4c2 medida ahorra 4,02 GiB contra FP8 y ocupa 4,32 GiB más que int4g32m.
- Con las 3-gramas en FP8 ahorraría 4,17 GiB contra FP8 y ocuparía 4,17 más que
  int4g32m. Esa versión no está medida: en la medición las 3-gramas iban en int8f.

### Memoria de la tabla PLE (2026-12-07, cuenta, sin medir)

Hoy se sirve en RAM fijada del host (`ple_en_ram`, lo dice la línea `non-default args`
de la corrida de la candidata) y la placa la lee por UVA: cada rango tiene su mitad de
las filas (rango 0: 0–80.001.792, casi exacto las 8 cabezas de 2-gramas, 80.000.960
filas; rango 1: el resto, las de 3-gramas). 160.003.584 filas de 128; escalas en fp16
(la simulación las tuvo en fp32: el redondeo a fp16 no está medido).

| formato | bytes por fila | total | por rango (0 / 1) |
| --- | --- | --- | --- |
| FP8 (hoy, escala global) | 128 | 19,07 GiB | 9,54 / 9,54 |
| int8f (escala por fila) | 130 | 19,37 GiB | 9,69 / 9,69 |
| int4fn, int4fr (escala por fila) | 66 | 9,83 GiB | 4,92 / 4,92 |
| int4g32, int4g32n (4 escalas por fila) | 72 | 10,73 GiB | 5,36 / 5,36 |
| int4c2 (g32n en 2-gramas, int8f en 3-gramas) | 72 / 130 | 15,05 GiB | 5,36 / 9,69 |

Lo que se libera es **RAM del host**, no VRAM: con la tabla en RAM la KV no cambia
(1.407.599 tokens, 8,33 GiB por placa: ~6.354 B por token y placa). int4g32 baja la RAM
fijada de 19,07 a 10,73 GiB (−8,3 GiB, la carga del modelo hoy lleva la sesión a ~44
GiB). Si la tabla fuera a la placa, int4g32 ocuparía 5,36 GiB por placa: ~905.000
tokens de KV menos que con la tabla en RAM; no conviene. int4c2 solo achica el rango 0
(−4,2 GiB en total). La búsqueda con int4 lee 72 B por fila por PCIe en vez de 128
(16 cabezas: 1.152 B por token en vez de 2.048) y desempaqueta nibbles a int8 (un
corrimiento y un AND por valor) con la escala del grupo: costo de cuenta despreciable,
sin medir. `int4fr` necesitaría la rotación inversa, que se puede plegar en
`key_proj`/`value_proj` (lineales) al convertir.

Decidido el 07-12: **int4g32** (DECISIONES fila 10). La cuenta entera de la búsqueda
está en medición (fila 32): en una muestra de 262.144 filas (`ple_int4_q4.py medir`)
`int4g32m` (multiplicador u8 por grupo y `(v m + 8) >> 4`) se aleja 0,62 % de int4g32
con escalas fp32, frente al 9,83 % de int4g32 contra el FP8 (queda en 9,89 %);
`int4g32p` (potencias de 2) da 11,71 %. Falta el pareado en los tres textos
(COMO_PROBAR «Confirmación de la tabla PLE»).
Con S' = fp16(16 S / 255) guardada (formato fijado, fila 32) da 0,62 % igual; ningún
grupo con s_g/S < 1/16 en 1.048.576. Escritos el conversor (`convertir_ple_q4.py`) y
la carga detrás de `VLLM_Q4_PLE_INT4` (`vllm/idiotsavant/ple_int4g32m.py`, búsqueda
de referencia en torch); la tabla real sin convertir (comando en COMO_PROBAR).

### QSA del prefill: sk57 y sk58 (2026-12-07, rama `claude/qwen4-qsa-prefill`, sin placa)

Llave `--qsa-prefill-sk` (`VLLM_Q4_QSA_PREFILL_SK`, apagada; pide `--kv-int8`). En el
perfil `kv_int8+a8`, sk46 en el prefill son ~3,7 ms por capa QSA y por trozo de 2048
(15,5 % del prefill en el trozo 0, 28,1 % a 30k): un bloque de 4 warps por SM y una
cadena de cargas dependientes por tile; ~100 µs por token aislado, en L2 o fuera.

- sk57_qsa_causal: filas con pos ≤ 2050 (el indexador elige ahí todo lo anterior: top-k
  trivial con ≤ 512 grupos). 4 tokens por bloque (16 warps, 128 registros sin
  derrames, 79.968 B de shared, un bloque por SM), cada tile de la KV 0..maxpos cargado
  una vez para los 4. Sin filas pasado 2050, el indexador no elige (se saltean
  puntajes, top-k y expansión).
- sk58_qsa_prefill: sk46 P = 1 con las direcciones de los 2051 índices resueltas en
  shared antes del primer tile, tiles de 32, cuatro etapas de K en la pasada A, corta
  en el último tile con una key válida; 148 registros sin derrames, 46.496 B, dos
  bloques por SM. No se evitó releer K en la pasada B (no entra en shared).
- Contrato sin punto flotante (PTX y SASS 0), emulación `sk57_emu.py`, pruebas de CPU
  pasadas. Falta todo lo de la placa: pruebas de kernel (`test_sk57_sk58_gpu.py`),
  tiempos (`sk45_tiempo.py`, filas de T = 2048) y, después del merge, pp y KL con la
  llave.

**Medido en la placa (07-12, `sk45_tiempo.py`, commit eaa1e0e403, 70 filas ok; T = 2048
sobre una KV de 4096, aislado en un grafo).** Lista causal: sk46 2.637 µs, sk57 835 µs
(3,2×). Lista elegida: sk46 3.698, sk58 3.211 (−13 %), sk57 + sk58 3.371. Verificación
T = 8: sk46 26,9, sk58 100,4 (queda sk46).

- Corte fijado (07-12, `sk45_tiempo.py --fondo` desde `wt/qsa-prefill`, commit
  5e62d8c0a8, árbol limpio, fila `vllm` de la rama, 79 filas sin MAL; copia en
  `datos/t/kernels/sk57/sk45_tiempo_5e62d8c0a8.{log,json}`). T = 2048 en frío:

  | tramo (filas causales) | sk46 | sk57 + sk58 | sk58 sola | sk57 sola |
  | --- | --- | --- | --- | --- |
  | causal, pos 0..2047 (2.048) | 2.685 | | | 848 |
  | mixto, pos 1024..3071 (1.027) | 3.483 | **2.370** | 2.865 | |
  | elegido, pos 2048..4095 (3) | 3.761 | 3.394 | **3.255** | |

  sk57 + sk58 contra sk58 sola: −139 µs con 3 causales, +495 µs con 1.027. Cruce lineal
  entre los dos: 3 + 139 · 1.024 / 634 ≈ 228 filas: `VLLM_Q4_QSA_PREFILL_CORTE` = 228
  (antes 164 sin medir). Con dos puntos el cruce tiene margen: entre 164 y 256 la
  diferencia es ≤ ~40 µs por capa y por trozo. Con trozos de 2.048 alineados (un pedido,
  sin caché de prefijos) solo aparecen los casos 2.048 (trozo 0: sk57 sola, sin lista)
  y 3 (trozo 1: sk58 sola): el corte decide de verdad solo con comienzos no alineados
  (caché de prefijos, otro `max_num_batched_tokens`). "sk57 + sk58 siempre que haya
  causales" pierde 139 µs por capa QSA en el trozo 1 de todo prompt largo: no.
- Qué tiene que hacer el interruptor: filas causales → sk57; trozo de lista elegida →
  sk58 solo. En el trozo "elegida" (pos 2048..4095) solo 3 filas son causales: sk57 se
  lanza igual (un bloque lento con listas de ~2050 y 509 que salen) y va en serie antes
  de sk58, +160 µs. Hoy `atender_prefill` lanza sk57 siempre que haya filas causales.
  Cambio propuesto, sin escribir: sk57 solo si el trozo tiene al menos ~164 filas
  causales (una ola de sk58: 82 SMs × 2 bloques; *estimado*, el corte no está medido) y
  si no, sk58 con todas (`causal_max = -1`; mismos bits). El trozo mixto con muchas
  causales (p. ej. pos 1024..3071) no está medido.
- Por qué la elegida gana solo 13 %: sk58 sacó la cadena de direcciones, pero cada fila
  sigue leyendo sus 2.051 claves y valores (~1 MB en int8, más K otra vez en la pasada
  B: ~1,5 MB por fila, ~3,1 GB por trozo). En 3,21 ms son ~1 TB/s, casi todo de la L2
  (la KV de 4.096 tokens, ~2,1 MB, entra en los 6 MB). Con 164 filas a la vez cada fila
  tarda ~257 µs (12,5 olas) contra ~100 µs aislada: ya no es la latencia de la cadena
  sino el tráfico por fila compartiendo la L2. sk57 gana porque lee cada tile una vez
  para 4 filas y su lista media es la mitad.
- Diseño que la bajaría de verdad (sin escribir): compartir la lectura entre filas
  vecinas como sk57, pero con listas elegidas. Por bloque de 16 filas seguidas, la unión
  U de sus grupos de 4 elegidos (cada una elige 512); se recorre U una vez con una
  máscara de bits (fila, grupo) y las filas que no eligieron un grupo suman 0. La cuenta
  es entera (contrato sin punto flotante): una entrada enmascarada no cambia la suma, así
  que puede dar los bits de sk46. El tráfico baja en 16 · 512 / U. Antes de escribirlo
  hay que medir U con selecciones reales del indexador (volcar el top-k de un prefill
  largo, CPU): si U ≈ 1.000 para 16 filas, ~8× menos tráfico; si las selecciones de
  filas vecinas casi no se pisan (U cerca de 8.192), no sirve. Sin esa medida lo dejamos
  en sk58.
- U con lo que hay en disco (07-12): no sale. `datos/t/capas/base32` son 2 ventanas de
  2.048 tokens (toda fila es causal: el indexador elige todo, no hay selección que
  medir); `datos/sim/*` guardan solo la última capa y `calib.eval` (16 × 4.096) no tiene
  entradas de capa guardadas; reproducir la selección pide correr las capas hasta la
  QSA (el simulador lo hace en la placa). Volcado que haría falta, en una corrida ya
  planeada del simulador (`simular_w4a8.py`, `calib.eval` 16 × 4.096): en el gancho
  `_indexer`, por capa QSA, la salida del indexador de referencia (tokens elegidos
  [V, 4096, 2051], -1 = ninguno) de las filas 2.051..4.095 pasada por
  `union_qsa.marcas_grupos` y `np.packbits`: [16, 2.045, 1.024 grupos / 8] = 4,2 MB por
  capa, ~42 MB las 10 capas, en `DIR/sel_cCC.npy` con `DIR/sel.json` ({"G": 1024,
  "desde": 2051}). Después `union_qsa.py DIR` da U por bloque de 8, 16 y 32 filas y el
  factor de tráfico (sin placa; la herramienta y sus pruebas CPU ya están).
- La cuenta para decidir con U: hoy el trozo elegido lee ~3,1 GB (1,5 MB por fila); con
  la unión, 3,1 GB / factor. Si el tiempo sigue al tráfico, 3.211 µs / factor, con un
  piso de cuenta (16 filas × U grupos × 4 tokens × 8 cabezas × 256 en int8, como sk57)
  que con factor ≥ 4 ya no es el tráfico. Vale escribir el kernel si el factor con 16
  filas da ≥ 3 (≥ 2 ms menos por capa QSA y por trozo de 2.048); con factor < 2, no.

### Verificación de DFlash2 con 2 a 8 filas, lista y árbol (2026-12-07, misma rama, sin placa)

**QSA con filas rechazadas (lista).** Sin error. Las escrituras de las filas rechazadas
en la KV int8 (sk47 escribe todas), en el anillo de claves crudas y en la caché
comprimida del indexador quedan fuera de lo visible (`visible = min((pos+1)//4,
seq//4)`, la aceptación es un prefijo) y el paso siguiente las reescribe. El anillo
necesita C ≥ T + 2 (el primer grupo del trozo puede empezar T + 1 posiciones atrás);
`qsa_ring_capacity(4, S, block)` da ≥ S + 4, o sea T + 3 con S = T - 1 borradores.
Prueba CPU con las emulaciones: `tests/idiotsavant/test_qsa_verificacion_cpu.py`
(`verif_qsa_emu.py`, pasos de 8 filas aceptando 0, 1, k y todas contra los pasos de una
fila: mismos bits en salida, listas, KV, comprimida y grupo abierto; control negativo
con C = 8 falla).

**Kernel de la QSA para T = 2..8.** Queda sk46 partido. Cuenta con los tiempos de
`datos/t/sk45/tiempo.json` (aislados): sk46 T = 1 P = 33 12,85 µs, T = 9 P = 9 26,78 µs;
sk58 es un bloque por fila sin partir la lista: ~100 µs por fila aunque haya 8 (latencia
de la cadena de 2051 cargas, la de sk46 P = 1 = 100,7 µs), sirve recién cuando T·P
pasaría los 82 SMs (prefill). En el perfil `dflash+...+tap_entrada` la QSA de un paso de
verificación es 474,8 µs = 10 capas × ~47,5 µs: sk46 2 lanzamientos × 10,7 µs (piezas
+ epílogo), indexador mqa 5,9 + topk 1,9 + expand 1,5, pre_indexer 6,2, sk47 5,0, resto
~6 (rmsnorm/rope/gate, memset, sigmoid). Lo que se puede ganar es de lanzamientos, no de
cuenta: variante sk46 en un solo lanzamiento cooperativo (T·P ≤ 82 bloques residentes,
barrera de grilla en lugar del epílogo aparte): *estimado* ~21 → ~15 µs por capa, sin
medir. Las filas de tiempos para la placa: `sk45_tiempo.py` mide sk46 con T = 1, 2, 4, 8
(con sus P de `elegir_piezas`) y sk58 con T = 1, 2, 4, 8 (antes, los bits de sk45_emu).

**sk59 en la placa (07-12, `test_sk59_gpu.py -s`, un pedido, D = 8192, grafo, tibio):**
T = 1 4,05 µs contra 30,26 del torch de decode (7,5×); T = 2 4,57 contra 88,23 (19,3×);
T = 4 5,30 contra 76,55; T = 8 5,61 contra 76,89 (13,7×). 9 pruebas ok; SK-90 18 ok bit
a bit.

**PLE: sk59_ple_conv** (`VLLM_Q4_PLE_CONV_SK`, `--ple-conv-sk`, apagada). Ver la
cabecera del kernel y COMO_PROBAR. Un lanzamiento en vez de los de torch en decode y
verificación; el prefill sigue por torch. Ya lleva `padre` y `ventana` para el árbol.

**SK-90: la búsqueda de la tabla PLE en int4g32** (`VLLM_Q4_PLE_I4`, apagada, sin
conectar). Copia de SK-51 que lee la fila de 72 B de DECISIONES fila 32 y entrega int8
= (v·m_g + 8) >> 4 y S' por cabeza y token; 40 registros, sin derrames, PTX-FP y SASS-FP
0. Formato por cabeza como argumento (2 bits; solo 0 = int4g32m tiene kernel). Los
n-gramas por `padre` (árbol) ya están. Falta: la tabla int4g32 cargada (conversor y
receta, otro trabajo), la proyección int8 con escala por cabeza (variante de SK-56,
`wt/cublas`) y conectar las dos en `Qwen4ExpNGramEmbedding.forward`.

**Árbol (segunda etapa), lo que falta.** Interfaz común: por pedido, las filas en orden
topológico y `padre[fila]` (-1 = la raíz, que cuelga del último aceptado; lista = la
fila anterior). Posición de cada fila = base + profundidad; slot de KV = base + índice
de la fila (como `arbol_*` del 27B).

- PLE (hecho en kernel y emulación, probado en CPU): las tomas de la conv siguen el
  camino por `padre`; después de aceptar, `ventana[9]` son las columnas del camino
  aceptado (`sk59_emu.ventana_siguiente`). Falta que el host arme `padre` y `ventana` y
  la búsqueda de n-gramas por camino (SK-51 hoy toma t-1 y t-2 del lote: en árbol tiene
  que tomar padre y abuelo, un `padre` más en sk51; sin escribir).
- QSA atención (sk46/sk58): la lista de cada fila ya es explícita; con árbol tiene que
  tener los slots de sus ancestros entre las filas del paso y no los de sus hermanos.
  sk46 y sk58 no cambian; cambia quién arma la lista (expand). sk57 (causal) no sirve
  para filas de árbol.
- Indexador: puntajes y top-k por grupos de 4 ya cerrados (no cambian). Los grupos que
  se cierran dentro del paso dependen del camino: hace falta una clave comprimida por
  nodo que cierra grupo (temporal, no en la caché), máscara por ancestros en la
  expansión y en el pre-indexador (los miembros del grupo son los ancestros, no las
  posiciones anteriores del lote). Después de aceptar: compactar KV int8 (516 B por
  token), anillo y comprimida al camino aceptado (como `arbol_runner._compactar`).
- Sin escribir ni emular: la máscara del indexador y la compactación. Es la parte grande
  de la etapa 2.

**Prueba de exactitud de la verificación** (escrita: `verif_exacta_q4.py`, volcado `VLLM_Q4_VERIF_VOLCAR`, prueba CPU de punta a punta con el modelo chico; sin correr en la placa; lo que sigue es el diseño). Qué se compara: cada
fila verificada contra el paso de una fila de su camino.

1. Captura (arranque A, `dflash`): con `VLLM_Q4_VERIF_VOLCAR=DIR` el runner guarda por
   paso de verificación, por pedido, los tokens de las filas, `padre` (lista: i - 1), la
   posición de cada fila y el top-20 de logprobs del objetivo de cada fila (antes del
   rejection sampler, todas las filas, también las rechazadas). Un `.npz` por ventana.
   Tope: las primeras 64 verificaciones por ventana.
2. Referencia (arranque B, mismo modo sin dflash): por cada fila, el camino es el prompt
   + lo aceptado hasta ese paso + los tokens de los ancestros de la fila; se pide con
   `--kl-decode` (trace replay, pasos de una fila) y se toma el top-20 de la última
   posición. Las filas de un mismo paso que comparten camino comparten pedido (en lista,
   un pedido por paso con los T tokens forzados da las T filas).
3. Comparación: KL(ref ‖ verif) por fila sobre el top-20 (como `--kl`), top-1 igual.
   Tolerancia propuesta (sin medir el ruido: T filas y una fila usan distinto P en sk46
   y otro orden de suma): media de KL ≤ 1e-3, top-1 igual en ≥ 99,5 % de las filas y
   ninguna fila con KL > 0,05; MAL si no. Filas del panel `verif ventana N` (filas,
   KL media/máx, top-1) y `verif resumen`, separadas aceptadas / rechazadas.
4. En `pruebas_q4.py`: `--verif-exacta` (pide modo `dflash`), corre A con la captura y
   después B con `--kl-decode` sobre los caminos capturados, en dos arranques avisados.
   Árbol: lo mismo con `padre` de verdad; el paso 2 ya va por camino.

Sin verificar: que el trace replay del runner V2 acepte prompts arbitrarios por fila (lo
usa `--kl-decode` con una sola secuencia por ventana) y dónde exactamente tomar los
logits de todas las filas antes del rejection sampler.
### Kernels chicos del decode: GDN en un kernel (SK-70, 2026-12-07, sin correr en la placa)

Rama `claude/qwen4-micro` (worktree `wt/micro`). Por capa GDN y paso de decode corrían
cinco lanzamientos entre in_proj y out_proj (perfil seis llaves + a8 del 06-12, µs por
llamada): `triton_poi_fused_zeros` 1,07 + `FillFunctor` 0,98 (dos rellenos que nadie
necesita) + conv 2,09 + recurrencia 6,18 + norma 1,48 = 11,8 µs. `--gdn-sin-ceros`
(bit a bit) saca los rellenos: −2 lanzamientos y ~2,0 µs por capa, ~59 µs por paso con
29 capas juntadas (con `--a8` la capa 0 no se junta). `--gdn-sk70` hace todo en
`sk70_gdn_decode1.cu` (64 bloques de 256 hilos, el último bloque de cada cabeza K hace
la norma y el estado de la conv de q y k; 46 registros, sin derrame; contrato PTX-FP
sin conversiones de bf16): −4 lanzamientos por capa; *estimado* ~4 µs por capa (lee y
escribe 1 MiB de estado por placa), ~225 µs por paso (~3,5 %), sin medir. Emulación,
fuente en CPU y cableado probados en CPU; la placa y el modelo, pendientes
(`COMO_PROBAR.md`, "SK-70"). Números de SK desde 70 para este trabajo.

**Lo que sigue en los chicos del decode (diseño, sin código; SK-71 es el GDN de varias filas; SK-73 a SK-79 reservados).**

- *QSA, SK-73* (−1 a −2 lanzamientos por capa QSA, *estimado* ~30–50 µs por paso): un
  kernel propio para T=1 que haga lo de `_fused_qk_rmsnorm_rope_gate_kernel`
  (`fused_qk_norm_rope.py:17`, compartido: se copia, no se toca; llamado desde
  `qsa.py:410` en el tramo compilado) y lo de `_qsa_pre_indexer_kernel`
  (`ops/qsa_pre_indexer.py:91`, llamado en `indexer_qsa.py:253`, dentro del op opaco),
  que no dependen uno del otro. Para fundirlos el forward de la QSA tiene que pasar el
  qkv crudo al op (`qsa.py:405-410` y la firma de `qwen4_exp_qsa_with_output`) detrás
  de una llave. Lo difícil es el pre-indexador: anillo de estado, grupos de 4 que se
  cierran con su cola de posiciones y MRoPE; la emulación tiene que cubrir los cuatro
  casos del grupo (abierto, cierra en este token, primer token, relleno). Fuera en el
  mismo paso: `w + 1` y `w + norm_beta` al cargar (`qsa_pre_indexer.py:69`,
  `fused_qk_norm_rope.py:70/92`), `/D`, `/head_dim` y `/COMPRESS_RATIO` como producto
  (`:70`, `:68`, `:268`; el último hoy es `div.full`, aproximado), cos y sin con una
  carga en vez de tres sumadas en bf16 (`:44/49`). `sk47` no entra: escribe la KV int8
  con su propia rotación (bit a bit contra su emulación); sumarlo seria −1 más pero
  obliga a copiarlo entero. Choca con `wt/qsa-prefill` en `indexer_qsa.py` (parámetro
  `seleccionar=`): el cambio ahí se limita a la llamada de la línea 253.
- *Sigmoide de la salida de la QSA* (`qsa.py:437-439`, `triton_poi_fused_mul_q4_a8_q8_sigmoid`,
  10 × 1,28 µs): va en el prólogo del GEMV W4A8 de `wt/w4` (lee la compuerta, la
  aplica y rota e int8 la fila en el mismo kernel). No se hace acá.
- *PLE, SK-72* (~15 lanzamientos eager → 1, *estimado* ~20 µs por paso): la conv corta
  de decode (`ple_layer.py:731-796`, `_short_conv_dilated_decode_batched`, más el
  `zeros_like` de `:1250`) en un kernel por canal de los 8192: índice del bloque (nulo →
  salida 0 y no escribe), los 9 de estado y x, conv dilatada de 4 tomas (estado 0, 3,
  6 y x), SiLU, escribe la salida en `conv_output` (sin `zeros_like`) y corre el estado
  en su lugar (sin `index_select`/`cat`/`index_copy_`). La suma con `gated_value` puede
  ir en el mismo kernel. Espera a que `wt/cublas` termine con `ple_layer.py`.
- *Armado del paso y muestreo* (~15 kernels de una vez por paso, ~45 µs): todo en
  `vllm/v1/worker/gpu/` (compartido). No se toca; fundirlo en uno o dos daría ~30 µs
  (*estimado*).

### GDN para la verificación de DFlash2: SK-71 (2026-12-07, cableado con `--gdn-sk71`; kernel medido en la placa, sin modelo)

Decisión del dueño: con DFlash2 el tronco nunca corre 1 fila; verifica T ≈ 8 por paso
(hasta 8), primero en cadena y después en árbol. SK-70 (1 fila) no aplica en esa
configuración; SK-71 lo generaliza (T = 1 da los bits de SK-70).

*Cómo es hoy con varias filas* (`qwen_gdn_linear_attn.py`, `gdn_cinta.py` PN122): la
conv spec de Triton con `num_accepted_tokens` (estado de 3 + K columnas; ventana del
token 0 en `nacc-1..nacc+1`), `_k_spec` (estado guardado = el de después de la fila 0
del paso anterior; reproduce `nacc-1` filas de la cinta, procesa las T, guarda el estado
tras la fila 0), `_k_escribir` (cinta de las filas 1..T-1 en otro lanzamiento: adentro
se pisaban), la norma de Triton y el relleno: 4–5 lanzamientos por capa. La cinta guarda
`g` y rehace `exp`.

*SK-71* (`sk71_gdn_verif.cu`, `sk71_emu.py`): todo en un lanzamiento (8, 8, pedidos),
cuentas por fila de SK-70. Interfaz pensada para el árbol desde ya: `padre[n][8]` (NULL =
cadena) y `camino[n][8]` aceptado del paso anterior (NULL = 1..nacc-1). Cada fila toma
ventana de conv y estado de su padre (si el padre no es la fila anterior, rehace desde
la raíz por el camino: mismas cuentas, mismos bits). La fila de cinta guarda `e = exp(g)`
y `beta` ya calculados: rehacer una fila son las mismas cuentas que procesarla, y por
eso verificar T filas da **bit a bit** lo de T pasos de 1 fila (tolerancia 0). El último
bloque de cada cabeza K escribe lo que leen todos (conv de q y k, k~, e, beta). 94
registros, 17,5 KB de shared, 2 bloques por SM.

*De sk50 (árbol 1–9, TP=1, estado fp16)*: se reusa el protocolo (estado tras la raíz +
cinta + camino aceptado), las funciones deterministas (exp, 1/x, 1/√x, softplus,
sigmoide) y el emulador de warp; no se reusa la forma cerrada del árbol con mma
m16n8k16 (con estado fp32 y 8 filas no paga: el estado fp32 no entra en mma de fp16 sin
perder lo que el fp32 compra) ni el formato de cinta fp16. **Mejora pendiente** que sí
viene de sk50: guardar `d = (v − h·k)·beta` en la cinta en vez de `v` y `beta`; rehacer
una fila pasa a ser caída + fma, sin la reducción del warp (mismos bits).

*Cableado (etapa 1, cadena)*: `VLLM_Q4_GDN_SK71=1` / `--gdn-sk71` en
`gdn_sk70_q4.py`, por el mismo op `qwen4_gdn_decode`. Decode de 1 fila y verificación
pura van por SK-71; prefill por el camino de siempre; lo demás es error (COMO_PROBAR
"SK-71"). La cinta es el buffer de PN122 de la capa (`_g122_cinta`, misma forma) con la
fila de SK-71: con la llave PN122 no escribe ni lee esa cinta en las capas juntadas
(con `--a8` la capa 0 sigue entera por PN122 con su propia cinta). Los slots son los de
PN122 (`g122_slots`). No hace falta materializar aparte: el estado guardado es el de la
fila 0 y el kernel reproduce el camino aceptado al empezar el paso siguiente; la
materialización de PN122 solo existe para la caché de prefijos (modo align), que
servir_q4.sh apaga y SK-71 rechaza al cargar.

*PN122 con el Qwen4 (verificado leyendo el despacho, 2026-12-07)*: `_k_materializar`
castea el estado a fp16 (`gdn_cinta.py:953-954,983`), pero solo se lanza en modo align
(`mamba_hybrid.py:205,409`; `gpu_model_runner.py:4414`) y `servir_q4.sh` sirve con
`--no-enable-prefix-caching`: **no corre hoy con el Qwen4 y no se pierde nada**. Si
alguien prende la caché, `_init_meta` corta con `assert ssm.dtype == torch.float16`
antes de lanzar (error, no pérdida en silencio; prueba en `test_gdn_sk70_q4_cpu.py`).
Hallazgo aparte, del mismo código compartido: los slots de cinta se asignan solo en modo
align (`actualizar_slots` dentro de `preprocess_mamba`, `v2_pre`); fuera de align
`slots_gpu()` queda en cero y **todos los pedidos usan el slot 0**. Con
`--max-num-seqs 1` no importa; con varios pedidos especulando a la vez la cinta de uno
pisaría la de otro (sin probar; afectaría a DFlash2 con concurrencia en el Qwen4 y al
27B si sirve sin caché de prefijos). SK-71 rechaza especular con `--max-num-seqs` > 1.

*Etapa 2 (árbol), diseño*: el 27B ya arma todo lo que SK-71 necesita, en buffers
estáticos para los grafos: `ancestros3_gpu()` (`[slots·(K+1), 3]`, los 3 ancestros más
cercanos de cada token con el convenio −1/−2/−3) y `camino_gpu()` (`[slots, TM]`, filas
de cinta del camino aceptado = nodo − 1, que escribe `arbol_runner.py:418,537` después
de aceptar). Cambios en SK-71 para leerlos sin copias: `padre` con un paso de fila
(`anc3[:, 0]`, paso 3) e indexado por fila del lote en vez de `n·8`; `camino` indexado
por slot (`camino[slot·TM + j]`) y con el convenio de fila de cinta (nodo − 1, hoy el
kernel espera el nodo). La ventana de la conv ya sale de los padres (no hace falta
`arbol_conv`). En el despacho: con `gdn_cinta.arbol()` y `paso_arbol_activo()`, pasar
esos dos punteros; sin árbol, NULL como hoy. Pruebas: las de árbol de `test_sk71_emu.py`
con los nuevos convenios y una de punta a punta contra `_k_spec_arbol` en la placa.

*Placa, 2026-12-07* (sin modelo; salidas enteras en `datos/t/kernels/sk71/`). Comandos,
desde `wt/micro`: `.venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p
no:cacheprovider tests/idiotsavant/test_sk71.py -s` sobre el árbol de f566814d83 con el
arreglo de la referencia que quedó en e65062728e (`2026-12-07_test_sk71_corrida2.out`;
la primera corrida, que falló en la referencia de Triton al leer las opciones sin
servidor, en `..._corrida1.out`), y lo mismo con `tests/idiotsavant/test_sk70.py -s`
sobre f566814d83 (`2026-12-07_test_sk70.out`: falló la cota del estado contra Triton,
1e-4 sin medir; corregida en 492768e615). Bit a bit contra la emulación en cadena con
rechazos, T = 1 y árbol; µs por capa y pedido (grafo, 200 reps): SK-71 7,29 / 9,78 / 14,31 / 23,67 con T = 1 / 2 / 4 / 8, contra 10,98 / 25,03 /
30,77 / 41,76 del camino spec de hoy; SK-70 5,75–5,79 con T = 1 contra 11,26 de los
tres Triton + 2 rellenos. Por eso, con `--gdn-sk71`, T = 1 va por el cuerpo de SK-70.
*Calidad contra Triton*: en 32 pasos (semilla 11) SK-70 y Triton se separan y 7,16e-3,
estado 4,05e-3; en CPU, contra el oráculo fp64, la emulación de SK-70 da y 1,84e-3 y
estado 1,05e-7 y la cuenta de Triton (cada producto de la conv redondeado a bf16,
`causal_conv1d.py:1061`) da y 7,14e-3 y estado 4,05e-3: la distancia es de Triton
(`test_sk70_emu.py::test_quien_se_aleja_triton_o_sk70 -s` en CPU sobre 0e601e0311;
salida en `datos/t/kernels/sk71/2026-12-07_quien_se_aleja_cpu.out`).

*Rotación + int8 de out_proj fundida* (diseño de `wt/w4` 7f0fa4b204, punto "salida del
GDN"): paso [5] de SK-71, el cuerpo de SK-42bf copiado sin cambios sobre la fila bf16
de la salida, en el último de los 8 bloques de la norma del pedido (contador `cnt2`).
Bit a bit con SK-42bf (CPU: fuente contra `sk42bf_emu`; placa: contra el lanzamiento
de `sk42bf_had_q8`). **Medido, pierde**: µs por lanzamiento (grafo, 200 reps, tibio)
T=1: sk71 7,31, sk71+[5] 11,70, sk42bf 4,68; T=8: sk71 21,72, sk71+[5] 52,01, sk42bf
4,68. Con T = 8 el bloque que rota hace las 8 filas en serie (~3,8 µs cada una, más el
segundo contador) mientras SK-42bf lanza un bloque por fila en paralelo: 52,0 contra
21,7 + 4,7 = 26,4. Con T = 1 gana 0,3 µs. Por eso queda detrás de su propia llave
apagada, `VLLM_Q4_GDN_SK71_Q8` (mismos números). Para que gane hay que repartir las
filas: que cada uno de los 8 últimos bloques de cabeza rote filas tras una espera de
grilla (lo que ya salió caro en HC y lineales) o un lanzamiento aparte de T bloques,
que es SK-42bf. Detrás de `VLLM_Q4_GDN_SK71_Q8=1` con `--gdn-sk71` y out_proj W4A8. `out_proj_q8` es
`gemm_int8` + la reducción de RowParallelLinear (PN120 incluido); en prefill el op
lanza SK-42bf sobre la salida de siempre. Costo: SK-71 pasa de 94 a 120 registros
(sigue en 2 bloques por SM) y 25,8 KB de shared; sin medir.

*Huella del 27B (DECISIONES fila 35, revisado 2026-12-07)*: esta rama
(a64792c517^..HEAD) cambia fuera de `qwen4_exp`/`idiotsavant` solo `vllm/envs.py`
(tres `VLLM_Q4_GDN_*`, apagadas fuera de la huella por el filtro del principal; nada en
`ignored_factors`) y `vllm/model_executor/models/config.py` (el gancho del op de corte,
dentro de la clase de config del Qwen4 y solo con una llave prendida); los dos ya están
en `FUERA_DE_LA_TRAZA`. No toca `qwen_gdn_linear_attn.py`, `gdn_cinta.py`, `gdn_salida.py`
ni `gdn_meta.py` (los lee o usa sus buffers): SK-70, SK-71, `--gdn-sin-ceros`, el op y el
`zero_()` viven en `gdn_sk70_q4.py` y `Qwen4GDNJuntas`. Al unir, `Qwen4GDNJuntas` pasa a
heredar de `Qwen4GDN` (`gdn_q4.py` del principal): conflicto chico esperable en
`gdn_juntas.py`.

*Placa, segunda vuelta 2026-12-07* (sobre d8399f1bdb; salidas en
`datos/t/kernels/sk71/2026-12-07b_test_sk70.out` y `..._test_sk71.out`; comandos:
`.venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider
tests/idiotsavant/test_sk70.py -s`, ídem `test_sk71.py -s`): las 3 y las 6 pasan. Bit
a bit: SK-70 y SK-71 contra la emulación, alternancia SK-70/SK-71, [5] contra SK-42bf.
Contra Triton con la cota medida: y 7,16e-3, estado 4,05e-3. Tiempos (tibios: grafo
repetido, sin medir en frío): sk70 5,73–5,74 contra 11,30 de hoy (T=1); sk71 7,24 /
9,78 / 14,28 / 23,68 contra 10,99 / 25,06 / 30,76 / 41,76 (T = 1 / 2 / 4 / 8).

*Lo que falta*: (1) la batería con modelo. (2) Etapa 2 según
el diseño de arriba. (3) Guardar `d` en la cinta, después de medir. (4) Prueba a nivel
modelo:
con la misma semilla, servir en modo `dflash` con SK-71 y comparar los logits de cada
token aceptado contra servir sin especular (mismo prompt, greedy): debería dar
idénticos en la GDN, y la diferencia que quede es de QSA/MoE con otro número de filas.
### Lo que queda en cuBLAS bf16 (2026-12-07, rama `claude/qwen4-cublas`)

El 19,7 % de «Proyecciones HC (cuBLAS bf16)» de la página es del perfil base del 06-12
20:44 (`q4-w4` sin llaves, `ec4c8a42c0`) y le sumaba `key_proj` de la PLE (las HC solas
son 19,2 %). Con la candidata, en decode, la HC de 1 fila va por SK-55 y el router y la
compuerta del compartido por SK-43bf; quedan tres GEMV bf16 de cuBLAS por placa:
lm_head (~0,55–0,68 ms, *estimado*: no hay perfil de la candidata), `ple.key_proj`
(41,5 µs) y `ple.value_proj` (13,1 µs), medidos en los perfiles con llaves del 06-12.

- **Análisis del perfil** (`perfil_analisis_q4.py`): SK-52..55 van con la HC; SK-56 en
  «lm_head W8A8 (SK-56)»; la categoría de la cuBLAS se llama ahora «GEMM bf16 de cuBLAS
  (HC de varias filas, PLE key/value, lm_head bf16, router sin SK-43)» y junta gemvx
  (antes en el router: es la GEMV del router sin SK-43 y también `value_proj`),
  gemv2N, gemvNSP y gemmSN; reduce_1Block va con la compuerta del compartido (su firma
  lleva `cublasLt` y caía en la GEMM). En el base, la GEMM bf16 del decode largo pasa a
  1.744 µs por paso (21,7 %). `tablas.md` suma una tabla del prefill trozo por trozo
  (ms por categoría; la QSA crece de 39 a 71 ms del trozo 1 al 15 en el base) y
  `perfil.json` trae `categorias` y `kernels` en cada trozo. Los perfiles guardados no
  se reanalizaron (`analizar --pisar` reescribe la carpeta); el test los recategoriza
  en memoria.

- **Proyecciones de la PLE en int8** (`--ple-proy-int8`, `VLLM_Q4_PLE_PROY_INT8`,
  apagada por defecto; `ple_proy_int8_q4.py`): `key_proj` + `value_proj` juntas en
  [10.240, 2.048], W·R (H2048 con los signos del proyecto) int8 por fila, convertidas al
  cargar con cache por huella; la escala global de la tabla FP8 va doblada en s (la
  búsqueda FP8 pasa a bf16 sin multiplicar: exacto); SK-42bf + SK-56 (los del lm_head
  int8, sin cambios). 20,0 MiB por placa en lugar de 40 de bf16. Sin correr en la placa:
  ni tiempo ni KL servida. *Estimado*: 21 MB a ~850–936 GB/s más SK-42bf, ~25–30 µs por
  paso contra 54,6 medidos (41,5 + 13,1); el prefill (2.048 filas) por SK-56 m2, sin
  medir contra cuBLAS. Con la llave apagada el forward de `ple_layer.py` es el de antes
  (un `getattr` y las mismas líneas). En el simulador `--ple-proy int8r` /
  `--ple-proy-variantes int8r w8r` (sin correr con el 35B; en el modelo chico el estado
  de la capa 1 se mueve 1,4 % con `int8r` y 0,8 % con `w8r`). La cuenta de la placa
  emulada (SK-42bf de `sk42bf_emu` + SK-56) contra la del simulador: max |dy|/rms 0,030
  con pesos al azar (incluye que la referencia redondea a bf16 la fila ya escalada).
- **La tabla PLE en int8 por fila** (decisión del dueño), *sin implementar*: cada token
  lee 16 filas de 128 (una por cabeza de n-grama), cada una con su escala. Lo que haría
  falta para que esa entrada llegue entera a las proyecciones: (1) rotar por bloques de
  128 (H128 con signos por cabeza, W·R con R diagonal por bloques) en vez de H2048, y
  guardar la tabla ya rotada al convertirla: así SK-42bf y el paso a bf16 sobran; (2) en
  SK-56, escala de entrada por bloque de K: hoy hay una `sx` por token y el acumulador
  s32 cubre todo K; harían falta 16 acumuladores s32 (uno por bloque de 128, dos vueltas
  del lazo de 64) sumados en fp32 con su `sx[t, bloque]` antes del epílogo — 16
  productos y sumas fp32 más por salida, que cambian el contrato `PTX-FP`/`SASS-FP` del
  kernel y piden leer 16 escalas por token; (3) SK-51 tendría que dar también las
  escalas (sumadas entre placas como hoy los bytes: cada fila tiene un solo dueño).
  Alternativa sin tocar SK-56: SK-51 desescala a bf16 y sigue SK-42bf (dos
  cuantizaciones seguidas). SK-56 es del worktree `wt/hc-fusion`: no se tocó.
- **La HC con más de una fila** (*no implementado*): `hc_int8_q4.py:336` manda 2–4 filas
  a SK-40bbf + GEMM down/inject de cuBLAS + SK-41bfm, y `hc_q4.py:259` con más de 4
  filas (`FILAS_SK41M`) vuelve al silu + F.linear (cuBLAS) + gate_mix del fork. En la
  verificación de DFlash2 (8 filas), con lecturas medidas aparte: SK-40bbf 1,8 µs, la
  GEMM down ~11,1 µs, silu + up + mezcla del fork 8,2 µs: ~21–23 µs por lectura, ~1,7–1,9
  ms por paso de verificación (81 lecturas), *estimado*. Lo que haría falta: SK-55 con
  T ≤ 16 filas (los pesos int8 de una lectura, 4,26 MB, se leen una vez para todas las
  filas; el mma s8 m16 ya cubre 16 filas; norma, compuerta y escala por fila; la misma
  barrera de grilla) y su emulación y test bit a bit con 1–16 filas como el de 1. Piso
  *estimado* ~5–8 µs por lectura con 8 filas: ~0,4–0,65 ms por paso de verificación,
  ~1,1–1,4 ms menos. El prefill (2.048 filas) se queda en cuBLAS: ahí manda la cuenta,
  no los pesos.

## Qué hacer ahora

Seguir `PRUEBAS_GPU.md` y el PLAN. Para probar: `COMO_PROBAR.md`, y solo así.

### Plan de unión de las ramas (07-12, escrito, sin hacer)

Simulado con `git merge-tree` (objetos sueltos; sin mover ramas ni el árbol) sobre la
principal con los cambios del 07-12 (embudo, `FORMA-Q4`, nombres del analizador).
Orden de la auditoría del 07-12: primero lo que deja medir (el analizador de `cublas`;
la corrección de `marlin_s16` ya está acá, copiada de 47da4d899b), después el perfil de
la candidata, y recién entonces las llaves de a una.

| paso | qué | conflictos (bloques) | tests de CPU después |
| --- | --- | --- | --- |
| 1 | unir `claude/qwen4-cublas` (trae `hc-fusion` 05314b2852: SK-56 y `--lm-head-int8`; `--ple-proy-int8`; el analizador con SK-52..56) | `simular_w4a8.py` 12, `test_perfil_q4.py` 4, `test_q4_simular.py` 2, `perfil_analisis_q4.py` 1, `COMO_PROBAR.md` 1, `ESTADO.md` 1: todos agregados de los dos lados (en el analizador quedan los nombres nuevos de acá más la categoría de SK-56) | `test_lm_head_int8_q4_cpu`, `test_ple_proy_int8_q4_cpu`, `test_q4_simular`, `test_q4_estudio_ple`, `test_pruebas_q4`, `test_perfil_q4`, `test_decisiones_q4` (SK-56 entra al embudo como principal) |
| 1b | **cerrar PN77/PN139 sobre el Qwen4**, en el mismo paso (toca `lm_head_q4.py` y `model.py`, como `--lm-head-int8`): el Qwen4 usa siempre su clase propia (bf16 por defecto, int8rg con `--lm-head-int8`), `--lm-head-bf16` queda como sinónimo sin efecto, y PN139 no se alcanza por ningún camino. El 27B igual: prueba de CPU que fije que `_is_lm_head` sigue tomando `ParallelLMHead` (27B) y nunca la clase del Qwen4, y que `lm_head_q4.clase()` da la propia con y sin llaves | — | la prueba nueva; `test_decisiones_q4` (la excepción de PN77/PN139 sale de «Ganchos») |
| 2 | **perfil de la candidata** (`perfil_q4.py base --candidata`, una corrida en la placa, con aviso al dueño): llena la columna `perfil` del embudo | — | — |
| 3 | unir `claude/qwen4-micro` (`--gdn-sin-ceros`, SK-70) | `ESTADO.md` 2, `llaves_q4.py` 1, `envs.py` 1 | `test_gdn_sk70_q4_cpu`, `test_llave_gdn_q4`, `test_sk70_emu`, `test_decisiones_q4` |
| 4 | unir `claude/qwen4-w4` (`--ar-att`, SK-60) | `COMO_PROBAR.md` 2, `envs.py` 2, `model.py` 1 (gancho GEMV junto al de lm_head int8) | `test_llave_gemv_q4`, `test_gemv_q4_cpu`, `test_ar_att_q4_cpu`, `test_perfil_q4`, `test_tiempos_q4`, `test_decisiones_q4` (**falla a propósito**: `gemv_q4.py` compara `MarlinA8Q4Kernel` por nombre; anotarlo en `ganchos`) |
| 5 | unir `claude/qwen4-qsa-prefill` (SK-57/58) | `COMO_PROBAR.md` 3, `ESTADO.md` 3 | `test_qsa_prefill_q4_cpu`, `test_sk57_sk58`, `test_decisiones_q4` |
| 6 | unir `claude/qwen4-hc-a8` (6e48f0ac1d: SK-80, SK-81, sin repliegue) | `COMO_PROBAR.md` 4, `sk55_hc_lectura_i8.cu` 1 (su contrato `// PTX-FP` y la `FORMA-Q4` de acá: quedan los dos) | `test_hc_int8_q4_cpu`, `test_sk80_cpu`, `test_pruebas_q4`, `test_decisiones_q4` (salen las excepciones `sin_ptx_fp sk53/54/55`; `receta_q4.PENDIENTES` de la HC pasa a MAL: lo exige la prueba) |

En cada paso, puntos de control:

- **Huella del 27B** (DECISIONES fila 35): `test_huella_27b.py` en verde después de
  cada unión. Las ramas declaran llaves nuevas en `envs.py` (`VLLM_Q4_GEMV`, `AR_ATT`,
  `QSA_SIG`, `GDN_SK70`, `GDN_SK71`, `GDN_SIN_CEROS`, `QSA_PREFILL_SK`, `PLE_CONV_SK`,
  `PLE_I4`, `HC_A8`, `LM_HEAD_INT8`, `PLE_PROY_INT8`, `VERIF_VOLCAR`): apagadas no
  entran por el filtro de `compile_factors`, que tiene que sobrevivir a la unión (un
  conflicto en `envs.py` se resuelve dejándolo); una variable nueva que no empiece con
  `VLLM_Q4_` mueve la huella y hace fallar la prueba.
- **Al unir qsa-prefill** (DECISIONES fila 37): una sola llave de la tabla int4,
  `VLLM_Q4_PLE_INT4`; borrar `VLLM_Q4_PLE_I4`; SK-90 detrás de `PLE_INT4` sobre la
  tabla y la S' de `ple_int4g32m.py`, reemplazando la búsqueda en torch (queda como
  oráculo en `test_ple_int4_q4.py`, que suma SK-90 contra él en la placa); levantar el
  error `PLE_INT4` + `PLE_SK`; conciliar sus `exigir` en `Qwen4ExpNGramEmbedding`;
  `model_runner.py` (bloques de `VLLM_Q4_VERIF_VOLCAR` en `sample`, fuera del grafo) a
  `FUERA_DE_LA_TRAZA`. Prueba: `test_ple_int4_q4.py`, `test_huella_27b.py` y
  `test_decisiones_q4.py` en verde.
- **Fila `vllm`** (DECISIONES fila 33): las herramientas que la rama suma o cambia
  ponen su raíz primera en `sys.path` y llaman a `llaves_q4.revisar_vllm`.
- **Sin repliegue silencioso** (DECISIONES fila 25): con la llave de la rama prendida,
  si su kernel no se puede usar, error al cargar. Se revisa el módulo de la rama antes
  de unir (hc-a8 ya lo trae: 258676a64d).
- `test_decisiones_q4` en verde: cada kernel nuevo con renglón en el embudo,
  `// PTX-FP`, y `FORMA-Q4` con `filas` de 1 a 16 si va al decode (fila 28), o la
  excepción `no_aplica_dflash` con fecha.
- La suite de CPU entera en un proceso (`CUDA_VISIBLE_DEVICES=` … `pytest
  tests/idiotsavant --confcutdir=tests/idiotsavant -p no:cacheprovider`).
- Ninguna llave entra en la candidata por unirse: eso va por `DECISIONES.md` y un perfil
  nuevo de la candidata.

Evaluación en la placa, después del perfil (paso 2) y en este orden (auditoría):
`--gdn-sin-ceros` → `--ar-att` → SK-60 → SK-70 → SK-56 → SK-57/58, `--ple-proy-int8`,
SK-80/81. **Límite**: no más de dos ramas abiertas con kernels sin probar en la placa;
una rama nueva con kernels espera a que alguna de esas pase por la placa (propuesta: lo
fija el dueño).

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

- **Pruebas**: solo como dice `COMO_PROBAR.md` (scripts con `--fondo`, seguidos con
  `/testspane`). Nada de comandos armados a mano.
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

- Determinismo entre arranques (fila 17 del TODO) RESUELTO con SK-91 en el modelo el 07-12 (ead326649b, sello
  20261207-212434): `repite ok` (hash 33d35b58f0) y `repite lp ok` (dif max 0), pp 8.580 / tg 156,9 en
  prosa, sin costo medible. El 700 del primer arranque con SK-91 (perfilado, T=2048) no volvio tras
  8d976fa552 pero queda sin causa confirmada (fused_topk no da ids fuera de rango con NaN).
- SK-91 (orden por experto del MoE, determinista) medido aislado el 07-12 (d70965c947,
  `kernel_q4.py test_sk91.py --exigir-limpio --fondo`, 13 passed): 15,8 / 15,8 / 35,2 / 38,9 us
  con T = 8 / 17 / 1502 / 2048 contra `cat` + `moe_align_block_size` 24,3 / 24,3 / 24,8 / 24,8.
  En el prefill pierde ~10-14 us por capa (~0,4-0,6 ms por trozo de 1,5-2k tokens, ~0,3 % del
  prefill, estimado). Pendiente menor: bajarlo (un solo SM con 1024 hilos para 18k pares:
  probar varios bloques con conteo por bloque; el experto 256 ya se escribe directo).
- Marlin MoE no es invariante al lugar del token ni a M (PR vllm#46639; DECISIONES
  fila 39). El orden (no determinismo entre pasadas del mismo prefill) lo arregla SK-91;
  lo otro (prefill, decode de 1 fila y verificación de 8 redondean distinto) queda para
  después: primero medirlo con `verif_exacta_q4.py`. Importa para DFlash2.
- El 0,00134 del 27B es la última medida del dueño y no está anotado cómo se midió.
  Sirve de vara orientativa. Si en el repo de la máquina está el script o el log de
  esa medición, anotar acá contra qué y sobre qué texto se midió; si es otra métrica
  que la de G1 (KL contra BF16 sobre posiciones de asistente), no se comparan directo.
- Los primeros commits de la rama llevan autor y líneas del asistente; sacarlos pide
  reescribir la historia y forzar el push. Lo decide el dueño: hasta entonces no se
  reescribe ni se fuerza nada, y si se hace conviene antes de sumar muchos commits.
- Con qué tokenizer se sirve (`tokenizer-compat/` u oficial): sale de PRUEBAS_GPU, B3.
