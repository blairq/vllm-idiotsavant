# Estado del trabajo (leer primero)

Última actualización: 2026-12-06. Quien retome el trabajo empieza por acá y actualiza
este archivo al cerrar cada sesión.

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
`dflash`. Falta la primera corrida y elegir el tap (G4).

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

El registro de PN139 (`logging.getLogger("idiotsavant.pn139")`) no aparece en el del
servidor sin que se sepa por qué; la fila `lm_head` lo reemplaza mirando el objeto.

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

- El 0,00134 del 27B es la última medida del dueño y no está anotado cómo se midió.
  Sirve de vara orientativa. Si en el repo de la máquina está el script o el log de
  esa medición, anotar acá contra qué y sobre qué texto se midió; si es otra métrica
  que la de G1 (KL contra BF16 sobre posiciones de asistente), no se comparan directo.
- Los primeros commits de la rama llevan autor y líneas del asistente; sacarlos pide
  reescribir la historia y forzar el push. Lo decide el dueño: hasta entonces no se
  reescribe ni se fuerza nada, y si se hace conviene antes de sumar muchos commits.
- Con qué tokenizer se sirve (`tokenizer-compat/` u oficial): sale de PRUEBAS_GPU, B3.
