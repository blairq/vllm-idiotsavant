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
- **Loop: T=1 (G0c, 2026-12-06).** Sobre la base el loop pierde 0,00075 nats; `sk48` y
  `sk49` no se escriben.
- **Rotación: todas las familias (G0a). Activaciones: fp16 (G0b).** Hoy se sirve en
  bf16 porque la QSA del fork solo acepta bf16 (PLAN 3.2).
- **Tokenizer: el oficial** (B3). No trae plantilla Jinja: los prompts se arman con su
  `apply_chat_template`.
- **Tabla PLE en RAM fijada**, leída por la placa con UVA (`ple_en_ram`): libera ~9,5 GiB
  por placa para KV. Usa 19 GiB de RAM.
- **KL: la vara es el 27B, 0,00134** con la última versión del fork. Los topes G1
  (0,03) y G-HC (0,003) son anteriores a ese número y se vuelven a fijar con la curva
  de la simulación.
- **Un solo modelo chico para los tests**, fijo en `tests/idiotsavant/datos/q4_chico`.
- **Rival**: Mix-33G de orcarouter (llama.cpp) en la misma placa.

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

Ninguno de los propios (`sk*`) está enchufado todavía.

| Pieza | Kernel | De dónde |
| --- | --- | --- |
| Lineales W4A16 | Marlin (`MarlinLinearKernel`) | binarios de v0.29.0 |
| Expertos del MoE W4A16 | Marlin MoE (`MarlinExperts`) | binarios de v0.29.0 |
| MoE de la cabeza MTP (BF16) | Triton (`TritonExperts`) | vLLM |
| GDN, prefill | Triton/FLA | vLLM |
| GDN, decode de un token | CUDA fundido (`fused_gdn_decode`) | binarios de v0.29.0 |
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
- Kernels propios: `sk40`–`sk44`, `sk23m`, `sk50` compilan y pasan la auditoría y la
  emulación en CPU, pero no se enchufaron ni se midieron en la placa.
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
`COMO_PROBAR.md` en ~32 s). Con la extensión todos los GEMM densos W4A8 (`apply_gptq_marlin_linear`
con entrada int8 y el down rotado de `rot_down`) van por su kernel, en cualquier
tamaño de tanda; el MoE fundido no la usa. Mismos interruptores y `--lm-head-bf16`:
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

## Qué hacer ahora

Seguir `PRUEBAS_GPU.md` y el PLAN. Para probar: `COMO_PROBAR.md`, y solo así.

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
