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
