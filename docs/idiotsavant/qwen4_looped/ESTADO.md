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
