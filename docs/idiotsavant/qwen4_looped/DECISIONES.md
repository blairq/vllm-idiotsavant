# Decisiones del Qwen4 (registro único)

Lo decidido para el Qwen4-35B-A3B vive acá y solo acá. `ESTADO.md` cuenta cómo vamos;
`COMO_PROBAR.md`, cómo se prueba. Una decisión nueva o cambiada se escribe en este
archivo **en el mismo commit** que el código que la sirve o la vigila.

Estados: **servido** (lo sirve `--candidata` hoy), **decidido, en desarrollo** (se sabe
qué va; falta el kernel o el checkpoint), **pendiente de medir**. Guarda: lo que falla
solo si se rompe (fila del panel, test de CPU) o "sin guarda".

## La candidata

`pruebas_q4.py base --candidata` y `perfil_q4.py base --candidata` prenden las llaves y
sirven el checkpoint de este bloque. Es la misma tabla que `llaves_q4.CANDIDATA`
(`tests/idiotsavant/test_decisiones_q4.py` falla si difieren). Con el servidor arriba,
la fila `receta` (`receta_q4.py`) compara lo servido contra el resto del bloque: `ok`
si es lo decidido, `AVISO` si se sirve lo de antes a sabiendas (kernel en desarrollo,
`receta_q4.PENDIENTES`), `MAL` si no; un `MAL` corta la corrida.

```candidata
llaves: a8 kv_int8 hc_int8 hc_a8 gemm_juntas ar_moe_i8 ple_conv_sk qsa_prefill_sk ple_sk ple_int4 lm_head_int8 gdn_sin_ceros gdn_sk71 ar_att qsa_sig suma_slots router_m
modelo: q4-w4r368-ple4
huella: 789d3ac0b932
lm_head: int8rg
hc: w8a8h16
kv: int8
ple: int4g32m
tp: 2
activaciones: bf16
```

`tp` y `activaciones`: la forma con que se sirve; la cabecera `FORMA-Q4` de cada kernel
que corre en la candidata tiene que admitirla (ver «Embudo de kernels»).
`huella`: `receta_q4.huella_checkpoint` (sha256 de `config.json` y de las cabeceras de
los safetensors; 12 caracteres). Si se rehace el checkpoint, se cambia acá y en
`CANDIDATA` en el mismo commit. Sin `--candidata` las herramientas hacen lo de siempre.

Candidata del 07-12 (noche) = la corrida final «todo junto» (790bbf2c2b, sin
`--candidata`, mismas llaves; `datos/t/avance_base+hc_sk+…+router_m+moe_orden_sk+q4-w4r368-ple4.log`):
coherencia ok, tg 170,5 / 170,3 / 168,1, pp 9.356 / 9.336 / 8.846, consistencia 8,
`repite ok` y `repite lp ok … dif max 0`, hash de prosa 4bb720dd19 y de código
e1ec3d5d3c (iguales a C2, otro arranque). SK-91 ya no lleva llave (fila 41). Sin
pendientes en la receta: HC `w8a8h16` (SK-81) y PLE `int4g32m` (SK-90) se sirven; lo de
antes (`w8fh`, `fp8`, lm_head bf16) es MAL.
Confirmada con `pruebas_q4.py base --candidata --igual-que 790bbf2c2b` (ed25b382aa,
07-12 22:03): receta 6/6 ok, `igual-que ok` (4bb720dd19 / e1ec3d5d3c), `repite lp ok`,
tg 170,3 / 169,9 / 167,8, pp 9.432 / 9.337 / 8.877, scope 22,4 GiB. Candidata y paso 3
(fila 41) cerrados.

### Código congelado (fila 43)

El código de la candidata está congelado: nada bajo `vllm/` cambia (ni comentarios) sin
orden explícita del dueño; herramientas, pruebas y documentos sí. La huella es el commit
de abajo, el último con los hashes de la candidata confirmados en la placa (f658c2b5e7:
`igual-que ok` 4bb720dd19 / e1ec3d5d3c, 07-12). `test_decisiones_q4.py::
test_el_codigo_de_la_candidata_no_cambio` falla con el nombre de cada archivo de `vllm/`
que difiere de ese commit (o que no está en él). Cambiar el commit de este bloque pide
una fila de este registro que lo nombre, con la orden del dueño.

Huellas: f658c2b5e7 (fila 43, la candidata confirmada) → 91586e8a51 (fila 45: entran
los analizadores y el render `qwen4` de vLLM main; los archivos del modelo y los
kernels no cambian, y los hashes de la candidata no se volvieron a confirmar con este
árbol) → 2c8efcd7c0 (fila 46: P68/P69 no se aplican al Qwen4; solo
`vllm/idiotsavant/middleware/long_ctx_tool_adherence.py`) → 59fcd768f4 (fila 47: SK-71
acepta un pedido especulativo de 1 a K + 1 filas; solo el despacho en
`vllm/idiotsavant/gdn_sk70_q4.py`, el kernel no cambia) → 9b040cf439 (fila 49:
captura de taps para reentrenar DFlash2, apagada sin `VLLM_Q4_CAPTURA_TAPS`).

Identificadores reescritos el 08-12 (por orden del dueño se quitó de la historia no
publicada un nombre de perfil de su config, en un comentario de `pensar_q4.py`; nada más
cambia). Viejo → nuevo de los que se citan: 903bdf83b9 → 351446e89b, f0be0247f2 →
91586e8a51, 88abb4c9da → fef2910fd1, eb7473d97e → ff2e78cbb1, 7020395cd8 → 2c8efcd7c0,
bdcb0c278c → 59fcd768f4, 56de247816 → c30184d0d8. Los registros de corridas en `datos/`
(fuera de git) citan los viejos: 56de247816 y los anteriores de esa noche equivalen por
contenido a los nuevos (`vllm/` idéntico; solo cambia esa línea).

```congelado
commit: 9b040cf439
fila: 49
```

## Registro

| # | qué | fecha | quién | evidencia | estado | guarda |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Checkpoint de trabajo `datos/q4-w4r368`. `q4-w4r` se borró; `--a8` sin `--modelo` sirve `q4-w4r368` | 07-12 | dueño | `llave_a8_q4.MODELO`, `llaves_q4` (entorno de `--a8`); commit 598ce31814 (lo de `wt/w4` 746b8b81f9) | servido | `receta`: checkpoint y huella; `test_llave_a8_q4.py`, `test_perfil_q4.py` |
| 2 | lm_head nunca int4 por redondeo. Hasta el 07-12 bf16 (`--lm-head-bf16`, clase `ParallelLMHeadQ4Bf16`); desde la candidata del 07-12 int8rg (fila 3) | 07-12 | dueño + medido | ESTADO "Cabeza de salida con rotación y Hessiana": int4rg cuesta +0,003 a +0,006 de KL, int8r/int8rg/int8g ≤ 0,00016 del bf16 | vigente (bf16 ya no se sirve) | `receta`: lm_head (MAL con PN139); fila `lm_head` de pruebas_q4 sin la llave; `test_decisiones_q4.py` (la clase escapa de PN77/PN139) |
| 3 | lm_head en `int8rg` (W·R, GPTQ int8 por fila, entrada rotada int8 por token, SK-42bf + SK-56, `--lm-head-int8`, clase `ParallelLMHeadQ4Int8`). El dueño: "ahora la salida queda en 8 bits, quedo muy bien en 8" (excepción medida a «entrada y salida en bf16»). Medición **simulada** (CPU, `simular_w4a8.py --lm-head-variantes`, pareado por ventana contra `+lm_bf16`, 16 ventanas por texto): KL extra de respuesta ≤ 0,00016 (int8rg: calib.eval +0,00003 ± 0,00004, eval_27b +0,00009 ± 0,00007, eval_charla +0,00010 ± 0,00003; base 0,030 / 0,031 / 0,034). **No hay KL servida** ni top-1; tampoco velocidad aislada (entró en la tanda B con otras piezas). Peso 242,5 MiB + 0,5 de escalas por placa; el bf16 se libera al cargar | 07-12 | dueño + medido (simulación) | ESTADO «Cabeza de salida con rotación y Hessiana» (c731dc6019 / d05a27b35a) y «lm_head int8rg servido»; TODO fila 11 (tanda B 554ea3af1a); corrida final 790bbf2c2b | servido | `receta`: lm_head `int8rg` (bf16, PN139 o int4: MAL); `test_decisiones_q4.py` |
| 4 | Embedding (entrada) en bf16, a lo sumo rotado | 07-12 | dueño | memoria del dueño; no hay medición que pida otra cosa | servido | sin guarda (la receta no mira el embedding) |
| 5 | HC `w8a8h16`: pesos int8 por fila, entrada int8 con una escala por flujo, Hadamard con signos en down y up, activación intermedia en int16. `w8fh` (entrada fp16) fue un error | 07-12 | dueño + medido | `datos/t/estudio_hc_int8/lecturas.tsv` (familia `w8a8*`; c00_attn err_z w8fh 2,02e-3, w8a8 6,99e-3, w8a8h16 2,28e-3); un solo kernel para la receta: SK-81 (`--hc-a8`, `claude/qwen4-hc-a8`; 1 a 16 filas); SK-80 reemplazado y borrado 07-12 (fila 38) | decidido, en desarrollo; se sirve `w8fh` | `receta`: HC, AVISO hasta que el registro diga `1 fila por SK-81 (… w8a8h16)` |
| 6 | KV de la QSA en int8 (516 B por token) | 07-12 | medido | ESTADO "Configuración candidata del 07-12" (KL 0,0271 / 0,0329 / 0,0334) | servido | `receta`: KV; `revisar_kv_int8` de pruebas_q4 |
| 7 | Tabla PLE en int8 por fila (una escala por fila, `int8f`: RTN desde la FP8; kernels enteros puros) | 07-12 | dueño + medido | `estudio_ple.json` (int8 desde la FP8 suma 0,0008 al error relativo); simulación pareada contra el brazo FP8 (ESTADO «Tabla PLE: pareado de las variantes», 07-12): respuesta −0,0006 ± 0,0011 (10/16 ventanas), todo el texto −0,0031 ± 0,0040; vara `ruido2` −0,0004 ± 0,0009 | reemplazado el 07-12 por int4g32 (fila 10); queda como alternativa de calidad | sin guarda |
| 8 | Tabla PLE sin rotar y sin GPTQ: `int8fr` (rotada), `int8fh` (GPTQ con H por cabeza) e `int8fn` (norma restituida) no se separan de `int8f` más allá del ruido | 07-12 | medido | `estudio_ple.json` (int8_fila 0,006465 contra rotada 0,006464); pareado directo contra `int8f`, respuesta: `int8fh` −0,0010 ± 0,0008 (10/16), `int8fn` −0,0003 ± 0,0008 (9/16) | decidido | sin guarda |
| 9 | No bajar la tabla PLE original (38,4 GB): la mejor cota (cabeza 15 con sus filas BF16, `bf16c15`) contra la misma en int8 desde la original (`int8c15o`) da +0,0011 ± 0,0009 en respuesta (5/16) y +0,0004 ± 0,0049 en todo el texto; `int8c15o` contra base −0,0004 ± 0,0012 | 07-12 | dueño + medido | ESTADO «Tabla PLE: pareado de las variantes» | decidido | sin guarda |
| 10 | Tabla PLE en **int4g32** (int4 [-7, 7] por grupos de 32, 72 B por fila; «dale con int4g32, entrega int8 al kernel»): la búsqueda entrega int8 con su escala a lo que sigue. `int8f` (fila 7) queda como alternativa de calidad. Medido en calib.eval contra el FP8: respuesta +0,00022 ± 0,00069, todo el texto recortado +0,00277 ± 0,00235 (la más baja de las int4 de tabla entera); `int4c2` +0,00063 ± 0,00279 pero achica solo el rango 0; PQ de 2 y 1 bit, no. La confirmación en eval_27b y eval_charla se corre igual (COMO_PROBAR «Confirmación de la tabla PLE») y si contradice se avisa **Matiz 07-12, eval_27b** (ESTADO, pareado contra el base FP8): en respuesta ninguna variante se separa del ruido (int4g32m +0,00162 ± 0,00147, la vara ruido2 +0,00095 ± 0,00179); en todo el texto las int4 de tabla entera suben +0,014 a +0,026 (int4g32m +0,01367 ± 0,00728, recortado +0,00925 ± 0,00301; int8f +0,00088 ± 0,00477), 2 a 3 veces lo de calib.eval. **eval_charla** (07-12, `datos/t/sim/pareo_ple_charla.txt`): no repite ese costo. En respuesta int4g32m da −0,00025 ± 0,00076; en todo el texto +0,00191 ± 0,00392 y, recortado, +0,00049 ± 0,00068. int4c2 queda igual que la vara; solo se separa int4g32p (+0,0075 ± 0,0033). En todo el texto, las int4 de tabla entera dan entre +0,003 y +0,026 según el texto (eval_27b es el peor); int4c2 es la más barata en los tres y ahorra 4,02 GiB de RAM contra FP8, frente a los 8,35 GiB de int4g32m. **Decidido por el dueño el 07-12**: "usa la tabla de 4 bits, dije con todo": la tabla real convertida (`datos/q4-w4r368-ple4`, int4g32m) entra en la candidata. Pendiente menor, anotado y no condición: el pareado de calib.eval con int4g32m exacto (e int4g32p). | 07-12 | dueño + medido | ESTADO «Tabla PLE: pareado de las variantes» y «Memoria de la tabla PLE» | servido (candidata del 07-12, `--ple-int4`, SK-90) | `receta`: PLE `int4g32m` (fp8 es MAL); `test_decisiones_q4.py` |
| 11 | Sin cabeza MTP; DFlash2 al final contra el checkpoint definitivo; nada a Hugging Face sin confirmar | 12-06 | dueño | memoria del dueño | decidido | sin guarda |
| 12 | `pp` se mide en caliente: todo `pp_prosa`/`pp_codigo` anterior al 07-12 12:48 no vale | 07-12 | medido | ESTADO "Configuración candidata del 07-12" | servido (pruebas_q4) | sin guarda que lo detecte en filas viejas |
| 13 | Una corrida por cambio; KL pareado por ventana sobre los tres textos (calib.eval, eval_27b, eval_charla) | 07-12 | dueño | COMO_PROBAR, skill `pruebas-q4` | decidido | sin guarda (es de proceso) |
| 14 | `marlin_s16` (PN130) no está en el camino del Qwen4 (los GEMM densos W4A8 llaman a `ops.marlin_gemm` directo) | 07-12 | leído en el código | `a8_q4.py` (`gemm_int8` → `ops.marlin_gemm`); nota en `claude/qwen4-w4` 47da4d899b. **Sin traza que lo confirme** | decidido | fila `marlin_s16` de pruebas_q4 (dice si cargó, no si corre) |
| 15 | El 27B no cambia ni un byte: lo del Qwen4 va detrás de llaves apagadas por defecto; no se tocan listas ni huellas compartidas (p. ej. `_attention_ops` de `vllm/config/compilation.py`) sin condición; kernels nuevos en archivos nuevos con contrato `// PTX-FP`; los del 27B se copian | 12-06 | dueño | memoria del dueño; ESTADO "Reglas del trabajo" | decidido | parcial: `test_decisiones_q4.py` (ganchos por nombre); el resto sin guarda |
| 16 | Base `yanauto/Qwen4-35B-A3B-Heretic`, rehecha desde el BF16 oficial con `edit_basis.safetensors` (`--edicion`); `edit_basis_v2` no se usa | 12-06 | dueño | ANALISIS §15.11 (movido de ESTADO) | servido | sin guarda |
| 17 | Loop T=1 (`sk48`/`sk49` no se escriben) | 12-06 | medido | G0c: el loop pierde 0,00075 nats (movido de ESTADO) | servido | sin guarda |
| 18 | Rotación en todas las familias; activaciones fp16 (hoy bf16 porque la QSA del fork solo acepta bf16) | 12-06 | medido | G0a/G0b (movido de ESTADO; PLAN 3.2) | servido (rotación), en desarrollo (fp16) | sin guarda |
| 19 | Tokenizer oficial; prompts con su `apply_chat_template` | 12-06 | medido | B3 (movido de ESTADO) | servido | sin guarda |
| 20 | Tabla PLE en RAM fijada, leída por UVA (`ple_en_ram`): ~9,5 GiB por placa para KV, 19 GiB de RAM | 12-06 | medido | movido de ESTADO | servido | `revisar_ram` de llaves_q4 (RAM libre antes de arrancar) |
| 21 | Vara del KL: el 27B, 0,00134; los topes G1 (0,03) y G-HC (0,003) se vuelven a fijar con la curva de la simulación | 12-06 | medido | movido de ESTADO | decidido | sin guarda |
| 22 | Un solo modelo chico para los tests: `tests/idiotsavant/datos/q4_chico` | 12-06 | dueño | movido de ESTADO | servido | los tests que lo usan |
| 23 | Rival: Mix-33G de orcarouter (llama.cpp) en la misma placa | 12-06 | dueño | movido de ESTADO | decidido | sin guarda |
| 24 | Un kernel no está hecho hasta que aparece corriendo en el perfil de la candidata. Cada kernel o llave lleva su etapa (ver «Etapas») | 07-12 | dueño | mensaje del dueño 07-12; auditoría de kernels escritos y nunca aplicados en curso (p. ej. `sk50_gdn_decode.cu`) | decidido | sin guarda todavía (la etapa se anota a mano) |
| 25 | Con una llave prendida, si su kernel no se puede usar es error al cargar: nunca repliegue silencioso a otra receta | 07-12 | dueño | mensaje del dueño 07-12. Hoy no se cumple en todas: p. ej. `hc_int8_q4.py` con `VLLM_Q4_HC_A8=1` y sin SK-80 (ahora SK-81) avisa y sigue por SK-55 (rama hc-a8) | decidido, sin aplicar | `receta` lo ve en la HC (AVISO/MAL); el resto sin guarda |
| 26 | `--a8` se queda: bajó el decode de 173,0 a 157,2 tok/s y subió el prefill de 10k de 7.075 a 8.614 tok/s | 06-12 | medido | `pruebas.tsv` 06-12 21:00 contra 21:02, commit ec4c8a42c0 (dato de la auditoría del 07-12, no lo releí) | servido | sin guarda |
| 27 | Un kernel está **hecho** cuando su nombre aparece en `kernels.tsv` de un perfil de la candidata con árbol limpio; cada cambio de la candidata pide un perfil nuevo. Hoy no hay perfil de la candidata: ningún kernel está hecho por esta regla | 07-12 | dueño | auditoría del 07-12 | decidido | columna `perfil` del embudo (a mano) |
| 28 | Todo kernel del paso de decode se diseña para DFlash2: **etapa 1**, lista lineal de 1 a 8 filas con rechazos; **etapa 2**, árbol (un padre por fila). Las piezas con estado (GDN, QSA, PLE) traen desde la etapa 1 la interfaz de padres prevista; las sin estado (HC, lineales, expertos, router, cabeza) no cambian con el árbol. Los kernels que solo corren con más de 16 filas (prefill: SK-91; SK-57/58 en su tramo) no son del paso de decode: declaran su rango real en `FORMA-Q4` y, si no cubren 1 fila, van en `excepciones` como `forma skNN` con la pieza que cubre de 1 a 16 filas. Uno solo de T=1 (o T ≤ 2) queda «en evaluación» con «no aplica con DFlash2»: hoy SK-60, SK-70 (SK-55 salió de la candidata el 07-12: lo reemplaza SK-81) (SK-80 borrado 07-12; SK-81 escrito en la rama hc-a8; SK-60 y SK-70 pedidas a sus dueños). Los tok/s importan menos que el soporte de los kernels | 07-12 | dueño | mensajes del dueño 07-12 («el DFlash2 que tenemos ahora es malísimo, hay que entrenarlo»; «hacelo compatible varias filas, hasta 8, y luego en tree también») | decidido | `test_decisiones_q4.py`: `FORMA-Q4` y columna `filas` contra el modo dflash (lista 1–8); excepción `no_aplica_dflash`; el árbol, sin guarda hasta la etapa 2 |
| 29 | `datos/q4-dflash2` se reentrena contra el checkpoint y la receta definitivos (cambian el lm_head compartido y los taps), con captura contra el modelo servido sin DFlash2 (herramientas de la fila 49: `captura_dflash2_q4.py`, `entrenar_dflash2_q4.py`; sin correr todavía); nada a Hugging Face sin confirmar | 07-12 | dueño | mensaje del dueño 07-12 | pendiente | sin guarda |
| 30 | Falta una prueba de exactitud de la verificación: logits por token de K filas contra K pasos de 1 fila | 07-12 | dueño | mensaje del dueño 07-12 | pendiente (prueba sin escribir) | sin guarda |
| 31 | Una sola carpeta de datos para el árbol principal y todos los `wt/*`: `candado_gpu.datos()` (la que está junto al árbol principal, por el directorio común de git); error si junto al worktree hay otra carpeta `datos` distinta. El candado de la GPU vive ahí y al soltarse dice «libre» | 07-12 | dueño | `wt/datos` es un enlace a `../datos` (06-12 21:57): las 22 filas de `tiempos.tsv` del 07-12 (hc_a8, 6e48f0ac1d) y el candado ya eran los del proyecto; sin el enlace, `parents[N] / "datos"` daba otra carpeta | servido | `test_candado_gpu.py` (worktree, dos candidatos, ninguna herramienta arma `datos` desde su ruta, «libre» al soltar) |
| 32 | Formato de la tabla PLE en disco y cuenta de la búsqueda: **fijado `int4g32m`** (condicionado a que la confirmación de la fila 10 no lo contradiga). Fila de 72 B (d = 128): bytes 0..63 nibbles en complemento a 2, byte j = v[2j] (nibble bajo) \| v[2j+1] << 4, v en [-7, 7]; 64..67 m_0..m_3 en u8; 68..69 S' en fp16 little-endian; 70..71 en cero. Cuentas en fp32 y en este orden: s_g = max(\|x_g\|, 1e-30) / 7; S = max_g s_g; v = round(x / s_g) en [-7, 7]; m_g = round(255 s_g / S) en [0, 255] (con la S exacta); S' = fp16(16 S / 255), lo que se guarda (el kernel la copia sin cuentas de punto flotante). Fila toda cero: m y S' en cero; fila no nula con S' en cero o subnormal: el conversor falla con el conteo. La búsqueda entrega int8 = (v m_g + 8) >> 4 (corrimiento aritmético) y S' por cabeza y token: la misma interfaz que int8 por fila. x es el FP8 por su escala global, en fp32. Implementación: `vllm/idiotsavant/ple_int4g32m.py`; simulador `int4g32m` de `estudio_ple`; conversor `convertir_ple_q4.py`; la búsqueda de referencia en torch del servidor hasta que esté SK-51 int4 (`wt/qsa-prefill`, que no toca esos archivos). Medido en 262.144 filas de la tabla servida (`ple_int4_q4.py medir`): contra int4g32 de escalas fp32 0,62 % (p99 0,91 %, máx 1,35 %), contra FP8 9,89 % (int4g32: 9,83 %); nibbles iguales bit a bit. s_g/S: 0 de 1.048.576 grupos por debajo de 1/16 (ni de 1/4; cuantil 0,0001 = 0,34, mediana 0,87); ninguna fila con S' en cero o subnormal. `int4g32p` (potencias de 2): 11,71 % contra FP8, descartada | 07-12 | dueño + dueño de la búsqueda + medido en CPU | ESTADO «Memoria de la tabla PLE»; `datos/t/ple_int4_medida.json` | fijado; conversor y carga escritos, tabla real sin convertir | `test_ple_int4_q4.py` (conversor bit a bit con la simulación, carga en el fork igual a la simulación, la llave y el checkpoint van juntos); `receta_q4.FORMATOS_PLE` (U8 = int4g32m) |
| 33 | Toda herramienta que mide (pruebas_q4, perfil_q4, tiempos_q4, sk45_tiempo, capas_q4, simular_w4a8; y verif_exacta al unirse) importa el `vllm` del árbol desde el que se lanza y lo anota en la fila `vllm` (MAL y corta si es otro); el servidor también: `servir_q4.sh` usa el `.venv` del árbol principal con `PYTHONPATH` = su árbol y escribe `servir_q4: vllm de …`, que `levantar()` revisa (fila `vllm serv`). El `.venv` instala el principal como editable (buscador al final de `sys.meta_path`): desde un worktree, sin esto, `python archivo.py` medía el principal mientras la fila `codigo` decía el commit de la rama | 07-12 | dueño (coordinador) | `wt/qsa-prefill` eaa1e0e403 (`revisar_vllm`); verificado por lectura que `tiempos_q4 --solo hc_a8` en 6e48f0ac1d midió `wt/hc-a8` (`python -m pytest` con `cwd` en la rama pone la rama primera en `sys.path`); las fuentes `ar` y `ple` (`python benchmarks/…`) no lo tenían | aplicado | `test_panel_q4.py` (las seis ponen su raíz y llaman a `revisar_vllm`; `servir_q4.sh` exporta `PYTHONPATH` y escribe la línea; `levantar` la revisa) |
| 34 | Una herramienta con panel que termina por una excepción deja `MAL excepcion <Tipo>: <primera línea>` en el registro y en el estado de testspane, cerrado o no el panel (`panel_q4.principal` envuelve todo `__main__`); una `SystemExit` con mensaje o código distinto de 0 también | 07-12 | dueño (coordinador) | dos corridas del 07-12 terminaron por excepción con el aviso igual al de una buena | aplicado | `test_panel_q4.py` (incluye que toda herramienta con `Panel(` pase por `principal`) |
| 35 | Las llaves `VLLM_Q4_*` apagadas no entran en la huella de la compilación (`envs.compile_factors`): la del 27B es la de antes del Qwen4; prendidas sí entran. Medido en CPU con el entorno vacío: antes del arreglo la huella con las 11 llaves unidas apagadas era `19573090…` contra `3f7b8df3…` de envs.py antes de la primera llave (e7dc66150e^): **el 27B recompilaba una vez (regresión del 06-12 al 07-12)**; con el arreglo, `3f7b8df3…`. Las otras dos partes de la clave: la configuración del 27B (`VllmConfig.compute_hash` `c85e7cd92b`, `ModelConfig`, `CompilationConfig`, `splitting_ops` y `_attention_ops`, en CPU) es igual a la de antes del trabajo del Qwen4 (c7123984b6^); los archivos trazados no: `qwen_gdn_linear_attn.py` (lo traza el 27B; entra entero en la huella del código) tenía el cambio del kernel MTP fundido del Qwen4 desde 0bba531f42 (06-12): **segunda regresión**, arreglada devolviendo ese archivo al de antes y llevando el cambio a la subclase `Qwen4GDN` (`nvidia/gdn_q4.py`). Cambiar un archivo compartido de vllm/ fuera de `qwen4_exp`/`idiotsavant` pide anotarlo en `FUERA_DE_LA_TRAZA` con el porqué | 07-12 | dueño (coordinador) + medido | aviso del worker de `wt/w4` | aplicado en el principal; punto de control al unir cada rama (ESTADO, plan de unión) | `test_huella_27b.py` (fija la huella del entorno y exige que cada `VLLM_Q4_*` prendida la mueva; configuración del 27B igual a la de antes; archivos compartidos cambiados solo los anotados fuera de la traza) |
| 36 | Con más de una fila (verificación de DFlash2), las barreras de grilla y los kernels persistentes perdieron siempre; lo que rinde es quitar lanzamientos alrededor de Marlin/cuBLAS. Marlin no depende de T (1 a 8 filas iguales) y SK-42bf cuesta ~3,7–4,2 µs por lineal. En el MoE A8 lo que crece con T son los expertos distintos, no las filas: Marlin 24,33/30,43/44,60/69,45 µs con 9/17/32/59 expertos (T=1/2/4/8) contra 24,37/25,88/28,92/30,91 con las filas iguales (9 expertos), y el núcleo moe8 entero 40,60/50,33/72,27/97,79 (`datos/t/kernels/sk60/placa_moe8_2026-12-07.log`, `wt/w4` 3f94f33b5d) | 07-12 | medido en la placa | ESTADO de `wt/w4` (SK-60), `wt/hc-a8` (SK-81 persistente contra tres lanzamientos), `wt/micro` (SK-71). `--ar-att` (rama w4) da los mismos bits que NCCL en la placa: «AR att 1/2/7/63×2048 y 5×192, rangos 0 y 1: 0 distintos de NCCL», corrida única `test_sk60.py` + `test_ar_att_q4.py`, 49 pasan (`scratchpad/w4/placa_sk60.log` del 07-12 16:48; a copiar a `datos/t/kernels/` por el dueño de w4) | criterio | sin guarda |
| 37 | La tabla PLE int4g32m tiene UNA llave, `VLLM_Q4_PLE_INT4`: al unir `claude/qwen4-qsa-prefill` se borra `VLLM_Q4_PLE_I4`; SK-90 (búsqueda int4g32m, bit a bit en la placa) se conecta detrás de `PLE_INT4` leyendo la tabla y la S' que deja `ple_int4g32m.py` y reemplaza a la búsqueda de referencia en torch, que queda solo como oráculo de prueba; la incompatibilidad `PLE_INT4` + `PLE_SK` se levanta (con `PLE_INT4` la búsqueda es SK-90). Sus líneas de `exigir` en `Qwen4ExpNGramEmbedding.__init__` se concilian con la carga en la misma clase. `v1/worker/gpu/model_runner.py` (dos bloques detrás de `VLLM_Q4_VERIF_VOLCAR`, en `sample`, fuera del grafo) va a `FUERA_DE_LA_TRAZA` con ese porqué | 07-12 | dueño (coordinador) | mensaje del 07-12 | aplicado al unir qsa-prefill (07-12): `VLLM_Q4_PLE_I4` borrada; SK-90 es la búsqueda con `PLE_INT4` (oráculo `ple_i4_q4.ORACULO` en las pruebas); sin probar en la placa conectada | ESTADO, plan de unión (paso de qsa-prefill): `test_ple_int4_q4.py` con SK-90 contra el oráculo, `test_huella_27b.py`, sin `VLLM_Q4_PLE_I4` en envs.py |
| 38 | La HC `w8a8h16` tiene UN solo kernel: SK-81, de 1 a 16 filas por un solo camino (`sk81_a16` aparte + `sk81_up_aq`; `wt/hc-a8` e6f0fe2a58; antes «1 a 8; 9 a 16 por bf16»). Medido frío/tibio µs (`datos/t/kernels/sk81/v4_a16_aparte_tiempos.txt`, en 9f812bd9ca): T=1 16,06/12,88 (SK-55 14,15/12,50), T=2 16,18/13,72, T=4 16,29/13,79, T=8 16,91/14,73, T=16 20,01/18,17, contra el camino bf16 de hoy (SK-40bbf + cuBLAS + SK-41bfm) 20,28/22,14/23,32/24,42 frío en T=2/4/8/16; 51 pasan bit a bit. SK-80 se borra (en `wt/hc-a8`, lo hace su dueño): medido T=1 16,38/15,17 µs frío/tibio contra SK-81 15,74/13,16. SK-53/54/55 (receta `w8fh`, la que se sirve hoy) siguen hasta que SK-81 esté medido en el modelo; ahí se retiran con otra decisión | 07-12 | dueño | mensaje del dueño 07-12 («borrá el kernel viejo de la HC y dejá uno solo») | decidido; el borrado, en la rama | `receta`: HC, AVISO hasta `1 fila por SK-81 (… w8a8h16)`; embudo `sk80` |
| 39 | Hallazgo: el Marlin MoE (`moe_wna16_marlin_gemm`) no da lo mismo para un token según su lugar en el bloque ni según M: la reducción en K se corta por tile (Stream-K, `parallel` = bloques del MoE) y `block_size_m` y la configuración de hilos dependen de M (fuente: PR vllm#46639, "Support batch invariance for WNA16 Marlin MoE"). Dos problemas aparte: (1) el orden dentro de cada experto que deja `moe_align_block_size` (atomicAdd) cambia de una pasada a otra y con él el redondeo del MoE: se arregla con SK-91 (kernel propio, el único camino desde la fila 41; el compartido del 27B no se toca; el sort `VLLM_Q4_MOE_ORDEN_ESTABLE` fue solo la confirmación); (2) prefill, decode de 1 fila y verificación de 8 con distinto M redondean distinto: se trata después de SK-91, midiendo primero con `verif_exacta_q4.py` cuánto difieren sobre los mismos tokens; no se arregla ahora | 07-12 | dueño (coordinador) | fila 17 del TODO; corrida a8ebe71221 (candidata + `--moe-orden-estable`, llave ya borrada, + `--volcado-capas`: repite lp ok, `volcado orden ok`, sin diferencia en las cuatro comparaciones) | (1) SK-91 en la placa (test_sk91 37 passed, 86417d2431) y en el modelo con la candidata (ead326649b: repite y repite lp ok, sin costo medible; TODO fila 17); único camino del Qwen4 (fila 41); (2) abierto | `test_determinismo_q4_cpu.py` (emulación de SK-91 contra la fase 3 de SK-43bf y contra moe_align ordenado, cableado y llave), `test_sk91.py` por `kernel_q4.py` |
| 40 | Toda prueba y todo proceso largo van por el panel. El dueño: "todo todo todo test va siempre por el panel"; "y todo proceso largo tambien siempre por el panel". Ningún `pytest` suelto (tampoco de CPU ni de kernel de segundos) ni Python en línea leyendo registros o npz: `lanzar_q4.py pruebas … [--cpu] --fondo` (tandas, fila por archivo y por prueba que falla; en CPU espera el candado), `kernel_q4.py` es su alias; procesos largos con su `--fondo` o `lanzar_q4.py herramienta NOMBRE` | 07-12 | dueño (coordinador) | `COMO_PROBAR.md` regla 0 y sección «Pruebas de CPU y procesos largos» | vigente | `test_decisiones_q4.py::test_toda_prueba_por_el_panel` (ningún `pytest` suelto en `COMO_PROBAR.md`; la regla escrita), `test_lanzar_q4.py` |
| 41 | SK-91 es el único orden por experto del MoE del Qwen4. El dueño: "no lo uses para qwen4" (por `moe_align_block_size` de vLLM: atomicAdd, el orden dentro de cada experto cambia de una pasada a otra y Marlin MoE depende de la posición, fila 39). Se borran el llamado a `moe_align_block_size` de `moe_q4.router_fork`, `moe_q4.orden_estable` y las llaves `--moe-orden-estable` (`VLLM_Q4_MOE_ORDEN_ESTABLE`) y `--moe-orden-sk` (`VLLM_Q4_MOE_ORDEN_SK`): con el MoE propio (`--router-sk`) SK-91 va siempre. Un MoE del Qwen4 que no va por el propio es error al cargar, con el motivo: (A) `VLLM_Q4_ROUTER_SK` apagado, (B) `no_cabe` (p. ej. expertos del MTP en bf16). Excepción nombrada: `--moe-generico` (`VLLM_Q4_MOE_GENERICO=1`), nunca implícita: ese MoE va por el de vLLM con el aviso "orden por atomicAdd, no determinista" y la fila `llave MoE generico AVISO` en cada corrida que la lleve; `--candidata` la rechaza; la etapa `vllm` de `capas_q4.py` la pone explícita (COMO_PROBAR). Fuera de alcance, anotado: el árbol `vllm/models/qwen4_exp/amd` (no usa el MoE propio; queda con el de vLLM) | 07-12 | dueño (coordinador) | corrida final todo junto (790bbf2c2b: hash prosa 4bb720dd19 y código e1ec3d5d3c, iguales a C2 en otro arranque; repite lp ok dif max 0) | aplicado | `test_determinismo_q4_cpu.py::test_qwen4_no_usa_moe_align_block_size` (AST: ningún `.py` de `vllm/idiotsavant` ni de `vllm/models/qwen4_exp` salvo `amd` lo importa ni lo llama; los comentarios valen) y `::test_sk91_unico_camino_y_moe_generico`; `test_moe_q4_aplica.py` |
| 42 | Las pruebas de DFlash2 van en inglés. El dueño: "las pruebas de dflash2 hacelas todas en ingles". Con `dflash`, `pruebas_q4.py` y `verif_exacta_q4.py` usan `textos_en_q4.py` (documento, calentamiento, pedidos, coherencia y una función estilo HumanEval/MBPP sin documento, fila `funcion`); castellano solo con `--es`, como fila aparte. `reasoning_effort` explícito (`--esfuerzo`): por defecto `high` con dflash en las dos herramientas (también con `--es`), `low` en base y `mtpN` (los hashes de la candidata); la coherencia siempre `low`; la fila `textos` dice siempre el nivel, y va en `pruebas.tsv`. El dueño: "siempre lo uso con thinking med la verdad , max para planificar, med para codificar ."; al saber que el Qwen4 no tiene medio (solo off/low/high/xhigh: `encoding_qwen4.py` rechaza medium y max): "alto entonces seria." / "high". La batería dflash sigue en greedy para que repita; la ficha oficial pide, con pensamiento, temperature 1.0 / top_p 0.95 / top_k 20 (en greedy hubo loops literales en el pensamiento), así que `--muestreo ficha` suma una sección opcional con esos valores y semilla fija que mide tokens por paso con muestreo, la aceptación del uso real. Los hashes y números de dflash anteriores (castellano, `low`; el 2,41 de tokens por paso) no se comparan con los nuevos | 07-12 | dueño (coordinador) | mensaje del 07-12 | aplicado (rama `claude/qwen4-dflash2-ingles`) | `test_pruebas_q4.py::test_idioma_de_la_bateria`, `::test_usar_textos_y_volver`, `::test_textos_en_largos`, `::test_esfuerzo_por_defecto_high_con_dflash`, `::test_muestreo_ficha_va_en_el_pedido_y_en_la_fila` |
| 43 | El código de la candidata está congelado: nada bajo `vllm/` (ni comentarios) cambia sin orden explícita del dueño; herramientas, pruebas y documentos sí. El dueño, al ver que se habían agregado líneas `// FORMA-Q4` a seis kernels ya validados (448df59946): "me parece raro que te hayas puesto a cambiar kernels que paso" / "ya teniamos estabilizado el codigo". Esas seis líneas se revirtieron (los `.cu` byte a byte como en f658c2b5e7) y la forma de esos kernels pasó al bloque `formas`. Huella: commit f658c2b5e7 (bloque `congelado`, el último con 4bb720dd19 / e1ec3d5d3c confirmados en la placa); cambiarla pide otra fila que nombre el commit nuevo | 07-12 | dueño (coordinador) | mensaje del 07-12 | aplicado | `test_decisiones_q4.py::test_el_codigo_de_la_candidata_no_cambio`, `::test_embudo_sin_faltas_fuera_de_las_excepciones` (bloque `formas`) |
| 44 | La plantilla de chat del Qwen4 es la oficial (`encoding_qwen4.py` y `tokenization_qwen4.py` de huggingface.co/Qwen/Qwen4-35B-A3B, main e45bb9529f), byte a byte, y no se modifica ni se proponen cambios. El dueño: "usa la plantilla oficial de qwen4, froggeric no tiene aun plantilla mejor". Si la prueba de igualdad de ids por el camino de chat muestra un problema, se arregla de nuestro lado (render del chat en el fork, analizador). El chat del Qwen4 arma los ids con el render nativo (`vllm/renderers/qwen4.py`, de vLLM main, modo de tokenizer `qwen4` elegido por la arquitectura) y ninguna plantilla Jinja participa: ninguna herramienta del Qwen4 pasa `--chat-template` (el dueño: "estabamos usando en 27 una plantilla no oficial de froggeric tene cuidado no uses esa"); si es de la plantilla misma, se informa como hallazgo. `reasoning_effort: "medium"` queda rechazado como en la oficial y tiene que llegarle al cliente como error 400 claro con los valores válidos; el alias medium→high no va en el servidor (lo hace la configuración derivada de opencode, del lado del cliente) | 07-12 | dueño (coordinador) | git blob ids de los dos archivos iguales a los `oid` de la API de Hugging Face (07-12) en `q4-tok-oficial`, `q4-w4` y `q4-w4r368-ple4` | aplicado | `test_plantilla_oficial_q4.py` (sha256 y blob id de los dos archivos en las tres carpetas); `test_chat_ids_q4.py::test_ninguna_plantilla_jinja_en_el_qwen4`; `test_chat_ids_q4.py` (ids del camino de chat iguales a los de la plantilla oficial; medium/max dan ValueError con los valores válidos, que el servidor devuelve como 400) |
| 45 | Los analizadores `qwen4` de vLLM main entran al árbol, con el render nativo: nuevos `vllm/parser/qwen4.py`, `vllm/tool_parsers/qwen4_engine_tool_parser.py`, `vllm/reasoning/qwen4_engine_reasoning_parser.py` y `vllm/renderers/qwen4.py`; registro en `vllm/parser/engine/registered_adapters.py`, `vllm/tool_parsers/__init__.py`, `vllm/reasoning/__init__.py`, `vllm/renderers/registry.py`, `vllm/tokenizers/registry.py` y `vllm/config/model.py` (modo de tokenizer `qwen4` para nuestra arquitectura; ninguna herramienta del Qwen4 pasa `--chat-template`: con el Jinja de compatibilidad vLLM re-tokenizaba como texto la salida del codificador). Fusión de `claude/qwen4-chat` 351446e89b y del arnés `claude/qwen4-opencode` 5a866ba5ac. El dueño: "traete todo eso de qwen4 de vllm head"; "no se puede entrenar dflash2 sin los analizadores nuevos de qwen4". Huella del bloque `congelado`: 91586e8a51 (antes f658c2b5e7, fila 43). El render nativo no corrió contra un servidor vivo al fusionar | 07-12 | dueño (coordinador) | mensaje del 07-12 | aplicado (sin corrida en la placa todavía) | `test_decisiones_q4.py::test_el_codigo_de_la_candidata_no_cambio`, `test_qwen4_upstream_parser.py`, `test_chat_ids_q4.py` |
| 46 | El recordatorio P68/P69 del 27B (`vllm/idiotsavant/middleware/long_ctx_tool_adherence.py`, llamado desde `serving.py` del chat) no se aplica al Qwen4: `apply_hook` vuelve sin tocar el pedido con `reason` "qwen4: sin recordatorio" si el servidor es Qwen4 (la misma señal del render nativo: `tokenizer_mode` `qwen4` o arquitectura `Qwen4MoeForConditionalGeneration`/`Qwen4ExpForConditionalGeneration`) y deja una vez el aviso `[Q4] P68/P69 no se aplican`. Con el 27B el archivo da la misma salida que antes (ff2e78cbb1). Motivo: el recordatorio pega `<tool_call>` escrito como texto al último mensaje user/tool; en el Qwen4 entra como datos y el modelo lo copia deletreado (`<` `tool` `_call` `>` en vez del token 248058), y la llamada llega como `content` (corrida t1.0: 6 de 84 respuestas); además lo discute en el pensamiento y el párrafo PARALLELISM empuja a delegar. El dueño: "arreglalo donde lo veas mal"; "PRIMERO TERMINA CON VLLM". Huella del bloque `congelado`: 2c8efcd7c0. Lo demás del 27B en el camino de chat (PN176, G169, PN175, P107…) queda inventariado y sin tocar hasta orden | 08-12 | dueño (coordinador) | ids de la corrida t1.0 (coordinador) | aplicado (sin corrida en la placa) | `test_p69_qwen4.py` (Qwen4: el último mensaje queda igual y un aviso; 27B: misma salida que el archivo de ff2e78cbb1); `test_decisiones_q4.py::test_el_codigo_de_la_candidata_no_cambio`; `test_huella_27b.py` |
| 47 | SK-71 (`--gdn-sk71`, candidata) con DFlash2: un pedido especulativo trae de 1 a K + 1 filas, no siempre K + 1. Con PN122 y el runner V2 el decode sin borradores va por el camino especulativo como 1 fila (`mamba_hybrid.py`, «decode sin borradores»), y los borradores recortados traen 2 a K; el despacho exigía T = K + 1 = L − 2 y el arranque `pruebas_q4.py dflash --candidata --tap-hc attn_in_next --muestreo ficha` del 08-12 murió en el calentamiento (`warmup.py`, paso sin borradores tras uno de 8): «1 pedidos con 1 filas y estado de la conv de 10 columnas: SK-71 pide T = 8 = L - 2». `lanzar_sk71` acepta ahora, con L = K + 3, K + 1 filas por pedido o un solo pedido con 1 a K + 1 (el kernel toma las filas de `cu` y la ventana de las columnas del camino aceptado, nacc − 1 .. nacc + 1 ≤ K + 2); sigue siendo error lo demás (más de K + 1 filas, varios pedidos con T distinto, L ≠ K + 3). `sk71_gdn_verif.cu` no cambia; el decode sin especular (la candidata sin DFlash2) no pasa por esa rama y su mensaje es el mismo. La emulación `sk71_emu.paso` admite 1 ≤ T ≤ L − 2 y un camino del paso anterior más largo que T. El dueño, 2026-12-08: "estas autorizado a tocar kernels para este proceso de hacer andar dflash2, entrenarlo, etc. pero no para tener retrocesos de codigo, se acepta algun kernel nuevo no muy optimizado con algo de perdida de velocidad obviamente, y los kernels principales de dflash2 pueden tener perdida de velocidad." Huella del bloque `congelado`: 59fcd768f4. Sin corrida del modelo con DFlash2 todavía; hallazgo aparte, sin tocar: la PLE (`ple_conv_q4.py` y el camino torch) recibe el decode sin borradores como decode sin especular y no aplica el nacc − 1 del paso anterior (sin verificar) | 08-12 | dueño (autorización) + coordinador | corrida del 08-12 02:09 (`servidor_dflash+…+ficha_20261208-020904.log`); `test_sk71_variable_rows.py` 11 passed en la placa | aplicado (sin corrida del modelo) | `test_sk71_variable_rows.py` (emulación con T variable igual a pasos de 1 fila; kernel bit a bit contra la emulación; despacho y errores), `test_gdn_sk70_q4_cpu.py`, `test_decisiones_q4.py::test_el_codigo_de_la_candidata_no_cambio`, `test_huella_27b.py` |
| 48 | Con DFlash2 la verificación de 8 filas difiere del camino de una fila lo mismo que el camino de una fila de sí mismo (prefill vs decode); no es un defecto de DFlash2. Corrida `verif_exacta_q4.py dflash --candidata --tap-hc attn_in_next --vara 8` (principal en 0eaf1fe8b6): verificación, 832 filas, 382 aceptadas con KL media 2,21e-2 (max 1,99) y top-1 96,6 %; vara (la misma fila de referencia con los últimos 8 tokens por decode, contra la de prefill), 832 filas con KL media 2,89e-2 (mediana 3,3e-3, max 1,90) y top-1 95,4 %. Por ventana, KL media verificación / vara: 4,35e-2 / 4,77e-2, 6,2e-3 / 1,69e-2, 2,99e-2 / 3,30e-2, 8,7e-3 / 1,36e-2: la verificación nunca queda por encima. En las mismas 382 aceptadas (`verif_analisis` sobre el `.npz`): verificación 2,21e-2 contra vara 1,67e-2 (x1,32), top-1 96,6 % los dos; la diferencia, 5,4e-3, es una sola fila de cola (hay de 1,9–2,0 nats en los dos lados y cada una suma ~5e-3 a la media). El error se concentra donde la referencia duda (margen del top-1 < 3 nats) y no crece a lo largo de la ventana; el volcado fuera de ventana (VolcadoMal de la primera corrida) era de la herramienta (`repartir` por pedido). La tolerancia absoluta (KL media 1e-3) queda como propuesta sin calibrar: con `--vara` el veredicto de `verif_exacta` es relativo, ok si en las aceptadas la KL media ≤ 2 × la de la vara en esas filas y el top-1 ≥ el de la vara − 3 puntos (margen en `verif_exacta_q4.py`, `MARGEN_KL` y `MARGEN_TOP1`, con su cuenta). Por qué difieren prefill y decode en la candidata: nota en `TODO.md` (sospechoso principal: el estado bf16 por trozos de la GDN en el prefill, amplificado por A8); sin tocar, el camino está congelado (fila 43) | 08-12 | coordinador | `datos/t/verif/avance_dflash+…+tap_attn_in_next+vara8.log` y su `.npz` | aplicado (herramienta) | `test_verif_exacta_q4_cpu.py::test_verdict_relative_to_the_vara`, `::test_verdict_without_vara_is_absolute_and_says_it_is_uncalibrated` |
| 49 | Captura de taps para reentrenar DFlash2 (fila 29) por el camino que se sirve, con el modelo **sin** DFlash2: la respuesta se GENERA por decode y se capturan el prefill del prompt y cada paso de decode (no un prefill forzado de prompt + respuesta: en la candidata prefill y decode difieren, KL media 2,9e-2 y top-1 igual 95,4 % fila a fila, medido por el coordinador el 08-12). Bajo `vllm/` (diff contra 59fcd768f4): `vllm/idiotsavant/captura_taps_q4.py` nuevo; `vllm/models/qwen4_exp/nvidia/model.py` (`Qwen4ExpModel`: si la variable está, un buffer fijo `[max_num_batched_tokens, 5, oculto]` y en las capas `target_layer_ids` + 1 = 20/24/28/32/36 un `copy_` de la toma `attn_in_next` por `_tap_hc(..., toma=)`; apagada, el mapa de capas está vacío y la traza es la de siempre); `vllm/v1/worker/gpu/model_runner.py` (`sample`, fuera de los grafos: si la variable está, escribe las `num_tokens` filas reales desde el rango 0, solo con `DIR/armado` y desde la posición armada; corta con menos de 60 GB libres); `vllm/envs.py` (`VLLM_Q4_CAPTURA_TAPS` y `_CAPAS` declaradas: prendidas mueven la huella de torch.compile, apagadas no entran). Los objetivos son el top-16 crudo de cada paso de decode (`logprobs`). Herramientas: `captura_dflash2_q4.py`, `entrenar_dflash2_q4.py` (salida solo en `datos/t/q4-dflash2-v2-*`; `datos/q4-dflash2` no se toca), `--borrador` en `pruebas_q4.py`/`perfil_q4.py`/`verif_exacta_q4.py`. El dueño, 2026-12-08: "estas autorizado a tocar kernels para este proceso de hacer andar dflash2, entrenarlo, etc. pero no para tener retrocesos de codigo"; "reentrena el dflash2 lo mejor posible". Huella del bloque `congelado`: 9b040cf439. Sin corrida en la placa: el `copy_` dentro de los grafos enteros del decode y TP 2 no se probaron; tras fusionar se reconfirman en la placa los hashes de la candidata sin DFlash2 (4bb720dd19 / e1ec3d5d3c) y, si no dan, se revierte | 08-12 | dueño (autorización) + coordinador | `test_dflash2_entrenar_cpu.py` (CPU) | aplicado (sin corrida en la placa) | `test_dflash2_entrenar_cpu.py` (sin armar no escribe; rango 0; filas reales desde la armada, prefill y decode; disco; en el modelo chico el estado final bit a bit igual y los taps iguales a los EAGLE3 `attn_in_next`; una generación por decode con servidor falso da los taps y objetivos de cada paso), `test_q4_taps.py`, `test_huella_27b.py`, `test_decisiones_q4.py::test_el_codigo_de_la_candidata_no_cambio` |
| 50 | Herramientas del reentrenamiento de DFlash2 (fila 49), sin tocar `vllm/`. (a) Nombres de archivo con la etiqueta de la corrida: `panel_q4.para_archivo` deja igual una etiqueta de hasta 226 bytes (lo que entra en 255 con el prefijo y el sufijo más largos, `servidor_` y `_AAAAMMDD-HHMMSS.log`) y a una más larga le recorta el medio y le pone un hash corto de la etiqueta entera (determinista); lo usan el registro del servidor, el avance y `kl/servido_*` de `pruebas_q4.py`, la carpeta y el avance de `perfil_q4.py`, avance, volcado, registros y `.npz` de `verif_exacta_q4.py` y carpeta y registros de `pensar_q4.py`. La etiqueta entera sigue en el panel. Motivo: la etiqueta de la candidata con `+borr_…` y `+tap_…` pasaba los 255 bytes (`OSError` 36, corrida A del 08-12). Con el primer umbral (200 bytes, commit `cf34e89ebd`) la etiqueta de la candidata sin `--borrador`, que antes entraba, cambió de nombre (`~c78a062fd7~`, corrida servida del borrador actual del 08-12); con 226 vuelve a su nombre de siempre (commit del umbral, después de `cdeaaa8374`). (b) Fila `velocidad agente` de `pruebas_q4.py dflash`: 3 pedidos de agente apartados del plan de la captura (el de prompt más corto, el del medio y el más largo), con los ids grabados de `/chat/completions`, greedy y 600 tokens; tok/paso, aceptación por posición y tg por pedido y en promedio; sin plan se saltea con el motivo (commit `eb85eded20`). (c) `entrenar_dflash2_q4.py`: `--repetir GRUPO=N[,…]` sobremuestrea las anclas de un grupo (prefijo más largo; parte entera = pasadas enteras, parte fraccionaria = esa fracción de las anclas, cada pasada barajada con la semilla fija; sin la opción el orden es el de antes), filas `reparto` (tokens con pérdida por grupo) y `repetir`, y `--solo-datos` (solo esas filas, sin cargar el borrador) (commit `cdeaaa8374`) | 08-12 | coordinador | corridas servidas del 08-12 con `velocidad agente` (borrador actual, v2-base, exp1; tabla en `TODO.md`); tandas de CPU `cpu_pruebas` y `cpu_dflash2_entrenar` del 08-12 | aplicado (herramienta) | `test_panel_q4.py::test_para_archivo_acorta_las_etiquetas_largas`; `test_dflash2_entrenar_cpu.py::test_repeat_oversamples_groups_with_a_fixed_seed`, `::test_data_rows_and_training_with_repeat`, `::test_served_agent_row_uses_held_out_plan_prompts` |

### Etapas

`escrito` → `cpu` (probado en CPU) → `placa` (probado en la placa) → `aislado` (medido
aislado) → `modelo` (medido en el modelo servido) → `candidata` (corre en el perfil de
la candidata). Una etapa sin evidencia a mano se escribe con `?`.

### En evaluación (no entran en la candidata hasta medirse)

| llave | qué | rama | etapa | filas (lista; árbol) | qué falta |
| --- | --- | --- | --- | --- | --- |
| `--gemv` | GEMV W4A8 de decode en un lanzamiento (SK-60) | `claude/qwen4-w4` | cpu; placa ? | 1-2: no aplica con DFlash2 | corrida servida |
| `--gdn-sk70` | GDN de decode en un kernel (SK-70) | `claude/qwen4-micro` | cpu; placa ? | 1: no aplica con DFlash2 | corrida servida |
| `--ple-proy-int8` | `key_proj` y `value_proj` de la PLE juntas en int8 | `claude/qwen4-cublas` | cpu | ? | corrida servida |

Cuando una se aprueba: se suma a `llaves` del bloque `candidata` y a
`llaves_q4.CANDIDATA`, se saca de esta tabla y, si cambia una pieza que mira la receta,
se actualiza `receta_q4.PENDIENTES`. Todo en un commit.

## Embudo de kernels

Un renglón por kernel propio del Qwen4 y por extensión. Columnas: `donde` (principal o
la rama), `filas` (filas de token admitidas, «lista/árbol»: la lista lineal `1`, `a-b`,
`*` o `?`, y el árbol `si`, `no`, `?` o `-` si la pieza no guarda estado y el árbol no
la cambia), y por etapa `si`, `no` o `?` (sin evidencia a mano): `escrito`, `placa`
(probado en la placa), `aislado` (medido aislado), `enchufado` (hay una llamada en
`vllm/`), `modelo` (medido en el modelo: velocidad y KL), `candidata` (corre con
`--candidata`), `perfil` (aparece en `kernels.tsv` de un perfil de la candidata con
árbol limpio: es «hecho», fila 27); y la decisión con fecha. Fuente: auditoría del
07-12 (los `si` de `candidata` salen de los registros del servidor, no de un perfil);
verificado acá: los archivos, las llamadas en `vllm/` y los contratos `// PTX-FP`.

`test_decisiones_q4.py` falla si un `.cu` que no es del 27B (bloque `kernels_27b`) no
tiene renglón; si un renglón de la principal no tiene `.cu`; si `enchufado` no coincide
con que haya una llamada en `vllm/`; si uno enchufado no tiene `// PTX-FP`; o si uno con
`candidata si` no declara `FORMA-Q4` (en su cabecera o en el bloque `formas`) compatible con la candidata **y** con el modo
dflash (lista de 1 a 8 filas; fila 28). Las excepciones que
hoy fallarían van en el bloque `excepciones`, con fecha y qué las cierra.

```embudo
sk23bf | principal | */- | si | si | ? | si | si | si | no | aplicado (A8 del MoE), 06-12
sk24bf | principal | */- | si | si | ? | si | si | si | no | aplicado (--ar-moe-i8), 07-12
sk40bbf | principal | */- | si | si | si | si | si | si | no | aplicado (HC; en la candidata solo en prefill), 07-12
sk42bf | principal | */- | si | si | ? | si | si | si | no | aplicado (A8 de las lineales), 06-12
sk42bfr | principal | */- | si | si | ? | si | si | si | no | aplicado (A8 de la entrada del MoE), 06-12
sk43bf | principal | */- | si | si | ? | si | si | si | no | aplicado (router), 06-12
sk46 | principal | */? | si | si | ? | si | si | si | no | aplicado (QSA decode KV int8), 07-12
sk47 | principal | */? | si | si | ? | si | si | si | no | aplicado (escritura KV int8), 07-12
sk51 | principal | */? | si | si | ? | si | si | no | no | aplicado (busqueda PLE en FP8); tiene que admitir int8 por fila e int4 g32 con la misma interfaz (fila 32), 07-12
sk55 | principal | 1/- | si | si | ? | si | si | no | no | fuera de la candidata del 07-12 (la HC de 1 fila va por SK-81, --hc-a8); antes: no aplica con DFlash2 (solo 1 fila; lo extiende SK-81), 07-12
sk41bfm | principal | 2-4/- | si | ? | ? | si | no | no | no | en evaluacion: solo 2-4 filas, nunca se lanza con 1; decidir si se archiva, 07-12
sk53 | principal | 1/- | si | ? | ? | si | no | no | no | respaldo de sk55 (nunca se lanza si sk55 entra), 07-12
sk54 | principal | 1/- | si | ? | ? | si | no | no | no | respaldo de sk55 (nunca se lanza si sk55 entra), 07-12
sk52bf | principal | ?/- | si | ? | ? | si | no | no | no | apagado sin llave (VLLM_Q4_HC_FUSION); propuesto archivar, 07-12
sk23m | principal | ?/- | si | ? | ? | no | no | no | no | reemplazado por sk23bf (fp16 -> bf16), 07-12
sk40 | principal | ?/- | si | ? | ? | no | no | no | no | reemplazado por sk40bbf, 07-12
sk40b | principal | ?/- | si | ? | ? | no | no | no | no | reemplazado por sk40bbf, 07-12
sk41 | principal | ?/- | si | ? | ? | no | no | no | no | reemplazado por sk41bfm, 07-12
sk41bf | principal | ?/- | si | ? | ? | no | no | no | no | reemplazado por sk41bfm, 07-12
sk41i | principal | ?/- | si | ? | ? | no | no | no | no | reemplazado (la HC int8 va por sk53/54/55), 07-12
sk42 | principal | ?/- | si | ? | ? | no | no | no | no | reemplazado por sk42bf, 07-12
sk43 | principal | ?/- | si | ? | ? | no | no | no | no | reemplazado por sk43bf, 07-12
sk44 | principal | ?/? | si | ? | ? | no | no | no | no | reemplazado por sk46/sk47, 07-12
sk45 | principal | ?/? | si | ? | ? | no | no | no | no | reemplazado por sk46 (su emulacion es la especificacion de sk46), 07-12
sk50 | principal | ?/? | si | si | ? | no | no | no | no | descartado: TP=1, arbol especulativo y estado fp16; lo rehace SK-70, 07-12
sk50b | principal | ?/? | si | si | ? | no | no | no | no | descartado: como sk50; lo rehace SK-70, 07-12
sk56 | principal | */- | si | ? | ? | si | no | no | no | en la candidata del 07-12, sin perfil (--lm-head-int8; tambien --ple-proy-int8): lm_head int8rg x int8 (mma s8, acumulador s32), bit a bit contra su emulacion en la placa segun su rama (cublas/hc-fusion, ESTADO), unido apagado 07-12
sk57 | principal | */? | si | si | si | si | si | si | no | en la candidata del 07-12, sin perfil (--qsa-prefill-sk): bit a bit en la placa; aislado gana en lista causal (T=2048, KV 4096: 835 us contra sk46 2.637), sk45_tiempo eaa1e0e403; tramo mixto T=2048 frio sk57+sk58 2.370 contra sk46 3.483 us, 0 filas distintas (datos/t/sk45/tiempo.log, 5e62d8c0a8), 07-12
sk58 | principal | */? | si | si | si | si | si | si | no | en la candidata del 07-12, sin perfil (--qsa-prefill-sk): bit a bit en la placa; aislado gana en lista elegida (3.211 contra sk46 3.698 us), pierde en la verificacion T=8 (100,4 contra 26,9: queda sk46); tramo mixto T=2048 frio sk58 sola 2.865 contra sk46 3.483 us (sk57+sk58 2.370), 0 filas distintas, 07-12
sk59 | principal | 1-8/? | si | si | si | si | si | si | no | en la candidata del 07-12, sin perfil (--ple-conv-sk): bit a bit contra su emulacion en la placa; contra el camino de la candidata (torch), hasta 1 ulp de bf16 (otro orden de la conv, SiLU de fast-math; test_sk59.py); aislado gana (D=8192, tibio: T=1/2/4/8 4,05/4,57/5,30/5,61 us contra 30,26/88,23/76,55/76,89 del torch de decode), 07-12
sk90 | principal | */? | si | si | ? | si | si | si | no | en la candidata del 07-12, sin perfil (VLLM_Q4_PLE_INT4, fila 37): la busqueda de la tabla int4g32m, bit a bit en la placa contra su emulacion (test_sk90_gpu, rama qsa-prefill); conectada al unir: con la llave es la busqueda (con o sin --ple-sk), sin repliegue; la proyeccion sigue en bf16, 07-12
sk60 | principal | 1-16/- | si | si | si | si | no | no | no | aislado: pierde, apagado (1 fila empata o gana por 0,0-0,5 us; 2-8 filas pierde 0,4-5,5 us contra SK-42bf+Marlin, tabla del ESTADO de w4; test_sk60 test_tiempos_frio_tibio); --gemv solo experimento, 07-12
sk43bfm | principal | 1-8/- | si | si | si | si | si | si | no | en la candidata del 07-12, sin perfil (VLLM_Q4_ROUTER_M, 9d978c8506): bit a bit con SK-43bf (16 pasan); aislado gana, frio us M=1/2/4/8 7,88/8,40/9,73/12,70 contra SK-43bf 9,36/12,96/20,35/21,29 (datos/t/kernels/sk60/placa_sk43bfm_2026-12-07.log), 07-12
sk91 | principal | 17-8192/- | si | si | si | si | no | no | no | unico camino del MoE propio (fila 41; sin llave): el orden por experto del MoE con mas de 16 filas, determinista (sin atomicos, indices crecientes; ids fuera de 0..255 se saltean), en lugar de moe_align_block_size; emulacion sk91_emu.py; sin FP (ptx_sin_fp: cero); placa: test_sk91 37 passed (17 a 8192 filas); aislado 15,8 / 35,2 / 38,9 us con T = 8 / 1502 / 2048 contra 24,3-24,8 de cat + moe_align; modelo: candidata + --moe-orden-sk (llave ya borrada) repite y repite lp ok, pp 8.580 / tg 156,9 (KL sin medir), 07-12
sk24bfs | principal | 1-63/- | si | si | si | si | si | si | no | en la candidata del 07-12, sin perfil (--suma-slots): 0 distintos de hoy en T=1/2/4/8/63, rangos 0 y 1 (7 pasan); aislado gana, T=1/2/4/8 7,67/8,22/9,02/11,29 contra hoy 8,95/9,32/10,32/12,34 us (datos/t/kernels/sk60/placa_suma_slots_2026-12-07.log), 07-12
sk61bf | principal | 1-8/- | si | si | si | si | no | no | no | en la candidata del 07-12, sin perfil (--qsa-sig): bit a bit contra su emulacion; contra el camino de la candidata (Inductor + SK-42bf), hasta 1 ulp de bf16 en la entrada de la rotacion (otra sigmoide; sig_q4.py), 0 distintos en la muestra de la placa (9 pasan); aislado gana, T=1 4,53 contra Inductor + SK-42bf 5,29 us (T=8 4,56 contra 5,38; SK-42bf solo 4,15) (datos/t/kernels/sk60/placa_sk61bf_2026-12-07.log), 07-12
sk70 | principal | 1/? | si | ? | ? | si | no | no | no | en evaluacion (--gdn-sk70): no aplica con DFlash2 (solo 1 fila; extension pedida a su dueno), 07-12
sk71 | principal | 1-8/? | si | si | si | si | no | no | no | en la candidata del 07-12, sin perfil (--gdn-sk71): bit a bit en la placa con rechazos y arbol, despacho unificado con SK-70 (8fe0b2c5a4; sk70 3/3, sk71 6/6, datos/t/kernels/sk71/2026-12-07b_test_sk7{0,1}.out); aislado gana (tibio us por capa T=1/2/4/8 7,24/9,78/14,28/23,68 contra hoy 10,99/25,06/30,76/41,76); la rotacion fundida (paso [5], VLLM_Q4_GDN_SK71_Q8): medida, pierde con varias filas, apagada (T=8 52,01 contra 21,72 + 4,68 de SK-42bf por separado), 07-12
sk80 | claude/qwen4-hc-a8 | 1/- | si | si | si | si | no | no | no | reemplazado por SK-81, borrado 07-12 (T=1: 16,38/15,17 us frio/tibio contra SK-81 15,74/13,16; lo borra el dueño de hc-a8; fila 38), 07-12
sk81 | principal | 1-16/- | si | si | si | si | no | no | no | correcto (51 bit a bit); un solo camino de 1 a 16 filas (sk81_a16 aparte + sk81_up_aq, e6f0fe2a58); aislado frio/tibio us T=1/2/4/8/16 16,06/12,88, 16,18/13,72, 16,29/13,79, 16,91/14,73, 20,01/18,17 contra bf16+cuBLAS frio 20,28/22,14/23,32/24,42 (T=2..16) y SK-55 14,15/12,50 (T=1); la persistente con barreras perdia (T=8 36,3 contra 23,1); unico kernel de la receta w8a8h16 (fila 38); unido apagado (--hc-a8), 07-12
marlin_s16 | principal | */? | si | si | ? | no | no | no | no | extension PN130: se creia aplicada y no corre en el Qwen4 (a8_q4.gemm_int8 llama a ops.marlin_gemm directo), 07-12
marlin_q4 | principal | ?/? | si | ? | ? | no | no | no | no | extension Marlin propia, sin llamada en vllm/; propuesto archivar, 07-12
```

Kernels del 27B (no se tocan; quedan fuera del embudo) y de laboratorio:

```kernels_27b
arbol_conv gdn_arbol pn122_cinta lab_mma lab_hc_l2_prefetch sk18h_batch2 sk18h_decuant sk18h_escribir2 sk18h_prep2 sk18h_salida sk18h_union4 sk18i_batch sk18i_decuant sk18i_escribir sk18i_lado sk18i_prep sk18i_salida sk23 sk24 sk25 sk26 sk27 sk28 sk29 sk30 sk31 sk_fwht
```

(`lab_hc_l2_prefetch` es del Qwen4 pero de laboratorio: lo usa un test, no `vllm/`.)

### Forma declarada (`FORMA-Q4`)

Cada kernel propio que corre en la candidata declara en su cabecera la forma que espera,
en una línea:

    // FORMA-Q4: tp=2 filas=* entrada=bf16 estado=-

`tp` (`2`, o `*` si no depende del reparto), `filas` (`1`, `2-4`, `*`), `entrada` (dtype
de lo que lee: `bf16`, `int8`, `ids`) y `estado` (dtype de lo que guarda entre pasos:
KV, estado del GDN; `-` si nada). La prueba la compara con `tp` y `activaciones` de la
candidata (1 fila en el decode de hoy) y con el modo dflash (`filas` tiene que cubrir de
1 a 8; el árbol se exige en la etapa 2). Se aplicó a los 10 que corren hoy (valores leídos de sus cabeceras, no
medidos); los de las ramas la agregan sus dueños al unir.

Desde la fila 43 (el código de la candidata no se toca, ni con comentarios) la forma de
un kernel que no tenía cabecera `FORMA-Q4` va en este bloque, no en el `.cu`: misma
sintaxis, y de dónde sale el dato. La prueba lee la cabecera si la hay y, si no, este
bloque; un kernel con las dos, o un renglón sin `.cu`, falla. Los seis de abajo se
agregaron el 07-12 a las cabeceras (448df59946) y se revirtieron (los `.cu` quedan byte a
byte como en f658c2b5e7); los valores son los de aquel texto, leídos de las cabeceras y
de los comentarios de cada kernel, no medidos.

```formas
sk24bfs | tp=2 filas=1-63 entrada=bf16 estado=- | cabecera de sk24bfs_ar_slots.cu (suma entre placas de 1 a 63 filas), leida 07-12
sk43bfm | tp=* filas=1-8 entrada=bf16 estado=- | cabecera de sk43bfm_router.cu (router de 1 a 8 filas), leida 07-12
sk57 | tp=2 filas=* entrada=int8 estado=int8 | cabecera de sk57_qsa_causal.cu (QSA de la placa sobre la KV int8 de sk47), leida 07-12
sk58 | tp=2 filas=* entrada=int8 estado=int8 | cabecera de sk58_qsa_prefill.cu (QSA de la placa sobre la KV int8 de sk47), leida 07-12
sk59 | tp=* filas=1-8 entrada=bf16 estado=- | cabecera de sk59_ple_conv.cu (decode y verificacion de hasta 8 filas por pedido), leida 07-12
sk90 | tp=* filas=* entrada=ids estado=- | cabecera de sk90_ple_i4.cu (busqueda de la tabla int4g32m por id), leida 07-12
```

### Excepciones conocidas

Lo que las pruebas de arriba marcarían hoy y ya se sabe; cada renglón dice desde cuándo
y qué lo cierra. Se borra el renglón en el mismo commit que lo cierra (la prueba falla
si una excepción ya no hace falta).

```excepciones
llave_sin_entrada VLLM_Q4_HC_FUSION | 2026-12-07 | archivar sk52bf con VLLM_Q4_HC_FUSION y aplica_fusion (lista de archivo), o darle llave
llave_sin_entrada VLLM_Q4_QSA_PREFILL_CORTE | 2026-12-07 | parametro de --qsa-prefill-sk (corte 228, medido), no una llave: sale si se vuelve opcion de pruebas_q4
llave_sin_entrada VLLM_Q4_VERIF_VOLCAR | 2026-12-07 | carpeta de volcado de verif_exacta_q4.py (la pone la herramienta), no una llave de servir: sale si pasa a la tabla de llaves
llave_sin_entrada VLLM_Q4_LM_HEAD_INT8_DIR | 2026-12-07 | carpeta de la cabeza int8rg de --lm-head-int8 (por defecto <modelo>-cabeza), no una llave: sale si pasa a opcion de pruebas_q4
llave_sin_entrada VLLM_Q4_CAPTURA_TAPS | 2026-12-08 | carpeta de la captura de taps de captura_dflash2_q4.py (la pone la herramienta; fila 49), no una llave de servir: sale si pasa a la tabla de llaves
llave_sin_entrada VLLM_Q4_CAPTURA_TAPS_CAPAS | 2026-12-08 | capas de la captura de taps (fila 49; por defecto las del borrador), no una llave: sale si pasa a opcion de captura_dflash2_q4
```

## Para archivar o borrar (propuesto; lo aprueba el dueño, no se borró nada)

| qué | archivos | cuidado |
| --- | --- | --- |
| sk50, sk50b | `sk50_gdn_decode.cu`, `sk50b_gdn_q8.cu`, `sk50_emu.py`, `test_sk50.py`, `test_sk50_emu.py` | nadie más importa `sk50_emu`; el analizador tiene `^sk50` en el patrón del GDN (inofensivo) |
| sk41i | `sk41i_hc_compuerta.cu`, `sk41i_emu.py`, `test_sk41i.py`, `test_sk41i_emu.py` | `sk41i_emu` importa `sk41bf_emu` (que se queda) |
| sk52bf | `sk52bf_hc_norma_down.cu`, `sk52bf_emu.py`, `test_sk52bf.py`, `VLLM_Q4_HC_FUSION` (`envs.py`), `hc_q4.aplica_fusion` y su rama en `hyperconnection.py` | toca `hyperconnection.py` y `envs.py`; cierra la excepción `llave_sin_entrada` |
| copias fp16: sk40, sk40b, sk41, sk42, sk43, sk23m | los `.cu` y `test_sk40.py`, `test_sk41.py`, `test_sk42.py`, `test_sk43.py`, `test_sk23m.py`, `test_sk23m_emu.py` | **no** borrar `sk40_emu`, `sk41_emu`, `sk41bf_emu`, `sk42_emu`, `sk43_emu`: los importan `sk40bbf_emu`, `sk23bf_emu`, `sk43bf_emu`, `sk53_emu`, `sk52bf_emu`, `sk41bf_emu`, `sk42bf_emu`, `test_q4_cuant.py`, `test_hc_int8_q4_cpu.py`, `test_sim_hc_lectura.py` y otros; `test_sk23m_emu` importa `sk43_emu` |
| sk44 | `sk44_qsa_decode.cu`, `test_sk44.py` | **no** borrar `sk44_emu`: lo importan `sk47_emu`, `sk45_tiempo`, `sk45_estudio`, `estudio_a8`, `simular_w4a8`, `test_q4_simular`, `test_q4_rotacion_real` |
| marlin_q4 | `vllm/idiotsavant/kernels/marlin_q4/`, `test_marlin_q4.py` | sin llamada en `vllm/` |
| worktrees | `wt/rot-capa`, `wt/mixta` | la memoria del dueño dice no borrar `wt/mixta`: confirmar con él |
| sk41bfm | — | decidir: solo corre con 2–4 filas (con 1 va sk55) |

`sk45` no va en la lista: su `.cu` no se usa, pero `sk45_emu` es la especificación de
sk46.

## Ganchos por nombre de clase

Código del fork que elige módulos por el nombre de su clase. Un gancho así agarra
cualquier clase nueva que se llame igual (así PN139 le ponía int4 al lm_head del Qwen4
por `*LMHead`). `test_decisiones_q4.py` falla si aparece uno que no esté en este bloque
(busca en `vllm/idiotsavant`, `vllm/models/qwen4_exp` y en líneas de parches `_gNN`/
`PNNN` del resto de `vllm/`).

```ganchos
vllm/idiotsavant/kernels_legacy/lm_head_fp8_method.py  PN77 y PN139: `_is_lm_head` por `*LMHead`, sin llave (`_is_enabled` da True), desde el recorrido de `process_weights_after_loading` (model_loader/utils.py) (el Qwen4 ya no le llega: clase propia siempre, 07-12)
vllm/idiotsavant/norma_q8.py  PN156: `GemmaRMSNorm`; el Qwen4 no llama a `norma_q8.norma` (gdn_juntas recibe `_q156=None`)
vllm/idiotsavant/gemm_juntas_q4.py  propio del Qwen4: `MarlinA8Q4Kernel`, detrás de VLLM_Q4_GEMM_JUNTAS
vllm/idiotsavant/kv_sparse_gdn.py  G95: `MambaSpec`, solo con offload de KV (el Qwen4 no lo usa)
vllm/idiotsavant/arbol_runner.py  árbol de borradores: `FullAttentionSpec`, solo con tree_drafting (apagado en el Qwen4)
vllm/v1/kv_offload/tiering/spec.py  G98: `Mamba*`, solo con KV en niveles (el Qwen4 no lo usa)
vllm/idiotsavant/gemv_q4.py  propio del Qwen4: `MarlinA8Q4Kernel`, detrás de VLLM_Q4_GEMV (SK-60)
vllm/idiotsavant/placas_q4.py  propio del Qwen4: `Qwen4ExpDecoderLayer` (o subclase, por el MRO), detrás de VLLM_Q4_AR_ATT (la suma entre placas de la atención)
vllm/idiotsavant/sig_q4.py  propio del Qwen4: `Qwen4ExpQSAAttention` o subclase, por el MRO (con la KV int8 es `Qwen4QSAKVInt8`; 598b4ab1c9), y `MarlinA8Q4Kernel`, detrás de VLLM_Q4_QSA_SIG (SK-61bf)
vllm/idiotsavant/suma_slots_q4.py  propio del Qwen4: `Qwen4ExpDecoderLayer` (o subclase, por el MRO), detrás de VLLM_Q4_SUMA_SLOTS (SK-24bfs)
```

Estado:

- **PN77/PN139: cerrados para el Qwen4 al unir `claude/qwen4-cublas` (07-12, paso 1b)**:
  `lm_head_q4.clase()` da siempre una clase propia (`ParallelLMHeadQ4Bf16`, o
  `ParallelLMHeadQ4Int8` con `--lm-head-int8`), también la cabeza MTP (`nvidia/mtp.py`);
  `--lm-head-bf16` queda como sinónimo sin efecto; la fila `lm_head` espera bf16 sin
  PN139 con o sin la llave. Los dos archivos compartidos con el 27B no cambian y el 27B
  sigue en `ParallelLMHead`: lo fija `test_pn77_y_pn139_cerrados_para_el_qwen4`. La
  rama amd del Qwen4 no se tocó (sigue con `ParallelLMHead`).
- PN156, G95, G98 y el árbol: no alcanzan al Qwen4 con su configuración de hoy
  (leído en el código; sin prueba que lo fije).
- `gemm_juntas_q4`: es del Qwen4 y va con su llave.
