# TODO: piezas unidas el 07-12, de a una en el modelo

Orden del dueño (07-12): primero una lista; después cada pieza **sola sobre la
candidata**, de a una corrida, por el panel y con `--fondo`. Al final, todas las que
funcionaron y ganaron juntas, y después dflash con 8 filas más la fila 16.

Ajuste del dueño (07-12, "meté muchas cosas a la vez"): las corridas van en TANDAS, y
cada fila cita la tanda que la probó.

- Corrida 0: la candidata sola.
- Tanda A, las que no cambian números (filas 3, 4, 5, 7, 8, 9, 10): candidata +
  `--router-m --gdn-sin-ceros --ple-conv-sk --ar-att --suma-slots --qsa-sig
  --qsa-prefill-sk`.
- Tanda B: A + `--hc-a8 --gdn-sk71 --ple-int4 --lm-head-int8` (filas 1, 2, 6, 11)
  sobre `q4-w4r368-ple4`.
- Tanda C, las que no caben en B, juntas donde sean compatibles: `--ple-proy-int8`
  sobre la tabla FP8, `--gdn-sk70`, `--gemv`; la rotación fundida con `--gdn-sk71`
  (filas 12 a 15; dos corridas si hace falta).
- Después dflash con 8 filas y B, más `verif_exacta_q4.py` (fila 16).

Antes de cada tanda va la prueba CPU en el modelo chico con exactamente esas llaves
juntas, hasta verde. Si una tanda falla en la placa: su fila textual, el arreglo en
CPU, y se repite la tanda. Solo si no se ve cuál falla, se parte en dos.

Cómo se corre cada fila (antes de las tandas; vale para la herramienta y las llaves):

- Herramienta: `pruebas_q4.py base`, la misma en todas las filas. Da tg y pp con
  ~1.500 tokens de prompt y con ~10k, coherencia y consistencia, en unos minutos
  contando el arranque. `perfil_q4.py` tarda más (prompt de 31k más trazas) y queda
  para el final.
- Fila 0: `--candidata`. Las demás no pueden usar `--candidata`, porque la receta corta
  con llaves de más. Van las llaves de `llaves_q4.CANDIDATA` escritas a mano, más la
  de la fila y las que esa pide, con `--modelo DATOS/q4-w4r368`.
- Antes de cada lanzamiento: la prueba CPU de esa combinación en el modelo chico (carga
  en el orden del servidor y un forward), y la placa y el candado revisados en un
  comando aparte.
- Una fila que falla anota su fila textual, su causa y su arreglo, y se repite antes de
  pasar a la siguiente.

Estados: `pendiente`, `en la placa`, `FUNCIONA` (en el modelo, con el registro citado
en la columna corrida) y `FALLA`. `test_decisiones_q4` comprueba que estén las 17
filas y que ningún `FUNCIONA` quede sin registro.

| # | pieza | llave | estado | corrida | resultado | notas |
|---|---|---|---|---|---|---|
| 0 | línea base: la candidata sola | `--candidata` | FUNCIONA | corrida 0: `pruebas_q4.py base --candidata --exigir-limpio --fondo`, commit 88b0b83131, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_sk+lm_head_bf16+a8+q4-w4r368.log` | 0 filas MAL, 9 llaves ok en los dos rangos, 2 AVISO de la receta (HC w8fh, PLE fp8). Prosa tg 157,2 tok/s (6,36 ms/paso, pp 8.607); código 156,8 (6,38; pp 8.598); 10k tg 155,0 (pp 8.613); consistencia 15 de 300 fuera del argmax; hash prosa 6df5d0ffeb, código bd2f4427fc | base para comparar; validada por el coordinador |
| 1 | HC con entrada int8, SK-81, de 1 a 16 filas | `--hc-a8` | pendiente | | | pide `--hc-int8` y `--hc-sk` |
| 2 | GDN de 1 a 8 filas en un kernel, SK-71 | `--gdn-sk71` | pendiente | | | implica sin ceros; excluye SK-70 |
| 3 | GDN de decode sin los rellenos | `--gdn-sin-ceros` | FALLA | tanda A: `pruebas_q4.py base --modelo q4-w4r368` + candidata + las 7, commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log` | FALLA (parcial): las 16 llaves ok en los dos rangos, 1 fila MAL: `coherencia MAL 'Escribí una función de Python que devuel' -> '```python def fibonacci(n: int) -> int: """Devuelve el n-ési'` (la respuesta entera no quedó guardada). No es bit a bit contra la corrida 0: hash prosa 88ffba83bc (0: 6df5d0ffeb), código c7a2f6b27e (0: bd2f4427fc), consistencia 12 de 300 (0: 15). Prosa tg 166,3 (0: 157,2; pp 9.347), código 166,1 (0: 156,8), 10k 164,2 (0: 155,0) | bit a bit; se parte: A1 = `--router-m --suma-slots --ple-conv-sk --qsa-prefill-sk`, A2 = `--gdn-sin-ceros --ar-att --qsa-sig` |
| 4 | router de 1 a 8 filas, SK-43bfm | `--router-m` | FALLA | tanda A: `pruebas_q4.py base --modelo q4-w4r368` + candidata + las 7, commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log` | FALLA (parcial): las 16 llaves ok en los dos rangos, 1 fila MAL: `coherencia MAL 'Escribí una función de Python que devuel' -> '```python def fibonacci(n: int) -> int: """Devuelve el n-ési'` (la respuesta entera no quedó guardada). No es bit a bit contra la corrida 0: hash prosa 88ffba83bc (0: 6df5d0ffeb), código c7a2f6b27e (0: bd2f4427fc), consistencia 12 de 300 (0: 15). Prosa tg 166,3 (0: 157,2; pp 9.347), código 166,1 (0: 156,8), 10k 164,2 (0: 155,0) | pide `--router-sk`; se parte: A1 = `--router-m --suma-slots --ple-conv-sk --qsa-prefill-sk`, A2 = `--gdn-sin-ceros --ar-att --qsa-sig` |
| 5 | conv corta de la PLE, SK-59 | `--ple-conv-sk` | FALLA | tanda A: `pruebas_q4.py base --modelo q4-w4r368` + candidata + las 7, commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log` | FALLA (parcial): las 16 llaves ok en los dos rangos, 1 fila MAL: `coherencia MAL 'Escribí una función de Python que devuel' -> '```python def fibonacci(n: int) -> int: """Devuelve el n-ési'` (la respuesta entera no quedó guardada). No es bit a bit contra la corrida 0: hash prosa 88ffba83bc (0: 6df5d0ffeb), código c7a2f6b27e (0: bd2f4427fc), consistencia 12 de 300 (0: 15). Prosa tg 166,3 (0: 157,2; pp 9.347), código 166,1 (0: 156,8), 10k 164,2 (0: 155,0) | se parte: A1 = `--router-m --suma-slots --ple-conv-sk --qsa-prefill-sk`, A2 = `--gdn-sin-ceros --ar-att --qsa-sig` |
| 6 | tabla PLE int4g32m, búsqueda SK-90 | `--ple-int4` | pendiente | | | modelo `q4-w4r368-ple4` (convertido el 07-12, 9,89 % contra FP8 en la muestra) |
| 7 | suma entre placas de la atención por P2P | `--ar-att` | FALLA | tanda A: `pruebas_q4.py base --modelo q4-w4r368` + candidata + las 7, commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log` | FALLA (parcial): las 16 llaves ok en los dos rangos, 1 fila MAL: `coherencia MAL 'Escribí una función de Python que devuel' -> '```python def fibonacci(n: int) -> int: """Devuelve el n-ési'` (la respuesta entera no quedó guardada). No es bit a bit contra la corrida 0: hash prosa 88ffba83bc (0: 6df5d0ffeb), código c7a2f6b27e (0: bd2f4427fc), consistencia 12 de 300 (0: 15). Prosa tg 166,3 (0: 157,2; pp 9.347), código 166,1 (0: 156,8), 10k 164,2 (0: 155,0) | se parte: A1 = `--router-m --suma-slots --ple-conv-sk --qsa-prefill-sk`, A2 = `--gdn-sin-ceros --ar-att --qsa-sig` |
| 8 | 9 slots del MoE y suma entre placas en un lanzamiento, SK-24bfs | `--suma-slots` | FALLA | tanda A: `pruebas_q4.py base --modelo q4-w4r368` + candidata + las 7, commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log` | FALLA (parcial): las 16 llaves ok en los dos rangos, 1 fila MAL: `coherencia MAL 'Escribí una función de Python que devuel' -> '```python def fibonacci(n: int) -> int: """Devuelve el n-ési'` (la respuesta entera no quedó guardada). No es bit a bit contra la corrida 0: hash prosa 88ffba83bc (0: 6df5d0ffeb), código c7a2f6b27e (0: bd2f4427fc), consistencia 12 de 300 (0: 15). Prosa tg 166,3 (0: 157,2; pp 9.347), código 166,1 (0: 156,8), 10k 164,2 (0: 155,0) | pide `--a8` y `--ar-moe-i8`; se parte: A1 = `--router-m --suma-slots --ple-conv-sk --qsa-prefill-sk`, A2 = `--gdn-sin-ceros --ar-att --qsa-sig` |
| 9 | compuerta de la QSA + int8 de o_proj, SK-61bf | `--qsa-sig` | FALLA | tanda A: `pruebas_q4.py base --modelo q4-w4r368` + candidata + las 7, commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log` | FALLA (parcial): las 16 llaves ok en los dos rangos, 1 fila MAL: `coherencia MAL 'Escribí una función de Python que devuel' -> '```python def fibonacci(n: int) -> int: """Devuelve el n-ési'` (la respuesta entera no quedó guardada). No es bit a bit contra la corrida 0: hash prosa 88ffba83bc (0: 6df5d0ffeb), código c7a2f6b27e (0: bd2f4427fc), consistencia 12 de 300 (0: 15). Prosa tg 166,3 (0: 157,2; pp 9.347), código 166,1 (0: 156,8), 10k 164,2 (0: 155,0) | la corrida con todo del 07-12 cortó al cargar: no encontraba la QSA con la KV int8 (arreglado en 598b4ab1c9); se parte: A1 = `--router-m --suma-slots --ple-conv-sk --qsa-prefill-sk`, A2 = `--gdn-sin-ceros --ar-att --qsa-sig` |
| 10 | atención del prefill, SK-57/58 | `--qsa-prefill-sk` | FALLA | tanda A: `pruebas_q4.py base --modelo q4-w4r368` + candidata + las 7, commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log` | FALLA (parcial): las 16 llaves ok en los dos rangos, 1 fila MAL: `coherencia MAL 'Escribí una función de Python que devuel' -> '```python def fibonacci(n: int) -> int: """Devuelve el n-ési'` (la respuesta entera no quedó guardada). No es bit a bit contra la corrida 0: hash prosa 88ffba83bc (0: 6df5d0ffeb), código c7a2f6b27e (0: bd2f4427fc), consistencia 12 de 300 (0: 15). Prosa tg 166,3 (0: 157,2; pp 9.347), código 166,1 (0: 156,8), 10k 164,2 (0: 155,0) | pide `--kv-int8`; se parte: A1 = `--router-m --suma-slots --ple-conv-sk --qsa-prefill-sk`, A2 = `--gdn-sin-ceros --ar-att --qsa-sig` |
| 11 | lm_head int8rg, SK-42bf + SK-56 | `--lm-head-int8` | pendiente | | | excluye `--lm-head-bf16`; artefacto `q4-w4r368-cabeza` (valida en CPU) |
| 12 | key_proj + value_proj de la PLE en int8 | `--ple-proy-int8` | pendiente | | | sola sobre la tabla FP8: no va con `--ple-int4`. Adaptarla a int4g32m es trabajo aparte |
| 13 | GDN de decode en un kernel, SK-70 | `--gdn-sk70` | pendiente | | | sola, sin SK-71 |
| 14 | rotación fundida de SK-71 | `VLLM_Q4_GDN_SK71_Q8` | pendiente | | | perdió aislada: se comprueba que funciona y queda apagada |
| 15 | GEMV W4A8 de 1 o 2 filas, SK-60 | `--gemv` | pendiente | | | perdió aislada: se comprueba que funciona y queda apagada |
| 16 | exactitud de la verificación de DFlash2 | `verif_exacta_q4.py dflash` | pendiente | | | herramienta; va al final, con la corrida de dflash |
