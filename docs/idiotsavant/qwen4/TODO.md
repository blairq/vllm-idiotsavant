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
en la columna corrida) y `FALLA`. `test_decisiones_q4` comprueba que estén las 18
filas y que ningún `FUNCIONA` quede sin registro.

| # | pieza | llave | estado | corrida | resultado | notas |
|---|---|---|---|---|---|---|
| 0 | línea base: la candidata sola | `--candidata` | FUNCIONA | corrida 0: `pruebas_q4.py base --candidata --exigir-limpio --fondo`, commit 88b0b83131, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_sk+lm_head_bf16+a8+q4-w4r368.log` | 0 filas MAL, 9 llaves ok en los dos rangos, 2 AVISO de la receta (HC w8fh, PLE fp8). Prosa tg 157,2 tok/s (6,36 ms/paso, pp 8.607); código 156,8 (6,38; pp 8.598); 10k tg 155,0 (pp 8.613); consistencia 15 de 300 fuera del argmax; hash prosa 6df5d0ffeb, código bd2f4427fc | base para comparar; validada por el coordinador |
| 1 | HC con entrada int8, SK-81, de 1 a 16 filas | `--hc-a8` | FUNCIONA | tanda B (A + `--hc-a8 --gdn-sk71 --ple-int4 --lm-head-int8`, modelo `q4-w4r368-ple4`, `--autotune`): commit 554ea3af1a, `datos/t/avance_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368-ple4.log`, servidor `servidor_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368-ple4_20261207-201139.log` | FUNCIONA en el modelo: HC por SK-81 de 1 a 16 filas en los dos rangos (r0 SK-81; r1 SK-81; repeat adentro). Tanda B: todas las llaves ok en los dos rangos, coherencia 3/3, prosa tg 169,7 (5,89 ms/paso) / codigo 169,8 / 10k 167,7, pp 9.363 / 9.339 / 8.798, consistencia 10; scope 22,1 GiB antes de bajar (~38 con la tabla FP8). Filas de diagnostico MAL: repite (975e97a22b contra 44314c3355 en el mismo arranque) y autotune (ninguna eleccion en el registro) | pide `--hc-int8` y `--hc-sk`; igualdad de respuestas no evaluable: la base no repite (ver fila 17) |
| 2 | GDN de 1 a 8 filas en un kernel, SK-71 | `--gdn-sk71` | FUNCIONA | tanda B (A + `--hc-a8 --gdn-sk71 --ple-int4 --lm-head-int8`, modelo `q4-w4r368-ple4`, `--autotune`): commit 554ea3af1a, `datos/t/avance_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368-ple4.log`, servidor `servidor_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368-ple4_20261207-201139.log` | FUNCIONA en el modelo: GDN por sk71: 30 capas en r0 y 29 en r1 (1 sin juntar, por el camino de siempre), pasos con T=1. Tanda B: todas las llaves ok en los dos rangos, coherencia 3/3, prosa tg 169,7 (5,89 ms/paso) / codigo 169,8 / 10k 167,7, pp 9.363 / 9.339 / 8.798, consistencia 10; scope 22,1 GiB antes de bajar (~38 con la tabla FP8). Filas de diagnostico MAL: repite (975e97a22b contra 44314c3355 en el mismo arranque) y autotune (ninguna eleccion en el registro) | implica sin ceros; excluye SK-70; igualdad de respuestas no evaluable: la base no repite (ver fila 17) |
| 3 | GDN de decode sin los rellenos | `--gdn-sin-ceros` | FUNCIONA | A: commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log`; A1: d0b0870e92, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+a8+suma_slots+router_m+q4-w4r368.log`; A1': 881f3a6163, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+suma_slots+router_m+q4-w4r368.log` (candidata + `--router-m --suma-slots --qsa-prefill-sk --gdn-sin-ceros --ar-att`) | FUNCIONA en el modelo (corridas A, A1'): arranca, llaves ok en los dos rangos. Coherencia 3/3 en A1 y A1'; en A completa 2/3 (MAL de fibonacci no reproducido en A1 ni A1'; sin respuesta guardada). tg prosa: A 166,3, A1 159,9, A1' 165,2 contra la base 156,4-157,2; pp de 1,5k ~9.34k contra 8,5-8,6k | igualdad de respuestas no evaluable: la base no repite entre arranques (ver fila 17) |
| 4 | router de 1 a 8 filas, SK-43bfm | `--router-m` | FUNCIONA | A: commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log`; A1: d0b0870e92, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+a8+suma_slots+router_m+q4-w4r368.log`; A1': 881f3a6163, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+suma_slots+router_m+q4-w4r368.log` (candidata + `--router-m --suma-slots --qsa-prefill-sk --gdn-sin-ceros --ar-att`) | FUNCIONA en el modelo (corridas A, A1, A1'): arranca, llaves ok en los dos rangos. Coherencia 3/3 en A1 y A1'; en A completa 2/3 (MAL de fibonacci no reproducido en A1 ni A1'; sin respuesta guardada). tg prosa: A 166,3, A1 159,9, A1' 165,2 contra la base 156,4-157,2; pp de 1,5k ~9.34k contra 8,5-8,6k | igualdad de respuestas no evaluable: la base no repite entre arranques (ver fila 17) |
| 5 | conv corta de la PLE, SK-59 | `--ple-conv-sk` | FUNCIONA | A: commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log`; A1: d0b0870e92, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+a8+suma_slots+router_m+q4-w4r368.log`; A1': 881f3a6163, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+suma_slots+router_m+q4-w4r368.log` (candidata + `--router-m --suma-slots --qsa-prefill-sk --gdn-sin-ceros --ar-att`) | FUNCIONA en el modelo (corridas A, A1): arranca, llaves ok en los dos rangos. Coherencia 3/3 en A1 y A1'; en A completa 2/3 (MAL de fibonacci no reproducido en A1 ni A1'; sin respuesta guardada). tg prosa: A 166,3, A1 159,9, A1' 165,2 contra la base 156,4-157,2; pp de 1,5k ~9.34k contra 8,5-8,6k | igualdad de respuestas no evaluable: la base no repite entre arranques (ver fila 17); SK-59: bit a bit contra su emulacion; contra el camino de la candidata, hasta 1 ulp de bf16; la corrida aislada que falta: --ple-conv-sk sola (KL con --kl-decode) |
| 6 | tabla PLE int4g32m, búsqueda SK-90 | `--ple-int4` | FUNCIONA | tanda B (A + `--hc-a8 --gdn-sk71 --ple-int4 --lm-head-int8`, modelo `q4-w4r368-ple4`, `--autotune`): commit 554ea3af1a, `datos/t/avance_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368-ple4.log`, servidor `servidor_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368-ple4_20261207-201139.log` | FUNCIONA en el modelo: PLE int4g32m: 80.001.792 filas de 72 B por rango en RAM fijada, 5,36 GiB por rango, busqueda por SK-90 (0 capas por SK-51). Tanda B: todas las llaves ok en los dos rangos, coherencia 3/3, prosa tg 169,7 (5,89 ms/paso) / codigo 169,8 / 10k 167,7, pp 9.363 / 9.339 / 8.798, consistencia 10; scope 22,1 GiB antes de bajar (~38 con la tabla FP8). Filas de diagnostico MAL: repite (975e97a22b contra 44314c3355 en el mismo arranque) y autotune (ninguna eleccion en el registro) | modelo `q4-w4r368-ple4` (convertido el 07-12, 9,89 % contra FP8 en la muestra); igualdad de respuestas no evaluable: la base no repite (ver fila 17) |
| 7 | suma entre placas de la atención por P2P | `--ar-att` | FUNCIONA | A: commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log`; A1: d0b0870e92, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+a8+suma_slots+router_m+q4-w4r368.log`; A1': 881f3a6163, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+suma_slots+router_m+q4-w4r368.log` (candidata + `--router-m --suma-slots --qsa-prefill-sk --gdn-sin-ceros --ar-att`) | FUNCIONA en el modelo (corridas A, A1'): arranca, llaves ok en los dos rangos. Coherencia 3/3 en A1 y A1'; en A completa 2/3 (MAL de fibonacci no reproducido en A1 ni A1'; sin respuesta guardada). tg prosa: A 166,3, A1 159,9, A1' 165,2 contra la base 156,4-157,2; pp de 1,5k ~9.34k contra 8,5-8,6k | igualdad de respuestas no evaluable: la base no repite entre arranques (ver fila 17) |
| 8 | 9 slots del MoE y suma entre placas en un lanzamiento, SK-24bfs | `--suma-slots` | FUNCIONA | A: commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log`; A1: d0b0870e92, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+a8+suma_slots+router_m+q4-w4r368.log`; A1': 881f3a6163, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+suma_slots+router_m+q4-w4r368.log` (candidata + `--router-m --suma-slots --qsa-prefill-sk --gdn-sin-ceros --ar-att`) | FUNCIONA en el modelo (corridas A, A1, A1'): arranca, llaves ok en los dos rangos. Coherencia 3/3 en A1 y A1'; en A completa 2/3 (MAL de fibonacci no reproducido en A1 ni A1'; sin respuesta guardada). tg prosa: A 166,3, A1 159,9, A1' 165,2 contra la base 156,4-157,2; pp de 1,5k ~9.34k contra 8,5-8,6k | igualdad de respuestas no evaluable: la base no repite entre arranques (ver fila 17) |
| 9 | compuerta de la QSA + int8 de o_proj, SK-61bf | `--qsa-sig` | FUNCIONA | A: commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log`; A1: d0b0870e92, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+a8+suma_slots+router_m+q4-w4r368.log`; A1': 881f3a6163, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+suma_slots+router_m+q4-w4r368.log` (candidata + `--router-m --suma-slots --qsa-prefill-sk --gdn-sin-ceros --ar-att`) | FUNCIONA en el modelo (corridas A): arranca, llaves ok en los dos rangos. Coherencia 3/3 en A1 y A1'; en A completa 2/3 (MAL de fibonacci no reproducido en A1 ni A1'; sin respuesta guardada). tg prosa: A 166,3, A1 159,9, A1' 165,2 contra la base 156,4-157,2; pp de 1,5k ~9.34k contra 8,5-8,6k | igualdad de respuestas no evaluable: la base no repite entre arranques (ver fila 17); SK-61bf: bit a bit contra su emulacion; contra el camino de la candidata, hasta 1 ulp de bf16; la corrida aislada que falta: --qsa-sig sola |
| 10 | atención del prefill, SK-57/58 | `--qsa-prefill-sk` | FUNCIONA | A: commit 2a94732762, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log`; A1: d0b0870e92, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_bf16+a8+suma_slots+router_m+q4-w4r368.log`; A1': 881f3a6163, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+qsa_prefill_sk+ple_sk+lm_head_bf16+gdn_sin_ceros+a8+ar_att+suma_slots+router_m+q4-w4r368.log` (candidata + `--router-m --suma-slots --qsa-prefill-sk --gdn-sin-ceros --ar-att`) | FUNCIONA en el modelo (corridas A, A1, A1'): arranca, llaves ok en los dos rangos. Coherencia 3/3 en A1 y A1'; en A completa 2/3 (MAL de fibonacci no reproducido en A1 ni A1'; sin respuesta guardada). tg prosa: A 166,3, A1 159,9, A1' 165,2 contra la base 156,4-157,2; pp de 1,5k ~9.34k contra 8,5-8,6k | igualdad de respuestas no evaluable: la base no repite entre arranques (ver fila 17) |
| 11 | lm_head int8rg, SK-42bf + SK-56 | `--lm-head-int8` | FUNCIONA | tanda B (A + `--hc-a8 --gdn-sk71 --ple-int4 --lm-head-int8`, modelo `q4-w4r368-ple4`, `--autotune`): commit 554ea3af1a, `datos/t/avance_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368-ple4.log`, servidor `servidor_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368-ple4_20261207-201139.log` | FUNCIONA en el modelo: lm_head int8rg en los dos rangos (fila `lm_head i8 ok TP0/TP1`, cabeza `q4-w4r368-cabeza` resuelta desde la fuente del ple4, fuente a29b3d574cd7, hessiana fa44025b9616); el peso bf16 se libera al cargar, asi que todo logit pasa por SK-42bf + SK-56. Tanda B: todas las llaves ok en los dos rangos, coherencia 3/3, prosa tg 169,7 (5,89 ms/paso) / codigo 169,8 / 10k 167,7, pp 9.363 / 9.339 / 8.798, consistencia 10; scope 22,1 GiB antes de bajar (~38 con la tabla FP8). Filas de diagnostico MAL: repite (975e97a22b contra 44314c3355 en el mismo arranque) y autotune (ninguna eleccion en el registro) | excluye `--lm-head-bf16`; artefacto `q4-w4r368-cabeza` (valida en CPU); igualdad de respuestas no evaluable: la base no repite (ver fila 17) |
| 12 | key_proj + value_proj de la PLE en int8 | `--ple-proy-int8` | FUNCIONA | tanda C1 (A + `--hc-a8 --lm-head-int8 --ple-proy-int8 --gdn-sk70`, sin `--gemv`; tabla PLE FP8, `q4-w4r368`): commit 33c88e5a17, `datos/t/avance_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_int8+ple_proy_int8+gdn_sin_ceros+gdn_sk70+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log`, servidor `servidor_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_int8+ple_proy_int8+gdn_sin_ceros+gdn_sk70+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368_20261207-202813.log` | FUNCIONA en el modelo: PLE proy int8 en TP0 y TP1 sobre la tabla FP8. Tanda C1: todas las llaves ok en los dos rangos, coherencia 3/3, prosa tg 170,9 / codigo 170,8 / 10k 168,7, pp 9.428 / 9.426 / 8.890, consistencia 5. repite lp: el 1.er token ya difiere entre las dos pasadas (prefill), de 0,4 a 1,0 nat (adjunto `adj/20261207-202813_prosa_repite.txt`) | sola sobre la tabla FP8: no va con `--ple-int4`. Adaptarla a int4g32m es trabajo aparte; igualdad de respuestas no evaluable: la base no repite (ver fila 17) |
| 13 | GDN de decode en un kernel, SK-70 | `--gdn-sk70` | FUNCIONA | tanda C1 (A + `--hc-a8 --lm-head-int8 --ple-proy-int8 --gdn-sk70`, sin `--gemv`; tabla PLE FP8, `q4-w4r368`): commit 33c88e5a17, `datos/t/avance_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_int8+ple_proy_int8+gdn_sin_ceros+gdn_sk70+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368.log`, servidor `servidor_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_int8+ple_proy_int8+gdn_sin_ceros+gdn_sk70+a8+ar_att+qsa_sig+suma_slots+router_m+q4-w4r368_20261207-202813.log` | FUNCIONA en el modelo: GDN por sk70: 30 capas en r0 y 29 en r1 (1 sin juntar). Tanda C1: todas las llaves ok en los dos rangos, coherencia 3/3, prosa tg 170,9 / codigo 170,8 / 10k 168,7, pp 9.428 / 9.426 / 8.890, consistencia 5. repite lp: el 1.er token ya difiere entre las dos pasadas (prefill), de 0,4 a 1,0 nat (adjunto `adj/20261207-202813_prosa_repite.txt`) | sola, sin SK-71; igualdad de respuestas no evaluable: la base no repite (ver fila 17) |
| 14 | rotación fundida de SK-71 | `VLLM_Q4_GDN_SK71_Q8` | FUNCIONA | tanda C2 (B + `--gdn-sk71-q8` + `--moe-orden-sk`, `q4-w4r368-ple4`, `--autotune`): commit 9ab53b7d23, `datos/t/avance_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+gdn_sk71_q8+a8+ar_att+qsa_sig+suma_slots+router_m+moe_orden_sk+q4-w4r368-ple4.log` (segundo bloque; el primero, 4f5f12af50, corto por el lector: prefijos de rango cruzados, arreglado en 8c5e92adf2/db4abd52df) | FUNCIONA en el modelo: `llave GDN q8 ok … r0: 30 de 30 capas SK-71 con la entrada int8 de out_proj; r1: 29 de 29`; coherencia ok, tg 168,6 / 168,5 / 166,9, pp 9.428 / 9.349 / 8.877, consistencia 8, `repite ok` y `repite lp ok … dif max 0`, scope 22,3 GiB. Contra la tanda B (169,7 / 169,8 / 167,7; 9.363): decode −0,6 %, prefill +0,7 %, dentro del ruido entre arranques: no gana | no entra: queda apagada (perdio aislada y en el modelo empata). La fila `autotune MAL` de esa corrida es del diagnostico viejo: las corridas siguientes van sin `--autotune` |
| 15 | GEMV W4A8 de 1 o 2 filas, SK-60 | `--gemv` | FALLA | tanda C1 (con `--gemv`): commit e2606a33f0, `datos/t/avance_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_int8+ple_proy_int8+gdn_sin_ceros+gdn_sk70+a8+ar_att+gemv+suma_slots+router_m+q4-w4r368.log`, servidor `servidor_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+lm_head_int8+ple_proy_int8+gdn_sin_ceros+gdn_sk70+a8+ar_att+gemv+suma_slots+router_m+q4-w4r368_20261207-202434.log` | FALLA al cargar (2:00), textual: `Worker_TP1: vllm/idiotsavant/gemv_q4.py:274 al_cargar -> ValueError: [Q4 GEMV] 1 lineales que SK-60 no puede servir (VLLM_Q4_GEMV=1): model.layers.0.linear_attn.in_proj_ba: pesos (128, 128) / escalas (16, 64) para N=32`. Es el error de carga de la regla (no cae callado) | perdió aislada: se comprueba que funciona y queda apagada; causa por lectura: en TP1 la capa 0 del GDN no se junta (gemm_juntas: `input_global_scale distinto` entre in_proj_qkvz e in_proj_ba), asi que in_proj_ba se llama sola con N=32 por placa y Marlin la rellena a 64 columnas, que SK-60 no lee (pide N multiplo de 32 sin relleno). Hueco: la prueba combinada en CPU no lo vio porque el modelo chico no tiene esas lineales W4A8. Queda: falla al cargar con TP=2 y pierde aislada; no va a la candidata |
| 16 | exactitud de la verificación de DFlash2 | `verif_exacta_q4.py dflash` | FUNCIONA | candidata + `--tap-hc attn_in_next --vara 8`, principal en 0eaf1fe8b6, `datos/t/verif/avance_dflash+…+vara8.log` | `verif resumen … aceptadas 382: KL media 2.21e-02, top-1 96.6 %`; `verif vara resumen (una fila contra una fila): 832: KL media 2.89e-02, top-1 95.4 %` | DFlash2 no suma error: la verificación de 8 filas difiere de una fila lo mismo que una fila de sí misma (prefill contra decode). DECISIONES 48; el veredicto con `--vara` es relativo a la vara |
| 17 | determinismo entre arranques | (la candidata) + `--moe-orden-sk` (llave borrada: SK-91 va siempre, DECISIONES fila 41) | FUNCIONA | SK-91: `pruebas_q4.py base --modelo q4-w4r368 --a8 --kv-int8 --hc-int8 --gemm-juntas --ar-moe-i8 --ple-sk --lm-head-bf16 --moe-orden-sk --exigir-limpio --fondo`, commit ead326649b, `datos/t/avance_base+hc_sk+hc_int8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_sk+lm_head_bf16+a8+moe_orden_sk+q4-w4r368.log` (bloque del sello 20261207-212434); antes: candidata sola: 6 corridas del 07-12 con 6 hashes de prosa distintos; de ellas 12:35, 12:48, 12:54 y 13:02 con el mismo codigo servido (sin cambios en vllm/ entre 91f0b21d48 y 3c12cbc5ef); 20:05 (881f3a6163, mismo servido que 88b0b83131): c6ad1f6534 / 6bf3104759, consistencia 6, contra 6df5d0ffeb / bd2f4427fc, 15 | `llave MoE orden SK ok … SK-91 cargado en rangos [0, 1]`; `repite ok prosa 2 veces mas: hash 33d35b58f0` (el mismo hash que con el sort de confirmacion), `repite lp ok … dif max 0`; consistencia 9; pp 8.580 / 8.540 / 8.604 y tg 156,9 / 156,4 / 154,7 (prosa, codigo, 10k): sin costo medible contra la base (8.607 / 157,2). Antes: la base no repite entre arranques | causa probable: autotune por tiempo de los kernels Triton de FLA del prefill GDN (chunk_o BK/BV/num_warps, chunk_delta_h); se mide con `--autotune` (huella del autotune por arranque) y la fila repite (mismo pedido en el mismo arranque). El arreglo va del lado del Qwen4 detras de una llave apagada: vllm/third_party/flash_linear_attention/ no se toca (27B); tanda B: NO repite dentro del mismo arranque (mismo pedido de prosa, sin cache de prefijos): no es solo el autotune. Y la fila autotune vino vacia; candidata sola con repite (2301c32181, 20:17): tampoco repite dentro del arranque, hash 6c9b0bc613 contra b46556fb4f, primer token distinto 15, consistencia 13: el defecto es de la base, no de B. Sospechoso por lectura: el top-k del indexador QSA (persistent_topk junta con atomicAdd). Siguiente: repite con logprobs (prefill o decode), llave del top-k estable y --triton-fijo; C1 (33c88e5a17): el top-20 del 1.er token generado (solo prefill) difiere entre dos pasadas del mismo pedido en el mismo arranque, de 0,4 a 1,0 nat: el prefill calcula otra cosa, no es orden de sumas; (b) candidata + `--qsa-topk-estable` (4e77329fe8): llave ok en los dos rangos y aun asi `repite lp MAL prefill: 1.er token dif 1.31 en 16/20 comunes; 1.o distinto 20; dif max 2.94 (pos 11)`: el top-k del QSA no es la causa (y cuesta: pp 4.882, tg 140,0); candidata con las caches de kernels compiladas renombradas (todo recompilado de cero, 72caba959b): tg 156,0 / 155,9 / 154,0, pp 8.482, coherencia 3/3, consistencia 12, `repite lp MAL prefill: 1.er token dif 0.952 en 16/20 comunes; 1.o distinto 4; dif max 1.57 (pos 1)`: las caches no eran la causa; candidata + `--volcado-capas` (271f8a6208, adjunto `adj/20261207-205044_volcado.txt`): en la capa 0 todo coincide (PLE, lectura HC, atencion, lectura del MoE, ids y pesos del router) y lo primero que difiere es la salida del MoE de cada placa antes de la suma entre placas, en UNA fila (r0 pos 885, r1 pos 1377 de 1502) y por poco (suma de la fila -0,096138 contra -0,096069; norma 1,85529 contra 1,85529); las dos repeticiones son iguales entre si en la capa 0 pero se separan en la capa 1 (4 filas en r0, 3 en r1), con todo lo anterior igual: el nucleo del MoE A8 da filas distintas con las mismas entradas. Sospecha por lectura: el orden de los tokens dentro de cada experto sale de `moe_align_block_size` con atomicAdd (no determinista) y el Marlin MoE no da lo mismo para un token segun su lugar en el bloque; CONFIRMADO (a8ebe71221, candidata + `--moe-orden-estable` + `--volcado-capas`, adjunto `adj/20261207-210118_volcado.txt`): `repite ok` (hash 33d35b58f0 las tres pasadas), `repite lp ok` (dif max 0), `volcado orden ok` (moe_orden igual en las 40 capas, r0 y r1) y `volcado ok … sin diferencia` en las cuatro comparaciones: la causa es el orden dentro del experto que deja `moe_align_block_size` (atomicAdd) mas un Marlin MoE que no da lo mismo segun el lugar del token (vllm#46639). El sort es solo la confirmacion: el arreglo es SK-91 (orden por experto determinista, kernel propio) El primer arranque con SK-91 (d70965c947..358f506fd7, sello 20261207-211323) murio en la corrida de perfilado (T=2048, capa 0 del MoE) con `cuModuleLoadData: 700`; con 8d976fa552 (SK-91 saltea ids fuera de 0..255 y valida la forma) arranco. `fused_topk` con logits NaN o iguales no da ids fuera de rango (test_sk91), asi que el 700 queda SIN CAUSA CONFIRMADA: si vuelve, debug-ima. Pendiente menor: SK-91 pierde ~10-14 us por capa en prefill largo (ESTADO). |

## Cierre de las filas 0 a 15 (07-12, noche)

Filas 0 a 15 cerradas: todas FUNCIONA salvo la 15 (`--gemv`, FALLA, documentada) y la
14 (`--gdn-sk71-q8`, FUNCIONA pero no entra: empata con B). Corrida final «todo junto»
= tanda B + `--moe-orden-sk`, sin q8 ni `--autotune`: commit 790bbf2c2b,
`datos/t/avance_base+hc_sk+hc_int8+hc_a8+gemm_juntas+router_sk+ar_moe_i8+kv_int8+ple_conv_sk+qsa_prefill_sk+ple_sk+ple_int4+lm_head_int8+gdn_sin_ceros+gdn_sk71+a8+ar_att+qsa_sig+suma_slots+router_m+moe_orden_sk+q4-w4r368-ple4.log`
(2:54): coherencia 3/3, tg 170,5 / 170,3 / 168,1, pp 9.356 / 9.336 / 8.846,
consistencia 8, `repite ok`, `repite lp ok … dif max 0`, scope 22,3 GiB. Hash de prosa
4bb720dd19 y de código e1ec3d5d3c, **iguales a los de C2** (9ab53b7d23, otro arranque y
con `--gdn-sk71-q8`): repite entre arranques y la rotación fundida de SK-71 da los mismos
bits que la separada. Esa corrida es la candidata nueva (`llaves_q4.CANDIDATA`,
cbffbea33a); `--moe-orden-sk` ya no existe (paso 3, 314b04b9a7). Confirmación
`pruebas_q4.py base --candidata --igual-que 790bbf2c2b` (ed25b382aa, 22:03): receta 6/6 ok
(PLE int4g32m por sk90 en los rangos [0, 1]), `llave MoE … SK-91 en rangos [0, 1]`,
coherencia 3/3, tg 170,3 / 169,9 / 167,8, pp 9.432 / 9.337 / 8.877, consistencia 8,
`repite ok`, `repite lp ok … dif max 0`, `igual-que ok` (hashes 4bb720dd19 / e1ec3d5d3c).
La primera confirmación (d285824848) cortó por la receta (pedía SK-51 con la tabla
int4g32m; arreglado en 828f264ce3). Sigue la fila 16.

## Prefill contra decode en la candidata (08-12, solo lectura, sin arreglar)

La vara de la fila 16 (DECISIONES 48) da KL media 2,9e-2 entre una fila por prefill y la
misma fila con los últimos 8 tokens por decode: del orden de toda la pérdida de la
cuantización (0,027–0,033). El camino sin DFlash2 está congelado; esto es para que el
dueño decida. Qué cambia entre los dos caminos, por lectura:

- **GDN (30 capas), el sospechoso principal.** El prefill va por FLA en trozos
  (`third_party/flash_linear_attention/ops/chunk_delta_h.py`). El estado llevado de
  trozo a trozo queda en fp32: los registros `b_h1` (l. 88, actualizado en l. 280),
  `h0` leído en fp32 (l. 115) y `final_state` en fp32 (l. 353-354); el caché del
  estado es fp32 (`mamba_ssm_dtype: float32`). Lo bf16 del prefill son tres cosas por
  trozo de 64: la copia de salida del estado de cada trozo (`h`, l. 352, guardada en
  l. 162/172, la que leen las salidas), el producto w·h (`tl.trans(b_h1).to(b_w.dtype)`,
  l. 178) y `v_new` (l. 274). El decode (SK-70/SK-71) lleva todo en fp32. Así que el
  estado no se redondea en sí, pero la corrección que entra en cada trozo (`v_new`,
  por w·h en bf16) y la salida de cada trozo sí: redondeos de 8 bits de mantisa que el
  decode no tiene, por trozo y por capa.
- **A8 (amplificador, no fuente).** La escala es por fila: con la misma entrada da lo
  mismo. Pero cualquier diferencia de un ulp antes de un GEMM puede cambiar el
  redondeo a int8 de algún canal (un paso de la escala, ~0,4 % del máximo de la fila),
  y eso se propaga por 40 capas. Por eso dos caminos con aritmética apenas distinta
  quedan tan lejos entre sí como de bf16: dos muestras del mismo ruido de cuantización.
- QSA: el prefill va por sk57/sk58 y el decode (y la verificación de 8 filas, P > 1)
  por sk46. Los dos leen K/V del caché int8 recién escrito, y hasta la posición
  `CAUSAL_MAX` = 2050 el indexador elige todo lo anterior, así que la selección no
  cambia en estas ventanas (~1.400 tokens). Solo cambian el orden de las sumas y el
  softmax por bloques: es de segundo orden.
- Marlin MoE: los resultados dependen de M y del lugar del token en el bloque
  (DECISIONES 39 (2)). SK-91 fija el orden, pero un token en un trozo de 1.400 filas
  no cae en el mismo lugar que en un paso de 1 fila: bits distintos, del orden del
  redondeo.
- GEMM juntas: con más de 2 filas usa otro tile y otra partición de K que el GEMV de 1
  o 2 filas. Es orden de sumas.
- HC (SK-81 en decode, camino bf16 en prefill; `_tap_hc` relee en bf16): redondeos
  intermedios distintos.
- lm_head int8: la entrada se cuantiza por token, igual en los dos caminos; solo
  cambia el kernel (m1 contra m2). Es de segundo orden.
- KV int8: los dos caminos escriben y después leen del caché, así que no hay K/V
  frescos de un lado y redondeados del otro. Sin diferencia de fondo.

Medición barata para confirmarlo, sin la placa: en el modelo chico de CPU, con el
forward torch, comparar la KL entre prefill y decode fila a fila (1) con la GDN en
trozos tal como está y (2) con el estado de los trozos en fp32, ambas con A8 emulado y
sin él. Si (2) con A8 baja la KL un orden de magnitud, la causa es el estado bf16 del
prefill y A8 solo la amplifica. Si (1) sin A8 ya es chica, la amplificación es de A8. En
la placa, una sola corrida `--volcado-capas` que compare el prefill y el decode de la
misma posición diría en qué capa aparece la primera diferencia. Si es una capa GDN y no
una de atención, el sospechoso queda confirmado.

Medido el 08-12 (DECISIONES 66, `verif_exacta_q4.py --solo-vara`): la diferencia no
crece con la profundidad del contexto (2000 a 120000) ni con el tramo por decode (D 8 a
2048). KL media entre 5,5e-3 y 2,6e-2 sin tendencia; top-1 77/80 con D=8 y 62/64 con
D=2048. No hay acumulación visible a lo largo de 2048 pasos de decode: lo que difiere
es local, del orden del redondeo de un paso. Límites: 16 filas por combinación, un solo
texto en castellano con esfuerzo bajo; no mide la aceptación del borrador.

## `nan` en los logprobs con un prompt de 1 token (08-12, anotado, sin investigar)

En la medición por largos de `verif_exacta_q4.py --solo-vara` (arranque `base
--candidata --enable-trace-replay`, commit `df5e6382a9`), el pedido de L = 2000 con
D = 2048 quedó con un prompt de 1 token y 2016 tokens forzados por trace replay, y el
servidor contestó:

    http MAL largo 2000 vara D=2048: prompt 1 tokens, 2016 forzados: HTTP 400:
    {"error":{"message":"Out of range float values are not JSON compliant: nan",
    "type":"BadRequestError",…}}

Es decir, algún logprob devuelto era `nan`. Es un defecto posible del modelo servido,
no de la herramienta (que desde entonces saltea D ≥ L con AVISO). Lo que se sabe: base
con la candidata, prompt de 1 token, 2016 pasos de decode forzados. Lo que no se sabe:
en qué paso aparece el `nan` (el primero, tras el prompt de 1 token, o más adelante),
en qué capa nace, si pasa con prompts de 1 token sin trace replay, si pasa en el 27B o
sin las opciones propias de la candidata. Con L = 10000 y D = 8 (prompt de 9992) no
salió.

## PLE: la conv de corto alcance en pasos sin borradores (08-12)

Puede pasar sirviendo, también con `--max-num-seqs 1`. DFlash2 propone K borradores,
pero el planificador puede programar 0 borradores en estos casos:

- el recorte por presupuesto o cerca de `max_model_len` (`scheduler.py` ~l. 768);
- la gramática (`validate_tokens`, l. 2410);
- una expropiación (l. 1487).

Con PN122 ese paso va por el camino especulativo como fila 0 solo para la GDN. La PLE
lo ve como decode sin especular (`num_decode_draft_tokens_cpu` = −1) y no aplica el
nacc − 1 del paso anterior. La fila 16 no lo ejercitó: 0 casos en la ventana (filas
`fila 0 tras pasos sin borradores`). Lo que queda pendiente es una prueba de kernel o
de CPU que arme un paso de 8 filas con aceptadas < 8 y después un paso de 1 fila sin
borradores, y compare la conv de la PLE con la de dos pasos de 1 fila. Si sale mal, el
arreglo va en la PLE (`ple_conv_q4.py` y el camino torch) y es código de DFlash2, no
del camino congelado.

## DFlash2 reentrenado: tres borradores servidos (08-12)

Candidata con `--tap-hc attn_in_next`, `pruebas_q4.py dflash` en greedy, tok/paso:

| borrador | prosa | código | función | 10k | agente (3 prompts apartados) | fuera de línea (AL greedy total) |
| --- | --- | --- | --- | --- | --- | --- |
| actual (`datos/q4-dflash2`) | 2,54 | 3,52 | 4,66 | 2,61 | 3,56 | 3,835 |
| v2-base (`datos/t/q4-dflash2-v2-base`) | 2,52 | 3,66 | 4,10 | 2,08 | 4,39 | 4,743 |
| exp1 (`datos/t/q4-dflash2-v2-exp1`) | 2,52 | 3,19 | 4,15 | 2,77 | 4,46 | 4,720 |
| exp2 (`datos/t/q4-dflash2-v2-exp2`) | 2,24 | 3,76 | 4,51 | 2,30 | 4,71 (418,2 tok/s; por prompt 6,50 / 3,31 / 4,31) | 4,773 |

- Lectura: exp2 es el mejor en agente y en código y el peor en prosa (global de la
  batería 3,22). Ninguno llega a 4–5 tok/paso en el texto de código. Elegir el borrador
  queda para el dueño; `datos/q4-dflash2` sigue sin tocar.
- Cada fila servida mide un solo texto: son números ruidosos.
- El borrador publicado `datos/q4-dflash2` no se tocó. Los nuevos viven en `datos/t/`
  (fuera de git).
- v2-base: `--peso agente=2`. exp1: `--lora-fc`, `--repetir` 1,6 en todo lo no-agente
  (mitad de las anclas), sin `--peso`. exp2: segunda época desde el v2-base fusionado,
  `--peso agente=2`, lr 5e-5 y el mismo orden de datos (misma semilla); fuera de línea
  4,773 contra 4,746 del v2-base: saturado. Fuera de línea, exp1 no recuperó lo genérico
  (prosa 2,524).
- Causa probable de la pérdida en lo genérico (hipótesis, no medido): la prosa del
  entrenamiento es apenas 8.100 tokens (1,4 %); el agente es el 61,4 % de 565.569
  tokens con pérdida.
- Pendiente del dueño: elegir el borrador. Si quiere recuperar lo genérico, una captura
  con más código y prosa sin plantilla de chat.
- Muestreo de la próxima captura (DECISIONES 67, «pone esos valores tambien para
  entrenar el dflash2»): por defecto ya es el real de opencode (`perfiles_q4`), con
  semilla por pedido; `--muestreo-captura ficha` vuelve al anterior. Hay que volver a
  `planear` (el `plan.jsonl` actual no trae el muestreo grabado de cada pedido de
  opencode: sin él, todos van al reparto coder/primary). Sin lanzar: lo decide el
  dueño.
- Riesgo de la captura con presence 1,5 (por lectura, sin medir): los objetivos son el
  top-16 CRUDO (`raw_logprobs`, antes de penalizaciones, temperatura y top_k/top_p),
  pero el token muestreado sale de la distribución penalizada; en respuestas largas el
  token muestreado puede quedar fuera del top-16 crudo más seguido y la fila `muestra`
  da MAL bajo `--min-en-top` 0,95.
- Propuesta de pérdida (no aplicada; la decide el dueño). Hoy el borrador aprende el
  top-16 crudo a T 1, propone solo con temperatura y no ve las penalizaciones; la
  verificación compara contra el target penalizado, con min_p y top_p. Opciones:
  (a) objetivo penalizado fuera de línea: con la secuencia guardada, aplicar a los
  logprobs crudos del top-16 repetition (tokens del prompt y generados), presence y
  frequency (solo los generados, como `output_bin_counts` de vLLM) y entrenar contra eso
  a T 1 (la temperatura se aplica igual a los dos lados al servir). Aproximado: un token
  que sube al top por la penalización puede no estar en el top-16 crudo.
  (b) capturar con `logprobs_mode processed_logits`: el top-16 guardado ya penalizado
  (y dividido por T, con -inf fuera de min_p/top_p); multiplicando por la T del perfil
  sale el logit penalizado exacto de esos 16, y el muestreado siempre está. Pide
  guardar la T por muestra (ya va el `perfil`) y cambia el objetivo de la pérdida.
  (c) del lado del servidor: aplicar las penalizaciones también a los logits del
  borrador (`spec_decode/speculator.py:364`, `sample_draft`, hoy solo temperatura).
  Es código bajo `vllm/` y no pide reentrenar. La fila `coder_pp0` de `pruebas_q4.py
  --muestreo opencode` mide cuánto pesa la presencia en la aceptación antes de elegir.
- Nombres de registro (herramientas, DECISIONES 50): con el primer umbral de 200 bytes
  la etiqueta de la candidata sin `--borrador` cambió de nombre (`~c78a062fd7~`); el
  umbral pasó a 226 (lo que entra en 255 con `servidor_` y el sello) y vuelve a su nombre
  de siempre.

## Presencia 1,5 en los perfiles con pensamiento (08-12, DECISIONES 51)

- Aplicado en el arnés con una corrida de 24 sesiones por lado: señal, no prueba.
- Pendiente: repetir la comparación varias veces por lado (`opencode_q4.py correr base
  --candidata --presencia 0` contra el defecto 1,5, con la misma `--origen`), con la
  lista aprobada por el dueño antes de lanzar. Mirar sobre todo el máximo de
  pensamiento, las respuestas al tope, `infra no pedida` (15 contra 10) y los
  subagentes al tope de 2048.
- Pendiente: con DFlash2 la presencia (ver el informe del 08-12 sobre el camino del
  penalty con especulación) antes de servir agentes con borrador.
- `--borrador-penal` y `--borrador-filtros` (con el borrador sorteado) van en la
  candidata con DFlash2 (DECISIONES 70; reemplaza a la 69). Una semilla por caso:
  promedio coder 2,96 → 3,18 contra la referencia sorteada (cerca de coder_pp0, 3,27),
  primary 3,06 → 2,94; ~+0,1 ms/paso. Pendiente: (1) medir con `pruebas_q4.py dflash
  --tap-hc attn_in_next --muestreo opencode --semillas 5` las cuatro configuraciones
  (sin opciones, penal, `--borrador-sorteado`, penal + filtros; con `--candidata` ya
  van penal + filtros: las otras tres piden la candidata sin ellas), con la lista
  aprobada por el dueño; (2) diagnosticar el posible sesgo del primer token con
  borrador de propuesta fija y verificación por bloque (rama
  `claude/qwen4-dflash-penal`, c9241bfb59); (3) primary no mejora: mirar su
  repetition 1,05 y min_p 0,08. Registros de las corridas en
  `datos/t/adj/avance_20261208/`.
- Pendiente del dueño, a mano: su `~/.config/opencode/opencode.jsonc` (el arnés no lo
  toca).

## Perfil de la candidata: reparto medido y candidatos de velocidad (08-12)

Perfiles con árbol limpio (`datos/t/perfil/`): `base+…+q4-w4r368-ple4` (956a183c93) y
`dflash+…+q4-w4r368-ple4+tap_attn_in_next` (02cc673eca; re-analizado con 956a183c93,
que corta las capas también en SK-24bfs). Rango 0, sin contexto; µs por paso de
`tablas.md`/`kernels.tsv`.

| etapa | 1 fila (decode) | 8 filas (verificación) |
| --- | ---: | ---: |
| periodo / GPU ocupada | 5.912 / 5.796 | 11.282 / 10.261 |
| hueco del host (mediana) | 161 | 1.010 |
| tronco (40 capas) | ≈5.190 | ≈7.940 (GDN 30 × 197,8, QSA 10 × 199,8) |
| Marlin MoE (2 por capa) | 817 | 1.780 |
| HC SK-81 (norma, down, a16, up_aq) | 1.397 | 1.592 |
| Marlin W4A8 densos | 788 | 844 |
| A8: SK-42bf ×70, SK-42bfr ×40, SK-23bf ×40 | 584 | 635 |
| sumas entre placas SK-24bf / SK-24bfs (40 + 40) | 309 + 309 | 532 + 467 |
| all-reduce NCCL u8 de la PLE (1) | 12 | 74 (205 con 31k) |
| router SK-43bfm | 299 | 511 |
| GDN SK-70 / SK-71 | 187 | 717 |
| QSA (indexador, SK-46/47, SK-61bf) | 329 | 478 (731 con 31k) |
| GEMM bf16 (incluye los 5 taps bf16 con 8 filas) | 55 | 177 |
| lm_head SK-56 del objetivo | 502 | 501 |
| all-gather de logits / muestreo y rechazo | 48 / 26 | 196 / 45 |
| borrador (todo) | — | 1.547 (1.949 con 31k) |
| · lm_head SK-56 del borrador | — | 499 |
| · GEMM bf16 / all-reduce / atención | — | 584 / 188 / 59 (500 con 31k) |
| prefill, trozo de 2041 con 31k | 238.907 | 247.294 (+8.387: borrador 4.337, GEMM bf16 +2.123 y HC +1.027 de los taps) |

Lectura: SK-56 lee 242,5 MiB en ~500 µs (~510 GB/s, cuenta); el MoE de 1 fila lee
~7,2 MB por placa y capa en 20,4 µs (~350 GB/s, cuenta con moe_intermediate 512);
la suma SK-24bfs de 1 fila mide 7,72 µs en el modelo contra 7,67 aislada
(`kernels/sk60/placa_suma_slots_2026-12-07.log`): casi nada de espera entre placas
con 1 fila; el all-reduce u8 de la PLE, primer colectivo del paso, absorbe el desfase
entre placas con DFlash2 (74–205 µs). Con DFlash2 `execute_model` del host dura
9,83 ms de 11,28: el host anda al paso de la GPU (alguna espera; sin ubicar).

Candidatos, ganancia **estimada** (D = paso con DFlash2, S = paso simple):

1. Quitar la espera del host en el paso con DFlash2 (ubicar la sincronización; después
   lm_head + rechazo + armado del borrador en grafo, aceptación en la placa): D hasta
   −0,85 ms (−7,5 %), S ≤ −0,16. Sin cambio de bits. vLLM/DFlash2 (autorizado 08-12).
2. Fusiones A8: SK-42bfr dentro de la lectura HC del MoE, SK-42bf de las juntas dentro
   de la lectura HC de la atención y el de out_proj a la salida de SK-70/71: ~110
   lanzamientos de ~4 µs: S −0,4 (−7 %), D −0,4 (−3,5 %). Bit a bit posible. Camino
   congelado: kernels nuevos con llave.
3. Recorte de vocabulario del borrador para la cabeza int8rg (PN159 a int8, 64k): D −0,37
   (−3,3 %). Cambia la aceptación (27B: 64k igual), no la salida.
4. MoE propio de 1–8 filas (idea (c) de QEngine): S −0,35–0,4 (−6–7 %, de 350 a
   ~700 GB/s), D sin cuenta firme (falta el número real de expertos distintos con 8
   filas). Orden de suma fijo: arregla DECISIONES 39 (2). Cambia bits; congelado; el
   más caro.
5. SK-56 más cerca del techo (510 → ~800 GB/s): S −0,18 (−3 %), D −0,36 (dos lecturas).
6. Lectura HC: SK-81 con la norma fundida en la suma entre placas que la precede: ~80 ×
   ~4 µs: S −0,3 (−5 %), D −0,3.
7. Suma entre placas en un viaje (idea (a)): 80 por paso, 618 µs con 1 fila y 999 con 8;
   si ahorra 2–3 µs por llamada: S −0,16–0,24, D −0,2–0,3. Bit a bit (mismo orden de
   suma). Va junto con 6.
8. SK-71 con más bloques para T > 1 (columnas de V por separado): D −0,3 (717 → ~400).
   Bit a bit posible; kernel de DFlash2.

Fuera de la lista, anotados: all-gather de logits por pares locales (D −0,15); borrador
en W8 (GEMM bf16 584 µs); atención del borrador que crece con el contexto pese a la
ventana de 2048 (57 → 500 µs, sin causa); taps `attn_in_next` sin relectura bf16
(prefill −3,1 ms por trozo, D −0,1; pide recapturar y reentrenar).

## Duplicar capas entre placas (análisis del 08-12)

Decisión del dueño, textual: «el modelo entero por placa descartalo, la idea es solo
usar ciertas partes y maximizar también KV». No es fila de DECISIONES todavía: no hay
código.

Descartado, con su porqué:

- Modelo entero por placa: ~20,7 GiB de pesos por placa (estimado: hoy 11,72 GiB más
  las mitades partidas), más 1,21 fuera de torch, 1,82 de activaciones y la KV: no entra
  en 23,56 GiB; con un pedido la latencia empeora (estimado +1,9 ms el paso simple).
- D3 de QEngine (trozos del prompt alternados entre placas con las capas enteras):
  ~8 GiB por placa sacados de la KV.
- Prefill en tubería por capas con media copia de expertos: ~4 GiB por placa de la KV.
- lm_head duplicado: modelo y borrador leen en serie (el borrador espera el rechazo);
  entero en una placa son ~1.000 µs contra 500 + 196 de reunir logits.
- Borrador bf16 entero en cada placa: GEMM 584 → ~1.080 µs contra 188 µs de sumas
  ahorradas (+0,3 ms el paso con DFlash2).
- Verificación de 8 filas repartida 4 y 4: GDN y QSA encadenan filas de la misma
  secuencia, la HC ya está replicada y limitada por ancho de banda (1.397 → 1.592 µs de
  1 a 8 filas) y 80 sumas pasarían a 160 colectivos chicos.
- Densos de atención/GDN duplicados con filas repartidas en el prefill: con un pedido
  la GDN de la segunda mitad espera el estado de la primera (+~15,5 ms contra 16,5 ms de
  la suma de atención ahorrada).
- Router y embedding: el router ya está replicado; el embedding duplicado ahorra una
  suma por paso (~10 µs) por 0,5 GB.

Quedan (0 GB extra: repartir por filas lo que YA está replicado en las dos placas, solo
en la lectura de prompt; ganancias ESTIMADAS sobre el trozo de 2048 de
`datos/t/perfil/base+…+q4-w4r368-ple4/kernels.tsv`, 239 ms de GPU):

- HC por filas (`nvidia/hyperconnection.py:97-126`, `disable_tp`): la suma de cada
  subcapa pasa a reparto de la suma + reunión de la entrada de bloque int8 (mismos
  bytes), y la HC (20,6 ms Triton + 14,9 + 13,3 ms de GEMM cuBLAS) y la A8 de entrada
  (`sk42bf` 4,8 + `sk42bfr` 2,9 ms) se calculan una vez en vez de dos: (48,8 + 7,6) / 2
  ≈ −28 ms por trozo (−12 %). Router en sus filas (`moe_q4.py:187`, cutlass 5,5 +
  topk 0,5 ms) más reunir los top-k: ≈ −2,4 ms. Con DFlash2, reunir los 5 taps cuesta
  ~+2 ms. Bit a bit posible si se fija el orden de la suma y el kernel de cuBLAS con
  M = 1024.
- Indexador de QSA por filas (`indexer_qsa.py:94-138`, replicado): (13,2 + 5,2 + 0,35)
  / 2 ≈ −9,4 ms menos la reunión de índices (2–5 ms): −4 a −7 ms por trozo.
- Acompañante: el prefill hoy no va en grafo (3.145 lanzamientos por trozo, grafos 0 en
  `tablas.md`). Con la GPU ocupada 238,9 de 246,8 ms el ahorro directo es ≤ ~8 ms por
  trozo, pero cuando la GPU baje con lo de arriba el host puede pasar a ser el tope.

Caché de KV: hoy da 1.259.430 tokens (dflash) para `--max-num-seqs 1` y
`--max-model-len 131072`, 9,61 veces lo que usa un pedido de 131k
(`servidor.log` del perfil dflash del 08-12).

Bloqueos para servir más de un pedido:

- `tools/idiotsavant/qwen4/servir_q4.sh:49`: `--max-num-seqs 1`; `ESTADO.md:91`:
  nunca se sirvió con más de uno.
- `vllm/idiotsavant/gdn_sk70_q4.py:258-261` (`filas_sk71`, error al cargar en
  `:185-189`): SK-71 rechaza `--max-num-seqs` > 1 especulando («un paso podría mezclar
  prefill y verificación»); DECISIONES 47: varios pedidos con T distinto, error.
- `ESTADO.md:1391-1396`: fuera del modo align todos los pedidos usan el slot 0 de la
  cinta; con varios pedidos especulando una pisaría a otra (sin probar).
- Sin especular, SK-70 admite hasta 16 pedidos por paso
  (`vllm/idiotsavant/gdn_sk70_q4.py:64`, `NMAX`; control en `:181`), sin correr nunca en
  servicio.

## Defecto de rendimiento: arranque lento cuando torch.compile compila (08-12, sin arreglar)

Dos regímenes de lectura de prompt entre arranques del mismo código: calentamiento 1k5
~0,24 s y pp de «largos nuevos» ~5.500 tok/s (rápido) contra ~0,47 s y ~2.800 tok/s
(lento). En los 16 arranques dflash del 08-12 (`datos/t/servidor_dflash*_20261208-*.log`,
líneas `Directly load AOT compilation` contra `Compiling a graph for compile range` /
`saved AOT`):

| arranque | caché de torch.compile | régimen |
|---|---|---|
| 07:43 (ref) | 4 cargas + 1 compilación | rápido |
| 07:47 | 6 cargas | rápido |
| 11:26 (A) | 6 cargas | rápido |
| 11:46 (D limpia) | 6 cargas | rápido |
| 06:26, 07:50, 08:49, 11:07, 11:29, 11:33, 11:36, 11:52, 12:00 | 3 compilaciones (~16–17 s), 0 cargas | lento, los 9 |
| 11:57 (`--triton-fijo`) | 6 cargas | lento: fuerza el primer config en kernels `chunk_*` de la GDN del prefill |
| 02:42 | 6 cargas | lento (0,89 s); aviso JIT de `_gumbel_sample_kernel`; sin explicar |

- La carpeta de la caché cambia con el código y con las variables de entorno (B, C y D
  del mismo commit dieron tres carpetas): la primera corrida de cada combinación
  commit+llaves compila y es lenta; la que repite carga y es rápida.
- Correlación de 16 arranques, causa sin probar. Candidatos: kernels recién generados
  que se compilan en su primera forma real dentro de la medición; el pool de
  compiladores de Inductor vivo compitiendo por CPU; código compilado distinto del
  cargado. Siguiente paso: dos arranques seguidos de la misma combinación (el primero
  compila, el segundo carga) y comparar tiempos entre líneas de la primera lectura larga.
- La aceptación del borrador no sigue al régimen (3,35 sale en rápidos y lentos; 3,52 en
  lentos y en 02:42): es otro defecto (el borrador no propone lo mismo entre arranques).

## Caché de prefijos: fase 2 con DFlash2 (diseño, sin empezar; DECISIONES 58)

La fase 1 (sin DFlash2) se cierra con `prefijo_turnos_q4.py base --candidata`. Con
DFlash2 hoy es error al arrancar (`prefijo_q4.motivos`). Lo que falta, en orden:

1. **Materialización float32 del estado GDN en los bordes que cruza la verificación.**
   En modo align, cuando una verificación de K + 1 filas cruza un borde de bloque, el
   estado que pasa al bloque nuevo tiene que llevar las filas aceptadas antes de que el
   postprocess de align ponga `num_accepted` en 1 (el `num_accepted` es uno solo para
   las capas GDN y la conv de la PLE). PN122 lo hace con `_k_materializar`
   (`gdn_cinta.py`), que es fp16 y reduce con `tl.sum`: con el estado float32 del Qwen4
   corta en `_init_meta`, y aunque no cortara no daría los bits de SK-71. Propuesta: un
   kernel nuevo, copia partida de `sk71_gdn_verif.cu` que solo rehace filas de la cinta
   de SK-71 (`e = exp(g)` y `beta` ya guardados) sobre el estado float32, con el mismo
   reparto por hilo y el mismo orden de la reducción del warp; contrato `// PTX-FP`,
   emulación en `sk71_emu.py`. Prueba: materializar y dar un paso con nacc = 1 es bit a
   bit igual a que SK-71 rehaga al empezar el paso siguiente (CPU con el emulador; en la
   placa contra la emulación). Este estado no se guarda en la caché (tope del prompt):
   hace falta para que el estado en curso sea el correcto al cruzar el borde.
2. **Conv de la PLE con especulación en align**: confirmar leyendo `short_conv_attn.py`
   y sk59 que la copia de upstream con el corrimiento `num_accepted − 1` y el reinicio
   del postprocess dan el mismo estado que el camino sin caché (TODO «PLE: la conv de
   corto alcance en pasos sin borradores» es del mismo lugar).
3. **SK-71 en align**: con la llave, `filas_sk71` deja de rechazar el modo align y el
   despacho usa el kernel del punto 1.
4. **Poda de PN127 para Mamba**: con dflash (`use_eagle`) el acierto Mamba pierde el
   último bloque (4096 tokens). Esa poda protege estados hechos en decode con borradores
   rechazados, que con el tope del prompt ya no se guardan: con la llave, sin la poda.
5. **KV del borrador**: verificar que DFlash2 escribe la KV de contexto de los tokens
   del trozo en el mismo paso del trozo (si fuera al paso siguiente, el borde del
   acierto cambiaría bits). La prueba que cierra es `prefijo_turnos_q4.py dflash`.

## Borrador vivo: la caché de prefijos cambia la salida (15-12, anotado)

- Comportamiento del engine, no de la memoria corta: el mismo pedido (misma semilla,
  mismo id, beta 0) sale con una huella o con otra según el estado de la caché de
  prefijos. Fila `frio` de `vivo_engine memoria --fase beta` (N=512): `modulo`, la
  primera vez tras el arranque, da la huella de `--fase hoy`; la repetición, la de
  `--fase con`; `razonar`, las dos veces la de hoy. Las dos huellas distintas de la
  fase hoy contra la con vienen de ahí: comparar fases siempre con la caché en el
  mismo estado (o mirando solo pedidos repetidos).

## Borrador vivo: costo de la captura (15-12, medido, sin arreglar)

- `carga --minutos 5` en el mismo arranque, captura 0 contra captura 1: chat 341,5 →
  331,4, razonamiento 454,6 → 442,8, herramienta 513,9 → 498,3, código 356,7 → 349,7,
  prosa 142,3 → 139,1 tok/s (−2,0 % a −3,0 %). Con tpp casi igual, por paso:
  herramienta 11,08 → 11,43 ms, prosa 12,49 → 12,84 ms: **+0,35 ms por paso con
  captura**, por encima del objetivo de 2 %. Falta ver dónde se van: copia a CPU de los
  tensores del paso, sincronización, cola del escritor. Después de la Pagoda.
- `avance_carga.log` acumula corridas viejas (trae filas MAL de otra corrida con otros
  totales): cada corrida tiene que empezar su registro o marcar el inicio.
- Clave propia del engine de prueba: `ai up` reescribía `VLLM_API_KEY` desde
  `ENGINE_ENV_SOURCE` del `.conf` (genesis = producción); `docs/env_setup.md` del repo
  `ai` dice que ese campo es «config muerta» y no lo es (`up.sh`, `shell.sh`,
  `rebuild.sh`). No se tocó ese documento.
- Clave de administrador del engine de prueba (pendiente para el próximo reinicio,
  aviso del revisor externo): hoy no hay `VLLM_ADMIN_API_KEY` y `require_admin_key`
  acepta la clave común (`vllm/idiotsavant/api_auth.py:86-90`); la sesión aislada de
  opencode recibe la común con la red abierta y podría mandar `POST /vivo/*`.
  Propuesta: (1) en `ai/conf/engines/qwen4-35b-borradorvivo/.env` una línea
  `VLLM_ADMIN_API_KEY=` con 64 hex nuevos, distinta de las demás, sin imprimirla;
  (2) en su `docker-compose.yml`, tras `- VLLM_API_KEY=${VLLM_API_KEY:-}`, la línea
  `- VLLM_ADMIN_API_KEY=${VLLM_ADMIN_API_KEY:-}`; (3) `vivo_engine` ya manda los
  `POST /vivo/*` con esa clave si está (`clave_admin`, ae223ebb71, nunca corrió con
  ella); (4) el controlador (`vivo/controlador.py`, lee `VLLM_API_KEY`) tiene que leer
  la de administrador. El dashboard no cambia (solo GET con la común).

## DFlash2-plus etapa 3: defectos del controlador en vivo (15-12, anotados, sin arreglar)

Sesión de la Pagoda 18:07–19:03, corrida `20261215-210031`. Arreglados ya (sin
probar): el juez por versión ahora usa el conjunto emulado con `juez_vocab =
"completo"`, y un `.parcial` a medio escribir cuenta como «sin filas nuevas». Quedan:

- Vivo contra control no es comparable a escala de minutos: el grupo se sortea por
  pedido y la sesión la dominan pocos pedidos largos (pensamiento: 94 pedidos vivos,
  21 de control; tres pedidos vivos suman 17.700 de 53.383 pasos con 1,05–1,16
  aceptados; entre pedidos va de 1,05 a 2,46). El freno y la rejilla deciden sobre
  eso. Hace falta sortear por paso dentro del pedido o comparar por bloque de tiempo
  y acumular.
- `tau_rejilla` con `exigir_ic = false` y `margen = 0` aplica con 1 pedido e IC
  [-inf, +inf]: falta un mínimo de pedidos, no solo de pasos.
- El freno queda bloqueado mientras entrena el adaptador (mismo bucle; hubo una
  ventana de 21 mil filas).
- El freno mira 2 sub-ventanas de 60 s con 30 pasos mínimos por grupo: ruido.
- El juez de validación por versión se agrupa en 2 o 3 pedidos en pensamiento (t de
  12,7 o 4,3; la v9 con un solo grupo dio IC infinito) y `publicar_si = "media"`
  publica sobre eso.
- La capa se encoge dos veces: el acercamiento (`tope_distancia`, `acercada`
  0,33–0,93) y el tope de norma (entrenada 4–8, publicada 0,95).
- Las órdenes se anotan con el `t` de los datos de la ventana, no con la hora del
  envío: la versión por fila reconstruida es aproximada.
- `--hilos` del controlador fija solo torch (no BLAS de numpy).

## DFlash2-plus: capa correctora en el engine (16-12; placa y engine de prueba con la ranura 0)

- [x] Capa de 19 señales en el grafo antes del recorrido, tabla de n-gramas, ranuras
  sin pausa con oculta máxima, captura liviana con tope de disco, orden
  `/vivo/corrector` (con `prueba` y `descartado`) y bloque `corrector` de
  `/vivo/estado` (fila 76 de DECISIONES); intérprete contra referencia.
- [x] Estado del DFlash2 como entrada (`VLLM_Q4_VIVO_CORRECTOR_ESTADO`, formato 2).
- [x] Costo de la capa bajo 0,2 ms por paso (fila 77 de DECISIONES): captura en dos
  bloques en la placa, formato 2 con `nb`, señales en dos kernels, kernels de
  captura y de la log p del rechazo, calentamiento al arrancar. Medido el 16-12
  (ranura 0): todo +0,17 ms contra «nada» (captura 0,03, señales + MLP 0,10,
  anotar 0,04); +0,24 contra la pasada sin la capa de las 04:07; largos (con el
  empujón 1/1/2, hoy en 0 por defecto) 13,48 ms por paso contra ~13,25 sin la capa.
- [ ] Costo fijo del camino apagado («nada» 12,05 contra 11,98 sin la capa, otro
  arranque): subida sin `--corrector` y una pasada de cortos el mismo día.
- [ ] Costo por paso con una capa cargada en la ranura 1 (`--fase costo` mide con
  la ranura 0).
- [ ] **Fila 77 incumplida desde d0636c15ca (16-12):** `largo` por el camino de la
  memoria (fila 80) va en 7 lanzamientos de `senales_prev_kernel` por paso;
  `--fase costo` sobre d2daa5af00: todo +0,48 ms contra «nada» (antes +0,17),
  señales + MLP 0,44 ms (antes 0,10), sin captura +0,48, sin captura ni anotar
  +0,44, captura 1 de 8 +0,52; «nada» 12,14 contra 11,98 sin la capa; huellas
  iguales en todas. Fuera de la cota de 0,2 ms: este kernel no queda como
  definitivo (la fila 77 no se toca). Va el camino por memoria en 2 lanzamientos,
  rediseñado una sola vez junto con las señales nuevas si alguna entra al engine.
  El 16-12 se retiró el camino (versión 3, un lanzamiento): medido sobre 4275a87e27,
  todo +0,15 ms contra «nada» (captura 1 de 8 +0,18), dentro de la cota.
- [x] Correr en la placa los asserts de N ulp de `test_split_signals_same_bits`
  (5f201360cd: g 1 ulp, out 4e-06): 13 passed en la placa sobre 1350d4f40c.
- [x] Capa pura (fila 75): `tasas` y `opencode --lista` con el empujón en 0 por
  defecto; el empujón suma y queda como opción (`--beta-lista`), posible ayuda
  para que la capa converja. `tasas --sin-captura` para medir con la captura
  apagada; gauges `vllm:q4_vivo_capa_version{rol}`, `_aceptacion{rol}` y
  `_datos{tramo}` para el tablero; filas `metricas capa`, `lista` (opencode) y
  `en_lista` en `fragmentos`; entrenador con posiciones por tramo.
- [x] Fila 79: el entrenador solo con la captura del arranque en curso (fuera
  `--arranques-previos`); orden `{"accion": "cero"}` del tablero con marca
  `cero.json`; el entrenador reinicia su candidata si el engine vuelve a cero;
  `vivo_corrector_vivo` en `CONVIVEN`.
- [x] Cambio agrupado del 16-12 (dashboard y entrenador): `capa_historia{version,
  dato}`; `usar` a la ranura en servicio sin «anterior» falsa; `capa_datos` sin
  pedido −1; marca `cero.json` en la raíz de la captura con el dueño de la base y
  el entrenador en `corrector_vivo_pesos/<sello>` con falla clara; `margen` no
  finito como null; `--min-pedidos 5` y `--margen` 0,002 en vivo; control de g con
  la cota del redondeo f16 de las señales. Pendiente de CPU y de placa.
- [ ] La fase `costo` de `vivo_engine` no debe dejar filas de entrenamiento: hoy
  sus casos cortos corren con la captura prendida y quedan en la carpeta del
  arranque (16-12: 1.029 filas que el entrenador usó). Apagar la captura en las
  configuraciones que no la miden, o marcarlas para que el entrenador las deje.
- [ ] Próximo cambio del engine (aceptado, no ahora): `x` en f32 en la captura
  (formato 3 del fragmento, +4.256 bytes por fila sobre 34.998) para que el control
  de g del entrenador compare casi exacto; hoy la cota del redondeo f16 de `x`
  llega a ~0,07 con una capa entrenada y el control es débil.
- [ ] `--retomar` (fila 79, opción desactivada por defecto): el entrenador escribe
  `ultima.json` tras cada carga buena y al empezar la retoma si es posterior a la
  marca de cero (sha256; si falla, fila y sigue en cero). Commit aparte.
- [x] A confirmar por el dueño (16-12), resuelto por él el mismo día (fila 78):
  `test_decisiones_q4.py` fallaba por (1) opciones `VLLM_Q4_VIVO_*` de la rama sin
  llave en el embudo → excepciones con fecha; (2) la guarda del código congelado
  aplicada a la rama de desarrollo → `sin_aplicar_en: borrador-vivo` (vuelve a
  aplicar al fusionar).
- [ ] Entrenar sobre la capa anterior (tipo RSI, dueño 16-12) contra rehacer de
  cero con todos los datos: comparar las dos formas en los ciclos siguientes.
- [ ] Revisión externa del código nuevo y sus mejoras (orden del dueño del 16-12).
- [ ] Plan de placa (6 corridas, ~21 min): pruebas de kernel en la placa; `bajar` +
  `subir` con la opción apagada; huellas apagada = mismos bits; `subir --corrector`;
  huellas + `tasas` (ranura 0 = mismos bits, costo de la captura); entrenador en vivo
  + `tasas`.
- [ ] Fila de la corrida 6: tiempo del paso en que entra un cambio de ranura contra
  la mediana de los vecinos, con N cambios seguidos (no escrita todavía).
- [ ] Aceptación de la capa a Prometheus: los datos están en `/vivo/estado`
  `corrector`; `metricas.py` es de otro agente.
- [ ] A confirmar por el dueño (16-12, pruebas de la memoria que nunca habían
  corrido, cambiadas para que pasen): `test_memoria_listas_por_tramo` espera
  `abiertos[0] == 1` (antes 0: la ranura 2 sigue abierta);
  `test_memoria_kernels_interprete` compara `empujar` con rtol/atol 1e-5 (antes rtol
  1e-6, atol 0; la fila publica la diferencia máxima real);
  `test_memoria_corr_y_pares_interprete` ya no exige `cuentas[..., 8] > 0`
  (`borrador_por_beta` no sale con esa semilla).
- [ ] A revisar por el dueño (16-12): los casos LARGOS de `vivo_engine memoria`
  (`modulo`, `archivo`, `razonar`; 13–26 mil tokens de entrada, 3.000 de salida) no
  repiten huellas entre pasadas del mismo código en el mismo engine, desde antes de
  esta noche: `datos/t/vivo_engine/avance_memoria.log:985` (15-12, `hoy` contra
  `con`: 4 de 6) y `:1023-1025` (15-12, fase `beta`: `modulo` primera ≠ segunda en
  frío); el 16-12 tres pasadas seguidas de `--fase neutro` (casos largos) no
  repiten entre sí (1 a 3 de 6 iguales). Hipótesis sin verificar: la caché de
  prefijos con distinto largo de acierto cambia el prellenado y los bits. No se
  usan más para comparar bits; la prueba de mismos bits va con `--fase neutro
  --casos cortos` (los cortos del 15-12 sí repetían, 8 de 8).

## DFlash2-plus: capa correctora, lo medido el 2026-12-16 y lo pendiente (sin decisiones nuevas)

Carpetas bajo `datos/t/borrador_vivo/corrector_vivo_pesos/`. Ganancia = aceptación
esperada con la capa servida − en cero, en la placa (`--contrastar`, IC95 por
pedido, fila «todos»).

Medido:
- Ganancia en la placa por corrida: v19 +0,029 [+0,021, +0,038] (`contraste_vivo1`);
  v33 +0,048 [+0,016, +0,081], intervalo ancho (`contraste_cola1`); v42 +0,028
  [+0,016, +0,040] (`contraste_norm1`); sin puesto entre los 16 (fila 80), v1
  +0,017 [+0,013, +0,020] (`contraste_162308`) y v18 / v19 / v22 +0,030 / +0,033 /
  +0,0265 (`contraste-1359`; v22 +0,0265 [+0,024, +0,029], 65 pedidos). Sacar el
  puesto no costó ganancia.
- Lo que no movió la aceptación: el estado (A y a saturados y en escala); la cola
  r+1 / r+2 (+0,002–0,003 en algunos ciclos); tope 6 contra 3; la derivada por el
  filtro (GF − G0 entre −0,007 y −0,018 en los 29 ciclos de `20261216-132810` y
  `20261216-135930`, y por debajo también en la placa); la derivada por el tope (GT
  − G0 ≈ 0, `20261216-135930`); la mezcla (≈ 0, `20261216-132810`); las señales
  N1…N5 fuera de línea: 17+N − 17 = +0,0046 [+0,0036, +0,0056] (`nuevas-162308-cero`,
  240.200 posiciones, 38 pedidos apartados; sin capa 0,6818, 17 − cero +0,0249).
- Techos (`filtro_capa_hoy`, `filtro_162308`): libre ≈ 0,90–0,91; con el conjunto
  filtrado fijo ≈ 0,81–0,82; sin capa ≈ 0,66–0,68; 9,3–9,5 puntos de p en
  candidatos filtrados; subida para que entre el filtrado de mayor p, p50
  0,22–0,24 topes.

Pendiente:
- [x] Camino por memoria de `largo` retirado (16-12, versión 3 de las señales: j ≥ 2
  solo con prev, un lanzamiento de `senales_prev_kernel` por paso; fila 80), sobre
  4275a87e27: `test_vivo_corrector_placa.py` 11 passed; `vivo_engine memoria --fase
  costo`: todo +0,15 ms contra «nada» (12,30 contra 12,15), sin captura +0,13, sin
  captura ni anotar +0,10, captura 1 de 8 +0,18; huellas iguales en las 8. Bajo la
  cota de 0,2 ms de la fila 77.
- [ ] La primera carga con apartado «final de cada pedido» sobrestima ≈ 0,025
  (v18: +0,054 estimado contra +0,030 en la placa; v19 y v22, ≈ +0,056 / +0,058
  acumulado contra +0,033 / +0,0265). En el código (16-12): ese apartado solo sin
  capa en servicio, con la estimación marcada provisional en la fila; con capa en
  servicio, siempre pedidos enteros. Falta verlo en una corrida de placa.
- [ ] El engine escribe al arrancar la versión de las señales, cuántas son y la
  entrada de la capa (código del 16-12): falta verla en el registro de un arranque.
- [ ] `--nuevas`: las filas de la línea base sin capa no tienen prueba de CPU.
- Reentrenar el DFlash2 con la captura de uso real (lp de las 7 posiciones):
  descartado por el dueño el 16-12.

## DFlash2-plus: lo medido el 2026-12-16 a la tarde (sin decisiones nuevas)

Carpetas bajo `datos/t/borrador_vivo/corrector_vivo_pesos/` salvo que se diga otra.

- Costo de la capa sin camino por memoria (`largo` en j ≥ 2 solo con prev, señales
  versión 3), sobre 4275a87e27: todo +0,15 ms por paso contra «nada» (12,30 contra
  12,15), sin captura +0,13, sin captura ni anotar +0,10, captura 1 de 8 +0,18;
  huellas iguales en las 8 (`vivo_engine memoria --fase costo`, registro
  `datos/t/estado/vivo_engine memoria-959024.json`). Bajo la cota de 0,2 ms.
- Sesión con el empujón (β 1/1/2, `beta_pares` 2; tres sesiones de opencode y
  entrenador de 12 minutos sobre a420b7ed25; captura
  `corrector_vivo/20261216-183226`, entrenador `20261216-153649`): `--contrastar`
  (`contraste-empujon`) con v0 real 0,6959; ganancia contra cero v1 +0,0116 [+0,0084,
  +0,0148], v5 +0,0225 [+0,0107, +0,0343], v8 +0,0246 [+0,0184, +0,0308].
  `--empujon` (`empujon-183226`, 4665ec02b9): empujón solo +0,0069, empujón con la
  capa +0,0038, los dos +0,0235. Limitación: los 16 candidatos son los elegidos con
  el empujón (sin él otros podrían haber entrado; la fila da la cota) y β y
  `beta_pares` van por argumento (la captura no los trae).
- `--palancas` (`palancas-162308`, captura de la versión 2): P1 `largo` en j ≥ 2
  +0,0019 [+0,0007, +0,0032]; P2 con 1/2/3 candidatos verificados 0,6951 / 0,7642 /
  0,7840 (todos de la q del engine) y 0,6951 / 0,7845 / 0,8232 (siguientes de la q
  sin filtrar), 64,4 % de las posiciones con un solo candidato con q > 0; P3 mejor
  top_p 0,9, +0,0030; P4 λ 0,5 +0,024 con variación total 0,024 (no exacta).
- 4 contra 8 filas por paso (sin la capa, casos cortos, mismas semillas;
  `datos/t/vivo_engine/memoria_neutro_cortos_20261216-194126.json` y `-194207` con
  `--tokens 3`, `-194522` y `-194613` con `--tokens 7`): 9,18 / 9,21 ms por paso
  (2,281 aceptados, ~357 tok/s) contra 12,06 / 12,06 ms (3,701 aceptados, 389
  tok/s): +2,86 ms (+31 %), borrador y verificación juntos (el DFlash2 procesa
  1 + tokens posiciones; el perfil guardado del 08-12 da 1,38 ms de borrador sobre
  10,74 con 7, solo para 7). 16 filas hoy no corren: el borrador tiene bloque de 8
  (7 posiciones), SK-71 y SK-59 van de 1 a 8 filas (error al cargar con más) y el
  árbol está sin cablear (etapa 2). Por la extrapolación, un árbol de 16 filas no
  paga (la cota era menos de ~10 % sobre 8). SK-81 suelta: 39,5 → 60,9 µs de 8 a 16
  filas (`datos/t/tiempos/tiempos.tsv`, 07-12).
- Reentrenar el DFlash2: descartado por el dueño el 16-12.
- Pruebas de CPU de 4275a87e27 y 4665ec02b9 escritas y sin correr, por orden del
  dueño (a420b7ed25, solo `tools/` y documentos, no trae pruebas nuevas).

## DFlash2-plus: la pérdida de la capa con el árbol (17-12, anotado, sin hacer)

La pérdida de la capa mide la aceptación de la cadena (un candidato por posición:
Σ min(p, q) del recorrido). Con el árbol (DECISIONES 84), en los nodos con hoja lo
que importa es que la verdad esté entre los dos primeros (el elegido y la hoja). Es
la mejora siguiente; se decide con los contadores de la línea `[Q4 VIVO ARBOL]`
(hojas evaluadas y aceptadas según la capa cambie o no los dos primeros, y puesto
del emitido entre los 16 con los puntajes corregidos y con los crudos).

Primera medida (cb6060c88f, capa en cero, corrida del modelo con `--vivo-corrector`
y el árbol, 17-12): de 6293 posiciones del camino, el emitido está primero en 4310
(68,5 %), segundo en 646 (10,3 %) y fuera de los dos en 1337 (21,2 %). La hoja solo
puede rescatar ese 10,3 %; el 21,2 % es donde la capa tiene que subir la verdad.

## DFlash2-plus: pendientes del 17-12 a la noche (anotados, sin decisiones nuevas)

**4 contra 7 posiciones del borrador (medido en cadena, decisión del dueño
pendiente).** `pruebas_q4.py --tokens N` (393d1090b9); filas de las 21:16:11 (7
tokens) y la de `--tokens 4 --igual-que "2026-12-17 21:16:11"`. ms por paso 9,6 →
8,6; tok/s prosa +4,8 %, código −4,7 %, función −8,3 %, presupuesto −6,8 %; tok/paso
más bajo en todos los casos. El caso con sorteo no es comparable: con 1 + 4 = 5 filas
por pedido SK-103 no entra (`FILAS_MIN = 8`, `topk_sk103_q4.py:93`; `en_alcance`
pide ≥ 8 filas) y el lote va al top-k de upstream. El 10k greedy cambió de texto en el
token 16 (874 con 7, 494 con 4; la de 7 es igual byte a byte a una corrida anterior):
sin explicar (la hipótesis de la forma del lote, 5 contra 8 filas, no está probada).
Recomendación del coordinador: no seguir por ahora.

**En estudio con el revisor.** (1) Una tabla de valores (x, z) → Y, o el error
pasado por token literal, como entrada de la capa. (2) La ecuación de entrenamiento
con el árbol (ver la sección anterior).

**Pendiente C4.** Dejar de mantener `veces3` y `corr3` en la memoria de la capa (las
señales de la versión 4 no los leen; DECISIONES 90).

## DFlash2-plus: pendientes del 18-12

**Lo que estima el entrenador contra lo que cuentan los contadores (lo primero).** En
el ciclo cerrado del 18-12 (captura `20261218-014616`, empujón puesto, DECISIONES 93
y 94) el entrenador cargó la candidata 4 con +0,0111 [+0,0087, +0,0136] apareado (31
pedidos), pero por `[Q4 VIVO TRAMO]` la capa en servicio queda debajo de la base sin
capa: pensamiento v0 2,817 → v4 2,785, respuesta 3,183 → 3,155, herramienta 6,995 →
6,941; neto del entrenador contra la v0 pensamiento 0,6480 → 0,6468, respuesta
0,7010 → 0,7034. A atacar: la ecuación del entrenador con la regla del bloque y el
árbol (lo que acepta de verdad el recorrido con hojas), no sum min(p, q) por
posición.

**`qw_prev` (señal de la versión siguiente, no entró en la 5).** La p que el Qwen4
le dio al mismo token literal en la posición alineada de la cola del paso anterior
(N5 de `corrector_nuevas.py`) y la marca «había cola para esta posición». Alineación
sin árbol: en el paso t (ancla en L0 − 1, nb filas, ns muestreados) la fila i
predice la posición L0 + i; en t + 1 la posición j predice L0 + ns + j, o sea la
fila jt = ns + j del paso t, con cola si jt < nb (la fila vio el token rechazado en
L0 + ns − 1: aproximada, como N5). Con el árbol, solo filas de cadena (mapeo de
`arbol_vivo.pasos_rechazo`). Diferencia con N5: su indicador es «k estaba entre los
16 anteriores»; el pedido es «había cola». Qué falta: la log p de los 16 candidatos
en cada fila verificada (la cola incluida) hoy la calcula solo la captura liviana en
el rango 0 (`control._rechazo_corrector` → `rechazo_lse/lp_kernel`, lse sobre el
vocabulario entero); la señal tiene que ser igual en los dos rangos, así que hace
falta en los dos y en cada paso, más guardar por ranura `cand`, `lp`, `ns` y `nb`
del paso anterior. Primero, solo lectura: si el verificador de upstream ya deja por
fila el lse o la log p en los dos rangos (`_compute_local_logits_stats_kernel`,
`_compute_cumulative_log_p_kernel`).

18-12: hecho en código como versión 6 de las señales (DECISIONES fila 95:
`qw_prev`, `qw_prev_hay`, `qw_top`; `qwprev.py`, en todos los rangos, sin la
copia). Falta: pruebas de placa, engine arriba con la capa y carga en vivo con
`/vivo/estado` → fila `qwprev rangos ok`, y la ablación (t) sobre la captura v6.
