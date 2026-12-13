# evaluacion

Evaluación de un checkpoint del Qwen4 (p. ej. con el LoRA rdsm) contra el actual, con
la misma configuración que el engine. Todo va por el panel con `--fondo`; las filas
se miran con `/testspane`. Viene de los scripts sueltos de Gemini del 10-11-12 (sus
resultados, en `datos/t/evaluacion/gemini_2026-12-11/`).

| carpeta | qué hay |
|---|---|
| `servicio.py` | el servidor como el engine (llaves de la candidata sin `ple_vram`, MAX_LEN 450.000, 6 pedidos, borrador k=5, caché de prefijos, cabeza y borrador de la carpeta), sus comprobaciones y las 6 preguntas cortas |
| `lora/lora_q4.py` | `mezclar` LoRAs sobre `q4-base`, `armar` la carpeta servible `-ple4` y `verificar`la |
| `opencode/` | RPG de consola y batería anti-bucle (10 sesiones en 5 agentes) como tareas de `opencode_q4.py --conjunto evaluacion`; `bucles.py` suma al juez de `opencode_juez.py` los argumentos vacíos repetidos y el texto degenerado; `cajas/` son los archivos fijos que se copian a cada sesión |
| `card/card_q4.py` | preguntas cortas y benchmarks del card (harness de Genesis) con xhigh y tope 200.000; `analizar` vuelve a sacar las filas |
| `borrador/velocidad_q4.py` | aceptación del borrador y tok/s con 1 a 6 pedidos a la vez (en inglés), y prefill de 28k y 57k tokens; `--borrador` sirve otro DFlash2 |

Se reusan `opencode_q4.py` (caja, relevo, config derivada sin tocar la del dueño),
`opencode_tareas.py`, `opencode_juez.py`, `pruebas_q4.py` (`levantar`, `Servidor`,
`especulacion`), `llaves_q4.py`, `servir_candidata_q4.quitar`, `convertir_ple_q4` y
`lm_head_int8_q4`.

## Orden (desde `vllm-idiotsavant/`; `P=tools/idiotsavant/qwen4_looped`, `D=../datos`)

1. Mezclar, cuantizar, armar y verificar (CPU salvo la cuantización):

        .venv/bin/python $P/lanzar_q4.py herramienta lora --memoria 24G --fondo -- \
            mezclar --nombre rdsm --lora RUTA_ADAPTADOR
        .venv/bin/python $P/cuantizar_q4.py calibrar --modelo $D/q4-rdsm-bf16 \
            --calib $D/mezcla/calib.npy --trabajo $D/q4w-rdsm-r368 \
            --salida $D/q4-rdsm-w4r368 --n0 2048 --reusar-expertos $D/q4-w4r368 \
            --no-lm-head-int4 --servida-de $D/q4-tok-oficial --ple $D/q4-w4r368 --fondo
        .venv/bin/python $P/cuantizar_q4.py cuantizar (los mismos argumentos) --fondo
        .venv/bin/python $P/lanzar_q4.py herramienta lora --memoria 24G --fondo -- \
            armar --fuente $D/q4-rdsm-w4r368

   `armar` verifica al terminar; `verificar CARPETA` lo repite solo.
2. Preguntas cortas: `.venv/bin/python $P/evaluacion/card/card_q4.py preguntas
   --modelo $D/q4-rdsm-w4r368-ple4 --fondo`
3. RPG: `.venv/bin/python $P/opencode_q4.py correr dflash --engine
   $D/q4-rdsm-w4r368-ple4 --conjunto evaluacion --tareas rpg_consola --fondo`
4. Anti-bucle: lo mismo sin `--tareas` (las 10). Barrido de penalizaciones:
   `--barrido 1.05:0.14,1.05:0.10,...` (solo en la config derivada).
5. Borrador y velocidad: `.venv/bin/python $P/evaluacion/borrador/velocidad_q4.py
   --modelo $D/q4-rdsm-w4r368-ple4 --fondo`
6. Card: `.venv/bin/python $P/evaluacion/card/card_q4.py correr --modelo CARPETA
   --fondo`, con la carpeta nueva y con la actual (la del repo HF). Reanudable.

Pruebas de CPU: `lanzar_q4.py pruebas --tanda evaluacion --cpu --fondo`.
