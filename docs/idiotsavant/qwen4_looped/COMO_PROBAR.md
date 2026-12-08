# Cómo se prueba el Qwen4

Esta es la **única** forma de correr pruebas con la GPU o con el modelo. Vale para quien
sea que trabaje en el proyecto, persona o asistente.

Lo decidido (checkpoint, llaves de la candidata, formato de cada pieza) está en
[`DECISIONES.md`](DECISIONES.md); para probar lo decidido, `--candidata`.

## La regla

0. **Toda prueba va por el panel** (el dueño: "todo todo todo test va siempre por el
   panel"; "y todo proceso largo tambien siempre por el panel"). También las de CPU y
   las de kernel de segundos: nada de `pytest` suelto ni de Python en línea leyendo
   registros o npz. Los procesos largos (conversiones, capturas, calibraciones,
   entrenamientos) también: con su propio `--fondo` o por `lanzar_q4.py herramienta`.
   Lo vigila `test_decisiones_q4.py` (fila 40 de `DECISIONES.md`).
1. Toda prueba (de la placa, del modelo o de CPU) y todo proceso largo se corre con uno
   de los scripts de este documento (la tabla de abajo, `lanzar_q4.py`). Nada de comandos
   armados a mano: ni `for`, ni `timeout`, ni `tail`, ni `sleep`, ni scripts sueltos en
   `/tmp` o en el scratchpad.
2. Siempre en segundo plano (`--fondo`): la prueba no bloquea la consola ni la sesión.
3. El avance y el resultado se validan con las filas del panel (`/testspane`, la línea
   de estado del CLI o el aviso). Si falta un dato que la fila no da, el registro se lee
   una vez con la herramienta de lectura; nunca sondeándolo ni con scripts o Python en
   línea. Si el dato hace falta seguido, se agrega como fila.
4. Si hace falta una prueba que no está, primero se agrega como script en
   `tools/idiotsavant/qwen4_looped/` que use `panel_q4.py`, se suma a la tabla de abajo y
   recién después se corre.

## Pruebas de CPU y procesos largos: `lanzar_q4.py`

    .venv/bin/python tools/idiotsavant/qwen4_looped/lanzar_q4.py pruebas ARCHIVO... --cpu --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/lanzar_q4.py pruebas --tanda NOMBRE --cpu --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/lanzar_q4.py pruebas test_skNN.py --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/lanzar_q4.py herramienta NOMBRE --fondo -- ARGS
    .venv/bin/python tools/idiotsavant/qwen4_looped/lanzar_q4.py lista

- `--cpu`: esconde las placas (`CUDA_VISIBLE_DEVICES=""`), no toma el candado y, si lo
  tiene otro (una corrida del modelo arrancando o midiendo, una prueba de kernel), espera
  a que se suelte (fila `espera`; tope `--espera`, 4 h). Sin `--cpu`: con el candado
  (lo de antes `kernel_q4.py`, que queda como alias).
- Cola (08-12): `lanzar_q4.py` (placa), `pruebas_q4.py`, `perfil_q4.py`, `capas_q4.py todo`
  y `prefijo_turnos_q4.py` con `--fondo` ya no se rechazan
  si la placa está tomada o si hay un trabajo pesado nuestro de CPU (un scope con tope)
  andando: el lanzamiento dice `en cola: …`, el proceso de fondo espera con filas
  `espera ··· la placa la tiene …` / `espera ··· trabajos pesados andando …` (este
  segundo, ya con el candado tomado) y arranca solo al liberarse, con el tope de
  `--espera` (4 h; las otras, 4 h fijas). Después de esperar repite la fila
  `codigo` (el árbol pudo cambiar). Se rechaza de entrada solo lo que esperar no
  arregla: el comando que no se puede servir (`revisar_args`/`llaves_q4.validar`, antes
  de encolar), árbol sucio con `--exigir-limpio`, la receta, la RAM. Desde el 08-12
  (tarde) también `verif_exacta_q4.py`, `pensar_q4.py`, `opencode_q4.py` y
  `captura_dflash2_q4.py`: sin cola, el proceso grande ajeno las cortaba antes del
  criterio de memoria. Sin cola quedan solo las que no levantan vLLM
  (`cuantizar_q4.py`, `largo_capa_q4.py`, `referencia.py`, `simular_w4a8.py`,
  `tiempos_q4.py`). Prueba: `test_candado_gpu.py` (tanda `pruebas`;
  `test_las_herramientas_que_toman_la_placa_hacen_cola` falla si aparece una nueva sin
  cola).
- Proceso grande ajeno (RSS > 4 GiB que no es un scope nuestro, p. ej. un servidor de
  juegos del dueño): no se espera ni se toca. Lo que no carga el modelo (pruebas de
  kernel en la placa por `lanzar_q4.py`, herramientas de placa sin `modelo=True`)
  arranca igual si quedan 8 GiB libres (`MINIMO_LIBRE`): fila `memoria ok N GiB libres
  (minimo 8, sin cargar el modelo); aviso, procesos grandes: …`; con menos, MAL. Lo que
  carga el modelo (`pruebas_q4.py`, `capas_q4.py`, `perfil_q4.py`,
  `prefijo_turnos_q4.py`, `evaluar_taps`, `entrenar_dflash2`, todo lo que levanta vLLM)
  sigue frenado por ese proceso, como antes (el pico es de ~50 GiB), salvo que la corrida
  lleve `--ple-disco` o `--ple-vram` (la PLE fuera de la RAM; opciones de la rama
  `claude/qwen4-ple-vram`: se leen de los argumentos, existan o no) y queden 24 GiB libres
  (16 con `--soltar-carga`): fila `memoria ok N GiB libres (minimo 24, modelo con
  --ple-vram); aviso, procesos grandes: …`; con menos, MAL (`candado_gpu.minimo_modelo`).
  `--candidata` trae `--ple-vram` y `--soltar-carga` (DECISIONES 62): el mínimo es 16 y
  la fila dice `modelo con --ple-vram --soltar-carga (de --candidata)`.
- Extensiones (08-12): `lanzar_q4.py` de placa (pruebas sin `--cpu` y herramientas de
  placa), en `preparando` y antes de tomar la placa, compara el árbol desde el que se
  lanza con el principal: si le faltan las extensiones compiladas (`vllm/*.so`,
  `vllm/*/*.so`, `vllm/idiotsavant/kernels/marlin_s16/build`; en un worktree, enlaces al
  principal), fila `extensiones MAL faltan N (…) en <árbol>; enlazar desde <principal>` y
  corta. No las crea. Desde el principal, `extensiones ok`.
- Tandas (`lanzar_q4.py lista`): `determinismo`, `decisiones`, `pruebas`, `llaves`,
  `huella27b`, `vllm_vs_hf`, `moe`, `a8`, `lanzador`, `opencode`, `dflash2_entrenar`, `fabrica`,
  `ajuste`, `rsi`.
- Herramientas: solo las nombradas en `HERRAMIENTAS` (no un shell libre); con el candado
  solo las que usan la placa. Las que tienen `--fondo` propio se lanzan con el suyo.
- Todo en un scope con tope de memoria (`--memoria`, 12G) y de tiempo (`--tope`, 30 min).
- Filas: `codigo`, `candado` o `espera`, las que la prueba imprime con `fila `, una por
  archivo `pytest ARCHIVO ok|MAL N passed, M failed, K skipped` (en CPU, un archivo todo
  saltado porque pide la placa es ok), una `MAL falla ARCHIVO::PRUEBA` por prueba que
  falla y al final `pruebas NOMBRE ok|MAL`. Registros en `datos/t/lanzar/NOMBRE/`.
- Prueba propia: `test_lanzar_q4.py` (tanda `lanzador`).

## Los scripts

| Qué mide | Comando | Cuánto tarda |
| --- | --- | --- |
| La candidata (`--candidata`, `pruebas_q4.py` y `perfil_q4.py`): prende las llaves y sirve el checkpoint del bloque `candidata` de `DECISIONES.md` (= `llaves_q4.CANDIDATA`; con otro `--modelo` corta). Con el servidor arriba, filas `receta` (`receta_q4.py`) por pieza contra lo decidido: lm_head (clase, dtype, PN139), HC (`w8fh` o SK-80 `w8a8h16`), checkpoint y su huella, KV int8, formato de la tabla PLE y SK-51, y las `VLLM_Q4_*` prendidas (ni de más ni de menos). `ok`, `AVISO` (se sirve lo de antes a sabiendas: HC `w8fh`, tabla FP8) o `MAL`, que corta la corrida | `pruebas_q4.py base --candidata [--kl …] --exigir-limpio --fondo` | lo mismo que sin `--candidata` (la receta lee el registro y las cabeceras del checkpoint: <1 s) |
| El modelo servido: coherencia, pp y tg, consistencia, aceptación, y pp y tg con ~10k de prompt | `pruebas_q4.py MODO --fondo` | arranque hasta 5 min + batería hasta 30 s + velocidad 10k hasta 60 s (*estimado* ~5–15 s: el perfil del 06-12 dio pp 5.866 tok/s con 30.839 tokens; sin medir con 10k) |
| Caché de prefijos (`VLLM_Q4_PREFIJO`, DECISIONES 58, fase 1 sin DFlash2): sirve con `--prefijo` (siempre; `PREFIJO=1`: `--enable-prefix-caching --block-size 4096`). Filas: `llave prefijo` (el planificador validó la rejilla); `memoria KV` (tokens de KV con el bloque 4096 contra la última fila de la misma configuración sin `+prefijo` en `pruebas.tsv`: el costo fijo del bloque; AVISO sin referencia); `hashes hoy` (prosa y código de la batería contra `4bb720dd19` / `e1ec3d5d3c`, informativa: AVISO si difieren, el bloque cambia el recorrido de la KV paginada); `turnos` (turno 1 de texto natural, `--texto1` ESTADO.md recortado a `--tokens-turno1` 20.000 tokens, 300 generados; turno 2 = turno 1 + respuesta sin el pensamiento + `--texto2` PLAN.md a 1.000 tokens; P1, P2, compartido y acierto esperado ⌊min(compartido, P1, P2 − 1) / 4096⌋ · 4096; MAL si no llega a dos bloques); `acierto` (de `vllm:prefix_cache_hits` de `/metrics`: con caché lo esperado, sin caché 0; la caché se evita con otra `cache_salt`); `turno 2` (con caché = releyendo: mismos ids, el criterio de aceptación); `repite` (releyendo dos veces); `lectura` (tiempo al primer token del turno 2 con y sin acierto). Fila en `datos/t/prefijo.tsv`. CPU: `lanzar_q4.py pruebas test_prefijo_q4_cpu.py --cpu --fondo` (rejilla, tope del gestor con y sin la llave, validación, herramientas). Con `pruebas_q4.py --prefijo` la batería no mide lo de siempre (un pedido repetido acierta): para la caché, este script | `prefijo_turnos_q4.py base --candidata --fondo` | arranque hasta 5 min (*estimado*: la primera vez con la llave recompila, la llave entra en la huella de compilación) + pedidos hasta `--segundos` 600 (*estimado* ~1 min: tres lecturas de ~21k y cuatro generaciones de 300) |
| KL del modelo servido contra la referencia `datos/t/ref_ed.npz`, por tramo de posición (0-64, 64-512, 512-1024, 1024-2048, 2048-4095, y 64 posiciones a cada lado de 512 y del trozo de prefill de 2048): las primeras W ventanas de `calib.eval.npy` (4.096 tokens) como prompt de ids con `prompt_logprobs` 20; KL(ref‖servido) con `referencia.kl_topk` (los ids del top-20 de la referencia que el servidor no devolvió van con su 20.º logprob: da de menos, y el sesgo se mide antes de levantar en cada `--sim`, que tiene la KL exacta), top-1 igual, cobertura y NLL; lo mismo contra cada `--sim`. Valida que las ventanas sean las de la referencia, el eco de los ids (4.096 iguales) y 4.095 posiciones con top-20 por ventana; cobertura < 0,9 es `MAL`. Solo `base`, con o sin llaves. Filas en `datos/t/kl_servido.tsv`, top-20 servido en `datos/t/kl/servido_CONFIG.npz`; registros `avance_CONFIG+kl.log` | `pruebas_q4.py base [LLAVES] --kl [--kl-ventanas 4] [--sim hc_d1_bf16 hc_fp_bf16] --exigir-limpio --fondo` | *estimado*, sin correr: arranque 2–5 min + ~1 min la batería (4 prefills de 4.096 con top-20) + ~1 min de puntaje en CPU (12 s por simulador antes de levantar) |
| KL del camino de decode (`--kl-decode`, con `--kl`, en el mismo arranque y después del prefill de cada conjunto): por ventana un pedido con prompt = los primeros `--kl-decode-prompt` (64) ids y el resto forzado por el trace replay del runner V2 (el servidor se levanta con `--enable-trace-replay`; `vllm_xargs={"trace_decode_token_ids": ids}`, que el protocolo de completions pasa a SamplingParams solo si el pedido trae la clave), `logprobs` 20 de la distribución real (el sampler pisa el token antes de juntarlos); cada posición desde P-1 es un paso de decode y se puntúa como el prefill. Un procesador de logits propio (`--logits-processors`) no sirve: obliga al runner V1, que no prepara las entradas del PLE ("PLE inputs were not prepared"). De a un pedido, con `--max-num-seqs 1` (pasos de 1 fila: el camino de SK-55 de la HC int8); `--kl-decode-lote` (apagado: Qwen4 nunca se sirvió con más de un pedido) agrega las mismas ventanas a la vez con `--max-num-seqs` = ventanas. Filas: `kl decode ventana i/W ok eco N/N` (generado = forzado, tok/s con los logprobs), `eco decode ok W/W`, `decode uno por vez ok` (de `vllm:iteration_tokens_total`: W pasos de prefill y W·(N-1) de 1 token) y las de puntaje con `eval` = NOMBRE+decode / +decode_lote. Top-20 en `servido_CONFIG[+NOMBRE]+decode.npz` y `+decode_lote.npz`, con 0..P-2 copiadas del prefill (`desde` = P-1); el pareado decode − prefill va después con `analizar_hc_kl.py --servido PREFILL --servido-b DECODE --recortada ref:servido ref:servido_b` | `pruebas_q4.py base --hc-sk --hc-int8 --gemm-juntas --router-sk --ar-moe-i8 --kv-int8 --ple-sk --a8 --modelo DATOS/q4-w4r368 --kl --kl-ventanas 16 --kl-decode --exigir-limpio --fondo` | *estimado*, sin correr: arranque 2–5 min + ~1 min el prefill + ~6–7 min de decode de a uno (16 × 4.032 pasos a ~170 tok/s) + puntaje |
| KL del modelo servido en varios conjuntos en un solo arranque (p. ej. un checkpoint rotado contra los tres conjuntos de la mezcla): `--kl-eval` y `--kl-ref` de a pares, en orden; todos se validan antes de levantar (`kl entradas ok` por conjunto; pares desparejos, nombres repetidos o `--sim` con más de uno: `MAL` y no se levanta); por conjunto su top-20 en `datos/t/kl/servido_CONFIG+NOMBRE.npz` (NOMBRE = el del archivo de ventanas), sus filas en `kl_servido.tsv` con la columna `eval` = NOMBRE y una fila `kl resumen` (KL sobre todas las posiciones). Las máscaras de respuesta van después, en CPU, con `analizar_hc_kl.py --servido NPZ --tokens VENTANAS --ref REF --mascara MASCARA --recortada ref:servido` | `pruebas_q4.py base --a8 --kv-int8 --modelo DATOS/q4-w4r368 --kl --kl-ventanas 16 --kl-eval DATOS/calib.eval.npy DATOS/mezcla/eval_27b.npy DATOS/mezcla/eval_charla.npy --kl-ref DATOS/t/ref_ed.npz DATOS/t/ref_base_27b.npz DATOS/t/ref_base_charla.npz --exigir-limpio --fondo` | *estimado*, sin correr: arranque 2–5 min + ~1,1 s por ventana (48 ventanas, ~1 min) + ~1 min de puntaje en CPU |
| Exactitud de la verificación de DFlash2 (lista y árbol): cada fila verificada, aceptada o rechazada, contra el paso de una fila de su camino. Arranque A (`dflash` con `VLLM_Q4_VERIF_VOLCAR`, `vllm/idiotsavant/verif_volcado_q4.py`): 4 ventanas (prosa y código, con 1 y 2 copias del documento: una pasa las 2.051 posiciones del indexador), 96 tokens greedy cada una, el top-64 de todas las filas de cada paso volcado antes del rejection sampler. Arranque B (`base`, mismas llaves, `--enable-trace-replay`): por hoja de cada paso un pedido con el camino forzado. Filas `ventanas`, `volcado ventana N` (pasos, filas por paso, los dos rangos), `eco referencia ventana N`, `decode uno por vez`, `verif ventana N` y `verif resumen` (aceptadas y rechazadas aparte; ok con KL media ≤ 1e-3, máx ≤ 0,05 y top-1 igual en ≥ 99,5 %, tolerancia propuesta sin medir). Por fila en `datos/t/verif/verif_CONFIG.npz`. Prueba CPU de punta a punta con el modelo chico: `tests/idiotsavant/test_verif_exacta_q4_cpu.py`. Los pasos volcados se reparten por pedido, no por la hora: con el planificador asíncrono el último paso de una ventana puede escribirse después de que su respuesta volvió (el «la raiz (pos 1393) no es el ultimo aceptado» del 08-12); el paso cuya raíz cae después del último token devuelto se cuenta `de sobra` y no se puntúa. El `.npz` se guarda tras cada ventana, con la fila dentro del paso, el paso, el avance desde el paso volcado anterior, los pasos sin borradores en el medio (no se vuelcan) y los top de las dos partes; al final, filas `verif por fila J`, `verif fila 0 tras avance A`, `verif fila 0 tras pasos sin borradores` y `verif ventana N por cuarto` (estado mal retrocedido: crece con la ventana y depende de lo aceptado antes; pieza que con T filas calcula distinto: depende de la fila). La vara (`--vara D`, la configuración suma `+varaD`): cada pedido de referencia se repite con los últimos D tokens de la historia por decode de una fila en vez de por prefill, y la KL entre las dos referencias de una fila (filas `eco vara`, `vara ventana N`, `vara resumen`, `vara por fila J`; columnas `kl_vara`, `top1_vara`) dice cuánto difiere una fila de sí misma por otro camino. Con `--vara` el veredicto es relativo (fila `verif contra vara`, DECISIONES 48): ok si en las filas aceptadas la KL media no pasa 2 veces la de la vara en esas mismas filas y el top-1 no queda más de 3 puntos por debajo; las filas absolutas salen `AVISO`. Sin `--vara` vale la tolerancia absoluta (KL media ≤ 1e-3, max ≤ 0,05, top-1 ≥ 99,5 %), con la fila `verif tolerancia AVISO … sin calibrar`: con la candidata W4A8 no la cumple ni una fila contra sí misma (duplica los pedidos de B: *estimado* +2–4 min). `--vara 8,2048` toma varias D (un pedido más por D; el veredicto usa la primera; filas `eco vara D=… ventana N` y `vara ventana N (una fila con D …)`, columnas `kl_vara_D`). **Vara por largo** (`--solo-vara --largos L,… --filas N --vara D,…`; la configuración suma `+varaD-…+soloN+largosL-…`): sin el arranque A; la herramienta pasa a modo `base` antes de armar la candidata (`candidata_para("base")`: las opciones solo de dflash, como `--meta-sin-espera`, ni se exportan ni se esperan; la configuración empieza `base+`; `--tap-hc` y `--borrador` se dejan, fila `solo vara`) y revisa la receta en el arranque B (como `pruebas_q4.py base --candidata`); por largo, una ventana de exactamente L tokens (el documento repetido y cortado por ids, la plantilla y el pedido de prosa enteros; L + N < 131.072), N tokens greedy y un pedido de referencia (prefill hasta L, las N filas por decode de una fila); por cada D, el mismo pedido con los últimos D tokens del prompt también por decode. Filas `plan vara` (tokens de prefill y pasos de decode, minutos *estimados* a 5.000 tok/s y 100 pasos/s), `eco largo L ok 1+D/…`, `vara largo L (D=…): N filas, KL media … mediana … max …, top-1 …` y `decode uno por vez` (pasos de 1 token ≥ los forzados; los prefills van en trozos de 2.048). Con D chica se ve si la diferencia local crece con la profundidad; con D = 2048, la acumulación de 2.048 pasos de decode contra el mismo tramo por prefill. `.npz` con `kl_D_largoL`, `top1_D_largoL`. Comando: `verif_exacta_q4.py dflash --candidata --tap-hc attn_in_next --solo-vara --largos 2000,10000,30000,60000,120000 --filas 16 --vara 8,2048 --exigir-limpio --fondo`; *estimado* ~15 min, sin correr (arranque ~5 min más lo de la fila `plan vara`). Las mismas filas sobre un `.npz` ya hecho, en CPU: `lanzar_q4.py herramienta verif_analisis --fondo -- datos/t/verif/verif_CONFIG.npz` (segundos) | `verif_exacta_q4.py dflash [llaves] --fondo` | *estimado* 12–15 min, sin correr: dos arranques (~5 min cada uno), la generación con volcado (~1 min) y ~160 pedidos de referencia con caché de prefijos (~2–4 min) |
| Reentrenar DFlash2 (DECISIONES filas 29 y 49). **Captura** (`captura_dflash2_q4.py`, `dflash2_datos.py`, `dflash2_textos.py`; gancho `vllm/idiotsavant/captura_taps_q4.py`, prendido solo con `VLLM_Q4_CAPTURA_TAPS=DIR`): todo del camino que se sirve: el modelo **sin** DFlash2 (`base`, con las llaves pedidas) GENERA cada respuesta por decode (por defecto, DECISIONES 67, con el muestreo real de opencode: cada pedido con su perfil de `perfiles_q4.PERFILES_OPENCODE` —el grabado en su pedido de opencode si coincide; si no, el reparto declarado mitad `coder` y mitad `primary` por hash del id—, semilla fija por pedido, `perfil` en la meta de la muestra y fila `sampling` con la cuenta por perfil y origen al planear y al capturar; `--muestreo-captura ficha` vuelve al anterior: ficha de Qwen con semilla por secuencia, opencode con `--temperatura-agente` 0,35; el `plan.jsonl` anterior a la fila 67 no trae el muestreo grabado: volver a planear) con `logprobs` 16, y `ModelRunner.sample` (runner V2, fuera de los grafos) escribe, desde el rango 0 y solo con `DIR/armado` presente, los taps `attn_in_next` de las capas 20/24/28/32/36 (los `target_layer_ids` + 1 del borrador) del prefill del prompt y de cada paso de decode con posición ≥ la armada; los objetivos son el top-16 crudo de cada paso. Sin segundo pase por prefill: en la candidata prefill y decode difieren (KL media 2,9e-2 fila a fila). Fuentes: los prompts de las sesiones de opencode grabadas (la respuesta se regenera; `datos/t/opencode/*/sesiones/*/pedidos.jsonl`, sin repetidos; apartadas `fix_bug`, `rename_refactor`, `web_newsletter`, `two_files_summary`), las 100 tareas de `pensar` (generadas con la ficha, `high`; 15 % apartadas por id) y los textos en inglés y español de `dflash2_textos.py` (ninguno de la batería servida). Por muestra `datos/t/dflash2_captura/m_*.safetensors`: taps bf16, tokens, top-16 del target, máscara de pérdida y la meta (grupo, tarea, apartada, inicio, prompt, fin); se guardan la respuesta y hasta min(2048, max(256, respuesta)) tokens de contexto: 20.585 B por posición. Filas `opencode`, `largo`, una por grupo y `disco ok\|MAL` (planear); `receta`, `captura capas`, `muestra i/N ok …` (eco de los ids y posiciones sin huecos), `disco` y `captura ok` (capturar); corta con menos de `--min-libre` 60 GB o más de `--tope-gb` 40. **Entrenamiento** (`entrenar_dflash2_q4.py`, con candado): LoRA 64/128 en q/k/v/o/gate/up/down (`--lora-fc` también fc), pérdida 0,9 TV + 0,1 CE contra el top-16 renormalizado, AUF, AdamW 1e-4, lote 32 anclas, lm_head int8rg servido (a8 al evaluar) y embedding de la candidata; anclas desde el primer token generado. Filas `datos`, `cargado`, `eval … GRUPO` (AL greedy del camino del selector y del unario, AL esperado con muestreo sobre el top-16 del target —`crudo` T 1, `ficha` T 1 y top_p 0,95, `agente` T 0,35 y top_p 0,95, `coder` y `primary` con T, top_p y min_p de `perfiles_q4` (sin las penalizaciones)—, aceptación por posición; antes, cada `--eval-cada` y al final), `paso`, `punto` (`punto.pt`, `--retomar`) y `modelo ok\|MAL` (fusionado, recargado con `cargar_borrador` y evaluado de nuevo). Salida solo en `datos/t/q4-dflash2-v2-*` (nunca `datos/q4-dflash2`), con `config.json` (`tap_hc` attn_in_next) y `entrenamiento.json`. `--solo-evaluar --borrador DIR`: el mismo eval sobre lo apartado para comparar borradores. Filas `reparto` (tokens con pérdida del entrenamiento por grupo y lo no-agente: todo menos el grupo `agente`) y, con `--repetir GRUPO=N[,…]` (prefijo más largo, como `--peso`; sobremuestrea las anclas: 2,5 = dos pasadas enteras y la mitad de las anclas una vez más por época, cada pasada barajada con la semilla fija; 0 deja el grupo afuera), `repetir` con las anclas por época de cada grupo; `--solo-datos` saca solo esas filas, sin cargar el borrador. **Servido**: `--borrador DIR` en `pruebas_q4.py`/`perfil_q4.py`/`verif_exacta_q4.py` (solo `dflash`, y solo esas tres la ofrecen; con `--tap-hc` arma `datos/t/<nombre>-<tap>`; la configuración suma `+borr_NOMBRE`). Fila `velocidad agente` de `pruebas_q4.py dflash` (punto 7 de su cabecera): 3 pedidos de agente apartados del plan de la captura (`--plan-agente`, por defecto `datos/t/dflash2_captura/plan.jsonl`; el de prompt más corto, el del medio y el más largo), con los ids que opencode mandó por `/chat/completions` (plantilla oficial y herramientas adentro), greedy y 600 tokens: filas `agente ok|MAL K` (tok/paso, aceptación por posición, tg) y `agente promedio`, columnas `tpp_agente`, `tg_agente`, `acep_agente`, `tpp_agente_1..3`; sin el plan, `agente salteada: motivo`. Prueba CPU (gancho con tensores armados y en el modelo chico contra los taps EAGLE3, captura de una generación por decode con un servidor falso, armado de muestras, un borrador diminuto que entrena y se recarga, `--repetir` y `reparto`, la fila `velocidad agente` con un servidor falso, `--borrador`): `test_dflash2_entrenar_cpu.py`, tanda `dflash2_entrenar` | `lanzar_q4.py herramienta captura_dflash2 --fondo -- planear` · `captura_dflash2_q4.py capturar --candidata --exigir-limpio --fondo` (piloto: `--max-secuencias 18 --plan DATOS/t/dflash2_captura/plan.jsonl --salida DATOS/t/dflash2_piloto`: repartidas entre agente, pensar y textos con una apartada de cada uno; filas por muestra con tok/s de generación, tasa del token muestreado en el top-16 guardado y su argmax —MAL bajo `--min-en-top` 0,95: objetivos corridos—, archivos de paso, MB y B/pos; fila `logprobs` con `raw_logprobs`) · `lanzar_q4.py herramienta entrenar_dflash2 --tope 36000 --fondo -- --salida DATOS/t/q4-dflash2-v2-NOMBRE` · `lanzar_q4.py herramienta entrenar_dflash2 --tope 3600 --fondo -- --solo-evaluar --borrador DIR` · `pruebas_q4.py dflash --candidata --tap-hc attn_in_next --muestreo ficha --borrador DATOS/t/q4-dflash2-v2-NOMBRE --exigir-limpio --fondo` · `lanzar_q4.py pruebas --tanda dflash2_entrenar --cpu --fondo` | *estimado*, sin correr: planear < 1 min; capturar arranque ~5 min + generar por decode todo lo capturado (~1 M tokens a ~168 tok/s ≈ 100 min, más la escritura por paso) + los prefills; entrenar ~1–3 h por época; CPU ~1–2 min |
| Conjunto de tareas de `pensar_q4.py` (CPU, sin placa ni candado): fila `caja` (la sonda de aislamiento: no escribe fuera, sin red, `~/.ssh`, `~/.config`, `~/.claude` y `datos/` tapados, un programa de 3 GiB muere con tope 256M), fuentes (HumanEval+ de `~/.cache/evalplus`, LiveCodeBench lite `test6.jsonl` de la caché de HF, BFCL de gorilla en el commit fijo `6ea57973c7`, ~1,1 MB bajados una vez a `datos/t/pensar/fuentes/bfcl` con su sha256) y una fila por grupo: 30 `funcion` (HumanEval+, pruebas base), 15 `arreglo` (bug inyectado en la canónica que rompe sus pruebas), 10 `lcb` (las más recientes medias/difíciles de stdin con al menos 3 casos, la fila dice cuáles salteó; públicas + hasta 15 privadas, desempaquetadas dentro de la caja; sin solución de referencia: fila AVISO y se comprueba que un programa vacío falla), 15 `agente` y 10 `espanol` (`pensar_tareas.py`, herramientas de un agente de código; llamada y argumentos clave, o plan JSON), 20 `bfcl` (8 simple, 6 multiple, 6 parallel_multiple, semilla fija). Cada corrección se comprueba con su respuesta buena (la canónica, la llamada esperada) y con una vacía; MAL corta. Deja `datos/t/pensar/tareas.jsonl` y `tareas.json` (huella, conteo, sha256 de BFCL) | `pensar_q4.py preparar --fondo` | *estimado* 1–3 min, sin correr (≈60 corridas en la caja de ~0,3 s y la bajada de BFCL) |
| Cuánto piensa y cuánto acierta según `reasoning_effort` (`pensar_q4.py`, `pensar_caja.py`, `pensar_tareas.py`): las 100 tareas de `preparar`, por nivel de la plantilla (`off` prellena `<think></think>`; `low`, `high`, `xhigh` con "Reasoning effort is set to X." y `<think>` abierto; sin `reasoning_effort` la plantilla usa `high`; `--niveles` acepta también `medium` y `max`, que la plantilla rechaza: la fila `prompts` dice la rama de cada nivel pedido, da MAL si alguno se rechaza o si dos niveles dan el mismo prompt, y no se mide), de a un pedido, mismo `--max-tokens` (16384) y tope por tarea. Muestreo con `--muestreo`: `greedy` (por defecto, temperatura 0), `modelo` (temperature, top_k y top_p leídos del `generation_config.json` del modelo servido; corta si falta alguno o `do_sample` no es true) o `ficha` (la de Qwen: con pensamiento 1.0/0.95/20/min_p 0/presence 0/repetition 1.0; `off` 0.7/0.80/20/min_p 0/presence 1.5/repetition 1.0); `--semilla` (fija por defecto, va como `seed` en cada pedido), `--repetition-penalty` y `--presence-penalty` pisan los del modo. Fila `muestreo` con lo enviado por nivel y `preserve_thinking` (True, como el defecto de la plantilla; la fila cuenta las tareas con turnos previos del asistente, hoy 0). Cada cortada se clasifica (`pensar_cortadas.py`): `loop literal` si en el último tercio del pensamiento (de la respuesta en `off`) un tramo de ≥ 200 caracteres aparece idéntico ≥ 3 veces sin solaparse, si no `largo sin repetir`; filas `cortadas NIVEL` y `cortadas NIVEL/GRUPO`, columna `cortadas_loop` en el tsv. Sobre una corrida ya hecha: `lanzar_q4.py herramienta pensar_cortadas --fondo -- datos/t/pensar/CONFIG` (lee `resultados.jsonl` y los adjuntos, deja `cortadas.jsonl`). Forma de las llamadas (`pensar_forma.py`, en `medir` por nivel y sobre una corrida hecha con `lanzar_q4.py herramienta pensar_forma --fondo -- datos/t/pensar/CONFIG [--sin-servidor]`): filas `rota para el cliente NIVEL ok\|MAL` (según lo que entrega el analizador `qwen4` de vLLM main tras su conversión de tipos: no saca una llamada del texto, función no ofrecida, requerido que falta, parámetro inventado, tipo distinto del esquema, o `<tool_call>` en el pensamiento; MAL) y `no es JSON estricto NIVEL` (lo que el formato estricto y el detector oficial `qwen4_detector.py` no aceptan: `True`, comillas simples, bloque sin la forma exacta, texto después de la última llamada; AVISO, no MAL), una fila por motivo; `eleccion NIVEL/GRUPO` con `ok`, `otra primera llamada razonable` (la esperada después en la misma respuesta, o la primera solo explora) y `fallo` aparte, con el detalle real (`argumento X = V, esperado ...`); `loops NIVEL` (respuesta con loop literal, llamadas idénticas repetidas). Deja `forma.jsonl`. El camino del cliente real (`--via chat`, `pensar_chat.py`): solo las tareas con herramientas (agente, espanol, bfcl, 45), servidor con `--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`, sin `--chat-template` (desde 351446e89b el chat va por el render nativo: `tokenizer_mode` qwen4 elegido por la arquitectura, `vllm/config/model.py:702-706`, y `Qwen4Renderer` codifica con `encoding_qwen4`; una plantilla Jinja, del servidor o del pedido, da error: `vllm/renderers/qwen4.py:102-106`), pedidos `messages` + `tools` + `chat_template_kwargs` (`reasoning_effort`, `preserve_thinking`) sin stream y con stream (deltas reensamblados); se juzga lo devuelto: `tool_calls` con id y `arguments` JSON que valida contra el esquema, `content` sin `<tool_call>`/`<function=`/`<parameter=`/`<think>`, `reasoning_content` sin llamadas, `finish_reason` `tool_calls`. Filas `herramientas por chat NIVEL ok\|MAL`, `herramientas por chat stream NIVEL`, una por rota, elección por grupo y `chat = stream NIVEL`; resultados en `CONFIG/resultados_chat.jsonl` y `adjuntos/chat|stream/NIVEL/ID.json`. Probado en CPU solo con respuestas armadas (`test_pensar_q4.py`), sin el modelo chico. Pensamiento y respuesta se separan por el id de `</think>`; la respuesta se corrige en la caja (proceso aparte con `systemd-run --scope` MemoryMax 1G sin swap y TasksMax 64, `bwrap` con todo de solo lectura salvo una carpeta nueva por tarea, sin red, tope de tiempo; ese tiempo no cuenta en los s/tarea). Filas `tareas` (huella contra el manifiesto), `caja`, `prompts` (MAL si un nivel no lleva su instrucción), `nivel X` (acierto sobre las no cortadas, cortadas aparte; pensamiento media/mediana/p90; respuesta; total; s/tarea; tok/s; vueltas wait/but/alternatively/hmm/actually/espera/sin embargo), `X/grupo` y `apareado A-B` (gana/pierde/empata en las tareas sin cortar en los dos, diferencia de acierto con IC 95 % normal). Por tarea en `datos/t/pensar/CONFIG/resultados.jsonl`, respuestas completas en `adjuntos/NIVEL/`, una fila por nivel en `datos/t/pensar/pensar.tsv`. Prueba CPU con servidor simulado: `tests/idiotsavant/test_pensar_q4.py` | `pensar_q4.py medir base --candidata [--niveles off,low,high] [--muestreo greedy\|modelo\|ficha\|opencode] [--semilla N] [--presence-penalty X] [--via chat] --fondo` (`xhigh` aparte: `--niveles xhigh`) · `lanzar_q4.py herramienta pensar_cortadas --fondo -- datos/t/pensar/CONFIG` | *estimado*, sin correr: arranque ~5 min + por nivel 100 tareas de a una; `off`/`low` ~5–10 min, `high` ~15–30 min, `xhigh` más (depende del largo del pensamiento; tope 30 min por tarea) |
| Chat con tools del Qwen4 en el fork: los analizadores `qwen4` de llamadas y de razonamiento copiados de vLLM main 3d9b063e66 (`vllm/parser/qwen4.py`, `vllm/tool_parsers/qwen4_engine_tool_parser.py`, `vllm/reasoning/qwen4_engine_reasoning_parser.py`) con sus 3 pruebas de upstream (10 casos, `tests/parser/engine/test_qwen4_upstream.py` por `test_qwen4_upstream_parser.py`); la plantilla oficial byte a byte (`test_plantilla_oficial_q4.py`, DECISIONES 42); los ids del camino de chat (`ChatCompletionRequest` → `build_chat_params` → `HfRenderer.render_messages` con el ModelConfig y el tokenizer reales y sin ninguna Jinja: render nativo `vllm/renderers/qwen4.py`, modo de tokenizer `qwen4` por la arquitectura) iguales a `apply_chat_template` oficial en 5 conversaciones × 6 combinaciones de nivel × preserve_thinking, y medium/max con ValueError que nombra los valores válidos (`test_chat_ids_q4.py`); `test_pensar_q4.py` y la huella del 27B (registros compartidos en `FUERA_DE_LA_TRAZA`). Servir como para un agente: `AGENTE=1 servir_q4.sh`, `pruebas_q4.py MODO --agente` o `pensar_q4.py medir --via chat` (apagado por defecto) | `lanzar_q4.py pruebas --tanda chat_q4 --cpu --fondo` | *estimado*: 1–2 min |
| El cliente real del dueño, **opencode**, contra el Qwen4 servido: tool calling de punta a punta y, más adelante, sesiones para entrenar DFlash2 (`opencode_q4.py`, `opencode_red.py`, `opencode_juez.py`, `opencode_tareas.py`). `config` lee `~/.config/opencode/opencode.jsonc` (solo lectura; el dueño la editó el 08-12 con lo de la variante que no depende del modelo —respaldo `opencode.jsonc.antes-2026-12-08` al lado— y la prueba `test_owner_config_as_edited_accepted_and_runs` comprueba sobre una COPIA que opencode la acepta, que la derivada `dueño` corre build → mini coder → explorador contra el servidor falso, con filas `dueño tokens primer pedido` antes/ahora, y que `--variante q4` la da por ya aplicada) y escribe una derivada en `datos/t/opencode/NOMBRE/opencode.jsonc` (modo 600, fuera de git): mismos agentes, prompts y permisos; todos los proveedores a `http://127.0.0.1:PUERTO/v1` con el modelo servido (`--servido`, `q4`) y una clave ficticia; `reasoning_effort` mapeado (medium → high, max → xhigh, low/high/xhigh igual, `enable_thinking` false → off; filas `mapeo` por proveedor); muestreo del dueño o `--muestreo ficha`; `--temperatura X` pisa solo `temperature` en los perfiles con pensamiento (decisión del dueño del 07-12: 1.0; lo demás queda; filas `muestreo` por perfil; la carpeta de la corrida suma `+tX`); se quitan `kv_transfer_params`, `priority`, `thinking_budget_message`, plugins y opciones que no son de muestreo (fila `config` con la lista); `--presupuesto si|no` (por defecto `si`): el `thinking_token_budget` del dueño viaja en los perfiles con pensamiento (con `--reasoning-parser qwen4` el servidor ya arma la config de razonamiento; filas `presupuesto` por perfil; con `no` la carpeta suma `+sinpres`); `presence_penalty` de los perfiles con pensamiento: 1,5 por defecto (DECISIONES 51, discusión 123 de Qwen4-35B-A3B en HF: presence 1,5 + presupuesto contra el bucle de narración en sesiones de agente con `preserve_thinking`); `--presencia X` lo pisa (`0` vuelve al de antes); con `--muestreo ficha` queda el de la ficha salvo `--presencia` explícita; los sin pensamiento no se tocan (fila `muestreo` con `presence_penalty X (dueño Y)`; la carpeta suma `+ppX`, también con el defecto). Para cambiar solo eso contra una corrida hecha, `--origen` puede ser la `opencode.jsonc` derivada de esa corrida: volver a derivar una derivada da la misma config (la clave ficticia no cuenta como secreto; `test_presence_default_1_5_only_thinking_and_rederive_is_stable`); `--variante dueño|q4` (por defecto `dueño`; la carpeta suma `+vq4`): `q4` reescribe la derivada con `opencode_variante.py` — reemplazos de texto exactos en los prompts (nombres reales de opencode 2.4.2: `subagent`/`agent`/`shell`/`path`; builder: segundo plano y `<background-result>`, regla de tamaño, encargos acotados y estado inicial de la suite; Makefile/venv solo si existen; fallas previas no son del subagente, sin `git stash`/`checkout`/reset; mini coder: profundidad solo en interfaz/visual) y estructura (`explore` y `general` con `disable`, `agi_mini_coder` con permiso `subagent` solo para `agi_explore` y `experimental.subagent_depth` 2 —opencode 2.4.2 corta el anidado en 1—, subagentes sin Code Mode (`execute`, `automation_*`, `opencode_*`), `question`, `webfetch` ni `websearch`, y el builder sin Code Mode; `opencode_worktree_remove` queda porque su permiso es `edit`); un texto que no aparece en la config del dueño da fila `variante` MAL y no escribe, y uno cuyo texto nuevo ya está cuenta como ya aplicado (en la fila); fila `variante` con los puntos por agente y `variante.diff` (prompt y resto, dueño contra q4, por agente) al lado de la derivada; si un secreto o anfitrión del dueño quedara en la salida, corta sin escribir. `--pensamiento-historial si|no` (por defecto `si`): a los modelos con pensamiento les pone `interleaved: {"field": "reasoning"}` para que opencode reenvíe el pensamiento de los turnos previos (el servidor lo manda en `delta.reasoning` y el camino de chat lo lee de `reasoning`/`reasoning_content` del mensaje del asistente); `--paquete openai-compatible|dueño` (por defecto `openai-compatible`: con `@openrouter/ai-sdk-provider` opencode 2.4.2 no reenvía el pensamiento; tanda `opencode` del 07-12) cambia el `npm` de los proveedores solo en la derivada (fila `config hist`). `correr` (con candado): levanta `servir_q4.sh` con `--enable-auto-tool-choice --tool-call-parser P --reasoning-parser R` (`--parser qwen4\|qwen3_xml\|qwen3_coder`, `--reasoning-parser qwen4\|qwen3`; fila `analizadores`: MAL y no levanta si el árbol no los tiene) o usa el que está (`--ya-arriba`); por tarea (24: 19 en inglés, 5 en español; repos `toyshop` en Python y `tiendita` en HTML + CSS + JS con `node --test`, los dos en verde; el bug de `slugify` se siembra solo en `fix_bug`, `es_arreglo` y `failing_test_name`; 4 de aplicación web: página nueva de 3 archivos, componente, cambio en 4 archivos y explorar y cambiar) una sesión `opencode run --standalone --format json --agent A --auto` con repo de juguete, config y carpetas XDG propias, en la caja de `pensar_caja.armar` (bwrap, `--clearenv`, sin red: llega al servidor solo por un socket unix montado, con un relevo adentro y el Grabador afuera que deja pedidos y respuestas; tapados `~/.config`, `~/.claude`, `~/.ssh`, `~/.local/share/opencode`, `~/.local/state/opencode`, `~/.cache/opencode` y `datos`). Filas `opencode` (versión), `config`, `mapeo`, `servido`, `caja red` (la sonda: llega por el relevo, sin otra red, no ve lo del dueño, entorno limpio), una `sesion ID` por tarea y `sesiones`, `llamadas` (las de subagentes aparte: opencode no las emite en el `events.jsonl` de la sesión principal), `rotas` (argumentos no JSON, fuera del esquema, herramienta inexistente, `retry`/`error` de opencode, del lado del cliente y del servidor: **MAL con una sola**), `loops` (misma llamada ≥ 3 seguidas, `doom_loop`, texto repetido), `fugas` (`<think>`/`</think>` en el contenido; una llamada que quedó en el contenido es `rotas cliente/sin_analizar`, una por llamada), `historial pensamiento` (cuántos mensajes del asistente del historial traen el pensamiento y en qué campo), `aperturas` (respuestas con llamadas que abrieron con el token de control `<tool_call>` o con texto) y una `marca` por llamada sin analizar (token de control o texto, con sus ids: el Grabador agrega `return_token_ids` a cada pedido, guarda los ids y se los devuelve en null a opencode), `tope` (tiempo y `finish_reason` length), `tokens`, `tiempo`, `delegaciones` (pedidas por agente, sesiones hijas que corrieron y rechazadas aparte con el motivo de opencode: MAL con una), `lotes` (respuestas con 2+ subagentes), `pedidos por subagente` (mediana/máx por sesión hija), `pensamiento tokens` (principal y subagentes: mediana, p90, máx por respuesta), `fuera de alcance` (un subagente que escribe un archivo que su encargo no nombra, `git stash|checkout|reset|restore|clean`; MAL sin cortar), `infra no pedida` (Makefile o venv creados sin que la tarea lo pida; MAL sin cortar), `tokens de prompt del primer pedido por agente` y `presupuesto pensamiento` (tokens de razonamiento por respuesta contra el `thinking_token_budget` del pedido: MAL si alguna se pasa por más de 8; cuántas llegaron al tope y de esas cuántas siguieron con una llamada bien analizada); un 400 del servidor es `rotas servidor/http` con el texto del error. `juzgar` saca también estas filas sobre corridas viejas. Por sesión en `datos/t/opencode/NOMBRE/sesiones/ID/`: `events.jsonl`, `pedidos.jsonl`, `stderr.log`, `veredicto.json`, `repo/`. Prueba CPU (config de juguete, juez, comandos, caja, cada tarea contra su solución y opencode de punta a punta contra un servidor falso): `test_opencode_q4.py`, tanda `opencode` | `opencode_q4.py correr base --candidata [--parser qwen4] [--reasoning-parser qwen4] [--agente build] [--muestreo dueño\|ficha] [--tareas ID,ID] [--variante dueño\|q4] [--presupuesto si\|no] [--presencia X] [--origen DERIVADA] [--ya-arriba] --fondo` · `lanzar_q4.py herramienta opencode --fondo -- config NOMBRE [--muestreo ficha] [--variante q4] [--presupuesto no]` · `lanzar_q4.py herramienta opencode --fondo -- juzgar datos/t/opencode/NOMBRE` · `lanzar_q4.py pruebas --tanda opencode --cpu --fondo` | *estimado*, sin correr contra el modelo: arranque ~5 min + 24 sesiones de 0,5–5 min (tope `--tope-sesion` 15 min cada una); CPU ~1–2 min |
| **Fábrica de trayectorias** para el LoRA (`fabrica_tareas_q4.py`, `fabrica_correr_q4.py`, `fabrica_juez_q4.py`, `fabrica_exportar_q4.py`; fila 69 de DECISIONES): tareas decididas por pruebas, intentos de opencode en su caja contra el Qwen4 local (con imagen: la raíz exportada una vez como `/` de una caja anidada, sin red ni demonio de contenedores durante el intento), juez sin red con tope (resuelta = todas las FAIL_TO_PASS y PASS_TO_PASS; parche vacío o que toca pruebas no resuelve; validación previa: el bug falla, el control pasa dos veces), y exportación a JSONL de ajuste (una trayectoria por agente, pesos 0, guía privada borrada, ventanas, manifiesto). Filas `fila fabrica ...`. En CPU: tareas de juguete validadas en caja, veredictos del juez (pasa, no pasa, vacío, toca pruebas, inestable), raíz armada con el `/usr` de la máquina en lugar de una imagen (juez con `go test` y opencode real en la caja anidada), intentos reales de opencode contra un servidor falso, subagente enlazado, ventanas, determinismo y codificación con `ajuste_datos_q4.py` (de `wt/ajuste` si está; si no, se salta) | `lanzar_q4.py pruebas --tanda fabrica --cpu --fondo` · `lanzar_q4.py herramienta fabrica_tareas --fondo -- juguete --salida datos/t/fabrica/juguete/tareas.json` · `lanzar_q4.py herramienta fabrica_juez --fondo -- validar TAREAS` · `fabrica_correr_q4.py correr base --tareas TAREAS --nombre NOMBRE [--intentos 4] --juzgar --fondo` (toma la placa: levanta el servidor) · `lanzar_q4.py herramienta fabrica_exportar --fondo -- datos/t/fabrica/NOMBRE` · `lanzar_q4.py herramienta fabrica_imagen --fondo -- exportar-imagen IMAGEN` (necesita la imagen ya bajada) | CPU *estimado* 3–6 min (16 validaciones en caja y 5 intentos de opencode); con el modelo, sin correr |
| **Reescritura con plan (RSR)** sobre la fábrica (`fabrica_rsr_q4.py`, arneses `reintento` y `guiado` de `fabrica_correr_q4.py`, prompts `fabrica_rsr/plan_v1.md` y `revisor_v1.md`; fila 70 de DECISIONES): el arnés `reintento` sigue la misma sesión de opencode (`opencode run --session ID`) con un mensaje fijo mientras el juez no la dé por resuelta (topes de rondas y de tiempo); etapas reanudables `descubrir` (con la fila de medición del arnés: resueltas con normal / reintento / ambos) → `planificar` (k planes por tarea, llamada directa al servidor) → `revisar` (controles deterministas y el modelo como revisor con parseo estricto) → `reejecutar` (m intentos guiados por plan aceptado, juzgados) → `exportar` (sin la guía; descarta las que citan el plan). Filas `fila fabrica rsr ...` e `intento ... reintento`. En CPU (tanda `fabrica`, servidor falso): reintento que resuelve en la ronda 2 y otro que agota los topes, sin nombres ni salida de pruebas ocultas en los pedidos; planes con fuga rechazados por los controles y por el revisor; reejecución guiada sin el plan en la exportación; reanudación tras un corte; medición; estimación | `lanzar_q4.py pruebas --tanda fabrica --cpu --fondo` · `fabrica_correr_q4.py correr base --tareas TAREAS --nombre N --arnes reintento --tope-rondas 3 --fondo` (toma la placa) · `lanzar_q4.py herramienta fabrica_rsr --fondo -- descubrir NOMBRE --corridas datos/t/fabrica/N1 datos/t/fabrica/N2` · `fabrica_rsr_q4.py planificar NOMBRE -k 4 --fondo` (también `revisar`, `reejecutar -m 4`, o `todo`; toman la placa) · `lanzar_q4.py herramienta fabrica_rsr --fondo -- exportar NOMBRE` · `lanzar_q4.py herramienta fabrica_rsr --fondo -- estimar --tareas 100 -k 2 -m 2 --rondas 3` | CPU *estimado* +2–4 min sobre la tanda; con el modelo, sin correr (ver `estimar`) |
| **RSI por vueltas** (`rsi_q4.py`, prompts `rsi/operador_v1.md` e `rsi/informe_v1.md`, configuración `rsi/rsi.toml.ejemplo`; fila 71 de DECISIONES; guía para quien lo use: `RSI.md`): medir → descubrir → planificar → reejecutar → exportar → entrenar → cuantizar (`cuantizar_q4.py --reusar-expertos`) → medir el candidato → decidir, sin supervisión; el Qwen4 también opera el proceso (órdenes con barandas) y escribe una opinión por vuelta. En CPU (`--simular`, tanda `rsi`): arranque en frío con el operador, una vuelta adoptada y otra descartada con entrenamiento y fusión reales del chico, corte y reanudación, paradas por disco e imágenes, órdenes prohibidas rechazadas, tope de sesión, limpieza de lo regenerable, solo conexiones locales; la clave del engine (`VLLM_API_KEY` del entorno o del `.env` del engine) la ponen el relevo de opencode y el cliente del RSR solo en la cabecera al servidor: servidor falso que la exige, 401 sin ella, ausente de lo escrito. `--reusar-expertos`: `test_q4_cuantizar.py::test_reusar_expertos_copia_los_w4_y_cuantiza_el_resto` | `lanzar_q4.py pruebas --tanda rsi --cpu --fondo` · `lanzar_q4.py pruebas test_q4_cuantizar.py --cpu --fondo` · ver la sección «RSI sin supervisión» | CPU *estimado* 3–8 min (tres a seis entrenamientos del chico); con el modelo, sin correr |
| lm_head del Qwen4 en bf16 (`--lm-head-bf16`, `VLLM_Q4_LM_HEAD_BF16=1`, `vllm/idiotsavant/lm_head_q4.py`): el Qwen4 arma su lm_head con `ParallelLMHeadQ4Bf16`, que el enganche de PN77/PN139 del cargador (reconoce el lm_head por el nombre de la clase) no toca; `lm_head_int4.py` y `lm_head_fp8_method.py`, compartidos con el 27B, no cambian. Suma `+lm_head_bf16` al nombre de la configuración. En toda corrida de `pruebas_q4.py` con el servidor levantado, la fila `lm_head` dice qué quedó en cada rango, leído del objeto cargado (`[Q4 lm_head]` en el registro: clase, método, dtype del peso, PN139, entrada int8 o no): sin la llave se espera PN139 con entrada int8 (MAL si no, sin cortar); con la llave, bf16 sin PN139 (MAL y corta si no). Simulación: con el lm_head como se sirve hoy (int4a8) la respuesta sube +0,010 / +0,010 / +0,017 contra bf16 (ESTADO.md) | `pruebas_q4.py base --hc-sk --hc-int8 --gemm-juntas --router-sk --ar-moe-i8 --kv-int8 --ple-sk --a8 --lm-head-bf16 --modelo DATOS/q4-w4r368 --kl --kl-ventanas 16 --kl-eval … --kl-ref … --exigir-limpio --fondo` | *estimado*, sin correr: como la corrida `--kl` de tres conjuntos (arranque 2–5 min + ~1 min de prefill + puntaje en CPU) |
| lm_head del Qwen4 en int8 (`--lm-head-int8`, `VLLM_Q4_LM_HEAD_INT8=1`, `vllm/idiotsavant/lm_head_int8_q4.py`; excluye `--lm-head-bf16`): `ParallelLMHeadQ4Int8` (PN139/PN77 no la tocan) carga el bf16 y al cargar lo cambia por `lm_head_int8rg` de `VLLM_Q4_LM_HEAD_INT8_DIR` (por defecto `<modelo>-cabeza`, de `cabeza_q4.py cuantizar`): valida método int8rg, rotación, forma, la huella de la Hessiana contra `hess_lm_head.pt.json` y la del lm_head fuente contra el `lm_head.weight` del checkpoint servido (sha256, ~1 s); si algo falta o no valida, error al cargar. Por placa sus 124.160 filas de vocabulario; entrada SK-42bf (H2048 con signos, int8 por token) y SK-56 (int8 x int8, acumulador s32). Suma `+lm_head_int8`. Filas `lm_head i8` (la línea de carga de cada rango) y `lm_head` (ok solo con int8rg y entrada int8 rotada; MAL y corta si no) | `pruebas_q4.py base --a8 --kv-int8 --hc-int8 --gemm-juntas --ar-moe-i8 --ple-sk --lm-head-int8 --modelo DATOS/q4-w4r368 --exigir-limpio --fondo` (velocidad) · lo mismo con `--kl --kl-ventanas 16 --kl-eval … --kl-ref …` (calidad) | *estimado*, sin correr: como las corridas de `--lm-head-bf16` |
| Proyecciones de la PLE en int8 (`--ple-proy-int8`, `VLLM_Q4_PLE_PROY_INT8=1`, `vllm/idiotsavant/ple_proy_int8_q4.py`; apagada por defecto): al cargar, `key_proj` y `value_proj` de la capa PLE se juntan en [10.240, 2.048], W·R int8 por fila con la escala global de la tabla FP8 doblada en s (cache en `VLLM_CACHE_ROOT/idiotsavant/ple_proy_int8`, por huella de los pesos, la escala y la VERSION), y se libera el bf16; en el forward la búsqueda FP8 sin escalar pasa a bf16 (exacto) y va por SK-42bf + SK-56 (todas las filas: decode, prefill y verificación). Fila `llave PLE proy int8` por rango (línea `[Q4 PLE proy int8]` con la tabla FP8). En CPU: `test_ple_proy_int8_q4_cpu.py` (cache, `al_cargar` con la forma real, `proyectar` con SK-42bf y SK-56 emulados contra el camino bf16 de hoy: error relativo 0,012; búsqueda de otro tipo y forma mala son error; llave apagada por defecto). El modelo chico con la llave corta al cargar (la forma no es la del 35B). **Antes de servirla, la corrida del simulador de la fila de `--ple-proy-variantes`** | `lanzar_q4.py pruebas test_ple_proy_int8_q4_cpu.py --cpu --fondo` · `pruebas_q4.py base --a8 --kv-int8 --hc-int8 --gemm-juntas --ar-moe-i8 --ple-sk --lm-head-bf16 --ple-proy-int8 --modelo DATOS/q4-w4r368 --fondo` | CPU ~10 s; servido: arranque hasta 5 min + batería (como `pruebas_q4.py`), sin correr |
| Si la extensión `marlin_s16` (PN130: Marlin W4A8 con escalas int16 con signo) cargó: en toda corrida de `pruebas_q4.py` con el servidor levantado, la fila `marlin_s16` con `cargada si/no` por rango (`[Q4 marlin_s16]`, que escribe el Qwen4 después de cargar: el `.so cargada` de PN130 va por un logger sin salida a INFO) y `falta=N` (avisos `[PN130] falta la extension compilada`); ok con los dos rangos en `si` y `falta=0`, MAL sin cortar. Sin la extensión el W4A8 va por el Marlin de vLLM (el aviso dice ~11 % más lento en prefill); hasta el 07-12 ningún arranque la tuvo. Se compila una vez (`build/` está en `.gitignore`; el árbol sigue limpio) | `TORCH_CUDA_ARCH_LIST=8.6 PATH=/usr/local/cuda-12.8/bin:$PATH .venv/bin/python -c "from vllm.idiotsavant import marlin_s16; print(marlin_s16.construir())"` | 32 s la compilación (medido el 07-12); la fila no suma tiempo |
| Capa por capa: base, W4, bf16 y vLLM | `capas_q4.py todo --fondo` | ~10 min si falta todo; salta lo hecho |
| Si vLLM agrega error encima del bf16 de torch, sobre los estados que deja `capas_q4.py todo` (sin `limpiar`): por capa el error relativo del residuo, de la atención y del MoE de vllm y de w4_16 contra w4_32 y la distancia directa vllm↔w4_16, y la primera capa donde vllm se despega; en los logits finales (fp32, CPU) KL(base32‖·) y KL(w4_32‖·) de vllm y de w4_16 y su diferencia pareada con error estándar entre bloques de 256 posiciones, en todas y en la máscara de respuesta | `capas_pares_q4.py` (CPU, sin GPU; con `systemd-run --user --scope -p MemoryMax=16G`) | *estimado* unos minutos de CPU (cuatro lm_head de 2×2048 posiciones) |
| Estudio A8 con activaciones reales (ver `ESTUDIO_A8.md`): recalcula en CPU las capas 3, 4, 19, 20, 37 y 39 desde los residuos de `capas/base32` (valida contra la salida guardada) y mide int8 por token, Hadamard, recorte, SmoothQuant y la KV int8 rotada (logits, P·V, sk44 entero). `extra`: análisis sobre las capturas ya hechas (H por placa, cresta de K y V, escala de V de sk44) | `estudio_a8.py todo --fondo` · `estudio_a8.py extra` | 4 min 26 s (medido el 2026-12-06) · `extra` sin correr, estimado ~2 min |
| Estudio HC int8 (PLAN 4.1, antes de C3): las 81 lecturas de la HC rearmadas en CPU desde `capas/base32` + PLE + `sub_cXX` (valida c(i) contra lo guardado, ~1e-7) y, por variante (bf16 servido, int8 por fila/g128/rotado, int4 g128, A8 con y sin Hadamard, `a` en int16), error de z, de la entrada, cambio de compuertas y de la escritura al residuo. Sin placa. Correr dentro de `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0` y sin `--fondo` (el relanzado de `--fondo` sale del scope), nunca con una batería corriendo | `estudio_hc_int8.py todo` | 1 min con la máquina libre (2026-12-06); ~17 min con una batería al lado |
| Cableado de `VLLM_Q4_HC_INT8` en CPU, con la emulación en lugar de los kernels: cache de la conversión (convierte, relee, rehace con otra huella, archivo roto u otra VERSION), GatedResidual de forma real con y sin inject (1 fila por SK-55 emulado, bit a bit; 3 filas por el camino bf16; los pesos convertidos son los de su lineal), las ranuras de SK-55 por stream, y el modelo chico con la llave (al_cargar corre y no convierte: HC de 128) | `lanzar_q4.py pruebas test_hc_int8_q4_cpu.py --cpu --fondo` | ~10 s |
| Lectura de la HC con pesos int8 (w8fh, SK-53 + SK-54) en la placa: bit a bit contra `sk53_emu.py` (1 a 4 filas, con y sin escritura pendiente, 272 y 256 filas de down), norma igual que SK-40bbf, sin derrame; `test_tiempos`: us por lectura en frio y en tibio contra SK-40bbf + cuBLAS + SK-41bfm y contra SK-52bf + SK-41bfm, cada kernel solo, bytes y GB/s (filas `hc_i8` de `tiempos_q4.py`). SK-55 (la misma lectura de 1 fila en un lanzamiento persistente con barrera de grilla acotada): `test_sk55_bit_a_bit` contra la misma emulación, `test_sk55_recursos_y_coresidencia` (ocupación: los 128 bloques a la vez), `test_sk55_grafo_1e5` (10^5 lanzamientos en grafo, también con otro stream ocupado: sin error de barrera y salida igual), `test_sk55_tope_marca_error` (meta inalcanzable: al tope de espera marca el error y arma los parciales sin barrera, bit a bit; con el error ya marcado va directo por ese camino; mide cuánto tarda en rendirse con el tope servido), `test_op_lectura_i8_en_grafo` (el op del modelo: 1 fila por SK-55 en un grafo, 2 filas por el camino bf16), `test_sk55_tiempos` (frío/tibio con y sin prefetch de up, barrera sola, grilla vacía, cada fase con la barrera, espera sin `__nanosleep`, contra SK-53 + SK-54 y el camino de hoy). La equivalencia de la emulación con el gancho `--hc-lectura w8fh` del simulador va en `test_sim_hc_lectura.py` (CPU). Con el candado y `PATH=/usr/local/cuda/bin:$PATH` (nvcc) | `lanzar_q4.py pruebas test_sk53.py --fondo` · `tiempos_q4.py --solo hc_i8 --fondo` | ~15 s |
| Cableado de `VLLM_Q4_GEMV` (SK-60) en CPU, con la emulación en lugar del kernel: `sk60_emu.py` lee el formato de Marlin W4A8 (`is_a_8bit`) como lo arma vLLM (`marlin_weights`, `marlin_permute_scales`), la emulación es la lineal en float64 a menos del redondeo de salida (medio ulp de bf16 y dos de fp32), `revisar_escalas` (negativas rechazadas, columnas con riesgo int32 en Marlin), `reparto` sin huecos ni solapes, `al_cargar` marca las lineales que se llaman (no las juntadas ni el MTP), `apply_weights` con 1 a 16 filas por SK-60 (bit a bit con la emulación) y con 17 por SK-42bf + Marlin; una lineal que no sirve (escala negativa, relleno) es error de carga; `variante` (m1, m2, q8, q16); sin VLLM_Q4_A8 rechaza. La fila `llave GEMV` y `--gemv` (prende `--a8` y `--router-sk`; base y dflash, no mtpN) en `test_llave_gemv_q4.py` | `lanzar_q4.py pruebas test_gemv_q4_cpu.py test_llave_gemv_q4.py --cpu --fondo` | ~10 s |
| SK-60 en la placa (GEMV W4A8 de 1 a 16 filas, `VLLM_Q4_GEMV`): bit a bit contra `sk60_emu.py` con 1, 2, 3, 5, 8 y 16 filas en 32, 2048, 5248 y 6272 columnas con 2 repartos (2 y 1 bloque por SM) y el espacio de trabajo en cero al terminar; contra SK-42bf + Marlin W4A8 con los mismos pesos (1, 2, 8, 16 filas) a lo sumo 1 ulp de bf16 (imprime cuántos difieren); escalas int16 hasta 32767 bit a bit; en un grafo CUDA repetido (1 y 8 filas), los mismos bits; `test_tiempos`: us por llamada con 16 juegos de pesos (fuera de la L2) contra SK-42bf + Marlin, 1, 2, 4, 8 y 16 filas (fuente `sk60` de `tiempos_q4.py`). Registros y FP sin placa: `ptx_sin_fp.py sk60_gemv_w4a8.cu --estricto`. Con el candado y `PATH=/usr/local/cuda/bin:$PATH` | `lanzar_q4.py pruebas test_sk60.py --fondo` · `tiempos_q4.py --solo sk60 --fondo` | *estimado*, sin correr: ~20 s (la emulación de 6272 columnas en CPU es lo lento) |
| Pruebas de kernel en la placa, por el panel (nunca pytest suelto): `kernel_q4.py` corre UN archivo de `tests/idiotsavant` con el candado de la GPU, solo con `--fondo` (sin él no corre). Filas `codigo`, `candado`, `placas`, las líneas que la prueba imprime con `fila ` adelante y `kernel ARCHIVO ok|MAL N passed, M failed, K skipped` (MAL si falla algo, si no pasa ninguna o si se pasa el tope, 600 s por defecto). Alias de `lanzar_q4.py pruebas` (filas y registros: sección de arriba). En CPU: `test_lanzar_q4.py` | `kernel_q4.py test_skNN.py [-k FILTRO] [--tope S] --exigir-limpio --fondo` | lo de la prueba + ~5 s |
| SK-91 en la placa (el orden por experto del MoE del Qwen4 con más de 16 filas, determinista; el único, DECISIONES fila 41): bit a bit contra `sk91_emu.py` (sorted_ids en [0, npp), expert_ids, npp) con 17, 100, 1000 (bloque 48), 1502 y 2048 filas, ruteo sesgado y concentrado; dos veces lo mismo; en grafo; igual a `moe_align_block_size` ordenado dentro de cada experto (con numpy); `test_tiempos`: us por llamada contra `moe_align_block_size` con 1, 8, 17, 1502 y 2048 filas (`fila sk91 …`). FP sin placa: `ptx_sin_fp.py sk91_orden.cu --estricto` (cero). En CPU: `test_determinismo_q4_cpu.py` (emulación contra la fase 3 de SK-43bf y contra moe_align ordenado; SK-91 único camino: sin llaves de orden, error al cargar sin `--router-sk` o con un MoE que no cabe salvo con `--moe-generico`, fila AVISO, `--candidata` la rechaza, la tanda que pasa lo probado; la guarda `test_qwen4_no_usa_moe_align_block_size`) | `kernel_q4.py test_sk91.py --exigir-limpio --fondo` | *estimado*, sin correr: ~20 s |
| Determinismo del MoE en el modelo servido: con `--router-sk` SK-91 va siempre (sin llave); esperado en la fila `llave MoE` `SK-91 en rangos [0, 1]`, `repite lp ok`; con `--volcado-capas`, `volcado orden ok` y `volcado ok … sin diferencia` (la fila `orden` exige lo mismo salvo con `--moe-generico`) | `pruebas_q4.py base --candidata [--volcado-capas] --exigir-limpio --fondo` | como la batería |
| Huellas por paso del tronco y del borrador (`--diag-huellas`, `VLLM_Q4_DIAG_HUELLAS=1` y la carpeta en `Q4_DIAG_HUELLAS_DIR`, `huellas_q4.py`; DECISIONES 53): CPU, la huella contra la cuenta en enteros de Python en bf16/fp32/int64/int32/int8/bool, que cambie con un bit y con un cambio de lugar, que no dependa de los tramos, anillo con vuelta, volcado y `comparar` (primer paso y punto); en la placa, fila `llave diag huellas ok` con los dos dispositivos y la misma carpeta; después, dos arranques de la misma combinación y `comparar_huellas`: una fila `fila huellas rR iguales` o `distintas: primera diferencia en el paso N, PUNTO …` por rango | CPU: `lanzar_q4.py pruebas tests/idiotsavant/test_huellas_q4_cpu.py --cpu --fondo`; placa: `pruebas_q4.py dflash --candidata --tap-hc attn_in_next --diag-huellas --fondo` (dos veces) y `lanzar_q4.py herramienta comparar_huellas --fondo -- SELLO_A SELLO_B` | CPU segundos; cada corrida ~3 min (la primera compila) |
| Huellas por capa y del estado (`--diag-huellas-capas`, `VLLM_Q4_DIAG_HUELLAS_CAPAS=1`, ventana `Q4_DIAG_HUELLAS_VENTANA=600-700`; DECISIONES 54): CPU, el op `vllm::q4_huella` anota ple/att/moe/qsa_ids de cada capa declarada, una capa no declarada es error, el KV hasta la longitud válida y el relleno del último bloque con las clases de KV de vLLM, forma inesperada es error, la llave entra en la clave de torch.compile y la ventana no; en la placa, fila `llave diag huellas capas ok` (puntos por capa iguales en los dos dispositivos y el estado anotado en la ventana); antes, una corrida de referencia sin la llave con los hashes de prosa/código/función de siempre; después, `comparar_huellas … --todo-el-paso 680-690` | CPU: `lanzar_q4.py pruebas tests/idiotsavant/test_huellas_q4_cpu.py --cpu --fondo`; placa: `pruebas_q4.py dflash --candidata --tap-hc attn_in_next --diag-huellas-capas --fondo` (dos veces) y `lanzar_q4.py herramienta comparar_huellas --fondo -- SELLO_A SELLO_B --todo-el-paso 680-690` | CPU segundos; cada corrida ~3 min más el costo de las huellas (sin medir) |
| SK-95, la selección de la QSA igual a `topk_estable` sin ordenar la fila (DECISIONES 60; `topk_estable_claves`, la de la fila 57, quedó descartada y se sacó). CPU: la emulación `sk95_emu.py` bit a bit contra `topk_estable` con empates en 0.0, -0.0, -inf, basura fuera de largo, largos negativos, 0, < k, = k, > k y más que las columnas, k mayor que las columnas, y NaN dentro del largo. Placa (`test_sk95.py`): bit a bit contra `topk_estable` y la emulación con la forma servida (8 × 32768, k 512) y largos 0, 1, 511, 512, 513, 516, 2732, 8514 y 32768 (con empates y con valores distintos; también mezclados), logits como vista con paso mayor y salida con paso mayor que k; 20 llamadas y un grafo repetido con los mismos bits; sin empates, el mismo conjunto que `persistent_topk`; `test_tiempos`: fila `sk95 largo N: estable X us, persistent Y us, sk95 Z us por llamada` (en un grafo CUDA, 8 filas) para 516, 2732 y 8514 | CPU: `lanzar_q4.py pruebas tests/idiotsavant/test_determinismo_q4_cpu.py --cpu --fondo`; placa: `lanzar_q4.py pruebas tests/idiotsavant/test_sk95.py --fondo`; PTX: `lanzar_q4.py herramienta ptx_kernel --fondo -- sk95_qsa_topk.cu` | *estimado*: segundos (la emulación de 32768 columnas en CPU es lo lento) |
| Suma entre placas de la atención por P2P (`VLLM_Q4_AR_ATT`, `--ar-att`, `placas_q4.py`) en CPU: `ar_int8.py` igual a la base (lo usa el 27B); apagada, el op nuevo no está en ninguna lista de la compilación y el decoder no suma; `al_cargar` arma el P2P al cargar, pone `reduce_results = False` en o_proj/out_proj del tronco (no el MTP) y marca el decoder; sin P2P, sin 2 placas o sin lineal: error de carga; el op: menos de 64 filas bf16 por `ar_q4.all_reduce_exacto`, el resto por PN120 o NCCL; `sumar(lin, y)` como RowParallelLinear (y `sig_q4.o_proj` lo usa); la fila `llave AR att` (P2P listo, las capas del config marcadas y la primera suma exacta en los dos rangos; MAL con `NO SE ARMA` o `P2P desactivado`) | `lanzar_q4.py pruebas test_ar_att_q4_cpu.py --cpu --fondo` | ~5 s |
| `VLLM_Q4_AR_ATT` en las dos placas: SK-24bf exacta (`ar_q4.all_reduce_exacto`) da los mismos bits que NCCL bf16 y que la suma de torch, en 1, 2, 7 y 63 filas de 2048 y 5 de 192, con exponentes muy distintos, ceros y cancelaciones; también grabadas las dos en un grafo CUDA y repetido. Tiempos: la fuente `ar` de `tiempos_q4.py` (SK-24bf exacta contra NCCL en grafo) | `lanzar_q4.py pruebas test_ar_att_q4.py --fondo` · `tiempos_q4.py --solo ar --fondo` | *estimado*, sin correr: ~30 s (dos procesos) |
| Cableado de `VLLM_Q4_QSA_SIG` (SK-61bf, compuerta de la QSA + H2048 + int8 de o_proj) en CPU, con la emulación en lugar del kernel: `sk61bf_emu.compuerta` a lo sumo 1 ulp de bf16 del exacto en float64 (imprime cuántos difieren del redondeo del exacto) y de la cuenta fp32 de torch con gate >= -80 (debajo, error absoluto < 2e-35 |a|); con sig = 1, los bits de SK-42bf; FTZ; `al_cargar` marca las QSA del tronco (no el MTP) y una que no sirve (o_proj no W4A8, por SK-60, otro ancho, sin compuerta) es error de carga; sin VLLM_Q4_A8 rechaza; `Qwen4ExpQSAAttention.forward` apagada igual que siempre, prendida por SK-61bf + Marlin (bit a bit con la emulación) sin llamar a o_proj; la suma entre placas como RowParallelLinear (NCCL o PN120). La fila `llave QSA sig` y `--qsa-sig` (prende `--a8` y `--router-sk`; base y dflash, no mtpN) en `test_llave_qsa_sig_q4.py` | `lanzar_q4.py pruebas test_sig_q4_cpu.py test_llave_qsa_sig_q4.py --cpu --fondo` | ~5 s |
| SK-61bf en la placa (`VLLM_Q4_QSA_SIG`): int8 y escala bit a bit contra `sk61bf_emu.py` con 1, 2, 3, 8 y 300 filas, con vistas (paso mayor que 2048), bordes (gate de -90 a 90, a subnormal, ceros) y en un grafo CUDA; contra el camino de hoy (Inductor `a * sigmoid(g)` + SK-42bf) imprime cuántos int8 difieren (a lo sumo 1 paso); `test_tiempos`: us por llamada en grafo con 16 juegos de entradas, SK-61bf contra Inductor + SK-42bf y SK-42bf solo, 1, 2, 4 y 8 filas (`sk61 T=t ...`). Registros y FP sin placa: `ptx_sin_fp.py sk61bf_sig_had_q8.cu --estricto`. Con el candado y `PATH=/usr/local/cuda/bin:$PATH` | `lanzar_q4.py pruebas test_sk61bf.py --fondo` | ~5 s (07-12) |
| Cableado de `VLLM_Q4_SUMA_SLOTS` (D: SK-24bfs, la suma de los 9 slots del MoE y entre placas en un lanzamiento) en CPU: la emulación `sk24bfs_emu.py` es la cuenta de hoy (moe_sum: suma fp32 en orden desde 0, con -0 y cancelaciones; la suma de placas con un solo redondeo, contra fracciones exactas); `al_cargar` marca las capas MoE con A8 y la suma afuera (y les saca `q4_ar_moe` al decoder), no el MTP, y una que no sirve es error de carga; sin `VLLM_Q4_A8` o `VLLM_Q4_AR_MOE_I8` rechaza; `moe_ar_cuda` con menos de 64 filas por SK-24bfs y con 64 por moe_sum + ar_q4; sin P2P, error. La fila `llave slots` y `--suma-slots` (prende `--a8`, `--router-sk` y `--ar-moe-i8`; base y dflash, no mtpN) en `test_llave_suma_slots_q4.py` | `lanzar_q4.py pruebas test_suma_slots_q4_cpu.py test_llave_suma_slots_q4.py --cpu --fondo` | ~5 s |
| `VLLM_Q4_SUMA_SLOTS` en las dos placas: SK-24bfs da los mismos bits que `ops.moe_sum` + `ar_q4.all_reduce_exacto` (lo de hoy) y que la emulación, con 1, 2, 4, 8 y 63 filas de [9, 2048] (exponentes distintos, -0, ceros, cancelaciones), también los dos caminos grabados en un grafo y repetidos; `test_tiempos`: us por capa en grafo (16 capas), hoy contra SK-24bfs con 1, 2, 4 y 8 filas (`slots T=t ...`). FP sin placa: `ptx_sin_fp.py sk24bfs_ar_slots.cu --estricto -DHILOS=256`. Con el candado | `lanzar_q4.py pruebas test_suma_slots_q4.py --fondo` | ~5 s, dos procesos (07-12) |
| Cableado de `VLLM_Q4_ROUTER_M` (SK-43bfm, el router de 1 a 8 filas) en CPU: apagada, `router_sk` lanza SK-43bf con la grilla de siempre; prendida, de 1 a 8 filas SK-43bfm con (33, 1) y los mismos argumentos, con 9 o más SK-43bf; `al_cargar_m` sin `VLLM_Q4_ROUTER_SK` es error; la fila `llave router M` (carga y primer router en los dos rangos) y `--router-m` (prende `--router-sk`) | `lanzar_q4.py pruebas test_router_m_q4_cpu.py --cpu --fondo` | ~3 s |
| Sin placa, los tres caminos de DECISIONES 52: el protocolo de líneas de SK-24ll (`sk24ll_emu.py`: ida y vuelta, una línea partida o con bandera vieja no se acepta, la bandera vieja de la ranura nunca es la nueva ni 0 al dar la vuelta, la suma es la de SK-24bf en las dos placas), por qué SK-56b da el acumulador de SK-56 (K partida, int32), y las filas `llave ar ll`, `llave sk56b` y `llave meta sin espera` | `lanzar_q4.py pruebas test_rapidas_q4_cpu.py test_meta_sin_espera_q4_cpu.py --cpu --fondo` | ~3 s |
| `VLLM_Q4_AR_LL` en las dos placas: SK-24ll (`ar_ll_q4.suma` y `suma_slots`) bit a bit contra SK-24bf y SK-24bfs y la emulación con 1, 2, 4, 8 y 63 filas, en un grafo alternando las dos entradas; 64 sumas seguidas de 8 filas repetidas 50 veces (3200) sin un valor distinto (palabras partidas); contrato FP (`ptx_sin_fp.py sk24ll_ar_ll.cu --estricto`); `test_tiempos`: us por suma en grafo, SK-24bf contra SK-24ll y SK-24bfs contra SK-24ll slots, 1, 2, 4 y 8 filas (`ar_ll T=t ...`). Con el candado | `lanzar_q4.py pruebas test_ar_ll_q4.py --fondo` | sin medir, dos procesos |
| `VLLM_Q4_EMB_P2P` y `VLLM_Q4_PLE_P2P` (los cruces entre placas del embedding y de la tabla de n-gramas por P2P propio, `cruces_q4.py`) en CPU: la cuenta de SK-96 (`sk96_emu.py`: la fórmula de 4 bytes por registro contra la suma uint8 con vuelta, todos los pares de bytes en las cuatro posiciones con vecinos que darían acarreo), sus líneas (ida y vuelta, una partida no se acepta), con un solo dueño por fila queda la parte del dueño; cableado: tabla y embedding por P2P con 1 a 63 filas y por el camino de hoy con 64 o más, sin P2P o con otra forma es error, `exigir_emb`/`exigir_ple` al armar, `ple_i4_q4.buscar` por el op de SK-96; filas `llave emb p2p` y `llave ple p2p` y sus `--emb-p2p` (prende `--ar-moe-i8`) y `--ple-p2p` (prende `--ple-int4`), fuera de la candidata; contrato sin punto flotante de SK-96 (pide nvcc). La tanda suma las guardas (llaves, decisiones, huella del 27B) | `lanzar_q4.py pruebas --tanda cruces --cpu --fondo` | sin medir |
| `VLLM_Q4_PLE_P2P` y `VLLM_Q4_EMB_P2P` en las dos placas (dos procesos, sin el modelo), 1, 2, 8, 16 y 63 filas: SK-96 (`cruces_q4.suma_bytes` y el op) bit a bit contra el all-reduce int8 de NCCL y la emulación, con bytes cualesquiera y con un solo dueño por fila (`cruces tabla T=t ...`); el embedding por el op (SK-24bf) y por SK-24ll hasta 4 filas contra el all-reduce bf16 de NCCL con un dueño por fila, -0, ceros e infinitos (`cruces embedding T=t ...`), y aparte con subnormales; todo grabado en un grafo alternando SK-96, embedding y SK-24ll (estado compartido), repetido; `test_carrera`: 64 sumas SK-96 seguidas de 8 filas en un grafo, 50 veces (3200), sin un byte distinto de NCCL; `test_tiempos`: us por suma en grafo, SK-96 contra NCCL int8 y embedding P2P contra NCCL bf16, 1, 2, 4, 8 y 16 filas (`cruces T=t ...`). Con el candado | `lanzar_q4.py pruebas test_cruces_q4.py --fondo` | sin medir, dos procesos |
| `VLLM_Q4_LM_HEAD_SK56B` en la placa: SK-56b bit a bit contra SK-56 y `emular` con 1 a 16 filas y con la forma real (N = 124.160); contrato FP y sin derrames; `test_tiempos`: us y GB/s, SK-56 contra SK-56b con 1, 2, 4, 8 y 16 filas (`sk56b filas t ...`). Dentro del modelo (08-12): con la entrada y la salida como vistas en buferes con basura (int8 127/-128, escalas NaN/inf fuera de las filas), pesos reales de las dos placas y T = 1, 2, 7, 8, 9, 15, 16, todos los logits bit a bit contra SK-56 y la basura de la salida sin tocar (`sk56b con basura ...`); 20 lanzamientos en dos streams con los mismos logits (`sk56b repetido ...`). Con el candado y `PATH=/usr/local/cuda/bin:$PATH` | `lanzar_q4.py pruebas test_sk56b.py --fondo` | sin medir |
| SK-43bfm en la placa: bit a bit con la emulación de SK-43bf (`sk43bf_emu.py`: logits, los 8 y su orden, topk_w, sorted_ids, expert_ids, npp) con 1, 2, 3, 5 y 8 filas y bloque 8 y 16; empates y fila de ceros; igual a SK-43bf con las mismas entradas; 50 lanzamientos seguidos y en grafo (contador en cero); `test_tiempos`: us por llamada en grafo con 16 routers distintos (fuera de la L2), SK-43bfm contra SK-43bf con 1, 2, 4 y 8 filas (`sk43m M=m ...`). FP sin placa: `ptx_sin_fp.py sk43bfm_router.cu --estricto`. Con el candado | `lanzar_q4.py pruebas test_sk43bfm.py --fondo` | ~5 s (07-12) |
| `VLLM_Q4_MOE_ENTERO` (SK-94, los expertos del MoE de 1 a 16 filas con la suma entera) en CPU: `sk94_emu.py` lee el formato de Marlin W4A8 que arma vLLM (gate_up 2048×512 y down 256×2048); la emulación entera contra una cuenta directa con los pesos sin empacar (int64 y, en una muestra, enteros de Python) y el redondeo hecho aparte; la fila da los mismos bits sola, en un lote de 8 y en otro orden; el int32 de Marlin (down no puede envolver, gate_up sí: caso construido) y la cota de `moe_entero_q4.cota_int32`; contrato PTX-FP/SASS-FP del kernel (pide nvcc); cableado (`al_cargar` con sus errores, `moe_nucleo` por SK-94 hasta 16 filas y por Marlin con 17) y la fila `llave moe entero`; los pesos como operando A de la `mma` (`sk94_emu.fragmentos`: cada `mma` hilo por hilo con la disposición de fragmentos de la instrucción; con las filas en A y con los pesos en A da los bits de la emulación, cada salida escrita una vez, con 1, 3, 8 y 16 filas) | `lanzar_q4.py pruebas --tanda moe_entero --cpu --fondo` | 0:17 (08-12, antes de sumar lo de los pesos en A) |
| PTX de un kernel propio para leerlo y dejarlo en el repositorio (CPU: nvcc y ptxas como `ptx_lab`): lo guarda en `docs/idiotsavant/qwen4_looped/ptx/<archivo>_sm86.ptx` y da por entrada registros, derrame y shared de `ptxas -v`, la cuenta de instrucciones por operación y el punto flotante contra su contrato (filas `fila ptxk ...`) | `lanzar_q4.py herramienta ptx_kernel --fondo -- sk94_moe_entero.cu` | segundos |
| SK-94 en la placa (corrió el 08-12): bit a bit con `sk94_emu.py` (gate_up y down) con 1, 2, 3, 8 y 16 filas y grillas de 1, 7 y 33 bloques; cada fila con los MISMOS bits sola, en un lote de 8 y con las filas en otro orden, 20 repeticiones (`SK94 fila sola/lote/orden`, y al lado cuánto cambia Marlin: `SK94 marlin fila sola/lote`); contra Marlin, diferencia máxima en ulp de bf16 y cota contra el valor exacto (`SK94 contra marlin ...`); todos los búferes con basura alrededor, que tiene que quedar intacta, y basura con pinta de válida después de `npp`; en grafo CUDA; `moe_nucleo` con el camino activado (`SK94 nucleo`); recursos de ptxas y `SK94 tiempo T=t` (SK-94 contra Marlin, 4 capas en fila); gate_up con K partida entre los 8 warps (`sk94_moe_entero_gu8`, el modelo la usa con 1 y 2 filas): mismos bits que gate_up (`SK94 gu8 T=t`) y su tiempo (`SK94 tiempo gate_up T=t`); `SK94 tiempo T=t como el modelo`: lo mismo con 2, 4 y 8 filas que comparten 13, 22 y 36 expertos (`datos/t/ruteo.tsv`). Los pesos como operando A se probaron acá el 08-12 (30 pruebas bien: mismos bits, sin ganancia) y se retiraron. Con el candado | `lanzar_q4.py pruebas test_sk94.py --fondo` | sin medir |
| Diferencia por capa y a la salida, en decode, entre dos arranques del modelo real con los mismos tokens forzados (escrita el 08-12, sin correr en la placa; pensada para sin y con `--moe-entero`). Cada arranque: la KL en decode con `--volcado-decode` (`VLLM_Q4_VOLCADO_DECODE`, `volcado_capas_q4.py`: por capa, lo que leen la atención y el MoE y la salida del MoE de los últimos 128 pasos de 1 fila, en anillos en la placa; ~60 MB por placa); filas `llave volcado decode ok` (los dos rangos) y, al final, `volcado decode ok r0: N capas … r1: …` (un prefill hace escribir `datos/t/adj/SELLO_decode/dec_r{0,1}.npz`). Los tiempos de esas corridas no valen. Después, sin placa, `comparar_decode`: `fila decode alineacion ok` (mismos pasos: totales iguales y la entrada de la capa 0 igual bit a bit; si no, MAL), `fila decode rangos`, una `fila decode cNN` por capa (mayor diferencia absoluta y relativa de `lect_att`, `lect_moe` y `moe`), `fila decode capas` (la peor capa de cada etapa), `fila decode salida` (token elegido igual en n/N pasos de todas las ventanas, diferencia de logprob, KL top-20 de A contra B) y `fila comparar_decode ok`. `ok` es medición válida: no hay umbral aprobado. CPU: `test_volcado_decode_q4_cpu.py` (en la tanda `moe_entero`) | `pruebas_q4.py base --candidata --kl --kl-decode --volcado-decode --exigir-limpio --fondo` (A), lo mismo con `--moe-entero` (B), y `lanzar_q4.py herramienta comparar_decode --fondo -- SELLO_A SELLO_B --salida datos/t/kl/servido_CONFIG_A+decode.npz datos/t/kl/servido_CONFIG_B+decode.npz` | sin medir (cada arranque: carga + prefill de las ventanas + decode forzado, tope `--segundos-decode` 30 min; la comparación, segundos) |
| Expertos del MoE A8 con 1, 2, 4 y 8 filas (`test_moe_a8_filas.py`, fuente `moe8` de `tiempos_q4.py`): us por llamada en grafo con 4 capas distintas en fila (~200 MB cada una, pesos fríos), el MoE A8 entero (`a8_q4.moe_nucleo`), solo los 2 Marlin MoE W4A8 + SK-23bf con filas distintas (~8T+1 expertos) y con las T filas iguales (9 expertos: el techo de juntar filas que comparten experto); imprime `moe8 T=t ...`. No compara números (eso es `test_a8_q4.py`). Con el candado | `lanzar_q4.py pruebas test_moe_a8_filas.py --fondo` | ~5 s (07-12) |
| lm_head int8 en CPU: la llave elige la clase y excluye bf16; `al_cargar` deja las filas de la placa (con relleno), cambia el método, libera el bf16 y `describir` lo dice; cada cosa que no valida (carpeta, variante, Hessiana, forma, lm_head fuente) es error al cargar; los signos son los de `cuant.signos`; `emular` (SK-42bf emulado + producto entero) contra `LmHeadServido` int8rg del simulador y su cuenta exacta (imprime cuántos int8 cambian y los pasos de bf16). El modelo chico con la llave (corta al cargar: hidden 128) y sin ella necesita la placa visible (las capas GDN la tocan al construirse) | `lanzar_q4.py pruebas test_lm_head_int8_q4_cpu.py --cpu --fondo` | ~10 s |
| SK-56 (lm_head int8 x int8) en la placa: bit a bit contra `lm_head_int8_q4.emular` con 1 a 100 filas y con la forma real (124.160 x 2048) con 1 y 2048 filas; la ruta entera (SK-42bf + SK-56) con los pesos reales de la placa 0 contra la cuenta int8rg del simulador (int8 distintos, logits iguales en bf16, top-1); contrato `PTX-FP`/`SASS-FP` (sin GPU) y sin derrame; `test_tiempos`: us por llamada con 1 a 2048 filas, SK-42bf aparte, contra cuBLAS bf16 (filas `lm_head_i8`). Con el candado y `PATH=/usr/local/cuda/bin:$PATH` | `lanzar_q4.py pruebas test_sk56.py --fondo` | ~30 s |
| Lectura de la HC con entrada entera (`--hc-a8`, receta `w8a8h16` del estudio, SK-81) en CPU: la emulación con T filas es la de 1 fila fila por fila; `sk81_emu.py` (la especificación del kernel) con la parte entera de xn igual a SK-42bf por stream, la de a contra la cuenta flotante (a lo sumo 1 de diferencia), `rep` (el repeat de la primera lectura adentro) igual a h repetida, y contra `estudio_hc_int8.Lectura.cuenta` variante `w8a8h16` (mismo error contra fp32; imprime los números); contrato PTX-FP/SASS-FP de SK-81 y de SK-53/54/55 con `ptx_sin_fp.py --estricto` (pide nvcc, no la placa). El cableado (`VLLM_Q4_HC_A8=1`: 1 a 16 filas por SK-81, 17 por el camino bf16; sin la llave, como antes) va en `test_hc_int8_q4_cpu.py::test_hc_a8_elige_sk81` y el repeat adentro en `test_rep_adentro`; la fila `llave HC a8` en `test_pruebas_q4.py` | `lanzar_q4.py pruebas test_sk81_cpu.py --cpu --fondo` | ~10 s |
| SK-81 (1 a 16 filas; la verificación de DFlash2 lee 8) en la placa: cuatro lanzamientos sin barreras (norma, down con mma entero, `sk81_a16` y `sk81_up_aq` con mma entero). Bit a bit contra `sk81_emu.py` con T = 1, 2, 3, 8, 9 y 16, con y sin pendiente, 272 y 256 filas de down, y con `rep`; sin derrame en ninguna entrada; `test_sk81_tiempos` contra SK-55 (T=1) y el camino bf16 de hoy con 2, 4, 8 y 16 filas (filas `hc_a8` de `tiempos_q4.py`); `test_ablacion_por_partes` mide el piso y cada lanzamiento solo (`-k "ablacion or sk81_tiempos"`). Con el candado y `PATH=/usr/local/cuda/bin:$PATH` | `lanzar_q4.py pruebas test_sk81.py --fondo` · `tiempos_q4.py --solo hc_a8 --fondo` | ~15 s |
| KL de punta a punta de la receta de `--hc-a8` (confirmación): el brazo `hc_r368_a8kv8` con la HC en `w8a8h16` en vez de bf16, y el par contra el brazo bf16 sobre las posiciones de respuesta | `Q4_MEMORIA=16G simular_w4a8.py --modelo DATOS/q4-base --ple DATOS/q4-fp8 --ventanas DATOS/calib.eval.npy --ref DATOS/t/ref_ed.npz --pesos-de DATOS/q4-w4r368 --n0 2048 --kv int8 --hc-lectura w8a8h16 --salida DATOS/t/sim/hc_r368_a8kv8_w8a8h16.npz --trabajo DATOS/sim/hc_r368_a8kv8_w8a8h16 --dispositivo cpu --exigir-limpio --fondo` y después `analizar_hc_kl.py --pares hc_r368_a8kv8:hc_r368_a8kv8_w8a8h16 --mascara datos/calib.eval_resp.npy datos/calib.eval_resp_texto.npy` | lo del brazo `hc_r368_a8kv8` |
| Checkpoint W4 rotado (ESTUDIO_A8 §3): `calibrar` (Hessianas, una placa) y `cuantizar` (GPTQ sobre W·R con la Hessiana rotada, H256 en `down_proj` para que entre en la placa con TP=2, router como gate·R, `residual_rotation` con cada R, lm_head int4 aparte, trae de `--servida-de` el tokenizer y su código remoto y valida que no falte ningún archivo que no sea de pesos) a la par en la otra; `ensayo` valida todo sin escribir; `completar` hace solo lo del tokenizer, sin GPU y sin tocar pesos ni clave. Cada capa lleva su clave: retomar saltea lo hecho y rehace lo de otra receta. Filas por capa: error local, escalas int16 de Marlin W4A8, pico de la placa y `codigo` (commit; `--exigir-limpio`) | `cuantizar_q4.py ensayo … --fondo` · `cuantizar_q4.py completar --salida DIR --servida-de $D/q4-w4 --fondo` · `cuantizar_q4.py calibrar … --dispositivo cuda:0 --fondo` y `cuantizar_q4.py cuantizar … --dispositivo cuda:1 --fondo` (comandos enteros en el docstring del script) | `ensayo` 100 s (B2) · `calibrar` 64 secuencias 1.539 s (D1, sin rotar) y `cuantizar` a la par, ~25 s por capa en D1; rotado *estimado* 35–45 min en total, sin medir |
| Calibración parcial para medir y para probar una capa en CPU: `calibrar --capas-hasta N` calibra solo las capas < N sin esperar a cuantizar; `--guardar-entradas 21,23:256` deja la entrada del MLP (fp16) y el ruteo (índices y pesos) de esas capas en las primeras N ventanas (incluidas las apartadas) en `<trabajo>/entradas/`. Siempre deja `<trabajo>/tiempos.tsv`: por capa, segundos de cuenta y de espera por `--adelanto`. Con `--dispositivo cuda` toma el candado de la placa | `cuantizar_q4.py calibrar … --calib datos/calib.npy --muestras 256 --dtype fp16 --capas-hasta 24 --guardar-entradas 21,23:256 --trabajo datos/q4w-pre256 --dispositivo cuda:0 --exigir-limpio --fondo` | *estimado*: medirlo es el objeto; ~4,3 GB de disco por capa guardada con 256 ventanas |
| Error int4 de los expertos de UNA capa con sus entradas reales (las de `calibrar --guardar-entradas`), por variante de GPTQ: sin rotar / rotada (H2048 con signos en gate_up, H256 en down), orden de columnas o `estatico` (actorder static), n0 64/512/2048 y, para los expertos flacos, down con su propia entrada sobre todos los tokens. Las primeras `--eval` ventanas no entran a las Hessianas; se mide gate_up, down y la salida ruteada pesada por el router, en todos los elegidos y en los flacos. Solo CPU, dentro de `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`, nunca con una calibración corriendo | `capa_expertos_q4.py --modelo datos/q4-base --entradas datos/q4w-pre256/entradas --capa 21 --salida datos/t/capa_expertos/c21.tsv` | *estimado* minutos por variante (64 expertos) |
| Calibración mezclada reproducible: 240 ventanas del 27B re-renderizadas con la plantilla de Qwen4 + 96 de nebius (revisión fija; comprueba que el armado 256+16 dé `datos/calib.npy` y `calib.eval.npy` byte a byte) + 32 de charla general (open-perfectblend, revisión fija, conversaciones pegadas hasta L); evaluación aparte: 16 del 27B y 16 de charla, con sus máscaras de respuesta; `ficha.json` con revisiones, semillas, filas y sha256. Solo CPU | `mezcla_calib_q4.py --tokenizer datos/q4-tok-oficial --de-27b <calib_256x4096.npy> --cache datos/hf-cache --salida datos/mezcla` | *estimado* unos minutos |
| Simulación W4A8 de punta a punta (KL contra `--ref`): pesos del checkpoint (`--pesos-de`) o GPTQ propio, A8 por token con la rotación por familia, `o_proj`/`out_proj` por placa, `down_proj` con H256, KV int8 con K y V rotadas (`--kv-rot`), HC int8 rotada (`--hc int8`). Filas: `codigo` (commit; `--exigir-limpio`), entradas validadas, pico de la placa por paso, error local, top-k del indexer y KL. Precisión mixta: `--pesos-bf16 FAM…` y `--pesos-int8 FAM…` (`--int8-grupo fila|128`, `--pesos-capas INI:FIN`) dejan esas familias con el peso de la referencia o en int8 RTN sobre el W4 de `--pesos-de`; `--lm-head int4a8` es el lm_head como se sirve (PN139: RTN int4 g128 + entrada int8 por token), `int4`, `int8`; `--pesos-rotados-de DIR` toma de ese checkpoint rotado solo las familias que rota la receta (`--sin-rotar` el resto) y lo demás de `--pesos-de` sin rotar; `--rotar-capas INI:FIN` rota (y toma pesos rotados) solo en esas capas; `--largo-inicio N` corre los primeros N tokens de cada ventana (`--largo N` toma los últimos). Como se sirve (para medir la distancia simulador–servidor): `--a8-servido` pone en las lineales W4 con A8 las escalas de Marlin W4A8 al arrancar (bf16, int16 contra el máximo del tensor de cada placa con TP=`--tp`, expertos y compartido juntos, pares qkvz+ba y qkv+index_qk unificados como `a8_q4.unificar_escalas`) y la cuenta exacta del kernel (peso fp32, entrada int8 sin pasar por bf16, salida en el dtype del modelo); fila `a8-servido:` con los pares sin unificar. `--atencion-bf16` (con `--kv int8`) hace la atención con q, K, V y P en bf16 y acumulación fp32 en vez de toda en fp32. No emulan sk46 ni el GDN de FLA (resultado del 2026-12-07 en `ESTADO.md`, «Simulación contra servido»: no explican la distancia de ~0,01 en respuesta) Cada estado escrito, cada estado ya leído por un paso y cada residuo guardado se sacan de la caché de páginas (`posix_fadvise DONTNEED`): dentro de un scope con `MemoryMax` esa caché cuenta contra el límite | `simular_w4a8.py … --pesos-de DIR --tabla c2.tsv --fondo` (comandos enteros en el docstring del script) | con `--pesos-de`: *estimado* 15–30 min (la referencia B5 son 583 s); con GPTQ propio, más la calibración y ~96 GB de Hessianas |
| Gate G-HC sobre salidas de la simulación (`--salida` de `simular_w4a8.py --hc-lectura VARIANTE`): por brazo KL contra la referencia (media, mediana, p90, p99, fracción de posiciones que lleva el 50 % y el 80 % de la KL), acuerdo del top-1, NLL; por par base:brazo la KL extra sobre las mismas posiciones y su ruido con dos mitades disjuntas de ventanas, y la KL extra por ventana. Ruido sintético en la HC para comparar: `simular_w4a8.py --hc-lectura bf16 --hc-ruido CAPA:REL | todas:REL | archivo:TSV` (REL por lectura de la columna `err_entrada` de un `_hc.tsv`; el `_hc.tsv` de la corrida trae `err_con_ruido` y `sesgo_media`). Corrección de sesgo: `--hc-sesgo-guardar X.npz` en ventanas de calibración (`--ventanas datos/calib.npy --muestras N`) y `--hc-correccion X.npz` en la de evaluación. `--detalle W`: perfil por posición de la KL extra en la ventana W y sus posiciones peores con el texto. Solo CPU, unos MB | `analizar_hc_kl.py --pares hc_d1_bf16:hc_d1_w8fh … [--ventanas N]` `[--nll-ref-max 10]` (cada KL repetida sobre las posiciones con NLL de la referencia ≤ 10 y la parte de la KL que cae fuera) `[--mascara datos/calib.eval_resp.npy datos/calib.eval_resp_texto.npy] [--hasta 1024]` (KL por brazo y, por par, KL extra sobre las posiciones de respuesta, entera y en las primeras N, con el error estándar entre las medias por ventana (`ee_ventanas`) y el de conglomerados (`ee_razon`, con su cota al 95 %), sin el 2,5 % de más KL, cuántas ventanas dan menos, la peor ventana y los cambios del top-1 contra el token real) `[--recortada ref:servido hc_d1_bf16:servido hc_d1_bf16:hc_d1_w8fh … --servido datos/t/kl/servido_base.npz --ventanas 4]` (KL(A‖B) con el estimador recortado de `kl_servido_q4.py`, por tramo y sobre la máscara: la distancia servidor–simulador al lado de la de dos corridas del simulador) `[--servido-b OTRO.npz --recortada ref:servido ref:servido_b]` (dos corridas servidas pareadas por ventana, p. ej. con y sin interruptores de velocidad) | segundos (la recortada, ~1 min por par con 4 ventanas) |
| Estudio de la tabla de n-gramas (PLE) con lo que hay en disco (`estudio_ple.py`, CPU, sin placa ni modelo): las filas de 2 y 3-gramas que tocan las ventanas de los tres conjuntos de evaluación (la cuenta de transformers con el corte por EOS; filas distintas, n-gramas distintos y choques por cabeza), los bytes F8_E4M3 de la tabla servida (ceros, subnormales, saturados, exponentes) en 2 M filas al azar y en las de evaluación, y donde hay BF16 oficial en disco (trozos 120–127 de `q4-bf16/model-00011`) el error por fila del FP8 servido, de int8 por fila y de int8 por fila rotada (Hadamard 128 con signos); por cabeza la estructura de las filas (autovalores y energía acumulada, correlación entre columnas, curtosis, normas) en las filas al azar; compresión sin pérdida (zstd -19 y lzma) de 100.000 filas en FP8 y en int8 por fila; los codebooks de `pq1`/`pq2` (k-means, 25 vueltas, sobre 262.144 filas del FP8 al azar) en `--codigos`; y el error por fila de cada variante de `VARIANTES_PLE` contra el FP8 (filas de evaluación) y contra la BF16 (las de la última cabeza); lee por tandas con mmap | `Q4_MEMORIA=6G estudio_ple.py --fp8 DATOS/q4-fp8 --bf16 DATOS/q4-bf16 --ventanas DATOS/calib.eval.npy DATOS/mezcla/eval_27b.npy DATOS/mezcla/eval_charla.npy --salida DATOS/t/estudio_ple.json --codigos DATOS/t/ple_pq.pt --exigir-limpio --fondo`; registro `datos/t/avance_estudio_ple.log` | 3:25 sin estructura, codebooks ni variantes (07-12); *estimado* con todo: 10–20 min |
| La cabeza de salida cuantizada con rotación y Hessiana (`cabeza_q4.py`, CPU): `hessiana` arma X^T X de la entrada del lm_head (la salida del mezclador final de la HC) sobre las 368 ventanas de calibración desde el estado que dejó `cuantizar_q4.py calibrar` (`q4w-r368/corrida/c39p0.npy`, 24,6 GB leído por ventana con mmap; es la referencia en fp16 con la PLE FP8: lo dice `estado.json` y la tool corta si la firma no es esa) y `cuantizar` las variantes `int8r` (W·R int8 RTN por fila, entrada rotada int8 por token), `int8rg` (lo mismo con GPTQ y R H Rᵀ), `int8g` (GPTQ int8 por fila sin rotar, entrada en el dtype del modelo) e `int4rg` (W·R int4 GPTQ g128 del tronco, escalas int16 de Marlin por placa, entrada rotada int8): `DIR/lm_head_V.safetensors` + `.json` (método, huella de la Hessiana, de las ventanas y del peso fuente), sin tocar `q4-w4r368`. Filas: la firma de la corrida, la Hessiana (tokens, diagonal, huella) y por variante el error de pesos y de salida (pesado por H). Después, en el simulador: `--lm-head-variantes int8r int8rg int8g int4rg --lm-head-pesos DIR` con el mismo comando del brazo de la fila siguiente (corta si los pesos son de otro lm_head). Pruebas CPU: `test_gptq_fila_baja_el_error_de_salida`, `test_variantes_de_cabeza_son_la_cuenta_del_kernel`, `test_hessiana_de_la_entrada_del_lm_head` y `test_lm_head_de_cabeza_desde_el_estado_guardado` (`test_q4_simular.py`) | `Q4_MEMORIA=16G cabeza_q4.py todo --modelo DATOS/q4-base --ple DATOS/q4-fp8 --calib DATOS/mezcla/calib.npy --trabajo DATOS/q4w-r368 --salida DATOS/q4-w4r368-cabeza --exigir-limpio --fondo` (o `hessiana` y `cuantizar` por separado); registro `datos/t/avance_cabeza_todo.log` | *estimado*, sin correr: hessiana ~5–10 min (leer 24,6 GB y 1,5 M tokens por el mezclador), GPTQ del lm_head [248.320, 2.048] unos minutos por variante |
| Conversión de la tabla PLE a int4g32m (`convertir_ple_q4.py`, CPU, sin placa; DECISIONES fila 32), preparada el 07-12, **sin correr sobre la tabla real** (la corre el coordinador sin nada en la placa ni presión de RAM): carpeta NUEVA `datos/q4-w4r368-ple4` (error si existe); los 6 `resto-*` se reescriben con los 128 trozos en u8 [1.250.028, 72] y sin la escala global, el resto de los tensores byte a byte; los demás archivos quedan como enlaces a `q4-w4r368` (que no se toca); `config.json` con `ple_formato: int4g32m`; `ple_int4g32m.json` con el sha256 de cada trozo fuente y convertido. Cada trozo se valida antes de escribirse. Después `--verificar` relee y compara contra el manifiesto. Servir: `pruebas_q4.py MODO --candidata --ple-int4 --modelo DATOS/q4-w4r368-ple4` va con la tabla convertida: con `--ple-int4` la búsqueda es SK-90 (con o sin `--ple-sk`; fila 37) | `systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 .venv/bin/python tools/idiotsavant/qwen4_looped/convertir_ple_q4.py --fuente ../datos/q4-w4r368 --destino ../datos/q4-w4r368-ple4` y después `… convertir_ple_q4.py --verificar ../datos/q4-w4r368-ple4` | *estimado*: ~5–10 min (un trozo: 0,1 s leer, 0,8 s convertir, 0,15 s sha256, medido el 07-12; 128 trozos más escribir 14,5 GB); disco: 14,5 GB nuevos (10,7 GiB la tabla y 2,9 GB del resto de los `resto-*`), hay ~119 GB libres |
| Cuentas enteras de la búsqueda int4g32 sobre filas de la tabla servida (`ple_int4_q4.py medir`, CPU, sin placa ni modelo; por mmap): filas al azar de la tabla FP8, error relativo (total, mediana, p99, máximo por fila) de `int4g32m` e `int4g32p` contra int4g32 con escalas fp32 y contra el FP8, y si los nibbles de `int4g32m` son los de int4g32 | `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 .venv/bin/python tools/idiotsavant/qwen4_looped/ple_int4_q4.py medir --fp8 ../datos/q4-w4r368 --muestra 262144 --salida ../datos/t/ple_int4_medida.json` | ~1 min (262.144 filas, 07-12) |
| Confirmación de la tabla PLE en los otros dos textos (preparada el 07-12, sin correr): `--ple-variantes` como arriba sobre los brazos base de eval_27b y eval_charla (`hc_r368_a8kv8_27b.npz` y `hc_r368_a8kv8_charla.npz` ya están, misma receta: carpeta `sim_cee320fa29`) con `int8f`, las int4 `int4g32`, `int4g32n`, `int4c2`, las cuentas enteras de la búsqueda `int4g32m` (la propuesta, DECISIONES fila 32) e `int4g32p` (escalas potencia de 2), y `ruido2` como vara. Más una tercera corrida sobre calib.eval solo con `int4g32m int4g32p`, para parearlas con el int4g32 de hoy (`hc_r368_a8kv8+ple_int4g32.npz`; la línea de arriba con `--ple-variantes int4g32m int4g32p` y sin `--ple-original`/`--ple-codigos`), y con `--volcar-indexador DATOS/t/qsa_sel` para el dueño de la QSA: en el primer brazo (`int4g32m`), por capa QSA, las elecciones del indexador de referencia de las filas 2.051..4.095 en marcas por grupo de 4 con `np.packbits`, `sel_cCC.npy` [16, 2.045, 128] (~4,2 MB cada una, ~42 MB las 10) y `sel.json` `{"G": 1024, "desde": 2051}`; se lee con `union_qsa.py DATOS/t/qsa_sel` (prueba CPU de punta a punta en el modelo chico: `test_q4_simular.py::test_volcado_del_indexador`). Son tres corridas (una por texto; una sola placa: `--dispositivo cuda:0`). Después, en CPU, el pareado contra cada base con su máscara: `analizar_hc_kl.py --ref DATOS/t/ref_base_27b.npz --mascara DATOS/mezcla/eval_27b_resp.npy --pares hc_r368_a8kv8_27b:hc_r368_a8kv8_27b+ple_int8f …` (y lo mismo con `ref_base_charla`/`eval_charla_resp`) | `simular_w4a8.py --modelo DATOS/q4-base --ple DATOS/q4-fp8 --ventanas DATOS/mezcla/eval_27b.npy --ref DATOS/t/ref_base_27b.npz --pesos-de DATOS/q4-w4r368 --n0 2048 --kv int8 --hc-lectura bf16 --salida DATOS/t/sim/hc_r368_a8kv8_27b.npz --trabajo DATOS/sim/hc_r368_a8kv8_27b --dispositivo cuda:0 --ple-variantes int8f int4g32 int4g32n int4c2 int4g32m int4g32p ruido2 --exigir-limpio --fondo` y, cuando termine, lo mismo con `eval_charla.npy`, `ref_base_charla.npz`, `hc_r368_a8kv8_charla.npz` y `DATOS/sim/hc_r368_a8kv8_charla`; registros `datos/t/sim/avance_hc_r368_a8kv8_27b+ple.log`, `…_charla+ple.log` y `avance_hc_r368_a8kv8+ple.log` (la de calib.eval agrega su sección al final, detrás de la de la corrida de 19 variantes: leer desde el último `===`) | *estimado*: ~6 min por variante (la de calib.eval: 1:54:37 las 19): ~42 min por texto (7 variantes), ~12 min la de calib.eval, ~1 h 40 min las tres |
| Sensibilidad a la tabla de n-gramas (`--ple-variantes` de `simular_w4a8.py`): el brazo entero otra vez (la PLE entra en la capa 1) con la tabla recuantizada DESDE EL FP8 (no recupera lo que el FP8 perdió: cada variante agrega error sobre el FP8): `int8f`, `int8fr` (fila rotada, Hadamard 128 con signos), `int4fr`, `int4g32` (escala por grupo de 32), con norma restaurada `int8fn`/`int4fn`/`int4frn`/`int4g32n`, int4 parcial por cabeza (`int4g32n` en unas cabezas e `int8f` en el resto: `int4c2` las de 2-gramas, `int4c3` las de 3-gramas, `int4mA`/`int4mB` mitad de cada orden), desde la original con `--ple-original DATOS/q4-bf16` (solo la última cabeza está en disco: `bf16c15` esa cabeza en BF16 y `int8c15o` en int8 por fila desde la BF16; el resto en FP8), `int8fh` (GPTQ por fila con la H de key_proj/value_proj de la cabeza), con codebook `pq1` (subvectores de 8, 256 códigos por posición: 1 bit por valor) y `pq2` (subvectores de 4: 2 bits por valor), con norma restaurada y los codebooks de `estudio_ple.py --codigos` (`--ple-codigos`), `ruido2` (FP8 + ruido fijo por fila del tamaño del error FP8 medido, 0,0267) y `cero` (PLE anulada). Una tras otra en un proceso; por variante `SALIDA+ple_V.npz`, KL contra `--ref` (todas y respuesta), |salida PLE|/|h| y la carpeta `sim_…` de la variante se borra al terminar (~1,1 GiB). El pareado es contra el brazo base (`hc_r368_a8kv8.npz`) | `simular_w4a8.py --modelo DATOS/q4-base --ple DATOS/q4-fp8 --ventanas DATOS/calib.eval.npy --ref DATOS/t/ref_ed.npz --pesos-de DATOS/q4-w4r368 --n0 2048 --kv int8 --hc-lectura bf16 --salida DATOS/t/sim/hc_r368_a8kv8.npz --trabajo DATOS/sim/hc_r368_a8kv8 --dispositivo cuda:0 --ple-variantes int8f int8fr int4fr int4g32 int4g32n int8fn int4fn int4frn int8fh ruido2 cero int4c2 int4c3 int4mA int4mB bf16c15 int8c15o pq1 pq2 --ple-original DATOS/q4-bf16 --ple-codigos DATOS/t/ple_pq.pt --exigir-limpio --fondo`; registro `datos/t/sim/avance_hc_r368_a8kv8+ple.log` | *estimado*: ~6 min por variante (el brazo de 16 ventanas tardó 6:06), ~2 h las 19 |
| Las proyecciones de la PLE en int8 en el simulador (`--ple-proy-variantes int8r w8r` de `simular_w4a8.py`, o `--ple-proy V` para una sola): el brazo entero otra vez (la PLE entra en la capa 1) con `key_proj` y `value_proj` juntas como las serviría `VLLM_Q4_PLE_PROY_INT8` (`ple_proy_int8_q4.convertir`: W·R con H2048 y signos, RTN int8 por fila): `int8r` con la entrada rotada e int8 por token (SK-42bf + SK-56), `w8r` solo el peso (entrada rotada en fp32). Por variante `SALIDA+pleproy_V.npz`, KL contra `--ref` (todas y respuesta) y la carpeta `sim_…` se borra (~1,1 GiB). Se puede pedir junto con `--ple-variantes` en la misma corrida (primero las de proyección). Pareado contra el brazo base (`hc_r368_a8kv8.npz`) con `analizar_hc_kl.py --pares`. Pruebas CPU: `test_proyecciones_ple_int8` y `test_proyecciones_ple_int8_cuenta_de_la_placa` (`test_q4_simular.py`, ~20 s) | `simular_w4a8.py --modelo DATOS/q4-base --ple DATOS/q4-fp8 --ventanas DATOS/calib.eval.npy --ref DATOS/t/ref_ed.npz --pesos-de DATOS/q4-w4r368 --n0 2048 --kv int8 --hc-lectura bf16 --salida DATOS/t/sim/hc_r368_a8kv8.npz --trabajo DATOS/sim/hc_r368_a8kv8 --dispositivo cuda:0 --ple-proy-variantes int8r w8r --exigir-limpio --fondo`; registro `datos/t/sim/avance_hc_r368_a8kv8+ple.log` | *estimado*: ~6 min por variante, como `--ple-variantes` (el brazo de 16 ventanas tardó 6:06); ~12 min las dos, sin correr |
| Cuánto cuesta el lm_head (`--lm-head-variantes bf16 int4 int4a8 int8` de `simular_w4a8.py`): sin volver a correr las capas, desde el estado de la última capa que dejó la corrida ya hecha de la misma receta (mismo comando que el brazo: si la carpeta `sim_…` no está o es de otra receta, corta), el final (mezclador de la HC + lm_head) con cada variante (`int4a8` = como se sirve: RTN g128 de PN139, escalas int16 por placa y entrada int8 por token); escribe `SALIDA+lm_V.npz` (top-20, lp_real y KL contra `--ref`) y no toca la carpeta del brazo. Filas: el lm_head de la receta recalculado contra el `final.npz` del brazo (top-1 igual ≥ 0,995; en CPU no es bit a bit con el de la placa) y la KL de cada variante, todas y en la respuesta. Lo pareado va después con `analizar_hc_kl.py --pares BRAZO+lm_bf16:BRAZO+lm_int4a8 --mascara …`. En CPU, con `Q4_MEMORIA=16G` (el scope de `--fondo` con ese tope y sin swap); registro `avance_TRABAJO+lm.log` | `Q4_MEMORIA=16G simular_w4a8.py --modelo DATOS/q4-base --ple DATOS/q4-fp8 --ventanas DATOS/calib.eval.npy --ref DATOS/t/ref_ed.npz --pesos-de DATOS/q4-w4r368 --n0 2048 --kv int8 --hc-lectura bf16 --salida DATOS/t/sim/hc_r368_a8kv8.npz --trabajo DATOS/sim/hc_r368_a8kv8 --dispositivo cpu --lm-head-variantes bf16 int4 int4a8 int8 --exigir-limpio --fondo` | *estimado*, sin correr: ~1 GFLOP por posición y variante (65.520 posiciones × 4 variantes), del orden de 10–40 min en CPU por texto |
| KL del servidor sobre la máscara de respuesta: el top-20 que guardó `pruebas_q4.py --kl` (`datos/t/kl/servido_CONFIG+NOMBRE.npz`) contra la referencia de esas ventanas con el estimador recortado, por tramo y sobre la máscara (entera y en las primeras `--hasta`), con error estándar entre ventanas; sin `--pares`; un servido de otras ventanas que `--tokens` corta | `analizar_hc_kl.py --ref datos/t/ref_base_27b.npz --tokens datos/mezcla/eval_27b.npy --mascara datos/mezcla/eval_27b_resp.npy datos/mezcla/eval_27b_resp_texto.npy --servido datos/t/kl/servido_CONFIG+eval_27b.npz --recortada ref:servido` (también `HC_SIM:servido` con `--dir datos/t/sim`) | CPU, *estimado* ~15 s por par de 16 ventanas |
| Qué op de las primeras capas depende del largo total de la ventana: la misma ventana con dos largos (sus primeros tokens), gancho en cada submódulo, en cada entrada de lineal y en el ruteo; por tensor, diferencia relativa y máxima antes y después de `--corte`, fracción de valores iguales y primera posición distinta, en el orden en que corren. En CPU (caminos torch de transformers) dentro de `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`, sin `--fondo` | `largo_capa_q4.py --modelo datos/q4-bf16 --ple datos/q4-fp8 --edicion … --ventanas datos/calib.eval.npy --dispositivo cpu --dtype fp32 --trabajo datos/t/largo_capa --largos 2048 4096 --corte 1024 [--capas 1]` | *estimado* minutos por capa en CPU |
| Referencia bf16 de un set de evaluación (top-20 y logprobs para la KL de los brazos), con el modelo de `--modelo` tal cual (sin `--edicion`: la base editada publicada que se cuantiza). Con `--dispositivo cuda` toma el candado de la GPU; panel en `datos/t/ref/avance_<trabajo>.log` | `referencia.py --modelo datos/q4-base --ple datos/q4-fp8 --ventanas datos/mezcla/eval_27b.npy --trabajo datos/t/ref_base_27b --salida datos/t/ref_base_27b.npz --dispositivo cuda:0 --dtype bf16 --exigir-limpio --fondo` | *estimado* como un brazo del simulador |
| Máscara de respuesta del asistente para las ventanas de evaluación (como el 27B: la KL sobre posiciones de prompt no dice nada): por posición, si el token siguiente lo escribió el asistente (texto y tool calls con su `<\|im_end\|>`, sin cabecera ni `<think></think>` vacío; el turno cortado del principio no cuenta) y la variante solo texto. Cuenta por ventana. Solo CPU | `mascara_respuesta_q4.py --ventanas datos/calib.eval.npy --tokenizer datos/q4-tok-oficial` → `calib.eval_resp.npy`, `calib.eval_resp_texto.npy` (bool [N, L-1]; `referencia.py` las toma solas) | segundos |
| Error de los pesos W4 de dos checkpoints (p. ej. sin rotar contra rotado), por capa y lineal y resumido por familia: error relativo del peso y de la salida sobre las ventanas apartadas de la calibración, de los `informe_q4.json`. Solo CPU, sin pesos | `informes_q4.py --a ../datos/q4-w4 --b ../datos/q4-w4r --tabla …` | segundos |
| Bytes por placa de cada familia del checkpoint W4 (por capa con `--por-capa`), hoy y en int8 por fila, y los tokens de KV por GiB que salen de la config. Solo cabeceras, sin GPU | `presupuesto_q4.py --checkpoint ../datos/q4-w4 [--por-capa] [--tabla …]` | segundos |
| Residuo capa por capa entre dos corridas de la simulación (`--guardar-residuo DIR` de `simular_w4a8.py`: 4 ventanas × 512 posiciones por capa, bf16) y, con `--fp`, de la segunda contra la referencia fp32 de `capas/base32` (ventanas 0 y 1): error relativo por capa y su crecimiento. Solo CPU. `--por-posicion` (con `--fp`): el mismo rel contra base32 por tramo de posición (0–64, 64–512, 512–1024, 1024–2048); lee por rebanadas y saca las páginas de la caché (~0,45 GB de RSS) | `capas_hc_residuo.py --a DIR_A --b DIR_B --fp` | segundos a un minuto |
| Perfil del modelo servido, una configuración por corrida (modo y llaves como `pruebas_q4.py`): tabla por categoría del paso de decode (y del de verificación con mtpN/dflash, con lo de afuera del forward: lm_head, muestreo, borrador) y del trozo de prefill de 2048 (us, %, llamadas, kernels y lanzamientos por paso, periodo, GPU ocupada y hueco del host, capas GDN/QSA); VRAM por placa (NVML tras la carga, tras el calentamiento y máximo en prefill y decode; del registro: pesos, KV en GiB y tokens, bloque, página por capa, grafos, fuera de torch, activaciones; asignador de torch en cada traza); uso de SM, del controlador de memoria, potencia y reloj por placa, muestreado cada 0,1 s por el propio script, en reposo, prefill y decode de un pedido sin profiler. Salida en `datos/t/perfil/CONFIG/` (`perfil.json`, `tablas.md`, `kernels.tsv` con cada kernel por traza, rango, fase y lado —tronco, fuera, borrador— con grid, llamadas y us por paso, y `trazas/`); `analizar` rehace las tablas de trazas ya grabadas, sin GPU (sobre una carpeta de perfil ya hecha conserva el commit de la medida y anota el del análisis en `analisis`); `kernels` filtra la lista por kernel de un perfil ya analizado | `perfil_q4.py MODO [llaves] --fondo` · `perfil_q4.py analizar --nombre CONFIG [--trazas DIR] [--servidor LOG] [--pisar]` · `perfil_q4.py kernels --nombre CONFIG [--fase verificacion] [--lado borrador] [--top 40]` | arranque hasta 7 min (`--carga`, 420 s) + *estimado* ~4 min (calentamiento ~15 s, uso ~15 s, dos trazas ~2 min, análisis ~1–2 min); `analizar` del base del 06-12: ~1 min |
| Esperas del host por paso del motor (`perfil_q4.py esperas`, solo lee las trazas de un perfil): por fase, la duración de `execute_model` en el host contra el periodo, y cada llamada al runtime de CUDA de 20 us o más del hilo del motor (sincronizaciones, copias que esperan a la GPU), adentro de `execute_model` o entre pasos (`sample_tokens` y el borrador), con llamadas y us por paso. Con un perfil grabado con `--pilas` (`torch_profiler_with_stack`; el host va más lento y sus tiempos no valen como medida; la carpeta suma `+pilas`) cada espera trae el archivo:línea de vLLM que la hace; sin pilas, solo la llamada. Filas `esperas TRAZA RANGO FASE ok\|MAL` con la mayor; tabla en `esperas.md` del perfil. Prueba CPU: `test_perfil_q4.py::test_esperas_del_host_con_y_sin_pilas` | `perfil_q4.py dflash --candidata --tap-hc attn_in_next --pilas --exigir-limpio --fondo` · `perfil_q4.py esperas --nombre CONFIG --fondo` · `lanzar_q4.py pruebas test_perfil_q4.py --cpu --fondo` | el perfil, como arriba (*estimado*: más lento por las pilas); `esperas` ~1–3 min por las trazas con pilas |
| Categorías del análisis del perfil y el desglose por trozo de prefill, en CPU (`perfil_analisis_q4.py`): los kernels propios (SK-52..55 en la HC, SK-56 en «lm_head W8A8», gemvx/gemv2N/gemvNSP/gemmSN en «GEMM bf16 de cuBLAS», reduce_1Block con la compuerta del compartido); cada `kernels.tsv` guardado en `datos/t/perfil/` (solo lectura) recategorizado suma lo mismo por traza, rango y fase y solo mueve gemvx, reduce_1Block y los nombres nuevos; la GEMM bf16 del decode largo del perfil base es la de antes + gemvx − reduce_1Block; cada trozo de prefill (sintético y de la traza larga del base, si está) trae sus categorías y suman sus kernels; la tabla «trozo por trozo» de `tablas.md` sale con una fila por trozo | `lanzar_q4.py pruebas test_perfil_q4.py --cpu --fondo` | ~30 s, ~2,7 GB de RAM (lee la traza larga del base) |
| KV int8 de la QSA (sk45/sk47, `FORMATO_KV.md`): de dónde sale el error de la ruta entera de sk44 y cuánto paga cada decisión de sk45, sobre las capturas del estudio A8 (capas 3, 19 y 39; análisis en CPU, sin GPU ni modelo) | `sk45_estudio.py` | ~40 s (medido el 2026-12-06) |
| Tiempo de sk45 contra sk44 (y de sk47 y de sk46, el partido en piezas: T = 1 con P = 33, 17, 11, 9 y 1, y T = 9) aislados en un grafo CUDA: lista de 2051 índices, KV en L2 y fuera de L2; antes de medir, cada configuración de sk46 tiene que dar los bits de sk45_emu; anota el estado de las placas antes y después. Prefill de `--qsa-prefill-sk` con T = 2048 sobre una KV de 4096: lista causal (pos 0..2047) sk46 P = 1 contra sk57; lista elegida (pos 2048..4095) sk46 contra sk57 + sk58 y contra sk58 sola; tramo mixto (pos 1024..3071, 1.027 filas causales) sk46, sk57 + sk58 y sk58 sola, para fijar `VLLM_Q4_QSA_PREFILL_CORTE` (228, el cruce medido el 07-12); antes de medir, cada uno da los bits de sk46 en las 2048 filas (filas `ok sk57 T=2048 lista causal da los bits de sk46 ...`) y sk46 los de la emulación en una muestra  Fila `vllm`: el vllm importado es el del árbol desde el que se lanza (pone su raíz primera en `sys.path`; MAL y corta si no); toda excepción deja una fila `MAL excepcion` | `sk45_tiempo.py --fondo` | segundos; *estimado* menos de un minuto con las filas de T = 2048 (armar la KV y la emulación de la muestra en CPU) |
| Tiempos aislados de los kernels con el commit medido (columnas `commit` y `sucio`): HC (SK-41bf, SK-41bfm y SK-40bbf contra el fork, 1 a 2048 filas, en frío y en tibio: 48 filas; más las 7 del experimento `test_prefetch_l2`, que no se sirve), MoE (router y capa, T = 1), GEMM juntas (1 fila), SK-43bf por fase, suma entre placas (SK-24bf y NCCL, dos GPU), SK-51 contra el fork (tabla de 1 GiB) y sk44/45/46/47 (`sk45_tiempo.py`). Corre las pruebas de la placa con `-s` y los benchmarks que ya existen, uno por vez con tope y 16 GB de memoria como máximo, y deja una fila por kernel y configuración en `datos/t/tiempos/tiempos.tsv` (ok si la fuente terminó y dio sus filas; MAL si falló una aserción, pasó el tope o faltan filas). Filas `codigo`, `candado` y `placas` al empezar: no mide con el candado de otro ni con procesos en las placas; `--exigir-limpio` no mide con el árbol sucio. y los del A8 (SK-42bf, SK-42bfr, SK-23bf, Marlin W4A8 en tres formas y el MoE A8 con una fila, `test_a8_q4.py::test_tiempos_una_fila`) | `tiempos_q4.py [--solo FUENTE ...] [--exigir-limpio] --fondo` | *estimado* 4–8 min, sin correr (hc, moe, gemm y sk43bf ~20–40 s cada una, ar ~1 min, ple ~1–2 min por armar la tabla fijada, sk45 ~30 s, a8 ~30 s) |
| Tiempo de CPU de la plantilla de chat y del tokenizer del Qwen4, sin placa ni servidor (`tokenizer_q4.py`): render del codificador nativo (`encoding_qwen4.py`, el que usa `vllm/renderers/qwen4.py`), tokenizado por segmentos con tiktoken y el total (`apply_chat_template(tokenize=True)`), con mediana y p90 de `--rep` repeticiones, tok/s y el total como % de leer esos tokens a `--prefill-tok-s` (8.900). Casos: 3 sintéticos de la batería (1, 7 y 22 copias del documento: ~1,5k, ~10k y ~31k) y 3 pedidos reales de opencode grabados (`datos/t/opencode/*/sesiones/*/pedidos.jsonl`, solo lectura; el más corto, el del medio y el más largo), cada uno armado por el camino del servidor (`ChatCompletionRequest`, herramientas con `model_dump`, `Qwen4Renderer._apply_chat_template`) y comparado id por id con los `prompt_token_ids` grabados (o con el `usage.prompt_tokens`): MAL si difieren, AVISO si la diferencia es el recordatorio P69 que el servidor le pegaba al último mensaje antes de DECISIONES 46; la primera diferencia va a `datos/t/adj/tokenizer_CASO.txt`; con el prefijo de tokens que comparte con el pedido anterior de su sesión; `--hilos` llamadas a la vez sobre el de ~31k. Filas `tok entorno`, `tok CASO`, `tok opencode`, `tok hilos`, `tok rss` (MAL sobre 2 GB) y `tokenizer ok\|MAL`; resultados en `datos/t/tokenizer/tokenizer_q4.json`. Prueba CPU: `test_tokenizer_q4_cpu.py` | `lanzar_q4.py herramienta tokenizer --fondo -- [--rep 15] [--hilos 4]` · `lanzar_q4.py pruebas test_tokenizer_q4_cpu.py --cpu --fondo` | *estimado*, sin correr: 1–3 min (la lectura de los pedidos grabados y 15 repeticiones de cada caso); la prueba CPU < 1 min |
| PTX y SASS del Marlin MoE de vLLM tal como corre en el Qwen4 (`ptx_marlin_moe.py`, solo CPU, sin placa; no toca ninguna fuente del kernel): corre el generador de vLLM en una copia, arma la unidad de la instancia `Marlin<kS8, kU4B8, kBFloat16, kBFloat16, 128, 1, 8, 4, false, 4, 8, false>` (la del perfil; `--instancia` la cambia) y la compila con las opciones de `CMakeLists.txt` para `_moe_C_stable_libtorch` y el tipo de build del wheel (`-O3 -DNDEBUG`) a PTX de compute_80 (lo que trae el wheel) y de compute_86, también con `-O2 -g` y con `-lineinfo`, y a objeto sm_80 y sm_86 con `ptxas -v`; saca de la biblioteca instalada (`cuobjdump`) la lista de ELF y PTX, el SASS y el PTX de la función y los compara. Filas `fila ptxm`: `autoprueba` (los analizadores contra un PTX y un SASS de juguete), `herramientas`, `fuentes` (sha256 y si son las del árbol instalado), `opciones`, `generar`, `compilar` por archivo, `igual` (unidad entera contra una instancia: MAL si difieren; compute_80 contra compute_86, `-O3` contra `-O2 -g`, biblioteca contra lo compilado acá: AVISO si difieren), `instancia`, `ptx` (líneas y sha256), `cuenta` (instrucciones por clase, total / dentro del lazo con más `mma`), `mma` (formas), `esperas` (lazos con `ld.global.acquire`), `lineinfo`, `tramo` por tramo de `marlin_template.h`, `sass propio`, `elf`, `ptx embebido`, `sass lib`, `recursos lib`, `ptx lib` y `ptx_marlin ok\|MAL`. Deja en `datos/t/ptx_marlin/`: `marlin_moe_wna16_sm86.ptx`, `anotado_sm86.txt` (línea del PTX, línea de fuente, texto), `lazos_sm86.tsv`, `opcodes_sm86.tsv`, `tramos_sm86.tsv`, `por_linea_fuente_sm86.tsv`, `sass_opcodes.tsv`, `sass_propio_sm8X.txt`, `lib/` y `resumen.json`. `--solo-analisis` rehace las cuentas sin compilar; `--sin-completo` no compila la unidad generada entera (48 instancias); `--sin-so` no mira la biblioteca. La revisión escrita va en `docs/idiotsavant/qwen4_looped/ptx/marlin_moe_wna16.md` | `lanzar_q4.py herramienta ptx_marlin_moe --tope 3600 --fondo` | *estimado*, sin correr: 5–20 min (la unidad entera de 48 instancias es lo largo; el resto, segundos) |
| Datos del ajuste LoRA por destilación de trayectorias de agente (`ajuste_datos_q4.py`, CPU, sin placa): lee cualquier JSONL con `messages` (asistente con `content`, `reasoning_content` o `reasoning`, `tool_calls`, `weight` opcional, 1 si falta), `tools` (de omp, de opencode o de otro agente: no se interpretan) y `meta` opcional; el dato es NO CONFIABLE y solo se lee como texto. Render por el camino del servidor (`tokenizer_q4.camino_servidor`: `ChatCompletionRequest`, `model_dump` de las herramientas, `Qwen4Renderer._apply_chat_template`; plantilla oficial, DECISIONES 44) con `reasoning_effort` `--esfuerzo` (high) y `preserve_thinking`; por ventana, sus ids más el prompt de generación tienen que ser los del servidor (si no, corta). Máscara por token: 1 solo en el texto visible, las llamadas y el `<|im_end|>` de los turnos con peso 1; 0 en el razonamiento (también `<think>` y `</think>`, como omp-lora `train/format.py`; `--cierre-pensamiento si` entrena el `</think>` de esos turnos), en los turnos con peso 0, sistema, usuario y resultados. `--excluir-maestros` (prefijos de `meta.teachers`, por defecto `local-qwen4`); siempre corta la cola sin pérdida; `--largo-max` (20.480) con `--recorte descartar` (omp-lora) o `turnos` (corta al final del último turno entrenado que entra). Partición la de los archivos. Salida determinista en `datos/t/ajuste/<carpeta>/` (`P.ids.npy`, `P.mascara.npy`, `P.ventanas.jsonl`, `manifiesto.json` con sha256 de entradas, tokenizer, herramienta y salidas; sin fechas ni rutas). Filas `ajuste entrada`, por partición `ajuste P ok\|MAL` (ventanas, tokens, entrenados), `razonamiento`, `largo` (mín/mediana/p90/máx en tokens del Qwen4), `servidor`, `excluidas`, y `ajuste salida`. Prueba CPU con ventanas de juguete (razonamiento y peso 0 afuera, llamadas adentro, sesión con herramientas de opencode y `reasoning`, texto con forma de instrucción o de token de control, determinismo): `test_ajuste_datos_q4_cpu.py`, tanda `ajuste` | `lanzar_q4.py herramienta ajuste_datos --fondo -- --entrenamiento DATOS/externos/omp-v3-sft-deepseek-flash/train.jsonl --validacion DATOS/externos/omp-v3-sft-deepseek-flash/validation.jsonl` · `lanzar_q4.py pruebas test_ajuste_datos_q4_cpu.py --cpu --fondo` | *estimado*, sin correr: 2–6 min para las 1.743 ventanas (~118 MB de JSONL, cada una tokenizada dos veces: la propia y la del cotejo con el servidor); la prueba CPU < 1 min |
| Entrenamiento LoRA del ajuste en una placa grande (`entrenar_ajuste_q4.py --modo una-placa`; el camino principal en esta máquina es `--modo repartido`, fila siguiente): modelo bf16 entero de transformers (la tabla PLE n-grama en la RAM, `--tabla-ple ram`), LoRA r16 α32 propia (`adaptador_q4.py`, guarda en formato peft sin peft) en las 10 lineales (q/k/v/o de atención, `in_proj_qkv`/`in_proj_z`/`out_proj` del GDN, gate/up/down del experto compartido), recálculo por capa, entropía cruzada solo en las posiciones con máscara 1 (lm_head por tandas con recálculo), AdamW, acumulación, calentamiento y coseno, recorte, estado cada `--guardar-cada` pasos en `--estado` (se retoma solo, con huella de la corrida), validación periódica. Instala SIEMPRE la selección del indexador del servidor (`topk_q4.py`: sort estable, empate por índice menor; DECISIONES 56) y corta si no quedó. Filas `ajuste topk`, `datos`, `modelo` (atención, expertos, GDN fla o torch, memoria), `paso K/T` (pérdida, tasa, norma, s, tok/s, placa pico y reservada, RSS), `validacion`, `estado`, `tiempo`, `resumen` (con empates del indexador en el corte); `SALIDA/metricas.jsonl`. Fusión (`fusionar_ajuste_q4.py`): W += (α/r)·B·A en fp32 (fp64 si la base lo está); por índice (archivo nuevo con lo tocado, índice nuevo, lo demás enlazado: solo para lectores que siguen el índice) o `--completo` (reescribe los shards tocados: from_pretrained y vLLM), con guarda de disco y `manifiesto_ajuste.json`. Prueba CPU con el chico: LoRA en cero = modelo, pérdida por tandas y su gradiente, diferencias finitas en fp64 (barrido de eps, elecciones discretas fijas, A y B de GDN, atención y experto compartido), selección igual a `topk_estable` del servidor y a SK-95 con empates, lazo cortado y retomado bit a bit, fusión contra base+LoRA (fp64 ≤ 1e-10 con elecciones impuestas, fp32 ≤ 1e-4 sin elecciones distintas): `test_entrenar_ajuste_q4_cpu.py`, tanda `ajuste`. Colab (RTX PRO 6000, 96 GB): `colab/ajuste_q4.py` (base y dataset por revisión fija con sha256, datos por `--camino codificador --igual-que colab/esperado_datos.json`, piloto de 20 pasos, después la corrida con el estado en Drive) | `lanzar_q4.py pruebas test_entrenar_ajuste_q4_cpu.py --cpu --fondo` · `lanzar_q4.py herramienta fusionar_ajuste --fondo -- --base B --adaptador A --salida S [--completo]` · el entrenamiento real no corre en esta máquina (no entra en las 3090 sin el modo repartido) | prueba CPU < 1 min; Colab *estimado*: piloto 20 pasos ~5–15 min más la carga, una época 3–9 h |
| Entrenamiento LoRA del ajuste en las 2 RTX 3090 (`entrenar_ajuste_q4.py --modo repartido`, `ajuste_repartido_q4.py`): capas de transformers con la base bf16 (`--base`) salvo los expertos enrutados, que son los W4 del servido (`--w4`, `capa_NN`, empaquetados en la placa, decuantizados experto por experto con un `autograd.Function` que no guarda el peso, entrada rotada con las familias `moe` y `down_proj` del `residual_rotation`) y la tabla de n-gramas `int4g32m` (`--ple4`, mmap, solo las filas pedidas, `int8_de` del servidor). Atención rala `rala_q4` (máscara de la selección por trozos de `--trozo-atencion` consultas con recálculo; nunca L×L), selección del indexador del servidor (`topk_q4`). Pasada sin gradiente que guarda la entrada de cada capa (`--entradas cpu`), pérdida solo en máscara 1, y recálculo capa por capa de la última a la primera; capas `[0, --corte)` en la primera placa y el resto con la cabeza en la segunda (`--placas`). `--solo-cuenta`: memoria por placa (pesos de las cabeceras; activaciones *estimadas* por fórmula) sin cargar nada. Filas extra `ajuste atencion`, `ajuste cuenta`, y pico por placa en `paso` y `resumen`. Prueba CPU con el chico y un W4 suyo armado como el servido: expertos bit a bit iguales a `simular_w4a8.pesos_efectivos` y rotación = `cuant.rotar`; PLE bit a bit igual a `Qwen4ExpPLEInt4g32mMethod.embedding`; atención rala = sdpa con máscara entera (salida y gradiente, fp64); con LoRA en cero, logits del repartido contra la referencia W4 de transformers ≤ 1e-4 en fp32 con 0 selecciones distintas y diferencia por capa en la fila; gradiente del recálculo contra diferencias finitas en fp64 con elecciones fijas por capa; con el checkpoint real (si está): experto de `q4-w4r368` contra `q4-base`, filas de `q4-w4r368-ple4`, y la cuenta de 20 480 tokens: `test_ajuste_repartido_q4_cpu.py`, tanda `ajuste` | `lanzar_q4.py pruebas test_ajuste_repartido_q4_cpu.py --cpu --fondo` · piloto (no lanzado): `lanzar_q4.py herramienta entrenar_ajuste --fondo -- --modo repartido --base DATOS/q4-base --w4 DATOS/q4-w4r368 --ple4 DATOS/q4-w4r368-ple4 --datos DATOS/t/ajuste/D --salida DATOS/t/ajuste/piloto --pasos 64 --placas cuda:0,cuda:1` | prueba CPU *estimada* 1–3 min; piloto sin medir |

`MODO` es `base`, `mtp1` … `mtp9` o `dflash`. Los dos están en
`tools/idiotsavant/qwen4_looped/` y se corren desde la raíz del repo con
`.venv/bin/python`:

    .venv/bin/python tools/idiotsavant/qwen4_looped/pruebas_q4.py mtp2 --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/capas_q4.py todo --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/perfil_q4.py base --hc-sk --gemm-juntas --router-sk --ar-moe-i8 --fondo

`servir_q4.sh MODO` levanta vLLM con la misma configuración que usan las pruebas (TP=2,
un pedido por vez, tabla PLE en RAM, 131.072 tokens de contexto); sirve para usar el
servidor a mano, no para medir. `pruebas_q4.py` acepta `--ya-arriba` (usar un servidor
que ya está) y `--dejar-arriba` (no bajarlo al terminar).

Las llaves (`--hc-sk`, `--gemm-juntas`, `--router-sk`, `--ar-moe-i8`, `--kv-int8`,
`--qsa-prefill-sk`, `--ple-sk`, `--ple-conv-sk`, `--a8`, `--ar-att`, `--gemv`, `--qsa-sig`, `--suma-slots`, `--router-m`, `--moe-entero`, y `--tap-hc` con dflash) están en una sola tabla,
`tools/idiotsavant/qwen4_looped/llaves_q4.py`, que leen `pruebas_q4.py` y `perfil_q4.py`:
opción, variable de entorno, sufijo del modo y la revisión de su fila `llave ...`. Una
llave nueva se agrega ahí. `--modelo DIR` sirve otro checkpoint: pisa el de la llave (`--a8` pone `datos/q4-w4r368`; `q4-w4r` se borró) y el de `servir_q4.sh` (`datos/q4-w4`), suma `+NOMBRE` (el de la carpeta) al modo, anota la fila `modelo` y la fila `llave A8` busca ese checkpoint en el registro del servidor; no va con `mtpN` ni con `--ya-arriba`. Antes de arrancar el servidor los dos anotan la fila
`RAM host` (MemAvailable de `/proc/meminfo`) y no arrancan con menos de 20 GiB libres:
la tabla PLE sola fija ~19 GB de RAM al servir.

Lo primero que anotan los dos es la fila `codigo`: `ok commit <hash> arbol limpio`, o
`AVISO commit <hash> con cambios sin commitear: <archivos>` (archivos seguidos del fork,
`git status --porcelain --untracked-files=no`). Una medida con el árbol sucio cuenta
como no medida. Con `--exigir-limpio` el árbol sucio es `MAL` y no se corre (lo usa la
tanda de la página de resultados). El commit y `sucio` (0/1) van en las columnas
`commit` y `sucio` de `pruebas.tsv` (las filas viejas quedan vacías; columnas nuevas
siempre al final, filas cortas rellenadas al leer: `llaves_q4.leer_filas`) y en
`perfil.json` y `tablas.md` del perfil.

El perfil (`perfil_q4.py`) valida sus entradas y resultados en el panel: `prompts`
(~31 mil tokens, mínimo 28 mil), `placas` (ningún proceso de cómputo en NVML antes de
arrancar; si hay, no arranca), `RAM host`, las filas `llave ...` de cada llave,
`memoria` (pesos, KV, tokens y bloque en el registro y las dos placas en NVML), `cache`
(`num_gpu_blocks` de `/metrics`, el bloque de atención de los workers y la página por
capa: exacta del registro de la KV int8 —`BLK`—, o aproximada como KV / bloques, a
0,2 %, sin `--kv-int8`; el `block_size` de `/metrics` es el del proceso de la API, 4 u
8, y no se usa), `uso GPU` (al menos 256 tokens generados y 5 muestras
por placa en prefill y en decode) y una fila por traza y rango: pasos por fase, 40 capas
por paso (corte en el `moe_sum`) y lo sin categoría por debajo del 2 %. Los resultados
de hoy en `datos/t/perfil/` (`perfil_base.json`, `categorias_base.json`, `trazas_base/`)
son el "antes": no se pisan; sus tablas con el análisis nuevo están en
`datos/t/perfil/antes_base/`.

Lados del paso en el perfil: `tronco` es el forward hasta el 40.º fin de capa (`moe_sum`
o, con `--suma-slots` y hasta 16 filas, `sk24bfs_ar_slots`); `fuera:` lo
que sigue del objetivo (HC final, lm_head, muestreo y aceptación) hasta
`_scatter_num_accepted_kernel`, el último kernel de `postprocess_sampled`; con mtpN y
dflash, lo que viene después es `borrador:` (`speculator.propose`: forward, lm_head y
muestreo del borrador, más las copias de entrada del paso siguiente que caen antes de su
anotación), con sus us, kernels, lanzamientos y grafos por paso aparte. Categorías que
conviene saber: el `fused_moe_kernel` de Triton es el MoE de la cabeza MTP (va con los
expertos); `_k_spec`, `_k_escribir_par` y `_k_meta_spec` son el GDN de la verificación;
`memset32` va uno por capa QSA y la sigmoide fusionada con el Marlin
(`marlin_gemm_mul_sigmoid`) es la compuerta de salida de la QSA, no la del compartido;
`flash_fwd` y `rotary_embedding` son la atención del borrador DFlash; `_gumbel_sample` y
`_resample` son muestreo (antes caían en el PLE por el patrón `ple_`).

Llaves del servidor: `pruebas_q4.py MODO --hc-sk --fondo` levanta vLLM con
`VLLM_Q4_HC_SK=1` (la hyper-connection por SK-40bbf + SK-41bfm, PLAN 4.1; la fila nombra la compuerta que escribe el modelo) y comprueba en
el registro del servidor que el modelo la tomó (fila `llave HC`; si dice `MAL`, corta).
El rechazo de un GatedResidual (`VLLM_Q4_HC_SK=1 pero ...`) nombra la clase, no la
capa, y la cabeza MTP también tiene 3 por rango: sin MTP un rechazo es `MAL`; con mtpN
es `MAL` si un rango tiene más de 3 y si no, `ok` con un aviso (no se sabe de quién).
La fila de `pruebas.tsv` sale con modo `MODO+hc_sk`. Sin la llave, el camino de siempre.
Con más filas de verificación (`num_speculative_tokens` + 1 del registro) que
`FILAS_SK41M` de `vllm/idiotsavant/hc_q4.py` (4; en un hc_q4 viejo, `FILAS_SK41`),
la fila sigue `ok` y avisa que la compuerta del tronco va por cuBLAS + `hc_silu` +
`hc_gate_mix` en la verificación (dflash: 8 filas; mtp2 con 3 filas ya va por
SK-41bfm): es el camino elegido, el modelo no lo escribe en el registro.

`pruebas_q4.py MODO --gemm-juntas --fondo` levanta vLLM con `VLLM_Q4_GEMM_JUNTAS=1`
(in_proj_ba dentro del Marlin de in_proj_qkvz e index_qk_proj dentro del de qkv_proj,
PLAN 4.3) y comprueba en el registro del servidor que los dos rangos juntaron todas las
capas (fila `llave GEMM`: GDN y QSA por rango contra `layer_types` del config, ningún "no se
juntan"; si dice `MAL`, corta). Con `--a8`, el registro de A8 nombra por rango los pares
que quedaron sin escala unificada (`sin unificar: N ...`, hoy la capa 0 GDN): la fila
espera esas capas menos (29 de 30) y un "no se juntan (input_global_scale distinto)"
por cada una; otro "no se juntan" sigue siendo `MAL`. Modo `MODO+gemm_juntas`; se puede sumar a `--hc-sk`.
La prueba de kernel (segundos, sin modelo) es
`tests/idiotsavant/test_gemm_juntas_q4.py`.

Las pruebas de kernel de la KV int8 (segundos, sin modelo) son
`tests/idiotsavant/test_sk47.py`, `tests/idiotsavant/test_sk45.py` y
`tests/idiotsavant/test_sk46.py` (sk45 partido en piezas: en CPU la emulación por piezas
contra sk45_emu; en la placa, los bits con cada TP). La conexión (en CPU, sin placa:
`CUDA_VISIBLE_DEVICES=`) es `tests/idiotsavant/test_kv_int8_q4_cpu.py`: piezas, `ek`
desde `k_norm` y su caché en disco, el spec de 516 B, las vistas de la híbrida y la fila
`llave KV int8` sobre registros armados.

`pruebas_q4.py MODO --kv-int8 --fondo` levanta vLLM con `VLLM_Q4_KV_INT8=1` (la KV de
las capas QSA en int8 con K y V rotadas, 516 B por token y cabeza; escribe sk47 y
atiende sk46; `vllm/models/qwen4_exp/nvidia/qsa_kv_int8.py`, `FORMATO_KV.md`) y
comprueba en el registro del servidor que los dos rangos la tomaron (fila
`llave KV int8`: cada rango ligó la KV int8 y fijó su `ek` en las 10 capas
`full_attention` del config, el mismo `ek` por capa en los dos rangos, ninguna
`QSA int8:`; con `mtpN`, también la capa del MTP, que lleva el mismo formato con su
propio `ek`; si dice `MAL`, corta). La fila `memoria KV` dice los tokens de KV que
reservó vLLM y el bloque de atención; las dos van a `pruebas.tsv` en toda corrida
(`kv_tokens`, `bloque_atencion`), así que la KV int8 se compara con lo medido contra
una corrida sin la llave. Modo `MODO+kv_int8`; se puede sumar a las otras llaves. El
`ek` de cada capa queda en `~/.cache/vllm/idiotsavant/qsa_kv_int8/` (clave: sha256 de
`k_norm.weight` y la versión del formato).

**SK-57 y SK-58, la atención QSA del prefill** (`VLLM_Q4_QSA_PREFILL_SK=1`, con la KV
int8; `atender_prefill` en `vllm/idiotsavant/qsa_kv_int8_q4.py`). Solo cuando sk46 iría
con P = 1 (T > `tokens_partidos`, 41 con 82 SMs): sk57_qsa_causal atiende las filas con
pos ≤ 2050 con la lista 0..pos (la que da el indexador ahí; 4 tokens por bloque, cada
tile de KV una vez) y sk58_qsa_prefill (sk46 con las direcciones resueltas al principio,
tiles de 32 y dos bloques por SM) las de pos > 2050 con la lista del indexador; si
`max_seq_len` ≤ 2051 el indexador escribe sus cachés pero no elige (salvo en la capa del
MTP, que siempre elige; un paso del MTP con `skip_topk` sigue por sk46). Mismos bits que
sk46. Pruebas de kernel (segundos, sin modelo): `tests/idiotsavant/test_sk57_sk58.py`
(CPU, sin candado: la selección del indexador portada es 0..pos hasta 2050, la
emulación `sk57_emu.py` contra sk45_emu, literales de sk46, shared, contrato `PTX-FP 0`
/ `SASS-FP 0` y sin derrames, con el toolkit) y `tests/idiotsavant/test_sk57_sk58_gpu.py`
(placa: la selección real del indexador, sk57 + sk58 contra sk46 P = 1 y la emulación en
un trozo mixto con uno y dos pedidos y filas de relleno, sk58 en los casos de sk45, y
dos trozos de 2048 tokens). La conexión (CPU) es
`tests/idiotsavant/test_qsa_prefill_q4_cpu.py`: el ruteo de `_run_qsa`, la llave
apagada igual que antes, la fila `llave QSA prefill` y el modelo chico.
Con menos filas causales que `VLLM_Q4_QSA_PREFILL_CORTE` (228, medido; cota de abajo
desde `max_seq_len`, exacta con un pedido) sk58 atiende todo el trozo y sk57 no se
lanza (mismos bits; las filas de pos < 0 quedan en cero).
`pruebas_q4.py MODO --qsa-prefill-sk --fondo` prende también `--kv-int8`; la fila
`llave QSA prefill` comprueba en los dos rangos la línea `[Q4 QSA prefill]` de cada capa
QSA (y la del MTP con `mtpN`). Modo `MODO+kv_int8+qsa_prefill_sk`.

**U de la QSA** (`union_qsa.py DIR`, CPU, sin placa): la unión de los grupos elegidos por
el indexador por bloque de 8, 16 y 32 filas vecinas y el factor de tráfico de un kernel
de prefill por unión, desde el volcado `sel_cCC.npy` (que todavía no se escribe; ver
ESTADO). Pruebas: `tests/idiotsavant/test_union_qsa.py`.

**SK-59, la conv corta de la PLE en decode y verificación** (`VLLM_Q4_PLE_CONV_SK=1`,
`--ple-conv-sk`, apagada; `vllm/idiotsavant/ple_conv_q4.py`). Un lanzamiento por paso
para 1 a 8 filas por pedido con la vuelta atrás de los rechazos (`num_accepted_tokens`);
el prefill sigue por torch; con más de 7 borradores o un lote mezclado es error.
Pruebas de kernel (segundos, sin modelo): `tests/idiotsavant/test_sk59.py` (CPU: la
emulación `sk59_emu.py` contra el camino de torch de `ple_layer.py` en decode y en
verificación, aceptar 0, 1, k y todas igual a pasos de una fila, árbol por camino,
contrato y sin derrames con el toolkit, errores del host, la fila del panel) y
`tests/idiotsavant/test_sk59_gpu.py` (placa: contra la emulación con D = 8192 en las dos
formas del estado, decode, árbol, y T filas = T pasos de una; con `-s`, `test_tiempos`
imprime una fila por T = 1, 2, 4, 8: µs por llamada de sk59 y del torch de hoy en un
grafo, un pedido, tibio). La fila `llave PLE conv`
comprueba en los dos rangos la línea `[Q4 PLE conv]` de cada capa con PLE y ningún error
de sk59. Modo `MODO+ple_conv_sk`.

**SK-90, la búsqueda de la tabla PLE en int4g32m** (`VLLM_Q4_PLE_INT4=1`, apagada;
`vllm/idiotsavant/ple_i4_q4.py`; copia de SK-51, que no cambia). Lee filas de 72 B
(DECISIONES fila 32) y entrega int8 [T, 16, 128] + S' [T, 16]; formato por cabeza como
argumento del lanzamiento; `padre` para el árbol. Conectada al unir (DECISIONES fila
37): con la llave (y el checkpoint con `ple_formato: int4g32m`) la búsqueda es SK-90,
con o sin `--ple-sk`, y devuelve int8 × S' en fp32 a la proyección en bf16; si SK-90
no sirve a la capa, error al armarla. La búsqueda de referencia en torch queda como
oráculo (`ple_i4_q4.ORACULO`, solo pruebas). SK-90 conectada en el modelo no se probó
en la placa (falta la tabla convertida). Pruebas de kernel (segundos,
sin modelo): `tests/idiotsavant/test_sk90.py` (CPU: la cuenta contra `int4g32m` del
simulador bit a bit, ids de lista y de árbol, rangos y suma, formato sin kernel,
constantes, contrato y sin derrames con el toolkit, host, modelo chico con la llave) y
`tests/idiotsavant/test_sk90_gpu.py` (placa: contra la emulación bit a bit, VRAM y UVA,
dos rangos, tipos de ids y contexto, padre de lista y de árbol).

**Dónde vive la tabla PLE int4g32m** (DECISIONES 62, `vllm/idiotsavant/ple_lugar_q4.py`;
SK-90 no cambia, solo a dónde apunta). Con `ple_en_ram` (lo de siempre) la RAM fijada
va con el tamaño justo (5,36 GiB por rango, no 8). `--ple-vram` (`VLLM_Q4_PLE_VRAM=1`,
prende `--ple-int4`): la tabla de cada rango en la VRAM de su placa, subida trozo por
trozo del checkpoint; filas `llave PLE4` (`placa` en los dos rangos) y `llave PLE VRAM`
(tokens de KV que dijo vLLM, `GPU KV cache size`, contra `max_model_len ×
max_num_seqs` de la línea de argumentos; sin tocar el motor, compartido con el 27B: si
no entra `max_model_len`, vLLM ya corta al arrancar); `RAM host` pide 12 GiB en vez de
20. `--ple-disco`
(`VLLM_Q4_PLE_DISCO=1`, **solo para probar, fuera de la candidata**): cada rango escribe
una vez sus filas en `datos/t/ple_disco/<huella>_<inicio>_<fin>_72.bin` (+ `.json`;
huella de `config.json` y de las cabeceras de los safetensors; con la misma huella se
reusa y se compara la primera y la última fila de cada trozo) y SK-90 lee ese archivo
mapeado sin fijar (HMM de la placa, lectura al azar); un hilo mide lo residente cada 2 s
y lo suelta pasado 1 GiB por rango. Fila `llave PLE disco` (dice que los tiempos de
prefill de esa corrida NO valen y lo residente). `--soltar-carga`
(`VLLM_Q4_SOLTAR_CARGA=1`): mientras corre `load_weights` del Qwen4, un hilo suyo
(`vllm/idiotsavant/carga_q4.py`) hace `DONTNEED` sobre los safetensors del checkpoint
cada segundo y una vez al final (sin tocar el iterador de vLLM); fila `llave soltar` (archivos y GiB por rango) y el pico en la fila
`scope`. La primera corrida con `--ple-disco`
escribe 2 × 5,36 GiB en el SSD (*estimado* 1–2 min más de carga). Pruebas: CPU
`lanzar_q4.py pruebas --tanda ple_lugar --cpu --fondo` (lugar y llaves, archivo plano
por trozos, cache y huella, hilo de la carga, filas del panel, carga del modelo chico con la
tabla en disco = en memoria bit a bit; más las de decisiones y huella del 27B; ~1–2 min
*estimado*); placa `lanzar_q4.py pruebas test_sk90_gpu.py --fondo` (SK-90 con la tabla
en VRAM, RAM fijada de torch, RAM fijada con el tamaño justo y disco: mismos bytes, también tras soltar las páginas y dentro de
un grafo CUDA; segundos).

**SK-51, la búsqueda de la tabla PLE en un kernel entero** (`VLLM_Q4_PLE_SK=1`,
`vllm/idiotsavant/ple_q4.py`, ANALISIS §15.12). Pruebas de kernel (segundos, sin
modelo): `tests/idiotsavant/test_sk51.py` en la placa (bit a bit contra la emulación y
contra `compute_ngram_ids` del fork, tabla fijada por UVA, grafo CUDA) y
`tests/idiotsavant/test_sk51_emu.py` en CPU (la emulación contra el fork, también
sobre `calib.eval.npy`). Tiempos aislados, fork contra SK-51 con 1, 8 y 2048 filas:
`PATH=/usr/local/cuda/bin:$PATH .venv/bin/python benchmarks/kernels/benchmark_ple_q4.py`
(11 s con 1 GiB de tabla fijada y 3,5 GB de RAM, medido el 2026-12-06; los dos pasaron
en la placa). La llave en la batería, `pruebas_q4.py MODO --ple-sk --fondo` (escrita,
sin correr con el modelo), levanta vLLM con `VLLM_Q4_PLE_SK=1` y valida en el
registro del servidor (fila `llave PLE`) que los dos rangos escribieron
`[SK-51] PLE <prefijo>.layers.1.ple por sk51: filas A-B de este rango` (el prefijo
no se miró en un registro real; los rangos salen de `_get_indices` de vLLM), con los rangos 0-80001792 y 80001792-160003584, y que no hay ningún
`VLLM_Q4_PLE_SK=1 pero`. Con `mtpN` y `dflash` vale lo mismo (en el código, el MTP y el
borrador no tienen PLE; no se vio en un registro). Si no, `MAL` y corta. Modo `MODO+ple_sk`; se puede sumar a las otras llaves.
La salida de la tabla es la misma, bit a bit, que sin la llave: la batería tiene que dar
la misma coherencia (el texto en greedy ya varía entre corridas sin la llave).

`pruebas_q4.py MODO --router-sk --fondo` levanta vLLM con `VLLM_Q4_ROUTER_SK=1` (el MoE
con el router SK-43bf y el experto compartido como experto 256 del mismo Marlin MoE,
PLAN 4.2) y comprueba en el registro del servidor que el modelo lo tomó (fila
`llave MoE`: el aviso `[PLAN 4.2] MoE por SK-43bf`, SK-91 cargado en los dos rangos y
ninguna capa del tronco por el MoE de vLLM; con `mtpN` y `--moe-generico`, la capa del
MTP por vLLM en los dos rangos, porque sus expertos son bf16; si dice `MAL`, corta).
Sin `--router-sk` el MoE del Qwen4 no carga: el de vLLM ordena por atomicAdd y no es
determinista (DECISIONES fila 41, «no lo uses para qwen4»). Para pedirlo a sabiendas,
`--moe-generico` (`VLLM_Q4_MOE_GENERICO=1`): aviso en el registro y fila
`llave MoE generico AVISO` en cada corrida que la lleve; no va con `--candidata`.
Recetas viejas sin `--router-sk` (los modos sobre `q4-w4` sin llaves, `mtpN`) cortan al
cargar con ese mensaje: se les suma `--router-sk` o, a sabiendas, `--moe-generico`.
La etapa `vllm` de `capas_q4.py` sirve `q4-w4` sin `--router-sk` y pone
`VLLM_Q4_MOE_GENERICO=1` explícito (su captura no compara bits entre pasadas). Modo `MODO+router_sk`; se puede sumar a las otras llaves. Las
pruebas de kernel (segundos, sin modelo) son `tests/idiotsavant/test_sk43bf.py` y
`tests/idiotsavant/test_moe_q4.py`.

`pruebas_q4.py dflash --tap-hc TAP --fondo` (solo con `dflash`; TAP es uno de
`TAPS_HC` de `vllm/idiotsavant/opciones.py`) sirve DFlash2 sin reentrenar pero con
`dflash_config.tap_hc = TAP`: arma `datos/t/q4-dflash2-TAP/` (el `config.json` del
original con esa clave y enlaces a `model.safetensors` y `README.md`; se rehace solo si
falta o si cambió el config de origen, clave en `.fuente`; `datos/q4-dflash2` no se
toca) y se lo pasa a `servir_q4.sh` por `BORRADOR`. La fila `llave tap` comprueba en el
registro del servidor que los dos rangos resolvieron ese tap (línea `[PN179] tap_hc=` de
`Qwen4ExpModel`) y que se cargó ese borrador; si no, `MAL` y corta. Modo
`dflash+tap_TAP`. Sin la llave el tap es el que declare el borrador (hoy ninguno:
`media`). Se puede sumar a las otras llaves.

**Toma `attn_in_next`** (la de SGLang, rama `qiaolin/qwen4-split-auxcap`, y del parche
de quant-mind: la entrada de la atención de las capas 20, 24, 28, 32 y 36, en bf16).
Con los ids que pide el runner (`target_layer_ids + 1`, `eagle3_utils.py`) es el mismo
tensor que `entrada` mientras la lectura de la HC es bf16; con `--hc-int8` (SK-55 en 1
fila, SK-81 de 1 a 16 con `--hc-a8`) `entrada` sale de la receta int8 en la
verificación y de la bf16 en el prefill, y `attn_in_next` la relee en bf16 desde el
residuo en toda T (`GatedResidual.lectura_bf16`: SK-40bbf + cuBLAS + SK-41bfm, solo en
las 5 capas de toma). Fila `toma attn`: por rango, la línea `[PN179] attn_in_next:` del
registro (HC int8 en N de 40 lecturas; con `--hc-int8` tiene que ser 40 de 40 y la toma
releída, sin la llave 0 y la servida; si no, `MAL` y corta). Comandos (escritos, sin
correr; con `--candidata`: la del 07-12, `q4-w4r368-ple4`, tanda B, lm_head int8rg):

    .venv/bin/python tools/idiotsavant/qwen4_looped/pruebas_q4.py dflash --candidata --tap-hc attn_in_next --exigir-limpio --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/pruebas_q4.py dflash --candidata --tap-hc entrada --exigir-limpio --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/verif_exacta_q4.py dflash --candidata --tap-hc attn_in_next --exigir-limpio --fondo

**DFlash2 en inglés** (DECISIONES fila 42, el dueño: "las pruebas de dflash2 hacelas
todas en ingles"). Con `dflash`, `pruebas_q4.py` y `verif_exacta_q4.py` usan los textos
de `textos_en_q4.py` (el mismo documento de diseño, el de calentamiento, los pedidos de
prosa y código, la coherencia y `COPIAS_LARGO` = 9 para el de ~10k) y suman la fila de
velocidad `funcion`: un pedido corto estilo HumanEval/MBPP sin el documento
(`merge_intervals`; columnas `pp_funcion`, `tg_funcion`, `tpp_funcion` en
`pruebas.tsv`): su `tpp` es la aceptación en código. Fila `textos` con el idioma y el
`reasoning_effort`. `--es` (solo dflash) corre la batería en castellano, como fila
aparte y opcional. `--esfuerzo low|high`: por defecto `high` con dflash (en
`pruebas_q4.py` y `verif_exacta_q4.py`, también con `--es`; DECISIONES fila 42: el dueño
codifica con thinking medio y el Qwen4 no tiene medio, así que alto) y `low` en base y
`mtpN` (los hashes de la candidata); la coherencia va siempre con `low`. La fila
`textos` dice siempre el nivel. El 2,41 de tokens por paso de ESTADO se midió con
`low`: no se compara con las corridas `high`. La batería va en greedy (para que
repita); `--muestreo ficha` (solo dflash, opcional) suma después la sección `ficha`:
los mismos pedidos de velocidad otra vez con el muestreo de la ficha oficial del Qwen4
con pensamiento (T=1.0, top_p 0,95, top_k 20, los de `pensar_q4.FICHA["pensando"]`) y
semilla fija 20261207: filas `muestreo` y `ficha` (tokens por paso, tg y hash por
pedido), columnas `muestreo`, `tpp_ficha_*`, `tg_ficha_*`, `hash_ficha_*`, y registro
con `+ficha`. Es la aceptación del uso real (en greedy hubo loops literales en el
pensamiento). Prueba CPU: `test_muestreo_ficha_va_en_el_pedido_y_en_la_fila`.
`--muestreo opencode` (solo dflash, opcional; registro con `+opencode`): después de la
batería greedy, de la de 10k y de las filas `agente` (que no cambian), el muestreo con
que se sirve por opencode, con semilla fija 20261208 (`PERFILES_OPENCODE` en
`pruebas_q4.py`, perfiles genéricos): `coder` (T 0,70, top_p 0,95, top_k 20, min_p 0,06,
presence 1,5, repetition 1,0, esfuerzo low), `coder_pp0` (lo mismo con presence 0: el
borrador no ve la penalización; separa su efecto del de la temperatura) y `primary` (T
0,35, top_p 0,95, top_k 20, min_p 0,08, presence 1,5, repetition 1,05, esfuerzo high, el
que `opencode_q4.MAPEO` da para medium). Cada perfil sobre el prompt de código (con el
esfuerzo del perfil: el de `coder` no es el de la greedy, que va en high) y los 3 de
agente (sus ids traen el esfuerzo con que se capturaron). Filas `opencode PERFIL CASO`
(tg, tok/paso, aceptación por posición, ms/paso, hash), `opencode repite` (coder sobre
código otra vez con la misma semilla: el hash tiene que dar igual) y, por prompt,
`opencode cmp CASO tok/paso greedy | coder | coder_pp0 | primary` y la de ms/paso. La
columna `muestreo` dice los perfiles y la semilla; las demás de `pruebas.tsv` no
cambian. Pruebas CPU: `test_perfiles_opencode_son_los_de_opencode_q4`,
`test_muestreo_opencode_filas_por_caso_repite_y_comparacion`. *Estimado*, sin correr:
~13.000 tokens con muestreo más 3 × 3 prefills de agente, unos 2–4 min más que la
corrida dflash sola. Columnas `idioma` y `esfuerzo` en
`pruebas.tsv`. Los hashes y números de dflash
anteriores (castellano) no se comparan con estos. Base y `mtpN` siguen en castellano
(los hashes de la candidata). Prueba CPU: `test_pruebas_q4.py` (`test_idioma_de_la_bateria`,
`test_usar_textos_y_volver`, `test_textos_en_largos` con el tokenizer real,
`test_esfuerzo_en_la_plantilla`, `test_esfuerzo_por_defecto_high_con_dflash`) y la combinada de la candidata con la toma:
`test_todas_las_llaves_q4_cpu.py::test_candidata_con_el_tap_attn_in_next` (tanda B, 1
y 8 filas). Fila 16 del TODO, en este orden y de a una corrida:

    .venv/bin/python tools/idiotsavant/qwen4_looped/lanzar_q4.py pruebas test_pruebas_q4.py test_todas_las_llaves_q4_cpu.py test_q4_taps.py --tanda decisiones --cpu --exigir-limpio --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/pruebas_q4.py dflash --candidata --tap-hc attn_in_next --exigir-limpio --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/verif_exacta_q4.py dflash --candidata --tap-hc attn_in_next --exigir-limpio --fondo

La segunda es el control (la misma toma leída por la HC int8 en la verificación): la
diferencia de tokens por paso entre las dos es lo que vale releer en bf16 (*estimado*
~0,1 ms por paso de 8 filas: 5 lecturas bf16 de ~23 us). Tiempo: como una corrida
`dflash` (arranque 2–5 min + batería ~3 min); `verif_exacta_q4.py` 12–15 min. Prueba
CPU: `tests/idiotsavant/test_q4_taps.py` (la toma contra transformers, la relectura con
una HC int8 falsa, `lectura_bf16` igual a `mix`) y `test_pruebas_q4.py`
(`test_revisar_attn_in_next`).

Offline (puerta G4, sin servidor; CPU o placa, con la referencia en torch): `taps.py`
vuelca también `attn_in_next` (igual a `entrada` en la referencia), `attn_in` (la
entrada de la atención de la misma capa) y `attn_in_next2` (la de dos capas después),
los controles de la tabla de quant-mind (3,26 / 2,04 / 1,99), y con `--a8`
`attn_in_next_a8` (la lectura con la receta w8a8h16 emulada); `evaluar_taps.py` termina
con una línea `orden:` de mayor a menor largo aceptado:

    .venv/bin/python tools/idiotsavant/qwen4_looped/taps.py --modelo DATOS/q4-bf16 --ple DATOS/q4-fp8 --ventanas DATOS/calib.eval.npy --trabajo DATOS/t/taps_t1 --salida DATOS/t/taps --a8
    .venv/bin/python tools/idiotsavant/qwen4_looped/evaluar_taps.py --borrador DATOS/q4-dflash2 --target DATOS/q4-bf16 --taps DATOS/t/taps --salida DATOS/t/taps_g4

(sin correr; `taps.py` y `evaluar_taps.py` todavía no tienen `--fondo` ni fila en el
panel: antes de correrlos hay que agregárselo con `panel_q4.py`.)

`pruebas_q4.py MODO --ar-moe-i8 --fondo` levanta vLLM con `VLLM_Q4_AR_MOE_I8=1` (la
suma entre placas de la salida del MoE fuera del runner, por P2P con SK-24bf: int8 por
grupo de 64 desde 64 filas, bf16 exacta abajo; `vllm/idiotsavant/ar_q4.py`) y comprueba
en el registro del servidor que los dos rangos la tomaron (fila `llave AR MoE`: el P2P
armado en los dos rangos con todas las capas MoE del config, la primera suma int8 en
los dos, ningún "no se puede" ni "desactivado" y, con `mtpN`, la capa del MTP
excluida en los dos rangos: su suma sigue en el runner; si dice `MAL`, corta). Modo
`MODO+ar_moe_i8`; se puede sumar a `--router-sk` (moe_q4 deja la suma al decoder). El prefill que mide es
el `pp` de la batería (documento + pedido, ~1.500 tokens). La prueba de kernel (dos
placas, segundos, sin modelo) es `tests/idiotsavant/test_ar_q4.py`; los tiempos
aislados, `benchmarks/kernels/benchmark_ar_q4.py`; el error contra la atención sobre
las capturas de `capas_q4` (CPU), `tools/idiotsavant/qwen4_looped/error_ar_moe.py`.

**SK-70, el GDN en decode sin rellenos y en un kernel** (`VLLM_Q4_GDN_SIN_CEROS=1`,
`VLLM_Q4_GDN_SK70=1`, `vllm/idiotsavant/gdn_sk70_q4.py`; las dos prenden
`--gemm-juntas`). Por capa GDN y paso de decode (un token, sin especular) hoy corren
cinco lanzamientos entre el Marlin de in_proj y el de out_proj: dos rellenos con ceros
de la salida (el `torch.zeros` del forward y el `zero_` de PN163) y tres Triton (conv,
recurrencia, norma). `--gdn-sin-ceros` deja los tres Triton con los mismos argumentos y
saca los rellenos (bit a bit: la batería tiene que dar la misma coherencia);
`--gdn-sk70` hace los cinco en uno (`sk70_gdn_decode1.cu`; no es bit a bit: otras
funciones de exp y 1/sqrt, otro orden de sumas y la conv con productos fp32, Triton los
redondea a bf16). Con `--a8` la capa 0 no se junta y sigue como siempre. Pruebas en
CPU (segundos): `test_sk70_emu.py` (la emulación contra la cuenta en fp64 de la cadena
de hoy, 1 y 64 pasos, y el fuente compilado para CPU con el emulador de warp bit a bit
contra la emulación en tres órdenes de bloques), `test_gdn_sk70_q4_cpu.py` (a qué
camino va cada paso, las vistas, sin relleno, los pasos del estado SD; el modelo chico
con las llaves) y `test_llave_gdn_q4.py`. En la placa (segundos, sin modelo; escrita,
sin correr): `tests/idiotsavant/test_sk70.py -s` (bit a bit contra la emulación, contra
los tres Triton en 32 pasos con la cota de `COTAS` sin medir todavía, grafo CUDA, y
microsegundos por capa de SK-70 contra Triton + 2 rellenos). La llave en la batería:
`pruebas_q4.py base [LLAVES] --gdn-sin-ceros --fondo` o `--gdn-sk70` (escritas, sin
correr); la fila `llave GDN` (`llave_gdn_q4.py`) pide en los dos rangos
`[SK-70] GDN decode: N capas sin rellenos, M por sk70_gdn_decode1, S sin juntar` con
N + S = 30, S <= 1 y M = N con `--gdn-sk70` (0 sin ella), y ningún
`VLLM_Q4_GDN_SK70=1 pero`; si no, `MAL` y corta. Modos `MODO+gdn_sin_ceros` y
`MODO+gdn_sk70`. Con `--gdn-sk70` correr también `--kl` contra la corrida sin la llave
(la cuenta cambia).

**SK-71, el GDN con 1 a 8 filas por pedido** (verificación de DFlash2 en cadena o en
árbol; T = 1 es el decode de siempre; `sk71_gdn_verif.cu`, especificación
`tools/idiotsavant/qwen4_looped/sk71_emu.py`; `VLLM_Q4_GDN_SK71=1`, llave
`--gdn-sk71`, prende `--gemm-juntas`, excluye `--gdn-sk70`). Con la llave, el decode de
1 fila (hasta 16 pedidos) va por el cuerpo de SK-70 sobre las columnas 0..2 del estado
de la conv y la verificación en cadena por SK-71; con `--a8` y además
`VLLM_Q4_GDN_SK71_Q8=1` (apagada: medido, pierde con T = 8), SK-71 escribe la entrada
int8 rotada de out_proj (la cuenta de SK-42bf, bit a bit; out_proj ya no lanza SK-42bf
y el decode de 1 fila va por SK-71); mismos números;
lo que no cubre es error, no Triton: al cargar (más de 8 filas por pedido, árbol, caché
de prefijos en modo align, `--max-num-seqs` > 1 especulando, PN122 apagado,
`gdn_decode_kernel` no cuda) y en el paso (verificación mezclada con prefill, estado de
la conv que no es de K + 3 columnas, más de K + 1 filas, varios pedidos con T distinto
de K + 1). Un pedido especulativo trae de 1 a K + 1 filas (DECISIONES fila 47): el
decode sin borradores que PN122 manda por el camino especulativo con el runner V2 (1
fila, lo que mató el arranque dflash del 08-12 en el calentamiento) y los borradores
recortados. Prueba (en inglés, DFlash2): `lanzar_q4.py pruebas
test_sk71_variable_rows.py --fondo` (placa y CPU; con `--cpu`, solo la parte de CPU):
la emulación con T = 1, 2, 3, 4, 5 y 8 mezclados y 0..T−1 aceptados igual bit a bit a
pasos de 1 fila; el kernel sin cambios bit a bit contra la emulación en ese calendario
y con dos pedidos de T distinto en un lanzamiento; el despacho con 1, 3 y 8 filas y los
errores de lo que no cubre. *Estimado* ~20 s. Prefill sigue por el camino de siempre. En CPU (~2,5 min por el emulador de warp): `test_sk71_emu.py` (verificar
T filas da bit a bit lo de T pasos de 1 fila con 0, 1, k y todos aceptados, T = 2, 4,
8; dos pedidos alternados y relleno; cada camino de un árbol de 8 igual a la cadena; T =
1 igual a sk70; y el fuente del kernel compilado en CPU bit a bit contra la emulación en
cadena, T = 1 y árbol) y `test_formas_q4.py` (la línea `// FORMA` de SK-70 y SK-71
contra el TP de `servir_q4.sh`, el config del candidato y las filas de `base` y
`dflash`). En la placa (segundos, sin modelo; escrita, sin correr):
`tests/idiotsavant/test_sk71.py -s` (bit a bit contra la emulación en cadena con
rechazos, T = 1 y árbol; grafo CUDA; fila de microsegundos por capa con T = 1, 2, 4, 8
contra lo de hoy: conv spec de Triton + `_k_spec` y cinta de PN122 + norma + relleno, y
SK-70 con T = 1 al lado para decidir si se retira). El cableado en CPU:
`test_gdn_sk70_q4_cpu.py` (argumentos del lanzamiento en verificación y en decode, los
errores del paso y de la carga) y `test_llave_gdn_q4.py`. La llave en la batería
(escrita, sin correr): `pruebas_q4.py dflash [LLAVES] --gdn-sk71 --fondo` y
`pruebas_q4.py base [LLAVES] --gdn-sk71 --fondo`; la fila `llave GDN` pide en los dos
rangos `[SK-71] GDN: N capas por sk71_gdn_verif con T filas por pedido, S sin juntar`
con N + S = 30 y S <= 1, al menos un `[SK-71] paso de n pedidos con T=T filas` (se
anota la primera vez que se ve una forma, también al capturar los grafos: dice que la
forma pasó por SK-71, no cuántas veces corrió) y ningún `VLLM_Q4_GDN_SK71=1 pero`; si
no, `MAL` y corta. Modo `MODO+gdn_sk71`. Con dflash, el candidato rotado (`--a8`) no se
probó nunca (ver "W4A8"): correrlo con la configuración del perfil dflash del 06-12.

**W4A8 del checkpoint rotado** (`VLLM_Q4_A8=1`, `vllm/idiotsavant/a8_q4.py`, ESTADO
"W4A8"): sirve `datos/q4-w4r` con la entrada de cada lineal int4 y de los expertos
rotada e int8 por token (SK-42bf, SK-42bfr, SK-23bf; Marlin W4A8). Pide
`VLLM_Q4_ROUTER_SK=1`; con `VLLM_Q4_GEMM_JUNTAS=1` la capa 0 queda sin juntar (su
in_proj_ba no comparte escala global con qkvz). Pruebas de kernel (segundos, sin
modelo), en este orden: `tests/idiotsavant/test_sk42bf.py` (bit a bit contra la
emulación, grafo CUDA) y `tests/idiotsavant/test_a8_q4.py` (lineal densa, GEMM juntas
en int8 y MoE A8 contra la cuenta en float; imprime los errores con `-s`). Antes de
cada arranque del modelo que cambie la carga: `tests/idiotsavant/test_a8_q4_carga.py`
(las dos placas, ~30 s): carga de vLLM de punta a punta (config de servir_q4.sh con 4
capas y sin PLE, `initialize_model`, `load_weights` de capa_00..03, el
`process_weights_after_loading` con al_cargar y las GEMM juntas) y cada lineal int8 y
el MoE de las 4 capas contra el checkpoint; no cubre embeddings, lm_head, HC,
atención, GDN, PLE, MTP ni la captura de grafos. En CPU:
`test_sk42bf_emu.py` (emulación contra la simulación y contra los pesos reales de
q4-w4r), `test_a8_q4_cpu.py` (validación del config, a quién le toca int8, el gancho
de `marlin_utils.py` igual al de siempre con la llave apagada) y
`test_llave_a8_q4.py`. La llave en la batería es `pruebas_q4.py base --router-sk --gemm-juntas --a8 --fondo`
(escrita, sin correr): `--a8` pone `MODELO=datos/q4-w4r368` (`servir_q4.sh` sirve
`${MODELO:-datos/q4-w4}`), prende también `--router-sk` y revisa con
`tools/idiotsavant/qwen4_looped/llave_a8_q4.py` (fila `llave A8`: q4-w4r servido,
validado en los dos rangos, lineales por familia contra `layer_types` —30 GDN, 10 QSA,
40 MoE—, el int8 y el MoE A8 corrieron en los dos; si no, `MAL` y corta). Modo
`MODO+router_sk+a8` (las llaves en el orden de `llaves_q4.py`). Con `base` y `dflash` (desde el 07-12; antes solo `base` porque con `dflash` no se había probado, sin otra razón escrita): con `mtpN` falta un `q4-w4r-mtp` (el tronco rotado y la cabeza MTP bf16). Las combinaciones que no se sirven cortan en `llaves_q4.validar`, antes del panel; `test_pruebas_q4.py::test_el_comando_con_la_candidata_se_acepta` arma cada comando de la candidata con el parser real. (Corrección 07-12: el residuo del tronco NO está rotado en `q4-w4r368`: `residual_rotation` es `entrada_q4` con `"hc": "bf16"`, la rotación va plegada en los pesos de cada lineal y SK-42bf rota su entrada adentro; la toma del borrador, la lectura de la HC, sale sin rotar y no hay que des-rotar nada.)

**GEMV W4A8 de decode** (`VLLM_Q4_GEMV=1`, `--gemv`, `vllm/idiotsavant/gemv_q4.py`,
SK-60, ESTADO "SK-60"): con A8, las lineales del tronco con 1 a 16 filas por un GEMV
entero sobre los mismos pesos de Marlin (con 1 o 2 filas la rotación de SK-42bf va
adentro, un lanzamiento; con 3 a 16, SK-42bf antes); con más filas, SK-42bf + Marlin
como sin la llave. Una lineal que SK-60 no sirve es error de carga (fila `MAL`).
Orden: `ptx_sin_fp.py sk60_gemv_w4a8.cu --estricto` y las pruebas de CPU (sin placa),
después `test_sk60.py` y `tiempos_q4.py --solo sk60` (placa, segundos). La llave en la
batería es `pruebas_q4.py base --router-sk --gemm-juntas --a8 --gemv --fondo` (escrita,
sin correr; modo `base+router_sk+gemm_juntas+a8+gemv`): fila `llave GEMV` (con
`llave_gemv_q4.py`): en los dos rangos in_proj_qkvz, out_proj, qkv_proj y o_proj de
todas las capas por SK-60 y el primer SK-60 de 1 fila corrido; si no, `MAL` y corta.

**Compuerta de la QSA en un lanzamiento** (`VLLM_Q4_QSA_SIG=1`, `--qsa-sig`,
`vllm/idiotsavant/sig_q4.py`, SK-61bf, ESTADO "SK-61bf"): con A8, `attn * sigmoid(gate)`
y SK-42bf de o_proj en un kernel; o_proj sigue con el mismo Marlin W4A8 y la misma suma.
Una capa QSA del tronco que SK-61bf no sirve es error de carga (fila `MAL`). Orden:
`ptx_sin_fp.py sk61bf_sig_had_q8.cu --estricto` y las pruebas de CPU (sin placa),
después `test_sk61bf.py` (placa, segundos). La llave en la batería es `pruebas_q4.py
base --router-sk --a8 --qsa-sig --fondo` (escrita, sin correr; modo
`base+router_sk+a8+qsa_sig`): fila `llave QSA sig` (con `llave_qsa_sig_q4.py`): en los
dos rangos las 10 capas QSA marcadas y la primera compuerta por SK-61bf corrida; si no,
`MAL` y corta.

## RSI sin supervisión (`rsi_q4.py`)

Qué es cada etapa, requisitos y cómo leer el resumen: `RSI.md`. Acá, lo de esta
máquina.

**Preparar una vez.** Copiar `tools/idiotsavant/qwen4_looped/rsi/rsi.toml.ejemplo` a un
archivo propio (fuera de git) y completar `[hardware]` (`ram_gib`) y `[servidor]`:

- `tipo = "propio"`: el script levanta y baja `servir_q4.sh` (el engine del
  orquestador tiene que estar ABAJO todo el tiempo).
- `tipo = "engine"`: usa el engine `qwen4 35b-idiotsavant`: `url` = su dirección
  local en el host (`http://127.0.0.1:8360`), `nombre_servido` =
  `qwen4_35b_a3b_idiotSavant_sm_86`, `subir = ["ai", "up", "qwen4",
  "35b-idiotsavant"]`, `bajar = ["ai", "down", "qwen4", "35b-idiotsavant"]`,
  `env_engine` = el `.env` de la carpeta del compose del engine, `variable_puntero =
  "Q4_MODELO"`, `clave_env = "VLLM_API_KEY"` y `clave_archivo` = ese mismo `.env`. A
  mano, una sola vez: en ese `.env`, `Q4_MODELO=DATOS/t/rsi/NOMBRE/actual` (ruta
  absoluta; `chequear` dice la exacta). El script mueve el enlace `actual` al modelo
  de cada etapa y recrea el engine; la clave se lee al correr y no se escribe en
  ningún lado.

**Los tres comandos** (desde `vllm-idiotsavant`):

    .venv/bin/python tools/idiotsavant/qwen4_looped/lanzar_q4.py herramienta rsi --fondo -- chequear NOMBRE --config RSI.toml
    .venv/bin/python tools/idiotsavant/qwen4_looped/lanzar_q4.py herramienta rsi --fondo -- estimar NOMBRE --config RSI.toml
    .venv/bin/python tools/idiotsavant/qwen4_looped/rsi_q4.py correr NOMBRE --config RSI.toml --vueltas 3 --fondo

`chequear` no cambia nada: una fila por cosa (`FALTA ...` con el comando para
conseguirla, disco, RAM, placa, pruebas del panel vivas, rama, modelos, hardware y la
cuenta del entrenador, servidor, puntero y clave del engine). `estimar`: sesiones,
horas medidas y disco por etapa. `correr` toma el candado de la placa (espera su turno
si hay una prueba del panel) y corre solo: baja filas e imágenes con el operador,
valida las tareas y hace las vueltas. `--permitir-limpiar` deja al operador borrar lo
regenerable de vueltas ya superadas cuando falta disco; sin la opción no borra nada.

**Qué mirar en `/testspane`.** La fila de estado se reescribe: `vNN i/9 ETAPA` y
`hechos/total; resta X h` (medido en esta corrida a partir de la segunda vuelta). Una
fila por etapa cerrada (`vNN i/9 ETAPA ok  ...` con numerador/denominador), las del
operador (`operador NN ok|NO ORDEN ARG: resultado`), y al final `rsi parada fin|MAL
CÓDIGO: motivo | qué hacer: ...`. Al cerrar cada vuelta: `resumen.md` (tabla y por
tarea apartada) e `informe_q4.md` (opinión del modelo, no decide nada) en
`datos/t/rsi/NOMBRE/`. `rsi_q4.py estado NOMBRE` y `rsi_q4.py resumen NOMBRE` (por
`lanzar_q4.py herramienta rsi --fondo -- ...`) los muestran.

**Parar limpio.** Matar el proceso de `correr` (su scope de systemd). Todo lo escrito
queda entero (cada archivo se escribe al lado y se renombra); con el servidor propio,
vLLM baja con el proceso; con el engine, volver a subirlo a mano si quedó abajo
(`ai up qwen4 35b-idiotsavant`). Con el servidor abajo (entrenar, cuantizar) no hay
operador: si algo falla ahí, el script para con el motivo y, con el engine, lo deja
arriba con el modelo vigente.

**Retomar.** El mismo `correr NOMBRE --fondo` (sin `--config`: la corrida ya tiene la
suya). Retoma en la etapa que quedó abierta; lo que ya estaba hecho dentro de la etapa
no se rehace. `--desde ETAPA` rehace desde esa etapa de la vuelta en curso (los
registros viejos quedan como `.anterior`); `--hasta ETAPA` para al cerrarla.

**Ante cada parada** la fila final y `estado.json` dicen el código, el motivo y qué
hacer (`QUE_HACER` de `rsi_q4.py`, la misma lista que `RSI.md`). `NO_MEJORA` y
`TOPE_VUELTAS` son finales normales: el modelo vigente es el de la última vuelta
adoptada (`estado`, línea `linaje`).

## Candado de la GPU

Una sola cosa por vez en las placas. `pruebas_q4.py`, `perfil_q4.py` (menos `analizar` y
`kernels`), `tiempos_q4.py` y `capas_q4.py todo` toman el candado
(`tools/idiotsavant/qwen4_looped/candado_gpu.py`) antes de mirar las placas y lo tienen
hasta que termina el proceso, después de bajar vLLM. Es un `flock` sobre
`datos/t/gpu.lock` del proyecto, el mismo desde el fork y desde cualquier worktree
(otra ruta con `Q4_GPU_CANDADO`); si el dueño muere, el sistema lo suelta. Adentro queda
el dueño: nombre, pid y desde cuándo (`cat datos/t/gpu.lock`).

- **Tomado por otro**: con `--fondo` sale al lanzar con `no se arranca: la GPU la tiene
  …`; sin `--fondo`, fila `candado MAL la GPU la tiene …` y no arranca. Si está libre, fila
  `candado ok` con la ruta y el pid.
- **Placas**: sigue la fila `placas` (procesos de cómputo en NVML; ahora también en
  `pruebas_q4.py`, salvo con `--ya-arriba`, y en `capas_q4.py todo`): el candado no ve
  un proceso que no lo pidió.
- **Tests de kernels** (`tests/idiotsavant/conftest.py`): el test de un módulo que
  importa torch y nombra cuda (o con la marca `gpu`) pide el candado sin esperar; si lo
  tiene otro, da error enseguida con `no se corre: la GPU la tiene …` y no corre. Los de
  CPU corren igual. El conftest se carga con **`--confcutdir=tests/idiotsavant`**, no
  con `--noconftest`: `--noconftest` lo apaga y el test corre sin candado.
- **Hijos del dueño**: `tiempos_q4.py` corre pytest con el candado tomado; el dueño deja
  su pid en `Q4_GPU_CANDADO_PID` y el hijo que lo ve en el candado sigue.
- **Memoria** (el candado cubre las placas, no la RAM): después de la fila `candado`, la
  fila `memoria` corta si anda otro trabajo pesado nuestro: un scope de usuario con
  `MemoryMax` (la convención de los trabajos de CPU: `systemd-run --user --scope -p
  MemoryMax=16G ...`) o un proceso del usuario con más de 4 GiB residentes. Con `--fondo`
  sale ya al lanzar. La carga del modelo lleva su cgroup a ~45 GiB (la tabla PLE fijada,
  ~19 GiB entre los dos rangos, más la caché de página del checkpoint de 39 GB) y el
  06-12 systemd-oomd mató por presión toda la sesión de tmux con la batería adentro.
- **Scope propio**: `--fondo` (en `panel_q4.al_fondo`, para pruebas, perfil, tiempos y
  capas) relanza dentro de `systemd-run --user --scope --unit=q4-REGISTRO-HHMMSS.scope`
  (mismo pid, mismos registros): si hay presión, oomd mata la prueba y no la sesión que
  la lanzó. `Q4_SIN_SCOPE=1` lo apaga. `pruebas_q4.py` anota la fila `scope` con vLLM
  arriba y antes de bajarlo: GiB del scope (anon y archivos, y de estos los mapeados y
  shmem), pico y presión.
- **Caché del checkpoint**: con vLLM arriba, `pruebas_q4.py` hace
  `posix_fadvise(DONTNEED)` sobre los `*.safetensors` del checkpoint servido (el
  `model_tag` del registro de vLLM; y del borrador con `--tap-hc`): fila `cache` y otra
  fila `scope` "tras soltar la cache". vLLM ya los copió a las placas y a la RAM fijada
  y no los deja mapeados (`safe_open` por archivo en la carga); suelta solo páginas
  limpias sin mapear, así que lo que diga `mapeados` queda. Nunca corta.
- **KL ya guardada**: si una corrida `--kl` muere después de guardar
  `datos/t/kl/servido_CONFIG.npz`, `kl_servido_q4.py datos/t/kl/servido_CONFIG.npz
  --modo CONFIG --commit COMMIT --sim hc_d1_bf16 hc_fp_bf16` la valida (ventanas,
  formas, orden) y escribe las mismas filas en `kl_servido.tsv`, sin GPU.
- **Agujero conocido**: vLLM no hereda el candado. Si la batería muere de golpe y deja
  el servidor huérfano, el candado queda libre con las placas ocupadas; ahí ataja la
  fila `placas`.

## Cómo se sigue

- **`/testspane`** (extensión `testspane` del CLI): una pestaña por prueba (teclas 1 a 9)
  con su estado (● corriendo, ✓ terminada, ✗ falló, ? sin noticias hace más de 30 s),
  una barra contra el tope de la fase en curso, lo que está haciendo y la tabla de
  resultados. Debajo del prompt, la línea de estado resume las que están corriendo.
- **En una terminal sin `--fondo`**: una sola línea que se reescribe.
- **Archivos**: la tabla entera en `datos/t/avance_CONFIG.log` (CONFIG = modo, llaves y
  tap, como la columna `modo` de `pruebas.tsv`: dos corridas con el mismo modo y
  distintas llaves no se pisan) (`datos/t/capas/testspane.log`
  para el análisis), la salida cruda del proceso al lado con `.salida`, y el estado que
  lee la extensión en `datos/t/estado/`.

## Topes

- **Arranque de vLLM: 5 min.** Si vLLM muere al cargar, la prueba termina mostrando el
  final de su registro (`datos/t/servidor_CONFIG.log`); si no respondió en 5 min, lo da por
  colgado, lo baja y avisa.
- **Batería: 30 s, contados desde que vLLM respondió.** Lo que no entra se corta y el
  pedido en curso se mide con lo que llegó.
- **Velocidad 10k: 60 s** (`--segundos-largo`), después de la batería.
- **Si algo falla** (vLLM muere al arrancar, una llave no llega, el servidor se cae a
  mitad), la última fila es `fallo MAL` con el motivo y la última línea de error de
  `datos/t/servidor_CONFIG.log`: `/testspane` la marca ✗ y no se escribe fila en
  `pruebas.tsv`.
- **Capa por capa:** 8 min la captura en vLLM, 10 min cada referencia, 5 min la
  comparación.

## Qué mide la batería

La batería, en ese orden: coherencia (3 preguntas con respuesta conocida), velocidad
(prompt de ~1.500 tokens, prosa y código: pp y tg del stream), consistencia (relee 300
tokens de la prosa con prefill y cuenta los que no son el argmax por más de 0,5 nats:
sin especular da ~2 de 100; un decode o una verificación rotos dan varias veces más) y,
si hay especulación, aceptación por posición. Después, la velocidad con contexto
largo: el documento 7 veces y el pedido de prosa (~9.900 tokens, unos 5 trozos de
2048; el largo se valida contra 9.500 antes de levantar vLLM y si no da, corta). Va
primero un pedido de calentamiento del mismo largo que no se mide (el primer pedido
largo después de arrancar sale lento y errático; la fila dice cuánto tardó) y después
el medido: pp sobre el prompt entero y tg de 256 tokens con ese contexto (fila
`velocidad 10k`: tokens de prompt y generados con ok/MAL). Va al final para no tocar
las métricas de especulación ni las filas de siempre. Cada corrida suma una fila a
`datos/t/pruebas.tsv` (columnas `pp_10k` y `tg_10k` al final desde el 06-12; las filas
anteriores no las tienen); los números que van a PRUEBAS_GPU salen de ahí.

**El pp de ~1.500 tokens** (prosa y código) también va calentado desde el 07-12: antes
de cada pedido medido, uno sin medir con `max_tokens` 1 y **otro contenido del mismo
largo exacto en tokens** (`DOCUMENTO_CALENTAR`, otro documento de diseño en
castellano, recortado por `mismo_largo`; para el de 10k, ese documento 7 veces). Así el
medido no hereda nada de haber visto sus propios ids (las filas de la tabla PLE en la
RAM del host son por 2 y 3-grama; comparte con el medido ~23 % de los 2-gramas y ~14 %
de los 3-gramas a 1,5k, ~27 / 17 % a 10k: castellano, markdown y plantilla). El
servidor va con `--no-enable-prefix-caching` (lo cuida
`test_el_servidor_va_sin_cache_de_prefijos`). La fila de velocidad dice cuánto tardó el
calentamiento (antes del pp: el panel corta a 140 caracteres), `calentamiento_1k5`
guarda esos segundos (prosa/código) y `pp_calentamiento` el pp del calentamiento
(prosa/código/10k): el primer pedido de cada largo, con contenido nuevo. Del 07-12 hubo
una corrida (2899245fbe) que calentaba con el mismo prompt: su `pp_calentamiento` está
vacío. **Las filas
anteriores (columna vacía) se midieron en frío y su `pp_prosa`/`pp_codigo` no sirven
para comparar**: con la misma configuración salió ~2.800–3.400 en unas corridas y
~4.300–6.000 en otras (06-12 21:00 contra 21:45; 07-12 12:29 contra 12:35), mientras
`pp_10k` no se movió. Pruebas CPU: `test_bateria_calienta_cada_pedido_de_velocidad_con_otro_prompt_del_mismo_largo`, `test_velocidad_larga_suma_el_pp_de_su_calentamiento` y `test_el_calentamiento_tiene_otro_contenido_y_el_mismo_largo` (este con el tokenizer de `datos/`)
en `tests/idiotsavant/test_pruebas_q4.py`.

**Largos nuevos** (desde el 07-12, después de la de 10k): con calentamiento de otro
contenido el primer pedido de cada largo seguía pagando ~0,1 s más (0,29 contra
0,175 s a 1,5k; también el de código, 1506, después de prosa con 1502). La fila
`largos nuevos` pide una sola vez y sin calentar un prompt de cada largo de
`LARGOS_NUEVOS` (1403, 1611 y 1789 tokens, ninguno pedido antes en la sesión: prosa
1502, código 1506, la relectura de la consistencia 1802, trozos de 10k 2048 y 1697;
lo cuida el test con el tokenizer) y después el de 1403 otra vez, todos con
`max_tokens` 1, y da el pp de cada uno; `pp_largos_nuevos` (columna al final) lo guarda
como `1403/1611/1789/1403 otra vez`. Si los tres primeros salen como el calentamiento y
la repetición como el medido, el costo es por largo exacto y el prefill corto de uso
real es el del primer pedido, no el calentado. Pruebas CPU:
`test_largos_nuevos_un_pedido_por_largo_sin_calentar_y_el_primero_otra_vez`.

**Fila `jit`** (al final de la batería): las compilaciones y autotunes de kernels que
el monitor de vLLM (`vllm/utils/jit_monitor.py`) vio después del arranque, por kernel.
Por defecto el monitor avisa **una vez por kernel** (`warning_once`): una
recompilación del mismo kernel para otro largo no se ve. Con
`pruebas_q4.py MODO … --jit-detalle --fondo` el servidor va con
`--jit-monitor-verbose`: avisa cada compilación, con sus constantes y firma, en el
registro del servidor (`datos/t/servidor_CONFIG.log`), y la fila cuenta cada una. Prueba
CPU: `test_revisar_jit_cuenta_por_kernel`.

**Por pedido medido** (prosa, código y 10k) se lee `/metrics` antes y después de ese
pedido solo: la fila dice sus tokens por paso (1 sin especular), su aceptación por
posición y `ms/paso` = 1000 · tokens por paso / tg, lo que tarda un paso del modelo.
Con especulación el tg depende de cuánto se acepta, y eso cambia con el texto: el
decode es greedy pero cualquier cambio numérico da vuelta un empate (las tres mtp2
del 06-12 aceptaron 0,72, 0,69 y 0,81). Para comparar llaves con mtpN o dflash se
usa `ms_paso`, no `tg`. `hash_prosa` y `hash_codigo` (sha1 de los primeros 300 ids
generados) dicen si dos corridas generaron el mismo texto: con el mismo hash, la
aceptación tiene que ser la misma. Columnas nuevas al final de `pruebas.tsv`:
`tpp_prosa ms_paso_prosa tpp_codigo ms_paso_codigo tpp_10k ms_paso_10k hash_prosa
hash_codigo`; las de toda la batería (`tokens_por_paso`, `aceptacion_pos`) siguen
igual. La 10k quedaba fuera de la ventana de especulación de la batería; ahora tiene
la suya. Las cuentas se prueban en CPU con `tests/idiotsavant/test_pruebas_q4.py`.

## Cachés

Cachés: torch.compile y los grafos de vLLM (`~/.cache/vllm`), los kernels Triton
(`~/.triton/cache`) y el JIT de FlashInfer (`~/.cache/flashinfer`) quedan en el disco
entre arranques; el guion los fija. Con la misma config y el mismo código, el segundo
arranque no recompila; si el código cambió, el registro dice "Source code has changed"
y recompila una vez (~20 s). Cambiar un archivo que entra en el grafo compilado (modelo,
capas) invalida solo esa compilación. Si un día se sirve en contenedor, se montan esos
mismos directorios.

## Reglas de uso

- Una corrida por cambio. No encadenar arranques del modelo sin avisarle al dueño.
- Los números que se anotan en `PRUEBAS_GPU.md` salen de `datos/t/pruebas.tsv` o de
  `datos/t/capas/capas.json`, con lo medido y nada más. Una falla se copia tal cual sale.
- Los tests de kernels (pytest de `tests/idiotsavant/`) no levantan el modelo pero
  también van por el panel: `lanzar_q4.py pruebas ARCHIVO --fondo` (toma el candado de
  la GPU; ver "Candado de la GPU"); los de CPU con `--cpu`.
