# DFlash2-plus

Plan de mejoras al borrador DFlash2 del Qwen4. Nombre puesto por el dueño el
2026-12-15. Reúne el rediseño conversado ese día y absorbe el «borrador vivo» (la capa
entrenada en vivo), que pasa a ser una de sus etapas, casi la última.

Meta: subir los tokens aceptados por paso en trabajo de código con agentes, en
proyectos largos (días), sin cambiar la distribución de salida del modelo.

## Diagnóstico de partida (medido el 2026-12-15, 7 posiciones)

- Cerca del 30 % de los rechazos tienen la palabra correcta fuera de los 16 candidatos
  (pensamiento 29,9 %, respuesta 29,6 %, herramienta 30,9 %; 20 mil rechazos de la
  sesión del RPG). De esos, la mitad estaba entre los puestos 17 y 100; 3–8 % más
  allá del 1.000.
- En pensamiento la fracción crece con la posición: 20 % en la primera, 37–41 % de la
  tercera a la sexta.
- Meter la palabra en la lista no alcanza: lo que se recupera es la probabilidad que
  el borrador le dé. El problema es dónde pone la masa, no el largo de la lista.

## Descartado, con su motivo

- Más candidatos (32 o 64): recupera poco.
- Verificar varios caminos (árbol): en el 27B dio 10–20 % en prosa y casi nada en
  código. No es el camino para código.
- Usar todo el contexto del pedido (150–500 mil tokens): no entra.
- Restringir la predicción a lo que está en el contexto: deja en cero toda palabra
  nueva.

## Etapas

### Etapa 1 — Más peso a lo ya emitido (sin entrenar)

Una ventana por pedido con los últimos tokens emitidos (del orden de 256; hasta
2.048), en la placa; se llena sola y se vacía con el pedido. En la cabeza del
borrador, antes de elegir los 16 candidatos, se le suma un empujón al puntaje de
toda palabra que esté en la ventana (plano o decayendo con la distancia).

- Sin entrenamiento: un empujón por tramo y posición, ajustable en caliente.
- Las palabras entran a los 16 con su puntaje real más el empujón.
- Exacto: el empujón entra antes del sorteo, y la q sorteada es la que usa el rechazo.
- Con el empujón en cero, mismos bits que sin la pieza.
- Riesgo: sube también a las palabras equivocadas de la ventana.

Medido antes de elegir esta forma (Pagoda, 126 mil filas): de los rechazos con la
correcta fuera de los 16, estaba en los últimos 20 / 128 / 512 / 2.000 tokens en
9,6 / 20,4 / 27,7 / 32,4 % (herramienta) y 5,2 / 15,7 / 25,0 / 34,5 %
(pensamiento); dentro de los 16 y perdiendo, la mitad estaba en los últimos 128.

Descartado para esta etapa: el n-grama («la palabra que siguió la última vez»). En
herramienta acierta el 6,9 % de los rechazos y propone otra palabra en el 14,7 % de
los pasos aceptados; en pensamiento acierta 1,7 %. Además obliga a tocar el kernel
del recorrido y a inventar el puntaje de la palabra que entra.

Hecho y medido (15-12, engine de prueba, rama `borrador-vivo`; registro: fila 75 de
`DECISIONES.md`):

- Queda como pieza fija: `VLLM_Q4_VIVO_MEMORIA_N` (0 apagada; 32–2.048, el tope) la
  prende; el tamaño en uso se baja en caliente con `"n"` en la orden `memoria`.
  Arranca en β 0 y la lista vacía en cada pedido. Desde el 16-12 se prueba la capa
  pura: el empujón queda en 0 por defecto. Suma (medido abajo) y queda como opción,
  posible ayuda para que la capa converja, a usar cuando el dueño lo pida; la lista
  sigue como fuente de señales de la capa correctora. `vivo_engine --lista N` la prende con β 0/0/0; `--beta-lista
  1,1,2` (pensamiento/respuesta/herramienta) repite las mediciones de abajo.
- Lista de palabras distintas con la última aparición y un puntaje por palabra;
  llena, sale la de menor puntaje decaído (a igual, la menos reciente). Kernels de
  Triton para anotar (sin sincronizar) y para el empujón (salida temprana con β 0).
- Costo con β 0, casos largos (entrada ≥ 5 mil, salida 2–3 mil tokens): +0,31 % por
  paso (13,34 contra 13,30 ms).
- Con β plana, en los mismos casos largos: +16 % de aceptados por paso (1,561 →
  1,817) y +10 % tok/s (192 → 211), igual con N = 512 que con N = 2.048.
- La forma `lista` (empujón proporcional al puntaje de repeticiones) salió peor que
  la plana.
- Siembra desde el prompt (las últimas palabras distintas del prompt al entrar el
  pedido): queda en el código como opción, en 0 por defecto y sin usarse; el dueño
  prefiere la lista vacía al empezar, sin ruido.
- Listas por tramo (`"listas": "por_tramo"`, en caliente): tres listas
  independientes, una por tramo, cada una con su cupo n; el pensamiento no se
  llena de lo de código. `"cruce"` (0–1) suma β·cruce desde las otras listas, con el
  máximo si la palabra está en varias.
- Falta: la medición por tamaño (n = 64, 128, 256 contra 512 y β 0) y la de listas
  por tramo (n = 512, 128, 64, cruce 0) para fijar los valores por defecto.

### Etapa 2 — Un decisor chico sobre la ventana

En lugar del empujón igual para todas, una pieza entrenada que evalúa el estado del
borrador y puntúa en paralelo las opciones cerradas (las palabras de la ventana, más
«ninguna»), con probabilidades calibradas: empuja fuerte cuando está segura y se
abstiene cuando no. La calibración es la aceptación: el rechazo acepta en la medida
en que la probabilidad del borrador coincide con la del modelo objetivo. La misma
idea sirve para decidir cuántas posiciones proponer en cada paso.

### Etapa 3 — Entrenamiento continuo (el «borrador vivo»)

Los pesos de la etapa 2 (y la capa de rango bajo sobre el último estado, ya escrita)
se reentrenan durante el trabajo. Es lo que se guarda entre días: lo que recuerda el
proyecto cuando el contexto ya lo olvidó. Pendiente de esta etapa:

- entrenar también con el contexto de entrada, no solo con lo generado;
- entrenar contra la distribución completa del modelo objetivo;
- más capacidad que rango 8 sobre el último estado;
- persistencia por proyecto y olvido gradual;
- el tope de norma del servidor recorta las capas 5 a 8 veces.

## Medición

- Grupo de control chico (5 %) siempre: es lo único que separa el efecto del sistema
  del tipo de trabajo. El 2026-12-15 el TAR de 40 % era el trabajo (el borrador
  original daba 3,1 aceptados por paso escribiendo archivos).
- El sorteo del grupo por pedido no sirve para decidir en minutos: pocos pedidos
  largos dominan (hubo un −0,43 crudo que por bloques de tiempo quedó en −0,14 sin
  margen de error). Hay que sortear por paso dentro del pedido, o comparar por
  bloques y acumular.

## Métricas de la lista de tokens (`/metrics`)

`vllm/idiotsavant/vivo/metricas_memoria.py`. El proceso de la API pide cada 10 s la
orden `memoria_metricas` por `collective_rpc`; solo el rango 0 llama a
`Memoria.resumen()` y `Memoria.foto()` (el rango 1 contesta sin tocar la placa) y la
API usa solo esa respuesta: con TP=2 no se cuenta dos veces. Con varios procesos de
API lee solo el 0. `resumen()` sincroniza la placa (las cuentas y, por cada pedido
con ranura, sus listas): una vez cada 10 s, entre dos pasos; el raspado de
`/metrics` no sincroniza nada (lee lo último guardado). Los acumulados del resumen
salen como contadores (sufijo `_total`); si un acumulado baja se toma como reinicio.
Con `VLLM_Q4_VIVO_MEMORIA_N` = 0 solo sale `memoria_tope` en 0.

| Serie (`vllm:q4_vivo_memoria_…`) | Tipo | Etiquetas | Qué mide |
| --- | --- | --- | --- |
| `tope` | gauge | — | N del arranque (0: apagada) |
| `lectura_ok` | gauge | — | 1 si la última lectura anduvo; 0 si falló (engine caído u ocupado) |
| `n` | gauge | tramo | lugares en uso de la lista (por tramo de entrada) |
| `listas` | gauge | tramo | 0 compartida, 1 por tramo |
| `cruce` | gauge | tramo | factor de β de las otras listas (por tramo) |
| `beta` / `beta_pos0` | gauge | tramo | β: el máximo sobre las posiciones / el de la posición 0 |
| `forma` | gauge | tramo | 0 plana, 1 decae, 2 lista |
| `vida` | gauge | tramo | vida media del puntaje por palabra (tokens) |
| `siembra` | gauge | tramo | palabras del prompt que siembran la lista (grupo vivo) |
| `abiertos` | gauge | grupo | pedidos con lista abierta (con ranura) |
| `palabras` | gauge | grupo | palabras en las listas abiertas (suma) |
| `llenas` | gauge | grupo | listas abiertas llenas |
| `palabras_tramo` / `llenas_tramo` | gauge | grupo, tramo | lo mismo por lista de tramo (solo con listas por tramo) |
| `palabras_pedido` | gauge | grupo, estadistica | palabras en la lista por pedido sobre los últimos pedidos que guarda el resumen (`lista.pedidos`, hasta 256), sin los cortos: entra un pedido con `emitidos` ≥ 32 o, como el resumen no trae ese campo, con `palabras + caidas` ≥ 32 (deja afuera los chequeos de salud de 16 tokens); `pedidos`, `excluidos`, `media`, `p50`, `p90`, `max` (cuantil por rango más cercano); sin etiqueta por pedido |
| `pedidos_total` | contador | grupo | pedidos con lista (cerrados más abiertos) |
| `caidas_total` | contador | grupo | palabras desalojadas |
| `caidas_tramo_total` | contador | grupo, tramo | desalojos por tramo de la emisión que los causó |
| `sembradas_total` | contador | grupo | palabras sembradas del prompt |
| `cerrados_pedidos_total` / `cerrados_palabras_total` / `cerrados_llenas_total` | contador | grupo | pedidos cerrados, palabras en su lista al cerrar y cuántos cerraron llenos (palabras por pedido al cerrar = Δpalabras / Δpedidos) |
| `tokens_total` | contador | grupo, tramo, clase, cuenta | posiciones con borrador y token emitido: `clase` aceptada o rechazo (las cuentas sin clase en su nombre van con `todas`), `cuenta` como en `resumen()["cuentas"]`: `emitidas`, `en_ventana` (estaba en la lista), `en_16`, `con_beta` (entre los 16 con empujón), `por_beta` (entró por el empujón, cota superior), `borrador_empujado` (con clase `rechazo`: el costo, el borrador propuso por el empujón y se rechazó) y las que se agreguen |

Tasas (las arma el tablero): % de emitidas en la lista = Δ`en_ventana` / Δ`emitidas`;
% con empujón = Δ`con_beta` / Δ`emitidas`; entradas por el empujón = Δ`por_beta` de
la clase aceptada; caídas por minuto = Δ`caidas_total` / Δt. Como se lee cada 10 s,
las tasas se toman sobre lapsos de un minuto o más.

## Lo aprendido de la primera corrida en vivo (2026-12-15, Pagoda, 56 min)

- El circuito anduvo: capa identidad con peso 1, 9 a 13 versiones encadenadas
  cargadas en caliente, sin errores del servidor.
- La capa casi no movió nada: la palabra correcta entró o salió de los 16 en menos
  del 1 % de los casos. Se achicó dos veces (tope de norma y acercamiento a la
  versión anterior) y su validación usaba los 16 candidatos originales.
- El ajuste automático de temperatura actuó sin evidencia (un pedido, sin margen).
- Defectos del controlador anotados en `TODO.md`.
