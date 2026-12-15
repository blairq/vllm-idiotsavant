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

### Etapa 1 — Memoria corta de lo ya emitido (sin entrenar)

Una ventana por pedido con los últimos tokens aceptados (3 o 4 líneas, del orden de
128 tokens), en la placa; se llena sola y se vacía con el pedido. En cada posición
del borrador: si las últimas 1–2 palabras ya aparecieron juntas en la ventana, se le
sube el puntaje a la que vino después. Es un n-grama para el borrador.

- Sin entrenamiento: un empujón por tramo y posición, ajustable en caliente.
- Exacto: el empujón entra antes del sorteo, y la q sorteada es la que usa el rechazo.
- Con el empujón en cero, mismos bits que sin la pieza.
- Se evalúa en vivo (rápido de ver) y sobre las capturas ya guardadas.

### Etapa 2 — Una capa chica que mira la ventana

En lugar de la regla fija, una atención mínima sobre la ventana: busca qué de lo
reciente se parece a donde está parado el borrador y empuja lo que vino después.
Los pesos son pocos y se entrenan.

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

## Lo aprendido de la primera corrida en vivo (2026-12-15, Pagoda, 56 min)

- El circuito anduvo: capa identidad con peso 1, 9 a 13 versiones encadenadas
  cargadas en caliente, sin errores del servidor.
- La capa casi no movió nada: la palabra correcta entró o salió de los 16 en menos
  del 1 % de los casos. Se achicó dos veces (tope de norma y acercamiento a la
  versión anterior) y su validación usaba los 16 candidatos originales.
- El ajuste automático de temperatura actuó sin evidencia (un pedido, sin margen).
- Defectos del controlador anotados en `TODO.md`.
