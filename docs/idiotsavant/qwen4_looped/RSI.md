# RSI: que tu modelo se mejore a sí mismo con tus placas

`tools/idiotsavant/qwen4_looped/rsi_q4.py` hace vueltas de automejora sobre el Qwen4
cuantizado W4A8 de este repo: el modelo intenta tareas de programación decididas por
pruebas, se planifica a sí mismo, rehace lo que le salió, se entrena con sus propias
trayectorias buenas, se vuelve a cuantizar y se mide. Si mejora, la vuelta siguiente
parte del modelo nuevo; si no, se descarta y la corrida termina. No necesita a nadie
mirando: cada decisión es una regla escrita con su parámetro, y ante cualquier duda
para y escribe por qué.

**Estado honesto:** el script está probado de punta a punta en simulación (CPU, con un
servidor falso, el modelo chico de las pruebas y la cuantización simulada). **No se
corrió ninguna vuelta real** con el modelo grande. Los tiempos de este documento son
estimados.

## Qué hace cada vuelta

1. **medir**: las tareas *apartadas* (una parte fija de las tareas, elegida al
   empezar, que nunca se usan para entrenar) con el modelo vigente, varias veces cada
   una. Desde la segunda vuelta se reusa la medición del modelo adoptado.
2. **descubrir**: las tareas de entrenamiento, una vez de forma normal y otra con
   reintento (si no la resolvió, sigue la misma sesión con un mensaje fijo).
3. **planificar**: por cada tarea resuelta, el modelo escribe planes (qué estado
   final, hitos, controles); un revisor (también el modelo) y controles
   automáticos rechazan los que filtran la solución.
4. **reejecutar**: el modelo rehace la tarea desde cero con el plan como guía
   privada; se juzga con las pruebas.
5. **exportar**: las trayectorias resueltas, sin la guía, a datos de entrenamiento.
6. **entrenar**: una LoRA sobre el modelo vigente (con el servidor ABAJO).
7. **cuantizar**: la LoRA se fusiona y se cuantiza de nuevo lo que cambió; los
   expertos enrutados W4 se reusan tal cual (la LoRA no los toca y se entrenó contra
   ellos). Se verifica cada capa (claves, formas, tipos, expertos iguales bit a bit).
8. **medir_nuevo**: las mismas tareas apartadas con el modelo nuevo.
9. **decidir**: se adopta si resuelve al menos `margen` más de los pares (tarea,
   intento), con al menos `min_pares` pares, y más tareas empiezan a resolverse de las
   que dejan de resolverse. Si no, se descarta y la corrida termina.

El modelo también **opera** el proceso: cuando falta algo (filas del dataset,
imágenes de las tareas, disco) o una etapa falla con el servidor arriba, el script le
abre una sesión y el modelo elige entre unas pocas órdenes del propio script
(`espacio`, `bajar`, `exportar-imagen`, `limpiar`, `reintentar`, `seguir`, `parar`).
Cada orden revisa sus límites en el código: solo baja elementos de una lista cerrada
que arma el script, nunca deja el disco por debajo del piso, solo borra artefactos
regenerables de la propia corrida, nunca ejecuta contenedores. El modelo no tiene red
ni shell: solo contesta órdenes. Mientras el servidor está abajo (entrenar,
cuantizar) no hay operador y deciden las reglas fijas. Al cerrar cada vuelta el modelo
escribe `informe_q4.md`: su opinión, marcada como tal, sin efecto en las decisiones.

## Requisitos

- **Placas:** la cuenta de memoria del entrenador cubre hoy **2 placas de 24 GiB**.
  Con otro hardware la corrida no empieza (no se promete lo que no se calcula).
  `chequear` corre esa cuenta con tus modelos y dice si entra.
- **RAM:** la declarada en la configuración tiene que cubrir la etapa más grande
  (entrenar y cuantizar declaran 48 GB por defecto; *sin medir* en la máquina real).
- **Disco:** una vuelta escribe hasta unos 65 GB (*estimado*: 2,8 GB de fusión,
  ~33 GB de capas y resto cuantizados, hasta ~20 GB de calibración, más datos), y
  nunca se deja menos que el piso (60 GB por defecto). Con ~132 GB libres quedan
  ~72 GB útiles: entra una vuelta; para la siguiente el operador tiene que limpiar
  lo regenerable de la anterior (si no alcanza, para con `DISCO`).
- **Clave del engine:** con `tipo = "engine"` la clave (`VLLM_API_KEY` del entorno
  o del `.env` del engine) se lee al correr y va solo en la cabecera hacia el
  servidor local; opencode, en su caja, sigue con la ficticia, y la clave no queda
  en registros, filas, estado ni `intento.json`.
- **Software:** este repo con su entorno, opencode, Docker (solo para bajar y
  exportar imágenes, nunca para ejecutarlas) y los modelos de partida en la carpeta
  de datos (ver `[modelos]` en la configuración).
- **Tiempo:** depende de las tareas y del hardware; `estimar` da una cuenta con las
  sesiones medidas en tu máquina. Entrenar y cuantizar el modelo grande no tienen
  tiempo medido.

## Configuración

Copiar `tools/idiotsavant/qwen4_looped/rsi/rsi.toml.ejemplo` y completar:

- `[parametros]`: las reglas (todas tienen valor por defecto).
- `[modelos]`: rutas relativas a la carpeta de datos del repo.
- `[hardware]`: placas, memoria por placa, RAM.
- `[servidor]`: `propio` (el script levanta y baja el servidor del repo) o `engine`
  (un servidor que maneja otro programa: comandos para subirlo y bajarlo, su
  dirección local, el nombre del modelo, un enlace `puntero` dentro de la corrida que
  ese servidor lee para saber qué modelo servir, y de dónde leer la clave de API). Con
  `engine`, al parar por cualquier causa el servidor queda arriba con el último modelo
  adoptado.

La configuración se lee una vez, al crear la corrida, y queda copiada en su carpeta.

## Los tres comandos

    tools/idiotsavant/qwen4_looped/rsi_q4.py chequear NOMBRE --config MI.toml
    tools/idiotsavant/qwen4_looped/rsi_q4.py estimar NOMBRE --config MI.toml
    tools/idiotsavant/qwen4_looped/rsi_q4.py correr NOMBRE --config MI.toml --vueltas 3 --fondo

- `chequear` no cambia nada: lista lo que falta con el comando para conseguirlo, y
  revisa disco, RAM, placas, hardware, modelos y servidor.
- `estimar` cuenta sesiones, horas y disco por etapa.
- `correr` arranca aunque no haya nada bajado: el operador baja las filas y las
  imágenes del piloto dentro del presupuesto de disco, el script valida las tareas
  con las pruebas y empieza. Con `--fondo` sigue solo; `--permitir-limpiar` deja
  borrar lo regenerable de vueltas superadas si falta disco.

Para retomar después de una parada o un corte: el mismo `correr NOMBRE --fondo`.
Retoma en la etapa abierta sin rehacer lo hecho. `--desde ETAPA` rehace desde esa
etapa; `--hasta ETAPA` para al cerrarla.

## Cómo leer el resultado

En `datos/t/rsi/NOMBRE/`:

- `resumen.md`: una fila por vuelta (tareas apartadas resueltas antes y después,
  descubiertas normal/con reintento, planes aceptados, trayectorias, tokens
  entrenados, medianas de tokens por tarea y de largo de razonamiento, horas, y la
  decisión) y, por vuelta, qué tareas apartadas empezaron o dejaron de resolverse.
- `estado.json`: vuelta en curso, modelo vigente, parada, y el **linaje**: cada
  vuelta con su modelo padre, el candidato y sus huellas.
- `vuelta_NN/etapas/*.json`: el registro de cada etapa; `vuelta_NN/informe_q4.md`: la
  opinión del modelo.
- `operador.jsonl`: cada orden del operador con su resultado (también las
  rechazadas, con el motivo).

## Qué hacer ante cada parada

| Código | Qué pasó | Qué hacer |
|---|---|---|
| `NO_MEJORA` | El candidato no superó el margen | Nada: final normal. El vigente es el de la última vuelta adoptada |
| `TOPE_VUELTAS` | Se hicieron las vueltas pedidas | Para seguir, `correr` con `--vueltas` mayor |
| `FILAS` | Faltan las filas del dataset | `rsi_q4.py op NOMBRE bajar filas:...` (la lista sale en `chequear`) o `--tareas ARCHIVO`, y retomar |
| `IMAGENES` | Faltan imágenes de las tareas | `op NOMBRE bajar imagen:X` y `op NOMBRE exportar-imagen imagen:X`, y retomar |
| `DISCO` | La etapa no entra sin cruzar el piso | Liberar espacio fuera de la corrida o retomar con `--permitir-limpiar` |
| `RAM` | No hay memoria para la etapa | Cerrar procesos propios y retomar |
| `HARDWARE` | Hardware no cubierto por la cuenta, o no entra | No hay arreglo en el script: hace falta la cuenta para ese hardware |
| `ETAPA_FALLO` | Una etapa falló (el motivo dice cuál y por qué) | Corregir la causa (registro de la etapa) y retomar |
| `POCAS_DESCUBIERTAS` | Muy pocas tareas resueltas | Una corrida nueva con más tareas |
| `POCAS_TRAYECTORIAS` | Menos trayectorias que el mínimo | Una corrida nueva con más k, m o tareas |
| `PERDIDA` | La pérdida de validación no bajó o dio NaN | Ver `vuelta_NN/entrenar/metricas.jsonl`; bajar la tasa en una corrida nueva |
| `VERIFICACION` | El modelo cuantizado no pasó la verificación | Ver `vuelta_NN/etapas/07_cuantizar.json` |
| `TOPE_TIEMPO` | Una etapa o la vuelta pasó su tope | Retomar; subir el tope en la configuración de una corrida nueva si hace falta |
| `OPERADOR_PARO` | El operador pidió parar | Leer el motivo en `operador.jsonl`, corregir y retomar |
| `OPERADOR_TOPE` | La sesión del operador pasó su tope | Leer `operador.jsonl`, resolver a mano y retomar |
| `SIN_OPERADOR` | Hacía falta el operador y el servidor no respondió | Revisar el servidor y retomar |
| `SERVIDOR` | El servidor no bajó, no volvió sano o falló su comando | Revisar el servidor a mano y retomar |
| `HUELLA` | Las tareas cambiaron desde que empezó la corrida | Usar otro NOMBRE |
| `APARTADAS` | Una trayectoria era de una tarea apartada | Es un error del script: no seguir sin revisarlo |

## Qué está probado y qué no

Probado en simulación (`tests/idiotsavant/test_rsi_q4_cpu.py`): arranque en frío con
el operador, una vuelta adoptada y otra descartada con entrenamiento y fusión reales
del modelo chico, corte a mitad de etapa y reanudación, paradas por disco e imágenes,
órdenes prohibidas rechazadas, tope de la sesión del operador, limpieza de lo
regenerable sin romper enlaces, y que el proceso no abre conexiones salvo al
servidor local. La reutilización de los expertos al cuantizar está probada con el
modelo chico (`test_q4_cuantizar.py`).

Sin probar: cualquier vuelta con el modelo grande; las descargas reales (Hugging
Face y el registro de Docker); el entrenamiento repartido, la calibración y la
cuantización del modelo grande dentro del script; el servidor `engine`; las
estimaciones de disco, RAM y tiempo.
