# Plan de trabajo: borrador DFlash2 que se entrena solo, en vivo (Qwen4)

Fecha: 2026-12-15. Dueño: jorge. Este archivo es el contrato común de todos los
paquetes de trabajo. El diseño de fondo está en
`/home/usuario/Proyectos/hf/qwen4-35b-a3b-idiotsavant/rsi/PENDIENTE.md` (sección 6 y
su «Revisión del diseño»).

## 0. Reglas que valen para todos los paquetes

- **Producción queda ABAJO mientras dure este desarrollo** (regla del dueño,
  2026-12-15, tarde): el engine `qwen4-35b-idiotsavant` se bajó y no se vuelve a
  levantar; las dos placas se dedican a esto. No hay que alternar engines ni pedir
  permiso para usar la placa, pero sigue valiendo una corrida de placa por vez y por
  el panel (`datos/t/gpu.lock`).
- **El código y la configuración de producción no se tocan.** `main` de vllm-idiotsavant
  (`/home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant`), el engine
  `qwen4-35b-idiotsavant` (su `.conf`, su compose, su `.env`, sus cachés) y el
  contenedor que corre quedan como están. Nadie baja ni sube engines ni usa las placas
  en estos paquetes: son de código. Las corridas en placa las coordina el orquestador
  con el dueño, después.
- **Carpeta aparte.** vllm-idiotsavant: worktree
  `/home/usuario/proyectos/vllm-IdiotSavant/wt/borrador-vivo`, rama `borrador-vivo`
  derivada de `main`. Dashboard: worktree
  `/home/usuario/proyectos/vllm-IdiotSavant/wt/spark-borrador-vivo`, rama
  `feat/pestania-borrador-vivo` de `/home/usuario/Proyectos/spark-dashboard`.
- **Sin push, sin PR, sin tocar remotos.** Commits locales, con rutas explícitas
  (`git add ARCHIVO...`, nunca `-A`), `git -c user.name=jorge commit`, sin
  `Co-Authored-By` ni mención de IA. Nada de `stash`, `reset --hard`, `checkout .` ni
  `clean`: puede haber otro agente trabajando en el mismo worktree en otras rutas.
- **Nombres:** el repo se llama «vllm-idiotsavant» (no «el fork»). Código y comentarios
  en el idioma del archivo vecino (español en `vllm/idiotsavant/` y `tools/`).
- **Todo apagado por defecto.** Sin `VLLM_Q4_VIVO=1` no cambia ni una operación del
  camino actual (ni entra nada nuevo a los grafos CUDA). Con `VLLM_Q4_VIVO=1`, α = 0 y
  τ = 1 la salida del borrador tiene que ser idéntica a la de hoy.
- **Exactitud del rechazo:** cualquier cambio al muestreo del borrador se aplica ANTES
  de guardar `realized_scores` (`borrador_muestreo_q4.py`, `_walk_q4_kernel`): la q del
  rechazo es siempre la distribución de la que salió el token.
- **Las dos placas hacen lo mismo.** Cada rango sortea las propuestas por su cuenta con
  la misma semilla: tablas, ranuras, α, τ y tramo tienen que ser bit a bit iguales en
  los dos rangos y cambiar en el mismo paso (por `collective_rpc`, entre dos pasos).
- **Pruebas (pedido del dueño):** nada de baterías de CPU parte por parte. Una sola
  prueba general por repo: que todo compile e importe y que los formatos cierren ida y
  vuelta. En vllm-idiotsavant va como tanda `vivo` del panel
  (`lanzar_q4.py pruebas --tanda vivo --cpu --fondo`, ver `COMO_PROBAR.md` y la skill
  `pruebas-q4`); nada de `pytest` suelto ni Python en línea. Después se prueba parte
  por parte con comandos contra el engine de prueba (sección 6).
- **Depuración en vivo:** cada módulo publica sus métricas Prometheus (sección 3) y
  escribe sus decisiones en la bitácora de la corrida (sección 4).
- **Privacidad:** la captura contiene ids de tokens de sesiones reales. Queda en
  `datos/` (fuera de git). No copiar claves ni contenido de `.env` a código, commits o
  informes.
- **Informe final de cada paquete:** qué se hizo (archivo:línea), commits, cómo se
  prueba con comandos, y una sección obligatoria «Atajos, fallos y cosas sin
  verificar».

## 1. Hechos del código (relevados el 2026-12-15, con archivo:línea en el informe)

- Corre el runner V2 (`vllm/v1/worker/gpu/model_runner.py`). Borrador en cadena de 5,
  `probabilistic`, K = 16 candidatos, rechazo `block`, hasta 6 pedidos.
- Paso: `sample()` (`model_runner.py:1406`) → `compute_logits` (`:1436`, logits del
  modelo antes de penalizaciones, `[num_reqs*6, 248320]`, completos en las dos placas)
  → rechazo → `postprocess_sampled` (`:1942`) → `speculator.propose` (`:1962`):
  `_g150.combinar` (el `fc`) → `contexto` (K/V del contexto) → `_generate_draft`
  (`spec_decode/dflash2/speculator.py:191`): `_run_model` (`:200`) →
  `last_hidden_states[sample_indices].view(num_reqs, 5, -1)` (`:208`) →
  `compute_candidates` (`:212`, top-16 del `lm_head` int8 del modelo) →
  `candidate_selector` (`:222`, puntajes unarios y por pares) → `_sample_path`
  (reemplazado por `_walk_q4_kernel`, `borrador_muestreo_q4.py:87`) →
  `_cache_draft_logits` (`:232`).
- Las 5 posiciones se calculan en paralelo: la entrada es el token bonus y tokens
  máscara; lo que el borrador elige no vuelve a entrar. La única dependencia en cadena
  es el índice del candidato anterior en los puntajes por pares.
- Los K/V del contexto salen directo de la salida del `fc`, no pasan por las capas del
  borrador. Un adaptador sobre el estado final no invalida nada cacheado.
- `_generate_draft` entero va en grafo CUDA (uno por cantidad de pedidos) y el modelo
  del borrador y el selector van con `torch.compile`. Los tensores por pedido
  (`temperature`, `_State.params`, …) son buffers de dirección fija indexados por
  `req_state` y se actualizan fuera del grafo en la envoltura de `propose`
  (`borrador_muestreo_q4.py:455-461`): ese es el modelo a seguir.
- `sample_idx_mapping[fila*5+paso] = req_state` (−1 en relleno) da el pedido de cada
  una de las 5 filas sorteadas.
- Tokens: `<think>` 248068, `</think>` 248069, `<tool_call>` 248058, `</tool_call>`
  248059, `<|im_end|>` 248046. **`<think>` va en el prompt** (lo pone la plantilla): el
  modelo emite el cierre, no la apertura.
- El runner no sabe el motivo de fin de un pedido (lo sabe el planificador:
  `request.get_finished_reason()`), y un pedido desalojado se borra como terminado.
- Métricas: el worker no publica; viajan en `ModelRunnerOutput` → `SchedulerStats` →
  `PrometheusStatLogger` (precedente: `cudagraph_stats`, `scheduler.py:1882`).
- El vocabulario recortado (PN159) NO está activo en el Qwen4; el proponedor por
  sufijos es del runner V1 y excluyente con DFlash2 (queda fuera de este plan).
- Convención de opciones: `envs.py` (tipo y lectura), `llaves_q4.py` (`Llave(...)`),
  lectura en el módulo. Una `VLLM_Q4_*` definida entra en la huella de compilación.

## 2. Módulos en vllm-idiotsavant (rama `borrador-vivo`)

Código en `vllm/idiotsavant/vivo/` (paquete nuevo), con enganches mínimos y
condicionados en los archivos existentes.

| Módulo | Qué hace |
|---|---|
| `opciones.py` | lee las `VLLM_Q4_VIVO*`; constantes (TRAMOS, RANURAS, RANGO) |
| `tramo.py` | tramo por pedido (tensor `[max_num_reqs]`), actualizado fuera del grafo |
| `captura.py` | copia sin bloquear (memoria fijada + evento) y escritor en hilo aparte |
| `corrida.py` | carpeta de la corrida: ficha, fragmentos, serie, bitácora |
| `adaptador.py` | tabla de ranuras, α por pedido, aplicación al estado final |
| `temperatura.py` | factor τ por tramo y posición, aplicado en el recorrido |
| `control.py` | órdenes (cargar ranura, fijar α/τ, captura) por `collective_rpc` |
| `metricas.py` | estadísticas del worker → planificador → Prometheus |
| `rutas.py` | rutas HTTP `/vivo/...` en el servidor de la API |

**Opciones** (todas apagadas o vacías por defecto; con `Llave` en `llaves_q4.py`,
fuera de `CANDIDATA`):

- `VLLM_Q4_VIVO` (0/1): interruptor general.
- `VLLM_Q4_VIVO_DIR`: carpeta base de corridas (por defecto
  `<datos>/t/borrador_vivo/corridas`).
- `VLLM_Q4_VIVO_CAPTURA` (0 = no, 1 = pasos, 2 = pasos + salida del `fc`).
- `VLLM_Q4_VIVO_CONTROL` (0–100, por defecto 10): % de pedidos del grupo de control
  (siempre α = 0 y τ = 1), elegido por hash del id del pedido.

**Tramos** (lista cerrada, en este orden): `0 pensamiento`, `1 respuesta`,
`2 herramienta`. Estado inicial al entrar el pedido: se recorren los ids del prompt
desde el final; si el último de {248068, 248069} es 248068 → pensamiento; si no →
respuesta. Transiciones sobre los tokens aceptados del paso, en orden: 248069 →
respuesta; 248058 → herramienta; 248059 → respuesta; 248068 → pensamiento. El tramo de
un paso es el de su primera posición. Tiene que dar lo mismo en los dos rangos.

**Adaptador.** Tablas de dirección fija, registradas antes de compilar y grabar:
`A[RANURAS=8, 2048, RANGO=32]`, `B[8, 32, 2048]` (dtype de las activaciones), ranura 0
siempre en cero (el ancla). Por pedido: `alfa_req[max_num_reqs]` y
`ranura_req[max_num_reqs]`, calculados fuera del grafo en la envoltura de `propose`
desde las tablas por tramo `alfa_tramo[3]`, `ranura_tramo[3]` y el grupo de control.
Aplicación en `_generate_draft`, entre `:208` y `compute_candidates`, con operaciones
de torch planas (fuera de los módulos con `torch.compile`):
`h = h + alfa_req[r][:, None, None] * ((h @ A[ranura_req[r]]) @ B[ranura_req[r]])`,
con `r` de `sample_idx_mapping`. Sin `if` de Python sobre valores. Verificar (y dejarlo
dicho en el informe) que una copia en el lugar sobre `A`/`B` se ve en el replay del
grafo. Rango menor que 32: columnas en cero.

**Temperatura.** `tau_tramo[3, 5]` (float32, 1,0 por defecto) → `tau_req[max_num_reqs,
5]` fuera del grafo. En `_walk_q4_kernel`, los puntajes de la posición j se multiplican
por `1 / tau_req[req, j]` antes del sorteo y antes del `store` de `realized_scores`.
Rango permitido 0,5–2,0 (se recorta al fijarla).

**Control (órdenes).** Todas pasan por `collective_rpc` a los dos rangos y se aplican
entre dos pasos; cada una deja una fila en la bitácora. Rutas HTTP (solo con
`VLLM_Q4_VIVO=1`, con la clave de la API):

- `GET /vivo/estado` → JSON: tramos, `tau_tramo`, `alfa_tramo`, `ranura_tramo`, versión
  por ranura, contadores, estado de la captura, carpeta de la corrida, commit.
- `POST /vivo/temperatura` `{"tramo": 0, "valores": [5 floats], "motivo": "..."}`
- `POST /vivo/ranura` `{"ranura": 1..7, "archivo": ruta .safetensors (claves A, B),
  "version": int, "motivo": "..."}`
- `POST /vivo/alfa` `{"tramo": 0, "alfa": 0..1, "ranura": 0..7, "motivo": "..."}`
- `POST /vivo/captura` `{"accion": "iniciar"|"parar"|"rotar", "nivel": 1|2}`
- `POST /vivo/externo` `{"origen": "entrenador"|"vigia", "tramo": 0, "valores":
  {"perdida": .., "estado": .., ...}, "evento": {...} opcional}` (lo que publican los
  procesos de afuera: va a métricas y a la bitácora).

## 3. Métricas Prometheus (nombres fijos: el dashboard depende de ellos)

Prefijo `vllm:q4_vivo_`. Etiqueta `tramo` ∈ {pensamiento, respuesta, herramienta};
`grupo` ∈ {vivo, control}; `posicion` ∈ {0..4}; `ranura` ∈ {0..7}.

| Métrica | Tipo | Etiquetas |
|---|---|---|
| `info` | gauge = 1 | `codigo` (commit corto), `rama` |
| `pasos` | counter | tramo, grupo |
| `propuestos` | counter | tramo, grupo |
| `aceptados` | counter | tramo, grupo |
| `aceptados_pos` | counter | tramo, grupo, posicion |
| `tokens` | counter (emitidos) | tramo |
| `temperatura` | gauge | tramo, posicion |
| `alfa` | gauge | tramo |
| `ranura_activa` | gauge | tramo |
| `ranura_version` | gauge | ranura |
| `ordenes` | counter | tipo (temperatura, ranura, alfa, captura, externo) |
| `captura_filas` | counter | — |
| `captura_bytes` | counter | — |
| `captura_descartes` | counter | motivo |
| `captura_cola` | gauge | — |
| `entrenador_perdida` | gauge | tramo |
| `entrenador_pasos` | gauge | tramo |
| `vigia_estado` | gauge (0 ancla, 1 subiendo, 2 estable, 3 vuelta atrás, 4 detenido) | tramo |
| `vigia_vueltas_atras` | gauge | tramo |

## 4. Registro de corrida (formato fijo: las herramientas dependen de él)

Carpeta `<VLLM_Q4_VIVO_DIR>/<AAAAMMDD-HHMMSS>/` (una por arranque del engine con
captura). Solo escribe el rango 0 (y el proceso de la API donde se indica).

- `ficha.json`: commit, rama, opciones `VLLM_Q4_*`, rutas del modelo y del borrador,
  formas y dtypes de cada arreglo, inicio y fin, versión del formato (`1`).
- `pasos/NNNNNN/` (un fragmento cada 50.000 pasos o 10 minutos), arreglos `.npy` con la
  misma primera dimensión N (un «paso» = una propuesta del borrador para un pedido,
  unida con su verificación, que llega en el paso siguiente de ese pedido):
  - `meta.npy` (estructurado): `t_ns` i8, `paso` i8, `pedido` i4 (índice local de la
    corrida), `tramo` u1, `grupo` u1, `ranura` u1, `alfa` f4, `tau` 5×f4, `temp` f4,
    `top_k` i4, `top_p` f4, `min_p` f4, `rep` f4, `frec` f4, `pres` f4, `n_prop` u1,
    `n_acept` u1, `n_emit` u1;
  - `h5.npy` `[N,5,2048]` int16: los bits crudos bf16 del estado final del borrador
    ANTES del adaptador;
  - `cand.npy` `[N,5,16]` i4: candidatos; `unario.npy` `[N,5,16]` f2 y `pares.npy`
    `[N,5,16,16]` f2: puntajes del selector; `punt.npy` `[N,5,16]` f4: los
    `realized_scores` (después de penalizaciones, filtros y τ, antes de la
    temperatura); `borr.npy` `[N,5]` i4: tokens propuestos;
  - `emit.npy` `[N,6]` i4 (−1 de relleno): lo que emitió el modelo en la verificación;
    `obj_ids.npy` `[N,6,16]` i4 y `obj_logits.npy` `[N,6,16]` f4: los 16 mayores logits
    del modelo ANTES de penalizaciones, por fila verificada;
  - nivel 2: `fc.npy` `[M,2048]` int16 (bits bf16) y `fc_idx.npy` `[M,2]` (pedido,
    posición).
  Un paso sin verificación (pedido cortado) se descarta y se cuenta en
  `captura_descartes{motivo}`. Si la cola del escritor se llena, se descarta (nunca se
  frena el servidor) y se cuenta.
- `pedidos.jsonl` (proceso de la API): por pedido, índice local, hash del id, agente
  (`session_agent`), hora de entrada y de fin, motivo de fin, tokens de prompt y de
  salida, `reasoning_effort` si viene.
- `serie/AAAAMMDD-HH.jsonl` (proceso de la API): una fila por segundo con todas las
  métricas de la sección 3 (valores acumulados y gauges).
- `eventos.jsonl`: cada orden y cada evento externo, con hora, origen, antes, después y
  motivo.

## 5. Herramientas fuera del servidor (`tools/idiotsavant/qwen4/vivo/`)

Lanzables por el panel (`lanzar_q4.py herramienta vivo_NOMBRE --fondo -- ARGS`),
anotadas en `COMO_PROBAR.md`. Todas corren en CPU.

- `leer.py`: biblioteca de lectura de una corrida (fragmentos, serie, eventos); decodifica
  los bits bf16.
- `reproducir.py`: sobre una corrida, simula el rechazo real (misma regla `block` de
  `rejection_sampler_utils.py`, por Monte Carlo con p = los 16 mayores + masa restante y
  la q de la variante) y da aceptados por paso por tramo, posición y ventana de tiempo.
  Primera fila obligatoria: **autocontrol**, la variante «sin cambios» contra el
  `n_acept` real registrado (diferencia y su intervalo). Escribe una `serie` y
  `eventos` con el mismo formato, en `reproducciones/<nombre>/`.
- `algoritmos/`: una interfaz única (`Algoritmo.paso(ventana) -> órdenes`) que usan por
  igual el reproductor (sin placa) y el controlador en vivo. Primeros algoritmos:
  `tau_rejilla` (τ por tramo y posición que maximiza la aceptación reproducida, con
  límite de paso 0,05), `adaptador_rapido` (entrena A y B por tramo con los pasos
  nuevos: pérdida sobre los puntajes del selector y los candidatos, promedio móvil de
  pesos, tope de distancia a la vigente), `vigia` (medianas por ventana, banda muerta,
  histéresis, escalera de α 0,25 → 0,5 → 1, bajada inmediata, corte tras N vueltas
  atrás; grupo de control como referencia).
- `controlador.py`: proceso que sigue la corrida en curso (lee los fragmentos que se van
  cerrando y `/vivo/estado`), corre los algoritmos elegidos y manda las órdenes por las
  rutas HTTP; publica su estado por `/vivo/externo`. `--simular CORRIDA` hace lo mismo
  sobre una corrida grabada, a velocidad acelerada, sin servidor.
- `informe.py`: análisis posterior de una corrida o reproducción: tabla por tramo y
  ventana, y los eventos en orden.

## 6. Engine de prueba y orden de las pruebas con comandos (después del código)

- Engine alternativo en el orquestador (`/home/usuario/Proyectos/ai`, solo archivos
  nuevos): `conf/engines/qwen4-35b-borradorvivo.conf` y carpeta
  `conf/engines/qwen4-35b-borradorvivo/` con su compose: mismo servicio `vllm-server`,
  mismo alias, misma IP 172.20.0.228, mismos puertos `8360:8320` y mismo nombre servido
  que producción; otro `container_name` y otro proyecto de compose; código del worktree
  `wt/borrador-vivo` (montando además el árbol principal, porque las `.so` del worktree
  son enlaces a él; las de `kernels/*/build` se enlazan antes); cachés propias; con
  `VLLM_Q4_VIVO=1`. Se levanta solo con producción abajo:
  `ai down qwen4 35b-idiotsavant && ai up qwen4 35b-borradorvivo`; para volver, al
  revés.
- Orden de pruebas en vivo (una por vez, avisando al dueño): (1) arranca y sirve con
  `VLLM_Q4_VIVO=1`, α = 0, τ = 1: misma aceptación que producción; (2) tramo y métricas
  por tramo; (3) captura y autocontrol del reproductor; (4) τ por orden manual y después
  por `tau_rejilla`; (5) cargar una ranura y mover α; (6) controlador completo en una
  corrida de 2–3 horas.

## 7. Dashboard (rama `feat/pestania-borrador-vivo` de spark-dashboard)

- Backend (Rust): leer las series `vllm_q4_vivo_*` (el parser cambia `vllm:` por
  `vllm_`) a un campo nuevo `borrador_vivo` de `EngineMetrics`; **historia en el
  backend** (anillo en memoria de 12 horas a una muestra cada 5 s, guardado también en
  `/data/snapshots/borrador_vivo/` para sobrevivir a un reinicio) y una ruta para
  pedirla por ventana.
- Frontend: vista nueva «Borrador vivo» junto a Overview / Cache / Requests, con
  selector de ventana (5 min a 12 h) y gráficos en el tiempo: aceptados por paso por
  tramo (vivo contra control), aceptación por posición, τ por tramo y posición, α y
  ranura/versión por tramo, pérdida del entrenador, estado del vigía y vueltas atrás,
  captura (filas por segundo, cola, descartes), órdenes por tipo; y la marca `info`
  (commit y rama) para distinguir producción de prueba en la misma dirección.
- Sus reglas (`CLAUDE.md` del repo): pruebas Rust y Vitest en el mismo cambio, commits
  convencionales. No se reconstruye ni se reinicia el contenedor del dashboard en este
  paquete.

## 8. Paquetes

| Paquete | Qué | Depende de |
|---|---|---|
| A1 | worktree, opciones, tramo, captura, corrida, métricas, rutas de solo lectura y de captura, engine de prueba en el orquestador, tanda `vivo` | — |
| C | dashboard (sección 7) | nombres de la sección 3 |
| A2 | temperatura, adaptador, órdenes y sus rutas | A1 |
| B | herramientas (sección 5) | formato de la sección 4 (A1) |
