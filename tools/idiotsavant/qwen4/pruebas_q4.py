"""Bateria corta contra el Qwen4 servido (PLAN: "Como se prueba"). ~30-40 s.

Un pedido por vez:

1. Coherencia: tres preguntas con respuesta conocida (Paris, 391, una funcion que
   compila).
2. Velocidad: un documento de diseno de un RPG (~1.500 tokens de prompt) con dos
   pedidos, prosa y codigo, cortados en ``--max-tokens``. pp = tokens del prompt /
   tiempo al primer token; tg = (tokens - 1) / (ultimo - primero), del stream. Antes
   de cada uno, un calentamiento sin medir con ``max_tokens`` 1: otro documento del
   mismo tipo (DOCUMENTO_CALENTAR) recortado al largo exacto en tokens del medido,
   para que el medido no herede nada de haber visto sus ids (filas PLE en la RAM del
   host). Medido en frio el pp salia ~3.000 o ~5.500 segun la corrida. Su tiempo va en
   la fila y en ``calentamiento_1k5`` (prosa/codigo, s; vacia en las filas de antes del
   07-12, que se midieron en frio); su pp, en ``pp_calentamiento``.
3. Consistencia: relee con prefill la prosa generada y cuenta los tokens que no son el
   argmax del modelo por mas de 0,5 nats. Sin especular da ~2 cada 100; un camino de
   decode o de verificacion roto da varias veces mas.
4. Especulacion: aceptacion por posicion, de ``/metrics`` (antes y despues), de toda
   la bateria (columnas de siempre) y ademas de cada pedido medido por separado
   (prosa, codigo, 10k): sus tokens por paso (1 sin especular) y ``ms_paso`` =
   1000 * tokens_por_paso / tg, el costo de un paso del modelo, que no depende de
   cuanto se acepto. Con especulacion el tg cambia con el texto (una cuenta que
   cambia en la ultima cifra da vuelta un empate y el texto sigue por otro lado):
   para comparar llaves, ms_paso. ``hash_prosa``/``hash_codigo`` (sha1 de los 300
   primeros ids generados) dicen si dos corridas generaron el mismo texto.
5. Velocidad con contexto largo: el documento 7 veces (~9.900 tokens, unos 5 trozos de
   2048) y el pedido de prosa. Primero un pedido de calentamiento del mismo largo que
   no se mide (el primer pedido largo despues de arrancar sale lento y erratico;
   DOCUMENTO_CALENTAR 7 veces, recortado al largo del medido; su pp va tercero en
   ``pp_calentamiento``),
   despues el medido: pp sobre el prompt entero y tg de ``TOKENS_LARGO`` tokens. Tope
   propio, ``--segundos-largo`` (60 s), despues del de la bateria.
6. Largos nuevos: un pedido de cada largo de ``LARGOS_NUEVOS`` (1403, 1611, 1789, que
   la bateria no pidio antes), una sola vez y sin calentar, y el de 1403 otra vez; pp
   de cada uno en ``pp_largos_nuevos``. Dice si el primer pedido de cada largo exacto
   paga un costo fijo (~0,1 s el 07-12). Despues, la fila ``jit``: las compilaciones de
   kernels que el monitor de vLLM vio despues del arranque (``--jit-detalle``: cada
   una, con sus constantes, en el registro del servidor).
7. Velocidad agente (solo dflash): 3 pedidos de agente APARTADOS del plan de la
   captura del reentrenamiento (``--plan-agente``, por defecto
   ``datos/t/dflash2_captura/plan.jsonl``): el de prompt mas corto, el del medio y el
   mas largo. Van los ids que opencode mando por ``/chat/completions`` (plantilla
   oficial y herramientas ya adentro), en greedy y con 600 tokens; tok/paso,
   aceptacion por posicion y tg de cada uno y el promedio (``tpp_agente``,
   ``tg_agente``, ``acep_agente``). Sin el plan, la fila dice por que se salteo.
8. Banco apartado (solo dflash, ``--banco-apartado BANCO --json-apartado SALIDA``):
   el de las vueltas de ``dflash2_rdsm_q4.py`` (``dflash2_vueltas.py``); cada pedido
   con 600 tokens en greedy y con el muestreo de opencode de su perfil (semilla fija
   por pedido): filas ``apartado`` por pedido y ``apartado prom`` por muestreo y tipo;
   las mediciones y los promedios van a ``SALIDA`` (no a ``pruebas.tsv``).

Con ``--kl`` (solo ``base``, con o sin llaves) corre otra bateria en vez de 1 a 5: las
primeras ``--kl-ventanas`` (4) ventanas de ``datos/calib.eval.npy`` (4.096 tokens) van
como prompt de ids con ``prompt_logprobs`` = ``--kl-k`` (20) y ``max_tokens`` 1: el
servidor devuelve el top-20 de cada posicion (prefill en trozos de 2048) y los ids del
prompt (``prompt_token_ids``), que tienen que ser los de la ventana. Puntaje en
``kl_servido_q4.py``: KL(ref || servido) con ``referencia.kl_topk`` contra
``datos/t/ref_ed.npz``, top-1 igual, cobertura y NLL por tramo de posicion (0-64,
64-512, 512-1024, 1024-2048, 2048-4095 y 64 posiciones a cada lado de 512 y de 2048), y
lo mismo contra cada ``--sim`` (un .npz del simulador). Antes de levantar valida las
entradas y mide en los ``--sim`` el sesgo del estimador (la KL recortada al top-20
contra la exacta que guardaron). Filas en ``datos/t/kl_servido.tsv``; el top-20 servido
en ``datos/t/kl/servido_CONFIG.npz``. Registros con ``+kl`` al final de CONFIG.

Varios conjuntos en un solo arranque: ``--kl-eval A B C --kl-ref a b c`` (pares en
orden, mismos largos; los nombres son los de los archivos de ventanas). Todos se
validan antes de levantar; despues, por conjunto, su bateria (con su tope
``--segundos-kl``), su top-20 en ``servido_CONFIG+NOMBRE.npz``, sus filas en el TSV con
la columna ``eval`` = NOMBRE y una fila ``kl resumen`` en el panel (KL sobre todas las
posiciones). ``--sim`` va solo con un conjunto (el simulador es de unas ventanas).

Con ``--kl-decode`` (va con ``--kl``), en el mismo arranque y despues del prefill de
cada conjunto, el camino de decode: por ventana un pedido con prompt = los primeros
``--kl-decode-prompt`` (64) ids y el resto forzado por el trace replay del runner V2
(``--enable-trace-replay``; ``vllm_xargs={"trace_decode_token_ids": ...}``, que el
protocolo de completions pasa a SamplingParams), ``logprobs`` = k: cada posicion desde
P-1 es un paso de decode y sus logprobs (los de la distribucion real: el sampler pisa el
token antes de juntarlos) se puntuan igual que los del prefill. Un procesador de logits
propio no sirve: obliga al runner V1, que no prepara las entradas del PLE. De a un
pedido (cada paso de 1 fila: el camino de SK-55): filas ``kl decode ventana`` (eco
generado = forzado, tok/s con los logprobs), ``eco decode ok N/N`` y ``decode uno por
vez`` (de ``vllm:iteration_tokens_total``: un paso de prefill por ventana y todos los
demas de 1 token). Con ``--kl-decode-lote`` (apagado: el Qwen4 nunca se sirvio con mas
de un pedido), despues las mismas ventanas a la vez, con ``--max-num-seqs`` = ventanas.
Top-20 en ``servido_CONFIG[+NOMBRE]+decode.npz`` y ``+decode_lote.npz``, con las
posiciones 0..P-2 copiadas del prefill (la clave ``desde`` dice desde donde es
decode); filas en el TSV con ``eval`` = NOMBRE+decode.

Levanta el servidor (``servir_q4.sh MODO``) y espera ``/health`` hasta ``--carga``
(5 min): si vLLM muere o se cuelga, corta y muestra el registro. Recien con el
servidor arriba corre el reloj de ``--segundos`` (30 s) para los puntos 1 a 4; lo que
no entra se corta. Agrega una fila a ``datos/t/pruebas.tsv``. Si algo falla (vLLM muere
al arrancar, una llave no llega, el servidor se cae) la ultima fila del panel es
``fallo MAL`` con la ultima linea de error del registro del servidor.

    python tools/idiotsavant/qwen4/pruebas_q4.py mtp2
"""

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import types
import urllib.request

import registro_servidor

# El vllm es el del arbol desde el que se lanza (el .venv instala el principal):
# llaves_q4.revisar_vllm lo comprueba en la fila vllm.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import candado_gpu  # noqa: E402
import kl_servido_q4  # noqa: E402
import llaves_q4  # noqa: E402
from panel_q4 import (  # noqa: E402
    Panel,
    al_fondo,
    bajar,
    mmss,
    para_archivo,
    plano,
    ultima_linea,
)

from vllm.idiotsavant.opciones import TAPS_HC  # noqa: E402
from vllm.idiotsavant.opciones import tap_hc as tap_del_config  # noqa: E402

FIN_RAZONAMIENTO = 248069
FIN = [248044, 248046]
# Velocidad con contexto largo (punto 5 de la cabecera).
COPIAS_LARGO = 7
MINIMO_LARGO = 9_500
TOKENS_LARGO = 256

DOCUMENTO = """\
# Las Brasas de Velmora — documento de diseño

## Premisa

Velmora es un pueblo minero construido sobre una grieta que respira calor. Hace cuarenta
años la Compañía del Hierro Gris selló las galerías profundas después de que una
cuadrilla entera desapareció en el nivel siete. Ahora las brasas del fondo volvieron a
encenderse: de noche, los pozos ventilan un humo naranja y los perros del pueblo no
paran de ladrar. El jugador es Ilse Carrán, hija de una de las mineras desaparecidas,
que vuelve al pueblo con una lámpara de aceite, una pica vieja y la libreta de su madre.

## Tono

Melancólico pero no desesperado. El pueblo está cansado, no muerto: hay un almacén que
fía, una cantina donde todavía se canta los viernes y un cura que sabe más de geología
que de teología. El peligro es real, pero el juego premia la curiosidad y la paciencia
más que la fuerza.

## Personajes

- **Ilse Carrán** (jugadora): 28 años, cartógrafa. Empieza con 30 puntos de vida, 6 de
  ataque, 3 de defensa y 2 de suerte. Sabe leer los mapas viejos de la Compañía.
- **Tobías Lenz**: dueño del almacén. Vende vendas (curan 8), aceite para la lámpara y
  una pica reforzada (+3 de ataque) por 40 monedas. Le debe un favor a la madre de Ilse.
- **La hermana Odila**: monja y ex ingeniera de minas. Si Ilse le lleva tres muestras de
  mineral distintas, le explica qué hay en el nivel siete y le da un amuleto de cuarzo
  (+2 de defensa).
- **Ramiro "el Sordo"**: único sobreviviente de la cuadrilla. No habla; dibuja. Si Ilse
  le muestra la libreta, dibuja el camino a la cámara sellada.
- **El Capataz de Ceniza**: lo que quedó del capataz de la cuadrilla. Jefe final, en el
  nivel siete. 60 puntos de vida, 11 de ataque, 5 de defensa. Cada tres turnos respira
  brasas: 6 de daño que ignora la defensa, salvo que la lámpara esté apagada ese turno.

## Mapa

El juego tiene cinco lugares conectados así:

1. **Plaza de Velmora** → almacén, capilla, boca de la mina.
2. **Almacén de Lenz** → plaza.
3. **Capilla** → plaza.
4. **Galerías altas (niveles 1 a 3)** → boca de la mina, galerías bajas.
5. **Galerías bajas (niveles 4 a 7)** → galerías altas; la cámara sellada del nivel 7
   solo se abre con el dibujo de Ramiro.

Ramiro está en la plaza, sentado al lado del pozo seco.

## Enemigos

| Enemigo | Dónde | Vida | Ataque | Defensa | Monedas | Suelta |
| --- | --- | --- | --- | --- | --- | --- |
| Rata de hollín | galerías altas | 8 | 3 | 0 | 2 | — |
| Murciélago de brasa | galerías altas | 10 | 4 | 1 | 3 | muestra de azufre |
| Minero hueco | galerías bajas | 18 | 6 | 2 | 6 | muestra de pirita |
| Escarabajo de magma | galerías bajas | 22 | 7 | 4 | 8 | muestra de obsidiana |

En cada paso por una galería hay 60 % de probabilidad de encuentro. En las altas salen
ratas y murciélagos con la misma probabilidad; en las bajas, mineros huecos y
escarabajos.

## Combate

Por turnos. En su turno Ilse elige: atacar, usar una venda, apagar o encender la
lámpara, o huir.

- **Atacar**: daño = ataque + un dado de 1 a 4 − defensa del enemigo, mínimo 1. Con
  probabilidad igual a suerte × 5 %, el golpe es crítico y hace el doble.
- **Venda**: cura 8 sin pasar de la vida máxima. Gasta el turno.
- **Lámpara**: apagarla hace que los enemigos tengan 30 % de errar, pero Ilse también
  pega con −2. Encenderla de nuevo gasta el turno.
- **Huir**: 50 % de éxito; no se puede huir del Capataz.

El enemigo ataca con la misma fórmula. Si Ilse llega a 0, el juego termina con un
epílogo corto que dice hasta qué nivel llegó.

## Progresión

Cada enemigo da experiencia igual a su vida inicial. Cada 30 de experiencia Ilse sube de
nivel: +5 de vida máxima, +1 de ataque y se cura entera. El nivel máximo es 5.

## Objetivo y finales

Para ganar hay que juntar las tres muestras (azufre, pirita y obsidiana), llevarlas a la
hermana Odila, mostrarle la libreta a Ramiro y vencer al Capataz en la cámara sellada.

- **Final bueno**: si Ilse le habló a Ramiro antes de bajar, al vencer al Capataz
  encuentra la placa de identificación de su madre y una carta. El pueblo vuelve a
  cantar.
- **Final amargo**: si no le habló, vence igual, pero la cámara se derrumba y no
  recupera nada.

## Interfaz

Texto en la terminal, en castellano. Cada pantalla muestra el lugar, la vida, las
monedas, el nivel y las opciones numeradas. Los diálogos son cortos, de dos o tres
líneas, y cada personaje tiene una muletilla propia. Nada de colores ni dependencias
fuera de la biblioteca estándar. Tiene que poder jugarse entero en 15 o 20 minutos.
"""

# Calentamiento de las filas de velocidad: un documento del mismo tipo con otro
# contenido (otros n-gramas, otras filas de la tabla PLE en la RAM del host), recortado
# al largo exacto del pedido medido (``mismo_largo``). Tiene que tener mas tokens que
# DOCUMENTO: lo revisa test_el_calentamiento_tiene_otro_contenido_y_el_mismo_largo.
DOCUMENTO_CALENTAR = """\
# El Faro de Quillén — documento de diseño

## Premisa

Quillén es una isla de pescadores al sur del golfo, unida al continente por una
balsa que cruza dos veces por semana. El faro del cabo lleva once inviernos apagado
desde que el guardián Abelardo Sosa se perdió en el temporal del ochenta y nueve. Esta
primavera la luz volvió a girar sola, siempre a las tres y cuarto de la madrugada, y
las redes salen del agua llenas de algas blancas que nadie había visto. La jugadora es
Marisa Ocampo, sobrina del guardián, buzo de la marina retirada, que llega con un
farol a querosén, un cuchillo de mariscador y el cuaderno de bitácora de su tío.

## Tono

Húmedo, lento y un poco irónico. La isla vive del bacalao seco, del chisme y de la
radio a pilas del bar El Ancla. La gente desconfía de los de afuera pero comparte el
mate. El misterio pesa más que la amenaza: el juego premia escuchar a los vecinos y
anotar los horarios de la marea antes que pelear.

## Personajes

- **Marisa Ocampo** (jugadora): 34 años, buzo. Empieza con 34 puntos de aliento, 5 de
  fuerza, 4 de temple y 3 de intuición. Puede bucear dos turnos sin perder aliento.
- **Doña Fermina Ruiz**: dueña del bar El Ancla. Vende caldo de pescado (devuelve 10 de
  aliento), mechas para el farol y un arpón de acero (+4 de fuerza) por 55 conchas.
  Fue novia de Abelardo hace treinta años y todavía guarda sus cartas.
- **El maestro Gaspar Ibarra**: único docente de la escuela rural y aficionado a la
  astronomía. Si Marisa le trae cuatro algas de colores distintos, le explica la
  corriente fría que entra por la gruta y le presta un sextante (+2 de temple).
- **Nahuel, el chico de los botes**: once años, no le teme a nada. Conoce cada roca del
  arrecife y, si Marisa le enseña a leer la bitácora, la guía hasta la escalera
  sumergida del faro.
- **La Sirena de Sal**: una figura hecha de espuma y redes podridas que habita la sala
  de la lente. Jefa final. 70 de aliento, 12 de fuerza, 6 de temple. Cada cuatro turnos
  canta: 7 de daño que ignora el temple, salvo que el farol esté tapado ese turno.

## Mapa

La isla tiene seis lugares:

1. **Muelle viejo** → bar El Ancla, escuela, sendero del cabo.
2. **Bar El Ancla** → muelle viejo.
3. **Escuela rural** → muelle viejo.
4. **Sendero del cabo** → muelle viejo, playa de los naufragios, base del faro.
5. **Playa de los naufragios** → sendero del cabo; tiene la gruta de la corriente fría.
6. **Base del faro** → sendero del cabo; la escalera sumergida lleva a la sala de la
   lente y solo se encuentra con la guía de Nahuel.

Nahuel pasa el día en el muelle viejo, arreglando un bote que nunca termina.

## Criaturas

| Criatura | Dónde | Aliento | Fuerza | Temple | Conchas | Deja |
| --- | --- | --- | --- | --- | --- | --- |
| Cangrejo ermitaño gris | sendero del cabo | 9 | 3 | 1 | 2 | — |
| Gaviota ciega | sendero del cabo | 7 | 4 | 0 | 2 | alga roja |
| Pulpo de grieta | playa de los naufragios | 16 | 5 | 2 | 5 | alga verde |
| Ahogado de sal | gruta de la corriente | 24 | 8 | 3 | 9 | alga negra |
| Medusa farolera | escalera sumergida | 20 | 6 | 5 | 7 | alga dorada |

Cada vez que Marisa recorre un lugar con criaturas hay 55 % de probabilidad de
cruzarse con una. En el sendero salen cangrejos y gaviotas por igual; en la playa,
pulpos; en la gruta, ahogados; en la escalera, medusas.

## Enfrentamiento

Por turnos. En el suyo Marisa elige: golpear, tomar caldo, tapar o destapar el farol,
contener la respiración o retirarse.

- **Golpear**: daño = fuerza + un dado de 1 a 6 − temple de la criatura, mínimo 1. Con
  probabilidad igual a intuición × 4 %, el golpe encuentra un punto débil y hace el
  triple.
- **Caldo**: devuelve 10 de aliento sin pasar del máximo. Gasta el turno.
- **Farol**: taparlo hace que las criaturas fallen 25 % de las veces, pero Marisa
  golpea con −3. Destaparlo gasta el turno.
- **Contener la respiración**: el próximo daño recibido se reduce a la mitad; solo una
  vez por enfrentamiento.
- **Retirarse**: 45 % de éxito; no hay retirada posible frente a la Sirena.

La criatura responde con la misma fórmula. Si el aliento de Marisa llega a 0, la marea
la devuelve al muelle con la mitad de las conchas y un día perdido.

## Progresión

Cada criatura da experiencia igual a su aliento inicial más su fuerza. Con 40 de
experiencia Marisa sube de rango: +6 de aliento máximo, +1 de fuerza, +1 de temple
cada dos rangos, y recupera todo el aliento. El rango máximo es 6.

## Objetivo y finales

Para ganar hay que juntar las cuatro algas (roja, verde, negra y dorada), llevarlas al
maestro Gaspar, enseñarle la bitácora a Nahuel, bajar por la escalera sumergida y
vencer a la Sirena de Sal en la sala de la lente antes de la tercera luna llena.

- **Final del regreso**: si Marisa leyó las cartas de doña Fermina antes de subir,
  encuentra a Abelardo dormido dentro de la lente, flaco pero vivo, y la isla vuelve a
  tener guardián.
- **Final de la marea**: si no las leyó, vence igual, pero el faro se apaga para siempre
  y solo queda el sombrero del tío flotando en el agua.
- **Final perdido**: si pasa la tercera luna llena, la luz gira sola para siempre y la
  balsa deja de cruzar.

## Interfaz

Texto en la terminal, en castellano. Cada pantalla muestra el lugar, el aliento, las
conchas, el rango, la fase de la luna y las opciones numeradas. Los diálogos son de una
a tres líneas y cada vecino repite un refrán propio del mar. Sin colores ni
dependencias fuera de la biblioteca estándar. Una partida completa dura entre 20 y 25
minutos.
"""

PEDIDO_CALENTAR = "Resumí este documento en diez líneas, una por sección."

PEDIDOS = {
    "prosa": (
        "Con este documento, escribí en prosa el prólogo del juego: la noche en que "
        "Ilse vuelve a Velmora, desde que baja del tren hasta que ve el humo naranja "
        "salir de la boca de la mina. Unas 700 palabras, en castellano rioplatense, "
        "con los personajes y el tono del documento. Solo el relato, sin títulos ni "
        "notas."
    ),
    "codigo": (
        "Implementá el juego completo que describe este documento, en un solo archivo"
        " de Python 3 que se juegue en la terminal: mapa, personajes con sus "
        "diálogos, tienda, enemigos, combate con la lámpara, experiencia y niveles, "
        "el Capataz y los dos finales. Respetá los números del documento. Usá solo la"
        " biblioteca estándar. Devolvé únicamente el código en un bloque ```python."
    ),
}


COHERENCIA = [
    ("¿Cuál es la capital de Francia? Respondé en una oración.", r"Par[ií]s"),
    ("¿Cuánto es 17 por 23? Respondé solo el número.", r"\b391\b"),
    (
        "Escribí una función de Python que devuelva el n-ésimo número de Fibonacci. "
        "Solo el código en un bloque ```python.",
        None,
    ),
]


# Pedidos sin el documento (solo en ingles: la funcion estilo HumanEval).
SUELTOS: dict[str, str] = {}
# reasoning_effort de la plantilla en los pedidos de velocidad (--esfuerzo; la
# coherencia va siempre con "low"). Sin el, la plantilla del Qwen4 usa "high".
ESFUERZO = "low"
_ES = types.SimpleNamespace(
    DOCUMENTO=DOCUMENTO, DOCUMENTO_CALENTAR=DOCUMENTO_CALENTAR,
    PEDIDO_CALENTAR=PEDIDO_CALENTAR, PEDIDOS=PEDIDOS, SUELTOS={},
    COHERENCIA=COHERENCIA, COPIAS_LARGO=COPIAS_LARGO)


def idioma(a) -> str:
    """"en" con dflash (DECISIONES fila 42: "las pruebas de dflash2 hacelas todas en
    ingles"), salvo ``--es``; "es" en los otros modos (los hashes de la candidata)."""
    return "en" if a.modo == "dflash" and not getattr(a, "es", False) else "es"


def esfuerzo(a) -> str:
    """El ``reasoning_effort`` de la corrida: ``--esfuerzo`` si vino; si no, "high"
    con dflash (DECISIONES fila 42: el dueño codifica con thinking alto) y "low" en
    los otros modos (los hashes de la candidata)."""
    if getattr(a, "esfuerzo", None):
        return a.esfuerzo
    return "high" if a.modo == "dflash" else "low"


def usar_textos(lengua: str) -> None:
    """Pone los textos de la bateria en ``lengua`` ("es" los de aca, "en" los de
    textos_en_q4.py): documento, calentamiento, pedidos, coherencia y copias del
    largo."""
    global DOCUMENTO, DOCUMENTO_CALENTAR, PEDIDO_CALENTAR, PEDIDOS, SUELTOS
    global COHERENCIA, COPIAS_LARGO
    if lengua == "es":
        f = _ES
    else:
        import textos_en_q4 as f
    DOCUMENTO, DOCUMENTO_CALENTAR = f.DOCUMENTO, f.DOCUMENTO_CALENTAR
    PEDIDO_CALENTAR, PEDIDOS, SUELTOS = f.PEDIDO_CALENTAR, f.PEDIDOS, f.SUELTOS
    COHERENCIA, COPIAS_LARGO = f.COHERENCIA, f.COPIAS_LARGO


def prompt_ids(tk, pedido: str, esfuerzo: str | None = None) -> list[int]:
    ids = tk.apply_chat_template(
        [{"role": "user", "content": pedido}],
        add_generation_prompt=True,
        tokenize=True,
        reasoning_effort=esfuerzo or ESFUERZO,
    )
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


def prompt_largo(tk, etiqueta: str, documento: str | None = None,
                 pedido: str | None = None) -> list[int]:
    """El documento COPIAS_LARGO veces y el pedido de prosa, como el largo de
    perfil_q4.py, con ``etiqueta`` al principio."""
    documento = DOCUMENTO if documento is None else documento
    pedido = PEDIDOS["prosa"] if pedido is None else pedido
    texto = "\n\n".join([documento] * COPIAS_LARGO)
    return prompt_ids(tk, f"({etiqueta})\n\n{texto}\n---\n\n{pedido}")


COLA_CALENTAR = 8


def mismo_largo(ids: list[int], n: int, cola: int = COLA_CALENTAR) -> list[int]:
    """``n`` tokens de ``ids``: los primeros ``n - cola`` y los ultimos ``cola`` (el fin
    del pedido y el comienzo del turno del asistente)."""
    if len(ids) < n:
        raise SystemExit(f"calentamiento: {len(ids)} tokens, hacen falta {n} "
                         "(DOCUMENTO_CALENTAR quedo corto)")
    return ids[:n - cola] + ids[len(ids) - cola:]


def prompt_calentar(tk, medido: list[int], largo: bool = False) -> list[int]:
    """El calentamiento de un pedido de velocidad: DOCUMENTO_CALENTAR (una vez, o
    COPIAS_LARGO veces para el de 10k) con PEDIDO_CALENTAR, recortado al largo exacto
    de ``medido``. Mismo tipo de texto y mismo largo, otro contenido: un costo que
    dependa de haber visto esos mismos ids no se esconde."""
    if largo:
        ids = prompt_largo(tk, "calentamiento", DOCUMENTO_CALENTAR, PEDIDO_CALENTAR)
    else:
        ids = prompt_ids(tk, DOCUMENTO_CALENTAR + "\n---\n\n" + PEDIDO_CALENTAR)
    return mismo_largo(ids, len(medido))


def especulacion(antes: dict, despues: dict) -> tuple[float, list[float]] | None:
    """(tokens por paso, aceptacion por posicion) entre dos lecturas de /metrics, o
    None si no hubo borradores (sin especular)."""
    if not despues.get("vllm:spec_decode_num_drafts"):
        return None
    d = {k: [x - y for x, y in zip(v, antes.get(k, [0.0] * len(v)))]
         for k, v in despues.items()}
    borradores = d["vllm:spec_decode_num_drafts"][0]
    if borradores <= 0:
        return None
    pos = d.get("vllm:spec_decode_num_accepted_tokens_per_pos", [])
    tpp = 1 + d["vllm:spec_decode_num_accepted_tokens"][0] / borradores
    return tpp, [x / borradores for x in pos]


def ms_paso(tpp: float, tg: float | None) -> float | None:
    """Milisegundos por paso del modelo: cada paso entrega ``tpp`` tokens."""
    return 1000 * tpp / tg if tg else None


def huella(ids: list[int], n: int = 300) -> str:
    """sha1 corto de los primeros ``n`` ids generados."""
    return hashlib.sha1(",".join(map(str, ids[:n])).encode()).hexdigest()[:10]


def huella_todo(ids: list[int]) -> str:
    """sha1 corto de TODOS los ids generados y cuantos cubre: ``<hash>/<n>``."""
    return f"{huella(ids, len(ids))}/{len(ids)}"


def guardar_ids(a, fila: dict, caso: str, r: dict) -> None:
    """La huella completa de un caso en ``hash_<caso>_todo`` y sus ids generados en el
    adjunto ``ids_<caso>`` (``comparar_ids`` ubica el primer token distinto)."""
    fila[f"hash_{caso}_todo"] = huella_todo(r["ids"])
    adjunto(a, f"ids_{caso}", json.dumps({"ids": r["ids"],
                                          "cortado": bool(r["cortado"])}))


def medido(s, nombre: str, ids: list[int], max_tokens: int, limite: float,
           muestreo: dict | None = None) -> dict:
    """``generar`` con su propia lectura de /metrics antes y despues: agrega ``tpp``
    (tokens por paso de este pedido, 1 sin especular), ``acep`` y ``ms_paso``."""
    antes = s.metricas()
    extra = {"muestreo": muestreo} if muestreo else {}
    r = s.generar(nombre, ids, max_tokens, limite, **extra)
    e = especulacion(antes, s.metricas())
    r["tpp"], r["acep"] = e if e else (1.0, [])
    r["ms_paso"] = ms_paso(r["tpp"], r["tg"])
    return r


def texto_paso(r: dict) -> str:
    """El pedazo de fila con tokens por paso, aceptacion y ms por paso."""
    acep = ",".join(f"{x:.2f}" for x in r["acep"]) or "-"
    ms = f"{r['ms_paso']:.2f}" if r["ms_paso"] else "-"
    return f"tok/paso {r['tpp']:.2f} (acep {acep})  ms/paso {ms}"


def compila(texto: str) -> bool | None:
    bloques = re.findall(r"```python\n(.*?)```", texto, re.S)
    if not bloques:
        return None
    try:
        compile(max(bloques, key=len), "juego.py", "exec")
        return True
    except SyntaxError:
        return False


def adjunto(a, sufijo: str, texto: str) -> pathlib.Path | None:
    """Texto largo de una fila (el panel corta las filas a 140 caracteres) en
    ``datos/t/adj/SELLO_SUFIJO.txt``; el sello de la corrida va en la fila ``sello``."""
    d = getattr(a, "adjuntos", None)
    if d is None:
        return None
    d.mkdir(parents=True, exist_ok=True)
    ruta = d / f"{a.sello}_{sufijo}.txt"
    ruta.write_text(texto)
    return ruta


_AUTOTUNE_PREFIJO = re.compile(r"^\((?:\w+_)?(?:Worker_)?TP(\d+)[^)]*\)\s?")


def leer_autotune(texto: str) -> list[tuple[str, str, str, str]]:
    """Las elecciones del autotune de Triton en el registro del servidor (con
    TRITON_PRINT_AUTOTUNING=1): (rango, kernel, key, config ganadora), en orden. Triton
    las imprime en cuatro lineas; vLLM antepone ``(Worker_TPn pid=...)`` a las de cada
    rango (rango "-" sin prefijo)."""
    abiertos: dict[str, list[str]] = {}
    salida: list[tuple[str, str, str, str]] = []
    ultimo = "-"
    for ln in texto.splitlines():
        m = _AUTOTUNE_PREFIJO.match(ln)
        # una continuacion sin prefijo es del ultimo rango que abrio una eleccion
        rango = m.group(1) if m else ultimo
        cuerpo = ln[m.end():] if m else ln
        if cuerpo.startswith("Triton autotuning for function "):
            abiertos[rango] = [cuerpo[len("Triton autotuning for function "):]
                               .rstrip(","), "", ""]
            ultimo = rango
        elif rango in abiertos and cuerpo.startswith("with key as "):
            abiertos[rango][1] = cuerpo[len("with key as "):].rstrip(",")
        elif rango in abiertos and cuerpo.startswith("best config selected: "):
            fn, key, _ = abiertos.pop(rango)
            salida.append((rango, fn, key,
                           cuerpo[len("best config selected: "):].rstrip(";")))
    return salida


def revisar_autotune(log: pathlib.Path, panel, a, fila: dict) -> None:
    """Fila ``autotune`` (con --autotune): cuantas elecciones hizo Triton por rango y
    la huella del conjunto (rango, kernel, key, config); el detalle en un adjunto.
    Dos arranques con la misma huella eligieron lo mismo."""
    elecciones = leer_autotune(registro_servidor.leer(log))
    texto = "".join("\t".join(e) + "\n" for e in elecciones)
    h = hashlib.sha1(texto.encode()).hexdigest()[:10] if elecciones else ""
    fila["huella_autotune"] = h
    if not elecciones:
        panel.anotar("autotune     MAL ninguna eleccion de Triton en el registro del "
                     "servidor (TRITON_PRINT_AUTOTUNING=1)")
        return
    ruta = adjunto(a, "autotune", texto)
    por_rango: dict[str, int] = {}
    for r, *_ in elecciones:
        por_rango[r] = por_rango.get(r, 0) + 1
    partes = " ".join(f"r{r} {n}" for r, n in sorted(por_rango.items()))
    panel.anotar(f"autotune     ok huella {h}: {partes} elecciones; detalle "
                 f"{ruta.name if ruta else '-'}")


def comparar_pasadas(ra: dict, rb: dict) -> dict:
    """Dos pasadas del mismo pedido con logprobs: si el top del primer token generado
    (sale solo del prefill) es igual bit a bit, la diferencia maxima de logprob hasta
    el primer token distinto y el margen 1.o - 2.o en esa posicion en cada pasada."""
    def dif(x: dict, y: dict) -> float:
        """Sobre los tokens que estan en los dos top; inf solo sin ninguno comun."""
        comunes = set(x) & set(y)
        if not comunes:
            return float("inf")
        return max(abs(x[k] - y[k]) for k in comunes)

    def margen(d: dict) -> float | None:
        v = sorted(d.values(), reverse=True)
        return v[0] - v[1] if len(v) > 1 else None

    ta, tb = ra.get("top") or [], rb.get("top") or []
    pos = next((i for i, (x, y) in enumerate(zip(ra["ids"], rb["ids"])) if x != y),
               None)
    hasta = len(ta) if pos is None else pos
    difs = [dif(ta[i], tb[i]) for i in range(min(hasta, len(ta), len(tb)))]
    return {
        "con_top": bool(ta and tb),
        "primero_igual": bool(ta and tb) and ta[0] == tb[0],
        "dif_primero": dif(ta[0], tb[0]) if ta and tb else None,
        "comunes_primero": len(set(ta[0]) & set(tb[0])) if ta and tb else None,
        "top_primero": len(ta[0]) if ta else None,
        "pos": pos,
        "dif_max": max(difs, default=0.0),
        "pos_dif_max": difs.index(max(difs)) if difs else None,
        "margen": (None if pos is None or pos >= min(len(ta), len(tb))
                   else (margen(ta[pos]), margen(tb[pos]))),
    }


def _g(x) -> str:
    return "-" if x is None else f"{x:.3g}"


def repetir_prosa(s, a, fila: dict, ids: list[int], panel) -> None:
    """Filas ``repite``: el mismo pedido de prosa medido dos veces mas en este arranque
    (300 tokens, los de la huella, con el top-20 de logprobs). ``repite``: los tres
    hashes iguales (el medido y las dos pasadas). ``repite lp``: separa prefill de
    decode entre las dos pasadas: el top del primer token generado (solo prefill)
    igual bit a bit o su diferencia maxima, la diferencia maxima de logprob hasta el
    primer token distinto y el margen 1.o - 2.o ahi. Las dos pasadas, en un adjunto."""
    primero = fila.get("hash_prosa")
    if not primero:
        return
    limite = time.perf_counter() + a.segundos_largo
    ra = s.generar("repite prosa 1/2", ids, 300, limite, logprobs=20)
    rb = s.generar("repite prosa 2/2", ids, 300, limite, logprobs=20)
    ha, hb = huella(ra["ids"]), huella(rb["ids"])
    h = fila["hash_prosa_repite"] = ha if ha == hb else f"{ha}/{hb}"
    adjunto(a, "prosa_repite", json.dumps(
        {"pasadas": [{"ids": r["ids"], "texto": r["texto"],
                      "top": [{str(k): v for k, v in d.items()} for d in r["top"]]}
                     for r in (ra, rb)]}))
    cortado = any(r["cortado"] or r["generados"] < 300 for r in (ra, rb))
    ok = ha == hb == primero and not cortado
    antes = fila.get("_ids_prosa") or []
    dif = next((i for i, (x, y) in enumerate(zip(antes, ra["ids"])) if x != y), None)
    corte = ", cortado" if cortado else ""
    marca = "ok " if ok else "MAL"
    panel.anotar(f"repite       {marca} prosa 2 veces mas: hash {h} (medido {primero})"
                 f"{corte}{'' if dif is None else f', 1.o distinto del medido: {dif}'}")
    c = comparar_pasadas(ra, rb)
    if not c["con_top"]:
        panel.anotar("repite lp    MAL el servidor no devolvio logprobs")
        return
    lugar = ("prefill" if not c["primero_igual"] else
             "decode" if c["pos"] is not None or c["dif_max"] else "-")
    m = c["margen"]
    margen = "-" if m is None else "/".join(map(_g, m))
    comunes = f"{c['comunes_primero']}/{c['top_primero']}"
    fila["repite_lp"] = (f"{lugar}|{_g(c['dif_primero'])}|{comunes}|{c['pos']}|"
                         f"{_g(c['dif_max'])}|{margen}")
    primero = ("igual" if c["primero_igual"] else
               f"dif {_g(c['dif_primero'])} en {comunes} comunes")
    panel.anotar(
        f"repite lp    {'ok ' if lugar == '-' else 'MAL'} {lugar}: 1.er token "
        f"{primero}"
        f"; 1.o distinto {c['pos']}; dif max {_g(c['dif_max'])} "
        f"(pos {c['pos_dif_max']}); margen 1-2 ahi {margen}")


def por_que_no_compila(texto: str) -> str:
    """El motivo de una fila de coherencia de codigo MAL: sin bloque cerrado o el
    SyntaxError del bloque mas largo."""
    bloques = re.findall(r"```python\n(.*?)```", texto, re.S)
    if not bloques:
        return "sin bloque ```python cerrado"
    try:
        compile(max(bloques, key=len), "juego.py", "exec")
    except SyntaxError as e:
        return f"SyntaxError linea {e.lineno}: {e.msg}"
    return "compila"


class Servidor:
    def __init__(self, url: str, panel: Panel) -> None:
        self.url = url.rstrip("/")
        self.panel = panel

    def _post(self, ruta: str, cuerpo: dict, timeout: float, stream: bool = False):
        pedido = urllib.request.Request(
            self.url + ruta,
            data=json.dumps(cuerpo).encode(),
            headers={"Content-Type": "application/json"},
        )
        r = urllib.request.urlopen(pedido, timeout=timeout)
        return r if stream else json.loads(r.read())

    def arriba(self) -> bool:
        try:
            urllib.request.urlopen(self.url + "/health", timeout=3)
            return True
        except OSError:
            return False

    def texto_metricas(self) -> str:
        return urllib.request.urlopen(self.url + "/metrics", timeout=10).read().decode()

    def metricas(self) -> dict[str, list[float]]:
        texto = self.texto_metricas()
        out: dict[str, list[float]] = {}
        patron = r"(vllm:spec_decode_[a-z_]+?)(?:_total)?(\{.*\})? (\S+)$"
        for linea in texto.splitlines():
            m = re.match(patron, linea)
            if m:
                out.setdefault(m.group(1), []).append(float(m.group(3)))
        return out

    def generar(self, nombre: str, ids: list[int], max_tokens: int, limite: float,
                logprobs: int | None = None, muestreo: dict | None = None):
        """Greedy por stream; corta al llegar a ``limite`` (reloj perf_counter). Con
        ``logprobs``, el top de cada token generado en ``r["top"]`` ({id: logprob}).
        ``muestreo`` (temperature, top_p, top_k, seed) reemplaza al greedy."""
        cuerpo = {
            "model": "q4",
            "prompt": ids,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stop_token_ids": FIN,
            "skip_special_tokens": False,
            "return_token_ids": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if logprobs:
            cuerpo["logprobs"] = logprobs
            cuerpo["return_tokens_as_token_ids"] = True
        cuerpo.update(muestreo or {})
        top: list[dict[int, float]] = []
        self.panel.prueba = f"{nombre}: prefill de {len(ids)} tokens"
        t0 = time.perf_counter()
        primero = ultimo = None
        texto: list[str] = []
        gen: list[int] = []
        cortado = False
        r = self._post("/v1/completions", cuerpo, max(1.0, limite - t0), stream=True)
        with r:
            for linea in r:
                if time.perf_counter() > limite:
                    cortado = True
                    break
                linea = linea.decode().strip()
                if not linea.startswith("data: ") or linea == "data: [DONE]":
                    continue
                for c in json.loads(linea[6:]).get("choices", []):
                    nuevos = c.get("token_ids") or []
                    if nuevos or c.get("text"):
                        ahora = time.perf_counter()
                        primero = primero or ahora
                        ultimo = ahora
                        texto.append(c.get("text") or "")
                        gen.extend(nuevos)
                        lp = (c.get("logprobs") or {}) if logprobs else {}
                        for d in lp.get("top_logprobs") or []:
                            top.append({int(k.rsplit(":", 1)[-1]): v
                                        for k, v in (d or {}).items()})
                        cola = plano("".join(texto[-40:]))[-120:]
                        self.panel.prueba = f"{nombre}: {len(gen)} tokens | {cola}"
        n = len(gen)
        return {
            "texto": "".join(texto),
            "ids": gen,
            "prompt": len(ids),
            "generados": n,
            "cortado": cortado,
            "top": top,
            "pp": len(ids) / (primero - t0) if primero else None,
            "tg": (n - 1) / (ultimo - primero) if n > 1 and ultimo > primero else None,
        }

    def no_argmax(self, prompt: list[int], gen: list[int], limite: float) -> int:
        self.panel.prueba = f"consistencia: releyendo {len(gen)} tokens con prefill"
        r = self._post(
            "/v1/completions",
            {
                "model": "q4",
                "prompt": prompt + gen,
                "max_tokens": 1,
                "prompt_logprobs": 1,
            },
            max(1.0, limite - time.perf_counter()),
        )
        plp = r["choices"][0]["prompt_logprobs"]
        malos = 0
        for i, t in enumerate(gen):
            d = plp[len(prompt) + i]
            top = max(d.values(), key=lambda x: x["logprob"])["logprob"]
            if top - d[str(t)]["logprob"] > 0.5:
                malos += 1
        return malos


def levantar(modo: str, log: pathlib.Path, s: Servidor, tope: float,
             extra: tuple[str, ...] = ()):
    """Arranca servir_q4.sh y espera /health; corta si muere o tarda mas de ``tope``.

    ``extra`` son argumentos adicionales de ``vllm serve``.
    """
    guion = pathlib.Path(__file__).with_name("servir_q4.sh")
    s.panel.etapa("arrancando vLLM", tope)
    proc = subprocess.Popen(
        [str(guion), modo, *extra],
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    t0 = time.time()
    try:
        while not s.arriba():
            s.panel.vllm = ultima_linea(log)
            if proc.poll() is not None:
                cola = registro_servidor.leer(log).splitlines()[-25:]
                raise SystemExit("vLLM murio al arrancar:\n" + "\n".join(cola))
            if time.time() - t0 > tope:
                raise SystemExit(
                    f"vLLM no levanto en {mmss(tope)} (colgado): ver {log}"
                )
            time.sleep(1)
    except BaseException:
        bajar(proc)
        raise
    s.panel.vllm = f"arriba en {time.time() - t0:.0f} s (registro {log})"
    try:
        llaves_q4.revisar_vllm_servidor(log, s.panel)
    except BaseException:
        bajar(proc)
        raise
    s.panel.anotar(f"vLLM arriba en {time.time() - t0:.0f} s ({modo})")
    return proc


def bateria(s: Servidor, tk, a, fila: dict) -> None:
    p = s.panel
    p.etapa("bateria", a.segundos)
    limite = time.perf_counter() + a.segundos
    antes = s.metricas()
    bien = 0
    for k, (pregunta, patron) in enumerate(COHERENCIA, 1):
        r = s.generar(f"coherencia {k}/3", prompt_ids(tk, pregunta, "low"), 400,
                      limite)
        resp = r["texto"].split("</think>")[-1]
        ok = compila(resp) if patron is None else bool(re.search(patron, resp))
        bien += bool(ok)
        p.anotar(f"coherencia   {'ok ' if ok else 'MAL'} {pregunta[:40]!r} "
                 f"-> {plano(resp)[:60]!r}")
        if not ok:
            # El motivo en la fila y la respuesta entera en un adjunto (la fila se
            # corta a 140 caracteres), para no tener que reproducirla.
            motivo = por_que_no_compila(resp) if patron is None else "sin el patron"
            ruta = adjunto(a, f"coherencia{k}", r["texto"])
            p.anotar(f"coherencia   motivo: {motivo}; {r['generados']} tokens de 400"
                     f"{', cortada por tiempo' if r['cortado'] else ''}; respuesta "
                     f"{ruta.name if ruta else '-'}")
    fila["coherencia"] = f"{bien}/{len(COHERENCIA)}"

    calentados: dict[str, float] = {}
    pp_cal: dict[str, float] = {}
    pedidos = {t: DOCUMENTO + "\n---\n\n" + x for t, x in PEDIDOS.items()}
    pedidos.update(SUELTOS)
    for tipo, pedido in pedidos.items():
        ids = prompt_ids(tk, pedido)
        # Calentamiento sin medir: otro documento del mismo tipo recortado al largo
        # exacto del medido (prompt_calentar). Sin el, el pp de 1,5k medido en frio
        # salia ~3.000 o ~5.500 segun la corrida; con el mismo prompt podia esconder un
        # costo que dependa de haber visto esos ids (filas PLE en la RAM del host).
        t0 = time.perf_counter()
        r0 = s.generar(f"velocidad {tipo}: calentamiento", prompt_calentar(tk, ids), 1,
                       limite)
        t_cal = time.perf_counter() - t0
        if r0["pp"] is None:
            p.anotar(f"velocidad    {tipo}: MAL el calentamiento no termino en "
                     f"{t_cal:.0f} s")
            continue
        calentados[tipo] = t_cal
        pp_cal[tipo] = r0["pp"]
        r = medido(s, f"velocidad {tipo}", ids, a.max_tokens, limite)
        if r["pp"] is None:
            p.anotar(f"velocidad    {tipo}: sin tiempo")
            continue
        fila[f"pp_{tipo}"] = round(r["pp"])
        fila[f"tg_{tipo}"] = round(r["tg"], 1) if r["tg"] else ""
        fila[f"tpp_{tipo}"] = round(r["tpp"], 2)
        fila[f"ms_paso_{tipo}"] = round(r["ms_paso"], 2) if r["ms_paso"] else ""
        # una generacion cortada (tope de la bateria) no es la completa: el hash
        # lleva la marca y ``igual-que`` no lo compara como si lo fuera
        fila[f"hash_{tipo}"] = huella(r["ids"]) + (CORTADO if r["cortado"] else "")
        guardar_ids(a, fila, tipo, r)
        if tipo == "prosa":
            fila["_ids_prosa"] = r["ids"]
            adjunto(a, "prosa", json.dumps({"ids": r["ids"], "texto": r["texto"]}))
        # El panel corta la fila a 140 caracteres: el calentamiento va adelante.
        p.anotar(f"velocidad    {tipo:6s} prompt {r['prompt']} (calentamiento "
                 f"{t_cal:.2f} s)  pp {r['pp']:6.0f} tok/s"
                 f"  gen {r['generados']}{' (cortado)' if r['cortado'] else ''}"
                 f"  tg {r['tg'] or 0:6.1f} tok/s  {texto_paso(r)}  "
                 f"hash {fila[f'hash_{tipo}']} todo {fila[f'hash_{tipo}_todo']}")
        if tipo == "prosa" and r["ids"]:
            gen = r["ids"][:300]
            malos = fila["no_argmax_300"] = s.no_argmax(ids, gen, limite + 10)
            p.anotar(f"consistencia {malos} de {len(gen)} tokens no son el argmax "
                     "por > 0,5 nats")
    prosa = prompt_ids(tk, DOCUMENTO + "\n---\n\n" + PEDIDOS["prosa"])
    repetir_prosa(s, a, fila, prosa, p)
    if getattr(a, "volcado_capas", False) and fila.get("hash_prosa"):
        import llave_determinismo_q4

        llave_determinismo_q4.comparar_volcados(
            a.adjuntos / f"{a.sello}_volcado", len(prosa), p,
            adjunto=lambda suf, txt: adjunto(a, suf, txt),
            exigir_orden=not getattr(a, "moe_generico", False))
    # Columna nueva al final de pruebas.tsv: vacia en las filas de antes, que median
    # el pp de 1,5k en frio.
    fila["calentamiento_1k5"] = "/".join(
        f"{calentados[t]:.2f}" if t in calentados else "-" for t in pedidos)
    # pp del calentamiento (primer pedido de ese largo, contenido nuevo): prosa/codigo
    # aca, velocidad_larga suma el de 10k.
    fila["pp_calentamiento"] = "/".join(
        f"{pp_cal[t]:.0f}" if t in pp_cal else "-" for t in pedidos)

    despues = s.metricas()
    if despues.get("vllm:spec_decode_num_drafts"):
        d = {k: [x - y for x, y in zip(v, antes.get(k, [0.0] * len(v)))]
             for k, v in despues.items()}
        borradores = d["vllm:spec_decode_num_drafts"][0] or 1
        pos = d.get("vllm:spec_decode_num_accepted_tokens_per_pos", [])
        fila["aceptacion_pos"] = ",".join(f"{x / borradores:.2f}" for x in pos)
        fila["tokens_por_paso"] = round(
            1 + d["vllm:spec_decode_num_accepted_tokens"][0] / borradores, 2
        )
        p.anotar(f"especulacion aceptacion por posicion {fila['aceptacion_pos']}  "
                 f"tokens por paso {fila['tokens_por_paso']}")
    p.prueba = "terminada"


def velocidad_larga(s: Servidor, a, fila: dict, calentar, ids) -> None:
    """Punto 5 de la cabecera: calentamiento sin medir y despues el pedido medido."""
    p = s.panel
    p.etapa("velocidad 10k", a.segundos_largo)
    limite = time.perf_counter() + a.segundos_largo
    t0 = time.perf_counter()
    r0 = s.generar("velocidad 10k: calentamiento", calentar, 1, limite)
    t_cal = time.perf_counter() - t0
    if r0["pp"] is None:
        p.anotar(f"velocidad 10k MAL el calentamiento no termino en {t_cal:.0f} s")
        return
    r = medido(s, "velocidad 10k", ids, TOKENS_LARGO, limite)
    if r["pp"] is None:
        p.anotar("velocidad 10k MAL sin tiempo para el pedido medido")
        return
    ok = (r["prompt"] >= MINIMO_LARGO and not r["cortado"]
          and r["generados"] >= 0.9 * TOKENS_LARGO and r["tg"] is not None)
    fila["pp_10k"] = round(r["pp"])
    fila["pp_calentamiento"] = f"{fila.get('pp_calentamiento', '-/-')}/{r0['pp']:.0f}"
    fila["tg_10k"] = round(r["tg"], 1) if r["tg"] else ""
    fila["tpp_10k"] = round(r["tpp"], 2)
    fila["ms_paso_10k"] = round(r["ms_paso"], 2) if r["ms_paso"] else ""
    guardar_ids(a, fila, "10k", r)
    # El panel corta la fila a 140 caracteres: el calentamiento va adelante.
    p.anotar(f"velocidad 10k {'ok ' if ok else 'MAL'} prompt {r['prompt']} "
             f"(min {MINIMO_LARGO}) calentamiento {t_cal:.2f} s  "
             f"pp {r['pp']:6.0f} tok/s  gen {r['generados']} "
             f"de {TOKENS_LARGO}{' (cortado)' if r['cortado'] else ''}  "
             f"tg {r['tg'] or 0:6.1f} tok/s  {texto_paso(r)}")
    p.prueba = "terminada"


# Muestreo de la ficha oficial del Qwen4 con pensamiento (DECISIONES fila 42): la
# aceptacion del uso real. La bateria sigue en greedy para que repita; esta fila es
# aparte (--muestreo ficha), con semilla fija. Una sola ficha: iguales a
# pensar_q4.FICHA["pensando"] y pensar_q4.SEMILLA (lo guarda
# test_pruebas_q4.py::test_la_ficha_es_la_de_pensar_q4).
FICHA = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
         "presence_penalty": 0.0, "repetition_penalty": 1.0}
SEMILLA_FICHA = 20261207


def muestreo_ficha(s: Servidor, tk, a, fila: dict) -> None:
    """Los pedidos de velocidad (documento + prosa y codigo, y los sueltos) otra vez,
    con el muestreo de la ficha: tokens por paso, tg y hash de cada uno."""
    p = s.panel
    p.etapa("muestreo ficha", a.segundos)
    limite = time.perf_counter() + a.segundos
    muestreo = {**FICHA, "seed": SEMILLA_FICHA}
    pedidos = {t: DOCUMENTO + "\n---\n\n" + x for t, x in PEDIDOS.items()}
    pedidos.update(SUELTOS)
    fila["muestreo"] = (f"ficha T={FICHA['temperature']} top_p={FICHA['top_p']} "
                        f"top_k={FICHA['top_k']} seed={SEMILLA_FICHA}")
    p.anotar(f"muestreo     {fila['muestreo']} (la bateria de arriba: greedy)")
    for tipo, pedido in pedidos.items():
        ids = prompt_ids(tk, pedido)
        r = medido(s, f"ficha {tipo}", ids, a.max_tokens, limite, muestreo)
        if r["pp"] is None:
            p.anotar(f"ficha        {tipo}: MAL sin tiempo")
            continue
        fila[f"tpp_ficha_{tipo}"] = round(r["tpp"], 2)
        fila[f"tg_ficha_{tipo}"] = round(r["tg"], 1) if r["tg"] else ""
        fila[f"hash_ficha_{tipo}"] = huella(r["ids"])
        ok = bool(r["acep"]) and r["generados"] > 1
        p.anotar(f"ficha        {'ok ' if ok else 'MAL'} {tipo:6s} prompt {r['prompt']}"
                 f"  gen {r['generados']}{' (cortado)' if r['cortado'] else ''}"
                 f"  tg {r['tg'] or 0:6.1f} tok/s  {texto_paso(r)}  "
                 f"hash {fila[f'hash_ficha_{tipo}']}")
    p.prueba = "terminada"


# Fila "velocidad agente" (solo dflash): pedidos de agente APARTADOS de la captura del
# reentrenamiento (no se entreno con ellos), los mismos ids que el servidor recibio por
# /chat/completions (plantilla oficial y herramientas ya en los ids), en greedy.
PLAN_AGENTE = pathlib.Path("t") / "dflash2_captura" / "plan.jsonl"
N_AGENTE = 3
TOKENS_AGENTE = 600
SEGUNDOS_AGENTE = 180.0


def agente_apartados(plan: pathlib.Path, n: int = N_AGENTE) -> list[dict] | str:
    """Los ``n`` pedidos de agente apartados del plan, de distinto largo de prompt: el
    mas corto, el del medio y el mas largo (orden por largo y por id; determinista).
    Sin plan o sin apartados de agente, el motivo (str)."""
    if not plan.is_file():
        return f"no hay plan de captura en {plan}"
    items = []
    with open(plan) as f:
        for linea in f:
            if not linea.strip():
                continue
            x = json.loads(linea)
            if x.get("grupo") == "agente" and x.get("apartado"):
                items.append(x)
    if not items:
        return f"el plan {plan} no tiene pedidos de agente apartados"
    items.sort(key=lambda x: (len(x["prompt"]), x["id"]))
    if len(items) <= n:
        return items
    idx = sorted({round(k * (len(items) - 1) / (n - 1)) for k in range(n)})
    return [items[k] for k in idx]


def velocidad_agente(s: Servidor, a, fila: dict, datos: pathlib.Path) -> None:
    """``N_AGENTE`` pedidos de agente apartados (``agente_apartados``), greedy y
    ``TOKENS_AGENTE`` tokens: tok/paso, aceptacion por posicion y tg de cada uno y el
    promedio. Sin la captura se saltea con el motivo (no es MAL)."""
    p = s.panel
    plan = pathlib.Path(a.plan_agente) if a.plan_agente else datos / PLAN_AGENTE
    items = agente_apartados(plan)
    if isinstance(items, str):
        p.anotar(f"agente       salteada: {items}")
        return
    p.etapa("velocidad agente", SEGUNDOS_AGENTE)
    limite = time.perf_counter() + SEGUNDOS_AGENTE
    hechos = []
    for k, it in enumerate(items, 1):
        r = medido(s, f"agente {k}", list(it["prompt"]), TOKENS_AGENTE, limite)
        if r["pp"] is None:
            p.anotar(f"agente       MAL {it['id']}: sin tiempo")
            continue
        ok = bool(r["acep"]) and r["generados"] > 1 and r["tg"] is not None
        hechos.append(r)
        fila[f"tpp_agente_{k}"] = round(r["tpp"], 2)
        fila[f"_ms_paso_agente_{k}"] = r["ms_paso"]    # para --muestreo opencode
        p.anotar(f"agente       {'ok ' if ok else 'MAL'} {k} prompt {r['prompt']}"
                 f"  gen {r['generados']}{' (cortado)' if r['cortado'] else ''}"
                 f"  tg {r['tg'] or 0:6.1f} tok/s  {texto_paso(r)}  {it['id']}")
    if hechos:
        tpp = sum(r["tpp"] for r in hechos) / len(hechos)
        tg = sum(r["tg"] or 0 for r in hechos) / len(hechos)
        largo = max(len(r["acep"]) for r in hechos)
        acep = [sum(r["acep"][j] for r in hechos if j < len(r["acep"])) / len(hechos)
                for j in range(largo)]
        fila["tpp_agente"], fila["tg_agente"] = round(tpp, 2), round(tg, 1)
        fila["acep_agente"] = ",".join(f"{x:.2f}" for x in acep)
        p.anotar(f"agente       promedio de {len(hechos)}: tok/paso {tpp:.2f} "
                 f"(acep {fila['acep_agente']})  tg {tg:.1f} tok/s")
    p.prueba = "terminada"


# --muestreo opencode: el muestreo con que se sirve de verdad (por opencode), con
# semilla fija. La tabla de perfiles es una sola, en perfiles_q4.py (la usa tambien
# la captura de DFlash2); "coder_pp0" es coder sin la penalizacion de presencia (el
# borrador no la ve: separa su efecto del de la temperatura). Esfuerzo: coder low;
# primary el que opencode_q4.MAPEO da para "medium" (high). Lo guardan
# test_pruebas_q4.py::test_perfiles_opencode_son_los_de_opencode_q4.
from perfiles_q4 import PERFILES_OPENCODE  # noqa: E402

SEMILLA_OPENCODE = 20261208
REPITE_OPENCODE = ("coder", "codigo")
SEGUNDOS_OPENCODE = 900.0


def casos_opencode(tk, a, datos: pathlib.Path, esfuerzo: str
                   ) -> tuple[list[tuple[str, list[int], int]], str | None]:
    """([(caso, ids, max_tokens)], motivo sin agente): el prompt de codigo con el
    ``reasoning_effort`` del perfil y los pedidos de agente apartados (sus ids ya traen
    la plantilla con el esfuerzo con que se capturaron: no cambia por perfil)."""
    casos = [("codigo", prompt_ids(tk, DOCUMENTO + "\n---\n\n" + PEDIDOS["codigo"],
                                   esfuerzo), a.max_tokens)]
    plan = pathlib.Path(a.plan_agente) if a.plan_agente else datos / PLAN_AGENTE
    items = agente_apartados(plan)
    if isinstance(items, str):
        return casos, items
    casos += [(f"agente {k}", list(it["prompt"]), TOKENS_AGENTE)
              for k, it in enumerate(items, 1)]
    return casos, None


PERFIL_CORTO = "primary"  # repeticion 1.05 y presencia 1.5: las dos penalidades
TOKENS_CORTO = 2000
# extra_args del numero de pedido del borrador vivo (vivo/opciones.CLAVE_PEDIDO) y
# el de los dos pedidos de opencode-corto (lejos de los indices de la API de chat)
PEDIDO_VIVO = "q4_vivo_pedido"
PEDIDO_OPENCODE = 900_001


def volcar_capa(s: Servidor, panel: Panel) -> None:
    """Con ``--vivo-corrector``, despues de la bateria: la captura de la capa a disco
    (``POST /vivo/corrector`` ``volcar``: el bloque abierto y lo pendiente del
    escritor). El SIGTERM de ``bajar`` no pasa por el ``atexit`` del worker y sin
    esto lo ultimo de la corrida no llega al disco."""
    try:
        r = s._post("/vivo/corrector", {"accion": "volcar"}, 60)
        ok = not any("rechazo" in x for x in r.get("resultados") or [{}])
        panel.anotar(f"vivo volcado {'ok ' if ok else 'MAL'} la captura de la capa a "
                     f"disco antes de bajar ({len(r.get('resultados') or [])} rangos)")
    except (OSError, ValueError) as e:
        panel.anotar(f"vivo volcado MAL {type(e).__name__}: {e}")


VOLCAR_MITAD_S = 4.0


class VolcarAMitad:
    """Con ``--vivo-corrector``, en el primer pedido de opencode-corto: a los
    ``VOLCAR_MITAD_S`` s, ``volcar`` sin espera (el del entrenador en vivo, que no
    cambia el texto) desde otro hilo, con lo que tarda el pedido HTTP y lo que el
    engine dice que hizo en el paso; la fila compara el tg de ese pedido con el de
    la repeticion (misma semilla, sin el volcado)."""

    def __init__(self, s: Servidor) -> None:
        self.s = s
        self.t0 = time.perf_counter()
        self.disparo: float | None = None
        self.termino: float | None = None
        self.ms: float | None = None
        self.r: dict | None = None
        self.error = ""
        self.hilo = threading.Timer(VOLCAR_MITAD_S, self._pedir)
        self.hilo.daemon = True
        self.hilo.start()

    def _pedir(self) -> None:
        self.disparo = time.perf_counter()
        try:
            self.r = self.s._post("/vivo/corrector",
                                  {"accion": "volcar", "esperar": False}, 30)
        except (OSError, ValueError) as e:
            self.error = f"{type(e).__name__}: {e}"
        self.ms = 1e3 * (time.perf_counter() - self.disparo)

    def fin_pedido(self) -> None:
        self.termino = time.perf_counter()
        self.hilo.cancel()
        self.hilo.join(35)

    def fila(self, tgs: list[float]) -> str:
        if self.disparo is None:
            return (f"vivo volcar a mitad MAL el pedido termino antes de los "
                    f"{VOLCAR_MITAD_S:g} s: no se pidio")
        en_pedido = self.termino is None or self.disparo < self.termino
        res = (self.r or {}).get("resultados") or []
        v = next((x["volcado"] for x in res if "volcado" in x), None)
        ok = (not self.error and v is not None and en_pedido and self.ms is not None
              and not any("rechazo" in x for x in res))
        ms = "sin terminar" if self.ms is None else f"{self.ms:.0f} ms"
        paso = ("sin respuesta del rango con la captura" if v is None else
                f"modo {v['modo']}, filas abiertas {v['filas_abiertas']}, marca "
                f"{'si' if v['marca'] else 'no'}, {v['us']:.0f} us en el paso")
        tg = (f"tg del pedido con el volcado {tgs[0]:.1f} tok/s, la repeticion sin "
              f"el {tgs[1]:.1f}" if len(tgs) > 1 else "")
        return (f"vivo volcar a mitad {'ok ' if ok else 'MAL'} sin espera a los "
                f"{self.disparo - self.t0:.1f} s del pedido"
                f"{'' if en_pedido else ' (ya habia terminado)'}; POST {ms}; "
                f"{self.error or paso}; {tg}")


def muestreo_opencode_corto(s: Servidor, tk, a, fila: dict) -> None:
    """``--muestreo opencode-corto`` (etapa T1 de DECISIONES 81): el prompt de codigo
    con el perfil ``PERFIL_CORTO``, ``SEMILLA_OPENCODE`` y hasta ``TOKENS_CORTO``
    tokens, dos veces: hash de los primeros 300 en ``hash_opencode`` y de todos en
    ``hash_opencode_todo`` (los compara ``--igual-que``), ids en adjuntos, y la
    repeticion con la misma semilla sobre la huella completa."""
    p = s.panel
    d = PERFILES_OPENCODE[PERFIL_CORTO]
    p.etapa("muestreo opencode-corto", SEGUNDOS_OPENCODE)
    limite = time.perf_counter() + SEGUNDOS_OPENCODE
    muestreo = {**d["muestreo"], "seed": SEMILLA_OPENCODE}
    fila["muestreo"] = f"opencode-corto {PERFIL_CORTO} seed={SEMILLA_OPENCODE}"
    p.anotar(f"muestreo     {fila['muestreo']} (la bateria de arriba: greedy)")
    ids = prompt_ids(tk, DOCUMENTO + "\n---\n\n" + PEDIDOS["codigo"], d["esfuerzo"])
    hashes = []
    tgs = []
    prendidas = {ll.sufijo for ll in llaves_q4.prendidas(a)}
    vivo = "vivo" in prendidas
    mitad = None
    for n, vez in enumerate(("", " otra vez")):
        if n == 0 and "vivo_corrector" in prendidas:
            mitad = VolcarAMitad(s)
        # con el borrador vivo, el numero de pedido que /chat/completions pone en
        # extra_args (corrida.entrada_chat): sin el, la captura de la capa los deja
        # sin pedido y el entrenador no los usa; no cambia el muestreo
        m_ = ({**muestreo, "vllm_xargs": {PEDIDO_VIVO: PEDIDO_OPENCODE + n}}
              if vivo else muestreo)
        r = medido(s, f"opencode-corto {PERFIL_CORTO} codigo{vez}", ids, TOKENS_CORTO,
                   limite, m_)
        if n == 0 and mitad is not None:
            mitad.fin_pedido()
        tgs.append(r["tg"] or 0.0)
        if r["pp"] is None:
            p.anotar(f"opencode-corto MAL {PERFIL_CORTO} codigo{vez}: sin tiempo")
            return
        # el tope es fijo: cortado o no, se compara
        h = huella_todo(r["ids"])
        hashes.append(h)
        if not vez:
            fila["hash_opencode"] = huella(r["ids"])
            fila["tpp_opencode"] = round(r["tpp"], 2)
            guardar_ids(a, fila, "opencode", r)
        else:
            adjunto(a, "ids_opencode_otra", json.dumps({"ids": r["ids"]}))
        ok = bool(r["acep"]) and r["generados"] > 1
        p.anotar(f"opencode-corto {'ok ' if ok else 'MAL'} {PERFIL_CORTO} codigo{vez}"
                 f"  prompt {r['prompt']}  gen {r['generados']}"
                 f"{' (cortado)' if r['cortado'] else ''}  tg {r['tg'] or 0:6.1f} "
                 f"tok/s  {texto_paso(r)}  hash {h}")
    if "arbol_forma_recalibrar" in prendidas:
        # las tablas de SK-101 se rehacen con los pasos de este arranque: la segunda
        # pasada puede elegir otras formas (otras hojas); no se espera el mismo hash
        p.anotar(f"opencode-corto repite -   misma semilla, no se espera igual con "
                 f"--arbol-forma-recalibrar: hash {hashes[1]} (medido {hashes[0]}, "
                 f"{'igual' if hashes[0] == hashes[1] else 'distinto'})")
    else:
        p.anotar(f"opencode-corto repite {'ok ' if hashes[0] == hashes[1] else 'MAL'} "
                 f"misma semilla: hash {hashes[1]} (medido {hashes[0]})")
    if mitad is not None:
        p.anotar(mitad.fila(tgs))
    p.prueba = "terminada"


TOKENS_PRESUPUESTO = 600
SEGUNDOS_PRESUPUESTO = 180.0
MARGEN_PRESUPUESTO = 4  # tokens entre el presupuesto y el cierre del pensamiento


def caso_presupuesto(s: Servidor, tk, a, fila: dict) -> None:
    """``--presupuesto-pensar N``: el prompt de codigo de opencode-corto en greedy con
    ``thinking_token_budget`` N y ``TOKENS_PRESUPUESTO`` tokens (el servidor con
    ``--reasoning-parser qwen4``, sin el el presupuesto no se aplica). Va antes de la
    bateria: la cuenta de pasos por la cadena del engine (cada 2000 pasos, fila
    ``arbol pasos``) lo incluye. Fila ``presupuesto``: el token del cierre del
    pensamiento (ok si esta a ``MARGEN_PRESUPUESTO`` de N), tok/paso y la huella
    completa (``hash_presupuesto_todo``, la compara ``--igual-que``)."""
    p = s.panel
    n = a.presupuesto_pensar
    p.etapa(f"presupuesto {n}", SEGUNDOS_PRESUPUESTO)
    limite = time.perf_counter() + SEGUNDOS_PRESUPUESTO
    ids = prompt_ids(tk, DOCUMENTO + "\n---\n\n" + PEDIDOS["codigo"], "high")
    r = medido(s, f"presupuesto {n}", ids, TOKENS_PRESUPUESTO, limite,
               {"thinking_token_budget": n})
    if r["pp"] is None:
        p.anotar(f"presupuesto  MAL {n}: sin tiempo")
        return
    cierre = tk.convert_tokens_to_ids("</think>")
    k = r["ids"].index(cierre) if cierre in r["ids"] else None
    fila["hash_presupuesto"] = huella(r["ids"])
    fila["tpp_presupuesto"] = round(r["tpp"], 2)
    guardar_ids(a, fila, "presupuesto", r)
    ok = k is not None and abs(k - n) <= MARGEN_PRESUPUESTO
    p.anotar(f"presupuesto  {'ok ' if ok else 'MAL'} greedy, thinking_token_budget {n}:"
             f" </think> en el token {'-' if k is None else k}  prompt {r['prompt']}"
             f"  gen {r['generados']}{' (cortado)' if r['cortado'] else ''}  tg "
             f"{r['tg'] or 0:6.1f} tok/s  {texto_paso(r)}  hash "
             f"{fila['hash_presupuesto_todo']}")
    p.prueba = "terminada"


def semillas_opencode(n: int) -> list[int]:
    """Las ``n`` semillas fijas de ``--semillas``: la base y, desde ahi, de a 1000."""
    return [SEMILLA_OPENCODE + 1000 * i for i in range(n)]


def muestreo_opencode(s: Servidor, tk, a, fila: dict, datos: pathlib.Path) -> None:
    """Los perfiles de ``PERFILES_OPENCODE`` sobre el prompt de codigo y los de agente,
    con ``SEMILLA_OPENCODE``: una fila por caso (como las greedy), la repeticion de
    ``REPITE_OPENCODE`` y, por prompt, tok/paso y ms/paso de greedy contra cada perfil.
    No toca las filas greedy (van antes, con sus hashes). ``--semillas N`` (N > 1):
    cada perfil y caso con las N semillas de ``semillas_opencode``; las filas ``cmp``
    dan la media y se suma una fila ``opencode agg`` por caso y perfil (media y
    desvio de tok/paso entre semillas, tokens y pasos sumados, tok/paso agregado y
    ms/paso medio). Con N = 1, lo de siempre."""
    p = s.panel
    semillas = semillas_opencode(getattr(a, "semillas", 1))
    varias = len(semillas) > 1
    p.etapa("muestreo opencode", SEGUNDOS_OPENCODE * len(semillas))
    limite = time.perf_counter() + SEGUNDOS_OPENCODE * len(semillas)
    fila["muestreo"] = (f"opencode {'/'.join(PERFILES_OPENCODE)} "
                        f"seed={SEMILLA_OPENCODE}"
                        + (f" ({len(semillas)} semillas: "
                           f"{','.join(map(str, semillas))})" if varias else ""))
    p.anotar(f"muestreo     {fila['muestreo']} (la bateria de arriba: greedy)")
    hechos: dict[tuple[str, str], dict] = {}
    todos: dict[tuple[str, str], list[dict]] = {}
    for perfil, d in PERFILES_OPENCODE.items():
        casos, sin_agente = casos_opencode(tk, a, datos, d["esfuerzo"])
        if sin_agente and perfil == next(iter(PERFILES_OPENCODE)):
            p.anotar(f"opencode     agente salteado: {sin_agente}")
        for caso, ids, n in casos:
            for semilla in semillas:
                muestreo = {**d["muestreo"], "seed": semilla}
                nombre = f"opencode {perfil} {caso}" + (f" seed {semilla}" if varias
                                                         else "")
                r = medido(s, nombre, ids, n, limite, muestreo)
                if r["pp"] is None:
                    p.anotar(f"opencode     MAL {perfil} {caso}: sin tiempo")
                    continue
                ok = bool(r["acep"]) and r["generados"] > 1 and r["tg"] is not None
                r["hash"] = huella(r["ids"])
                if semilla == SEMILLA_OPENCODE:
                    hechos[(perfil, caso)] = r
                    if caso == "codigo":
                        # para --igual-que: un caso por perfil (300 y completa)
                        col = _col_hash(f"opencode {perfil}")
                        fila[col] = r["hash"]
                        fila[f"{col}_todo"] = huella_todo(r["ids"])
                        # los ids generados, como los de guardar_ids (comparar_ids)
                        adjunto(a, f"ids_oc_{perfil}_codigo", json.dumps(
                            {"ids": r["ids"], "cortado": bool(r["cortado"])}))
                todos.setdefault((perfil, caso), []).append(r)
                p.anotar(f"opencode     {'ok ' if ok else 'MAL'} {perfil:9s} "
                         f"{caso:8s} prompt {r['prompt']}  gen {r['generados']}"
                         f"{' (cortado)' if r['cortado'] else ''}  tg "
                         f"{r['tg'] or 0:6.1f} tok/s  {texto_paso(r)}  hash "
                         f"{r['hash']}" + (f"  seed {semilla}" if varias else ""))
    perfil, caso = REPITE_OPENCODE
    if (perfil, caso) in hechos:
        d = PERFILES_OPENCODE[perfil]
        ids = casos_opencode(tk, a, datos, d["esfuerzo"])[0][0][1]
        r = medido(s, f"opencode {perfil} {caso} otra vez", ids, a.max_tokens, limite,
                   {**d["muestreo"], "seed": SEMILLA_OPENCODE})
        antes, ahora = hechos[(perfil, caso)]["hash"], huella(r["ids"])
        p.anotar(f"opencode repite {'ok ' if antes == ahora else 'MAL'} {perfil} "
                 f"{caso}, misma semilla: hash {ahora} (medido {antes})")
    for caso in dict.fromkeys(c for _, c in hechos):
        k = caso.split()[-1]
        g_tpp = fila.get("tpp_codigo") if caso == "codigo" else fila.get(
            f"tpp_agente_{k}")
        g_ms = fila.get("ms_paso_codigo") if caso == "codigo" else fila.get(
            f"_ms_paso_agente_{k}")
        tpp, ms = [_num(g_tpp)], [_num(g_ms)]
        for perfil in PERFILES_OPENCODE:
            if varias:
                ag = agregado(todos.get((perfil, caso), []))
                tpp.append(_num(ag and ag["media"]))
                ms.append(_num(ag and ag["ms_medio"]))
                continue
            r = hechos.get((perfil, caso))
            tpp.append(_num(r and r["tpp"]))
            ms.append(_num(r and r["ms_paso"]))
        nombres = " | ".join(("greedy", *PERFILES_OPENCODE))
        media = " (media de las semillas)" if varias else ""
        p.anotar(f"opencode cmp {caso:8s} tok/paso {nombres}: {' | '.join(tpp)}"
                 + media)
        p.anotar(f"opencode cmp {caso:8s} ms/paso  {nombres}: {' | '.join(ms)}"
                 + media)
        if not varias:
            continue
        for perfil in PERFILES_OPENCODE:
            ag = agregado(todos.get((perfil, caso), []))
            if ag is None:
                continue
            p.anotar(f"opencode agg {caso:8s} {perfil:9s} {ag['n']} semillas: "
                     f"tok/paso media {ag['media']:.2f} desvio {ag['desvio']:.2f}; "
                     f"tokens {ag['tokens']}, pasos {ag['pasos']:.0f}, tok/paso "
                     f"agregado {ag['agregado']:.2f}; ms/paso medio "
                     f"{_num(ag['ms_medio'])}")
    p.prueba = "terminada"


def agregado(rs: list[dict]) -> dict | None:
    """Las corridas de un perfil y caso con varias semillas: media y desvio (muestral)
    de tok/paso, tokens generados y pasos sumados (pasos = generados / tok/paso de
    cada pedido), tok/paso agregado (tokens / pasos) y ms/paso medio."""
    if not rs:
        return None
    import statistics

    tpps = [r["tpp"] for r in rs]
    tokens = sum(r["generados"] for r in rs)
    pasos = sum(r["generados"] / r["tpp"] for r in rs)
    ms = [r["ms_paso"] for r in rs if r["ms_paso"]]
    return {"n": len(rs), "media": statistics.fmean(tpps),
            "desvio": statistics.stdev(tpps) if len(tpps) > 1 else 0.0,
            "tokens": tokens, "pasos": pasos,
            "agregado": tokens / pasos if pasos else 0.0,
            "ms_medio": statistics.fmean(ms) if ms else None}


def _num(x) -> str:
    return "-" if x in (None, "") else f"{float(x):.2f}"


# --banco-apartado (solo dflash): el banco apartado de las vueltas de
# dflash2_rdsm_q4.py (dflash2_vueltas.py), cada pedido en greedy y con su perfil de
# opencode (semilla fija por pedido); el resumen va a --json-apartado.
SEGUNDOS_APARTADO = 1800.0


def medir_banco_apartado(s: Servidor, a, borrador: pathlib.Path | None) -> None:
    """Cada pedido del banco (``dflash2_vueltas.leer_banco``) con
    ``dflash2_vueltas.TOKENS_MEDIR`` tokens, en greedy y con el muestreo de su perfil
    (``PERFILES_OPENCODE``, semilla ``perfiles_q4.semilla_de(id,
    SEMILLA_OPENCODE)``): fila por pedido y muestreo, una por tipo con el promedio, y
    ``--json-apartado`` con cada medicion y el resumen (``dflash2_vueltas.resumir``)."""
    import dflash2_vueltas as V
    import perfiles_q4

    p = s.panel
    banco = V.leer_banco(pathlib.Path(a.banco_apartado))
    p.etapa("banco apartado", SEGUNDOS_APARTADO)
    limite = time.perf_counter() + SEGUNDOS_APARTADO
    resultados = []
    for it in banco:
        for m in V.MUESTREOS:
            muestreo = None
            if m == "opencode":
                muestreo = {**PERFILES_OPENCODE[it["perfil"]]["muestreo"],
                            "seed": perfiles_q4.semilla_de(it["id"],
                                                           SEMILLA_OPENCODE)}
            r = medido(s, f"apartado {m} {it['id']}", list(it["prompt"]),
                       V.TOKENS_MEDIR, limite, muestreo)
            ok = (r["pp"] is not None and bool(r["acep"]) and r["generados"] > 1
                  and r["tg"] is not None)
            resultados.append({"id": it["id"], "tipo": it["tipo"], "muestreo": m,
                               "perfil": it["perfil"] if muestreo else "greedy",
                               "prompt": len(it["prompt"]),
                               "generados": r["generados"], "tpp": r["tpp"],
                               "tg": r["tg"], "acep": r["acep"], "ok": ok})
            p.anotar(f"apartado     {'ok ' if ok else 'MAL'} {m:8s} {it['tipo']:6s} "
                     f"{it['id']} prompt {len(it['prompt'])}  gen {r['generados']}"
                     f"{' (cortado)' if r['cortado'] else ''}  tg "
                     f"{r['tg'] or 0:6.1f} tok/s  {texto_paso(r)}")
    res = V.resumir(resultados)
    for m in V.MUESTREOS:
        p.anotar(f"apartado prom {m:8s} " + ", ".join(
            f"{t} {res['promedios'][m].get(t, 0):.2f} (n {res['n'][m][t]})"
            for t in V.TIPOS)
            + f"; generico {V.generico(res['promedios'][m]) or 0:.2f}")
    salida = pathlib.Path(a.json_apartado)
    salida.parent.mkdir(parents=True, exist_ok=True)
    tmp = salida.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "fecha": time.strftime("%F %T"), "borrador": str(borrador or ""),
        "banco": str(a.banco_apartado), "k": os.environ.get("Q4_NUM_SPEC_TOKENS", ""),
        "tokens": V.TOKENS_MEDIR, **res, "resultados": resultados}, indent=1))
    os.replace(tmp, salida)
    p.anotar(f"apartado     {'ok ' if not res['malos'] else 'MAL'} {len(resultados)} "
             f"mediciones, {res['malos']} MAL; resumen en {salida}")
    p.prueba = "terminada"


# Largos de prompt que la bateria no usa antes (prosa 1502, codigo 1506, la relectura de
# la consistencia 1802, los trozos del de 10k 2048 y 1697): el primero de cada largo
# pagaba ~0,1 s mas aunque el contenido fuera nuevo y el largo parecido.
LARGOS_NUEVOS = (1403, 1611, 1789)


def largos_nuevos(s: Servidor, a, fila: dict, tk) -> None:
    """Despues de la de 10k: un pedido de cada largo de LARGOS_NUEVOS, una sola vez y
    sin calentar, y el primero repetido. Si el costo extra es por largo exacto, los
    tres primeros salen como el calentamiento y la repeticion como el medido."""
    p = s.panel
    p.etapa("largos nuevos", a.segundos_largo)
    limite = time.perf_counter() + a.segundos_largo
    fuente = prompt_ids(tk, f"{DOCUMENTO_CALENTAR}\n\n{DOCUMENTO}\n---\n\n"
                            f"{PEDIDO_CALENTAR}")
    pps: list[float | None] = []
    for k, n in enumerate((*LARGOS_NUEVOS, LARGOS_NUEVOS[0])):
        nombre = f"largo nuevo {n}" if k < len(LARGOS_NUEVOS) else f"largo {n} otra vez"
        pps.append(s.generar(nombre, mismo_largo(fuente, n), 1, limite)["pp"])
    texto = "/".join("-" if x is None else f"{x:.0f}" for x in pps)
    fila["pp_largos_nuevos"] = texto
    ok = None not in pps
    partes = "  ".join(f"{n} {'-' if x is None else f'{x:.0f}'}"
                       for n, x in zip(LARGOS_NUEVOS, pps))
    p.anotar(f"largos nuevos {'ok ' if ok else 'MAL'} pp sin calentar (tok/s) {partes}"
             f"  {LARGOS_NUEVOS[0]} otra vez {texto.split('/')[-1]}")
    p.prueba = "terminada"


# "...: NOMBRE." (una por kernel) o "...: NOMBRE (constexprs=...)" (--jit-detalle).
_JIT = re.compile(r"jit_monitor\.py:\d+\] (.+?) during inference: ([^\s.(]+)")


def revisar_jit(log: pathlib.Path, panel: Panel, detalle: bool) -> None:
    """Las compilaciones o autotunes de kernels que el monitor de vLLM ve despues del
    calentamiento del arranque, por kernel. Sin ``--jit-detalle`` el monitor avisa una
    vez por kernel (warning_once); con el, cada vez, con sus constantes (en el
    registro del servidor)."""
    cuenta: dict[str, int] = {}
    for ln in registro_servidor.leer(log).splitlines():
        m = _JIT.search(ln)
        if m:
            cuenta[m.group(2)] = cuenta.get(m.group(2), 0) + 1
    orden = sorted(cuenta.items(), key=lambda x: -x[1])
    lista = ", ".join(f"{k} x{v}" for k, v in orden)
    panel.anotar(f"jit          {sum(cuenta.values())} durante la prueba "
                 f"({'cada una' if detalle else 'una por kernel'}): {lista or '-'}")


# Lineas de error que salen en todo arranque y no dicen nada: el tokenizer oficial no
# trae model_type y transformers reintenta.
BENIGNAS = re.compile(r"Unrecognized model in|Error parsing config for|q4-tok-oficial"
                      r"|repo_utils")
# "(Worker_TP0 pid=N)" con el modelo armado; "(Worker pid=N)" antes de que el proceso
# sepa su rango (init_device): el rango sale de su linea "world_size=2 rank=R".
_WORKER = re.compile(r"^\(Worker(?:_TP(\d+))? pid=(\d+)\) ?(.*)$")
_RANGO_DEL_PID = re.compile(r"world_size=\d+ rank=(\d+)")
_CABEZA = re.compile(r"^(?:ERROR|WARNING|INFO|DEBUG)(?: \d\S* \S+)?(?: \[[^\]]*\])? ?")
_MARCO = re.compile(r'File "([^"]*/(vllm/[^"]+\.py))", line (\d+), in (\S+)')
_EXCEPCION = re.compile(r"^(\w+(?:Error|Exception)): ")


def error_de_worker(lineas: list[str]) -> str | None:
    """La causa en los procesos del modelo: por rango, el primer bloque de error
    (Traceback o linea ERROR), en el la primera ``Tipo: mensaje`` y el ultimo marco
    ``vllm/...py, line N, in fn`` antes de ella. ``Worker_TPn: archivo:linea fn ->
    Tipo: mensaje``, una vez con ``(rangos 0,1)`` si los dos rangos dan lo mismo."""
    por_rango: dict[str, tuple[str, str]] = {}
    estado: dict[str, dict] = {}
    rango_de: dict[str, str] = {}
    for ln in lineas:
        m = _WORKER.match(plano(ln))
        if not m or BENIGNAS.search(ln):
            continue
        tp, pid, crudo = m.group(1), m.group(2), m.group(3)
        r = _RANGO_DEL_PID.search(crudo)
        if tp is None and r:
            rango_de[pid] = r.group(1)
        rango = tp if tp is not None else rango_de.get(pid, f"? pid {pid}")
        if rango in por_rango:
            continue
        cuerpo = _CABEZA.sub("", crudo).strip()
        e = estado.setdefault(rango, {"abierto": False, "marco": ""})
        abre = "Traceback" in cuerpo or crudo.startswith("ERROR ")
        if not e["abierto"] and abre:
            e["abierto"] = True
        if not e["abierto"]:
            continue
        marco = _MARCO.search(cuerpo)
        if marco:
            e["marco"] = f"{marco.group(2)}:{marco.group(3)} {marco.group(4)}"
            continue
        if _EXCEPCION.match(cuerpo):
            por_rango[rango] = (e["marco"], cuerpo)
    if not por_rango:
        return None
    orden = sorted(por_rango)
    marco, exc = por_rango[orden[0]]
    iguales = [r for r in orden if por_rango[r] == (marco, exc)]
    donde = f"{marco} -> " if marco else ""
    rangos = f" (rangos {','.join(iguales)})" if len(iguales) > 1 else ""
    return f"Worker_TP{orden[0]}: {donde}{exc}{rangos}"


def ultimo_error(log: pathlib.Path) -> str:
    """La causa del fallo en el registro del servidor: primero la excepcion de un
    proceso del modelo (``error_de_worker``); si no hay, la ultima linea de error de
    Worker/EngineCore y despues cualquiera, sin las benignas; si no, la ultima."""
    try:
        lineas = registro_servidor.leer(log).splitlines()
    except OSError:
        return "sin registro del servidor"
    causa = error_de_worker(lineas)
    if causa is not None:
        return causa[:300]
    errores = [ln for ln in lineas
               if re.search(r"Error|Exception|Traceback|error:", ln)
               and not BENIGNAS.search(ln)]
    del_modelo = [ln for ln in errores if re.search(r"Worker|EngineCore", ln)]
    for grupo in (del_modelo, errores):
        if grupo:
            return plano(grupo[-1])[-200:]
    return ultima_linea(log)[-200:]


HC_Q4 = pathlib.Path(__file__).resolve().parents[3] / "vllm/idiotsavant/hc_q4.py"


def filas_sk41_del_codigo(ruta: pathlib.Path = HC_Q4) -> tuple[str, int] | None:
    """Hasta cuantas filas va la compuerta propia, de hc_q4.py leido como texto (sin
    importar torch): ``FILAS_SK41M`` (SK-41bfm) o, en un hc_q4 viejo, ``FILAS_SK41``."""
    try:
        texto = ruta.read_text()
    except OSError:
        return None
    for nombre in ("FILAS_SK41M", "FILAS_SK41"):
        m = re.search(rf"^{nombre}\s*=\s*(\d+)", texto, re.M)
        if m:
            return nombre, int(m.group(1))
    return None


def revisar_hc_sk(log: pathlib.Path, panel: Panel, modo: str) -> None:
    """Fila ``llave HC``: el modelo tomo VLLM_Q4_HC_SK=1 (PLAN 4.1) y ningun
    GatedResidual del tronco la rechazo.

    El rechazo de hc_q4.aplica nombra la clase (``GatedResidual``), no la capa: no se
    distingue uno del tronco (2 por capa + el mezclador final, 81 por rango) de uno de
    la cabeza MTP (2 por capa del MTP + su mezclador: 3 por rango con
    mtp_num_hidden_layers=1). DFlash no tiene GatedResidual. Entonces: sin MTP, un
    solo rechazo es MAL; con mtpN, MAL si algun rango tiene mas rechazos que
    GatedResidual tiene la cabeza MTP (alguno es del tronco a la fuerza), y si tiene
    menos o igual la fila dice ok con un aviso de que no se puede saber de quien son.
    Hoy (servidor_mtp2.log del 06-12) la cabeza MTP la toma: 0 rechazos.

    Los rechazos son de forma (hc_q4.aplica, al cargar). Aparte, hc_q4 manda la
    compuerta por cuBLAS + hc_silu + hc_gate_mix con mas de FILAS_SK41M filas (en cada
    llamada, sin escribir nada en el registro): la fila lo avisa si la verificacion
    (num_speculative_tokens + 1 del registro) pasa ese tope. No es MAL: es el camino
    elegido por los tiempos (ver hc_q4.py); el prefill tambien va por ahi. La
    compuerta que nombra la fila (SK-41bf o SK-41bfm) es la que escribe el modelo."""
    tp, mtp_hc = 2, 3
    texto = registro_servidor.leer(log)
    umbral = filas_sk41_del_codigo()
    m_spec = re.search(r"num_speculative_tokens['\"]?:\s*(\d+)", texto)
    filas_verif = int(m_spec.group(1)) + 1 if m_spec else 1
    tomo = "[PLAN 4.1] HC por SK-40bbf" in texto
    m_comp = re.search(r"\[PLAN 4\.1\] HC por SK-40bbf \+ (SK-41\w+)", texto)
    compuerta = m_comp.group(1) if m_comp else "SK-41bf"
    por_rango = {str(r): 0 for r in range(tp)}
    otros = 0
    for ln in texto.splitlines():
        if "VLLM_Q4_HC_SK=1 pero" in ln:
            m = re.search(r"Worker_TP(\d+)", ln)
            if m and m.group(1) in por_rango:
                por_rango[m.group(1)] += 1
            else:
                otros += 1
    tope = mtp_hc if modo.startswith("mtp") else 0
    n = sum(por_rango.values()) + otros
    ok = tomo and otros == 0 and all(x <= tope for x in por_rango.values())
    aviso = ""
    if ok and n:
        aviso = (f"; aviso: {n} rechazos, pueden ser de la cabeza MTP ({mtp_hc} por "
                 "rango) o del tronco: el registro no lo distingue")
    if umbral is not None and filas_verif > umbral[1]:
        aviso += (f"; aviso: verificacion de {filas_verif} filas > {umbral[0]}="
                  f"{umbral[1]}: la compuerta del tronco va por cuBLAS + hc_silu + "
                  f"hc_gate_mix ({compuerta} solo hasta {umbral[1]} filas)")
    panel.anotar(f"llave HC     {'ok ' if ok else 'MAL'} VLLM_Q4_HC_SK=1: SK-40bbf + "
                 f"{compuerta} {'si' if tomo else 'NO'}, rechazos por rango "
                 f"{list(por_rango.values())} (tope {tope}){aviso}")
    if not ok:
        raise SystemExit(f"VLLM_Q4_HC_SK=1 no llego entero al modelo: ver {log}")


def borrador_pedido(a, datos: pathlib.Path) -> pathlib.Path | None:
    """El borrador que se sirve con dflash: ``--borrador`` (o el del engine de prueba) y,
    con ``--tap-hc``, su copia con el tap; None si no se pidio ninguno de los dos."""
    origen = pathlib.Path(a.borrador) if getattr(a, "borrador", None) else None
    if getattr(a, "tap_hc", None):
        return borrador_con_tap(datos, a.tap_hc, origen)
    return origen


def borrador_con_tap(datos: pathlib.Path, tap: str,
                     origen: pathlib.Path | None = None) -> pathlib.Path:
    """``datos/t/dflash2-<tap>/`` (con otro ``origen``, ``datos/t/<nombre>-<tap>/``):
    el borrador DFlash2 tal cual (enlaces a sus archivos) con ``dflash_config.tap_hc =
    tap`` en el config.json. El origen no se toca. Se rehace solo si falta o si cambio
    el config de origen (clave: sha1 del config de origen y el tap, en ``.fuente``)."""
    if tap not in TAPS_HC:
        raise SystemExit(f"--tap-hc {tap}: no es de {TAPS_HC}")
    origen = (origen or pathlib.Path(
        "/home/usuario/Proyectos/hf/qwen4-35b-a3b-idiotsavant/dflash2")).resolve()
    destino = datos / "t" / f"{origen.name}-{tap}"
    if destino.resolve() == origen:
        raise SystemExit(f"el borrador {origen} ya se llama como su copia con el tap")
    crudo = (origen / "config.json").read_bytes()
    clave = hashlib.sha1(crudo + tap.encode()).hexdigest()
    enlaces = [x for x in ("model.safetensors", "README.md") if (origen / x).exists()]
    marca = destino / ".fuente"
    if (marca.exists() and marca.read_text() == clave
            and (destino / "config.json").exists()
            and all((destino / x).resolve() == (origen / x).resolve()
                    for x in enlaces)):
        return destino
    destino.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(crudo)
    cfg.setdefault("dflash_config", {})["tap_hc"] = tap
    # Como lo lee vLLM: el config de HF es un objeto y dflash_config un atributo.
    leido = tap_del_config(types.SimpleNamespace(**cfg))
    if leido != tap:
        raise SystemExit(f"el config armado declara tap_hc={leido!r}")
    tmp = destino / "config.json.tmp"
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, destino / "config.json")
    for x in enlaces:
        enlace = destino / x
        if enlace.is_symlink() or enlace.exists():
            enlace.unlink()
        enlace.symlink_to(origen / x)
    marca.write_text(clave)
    return destino


def revisar_tap_hc(log: pathlib.Path, panel: Panel, tap: str,
                   borrador: pathlib.Path) -> None:
    """Fila ``llave tap``: en los dos rangos de TP el Qwen4ExpModel resolvio el
    ``tap_hc`` pedido (linea ``[PN179] tap_hc=`` de model.py) y el servidor cargo el
    borrador de ``borrador``."""
    tp = 2
    texto = registro_servidor.leer(log)
    vistos = dict(re.findall(r"Worker_TP(\d+).*\[PN179\] tap_hc=(\S+)", texto))
    ruta = str(borrador) in texto
    ok = ruta and sorted(vistos) == [str(r) for r in range(tp)] and all(
        v == tap for v in vistos.values())
    panel.anotar(f"llave tap    {'ok ' if ok else 'MAL'} tap_hc pedido {tap}: por "
                 f"rango {vistos or '-'}, borrador {borrador.name} "
                 f"{'en' if ruta else 'NO en'} el registro")
    if not ok:
        raise SystemExit(f"tap_hc={tap} no llego entero al modelo: ver {log}")
    if tap == "attn_in_next":
        revisar_attn_in_next(texto, panel, os.environ.get("VLLM_Q4_HC_INT8") == "1",
                             tp, log)


def revisar_attn_in_next(texto: str, panel: Panel, hc_int8: bool, tp: int,
                         log: pathlib.Path) -> None:
    """Fila ``toma attn``: por rango, de donde sale la toma ``attn_in_next`` (linea
    ``[PN179] attn_in_next:`` de model.py). Con la HC int8 se relee en bf16 en todas
    las lecturas; sin ella es la servida."""
    vistos = {r: (int(n), int(de)) for r, n, de in re.findall(
        r"Worker_TP(\d+).*\[PN179\] attn_in_next: HC int8 en (\d+) de (\d+)", texto)}
    ok = sorted(vistos) == [str(r) for r in range(tp)] and all(
        (n == de > 0) if hc_int8 else n == 0 for n, de in vistos.values())
    como = "releida en bf16" if hc_int8 else "la servida (bf16)"
    panel.anotar(f"toma attn    {'ok ' if ok else 'MAL'} attn_in_next "
                 f"{'con' if hc_int8 else 'sin'} HC int8, se espera {como}: HC int8 "
                 f"por rango {vistos or '-'}")
    if not ok:
        raise SystemExit(f"la toma attn_in_next no sale como se espera: ver {log}")


def revisar_router_sk(log: pathlib.Path, panel: Panel, datos: pathlib.Path,
                      modo: str) -> None:
    """Fila ``llave MoE``: el modelo tomo VLLM_Q4_ROUTER_SK=1 (PLAN 4.2): el aviso de
    SK-43bf esta, ninguna capa del tronco va por el MoE de vLLM y SK-91 (el orden por
    experto, DECISIONES fila 41) cargo en los dos rangos. Con mtpN (y
    ``--moe-generico``), cada rango deja en vLLM las capas del MTP (sus expertos son
    bf16, ``re:.*mtp.*`` en el ignore de q4-w4-mtp): una por capa del MTP y por rango,
    ni mas ni menos."""
    tp = 2
    texto = registro_servidor.leer(log)
    tomo = "[PLAN 4.2] MoE por SK-43bf" in texto
    rechazos = [ln for ln in texto.splitlines() if "[Q4 MoE generico]" in ln]
    sk91 = sorted({int(r) for r in re.findall(
        r"Worker_TP(\d+).*?\[Q4 MoE orden\] rango \d+: SK-91", texto)})
    mtp_por_rango = {str(r): 0 for r in range(tp)}
    tronco = 0
    for ln in rechazos:
        m = re.search(r"Worker_TP(\d+).*\[Q4 MoE generico\] (\S+) va por", ln)
        if m and re.search(r"(^|\.)mtp\.", m.group(2)) and m.group(1) in mtp_por_rango:
            mtp_por_rango[m.group(1)] += 1
        else:
            tronco += 1
    mtp = 0
    if modo.startswith("mtp"):
        cm = json.loads((datos / "q4-w4-mtp" / "config.json").read_text())
        mtp = cm.get("text_config", cm).get("mtp_num_hidden_layers") or 1
    ok = (tomo and tronco == 0 and sk91 == list(range(tp))
          and all(n == mtp for n in mtp_por_rango.values()))
    panel.anotar(f"llave MoE    {'ok ' if ok else 'MAL'} VLLM_Q4_ROUTER_SK=1: "
                 f"SK-43bf {'si' if tomo else 'NO'}, SK-91 en rangos {sk91}, {tronco} "
                 f"capas del tronco por vLLM, MTP por vLLM "
                 f"{sum(mtp_por_rango.values())} de {tp * mtp}")
    if not ok:
        raise SystemExit(f"VLLM_Q4_ROUTER_SK=1 no llego entero al modelo: ver {log}")


def sueltas_a8(texto: str, tipos: list[str]) -> dict[str, tuple[int, int]]:
    """(GDN, QSA) por rango que VLLM_Q4_A8 dejo sin escala unificada (linea ``[Q4 A8]
    rango R: ... sin unificar: N nombres``): esos pares no se juntan."""
    out: dict[str, tuple[int, int]] = {}
    for r, resto in re.findall(r"\[Q4 A8\] rango (\d+): .*?sin unificar: \d+ ?(.*)",
                               texto):
        capas = [int(c) for c in re.findall(r"layers\.(\d+)\.", resto)]
        out[r] = (sum(tipos[c] == "linear_attention" for c in capas),
                  sum(tipos[c] == "full_attention" for c in capas))
    return out


def revisar_gemm_juntas(log: pathlib.Path, panel: Panel, datos: pathlib.Path,
                        modelo: pathlib.Path | None = None) -> None:
    """Que cada rango del servidor haya juntado los GEMM de todas sus capas: GDN y QSA
    segun layer_types del config del checkpoint servido (``llaves_q4.config_servido``;
    todos tienen el mismo tronco), en los dos rangos de TP de servir_q4.sh. Con
    VLLM_Q4_A8, menos los pares que el A8 dejo sin escala unificada en ese rango
    (su registro los nombra): esos dan un 'no se juntan (input_global_scale
    distinto)' cada uno; cualquier otro 'no se juntan' es MAL."""
    tp = 2
    texto = registro_servidor.leer(log)
    tipos = llaves_q4.config_servido(datos, modelo)["layer_types"]
    gdn, qsa = tipos.count("linear_attention"), tipos.count("full_attention")
    sueltas = sueltas_a8(texto, tipos)
    hechas: dict[str, tuple[int, int]] = {}
    for r, g, q in re.findall(r"Worker_TP(\d+).*\[PLAN 4\.3\] GEMM juntas "
                              r"\(VLLM_Q4_GEMM_JUNTAS=1\): GDN (\d+) capas, QSA "
                              r"(\d+) capas", texto):
        hechas[r] = (int(g), int(q))
    esperadas = {str(r): (gdn - sueltas.get(str(r), (0, 0))[0],
                          qsa - sueltas.get(str(r), (0, 0))[1]) for r in range(tp)}
    por_escala = texto.count("[PLAN 4.3] GEMM juntas: no se juntan "
                             "(input_global_scale distinto)")
    fallas = texto.count("[PLAN 4.3] GEMM juntas: no se juntan") - por_escala
    a8 = sum(sum(v) for v in sueltas.values())
    ok = hechas == esperadas and fallas == 0 and por_escala == a8
    panel.anotar(f"llave GEMM   {'ok ' if ok else 'MAL'} VLLM_Q4_GEMM_JUNTAS=1: "
                 f"{len(hechas)} de {tp} rangos, (GDN, QSA) "
                 f"{[hechas.get(str(r)) for r in range(tp)]} de "
                 f"{[esperadas[str(r)] for r in range(tp)]}"
                 + (f" (A8 sin unificar {a8}, {por_escala} por escala)"
                    if a8 or por_escala else "")
                 + f", {fallas} sin juntar")
    if not ok:
        raise SystemExit(f"VLLM_Q4_GEMM_JUNTAS=1 no llego entero al modelo: ver {log}")


def revisar_ar_moe_i8(log: pathlib.Path, panel: Panel, datos: pathlib.Path,
                      modo: str, modelo: pathlib.Path | None = None) -> None:
    """Fila ``llave AR MoE``: en los dos rangos de TP las capas MoE del config del
    checkpoint servido (``llaves_q4.config_servido``) sacaron la suma del runner,
    el P2P de SK-24bf quedo armado y la primera suma del perfilado de memoria
    (2048 filas) fue int8; ningun 'no se puede' ni 'desactivado'. Con mtpN, ademas, cada rango excluyo las capas del MTP
    (mtp_num_hidden_layers del config de q4-w4-mtp), que no cuentan en las 40."""
    tp = 2
    texto = registro_servidor.leer(log)
    cfg = llaves_q4.config_servido(datos, modelo)
    solo_mlp = set(cfg.get("mlp_only_layers") or [])
    paso = cfg.get("decoder_sparse_step") or 1
    moe = sum(1 for i in range(cfg["num_hidden_layers"])
              if i not in solo_mlp and cfg.get("num_experts", 0) > 0
              and (i + 1) % paso == 0)
    listos = re.findall(r"\[Q4 AR MoE\] P2P listo \(rank (\d), (\d+) capas", texto)
    i8 = set(re.findall(r"\[Q4 AR MoE\] primera suma int8 por P2P \(rank (\d)",
                        texto))
    mtp = 0
    if modo.startswith("mtp"):
        cm = json.loads((datos / "q4-w4-mtp" / "config.json").read_text())
        mtp = cm.get("text_config", cm).get("mtp_num_hidden_layers") or 1
    excl = re.findall(r"\[Q4 AR MoE\] \S+: capa del MTP excluida \(rank (\d)\)",
                      texto)
    excl_ok = (len(excl) == tp * mtp
               and all(excl.count(str(r)) == mtp for r in range(tp)))
    fallas = texto.count("[Q4 AR MoE] P2P desactivado") + len(
        re.findall(r"\[Q4 AR MoE\] \S+: no se puede", texto))
    ok = (sorted(r for r, _ in listos) == ["0", "1"]
          and all(int(c) == moe for _, c in listos)
          and i8 == {"0", "1"} and fallas == 0 and excl_ok)
    panel.anotar(f"llave AR MoE {'ok ' if ok else 'MAL'} VLLM_Q4_AR_MOE_I8=1: P2P "
                 f"en {len(listos)} de {tp} rangos, capas {[int(c) for _, c in listos]}"
                 f" de {moe}, int8 en {len(i8)} rangos, MTP excluida {len(excl)} de "
                 f"{tp * mtp}, {fallas} fallas")
    if not ok:
        raise SystemExit(f"VLLM_Q4_AR_MOE_I8=1 no llego entero al modelo: ver {log}")


COLUMNAS_KL = kl_servido_q4.COLUMNAS_KL


def pares_kl(a, datos: pathlib.Path) -> list[tuple[str, pathlib.Path, pathlib.Path]]:
    """(nombre, ventanas, referencia) de cada conjunto de ``--kl-eval``/``--kl-ref``;
    ValueError si no se pueden emparejar."""
    evs = [pathlib.Path(x) for x in (a.kl_eval or [datos / "calib.eval.npy"])]
    refs = [pathlib.Path(x) for x in (a.kl_ref or [datos / "t" / "ref_ed.npz"])]
    if len(evs) != len(refs):
        raise ValueError(f"{len(evs)} --kl-eval y {len(refs)} --kl-ref: van de a pares")
    nombres = [e.stem for e in evs]
    if len(set(nombres)) != len(nombres):
        raise ValueError(f"conjuntos con el mismo nombre: {nombres}")
    if a.sim and len(evs) > 1:
        raise ValueError("--sim va con un solo conjunto")
    return list(zip(nombres, evs, refs))


def preparar_kl(a, datos: pathlib.Path, panel: Panel) -> list[dict]:
    """Entradas de ``--kl`` validadas antes de levantar, una por conjunto
    (``kl_servido_q4.cargar_contra``, con ``nombre``); corta con SystemExit si algo
    no da."""
    panel.etapa("preparando la KL", 300)
    sims = [kl_servido_q4.ruta_sim(datos, n) for n in a.sim]
    conjuntos = []
    try:
        pares = pares_kl(a, datos)
        for nombre, ev, ref in pares:
            if len(pares) > 1:
                panel.anotar(f"kl conjunto  {nombre}: {ev} contra {ref}")
            kd = kl_servido_q4.cargar_contra(ref, ev, sims, a.kl_ventanas, a.kl_k,
                                             panel.anotar)
            conjuntos.append({**kd, "nombre": nombre, "solo": len(pares) == 1})
    except (kl_servido_q4.EntradaMal, ValueError) as e:
        if isinstance(e, ValueError):  # las de cargar_contra ya se anotaron
            panel.anotar(f"kl entradas MAL {e}")
        panel.cerrar()
        raise SystemExit(f"--kl: {e}") from None
    return conjuntos


def bateria_kl(s: "Servidor", a, conjuntos: list[dict], fila: dict,
               datos: pathlib.Path, config: str) -> None:
    """``--kl``: por conjunto, top-K servido de cada posicion de W ventanas, su .npz
    y su puntaje por tramo; con ``--kl-decode``, despues el camino de decode."""
    for kd in conjuntos:
        servido = _bateria_kl(s, a, kd, fila, datos, config)
        if getattr(a, "kl_decode", False):
            bateria_decode(s, a, kd, servido, fila, datos, config, lote=False)
            if a.kl_decode_lote:
                bateria_decode(s, a, kd, servido, fila, datos, config, lote=True)
    if getattr(a, "volcado_decode", False):
        import volcado_decode_q4

        # los anillos del servidor se escriben con un prefill; lo ultimo anotado son
        # los pasos de 1 fila de la ultima ventana del ultimo conjunto
        kd = conjuntos[-1]
        forzados = kd["W"] * (kd["ventanas"].shape[1] - a.kl_decode_prompt - 1)
        volcado_decode_q4.cerrar(
            s, a, s.panel, kd["ventanas"][0],
            min(volcado_decode_q4.PASOS, forzados))
    s.panel.prueba = "terminada"


def _bateria_kl(s: "Servidor", a, kd: dict, fila: dict, datos: pathlib.Path,
                config: str) -> None:
    import numpy as np

    ks = kl_servido_q4
    p = s.panel
    nombre = kd["nombre"]
    p.etapa("bateria kl" if kd["solo"] else f"bateria kl {nombre}", a.segundos_kl)
    limite = time.perf_counter() + a.segundos_kl
    ev, W, k = kd["ventanas"], kd["W"], a.kl_k
    partes = []
    for w in range(W):
        ids = [int(x) for x in ev[w]]
        p.prueba = (f"kl{'' if kd['solo'] else ' ' + nombre}: ventana {w + 1}/{W}, "
                    f"{len(ids)} tokens con prompt_logprobs {k}")
        t0 = time.perf_counter()
        r = s._post("/v1/completions", {
            "model": "q4", "prompt": ids, "max_tokens": 1, "temperature": 0,
            "prompt_logprobs": k, "return_token_ids": True,
        }, max(1.0, limite - t0))
        c = r["choices"][0]
        eco = c.get("prompt_token_ids") or []
        iguales = sum(int(x == y) for x, y in zip(eco, ids))
        try:
            arr, error = ks.de_respuesta(c.get("prompt_logprobs") or [], ids, k), ""
        except ValueError as e:
            arr, error = None, f": {e}"
        bien = iguales == len(eco) == len(ids) and arr is not None
        n = 0 if arr is None else len(arr["lp_real"])
        p.anotar(f"kl ventana {w + 1}/{W} {'ok ' if bien else 'MAL'} eco {iguales}/"
                 f"{len(ids)} ids iguales, {n} posiciones con top-{k} "
                 f"({time.perf_counter() - t0:.1f} s){error}")
        if not bien:
            raise SystemExit(f"kl: ventana {w + 1} MAL{error or ': eco distinto'}")
        partes.append(arr)
    servido = {c: np.stack([x[c] for x in partes]) for c in partes[0]}
    sufijo = "" if kd["solo"] else f"+{nombre}"
    salida = datos / "t" / "kl" / f"servido_{para_archivo(config + sufijo)}.npz"
    salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez(salida, **servido, ventanas=ev[:W])
    p.etapa("puntaje kl" if kd["solo"] else f"puntaje kl {nombre}", 300)
    kl_servido_q4.puntaje(servido, kd, {**fila, "eval": nombre}, k, p.anotar,
                          datos / "t" / "kl_servido.tsv")
    p.anotar(f"kl filas en {datos / 't' / 'kl_servido.tsv'}, top-{k} servido en "
             f"{salida}")
    return servido


def pedido_decode(ids: list[int], P: int, k: int) -> dict:
    """El pedido de una ventana para ``--kl-decode``: prompt ids[:P] y el resto
    forzado por el trace replay, con el top-k de cada paso por id."""
    return {
        "model": "q4", "prompt": ids[:P], "max_tokens": len(ids) - P,
        "temperature": 0, "logprobs": k, "ignore_eos": True,
        "skip_special_tokens": False, "return_token_ids": True,
        "return_tokens_as_token_ids": True,
        "vllm_xargs": {"trace_decode_token_ids": ids[P:]},
    }


def pasos_por_tamano(texto: str) -> tuple[float, float, float]:
    """(pasos de 1 token, pasos en total, tokens en total) de
    ``vllm:iteration_tokens_total`` en un /metrics (sumados entre motores)."""
    uno = total = tokens = 0.0
    for linea in texto.splitlines():
        m = re.match(r"vllm:iteration_tokens_total_(bucket|count|sum)(\{.*\})? (\S+)$",
                     linea)
        if not m:
            continue
        v = float(m.group(3))
        if m.group(1) == "count":
            total += v
        elif m.group(1) == "sum":
            tokens += v
        elif re.search(r'le="1(\.0)?"', m.group(2) or ""):
            uno += v
    return uno, total, tokens


def bateria_decode(s: "Servidor", a, kd: dict, prefill: dict, fila: dict,
                   datos: pathlib.Path, config: str, lote: bool) -> None:
    """``--kl-decode``: las W ventanas por decode forzado, de a una o todas a la vez
    (``lote``); el .npz (prefill hasta P-2, decode desde P-1) y su puntaje."""
    import concurrent.futures

    import numpy as np

    ks = kl_servido_q4
    p = s.panel
    nombre = kd["nombre"]
    ev, W, k, P = kd["ventanas"], kd["W"], a.kl_k, a.kl_decode_prompt
    que = "decode_lote" if lote else "decode"
    p.etapa(f"kl {que}" + ("" if kd["solo"] else f" {nombre}"), a.segundos_decode)
    limite = time.perf_counter() + a.segundos_decode
    antes = pasos_por_tamano(s.texto_metricas())

    def uno(w):
        ids = [int(x) for x in ev[w]]
        t0 = time.perf_counter()
        r = s._post("/v1/completions", pedido_decode(ids, P, k),
                    max(1.0, limite - t0))
        return ids, r["choices"][0], time.perf_counter() - t0

    if lote:
        p.prueba = f"kl {que}: {W} ventanas a la vez, {ev.shape[1] - P} pasos"
        with concurrent.futures.ThreadPoolExecutor(W) as ex:
            res = list(ex.map(uno, range(W)))
    else:
        res = []
        for w in range(W):
            p.prueba = f"kl {que}: ventana {w + 1}/{W}, {ev.shape[1] - P} pasos"
            res.append(uno(w))
    despues = pasos_por_tamano(s.texto_metricas())
    servido = {c: v.copy() for c, v in prefill.items()}
    bien_eco, velocidades = 0, []
    for w, (ids, c, dt) in enumerate(res):
        try:
            arr, gen = ks.de_decodificado(c, ids, P, k)
            error = ""
        except ValueError as e:
            arr, gen, error = None, [int(t) for t in c.get("token_ids") or []], f": {e}"
        iguales = sum(int(x == y) for x, y in zip(gen, ids[P:]))
        bien = arr is not None and iguales == len(gen) == len(ids) - P
        bien_eco += bien
        velocidades.append(len(gen) / dt)
        p.anotar(f"kl {que} ventana {w + 1}/{W} {'ok ' if bien else 'MAL'} eco "
                 f"{iguales}/{len(ids) - P} generados = forzados, {len(gen) / dt:.1f} "
                 f"tok/s ({dt:.1f} s){error}")
        if not bien:
            raise SystemExit(
                f"kl {que}: ventana {w + 1} MAL{error or ': eco distinto'}")
        for c2 in servido:
            servido[c2][w, P - 1:] = arr[c2]
    p.anotar(f"eco decode ok {bien_eco}/{W} ({que}), tok/s por pedido mediana "
             f"{float(np.median(velocidades)):.1f} (trace replay y top-{k})")
    pasos1 = despues[0] - antes[0]
    pasos = despues[1] - antes[1]
    tokens = despues[2] - antes[2]
    N = ev.shape[1] - P
    if lote:
        p.anotar(f"decode a la vez: {pasos:.0f} pasos, {tokens / max(pasos, 1):.2f} "
                 f"tokens por paso, {pasos1:.0f} de 1 token")
    else:
        bien = pasos1 == W * (N - 1) and pasos - pasos1 == W
        p.anotar(f"decode uno por vez {'ok ' if bien else 'MAL'} {pasos1:.0f} pasos "
                 f"de 1 token (esperados {W * (N - 1)}), {pasos - pasos1:.0f} de mas "
                 f"de 1 (esperados {W}: el prefill de cada ventana)")
    sufijo = ("" if kd["solo"] else f"+{nombre}") + f"+{que}"
    salida = datos / "t" / "kl" / f"servido_{para_archivo(config + sufijo)}.npz"
    np.savez(salida, **servido, ventanas=ev[:W], desde=P - 1)
    p.etapa(f"puntaje kl {que}", 300)
    kl_servido_q4.puntaje(servido, kd, {**fila, "eval": f"{nombre}+{que}"}, k,
                          p.anotar, datos / "t" / "kl_servido.tsv")
    p.anotar(f"kl {que}: top-{k} en {salida} (decode desde la posicion {P - 1})")


def extra_decode(a, conjuntos: list[dict]) -> tuple[str, ...]:
    """Argumentos de ``vllm serve`` para ``--kl-decode``: el trace replay y, con
    ``--kl-decode-lote``, lugar para todas las ventanas a la vez (``servir_q4.sh`` pone
    ``--max-num-seqs 1`` antes)."""
    extra: tuple[str, ...] = ("--enable-trace-replay",)
    if a.kl_decode_lote:
        extra += ("--max-num-seqs", str(max(kd["W"] for kd in conjuntos)))
    return extra


def checkpoint_servido(texto: str) -> pathlib.Path | None:
    """La carpeta que sirve vLLM (``model_tag`` de su linea de argumentos)."""
    m = re.search(r"non-default args: \{'model_tag': '([^']+)'", texto)
    return pathlib.Path(m.group(1)) if m else None


def soltar_checkpoint(log: pathlib.Path, panel: Panel,
                      borrador: pathlib.Path | None = None) -> None:
    """Con vLLM arriba, saca de la cache de pagina los safetensors del checkpoint
    servido (y del borrador): ya estan en las placas y en la RAM fijada, y su cache
    (~39 GiB, la mitad la tabla PLE) se carga al scope y sube la presion de memoria.
    Fila ``cache`` y fila ``scope`` despues; nunca corta."""
    ck = checkpoint_servido(registro_servidor.leer(log))
    if ck is None or not ck.is_dir():
        panel.anotar(f"cache        -   sin checkpoint servido en {log}")
        return
    rutas = [ck] + ([borrador] if borrador is not None else [])
    try:
        n, gib = candado_gpu.soltar_cache(rutas)
    except OSError as e:
        panel.anotar(f"cache        MAL no se pudo soltar ({e}); se sigue")
        return
    panel.anotar(f"cache        ok  DONTNEED sobre {n} safetensors ({gib:.1f} GiB) de "
                 f"{', '.join(str(r) for r in rutas)}")
    candado_gpu.anotar_memoria(panel, "tras soltar la cache")


def kv_del_registro(log: pathlib.Path) -> tuple[int | None, int | None]:
    """(tokens de KV que reservo vLLM, tokens por bloque de atencion) del registro del
    servidor; None si no estan. Van a pruebas.tsv en toda corrida que levanta el
    servidor, para comparar la KV int8 contra bf16 con lo medido."""
    texto = registro_servidor.leer(log) if log.exists() else ""
    tokens = re.findall(r"GPU KV cache size: ([\d,]+) tokens", texto)
    bloque = re.findall(r"Setting attention block size to (\d+) tokens", texto)
    return (int(tokens[-1].replace(",", "")) if tokens else None,
            int(bloque[-1]) if bloque else None)


def revisar_kv_int8(log: pathlib.Path, panel: Panel, datos: pathlib.Path,
                    modo: str, modelo: pathlib.Path | None = None) -> None:
    """Fila ``llave KV int8``: en los dos rangos de TP las 10 capas QSA del config del
    checkpoint servido (full_attention) ligaron la KV int8 (516 B por token y
    cabeza) y fijaron su ek; con mtpN, ademas, las capas del MTP
    (mtp_num_hidden_layers del config de q4-w4-mtp; su QSA lleva el mismo formato
    con su propio ek). Ninguna 'QSA int8:' (error del camino). Anota tambien la KV que reservo vLLM y el bloque de atencion."""
    tp = 2
    texto = registro_servidor.leer(log)
    qsa = llaves_q4.config_servido(datos, modelo)["layer_types"].count(
        "full_attention")
    mtp = 0
    if modo.startswith("mtp"):
        cm = json.loads((datos / "q4-w4-mtp" / "config.json").read_text())
        mtp = cm.get("text_config", cm).get("mtp_num_hidden_layers") or 1
    ek: dict[str, dict[str, int]] = {str(r): {} for r in range(tp)}
    for capa, r, e in re.findall(
            r"\[Q4 KV int8\] (\S+) rank (\d+): ek=(-?\d+)", texto):
        if r in ek:
            ek[r][capa] = int(e)
    ligadas: dict[str, set[str]] = {str(r): set() for r in range(tp)}
    for capa, r, b in re.findall(
            r"\[Q4 KV int8\] (\S+) rank (\d+): KV int8 (\d+) B por token", texto):
        if r in ligadas and b == "516":
            ligadas[r].add(capa)
    es_mtp = re.compile(r"(^|\.)mtp\.")
    cuentas = {}
    for r in ek:
        nm = sum(1 for c in ek[r] if es_mtp.search(c))
        cuentas[r] = (len(ek[r]) - nm, nm)
    fallas = texto.count("QSA int8:")
    tokens, bloque = kv_del_registro(log)
    ok = (all(cuentas[r] == (qsa, mtp) for r in cuentas)
          and all(ligadas[r] == set(ek[r]) for r in ek)
          and ek["0"] == ek["1"] and fallas == 0)
    eks = sorted(set(ek["0"].values()))
    panel.anotar(f"llave KV int8 {'ok ' if ok else 'MAL'} VLLM_Q4_KV_INT8=1: (QSA, MTP)"
                 f" por rango {[cuentas[r] for r in sorted(cuentas)]} de "
                 f"({qsa}, {mtp}),"
                 f" ek {eks}, {fallas} fallas")
    panel.anotar(f"memoria KV   {tokens if tokens is not None else '?'} tokens "
                 f"reservados, bloque {bloque if bloque is not None else '?'}, "
                 f"KV QSA {qsa + mtp} capas x 516 B por token y placa")
    if not ok:
        raise SystemExit(f"VLLM_Q4_KV_INT8=1 no llego entero al modelo: ver {log}")


# Filas de la tabla PLE de cada rango de TP (COMO_PROBAR, SK-51).
FILAS_PLE = {0: (0, 80001792), 1: (80001792, 160003584)}


def revisar_ple_sk(log: pathlib.Path, panel: Panel) -> None:
    """Fila ``llave PLE``: los dos rangos escribieron ``[SK-51] PLE <capa>.layers.1.ple
    por sk51: filas A-B de este rango`` con sus filas de ``FILAS_PLE`` y ninguna
    ``VLLM_Q4_PLE_SK=1 pero`` (una capa que siguio por el fork)."""
    texto = registro_servidor.leer(log)
    if os.environ.get("VLLM_Q4_PLE_INT4") == "1":
        # Con la tabla int4g32m la busqueda es SK-90 (fila llave PLE4) y SK-51 no entra.
        sk51 = len(re.findall(r"\[SK-51\] PLE \S+ por sk51", texto))
        marca = "ok " if not sk51 else "MAL"
        panel.anotar(f"llave PLE    {marca} VLLM_Q4_PLE_SK=1 con VLLM_Q4_PLE_INT4=1: "
                     f"busca SK-90 (fila llave PLE4), {sk51} capas por SK-51")
        if sk51:
            raise SystemExit(f"VLLM_Q4_PLE_SK=1 con VLLM_Q4_PLE_INT4=1 y SK-51: "
                             f"ver {log}")
        return
    vistas: dict[int, set] = {r: set() for r in FILAS_PLE}
    capas = set()
    for r, capa, a, b in re.findall(
            r"Worker_TP(\d+).*?\[SK-51\] PLE (\S+) por sk51: filas (\d+)-(\d+) de "
            r"este rango", texto):
        vistas.setdefault(int(r), set()).add((int(a), int(b)))
        capas.add(capa)
    fork = texto.count("VLLM_Q4_PLE_SK=1 pero")
    ok = (all(vistas[r] == {FILAS_PLE[r]} for r in FILAS_PLE)
          and set(vistas) == set(FILAS_PLE) and fork == 0
          and all(c.endswith("layers.1.ple") for c in capas))
    panel.anotar(f"llave PLE    {'ok ' if ok else 'MAL'} VLLM_Q4_PLE_SK=1: filas por "
                 f"rango {[sorted(vistas[r]) for r in sorted(vistas)]} de "
                 f"{[FILAS_PLE[r] for r in sorted(FILAS_PLE)]}, capas "
                 f"{sorted(capas)}, {fork} por el fork")
    if not ok:
        raise SystemExit(f"VLLM_Q4_PLE_SK=1 no llego entero al modelo: ver {log}")


def revisar_ple_int4(log: pathlib.Path, panel: Panel) -> None:
    """Fila ``llave PLE4``: los dos rangos cargaron la tabla int4g32m (``[PLE
    int4g32m] tabla de este rango: N filas de 72 B``, con los GiB) con las filas de
    ``FILAS_PLE``, la buscan con SK-90 (``[SK-90] PLE ... por sk90``, DECISIONES fila
    37) y SK-90 hizo su primera busqueda (``[SK-90] PLE ... primera busqueda``)."""
    texto = registro_servidor.leer(log)
    vistas = {int(r): (int(n), int(b), donde) for r, n, b, donde in re.findall(
        r"Worker_TP(\d+).*?\[PLE int4g32m\] tabla de este rango: (\d+) filas de "
        r"(\d+) B \(([^)]*)\)", texto)}
    esperadas = {r: b - a for r, (a, b) in FILAS_PLE.items()}
    sk90 = {int(r) for r in re.findall(r"Worker_TP(\d+).*?\[SK-90\] PLE \S+ por sk90",
                                        texto)}
    primera = {int(r) for r in re.findall(
        r"Worker_TP(\d+).*?\[SK-90\] PLE \S+ primera busqueda", texto)}
    ok = (set(vistas) == set(esperadas) and sk90 == set(esperadas)
          and primera == set(esperadas)
          and all(vistas[r][0] >= esperadas[r] and vistas[r][1] == 72
                  for r in esperadas))
    gib = [round(vistas[r][0] * vistas[r][1] / 2**30, 2) if r in vistas else None
           for r in sorted(esperadas)]
    panel.anotar(f"llave PLE4   {'ok ' if ok else 'MAL'} VLLM_Q4_PLE_INT4=1: por rango "
                 f"{[vistas.get(r) for r in sorted(esperadas)]} ({gib} GiB), filas "
                 f"propias {[esperadas[r] for r in sorted(esperadas)]}, busqueda por "
                 f"SK-90 en los rangos {sorted(sk90)}, primera busqueda en "
                 f"{sorted(primera)}")
    if not ok:
        raise SystemExit(f"VLLM_Q4_PLE_INT4=1 no llego entero al modelo: ver {log}")


def revisar_lm_head(log: pathlib.Path, panel: Panel, bf16: bool,
                    int8: bool = False) -> bool:
    """Fila ``lm_head``: lo que cada rango escribio de su lm_head ya cargado
    (``[Q4 lm_head]`` de vllm/idiotsavant/lm_head_q4.py: clase, metodo, dtype del peso,
    PN139 y entrada). Con ``int8`` (--lm-head-int8), int8rg sin PN139 con la entrada
    int8 rotada; si no (con o sin --lm-head-bf16, que ya no cambia nada), el peso en
    bf16 sin PN139: PN77/PN139 estan cerrados para el Qwen4 (``bf16`` queda por
    compatibilidad)."""
    texto = registro_servidor.leer(log)
    por_rango = dict(re.findall(r"Worker_TP(\d+).*?\[Q4 lm_head\] (.*)", texto))

    def bien_de(d):
        if int8:
            return ("PN139 no" in d and "peso int8rg" in d and "torch.int8" in d
                    and "entrada int8 rotada por token" in d)
        return "PN139 no" in d and "torch.bfloat16" in d

    bien = [bien_de(d) for d in por_rango.values()]
    ok = set(por_rango) == {"0", "1"} and all(bien)
    pedido = "int8rg pedido" if int8 else "bf16 pedido"
    # Una fila por rango y abreviada: el panel corta cada fila a 140 caracteres; el
    # texto entero queda en el registro del servidor.
    for r in ("0", "1"):
        d = por_rango.get(r)
        if d is None:
            panel.anotar(f"lm_head      MAL {pedido} TP{r}: sin la linea [Q4 lm_head] "
                         "en el registro")
            continue
        corto = (d.replace("clase ", "").replace("ParallelLMHeadQ4Int8, ", "")
                 .replace("MetodoLmHeadInt8, ", "").replace(" + escala", " +")
                 .replace(" (SK-42bf + SK-56)", "").replace("metodo ", "").replace("torch.", "")
                 .replace("EmbeddingMethod", "")
                 .replace("entrada en el dtype del modelo", "entrada sin cuantizar"))
        panel.anotar(f"lm_head      {'ok' if bien_de(d) else 'MAL'} {pedido} "
                     f"TP{r}: {corto}")
    return ok


def revisar_barreras(log: pathlib.Path, panel) -> bool:
    """Fila ``barreras``, en toda corrida con servidor propio, despues de medir: MAL si
    algun kernel de grilla persistente (hoy SK-55, la lectura w8fh de 1 fila) llego al
    tope de su barrera (sigue por su camino sin barrera: misma cuenta, mas lento; la medida
    de velocidad no vale). SK-81 (--hc-a8) no tiene barreras."""
    import re

    vistos = sorted(set(re.findall(r"la barrera de (SK-\d+) llego al tope en la placa (\S+)",
                                   registro_servidor.leer(log))))
    ok = not vistos
    panel.anotar(f"barreras     {'ok ' if ok else 'MAL'} "
                 + ("ningun tope de barrera de grilla" if ok else
                    "tope en " + ", ".join(f"{k} placa {p.rstrip(';')}" for k, p in vistos)
                    + ": la velocidad medida no vale"))
    return ok


def revisar_marlin_s16(log: pathlib.Path, panel: Panel) -> bool:
    """Fila ``marlin_s16``: si la extension de PN130 cargo en cada rango (``[Q4
    marlin_s16] cargada si/no`` que escribe el Qwen4 despues de cargar) y cuantas
    veces aparece el aviso de que falta. Ok: cargada en los dos rangos y ningun aviso.
    Sin la extension el Marlin W4A8 va por el kernel de vLLM (mas lento en prefill)."""
    texto = registro_servidor.leer(log)
    por_rango = dict(re.findall(r"Worker_TP(\d+).*?\[Q4 marlin_s16\] cargada (\w+)",
                                texto))
    falta = texto.count("[PN130] falta la extension compilada")
    ok = por_rango == {"0": "si", "1": "si"} and falta == 0
    rangos = ", ".join(f"TP{r} {v}" for r, v in sorted(por_rango.items()))
    panel.anotar(f"marlin_s16   {'ok' if ok else 'MAL'} cargada: "
                 f"{rangos or 'sin linea'}; falta={falta}")
    return ok

def revisar_lm_head_bf16(log: pathlib.Path, panel: Panel) -> None:
    if not revisar_lm_head(log, panel, True):
        raise SystemExit(
            f"VLLM_Q4_LM_HEAD_BF16=1 no dejo el lm_head en bf16: ver {log}")


def revisar_lm_head_int8(log: pathlib.Path, panel: Panel) -> None:
    """Fila ``lm_head`` con --lm-head-int8 y la linea de carga ``[Q4 lm_head int8]``
    de cada rango (carpeta, huellas, filas de la placa y MiB)."""
    texto = registro_servidor.leer(log)
    cargas = dict(re.findall(r"Worker_TP(\d+).*?\[Q4 lm_head int8\] (.*)", texto))
    for r in ("0", "1"):
        d = cargas.get(r)
        panel.anotar(f"lm_head i8   {'ok' if d else 'MAL'} TP{r}: "
                     f"{(d or 'sin la linea [Q4 lm_head int8]')[:118]}")
    if not (revisar_lm_head(log, panel, False, int8=True) and set(cargas) == {"0", "1"}):
        raise SystemExit(
            f"VLLM_Q4_LM_HEAD_INT8=1 no dejo el lm_head en int8rg: ver {log}")


def revisar_ple_proy_int8(log: pathlib.Path, panel: Panel) -> None:
    """Fila ``llave PLE proy int8``: la linea de carga ``[Q4 PLE proy int8]`` en los
    dos rangos, con la capa PLE convertida y la escala de la tabla FP8 doblada."""
    texto = registro_servidor.leer(log)
    cargas = dict(re.findall(r"Worker_TP(\d+).*?\[Q4 PLE proy int8\] (.*)", texto))
    ok = set(cargas) == {"0", "1"} and all(
        d.startswith("1 capa(s)") and "(tabla FP8)" in d for d in cargas.values())
    for r in ("0", "1"):
        d = cargas.get(r)
        panel.anotar(f"llave PLE proy int8 {'ok ' if ok and d else 'MAL'} TP{r}: "
                     f"{(d or 'sin la linea [Q4 PLE proy int8]')[:110]}")
    if not ok:
        raise SystemExit(
            f"VLLM_Q4_PLE_PROY_INT8=1 no llego entero al modelo: ver {log}")


def fila_de_referencia(registro: pathlib.Path, clave: str) -> dict:
    """La fila de pruebas.tsv de ``--igual-que``: la de esa ``fecha`` exacta o la unica
    de ese commit. Error (antes de levantar) si no hay una sola o le faltan hashes."""
    import csv

    if not registro.exists():
        raise SystemExit(f"--igual-que {clave}: no existe {registro}")
    with registro.open() as f:
        filas = list(csv.DictReader(f, delimiter="\t"))
    elegidas = [r for r in filas if r.get("fecha") == clave]
    if not elegidas:
        elegidas = [r for r in filas
                    if clave and (r.get("commit") or "").startswith(clave)]
    if len(elegidas) != 1:
        raise SystemExit(f"--igual-que {clave}: {len(elegidas)} filas en {registro} "
                         "(se pide una: la fecha exacta o un commit con una sola fila)")
    ref = elegidas[0]
    if not (ref.get("hash_prosa") and ref.get("hash_codigo")):
        raise SystemExit(f"--igual-que {clave}: la fila no tiene hashes")
    return ref


CORTADO = "~cortado"  # sufijo del hash de una generacion cortada por el tope


def _aceptacion(fila: dict) -> str:
    """La regla de aceptacion con muestreo de una fila, por su ``modo``."""
    modo = str(fila.get("modo") or "").split("+")
    if "aceptar_coincidencia" in modo:
        return "coincidencia"
    if "arbol_residuo" in modo:
        return "residuo"
    return "bloque"


def _col_hash(caso: str) -> str:
    """Columna del hash de ``caso``: ``hash_<caso>``; un perfil de ``--muestreo
    opencode`` (``opencode PERFIL``, prompt de codigo, semilla fija) va en
    ``hash_oc_<perfil>_codigo``."""
    if caso.startswith("opencode "):
        return f"hash_oc_{caso.split()[1]}_codigo"
    return f"hash_{caso}"


def tokens_borrador(fila: dict) -> str:
    """Tokens del borrador por paso de una fila de ``pruebas.tsv``: su columna
    ``tokens_borrador``; una fila de dflash de antes de la columna iba con los 7 de
    ``servir_q4.sh``. Vacio en los otros modos."""
    n = str(fila.get("tokens_borrador") or "")
    if not n and str(fila.get("modo") or "").split("+")[0] == "dflash":
        return "7"
    return n


def comparar_respuestas(ref: dict, fila: dict, panel) -> bool:
    """Fila ``igual-que``: mismos textos generados (hash de prosa y de codigo) y la
    misma consistencia que la corrida de referencia; MAL si algo difiere. Un hash de
    una generacion cortada (``CORTADO``, de este lado o de la referencia) no se
    compara: la fila es MAL y lo dice ("cortado, sin comparar"), no "distinto".

    Por caso (prosa y codigo siempre; funcion, 10k y opencode si alguna de las dos
    filas lo tiene), la huella COMPLETA (``hash_<caso>_todo``, todos los ids
    generados) cuando las dos filas la tienen ("completa N/N"); si no, la de los
    primeros 300 ("solo 300: ..."). ``opencode`` (``--muestreo opencode-corto``)
    corta siempre en el mismo tope: se compara aunque este cortado. Una linea por
    caso y una de resumen. Un caso que la referencia no tiene (ni la huella de 300 ni
    la completa; por ejemplo 10k u opencode en una fila vieja) dice "sin referencia"
    y no cuenta como MAL. Las filas viejas de ``pruebas.tsv`` son cortas: sus columnas
    nuevas llegan como None o vacias, y valen lo mismo que ausentes.

    Con otro numero de tokens del borrador (``--tokens``; ``tokens_borrador``) los
    casos greedy se comparan igual (el texto no depende del borrador); los de sorteo
    (opencode) se informan, iguales o distintos, sin contar como MAL: la muestra
    depende de los pasos."""

    def v(d: dict, k: str) -> str:
        x = d.get(k)
        return "" if x is None else str(x)

    na_tok, nb_tok = tokens_borrador(fila), tokens_borrador(ref)
    ok = True
    malos: list[str] = []
    perfiles = [f"opencode {p}" for p in PERFILES_OPENCODE]
    casos = ["prosa", "codigo"] + [c for c in ("funcion", "10k", "opencode",
                                               "presupuesto", *perfiles)
                                   if v(fila, _col_hash(c)) or v(ref, _col_hash(c))
                                   or v(fila, f"{_col_hash(c)}_todo")
                                   or v(ref, f"{_col_hash(c)}_todo")]
    for c in casos:
        a, b = v(fila, _col_hash(c)), v(ref, _col_hash(c))
        ta, tb = v(fila, f"{_col_hash(c)}_todo"), v(ref, f"{_col_hash(c)}_todo")
        if not (b or tb):
            panel.anotar(f"igual-que    --  {c:8s} sin referencia (la fila "
                         f"{ref.get('fecha')} no tiene este caso): {ta or a}")
            continue
        if c.startswith("opencode") and _aceptacion(fila) != _aceptacion(ref):
            # con sorteo, el texto depende de la regla de aceptacion (misma ley,
            # otra muestra): bloque, coincidencia y hoja contra el residuo no se
            # comparan entre si
            panel.anotar(f"igual-que    --  {c:8s} sin comparar: aceptacion "
                         f"{_aceptacion(fila)} contra {_aceptacion(ref)}: {ta or a}")
            continue
        if c.startswith("opencode") and na_tok != nb_tok:
            x, y = (ta, tb) if ta and tb else (a, b)
            panel.anotar(f"igual-que    --  {c:8s} sorteo, borrador {na_tok} contra "
                         f"{nb_tok}: {x} (ref {y}) "
                         + ("igual" if x == y else "distinto, esperable"))
            continue
        if not c.startswith("opencode") and (CORTADO in a or CORTADO in b):
            igual, texto = False, f"{a} (ref {b}) cortado, sin comparar"
        elif ta and tb:
            igual = ta == tb
            texto = (f"completa {ta.split('/')[-1]}/{tb.split('/')[-1]}: {ta}"
                     + ("" if igual else f" (ref {tb})"))
        else:
            igual = a == b
            falta = "la referencia" if ta else "esta corrida" if tb else "ninguna"
            texto = (f"solo 300 ({falta} no tiene la completa): {a}"
                     + ("" if igual else f" (ref {b})"))
        ok &= igual
        if not igual:
            # el resumen dice que hash se esperaba y cual salio
            malos.append(f"{c} {ta if ta and tb else a} (ref {tb if ta and tb else b})")
        panel.anotar(f"igual-que    {'ok ' if igual else 'MAL'} {c:8s} {texto}")
    na, nb = v(fila, "no_argmax_300"), v(ref, "no_argmax_300")
    ok &= na == nb
    marca = "ok " if ok else "MAL"
    panel.anotar(f"igual-que    {marca} mismas respuestas que la corrida "
                 f"{ref.get('fecha')} ({ref.get('commit')}): {len(casos)} casos; "
                 f"no_argmax_300 {na}" + ("" if na == nb else f" (ref {nb})")
                 + ("" if na_tok == nb_tok else f"; borrador {na_tok} (ref {nb_tok})")
                 + (f"; distintos: {', '.join(malos)}" if malos else ""))
    return ok


def parser() -> argparse.ArgumentParser:
    """Los argumentos de pruebas_q4.py (la prueba del comando exacto los usa)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", help="base | mtpN | dflash: como se levanta el servidor")
    ap.add_argument("--url", default="http://localhost:8010")
    ap.add_argument("--ya-arriba", action="store_true",
                    help="no levantar: usar el servidor que ya esta en --url")
    ap.add_argument("--dejar-arriba", action="store_true")
    ap.add_argument("--carga", type=float, default=300, help="tope para levantar (s)")
    ap.add_argument("--segundos", type=float, default=30, help="tope de la bateria (s)")
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--segundos-largo", type=float, default=60,
                    help="tope de la velocidad con ~10k de prompt (s)")
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    ap.add_argument("--agente", action="store_true",
                    help="servidor como para un agente: --enable-auto-tool-choice "
                    "--tool-call-parser qwen4 --reasoning-parser qwen4 "
                    "(sin plantilla Jinja: render nativo); apagado por defecto (la "
                    "bateria de velocidad no cambia)")
    ap.add_argument("--autotune", action="store_true",
                    help="TRITON_PRINT_AUTOTUNING=1 en el servidor de esta corrida y "
                    "fila autotune: la config ganadora por kernel y rango (adjunto) y "
                    "su huella en pruebas.tsv, para comparar arranques")
    ap.add_argument("--igual-que", metavar="FECHA|COMMIT",
                    help="fila igual-que: mismos hashes de prosa y codigo y misma "
                    "consistencia que esa corrida de pruebas.tsv (llaves bit a bit)")
    ap.add_argument("--jit-detalle", action="store_true",
                    help="vllm serve --jit-monitor-verbose: cada compilacion de kernel "
                    "despues del arranque en el registro, con sus constantes")
    ap.add_argument("--kl", action="store_true",
                    help="bateria de KL contra la referencia (solo base): ver arriba")
    ap.add_argument("--kl-ventanas", type=int, default=4)
    ap.add_argument("--kl-k", type=int, default=20, help="prompt_logprobs pedidos")
    ap.add_argument("--kl-ref", nargs="+",
                    help="por defecto datos/t/ref_ed.npz; una por --kl-eval")
    ap.add_argument("--kl-eval", nargs="+",
                    help="por defecto datos/calib.eval.npy; varias: un conjunto cada "
                    "una, en el mismo arranque")
    ap.add_argument("--sim", nargs="*", default=[],
                    help="salidas del simulador (.npz; sin ruta: datos/t/sim/NOMBRE)")
    ap.add_argument("--segundos-kl", type=float, default=300,
                    help="tope de la bateria de KL (s)")
    ap.add_argument("--kl-decode", action="store_true",
                    help="con --kl: tambien el camino de decode (decode forzado)")
    ap.add_argument("--kl-decode-prompt", type=int, default=64,
                    help="ids de prompt antes del decode forzado")
    ap.add_argument("--kl-decode-lote", action=argparse.BooleanOptionalAction,
                    default=False, help="despues, las ventanas a la vez (nunca "
                    "probado: Qwen4 solo se sirvio de a un pedido)")
    ap.add_argument("--segundos-decode", type=float, default=1800,
                    help="tope de cada pasada de decode (s)")
    ap.add_argument("--es", action="store_true",
                    help="dflash con la bateria en castellano (fila aparte, opcional): "
                    "sin esto dflash va en ingles (DECISIONES fila 42)")
    ap.add_argument("--esfuerzo", choices=("low", "high"),
                    help="reasoning_effort de los pedidos de velocidad (por defecto "
                    "high con dflash, low en los otros; la coherencia va con low)")
    ap.add_argument("--muestreo", choices=("greedy", "ficha", "opencode",
                                           "opencode-corto"),
                    default="greedy",
                    help="ficha: despues de la bateria greedy, los pedidos de "
                    "velocidad otra vez con el muestreo de la ficha del Qwen4 "
                    "(T=1.0, top_p 0.95, top_k 20, semilla fija); opencode: el "
                    "prompt de codigo y los de agente con los perfiles de "
                    "PERFILES_OPENCODE (semilla fija); solo dflash")
    ap.add_argument("--semillas", type=int, default=1, metavar="N",
                    help="con --muestreo opencode: cada perfil y caso con N "
                    "semillas fijas (la base y de a 1000); las filas cmp dan la "
                    "media y se suma 'opencode agg' por caso y perfil. 1: lo de "
                    "siempre")
    ap.add_argument("--presupuesto-pensar", type=int, metavar="N",
                    help="solo dflash: antes de la bateria, el prompt de codigo en "
                    "greedy con thinking_token_budget N (fila presupuesto; huella "
                    "comparada por --igual-que); levanta con --reasoning-parser qwen4")
    ap.add_argument("--tokens", type=int, metavar="N",
                    help="solo dflash: tokens del borrador por paso "
                    "(Q4_NUM_SPEC_TOKENS de servir_q4.sh, 1 a 7); sin esto, los de "
                    "siempre (7). El arbol y la capa en vivo son de 7: con otro N "
                    "se corta antes de levantar")
    ap.add_argument("--plan-agente",
                    help="plan de captura con los pedidos de agente apartados (fila "
                    "'velocidad agente', solo dflash; por defecto "
                    "datos/t/dflash2_captura/plan.jsonl)")
    ap.add_argument("--banco-apartado",
                    help="solo dflash: banco apartado de las vueltas de "
                    "dflash2_rdsm_q4.py (dflash2_vueltas.py), cada pedido en greedy "
                    "y con su perfil de opencode; va con --json-apartado")
    ap.add_argument("--json-apartado",
                    help="donde escribir las mediciones y el resumen del banco")
    llaves_q4.agregar(ap, con_borrador=True)
    return ap


def revisar_args(ap: argparse.ArgumentParser, a: argparse.Namespace,
                 datos: pathlib.Path | None = None) -> None:
    """Todo lo que corta por argumentos, antes del panel y de la placa: las
    combinaciones propias de pruebas_q4.py, ``--candidata`` y ``llaves_q4.validar``
    (llaves, modo, tap, modelo). Con ``--candidata`` deja las llaves y el modelo."""
    if a.es and a.modo != "dflash":
        ap.error("--es va con dflash (los otros modos ya van en castellano)")
    if a.muestreo != "greedy" and (a.modo != "dflash" or a.kl):
        ap.error(f"--muestreo {a.muestreo} va con dflash y sin --kl")
    n = getattr(a, "presupuesto_pensar", None)
    if n is not None and (a.modo != "dflash" or a.kl or a.agente or n < 1):
        ap.error("--presupuesto-pensar N va con dflash, sin --kl ni --agente, N >= 1")
    t = getattr(a, "tokens", None)
    if t is not None and (a.modo != "dflash" or not 1 <= t <= 7):
        ap.error("--tokens N va con dflash, N de 1 a 7 (bloque de 8 del borrador)")
    if a.semillas < 1 or (a.semillas > 1 and a.muestreo != "opencode"):
        ap.error("--semillas N va con --muestreo opencode y N >= 1")
    if bool(getattr(a, "banco_apartado", None)) != bool(
            getattr(a, "json_apartado", None)):
        ap.error("--banco-apartado y --json-apartado van juntos")
    if getattr(a, "banco_apartado", None):
        if a.modo != "dflash" or a.kl:
            ap.error("--banco-apartado va con dflash y sin --kl")
        if not pathlib.Path(a.banco_apartado).is_file():
            ap.error(f"--banco-apartado {a.banco_apartado}: no existe")
    llaves_q4.aplicar_candidata(a, datos)
    if a.kl and a.modo != "base":
        ap.error("--kl solo con base: prompt_logprobs sin especulacion")
    if a.kl_decode and not a.kl:
        ap.error("--kl-decode va con --kl")
    if getattr(a, "volcado_decode", False) and not a.kl_decode:
        ap.error("--volcado-decode va con --kl --kl-decode (los tokens forzados)")
    if a.autotune and (a.ya_arriba or a.kl):
        ap.error("--autotune levanta el servidor y va con la bateria (sin --kl)")
    llaves_q4.validar(a, a.ya_arriba, datos or candado_gpu.datos())


def main() -> None:
    ap = parser()
    a = ap.parse_args()
    revisar_args(ap, a)
    global ESFUERZO
    ESFUERZO = esfuerzo(a)
    usar_textos(idioma(a))

    datos = candado_gpu.datos()
    (datos / "t").mkdir(exist_ok=True)
    # Los registros llevan la configuracion entera (modo, llaves y tap): dos corridas
    # de la tanda con el mismo modo no se pisan.
    config = llaves_q4.configuracion(a)
    nombre = (config + ("+kl" if a.kl else "") + ("+decode" if a.kl_decode else "")
              + ("" if a.muestreo == "greedy" else f"+{a.muestreo}")
              + (f"+{a.semillas}semillas" if a.semillas > 1 else "")
              + (f"+{a.tokens}tok" if a.tokens not in (None, 7) else ""))
    referencia = None
    if a.igual_que:
        if a.kl:
            ap.error("--igual-que va sin --kl")
        referencia = fila_de_referencia(datos / "t" / "pruebas.tsv", a.igual_que)
    hojas = any(ll.sufijo in ("arbol_hojas", "arbol_forma")
                for ll in llaves_q4.prendidas(a))
    if hojas and not a.igual_que:
        # el arbol con hojas tiene que dar el texto de la cadena: fila igual-que
        ap.error("--arbol-hojas y --arbol-forma piden --igual-que FECHA (la corrida en "
                 "cadena con las mismas llaves, sin hojas)")
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    al_fondo(datos / "t" / f"avance_{para_archivo(nombre)}.log")
    panel = Panel(nombre, datos / "t" / f"avance_{para_archivo(nombre)}.log")
    if a.modo == "dflash" and a.tokens is not None:
        os.environ["Q4_NUM_SPEC_TOKENS"] = str(a.tokens)
    tokens = (os.environ.get("Q4_NUM_SPEC_TOKENS") or "7") if a.modo == "dflash" else ""
    de_siete = [ll.opcion for ll in llaves_q4.prendidas(a)
                if ll.sufijo in ("arbol", "vivo_corrector")]
    if tokens not in ("", "7") and de_siete:
        # arbol_runner_q4._preparar_forma (K = T - 1 = 7) y corrector.Corrector (P = 7)
        # cortan al arrancar: se corta antes de tomar la placa
        panel.anotar(f"borrador     MAL {tokens} tokens con {' '.join(de_siete)}: "
                     "el arbol y la capa en vivo son de 7 posiciones; no se levanta")
        panel.cerrar()
        raise SystemExit(f"--tokens {tokens} va sin {' '.join(de_siete)}")
    # Sello de la corrida: el registro del servidor y los adjuntos lo llevan, para que
    # dos corridas de la misma configuracion no se pisen.
    a.sello, a.adjuntos = time.strftime("%Y%m%d-%H%M%S"), datos / "t" / "adj"
    codigo = llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    llaves_q4.revisar_vllm(panel)
    espera = candado_gpu.espera_de_cola()
    if candado_gpu.tomar_en_panel(panel, f"pruebas_q4 {nombre}", espera):
        codigo = llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    if not a.ya_arriba:
        candado_gpu.revisar_placas(panel, espera=min(espera, 120))
    if a.kl:
        kl_datos = preparar_kl(a, datos, panel)
    else:
        panel.etapa("cargando el tokenizer", None)
        from transformers import AutoTokenizer

        tk = AutoTokenizer.from_pretrained(datos / "q4-tok-oficial",
                                           trust_remote_code=True)
        medida = prompt_largo(tk, "medida")
        largos = prompt_calentar(tk, medida, largo=True), medida
        if min(map(len, largos)) < MINIMO_LARGO:
            panel.anotar(f"prompt largo MAL {[len(x) for x in largos]} tokens, minimo "
                         f"{MINIMO_LARGO}")
            panel.cerrar()
            raise SystemExit("el prompt largo salio corto: ver COPIAS_LARGO")
        panel.anotar(f"prompt largo ok  {len(largos[1])} tokens (min {MINIMO_LARGO}), "
                     f"calentamiento {len(largos[0])}")
    s = Servidor(a.url, panel)
    proc = None
    fila = {"fecha": time.strftime("%F %T"), "modo": config,
            "commit": codigo["commit"], "sucio": codigo["sucio"],
            "idioma": idioma(a), "esfuerzo": ESFUERZO, "sello": a.sello}
    panel.anotar(f"textos       {fila['idioma']}, reasoning_effort {ESFUERZO} en la "
                 "velocidad (coherencia: low)")
    # --volcado-capas pone su carpeta con el sello de la corrida (entorno de la llave)
    llaves_q4.prender(a, a.ya_arriba, datos)
    if a.modelo:
        panel.anotar(f"modelo       {os.environ['MODELO']} (--modelo)")
    borrador = borrador_pedido(a, datos)
    if borrador is not None:
        os.environ["BORRADOR"] = str(borrador)
        panel.anotar(f"borrador     {borrador} (tap_hc={a.tap_hc or 'el del config'})")
    fila["tokens_borrador"] = tokens
    if tokens:
        panel.anotar(f"borrador     {tokens} tokens por paso (Q4_NUM_SPEC_TOKENS"
                     + (f", --tokens {a.tokens})" if a.tokens is not None else ")"))
    log = datos / "t" / f"servidor_{para_archivo(nombre)}_{a.sello}.log"
    panel.anotar(f"sello        {a.sello}: servidor {log.name}, adjuntos en "
                 f"{a.adjuntos}")
    falla: BaseException | None = None
    try:
        if a.ya_arriba:
            panel.vllm = f"ya arriba en {a.url}"
        else:
            if s.arriba():
                raise SystemExit(
                    f"ya hay un servidor en {a.url}: --ya-arriba o bajarlo"
                )
            llaves_q4.revisar_ram(panel)
            extra = extra_decode(a, kl_datos) if a.kl_decode else ()
            if a.agente:
                import pensar_chat

                extra += pensar_chat.argumentos_servidor()
                panel.anotar(f"agente       servidor con {' '.join(extra)}")
            if a.presupuesto_pensar is not None:
                extra += ("--reasoning-parser", "qwen4")
                panel.anotar("presupuesto  servidor con --reasoning-parser qwen4 "
                             f"(thinking_token_budget {a.presupuesto_pensar})")
            if a.jit_detalle:
                extra += ("--jit-monitor-verbose",)
            if a.autotune:
                os.environ["TRITON_PRINT_AUTOTUNING"] = "1"
                os.environ["PYTHONUNBUFFERED"] = "1"
            proc = levantar(a.modo, log, s, a.carga, extra)
            candado_gpu.anotar_memoria(panel, "con vLLM arriba")
            soltar_checkpoint(log, panel, borrador)
            llaves_q4.revisar(a, globals(), log, panel, datos)
            if not (a.lm_head_bf16 or a.lm_head_int8):
                revisar_lm_head(log, panel, False)
            revisar_marlin_s16(log, panel)
            kv_tokens, bloque_atencion = kv_del_registro(log)
            fila["kv_tokens"] = "" if kv_tokens is None else kv_tokens
            fila["bloque_atencion"] = "" if bloque_atencion is None else bloque_atencion
            if borrador is not None:
                tap = a.tap_hc or tap_del_config(types.SimpleNamespace(
                    **json.loads((borrador / "config.json").read_text())))
                revisar_tap_hc(log, panel, tap, borrador)
        if a.kl:
            bateria_kl(s, a, kl_datos, fila, datos, config)
        else:
            if a.presupuesto_pensar is not None:
                caso_presupuesto(s, tk, a, fila)
            bateria(s, tk, a, fila)
            velocidad_larga(s, a, fila, *largos)
            largos_nuevos(s, a, fila, tk)
            if a.modo == "dflash":
                velocidad_agente(s, a, fila, datos)
            if a.muestreo == "ficha":
                muestreo_ficha(s, tk, a, fila)
            if a.muestreo == "opencode":
                muestreo_opencode(s, tk, a, fila, datos)
            if a.muestreo == "opencode-corto":
                muestreo_opencode_corto(s, tk, a, fila)
            if a.banco_apartado:
                medir_banco_apartado(s, a, borrador)
            if referencia is not None:
                comparar_respuestas(referencia, fila, panel)
            if any(ll.sufijo == "vivo_corrector" for ll in llaves_q4.prendidas(a)):
                volcar_capa(s, panel)
            if not a.ya_arriba:
                revisar_jit(log, panel, a.jit_detalle)
            if not a.ya_arriba and (getattr(a, "borrador_penal", False)
                                    or getattr(a, "borrador_filtros", False)):
                # Recorrido propio del borrador (DECISIONES 68): filas que recorrio
                # y en cuantas cambiaron las penalizaciones o los filtros.
                import llave_rapidas_q4

                llave_rapidas_q4.revisar_borrador_contadores(
                    log, panel, getattr(a, "borrador_penal", False),
                    getattr(a, "borrador_filtros", False))
            if not a.ya_arriba and {"vivo_corrector", "arbol_forma"} <= {
                    ll.sufijo for ll in llaves_q4.prendidas(a)}:
                # la capa en vivo con el arbol (DECISIONES 84): contadores y errores
                import llave_rapidas_q4

                llave_rapidas_q4.revisar_vivo_arbol(log, panel)
            if not a.ya_arriba and any(ll.sufijo == "diag_huellas_capas"
                                       for ll in llaves_q4.prendidas(a)):
                # el estado se anota en los pasos de la ventana: despues de la bateria
                import llave_rapidas_q4

                llave_rapidas_q4.revisar_diag_huellas_estado(log, panel)
            if not a.ya_arriba and any(
                    ll.sufijo == "arbol_hojas" for ll in llaves_q4.prendidas(a)):
                # arbol con hojas a mano (DECISIONES 81): hojas aceptadas > 0
                import llave_arbol_q4

                llave_arbol_q4.revisar_hojas(
                    log, panel, getattr(a, "arbol_sin_aceptar", False))
                if getattr(a, "arbol_espejo", False):
                    llave_arbol_q4.revisar_espejo_dif(log, panel)
                    llave_arbol_q4.revisar_leido(log, panel)
                if getattr(a, "diag_pares", False):
                    llave_arbol_q4.revisar_pares(log, panel)
            if not a.ya_arriba and any(
                    ll.sufijo == "arbol_forma" for ll in llaves_q4.prendidas(a)):
                # forma elegida en la placa (DECISIONES 81, etapa B): la calibracion
                # solo anota; la forma, con 0 descartadas por cierre
                import llave_arbol_q4

                llave_arbol_q4.revisar_calibracion(log, panel)
                llave_arbol_q4.revisar_forma(log, panel)
                llave_arbol_q4.revisar_pasos(log, panel)
                llave_arbol_q4.revisar_hojas(log, panel)
                if getattr(a, "arbol_residuo", False):
                    llave_arbol_q4.revisar_residuo(log, panel)
            if not a.ya_arriba and getattr(a, "arbol_tiempos", False):
                import llave_arbol_q4

                llave_arbol_q4.revisar_tiempos(log, panel)
            if not a.ya_arriba and getattr(a, "topk_sk", False):
                import llave_arbol_q4

                llave_arbol_q4.revisar_topk_rutas(log, panel)
            if a.autotune:
                revisar_autotune(log, panel, a, fila)
        if not a.ya_arriba and not revisar_barreras(log, panel):
            raise SystemExit(f"una barrera de grilla llego al tope: ver {log}")
    except BaseException as e:
        falla = e
        raise
    finally:
        if falla is not None:
            motivo = (str(falla).strip().splitlines() or [type(falla).__name__])[0]
            panel.anotar(f"fallo        MAL {motivo[:120]} | servidor: "
                         f"{ultimo_error(log) if not a.ya_arriba else '-'}")
        if proc is not None:
            candado_gpu.anotar_memoria(panel, "antes de bajar vLLM")
        if proc is not None and not a.dejar_arriba:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)
        panel.cerrar()

    if a.kl:
        return
    registro = datos / "t" / "pruebas.tsv"
    columnas = ["fecha", "modo", "coherencia", "pp_prosa", "tg_prosa", "pp_codigo",
                "tg_codigo", "no_argmax_300", "tokens_por_paso", "aceptacion_pos",
                "pp_10k", "tg_10k", "tpp_prosa", "ms_paso_prosa", "tpp_codigo",
                "ms_paso_codigo", "tpp_10k", "ms_paso_10k", "hash_prosa",
                "hash_codigo", "kv_tokens", "bloque_atencion", "commit", "sucio",
                "calentamiento_1k5", "pp_calentamiento",
                "pp_largos_nuevos", "hash_prosa_repite", "huella_autotune",
                "repite_lp", "idioma", "esfuerzo", "pp_funcion", "tg_funcion",
                "tpp_funcion", "ms_paso_funcion", "hash_funcion", "muestreo",
                "tpp_ficha_prosa", "tg_ficha_prosa", "hash_ficha_prosa",
                "tpp_ficha_codigo", "tg_ficha_codigo", "hash_ficha_codigo",
                "tpp_ficha_funcion", "tg_ficha_funcion", "hash_ficha_funcion",
                "tpp_agente", "tg_agente", "acep_agente", "tpp_agente_1",
                "tpp_agente_2", "tpp_agente_3", "hash_opencode", "tpp_opencode",
                "sello", "hash_prosa_todo", "hash_codigo_todo", "hash_funcion_todo",
                "hash_10k_todo", "hash_opencode_todo",
                *(f"{_col_hash(f'opencode {p}')}{s}" for p in PERFILES_OPENCODE
                  for s in ("", "_todo")),
                "hash_presupuesto", "hash_presupuesto_todo", "tpp_presupuesto",
                "tokens_borrador"]
    llaves_q4.agregar_fila(registro, columnas, fila)
    print(f"fila agregada a {registro}")


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
