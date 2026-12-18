"""Pedidos y lectura de /metrics para el engine de prueba del borrador vivo
(biblioteca de ``vivo_engine.py``; no se corre sola).

Los casos de ``CASOS`` van por ``/v1/chat/completions`` en stream, uno por vez, con el
muestreo de opencode y la semilla que se pide (dos corridas con las mismas semillas
mandan lo mismo):

* ``chat``: pregunta corta, ``reasoning_effort`` low;
* ``razonamiento``: problema con ``reasoning_effort`` high;
* ``herramienta``: una herramienta ``obtener_clima`` que tiene que llamar;
* ``codigo``: una funcion de Python, effort low;
* ``prosa``: dos parrafos, perfil de prosa.

Por pedido: tokens, tok/s de decode (del primer token al ultimo), tokens por paso y
lo que sumo cada tramo (delta de ``/metrics`` alrededor del pedido: con un pedido por
vez, todo lo que cambio es de ese pedido). ``MAL`` si la respuesta vino vacia;
``razonamiento`` sin ``reasoning_content`` o sin tokens en el tramo ``pensamiento``;
``herramienta`` sin ``tool_calls`` o sin tokens en el tramo ``herramienta``.

``revisar_metricas``: las 19 familias ``vllm:q4_vivo_*`` de la seccion 3, ``info`` con
commit y rama, y que la suma por tramo y grupo de ``aceptados``, ``propuestos``,
``pasos`` y ``aceptados_pos`` coincida con ``vllm:spec_decode_num_accepted_tokens``,
``..._num_draft_tokens``, ``..._num_drafts`` y ``..._num_accepted_tokens_per_pos``.
"""

from __future__ import annotations

import functools
import json
import pathlib
import re
import time
import urllib.request

FAMILIAS = (
    "info", "pasos", "propuestos", "aceptados", "aceptados_pos", "tokens",
    "temperatura", "alfa", "ranura_activa", "ranura_version", "ordenes",
    "captura_filas", "captura_bytes", "captura_descartes", "captura_cola",
    "entrenador_perdida", "entrenador_pasos", "vigia_estado", "vigia_vueltas_atras",
)
PREFIJO = "vllm:q4_vivo_"
TRAMOS = ("pensamiento", "respuesta", "herramienta")
MOTIVOS = ("sin_verificacion", "cortado", "vencido", "cola", "disco", "anillo",
           "error", "tirado", "retenida")

AGENTE = {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.06,
          "presence_penalty": 1.5}
PROSA = {"temperature": 0.35, "top_p": 0.95, "top_k": 20, "min_p": 0.08,
         "presence_penalty": 1.5, "repetition_penalty": 1.05}
HERRAMIENTA = {
    "type": "function",
    "function": {
        "name": "obtener_clima",
        "description": "Devuelve el clima actual de una ciudad.",
        "parameters": {
            "type": "object",
            "properties": {"ciudad": {"type": "string"},
                           "unidad": {"type": "string",
                                      "enum": ["celsius", "fahrenheit"]}},
            "required": ["ciudad"],
        },
    },
}
CASOS = {
    "chat": ({"messages": [{"role": "user", "content":
                            "What is the capital of Argentina? One sentence."}],
              "reasoning_effort": "low", "max_tokens": 400}, AGENTE),
    "razonamiento": ({"messages": [{"role": "user", "content":
                                    "A train leaves at 9:40 and travels 210 km at "
                                    "84 km/h, then waits 18 minutes and travels "
                                    "95 km more at 76 km/h. At what time does it "
                                    "arrive? Show the reasoning briefly."}],
                      "reasoning_effort": "high", "max_tokens": 4000}, AGENTE),
    "herramienta": ({"messages": [{"role": "user", "content":
                                   "Use the tool: what's the weather in Rosario, "
                                   "Argentina, in celsius?"}],
                     "tools": [HERRAMIENTA], "tool_choice": "auto",
                     "reasoning_effort": "low", "max_tokens": 1000}, AGENTE),
    "codigo": ({"messages": [{"role": "user", "content":
                              "Write a Python function that merges overlapping "
                              "intervals given as a list of (start, end) tuples, "
                              "with three unittest cases."}],
                "reasoning_effort": "low", "max_tokens": 1500}, AGENTE),
    "prosa": ({"messages": [{"role": "user", "content":
                             "Write two paragraphs about why rivers meander."}],
               "reasoning_effort": "low", "max_tokens": 900}, PROSA),
}


# Pedidos variados de ``vivo_engine carga`` (por defecto; ``--fijos`` vuelve a
# ``CASOS``): los mismos cinco tipos, cada pedido armado de una plantilla con
# parametros sorteados por su semilla (``caso_variado``; la misma semilla, el mismo
# pedido). Los casos fijos de ``comprobar`` no cambian.
PAISES = ("Argentina", "Chile", "Uruguay", "Peru", "Colombia", "Mexico", "Canada",
          "Japan", "Kenya", "Norway", "Portugal", "Vietnam", "Egypt", "Australia",
          "Poland", "Morocco", "Iceland", "Indonesia", "Turkey", "Brazil")
CONCEPTOS = ("photosynthesis", "inflation", "a hash table", "plate tectonics",
             "the placebo effect", "compound interest", "a black hole",
             "garbage collection", "natural selection", "a mortgage", "TCP",
             "the greenhouse effect", "a vaccine", "public-key cryptography",
             "supply and demand", "an index fund", "entropy", "a compiler")
PREGUNTAS = ("What is the capital of {pais}? One sentence.",
             "Explain {concepto} to a teenager in three sentences.",
             "Give me two quick facts about {pais}.",
             "What is the difference between {concepto} and {concepto2}? Be brief.",
             "Name three foods typical of {pais} and say what each is.")
CIUDADES = ("Rosario, Argentina", "Cordoba, Argentina", "Mendoza, Argentina",
            "Valparaiso, Chile", "Montevideo, Uruguay", "Lima, Peru",
            "Medellin, Colombia", "Guadalajara, Mexico", "Toronto, Canada",
            "Osaka, Japan", "Nairobi, Kenya", "Bergen, Norway", "Porto, Portugal",
            "Hanoi, Vietnam", "Cairo, Egypt", "Perth, Australia", "Krakow, Poland",
            "Reykjavik, Iceland", "Izmir, Turkey", "Recife, Brazil")
CONVERTIR = {
    "type": "function",
    "function": {
        "name": "convertir_moneda",
        "description": "Convierte un monto entre dos monedas con la cotizacion del dia.",
        "parameters": {
            "type": "object",
            "properties": {"monto": {"type": "number"},
                           "desde": {"type": "string"},
                           "hacia": {"type": "string"}},
            "required": ["monto", "desde", "hacia"],
        },
    },
}
MONEDAS = ("USD", "EUR", "ARS", "BRL", "JPY", "GBP", "CLP", "MXN")
TAREAS = ("merges overlapping intervals given as a list of (start, end) tuples",
          "returns the k most frequent words of a text, ties broken alphabetically",
          "parses an ISO 8601 duration like P3DT4H5M into seconds",
          "finds the shortest path in a grid with walls using BFS",
          "validates a Sudoku board given as a 9x9 list of lists",
          "implements an LRU cache with get and put in O(1)",
          "computes the longest common subsequence of two strings",
          "evaluates an arithmetic expression with + - * / and parentheses",
          "groups anagrams from a list of words",
          "rotates an N x N matrix 90 degrees in place",
          "splits a list into chunks of size n without itertools",
          "detects a cycle in a directed graph given as an adjacency dict",
          "formats a number of bytes as a human readable string (KiB, MiB, GiB)",
          "computes running median of a stream of integers with two heaps",
          "converts a Roman numeral to an integer and back",
          "deduplicates a list of dicts by a given key keeping the last one")
LENGUAJES = (("Python", "three unittest cases"), ("Python", "pytest tests"),
             ("TypeScript", "three Jest tests"), ("Go", "a table-driven test"),
             ("Rust", "three #[test] functions"))
TEMAS = ("why rivers meander", "how bees choose a new nest site",
         "the history of the printing press", "why the sky is blue at noon and red "
         "at sunset", "how a city decides where to build a subway line",
         "what makes sourdough bread rise", "how coral reefs form",
         "why some languages have grammatical gender", "how lighthouses were "
         "kept running before electricity", "the life cycle of a star like the Sun",
         "how tides work", "why cats purr")
FORMAS = ("Write two paragraphs about {tema}.",
          "Write a short essay (three paragraphs) about {tema}.",
          "Explain {tema} in a friendly tone, in about 250 words.",
          "Write a short story for children that explains {tema}.")


def _razonamiento(rng) -> str:
    """Un problema con numeros sorteados (cuatro formas)."""
    forma = int(rng.integers(4))
    if forma == 0:
        h, m = int(rng.integers(6, 12)), int(rng.choice((0, 10, 20, 25, 40, 50)))
        d1, v1 = int(rng.integers(120, 320)), int(rng.integers(60, 110))
        e, d2, v2 = (int(rng.integers(5, 30)), int(rng.integers(40, 150)),
                     int(rng.integers(50, 100)))
        return (f"A train leaves at {h}:{m:02d} and travels {d1} km at {v1} km/h, "
                f"then waits {e} minutes and travels {d2} km more at {v2} km/h. At "
                "what time does it arrive? Show the reasoning briefly.")
    if forma == 1:
        a, b, c = (int(rng.integers(3, 12)) for _ in range(3))
        return (f"Pipe A fills a tank in {a} hours, pipe B in {b} hours and a drain "
                f"empties it in {c + max(a, b)} hours. With all three open, how long "
                "does it take to fill the empty tank? Show the reasoning briefly.")
    if forma == 2:
        p, s, q = (int(rng.integers(40, 400)), int(rng.integers(10, 40)),
                   int(rng.integers(5, 30)))
        return (f"A jacket costs {p} dollars. It is discounted {s} %, then a {q} % "
                "tax is added to the discounted price. What is the final price, and "
                "what single percentage change from the original does it represent? "
                "Show the reasoning briefly.")
    # s = (y - 2) x: con y >= 3 siempre tiene solucion entera
    x, y = int(rng.integers(3, 15)), int(rng.integers(3, 7))
    return (f"Ana is {y} times as old as her son. In {x} years she will be "
            f"{y - 1} times as old as him. How old are they now? Show the reasoning "
            "briefly.")


def caso_variado(caso: str, semilla: int) -> tuple[dict, dict]:
    """(cuerpo, muestreo) de un pedido del tipo ``caso`` (uno de ``CASOS``) armado
    con la semilla: misma semilla, mismo pedido. El esfuerzo, el muestreo y el tope
    de salida son los del tipo (codigo y prosa algo mas largos: salidas realistas)."""
    import numpy as np

    rng = np.random.default_rng([semilla, list(CASOS).index(caso)])

    def uno(xs):
        return xs[int(rng.integers(len(xs)))]

    if caso == "chat":
        c1, c2 = rng.choice(len(CONCEPTOS), 2, replace=False)
        texto = uno(PREGUNTAS).format(pais=uno(PAISES), concepto=CONCEPTOS[c1],
                                      concepto2=CONCEPTOS[c2])
        return ({"messages": [{"role": "user", "content": texto}],
                 "reasoning_effort": "low", "max_tokens": 400}, AGENTE)
    if caso == "razonamiento":
        return ({"messages": [{"role": "user", "content": _razonamiento(rng)}],
                 "reasoning_effort": "high", "max_tokens": 4000}, AGENTE)
    if caso == "herramienta":
        if rng.integers(2):
            texto = (f"Use the tool: what's the weather in {uno(CIUDADES)}, in "
                     f"{uno(('celsius', 'fahrenheit'))}?")
        else:
            d, h = rng.choice(len(MONEDAS), 2, replace=False)
            texto = (f"Use the tool: convert {int(rng.integers(5, 5000))} "
                     f"{MONEDAS[d]} to {MONEDAS[h]}.")
        return ({"messages": [{"role": "user", "content": texto}],
                 "tools": [HERRAMIENTA, CONVERTIR], "tool_choice": "auto",
                 "reasoning_effort": "low", "max_tokens": 1000}, AGENTE)
    if caso == "codigo":
        leng, pruebas = uno(LENGUAJES)
        texto = f"Write a {leng} function that {uno(TAREAS)}, with {pruebas}."
        return ({"messages": [{"role": "user", "content": texto}],
                 "reasoning_effort": "low", "max_tokens": 2000}, AGENTE)
    if caso == "prosa":
        texto = uno(FORMAS).format(tema=uno(TEMAS))
        return ({"messages": [{"role": "user", "content": texto}],
                 "reasoning_effort": "low", "max_tokens": 1200}, PROSA)
    raise ValueError(f"caso {caso!r}: va uno de {list(CASOS)}")


# Casos largos (medicion de velocidad de ``vivo_engine memoria`` y ``carga
# --largos``): contexto real de agente (prompt de sistema, herramientas y archivos
# del repositorio leidos con read_file, fijados en ``CONTEXTO_COMMIT`` para que dos
# fases manden lo mismo) y salidas de al menos ``SALIDA_MIN`` tokens.
CONTEXTO_COMMIT = "ae4bc9e020"
ENTRADA_MIN = 5000
SALIDA_MIN = 2000
SALIDA_MAX = 3000
SISTEMA_AGENTE = (
    "You are a coding agent working in the vllm-idiotsavant repository (a fork of "
    "vLLM with custom speculative decoding code under vllm/idiotsavant/). You can "
    "read and write files and run shell commands with the provided tools. Be "
    "thorough and complete: never abbreviate code, never leave placeholders or "
    "'...' and never say 'the rest is similar'. Follow the existing code style.")


def _funcion(nombre: str, descripcion: str, props: dict, req: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": nombre, "description": descripcion,
        "parameters": {"type": "object", "properties": props, "required": req}}}


HERRAMIENTAS_AGENTE = [
    _funcion("read_file", "Read a file of the repository.",
             {"path": {"type": "string"}}, ["path"]),
    _funcion("write_file", "Create or overwrite a file with the given full content.",
             {"path": {"type": "string"}, "content": {"type": "string"}},
             ["path", "content"]),
    _funcion("edit_file", "Replace an exact string in a file.",
             {"path": {"type": "string"}, "old_string": {"type": "string"},
              "new_string": {"type": "string"}}, ["path", "old_string",
                                                   "new_string"]),
    _funcion("bash", "Run a shell command in the repository.",
             {"command": {"type": "string"}}, ["command"]),
]


def _leido(rutas: list[str]) -> list[dict]:
    """Mensajes de un agente que leyo ``rutas`` (contenido en ``CONTEXTO_COMMIT``)."""
    import subprocess

    raiz = pathlib.Path(__file__).resolve().parents[3]
    llamadas, resultados = [], []
    for i, ruta in enumerate(rutas):
        texto = subprocess.run(["git", "-C", str(raiz), "show",
                                f"{CONTEXTO_COMMIT}:{ruta}"], capture_output=True,
                               text=True, check=True).stdout
        ident = f"call_{i}"
        llamadas.append({"id": ident, "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": ruta})}})
        resultados.append({"role": "tool", "tool_call_id": ident, "content": texto})
    return [{"role": "assistant", "content": "", "tool_calls": llamadas},
            *resultados]


@functools.cache
def casos_largos() -> dict[str, tuple[dict, dict]]:
    """``modulo`` (un paquete completo en la respuesta), ``archivo`` (una llamada a
    write_file con un archivo largo) y ``razonar`` (esfuerzo alto, ~25 mil tokens de
    contexto)."""
    def caso(rutas, pedido, esfuerzo, herramientas):
        msgs = [{"role": "system", "content": SISTEMA_AGENTE},
                {"role": "user", "content": "Read the files you need first."},
                *_leido(rutas), {"role": "user", "content": pedido}]
        cuerpo = {"messages": msgs, "reasoning_effort": esfuerzo,
                  "max_tokens": SALIDA_MAX}
        if herramientas:
            cuerpo.update(tools=herramientas, tool_choice="auto")
        return cuerpo, AGENTE

    escribir = [h for h in HERRAMIENTAS_AGENTE
                if h["function"]["name"] == "write_file"]

    return {
        "modulo": caso(
            ["vllm/idiotsavant/vivo/memoria.py",
             "vllm/idiotsavant/vivo/memoria_kernels.py",
             "vllm/idiotsavant/vivo/opciones.py"],
            "Write a complete standalone Python package `ventana_lab` that "
            "reimplements, in pure NumPy, the short memory you just read (window of "
            "distinct tokens, last appearance, per-word score with half-life, "
            "eviction by decayed score then recency, the three weight shapes "
            "plana/decae/lista, and the accepted/rejected counters). Files: "
            "ventana_lab/__init__.py, ventana_lab/core.py (full implementation with "
            "docstrings), ventana_lab/sim.py (a simulator of token streams with "
            "configurable repetition that reports window statistics), "
            "ventana_lab/cli.py (argparse command line) and tests/test_core.py with "
            "at least 30 pytest tests. Do not call tools: answer with every file "
            "in full, each in its own fenced code block preceded by its path.",
            "low", None),
        "archivo": caso(
            ["vllm/idiotsavant/vivo/captura.py", "vllm/idiotsavant/vivo/rutas.py"],
            "Create tools/idiotsavant/qwen4/leer_captura.py with the write_file "
            "tool: a complete reader and validator for the capture format written "
            "by captura.py (every array, shape and dtype, the meta record, "
            "fragments, partial fragments, fc arrays), with a class per concept, "
            "full docstrings, a summary report per run, per-request statistics, "
            "JSON and text output and an argparse command line with subcommands. "
            "It must be a single long file (at least 400 lines). You already have "
            "all the context you need: do not read anything else. Your only action "
            "is ONE call to write_file whose content argument is the complete file, "
            "from the first import to the main guard, with no placeholders.",
            "low", escribir),
        "razonar": caso(
            ["vllm/idiotsavant/vivo/control.py", "vllm/idiotsavant/vivo/memoria.py"],
            "Think very carefully, step by step, about how a request flows through "
            "Vivo (agregar, armar, propose, verificado, propuesto, quitar) together "
            "with the short memory: for every tensor indexed by request slot, work "
            "out when it is written and read, on which rank, inside or outside the "
            "CUDA graph, and find every case where the two ranks could diverge or "
            "where a slot could read stale data (preemption, reordering of the "
            "batch, padding rows, requests without draft). Then write a long, "
            "detailed report (at least 1,500 words) with these sections: 1. Request "
            "lifecycle, function by function; 2. Table of every per-slot tensor "
            "(writer, reader, rank, inside or outside the graph); 3. Each finding "
            "with the exact functions involved, a concrete scenario and a proposed "
            "fix as code; 4. Tests that would catch each finding. You have no tools: "
            "answer only with the report.",
            "high", None),
    }


# Casos extra largos (``vivo_engine memoria --extra``): pensar el diseno Y escribir
# codigo largo, con el esfuerzo y el muestreo del agente ``build`` de opencode del
# duenio (proveedor ``llm_saitama_primary`` de ~/.config/opencode/opencode.jsonc:
# reasoning_effort high, thinking_token_budget 8192, temperature 1.0, top_p 0.95,
# top_k 20, min_p 0.08, presence_penalty 0.5, repetition_penalty 1.05).
EXTRA_MAX = 16000   # pensamiento hasta 8192 (presupuesto) y codigo despues
EXTRA_MIN = 6000
EXTRA_TRAMO_MIN = 1500
BUILD = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.08,
         "presence_penalty": 0.5, "repetition_penalty": 1.05,
         "frequency_penalty": 0.0}
BUILD_ESFUERZO = "high"
BUILD_PRESUPUESTO = 8192


@functools.cache
def casos_extra() -> dict[str, tuple[dict, dict, str]]:
    """(cuerpo, muestreo, tramo del codigo) de los casos extra largos: el pedido
    obliga a pensar el diseno y despues a escribir varios archivos completos, en la
    respuesta (``extra_respuesta``) o con llamadas a write_file
    (``extra_herramienta``); salida de 6 a 16 mil tokens."""
    escribir = [h for h in HERRAMIENTAS_AGENTE
                if h["function"]["name"] == "write_file"]
    rutas = ["vllm/idiotsavant/vivo/memoria.py",
             "vllm/idiotsavant/vivo/opciones.py"]

    def caso(pedido, herramientas):
        msgs = [{"role": "system", "content": SISTEMA_AGENTE},
                {"role": "user", "content": "Read the files you need first."},
                *_leido(rutas), {"role": "user", "content": pedido}]
        cuerpo = {"messages": msgs,     # como lo manda opencode
                  "chat_template_kwargs": {"reasoning_effort": BUILD_ESFUERZO},
                  "thinking_token_budget": BUILD_PRESUPUESTO,
                  "max_tokens": EXTRA_MAX}
        if herramientas:
            cuerpo.update(tools=herramientas, tool_choice="auto")
        return cuerpo, BUILD

    plan = ("First think carefully about the design: data structures, invariants, "
            "edge cases and how the pieces fit (take your time). Then implement "
            "it. ")
    return {
        "extra_respuesta": (*caso(
            plan + "Write a complete standalone Python package `lista_lab` that "
            "reimplements the short memory you just read in pure NumPy, with a "
            "token-stream simulator and a benchmark CLI. Files: lista_lab/"
            "__init__.py, lista_lab/core.py, lista_lab/kernels_ref.py, lista_lab/"
            "sim.py, lista_lab/bench.py, lista_lab/cli.py, tests/test_core.py (at "
            "least 40 tests) and tests/test_sim.py. Do not call tools: answer with "
            "every file in full, each in its own fenced code block preceded by its "
            "path, with no placeholders.", None), "respuesta"),
        "extra_herramienta": (*caso(
            # una sola llamada: el turno termina en la primera llamada a una
            # herramienta (con una por archivo salian ~400 tokens de codigo)
            plan + "Then make exactly ONE write_file call that creates "
            "`lista_tools.py`, a single complete module (at least 1500 lines) "
            "with: three independent per-section lists with quota and eviction, "
            "logit boost with max over lists, statistics with JSON/text output, "
            "an argparse CLI with subcommands, and at least 30 unittest test "
            "cases at the end. No placeholders.", escribir),
            "herramienta"),
    }


CONVERSACION_SALIDA = 400


def _llamada(i: int, nombre: str, args: dict, resultado: str) -> list[dict]:
    ident = f"call_c{i}"
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": ident, "type": "function",
         "function": {"name": nombre, "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": ident, "content": resultado}]


@functools.cache
def conversacion() -> list[tuple[dict, dict]]:
    """Ocho vueltas de agente con salidas cortas (hasta ``CONVERSACION_SALIDA``
    tokens: una llamada a una herramienta o un cambio chico), como opencode: el
    prompt de cada vuelta lleva las anteriores. Lo previo de cada vuelta es fijo
    (llamadas y resultados armados aca, archivos en ``CONTEXTO_COMMIT``), asi dos
    fases mandan lo mismo; solo lo que responde el modelo en cada vuelta cambia."""
    leer = _leido
    tarea = ("In vllm/idiotsavant/vivo/memoria.py, `leer_orden` should reject a "
             "`vida` given as a string with a clear message. Make the smallest "
             "change. Use the tools; keep every answer short.")
    previo: list[list[dict]] = [
        [],
        leer(["vllm/idiotsavant/vivo/opciones.py"]),
        leer(["vllm/idiotsavant/vivo/memoria.py"]),
        _llamada(3, "edit_file", {
            "path": "vllm/idiotsavant/vivo/memoria.py",
            "old_string": "        if isinstance(x, bool) or not isinstance(x, int | "
                          "float) or not (",
            "new_string": "        if isinstance(x, str):\n            raise "
                          "ValueError(f\"vida {x!r}: va un numero, no texto\")\n"
                          "        if "
                          "isinstance(x, bool) or not isinstance(x, int | float) or "
                          "not ("}, "ok: 1 replacement"),
        _llamada(4, "bash", {"command": "python -m pytest -q "
                             "tests/idiotsavant/test_vivo_cpu.py -k memoria"},
                 "....F\nFAILED test_memoria_ordenes - AssertionError: assert "
                 "'vida' in str(e)\n1 failed, 4 passed in 3.12s"),
        [{"role": "user", "content": "The test expects the word 'vida' first in "
          "the message and the same wording as the other errors. Fix it."}],
        leer(["vllm/idiotsavant/vivo/rutas.py"]),
        [*_llamada(7, "edit_file", {
            "path": "vllm/idiotsavant/vivo/rutas.py",
            "old_string": "orden[\"vida\"] = cuerpo[\"vida\"]",
            "new_string": "orden[\"vida\"] = cuerpo[\"vida\"]  # validated later"},
            "ok: 1 replacement"),
         {"role": "user", "content": "Now summarize all the changes in three "
          "short bullet points and propose a one-line commit message."}],
    ]
    vueltas, msgs = [], [{"role": "system", "content": SISTEMA_AGENTE},
                         {"role": "user", "content": tarea}]
    for extra in previo:
        msgs = [*msgs, *extra]
        vueltas.append(({"messages": msgs, "tools": HERRAMIENTAS_AGENTE,
                         "tool_choice": "auto", "reasoning_effort": "low",
                         "max_tokens": CONVERSACION_SALIDA}, AGENTE))
    return vueltas


def leer_clave(ruta: pathlib.Path) -> str:
    for linea in ruta.read_text().splitlines():
        m = re.match(r"\s*VLLM_API_KEY=(.*)", linea)
        if m and m.group(1).strip():
            return m.group(1).strip().strip('"').strip("'")
    raise SystemExit(f"{ruta}: no tiene VLLM_API_KEY")


def metricas(url: str) -> dict[tuple[str, tuple], float]:
    """{(muestra, etiquetas ordenadas): valor} de /metrics (parser de prometheus)."""
    from prometheus_client.parser import text_string_to_metric_families

    texto = urllib.request.urlopen(url + "/metrics", timeout=20).read().decode()
    out = {}
    for fam in text_string_to_metric_families(texto):
        for s in fam.samples:
            out[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return out


def suma(m: dict, nombre: str, **filtro) -> float:
    return sum(v for (n, et), v in m.items() if n == nombre
               and all(dict(et).get(k) == w for k, w in filtro.items()))


def delta(antes: dict, despues: dict, nombre: str, **filtro) -> float:
    return suma(despues, nombre, **filtro) - suma(antes, nombre, **filtro)


def pedir(url: str, clave: str, cuerpo: dict, tope: float,
          cabeceras: dict | None = None) -> dict:
    """Chat en stream: contenido, razonamiento, llamadas, tokens y tiempos.
    ``cabeceras``: las de mas (p. ej. ``X-Request-Id``, que fija el grupo)."""
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=json.dumps(cuerpo).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {clave}", **(cabeceras or {})})
    t0 = time.perf_counter()
    primero = ultimo = None
    texto, razon, llamadas, uso, fin = [], [], {}, None, None
    with urllib.request.urlopen(req, timeout=tope) as r:
        for crudo in r:
            linea = crudo.decode().strip()
            if not linea.startswith("data:") or linea == "data: [DONE]":
                continue
            d = json.loads(linea[5:])
            if d.get("usage"):
                uso = d["usage"]
            for c in d.get("choices", []):
                dd = c.get("delta", {})
                hay = False
                if dd.get("content"):
                    texto.append(dd["content"])
                    hay = True
                rz = dd.get("reasoning_content") or dd.get("reasoning")
                if rz:
                    razon.append(rz)
                    hay = True
                for tc in dd.get("tool_calls") or []:
                    x = llamadas.setdefault(tc.get("index", 0),
                                            {"nombre": "", "args": ""})
                    f = tc.get("function") or {}
                    x["nombre"] += f.get("name") or ""
                    x["args"] += f.get("arguments") or ""
                    hay = True
                if hay:
                    ahora = time.perf_counter()
                    primero = primero or ahora
                    ultimo = ahora
                fin = c.get("finish_reason") or fin
    n = (uso or {}).get("completion_tokens", 0)
    tg = ((n - 1) / (ultimo - primero)
          if primero and ultimo and ultimo > primero and n > 1 else None)
    return {"contenido": "".join(texto), "razonamiento": "".join(razon),
            "llamadas": list(llamadas.values()), "tokens": n, "tg": tg,
            "prompt": (uso or {}).get("prompt_tokens", 0),
            "decode_s": (ultimo - primero) if primero and ultimo else 0.0,
            "ttft": (primero - t0) if primero else None, "fin": fin,
            "segundos": time.perf_counter() - t0}


def un_pedido(url: str, clave: str, caso: str, semilla: int,
              modelo: str = "q4", tope: float = 600,
              cabeceras: dict | None = None,
              cuerpo_caso: tuple[dict, dict] | None = None,
              presupuesto: int | None = None) -> tuple[dict, list[str]]:
    """``cuerpo_caso``: (cuerpo, muestreo) dado (las vueltas de ``conversacion``;
    sin los minimos de entrada y salida de los casos largos). ``presupuesto``:
    ``thinking_token_budget`` del pedido (lo unico que agrega; None: el cuerpo de
    siempre)."""
    extra = cuerpo_caso is None and caso.startswith("extra_")
    largo = cuerpo_caso is None and caso not in CASOS and not extra
    if cuerpo_caso is not None:
        base, muestreo = cuerpo_caso
    elif extra:
        base, muestreo, tramo_codigo = casos_extra()[caso]
    else:
        base, muestreo = casos_largos()[caso] if largo else CASOS[caso]
    cuerpo = {**base, **muestreo, "model": modelo, "stream": True,
              "stream_options": {"include_usage": True}, "seed": semilla}
    if presupuesto is not None:
        cuerpo["thinking_token_budget"] = int(presupuesto)
    antes = metricas(url)
    try:
        r = pedir(url, clave, cuerpo, tope, cabeceras)
    except Exception as e:  # noqa: BLE001 - la fila lo dice
        return ({"caso": caso, "mal": True, "error": f"{type(e).__name__}: {e}",
                 "tokens": 0, "tg": None, "pasos": 0, "aceptados": 0,
                 "tramos": {}, "presupuesto": cuerpo.get("thinking_token_budget")},
                ["error"])
    # Las estadisticas de los ultimos pasos llegan a /metrics un poco despues: se
    # espera (hasta 5 s) a que los tokens de vivo alcancen a los generados, asi no
    # se cuentan en el pedido siguiente.
    limite = time.time() + 5
    while True:
        time.sleep(0.25)
        despues = metricas(url)
        gen = delta(antes, despues, "vllm:generation_tokens_total")
        vivo = delta(antes, despues, f"{PREFIJO}tokens_total")
        if (gen > 0 and vivo >= gen) or time.time() > limite:
            break
    tramos = {}
    for t in TRAMOS:
        tramos[t] = {
            "tokens": delta(antes, despues, f"{PREFIJO}tokens_total", tramo=t),
            "pasos": delta(antes, despues, f"{PREFIJO}pasos_total", tramo=t),
            "aceptados": delta(antes, despues, f"{PREFIJO}aceptados_total",
                               tramo=t),
        }
    pasos = sum(x["pasos"] for x in tramos.values())
    acep = sum(x["aceptados"] for x in tramos.values())
    r.update(caso=caso, semilla=semilla, pasos=pasos, aceptados=acep, tramos=tramos,
             presupuesto=cuerpo.get("thinking_token_budget"),
             tpp=(1 + acep / pasos) if pasos else None,
             base_pasos=delta(antes, despues, "vllm:spec_decode_num_drafts_total"),
             base_acept=delta(antes, despues,
                              "vllm:spec_decode_num_accepted_tokens_total"))
    motivo = []
    # un caso largo puede llegar a max_tokens pensando todavia
    if extra:
        if r["tokens"] < EXTRA_MIN:
            motivo.append(f"salida de {r['tokens']} tokens (van >= {EXTRA_MIN})")
        for t in ("pensamiento", tramo_codigo):
            if tramos[t]["tokens"] < EXTRA_TRAMO_MIN:
                motivo.append(f"{t} con {tramos[t]['tokens']:.0f} tokens (van >= "
                              f"{EXTRA_TRAMO_MIN})")
    if not (r["contenido"] or r["llamadas"]
            or ((largo or extra) and r["razonamiento"])):
        motivo.append("sin respuesta")
    if caso == "razonamiento" and not (r["razonamiento"]
                                       and tramos["pensamiento"]["tokens"] > 0):
        motivo.append("sin pensamiento")
    if caso in ("herramienta", "archivo") and not (
            r["llamadas"] and tramos["herramienta"]["tokens"] > 0):
        motivo.append("sin llamada")
    if largo and r["prompt"] < ENTRADA_MIN:
        motivo.append(f"entrada de {r['prompt']} tokens (van >= {ENTRADA_MIN})")
    if largo and r["tokens"] < SALIDA_MIN:
        motivo.append(f"salida de {r['tokens']} tokens (van >= {SALIDA_MIN})")
    r["mal"] = bool(motivo)
    return r, motivo


def texto_pedido(r: dict, motivo: list[str], etiqueta: str) -> str:
    if "error" in r:
        return f"pedido       MAL {etiqueta} {r['caso']}: {r['error'][:200]}"
    muestra = (r["contenido"] or json.dumps(r["llamadas"], ensure_ascii=False))
    muestra = muestra.replace("\n", " ")[:100]
    tr = r["tramos"]
    return (f"pedido       {'MAL' if motivo else 'ok '} {etiqueta} {r['caso']}: "
            f"{r['tokens']} tok, tg {r['tg'] or 0:.1f} tok/s, tpp {r['tpp'] or 0:.2f}"
            f", tokens por tramo pens/resp/herr "
            + "/".join(f"{tr[t]['tokens']:.0f}" for t in TRAMOS)
            + f", razonamiento {len(r['razonamiento'])} car., fin {r['fin']}"
            + (f" [{', '.join(motivo)}]" if motivo else "") + f" | {muestra}")


def medias(rs: list[dict]) -> list[tuple[str, str]]:
    out = []
    for caso in dict.fromkeys(r["caso"] for r in rs):
        xs = [r for r in rs if r["caso"] == caso and r.get("tg")]
        if not xs:
            continue
        tg = sum(r["tg"] for r in xs) / len(xs)
        pasos = sum(r["pasos"] for r in xs)
        acep = sum(r["aceptados"] for r in xs)
        out.append((caso, f"{caso} {len(xs)} pedidos, tg media {tg:.1f} tok/s, tpp "
                    f"{(1 + acep / pasos) if pasos else 0:.3f} "
                    f"({sum(r['tokens'] for r in xs)} tokens, {pasos:.0f} pasos)"))
    return out


def por_tramo(rs: list[dict]) -> list[tuple[str, str]]:
    out = []
    for t in TRAMOS:
        pasos = sum(r["tramos"].get(t, {}).get("pasos", 0) for r in rs)
        acep = sum(r["tramos"].get(t, {}).get("aceptados", 0) for r in rs)
        tok = sum(r["tramos"].get(t, {}).get("tokens", 0) for r in rs)
        out.append((t, f"{pasos:.0f} pasos, {acep:.0f} aceptados, "
                    f"{(acep / pasos) if pasos else 0:.3f} aceptados por paso, "
                    f"{tok:.0f} tokens"))
    return out


def texto_tramo(antes: dict, despues: dict, segundos: float) -> str:
    """Lo que paso entre dos lecturas de /metrics: pedidos terminados, tokens, tok/s
    y aceptados por paso por tramo y por grupo (de las metricas del servidor)."""
    ped = delta(antes, despues, "vllm:request_success_total")
    gen = delta(antes, despues, "vllm:generation_tokens_total")

    def app(**f) -> str:
        p = delta(antes, despues, f"{PREFIJO}pasos_total", **f)
        a = delta(antes, despues, f"{PREFIJO}aceptados_total", **f)
        return f"{a / p:.2f} ({p:.0f} pasos)" if p else "- (0 pasos)"

    tramos = ", ".join(f"{t} {app(tramo=t)}" for t in TRAMOS)
    grupos = ", ".join(f"{g} {app(grupo=g)}" for g in ("vivo", "control"))
    # la comparacion que vale: vivo contra control dentro de cada tramo
    cruce = "; ".join(f"{t} vivo {app(tramo=t, grupo='vivo')} control "
                      f"{app(tramo=t, grupo='control')}" for t in TRAMOS)
    return (f"{ped:.0f} pedidos terminados, {gen:.0f} tokens, "
            f"{gen / segundos if segundos else 0:.1f} tok/s; aceptados por paso: "
            f"{tramos}; {grupos}; por tramo y grupo: {cruce}")


def texto_posiciones(antes: dict, despues: dict, **filtro) -> str:
    """Aceptacion por posicion (aceptados en j / pasos) entre dos lecturas;
    ``filtro``: etiquetas (``tramo``, ``grupo``) de las dos cuentas."""
    pasos = delta(antes, despues, f"{PREFIJO}pasos_total", **filtro)
    pos = sorted({int(dict(et)["posicion"]) for (n, et) in despues
                  if n == f"{PREFIJO}aceptados_pos_total"})
    vals = [delta(antes, despues, f"{PREFIJO}aceptados_pos_total",
                  posicion=str(j), **filtro) for j in pos]
    return (f"{len(pos)} posiciones, {pasos:.0f} pasos: "
            + " / ".join(f"{v / pasos:.2f}" if pasos else "-" for v in vals))


def texto_captura(antes: dict, despues: dict) -> str:
    f = delta(antes, despues, f"{PREFIJO}captura_filas_total")
    b = delta(antes, despues, f"{PREFIJO}captura_bytes_total")
    p = delta(antes, despues, f"{PREFIJO}pasos_total")
    d = {m: delta(antes, despues, f"{PREFIJO}captura_descartes_total", motivo=m)
         for m in MOTIVOS}
    cola = suma(despues, f"{PREFIJO}captura_cola")
    desc = ", ".join(f"{m} {v:.0f}" for m, v in d.items() if v) or "ninguno"
    return (f"filas {f:.0f} de {p:.0f} pasos, {b / 1e6:.1f} MB"
            + (f" ({b / f:.0f} bytes por fila)" if f else "")
            + f", cola {cola:.0f}, descartes {desc}")


def revisar_intervalo(antes: dict, despues: dict,
                      rs: list[dict] | None = None) -> tuple[list[str], bool]:
    """Las mismas sumas que ``revisar_metricas`` pero solo del intervalo (despues
    menos antes), con la diferencia vivo - vLLM; y los pedidos cuyo propio delta
    no cierra (pasos o aceptados de vivo contra spec_decode)."""
    filas, bien = [], True
    pares = (("aceptados", "vllm:spec_decode_num_accepted_tokens"),
             ("propuestos", "vllm:spec_decode_num_draft_tokens"),
             ("pasos", "vllm:spec_decode_num_drafts"))
    for vivo, base in pares:
        a = delta(antes, despues, f"{PREFIJO}{vivo}_total")
        b = delta(antes, despues, f"{base}_total")
        bien &= a == b
        filas.append(f"suma {vivo} {'ok ' if a == b else 'MAL'} vivo {a:.0f} contra "
                     f"{base} {b:.0f} (diferencia {a - b:+.0f})")
    pos = sorted({int(dict(et)["position"]) for (n, et) in despues
                  if n == "vllm:spec_decode_num_accepted_tokens_per_pos_total"})
    for j in pos:
        a = delta(antes, despues, f"{PREFIJO}aceptados_pos_total", posicion=str(j))
        b = delta(antes, despues, "vllm:spec_decode_num_accepted_tokens_per_pos_total",
                  position=str(j))
        bien &= a == b
        filas.append(f"suma aceptados_pos {j} {'ok ' if a == b else 'MAL'} vivo "
                     f"{a:.0f} contra per_pos {b:.0f} (diferencia {a - b:+.0f})")
    a = delta(antes, despues, f"{PREFIJO}tokens_total")
    b = delta(antes, despues, "vllm:generation_tokens_total")
    filas.append(f"tokens emitidos vivo {a:.0f} contra generation_tokens {b:.0f} "
                 f"(diferencia {a - b:+.0f})")
    if rs is not None:
        raros = [r for r in rs if "error" not in r
                 and (r["pasos"] != r["base_pasos"] or r["aceptados"] != r["base_acept"])]
        filas.append(f"pedidos que no cierran {len(raros)} de {len(rs)}: " + "; ".join(
            f"{r['caso']} s{r['semilla']} fin {r.get('fin')} pasos "
            f"{r['pasos'] - r['base_pasos']:+.0f} acept "
            f"{r['aceptados'] - r['base_acept']:+.0f}" for r in raros[:12]))
    return filas, bien


def revisar_metricas(m: dict) -> tuple[list[str], bool]:
    filas, bien = [], True
    faltan = [f for f in FAMILIAS
              if not any(n.startswith(PREFIJO + f)
                         and n.removeprefix(PREFIJO + f) in ("", "_total")
                         for n, _ in m)]
    ok = not faltan
    bien &= ok
    filas.append(f"familias {'ok ' if ok else 'MAL'} {len(FAMILIAS) - len(faltan)} "
                 f"de {len(FAMILIAS)} vllm:q4_vivo_*"
                 + (f"; faltan {faltan}" if faltan else ""))
    info = [dict(et) for (n, et), v in m.items() if n == PREFIJO + "info" and v == 1]
    ok = len(info) == 1 and info[0].get("codigo") not in (None, "", "desconocido")
    bien &= ok
    filas.append(f"info {'ok ' if ok else 'MAL'} {info}")
    pares = (("aceptados", "vllm:spec_decode_num_accepted_tokens"),
             ("propuestos", "vllm:spec_decode_num_draft_tokens"),
             ("pasos", "vllm:spec_decode_num_drafts"))
    for vivo, base in pares:
        a = suma(m, f"{PREFIJO}{vivo}_total")
        b = suma(m, f"{base}_total")
        ok = a == b
        bien &= ok
        filas.append(f"suma {vivo} {'ok ' if ok else 'MAL'} vivo {a:.0f} (tramo x "
                     f"grupo) contra {base} {b:.0f}")
    # las posiciones que publica el servidor (P = num_speculative_tokens)
    pos_spec = {int(dict(et)["position"]) for (n, et) in m
                if n == "vllm:spec_decode_num_accepted_tokens_per_pos_total"}
    pos_vivo = {int(dict(et)["posicion"]) for (n, et) in m
                if n == f"{PREFIJO}aceptados_pos_total"}
    ok = pos_spec == pos_vivo
    bien &= ok
    filas.append(f"posiciones {'ok ' if ok else 'MAL'} vivo {len(pos_vivo)} contra "
                 f"spec_decode {len(pos_spec)}")
    for j in sorted(pos_spec | pos_vivo):
        a = suma(m, f"{PREFIJO}aceptados_pos_total", posicion=str(j))
        b = suma(m, "vllm:spec_decode_num_accepted_tokens_per_pos_total",
                 position=str(j))
        ok = a == b
        bien &= ok
        filas.append(f"suma aceptados_pos {j} {'ok ' if ok else 'MAL'} vivo {a:.0f} "
                     f"contra per_pos {b:.0f}")
    reparto = {t: {g: suma(m, f"{PREFIJO}aceptados_total", tramo=t, grupo=g)
                   for g in ("vivo", "control")} for t in TRAMOS}
    tokens = {t: suma(m, f"{PREFIJO}tokens_total", tramo=t) for t in TRAMOS}
    filas.append(f"reparto aceptados {json.dumps(reparto)} tokens "
                 f"{json.dumps(tokens)}")
    gen = suma(m, "vllm:generation_tokens_total")
    filas.append(f"tokens emitidos vivo {sum(tokens.values()):.0f} contra "
                 f"generation_tokens {gen:.0f}")
    no_cero = sorted({n.removeprefix(PREFIJO).removesuffix("_total")
                      for (n, _), v in m.items()
                      if n.startswith(PREFIJO) and not n.endswith("_created") and v})
    filas.append(f"familias con algun valor distinto de cero: {len(no_cero)} "
                 f"{no_cero}")
    return filas, bien
