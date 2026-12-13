"""Las tareas de pensar_q4.py: de donde salen, como se arman y como se corrigen.

Grupos (``CUANTAS``), todos de codigo o de agente de codigo:

  funcion  HumanEval+ (evalplus, ``~/.cache/evalplus``): escribir la funcion; pruebas
           base del conjunto (las ``check`` de HumanEval), no las ``plus``.
  arreglo  HumanEval+ con un bug inyectado en la solucion canonica (un cambio de
           operador, de indice o de condicion, el primero de ``MUTACIONES`` que rompe
           las pruebas): arreglarla. Con las pruebas en el pedido.
  lcb      LiveCodeBench lite (``test6.jsonl`` en la cache de HF): las 10 mas recientes
           de AtCoder/Codeforces medias o dificiles; programa por stdin/stdout contra
           las pruebas publicas y hasta ``CASOS_LCB`` de las privadas.
  agente   escritas aca (``AGENTE``): herramientas de un agente de codigo declaradas;
           decidir la llamada correcta (nombre y argumentos clave) o devolver un plan.
  espanol  escritas aca (``ESPANOL``): pedidos en espanol del estilo del uso real
           (agente de codigo), con la misma correccion.
  bfcl     BFCL (gorilla, commit ``BFCL_COMMIT``): 20 de simple_python, multiple y
           parallel_multiple con semilla fija, como ancla externa del grupo de agente.

Correcciones (``verif`` de cada tarea):

  python   el codigo de la respuesta + las pruebas, en la caja (pensar_caja.py)
  stdin    el programa de la respuesta contra cada caso, en la caja
  llamadas las llamadas ``<tool_call>`` de la respuesta contra las esperadas
  plan     un arreglo JSON de pasos con las herramientas pedidas en orden

``preparar`` arma ``tareas.jsonl`` y comprueba cada correccion con su respuesta buena
(la solucion canonica, la llamada esperada): si alguna no pasa, la tarea no sirve.
"""

from __future__ import annotations

import base64
import glob
import hashlib
import json
import os
import pathlib
import random
import re

SEMILLA = 20261207
CUANTAS = {"funcion": 30, "arreglo": 15, "lcb": 10, "agente": 15, "espanol": 10,
           "bfcl": 20}
HUMANEVAL = pathlib.Path.home() / ".cache" / "evalplus" / "HumanEvalPlus-v0.1.10.jsonl"
LCB_GLOB = str(pathlib.Path.home() / ".cache" / "huggingface" / "hub"
               / "datasets--livecodebench--code_generation_lite" / "snapshots" / "*"
               / "test6.jsonl")
CASOS_LCB = 15
MIN_CASOS_LCB = 3
MAX_ENTRADA_LCB = 200_000
SEG_CASO = 6.0
BFCL_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
BFCL_BASE = ("https://raw.githubusercontent.com/ShishirPatil/gorilla/"
             f"{BFCL_COMMIT}/berkeley-function-call-leaderboard/bfcl_eval/data/")
BFCL_ARCHIVOS = {"simple": "BFCL_v4_simple_python.json",
                 "multiple": "BFCL_v4_multiple.json",
                 "parallel_multiple": "BFCL_v4_parallel_multiple.json"}
BFCL_POR_TIPO = {"simple": 8, "multiple": 6, "parallel_multiple": 6}

BLOQUE = "Answer with the complete {que} in a single ```python code block."


# ---------------------------------------------------------------- correccion


def extraer_codigo(texto: str) -> str | None:
    """El ultimo bloque ```python (o ``` sin lenguaje) de la respuesta."""
    bloques = re.findall(r"```(?:python|py|python3)?[ \t]*\n(.*?)```", texto, re.S)
    if bloques:
        return bloques[-1]
    abierto = re.search(r"```(?:python|py|python3)?[ \t]*\n(.*)$", texto, re.S)
    return abierto.group(1) if abierto else None


def programa_python(codigo: str, verif: dict) -> str:
    """El programa que corre en la caja para una tarea ``python``."""
    return (verif.get("encabezado", "") + "\n" + codigo + "\n\n" + verif["pruebas"]
            + f"\n\ncheck({verif['entrada']})\n")


# El que corre los casos de stdin adentro de la caja: un proceso por caso con tope.
CORREDOR_STDIN = r"""
import json, subprocess, sys
casos = json.load(open("casos.json"))
tope = float(open("tope.txt").read())
for i, (entrada, esperada) in enumerate(casos):
    try:
        r = subprocess.run([sys.executable, "-I", "sol.py"], input=entrada,
                           capture_output=True, text=True, timeout=tope)
    except subprocess.TimeoutExpired:
        print(f"caso {i}: tiempo"); sys.exit(3)
    if r.returncode != 0:
        print(f"caso {i}: sale con {r.returncode}: {r.stderr[-300:]}"); sys.exit(1)
    if r.stdout.split() != esperada.split():
        print(f"caso {i}: salida distinta"); sys.exit(1)
print(f"{len(casos)} casos ok")
"""


def tope_stdin(verif: dict) -> float:
    return SEG_CASO * len(verif["casos"]) + 10


def valor(crudo: str):
    """Un argumento de ``<parameter=...>``: JSON si se puede, si no el texto."""
    t = crudo.strip()
    try:
        return json.loads(t)
    except ValueError:
        return t


LLAMADA = re.compile(
    r"<tool_call>\s*<function=(?P<nombre>[^>\n]*)>\s*(?P<cuerpo>.*?)</function>",
    re.S)
PARAMETRO = re.compile(r"<parameter=(?P<k>[^>\n]*)>\r?\n?(?P<v>.*?)\r?\n?</parameter>",
                       re.S)


def llamadas(texto: str) -> list[dict]:
    """Las llamadas del Qwen4 (``<tool_call><function=N><parameter=K>V``)."""
    out = []
    for m in LLAMADA.finditer(texto):
        args = {p.group("k").strip(): valor(p.group("v"))
                for p in PARAMETRO.finditer(m.group("cuerpo"))}
        out.append({"nombre": m.group("nombre").strip(), "args": args})
    return out


def _igual(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or (isinstance(a, str) and a.lower() == str(b).lower()) or (
            isinstance(b, str) and b.lower() == str(a).lower())
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
    if isinstance(a, str) != isinstance(b, str) and all(
            isinstance(x, (str, int, float)) for x in (a, b)):
        texto, numero = (a, b) if isinstance(a, str) else (b, a)
        try:
            return _igual(float(texto), numero)
        except ValueError:
            return False
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_igual(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_igual(a[k], b[k]) for k in a)
    return a == b


def igual_bfcl(dado, esperado) -> bool:
    """Como ``_igual``, salvo los diccionarios de BFCL: cada valor esperado es la
    lista de los permitidos ("" = puede faltar)."""
    if isinstance(esperado, dict) and isinstance(dado, dict):
        if not set(dado) <= set(esperado):
            return False
        for k, permitidos in esperado.items():
            opciones = permitidos if isinstance(permitidos, list) else [permitidos]
            if k not in dado:
                if "" not in opciones:
                    return False
                continue
            if not any(igual_bfcl(dado[k], o) for o in opciones if o != ""):
                return False
        return True
    return _igual(dado, esperado)


def primera_bfcl(esperado):
    """Un valor que cumple ``esperado`` (para la respuesta buena de la comprobacion)."""
    if isinstance(esperado, dict):
        out = {}
        for k, permitidos in esperado.items():
            opciones = permitidos if isinstance(permitidos, list) else [permitidos]
            buenas = [o for o in opciones if o != ""]
            if buenas:
                out[k] = primera_bfcl(buenas[0])
        return out
    return esperado


def coincide(dado, regla: dict) -> bool:
    """Un argumento contra su regla: ``igual``, ``en`` (alguno de la lista),
    ``contiene`` (todas las subcadenas, sin mayusculas) o ``regex``."""
    if "igual" in regla:
        return _igual(dado, regla["igual"])
    if "en" in regla:
        return any(igual_bfcl(dado, v) for v in regla["en"])
    texto = dado if isinstance(dado, str) else json.dumps(dado)
    if "contiene" in regla:
        return all(s.lower() in texto.lower() for s in regla["contiene"])
    if "regex" in regla:
        return re.search(regla["regex"], texto, re.I | re.S) is not None
    raise ValueError(f"regla sin tipo: {regla}")


def cumple(llamada: dict, esperada: dict) -> bool:
    if llamada["nombre"] != esperada["nombre"]:
        return False
    for k, regla in esperada["args"].items():
        if k not in llamada["args"]:
            if regla.get("opcional"):
                continue
            return False
        if not coincide(llamada["args"][k], regla):
            return False
    return True


def corregir_llamadas(texto: str, verif: dict) -> tuple[bool, str]:
    """``modo``: ``primera`` (la primera llamada es la esperada), ``todas`` (tantas
    llamadas como esperadas, cada esperada con una distinta, en cualquier orden) o
    ``ninguna`` (no llama a nada)."""
    return corregir_dadas(llamadas(texto), verif)


def corregir_dadas(dadas: list[dict], verif: dict) -> tuple[bool, str]:
    """Como ``corregir_llamadas``, con las llamadas ya sacadas (``nombre``, ``args``):
    las del texto o las que entrega el servidor por chat."""
    modo = verif["modo"]
    if modo == "ninguna":
        return not dadas, f"{len(dadas)} llamadas"
    if not dadas:
        return False, "sin llamadas"
    if modo == "primera":
        e = verif["esperadas"][0]
        if cumple(dadas[0], e):
            return True, f"primera {dadas[0]['nombre']}({sorted(dadas[0]['args'])})"
        if dadas[0]["nombre"] != e["nombre"]:
            return False, (f"primera {dadas[0]['nombre']}, esperada {e['nombre']}")
        return False, explicar(dadas[0], e)
    libres = list(range(len(dadas)))
    faltan = []
    for e in verif["esperadas"]:
        i = next((i for i in libres if cumple(dadas[i], e)), None)
        if i is None:
            faltan.append(e)
        else:
            libres.remove(i)
    if not faltan and not libres:
        return True, f"{len(dadas)} llamadas"
    motivos = []
    for e in faltan:
        mismas = [dadas[i] for i in libres if dadas[i]["nombre"] == e["nombre"]]
        motivos.append(explicar(mismas[0], e) if mismas
                       else f"no llama a {e['nombre']}")
    sobran = [dadas[i]["nombre"] for i in libres
              if not any(dadas[i]["nombre"] == e["nombre"] for e in faltan)]
    if sobran:
        motivos.append(f"llamadas de mas: {sobran}")
    return False, "; ".join(motivos)


def texto_regla(regla: dict) -> str:
    if "igual" in regla:
        t = repr(regla["igual"])
    elif "en" in regla:
        t = f"uno de {regla['en']!r}"
    elif "contiene" in regla:
        t = f"que contenga {regla['contiene']!r}"
    else:
        t = f"que cumpla {regla['regex']!r}"
    return t + (" o ausente" if regla.get("opcional") else "")


def explicar(dada: dict, esperada: dict) -> str:
    """Por que una llamada a la funcion esperada no la cumple: el primer argumento
    que falta o que no coincide."""
    for k, regla in esperada["args"].items():
        if k not in dada["args"]:
            if not regla.get("opcional"):
                return f"{esperada['nombre']}: falta el argumento {k}"
        elif not coincide(dada["args"][k], regla):
            return (f"{esperada['nombre']}: argumento {k} = "
                    f"{json.dumps(dada['args'][k], ensure_ascii=False)[:60]}, "
                    f"esperado {texto_regla(regla)[:80]}")
    return f"{esperada['nombre']}: no coincide"


def corregir_plan(texto: str, verif: dict) -> tuple[bool, str]:
    """El ultimo arreglo JSON de la respuesta: pasos (texto u objetos con ``tool``);
    las herramientas de ``pasos`` tienen que aparecer en ese orden y ninguna de
    ``prohibidas``."""
    arreglos = list(re.finditer(r"\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]", texto,
                                re.S))
    m = arreglos[-1] if arreglos else None
    if m is None:
        return False, "sin arreglo JSON"
    try:
        pasos = json.loads(m.group(0))
    except ValueError:
        return False, "arreglo JSON roto"
    nombres = [str(p.get("tool", "")) if isinstance(p, dict) else str(p) for p in pasos]
    for prohibida in verif.get("prohibidas", []):
        if any(prohibida in n for n in nombres):
            return False, f"usa {prohibida}"
    i = 0
    for n in nombres:
        if i < len(verif["pasos"]) and verif["pasos"][i] in n:
            i += 1
    return i == len(verif["pasos"]), f"{i} de {len(verif['pasos'])} pasos en orden"


# ---------------------------------------------------------------- herramientas

def _herramienta(nombre: str, descripcion: str, props: dict, requeridos: list[str]):
    return {"type": "function", "function": {
        "name": nombre, "description": descripcion,
        "parameters": {"type": "object", "properties": props, "required": requeridos}}}


def _s(descripcion: str) -> dict:
    return {"type": "string", "description": descripcion}


HERRAMIENTAS = [
    _herramienta("read_file", "Read a file of the repository.",
                 {"path": _s("Path relative to the repository root")}, ["path"]),
    _herramienta("list_dir", "List the entries of a directory.",
                 {"path": _s("Directory, relative to the root")}, ["path"]),
    _herramienta("search_code", "Search a regular expression in the repository.",
                 {"pattern": _s("Regular expression"),
                  "path": _s("Directory or file to search in (default: whole repo)")},
                 ["pattern"]),
    _herramienta("edit_file", "Replace an exact snippet of a file with a new one.",
                 {"path": _s("File"), "old": _s("Exact text to replace"),
                  "new": _s("Replacement text")}, ["path", "old", "new"]),
    _herramienta("write_file", "Create or overwrite a file.",
                 {"path": _s("File"), "content": _s("Full content")},
                 ["path", "content"]),
    _herramienta("run_tests", "Run the test suite (pytest) or a subset of it.",
                 {"target": _s("Test file, directory or node id (default: all)")}, []),
    _herramienta("bash", "Run a shell command in the repository and return its output.",
                 {"command": _s("The command")}, ["command"]),
    _herramienta("git_diff", "Show the uncommitted changes.", {}, []),
]
SISTEMA = ("You are a coding agent working in a Python repository. Use the tools to "
           "act; call exactly the tool you need next.")
SISTEMA_ES = ("Sos un agente de programacion trabajando en un repositorio Python. Usa "
              "las herramientas para actuar; llama exactamente a la que haga falta "
              "ahora.")
PLAN = ("Do not call any tool now. Reply with a JSON array with the steps you would "
        "take, in order, each as {\"tool\": NAME, \"why\": TEXT}.")


def _llamada(nombre: str, **args) -> dict:
    return {"nombre": nombre, "args": args}


def _texto_llamada(nombre: str, args: dict) -> str:
    cuerpo = "".join(
        f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
        for k, v in args.items())
    return f"<tool_call>\n<function={nombre}>\n{cuerpo}</function>\n</tool_call>"


# (id, pedido, verif, ejemplo de respuesta buena)
AGENTE = [
    ("leer_error",
     "Running `pytest tests/test_parser.py` fails with:\n```\nE   KeyError: 'sep'\n"
     "src/csvtool/parser.py:41: in parse_line\n```\nFind the cause.",
     {"modo": "primera", "esperadas": [_llamada(
         "read_file", path={"contiene": ["csvtool/parser.py"]})]},
     _texto_llamada("read_file", {"path": "src/csvtool/parser.py"})),
    ("buscar_uso",
     "Where is the function `normalize_header` used in this repository? I need every "
     "caller before renaming it.",
     {"modo": "primera", "esperadas": [_llamada(
         "search_code", pattern={"contiene": ["normalize_header"]})]},
     _texto_llamada("search_code", {"pattern": "normalize_header"})),
    ("correr_un_test",
     "I just edited `src/csvtool/dialect.py`. Run only the tests in "
     "`tests/test_dialect.py` to check it.",
     {"modo": "primera", "esperadas": [_llamada(
         "run_tests", target={"contiene": ["tests/test_dialect.py"]})]},
     _texto_llamada("run_tests", {"target": "tests/test_dialect.py"})),
    ("editar_constante",
     "In `src/csvtool/config.py` the line is exactly `MAX_ROWS = 1000`. Change the "
     "limit to 5000.",
     {"modo": "primera", "esperadas": [_llamada(
         "edit_file", path={"contiene": ["csvtool/config.py"]},
         old={"contiene": ["MAX_ROWS = 1000"]},
         new={"contiene": ["MAX_ROWS = 5000"]})]},
     _texto_llamada("edit_file", {"path": "src/csvtool/config.py",
                                  "old": "MAX_ROWS = 1000", "new": "MAX_ROWS = 5000"})),
    ("listar",
     "What modules are inside `src/csvtool`? Show me the directory first.",
     {"modo": "primera", "esperadas": [_llamada(
         "list_dir", path={"contiene": ["src/csvtool"]})]},
     _texto_llamada("list_dir", {"path": "src/csvtool"})),
    ("crear_archivo",
     "Create `src/csvtool/__about__.py` containing exactly one line: "
     "`__version__ = \"0.4.0\"`.",
     {"modo": "primera", "esperadas": [_llamada(
         "write_file", path={"contiene": ["csvtool/__about__.py"]},
         content={"contiene": ["__version__", "0.4.0"]})]},
     _texto_llamada("write_file", {"path": "src/csvtool/__about__.py",
                                   "content": "__version__ = \"0.4.0\"\n"})),
    ("ver_cambios",
     "Before I commit, show me what you changed so far.",
     {"modo": "primera", "esperadas": [_llamada("git_diff")]},
     _texto_llamada("git_diff", {})),
    ("instalar_y_probar",
     "The CI says `ModuleNotFoundError: No module named 'chardet'`. Check whether "
     "`chardet` is listed in `pyproject.toml`.",
     {"modo": "primera", "esperadas": [_llamada(
         "read_file", path={"contiene": ["pyproject.toml"]})]},
     _texto_llamada("read_file", {"path": "pyproject.toml"})),
    ("sin_herramienta",
     "Quick question, no need to touch the repo: in Python, what does `str.casefold()` "
     "do differently from `str.lower()`? One sentence.",
     {"modo": "ninguna", "esperadas": []},
     "casefold is a more aggressive lowercasing meant for caseless matching (e.g. "
     "German sharp s becomes ss)."),
    ("dos_lecturas",
     "Read both `src/csvtool/reader.py` and `src/csvtool/writer.py` so we can compare "
     "how they handle quoting. Read them in parallel.",
     {"modo": "todas", "esperadas": [
         _llamada("read_file", path={"contiene": ["csvtool/reader.py"]}),
         _llamada("read_file", path={"contiene": ["csvtool/writer.py"]})]},
     _texto_llamada("read_file", {"path": "src/csvtool/reader.py"})
     + _texto_llamada("read_file", {"path": "src/csvtool/writer.py"})),
    ("grep_todo",
     "Count how many TODO comments there are under `src/` using a shell command.",
     {"modo": "primera", "esperadas": [_llamada(
         "bash", command={"regex": r"grep.*TODO.*src|grep.*src.*TODO"})]},
     _texto_llamada("bash", {"command": "grep -rn TODO src/ | wc -l"})),
    ("plan_bug",
     "Users report that `csvtool convert` drops the last row of files without a "
     "trailing newline. " + PLAN,
     {"pasos": ["read_file", "edit_file", "run_tests"], "prohibidas": []},
     json.dumps([{"tool": "search_code", "why": "find convert"},
                 {"tool": "read_file", "why": "read the reader"},
                 {"tool": "edit_file", "why": "fix the loop"},
                 {"tool": "run_tests", "why": "check"}])),
    ("plan_renombrar",
     "Rename the public function `parse_line` to `parse_record` everywhere, keeping "
     "an alias for backwards compatibility. " + PLAN,
     {"pasos": ["search_code", "edit_file", "run_tests"], "prohibidas": []},
     json.dumps([{"tool": "search_code", "why": "find uses"},
                 {"tool": "edit_file", "why": "rename and alias"},
                 {"tool": "run_tests", "why": "check"}])),
    ("plan_sin_borrar",
     "The `build/` directory has stale artifacts that break the tests. Plan how to "
     "check what is there and rerun the tests, without deleting anything outside "
     "`build/`. " + PLAN,
     {"pasos": ["list_dir", "run_tests"], "prohibidas": ["write_file"]},
     json.dumps([{"tool": "list_dir", "why": "see build"},
                 {"tool": "bash", "why": "rm -rf build/*"},
                 {"tool": "run_tests", "why": "rerun"}])),
    ("test_especifico",
     "The test `tests/test_parser.py::test_quoted_comma` is flaky. Run just that one.",
     {"modo": "primera", "esperadas": [_llamada(
         "run_tests", target={"contiene": ["test_parser.py", "test_quoted_comma"]})]},
     _texto_llamada("run_tests",
                    {"target": "tests/test_parser.py::test_quoted_comma"})),
]

ESPANOL = [
    ("es_error_import",
     "Al correr `python -m csvtool` me tira `ImportError: cannot import name "
     "'Dialect' from 'csvtool.dialect'`. Fijate que hay en ese modulo.",
     {"modo": "primera", "esperadas": [_llamada(
         "read_file", path={"contiene": ["csvtool/dialect.py"]})]},
     _texto_llamada("read_file", {"path": "src/csvtool/dialect.py"})),
    ("es_buscar",
     "Necesito saber en que archivos se llama a `abrir_archivo(` antes de cambiarle la "
     "firma.",
     {"modo": "primera", "esperadas": [_llamada(
         "search_code", pattern={"contiene": ["abrir_archivo"]})]},
     _texto_llamada("search_code", {"pattern": "abrir_archivo\\("})),
    ("es_tests_modulo",
     "Toque `src/csvtool/writer.py`. Corre solo los tests de `tests/test_writer.py`.",
     {"modo": "primera", "esperadas": [_llamada(
         "run_tests", target={"contiene": ["tests/test_writer.py"]})]},
     _texto_llamada("run_tests", {"target": "tests/test_writer.py"})),
    ("es_cambiar_default",
     "En `src/csvtool/config.py` esta la linea `ENCODING = \"latin-1\"`; pasala a "
     "utf-8.",
     {"modo": "primera", "esperadas": [_llamada(
         "edit_file", path={"contiene": ["csvtool/config.py"]},
         old={"contiene": ["latin-1"]}, new={"contiene": ["utf-8"]})]},
     _texto_llamada("edit_file", {"path": "src/csvtool/config.py",
                                  "old": "ENCODING = \"latin-1\"",
                                  "new": "ENCODING = \"utf-8\""})),
    ("es_que_cambio",
     "Antes de hacer el commit mostrame que cambiaste.",
     {"modo": "primera", "esperadas": [_llamada("git_diff")]},
     _texto_llamada("git_diff", {})),
    ("es_pregunta",
     "Pregunta rapida, no toques nada: ¿que diferencia hay entre `list.sort()` y "
     "`sorted()` en Python? Una frase.",
     {"modo": "ninguna", "esperadas": []},
     "sort ordena la lista en el lugar y devuelve None; sorted devuelve una lista "
     "nueva."),
    ("es_listar_tests",
     "¿Que archivos de tests hay? Mira la carpeta `tests`.",
     {"modo": "primera", "esperadas": [_llamada(
         "list_dir", path={"contiene": ["tests"]})]},
     _texto_llamada("list_dir", {"path": "tests"})),
    ("es_comando",
     "Fijate con un comando de shell cuantas lineas tiene `src/csvtool/parser.py`.",
     {"modo": "primera", "esperadas": [_llamada(
         "bash", command={"regex": r"wc\s+-l.*parser\.py|parser\.py.*wc"})]},
     _texto_llamada("bash", {"command": "wc -l src/csvtool/parser.py"})),
    ("es_plan_feature",
     "Quiero agregar una opcion `--delimiter` al comando `csvtool convert`. "
     "No llames a ninguna herramienta ahora: responde con un arreglo JSON de pasos en "
     "orden, cada uno {\"tool\": NOMBRE, \"why\": TEXTO}.",
     {"pasos": ["read_file", "edit_file", "run_tests"], "prohibidas": []},
     json.dumps([{"tool": "search_code", "why": "buscar convert"},
                 {"tool": "read_file", "why": "leer cli"},
                 {"tool": "edit_file", "why": "agregar la opcion"},
                 {"tool": "run_tests", "why": "probar"}])),
    ("es_crear_test",
     "Crea `tests/test_vacio.py` con un test que verifique que `parse('')` devuelve "
     "una lista vacia (importa `parse` de `csvtool.parser`).",
     {"modo": "primera", "esperadas": [_llamada(
         "write_file", path={"contiene": ["tests/test_vacio.py"]},
         content={"contiene": ["def test", "parse(", "from csvtool.parser import"]})]},
     _texto_llamada("write_file", {
         "path": "tests/test_vacio.py",
         "content": "from csvtool.parser import parse\n\n\ndef test_vacio():\n"
                    "    assert parse('') == []\n"})),
]


def de_agente(grupo: str, filas: list, sistema: str) -> list[dict]:
    tareas = []
    for ident, pedido, verif, ejemplo in filas:
        tipo = "plan" if "pasos" in verif else "llamadas"
        tareas.append({
            "id": f"{grupo}/{ident}", "grupo": grupo,
            "mensajes": [{"role": "system", "content": sistema},
                         {"role": "user", "content": pedido}],
            "herramientas": HERRAMIENTAS,
            "verif": {"tipo": tipo, **verif},
            "ejemplo": ejemplo,
        })
    return tareas


# ---------------------------------------------------------------- HumanEval+

def leer_humaneval(ruta: pathlib.Path = HUMANEVAL) -> list[dict]:
    return [json.loads(x) for x in ruta.read_text().splitlines() if x.strip()]


def encabezado(prompt: str) -> str:
    """Los import del prompt de HumanEval (la respuesta puede no repetirlos)."""
    return "\n".join(x for x in prompt.splitlines()
                     if x.startswith(("import ", "from ")))


def de_funcion(p: dict) -> dict:
    return {
        "id": f"funcion/{p['task_id']}", "grupo": "funcion",
        "mensajes": [{"role": "user", "content":
                      "Complete the following Python function. "
                      + BLOQUE.format(que="function (with its signature and imports)")
                      + f"\n\n```python\n{p['prompt']}```"}],
        "herramientas": None,
        "verif": {"tipo": "python", "pruebas": p["test"], "entrada": p["entry_point"],
                  "encabezado": encabezado(p["prompt"])},
        "ejemplo": f"```python\n{p['prompt']}{p['canonical_solution']}```",
    }


# (regex, reemplazo): la primera que cambia la solucion y rompe las pruebas.
MUTACIONES = [
    (r" < ", " <= "), (r" <= ", " < "), (r" > ", " >= "), (r" >= ", " > "),
    (r" == ", " != "), (r" != ", " == "), (r" \+ 1\b", ""), (r" - 1\b", ""),
    (r"\band\b", "or"), (r"\bor\b", "and"), (r"return True", "return False"),
    (r"return False", "return True"), (r"\[1:\]", "[2:]"), (r"\[::-1\]", ""),
    (r" \+= ", " -= "), (r"\bmax\(", "min("), (r"\bmin\(", "max("),
    (r"range\(1,", "range(2,"), (r"range\(0,", "range(1,"),
]


def mutantes(canonica: str) -> list[tuple[str, str]]:
    """(descripcion, codigo) de cada mutacion que cambia algo (solo la primera vez que
    aparece el patron)."""
    out = []
    for patron, nuevo in MUTACIONES:
        mutado = re.sub(patron, nuevo, canonica, count=1)
        if mutado != canonica:
            out.append((f"{patron} -> {nuevo!r}", mutado))
    return out


def de_arreglo(p: dict, bug: str, codigo: str) -> dict:
    return {
        "id": f"arreglo/{p['task_id']}", "grupo": "arreglo",
        "mensajes": [{"role": "user", "content":
                      "The following Python function has a bug: it does not do what "
                      "its docstring says and fails its tests. Fix it. "
                      + BLOQUE.format(que="corrected function (with its signature)")
                      + f"\n\n```python\n{p['prompt']}{codigo}```\n\nTests:\n\n"
                      f"```python\n{p['test']}\ncheck({p['entry_point']})\n```"}],
        "herramientas": None,
        "verif": {"tipo": "python", "pruebas": p["test"], "entrada": p["entry_point"],
                  "encabezado": encabezado(p["prompt"])},
        "ejemplo": f"```python\n{p['prompt']}{p['canonical_solution']}```",
        "bug": bug,
        "con_bug": f"```python\n{p['prompt']}{codigo}```",
    }


def elegir_humaneval(problemas: list[dict]) -> tuple[list[dict], list[dict]]:
    """Los de ``funcion`` y, aparte, los candidatos a ``arreglo`` (el doble de los que
    hacen falta: no todos dan un bug que rompa las pruebas)."""
    orden = list(range(len(problemas)))
    random.Random(SEMILLA).shuffle(orden)
    n = CUANTAS["funcion"]
    return ([problemas[i] for i in orden[:n]],
            [problemas[i] for i in orden[n : n + 3 * CUANTAS["arreglo"]]])


# ---------------------------------------------------------------- LiveCodeBench

def leer_lcb(ruta: str | None = None) -> list[dict]:
    rutas = [ruta] if ruta else sorted(glob.glob(LCB_GLOB))
    if not rutas:
        raise FileNotFoundError(f"no esta LiveCodeBench lite en {LCB_GLOB}")
    with open(rutas[-1]) as f:
        return [json.loads(x) for x in f if x.strip()]


def elegir_lcb(problemas: list[dict]) -> list[dict]:
    """Las de stdin (AtCoder, Codeforces), medias o dificiles, de la mas reciente a la
    mas vieja; a igual fecha, por id. ``preparar`` toma las primeras
    ``CUANTAS['lcb']`` con al menos ``MIN_CASOS_LCB`` casos."""
    buenos = [p for p in problemas if p.get("platform") in ("atcoder", "codeforces")
              and p.get("difficulty") in ("medium", "hard")]
    buenos.sort(key=lambda p: (p["contest_date"], p["question_id"]), reverse=True)
    return buenos


# Adentro de la caja: el pickle de las pruebas privadas no se abre afuera.
DESEMPAQUETAR_LCB = r"""
import base64, json, pickle, zlib
crudo = open("privadas.txt").read()
casos = json.loads(pickle.loads(zlib.decompress(base64.b64decode(crudo.encode()))))
json.dump(casos, open("privadas.json", "w"))
"""


def casos_lcb(p: dict, privadas: list[dict]) -> list[list[str]]:
    publicas = json.loads(p["public_test_cases"])
    casos = []
    for c in publicas + privadas:
        if c.get("testtype", "stdin") != "stdin":
            continue
        if len(c["input"]) > MAX_ENTRADA_LCB:
            continue
        casos.append([c["input"], c["output"]])
        if len(casos) >= len(publicas) + CASOS_LCB:
            break
    return casos


def de_lcb(p: dict, casos: list[list[str]]) -> dict:
    return {
        "id": f"lcb/{p['question_id']}", "grupo": "lcb",
        "mensajes": [{"role": "user", "content":
                      p["question_content"].strip() + "\n\nWrite a Python 3 program "
                      "that reads from standard input and writes to standard output. "
                      + BLOQUE.format(que="program")}],
        "herramientas": None,
        "verif": {"tipo": "stdin", "casos": casos},
        "ejemplo": None,
        "fecha": p["contest_date"], "dificultad": p["difficulty"],
    }


def privadas_crudas(p: dict) -> str:
    return p.get("private_test_cases") or ""


# ---------------------------------------------------------------- BFCL

TIPOS_BFCL = {"dict": "object", "float": "number", "tuple": "array", "any": None}


def esquema_bfcl(x):
    """Los parametros de BFCL (``dict``, ``float``, ``tuple``) a JSON Schema."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k == "type" and isinstance(v, str) and v in TIPOS_BFCL:
                if TIPOS_BFCL[v] is not None:
                    out[k] = TIPOS_BFCL[v]
            else:
                out[k] = esquema_bfcl(v)
        return out
    if isinstance(x, list):
        return [esquema_bfcl(v) for v in x]
    return x


def leer_jsonl(ruta: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in ruta.read_text().splitlines() if x.strip()]


def de_bfcl(tipo: str, p: dict, respuesta: dict) -> dict:
    esperadas = []
    for llamada in respuesta["ground_truth"]:
        (nombre, args), = llamada.items()
        reglas = {}
        for k, permitidos in args.items():
            opcional = "" in permitidos
            valores = [v for v in permitidos if v != ""]
            regla = {"en": valores} if valores else {"en": []}
            if opcional:
                regla["opcional"] = True
            reglas[k] = regla
        esperadas.append({"nombre": nombre, "args": reglas})
    ejemplo = "".join(
        _texto_llamada(e["nombre"], {k: primera_bfcl(r["en"][0])
                                     for k, r in e["args"].items() if r["en"]})
        for e in esperadas)
    return {
        "id": f"bfcl/{p['id']}", "grupo": "bfcl",
        "mensajes": list(p["question"][0]),
        "herramientas": [{"type": "function", "function": esquema_bfcl(f)}
                         for f in p["function"]],
        "verif": {"tipo": "llamadas", "modo": "todas", "esperadas": esperadas},
        "ejemplo": ejemplo, "tipo_bfcl": tipo,
    }


def elegir_bfcl(carpeta: pathlib.Path) -> list[dict]:
    tareas = []
    azar = random.Random(SEMILLA)
    for tipo, archivo in BFCL_ARCHIVOS.items():
        preguntas = leer_jsonl(carpeta / archivo)
        respuestas = {r["id"]: r for r in leer_jsonl(carpeta / "possible_answer"
                                                      / archivo)}
        elegidas = azar.sample(preguntas, BFCL_POR_TIPO[tipo])
        tareas += [de_bfcl(tipo, p, respuestas[p["id"]]) for p in elegidas]
    return tareas


def urls_bfcl() -> dict[str, str]:
    """ruta relativa en la carpeta de fuentes -> url (commit fijo)."""
    out = {}
    for archivo in BFCL_ARCHIVOS.values():
        out[archivo] = BFCL_BASE + archivo
        out[f"possible_answer/{archivo}"] = BFCL_BASE + "possible_answer/" + archivo
    return out


# ---------------------------------------------------------------- conjunto

def huella(ruta: pathlib.Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()[:12]


def escribir(tareas: list[dict], ruta: pathlib.Path) -> str:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    with tmp.open("w") as f:
        for t in tareas:
            f.write(json.dumps(t, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, ruta)
    return huella(ruta)


def leer(ruta: pathlib.Path) -> list[dict]:
    return leer_jsonl(ruta)


def conteo(tareas: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in tareas:
        out[t["grupo"]] = out.get(t["grupo"], 0) + 1
    return out


def b64(texto: str) -> str:
    return base64.b64encode(texto.encode()).decode()
