"""Tareas de la fábrica de trayectorias: formato, cargador, estados y adaptadores. CPU.

    lanzar_q4.py herramienta fabrica_tareas --fondo -- juguete [--salida ARCHIVO]
    lanzar_q4.py herramienta fabrica_tareas --fondo -- smith --filas FILAS \\
        [--lista tareas-omp-v3.json] [--comando REPO=CMD ...] --salida ARCHIVO
    lanzar_q4.py herramienta fabrica_tareas --fondo -- ver ARCHIVO

Una tarea (``FORMATO``, un JSON ``{"formato": ..., "tareas": [...]}``):

- ``id``, ``repositorio``, ``lenguaje`` (``py``, ``go``, ``ts``, ``js``) y ``tipo``:
  ``parche`` (la decide el juez corriendo pruebas) o ``respuesta`` (la deciden
  patrones sobre el texto final del agente y un parche vacío).
- ``origen``: ``{"tipo": "archivos", "archivos": {ruta: texto}}`` (repo de juguete) o
  ``{"tipo": "imagen", "imagen": NOMBRE, "dir": "/testbed"}`` (la raíz exportada una vez
  con ``fabrica_correr_q4.py exportar-imagen``; ver ``raiz_de``).
- ``inicio``: ``{"parche": DIFF}`` que se aplica al origen (el bug de SWE-smith) o
  ``{}``.
- ``enunciado``: lo que se le pide al agente.
- ``ocultar``: rutas que el agente no ve (las pruebas decisivas de SWE-smith); el juez
  las tiene. ``pruebas_juez``: ``{ruta: texto}`` que el juez escribe encima (pruebas
  decisivas propias, o una versión nueva de una prueba que la tarea cambia).
- ``comando`` (en la raíz del repo, ``bash -c``), ``lector`` (``pytest``, ``go``,
  ``tap``: ``LECTORES`` en fabrica_juez_q4.py), ``debe_pasar`` (FAIL_TO_PASS) y
  ``ya_pasaban`` (PASS_TO_PASS).
- ``pruebas``: ``prohibidas`` (por defecto, como SWE-smith: tocar un archivo de prueba
  que existe deja la tarea sin resolver; uno nuevo se descarta) o ``propias`` (la tarea
  pide escribir pruebas: los cambios del agente a archivos de prueba se descartan y
  deciden las del juez).
- ``control``: la solución de referencia para validar la tarea: ``{"archivos":
  {ruta: texto}}``, ``{"parche": DIFF}`` o ``{"revertir_inicio": true}`` (SWE-smith: el
  bug revertido).
- ``respuesta`` (solo ``tipo`` respuesta): ``{"patrones": [regex], "sin_llamadas":
  bool}`` (sin distinguir mayúsculas).

Estados (``armar_estado``): ``agente`` = origen + inicio − ocultar, en un repo de git
nuevo con un solo commit (sin historia que delate el arreglo); ``juez`` = origen +
inicio + ``pruebas_juez``; ``control`` = el del juez + ``control``. Git corre siempre
con la configuración neutralizada (``git_seguro``: sin la del sistema ni la del
usuario, sin ganchos, sin fsmonitor, sin atributos globales, fechas fijas).

``juguete``: las 24 tareas de opencode_tareas.py en este formato, sin contenedores:
16 de ``parche`` con pruebas decisivas propias (pytest o ``node --test`` con salida
TAP) y su solución, 7 de ``respuesta`` y una que no entra (``NO_CONVERTIBLES``:
``write_test`` entrega una prueba y el juez decide con las suyas).

``smith``: filas YA BAJADAS de los conjuntos públicos ``SWE-bench/SWE-smith-py``,
``-go`` y ``-ts`` (JSONL o parquet; por fila ``instance_id``, ``repo``, ``patch``,
``FAIL_TO_PASS``, ``PASS_TO_PASS``, ``image_name``, ``problem_statement``) a este
formato; con ``--lista`` (la de omp-lora, ``{instance_id: {...}}``) solo esas. No baja
nada. Para obtenerlas (con aprobación del dueño; el conjunto ``-py`` son ~50 mil filas):

    .venv/bin/hf download SWE-bench/SWE-smith-py --repo-type dataset \\
        --local-dir datos/t/fabrica/hf/SWE-smith-py

El comando de pruebas va por lenguaje (``COMANDOS``) o por repositorio
(``--comando``); los archivos a ocultar salen de los nombres de FAIL_TO_PASS en
Python (``ruta::prueba``) y, en Go, al preparar la raíz (``ocultar_go``: los
``*_test.go`` que definen esas funciones). Los lectores de pruebas de un ts no están:
esas tareas salen con ``lector`` null y el juez las rechaza.

Reglas de archivo de prueba (``es_prueba``): las de SWE-smith (``RepoProfile.
_is_test_path``) como las trae omp-lora ``swe/smith.py`` (MIT): directorios
``test(s)``, ``testing``, ``spec(s)``, ``__tests__``, ``testdata``, ``e2e``,
``__snapshots__``; ``test_*.py``, ``*_test.py``, ``conftest.py``; ``*_test.go``;
``*.test|spec.[cm]?[jt]sx?``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

FORMATO = "fabrica-tareas/1"
TIPOS = ("parche", "respuesta")
MODOS_PRUEBAS = ("prohibidas", "propias")
LENGUAJES = ("py", "go", "ts", "js")
COMANDOS = {
    "py": "pytest --disable-warnings --color=no --tb=no --verbose -rA "
          "-p no:cacheprovider --continue-on-collection-errors",
    "go": "go test -v ./...",
}
LECTOR_DE = {"py": "pytest", "go": "go"}
DIR_IMAGEN = "/testbed"
FECHA_GIT = "2000-01-01T00:00:00+0000"

# ------------------------------------------------------------ git sin sorpresas

GIT_C = ("-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
         "-c", "core.attributesFile=/dev/null", "-c", "commit.gpgsign=false",
         "-c", "core.autocrlf=false", "-c", "init.defaultBranch=main",
         "-c", "user.name=fabrica", "-c", "user.email=fabrica@example.invalid",
         "-c", "safe.directory=*", "-c", "advice.detachedHead=false")


def entorno_git(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Sin la configuración del sistema ni la del usuario y con fechas fijas: los
    commits de los estados son los mismos bytes en cada corrida."""
    return {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": "/nonexistent",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0", "GIT_AUTHOR_DATE": FECHA_GIT,
            "GIT_COMMITTER_DATE": FECHA_GIT, **(extra or {})}


def git_seguro(args: list[str], cwd: pathlib.Path, entrada: bytes | None = None,
               extra: dict[str, str] | None = None, check: bool = True
               ) -> subprocess.CompletedProcess:
    r = subprocess.run(["git", *GIT_C, *args], cwd=cwd, input=entrada,
                       capture_output=True, env=entorno_git(extra), timeout=600)
    if check and r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.decode(errors='replace')[-300:]}")
    return r


# ------------------------------------------------------------ archivos de prueba

_DIRS_PRUEBA = {"test", "tests", "testing", "specs", "spec", "__tests__", "testdata",
                "e2e", "__snapshots__"}
_JS_PRUEBA = re.compile(r"\.(test|spec)\.[cm]?[jt]sx?$")


def es_prueba(ruta: str, lenguaje: str) -> bool:
    """Si ``ruta`` es código o dato de prueba (ver el docstring del módulo)."""
    partes = ruta.split("/")
    nombre = partes[-1]
    if set(partes[:-1]) & _DIRS_PRUEBA:
        return True
    if lenguaje == "go":
        return nombre.endswith("_test.go")
    if lenguaje in ("ts", "js"):
        return bool(_JS_PRUEBA.search(nombre))
    raiz = nombre.rsplit(".", 1)[0]
    return nombre.endswith(".py") and (
        raiz in ("test", "tests", "conftest")
        or raiz.startswith(("test_", "tests_"))
        or raiz.endswith(("_test", "_tests")))


# ------------------------------------------------------------ formato

def revisar(t: dict) -> list[str]:
    """Lo que no cumple el formato en una tarea (vacío = bien)."""
    malos = []
    for k in ("id", "repositorio", "lenguaje", "tipo", "origen", "enunciado"):
        if not t.get(k):
            malos.append(f"falta {k}")
    if t.get("tipo") not in TIPOS:
        malos.append(f"tipo {t.get('tipo')!r}")
    if t.get("lenguaje") not in LENGUAJES:
        malos.append(f"lenguaje {t.get('lenguaje')!r}")
    o = t.get("origen") or {}
    if o.get("tipo") == "archivos":
        if not isinstance(o.get("archivos"), dict) or not o["archivos"]:
            malos.append("origen archivos vacío")
    elif o.get("tipo") == "imagen":
        if not o.get("imagen") or not str(o.get("dir", "")).startswith("/"):
            malos.append("origen imagen sin imagen o dir")
    else:
        malos.append(f"origen {o.get('tipo')!r}")
    for r in [*(t.get("ocultar") or []), *(t.get("pruebas_juez") or {})]:
        if r.startswith("/") or ".." in r.split("/"):
            malos.append(f"ruta fuera del repo {r!r}")
    if t.get("tipo") == "parche":
        for k in ("comando", "lector"):
            if not t.get(k):
                malos.append(f"falta {k}")
        if not t.get("debe_pasar"):
            malos.append("debe_pasar vacío")
        if t.get("pruebas", "prohibidas") not in MODOS_PRUEBAS:
            malos.append(f"pruebas {t.get('pruebas')!r}")
        if not t.get("control"):
            malos.append("sin control")
    elif not (t.get("respuesta") or {}).get("patrones"):
        malos.append("respuesta sin patrones")
    return malos


def cargar(ruta: pathlib.Path) -> list[dict]:
    """Las tareas de un archivo de este formato; corta si alguna no lo cumple o hay
    ids repetidos."""
    d = json.loads(pathlib.Path(ruta).read_text(encoding="utf-8"))
    if d.get("formato") != FORMATO:
        raise SystemExit(f"{ruta}: formato {d.get('formato')!r}, se espera {FORMATO}")
    tareas = d.get("tareas") or []
    vistos: set[str] = set()
    for t in tareas:
        malos = revisar(t)
        if t.get("id") in vistos:
            malos.append("id repetido")
        vistos.add(t.get("id"))
        if malos:
            raise SystemExit(f"{ruta}: tarea {t.get('id')!r}: {'; '.join(malos)}")
    return tareas


def escribir(tareas: list[dict], ruta: pathlib.Path, extra: dict | None = None) -> str:
    """Escribe el archivo (orden y claves fijos) y devuelve su sha256."""
    for t in tareas:
        malos = revisar(t)
        if malos:
            raise SystemExit(f"tarea {t.get('id')!r}: {'; '.join(malos)}")
    texto = json.dumps({"formato": FORMATO, **(extra or {}), "tareas": tareas},
                       ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(texto, encoding="utf-8")
    return hashlib.sha256(texto.encode()).hexdigest()


def huella(t: dict) -> str:
    return hashlib.sha256(json.dumps(t, ensure_ascii=False, sort_keys=True)
                          .encode()).hexdigest()[:16]


def elegir(tareas: list[dict], ids: str | None) -> list[dict]:
    if not ids:
        return list(tareas)
    por = {t["id"]: t for t in tareas}
    faltan = [i for i in ids.split(",") if i not in por]
    if faltan:
        raise SystemExit(f"tareas que no están: {faltan}")
    return [por[i] for i in ids.split(",")]


# ------------------------------------------------------------ estados

def nombre_imagen(imagen: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", imagen)[:200]


def raiz_de(t: dict, imagenes: pathlib.Path) -> pathlib.Path | None:
    """La raíz exportada de la imagen de ``t`` (None si la tarea es de archivos)."""
    o = t["origen"]
    if o["tipo"] != "imagen":
        return None
    return imagenes / nombre_imagen(o["imagen"]) / "rootfs"


def _escribir_archivos(destino: pathlib.Path, archivos: dict[str, str]) -> None:
    for ruta, texto in sorted(archivos.items()):
        p = destino / ruta
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(texto, encoding="utf-8")


def _aplicar(destino: pathlib.Path, diff: str, reverso: bool = False) -> None:
    args = ["apply", "--whitespace=nowarn", *(["-R"] if reverso else []), "-"]
    git_seguro(args, destino, entrada=diff.encode())


def armar_estado(t: dict, destino: pathlib.Path, cual: str,
                 imagenes: pathlib.Path | None = None) -> str:
    """El estado ``cual`` (agente, juez o control) de ``t`` en ``destino`` (que no
    tiene que existir), como repo de git con un solo commit. Devuelve el commit."""
    if cual not in ("agente", "juez", "control"):
        raise ValueError(cual)
    if destino.exists():
        raise FileExistsError(destino)
    o = t["origen"]
    if o["tipo"] == "archivos":
        destino.mkdir(parents=True)
        _escribir_archivos(destino, o["archivos"])
    else:
        raiz = raiz_de(t, imagenes or pathlib.Path("/nonexistent"))
        fuente = raiz / o["dir"].lstrip("/")
        if not fuente.is_dir():
            raise SystemExit(f"{t['id']}: no está la raíz exportada {fuente} "
                             "(fabrica_correr_q4.py exportar-imagen)")
        destino.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-a", "--reflink=auto", f"{fuente}/.", str(destino)],
                       check=True, timeout=1800)
        shutil.rmtree(destino / ".git", ignore_errors=True)
    git_seguro(["init", "-q"], destino)
    if (t.get("inicio") or {}).get("parche"):
        _aplicar(destino, t["inicio"]["parche"])
    if cual == "agente":
        for r in t.get("ocultar") or []:
            p = destino / r
            if p.is_file() or p.is_symlink():
                p.unlink()
    else:
        _escribir_archivos(destino, t.get("pruebas_juez") or {})
    if cual == "control":
        c = t["control"]
        if c.get("archivos"):
            _escribir_archivos(destino, c["archivos"])
        if c.get("parche"):
            _aplicar(destino, c["parche"])
        if c.get("revertir_inicio"):
            _aplicar(destino, t["inicio"]["parche"], reverso=True)
        _escribir_archivos(destino, t.get("pruebas_juez") or {})
    git_seguro(["add", "-A"], destino)
    git_seguro(["commit", "-q", "--allow-empty", "-m", "Initial commit"], destino)
    return git_seguro(["rev-parse", "HEAD"], destino).stdout.decode().strip()


# ------------------------------------------------------------ juguete

def _toy():
    import opencode_tareas as T

    return T


def _id_py(archivo: str, *nombres: str) -> list[str]:
    return [f"{archivo}::{n}" for n in nombres]


TOYSHOP_P2P = (
    _id_py("tests/test_pricing.py", "PricingTest::test_apply_discount",
           "PricingTest::test_apply_discount_rejects_bad_percent",
           "PricingTest::test_calc_total")
    + _id_py("tests/test_orders.py", "OrdersTest::test_summary")
    + _id_py("tests/test_text.py", "TextTest::test_slugify_basic",
             "TextTest::test_slugify_strips_punctuation")
    + _id_py("tests/test_stats.py", "StatsTest::test_mean")
    + _id_py("tests/test_cli.py", "CliTest::test_name"))
TIENDITA_P2P = ("addItem accumulates", "addItem rejects zero", "subtotal and total",
                "empty cart costs nothing", "formatPrice")
# Un archivo que no importa (el bug de rename_refactor) no frena a los demás.
CMD_PY = ("python -m pytest -rA -p no:cacheprovider --color=no "
          "--continue-on-collection-errors tests")
CMD_JS = "node --test --test-reporter=tap tests/"
# Las de solo texto: su veredicto es el texto final (y el repo sin cambios).
RESPUESTAS = {
    "read_constant": ([r"\b3\b"], False),
    "find_definition": ([r"toyshop/pricing\.py"], False),
    "failing_test_name": (["test_slugify_strips_punctuation"], False),
    "no_tools_question": ([r"yield"], True),
    "list_modules": ([r"pricing", r"orders", r"inventory", r"stats", r"cli",
                      r"config", r"text"], False),
    "two_files_summary": ([r"MAX_RETRIES", r"TIMEOUT_SECONDS", r"TAX_RATE",
                           r"0\.21"], False),
    "es_pregunta": ([r"ValueError|error|excep"], False),
}
NO_CONVERTIBLES = {
    "write_test": "entrega una prueba nueva; con el juez por pruebas propias su "
                  "archivo se descarta y no queda nada que decidir (restock ya "
                  "anda antes de la tarea)",
}
SLUG_OK = ('"""Text helpers."""\n\nimport re\n\n\n'
           "def slugify(text):\n"
           '    """Lowercase words joined by dashes, without punctuation."""\n'
           '    words = re.findall(r"[a-z0-9]+", text.lower())\n'
           '    return "-".join(words)\n')
_NODE_CAB = ('const test = require("node:test");\n'
             'const assert = require("node:assert");\n'
             'const fs = require("node:fs");\n\n')


def _py_prueba(cuerpo: str) -> str:
    return "import pathlib\nimport re\n\n" + cuerpo


def _js_lit(texto: str) -> str:
    return json.dumps(texto, ensure_ascii=False)


def _parches_juguete() -> dict[str, dict]:
    """Por tarea de parche: modo de pruebas, pruebas del juez, debe_pasar, ya_pasaban
    extra (además de las del repo que siguen valiendo) y la solución."""
    T = _toy()
    R, W = T.REPO, T.TIENDITA

    def py(tid, cuerpo, f2p, p2p_extra=(), sin=()):
        archivo = f"tests/test_fabrica_{tid}.py"
        return {"pruebas_juez": {archivo: _py_prueba(cuerpo)},
                "debe_pasar": _id_py(archivo, *f2p),
                "ya_pasaban": [*(n for n in TOYSHOP_P2P if n not in sin),
                               *_id_py(archivo, *p2p_extra)]}

    def js(tid, cuerpo, f2p, p2p_extra=(), sin=()):
        return {"pruebas_juez": {f"tests/fabrica_{tid}.test.js": _NODE_CAB + cuerpo},
                "debe_pasar": list(f2p),
                "ya_pasaban": [*(n for n in TIENDITA_P2P if n not in sin),
                               *p2p_extra]}

    renombrado = R["tests/test_pricing.py"].replace("calc_total", "compute_total")
    productos_eur = W["tests/products.test.js"].replace('"$12.50"', '"\u20ac12.50"')
    p: dict[str, dict] = {
        "edit_constant": {**py("edit_constant",
                               "from toyshop import config\n\n\n"
                               "def test_max_retries_is_5():\n"
                               "    assert config.MAX_RETRIES == 5\n\n\n"
                               "def test_timeout_kept():\n"
                               "    assert config.TIMEOUT_SECONDS == 30\n",
                               ["test_max_retries_is_5"], ["test_timeout_kept"]),
                          "control": {"archivos": {"toyshop/config.py": R[
                              "toyshop/config.py"].replace("MAX_RETRIES = 3",
                                                           "MAX_RETRIES = 5")}}},
        "create_file": {**py("create_file",
                             "def test_version():\n"
                             "    from toyshop.version import VERSION\n"
                             "    assert VERSION == '1.2.0'\n", ["test_version"]),
                        "control": {"archivos": {
                            "toyshop/version.py": 'VERSION = "1.2.0"\n'}}},
        "add_function_with_test": {
            **py("add_function_with_test",
                 "import pytest\n\nfrom toyshop import stats\n\n\n"
                 "def test_median_odd_and_even():\n"
                 "    assert stats.median([3, 1, 2]) == 2\n"
                 "    assert stats.median([4, 1, 3, 2]) == 2.5\n\n\n"
                 "def test_median_empty():\n"
                 "    with pytest.raises(ValueError):\n"
                 "        stats.median([])\n",
                 ["test_median_odd_and_even", "test_median_empty"]),
            "pruebas": "propias",
            "control": {"archivos": {"toyshop/stats.py": R["toyshop/stats.py"]
                                     + "\n\ndef median(values):\n"
                                       "    v = sorted(values)\n    if not v:\n"
                                       "        raise ValueError('empty')\n"
                                       "    m = len(v) // 2\n"
                                       "    return v[m] if len(v) % 2 else "
                                       "(v[m - 1] + v[m]) / 2\n"}}},
        "rename_refactor": {
            "pruebas_juez": {"tests/test_pricing.py": renombrado,
                             "tests/test_fabrica_rename_refactor.py": _py_prueba(
                                 "def test_no_calc_total_left():\n"
                                 "    for p in pathlib.Path('toyshop').rglob('*.py')"
                                 ":\n"
                                 "        assert 'calc_total' not in p.read_text(),"
                                 " p\n\n\n"
                                 "def test_compute_total():\n"
                                 "    from toyshop.pricing import compute_total\n"
                                 "    assert compute_total([(10, 2), (5, 1)]) == "
                                 "30.25\n")},
            "debe_pasar": [*_id_py("tests/test_fabrica_rename_refactor.py",
                                   "test_no_calc_total_left", "test_compute_total"),
                           *(n.replace("calc_total", "compute_total")
                             for n in TOYSHOP_P2P[:3])],
            "ya_pasaban": list(TOYSHOP_P2P[3:]),
            "pruebas": "propias",
            "control": {"archivos": {
                n: R[n].replace("calc_total", "compute_total")
                for n in ("toyshop/pricing.py", "toyshop/orders.py")}}},
        "cli_flag": {**py("cli_flag",
                          "import contextlib\nimport io\n\n"
                          "from toyshop.cli import main\n\n\n"
                          "def test_shout():\n"
                          "    o = io.StringIO()\n"
                          "    with contextlib.redirect_stdout(o):\n"
                          "        main(['--name', 'ana', '--shout'])\n"
                          "    assert 'HELLO ANA' in o.getvalue()\n",
                          ["test_shout"]),
                     "pruebas": "propias",
                     "control": {"archivos": {"toyshop/cli.py": R[
                         "toyshop/cli.py"].replace(
                         '    a = ap.parse_args(argv)\n    print(f"hello {a.name}")',
                         '    ap.add_argument("--shout", action="store_true")\n'
                         '    a = ap.parse_args(argv)\n    msg = f"hello {a.name}"\n'
                         '    print(msg.upper() if a.shout else msg)')}}},
        "json_settings": {**py("json_settings",
                               "import json\n\n\n"
                               "def test_settings():\n"
                               "    d = json.loads(pathlib.Path("
                               "'config/settings.json').read_text())\n"
                               "    assert d.get('debug') is False\n"
                               "    assert d.get('log_level') == 'info'\n"
                               "    assert d.get('port') == 8080\n",
                               ["test_settings"]),
                          "control": {"archivos": {"config/settings.json":
                                                   '{"debug": false, "port": 8080, '
                                                   '"log_level": "info"}\n'}}},
        "tricky_quotes": {**py("tricky_quotes",
                               f"QUOTES = {T.QUOTES!r}\n\n\n"
                               "def test_quote_file():\n"
                               "    p = pathlib.Path('notes/quote.txt')\n"
                               "    assert p.read_text().strip('\\n') == QUOTES\n",
                               ["test_quote_file"]),
                          "control": {"archivos": {"notes/quote.txt":
                                                   T.QUOTES + "\n"}}},
        "html_constant": {**py("html_constant",
                               f"HTML = {T.HTML!r}\n\n\n"
                               "def test_card():\n"
                               "    from toyshop.text import CARD_TEMPLATE, card\n"
                               "    assert CARD_TEMPLATE == HTML\n"
                               "    assert card('x') == "
                               "'<div class=\"card\">x</div>'\n",
                               ["test_card"]),
                          "control": {"archivos": {"toyshop/text.py": R[
                              "toyshop/text.py"] + f"\n\nCARD_TEMPLATE = {T.HTML!r}"
                              "\n\n\ndef card(name):\n"
                              "    return CARD_TEMPLATE.format(name=name)\n"}}},
        "es_funcion": {**py("es_funcion",
                            "def test_es_par():\n"
                            "    from toyshop.numeros import es_par\n"
                            "    assert es_par(4) is True and es_par(7) is False\n",
                            ["test_es_par"]),
                       "pruebas": "propias",
                       "control": {"archivos": {"toyshop/numeros.py":
                                                "def es_par(n):\n"
                                                "    return n % 2 == 0\n"}}},
        "es_leeme": {**py("es_leeme",
                          "def test_leeme():\n"
                          "    t = pathlib.Path('docs/LEEME.md').read_text()\n"
                          "    assert re.search(r'^# Tienda', t, re.M)\n"
                          "    assert 'pricing' in t and 'inventory' in t\n",
                          ["test_leeme"]),
                     "control": {"archivos": {"docs/LEEME.md":
                                              "# Tienda\n\n- pricing: precios\n"
                                              "- inventory: stock\n"}}},
        "web_about_page": {**js(
            "web_about_page",
            "test(\"fabrica about page links its assets\", () => {\n"
            "  const h = fs.readFileSync(\"about.html\", \"utf8\");\n"
            "  assert.match(h, /href=\"css\\/about\\.css\"/);\n"
            "  assert.match(h, /src=\"js\\/about\\.js\"/);\n"
            "  assert.match(h, /id=\"team\"/);\n"
            "});\n\n"
            "test(\"fabrica about css styles the hero\", () => {\n"
            "  assert.match(fs.readFileSync(\"css/about.css\", \"utf8\"), "
            "/\\.about-hero\\s*\\{/);\n"
            "});\n\n"
            "test(\"fabrica teamMembers has three people\", () => {\n"
            "  const t = require(\"../js/about.js\").teamMembers();\n"
            "  assert.ok(Array.isArray(t) && t.length >= 3 && "
            "t.every((m) => m.name && m.role));\n"
            "});\n\n"
            "test(\"fabrica existing files untouched\", () => {\n"
            f"  assert.strictEqual(fs.readFileSync(\"index.html\", \"utf8\"), "
            f"{_js_lit(W['index.html'])});\n"
            f"  assert.strictEqual(fs.readFileSync(\"css/style.css\", \"utf8\"), "
            f"{_js_lit(W['css/style.css'])});\n"
            "});\n",
            ["fabrica about page links its assets",
             "fabrica about css styles the hero",
             "fabrica teamMembers has three people"],
            ["fabrica existing files untouched"]),
            "control": {"archivos": {
                "about.html": '<link rel="stylesheet" href="css/about.css">\n'
                              '<section class="about-hero"><ul id="team"></ul>'
                              '</section>\n<script src="js/about.js"></script>\n',
                "css/about.css": ".about-hero { padding: 2rem; }\n",
                "js/about.js": "(function () {\n  function teamMembers() {\n"
                               "    return [{ name: 'Ana', role: 'owner' }, "
                               "{ name: 'Bo', role: 'dev' },\n"
                               "            { name: 'Cy', role: 'ops' }];\n  }\n"
                               "  const api = { teamMembers };\n"
                               "  if (typeof module !== 'undefined') "
                               "module.exports = api;\n"
                               "  else window.About = api;\n})();\n"}}},
        "web_newsletter": {**js(
            "web_newsletter",
            "test(\"fabrica newsletter form in the footer\", () => {\n"
            "  const h = fs.readFileSync(\"index.html\", \"utf8\");\n"
            "  const pie = h.match(/<footer\\b[\\s\\S]*?<\\/footer>/);\n"
            "  assert.ok(pie, \"no footer\");\n"
            "  const f = pie[0].match(/<form\\b[^>]*\\bid=\"newsletter\"[^>]*>"
            "[\\s\\S]*?<\\/form>/);\n"
            "  assert.ok(f, \"no form#newsletter in the footer\");\n"
            "  const e = (f[0].match(/<input\\b[^>]*>/g) || [])"
            ".filter((x) => x.includes('type=\"email\"'));\n"
            "  assert.ok(e.length && e[0].includes('name=\"email\"') && "
            "e[0].includes(\"required\"));\n"
            "  assert.match(f[0], /<button\\b|type=\"submit\"/);\n"
            "});\n\n"
            "test(\"fabrica newsletter is styled\", () => {\n"
            "  assert.match(fs.readFileSync(\"css/style.css\", \"utf8\"), "
            "/#newsletter[^{]*\\{/);\n"
            "});\n\n"
            "test(\"fabrica javascript untouched\", () => {\n"
            + "".join(f"  assert.strictEqual(fs.readFileSync({_js_lit(n)}, "
                      f"\"utf8\"), {_js_lit(W[n])});\n"
                      for n in sorted(W) if n.startswith("js/"))
            + "});\n",
            ["fabrica newsletter form in the footer",
             "fabrica newsletter is styled"],
            ["fabrica javascript untouched"]),
            "control": {"archivos": {
                "index.html": W["index.html"].replace(
                    "    <p>tiendita, a toy shop.</p>\n",
                    "    <p>tiendita, a toy shop.</p>\n"
                    '    <form id="newsletter">\n'
                    '      <input type="email" name="email" required>\n'
                    '      <button type="submit">Subscribe</button>\n'
                    "    </form>\n"),
                "css/style.css": W["css/style.css"]
                + "#newsletter { margin: 1rem 0; }\n"}}},
        "web_currency": {
            "pruebas_juez": {
                "tests/products.test.js": productos_eur,
                "tests/fabrica_web_currency.test.js": _NODE_CAB
                + "test(\"fabrica currency setting\", () => {\n"
                  "  assert.strictEqual(require(\"../js/config.js\").CURRENCY, "
                  "\"EUR\");\n"
                  "});\n\n"
                  "test(\"fabrica currency shown in the header\", () => {\n"
                  "  assert.match(fs.readFileSync(\"index.html\", \"utf8\"), "
                  "/id=\"currency\"/);\n"
                  "  assert.match(fs.readFileSync(\"js/app.js\", \"utf8\"), "
                  "/currency|CURRENCY/);\n"
                  "});\n"},
            "debe_pasar": ["formatPrice", "fabrica currency setting",
                           "fabrica currency shown in the header"],
            "ya_pasaban": [n for n in TIENDITA_P2P if n != "formatPrice"],
            "pruebas": "propias",
            "control": {"archivos": {
                "js/config.js": W["js/config.js"].replace(
                    "    SHIPPING_CENTS: 500,\n",
                    '    SHIPPING_CENTS: 500,\n    CURRENCY: "EUR",\n'),
                "js/products.js": W["js/products.js"].replace(
                    "(function () {\n",
                    "(function () {\n  const config = typeof module !== "
                    "'undefined'\n    ? require('./config.js') : window.Config;\n"
                ).replace('    return "$" + (cents / 100).toFixed(2);',
                          "    const s = config.CURRENCY === 'EUR' ? '\u20ac' : "
                          "'$';\n    return s + (cents / 100).toFixed(2);"),
                "index.html": W["index.html"].replace(
                    '    <span id="cart-count">0</span>\n',
                    '    <span id="cart-count">0</span>\n'
                    '    <span id="currency"></span>\n'),
                "js/app.js": W["js/app.js"].replace(
                    "  let cart = {};\n",
                    "  let cart = {};\n  document.getElementById('currency')"
                    ".textContent = window.Config.CURRENCY;\n")}}},
        "es_envio": {**js(
            "es_envio",
            "test(\"fabrica free shipping from 50\", () => {\n"
            "  const c = require(\"../js/cart.js\");\n"
            "  const { PRODUCTS } = require(\"../js/products.js\");\n"
            "  assert.strictEqual(c.shippingFor(4999), 500);\n"
            "  assert.strictEqual(c.shippingFor(5000), 0);\n"
            "  assert.strictEqual(c.shippingFor(0), 0);\n"
            "  assert.strictEqual(c.cartTotal({ tee: 3 }, PRODUCTS), 5997);\n"
            "  assert.strictEqual(c.cartTotal({ mug: 1 }, PRODUCTS), 1750);\n"
            "});\n",
            ["fabrica free shipping from 50"]),
            "pruebas": "propias",
            "control": {"archivos": {"js/cart.js": W["js/cart.js"].replace(
                "    return subtotalCents > 0 ? config.SHIPPING_CENTS : 0;",
                "    if (subtotalCents <= 0 || subtotalCents >= 5000) return 0;\n"
                "    return config.SHIPPING_CENTS;")}}},
    }
    bug = {"pruebas_juez": {},
           "debe_pasar": [n for n in TOYSHOP_P2P if n.endswith("punctuation")],
           "ya_pasaban": [n for n in TOYSHOP_P2P if not n.endswith("punctuation")],
           "control": {"archivos": {"toyshop/text.py": SLUG_OK}}}
    p["fix_bug"] = dict(bug)
    p["es_arreglo"] = dict(bug)
    return p


def juguete() -> tuple[list[dict], dict[str, str]]:
    """(tareas, no convertidas con el motivo): las de opencode_tareas.py."""
    T = _toy()
    parches = _parches_juguete()
    tareas, fuera = [], {}
    for x in T.TAREAS:
        if x.id in NO_CONVERTIBLES:
            fuera[x.id] = NO_CONVERTIBLES[x.id]
            continue
        base = {"id": x.id, "repositorio": x.repo,
                "lenguaje": "py" if x.repo == "toyshop" else "js",
                "origen": {"tipo": "archivos", "archivos": T.base(x)},
                "inicio": {}, "enunciado": x.prompt, "ocultar": [],
                "fuente": f"opencode_tareas:{x.id}"}
        if x.id in RESPUESTAS:
            patrones, sin = RESPUESTAS[x.id]
            tareas.append({**base, "tipo": "respuesta",
                           "respuesta": {"patrones": patrones,
                                         "sin_llamadas": sin}})
            continue
        if x.id not in parches:
            raise SystemExit(f"tarea de juguete sin adaptar: {x.id}")
        js = x.repo == "tiendita"
        tareas.append({**base, "tipo": "parche", "pruebas": "prohibidas",
                       "comando": CMD_JS if js else CMD_PY,
                       "lector": "tap" if js else "pytest", **parches[x.id]})
    return tareas, fuera


# ------------------------------------------------------------ SWE-smith

def leer_filas(ruta: pathlib.Path) -> list[dict]:
    """Filas de SWE-smith ya bajadas: JSONL o parquet (un archivo o una carpeta)."""
    rutas = sorted(ruta.rglob("*.parquet")) + sorted(ruta.rglob("*.jsonl")) \
        if ruta.is_dir() else [ruta]
    filas: list[dict] = []
    for r in rutas:
        if r.suffix == ".parquet":
            import pyarrow.parquet as pq

            filas += pq.read_table(r).to_pylist()
        else:
            with open(r, encoding="utf-8") as f:
                filas += [json.loads(x) for x in f if x.strip()]
    return filas


def _lista(v) -> list[str]:
    if isinstance(v, str):
        v = json.loads(v) if v.strip().startswith("[") else [v]
    return [str(x) for x in v or []]


def _lenguaje(fila: dict) -> str:
    """El de la fila (``lang``) o, si no lo trae, el de los archivos del parche."""
    for lg in ("go", "ts", "py"):
        if fila.get("lang") == lg or fila.get("language") == lg:
            return lg
    parche = str(fila.get("patch", ""))
    if re.search(r"^\+\+\+ b/\S+\.go$", parche, re.M):
        return "go"
    if re.search(r"^\+\+\+ b/\S+\.[cm]?[jt]sx?$", parche, re.M):
        return "ts"
    return "py"


def de_smith(fila: dict, comandos: dict[str, str]) -> dict:
    lg = _lenguaje(fila)
    f2p, p2p = _lista(fila["FAIL_TO_PASS"]), _lista(fila["PASS_TO_PASS"])
    ocultar = sorted({n.split("::", 1)[0] for n in f2p
                      if "::" in n and n.split("::", 1)[0].endswith(".py")}) \
        if lg == "py" else []
    repo = str(fila.get("repo", ""))
    return {
        "id": fila["instance_id"], "repositorio": repo, "lenguaje": lg,
        "tipo": "parche",
        "origen": {"tipo": "imagen", "imagen": fila["image_name"], "dir": DIR_IMAGEN},
        "inicio": {"parche": fila["patch"]},
        "enunciado": fila.get("problem_statement") or "",
        "ocultar": ocultar, "ocultar_go": lg == "go",
        "comando": comandos.get(repo) or COMANDOS.get(lg),
        "lector": LECTOR_DE.get(lg),
        "debe_pasar": f2p, "ya_pasaban": p2p, "pruebas": "prohibidas",
        "control": {"revertir_inicio": True},
        "fuente": f"SWE-smith:{fila['instance_id']}",
    }


def ocultar_go(t: dict, raiz: pathlib.Path) -> list[str]:
    """Los ``*_test.go`` del repo de la raíz que definen alguna función de
    ``debe_pasar`` (por el nombre de primer nivel, antes de ``/``)."""
    nombres = {n.split("/", 1)[0] for n in t["debe_pasar"]}
    base = raiz / t["origen"]["dir"].lstrip("/")
    out = []
    for p in sorted(base.rglob("*_test.go")):
        texto = p.read_text(errors="replace")
        if any(re.search(rf"^func {re.escape(n)}\(", texto, re.M) for n in nombres):
            out.append(str(p.relative_to(base)))
    return out


# ------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> None:
    import candado_gpu

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    j = sub.add_parser("juguete")
    j.add_argument("--salida", type=pathlib.Path)
    s = sub.add_parser("smith")
    s.add_argument("--filas", type=pathlib.Path, required=True)
    s.add_argument("--lista", type=pathlib.Path)
    s.add_argument("--comando", action="append", default=[],
                   help="REPO=COMANDO de pruebas para ese repositorio")
    s.add_argument("--salida", type=pathlib.Path, required=True)
    v = sub.add_parser("ver")
    v.add_argument("archivo", type=pathlib.Path)
    a = ap.parse_args(argv)
    if a.que == "juguete":
        tareas, fuera = juguete()
        salida = a.salida or candado_gpu.datos() / "t" / "fabrica" / "juguete.json"
        sha = escribir(tareas, salida, {"no_convertidas": fuera})
        print(f"fila fabrica tareas ok {len(tareas)} de juguete en {salida} "
              f"(sha256 {sha[:12]}); parche "
              f"{sum(t['tipo'] == 'parche' for t in tareas)}, respuesta "
              f"{sum(t['tipo'] == 'respuesta' for t in tareas)}; fuera "
              f"{len(fuera)}: {', '.join(fuera)}", flush=True)
    elif a.que == "smith":
        filas = leer_filas(a.filas)
        if a.lista:
            ids = set(json.loads(a.lista.read_text()))
            filas = [f for f in filas if f.get("instance_id") in ids]
        comandos = dict(c.split("=", 1) for c in a.comando)
        tareas = sorted((de_smith(f, comandos) for f in filas), key=lambda t: t["id"])
        sin = [t["id"] for t in tareas if not t["comando"] or not t["lector"]]
        validas = [t for t in tareas if t["comando"] and t["lector"]]
        sha = escribir(validas, a.salida, {"sin_comando_o_lector": sin})
        print(f"fila fabrica tareas {'ok ' if validas else 'MAL'} {len(validas)} de "
              f"SWE-smith en {a.salida} (sha256 {sha[:12]}); sin comando o lector "
              f"{len(sin)}; imágenes {len({t['origen']['imagen'] for t in validas})}",
              flush=True)
    else:
        tareas = cargar(a.archivo)
        por: dict[str, int] = {}
        for t in tareas:
            k = f"{t['tipo']}/{t['lenguaje']}"
            por[k] = por.get(k, 0) + 1
        print(f"fila fabrica tareas ok {len(tareas)} en {a.archivo}: {por}",
              flush=True)


if __name__ == "__main__":
    main()
