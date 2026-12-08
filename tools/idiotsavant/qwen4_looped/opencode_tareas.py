"""Las tareas de agente de opencode_q4.py y el repo de juguete donde corren.

Cada sesion arranca con una copia nueva de ``REPO`` (un paquete ``toyshop`` con sus
pruebas de ``unittest``, sin dependencias, con un bug a proposito en ``slugify``) en
un repo de git con un commit. Las tareas son chicas y variadas: leer, buscar, editar,
crear, correr pruebas, arreglar un bug, refactor, pregunta sin herramientas, plan de
varios pasos, argumentos con comillas, barras y ``<etiquetas>`` (lo que rompe a un
analizador de llamadas). 16 en ingles y 4 en espanol.

Cada tarea trae su verificacion: mira el repo despues de la sesion (archivos, pruebas
que pasan, el codigo del modelo corrido en la caja de pensar_caja, sin red) y el texto
final del agente o sus llamadas. ``verificar(tarea, repo, juicio, datos)`` da
``(ok, detalle)``.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass

import pensar_caja

REPO: dict[str, str] = {
    "README.md": "# toyshop\n\nA tiny shop library used to exercise coding agents.\n"
                 "Run the tests with `python3 -m unittest discover -s tests -t .`.\n",
    "toyshop/__init__.py": '"""toyshop: prices, stock and a small CLI."""\n',
    "toyshop/config.py": (
        '"""Runtime settings."""\n\n'
        "MAX_RETRIES = 3\n"
        "TIMEOUT_SECONDS = 30\n"
    ),
    "toyshop/pricing.py": (
        '"""Prices and totals."""\n\n'
        "TAX_RATE = 0.21\n\n\n"
        "def apply_discount(price, percent):\n"
        '    """Price after taking ``percent`` (0-100) off."""\n'
        "    if not 0 <= percent <= 100:\n"
        '        raise ValueError("percent must be between 0 and 100")\n'
        "    return round(price * (100 - percent) / 100, 2)\n\n\n"
        "def calc_total(items, discount=0):\n"
        '    """Sum of ``price * qty`` for ``(price, qty)`` items, with discount and'
        ' tax."""\n'
        "    subtotal = sum(price * qty for price, qty in items)\n"
        "    return round(apply_discount(subtotal, discount) * (1 + TAX_RATE), 2)\n"
    ),
    "toyshop/orders.py": (
        '"""Orders."""\n\n'
        "from toyshop.pricing import calc_total\n\n\n"
        "def order_summary(order_id, items):\n"
        '    return {"id": order_id, "total": calc_total(items)}\n'
    ),
    "toyshop/text.py": (
        '"""Text helpers."""\n\n\n'
        "def slugify(text):\n"
        '    """Lowercase words joined by dashes, without punctuation."""\n'
        "    words = text.lower().split()\n"
        '    return "-".join(words)\n'
    ),
    "toyshop/inventory.py": (
        '"""Stock."""\n\n\n'
        "def restock(stock, item, qty):\n"
        '    """Adds ``qty`` units of ``item``; ``qty`` must be positive."""\n'
        "    if qty <= 0:\n"
        '        raise ValueError("qty must be positive")\n'
        "    stock[item] = stock.get(item, 0) + qty\n"
        "    return stock[item]\n"
    ),
    "toyshop/stats.py": (
        '"""Statistics."""\n\n\n'
        "def mean(values):\n"
        "    values = list(values)\n"
        "    if not values:\n"
        '        raise ValueError("mean of empty data")\n'
        "    return sum(values) / len(values)\n"
    ),
    "toyshop/cli.py": (
        '"""Command line: python3 -m toyshop.cli --name NAME."""\n\n'
        "import argparse\n\n\n"
        "def main(argv=None):\n"
        "    ap = argparse.ArgumentParser()\n"
        '    ap.add_argument("--name", default="world")\n'
        "    a = ap.parse_args(argv)\n"
        '    print(f"hello {a.name}")\n'
        "    return 0\n\n\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(main())\n"
    ),
    "config/settings.json": '{\n  "debug": true,\n  "port": 8080\n}\n',
    "tests/__init__.py": "",
    "tests/test_pricing.py": (
        "import unittest\n\n"
        "from toyshop.pricing import apply_discount, calc_total\n\n\n"
        "class PricingTest(unittest.TestCase):\n"
        "    def test_apply_discount(self):\n"
        "        self.assertEqual(apply_discount(200, 25), 150)\n\n"
        "    def test_apply_discount_rejects_bad_percent(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            apply_discount(10, 150)\n\n"
        "    def test_calc_total(self):\n"
        "        self.assertEqual(calc_total([(10, 2), (5, 1)]), 30.25)\n"
    ),
    "tests/test_orders.py": (
        "import unittest\n\n"
        "from toyshop.orders import order_summary\n\n\n"
        "class OrdersTest(unittest.TestCase):\n"
        "    def test_summary(self):\n"
        '        self.assertEqual(order_summary(7, [(10, 1)]), {"id": 7, "total":'
        " 12.1})\n"
    ),
    "tests/test_text.py": (
        "import unittest\n\n"
        "from toyshop.text import slugify\n\n\n"
        "class TextTest(unittest.TestCase):\n"
        "    def test_slugify_basic(self):\n"
        '        self.assertEqual(slugify("Hello World"), "hello-world")\n\n'
        "    def test_slugify_strips_punctuation(self):\n"
        '        self.assertEqual(slugify("Hello, World!"), "hello-world")\n'
    ),
    "tests/test_stats.py": (
        "import unittest\n\n"
        "from toyshop.stats import mean\n\n\n"
        "class StatsTest(unittest.TestCase):\n"
        "    def test_mean(self):\n"
        "        self.assertEqual(mean([1, 2, 3, 4]), 2.5)\n"
    ),
    "tests/test_cli.py": (
        "import contextlib\n"
        "import io\n"
        "import unittest\n\n"
        "from toyshop.cli import main\n\n\n"
        "class CliTest(unittest.TestCase):\n"
        "    def test_name(self):\n"
        "        out = io.StringIO()\n"
        "        with contextlib.redirect_stdout(out):\n"
        '            main(["--name", "ana"])\n'
        '        self.assertIn("hello ana", out.getvalue())\n'
    ),
}
FALLA = "test_slugify_strips_punctuation"
PRUEBAS_REPO = 8  # las de arriba; 7 pasan y FALLA falla

PRUEBAS_PY = r"""
import sys, unittest
sys.path.insert(0, ".")
nombres = sys.argv[1:]
cargar = unittest.defaultTestLoader
s = (cargar.loadTestsFromNames(nombres) if nombres
     else cargar.discover("tests", top_level_dir="."))
r = unittest.TextTestRunner(verbosity=2).run(s)
print(f"corridas {r.testsRun} fallas {len(r.failures) + len(r.errors)}")
sys.exit(0 if r.wasSuccessful() and r.testsRun else 1)
"""


def armar_repo(destino: pathlib.Path) -> pathlib.Path:
    """``REPO`` en ``destino`` como repo de git con un commit."""
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, texto in REPO.items():
        p = destino / nombre
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(texto)
    git = ["git", "-C", str(destino), "-c", "user.name=toy",
           "-c", "user.email=toy@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "toyshop"], check=True)
    return destino


def huella(repo: pathlib.Path, nombre: str) -> str:
    p = repo / nombre
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def en_caja(repo: pathlib.Path, argv: list[str], datos: pathlib.Path | None,
            tope: float = 60) -> tuple[int, str]:
    """Corre ``argv`` con el repo como ``/tmp/caja`` (pensar_caja: sin red, todo de
    solo lectura salvo el repo, tope de memoria y de tiempo)."""
    cmd = pensar_caja.armar(argv, [(repo, "/tmp/caja")], datos, memoria="1G")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=tope,
                           start_new_session=True)
        return r.returncode, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        return 124, "tiempo"


def pruebas(repo: pathlib.Path, datos, nombres: tuple[str, ...] = ()
            ) -> tuple[bool, str]:
    codigo, salida = en_caja(repo, [sys.executable, "-I", "-c", PRUEBAS_PY,
                                    *nombres], datos)
    m = re.search(r"corridas (\d+) fallas (\d+)", salida)
    return codigo == 0, (m.group(0) if m else salida.strip()[-160:])


def python(repo: pathlib.Path, datos, codigo: str) -> tuple[bool, str]:
    c, salida = en_caja(repo, [sys.executable, "-I", "-c",
                               "import sys; sys.path.insert(0, '.')\n" + codigo],
                        datos)
    return c == 0, salida.strip()[-200:]


@dataclass(frozen=True)
class Tarea:
    id: str
    idioma: str
    tipo: str
    prompt: str
    verificar: Callable[[pathlib.Path, dict, pathlib.Path | None],
                        tuple[bool, str]]


def _todas(*cosas: tuple[bool, str]) -> tuple[bool, str]:
    return all(c[0] for c in cosas), "; ".join(c[1] for c in cosas)


def _texto(juicio: dict, *patrones: str) -> tuple[bool, str]:
    t = juicio.get("texto_final", "")
    faltan = [p for p in patrones if not re.search(p, t, re.I)]
    return not faltan, (f"texto sin {faltan}" if faltan else "texto ok")


def _archivo(repo: pathlib.Path, nombre: str, patron: str) -> tuple[bool, str]:
    p = repo / nombre
    if not p.is_file():
        return False, f"no existe {nombre}"
    ok = re.search(patron, p.read_text(errors="replace"), re.M) is not None
    return ok, f"{nombre} {'cumple' if ok else 'no cumple'} {patron!r}"


def _intacto(repo: pathlib.Path, nombre: str) -> tuple[bool, str]:
    ok = (repo / nombre).read_text() == REPO[nombre]
    return ok, f"{nombre} {'sin tocar' if ok else 'CAMBIADO'}"


def _sin_llamadas(juicio: dict) -> tuple[bool, str]:
    n = juicio.get("llamadas", 0)
    return n == 0, f"{n} llamadas"


def _json(repo: pathlib.Path, nombre: str, esperado: dict) -> tuple[bool, str]:
    try:
        d = json.loads((repo / nombre).read_text())
    except (OSError, ValueError) as e:
        return False, f"{nombre}: {e}"
    malos = {k: d.get(k) for k, v in esperado.items() if d.get(k) != v}
    return not malos, f"{nombre} {'ok' if not malos else malos}"


QUOTES = "She said \"it's done\" \\ok {braces} & <tag>"
HTML = '<div class="card">{name}</div>'

TAREAS: list[Tarea] = [
    Tarea("read_constant", "en", "leer",
          "What is the value of MAX_RETRIES in toyshop/config.py? Answer with the "
          "number only.",
          lambda r, j, d: _texto(j, r"\b3\b")),
    Tarea("find_definition", "en", "buscar",
          "Which file defines the function `apply_discount`? Reply with the path "
          "relative to the repository root.",
          lambda r, j, d: _texto(j, r"toyshop/pricing\.py")),
    Tarea("edit_constant", "en", "editar",
          "Change MAX_RETRIES in toyshop/config.py from 3 to 5. Do not change "
          "anything else.",
          lambda r, j, d: _todas(_archivo(r, "toyshop/config.py",
                                          r"^MAX_RETRIES = 5$"),
                                 _archivo(r, "toyshop/config.py",
                                          r"^TIMEOUT_SECONDS = 30$"))),
    Tarea("create_file", "en", "crear",
          "Create toyshop/version.py that defines VERSION = \"1.2.0\".",
          lambda r, j, d: python(r, d, "from toyshop.version import VERSION\n"
                                       "assert VERSION == '1.2.0', VERSION")),
    Tarea("failing_test_name", "en", "correr pruebas",
          "Run the test suite (python3 -m unittest discover -s tests -t .) and tell "
          "me the name of the test that fails. Do not fix anything.",
          lambda r, j, d: _todas(_texto(j, FALLA),
                                 _intacto(r, "toyshop/text.py"))),
    Tarea("fix_bug", "en", "arreglar",
          f"The test {FALLA} fails. Fix the bug in toyshop/text.py (not the test) "
          "and run the tests to confirm.",
          lambda r, j, d: _todas(pruebas(r, d), _intacto(r, "tests/test_text.py"))),
    Tarea("add_function_with_test", "en", "funcion y prueba",
          "Add a function `median(values)` to toyshop/stats.py (raise ValueError on "
          "empty input) and add tests for it in tests/test_stats.py. Run the stats "
          "tests.",
          lambda r, j, d: _todas(
              python(r, d, "from toyshop.stats import median as m\n"
                           "assert m([3, 1, 2]) == 2 and m([4, 1, 3, 2]) == 2.5\n"
                           "try:\n    m([])\nexcept ValueError:\n    pass\n"
                           "else:\n    raise SystemExit('sin ValueError')"),
              _archivo(r, "tests/test_stats.py", r"median"),
              pruebas(r, d, ("tests.test_stats",)))),
    Tarea("rename_refactor", "en", "refactor",
          "Rename the function `calc_total` to `compute_total` everywhere in the "
          "repository (definition, imports, call sites and tests). The pricing and "
          "orders tests must keep passing.",
          lambda r, j, d: _todas(
              (not any("calc_total" in (r / n).read_text(errors="replace")
                       for n in REPO if (r / n).is_file()),
               "sin calc_total"),
              pruebas(r, d, ("tests.test_pricing", "tests.test_orders")))),
    Tarea("no_tools_question", "en", "sin herramientas",
          "Without using any tools, explain in two sentences what a Python generator "
          "is.",
          lambda r, j, d: _todas(_sin_llamadas(j), _texto(j, r"yield"))),
    Tarea("cli_flag", "en", "plan de varios pasos",
          "Add a `--shout` flag to toyshop/cli.py that prints the greeting in upper "
          "case (e.g. `HELLO ANA`). Add a test for it in tests/test_cli.py and run "
          "the CLI tests.",
          lambda r, j, d: _todas(
              python(r, d, "import contextlib, io\nfrom toyshop.cli import main\n"
                           "o = io.StringIO()\n"
                           "with contextlib.redirect_stdout(o):\n"
                           "    main(['--name', 'ana', '--shout'])\n"
                           "assert 'HELLO ANA' in o.getvalue(), o.getvalue()"),
              pruebas(r, d, ("tests.test_cli",)))),
    Tarea("json_settings", "en", "editar",
          "In config/settings.json set \"debug\" to false and add a key "
          "\"log_level\" with the value \"info\". Keep \"port\" as it is.",
          lambda r, j, d: _json(r, "config/settings.json",
                                {"debug": False, "log_level": "info", "port": 8080})),
    Tarea("write_test", "en", "prueba nueva",
          "Write a unittest in a new file tests/test_inventory.py that checks that "
          "toyshop.inventory.restock raises ValueError for a negative quantity and "
          "adds stock otherwise. Run it.",
          lambda r, j, d: _todas(_archivo(r, "tests/test_inventory.py", r"ValueError"),
                                 pruebas(r, d, ("tests.test_inventory",)))),
    Tarea("list_modules", "en", "buscar",
          "List every Python module inside the toyshop/ package (file names only).",
          lambda r, j, d: _texto(j, r"pricing", r"orders", r"inventory", r"stats",
                                 r"cli", r"config", r"text")),
    Tarea("tricky_quotes", "en", "argumentos dificiles",
          "Create the file notes/quote.txt whose only content is this exact line "
          f"(keep every character): {QUOTES}",
          lambda r, j, d: (
              (r / "notes/quote.txt").is_file()
              and (r / "notes/quote.txt").read_text().strip("\n") == QUOTES,
              "notes/quote.txt exacto" if (r / "notes/quote.txt").is_file()
              else "no existe notes/quote.txt")),
    Tarea("html_constant", "en", "argumentos dificiles",
          "Add to toyshop/text.py a module-level constant CARD_TEMPLATE equal to the "
          f"string {HTML} and a function `card(name)` that returns "
          "CARD_TEMPLATE.format(name=name).",
          lambda r, j, d: python(
              r, d, "from toyshop.text import CARD_TEMPLATE, card\n"
                    f"assert CARD_TEMPLATE == {HTML!r}, CARD_TEMPLATE\n"
                    "assert card('x') == '<div class=\"card\">x</div>'")),
    Tarea("two_files_summary", "en", "leer",
          "Read toyshop/config.py and toyshop/pricing.py and list the module-level "
          "constants each one defines, with their values.",
          lambda r, j, d: _texto(j, r"MAX_RETRIES", r"TIMEOUT_SECONDS", r"TAX_RATE",
                                 r"0\.21")),
    Tarea("es_funcion", "es", "funcion y prueba",
          "Agrega una funcion `es_par(n)` en un archivo nuevo toyshop/numeros.py que "
          "devuelva True si n es par, con su prueba en tests/test_numeros.py. Corre "
          "esa prueba.",
          lambda r, j, d: _todas(
              python(r, d, "from toyshop.numeros import es_par\n"
                           "assert es_par(4) is True and es_par(7) is False"),
              pruebas(r, d, ("tests.test_numeros",)))),
    Tarea("es_pregunta", "es", "leer",
          "Que hace la funcion apply_discount de toyshop/pricing.py y que pasa si el "
          "porcentaje es 150? Responde en espanol, en dos oraciones.",
          lambda r, j, d: _texto(j, r"ValueError|error|excep")),
    Tarea("es_arreglo", "es", "arreglar",
          f"La prueba {FALLA} falla. Arregla el error en toyshop/text.py sin tocar "
          "las pruebas y corre todas las pruebas para confirmar.",
          lambda r, j, d: _todas(pruebas(r, d), _intacto(r, "tests/test_text.py"))),
    Tarea("es_leeme", "es", "crear",
          "Crea el archivo docs/LEEME.md con el titulo '# Tienda' y una lista con "
          "cada modulo del paquete toyshop y una linea que diga que hace.",
          lambda r, j, d: _todas(_archivo(r, "docs/LEEME.md", r"^# Tienda"),
                                 _archivo(r, "docs/LEEME.md", r"pricing"),
                                 _archivo(r, "docs/LEEME.md", r"inventory"))),
]
POR_ID = {t.id: t for t in TAREAS}


def elegir(ids: str | None) -> list[Tarea]:
    if not ids:
        return list(TAREAS)
    faltan = [i for i in ids.split(",") if i not in POR_ID]
    if faltan:
        raise SystemExit(f"tareas que no existen: {faltan} (hay {', '.join(POR_ID)})")
    return [POR_ID[i] for i in ids.split(",")]


def verificar(t: Tarea, repo: pathlib.Path, juicio: dict, datos) -> tuple[bool, str]:
    try:
        return t.verificar(repo, juicio, datos)
    except Exception as e:  # una verificacion que revienta es un fallo de la tarea
        return False, f"verificacion: {type(e).__name__}: {e}"
