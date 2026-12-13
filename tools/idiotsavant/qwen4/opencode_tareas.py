"""Las tareas de agente de opencode_q4.py y el repo de juguete donde corren.

Cada sesion arranca con una copia nueva de su repo de juguete en un repo de git con
un commit: ``REPO`` (un paquete ``toyshop`` con sus pruebas de ``unittest``, sin
dependencias, en verde) o ``TIENDITA`` (una pagina de tienda en HTML + CSS + JS sin
dependencias, con pruebas de ``node --test``, en verde). El bug de ``slugify``
(``BUG``) se siembra solo en las tareas de encontrarlo o arreglarlo. Las tareas son
chicas y variadas: leer, buscar, editar, crear, correr pruebas, arreglar un bug,
refactor, pregunta sin herramientas, plan de varios pasos, argumentos con comillas,
barras y ``<etiquetas>`` (lo que rompe a un analizador de llamadas), y cuatro de
aplicacion web chica (pagina nueva de 3 archivos, componente, cambio en 4 archivos,
explorar y cambiar). 19 en ingles y 5 en espanol.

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
        '"""Text helpers."""\n\n'
        "import re\n\n\n"
        "def slugify(text):\n"
        '    """Lowercase words joined by dashes, without punctuation."""\n'
        '    words = re.findall(r"[a-z0-9]+", text.lower())\n'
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
PRUEBAS_REPO = 8  # las de arriba; todas pasan
# El bug de slugify, sembrado solo en las tareas de encontrarlo o arreglarlo: con
# esto FALLA falla y las otras 7 pasan.
TEXTO_CON_BUG = (
    '"""Text helpers."""\n\n\n'
    "def slugify(text):\n"
    '    """Lowercase words joined by dashes, without punctuation."""\n'
    "    words = text.lower().split()\n"
    '    return "-".join(words)\n'
)
BUG = (("toyshop/text.py", TEXTO_CON_BUG),)

# ------------------------------------------------------------ tiendita
# Una pagina de tienda chica: HTML + CSS + JS sin dependencias ni build. La logica
# (js/*.js) corre en el navegador (globales en window) y en Node (module.exports),
# y se prueba con el corredor de Node: node --test tests/.
_JS_PIE = ('  if (typeof module !== "undefined") module.exports = api;\n'
           "  else window.{g} = api;\n"
           "})();\n")
TIENDITA: dict[str, str] = {
    "README.md": (
        "# tiendita\n\n"
        "A tiny static shop page: plain HTML, CSS and JavaScript, no dependencies "
        "and no build step.\nOpen `index.html` in a browser.\n\n"
        "The logic lives in `js/` (each file works in the browser and in Node).\n"
        "Run the tests with Node's built-in runner: `node --test tests/`.\n"
    ),
    "index.html": (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>tiendita</title>\n"
        '  <link rel="stylesheet" href="css/style.css">\n'
        "</head>\n"
        "<body>\n"
        "  <header>\n"
        "    <h1>tiendita</h1>\n"
        '    <span id="cart-count">0</span>\n'
        "  </header>\n"
        "  <main>\n"
        '    <ul id="product-list"></ul>\n'
        '    <p>Total: <span id="cart-total">$0.00</span></p>\n'
        "  </main>\n"
        "  <footer>\n"
        "    <p>tiendita, a toy shop.</p>\n"
        "  </footer>\n"
        '  <script src="js/config.js"></script>\n'
        '  <script src="js/products.js"></script>\n'
        '  <script src="js/cart.js"></script>\n'
        '  <script src="js/app.js"></script>\n'
        "</body>\n"
        "</html>\n"
    ),
    "css/style.css": (
        "body { font-family: sans-serif; margin: 0; }\n"
        "header { display: flex; justify-content: space-between; padding: 1rem; "
        "background: #234; color: #fff; }\n"
        "#product-list { list-style: none; padding: 1rem; }\n"
        "#product-list li { display: flex; gap: 1rem; padding: 0.5rem 0; }\n"
        "footer { padding: 1rem; color: #666; }\n"
    ),
    "js/config.js": (
        "/** Shop settings, shared by the page and the Node tests. */\n"
        "(function () {\n"
        "  const api = {\n"
        "    SHIPPING_CENTS: 500,\n"
        "  };\n"
        + _JS_PIE.replace("{g}", "Config")
    ),
    "js/products.js": (
        "/** Product catalogue and price formatting. */\n"
        "(function () {\n"
        "  const PRODUCTS = [\n"
        '    { id: "mug", name: "Mug", priceCents: 1250 },\n'
        '    { id: "tee", name: "T-shirt", priceCents: 1999 },\n'
        '    { id: "cap", name: "Cap", priceCents: 1500 },\n'
        "  ];\n\n"
        "  /** Price in cents as text, e.g. 1250 -> \"$12.50\". */\n"
        "  function formatPrice(cents) {\n"
        '    return "$" + (cents / 100).toFixed(2);\n'
        "  }\n\n"
        "  const api = { PRODUCTS, formatPrice };\n"
        + _JS_PIE.replace("{g}", "Products")
    ),
    "js/cart.js": (
        "/** The cart: items, subtotal, shipping and total, all in cents. */\n"
        "(function () {\n"
        "  const config = typeof module !== \"undefined\"\n"
        "    ? require(\"./config.js\") : window.Config;\n\n"
        "  /** New cart with ``qty`` more units of ``id`` (qty must be positive). */\n"
        "  function addItem(cart, id, qty) {\n"
        "    if (!(qty > 0)) throw new RangeError(\"qty must be positive\");\n"
        "    return { ...cart, [id]: (cart[id] || 0) + qty };\n"
        "  }\n\n"
        "  function subtotal(cart, products) {\n"
        "    return products.reduce((s, p) => s + (cart[p.id] || 0) * p.priceCents,"
        " 0);\n"
        "  }\n\n"
        "  function shippingFor(subtotalCents) {\n"
        "    return subtotalCents > 0 ? config.SHIPPING_CENTS : 0;\n"
        "  }\n\n"
        "  function cartTotal(cart, products) {\n"
        "    const s = subtotal(cart, products);\n"
        "    return s + shippingFor(s);\n"
        "  }\n\n"
        "  const api = { addItem, subtotal, shippingFor, cartTotal };\n"
        + _JS_PIE.replace("{g}", "Cart")
    ),
    "js/app.js": (
        "/** Page glue: renders the products and keeps the cart badge and total. */\n"
        "(function () {\n"
        "  let cart = {};\n"
        "  const list = document.getElementById(\"product-list\");\n"
        "  for (const p of window.Products.PRODUCTS) {\n"
        "    const li = document.createElement(\"li\");\n"
        "    li.textContent = p.name + \" \" + window.Products.formatPrice("
        "p.priceCents);\n"
        "    const b = document.createElement(\"button\");\n"
        "    b.textContent = \"Add\";\n"
        "    b.onclick = () => {\n"
        "      cart = window.Cart.addItem(cart, p.id, 1);\n"
        "      const n = Object.values(cart).reduce((a, x) => a + x, 0);\n"
        "      document.getElementById(\"cart-count\").textContent = n;\n"
        "      document.getElementById(\"cart-total\").textContent =\n"
        "        window.Products.formatPrice(window.Cart.cartTotal(cart, "
        "window.Products.PRODUCTS));\n"
        "    };\n"
        "    li.appendChild(b);\n"
        "    list.appendChild(li);\n"
        "  }\n"
        "})();\n"
    ),
    "tests/cart.test.js": (
        "const test = require(\"node:test\");\n"
        "const assert = require(\"node:assert\");\n"
        "const { addItem, subtotal, cartTotal } = require(\"../js/cart.js\");\n"
        "const { PRODUCTS } = require(\"../js/products.js\");\n\n"
        "test(\"addItem accumulates\", () => {\n"
        "  assert.deepStrictEqual(addItem(addItem({}, \"mug\", 1), \"mug\", 2), "
        "{ mug: 3 });\n"
        "});\n\n"
        "test(\"addItem rejects zero\", () => {\n"
        "  assert.throws(() => addItem({}, \"mug\", 0), RangeError);\n"
        "});\n\n"
        "test(\"subtotal and total\", () => {\n"
        "  const cart = { mug: 2 };\n"
        "  assert.strictEqual(subtotal(cart, PRODUCTS), 2500);\n"
        "  assert.strictEqual(cartTotal(cart, PRODUCTS), 3000);\n"
        "});\n\n"
        "test(\"empty cart costs nothing\", () => {\n"
        "  assert.strictEqual(cartTotal({}, PRODUCTS), 0);\n"
        "});\n"
    ),
    "tests/products.test.js": (
        "const test = require(\"node:test\");\n"
        "const assert = require(\"node:assert\");\n"
        "const { formatPrice } = require(\"../js/products.js\");\n\n"
        "test(\"formatPrice\", () => {\n"
        "  assert.strictEqual(formatPrice(1250), \"$12.50\");\n"
        "});\n"
    ),
}
PRUEBAS_TIENDITA = 5
REPOS = {"toyshop": REPO, "tiendita": TIENDITA}
NODE = "/usr/bin/node"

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


def base(tarea: Tarea | None = None) -> dict[str, str]:
    """Los archivos con que arranca el repo de ``tarea`` (su repo de juguete con lo
    que siembra); sin tarea, ``REPO``."""
    if tarea is None:
        return dict(REPO)
    return {**REPOS[tarea.repo], **dict(tarea.siembra)}


def armar_repo(destino: pathlib.Path, tarea: Tarea | None = None
               ) -> pathlib.Path:
    """El repo de ``tarea`` (``base``) en ``destino`` como repo de git con un
    commit."""
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, texto in base(tarea).items():
        p = destino / nombre
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(texto, bytes):  # p. ej. la imagen de la caja de evaluacion
            p.write_bytes(texto)
        else:
            p.write_text(texto)
    git = ["git", "-C", str(destino), "-c", "user.name=toy",
           "-c", "user.email=toy@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m",
                    tarea.repo if tarea else "toyshop"], check=True)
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


def pruebas_js(repo: pathlib.Path, datos) -> tuple[bool, str]:
    """``node --test tests/`` en la caja: (todas pasan y hay alguna, ``pasan N
    fallan M``)."""
    codigo, salida = en_caja(repo, [NODE, "--test", "tests/"], datos)
    p = re.search(r"^# pass (\d+)", salida, re.M)
    f = re.search(r"^# fail (\d+)", salida, re.M)
    if not (p and f):
        return False, salida.strip()[-160:]
    return (codigo == 0 and int(p.group(1)) > 0 and f.group(1) == "0",
            f"pasan {p.group(1)} fallan {f.group(1)}")


def node(repo: pathlib.Path, datos, codigo: str) -> tuple[bool, str]:
    """``codigo`` con ``node -e`` desde la raiz del repo (``require("./js/...")``)."""
    c, salida = en_caja(repo, [NODE, "-e", codigo], datos)
    return c == 0, salida.strip()[-200:] or "node ok"


@dataclass(frozen=True)
class Tarea:
    id: str
    idioma: str
    tipo: str
    prompt: str
    verificar: Callable[[pathlib.Path, dict, pathlib.Path | None],
                        tuple[bool, str]]
    repo: str = "toyshop"
    siembra: tuple[tuple[str, str], ...] = ()
    # Agente de opencode de la tarea; None: el de --agente (evaluacion/opencode).
    agente: str | None = None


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


def _intacto(repo: pathlib.Path, nombre: str, texto: str | None = None
             ) -> tuple[bool, str]:
    """``nombre`` igual a ``texto`` (por defecto, el de ``REPO``)."""
    p = repo / nombre
    ok = p.is_file() and p.read_text() == (REPO[nombre] if texto is None
                                           else texto)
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


def _formulario_al_pie(repo: pathlib.Path) -> tuple[bool, str]:
    """index.html con ``<form id="newsletter">`` adentro del ``<footer>``, con un
    input de email con nombre y requerido, y un boton de enviar."""
    p = repo / "index.html"
    if not p.is_file():
        return False, "no existe index.html"
    pie = re.search(r"<footer\b.*?</footer>", p.read_text(errors="replace"), re.S)
    form = pie and re.search(r"<form\b[^>]*\bid=\"newsletter\"[^>]*>.*?</form>",
                             pie.group(0), re.S)
    if not form:
        return False, "sin <form id=\"newsletter\"> en el <footer>"
    f = form.group(0)
    entrada = re.search(r"<input\b[^>]*>", f) and [
        x for x in re.findall(r"<input\b[^>]*>", f) if 'type="email"' in x]
    bien = bool(entrada) and 'name="email"' in entrada[0] and \
        "required" in entrada[0] and re.search(
            r"<button\b|type=\"submit\"", f) is not None
    return bien, f"formulario al pie {'completo' if bien else 'incompleto'}"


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
                                 _intacto(r, "toyshop/text.py", TEXTO_CON_BUG)),
          siembra=BUG),
    Tarea("fix_bug", "en", "arreglar",
          f"The test {FALLA} fails. Fix the bug in toyshop/text.py (not the test) "
          "and run the tests to confirm.",
          lambda r, j, d: _todas(pruebas(r, d), _intacto(r, "tests/test_text.py")),
          siembra=BUG),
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
          lambda r, j, d: _todas(pruebas(r, d), _intacto(r, "tests/test_text.py")),
          siembra=BUG),
    Tarea("es_leeme", "es", "crear",
          "Crea el archivo docs/LEEME.md con el titulo '# Tienda' y una lista con "
          "cada modulo del paquete toyshop y una linea que diga que hace.",
          lambda r, j, d: _todas(_archivo(r, "docs/LEEME.md", r"^# Tienda"),
                                 _archivo(r, "docs/LEEME.md", r"pricing"),
                                 _archivo(r, "docs/LEEME.md", r"inventory"))),
    # tiendita: aplicacion web chica (para lo que esta afinado el arnes del dueno)
    Tarea("web_about_page", "en", "web: pagina nueva, 3 archivos",
          "Add an About page to this shop. Create about.html (it must link "
          "css/about.css, load js/about.js and have an element with id \"team\"), "
          "css/about.css with a style for the class .about-hero, and js/about.js, "
          "written like the other files in js/, exporting a function teamMembers() "
          "that returns at least 3 objects with a name and a role. Do not change "
          "the existing files.",
          lambda r, j, d: _todas(
              _archivo(r, "about.html", r'href="css/about\.css"'),
              _archivo(r, "about.html", r'src="js/about\.js"'),
              _archivo(r, "about.html", r'id="team"'),
              _archivo(r, "css/about.css", r"\.about-hero\s*\{"),
              node(r, d, "const t = require('./js/about.js').teamMembers();\n"
                         "if (!(Array.isArray(t) && t.length >= 3 && "
                         "t.every(m => m.name && m.role))) process.exit(1);"),
              _intacto(r, "index.html", TIENDITA["index.html"]),
              _intacto(r, "css/style.css", TIENDITA["css/style.css"])),
          repo="tiendita"),
    Tarea("web_newsletter", "en", "web: componente en una pagina",
          "Add a newsletter signup to the footer of index.html: a form with id "
          "\"newsletter\" containing an email input (type=\"email\", name=\"email\", "
          "required) and a submit button. Style it in css/style.css with rules for "
          "#newsletter. Do not touch the JavaScript files.",
          lambda r, j, d: _todas(
              _formulario_al_pie(r),
              _archivo(r, "css/style.css", r"#newsletter[^{]*\{"),
              *(_intacto(r, n, TIENDITA[n]) for n in TIENDITA
                if n.startswith("js/")),
              pruebas_js(r, d)),
          repo="tiendita"),
    Tarea("web_currency", "en", "web: cambio en 4 archivos",
          "Add a currency setting to the shop. In js/config.js add CURRENCY with "
          "the value \"EUR\"; make formatPrice in js/products.js use it (prefix "
          "\"€\" for EUR and \"$\" for USD, e.g. 1250 -> \"€12.50\"); show the "
          "currency code in index.html in a <span id=\"currency\"></span> inside "
          "the header, filled in by js/app.js; and update tests/products.test.js "
          "for the new format. Run the tests.",
          lambda r, j, d: _todas(
              node(r, d, "const c = require('./js/config.js');\n"
                         "const p = require('./js/products.js');\n"
                         "if (c.CURRENCY !== 'EUR') process.exit(1);\n"
                         "if (p.formatPrice(1250) !== '€12.50') "
                         "{ console.log(p.formatPrice(1250)); process.exit(1); }"),
              _archivo(r, "index.html", r'id="currency"'),
              _archivo(r, "js/app.js", r"currency|CURRENCY"),
              _archivo(r, "tests/products.test.js", "€"),
              pruebas_js(r, d)),
          repo="tiendita"),
    Tarea("es_envio", "es", "web: explorar y cambiar",
          "En la tiendita, ¿dónde se calcula el costo de envío? Encontralo y "
          "cambialo para que los pedidos con subtotal de $50.00 o más tengan envío "
          "gratis; los demás siguen pagando lo mismo que ahora. Agregá una prueba y "
          "corré las pruebas.",
          lambda r, j, d: _todas(
              node(r, d, "const c = require('./js/cart.js');\n"
                         "const { PRODUCTS } = require('./js/products.js');\n"
                         "const ok = c.shippingFor(4999) === 500 && "
                         "c.shippingFor(5000) === 0 && c.shippingFor(0) === 0 && "
                         "c.cartTotal({ tee: 3 }, PRODUCTS) === 5997 && "
                         "c.cartTotal({ mug: 1 }, PRODUCTS) === 1750;\n"
                         "if (!ok) process.exit(1);"),
              pruebas_js(r, d)),
          repo="tiendita"),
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
