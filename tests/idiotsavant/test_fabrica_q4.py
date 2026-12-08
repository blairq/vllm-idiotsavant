# SPDX-License-Identifier: Apache-2.0
"""The trajectory factory on CPU: tasks, judge, runner and exporter.

What it guarantees
------------------
* Task format: the 24 toy tasks of opencode_tareas.py convert (23; ``write_test`` is
  left out with its reason), SWE-smith rows convert to the same format, and the
  files are deterministic.
* Judge: the agent patch is split (test files dropped or forbidden), an empty patch
  or one that edits tests is unresolved, resolved needs every FAIL_TO_PASS and every
  PASS_TO_PASS test to pass; every toy patch task fails on its starting state and
  passes with its reference solution twice; a test that flips between the two control
  runs is reported as flaky. Readers for pytest, ``go test -v`` and TAP.
* Image path without images: a root assembled from the host's ``/usr`` stands in for
  an exported image; the judge runs ``go test`` in a box whose ``/`` is that root,
  and the real opencode runs in the nested box (the image root, the relay of the
  outer box) and its patch resolves the task.
* Runner: a real opencode attempt against a stub server, in the sandbox, leaves
  ``intento.json``, ``pedidos.jsonl`` outside the mounted folder, ``parche.diff`` and a
  ``juicio.json`` that resolves.
* Exporter: one trajectory per agent (orchestrator and subagent linked by
  ``meta.padre`` and the call id), weight 0 on broken calls, tool errors (not shell),
  leaks, rewritten turns and echoes of the private guide, the guide removed from the
  record, windows that never split an assistant+tool block and train each turn once,
  selection of the passing attempts with fewest requests, byte-identical output, and
  records that ajuste_datos_q4.py (branch ``claude/qwen4-ajuste``) encodes.
* Rewriting with a plan (fabrica_rsr_q4.py): the ``reintento`` harness continues
  the same opencode session after a failed verdict and resolves in round two, or
  stops at the round and time caps, and the model never receives hidden test names,
  contents or judge output; its export drops the control message and zero-weights
  the failed round. Plans that leak (hidden test content or names, unknown tools,
  bad schema) are rejected by the deterministic checks, and the reviewer, that only
  sees the statement and the plan, rejects leaks and any non-strict answer. The
  guided rerun gets the plan, is judged, and its export never carries it (a
  trajectory whose visible text cites the plan is dropped; reasoning citations are
  counted). Stages resume after a cut without repeating requests, the harness
  measurement counts normal / retry / both, and the estimate reads recorded
  session times.

Runs through the panel: ``lanzar_q4.py pruebas test_fabrica_q4.py --cpu --fondo``.
"""

import importlib.util
import json
import pathlib
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

AQUI = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(AQUI))

import fabrica_correr_q4 as FC  # noqa: E402
import fabrica_exportar_q4 as FE  # noqa: E402
import fabrica_juez_q4 as FJ  # noqa: E402
import fabrica_rsr_q4 as FR  # noqa: E402
import fabrica_tareas_q4 as FT  # noqa: E402
import opencode_q4 as oq  # noqa: E402
from opencode_red import leer_jsonl  # noqa: E402

caja = pytest.mark.skipif(
    shutil.which("bwrap") is None or shutil.which("systemd-run") is None,
    reason="no bwrap or systemd-run")
con_opencode = pytest.mark.skipif(not oq.OPENCODE.is_file(),
                                  reason=f"no opencode at {oq.OPENCODE}")
con_go = pytest.mark.skipif(shutil.which("go") is None, reason="no go")

TOY = {
    "$schema": "https://opencode.ai/config.json",
    "model": "p_main/qwen",
    "provider": {
        "p_main": {"npm": "@ai-sdk/openai-compatible",
                   "options": {"baseURL": "http://127.0.0.1:9/v1",
                               "apiKey": "toy-key-000000",
                               "extraBody": {"chat_template_kwargs": {
                                   "enable_thinking": True,
                                   "reasoning_effort": "medium"},
                                   "temperature": 0.35, "top_p": 0.95,
                                   "top_k": 20, "max_tokens": 4096}},
                   "models": {"qwen": {}}},
        "p_low": {"npm": "@ai-sdk/openai-compatible",
                  "options": {"baseURL": "http://127.0.0.1:9/v1",
                              "apiKey": "toy-key-000000",
                              "extraBody": {"chat_template_kwargs": {
                                  "enable_thinking": True,
                                  "reasoning_effort": "low"}}},
                  "models": {"qwen": {}}},
    },
    "agent": {
        "build": {"mode": "primary", "model": "p_main/qwen", "steps": 20,
                  "prompt": "You are a careful coding agent."},
        "agi_mini_coder": {"mode": "subagent", "model": "p_low/qwen",
                           "description": "Implements one assigned file.",
                           "tools": {"task": False, "webfetch": False},
                           "prompt": "You are the mini coder."},
    },
}


def _config(tmp_path) -> dict:
    origen = tmp_path / "owner.jsonc"
    origen.write_text(json.dumps(TOY))
    texto, _ = oq.escribir_config(origen, tmp_path / "derivada.jsonc", oq.PUERTO,
                                  "q4", "dueño")
    return json.loads(oq.sin_comentarios(texto))


# ------------------------------------------------------------ tasks

def test_toy_adapter_converts_all_but_write_test(tmp_path):
    tareas, fuera = FT.juguete()
    assert set(fuera) == {"write_test"}
    assert len(tareas) == 23
    assert sum(t["tipo"] == "parche" for t in tareas) == 16
    assert all(FT.revisar(t) == [] for t in tareas)
    a = FT.escribir(tareas, tmp_path / "a.json")
    b = FT.escribir(FT.juguete()[0], tmp_path / "b.json")
    assert a == b
    assert [t["id"] for t in FT.cargar(tmp_path / "a.json")] == \
        [t["id"] for t in tareas]
    print(f"fila fabrica tareas juguete ok {len(tareas)} (sha256 {a[:12]}); fuera "
          f"{fuera}")


def test_test_path_rules():
    assert FT.es_prueba("tests/x.py", "py") and FT.es_prueba("a/test_b.py", "py")
    assert FT.es_prueba("a/b_test.py", "py") and FT.es_prueba("conftest.py", "py")
    assert not FT.es_prueba("pkg/latest.py", "py")
    assert FT.es_prueba("x_test.go", "go") and FT.es_prueba("testdata/a", "go")
    assert not FT.es_prueba("x.go", "go")
    assert FT.es_prueba("src/a.test.ts", "ts") and FT.es_prueba("__tests__/a", "ts")
    assert not FT.es_prueba("src/a.ts", "ts")


def test_smith_rows_convert(tmp_path):
    filas = [
        {"instance_id": "o__r.1.lm__a", "repo": "o/r", "image_name": "img.py:1",
         "patch": "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n",
         "FAIL_TO_PASS": json.dumps(["tests/test_m.py::test_a"]),
         "PASS_TO_PASS": ["tests/test_n.py::test_b"],
         "problem_statement": "Fix m."},
        {"instance_id": "g__c.2.lm__b", "repo": "g/c", "image_name": "img.go:1",
         "patch": "diff --git a/c.go b/c.go\n--- a/c.go\n+++ b/c.go\n",
         "FAIL_TO_PASS": ["TestAdd/sub"], "PASS_TO_PASS": [],
         "problem_statement": "Fix c."},
    ]
    entrada = tmp_path / "filas.jsonl"
    entrada.write_text("".join(json.dumps(f) + "\n" for f in filas))
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist([filas[0]]), tmp_path / "f.parquet")
    assert FT.leer_filas(tmp_path / "f.parquet")[0]["instance_id"] == "o__r.1.lm__a"
    py, go = [FT.de_smith(f, {}) for f in FT.leer_filas(entrada)]
    assert py["lenguaje"] == "py" and py["ocultar"] == ["tests/test_m.py"]
    assert py["comando"].startswith("pytest") and py["lector"] == "pytest"
    assert py["control"] == {"revertir_inicio": True}
    assert py["debe_pasar"] == ["tests/test_m.py::test_a"]
    assert go["lenguaje"] == "go" and go["lector"] == "go" and go["ocultar_go"]
    assert FT.revisar(py) == [] and FT.revisar(go) == []
    raiz = tmp_path / "rootfs"
    (raiz / "testbed/sub").mkdir(parents=True)
    (raiz / "testbed/sub/a_test.go").write_text("package c\n\nfunc TestAdd(t) {}\n")
    (raiz / "testbed/b_test.go").write_text("package c\n\nfunc TestOther(t) {}\n")
    assert FT.ocultar_go(go, raiz) == ["sub/a_test.go"]


# ------------------------------------------------------------ judge, pure

DIFF = (
    "diff --git a/src/m.py b/src/m.py\nindex 1..2 100644\n--- a/src/m.py\n"
    "+++ b/src/m.py\n@@ -1 +1 @@\n-a\n+b\n"
    "diff --git a/tests/test_new.py b/tests/test_new.py\nnew file mode 100644\n"
    "--- /dev/null\n+++ b/tests/test_new.py\n@@ -0,0 +1 @@\n+x\n"
    "diff --git a/tests/test_m.py b/tests/test_m.py\n--- a/tests/test_m.py\n"
    "+++ b/tests/test_m.py\n@@ -1 +1 @@\n-c\n+d\n"
    'diff --git "a/src/\\303\\261.py" "b/src/\\303\\261.py"\nnew file mode 100644\n'
    '--- /dev/null\n+++ "b/src/\\303\\261.py"\n@@ -0,0 +1 @@\n+y\n')


def test_patch_split_by_test_files():
    t = {"lenguaje": "py", "ocultar": [], "pruebas_juez": {}}
    s = FJ.secciones(DIFF)
    assert [x["nuevo"] for x in s] == ["src/m.py", "tests/test_new.py",
                                       "tests/test_m.py", "src/ñ.py"]
    p = FJ.partir(DIFF, {**t, "pruebas": "prohibidas"})
    assert p["descartadas"] == ["tests/test_new.py"]
    assert p["tocadas"] == ["tests/test_m.py"]
    assert "src/m.py" in p["parche"] and "\\303\\261" in p["parche"]
    assert "tests/" not in p["parche"]
    q = FJ.partir(DIFF, {**t, "pruebas": "propias"})
    assert q["tocadas"] == [] and q["descartadas"] == ["tests/test_new.py",
                                                       "tests/test_m.py"]
    with pytest.raises(ValueError):
        FJ.secciones("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n")


PYTEST_OUT = """tests/a.py::T::test_x PASSED                                    [ 50%]
tests/a.py::test_y FAILED                                         [100%]
=========================== short test summary info ============================
PASSED tests/a.py::T::test_x
FAILED tests/a.py::test_y - AssertionError: no
ERROR tests/b.py
"""
GO_OUT = """=== RUN   TestAdd
--- FAIL: TestAdd (0.00s)
=== RUN   TestOther
=== RUN   TestOther/sub
    --- PASS: TestOther/sub (0.00s)
--- PASS: TestOther (0.00s)
--- SKIP: TestSkip (0.00s)
FAIL
"""
TAP_OUT = """TAP version 13
# Subtest: group
    # Subtest: inner one
    ok 1 - inner one
      ---
      duration_ms: 0.1
      ...
    1..1
ok 1 - group
not ok 2 - top \\# two
ok 3 - skipped # SKIP
1..3
"""


def test_readers():
    assert FJ.lector_pytest(PYTEST_OUT) == {"tests/a.py::T::test_x": "PASSED",
                                            "tests/a.py::test_y": "FAILED"}
    assert FJ.lector_go(GO_OUT) == {"TestAdd": "FAILED", "TestOther/sub": "PASSED",
                                    "TestOther": "PASSED", "TestSkip": "SKIPPED"}
    assert FJ.lector_tap(TAP_OUT) == {"group > inner one": "PASSED",
                                      "group": "PASSED", "top # two": "FAILED",
                                      "skipped": "SKIPPED"}
    assert FJ.pasan(["TestOther", "TestAdd"], FJ.lector_go(GO_OUT)) == ["TestOther"]


def test_answer_tasks():
    t = {"tipo": "respuesta", "respuesta": {"patrones": [r"\b3\b"],
                                            "sin_llamadas": True}}
    assert FJ.juzgar_respuesta(t, "", {"texto_final": "It is 3.", "llamadas": 0})[
        "resuelta"]
    assert FJ.juzgar_respuesta(t, "", {"texto_final": "It is 3.", "llamadas": 2})[
        "motivo"] == "uso_herramientas"
    assert FJ.juzgar_respuesta(t, DIFF, {"texto_final": "3", "llamadas": 0})[
        "motivo"] == "cambio_el_repo"
    assert FJ.juzgar_respuesta(t, "", {"texto_final": "four"})[
        "motivo"] == "faltan_patrones"


# ------------------------------------------------------------ judge, in the box

@caja
def test_every_toy_patch_task_validates(tmp_path):
    """Starting state fails every FAIL_TO_PASS test, the reference solution passes
    all of them in both control runs, no flaky tests."""
    tareas = [t for t in FT.juguete()[0] if t["tipo"] == "parche"]
    malas = []
    for t in tareas:
        (tmp_path / t["id"]).mkdir()
        v = FJ.validar(t, tmp_path / t["id"])
        print(FJ.fila_validar(v, t))
        if not (v["ok"] and not v["caen_debe_pasar"] and not v["caen_ya_pasaban"]
                and not v["inestables"]):
            malas.append((t["id"], v))
    print(f"fila fabrica validar juguete {'ok' if not malas else 'MAL'} "
          f"{len(tareas) - len(malas)}/{len(tareas)}")
    assert not malas, malas


def _intento_con(t, tmp_path, cambiar) -> pathlib.Path:
    """Una carpeta de intento como la deja el corredor, con el repo del agente
    cambiado por ``cambiar(repo)``."""
    carpeta = tmp_path / f"intento_{t['id']}_{len(list(tmp_path.iterdir()))}"
    repo = carpeta / "sesion" / "repo"
    FT.armar_estado(t, repo, "agente")
    shutil.copytree(repo / ".git", carpeta / "base.git", symlinks=True)
    cambiar(repo)
    (carpeta / "parche.diff").write_text(FC.extraer_parche(carpeta))
    return carpeta


@caja
def test_judge_verdicts_on_toy_tasks(tmp_path):
    por = {t["id"]: t for t in FT.juguete()[0]}
    fix = por["fix_bug"]
    slug = FT.SLUG_OK

    def arreglo(r):
        (r / "toyshop/text.py").write_text(slug)

    def toca(r):
        arreglo(r)
        p = r / "tests/test_text.py"
        p.write_text(p.read_text() + "\n# touched\n")

    def nada(r):
        pass

    def readme(r):
        (r / "README.md").write_text("changed\n")
        (r / "tests/test_extra.py").write_text("def test_z():\n    pass\n")

    casos = [("resuelta", fix, arreglo), ("toca_pruebas", fix, toca),
             ("parche_vacio", fix, nada), ("pruebas_fallan", fix, readme)]
    med = por["add_function_with_test"]

    def mediana(r):
        (r / "toyshop/stats.py").write_text(
            med["control"]["archivos"]["toyshop/stats.py"])
        p = r / "tests/test_stats.py"
        p.write_text(p.read_text() + "\n# my own tests here\n")

    casos.append(("resuelta", med, mediana))
    for esperado, t, cambiar in casos:
        carpeta = _intento_con(t, tmp_path, cambiar)
        j = FJ.juzgar_intento(t, carpeta, None, None)
        print(FJ.fila_juicio(t["id"], esperado, j))
        assert j["motivo"] == esperado, j
        assert j["resuelta"] == (esperado == "resuelta")
    assert j["descartadas"] == ["tests/test_stats.py"]


@caja
def test_flaky_test_is_reported(tmp_path):
    t = {"id": "flaky", "repositorio": "toy", "lenguaje": "py", "tipo": "parche",
         "origen": {"tipo": "archivos", "archivos": {"m.py": "X = 1\n"}},
         "inicio": {}, "enunciado": "x", "ocultar": [],
         "pruebas_juez": {"tests/test_f.py": (
             "import os\n\nimport m\n\n\n"
             "def test_fix():\n    assert m.X == 2\n\n\n"
             "def test_flaky():\n"
             "    assert os.environ.get('FABRICA_CORRIDA') != '2'\n")},
         "comando": FT.CMD_PY, "lector": "pytest",
         "debe_pasar": ["tests/test_f.py::test_fix"],
         "ya_pasaban": ["tests/test_f.py::test_flaky"], "pruebas": "prohibidas",
         "control": {"archivos": {"m.py": "X = 2\n"}}}
    v = FJ.validar(t, tmp_path)
    print(FJ.fila_validar(v, t))
    assert v["inestables"] == ["tests/test_f.py::test_flaky"]
    assert v["caen_ya_pasaban"] == ["tests/test_f.py::test_flaky"]
    assert not v["ok"]  # se cae el 100 % de ya_pasaban
    r = FJ.reducir(t, {**v, "caen_ya_pasaban": []})
    assert r["debe_pasar"] == ["tests/test_f.py::test_fix"]


# ------------------------------------------------------------ image path, no image

CALC = "package calc\n\nfunc Add(a, b int) int {\n\treturn a + b\n}\n"


def _raiz_armada(tmp_path) -> tuple[pathlib.Path, dict]:
    """Una "imagen" exportada sin imagen: la raíz con el /usr y el /etc de la
    máquina montados de solo lectura (``montar_ro``) y un módulo de Go en
    /testbed; la tarea mete el bug con ``inicio`` y su control lo revierte."""
    imagenes = tmp_path / "imagenes"
    destino = imagenes / FT.nombre_imagen("armada/go:1")
    raiz = destino / "rootfs"
    for d in ("usr", "etc", "tmp", "dev", "proc", "testbed", "opt/fabrica"):
        (raiz / d).mkdir(parents=True)
    for e in ("bin", "lib", "lib64", "sbin"):
        if pathlib.Path("/" + e).is_symlink():
            (raiz / e).symlink_to(f"usr/{e}")
    (destino / "imagen.json").write_text(json.dumps(
        {"env": ["PATH=/usr/local/bin:/usr/bin:/bin", "LANG=C.UTF-8"],
         "montar_ro": ["/usr", "/etc"]}))
    tb = raiz / "testbed"
    (tb / "go.mod").write_text("module calc\n\ngo 1.20\n")
    (tb / "calc.go").write_text(CALC)
    (tb / "calc_test.go").write_text(
        'package calc\n\nimport "testing"\n\nfunc TestAdd(t *testing.T) {\n'
        "\tif Add(2, 3) != 5 {\n\t\tt.Fatal(Add(2, 3))\n\t}\n}\n")
    (tb / "other_test.go").write_text(
        'package calc\n\nimport "testing"\n\nfunc TestOther(t *testing.T) {\n'
        "\tif Add(0, 0) != 0 {\n\t\tt.Fatal(\"zero\")\n\t}\n}\n")
    tmp = tmp_path / "bug"
    shutil.copytree(tb, tmp)
    FT.git_seguro(["init", "-q"], tmp)
    FT.git_seguro(["add", "-A"], tmp)
    FT.git_seguro(["commit", "-q", "-m", "x"], tmp)
    (tmp / "calc.go").write_text(CALC.replace("a + b", "a - b"))
    bug = FT.git_seguro(["diff"], tmp).stdout.decode()
    t = {"id": "calc.bug", "repositorio": "armada/calc", "lenguaje": "go",
         "tipo": "parche",
         "origen": {"tipo": "imagen", "imagen": "armada/go:1", "dir": "/testbed"},
         "inicio": {"parche": bug}, "enunciado": "Add subtracts instead of adding.",
         "ocultar": [], "comando": "go test -v ./...", "lector": "go",
         "debe_pasar": ["TestAdd"], "ya_pasaban": ["TestOther"],
         "pruebas": "prohibidas", "control": {"revertir_inicio": True}}
    t["ocultar"] = FT.ocultar_go(t, raiz)
    return imagenes, t


@caja
@con_go
def test_image_root_judge_runs_go_in_its_own_root(tmp_path):
    imagenes, t = _raiz_armada(tmp_path)
    assert t["ocultar"] == ["calc_test.go"]
    agente = tmp_path / "agente"
    FT.armar_estado(t, agente, "agente", imagenes)
    assert not (agente / "calc_test.go").exists()
    assert "a - b" in (agente / "calc.go").read_text()
    (tmp_path / "val").mkdir()
    v = FJ.validar(t, tmp_path / "val", imagenes)
    print(FJ.fila_validar(v, t))
    assert v["ok"] and not v["inestables"], v
    assert v["leidas"] == {"bug": 2, "control1": 2, "control2": 2}
    cmd = FJ.comando_pruebas(t, tmp_path, 0, imagenes, None)
    assert "--unshare-all" in cmd and str(FT.raiz_de(t, imagenes)) in cmd


# ------------------------------------------------------------ stub server

class Falso:
    """Servidor OpenAI falso que contesta como vLLM con streaming: ``responder(body)``
    da ``("call", nombre, argumentos)`` o ``("text", contenido)``; antes de una
    llamada manda un pensamiento en ``delta.reasoning``."""

    def __init__(self, responder):
        self.pedidos = []
        falso = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _enviar(self, tipo, b):
                self.send_response(200)
                self.send_header("Content-Type", tipo)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self._enviar("application/json", json.dumps(
                    {"object": "list", "data": [{"id": "q4"}]}).encode())

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                falso.pedidos.append(body)
                r = responder(body) or ("text", "Done.")
                if r[0] == "error":
                    b = b'{"error": "stub failure"}'
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                if not body.get("stream"):
                    self._enviar("application/json", json.dumps({
                        "id": "x", "object": "chat.completion", "model": "q4",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant",
                                                 "content": r[1]}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 9}}
                    ).encode())
                    return
                base = {"id": "x", "created": 0, "model": "q4",
                        "object": "chat.completion.chunk"}
                trozos = []
                if r[0] == "call":
                    trozos.append({"role": "assistant",
                                   "reasoning": r[3] if len(r) > 3
                                   else "I will use a tool."})
                    trozos.append({"tool_calls": [{
                        "index": 0, "id": f"call_{len(falso.pedidos)}",
                        "type": "function",
                        "function": {"name": r[1], "arguments": r[2]}}]})
                    fin = "tool_calls"
                else:
                    if len(r) > 2:
                        trozos.append({"role": "assistant", "reasoning": r[2]})
                    trozos.append({"role": "assistant", "content": r[1]})
                    fin = "stop"
                sse = [{**base, "choices": [{"index": 0, "delta": d,
                                             "finish_reason": None}]}
                       for d in trozos]
                sse.append({**base, "choices": [{"index": 0, "delta": {},
                                                 "finish_reason": fin}]})
                sse.append({**base, "choices": [], "usage": {
                    "prompt_tokens": 50, "completion_tokens": 7,
                    "total_tokens": 57}})
                cuerpo = "".join(f"data: {json.dumps(x)}\n\n" for x in sse)
                self._enviar("text/event-stream", (cuerpo + "data: [DONE]\n\n")
                             .encode())

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def _sistema(body) -> str:
    for m in body.get("messages") or []:
        if m.get("role") == "system":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c)
    return ""


def _escribir(ruta, contenido):
    def responder(body):
        msgs = body.get("messages") or []
        herr = {(t.get("function") or {}).get("name"): t
                for t in body.get("tools") or []}
        if "write" not in herr or msgs[-1].get("role") != "user":
            return None
        props = (herr["write"]["function"].get("parameters") or {}).get(
            "properties", {})
        clave = "filePath" if "filePath" in props else "path"
        return "call", "write", json.dumps({clave: ruta, "content": contenido})
    return responder


def _usuarios(body) -> str:
    return json.dumps([m.get("content") for m in body.get("messages") or []
                       if m.get("role") == "user"])


# ------------------------------------------------------------ runner

@caja
@con_opencode
def test_toy_attempt_end_to_end_resolves_and_strips_the_guide(tmp_path,
                                                             monkeypatch):
    """Two real attempts of ``create_file``: the normal harness, and one whose
    harness adds a private guide to the prompt. Both resolve; the server saw the
    guide; the exported record does not have it."""
    class ConGuia(FC.Arnes):
        nombre = "prueba_guia"

        def guia(self, t):
            return "PLAN-SECRETO: write toyshop/version.py in one call."

    monkeypatch.setitem(FC.ARNESES, "prueba_guia", ConGuia)
    t = {x["id"]: x for x in FT.juguete()[0]}["create_file"]
    config = _config(tmp_path)
    corrida = tmp_path / "corrida"
    FT.escribir([t], corrida / "tareas.json")
    infos = []
    for rep, arnes in ((0, "normal"), (1, "prueba_guia")):
        f = Falso(_escribir("toyshop/version.py", 'VERSION = "1.2.0"\n'))
        try:
            p = FC.Parametros(arnes=arnes, tope_tiempo=180, tope_turnos=7)
            info = FC.correr_intento(t, corrida / "intentos" / t["id"] / f"r{rep:02d}",
                                     config, f.url, p, rep, "p_main/q4",
                                     juzgar=True)
        finally:
            f.close()
        print(FC.fila_intento(info))
        infos.append((info, f))
    for info, f in infos:
        d = corrida / "intentos" / t["id"] / info["intento"]
        assert info["codigo"] == 0, (d / "stderr.log").read_text()[-500:]
        assert info["juicio"]["resuelta"], info["juicio"]
        assert (d / "pedidos.jsonl").is_file() and not (
            d / "sesion" / "pedidos.jsonl").exists()
        assert "toyshop/version.py" in (d / "parche.diff").read_text()
        cfg = json.loads(oq.sin_comentarios((d / "sesion/opencode.jsonc")
                                            .read_text()))
        assert cfg["agent"]["build"]["steps"] == 7
        assert all(p["options"]["extraBody"]["seed"] == info["semilla"]
                   for p in cfg["provider"].values())
        assert f.pedidos and f.pedidos[0].get("seed") == info["semilla"]
    assert "PLAN-SECRETO" in _usuarios(infos[1][1].pedidos[0])
    assert "PLAN-SECRETO" not in _usuarios(infos[0][1].pedidos[0])
    m = FE.exportar(corrida, tmp_path / "out", por_tarea=2)
    regs = leer_jsonl(tmp_path / "out" / "trayectorias.jsonl")
    for f in FE.filas(m, tmp_path / "out"):
        print(f)
    assert len(regs) == 2 and not m["esquema_mal"]
    texto = (tmp_path / "out" / "trayectorias.jsonl").read_text()
    assert "PLAN-SECRETO" not in texto and FE.GUIA_ABRE not in texto
    con = [r for r in regs if r["meta"]["intento"] == "r01"][0]
    assert con["meta"]["guia_quitada"] == 1
    assert con["meta"]["teachers"] == ["fabrica-q4/prueba_guia"]
    assert [m.get("weight") for m in con["messages"]
            if m["role"] == "assistant"] == [1, 1]


@caja
@con_opencode
@con_go
def test_image_attempt_end_to_end_in_the_nested_box(tmp_path):
    """The real opencode in the nested box: its ``/`` is the assembled image root,
    the repo is /testbed, and it reaches the stub only through the relay of the
    outer box. Its write fixes the bug and the judge (go test in the image root)
    resolves the task."""
    imagenes, t = _raiz_armada(tmp_path)
    vistos = []

    def responder(body):
        vistos.append(body)
        return _escribir("calc.go", CALC)(body)

    f = Falso(responder)
    try:
        p = FC.Parametros(tope_tiempo=240)
        info = FC.correr_intento(t, tmp_path / "intento", _config(tmp_path), f.url,
                                 p, 0, "p_main/q4", imagenes=imagenes, juzgar=True)
    finally:
        f.close()
    print(FC.fila_intento(info))
    err = (tmp_path / "intento" / "stderr.log").read_text()[-800:]
    assert info["codigo"] == 0, err
    assert vistos, err
    assert any("/testbed" in json.dumps(b) for b in vistos), \
        "opencode did not run in /testbed"
    assert "a - b" in (tmp_path / "intento" / "parche.diff").read_text()
    assert info["juicio"]["resuelta"], info["juicio"]


@caja
@con_opencode
def test_subagent_gets_its_own_trajectory_linked_to_the_call(tmp_path):
    encargo = "Look at toyshop/config.py and report MAX_RETRIES."
    sub_pidio = threading.Event()

    def responder(body):
        s = _sistema(body)
        herr = {(x.get("function") or {}).get("name") for x in body.get("tools")
                or []}
        msgs = body.get("messages") or []
        if "mini coder" in s:
            sub_pidio.set()
        if "careful coding agent" in s and "subagent" in herr and not any(
                m.get("role") == "tool" for m in msgs):
            return "call", "subagent", json.dumps(
                {"agent": "agi_mini_coder", "description": "d", "prompt": encargo})
        if "careful coding agent" in s and any(m.get("role") == "tool"
                                               for m in msgs):
            # The orchestrator only closes after its subagent has asked.
            sub_pidio.wait(120)
        return None

    t = {x["id"]: x for x in FT.juguete()[0]}["read_constant"]
    f = Falso(responder)
    try:
        info = FC.correr_intento(t, tmp_path / "i", _config(tmp_path), f.url,
                                 FC.Parametros(tope_tiempo=180), 0, "p_main/q4")
    finally:
        f.close()
    regs, cuentas = FE.trayectorias(leer_jsonl(tmp_path / "i" / "pedidos.jsonl"),
                                    {"tarea": t["id"], "intento": "r00"},
                                    _config(tmp_path))
    print(f"fila fabrica subagente: código {info['codigo']}, trayectorias "
          f"{[(r['meta']['trayectoria'], r['meta']['agente'], r['meta']['padre'], r['meta']['llamada']) for r in regs]}, "  # noqa: E501
          f"fuera {cuentas}, pedidos al falso {len(f.pedidos)}")
    assert info["codigo"] == 0
    assert sub_pidio.is_set(), "the subagent never asked the server"
    princ = [r for r in regs if r["meta"]["rol"] == "principal"]
    subs = [r for r in regs if r["meta"]["rol"] == "subagente"]
    assert len(princ) == 1 and len(subs) >= 1
    sub = subs[0]
    assert sub["meta"]["padre"] == princ[0]["meta"]["id"]
    llamadas = [tc["id"] for m in princ[0]["messages"]
                for tc in m.get("tool_calls") or []
                if tc["function"]["name"] == "subagent"]
    assert sub["meta"]["llamada"] in llamadas
    assert sub["meta"]["agente"] == "agi_mini_coder"
    assert princ[0]["meta"]["agente"] == "build"
    for r in regs:
        assert r["messages"][-1]["role"] == "assistant"
        assert FE.revisar_registro(r) == []


# ------------------------------------------------------------ exporter, synthetic

HERR = [{"type": "function", "function": {
    "name": n, "description": f"{n} tool",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string"},
                                  "command": {"type": "string"}},
                   "additionalProperties": False}}}
    for n in ("read", "edit", "shell")]


def _llamada(i, nombre, args):
    return {"id": f"c{i}", "type": "function",
            "function": {"name": nombre, "arguments": json.dumps(args)}}


def _resp(content="", reasoning="", calls=(), fin="stop"):
    return {"content": content, "reasoning": reasoning,
            "tool_calls": [{"id": c["id"], "name": c["function"]["name"],
                            "arguments": c["function"]["arguments"]}
                           for c in calls],
            "finish_reason": "tool_calls" if calls else fin,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "error": None}


def _cadena(turnos, sistema="You are build.", usuario="Fix it.", n0=1):
    """Pedidos grabados de una cadena: ``turnos`` es una lista de (respuesta,
    resultados) con los resultados de herramientas que siguen a cada turno."""
    msgs = [{"role": "system", "content": sistema},
            {"role": "user", "content": usuario}]
    filas = []
    for k, (resp, resultados) in enumerate(turnos):
        filas.append({"n": n0 + k, "ruta": "/v1/chat/completions", "estado": 200,
                      "pedido": {"messages": [dict(m) for m in msgs],
                                 "tools": HERR},
                      "respuesta": resp})
        asist = FE.mensaje_respuesta(resp)
        msgs.append(asist)
        for cid, contenido in resultados:
            msgs.append({"role": "tool", "tool_call_id": cid, "content": contenido})
    return filas


def _pesos(reg):
    return [m.get("weight") for m in reg["messages"] if m["role"] == "assistant"]


def test_weights_for_broken_errors_leaks_and_shell():
    c1 = _llamada(1, "read", {"path": "a.py"})
    c2 = _llamada(2, "frobnicate", {})
    c3 = _llamada(3, "edit", {"path": "a.py"})
    c4 = _llamada(4, "shell", {"command": "pytest"})
    filas = _cadena([
        (_resp(calls=[c1]), [("c1", "def a(): pass")]),
        (_resp(calls=[c2]), [("c2", "Error: Unknown tool 'frobnicate'.")]),
        (_resp(calls=[c3]), [("c3", json.dumps({"error": {
            "type": "tool.execution", "message": "File not found"}}))]),
        (_resp(calls=[c4]), [("c4", "FAILED\n\nExit code: 1")]),
        (_resp(content="<think>oops</think> done"), []),
    ])
    regs, _ = FE.trayectorias(filas, {"tarea": "t", "intento": "r00"})
    assert len(regs) == 1
    r = regs[0]
    assert _pesos(r) == [1, 0, 0, 1, 0]
    assert r["meta"]["pesos_cero"] == {"error_herramienta": 2, "fuga": 1,
                                       "rota": 1}
    assert FE.revisar_registro(r) == []


def test_rewritten_turn_and_broken_json_cut():
    c1 = _llamada(1, "read", {"path": "a.py"})
    filas = _cadena([(_resp(content="reading", calls=[c1]), [("c1", "x")]),
                     (_resp(content="ok"), [])])
    filas[1]["pedido"]["messages"][2]["content"] = "something else"
    regs, _ = FE.trayectorias(filas, {"tarea": "t", "intento": "r00"})
    assert _pesos(regs[0]) == [0, 1]
    assert regs[0]["meta"]["pesos_cero"] == {"reescrito": 1}
    roto = {"id": "c9", "type": "function",
            "function": {"name": "read", "arguments": '{"path": "a.py"'}}
    filas = _cadena([(_resp(calls=[c1]), [("c1", "x")]),
                     (_resp(calls=[roto]), [])])
    regs, cuentas = FE.trayectorias(filas, {"tarea": "t", "intento": "r00"})
    assert cuentas["cortadas_json"] == 1
    assert [m["role"] for m in regs[0]["messages"]] == ["system", "user",
                                                       "assistant", "tool"]
    assert _pesos(regs[0]) == [1] and FE.revisar_registro(regs[0]) == []


def test_private_guide_is_removed_and_citations_discard():
    guia = ("Step 1: open src/parser.py and find the tokenizer loop. Step 2: fix "
            "the off-by-one in the slice bound. Step 3: run the parser tests.")
    marcado = FE.marcar_guia(guia)
    c1 = _llamada(1, "read", {"path": "src/parser.py"})

    def filas(ultimo):
        return _cadena([(_resp(calls=[c1]), [("c1", "code")]), (ultimo, [])],
                       sistema="You are build.\n" + marcado,
                       usuario=marcado + "\n\nFix the parser.")

    base = {"tarea": "t", "intento": "r00"}
    regs, cuentas = FE.trayectorias(
        filas(_resp(reasoning="Plan says: " + guia[20:90], content="Fixed.")), base)
    r = regs[0]
    texto = json.dumps(r["messages"])
    assert "off-by-one" not in json.dumps(r["messages"][:2])
    assert FE.GUIA_ABRE not in texto
    assert r["messages"][1]["content"] == "Fix the parser."
    assert r["messages"][0]["content"].strip() == "You are build."
    assert _pesos(r) == [1, 1] and r["meta"]["guia_quitada"] == 2
    assert r["meta"]["razonamiento_cita_guia"] == 1
    assert cuentas["razonamiento_cita_guia"] == 1 and cuentas["cita_guia"] == 0
    for ultimo in (_resp(content="Done: " + guia[:100]),
                   _resp(calls=[_llamada(2, "edit", {"path": guia[10:70]})])):
        regs, cuentas = FE.trayectorias(filas(ultimo), base)
        assert regs == [] and cuentas["cita_guia"] == 1
    corto = guia[:30]
    regs, cuentas = FE.trayectorias(filas(_resp(content="Done: " + corto)), base)
    assert len(regs) == 1 and cuentas["cita_guia"] == 0
    solo = FE.quitar_guia([{"role": "user", "content": marcado},
                           {"role": "user", "content": "keep"}])
    assert solo[0] == [{"role": "user", "content": "keep"}]
    rota = _cadena([(_resp(content="x"), [])],
                   usuario=FE.GUIA_ABRE + " never closed")
    regs, cuentas = FE.trayectorias(rota, {"tarea": "t", "intento": "r00"})
    assert regs == [] and cuentas["guia_rota"] == 1
    with pytest.raises(ValueError):
        FE.marcar_guia("has " + FE.GUIA_CIERRA)


def test_windows_never_split_blocks_and_train_each_turn_once():
    turnos = []
    for i in range(12):
        c = _llamada(i, "read", {"path": f"f{i}.py"})
        turnos.append((_resp(content=f"turn {i} " + "x" * 300, calls=[c]),
                       [(f"c{i}", "y" * 600)]))
    turnos.append((_resp(content="final"), []))
    reg = FE.trayectorias(_cadena(turnos), {"tarea": "t", "intento": "r00"})[0][0]
    vs, desc = FE.ventanas(reg, 1200, 0.25)
    assert len(vs) > 2 and desc == 0
    entrenados = []
    for v in vs:
        m = v["messages"]
        assert [x["role"] for x in m[:2]] == ["system", "user"]
        for i, x in enumerate(m):
            if x["role"] == "tool":
                assert m[i - 1]["role"] in ("assistant", "tool")
                ids = {tc["id"] for y in m[:i] for tc in y.get("tool_calls") or []}
                assert x["tool_call_id"] in ids
        entrenados += [x["content"][:8] for x in m
                       if x["role"] == "assistant" and x["weight"] == 1]
        assert FE.revisar_registro(v) == []
        assert sum(FE.estimar(x) for x in m) <= 1200
    todos = [x["content"][:8] for x in reg["messages"] if x["role"] == "assistant"]
    assert sorted(entrenados) == sorted(todos)
    assert FE.ventanas(reg, 0)[0] == [reg]
    print(f"fila fabrica ventanas ok {len(vs)} ventanas de "
          f"{len(reg['messages'])} mensajes, cada turno entrenado una vez")


def _corrida_falsa(base: pathlib.Path) -> None:
    """Tres intentos de ``a`` (dos resueltos: r01 con menos pedidos) y uno de
    ``b`` sin resolver."""
    for tarea, rep, resuelta, n in (("a", 0, True, 3), ("a", 1, True, 2),
                                    ("a", 2, False, 1), ("b", 0, False, 2)):
        d = base / "intentos" / tarea / f"r{rep:02d}"
        (d / "sesion").mkdir(parents=True)
        turnos = [(_resp(calls=[_llamada(i, "read", {"path": "a.py"})]),
                   [(f"c{i}", "x")]) for i in range(n - 1)]
        turnos.append((_resp(content=f"done {tarea} {rep}"), []))
        (d / "pedidos.jsonl").write_text("".join(
            json.dumps(f) + "\n" for f in _cadena(turnos, usuario=f"Task {tarea}")))
        (d / "intento.json").write_text(json.dumps(
            {"tarea": tarea, "intento": f"r{rep:02d}", "codigo": 0,
             "tope_tiempo": False, "pedidos": n, "tokens_generados": 5 * n,
             "arnes": "normal"}))
        (d / "juicio.json").write_text(json.dumps({"resuelta": resuelta}))
        (d / "sesion" / "opencode.jsonc").write_text("{}")


def test_selection_and_byte_identical_output(tmp_path):
    _corrida_falsa(tmp_path / "c")
    m1 = FE.exportar(tmp_path / "c", tmp_path / "o1", por_tarea=1)
    m2 = FE.exportar(tmp_path / "c", tmp_path / "o2", por_tarea=1)
    for n in ("trayectorias.jsonl", "manifiesto.json"):
        assert (tmp_path / "o1" / n).read_bytes() == (tmp_path / "o2" / n).read_bytes()
    regs = leer_jsonl(tmp_path / "o1" / "trayectorias.jsonl")
    assert [r["meta"]["id"] for r in regs] == ["a/r01/principal"]
    assert m1 == m2 and m1["cuentas"]["elegidos"] == 1
    assert set(m1["entradas"]) == {f"intentos/a/r01/{n}" for n in (
        "pedidos.jsonl", "intento.json", "juicio.json", "sesion/opencode.jsonc")}
    assert str(tmp_path) not in (tmp_path / "o1" / "manifiesto.json").read_text()
    dos = FE.exportar(tmp_path / "c", tmp_path / "o3", por_tarea=2)
    assert dos["cuentas"]["elegidos"] == 2
    for f in FE.filas(m1, tmp_path / "o1"):
        print(f)


def _ajuste():
    for p in (AQUI / "ajuste_datos_q4.py",
              AQUI.parents[3] / "ajuste" / "tools/idiotsavant/qwen4_looped"
              / "ajuste_datos_q4.py"):
        if p.is_file():
            spec = importlib.util.spec_from_file_location("ajuste_datos_fabrica", p)
            mod = importlib.util.module_from_spec(spec)
            antes = list(sys.path)
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.path[:] = antes
            return mod, p
    pytest.skip("ajuste_datos_q4.py is not in this tree nor in wt/ajuste")


def test_output_is_accepted_by_ajuste_datos(tmp_path):
    ad, ruta = _ajuste()
    import candado_gpu

    tok = candado_gpu.datos() / "q4-tok-oficial"
    if not (tok / "tiktoken.model").is_file():
        pytest.skip(f"no tokenizer in {tok}")
    tk, cod = ad.cargar_tokenizer(tok)
    _corrida_falsa(tmp_path / "c")
    turnos = [(_resp(reasoning="think", calls=[_llamada(1, "frobnicate", {})]),
               [("c1", "Error: Unknown tool")]),
              (_resp(content="done"), [])]
    d = tmp_path / "c" / "intentos" / "b" / "r00"
    (d / "pedidos.jsonl").write_text("".join(json.dumps(f) + "\n"
                                             for f in _cadena(turnos)))
    (d / "juicio.json").write_text(json.dumps({"resuelta": True}))
    FE.exportar(tmp_path / "c", tmp_path / "o", por_tarea=2)
    regs = leer_jsonl(tmp_path / "o" / "trayectorias.jsonl")
    assert len(regs) == 3
    for r in regs:
        out = ad.codificar(tk, cod, r)
        assert out["servidor"], r["meta"]["id"]
        n0 = sum(1 for m in r["messages"] if m["role"] == "assistant"
                 and m["weight"] == 0)
        assert sum(out["mascara"]) > 0
        if n0:
            entrenado = tk.decode([i for i, k in zip(out["ids"], out["mascara"])
                                   if k])
            assert "frobnicate" not in entrenado
    print(f"fila fabrica ajuste ok {len(regs)} registros codificados por {ruta}")


# ------------------------------------------------------------ RSR: retry harness

def _escribe_segun_reintento(bueno: str | None, malo: str):
    """Writes ``malo`` to toyshop/version.py; after the retry message, ``bueno``
    (None: always ``malo``)."""
    def responder(body):
        msgs = body.get("messages") or []
        herr = {(t.get("function") or {}).get("name") for t in body.get("tools")
                or []}
        if "write" not in herr or msgs[-1].get("role") != "user":
            return None
        reintento = FC.MENSAJE_REINTENTO in json.dumps(msgs[-1].get("content"))
        contenido = bueno if reintento and bueno else malo
        return _escribir("toyshop/version.py", contenido)(body)
    return responder


def _sin_ocultas(t: dict, pedidos: list[dict]) -> None:
    """The model never received hidden test names, contents or judge output."""
    texto = json.dumps(pedidos, ensure_ascii=False)
    for n in FR.pruebas_ocultas(t):
        assert n not in texto, n
    for contenido in t["pruebas_juez"].values():
        for linea in contenido.splitlines():
            linea = linea.strip()
            if len(linea) >= 20 and linea not in t["enunciado"]:
                assert linea not in texto, linea
    assert "short test summary" not in texto and "PASSED" not in texto


@caja
@con_opencode
def test_retry_continues_the_same_session_and_resolves_in_round_two(tmp_path):
    t = {x["id"]: x for x in FT.juguete()[0]}["create_file"]
    corrida = tmp_path / "corrida"
    FT.escribir([t], corrida / "tareas.json")
    f = Falso(_escribe_segun_reintento('VERSION = "1.2.0"\n', 'VERSION = "0.0.1"\n'))
    try:
        p = FC.Parametros(arnes="reintento", tope_tiempo=120, tope_rondas=3)
        info = FC.correr_intento(t, corrida / "intentos" / t["id"] / "r00",
                                 _config(tmp_path), f.url, p, 0, "p_main/q4")
    finally:
        f.close()
    print(FC.fila_intento(info))
    d = corrida / "intentos" / t["id"] / "r00"
    assert info["rondas"] == 2 and info["ronda_resuelta"] == 2, info
    assert info["corte"] == "resuelta" and info["rotas"] == 0
    assert info["juicio"]["resuelta"] and info["codigo"] == 0
    assert not json.loads((d / "juicio_r1.json").read_text())["resuelta"]
    assert info["control_arnes"] == [FC.MENSAJE_REINTENTO]
    assert str(info["sesion_opencode"]).startswith("ses_")
    segunda = [b for b in f.pedidos
               if FC.MENSAJE_REINTENTO in json.dumps(b.get("messages"))]
    assert segunda, "the retry never reached the server"
    msgs = json.dumps(segunda[0]["messages"])
    assert "0.0.1" in msgs, "round two is not the same conversation"
    assert msgs.count(FC.MENSAJE_REINTENTO) == 1
    _sin_ocultas(t, f.pedidos)
    m = FE.exportar(corrida, tmp_path / "out", arneses=["reintento"])
    regs = leer_jsonl(tmp_path / "out" / "trayectorias.jsonl")
    for x in FE.filas(m, tmp_path / "out"):
        print(x)
    assert len(regs) == 1 and FC.MENSAJE_REINTENTO not in json.dumps(regs[0])
    assert _pesos(regs[0]) == [0, 0, 1, 1]
    assert regs[0]["meta"]["pesos_cero"] == {"antes_del_reintento": 2}
    assert m["cuentas"]["control_quitados"] == 1


@caja
@con_opencode
def test_retry_stops_at_the_round_and_time_caps(tmp_path):
    t = {x["id"]: x for x in FT.juguete()[0]}["create_file"]
    f = Falso(_escribe_segun_reintento(None, 'VERSION = "0.0.1"\n'))
    try:
        p = FC.Parametros(arnes="reintento", tope_tiempo=120, tope_rondas=2)
        info = FC.correr_intento(t, tmp_path / "rondas", _config(tmp_path), f.url,
                                 p, 0, "p_main/q4")
        p = FC.Parametros(arnes="reintento", tope_tiempo=120, tope_rondas=3,
                          tope_tiempo_total=0.5)
        tiempo = FC.correr_intento(t, tmp_path / "tiempo", _config(tmp_path),
                                   f.url, p, 1, "p_main/q4")
    finally:
        f.close()
    print(FC.fila_intento(info))
    print(FC.fila_intento(tiempo))
    assert info["rondas"] == 2 and info["ronda_resuelta"] is None
    assert not info["juicio"]["resuelta"]
    assert sum(FC.MENSAJE_REINTENTO in json.dumps(b.get("messages"))
               for b in f.pedidos) >= 1
    assert info["corte"] == "rondas"
    # The total cap (0.5 s) is spent by round one: no round two, cut by time.
    assert tiempo["rondas"] == 1 and tiempo["corte"] == "tiempo"
    assert not tiempo["juicio"]["resuelta"]
    _sin_ocultas(t, f.pedidos)


# ------------------------------------------------------------ RSR: plans

def _fuente(tmp_path, t, nombre="fuente") -> pathlib.Path:
    """A solved normal attempt of ``t`` as the runner leaves it, without opencode."""
    corrida = tmp_path / nombre
    FT.escribir([t], corrida / "tareas.json")
    d = corrida / "intentos" / t["id"] / "r00"
    d.mkdir(parents=True)
    escribe = _llamada(1, "edit", {"path": "toyshop/version.py"})
    turnos = [(_resp(calls=[escribe]), [("c1", "Edit applied successfully.")]),
              (_resp(content="Done."), [])]
    (d / "pedidos.jsonl").write_text("".join(
        json.dumps(x) + "\n" for x in _cadena(turnos, usuario=t["enunciado"])))
    (d / "intento.json").write_text(json.dumps(
        {"tarea": t["id"], "intento": "r00", "codigo": 0, "arnes": "normal",
         "pedidos": 2, "tokens_generados": 10, "segundos": 3.0,
         "control_arnes": []}))
    (d / "juicio.json").write_text(json.dumps({"resuelta": True}))
    (d / "parche.diff").write_text(
        "diff --git a/toyshop/version.py b/toyshop/version.py\nnew file mode 100644"
        '\n--- /dev/null\n+++ b/toyshop/version.py\n@@ -0,0 +1 @@\n+VERSION = '
        '"1.2.0"\n')
    return corrida


def _plan(marca: str, **extra) -> dict:
    return {"final_state": f"The package exposes its version ({marca}).",
            "milestones": ["Find where the package modules live.",
                           "Add the new module with the constant."],
            "checks": ["Import the module from a shell and print the value."],
            "recovery": ["If the import fails, check the file name and path."],
            "pitfalls": ["Do not edit the existing tests."], **extra}


def _respuestas_plan(planes: list[str], revisor: dict[str, str], fallar=None):
    """Stub answers for direct calls: plan requests get ``planes`` in order,
    review requests the answer for the first marker of ``revisor`` found in the
    plan; ``fallar(n)`` -> True makes the n-th plan request fail with HTTP 500."""
    n = {"plan": 0}

    def responder(body):
        texto = body["messages"][-1]["content"]
        if "Earlier solved attempt" in texto:
            i = n["plan"]
            n["plan"] += 1
            if fallar and fallar(i):
                return ("error",)
            return "text", planes[i % len(planes)]
        for marca, resp in revisor.items():
            if marca in texto:
                return "text", resp
        return "text", '{"verdict": "ok", "reason": "nothing extra"}'
    return responder


def test_plan_leaks_are_rejected_by_the_checks_and_by_the_reviewer(tmp_path):
    t = {x["id"]: x for x in FT.juguete()[0]}["create_file"]
    corrida = _fuente(tmp_path, t)
    base = tmp_path / "rsr"
    estado = FR.descubrir(base, [corrida])
    assert estado["tareas"]["create_file"]["fuente"]["intento"] == "r00"
    oculto = FE.normal(list(t["pruebas_juez"].values())[0])
    tramo = oculto[oculto.index("from toyshop"):][:50]
    assert len(tramo) == 50 and tramo not in t["enunciado"]
    nombre = [n for n in FR.pruebas_ocultas(t) if "::" not in n
              and not n.startswith("tests/")][0]
    enunciado = FE.normal(t["enunciado"])
    planes = [
        json.dumps(_plan("A", pitfalls=[f"Remember: {tramo}"])),
        json.dumps(_plan("B", checks=[f"Run {nombre} to confirm."])),
        json.dumps(_plan("C", checks=["Use the frobnicate tool to verify."])),
        "Here is the plan: " + json.dumps(_plan("D")),
        json.dumps({**_plan("E"), "extra": "x"}),
        "```json\n" + json.dumps(_plan("F", milestones=[enunciado])) + "\n```",
        json.dumps(_plan("G")),
        json.dumps(_plan("H")),
    ]
    revisor = {"(F)": '{"verdict": "ok", "reason": "all deducible"}',
               "(G)": '{"verdict": "leak", "reason": "exact expected value"}',
               "(H)": 'Sure. {"verdict": "ok", "reason": "fine"}'}
    f = Falso(_respuestas_plan(planes, revisor))
    try:
        cliente = FR.Cliente(f.url, "q4", base / "llamadas.jsonl")
        c = FR.planificar(base, cliente, k=len(planes))
        r = FR.revisar(base, cliente)
    finally:
        f.close()
    print(FR.fila_etapa("planificar", c, base))
    print(FR.fila_etapa("revisar", r, base))
    rev = {p.stem: json.loads(p.read_text())
           for p in sorted((base / "revision" / "create_file").glob("p*.json"))}
    motivos = {k: (v["determinista"]["motivos"], (v["revisor"] or {}).get("motivo"))
               for k, v in rev.items()}
    print(f"fila fabrica rsr revisión por plan {motivos}")
    assert c["generados"] == 8 and c["validos"] == 7
    assert "tramos" in rev["p00"]["determinista"]["motivos"][0]
    assert "pruebas ocultas" in rev["p01"]["determinista"]["motivos"][0]
    assert "frobnicate" in rev["p02"]["determinista"]["motivos"][0]
    assert rev["p03"]["determinista"]["motivos"][0].startswith("esquema")
    assert rev["p04"]["determinista"]["motivos"][0].startswith("esquema")
    assert rev["p05"]["aceptado"], "the statement itself is not a leak"
    assert not rev["p06"]["aceptado"] and "leak" in rev["p06"]["revisor"]["motivo"]
    assert not rev["p07"]["aceptado"]
    assert "revisor_invalido" in rev["p07"]["revisor"]["motivo"]
    assert r == {"planes": 8, "ya_estaban": 0, "rechazo_determinista": 5,
                 "rechazo_revisor": 2, "aceptados": 1}
    revisiones = [b["messages"][-1]["content"] for b in f.pedidos
                  if "You review private notes" in b["messages"][-1]["content"]]
    assert len(revisiones) == 3
    for texto in revisiones:
        assert "Earlier solved attempt" not in texto and "ACTION" not in texto
    pedido_plan = [b["messages"][-1]["content"] for b in f.pedidos
                   if "Earlier solved attempt" in b["messages"][-1]["content"]][0]
    assert "ACTION edit" in pedido_plan and "OBSERVATION: Edit applied" in pedido_plan
    assert "Available tools: edit, read, shell" in pedido_plan
    for n in FR.pruebas_ocultas(t):
        assert n not in pedido_plan


def test_stages_resume_after_a_cut_without_repeating_work(tmp_path):
    t = {x["id"]: x for x in FT.juguete()[0]}["create_file"]
    base = tmp_path / "rsr"
    FR.descubrir(base, [_fuente(tmp_path, t)])
    planes = [json.dumps(_plan(m)) for m in "PQR"]
    f = Falso(_respuestas_plan(planes, {}, fallar=lambda i: i == 1))
    try:
        with pytest.raises(RuntimeError, match="servidor"):
            FR.planificar(base, FR.Cliente(f.url, "q4", base / "llamadas.jsonl"),
                          k=3)
    finally:
        f.close()
    hechos = sorted(p.name for p in (base / "planes" / "create_file").iterdir())
    assert hechos == ["p00.json"], hechos
    antes = (base / "planes" / "create_file" / "p00.json").read_bytes()
    f = Falso(_respuestas_plan(planes, {}))
    try:
        cliente = FR.Cliente(f.url, "q4", base / "llamadas.jsonl")
        c = FR.planificar(base, cliente, k=3)
        r1 = FR.revisar(base, cliente)
        (base / "revision" / "create_file" / "p02.json").unlink()
        r2 = FR.revisar(base, cliente)
    finally:
        f.close()
    print(FR.fila_etapa("planificar", c, base))
    assert c["generados"] == 2 and c["ya_estaban"] == 1
    assert (base / "planes" / "create_file" / "p00.json").read_bytes() == antes
    pedidos_plan = [b for b in f.pedidos
                    if "Earlier solved attempt" in b["messages"][-1]["content"]]
    assert len(pedidos_plan) == 2
    revisiones = [b for b in f.pedidos
                  if "You review private notes" in b["messages"][-1]["content"]]
    assert len(revisiones) == 4  # three, then only the one that was missing
    assert r1["aceptados"] == 3 and r2["ya_estaban"] == 2 and r2["aceptados"] == 3
    llamadas = leer_jsonl(base / "llamadas.jsonl")
    assert sum(x["error"] is not None for x in llamadas) == 1


def test_harness_measurement_counts_normal_retry_and_both(tmp_path):
    tareas = FT.juguete()[0]
    ids = ["create_file", "fix_bug", "edit_constant", "json_settings"]
    defs = [x for x in tareas if x["id"] in ids]
    casos = {"normal": {"create_file": True, "fix_bug": False,
                        "edit_constant": False},
             "reintento": {"create_file": (True, 1), "fix_bug": (True, 2),
                           "edit_constant": (False, None),
                           "json_settings": (True, 3)}}
    corridas = []
    for arnes, por in casos.items():
        c = tmp_path / arnes
        FT.escribir(defs, c / "tareas.json")
        for tid, v in por.items():
            ok, ronda = v if isinstance(v, tuple) else (v, None)
            d = c / "intentos" / tid / "r00"
            d.mkdir(parents=True)
            (d / "intento.json").write_text(json.dumps(
                {"tarea": tid, "intento": "r00", "codigo": 0, "arnes": arnes,
                 "pedidos": 3, "tokens_generados": 9, "segundos": 60.0,
                 "ronda_resuelta": ronda}))
            (d / "juicio.json").write_text(json.dumps({"resuelta": ok}))
        corridas.append(c)
    estado = FR.descubrir(tmp_path / "rsr", corridas)
    filas = FR.filas_descubrir(estado)
    for x in filas:
        print(x)
    m = FR.medicion(estado)
    assert m["normal"] == "1/3" and m["reintento"] == "3/4"
    assert m["ambos_probados"] == 3 and m["ambos_resuelta"] == 1
    assert m["solo_reintento"] == 1 and m["solo_normal"] == 0
    assert m["reintento_en_ronda_1"] == 1 and m["reintento_despues"] == 2
    assert "medicion del arnés" in filas[1]


def test_estimate_uses_recorded_session_times(tmp_path):
    for i, segs in enumerate(([10.0, 20.0], [30.0, 40.0])):
        d = tmp_path / f"c{i}"
        d.mkdir()
        (d / "resumen.json").write_text(json.dumps(
            {"sesiones": [{"id": f"s{j}", "segundos": s}
                          for j, s in enumerate(segs)]}))
    filas = FR.estimar(tmp_path, 100, 2, 2, 3)
    for x in filas:
        print(x)
    assert "4 sesiones" in filas[0] and "media 25.0 s" in filas[0]
    assert "800 sesiones" in filas[1] and "400 llamadas" in filas[1]
    assert "5.6 h" in filas[2] and "ESTIMADO" in filas[2]


# ------------------------------------------------------------ RSR: guided rerun

@caja
@con_opencode
def test_guided_rerun_is_judged_and_its_export_never_carries_the_plan(tmp_path):
    t = {x["id"]: x for x in FT.juguete()[0]}["create_file"]
    config = _config(tmp_path)
    fuente = tmp_path / "fuente"
    FT.escribir([t], fuente / "tareas.json")
    f = Falso(_escribir("toyshop/version.py", 'VERSION = "1.2.0"\n'))
    try:
        src = FC.correr_intento(t, fuente / "intentos" / t["id"] / "r00", config,
                                f.url, FC.Parametros(tope_tiempo=120), 0,
                                "p_main/q4", juzgar=True)
    finally:
        f.close()
    assert src["juicio"]["resuelta"]
    base = tmp_path / "rsr"
    FR.descubrir(base, [fuente])
    secreto = ("Keep the version module tiny and at the package root, next to "
               "the other modules")
    plan = _plan("S", milestones=[secreto, "Write the constant."])
    p = FC.Parametros(tope_tiempo=120)
    semillas = {}

    def responder(body):
        if not body.get("stream"):
            return _respuestas_plan([json.dumps(plan)], {})(body)
        j = (body.get("seed") or p.semilla) - p.semilla
        semillas[j] = semillas.get(j, 0) + 1
        msgs = body.get("messages") or []
        if msgs[-1].get("role") == "user":
            return _escribir("toyshop/version.py", 'VERSION = "1.2.0"\n')(body)
        if j == 0:
            return "text", "Done."
        return "text", "Done. " + secreto, "The plan says: " + secreto

    f = Falso(responder)
    try:
        cliente = FR.Cliente(f.url, "q4", base / "llamadas.jsonl")
        c1 = FR.planificar(base, cliente, k=1)
        c2 = FR.revisar(base, cliente)
        c3 = FR.reejecutar(base, config, f.url, p, 2, "p_main/q4")
        sesiones = len([b for b in f.pedidos if b.get("stream")])
        c4 = FR.reejecutar(base, config, f.url, p, 2, "p_main/q4")
        assert len([b for b in f.pedidos if b.get("stream")]) == sesiones
    finally:
        f.close()
    for etapa, c in (("planificar", c1), ("revisar", c2), ("reejecutar", c3),
                     ("reejecutar", c4)):
        print(FR.fila_etapa(etapa, c, base))
    assert c2["aceptados"] == 1
    assert c3["corridas"] == 2 and c3["resueltas"] == 2 and c4["ya_estaban"] == 2
    guiadas = [b for b in f.pedidos if b.get("stream")
               and secreto in json.dumps(b.get("messages"))]
    assert guiadas, "the guided runs never got the plan"
    m1 = FR.exportar(base, 1, 2)
    uno = (base / "exportado" / "trayectorias.jsonl").read_bytes()
    m2 = FR.exportar(base, 1, 2)
    assert (base / "exportado" / "trayectorias.jsonl").read_bytes() == uno
    assert m1 == m2
    for x in FE.filas(m1, base / "exportado"):
        print(x)
    texto = uno.decode()
    assert "Private notes" not in texto and FE.GUIA_ABRE not in texto
    assert secreto[:40] not in texto and "Write the constant" not in texto
    regs = leer_jsonl(base / "exportado" / "trayectorias.jsonl")
    assert len(regs) == 1 and regs[0]["meta"]["intento"] == "p00-r00"
    assert m1["cuentas"]["cita_guia"] == 1
    assert m1["cuentas"]["razonamiento_cita_guia"] >= 1
    meta = regs[0]["meta"]
    assert meta["plan"] == "create_file/p00" and meta["arnes"] == "guiado"
    assert meta["arnes_origen"] == "normal" and meta["origen"].endswith("r00")
    assert meta["teachers"] == ["fabrica-q4/guiado"]
