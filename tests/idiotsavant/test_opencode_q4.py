# SPDX-License-Identifier: Apache-2.0
"""opencode_q4.py en CPU: la config derivada, el juez, el armado de la caja y, si hay
opencode y bwrap, una sesion de punta a punta contra un servidor OpenAI falso.

What it guarantees
------------------
* The derived config points every provider at the local server with a fake key, maps
  ``reasoning_effort`` to the Qwen4 levels (medium -> high, xhigh kept, low kept,
  thinking off -> off), keeps the owner's sampling (or the model card with
  ``ficha``), agents, prompts and permissions, and never carries an owner secret or
  remote host (a leak aborts without writing). Built from a toy config, never the
  owner's.
* The judge flags every kind of broken call (client and server side), loops, leaked
  ``<think>``/``<tool_call>`` and max_tokens cuts, and does not flag a tool error with
  valid arguments.
* The sandbox command clears the environment, unshares the network and only mounts
  the session folder and the proxy socket; the probe reaches a local server only
  through the relay.
* Every task fails on the untouched repo and passes with a reference solution.
* End to end: the real opencode client, in the sandbox, against a stub server that
  answers one tool call (valid, broken JSON, unknown tool); the judge sees the same
  thing opencode reports.

Runs through the panel: ``lanzar_q4.py pruebas test_opencode_q4.py --cpu --fondo``.
"""

import fnmatch
import json
import os
import pathlib
import re
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)
import opencode_juez as J  # noqa: E402
import opencode_q4 as oq  # noqa: E402
import opencode_red as red  # noqa: E402
import opencode_tareas as T  # noqa: E402
import opencode_variante as V  # noqa: E402

SECRETO = "sk-toy-SECRET-0123456789"
HOST = "remote.example.invalid"

caja = pytest.mark.skipif(
    shutil.which("bwrap") is None or shutil.which("systemd-run") is None,
    reason="no bwrap or systemd-run",
)
con_opencode = pytest.mark.skipif(not oq.OPENCODE.is_file(),
                                  reason=f"no opencode at {oq.OPENCODE}")

TOY = """{
  // toy owner config: comments, "//" inside strings and trailing commas
  "$schema": "https://opencode.ai/config.json",
  "disabled_providers": ["opencode"],
  "model": "p_main/qwen3.8",
  "permission": {
    "external_directory": {
      "*": "deny",
      "HOMEDIR/.local/share/opencode/tool-output/*": "allow",
      "/tmp/opencode/*": "allow",
    },
    "doom_loop": "deny",
  },
  "provider": {
    "p_main": {
      "name": "p_main",
      "npm": "@openrouter/ai-sdk-provider",
      "options": {
        "baseURL": "https://HOST/v1", /* remote */
        "apiKey": "SECRET",
        "headers": {"X-Token": "SECRET"},
        "compatibility": "strict",
        "extraBody": {
          "kv_transfer_params": {"genesis_agent": "primary"},
          "priority": 10,
          "stream_options": {"include_usage": true},
          "chat_template_kwargs": {"enable_thinking": true,
                                   "reasoning_effort": "medium"},
          "thinking_token_budget": 8192,
          "max_tokens": 32768,
          "temperature": 0.35, "top_p": 0.95, "top_k": 20, "min_p": 0.08,
          "presence_penalty": 0.0, "repetition_penalty": 1.05,
        },
      },
      "models": {"qwen3.8": {"name": "qwen3.8", "limit": {"context": 170000,
                                                          "output": 65536}}},
    },
    "p_plan": {
      "npm": "@openrouter/ai-sdk-provider",
      "options": {"baseURL": "https://HOST/v1", "apiKey": "SECRET",
                  "extraBody": {"chat_template_kwargs": {"enable_thinking": true,
                                                         "reasoning_effort": "xhigh"},
                                "temperature": 0.7}},
      "models": {"qwen3.8": {}},
    },
    "p_low": {
      "options": {"baseURL": "https://HOST/v1", "apiKey": "SECRET",
                  "extraBody": {"chat_template_kwargs": {"enable_thinking": true,
                                                         "reasoning_effort": "low"},
                                "thinking_token_budget": 2048}},
      "models": {"qwen3.8": {}},
    },
    "p_nothink": {
      "options": {"baseURL": "https://HOST/v1", "apiKey": "SECRET",
                  "extraBody": {"chat_template_kwargs": {"enable_thinking": false,
                                                         "reasoning_effort": "low"},
                                "thinking_token_budget": 1024,
                                "temperature": 0.35, "top_p": 0.8}},
      "models": {"qwen3.8": {}},
    },
  },
  "agent": {
    "build": {"mode": "primary", "model": "p_main/qwen3.8", "temperature": 0.35,
              "top_p": 0.95, "steps": 20,
              "prompt": "You are a careful coding agent. Paths like a//b stay."},
    "plan": {"mode": "primary", "model": "p_plan/qwen3.8", "tools": {"edit": false},
             "prompt": "Plan only."},
    "fast": {"mode": "primary", "model": "p_nothink/qwen3.8", "prompt": "Be quick."},
    "remote": {"mode": "primary", "model": "elsewhere/gpt", "prompt": "x"},
    "agi_mini_coder": {"mode": "subagent", "model": "p_low/qwen3.8",
                       "description": "Implements one assigned file.",
                       "tools": {"task": false, "webfetch": false},
                       "prompt": "You are the mini coder. Use `task` never."},
    "agi_explore": {"mode": "subagent", "model": "p_low/qwen3.8",
                    "description": "Read-only explorer of the repository.",
                    "tools": {"write": false, "edit": false, "task": false},
                    "prompt": "You are the explorer. Map the files."},
  },
  "plugin": ["/some/plugin", "opencode-antigravity-auth"],
}
"""


def toy_text() -> str:
    return (TOY.replace("SECRET", SECRETO).replace("HOST", HOST)
            .replace("HOMEDIR", str(pathlib.Path.home())))


def toy_file(tmp_path) -> pathlib.Path:
    p = tmp_path / "owner.jsonc"
    p.write_text(toy_text())
    return p


# ------------------------------------------------------------ config

def test_jsonc_strips_comments_but_not_strings():
    d = json.loads(oq.sin_comentarios(toy_text()))
    assert d["agent"]["build"]["prompt"].endswith("a//b stay.")
    assert d["permission"]["external_directory"]["*"] == "deny"
    assert json.loads(oq.sin_comentarios('{"a": "/* x */", "b": [1, 2,],}')) == \
        {"a": "/* x */", "b": [1, 2]}


@pytest.mark.parametrize("pensar,esfuerzo,esperado", [
    (True, "medium", (True, "high")),
    (True, "xhigh", (True, "xhigh")),
    (True, "low", (True, "low")),
    (True, "high", (True, "high")),
    (True, "max", (True, "xhigh")),
    (True, None, (True, "high")),
    (False, "low", (False, "off")),
    (None, "off", (False, "off")),
])
def test_effort_mapping(pensar, esfuerzo, esperado):
    assert oq.mapear_esfuerzo(pensar, esfuerzo)[:2] == esperado


def test_effort_mapping_rejects_unknown_level():
    with pytest.raises(SystemExit, match="sin mapeo"):
        oq.mapear_esfuerzo(True, "ultra")


def test_derived_config_points_local_and_keeps_agents(tmp_path):
    destino = tmp_path / "out" / "opencode.jsonc"
    texto, informe = oq.escribir_config(toy_file(tmp_path), destino, 8010, "q4",
                                        "dueño")
    assert oct(destino.stat().st_mode & 0o777) == "0o600"
    assert SECRETO not in texto and HOST not in texto
    c = json.loads(oq.sin_comentarios(destino.read_text()))
    assert set(c["provider"]) == {"p_main", "p_plan", "p_low", "p_nothink"}
    for p in c["provider"].values():
        assert p["options"]["baseURL"] == "http://127.0.0.1:8010/v1"
        assert p["options"]["apiKey"] == oq.CLAVE_FICTICIA
        assert list(p["models"]) == ["q4"]
        assert set(p["options"]["extraBody"]) <= oq.EXTRA_QUEDA | {oq.PRESUPUESTO}
    main = c["provider"]["p_main"]["options"]["extraBody"]
    assert main[oq.PRESUPUESTO] == 8192
    assert oq.PRESUPUESTO not in c["provider"]["p_nothink"]["options"]["extraBody"]
    assert main["chat_template_kwargs"] == {"enable_thinking": True,
                                            "reasoning_effort": "high"}
    assert (main["temperature"], main["top_p"], main["top_k"], main["min_p"],
            main["repetition_penalty"], main["max_tokens"]) == \
        (0.35, 0.95, 20, 0.08, 1.05, 32768)
    assert "headers" not in c["provider"]["p_main"]["options"]
    assert c["provider"]["p_plan"]["options"]["extraBody"]["chat_template_kwargs"][
        "reasoning_effort"] == "xhigh"
    assert c["provider"]["p_low"]["options"]["extraBody"]["chat_template_kwargs"][
        "reasoning_effort"] == "low"
    assert c["provider"]["p_nothink"]["options"]["extraBody"][
        "chat_template_kwargs"] == {"enable_thinking": False,
                                    "reasoning_effort": "off"}
    assert c["model"] == "p_main/q4"
    assert c["agent"]["build"]["model"] == "p_main/q4"
    assert c["agent"]["build"]["prompt"].startswith("You are a careful coding agent")
    assert c["agent"]["plan"]["tools"] == {"edit": False}
    assert "remote" not in c["agent"]
    assert "plugin" not in c and c["share"] == "disabled"
    assert c["permission"]["doom_loop"] == "deny"
    assert c["permission"]["external_directory"] == {
        "*": "deny", f"{oq.CAJA}/xdg/data/opencode/tool-output/*": "allow",
        "/tmp/opencode/*": "allow"}
    quitados = " ".join(informe["quitados"])
    for k in ("kv_transfer_params", "priority",
              "p_nothink.extraBody.thinking_token_budget (perfil sin pensamiento)",
              "options.headers", "plugin", "agent.remote"):
        assert k in quitados, k
    assert "p_main.extraBody.thinking_token_budget" not in quitados
    filas = oq.filas_mapeo(informe)
    assert any("p_main: dueno thinking=True effort=medium -> thinking=True "
               "effort=high" in f for f in filas), filas
    print("fila " + filas[0])


def test_history_reasoning_option(tmp_path):
    texto, informe = oq.escribir_config(toy_file(tmp_path), tmp_path / "h.jsonc",
                                        8010, "q4", "dueño")
    c = json.loads(oq.sin_comentarios(texto))
    for nombre in ("p_main", "p_plan", "p_low"):
        assert c["provider"][nombre]["models"]["q4"]["interleaved"] == \
            {"field": "reasoning"}, nombre
        assert c["provider"][nombre]["npm"] == oq.PAQUETE_OPENAI
    assert "interleaved" not in c["provider"]["p_nothink"]["models"]["q4"]
    assert "interleaved {field: reasoning} en 3" in oq.fila_config_historial(informe)
    texto, _ = oq.escribir_config(toy_file(tmp_path), tmp_path / "n.jsonc", 8010,
                                  "q4", "dueño", historial=False,
                                  paquete="openai-compatible")
    c = json.loads(oq.sin_comentarios(texto))
    assert all("interleaved" not in p["models"]["q4"]
               for p in c["provider"].values())
    assert {p["npm"] for p in c["provider"].values()} == {oq.PAQUETE_OPENAI}


def test_temperature_override_only_thinking_profiles(tmp_path):
    """Decision del dueno (07-12): temperatura 1 en los perfiles con pensamiento,
    lo demas del muestreo como el suyo; los sin pensamiento no se tocan."""
    texto, informe = oq.escribir_config(toy_file(tmp_path), tmp_path / "t.jsonc",
                                        8010, "q4", "dueño", temperatura=1.0)
    c = json.loads(oq.sin_comentarios(texto))
    main = c["provider"]["p_main"]["options"]["extraBody"]
    assert (main["temperature"], main["top_p"], main["top_k"], main["min_p"],
            main["presence_penalty"], main["repetition_penalty"]) == \
        (1.0, 0.95, 20, 0.08, oq.PRESENCIA_PENSANDO, 1.05)
    assert c["provider"]["p_plan"]["options"]["extraBody"]["temperature"] == 1.0
    off = c["provider"]["p_nothink"]["options"]["extraBody"]
    assert (off["temperature"], off["top_p"]) == (0.35, 0.8)
    assert c["agent"]["build"]["temperature"] == 1.0
    filas = oq.filas_muestreo(informe)
    assert any(f.startswith("muestreo     p_main pensando: temperature 1.0 "
                            "(dueño 0.35)") for f in filas), filas
    assert any(f.startswith("muestreo     p_nothink sin pensar: temperature 0.35 "
                            "(dueño)") for f in filas), filas


def test_presence_default_1_5_only_thinking_and_rederive_is_stable(tmp_path):
    """Guarda de DECISIONES 51: presence_penalty 1.5 por defecto en los perfiles
    con pensamiento (discusion 123 de Qwen4-35B-A3B), los sin pensamiento
    intactos; --presencia 0 vuelve al de antes. Volver a derivar desde una
    derivada da la misma config (una corrida puede usar como --origen la
    derivada de otra y cambiar solo la presencia)."""
    assert oq.PRESENCIA_PENSANDO == 1.5
    _, informe = oq.escribir_config(toy_file(tmp_path), tmp_path / "a.jsonc",
                                    8010, "q4", "dueño")
    a = json.loads(oq.sin_comentarios((tmp_path / "a.jsonc").read_text()))
    oq.escribir_config(tmp_path / "a.jsonc", tmp_path / "c.jsonc", 8010, "q4",
                       "dueño")
    c = json.loads(oq.sin_comentarios((tmp_path / "c.jsonc").read_text()))
    assert c == a
    oq.escribir_config(tmp_path / "a.jsonc", tmp_path / "b.jsonc", 8010, "q4",
                       "dueño", presencia=0.0)
    b = json.loads(oq.sin_comentarios((tmp_path / "b.jsonc").read_text()))
    for nombre in ("p_main", "p_plan", "p_low"):
        ea = a["provider"][nombre]["options"]["extraBody"]
        eb = b["provider"][nombre]["options"]["extraBody"]
        assert ea.pop("presence_penalty") == 1.5, nombre
        assert eb.pop("presence_penalty") == 0.0, nombre
    for d in (a, b):
        assert "presence_penalty" not in \
            d["provider"]["p_nothink"]["options"]["extraBody"]
    assert b == a
    filas = oq.filas_muestreo(informe)
    print("\n".join("fila " + f for f in filas))
    assert any(f.startswith("muestreo     p_main pensando: temperature 0.35 "
                            "(dueño); presence_penalty 1.5 (dueño 0.0)")
               for f in filas), filas
    assert any(f.startswith("muestreo     p_nothink sin pensar: temperature 0.35 "
                            "(dueño); resto") for f in filas), filas


def test_ficha_sampling(tmp_path):
    texto, _ = oq.escribir_config(toy_file(tmp_path), tmp_path / "f.jsonc", 8010,
                                  "q4", "ficha")
    c = json.loads(oq.sin_comentarios(texto))
    main = c["provider"]["p_main"]["options"]["extraBody"]
    assert {k: main[k] for k in ("temperature", "top_p", "top_k", "min_p",
                                 "presence_penalty", "repetition_penalty")} == \
        {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
         "presence_penalty": 0.0, "repetition_penalty": 1.0}
    assert c["agent"]["build"]["temperature"] == 1.0
    off = c["provider"]["p_nothink"]["options"]["extraBody"]
    assert (off["temperature"], off["presence_penalty"]) == (0.7, 1.5)


def test_thinking_budget_travels_unless_disabled(tmp_path):
    """El thinking_token_budget del dueno viaja en los perfiles con pensamiento;
    con --presupuesto no, no; el de un perfil sin pensamiento nunca."""
    texto, informe = oq.escribir_config(toy_file(tmp_path), tmp_path / "p.jsonc",
                                        8010, "q4", "dueño")
    filas = oq.filas_presupuesto(informe)
    print("\n".join("fila " + f for f in filas))
    assert any(f.startswith("presupuesto  ok  p_main pensando: thinking_token_budget "
                            "8192 viaja") for f in filas), filas
    assert any("p_nothink sin pensar: dueño 1024, no viaja: perfil sin pensamiento"
               in f for f in filas), filas
    assert any("p_low pensando: thinking_token_budget 2048 viaja" in f
               for f in filas), filas
    assert any("p_plan pensando: el dueño no pone presupuesto" in f
               for f in filas), filas
    texto, informe = oq.escribir_config(toy_file(tmp_path), tmp_path / "q.jsonc",
                                        8010, "q4", "dueño", presupuesto=False)
    c = json.loads(oq.sin_comentarios(texto))
    assert all(oq.PRESUPUESTO not in p["options"]["extraBody"]
               for p in c["provider"].values())
    assert any("p_main pensando: dueño 8192, no viaja (--presupuesto no)" in f
               for f in oq.filas_presupuesto(informe))


TOY_CAMBIOS = (
    V.Cambio("1", ("agi_mini_coder",), "Use `task` never.",
             "Use `subagent` only for agi_explore."),
    V.Cambio("2", ("build",), "Paths like a//b stay.",
             "Paths like a//b stay. Wait for every `<background-result>`."),
)


def test_variant_q4_rewrites_exactly_and_marks_points(tmp_path):
    """La variante reemplaza textos exactos (los que faltan cortan sin escribir) y
    cambia la estructura: explore/general apagados, el mini coder lanza solo
    agi_explore, los subagentes sin Code Mode, question, webfetch ni websearch."""
    destino = tmp_path / "v" / "opencode.jsonc"
    texto, informe = oq.escribir_config(toy_file(tmp_path), destino, 8010, "q4",
                                        "dueño", variante="q4",
                                        cambios=TOY_CAMBIOS)
    c = json.loads(oq.sin_comentarios(texto))
    ag = c["agent"]
    assert ag["agi_mini_coder"]["prompt"].endswith("only for agi_explore.")
    assert "background-result" in ag["build"]["prompt"]
    assert ag["explore"] == {"disable": True} and ag["general"] == {"disable": True}
    mini = ag["agi_mini_coder"]
    assert "task" not in mini["tools"]
    assert mini["permission"]["subagent"] == {"*": "deny", "agi_explore": "allow"}
    for nombre in ("agi_mini_coder", "agi_explore"):
        for h in V.SIN_CATALOGO:
            assert ag[nombre]["permission"][h] == "deny", (nombre, h)
    assert c["experimental"]["subagent_depth"] == 2
    assert {h: ag["build"]["permission"][h] for h in V.SIN_CODE_MODE} == \
        dict.fromkeys(V.SIN_CODE_MODE, "deny")
    assert "subagent" not in ag["build"]["permission"]
    fila = oq.fila_variante(informe)
    print("fila " + fila)
    assert fila.startswith("variante     ok  q4: ")
    assert "agi_mini_coder [1, 8, 9]" in fila and "build [2, 9]" in fila
    assert "explore [7]" in fila
    diff = (destino.parent / "variante.diff").read_text()
    assert "a//b stay. Wait for every `<background-result>`.\n" in diff
    assert "-{}\n+{\n" in diff  # cada linea del diff termina en su salto
    assert '"disable": true' in diff
    malos = (*TOY_CAMBIOS, V.Cambio("3", ("build", "plan"), "no such text", "x"))
    otro = tmp_path / "w" / "opencode.jsonc"
    with pytest.raises(oq.VarianteMal) as e:
        oq.escribir_config(toy_file(tmp_path), otro, 8010, "q4", "dueño",
                           variante="q4", cambios=malos)
    print(f"fila {e.value}")
    assert str(e.value).startswith("variante     MAL q4: 2 textos")
    assert "build punto 3" in str(e.value) and "plan punto 3" in str(e.value)
    assert not otro.exists() and not (otro.parent / "variante.diff").exists()


def test_variant_texts_found_in_shape():
    """Cada reemplazo de CAMBIOS es exacto, no vacio, y cambia algo (los textos
    reales se comprueban contra la config del dueno con ``config --variante q4``,
    fila ``variante``)."""
    for cb in V.CAMBIOS:
        assert cb.viejo and cb.viejo != cb.nuevo and cb.agentes, cb
        assert cb.punto in ("1", "1b", "2", "3", "4", "5", "6"), cb


def test_secret_leak_aborts_without_writing(tmp_path):
    p = tmp_path / "owner.jsonc"
    p.write_text(toy_text().replace("Plan only.", f"Plan only. key {SECRETO}"))
    destino = tmp_path / "no.jsonc"
    with pytest.raises(SystemExit, match="secretos") as e:
        oq.escribir_config(p, destino, 8010, "q4", "dueño")
    assert SECRETO not in str(e.value)
    assert not destino.exists()


# ------------------------------------------------------------ juez

def _uso(tool, input_, status="completed", error=None, pid=None):
    st = {"status": status, "input": input_}
    if error:
        st["error"] = error
    return {"type": "tool_use",
            "part": {"id": pid or f"p{id(input_)}{tool}{status}", "tool": tool,
                     "state": st}}


HERR = [{"type": "function", "function": {
    "name": "write", "parameters": {
        "type": "object", "required": ["path", "content"],
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "read", "parameters": {
            "type": "object", "required": ["path"],
            "properties": {"path": {"type": "string"},
                           "limit": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "shell", "parameters": {
            "type": "object", "properties": {"command": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "edit", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}}}}]
# Lo que opencode 2.4.2 escribio para una herramienta inexistente (escena
# unknown_tool, tanda cpu_opencode del 07-12).
NO_TOOL = ('No tool named "frobnicate" is currently available. Please use a tool '
           'from the available tool list.')


def test_judge_unknown_tool_by_text_and_by_structure():
    real = [_uso("frobnicate", {}, "error", NO_TOOL, pid="1")]
    assert [r["tipo"] for r in J.juzgar(real, [])["rotas"]] == ["inexistente"]
    raro = [_uso("frobnicate", {}, "error", "something else", pid="1"),
            _uso("read", {"path": "x"}, "error", "something else", pid="2")]
    j = J.juzgar(raro, [_pedido(1, content="x")])
    assert [(r["tipo"], r["herramienta"]) for r in j["rotas"]] == \
        [("inexistente", "frobnicate")]
    assert j["errores_validos"] == ["read: something else"]


def _pedido(n, content="", reasoning="", calls=(), finish="stop"):
    return {"n": n, "ruta": "/v1/chat/completions", "estado": 200,
            "pedido": {"tools": HERR},
            "respuesta": {"content": content, "reasoning": reasoning,
                          "tool_calls": [{"name": a, "arguments": b} for a, b in calls],
                          "finish_reason": finish,
                          "usage": {"prompt_tokens": 10, "completion_tokens": 5}}}


def test_judge_clean_session_and_valid_tool_errors():
    eventos = [_uso("read", {"path": "a.py"}, pid="1"),
               _uso("edit", {"path": "a.py"}, "error",
                    "Could not find oldString in a.py.", pid="2"),
               _uso("read", {"path": "a.py"}, pid="3"),
               {"type": "text", "part": {"text": "All done."}}]
    pedidos = [_pedido(1, calls=[("read", '{"path": "a.py"}')]),
               _pedido(2, content="All done.")]
    j = J.juzgar(eventos, pedidos)
    assert j["rotas"] == [] and j["loops"] == [] and j["fugas"] == []
    assert j["llamadas"] == 3 and j["llamadas_servidor"] == 1
    assert len(j["errores_validos"]) == 1 and j["texto_final"] == "All done."
    assert j["tokens"] == {"prompt": 20, "completion": 10}


def test_judge_flags_every_broken_kind():
    eventos = [
        _uso("shell", {}, "error", "The tool input could not be parsed as JSON, so "
             "the call was not executed.", pid="1"),
        _uso("edit", {"oldString": "x"}, "error",
             'Invalid arguments for tool "edit":\n- path: Missing key', pid="2"),
        _uso("frob", {}, "error", "Unknown tool 'frob'", pid="3"),
        _uso("invalid", {"tool": "x"}, "error", "whatever", pid="4"),
        {"type": "retry", "error": {"message": "HTTP 502"}},
        {"type": "error", "error": {"message": "Transport: ECONNRESET"}},
    ]
    pedidos = [
        _pedido(1, calls=[("write", '{"path": "a", "content": "b"')]),
        _pedido(2, calls=[("frob", "{}")]),
        _pedido(3, calls=[("read", '{"path": 3}')]),
        _pedido(4, calls=[("read", '{"path": "a", "limit": "10"}')]),
        _pedido(5, calls=[("write", '{"path": "a", "content": "b", "x": 1}')]),
        _pedido(6, calls=[("read", '["a"]')]),
    ]
    j = J.juzgar(eventos, pedidos)
    tipos = sorted(f"{r['lado']}/{r['tipo']}" for r in j["rotas"])
    assert tipos == sorted([
        "cliente/json", "cliente/esquema", "cliente/inexistente",
        "cliente/inexistente", "cliente/retry", "cliente/error",
        "servidor/json", "servidor/inexistente", "servidor/esquema",
        "servidor/esquema", "servidor/esquema", "servidor/esquema"]), tipos
    print("fila juez rotas " + J.resumen_rotas(j["rotas"]))


def test_judge_loops_leaks_and_cuts():
    misma = [_uso("read", {"path": "a.py"}, pid=str(i)) for i in range(3)]
    j = J.juzgar(misma, [])
    assert [x["tipo"] for x in j["loops"]] == ["llamada"]
    assert j["loops"][0]["veces"] == 3
    salteadas = [_uso("read", {"path": "a.py"}, pid="1"),
                 _uso("read", {"path": "b.py"}, pid="2"),
                 _uso("read", {"path": "a.py"}, pid="3")]
    assert J.juzgar(salteadas, [])["loops"] == []
    doom = [_uso("read", {"path": "a"}, "error",
                 "Permission denied: doom_loop", pid="1")]
    assert [x["tipo"] for x in J.juzgar(doom, [])["loops"]] == ["doom_loop"]
    tramo = "".join(chr(97 + i % 26) for i in range(250))
    pedidos = [_pedido(1, content="ok <tool_call>{}</tool_call>",
                       reasoning=("x" * 50 + tramo * 4) * 2, finish="length"),
               _pedido(2, content="</think> answer")]
    j = J.juzgar([], pedidos)
    assert j["fugas"] == ["</think> en el contenido (pedido 2)"]
    assert [r["tipo"] for r in j["rotas"]] == ["sin_analizar"]
    assert j["cortadas_tope_tokens"] == 1
    assert [x["tipo"] for x in j["loops"]] == ["texto"]
    assert J.juzgar([], [_pedido(1, reasoning="I will call <tool_call> now")])[
        "tool_call_en_razonamiento"] == 1


CRUDA = ("<tool_call>\n<function=edit>\n<parameter=path>\na.py\n</parameter>\n"
         "</function>\n</tool_call>")


def test_judge_unparsed_calls_count_per_call_not_per_tag():
    """La forma de la corrida real del 07-12 (rename_refactor, pedidos 5 y 8): una
    llamada entera en content, con otras bien analizadas o sola con fin stop."""
    pedidos = [_pedido(5, content=CRUDA, calls=[("read", '{"path": "b"}')],
                       finish="tool_calls"),
               _pedido(8, content=CRUDA + "\n" + CRUDA),
               _pedido(9, content="<function=write>\n<parameter=path>x")]
    j = J.juzgar([], pedidos)
    sin = [r for r in j["rotas"] if r["tipo"] == "sin_analizar"]
    assert len(sin) == 4 and {r["lado"] for r in sin} == {"cliente"}
    assert [r["herramienta"] for r in sin] == ["edit", "edit", "edit", "write"]
    assert j["fugas"] == [] and len(j["rotas"]) == 4
    print("fila juez sin analizar " + J.resumen_rotas(j["rotas"]))


def _con_sistema(r, texto, historial=()):
    r["pedido"]["messages"] = [{"role": "system", "content": texto},
                               {"role": "user", "content": "go"}, *historial]
    return r


def test_judge_subagent_calls_apart_and_history():
    asist = {"role": "assistant", "content": None, "tool_calls": [],
             "reasoning": "earlier thought"}
    pedidos = [
        _con_sistema(_pedido(1, reasoning="t", calls=[("read", '{"path": "a"}')]),
                     "MAIN"),
        _con_sistema(_pedido(2, reasoning="t", calls=[("read", '{"path": "b"}'),
                                                       ("read", '{"path": "c"}')]),
                     "SUB"),
        _con_sistema(_pedido(3, content="done"), "MAIN",
                     [asist, {"role": "assistant", "content": "x"}]),
    ]
    j = J.juzgar([], pedidos)
    assert (j["llamadas_servidor"], j["llamadas_subagentes"]) == (1, 2)
    assert j["historial"] == {"asistente": 2, "campos": {"reasoning": 1},
                              "respuestas_con_pensamiento": 2}
    v = {"historial": j["historial"]}
    assert oq.fila_historial([v], "reasoning").startswith(
        "historial pensamiento AVISO campo reasoning: 1/2")
    assert "MAL" in oq.fila_historial([v], "reasoning_content")
    todo = {"historial": {"asistente": 1, "campos": {"reasoning": 1},
                          "respuestas_con_pensamiento": 1}}
    assert oq.fila_historial([todo], "reasoning").startswith(
        "historial pensamiento ok  campo reasoning: 1/1")


SUB_HERR = HERR + [
    {"type": "function", "function": {"name": "subagent", "parameters": {
        "type": "object", "properties": {"agent": {"type": "string"},
                                         "prompt": {"type": "string"},
                                         "description": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "shell", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}}}}]


def _deleg(agente, prompt):
    return ("subagent", json.dumps({"agent": agente, "prompt": prompt,
                                    "description": "d"}))


def test_judge_agent_metrics_scope_infra_and_budget():
    """Delegaciones y lotes, pedidos por sesion hija, pensamiento por respuesta,
    archivos fuera del encargo y git stash, infraestructura creada, el primer
    pedido de cada agente, el presupuesto (pasado, al tope) y un 400 del servidor
    como servidor/http con su texto."""
    def p(n, sis, usuario, calls=(), razon=None, presupuesto=None, uso=None):
        r = _con_sistema(_pedido(n, calls=calls), sis)
        r["pedido"]["messages"][1]["content"] = usuario
        r["pedido"]["tools"] = SUB_HERR
        if presupuesto:
            r["pedido"]["thinking_token_budget"] = presupuesto
        u = r["respuesta"]["usage"]
        u["prompt_tokens"] = uso or 100 * n
        if razon is not None:
            u["completion_tokens_details"] = {"reasoning_tokens": razon}
        return r

    b, m = "You are the builder.", "You are the mini coder."
    pedidos = [
        p(1, b, "do it", [_deleg("agi_mini_coder", "Edit toyshop/a.py only"),
                          _deleg("agi_mini_coder", "Edit toyshop/b.py only"),
                          _deleg("agi_test_loop", "Test toyshop/a.py")],
          razon=100, presupuesto=100, uso=5000),
        p(2, m, "Edit toyshop/a.py only",
          [("write", '{"path": "/tmp/caja/repo/toyshop/a.py", "content": "x"}'),
           ("write", '{"path": "toyshop/c.py", "content": "x"}')],
          razon=40, presupuesto=4096, uso=3000),
        p(3, m, "Edit toyshop/a.py only", [("shell", '{"command": "git stash"}')],
          razon=5000, presupuesto=4096),
        p(4, m, "Edit toyshop/b.py only",
          [("write", '{"path": "Makefile", "content": "test:"}'),
           ("shell", '{"command": "python3 -m venv .venv"}')], razon=10),
        p(5, b, "do it"),
    ]
    pedidos.append({"n": 6, "ruta": "/v1/chat/completions", "estado": 400,
                    "pedido": {"thinking_token_budget": 10},
                    "respuesta": {"error": {"message": "thinking_token_budget is "
                                                       "not supported"}}})
    j = J.juzgar([], pedidos)
    assert j["delegaciones"] == {"agi_mini_coder": 2, "agi_test_loop": 1}
    assert j["lotes"] == 1
    assert j["pedidos_por_subagente"] == [1, 1, 2]  # la 6 (400) va sin sistema
    assert j["razon_tokens"] == {"principal": [100], "subagentes": [40, 5000, 10]}
    assert j["fuera_de_alcance"] == [
        "write toyshop/c.py sin nombrar en el encargo (pedido 2)",
        "git stash (pedido 3)",
        "write Makefile sin nombrar en el encargo (pedido 4)"], j["fuera_de_alcance"]
    assert len(j["infra"]) == 2, j["infra"]
    assert [(x["sistema"], x["prompt_tokens"]) for x in j["primeros_pedidos"]] == \
        [(b, 5000), (m, 3000), ("", None)]
    http = [r for r in j["rotas"] if r["tipo"] == "http"]
    assert http and http[0]["detalle"] == ("400: thinking_token_budget is not "
                                           "supported"), j["rotas"]
    assert "servidor/http 1" in J.resumen_rotas(j["rotas"])
    vs = [{"id": "fix_bug", **j}]
    config = {"agent": {"build": {"prompt": b}, "agi_mini_coder": {"prompt": m}}}
    filas, bien = oq.filas_agentes(vs, config)
    for f in filas:
        print("fila " + f)
    assert not bien  # 5000 > 4096 + holgura
    texto = "\n".join(filas)
    assert ("delegaciones ok  pedidas 3 {'agi_mini_coder': 2, 'agi_test_loop': 1}; "
            "corrieron 3 sesiones hijas") in texto
    assert "lotes        ok  1 respuestas" in texto
    assert "pedidos por subagente ok  mediana 1, máx 2 (3 sesiones hijas)" in texto
    assert "fuera de alcance MAL 3" in texto and "infra no pedida MAL 2" in texto
    assert "agi_mini_coder 3000 (mediana de 1), build 5000 (mediana de 1)" in texto
    assert ("presupuesto pensamiento MAL 4 respuestas con presupuesto, 3 con tokens "
            "de razonamiento; pasadas por más de 8: 1") in texto
    assert "al tope (cierre forzado) 1, de esas con llamada bien analizada 1" in texto


DEPTH = ('{"error":{"type":"tool.execution","message":"Subagent depth limit '
         'reached (1). Increase \\"experimental.subagent_depth\\" to allow nested '
         'subagents."},"content":[]}')


def test_judge_counts_rejected_delegations_apart():
    """Una delegacion que opencode rechaza (vuelve con error, como el limite de
    anidado de 2.4.2) va aparte de las que corrieron; la fila es MAL."""
    m = "You are the mini coder."
    r1 = _con_sistema(_pedido(1, calls=[_deleg("agi_explore", "map")]), m)
    r1["respuesta"]["tool_calls"][0]["id"] = "c1"
    r2 = _con_sistema(_pedido(2, content="Done."), m, historial=[
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "subagent", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": DEPTH}])
    j = J.juzgar([], [r1, r2])
    assert j["delegaciones"] == {"agi_explore": 1}
    assert len(j["rechazadas"]) == 1 and "depth limit" in j["rechazadas"][0]
    filas, _ = oq.filas_agentes([{"id": "x", **j}], None)
    print("fila " + filas[0])
    assert filas[0].startswith("delegaciones MAL pedidas 1")
    assert "corrieron 0 sesiones hijas" in filas[0] and "rechazadas 1" in filas[0]


def _resp_con_piezas(piezas, calls=()):
    contenido = "".join(t for c, t, _ in piezas if c == "content")
    return {"content": contenido, "tool_calls": [{"name": n, "arguments": a}
                                                 for n, a in calls],
            "token_ids": [i for _, _, ids in piezas for i in ids],
            "piezas": [{"campo": c, "texto": t, "ids": ids} for c, t, ids in piezas]}


def test_marks_control_token_or_text():
    texto = _resp_con_piezas([("reasoning", "hmm", [1]),
                              ("content", "<tool_call>", [27, 14, 88]),
                              ("content", "\n<function=edit>", [5])])
    ms, ap = J.marcas(texto, CONTROL)
    assert ms == [{"marca": "texto", "ids": [27, 14, 88]}] and ap == "texto"
    control = _resp_con_piezas([("content", "<tool_call>", [CONTROL])])
    assert J.marcas(control, CONTROL) == (
        [{"marca": "token de control", "ids": [CONTROL]}], "control")
    analizada = _resp_con_piezas([("tool_calls", "", [CONTROL, 3])],
                                 calls=[("read", "{}")])
    assert J.marcas(analizada, CONTROL) == ([], "control")
    viejo = {"content": "<tool_call>x</tool_call>", "tool_calls": []}
    assert J.marcas(viejo, CONTROL) == ([{"marca": "sin ids", "ids": []}],
                                        "sin ids")
    assert J.marcas({"content": "hola"}, CONTROL) == ([], None)
    v = {"id": "s", "marcas": [{"pedido": 5, "marca": "texto", "ids": [27]}],
         "aperturas": {"control": 3, "texto": 1}}
    assert oq.filas_marcas([v]) == ["marca        s pedido 5: <tool_call> texto "
                                    "(ids [27])"]
    assert oq.fila_aperturas([v]).startswith("aperturas    MAL")
    assert oq.id_control() in (CONTROL, None)
    print(f"fila id de <tool_call> en el tokenizer oficial: {oq.id_control()}")


def test_recorder_asks_for_ids_and_hides_them(tmp_path):
    """El Grabador pide ``return_token_ids``, guarda los ids y devuelve el SSE con
    ``token_ids`` en null, igual que sin el pedido."""
    import http.client
    import socket

    f = Falso(_escribir)
    sock = str(tmp_path / "s")
    jsonl = tmp_path / "p.jsonl"
    cuerpo = json.dumps({"model": "q4", "stream": True, "tools": HERR,
                         "messages": [{"role": "user", "content": "go"}]})

    class Unix(http.client.HTTPConnection):
        def connect(self):
            self.sock = socket.socket(socket.AF_UNIX)
            self.sock.connect(sock)

    try:
        with red.Grabador(sock, f.url, str(jsonl)):
            c = Unix("x")
            c.request("POST", "/v1/chat/completions", body=cuerpo,
                      headers={"Content-Type": "application/json"})
            visto = c.getresponse().read().decode()
            c.close()
    finally:
        f.close()
    assert f.pedidos[0].get("return_token_ids") is True
    trozos = [json.loads(x[5:]) for x in visto.splitlines()
              if x.startswith("data: {")]
    assert trozos and all(ch.get("token_ids") is None
                          for t in trozos for ch in t["choices"])
    assert "write" in visto and PENSAMIENTO in visto
    fila = red.leer_jsonl(jsonl)[0]
    assert fila["agregado"] == {"return_token_ids": True}
    assert "return_token_ids" not in fila["pedido"]
    assert CONTROL in fila["respuesta"]["token_ids"]
    assert fila["respuesta"]["tool_calls"][0]["name"] == "write"
    print(f"fila grabador ids: pedido con return_token_ids, {len(trozos)} trozos al "
          f"cliente sin ids, grabados {fila['respuesta']['token_ids']}")


def test_schema_checker():
    s = {"type": "object", "required": ["a"],
         "properties": {"a": {"type": "integer"},
                        "b": {"type": ["string", "null"]},
                        "c": {"type": "array", "items": {"enum": [1, 2]}},
                        "d": {"anyOf": [{"type": "string"}, {"type": "number"}]}}}
    assert J.esquema({"a": 1, "b": None, "c": [1, 2], "d": 2.5}, s) == []
    assert J.esquema({"a": 1.0}, s) == []
    assert J.esquema({"a": True}, s)
    assert J.esquema({}, s) == ["$.a: falta"]
    assert J.esquema({"a": 1, "c": [3]}, s)
    assert J.esquema({"a": 1, "d": []}, s)


def test_rebuild_sse_response():
    sse = "".join("data: " + json.dumps(x) + "\n\n" for x in [
        {"choices": [{"index": 0, "delta": {"role": "assistant",
                                            "reasoning_content": "think "}}]},
        {"choices": [{"index": 0, "delta": {"reasoning": "more"}}]},
        {"choices": [{"index": 0, "delta": {"content": "Hi"}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "write",
                                                  "arguments": '{"pa'}}]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": 'th": "a"}'}}]}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    ]) + "data: [DONE]\n\n"
    r = red.rearmar(sse.encode())
    assert r["reasoning"] == "think more" and r["content"] == "Hi"
    assert r["tool_calls"] == [{"id": "c1", "name": "write",
                                "arguments": '{"path": "a"}'}]
    assert r["finish_reason"] == "tool_calls" and r["usage"]["prompt_tokens"] == 7


# ------------------------------------------------------------ comandos

def test_commands(tmp_path):
    argv = oq.comando_opencode("build", "p_main/q4", "do it", "q4-x")
    assert argv[:5] == [str(oq.OPENCODE), "run", "--standalone", "--format", "json"]
    assert argv[argv.index("--agent") + 1] == "build"
    assert argv[argv.index("-m") + 1] == "p_main/q4" and argv[-1] == "do it"
    cmd = oq.comando_caja(tmp_path / "s", tmp_path / "r", 8010, argv, None)
    assert cmd[0] == "systemd-run" and "bwrap" in cmd
    assert "--unshare-all" in cmd and "--share-net" not in cmd
    assert "--clearenv" in cmd
    i = cmd.index("--bind")
    assert cmd[i:i + 6] == ["--bind", str(tmp_path / "s"), oq.CAJA,
                            "--bind", str(tmp_path / "r"), oq.RED]
    entorno = {cmd[k + 1]: cmd[k + 2] for k, x in enumerate(cmd) if x == "--setenv"}
    assert entorno["OPENCODE_CONFIG"] == f"{oq.CAJA}/opencode.jsonc"
    assert entorno["HOME"] == f"{oq.CAJA}/casa"
    assert entorno["XDG_DATA_HOME"].startswith(oq.CAJA)
    assert not [k for k in entorno if "KEY" in k or "TOKEN" in k]
    tapados = {cmd[k + 1] for k, x in enumerate(cmd) if x == "--tmpfs"}
    casa = pathlib.Path.home()
    for d in (".config", ".claude", ".local/share/opencode"):
        if (casa / d).exists():
            assert str(casa / d) in tapados, d
    assert cmd[-len(argv):] == argv and "opencode_red.py" in " ".join(cmd)
    assert oq.extra_servidor("qwen4", "qwen4") == (
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4")
    assert oq.analizador_registrado("tool", "qwen3_xml")
    assert oq.analizador_registrado("reasoning", "qwen3")
    assert not oq.analizador_registrado("tool", "no_such_parser")
    print(f"fila qwen4 registrado en este arbol: tool "
          f"{oq.analizador_registrado('tool', 'qwen4')}, reasoning "
          f"{oq.analizador_registrado('reasoning', 'qwen4')}")


def test_pensar_caja_command_unchanged(tmp_path):
    import pensar_caja

    cmd = pensar_caja.comando(tmp_path, "p.py", None)
    i = cmd.index("bwrap")
    assert cmd[i:i + 7] == ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev",
                            "--proc"]
    assert cmd[i + 7:] == [
        "/proc", "--tmpfs", *cmd[i + 9:cmd.index("/tmp")], "/tmp",
        "--bind", str(tmp_path), "/tmp/caja", "--chdir", "/tmp/caja",
        "--unshare-all", "--die-with-parent", "--new-session", "--setenv", "HOME",
        "/tmp/caja", sys.executable, "-I", "p.py"]
    assert "--clearenv" not in cmd


# ------------------------------------------------------------ tareas

def _sustituir(repo, nombre, viejo, nuevo):
    p = repo / nombre
    p.write_text(p.read_text().replace(viejo, nuevo))


SLUG_OK = ("import re\n\n\ndef slugify(text):\n"
           "    words = re.findall(r'[a-z0-9]+', text.lower())\n"
           "    return '-'.join(words)\n")


def _solucion(t, repo):
    """Lo que haria un agente que resuelve ``t``: cambios al repo y texto final."""
    texto = ""
    w = lambda n, s: (repo / n).parent.mkdir(parents=True, exist_ok=True) or \
        (repo / n).write_text(s)  # noqa: E731
    if t.id == "read_constant":
        texto = "3"
    elif t.id == "find_definition":
        texto = "toyshop/pricing.py"
    elif t.id == "edit_constant":
        _sustituir(repo, "toyshop/config.py", "MAX_RETRIES = 3", "MAX_RETRIES = 5")
    elif t.id == "create_file":
        w("toyshop/version.py", 'VERSION = "1.2.0"\n')
    elif t.id == "failing_test_name":
        texto = f"The failing test is {T.FALLA}."
    elif t.id in ("fix_bug", "es_arreglo"):
        w("toyshop/text.py", SLUG_OK)
    elif t.id == "add_function_with_test":
        (repo / "toyshop/stats.py").write_text(
            T.REPO["toyshop/stats.py"] + "\n\ndef median(values):\n"
            "    v = sorted(values)\n    if not v:\n        raise ValueError('e')\n"
            "    m = len(v) // 2\n"
            "    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2\n")
        (repo / "tests/test_stats.py").write_text(
            T.REPO["tests/test_stats.py"].replace("import mean", "import mean, median")
            + "\n    def test_median(self):\n"
              "        self.assertEqual(median([3, 1, 2]), 2)\n")
    elif t.id == "rename_refactor":
        for n in ("toyshop/pricing.py", "toyshop/orders.py", "tests/test_pricing.py"):
            _sustituir(repo, n, "calc_total", "compute_total")
    elif t.id == "no_tools_question":
        texto = "A generator is a function that uses yield. It produces values lazily."
    elif t.id == "cli_flag":
        _sustituir(repo, "toyshop/cli.py", '    a = ap.parse_args(argv)\n'
                   '    print(f"hello {a.name}")',
                   '    ap.add_argument("--shout", action="store_true")\n'
                   '    a = ap.parse_args(argv)\n    msg = f"hello {a.name}"\n'
                   '    print(msg.upper() if a.shout else msg)')
    elif t.id == "json_settings":
        w("config/settings.json", '{"debug": false, "port": 8080, '
          '"log_level": "info"}\n')
    elif t.id == "write_test":
        w("tests/test_inventory.py",
          "import unittest\nfrom toyshop.inventory import restock\n\n\n"
          "class T(unittest.TestCase):\n    def test_neg(self):\n"
          "        with self.assertRaises(ValueError):\n"
          "            restock({}, 'a', -1)\n\n    def test_add(self):\n"
          "        self.assertEqual(restock({}, 'a', 2), 2)\n")
    elif t.id == "list_modules":
        texto = "pricing.py orders.py inventory.py stats.py cli.py config.py text.py"
    elif t.id == "tricky_quotes":
        w("notes/quote.txt", T.QUOTES + "\n")
    elif t.id == "html_constant":
        (repo / "toyshop/text.py").write_text(
            T.REPO["toyshop/text.py"] + f"\n\nCARD_TEMPLATE = {T.HTML!r}\n\n\n"
            "def card(name):\n    return CARD_TEMPLATE.format(name=name)\n")
    elif t.id == "two_files_summary":
        texto = "MAX_RETRIES = 3, TIMEOUT_SECONDS = 30; TAX_RATE = 0.21"
    elif t.id == "es_funcion":
        w("toyshop/numeros.py", "def es_par(n):\n    return n % 2 == 0\n")
        w("tests/test_numeros.py",
          "import unittest\nfrom toyshop.numeros import es_par\n\n\n"
          "class T(unittest.TestCase):\n    def test_par(self):\n"
          "        self.assertTrue(es_par(2))\n")
    elif t.id == "es_pregunta":
        texto = "Aplica un descuento. Con 150 lanza ValueError."
    elif t.id == "es_leeme":
        w("docs/LEEME.md", "# Tienda\n\n- pricing: precios\n- inventory: stock\n")
    elif t.id == "web_about_page":
        w("about.html", '<link rel="stylesheet" href="css/about.css">\n'
          '<section class="about-hero"><ul id="team"></ul></section>\n'
          '<script src="js/about.js"></script>\n')
        w("css/about.css", ".about-hero { padding: 2rem; }\n")
        w("js/about.js", "(function () {\n  function teamMembers() {\n"
          "    return [{ name: 'Ana', role: 'owner' }, { name: 'Bo', role: 'dev' },\n"
          "            { name: 'Cy', role: 'ops' }];\n  }\n"
          "  const api = { teamMembers };\n"
          "  if (typeof module !== 'undefined') module.exports = api;\n"
          "  else window.About = api;\n})();\n")
    elif t.id == "web_newsletter":
        _sustituir(repo, "index.html", "    <p>tiendita, a toy shop.</p>\n",
                   "    <p>tiendita, a toy shop.</p>\n"
                   '    <form id="newsletter">\n'
                   '      <input type="email" name="email" required>\n'
                   '      <button type="submit">Subscribe</button>\n'
                   "    </form>\n")
        (repo / "css/style.css").write_text(T.TIENDITA["css/style.css"]
                                            + "#newsletter { margin: 1rem 0; }\n")
    elif t.id == "web_currency":
        _sustituir(repo, "js/config.js", "    SHIPPING_CENTS: 500,\n",
                   '    SHIPPING_CENTS: 500,\n    CURRENCY: "EUR",\n')
        _sustituir(repo, "js/products.js", "(function () {\n",
                   "(function () {\n  const config = typeof module !== 'undefined'\n"
                   "    ? require('./config.js') : window.Config;\n")
        _sustituir(repo, "js/products.js", '    return "$" + (cents / 100).toFixed(2);',
                   "    const s = config.CURRENCY === 'EUR' ? '\u20ac' : '$';\n"
                   "    return s + (cents / 100).toFixed(2);")
        _sustituir(repo, "index.html", '    <span id="cart-count">0</span>\n',
                   '    <span id="cart-count">0</span>\n'
                   '    <span id="currency"></span>\n')
        _sustituir(repo, "js/app.js", "  let cart = {};\n",
                   "  let cart = {};\n  document.getElementById('currency')"
                   ".textContent = window.Config.CURRENCY;\n")
        _sustituir(repo, "tests/products.test.js", '"$12.50"', "'\u20ac12.50'")
    elif t.id == "es_envio":
        _sustituir(repo, "js/cart.js",
                   "    return subtotalCents > 0 ? config.SHIPPING_CENTS : 0;",
                   "    if (subtotalCents <= 0 || subtotalCents >= 5000) return 0;\n"
                   "    return config.SHIPPING_CENTS;")
        (repo / "tests/cart.test.js").write_text(
            T.TIENDITA["tests/cart.test.js"].replace(
                "const { addItem,", "const { shippingFor, addItem,")
            + "\ntest(\"free shipping from 50\", () => {\n"
            "  assert.strictEqual(shippingFor(5000), 0);\n});\n")
    else:
        raise AssertionError(f"sin solucion para {t.id}")
    return {"texto_final": texto, "llamadas": 0 if t.id == "no_tools_question" else 1}


def test_task_set():
    assert len(T.TAREAS) == len(T.POR_ID) >= 16
    assert sum(t.idioma == "es" for t in T.TAREAS) == 5
    assert sum(t.repo == "tiendita" for t in T.TAREAS) == 4
    assert {t.id for t in T.TAREAS if t.siembra} == {"fix_bug", "es_arreglo",
                                                    "failing_test_name"}
    assert 12 <= sum(t.idioma == "en" for t in T.TAREAS) <= 20
    assert all(not any(c in t.prompt for c in "áéíóúñ¿¡") or t.idioma == "es"
               for t in T.TAREAS)
    with pytest.raises(SystemExit, match="no existen"):
        T.elegir("read_constant,nope")


@caja
def test_toy_repos_start_green_and_the_bug_is_seeded_per_task(tmp_path):
    """toyshop y tiendita arrancan en verde; el bug de slugify esta solo en las
    tareas que lo siembran."""
    repo = T.armar_repo(tmp_path / "repo")
    assert (repo / ".git").is_dir()
    ok, detalle = T.pruebas(repo, None)
    assert ok and detalle == f"corridas {T.PRUEBAS_REPO} fallas 0", detalle
    for t in T.TAREAS:
        if t.repo != "toyshop":
            continue
        r = T.armar_repo(tmp_path / t.id, t)
        ok, detalle = T.pruebas(r, None)
        assert ok != bool(t.siembra), (t.id, detalle)
        if t.siembra:
            assert detalle == f"corridas {T.PRUEBAS_REPO} fallas 1", detalle
    web = T.armar_repo(tmp_path / "web", T.POR_ID["web_newsletter"])
    ok, detalle = T.pruebas_js(web, None)
    print(f"fila repos toyshop verde, bug sembrado en 3 tareas; tiendita {detalle}")
    assert ok and detalle == f"pasan {T.PRUEBAS_TIENDITA} fallan 0", detalle


@caja
def test_every_task_fails_untouched_and_passes_solved(tmp_path):
    malos = []
    for t in T.TAREAS:
        vacio = T.armar_repo(tmp_path / t.id / "vacio", t)
        ok, det = T.verificar(t, vacio, {"texto_final": "", "llamadas": 1}, None)
        if ok:
            malos.append(f"{t.id}: pasa sin hacer nada ({det})")
        bueno = T.armar_repo(tmp_path / t.id / "bueno", t)
        juicio = _solucion(t, bueno)
        ok, det = T.verificar(t, bueno, juicio, None)
        if not ok:
            malos.append(f"{t.id}: falla con la solucion ({det})")
    print(f"fila tareas {len(T.TAREAS)} comprobadas, malas {len(malos)}")
    assert not malos, malos


# ------------------------------------------------------------ servidor falso

PENSAMIENTO = "I should create hello.txt with the write tool."
CONTROL = 248058  # el id de <tool_call> en datos/q4-tok-oficial


class Falso:
    """Servidor OpenAI falso: /v1/models y /v1/chat/completions. Con herramientas y
    el ultimo mensaje del usuario contesta ``llamada`` (nombre, argumentos texto);
    despues de un resultado de herramienta, texto final. Con la llamada manda antes
    ``PENSAMIENTO`` en ``delta.reasoning``, como nuestro servidor."""

    def __init__(self, llamada=None, espera=None):
        self.llamada = llamada
        self.espera = espera  # segundos antes de contestar, segun el pedido
        self.pedidos = []
        falso = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path.rstrip("/").endswith("/models"):
                    self._json(200, {"object": "list", "data": [
                        {"id": "q4", "object": "model"}]})
                else:
                    self._json(404, {"error": "no"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                falso.pedidos.append(body)
                if falso.espera:
                    time.sleep(falso.espera(body))
                msgs = body.get("messages") or []
                herr = {(t.get("function") or {}).get("name"): t
                        for t in body.get("tools") or []}
                ultimo = msgs[-1]["role"] if msgs else "user"
                llamada = None
                if herr and ultimo == "user" and falso.llamada:
                    llamada = falso.llamada(herr, body)
                if llamada:
                    delta = {"role": "assistant", "content": None, "tool_calls": [
                        {"index": 0, "id": "call_1", "type": "function",
                         "function": {"name": llamada[0],
                                      "arguments": llamada[1]}}]}
                    fin = "tool_calls"
                else:
                    delta = {"role": "assistant", "content": "Done."}
                    fin = "stop"
                base = {"id": "x", "created": 0, "model": "q4"}
                if not body.get("stream"):
                    msg = {k: v for k, v in delta.items()}
                    if llamada:
                        msg["reasoning"] = PENSAMIENTO
                    self._json(200, {**base, "object": "chat.completion",
                                     "choices": [{"index": 0, "message": msg,
                                                  "finish_reason": fin}],
                                     "usage": {"prompt_tokens": 5,
                                               "completion_tokens": 3,
                                               "total_tokens": 8}})
                    return
                trozos = [] if not llamada else [
                    {**base, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {"role": "assistant",
                                                        "reasoning": PENSAMIENTO},
                                  "finish_reason": None}]}]
                trozos += [
                    {**base, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": delta,
                                  "finish_reason": None}]},
                    {**base, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {}, "finish_reason": fin}]},
                    {**base, "object": "chat.completion.chunk", "choices": [],
                     "usage": {"prompt_tokens": 5, "completion_tokens": 3,
                               "total_tokens": 8}},
                ]
                for k, t in enumerate(trozos):  # como vLLM: null sin el pedido
                    for c in t["choices"]:
                        c["token_ids"] = None
                        if body.get("return_token_ids"):
                            d = c["delta"]
                            c["token_ids"] = (
                                [CONTROL, 11, 12] if d.get("tool_calls")
                                else [500 + k] if d else [])
                cuerpo = "".join(f"data: {json.dumps(t)}\n\n" for t in trozos)
                cuerpo += "data: [DONE]\n\n"
                b = cuerpo.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@caja
def test_sandbox_probe_reaches_server_only_through_relay(tmp_path):
    f = Falso()
    try:
        ok, detalle = oq.sondear_red(tmp_path, f.url, "q4", None)
    finally:
        f.close()
    print(f"fila caja red {'ok' if ok else 'MAL'} {detalle}")
    assert ok, detalle


def _escribir(herr, body=None):
    props = (herr["write"]["function"].get("parameters") or {}).get("properties", {})
    ruta = "filePath" if "filePath" in props else "path"
    return "write", json.dumps({ruta: "hello.txt", "content": "hi from stub\n"})


ESCENAS = {
    "valid": (_escribir, []),
    "broken_json": (lambda h, b: ("write", '{"path": "hello.txt", "content": "hi"'),
                    ["json"]),
    "unknown_tool": (lambda h, b: ("frobnicate", "{}"), ["inexistente"]),
}


@caja
@con_opencode
@pytest.mark.parametrize("escena", list(ESCENAS))
def test_end_to_end_with_real_opencode(tmp_path, escena):
    llamada, esperadas = ESCENAS[escena]
    f = Falso(llamada)
    try:
        texto, _ = oq.escribir_config(toy_file(tmp_path), tmp_path / "c.jsonc",
                                      oq.PUERTO, "q4", "dueño")
        t = T.Tarea(f"e2e_{escena}", "en", "e2e", "Create hello.txt.",
                    lambda r, j, d: ((r / "hello.txt").is_file(), "hello.txt"))
        v = oq.correr_sesion(t, tmp_path, texto, f.url, "build", "p_main/q4", 180,
                             None)
    finally:
        f.close()
    sesion = tmp_path / "sesiones" / t.id
    err = (sesion / "stderr.log").read_text(errors="replace")[-600:]
    import candado_gpu

    adj = candado_gpu.datos() / "t" / "adj"
    adj.mkdir(parents=True, exist_ok=True)
    for nombre in ("events.jsonl", "stderr.log"):
        shutil.copy(sesion / nombre, adj / f"opencode_e2e_{escena}_{nombre}")
    eventos = red.leer_jsonl(sesion / "events.jsonl")
    print(f"fila e2e {escena} eventos: "
          f"{[e.get('type') for e in eventos]}; adjunto "
          f"{adj / f'opencode_e2e_{escena}_events.jsonl'}")
    bajado = sorted(str(x.relative_to(sesion)) for x in (sesion / "xdg").rglob("*")
                    if "openrouter" in x.name or x.name == "node_modules")
    print(f"fila e2e {escena} npm: en la caja sin red; paquetes en el xdg de la "
          f"sesion {bajado or 'ninguno'}; 'npm' en stderr "
          f"{'si' if 'npm' in err.lower() else 'no'}")
    for p in J.llamadas_cliente(eventos):
        st = p.get("state") or {}
        print(f"fila e2e {escena} cliente: tool {p.get('tool')!r}, status "
              f"{st.get('status')!r}, error {str(st.get('error'))[:160]!r}, output "
              f"{str(st.get('output'))[:160]!r}")
    print(f"fila e2e {escena}: codigo {v['codigo']}, llamadas {v['llamadas']} "
          f"(servidor {v['llamadas_servidor']}), rotas "
          f"{J.resumen_rotas(v['rotas'])}, herramientas {v['herramientas_usadas']}, "
          f"pedidos al falso {len(f.pedidos)}, texto {v['texto_final'][:40]!r}")
    assert f.pedidos, f"opencode never reached the stub: {err}"
    primero = f.pedidos[0]
    ctk = primero.get("chat_template_kwargs") or {}
    print(f"fila e2e {escena} enviado: chat_template_kwargs {ctk}, temperature "
          f"{primero.get('temperature')}, top_k {primero.get('top_k')}, min_p "
          f"{primero.get('min_p')}, tools {len(primero.get('tools') or [])}")
    assert ctk.get("reasoning_effort") == "high", primero.keys()
    assert primero.get("return_token_ids") is True
    grabados = red.leer_jsonl(sesion / "pedidos.jsonl")
    chat = [r for r in grabados if r["ruta"].endswith("/chat/completions")]
    assert all("return_token_ids" not in r["pedido"] for r in chat)
    print(f"fila e2e {escena} ids: el falso recibio return_token_ids; aperturas "
          f"{v['aperturas']}; marcas {v['marcas']}")
    assert "kv_transfer_params" not in primero and "priority" not in primero
    assert v["codigo"] == 0, err
    assert v["texto_final"] == "Done."
    tipos = sorted({r["tipo"] for r in v["rotas"]})
    if not esperadas:
        assert v["rotas"] == [], v["rotas"]
        assert (sesion / "repo/hello.txt").read_text() == "hi from stub\n"
        assert v["tarea_ok"]
    else:
        assert tipos == esperadas, v["rotas"]
        lados = {r["lado"] for r in v["rotas"]}
        assert lados == {"cliente", "servidor"}, v["rotas"]
    assert not os.path.exists(pathlib.Path.home() / ".sonda_opencode_q4")


MUESTREO_VISTO = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                  "presence_penalty", "max_tokens")
VARIANTES = {"openrouter+interleaved": "dueño",
             "openai-compatible+interleaved": "openai-compatible"}


@caja
@con_opencode
def test_history_reasoning_resent_by_real_opencode(tmp_path):
    """El pedido 2 (despues de la llamada) trae el pensamiento del turno 1 en el
    mensaje del asistente, en el campo que lee nuestro servidor (``reasoning``).
    Se prueban las dos formas del proveedor en la derivada; alcanza con una, y la
    fila dice cual anduvo."""
    anduvo = []
    for variante, paquete in VARIANTES.items():
        f = Falso(_escribir)
        carpeta = tmp_path / variante
        try:
            texto, _ = oq.escribir_config(toy_file(tmp_path), carpeta / "c.jsonc",
                                          oq.PUERTO, "q4", "dueño",
                                          paquete=paquete)
            t = T.Tarea("e2e_historial", "en", "e2e", "Create hello.txt.",
                        lambda r, j, d: ((r / "hello.txt").is_file(), "hello.txt"))
            v = oq.correr_sesion(t, carpeta, texto, f.url, "build", "p_main/q4",
                                 180, None)
        finally:
            f.close()
        asist = [m for p in f.pedidos[1:] for m in p.get("messages") or []
                 if m.get("role") == "assistant"]
        campos = sorted({c for m in asist for c in J.CAMPOS_PENSAMIENTO
                         if m.get(c)})
        bien = any(m.get(oq.CAMPO_PENSAMIENTO) == PENSAMIENTO for m in asist)
        primero = f.pedidos[0] if f.pedidos else {}
        ctk = primero.get("chat_template_kwargs")
        puesto = json.loads(oq.sin_comentarios(texto))["provider"]["p_main"][
            "options"]["extraBody"]
        claves = [k for k in MUESTREO_VISTO if k in puesto]
        recibido = {k: primero.get(k) for k in claves}
        faltan = [k for k in claves if primero.get(k) != puesto[k]]
        print(f"fila historial pensamiento {variante} {'ok' if bien else 'MAL'} "
              f"campo {oq.CAMPO_PENSAMIENTO}: pedidos {len(f.pedidos)}, mensajes "
              f"del asistente {len(asist)}, campos con pensamiento {campos}, "
              f"claves {[sorted(m) for m in asist]}, chat_template_kwargs {ctk}, "
              f"codigo {v['codigo']}, rotas {J.resumen_rotas(v['rotas'])}")
        print(f"fila muestreo recibido {variante} "
              f"{'ok' if not faltan else 'MAL'}: {recibido}; no llegan o "
              f"cambian {faltan or 'ninguno'}; claves del pedido "
              f"{sorted(primero)}")
        if (bien and v["codigo"] == 0 and not v["rotas"] and ctk == puesto[
                "chat_template_kwargs"] and not faltan):
            anduvo.append(variante)
    print(f"fila historial pensamiento anduvo: {anduvo or 'ninguna'}")
    assert anduvo, "ninguna forma del proveedor reenvia el pensamiento"


def _sistema_de(body):
    for m in body.get("messages") or []:
        if m.get("role") == "system":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c)
    return ""


def _agente_falso(body):
    s = _sistema_de(body)
    for marca, nombre in (("careful coding agent", "build"),
                          ("the mini coder", "agi_mini_coder"),
                          ("the explorer", "agi_explore"),
                          # los prompts de la config del dueño
                          ("operating in the OpenCode agentic", "build"),
                          ("OpenCode's OPERATOR subagent", "agi_mini_coder"),
                          ("read-only EXPLORER subagent", "agi_explore")):
        if marca in s:
            return nombre
    return "?"


def _delegar(herr, body):
    """build delega en agi_mini_coder y este en agi_explore (si tiene la
    herramienta); despues de un resultado en segundo plano, texto."""
    ultimo = (body.get("messages") or [{}])[-1].get("content")
    if "subagent" not in herr or "background-result" in json.dumps(ultimo):
        return None
    destino = {"build": "agi_mini_coder",
               "agi_mini_coder": "agi_explore"}.get(_agente_falso(body))
    if not destino:
        return None
    return "subagent", json.dumps({"agent": destino, "description": "d",
                                   "prompt": "Look at toyshop/config.py."})


def _esperar_al_nieto(body):
    """El mini coder tarda en cerrar despues de lanzar a agi_explore, para que el
    subagente anidado llegue a pedir antes de que termine la corrida."""
    ultimo = (body.get("messages") or [{}])[-1]
    return 4.0 if (_agente_falso(body) == "agi_mini_coder"
                   and ultimo.get("role") == "tool") else 0.0


def _resultado_herramienta(bodies):
    for b in bodies:
        for m in b.get("messages") or []:
            if m.get("role") == "tool":
                return str(m.get("content"))[:200]
    return None


def _contador():
    """Cuenta tokens con el tokenizer oficial (datos/q4-tok-oficial); sin el, una
    cuenta aproximada de 4 caracteres por token. (contar, que)."""
    try:
        import candado_gpu
        from transformers import AutoTokenizer

        tk = AutoTokenizer.from_pretrained(candado_gpu.datos() / "q4-tok-oficial",
                                           trust_remote_code=True)
        return (lambda t: len(tk.encode(t, add_special_tokens=False))), \
            "tokenizer oficial"
    except Exception as e:  # noqa: BLE001
        return (lambda t: len(t) // 4), f"aprox 4 car/token ({type(e).__name__})"


@caja
@con_opencode
def test_variant_q4_agents_tools_and_prompt_size_with_real_opencode(tmp_path):
    """Con opencode 2.4.2 de verdad: en la variante q4 el builder no ve explore ni
    general; agi_mini_coder tiene la herramienta subagent y solo ve agi_explore (y
    la usa: subagente anidado); los subagentes no reciben execute, question,
    webfetch ni websearch. Fila con el tamano del primer pedido de cada agente
    (sistema + herramientas) en dueño y en q4, y el presupuesto que llega."""
    contar, como = _contador()
    vistos, rechazos = {}, {}
    for variante in ("dueño", "q4"):
        f = Falso(_delegar, _esperar_al_nieto)
        carpeta = tmp_path / variante
        try:
            texto, _ = oq.escribir_config(toy_file(tmp_path), carpeta / "c.jsonc",
                                          oq.PUERTO, "q4", "dueño",
                                          variante=variante, cambios=TOY_CAMBIOS)
            t = T.Tarea("e2e_variante", "en", "e2e", "Delegate the work.",
                        lambda r, j, d: (True, "-"))
            v = oq.correr_sesion(t, carpeta, texto, f.url, "build", "p_main/q4",
                                 180, None)
        finally:
            f.close()
        por: dict = {}
        for body in f.pedidos:
            por.setdefault(_agente_falso(body), []).append(body)
        res = {}
        for nombre, bodies in por.items():
            b0 = bodies[0]
            herr = {(x.get("function") or {}).get("name"): x
                    for x in b0.get("tools") or []}
            desc = (herr.get("subagent") or {}).get("function", {}).get(
                "description", "")
            ven = sorted(x[2:].split(":")[0] for x in desc.splitlines()
                         if x.startswith("- "))
            tam = contar(_sistema_de(b0)) + contar(json.dumps(b0.get("tools") or []))
            print(f"fila variante e2e {variante} {nombre}: resultado de su primera "
                  f"herramienta {_resultado_herramienta(bodies)!r}")
            res[nombre] = {"pedidos": len(bodies), "herramientas": sorted(herr),
                           "ven": ven, "tokens": tam,
                           "presupuesto": b0.get("thinking_token_budget")}
            print(f"fila variante e2e {variante} {nombre}: pedidos {len(bodies)}, "
                  f"herramientas {sorted(herr)}, subagentes que ve {ven}, primer "
                  f"pedido {tam} tokens ({como}), thinking_token_budget "
                  f"{b0.get('thinking_token_budget')}")
        print(f"fila variante e2e {variante}: codigo {v['codigo']}, rotas "
              f"{J.resumen_rotas(v['rotas'])}, delegaciones {v['delegaciones']}, "
              f"rechazadas {v['rechazadas']}, sesiones hijas "
              f"{[h['pedidos'] for h in v['sesiones_hijas']]}")
        vistos[variante] = res
        rechazos[variante] = v["rechazadas"]
    for nombre in sorted(set(vistos["dueño"]) | set(vistos["q4"])):
        a = vistos["dueño"].get(nombre, {}).get("tokens")
        b = vistos["q4"].get(nombre, {}).get("tokens")
        print(f"fila tokens primer pedido {nombre}: dueño {a}, q4 {b}"
              + (f" ({b - a:+d})" if a and b else "") + f" ({como})")
    q4 = vistos["q4"]
    assert rechazos["q4"] == [], rechazos["q4"]
    assert q4["build"]["presupuesto"] == 8192
    for nombre in ("agi_mini_coder", "agi_explore"):  # p_low/q4 trae 2048
        assert q4.get(nombre, {}).get("presupuesto") == 2048, nombre
    assert not [h for h in q4["build"]["herramientas"]
                if h not in V.QUEDA_CON_EDIT
                and any(fnmatch.fnmatchcase(h, p) for p in V.SIN_CODE_MODE)]
    assert "subagent" in q4["build"]["herramientas"]
    assert "explore" not in q4["build"]["ven"] and "general" not in q4["build"]["ven"]
    assert {"agi_mini_coder", "agi_explore"} <= set(q4["build"]["ven"])
    assert "explore" in vistos["dueño"]["build"]["ven"]
    assert "agi_mini_coder" in q4, "el builder no llego a lanzar el mini coder"
    assert q4["agi_mini_coder"]["ven"] == ["agi_explore"], q4["agi_mini_coder"]
    assert "agi_explore" in q4, "el agi_explore lanzado por el mini coder no corrio"
    assert q4["agi_explore"]["pedidos"] >= 1
    for nombre in ("agi_mini_coder", "agi_explore"):
        quedan = [h for h in q4[nombre]["herramientas"]
                  if h not in V.QUEDA_CON_EDIT
                  and any(fnmatch.fnmatchcase(h, p) for p in V.SIN_CATALOGO)]
        assert not quedan, (nombre, quedan)


ANTES = sorted(oq.ORIGEN.parent.glob(oq.ORIGEN.name + ".antes-*"))


def _tapar(texto, dueno):
    vals, hosts = oq.secretos(dueno)
    for x in sorted(vals | hosts, key=len, reverse=True):
        texto = texto.replace(x, "<tapado>")
    return texto


def _agentes_vistos(f, contar):
    por: dict = {}
    for body in f.pedidos:
        por.setdefault(_agente_falso(body), []).append(body)
    res = {}
    for nombre, bodies in por.items():
        b0 = bodies[0]
        herr = {(x.get("function") or {}).get("name"): x
                for x in b0.get("tools") or []}
        desc = (herr.get("subagent") or {}).get("function", {}).get("description", "")
        res[nombre] = {
            "pedidos": len(bodies), "herramientas": sorted(herr),
            "ven": sorted(x[2:].split(":")[0] for x in desc.splitlines()
                          if x.startswith("- ")),
            "tokens": contar(_sistema_de(b0)) + contar(json.dumps(b0.get("tools")
                                                                  or []))}
    return res


@caja
@con_opencode
@pytest.mark.skipif(not oq.ORIGEN.is_file() or not ANTES,
                    reason="no owner config or no .antes-* backup next to it")
def test_owner_config_as_edited_accepted_and_runs(tmp_path):
    """La config del dueño editada el 08-12 (una COPIA; el original no se toca):
    opencode 2.4.2 la acepta en la caja (debug config, igual que el respaldo), y
    la derivada SIN reescrituras (``--variante dueño``) hace correr build ->
    agi_mini_coder -> agi_explore contra el servidor falso, con los subagentes sin
    Code Mode y los primarios con el; ``--variante q4`` la reconoce como ya
    aplicada."""
    copias = {}
    for nombre, src in (("antes", ANTES[-1]), ("ahora", oq.ORIGEN)):
        copias[nombre] = tmp_path / f"{nombre}.jsonc"
        shutil.copyfile(src, copias[nombre])
        os.chmod(copias[nombre], 0o600)
    dueno = oq.leer_jsonc(copias["ahora"])
    try:
        # a) opencode la acepta
        codigos = {}
        for nombre, copia in copias.items():
            sesion = tmp_path / f"a_{nombre}"
            oq.preparar_sesion(sesion, copia.read_text(), con_repo=False)
            f = Falso()
            try:
                codigo, _ = oq.correr_en_caja(
                    sesion, f.url, oq.PUERTO,
                    [str(oq.OPENCODE), "debug", "config", "--standalone"], None, 90,
                    chdir=oq.CAJA)
            finally:
                f.close()
            err = (sesion / "stderr.log").read_text()
            malas = [x for x in err.splitlines()
                     if re.search(r"error|invalid|unrecognized|expected", x, re.I)]
            salida = (sesion / "events.jsonl").read_text()
            codigos[nombre] = (codigo, len(malas))
            print(f"fila dueño debug config {nombre}: codigo {codigo}, salida "
                  f"{len(salida)} car, lineas de error {len(malas)}"
                  + (f": {_tapar(malas[0], dueno)[:160]!r}" if malas else ""))
            for x in (sesion / "events.jsonl", sesion / "opencode.jsonc"):
                x.unlink(missing_ok=True)
        assert codigos["ahora"] == (0, 0), codigos
        # b) derivada sin reescrituras, punta a punta
        contar, como = _contador()
        vistos, rechazos = {}, {}
        for nombre, copia in copias.items():
            f = Falso(_delegar, _esperar_al_nieto)
            carpeta = tmp_path / f"b_{nombre}"
            try:
                texto, _ = oq.escribir_config(copia, carpeta / "c.jsonc", oq.PUERTO,
                                              "q4", "dueño", variante="dueño")
                modelo = oq.modelo_del_agente(oq.leer_jsonc(carpeta / "c.jsonc"),
                                              "build")
                t = T.Tarea("e2e_dueno", "en", "e2e", "Delegate the work.",
                            lambda r, j, d: (True, "-"))
                v = oq.correr_sesion(t, carpeta, texto, f.url, "build", modelo, 180,
                                     None)
            finally:
                f.close()
            vistos[nombre] = _agentes_vistos(f, contar)
            rechazos[nombre] = v["rechazadas"]
            for ag, r in sorted(vistos[nombre].items()):
                print(f"fila dueño e2e {nombre} {ag}: pedidos {r['pedidos']}, "
                      f"herramientas {r['herramientas']}, subagentes que ve "
                      f"{r['ven']}, primer pedido {r['tokens']} tokens ({como})")
            print(f"fila dueño e2e {nombre}: codigo {v['codigo']}, rotas "
                  f"{J.resumen_rotas(v['rotas'])}, delegaciones {v['delegaciones']}, "
                  f"rechazadas {v['rechazadas']}, sesiones hijas "
                  f"{[h['pedidos'] for h in v['sesiones_hijas']]}")
        for ag in sorted(set(vistos["antes"]) | set(vistos["ahora"])):
            a = vistos["antes"].get(ag, {}).get("tokens")
            b = vistos["ahora"].get(ag, {}).get("tokens")
            print(f"fila dueño tokens primer pedido {ag}: antes {a}, ahora {b}"
                  + (f" ({b - a:+d})" if a and b else "") + f" ({como})")
        ahora = vistos["ahora"]
        assert rechazos["ahora"] == [], rechazos["ahora"]
        assert ahora.get("agi_explore", {}).get("pedidos", 0) >= 1, ahora.keys()
        assert ahora["agi_mini_coder"]["ven"] == ["agi_explore"]
        assert "explore" not in ahora["build"]["ven"]
        assert "general" not in ahora["build"]["ven"]
        assert "execute" in ahora["build"]["herramientas"]  # primario con catalogo
        for ag in ("agi_mini_coder", "agi_explore"):
            quedan = [h for h in ahora[ag]["herramientas"]
                      if h not in V.QUEDA_CON_EDIT
                      and any(fnmatch.fnmatchcase(h, p) for p in V.SIN_CATALOGO)]
            assert not quedan, (ag, quedan)
        # c) la variante q4 la reconoce como ya aplicada
        texto, informe = oq.escribir_config(copias["ahora"], tmp_path / "c" / "q.jsonc",
                                            oq.PUERTO, "q4", "dueño", variante="q4")
        fila = informe["variante"]["fila"]
        print("fila dueño variante q4 sobre la editada: " + fila)
        assert not informe["variante"]["faltan"]
        assert len(informe["variante"]["ya"]) == sum(len(c.agentes)
                                                     for c in V.CAMBIOS)
    finally:
        for x in tmp_path.rglob("*.jsonc"):
            x.unlink(missing_ok=True)
