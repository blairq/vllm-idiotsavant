"""El camino de chat del fork arma los mismos ids que la plantilla oficial del Qwen4
(DECISIONES fila 42).

Camino de chat = lo que hace el servidor con ``--chat-template`` (la Jinja de
compatibilidad, obligatoria en el fork para abrir el chat): ``ChatCompletionRequest``
-> ``build_chat_params`` -> ``with_defaults(tools=tool.model_dump(), tokenize=False)``
(como ``OnlineRenderer.preprocess_chat``) -> ``HfRenderer.render_messages`` con el
``ModelConfig`` y el tokenizer reales del Qwen4 servido. Referencia:
``apply_chat_template`` del tokenizer oficial (``encoding_qwen4``) con los mismos
mensajes del cliente. Cualquier diferencia se cita token por token.
"""

import copy
import json
from types import SimpleNamespace

import pytest

import candado_gpu

DATOS = candado_gpu.datos()
MODELO = DATOS / "q4-w4r368-ple4"
PLANTILLA = DATOS / "q4-bf16" / "tokenizer-compat" / "chat_template.jinja"

LEER = {"type": "function", "function": {
    "name": "read_file", "description": "Read a file.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "Path."}}, "required": ["path"]}}}
BASH = {"type": "function", "function": {
    "name": "bash", "description": "Run a command.",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string"}, "timeout": {"type": "integer"}},
        "required": ["command"]}}}
TOOLS = [LEER, BASH]


def llamada(i, nombre, args):
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": nombre, "arguments": json.dumps(args)}}


SIS = {"role": "system", "content": "Sos un agente de codigo."}
U1 = {"role": "user", "content": "Lee src/a.py y corre los tests."}
A1 = {"role": "assistant", "content": "",
      "reasoning_content": "Primero leo el archivo y corro los tests.",
      "tool_calls": [llamada(0, "read_file", {"path": "src/a.py"}),
                     llamada(1, "bash", {"command": "pytest -q", "timeout": 60})]}
T1 = [{"role": "tool", "tool_call_id": "call_1", "content": "3 passed"},
      {"role": "tool", "tool_call_id": "call_0", "content": "def f():\n    return 1\n"}]
A2 = {"role": "assistant", "content": "Todo pasa.", "reasoning_content": "Listo."}
U2 = {"role": "user", "content": "Gracias, ahora agrega un test."}

CONVERSACIONES = {
    "sistema_usuario": ([SIS, U1], None),
    "con_tools": ([SIS, U1], TOOLS),
    "turno_con_llamadas_y_resultados": ([SIS, U1, A1, *T1], TOOLS),
    "historial_completo": ([SIS, U1, A1, *T1, A2, U2], TOOLS),
    "contenido_en_partes": ([{"role": "user", "content": [
        {"type": "text", "text": "Hola"}, {"type": "text", "text": " mundo"}]}], None),
}
NIVELES = {
    "off": {"reasoning_effort": "off", "enable_thinking": False},
    "low": {"reasoning_effort": "low", "enable_thinking": True},
    "high": {"reasoning_effort": "high", "enable_thinking": True},
    "xhigh": {"reasoning_effort": "xhigh", "enable_thinking": True},
    "solo_effort_low": {"reasoning_effort": "low"},
    "sin_nada": {},
}


@pytest.fixture(scope="module")
def camino():
    for p in (MODELO / "config.json", PLANTILLA):
        if not p.exists():
            pytest.skip(f"sin {p}")
    from vllm.config import ModelConfig
    from vllm.renderers.hf import HfRenderer
    from vllm.tokenizers.registry import cached_tokenizer_from_config

    mc = ModelConfig(model=str(MODELO), tokenizer=str(DATOS / "q4-tok-oficial"),
                     trust_remote_code=True, max_model_len=8192)
    tk = cached_tokenizer_from_config(mc)
    vc = SimpleNamespace(model_config=mc,
                         parallel_config=SimpleNamespace(_api_process_rank=0))
    return HfRenderer(vc, tk), tk, PLANTILLA.read_text()


def por_chat(camino, mensajes, tools, kwargs):
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )

    renderer, _, plantilla = camino
    pedido = ChatCompletionRequest(model="q4", messages=copy.deepcopy(mensajes),
                                   tools=tools, chat_template_kwargs=dict(kwargs))
    tool_dicts = ([t.model_dump() for t in pedido.tools]
                  if pedido.tools is not None else None)
    params = pedido.build_chat_params(plantilla, "auto").with_defaults(
        {"tools": tool_dicts, "tokenize": False})
    _, prompt = renderer.render_messages(pedido.messages, params)
    return list(prompt["prompt_token_ids"])


def oficial(tk, mensajes, tools, kwargs, generacion=True):
    r = tk.apply_chat_template(copy.deepcopy(mensajes), tools=tools,
                               add_generation_prompt=generacion, tokenize=True,
                               **kwargs)
    return list(r["input_ids"] if isinstance(r, dict) else r)


def diferencia(tk, a: list[int], b: list[int]) -> str:
    if a == b:
        return ""
    i = next((k for k, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
             min(len(a), len(b)))
    return (f"token {i} de {len(a)}/{len(b)}: chat {a[i:i + 4]} "
            f"{tk.decode(a[i:i + 12])!r} / oficial {b[i:i + 4]} "
            f"{tk.decode(b[i:i + 12])!r}")


def test_chat_igual_a_la_plantilla_oficial(camino):
    _, tk, _ = camino
    difs = []
    for nc, (mensajes, tools) in CONVERSACIONES.items():
        for nn, kw in NIVELES.items():
            for preserve in (True, False):
                k = {**kw, "preserve_thinking": preserve}
                ref = oficial(tk, mensajes, tools, k)
                try:
                    ids = por_chat(camino, mensajes, tools, k)
                except Exception as e:
                    difs.append(f"{nc}/{nn}/preserve={preserve}: el chat falla "
                                f"{type(e).__name__}: {str(e)[:160]}")
                    continue
                d = diferencia(tk, ids, ref)
                if d:
                    difs.append(f"{nc}/{nn}/preserve={preserve}: {d}")
    for d in difs:
        print(f"fila chat != oficial {d}")
    print(f"fila chat = oficial {'ok' if not difs else 'MAL'} "
          f"{len(CONVERSACIONES) * len(NIVELES) * 2 - len(difs)} de "
          f"{len(CONVERSACIONES) * len(NIVELES) * 2}")
    assert not difs, difs[:5]


@pytest.mark.parametrize("nivel", ["medium", "max"])
def test_nivel_no_admitido_es_error_claro(camino, nivel):
    """medium/max: ValueError de la plantilla con los valores validos (el servidor lo
    devuelve como 400: serve/exception_handling/error_response.py)."""
    with pytest.raises(ValueError, match="expected one of") as e:
        por_chat(camino, [U1], None, {"reasoning_effort": nivel})
    assert nivel in str(e.value) and "xhigh" in str(e.value)
