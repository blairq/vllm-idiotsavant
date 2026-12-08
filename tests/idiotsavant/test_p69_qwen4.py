"""El recordatorio P68/P69 del 27B no llega al Qwen4 (DECISIONES fila 46).

``long_ctx_tool_adherence.apply_hook`` le pegaba a cada pedido de chat con tools un
"[SYSTEM REMINDER — FORMAT REQUIREMENT]" con ``<tool_call>`` escrito en texto; en el
Qwen4 eso entra como datos y el modelo lo copia deletreado (la llamada llega como
``content``). Con el servidor en modo qwen4 (``ModelConfig`` real: la arquitectura
elige ``tokenizer_mode=qwen4``, la misma senal del render nativo) el ultimo mensaje
queda igual; con el 27B la salida es la misma que la del archivo antes del cambio.
"""

import copy
import importlib.util
import logging
import pathlib
import subprocess

import pytest

import candado_gpu

RAIZ = pathlib.Path(__file__).resolve().parents[2]
DATOS = candado_gpu.datos()
MODELO_Q4 = DATOS / "q4-w4r368-ple4"
MODELO_27B = pathlib.Path(
    "/home/usuario/Proyectos/models-cache/qwen3.8_27b_idiotSavant_sm_86")
ARCHIVO = "vllm/idiotsavant/middleware/long_ctx_tool_adherence.py"
ANTES = "eb7473d97e"
MARCA = "[SYSTEM REMINDER — FORMAT REQUIREMENT]"

TOOLS = [{"type": "function", "function": {
    "name": "edit", "description": "Edit a file.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "oldString": {"type": "string"},
        "newString": {"type": "string"}}, "required": ["path"]}}}]


class Servidor:
    """Lo unico que apply_hook lee del OpenAIServingChat: su model_config."""

    def __init__(self, model_config):
        self.model_config = model_config


def pedido():
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )

    return ChatCompletionRequest(model="m", tools=TOOLS, messages=[
        {"role": "system", "content": "You are a coding agent. " * 80},
        {"role": "user", "content": "Rename calc_total to compute_total."},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_0", "type": "function",
            "function": {"name": "edit", "arguments": '{"path": "a.py"}'}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": "ok"}])


def modulo_anterior(tmp_path):
    fuente = subprocess.run(["git", "-C", str(RAIZ), "show", f"{ANTES}:{ARCHIVO}"],
                            check=True, capture_output=True).stdout
    ruta = tmp_path / "anterior.py"
    ruta.write_bytes(fuente)
    spec = importlib.util.spec_from_file_location("p69_anterior", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model_config(modelo, **kw):
    from vllm.config import ModelConfig

    if not (modelo / "config.json").is_file():
        pytest.skip(f"sin {modelo}")
    return ModelConfig(model=str(modelo), max_model_len=8192, **kw)


def test_qwen4_sin_recordatorio(caplog):
    from vllm.idiotsavant.middleware import long_ctx_tool_adherence as p69

    mc = model_config(MODELO_Q4, tokenizer=str(DATOS / "q4-tok-oficial"),
                      trust_remote_code=True)
    assert mc.tokenizer_mode == "qwen4"
    p = pedido()
    antes = copy.deepcopy(p.messages)
    p69._q4_avisado = False
    with caplog.at_level(logging.WARNING, logger=p69.log.name):
        r = p69.apply_hook(Servidor(mc), p)
        p69.apply_hook(Servidor(mc), pedido())
    assert p.messages == antes
    assert r["reason"] == "qwen4: sin recordatorio" and not r["applied_p69"]
    avisos = [x.getMessage() for x in caplog.records if "[Q4]" in x.getMessage()]
    assert avisos == ["[Q4] P68/P69 no se aplican (tokenizer_mode qwen4)"]


def test_27b_igual_que_antes(tmp_path):
    from vllm.idiotsavant.middleware import long_ctx_tool_adherence as p69

    mc = model_config(MODELO_27B)
    assert mc.tokenizer_mode != "qwen4"
    nuevo, viejo = pedido(), pedido()
    r_nuevo = p69.apply_hook(Servidor(mc), nuevo)
    r_viejo = modulo_anterior(tmp_path).apply_hook(Servidor(mc), viejo)
    assert r_nuevo == r_viejo and r_nuevo["applied_p69"]
    assert nuevo.messages == viejo.messages
    assert MARCA in nuevo.messages[-1]["content"]
