# SPDX-License-Identifier: Apache-2.0
"""La calibracion de Qwen4 corta en un turno del asistente y aparta la evaluacion.

pytest -q tests/idiotsavant/test_q4_calibracion.py        # sin GPU ni tokenizer
"""

import importlib.util
import pathlib
import random

import numpy as np
import pytest

_RUTA = (
    pathlib.Path(__file__).resolve().parents[2]
    / "tools/idiotsavant/qwen4_looped/calibracion_q4.py"
)
_spec = importlib.util.spec_from_file_location("calibracion_q4", _RUTA)
calibracion_q4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(calibracion_q4)


class _Tok:
    """Un token por caracter del contenido; falla con la conversacion marcada."""

    def apply_chat_template(self, mensajes, tools=None, **kw):
        if any(m["content"] == "rota" for m in mensajes):
            raise ValueError("plantilla")
        return {"input_ids": [ord(c) for m in mensajes for c in m["content"]]}


def _charla(n):
    return [
        {"role": "user", "content": "u" * n},
        {"role": "assistant", "content": "a" * n},
        {"role": "tool", "content": "t" * n},
        {"role": "assistant", "content": "b" * n},
        {"role": "user", "content": "v" * n},
    ]


def test_el_recorte_termina_en_un_turno_del_asistente():
    r = calibracion_q4.recortar(_charla(10), 35, random.Random(0))
    assert r[-1]["role"] == "assistant" and len(r) == 4
    assert calibracion_q4.recortar(_charla(10), 500, random.Random(0)) is None


def test_juntar_se_queda_con_la_cola_y_saltea_cortas_y_rotas():
    fuente = [
        (_charla(2), None),
        ([{"role": "user", "content": "rota"}], None),
        (_charla(10), None),
        (_charla(20), None),
    ]
    arr, descartes = calibracion_q4.juntar(fuente, _Tok(), {}, n=8, largo=30)
    assert arr.shape == (2, 30) and arr.dtype == np.int32
    assert descartes == {"cortas": 1, "con_error": 1, "usadas": [2, 3]}
    assert arr[0, -1] == ord("v") and arr[0, 0] == ord("t")


def test_la_evaluacion_no_queda_en_la_calibracion():
    arr = np.arange(40, dtype=np.int32).reshape(10, 4)
    calib, evalua = calibracion_q4.partir(arr, 3)
    assert len(calib) == 7 and len(evalua) == 3
    assert not set(map(tuple, calib)) & set(map(tuple, evalua))
    with pytest.raises(SystemExit):
        calibracion_q4.partir(arr, 10)


_VENTANA_27B = (
    "mas del resultado\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n<think>\nveo\n</think>\n\nLo miro.\n\n<tool_call>\n"
    "<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
    "</tool_call><|im_end|>\n"
    "<|im_start|>user\n<tool_response>\na.txt\n</tool_response>\n<tool_response>\n"
    "b.txt\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n<think>\nlisto\n</think>"
)


def test_turnos_del_27b_pasan_a_mensajes_de_qwen4():
    """Las respuestas en turnos user con <tool_response> pasan a mensajes tool (una
    por respuesta); razonamiento y tool calls a sus campos; el ultimo turno sin
    <|im_end|> queda abierto; el pedazo cortado del principio no es un mensaje."""
    msgs, abierto = calibracion_q4.turnos_27b(_VENTANA_27B)
    assert abierto
    assert [m["role"] for m in msgs] == ["assistant", "tool", "tool", "assistant"]
    a = msgs[0]
    assert a["reasoning_content"].strip() == "veo"
    assert a["content"].strip() == "Lo miro."
    assert a["tool_calls"][0]["function"] == {
        "name": "bash", "arguments": {"command": "ls"}}
    assert [m["content"] for m in msgs[1:3]] == ["a.txt", "b.txt"]
    assert msgs[3]["reasoning_content"].strip() == "listo"


def test_cabeza_cortada_del_27b():
    """El pedazo del principio se rearma segun lo que sigue: cola de herramienta,
    cola del asistente (cortada dentro de una tool call) o cola del sistema."""
    cab = calibracion_q4._cabeza_27b
    h = _VENTANA_27B.split("<|im_start|>")[0]
    assert cab(h, "assistant") == [
        ("mas del resultado", False), ("\n<|im_end|>\n", True)]
    asist = ("ls\n</parameter>\n</function>\n</tool_call><|im_end|>\n")
    assert cab(asist, "tool") == [
        ("ls\n</parameter>\n</function>\n", False), ("</tool_call>", True),
        ("", False), ("<|im_end|>", True), ("\n", True)]
    sistema = "use <tool_call> y </think> asi<|im_end|>\n"
    assert cab(sistema, "user") == [
        ("use <tool_call> y </think> asi", False), ("<|im_end|>\n", True)]


def _mezcla():
    ruta = _RUTA.parent / "mezcla_calib_q4.py"
    spec = importlib.util.spec_from_file_location("mezcla_calib_q4", ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_mezcla_charla_y_sha_de_salida(tmp_path):
    """Las conversaciones de charla pasan a mensajes solo si terminan en el
    asistente y no traen roles raros; sha_array es el sha256 del .npy escrito."""
    m = _mezcla()
    conv = [{"from": "system", "value": "s"}, {"from": "human", "value": "h"},
            {"from": "gpt", "value": "g"}]
    assert [x["role"] for x in m.mensajes_charla(conv)] == [
        "system", "user", "assistant"]
    assert m.mensajes_charla(conv[:2]) is None
    assert m.mensajes_charla([{"from": "tool", "value": "x"}] + conv) is None
    a = np.arange(12, dtype=np.int32).reshape(3, 4)
    np.save(tmp_path / "a.npy", a)
    assert m.sha_array(a) == calibracion_q4.sha256(tmp_path / "a.npy")
