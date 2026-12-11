# SPDX-License-Identifier: Apache-2.0
"""CPU checks of tools/idiotsavant/qwen4_looped/evaluacion (no GPU, no server).

What it guarantees
------------------
* The LoRA tool never writes inside the protected checkpoints (q4-w4r368*, q4-base,
  q4-bf16, q4-heretic, the HF folder) and accepts a new sibling folder.
* The card analysis counts answers cut by max_tokens and unclosed thoughts, reports
  the score over the uncut ones, marks the row AVISO and writes the attachment.
* The extra loop judgment flags repeated empty-argument calls (not tools without
  required arguments) and the degenerate escapes of the captured gen_catalog.cjs.
* The opencode penalty sweep parses its steps and refuses bad or repeated ones.

Runs through the panel: ``lanzar_q4.py pruebas --tanda evaluacion --cpu --fondo``.
"""

import json
import pathlib
import sys

import pytest

Q4 = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(Q4))

from evaluacion.card import card_q4  # noqa: E402
from evaluacion.lora import lora_q4  # noqa: E402
from evaluacion.opencode import bucles  # noqa: E402

import opencode_q4  # noqa: E402


def test_lora_refuses_protected_folders(tmp_path):
    datos, hf = tmp_path / "datos", tmp_path / "hf"
    for n in ("q4-w4r368", "q4-w4r368-ple4", "q4-base", "q4-bf16", "q4-heretic"):
        (datos / n).mkdir(parents=True)
    hf.mkdir()
    for d in (datos / "q4-w4r368-ple4" / "x", datos / "q4-base", hf / "cabeza",
              datos / "q4-bf16" / "sub"):
        with pytest.raises(SystemExit):
            lora_q4.proteger(d, datos, hf)
    nueva = datos / "q4-rdsm-w4r368-ple4"
    assert lora_q4.proteger(nueva, datos, hf) == nueva.resolve()


def test_card_counts_cut_answers(tmp_path):
    d = tmp_path / "gpqa_diamond"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({
        "bench": "gpqa_diamond", "effort": "xhigh", "mode": "thinking",
        "max_tokens": 200000, "concurrency": 6}))
    resp = [
        {"id": "a", "finish_reason": "stop", "content": "A", "completion_tokens": 10},
        {"id": "b", "finish_reason": "length", "content": "", "reasoning": "hmm",
         "completion_tokens": 200000},
        {"id": "c", "finish_reason": "stop", "content": "", "reasoning": "x",
         "completion_tokens": 50},
        {"id": "d", "finish_reason": "stop", "content": "B", "completion_tokens": 20},
    ]
    nota = [{"id": "a", "score": 1}, {"id": "b", "score": 0},
            {"id": "c", "score": 0}, {"id": "d", "score": 0}]
    for nombre, filas in (("responses", resp), ("graded", nota)):
        (d / f"gpqa_diamond.{nombre}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in filas))
    fila, res = card_q4.analizar(d, 200000, tmp_path / "adj", "prueba")
    assert (res["cortadas"], res["sin_cerrar"], res["n"]) == (1, 1, 4)
    assert res["puntaje"] == 0.25 and res["puntaje_no_cortadas"] == 0.5
    assert " AVISO " in fila and res["tokens_max"] == 200000
    adj = (tmp_path / "adj" / "card_prueba_gpqa_diamond_cortados.txt").read_text()
    assert "b\ttope" in adj and "c\tsin cerrar" in adj
    _, mal = card_q4.analizar(d, 81920, tmp_path / "adj", "prueba")
    assert mal["config_mal"]


def test_loop_judgment_empty_args_and_degenerate_text():
    def uso(i, tool, entrada):
        return {"type": "tool_use", "part": {"id": str(i), "tool": tool,
                                             "state": {"input": entrada}}}
    eventos = [uso(0, "read", {}), uso(1, "glob", {"pattern": "*"}),
               uso(2, "read", {"filePath": ""}), uso(3, "read", None),
               uso(4, "todoread", {}), uso(5, "todoread", {}),
               uso(6, "todoread", {})]
    pedidos = [{"pedido": {"tools": [
        {"function": {"name": "read", "parameters": {"required": ["filePath"]}}},
        {"function": {"name": "todoread", "parameters": {}}}]}}]
    assert bucles.vacias_repetidas(eventos, pedidos) == [("read", 3)]
    cjs = (Q4 / "evaluacion/opencode/cajas/degenerado/gen_catalog.cjs").read_text()
    assert bucles.escapes_degenerados(cjs)
    assert bucles.escapes_degenerados("const a = 'x\\n';\n") is None


def test_sweep_steps():
    assert opencode_q4.barrido_pasos("1.05:0.14, 1.1:0") == [(1.05, 0.14),
                                                             (1.1, 0.0)]
    for malo in ("1.05", "0.9:0", "1.05:0,1.05:0", "a:b"):
        with pytest.raises(SystemExit):
            opencode_q4.barrido_pasos(malo)
