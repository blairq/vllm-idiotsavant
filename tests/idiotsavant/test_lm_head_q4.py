# SPDX-License-Identifier: Apache-2.0
"""``vllm/idiotsavant/lm_head_q4.py``: el lm_head del Qwen4 en bf16 con la llave.

Garantiza, en CPU y con el lm_head del modelo chico (``datos/q4_chico``):

* con ``VLLM_Q4_LM_HEAD_BF16=1`` el Qwen4 arma ``ParallelLMHeadQ4Bf16`` y el enganche
  de PN77/PN139 del cargador no la toca: queda con ``UnquantizedEmbeddingMethod`` y el
  peso bf16 sale igual del ``process_weights_after_loading``;
* apagada, la clase es ``ParallelLMHead`` y el enganche le pone PN139, como hoy;
* ``describir`` dice lo que quedo (clase, metodo, dtype, PN139, entrada).

No arma el modelo entero ni corre Marlin (PN139 se prepara en la placa).

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_lm_head_q4.py
"""

import json
import pathlib

import pytest
import torch
from safetensors import safe_open
from torch import nn

from vllm.idiotsavant import lm_head_int4, lm_head_q4
from vllm.idiotsavant.kernels_legacy.lm_head_fp8_method import (
    maybe_swap_pn77_quant_method,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)

CHICO = pathlib.Path(__file__).resolve().parent / "datos" / "q4_chico"


def _peso_chico() -> torch.Tensor:
    mapa = json.loads((CHICO / "model.safetensors.index.json").read_text())
    mapa = mapa["weight_map"]
    clave = next(k for k in mapa if k.endswith("lm_head.weight"))
    with safe_open(CHICO / mapa[clave], "pt") as f:
        return f.get_tensor(clave).to(torch.bfloat16)


def _cabeza(clase) -> nn.Module:
    """Una cabeza de esa clase con el peso del chico, sin grupo de TP (solo lo que
    mira el enganche: nombre de la clase, peso y quant_method)."""
    c = clase.__new__(clase)
    nn.Module.__init__(c)
    c.weight = nn.Parameter(_peso_chico(), requires_grad=False)
    c.quant_method = UnquantizedEmbeddingMethod()
    return c


def test_la_llave_elige_la_clase(monkeypatch):
    # PN77/PN139 cerrados para el Qwen4: con o sin la llave, la clase propia.
    monkeypatch.delenv("VLLM_Q4_LM_HEAD_BF16", raising=False)
    assert lm_head_q4.clase() is lm_head_q4.ParallelLMHeadQ4Bf16
    monkeypatch.setenv("VLLM_Q4_LM_HEAD_BF16", "1")
    assert lm_head_q4.clase() is lm_head_q4.ParallelLMHeadQ4Bf16
    assert issubclass(lm_head_q4.ParallelLMHeadQ4Bf16, ParallelLMHead)


def test_prendida_el_enganche_no_la_toca_y_el_peso_queda_bf16():
    c = _cabeza(lm_head_q4.ParallelLMHeadQ4Bf16)
    antes = c.weight.detach().clone()
    metodo = maybe_swap_pn77_quant_method(c, c.quant_method)
    assert isinstance(metodo, UnquantizedEmbeddingMethod)
    assert type(c.quant_method) is UnquantizedEmbeddingMethod
    metodo.process_weights_after_loading(c)
    assert c.weight.dtype == torch.bfloat16 and torch.equal(c.weight, antes)
    texto = lm_head_q4.describir(c)
    assert texto.startswith(lm_head_q4.PREFIJO)
    assert "clase ParallelLMHeadQ4Bf16, metodo UnquantizedEmbeddingMethod" in texto
    assert "torch.bfloat16, PN139 no, entrada en el dtype del modelo" in texto


def test_apagada_el_enganche_pone_pn139_como_hoy():
    c = _cabeza(ParallelLMHead)
    metodo = maybe_swap_pn77_quant_method(c, c.quant_method)
    assert isinstance(metodo, lm_head_int4.INT4LMHeadEmbeddingMethod)
    # Lo que escribe una cabeza ya preparada por PN139 con A8 (sin Marlin en CPU).
    setattr(c, lm_head_int4.MARCA, True)
    c.pn139_igs = torch.ones(1)
    texto = lm_head_q4.describir(c)
    assert "metodo INT4LMHeadEmbeddingMethod" in texto
    assert "PN139 si, entrada int8 por token" in texto


@pytest.mark.parametrize("archivo", ["lm_head_int4.py",
                                     "kernels_legacy/lm_head_fp8_method.py"])
def test_los_archivos_del_27b_no_nombran_la_llave(archivo):
    texto = (pathlib.Path(lm_head_int4.__file__).parent / archivo).read_text()
    assert "LM_HEAD_BF16" not in texto and "lm_head_q4" not in texto


def test_describir_marlin_s16():
    from types import SimpleNamespace

    si = lm_head_q4.describir_marlin_s16(SimpleNamespace(ACTIVO_Y_CARGADO=True,
                                                         BUILD="/b"))
    no = lm_head_q4.describir_marlin_s16(SimpleNamespace(ACTIVO_Y_CARGADO=False,
                                                         BUILD="/b"))
    assert si == "[Q4 marlin_s16] cargada si (/b)"
    assert no == "[Q4 marlin_s16] cargada no (/b)"
