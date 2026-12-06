# SPDX-License-Identifier: Apache-2.0
"""PLAN 4.2: que MoE toma SK-43bf con VLLM_Q4_ROUTER_SK=1 (moe_q4.aplica), en CPU.

SK-43bf necesita los expertos en Marlin int4. El MTP de q4-w4-mtp queda en bf16 (el
``ignore`` del checkpoint trae ``re:.*mtp.*``) y antes tomaba el camino nuestro igual:
el servidor moria en el primer paso con NotImplementedError. Ahora aplica() mira la
cuantizacion que vLLM resuelve para ``{prefix}.experts`` y el MTP se queda con el MoE
del fork; el tronco sigue con el nuestro.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q --noconftest \\
        -p no:cacheprovider tests/idiotsavant/test_moe_q4_aplica.py
"""

import types

import pytest


def _ct(num_bits=4, ignore=("re:.*mtp.*",)):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsConfig,
    )

    return CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": num_bits,
                        "type": "int",
                        "symmetric": True,
                        "group_size": 128,
                        "strategy": "group",
                    },
                    "input_activations": None,
                    "format": "pack-quantized",
                }
            },
            "ignore": ["model.language_model.layers.0.mlp.gate", *ignore],
        }
    )


def _vllm_config(quant_config):
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            enable_expert_parallel=False,
            enable_eplb=False,
            data_parallel_size=1,
            use_sequence_parallel_moe=False,
        ),
        lora_config=None,
        quant_config=quant_config,
    )


CONFIG = types.SimpleNamespace(
    hidden_size=2048,
    num_experts=256,
    num_experts_per_tok=8,
    norm_topk_prob=True,
    hidden_act="silu",
    shared_expert_intermediate_size=512,
    moe_intermediate_size=512,
)
TRONCO = "model.language_model.layers.3.mlp"
MTP = "mtp.layers.40.mlp"


@pytest.fixture(autouse=True)
def _sin_pn148(monkeypatch):
    from vllm.idiotsavant import rot_down

    monkeypatch.setattr(rot_down, "activo", lambda: False)


@pytest.mark.parametrize(
    "quant, prefix, toma",
    [
        ("int4", TRONCO, True),
        ("int4", MTP, False),  # q4-w4-mtp: el MTP en el ignore, bf16
        ("int8", TRONCO, False),
        (None, TRONCO, False),
    ],
)
def test_camino_por_cuantizacion(quant, prefix, toma):
    from vllm.idiotsavant import moe_q4

    qc = {"int4": lambda: _ct(4), "int8": lambda: _ct(8), None: lambda: None}[quant]()
    assert moe_q4.aplica(_vllm_config(qc), CONFIG, prefix) is toma


def test_motivo_del_mtp():
    from vllm.idiotsavant import moe_q4

    motivo = moe_q4.no_cabe(_vllm_config(_ct()), CONFIG, MTP)
    assert motivo is not None and "ignore" in motivo
    assert moe_q4.no_cabe(_vllm_config(_ct()), CONFIG, TRONCO) is None
