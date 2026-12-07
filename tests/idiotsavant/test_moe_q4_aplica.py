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
import candado_gpu  # noqa: E402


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


# ------------------------------------------------- fila "llave MoE" de pruebas_q4

RAIZ = __import__("pathlib").Path(__file__).resolve().parents[2]
DATOS = candado_gpu.datos()
SK = (
    "(Worker_TP0 pid=1) INFO [moe_q4.py:197] [PLAN 4.2] MoE por SK-43bf con el "
    "compartido como experto 256 (VLLM_Q4_ROUTER_SK=1)"
)


def _rechazo(rango, prefix):
    return (
        f"(Worker_TP{rango} pid=1) WARNING [moe_q4.py:75] [PLAN 4.2] "
        f"VLLM_Q4_ROUTER_SK=1 pero {prefix} no va por SK-43bf (expertos en el "
        "ignore de la cuantizacion (bf16)): camino del fork"
    )


class _Panel:
    def __init__(self):
        self.filas = []

    def anotar(self, t):
        self.filas.append(t)


@pytest.mark.parametrize(
    "modo, lineas, ok",
    [
        ("base", [SK], True),
        ("base", [], False),  # sin SK-43bf
        ("base", [SK, _rechazo(0, "model.layers.3.mlp")], False),  # el tronco
        ("base", [SK, _rechazo(0, MTP), _rechazo(1, MTP)], False),  # sin MTP
        ("mtp2", [SK, _rechazo(0, MTP), _rechazo(1, MTP)], True),  # corrida 2
        ("mtp2", [SK], False),  # el MTP tomo SK-43bf: moriria en el primer paso
        ("mtp2", [SK, _rechazo(0, MTP)], False),  # un solo rango
        ("mtp2", [SK, _rechazo(0, MTP), _rechazo(1, MTP), _rechazo(1, TRONCO)], False),
        ("mtp2", [_rechazo(0, MTP), _rechazo(1, MTP)], False),  # sin SK-43bf
        ("dflash", [SK], True),  # el borrador es qwen3 denso
    ],
)
def test_revisar_router_sk(tmp_path, modo, lineas, ok):
    import sys

    if modo.startswith("mtp") and not (DATOS / "q4-w4-mtp" / "config.json").exists():
        pytest.skip("sin datos/q4-w4-mtp/config.json")
    sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4_looped"))
    import pruebas_q4

    log = tmp_path / "servidor.log"
    log.write_text("\n".join(lineas) + "\n")
    panel = _Panel()
    if ok:
        pruebas_q4.revisar_router_sk(log, panel, DATOS, modo)
        assert panel.filas[-1].startswith("llave MoE    ok")
    else:
        with pytest.raises(SystemExit):
            pruebas_q4.revisar_router_sk(log, panel, DATOS, modo)
        assert panel.filas[-1].startswith("llave MoE    MAL")


def test_revisar_router_sk_con_el_registro_de_la_corrida_2():
    """El registro real de mtp2 --router-sk (06-12): MAL con la fila vieja."""
    import sys

    log = DATOS / "t" / "servidor_mtp2.log"
    if not log.exists() or "VLLM_Q4_ROUTER_SK=1 pero" not in log.read_text(
        errors="replace"
    ):
        pytest.skip("sin el registro de mtp2 --router-sk")
    sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4_looped"))
    import pruebas_q4

    panel = _Panel()
    pruebas_q4.revisar_router_sk(log, panel, DATOS, "mtp2")
    assert panel.filas[-1].startswith("llave MoE    ok"), panel.filas
