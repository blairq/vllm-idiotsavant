# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_A8 (vllm/idiotsavant/a8_q4.py) sin placa: que acepta, que rechaza y a quien.

Que garantiza
-------------
* El ``residual_rotation`` de datos/q4-w4r valida: signos de cada familia iguales a
  los de la semilla declarada, o_proj/out_proj con el bloque de una placa repetido,
  down_proj H256 sin signos. Cada desvio (modo, version, tp, bloque, signos, hc,
  router, down) se rechaza con su motivo.
* ``tipo_entrada`` da int8 solo a las lineales del tronco de las seis familias y a los
  expertos; nunca al MTP, al router, a la HC, a la PLE ni al lm_head; y con la llave
  apagada, nunca (el camino de siempre).
* ``unificar_escalas`` deja una escala global para las dos lineales de una entrada
  (la mayor) y reescala la otra en int16 sin tocar la grande.
* Las GEMM juntas aceptan dos lineales W4A8 con la misma escala global y rechazan
  si difieren (antes rechazaban toda escala global).
* ``al_cargar`` con la llave apagada no hace nada con un checkpoint sin rotar y
  rechaza uno entrada_q4.

    CUDA_VISIBLE_DEVICES="" pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_a8_q4_cpu.py
"""

import copy
import json
import pathlib

import numpy as np
import pytest
import torch
from torch import nn

from vllm.idiotsavant import a8_q4
import candado_gpu  # noqa: E402

CK = candado_gpu.datos() / "q4-w4r/config.json"


def _hex(sg):
    return (
        np.packbits((np.asarray(sg) > 0).astype(np.uint8), bitorder="little")
        .tobytes()
        .hex()
    )


def _rc():
    """Un residual_rotation como el que escribe simular_w4a8.bloque_rotacion."""
    sg = a8_q4.signos_semilla(2048, 20260924)
    fam = {
        n: {"bloque": 2048, "ancho": 2048, "signos": _hex(sg), "por_placa": False}
        for n in a8_q4.FAMILIAS_2048
    }
    for n in a8_q4.FAMILIAS_PLACA:
        fam[n] = {
            "bloque": 2048,
            "ancho": 4096,
            "signos": _hex(np.tile(sg, 2)),
            "por_placa": True,
        }
    fam["down_proj"] = {
        "bloque": 256,
        "ancho": None,
        "signos": None,
        "por_placa": False,
    }
    return {
        "modo": "entrada_q4",
        "version": 2,
        "semilla": 20260924,
        "tp": 2,
        "router": "fp16/bf16 con gate.R",
        "hc": "bf16",
        "familias": fam,
    }


@pytest.mark.skipif(not CK.exists(), reason="falta datos/q4-w4r")
def test_valida_el_checkpoint_real():
    rc = json.loads(CK.read_text())["residual_rotation"]
    rot = a8_q4.validar(rc, 2)
    assert set(rot.signos) == set(a8_q4.FAMILIAS_2048 + a8_q4.FAMILIAS_PLACA)
    for sg in rot.signos.values():
        assert sg.dtype == np.int32 and sg.shape == (2048,)
        assert set(np.unique(sg)) == {-1, 1}


def test_valida_el_sintetico():
    a8_q4.validar(_rc(), 2)


@pytest.mark.parametrize(
    "cambio, motivo",
    [
        (lambda r: r.update(modo="had_entrada"), "entrada_q4"),
        (lambda r: r.update(version=3), "version"),
        (lambda r: r.update(tp=4), "TP"),
        (lambda r: r.update(hc="int8"), "hc"),
        (lambda r: r.update(router="sin rotar"), "gate.R"),
        (lambda r: r["familias"]["qkv_proj"].update(bloque=1024), "qkv_proj"),
        (lambda r: r["familias"]["o_proj"].update(por_placa=False), "o_proj"),
        (lambda r: r["familias"]["down_proj"].update(bloque=512), "down_proj"),
        (lambda r: r["familias"].pop("indexer"), "indexer"),
        (lambda r: r.update(semilla=1), "semilla"),
    ],
)
def test_rechaza(cambio, motivo):
    rc = copy.deepcopy(_rc())
    cambio(rc)
    with pytest.raises(ValueError, match=motivo):
        a8_q4.validar(rc, 2)


def test_valida_bajo_el_dispositivo_por_defecto_de_la_carga():
    """vLLM arma el modelo con un dispositivo por defecto (cuda): validar y los signos
    no pueden depender de el. El 06-12 torch.randint sin device fue a cuda con un
    generador de CPU y la carga murio en los dos rangos. Con meta, cualquier fabrica
    sin device explicito da tensores sin datos y .numpy() falla aca, sin placa."""
    import sys

    raiz = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(raiz / "tools" / "idiotsavant" / "qwen4_looped"))
    import cuant

    plano = a8_q4.validar(_rc(), 2)
    with torch.device("meta"):
        bajo = a8_q4.validar(_rc(), 2)
        sg = a8_q4.signos_semilla(4096, 20260924)
    assert all(np.array_equal(plano.signos[k], bajo.signos[k]) for k in plano.signos)
    assert np.array_equal(sg, cuant.signos(4096, 20260924).numpy().astype(np.int32))


def test_rechaza_tp_servido():
    with pytest.raises(ValueError, match="TP"):
        a8_q4.validar(_rc(), 1)


def test_rechaza_signos_de_placa_distintos():
    rc = _rc()
    sg = a8_q4.signos_semilla(2048, 20260924)
    rc["familias"]["out_proj"]["signos"] = _hex(np.concatenate([sg, -sg]))
    with pytest.raises(ValueError, match="out_proj"):
        a8_q4.validar(rc, 2)


SI = [
    "language_model.model.layers.0.linear_attn.in_proj_qkvz",
    "model.layers.4.linear_attn.in_proj_ba",
    "model.layers.4.linear_attn.out_proj",
    "model.layers.3.self_attn.qkv_proj",
    "model.layers.3.self_attn.o_proj",
    "model.layers.39.self_attn.indexer.index_qk_proj",
    "model.layers.7.mlp.experts",
]
NO = [
    "mtp.layers.40.mlp.experts",
    "model.mtp.layers.0.self_attn.qkv_proj",
    "model.layers.3.mlp.gate",
    "model.layers.3.mlp.shared_expert.gate_up_proj",
    "model.layers.3.mlp.shared_expert.down_proj",
    "model.layers.3.attn_hyper_connection.input_mix_weight_up",
    "model.layers.1.ple.key_proj",
    "lm_head",
    "",
    None,
]


def test_tipo_entrada(monkeypatch):
    monkeypatch.setattr(a8_q4.envs, "VLLM_Q4_A8", True, raising=False)
    monkeypatch.setattr(a8_q4, "_estado", lambda: object())
    for p in SI:
        assert a8_q4.tipo_entrada(p) == torch.int8, p
    for p in NO:
        assert a8_q4.tipo_entrada(p) is None, p
    # checkpoint sin rotar: lo de siempre
    monkeypatch.setattr(a8_q4, "_estado", lambda: None)
    assert all(a8_q4.tipo_entrada(p) is None for p in SI)
    # llave apagada: lo de siempre, sin mirar el config
    monkeypatch.setattr(a8_q4.envs, "VLLM_Q4_A8", False, raising=False)
    monkeypatch.setattr(a8_q4, "_estado", lambda: 1 / 0)
    assert all(a8_q4.tipo_entrada(p) is None for p in SI)


def _original_de_head():
    """get_marlin_input_dtype tal como esta en HEAD sin el gancho (lo que usa la 27B),
    o el de HEAD si ya lleva el gancho: se le saca el bloque [Q4 A8]."""
    import inspect
    import re

    from vllm.model_executor.layers.quantization.utils import marlin_utils as mu

    src = inspect.getsource(mu.get_marlin_input_dtype)
    sin = re.sub(r"    if envs.VLLM_Q4_A8:.*?return q4_a8\n", "", src, flags=re.S)
    assert "Q4" not in sin and sin != src
    ns = dict(vars(mu))
    exec(sin, ns)
    return mu, ns["get_marlin_input_dtype"]


def test_get_marlin_input_dtype_apagado_es_el_de_siempre(monkeypatch):
    """La 27B no prende VLLM_Q4_A8: con la llave apagada el gancho de
    marlin_utils.py da lo mismo que la funcion sin el, para todo prefijo."""
    mu, orig = _original_de_head()
    monkeypatch.setattr(mu.envs, "VLLM_Q4_A8", False, raising=False)
    for valor in (None, "int8", "INT8", "otro"):
        monkeypatch.setattr(mu.envs, "VLLM_MARLIN_INPUT_DTYPE", valor, raising=False)
        for p in SI + NO + ["model.layers.3.mlp.gate_up_proj"]:
            assert mu.get_marlin_input_dtype(p) == orig(p), (valor, p)
    # con la llave prendida y un checkpoint sin rotar (la 27B), tambien
    monkeypatch.setattr(mu.envs, "VLLM_Q4_A8", True, raising=False)
    monkeypatch.setattr(a8_q4.envs, "VLLM_Q4_A8", True, raising=False)
    monkeypatch.setattr(a8_q4, "_estado", lambda: None)
    for valor in (None, "int8"):
        monkeypatch.setattr(mu.envs, "VLLM_MARLIN_INPUT_DTYPE", valor, raising=False)
        for p in SI + NO:
            assert mu.get_marlin_input_dtype(p) == orig(p), (valor, p)


class _Kern:
    w_s_name = "weight_scale"


class _Lin(nn.Module):
    def __init__(self, s16, g):
        super().__init__()
        self.weight_scale = nn.Parameter(
            torch.tensor(s16, dtype=torch.int16).view(torch.bfloat16),
            requires_grad=False,
        )
        self.input_global_scale = nn.Parameter(torch.tensor(g), requires_grad=False)
        self.scheme = type("S", (), {"kernel": _Kern()})()


def test_unificar_escalas():
    grande = _Lin([[4096, 2048, 7]], 0.5)
    chica = _Lin([[4096, 1000, 300]], 0.25)
    hecho, peor = a8_q4.unificar_escalas([grande, chica])
    assert hecho and peor == 0
    assert float(grande.input_global_scale) == float(chica.input_global_scale) == 0.5
    assert a8_q4.escalas_int16(grande).tolist() == [[4096, 2048, 7]]
    assert a8_q4.escalas_int16(chica).tolist() == [[2048, 500, 150]]


def test_unificar_escalas_no_si_cuesta():
    """Una escala que iria a cero, o una que cambia mas del tope: no se toca nada."""
    for s16 in ([[4096, 1]], [[4096, 3]]):
        grande, chica = _Lin([[4096]], 0.5), _Lin(s16, 0.25)
        hecho, peor = a8_q4.unificar_escalas([grande, chica])
        assert not hecho and peor > a8_q4.TOPE_UNIFICAR
        assert a8_q4.escalas_int16(chica).tolist() == s16
        assert float(chica.input_global_scale) == 0.25


def test_al_cargar_apagado(monkeypatch):
    monkeypatch.setattr(a8_q4.envs, "VLLM_Q4_A8", False, raising=False)
    sin = type("C", (), {})()
    assert a8_q4.al_cargar(nn.Module(), sin, 2) is None
    rot = type("C", (), {"residual_rotation": _rc()})()
    with pytest.raises(ValueError, match="VLLM_Q4_A8=1"):
        a8_q4.al_cargar(nn.Module(), rot, 2)
