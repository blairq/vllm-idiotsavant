# SPDX-License-Identifier: Apache-2.0
"""Arreglos de la revision del diff de Gemini (DECISIONES, orden del 2026-12-11), en
CPU y sin placa: PN115 por grupo de KV, PN172 por subclases solo con el Qwen4, la
cuantizacion W8 del borrador y los enganches de una linea que con el 27B dan el
camino de antes."""
from types import SimpleNamespace

import pytest
import torch

from vllm.idiotsavant import desalojo_sesion, dynamic_pid_gating
from vllm.idiotsavant import dynamic_pid_gating_q4 as pid_q4
from vllm.idiotsavant import es_qwen4, planificador_q4
from vllm.idiotsavant.borrador_w8_q4 import cuantizar_w8
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock
from vllm.v1.kv_cache_interface import MambaSpec

ARQ_27B = ["Qwen3_5ForConditionalGeneration"]
ARQ_Q4 = ["Qwen4ExpForConditionalGeneration"]


def _config(archs, max_num_seqs=8):
    return SimpleNamespace(model_config=SimpleNamespace(architectures=archs),
                           scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))


def test_pn115_bloques_por_grupo_sin_mamba():
    """Atencion de 2192 y GDN con block_size = max_model_len: el GDN no cuenta y
    un pedido de 5000 tokens pide ceil(5000/2192) = 3 bloques, no 5000/16."""
    gdn = object.__new__(MambaSpec)
    object.__setattr__(gdn, "block_size", 131072)
    kvc = SimpleNamespace(kv_cache_groups=[
        SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=2192)),
        SimpleNamespace(kv_cache_spec=gdn)])
    tamanos = pid_q4.bloques_de_grupos(kvc)
    assert tamanos == [2192]
    assert pid_q4.bloques_pedidos(5000, tamanos, 16) == 3
    assert pid_q4.bloques_pedidos(5000, [2192, 2192], 16) == 6
    assert pid_q4.bloques_pedidos(5000, [], 16) == 313


def test_pn115_y_pn172_no_se_instalan_con_el_27b(monkeypatch):
    monkeypatch.setattr(dynamic_pid_gating.PIDAdmissionController, "_instance", None)
    sched = SimpleNamespace(vllm_config=_config(ARQ_27B), kv_cache_manager=None)
    assert planificador_q4.instalar(sched) is False
    assert dynamic_pid_gating.PIDAdmissionController._instance is None
    assert desalojo_sesion.ACTIVO is False
    monkeypatch.setenv("VLLM_ISV_PN172_DESALOJO_SESION", "0")
    sched = SimpleNamespace(vllm_config=_config(ARQ_Q4), kv_cache_manager=None)
    assert planificador_q4.instalar(sched) is True
    inst = dynamic_pid_gating.PIDAdmissionController.get_instance()
    assert isinstance(inst, pid_q4.PIDAdmissionControllerQ4)
    assert desalojo_sesion.ACTIVO is False


def _cola(n):
    return FreeKVCacheBlockQueue([KVCacheBlock(block_id=i) for i in range(n)])


@pytest.fixture
def pn172():
    yield
    desalojo_sesion.activar(False)


PRI = SimpleNamespace(kv_transfer_params={"agent": "build"})
SUB = SimpleNamespace(kv_transfer_params={"agent": "coder"})


def _cola_q4(n):
    cola = _cola(n)
    cola.__class__ = planificador_q4.FreeKVCacheBlockQueueQ4
    return cola


def _liberar(cola, bloques, quien):
    desalojo_sesion.liberando(quien)
    cola.append_n(bloques)
    desalojo_sesion.liberando(None)


def test_pn172_apagado_da_el_orden_de_popleft_n(pn172):
    desalojo_sesion.activar(False)
    cola, ref = _cola_q4(6), _cola(6)
    _liberar(cola, cola.popleft_n(2), PRI)
    ref.append_n(ref.popleft_n(2))
    desalojo_sesion.pidiendo(SUB)
    assert ([b.block_id for b in cola.popleft_n(6)]
            == [b.block_id for b in ref.popleft_n(6)] == [2, 3, 4, 5, 0, 1])
    assert desalojo_sesion.stats()["protegidos"] == 0


def test_pn172_prendido_el_subagente_saltea_los_protegidos(pn172):
    desalojo_sesion.activar(True)
    cola = _cola_q4(4)
    del_principal, suelto = cola.popleft_n(2), cola.popleft_n(1)
    _liberar(cola, del_principal, PRI)   # cola: 3, 0p, 1p
    _liberar(cola, suelto, None)         # cola: 3, 0p, 1p, 2
    desalojo_sesion.pidiendo(SUB)
    assert [b.block_id for b in cola.popleft_n(2)] == [3, 2]
    assert [b.block_id for b in cola.get_all_free_blocks()] == [0, 1]
    # Sin otra cosa, el subagente toma protegidos igual (nunca se traba).
    assert [b.block_id for b in cola.popleft_n(1)] == [0]
    desalojo_sesion.pidiendo(PRI)
    assert [b.block_id for b in cola.popleft_n(1)] == [1]


def test_w8_escala_bf16_y_error_por_fila():
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(64, 256, generator=g) * 0.05).to(torch.bfloat16)
    w[3, 7] = 1.0  # una fila con un valor grande
    q, escala = cuantizar_w8(w)
    assert escala.dtype == torch.bfloat16 and escala.shape == (64, 1)
    assert q.dtype == torch.int8 and int(q.abs().max()) <= 127
    err = (q.double() * escala.double() - w.double()).abs()
    assert bool((err <= escala.double() / 2).all())


def test_enganches_de_una_linea_con_el_27b_dan_lo_de_antes():
    assert es_qwen4.p66_pedidos(_config(ARQ_27B, 12), 4) == 4
    assert es_qwen4.p66_pedidos(_config(ARQ_Q4, 12), 4) == 12
    assert es_qwen4.p66_pedidos(_config(ARQ_Q4, 40), 4) == 16
    spec = object()
    p = SamplingParams(min_p=0.1)
    es_qwen4.validar_spec_decode(p, SimpleNamespace(architectures=ARQ_27B), spec)
    assert p.min_p == 0.0
    p = SamplingParams(min_p=0.1, logit_bias={1: 1.0})
    es_qwen4.validar_spec_decode(p, SimpleNamespace(architectures=ARQ_Q4), spec)
    assert p.min_p == pytest.approx(0.1) and p.logit_bias is None
