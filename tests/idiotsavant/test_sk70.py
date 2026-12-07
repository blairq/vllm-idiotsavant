# SPDX-License-Identifier: Apache-2.0
"""sk70_gdn_decode1 (GDN de Qwen4 en decode, un token, TP=2) en la GPU.

Que garantiza:

- El kernel escribe BIT A BIT lo de `sk70_emu` (salida, estado fp32 y estado de la
  conv), en dos pasos seguidos sobre el mismo estado, con una fila de relleno, y deja el
  contador en cero.
- Contra la cadena de hoy (los tres Triton: `causal_conv1d_update`,
  `fused_recurrent_gated_delta_rule_packed_decode` y `layer_norm_fwd`, con el layout SD
  del estado de la conv), en 32 pasos: el estado de la conv igual y la salida y el
  estado dentro de `COTAS`.
- Capturado en un grafo CUDA y repetido da lo mismo que suelto (el contador vuelve a
  cero), y la tabla de tiempos por lanzamiento (eventos CUDA, 200 repeticiones en
  grafo) de SK-70 contra los tres Triton mas los dos rellenos.

Como correr (con la placa libre; el conftest pide el candado):
    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_sk70.py -s
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk70_emu as base  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

E = base.E
DEV = "cuda"
NB = base.NB
SQ = base.SQ
# Contra Triton, 32 pasos (semilla 11). Medido en la placa el 2026-12-07: y 7.16e-03,
# estado 4.05e-03; la misma distancia sale en CPU entre la cuenta de Triton (productos
# de la conv redondeados a bf16) y la emulacion de SK-70, y contra el oraculo fp64 la
# emulacion da y 1.84e-03 y estado 1.05e-07 mientras Triton da 7.14e-03 y 4.05e-03
# (test_sk70_emu.py::test_quien_se_aleja_triton_o_sk70): la distancia es de Triton.
COTAS = {"y": 1e-2, "estado": 6e-3}


def _t(x, dtype=None):
    t = torch.from_numpy(np.ascontiguousarray(x))
    if x.dtype == np.uint16:
        t = t.view(torch.bfloat16)
    return t.to(DEV) if dtype is None else t.to(DEV, dtype)


def _np16(t):
    return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


class Placa:
    """Los tensores de un caso en la GPU, con el estado de la conv en layout SD."""

    def __init__(self, par, est, n):
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        self.k = Kernel("sk70_gdn_decode1.cu", "sk70_gdn_decode1", warps=8)
        self.cw = _t(par["cw"])
        # layout SD: [NB, 3, 4096]
        self.cs_sd = _t(np.ascontiguousarray(est["cs"].transpose(0, 2, 1)))
        self.st = _t(est["st"])
        self.nega = _t(base.nega(par))
        self.dtb = _t(par["dtb"].astype(np.float32))
        self.nw = _t(par["nw"].astype(np.float32))
        self.o32 = torch.zeros(16, 16, 128, device=DEV)
        self.cnt = torch.zeros(16, 8, dtype=torch.int32, device=DEV)
        self.y = torch.full((n, 16, 128), 7.0, dtype=torch.bfloat16, device=DEV)

    def lanzar(self, x, sidx):
        cs = self.cs_sd.transpose(-1, -2)
        self.k.lanzar((8, 8, x.shape[0]), [
            x, x[:, 6144:], x.stride(0), self.cw, cs, cs.stride(0), cs.stride(1),
            cs.stride(2), self.st, self.st.stride(0), sidx, self.nega, self.dtb,
            self.nw, self.o32, self.cnt, self.y])


def test_bit_a_bit_con_la_emulacion():
    rng = np.random.default_rng(10)
    par, est = base.parametros(rng), base.estado(rng)
    esp = {k: v.copy() for k, v in est.items()}
    p = Placa(par, est, 3)
    sidx_np = np.array([2, 0, 1], np.int32)
    sidx = _t(sidx_np)
    for _ in range(2):
        x = base.fila(rng, 3)
        p.lanzar(_t(x), sidx)
        y = base.paso_emu(par, esp, x, sidx_np)
        torch.cuda.synchronize()
        assert np.array_equal(_np16(p.y), y)
    assert np.array_equal(_np16(p.cs_sd).transpose(0, 2, 1), esp["cs"])
    assert np.array_equal(p.st.cpu().numpy().view(np.uint32), esp["st"].view(np.uint32))
    assert not p.cnt.any()


def _cadena_triton(par, cs_sd, st, x, sidx, sal):
    """Los tres kernels de hoy, como los llama _forward_core_decode_non_spec y
    _rms_norm_gated_cuda, y el relleno de la salida."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        layer_norm_fwd,
    )

    n = x.shape[0]
    sal.zero_()
    qkv = causal_conv1d_update(x[:, :4096], cs_sd.transpose(-1, -2), par["cw_t"], None,
                               "silu", conv_state_indices=sidx, validate_data=False)
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=qkv, a=x[:, 6160:6176], b=x[:, 6144:6160], A_log=par["a_log_t"],
        dt_bias=par["dtb_t"], scale=128**-0.5, initial_state=st,
        out=sal.unsqueeze(1), ssm_state_indices=sidx, use_qk_l2norm_in_kernel=True)
    s2 = sal.reshape(-1, 128)
    layer_norm_fwd(s2, par["nw_t"], None, 1e-6, z=x[:, 4096:6144].reshape(-1, 128),
                   out=s2, group_size=128, norm_before_gate=True, is_rms_norm=True,
                   activation="sigmoid")
    return n


def _rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def test_contra_la_cadena_triton():
    rng = np.random.default_rng(11)
    par, est = base.parametros(rng), base.estado(rng)
    par["cw_t"] = _t(par["cw"])
    par["a_log_t"] = _t(par["a_log"])
    par["dtb_t"] = _t(par["dtb"]).bfloat16()
    par["nw_t"] = _t(par["nw"]).bfloat16()
    p = Placa(par, est, 1)
    cs_ref, st_ref = p.cs_sd.clone(), p.st.clone()
    sal = torch.zeros(1, 16, 128, dtype=torch.bfloat16, device=DEV)
    sidx = _t(np.array([3], np.int32))
    peor = 0.0
    for _ in range(32):
        x = _t(base.fila(rng, 1))
        p.lanzar(x, sidx)
        _cadena_triton(par, cs_ref, st_ref, x, sidx, sal)
        peor = max(peor, _rel(p.y.float(), sal.float()))
    es = _rel(p.st[3], st_ref[3])
    print(f"\ncontra Triton, 32 pasos: y peor {peor:.2e}, estado {es:.2e}")
    assert torch.equal(p.cs_sd, cs_ref)
    assert peor < COTAS["y"] and es < COTAS["estado"]


def test_grafo_y_tiempos():
    rng = np.random.default_rng(12)
    par, est = base.parametros(rng), base.estado(rng)
    par["cw_t"] = _t(par["cw"])
    par["a_log_t"] = _t(par["a_log"])
    par["dtb_t"] = _t(par["dtb"]).bfloat16()
    par["nw_t"] = _t(par["nw"]).bfloat16()
    p = Placa(par, est, 1)
    x, sidx = _t(base.fila(rng, 1)), _t(np.array([1], np.int32))
    p.k.cargar()
    cs0, st0 = p.cs_sd.clone(), p.st.clone()
    p.lanzar(x, sidx)
    y_suelto, st_suelto = p.y.clone(), p.st.clone()
    p.cs_sd.copy_(cs0)
    p.st.copy_(st0)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            p.lanzar(x, sidx)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(p.y, y_suelto) and torch.equal(p.st, st_suelto)
    assert not p.cnt.any()

    sal = torch.zeros(1, 16, 128, dtype=torch.bfloat16, device=DEV)
    cs_ref, st_ref = cs0.clone(), st0.clone()
    _cadena_triton(par, cs_ref, st_ref, x, sidx, sal)  # compila
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g2, stream=s):
            sal.zero_()  # el segundo relleno de hoy
            _cadena_triton(par, cs_ref, st_ref, x, sidx, sal)

    def medir(grafo, reps=200):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        grafo.replay()
        a.record()
        for _ in range(reps):
            grafo.replay()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) * 1000 / reps

    t70, t3 = medir(g), medir(g2)
    print(f"\nus por paso de una capa (grafo, 200 reps): sk70 {t70:.2f}, "
          f"Triton + 2 rellenos {t3:.2f}")
