# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_QSA_SIG (SK-61bf, vllm/idiotsavant/sig_q4.py) sin placa.

Que garantiza
-------------
* La emulacion (sk61bf_emu.py) es la compuerta que se quiere: ``bf16(a sig(g))`` a lo
  sumo a 1 ulp de bf16 del exacto en float64 (y casi siempre igual al redondeo del
  exacto), y a lo sumo a 1 ulp de la cuenta fp32 de torch, con gate >= -80 (debajo,
  sig queda en sig(-80) ~ 1.8e-35: error absoluto < 2e-35 |a|). Con sig = 1 exacto
  (gate >= 17) SK-61bf da los mismos bits que SK-42bf sobre a. FTZ: un a subnormal da 0.
* El cableado: con la llave, ``al_cargar`` marca las capas QSA del tronco (no las del
  MTP); una cuyo o_proj no es W4A8, va por SK-60, tiene otro ancho o no tiene
  compuerta es ERROR de carga con su nombre. Sin VLLM_Q4_A8 rechaza.
* ``Qwen4ExpQSAAttention.forward``: apagada, o_proj recibe ``attn * sigmoid(gate)``
  como siempre; prendida, la salida es la de ``sig_q4.o_proj`` (SK-61bf, aca su
  emulacion, bit a bit, y el mismo Marlin) y o_proj no se llama.
* ``sig_q4.o_proj`` suma entre placas como RowParallelLinear (NCCL o PN120).
* La implementacion falsa da las formas.

    VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -q \
        --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_sig_q4_cpu.py
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import pathlib  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

QL = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(QL))

import sk42bf_emu as emu42  # noqa: E402
import sk61bf_emu as emu  # noqa: E402
from sk42bf_emu import bf16_a_f32, bits_bf16  # noqa: E402

from vllm.idiotsavant import a8_q4, sig_q4  # noqa: E402

HS = 2048
GSCALE = np.float32(0.0123)


def _signos():
    return np.random.default_rng(20260924).choice([-1, 1], HS).astype(np.int32)


def _ag(T, seed):
    r = np.random.default_rng(seed)
    a = r.standard_normal((T, HS)) * 10.0 ** r.integers(-3, 2, (T, 1))
    g = r.standard_normal((T, HS)) * 4.0
    g[:, :8] = [-90.0, -30.0, -17.0, -0.0, 0.0, 17.0, 30.0, 90.0]
    return bits_bf16(a), bits_bf16(g)


def _ulp_bf16(x):
    e = np.floor(np.log2(np.maximum(np.abs(x), 2.0**-126)))
    return 2.0 ** (e - 7)


def test_compuerta_contra_float64():
    a, g = _ag(8, 1)
    x = bf16_a_f32(emu.compuerta(a, g)).astype(np.float64)
    gd = bf16_a_f32(g).astype(np.float64)
    exacto = bf16_a_f32(a).astype(np.float64) / (1.0 + np.exp(-gd))
    adentro = gd >= -80
    err = np.abs(x - exacto)[adentro] / _ulp_bf16(exacto[adentro])
    assert err.max() <= 1.0, err.max()
    # gate < -80: exp_det recorta en 80, sig queda en sig(-80) ~ 1.8e-35
    fuera = np.abs(x - exacto)[~adentro] / np.abs(bf16_a_f32(a)[~adentro])
    assert fuera.max() < 2e-35, fuera.max()
    redondeo = bf16_a_f32(bits_bf16(exacto.astype(np.float32))).astype(np.float64)
    distintos = int((x != redondeo)[adentro].sum())
    print(
        f"compuerta: {distintos} de {int(adentro.sum())} distintos del redondeo "
        "del exacto"
    )
    assert distintos <= x.size // 1000
    sig = emu.sigmoide(g).astype(np.float64)[adentro]
    s64 = 1.0 / (1.0 + np.exp(-gd[adentro]))
    rel = np.abs(sig - s64) / s64
    assert rel.max() < 3e-7, rel.max()


def test_compuerta_contra_torch_fp32():
    a, g = _ag(8, 2)
    at = torch.from_numpy(bf16_a_f32(a))
    gt = torch.from_numpy(bf16_a_f32(g))
    ref = (at * torch.sigmoid(gt)).to(torch.bfloat16).float().numpy().astype(np.float64)
    x = bf16_a_f32(emu.compuerta(a, g)).astype(np.float64)
    adentro = bf16_a_f32(g) >= -80
    assert (np.abs(x - ref) <= _ulp_bf16(ref))[adentro].all()


def test_sig_uno_es_sk42bf():
    a, _ = _ag(3, 3)
    g = bits_bf16(np.full((3, HS), 17.0, np.float32))
    assert (emu.sigmoide(g) == np.float32(1)).all()
    q, esc = emu.sk61bf_sig_had_q8(a, g, _signos(), GSCALE)
    q2, esc2 = emu42.sk42bf_had_q8(a, _signos(), GSCALE)
    np.testing.assert_array_equal(q, q2)
    np.testing.assert_array_equal(esc.view(np.uint32), esc2.view(np.uint32))


def test_ftz():
    a = bits_bf16(np.array([[1e-39, -1e-39, 1e-30]], np.float32))
    g = bits_bf16(np.array([[0.0, 0.0, -80.0]], np.float32))
    x = bf16_a_f32(emu.compuerta(a, g))
    assert (x == 0).all()


# ------------------------------------------------------------------ cableado


class Qwen4ExpQSAAttention(nn.Module):
    """Doble del modulo: sig_q4 busca por el nombre de la clase."""


def _o_proj(clase, ancho=HS):
    m = nn.Module()
    m.bias = None
    m.input_size_per_partition = ancho
    m.input_global_scale = nn.Parameter(
        torch.tensor([float(GSCALE)]), requires_grad=False
    )
    m.register_buffer("_q4a8_signos", torch.from_numpy(_signos()))
    m.scheme = types.SimpleNamespace(kernel=object.__new__(clase))
    m.reduce_results, m.tp_size = True, 1
    return m


def _modelo(clase, malo=None):
    md = nn.Module()
    md.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for capa in md.layers:
        capa.self_attn = Qwen4ExpQSAAttention()
        capa.self_attn.attn_output_gate = True
        capa.self_attn._q4_sig = False
        capa.self_attn.o_proj = _o_proj(clase)
    if malo is not None:
        malo(md.layers[1].self_attn)
    md.mtp = Qwen4ExpQSAAttention()
    md.mtp.o_proj = nn.Module()
    return md


@pytest.fixture
def llave(monkeypatch):
    monkeypatch.setattr(sig_q4.envs, "VLLM_Q4_A8", True, raising=False)


def test_cableado(llave):
    md = _modelo(a8_q4.clase_a8())
    assert sig_q4.al_cargar(md) == 2
    assert all(c.self_attn._q4_sig for c in md.layers)
    assert not hasattr(md.mtp, "_q4_sig")


def _sin_a8(attn):
    attn.o_proj.scheme.kernel = object()


def _con_gemv(attn):
    attn.o_proj._q4_gemv = "x"


def _ancho(attn):
    attn.o_proj.input_size_per_partition = 4096


def _sin_compuerta(attn):
    attn.attn_output_gate = False


@pytest.mark.parametrize(
    "malo,motivo",
    [
        (_sin_a8, "no es W4A8"),
        (_con_gemv, "SK-60"),
        (_ancho, "4096"),
        (_sin_compuerta, "sin compuerta"),
    ],
)
def test_capa_que_no_sirve_es_error(llave, malo, motivo):
    md = _modelo(a8_q4.clase_a8(), malo)
    with pytest.raises(ValueError, match=f"layers.1.self_attn: .*{motivo}"):
        sig_q4.al_cargar(md)


def test_sin_a8_rechaza(monkeypatch):
    monkeypatch.setattr(sig_q4.envs, "VLLM_Q4_A8", False, raising=False)
    with pytest.raises(ValueError, match="pide VLLM_Q4_A8"):
        sig_q4.al_cargar(_modelo(a8_q4.clase_a8()))


class Qwen4QSAKVInt8(Qwen4ExpQSAAttention):
    """Doble de la subclase de VLLM_Q4_KV_INT8 (qsa_kv_int8.py)."""


def test_con_la_kv_int8_marca_la_subclase(llave):
    """Con VLLM_Q4_KV_INT8 las capas son Qwen4QSAKVInt8: al_cargar las marca igual
    (la corrida con todo del 07-12 corto con "sin capas QSA en el tronco")."""
    md = _modelo(a8_q4.clase_a8())
    for capa in md.layers:
        nueva = Qwen4QSAKVInt8()
        nueva.attn_output_gate, nueva._q4_sig = True, False
        nueva.o_proj = capa.self_attn.o_proj
        capa.self_attn = nueva
    assert sig_q4.al_cargar(md) == 2
    assert all(c.self_attn._q4_sig for c in md.layers)


def test_sin_qsa_rechaza(llave):
    with pytest.raises(ValueError, match="sin capas QSA"):
        sig_q4.al_cargar(nn.Module())


# ------------------------------------------------------------------ forward


@pytest.fixture
def kernels(monkeypatch):
    """SK-61bf por su emulacion y Marlin por una cuenta que deja ver su entrada."""
    llamadas = []

    def sig(a, g, signos, gscale):
        llamadas.append(("sk61bf", a.shape[0]))
        ab = a.contiguous().view(torch.int16).numpy().view(np.uint16)
        gb = g.contiguous().view(torch.int16).numpy().view(np.uint16)
        q, esc = emu.sk61bf_sig_had_q8(
            ab, gb, signos.numpy(), np.float32(gscale.item())
        )
        return torch.from_numpy(q), torch.from_numpy(esc).reshape(-1, 1)

    def gemm(k, lin, q, esc):
        llamadas.append(("marlin", q.shape[0]))
        return (q[:, :64].float() * esc).to(torch.bfloat16)

    monkeypatch.setattr(torch.ops.idiotsavant, "q4_sig_q8", sig, raising=False)
    monkeypatch.setattr(a8_q4, "gemm_int8", gemm)
    return llamadas


def _qsa(monkeypatch, prendida, T, seed=7):
    from vllm.models.qwen4_exp.nvidia import (
        model,  # noqa: F401 (orden de import)
        qsa,
    )

    a, g = _ag(T, seed)
    at = torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
    gt = torch.from_numpy(g.view(np.int16)).view(torch.bfloat16)
    yo = types.SimpleNamespace(
        num_heads=16,
        num_kv_heads=1,
        head_dim=128,
        layer_name="l",
        _q4_juntas=None,
        _q4_sig=prendida,
    )
    yo.qkv_proj = lambda h: (h, None)
    yo._project_qkv_gate = lambda qkv, pos: (
        torch.zeros(T, HS, dtype=torch.bfloat16),
        torch.zeros(T, 128, dtype=torch.bfloat16),
        torch.zeros(T, 128, dtype=torch.bfloat16),
        gt,
    )
    vista = []

    def o_proj_viejo(x):
        vista.append(x)
        return x[:, :64], None

    yo.o_proj = _o_proj(a8_q4.clase_a8())
    yo.o_proj.forward = o_proj_viejo
    yo.o_proj.__call__ = o_proj_viejo

    def atencion(h, pos, q, k, v, out, nombre):
        out.copy_(at.view_as(out))

    monkeypatch.setattr(qsa, "qwen4_exp_qsa_with_output", atencion)
    monkeypatch.setattr(
        qsa,
        "current_platform",
        types.SimpleNamespace(opaque_attention_op=lambda: False),
    )
    monkeypatch.setattr(qsa, "_encode_layer_name", lambda n: n)
    y = qsa.Qwen4ExpQSAAttention.forward(
        yo, torch.zeros(T, dtype=torch.long), torch.zeros(T, HS, dtype=torch.bfloat16)
    )
    return y, vista, at, gt, a, g


def test_forward_apagada_igual_que_siempre(kernels, monkeypatch):
    y, vista, at, gt, _, _ = _qsa(monkeypatch, False, 3)
    assert kernels == []
    assert len(vista) == 1
    assert torch.equal(vista[0], at * torch.sigmoid(gt))


@pytest.mark.parametrize("T", [1, 2, 8])
def test_forward_prendida_va_por_sk61bf(kernels, monkeypatch, T):
    y, vista, _, _, a, g = _qsa(monkeypatch, True, T)
    assert vista == []
    assert kernels == [("sk61bf", T), ("marlin", T)]
    q, esc = emu.sk61bf_sig_had_q8(a, g, _signos(), GSCALE)
    ref = (
        torch.from_numpy(q)[:, :64].float() * torch.from_numpy(esc).reshape(-1, 1)
    ).to(torch.bfloat16)
    assert torch.equal(y, ref)


def test_suma_entre_placas(kernels, monkeypatch):
    from vllm.idiotsavant import ar_int8
    from vllm.model_executor.layers import linear as dist

    lin = _o_proj(a8_q4.clase_a8())
    lin.tp_size = 2
    sumas = []
    monkeypatch.setattr(
        dist,
        "tensor_model_parallel_all_reduce",
        lambda x: sumas.append("nccl") or x * 2,
    )
    monkeypatch.setattr(ar_int8, "activo", lambda: False)
    a, g = _ag(2, 9)
    at = torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
    gt = torch.from_numpy(g.view(np.int16)).view(torch.bfloat16)
    y1 = sig_q4.o_proj(lin, at, gt)
    assert sumas == ["nccl"]
    monkeypatch.setattr(ar_int8, "activo", lambda: True)
    monkeypatch.setattr(
        ar_int8, "all_reduce_int8", lambda x: sumas.append("pn120") or x * 2
    )
    y2 = sig_q4.o_proj(lin, at, gt)
    assert sumas == ["nccl", "pn120"] and torch.equal(y1, y2)
    lin.reduce_results = False
    sig_q4.o_proj(lin, at, gt)
    assert sumas == ["nccl", "pn120"]


def test_fake_da_la_forma():
    a = torch.empty((5, HS), dtype=torch.bfloat16)
    q, esc = sig_q4._sig_q8_fake(a, a, None, None)
    assert q.shape == (5, HS) and q.dtype == torch.int8
    assert esc.shape == (5, 1) and esc.dtype == torch.float32
