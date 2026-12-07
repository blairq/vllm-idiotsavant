# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_GEMV (SK-60, vllm/idiotsavant/gemv_q4.py) sin placa.

Que garantiza
-------------
* La emulacion lee el formato de Marlin W4A8 como lo arma vLLM: ``desempacar`` y
  ``escalas`` de sk60_emu.py devuelven los nibbles y las escalas que se pasaron a
  ``marlin_weights`` / ``marlin_permute_scales`` con ``is_a_8bit`` (el kernel lee
  con los mismos indices).
* La emulacion es la lineal que se quiere: contra la cuenta en float64 sobre el int8
  de SK-42bf, a lo sumo el redondeo de la salida (fp32 y bf16).
* ``revisar_escalas`` rechaza escalas negativas y cuenta las columnas
  en riesgo de int32 en Marlin; ``reparto`` cubre todas las unidades sin solaparse.
* El cableado: con la llave, ``al_cargar`` marca las lineales W4A8 del tronco que se
  llaman (no las juntadas ni el MTP) y una que SK-60 no puede servir (escala
  negativa, forma con relleno) es ERROR de carga con su nombre;
  ``apply_weights`` de MarlinA8Q4Kernel con 1 a 16 filas va por SK-60 (aca su
  emulacion, bit a bit) y con 17 por SK-42bf + Marlin. Sin VLLM_Q4_A8 o sin
  VLLM_Q4_GEMM_JUNTAS, ``al_cargar`` rechaza. ``variante`` elige m1, m2, q8 o q16.

    VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -q \
        --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_gemv_q4_cpu.py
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

import sk60_emu as emu  # noqa: E402
from sk42bf_emu import bits_bf16  # noqa: E402

from vllm.idiotsavant import a8_q4, gemv_q4  # noqa: E402
from vllm.model_executor.layers.quantization.utils.marlin_utils import (  # noqa: E402
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (  # noqa: E402
    get_weight_perm,
    marlin_weights,
)
from vllm.scalar_type import scalar_types  # noqa: E402

HS = 2048


def _marlin(n, seed=0, smax=4096):
    """(wq Marlin W4A8, ws int16 permutadas, w4 [2048, n], s16 [16, n])."""
    r = np.random.default_rng(seed)
    w4 = r.integers(0, 16, (HS, n))
    s16 = r.integers(1, smax + 1, (HS // 128, n))
    wq = marlin_weights(torch.from_numpy(w4), HS, n, 4, get_weight_perm(4, True), True)
    ws = marlin_permute_scales(
        torch.from_numpy(s16).to(torch.int16), HS, n, 128, is_a_8bit=True
    )
    return wq, ws, w4, s16


def _x(T, seed=1):
    r = np.random.default_rng(seed)
    x = (r.standard_normal((T, HS)) * np.exp(r.uniform(-3, 3, (T, 1)))).astype(
        np.float32
    )
    x[:, r.integers(0, HS, 8)] *= 40  # columnas grandes, como en el modelo
    return bits_bf16(x)


def _signos():
    return a8_q4.signos_semilla(HS, 20260924)


@pytest.mark.parametrize("n", [32, 96])
def test_formato_de_marlin(n):
    wq, ws, w4, s16 = _marlin(n)
    assert tuple(wq.shape) == (HS // 16, 2 * n)
    np.testing.assert_array_equal(emu.desempacar(wq.numpy(), n), w4)
    np.testing.assert_array_equal(emu.escalas(ws.numpy(), n), s16)


@pytest.mark.parametrize("T", [1, 2])
def test_emulacion_es_la_lineal(T):
    n = 64
    wq, ws, w4, s16 = _marlin(n, seed=T)
    xb = _x(T, seed=10 + T)
    g = np.float32(0.0123)
    y = emu.bf16_a_f32(emu.sk60(xb, _signos(), g, wq.numpy(), ws.numpy()))
    ref = emu.referencia(xb, _signos(), g, w4, s16)
    # medio ulp relativo de fp32 (2^-24, dos veces) y de bf16 (2^-8), y la ftz
    tol = np.abs(ref) * (2.0**-8 + 2.0**-22) + 1e-30
    assert np.all(np.abs(y - ref) <= tol)
    assert np.abs(ref).max() > 0


def test_revisar_escalas():
    s = torch.ones((16, 64), dtype=torch.int16)
    r = gemv_q4.revisar_escalas(s.view(torch.bfloat16))
    assert r == {"max": 1, "marlin_riesgo": 0, "columnas": 64}
    s[:, 3] = 4096
    s[:, 5] = 2000
    # peor caso 130048 * suma: con 16 x 4096 y 16 x 2000 pasa 2^31; con 16 x 1000
    # (2.08e9) no
    s[:, 7] = 1000
    r = gemv_q4.revisar_escalas(s)
    assert r["max"] == 4096 and r["marlin_riesgo"] == 2
    s[0, 0] = -1
    with pytest.raises(ValueError, match="negativas"):
        gemv_q4.revisar_escalas(s)
    with pytest.raises(ValueError, match="se esperan"):
        gemv_q4.revisar_escalas(torch.ones((8, 64), dtype=torch.int16))


@pytest.mark.parametrize("n,sms", [(32, 82), (6272, 82), (2048, 82), (5248, 7)])
def test_reparto_cubre_todo(n, sms):
    g, base, resto = gemv_q4.reparto(n, sms)
    u = n // 32 * 16
    rangos = [(b * base + min(b, resto), base + (b < resto)) for b in range(g)]
    assert rangos[0][0] == 0
    assert all(a + n_ == rangos[i + 1][0] for i, (a, n_) in enumerate(rangos[:-1]))
    assert rangos[-1][0] + rangos[-1][1] == u
    assert g <= 2 * sms


# ------------------------------------------------------------------ cableado


def _lineal(n, seed, clase):
    wq, ws, w4, s16 = _marlin(n, seed)
    m = nn.Module()
    m.weight_packed = nn.Parameter(wq, requires_grad=False)
    m.weight_scale = nn.Parameter(ws.view(torch.bfloat16), requires_grad=False)
    m.input_global_scale = nn.Parameter(torch.tensor([0.02]), requires_grad=False)
    m.bias = None
    m.register_buffer("_q4a8_signos", torch.from_numpy(_signos()).to(torch.int32))
    k = object.__new__(clase)
    k.config = types.SimpleNamespace(
        act_type=torch.int8,
        weight_type=scalar_types.uint4b8,
        group_size=128,
        zero_points=False,
        has_g_idx=False,
        partition_weight_shape=(HS, n),
    )
    k.w_q_name, k.w_s_name = "weight_packed", "weight_scale"
    k.w_zp_name = k.w_gidx_name = None
    m.scheme = types.SimpleNamespace(kernel=k)
    return m


@pytest.fixture
def cableado(monkeypatch):
    monkeypatch.setattr(gemv_q4, "_lineales", {})
    monkeypatch.setattr(gemv_q4, "_ws", {})
    llamadas = []

    def gemv(x, signos, gscale, wq, ws, por_sm=2):
        llamadas.append(("sk60", x.shape[0]))
        xb = x.view(torch.int16).numpy().view(np.uint16)
        y = emu.sk60(xb, signos.numpy(), np.float32(gscale.item()), wq.numpy(),
                     ws.view(torch.int16).numpy())
        return torch.from_numpy(y.view(np.int16)).view(torch.bfloat16)

    def q8(x, signos, gscale):
        llamadas.append(("sk42bf", x.shape[0]))
        return x.shape[0], "esc"

    def gemm(k, lin, q, esc):
        llamadas.append(("marlin", q))
        return torch.zeros((q, k.config.partition_weight_shape[1]),
                           dtype=torch.bfloat16)

    monkeypatch.setattr(gemv_q4, "gemv_cuda", gemv)
    monkeypatch.setattr(a8_q4, "q8_cuda", q8)
    monkeypatch.setattr(a8_q4, "gemm_int8", gemm)
    monkeypatch.setattr(
        torch.ops.idiotsavant,
        "q4_a8_q8",
        q8,
        raising=False,
    )
    monkeypatch.setattr(gemv_q4.envs, "VLLM_Q4_A8", True, raising=False)
    monkeypatch.setattr(gemv_q4.envs, "VLLM_Q4_GEMM_JUNTAS", True, raising=False)
    return llamadas


def _modelo(clase, malo=None):
    """Una GDN con in_proj_ba juntada (no se llama: con forma que SK-60 no sirve), una
    QSA y el MTP. ``malo``: cambio que rompe el qkv_proj de la QSA."""
    md = nn.Module()
    md.layers = nn.ModuleList([nn.Module(), nn.Module()])
    gdn = md.layers[0].linear_attn = nn.Module()
    gdn.in_proj_qkvz = _lineal(96, 1, clase)
    gdn.in_proj_ba = _lineal(32, 6, clase)
    gdn.in_proj_ba.scheme.kernel.config.partition_weight_shape = (HS, 16)
    gdn._q4_juntas = (96, 16)
    gdn.out_proj = _lineal(64, 2, clase)
    qsa = md.layers[1].self_attn = nn.Module()
    qsa.o_proj = _lineal(64, 3, clase)
    qsa.qkv_proj = _lineal(64, 4, clase)
    if malo is not None:
        malo(qsa.qkv_proj)
    md.mtp = nn.Module()
    md.mtp.o_proj = _lineal(32, 5, clase)
    return md


def test_cableado(cableado):
    clase = a8_q4.clase_a8()
    md = _modelo(clase)
    cuenta = gemv_q4.al_cargar(md)
    assert cuenta == {"in_proj_qkvz": 1, "out_proj": 1, "o_proj": 1, "qkv_proj": 1}
    assert not hasattr(md.layers[0].linear_attn.in_proj_ba, "_q4_gemv")
    assert not hasattr(md.mtp.o_proj, "_q4_gemv")

    lin = md.layers[0].linear_attn.in_proj_qkvz
    k = lin.scheme.kernel
    for T in (1, 2, 3, 8, 16):
        cableado.clear()
        xb = _x(T, seed=30 + T)
        x = torch.from_numpy(xb.view(np.int16)).view(torch.bfloat16)
        y = k.apply_weights(lin, x.reshape(1, T, HS))
        assert cableado == [("sk60", T)]
        assert tuple(y.shape) == (1, T, 96)
        ref = emu.sk60(xb, _signos(), np.float32(0.02), lin.weight_packed.numpy(),
                       lin.weight_scale.view(torch.int16).numpy())
        np.testing.assert_array_equal(
            y.reshape(T, 96).view(torch.int16).numpy().view(np.uint16), ref
        )
    cableado.clear()
    k.apply_weights(lin, torch.zeros((17, HS), dtype=torch.bfloat16))
    assert [c[0] for c in cableado] == ["sk42bf", "marlin"]


def _negativa(lin):
    lin.weight_scale.data.view(torch.int16)[0, 0] = -3


def _relleno(lin):
    lin.scheme.kernel.config.partition_weight_shape = (HS, 48)


@pytest.mark.parametrize("malo,motivo", [(_negativa, "negativas"),
                                         (_relleno, "forma 2048 x 48")])
def test_lineal_que_no_sirve_es_error(cableado, malo, motivo):
    """Con la llave no hay repliegue: la carga falla y dice cual y por que."""
    with pytest.raises(ValueError, match=f"layers.1.self_attn.qkv_proj: .*{motivo}"):
        gemv_q4.al_cargar(_modelo(a8_q4.clase_a8(), malo))


def test_variante():
    assert [gemv_q4.variante(t)[0] for t in (1, 2, 3, 4, 5, 8, 9, 16)] == [
        "m1", "m2", "q8", "q8", "q8", "q8", "q16", "q16"]
    with pytest.raises(AssertionError):
        gemv_q4.variante(17)


def test_sin_a8_rechaza(cableado, monkeypatch):
    monkeypatch.setattr(gemv_q4.envs, "VLLM_Q4_A8", False, raising=False)
    with pytest.raises(ValueError, match="pide VLLM_Q4_A8"):
        gemv_q4.al_cargar(_modelo(a8_q4.clase_a8()))


def test_sin_juntas_rechaza(cableado, monkeypatch):
    monkeypatch.setattr(gemv_q4.envs, "VLLM_Q4_GEMM_JUNTAS", False, raising=False)
    with pytest.raises(ValueError, match="pide VLLM_Q4_GEMM_JUNTAS"):
        gemv_q4.al_cargar(_modelo(a8_q4.clase_a8()))


def test_fake_da_la_forma(cableado):
    md = _modelo(a8_q4.clase_a8())
    gemv_q4.al_cargar(md)
    clave = md.layers[0].linear_attn.out_proj._q4_gemv
    y = gemv_q4._lineal_fake(torch.empty((2, HS), dtype=torch.bfloat16), clave)
    assert tuple(y.shape) == (2, 64) and y.dtype == torch.bfloat16
