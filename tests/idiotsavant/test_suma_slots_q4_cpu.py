# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_SUMA_SLOTS (SK-24bfs, vllm/idiotsavant/suma_slots_q4.py) sin placa.

Que garantiza
-------------
* La emulacion (sk24bfs_emu.py) es la cuenta de hoy: ``slots`` es la suma fp32 en
  orden de moe_sum (contra una cuenta escalar independiente, con -0 y cancelaciones)
  y ``sumar_placas`` redondea UNA vez la suma exacta (contra fracciones exactas de
  Python, incluso con exponentes muy distintos).
* El cableado: ``al_cargar`` marca las capas MoE del tronco con A8 y la suma afuera
  (y les saca ``q4_ar_moe`` al decoder), no el MTP; una capa sin A8 o sin la suma
  afuera es ERROR de carga con su nombre; sin las llaves que pide, rechaza.
* ``moe_adelante`` prendida va por la op que suma slots y placas; apagada, como
  siempre. ``moe_ar_cuda``: menos de 64 filas por SK-24bfs con los 9 slots sin sumar,
  64 o mas por moe_sum + ar_q4; sin P2P es error (sin repliegue).
* La implementacion falsa da la forma.

    VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -q \
        --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_suma_slots_q4_cpu.py
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import pathlib  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402
from fractions import Fraction  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

QL = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(QL))

import sk24bfs_emu as emu  # noqa: E402

from vllm.idiotsavant import a8_q4, ar_q4, suma_slots_q4  # noqa: E402

HS, SLOTS = 2048, 9


def _c3(T, seed):
    r = np.random.default_rng(seed)
    x = r.standard_normal((T, SLOTS, HS)) * np.exp(r.uniform(-8, 3, (T, SLOTS, HS)))
    x[:, :, :4] = [0.0, -0.0, 1.0, -1.0]
    b = emu.f32_a_bf16(x.astype(np.float32))
    b[:, 1, 4:8] = b[:, 0, 4:8] ^ 0x8000  # cancelaciones
    b[:, :, 8] = 0x8000  # todos -0: moe_sum da +0 (0 + -0)
    return b


def test_slots_es_moe_sum():
    c3 = _c3(3, 1)
    y = emu.slots(c3)
    v = emu.bf16_a_f32(c3)
    for t, j in [(0, 0), (1, 5), (2, 8), (0, 100), (2, 2047)]:
        acc = np.float32(0)
        for k in range(SLOTS):
            acc = np.float32(acc + v[t, k, j])
        assert y[t, j] == emu.f32_a_bf16(np.array([acc]))[0], (t, j)
    assert (y[:, 8] == 0).all()


def _bf16_exacto(f: Fraction) -> int:
    """Bits bf16 de la fraccion f, redondeo al par (normales)."""
    if f == 0:
        return 0
    s = 0x8000 if f < 0 else 0
    f = abs(f)
    e = f.numerator.bit_length() - f.denominator.bit_length()
    while Fraction(2) ** e > f:
        e -= 1
    while Fraction(2) ** (e + 1) <= f:
        e += 1
    m = f / Fraction(2) ** (e - 7)
    q, rem = divmod(m.numerator, m.denominator)
    if 2 * rem > m.denominator or (2 * rem == m.denominator and q & 1):
        q += 1
    if q == 256:
        q, e = 128, e + 1
    return s | ((e + 127) << 7) | (q - 128)


def test_sumar_placas_un_redondeo():
    r = np.random.default_rng(2)
    a = emu.f32_a_bf16(
        (r.standard_normal(400) * 2.0 ** r.integers(-60, 60, 400)).astype(np.float32)
    )
    b = emu.f32_a_bf16(
        (r.standard_normal(400) * 2.0 ** r.integers(-60, 60, 400)).astype(np.float32)
    )
    b[:20] = a[:20] ^ 0x8000
    got = emu.sumar_placas(a, b)
    fa, fb = emu.bf16_a_f32(a), emu.bf16_a_f32(b)
    for i in range(400):
        ref = _bf16_exacto(Fraction(float(fa[i])) + Fraction(float(fb[i])))
        assert got[i] == ref, (i, hex(a[i]), hex(b[i]))


def test_sk24bfs_conmutativa():
    c0, c1 = _c3(2, 3), _c3(2, 4)
    assert np.array_equal(emu.sk24bfs(c0, c1), emu.sk24bfs(c1, c0))


# ------------------------------------------------------------------ cableado


class Qwen4ExpDecoderLayer(nn.Module):
    """Doble: suma_slots_q4 busca por el nombre de la clase."""


def _capa(a8=True, afuera=True):
    c = Qwen4ExpDecoderLayer()
    c.mlp = nn.Module()
    c.mlp.experts = nn.Module()
    c.mlp.q4_a8 = a8
    c.q4_ar_moe = afuera
    return c


def _modelo(malo=None):
    md = nn.Module()
    md.layers = nn.ModuleList([_capa(), _capa()])
    if malo is not None:
        malo(md.layers[1])
    densa = Qwen4ExpDecoderLayer()
    densa.mlp = nn.Module()
    md.layers.append(densa)
    md.mtp = nn.ModuleList([_capa(afuera=False)])
    return md


@pytest.fixture
def llaves(monkeypatch):
    monkeypatch.setattr(suma_slots_q4.envs, "VLLM_Q4_A8", True, raising=False)
    monkeypatch.setattr(suma_slots_q4.envs, "VLLM_Q4_AR_MOE_I8", True, raising=False)


def test_cableado(llaves):
    md = _modelo()
    assert suma_slots_q4.al_cargar(md) == 2
    for c in md.layers[:2]:
        assert c.mlp._q4_suma_slots and c.q4_ar_moe is False
    assert not hasattr(md.mtp[0].mlp, "_q4_suma_slots")


def _sin_a8(c):
    c.mlp.q4_a8 = False


def _sin_afuera(c):
    c.q4_ar_moe = False


@pytest.mark.parametrize(
    "malo,motivo", [(_sin_a8, "no va por A8"), (_sin_afuera, "AR_MOE_I8")]
)
def test_capa_que_no_sirve_es_error(llaves, malo, motivo):
    with pytest.raises(ValueError, match=f"layers.1: .*{motivo}"):
        suma_slots_q4.al_cargar(_modelo(malo))


@pytest.mark.parametrize("falta", ["VLLM_Q4_A8", "VLLM_Q4_AR_MOE_I8"])
def test_sin_llaves_rechaza(llaves, monkeypatch, falta):
    monkeypatch.setattr(suma_slots_q4.envs, falta, False, raising=False)
    with pytest.raises(ValueError, match="pide VLLM_Q4_A8=1 y VLLM_Q4_AR_MOE_I8=1"):
        suma_slots_q4.al_cargar(_modelo())


# ------------------------------------------------------------------ forward


@pytest.fixture
def camino(monkeypatch):
    llamadas = []

    def moe(x, capa, sumar=True):
        llamadas.append(("moe", x.shape[0], sumar))
        T = x.shape[0]
        return x.new_zeros((T, SLOTS, HS) if not sumar else (T, HS))

    def suma(c3):
        llamadas.append(("sk24bfs", tuple(c3.shape)))
        return c3.new_ones((c3.shape[0], HS))

    def impl(y):
        llamadas.append(("ar_q4", y.shape[0]))
        return y

    monkeypatch.setattr(a8_q4, "moe_cuda", moe)
    monkeypatch.setattr(suma_slots_q4, "suma_cuda", suma)
    monkeypatch.setattr(ar_q4, "_impl", impl)
    monkeypatch.setattr(ar_q4, "asegurar_inicializado", lambda h: True)
    monkeypatch.setitem(ar_q4._estado, "maxbytes", 64 * HS * 2)
    monkeypatch.setitem(ar_q4._estado, "rank", 0)
    return llamadas


@pytest.mark.parametrize("T", [1, 2, 8, 63])
def test_pocas_filas_por_sk24bfs(camino, T):
    y = suma_slots_q4.moe_ar_cuda(torch.zeros((T, HS), dtype=torch.bfloat16), "c")
    assert camino == [("moe", T, False), ("sk24bfs", (T, SLOTS, HS))]
    assert tuple(y.shape) == (T, HS)


def test_muchas_filas_como_hoy(camino):
    suma_slots_q4.moe_ar_cuda(torch.zeros((64, HS), dtype=torch.bfloat16), "c")
    assert camino == [("moe", 64, True), ("ar_q4", 64)]


def test_sin_p2p_es_error(camino, monkeypatch):
    monkeypatch.setattr(ar_q4, "asegurar_inicializado", lambda h: False)
    with pytest.raises(RuntimeError, match="no tiene repliegue"):
        suma_slots_q4.moe_ar_cuda(torch.zeros((1, HS), dtype=torch.bfloat16), "c")


def test_moe_adelante(monkeypatch):
    vistas = []
    monkeypatch.setattr(
        torch.ops.idiotsavant,
        "q4_a8_moe_ar",
        lambda x, c: vistas.append("ar") or x,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.idiotsavant,
        "q4_a8_moe",
        lambda x, c: vistas.append("moe") or x,
        raising=False,
    )
    from vllm.idiotsavant import moe_q4

    monkeypatch.setattr(moe_q4, "suma_afuera", lambda blk: True)
    blk = types.SimpleNamespace(_q4_capa="c", tp_size=2)
    x = torch.zeros((1, 3, HS), dtype=torch.bfloat16)
    assert a8_q4.moe_adelante(blk, x).shape == x.shape and vistas == ["moe"]
    blk._q4_suma_slots = True
    assert a8_q4.moe_adelante(blk, x).shape == x.shape and vistas == ["moe", "ar"]


def test_fake_da_la_forma():
    y = suma_slots_q4._moe_ar_fake(torch.empty((5, HS), dtype=torch.bfloat16), "c")
    assert y.shape == (5, HS) and y.dtype == torch.bfloat16
