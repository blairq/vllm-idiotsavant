# SPDX-License-Identifier: Apache-2.0
"""El cableado de VLLM_Q4_PLE_PROY_INT8 en CPU, con la emulacion en lugar de SK-42bf
y SK-56.

Que garantiza
-------------
* La cache de la conversion: la primera vez convierte y escribe, la segunda lee lo
  mismo; otra escala de la tabla (otra huella), un archivo roto o de otra VERSION se
  rehacen.
* Una capa PLE de la forma real (key [8192, 2048], value [2048, 2048], tabla FP8 con
  su escala) despues de ``al_cargar``: buffers q [10240, 2048] int8 y s, el bf16
  liberado, la linea del registro que lee ``pruebas_q4.revisar_ple_proy_int8``; y
  ``proyectar`` con la busqueda FP8 (sin escalar) da key y value cerca de los del
  camino bf16 de hoy (escala en bf16, F.linear), con la escala doblada en s. Una
  busqueda en otro tipo que el convertido es error, no un resultado.
* Con la llave apagada la capa no tiene ``q4_proy_i8`` y el forward es el de siempre
  (las lineas del camino viejo no cambiaron: ver el diff de ple_layer.py).

    VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant \
        -p no:cacheprovider tests/idiotsavant/test_ple_proy_int8_q4_cpu.py
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import pathlib  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

QL = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(QL))

import sk42bf_emu  # noqa: E402

from vllm.idiotsavant import ple_proy_int8_q4 as pp  # noqa: E402
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer  # noqa: E402

ESCALA = 0.0123


def _pesos(semilla=1):
    g = torch.Generator().manual_seed(semilla)
    wk = (torch.randn(pp.KEY, pp.HS, generator=g) * 0.02).bfloat16()
    wv = (torch.randn(pp.VALUE, pp.HS, generator=g) * 0.02).bfloat16()
    return wk, wv


@pytest.fixture(scope="module")
def pesos():
    return _pesos()


def test_cache(pesos, tmp_path):
    wk, wv = pesos
    a, origen = pp.convertir_con_cache(wk, wv, ESCALA, tmp_path)
    assert origen == "convertido"
    b, origen = pp.convertir_con_cache(wk, wv, ESCALA, tmp_path)
    assert origen == "cache"
    assert all(torch.equal(a[k], b[k]) for k in ("q", "s"))
    assert a["q"].shape == (pp.FILAS, pp.HS) and a["s"].shape == (pp.FILAS,)
    c, origen = pp.convertir_con_cache(wk, wv, 2 * ESCALA, tmp_path)
    assert origen == "convertido" and torch.equal(c["q"], a["q"])
    assert len(list(tmp_path.glob("*.pt"))) == 2
    ruta = tmp_path / f"{pp.huella(wk, wv, ESCALA)}.pt"
    ruta.write_bytes(b"roto")
    assert pp.convertir_con_cache(wk, wv, ESCALA, tmp_path)[1] == "convertido"
    d = torch.load(ruta, weights_only=True)
    d["version"] = pp.VERSION + 1
    torch.save(d, ruta)
    assert pp.convertir_con_cache(wk, wv, ESCALA, tmp_path)[1] == "convertido"


def _capa(wk, wv, escala):
    capa = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    nn.Module.__init__(capa)
    capa.prefix = "model.language_model.layers.1.ple"
    capa.key_proj = nn.Linear(pp.HS, pp.KEY, bias=False, dtype=torch.bfloat16)
    capa.value_proj = nn.Linear(pp.HS, pp.VALUE, bias=False, dtype=torch.bfloat16)
    capa.key_proj.weight.data.copy_(wk)
    capa.value_proj.weight.data.copy_(wv)
    emb = nn.Module()
    emb.ngram_embedding = nn.Module()
    if escala is not None:
        emb.ngram_embedding.weight_scale = nn.Parameter(
            torch.tensor([escala], dtype=torch.bfloat16), requires_grad=False)
    capa.ple_embedding = emb
    return capa


def _emulada(x, q, s, sg, gscale):
    """SK-42bf (sk42bf_emu, punto fijo) y SK-56 (pp.emular) en CPU."""
    xq, sx = sk42bf_emu.sk42bf_had_q8(
        x.contiguous().view(torch.int16).numpy().view(np.uint16),
        sg.numpy().astype(np.int32), np.float32(gscale.item()))
    return pp.emular(torch.from_numpy(xq), torch.from_numpy(sx), {"q": q, "s": s})


def test_al_cargar_y_proyectar(pesos, tmp_path, monkeypatch):
    import pruebas_q4

    wk, wv = pesos
    escala = float(torch.tensor(ESCALA, dtype=torch.bfloat16))
    capa = _capa(wk, wv, escala)
    assert not getattr(capa, "q4_proy_i8", False)
    modelo = nn.Module()
    modelo.capa = capa
    linea = pp.al_cargar(modelo, tmp_path)
    assert capa.q4_proy_i8 and capa.q4_proy_fp8
    assert capa.q4_proy_q.dtype == torch.int8 and capa.q4_proy_q.shape == (
        pp.FILAS, pp.HS)
    assert capa.key_proj.weight.numel() == 0 and capa.value_proj.weight.numel() == 0
    ref = pp.convertir(wk, wv, escala)
    assert torch.equal(capa.q4_proy_q, ref["q"]) and torch.equal(capa.q4_proy_s, ref["s"])

    # La linea que revisa pruebas_q4 (una por rango en el registro del servidor).
    texto = "".join(f"(Worker_TP{r} pid=1) INFO x.py:1] {linea}\n" for r in (0, 1))
    log = tmp_path / "servidor.log"
    log.write_text(texto)
    filas = []
    pruebas_q4.revisar_ple_proy_int8(log, types.SimpleNamespace(anotar=filas.append))
    assert len(filas) == 2 and all(" ok " in f for f in filas), filas
    log.write_text(texto.replace("(tabla FP8)", "(tabla sin escala)"))
    with pytest.raises(SystemExit):
        pruebas_q4.revisar_ple_proy_int8(log, types.SimpleNamespace(anotar=print))

    monkeypatch.setattr(pp, "adelante_cuda", _emulada)
    g = torch.Generator().manual_seed(7)
    e = (torch.randn(6, pp.HS, generator=g) * 3).to(torch.float8_e4m3fn)
    k, v = pp.proyectar(capa, e)
    assert k.shape == (6, pp.KEY) and v.shape == (6, pp.VALUE)
    assert k.dtype == v.dtype == torch.bfloat16
    # El camino de hoy: e en bf16 por la escala en bf16 y las dos F.linear bf16.
    x = e.to(torch.bfloat16) * torch.tensor(escala, dtype=torch.bfloat16)
    kb, vb = F.linear(x, wk), F.linear(x, wv)
    for a, b in ((k, kb), (v, vb)):
        rel = float((a.float() - b.float()).norm() / b.float().norm())
        print(f"\nint8 contra bf16: error relativo {rel:.4f}")
        assert rel < 0.03
    with pytest.raises(pp.ErrorPleProy):
        pp.proyectar(capa, e.to(torch.bfloat16))


def test_tabla_sin_escala_y_forma_mala(pesos, tmp_path):
    wk, wv = pesos
    modelo = nn.Module()
    modelo.capa = _capa(wk, wv, None)
    linea = pp.al_cargar(modelo, tmp_path)
    assert "(tabla sin escala)" in linea and not modelo.capa.q4_proy_fp8
    otro = nn.Module()
    otro.capa = _capa(wk, wv, ESCALA)
    otro.capa.value_proj = nn.Linear(pp.HS, 1024, bias=False, dtype=torch.bfloat16)
    with pytest.raises(pp.ErrorPleProy):
        pp.al_cargar(otro, tmp_path)
    assert pp.al_cargar(nn.Linear(4, 4), tmp_path) is None


def test_llave_apagada_por_defecto():
    from vllm import envs

    assert os.environ.get("VLLM_Q4_PLE_PROY_INT8") is None
    assert envs.VLLM_Q4_PLE_PROY_INT8 is False
