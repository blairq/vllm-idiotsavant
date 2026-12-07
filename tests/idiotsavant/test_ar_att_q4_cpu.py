# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_AR_ATT sin placa: la suma de la atencion del lado del Qwen4 (placas_q4.py).

Que garantiza
-------------
* ``ar_int8.py`` (el codigo que usa el 27B) es el de la base, sin el gancho.
* Apagada: el decoder no suma (``q4_ar_att`` en False por defecto) y nada cambia en
  la lista ni en la huella de la compilacion (el op nuevo no esta en ninguna lista).
* ``al_cargar``: arma el P2P al cargar, pone ``reduce_results = False`` en o_proj y
  out_proj del tronco y marca el decoder; no toca el MTP. Sin el P2P, sin 2 placas o
  con una capa sin lineal que sume, ERROR de carga (sin repliegue).
* El op: menos de 64 filas bf16 que entran en la ranura por ``ar_q4.all_reduce_exacto``;
  64 o mas, por el camino de RowParallelLinear (PN120 si esta activo, si no NCCL).
* ``sumar(lin, y)`` es el final de RowParallelLinear.forward (nada si
  ``reduce_results`` es False), y ``sig_q4.o_proj`` lo usa.
* La fila ``llave AR att``.

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_ar_att_q4_cpu.py
"""

import pathlib
import subprocess
import sys

import pytest
import torch
from torch import nn

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import llave_ar_att_q4 as ll  # noqa: E402

from vllm.idiotsavant import ar_q4, placas_q4  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[2]
BASE = "cbb020d5a5"


def test_ar_int8_es_el_de_la_base():
    r = subprocess.run(
        ["git", "diff", "--quiet", BASE, "--", "vllm/idiotsavant/ar_int8.py"],
        cwd=RAIZ,
    )
    assert r.returncode == 0, "ar_int8.py difiere de la base (lo usa el 27B)"


def _cc(monkeypatch, valor):
    """Una CompilationConfig armada como en el arranque, con la llave en ``valor``
    (None: sin la variable, como sin el gancho)."""
    from vllm.config import CompilationConfig
    from vllm.config.compilation import CompilationMode

    if valor is None:
        monkeypatch.delenv("VLLM_Q4_AR_ATT", raising=False)
    else:
        monkeypatch.setenv("VLLM_Q4_AR_ATT", valor)
    cc = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    cc.set_splitting_ops_for_v1(all2all_backend="allgather_reducescatter")
    return cc


def test_apagada_lista_y_huella(monkeypatch):
    """Apagada: la lista de cortes y las huellas (la de la compilacion y la del
    entorno) son las de una configuracion sin el gancho; prendida, la compilacion
    tampoco cambia (la suma va en un op opaco que no corta el grafo)."""
    from vllm import envs
    from vllm.config import CompilationConfig
    from vllm.models.qwen4_exp.nvidia import model  # noqa: F401 (orden de import)
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpDecoderLayer

    op = "vllm::idiotsavant_q4_ar_att"
    assert op not in CompilationConfig._attention_ops
    base = _cc(monkeypatch, None)
    h_env = envs.compile_factors()
    apagada = _cc(monkeypatch, "0")
    assert "_attention_ops" not in vars(apagada)
    assert apagada.splitting_ops == base.splitting_ops
    assert op not in (apagada.splitting_ops or [])
    assert apagada.compute_hash() == base.compute_hash()
    assert envs.compile_factors() == h_env
    prendida = _cc(monkeypatch, "1")
    assert prendida.splitting_ops == base.splitting_ops
    assert prendida.compute_hash() == base.compute_hash()
    assert envs.VLLM_Q4_AR_ATT is True
    texto = pathlib.Path(model.__file__).read_text()
    assert "        if envs.VLLM_Q4_AR_ATT:\n" in texto
    assert "self.q4_ar_att = False" in texto
    assert "if self.q4_ar_att:" in texto
    assert Qwen4ExpDecoderLayer.forward.__code__.co_name == "forward"


class Qwen4ExpDecoderLayer(nn.Module):
    """Doble: placas_q4 busca por el nombre de la clase."""


def _lin():
    m = nn.Module()
    m.reduce_results, m.tp_size = True, 2
    return m


def _modelo():
    md = nn.Module()
    md.layers = nn.ModuleList([Qwen4ExpDecoderLayer(), Qwen4ExpDecoderLayer()])
    md.layers[0].linear_attn = nn.Module()
    md.layers[0].linear_attn.out_proj = _lin()
    md.layers[1].self_attn = nn.Module()
    md.layers[1].self_attn.o_proj = _lin()
    for c in md.layers:
        c.q4_ar_att = False
    md.mtp = Qwen4ExpDecoderLayer()
    md.mtp.self_attn = nn.Module()
    md.mtp.self_attn.o_proj = _lin()
    return md


@pytest.fixture
def placas(monkeypatch):
    import vllm.distributed as dist

    estado = {"tp": 2, "p2p": True}
    monkeypatch.setattr(
        dist, "get_tensor_model_parallel_world_size", lambda: estado["tp"]
    )
    monkeypatch.setattr(ar_q4, "asegurar_inicializado", lambda h: estado["p2p"])
    return estado


def test_al_cargar(placas):
    md = _modelo()
    assert placas_q4.al_cargar(md) == 2
    assert md.layers[0].linear_attn.out_proj.reduce_results is False
    assert md.layers[1].self_attn.o_proj.reduce_results is False
    assert all(c.q4_ar_att for c in md.layers)
    assert md.mtp.self_attn.o_proj.reduce_results is True


@pytest.mark.parametrize(
    "cambio,motivo",
    [
        (lambda e, md: e.update(p2p=False), "no se arma"),
        (lambda e, md: e.update(tp=1), "TP=2"),
        (
            lambda e, md: delattr(md.layers[1].self_attn, "o_proj"),
            "layers.1: sin o_proj",
        ),
    ],
)
def test_sin_repliegue_es_error(placas, cambio, motivo):
    md = _modelo()
    cambio(placas, md)
    with pytest.raises(ValueError, match=motivo):
        placas_q4.al_cargar(md)
    assert md.layers[0].linear_attn.out_proj.reduce_results is True


@pytest.fixture
def camino(monkeypatch):
    from vllm.model_executor.layers import linear as _lin

    llamadas = []
    activo = {"pn120": False}
    monkeypatch.setattr(
        _lin,
        "tensor_model_parallel_all_reduce",
        lambda x: (llamadas.append(("nccl", x.shape[0])), x)[1],
    )
    monkeypatch.setattr(_lin._g120, "activo", lambda: activo["pn120"])
    monkeypatch.setattr(
        _lin._g120, "_impl", lambda x: (llamadas.append(("pn120", x.shape[0])), x)[1]
    )
    monkeypatch.setattr(
        _lin._g120,
        "all_reduce_int8",
        lambda x: (llamadas.append(("pn120", x.shape[0])), x)[1],
    )
    monkeypatch.setattr(ar_q4, "sirve", lambda x: x.dtype == torch.bfloat16)
    monkeypatch.setattr(ar_q4, "_estado", dict(ar_q4._estado, maxbytes=1 << 20, rank=0))
    monkeypatch.setattr(
        ar_q4,
        "all_reduce_exacto",
        lambda x: (llamadas.append(("p2p", x.shape[0])), x + 1)[1],
    )
    return llamadas, activo


def _x(m, h=2048, dtype=torch.bfloat16):
    return torch.zeros((m, h), dtype=dtype)


def test_op(camino):
    llamadas, activo = camino
    y = placas_q4._impl_att(_x(1).reshape(1, 1, 2048))
    assert tuple(y.shape) == (1, 1, 2048) and float(y.float().min()) == 1.0
    for caso, esperado in (
        (_x(63), ("p2p", 63)),
        (_x(64), ("nccl", 64)),
        (_x(2, dtype=torch.float16), ("nccl", 2)),
        (_x(40, 16384), ("nccl", 40)),  # no entra en la ranura
    ):
        llamadas.clear()
        placas_q4._impl_att(caso)
        assert llamadas == [esperado], caso.shape
    activo["pn120"] = True
    llamadas.clear()
    placas_q4._impl_att(_x(300))
    assert llamadas == [("pn120", 300)]


def test_sumar_como_row_parallel(camino):
    llamadas, activo = camino
    lin = _lin()
    placas_q4.sumar(lin, _x(3))
    activo["pn120"] = True
    placas_q4.sumar(lin, _x(4))
    lin.reduce_results = False
    placas_q4.sumar(lin, _x(5))
    lin.reduce_results, lin.tp_size = True, 1
    placas_q4.sumar(lin, _x(6))
    assert llamadas == [("nccl", 3), ("pn120", 4)]
    texto = pathlib.Path(RAIZ / "vllm/idiotsavant/sig_q4.py").read_text()
    assert "placas_q4.sumar(lin, out)" in texto


TIPOS = {
    "text_config": {"layer_types": ["linear_attention"] * 30 + ["full_attention"] * 10}
}
LISTO = (
    "(Worker_TP{r} pid=1) INFO [ar_q4.py:197] [Q4 AR MoE] P2P listo (rank {r}, "
    "0 capas, 8192 KB por ranura, int8 desde 64 filas)\n"
)
CARGA = (
    "(Worker_TP{r} pid=1) INFO [placas_q4.py:99] [Q4 AR att] rango {r}: suma de "
    "la atencion en el decoder en {n} capas (SK-24bf exacta con menos de 64 "
    "filas)\n"
)
PRIMERA = (
    "(Worker_TP{r} pid=1) INFO [placas_q4.py:120] [Q4 AR att] primera suma "
    "exacta por P2P (rank {r}, {m} filas, ancho 2048)\n"
)


def _texto(n=40, m=1, rangos=(0, 1)):
    return "".join(
        LISTO.format(r=r) + CARGA.format(r=r, n=n) + PRIMERA.format(r=r, m=m)
        for r in rangos
    )


def test_fila():
    ok, fila = ll.revisar_texto(_texto(), TIPOS)
    assert ok and fila.startswith("llave AR att ok "), fila
    for malo in (
        _texto(rangos=(0,)),
        _texto() + "WARNING [Q4 AR MoE] P2P desactivado, sigue el all-reduce: x\n",
        _texto() + "ERROR [placas_q4.py:1] [Q4 AR att] rango 1: P2P NO SE ARMA (x)\n",
        _texto(m=64),
        _texto(n=39),
        "",
    ):
        ok, fila = ll.revisar_texto(malo, TIPOS)
        assert not ok and "MAL" in fila
