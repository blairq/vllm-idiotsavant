# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_ROUTER_M sin placa: a que kernel va el router y la fila de la llave.

Que garantiza
-------------
* Apagada: ``router_sk`` lanza SK-43bf con la grilla de siempre (33, ceil(T/4)).
* Prendida: de 1 a 8 filas SK-43bfm con (33, 1) y los mismos argumentos; con 9 o mas,
  SK-43bf. ``al_cargar_m`` sin VLLM_Q4_ROUTER_SK es error.
* La fila ``llave router M`` y la llave ``--router-m`` (prende --router-sk).

    VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_router_m_q4_cpu.py
"""

import argparse
import pathlib
import sys

import pytest
import torch

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import llave_router_m_q4 as ll  # noqa: E402
import llaves_q4  # noqa: E402

from vllm.idiotsavant import moe_q4  # noqa: E402


class _K:
    def __init__(self, nombre, llamadas):
        self.nombre, self.llamadas = nombre, llamadas

    def lanzar(self, grilla, args, **kw):
        self.llamadas.append((self.nombre, grilla, tuple(map(type, args))))


@pytest.fixture
def router(monkeypatch):
    llamadas = []
    monkeypatch.setattr(moe_q4, "_kernel", lambda: _K("sk43bf", llamadas))
    monkeypatch.setattr(moe_q4, "_kernel_m", lambda: _K("sk43bfm", llamadas))
    monkeypatch.setitem(
        moe_q4._trabajo,
        None,
        (torch.zeros(8, dtype=torch.int32), torch.zeros(8, dtype=torch.int32)),
    )
    monkeypatch.setattr(moe_q4, "_visto_m", [])
    estado = {"m": False}
    monkeypatch.setattr(moe_q4, "_router_m", lambda: estado["m"])
    wr = torch.zeros((moe_q4.EXPERTOS + 1, moe_q4.HS), dtype=torch.bfloat16)
    return llamadas, estado, wr


def _x(t):
    return torch.zeros((t, moe_q4.HS), dtype=torch.bfloat16)


def test_apagada_sk43bf(router):
    llamadas, _, wr = router
    for t in (1, 8, 9, 36):
        moe_q4.router_sk(_x(t), wr, 3)
    assert [(n, g) for n, g, _ in llamadas] == [
        ("sk43bf", (33, 1)),
        ("sk43bf", (33, 2)),
        ("sk43bf", (33, 3)),
        ("sk43bf", (33, 9)),
    ]


def test_prendida_hasta_8_filas(router):
    llamadas, estado, wr = router
    estado["m"] = True
    for t in (1, 4, 8, 9, 16):
        moe_q4.router_sk(_x(t), wr, 4)
    assert [(n, g) for n, g, _ in llamadas] == [
        ("sk43bfm", (33, 1)),
        ("sk43bfm", (33, 1)),
        ("sk43bfm", (33, 1)),
        ("sk43bf", (33, 3)),
        ("sk43bf", (33, 4)),
    ]
    assert len({a for _, _, a in llamadas}) == 1, "mismos argumentos"
    assert moe_q4._visto_m == [1]


def test_al_cargar_pide_router_sk(monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_Q4_ROUTER_SK", False, raising=False)
    monkeypatch.setenv("VLLM_Q4_ROUTER_SK", "0")
    with pytest.raises(ValueError, match="pide VLLM_Q4_ROUTER_SK"):
        moe_q4.al_cargar_m()


def _linea(r, n=8, t=1):
    return (
        f"(Worker_TP{r} pid=9) INFO [moe_q4.py:1] [Q4 ROUTER M] rango {r}: SK-43bfm "
        f"para 1 a {n} filas (SK-43bf con mas)\n"
        f"(Worker_TP{r} pid=9) INFO [moe_q4.py:2] [Q4 ROUTER M] rango {r}: primer "
        f"router por SK-43bfm ({t} filas)\n"
    )


def test_fila():
    ok, fila = ll.revisar_texto(_linea(0) + _linea(1, t=8))
    assert ok and fila.startswith("llave router M ok "), fila
    for malo in (
        _linea(0),
        _linea(0) + _linea(1, n=4),
        "",
        _linea(0) + _linea(1).split("\n")[0] + "\n",
    ):
        ok, fila = ll.revisar_texto(malo)
        assert not ok and "MAL" in fila


def test_llave_prende_router_sk():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--router-m"])
    assert {x.sufijo for x in llaves_q4.prendidas(a)} == {"router_m", "router_sk"}
