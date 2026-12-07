# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_AR_ATT sin placa: a donde va la suma de ar_int8._impl y la fila de la llave.

Que garantiza
-------------
* Apagada la llave, ``ar_int8._impl`` no toca ar_q4 (el camino de siempre, tambien el
  del 27B).
* Prendida, con 2 placas: cada llamada arma el P2P (asi la primera, en eager, lo deja
  listo antes de las capturas); menos de 64 filas bf16 van por
  ``ar_q4.all_reduce_exacto``; 64 o mas, o si el P2P no esta, o si no entra en la
  ranura, siguen por el camino de siempre. Con 1 placa no hace nada.
* La fila ``llave AR att`` (llave_ar_att_q4.py): ok con el P2P listo y la primera suma
  exacta en los dos rangos; MAL si falta un rango o si el P2P se desactivo.

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_ar_att_q4_cpu.py
"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import llave_ar_att_q4 as ll  # noqa: E402

from vllm.idiotsavant import ar_int8, ar_q4  # noqa: E402


@pytest.fixture
def camino(monkeypatch):
    import vllm.distributed.communication_op as co
    import vllm.distributed.parallel_state as ps
    from vllm.idiotsavant import ar_p2p

    llamadas = []
    estado = {"listo": True, "w": 2}
    monkeypatch.setattr(ps, "get_tensor_model_parallel_world_size",
                        lambda: estado["w"])
    monkeypatch.setattr(co, "tensor_model_parallel_all_reduce",
                        lambda x: (llamadas.append(("nccl", x.shape[0])), x)[1])
    monkeypatch.setattr(ar_p2p, "asegurar_inicializado", lambda: None)
    monkeypatch.setattr(ar_p2p, "activo", lambda: False)

    def asegurar(h):
        llamadas.append(("asegurar", h))
        return estado["listo"]

    monkeypatch.setattr(ar_q4, "asegurar_inicializado", asegurar)
    monkeypatch.setattr(ar_q4, "sirve", lambda x: x.dtype == torch.bfloat16)
    monkeypatch.setattr(ar_q4, "_estado", dict(ar_q4._estado, maxbytes=1 << 20,
                                               rank=0))
    monkeypatch.setattr(ar_q4, "all_reduce_exacto",
                        lambda x: (llamadas.append(("p2p", x.shape[0])), x + 1)[1])
    return llamadas, estado


def _x(m, h=2048, dtype=torch.bfloat16):
    return torch.zeros((m, h), dtype=dtype)


def test_apagada_no_toca_ar_q4(camino, monkeypatch):
    llamadas, _ = camino
    monkeypatch.setattr(ar_int8, "_ar_att_q4", lambda: False)
    for m in (1, 63, 100):
        ar_int8._impl(_x(m))
    assert llamadas == [("nccl", 1), ("nccl", 63), ("nccl", 100)]


def test_prendida(camino, monkeypatch):
    llamadas, estado = camino
    monkeypatch.setattr(ar_int8, "_ar_att_q4", lambda: True)
    y = ar_int8._impl(_x(1).reshape(1, 1, 2048))
    assert tuple(y.shape) == (1, 1, 2048) and float(y.float().min()) == 1.0
    assert llamadas == [("asegurar", 2048), ("p2p", 1)]
    for caso, esperado in (
        (_x(63), ("p2p", 63)),
        (_x(64), ("nccl", 64)),
        (_x(100), ("nccl", 100)),
        (_x(2, dtype=torch.float16), ("nccl", 2)),
        (_x(300, 2048), ("nccl", 300)),
    ):
        llamadas.clear()
        ar_int8._impl(caso)
        assert llamadas == [("asegurar", caso.shape[1]), esperado], caso.shape
    # no entra en la ranura
    llamadas.clear()
    ar_int8._impl(_x(40, 16384))
    assert llamadas[-1] == ("nccl", 40)
    # sin P2P armado
    estado["listo"] = False
    llamadas.clear()
    ar_int8._impl(_x(1))
    assert llamadas == [("asegurar", 2048), ("nccl", 1)]
    # una placa: ni se intenta
    estado["w"] = 1
    llamadas.clear()
    assert ar_int8._impl(_x(1)) is not None and llamadas == []


LISTO = ("(Worker_TP{r} pid=1) INFO [ar_q4.py:197] [Q4 AR MoE] P2P listo (rank {r}, "
         "0 capas, 8192 KB por ranura, int8 desde 64 filas)\n")
PRIMERA = ("(Worker_TP{r} pid=1) INFO [ar_int8.py:210] [Q4 AR att] primera suma "
           "exacta por P2P (rank {r}, {m} filas, ancho 2048)\n")


def test_fila():
    texto = "".join(LISTO.format(r=r) + PRIMERA.format(r=r, m=1) for r in (0, 1))
    ok, fila = ll.revisar_texto(texto)
    assert ok and fila.startswith("llave AR att ok "), fila
    for malo in (
        LISTO.format(r=0) + PRIMERA.format(r=0, m=1),
        texto + "WARNING [Q4 AR MoE] P2P desactivado, sigue el all-reduce: x\n",
        "".join(LISTO.format(r=r) + PRIMERA.format(r=r, m=64) for r in (0, 1)),
        "",
    ):
        ok, fila = ll.revisar_texto(malo)
        assert not ok and "MAL" in fila
