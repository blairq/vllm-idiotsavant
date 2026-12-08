# SPDX-License-Identifier: Apache-2.0
"""Fila ``llave slots`` (tools/idiotsavant/qwen4_looped/llave_suma_slots_q4.py) sobre
registros armados con el formato de suma_slots_q4.py, y la llave ``--suma-slots``.

Que garantiza: ok solo si los dos rangos marcaron las 40 capas MoE y corrieron la
primera suma por SK-24bfs; una capa de menos, un rango que falta, sin la primera suma o
un 'NO SIRVE' da MAL. ``--suma-slots`` prende --a8, --router-sk y --ar-moe-i8 y va
con base y dflash (no con mtpN).

    pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_llave_suma_slots_q4.py
"""

import argparse
import pathlib
import sys

import pytest

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import llave_suma_slots_q4 as ll  # noqa: E402
import llaves_q4  # noqa: E402

TIPOS = (["linear_attention"] * 3 + ["full_attention"]) * 10
CFG = {"text_config": {"layer_types": TIPOS, "num_experts": 256}}


def _carga(r, n=40):
    return (
        f"(Worker_TP{r} pid=9) INFO 12-07 [suma_slots_q4.py:99] [Q4 SUMA SLOTS] rango "
        f"{r}: SK-24bfs en {n} capas MoE (menos de 64 filas)\n"
    )


def _primera(r, t=1):
    return (
        f"(Worker_TP{r} pid=9) INFO 12-07 [suma_slots_q4.py:170] [Q4 SUMA SLOTS] rango "
        f"{r}: primera suma de slots y placas por SK-24bfs ({t} filas)\n"
    )


def test_ok():
    ok, fila = ll.revisar_texto(
        _carga(0) + _carga(1) + _primera(0) + _primera(1, 8), CFG
    )
    assert ok, fila
    assert fila.startswith("llave slots  ok ") and "primera con 8 filas" in fila


@pytest.mark.parametrize(
    "texto",
    [
        _carga(0) + _primera(0),
        _carga(0) + _carga(1, 39) + _primera(0) + _primera(1),
        _carga(0) + _carga(1) + _primera(0),
        "",
        _carga(0)
        + _carga(1)
        + _primera(0)
        + _primera(1)
        + "(Worker_TP1 pid=9) ERROR [suma_slots_q4.py:1] [Q4 SUMA SLOTS] rango 1: "
        "SK-24bfs NO SIRVE 1 capas MoE: model.layers.3: el MoE no va por A8\n",
    ],
)
def test_mal(texto):
    ok, fila = ll.revisar_texto(texto, CFG)
    assert not ok and "MAL" in fila


def test_llave_prende_a8_router_y_ar_moe():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--suma-slots"])
    assert set(x.sufijo for x in llaves_q4.prendidas(a)) == {
        "router_sk",
        "a8",
        "ar_moe_i8",
        "suma_slots",
    }
    assert llaves_q4.configuracion(a).endswith("+suma_slots")
    # base y dflash (la verificacion de 8 filas); con mtpN falta q4-w4r-mtp
    datos = pathlib.Path("/d")
    llaves_q4.validar(ap.parse_args(["dflash", "--suma-slots"]), False, datos)
    with pytest.raises(SystemExit, match="solo con base, dflash"):
        llaves_q4.validar(ap.parse_args(["mtp3", "--suma-slots"]), False, datos)
