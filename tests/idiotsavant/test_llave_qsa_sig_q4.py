# SPDX-License-Identifier: Apache-2.0
"""Fila ``llave QSA sig`` (tools/idiotsavant/qwen4_looped/llave_qsa_sig_q4.py) sobre
registros armados con el formato de sig_q4.py, y la llave ``--qsa-sig`` en llaves_q4.py.

Que garantiza: ok solo si los dos rangos marcaron las 10 capas QSA del tronco y
corrieron la primera compuerta por SK-61bf; una capa de menos, un rango que falta, sin
la primera llamada o un 'NO SIRVE' en el registro da MAL. ``--qsa-sig`` prende tambien
--a8 y --router-sk y va con base y dflash (no con mtpN).

    pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_llave_qsa_sig_q4.py
"""

import argparse
import pathlib
import sys

import pytest

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import llave_qsa_sig_q4 as ll  # noqa: E402
import llaves_q4  # noqa: E402

TIPOS = (["linear_attention"] * 3 + ["full_attention"]) * 10
CFG = {"text_config": {"layer_types": TIPOS, "num_experts": 256}}


def _carga(r, n=10):
    return (
        f"(Worker_TP{r} pid=9) INFO 12-07 [sig_q4.py:99] [Q4 SIG] rango {r}: SK-61bf "
        f"en {n} capas QSA (o_proj); MTP sin tocar: 1\n"
    )


def _primera(r, t=1):
    return (
        f"(Worker_TP{r} pid=9) INFO 12-07 [sig_q4.py:120] [Q4 SIG] rango {r}: primera "
        f"compuerta + int8 por SK-61bf ({t} filas)\n"
    )


def test_ok():
    ok, fila = ll.revisar_texto(
        _carga(0) + _carga(1) + _primera(0) + _primera(1, 8), CFG
    )
    assert ok, fila
    assert fila.startswith("llave QSA sig ok ") and "primera con 8 filas" in fila


@pytest.mark.parametrize(
    "texto",
    [
        _carga(0) + _primera(0),
        _carga(0) + _carga(1, 9) + _primera(0) + _primera(1),
        _carga(0) + _carga(1) + _primera(0),
        "",
        _carga(0)
        + _carga(1)
        + _primera(0)
        + _primera(1)
        + "(Worker_TP1 pid=9) ERROR [sig_q4.py:1] [Q4 SIG] rango 1: SK-61bf NO SIRVE "
        "1 capas QSA: model.layers.3.self_attn: o_proj no es W4A8\n",
    ],
)
def test_mal(texto):
    ok, fila = ll.revisar_texto(texto, CFG)
    assert not ok and "MAL" in fila


def test_llave_prende_a8_y_router():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--qsa-sig"])
    assert [x.sufijo for x in llaves_q4.prendidas(a)] == ["router_sk", "a8", "qsa_sig"]
    assert llaves_q4.configuracion(a) == "base+router_sk+a8+qsa_sig"
    # base y dflash (la verificacion de 8 filas); con mtpN falta q4-w4r-mtp
    datos = pathlib.Path("/d")
    llaves_q4.validar(ap.parse_args(["dflash", "--qsa-sig"]), False, datos)
    with pytest.raises(SystemExit, match="solo con base, dflash"):
        llaves_q4.validar(ap.parse_args(["mtp3", "--qsa-sig"]), False, datos)
