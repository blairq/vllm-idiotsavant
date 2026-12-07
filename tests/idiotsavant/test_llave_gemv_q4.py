# SPDX-License-Identifier: Apache-2.0
"""Fila ``llave GEMV`` (tools/idiotsavant/qwen4_looped/llave_gemv_q4.py) sobre registros
armados con el formato de gemv_q4.py, y la llave ``--gemv`` en llaves_q4.py.

Que garantiza: ok solo si los dos rangos pusieron las cuatro lineales grandes de todas
las capas (30 GDN, 10 QSA) en SK-60 hasta 16 filas y corrieron el primer SK-60 de 1
fila; una capa de menos, un rango que falta, sin el primer SK-60, otro tope de filas o
un 'NO SIRVE' en el registro da MAL. ``--gemv`` prende tambien
--a8, --router-sk y --gemm-juntas y va solo con base.

    pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_llave_gemv_q4.py
"""

import argparse
import pathlib
import sys

import pytest

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import llave_gemv_q4 as ll  # noqa: E402
import llaves_q4  # noqa: E402

TIPOS = (["linear_attention"] * 3 + ["full_attention"]) * 10
CFG = {"text_config": {"layer_types": TIPOS, "num_experts": 256}}
CUENTAS = (
    "in_proj_ba=30 in_proj_qkvz=30 index_qk_proj=10 o_proj=10 out_proj=30 qkv_proj=10"
)


def _carga(r, cuentas=CUENTAS):
    return (
        f"(Worker_TP{r} pid=9) INFO 12-07 [gemv_q4.py:240] [Q4 GEMV] rango {r}: SK-60 "
        f"en 120 lineales (T <= 16; {cuentas}); escalas int16 max 4096, columnas con "
        f"peor caso int32 de Marlin >= 2^31: 5 de 9000; juntadas sin llamar: 40\n"
    )


def _primero(r, t=1):
    return (
        f"(Worker_TP{r} pid=9) INFO 12-07 [gemv_q4.py:267] [Q4 GEMV] rango {r}: primer "
        f"SK-60 ({t} filas, model.layers.0.linear_attn.in_proj_qkvz)\n"
    )


def test_ok():
    ok, fila = ll.revisar_texto(
        _carga(0) + _carga(1) + _primero(0) + _primero(1) + _primero(1, 2), CFG
    )
    assert ok, fila
    assert fila.startswith("llave GEMV   ok ") and "filas [1, 2]" in fila


@pytest.mark.parametrize(
    "texto",
    [
        _carga(0) + _primero(0),
        _carga(0) + _carga(1, CUENTAS.replace("o_proj=10", "o_proj=9"))
        + _primero(0) + _primero(1),
        _carga(0) + _carga(1) + _primero(0) + _primero(1, 2),
        "",
        _carga(0) + _carga(1) + _primero(0) + _primero(1)
        + "(Worker_TP1 pid=9) ERROR [gemv_q4.py:1] [Q4 GEMV] rango 1: SK-60 NO SIRVE "
        "1 lineales: model.layers.3.self_attn.o_proj: forma 2048 x 48\n",
        _carga(0).replace("T <= 16", "T <= 2") + _carga(1) + _primero(0) + _primero(1),
    ],
)
def test_mal(texto):
    ok, fila = ll.revisar_texto(texto, CFG)
    assert not ok and "MAL" in fila


def test_llave_prende_a8_router_y_juntas():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--gemv"])
    assert [x.sufijo for x in llaves_q4.prendidas(a)] == [
        "gemm_juntas", "router_sk", "a8", "gemv"]
    assert llaves_q4.configuracion(a) == "base+gemm_juntas+router_sk+a8+gemv"
    with pytest.raises(SystemExit, match="solo con base"):
        a = ap.parse_args(["dflash", "--gemv"])
        llaves_q4.prender(a, False, pathlib.Path("/d"))
