# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_META_SIN_ESPERA (DECISIONES 52): la fila del panel pide la linea de las dos
placas, y la llave apagada no entra en la huella de compilacion (eso lo cubre
test_huella_27b.py)."""

import pathlib
import sys

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import llave_meta_sin_espera_q4 as ll  # noqa: E402
import llaves_q4  # noqa: E402

_LINEA = ("INFO [short_conv_attn.py:349] [Q4 META SIN ESPERA] dispositivo {}: indices "
          "del paso especulativo por copia fijada, sin sincronizar\n")


def test_las_dos_placas_ok():
    ok, fila = ll.revisar_texto(_LINEA.format(0) + _LINEA.format(1))
    assert ok and fila.startswith("llave meta sin espera ok "), fila


def test_una_placa_o_ninguna_es_mal():
    for texto in (_LINEA.format(1), "sin nada\n"):
        ok, fila = ll.revisar_texto(texto)
        assert not ok and "MAL" in fila, fila


def test_la_llave_va_solo_con_dflash():
    llave = {x.variable: x for x in llaves_q4.LLAVES}["VLLM_Q4_META_SIN_ESPERA"]
    assert llave.modos == ("dflash",)
    assert llave.sufijo == "meta_sin_espera"
