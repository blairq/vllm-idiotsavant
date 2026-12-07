# SPDX-License-Identifier: Apache-2.0
"""Las filas ``llave GDN`` (llave_gdn_q4.py) sobre registros armados a mano."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]
                       / "tools/idiotsavant/qwen4_looped"))
import llave_gdn_q4 as lg  # noqa: E402


def _linea(r, n, m, s=0):
    return (f"(Worker_TP{r} pid=7) INFO 12-07 [gdn_sk70_q4.py:90] [SK-70] GDN decode: "
            f"{n} capas sin rellenos, {m} por sk70_gdn_decode1, {s} sin juntar por el "
            f"camino de siempre (buffer de salida de 2048 filas)\n")


@pytest.mark.parametrize("texto, sk70, ok", [
    (_linea(0, 30, 30) + _linea(1, 30, 30), True, True),
    (_linea(0, 30, 0) + _linea(1, 30, 0), False, True),
    (_linea(0, 30, 0) + _linea(1, 30, 0), True, False),
    (_linea(0, 30, 30), True, False),  # falta un rango
    (_linea(0, 30, 30) + _linea(1, 30, 30)
     + "WARNING VLLM_Q4_GDN_SK70=1 pero x va por Triton: y\n", True, False),
    (_linea(0, 29, 29, 1) + _linea(1, 29, 29, 1), True, True),  # --a8: capa 0
    (_linea(0, 28, 28, 2) + _linea(1, 28, 28, 2), True, False),
    (_linea(0, 29, 0, 1) + _linea(1, 29, 0, 1), False, True),
])
def test_revisar_texto(texto, sk70, ok):
    assert lg.revisar_texto(texto, sk70)[0] is ok
