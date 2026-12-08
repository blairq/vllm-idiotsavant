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


def _carga71(r, n=30, t=8, s=0):
    return (f"(Worker_TP{r} pid=7) INFO [gdn_sk70_q4.py:200] [SK-71] GDN: {n} capas "
            f"por sk71_gdn_verif con {t} filas por pedido, {s} sin juntar por el "
            f"camino de siempre\n")


def _paso71(r, t=8):
    return f"(Worker_TP{r} pid=7) INFO [SK-71] paso de 1 pedidos con T={t} filas (x)\n"


@pytest.mark.parametrize("texto, ok", [
    (_carga71(0) + _carga71(1) + _paso71(0) + _paso71(1), True),
    (_carga71(0) + _carga71(1) + _paso71(0), False),  # el rango 1 nunca paso
    (_carga71(0) + _carga71(1) + _paso71(0, 1) + _paso71(1, 1), False),  # otra T
    (_carga71(0, 29, s=1) + _carga71(1, 29, s=1) + _paso71(0) + _paso71(1), True),
    (_carga71(0) + _carga71(1) + _paso71(0) + _paso71(1)
     + "RuntimeError: VLLM_Q4_GDN_SK71=1 pero x: y\n", False),
    (_carga71(0, t=1) + _carga71(1, t=1) + _paso71(0, 1) + _paso71(1, 1), True),
])
def test_revisar_texto_sk71(texto, ok):
    assert lg.revisar_texto_sk71(texto)[0] is ok


def _q8(n0=30, q0=30, n1=29, q1=29):
    return "".join(
        f"(Worker_TP{r} pid=1) INFO [gdn_sk70_q4.py:229] [SK-71] GDN: {n} capas por "
        f"sk71_gdn_verif con 1 filas por pedido, {30 - n} sin juntar, {q} con la "
        "entrada int8 de out_proj\n"
        for r, n, q in ((0, n0, q0), (1, n1, q1)))


def test_fila_de_la_rotacion_fundida():
    ok, fila = lg.revisar_texto_sk71_q8(_q8())
    assert ok and fila.startswith("llave GDN q8 ok ")
    assert "r1: 29 de 29 capas SK-71" in fila
    assert not lg.revisar_texto_sk71_q8(_q8(q1=0))[0]
    assert not lg.revisar_texto_sk71_q8(_q8().splitlines()[0])[0]
    errores = _q8() + "VLLM_Q4_GDN_SK71=1 pero capa 3: forma\n"
    assert not lg.revisar_texto_sk71_q8(errores)[0]


# Renglones reales del servidor de C2 (07-12, sello 20261207-213102): los prefijos de
# los dos rangos juntos y la carga de SK-71 de TP1 sin prefijo en el renglon siguiente.
C2_REAL = """\
(Worker_TP0 pid=1477260) (Worker_TP1 pid=1477261) INFO 12-07 21:32:28 [gdn_sk70_q4.py:225] [SK-70] GDN decode: 30 capas sin rellenos, 0 por sk70_gdn_decode1, 0 sin juntar por el camino de siempre (buffer de salida de 2048 filas)
INFO 12-07 21:32:28 [gdn_sk70_q4.py:229] [SK-71] GDN: 29 capas por sk71_gdn_verif con 1 filas por pedido, 1 sin juntar por el camino de siempre, 29 con la entrada int8 de out_proj
(Worker_TP0 pid=1477260) INFO 12-07 21:32:28 [gdn_sk70_q4.py:229] [SK-71] GDN: 30 capas por sk71_gdn_verif con 1 filas por pedido, 0 sin juntar por el camino de siempre, 30 con la entrada int8 de out_proj
Capturing CUDA graphs (PIECEWISE):  50%|#####     | 1/2 [00:00<00:00,  1.18it/s](Worker_TP0 pid=1477260) INFO 12-07 21:33:04 [gdn_sk70_q4.py:357] [SK-71] paso de 1 pedidos con T=1 filas (decode)
(Worker_TP1 pid=1477261) INFO 12-07 21:33:04 [gdn_sk70_q4.py:357] [SK-71] paso de 1 pedidos con T=1 filas (decode)
"""  # noqa: E501


def test_c2_real_prefijos_cruzados(tmp_path):
    texto = lg.con_rangos(C2_REAL)
    ok, fila = lg.revisar_texto_sk71(texto)
    assert ok, fila
    assert "r1: 29 por sk71 con 1 filas, 1 sin juntar" in fila
    ok, fila = lg.revisar_texto_sk71_q8(texto)
    assert ok and "r1: 29 de 29" in fila and "r0: 30 de 30" in fila, fila
    # sin la correccion faltaba el rango 1 (la fila MAL de C2)
    assert not lg.revisar_texto_sk71(C2_REAL)[0]
    log = tmp_path / "servidor.log"
    log.write_text(C2_REAL)

    class Panel:
        filas: list = []

        def anotar(self, f):
            self.filas.append(f)

    p = Panel()
    lg.revisar_gdn_sk71(log, p)
    lg.revisar_gdn_sk71_q8(log, p)
    assert all(" ok " in f for f in p.filas), p.filas
