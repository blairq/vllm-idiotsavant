# SPDX-License-Identifier: Apache-2.0
"""Las cuentas y lecturas de pruebas_q4.py, en CPU y con entradas armadas a mano.

Que garantiza
-------------
* ``especulacion``: tokens por paso y aceptacion por posicion entre dos lecturas de
  /metrics; None sin borradores (modo base).
* ``ms_paso`` = 1000 * tokens_por_paso / tg, y ``medido`` lo arma por pedido con su
  propia lectura de /metrics (1 token por paso sin especular).
* ``huella``: sale igual para los mismos 300 primeros ids y distinto si cambia uno.
* ``ultimo_error`` saltea los reintentos del tokenizer y prefiere Worker/EngineCore.
* ``revisar_hc_sk``: sin MTP un rechazo es MAL; con mtpN hasta 3 por rango (la cabeza
  MTP) es ok con aviso, y 4 en un rango es MAL; sin la linea de SK-40bbf, MAL.
"""

import pathlib
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)
import pruebas_q4 as pq  # noqa: E402

D = "vllm:spec_decode_num_drafts"
A = "vllm:spec_decode_num_accepted_tokens"
P = "vllm:spec_decode_num_accepted_tokens_per_pos"


class PanelFalso:
    def __init__(self):
        self.filas = []

    def anotar(self, texto):
        self.filas.append(texto)


def test_especulacion():
    antes = {D: [10.0], A: [12.0], P: [8.0, 4.0]}
    despues = {D: [110.0], A: [162.0], P: [88.0, 74.0]}
    tpp, acep = pq.especulacion(antes, despues)
    assert tpp == pytest.approx(2.5)
    assert acep == pytest.approx([0.8, 0.7])
    assert pq.especulacion({}, {}) is None
    assert pq.especulacion(antes, antes) is None


def test_ms_paso():
    assert pq.ms_paso(1.0, 142.0) == pytest.approx(7.0423, rel=1e-4)
    assert pq.ms_paso(2.5, 250.0) == pytest.approx(10.0)
    assert pq.ms_paso(1.0, None) is None


def test_huella():
    ids = list(range(1000))
    assert pq.huella(ids) == pq.huella(ids[:300] + [7] * 50)
    assert pq.huella(ids) != pq.huella([1] + ids[1:])
    assert len(pq.huella(ids)) == 10


class ServidorFalso:
    def __init__(self, lecturas, tg):
        self.lecturas = list(lecturas)
        self.tg = tg

    def metricas(self):
        return self.lecturas.pop(0)

    def generar(self, nombre, ids, max_tokens, limite):
        return {"tg": self.tg, "ids": [1, 2, 3], "pp": 1.0}


def test_medido_base_y_mtp():
    r = pq.medido(ServidorFalso([{}, {}], 140.0), "x", [1], 10, 0.0)
    assert r["tpp"] == 1.0 and r["acep"] == []
    assert r["ms_paso"] == pytest.approx(1000 / 140)
    lecturas = [
        {D: [0.0], A: [0.0], P: [0.0, 0.0]},
        {D: [100.0], A: [150.0], P: [90.0, 60.0]},
    ]
    r = pq.medido(ServidorFalso(lecturas, 200.0), "x", [1], 10, 0.0)
    assert r["tpp"] == pytest.approx(2.5) and r["acep"] == pytest.approx([0.9, 0.6])
    assert r["ms_paso"] == pytest.approx(12.5)
    assert "tok/paso 2.50 (acep 0.90,0.60)  ms/paso 12.50" in pq.texto_paso(r)


def test_ultimo_error(tmp_path):
    log = tmp_path / "s.log"
    log.write_text(
        "(APIServer pid=1) ERROR x [repo_utils.py:119] Error parsing config for "
        "/d/q4-tok-oficial: Unrecognized model in /d/q4-tok-oficial.\n"
        "(Worker_TP1 pid=3) ERROR RuntimeError: CUDA error: out of memory\n"
        "(APIServer pid=1) ERROR RuntimeError: Engine core initialization failed\n"
        "ERROR x Error parsing config for /d/q4-tok-oficial: retrying 1 of 2\n"
        "INFO fin\n"
    )
    assert "CUDA error: out of memory" in pq.ultimo_error(log)
    log.write_text(
        "(APIServer pid=1) ERROR RuntimeError: algo\n"
        "ERROR Unrecognized model in /d/q4-tok-oficial\n"
    )
    assert pq.ultimo_error(log).endswith("RuntimeError: algo")
    log.write_text("ERROR Error parsing config for /d/q4-tok-oficial\nINFO ultima\n")
    assert pq.ultimo_error(log) == "INFO ultima"


OK = "(Worker_TP0 pid=1) INFO [hc_q4.py:168] [PLAN 4.1] HC por SK-40bbf + SK-41bf\n"


def _rechazos(tp: int, n: int) -> str:
    return (
        f"(Worker_TP{tp} pid=2) WARNING [hc_q4.py:171] [PLAN 4.1] "
        "VLLM_Q4_HC_SK=1 pero GatedResidual no tiene la forma de los kernels: "
        "camino del fork\n"
    ) * n


@pytest.mark.parametrize(
    "modo, texto, ok",
    [
        ("base", OK, True),
        ("base", OK + _rechazos(0, 1), False),
        ("dflash", OK + _rechazos(1, 1), False),
        ("mtp2", OK, True),
        ("mtp2", OK + _rechazos(0, 3) + _rechazos(1, 3), True),
        ("mtp2", OK + _rechazos(0, 4), False),
        ("mtp2", _rechazos(0, 0), False),
    ],
)
def test_revisar_hc_sk(tmp_path, modo, texto, ok):
    log = tmp_path / "s.log"
    log.write_text(texto)
    panel = PanelFalso()
    if ok:
        pq.revisar_hc_sk(log, panel, modo)
        assert panel.filas[-1].startswith("llave HC     ok ")
        assert ("aviso" in panel.filas[-1]) == ("pero" in texto)
    else:
        with pytest.raises(SystemExit):
            pq.revisar_hc_sk(log, panel, modo)
        assert "MAL" in panel.filas[-1]


def _datos_falsos(tmp_path):
    origen = tmp_path / "q4-dflash2"
    origen.mkdir()
    (origen / "config.json").write_text('{"dflash_config": {"block_size": 8}}')
    (origen / "model.safetensors").write_bytes(b"pesos")
    (origen / "README.md").write_text("leeme")
    (tmp_path / "t").mkdir()
    return tmp_path, origen


def test_borrador_con_tap(tmp_path):
    import json

    datos, origen = _datos_falsos(tmp_path)
    d = pq.borrador_con_tap(datos, "entrada")
    assert d == datos / "t" / "q4-dflash2-entrada"
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["dflash_config"] == {"block_size": 8, "tap_hc": "entrada"}
    assert pq.tap_del_config(SimpleNamespace(**cfg)) == "entrada"
    for x in ("model.safetensors", "README.md"):
        assert (d / x).is_symlink() and (d / x).resolve() == (origen / x).resolve()
    assert json.loads((origen / "config.json").read_text()) == {
        "dflash_config": {"block_size": 8}
    }
    # Sin cambios no se rehace; con el config de origen cambiado, si.
    antes = (d / "config.json").stat().st_mtime_ns
    assert pq.borrador_con_tap(datos, "entrada") == d
    assert (d / "config.json").stat().st_mtime_ns == antes
    (origen / "config.json").write_text('{"dflash_config": {"block_size": 16}}')
    pq.borrador_con_tap(datos, "entrada")
    assert json.loads((d / "config.json").read_text())["dflash_config"] == {
        "block_size": 16,
        "tap_hc": "entrada",
    }
    with pytest.raises(SystemExit):
        pq.borrador_con_tap(datos, "nada")


TAP = "(Worker_TP{r} pid=9) INFO 12-06 17:30:00 [model.py:463] [PN179] tap_hc={t}\n"
RUTA = "(EngineCore pid=8) INFO speculative_config=SpeculativeConfig(model='{b}')\n"


@pytest.mark.parametrize(
    "rangos, ruta, ok",
    [
        ({"0": "entrada", "1": "entrada"}, True, True),
        ({"0": "entrada"}, True, False),
        ({"0": "entrada", "1": "media"}, True, False),
        ({"0": "entrada", "1": "entrada"}, False, False),
    ],
)
def test_revisar_tap_hc(tmp_path, rangos, ruta, ok):
    borrador = tmp_path / "t" / "q4-dflash2-entrada"
    texto = "".join(TAP.format(r=r, t=t) for r, t in rangos.items())
    texto += RUTA.format(b=borrador if ruta else tmp_path / "q4-dflash2")
    log = tmp_path / "s.log"
    log.write_text(texto)
    panel = PanelFalso()
    if ok:
        pq.revisar_tap_hc(log, panel, "entrada", borrador)
        assert panel.filas[-1].startswith("llave tap    ok ")
    else:
        with pytest.raises(SystemExit):
            pq.revisar_tap_hc(log, panel, "entrada", borrador)
        assert "MAL" in panel.filas[-1]
