"""panel_q4.principal (DECISIONES fila 34).

- Una herramienta con panel que termina por una excepcion deja ``MAL excepcion
  <Tipo>: <primera linea>`` en el registro y en el estado que lee testspane, cerrado o
  no el panel cuando paso (pasaron dos corridas con el aviso igual al de una buena).
"""

import json
import pathlib
import sys

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
HERR = RAIZ / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(HERR))

import panel_q4  # noqa: E402


@pytest.fixture
def estados(tmp_path, monkeypatch):
    monkeypatch.setattr(panel_q4, "ESTADOS", tmp_path / "estado")
    monkeypatch.setattr(panel_q4, "_PANELES", [])
    return tmp_path / "estado"


def _estado(d: pathlib.Path) -> dict:
    (f,) = d.glob("*.json")
    return json.loads(f.read_text())


@pytest.mark.parametrize("cierra_antes", [True, False])
def test_una_excepcion_deja_fila_mal(tmp_path, estados, cierra_antes):
    registro = tmp_path / "avance.log"

    def main():
        panel = panel_q4.Panel("prueba", registro)
        panel.anotar("ok algo")
        try:
            raise ValueError("se rompio\nsegunda linea")
        finally:
            if cierra_antes:
                panel.cerrar()

    with pytest.raises(ValueError):
        panel_q4.principal(main)
    texto = registro.read_text()
    assert "» MAL excepcion ValueError: se rompio" in texto
    assert "segunda linea" not in texto
    e = _estado(estados)
    assert e["activo"] is False
    assert e["resultados"][-1]["texto"] == "MAL excepcion ValueError: se rompio"


def test_salida_buena_sin_fila_mal_y_systemexit_con_motivo(tmp_path, estados):
    registro = tmp_path / "a.log"

    def bien():
        panel_q4.Panel("bien", registro).cerrar()
        sys.exit(0)

    with pytest.raises(SystemExit):
        panel_q4.principal(bien)
    assert "MAL" not in registro.read_text()

    def corta():
        p = panel_q4.Panel("corta", registro)
        try:
            raise SystemExit("--exigir-limpio: 3 archivos")
        finally:
            p.cerrar()

    with pytest.raises(SystemExit):
        panel_q4.principal(corta)
    texto = registro.read_text()
    assert "MAL excepcion SystemExit: --exigir-limpio: 3 archivos" in texto
    motivo = panel_q4.motivo_excepcion(SystemExit(2))
    assert motivo == "MAL excepcion SystemExit: codigo 2"


def _con_panel() -> list[pathlib.Path]:
    return sorted(f for f in HERR.glob("*.py") if "Panel(" in f.read_text())


def test_toda_herramienta_con_panel_corre_por_principal():
    faltan = [f.name for f in _con_panel()
              if "panel_q4.principal(main)" not in f.read_text()]
    assert not faltan, f"sin panel_q4.principal en __main__: {faltan}"
