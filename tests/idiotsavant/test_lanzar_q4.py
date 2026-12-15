"""lanzar_q4.py (toda prueba y todo proceso largo por el panel) en CPU, sin correr nada:
el resumen y las fallas de pytest, el veredicto en placa y en CPU, las tandas y las
herramientas que existen, la guarda de ``--fondo``, el alias ``kernel_q4.py`` y que
las filas que una prueba imprime pegadas a los puntos de pytest lleguen al panel.
Corre por el panel: ``lanzar_q4.py pruebas --tanda lanzador --cpu --fondo``.
"""

import pathlib
import sys

import pytest

AQUI = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4"
sys.path.insert(0, str(AQUI))

import lanzar_q4 as lz  # noqa: E402

SALIDA_PYTEST = """\
..fila sk91 ids fuera de rango T=2048: 3334 salteados
.F.
=========================== short test summary info ============================
FAILED tests/idiotsavant/test_sk91.py::test_ids_fuera_de_rango_se_saltean[17] - As...
ERROR tests/idiotsavant/test_sk91.py::test_en_grafo - RuntimeError
1 failed, 36 passed, 1 skipped, 1 error in 8.1s
"""


def test_resumen_y_fallas():
    assert lz.resumen(SALIDA_PYTEST) == {"passed": 36, "failed": 1, "skipped": 1,
                                         "error": 1}
    assert lz.fallas(SALIDA_PYTEST) == [
        "test_sk91.py::test_ids_fuera_de_rango_se_saltean[17]",
        "test_sk91.py::test_en_grafo"]
    assert lz.fallas("3 passed in 1s") == []
    assert lz.fallas("ERROR 12-07 21:24:43 [repo_utils.py:119] Error parsing\n"
                     "1 passed in 1s") == []


def test_veredicto_en_placa_y_en_cpu():
    bien, fila = lz.veredicto("test_sk91.py", lz.resumen(SALIDA_PYTEST), 1)
    assert not bien and fila.startswith("pytest test_sk91.py MAL 36 passed, 1 failed")
    bien, fila = lz.veredicto("x.py", lz.resumen("11 passed in 2s"), 0)
    assert bien and fila.startswith("pytest x.py ok  11 passed")
    solo_saltadas = lz.resumen("4 skipped in 1s")
    assert not lz.veredicto("x.py", solo_saltadas, 0)[0]            # placa: nada paso
    assert lz.veredicto("x.py", solo_saltadas, 0, cpu=True)[0]      # cpu: pide placa
    assert lz.veredicto("x", lz.resumen("3 passed"), 124)[1].endswith("(paso el tope)")


def test_tandas_y_herramientas_existen():
    for tanda, archivos in lz.TANDAS.items():
        assert archivos, tanda
        for a in archivos:
            if a.startswith(lz.MODELO) and not lz.REPO_MODELO.is_dir():
                continue  # el repo del modelo no está en esta máquina
            assert lz.ruta_prueba(a).is_file(), (tanda, a)
    for nombre, h in lz.HERRAMIENTAS.items():
        if h.script.startswith(lz.MODELO) and not lz.REPO_MODELO.is_dir():
            continue
        assert lz.ruta_script(h.script).is_file(), nombre
    assert lz.archivos(["test_sk91.py"], ["determinismo"])[1].name == \
        "test_determinismo_q4_cpu.py"
    with pytest.raises(SystemExit, match="no existe"):
        lz.archivos(["no_existe.py"], [])
    with pytest.raises(SystemExit, match="tanda"):
        lz.archivos([], ["no_hay"])


def test_sin_fondo_no_corre(monkeypatch):
    monkeypatch.delenv(lz.FONDO, raising=False)
    with pytest.raises(SystemExit, match="--fondo"):
        lz.main(["pruebas", "test_sk91.py", "--cpu"])
    with pytest.raises(SystemExit, match="--fondo"):
        lz.main(["herramienta", "ptx_sin_fp", "--", "x.cu"])
    with pytest.raises(SystemExit, match="HERRAMIENTAS"):
        lz.main(["herramienta", "bash", "--fondo", "--", "-c", "ls"])
    with pytest.raises(SystemExit, match="solo de herramienta"):
        lz.main(["pruebas", "test_sk91.py", "--fondo", "--", "x"])


def test_alias_kernel_q4(monkeypatch):
    import kernel_q4

    monkeypatch.delenv(lz.FONDO, raising=False)
    monkeypatch.setattr(sys, "argv", ["kernel_q4.py", "test_sk91.py"])
    with pytest.raises(SystemExit, match="--fondo"):
        kernel_q4.main()
    monkeypatch.setattr(sys, "argv", ["kernel_q4.py", "no_existe.py", "--fondo"])
    with pytest.raises(SystemExit, match="no existe"):
        kernel_q4.main()


def test_filas_pegadas_a_los_puntos_llegan_al_panel(tmp_path, monkeypatch):
    from panel_q4 import Panel, correr_paso

    panel = Panel("prueba", tmp_path / "avance.log")
    log = tmp_path / "salida.log"
    log.write_text("")
    codigo = ("print('..fila uno 1'); print('nada'); print('fila dos 2'); "
              "print('r0: 81 lecturas, 1 fila por SK-55')")
    correr_paso(panel, "paso", [sys.executable, "-c", codigo], log, 30,
                filas=lz.FILAS)
    panel.cerrar()
    assert [r for r in panel.resultados if r.startswith("fila")] == ["fila uno 1",
                                                                    "fila dos 2"]


def test_el_tope_va_en_el_hijo_no_en_el_que_espera(monkeypatch):
    monkeypatch.delenv("Q4_SIN_SCOPE", raising=False)
    monkeypatch.setattr(lz.shutil, "which", lambda _: "/usr/bin/systemd-run")
    cmd = lz.con_tope(["python", "-m", "pytest"], "12G", "pytest-test_x")
    assert cmd[:4] == ["systemd-run", "--user", "--scope", "--quiet"]
    assert "MemoryMax=12G" in cmd and cmd[-3:] == ["python", "-m", "pytest"]
    monkeypatch.setenv("Q4_SIN_SCOPE", "1")
    assert lz.con_tope(["x"], "12G", "y") == ["x"]
    import argparse

    monkeypatch.setenv("Q4_MEMORIA", "16G")
    monkeypatch.setattr(lz, "al_fondo", lambda _: None)
    lz._desprender(argparse.Namespace(fondo=True, memoria="12G"),
                   pathlib.Path("x.log"), placa=False)
    assert "Q4_MEMORIA" not in lz.os.environ        # el que espera, sin tope


def test_cpu_con_el_engine_de_prueba_en_reposo_no_espera(tmp_path, monkeypatch):
    """``--cpu`` no espera a la guardia del engine de prueba en reposo; si espera
    mientras un modo de ``vivo_engine`` mide, y siempre a cualquier otro dueno."""
    import os

    import vivo_engine

    monkeypatch.setattr(vivo_engine, "MIDIENDO", tmp_path / "midiendo.json")
    guardia = "vivo_engine guardia qwen4-35b-borradorvivo (engine de prueba arriba)"
    assert lz._cpu_puede(None)[0]
    puede, por_que = lz._cpu_puede(guardia)
    assert puede and "en reposo" in por_que
    vivo_engine.MIDIENDO.write_text(f'{{"modo": "carga", "pid": {os.getpid()}, '
                                    '"desde": "13:00:00"}')
    puede, por_que = lz._cpu_puede(guardia)
    assert not puede and "midiendo (carga" in por_que
    # una marca de un proceso que ya no existe no frena nada
    vivo_engine.MIDIENDO.write_text('{"modo": "carga", "pid": 999999999}')
    assert lz._cpu_puede(guardia)[0]
    assert not lz._cpu_puede("pruebas_q4 dflash+... pid 1")[0]
    # la marca se pone y se saca alrededor de la medicion
    p = type("P", (), {"anotar": lambda self, x: None})()
    with vivo_engine.Midiendo("carga", p):
        assert vivo_engine.midiendo_ahora()["modo"] == "carga"
    assert vivo_engine.midiendo_ahora() is None
