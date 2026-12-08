"""panel_q4.principal y la fila ``vllm`` (DECISIONES filas 33 y 34).

- Una herramienta con panel que termina por una excepcion deja ``MAL excepcion
  <Tipo>: <primera linea>`` en el registro y en el estado que lee testspane, cerrado o
  no el panel cuando paso (pasaron dos corridas con el aviso igual al de una buena).
- Las herramientas miden el ``vllm`` del arbol desde el que se lanzan: ponen su raiz
  primera en ``sys.path`` y anotan la fila ``vllm`` (MAL y corta si es de otro arbol);
  ``servir_q4.sh`` le da al servidor el mismo arbol y escribe de donde lo importo.
"""

import json
import pathlib
import re
import sys

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
HERR = RAIZ / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(HERR))

import llaves_q4  # noqa: E402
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


def test_revisar_vllm(monkeypatch):
    class P:
        filas: list = []

        def anotar(self, m):
            self.filas.append(m)

    p = P()
    llaves_q4.revisar_vllm(p, RAIZ)
    assert p.filas[-1].startswith("vllm         ok ")
    with pytest.raises(SystemExit, match="no del arbol"):
        llaves_q4.revisar_vllm(p, RAIZ / "otro")
    assert p.filas[-1].startswith("vllm         MAL ")


def test_revisar_vllm_servidor(tmp_path):
    class P:
        filas: list = []

        def anotar(self, m):
            self.filas.append(m)

    log = tmp_path / "s.log"
    linea = f"servir_q4: vllm de {RAIZ / 'vllm'} (lanzado desde {RAIZ})"
    log.write_text(linea + "\nINFO x\n")
    llaves_q4.revisar_vllm_servidor(log, P(), RAIZ)
    assert P.filas[-1].startswith("vllm serv    ok ")
    log.write_text(f"servir_q4: vllm de /otro/vllm (lanzado desde {RAIZ})\n")
    with pytest.raises(SystemExit):
        llaves_q4.revisar_vllm_servidor(log, P(), RAIZ)
    log.write_text("INFO sin la linea\n")
    with pytest.raises(SystemExit):
        llaves_q4.revisar_vllm_servidor(log, P(), RAIZ)


# Herramientas que miden en la placa o levantan el modelo (DECISIONES fila 33).
MIDEN = ("tiempos_q4.py", "sk45_tiempo.py", "perfil_q4.py", "pruebas_q4.py",
         "capas_q4.py", "simular_w4a8.py", "verif_exacta_q4.py")


@pytest.mark.parametrize("nombre", MIDEN)
def test_las_que_miden_ponen_su_arbol_y_anotan_vllm(nombre):
    texto = (HERR / nombre).read_text()
    assert "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))" \
        in texto, nombre
    assert re.search(r"revisar_vllm\(", texto), nombre


def test_servir_q4_da_al_servidor_su_arbol():
    guion = (HERR / "servir_q4.sh").read_text()
    assert 'export PYTHONPATH="$R' in guion
    assert "servir_q4: vllm de" in guion
    # perfil_q4 levanta con levantar() de pruebas_q4
    assert "revisar_vllm_servidor(log, s.panel)" in (HERR / "pruebas_q4.py").read_text()
    assert "levantar" in (HERR / "perfil_q4.py").read_text()


def test_las_pruebas_no_publican_donde_mira_testspane(tmp_path):
    """El fixture autouse de conftest aparta el estado de todo Panel de las pruebas."""
    import candado_gpu

    assert tmp_path / "estado_panel" == panel_q4.ESTADOS
    assert candado_gpu.datos() / "t" / "estado" != panel_q4.ESTADOS


def test_latido_tardio_publica_donde_se_armo_el_panel(tmp_path, monkeypatch):
    """Un Panel sin cerrar (test_receta_corta_la_corrida_si_algo_es_mal sale por
    SystemExit) latia despues de que el fixture restauraba ESTADOS y publicaba en
    datos/t/estado: testspane avisaba «receta dejo de publicar»."""
    apartada = panel_q4.ESTADOS
    p = panel_q4.Panel("receta")
    real = tmp_path / "estado_real"
    monkeypatch.setattr(panel_q4, "ESTADOS", real)
    p.dibujar()
    assert not real.exists()
    assert (apartada / f"{p._archivo}.json").exists()


def test_fila_larga_no_se_corta_y_va_un_renglon_por_rango(estados, tmp_path):
    """La fila llave GDN de C2 (07-12) llegaba cortada justo en el dato del rango 1."""
    fila = ("llave GDN q8 ok VLLM_Q4_GDN_SK71_Q8=1: r0: 30 de 30 capas SK-71 con la "
            "entrada int8 de out_proj; r1: 29 de 29 capas SK-71 con la entrada int8 de "
            "out_proj (de 30, a la otra placa le toca 1 de mas)")
    piezas = panel_q4.partir(fila)
    assert len(piezas) == 2 and piezas[1].startswith("r1: 29 de 29")
    assert all(len(x) <= panel_q4.ANCHO_FILA for x in piezas)
    assert "; ".join(piezas) == fila
    assert panel_q4.partir("corta") == ["corta"]
    larga = "x" * 300
    assert "".join(panel_q4.partir(larga)) == larga
    p = panel_q4.Panel("prueba", tmp_path / "avance.log")
    p.anotar(fila)
    p.cerrar()
    texto = (tmp_path / "avance.log").read_text()
    assert "↳ r1: 29 de 29 capas SK-71" in texto
    assert p.resultados == [fila]


def test_para_archivo_acorta_las_etiquetas_largas():
    """La etiqueta de la candidata con dflash, ``+borr_`` y ``+tap_`` pasaba los 255
    bytes en ``servidor_<etiqueta>_<sello>.log`` (OSError 36, corrida A del 08-12).
    Larga: recortada en el medio con un hash de la entera, determinista y distinta
    para otra etiqueta; corta (hasta 226 bytes, lo que entra en 255 con
    ``servidor_`` y el sello): igual, los registros de antes no se mueven."""
    import types

    a = types.SimpleNamespace(modo="dflash", candidata=True, tap_hc="attn_in_next",
                              borrador="/x/datos/t/q4-dflash2-v2-base", modelo=None)
    llaves_q4.aplicar_candidata(a)
    etiqueta = llaves_q4.configuracion(a)
    assert "+borr_q4-dflash2-v2-base+tap_attn_in_next" in etiqueta
    for e in (etiqueta, etiqueta + "+ficha", "x" * 400):
        corto = panel_q4.para_archivo(e)
        nombre = f"servidor_{corto}_20261208-062230.log"
        assert len(nombre.encode()) <= 255 and len(corto.encode()) <= 226
        assert panel_q4.para_archivo(e) == corto
        assert corto[:20] == e[:20] and corto[-20:] == e[-20:]
    assert panel_q4.para_archivo(etiqueta) != panel_q4.para_archivo(etiqueta + "+ficha")
    for e in ("base", "dflash+hc_sk+tap_attn_in_next", "y" * 200):
        assert panel_q4.para_archivo(e) == e
    # la de la candidata sin --borrador entraba hasta el 08-12; con las tres llaves de
    # DECISIONES 55 ya no entra: se acorta como las otras
    sin = types.SimpleNamespace(modo="dflash", candidata=True, tap_hc="attn_in_next",
                                borrador=None, modelo=None)
    llaves_q4.aplicar_candidata(sin)
    sin_borr = llaves_q4.configuracion(sin)
    assert len(sin_borr.encode()) > 226
    corto = panel_q4.para_archivo(sin_borr)
    assert len(corto.encode()) <= 226 and corto[-20:] == sin_borr[-20:]
    assert panel_q4.MAX_ETIQUETA == 226


def test_estado_con_etiqueta_larga(tmp_path, estados):
    """Una etiqueta con muchas llaves (la corrida dflash del 08-12 con 22 llaves) daba
    ENAMETOOLONG al publicar el estado y la corrida terminaba sin aviso en testspane:
    el archivo se recorta con para_archivo y el JSON guarda el id entero."""
    modo = "dflash+" + "+".join(f"llave_larga_{i}" for i in range(30))
    p = panel_q4.Panel(modo, tmp_path / "avance.log")
    p.anotar("ok algo")
    p.cerrar()
    (f,) = estados.glob("*.json")
    assert len(f.name.encode()) <= 255 and len(("." + f.stem + ".tmp").encode()) <= 255
    assert json.loads(f.read_text())["id"].startswith(modo)
