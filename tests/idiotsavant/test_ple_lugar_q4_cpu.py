# SPDX-License-Identifier: Apache-2.0
"""Donde vive la tabla PLE int4g32m (DECISIONES 59, vllm/idiotsavant/ple_lugar_q4.py),
en CPU.

Que garantiza:

* ``lugar``: apagadas las llaves, lo de antes (``ple_en_ram`` -> RAM fijada, si no la
  placa); ``VLLM_Q4_PLE_VRAM`` -> placa aunque diga ``ple_en_ram``; ``_DISCO`` ->
  disco; las dos juntas, o cualquiera sin la tabla int4g32m, es error.
* ``TablaEnDisco``: los trozos del checkpoint (en cualquier orden, cortados por el
  borde del rango) dejan en el archivo plano exactamente las filas [inicio, fin) del
  rango; una fila sin escribir o repetida es error y no queda archivo; con la huella
  igual se usa la cache y se compara cada trozo (un byte cambiado es error); la cache
  no va dentro del checkpoint ni de una carpeta q4-*; el mapa da las mismas filas,
  mide lo residente y lo suelta.
* ``revisar_kv``: fila con los tokens que quedan; error claro debajo de
  max_model_len x max_num_seqs.
* Las filas del panel (``llave_ple_lugar_q4``) y la RAM minima de ``llaves_q4``.

La carga de punta a punta con el modelo chico (mismo forward con la tabla en disco que
en memoria) esta en test_ple_int4_q4.py; los bits de SK-90 leyendo el archivo mapeado,
en test_sk90_gpu.py.
"""

import json
import os
import pathlib
import sys

import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))

from vllm.idiotsavant import ple_lugar_q4 as L  # noqa: E402

BF = 72


def _modelo(tmp_path: pathlib.Path) -> pathlib.Path:
    m = tmp_path / "modelo"
    m.mkdir()
    (m / "config.json").write_text("{}")
    return m


def _filas(n: int, semilla: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(semilla)
    return torch.randint(0, 256, (n, BF), generator=g, dtype=torch.uint8)


def _trozos(total: torch.Tensor, tam: int):
    return [(a, total[a:a + tam]) for a in range(0, total.shape[0], tam)]


@pytest.mark.parametrize("en_ram, vram, disco, esperado", [
    (True, False, False, "ram"), (False, False, False, "placa"),
    (True, True, False, "placa"), (True, False, True, "disco"),
    (False, False, True, "disco")])
def test_lugar(en_ram, vram, disco, esperado):
    assert L.lugar(en_ram, vram, disco) == esperado


def test_lugar_con_las_dos_llaves_es_error():
    with pytest.raises(ValueError, match="un solo lugar"):
        L.lugar(True, True, True)


def test_apagadas_el_metodo_es_el_de_antes():
    from vllm.idiotsavant.ple_int4g32m import Qwen4ExpPLEInt4g32mMethod as M

    assert (M(True).lugar, M(True).en_ram) == ("ram", True)
    assert (M(False).lugar, M(False).en_ram) == ("placa", False)
    with pytest.raises(ValueError, match="lugar"):
        M(False, "nube")


@pytest.mark.parametrize("var", ["VLLM_Q4_PLE_VRAM", "VLLM_Q4_PLE_DISCO"])
def test_sin_la_tabla_int4_las_llaves_son_error(monkeypatch, var):
    from vllm.models.qwen4_exp.nvidia.ple_layer import (
        _get_ple_embedding_quant_method,
    )

    monkeypatch.setenv(var, "1")
    with pytest.raises(ValueError, match="van con VLLM_Q4_PLE_INT4=1"):
        _get_ple_embedding_quant_method(None, "x", True, True, "")


def test_con_la_tabla_int4_cada_llave_su_lugar(monkeypatch):
    from vllm.models.qwen4_exp.nvidia.ple_layer import (
        _get_ple_embedding_quant_method,
    )

    monkeypatch.setenv("VLLM_Q4_PLE_INT4", "1")
    assert _get_ple_embedding_quant_method(None, "x", False, True,
                                           "int4g32m").lugar == "ram"
    monkeypatch.setenv("VLLM_Q4_PLE_VRAM", "1")
    assert _get_ple_embedding_quant_method(None, "x", False, True,
                                           "int4g32m").lugar == "placa"
    monkeypatch.setenv("VLLM_Q4_PLE_VRAM", "0")
    monkeypatch.setenv("VLLM_Q4_PLE_DISCO", "1")
    assert _get_ple_embedding_quant_method(None, "x", False, True,
                                           "int4g32m").lugar == "disco"


@pytest.mark.parametrize("inicio, fin", [(0, 37), (37, 100)])
def test_tabla_en_disco_escribe_solo_su_rango(tmp_path, inicio, fin):
    total = _filas(100)
    t = L.TablaEnDisco(_modelo(tmp_path), inicio, fin, BF, carpeta=tmp_path / "c")
    assert not t.valida
    trozos = _trozos(total, 16)
    vistas = sum(t.trozo(a, f) for a, f in reversed(trozos))
    assert vistas == fin - inicio
    t.terminar()
    assert t.valida and t.ruta.read_bytes() == total[inicio:fin].numpy().tobytes()
    meta = json.loads(t.ruta_meta.read_text())
    assert (meta["inicio"], meta["fin"], meta["bytes_fila"]) == (inicio, fin, BF)
    assert not list(t.carpeta.glob("*.parte*"))
    tabla = t.mapear(cada=0)
    assert tabla.shape == (fin - inicio, BF) and tabla.data_ptr() % 8 == 0
    assert torch.equal(tabla, total[inicio:fin])
    assert t.residente() > 0
    t.soltar()
    assert t.residente() <= t.bytes and t.soltadas == 1
    assert torch.equal(tabla, total[inicio:fin])


def test_tabla_en_disco_usa_la_cache_y_la_compara(tmp_path):
    total = _filas(100, 1)
    modelo, c = _modelo(tmp_path), tmp_path / "c"
    t = L.TablaEnDisco(modelo, 20, 90, BF, carpeta=c)
    for a, f in _trozos(total, 30):
        t.trozo(a, f)
    t.terminar()
    antes = t.ruta.stat().st_mtime_ns
    otra = L.TablaEnDisco(modelo, 20, 90, BF, carpeta=c)
    assert otra.valida
    for a, f in _trozos(total, 30):
        otra.trozo(a, f)
    otra.terminar()
    assert otra.ruta.stat().st_mtime_ns == antes
    cambiada = total.clone()
    cambiada[30, 5] ^= 1
    tercera = L.TablaEnDisco(modelo, 20, 90, BF, carpeta=c)
    with pytest.raises(ValueError, match="no coincide con el checkpoint en la fila 30"):
        for a, f in _trozos(cambiada, 30):
            tercera.trozo(a, f)
    (modelo / "config.json").write_text('{"otro": 1}')
    assert not L.TablaEnDisco(modelo, 20, 90, BF, carpeta=c).valida


def test_tabla_en_disco_filas_que_faltan_o_se_repiten(tmp_path):
    total = _filas(64, 2)
    modelo = _modelo(tmp_path)
    t = L.TablaEnDisco(modelo, 0, 64, BF, carpeta=tmp_path / "c")
    for a, f in _trozos(total, 16)[:-1]:
        t.trozo(a, f)
    with pytest.raises(ValueError, match="48 de 64 filas"):
        t.terminar()
    assert not t.ruta.exists() and not list(t.carpeta.glob("*.parte*"))
    t = L.TablaEnDisco(modelo, 0, 64, BF, carpeta=tmp_path / "c")
    for a, f in _trozos(total, 16) + [(16, total[16:32])]:
        t.trozo(a, f)
    with pytest.raises(ValueError, match="sin escribir o repetidas"):
        t.terminar()
    with pytest.raises(ValueError, match="sin escribir o sin validar"):
        t.mapear(cada=0)


def test_tabla_en_disco_rechaza_un_trozo_que_no_es_u8_de_72(tmp_path):
    t = L.TablaEnDisco(_modelo(tmp_path), 0, 8, BF, carpeta=tmp_path / "c")
    with pytest.raises(ValueError, match="no u8"):
        t.trozo(0, torch.zeros(8, 64, dtype=torch.uint8))


def test_la_cache_no_va_en_el_checkpoint(tmp_path, monkeypatch):
    datos = tmp_path / "datos"
    modelo = datos / "q4-w4r368-ple4"
    modelo.mkdir(parents=True)
    monkeypatch.delenv("Q4_PLE_DISCO_DIR", raising=False)
    assert L.carpeta_cache(modelo) == (datos / "t" / "ple_disco").resolve()
    for mala in (modelo / "cache", datos / "q4-otro"):
        monkeypatch.setenv("Q4_PLE_DISCO_DIR", str(mala))
        with pytest.raises(ValueError, match="no puede ir dentro"):
            L.carpeta_cache(modelo)


def test_huella_cambia_con_el_checkpoint(tmp_path):
    m = _modelo(tmp_path)
    h = L.huella(m)
    (m / "a.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    assert L.huella(m) != h


def test_revisar_kv():
    L.revisar_kv(400_000, 131_072, 1)
    with pytest.raises(ValueError, match=r"quedan 100,000 tokens de KV y hacen falta "
                       r"131,072 \(max_model_len 131,072 x max_num_seqs 1\)"):
        L.revisar_kv(100_000, 131_072, 1)
    with pytest.raises(ValueError, match="hacen falta 262,144"):
        L.revisar_kv(200_000, 131_072, 2)


def _registro(lugar: str, kv: str | None = None, disco: bool = False) -> str:
    filas = []
    for r in range(2):
        filas.append(f"(Worker_TP{r} pid=1) INFO [ple_int4g32m.py:1] [PLE int4g32m] "
                     f"tabla de este rango: 80001792 filas de 72 B ({lugar})")
        if disco:
            filas.append(f"(Worker_TP{r} pid=1) INFO [ple_lugar_q4.py:1] [PLE disco] "
                         f"tabla de este rango en disco: /d/t/ple_disco/x{r}.bin, "
                         "80001792 filas de 72 B (5.36 GiB), mapeada")
            filas.append(f"(Worker_TP{r} pid=1) INFO [ple_lugar_q4.py:1] [PLE disco] "
                         "residente 300 MiB (max 900, tope 1024), soltada 0 veces")
    if kv:
        filas.append(f"(EngineCore pid=2) INFO [ple_lugar_q4.py:1] [PLE VRAM] tabla "
                     f"PLE en la placa: quedan {kv} tokens de KV, minimo 131,072 "
                     "(max_model_len 131,072 x max_num_seqs 1)")
    return "\n".join(filas)


def test_filas_del_panel():
    import llave_ple_lugar_q4 as F

    ok, fila = F.revisar_vram_texto(_registro("placa", "401,234"))
    assert ok and fila.startswith("llave PLE VRAM ok ") and "401,234 tokens" in fila
    assert "[5.36, 5.36] GiB" in fila
    assert not F.revisar_vram_texto(_registro("RAM fijada", "401,234"))[0]
    assert not F.revisar_vram_texto(_registro("placa"))[0]
    ok, fila = F.revisar_disco_texto(_registro("disco", disco=True))
    assert ok and "NO valen" in fila and "r0 300 MiB (max 900, tope 1024" in fila
    assert not F.revisar_disco_texto(_registro("disco"))[0]
    assert not F.revisar_disco_texto(_registro("RAM fijada", disco=True))[0]


def test_ram_minima_sin_la_tabla_fijada():
    import llaves_q4

    assert llaves_q4.ram_minima({})[0] == llaves_q4.RAM_MINIMA_GIB
    for var in ("VLLM_Q4_PLE_VRAM", "VLLM_Q4_PLE_DISCO"):
        assert llaves_q4.ram_minima({var: "1"})[0] == llaves_q4.RAM_MINIMA_SIN_TABLA_GIB
    assert llaves_q4.ram_minima({"VLLM_Q4_PLE_DISCO": "0"})[0] == 20.0


def test_llaves_piden_la_tabla_int4_y_se_excluyen():
    import argparse

    import llaves_q4

    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--ple-disco"])
    assert {ll.sufijo for ll in llaves_q4.prendidas(a)} == {"ple_disco", "ple_int4"}
    assert "ple_disco" not in llaves_q4.CANDIDATA["llaves"]
    assert "ple_vram" not in llaves_q4.CANDIDATA["llaves"]
    with pytest.raises(SystemExit, match="no va con"):
        llaves_q4.validar(ap.parse_args(["base", "--ple-disco", "--ple-vram"]), False)


def test_hilo_suelta_pasado_el_tope(tmp_path):
    total = _filas(4096, 3)
    t = L.TablaEnDisco(_modelo(tmp_path), 0, 4096, BF, carpeta=tmp_path / "c")
    t.trozo(0, total)
    t.terminar()
    tabla = t.mapear(tope=0, cada=0.05)
    try:
        assert torch.equal(tabla, total)
        for _ in range(100):
            if t.soltadas:
                break
            os.sched_yield()
            t._parar.wait(0.05)
        assert t.soltadas >= 1 and t.residente_max > 0
    finally:
        t.parar()


def test_soltar_carga_da_los_mismos_pesos_y_cuenta_los_archivos(tmp_path,
                                                               monkeypatch):
    """VLLM_Q4_SOLTAR_CARGA: el iterador de safetensors entrega los mismos tensores
    y suelta cada archivo al cerrarlo; apagada no llama a carga_q4."""
    from safetensors.torch import save_file

    from vllm.idiotsavant import carga_q4
    from vllm.model_executor.model_loader.weight_utils import (
        safetensors_weights_iterator,
    )

    archivos = []
    for i in range(3):
        f = tmp_path / f"m-{i}.safetensors"
        save_file({f"w{i}": _filas(64, i), f"v{i}": torch.arange(10.0 * (i + 1))}, f)
        archivos.append(str(f))

    def leer():
        return {n: t.clone() for n, t in safetensors_weights_iterator(archivos,
                                                                      False)}

    llamadas = []
    monkeypatch.setattr(carga_q4, "soltar", lambda r: llamadas.append(r))
    apagada = leer()
    assert llamadas == []
    monkeypatch.undo()
    monkeypatch.setenv("VLLM_Q4_SOLTAR_CARGA", "1")
    monkeypatch.setitem(carga_q4._total, "archivos", 0)
    monkeypatch.setitem(carga_q4._total, "bytes", 0)
    prendida = leer()
    assert apagada.keys() == prendida.keys()
    assert all(torch.equal(apagada[k], prendida[k]) for k in apagada)
    assert carga_q4._total["archivos"] == 3
    assert carga_q4._total["bytes"] == sum(os.path.getsize(a) for a in archivos)


def test_fila_soltar_carga():
    import llave_ple_lugar_q4 as F

    linea = ("(Worker_TP{r} pid=1) INFO [carga_q4.py:1] [Q4 soltar carga] DONTNEED al "
             "cerrar 48 safetensors (31.3 GiB) durante la carga")
    ok, fila = F.revisar_soltar_texto("\n".join(linea.format(r=r) for r in range(2)))
    assert ok and "[(48, 31.3), (48, 31.3)]" in fila
    assert not F.revisar_soltar_texto(linea.format(r=0))[0]
