# SPDX-License-Identifier: Apache-2.0
"""Tabla PLE int4g32m (DECISIONES filas 10 y 32), de punta a punta con el modelo chico.

Un checkpoint FP8 del modelo chico (tabla F8_E4M3 con escala global en dos archivos,
como q4-w4r368) pasa por ``convertir_ple_q4.py`` a una carpeta nueva; lo convertido es
bit a bit ``int4g32m`` de la simulacion (nibbles, m_g, S' y la salida de la busqueda),
el resto del checkpoint queda igual y la fuente no se toca. El fork lo carga con
``VLLM_Q4_PLE_INT4=1`` y da lo mismo que el fork con la tabla en fp32 de la
simulacion; la llave sin el checkpoint (o al reves) es error al cargar, y una fila mal
formada tambien.
"""

import hashlib
import importlib.util
import json
import pathlib
import shutil
import sys

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_AQUI = pathlib.Path(__file__).resolve().parent


def _modulo(nombre: str, ruta: pathlib.Path):
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    return mod


hf = _modulo("q4_vllm_vs_hf", _AQUI / "test_q4_vllm_vs_hf.py")
ref = _modulo("q4_ref", _AQUI / "test_q4_referencia.py")
conv = ref.herramienta("convertir_ple_q4")
est = ref.herramienta("estudio_ple")

from vllm.idiotsavant import ple_int4g32m as fmt  # noqa: E402
from vllm.model_executor.model_loader.utils import (  # noqa: E402
    process_weights_after_loading,
)


def _sha(d: pathlib.Path) -> dict:
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(d.iterdir())}


@pytest.fixture(scope="module")
def fuente(tmp_path_factory):
    """El modelo chico con la tabla PLE en F8_E4M3 y escala global BF16, repartida en
    dos archivos con otros tensores (como los resto-* de q4-w4r368)."""
    d = tmp_path_factory.mktemp("q4fp8")
    pesos = list(hf.pesos_como_checkpoint(hf.armar_oraculo()))
    tabla = torch.cat([t for n, t in pesos if ".shard_" in n])
    escala = (tabla.abs().max() / 448.0).to(torch.bfloat16)
    archivos = {"resto-0.safetensors": {}, "resto-1.safetensors": {},
                "capa.safetensors": {}}
    for n, t in pesos:
        if ".shard_" in n:
            k = int(n.split("shard_")[1].split(".")[0])
            archivos[f"resto-{k % 2}.safetensors"][n] = (
                t.float() / escala.float()).to(torch.float8_e4m3fn).contiguous()
            base = n.split("shard_")[0]
        elif n.endswith("embed_tokens.weight"):
            archivos["resto-0.safetensors"][n] = t.contiguous()
        else:
            archivos["capa.safetensors"][n] = t.contiguous()
    archivos["resto-1.safetensors"][base + "weight_scale"] = escala.reshape(1)
    mapa = {}
    for nombre, tensores in archivos.items():
        save_file(tensores, d / nombre)
        mapa.update(dict.fromkeys(tensores, nombre))
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": mapa}))
    (d / "config.json").write_text(json.dumps(
        {"text_config": hf.config_chica() | {"ple_fp8": True}}))
    (d / "tokenizer.json").write_text("{}")
    return d


@pytest.fixture(scope="module")
def convertido(fuente, tmp_path_factory):
    antes = _sha(fuente)
    destino = tmp_path_factory.mktemp("salida") / "q4-ple4"
    man = conv.convertir(fuente, destino, filas=7, avance=lambda *_: None)
    assert _sha(fuente) == antes
    return destino, man


def _tabla_convertida(destino: pathlib.Path, man: dict) -> torch.Tensor:
    partes = []
    for _, t in sorted(man["trozos"].items(), key=lambda kv: int(kv[0])):
        with safe_open(destino / t["archivo"], "pt") as f:
            partes.append(f.get_tensor(t["clave"]))
    return torch.cat(partes)


def _filas_simuladas(fuente: pathlib.Path) -> torch.Tensor:
    tabla, _ = est.tabla(str(fuente))
    return torch.from_numpy(tabla.filas(np.arange(tabla.filas_total)))


def test_lo_convertido_es_int4g32m_de_la_simulacion(fuente, convertido):
    destino, man = convertido
    x = _filas_simuladas(fuente)
    f = _tabla_convertida(destino, man)
    d = x.shape[1]
    assert f.dtype == torch.uint8 and f.shape == (len(x), fmt.bytes_fila(d))
    v, m, sp = est.int4g32_partes(x, "int4g32m")
    v2, m2, sp2 = fmt.desempaquetar(f, d)
    assert torch.equal(v, v2) and torch.equal(m, m2)
    assert torch.equal(sp.view(torch.int16), sp2.view(torch.int16))
    q8, esc = fmt.int8_de(f, d)
    q8s, escs = est.int4g32_entero(x, "int4g32m")
    assert torch.equal(q8, q8s) and torch.equal(esc, escs)
    assert torch.equal(q8.float() * esc[:, None], est.variante_filas(x, "int4g32m"))


def test_formato_de_la_fila_de_128():
    """d = 128: 72 B; nibble bajo = columna par en complemento a 2, m_g en 64..67,
    S' fp16 little-endian en 68..69 y 70..71 en cero."""
    assert fmt.bytes_fila(128) == 72
    x = torch.zeros(1, 128)
    x[0, 0], x[0, 1], x[0, 40] = 7.0, -3.0, 0.5
    f, ceros = fmt.empaquetar(x)
    assert ceros == 0 and f.shape == (1, 72)
    assert int(f[0, 0]) == (7 | ((-3 & 0xF) << 4))
    s = torch.tensor([7.0, 0.5, 1e-30, 1e-30]) / 7
    m = (255 * s / s.max()).round()
    assert f[0, 64:68].tolist() == [255, int(m[1]), 0, 0]
    sp = (16 * s.max() / 255).half()
    assert f[0, 68:70].tolist() == sp.reshape(1).view(torch.uint8).tolist()
    assert f[0, 70:72].tolist() == [0, 0]
    with pytest.raises(ValueError, match="1 de 1 filas no nulas con S'"):
        fmt.empaquetar(torch.full((1, 128), 1e-7))


def test_carpeta_nueva_manifiesto_y_verificar(fuente, convertido, tmp_path):
    destino, man = convertido
    cfg = json.loads((destino / "config.json").read_text())["text_config"]
    assert cfg["ple_formato"] == "int4g32m" and cfg["ple_fp8"] is False
    mapa = json.loads((destino / "model.safetensors.index.json").read_text())[
        "weight_map"]
    assert not any(k.endswith("weight_scale") for k in mapa)
    assert (destino / "capa.safetensors").is_symlink()
    assert (destino / "tokenizer.json").resolve() == fuente / "tokenizer.json"
    assert not (destino / "resto-0.safetensors").is_symlink()
    with safe_open(fuente / "resto-0.safetensors", "pt") as a, safe_open(
            destino / "resto-0.safetensors", "pt") as b:
        clave = next(k for k in a.keys() if k.endswith("embed_tokens.weight"))  # noqa: SIM118
        assert torch.equal(a.get_tensor(clave), b.get_tensor(clave))
    t0 = man["trozos"]["0"]
    with safe_open(fuente / t0["archivo"], "pt") as f:
        crudo = f.get_tensor(t0["clave"]).view(torch.uint8).numpy().tobytes()
    assert hashlib.sha256(crudo).hexdigest() == t0["fuente_sha256"]
    assert conv.verificar(destino) == []
    with pytest.raises(SystemExit, match="ya existe"):
        conv.convertir(fuente, destino)
    roto = tmp_path / "roto"
    shutil.copytree(destino, roto, symlinks=True)
    cab, base = conv.cabecera(roto / t0["archivo"])
    with (roto / t0["archivo"]).open("r+b") as f:
        f.seek(base + cab[t0["clave"]]["data_offsets"][0])
        f.write(b"\x88")
    assert conv.verificar(roto) == ["trozo 0: sha256 distinto del manifiesto"]


def test_validar_rechaza_filas_mal_formadas(convertido):
    destino, man = convertido
    f = _tabla_convertida(destino, man)
    d = man["trozos"]["0"]["dim"]
    assert fmt.validar(f, d) is None
    g = f.clone()
    g[0, 0] = 0x08
    assert "nibble -8" in fmt.validar(g, d)
    g = f.clone()
    g[0, -1] = 1
    assert fmt.validar(g, d) == "relleno distinto de cero"
    assert "se esperaba u8" in fmt.validar(f.view(torch.int8), d)


def _armar(monkeypatch, destino=None, tabla=None, **cambios):
    """El fork con los pesos de `destino` (o del checkpoint con la tabla `tabla` en
    fp32 en lugar de los trozos)."""
    fork, vc = hf.armar_fork(**cambios)
    if destino is not None:
        mapa = json.loads((destino / "model.safetensors.index.json").read_text())[
            "weight_map"]
        pesos = []
        for archivo in sorted(set(mapa.values())):
            with safe_open(destino / archivo, "pt") as f:
                pesos += [(k, f.get_tensor(k)) for k in f.keys()]  # noqa: SIM118
    else:
        pesos = list(hf.pesos_como_checkpoint(hf.armar_oraculo()))
        partes = iter(tabla.split(
            [t.shape[0] for n, t in pesos if ".shard_" in n]))
        pesos = [(n, next(partes) if ".shard_" in n else t) for n, t in pesos]
    fork.load_weights(pesos)
    process_weights_after_loading(fork, vc.model_config, torch.device("cpu"))
    return fork, vc


def test_el_fork_carga_int4g32m_y_da_lo_de_la_simulacion(fuente, convertido,
                                                         monkeypatch):
    destino, _ = convertido
    x = _filas_simuladas(fuente)
    sim = est.variante_filas(x, "int4g32m")
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        mp.setenv("VLLM_Q4_PLE_INT4", "1")
        # En CPU, la busqueda de referencia en torch es el oraculo de SK-90.
        from vllm.idiotsavant import ple_i4_q4
        mp.setattr(ple_i4_q4, "ORACULO", True)
        fork, vc = _armar(mp, destino, ple_formato="int4g32m")
        emb = fork.model.layers[1].ple.ple_embedding.ngram_embedding
        assert emb.weight.dtype == torch.uint8
        assert torch.equal(emb(torch.arange(len(x))), sim)
        gen = torch.Generator().manual_seed(3)
        ids = torch.randint(0, hf.EOS, (24,), generator=gen)
        final, residuos = hf.correr_fork(fork, vc, ids)
        mp.delenv("VLLM_Q4_PLE_INT4")
        fork32, vc32 = _armar(mp, tabla=sim)
        final32, residuos32 = hf.correr_fork(fork32, vc32, ids)
    assert torch.isfinite(final).all()
    assert torch.equal(final, final32)
    assert all(torch.equal(a, b) for a, b in zip(residuos, residuos32))


def test_tabla_en_disco_da_lo_mismo_que_en_memoria(convertido, tmp_path):
    """VLLM_Q4_PLE_DISCO (DECISIONES 59): la carga escribe el archivo plano del rango
    trozo por trozo (las filas del checkpoint, byte a byte), la busqueda lee el
    archivo mapeado y el forward da los mismos bits que con la tabla en memoria. La
    segunda carga usa la cache sin reescribirla. (En CPU la busqueda es la de
    referencia, ORACULO; SK-90 sobre el archivo mapeado: test_sk90_gpu.py.)"""
    from vllm.idiotsavant import ple_i4_q4, ple_lugar_q4

    destino, man = convertido
    tabla = _tabla_convertida(destino, man)
    gen = torch.Generator().manual_seed(4)
    ids = torch.randint(0, hf.EOS, (24,), generator=gen)
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        mp.setenv("VLLM_Q4_PLE_INT4", "1")
        mp.setattr(ple_i4_q4, "ORACULO", True)
        mp.setattr(ple_lugar_q4, "huella", lambda m: "0123456789abcdef")
        mp.setenv("Q4_PLE_DISCO_DIR", str(tmp_path / "t" / "ple_disco"))
        fork, vc = _armar(mp, destino, ple_formato="int4g32m")
        final, residuos = hf.correr_fork(fork, vc, ids)
        mp.setenv("VLLM_Q4_PLE_DISCO", "1")
        forkd, vcd = _armar(mp, destino, ple_formato="int4g32m")
        emb = forkd.model.layers[1].ple.ple_embedding.ngram_embedding
        t = emb.ple_disco_tabla
        t.parar()
        assert emb.weight.shape[0] == 0 and emb.ple_disco is not None
        si = emb.shard_indices
        assert t.ruta.read_bytes() == tabla[
            si.org_vocab_start_index:si.org_vocab_end_index].numpy().tobytes()
        antes = t.ruta.stat().st_mtime_ns
        finald, residuosd = hf.correr_fork(forkd, vcd, ids)
        otro, _ = _armar(mp, destino, ple_formato="int4g32m")
        t2 = otro.model.layers[1].ple.ple_embedding.ngram_embedding.ple_disco_tabla
        t2.parar()
        assert t2.ruta == t.ruta and t.ruta.stat().st_mtime_ns == antes
    assert torch.isfinite(final).all()
    assert torch.equal(final, finald)
    assert all(torch.equal(a, b) for a, b in zip(residuos, residuosd))


@pytest.mark.parametrize("formato, llaves, error", [
    ("int4g32m", {}, "VLLM_Q4_PLE_INT4=0"),
    ("", {"VLLM_Q4_PLE_INT4": "1"}, "ple_formato=''"),
    ("int4g32", {"VLLM_Q4_PLE_INT4": "1"}, "ple_formato='int4g32'"),
    ("int4g32m", {"VLLM_Q4_PLE_INT4": "1"}, "SK-90 no sirve"),
    ("int4g32m", {"VLLM_Q4_PLE_INT4": "1", "VLLM_Q4_PLE_SK": "1"}, "SK-90 no sirve"),
])
def test_la_llave_y_el_checkpoint_van_juntos(formato, llaves, error):
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        for k, v in llaves.items():
            mp.setenv(k, v)
        with pytest.raises(ValueError, match=error):
            hf.armar_fork(**({"ple_formato": formato} if formato else {}))


def test_fila_de_la_llave_pide_la_tabla_y_sk90_en_los_dos_rangos(tmp_path):
    """revisar_ple_int4 (pruebas_q4): ok con la tabla de 72 B y la busqueda por SK-90
    en los dos rangos; MAL y corta si un rango no la busca por SK-90."""
    import pruebas_q4

    filas = []
    for r, (a, b) in pruebas_q4.FILAS_PLE.items():
        filas.append(f"(Worker_TP{r} pid=1) INFO [ple_int4g32m.py:170] [PLE int4g32m] "
                     f"tabla de este rango: {b - a + 8} filas de 72 B (RAM fijada)")
        filas.append(f"(Worker_TP{r} pid=1) INFO [ple_layer.py:410] [SK-90] PLE "
                     f"model.layers.1.ple por sk90: filas {a}-{b} de este rango")
        filas.append(f"(Worker_TP{r} pid=1) INFO [ple_i4_q4.py:110] [SK-90] PLE "
                     "model.layers.1.ple primera busqueda: 8192 filas")

    class Panel:
        def __init__(self):
            self.filas = []

        def anotar(self, x):
            self.filas.append(x)

    log = tmp_path / "s.log"
    log.write_text("\n".join(filas))
    p = Panel()
    pruebas_q4.revisar_ple_int4(log, p)
    assert p.filas[0].startswith("llave PLE4   ok ") and "GiB" in p.filas[0]
    log.write_text("\n".join(filas[:-1]))
    p = Panel()
    with pytest.raises(SystemExit):
        pruebas_q4.revisar_ple_int4(log, p)
    assert "MAL" in p.filas[0]


def test_fila_ple_sk_con_la_tabla_int4_pide_que_no_entre_sk51(tmp_path, monkeypatch):
    """--ple-sk con --ple-int4: la busqueda es SK-90; la fila ``llave PLE`` es ok sin
    lineas de SK-51 y MAL si alguna capa fue por SK-51."""
    import pruebas_q4

    class Panel:
        def __init__(self):
            self.filas = []

        def anotar(self, x):
            self.filas.append(x)

    monkeypatch.setenv("VLLM_Q4_PLE_INT4", "1")
    log = tmp_path / "s.log"
    log.write_text("(Worker_TP0 pid=1) INFO [SK-90] PLE model.layers.1.ple por sk90\n")
    p = Panel()
    pruebas_q4.revisar_ple_sk(log, p)
    assert p.filas[0].startswith("llave PLE    ok ") and "SK-90" in p.filas[0]
    log.write_text("(Worker_TP0 pid=1) INFO [SK-51] PLE model.layers.1.ple por sk51: "
                   "filas 0-8 de este rango\n")
    p = Panel()
    with pytest.raises(SystemExit):
        pruebas_q4.revisar_ple_sk(log, p)
    assert "MAL" in p.filas[0]
