"""Los tests que usan la GPU piden el candado de las placas sin esperar
(``tools/idiotsavant/qwen4_looped/candado_gpu.py``): si lo tiene una bateria, un
perfil u otra prueba, fallan enseguida con el dueno en vez de correr.

Se carga con ``--confcutdir=tests/idiotsavant`` (no con ``--noconftest``, que lo
apaga). Usa la GPU un test con la marca ``gpu`` o de un modulo que importa torch y
nombra cuda (``torch.cuda``, ``.cuda(``, ``device="cuda"``, ``"cuda"``).
"""

import os
import pathlib
import re
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"
                       / "idiotsavant" / "qwen4_looped"))
import candado_gpu  # noqa: E402

# Con las placas tapadas (CUDA_VISIBLE_DEVICES=, la suite de CPU) la plataforma de
# vLLM es la de CPU desde el principio: test_q4_vllm_vs_hf.py la pide al importarse,
# pero si otro modulo resolvio antes `current_platform` (p. ej. test_perfil_q4.py, que
# importa pruebas_q4) quedaba la de CUDA y el modelo chico pedia una placa.
# El modelo chico de la suite de CPU (dimensiones chicas, sin cuantizar) no cabe en el
# MoE propio: va por el de vLLM, pedido a sabiendas (DECISIONES fila 41, la excepcion
# --moe-generico). Las pruebas del camino propio la sacan con monkeypatch.delenv.
if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
    os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
    os.environ.setdefault("VLLM_Q4_MOE_GENERICO", "1")

_CUDA = re.compile(r"torch\.cuda|\.cuda\(|device=[\"']cuda|[\"']cuda[\"']")
_por_modulo: dict[str, bool] = {}


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: usa la GPU (pide el candado)")


def usa_gpu(item) -> bool:
    if item.get_closest_marker("gpu") is not None:
        return True
    modulo = getattr(item, "module", None)
    if modulo is None or getattr(modulo, "__file__", None) is None:
        return False
    archivo = modulo.__file__
    if archivo not in _por_modulo:
        _por_modulo[archivo] = (getattr(modulo, "torch", None) is not None and bool(
            _CUDA.search(pathlib.Path(archivo).read_text(errors="replace"))))
    return _por_modulo[archivo]


@pytest.fixture(autouse=True)
def _candado_gpu(request):
    # Con las placas tapadas ningun test las puede tocar: no hace falta el candado (y
    # la suite de CPU corre aunque una prueba larga tenga la placa).
    tapadas = os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    if usa_gpu(request.node) and not tapadas:
        try:
            candado_gpu.tomar_o_heredar(f"pytest {request.node.path.name}")
        except candado_gpu.Ocupado as e:
            pytest.fail(f"no se corre: {e}", pytrace=False)
    yield


@pytest.fixture(autouse=True)
def _estado_del_panel_aparte(tmp_path, monkeypatch):
    """Un Panel armado en una prueba publica su estado en ``tmp_path``, no en
    ``datos/t/estado``: ahi lo mira testspane y avisaba por las filas de prueba (p. ej.
    ``receta MAL`` de test_receta_corta_la_corrida_si_algo_es_mal). Guarda:
    test_panel_q4.py::test_las_pruebas_no_publican_donde_mira_testspane."""
    try:
        import panel_q4
    except ImportError:  # el conftest copiado a otro arbol (test_candado_gpu.py)
        yield
        return
    monkeypatch.setattr(panel_q4, "ESTADOS", tmp_path / "estado_panel")
    antes = len(panel_q4._PANELES)
    yield
    # Un Panel que la prueba no cerro (p. ej. salio por SystemExit) seguia latiendo.
    for p in panel_q4._PANELES[antes:]:
        p._fin.set()
    del panel_q4._PANELES[antes:]


@pytest.fixture(autouse=True)
def _entorno_intacto():
    """Cada test deja el entorno como lo encontro. ``llaves_q4.prender`` escribe en
    ``os.environ`` (lo hereda vLLM): sin esto, ``VLLM_Q4_*`` de un test de
    test_perfil_q4.py seguian prendidas en los siguientes del mismo proceso (p. ej.
    test_hc_int8_q4_cpu.py armaba el modelo chico por otro camino y fallaba)."""
    antes = dict(os.environ)
    yield
    for k in set(os.environ) - set(antes):
        del os.environ[k]
    for k, v in antes.items():
        if os.environ.get(k) != v:
            os.environ[k] = v
