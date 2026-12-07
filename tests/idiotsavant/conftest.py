"""Los tests que usan la GPU piden el candado de las placas sin esperar
(``tools/idiotsavant/qwen4_looped/candado_gpu.py``): si lo tiene una bateria, un
perfil u otra prueba, fallan enseguida con el dueno en vez de correr.

Se carga con ``--confcutdir=tests/idiotsavant`` (no con ``--noconftest``, que lo
apaga). Usa la GPU un test con la marca ``gpu`` o de un modulo que importa torch y
nombra cuda (``torch.cuda``, ``.cuda(``, ``device="cuda"``, ``"cuda"``).
"""

import pathlib
import re
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"
                       / "idiotsavant" / "qwen4_looped"))
import candado_gpu  # noqa: E402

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
    if usa_gpu(request.node):
        try:
            candado_gpu.tomar_o_heredar(f"pytest {request.node.path.name}")
        except candado_gpu.Ocupado as e:
            pytest.fail(f"no se corre: {e}", pytrace=False)
    yield
