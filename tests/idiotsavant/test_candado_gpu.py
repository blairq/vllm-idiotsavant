"""El candado de las placas (``candado_gpu``), en CPU, con otro proceso de dueno.

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_candado_gpu.py
"""

import os
import pathlib
import subprocess
import sys

import pytest

HERRAMIENTAS = (pathlib.Path(__file__).resolve().parents[2] / "tools" / "idiotsavant"
                / "qwen4_looped")
sys.path.insert(0, str(HERRAMIENTAS))
import candado_gpu  # noqa: E402

DUENO = """
import sys, time
sys.path.insert(0, {h!r})
import candado_gpu
candado_gpu.tomar("bateria de prueba")
print("tomado", flush=True)
time.sleep(60)
"""


@pytest.fixture
def candado(tmp_path, monkeypatch):
    monkeypatch.setenv(candado_gpu.VARIABLE, str(tmp_path / "gpu.lock"))
    monkeypatch.delenv(candado_gpu.HEREDADO, raising=False)
    yield tmp_path / "gpu.lock"
    candado_gpu.soltar()


@pytest.fixture
def otro_dueno(candado):
    proc = subprocess.Popen([sys.executable, "-c", DUENO.format(h=str(HERRAMIENTAS))],
                            stdout=subprocess.PIPE, text=True, env=os.environ.copy())
    assert proc.stdout.readline().strip() == "tomado"
    yield proc
    proc.kill()
    proc.wait()


def test_ocupado_nombra_al_dueno_y_se_suelta_si_muere(otro_dueno):
    """Con otro dueno no se toma y el error lo nombra; muerto el dueno, queda libre."""
    with pytest.raises(candado_gpu.Ocupado) as e:
        candado_gpu.tomar("pytest")
    assert f"bateria de prueba pid {otro_dueno.pid} desde " in e.value.dueno
    assert candado_gpu.quien() == e.value.dueno
    otro_dueno.kill()
    otro_dueno.wait()
    assert candado_gpu.quien() is None
    candado_gpu.tomar("pytest")
    assert "pytest pid" in candado_gpu.ruta().read_text()


def test_el_hijo_del_dueno_lo_hereda(otro_dueno, monkeypatch):
    """tiempos_q4 tiene el candado y corre pytest: sus tests siguen; otro no."""
    with pytest.raises(candado_gpu.Ocupado):
        candado_gpu.tomar_o_heredar("pytest")
    monkeypatch.setenv(candado_gpu.HEREDADO, str(otro_dueno.pid))
    assert candado_gpu.tomar_o_heredar("pytest") == "heredado"
    candado_gpu.antes_del_fondo()


def test_fila_mal_y_no_arranca(otro_dueno):
    filas = []
    panel = type("P", (), {"anotar": lambda s, t: filas.append(t),
                           "cerrar": lambda s: filas.append("cerrado")})()
    with pytest.raises(SystemExit, match="la GPU la tiene bateria de prueba"):
        candado_gpu.tomar_en_panel(panel, "pruebas_q4 mtp2")
    assert filas[0].startswith(
        "candado      MAL la GPU la tiene bateria de prueba pid ")
    assert filas[-1] == "cerrado"
    with pytest.raises(SystemExit, match="no se arranca: la GPU la tiene"):
        candado_gpu.antes_del_fondo()


def test_tomado_queda_el_dueno_y_se_suelta(candado):
    filas = []
    panel = type("P", (), {"anotar": lambda s, t: filas.append(t)})()
    candado_gpu.tomar_en_panel(panel, "perfil_q4 base")
    assert filas[0].startswith(f"candado      ok  {candado} (perfil_q4 base, pid ")
    assert candado.read_text().startswith(f"perfil_q4 base pid {os.getpid()} desde ")
    assert os.environ[candado_gpu.HEREDADO] == str(os.getpid())
    candado_gpu.soltar()
    assert candado_gpu.quien() is None


def test_la_ruta_es_la_misma_desde_un_worktree(tmp_path, monkeypatch):
    """Sin la variable: datos/t/gpu.lock del proyecto, desde el fork o un worktree."""
    monkeypatch.delenv(candado_gpu.VARIABLE, raising=False)
    fork = tmp_path / "proyecto" / "fork"
    (fork / ".git" / "worktrees" / "hc").mkdir(parents=True)
    arbol = tmp_path / "proyecto" / "wt" / "hc"
    (arbol / "tools").mkdir(parents=True)
    (arbol / ".git").write_text(f"gitdir: {fork / '.git' / 'worktrees' / 'hc'}\n")
    assert candado_gpu.proyecto(arbol / "tools") == tmp_path / "proyecto"
    assert candado_gpu.proyecto(fork / "x.py") == tmp_path / "proyecto"
    assert candado_gpu.ruta() == candado_gpu.proyecto() / "datos" / "t" / "gpu.lock"


KERNEL = '''
import torch


def test_kernel():
    assert torch.cuda is not None


def test_cpu_del_mismo_modulo_marcado():
    pass
'''
SOLO_CPU = '''
def test_cpu():
    assert "cuda" != "cpu"
'''


def test_conftest_falla_rapido_los_de_gpu_y_deja_los_de_cpu(otro_dueno, tmp_path):
    """El conftest de tests/idiotsavant, copiado a otro arbol: el modulo que importa
    torch y nombra cuda da error con el dueno sin correr; el de CPU pasa."""
    raiz = tmp_path / "arbol"
    pruebas = raiz / "tests" / "idiotsavant"
    pruebas.mkdir(parents=True)
    (raiz / "tools" / "idiotsavant" / "qwen4_looped").mkdir(parents=True)
    (raiz / "tools" / "idiotsavant" / "qwen4_looped" / "candado_gpu.py").write_text(
        (HERRAMIENTAS / "candado_gpu.py").read_text())
    (pruebas / "conftest.py").write_text(
        (pathlib.Path(__file__).parent / "conftest.py").read_text())
    (pruebas / "test_kernel.py").write_text(KERNEL)
    (pruebas / "test_solo_cpu.py").write_text(SOLO_CPU)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        f"--confcutdir={pruebas}", f"--rootdir={raiz}", str(pruebas)],
                       capture_output=True, text=True, cwd=raiz, env=os.environ.copy())
    assert "1 passed, 2 errors" in r.stdout, r.stdout[-2000:]
    assert f"no se corre: la GPU la tiene bateria de prueba pid {otro_dueno.pid}" \
        in r.stdout
