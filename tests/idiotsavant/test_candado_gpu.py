"""El candado de las placas (``candado_gpu``), en CPU, con otro proceso de dueno.

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_candado_gpu.py
"""

import os
import pathlib
import re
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
    monkeypatch.setattr(candado_gpu, "trabajos_pesados", lambda: [])
    monkeypatch.setattr(candado_gpu, "scopes_con_tope", lambda: [])
    monkeypatch.setattr(candado_gpu, "procesos_grandes", lambda: [])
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


def _panel_que_anota(filas):
    return type("P", (), {"anotar": lambda s, t: filas.append(t),
                          "cerrar": lambda s: filas.append("cerrado"),
                          "etapa": lambda s, f, t: filas.append(f"etapa {f}")})()


def test_en_cola_espera_al_dueno_y_arranca_solo(otro_dueno, monkeypatch):
    """Una tanda de placa con --fondo ya no se rechaza si la placa esta tomada: hace
    cola (fila espera) y arranca cuando el dueno la suelta."""
    import threading

    monkeypatch.setenv(candado_gpu.COLA, "0")
    candado_gpu.antes_del_fondo(cola=True)          # no sale: avisa y deja la marca
    assert candado_gpu.espera_de_cola() == candado_gpu.ESPERA
    monkeypatch.setattr(candado_gpu, "PAUSA", 0.05)
    threading.Timer(0.3, otro_dueno.kill).start()
    filas = []
    assert candado_gpu.tomar_en_panel(_panel_que_anota(filas), "lanzar_q4 x", 30)
    assert filas[0].startswith("espera       ··· la placa la tiene bateria de prueba")
    assert filas[2].startswith("espera       ok  se solto despues de ")
    assert filas[3].startswith("candado      ok ")
    assert filas[-1].startswith("memoria      ok ")


def test_en_cola_espera_los_trabajos_pesados(candado, monkeypatch):
    """Con el candado tomado, un trabajo pesado de CPU nuestro andando se espera; sin
    cola (espera 0) se corta como antes."""
    pesados = iter([["q4-pytest-x.scope (usa 2.0 de 12 GiB): pytest"]] * 2)
    monkeypatch.setattr(candado_gpu, "scopes_con_tope", lambda: next(pesados, []))
    monkeypatch.setattr(candado_gpu, "PAUSA", 0.01)
    filas = []
    assert candado_gpu.tomar_en_panel(_panel_que_anota(filas), "lanzar_q4 x", 30)
    assert filas[1].startswith("espera       ··· trabajos pesados andando: q4-pytest")
    assert filas[3].startswith("espera       ok  terminaron despues de ")
    assert filas[-1].startswith("memoria      ok ")
    candado_gpu.soltar()
    monkeypatch.setattr(candado_gpu, "trabajos_pesados", lambda: ["q4-y.scope"])
    with pytest.raises(SystemExit, match="trabajos pesados andando"):
        candado_gpu.tomar_en_panel(_panel_que_anota([]), "lanzar_q4 x")


AJENO = "pid 8491 (4.2 GiB): java -jar forge.jar"


def test_proceso_ajeno_no_frena_lo_liviano_si_alcanza_la_ram(candado, monkeypatch):
    """Una prueba de kernel arranca con un proceso grande ajeno si quedan 8 GiB
    libres (fila con el numero y el proceso nombrado); sin eso, MAL."""
    monkeypatch.setattr(candado_gpu, "procesos_grandes", lambda: [AJENO])
    monkeypatch.setattr(candado_gpu, "memoria_libre", lambda: 20 << 30)
    filas = []
    assert not candado_gpu.tomar_en_panel(_panel_que_anota(filas), "x", 30,
                                          liviano=True)
    assert filas[-1].startswith("memoria      ok  20.0 GiB libres (minimo 8")
    assert AJENO in filas[-1]
    candado_gpu.soltar()
    monkeypatch.setattr(candado_gpu, "memoria_libre", lambda: 6 << 30)
    filas = []
    with pytest.raises(SystemExit, match="6.0 GiB libres"):
        candado_gpu.tomar_en_panel(_panel_que_anota(filas), "x", 30, liviano=True)
    assert filas[-2].startswith("memoria      MAL 6.0 GiB libres")


def test_proceso_ajeno_frena_la_corrida_del_modelo(candado, monkeypatch):
    """Lo que carga el modelo (pruebas_q4 y compania) no afloja: el proceso grande
    ajeno corta aunque sobre RAM, sin esperarlo."""
    monkeypatch.setattr(candado_gpu, "procesos_grandes", lambda: [AJENO])
    monkeypatch.setattr(candado_gpu, "trabajos_pesados", lambda: [AJENO])
    monkeypatch.setattr(candado_gpu, "memoria_libre", lambda: 60 << 30)
    filas = []
    with pytest.raises(SystemExit, match="trabajos pesados andando.*pid 8491"):
        candado_gpu.tomar_en_panel(_panel_que_anota(filas), "pruebas_q4 base", 30)
    assert not any(f.startswith("espera") for f in filas)


@pytest.mark.parametrize("args, libres, ok", [
    (["dflash", "--ple-vram"], 30, True),
    (["dflash", "--ple-disco"], 20, False),
    (["dflash", "--ple-disco", "--soltar-carga"], 20, True),
    (["dflash", "--ple-vram=1", "--soltar-carga"], 12, False),
])
def test_modelo_con_la_ple_fuera_de_la_ram_y_proceso_ajeno(candado, monkeypatch, args,
                                                          libres, ok):
    """Con --ple-disco o --ple-vram (se leen de los argumentos, existan o no como
    opcion) la corrida del modelo carga con un proceso grande ajeno si quedan 24 GiB
    libres (16 con --soltar-carga); la fila dice los numeros."""
    monkeypatch.setattr(sys, "argv", ["pruebas_q4.py", *args])
    monkeypatch.setattr(candado_gpu, "procesos_grandes", lambda: [AJENO])
    monkeypatch.setattr(candado_gpu, "trabajos_pesados", lambda: [AJENO])
    monkeypatch.setattr(candado_gpu, "memoria_libre", lambda: libres << 30)
    minimo = 16 if "--soltar-carga" in args else 24
    filas = []
    if ok:
        candado_gpu.tomar_en_panel(_panel_que_anota(filas), "pruebas_q4 dflash", 30)
        assert filas[-1].startswith(f"memoria      ok  {libres}.0 GiB libres (minimo "
                                    f"{minimo}, modelo con --ple-")
        assert AJENO in filas[-1]
    else:
        with pytest.raises(SystemExit, match=f"{libres}.0 GiB libres"):
            candado_gpu.tomar_en_panel(_panel_que_anota(filas), "pruebas_q4 dflash", 30)
        assert filas[-2].startswith(f"memoria      MAL {libres}.0 GiB libres (minimo "
                                    f"{minimo}")


# Las que llaman antes_del_fondo() sin cola: no levantan vLLM (capa por capa en la
# placa, cuantizar fuera de linea o tiempos de kernels). Una nueva va con cola o se
# agrega aca diciendo por que.
SIN_COLA = {
    "cuantizar_q4.py": "cuantiza fuera de linea, sin servir",
    "largo_capa_q4.py": "primeras capas sueltas en la placa",
    "referencia.py": "referencia capa por capa, una capa en la placa",
    "simular_w4a8.py": "simulacion sobre la referencia capa por capa",
    "tiempos_q4.py": "tiempos aislados de kernels",
}
_SIRVE = re.compile(r"\blevantar\(|\bServidor\(|servir_q4\.sh")


def test_las_herramientas_que_toman_la_placa_hacen_cola():
    """Toda herramienta con antes_del_fondo hace cola (cola=True y la espera a
    tomar_en_panel, con revisar_codigo otra vez si espero), salvo las de SIN_COLA, que
    no levantan el modelo. Sin cola, un proceso grande ajeno la cortaba antes del
    criterio de memoria (verif_exacta_q4.py el 08-12, con el proceso java del dueño)."""
    malas = []
    for f in sorted(HERRAMIENTAS.glob("*.py")):
        fuente = f.read_text()
        if "antes_del_fondo(" not in fuente or f.name == "candado_gpu.py":
            continue
        if f.name in SIN_COLA:
            assert not _SIRVE.search(fuente), f"{f.name} levanta vLLM: va con cola"
            continue
        if "antes_del_fondo(cola=True)" not in fuente or re.search(
                r"antes_del_fondo\(\)", fuente):
            malas.append(f"{f.name}: antes_del_fondo sin cola")
        # lanzar_q4 pasa su --espera (por defecto candado_gpu.ESPERA)
        if "espera_de_cola()" not in fuente and not (
                f.name == "lanzar_q4.py" and "default=candado_gpu.ESPERA" in fuente):
            malas.append(f"{f.name}: tomar_en_panel sin la espera de la cola")
    assert not malas, malas
    for nombre in ("verif_exacta_q4.py", "pensar_q4.py", "opencode_q4.py",
                   "captura_dflash2_q4.py", "pruebas_q4.py"):
        assert _SIRVE.search((HERRAMIENTAS / nombre).read_text()), nombre


def test_minimo_modelo_sin_las_opciones_es_como_antes():
    assert candado_gpu.minimo_modelo(["dflash", "--moe-entero"]) is None
    assert candado_gpu.minimo_modelo(["--soltar-carga"]) is None
    assert candado_gpu.minimo_modelo(["--ple-vram"])[0] == 24 << 30


def test_minimo_modelo_con_candidata_lee_sus_llaves(monkeypatch):
    """--candidata trae --ple-vram y --soltar-carga (DECISIONES 62) aunque no esten
    en sys.argv: el minimo es el de esas dos y la fila lo dice; sin ellas en
    CANDIDATA, como antes."""
    import llaves_q4

    minimo, motivo = candado_gpu.minimo_modelo(["dflash", "--candidata"])
    assert minimo == 16 << 30
    assert motivo == "modelo con --ple-vram --soltar-carga (de --candidata)"
    sin = tuple(s for s in llaves_q4.CANDIDATA["llaves"]
                if s not in ("ple_vram", "soltar_carga"))
    monkeypatch.setitem(llaves_q4.CANDIDATA, "llaves", sin)
    assert candado_gpu.minimo_modelo(["dflash", "--candidata"]) is None


def _arboles(tmp_path):
    principal, wt = tmp_path / "fork", tmp_path / "wt" / "x"
    (principal / ".git").mkdir(parents=True)
    for rel in ("vllm/_C_stable_libtorch.abi3.so",
                "vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"):
        (principal / rel).parent.mkdir(parents=True, exist_ok=True)
        (principal / rel).write_bytes(b"so")
    (principal / candado_gpu.EXTENSIONES_DIRS[0]).mkdir(parents=True)
    (wt / "vllm" / "vllm_flash_attn").mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {principal}/.git/worktrees/x\n")
    return principal, wt


def test_extensiones_faltan_en_el_worktree_y_se_corta(tmp_path):
    """Un worktree sin los enlaces a las extensiones del principal: fila MAL con lo que
    falta y desde donde enlazar, y corte; con los enlaces (y en el principal), ok. Un
    enlace roto cuenta como faltante. No crea nada."""
    principal, wt = _arboles(tmp_path)
    assert candado_gpu.arbol_principal(wt) == principal
    assert candado_gpu.extensiones_faltan(wt) == [
        "vllm/_C_stable_libtorch.abi3.so", "vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so",
        candado_gpu.EXTENSIONES_DIRS[0]]
    (wt / "vllm" / "_C_stable_libtorch.abi3.so").symlink_to(
        principal / "vllm" / "_C_stable_libtorch.abi3.so")
    (wt / "vllm" / "vllm_flash_attn" / "_vllm_fa2_C.abi3.so").symlink_to(
        tmp_path / "no_existe.so")
    filas = []
    with pytest.raises(SystemExit, match="extensiones faltan 2"):
        candado_gpu.revisar_extensiones(_panel_que_anota(filas), wt)
    assert filas[0] == (
        f"extensiones MAL faltan 2 (vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so, "
        f"{candado_gpu.EXTENSIONES_DIRS[0]}) en {wt}; enlazar desde {principal}")
    assert filas[1] == "cerrado"
    assert not (wt / candado_gpu.EXTENSIONES_DIRS[0]).exists()
    (wt / "vllm" / "vllm_flash_attn" / "_vllm_fa2_C.abi3.so").unlink()
    (wt / "vllm" / "vllm_flash_attn" / "_vllm_fa2_C.abi3.so").symlink_to(
        principal / "vllm" / "vllm_flash_attn" / "_vllm_fa2_C.abi3.so")
    (wt / "vllm" / "idiotsavant" / "kernels" / "marlin_s16").mkdir(parents=True)
    (wt / candado_gpu.EXTENSIONES_DIRS[0]).symlink_to(
        principal / candado_gpu.EXTENSIONES_DIRS[0])
    filas = []
    candado_gpu.revisar_extensiones(_panel_que_anota(filas), wt)
    assert filas == [f"extensiones ok  {wt} (las del principal {principal})"]
    filas = []
    candado_gpu.revisar_extensiones(_panel_que_anota(filas), principal)
    assert filas == [f"extensiones ok  {principal}"]


def test_en_cola_se_rinde_al_tope(otro_dueno, monkeypatch):
    monkeypatch.setattr(candado_gpu, "PAUSA", 0.05)
    filas = []
    with pytest.raises(SystemExit, match="tras esperar"):
        candado_gpu.tomar_en_panel(_panel_que_anota(filas), "lanzar_q4 x", 0.2)
    assert filas[-2].startswith("candado      MAL la GPU la tiene bateria de prueba")
    assert filas[-1] == "cerrado"


def test_tomado_queda_el_dueno_y_se_suelta(candado):
    filas = []
    panel = type("P", (), {"anotar": lambda s, t: filas.append(t)})()
    candado_gpu.tomar_en_panel(panel, "perfil_q4 base")
    assert filas[0].startswith(f"candado      ok  {candado} (perfil_q4 base, pid ")
    assert candado.read_text().startswith(f"perfil_q4 base pid {os.getpid()} desde ")
    assert os.environ[candado_gpu.HEREDADO] == str(os.getpid())
    candado_gpu.soltar()
    assert candado_gpu.quien() is None
    # al soltarlo no queda el texto del ultimo dueno
    assert candado.read_text().startswith(f"{candado_gpu.LIBRE} (lo solto el pid ")


def test_datos_es_la_misma_desde_el_arbol_y_desde_un_worktree(tmp_path):
    """La carpeta de datos sale del directorio comun de git: igual desde el fork y
    desde wt/hc (antes, parents[N] / "datos" daba wt/datos desde un worktree). Si
    junto al worktree hay otra carpeta datos, son dos candidatos: error."""
    fork = tmp_path / "proyecto" / "fork"
    (fork / ".git" / "worktrees" / "hc").mkdir(parents=True)
    (fork / "tools").mkdir()
    arbol = tmp_path / "proyecto" / "wt" / "hc"
    (arbol / "tools").mkdir(parents=True)
    (arbol / ".git").write_text(f"gitdir: {fork / '.git' / 'worktrees' / 'hc'}\n")
    datos = tmp_path / "proyecto" / "datos"
    assert candado_gpu.datos(arbol / "tools" / "x.py") == datos
    assert candado_gpu.datos(fork / "tools" / "x.py") == datos
    (tmp_path / "proyecto" / "wt" / "datos").mkdir()
    with pytest.raises(RuntimeError, match="dos carpetas de datos"):
        candado_gpu.datos(arbol / "tools" / "x.py")
    assert candado_gpu.datos(fork / "tools" / "x.py") == datos


def test_ninguna_herramienta_arma_datos_desde_su_ruta():
    """Toda herramienta toma la carpeta de datos de candado_gpu.datos(); armarla con
    parents[N] o RAIZ / "datos" desde el archivo es lo que en un worktree escribia en
    wt/datos y tomaba otro candado."""
    import re

    mal = re.compile(r'(parents\[\d\]|RAIZ(_FORK)?(\.parent)?|\braiz|/home/\S*)'
                     r'\s*/\s*"datos"|"/home/[^"]*/datos"')
    hallados = [f"{f.name}:{i}" for f in sorted(HERRAMIENTAS.rglob("*.py"))
                for i, linea in enumerate(f.read_text().splitlines(), 1)
                if mal.search(linea)]
    assert hallados == []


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
                       capture_output=True, text=True, cwd=raiz,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    assert "1 passed, 2 errors" in r.stdout, r.stdout[-2000:]
    assert f"no se corre: la GPU la tiene bateria de prueba pid {otro_dueno.pid}" \
        in r.stdout


def test_con_las_placas_tapadas_no_se_pide_el_candado(otro_dueno, tmp_path):
    """Con CUDA_VISIBLE_DEVICES= (la suite de CPU) ningun test puede tocar la placa:
    corre aunque otro tenga el candado (el de GPU se salta solo, por no haber CUDA)."""
    raiz = tmp_path / "arbol"
    pruebas = raiz / "tests" / "idiotsavant"
    pruebas.mkdir(parents=True)
    (raiz / "tools" / "idiotsavant" / "qwen4_looped").mkdir(parents=True)
    (raiz / "tools" / "idiotsavant" / "qwen4_looped" / "candado_gpu.py").write_text(
        (HERRAMIENTAS / "candado_gpu.py").read_text())
    (pruebas / "conftest.py").write_text(
        (pathlib.Path(__file__).parent / "conftest.py").read_text())
    (pruebas / "test_solo_cpu.py").write_text(SOLO_CPU)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        f"--confcutdir={pruebas}", f"--rootdir={raiz}", str(pruebas)],
                       capture_output=True, text=True, cwd=raiz,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert "1 passed" in r.stdout and "error" not in r.stdout, r.stdout[-2000:]


import shutil  # noqa: E402
import time  # noqa: E402

import panel_q4  # noqa: E402

HAY_SYSTEMD = shutil.which("systemd-run") is not None and subprocess.run(
    ["systemctl", "--user", "is-system-running"], capture_output=True).returncode in (
    0, 1)


def _esperar(cond, segundos=20.0):
    fin = time.time() + segundos
    while time.time() < fin:
        if cond():
            return True
        time.sleep(0.2)
    return False


def test_comando_de_fondo_va_en_su_scope(monkeypatch, tmp_path):
    registro = tmp_path / "avance_base+hc_sk+kl.log"
    monkeypatch.delenv("Q4_SIN_SCOPE", raising=False)
    monkeypatch.delenv("Q4_MEMORIA", raising=False)
    monkeypatch.setattr(panel_q4.shutil, "which", lambda x: "/usr/bin/systemd-run")
    cmd = panel_q4.comando_de_fondo(["x.py", "base"], registro)
    assert cmd[:5] == ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
    assert cmd[5].startswith("--unit=q4-avance_base_hc_sk_kl-")
    assert cmd[5].endswith(".scope") and cmd[6:] == [sys.executable, "x.py", "base"]
    monkeypatch.setenv("Q4_MEMORIA", "16G")
    cmd = panel_q4.comando_de_fondo(["x.py"], registro)
    assert cmd[6:10] == ["-p", "MemoryMax=16G", "-p", "MemorySwapMax=0"]
    assert cmd[10:] == [sys.executable, "x.py"]
    monkeypatch.setenv("Q4_SIN_SCOPE", "1")
    assert panel_q4.comando_de_fondo(["x.py"], registro) == [sys.executable, "x.py"]


@pytest.mark.skipif(not HAY_SYSTEMD, reason="sin systemd de usuario")
def test_al_fondo_de_verdad_queda_en_otro_scope(tmp_path):
    """El proceso de fondo corre en un scope q4-...; la salida sigue yendo al
    .salida y el pid que se imprime es el del proceso (systemd-run hace exec)."""
    guion = tmp_path / "hijo.py"
    guion.write_text(
        "import os, pathlib, sys\n"
        f"sys.path.insert(0, {str(HERRAMIENTAS)!r})\n"
        "import panel_q4\n"
        f"panel_q4.al_fondo(pathlib.Path({str(tmp_path / 'avance_prueba.log')!r}))\n"
        "print('pid', os.getpid(), open('/proc/self/cgroup').read().strip(), "
        "flush=True)\n")
    r = subprocess.run([sys.executable, str(guion), "--fondo"], capture_output=True,
                       text=True, timeout=30)
    assert "en segundo plano: pid " in r.stdout and ", scope q4-avance_prueba-" in \
        r.stdout
    pid = r.stdout.split("pid ")[1].split(",")[0]
    salida = tmp_path / "avance_prueba.salida"
    assert _esperar(lambda: salida.exists() and "pid" in salida.read_text())
    texto = salida.read_text()
    assert f"pid {pid} " in texto and "/q4-avance_prueba-" in texto
    assert "tmux-spawn" not in texto


@pytest.mark.skipif(not HAY_SYSTEMD, reason="sin systemd de usuario")
def test_ve_un_scope_con_tope_y_un_proceso_grande():
    unidad = f"q4-test-tope-{os.getpid()}.scope"
    tope = subprocess.Popen(["systemd-run", "--user", "--scope", "--quiet",
                             f"--unit={unidad}", "-p", "MemoryMax=1G", "sleep", "60"])
    grande = subprocess.Popen([sys.executable, "-c",
                               "import time; b = bytearray(300 << 20); "
                               "b[::4096] = b'x' * len(b[::4096]); time.sleep(60)"])
    try:
        assert _esperar(lambda: any(s.startswith(unidad)
                                    for s in candado_gpu.scopes_con_tope()))
        assert _esperar(lambda: any(f"pid {grande.pid} " in p for p in
                                    candado_gpu.procesos_grandes(200 << 20)))
        assert not any(f"pid {os.getpid()} " in p
                       for p in candado_gpu.procesos_grandes(1))
    finally:
        tope.kill()
        grande.kill()
        tope.wait()
        grande.wait()


def test_revisar_trabajos_fila_y_corte(monkeypatch):
    filas = []
    panel = type("P", (), {"anotar": lambda s, t: filas.append(t),
                           "cerrar": lambda s: filas.append("cerrado")})()
    monkeypatch.setattr(candado_gpu, "trabajos_pesados", lambda: [])
    candado_gpu.revisar_trabajos(panel)
    assert filas[0].startswith("memoria      ok  ningun trabajo pesado")
    monkeypatch.setattr(candado_gpu, "trabajos_pesados",
                        lambda: ["run-x.scope (usa 16.0 de 16 GiB): simular_w4a8.py"])
    with pytest.raises(SystemExit, match="trabajos pesados andando"):
        candado_gpu.revisar_trabajos(panel)
    assert filas[1].startswith("memoria      MAL trabajos pesados andando: run-x")
    assert filas[2] == "cerrado"


def test_memoria_del_scope_lee_el_cgroup(tmp_path):
    (tmp_path / "memory.current").write_text(str(3 << 30))
    (tmp_path / "memory.peak").write_text(str(5 << 30))
    (tmp_path / "memory.stat").write_text(
        f"anon {1 << 30}\nfile {2 << 30}\nfile_mapped {1 << 29}\nshmem 0\n")
    (tmp_path / "memory.pressure").write_text(
        "some avg10=12.50 avg60=1.00 avg300=0.10 total=2500000\n"
        "full avg10=3.00 avg60=0.50 avg300=0.00 total=1000000\n")
    m = candado_gpu.memoria_del_scope(tmp_path)
    assert (m["actual"], m["pico"], m["anon"], m["archivos"]) == (3, 5, 1, 2)
    assert (m["mapeados"], m["shmem"]) == (0.5, 0)
    assert (m["some_avg10"], m["full_avg10"], m["some_total_s"]) == (12.5, 3, 2.5)
    filas = []
    panel = type("P", (), {"anotar": lambda s, t: filas.append(t)})()
    candado_gpu.anotar_memoria(panel, "con vLLM arriba")
    assert filas[0].startswith("scope        ")
    assert candado_gpu.memoria_del_scope(tmp_path / "no") is None


def _residentes(ruta: pathlib.Path) -> int:
    """Paginas del archivo en la cache de pagina (mincore sobre un mmap sin tocar)."""
    import ctypes
    import mmap

    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                             ctypes.POINTER(ctypes.c_ubyte)]
    tam, pag = ruta.stat().st_size, mmap.PAGESIZE
    vec = (ctypes.c_ubyte * ((tam + pag - 1) // pag))()
    with open(ruta, "rb") as f:
        mm = mmap.mmap(f.fileno(), tam, access=mmap.ACCESS_COPY)  # sin escribir
        try:
            puntero = ctypes.c_char.from_buffer(mm)
            r = libc.mincore(ctypes.addressof(puntero), tam, vec)
            del puntero
        finally:
            mm.close()
    assert r == 0, ctypes.get_errno()
    return sum(v & 1 for v in vec)


def test_soltar_cache_saca_los_safetensors_de_la_cache(tmp_path):
    """Leidos quedan en la cache; con soltar_cache salen (los demas archivos no se
    tocan) y la cuenta es la de los safetensors."""
    ck = tmp_path / "ck"
    ck.mkdir()
    datos = os.urandom(8 << 20)
    for n in ("a.safetensors", "b.safetensors", "config.json"):
        (ck / n).write_bytes(datos)
        os.sync()
        (ck / n).read_bytes()
    assert _residentes(ck / "a.safetensors") > 0
    n, gib = candado_gpu.soltar_cache([ck])
    assert n == 2 and gib == pytest.approx(16 / 1024)
    assert _residentes(ck / "a.safetensors") == 0
    assert _residentes(ck / "b.safetensors") == 0
    assert _residentes(ck / "config.json") > 0
