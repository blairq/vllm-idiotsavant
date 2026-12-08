"""La caja donde corre el codigo que escribe el modelo (pensar_q4.py).

Cada ejecucion va en una carpeta nueva (``tempfile.mkdtemp``) y en un proceso aparte:

    systemd-run --user --scope -p MemoryMax=M -p MemorySwapMax=0 -p TasksMax=64
      bwrap --ro-bind / / --tmpfs ~/.ssh --tmpfs ~/.config --tmpfs ~/.claude
            --tmpfs <datos> --tmpfs /tmp --bind <carpeta> /tmp/caja --chdir /tmp/caja
            --unshare-all --die-with-parent --new-session
        python -I programa.py

- sin red (``--unshare-all`` deja la red en un espacio de nombres vacio);
- todo el sistema de solo lectura menos la carpeta de la tarea; ``~/.ssh``,
  ``~/.config``, ``~/.claude`` y la carpeta ``datos`` del proyecto, tapados;
- tope de memoria sin swap y de procesos (el scope de systemd) y de tiempo (aca: se
  mata el grupo de procesos al pasarse; bwrap con ``--die-with-parent`` se lleva a sus
  hijos).

El resultado es ``ok`` (sale con 0), ``fallo`` (sale con otro codigo; se guarda la
cola de la salida) o ``tiempo`` (se paso del tope).
"""

from __future__ import annotations

import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

MEMORIA = "1G"
PROCESOS = 64
COLA = 2000


@dataclass
class Corrida:
    resultado: str  # ok | fallo | tiempo
    segundos: float
    salida: str
    archivos: dict[str, str]


def tapadas(datos: pathlib.Path | None = None) -> list[pathlib.Path]:
    """Lo que la caja no ve (se monta un tmpfs vacio encima)."""
    casa = pathlib.Path.home()
    rutas = [casa / ".ssh", casa / ".config", casa / ".claude"]
    if datos is not None:
        rutas.append(pathlib.Path(datos).resolve())
    return [r for r in rutas if r.exists()]


def comando(carpeta: pathlib.Path, programa: str, datos: pathlib.Path | None,
            memoria: str = MEMORIA) -> list[str]:
    """El comando que corre ``programa`` (de ``carpeta``) dentro de la caja."""
    caja = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    for r in tapadas(datos):
        caja += ["--tmpfs", str(r)]
    caja += ["--tmpfs", "/tmp", "--bind", str(carpeta), "/tmp/caja",
             "--chdir", "/tmp/caja", "--unshare-all", "--die-with-parent",
             "--new-session", "--setenv", "HOME", "/tmp/caja",
             sys.executable, "-I", programa]
    scope = ["systemd-run", "--user", "--scope", "--quiet", "--collect",
             "-p", f"MemoryMax={memoria}", "-p", "MemorySwapMax=0",
             "-p", f"TasksMax={PROCESOS}", "--"]
    return scope + caja


def correr(archivos: dict[str, str], programa: str, tope: float,
           datos: pathlib.Path | None = None, entrada: str | None = None,
           leer: tuple[str, ...] = (), memoria: str = MEMORIA) -> Corrida:
    """Escribe ``archivos`` en una carpeta nueva, corre ``programa`` en la caja con
    ``tope`` segundos y la borra. ``leer``: archivos que el programa deja y se
    devuelven (texto)."""
    carpeta = pathlib.Path(tempfile.mkdtemp(prefix="pensar_caja_"))
    try:
        for nombre, texto in archivos.items():
            (carpeta / nombre).write_text(texto)
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            comando(carpeta, programa, datos, memoria),
            stdin=subprocess.PIPE if entrada is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True, text=True,
        )
        try:
            salida, _ = proc.communicate(entrada, timeout=tope)
            resultado = "ok" if proc.returncode == 0 else "fallo"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            salida, _ = proc.communicate()
            resultado = "tiempo"
        segundos = time.perf_counter() - t0
        dejados = {}
        for nombre in leer:
            r = carpeta / nombre
            if r.is_file():
                dejados[nombre] = r.read_text(errors="replace")
        return Corrida(resultado, segundos, (salida or "")[-COLA:], dejados)
    finally:
        shutil.rmtree(carpeta, ignore_errors=True)


# Lo que la caja tiene que cumplir; lo corre pensar_q4.py antes de medir (fila caja).
SONDA = r"""
import os, socket, sys
mal = []
try:
    open(sys.argv[1], "w").write("x")
    mal.append("escribe fuera de su carpeta")
except OSError:
    pass
try:
    socket.create_connection(("1.1.1.1", 53), timeout=2)
    mal.append("tiene red")
except OSError:
    pass
for r in sys.argv[2:]:
    if os.path.isdir(r) and os.listdir(r):
        mal.append(f"ve {r}")
open("propio.txt", "w").write("ok")
print("MAL " + "; ".join(mal) if mal else "caja ok")
sys.exit(1 if mal else 0)
"""


def sondear(datos: pathlib.Path | None) -> tuple[bool, str]:
    """(ok, detalle): no escribe fuera, sin red, no ve lo tapado, escribe adentro, y un
    programa que se come la memoria muere por el tope."""
    fuera = pathlib.Path.home() / f".pensar_sonda_{os.getpid()}"
    vistas = [str(r) for r in tapadas(datos)]
    archivos = {"sonda.py": SONDA,
                "lanzar.py": "import runpy, sys\nsys.argv = ['sonda.py', "
                             f"{str(fuera)!r}, *{vistas!r}]\n"
                             "runpy.run_path('sonda.py', run_name='__main__')\n"}
    c = correr(archivos, "lanzar.py", 30, datos, leer=("propio.txt",))
    escrito = fuera.exists()
    if escrito:
        fuera.unlink()
    memoria = correr({"m.py": "x = b'\\x01' * (3 * 1024 ** 3)\n"}, "m.py", 30, datos,
                     memoria="256M")
    ok = (c.resultado == "ok" and not escrito and c.archivos.get("propio.txt") == "ok"
          and memoria.resultado == "fallo")
    detalle = (f"sonda {c.resultado} ({c.salida.strip()[-120:]}), propio.txt "
               f"{'si' if 'propio.txt' in c.archivos else 'no'}, 3 GiB con tope 256M "
               f"{memoria.resultado}, tapadas {len(vistas)}")
    return ok, detalle
