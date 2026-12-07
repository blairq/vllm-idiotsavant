"""Candado de las placas: una sola cosa por vez en la GPU.

Las baterias, perfiles, tiempos y capas lo toman antes de mirar las placas y lo
tienen hasta bajar el servidor (hasta que termina el proceso); los tests de kernels
de ``tests/idiotsavant`` lo piden sin esperar (``conftest.py``). Si lo tiene otro, no
se arranca: la fila nombra al dueno.

Es un ``flock`` sobre ``datos/t/gpu.lock`` del proyecto (fuera de los arboles de git,
el mismo para todos los worktrees) o sobre la ruta de ``Q4_GPU_CANDADO``. El sistema
lo suelta solo si el dueno muere. Adentro queda el dueno: nombre, pid y desde cuando.

Un proceso lanzado por el dueno (``tiempos_q4`` corre pytest) lo hereda: el dueno deja
su pid en ``Q4_GPU_CANDADO_PID`` y el hijo que ve ese mismo pid en el candado sigue.
"""

import fcntl
import os
import pathlib
import re
import time

VARIABLE = "Q4_GPU_CANDADO"
HEREDADO = "Q4_GPU_CANDADO_PID"

_tomado: int | None = None


class Ocupado(Exception):
    """El candado lo tiene otro; ``dueno`` es lo que dejo escrito."""

    def __init__(self, dueno: str, ruta: pathlib.Path) -> None:
        super().__init__(f"la GPU la tiene {dueno} (candado {ruta})")
        self.dueno = dueno
        self.ruta = ruta


def proyecto(desde: pathlib.Path | None = None) -> pathlib.Path:
    """La carpeta del proyecto (la que tiene ``datos``), desde el arbol principal o
    desde un worktree: el ``.git`` archivo de un worktree apunta a
    ``<fork>/.git/worktrees/<nombre>``."""
    desde = (desde or pathlib.Path(__file__)).resolve()
    for d in [desde, *desde.parents]:
        g = d / ".git"
        if g.is_dir():
            return d.parent
        if g.is_file():
            texto = g.read_text().strip()
            if texto.startswith("gitdir:"):
                gd = pathlib.Path(texto.split(":", 1)[1].strip())
                if not gd.is_absolute():
                    gd = (d / gd).resolve()
                return gd.parents[3]
    raise RuntimeError(f"sin arbol de git sobre {desde}: dar la ruta en {VARIABLE}")


def ruta() -> pathlib.Path:
    if os.environ.get(VARIABLE):
        return pathlib.Path(os.environ[VARIABLE])
    return proyecto() / "datos" / "t" / "gpu.lock"


def _leer(fd: int) -> str:
    os.lseek(fd, 0, os.SEEK_SET)
    texto = os.read(fd, 4096).decode(errors="replace").strip()
    return texto or "alguien que todavia no escribio su nombre"


def _abrir(r: pathlib.Path) -> int:
    r.parent.mkdir(parents=True, exist_ok=True)
    return os.open(r, os.O_RDWR | os.O_CREAT, 0o664)


def tomar(nombre: str) -> pathlib.Path:
    """Lo toma sin esperar y lo tiene hasta ``soltar`` o hasta que termina el
    proceso. Si lo tiene otro: ``Ocupado``. Dos veces en el mismo proceso: nada."""
    global _tomado
    r = ruta()
    if _tomado is not None:
        return r
    fd = _abrir(r)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        dueno = _leer(fd)
        os.close(fd)
        raise Ocupado(dueno, r) from None
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, f"{nombre} pid {os.getpid()} desde {time.strftime('%F %T')}\n"
             .encode())
    _tomado = fd
    os.environ[HEREDADO] = str(os.getpid())
    return r


def soltar() -> None:
    global _tomado
    if _tomado is None:
        return
    os.close(_tomado)
    _tomado = None
    os.environ.pop(HEREDADO, None)


def quien() -> str | None:
    """El dueno si esta tomado, ``None`` si esta libre (lo prueba y lo suelta)."""
    if _tomado is not None:
        return None
    fd = _abrir(ruta())
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return _leer(fd)
    finally:
        os.close(fd)
    return None


def heredado(dueno: str) -> bool:
    """El candado lo tiene el proceso que nos lanzo."""
    m = re.search(r"\bpid (\d+)\b", dueno)
    return bool(m) and os.environ.get(HEREDADO) == m.group(1)


def tomar_o_heredar(nombre: str) -> str:
    """Para los tests: lo toma o sigue con el del padre; si no, ``Ocupado``."""
    try:
        tomar(nombre)
        return "tomado"
    except Ocupado as e:
        if heredado(e.dueno):
            return "heredado"
        raise


def antes_del_fondo() -> None:
    """Con ``--fondo``, antes de desprenderse: si esta tomado, sale aca mismo con el
    dueno en vez de dejarlo para la fila del proceso de fondo."""
    dueno = quien()
    if dueno is not None and not heredado(dueno):
        raise SystemExit(f"no se arranca: la GPU la tiene {dueno} (candado {ruta()})")


def tomar_en_panel(panel, nombre: str) -> None:
    """Fila ``candado``: ok con la ruta, o MAL con el dueno y no se arranca."""
    try:
        r = tomar(nombre)
    except Ocupado as e:
        panel.anotar(f"candado      MAL la GPU la tiene {e.dueno} ({e.ruta})")
        panel.cerrar()
        raise SystemExit(f"no se arranca: {e}") from None
    panel.anotar(f"candado      ok  {r} ({nombre}, pid {os.getpid()})")


def placas_ocupadas() -> list[int]:
    """Procesos de computo por placa (NVML, lo mismo que nvidia-smi)."""
    import pynvml

    pynvml.nvmlInit()
    return [len(pynvml.nvmlDeviceGetComputeRunningProcesses(
        pynvml.nvmlDeviceGetHandleByIndex(i)))
        for i in range(pynvml.nvmlDeviceGetCount())]


def revisar_placas(panel, que: str = "no se arranca") -> None:
    ocupadas = placas_ocupadas()
    panel.anotar(f"placas       {'ok ' if not any(ocupadas) else 'MAL'} procesos de "
                 f"computo por placa {ocupadas}")
    if any(ocupadas):
        panel.cerrar()
        raise SystemExit(f"placas ocupadas {ocupadas}: {que}")
