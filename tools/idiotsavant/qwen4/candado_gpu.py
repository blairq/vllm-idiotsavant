"""Candado de las placas: una sola cosa por vez en la GPU.

Las baterias, perfiles, tiempos y capas lo toman antes de mirar las placas y lo
tienen hasta bajar el servidor (hasta que termina el proceso); los tests de kernels
de ``tests/idiotsavant`` lo piden sin esperar (``conftest.py``). Si lo tiene otro, no
se arranca: la fila nombra al dueno. ``lanzar_q4.py`` y ``pruebas_q4.py`` con
``--fondo`` hacen cola: esperan el candado y los trabajos pesados (``espera``).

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


def _arbol(desde: pathlib.Path) -> pathlib.Path:
    """La raiz del arbol de git (principal o worktree) que contiene ``desde``."""
    for d in [desde, *desde.parents]:
        if (d / ".git").exists():
            return d
    raise RuntimeError(f"sin arbol de git sobre {desde}")


def arbol_principal(desde: pathlib.Path | None = None) -> pathlib.Path:
    """La raiz del arbol principal (el fork), desde el o desde un worktree."""
    desde = (desde or pathlib.Path(__file__)).resolve()
    arbol = _arbol(desde)
    g = arbol / ".git"
    if g.is_dir():
        return arbol
    gd = pathlib.Path(g.read_text().strip().split(":", 1)[1].strip())
    if not gd.is_absolute():
        gd = (arbol / gd).resolve()
    # <fork>/.git/worktrees/<nombre>: parents[2] es el fork
    return gd.parents[2]


# Lo compilado que un worktree no trae (fuera de git) y toma del principal por enlaces:
# las extensiones de vllm (vllm/*.so, vllm/*/*.so) y la carpeta de la extension de PN130.
EXTENSIONES_DIRS = ("vllm/idiotsavant/kernels/marlin_s16/build",)


def extensiones_faltan(arbol: pathlib.Path,
                       principal: pathlib.Path | None = None) -> list[str]:
    """Las extensiones del principal que ``arbol`` no tiene (ni archivo ni enlace que
    resuelva), en rutas relativas."""
    principal = principal or arbol_principal(arbol)
    if arbol.resolve() == principal.resolve():
        return []
    rutas = sorted(str(p.relative_to(principal))
                   for patron in ("vllm/*.so", "vllm/*/*.so")
                   for p in principal.glob(patron))
    rutas += [d for d in EXTENSIONES_DIRS if (principal / d).is_dir()]
    return [r for r in rutas if not (arbol / r).exists()]


def revisar_extensiones(panel, arbol: pathlib.Path,
                        principal: pathlib.Path | None = None) -> None:
    """Fila ``extensiones``: MAL y corte si al arbol le faltan las del principal (sin
    ellas el pytest de placa muere con ``ImportError: vllm.vllm_flash_attn requires the
    CUDA flash attention extensions``). No las crea."""
    principal = principal or arbol_principal(arbol)
    faltan = extensiones_faltan(arbol, principal)
    if not faltan:
        panel.anotar(f"extensiones ok  {arbol}"
                     + ("" if arbol.resolve() == principal.resolve()
                        else f" (las del principal {principal})"))
        return
    fila = (f"faltan {len(faltan)} ({', '.join(faltan)}) en {arbol}; enlazar desde "
            f"{principal}")
    panel.anotar(f"extensiones MAL {fila}")
    panel.cerrar()
    raise SystemExit(f"no se arranca: extensiones {fila}")


def datos(desde: pathlib.Path | None = None) -> pathlib.Path:
    """La carpeta ``datos`` del proyecto, la misma desde el arbol principal y desde
    cualquier ``wt/*``: la que esta junto al arbol principal (``proyecto()``, por el
    directorio comun de git). Antes cada herramienta hacia ``parents[N] / "datos"``
    desde su archivo, que en un worktree daba ``wt/datos``. Si junto al arbol desde
    donde se corre hay OTRA carpeta ``datos`` (la que daba esa cuenta), hay dos
    candidatos y se corta: hay que pasar lo que tenga a la verdadera y sacarla."""
    desde = (desde or pathlib.Path(__file__)).resolve()
    try:
        propia = proyecto(desde) / "datos"
    except RuntimeError:
        # Sin arbol de git (la imagen de docker/Dockerfile.idiotsavant): DATOS, la
        # misma variable que lee servir_q4.sh.
        if os.environ.get("DATOS"):
            return pathlib.Path(os.environ["DATOS"])
        raise
    vecina = _arbol(desde).parent / "datos"
    if vecina.resolve() != propia.resolve() and vecina.is_dir():
        raise RuntimeError(
            f"dos carpetas de datos: {propia} (la del proyecto) y {vecina} (junto a "
            f"este worktree): pasar lo de {vecina} a {propia} y sacarla")
    return propia


def ruta() -> pathlib.Path:
    if os.environ.get(VARIABLE):
        return pathlib.Path(os.environ[VARIABLE])
    return datos() / "t" / "gpu.lock"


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
    import atexit

    atexit.register(soltar)
    return r


LIBRE = "libre"


def soltar() -> None:
    """Lo suelta y deja escrito ``libre`` (con quien lo solto y cuando) en vez del
    ultimo dueno."""
    global _tomado
    if _tomado is None:
        return
    try:
        os.ftruncate(_tomado, 0)
        os.lseek(_tomado, 0, os.SEEK_SET)
        os.write(_tomado, f"{LIBRE} (lo solto el pid {os.getpid()} el "
                 f"{time.strftime('%F %T')})\n".encode())
    except OSError:
        pass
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


ESPERA = 4 * 3600
PAUSA = 15.0
COLA = "Q4_GPU_COLA"


def espera_de_cola() -> float:
    """``ESPERA`` en el proceso de fondo de un ``antes_del_fondo(cola=True)``; 0 (no
    se espera) en cualquier otro."""
    return ESPERA if os.environ.get(COLA) == "1" else 0


def _mmss(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def antes_del_fondo(cola: bool = False) -> None:
    """Con ``--fondo``, antes de desprenderse: si esta tomado, o si hay otro trabajo
    pesado andando (``revisar_trabajos``), sale aca mismo en vez de dejarlo para la
    fila del proceso de fondo. Con ``cola`` no sale: el proceso de fondo los espera
    (``tomar_en_panel`` con ``espera_de_cola()``, que el proceso de fondo hereda por
    ``COLA``) y aca solo se avisa."""
    dueno = quien()
    ocupado = dueno is not None and not heredado(dueno)
    if not cola:
        if ocupado:
            raise SystemExit(f"no se arranca: la GPU la tiene {dueno} (candado "
                             f"{ruta()})")
        revisar_trabajos()
        return
    os.environ[COLA] = "1"
    if ocupado:
        print(f"en cola: la GPU la tiene {dueno}; arranca sola cuando la suelte",
              flush=True)
    pesados = trabajos_pesados()
    if pesados:
        print("en cola: trabajos pesados andando: " + " | ".join(pesados), flush=True)


def tomar_en_panel(panel, nombre: str, espera: float = 0,
                   liviano: bool = False) -> bool:
    """Fila ``candado``: ok con la ruta, o MAL con el dueno y no se arranca; despues la
    fila ``memoria`` (``revisar_trabajos``; ``liviano``, lo que no carga el modelo:
    ``revisar_memoria_libre``). Con ``espera`` (s), lo tomado por otro y los scopes
    pesados nuestros se esperan (filas ``espera``) hasta ese tope en total. Dice si
    espero: el arbol pudo cambiar mientras tanto y la fila ``codigo`` se repite."""
    t0, avisado = time.time(), False
    while True:
        try:
            r = tomar(nombre)
            break
        except Ocupado as e:
            if time.time() - t0 >= espera:
                tras = f" tras esperar {_mmss(espera)}" if espera else ""
                panel.anotar(f"candado      MAL la GPU la tiene {e.dueno} ({e.ruta})"
                             + tras)
                panel.cerrar()
                raise SystemExit(f"no se arranca{tras}: {e}") from None
            if not avisado:
                panel.anotar(f"espera       ··· la placa la tiene {e.dueno}: se "
                             "espera a que la suelte")
                panel.etapa("esperando la placa", espera)
                avisado = True
            time.sleep(PAUSA)
    if avisado:
        panel.anotar(f"espera       ok  se solto despues de {_mmss(time.time() - t0)}")
    panel.anotar(f"candado      ok  {r} ({nombre}, pid {os.getpid()})")
    # Se esperan los trabajos nuestros (scopes con tope), que terminan solos; un
    # proceso grande ajeno no se espera: corta lo que carga el modelo (como antes) y
    # lo liviano arranca si la RAM libre alcanza.
    minimo = None if liviano else minimo_modelo()
    pesados = scopes_con_tope() if espera or liviano or minimo else []
    if pesados and espera:
        t1 = time.time()
        panel.anotar("espera       ··· trabajos pesados andando: " + " | ".join(pesados)
                     + ": se espera a que terminen (con el candado tomado)")
        panel.etapa("esperando trabajos", max(espera - (t1 - t0), 0))
        while pesados and time.time() - t0 < espera:
            time.sleep(PAUSA)
            pesados = scopes_con_tope()
        if not pesados:
            panel.anotar(f"espera       ok  terminaron despues de "
                         f"{_mmss(time.time() - t1)}")
        avisado = True
    if pesados:
        revisar_trabajos(panel)
    elif liviano:
        revisar_memoria_libre(panel)
    elif minimo:
        revisar_memoria_libre(panel, minimo[0], minimo[1])
    else:
        revisar_trabajos(panel)
    return avisado


MINIMO_LIBRE = 8 << 30
# Cargar el modelo con un proceso grande ajeno presente: solo con la PLE fuera de la
# RAM (--ple-disco o --ple-vram, rama claude/qwen4-ple-vram) y estos GiB libres; con
# --soltar-carga (suelta la cache de pagina de lo cargado), menos.
MINIMO_MODELO, MINIMO_MODELO_SOLTANDO = 24 << 30, 16 << 30
OPCIONES_PLE = ("--ple-disco", "--ple-vram")


def minimo_modelo(argv: list[str] | None = None) -> tuple[int, str] | None:
    """(bytes libres que hacen falta, motivo) si la corrida del modelo puede cargar con
    un proceso grande ajeno presente; None si no (como antes: corta). Lee los nombres
    de las opciones de ``argv`` (``sys.argv``): no depende de que existan. Con
    ``--candidata`` suma las opciones de sus llaves (``llaves_q4.CANDIDATA``: desde
    el 08-12 trae ``--ple-vram`` y ``--soltar-carga``, DECISIONES 62)."""
    import sys

    args = sys.argv[1:] if argv is None else argv
    nombres = {a.split("=", 1)[0] for a in args}
    de = ""
    if nombres & {"--candidata", "--llaves-candidata"}:
        import llaves_q4

        opcion = {ll.sufijo: ll.opcion for ll in llaves_q4.LLAVES}
        nombres |= {opcion[s] for s in llaves_q4.CANDIDATA["llaves"]}
        de = (" (de --candidata)" if "--candidata" in nombres
              else " (de --llaves-candidata)")
    ple = [o for o in OPCIONES_PLE if o in nombres]
    if not ple:
        return None
    if "--soltar-carga" in nombres:
        return MINIMO_MODELO_SOLTANDO, f"modelo con {ple[0]} --soltar-carga{de}"
    return MINIMO_MODELO, f"modelo con {ple[0]}{de}"


def memoria_libre() -> int:
    """``MemAvailable`` del host en bytes."""
    texto = pathlib.Path("/proc/meminfo").read_text()
    return int(re.search(r"^MemAvailable:\s+(\d+) kB", texto, re.M).group(1)) << 10


def revisar_memoria_libre(panel, minimo: int = MINIMO_LIBRE,
                          motivo: str = "sin cargar el modelo") -> None:
    """Fila ``memoria`` de lo que no carga el modelo (pruebas de kernel, herramientas
    de placa) o lo carga con la PLE fuera de la RAM (``minimo_modelo``): un proceso
    grande ajeno no corta si quedan ``minimo`` libres; la fila lo nombra."""
    grandes, libre = procesos_grandes(), memoria_libre()
    bien = libre >= minimo
    fila = (f"{libre / 2**30:.1f} GiB libres (minimo {minimo >> 30}, {motivo})"
            + ("; aviso, procesos grandes: " + " | ".join(grandes) if grandes else ""))
    panel.anotar(f"memoria      {'ok ' if bien else 'MAL'} {fila}")
    if not bien:
        panel.cerrar()
        raise SystemExit(f"no se arranca: {fila}")


def placas_ocupadas() -> list[int]:
    """Procesos de computo por placa (NVML, lo mismo que nvidia-smi)."""
    import pynvml

    pynvml.nvmlInit()
    return [len(pynvml.nvmlDeviceGetComputeRunningProcesses(
        pynvml.nvmlDeviceGetHandleByIndex(i)))
        for i in range(pynvml.nvmlDeviceGetCount())]


def revisar_placas(panel, que: str = "no se arranca", espera: float = 0) -> None:
    """Con ``espera`` (s) se reintenta: los procesos del dueno anterior pueden tardar
    unos segundos en soltar las placas despues de soltar el candado."""
    t0, ocupadas = time.time(), placas_ocupadas()
    while any(ocupadas) and time.time() - t0 < espera:
        time.sleep(min(PAUSA, 5.0))
        ocupadas = placas_ocupadas()
    panel.anotar(f"placas       {'ok ' if not any(ocupadas) else 'MAL'} procesos de "
                 f"computo por placa {ocupadas}")
    if any(ocupadas):
        panel.cerrar()
        raise SystemExit(f"placas ocupadas {ocupadas}: {que}")


# Memoria: el candado cubre las placas, no la RAM. Un trabajo pesado nuestro es (a) un
# scope de usuario con tope de memoria (la convencion de los trabajos de CPU pesados:
# ``systemd-run --user --scope -p MemoryMax=16G ...``) o (b) un proceso nuestro con mas
# de RSS_PESADO de memoria residente. Con uno andando no se arranca el modelo: la carga
# lleva la sesion a ~44 GiB y systemd-oomd mata por presion.
RSS_PESADO = 4 << 30


def _scope_propio() -> str:
    try:
        texto = pathlib.Path("/proc/self/cgroup").read_text()
    except OSError:
        return ""
    return texto.strip().rsplit("/", 1)[-1]


def scopes_con_tope() -> list[str]:
    """Scopes de usuario andando con MemoryMax (menos el propio): 'unidad (usa X de
    Y GiB): comando'."""
    import subprocess

    try:
        lista = subprocess.run(
            ["systemctl", "--user", "list-units", "--type=scope", "--state=running",
             "--no-legend", "--plain"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    propio, out = _scope_propio(), []
    for linea in lista.stdout.splitlines():
        partes = linea.split(None, 4)
        if not partes or partes[0] == propio:
            continue
        props = subprocess.run(
            ["systemctl", "--user", "show", partes[0], "-p", "MemoryMax",
             "-p", "MemoryCurrent"], capture_output=True, text=True, timeout=10).stdout
        v = dict(x.split("=", 1) for x in props.split() if "=" in x)
        if v.get("MemoryMax", "infinity") in ("infinity", ""):
            continue
        usa = v.get("MemoryCurrent", "")
        usa = f"{int(usa) / 2**30:.1f}" if usa.isdigit() else "?"
        out.append(f"{partes[0]} (usa {usa} de {int(v['MemoryMax']) / 2**30:.0f} "
                   f"GiB): {(partes[4] if len(partes) > 4 else '')[:120]}")
    return out


def procesos_grandes(umbral: int = RSS_PESADO) -> list[str]:
    """Procesos del usuario con RSS > umbral, menos este y sus ancestros."""
    excluir, pid = set(), os.getpid()
    while pid > 1:
        excluir.add(pid)
        try:
            estado = pathlib.Path(f"/proc/{pid}/status").read_text()
        except OSError:
            break
        pid = int(re.search(r"^PPid:\s+(\d+)", estado, re.M).group(1))
    uid, out = os.getuid(), []
    for d in pathlib.Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) in excluir:
            continue
        try:
            estado = (d / "status").read_text()
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace").strip()
        except OSError:
            continue
        m_uid = re.search(r"^Uid:\s+(\d+)", estado, re.M)
        m_rss = re.search(r"^VmRSS:\s+(\d+) kB", estado, re.M)
        if not (m_uid and m_rss) or int(m_uid.group(1)) != uid:
            continue
        rss = int(m_rss.group(1)) << 10
        if rss > umbral:
            out.append(f"pid {d.name} ({rss / 2**30:.1f} GiB): {cmd[:120]}")
    return out


def trabajos_pesados() -> list[str]:
    return scopes_con_tope() + procesos_grandes()


def revisar_trabajos(panel=None) -> None:
    """Fila ``memoria``: MAL y no se arranca si hay otro trabajo pesado nuestro."""
    pesados = trabajos_pesados()
    if panel is not None:
        panel.anotar(f"memoria      {'ok ' if not pesados else 'MAL'} "
                     + ("ningun trabajo pesado (scope con MemoryMax o RSS > "
                        f"{RSS_PESADO >> 30} GiB)" if not pesados
                        else "trabajos pesados andando: " + " | ".join(pesados)))
    if pesados:
        if panel is not None:
            panel.cerrar()
        raise SystemExit("no se arranca: trabajos pesados andando (la RAM no la cubre "
                         "el candado): " + " | ".join(pesados))


def memoria_del_scope(cgroup: pathlib.Path | None = None) -> dict | None:
    """Memoria del cgroup propio (v2): actual, pico, anon y archivos (cache de pagina,
    que se puede reclamar; de eso, mapeados por algun proceso y shmem) en GiB, y
    presion (some/full avg10 en %, total en s)."""
    try:
        if cgroup is None:
            texto = pathlib.Path("/proc/self/cgroup").read_text().strip()
            rel = texto.split("::", 1)[1]
            cgroup = pathlib.Path("/sys/fs/cgroup") / rel.lstrip("/")
        leer = lambda n: (cgroup / n).read_text()  # noqa: E731
        stat = dict(x.split() for x in leer("memory.stat").splitlines())
        pres = {}
        for linea in leer("memory.pressure").splitlines():
            tipo, *campos = linea.split()
            v = dict(c.split("=") for c in campos)
            pres[tipo] = (float(v["avg10"]), int(v["total"]) / 1e6)
        g = lambda x: int(x) / 2**30  # noqa: E731
        pico = (cgroup / "memory.peak")
        return {"scope": cgroup.name, "actual": g(leer("memory.current")),
                "pico": g(pico.read_text()) if pico.exists() else None,
                "anon": g(stat["anon"]), "archivos": g(stat["file"]),
                "mapeados": g(stat.get("file_mapped", 0)),
                "shmem": g(stat.get("shmem", 0)),
                "some_avg10": pres["some"][0], "full_avg10": pres["full"][0],
                "some_total_s": pres["some"][1]}
    except (OSError, KeyError, IndexError, ValueError):
        return None


def anotar_memoria(panel, cuando: str) -> None:
    """Fila ``scope``: lo que tiene el scope propio y su presion; nunca corta."""
    m = memoria_del_scope()
    if m is None:
        panel.anotar(f"scope        -   sin datos de memoria del cgroup ({cuando})")
        return
    pico = "" if m["pico"] is None else f", pico {m['pico']:.1f}"
    panel.anotar(f"scope        {m['scope']} {cuando}: {m['actual']:.1f} GiB (anon "
                 f"{m['anon']:.1f}, archivos {m['archivos']:.1f} [mapeados "
                 f"{m['mapeados']:.1f}, shmem {m['shmem']:.1f}]{pico}), presion some "
                 f"avg10 {m['some_avg10']:.1f} % full {m['full_avg10']:.1f} %, "
                 f"total {m['some_total_s']:.1f} s")


def soltar_cache(carpetas: list[pathlib.Path]) -> tuple[int, float]:
    """``posix_fadvise(DONTNEED)`` sobre los ``*.safetensors`` de cada carpeta: saca de
    la cache de pagina (que se carga al scope que los leyo) los checkpoints que vLLM ya
    copio a las placas y a la RAM fijada. Solo suelta paginas limpias y sin mapear: lo
    que un proceso tenga mapeado queda. (archivos, GiB que tienen)."""
    n, total = 0, 0
    for c in carpetas:
        for f in sorted(pathlib.Path(c).glob("*.safetensors")):
            fd = os.open(f, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            n += 1
            total += f.stat().st_size
    return n, total / 2**30
