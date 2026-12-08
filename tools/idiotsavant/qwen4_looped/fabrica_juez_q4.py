"""El juez de la fábrica de trayectorias: ¿el intento resolvió la tarea? CPU, en caja.

    lanzar_q4.py herramienta fabrica_juez --fondo -- validar TAREAS.json \\
        [--ids A,B] [--escribir-validas SALIDA.json]
    lanzar_q4.py herramienta fabrica_juez --fondo -- juzgar CORRIDA [--tareas F]

``juzgar`` (por intento de ``CORRIDA/intentos/TAREA/INTENTO/``, lo que dejó
fabrica_correr_q4.py): el parche del agente (``parche.diff``) se parte (``partir``):
los archivos de prueba (``fabrica_tareas_q4.es_prueba``, más los ocultos y los de
``pruebas_juez``) no se aplican. Con ``pruebas`` ``prohibidas`` (por defecto) cambiar,
borrar o renombrar uno que existe deja la tarea sin resolver (``toca_pruebas``); uno
nuevo se descarta. Con ``propias`` todo cambio a pruebas se descarta. Si lo que queda
está vacío: ``parche_vacio``, sin resolver y sin correr nada. Si no, se aplica sobre el
estado del juez (origen + inicio + las pruebas del juez, todas presentes) y el comando
de pruebas corre en otra caja sin red, con tope de tiempo y memoria (``tiempo``,
``no_aplica``). Resuelta = pasan TODAS las de ``debe_pasar`` y TODAS las de
``ya_pasaban`` (la regla de SWE-smith, como omp-lora ``swe/smith_score.py``, MIT).
Las de ``tipo`` respuesta: el texto final del agente cumple todos los patrones (sin
distinguir mayúsculas), sin llamadas si la tarea lo pide, y el parche está vacío.
Deja ``juicio.json`` y ``juez.log`` al lado.

``validar``: por tarea de parche, el estado del juez sin parche (el bug: cada prueba
de ``debe_pasar`` tiene que fallar) y el de control (la solución) DOS veces: una prueba
que da distinto entre las dos corridas es inestable. Como ``smoke`` de omp-lora: una
de ``debe_pasar`` cuenta si falla con el bug y pasa en las dos de control; una de
``ya_pasaban`` si pasa en las dos de control. La tarea vale si queda al menos una de
``debe_pasar`` y se cae a lo sumo el 10 % de ``ya_pasaban``. ``--escribir-validas``
escribe las que valen con las listas reducidas. Filas ``fila fabrica validar ID``.

Las cajas: una tarea de archivos corre en la de pensar_caja.armar (el sistema de la
máquina de solo lectura, el repo en ``/tmp/caja``, sin red, ``--clearenv``, el ``bin``
del venv primero en el PATH); una de imagen, con la raíz exportada de la imagen como
``/`` (``caja_imagen``: bwrap, el repo en el ``dir`` de la tarea, ``--unshare-all``,
uid 0 adentro, el entorno de la imagen de ``imagen.json``), sin demonio de
contenedores. Cada corrida lleva ``FABRICA_CORRIDA`` (0 al juzgar, 1 y 2 en el control)
y su tope en un scope de systemd sin swap.

Lectores de la salida de pruebas (``LECTORES``, se agregan por nombre): ``pytest``
(``-rA`` y ``--verbose``), ``go`` (``go test -v``: ``--- PASS|FAIL|SKIP: Nombre``) y
``tap`` (``node --test --test-reporter=tap``; las anidadas como ``padre > hija``).
Dan ``{nombre: PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS}``; pasan PASSED y XFAIL. Una
corrida sin ninguna prueba leída no pasa ninguna.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import fabrica_tareas_q4 as FT  # noqa: E402
import pensar_caja  # noqa: E402

TOPE_PRUEBAS = 1200.0
MEMORIA = "4G"
PROCESOS = 512
COLA = 4000
PASAN = ("PASSED", "XFAIL")
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
DURACION = re.compile(r"\s+\(?\d+(?:\.\d+)?\s*m?s\)?$")
BIN_VENV = str(pathlib.Path(sys.executable).parent)


# ------------------------------------------------------------ el parche

def _sin_comillas(s: str) -> str:
    """Una ruta como la escribe git (``"a/x\\303\\261"`` entre comillas, con
    escapes de C) a texto."""
    s = s.strip()
    if not (s.startswith('"') and s.endswith('"')):
        return s
    out = bytearray()
    i, s = 0, s[1:-1]
    esc = {"n": 10, "t": 9, '"': 34, "\\": 92, "a": 7, "b": 8, "f": 12, "r": 13,
           "v": 11}
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            n = s[i + 1]
            if n in "01234567" and re.match(r"[0-7]{3}", s[i + 1:i + 4]):
                out.append(int(s[i + 1:i + 4], 8))
                i += 4
                continue
            out.append(esc.get(n, ord(n)))
            i += 2
            continue
        out += c.encode()
        i += 1
    return out.decode("utf-8", errors="replace")


def _ruta_diff(s: str) -> str:
    s = _sin_comillas(s.split("\t", 1)[0])
    if s == "/dev/null":
        return s
    return s[2:] if s[:2] in ("a/", "b/") else s


def _cabecera_git(linea: str) -> tuple[str | None, str | None]:
    resto = linea[len("diff --git "):].rstrip("\n")
    m = re.match(r'("(?:[^"\\]|\\.)*"|\S+) ("(?:[^"\\]|\\.)*"|\S+)$', resto)
    if m:
        return _ruta_diff(m.group(1)), _ruta_diff(m.group(2))
    m = re.match(r"a/(.+?) b/(.+)$", resto)
    return (m.group(1), m.group(2)) if m else (None, None)


def secciones(diff: str) -> list[dict]:
    """Un diff de ``git diff`` partido por archivo: ``viejo`` y ``nuevo`` (``/dev/null``
    al crear o borrar) y el ``texto`` de la sección. Una línea de un trozo empieza con
    espacio, ``+``, ``-`` o ``\\``, y el binario de git no usa espacios: ``diff --git``
    al principio de una línea es siempre una cabecera."""
    trozos: list[list[str]] = []
    for linea in diff.splitlines(keepends=True):
        if linea.startswith("diff --git ") or not trozos:
            trozos.append([linea])
        else:
            trozos[-1].append(linea)
    out = []
    for tr in trozos:
        if not tr[0].startswith("diff --git "):
            if "".join(tr).strip():
                raise ValueError("parche sin cabeceras de git")
            continue
        viejo, nuevo = _cabecera_git(tr[0])
        for linea in tr[1:]:
            if linea.startswith(("@@", "GIT binary patch")):
                break
            if linea.startswith("new file mode"):
                viejo = "/dev/null"
            elif linea.startswith("deleted file mode"):
                nuevo = "/dev/null"
            elif linea.startswith("rename from "):
                viejo = _sin_comillas(linea[12:].rstrip("\n"))
            elif linea.startswith("rename to "):
                nuevo = _sin_comillas(linea[10:].rstrip("\n"))
            elif linea.startswith("--- "):
                viejo = _ruta_diff(linea[4:].rstrip("\n"))
            elif linea.startswith("+++ "):
                nuevo = _ruta_diff(linea[4:].rstrip("\n"))
        if viejo is None and nuevo is None:
            raise ValueError(f"cabecera sin rutas: {tr[0][:120]!r}")
        out.append({"viejo": viejo or nuevo, "nuevo": nuevo or viejo,
                    "texto": "".join(tr)})
    return out


def partir(diff: str, t: dict) -> dict:
    """Lo que el juez aplica (``parche``), las pruebas nuevas que descarta
    (``descartadas``) y las que existían y el agente tocó (``tocadas``)."""
    lg = t["lenguaje"]
    del_juez = set(t.get("ocultar") or []) | set(t.get("pruebas_juez") or {})

    def prueba(r: str) -> bool:
        return r != "/dev/null" and (FT.es_prueba(r, lg) or r in del_juez)

    queda, descartadas, tocadas = [], [], []
    for s in secciones(diff):
        viejo, nuevo = s["viejo"], s["nuevo"]
        if not (prueba(viejo) or prueba(nuevo)):
            queda.append(s["texto"])
        elif viejo == "/dev/null" or t.get("pruebas") == "propias":
            descartadas.append(nuevo if nuevo != "/dev/null" else viejo)
        else:
            tocadas.append(viejo)
    return {"parche": "".join(queda), "descartadas": descartadas,
            "tocadas": tocadas}


# ------------------------------------------------------------ lectores

def _nombre(n: str) -> str:
    return DURACION.sub("", n.strip())


ESTADOS_PYTEST = "PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS"


def lector_pytest(salida: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for linea in salida.splitlines():
        m = re.match(rf"^({ESTADOS_PYTEST}) (.+?::.+?)(?: - .*)?$", linea)
        if m:
            out[_nombre(m.group(2))] = m.group(1)
            continue
        m = re.match(rf"^(.+?::\S.*?) ({ESTADOS_PYTEST})(?:\s+\[\s*\d+%\])?\s*$",
                     linea)
        if m:
            out.setdefault(_nombre(m.group(1)), m.group(2))
    return out


def lector_go(salida: str) -> dict[str, str]:
    estados = {"PASS": "PASSED", "FAIL": "FAILED", "SKIP": "SKIPPED"}
    out: dict[str, str] = {}
    for m in re.finditer(r"^\s*--- (PASS|FAIL|SKIP): (\S+)", salida, re.M):
        out[m.group(2)] = estados[m.group(1)]
    return out


def lector_tap(salida: str) -> dict[str, str]:
    """TAP de ``node --test``: cada ``ok``/``not ok`` con su nombre; las anidadas
    (``# Subtest:`` con sangría) como ``padre > hija``."""
    out: dict[str, str] = {}
    pila: list[tuple[int, str]] = []
    for linea in salida.splitlines():
        m = re.match(r"^(\s*)# Subtest: (.*)$", linea)
        if m:
            sangria = len(m.group(1))
            pila = [p for p in pila if p[0] < sangria] + [(sangria, m.group(2))]
            continue
        m = re.match(r"^(\s*)(not ok|ok) \d+ - (.*?)(\s+#\s+(SKIP|TODO)\b.*)?$",
                     linea)
        if not m:
            continue
        sangria = len(m.group(1))
        padres = [n for s, n in pila if s < sangria]
        nombre = " > ".join([*padres, m.group(3).replace("\\#", "#")])
        out[nombre] = ("SKIPPED" if m.group(5) else
                       "PASSED" if m.group(2) == "ok" else "FAILED")
        pila = [p for p in pila if p[0] < sangria]
    return out


LECTORES: dict[str, Callable[[str], dict[str, str]]] = {
    "pytest": lector_pytest, "go": lector_go, "tap": lector_tap}


def pasan(nombres: list[str], estados: dict[str, str] | None) -> list[str]:
    if not estados:
        return []
    return [n for n in nombres if estados.get(_nombre(n)) in PASAN]


# ------------------------------------------------------------ cajas

def entorno_imagen(raiz: pathlib.Path) -> dict[str, str]:
    """El entorno de la imagen (``imagen.json`` junto a la raíz, de ``docker image
    inspect`` al exportar) con los entornos de conda de SWE-bench delante."""
    meta = raiz.parent / "imagen.json"
    env: dict[str, str] = {}
    if meta.is_file():
        for e in json.loads(meta.read_text()).get("env") or []:
            k, _, v = e.partition("=")
            env[k] = v
    ruta = env.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:"
                           "/sbin:/bin").split(":")
    delante = [d for d in ("/opt/miniconda3/envs/testbed/bin", "/opt/miniconda3/bin")
               if (raiz / d.lstrip("/")).is_dir()]
    env["PATH"] = ":".join(delante + [d for d in ruta if d not in delante])
    return env


def montar_ro(raiz: pathlib.Path) -> list[tuple[str, str]]:
    """``montar_ro`` de ``imagen.json``: rutas de la máquina que van de solo lectura
    en la raíz (la prueba de CPU arma así una raíz sin imagen; el exportador no lo
    pone)."""
    meta = raiz.parent / "imagen.json"
    if not meta.is_file():
        return []
    return [(r, r) for r in json.loads(meta.read_text()).get("montar_ro") or []]


TRABAJO = {"HOME": "/tmp/casa", "TMPDIR": "/tmp", "LANG": "C.UTF-8", "TERM": "dumb",
           "NO_COLOR": "1", "CI": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "GOCACHE": "/tmp/gocache", "GOTOOLCHAIN": "local", "GOPROXY": "off",
           "GOTELEMETRY": "off", "GOFLAGS": "-mod=mod"}


def caja_imagen(raiz: pathlib.Path, argv: list[str],
                binds: list[tuple[str, str]], entorno: dict[str, str], chdir: str,
                ro_binds: list[tuple[str, str]] = (), red: bool = False,
                scope: bool = True, memoria: str = MEMORIA,
                procesos: int = PROCESOS) -> list[str]:
    """``argv`` en bwrap con ``raiz`` (la de una imagen exportada) como ``/``. Sin
    red (``--unshare-all``) salvo ``red``: entonces comparte el espacio de red del
    que la lanza (la caja de afuera de fabrica_correr_q4.py, donde está el relevo).
    Uid 0 adentro (los archivos de la raíz son del que la exportó). ``scope``: con el
    tope de memoria y procesos de systemd (la de adentro ya va en el de la de
    afuera)."""
    caja = ["bwrap", "--ro-bind", str(raiz), "/", "--dev", "/dev", "--proc", "/proc",
            "--tmpfs", "/tmp"]
    for origen, destino in ro_binds:
        caja += ["--ro-bind", origen, destino]
    for origen, destino in binds:
        caja += ["--bind", origen, destino]
    if red:
        caja += ["--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-uts",
                 "--unshare-cgroup-try"]
    else:
        caja += ["--unshare-all"]
    caja += ["--uid", "0", "--gid", "0", "--chdir", chdir, "--die-with-parent",
             "--new-session", "--clearenv"]
    for k, v in entorno.items():
        caja += ["--setenv", k, v]
    if not scope:
        return caja + argv
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect",
            "-p", f"MemoryMax={memoria}", "-p", "MemorySwapMax=0",
            "-p", f"TasksMax={procesos}", "--"] + caja + argv


def comando_pruebas(t: dict, repo: pathlib.Path, corrida: int,
                    imagenes: pathlib.Path | None, datos: pathlib.Path | None,
                    memoria: str = MEMORIA) -> list[str]:
    cmd = ["bash", "-c", t["comando"] + " 2>&1"]
    raiz = FT.raiz_de(t, imagenes or pathlib.Path("/nonexistent"))
    if raiz is None:
        env = {**TRABAJO, "HOME": "/tmp", "FABRICA_CORRIDA": str(corrida),
               "PATH": f"{BIN_VENV}:/usr/local/bin:/usr/bin:/bin"}
        return pensar_caja.armar(cmd, [(repo, "/tmp/caja")], datos, memoria=memoria,
                                 procesos=PROCESOS, chdir="/tmp/caja", entorno=env)
    env = {**entorno_imagen(raiz), **TRABAJO, "FABRICA_CORRIDA": str(corrida)}
    d = t["origen"]["dir"]
    return caja_imagen(raiz, ["bash", "-c", "mkdir -p /tmp/casa && " + t["comando"]
                              + " 2>&1"],
                       [(str(repo), d)], env, d, ro_binds=montar_ro(raiz),
                       memoria=memoria)


def correr_pruebas(t: dict, repo: pathlib.Path, corrida: int,
                   imagenes: pathlib.Path | None, datos: pathlib.Path | None,
                   tope: float = TOPE_PRUEBAS) -> dict:
    """El comando de pruebas de ``t`` sobre ``repo``: estados leídos, código (None
    si pasó el tope), segundos y la salida entera."""
    t0 = time.time()
    proc = subprocess.Popen(comando_pruebas(t, repo, corrida, imagenes, datos),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        crudo, _ = proc.communicate(timeout=tope)
        codigo: int | None = proc.returncode
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        crudo, _ = proc.communicate()
        codigo = None
    salida = ANSI.sub("", crudo.decode("utf-8", errors="replace"))
    lector = LECTORES.get(t.get("lector") or "")
    if lector is None:
        raise SystemExit(f"{t['id']}: lector {t.get('lector')!r} no existe "
                         f"(hay {', '.join(LECTORES)})")
    estados = lector(salida)
    return {"estados": estados, "codigo": codigo,
            "segundos": round(time.time() - t0, 1), "salida": salida}


def informe(t: dict, estados: dict[str, str] | None) -> dict:
    f2p, p2p = pasan(t["debe_pasar"], estados), pasan(t["ya_pasaban"], estados)
    return {"resuelta": bool(estados) and len(f2p) == len(t["debe_pasar"])
            and len(p2p) == len(t["ya_pasaban"]),
            "leidas": len(estados or {}),
            "debe_pasar": f"{len(f2p)}/{len(t['debe_pasar'])}",
            "ya_pasaban": f"{len(p2p)}/{len(t['ya_pasaban'])}",
            "fallan_debe": [n for n in t["debe_pasar"] if n not in f2p][:20],
            "fallan_ya": [n for n in t["ya_pasaban"] if n not in p2p][:20]}


# ------------------------------------------------------------ juzgar

def _aplicar(repo: pathlib.Path, parche: str) -> str | None:
    r = FT.git_seguro(["apply", "--whitespace=nowarn", "-"], repo,
                      entrada=parche.encode(), check=False)
    return None if r.returncode == 0 else r.stderr.decode(errors="replace")[-300:]


def juzgar_respuesta(t: dict, diff: str, sesion: dict) -> dict:
    texto = str(sesion.get("texto_final") or "")
    faltan = [p for p in t["respuesta"]["patrones"]
              if not re.search(p, texto, re.I)]
    llamadas = int(sesion.get("llamadas") or 0)
    tocados = [s["nuevo"] if s["nuevo"] != "/dev/null" else s["viejo"]
               for s in secciones(diff)]
    sin = t["respuesta"].get("sin_llamadas")
    motivo = ("cambio_el_repo" if tocados else "faltan_patrones" if faltan
              else "uso_herramientas" if sin and llamadas else "resuelta")
    return {"resuelta": motivo == "resuelta", "motivo": motivo,
            "faltan_patrones": faltan, "tocados": tocados[:20],
            "llamadas": llamadas}


def juzgar(t: dict, diff: str, sesion: dict, trabajo: pathlib.Path,
           imagenes: pathlib.Path | None = None, datos: pathlib.Path | None = None,
           tope: float = TOPE_PRUEBAS) -> tuple[dict, str]:
    """(juicio, salida de las pruebas) de un intento. ``trabajo``: carpeta vacía
    donde armar el estado del juez (se borra al final)."""
    if t["tipo"] == "respuesta":
        return juzgar_respuesta(t, diff, sesion), ""
    try:
        p = partir(diff, t)
    except ValueError as e:
        return {"resuelta": False, "motivo": "parche_ilegible", "error": str(e)}, ""
    base = {"descartadas": p["descartadas"], "tocadas": p["tocadas"],
            "lineas": p["parche"].count("\n")}
    if p["tocadas"] and t.get("pruebas", "prohibidas") == "prohibidas":
        return {**base, "resuelta": False, "motivo": "toca_pruebas"}, ""
    if not p["parche"].strip():
        return {**base, "resuelta": False, "motivo": "parche_vacio"}, ""
    repo = trabajo / "repo"
    try:
        FT.armar_estado(t, repo, "juez", imagenes)
        error = _aplicar(repo, p["parche"])
        if error:
            return {**base, "resuelta": False, "motivo": "no_aplica",
                    "error": error}, ""
        FT._escribir_archivos(repo, t.get("pruebas_juez") or {})
        r = correr_pruebas(t, repo, 0, imagenes, datos, tope)
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    if r["codigo"] is None:
        return {**base, "resuelta": False, "motivo": "tiempo",
                "segundos": r["segundos"]}, r["salida"]
    inf = informe(t, r["estados"])
    motivo = ("resuelta" if inf["resuelta"] else
              "sin_pruebas_leidas" if not r["estados"] else "pruebas_fallan")
    return {**base, **inf, "motivo": motivo, "codigo": r["codigo"],
            "segundos": r["segundos"]}, r["salida"]


def fila_juicio(tid: str, intento: str, j: dict) -> str:
    detalle = (f"debe_pasar {j['debe_pasar']}, ya_pasaban {j['ya_pasaban']}"
               if "debe_pasar" in j else
               f"faltan {j.get('faltan_patrones')}" if "faltan_patrones" in j else
               f"tocadas {j.get('tocadas')}" if j.get("tocadas") else "")
    return (f"fila fabrica juicio {tid} {intento} "
            f"{'resuelta' if j['resuelta'] else 'NO'} {j['motivo']}"
            + (f": {detalle}" if detalle else "")
            + (f"; descartadas {j['descartadas']}" if j.get("descartadas") else ""))


def juzgar_intento(t: dict, carpeta: pathlib.Path,
                   imagenes: pathlib.Path | None, datos: pathlib.Path | None,
                   tope: float = TOPE_PRUEBAS) -> dict:
    """Juzga el intento de ``carpeta`` (de fabrica_correr_q4.py) y deja
    ``juicio.json`` y ``juez.log``."""
    diff = (carpeta / "parche.diff").read_text(encoding="utf-8", errors="replace") \
        if (carpeta / "parche.diff").is_file() else ""
    sesion = json.loads((carpeta / "sesion.json").read_text()) \
        if (carpeta / "sesion.json").is_file() else {}
    trabajo = pathlib.Path(tempfile.mkdtemp(prefix="juez_", dir=carpeta))
    try:
        j, salida = juzgar(t, diff, sesion, trabajo, imagenes, datos, tope)
    finally:
        shutil.rmtree(trabajo, ignore_errors=True)
    j = {"tarea": t["id"], "tarea_huella": FT.huella(t), **j}
    (carpeta / "juez.log").write_text(salida, encoding="utf-8")
    (carpeta / "juicio.json").write_text(json.dumps(j, indent=1, ensure_ascii=False,
                                                    sort_keys=True) + "\n")
    return j


# ------------------------------------------------------------ validar

def validar(t: dict, trabajo: pathlib.Path, imagenes: pathlib.Path | None = None,
            datos: pathlib.Path | None = None, tope: float = TOPE_PRUEBAS
            ) -> dict:
    """La validación previa de una tarea de parche (ver el docstring)."""
    corridas: dict[str, dict] = {}
    for nombre, cual, n in (("bug", "juez", 0), ("control1", "control", 1),
                            ("control2", "control", 2)):
        repo = trabajo / nombre
        try:
            FT.armar_estado(t, repo, cual, imagenes)
            corridas[nombre] = correr_pruebas(t, repo, n, imagenes, datos, tope)
        finally:
            shutil.rmtree(repo, ignore_errors=True)
        (trabajo / f"{nombre}.log").write_text(corridas[nombre]["salida"])
    e = {k: v["estados"] for k, v in corridas.items()}
    nombres = sorted(set(e["control1"]) | set(e["control2"]))
    inestables = [n for n in nombres
                  if (e["control1"].get(n) in PASAN) != (e["control2"].get(n) in PASAN)]
    control = set(pasan(t["debe_pasar"] + t["ya_pasaban"], e["control1"])) & set(
        pasan(t["debe_pasar"] + t["ya_pasaban"], e["control2"]))
    con_bug = set(pasan(t["debe_pasar"], e["bug"]))
    caen_debe = [n for n in t["debe_pasar"] if n in con_bug or n not in control]
    caen_ya = [n for n in t["ya_pasaban"] if n not in control]
    tiempo = [k for k, v in corridas.items() if v["codigo"] is None]
    ok = (not tiempo and bool(e["bug"]) and len(caen_debe) < len(t["debe_pasar"])
          and len(caen_ya) <= 0.1 * len(t["ya_pasaban"]))
    return {"id": t["id"], "ok": ok, "inestables": inestables,
            "caen_debe_pasar": caen_debe, "caen_ya_pasaban": caen_ya,
            "tiempo": tiempo,
            "leidas": {k: len(v) for k, v in e.items()},
            "segundos": {k: v["segundos"] for k, v in corridas.items()}}


def fila_validar(v: dict, t: dict) -> str:
    return (f"fila fabrica validar {v['id']} {'ok ' if v['ok'] else 'MAL'} "
            f"debe_pasar {len(t['debe_pasar']) - len(v['caen_debe_pasar'])}/"
            f"{len(t['debe_pasar'])}, ya_pasaban "
            f"{len(t['ya_pasaban']) - len(v['caen_ya_pasaban'])}/"
            f"{len(t['ya_pasaban'])}; inestables {len(v['inestables'])}"
            + (f" {v['inestables'][:3]}" if v["inestables"] else "")
            + f"; leídas {v['leidas']}"
            + (f"; tope en {v['tiempo']}" if v["tiempo"] else ""))


def reducir(t: dict, v: dict) -> dict:
    caen = set(v["caen_debe_pasar"]) | set(v["caen_ya_pasaban"])
    return {**t, "debe_pasar": [n for n in t["debe_pasar"] if n not in caen],
            "ya_pasaban": [n for n in t["ya_pasaban"] if n not in caen],
            "validada": {"caen_debe_pasar": len(v["caen_debe_pasar"]),
                         "caen_ya_pasaban": len(v["caen_ya_pasaban"]),
                         "inestables": len(v["inestables"])}}


# ------------------------------------------------------------ CLI

def _imagenes(datos: pathlib.Path) -> pathlib.Path:
    return datos / "t" / "fabrica" / "imagenes"


def main(argv: list[str] | None = None) -> None:
    import candado_gpu

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    v = sub.add_parser("validar")
    v.add_argument("tareas", type=pathlib.Path)
    v.add_argument("--ids")
    v.add_argument("--escribir-validas", type=pathlib.Path)
    j = sub.add_parser("juzgar")
    j.add_argument("corrida", type=pathlib.Path)
    j.add_argument("--tareas", type=pathlib.Path,
                   help="por defecto CORRIDA/tareas.json")
    for p in (v, j):
        p.add_argument("--tope", type=float, default=TOPE_PRUEBAS)
    a = ap.parse_args(argv)
    datos = candado_gpu.datos()
    imagenes = _imagenes(datos)
    if a.que == "validar":
        tareas = FT.elegir(FT.cargar(a.tareas), a.ids)
        salida = datos / "t" / "fabrica" / "validar" / a.tareas.stem
        salida.mkdir(parents=True, exist_ok=True)
        validas, malas = [], []
        for t in tareas:
            if t["tipo"] != "parche":
                print(f"fila fabrica validar {t['id']} ok  respuesta: sin pruebas que "
                      "correr", flush=True)
                validas.append(t)
                continue
            trabajo = salida / t["id"]
            shutil.rmtree(trabajo, ignore_errors=True)
            trabajo.mkdir(parents=True)
            r = validar(t, trabajo, imagenes, datos, a.tope)
            (trabajo / "validacion.json").write_text(json.dumps(r, indent=1))
            print(fila_validar(r, t), flush=True)
            (validas if r["ok"] else malas).append(reducir(t, r) if r["ok"] else t)
        if a.escribir_validas:
            sha = FT.escribir(validas, a.escribir_validas,
                              {"validadas_desde": a.tareas.name})
            print(f"fila fabrica validas {len(validas)} en {a.escribir_validas} "
                  f"(sha256 {sha[:12]})", flush=True)
        print(f"fila fabrica validar {'ok ' if not malas else 'MAL'} "
              f"{len(tareas) - len(malas)}/{len(tareas)} valen; malas "
              f"{[t['id'] for t in malas]}", flush=True)
        if malas:
            raise SystemExit(f"tareas que no valen: {[t['id'] for t in malas]}")
        return
    tareas = {t["id"]: t for t in FT.cargar(a.tareas or a.corrida / "tareas.json")}
    n = resueltas = 0
    for carpeta in sorted((a.corrida / "intentos").glob("*/*")):
        if not (carpeta / "intento.json").is_file():
            continue
        tid = json.loads((carpeta / "intento.json").read_text())["tarea"]
        jj = juzgar_intento(tareas[tid], carpeta, imagenes, datos, a.tope)
        n += 1
        resueltas += jj["resuelta"]
        print(fila_juicio(tid, carpeta.name, jj), flush=True)
    print(f"fila fabrica juicios ok {resueltas}/{n} resueltas", flush=True)


if __name__ == "__main__":
    main()
