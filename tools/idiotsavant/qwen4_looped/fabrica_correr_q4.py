"""El corredor de la fábrica de trayectorias: intentos de opencode sobre tareas.

    fabrica_correr_q4.py correr base --candidata --tareas TAREAS.json \\
        [--ids A,B] [--intentos 2] [--semilla 20261208] [--agente build] \\
        [--tope-tiempo 900] [--tope-turnos 40] [--muestreo dueño|ficha] \\
        [--temperatura X] [--presencia X] [--variante dueño|q4] [--arnes normal] \\
        [--juzgar] [--nombre N] [--ya-arriba] --fondo
    lanzar_q4.py herramienta fabrica_imagen --fondo -- exportar-imagen IMAGEN \\
        [--min-libre 60]

Un intento = una sesión ``opencode run`` (opencode_q4.py: la config derivada, la caja
sin red de pensar_caja y el Grabador de opencode_red.py, que deja ``pedidos.jsonl``)
sobre el estado ``agente`` de la tarea (fabrica_tareas_q4.armar_estado), con
parámetros explícitos que quedan en ``intento.json``: agente inicial, topes de tiempo
y de turnos (``steps`` del agente en la config del intento), muestreo (el de
opencode_q4: ``dueño`` o ``ficha``, ``--temperatura`` y ``--presencia``), semilla
(``seed`` en el ``extraBody`` de cada proveedor: base + número de intento) y la
variante de arnés (``ARNESES``). Un arnés decide el prompt, la config del intento y,
si quiere, una guía privada (``Arnes.guia``) que va al principio del prompt marcada
con ``fabrica_exportar_q4.marcar_guia``: el exportador la saca del registro.

- ``normal``: una ronda, sin guía.
- ``reintento`` (``--tope-rondas``, ``--tope-tiempo-total``): al terminar cada
  ronda el juez decide (``juicio_rN.json``); si no la da por resuelta, la MISMA
  sesión de opencode sigue en el mismo directorio (``opencode run --session ID``,
  con el id del primer evento de ``--format json``; la sesión vive en el
  ``XDG_DATA_HOME`` de la carpeta, sin red) con ``MENSAJE_REINTENTO``, que solo dice
  que no está resuelta: el modelo no ve nombres ni salida de las pruebas ocultas ni
  el parche de referencia. El mensaje queda en ``intento.json`` (``control_arnes``)
  para que el exportador y el planificador lo saquen.
- ``guiado``: el normal con un plan aceptado como guía (fabrica_rsr_q4.py).

Por intento, en ``datos/t/fabrica/NOMBRE/intentos/TAREA/rNN/``: ``intento.json``,
``pedidos.jsonl``, ``events.jsonl``, ``stderr.log`` (afuera de lo que la caja ve),
``sesion.json`` (opencode_juez.juzgar), ``parche.diff`` (``git diff --binary`` del repo
del agente contra el commit de partida, con un ``base.git`` guardado afuera de la caja
y git con la configuración neutralizada: nada de lo que el agente escriba en su
``.git`` corre), ``sesion/`` (lo que la caja montó) y, con ``--juzgar``,
``juicio.json`` (fabrica_juez_q4.py). Filas ``fila fabrica intento TAREA rNN``.

Tareas con imagen: sin demonio de contenedores durante el intento. Una vez por imagen,
``exportar-imagen`` hace ``docker create`` + ``docker export`` a
``datos/t/fabrica/imagenes/NOMBRE/rootfs`` (más ``imagen.json`` con el entorno y el
directorio de trabajo de ``docker image inspect``) y borra el contenedor; corta si
la imagen no está bajada (bajarla es decisión del dueño) o si quedarían menos de
``--min-libre`` GB. En el intento, la caja de afuera es la de siempre (sistema de la
máquina, sin red, el relevo de opencode_red.py adentro) y opencode corre en una caja
de adentro (``fabrica_juez_q4.caja_imagen`` con ``red``) cuya ``/`` es la raíz
exportada de solo lectura, con el repo del intento en el ``dir`` de la tarea, el
binario de opencode montado en ``/opt/fabrica`` y la red de la de afuera (solo el
relevo: la de afuera no tiene otra). La herramienta de shell del agente ve las
herramientas de la imagen (conda, go, node), no las de la máquina.

``correr`` va con candado y su ``--fondo``, como opencode_q4.py: levanta el servidor
con los analizadores (o usa el que está con ``--ya-arriba``). La config derivada se
arma desde ``--origen`` (por defecto la del dueño, solo lectura) una vez por corrida.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import fabrica_juez_q4 as FJ  # noqa: E402
import fabrica_tareas_q4 as FT  # noqa: E402
import opencode_juez as J  # noqa: E402
import opencode_q4 as oq  # noqa: E402
from opencode_red import Grabador, leer_jsonl  # noqa: E402

OPENCODE_DENTRO = "/opt/fabrica/opencode"
RAIZ_FUERA = "/tmp/raiz"
SEMILLA = 20261208
TOPE_TURNOS = 40
MIN_LIBRE_GB = 60.0
PUNTOS_MONTAJE = ("dev", "proc", "tmp", "opt/fabrica")


# ------------------------------------------------------------ parámetros y arnés

MENSAJE_REINTENTO = (
    "The task is not resolved yet. Review what you have done so far, look for "
    "mistakes, debug them, and keep working until the task is complete.")


@dataclass(frozen=True)
class Parametros:
    """``tope_tiempo``: por ronda; ``tope_rondas`` y ``tope_tiempo_total`` (None =
    ``tope_tiempo`` por rondas) solo los usa un arnés que continúa la sesión.
    ``guia``, ``plan`` y ``origen``: los del arnés ``guiado`` (texto del plan, su id
    y la corrida de la que salió)."""

    agente: str = "build"
    tope_tiempo: float = oq.TOPE_SESION
    tope_turnos: int = TOPE_TURNOS
    muestreo: str = "dueño"
    temperatura: float | None = None
    presencia: float | None = None
    semilla: int = SEMILLA
    arnes: str = "normal"
    variante_config: str = "dueño"
    servido: str = oq.SERVIDO
    tope_rondas: int = 1
    tope_tiempo_total: float | None = None
    guia: str | None = None
    plan: str | None = None
    origen: str | None = None
    arnes_origen: str | None = None


class Arnes:
    """La variante ``normal``: el enunciado tal cual (las de imagen, con la
    consigna de SWE-smith), los topes y la semilla en la config, sin guía, una
    ronda. Un arnés con ``rondas`` continúa la misma sesión de opencode
    (``opencode run --session ID``) con ``reintento(ronda)`` mientras el juez no
    la dé por resuelta; ``control()`` son sus mensajes, que el exportador y el
    planificador sacan."""

    nombre = "normal"
    rondas = False

    def __init__(self, p: Parametros | None = None) -> None:
        self.p = p or Parametros()

    def guia(self, t: dict) -> str | None:
        return None

    def control(self) -> list[str]:
        return []

    def reintento(self, ronda: int) -> str:
        raise NotImplementedError(self.nombre)

    def prompt(self, t: dict) -> str:
        if t["origen"]["tipo"] == "imagen":
            base = (f"Resolve the following issue in the repository at "
                    f"{t['origen']['dir']}. Fix it by editing the source files; do "
                    "not modify the tests.\n\n" + t["enunciado"])
        else:
            base = t["enunciado"]
        g = self.guia(t)
        if g is None:
            return base
        import fabrica_exportar_q4 as FE

        return FE.marcar_guia(g) + "\n\n" + base

    def config(self, config: dict, p: Parametros, semilla: int) -> dict:
        c = copy.deepcopy(config)
        for prov in (c.get("provider") or {}).values():
            prov.setdefault("options", {}).setdefault("extraBody", {})["seed"] = \
                semilla
        if p.tope_turnos:
            ag = c.setdefault("agent", {}).setdefault(p.agente, {})
            ag["steps"] = p.tope_turnos
        return c


class Reintento(Arnes):
    """Si el juez no la da por resuelta, la misma conversación sigue con un
    mensaje fijo: solo que no pasó (ni nombres de pruebas, ni su salida, ni el
    parche de referencia)."""

    nombre = "reintento"
    rondas = True

    def control(self) -> list[str]:
        return [MENSAJE_REINTENTO]

    def reintento(self, ronda: int) -> str:
        return MENSAJE_REINTENTO


class Guiado(Arnes):
    """El arnés normal con un plan aceptado como guía privada."""

    nombre = "guiado"

    def guia(self, t: dict) -> str | None:
        if not self.p.guia:
            raise ValueError("el arnés guiado necesita Parametros.guia")
        return self.p.guia


ARNESES: dict[str, type[Arnes]] = {"normal": Arnes, "reintento": Reintento,
                                   "guiado": Guiado}


def texto_intento(config: dict, p: Parametros, semilla: int) -> str:
    return (f"// Config de un intento de fabrica_correr_q4.py (arnés {p.arnes}, "
            f"semilla {semilla}). No va a git.\n"
            + json.dumps(config, indent=2, ensure_ascii=False) + "\n")


# ------------------------------------------------------------ raíz de imagen

def preparar_raiz(raiz: pathlib.Path, dir_repo: str) -> None:
    """Los puntos de montaje que la caja de adentro necesita en la raíz (que se
    monta de solo lectura: no se pueden crear después)."""
    for d in (*PUNTOS_MONTAJE, dir_repo.lstrip("/")):
        (raiz / d).mkdir(parents=True, exist_ok=True)
    marca = raiz / OPENCODE_DENTRO.lstrip("/")
    if marca.is_dir():
        marca.rmdir()
    marca.touch(exist_ok=True)


def comando_imagen(t: dict, raiz: pathlib.Path, sesion: pathlib.Path,
                   red: pathlib.Path, puerto: int, argv: list[str],
                   datos: pathlib.Path | None) -> list[str]:
    d = t["origen"]["dir"]
    env = {**FJ.entorno_imagen(raiz), **oq.entorno_caja(puerto),
           "SHELL": "/bin/bash", "TMPDIR": "/tmp", "PYTHONDONTWRITEBYTECODE": "1",
           "GOCACHE": "/tmp/gocache", "GOTOOLCHAIN": "local", "GOPROXY": "off"}
    env["PATH"] = str(pathlib.Path(OPENCODE_DENTRO).parent) + ":" + \
        FJ.entorno_imagen(raiz)["PATH"]
    adentro = FJ.caja_imagen(
        pathlib.Path(RAIZ_FUERA), [OPENCODE_DENTRO, *argv[1:]],
        [(oq.CAJA, oq.CAJA), (f"{oq.CAJA}/repo", d)], env, d,
        ro_binds=[(str(oq.OPENCODE), OPENCODE_DENTRO), *FJ.montar_ro(raiz)],
        red=True, scope=False)
    adentro[0] = shutil.which("bwrap") or "bwrap"
    dentro = [sys.executable, "-I", str(oq.AQUI / "opencode_red.py"), "dentro",
              f"{oq.RED}/s", str(puerto), "--", *adentro]
    import pensar_caja

    return pensar_caja.armar(dentro, [(sesion, oq.CAJA), (red, oq.RED),
                                      (raiz, RAIZ_FUERA)], datos,
                             memoria=oq.MEMORIA_CAJA, procesos=oq.PROCESOS_CAJA,
                             chdir=oq.CAJA, tapar=oq.TAPAR,
                             entorno=oq.entorno_caja(puerto))


# ------------------------------------------------------------ un intento

def extraer_parche(carpeta: pathlib.Path) -> str:
    """``git diff --binary`` del repo del agente contra el commit de partida, con el
    ``base.git`` guardado afuera de la caja y un índice propio."""
    base, repo = carpeta / "base.git", carpeta / "sesion" / "repo"
    indice = carpeta / ".indice"
    extra = {"GIT_INDEX_FILE": str(indice)}
    g = ["--git-dir", str(base), "--work-tree", str(repo)]
    try:
        FT.git_seguro([*g, "read-tree", "HEAD"], carpeta, extra=extra)
        FT.git_seguro([*g, "add", "-A"], carpeta, extra=extra)
        r = FT.git_seguro([*g, "diff", "--cached", "--binary", "--no-ext-diff",
                           "--no-textconv", "--no-color", "--no-renames", "HEAD"],
                          carpeta, extra=extra)
    finally:
        indice.unlink(missing_ok=True)
    return r.stdout.decode("utf-8", errors="replace")


def contar(pedidos: list[dict]) -> dict:
    chat = [r for r in pedidos if str(r.get("ruta", "")).endswith("/chat/completions")]
    principal = J.sistema(chat[0].get("pedido")) if chat else None
    tok = sum(((r.get("respuesta") or {}).get("usage") or {}).get(
        "completion_tokens") or 0 for r in chat)
    return {"pedidos": len(chat),
            "turnos_principal": sum(J.sistema(r.get("pedido")) == principal
                                    for r in chat),
            "tokens_generados": tok}


def comando_continuar(agente: str, modelo: str, sesion_id: str, mensaje: str
                      ) -> list[str]:
    """``opencode run`` que sigue la sesión ``sesion_id`` (guardada en el
    ``XDG_DATA_HOME`` de la carpeta de la sesión: no hace falta red)."""
    return [str(oq.OPENCODE), "run", "--standalone", "--format", "json",
            "--agent", agente, "-m", modelo, "--auto", "--session", sesion_id,
            mensaje]


def sesion_de(eventos: pathlib.Path) -> str | None:
    """El ``sessionID`` del primer evento de ``opencode run --format json``."""
    for e in leer_jsonl(eventos):
        if isinstance(e.get("sessionID"), str):
            return e["sessionID"]
    return None


def _ronda(t: dict, carpeta: pathlib.Path, raiz: pathlib.Path | None,
           argv: list[str], destino: str, puerto: int,
           datos: pathlib.Path | None, tope: float) -> int | None:
    """Una corrida de opencode en la caja; agrega a ``pedidos.jsonl``,
    ``events.jsonl`` y ``stderr.log``. El código, o None si pasó ``tope``."""
    sesion = carpeta / "sesion"
    red = pathlib.Path(tempfile.mkdtemp(prefix="fab_"))
    try:
        cmd = (oq.comando_caja(sesion, red, puerto, argv, datos) if raiz is None
               else comando_imagen(t, raiz, sesion, red, puerto, argv, datos))
        with Grabador(str(red / "s"), destino, str(carpeta / "pedidos.jsonl")), \
                open(carpeta / "events.jsonl", "a") as out, \
                open(carpeta / "stderr.log", "a") as err:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=err, start_new_session=True)
            try:
                return proc.wait(timeout=max(1.0, tope))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return None
    finally:
        shutil.rmtree(red, ignore_errors=True)


def _sesion_juzgada(carpeta: pathlib.Path, datos: pathlib.Path | None
                    ) -> tuple[dict, list[dict]]:
    pedidos = leer_jsonl(carpeta / "pedidos.jsonl")
    sesion_j = J.juzgar(leer_jsonl(carpeta / "events.jsonl"), pedidos,
                        oq.id_control(datos))
    (carpeta / "sesion.json").write_text(json.dumps(sesion_j, indent=1,
                                                    ensure_ascii=False))
    (carpeta / "parche.diff").write_text(extraer_parche(carpeta), encoding="utf-8")
    return sesion_j, pedidos


def correr_intento(t: dict, carpeta: pathlib.Path, config: dict, destino: str,
                   p: Parametros, rep: int, modelo: str,
                   imagenes: pathlib.Path | None = None,
                   datos: pathlib.Path | None = None, puerto: int = oq.PUERTO,
                   juzgar: bool = False) -> dict:
    """Un intento de ``t`` en ``carpeta`` (que no tiene que existir). Con un arnés
    de rondas, el juez decide después de cada ronda (``juicio_rN.json``) y la
    sesión sigue hasta resolver, ``tope_rondas`` o ``tope_tiempo_total``."""
    arnes = ARNESES[p.arnes](p)
    semilla = p.semilla + rep
    carpeta.mkdir(parents=True)
    sesion = carpeta / "sesion"
    texto = texto_intento(arnes.config(config, p, semilla), p, semilla)
    oq.preparar_sesion(sesion, texto, con_repo=False)
    commit = FT.armar_estado(t, sesion / "repo", "agente", imagenes)
    shutil.copytree(sesion / "repo" / ".git", carpeta / "base.git", symlinks=True)
    raiz = FT.raiz_de(t, imagenes or pathlib.Path("/nonexistent"))
    if raiz is not None:
        preparar_raiz(raiz, t["origen"]["dir"])
    prompt = arnes.prompt(t)
    tope_rondas = max(1, p.tope_rondas) if arnes.rondas else 1
    tope_total = p.tope_tiempo_total or p.tope_tiempo * tope_rondas
    rondas: list[dict] = []
    sid: str | None = None
    juicio: dict | None = None
    t0 = time.time()
    corte = "rondas"
    for ronda in range(1, tope_rondas + 1):
        queda = tope_total - (time.time() - t0)
        if ronda > 1 and queda <= 0:
            corte = "tiempo"
            break
        argv = (oq.comando_opencode(p.agente, modelo, prompt,
                                    f"fabrica-{t['id']}-r{rep}") if ronda == 1
                else comando_continuar(p.agente, modelo, sid,
                                       arnes.reintento(ronda)))
        r0 = time.time()
        codigo = _ronda(t, carpeta, raiz, argv, destino, puerto, datos,
                        min(p.tope_tiempo, queda))
        sid = sid or sesion_de(carpeta / "events.jsonl")
        r = {"ronda": ronda, "codigo": codigo,
             "segundos": round(time.time() - r0, 1)}
        _sesion_juzgada(carpeta, datos)
        if arnes.rondas or juzgar:
            juicio = FJ.juzgar_intento(t, carpeta, imagenes, datos)
            shutil.copy(carpeta / "juicio.json", carpeta / f"juicio_r{ronda}.json")
            r.update(resuelta=juicio["resuelta"], motivo=juicio["motivo"])
        rondas.append(r)
        if not arnes.rondas:
            corte = "una_ronda"
            break
        if juicio["resuelta"]:
            corte = "resuelta"
            break
        if sid is None:
            corte = "sin_sesion"
            break
    segundos = time.time() - t0
    sesion_j, pedidos = _sesion_juzgada(carpeta, datos)
    parche = (carpeta / "parche.diff").read_text(encoding="utf-8")
    cuenta = contar(pedidos)
    codigo = rondas[-1]["codigo"]
    info = {"tarea": t["id"], "tarea_huella": FT.huella(t), "intento": carpeta.name,
            "parametros": asdict(p), "semilla": semilla, "arnes": arnes.nombre,
            "guia": arnes.guia(t) is not None, "plan": p.plan, "origen": p.origen,
            "arnes_origen": p.arnes_origen,
            "control_arnes": arnes.control(), "modelo": modelo, "commit": commit,
            "sesion_opencode": sid, "codigo": codigo,
            "tope_tiempo": any(x["codigo"] is None for x in rondas),
            "segundos": round(segundos, 1), **cuenta,
            "tope_turnos": bool(p.tope_turnos)
            and cuenta["turnos_principal"] >= p.tope_turnos,
            "parche_lineas": parche.count("\n"),
            "rotas": len(sesion_j["rotas"]), "loops": len(sesion_j["loops"]),
            "fugas": len(sesion_j["fugas"]),
            "rondas": len(rondas), "tope_rondas": tope_rondas, "corte": corte,
            "ronda_resuelta": next((x["ronda"] for x in rondas if x.get("resuelta")),
                                   None),
            "detalle_rondas": rondas}
    (carpeta / "intento.json").write_text(json.dumps(info, indent=1,
                                                     ensure_ascii=False))
    if juicio is not None:
        info["juicio"] = juicio
    return info


def fila_intento(i: dict) -> str:
    j = i.get("juicio")
    rondas = ""
    if i.get("tope_rondas", 1) > 1:
        rondas = (f", rondas {i['rondas']}/{i['tope_rondas']} (resolvió en "
                  f"{i['ronda_resuelta'] or '-'}; corte {i.get('corte')})")
    return (f"fila fabrica intento {i['tarea']} {i['intento']} "
            f"{'ok ' if i['codigo'] == 0 else 'MAL'} {i.get('arnes', 'normal')} "
            f"código {i['codigo']}{rondas}, "
            f"{i['pedidos']} pedidos ({i['turnos_principal']} del principal), "
            f"{i['tokens_generados']} tokens, parche {i['parche_lineas']} líneas, "
            f"rotas {i['rotas']}, loops {i['loops']}, fugas {i['fugas']}, "
            f"{i['segundos']:.0f} s"
            + (" (tope de tiempo)" if i["tope_tiempo"] else "")
            + (" (tope de turnos)" if i["tope_turnos"] else "")
            + (f"; juicio {'resuelta' if j['resuelta'] else 'NO'} {j['motivo']}"
               if j else ""))


def correr_tareas(tareas: list[dict], carpeta: pathlib.Path, config: dict,
                  destino: str, p: Parametros, intentos: int, modelo: str,
                  imagenes: pathlib.Path | None, datos: pathlib.Path | None,
                  panel=None, juzgar: bool = False) -> list[dict]:
    out = []
    for t in tareas:
        for rep in range(intentos):
            dest = carpeta / "intentos" / t["id"] / f"r{rep:02d}"
            if (dest / "intento.json").is_file():
                info = json.loads((dest / "intento.json").read_text())
                if panel:
                    panel.anotar(f"intento     ok  {t['id']} r{rep:02d} ya estaba")
                out.append(info)
                continue
            shutil.rmtree(dest, ignore_errors=True)
            if panel:
                panel.etapa(f"{t['id']} r{rep:02d}", p.tope_tiempo + 120)
            info = correr_intento(t, dest, config, destino, p, rep, modelo,
                                  imagenes, datos, juzgar=juzgar)
            out.append(info)
            fila = fila_intento(info)
            if panel:
                panel.anotar(fila[len("fila "):])
            else:
                print(fila, flush=True)
    return out


# ------------------------------------------------------------ exportar imagen

def _libre_gb(ruta: pathlib.Path) -> float:
    return shutil.disk_usage(ruta).free / 1e9


def exportar_imagen(imagen: str, imagenes: pathlib.Path, min_libre: float) -> str:
    """Raíz de ``imagen`` (ya bajada) en ``imagenes/NOMBRE/rootfs`` con
    ``imagen.json``; no baja nada. Devuelve la fila."""
    destino = imagenes / FT.nombre_imagen(imagen)
    if (destino / "imagen.json").is_file():
        return f"fila fabrica imagen ok  {imagen} ya exportada en {destino}"
    r = subprocess.run(["docker", "image", "inspect", imagen], capture_output=True,
                       text=True, timeout=120)
    if r.returncode:
        raise SystemExit(f"{imagen} no está bajada: bajarla es decisión del dueño "
                         f"(docker pull {imagen})")
    meta = json.loads(r.stdout)[0]
    tam = float(meta.get("Size") or 0) / 1e9
    destino.mkdir(parents=True, exist_ok=True)
    if _libre_gb(destino) - 1.2 * tam < min_libre:
        raise SystemExit(f"quedarían {_libre_gb(destino) - 1.2 * tam:.0f} GB libres "
                         f"(mínimo {min_libre:.0f}): no se exporta")
    rootfs = destino / "rootfs"
    rootfs.mkdir(exist_ok=True)
    cid = subprocess.run(["docker", "create", imagen, "true"], capture_output=True,
                         text=True, check=True, timeout=600).stdout.strip()
    try:
        exp = subprocess.Popen(["docker", "export", cid], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "--no-same-owner", "--exclude=dev/*",
                        "-C", str(rootfs)], stdin=exp.stdout, check=True)
        exp.stdout.close()
        if exp.wait():
            raise SystemExit(f"docker export {cid}: código {exp.returncode}")
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=300)
    cfg = meta.get("Config") or {}
    (destino / "imagen.json").write_text(json.dumps(
        {"imagen": imagen, "id": meta.get("Id"), "env": cfg.get("Env") or [],
         "workdir": cfg.get("WorkingDir"), "tamano_gb": round(tam, 2)}, indent=1))
    preparar_raiz(rootfs, FT.DIR_IMAGEN)
    return (f"fila fabrica imagen ok  {imagen} en {rootfs} ({tam:.1f} GB la imagen; "
            f"libres {_libre_gb(destino):.0f} GB)")


# ------------------------------------------------------------ correr (con candado)

def parametros_de(a) -> Parametros:
    return Parametros(agente=a.agente, tope_tiempo=a.tope_tiempo,
                      tope_turnos=a.tope_turnos, muestreo=a.muestreo,
                      temperatura=a.temperatura, presencia=a.presencia,
                      semilla=a.semilla, arnes=a.arnes, variante_config=a.variante,
                      servido=a.servido, tope_rondas=a.tope_rondas,
                      tope_tiempo_total=a.tope_tiempo_total)


@contextlib.contextmanager
def servidor(a, datos: pathlib.Path, panel, carpeta: pathlib.Path):
    """La config derivada del intento y el servidor arriba (lo levanta, o usa el
    que está con ``--ya-arriba``) con la caja probada; da (config, modelo) y lo
    baja al salir."""
    import llaves_q4
    import pruebas_q4
    from panel_q4 import bajar
    from pruebas_q4 import Servidor, levantar, ultimo_error

    version = oq.version_opencode()
    panel.anotar(f"opencode     {'ok ' if version else 'MAL'} {version}")
    if not version:
        raise SystemExit(f"sin opencode en {oq.OPENCODE}")
    texto, informe = oq.escribir_config(
        a.origen, carpeta / "opencode.jsonc", oq.PUERTO, a.servido, a.muestreo,
        temperatura=a.temperatura, presencia=a.presencia, variante=a.variante)
    config = json.loads(oq.sin_comentarios(texto))
    modelo = oq.modelo_del_agente(config, a.agente)
    for f in oq.filas_config(informe, carpeta):
        panel.anotar(f)
    s = Servidor(a.url, panel)
    registro = carpeta / "servidor.log"
    proc = None
    try:
        if a.ya_arriba:
            if not s.arriba():
                raise SystemExit(f"--ya-arriba y no hay servidor en {a.url}")
        else:
            if s.arriba():
                raise SystemExit(f"ya hay un servidor en {a.url}")
            llaves_q4.revisar_ram(panel)
            proc = levantar(a.modo, registro, s, a.carga,
                            oq.extra_servidor(a.parser, a.reasoning_parser))
            llaves_q4.revisar(a, vars(pruebas_q4), registro, panel, datos)
        ids = oq.modelos_servidos(a.url)
        panel.anotar(f"servido      {'ok ' if a.servido in ids else 'MAL'} {ids}")
        if a.servido not in ids:
            raise SystemExit(f"el servidor no sirve {a.servido}")
        panel.etapa("caja", 120)
        ok, detalle = oq.sondear_red(carpeta, a.url, a.servido, datos)
        panel.anotar(f"caja red     {'ok ' if ok else 'MAL'} {detalle}")
        if not ok:
            raise SystemExit("la caja no aísla o no llega")
        yield config, modelo
    except BaseException as e:
        motivo = (str(e).strip().splitlines() or [type(e).__name__])[0]
        panel.anotar(f"fallo        MAL {motivo[:120]}"
                     + (f" | servidor: {ultimo_error(registro)}" if proc else ""))
        raise
    finally:
        if proc is not None:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)


def correr(a, datos: pathlib.Path, panel, nombre: str) -> None:
    carpeta = datos / "t" / "fabrica" / nombre
    tareas = FT.elegir(FT.cargar(a.tareas), a.ids)
    FT.escribir(FT.cargar(a.tareas), carpeta / "tareas.json")
    panel.anotar(f"tareas       ok  {len(tareas)} de {a.tareas} (copia en "
                 f"{carpeta / 'tareas.json'})")
    with servidor(a, datos, panel, carpeta) as (config, modelo):
        infos = correr_tareas(tareas, carpeta, config, a.url, parametros_de(a),
                              a.intentos, modelo,
                              datos / "t" / "fabrica" / "imagenes", datos, panel,
                              a.juzgar)
    juzgadas = [i for i in infos if i.get("juicio")]
    panel.anotar(f"intentos     ok  {len(infos)}; código 0 "
                 f"{sum(i['codigo'] == 0 for i in infos)}; resueltas "
                 f"{sum(i['juicio']['resuelta'] for i in juzgadas)}/"
                 f"{len(juzgadas)} juzgadas; en {carpeta / 'intentos'}")


def opciones_servidor(m, modo_posicional: bool = True) -> None:
    """Las opciones de ``correr`` que arman la config y el servidor (también las
    usa fabrica_rsr_q4.py, con ``--modo``)."""
    if modo_posicional:
        m.add_argument("modo", help="base o dflash, como pruebas_q4.py")
    else:
        m.add_argument("--modo", default="base", help="base o dflash")
    m.add_argument("--semilla", type=int, default=SEMILLA)
    m.add_argument("--agente", default="build")
    m.add_argument("--tope-tiempo", type=float, default=oq.TOPE_SESION,
                   help="segundos por ronda de opencode")
    m.add_argument("--tope-turnos", type=int, default=TOPE_TURNOS,
                   help="steps del agente inicial; 0 deja el de la config")
    m.add_argument("--tope-rondas", type=int, default=3,
                   help="rondas del arnés reintento (los demás hacen una)")
    m.add_argument("--tope-tiempo-total", type=float,
                   help="segundos por intento con todas sus rondas (por defecto "
                        "tope-tiempo por tope-rondas)")
    m.add_argument("--muestreo", choices=oq.MUESTREOS, default="dueño")
    m.add_argument("--temperatura", type=float)
    m.add_argument("--presencia", type=float)
    m.add_argument("--variante", choices=oq.VARIANTES, default="dueño")
    m.add_argument("--servido", default=oq.SERVIDO)
    m.add_argument("--origen", type=pathlib.Path, default=oq.ORIGEN)
    m.add_argument("--url", default=f"http://127.0.0.1:{oq.PUERTO}")
    m.add_argument("--ya-arriba", action="store_true")
    m.add_argument("--parser", choices=oq.PARSERS, default="qwen4")
    m.add_argument("--reasoning-parser", choices=oq.REASONING, default="qwen4")
    m.add_argument("--carga", type=float, default=420)
    m.add_argument("--fondo", action="store_true")


def con_candado(a, datos: pathlib.Path, nombre: str, registro: pathlib.Path,
                hacer) -> None:
    """``hacer(panel)`` al fondo, con el candado de la placa y las llaves, como
    opencode_q4.py."""
    import candado_gpu
    import llaves_q4
    from panel_q4 import Panel, al_fondo

    if a.muestreo == "dueno":
        a.muestreo = "dueño"
    if os.environ.get("Q4_LANZAR_FONDO") == "1":
        raise SystemExit("va con su propio --fondo, no por lanzar_q4.py")
    registro.parent.mkdir(parents=True, exist_ok=True)
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    al_fondo(registro)
    panel = Panel(nombre, registro)
    try:
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        if not a.ya_arriba:
            llaves_q4.revisar_vllm(panel)
        espera = candado_gpu.espera_de_cola()
        if candado_gpu.tomar_en_panel(panel, nombre, espera):
            llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        if not a.ya_arriba:
            candado_gpu.revisar_placas(panel, espera=min(espera, 120))
        llaves_q4.prender(a, ya_arriba=a.ya_arriba, datos=datos)
        hacer(panel)
    finally:
        panel.cerrar()


def main() -> None:
    import candado_gpu
    import llaves_q4

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    m = sub.add_parser("correr")
    opciones_servidor(m)
    m.add_argument("--tareas", type=pathlib.Path, required=True)
    m.add_argument("--ids")
    m.add_argument("--nombre")
    m.add_argument("--intentos", type=int, default=1)
    m.add_argument("--arnes", choices=sorted(set(ARNESES) - {"guiado"}),
                   default="normal", help="guiado va por fabrica_rsr_q4.py")
    m.add_argument("--juzgar", action="store_true")
    llaves_q4.agregar(m)
    e = sub.add_parser("exportar-imagen")
    e.add_argument("imagen")
    e.add_argument("--min-libre", type=float, default=MIN_LIBRE_GB)
    a = ap.parse_args()
    datos = candado_gpu.datos()
    if a.que == "exportar-imagen":
        print(exportar_imagen(a.imagen, datos / "t" / "fabrica" / "imagenes",
                              a.min_libre), flush=True)
        return
    llaves_q4.aplicar_candidata(a, datos)
    nombre = a.nombre or (llaves_q4.configuracion(a) + f"+fabrica-{a.tareas.stem}"
                          + (f"+{a.arnes}" if a.arnes != "normal" else ""))
    registro = datos / "t" / "fabrica" / nombre / f"avance_{nombre}.log"
    con_candado(a, datos, f"fabrica-{nombre}", registro,
                lambda panel: correr(a, datos, panel, nombre))


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
