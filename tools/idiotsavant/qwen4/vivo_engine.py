"""El engine de prueba del borrador vivo (``qwen4-35b-borradorvivo`` del orquestador,
BORRADOR_VIVO.md seccion 6) como prueba del panel.

    lanzar_q4.py herramienta vivo_engine --fondo --tope 3600 -- subir
    lanzar_q4.py herramienta vivo_engine --fondo -- seguir
    lanzar_q4.py herramienta vivo_engine --fondo -- bajar
    lanzar_q4.py herramienta vivo_engine --fondo -- comprobar [--captura-minutos 4]
        [--nivel 1] [--nivel2-minutos 1]
    lanzar_q4.py herramienta vivo_engine --fondo -- carga --minutos 5 [--etiqueta X]
        [--captura 0|1|2]

Panel propio (``vivo_engine MODO``, registro ``datos/t/vivo_engine/``), etapas con
tope y filas ``ok``/``MAL`` con la cifra que lo prueba.

* ``subir``: toma el candado de la placa (``datos/t/gpu.lock``), ``ai up qwen4
  35b-borradorvivo`` y sigue el arranque como ``seguir``.
* ``seguir``: sobre el contenedor que ya arranca o esta arriba (toma el candado si esta
  libre): lee ``docker logs`` cada 10 s; etapas carga de pesos, compilacion
  (torch.compile), grafos CUDA y sano; filas con segundos y GiB de cada fase, KV, las
  lineas ``[Q4 VIVO] dispositivo`` de los dos rangos y ``[Q4 VIVO] rutas``. Si el
  contenedor muere o aparece un Traceback que no es un aviso: fila MAL con el error.
  El registro del contenedor (con la clave tapada) queda en ``datos/t/adj/``. Sano,
  deja un proceso ``guardia`` (su propio panel) con el candado tomado mientras el
  contenedor siga corriendo: el candado dice que las placas estan ocupadas y lo del
  panel que carga el modelo hace cola.
* ``bajar``: ``ai down qwen4 35b-borradorvivo``; fila cuando el contenedor ya no esta
  y el candado quedo libre.
* ``comprobar``: chat, razonamiento y herramienta (``vivo_carga.py``); /metrics (19
  familias, ``info``, sumas contra ``spec_decode``); captura: iniciar (``--nivel``),
  carga de ``--captura-minutos``, filas, cola y descartes, parar, y la revision de la
  corrida (``vivo_revisar_corrida.py``); con ``--nivel2-minutos`` lo mismo en nivel 2.
* ``carga``: ``--minutos`` de pedidos variados (para el tablero); con ``--captura N``
  la captura prendida en nivel N mientras dura (y apagada al final). Filas por caso
  (tok/s, tokens por paso) y por tramo (aceptados por paso).
* ``opencode``: una sesion real de agente. ``opencode run`` sin interfaz con
  ``--agente`` (``build_high`` de la config de opencode del usuario: su modelo y su
  URL, que con produccion abajo llega a este engine; la herramienta no lee esa
  config) y ``--pedido`` (por defecto un RPG de consola) en una carpeta nueva y vacia
  ``datos/t/borrador_vivo/opencode/<sello>/trabajo``; a los ``--minutos`` se corta el
  grupo del proceso (SIGTERM, SIGKILL a los 15 s). Con ``--captura N`` la captura
  prendida mientras dura. Fila por minuto (pedidos, tokens, tok/s, aceptados por paso
  por tramo y grupo, de /metrics) y al final totales, aceptacion por posicion, filas
  y descartes de la captura, sumas contra ``spec_decode``, tamano de la corrida y los
  archivos que dejo (lineas; los ``.py`` con ``py_compile``, sin ejecutarlos).

La clave de la API se lee del ``.env`` de la carpeta del compose y no se imprime. Ni
esta herramienta ni sus hijos usan la placa: los pedidos son HTTP.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import candado_gpu  # noqa: E402
import vivo_carga  # noqa: E402
from panel_q4 import Panel, mmss, principal  # noqa: E402

CONTENEDOR = "qwen4-35b-borradorvivo"
ENGINE = ["qwen4", "35b-borradorvivo"]
COMPOSE = pathlib.Path("/home/usuario/Proyectos/ai/conf/engines/qwen4-35b-borradorvivo")
URL = "http://127.0.0.1:8360"
SALIDA = candado_gpu.datos() / "t" / "vivo_engine"
ADJ = candado_gpu.datos() / "t" / "adj"
NOMBRE_CANDADO = f"vivo_engine {CONTENEDOR} (engine de prueba arriba)"
TOPE_ARRANQUE = 1800.0
FATAL = re.compile(r"Traceback|EngineCore failed|RuntimeError|CUDA error|out of memory")


def ai() -> str:
    return shutil.which("ai") or str(pathlib.Path.home() / ".local/bin/ai")


def clave() -> str:
    return vivo_carga.leer_clave(COMPOSE / ".env")


def estado() -> tuple[str, str] | None:
    """(estado, salud) del contenedor, o None si no existe."""
    r = subprocess.run(
        ["docker", "inspect", "-f",
         "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}",
         CONTENEDOR], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    partes = r.stdout.split()
    return partes[0], (partes[1] if len(partes) > 1 else "")


def registro_contenedor() -> str:
    r = subprocess.run(["docker", "logs", "-t", CONTENEDOR], capture_output=True,
                       text=True, errors="replace")
    return r.stdout + r.stderr


def tapar(texto: str) -> str:
    try:
        k = clave()
    except (OSError, SystemExit):
        return texto
    return texto.replace(k, "***") if k else texto


def guardar_adjunto(texto: str, nombre: str) -> pathlib.Path:
    ADJ.mkdir(parents=True, exist_ok=True)
    ruta = ADJ / f"{nombre}_{time.strftime('%Y%m%d-%H%M%S')}.log"
    ruta.write_text(tapar(texto))
    return ruta


def fatales(texto: str) -> list[str]:
    """Lineas de error que no son avisos (los Traceback de ``import_utils`` van como
    WARNING y no cortan)."""
    return [x for x in texto.splitlines()
            if FATAL.search(x) and " WARNING " not in x and "warn(" not in x]


def ultimas(texto: str, n: int = 6) -> str:
    utiles = [x for x in texto.splitlines() if x.strip()]
    return " | ".join(x[-200:] for x in utiles[-n:])


# --- candado y guardia --------------------------------------------------------------


def tomar_candado(p: Panel) -> None:
    dueno = candado_gpu.quien()
    if dueno is not None and "guardia" in dueno and CONTENEDOR in dueno:
        p.anotar(f"candado      ok  ya lo tiene la guardia del engine: {dueno}")
        return
    if dueno is not None:
        p.anotar(f"candado      MAL la placa la tiene {dueno}")
        raise SystemExit(f"la placa la tiene {dueno}")
    candado_gpu.tomar(f"vivo_engine arranque {CONTENEDOR}")
    p.anotar(f"candado      ok  {candado_gpu.ruta()} tomado para el arranque")


def lanzar_guardia(p: Panel) -> None:
    """Suelta el candado del arranque y deja la guardia (proceso aparte) con el."""
    dueno = candado_gpu.quien()
    if dueno is not None and "guardia" in dueno:
        p.anotar(f"guardia      ok  ya estaba: {dueno}")
        return
    candado_gpu.soltar()
    SALIDA.mkdir(parents=True, exist_ok=True)
    salida = SALIDA / "guardia.salida"
    with salida.open("a") as f:
        proc = subprocess.Popen([sys.executable, str(pathlib.Path(__file__)),
                                 "guardia"], stdout=f, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(30):
        time.sleep(1)
        dueno = candado_gpu.quien()
        if dueno is not None and "guardia" in dueno:
            p.anotar(f"guardia      ok  pid {proc.pid} con el candado: {dueno}")
            return
    p.anotar(f"guardia      MAL no tomo el candado en 30 s (pid {proc.pid}, "
             f"salida {salida})")
    raise SystemExit("la guardia no tomo el candado")


def guardia(_: argparse.Namespace) -> None:
    p = Panel("vivo_engine guardia", SALIDA / "avance_guardia.log")
    try:
        candado_gpu.tomar(f"vivo_engine guardia {CONTENEDOR} (engine de prueba "
                          "arriba)")
    except candado_gpu.Ocupado as e:
        p.anotar(f"candado      MAL lo tiene {e.dueno}")
        p.cerrar()
        raise SystemExit(1) from None
    p.anotar(f"candado      ok  placas ocupadas por {CONTENEDOR} mientras corra")
    p.etapa("engine arriba (guardia)", None)
    salud_antes = None
    try:
        while True:
            e = estado()
            if e is None or e[0] != "running":
                p.anotar(f"engine       ok  {CONTENEDOR} ya no corre "
                         f"({e[0] if e else 'no existe'}): se suelta el candado")
                return
            if e[1] != salud_antes:
                p.anotar(f"salud        {'ok ' if e[1] == 'healthy' else '···'} "
                         f"{e[1] or '-'}")
                salud_antes = e[1]
            time.sleep(20)
    finally:
        candado_gpu.soltar()
        p.cerrar()


# --- arranque -------------------------------------------------------------------------


def _t(linea: str) -> float | None:
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)", linea)
    if not m:
        return None
    return time.mktime(time.strptime(m.group(1)[:19], "%Y-%m-%dT%H:%M:%S"))


def fases(texto: str) -> dict:
    """Lo que ya paso en el registro del contenedor."""
    lineas = texto.splitlines()

    def todas(patron: str) -> list[tuple[float | None, re.Match]]:
        out = []
        for x in lineas:
            m = re.search(patron, x)
            if m:
                out.append((_t(x), m))
        return out

    return {
        "inicio": _t(lineas[0]) if lineas else None,
        "pesos": todas(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds"),
        "compile": todas(r"torch\.compile took ([\d.]+) s in total"),
        "grafos": todas(r"Graph capturing finished in (\d+) secs, took ([\d.]+) GiB"),
        "kv": todas(r"Available KV cache memory: ([\d.]+) GiB"),
        "kv_tokens": todas(r"GPU KV cache size: ([\d,]+) tokens"),
        "vivo": todas(r"\[Q4 VIVO\] dispositivo (\S+): instalado; rango (\d+), "
                      r"control (\d+) %, captura nivel (\d+), corrida ([^,\s]+)"
                      r"(?:, planificacion (\w+))?"),
        "rutas": todas(r"\[Q4 VIVO\] rutas: (.*)$"),
        "arriba": todas(r"Application startup complete"),
    }


def seguir_arranque(p: Panel) -> None:
    t0 = time.time()
    hechas: set[str] = set()
    orden = [("pesos", "carga de pesos", 900), ("compile", "torch.compile", 1200),
             ("grafos", "grafos CUDA", 600), ("arriba", "API arriba", 300),
             ("sano", "sano (healthcheck)", 600)]
    p.etapa(orden[0][1], orden[0][2])
    while True:
        e = estado()
        texto = registro_contenedor() if e is not None else ""
        malas = fatales(texto)
        if e is None or e[0] != "running" or malas:
            adj = guardar_adjunto(texto, "vivo_engine_contenedor")
            motivo = (malas[0][-220:] if malas else
                      f"contenedor {e[0] if e else 'no existe'}")
            p.anotar(f"arranque     MAL {motivo} | ultimas: {ultimas(texto)[-400:]}")
            p.anotar(f"adjunto      {adj}")
            raise SystemExit(f"el arranque fallo: {motivo}")
        f = fases(texto)
        rangos = len({m.group(2) for _, m in f["vivo"]})
        listo = {
            "pesos": len(f["pesos"]) >= 2,
            "compile": len(f["compile"]) >= 1 and len(f["grafos"]) >= 1,
            # modelo y borrador en cada rango (4 lineas); con la API arriba ya
            # terminaron todas. Con 2 la fila salia antes de las del borrador.
            "grafos": ((len(f["grafos"]) >= 4 or bool(f["arriba"]))
                       and len(f["kv_tokens"]) >= 1),
            "arriba": bool(f["arriba"]),
            "sano": e[1] == "healthy",
        }
        for i, (k, nombre, _) in enumerate(orden):
            if k in hechas or not listo[k]:
                continue
            if any(o[0] not in hechas for o in orden[:i]):
                break
            hechas.add(k)
            if k == "pesos":
                gib = [float(m.group(1)) for _, m in f["pesos"]]
                seg = [float(m.group(2)) for _, m in f["pesos"]]
                p.anotar(f"pesos        ok  {len(gib)} rangos: {gib} GiB en {seg} s")
                ok = rangos == 2
                p.anotar(f"vivo         {'ok ' if ok else 'MAL'} "
                         + "; ".join(f"dispositivo {m.group(1)} rango {m.group(2)} "
                                     f"control {m.group(3)} % captura {m.group(4)}"
                                     f" planificacion {m.group(6) or '?'}"
                                     for _, m in f["vivo"])
                         + (f"; corrida {f['vivo'][0][1].group(5)}" if f["vivo"]
                            else ""))
                if not ok:
                    raise SystemExit("faltan lineas [Q4 VIVO] dispositivo")
            elif k == "compile":
                seg = [float(m.group(1)) for _, m in f["compile"]]
                p.anotar(f"compilacion  ok  torch.compile {len(seg)} veces, "
                         f"{sum(seg):.1f} s en el rango que escribe ({seg}); sin "
                         "lineas de PTX en el registro"
                         if not re.search(r"PTX", texto) else
                         f"compilacion  ok  torch.compile {sum(seg):.1f} s; PTX en el "
                         "registro")
            elif k == "grafos":
                g = [(int(m.group(1)), float(m.group(2))) for _, m in f["grafos"]]
                kv = [float(m.group(1)) for _, m in f["kv"]]
                tok = f["kv_tokens"][-1][1].group(1)
                p.anotar(f"grafos       ok  {len(g)} capturas (s, GiB) {g}; KV {kv} "
                         f"GiB, {tok} tokens")
            elif k == "arriba":
                ok = bool(f["rutas"])
                rutas = f["rutas"][0][1].group(1) if ok else "sin [Q4 VIVO] rutas"
                p.anotar(f"rutas        {'ok ' if ok else 'MAL'} {rutas}")
                if not ok:
                    raise SystemExit("sin la linea [Q4 VIVO] rutas")
            elif k == "sano":
                ini, api = f["inicio"], f["arriba"][0][0]
                desde = (f"API arriba a los {mmss(api - ini)} de la primera linea del "
                         "contenedor" if ini and api else "sin hora en el registro")
                p.anotar(f"sano         ok  healthcheck healthy; {desde}")
            sig = next((o for o in orden if o[0] not in hechas), None)
            if sig is not None:
                p.etapa(sig[1], sig[2])
        if "sano" in hechas:
            break
        if time.time() - t0 > TOPE_ARRANQUE:
            raise SystemExit(f"el arranque paso el tope de {mmss(TOPE_ARRANQUE)}")
        time.sleep(10)
    adj = guardar_adjunto(registro_contenedor(), "vivo_engine_contenedor")
    p.anotar(f"adjunto      {adj} (clave tapada)")


def subir(a: argparse.Namespace, p: Panel) -> None:
    if estado() is not None:
        p.anotar(f"subir        MAL el contenedor {CONTENEDOR} ya existe: seguir o "
                 "bajar")
        raise SystemExit("ya existe")
    tomar_candado(p)
    p.etapa("ai up", 300)
    env = dict(os.environ)
    env.pop("Q4_BORRADOR_TOKENS", None)
    if a.tokens:
        env["Q4_BORRADOR_TOKENS"] = str(a.tokens)
    p.anotar(f"tokens       del borrador {a.tokens or 'los del compose (5)'}")
    r = subprocess.run([ai(), "up", *ENGINE], capture_output=True, text=True,
                       timeout=300, cwd="/home/usuario/Proyectos/ai", env=env)
    texto = "\n".join(x for x in (r.stdout + r.stderr).splitlines()
                      if "API Key" not in x)
    adj = guardar_adjunto(texto, "vivo_engine_ai_up")
    ok = r.returncode == 0 and estado() is not None
    p.anotar(f"ai up        {'ok ' if ok else 'MAL'} salida {r.returncode} ({adj})")
    if not ok:
        raise SystemExit("ai up fallo")
    seguir_arranque(p)
    lanzar_guardia(p)


def seguir(a: argparse.Namespace, p: Panel) -> None:
    e = estado()
    if e is None:
        p.anotar(f"seguir       MAL no existe {CONTENEDOR}: subir")
        raise SystemExit("no existe")
    p.anotar(f"contenedor   ok  {CONTENEDOR}: {e[0]} {e[1]}")
    tomar_candado(p)
    seguir_arranque(p)
    lanzar_guardia(p)


def bajar(a: argparse.Namespace, p: Panel) -> None:
    p.etapa("ai down", 300)
    r = subprocess.run([ai(), "down", *ENGINE], capture_output=True, text=True,
                       timeout=300, cwd="/home/usuario/Proyectos/ai")
    adj = guardar_adjunto(r.stdout + r.stderr, "vivo_engine_ai_down")
    p.anotar(f"ai down      {'ok ' if r.returncode == 0 else 'MAL'} salida "
             f"{r.returncode} ({adj})")
    p.etapa("candado libre", 120)
    t0 = time.time()
    while time.time() - t0 < 120:
        if estado() is None and candado_gpu.quien() is None:
            p.anotar(f"bajado       ok  sin contenedor y candado libre en "
                     f"{mmss(time.time() - t0)}")
            return
        time.sleep(5)
    p.anotar(f"bajado       MAL contenedor {estado()}, candado {candado_gpu.quien()}")
    raise SystemExit("no quedo abajo")


# --- contra el engine arriba ----------------------------------------------------------


MIDIENDO = SALIDA / "midiendo.json"


def midiendo_ahora() -> dict | None:
    """La medicion contra el engine en curso (``MIDIENDO`` con un pid vivo) o None.
    Lo lee ``lanzar_q4.py --cpu``: con la guardia en reposo no espera la placa; con
    una medicion en curso, si (para no ensuciar los tok/s)."""
    try:
        m = json.loads(MIDIENDO.read_text())
        os.kill(int(m["pid"]), 0)
        return m
    except (OSError, ValueError, KeyError, TypeError):
        return None


ESPERA_CPU = 1800.0


def corridas_cpu() -> list[str]:
    """Corridas del panel andando con tope de memoria (pytest y herramientas de
    ``lanzar_q4.py``, ``candado_gpu.scopes_con_tope``), menos las de vivo_engine."""
    return [x for x in candado_gpu.scopes_con_tope() if "vivo_engine" not in x]


class Midiendo:
    """Marca ``MIDIENDO`` mientras dura una medicion (``comprobar``, ``carga``,
    ``opencode`` y los modos que la usen) y lo borra al salir."""

    def __init__(self, modo: str, p: Panel) -> None:
        self.modo, self.p = modo, p

    def __enter__(self) -> None:
        SALIDA.mkdir(parents=True, exist_ok=True)
        MIDIENDO.write_text(json.dumps({"modo": self.modo, "pid": os.getpid(),
                                        "desde": time.strftime("%H:%M:%S")}))
        self.p.anotar(f"midiendo     {self.modo}: las pruebas --cpu del panel esperan "
                      "hasta que termine")
        # Las que ya corrian no ven la marca: se espera a que terminen antes de medir.
        t0 = time.time()
        otras = corridas_cpu()
        if not otras:
            self.p.anotar("cpu          ok  ninguna corrida del panel andando: se mide")
            return
        self.p.anotar(f"cpu          ··· {len(otras)} corridas del panel andando, se "
                      f"espera (tope {mmss(ESPERA_CPU)}): " + " | ".join(otras))
        self.p.etapa("esperando corridas --cpu", ESPERA_CPU)
        while otras:
            if time.time() - t0 > ESPERA_CPU:
                MIDIENDO.unlink(missing_ok=True)
                raise SystemExit("no se mide: siguen corridas del panel andando: "
                                 + " | ".join(otras))
            time.sleep(15)
            otras = corridas_cpu()
        self.p.anotar(f"cpu          ok  terminaron a los {mmss(time.time() - t0)}: se "
                      "mide")

    def __exit__(self, *_) -> None:
        try:
            m = json.loads(MIDIENDO.read_text())
            if m.get("pid") == os.getpid():
                MIDIENDO.unlink()
        except (OSError, ValueError):
            pass


def exigir_arriba(p: Panel) -> str:
    e = estado()
    dueno = candado_gpu.quien()
    ok = e is not None and e[0] == "running" and e[1] == "healthy"
    p.anotar(f"engine       {'ok ' if ok else 'MAL'} {CONTENEDOR}: {e}; candado: "
             f"{dueno or 'libre'}")
    if not ok:
        raise SystemExit("el engine de prueba no esta sano")
    return clave()


def http(ruta: str, k: str, cuerpo: dict | None = None) -> dict:
    req = urllib.request.Request(
        URL + ruta, data=None if cuerpo is None else json.dumps(cuerpo).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {k}"},
        method="GET" if cuerpo is None else "POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def captura(p: Panel, k: str, accion: str, nivel: int | None = None) -> dict:
    cuerpo = {"accion": accion, "motivo": "vivo_engine"}
    if nivel:
        cuerpo["nivel"] = nivel
    r = http("/vivo/captura", k, cuerpo)
    despues = [x.get("despues") for x in r.get("resultados", [])]
    p.anotar(f"captura      ok  {accion}{f' nivel {nivel}' if nivel else ''}: "
             f"despues {despues}")
    return r


def rondas(p: Panel, k: str, minutos: float, casos: list[str], etiqueta: str,
           semilla: int = 1234) -> list[dict]:
    """Pedidos uno por vez hasta ``minutos`` (al menos una ronda). Fila por pedido."""
    t_fin = time.time() + 60 * minutos
    out, ronda = [], 0
    while ronda == 0 or time.time() < t_fin:
        for i, caso in enumerate(casos):
            r, motivo = vivo_carga.un_pedido(URL, k, caso, semilla + 100 * ronda + i)
            r["ronda"] = ronda
            out.append(r)
            p.anotar(vivo_carga.texto_pedido(r, motivo, etiqueta))
        ronda += 1
    return out


def anotar_medias(p: Panel, rs: list[dict], etiqueta: str) -> None:
    for caso, fila_ in vivo_carga.medias(rs):
        p.anotar(f"media {etiqueta}: {fila_}")
    for t, fila_ in vivo_carga.por_tramo(rs):
        p.anotar(f"tramo {etiqueta}: {t} {fila_}")


def anotar_cierre(p: Panel, k: str) -> bool:
    """Cuentas de la captura desde el arranque (``/vivo/estado``, rango 0), con la
    captura parada: propuestas copiadas = perdidas antes de la union + recibidas;
    recibidas = unidas (filas al escritor) + descartes de la union + esperando."""
    est = http("/vivo/estado", k)
    c = est.get("cierre") or {}
    ok = bool(c.get("cierra"))
    p.anotar(
        f"cierre       {'ok ' if ok else 'MAL'} propuestas copiadas "
        f"{c.get('lanzadas')} = anillo {c.get('anillo')} + pedido ya terminado "
        f"{c.get('cortado_antes')} + a la union {c.get('recibidas')}; a la union = "
        f"unidas {c.get('unidas')} + sin_verificacion {c.get('sin_verificacion')} + "
        f"cortado {c.get('cortado')} + vencido {c.get('vencido')} + esperando "
        f"{c.get('esperando')}; verificaciones sin su propuesta "
        f"{c.get('verif_sin_propuesta')}; pasos tirados (en vuelo al terminar) "
        f"{est.get('pasos_tirados')}, sin tokens muestreados "
        f"{est.get('pasos_sin_muestra')}")
    return ok


def revisar_corrida(p: Panel, carpeta: str) -> bool:
    p.etapa("revision de la corrida", 600)
    r = subprocess.run([sys.executable, str(AQUI / "vivo_revisar_corrida.py"),
                        carpeta], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    for x in r.stdout.splitlines():
        if x.startswith("fila "):
            p.anotar("corrida      " + x[5:])
    if r.returncode != 0:
        p.anotar(f"corrida      MAL salida {r.returncode}: {ultimas(r.stderr, 3)}")
    return r.returncode == 0


def comprobar(a: argparse.Namespace, p: Panel) -> None:
    k = exigir_arriba(p)
    malos = 0
    p.etapa("pedidos: chat, razonamiento, herramienta", 900)
    rs = rondas(p, k, 0, ["chat", "razonamiento", "herramienta"], "comprobar")
    malos += sum(1 for r in rs if r["mal"])
    p.etapa("metricas", 60)
    filas_m, bien = vivo_carga.revisar_metricas(vivo_carga.metricas(URL))
    for x in filas_m:
        p.anotar(f"metricas     {x}")
    malos += not bien
    est = http("/vivo/estado", k)
    p.anotar(f"estado       ok  commit {est.get('commit')} {est.get('rama')}, "
             f"carpeta {est.get('carpeta')}, captura {est.get('captura')}")
    for nivel, minutos in ((a.nivel, a.captura_minutos), (2, a.nivel2_minutos)):
        if not minutos:
            continue
        antes = vivo_carga.metricas(URL)
        p.etapa(f"captura nivel {nivel}", 60 * minutos + 900)
        captura(p, k, "iniciar", nivel)
        try:
            rs = rondas(p, k, minutos, list(vivo_carga.CASOS), f"captura {nivel}")
        finally:
            time.sleep(3)
            captura(p, k, "parar")
        malos += sum(1 for r in rs if r["mal"])
        time.sleep(5)
        despues = vivo_carga.metricas(URL)
        p.anotar("captura      " + vivo_carga.texto_captura(antes, despues))
        malos += not anotar_cierre(p, k)
        anotar_medias(p, rs, f"captura {nivel}")
        malos += not revisar_corrida(p, est["carpeta"])
    if malos:
        raise SystemExit(f"{malos} comprobaciones MAL")


def carga(a: argparse.Namespace, p: Panel) -> None:
    k = exigir_arriba(p)
    antes = vivo_carga.metricas(URL)
    if a.captura:
        captura(p, k, "iniciar", a.captura)
    p.etapa(f"carga {a.minutos} min", 60 * a.minutos + 900)
    try:
        rs = rondas(p, k, a.minutos, list(vivo_carga.CASOS), a.etiqueta or "carga")
    finally:
        if a.captura:
            time.sleep(3)
            captura(p, k, "parar")
    despues = vivo_carga.metricas(URL)
    anotar_medias(p, rs, a.etiqueta or "carga")
    p.anotar("captura      " + vivo_carga.texto_captura(antes, despues))
    # acumuladas desde el arranque del engine (incluye salud y corridas previas)
    filas_m, _ = vivo_carga.revisar_metricas(despues)
    for x in filas_m:
        p.anotar(f"metricas     {x}")
    # solo este intervalo: la que aisla que pedidos producen la diferencia
    filas_i, _ = vivo_carga.revisar_intervalo(antes, despues, rs)
    for x in filas_i:
        p.anotar(f"intervalo    {x}")
    if a.salida:
        a.salida.write_text(json.dumps(rs, ensure_ascii=False, indent=1))
        p.anotar(f"salida       {a.salida}")
    malos = sum(1 for r in rs if r["mal"])
    if malos:
        raise SystemExit(f"{malos} pedidos MAL")


OPENCODE = pathlib.Path.home() / ".opencode/bin/opencode"
PEDIDO_RPG = ("Hacé un RPG de consola (CLI) en Python, jugable, con combate por "
              "turnos, inventario, niveles y guardado de partida; escribí el código en "
              "esta carpeta, probalo y corregí lo que falle")


def cortar_grupo(proc: subprocess.Popen) -> str:
    """SIGTERM al grupo del proceso (opencode y sus hijos), SIGKILL a los 15 s."""
    import signal

    if proc.poll() is not None:
        return f"ya habia terminado (salida {proc.returncode})"
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(15)
        como = "SIGTERM"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(15)
        como = "SIGKILL (no salio con SIGTERM en 15 s)"
    try:
        os.killpg(proc.pid, 0)
        quedan = "quedan procesos del grupo"
    except ProcessLookupError:
        quedan = "sin procesos del grupo"
    return f"cortado con {como}, salida {proc.returncode}, {quedan}"


def eventos_opencode(ruta: pathlib.Path) -> dict[str, int]:
    cuenta: dict[str, int] = {}
    if ruta.is_file():
        for linea in ruta.read_text(errors="replace").splitlines():
            try:
                t = json.loads(linea).get("type", "?")
            except ValueError:
                t = "no_json"
            cuenta[t] = cuenta.get(t, 0) + 1
    return cuenta


def opencode(a: argparse.Namespace, p: Panel) -> None:
    """Sesion real de agente: ``opencode run`` con ``--agente`` (por defecto
    build_high, el de la config de opencode del usuario) en una carpeta vacia nueva,
    ``--minutos`` y cortado; la captura en ``--captura`` mientras dura."""
    k = exigir_arriba(p)
    sello = time.strftime("%Y%m%d-%H%M%S")
    base = candado_gpu.datos() / "t/borrador_vivo/opencode" / sello
    juego, xdg = base / "trabajo", base / "xdg"
    juego.mkdir(parents=True)
    xdg.mkdir()
    eventos, errores = base / "eventos.jsonl", base / "stderr.log"
    p.anotar(f"carpeta      {juego} (vacia; datos de opencode aparte en {xdg})")
    antes = ini = vivo_carga.metricas(URL)
    if a.captura:
        captura(p, k, "iniciar", a.captura)
    env = {**os.environ, "XDG_DATA_HOME": str(xdg)}
    t0 = time.time()
    with eventos.open("wb") as fo, errores.open("wb") as fe:
        proc = subprocess.Popen(
            [str(OPENCODE), "run", "--standalone", "--agent", a.agente,
             "--format", "json", a.pedido or PEDIDO_RPG],
            cwd=juego, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, env=env,
            start_new_session=True)
        p.anotar(f"opencode     lanzado pid {proc.pid}, agente {a.agente}, "
                 f"{a.minutos} min")
        try:
            for minuto in range(1, int(a.minutos) + 1):
                p.etapa(f"opencode minuto {minuto}", 90)
                fin_min = t0 + 60 * minuto
                while time.time() < fin_min and proc.poll() is None:
                    time.sleep(2)
                ahora = vivo_carga.metricas(URL)
                seg = time.time() - (t0 + 60 * (minuto - 1))
                ev = eventos_opencode(eventos)
                p.anotar(f"minuto {minuto}     "
                         + vivo_carga.texto_tramo(antes, ahora, seg)
                         + f"; eventos de opencode hasta aca {ev}")
                antes = ahora
                if proc.poll() is not None:
                    p.anotar(f"opencode     termino solo a los "
                             f"{mmss(time.time() - t0)} (salida {proc.returncode})")
                    break
        finally:
            p.etapa("corte y cierre", 120)
            p.anotar(f"opencode     {cortar_grupo(proc)} a los "
                     f"{mmss(time.time() - t0)}")
            if a.captura:
                time.sleep(3)
                captura(p, k, "parar")
    time.sleep(5)
    fin = vivo_carga.metricas(URL)
    total = time.time() - t0
    p.anotar("total        " + vivo_carga.texto_tramo(ini, fin, total))
    p.anotar("posiciones   " + vivo_carga.texto_posiciones(ini, fin))
    p.anotar("captura      " + vivo_carga.texto_captura(ini, fin))
    if a.captura:
        anotar_cierre(p, k)
    filas_m, _ = vivo_carga.revisar_metricas(fin)
    for x in filas_m:
        if x.startswith(("suma", "posiciones")):
            p.anotar(f"metricas     {x}")
    for x in vivo_carga.revisar_intervalo(ini, fin)[0]:
        p.anotar(f"intervalo    {x}")
    est = http("/vivo/estado", k)
    carpeta = pathlib.Path(est.get("carpeta", ""))
    if carpeta.is_dir():
        tam = sum(f.stat().st_size for f in carpeta.rglob("*") if f.is_file())
        p.anotar(f"corrida      {carpeta}: {tam / 1e6:.1f} MB en disco")
    archivos = sorted(f for f in juego.rglob("*") if f.is_file()
                      and "__pycache__" not in f.parts)
    for f in archivos[:40]:
        try:
            lineas = len(f.read_text(errors="replace").splitlines())
        except OSError:
            lineas = -1
        compila = ""
        if f.suffix == ".py":
            r = subprocess.run([sys.executable, "-m", "py_compile", str(f)],
                               capture_output=True, text=True, timeout=60)
            compila = (", compila" if r.returncode == 0
                       else f", NO compila: {ultimas(r.stderr, 1)}")
        p.anotar(f"archivo      {f.relative_to(juego)}: {lineas} lineas{compila}")
    p.anotar(f"archivos     {len(archivos)} en {juego}"
             + (" (se muestran 40)" if len(archivos) > 40 else ""))
    texto = eventos.read_text(errors="replace") if eventos.is_file() else ""
    adj = guardar_adjunto(texto + "\n--- stderr ---\n"
                          + errores.read_text(errors="replace"), "vivo_engine_opencode")
    p.anotar(f"adjunto      {adj} (eventos de opencode y stderr)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", choices=("subir", "seguir", "bajar", "comprobar", "carga",
                                     "opencode", "guardia"))
    ap.add_argument("--agente", default="build_high",
                    help="opencode: agente de la config de opencode del usuario")
    ap.add_argument("--pedido", default="",
                    help="opencode: el pedido (por defecto el RPG de consola)")
    ap.add_argument("--tokens", type=int, choices=range(1, 17), metavar="1..16",
                    help="subir: tokens del borrador (Q4_BORRADOR_TOKENS del compose; "
                         "sin la opcion, 5)")
    ap.add_argument("--captura-minutos", type=float, default=4)
    ap.add_argument("--nivel", type=int, default=1, choices=(1, 2))
    ap.add_argument("--nivel2-minutos", type=float, default=0)
    ap.add_argument("--minutos", type=float, default=5)
    ap.add_argument("--captura", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--etiqueta", default="")
    ap.add_argument("--salida", type=pathlib.Path)
    a = ap.parse_args()
    if a.modo == "guardia":
        guardia(a)
        return
    p = Panel(f"vivo_engine {a.modo}", SALIDA / f"avance_{a.modo}.log")
    try:
        fn = {"subir": subir, "seguir": seguir, "bajar": bajar, "comprobar": comprobar,
              "carga": carga, "opencode": opencode}[a.modo]
        # todo modo que manda pedidos al engine mide: marca MIDIENDO mientras dura
        if a.modo in ("subir", "seguir", "bajar"):
            fn(a, p)
        else:
            with Midiendo(a.modo, p):
                fn(a, p)
    finally:
        p.cerrar()


if __name__ == "__main__":
    principal(main)
