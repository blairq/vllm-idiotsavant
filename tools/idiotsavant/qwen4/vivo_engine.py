"""El engine de prueba del borrador vivo (``qwen4-35b-borradorvivo`` del orquestador,
BORRADOR_VIVO.md seccion 6) como prueba del panel.

    lanzar_q4.py herramienta vivo_engine --fondo --tope 3600 -- subir
    lanzar_q4.py herramienta vivo_engine --fondo -- seguir
    lanzar_q4.py herramienta vivo_engine --fondo -- bajar
    lanzar_q4.py herramienta vivo_engine --fondo -- comprobar [--captura-minutos 4]
        [--nivel 1] [--nivel2-minutos 1]
    lanzar_q4.py herramienta vivo_engine --fondo -- carga --minutos 5 [--etiqueta X]
        [--captura 0|1|2]
    lanzar_q4.py herramienta vivo_engine --fondo -- actuadores [--pedidos 2]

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

* ``actuadores``: los chequeos en vivo de A2 (``actuadores.__doc__``): pedidos con
  ``X-Request-Id`` elegidos del grupo vivo y del de control, semilla fija, huella
  (sha256 del texto) y cuentas por tramo de cada pedido; tau, capa de prueba en
  ``datos/t/borrador_vivo/capas_prueba``, neutro, sumas de los rangos y costo.

La clave de la API se lee del ``.env`` de la carpeta del compose y no se imprime. Ni
esta herramienta ni sus hijos usan la placa: los pedidos son HTTP.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import stat as stat_mod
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


GUARDIA_SUELTA_S = 60  # la guardia mira el contenedor cada 20 s


def tomar_candado(p: Panel) -> None:
    dueno = candado_gpu.quien()
    if (dueno is not None and "guardia" in dueno and CONTENEDOR in dueno
            and estado() is None):
        # el contenedor ya no esta pero la guardia del arranque anterior todavia no
        # lo vio (un ``bajar`` recien terminado): se espera a que suelte el candado,
        # si no ``ai up`` arrancaria con la guardia vieja y ``bajar`` quedaria
        # esperando un candado que esa guardia ya no suelta
        p.anotar(f"candado      ··· el contenedor no esta y la guardia lo tiene "
                 f"({dueno}): espero hasta {GUARDIA_SUELTA_S} s a que lo suelte")
        fin = time.time() + GUARDIA_SUELTA_S
        while dueno is not None and "guardia" in dueno and time.time() < fin:
            time.sleep(2)
            dueno = candado_gpu.quien()
        if dueno is not None and "guardia" in dueno:
            p.anotar(f"candado      MAL la guardia no lo solto en {GUARDIA_SUELTA_S}"
                     f" s: {dueno}")
            raise SystemExit("la guardia vieja no solto el candado")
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
        "memoria": todas(r"\[Q4 VIVO\] memoria corta: (.*)$"),
        "calentado": todas(r"\[Q4 VIVO\] corrector calentado: (.*)$"),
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
                mem = sorted({m.group(1) for _, m in f["memoria"]})
                p.anotar("memoria      " + (" | ".join(mem) if mem else
                                            "apagada (sin lineas [Q4 VIVO] memoria)"))
                cal = [m.group(1) for _, m in f["calentado"]]
                # kernels de la capa fuera del grafo compilados al arrancar, uno por
                # rango (en servicio no se compila nada)
                p.anotar("calentado    " + ("; ".join(cal) if cal else
                                            "sin lineas (capa correctora apagada)"))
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


ARBOL_VARIABLES = ("Q4_ARBOL", "Q4_ARBOL_FORMA", "Q4_ARBOL_RESIDUO")


def env_arbol_presupuesto(env: dict, a: argparse.Namespace) -> str:
    """``--arbol-presupuesto``: ``Q4_ARBOL_PRESUPUESTO=1`` (el compose la trae en 0):
    el arbol tambien en los pasos con pedidos que traen ``thinking_token_budget``.
    Devuelve la fila."""
    env.pop("Q4_ARBOL_PRESUPUESTO", None)
    prender = bool(getattr(a, "arbol_presupuesto", False))
    if prender:
        if a.sin_arbol:
            raise SystemExit("--arbol-presupuesto pide el arbol")
        env["Q4_ARBOL_PRESUPUESTO"] = "1"
    return (f"presupuesto  arbol con thinking_token_budget "
            f"{'prendido' if prender else 'apagado'} "
            "(VLLM_Q4_ARBOL_PRESUPUESTO del compose)")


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
    p.anotar(f"tokens       del borrador {a.tokens or 'los del compose (7)'}")
    env.pop("Q4_VIVO_MEMORIA_N", None)
    if a.memoria:
        env["Q4_VIVO_MEMORIA_N"] = str(a.memoria)
    que = f"lista de hasta {a.memoria} palabras" if a.memoria else "apagada"
    p.anotar(f"memoria      {que} (VLLM_Q4_VIVO_MEMORIA_N del compose)")
    for v in ("Q4_VIVO_CORRECTOR", "Q4_VIVO_CORRECTOR_ESTADO",
              "Q4_VIVO_CORRECTOR_OCULTA"):
        env.pop(v, None)
    if a.corrector:
        env["Q4_VIVO_CORRECTOR"] = "1"
        env["Q4_VIVO_CORRECTOR_OCULTA"] = str(a.corrector_oculta)
        env["Q4_VIVO_CORRECTOR_ESTADO"] = str(a.corrector_estado)
    p.anotar(f"corrector    {'prendida' if a.corrector else 'apagada'}"
             + (f" (oculta max {a.corrector_oculta}, estado "
                f"{a.corrector_estado or 'apagado'})" if a.corrector else "")
             + " (VLLM_Q4_VIVO_CORRECTOR* del compose)")
    env.pop("Q4_VIVO_PARES_N", None)
    if a.pares:
        env["Q4_VIVO_PARES_N"] = str(a.pares)
    p.anotar(f"pares        {a.pares or 'apagados'} (VLLM_Q4_VIVO_PARES_N del "
             "compose)")
    for v in ARBOL_VARIABLES:
        env.pop(v, None)
        if a.sin_arbol:
            env[v] = "0"
    p.anotar(f"arbol        {'apagado: ' if a.sin_arbol else 'el del compose: '}"
             f"{', '.join(ARBOL_VARIABLES)} "
             f"{'en 0' if a.sin_arbol else 'sin tocar'}")
    env.pop("Q4_ARBOL_FORMA_RECALIBRAR", None)
    if a.recalibrar:
        if a.sin_arbol:
            raise SystemExit("--recalibrar pide el arbol")
        env["Q4_ARBOL_FORMA_RECALIBRAR"] = "1"
    p.anotar(f"recalibrar   {'prendida' if a.recalibrar else 'apagada'} "
             "(VLLM_Q4_ARBOL_FORMA_RECALIBRAR del compose)")
    env.pop("Q4_ARBOL_HOJA_UNICA", None)
    if a.hoja_unica:
        if a.sin_arbol:
            raise SystemExit("--hoja-unica pide el arbol con el residuo")
        if not a.recalibrar:
            raise SystemExit("--hoja-unica pide --recalibrar (sin ella SK-101 no "
                             "cuelga la hoja en un nodo con un solo candidato)")
        env["Q4_ARBOL_HOJA_UNICA"] = "1"
    p.anotar(f"hoja unica   {'prendida' if a.hoja_unica else 'apagada'} "
             "(VLLM_Q4_ARBOL_HOJA_UNICA del compose)")
    p.anotar(env_arbol_presupuesto(env, a))
    env.pop("Q4_VIVO_COPIA", None)
    copia = bool(getattr(a, "copia", False))
    if copia:
        env["Q4_VIVO_COPIA"] = "1"
    p.anotar(f"copia        contadores {'prendidos' if copia else 'apagados'} "
             "(VLLM_Q4_VIVO_COPIA del compose)")
    env.pop("Q4_VIVO_CABEZA", None)
    env.pop("Q4_VIVO_TABLA", None)
    cab = bool(getattr(a, "cabeza", False))
    tab = bool(getattr(a, "tabla", False))
    if tab:
        env["Q4_VIVO_TABLA"] = "1"
    p.anotar(f"tabla        R2 {'prendida' if tab else 'apagada'} "
             "(VLLM_Q4_VIVO_TABLA del compose)")
    if cab or tab:
        if cab:
            env["Q4_VIVO_CABEZA"] = "1"
        if not a.corrector:
            # la captura liviana (cand, s, lp, emit, ns, meta y xq/sx) vive en la
            # capa correctora: va instalada en su ranura 0 (g = 0: los puntajes del
            # DFlash2 sin cambio) y sin entrenador
            env["Q4_VIVO_CORRECTOR"] = "1"
            env["Q4_VIVO_CORRECTOR_OCULTA"] = str(a.corrector_oculta)
            env["Q4_VIVO_CORRECTOR_ESTADO"] = "0"
    p.anotar(f"cabeza       capa int8 {'prendida' if cab else 'apagada'} "
             "(VLLM_Q4_VIVO_CABEZA del compose)"
             + ("; la correctora instalada solo para la captura, en la ranura 0"
                if (cab or tab) and not a.corrector else ""))
    revisar_empujon(a)
    p.anotar("empujon      " + (
        f"al quedar sana la API: lista n {a.lista}, beta {a.beta_lista}, beta_pares "
        f"{float(a.beta_pares or 0):g}, queda puesto" if getattr(a, "lista", None)
        else "ninguno (sin --lista): beta 0 y beta_pares 0 del arranque"))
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
    instalado = "[Q4 ARBOL] instalado" in registro_contenedor()
    ok = instalado != a.sin_arbol
    p.anotar(f"arbol        {'ok ' if ok else 'MAL'} "
             f"{'con' if instalado else 'sin'} la linea [Q4 ARBOL] instalado en el "
             f"registro del contenedor ({'sin' if a.sin_arbol else 'con'} el arbol "
             "pedido)")
    lanzar_guardia(p)
    if not ok:
        raise SystemExit("el arbol no quedo como se pidio")
    instalada = "[Q4 VIVO COPIA] instalada" in registro_contenedor()
    p.anotar(f"copia        {'ok ' if instalada == copia else 'MAL'} "
             f"{'con' if instalada else 'sin'} la linea [Q4 VIVO COPIA] instalada "
             f"({'con' if copia else 'sin'} los contadores pedidos)")
    if instalada != copia:
        raise SystemExit("los contadores de la copia no quedaron como se pidio")
    if copia:
        # los contadores de la copia en cada rango: corte si faltan en alguno, si
        # no coinciden o si hay desfases
        ok_r, fila_r = filas_copia_rangos(http("/vivo/estado", clave()), copia,
                                          exigir_datos=False)
        p.anotar(fila_r)
        if not ok_r:
            raise SystemExit("la copia no quedo igual en todos los rangos")
    if a.corrector or cab or tab:
        # la cola del Qwen4 de las senales qw_* (va con la capa, tambien cuando la
        # correctora esta solo para la captura de --cabeza), igual en todos
        ok_q, fila_q = filas_qwprev_rangos(http("/vivo/estado", clave()),
                                           exigir_datos=False)
        p.anotar(fila_q)
        if not ok_q:
            raise SystemExit("la cola del Qwen4 no quedo igual en todos los rangos")
    instalada = f"{CABEZA_LINEA} instalada" in registro_contenedor()
    p.anotar(f"cabeza       {'ok ' if instalada == cab else 'MAL'} "
             f"{'con' if instalada else 'sin'} la linea {CABEZA_LINEA} instalada "
             f"({'con' if cab else 'sin'} la capa int8 pedida)")
    if instalada != cab:
        raise SystemExit("la capa int8 de la cabeza no quedo como se pidio")
    if cab:
        est = http("/vivo/estado", clave())
        ok_c, fila_c = filas_cabeza_rangos(est, True, exigir_datos=False)
        p.anotar(fila_c)
        if not ok_c:
            raise SystemExit("la capa int8 no quedo igual en todos los rangos")
        corr = (est.get("suma") or {}).get("corrector") or {}
        ok_r = corr.get("usar") == 0 and corr.get("version") == 0
        p.anotar(f"cabeza       {'ok ' if ok_r else 'MAL'} correctora en la ranura "
                 f"{corr.get('usar')} version {corr.get('version')} (va 0: los "
                 "puntajes del DFlash2 sin cambio; la captura sale de ahi)")
        if not ok_r:
            raise SystemExit("la correctora no quedo en la ranura 0")
    instalada = f"{TABLA_LINEA} instalada" in registro_contenedor()
    p.anotar(f"tabla        {'ok ' if instalada == tab else 'MAL'} "
             f"{'con' if instalada else 'sin'} la linea {TABLA_LINEA} instalada "
             f"({'con' if tab else 'sin'} la tabla R2 pedida)")
    if instalada != tab:
        raise SystemExit("la tabla R2 no quedo como se pidio")
    if tab:
        ok_t, fila_t = filas_tabla_rangos(http("/vivo/estado", clave()), True)
        p.anotar(fila_t)
        if not ok_t:
            raise SystemExit("la tabla R2 no quedo igual en todos los rangos")
    if getattr(a, "lista", None):
        poner_empujon(p, k=clave(), a=a, motivo="vivo_engine subir")
    else:
        # sin --lista: que quede a la vista que se corre sin empujon
        ok_e, fila_e = fila_empujon_apagado(http("/vivo/estado", clave()))
        p.anotar(fila_e)
        if not ok_e:
            raise SystemExit("el empujon no quedo apagado")


def seguir(a: argparse.Namespace, p: Panel) -> None:
    e = estado()
    if e is None:
        p.anotar(f"seguir       MAL no existe {CONTENEDOR}: subir")
        raise SystemExit("no existe")
    p.anotar(f"contenedor   ok  {CONTENEDOR}: {e[0]} {e[1]}")
    tomar_candado(p)
    seguir_arranque(p)
    lanzar_guardia(p)


def _filas_en_disco(carpeta: pathlib.Path) -> tuple[int, int, int]:
    """(filas, fragmentos, vacios) de la captura liviana en disco (``meta.npy`` de
    cada fragmento)."""
    import numpy as np

    filas = frags = vacios = 0
    for d in sorted(carpeta.iterdir()) if carpeta.is_dir() else ():
        m = d / "meta.npy"
        if not m.exists():
            continue
        n = int(np.load(m, mmap_mode="r").shape[0])
        filas, frags, vacios = filas + n, frags + 1, vacios + (n == 0)
    return filas, frags, vacios


def bajar(a: argparse.Namespace, p: Panel) -> None:
    # con el engine arriba: el ultimo volcado (con espera) de la captura, el
    # registro del contenedor y lo armado por la captura, para cotejar con el disco
    cap = None
    if estado() is not None:
        p.etapa("ultimo volcado", 180)
        try:
            k = clave()
            http("/vivo/corrector", k, {"accion": "volcar"})
            cap = (http("/vivo/estado", k).get("corrector") or {}).get("captura")
            p.anotar("volcado      ok  antes de bajar (con espera)")
        except (OSError, ValueError, SystemExit) as e:
            p.anotar(f"volcado      MAL antes de bajar: {type(e).__name__}: {e}")
        adj = guardar_adjunto(tapar(registro_contenedor()), "vivo_engine_contenedor")
        p.anotar(f"registro     {adj} (clave tapada)")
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
            if isinstance(cap, dict) and cap.get("carpeta"):
                # las filas que armo la captura (las cuenta el mismo bloque que
                # escribe) contra las de los fragmentos en disco
                n, fr, va = _filas_en_disco(pathlib.Path(cap["carpeta"]))
                arm = int(cap.get("filas") or 0)
                p.anotar(f"disco        {'ok ' if n == arm and not va else 'MAL'} "
                         f"{n} filas en {fr} fragmentos ({va} vacios) de {arm} "
                         f"armadas por la captura; descartadas "
                         f"{cap.get('descartadas') or {}}; {cap['carpeta']}")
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


# Corridas del panel que conviven con una medicion: las de vivo_engine y el
# controlador del borrador vivo (manda ordenes al engine durante la sesion; es
# parte de lo que se mide, no ruido de CPU) y el entrenador en vivo de la capa
# (``vivo_corrector_vivo``: entrena con la carga de la sesion; su CPU es parte del
# engine en vivo). lanzar_q4.py no las hace esperar.
CONVIVEN = ("vivo_engine", "vivo_controlador", "vivo_corrector_vivo",
            "vivo_cabeza_i8_vivo", "vivo_tabla_vivo")


def corridas_cpu() -> list[str]:
    """Corridas del panel andando con tope de memoria (pytest y herramientas de
    ``lanzar_q4.py``, ``candado_gpu.scopes_con_tope``), menos las de ``CONVIVEN``."""
    return [x for x in candado_gpu.scopes_con_tope()
            if not any(f"q4-{n}" in x for n in CONVIVEN)]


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


def clave_admin() -> str | None:
    """``VLLM_ADMIN_API_KEY`` del .env del compose, si la hay (no se imprime)."""
    try:
        texto = (COMPOSE / ".env").read_text()
    except OSError:
        return None
    m = re.search(r"^\s*VLLM_ADMIN_API_KEY=(.*)$", texto, re.M)
    v = m.group(1).strip().strip('"').strip("'") if m else ""
    return v or None


def http(ruta: str, k: str, cuerpo: dict | None = None) -> dict:
    # las ordenes (POST /vivo/*) van con la clave de administrador si el engine
    # tiene una aparte; la comun no alcanza para mutar
    if cuerpo is not None and ruta.startswith("/vivo/"):
        k = clave_admin() or k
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


PRESUPUESTOS_CARGA = "4096,8192,16384,24576"


def presupuestos(texto: str | None) -> list[int] | None:
    """``--presupuesto N[,N...]`` -> la rotacion (None sin la opcion)."""
    if texto is None:
        return None
    try:
        out = [int(x) for x in str(texto).split(",")]
    except ValueError:
        raise SystemExit(f"--presupuesto {texto!r}: enteros separados por coma") \
            from None
    if not out or any(x <= 0 for x in out):
        raise SystemExit(f"--presupuesto {texto!r}: enteros > 0")
    return out


def fila_presupuesto(rs: list[dict]) -> str:
    """Cuantos pedidos de la carga llevaron ``thinking_token_budget`` y con cuanto."""
    con = collections.Counter(r["presupuesto"] for r in rs
                              if r.get("presupuesto") is not None)
    return (f"presupuesto  {sum(con.values())} de {len(rs)} pedidos con "
            f"thinking_token_budget"
            + (": " + ", ".join(f"{v} x{n}" for v, n in sorted(con.items()))
               if con else ""))


def rondas(p: Panel, k: str, minutos: float, casos: list[str], etiqueta: str,
           semilla: int = 1234, presupuesto: list[int] | None = None,
           variados: bool = False, cortar_en_pedido: bool = False) -> list[dict]:
    """Pedidos uno por vez hasta ``minutos`` (al menos una ronda). Fila por pedido.
    ``presupuesto``: ``thinking_token_budget`` de cada pedido, en rotacion.
    ``variados``: cada pedido armado por ``vivo_carga.caso_variado`` con su semilla.
    ``cortar_en_pedido``: despues de la primera ronda, no se empieza un pedido
    pasado el fin (la carga dura lo pedido, no una ronda entera de mas)."""
    t_fin = time.time() + 60 * minutos
    out, ronda = [], 0
    while ronda == 0 or time.time() < t_fin:
        for i, caso in enumerate(casos):
            if cortar_en_pedido and ronda and time.time() >= t_fin:
                break
            extra = ({} if presupuesto is None else
                     {"presupuesto": presupuesto[len(out) % len(presupuesto)]})
            s = semilla + 100 * ronda + i
            if variados:
                extra["cuerpo_caso"] = vivo_carga.caso_variado(caso, s)
            r, motivo = vivo_carga.un_pedido(URL, k, caso, s, **extra)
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
    """Cuentas de la captura desde el arranque (``/vivo/estado``, rango 0):
    propuestas copiadas = filas escritas + descartes por motivo + esperando su
    verificacion + retenidas hasta el aviso de fin + en la cola del escritor + en
    vuelo (``control.Vivo._cierre``). ``tirado``: la verificacion de un paso que el
    planificador tiro (pedido ya terminado), que no esta en las metricas."""
    est = http("/vivo/estado", k)
    c = est.get("cierre") or {}
    ok = bool(c.get("cierra"))
    d = c.get("descartes") or {}
    p.anotar(
        f"cierre       {'ok ' if ok else 'MAL'} propuestas copiadas "
        f"{c.get('lanzadas')} = filas {c.get('filas')} + descartes "
        f"{sum(d.values())} {d} + esperando {c.get('esperando')} + retenidas "
        f"{c.get('retenidas')} + en cola {c.get('en_cola')} + en vuelo "
        f"{c.get('en_vuelo')}; fuera de filas {c.get('fuera_de_filas')}; salidas "
        f"tiradas por el planificador {est.get('salidas_tiradas')}")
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


def fila_empujon(est: dict) -> str:
    """El empujon de la memoria corta en el grupo vivo, leido de ``/vivo/estado``."""
    return (f"beta {json.dumps(est.get('beta_tramo'))} beta_pares "
            f"{json.dumps(est.get('beta_pares_tramo'))} n "
            f"{json.dumps(est.get('n_tramo'))} forma "
            f"{json.dumps(est.get('forma_tramo'))} (pares instalados "
            f"{est.get('pares_n', (est.get('memoria') or {}).get('pares_n'))})")


def fila_empujon_apagado(est: dict) -> tuple[bool, str]:
    """(ok, fila) de ``subir`` sin ``--lista``: el empujon tiene que estar apagado,
    leido de ``/vivo/estado`` (beta 0 y ``beta_pares`` 0 en todos los tramos y
    posiciones). MAL si no esta en cero o si con la memoria no se puede leer."""
    beta = est.get("beta_tramo")
    bp = est.get("beta_pares_tramo")
    pares = est.get("pares_n", (est.get("memoria") or {}).get("pares_n"))
    texto_pares = f"pares instalados {pares}" if pares else "pares apagados"
    if beta is None and bp is None:
        if est.get("memoria") is None:
            return True, ("empujon      ok  apagado: sin la memoria corta (nada que "
                          "empujar; leido de /vivo/estado)")
        return False, ("empujon      MAL con la memoria y sin beta_tramo ni "
                       "beta_pares_tramo en /vivo/estado")
    planos = [float(x) for t in (beta or []) for x in t] + [float(x) for x in bp or []]
    if beta is None or bp is None or any(x != 0.0 for x in planos):
        return False, ("empujon      MAL no esta apagado (sin --lista): "
                       + fila_empujon(est))
    pos = len(beta[0]) if beta else 0
    return True, (f"empujon      ok  apagado: beta 0 en {len(beta)} tramos x {pos} "
                  f"posiciones, beta_pares 0 en {len(bp)} tramos ({texto_pares}; "
                  "leido de /vivo/estado)")


def revisar_empujon(a: argparse.Namespace) -> None:
    """``--lista``, ``--beta-lista`` y ``--beta-pares`` de ``subir``: antes del
    arranque, lo que el engine pedido no puede cumplir."""
    if not getattr(a, "lista", None):
        if a.beta_pares:
            raise SystemExit("--beta-pares va con --lista N")
        return
    beta_lista(a)
    if not a.memoria:
        raise SystemExit("--lista pide la memoria corta (--memoria N)")
    if not 1 <= a.lista <= a.memoria:
        raise SystemExit(f"--lista {a.lista}: de 1 a --memoria {a.memoria}")
    if a.beta_pares and not a.pares:
        raise SystemExit("--beta-pares pide la tabla de pares (--pares N)")


def poner_empujon(p: Panel, k: str, a: argparse.Namespace, motivo: str) -> None:
    """``--lista N --beta-lista P,R,H --beta-pares B``: la lista con n = N, beta
    plana por tramo y siembra 0 (``ordenes_lista``) y ``beta_pares`` en los tres
    tramos, en el grupo vivo, y quedan puestos para todo pedido nuevo (no vuelve a
    neutro). Fila ``empujon`` contra ``/vivo/estado``: MAL si no es lo pedido."""
    b = beta_lista(a)
    bp = float(a.beta_pares or 0.0)
    ordenes_lista(p, k, a.lista, listas=a.listas, cruce=a.cruce, beta=b)
    est = http("/vivo/estado", k)
    if bp or any(float(x) for x in est.get("beta_pares_tramo") or ()):
        orden(p, k, "memoria", {"tramos": [0, 1, 2], "beta_pares": bp}, motivo)
        est = http("/vivo/estado", k)
    P_ = len((est.get("beta_tramo") or [[]])[0])
    ok = (est.get("beta_tramo") == [[x] * P_ for x in b] and P_ > 0
          and est.get("beta_pares_tramo") == [bp] * len(b)
          and est.get("n_tramo") == [int(a.lista)] * len(b)
          and est.get("forma_tramo") == ["plana"] * len(b))
    p.anotar(f"empujon      {'ok ' if ok else 'MAL'} pedido beta "
             f"{'/'.join(f'{x:g}' for x in b)} beta_pares {bp:g} n {a.lista} forma "
             f"plana (queda puesto para los pedidos nuevos del grupo vivo); "
             f"/vivo/estado {fila_empujon(est)}")
    if not ok:
        raise SystemExit("el empujon no quedo como se pidio")


def modo_empujon(a: argparse.Namespace, p: Panel) -> None:
    """Cambia en caliente el empujon de la memoria corta (``--lista N
    --beta-lista P,R,H --beta-pares B``) y lo deja puesto, como ``tau``. No manda
    pedidos."""
    k = exigir_arriba(p)
    if not getattr(a, "lista", None):
        raise SystemExit("empujon: va con --lista N [--beta-lista P,R,H] "
                         "[--beta-pares B]")
    poner_empujon(p, k, a, "vivo_engine empujon")


CARGA_MIN = 3            # por defecto
CARGA_MAX = 5            # sin --entrenamiento-vivo
CARGA_VIVO_MIN = 5       # por defecto con --entrenamiento-vivo
CARGA_VIVO_MAX = 10      # tope duro


def minutos_carga(minutos: float | None, entrenamiento_vivo: bool) -> float:
    """Los minutos de ``carga`` (orden del duenio: 3 por defecto, 5 con un
    entrenador en vivo; mas de 5 solo con ``--entrenamiento-vivo`` y nunca mas de
    10). Fuera de eso, ``SystemExit`` con el motivo."""
    if minutos is None:
        return float(CARGA_VIVO_MIN if entrenamiento_vivo else CARGA_MIN)
    if not minutos > 0:
        raise SystemExit(f"carga --minutos {minutos:g}: va > 0")
    if minutos > CARGA_VIVO_MAX:
        raise SystemExit(f"carga --minutos {minutos:g}: el tope es {CARGA_VIVO_MAX} "
                         "(con --entrenamiento-vivo); una carga mas larga no se corre")
    if minutos > CARGA_MAX and not entrenamiento_vivo:
        raise SystemExit(f"carga --minutos {minutos:g}: mas de {CARGA_MAX} solo con "
                         "--entrenamiento-vivo (un entrenador en vivo corriendo), "
                         f"hasta {CARGA_VIVO_MAX}")
    return float(minutos)


class VigiaCabeza:
    """Durante la carga, cada ``cada`` segundos, la capa int8 de la cabeza del
    borrador en ``/vivo/estado``: cada cambio de version en servicio se anota y,
    justo despues, la fila de los rangos (``filas_cabeza_rangos``: la orden de
    estado va por la misma cola que los pasos, asi que los rangos contestan en el
    mismo punto). Sin la capa no hace nada. ``que = "tabla"``: lo mismo con la
    tabla R2 (``filas_tabla_rangos``)."""

    def __init__(self, k: str, cada: float = 3.0, que: str = "cabeza") -> None:
        import threading

        self.k, self.cada, self.que = k, cada, que
        self.cambios: list[dict] = []
        self.errores = 0
        self._parar = threading.Event()
        self.version = self._version()
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()

    def _version(self) -> int | None:
        try:
            c = http("/vivo/estado", self.k).get(self.que)
        except (OSError, ValueError, urllib.error.URLError):
            self.errores += 1
            return None
        return None if not isinstance(c, dict) else int(c.get("version") or 0)

    def _bucle(self) -> None:
        while not self._parar.wait(self.cada):
            v = self._version()
            if v is None or v == self.version:
                continue
            try:
                est = http("/vivo/estado", self.k)
                ok, fila = (filas_tabla_rangos(est, True) if self.que == "tabla"
                            else filas_cabeza_rangos(est, True, exigir_datos=False))
            except (OSError, ValueError, urllib.error.URLError) as e:
                ok, fila = False, f"{self.que} rangos MAL estado ilegible ({e})"
            self.cambios.append({"de": self.version, "a": v, "t": time.time(),
                                 "ok": ok, "fila": fila})
            self.version = v

    def parar(self) -> None:
        self._parar.set()
        self._hilo.join(timeout=30)


def fila_cambio_sin_caidas(vigia: VigiaCabeza, rs: list[dict],
                           ok_final: bool) -> tuple[bool, str]:
    """(ok, fila) del cambio de la capa int8 sin cortar la generacion: versiones
    que entraron en servicio durante la carga, pedidos que no cerraron (sin la
    respuesta completa: error del stream) y la fila de los rangos despues de cada
    cambio y al final. MAL si algun pedido no cerro o los rangos no coincidieron."""
    sin_cerrar = sum(1 for r in rs if "error" in r)
    malos = [c for c in vigia.cambios if not c["ok"]]
    ok = sin_cerrar == 0 and not malos and ok_final
    if vigia.cambios:
        cadena = " -> ".join([str(vigia.cambios[0]["de"])]
                             + [str(c["a"]) for c in vigia.cambios])
        rangos = (f"{vigia.que} rangos ok despues de cada uno de los "
                  f"{len(vigia.cambios)} cambios y al final"
                  if not malos and ok_final else
                  f"{vigia.que} rangos MAL despues de {len(malos)} cambios"
                  + ("" if ok_final else " y al final")
                  + (f" ({malos[0]['fila'][:200]})" if malos else ""))
        que = f"{len(vigia.cambios)} cambios de version durante la carga ({cadena})"
    else:
        rangos = f"{vigia.que} rangos {'ok' if ok_final else 'MAL'} al final"
        que = "sin cambios de version durante la carga (nada que cambiar)"
    nombre = "tabla R2" if vigia.que == "tabla" else "capa int8"
    return ok, (f"cambio       {'ok ' if ok else 'MAL'} {nombre} sin caidas: {que}; "
                f"pedidos que no cerraron {sin_cerrar} de {len(rs)}; {rangos}")


def carga(a: argparse.Namespace, p: Panel) -> None:
    minutos = minutos_carga(a.minutos, a.entrenamiento_vivo)
    rot = presupuestos(getattr(a, "presupuesto", None))
    k = exigir_arriba(p)
    p.anotar("empujon      " + fila_empujon(http("/vivo/estado", k))
             + " (con esto corre la carga; leido de /vivo/estado)")
    antes = vivo_carga.metricas(URL)
    if a.captura:
        captura(p, k, "iniciar", a.captura)
    variados = not (a.fijos or a.largos)
    # el tope de la fila es la duracion pedida (el ultimo pedido puede pasarse un
    # poco: no se empieza uno nuevo despues del fin)
    p.etapa(f"carga {minutos:g} min", 60 * minutos)
    p.anotar(f"carga        {minutos:g} min, "
             + ("pedidos variados (plantillas con parametros por semilla)"
                if variados else "casos largos" if a.largos else "casos fijos")
             + (", con entrenamiento en vivo" if a.entrenamiento_vivo else ""))
    if a.salida_max:
        # los casos largos con otro tope de salida (cada ronda, los mismos pedidos
        # con otra semilla); no baja del minimo de los largos
        vivo_carga.SALIDA_MAX = max(a.salida_max, vivo_carga.SALIDA_MIN)
        p.anotar(f"salida       tope {vivo_carga.SALIDA_MAX} tokens por pedido")
    vigia = VigiaCabeza(k)
    vigia_t = VigiaCabeza(k, que="tabla")
    try:
        casos = list(vivo_carga.casos_largos() if a.largos else vivo_carga.CASOS)
        rs = rondas(p, k, minutos, casos, a.etiqueta or "carga",
                    presupuesto=rot, variados=variados, cortar_en_pedido=True)
    finally:
        vigia.parar()
        vigia_t.parar()
        if a.captura:
            time.sleep(3)
            captura(p, k, "parar")
    despues = vivo_carga.metricas(URL)
    anotar_medias(p, rs, a.etiqueta or "carga")
    p.anotar(fila_presupuesto(rs))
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
    con_arbol = "[Q4 VIVO ARBOL]" in registro_contenedor()
    malos += not anotar_arbol(p)
    if con_arbol:
        malos += not resumen_arbol(p, k)
    registro = registro_contenedor()
    malos += not anotar_copia(p, registro)
    # la copia de la capa, la misma en todos los rangos (despues de la carga, con
    # verificaciones en todos)
    ok_r, fila_r = filas_copia_rangos(http("/vivo/estado", k),
                                      "[Q4 VIVO COPIA] instalada" in registro,
                                      exigir_datos=True)
    p.anotar(fila_r)
    malos += not ok_r
    # la cola del Qwen4 de la capa, la misma en todos los rangos
    ok_q, fila_q = filas_qwprev_rangos(http("/vivo/estado", k), exigir_datos=True)
    p.anotar(fila_q)
    malos += not ok_q
    # la capa int8 de la cabeza del borrador, la misma en todos los rangos
    ok_c, fila_c = filas_cabeza_rangos(http("/vivo/estado", k),
                                       f"{CABEZA_LINEA} instalada" in registro,
                                       exigir_datos=True)
    p.anotar(fila_c)
    malos += not ok_c
    if f"{CABEZA_LINEA} instalada" in registro:
        ok_s, fila_s = fila_cambio_sin_caidas(vigia, rs, ok_c)
        p.anotar(fila_s)
        malos += not ok_s
    # la tabla R2, la misma en todos los rangos, y su cambio sin caidas
    con_tabla = f"{TABLA_LINEA} instalada" in registro
    ok_t, fila_t = filas_tabla_rangos(http("/vivo/estado", k), con_tabla)
    p.anotar(fila_t)
    malos += not ok_t
    if con_tabla:
        ok_s, fila_s = fila_cambio_sin_caidas(vigia_t, rs, ok_t)
        p.anotar(fila_s)
        malos += not ok_s
    if malos:
        raise SystemExit(f"{malos} pedidos o filas MAL")


TABLA_LINEA = "[Q4 VIVO TABLA]"
TABLA_CONTROL = ("usar", "version", "uso_placa")


def filas_tabla_rangos(est: dict, pedida: bool) -> tuple[bool, str]:
    """(ok, fila) de la tabla R2 de cada rango en ``/vivo/estado`` (``rangos[i]
    ["tabla"]``, ``tabla_r2.TablaR2.control``): ranura en servicio (host y placa),
    version, crc32 de las ranuras y la suma de los bits de cada ranura, iguales en
    todos los rangos. Sin pedirla y sin la tabla: ok."""
    rangos = est.get("rangos") or []
    cs = [(r.get("rango"), r.get("tabla")) for r in rangos]
    con = [(i, c) for i, c in cs if c is not None]
    if not pedida and not con:
        return True, "tabla rangos sin la tabla R2 (no pedida)"
    if not pedida:
        return False, "tabla rangos MAL la tabla R2 esta y no se pidio"
    sin = [i for i, c in cs if c is None]
    if not con or sin:
        return False, f"tabla rangos MAL sin la tabla R2 en el rango {sin}"
    vals = [(tuple(c.get(k) for k in TABLA_CONTROL), repr(c.get("crc32")),
             repr(c.get("suma_pesos"))) for _, c in con]
    texto = "; ".join(f"rango {i}: " + " ".join(f"{k} {v}" for k, v in
                                                 zip(TABLA_CONTROL, x[0]))
                      for (i, _), x in zip(con, vals))
    if any(x != vals[0] for x in vals[1:]):
        return False, f"tabla rangos MAL los rangos no coinciden ({texto})"
    d = dict(zip(TABLA_CONTROL, vals[0][0]))
    if d["usar"] != d["uso_placa"]:
        return False, ("tabla rangos MAL la ranura del host no es la de la placa "
                       f"({texto})")
    return True, (f"tabla rangos ok  {len(con)} rangos iguales: ranura {d['usar']} "
                  f"(version {d['version']}); crc32 {vals[0][1]}; suma de bits "
                  f"{vals[0][2]}")


CABEZA_LINEA = "[Q4 VIVO CABEZA]"
CABEZA_CONTROL = ("usar", "version", "uso_placa", "filas", "suma_entrada",
                  "suma_escala", "suma_salida", "distintas")


def filas_cabeza_rangos(est: dict, pedida: bool, exigir_datos: bool
                        ) -> tuple[bool, str]:
    """(ok, fila) de la capa int8 de la cabeza del borrador de cada rango en
    ``/vivo/estado`` (``rangos[i]["cabeza"]``, ``cabeza_i8.CabezaI8.control``): la
    ranura en servicio (en el host y en la placa), la version, los crc32 de las
    ranuras, la suma de verificacion de los pesos de las tres ranuras y la de lo
    que entro y salio de la capa en la ultima llamada tienen que ser los mismos en
    todos los rangos. Sin pedirla y sin la capa: ok. MAL si se pidio y algun rango
    no la tiene, si no se pidio y esta, si los rangos no coinciden o, con
    ``exigir_datos``, si la ultima llamada no tuvo filas."""
    rangos = est.get("rangos") or []
    cs = [(r.get("rango"), r.get("cabeza")) for r in rangos]
    con = [(i, c) for i, c in cs if c is not None]
    if not pedida and not con:
        return True, "cabeza rangos sin la capa int8 (no pedida)"
    if not pedida:
        return False, "cabeza rangos MAL la capa int8 esta y no se pidio"
    sin = [i for i, c in cs if c is None]
    if not con or sin:
        return False, f"cabeza rangos MAL sin la capa int8 en el rango {sin}"
    vals = [(tuple(c.get(k) for k in CABEZA_CONTROL), repr(c.get("crc32")),
             repr(c.get("suma_pesos"))) for _, c in con]
    texto = "; ".join(f"rango {i}: " + " ".join(f"{k} {v}" for k, v in
                                                 zip(CABEZA_CONTROL, x[0]))
                      for (i, _), x in zip(con, vals))
    if any(x != vals[0] for x in vals[1:]):
        return False, f"cabeza rangos MAL los rangos no coinciden ({texto})"
    d = dict(zip(CABEZA_CONTROL, vals[0][0]))
    if d["usar"] != d["uso_placa"]:
        return False, ("cabeza rangos MAL la ranura del host no es la de la placa "
                       f"({texto})")
    if exigir_datos and not d["filas"]:
        return False, f"cabeza rangos MAL la ultima llamada sin filas ({texto})"
    return True, (f"cabeza rangos ok  {len(con)} rangos iguales: ranura {d['usar']} "
                  f"(version {d['version']}), ultima llamada {d['filas']} filas, "
                  f"suma entrada {d['suma_entrada']}, escala {d['suma_escala']}, "
                  f"salida {d['suma_salida']}, valores cambiados por la capa "
                  f"{d['distintas']}; crc32 {vals[0][1]}")


def cabeza(a: argparse.Namespace, p: Panel) -> None:
    """``cabeza --archivo RUTA [--usar]`` o ``cabeza --ranura N``: carga los pesos
    enteros de la capa int8 de la cabeza del borrador (los valida la API) en la
    ranura libre de los dos rangos y, con ``--usar``, los pone en servicio; o pone
    en servicio una ranura cargada (0: la cabeza de siempre). Despues, la fila de
    los rangos."""
    k = exigir_arriba(p)
    if a.archivo:
        cuerpo = {"accion": "cargar", "archivo": str(pathlib.Path(a.archivo)
                                                      .resolve()),
                  "usar": bool(a.usar), "motivo": "vivo_engine cabeza"}
    elif a.ranura is not None:
        cuerpo = {"accion": "usar", "ranura": a.ranura,
                  "motivo": "vivo_engine cabeza"}
    else:
        raise SystemExit("cabeza: va --archivo RUTA [--usar] o --ranura N")
    try:
        r = http("/vivo/cabeza", k, cuerpo)
    except urllib.error.HTTPError as e:
        p.anotar(f"cabeza       MAL {e.code} {e.read()[:300]!r}")
        raise SystemExit("la orden cabeza no se aplico") from None
    despues = [x.get("despues") for x in r.get("resultados", [])]
    p.anotar(f"cabeza       ok  {cuerpo['accion']}: despues {despues}")
    ok_c, fila_c = filas_cabeza_rangos(http("/vivo/estado", k), True,
                                       exigir_datos=False)
    p.anotar(fila_c)
    if not ok_c:
        raise SystemExit("la capa int8 no quedo igual en todos los rangos")


_COPIA = re.compile(r"\[Q4 VIVO COPIA\] (.*)$", re.M)


def filas_copia(texto: str) -> tuple[bool, list[str]]:
    """(ok, filas) de los contadores de la copia: el ultimo bloque de lineas
    ``[Q4 VIVO COPIA]`` del registro (cuentas desde el arranque; la general con
    las perdidas por colision de las buscadas, la de la carga del prompt y una por
    tramo y origen). MAL si ``pisadas`` o ``desfases`` no son 0. Sin la linea
    ``instalada``: ok y nada; instalada y sin bloque, MAL."""
    # las de control de cada rango (``rango R ...``) van por ``filas_copia_rangos``
    lineas = [x for x in _COPIA.findall(texto)
              if not x.startswith(("instalada", "rango "))]
    if "[Q4 VIVO COPIA] instalada" not in texto:
        return True, []
    generales = [i for i, x in enumerate(lineas) if x.startswith("pasos ")]
    if not generales:
        return False, ["vivo copia   MAL instalada y sin lineas de cuentas (menos de "
                       "1000 verificaciones)"]
    bloque = lineas[generales[-1]:]
    g = bloque[0]
    # una copia abierta pisada o todos[L0 - 1] distinto de lo ultimo muestreado
    # en la ranura: los numeros no valen
    ok = all((x := re.search(rf"{c} (\d+)", g)) is not None and x.group(1) == "0"
             for c in ("pisadas", "desfases"))
    filas = [f"vivo copia   {'ok ' if ok else 'MAL'} {g}"]
    filas += [f"vivo copia   {x}" for x in bloque[1:]]
    return ok, filas


COPIA_CONTROL = ("llamadas", "pasos", "desfases", "filas", "con_copia", "suma_lc")


def filas_copia_rangos(est: dict, pedida: bool, exigir_datos: bool
                       ) -> tuple[bool, str]:
    """(ok, fila) de la copia de cada rango en ``/vivo/estado`` (``rangos[i]
    ["copia"]``, ``copia.Copia.control``): los contadores tienen que ser los
    mismos en todos los rangos (desde la version 6 de las senales la capa no lee
    la copia). MAL si se pidio (``pedida``) y algun rango no la tiene, si los
    rangos no coinciden en ``COPIA_CONTROL`` (llamadas, pasos, desfases y la suma
    de control de la continuacion: filas, con copia, suma de lc), si algun rango
    tiene desfases o, con ``exigir_datos``, si alguno no recibio
    verificaciones."""
    rangos = est.get("rangos") or []
    copias = [(r.get("rango"), r.get("copia")) for r in rangos]
    con = [(i, c) for i, c in copias if c is not None]
    if not con:
        if pedida:
            return False, "copia rangos MAL ningun rango tiene la copia"
        return True, "copia rangos sin la copia (no pedida)"
    sin = [i for i, c in copias if c is None]
    if sin:
        return False, f"copia rangos MAL sin la copia en el rango {sin}"
    vals = [tuple(int(c.get(k, -1)) for k in COPIA_CONTROL) for _, c in con]
    texto = "; ".join(f"rango {i}: " + " ".join(f"{k} {v}" for k, v in
                                                 zip(COPIA_CONTROL, x))
                      for (i, _), x in zip(con, vals))
    if any(x != vals[0] for x in vals[1:]):
        return False, f"copia rangos MAL los rangos no coinciden ({texto})"
    d = dict(zip(COPIA_CONTROL, vals[0]))
    if d["desfases"] != 0:
        return False, f"copia rangos MAL desfases {d['desfases']} ({texto})"
    if exigir_datos and d["llamadas"] == 0:
        return False, "copia rangos MAL ningun rango recibio verificaciones"
    return True, (f"copia rangos ok  {len(con)} rangos iguales: llamadas "
                  f"{d['llamadas']}, pasos {d['pasos']}, desfases 0, para la capa "
                  f"filas {d['filas']} con copia {d['con_copia']} suma lc "
                  f"{d['suma_lc']}")


QWPREV_CONTROL = ("llamadas", "filas", "suma_tokens", "suma_lp", "suma_top")


def filas_qwprev_rangos(est: dict, exigir_datos: bool) -> tuple[bool, str]:
    """(ok, fila) de la cola del Qwen4 de cada rango en ``/vivo/estado``
    (``rangos[i]["qwprev"]``, ``qwprev.QwPrev.control``): las senales ``qw_*`` de la
    capa (version 6) tienen que salir de lo mismo en todos los rangos. Sin la capa:
    ok y nada que comparar. MAL si con la capa algun rango no la tiene, si los
    rangos no coinciden en ``QWPREV_CONTROL`` (llamadas, filas guardadas, suma de
    tokens, de log p cuantizadas y de los mas probables) o, con ``exigir_datos``, si
    ninguno guardo filas."""
    rangos = est.get("rangos") or []
    capa = est.get("corrector") is not None
    qs = [(r.get("rango"), r.get("qwprev")) for r in rangos]
    con = [(i, c) for i, c in qs if c is not None]
    if not capa and not con:
        return True, "qwprev rangos sin la capa (nada que comparar)"
    sin = [i for i, c in qs if c is None]
    if not con or sin:
        return False, f"qwprev rangos MAL sin la cola del Qwen4 en el rango {sin}"
    vals = [tuple(int(c.get(k, -1)) for k in QWPREV_CONTROL) for _, c in con]
    texto = "; ".join(f"rango {i}: " + " ".join(f"{k} {v}" for k, v in
                                                 zip(QWPREV_CONTROL, x))
                      for (i, _), x in zip(con, vals))
    if any(x != vals[0] for x in vals[1:]):
        return False, f"qwprev rangos MAL los rangos no coinciden ({texto})"
    d = dict(zip(QWPREV_CONTROL, vals[0]))
    if exigir_datos and d["filas"] == 0:
        return False, f"qwprev rangos MAL ningun rango guardo filas ({texto})"
    return True, (f"qwprev rangos ok  {len(con)} rangos iguales: llamadas "
                  f"{d['llamadas']}, filas guardadas {d['filas']}, suma de tokens "
                  f"{d['suma_tokens']}, suma de log p (en entero, cuantizada) "
                  f"{d['suma_lp']}, top {d['suma_top']}")


def anotar_copia(p: Panel, texto: str) -> bool:
    ok, filas = filas_copia(texto)
    for x in filas:
        p.anotar(x)
    return ok


def resumen_arbol(p: Panel, k: str) -> bool:
    """Con el arbol: ``vivo/arbol_diag.py --resumen`` sobre la captura del arranque
    en curso (CPU), una fila por version y tramo (pasos solo cadena, hoja y rescate
    en j0, p1 que lee SK-101 contra la cadena real)."""
    # la captura de la capa (``corrector.captura``), no la de las corridas
    cap = (http("/vivo/estado", k).get("corrector") or {}).get("captura")
    carpeta = cap.get("carpeta") if isinstance(cap, dict) else None
    if not carpeta:
        p.anotar("forma arbol  MAL el engine no publica la carpeta de la captura "
                 "de la capa")
        return False
    p.etapa("resumen de la forma del arbol", 600)
    r = subprocess.run([sys.executable, str(AQUI / "vivo" / "arbol_diag.py"),
                        "--resumen", carpeta], capture_output=True, text=True,
                       timeout=600, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    for x in r.stdout.splitlines():
        if x.startswith("fila arbol_diag "):
            p.anotar("forma arbol  " + x[len("fila arbol_diag "):])
    if r.returncode != 0:
        p.anotar(f"forma arbol  MAL salida {r.returncode}: {ultimas(r.stderr, 3)}")
    return r.returncode == 0


_RESIDUO = re.compile(r"\[Q4 RESIDUO SK-104\][^\n]*")
_PASOS_ARBOL = re.compile(r"\[Q4 ARBOL\] \d+ pasos[^\n]*")
# el estado de las tablas de la forma (iniciales o recalibradas, reinicios, version)
_CALIBRACION = re.compile(
    r"\[Q4 ARBOL CALIBRACION\] tablas (iniciales|recalibradas [^)]*\))")
# con la recalibracion: las tablas vigentes y las muestras (``arbol_runner_q4``)
_CALIBRACION_VIG = re.compile(r"\[Q4 ARBOL CALIBRACION\] (vigentes: [^\n]*)")


def anotar_arbol(p: Panel) -> bool:
    """Con el arbol en el engine (DECISIONES 84): del registro del contenedor, la
    fila ``vivo arbol`` del panel (la ultima linea ``[Q4 VIVO ARBOL]``, contadores
    por version de la capa desde el arranque, y los errores de la captura), la
    ultima ``[Q4 RESIDUO SK-104]`` y las compilaciones que el monitor de vLLM vio
    despues del calentamiento. Sin la linea del arbol (engine sin arbol), nada."""
    import llave_rapidas_q4
    import pruebas_q4

    texto = registro_contenedor()
    if "[Q4 VIVO ARBOL]" not in texto:
        return True
    ok, fila = llave_rapidas_q4.revisar_vivo_arbol_texto(texto)
    p.anotar(fila)
    tramo = re.findall(r"\[Q4 VIVO TRAMO\][^\n]*", texto)
    p.anotar(f"vivo tramo   {'ok ' if tramo else 'MAL'} lineas {len(tramo)}; "
             f"{tramo[-1] if tramo else 'sin linea [Q4 VIVO TRAMO]'}")
    ok = ok and bool(tramo)
    pasos = _PASOS_ARBOL.findall(texto)
    p.anotar(f"arbol pasos  {pasos[-1] if pasos else '- (menos de 2000 pasos)'}")
    calib = _CALIBRACION.findall(texto)
    vig = _CALIBRACION_VIG.findall(texto)
    p.anotar("arbol calib  " + (calib[-1] if calib
                                else "- (sin linea [Q4 ARBOL CALIBRACION])")
             + (f"; {vig[-1]}" if vig else ""))
    residuo = _RESIDUO.findall(texto)
    p.anotar(f"residuo      {'ok ' if residuo else 'MAL'} lineas {len(residuo)}; "
             f"{residuo[-1] if residuo else 'sin linea [Q4 RESIDUO SK-104]'}")
    jit = collections.Counter(m.group(2) for ln in texto.splitlines()
                              if (m := pruebas_q4._JIT.search(ln)))
    p.anotar(f"jit          {sum(jit.values())} despues del arranque (una por kernel): "
             + (", ".join(f"{k} x{v}" for k, v in jit.most_common()) or "-"))
    return ok and bool(residuo)


CAPAS_PRUEBA = candado_gpu.datos() / "t" / "borrador_vivo" / "capas_prueba"


def opciones_vivo():
    """``vllm/idiotsavant/vivo/opciones.py`` de ESTE arbol, cargado por ruta (solo
    biblioteca estandar arriba): el ``.venv`` del panel resuelve ``vllm`` del arbol
    principal, que puede no tener ``vivo/``, y ``grupo`` tiene que ser el mismo hash
    que usa el servidor."""
    import importlib.util

    ruta = AQUI.parents[2] / "vllm" / "idiotsavant" / "vivo" / "opciones.py"
    spec = importlib.util.spec_from_file_location("_opciones_vivo_engine", ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ids_por_grupo(por_ciento: int, n: int) -> tuple[list[str], list[str]]:
    """``X-Request-Id`` (el id externo es ``chatcmpl-<id>``) de ``n`` pedidos del
    grupo vivo y ``n`` del de control, por el mismo hash que el servidor."""
    opciones = opciones_vivo()
    out: dict[int, list[str]] = {opciones.VIVO: [], opciones.CONTROL: []}
    for i in range(10000):
        x = f"vivoeng-{i}"
        g = opciones.grupo(f"chatcmpl-{x}", por_ciento)
        if len(out[g]) < n:
            out[g].append(x)
        if all(len(v) == n for v in out.values()):
            break
    return out[opciones.VIVO], out[opciones.CONTROL]


def taus(textos: list[str] | None) -> list[tuple[str, list[float]]]:
    """``--tau TRAMO=v0,v1,...`` (una por tramo) -> [(tramo, valores)]."""
    out = []
    for t in textos or []:
        tramo, _, vals = t.partition("=")
        if not vals:
            raise SystemExit(f"--tau {t!r}: va TRAMO=v0,v1,...")
        out.append((tramo.strip(), [float(x) for x in vals.split(",")]))
    return out


def cuerpos(a: argparse.Namespace, neutros: bool = False) -> list[tuple[str, dict]]:
    """(tipo, cuerpo) de ``--tau``, ``--minp``, ``--beta`` y ``--decaimiento``;
    ``neutros``: los mismos tramos con tau 1, minp 1, beta 0 y decaimiento 0."""
    out = []
    for tipo, campo, textos, neutro in (
            ("temperatura", "valores", a.tau, 1.0),
            ("minp", "valores", a.minp, 1.0),
            ("memoria", "beta", getattr(a, "beta", None), 0.0),
            ("memoria", "decaimiento", getattr(a, "decaimiento", None), 0.0)):
        for tramo, valores in taus(textos):
            v = [neutro] * len(valores) if neutros else valores
            out.append((tipo, {"tramo": tramo, campo: v}))
    for campo, textos, neutro, leer in (
            ("forma", getattr(a, "forma", None), "decae", str),
            ("vida", getattr(a, "vida", None), 0.0, float)):
        for t in textos or []:
            tramo, _, val = t.partition("=")
            if not val:
                raise SystemExit(f"--{campo} {t!r}: va TRAMO=valor")
            out.append(("memoria", {"tramo": tramo.strip(),
                                    campo: neutro if neutros else leer(val.strip())}))
    if getattr(a, "siembra", None) is not None:
        out.append(("memoria", {"tramos": [0, 1, 2],
                                "siembra": 0 if neutros else int(a.siembra)}))
    return out


# beta plana por tramo de las fases viejas de la memoria (alternar, calibrar,
# tamanos, ruido); ``tasas`` y ``opencode`` van con ``--beta-lista`` (por defecto
# 0/0/0: el empujon fijo ya no va en el servicio)
BETA_LISTA = (1.0, 1.0, 2.0)


def beta_lista(a: argparse.Namespace) -> tuple[float, ...]:
    """``--beta-lista`` (p/r/h separados por coma) como tupla de tres."""
    try:
        b = tuple(float(x) for x in str(a.beta_lista).split(","))
    except ValueError:
        b = ()
    if len(b) != len(BETA_LISTA) or any(not 0 <= x < 100 for x in b):
        raise SystemExit(f"--beta-lista {a.beta_lista!r}: tres numeros >= 0 "
                         "(pensamiento,respuesta,herramienta)")
    return b


def ordenes_lista(p: Panel, k: str, n: int | tuple[int, ...], P: int | None = None,
                  listas: str = "compartida", cruce: float = 0.0,
                  beta: tuple[float, ...] = BETA_LISTA) -> None:
    """``--lista N``: la memoria corta prendida de una vez en el grupo vivo: ``n``
    lugares en uso (un entero, o uno por tramo pensamiento/respuesta/herramienta;
    con ``listas`` por_tramo, el cupo de la lista de cada tramo), beta plana
    ``beta`` por tramo (en todas las posiciones), siembra 0 (lista vacia al empezar
    cada pedido) y ``cruce``."""
    if P is None:
        P = int(http("/vivo/estado", k)["posiciones"])
    ns = (n,) * len(beta) if isinstance(n, int) else tuple(n)
    if listas == "compartida" and len(set(ns)) > 1:
        raise SystemExit(f"n {ns} distintos por tramo van con listas por_tramo (en "
                         "la compartida vale el n del tramo de entrada)")
    for t, b in enumerate(beta):
        orden(p, k, "memoria", {"tramos": [t], "beta": [b] * P, "n": int(ns[t])})
    cuerpo = {"tramos": [0, 1, 2], "forma": "plana", "siembra": 0}
    if listas != "compartida" or cruce:
        cuerpo.update(listas=listas, cruce=float(cruce))
    orden(p, k, "memoria", cuerpo)


def poner_ordenes(p: Panel, k: str, a: argparse.Namespace) -> None:
    """Las ordenes de ``--tau``, ``--minp`` y beta al grupo vivo; si una se corta,
    neutro."""
    try:
        if getattr(a, "lista", None):
            b = beta_lista(a)
            ordenes_lista(p, k, a.lista, listas=a.listas, cruce=a.cruce, beta=b)
            p.anotar(f"lista        n {a.lista}, beta por tramo "
                     f"{'/'.join(f'{x:g}' for x in b)} (--beta-lista), siembra 0")
            if a.beta_pares:
                orden(p, k, "memoria", {"tramos": [0, 1, 2],
                                        "beta_pares": float(a.beta_pares)},
                      "vivo_engine opencode")
                p.anotar(f"lista        beta_pares {a.beta_pares:g} en los tres "
                         f"tramos (--beta-pares)")
        for tipo, cuerpo in cuerpos(a):
            orden(p, k, tipo, cuerpo, "vivo_engine opencode")
    except (SystemExit, Exception):
        volver_neutro(p, k, a, "vivo_engine opencode (tau, minp o beta cortada)")
        raise


def volver_neutro(p: Panel, k: str, a: argparse.Namespace, motivo: str) -> None:
    """Sin ``--respetar-capa``: ``neutro`` (alfa 0, tau 1, minp 1 y beta 0 en todo).
    Con ``--respetar-capa``: solo tau 1, minp 1 y beta 0 en los tramos de
    ``--tau``/``--minp``/``--beta``/``--decaimiento``; alfa y ranuras no se
    tocan."""
    if not getattr(a, "respetar_capa", False):
        orden(p, k, "neutro", {}, motivo)
        return
    for tipo, cuerpo in cuerpos(a, neutros=True):
        orden(p, k, tipo, cuerpo, motivo)


def texto_capa(est: dict) -> str:
    """alfa y ranura por tramo, version de cada ranura usada, tau y minp por tramo
    (de ``/vivo/estado``)."""
    alfa, ranura = est.get("alfa_tramo") or [], est.get("ranura_tramo") or []
    vers = est.get("version_ranura") or []
    partes = []
    for i, t in enumerate(vivo_carga.TRAMOS):
        a_ = alfa[i] if i < len(alfa) else None
        s_ = ranura[i] if i < len(ranura) else None
        v_ = vers[s_] if isinstance(s_, int) and 0 <= s_ < len(vers) else None
        tau = (est.get("tau_tramo") or [[]] * 3)[i] if i < 3 else []
        mp = (est.get("minp_tramo") or [[]] * 3)[i] if i < 3 else []
        beta = ""
        if est.get("beta_tramo") is not None:
            bp = est["beta_tramo"][i] if i < 3 else []
            bd = (est.get("decaimiento_tramo") or [[]] * 3)[i] if i < 3 else []
            fo = (est.get("forma_tramo") or [None] * 3)[i] if i < 3 else None
            vi = (est.get("vida_tramo") or [None] * 3)[i] if i < 3 else None
            beta = f" beta {bp} decaimiento {bd} forma {fo} vida {vi}"
        partes.append(f"{t} alfa {a_} ranura {s_} v{v_} tau "
                      f"{sorted(set(tau)) if tau else '?'} minp "
                      f"{sorted(set(mp)) if mp else '?'}{beta}")
    return "; ".join(partes) + f"; control {est.get('control_por_ciento_api')} %"


def cuentas_tramo(antes: dict, despues: dict) -> dict:
    """Del grupo vivo entre dos lecturas de /metrics: {(tramo, "pasos"),
    (tramo, "acept"), (tramo, j)} con j la posicion (aceptados en j)."""
    pre = vivo_carga.PREFIJO
    pos = sorted({int(dict(et)["posicion"]) for (n, et) in despues
                  if n == f"{pre}aceptados_pos_total"})
    out = {}
    for t in vivo_carga.TRAMOS:
        f = {"tramo": t, "grupo": "vivo"}
        out[(t, "pasos")] = vivo_carga.delta(antes, despues, f"{pre}pasos_total", **f)
        out[(t, "acept")] = vivo_carga.delta(antes, despues, f"{pre}aceptados_total",
                                             **f)
        for j in pos:
            out[(t, j)] = vivo_carga.delta(antes, despues,
                                           f"{pre}aceptados_pos_total",
                                           posicion=str(j), **f)
    return out


def sumar_cuentas(acum: dict, c: dict) -> None:
    for x, v in c.items():
        acum[x] = acum.get(x, 0.0) + v


def texto_alternado(acum: dict[str, dict]) -> list[str]:
    """Por tramo (grupo vivo): aceptados por paso y por posicion con la orden
    (``con``) y en ``neutro``, y la diferencia con menos neutro."""
    filas = []
    for t in vivo_carga.TRAMOS:
        partes, por = [], {}
        for cond in ("con", "neutro"):
            c = acum.get(cond, {})
            n = c.get((t, "pasos"), 0.0)
            pos = sorted(j for (tt, j) in c if tt == t and isinstance(j, int))
            por[cond] = (n, c.get((t, "acept"), 0.0) / n if n else float("nan"),
                         [c[(t, j)] / n if n else float("nan") for j in pos])
            partes.append(f"{cond} {por[cond][1]:.3f} ({n:.0f} pasos; "
                          + " / ".join(f"{x:.2f}" for x in por[cond][2]) + ")")
        d = por["con"][1] - por["neutro"][1]
        dpos = [x - y for x, y in zip(por["con"][2], por["neutro"][2])]
        filas.append(f"{t}: " + ", ".join(partes) + f"; diferencia {d:+.3f} ("
                     + " / ".join(f"{x:+.2f}" for x in dpos) + ")")
    return filas


def orden(p: Panel, k: str, tipo: str, cuerpo: dict,
          motivo: str = "vivo_engine actuadores") -> dict:
    """Una orden: los dos rangos con la misma suma de verificacion (chequeo 4)."""
    import urllib.error

    try:
        r = http(f"/vivo/{tipo}", k, {**cuerpo, "motivo": motivo})
    except urllib.error.HTTPError as e:
        p.anotar(f"orden        MAL {tipo} {cuerpo}: {e.code} {e.read()[:300]!r}")
        raise SystemExit(f"orden {tipo} rechazada") from None
    res = r.get("resultados", [])
    sumas = [x.get("suma") for x in res]
    ok = len(sumas) == 2 and sumas[0] == sumas[1] and all(
        s and s.get("espejo") and s.get("ranura0_cero") for s in sumas)
    est = http("/vivo/estado", k)
    ok = ok and bool(est.get("rangos_iguales"))
    p.anotar(f"suma         {'ok ' if ok else 'MAL'} {tipo}: {len(res)} rangos, tablas "
             f"{[(s or {}).get('tablas', '')[:12] for s in sumas]}, rangos_iguales "
             f"{est.get('rangos_iguales')}; despues "
             f"{res[0].get('despues') if res else None}")
    if not ok:
        raise SystemExit(f"orden {tipo}: las sumas de los rangos no coinciden")
    return r


def _huella(r: dict) -> str:
    import hashlib

    return hashlib.sha256(json.dumps([r.get("contenido"), r.get("razonamiento"),
                                      r.get("llamadas")], ensure_ascii=False)
                          .encode()).hexdigest()[:16]


# El chequeo de salud del contenedor (``POST /v1/completions`` con max_tokens 16,
# ~1 por minuto): pedidos terminados con <= SALUD_TOKENS tokens generados
# (``vllm:request_generation_tokens`` cubeta le=20); los medidos generan miles.
SALUD_TOKENS = 20


def _salud(antes: dict, despues: dict) -> int:
    """Pedidos cortos (el chequeo de salud) terminados en el intervalo."""
    return int(vivo_carga.delta(antes, despues,
                                "vllm:request_generation_tokens_bucket",
                                le=f"{float(SALUD_TOKENS)}"))


def _salud_real(antes: dict, despues: dict, tokens_propios) -> int:
    """Chequeos de salud terminados en el intervalo, sin contar el pedido medido
    cuando el mismo genero <= SALUD_TOKENS (cae en la misma cubeta)."""
    propio = int(tokens_propios is not None and 0 < tokens_propios <= SALUD_TOKENS)
    return max(_salud(antes, despues) - propio, 0)


def _ajenos(antes: dict, despues: dict, salud: int) -> int:
    """Pedidos que no son el medido ni el chequeo de salud y tocaron el intervalo:
    los que terminaron en el (``vllm:request_success`` menos el propio y los
    ``salud`` chequeos reales) y los que estaban corriendo al empezar o al
    terminar."""
    hechos = vivo_carga.delta(antes, despues, "vllm:request_success_total")
    corriendo = (vivo_carga.suma(antes, "vllm:num_requests_running")
                 + vivo_carga.suma(despues, "vllm:num_requests_running"))
    return int(max(hechos - 1 - salud, 0) + corriendo)


def tanda(p: Panel, k: str, ids: dict[str, list[str]], casos: list[str],
          etiqueta: str, semilla: int = 4321, por_pedido: bool = False,
          solo: set[str] | None = None,
          dados: dict[str, tuple[dict, dict]] | None = None,
          lista: bool = False, alternar: bool = False,
          forma_dato: bool = False, repetir_salud: bool = False) -> dict:
    """Cada caso con cada id de cada grupo, de a uno, con semilla fija (con
    ``por_pedido``, distinta para el j-esimo id de cada grupo: la misma serie en
    los dos grupos). Devuelve {(grupo, caso, id): {huella, tg, tramo: (pasos,
    aceptados, propuestos)}} con las cuentas de ``vllm:q4_vivo_*`` de ese pedido
    solo (su grupo). ``repetir_salud``: un chequeo de salud en el intervalo repite
    el pedido (solo donde se comparan huellas de pedidos cortos: el chequeo
    comparte el lote y cambia los bits; un pedido largo lo cruza casi siempre)."""
    out = {}
    for grupo, xs in ids.items():
        for j, x in enumerate(xs):
            base = semilla + (100 * j if por_pedido else 0)
            for i, caso in enumerate(casos):
                if solo is not None and caso not in solo:
                    continue   # misma semilla por posicion en ``casos``
                # Las cuentas son las del intervalo: un pedido ajeno en el medio
                # (chequeo de salud, otro cliente) las ensucia, y comparte el lote
                # (otros bits: la huella cambia). Se repite el pedido (misma semilla
                # e id) hasta que el intervalo sea solo suyo.
                for intento in range(1, 6):
                    antes = vivo_carga.metricas(URL)
                    r, motivo = vivo_carga.un_pedido(
                        URL, k, caso, base + i, cabeceras={"X-Request-Id": x},
                        cuerpo_caso=(dados or {}).get(caso))
                    despues = vivo_carga.metricas(URL)
                    forma = []
                    if (alternar or forma_dato) and motivo and not r.get("error"):
                        # con alternar o en las tasas, la forma del pedido (largo
                        # minimo, tokens por tramo, sin respuesta) es dato: las
                        # cuentas por token no dependen de como termino
                        forma, motivo = motivo, []
                        r["mal"] = False
                    salud = _salud_real(antes, despues, r.get("tokens"))
                    ajenos = _ajenos(antes, despues, salud)
                    if salud:
                        # con repetir_salud se repite: el chequeo comparte el lote
                        # con el pedido medido y cambia sus bits (16-12: una huella
                        # distinta en costo); si no, es dato (apenas toca las cuentas)
                        p.anotar(f"salud        {etiqueta} {grupo} {caso} {x}: "
                                 f"{salud} del chequeo de salud en el intervalo"
                                 + (f" (intento {intento}); se repite"
                                    if repetir_salud else " (dato)"))
                    if not ajenos and not (salud and repetir_salud):
                        break
                    if ajenos:
                        p.anotar(f"ajenos       {etiqueta} {grupo} {caso} {x}: "
                                 f"{ajenos} pedidos ajenos en el intervalo (intento "
                                 f"{intento}); se repite")
                    time.sleep(2)
                else:
                    p.anotar(f"ajenos       MAL {etiqueta} {grupo} {caso} {x}: 5 "
                             "intentos con pedidos ajenos o chequeos de salud en el "
                             "intervalo")
                    r["mal"], motivo = True, "pedidos ajenos en el intervalo"
                tr = {}
                for t in vivo_carga.TRAMOS:
                    tr[t] = tuple(int(vivo_carga.delta(
                        antes, despues, f"{vivo_carga.PREFIJO}{n}_total", tramo=t,
                        grupo=grupo)) for n in ("pasos", "aceptados", "propuestos"))
                out[(grupo, caso, x)] = {"huella": _huella(r), "tg": r.get("tg"),
                                         "tramos": tr, "mal": r["mal"],
                                         "tokens": r.get("tokens", 0),
                                         "decode_s": r.get("decode_s", 0.0),
                                         "prompt": r.get("prompt", 0)}
                tok_tr = {t: int(v["tokens"])
                          for t, v in (r.get("tramos") or {}).items()}
                out[(grupo, caso, x)]["tokens_tramo"] = tok_tr
                if lista or alternar:
                    # la lista (y lo alternado) de este pedido, por su id, recien
                    # terminado (el siguiente con el mismo id la empieza de nuevo)
                    mem = http("/vivo/estado", k).get("memoria") or {}
                    out[(grupo, caso, x)]["lista"] = mem.get("lista", {}).get(
                        "pedidos", {}).get(f"chatcmpl-{x}")
                    out[(grupo, caso, x)]["alternar"] = (
                        mem.get("alternar") or {}).get("pedidos", {}).get(
                        f"chatcmpl-{x}")
                p.anotar(f"pedido       {etiqueta} {grupo} {caso} {x}: huella "
                         f"{_huella(r)}, entrada {r.get('prompt')} tokens, "
                         f"{r.get('tokens')} tokens, fin {r.get('fin')}, llamadas "
                         f"{[c.get('nombre') for c in r.get('llamadas') or []]}, "
                         f"semilla {base + i}, tg "
                         f"{r.get('tg') or 0:.1f} tok/s, (pasos, aceptados, "
                         f"propuestos) por tramo {tr}, tokens por tramo "
                         f"{tok_tr}" + (f"; MAL {motivo}" if motivo else "")
                         + (f"; forma (dato, no cuenta como MAL) {forma}" if forma
                            else ""))
    return out


def comparar(p: Panel, nombre: str, a: dict, b: dict, grupo: str, iguales: bool,
             que: str = "huella") -> bool:
    """Las huellas (o las cuentas de un tramo, ``que = tramo:<t>``) de ``grupo``
    iguales (``iguales``) o distintas en al menos un pedido."""
    ks = [x for x in a if x[0] == grupo]
    if que == "huella":
        dif = [x for x in ks if a[x]["huella"] != b[x]["huella"]]
    else:
        t = que.split(":", 1)[1]
        dif = [x for x in ks if a[x]["tramos"][t] != b[x]["tramos"][t]]
    ok = (not dif) if iguales else bool(dif)
    p.anotar(f"{nombre:<12} {'ok ' if ok else 'MAL'} {grupo} {que}: "
             f"{len(ks) - len(dif)} de {len(ks)} iguales "
             f"({'se esperaban todos' if iguales else 'se esperaba alguno distinto'})"
             + (f"; distintos {[(x[1], x[2]) for x in dif]}" if dif else ""))
    return ok


def capa_de_prueba(oculto: int, nombre: str, ceros: bool = False) -> str:
    """Una capa de rango 8 en ``CAPAS_PRUEBA`` (misma ruta en el contenedor): al azar
    con norma espectral 0,5 (bajo el tope por defecto 1,0), o de ceros."""
    import torch
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(1234)
    A = torch.randn(oculto, 8, generator=g, dtype=torch.float64)
    B = torch.randn(8, oculto, generator=g, dtype=torch.float64)
    if ceros:
        A.zero_()
        B.zero_()
    else:
        n = float(torch.linalg.matrix_norm(A @ B, ord=2))
        A, B = A * (0.5 / n) ** 0.5, B * (0.5 / n) ** 0.5
    CAPAS_PRUEBA.mkdir(parents=True, exist_ok=True)
    ruta = CAPAS_PRUEBA / f"{nombre}.safetensors"
    save_file({"A": A.to(torch.bfloat16).contiguous(),
               "B": B.to(torch.bfloat16).contiguous()}, str(ruta))
    return str(ruta)


def actuadores(a: argparse.Namespace, p: Panel) -> None:
    """Chequeos en vivo de A2 (engine arriba, grafos ya capturados):

    1. neutro da la misma huella que antes de tocar nada;
    2. tau != 1 en respuesta cambia las cuentas de respuesta del grupo vivo y no las
       de pensamiento (que va antes en el pedido); el control no cambia;
    3. una capa de prueba (norma 0,5) con alfa 1 cambia la salida del grupo vivo y no
       la del control; alfa 0 devuelve la huella original;
    4. las sumas de los dos rangos coinciden tras cada orden (fila ``suma``);
    5. costo: capa de ceros con alfa 1 contra neutro (tok/s; misma huella).
    """
    k = exigir_arriba(p)
    malos = 0
    est = http("/vivo/estado", k)
    P = int(est["posiciones"])
    ficha = json.loads((pathlib.Path(est["carpeta"]) / "ficha.json").read_text())
    oculto = int(ficha["oculto"])
    viv, con = ids_por_grupo(int(est["control_por_ciento"]), a.pedidos)
    ids = {"vivo": viv, "control": con}
    p.anotar(f"estado       ok  P {P}, oculto {oculto}, control "
             f"{est['control_por_ciento']} %, tau instalada "
             f"{est.get('tau_instalada')}, tope de norma {est.get('tope_norma')}; "
             f"ids vivo {viv}, control {con}")
    casos = ["razonamiento", "chat", "herramienta"]
    p.etapa("base (neutro)", 1800)
    orden(p, k, "neutro", {})
    base = tanda(p, k, ids, casos, "base", repetir_salud=True)
    p.etapa("2: tau en respuesta", 1800)
    orden(p, k, "temperatura", {"tramo": "respuesta", "valores": [0.6] * P})
    tau = tanda(p, k, ids, casos, "tau", repetir_salud=True)
    malos += not comparar(p, "tau", base, tau, "vivo", False, "tramo:respuesta")
    malos += not comparar(p, "tau", base, tau, "vivo", True, "tramo:pensamiento")
    malos += not comparar(p, "tau", base, tau, "control", True)
    p.etapa("1: neutro", 1800)
    orden(p, k, "neutro", {})
    neutro = tanda(p, k, ids, casos, "neutro", repetir_salud=True)
    for g in ids:
        malos += not comparar(p, "neutro", base, neutro, g, True)
    p.etapa("3: capa de prueba", 2400)
    capa = capa_de_prueba(oculto, "prueba_r8_n05")
    orden(p, k, "ranura", {"ranura": 1, "version": 1, "archivo": capa})
    orden(p, k, "alfa", {"tramos": [0, 1, 2], "alfa": 1.0, "ranura": 1})
    con_capa = tanda(p, k, ids, casos, "capa", repetir_salud=True)
    malos += not comparar(p, "capa", base, con_capa, "vivo", False)
    malos += not comparar(p, "capa", base, con_capa, "control", True)
    orden(p, k, "alfa", {"tramos": [0, 1, 2], "alfa": 0.0})
    sin_capa = tanda(p, k, ids, casos, "alfa 0", repetir_salud=True)
    for g in ids:
        malos += not comparar(p, "alfa 0", base, sin_capa, g, True)
    p.etapa("5: costo de la capa", 60 * 60)
    ceros = capa_de_prueba(oculto, "ceros_r8", ceros=True)
    orden(p, k, "ranura", {"ranura": 2, "version": 1, "archivo": ceros})
    solo_vivo = {"vivo": viv}
    medidas = {}
    for etiqueta, alfa in (("neutro", 0.0), ("ceros", 1.0), ("neutro", 0.0),
                           ("ceros", 1.0)):
        cuerpo = {"tramos": [0, 1, 2], "alfa": alfa}
        if alfa:
            cuerpo["ranura"] = 2
        orden(p, k, "alfa", cuerpo)
        t = tanda(p, k, solo_vivo, ["codigo", "prosa"], f"costo {etiqueta}")
        medidas.setdefault(etiqueta, []).append(t)
    tg = {e: [x["tg"] for t in ts for x in t.values() if x["tg"]]
          for e, ts in medidas.items()}
    media = {e: sum(v) / len(v) if v else 0.0 for e, v in tg.items()}
    iguales = all(medidas["ceros"][i][x]["huella"] == medidas["neutro"][i][x]["huella"]
                  for i in range(2) for x in medidas["neutro"][i])
    rel = 100 * (media["ceros"] / media["neutro"] - 1) if media["neutro"] else 0.0
    p.anotar(f"costo        {'ok ' if iguales else 'MAL'} capa de ceros con alfa 1 "
             f"{media['ceros']:.1f} tok/s contra neutro {media['neutro']:.1f} tok/s "
             f"({rel:+.1f} %), {len(tg['ceros'])} y {len(tg['neutro'])} pedidos; "
             f"huellas {'iguales' if iguales else 'DISTINTAS'} (la capa de ceros no "
             "cambia nada)")
    malos += not iguales
    orden(p, k, "neutro", {})
    malos += sum(1 for t in (base, tau, neutro, con_capa, sin_capa)
                 for x in t.values() if x["mal"])
    if malos:
        raise SystemExit(f"{malos} chequeos MAL")


MEMORIA_HOY = SALIDA / "memoria_hoy.json"
MEMORIA_CON = SALIDA / "memoria_con.json"
# casos largos de vivo_carga (contexto de agente >= 5 mil tokens, salida >= 2 mil)
CASOS_MEMORIA = ["modulo", "archivo", "razonar"]


def _archivo_beta(n: int) -> pathlib.Path:
    """Pasada con beta del grupo vivo con la ventana de ``n`` palabras."""
    return SALIDA / f"memoria_beta_{n}.json"


def _guardar(ruta: pathlib.Path, t: dict) -> None:
    ruta.write_text(json.dumps({"|".join(x): v for x, v in t.items()},
                               ensure_ascii=False))


def _leer(ruta: pathlib.Path) -> dict:
    t = {tuple(x.split("|")): v for x, v in json.loads(ruta.read_text()).items()}
    for v in t.values():
        v["tramos"] = {tr: tuple(c) for tr, c in v["tramos"].items()}
    return t


def _medida(t: dict, sel) -> dict:
    """Tokens, segundos de generacion, pasos y aceptados de los pedidos ``sel``."""
    xs = [v for x, v in t.items() if sel(x)]
    pasos = sum(c[0] for v in xs for c in v["tramos"].values())
    acept = sum(c[1] for v in xs for c in v["tramos"].values())
    tok = sum(v.get("tokens", 0) for v in xs)
    seg = sum(v.get("decode_s", 0.0) for v in xs)
    return {"n": len(xs), "tokens": tok, "seg": seg, "pasos": pasos, "acept": acept,
            "tok_s": tok / seg if seg else 0.0,
            "ms_paso": 1000 * seg / pasos if pasos else 0.0,
            "acept_paso": acept / pasos if pasos else 0.0,
            "entrada": min((v.get("prompt", 0) for v in xs), default=0)}


def filas_velocidad(p: Panel, etiqueta: str, t: dict) -> dict:
    """tok/s por caso y total (tokens sobre segundos de generacion), ms por paso y
    aceptados por paso."""
    casos = sorted({x[1] for x in t})
    for c in casos:
        m = _medida(t, lambda x, c=c: x[1] == c)
        p.anotar(f"velocidad    {etiqueta} {c}: {m['n']} pedidos, entrada minima "
                 f"{m['entrada']} tokens, {m['tokens']} tokens en {m['seg']:.1f} s = "
                 f"{m['tok_s']:.1f} tok/s, {m['pasos']} pasos, "
                 f"{m['acept_paso']:.3f} aceptados por paso, {m['ms_paso']:.2f} ms "
                 "por paso")
    m = _medida(t, lambda x: True)
    p.anotar(f"velocidad    {etiqueta} total: {m['tokens']} tokens en {m['seg']:.1f} s "
             f"= {m['tok_s']:.1f} tok/s, {m['ms_paso']:.2f} ms por paso, "
             f"{m['acept_paso']:.3f} aceptados por paso")
    return m


def comparar_hoy_con(p: Panel, hoy: dict, con: dict) -> int:
    """Huellas del neutro con la pieza iguales a las de hoy (los dos grupos), y el
    costo: ms por paso y tok/s, por caso y total."""
    comunes = set(hoy) & set(con)
    hoy = {x: v for x, v in hoy.items() if x in comunes}
    con = {x: v for x, v in con.items() if x in comunes}
    p.anotar(f"comparacion  {len(comunes)} pedidos en los dos archivos (grupo, caso, "
             f"id con la misma semilla)")
    malos = 0 if comunes else 1
    for g in sorted({x[0] for x in comunes}):
        malos += not comparar(p, "neutro", hoy, con, g, True)
    for c in sorted({x[1] for x in hoy}) + [None]:
        def sel(x, c=c):
            return c is None or x[1] == c
        a, b = _medida(hoy, sel), _medida(con, sel)
        ms = 100 * (b["ms_paso"] / a["ms_paso"] - 1) if a["ms_paso"] else 0.0
        ts = 100 * (b["tok_s"] / a["tok_s"] - 1) if a["tok_s"] else 0.0
        p.anotar(f"costo        {c or 'total'}: {b['ms_paso']:.2f} ms por paso con la "
                 f"pieza en neutro contra {a['ms_paso']:.2f} hoy ({ms:+.2f} %); "
                 f"{b['tok_s']:.1f} contra {a['tok_s']:.1f} tok/s ({ts:+.2f} %); "
                 f"pasos {b['pasos']} y {a['pasos']}")
    return malos


# Casos cortos del 15-12 (vivo_engine 265b31beee: semilla 4321 + i en este orden,
# sin semilla por pedido). Repiten entre pasadas; huellas de avance_memoria.log del
# 15-12 20:12 y 20:52 («neutro ok ... 8 de 8 iguales»), las mismas en los dos
# grupos y en cada id. Los largos no repiten entre pasadas (TODO.md).
CASOS_CORTOS = ["razonamiento", "chat", "herramienta", "codigo"]
HUELLAS_CORTAS_1512 = {"razonamiento": "11963888b2bc76be",
                       "chat": "c41402d8cb1cbb4b",
                       "herramienta": "d2387d38e0935483",
                       "codigo": "37c170fa7b097733"}


def fase_neutro(p: Panel, k: str, ids: dict, est: dict, cortos: bool = False) -> int:
    """Huellas en neutro, sin pisar ninguna referencia, contra la pasada anterior
    de la misma fase (repetibilidad) y: con ``cortos`` (``--casos cortos``, la
    prueba de mismos bits), los cuatro casos cortos con la semilla del 15-12 contra
    ``HUELLAS_CORTAS_1512``; si no, los largos de ``CASOS_MEMORIA`` contra
    ``MEMORIA_CON`` y ``MEMORIA_HOY`` (no repiten entre pasadas: solo dato). Con la
    capa correctora, fila ``capa`` con la ranura en servicio (tiene que ser 0)."""
    orden(p, k, "neutro", {})
    c = est.get("corrector")
    if c is not None:
        p.anotar(f"capa         {'ok ' if int(c.get('usar', -1)) == 0 else 'MAL'} "
                 f"ranura en servicio {c.get('usar')}, version {c.get('version')}")
    nombre_f = "memoria_neutro_cortos_" if cortos else "memoria_neutro_"
    previas = sorted(SALIDA.glob(f"{nombre_f}{'' if cortos else '2'}*.json"))
    # el arranque del contenedor (solo StartedAt) y el codigo montado: la pasada
    # cuenta las de esta fase desde ese arranque
    arranque = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}}",
                               CONTENEDOR], capture_output=True, text=True,
                              timeout=60).stdout.strip()
    raiz = AQUI.parents[2]
    commit = subprocess.run(["git", "-C", str(raiz), "rev-parse", "--short=10",
                             "HEAD"], capture_output=True, text=True).stdout.strip()
    sucio = subprocess.run(["git", "-C", str(raiz), "status", "--porcelain",
                            "--untracked-files=no"], capture_output=True,
                           text=True).stdout.strip()
    pasada = 1 + sum(1 for r in previas
                     if next(iter(json.loads(r.read_text()).values()),
                             {}).get("arranque") == arranque)
    p.anotar(f"pasada       {pasada} desde el arranque {arranque}; codigo {commit}"
             + (" con cambios sin commitear" if sucio else "")
             + f"; casos {'cortos' if cortos else 'largos'}")
    if cortos:
        t = tanda(p, k, ids, CASOS_CORTOS, "neutro", repetir_salud=True)
    else:
        t = tanda(p, k, ids, CASOS_MEMORIA, "neutro", por_pedido=True)
    for v in t.values():
        v.update(arranque=arranque, pasada=pasada, commit=commit, sucio=bool(sucio),
                 capa=c is not None)
    _guardar(SALIDA / f"{nombre_f}{time.strftime('%Y%m%d-%H%M%S')}.json", t)
    filas_velocidad(p, "neutro", t)
    malos = sum(1 for v in t.values() if v["mal"])
    if c is not None:
        malos += int(c.get("usar", -1)) != 0
    # la pasada anterior de esta misma fase: si no repite, la prueba no es
    # determinista como esta y las otras comparaciones no dicen nada
    refs: list[tuple[str, dict]] = []
    if previas:
        refs.append((f"anterior {previas[-1].name}", _leer(previas[-1])))
    if cortos:
        refs.append(("15-12 huellas cortas",
                     {x: {"huella": HUELLAS_CORTAS_1512[x[1]]} for x in t}))
    else:
        refs += [(f"con {MEMORIA_CON.name}", _leer(MEMORIA_CON)),
                 (f"hoy {MEMORIA_HOY.name}", _leer(MEMORIA_HOY))]
    for nombre, ref in refs:
        comunes = set(ref) & set(t)
        p.anotar(f"referencia   {nombre}: {len(comunes)} pedidos comunes")
        if not comunes:
            malos += 1
            continue
        r = {x: v for x, v in ref.items() if x in comunes}
        n = {x: v for x, v in t.items() if x in comunes}
        for g in sorted({x[0] for x in comunes}):
            malos += not comparar(p, f"neutro {nombre.split()[0]}", r, n, g, True)
    return malos


# (nombre, orden medir): de todo prendido a todo apagado; la capa en la ranura 0
COSTO_PARTES = [
    ("todo", {"senales": True, "anotar": True, "captura": True, "cada": 1}),
    ("sin captura", {"senales": True, "anotar": True, "captura": False, "cada": 1}),
    ("sin captura ni anotar", {"senales": True, "anotar": False, "captura": False,
                               "cada": 1}),
    ("nada", {"senales": False, "anotar": False, "captura": False, "cada": 1}),
    ("captura 1 de 8", {"senales": True, "anotar": True, "captura": True,
                        "cada": 8}),
]


def fase_costo(p: Panel, k: str, ids: dict, est: dict, vueltas: int = 2) -> int:
    """Costo por paso de cada parte de la capa correctora (engine con
    ``--corrector``, ranura 0): los casos cortos del grupo vivo con cada
    configuracion de ``COSTO_PARTES`` (orden ``medir``), ``vueltas`` veces
    intercaladas; fila ``costo`` por configuracion (ms por paso, mediana de las
    vueltas, contra ``nada``) y huellas iguales en todas (ranura 0 = mismos bits);
    contra la pasada sin la capa de ``memoria_neutro_cortos_*`` (la ultima sin
    ``capa``) si esta. Al final todo prendido."""
    import numpy as np

    c = est.get("corrector")
    if c is None:
        p.anotar("costo        MAL el engine no trae la capa (subir --corrector)")
        return 1
    if int(c.get("usar", -1)) != 0:
        p.anotar(f"costo        MAL la ranura en servicio es {c.get('usar')}: va 0")
        return 1
    orden(p, k, "neutro", {})
    viv = {"vivo": ids["vivo"]}
    medidas: dict[str, list[dict]] = {n: [] for n, _ in COSTO_PARTES}
    huellas: dict[str, set] = {}
    malos = 0
    try:
        for v in range(vueltas):
            for nombre, m in COSTO_PARTES:
                try:
                    r = http("/vivo/corrector", k, {"accion": "medir", **m})
                except urllib.error.HTTPError as e:
                    p.anotar(f"costo        MAL orden medir {m}: {e.code} "
                             f"{e.read()[:300]!r}")
                    return malos + 1
                medir = [x.get("despues", {}).get("medir")
                         for x in r.get("resultados", [])]
                if not medir or any(x != m for x in medir):
                    p.anotar(f"costo        MAL orden medir {m}: quedo {medir}")
                    return malos + 1
                t = tanda(p, k, viv, CASOS_CORTOS, f"costo {nombre} {v + 1}",
                          repetir_salud=True)
                malos += sum(1 for x in t.values() if x["mal"])
                medidas[nombre].append(_medida(t, lambda x: True))
                for x, val in t.items():
                    huellas.setdefault(x, set()).add(val["huella"])
    finally:
        http("/vivo/corrector", k, {"accion": "medir", **COSTO_PARTES[0][1]})
    base = float(np.median([m["ms_paso"] for m in medidas["nada"]]))
    for nombre, _ in COSTO_PARTES:
        ms = [m["ms_paso"] for m in medidas[nombre]]
        med = float(np.median(ms))
        p.anotar(f"costo        {nombre}: {med:.2f} ms por paso (vueltas "
                 f"{', '.join(f'{x:.2f}' for x in ms)}), {med - base:+.2f} ms contra "
                 f"nada; {medidas[nombre][0]['acept_paso']:.3f} aceptados por paso")
    # la ultima pasada de los cortos sin la capa (las de antes del campo capa:
    # la primera, 16-12 04:07, fue sin la capa)
    sin = sorted(SALIDA.glob("memoria_neutro_cortos_*.json"))
    for r in [*reversed(sin), *sin[:1]]:
        t0 = {x: v for x, v in _leer(r).items() if x[0] == "vivo"}
        primero = next(iter(t0.values()), {})
        if t0 and (primero.get("capa") is False
                   or ("capa" not in primero and r == sin[0])):
            m0 = _medida(t0, lambda x: True)
            p.anotar(f"costo        sin la capa ({r.name}, vivo): {m0['ms_paso']:.2f} "
                     f"ms por paso; nada {base - m0['ms_paso']:+.2f} ms contra eso")
            break
    distintas = {x[1:]: h for x, h in huellas.items() if len(h) > 1}
    p.anotar(f"huellas      {'ok ' if not distintas else 'MAL'} las mismas en todas "
             f"las configuraciones ({len(huellas)} pedidos)"
             + (f"; distintas {list(distintas)}" if distintas else ""))
    return malos + bool(distintas)


def _aceptados_por_paso(t: dict, grupo: str) -> float:
    pasos = sum(v["tramos"][tr][0] for x, v in t.items() if x[0] == grupo
                for tr in v["tramos"])
    acept = sum(v["tramos"][tr][1] for x, v in t.items() if x[0] == grupo
                for tr in v["tramos"])
    return acept / pasos if pasos else 0.0


def _por_tramo(t: dict, grupo: str) -> str:
    """Aceptados por paso de ``grupo`` en cada tramo (y sus pasos)."""
    partes = []
    for tr in vivo_carga.TRAMOS:
        pasos = sum(v["tramos"][tr][0] for x, v in t.items() if x[0] == grupo)
        acept = sum(v["tramos"][tr][1] for x, v in t.items() if x[0] == grupo)
        partes.append(f"{tr} {acept / pasos if pasos else 0.0:.3f} ({pasos} pasos)")
    return ", ".join(partes)


def _tg(t: dict) -> float:
    v = [x["tg"] for x in t.values() if x["tg"]]
    return sum(v) / len(v) if v else 0.0


def cuentas_memoria(p: Panel, nombre: str, antes: dict, despues: dict) -> bool:
    """Filas de las cuentas de ``/vivo/estado`` ``memoria`` del intervalo y la de
    ``nombre`` (emitidas en los 16 con beta: vivo > 0, control 0)."""
    nombres = despues.get("cuentas", [])
    for clave in sorted(x for x in despues if "/" in x):
        d = [b - c for b, c in zip(despues[clave]["total"], antes[clave]["total"])]
        if any(d):
            p.anotar(f"cuentas      {clave}: " + ", ".join(
                f"{n} {v}" for n, v in zip(nombres, d)))
    cb = [i for i, n in enumerate(nombres) if n.endswith("con_beta")]

    def con_beta_de(grupo: str) -> int:
        return sum(despues[c]["total"][i] - antes[c]["total"][i]
                   for c in despues if c.startswith(grupo + "/") for i in cb)

    vivo_cb, control_cb = con_beta_de("vivo"), con_beta_de("control")
    ok = vivo_cb > 0 and control_cb == 0
    p.anotar(f"{nombre:<12} {'ok ' if ok else 'MAL'} emitidas en los 16 con beta: "
             f"vivo {vivo_cb}, control {control_cb} (se esperan > 0 y 0)")
    return ok


TRAMO_MIN_TOKENS = 50


def filas_lista_pedidos(p: Panel, nom: str, t: dict, grupo: str = "vivo",
                        por_tramo: bool = False) -> int:
    """Filas ``lista`` de los pedidos medidos (``t``, de ``tanda`` con ``lista``)
    del ``grupo``: la lista de cada pedido leida por su id justo despues de
    terminar (``/vivo/estado`` ``memoria`` ``lista`` ``pedidos``: sin pedidos
    ajenos, reintentos ni ranuras de otros); por pedido, palabras al cerrar, llena,
    caidas, segmentos, especiales (MAL si hay) y por tramo (palabras, llenas,
    caidas); y el promedio de los medidos. Con ``por_tramo``, fila ``listas``: MAL
    si un tramo con >= ``TRAMO_MIN_TOKENS`` tokens del pedido cierra su lista sin
    palabras. Devuelve los MAL."""
    vistos, malos = [], 0
    for (g, caso, x), v in sorted(t.items()):
        if g != grupo:
            continue
        d = v.get("lista")
        if d is None:
            p.anotar(f"lista        MAL {nom} {caso} {x}: sin la lista del pedido "
                     "en el engine")
            malos += 1
            continue
        vistos.append(d)
        pt = {tr: (w["palabras"], w["llenas"], w["caidas"])
              for tr, w in d["por_tramo"].items()}
        if por_tramo:
            tok = v.get("tokens_tramo", {})
            vacios = [tr for tr, n_ in tok.items() if n_ >= TRAMO_MIN_TOKENS
                      and not d["por_tramo"].get(tr, {}).get("palabras")]
            malos += bool(vacios)
            p.anotar(f"listas       {'ok ' if not vacios else 'MAL'} {nom} {caso} "
                     f"{x}: tokens por tramo {tok}; tramos con >= "
                     f"{TRAMO_MIN_TOKENS} tokens y la lista vacia {vacios}")
        # ningun token especial en las listas al cerrar
        esp = d.get("especiales")
        mal_esp = esp is None or esp > 0
        malos += mal_esp
        p.anotar(f"lista pedido {nom} {caso} {x}: "
                 + (f"MAL especiales en la lista {esp}; " if mal_esp else "")
                 + f"palabras al cerrar {d['palabras']}, llena {d['llenas']}, caidas "
                 f"{d['caidas']}, segmentos {d['segmentos']}"
                 f"{' (abierto)' if d['abierto'] else ''}, especiales {esp}; por "
                 f"tramo (palabras, llenas, caidas) {pt}")
    if vistos:
        k = len(vistos)
        p.anotar(f"lista        {nom}: {k} pedidos medidos, palabras al cerrar "
                 f"{sum(d['palabras'] for d in vistos) / k:.0f} por pedido, llenas "
                 f"{sum(d['llenas'] for d in vistos)}, caidas "
                 f"{sum(d['caidas'] for d in vistos) / k:.0f} por pedido")
    return malos


def _lista(antes: dict, despues: dict, grupo: str) -> dict:
    """Lo de ``lista`` de ``/vivo/estado`` ``memoria`` de los pedidos cerrados en el
    intervalo (mas los que siguen abiertos al final, menos los que ya estaban
    abiertos al principio, que se cierran en el intervalo), por campo."""
    la, ld = antes.get("lista", {}), despues.get("lista", {})
    campos = ld.get("campos", [])
    cero = [0] * len(campos)
    ca = la.get(grupo, {}).get("cerrados", cero)
    aa = la.get(grupo, {}).get("abiertos", cero)
    cd = ld.get(grupo, {}).get("cerrados", cero)
    ad = ld.get(grupo, {}).get("abiertos", cero)
    return {c: cd[i] - ca[i] + ad[i] - aa[i] for i, c in enumerate(campos)}


def fase_siembra(a: argparse.Namespace, p: Panel, k: str, viv: list[str],
                 P: int) -> int:
    """Conversacion de agente (``vivo_carga.conversacion``: 8 vueltas, salidas
    cortas, cada prompt con las vueltas anteriores), solo grupo vivo, mismas
    semillas, tres pasadas: beta 0; beta plana (``--beta`` o 1/1/2 por tramo
    pensamiento/respuesta/herramienta en todas las posiciones) sin siembra; la
    misma con ``--siembra``; un id solo. Aceptados por paso total y por tramo,
    tok/s y la lista al cerrar cada pedido (palabras, llenas, caidas, sembradas).
    Con ``--captura``, al final los casos largos (``--pedidos`` ids) con beta plana,
    sin siembra, capturados."""
    if a.siembra is None or a.siembra <= 0:
        raise SystemExit("--fase siembra va con --siembra N (N > 0)")
    vueltas = vivo_carga.conversacion()
    casos = [f"vuelta{i + 1}" for i in range(len(vueltas))]
    dados = dict(zip(casos, vueltas))
    uno = {"vivo": viv[:1]}

    def beta_plana() -> None:
        if a.beta:
            for _, cuerpo in cuerpos(a):
                if "beta" in cuerpo:
                    orden(p, k, "memoria", cuerpo)
        else:
            for t, b in enumerate((1.0, 1.0, 2.0)):
                orden(p, k, "memoria", {"tramos": [t], "beta": [b] * P})
        orden(p, k, "memoria", {"tramos": [0, 1, 2], "forma": "plana"})

    pasadas = (("beta 0", []), ("plana", [beta_plana]),
               (f"siembra {a.siembra}", [beta_plana, lambda: orden(
                   p, k, "memoria", {"tramos": [0, 1, 2], "siembra": a.siembra})]))
    malos, res = 0, {}
    for nombre, poner in pasadas:
        p.etapa(nombre, 300)
        orden(p, k, "neutro", {})
        for f in poner:
            f()
        est = http("/vivo/estado", k)
        p.anotar(f"ordenes      {nombre}: beta {json.dumps(est.get('beta_tramo'))} "
                 f"forma {json.dumps(est.get('forma_tramo'))} siembra "
                 f"{json.dumps(est.get('siembra_tramo'))}")
        antes = est["memoria"]
        t = tanda(p, k, uno, casos, nombre, por_pedido=True, dados=dados)
        orden(p, k, "neutro", {})
        # cierra el ultimo pedido en la lista (su ranura la reinicia el siguiente:
        # se cuenta como abierto)
        despues = http("/vivo/estado", k)["memoria"]
        malos += sum(1 for v in t.values() if v["mal"])
        res[nombre] = t
        m = _medida(t, lambda x: True)
        p.anotar(f"aceptados    {nombre}: {m['acept_paso']:.3f} por paso, "
                 f"{m['tok_s']:.1f} tok/s, {m['tokens']} tokens, entrada minima "
                 f"{m['entrada']}")
        p.anotar(f"por tramo    {nombre}: {_por_tramo(t, 'vivo')}")
        li = _lista(antes, despues, "vivo")
        p.anotar(f"lista        {nombre}: {li.get('pedidos', 0)} pedidos, palabras "
                 f"{li.get('palabras', 0)}, llenas {li.get('llenas', 0)}, caidas "
                 f"{li.get('caidas', 0)}, sembradas {li.get('sembradas', 0)}")
    (SALIDA / "memoria_siembra.json").write_text(json.dumps(
        {n: {"|".join(x): v for x, v in t.items()} for n, t in res.items()},
        ensure_ascii=False))
    if a.captura:
        # casos largos con beta plana y sin siembra, capturados (para el juez)
        p.etapa("largos captura", 600)
        orden(p, k, "neutro", {})
        beta_plana()
        captura(p, k, "iniciar", a.captura)
        est = http("/vivo/estado", k)
        t = tanda(p, k, {"vivo": viv}, CASOS_MEMORIA, "largos", por_pedido=True)
        time.sleep(3)
        captura(p, k, "parar")
        orden(p, k, "neutro", {})
        malos += sum(1 for v in t.values() if v["mal"])
        m = _medida(t, lambda x: True)
        p.anotar(f"aceptados    largos beta plana: {m['acept_paso']:.3f} por paso, "
                 f"{m['tok_s']:.1f} tok/s, {m['tokens']} tokens")
        p.anotar(f"por tramo    largos beta plana: {_por_tramo(t, 'vivo')}")
        p.anotar(f"captura      corrida {est.get('carpeta')} (casos largos, beta "
                 "plana, siembra 0)")
    return malos


def _lista_tramo(antes: dict, despues: dict, grupo: str) -> dict:
    """Como ``_lista``, por tramo (engine con listas por tramo; vacio si no)."""
    la = antes.get("lista", {}).get(grupo, {}).get("por_tramo", {})
    ld = despues.get("lista", {}).get(grupo, {}).get("por_tramo", {})
    campos = despues.get("lista", {}).get("campos_tramo", [])
    out = {}
    for tr, d in ld.items():
        a_ = la.get(tr, {})
        cero = [0] * len(campos)
        out[tr] = {c: d["cerrados"][i] - a_.get("cerrados", cero)[i]
                   + d["abiertos"][i] - a_.get("abiertos", cero)[i]
                   for i, c in enumerate(campos)}
    return out


def _pasada_capturada(a: argparse.Namespace, p: Panel, k: str, nom: str,
                      ids: dict[str, list[str]], casos: list[str],
                      solo_control: set[str] | None = None,
                      por_tramo: bool = False) -> tuple[dict, int]:
    """Una pasada con las ordenes ya puestas, capturada (``--captura``): filas
    ``aceptados``, ``por tramo``, ``lista``, ``lista tramo``, ``captura`` y, con
    grupo de control, ``empujon`` (vivo > 0, control 0)."""
    est = http("/vivo/estado", k)
    p.anotar(f"ordenes      {nom}: n {json.dumps(est.get('n_tramo'))} listas "
             f"{json.dumps(est.get('listas_tramo'))} cruce "
             f"{json.dumps(est.get('cruce_tramo'))} beta "
             f"{json.dumps(est.get('beta_tramo'))} forma "
             f"{json.dumps(est.get('forma_tramo'))} siembra "
             f"{json.dumps(est.get('siembra_tramo'))}")
    antes = est["memoria"]
    if a.captura:
        captura(p, k, "iniciar", a.captura)
        carpeta = http("/vivo/estado", k).get("carpeta")
    t = tanda(p, k, {"vivo": ids["vivo"]}, casos, nom, por_pedido=True,
              lista=True)
    if ids.get("control"):
        # el control con los casos de ``solo_control`` (pueden no estar en
        # ``casos``: p. ej. ``chat``, corto, para el control 0 de ``empujon``)
        cc = sorted(solo_control) if solo_control else casos
        t.update(tanda(p, k, {"control": ids["control"]}, cc, nom,
                       por_pedido=True))
    despues = http("/vivo/estado", k)["memoria"]
    if a.captura:
        time.sleep(3)
        captura(p, k, "parar")
        p.anotar(f"captura      {nom}: corrida {carpeta}")
    malos = sum(1 for v in t.values() if v["mal"])
    viv_t = {x: v for x, v in t.items() if x[0] == "vivo"}
    m = _medida(viv_t, lambda x: True)
    p.anotar(f"aceptados    {nom}: {m['acept_paso']:.3f} por paso, {m['tok_s']:.1f} "
             f"tok/s, {m['ms_paso']:.2f} ms por paso, {m['tokens']} tokens")
    p.anotar(f"por tramo    {nom}: {_por_tramo(t, 'vivo')}")
    malos += filas_lista_pedidos(p, nom, t, por_tramo=por_tramo)
    if ids.get("control"):
        malos += not cuentas_memoria(p, "empujon", antes, despues)
        # el costo: borrador rechazado que estaba empujado (vivo > 0, control 0)
        nombres = despues.get("cuentas", [])
        if "rechazo_borrador_empujado" in nombres:
            i_ = nombres.index("rechazo_borrador_empujado")
            cuenta = {g: sum(despues[c]["total"][i_] - antes[c]["total"][i_]
                             for c in despues if c.startswith(g + "/"))
                      for g in ("vivo", "control")}
            ok = cuenta["vivo"] > 0 and cuenta["control"] == 0
            p.anotar(f"costo        {'ok ' if ok else 'MAL'} {nom}: borrador "
                     f"rechazado que estaba empujado: vivo {cuenta['vivo']}, control "
                     f"{cuenta['control']} (se esperan > 0 y 0)")
            malos += not ok
        else:
            p.anotar(f"costo        MAL {nom}: el engine no trae "
                     "rechazo_borrador_empujado")
            malos += 1
    return t, malos


def fase_extra(a: argparse.Namespace, p: Panel, k: str, viv: list[str],
               con: list[str], P: int, N: int) -> int:
    """Un lanzamiento para el juez, con neutro (``chat``, los dos grupos) antes y
    despues con las mismas huellas: (1) salvo ``--sin-extra``, los casos extra
    largos (``vivo_carga.casos_extra``) con la lista ``--listas`` (compartida o
    por_tramo) de n = ``--lista`` (o N), beta plana 1/1/2, siembra 0, y un id de
    control en ``chat``, capturados; (2) con ``--por-tramo n``, los casos largos de
    3 mil con listas por tramo de n y un id de control en ``archivo``, capturados.
    Filas ``lista pedido`` (especiales 0), ``listas`` (por tramo: los tramos con
    >= 50 tokens con palabras), ``empujon`` y ``costo`` (vivo > 0, control 0). Las
    comparaciones entre tamanos se hacen despues sobre las capturas."""
    n = a.lista or N
    if not 16 <= n <= N:
        raise SystemExit(f"--lista {n}: de 16 a {N} (tope del arranque)")
    malos = 0
    # neutro (un caso corto, los dos grupos) antes y despues: mismas huellas
    corto = {"vivo": viv[:1], "control": con[:1]}
    orden(p, k, "neutro", {})
    neutro_antes = tanda(p, k, corto, ["chat"], "neutro antes", por_pedido=True,
                         repetir_salud=True)
    if not a.sin_extra:
        por_t = a.listas == "por_tramo"
        nom = f"extra {'por_tramo ' if por_t else ''}n={n}"
        p.etapa(nom, 900)
        orden(p, k, "neutro", {})
        ordenes_lista(p, k, n, P, listas=a.listas)
        # control: un caso corto (``chat``), para ``empujon`` y ``costo`` con 0
        t, m_ = _pasada_capturada(a, p, k, nom, {"vivo": viv, "control": con[:1]},
                                  list(vivo_carga.casos_extra()),
                                  solo_control={"chat"}, por_tramo=por_t)
        orden(p, k, "neutro", {})
        _guardar(SALIDA / f"memoria_extra_n_{n}.json", t)
        malos += m_
    if a.por_tramo:
        nt = a.por_tramo
        if not 16 <= nt <= N:
            raise SystemExit(f"--por-tramo {nt}: de 16 a {N}")
        nom = f"largos por_tramo n={nt}"
        p.etapa(nom, 600)
        orden(p, k, "neutro", {})
        ordenes_lista(p, k, nt, P, listas="por_tramo")
        t, m_ = _pasada_capturada(a, p, k, nom, {"vivo": viv, "control": con[:1]},
                                  CASOS_MEMORIA, solo_control={"archivo"},
                                  por_tramo=True)
        orden(p, k, "neutro", {})
        _guardar(SALIDA / f"memoria_captura_t_{nt}.json", t)
        malos += m_
    orden(p, k, "neutro", {})
    neutro_despues = tanda(p, k, corto, ["chat"], "neutro despues", por_pedido=True,
                           repetir_salud=True)
    for g in corto:
        malos += not comparar(p, "neutro", neutro_antes, neutro_despues, g, True)
    return malos


def _par(p: Panel, k: str, caso: str, semilla: int, viv: str, con: str
         ) -> tuple[dict, dict, dict, dict]:
    """El mismo pedido (caso y semilla) a la vez al grupo vivo (id ``viv``) y al de
    control (id ``con``): (respuesta vivo, respuesta control, metricas antes,
    despues). Con un pedido por grupo las cuentas por grupo y tramo del intervalo
    son las de cada pedido."""
    from concurrent.futures import ThreadPoolExecutor

    antes = vivo_carga.metricas(URL)
    with ThreadPoolExecutor(2) as ex:
        fs = [ex.submit(vivo_carga.un_pedido, URL, k, caso, semilla,
                        cabeceras={"X-Request-Id": x}) for x in (viv, con)]
        (rv, _), (rc, _) = (f.result() for f in fs)
    despues = vivo_carga.metricas(URL)
    return rv, rc, antes, despues


def _cuentas_grupo(antes: dict, despues: dict, grupo: str) -> dict:
    """{tramo: (pasos, aceptados, propuestos)} del grupo en el intervalo."""
    return {t: tuple(int(vivo_carga.delta(
        antes, despues, f"{vivo_carga.PREFIJO}{n}_total", tramo=t, grupo=grupo))
        for n in ("pasos", "aceptados", "propuestos")) for t in vivo_carga.TRAMOS}


def _app(c: tuple) -> float | None:
    return c[1] / c[0] if c[0] else None


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def fase_brazos(a: argparse.Namespace, p: Panel, k: str, viv: list[str],
                con: list[str], P: int, N: int) -> int:
    """Brazos en la misma pasada (en el engine, sin juez): los casos extra largos,
    cada uno mandado A LA VEZ al grupo vivo (con la lista) y al de control (nunca
    recibe empujon: el brazo sin empujon, mismo prompt y semilla, engine en el
    mismo estado); los casos de a uno (un pedido por grupo: las cuentas por grupo
    y tramo son las de cada pedido). Pasadas (A) lista compartida y (B) listas por
    tramo, n = ``--lista`` (o N), beta plana 1/1/2, lista vacia al empezar,
    semillas distintas entre A y B; captura con ``--captura``. Filas por pedido y
    tramo (aceptados por paso de vivo y control y la diferencia: textos
    distintos entre brazos), y por brazo y tramo los valores de cada pedido, media
    y rango (cuanto es ruido de texto); tok/s solo como dato."""
    n = a.lista or N
    if not 16 <= n <= N:
        raise SystemExit(f"--lista {n}: de 16 a {N} (tope del arranque)")
    casos = list(vivo_carga.casos_extra())
    pasadas = (("A compartida", "compartida", 4321),
               ("B por_tramo", "por_tramo", 5321))
    malos = 0
    brazos: dict[str, list[dict]] = collections.defaultdict(list)
    orden(p, k, "neutro", {})
    if a.captura:
        captura(p, k, "iniciar", a.captura)
        carpeta = http("/vivo/estado", k).get("carpeta")
    try:
        for nom, listas, semilla in pasadas:
            p.etapa(nom, 360)
            orden(p, k, "neutro", {})
            ordenes_lista(p, k, n, P, listas=listas)
            est = http("/vivo/estado", k)
            p.anotar(f"ordenes      {nom}: n {json.dumps(est.get('n_tramo'))} listas "
                     f"{json.dumps(est.get('listas_tramo'))} beta "
                     f"{json.dumps(est.get('beta_tramo'))} siembra "
                     f"{json.dumps(est.get('siembra_tramo'))}")
            for i, caso in enumerate(casos):
                s = semilla + i
                rv, rc, antes, despues = _par(p, k, caso, s, viv[0], con[0])
                ajenos = int(max(vivo_carga.delta(
                    antes, despues, "vllm:request_success_total") - 2
                    - _salud(antes, despues), 0))
                if ajenos:
                    p.anotar(f"ajenos       MAL {nom} {caso}: {ajenos} pedidos ajenos "
                             "en el intervalo (no se repite)")
                    malos += 1
                cv = _cuentas_grupo(antes, despues, "vivo")
                cc = _cuentas_grupo(antes, despues, "control")
                for g, r, c in (("vivo", rv, cv), ("control", rc, cc)):
                    tok_tr = {t: x[0] + x[1] for t, x in c.items()}
                    mal = r.get("error") or r.get("tokens", 0) < vivo_carga.EXTRA_MIN
                    malos += bool(mal)
                    total = tuple(sum(x[j] for x in c.values()) for j in range(3))
                    p.anotar(f"pedido       {nom} {caso} {g}: semilla {s}, "
                             f"{r.get('tokens')} tokens, fin {r.get('fin')}, "
                             f"aceptados por paso {_f(_app(total))} ("
                             + ", ".join(f"{t} {_f(_app(x))} en {x[0]} pasos"
                                         for t, x in c.items())
                             + f"), tokens por tramo ~{tok_tr}, tg "
                             f"{r.get('tg') or 0:.1f} tok/s (dato: 2 a la vez)"
                             + (f"; MAL {r.get('error') or 'salida corta'}"
                                if mal else ""))
                    brazos[f"{g} {listas}" if g == "vivo" else g].append(
                        {"caso": caso, "pasada": nom, "total": total, **c})
                p.anotar(f"diferencia   {nom} {caso}: vivo - control "
                         + ", ".join(
                             f"{t} {_f(_app(cv[t]))} - {_f(_app(cc[t]))}"
                             + (f" = {_app(cv[t]) - _app(cc[t]):+.3f}"
                                if cv[t][0] and cc[t][0] else "")
                             for t in vivo_carga.TRAMOS)
                         + " (textos distintos entre brazos)")
                mem = http("/vivo/estado", k).get("memoria") or {}
                d = mem.get("lista", {}).get("pedidos", {}).get(f"chatcmpl-{viv[0]}")
                if d:
                    pt = {tr: (w["palabras"], w["llenas"], w["caidas"])
                          for tr, w in d["por_tramo"].items()}
                    p.anotar(f"lista pedido {nom} {caso}: palabras {d['palabras']}, "
                             f"llena {d['llenas']}, caidas {d['caidas']}, especiales "
                             f"{d.get('especiales')}; por tramo (palabras, llenas, "
                             f"caidas) {pt}")
                    malos += bool(d.get("especiales"))
            orden(p, k, "neutro", {})
    finally:
        orden(p, k, "neutro", {})
        if a.captura:
            time.sleep(3)
            captura(p, k, "parar")
            p.anotar(f"captura      brazos: corrida {carpeta}")
    # por brazo y tramo: cada pedido, media y rango
    for brazo, filas in brazos.items():
        for t in ("total", *vivo_carga.TRAMOS):
            xs = [(f["caso"], f["pasada"][0], _app(f[t])) for f in filas]
            vals = [x for _, _, x in xs if x is not None]
            if not vals:
                continue
            p.anotar(f"brazo        {brazo} {t}: "
                     + ", ".join(f"{c} {ps} {_f(x)}" for c, ps, x in xs)
                     + f"; media {sum(vals) / len(vals):.3f}, rango "
                     f"{min(vals):.3f}-{max(vals):.3f} ({len(vals)} pedidos)")
    _guardar(SALIDA / "memoria_brazos.json",
             {(b, f["caso"], f["pasada"]): f for b, fs in brazos.items() for f in fs})
    return malos


ALT_TRAMOS = (*vivo_carga.TRAMOS, "total")
# balance (c): pasos con contra sin dentro de +-5 %, en los tramos con al menos
# ALT_PASOS_MIN pasos (con los cortos, un par incompleto pesa mas que el 5 %)
ALT_BALANCE = 0.05
ALT_PASOS_MIN = 1000


def _alt_sumar(bloques: list[dict]) -> dict:
    """Suma de bloques de ``memoria.alternar`` (por tramo: con, sin, pares)."""
    out = {}
    for t in ALT_TRAMOS:
        c, s, pr = [0] * 4, [0] * 4, [0.0] * 3
        for b in bloques:
            x = b.get(t) or {}
            c = [u + v for u, v in zip(c, x.get("con", [0] * 4))]
            s = [u + v for u, v in zip(s, x.get("sin", [0] * 4))]
            pr = [u + v for u, v in zip(pr, x.get("pares", [0.0] * 3))]
        out[t] = {"con": c, "sin": s, "pares": pr}
    return out


def _alt_medidas(x: dict) -> dict:
    """Aceptados por paso con y sin, diferencia por pares de bloques (media de las
    diferencias apareadas), su error estandar e intervalo del 95 %."""
    c, s, (n, sd, sd2) = x["con"], x["sin"], x["pares"]
    m = {"pasos_con": c[0], "pasos_sin": s[0], "pares": int(n),
         "con": c[1] / c[0] if c[0] else None, "sin": s[1] / s[0] if s[0] else None,
         "dif": None, "ee": None}
    if n >= 1:
        m["dif"] = sd / n
    if n >= 2:
        var = max(sd2 - n * m["dif"] ** 2, 0.0) / (n - 1)
        m["ee"] = math.sqrt(var / n)
    return m


def _alt_texto(m: dict) -> str:
    dif, ee = m["dif"], m["ee"]
    txt = (f"con {_f(m['con'])}, sin {_f(m['sin'])} aceptados por paso; diferencia "
           f"por pares {'-' if dif is None else f'{dif:+.3f}'}")
    if ee is not None:
        txt += (f" (ee {ee:.3f}, IC95 {dif - 1.96 * ee:+.3f} a "
                f"{dif + 1.96 * ee:+.3f})")
    if dif is not None and m["sin"]:
        txt += f", {100 * dif / m['sin']:+.1f} %"
    return (txt + f"; pasos con {m['pasos_con']}, sin {m['pasos_sin']}, "
            f"{m['pares']} pares")


def _alt_empuje(p: Panel, nom: str, mem: dict, pares0: dict) -> None:
    """Por tramo y brazo, en % de emitidos del grupo vivo: entradas por empujon
    (``por_beta``, aceptadas y de rechazo), rechazadas empujadas, emitidas marcadas
    como correccion; y en la posicion 0 los pares (sucesor, con empujon de pares,
    entro por pares, rechazada con empujon de pares)."""
    cm = (mem.get("alternar") or {}).get("cuentas_memoria") or {}
    nombres = mem.get("cuentas") or []
    campos = [x.split("_", 1)[1] for x in nombres[:len(nombres) // 2]]
    for tr in vivo_carga.TRAMOS:
        partes = []
        for br in ("con", "sin"):
            cl = (cm.get(tr) or {}).get(br)
            if not cl:
                continue
            ac, re_ = dict(zip(campos, cl[0])), dict(zip(campos, cl[1]))
            em = ac.get("emitidas", 0) + re_.get("emitidas", 0)
            if not em:
                continue
            marc = ac.get("marcado_corr", 0) + re_.get("marcado_corr", 0)
            partes.append(
                f"{br}: {em} emitidas, entradas por empujon aceptadas "
                f"{100 * ac.get('por_beta', 0) / em:.2f} % y de rechazo "
                f"{100 * re_.get('por_beta', 0) / em:.2f} %, rechazadas empujadas "
                f"{100 * re_.get('borrador_empujado', 0) / em:.2f} %, marcadas "
                f"correccion {100 * marc / em:.2f} %")
        if partes:
            p.anotar(f"empuje       {nom} {tr}: " + "; ".join(partes))
    pc = mem.get("pares") or {}
    if not pc.get("N"):
        return
    cps = pc.get("cuentas") or []
    for tr in vivo_carga.TRAMOS:
        partes = []
        for br in ("con", "sin"):
            d1 = (pc.get(f"vivo/{tr}") or {}).get(br) or []
            d0 = (pares0.get(f"vivo/{tr}") or {}).get(br) or [[0] * len(cps)] * 2
            tot = [sum(y - x for x, y in zip(c0, c1)) for c0, c1 in
                   zip(zip(*d0), zip(*d1))]
            v = dict(zip(cps, tot))
            rech = dict(zip(cps, [y - x for x, y in zip(d0[1], d1[1])])) if d1 else {}
            em = v.get("emitidas", 0)
            if not em:
                continue
            partes.append(
                f"{br}: {em} emitidas en pos 0, sucesor guardado "
                f"{100 * v['sucesor'] / em:.2f} %, con empujon de pares "
                f"{100 * v['con_pares'] / em:.2f} %, entro por pares "
                f"{100 * v['por_pares'] / em:.2f} %, rechazada con empujon de pares "
                f"{100 * rech.get('borrador_pares', 0) / em:.2f} %")
        if partes:
            p.anotar(f"pares        {nom} {tr}: " + "; ".join(partes))


def _alt_pasada(a: argparse.Namespace, p: Panel, k: str, nom: str, viv: list[str],
                casos: list[str], semilla: int, P: int, n: int | None
                ) -> tuple[dict, dict, int]:
    """Neutro, la lista (``n``; None: beta 0 en todo) y ``alternar``; los casos de a
    uno en el grupo vivo. Devuelve (tanda, suma de los bloques por pedido, malos);
    filas por pedido y por tramo."""
    orden(p, k, "neutro", {})
    if n is not None:
        ordenes_lista(p, k, n, P)
        if getattr(a, "beta_archivo", ""):
            poner_betas(p, k, _betas_de_archivo(a.beta_archivo, P))
    que = getattr(a, "que", "beta") if n is not None else "beta"
    if que == "corr":
        orden(p, k, "memoria", {"tramos": [0, 1, 2],
                                "corr": 1.0 if a.corr is None else a.corr})
    elif que == "pares":
        orden(p, k, "memoria", {"tramos": [0, 1, 2], "beta_pares": 2.0
                                if a.beta_pares is None else a.beta_pares})
    orden(p, k, "memoria", {"alternar": a.alternar_k, "alternar_semilla": semilla,
                            "alternar_que": que})
    est = http("/vivo/estado", k)
    p.anotar(f"ordenes      {nom}: n {json.dumps(est.get('n_tramo'))} listas "
             f"{json.dumps(est.get('listas_tramo'))} beta "
             f"{json.dumps(est.get('beta_tramo'))} corr "
             f"{json.dumps(est.get('corr_tramo'))} beta_pares "
             f"{json.dumps(est.get('beta_pares_tramo'))} alternar "
             f"{est.get('alternar')} ({est.get('alternar_que')}) semilla "
             f"{est.get('alternar_semilla')}")
    pares0 = (http("/vivo/estado", k).get("memoria") or {}).get("pares") or {}
    t = tanda(p, k, {"vivo": viv[:1]}, casos, nom, semilla=semilla,
              por_pedido=True, lista=True, alternar=True)
    mem_fin = http("/vivo/estado", k).get("memoria") or {}
    glob = mem_fin.get("alternar") or {}
    _alt_empuje(p, nom, mem_fin, pares0)
    orden(p, k, "neutro", {})
    malos = sum(1 for v in t.values() if v["mal"])
    bloques = []
    for (_, caso, x), v in t.items():
        b = v.get("alternar")
        if not b:
            p.anotar(f"alternar     MAL {nom} {caso} {x}: el pedido no trae su "
                     "bloque alternar")
            malos += 1
            continue
        bloques.append(b)
        m = _alt_medidas(_alt_sumar([b])["total"])
        p.anotar(f"pedido alt   {nom} {caso}: {v['tokens']} tokens; " + _alt_texto(m)
                 + "; por tramo " + ", ".join(
                     f"{tr} {_f(mt['con'])}/{_f(mt['sin'])}"
                     for tr in vivo_carga.TRAMOS
                     for mt in [_alt_medidas(_alt_sumar([b])[tr])]
                     if mt["pasos_con"] + mt["pasos_sin"]))
    suma = _alt_sumar(bloques)
    for tr in ALT_TRAMOS:
        m = _alt_medidas(suma[tr])
        if m["pasos_con"] + m["pasos_sin"] == 0:
            continue
        p.anotar(f"alternar     {nom} {tr}: " + _alt_texto(m)
                 + " (todas las posiciones: aceptados REALES por paso)")
    # lo global del engine (incluye el chequeo de salud si cayo en el grupo vivo)
    if glob:
        g = _alt_medidas(_alt_sumar([glob])["total"])
        p.anotar(f"global       {nom}: pasos con {g['pasos_con']}, sin "
                 f"{g['pasos_sin']}, {g['pares']} pares (engine, todos los pedidos "
                 f"del grupo vivo; los pedidos medidos suman "
                 f"{suma['total']['con'][0]}/{suma['total']['sin'][0]})")
    # (d) especiales fuera de las listas
    esp = [v["lista"].get("especiales") for v in t.values() if v.get("lista")]
    ok = bool(esp) and all(e == 0 for e in esp)
    p.anotar(f"especiales   {'ok ' if ok else 'MAL'} {nom}: {esp} (se espera 0)")
    malos += not ok
    m = _medida(t, lambda x: True)
    p.anotar(f"velocidad    {nom}: {m['acept_paso']:.3f} aceptados por paso, "
             f"{m['ms_paso']:.2f} ms por paso, {m['tok_s']:.1f} tok/s (dato, con la "
             "opcion activada)")
    return t, suma, malos


def fase_alternar(a: argparse.Namespace, p: Panel, k: str, viv: list[str],
                  con: list[str], P: int, N: int) -> int:
    """El empujon alternado por bloques dentro de cada pedido (``alternar``): mismo
    texto, mismo pedido, aceptados reales por paso con y sin, apareados por par de
    bloques. Neutro (``chat``, los dos grupos) antes y despues con las mismas
    huellas (b); pasada corta con beta 0 (los tres casos largos de 3 mil): con -
    sin dentro de 3 ee (a); pasada medida: los dos extra de 16 mil y los tres de 3
    mil, lista compartida n = ``--lista`` (o N), beta plana 1/1/2, K =
    ``--alternar-k``, captura ``--captura``; balance de pasos (c) y especiales 0
    (d)."""
    n = a.lista or N
    if not 16 <= n <= N:
        raise SystemExit(f"--lista {n}: de 16 a {N} (tope del arranque)")
    if a.alternar_k < 1:
        raise SystemExit("--alternar-k: va >= 1")
    malos = 0
    corto = {"vivo": viv[:1], "control": con[:1]}
    orden(p, k, "neutro", {})
    est = http("/vivo/estado", k)
    if est.get("alternar") != 0:
        p.anotar(f"alternar     MAL el estado no trae alternar 0 tras neutro "
                 f"({est.get('alternar')!r})")
        return 1
    p.etapa("neutro antes", 60)
    neutro_antes = tanda(p, k, corto, ["chat"], "neutro antes", por_pedido=True,
                         repetir_salud=True)
    try:
        p.etapa("alternar beta 0", 120)
        _, suma0, m_ = _alt_pasada(a, p, k, "alternar beta 0", viv, CASOS_MEMORIA,
                                   a.alternar_semilla, P, None)
        malos += m_
        m0 = _alt_medidas(suma0["total"])
        ok = (m0["ee"] is not None and m0["ee"] > 0
              and abs(m0["dif"]) <= 3 * m0["ee"])
        dif0 = "-" if m0["dif"] is None else f"{m0['dif']:+.3f}"
        p.anotar(f"sesgo        {'ok ' if ok else 'MAL'} beta 0: con - sin {dif0} "
                 f"con ee {_f(m0['ee'])} en {m0['pares']} pares (se espera dentro "
                 "de 3 ee: alternar no sesga)")
        malos += not ok
        nom = f"alternar n={n}"
        p.etapa(nom, 360)
        if a.captura:
            captura(p, k, "iniciar", a.captura)
            carpeta = http("/vivo/estado", k).get("carpeta")
        try:
            t, suma, m_ = _alt_pasada(a, p, k, nom, viv,
                                      list(vivo_carga.casos_extra()) + CASOS_MEMORIA,
                                      a.alternar_semilla + 1, P, n)
        finally:
            if a.captura:
                time.sleep(3)
                captura(p, k, "parar")
                p.anotar(f"captura      {nom}: corrida {carpeta}")
        malos += m_
        _guardar(SALIDA / f"memoria_alternar_n_{n}.json", t)
        for tr in ALT_TRAMOS:
            m = _alt_medidas(suma[tr])
            tot = m["pasos_con"] + m["pasos_sin"]
            if tot < ALT_PASOS_MIN:
                p.anotar(f"balance      {nom} {tr}: {m['pasos_con']} con, "
                         f"{m['pasos_sin']} sin (menos de {ALT_PASOS_MIN} pasos: "
                         "sin chequeo)")
                continue
            r = abs(m["pasos_con"] - m["pasos_sin"]) / (tot / 2)
            ok = r <= ALT_BALANCE
            p.anotar(f"balance      {'ok ' if ok else 'MAL'} {nom} {tr}: "
                     f"{m['pasos_con']} con, {m['pasos_sin']} sin ({100 * r:.1f} %, "
                     f"tope {100 * ALT_BALANCE:.0f} %)")
            malos += not ok
    finally:
        orden(p, k, "neutro", {})
    p.etapa("neutro despues", 60)
    neutro_despues = tanda(p, k, corto, ["chat"], "neutro despues", por_pedido=True,
                           repetir_salud=True)
    for g in corto:
        malos += not comparar(p, "neutro", neutro_antes, neutro_despues, g, True)
    return malos


BETA_CAL_MAX = 4.0
BETA_CAL_ARCHIVO = SALIDA / "memoria_beta_calibrado.json"
# por tramo y posicion, con menos emitidos contados no se calibra (queda el beta)
CAL_N_MIN = 50


def _betas_de_archivo(ruta: str, P: int) -> dict[str, list[float]]:
    """{tramo: [P betas]} de un json (``memoria_beta_calibrado.json``)."""
    d = json.loads(pathlib.Path(ruta).read_text())
    b = d.get("beta", d)
    out = {}
    for t in vivo_carga.TRAMOS:
        v = b.get(t)
        if (not isinstance(v, list) or len(v) != P
                or any(not isinstance(x, int | float) or not 0 <= x <= 8 for x in v)):
            raise SystemExit(f"{ruta}: {t} va una lista de {P} betas de 0 a 8")
        out[t] = [float(x) for x in v]
    return out


def poner_betas(p: Panel, k: str, betas: dict[str, list[float]]) -> None:
    for ti, t in enumerate(vivo_carga.TRAMOS):
        orden(p, k, "memoria", {"tramos": [ti], "beta": betas[t]})


def _logit(x: float) -> float:
    return math.log(x / (1 - x))


def _cal_celda(v: list[float]) -> dict | None:
    """De las sumas de una celda (``calibracion.CAMPOS``): f, m_sin, m_con_vocab,
    m_con, beta medio, palanca y los dos beta*: ``formula`` (logit f - logit
    m_sin) / c (la del dueno con c = escala / (tau T)) y ``paso`` beta + (logit f -
    logit m_con) / palanca (lleva la masa REAL sorteada a f; palanca medida con
    beta > 0, c sin beta), con su error estandar por delta (pasos independientes)."""
    n, ms, ms2, mv, mc, mc2, f, c, b = v
    if n < 1:
        return None
    r = {"n": int(n), "f": f / n, "m_sin": ms / n, "m_con_vocab": mv / n,
         "m_con": mc / n, "beta": b / n, "c": c / n}
    fr, ms_, mv_, mc_ = r["f"], r["m_sin"], r["m_con_vocab"], r["m_con"]
    r["beta_formula"] = r["beta_paso"] = r["ee_formula"] = r["ee_paso"] = None
    r["palanca"] = None
    if not all(0 < x < 1 for x in (fr, ms_, mc_)) or r["c"] <= 0:
        return r
    r["palanca"] = ((_logit(mv_) - _logit(ms_)) / r["beta"]
                    if r["beta"] > 0.05 and 0 < mv_ < 1 else r["c"])
    var_f = fr * (1 - fr) / n
    var_ms = max(ms2 / n - ms_ ** 2, 0.0) / n
    var_mc = max(mc2 / n - mc_ ** 2, 0.0) / n
    lf = var_f / (fr * (1 - fr)) ** 2
    r["beta_formula"] = (_logit(fr) - _logit(ms_)) / r["c"]
    r["ee_formula"] = math.sqrt(lf + var_ms / (ms_ * (1 - ms_)) ** 2) / r["c"]
    if r["palanca"] > 0:
        r["beta_paso"] = r["beta"] + (_logit(fr) - _logit(mc_)) / r["palanca"]
        r["ee_paso"] = (math.sqrt(lf + var_mc / (mc_ * (1 - mc_)) ** 2)
                        / r["palanca"])
    return r


def _cal_filas(p: Panel, nom: str, cal: dict, P: int) -> dict:
    """Filas por tramo y posicion (grupo vivo) y la tabla de cubetas; devuelve
    {tramo: [celda por posicion]}."""
    out = {}
    for t in vivo_carga.TRAMOS:
        b = cal.get(f"vivo/{t}") or {}
        celdas = [_cal_celda(v) for v in (b.get("por_posicion") or [])]
        out[t] = celdas
        for j, r in enumerate(celdas):
            if not r:
                continue

            def be(x, e):
                return "-" if x is None else f"{x:.2f} (ee {e:.2f})"

            p.anotar(f"calibracion  {nom} {t} pos {j}: n {r['n']}, f {r['f']:.3f}, "
                     f"m_sin {r['m_sin']:.3f}, m_con_vocab {r['m_con_vocab']:.3f}, "
                     f"m_con {r['m_con']:.3f}, beta {r['beta']:.2f}, palanca "
                     f"{_f(r['palanca'])}; beta* formula "
                     f"{be(r['beta_formula'], r['ee_formula'] or 0)}, paso "
                     f"{be(r['beta_paso'], r['ee_paso'] or 0)}")
        cub = b.get("cubetas") or []
        partes = []
        for i, v in enumerate(cub):
            n = v[0]
            if n < 1:
                continue
            partes.append(f"[{i / 10:.1f},{(i + 1) / 10:.1f}) n {int(n)} m_sin "
                          f"{v[1] / n:.3f} m_con {v[3] / n:.3f} f {v[4] / n:.3f}")
        if partes:
            p.anotar(f"cubetas      {nom} {t}: " + "; ".join(partes))
    return out


def _cal_tramo(celdas: list) -> tuple[int, float, float, float]:
    """(n, f, m_con, |m_con - f| pesado por n) sumando las posiciones."""
    n = sum(r["n"] for r in celdas if r)
    if not n:
        return 0, 0.0, 0.0, 0.0
    f = sum(r["f"] * r["n"] for r in celdas if r) / n
    mc = sum(r["m_con"] * r["n"] for r in celdas if r) / n
    d = sum(abs(r["m_con"] - r["f"]) * r["n"] for r in celdas if r) / n
    return n, f, mc, d


def _empuje_pct(antes: dict, despues: dict) -> dict[str, tuple[float, ...]]:
    """Por tramo (grupo vivo), en % de emitidos del intervalo: entradas por
    empujon aceptadas y de rechazo (``por_beta``) y borrador rechazado que estaba
    empujado."""
    nombres = despues.get("cuentas", [])
    out = {}
    for t in vivo_carga.TRAMOS:
        c = f"vivo/{t}"
        if c not in despues:
            continue
        d = [y - x for x, y in zip((antes.get(c) or {}).get("total")
                                   or [0] * len(nombres), despues[c]["total"])]
        v = dict(zip(nombres, d))
        em = v.get("aceptada_emitidas", 0) + v.get("rechazo_emitidas", 0)
        if not em:
            continue
        out[t] = (em, 100 * v.get("aceptada_por_beta", 0) / em,
                  100 * v.get("rechazo_por_beta", 0) / em,
                  100 * v.get("rechazo_borrador_empujado", 0) / em)
    return out


def fase_calibrar(a: argparse.Namespace, p: Panel, k: str, viv: list[str],
                  P: int, N: int) -> int:
    """beta calibrado de la memoria corta (``calibrar``): (a) los casos con la lista
    compartida de n = ``--lista`` (o N) y beta plana 1/1/2, con las cuentas de
    masa de la lista; beta* por tramo y posicion (``--calibrar-con paso`` o
    ``formula``), recortado a [0, ``BETA_CAL_MAX``] y guardado en
    ``BETA_CAL_ARCHIVO`` (para ``--fase alternar --beta-archivo``); (c) los mismos
    pedidos (mismas semillas) con beta*. Filas por tramo y posicion, cubetas, y
    antes/despues: f, m_con, |m_con - f|, entradas por empujon y rechazadas
    empujadas en % de emitidos. Chequeo: |m_con - f| con beta* menor que con el
    beta de antes. Los aceptados de (a) y (c) son textos distintos: no se
    comparan (eso es ``--fase alternar``)."""
    n = a.lista or N
    if not 16 <= n <= N:
        raise SystemExit(f"--lista {n}: de 16 a {N} (tope del arranque)")
    casos = list(vivo_carga.casos_extra())
    if a.calibrar_casos == "todos":
        casos += CASOS_MEMORIA
    malos = 0
    res: dict[str, dict] = {}
    betas: dict[str, list[float]] = {}
    try:
        for paso_, nom in (("a", "calibrar beta 1/1/2"), ("c", "calibrar beta*")):
            p.etapa(nom, 420)
            orden(p, k, "neutro", {})
            ordenes_lista(p, k, n, P)
            if paso_ == "c":
                poner_betas(p, k, betas)
            orden(p, k, "memoria", {"calibrar": 1})
            antes = http("/vivo/estado", k)["memoria"]
            p.anotar(f"ordenes      {nom}: beta "
                     f"{json.dumps(http('/vivo/estado', k).get('beta_tramo'))} "
                     "calibrar 1")
            t = tanda(p, k, {"vivo": viv[:1]}, casos, nom, semilla=a.alternar_semilla,
                      por_pedido=True, lista=True)
            despues = http("/vivo/estado", k)["memoria"]
            orden(p, k, "neutro", {})
            malos += sum(1 for v in t.values() if v["mal"])
            cal = despues.get("calibracion") or {}
            if not cal.get("activa"):
                p.anotar(f"calibracion  MAL {nom}: el engine no trae el bloque "
                         "calibracion activo")
                return malos + 1
            celdas = _cal_filas(p, nom, cal, P)
            m = _medida(t, lambda x: True)
            p.anotar(f"velocidad    {nom}: {m['ms_paso']:.2f} ms por paso, "
                     f"{m['tok_s']:.1f} tok/s (dato, con calibrar activada)")
            res[paso_] = {"celdas": celdas, "empuje": _empuje_pct(antes, despues)}
            if paso_ == "a":
                recortes = []
                for ti, tr in enumerate(vivo_carga.TRAMOS):
                    fila_ = []
                    for j in range(P):
                        r = celdas[tr][j] if j < len(celdas[tr]) else None
                        b0 = BETA_LISTA[ti]
                        x = None if not r or r["n"] < CAL_N_MIN else r[
                            "beta_paso" if a.calibrar_con == "paso"
                            else "beta_formula"]
                        if x is None:
                            fila_.append(b0)
                            recortes.append(f"{tr} pos {j} sin dato (queda {b0:g})")
                            continue
                        y = min(max(x, 0.0), BETA_CAL_MAX)
                        if y != x:
                            recortes.append(f"{tr} pos {j} {x:.2f} -> {y:g}")
                        fila_.append(round(y, 3))
                    betas[tr] = fila_
                _guardar(BETA_CAL_ARCHIVO, {"beta": betas,
                                            "metodo": a.calibrar_con, "n": n})
                p.anotar(f"beta*        {a.calibrar_con}: {json.dumps(betas)}; "
                         f"recortes {recortes or 'ninguno'}; archivo "
                         f"{BETA_CAL_ARCHIVO.name}")
    finally:
        orden(p, k, "neutro", {})
    sum_a = sum_c = 0.0
    n_a = n_c = 0
    for tr in vivo_carga.TRAMOS:
        na, fa, ma, da = _cal_tramo(res["a"]["celdas"][tr])
        nc, fc, mc, dc = _cal_tramo(res["c"]["celdas"][tr])
        if na and nc:
            sum_a += da * na
            sum_c += dc * nc
            n_a += na
            n_c += nc
        ea, ec = res["a"]["empuje"].get(tr), res["c"]["empuje"].get(tr)

        def emp(e):
            return ("-" if not e else f"entradas por empujon aceptadas {e[1]:.2f} % "
                    f"y de rechazo {e[2]:.2f} %, rechazadas empujadas {e[3]:.2f} % "
                    f"de {e[0]} emitidos")
        p.anotar(f"antes/despues {tr}: beta 1/1/2 f {fa:.3f} m_con {ma:.3f} "
                 f"|m_con - f| {da:.3f} ({emp(ea)}); beta* f {fc:.3f} m_con "
                 f"{mc:.3f} |m_con - f| {dc:.3f} ({emp(ec)})")
    if not (n_a and n_c):
        p.anotar("calibrado    MAL sin emitidos contados en alguna pasada")
        return malos + 1
    da, dc = sum_a / n_a, sum_c / n_c
    ok = dc < da
    p.anotar(f"calibrado    {'ok ' if ok else 'MAL'} |m_con - f| pesado por emitidos: "
             f"{da:.4f} con beta 1/1/2, {dc:.4f} con beta* (se espera menor); los "
             "aceptados de las dos pasadas son textos distintos: la comparacion "
             "de aceptados va por --fase alternar --beta-archivo")
    return malos + (not ok)


def _tasa(a: int, b: int) -> str:
    return f"{100 * a / b:.2f} % ({a} de {b})" if b else "- (0 de 0)"


def _tasas_filas(p: Panel, nom: str, d: dict, pd: dict, t: dict) -> None:
    """Filas por tramo de ``--fase tasas`` con las cuentas por nombre del intervalo
    (``d`` lista, ``pd`` pares en la posicion 0; grupo vivo)."""
    for tr in vivo_carga.TRAMOS:
        v = d.get(tr) or {}
        a_emp, r_emp = v.get("aceptada_borrador_empujado", 0), v.get(
            "rechazo_borrador_empujado", 0)
        a_b, r_b = v.get("aceptada_borrador", 0), v.get("rechazo_borrador", 0)
        a_pb, r_pb = v.get("aceptada_por_beta", 0), v.get("rechazo_por_beta", 0)
        a_bp, r_bp = (v.get("aceptada_borrador_por_beta", 0),
                      v.get("rechazo_borrador_por_beta", 0))
        r_em = v.get("rechazo_emitidas", 0)
        a_mc, r_mc = (v.get("aceptada_borrador_marcado_corr", 0),
                      v.get("rechazo_borrador_marcado_corr", 0))
        if a_mc + r_mc:
            p.anotar(
                f"tasas corr   {nom} {tr}: acierto de las propuestas marcadas como "
                f"correccion {_tasa(a_mc, a_mc + r_mc)}; de las empujadas sin marca "
                f"{_tasa(a_emp - a_mc, (a_emp - a_mc) + (r_emp - r_mc))}")
        pasos = sum(x["tramos"][tr][0] for x in t.values() if tr in x["tramos"])
        acep = sum(x["tramos"][tr][1] for x in t.values() if tr in x["tramos"])
        prop_ = sum(x["tramos"][tr][2] for x in t.values() if tr in x["tramos"])
        p.anotar(
            f"tasas        {nom} {tr}: ACEPTACION POR PROPUESTA "
            f"{_tasa(a_b, a_b + r_b)} (aceptadas de las propuestas verificadas; "
            f"metricas: {_tasa(acep, prop_)} de las propuestas hechas); acierto de "
            "las propuestas empujadas "
            f"{_tasa(a_emp, a_emp + r_emp)}, de las no empujadas "
            f"{_tasa(a_b - a_emp, (a_b - a_emp) + (r_b - r_emp))}; aprovechamiento "
            f"de las entradas por empujon {_tasa(a_pb, a_pb + r_pb)}; dano (propuesta "
            f"solo por el empujon y rechazada) {_tasa(r_bp, a_bp + r_bp)}; correcto "
            f"en la lista fuera de los 16 {_tasa(v.get('rechazo_fuera_16', 0), r_em)} "
            f"de los rechazos; {acep / pasos if pasos else 0:.3f} aceptados por paso "
            f"({pasos} pasos, dato)")
        w = pd.get(tr)
        if not w:
            continue
        a_p, r_p = w.get("aceptada_borrador_pares", 0), w.get(
            "rechazo_borrador_pares", 0)
        a_b0, r_b0 = w.get("aceptada_borrador", 0), w.get("rechazo_borrador", 0)
        a_pp, r_pp = w.get("aceptada_por_pares", 0), w.get("rechazo_por_pares", 0)
        a_bpp, r_bpp = (w.get("aceptada_borrador_por_pares", 0),
                        w.get("rechazo_borrador_por_pares", 0))
        em0 = w.get("aceptada_emitidas", 0) + w.get("rechazo_emitidas", 0)
        suc = w.get("aceptada_sucesor", 0) + w.get("rechazo_sucesor", 0)
        p.anotar(
            f"tasas pares  {nom} {tr} (posicion 0): acierto de las propuestas "
            f"empujadas por pares {_tasa(a_p, a_p + r_p)}, de las no empujadas "
            f"{_tasa(a_b0 - a_p, (a_b0 - a_p) + (r_b0 - r_p))}; aprovechamiento "
            f"{_tasa(a_pp, a_pp + r_pp)}; dano {_tasa(r_bpp, a_bpp + r_bpp)}; "
            f"correcto sucesor fuera de los 16 "
            f"{_tasa(w.get('rechazo_fuera_16', 0), w.get('rechazo_emitidas', 0))} de "
            f"los rechazos; sucesor guardado {_tasa(suc, em0)} de las emitidas")


def _corrector_filas(p: Panel, nom: str, c: dict | None,
                     captura_apagada: bool = False) -> int:
    """Filas de la capa correctora (``/vivo/estado`` ``corrector``): version en
    servicio, aceptacion por propuesta medida de la version en servicio y de la
    anterior (crudas, grupo vivo, desde que cada una entro), cargas, descartes y la
    captura liviana. Sin la capa instalada, una fila que lo dice. Con
    ``captura_apagada`` (a proposito), la fila de fragmentos es dato."""
    if not c:
        p.anotar(f"tasas capa   {nom}: sin capa correctora (subir --corrector)")
        return 0

    def acep(x):
        if not x or not x.get("verificadas"):
            return "- (0 de 0)"
        return _tasa(int(x["aceptadas"]), int(x["verificadas"]))
    ant = c.get("anterior") or {}
    p.anotar(
        f"tasas capa   {nom}: version {c.get('version')} en la ranura {c.get('usar')} "
        f"(oculta max {c.get('oculta_max')}, estado max {c.get('estado_max')}, tope "
        f"{c.get('tope')}); ACEPTACION POR PROPUESTA de la version en servicio "
        f"{acep(c.get('en_servicio'))}, de la anterior (v{ant.get('version', '-')}) "
        f"{acep(ant)}; cargadas {c.get('cargados')}, descartadas "
        f"{c.get('descartados')}; desbordes de n-gramas "
        f"{c.get('desbordes_ngramas')} (dato)")
    cap = c.get("captura") or {}
    if cap:
        p.anotar(
            f"tasas captura {nom}: filas {cap.get('filas')} en "
            f"{cap.get('fragmentos')} fragmentos ({cap.get('bytes_por_fila')} bytes "
            f"por fila), descartadas {cap.get('descartadas')}, borradas por el tope "
            f"{cap.get('borrados')}; camino de referencia por entrada no contigua "
            f"{cap.get('no_contiguo') or 0}; calentado al arrancar "
            f"{cap.get('calentado')} (dato)")
        hm = cap.get("host_ms_por_llamada") or {}
        p.anotar(f"tasas host   {nom}: ms de CPU por llamada de la captura (si una "
                 "parte sincroniza con la placa, aca se ve el paso entero): "
                 + ", ".join(f"{k} {v:.3f} ms ({(cap.get('llamadas') or {}).get(k)}"
                             " llamadas)" for k, v in sorted(hm.items()))
                 + " (dato)")
        return int(not _corrector_fragmentos(p, nom, cap, captura_apagada))
    return 0


CAPA_METRICAS_S = 25.0   # la API lee la capa cada 10 s (``metricas_memoria``)


# datos de ``vllm:q4_vivo_capa_historia`` que se mueven mientras la version esta en
# servicio (la lectura de la API es cada 10 s): en la de ``orden`` 0 son dato
HISTORIA_MOVILES = ("aceptadas", "propuestas")


def _historia_esperada(servicio) -> dict:
    """{(version, dato): valor} del bloque ``servicio`` de ``/vivo/estado`` (los
    datos ausentes o no finitos no salen, como en ``/metrics``)."""
    out = {}
    for x in servicio if isinstance(servicio, list) else ():
        if not isinstance(x, dict) or x.get("version") is None:
            continue
        for dato, v in x.items():
            if dato == "version" or not isinstance(v, int | float) or isinstance(
                    v, bool) or not math.isfinite(v):
                continue
            out[(str(int(x["version"])), dato)] = float(v)
    return out


def _historia_ok(g: dict, esperado: dict) -> bool:
    """Las mismas series; iguales (1e-6 relativo) salvo las cuentas de la version
    en servicio, que se mueven entre lecturas."""
    if set(g) != set(esperado):
        return False
    actual = {v for (v, d), x in esperado.items() if d == "orden" and x == 0}
    return all(abs(g[s] - x) <= 1e-6 * max(1.0, abs(x)) for s, x in esperado.items()
               if not (s[0] in actual and s[1] in HISTORIA_MOVILES))


def _capa_metricas(p: Panel, nom: str, k: str) -> int:
    """``vllm:q4_vivo_capa_version{rol}`` y ``_aceptacion{rol}`` de ``/metrics``
    contra el bloque ``corrector`` de ``/vivo/estado`` leido en el mismo momento:
    version en servicio y anterior (sin anterior, sin serie), aceptacion de cada una
    (sin propuestas, sin serie; a 1e-3, por los chequeos de salud entre las dos
    lecturas); ``_datos{tramo}`` sumado contra las filas de la captura (un engine
    sin la familia: dato) y ``_avance`` como dato (solo sale con un entrenador
    informando). Reintenta hasta ``CAPA_METRICAS_S`` (la lectura de la API es cada
    10 s)."""
    pre = "vllm:q4_vivo_capa_"
    fin = time.monotonic() + CAPA_METRICAS_S
    while True:
        c = http("/vivo/estado", k).get("corrector") or {}
        m = vivo_carga.metricas(URL)
        g = {(n.removeprefix(pre), dict(et).get("rol")): v for (n, et), v in m.items()
             if n.startswith(pre)
             and n.removeprefix(pre) in ("version", "aceptacion")}
        datos = {dict(et).get("tramo"): v for (n, et), v in m.items()
                 if n == pre + "datos"}
        avance = [v for (n, _), v in m.items() if n == pre + "avance"]
        esperado = {}
        ant = c.get("anterior")
        for rol, ver, bloque in (("actual", c.get("version"), c.get("en_servicio")),
                                 ("anterior", (ant or {}).get("version"), ant)):
            if ver is None:
                continue
            esperado[("version", rol)] = float(ver)
            a = (bloque or {}).get("aceptacion")
            if a is not None:
                esperado[("aceptacion", rol)] = float(a)
        hist = {(dict(et).get("version"), dict(et).get("dato")): v
                for (n, et), v in m.items() if n == pre + "historia"}
        hist_esp = _historia_esperada(c.get("servicio"))
        ok_hist = "servicio" not in c or _historia_ok(hist, hist_esp)
        filas = (c.get("captura") or {}).get("filas")
        sin_ped = (c.get("captura") or {}).get("filas_sin_pedido", 0)
        ok_datos = not datos or (filas is not None
                                 and sum(datos.values()) == float(filas - sin_ped))
        ok = ok_datos and ok_hist and (set(g) == set(esperado) and all(
            abs(g[x] - v) <= (0 if x[0] == "version" else 1e-3)
            for x, v in esperado.items()))
        if ok or time.monotonic() > fin:
            break
        time.sleep(2.0)

    def texto(d):
        return ", ".join(f"{n}{{rol={r}}} {v:.4g}"
                         for (n, r), v in sorted(d.items())) or "-"
    if datos:
        tx_datos = (", ".join(f"{t} {v:.0f}" for t, v in sorted(datos.items()))
                    + f" (suma {sum(datos.values()):.0f} contra filas de la captura "
                    f"con pedido {filas - sin_ped} = {filas} - {sin_ped} sin pedido"
                    ")")
    else:
        tx_datos = "sin la familia (engine anterior; dato)"
    if "servicio" in c:
        versiones = sorted({v for v, _ in hist_esp},
                           key=lambda v: hist_esp.get((v, "orden"), 99))
        tx_hist = "; ".join(
            f"v{v} " + ", ".join(f"{d} {hist.get((v, d), float('nan')):.4g}"
                                 for d in ("orden", "contra", "prueba_inferior",
                                           "prueba_superior", "prueba_pedidos",
                                           "aceptadas", "propuestas")
                                 if (v, d) in hist_esp)
            for v in versiones)
        tx_hist = (f"{'ok' if ok_hist else 'MAL'} {len(hist)} series contra "
                   f"{len(hist_esp)} de /vivo/estado ({tx_hist or '-'})")
    else:
        tx_hist = "sin el bloque servicio (engine anterior; dato)"
    tx_avance = (f"{avance[0]:.3f}" if avance
                 else "no sale (ningun entrenador informando)")
    p.anotar(f"metricas capa {'ok ' if ok else 'MAL'} {nom}: /metrics {texto(g)}; "
             f"/vivo/estado {texto(esperado)}; datos {tx_datos}; avance "
             f"{tx_avance} (dato); historia {tx_hist}")
    return int(not ok)


def _orden_cero(p: Panel, nom: str, k: str) -> int:
    """``tasas --cero``: la orden del boton del tablero, ``POST /vivo/corrector
    {"accion": "cero"}``, contra el engine. ok si responde con todos los rangos en
    la ranura 0 y version 0 (iguales entre si), la marca escrita (``marca.ok``) y
    ``/vivo/estado`` en la ranura 0 despues."""
    try:
        r = http("/vivo/corrector", k,
                 {"accion": "cero", "motivo": "vivo_engine tasas"})
    except (OSError, ValueError) as e:
        p.anotar(f"orden cero   MAL {nom}: {type(e).__name__}: {e}")
        return 1
    fotos = [x.get("despues") or {} for x in r.get("resultados") or []]
    antes = [(x.get("antes") or {}).get("version") for x in r.get("resultados") or []]
    marca = r.get("marca") or {}
    c = http("/vivo/estado", k).get("corrector") or {}
    iguales = len(fotos) >= 1 and len({json.dumps(x, sort_keys=True)
                                       for x in fotos}) == 1
    en_cero = all(x.get("usar") == 0 and x.get("version") == 0 for x in fotos)
    ok = (iguales and en_cero and marca.get("ok") is True
          and c.get("usar") == 0)
    p.anotar(f"orden cero   {'ok ' if ok else 'MAL'} {nom}: {len(fotos)} rangos "
             f"{'iguales' if iguales else 'DISTINTOS'}, version antes {antes} -> "
             f"usar {[x.get('usar') for x in fotos]} version "
             f"{[x.get('version') for x in fotos]}; marca ok {marca.get('ok')} "
             f"({marca.get('ruta')}"
             f"{'; ' + marca['error'] if marca.get('error') else ''}"
             f"); /vivo/estado usar {c.get('usar')} version {c.get('version')}")
    return int(not ok)


def _corrector_fragmentos(p: Panel, nom: str, cap: dict,
                          captura_apagada: bool = False) -> bool:
    """Los fragmentos cerrados de la captura liviana de este arranque (la carpeta
    de ``/vivo/estado``, misma ruta en el host): formas y tipos (``leer_fragmento``),
    ``lp`` sin NaN en las posiciones verificadas (j < min(ns, nb); -inf: p = 0
    con los filtros del Qwen4) y g finita; ok con al menos un fragmento y nada de
    eso. Dato: candidatos con p > 0 y posiciones con alguno. Con la captura apagada
    a proposito, la fila (y la falta de fragmentos) es dato: el resultado es ok
    salvo un error de lectura o un NaN en lo que ya habia."""
    import numpy as np

    F = formato_corrector()
    frags = F.fragmentos(cap.get("carpeta") or "")
    filas = nan_lp = malas_g = total_lp = vivos = pos = pos_vivas = 0
    # la senal en_lista de los candidatos verificados: prueba que la lista se llena
    # (si la version de las senales la trae)
    i_lista = (F.SENALES_VIVO.index("en_lista") if "en_lista" in F.SENALES_VIVO
               else None)
    en_lista = pos_lista = 0
    # posiciones verificadas con alguna lp NaN: por fragmento y ejemplos
    nan_frag: dict[str, int] = {}
    nan_ej: list[str] = []
    nan_todas = nan_ultima = 0
    try:
        for d in frags:
            a = F.leer_fragmento(d)
            n = len(a["meta"])
            filas += n
            ver = F.verificadas(a["meta"])                         # [n, P]
            malas = ver & np.isnan(a["lp"]).any(-1)                # [n, P]
            if malas.any():
                nan_frag[pathlib.Path(str(d)).name] = int(malas.sum())
                nan_todas += int((malas & np.isnan(a["lp"]).all(-1)).sum())
                for r, j in zip(*np.nonzero(malas)):
                    ns_r = int(a["meta"]["ns"][r])
                    nan_ultima += int(j == ns_r - 1)
                    if len(nan_ej) < 12:
                        nan_ej.append(f"(pedido {int(a['meta']['pedido'][r])}, paso "
                                      f"{int(a['meta']['paso'][r])}, j {int(j)}, ns "
                                      f"{ns_r}, nb {int(a['meta']['nb'][r])})")
            lp = a["lp"][ver]                                      # [m, K]
            total_lp += lp.size
            nan_lp += int(np.isnan(lp).sum())
            fin = np.isfinite(lp)
            vivos += int(fin.sum())
            pos += len(lp)
            pos_vivas += int(fin.any(1).sum())
            if i_lista is not None:
                lista = a["x"][ver][..., i_lista] > 0              # [m, K]
                en_lista += int(lista.sum())
                pos_lista += int(lista.any(1).sum())
            malas_g += int((~np.isfinite(a["g"].astype(np.float32))).sum())
    except (OSError, ValueError) as e:
        p.anotar(f"fragmentos   MAL {nom}: {type(e).__name__}: {e}")
        return False
    sano = nan_lp == 0 and malas_g == 0
    ok = sano if captura_apagada else (bool(frags) and sano and total_lp > 0)
    marca = "ok " if ok else "MAL"
    if captura_apagada and ok:
        marca = "dato (captura apagada a proposito)"
    p.anotar(f"fragmentos   {marca} {nom}: {len(frags)} cerrados en "
             f"{cap.get('carpeta')}, {filas} filas; lp en posiciones verificadas: "
             f"NaN {nan_lp} de {total_lp}; g no finitas {malas_g}; dato: candidatos "
             f"con p > 0 {_tasa(vivos, total_lp)}, posiciones verificadas con alguno "
             f"{_tasa(pos_vivas, pos)}; "
             + (f"candidatos en la lista (en_lista > 0) {_tasa(en_lista, total_lp)}"
                f", posiciones con alguno {_tasa(pos_lista, pos)}"
                if i_lista is not None else
                f"sin la senal en_lista (version {F.SENALES_VERSION})"))
    if nan_frag:
        p.anotar(f"fragmentos   nan {nom}: {sum(nan_frag.values())} posiciones "
                 f"verificadas con NaN ({nan_todas} con los 16 NaN, {nan_ultima} en "
                 f"la ultima verificada j = ns - 1) por fragmento {nan_frag}; "
                 f"ejemplos {', '.join(nan_ej)} (dato)")
    return ok


CAMBIOS_DIR = pathlib.Path(
    "/home/usuario/proyectos/vllm-IdiotSavant/datos/t/borrador_vivo/corrector_cambios")


def formato_corrector():
    """``vivo/corrector_formato.py`` de ESTE arbol, cargado por ruta (numpy y
    safetensors)."""
    import importlib.util

    ruta = AQUI.parents[2] / "vllm" / "idiotsavant" / "vivo" / "corrector_formato.py"
    spec = importlib.util.spec_from_file_location("_formato_vivo_engine", ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fase_cambios(a: argparse.Namespace, p: Panel, k: str, viv: list[str],
                 P: int, N: int) -> int:
    """Cambio de capa sin pausa: durante la generacion, ``--cambios`` cargas con
    puesta en servicio (capas con g = 0, versiones nuevas; cada una va a la ranura
    libre) cada ``--cambios-cada`` s. Fila por cambio de ``/vivo/estado``
    ``corrector.cambios``: el hueco entre pasos en que entro contra la mediana de
    los 20 vecinos y el mayor hueco en +-5 pasos; criterio: hueco <= 1,5 x mediana
    + 2 ms (indistinguible del ruido normal entre pasos)."""
    import threading
    import urllib.error

    est = http("/vivo/estado", k)
    c0 = est.get("corrector")
    if not c0:
        p.anotar("cambios      MAL el engine no trae la capa (subir --corrector)")
        return 1
    F = formato_corrector()
    CAMBIOS_DIR.mkdir(parents=True, exist_ok=True)
    v0 = int(time.time()) * 100
    archivos = []
    for i in range(a.cambios):
        ruta = CAMBIOS_DIR / f"v{v0 + i}.safetensors"
        F.escribir_pesos(ruta, F.cero(semilla=i), v0 + i)
        archivos.append((v0 + i, ruta))
    hechos, fallos = [], []

    def cambiar():
        time.sleep(4.0)
        for v, ruta in archivos:
            try:
                http("/vivo/corrector", k, {"accion": "cargar", "archivo": str(ruta),
                                            "usar": True,
                                            "motivo": "vivo_engine cambios"})
                hechos.append(v)
            except urllib.error.HTTPError as e:
                fallos.append(f"v{v}: {e.code} {e.read()[:200]!r}")
            time.sleep(a.cambios_cada)

    hilo = threading.Thread(target=cambiar, daemon=True)
    hilo.start()
    casos = list(vivo_carga.casos_extra())[:1] + CASOS_MEMORIA[:2]
    t = tanda(p, k, {"vivo": viv[:1]}, casos, "cambios", por_pedido=True)
    hilo.join(timeout=a.cambios * a.cambios_cada + 30)
    malos = sum(1 for v in t.values() if v["mal"]) + len(fallos)
    for f in fallos:
        p.anotar(f"cambios      MAL carga rechazada {f}")
    c = http("/vivo/estado", k).get("corrector") or {}
    medidos = [x for x in c.get("cambios", []) if x.get("version") in hechos
               and x.get("medido")]
    for x in medidos:
        lim = 1.5 * x["mediana_vecinos_ms"] + 2.0
        ok = x["hueco_ms"] <= lim
        malos += not ok
        p.anotar(f"cambios      {'ok ' if ok else 'MAL'} v{x['version']} ranura "
                 f"{x['de']} -> {x['a']} en el paso {x['paso']}: hueco "
                 f"{x['hueco_ms']:.2f} ms, mediana de los 20 vecinos "
                 f"{x['mediana_vecinos_ms']:.2f} ms, maximo en +-5 pasos "
                 f"{x['max_5_ms']:.2f} ms (tope {lim:.2f})")
    ok = len(medidos) >= max(1, len(hechos) // 2)
    malos += not ok
    p.anotar(f"cambios      {'ok ' if ok else 'MAL'} {len(hechos)} de {a.cambios} "
             f"cargas hechas, {len(medidos)} medidas (las que cayeron sin 10 pasos "
             "de cada lado no se miden)")
    return malos


def _capa_en_pasada(p: Panel, nom: str, c0: dict, c1: dict) -> int:
    """Fila ``tasas capa``: la version, la ranura y las cargas de la capa al empezar
    (``c0``) y al terminar (``c1``) la pasada; MAL si algo cambio."""
    foto = [(c.get("version"), c.get("usar"), c.get("cargados")) for c in (c0, c1)]
    igual = foto[0] == foto[1]
    p.anotar(f"tasas capa   {'ok ' if igual else 'MAL'} {nom}: en servicio "
             f"v{foto[0][0]} ranura {foto[0][1]} al empezar y v{foto[1][0]} "
             f"ranura {foto[1][1]} al terminar; cargadas {foto[0][2]} -> "
             f"{foto[1][2]}")
    return int(not igual)


def fase_tasas(a: argparse.Namespace, p: Panel, k: str, viv: list[str], P: int,
               N: int) -> int:
    """Tasas por token de UNA configuracion de la memoria corta (sin alternar y con
    el grupo de control en 0 %: todos los pedidos con lo medido; al final se
    repone el por ciento de antes y neutro): la lista de n = ``--lista`` (o N) con
    beta ``--beta-lista`` (por defecto 0/0/0; o ``--beta-archivo``), ``--corr G`` y
    ``--beta-pares B`` en los tres tramos (0: apagados); los dos extra y los tres
    largos de a uno. Con ``--sin-captura``, la captura de la capa apagada durante la
    medicion y prendida al final (fila ``captura``). Filas por tramo de las cuentas
    por nombre del intervalo (grupo vivo); la forma del pedido es dato. Chequeos: el
    engine trae las cuentas por nombre, y con ``--beta-pares`` los pares
    instalados."""
    n = a.lista or N
    if not 16 <= n <= N:
        raise SystemExit(f"--lista {n}: de 16 a {N} (tope del arranque)")
    corr = float(a.corr or 0.0)
    bpar = float(a.beta_pares or 0.0)
    beta = beta_lista(a)
    sin_cap = bool(getattr(a, "sin_captura", False))
    casos = list(vivo_carga.casos_extra()) + CASOS_MEMORIA
    nom = (f"tasas lista {n}"
           + (f" beta {pathlib.Path(a.beta_archivo).name}" if a.beta_archivo
              else " beta " + "/".join(f"{x:g}" for x in beta))
           + f" corr {corr:g} beta_pares {bpar:g}"
           + (" sin captura" if sin_cap else ""))
    malos = 0
    est0 = http("/vivo/estado", k)
    control_antes = est0.get("control_por_ciento_api")
    if sin_cap and not est0.get("corrector"):
        raise SystemExit("--sin-captura: el engine no trae la capa (subir "
                         "--corrector)")
    filas_cap0 = ((est0.get("corrector") or {}).get("captura") or {}).get("filas")
    p.etapa(nom, 300)
    try:
        r = http("/vivo/control", k, {"por_ciento": 0,
                                      "motivo": "vivo_engine memoria --fase tasas"})
        p.anotar(f"control      {r.get('antes')} -> {r.get('despues')} % (todos los "
                 f"pedidos con lo medido; al final vuelve a {control_antes})")
        if sin_cap:
            r = http("/vivo/corrector", k, {"accion": "medir", "captura": False})
            medir = [x.get("despues", {}).get("medir")
                     for x in r.get("resultados", [])]
            if not medir or any(not x or x.get("captura") is not False
                                for x in medir):
                raise SystemExit(f"--sin-captura: la captura no se apago ({medir})")
            p.anotar(f"captura      apagada para la medicion: medir {medir}; filas "
                     f"escritas hasta aca {filas_cap0} (dato)")
        orden(p, k, "neutro", {})
        ordenes_lista(p, k, n, P, beta=beta)
        if a.beta_archivo:
            poner_betas(p, k, _betas_de_archivo(a.beta_archivo, P))
        if corr:
            orden(p, k, "memoria", {"tramos": [0, 1, 2], "corr": corr})
        if bpar:
            orden(p, k, "memoria", {"tramos": [0, 1, 2], "beta_pares": bpar})
        est = http("/vivo/estado", k)
        p.anotar(f"ordenes      {nom}: n {json.dumps(est.get('n_tramo'))} beta "
                 f"{json.dumps(est.get('beta_tramo'))} corr "
                 f"{json.dumps(est.get('corr_tramo'))} beta_pares "
                 f"{json.dumps(est.get('beta_pares_tramo'))} pares_n "
                 f"{est.get('pares_n')} alternar {est.get('alternar')} (apagada)")
        antes = est["memoria"]
        t = tanda(p, k, {"vivo": viv[:1]}, casos, nom, semilla=a.alternar_semilla,
                  por_pedido=True, lista=True, forma_dato=True)
        despues = http("/vivo/estado", k)["memoria"]
    finally:
        orden(p, k, "neutro", {})
        if control_antes is not None:
            http("/vivo/control", k, {"por_ciento": int(control_antes),
                                      "motivo": "vivo_engine memoria --fase tasas"})
        if sin_cap:
            r = http("/vivo/corrector", k, {"accion": "medir", "captura": True})
            medir = [x.get("despues", {}).get("medir")
                     for x in r.get("resultados", [])]
            ok = bool(medir) and all(x and x.get("captura") is True for x in medir)
            c1 = http("/vivo/estado", k).get("corrector") or {}
            filas_cap1 = (c1.get("captura") or {}).get("filas")
            p.anotar(f"captura      {'ok ' if ok else 'MAL'} prendida de vuelta: "
                     f"medir {medir}; filas escritas {filas_cap0} antes y "
                     f"{filas_cap1} despues de la medicion (dato)")
            malos += int(not ok)
    malos += sum(1 for v in t.values() if v["mal"])
    d, pd = {}, {}
    for tr in vivo_carga.TRAMOS:
        c = f"vivo/{tr}"
        if "por_nombre" not in (despues.get(c) or {}):
            p.anotar("tasas        MAL el engine no trae las cuentas por nombre "
                     "(memoria.<grupo>/<tramo>.por_nombre)")
            return malos + 1
        a0 = (antes.get(c) or {}).get("por_nombre") or {}
        d[tr] = {x: y - a0.get(x, 0) for x, y in despues[c]["por_nombre"].items()}
        pc1 = ((despues.get("pares") or {}).get(c) or {}).get("por_nombre")
        if pc1 and (despues.get("pares") or {}).get("N"):
            pc0 = ((antes.get("pares") or {}).get(c) or {}).get("por_nombre") or {}
            pd[tr] = {x: y - pc0.get(x, 0) for x, y in pc1.items()}
    if bpar and not pd:
        p.anotar("tasas        MAL --beta-pares sin pares instalados (subir --pares)")
        malos += 1
    _tasas_filas(p, nom, d, pd, t)
    # la capa en servicio no cambia durante la pasada (ni otra carga en el medio)
    if est0.get("corrector"):
        malos += _capa_en_pasada(p, nom, est0["corrector"],
                                 http("/vivo/estado", k).get("corrector") or {})
    malos += _corrector_filas(p, nom, http("/vivo/estado", k).get("corrector"),
                              captura_apagada=sin_cap)
    if http("/vivo/estado", k).get("corrector"):
        malos += _capa_metricas(p, nom, k)
        if getattr(a, "cero", False):
            malos += _orden_cero(p, nom, k)
    m = _medida(t, lambda x: True)
    p.anotar(f"velocidad    {nom}: {m['acept_paso']:.3f} aceptados por paso, "
             f"{m['ms_paso']:.2f} ms por paso, {m['tok_s']:.1f} tok/s en "
             f"{m['pasos']} pasos (dato)")
    return malos


SEMILLA_RUIDO = 9876


def fase_ruido(a: argparse.Namespace, p: Panel, k: str, viv: list[str], P: int,
               N: int) -> int:
    """Control de ruido: los casos largos con OTRA serie de semillas
    (``SEMILLA_RUIDO``), beta 0 y la lista compartida con n = N (beta plana); la
    diferencia contra la de las semillas de siempre (memoria_con.json y
    memoria_beta_<N>.json)."""
    malos, res = 0, {}
    for nombre, poner in (("ruido beta 0", None),
                          (f"ruido n={N}", lambda: ordenes_lista(p, k, N, P))):
        p.etapa(nombre, 300)
        orden(p, k, "neutro", {})
        if poner:
            poner()
        t = tanda(p, k, {"vivo": viv}, CASOS_MEMORIA, nombre, semilla=SEMILLA_RUIDO,
                  por_pedido=True)
        orden(p, k, "neutro", {})
        _guardar(SALIDA / f"memoria_{nombre.replace(' ', '_').replace('=', '')}"
                 ".json", t)
        malos += sum(1 for v in t.values() if v["mal"])
        res[nombre] = _medida(t, lambda x: True)
        m = res[nombre]
        p.anotar(f"aceptados    {nombre}: {m['acept_paso']:.3f} por paso, "
                 f"{m['tok_s']:.1f} tok/s, {m['ms_paso']:.2f} ms por paso")
        p.anotar(f"por tramo    {nombre}: {_por_tramo(t, 'vivo')}")
    b0, bn = res["ruido beta 0"], res[f"ruido n={N}"]
    if b0["acept_paso"]:
        p.anotar(f"ruido        otras semillas: beta {bn['acept_paso']:.3f} contra "
                 f"beta 0 {b0['acept_paso']:.3f} "
                 f"({100 * (bn['acept_paso'] / b0['acept_paso'] - 1):+.1f} %)")
    return malos


def fase_tamanos(a: argparse.Namespace, p: Panel, k: str, viv: list[str],
                 P: int, N: int) -> int:
    """Casos largos (``CASOS_MEMORIA``, ``--pedidos`` ids del grupo vivo, mismas
    semillas que las otras fases) con ``--lista n`` (beta plana, siembra 0, lista
    vacia al empezar) para cada n de ``--tamanos``, sin reiniciar (n en caliente,
    hasta el tope N del arranque). Filas ``aceptados``, ``por tramo`` y ``lista``
    por tamano, guardado en ``memoria_n_<n>.json``, y la tabla contra beta 0
    (``memoria_con.json``) y las pasadas con beta de ``memoria_beta_<N>.json``."""
    if a.ruido:
        return fase_ruido(a, p, k, viv, P, N)
    # cada tamano: un entero para los tres tramos, o p/r/h (pensamiento, respuesta,
    # herramienta) como 512/512/128
    # con ``--extra``: los casos extra largos (``vivo_carga.casos_extra``, 6 a 16 mil
    # tokens de salida) con sus archivos aparte; el tamano 0 es la pasada beta 0
    extra = getattr(a, "extra", False)
    casos = list(vivo_carga.casos_extra()) if extra else CASOS_MEMORIA
    raiz = "memoria_extra" if extra else "memoria"
    try:
        tamanos = [tuple(int(y) for y in x.split("/"))
                   for x in a.tamanos.split(",") if x.strip()]
    except ValueError:
        tamanos = []
    if (not tamanos or any(len(n) not in (1, 3) for n in tamanos)
            or any(not (16 <= y <= N or (extra and n == (0,))) for n in tamanos
                   for y in n)):
        raise SystemExit(f"--tamanos {a.tamanos!r}: enteros de 16 a {N}, o p/r/h"
                         + (" (con --extra, 0 = beta 0)" if extra else ""))
    tamanos = [n[0] if len(n) == 1 else n for n in tamanos]
    por_t = a.listas == "por_tramo"
    pref = "t" if por_t else "n"
    if not por_t and any(not isinstance(n, int) and len(set(n)) > 1
                         for n in tamanos):
        # con la lista compartida vale el n del tramo de ENTRADA del pedido para
        # toda la lista: p/r/h distintos no hacen lo que parecen
        raise SystemExit(f"--tamanos {a.tamanos!r}: p/r/h distintos van con "
                         "--listas por_tramo")
    hechos: dict[str, pathlib.Path] = {}

    def texto(n) -> str:
        return str(n) if isinstance(n, int) else "/".join(map(str, n))

    def nombre_de(n) -> str:
        if n == 0:
            return "extra beta 0"
        nom = f"por_tramo n={texto(n)}" if por_t else f"n={texto(n)}"
        if por_t and a.cruce:
            nom += f" cruce {a.cruce:g}"
        return ("extra " if extra else "") + nom

    def archivo_de(n) -> pathlib.Path:
        if n == 0:
            return SALIDA / f"{raiz}_beta0.json"
        cola = f"_c{a.cruce:g}" if a.cruce else ""
        return SALIDA / f"{raiz}_{pref}_{texto(n).replace('/', '-')}{cola}.json"
    malos = 0
    for n in tamanos:
        nom = nombre_de(n)
        p.etapa(nom, 900 if extra else 300)
        orden(p, k, "neutro", {})
        if n != 0:
            ordenes_lista(p, k, n, P, listas=a.listas, cruce=a.cruce)
        est = http("/vivo/estado", k)
        p.anotar(f"ordenes      {nom}: n {json.dumps(est.get('n_tramo'))} listas "
                 f"{json.dumps(est.get('listas_tramo'))} cruce "
                 f"{json.dumps(est.get('cruce_tramo'))} beta "
                 f"{json.dumps(est.get('beta_tramo'))} siembra "
                 f"{json.dumps(est.get('siembra_tramo'))}")
        t = tanda(p, k, {"vivo": viv}, casos, nom, por_pedido=True,
                  lista=n != 0)
        orden(p, k, "neutro", {})
        _guardar(archivo_de(n), t)
        hechos[nom] = archivo_de(n)
        malos += sum(1 for v in t.values() if v["mal"])
        m = _medida(t, lambda x: True)
        p.anotar(f"aceptados    {nom}: {m['acept_paso']:.3f} por paso, "
                 f"{m['tok_s']:.1f} tok/s, {m['ms_paso']:.2f} ms por paso, "
                 f"{m['tokens']} tokens (media de textos distintos: lo apareado "
                 "sale del juez sobre capturas)")
        p.anotar(f"por tramo    {nom}: {_por_tramo(t, 'vivo')}")
        if n != 0:
            malos += filas_lista_pedidos(p, nom, t)
    # la tabla, solo con las pasadas de ESTA corrida contra la base beta 0 (con la
    # fecha de su archivo: puede ser de otra sesion)
    b0 = SALIDA / f"{raiz}_beta0.json" if extra else MEMORIA_CON
    if "extra beta 0" in hechos:
        b0 = hechos.pop("extra beta 0")
    if not b0.exists():
        p.anotar(f"tabla        MAL falta la base beta 0 ({b0.name})")
        return malos + 1
    p.anotar(f"tabla        base beta 0: {b0.name} del "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(b0.stat().st_mtime))}")
    series = {"beta 0": _leer(b0)}
    for nom, ruta in hechos.items():
        series[nom] = _leer(ruta)
    comunes = None
    for s in series.values():
        ks = {x for x in s if x[0] == "vivo"}
        comunes = ks if comunes is None else comunes & ks
    comunes = comunes or set()
    p.anotar(f"tabla        {len(comunes)} pedidos comunes a {list(series)}")
    # el primer id de cada caso es el primer pedido en frio tras un reinicio: la
    # tabla va con todos y sin el
    for etiqueta, sel in (("todos", comunes),
                          ("sin el primer id", {x for x in comunes
                                                if x[2] != viv[0]})):
        base = _medida({x: v for x, v in series["beta 0"].items() if x in sel},
                       lambda x: True)
        for nombre, s in series.items():
            s = {x: v for x, v in s.items() if x in sel}
            m = _medida(s, lambda x: True)
            da = (100 * (m["acept_paso"] / base["acept_paso"] - 1)
                  if base["acept_paso"] else 0.0)
            dt = 100 * (m["tok_s"] / base["tok_s"] - 1) if base["tok_s"] else 0.0
            p.anotar(f"tabla        {etiqueta}, {nombre}: {m['acept_paso']:.3f} "
                     f"aceptados por paso ({da:+.1f} %), {m['tok_s']:.1f} tok/s "
                     f"({dt:+.1f} %), {m['ms_paso']:.2f} ms por paso ({m['n']} "
                     "pedidos)")
    return malos + (0 if comunes else 1)


def modo_memoria(a: argparse.Namespace, p: Panel) -> None:
    """Memoria corta en el engine (pedidos de a uno, ids fijos por grupo, misma
    semilla; casos largos de ``vivo_carga.casos_largos``: contexto de agente >= 5
    mil tokens y salida >= 2 mil, MAL si no llegan):

    * ``--fase con`` (engine con ``subir --memoria N``): neutro (velocidad por caso
      y total, en ``MEMORIA_CON``); con beta en el grupo vivo: el control con las
      huellas del neutro, aceptados por paso y las cuentas de ``/vivo/estado``
      ``memoria`` del intervalo; con ``--lista-vida``, lo mismo con la forma lista;
      al final, neutro;
    * ``--fase hoy`` (engine sin la memoria): la referencia en ``MEMORIA_HOY`` y,
      si ya hay ``MEMORIA_CON``, la comparacion;
    * ``--fase comparar``: solo la comparacion de los dos archivos (sin engine):
      huellas del neutro iguales a las de hoy en los dos grupos y costo en ms por
      paso y tok/s por caso y total."""
    if a.fase == "comparar":
        malos = comparar_hoy_con(p, _leer(MEMORIA_HOY), _leer(MEMORIA_CON))
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    k = exigir_arriba(p)
    est = http("/vivo/estado", k)
    P = int(est["posiciones"])
    instalada = est.get("memoria") is not None
    viv, con = ids_por_grupo(int(est["control_por_ciento"]), a.pedidos)
    ids = {"vivo": viv, "control": con}
    p.anotar(f"estado       ok  P {P}, memoria {'instalada' if instalada else 'no'}; "
             f"ids vivo {viv}, control {con}; casos {CASOS_MEMORIA} (entrada >= "
             f"{vivo_carga.ENTRADA_MIN}, salida >= {vivo_carga.SALIDA_MIN} tokens)")
    malos = 0
    if a.fase == "hoy":
        if instalada:
            raise SystemExit("--fase hoy va con el engine sin la memoria")
        orden(p, k, "neutro", {})
        # sin la pieza los dos grupos corren igual: basta el vivo
        t = tanda(p, k, {"vivo": viv}, CASOS_MEMORIA, "hoy", por_pedido=True)
        _guardar(MEMORIA_HOY, t)
        filas_velocidad(p, "hoy", t)
        malos += sum(1 for v in t.values() if v["mal"])
        if MEMORIA_CON.exists():
            malos += comparar_hoy_con(p, t, _leer(MEMORIA_CON))
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if not instalada:
        raise SystemExit("--fase con va con el engine subido con --memoria N")
    if a.fase == "costo":
        malos = fase_costo(p, k, ids, est)
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if a.fase == "neutro":
        malos = fase_neutro(p, k, ids, est, cortos=a.casos == "cortos")
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    N = int(est["memoria"].get("N"))
    p.anotar(f"memoria      {N} palabras de ventana; beta {est.get('beta_tramo')}")
    if a.fase == "tamanos":
        malos = fase_tamanos(a, p, k, viv, P, N)
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if a.fase == "tasas":
        malos = fase_tasas(a, p, k, viv, P, N)
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if a.fase == "cambios":
        malos = fase_cambios(a, p, k, viv, P, N)
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if a.fase == "calibrar":
        malos = fase_calibrar(a, p, k, viv, P, N)
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if a.fase == "alternar":
        malos = fase_alternar(a, p, k, viv, con, P, N)
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if a.fase == "brazos":
        malos = fase_brazos(a, p, k, viv, con, P, N)
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if a.fase == "extra":
        malos = fase_extra(a, p, k, viv, con, P, N)
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if a.fase == "siembra":
        malos = fase_siembra(a, p, k, viv, P)
        if malos:
            raise SystemExit(f"{malos} chequeos MAL")
        return
    if a.fase == "beta":
        # una pasada con beta en el grupo vivo; contra el neutro (memoria_con.json)
        # y las pasadas con beta de otros N, en los mismos pedidos
        p.etapa("frio", 600)
        orden(p, k, "neutro", {})
        # primeros pedidos del arranque (cache de prefijos fria) y su repeticion,
        # contra las huellas con la pieza (memoria_con.json) y sin ella (hoy)
        con_ref, hoy_ref = _leer(MEMORIA_CON), _leer(MEMORIA_HOY)
        uno = {"vivo": viv[:1]}
        frios = [tanda(p, k, uno, CASOS_MEMORIA, f"frio {n}", por_pedido=True,
                       solo={"modulo", "razonar"}) for n in (1, 2)]
        for x in frios[0]:
            h1, h2 = frios[0][x]["huella"], frios[1][x]["huella"]
            hc = con_ref.get(x, {}).get("huella")
            hh = hoy_ref.get(x, {}).get("huella")

            def cual(h, hc=hc, hh=hh):
                es = [n for n, r in (("con", hc), ("hoy", hh)) if h == r]
                return "igual a " + " y ".join(es) if es else "otra"

            p.anotar(f"frio         {x[1]} {x[2]}: primera {h1} ({cual(h1)}), "
                     f"segunda {h2} ({cual(h2)}); con {hc}, hoy {hh}")
        p.etapa("beta", 900)
        for _, cuerpo in cuerpos(a):
            if {"beta", "decaimiento", "forma", "vida", "siembra"} & cuerpo.keys():
                orden(p, k, "memoria", cuerpo)
        t = tanda(p, k, {"vivo": viv}, CASOS_MEMORIA, "beta", por_pedido=True)
        orden(p, k, "neutro", {})
        _guardar(_archivo_beta(N), t)
        malos = sum(1 for v in t.values() if v["mal"])
        series = {"neutro": _leer(MEMORIA_CON)}
        for ruta in sorted(SALIDA.glob("memoria_beta_*.json")):
            series[f"beta N={ruta.stem.rsplit('_', 1)[1]}"] = _leer(ruta)
        comunes = set(t)
        for s in series.values():
            comunes &= set(s)
        p.anotar(f"comparacion  {len(comunes)} pedidos comunes a {list(series)}")
        for nombre, s in series.items():
            s = {x: v for x, v in s.items() if x in comunes}
            m = _medida(s, lambda x: True)
            p.anotar(f"aceptados    {nombre}: {m['acept_paso']:.3f} por paso, "
                     f"{m['tok_s']:.1f} tok/s, {m['tokens']} tokens")
            p.anotar(f"por tramo    {nombre}: {_por_tramo(s, 'vivo')}")
        if malos or not comunes:
            raise SystemExit(f"{malos} pedidos MAL, {len(comunes)} comunes")
        return
    p.etapa("neutro", 1800)
    orden(p, k, "neutro", {})
    neutro = tanda(p, k, ids, CASOS_MEMORIA, "neutro", por_pedido=True)
    _guardar(MEMORIA_CON, neutro)
    filas_velocidad(p, "neutro", neutro)
    hoy = neutro   # referencia de las huellas del control en esta fase
    p.etapa("con beta", 1800)
    antes = http("/vivo/estado", k)["memoria"]
    if not a.beta:
        orden(p, k, "memoria", {"tramos": [0, 1, 2], "beta": [a.beta_valor] * P})
    for _, cuerpo in cuerpos(a):
        if {"beta", "decaimiento", "forma", "vida", "siembra"} & cuerpo.keys():
            orden(p, k, "memoria", cuerpo)
    est = http("/vivo/estado", k)
    p.anotar(f"beta         {json.dumps(est.get('beta_tramo'))} decaimiento "
             f"{json.dumps(est.get('decaimiento_tramo'))} forma "
             f"{json.dumps(est.get('forma_tramo'))} vida "
             f"{json.dumps(est.get('vida_tramo'))}")
    if a.captura:
        captura(p, k, "iniciar", a.captura)
    con_beta = tanda(p, k, ids, CASOS_MEMORIA, "beta", por_pedido=True)
    _guardar(_archivo_beta(N), {x: v for x, v in con_beta.items() if x[0] == "vivo"})
    if a.captura:
        time.sleep(3)
        captura(p, k, "parar")
        p.anotar(f"captura      corrida {est.get('carpeta')} (revisar con "
                 "vivo_revisar_corrida)")
    despues = http("/vivo/estado", k)["memoria"]
    malos += not comparar(p, "beta", hoy, con_beta, "control", True)
    dif = sum(hoy[x]["huella"] != con_beta[x]["huella"] for x in con_beta
              if x[0] == "vivo")
    p.anotar(f"beta         vivo: {dif} de {len(viv) * len(CASOS_MEMORIA)} huellas "
             "distintas a las del neutro (el empujon cambia el borrador y con el el "
             "camino del sorteo)")
    filas_velocidad(p, "beta", con_beta)
    for g in ids:
        p.anotar(f"aceptados    {g}: por paso {_aceptados_por_paso(neutro, g):.3f} "
                 f"en neutro, {_aceptados_por_paso(con_beta, g):.3f} con beta")
        p.anotar(f"por tramo    {g} neutro: {_por_tramo(neutro, g)}")
        p.anotar(f"por tramo    {g} beta: {_por_tramo(con_beta, g)}")
    malos += not cuentas_memoria(p, "empujon", antes, despues)
    tandas = [neutro, con_beta]
    if a.lista_vida is not None:
        # segunda pasada: los mismos beta con la forma lista (sin captura)
        p.etapa("lista", 1800)
        antes = http("/vivo/estado", k)["memoria"]
        orden(p, k, "memoria", {"tramos": [0, 1, 2], "forma": "lista",
                                "vida": a.lista_vida})
        est = http("/vivo/estado", k)
        p.anotar(f"lista        forma {json.dumps(est.get('forma_tramo'))} vida "
                 f"{json.dumps(est.get('vida_tramo'))}")
        lista = tanda(p, k, ids, CASOS_MEMORIA, "lista", por_pedido=True)
        despues = http("/vivo/estado", k)["memoria"]
        malos += not comparar(p, "lista", hoy, lista, "control", True)
        for g in ids:
            p.anotar(f"aceptados    {g}: por paso {_aceptados_por_paso(lista, g):.3f} "
                     f"con la lista")
            p.anotar(f"por tramo    {g} lista: {_por_tramo(lista, g)}")
        malos += not cuentas_memoria(p, "lista", antes, despues)
        filas_velocidad(p, "lista", lista)
        tandas.append(lista)
    orden(p, k, "neutro", {})
    malos += sum(1 for t in tandas for x in t.values() if x["mal"])
    if malos:
        raise SystemExit(f"{malos} chequeos MAL")


OPENCODE = pathlib.Path.home() / ".opencode/bin/opencode"
PEDIDO_RPG = ("Hacé un RPG de consola (CLI) en Python, jugable, con combate por "
              "turnos, inventario, niveles y guardado de partida; escribí el código en "
              "esta carpeta, probalo y corregí lo que falle")
PEDIDOS_OPENCODE = pathlib.Path(__file__).resolve().parent / "pedidos_opencode"


def texto_pedido(a: argparse.Namespace) -> str:
    """``--pedido`` o el texto de ``--pedido-archivo`` (ruta, o nombre de un archivo
    de ``PEDIDOS_OPENCODE`` sin ``.txt``) o el RPG; no los dos."""
    if a.pedido and a.pedido_archivo:
        raise SystemExit("--pedido o --pedido-archivo, no los dos")
    if a.pedido_archivo:
        ruta = pathlib.Path(a.pedido_archivo)
        if not ruta.is_file():
            ruta = PEDIDOS_OPENCODE / f"{a.pedido_archivo}.txt"
        texto = ruta.read_text().strip()
        if not texto:
            raise SystemExit(f"{ruta}: vacio")
        return texto
    return a.pedido or PEDIDO_RPG


def cortar_grupo(proc: subprocess.Popen) -> str:
    """SIGTERM al grupo del proceso (opencode y sus hijos), SIGKILL a los 15 s."""
    import signal

    def vivos() -> bool:
        try:
            os.killpg(proc.pid, 0)
            return True
        except ProcessLookupError:
            return False

    def esperar_grupo(tope: float) -> bool:
        t = time.time() + tope
        while vivos() and time.time() < t:
            time.sleep(0.5)
        return vivos()

    if proc.poll() is not None:
        como = f"ya habia terminado (salida {proc.returncode})"
    else:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(15)
            como = f"cortado con SIGTERM, salida {proc.returncode}"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(15)
            como = (f"cortado con SIGKILL (no salio con SIGTERM en 15 s), salida "
                    f"{proc.returncode}")
    # el resto del grupo (los hijos del sandbox mueren con el: --die-with-parent y
    # su espacio de pid) puede tardar un instante; si siguen a los 10 s, SIGKILL
    if esperar_grupo(10):
        os.killpg(proc.pid, signal.SIGKILL)
        quedan = ("quedaban procesos del grupo a los 10 s: SIGKILL; "
                  + ("QUEDAN todavia" if esperar_grupo(5) else "ya no queda ninguno"))
    else:
        quedan = "sin procesos del grupo"
    return f"{como}, {quedan}"


def fases_opencode(a: argparse.Namespace, pedido: str) -> list[tuple[str, str]]:
    """[(agente, mensaje)]: con ``--plan-agente``, primero ese agente con el pedido y
    despues ``--agente`` en la misma sesion con ``--mensaje-build``; si no, una."""
    if a.plan_agente:
        return [(a.plan_agente, pedido), (a.agente, a.mensaje_build)]
    return [(a.agente, pedido)]


def eventos_fase(base: pathlib.Path, fases: list[tuple[str, str]], i: int
                 ) -> pathlib.Path:
    if len(fases) == 1:
        return base / "eventos.jsonl"
    return base / f"eventos_{i + 1}_{fases[i][0]}.jsonl"


def sesion_de_eventos(ruta: pathlib.Path) -> str | None:
    """El id de la sesion principal: el ``sessionID`` del primer evento (las de los
    subagentes aparecen despues con otro id)."""
    if not ruta.is_file():
        return None
    for linea in ruta.read_text(errors="replace").splitlines():
        try:
            s = json.loads(linea).get("sessionID")
        except (ValueError, AttributeError):
            continue
        if s:
            return s
    return None


PLAN_MINIMO = 500


def texto_de_eventos(ruta: pathlib.Path) -> int:
    """Caracteres de texto que el agente escribio (partes ``text``) en ``ruta``."""
    n = 0
    if ruta.is_file():
        for linea in ruta.read_text(errors="replace").splitlines():
            try:
                e = json.loads(linea)
            except ValueError:
                continue
            parte = e.get("part") if isinstance(e, dict) else None
            if isinstance(parte, dict) and parte.get("type") == "text":
                n += len(parte.get("text") or "")
    return n


def planes_en(trabajo: pathlib.Path) -> list[pathlib.Path]:
    """Archivos .md o .txt de ``trabajo`` (sin node_modules) con al menos
    ``PLAN_MINIMO`` caracteres: un plan que el agente haya dejado escrito."""
    out = []
    for f in sorted(trabajo.rglob("*")):
        if (f.suffix.lower() in (".md", ".txt") and f.is_file()
                and "node_modules" not in f.parts):
            try:
                if len(f.read_text(errors="replace")) >= PLAN_MINIMO:
                    out.append(f)
            except OSError:
                pass
    return out


def procesos_en(raiz: pathlib.Path) -> list[int]:
    """Procesos del usuario con su directorio de trabajo dentro de ``raiz``."""
    out = []
    for d in pathlib.Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                cwd = pathlib.Path(os.readlink(d / "cwd"))
            except OSError:
                continue
            if cwd == raiz or raiz in cwd.parents:
                out.append(int(d.name))
    return out


def texto_fase(n: int, agente: str, antes: dict, despues: dict,
               segundos: float) -> list[str]:
    """Filas de una fase: pedidos, tokens y tok/s, y pasos y aceptados por tramo."""
    pre = vivo_carga.PREFIJO
    filas = [f"fase {n}       {agente} ({mmss(segundos)}): "
             + vivo_carga.texto_tramo(antes, despues, segundos)]
    for t in vivo_carga.TRAMOS:
        pasos = vivo_carga.delta(antes, despues, f"{pre}pasos_total", tramo=t)
        acept = vivo_carga.delta(antes, despues, f"{pre}aceptados_total", tramo=t)
        tok = vivo_carga.delta(antes, despues, f"{pre}tokens_total", tramo=t)
        filas.append(f"fase {n}       {agente} {t}: {pasos:.0f} pasos, {acept:.0f} "
                     f"aceptados, {tok:.0f} tokens")
    return filas


def tam_carpeta(carpeta: pathlib.Path) -> int:
    if not carpeta.is_dir():
        return 0
    return sum(f.stat().st_size for f in carpeta.rglob("*") if f.is_file())


def puerto_libre(puerto: int) -> tuple[bool, str]:
    """(libre, detalle): se intenta escuchar en ``puerto`` por IPv6 (con IPv4
    mapeada) y por IPv4, y se suelta enseguida; no se toca a quien lo tenga."""
    import socket

    for fam, dire in ((socket.AF_INET6, "::"), (socket.AF_INET, "0.0.0.0")):
        s = socket.socket(fam, socket.SOCK_STREAM)
        try:
            if fam == socket.AF_INET6:
                s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            s.bind((dire, puerto))
            s.listen(1)
        except OSError as e:
            return False, f"ocupado en {dire} ({e.strerror})"
        finally:
            s.close()
    return True, "libre en :: y 0.0.0.0"


def comando_servir(carpeta: pathlib.Path, puerto: int) -> str:
    """El comando para servir la copia en ``puerto`` (no se ejecuta): ``npm start``
    si package.json lo tiene, si no el server.* de la raiz con node o python, si no
    un servidor estatico."""
    import shlex

    c = shlex.quote(str(carpeta))
    pkg = carpeta / "package.json"
    instalar = "npm install && " if pkg.is_file() else ""
    if pkg.is_file():
        try:
            if "start" in (json.loads(pkg.read_text()).get("scripts") or {}):
                return f"cd {c} && {instalar}PORT={puerto} npm start"
        except ValueError:
            pass
    for nombre in ("server.mjs", "server.js", "server.cjs", "tools/server.mjs",
                   "server.py", "app.py", "serve.py"):
        if (carpeta / nombre).is_file():
            exe = "python3" if nombre.endswith(".py") else "node"
            return f"cd {c} && {instalar}PORT={puerto} {exe} {nombre}"
    raiz = c if (carpeta / "index.html").is_file() else None
    for sub in ("dist", "public", "build"):
        if raiz is None and (carpeta / sub / "index.html").is_file():
            raiz = shlex.quote(str(carpeta / sub))
    return (f"python3 -m http.server {puerto} --bind :: --directory {raiz or c}"
            + ("" if raiz else "  (sin index.html ni servidor reconocible: revisar)"))


def copiar_trabajo(origen: pathlib.Path, destino: pathlib.Path) -> tuple[int, int]:
    """Copia la carpeta de trabajo de la sesion a ``destino`` (que no puede existir)
    sin ``node_modules``; devuelve (archivos, bytes)."""
    if destino.exists():
        raise SystemExit(f"{destino} ya existe: no se pisa")
    shutil.copytree(origen, destino, symlinks=True,
                    ignore=shutil.ignore_patterns("node_modules"))
    archivos = [f for f in destino.rglob("*") if f.is_file() and not f.is_symlink()]
    return len(archivos), sum(f.stat().st_size for f in archivos)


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


# Aislamiento de opencode (bwrap): todo el disco en solo lectura; el home entero
# tapado (credenciales, ~/.claude, el repositorio y la configuracion de los engines
# con sus .env no se ven ni para leer) salvo el binario y la configuracion de
# opencode (solo lectura) y la carpeta de la sesion, fuera del arbol del proyecto
# (trabajo, datos, cache y estado de opencode: lo unico que se escribe); /tmp y
# /run vacios (sin el socket de docker ni el bus del usuario: no lanza corridas del
# panel ni toca contenedores); la red abierta (el engine).
SESIONES_OPENCODE = pathlib.Path.home() / "q4_vivo_opencode"
# donde la configuracion de opencode del usuario lee la clave de sus proveedores
# (``{file:...}``); en la sesion aislada va la del engine de prueba
SECRETO_OPENCODE = ".config/opencode/.secrets/llm_saitama_key"
# en lo que se monta del home (configuracion y binario de opencode, skills de
# ~/.claude y los destinos de sus enlaces) se tapa por regla todo lo que parezca
# credencial: por nombre, las carpetas .git (su config puede traer credenciales) y
# todo archivo o carpeta sin permisos para el grupo ni los demas (600, 700). Las
# carpetas quedan vacias; los archivos, vacios ({} si son .json). No se baja a
# node_modules (paquetes).
NOMBRE_CREDENCIAL = re.compile(
    r"secret|key|\.pem$|cert|account|token|auth|credential|passw|^service\.json$|"
    r"^\.env|^\.git$|^\.netrc$|^id_(rsa|ed25519|ecdsa)", re.I)


def es_credencial(x: pathlib.Path) -> bool:
    st = x.lstat()
    if stat_mod.S_ISLNK(st.st_mode):
        return False
    return bool(NOMBRE_CREDENCIAL.search(x.name)) or not st.st_mode & 0o077


def tapar_credenciales(raices: list[pathlib.Path]) -> list[pathlib.Path]:
    """Lo que se tapa bajo ``raices`` (ver ``NOMBRE_CREDENCIAL``); de una carpeta
    tapada no se listan sus hijos."""
    out = []
    for r in raices:
        for dirpath, dirnames, filenames in os.walk(r):
            base = pathlib.Path(dirpath)
            for n in list(dirnames):
                x = base / n
                if n == "node_modules":
                    dirnames.remove(n)
                elif es_credencial(x):
                    out.append(x)
                    dirnames.remove(n)
            out += [base / n for n in filenames if es_credencial(base / n)]
    return out


def raices_montadas(home: pathlib.Path) -> list[pathlib.Path]:
    """Lo del home que se monta en solo lectura: el binario y la configuracion de
    opencode, y las skills de ~/.claude/skills (solo esa carpeta de ~/.claude) con
    los destinos de sus enlaces."""
    ro = [x for x in (home / ".opencode", home / ".config/opencode") if x.exists()]
    nodo = node_del_dueno(home)
    return ro + skills_claude(home) + ([nodo] if nodo else [])


def node_del_dueno(home: pathlib.Path) -> pathlib.Path | None:
    """La instalacion de node del dueno (el destino real de ``~/.local/bin/node``,
    p. ej. ``~/.hermes/node``): esa carpeta y nada mas de donde este. None si no hay
    o si no tiene la forma ``<instalacion>/bin/node``."""
    enlace = home / ".local/bin/node"
    if not enlace.exists():
        return None
    real = enlace.resolve()
    if real.parent.name != "bin" or not (real.parent / "npm").exists():
        return None
    return real.parent.parent


def archivos_vacios(lugar: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Un archivo vacio y uno con ``{}`` (solo lectura) en ``lugar``, fuera de la
    carpeta de la sesion, para montar encima de lo que se tapa."""
    lugar.mkdir(parents=True, exist_ok=True)
    out = []
    for nombre, texto in ((".vacio_aislado", ""), (".vacio_aislado.json", "{}")):
        x = lugar / nombre
        if not x.is_file() or x.read_text() != texto:
            x.unlink(missing_ok=True)
            x.write_text(texto)
        x.chmod(0o444)
        out.append(x)
    return out[0], out[1]


def skills_claude(home: pathlib.Path) -> list[pathlib.Path]:
    """``~/.claude/skills`` (opencode descubre ahi skills) y el destino de cada enlace
    suyo que cae fuera de ella (p. ej. img2threejs); nada mas de ~/.claude."""
    base = home / ".claude/skills"
    if not base.is_dir():
        return []
    out = [base]
    for x in sorted(base.iterdir()):
        if x.is_symlink():
            dest = x.resolve()
            if dest.exists() and base not in dest.parents:
                out.append(dest)
    return out


def secreto_sesion(destino: pathlib.Path, clave_: str) -> pathlib.Path:
    """La clave en ``destino`` con permisos 600 (creado asi, sin ventana)."""
    fd = os.open(destino, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(clave_)
    return destino


def sesion_opencode(raiz: pathlib.Path, home: pathlib.Path | None = None,
                    cache: bool = True) -> dict[str, pathlib.Path]:
    """Carpetas de una sesion aislada en ``raiz``; con ``cache``, copia de la cache
    de opencode del usuario (paquetes de los proveedores: sin red a npm)."""
    home = home or pathlib.Path.home()
    d = {n: raiz / n for n in ("trabajo", "datos", "cache", "estado")}
    for x in d.values():
        x.mkdir(parents=True, exist_ok=True)
    origen = home / ".cache/opencode"
    if cache and origen.is_dir():
        shutil.copytree(origen, d["cache"] / "opencode", symlinks=True,
                        dirs_exist_ok=True)
    return d


def comando_aislado(cmd: list[str], raiz: pathlib.Path, d: dict[str, pathlib.Path],
                    home: pathlib.Path | None = None,
                    secreto: pathlib.Path | None = None) -> list[str]:
    """``cmd`` dentro de bwrap, en ``d["trabajo"]``, escribiendo solo en ``raiz``.
    ``secreto``: archivo (fuera de ``raiz``) que se monta en solo lectura en
    ``SECRETO_OPENCODE`` en lugar del secreto de opencode del usuario."""
    home = home or pathlib.Path.home()
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise SystemExit("sin bwrap: opencode no se lanza sin aislar")
    ro = raices_montadas(home)
    out = [bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
           "--tmpfs", "/tmp", "--tmpfs", "/run", "--tmpfs", str(home)]
    # el DNS del sistema (/etc/resolv.conf apunta a /run/systemd/resolve): el
    # engine se alcanza por su nombre publico
    resolve = pathlib.Path("/run/systemd/resolve")
    if resolve.is_dir():
        out += ["--ro-bind", str(resolve), str(resolve)]
    for x in ro:
        out += ["--ro-bind", str(x), str(x)]
    # lo que parece credencial, tapado (carpetas vacias, archivos vacios)
    vacio, vacio_json = archivos_vacios(raiz.parent)
    vacias = []
    for x in tapar_credenciales(ro):
        if x.is_dir():
            out += ["--tmpfs", str(x)]
            vacias.append(x)
        else:
            out += ["--ro-bind", str(vacio_json if x.suffix == ".json" else vacio),
                    str(x)]
    if secreto is not None:
        out += ["--ro-bind", str(secreto), str(home / SECRETO_OPENCODE)]
    for x in vacias:
        out += ["--remount-ro", str(x)]
    out += ["--bind", str(raiz), str(raiz), "--remount-ro", str(home),
            "--unshare-pid", "--die-with-parent", "--chdir", str(d["trabajo"]),
            "--setenv", "HOME", str(home),
            "--setenv", "XDG_DATA_HOME", str(d["datos"]),
            "--setenv", "XDG_CACHE_HOME", str(d["cache"]),
            "--setenv", "XDG_STATE_HOME", str(d["estado"]),
            # el home queda de solo lectura: las caches de npm y pip en la sesion
            "--setenv", "npm_config_cache", str(d["cache"] / "npm"),
            "--setenv", "PIP_CACHE_DIR", str(d["cache"] / "pip"),
            "--setenv", "TMPDIR", "/tmp"]
    # el node del dueno (montado en solo lectura con lo demas) primero en el PATH
    nodo = node_del_dueno(home)
    if nodo is not None:
        out += ["--setenv", "PATH",
                f"{nodo / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}"]
    return out + ["--"] + list(cmd)


def fila_lista(antes: dict | None, despues: dict | None) -> str:
    """Fila ``lista`` de una sesion: con la lista del grupo vivo de ``/vivo/estado``
    (``memoria.lista``) al empezar y al final, los pedidos cerrados en la sesion, sus
    palabras (media por pedido) y cuantos cerraron con la lista llena; los pedidos
    que siguen abiertos y la distribucion de palabras por pedido de los ultimos que
    guarda el engine (``lista.pedidos``, solo los de 32 tokens o mas). ok si se
    cerro algun pedido con palabras."""
    if not isinstance(despues, dict) or not isinstance(despues.get("vivo"), dict):
        return "lista        MAL /vivo/estado no trae memoria.lista (memoria apagada?)"
    campos = despues.get("campos") or ["pedidos", "palabras", "llenas", "caidas",
                                       "sembradas"]

    def de(lst, clave, cual):
        g = (lst or {}).get("vivo") or {}
        return dict(zip(campos, g.get(cual) or ())).get(clave, 0)

    d = {c: de(despues, c, "cerrados") - de(antes, c, "cerrados")
         for c in ("pedidos", "palabras", "llenas", "caidas")}
    ab = {c: de(despues, c, "abiertos") for c in ("pedidos", "palabras", "llenas")}
    vals = sorted(float(x["palabras"]) for x in (despues.get("pedidos") or {}).values()
                  if isinstance(x, dict) and x.get("grupo") in ("vivo", 0)
                  and x.get("palabras") is not None
                  and float(x["palabras"]) + float(x.get("caidas") or 0) >= 32)
    dist = (f"{len(vals)} pedidos: p50 {vals[len(vals) // 2]:.0f}, p90 "
            f"{vals[min(len(vals) - 1, int(0.9 * len(vals)))]:.0f}, max {vals[-1]:.0f}"
            if vals else "ninguno")
    ok = d["pedidos"] > 0 and d["palabras"] > 0
    media = d["palabras"] / d["pedidos"] if d["pedidos"] else 0.0
    return (f"lista        {'ok ' if ok else 'MAL'} grupo vivo en la sesion: "
            f"{d['pedidos']} pedidos cerrados, {d['palabras']} palabras al cerrar "
            f"(media {media:.0f} por pedido), {d['llenas']} con la lista llena, "
            f"{d['caidas']} desalojadas; abiertos ahora {ab['pedidos']} con "
            f"{ab['palabras']} palabras ({ab['llenas']} llenas); palabras por pedido "
            f"de los ultimos del engine (32 tokens o mas): {dist}")


def opencode(a: argparse.Namespace, p: Panel) -> None:
    """Sesion real de agente: ``opencode run`` con ``--agente`` (por defecto
    build_high, el de la config de opencode del usuario) en una carpeta vacia nueva,
    hasta que termina solo o, como tope, ``--minutos`` y cortado; la captura en
    ``--captura`` mientras dura. opencode corre aislado (``comando_aislado``) en
    ``SESIONES_OPENCODE/<sello>``. El pedido: ``--pedido``, ``--pedido-archivo`` o el
    RPG. ``--copiar-a``: al final, la carpeta de trabajo (sin ``node_modules``) ahi."""
    pedido = texto_pedido(a)
    destino = pathlib.Path(a.copiar_a) if a.copiar_a else None
    if destino is not None and destino.exists():
        raise SystemExit(f"--copiar-a {destino}: ya existe, no se pisa")
    if a.puerto:
        libre, detalle = puerto_libre(a.puerto)
        p.anotar(f"puerto       {'ok ' if libre else 'MAL'} {a.puerto} {detalle}"
                 + ("" if libre else ": no se lanza y no se toca a quien lo tiene"))
        if not libre:
            raise SystemExit(f"puerto {a.puerto} ocupado")
    k = exigir_arriba(p)
    libres = shutil.disk_usage(candado_gpu.datos()).free / 1e9
    p.anotar(f"disco        {libres:.0f} GB libres antes de lanzar (con menos de "
             f"{a.disco_minimo_gb:.0f} GB durante la sesion se apaga la captura)")
    if a.captura and libres < a.disco_minimo_gb:
        raise SystemExit(f"disco: {libres:.0f} GB libres, menos de "
                         f"{a.disco_minimo_gb:.0f}")
    sello = time.strftime("%Y%m%d-%H%M%S")
    base = candado_gpu.datos() / "t/borrador_vivo/opencode" / sello
    base.mkdir(parents=True)
    raiz = SESIONES_OPENCODE / sello
    dirs = sesion_opencode(raiz)
    juego = dirs["trabajo"]
    errores = base / "stderr.log"
    r = subprocess.run(comando_aislado(
        ["sh", "-c", "command -v node; node --version; npm --version"], raiz, dirs),
        capture_output=True, text=True, timeout=120)
    partes = r.stdout.split()
    m = re.match(r"v(\d+)\.", partes[1]) if len(partes) >= 3 else None
    ok_node = r.returncode == 0 and m is not None and int(m.group(1)) >= 20
    p.anotar(f"node         {'ok ' if ok_node else 'MAL'} adentro "
             f"{' '.join(partes) or r.stderr.strip()[-200:]} (ruta, node, npm; hace "
             f"falta node 20 o mas)")
    if not ok_node:
        raise SystemExit("node de adentro: MAL, no se lanza")
    p.anotar(f"carpeta      {juego} (vacia, fuera del arbol del proyecto; opencode "
             f"aislado con bwrap: escribe solo en {raiz}; eventos en {base})")
    # tau y multiplicador de min_p del grupo vivo por tramo antes de la sesion (el
    # control queda en 1); al final, neutro
    beta = bool(a.beta or a.decaimiento or a.forma or a.vida
                or a.siembra is not None or a.lista)
    tocar = bool(a.tau or a.minp or beta)
    alternar = int(a.alternar_minutos or 0)
    if alternar and not tocar:
        raise SystemExit("--alternar-minutos va con --tau, --minp o --beta")
    control_antes = None
    if a.control is not None:
        control_antes = http("/vivo/estado", k).get("control_por_ciento_api")
        r = http("/vivo/control", k, {"por_ciento": a.control,
                                      "motivo": "vivo_engine opencode --control"})
        p.anotar(f"control      {r.get('antes')} -> {r.get('despues')} (por ciento de "
                 f"pedidos al grupo de control mientras dura la sesion; al final "
                 f"vuelve a {control_antes})")
    if a.respetar_capa:
        p.anotar("capa         al empezar (--respetar-capa: la sesion no manda "
                 "neutro ni toca alfa ni ranuras): " + texto_capa(http("/vivo/estado",
                                                                     k)))
    poner_ordenes(p, k, a)
    est = http("/vivo/estado", k)
    de_lista = "--lista" if getattr(a, "lista", None) else "sin --lista"
    p.anotar(f"memoria      al empezar ({de_lista}): /vivo/estado n "
             f"{json.dumps(est.get('n_tramo'))} beta "
             f"{json.dumps(est.get('beta_tramo'))} beta_pares "
             f"{json.dumps(est.get('beta_pares_tramo'))} siembra "
             f"{json.dumps(est.get('siembra_tramo'))} (dato)")
    lista0 = (est.get("memoria") or {}).get("lista")
    if tocar:
        est = http("/vivo/estado", k)
        p.anotar(f"tau          pedida {a.tau}; /vivo/estado tau_tramo "
                 f"{json.dumps(est.get('tau_tramo'), ensure_ascii=False)}")
        p.anotar(f"minp         pedido {a.minp}; /vivo/estado minp_tramo "
                 f"{json.dumps(est.get('minp_tramo'), ensure_ascii=False)}")
        if beta:
            p.anotar(f"beta         pedido {a.beta} decaimiento {a.decaimiento}; "
                     f"/vivo/estado beta {json.dumps(est.get('beta_tramo'))} "
                     f"decaimiento {json.dumps(est.get('decaimiento_tramo'))}")
    antes = ini = vivo_carga.metricas(URL)
    # bloques alternados: con la orden puesta y en neutro, sumados por condicion
    acum: dict[str, dict] = {"con": {}, "neutro": {}}
    cond, bloque0 = "con", ini
    if a.captura:
        captura(p, k, "iniciar", a.captura)
    # la clave del engine de prueba (la del .env de su compose) en un archivo de la
    # sesion fuera de lo que ve el sandbox, montado donde opencode lee su secreto;
    # se borra al cerrar
    secreto = secreto_sesion(base / ".clave_sesion", k)
    p.anotar(f"pedido       {len(pedido)} caracteres, sha256 "
             f"{hashlib.sha256(pedido.encode()).hexdigest()[:12]}: "
             f"{pedido[:100]}{'...' if len(pedido) > 100 else ''}")
    home = pathlib.Path.home()
    tap = tapar_credenciales(raices_montadas(home))
    p.anotar(f"tapados      {len(tap)} rutas que parecen credencial (por nombre o "
             f"permisos 600/700), vacias en el aislamiento: "
             + ", ".join(str(x.relative_to(home)) if home in x.parents else str(x)
                         for x in tap))
    p.anotar("secreto      clave del engine de prueba montada en la ruta del secreto "
             "de opencode (solo lectura, archivo 600 de la sesion)")
    fases = fases_opencode(a, pedido)
    tope = int(5 if a.minutos is None else a.minutos)
    carpeta0 = pathlib.Path(http("/vivo/estado", k).get("carpeta", ""))
    bytes0 = tam_carpeta(carpeta0)
    lugar_disco = carpeta0 if carpeta0.is_dir() else candado_gpu.datos()
    captura_viva = bool(a.captura)
    t0 = time.time()
    minuto, sesion, proc = 0, None, None
    cortada = False
    filas_fase: list[str] = []
    try:
        for i, (agente, mensaje) in enumerate(fases):
            if minuto >= tope:
                p.anotar(f"fase {i + 1}       {agente}: no se lanza (tope de {tope} "
                         f"min alcanzado)")
                break
            eventos = eventos_fase(base, fases, i)
            seguir = []
            if i > 0:
                sesion = sesion or sesion_de_eventos(eventos_fase(base, fases, 0))
                seguir = ["--session", sesion] if sesion else ["--continue"]
            cmd = comando_aislado(
                [str(OPENCODE), "run", "--standalone", *seguir, "--agent", agente,
                 "--format", "json", mensaje], raiz, dirs, secreto=secreto)
            m_fase, t_fase = vivo_carga.metricas(URL), time.time()
            with eventos.open("wb") as fo, errores.open("ab") as fe:
                proc = subprocess.Popen(cmd, cwd=juego, stdin=subprocess.DEVNULL,
                                        stdout=fo, stderr=fe, start_new_session=True)
                p.anotar(f"fase {i + 1}       {agente} lanzado pid {proc.pid} "
                         f"({' '.join(seguir) or 'sesion nueva'}; mensaje "
                         f"{mensaje[:60]!r}); tope total {tope} min")
                while minuto < tope:
                    minuto += 1
                    p.etapa(f"opencode {agente} minuto {minuto}", 90)
                    fin_min = t0 + 60 * minuto
                    while time.time() < fin_min and proc.poll() is None:
                        time.sleep(2)
                    ahora = vivo_carga.metricas(URL)
                    seg = time.time() - (t0 + 60 * (minuto - 1))
                    ev = eventos_opencode(eventos)
                    p.anotar(f"minuto {minuto}     {agente}: "
                             + vivo_carga.texto_tramo(antes, ahora, seg)
                             + f"; eventos de opencode de la fase {ev}")
                    antes = ahora
                    if captura_viva:
                        libres = shutil.disk_usage(lugar_disco).free / 1e9
                        if libres < a.disco_minimo_gb:
                            captura(p, k, "parar")
                            captura_viva = False
                            p.anotar(f"disco        minuto {minuto}: {libres:.0f} GB "
                                     f"libres, menos de {a.disco_minimo_gb:.0f}: "
                                     f"captura apagada (la sesion sigue)")
                    termino = proc.poll() is not None
                    ultimo = minuto == tope or (termino and i == len(fases) - 1)
                    if alternar and (minuto % alternar == 0 or ultimo):
                        sumar_cuentas(acum[cond], cuentas_tramo(bloque0, ahora))
                        bloque0 = ahora
                        if not ultimo:
                            cond = "neutro" if cond == "con" else "con"
                            if cond == "con":
                                poner_ordenes(p, k, a)
                            else:
                                volver_neutro(p, k, a, "vivo_engine opencode")
                            p.anotar(f"alternar     minuto {minuto}: pasa a {cond}")
                    if a.respetar_capa or beta:
                        bloque = cond if alternar else "con"
                        p.anotar(f"capa         minuto {minuto} ({bloque}): "
                                 + texto_capa(http("/vivo/estado", k)))
                    if termino:
                        p.anotar(f"fase {i + 1}       {agente} termino solo a los "
                                 f"{mmss(time.time() - t0)} (salida "
                                 f"{proc.returncode})")
                        break
                p.anotar(f"fase {i + 1}       {agente} {cortar_grupo(proc)} a los "
                         f"{mmss(time.time() - t0)}")
                if i == 0:
                    sesion = sesion_de_eventos(eventos)
                filas_fase += texto_fase(i + 1, agente, m_fase,
                                         vivo_carga.metricas(URL),
                                         time.time() - t_fase)
                if proc.returncode not in (0, None) and i < len(fases) - 1:
                    p.anotar(f"fase {i + 1}       MAL salio con {proc.returncode}: "
                             f"la fase siguiente no se lanza")
                    break
                if i == 0 and len(fases) > 1:
                    chars = texto_de_eventos(eventos)
                    docs = planes_en(juego)
                    ok_plan = (chars >= PLAN_MINIMO or bool(docs)) and bool(sesion)
                    p.anotar(f"fase 1       {'ok ' if ok_plan else 'MAL'} {agente} "
                             f"dejo {chars} caracteres de texto en sus respuestas y "
                             f"{len(docs)} archivos de texto de {PLAN_MINIMO}+ "
                             f"caracteres en trabajo {[x.name for x in docs][:5]} "
                             f"(minimo {PLAN_MINIMO} en uno de los dos), sesion "
                             f"{sesion or 'sin id'}"
                             + ("" if ok_plan else ": la fase 2 no se lanza"))
                    if not ok_plan:
                        break
    except KeyboardInterrupt:
        # `vivo_engine cortar` manda SIGINT: es un corte ordenado, no una falla
        cortada = True
        p.anotar(f"corte        cortada por orden (`vivo_engine cortar`) a los "
                 f"{mmss(time.time() - t0)}")
    finally:
        p.etapa("corte y cierre", 120)
        if proc is not None:
            p.anotar(f"opencode     {cortar_grupo(proc)} a los "
                     f"{mmss(time.time() - t0)}")
        secreto.unlink(missing_ok=True)
        p.anotar(f"secreto      archivo de la sesion "
                 f"{'NO borrado' if secreto.exists() else 'borrado'}")
        vivos = procesos_en(raiz)
        p.anotar(f"procesos     {'MAL' if vivos else 'ok '} {len(vivos)} procesos con "
                 f"su carpeta de trabajo en la sesion {vivos[:10]}")
        if captura_viva:
            time.sleep(3)
            captura(p, k, "parar")
        if a.respetar_capa:
            p.anotar("capa         al cerrar, sin tocar (--respetar-capa: ni neutro, ni "
                     "tau, ni minp, ni alfa, ni ranuras): "
                     + texto_capa(http("/vivo/estado", k)))
        elif tocar:
            orden(p, k, "neutro", {}, "vivo_engine opencode")
        if control_antes is not None:
            http("/vivo/control", k, {"por_ciento": control_antes,
                                      "motivo": "vivo_engine opencode (vuelve)"})
            p.anotar(f"control      vuelve a {control_antes} %")
        if destino is not None and cortada and destino.is_dir() and not any(
                destino.iterdir()):
            p.anotar(f"copia        no se hace: corte por orden sin copia "
                     f"(`cortar --sin-copia`)")
        elif destino is not None:
            try:
                n, b = copiar_trabajo(juego, destino)
                p.anotar(f"copia        ok {juego} -> {destino}: {n} archivos, "
                         f"{b / 1e6:.1f} MB (sin node_modules)")
                if a.puerto:
                    p.anotar(f"servir       (no se ejecuta) "
                             f"{comando_servir(destino, a.puerto)}")
            except (SystemExit, OSError) as e:
                p.anotar(f"copia        MAL {juego} -> {destino}: {e}")
    time.sleep(5)
    fin = vivo_carga.metricas(URL)
    total = time.time() - t0
    for x in filas_fase:
        p.anotar(x)
    if alternar:
        for x in texto_alternado(acum):
            p.anotar(f"alternado    {x}")
    p.anotar("total        " + vivo_carga.texto_tramo(ini, fin, total))
    p.anotar("posiciones   " + vivo_carga.texto_posiciones(ini, fin))
    for t in vivo_carga.TRAMOS:
        for g in ("vivo", "control"):
            p.anotar(f"posiciones   {t} {g}: "
                     + vivo_carga.texto_posiciones(ini, fin, tramo=t, grupo=g))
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
    p.anotar(fila_lista(lista0, (est.get("memoria") or {}).get("lista")))
    carpeta = pathlib.Path(est.get("carpeta", ""))
    if carpeta.is_dir():
        tam = tam_carpeta(carpeta)
        nuevo = tam - bytes0 if carpeta == carpeta0 else tam
        p.anotar(f"corrida      {carpeta}: {tam / 1e6:.1f} MB en disco, "
                 f"{nuevo / 1e6:.1f} MB de esta sesion ({nuevo / 1e9 / (total / 3600):.1f}"
                 f" GB por hora); libres {shutil.disk_usage(carpeta).free / 1e9:.0f} GB")
    archivos = sorted(f for f in juego.rglob("*") if f.is_file()
                      and not {"__pycache__", "node_modules", ".venv"} & set(f.parts))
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
    texto = "".join(f"--- {e.name} ---\n" + e.read_text(errors="replace")
                    for e in (eventos_fase(base, fases, i) for i in range(len(fases)))
                    if e.is_file())
    adj = guardar_adjunto(texto + "\n--- stderr ---\n"
                          + errores.read_text(errors="replace"), "vivo_engine_opencode")
    p.anotar(f"adjunto      {adj} (eventos de opencode y stderr)")


DASHBOARD = "spark-dashboard"


def _estado_http(ruta: str, k: str) -> int:
    import urllib.error

    req = urllib.request.Request(URL + ruta,
                                 headers={"Authorization": f"Bearer {k}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def _lineas_401(contenedor: str, desde: str) -> tuple[int, list[str]]:
    """(lineas, lineas con 401 o unauthorized) del registro de ``contenedor`` desde
    ``desde``; quien llama no las imprime."""
    r = subprocess.run(["docker", "logs", "--since", desde, contenedor],
                       capture_output=True, text=True, timeout=120)
    lineas = (r.stdout + r.stderr).splitlines()
    malas = [x for x in lineas if re.search(r"\b401\b|unauthori", x, re.I)]
    return len(lineas), malas


_ACCESO_401 = re.compile(
    r'(\d+\.\d+\.\d+\.\d+):\d+ - "(\w+) ([^ ?"]+)[^"]*" 401\b')


def origenes_401(lineas: list[str]) -> collections.Counter:
    """{(ip, metodo ruta): n} de las lineas de acceso de uvicorn con 401
    (``IP:PUERTO - "METODO RUTA HTTP/x" 401``), la ruta sin la consulta; las que no
    tienen esa forma van como ("?", "?")."""
    c: collections.Counter = collections.Counter()
    for x in lineas:
        m = _ACCESO_401.search(x)
        c[(m.group(1), f"{m.group(2)} {m.group(3)}") if m else ("?", "?")] += 1
    return c


DASHBOARD_ENV = pathlib.Path("/home/usuario/Proyectos/spark-dashboard/deploy/docker/.env")
DASHBOARD_VAR = "SPARK_DASHBOARD_PROVIDER_API_KEY"
PRODUCCION_ENV = pathlib.Path(
    "/home/usuario/Proyectos/ai/conf/engines/qwen4-35b-idiotsavant/.env")


def valor_env(texto: str, var: str) -> str | None:
    """El valor de ``var`` en el texto de un .env (sin comillas); None si no esta."""
    for linea in texto.splitlines():
        m = re.match(rf"\s*{re.escape(var)}=(.*)", linea)
        if m:
            return m.group(1).strip().strip('"').strip("'")
    return None


def ips_contenedor(contenedor: str) -> set[str]:
    """Las IPs de ``contenedor`` en sus redes (solo ese campo del inspect)."""
    r = subprocess.run(["docker", "inspect", "-f",
                        "{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}",
                        contenedor], capture_output=True, text=True, timeout=60)
    return set(r.stdout.split())


def separar_401(org: collections.Counter, ips_dash: set[str]
                ) -> tuple[collections.Counter, collections.Counter]:
    """(los 401 que vienen del dashboard, los ajenos de verdad) por (ip, ruta)."""
    dash = collections.Counter({x: v for x, v in org.items() if x[0] in ips_dash})
    return dash, org - dash


def comparar_claves(engine: str | None, dash_archivo: str | None,
                    dash_vivo: str | None, prod: str | None) -> dict[str, bool]:
    """Solo igualdades entre claves (ninguna se devuelve)."""
    return {"dashboard_archivo": bool(engine) and dash_archivo == engine,
            "dashboard_vivo": bool(engine) and dash_vivo == engine,
            "distinta_produccion": bool(engine) and engine != prod}


def clave_dashboard_vivo() -> str | None:
    """La clave que tiene el contenedor del dashboard en su entorno; no se imprime."""
    r = subprocess.run(["docker", "inspect", "-f",
                        "{{range .Config.Env}}{{println .}}{{end}}", DASHBOARD],
                       capture_output=True, text=True, timeout=60)
    return valor_env(r.stdout, DASHBOARD_VAR)


def esperar_sano(contenedor: str, tope: float = 180.0) -> str:
    """Espera a que ``contenedor`` este ``healthy`` (tope en s); devuelve su estado."""
    t0 = time.time()
    while True:
        salud = subprocess.run(["docker", "inspect", "-f",
                                "{{.State.Health.Status}}", contenedor],
                               capture_output=True, text=True,
                               timeout=60).stdout.strip()
        if salud == "healthy" or time.time() - t0 > tope:
            return salud
        time.sleep(5)


def modo_clave(a: argparse.Namespace, p: Panel) -> None:
    """La clave del engine de prueba: un pedido con la del .env del compose da 200 y
    uno con otra cualquiera 401; la clave distinta de la de produccion; la del
    dashboard (su .env y su contenedor) igual a la del engine; el dashboard sano y
    sin 401 en el registro del engine (por la IP de su contenedor; el dashboard no
    registra sus 401); los 401 ajenos desde ``--desde``. Ninguna clave se imprime:
    solo igualdades."""
    import secrets

    k = exigir_arriba(p)
    otra = secrets.token_hex(32)
    bien, mal = _estado_http("/v1/models", k), _estado_http("/v1/models", otra)
    ok = bien == 200 and mal == 401
    p.anotar(f"clave        {'ok ' if ok else 'MAL'} con la clave del compose "
             f"{bien}; con otra al azar {mal} (van 200 y 401)")
    t0 = time.time()
    p.etapa("dashboard sano", 200)
    salud = esperar_sano(DASHBOARD)
    iguales = comparar_claves(
        k, valor_env(DASHBOARD_ENV.read_text(), DASHBOARD_VAR), clave_dashboard_vivo(),
        valor_env(PRODUCCION_ENV.read_text(), "VLLM_API_KEY"))
    ok_p = iguales["distinta_produccion"]
    p.anotar(f"propia       {'ok ' if ok_p else 'MAL'} la del engine "
             f"{'distinta de' if ok_p else 'IGUAL a'} la de produccion (`ai up` la "
             f"reescribe desde ENGINE_ENV_SOURCE del .conf del engine)")
    ok_k = iguales["dashboard_archivo"] and iguales["dashboard_vivo"]
    p.anotar(f"igualdad     {'ok ' if ok_k else 'MAL'} dashboard = engine: en su .env "
             f"{iguales['dashboard_archivo']}, en su contenedor "
             f"{iguales['dashboard_vivo']}")
    ips_dash = ips_contenedor(DASHBOARD)
    n, malas = _lineas_401(CONTENEDOR, a.desde)
    org = origenes_401(malas)
    # el 401 de esta comprobacion (GET /v1/models con la clave al azar)
    propia = next((x for x in org if x[1] == "GET /v1/models"
                   and x[0] not in ips_dash), None)
    if propia is not None:
        org[propia] -= 1
        org = +org
    antes_dash, ajenos = separar_401(org, ips_dash)
    # los del dashboard, desde que arranco su contenedor actual (los de antes son
    # del contenedor anterior, con otra clave)
    inicio = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}}",
                             DASHBOARD], capture_output=True, text=True,
                            timeout=60).stdout.strip()
    del_dash = (separar_401(origenes_401(_lineas_401(CONTENEDOR, inicio)[1]),
                            ips_dash)[0] if inicio else antes_dash)
    ok_d = salud == "healthy" and bool(ips_dash) and bool(inicio) and not del_dash
    p.anotar(f"dashboard    {'ok ' if ok_d else 'MAL'} {salud} (espero "
             f"{mmss(time.time() - t0)}); {sum(del_dash.values())} pedidos suyos "
             f"con 401 en el registro del engine desde que arranco su contenedor "
             f"({inicio[:19] or '?'}; su IP {' '.join(sorted(ips_dash)) or '?'}); "
             f"desde {a.desde}, contando el contenedor anterior: "
             f"{sum(antes_dash.values())}")
    for (ip, ruta), v in del_dash.most_common(5):
        p.anotar(f"dashboard    {v} de {ip} a {ruta}")
    p.anotar(f"ajenos       {sum(ajenos.values())} pedidos con 401 de otros clientes "
             f"desde {a.desde} (de {n} lineas; sin el de esta comprobacion ni los "
             f"del dashboard), {len({ip for ip, _ in ajenos})} origenes distintos")
    for (ip, ruta), v in ajenos.most_common(10):
        p.anotar(f"ajenos       {v} de {ip} a {ruta}")
    if not (ok and ok_p and ok_k and ok_d):
        raise SystemExit("clave: MAL")


def sesiones_opencode_vivas() -> list[int]:
    """Procesos ``vivo_engine.py opencode`` en marcha (no este)."""
    out = []
    for d in pathlib.Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            args = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        nombres = [pathlib.Path(x.decode(errors="replace")).name for x in args]
        if "vivo_engine.py" in nombres and "opencode" in nombres:
            out.append(int(d.name))
    return out


def modo_tau(a: argparse.Namespace, p: Panel) -> None:
    """Fija la tau del borrador del grupo vivo (``--tau TRAMO=v0,...,vP-1``,
    repetible; ``TRAMO`` = ``todos`` para los tres) con ``POST /vivo/temperatura`` y
    la deja puesta (no manda neutro: vuelve con ``neutro`` o con otra orden). Fila
    con la ``tau_tramo`` que quedo en ``/vivo/estado``: MAL si no es la pedida (el
    servidor recorta a [0,1; 2,0]). No manda pedidos."""
    k = exigir_arriba(p)
    if not a.tau:
        raise SystemExit("tau: va con --tau TRAMO=v0,...,vP-1 (TRAMO o todos)")
    nombres = opciones_vivo().TRAMOS
    pedida: dict[int, list[float]] = {}
    for tramo, valores in taus(a.tau):
        for t in (range(len(nombres)) if tramo == "todos"
                  else [nombres.index(tramo)]):
            pedida[t] = valores
    for t, valores in sorted(pedida.items()):
        orden(p, k, "temperatura", {"tramo": nombres[t], "valores": valores},
              "vivo_engine tau")
    tabla = http("/vivo/estado", k).get("tau_tramo") or []
    ok = all(t < len(tabla) and len(tabla[t]) == len(v)
             and all(abs(float(x) - y) < 1e-6 for x, y in zip(tabla[t], v))
             for t, v in pedida.items())
    p.anotar(f"tau          {'ok ' if ok else 'MAL'} grupo vivo, pedida "
             + "; ".join(f"{nombres[t]} {v}" for t, v in sorted(pedida.items()))
             + f"; /vivo/estado tau_tramo {json.dumps(tabla)} (queda puesta; el "
               f"control sigue en 1)")
    if not ok:
        raise SystemExit("tau: lo que quedo en /vivo/estado no es lo pedido")


def modo_cortar(a: argparse.Namespace, p: Panel) -> None:
    """Corta la sesion ``opencode`` en marcha como un Ctrl-C (SIGINT): su cierre
    normal corre (corte del grupo de opencode, borrado del secreto, parar la
    captura, neutro). ``--sin-copia``: la copia final no se hace (la carpeta de
    ``--copiar-a`` se crea vacia antes, la copia la encuentra y no pisa, y despues
    se borra si sigue vacia)."""
    import signal

    pids = sesiones_opencode_vivas()
    p.anotar(f"cortar       sesiones opencode en marcha: {pids}")
    if len(pids) != 1:
        raise SystemExit(f"cortar: hay {len(pids)} sesiones, se corta solo con una")
    destino = pathlib.Path(a.copiar_a) if a.copiar_a else None
    creada = False
    if a.sin_copia:
        if destino is None:
            raise SystemExit("--sin-copia va con --copiar-a (la de la sesion)")
        if not destino.exists():
            destino.mkdir(parents=True)
            creada = True
    t0 = time.time()
    os.kill(pids[0], signal.SIGINT)
    p.etapa("esperando el cierre de la sesion", 300)
    while time.time() - t0 < 300 and pids[0] in sesiones_opencode_vivas():
        time.sleep(2)
    sigue = pids[0] in sesiones_opencode_vivas()
    p.anotar(f"cortar       {'MAL sigue viva' if sigue else 'ok cerrada'} a los "
             f"{mmss(time.time() - t0)} del SIGINT")
    if creada:
        if destino.is_dir() and not any(destino.iterdir()):
            destino.rmdir()
            p.anotar(f"copia        no se hizo; {destino} borrada (estaba vacia)")
        else:
            p.anotar(f"copia        MAL {destino} no quedo vacia: no se borra")
    if sigue:
        raise SystemExit("cortar: MAL")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", choices=("subir", "seguir", "bajar", "comprobar", "carga",
                                     "opencode", "actuadores", "guardia", "clave",
                                     "cortar", "memoria", "tau", "empujon",
                                     "cabeza"))
    ap.add_argument("--cabeza", action="store_true",
                    help="subir: con la capa int8 de la cabeza del borrador "
                         "(Q4_VIVO_CABEZA=1, VLLM_Q4_VIVO_CABEZA; el compose la trae "
                         "en 0); sin --corrector, la correctora va instalada en su "
                         "ranura 0 solo para la captura")
    ap.add_argument("--tabla", action="store_true",
                    help="subir: con la tabla R2 en el lugar de g de la correctora "
                         "(Q4_VIVO_TABLA=1, VLLM_Q4_VIVO_TABLA; el compose la trae en "
                         "0); sin --corrector, la correctora va en su ranura 0 (pide "
                         "--memoria)")
    ap.add_argument("--archivo", default="",
                    help="cabeza: pesos enteros de la capa int8 (cabeza_i8_entrenar)")
    ap.add_argument("--usar", action="store_true",
                    help="cabeza --archivo: ponerlos en servicio al cargarlos")
    ap.add_argument("--ranura", type=int, choices=(0, 1, 2),
                    help="cabeza: poner en servicio esta ranura (0: la cabeza de "
                         "siempre)")
    ap.add_argument("--tamanos", default="64,128,256",
                    help="memoria --fase tamanos: lugares en uso de la lista a medir "
                         "(orden n en caliente, hasta el tope del arranque); cada "
                         "uno un entero o p/r/h por tramo, p. ej. 512,512/512/128")
    ap.add_argument("--sin-extra", action="store_true",
                    help="memoria --fase extra: sin la pasada de los casos extra "
                         "(solo neutro antes/despues y --por-tramo)")
    ap.add_argument("--por-tramo", type=int, default=0, metavar="N",
                    help="memoria --fase extra: ademas los casos largos de 3 mil con "
                         "listas por tramo de N lugares y un id de control, "
                         "capturados")
    ap.add_argument("--extra", action="store_true",
                    help="memoria --fase tamanos: los casos extra largos (pensar y "
                         "escribir codigo, 6 a 16 mil tokens de salida, muestreo del "
                         "agente build de opencode); el tamano 0 es beta 0")
    ap.add_argument("--ruido", action="store_true",
                    help="memoria --fase tamanos: en lugar de los tamanos, beta 0 y "
                         "la lista compartida con n = N con otra serie de semillas")
    ap.add_argument("--listas", choices=("compartida", "por_tramo"),
                    default="compartida",
                    help="memoria --fase tamanos y opencode --lista: una lista "
                         "compartida o una por tramo (cada una con el cupo n)")
    ap.add_argument("--cruce", type=float, default=0.0,
                    help="con --listas por_tramo: factor de beta (0 a 1) para las "
                         "palabras de los otros tramos")
    ap.add_argument("--lista", type=int,
                    help="opencode: la memoria corta prendida de una vez en el grupo "
                         "vivo: n lugares, beta plana de --beta-lista, siembra 0 (al "
                         "final, neutro); subir (con la API sana) y empujon: lo mismo "
                         "con --beta-pares, y queda puesto (sin la opcion: nada)")
    ap.add_argument("--beta-lista", default="0,0,0", metavar="P,R,H",
                    help="opencode --lista y memoria --fase tasas: beta plana por "
                         "tramo (por defecto 0,0,0: sin empujon; 1,1,2 repite las "
                         "fases viejas)")
    ap.add_argument("--cero", action="store_true",
                    help="memoria --fase tasas: al final, la orden cero del tablero "
                         "(POST /vivo/corrector {\"accion\": \"cero\"}) con su fila")
    ap.add_argument("--sin-captura", action="store_true",
                    help="memoria --fase tasas: la captura de la capa apagada "
                         "durante la medicion (orden medir) y prendida al final")
    ap.add_argument("--fase", choices=("hoy", "con", "comparar", "beta", "siembra",
                                       "tamanos", "extra", "brazos", "alternar",
                                       "calibrar", "tasas", "cambios", "neutro", "costo"),
                    default="con",
                    help="memoria: con (engine con --memoria; primero), hoy (engine "
                         "sin la memoria, la referencia y la comparacion), comparar "
                         "(los dos archivos, sin engine), beta (engine con --memoria "
                         "N: primeros pedidos en frio en neutro dos veces y una "
                         "pasada con beta del grupo vivo contra el neutro y los otros "
                         "N) o siembra (conversacion de agente de 8 vueltas cortas, "
                         "grupo vivo: beta 0, beta plana, beta plana con --siembra)")
    ap.add_argument("--siembra", type=int,
                    help="opencode y memoria: palabras distintas del final del prompt "
                         "con las que arranca la lista de cada pedido nuevo del grupo "
                         "vivo, en los tres tramos (0 sin siembra; al final, 0)")
    ap.add_argument("--beta-valor", type=float, default=2.0,
                    help="memoria: beta en todos los tramos y posiciones del grupo "
                         "vivo para la carga corta")
    ap.add_argument("--largos", action="store_true",
                    help="carga: los casos largos (contexto de agente >= 5 mil "
                         "tokens, salida >= 2 mil) en lugar de los cortos")
    ap.add_argument("--lista-vida", type=float,
                    help="memoria --fase con: segunda pasada con los mismos beta, "
                         "forma lista y esta vida (tokens) en los tres tramos")
    ap.add_argument("--sin-copia", action="store_true",
                    help="cortar: sin la copia final de la sesion (con --copiar-a)")
    ap.add_argument("--casos", choices=("largos", "cortos"), default="largos",
                    help="memoria --fase neutro: cortos (los cuatro del 15-12, la "
                         "prueba de mismos bits) o largos (no repiten: solo dato)")
    ap.add_argument("--pedidos", type=int, default=2,
                    help="actuadores: ids por grupo (cada uno corre cada caso)")
    ap.add_argument("--agente", default="build_high",
                    help="opencode: agente de la config de opencode del usuario")
    ap.add_argument("--pedido", default="",
                    help="opencode: el pedido (por defecto el RPG de consola)")
    ap.add_argument("--pedido-archivo", default="",
                    help="opencode: el pedido desde un archivo (ruta, o nombre de "
                         "pedidos_opencode/ sin .txt, p. ej. pagoda)")
    ap.add_argument("--plan-agente", default="",
                    help="opencode: primera fase con este agente (p. ej. plan) y el "
                         "pedido; despues --agente sigue la misma sesion con "
                         "--mensaje-build")
    ap.add_argument("--mensaje-build", default="Implement the plan.",
                    help="opencode: mensaje de la segunda fase (con --plan-agente)")
    ap.add_argument("--respetar-capa", action="store_true",
                    help="opencode: la sesion no manda neutro ni toca alfa ni "
                         "ranuras (al empezar, al alternar ni al cerrar); el bloque "
                         "sin orden vuelve solo tau y minp a 1 en los tramos de "
                         "--tau/--minp; fila capa por minuto con /vivo/estado")
    ap.add_argument("--control", type=int, choices=range(0, 101), metavar="0..100",
                    help="opencode: por ciento de control durante la sesion (al "
                         "final vuelve al de antes)")
    ap.add_argument("--puerto", type=int, default=0,
                    help="opencode: puerto que el pedido pide servir; ocupado, no se "
                         "lanza (no se toca a quien lo tiene); al final, el comando "
                         "para servir la copia ahi")
    ap.add_argument("--disco-minimo-gb", type=float, default=40,
                    help="opencode: con menos GB libres se apaga la captura")
    ap.add_argument("--copiar-a", default="",
                    help="opencode: al terminar, copia de la carpeta de trabajo (sin "
                         "node_modules) en esta ruta, que no puede existir")
    ap.add_argument("--pares", type=int, default=0, metavar="N",
                    help="subir: con la tabla de pares de la memoria (N claves por "
                         "pedido, potencia de 2; pide --memoria)")
    ap.add_argument("--corrector", action="store_true",
                    help="subir: con la capa correctora (VLLM_Q4_VIVO_CORRECTOR; "
                         "pide --memoria)")
    ap.add_argument("--recalibrar", action="store_true",
                    help="subir: tablas de la forma medidas en linea "
                         "(Q4_ARBOL_FORMA_RECALIBRAR=1; el compose la trae en 0)")
    ap.add_argument("--hoja-unica", action="store_true",
                    help="subir: hoja determinista donde el filtro del borrador deja "
                         "un solo candidato (Q4_ARBOL_HOJA_UNICA=1; el compose la "
                         "trae en 0)")
    ap.add_argument("--arbol-presupuesto", action="store_true",
                    help="subir: el arbol tambien con pedidos que traen "
                         "thinking_token_budget (Q4_ARBOL_PRESUPUESTO=1; el compose "
                         "la trae en 0)")
    ap.add_argument("--copia", action="store_true",
                    help="subir: con los contadores de la copia (Q4_VIVO_COPIA=1, "
                         "VLLM_Q4_VIVO_COPIA; el compose la trae en 0; solo "
                         "cuentan); carga lee sus lineas [Q4 VIVO COPIA]")
    ap.add_argument("--presupuesto", nargs="?", const=PRESUPUESTOS_CARGA,
                    default=None, metavar="N[,N...]",
                    help="carga: thinking_token_budget en cada pedido, en rotacion "
                         f"(sin valores: {PRESUPUESTOS_CARGA}); sin la opcion, los "
                         "pedidos de siempre")
    ap.add_argument("--sin-arbol", action="store_true",
                    help="subir: sin el arbol (Q4_ARBOL, Q4_ARBOL_FORMA y "
                         "Q4_ARBOL_RESIDUO en 0; el compose los trae en 1)")
    ap.add_argument("--cambios", type=int, default=8,
                    help="memoria --fase cambios: cargas con puesta en servicio")
    ap.add_argument("--cambios-cada", type=float, default=2.0,
                    help="memoria --fase cambios: segundos entre cargas")
    ap.add_argument("--corrector-oculta", type=int, default=64,
                    help="subir --corrector: oculta maxima de las ranuras")
    ap.add_argument("--corrector-estado", type=int, default=0,
                    help="subir --corrector: E del estado del DFlash2 (0 apagado)")
    ap.add_argument("--que", choices=("beta", "corr", "pares"), default="beta",
                    help="memoria --fase alternar: lo que se apaga en los bloques "
                         "sin (beta: el empujon entero; corr: el extra de las "
                         "correcciones; pares: el empujon de pares)")
    ap.add_argument("--corr", type=float,
                    help="memoria --fase tasas (0 por defecto) y --fase alternar --que "
                         "corr (1 por defecto): g (empujon de las correcciones "
                         "beta * (1 + g)) en los tres tramos")
    ap.add_argument("--beta-pares", type=float,
                    help="memoria --fase tasas (0 por defecto) y --fase alternar --que "
                         "pares (2 por defecto), y opencode, subir y empujon con "
                         "--lista (0 por defecto): beta_pares en los tres tramos")
    ap.add_argument("--memoria", type=int, default=0, metavar="N",
                    help="subir: con la memoria corta, ventana de N tokens (32 a "
                         "2048; Q4_VIVO_MEMORIA y Q4_VIVO_MEMORIA_N del compose)")
    ap.add_argument("--tokens", type=int, choices=range(1, 17), metavar="1..16",
                    help="subir: tokens del borrador (Q4_BORRADOR_TOKENS del compose; "
                         "sin la opcion, la del compose: 7 desde el 17-12)")
    ap.add_argument("--captura-minutos", type=float, default=4)
    ap.add_argument("--nivel", type=int, default=1, choices=(1, 2))
    ap.add_argument("--nivel2-minutos", type=float, default=0)
    ap.add_argument("--minutos", type=float, default=None,
                    help="carga: 3 por defecto (5 con --entrenamiento-vivo); hasta 5 "
                         "sin esa opcion y hasta 10 con ella, mas se rechaza. "
                         "opencode: 5 por defecto")
    ap.add_argument("--entrenamiento-vivo", action="store_true",
                    help="carga: con un entrenador en vivo corriendo (la capa int8 "
                         "de la cabeza o la correctora): 5 min por defecto, hasta 10")
    ap.add_argument("--fijos", action="store_true",
                    help="carga: los cinco casos fijos de siempre en lugar de los "
                         "pedidos variados (plantillas con parametros por semilla)")
    ap.add_argument("--captura", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--etiqueta", default="")
    ap.add_argument("--tau", action="append",
                    help="opencode: tau del grupo vivo antes de la sesion, "
                         "TRAMO=v0,...,vP-1 (repetible; al final, neutro); "
                         "tau: la deja puesta (TRAMO o todos)")
    ap.add_argument("--alternar-k", type=int, default=64, metavar="K",
                    help="memoria --fase alternar: pasos por bloque (pares de "
                         "bloques con y sin empujon dentro de cada pedido)")
    ap.add_argument("--alternar-semilla", type=int, default=7,
                    help="memoria --fase alternar: semilla del orden de los bloques "
                         "(la pasada medida usa la siguiente)")
    ap.add_argument("--beta-archivo", default="",
                    help="memoria --fase alternar: los beta por tramo y posicion de "
                         "este json (p. ej. memoria_beta_calibrado.json) en lugar de "
                         "1/1/2")
    ap.add_argument("--calibrar-con", choices=("paso", "formula"), default="paso",
                    help="memoria --fase calibrar: beta* que se aplica (paso: lleva "
                         "la masa sorteada a f; formula: (logit f - logit m_sin) / c)")
    ap.add_argument("--calibrar-casos", choices=("extra", "todos"), default="extra",
                    help="memoria --fase calibrar: los dos extra (~5,5 min la fase) "
                         "o ademas los tres largos (~7,5 min)")
    ap.add_argument("--alternar-minutos", type=int, default=0,
                    help="opencode: M minutos con --tau/--minp puestos, M en neutro, "
                         "y asi; al final aceptados por paso y posicion de cada "
                         "condicion (grupo vivo) y su diferencia")
    ap.add_argument("--minp", action="append",
                    help="opencode: multiplicador del min_p del borrador del grupo "
                         "vivo, TRAMO=m0,...,mP-1 (1 a 16; repetible; al final, "
                         "neutro)")
    ap.add_argument("--beta", action="append",
                    help="opencode: empujon de la memoria corta a las palabras de la "
                         "ventana, grupo vivo, TRAMO=b0,...,bP-1 (0 a 8; repetible; "
                         "al final, 0; pide VLLM_Q4_VIVO_MEMORIA_N)")
    ap.add_argument("--decaimiento", action="append",
                    help="opencode: vida media en tokens del empujon por distancia, "
                         "TRAMO=d0,...,dP-1 (0 plano)")
    ap.add_argument("--forma", action="append",
                    help="opencode y memoria: forma del peso del empujon por tramo, "
                         "TRAMO=plana|decae|lista (al final, decae)")
    ap.add_argument("--vida", action="append",
                    help="opencode y memoria: vida en tokens del puntaje por palabra "
                         "de la ventana por tramo, TRAMO=x (0 sin memoria de "
                         "repeticiones; al final, 0)")
    ap.add_argument("--desde", default="10m",
                    help="clave: desde cuando se leen los registros (docker logs "
                         "--since)")
    ap.add_argument("--salida", type=pathlib.Path)
    ap.add_argument("--salida-max", type=int, default=None,
                    help="carga --largos: tope de tokens de salida por pedido "
                         "(por defecto 3000; no baja de 2000)")
    a = ap.parse_args()
    if a.modo == "guardia":
        guardia(a)
        return
    if a.modo == "memoria":
        # el tope del lanzador manda SIGTERM al grupo (SIGKILL a los 60 s): como
        # salida, asi los ``finally`` de las fases reponen control y memoria
        import signal

        def _cortar(signum, _frame):
            raise SystemExit(f"cortado con la senal {signum} (tope del lanzador)")

        signal.signal(signal.SIGTERM, _cortar)
    p = Panel(f"vivo_engine {a.modo}", SALIDA / f"avance_{a.modo}.log")
    try:
        fn = {"subir": subir, "seguir": seguir, "bajar": bajar, "comprobar": comprobar,
              "carga": carga, "opencode": opencode, "actuadores": actuadores,
              "clave": modo_clave, "cortar": modo_cortar,
              "memoria": modo_memoria, "tau": modo_tau,
              "empujon": modo_empujon, "cabeza": cabeza}[a.modo]
        # todo modo que manda pedidos al engine mide: marca MIDIENDO mientras dura
        if a.modo in ("subir", "seguir", "bajar", "clave", "cortar", "tau",
                      "empujon", "cabeza"):
            fn(a, p)
        else:
            with Midiendo(a.modo, p):
                fn(a, p)
    finally:
        p.cerrar()


if __name__ == "__main__":
    principal(main)
