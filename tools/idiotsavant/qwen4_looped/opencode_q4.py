"""El cliente real del dueno (opencode) contra el Qwen4 servido, por linea de comandos.

    .venv/bin/python tools/idiotsavant/qwen4_looped/opencode_q4.py config NOMBRE \\
        [--puerto 8010] [--servido q4] [--muestreo dueño|ficha]
    .venv/bin/python tools/idiotsavant/qwen4_looped/opencode_q4.py correr base \\
        [--candidata] [--parser qwen4] [--reasoning-parser qwen4] [--agente build] \\
        [--muestreo dueño|ficha] [--tareas ID,ID] [--ya-arriba] --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/opencode_q4.py juzgar CARPETA

``config`` lee la configuracion del dueno (``~/.config/opencode/opencode.jsonc``, solo
lectura) y escribe una derivada en ``datos/t/opencode/NOMBRE/opencode.jsonc`` (fuera
de git, modo 600): mismos agentes, prompts y permisos; todos los proveedores contra
``http://127.0.0.1:PUERTO/v1`` con el modelo servido y una clave ficticia; el
``reasoning_effort`` mapeado a los niveles del Qwen4 (``MAPEO``) y el muestreo del
dueno tal cual o el de la ficha; el ``thinking_token_budget`` del dueno viaja
(``--presupuesto no`` lo saca). Sin plugins ni MCP; ``share`` apagado. Si algun
secreto o anfitrion del dueno quedara en la salida, corta sin escribir. Con
``--variante q4``, la derivada lleva los cambios de opencode_variante.py (textos
exactos: si uno no aparece, fila ``variante`` MAL y no escribe) y ``variante.diff``.

``correr`` (placa, con candado): levanta el servidor con los analizadores
(``--enable-auto-tool-choice --tool-call-parser P --reasoning-parser R``) o usa el que
ya esta (``--ya-arriba``) y corre cada tarea (opencode_tareas.py) con
``opencode run --standalone --format json`` en una sesion nueva: repo de juguete
propio, configuracion y carpetas XDG propias, adentro de la caja de pensar_caja (sin
red: llega al servidor solo por el socket del Grabador de opencode_red.py, que graba
cada pedido y respuesta). Juzga cada sesion (opencode_juez.py) y verifica la tarea.

Filas: ``opencode`` (version), ``analizadores``, ``config`` y ``mapeo``, ``caja red``
(la sonda: llega al servidor por el relevo, sin otra red, lo del dueno tapado, entorno
limpio), ``servido``, una ``sesion ID`` por tarea y al final ``sesiones``,
``llamadas``, ``rotas`` (MAL con una sola), ``loops``, ``fugas``, ``tope``,
``tokens`` y ``tiempo``. Por sesion, en ``datos/t/opencode/NOMBRE/sesiones/ID/``:
``events.jsonl`` (la transcripcion de opencode), ``pedidos.jsonl`` (pedidos y
respuestas), ``stderr.log``, ``veredicto.json`` y el ``repo`` como quedo.

``juzgar`` vuelve a juzgar una carpeta de sesiones ya corrida (CPU, sin servidor).
"""

from __future__ import annotations

import argparse
import copy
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
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402
import opencode_juez as J  # noqa: E402
import opencode_tareas as T  # noqa: E402
import opencode_variante as V  # noqa: E402
import pensar_caja  # noqa: E402
from opencode_red import Grabador, leer_jsonl  # noqa: E402
from panel_q4 import Panel, al_fondo, bajar, mmss  # noqa: E402

AQUI = pathlib.Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
ORIGEN = pathlib.Path.home() / ".config" / "opencode" / "opencode.jsonc"
OPENCODE = pathlib.Path(os.environ.get("OPENCODE_BIN",
                                       pathlib.Path.home() / ".opencode/bin/opencode"))
PUERTO = 8010                  # el de servir_q4.sh; adentro de la caja, el del relevo
SERVIDO = "q4"                 # --served-model-name de servir_q4.sh
CONTEXTO = 131072              # --max-model-len de servir_q4.sh
TOPE_SESION = 900.0
CAJA = "/tmp/caja"
RED = "/tmp/red"
CLAVE_FICTICIA = "sin-clave-local"
# El campo del pensamiento: el servidor lo manda en el SSE como ``reasoning``
# (delta.reasoning) y el camino de chat lo lee de un mensaje del asistente como
# ``reasoning`` o ``reasoning_content`` (chat_utils: ambos en el TypedDict;
# encoding_qwen4.normalize_messages pasa ``reasoning`` a ``reasoning_content``).
CAMPO_PENSAMIENTO = "reasoning"
CAMPOS = ("reasoning", "reasoning_content")
PAQUETES = ("dueño", "openai-compatible")
PAQUETE_OPENAI = "@ai-sdk/openai-compatible"
# Por defecto en la derivada: con @openrouter/ai-sdk-provider opencode 2.4.2 no
# reenvia el pensamiento en el historial (tanda opencode del 07-12, fef2910fd1:
# claves del asistente content/role/tool_calls); con el generico, si (reasoning).
PAQUETE = "openai-compatible"
PARSERS = ("qwen4", "qwen3_xml", "qwen3_coder")
REASONING = ("qwen4", "qwen3")
MUESTREOS = ("dueño", "dueno", "ficha")
VARIANTES = ("dueño", "q4")
MUESTREO = ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
            "repetition_penalty", "frequency_penalty")
# extraBody que queda: el muestreo, la plantilla, el streaming y el tope.
EXTRA_QUEDA = {"chat_template_kwargs", "stream_options", "max_tokens", *MUESTREO}
# Lo que se va y por que (va en la fila ``config``).
EXTRA_SE_VA = {
    "kv_transfer_params": "del offload de Genesis",
    "priority": "el servidor de pruebas no corre --scheduling-policy priority",
    "thinking_token_budget": "--presupuesto no",
    "thinking_budget_message": "parche de Genesis (PN85); este servidor lo ignora",
}
# El presupuesto de pensamiento viaja (--presupuesto si): con --reasoning-parser
# qwen4 el servidor ya arma y prende la config de razonamiento; el rechazo de
# vllm/v1/engine/input_processor.py es para un servidor sin analizador de
# pensamiento.
PRESUPUESTO = "thinking_token_budget"
# Pasarse del presupuesto por mas de esto es MAL; llegar a menos de esto del tope
# es un cierre forzado.
HOLGURA_PRESUPUESTO = 8
# presence_penalty por defecto en los perfiles con pensamiento (DECISIONES 51:
# corta el bucle de narracion del pensamiento; discusion 123 de Qwen4-35B-A3B).
# --presencia X lo pisa; --presencia 0 vuelve al de antes. Con --muestreo ficha
# queda el de la ficha salvo --presencia explicita.
PRESENCIA_PENSANDO = 1.5
OPCIONES_QUEDAN = ("compatibility",)
CLAVES_ARRIBA = ("$schema", "disabled_providers", "permission", "provider", "agent",
                 "compaction", "attachment", "experimental", "command",
                 "instructions")
SECRETO = re.compile(r"api.?key|token|secret|password|authorization|bearer|cookie",
                     re.I)
TAPAR = (pathlib.Path.home() / ".local/share/opencode",
         pathlib.Path.home() / ".local/state/opencode",
         pathlib.Path.home() / ".cache/opencode",
         pathlib.Path.home() / ".opencode/node_modules")
MEMORIA_CAJA = "4G"
PROCESOS_CAJA = 1024


# ------------------------------------------------------------ JSONC

def sin_comentarios(texto: str) -> str:
    """JSONC a JSON: saca ``//`` y ``/* */`` fuera de las cadenas y las comas
    colgadas antes de ``}`` o ``]``."""
    out, i, n = [], 0, len(texto)
    while i < n:
        c = texto[i]
        if c == '"':
            j = i + 1
            while j < n and texto[j] != '"':
                j += 2 if texto[j] == "\\" else 1
            out.append(texto[i:j + 1])
            i = j + 1
        elif texto.startswith("//", i):
            j = texto.find("\n", i)
            i = n if j < 0 else j
        elif texto.startswith("/*", i):
            j = texto.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(c)
            i += 1
    limpio = "".join(out)
    # comas colgadas, otra vez respetando las cadenas
    res, i, n = [], 0, len(limpio)
    while i < n:
        c = limpio[i]
        if c == '"':
            j = i + 1
            while j < n and limpio[j] != '"':
                j += 2 if limpio[j] == "\\" else 1
            res.append(limpio[i:j + 1])
            i = j + 1
            continue
        if c == ",":
            j = i + 1
            while j < n and limpio[j] in " \t\r\n":
                j += 1
            if j < n and limpio[j] in "}]":
                i += 1
                continue
        res.append(c)
        i += 1
    return "".join(res)


def leer_jsonc(ruta: pathlib.Path) -> dict:
    return json.loads(sin_comentarios(ruta.read_text()))


# ------------------------------------------------------------ mapeo de niveles

# (enable_thinking del dueno, reasoning_effort del dueno) -> nivel del Qwen4.
# El Qwen4 acepta off, low, high y xhigh (encoding_qwen4.py: medium y max son
# ValueError; enable_thinking false con low/high/xhigh es conflicto). Decision del
# dueno: codigo = high, planificacion = xhigh.
MAPEO = {
    (True, "low"): ("low", "se mantiene"),
    (True, "medium"): ("high", "medium no existe: codigo va en high"),
    (True, "high"): ("high", "se mantiene"),
    (True, "xhigh"): ("xhigh", "se mantiene (planificacion)"),
    (True, "max"): ("xhigh", "max no existe: el mas alto es xhigh"),
    (True, None): ("high", "sin nivel: high explicito (el defecto de la plantilla)"),
}


def mapear_esfuerzo(pensar, esfuerzo) -> tuple[bool, str, str]:
    """(enable_thinking, reasoning_effort, motivo) que se mandan al Qwen4."""
    if pensar is False or esfuerzo == "off":
        return False, "off", "sin pensamiento: off (false con low/high es conflicto)"
    clave = (True, esfuerzo)
    if clave not in MAPEO:
        raise SystemExit(f"reasoning_effort {esfuerzo!r} sin mapeo para el Qwen4")
    nivel, motivo = MAPEO[clave]
    return True, nivel, motivo


def ficha(pensando: bool) -> dict:
    from pensar_q4 import FICHA

    return dict(FICHA["pensando" if pensando else "off"])


# ------------------------------------------------------------ config derivada

def secretos(dueno: dict) -> tuple[set[str], set[str]]:
    """(valores secretos, anfitriones remotos) de la config del dueno: lo que no
    puede aparecer en la derivada."""
    vals: set[str] = set()
    hosts: set[str] = set()

    def ver(x, clave=""):
        if isinstance(x, dict):
            for k, v in x.items():
                ver(v, k)
        elif isinstance(x, list):
            for v in x:
                ver(v, clave)
        elif isinstance(x, str):
            if SECRETO.search(clave) and len(x) >= 6 and x != CLAVE_FICTICIA:
                vals.add(x)
            if x.startswith(("sk-", "Bearer ")):
                vals.add(x)
            m = re.match(r"https?://([^/:]+)", x)
            if m and m.group(1) not in ("127.0.0.1", "localhost", "opencode.ai"):
                hosts.add(m.group(1))

    ver(dueno)
    return vals, hosts


def derivar(dueno: dict, puerto: int, servido: str, muestreo: str,
            xdg_datos: str = f"{CAJA}/xdg/data",
            contexto: int = CONTEXTO, historial: bool = True,
            campo: str = CAMPO_PENSAMIENTO, paquete: str = PAQUETE,
            temperatura: float | None = None, presupuesto: bool = True,
            presencia: float | None = None,
            repeticion: float | None = None,
            frecuencia: float | None = None) -> tuple[dict, dict]:
    """(config derivada, informe). ``repeticion`` y ``frecuencia`` pisan
    ``repetition_penalty`` y ``frequency_penalty`` en los perfiles con pensamiento,
    como ``presencia`` (``None``: los del dueno; el barrido de evaluacion/opencode
    los cambia solo en la derivada, nunca en la config del dueno). El informe tiene
    ``mapeo`` (una entrada por proveedor), ``quitados``, ``agentes`` y ``historial``.

    ``historial``: a los modelos con pensamiento se les pone
    ``interleaved: {"field": campo}`` (opencode reenvia el pensamiento de los turnos
    previos del asistente en ese campo; sin eso lo descarta y la plantilla del
    Qwen4, con ``preserve_thinking``, pierde el pensamiento anterior). ``paquete``:
    ``dueño`` deja el ``npm`` del dueno (``@openrouter/ai-sdk-provider``);
    ``openai-compatible`` lo cambia por ``@ai-sdk/openai-compatible`` (solo en la
    derivada). ``temperatura``: pisa solo ``temperature`` en los perfiles con
    pensamiento (el resto del muestreo queda; los sin pensamiento no se tocan).
    ``presupuesto``: el ``thinking_token_budget`` del dueno viaja en los perfiles con
    pensamiento (``informe["mapeo"][i]["presupuesto"]``). ``presencia``: pisa solo
    ``presence_penalty`` en los perfiles con pensamiento, como ``temperatura``;
    ``None`` es ``PRESENCIA_PENSANDO`` (con ``ficha``, el de la ficha)."""
    if presencia is None and muestreo != "ficha":
        presencia = PRESENCIA_PENSANDO
    url = f"http://127.0.0.1:{puerto}/v1"
    informe: dict = {"mapeo": [], "quitados": [], "agentes": {},
                     "historial": {"si": historial, "campo": campo,
                                   "paquete": paquete}}
    out: dict = {}
    for k, v in dueno.items():
        if k in CLAVES_ARRIBA:
            out[k] = copy.deepcopy(v)
        elif k not in ("model", "small_model"):
            informe["quitados"].append(f"{k} (arriba)")
    out["disabled_providers"] = sorted(set(out.get("disabled_providers", []))
                                       | {"opencode"})
    out["share"] = "disabled"
    out["autoupdate"] = False

    datos_dueno = str(pathlib.Path.home() / ".local/share/opencode")
    perm = out.get("permission") or {}
    for k, v in list(perm.items()):
        if isinstance(v, dict):
            perm[k] = {p.replace(datos_dueno, f"{xdg_datos}/opencode"): r
                       for p, r in v.items()}

    proveedores: dict = {}
    pensando_de: dict[str, bool] = {}
    for nombre, p in (dueno.get("provider") or {}).items():
        opc = p.get("options") or {}
        extra_d = opc.get("extraBody") or {}
        for k in opc:
            if k not in ("baseURL", "apiKey", "extraBody", *OPCIONES_QUEDAN):
                informe["quitados"].append(f"{nombre}.options.{k}")
        extra = {}
        for k, v in extra_d.items():
            if k in EXTRA_QUEDA or (k == PRESUPUESTO and presupuesto):
                extra[k] = copy.deepcopy(v)
            else:
                motivo = EXTRA_SE_VA.get(k, "no es de muestreo ni de la plantilla")
                informe["quitados"].append(f"{nombre}.extraBody.{k} ({motivo})")
        ctk = extra.setdefault("chat_template_kwargs", {})
        pensar0, esfuerzo0 = ctk.get("enable_thinking"), ctk.get("reasoning_effort")
        pensar, nivel, motivo = mapear_esfuerzo(pensar0, esfuerzo0)
        ctk["enable_thinking"], ctk["reasoning_effort"] = pensar, nivel
        pensando_de[nombre] = pensar
        tope_dueno = extra_d.get(PRESUPUESTO)
        if not pensar and extra.pop(PRESUPUESTO, None) is not None:
            informe["quitados"].append(f"{nombre}.extraBody.{PRESUPUESTO} (perfil "
                                       "sin pensamiento)")
        if muestreo == "ficha":
            for k in MUESTREO:
                extra.pop(k, None)
            extra.update(ficha(pensar))
        temp_dueno = extra.get("temperature")
        pisada = temperatura is not None and pensar
        if pisada:
            extra["temperature"] = temperatura
        pres_dueno = extra.get("presence_penalty")
        pres_pisada = presencia is not None and pensar
        if pres_pisada:
            extra["presence_penalty"] = presencia
        penal_dueno = {k: extra.get(k) for k in ("repetition_penalty",
                                                  "frequency_penalty")}
        penal_pisadas = {}
        for k, v in (("repetition_penalty", repeticion),
                     ("frequency_penalty", frecuencia)):
            if v is not None and pensar:
                extra[k] = v
                penal_pisadas[k] = v
        enviado = {k: extra[k] for k in MUESTREO if k in extra}
        informe["mapeo"].append({
            "proveedor": nombre, "dueno": [pensar0, esfuerzo0],
            "enviado": [pensar, nivel], "motivo": motivo, "muestreo": enviado,
            "temperatura_dueno": temp_dueno, "temperatura_pisada": pisada,
            "presencia_dueno": pres_dueno, "presencia_pisada": pres_pisada,
            "penalizaciones_dueno": penal_dueno,
            "penalizaciones_pisadas": penal_pisadas,
            "presupuesto": extra.get(PRESUPUESTO), "presupuesto_dueno": tope_dueno})
        maximo = int(extra.get("max_tokens") or 32768)
        proveedores[nombre] = {
            "name": p.get("name", nombre),
            "npm": (PAQUETE_OPENAI if paquete == "openai-compatible"
                    else p.get("npm", PAQUETE_OPENAI)),
            "options": {"baseURL": url, "apiKey": CLAVE_FICTICIA,
                        **{k: opc[k] for k in OPCIONES_QUEDAN if k in opc},
                        "extraBody": extra},
            "models": {servido: {
                "name": servido, "tool_call": True, "reasoning": pensar,
                "temperature": True,
                "modalities": {"input": ["text"], "output": ["text"]},
                "limit": {"context": contexto, "output": maximo},
                **({"interleaved": {"field": campo}} if historial and pensar
                   else {})}},
        }
    out["provider"] = proveedores

    def modelo(ref: str | None) -> str | None:
        if not ref:
            return ref
        prov = ref.split("/", 1)[0]
        return f"{prov}/{servido}" if prov in proveedores else None

    for k in ("model", "small_model"):
        if dueno.get(k):
            m = modelo(dueno[k])
            if m:
                out[k] = m
            else:
                informe["quitados"].append(f"{k} {dueno[k]} (proveedor fuera)")
    agentes = {}
    for nombre, ag in (dueno.get("agent") or {}).items():
        ag = copy.deepcopy(ag)
        if "model" in ag:
            m = modelo(ag["model"])
            if m is None:
                informe["quitados"].append(f"agent.{nombre} ({ag['model']})")
                continue
            ag["model"] = m
        prov = (ag.get("model") or out.get("model", "")).split("/", 1)[0]
        if muestreo == "ficha" and prov in pensando_de:
            f = ficha(pensando_de[prov])
            for k in ("temperature", "top_p"):
                if k in ag:
                    ag[k] = f[k]
        if (temperatura is not None and pensando_de.get(prov)
                and "temperature" in ag):
            ag["temperature"] = temperatura
        agentes[nombre] = ag
        informe["agentes"][nombre] = ag.get("model") or out.get("model")
    out["agent"] = agentes
    return out, informe


def texto_config(config: dict, informe: dict, origen: pathlib.Path,
                 muestreo: str) -> str:
    cabeza = [f"// Derivada de {origen} por opencode_q4.py "
              f"({time.strftime('%F %T')}).",
              f"// Muestreo: {muestreo}. No editar a mano; no va a git.",
              "// reasoning_effort (dueno -> Qwen4):"]
    for m in informe["mapeo"]:
        cabeza.append(f"//   {m['proveedor']}: {m['dueno']} -> {m['enviado']} "
                      f"({m['motivo']})")
    return "\n".join(cabeza) + "\n" + json.dumps(config, indent=2,
                                                 ensure_ascii=False) + "\n"


def revisar_secretos(texto: str, dueno: dict) -> list[str]:
    """Lo del dueno que quedo en el texto (vacio = bien). No devuelve los valores:
    solo cuantos y de que clase."""
    vals, hosts = secretos(dueno)
    malos = []
    n = sum(1 for v in vals if v in texto)
    if n:
        malos.append(f"{n} secretos del dueno")
    h = sum(1 for x in hosts if x in texto)
    if h:
        malos.append(f"{h} anfitriones remotos del dueno")
    if re.search(r"Bearer\s+\S{8,}", texto):
        malos.append("un Bearer")
    return malos


def filas_muestreo(informe: dict) -> list[str]:
    """Por perfil, el muestreo que queda en la derivada (y la temperatura del dueno
    si se piso)."""
    filas = []
    for m in informe["mapeo"]:
        mu = dict(m["muestreo"])
        t = mu.pop("temperature", None)
        nota = (f" (dueño {m.get('temperatura_dueno')})"
                if m.get("temperatura_pisada") else " (dueño)")
        pres = ""
        if m.get("presencia_pisada"):
            pres = (f"; presence_penalty {mu.pop('presence_penalty', None)} "
                    f"(dueño {m.get('presencia_dueno')})")
        for k, v in (m.get("penalizaciones_pisadas") or {}).items():
            mu.pop(k, None)
            pres += (f"; {k} {v} (dueño "
                     f"{(m.get('penalizaciones_dueno') or {}).get(k)})")
        filas.append(f"muestreo     {m['proveedor']} "
                     f"{'pensando' if m['enviado'][0] else 'sin pensar'}: "
                     f"temperature {t}{nota}{pres}; resto igual al dueño: {mu}")
    return filas


def filas_presupuesto(informe: dict) -> list[str]:
    """Por perfil, el ``thinking_token_budget`` del dueno y si viaja."""
    filas = []
    for m in informe["mapeo"]:
        d, v = m.get("presupuesto_dueno"), m.get("presupuesto")
        if v is not None:
            que = f"{PRESUPUESTO} {v} viaja (el del dueño)"
        elif d is None:
            que = "el dueño no pone presupuesto"
        elif not m["enviado"][0]:
            que = f"dueño {d}, no viaja: perfil sin pensamiento"
        else:
            que = f"dueño {d}, no viaja (--presupuesto no)"
        filas.append(f"presupuesto  ok  {m['proveedor']} "
                     f"{'pensando' if m['enviado'][0] else 'sin pensar'}: {que}")
    return filas


def fila_variante(informe: dict) -> str:
    v = informe.get("variante") or {}
    return v.get("fila") or ("variante     ok  dueño: prompts, herramientas y "
                             "permisos del dueño sin cambios")


def filas_mapeo(informe: dict) -> list[str]:
    filas = []
    for m in informe["mapeo"]:
        d, e = m["dueno"], m["enviado"]
        filas.append(f"mapeo        {m['proveedor']}: dueno thinking={d[0]} "
                     f"effort={d[1]} -> thinking={e[0]} effort={e[1]} "
                     f"({m['motivo']}); {m['muestreo']}")
    return filas


def escribir_config(origen: pathlib.Path, destino: pathlib.Path, puerto: int,
                    servido: str, muestreo: str,
                    xdg_datos: str = f"{CAJA}/xdg/data", historial: bool = True,
                    campo: str = CAMPO_PENSAMIENTO, paquete: str = PAQUETE,
                    temperatura: float | None = None, presupuesto: bool = True,
                    variante: str = "dueño",
                    cambios: tuple | None = None,
                    presencia: float | None = None,
                    repeticion: float | None = None,
                    frecuencia: float | None = None) -> tuple[str, dict]:
    """Escribe la derivada en ``destino`` (modo 600). Con ``variante`` ``q4``, la
    reescribe con opencode_variante.py (``cambios``: los reemplazos, por defecto
    ``CAMBIOS``) y deja ``variante.diff`` al lado; si un texto a reemplazar no esta,
    ``VarianteMal`` con la fila y no escribe nada."""
    dueno = leer_jsonc(origen)
    config, informe = derivar(dueno, puerto, servido, muestreo, xdg_datos,
                              historial=historial, campo=campo, paquete=paquete,
                              temperatura=temperatura, presupuesto=presupuesto,
                              presencia=presencia, repeticion=repeticion,
                              frecuencia=frecuencia)
    diff = None
    informe["variante"] = {"nombre": variante}
    if variante == "q4":
        ya: list[str] = []
        nueva, hechos, faltan = V.aplicar(config, V.CAMBIOS if cambios is None
                                          else cambios, ya)
        informe["variante"].update({"puntos": hechos, "faltan": faltan, "ya": ya,
                                    "fila": V.fila(hechos, faltan, ya)})
        if faltan:
            raise VarianteMal(informe["variante"]["fila"])
        diff = V.diff(config, nueva)
        config = nueva
    texto = texto_config(config, informe, origen, muestreo)
    malos = revisar_secretos(texto + (diff or ""), dueno)
    if malos:
        raise SystemExit(f"la config derivada lleva {', '.join(malos)}: no se "
                         "escribe")
    destino.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(destino, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(texto)
    os.chmod(destino, 0o600)
    if diff is not None:
        (destino.parent / "variante.diff").write_text(diff)
    return texto, informe


class VarianteMal(SystemExit):
    """La variante no se pudo aplicar: el mensaje es la fila ``variante`` MAL."""


# ------------------------------------------------------------ la caja

def entorno_caja(puerto: int) -> dict[str, str]:
    """Las unicas variables de la sesion (``--clearenv``): ni claves ni el PATH del
    dueno."""
    return {
        "HOME": f"{CAJA}/casa",
        "PATH": f"{OPENCODE.parent}:/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8", "TERM": "dumb", "NO_COLOR": "1",
        "XDG_CONFIG_HOME": f"{CAJA}/xdg/config",
        "XDG_DATA_HOME": f"{CAJA}/xdg/data",
        "XDG_STATE_HOME": f"{CAJA}/xdg/state",
        "XDG_CACHE_HOME": f"{CAJA}/xdg/cache",
        "OPENCODE_CONFIG": f"{CAJA}/opencode.jsonc",
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_CLAUDE_CODE": "1",
        "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
        "OPENCODE_DISABLE_FREE_MODELS": "1",
        "Q4_PUERTO_CAJA": str(puerto),
    }


def comando_opencode(agente: str, modelo: str, prompt: str, titulo: str
                     ) -> list[str]:
    return [str(OPENCODE), "run", "--standalone", "--format", "json",
            "--agent", agente, "-m", modelo, "--auto", "--title", titulo, prompt]


def comando_caja(sesion: pathlib.Path, red: pathlib.Path, puerto: int,
                 argv: list[str], datos: pathlib.Path | None,
                 chdir: str = f"{CAJA}/repo") -> list[str]:
    """``argv`` en la caja con el relevo de opencode_red.py delante."""
    dentro = [sys.executable, "-I", str(AQUI / "opencode_red.py"), "dentro",
              f"{RED}/s", str(puerto), "--", *argv]
    return pensar_caja.armar(dentro, [(sesion, CAJA), (red, RED)], datos,
                             memoria=MEMORIA_CAJA, procesos=PROCESOS_CAJA,
                             chdir=chdir, tapar=TAPAR, entorno=entorno_caja(puerto))


def preparar_sesion(sesion: pathlib.Path, config_texto: str, tarea=None,
                    con_repo: bool = True) -> None:
    shutil.rmtree(sesion, ignore_errors=True)
    for d in ("casa", "xdg/config", "xdg/data", "xdg/state", "xdg/cache"):
        (sesion / d).mkdir(parents=True, exist_ok=True)
    (sesion / "opencode.jsonc").write_text(config_texto)
    os.chmod(sesion / "opencode.jsonc", 0o600)
    if con_repo:
        T.armar_repo(sesion / "repo", tarea)


def correr_en_caja(sesion: pathlib.Path, destino: str, puerto: int,
                   argv: list[str], datos, tope: float,
                   chdir: str = f"{CAJA}/repo") -> tuple[int | None, float]:
    """(codigo o None si paso el tope, segundos). stdout a ``events.jsonl``, stderr a
    ``stderr.log``, pedidos a ``pedidos.jsonl``."""
    red = pathlib.Path(tempfile.mkdtemp(prefix="ocq4_"))
    t0 = time.time()
    try:
        with Grabador(str(red / "s"), destino, str(sesion / "pedidos.jsonl")), \
                open(sesion / "events.jsonl", "w") as out, \
                open(sesion / "stderr.log", "w") as err:
            proc = subprocess.Popen(comando_caja(sesion, red, puerto, argv, datos,
                                                 chdir),
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                    start_new_session=True)
            try:
                codigo = proc.wait(timeout=tope)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                codigo = None
    finally:
        shutil.rmtree(red, ignore_errors=True)
    return codigo, time.time() - t0


SONDA_RED = r"""
import json, os, socket, sys, urllib.request
puerto, casa, servido = int(sys.argv[1]), sys.argv[2], sys.argv[3]
mal, ids = [], []
try:
    r = urllib.request.urlopen(f"http://127.0.0.1:{puerto}/v1/models", timeout=20)
    ids = [m.get("id") for m in json.loads(r.read()).get("data", [])]
    if servido not in ids:
        mal.append(f"el servidor no sirve {servido}: {ids}")
except Exception as e:
    mal.append(f"no llega al servidor: {type(e).__name__}: {e}")
try:
    socket.create_connection(("1.1.1.1", 53), timeout=2)
    mal.append("tiene red afuera")
except OSError:
    pass
for r in (".config/opencode", ".local/share/opencode", ".local/state/opencode",
          ".claude", ".ssh"):
    p = os.path.join(casa, r)
    if os.path.isdir(p) and os.listdir(p):
        mal.append(f"ve {p}")
try:
    open(os.path.join(casa, ".sonda_opencode_q4"), "w").write("x")
    mal.append("escribe fuera de la caja")
except OSError:
    pass
raros = sorted(k for k in os.environ
               if not k.startswith(("XDG_", "OPENCODE_", "Q4_"))
               and k not in ("HOME", "PATH", "LANG", "TERM", "NO_COLOR", "PWD",
                             "SHLVL", "_"))
if raros:
    mal.append(f"entorno de mas: {raros}")
print(json.dumps({"mal": mal, "ids": ids}))
"""


def sondear_red(carpeta: pathlib.Path, destino: str, servido: str,
                datos, puerto: int = PUERTO) -> tuple[bool, str]:
    """La caja de las sesiones contra el servidor de ``destino``: llega por el relevo
    y el Grabador, no tiene otra red, no ve lo del dueno ni escribe fuera, entorno
    limpio."""
    sesion = carpeta / "sonda"
    preparar_sesion(sesion, "{}", con_repo=False)
    casa = str(pathlib.Path.home())
    codigo, seg = correr_en_caja(
        sesion, destino, puerto,
        [sys.executable, "-I", "-c", SONDA_RED, str(puerto), casa, servido],
        datos, 60, chdir=CAJA)
    salida = (sesion / "events.jsonl").read_text(errors="replace").strip()
    fuera = pathlib.Path(casa) / ".sonda_opencode_q4"
    escrito = fuera.exists()
    if escrito:
        fuera.unlink()
    try:
        r = json.loads(salida.splitlines()[-1])
    except (ValueError, IndexError):
        err = (sesion / "stderr.log").read_text(errors="replace").strip()
        return False, f"sonda sin salida (codigo {codigo}): {err[-200:]}"
    pedidos = leer_jsonl(sesion / "pedidos.jsonl")
    mal = list(r["mal"]) + (["escribio en la casa del dueno"] if escrito else [])
    if not pedidos:
        mal.append("el Grabador no vio el pedido")
    return (not mal and codigo == 0,
            f"{'; '.join(mal) or 'llega al servidor solo por el relevo'}; modelos "
            f"{r['ids']}; {len(pedidos)} pedido grabado; {seg:.1f} s")


# ------------------------------------------------------------ sesiones

def id_control(datos: pathlib.Path | None = None,
               texto: str = J.MARCA) -> int | None:
    """El id especial de ``texto`` en el tokenizer oficial
    (``datos/q4-tok-oficial/tokenizer_config.json``); None si no esta."""
    ruta = (datos or candado_gpu.datos()) / "q4-tok-oficial" / "tokenizer_config.json"
    try:
        dec = json.loads(ruta.read_text()).get("added_tokens_decoder") or {}
    except (OSError, ValueError):
        return None
    return next((int(i) for i, t in dec.items() if t.get("content") == texto),
                None)


def modelo_del_agente(config: dict, agente: str) -> str:
    ag = (config.get("agent") or {}).get(agente) or {}
    m = ag.get("model") or config.get("model")
    if not m:
        raise SystemExit(f"el agente {agente} no tiene modelo en la config derivada")
    return m


def correr_sesion(t: T.Tarea, carpeta: pathlib.Path, config_texto: str,
                  destino: str, agente: str, modelo: str, tope: float, datos,
                  puerto: int = PUERTO) -> dict:
    sesion = carpeta / "sesiones" / t.id
    preparar_sesion(sesion, config_texto, t)
    argv = comando_opencode(agente, modelo, t.prompt, f"q4-{t.id}")
    codigo, seg = correr_en_caja(sesion, destino, puerto, argv, datos, tope)
    eventos = leer_jsonl(sesion / "events.jsonl")
    pedidos = leer_jsonl(sesion / "pedidos.jsonl")
    juicio = J.juzgar(eventos, pedidos, id_control(datos))
    if getattr(t, "agente", None) is not None:
        # Tareas de evaluacion/opencode: suma al juicio las llamadas con argumentos
        # vacios repetidas (loop) y el texto degenerado en lo que escribio (aviso).
        from evaluacion.opencode import bucles
        bucles.sumar_al_juicio(juicio, eventos, pedidos, sesion / "repo",
                               T.base(t))
    ok_tarea, detalle = T.verificar(t, sesion / "repo", juicio, datos)
    v = {"id": t.id, "agente": agente, "idioma": t.idioma, "tipo": t.tipo,
         "codigo": codigo,
         "cortada_tope_tiempo": codigo is None, "segundos": round(seg, 1),
         "tarea_ok": ok_tarea, "verificacion": detalle, **juicio}
    (sesion / "veredicto.json").write_text(json.dumps(v, indent=2,
                                                      ensure_ascii=False))
    return v


def sesion_bien(v: dict) -> bool:
    return (v["tarea_ok"] and v["codigo"] == 0 and not v["rotas"] and not v["loops"]
            and not v["fugas"] and not v["cortadas_tope_tokens"])


def fila_sesion(v: dict) -> str:
    tk = v["tokens"]
    return (f"sesion       {'ok ' if sesion_bien(v) else 'MAL'} {v['id']} "
            f"({v['idioma']}, {v['tipo']}): tarea {'ok' if v['tarea_ok'] else 'MAL'} "
            f"[{v['verificacion'][:90]}]; llamadas {v['llamadas']} "
            f"(servidor {v['llamadas_servidor']}, subagentes "
            f"{v.get('llamadas_subagentes', 0)}), rotas "
            f"{J.resumen_rotas(v['rotas'])}, loops {len(v['loops'])}, fugas "
            f"{len(v['fugas'])}, tope "
            f"{'tiempo' if v['cortada_tope_tiempo'] else v['cortadas_tope_tokens']}, "
            f"tokens {tk['prompt']}+{tk['completion']}, {v['segundos']:.0f} s, "
            f"codigo {v['codigo']}")


def fila_historial(vs: list[dict], campo: str) -> str:
    """Si opencode reenvia el pensamiento de los turnos previos en ``campo``: ok si
    todos los mensajes del asistente del historial lo traen; AVISO si algunos (un
    turno sin pensamiento no tiene que reenviar); MAL si ninguno y hubo
    pensamiento."""
    asistente = sum(v.get("historial", {}).get("asistente", 0) for v in vs)
    con = sum(v.get("historial", {}).get("respuestas_con_pensamiento", 0)
              for v in vs)
    campos: dict[str, int] = {}
    for v in vs:
        for c, n in v.get("historial", {}).get("campos", {}).items():
            campos[c] = campos.get(c, 0) + n
    n = campos.get(campo, 0)
    if asistente == 0 or con == 0:
        marca = "AVISO"
    elif n == asistente:
        marca = "ok "
    elif n:
        marca = "AVISO"
    else:
        marca = "MAL"
    return (f"historial pensamiento {marca} campo {campo}: {n}/{asistente} "
            f"mensajes del asistente del historial lo traen; todos los campos "
            f"{campos or 'ninguno'}; respuestas con pensamiento {con}")


def fila_aperturas(vs: list[dict]) -> str:
    a: dict[str, int] = {}
    for v in vs:
        for k, n in v.get("aperturas", {}).items():
            a[k] = a.get(k, 0) + n
    marca = ("ok " if a and set(a) == {"control"} else
             "MAL" if a.get("texto") else "AVISO")
    return (f"aperturas    {marca} respuestas con llamadas que abrieron con el "
            f"token de control {a.get('control', 0)}, con texto {a.get('texto', 0)}, "
            f"sin marca {a.get('sin marca', 0)}, sin ids {a.get('sin ids', 0)}")


def filas_marcas(vs: list[dict]) -> list[str]:
    """Una por llamada sin analizar en content: como llego su ``<tool_call>``."""
    out = []
    for v in vs:
        for m in v.get("marcas", []):
            out.append(f"marca        {v['id']} pedido {m['pedido']}: <tool_call> "
                       f"{m['marca']} (ids {m['ids']})")
    return out


def filas_total(vs: list[dict], segundos: float, campo: str = CAMPO_PENSAMIENTO
                ) -> tuple[list[str], bool]:
    n = len(vs)
    bien = sum(sesion_bien(v) for v in vs)
    tareas = sum(v["tarea_ok"] for v in vs)
    llamadas = sum(v["llamadas"] for v in vs)
    rotas = [r for v in vs for r in v["rotas"]]
    loops = sum(len(v["loops"]) for v in vs)
    fugas = sum(len(v["fugas"]) for v in vs)
    tiempo = sum(v["cortada_tope_tiempo"] for v in vs)
    tok_tope = sum(v["cortadas_tope_tokens"] > 0 for v in vs)
    validos = sum(len(v["errores_validos"]) for v in vs)
    en_razon = sum(v["tool_call_en_razonamiento"] for v in vs)
    tp = sum(v["tokens"]["prompt"] for v in vs)
    tc = sum(v["tokens"]["completion"] for v in vs)
    servidor = sum(v["llamadas_servidor"] for v in vs)
    subagentes = sum(v.get("llamadas_subagentes", 0) for v in vs)
    sin = sorted({v["id"] for v in vs for r in v["rotas"]
                  if r["tipo"] == "sin_analizar"})
    filas = [
        f"sesiones     {'ok ' if bien == n else 'MAL'} {bien}/{n} bien; tareas "
        f"verificadas {tareas}/{n}; falladas "
        f"{[v['id'] for v in vs if not sesion_bien(v)]}",
        f"llamadas     {'ok ' if llamadas == servidor else 'AVISO'} {llamadas} de "
        f"herramientas (servidor {servidor}, subagentes {subagentes}); errores de "
        f"herramienta con argumentos validos {validos}",
        f"rotas        {'ok ' if not rotas else 'MAL'} {len(rotas)} llamadas rotas "
        f"para el cliente: {J.resumen_rotas(rotas)}"
        + (f"; sin analizar en {sin}" if sin else ""),
        f"loops        {'ok ' if not loops else 'MAL'} {loops} (llamada igual "
        f">= {J.SEGUIDAS} seguidas, doom_loop o texto repetido)",
        f"fugas        {'ok ' if not fugas else 'MAL'} {fugas} <think>/</think> "
        f"en el contenido; <tool_call> en el razonamiento: {en_razon}",
        fila_historial(vs, campo),
        fila_aperturas(vs),
        *filas_marcas(vs),
        f"tope         {'ok ' if not (tiempo or tok_tope) else 'MAL'} cortadas por "
        f"tiempo {tiempo}, por max_tokens {tok_tope}",
        f"tokens       ok  prompt {tp}, generados {tc}",
        f"tiempo       ok  {mmss(segundos)} en {n} sesiones",
    ]
    return filas, bien == n and not rotas


def _reparto(xs: list[int]) -> str:
    if not xs:
        return "sin datos"
    s = sorted(xs)
    med = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) // 2
    p90 = s[min(len(s) - 1, int(0.9 * len(s)))]
    return f"mediana {med}, p90 {p90}, máx {s[-1]} ({len(s)} respuestas)"


def nombre_agente(sistema_texto: str, config: dict | None) -> str:
    """El agente de la config cuyo prompt abre el mensaje de sistema."""
    for nombre, ag in ((config or {}).get("agent") or {}).items():
        p = (ag or {}).get("prompt")
        if isinstance(p, str) and p.strip() and p.strip()[:100] in sistema_texto:
            return nombre
    return repr(sistema_texto[:40])


def pide_infra(tarea_id: str) -> bool:
    t = T.POR_ID.get(tarea_id)
    return bool(t and re.search(r"Makefile|venv|virtualenv", t.prompt, re.I))


def filas_agentes(vs: list[dict], config: dict | None) -> tuple[list[str], bool]:
    """Las filas de delegacion, pensamiento, alcance, infraestructura, prompt del
    primer pedido y presupuesto (juez.metricas_agentes de cada sesion); bien es
    False si algo es MAL."""
    deleg: dict[str, int] = {}
    for v in vs:
        for a, n in (v.get("delegaciones") or {}).items():
            deleg[a] = deleg.get(a, 0) + n
    corrieron: dict[str, int] = {}
    for v in vs:
        for h in v.get("sesiones_hijas") or []:
            a = nombre_agente(h["sistema"], config)
            corrieron[a] = corrieron.get(a, 0) + 1
    rechazadas = [f"{v['id']}: {x}" for v in vs for x in v.get("rechazadas") or []]
    sin_res = sum(v.get("delegaciones_sin_resultado", 0) for v in vs)
    lotes = sum(v.get("lotes", 0) for v in vs)
    hijas = [n for v in vs for n in v.get("pedidos_por_subagente") or []]
    rp = [n for v in vs for n in (v.get("razon_tokens") or {}).get("principal", [])]
    rs = [n for v in vs for n in (v.get("razon_tokens") or {}).get("subagentes", [])]
    fuera = [f"{v['id']}: {x}" for v in vs for x in v.get("fuera_de_alcance") or []]
    infra = [f"{v['id']}: {x}" for v in vs if not pide_infra(v["id"])
             for x in v.get("infra") or []]
    primeros: dict[str, list[int]] = {}
    for v in vs:
        for p in v.get("primeros_pedidos") or []:
            if isinstance(p.get("prompt_tokens"), int):
                primeros.setdefault(nombre_agente(p["sistema"], config), []).append(
                    p["prompt_tokens"])
    pres = [p for v in vs for p in v.get("presupuesto") or []]
    medidos = [p for p in pres if p["razon"] is not None]
    pasadas = [p for p in medidos
               if p["razon"] > p["presupuesto"] + HOLGURA_PRESUPUESTO]
    tope = [p for p in medidos
            if abs(p["razon"] - p["presupuesto"]) <= HOLGURA_PRESUPUESTO]
    hijas_txt = (f"mediana {sorted(hijas)[len(hijas) // 2]}, máx {max(hijas)} "
                 f"({len(hijas)} sesiones hijas)" if hijas else "sin subagentes")
    if not pres:
        pres_fila = ("presupuesto pensamiento AVISO ningún pedido trajo "
                     f"{PRESUPUESTO}")
    else:
        pres_fila = (
            f"presupuesto pensamiento {'ok ' if not pasadas else 'MAL'} "
            f"{len(pres)} respuestas con presupuesto, {len(medidos)} con tokens de "
            f"razonamiento; pasadas por más de {HOLGURA_PRESUPUESTO}: {len(pasadas)}"
            + (f" {[(p['pedido'], p['razon'], p['presupuesto']) for p in pasadas[:5]]}"
               if pasadas else "")
            + f"; al tope (cierre forzado) {len(tope)}, de esas con llamada bien "
            f"analizada {sum(p['llamada_ok'] for p in tope)}")
    filas = [
        f"delegaciones {'ok ' if not rechazadas else 'MAL'} pedidas "
        f"{sum(deleg.values())} {dict(sorted(deleg.items())) or ''}; corrieron "
        f"{sum(corrieron.values())} sesiones hijas "
        f"{dict(sorted(corrieron.items())) or ''}; rechazadas {len(rechazadas)}"
        + (f" ({'; '.join(rechazadas[:4])})" if rechazadas else "")
        + f"; sin resultado {sin_res}",
        f"lotes        ok  {lotes} respuestas lanzaron 2+ subagentes",
        f"pedidos por subagente ok  {hijas_txt}",
        f"pensamiento tokens ok  principal {_reparto(rp)}; subagentes {_reparto(rs)}",
        f"fuera de alcance {'ok ' if not fuera else 'MAL'} {len(fuera)}"
        + (f": {'; '.join(fuera[:6])}" if fuera else ""),
        f"infra no pedida {'ok ' if not infra else 'MAL'} {len(infra)}"
        + (f": {'; '.join(infra[:6])}" if infra else ""),
        "tokens de prompt del primer pedido por agente ok  "
        + (", ".join(f"{a} {sorted(xs)[len(xs) // 2]} (mediana de {len(xs)})"
                     for a, xs in sorted(primeros.items())) or "sin datos"),
        pres_fila,
    ]
    # fuera de alcance e infra son conducta del modelo (filas MAL, no cortan la
    # corrida); pasarse del presupuesto es una falla del servidor
    return filas, not pasadas


def leer_config_carpeta(carpeta: pathlib.Path) -> dict | None:
    p = carpeta / "opencode.jsonc"
    try:
        return json.loads(sin_comentarios(p.read_text()))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------ servidor

def analizador_registrado(tipo: str, nombre: str, raiz: pathlib.Path = RAIZ
                          ) -> bool:
    archivo = raiz / "vllm" / ("tool_parsers" if tipo == "tool" else "reasoning") \
        / "__init__.py"
    return archivo.is_file() and re.search(
        rf'^\s+"{re.escape(nombre)}": \(', archivo.read_text(), re.M) is not None


def extra_servidor(parser: str, reasoning: str) -> tuple[str, ...]:
    return ("--enable-auto-tool-choice", "--tool-call-parser", parser,
            "--reasoning-parser", reasoning)


def version_opencode() -> str | None:
    if not OPENCODE.is_file():
        return None
    r = subprocess.run([str(OPENCODE), "--version"], capture_output=True, text=True,
                       timeout=60)
    return (r.stdout or r.stderr).strip() or None


def modelos_servidos(url: str) -> list[str]:
    from opencode_red import cabecera_clave

    req = urllib.request.Request(url.rstrip("/") + "/v1/models",
                                 headers=cabecera_clave())
    with urllib.request.urlopen(req, timeout=10) as r:
        return [m.get("id") for m in json.loads(r.read()).get("data", [])]


def correr(a, datos: pathlib.Path, panel, nombre: str) -> None:
    import llaves_q4

    carpeta = datos / "t" / "opencode" / nombre
    if a.conjunto == "evaluacion":
        from evaluacion.opencode import tareas_eval
        tareas = tareas_eval.elegir(a.tareas)
    else:
        tareas = T.elegir(a.tareas)
    pasos = barrido_pasos(a.barrido) if a.barrido else [(a.repeticion,
                                                          a.frecuencia)]
    version = version_opencode()
    panel.anotar(f"opencode     {'ok ' if version else 'MAL'} {OPENCODE} "
                 f"{version or 'no esta'}")
    if not version:
        raise SystemExit(f"sin opencode en {OPENCODE}")
    hay = {"tool": analizador_registrado("tool", a.parser),
           "reasoning": analizador_registrado("reasoning", a.reasoning_parser)}
    fila = (f"--tool-call-parser {a.parser} {'esta' if hay['tool'] else 'NO esta'}, "
            f"--reasoning-parser {a.reasoning_parser} "
            f"{'esta' if hay['reasoning'] else 'NO esta'} en {RAIZ}")
    if a.ya_arriba:
        panel.anotar(f"analizadores AVISO {fila}; --ya-arriba: van los del servidor "
                     "que ya esta, sin verlos")
    else:
        panel.anotar(f"analizadores {'ok ' if all(hay.values()) else 'MAL'} {fila}")
        if not all(hay.values()):
            raise SystemExit("faltan los analizadores en este arbol")

    def preparar_config(dir_paso: pathlib.Path, rep, frec):
        """La derivada de un paso (sin barrido, el unico): (texto, informe, config,
        {tarea: (agente, modelo)}); corta si un agente de una tarea no esta."""
        try:
            texto, informe = escribir_config(
                a.origen, dir_paso / "opencode.jsonc", PUERTO, a.servido,
                a.muestreo, **{**opciones_historial(a), "repeticion": rep,
                               "frecuencia": frec})
        except VarianteMal as e:
            panel.anotar(str(e))
            raise
        config = json.loads(sin_comentarios(texto))
        agentes = {}
        for t in tareas:
            ag = getattr(t, "agente", None) or a.agente
            if ag not in (config.get("agent") or {}) and ag != a.agente:
                panel.anotar(f"agente       MAL la tarea {t.id} pide el agente {ag} "
                             f"y la config derivada no lo tiene "
                             f"({sorted(config.get('agent') or {})})")
                raise SystemExit(f"falta el agente {ag} en la config del dueno")
            agentes[t.id] = (ag, modelo_del_agente(config, ag))
        usados = sorted({x for x, _ in agentes.values()})
        panel.anotar(f"config       ok  {dir_paso / 'opencode.jsonc'} desde "
                     f"{a.origen}: {len(config['provider'])} proveedores, "
                     f"{len(config['agent'])} agentes, muestreo {a.muestreo}; "
                     f"agentes de las tareas {usados} -> "
                     f"{sorted({m for _, m in agentes.values()})}; quitados "
                     f"{len(informe['quitados'])}: "
                     f"{'; '.join(informe['quitados'])[:300]}")
        for f in filas_config(informe, dir_paso):
            panel.anotar(f)
        (dir_paso / "informe_config.json").write_text(
            json.dumps(informe, indent=2, ensure_ascii=False))
        return texto, informe, config, agentes

    def dir_de(paso) -> pathlib.Path:
        return carpeta / f"paso_r{paso[0]}_f{paso[1]}" if a.barrido else carpeta

    texto, informe, config, agentes = preparar_config(dir_de(pasos[0]), *pasos[0])
    modelo = agentes[tareas[0].id][1]

    import pruebas_q4
    from pruebas_q4 import Servidor, levantar, ultimo_error

    s = Servidor(a.url, panel)
    registro = carpeta / "servidor.log"
    proc = None
    try:
        if a.ya_arriba:
            if not s.arriba():
                raise SystemExit(f"--ya-arriba y no hay servidor en {a.url}")
            panel.vllm = f"ya arriba en {a.url}"
        else:
            if s.arriba():
                raise SystemExit(f"ya hay un servidor en {a.url}: --ya-arriba o "
                                 "bajarlo")
            llaves_q4.revisar_ram(panel)
            proc = levantar(a.modo, registro, s, a.carga,
                            tuple(getattr(a, "extra_engine", ()))
                            + extra_servidor(a.parser, a.reasoning_parser))
            llaves_q4.revisar(getattr(a, "llaves_engine", a), vars(pruebas_q4),
                              registro, panel, datos)
            if getattr(a, "engine", None) is not None:
                from evaluacion import servicio

                servicio.revisar_servicio(
                    a.url, registro, a.engine.resolve(),
                    servicio.ENGINE["max_len"], servicio.ENGINE["seqs"],
                    servicio.ENGINE["k"], panel)
        ids = modelos_servidos(a.url)
        panel.anotar(f"servido      {'ok ' if a.servido in ids else 'MAL'} {ids} "
                     f"(se pide {a.servido})")
        if a.servido not in ids:
            raise SystemExit(f"el servidor no sirve {a.servido}")
        panel.etapa("caja", 120)
        ok, detalle = sondear_red(carpeta, a.url, a.servido, datos)
        panel.anotar(f"caja red     {'ok ' if ok else 'MAL'} {detalle}")
        if not ok:
            raise SystemExit("la caja de las sesiones no aisla o no llega")
        bien_paso = None
        for k, paso in enumerate(pasos):
            dir_paso = dir_de(paso)
            if k:
                texto, informe, config, agentes = preparar_config(dir_paso, *paso)
            if a.barrido:
                panel.anotar(f"barrido      paso {k + 1}/{len(pasos)}: "
                             f"repetition_penalty {paso[0]}, frequency_penalty "
                             f"{paso[1]} (solo en la derivada {dir_paso})")
            t0, vs = time.time(), []
            for i, t in enumerate(tareas, 1):
                panel.etapa(f"sesion {i}/{len(tareas)} {t.id}", a.tope_sesion)
                ag, mod = agentes[t.id]
                v = correr_sesion(t, dir_paso, texto, a.url, ag, mod,
                                  a.tope_sesion, datos)
                vs.append(v)
                panel.anotar(fila_sesion(v))
            filas, bien = filas_total(vs, time.time() - t0, a.campo_pensamiento)
            filas_a, bien_a = filas_agentes(vs, config)
            if a.conjunto == "evaluacion":
                from evaluacion.opencode import bucles
                filas_a += bucles.filas_evaluacion(vs)
            for f in filas + filas_a:
                panel.anotar(f)
            bien = bien and bien_a
            (dir_paso / "resumen.json").write_text(json.dumps(
                {"fecha": time.strftime("%F %T"), "nombre": nombre,
                 "agente": a.agente, "modelo": modelo, "parser": a.parser,
                 "reasoning_parser": a.reasoning_parser, "muestreo": a.muestreo,
                 "historial": informe["historial"], "temperatura": a.temperatura,
                 "variante": a.variante, "presupuesto": a.presupuesto,
                 "presencia": sufijo_presencia(a)[3:] or None,
                 "repeticion": paso[0], "frecuencia": paso[1],
                 "conjunto": a.conjunto, "modelo_servido": a.modelo,
                 "origen": str(a.origen),
                 "sesiones": vs}, indent=2, ensure_ascii=False))
            panel.anotar(f"resultados   {dir_paso / 'sesiones'}; resumen "
                         f"{dir_paso / 'resumen.json'}")
            if a.barrido:
                panel.anotar(f"barrido      {'ok ' if bien else 'MAL'} paso "
                             f"r{paso[0]} f{paso[1]}: "
                             f"{sum(sesion_bien(v) for v in vs)}/{len(vs)} bien")
                if bien:
                    bien_paso = paso
                    break
        if a.barrido:
            panel.anotar(
                f"barrido      {'ok ' if bien_paso else 'MAL'} "
                + (f"primer paso con todo bien: repetition_penalty {bien_paso[0]}, "
                   f"frequency_penalty {bien_paso[1]} (aplicarlo en la config del "
                   "dueño es decisión del dueño: este script no la toca)"
                   if bien_paso else f"ningún paso de {len(pasos)} dejó todo bien"))
            bien = bien_paso is not None
        if not bien:
            raise SystemExit("alguna sesion MAL o alguna llamada rota")
    except BaseException as e:
        motivo = (str(e).strip().splitlines() or [type(e).__name__])[0]
        panel.anotar(f"fallo        MAL {motivo[:120]}"
                     + (f" | servidor: {ultimo_error(registro)}" if proc else ""))
        raise
    finally:
        if proc is not None:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)


def opciones_historial(a) -> dict:
    return {"historial": a.pensamiento_historial == "si",
            "campo": a.campo_pensamiento, "paquete": a.paquete,
            "temperatura": a.temperatura, "presupuesto": a.presupuesto == "si",
            "variante": a.variante, "presencia": a.presencia,
            "repeticion": getattr(a, "repeticion", None),
            "frecuencia": getattr(a, "frecuencia", None)}


def barrido_pasos(texto: str) -> list[tuple[float, float]]:
    """``--barrido "1.05:0.14,1.05:0.13,..."`` -> [(repetition_penalty,
    frequency_penalty)] en orden; corta con un paso mal escrito, fuera de rango
    (repeticion en [1, 2], frecuencia en [-2, 2]) o repetido."""
    pasos: list[tuple[float, float]] = []
    for crudo in texto.split(","):
        try:
            r, f = (float(x) for x in crudo.strip().split(":"))
        except ValueError:
            raise SystemExit(f"--barrido: paso {crudo!r}, se espera REP:FREC") from None
        if not (1.0 <= r <= 2.0 and -2.0 <= f <= 2.0):
            raise SystemExit(f"--barrido: paso {crudo!r} fuera de rango")
        if (r, f) in pasos:
            raise SystemExit(f"--barrido: paso {crudo!r} repetido")
        pasos.append((r, f))
    if not pasos:
        raise SystemExit("--barrido sin pasos")
    return pasos


def sufijo_presencia(a) -> str:
    """``+ppX`` con la presencia de los perfiles con pensamiento (la de defecto
    tambien, para no mezclar con las carpetas de antes de DECISIONES 51)."""
    if a.presencia is None and a.muestreo == "ficha":
        return ""
    return f"+pp{PRESENCIA_PENSANDO if a.presencia is None else a.presencia}"


def filas_config(informe: dict, carpeta: pathlib.Path) -> list[str]:
    """Las filas de la derivada despues de ``config``/``escribir_config``."""
    filas = [*filas_mapeo(informe), *filas_muestreo(informe),
             *filas_presupuesto(informe), fila_config_historial(informe),
             fila_variante(informe)]
    if (informe.get("variante") or {}).get("nombre") == "q4":
        filas.append(f"variante diff ok  {carpeta / 'variante.diff'}")
    return filas


def fila_config_historial(informe: dict) -> str:
    h = informe["historial"]
    con = sum(1 for m in informe["mapeo"] if m["enviado"][0])
    return (f"config hist  ok  pensamiento en el historial "
            f"{'si' if h['si'] else 'no'}: interleaved {{field: {h['campo']}}} en "
            f"{con if h['si'] else 0} modelos con pensamiento; paquete {h['paquete']}")


def juzgar_carpeta(carpeta: pathlib.Path, campo: str = CAMPO_PENSAMIENTO) -> None:
    """Vuelve a juzgar las sesiones de ``carpeta`` (la de ``correr``) e imprime las
    filas con ``fila ``; no corre opencode ni verifica las tareas otra vez."""
    vs = []
    for s in sorted((carpeta / "sesiones").iterdir()):
        previo = s / "veredicto.json"
        if not previo.is_file():
            continue
        v = json.loads(previo.read_text())
        v.update(J.juzgar(leer_jsonl(s / "events.jsonl"),
                          leer_jsonl(s / "pedidos.jsonl"), id_control()))
        previo.write_text(json.dumps(v, indent=2, ensure_ascii=False))
        vs.append(v)
        print("fila " + fila_sesion(v), flush=True)
    if not vs:
        raise SystemExit(f"sin sesiones en {carpeta / 'sesiones'}")
    filas, bien = filas_total(vs, sum(v["segundos"] for v in vs), campo)
    filas_a, bien_a = filas_agentes(vs, leer_config_carpeta(carpeta))
    for f in filas + filas_a:
        print("fila " + f, flush=True)
    if not (bien and bien_a):
        raise SystemExit("alguna sesion MAL o alguna llamada rota")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    c = sub.add_parser("config", help="escribe la config derivada")
    c.add_argument("nombre")
    for p in (c,):
        p.add_argument("--origen", type=pathlib.Path, default=ORIGEN)
        p.add_argument("--puerto", type=int, default=PUERTO)
    m = sub.add_parser("correr", help="sesiones de opencode contra el servidor")
    m.add_argument("modo", help="base o dflash, como pruebas_q4.py")
    m.add_argument("--nombre", help="carpeta en datos/t/opencode (por defecto la "
                   "configuracion de llaves + parser)")
    m.add_argument("--origen", type=pathlib.Path, default=ORIGEN)
    m.add_argument("--url", default=f"http://127.0.0.1:{PUERTO}")
    m.add_argument("--ya-arriba", action="store_true",
                   help="no levantar: usar el servidor que ya esta en --url")
    m.add_argument("--parser", choices=PARSERS, default="qwen4")
    m.add_argument("--reasoning-parser", choices=REASONING, default="qwen4")
    m.add_argument("--agente", default="build")
    m.add_argument("--tareas", help="ids con coma (por defecto todas)")
    m.add_argument("--tope-sesion", type=float, default=TOPE_SESION)
    m.add_argument("--carga", type=float, default=420, help="tope para levantar (s)")
    m.add_argument("--fondo", action="store_true")
    m.add_argument("--conjunto", choices=("q4", "evaluacion"), default="q4",
                   help="evaluacion: las tareas de evaluacion/opencode (RPG de "
                   "consola y bateria anti-bucle, cada una con su agente)")
    m.add_argument("--engine", type=pathlib.Path, metavar="CARPETA",
                   help="sirve CARPETA (la servible, como la del repo HF) con la "
                   "configuracion del engine (evaluacion/servicio.py): solo modo "
                   "dflash, sin llaves ni --modelo")
    m.add_argument("--barrido", metavar="REP:FREC,...",
                   help="corre las tareas con cada par de repetition_penalty y "
                   "frequency_penalty (solo en la derivada) y para en el primero "
                   "con todo bien")
    for p in (c, m):
        p.add_argument("--repeticion", type=float,
                       help="repetition_penalty de los perfiles con pensamiento "
                       "(solo en la derivada; por defecto el del dueño)")
        p.add_argument("--frecuencia", type=float,
                       help="frequency_penalty de los perfiles con pensamiento "
                       "(solo en la derivada; por defecto el del dueño)")
        p.add_argument("--servido", default=SERVIDO, help="--served-model-name")
        p.add_argument("--muestreo", choices=MUESTREOS, default="dueño")
        p.add_argument("--pensamiento-historial", choices=("si", "no"),
                       default="si", help="interleaved en los modelos con "
                       "pensamiento: opencode reenvia el pensamiento previo")
        p.add_argument("--paquete", choices=PAQUETES, default=PAQUETE,
                       help="npm de los proveedores de la derivada")
        p.add_argument("--temperatura", type=float,
                       help="pisa solo temperature en los perfiles con "
                       "pensamiento (lo demas del muestreo queda)")
        p.add_argument("--presencia", type=float,
                       help="presence_penalty de los perfiles con pensamiento "
                       f"(por defecto {PRESENCIA_PENSANDO}, salvo con --muestreo "
                       "ficha; 0 vuelve al de antes)")
        p.add_argument("--presupuesto", choices=("si", "no"), default="si",
                       help="el thinking_token_budget del dueño viaja en los "
                       "perfiles con pensamiento")
        p.add_argument("--variante", choices=VARIANTES, default="dueño",
                       help="q4: la derivada con los prompts y permisos de "
                       "opencode_variante.py (deja variante.diff)")
    j = sub.add_parser("juzgar", help="vuelve a juzgar una carpeta de sesiones")
    j.add_argument("carpeta", type=pathlib.Path)
    for p in (c, m, j):
        p.add_argument("--campo-pensamiento", choices=CAMPOS,
                       default=CAMPO_PENSAMIENTO)
    import llaves_q4

    llaves_q4.agregar(m)
    a = ap.parse_args()
    if getattr(a, "muestreo", None) == "dueno":
        a.muestreo = "dueño"
    datos = candado_gpu.datos()
    if a.que == "config":
        destino = datos / "t" / "opencode" / a.nombre / "opencode.jsonc"
        try:
            texto, informe = escribir_config(a.origen, destino, a.puerto, a.servido,
                                             a.muestreo, **opciones_historial(a))
        except VarianteMal as e:
            print(f"fila {e}", flush=True)
            raise
        print(f"fila config       ok  {destino} ({len(texto)} bytes, modo 600); "
              f"quitados: {'; '.join(informe['quitados'])}")
        for f in filas_config(informe, destino.parent):
            print("fila " + f)
        return
    if a.que == "juzgar":
        juzgar_carpeta(a.carpeta, a.campo_pensamiento)
        return
    if a.modo not in ("base", "dflash"):
        raise SystemExit("correr: el modo es base o dflash")
    if os.environ.get("Q4_LANZAR_FONDO") == "1":
        raise SystemExit("correr va con su propio --fondo, no por lanzar_q4.py "
                         "herramienta")
    if a.engine is not None:
        if (a.modo != "dflash" or getattr(a, "modelo", None) or a.ya_arriba
                or llaves_q4.prendidas(a) or getattr(a, "candidata", False)
                or getattr(a, "llaves_candidata", False)):
            raise SystemExit("--engine va solo con el modo dflash, sin llaves, sin "
                             "--modelo y sin --ya-arriba: arma las del engine")
        if not a.engine.is_dir():
            raise SystemExit(f"--engine {a.engine}: no es una carpeta")
    else:
        llaves_q4.aplicar_candidata(a, datos)
    nombre = a.nombre or (llaves_q4.configuracion(a) + f"+{a.parser}"
                          + ("" if a.engine is None
                             else f"+engine_{a.engine.resolve().name}")
                          + ("" if a.muestreo == "dueño" else f"+{a.muestreo}")
                          + ("" if a.temperatura is None
                             else f"+t{a.temperatura}")
                          + sufijo_presencia(a)
                          + ("" if a.variante == "dueño" else f"+v{a.variante}")
                          + ("" if a.presupuesto == "si" else "+sinpres")
                          + ("" if a.conjunto == "q4" else f"+{a.conjunto}")
                          + ("" if a.repeticion is None else f"+rep{a.repeticion}")
                          + ("" if a.frecuencia is None else f"+frec{a.frecuencia}")
                          + ("+barrido" if a.barrido else ""))
    if a.barrido and (a.repeticion is not None or a.frecuencia is not None):
        raise SystemExit("--barrido no va con --repeticion/--frecuencia")
    if a.barrido:
        barrido_pasos(a.barrido)
    registro = datos / "t" / "opencode" / nombre / f"avance_{nombre}.log"
    registro.parent.mkdir(parents=True, exist_ok=True)
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    al_fondo(registro)
    panel = Panel(f"opencode-{nombre}", registro)
    try:
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        if not a.ya_arriba:
            llaves_q4.revisar_vllm(panel)
        espera = candado_gpu.espera_de_cola()
        if candado_gpu.tomar_en_panel(panel, f"opencode_q4 {nombre}", espera):
            llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        if not a.ya_arriba:
            candado_gpu.revisar_placas(panel, espera=min(espera, 120))
        if a.engine is not None:
            from evaluacion import servicio

            a.llaves_engine, a.extra_engine = servicio.preparar(
                a.engine.resolve(), datos, servicio.ENGINE["max_len"],
                servicio.ENGINE["seqs"])
            panel.anotar(f"engine       ok  {a.engine.resolve()} con la "
                         f"configuracion del engine: "
                         f"{llaves_q4.configuracion(a.llaves_engine)}; quitadas "
                         f"{a.llaves_engine.quitadas}; {' '.join(a.extra_engine)}")
        else:
            llaves_q4.prender(a, ya_arriba=a.ya_arriba, datos=datos)
        correr(a, datos, panel, nombre)
    finally:
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
