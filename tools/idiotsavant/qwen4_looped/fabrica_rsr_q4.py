"""Reescritura con plan (RSR, arXiv 2610.02826) sobre la fábrica, con el Qwen4 local en
todos los papeles.

    fabrica_rsr_q4.py todo NOMBRE --corridas DIR... [-k 4] [-m 4] \\
        [opciones de servidor de fabrica_correr_q4.py: base, --ya-arriba...] --fondo
    fabrica_rsr_q4.py ETAPA NOMBRE ...        (descubrir planificar revisar
                                               reejecutar exportar)
    lanzar_q4.py herramienta fabrica_rsr --fondo -- descubrir NOMBRE --corridas DIR...
    lanzar_q4.py herramienta fabrica_rsr --fondo -- exportar NOMBRE
    lanzar_q4.py herramienta fabrica_rsr --fondo -- estimar --tareas 100 -k 2 -m 2 \\
        --rondas 3

Estado en ``datos/t/fabrica/rsr/NOMBRE/``; cada etapa salta lo que ya está hecho (cada
archivo se escribe entero o no se escribe), así que se reanuda donde se cortó.

1. ``descubrir`` (CPU): lee las corridas de fabrica_correr_q4.py (``--corridas``,
   con su ``tareas.json`` y ``juicio.json`` por intento, de cualquier arnés) y elige
   por tarea la fuente: el intento resuelto con menos pedidos, tokens e id. Deja
   ``descubrir.json`` y la fila de MEDICIÓN DEL ARNÉS: por tarea, si la resolvió
   algún intento ``normal``, alguno ``reintento`` o ambos, y en qué ronda.
2. ``planificar`` (servidor): por tarea con fuente, ``-k`` planes pedidos
   directamente al servidor (``/v1/chat/completions``, no por opencode) con el prompt
   versionado ``fabrica_rsr/plan_v1.md``: el enunciado público (el prompt del arnés
   normal), la lista de herramientas y la entrada compacta del intento fuente
   (``entrada_compacta``: acciones y observaciones de cada agente, sin los mensajes
   de control del arnés ni la guía privada, cada observación cortada a
   ``--tope-observacion`` caracteres y el total a ``--tope-entrada``). Plan = un
   objeto JSON con ``final_state``, ``milestones``, ``checks``, ``recovery`` y
   ``pitfalls``. ``planes/TAREA/pNN.json``.
3. ``revisar``: primero controles deterministas (``revisar_determinista``):
   esquema; tramos de ``--umbral`` caracteres (espacios colapsados) comunes con lo
   que agrega el parche que resolvió o el parche de referencia (del estado del
   agente al de control: trae también las pruebas ocultas), salvo lo que ya dice el
   enunciado; nombres de pruebas ocultas o de sus archivos; herramientas que no
   existen (``use the X tool``, ```X` tool``). Si pasa, el modelo como revisor con
   ``fabrica_rsr/revisor_v1.md``, que ve SOLO el enunciado y el plan y contesta
   ``{"verdict": "ok"|"leak", "reason": ...}``; cualquier otra respuesta (texto de
   más, claves de más o de menos, otro veredicto) rechaza el plan.
   ``revision/TAREA/pNN.json``.
4. ``reejecutar`` (servidor): por plan aceptado, ``-m`` intentos con el arnés
   ``guiado`` (el normal con el plan como guía privada, estado limpio, temperatura
   del perfil), juzgados; ``reejecucion/intentos/TAREA/pNN-rMM``. Se aceptan los que
   resuelve el juez.
5. ``exportar`` (CPU): fabrica_exportar_q4.py sobre ``reejecucion`` (solo
   ``guiado``; hasta k·m por tarea), que saca la guía, descarta la trayectoria si el
   texto visible o las llamadas citan el plan y cuenta las citas en el razonamiento.

Filas ``fila fabrica rsr ETAPA ...`` con tareas, corridas, resueltas, planes
generados y aceptados, reejecuciones aceptadas y horas de servidor (las llamadas de
``llamadas.jsonl`` más los segundos de los intentos).

``estimar`` (CPU): corridas y horas de servidor de una vuelta, con los segundos por
sesión de las corridas reales de opencode_q4.py en ``datos/t/opencode/*/resumen.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import fabrica_correr_q4 as FC  # noqa: E402
import fabrica_exportar_q4 as FE  # noqa: E402
import fabrica_tareas_q4 as FT  # noqa: E402
from opencode_red import cabecera_clave, leer_jsonl  # noqa: E402

AQUI = pathlib.Path(__file__).resolve().parent
PROMPT_PLAN = AQUI / "fabrica_rsr" / "plan_v1.md"
PROMPT_REVISOR = AQUI / "fabrica_rsr" / "revisor_v1.md"
CLAVES_PLAN = ("final_state", "milestones", "checks", "recovery", "pitfalls")
K = 4
M = 4
UMBRAL = 40
TOPE_OBSERVACION = 1500
TOPE_ENTRADA = 60000
TOPE_PEDIDO = 900.0
MIN_NOMBRE = 6
MUESTREO_PLAN = {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "max_tokens": 4096}
MUESTREO_REVISOR = {"temperature": 0.3, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                    "max_tokens": 2048}
ETAPAS = ("descubrir", "planificar", "revisar", "reejecutar", "exportar")


# ------------------------------------------------------------ disco

def escribir_json(ruta: pathlib.Path, dato) -> None:
    """Entero o nada: se escribe al lado y se renombra."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_text(json.dumps(dato, indent=1, ensure_ascii=False, sort_keys=True)
                   + "\n", encoding="utf-8")
    os.replace(tmp, ruta)


def leer_json(ruta: pathlib.Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def sha_texto(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


# ------------------------------------------------------------ servidor

class Cliente:
    """Pedidos directos a ``/v1/chat/completions`` (sin streaming); cada uno queda en
    ``llamadas.jsonl`` con su etapa y segundos."""

    def __init__(self, url: str, servido: str, registro: pathlib.Path,
                 pensar: bool = True, tope: float = TOPE_PEDIDO) -> None:
        self.url = url.rstrip("/")
        self.servido = servido
        self.registro = registro
        self.pensar = pensar
        self.tope = tope

    def pedir(self, etapa: str, prompt: str, muestreo: dict, semilla: int) -> dict:
        cuerpo = {"model": self.servido, "stream": False, "seed": semilla,
                  "messages": [{"role": "user", "content": prompt}],
                  "chat_template_kwargs": {"enable_thinking": self.pensar},
                  **muestreo}
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions", json.dumps(cuerpo).encode(),
            {"Content-Type": "application/json",
             "Authorization": "Bearer fabrica-local", **cabecera_clave()})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.tope) as r:
                resp = json.loads(r.read())
            error = None
        except (urllib.error.URLError, OSError, ValueError) as e:
            resp, error = {}, f"{type(e).__name__}: {e}"
        seg = time.time() - t0
        msg = ((resp.get("choices") or [{}])[0].get("message") or {})
        fila = {"etapa": etapa, "segundos": round(seg, 3), "semilla": semilla,
                "error": error, "usage": resp.get("usage")}
        self.registro.parent.mkdir(parents=True, exist_ok=True)
        with open(self.registro, "a", encoding="utf-8") as f:
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")
        if error:
            raise RuntimeError(f"servidor: {error}")
        return {"content": msg.get("content") or "",
                "reasoning": msg.get("reasoning") or msg.get("reasoning_content")
                or "", "segundos": seg, "usage": resp.get("usage")}


def objeto_json(texto: str) -> dict:
    """Un objeto JSON y nada más (se admite un solo cerco ```json alrededor).
    ``ValueError`` si no."""
    t = texto.strip()
    m = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", t, re.S)
    if m:
        t = m.group(1).strip()
    v = json.loads(t)
    if not isinstance(v, dict):
        raise ValueError("no es un objeto")
    return v


# ------------------------------------------------------------ descubrir

def _intentos(corrida: pathlib.Path) -> list[dict]:
    out = []
    for d in sorted((corrida / "intentos").glob("*/*")):
        if (d / "intento.json").is_file() and (d / "juicio.json").is_file():
            out.append({"dir": d, "info": leer_json(d / "intento.json"),
                        "juicio": leer_json(d / "juicio.json")})
    return out


def descubrir(base: pathlib.Path, corridas: list[pathlib.Path]) -> dict:
    tareas: dict[str, dict] = {}
    defs: dict[str, dict] = {}
    for c in corridas:
        if (c / "tareas.json").is_file():
            for t in FT.cargar(c / "tareas.json"):
                defs.setdefault(t["id"], t)
        for x in _intentos(c):
            i, j = x["info"], x["juicio"]
            e = tareas.setdefault(i["tarea"], {"normal": None, "reintento": None,
                                               "ronda_reintento": None,
                                               "intentos": 0, "fuentes": []})
            e["intentos"] += 1
            arnes = i.get("arnes", "normal")
            ok = bool(j.get("resuelta"))
            if arnes in ("normal", "reintento"):
                e[arnes] = bool(e[arnes]) or ok
            if arnes == "reintento" and ok:
                r = i.get("ronda_resuelta")
                if r and (e["ronda_reintento"] is None or r < e["ronda_reintento"]):
                    e["ronda_reintento"] = r
            if ok and i.get("codigo") == 0:
                e["fuentes"].append({
                    "dir": str(x["dir"]), "corrida": c.name, "intento": i["intento"],
                    "arnes": arnes, "pedidos": i.get("pedidos", 0),
                    "tokens": i.get("tokens_generados", 0),
                    "segundos": i.get("segundos", 0)})
    for tid, e in tareas.items():
        e["fuentes"].sort(key=lambda f: (f["pedidos"], f["tokens"], f["corrida"],
                                         f["intento"]))
        e["fuente"] = e["fuentes"][0] if e["fuentes"] and tid in defs else None
    estado = {"corridas": [str(c) for c in corridas],
              "tareas": dict(sorted(tareas.items())),
              "definiciones": dict(sorted(defs.items())),
              "segundos_corridas": round(sum(f["segundos"] for e in tareas.values()
                                             for f in e["fuentes"]), 1)}
    escribir_json(base / "descubrir.json", estado)
    return estado


def medicion(estado: dict) -> dict:
    ts = estado["tareas"].values()
    con_n = [e for e in ts if e["normal"] is not None]
    con_r = [e for e in ts if e["reintento"] is not None]
    ambas = [e for e in ts if e["normal"] is not None and e["reintento"] is not None]
    return {"tareas": len(estado["tareas"]),
            "normal": f"{sum(bool(e['normal']) for e in con_n)}/{len(con_n)}",
            "reintento": f"{sum(bool(e['reintento']) for e in con_r)}/{len(con_r)}",
            "ambos_probados": len(ambas),
            "ambos_resuelta": sum(bool(e["normal"]) and bool(e["reintento"])
                                  for e in ambas),
            "solo_reintento": sum(not e["normal"] and bool(e["reintento"])
                                  for e in ambas),
            "solo_normal": sum(bool(e["normal"]) and not e["reintento"]
                               for e in ambas),
            "reintento_en_ronda_1": sum(e["ronda_reintento"] == 1 for e in con_r),
            "reintento_despues": sum((e["ronda_reintento"] or 0) > 1 for e in con_r)}


def filas_descubrir(estado: dict) -> list[str]:
    m = medicion(estado)
    con_fuente = sum(e["fuente"] is not None for e in estado["tareas"].values())
    return [
        f"fila fabrica rsr descubrir {'ok ' if con_fuente else 'MAL'} "
        f"{len(estado['corridas'])} corridas, {m['tareas']} tareas, "
        f"{sum(e['intentos'] for e in estado['tareas'].values())} intentos; "
        f"resueltas con fuente {con_fuente}; horas de servidor de las corridas "
        f"{estado['segundos_corridas'] / 3600:.2f} (de los resueltos)",
        f"fila fabrica rsr medicion del arnés: resueltas con normal {m['normal']}, "
        f"con reintento {m['reintento']}; con los dos probados {m['ambos_probados']}:"
        f" ambos {m['ambos_resuelta']}, solo reintento {m['solo_reintento']}, solo "
        f"normal {m['solo_normal']}; reintento resolvió en la ronda 1 "
        f"{m['reintento_en_ronda_1']}, en una ronda posterior "
        f"{m['reintento_despues']}",
    ]


# ------------------------------------------------------------ entrada compacta

def _corto(texto: str, tope: int) -> str:
    texto = texto if isinstance(texto, str) else json.dumps(texto,
                                                           ensure_ascii=False)
    if len(texto) <= tope:
        return texto
    return texto[:tope] + f" [... {len(texto) - tope} chars cut]"


def entrada_compacta(carpeta: pathlib.Path, tope_obs: int = TOPE_OBSERVACION,
                     tope: int = TOPE_ENTRADA) -> tuple[str, list[str]]:
    """(log compacto, nombres de herramientas) del intento de ``carpeta``: por
    agente, sus acciones (texto visible y llamadas) y observaciones (resultados),
    sin el sistema ni el primer mensaje del usuario, sin los mensajes de control del
    arnés ni la guía privada; sin el razonamiento."""
    info = leer_json(carpeta / "intento.json")
    control = info.get("control_arnes") or []
    cs, _ = FE.cadenas(leer_jsonl(carpeta / "pedidos.jsonl"))
    partes, herramientas = [], set()
    for n, c in enumerate(cs):
        ultimo = c["filas"][-1]
        for h in ultimo["pedido"].get("tools") or []:
            herramientas.add((h.get("function") or {}).get("name", ""))
        msgs = list(ultimo["pedido"].get("messages") or [])
        msgs.append(FE.mensaje_respuesta(ultimo.get("respuesta") or {}))
        try:
            msgs, _ = FE.quitar_guia(msgs)
        except ValueError:
            continue
        primero = next((i for i, m in enumerate(msgs) if m.get("role") == "user"),
                       0)
        partes.append(f"## {'Main agent' if n == 0 else f'Subagent {n}'}")
        if n:
            partes.append("Assigned: " + _corto(msgs[primero].get("content") or "",
                                                tope_obs))
        for m in msgs[primero + 1:]:
            if FE.es_control(m, control):
                continue
            if m.get("role") == "assistant":
                if (m.get("content") or "").strip():
                    partes.append("SAY: " + _corto(m["content"].strip(), tope_obs))
                for tc in m.get("tool_calls") or []:
                    f = tc.get("function") or {}
                    partes.append(f"ACTION {f.get('name')}: "
                                  + _corto(f.get("arguments") or "", tope_obs))
            elif m.get("role") == "tool":
                partes.append("OBSERVATION: " + _corto(m.get("content") or "",
                                                       tope_obs))
            elif m.get("role") == "user":
                partes.append("USER: " + _corto(m.get("content") or "", tope_obs))
    log = "\n".join(partes)
    if len(log) > tope:
        cab = tope // 3
        log = (log[:cab] + f"\n[... {len(log) - tope} chars of the log cut ...]\n"
               + log[len(log) - (tope - cab):])
    return log, sorted(h for h in herramientas if h)


def prompt_plan(t: dict, log: str, herramientas: list[str]) -> str:
    return (PROMPT_PLAN.read_text(encoding="utf-8")
            .replace("{{TOOLS}}", ", ".join(herramientas) or "(none)")
            .replace("{{TASK}}", FC.Arnes().prompt(t))
            .replace("{{LOG}}", log))


def revisar_esquema(plan) -> list[str]:
    if not isinstance(plan, dict):
        return ["no es un objeto"]
    malos = []
    if set(plan) != set(CLAVES_PLAN):
        malos.append(f"claves {sorted(plan)}")
    if not isinstance(plan.get("final_state"), str) or not plan["final_state"].strip():
        malos.append("final_state vacío o no es texto")
    for k in CLAVES_PLAN[1:]:
        v = plan.get(k)
        if not isinstance(v, list) or not v or not all(
                isinstance(x, str) and x.strip() for x in v):
            malos.append(f"{k} no es una lista de textos")
    return malos


def texto_plan(plan: dict) -> str:
    """El plan como guía (lo que ve el agente guiado)."""
    def lista(k, numerada=False):
        return "\n".join((f"{i}. " if numerada else "- ") + x
                         for i, x in enumerate(plan[k], 1))
    return ("Private notes for this task (a plan, not a solution).\n"
            f"Final state: {plan['final_state']}\n"
            f"Milestones:\n{lista('milestones', True)}\n"
            f"Checks:\n{lista('checks')}\n"
            f"Recovery:\n{lista('recovery')}\n"
            f"Pitfalls:\n{lista('pitfalls')}")


def planificar(base: pathlib.Path, cliente: Cliente, k: int = K,
               semilla: int = FC.SEMILLA, tope_obs: int = TOPE_OBSERVACION,
               tope: int = TOPE_ENTRADA) -> dict:
    estado = leer_json(base / "descubrir.json")
    cuenta = {"tareas": 0, "generados": 0, "ya_estaban": 0, "validos": 0}
    plantilla = sha_texto(PROMPT_PLAN.read_text(encoding="utf-8"))
    for tid, e in estado["tareas"].items():
        if not e.get("fuente"):
            continue
        cuenta["tareas"] += 1
        t = estado["definiciones"][tid]
        fuente = pathlib.Path(e["fuente"]["dir"])
        log, herramientas = entrada_compacta(fuente, tope_obs, tope)
        prompt = prompt_plan(t, log, herramientas)
        for i in range(k):
            ruta = base / "planes" / tid / f"p{i:02d}.json"
            if ruta.is_file():
                cuenta["ya_estaban"] += 1
                cuenta["validos"] += leer_json(ruta)["plan"] is not None
                continue
            s = semilla + 1000 * i + int(sha_texto(tid)[:6], 16) % 997
            r = cliente.pedir("planificar", prompt, MUESTREO_PLAN, s)
            try:
                plan = objeto_json(r["content"])
                error = None
            except ValueError as ex:
                plan, error = None, f"no es JSON: {ex}"
            escribir_json(ruta, {
                "tarea": tid, "plan_id": f"{tid}/p{i:02d}", "k": i, "semilla": s,
                "fuente": e["fuente"], "prompt_sha": plantilla,
                "entrada_sha": sha_texto(prompt), "herramientas": herramientas,
                "crudo": r["content"], "plan": plan, "error": error,
                "segundos": round(r["segundos"], 3), "usage": r["usage"]})
            cuenta["generados"] += 1
            cuenta["validos"] += plan is not None
    return cuenta


# ------------------------------------------------------------ revisar

def _agregadas(diff: str) -> str:
    return "\n".join(ln[1:] for ln in diff.splitlines()
                     if ln.startswith("+") and not ln.startswith("+++"))


def parche_referencia(t: dict, trabajo: pathlib.Path,
                      imagenes: pathlib.Path | None = None) -> str:
    """``git diff`` del estado del agente al de control (la solución de referencia
    y las pruebas que el agente no ve)."""
    a, c = trabajo / "agente", trabajo / "control"
    FT.armar_estado(t, a, "agente", imagenes)
    FT.armar_estado(t, c, "control", imagenes)
    for p in a.iterdir():
        if p.name != ".git":
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    for p in c.iterdir():
        if p.name != ".git":
            if p.is_dir() and not p.is_symlink():
                shutil.copytree(p, a / p.name, symlinks=True)
            else:
                shutil.copy2(p, a / p.name, follow_symlinks=False)
    FT.git_seguro(["add", "-A"], a)
    return FT.git_seguro(["diff", "--cached", "--no-color", "--no-renames", "HEAD"],
                         a).stdout.decode("utf-8", errors="replace")


def pruebas_ocultas(t: dict) -> list[str]:
    """Nombres de pruebas y archivos que el agente no ve."""
    ocultos = set(t.get("ocultar") or []) | set(t.get("pruebas_juez") or {})
    out = set(ocultos)
    for n in t.get("debe_pasar") or []:
        if "::" in n:
            ruta = n.split("::")[0]
            if ruta in ocultos:
                out.add(re.sub(r"\[.*\]$", "", n.split("::")[-1]))
        elif ocultos:
            out.add(n)
    return sorted(x for x in out if len(x) >= MIN_NOMBRE)


_HERR = (re.compile(r"`([A-Za-z_][\w.-]*)`\s+tool\b"),
         re.compile(r"\b(?:use|call|run|invoke)\s+(?:the\s+)?`?([A-Za-z_][\w-]*)`?"
                    r"\s+tool\b", re.I))


def herramientas_nombradas(texto: str) -> set[str]:
    return {m.group(1) for r in _HERR for m in r.finditer(texto)}


def revisar_determinista(plan, t: dict, parche_resuelto: str, referencia: str,
                         herramientas: list[str], umbral: int = UMBRAL) -> dict:
    motivos = revisar_esquema(plan)
    if motivos:
        return {"ok": False, "motivos": ["esquema: " + m for m in motivos]}
    texto = texto_plan(plan)
    enunciado = FC.Arnes().prompt(t)
    fugas = FE.tramos_comunes(texto, [_agregadas(parche_resuelto),
                                      _agregadas(referencia)], umbral, enunciado)
    if fugas:
        motivos.append(f"tramos del parche o de las pruebas ocultas: {len(fugas)}")
    nombres = [n for n in pruebas_ocultas(t) if n in texto and n not in enunciado]
    if nombres:
        motivos.append(f"nombra pruebas ocultas: {nombres}")
    validas = {h.lower() for h in herramientas} | set(FE.DELEGAR)
    raras = sorted(h for h in herramientas_nombradas(texto)
                   if h.lower() not in validas)
    if raras:
        motivos.append(f"herramientas que no existen: {raras}")
    return {"ok": not motivos, "motivos": motivos, "fugas": fugas[:5],
            "nombres": nombres, "herramientas_raras": raras}


def veredicto_revisor(texto: str) -> tuple[bool, str]:
    """(aceptado, motivo) de la respuesta del revisor, con parseo estricto."""
    try:
        v = objeto_json(texto)
    except ValueError as e:
        return False, f"revisor_invalido: {e}"
    if set(v) != {"verdict", "reason"} or v["verdict"] not in ("ok", "leak") \
            or not isinstance(v["reason"], str):
        return False, f"revisor_invalido: {sorted(v)} {v.get('verdict')!r}"
    return v["verdict"] == "ok", f"revisor {v['verdict']}: {v['reason'][:200]}"


def prompt_revisor(t: dict, plan: dict) -> str:
    return (PROMPT_REVISOR.read_text(encoding="utf-8")
            .replace("{{TASK}}", FC.Arnes().prompt(t))
            .replace("{{PLAN}}", json.dumps(plan, indent=1, ensure_ascii=False)))


def revisar(base: pathlib.Path, cliente: Cliente | None, umbral: int = UMBRAL,
            imagenes: pathlib.Path | None = None, semilla: int = FC.SEMILLA
            ) -> dict:
    """Revisa los planes; ``cliente`` None corta antes del revisor (solo para
    probar los controles deterministas: un plan sin revisor no se acepta)."""
    estado = leer_json(base / "descubrir.json")
    cuenta = {"planes": 0, "ya_estaban": 0, "rechazo_determinista": 0,
              "rechazo_revisor": 0, "aceptados": 0}
    plantilla = sha_texto(PROMPT_REVISOR.read_text(encoding="utf-8"))
    for ruta in sorted((base / "planes").glob("*/p*.json")):
        p = leer_json(ruta)
        cuenta["planes"] += 1
        destino = base / "revision" / p["tarea"] / ruta.name
        if destino.is_file():
            r = leer_json(destino)
            cuenta["ya_estaban"] += 1
        else:
            t = estado["definiciones"][p["tarea"]]
            ref = base / "referencia" / f"{p['tarea']}.diff"
            if not ref.is_file():
                with tempfile.TemporaryDirectory(dir=base) as tmp:
                    ref.parent.mkdir(parents=True, exist_ok=True)
                    ref.write_text(parche_referencia(t, pathlib.Path(tmp), imagenes),
                                   encoding="utf-8")
            resuelto = (pathlib.Path(p["fuente"]["dir"]) / "parche.diff")
            det = revisar_determinista(
                p["plan"], t, resuelto.read_text(encoding="utf-8")
                if resuelto.is_file() else "", ref.read_text(encoding="utf-8"),
                p["herramientas"], umbral)
            r = {"plan_id": p["plan_id"], "tarea": p["tarea"], "determinista": det,
                 "umbral": umbral, "revisor": None, "aceptado": False,
                 "prompt_sha": plantilla}
            if det["ok"] and cliente is not None:
                resp = cliente.pedir("revisar", prompt_revisor(t, p["plan"]),
                                     MUESTREO_REVISOR, semilla + p["k"])
                ok, motivo = veredicto_revisor(resp["content"])
                r["revisor"] = {"crudo": resp["content"], "aceptado": ok,
                                "motivo": motivo,
                                "segundos": round(resp["segundos"], 3)}
                r["aceptado"] = ok
            if det["ok"] and cliente is None:
                continue
            escribir_json(destino, r)
        if r["aceptado"]:
            cuenta["aceptados"] += 1
        elif not r["determinista"]["ok"]:
            cuenta["rechazo_determinista"] += 1
        else:
            cuenta["rechazo_revisor"] += 1
    return cuenta


# ------------------------------------------------------------ reejecutar

def reejecutar(base: pathlib.Path, config: dict, url: str, p: FC.Parametros,
               m: int, modelo: str, imagenes: pathlib.Path | None = None,
               datos: pathlib.Path | None = None, panel=None) -> dict:
    estado = leer_json(base / "descubrir.json")
    corrida = base / "reejecucion"
    FT.escribir(list(estado["definiciones"].values()), corrida / "tareas.json")
    cuenta = {"planes": 0, "corridas": 0, "ya_estaban": 0, "resueltas": 0,
              "segundos": 0.0}
    for ruta in sorted((base / "revision").glob("*/p*.json")):
        r = leer_json(ruta)
        if not r["aceptado"]:
            continue
        plan = leer_json(base / "planes" / r["tarea"] / ruta.name)
        t = estado["definiciones"][r["tarea"]]
        cuenta["planes"] += 1
        for j in range(m):
            dest = corrida / "intentos" / r["tarea"] / f"{ruta.stem}-r{j:02d}"
            if (dest / "intento.json").is_file():
                info = leer_json(dest / "intento.json")
                juicio = leer_json(dest / "juicio.json") \
                    if (dest / "juicio.json").is_file() else {}
                cuenta["ya_estaban"] += 1
            else:
                shutil.rmtree(dest, ignore_errors=True)
                pp = FC.Parametros(**{
                    **{k: getattr(p, k) for k in p.__dataclass_fields__},
                    "arnes": "guiado", "guia": texto_plan(plan["plan"]),
                    "plan": plan["plan_id"], "origen": plan["fuente"]["dir"],
                    "arnes_origen": plan["fuente"]["arnes"], "tope_rondas": 1})
                if panel:
                    panel.etapa(f"{r['tarea']} {dest.name}", pp.tope_tiempo + 120)
                info = FC.correr_intento(t, dest, config, url, pp,
                                         plan["k"] * m + j, modelo, imagenes, datos,
                                         juzgar=True)
                juicio = info.get("juicio") or {}
                fila = FC.fila_intento(info)
                if panel:
                    panel.anotar(fila[len("fila "):])
                else:
                    print(fila, flush=True)
            cuenta["corridas"] += 1
            cuenta["resueltas"] += bool(juicio.get("resuelta"))
            cuenta["segundos"] += info.get("segundos", 0)
    return cuenta


def exportar(base: pathlib.Path, k: int = K, m: int = M) -> dict:
    return FE.exportar(base / "reejecucion", base / "exportado", por_tarea=k * m,
                       arneses=["guiado"])


def horas(base: pathlib.Path) -> float:
    s = sum(x.get("segundos", 0) for x in leer_jsonl(base / "llamadas.jsonl"))
    for d in (base / "reejecucion" / "intentos").glob("*/*/intento.json"):
        s += leer_json(d).get("segundos", 0)
    return s / 3600


def fila_etapa(etapa: str, cuenta: dict, base: pathlib.Path, ok: bool = True) -> str:
    return (f"fila fabrica rsr {etapa} {'ok ' if ok else 'MAL'} "
            + ", ".join(f"{k} {round(v, 1) if isinstance(v, float) else v}"
                        for k, v in cuenta.items())
            + f"; horas de servidor acumuladas {horas(base):.2f}")


# ------------------------------------------------------------ estimar

def estimar(raiz: pathlib.Path, tareas: int, k: int, m: int, rondas: int) -> list[str]:
    seg = []
    for r in sorted(raiz.glob("*/resumen.json")):
        for s in leer_json(r).get("sesiones") or []:
            if isinstance(s.get("segundos"), (int, float)):
                seg.append(float(s["segundos"]))
    if not seg:
        return [f"fila fabrica rsr estimar MAL sin sesiones en {raiz}"]
    media, med = statistics.mean(seg), statistics.median(seg)
    p90 = sorted(seg)[int(0.9 * (len(seg) - 1))]
    normal = tareas
    reintento = tareas * rondas
    guiadas = tareas * k * m
    corridas = normal + reintento + guiadas
    llamadas = tareas * k * 2
    return [
        f"fila fabrica rsr estimar datos {len(seg)} sesiones reales de opencode en "
        f"{len(list(raiz.glob('*/resumen.json')))} corridas de {raiz}: media "
        f"{media:.1f} s, mediana {med:.1f} s, p90 {p90:.1f} s (tareas de juguete)",
        f"fila fabrica rsr estimar cuenta (techo: todas resueltas y aceptadas) "
        f"{tareas} tareas: normal {normal}, rondas de reintento hasta {reintento}, "
        f"guiadas hasta {guiadas} (k={k}, m={m}); {corridas} sesiones de opencode y "
        f"{llamadas} llamadas directas (plan + revisor, sin tiempo medido)",
        f"fila fabrica rsr estimar horas ESTIMADO sesiones x media "
        f"{corridas * media / 3600:.1f} h, x p90 {corridas * p90 / 3600:.1f} h (sin "
        f"las llamadas de plan y revisor ni el juez; con tareas de juguete, no de "
        f"SWE-smith)",
    ]


# ------------------------------------------------------------ main

def _base(datos: pathlib.Path, nombre: str) -> pathlib.Path:
    return datos / "t" / "fabrica" / "rsr" / nombre


def _anotar(panel, fila: str) -> None:
    if panel is None:
        print(fila, flush=True)
    else:
        panel.anotar(fila[len("fila "):])


def correr_etapas(a, datos: pathlib.Path, panel, etapas: list[str]) -> None:
    """Las ``etapas`` en orden; las de servidor, con ``panel`` (con candado)."""
    base = _base(datos, a.nombre)
    base.mkdir(parents=True, exist_ok=True)
    imagenes = datos / "t" / "fabrica" / "imagenes"
    if "descubrir" in etapas:
        if not a.corridas:
            raise SystemExit("descubrir necesita --corridas")
        estado = descubrir(base, [pathlib.Path(c) for c in a.corridas])
        for f in filas_descubrir(estado):
            _anotar(panel, f)
    servidor = [e for e in etapas if e in ("planificar", "revisar", "reejecutar")]
    if servidor:
        with FC.servidor(a, datos, panel, base) as (config, modelo):
            cliente = Cliente(a.url, a.servido, base / "llamadas.jsonl")
            if "planificar" in servidor:
                panel.etapa("planificar", 3600 * 4)
                c = planificar(base, cliente, a.k, a.semilla)
                _anotar(panel, fila_etapa("planificar", c, base, c["validos"] > 0))
            if "revisar" in servidor:
                panel.etapa("revisar", 3600 * 4)
                c = revisar(base, cliente, a.umbral, imagenes, a.semilla)
                _anotar(panel, fila_etapa("revisar", c, base))
            if "reejecutar" in servidor:
                c = reejecutar(base, config, a.url, FC.parametros_de(a), a.m, modelo,
                               imagenes, datos, panel)
                _anotar(panel, fila_etapa("reejecutar", c, base))
    if "exportar" in etapas:
        man = exportar(base, a.k, a.m)
        for f in FE.filas(man, base / "exportado"):
            _anotar(panel, f)


def main() -> None:
    import candado_gpu
    import llaves_q4

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("etapa", choices=(*ETAPAS, "todo", "estimar"))
    ap.add_argument("nombre", nargs="?")
    ap.add_argument("--corridas", nargs="*", default=[])
    ap.add_argument("-k", type=int, default=K)
    ap.add_argument("-m", type=int, default=M)
    ap.add_argument("--umbral", type=int, default=UMBRAL)
    ap.add_argument("--tareas", type=int, default=100)
    ap.add_argument("--rondas", type=int, default=3)
    ap.add_argument("--opencode", type=pathlib.Path,
                    help="carpeta de corridas de opencode_q4.py (estimar)")
    FC.opciones_servidor(ap, modo_posicional=False)
    llaves_q4.agregar(ap)
    a = ap.parse_args()
    a.arnes = "guiado"
    datos = candado_gpu.datos()
    if a.etapa == "estimar":
        for f in estimar(a.opencode or datos / "t" / "opencode", a.tareas, a.k, a.m,
                         a.rondas):
            print(f, flush=True)
        return
    if not a.nombre:
        raise SystemExit("falta NOMBRE")
    etapas = list(ETAPAS) if a.etapa == "todo" else [a.etapa]
    base = _base(datos, a.nombre)
    if not set(etapas) & {"planificar", "revisar", "reejecutar"}:
        correr_etapas(a, datos, None, etapas)
        return
    llaves_q4.aplicar_candidata(a, datos)
    FC.con_candado(a, datos, f"fabrica-rsr-{a.nombre}",
                   base / f"avance_{a.etapa}.log",
                   lambda panel: correr_etapas(a, datos, panel, etapas))


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
