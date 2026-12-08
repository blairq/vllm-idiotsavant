"""Exportador de la fábrica de trayectorias: intentos que pasan -> JSONL de ajuste. CPU.

    lanzar_q4.py herramienta fabrica_exportar --fondo -- CORRIDA [--salida DIR] \\
        [--por-tarea 2] [--ventana 20000] [--contexto 0.25]

Entrada: ``CORRIDA/intentos/TAREA/rNN/`` de fabrica_correr_q4.py (``pedidos.jsonl``
del Grabador, ``intento.json``, ``juicio.json`` de fabrica_juez_q4.py y la config del
intento en ``sesion/opencode.jsonc``). Salida: ``DIR/trayectorias.jsonl`` con el
esquema que lee ajuste_datos_q4.py (rama ``claude/qwen4-ajuste``): por línea
``messages`` (chat OpenAI; los turnos del asistente con ``content``, ``reasoning``,
``tool_calls`` y ``weight`` 0 o 1), ``tools`` y ``meta`` (``id``, ``teachers``,
``tarea``, ``intento``, ``agente``, ``padre``, ``llamada``, ``pesos_cero``...), y
``DIR/manifiesto.json`` (sha256 de cada entrada usada, de las herramientas y de la
salida, opciones y cuentas; sin fechas ni rutas absolutas: las mismas entradas dan
los mismos bytes). Filas ``fila fabrica exportar ...``.

Una trayectoria por agente (``trayectorias``): los pedidos de chat se agrupan por
(mensaje de sistema, primer mensaje del usuario), como opencode_juez reconoce los
subagentes. Pedidos sin herramientas (título, resumen) quedan afuera. Dentro de un
grupo, una cadena es una serie de pedidos donde cada uno extiende al anterior (si
opencode compacta la historia, empieza otra cadena: ``meta.cadena``). De cada cadena
se toma el ÚLTIMO pedido más su respuesta (rearmada por el Grabador). El orquestador
es ``principal``; cada subagente, ``subN``, con ``meta.padre`` (la trayectoria que lo
lanzó) y ``meta.llamada`` (el id de la llamada ``subagent``/``task`` cuyo ``prompt``
es su primer mensaje).

``weight`` 0 (motivos en ``meta.pesos_cero``) en un turno del asistente cuya respuesta
del servidor: tiene una llamada rota (nombre fuera de las herramientas del pedido,
argumentos que no son JSON o fuera del esquema: ``opencode_juez.juzgar_llamada``; o
una llamada sin analizar en el contenido), una fuga (``<think>``/``</think>`` en el
contenido o ``<tool_call>`` en el razonamiento), ``finish_reason`` length; si alguna
de sus llamadas volvió con error (``{"error": ...}`` o ``Error:``; salvo la de shell,
cuyo código de salida no es un defecto); si opencode lo reenvió distinto de lo que
mandó el servidor (``reescrito``); si no hay respuesta grabada que lo produzca; o si
viene antes del último mensaje de control del arnés (``antes_del_reintento``: la
parte que el juez no dio por buena). Un turno con argumentos que no son JSON corta la
trayectoria ahí (el codificador del Qwen4 rechazaría la ventana entera). Una
trayectoria sin turnos con peso 1 no sale.

Mensajes de control del arnés (``control_arnes`` de ``intento.json``, por ejemplo el
de ``reintento``): los mensajes del usuario con ese texto se sacan.

Guía privada (para la reescritura con plan): todo tramo entre ``GUIA_ABRE`` y
``GUIA_CIERRA`` (``marcar_guia``) se borra de los mensajes de sistema, usuario y
herramienta; un mensaje que queda vacío se saca; una marca sin cerrar descarta la
trayectoria (``guia_rota``). Si el texto visible o los argumentos de las llamadas del
asistente traen una marca o ``CITA_GUIA`` caracteres seguidos de la guía (espacios
colapsados; lo que ya está en el enunciado no cuenta), la trayectoria se descarta
(``cita_guia``). En el razonamiento (que la receta de ajuste entrena con peso 0) solo
se cuenta: ``meta.razonamiento_cita_guia`` y la fila de pesos.

Ventanas (``ventanas``, como ``window_record`` de omp-lora ``rft/export.py``, MIT):
con ``--ventana`` T > 0, una trayectoria que pasa T tokens estimados (``estimar``:
caracteres del JSON / 3 + 8 por mensaje) se parte en ventanas que abren con la
cabecera (hasta el primer mensaje del usuario), suman hasta ``--contexto`` de T de
contexto previo con peso 0 (siempre el bloque inmediatamente anterior si entra),
nunca parten un bloque asistente + resultados de herramientas y entrenan cada turno
con peso 1 en una sola ventana. Un bloque que solo no entra se descarta (cuenta).
ajuste_datos_q4.py vuelve a medir con el tokenizer real (``--largo-max``).

Selección por tarea: hasta ``--por-tarea`` intentos resueltos (``juicio.resuelta``,
código 0, sin tope de tiempo), ordenados por pedidos, tokens generados e id.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import opencode_juez as J  # noqa: E402

GUIA_ABRE = "<guia-privada>"
GUIA_CIERRA = "</guia-privada>"
CITA_GUIA = 40
SHELL = ("shell", "bash")
DELEGAR = ("subagent", "task")
MAESTRO = "fabrica-q4"
VENTANA = 20000
CONTEXTO = 0.25
POR_TAREA = 2
_GUIA = re.compile(re.escape(GUIA_ABRE) + r".*?" + re.escape(GUIA_CIERRA)
                   + r"\n{0,2}", re.S)


# ------------------------------------------------------------ guía privada

def marcar_guia(texto: str) -> str:
    """``texto`` marcado como guía privada: el exportador lo borra del registro."""
    if GUIA_ABRE in texto or GUIA_CIERRA in texto:
        raise ValueError("la guía no puede traer las marcas")
    return f"{GUIA_ABRE}\n{texto}\n{GUIA_CIERRA}"


def _quitar(texto: str) -> tuple[str, list[str]]:
    guias = [g[len(GUIA_ABRE):g.rindex(GUIA_CIERRA)].strip("\n")
             for g in _GUIA.findall(texto)]
    limpio = _GUIA.sub("", texto)
    if GUIA_ABRE in limpio or GUIA_CIERRA in limpio:
        raise ValueError("marca de guía sin pareja")
    return limpio, guias


def quitar_guia(mensajes: list[dict]) -> tuple[list[dict], list[str]]:
    """Los mensajes sin los tramos de guía (sistema, usuario y herramienta) y las
    guías quitadas. ``ValueError`` si una marca no tiene pareja."""
    out, guias = [], []
    for m in mensajes:
        if m.get("role") not in ("system", "user", "tool"):
            out.append(m)
            continue
        c = m.get("content")
        if isinstance(c, str):
            nuevo, g = _quitar(c)
        elif isinstance(c, list):
            nuevo, g = [], []
            for parte in c:
                if isinstance(parte, dict) and isinstance(parte.get("text"), str):
                    t, gg = _quitar(parte["text"])
                    g += gg
                    if t.strip() or not gg:
                        nuevo.append({**parte, "text": t})
                else:
                    nuevo.append(parte)
        else:
            out.append(m)
            continue
        guias += g
        vacio = (not nuevo.strip()) if isinstance(nuevo, str) else not nuevo
        if g and vacio and m["role"] in ("system", "user"):
            continue
        out.append({**m, "content": nuevo} if g else m)
    return out, guias


def normal(texto: str) -> str:
    return " ".join(texto.split())


def tramos_comunes(texto: str, fuentes: list[str], n: int,
                   permitido: str = "") -> list[str]:
    """Los tramos de ``n`` caracteres (espacios colapsados) de ``fuentes`` que
    aparecen en ``texto`` y no en ``permitido``; uno por zona (no se repiten los
    que se pisan)."""
    t = normal(texto)
    if len(t) < n:
        return []
    vistos = {t[i:i + n] for i in range(len(t) - n + 1)}
    libre = normal(permitido)
    out: list[str] = []
    for f in fuentes:
        f = normal(f)
        i = 0
        while i <= len(f) - n:
            tramo = f[i:i + n]
            if tramo in vistos and tramo not in libre:
                out.append(tramo)
                i += n
            else:
                i += 1
    return out


def cita_guia(texto: str, guias: list[str], n: int = CITA_GUIA,
              permitido: str = "") -> bool:
    return (GUIA_ABRE in texto or GUIA_CIERRA in texto
            or bool(tramos_comunes(texto, guias, n, permitido)))


def es_control(m: dict, control: list[str]) -> bool:
    """Si ``m`` es un mensaje del usuario con el texto de un control del arnés."""
    if m.get("role") != "user" or not control:
        return False
    c = m.get("content")
    if isinstance(c, list):
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return isinstance(c, str) and c.strip() in {x.strip() for x in control}


# ------------------------------------------------------------ trayectorias

def _canon(m) -> str:
    return json.dumps(m, sort_keys=True, ensure_ascii=False)


def _es_prefijo(a: list[dict], b: list[dict]) -> bool:
    return len(a) <= len(b) and all(_canon(x) == _canon(y) for x, y in zip(a, b))


def _asistentes(mensajes: list[dict]) -> int:
    return sum(1 for m in mensajes if m.get("role") == "assistant")


def mensaje_respuesta(resp: dict) -> dict:
    m: dict = {"role": "assistant", "content": resp.get("content") or ""}
    if resp.get("reasoning"):
        m["reasoning"] = resp["reasoning"]
    llamadas = resp.get("tool_calls") or []
    if llamadas:
        m["tool_calls"] = [{"id": ll.get("id") or f"call_{i}", "type": "function",
                            "function": {"name": ll.get("name", ""),
                                         "arguments": ll.get("arguments", "")}}
                           for i, ll in enumerate(llamadas)]
    return m


def _args(a) -> object:
    if not isinstance(a, str):
        return a
    try:
        return json.loads(a) if a.strip() else {}
    except ValueError:
        return ("<no JSON>", a)


def _llamadas(m: dict) -> list[tuple[str, object]]:
    return [((tc.get("function") or {}).get("name", ""),
             _args((tc.get("function") or {}).get("arguments", "")))
            for tc in m.get("tool_calls") or []]


def igual_a_respuesta(historia: dict, servidor: dict) -> bool:
    """Si opencode reenvió el turno como lo mandó el servidor: mismo texto visible y
    mismas llamadas (nombres y argumentos ya parseados). El pensamiento no cuenta."""
    return ((historia.get("content") or "").strip()
            == (servidor.get("content") or "").strip()
            and _llamadas(historia) == _llamadas(servidor))


def defectos_respuesta(r: dict) -> list[str]:
    resp = r.get("respuesta") or {}
    herr = J.herramientas_del_pedido(r.get("pedido"))
    out = []
    contenido = resp.get("content") or ""
    if J.sin_analizar(contenido) or any(
            J.juzgar_llamada(ll.get("name", ""), ll.get("arguments", ""), herr)
            for ll in resp.get("tool_calls") or []):
        out.append("rota")
    if any(f in contenido for f in J.FUGAS) or "<tool_call>" in (
            resp.get("reasoning") or ""):
        out.append("fuga")
    if resp.get("finish_reason") == "length":
        out.append("cortada")
    return out


def resultado_con_error(contenido) -> bool:
    texto = contenido if isinstance(contenido, str) else json.dumps(contenido)
    if texto.lstrip().startswith("Error:"):
        return True
    try:
        v = json.loads(texto)
    except ValueError:
        return False
    return isinstance(v, dict) and "error" in v


def _sistema_texto(pedido: dict) -> str:
    s = J.sistema(pedido)
    return str(json.loads(s)) if s else ""


def cadenas(pedidos: list[dict]) -> tuple[list[dict], int]:
    """(cadenas, pedidos sin herramientas). Cada cadena: ``clave`` del agente,
    ``filas`` en orden. Solo pedidos de chat con respuesta sin error."""
    chat = [r for r in pedidos
            if str(r.get("ruta", "")).endswith("/chat/completions")
            and (r.get("estado") or 0) < 400 and r.get("pedido")
            and not (r.get("respuesta") or {}).get("error")]
    sin_herr = 0
    out: list[dict] = []
    for r in chat:
        ped = r["pedido"]
        if not ped.get("tools"):
            sin_herr += 1
            continue
        clave = (J.sistema(ped), J._primer_usuario(ped))
        msgs = ped.get("messages") or []
        destino = None
        for c in out:
            if c["clave"] == clave and _es_prefijo(
                    c["filas"][-1]["pedido"].get("messages") or [], msgs):
                destino = c
        if destino is None:
            destino = {"clave": clave, "filas": []}
            out.append(destino)
        destino["filas"].append(r)
    return out, sin_herr


def armar(c: dict) -> tuple[list[dict], list[list[str]]] | None:
    """(mensajes, defectos por turno del asistente) de una cadena: el último pedido
    más su respuesta. None si un turno con argumentos que no son JSON corta antes del
    primer turno del asistente."""
    ultimo = c["filas"][-1]
    mensajes = [dict(m) for m in ultimo["pedido"].get("messages") or []]
    mensajes.append(mensaje_respuesta(ultimo.get("respuesta") or {}))
    genera: dict[int, dict] = {}
    for r in c["filas"]:
        genera[_asistentes(r["pedido"].get("messages") or [])] = r
    resultados = {m.get("tool_call_id"): m.get("content") for m in mensajes
                  if m.get("role") == "tool"}
    defectos: list[list[str]] = []
    k = 0
    for i, m in enumerate(mensajes):
        if m.get("role") != "assistant":
            continue
        if any(isinstance(a, tuple) for _, a in _llamadas(m)):
            mensajes = mensajes[:i]
            break
        d: list[str] = []
        r = genera.get(k)
        if r is None:
            d.append("sin_respuesta")
        else:
            d += defectos_respuesta(r)
            if not igual_a_respuesta(m, mensaje_respuesta(r.get("respuesta") or {})):
                d.append("reescrito")
        for tc in m.get("tool_calls") or []:
            nombre = (tc.get("function") or {}).get("name", "")
            res = resultados.get(tc.get("id"))
            if nombre not in SHELL and res is not None and resultado_con_error(res):
                d.append("error_herramienta")
                break
        defectos.append(sorted(set(d)))
        k += 1
    if not defectos:
        return None
    return mensajes, defectos


def _visible(m: dict) -> str:
    return "\n".join([m.get("content") or ""] + [
        (tc.get("function") or {}).get("arguments") or ""
        for tc in m.get("tool_calls") or []])


def trayectorias(pedidos: list[dict], base: dict, config: dict | None = None,
                 control: list[str] | None = None, guia: str | None = None
                 ) -> tuple[list[dict], dict]:
    """Una trayectoria por agente (y por cadena) de un intento; ``base``: ``tarea``,
    ``intento``, ``arnes`` y, si hay, ``origen``, ``plan`` y ``arnes_origen``.
    ``control``: textos de los mensajes de control del arnés; ``guia``: la guía
    del intento (se busca su cita también en los subagentes, que no la tienen en
    sus mensajes). Devuelve (registros, cuentas de lo que no salió)."""
    import opencode_q4 as oq

    control = control or []
    cs, sin_herr = cadenas(pedidos)
    cuentas = {"sin_herramientas": sin_herr, "sin_turnos": 0, "guia_rota": 0,
               "sin_peso_1": 0, "cortadas_json": 0, "cita_guia": 0,
               "razonamiento_cita_guia": 0, "control_quitados": 0}
    if not cs:
        return [], cuentas
    principal = cs[0]["clave"]
    nombres: dict[tuple, str] = {principal: "principal"}
    for c in cs:
        nombres.setdefault(c["clave"], f"sub{len(nombres)}")
    vistas: dict[tuple, int] = {}
    regs = []
    for c in cs:
        n = vistas[c["clave"]] = vistas.get(c["clave"], 0) + 1
        tid = nombres[c["clave"]] + (f".c{n}" if n > 1 else "")
        armado = armar(c)
        if armado is None:
            cuentas["sin_turnos"] += 1
            continue
        mensajes, defectos = armado
        total = len(c["filas"][-1]["pedido"].get("messages") or []) + 1
        if len(mensajes) < total:
            cuentas["cortadas_json"] += 1
        try:
            mensajes, guias = quitar_guia(mensajes)
        except ValueError:
            cuentas["guia_rota"] += 1
            continue
        ultimo_control = max((i for i, m in enumerate(mensajes)
                              if es_control(m, control)), default=-1)
        buscar = guias + ([guia] if guia else [])
        permitido = "\n".join(m.get("content") for m in mensajes
                              if m.get("role") == "user"
                              and isinstance(m.get("content"), str)
                              and not es_control(m, control))
        pesos: dict[str, int] = {}
        k = cita = en_razonamiento = 0
        for i, m in enumerate(mensajes):
            if m.get("role") != "assistant":
                continue
            d = list(defectos[k])
            if i < ultimo_control:
                d.append("antes_del_reintento")
            if buscar and cita_guia(_visible(m), buscar, permitido=permitido):
                cita += 1
            if buscar and cita_guia(m.get("reasoning") or "", buscar,
                                    permitido=permitido):
                en_razonamiento += 1
            m["weight"] = 0 if d else 1
            for x in d:
                pesos[x] = pesos.get(x, 0) + 1
            k += 1
        quitados = sum(es_control(m, control) for m in mensajes)
        mensajes = [m for m in mensajes if not es_control(m, control)]
        cuentas["control_quitados"] += quitados
        cuentas["razonamiento_cita_guia"] += en_razonamiento
        if cita:
            cuentas["cita_guia"] += 1
            continue
        if not any(m.get("weight") == 1 for m in mensajes):
            cuentas["sin_peso_1"] += 1
            continue
        sistema = _sistema_texto(c["filas"][0]["pedido"])
        agente = oq.nombre_agente(sistema, config) if config else ""
        regs.append({
            "messages": mensajes,
            "tools": c["filas"][-1]["pedido"].get("tools") or [],
            "meta": {"id": f"{base['tarea']}/{base['intento']}/{tid}",
                     "tarea": base["tarea"], "intento": base["intento"],
                     "trayectoria": tid,
                     "agente": agente if agente and not agente.startswith("'")
                     else nombres[c["clave"]],
                     "rol": "principal" if c["clave"] == principal else "subagente",
                     "cadena": n, "padre": None, "llamada": None,
                     "primer_usuario": c["clave"][1][:2000],
                     "teachers": [f"{MAESTRO}/{base.get('arnes', 'normal')}"],
                     "pesos_cero": dict(sorted(pesos.items())),
                     "turnos": k,
                     "entrenados": sum(m.get("weight") == 1 for m in mensajes),
                     "guia_quitada": len(guias),
                     "razonamiento_cita_guia": en_razonamiento,
                     "control_quitados": quitados,
                     "arnes": base.get("arnes", "normal"),
                     "origen": base.get("origen"), "plan": base.get("plan"),
                     "arnes_origen": base.get("arnes_origen"),
                     "pedidos": len(c["filas"])}})
    enlazar(regs)
    for r in regs:
        r["meta"].pop("primer_usuario")
    return regs, cuentas


def enlazar(regs: list[dict]) -> None:
    """``padre`` y ``llamada`` de cada subagente: la llamada ``subagent``/``task``
    cuyo ``prompt`` es su primer mensaje del usuario (o está adentro de él, si
    opencode lo envuelve)."""
    for hijo in regs:
        if hijo["meta"]["rol"] != "subagente":
            continue
        encargo = hijo["meta"]["primer_usuario"].strip()
        for padre in regs:
            if padre is hijo:
                continue
            for m in padre["messages"]:
                for tc in m.get("tool_calls") or []:
                    f = tc.get("function") or {}
                    a = _args(f.get("arguments", ""))
                    pedido = str(a.get("prompt") or "").strip() \
                        if isinstance(a, dict) else ""
                    if (f.get("name") in DELEGAR and pedido
                            and (pedido == encargo
                                 or (len(pedido) >= 10 and pedido in encargo))
                            and hijo["meta"]["padre"] is None):
                        hijo["meta"]["padre"] = padre["meta"]["id"]
                        hijo["meta"]["llamada"] = tc.get("id")


# ------------------------------------------------------------ ventanas

def estimar(m: dict) -> int:
    return len(json.dumps(m, ensure_ascii=False)) // 3 + 8


def ventanas(reg: dict, tope: int, contexto: float = CONTEXTO,
             contar=estimar) -> tuple[list[dict], int]:
    """(ventanas, bloques descartados por no entrar solos) de una trayectoria."""
    msgs = reg["messages"]
    herr = len(json.dumps(reg["tools"], ensure_ascii=False)) // 3
    if tope <= 0 or herr + sum(contar(m) for m in msgs) <= tope:
        return [reg], 0
    primero = next((i for i, m in enumerate(msgs) if m.get("role") == "user"), 0)
    cabeza = msgs[:primero + 1]
    base = herr + sum(contar(m) for m in cabeza)
    if base >= tope:
        return [], 1
    bloques: list[list[dict]] = []
    for m in msgs[primero + 1:]:
        if m.get("role") == "tool" and bloques and bloques[-1][0].get(
                "role") == "assistant":
            bloques[-1].append(m)
        else:
            bloques.append([m])
    tam = [sum(contar(m) for m in b) for b in bloques]
    entrena = [any(m.get("role") == "assistant" and m.get("weight") == 1 for m in b)
               for b in bloques]

    def copia(b: list[dict], cero: bool) -> list[dict]:
        return [{**m, "weight": 0} if cero and m.get("role") == "assistant"
                else dict(m) for m in b]

    out, descartados, i, n = [], 0, 0, len(bloques)
    presupuesto = tope - base
    while i < n:
        while i < n and not entrena[i]:
            i += 1
        if i >= n:
            break
        if tam[i] > presupuesto:
            descartados += 1
            i += 1
            continue
        previos, usados = [], 0
        tope_ctx = min(int(tope * contexto), presupuesto - tam[i])
        for j in range(i - 1, -1, -1):
            if j == i - 1 and not usados and tam[j] <= presupuesto - tam[i]:
                previos.append(j)
                usados += tam[j]
                continue
            if usados + tam[j] > tope_ctx:
                break
            previos.append(j)
            usados += tam[j]
        previos.reverse()
        fin, carga = i + 1, tam[i]
        while fin < n and usados + carga + tam[fin] <= presupuesto:
            carga += tam[fin]
            fin += 1
        while fin > i + 1 and not entrena[fin - 1]:
            fin -= 1
        msgs_v = ([dict(m) for m in cabeza]
                  + [m for j in previos for m in copia(bloques[j], True)]
                  + [m for j in range(i, fin) for m in copia(bloques[j], False)])
        meta = {**reg["meta"], "id": f"{reg['meta']['id']}-w{len(out)}",
                "ventana": len(out),
                "entrenados": sum(m.get("weight") == 1 for m in msgs_v)}
        out.append({"messages": msgs_v, "tools": reg["tools"], "meta": meta})
        i = fin
    return out, descartados


# ------------------------------------------------------------ esquema de ajuste

def revisar_registro(reg: dict) -> list[str]:
    """Lo que ajuste_datos_q4.py rechazaría (vacío = bien): roles, ``weight`` 0/1,
    llamadas con nombre y argumentos JSON, resultados con id de una llamada previa,
    ``tools`` lista, ``meta.id`` y al menos un turno con peso 1."""
    malos = []
    if not isinstance(reg.get("tools"), list):
        malos.append("tools no es lista")
    if not (reg.get("meta") or {}).get("id"):
        malos.append("sin meta.id")
    ids: set[str] = set()
    for i, m in enumerate(reg.get("messages") or []):
        rol = m.get("role")
        if rol not in ("system", "user", "assistant", "tool"):
            malos.append(f"{i}: rol {rol!r}")
        if rol == "assistant":
            if m.get("weight", 1) not in (0, 1):
                malos.append(f"{i}: weight {m.get('weight')!r}")
            for tc in m.get("tool_calls") or []:
                f = tc.get("function") or {}
                if not f.get("name") or not isinstance(f.get("arguments"), str):
                    malos.append(f"{i}: llamada sin nombre o argumentos")
                elif isinstance(_args(f["arguments"]), tuple):
                    malos.append(f"{i}: argumentos que no son JSON")
                ids.add(tc.get("id"))
        elif rol == "tool" and m.get("tool_call_id") not in ids:
            malos.append(f"{i}: resultado de una llamada que no está")
        elif "weight" in m:
            malos.append(f"{i}: weight fuera del asistente")
    if not any(m.get("role") == "assistant" and m.get("weight", 1) == 1
               for m in reg.get("messages") or []):
        malos.append("sin turnos con peso 1")
    return malos


# ------------------------------------------------------------ exportar

def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def leer_intentos(corrida: pathlib.Path) -> list[dict]:
    out = []
    for d in sorted((corrida / "intentos").glob("*/*")):
        if not (d / "intento.json").is_file():
            continue
        info = json.loads((d / "intento.json").read_text())
        juicio = json.loads((d / "juicio.json").read_text()) \
            if (d / "juicio.json").is_file() else None
        out.append({"dir": d, "info": info, "juicio": juicio})
    return out


def seleccionar(intentos: list[dict], por_tarea: int) -> list[dict]:
    """Por tarea, hasta ``por_tarea`` resueltos, por pedidos, tokens e id."""
    grupos: dict[str, list[dict]] = {}
    for x in intentos:
        i, j = x["info"], x["juicio"] or {}
        if j.get("resuelta") and i.get("codigo") == 0 and not i.get("tope_tiempo"):
            grupos.setdefault(i["tarea"], []).append(x)
    out = []
    for tarea in sorted(grupos):
        orden = sorted(grupos[tarea], key=lambda x: (
            x["info"].get("pedidos", 0), x["info"].get("tokens_generados", 0),
            x["info"]["intento"]))
        out += orden[:por_tarea]
    return out


def exportar(corrida: pathlib.Path, salida: pathlib.Path, por_tarea: int = POR_TAREA,
             tope: int = VENTANA, contexto: float = CONTEXTO,
             arneses: list[str] | None = None) -> dict:
    """Exporta ``corrida`` a ``salida`` (solo los intentos de ``arneses``, si se
    dan); devuelve el manifiesto."""
    import opencode_q4 as oq
    from opencode_red import leer_jsonl

    intentos = [x for x in leer_intentos(corrida)
                if arneses is None or x["info"].get("arnes", "normal") in arneses]
    elegidos = seleccionar(intentos, por_tarea)
    registros: list[dict] = []
    entradas: dict[str, str] = {}
    cuentas: dict[str, int] = {"intentos": len(intentos), "elegidos": len(elegidos),
                               "ventanas_descartadas": 0, "partidas": 0}
    for x in elegidos:
        d, info = x["dir"], x["info"]
        rel = d.relative_to(corrida)
        for n in ("pedidos.jsonl", "intento.json", "juicio.json",
                  "sesion/opencode.jsonc"):
            if (d / n).is_file():
                entradas[f"{rel}/{n}"] = sha((d / n).read_bytes())
        try:
            config = json.loads(oq.sin_comentarios(
                (d / "sesion" / "opencode.jsonc").read_text()))
        except (OSError, ValueError):
            config = None
        regs, c = trayectorias(
            leer_jsonl(d / "pedidos.jsonl"),
            {"tarea": info["tarea"], "intento": info["intento"],
             "arnes": info.get("arnes", "normal"), "origen": info.get("origen"),
             "plan": info.get("plan"), "arnes_origen": info.get("arnes_origen")},
            config, info.get("control_arnes") or [],
            (info.get("parametros") or {}).get("guia"))
        for k, v in c.items():
            cuentas[k] = cuentas.get(k, 0) + v
        for r in regs:
            vs, desc = ventanas(r, tope, contexto)
            cuentas["ventanas_descartadas"] += desc
            cuentas["partidas"] += len(vs) > 1
            registros += vs
    registros.sort(key=lambda r: r["meta"]["id"])
    malos = {r["meta"]["id"]: revisar_registro(r) for r in registros}
    malos = {k: v for k, v in malos.items() if v}
    texto = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                    for r in registros)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "trayectorias.jsonl").write_text(texto, encoding="utf-8")
    aqui = pathlib.Path(__file__).resolve().parent
    manifiesto = {
        "herramientas": {n: sha((aqui / n).read_bytes())
                         for n in ("fabrica_exportar_q4.py", "opencode_juez.py")},
        "opciones": {"por_tarea": por_tarea, "ventana": tope, "contexto": contexto,
                     "arneses": arneses, "cita_guia": CITA_GUIA},
        "entradas": dict(sorted(entradas.items())),
        "salidas": {"trayectorias.jsonl": sha(texto.encode())},
        "cuentas": {**cuentas, "trayectorias": len(registros),
                    "tareas": len({r["meta"]["tarea"] for r in registros}),
                    "subagentes": sum(r["meta"]["rol"] == "subagente"
                                      for r in registros),
                    "turnos_peso_0": sum(m.get("weight") == 0 for r in registros
                                         for m in r["messages"]
                                         if m.get("role") == "assistant"),
                    "turnos_peso_1": sum(m.get("weight") == 1 for r in registros
                                         for m in r["messages"]
                                         if m.get("role") == "assistant")},
        "esquema_mal": malos,
    }
    (salida / "manifiesto.json").write_text(
        json.dumps(manifiesto, ensure_ascii=False, sort_keys=True, indent=1) + "\n",
        encoding="utf-8")
    return manifiesto


def filas(m: dict, salida: pathlib.Path) -> list[str]:
    c = m["cuentas"]
    return [
        f"fila fabrica exportar {'ok ' if c['trayectorias'] else 'MAL'} "
        f"{c['trayectorias']} trayectorias ({c['subagentes']} de subagentes) de "
        f"{c['tareas']} tareas; intentos {c['intentos']}, elegidos {c['elegidos']}",
        f"fila fabrica exportar pesos turnos con peso 1 {c['turnos_peso_1']}, con "
        f"peso 0 {c['turnos_peso_0']}; ventanas partidas {c['partidas']}, bloques "
        f"descartados {c['ventanas_descartadas']}",
        f"fila fabrica exportar fuera sin herramientas {c['sin_herramientas']}, sin "
        f"turnos {c['sin_turnos']}, sin peso 1 {c['sin_peso_1']}, guía rota "
        f"{c['guia_rota']}, cortadas en JSON roto {c['cortadas_json']}",
        f"fila fabrica exportar guia citan el plan (descartadas) {c['cita_guia']}; "
        f"turnos cuyo razonamiento lo cita {c['razonamiento_cita_guia']}; "
        f"mensajes de control quitados {c['control_quitados']}",
        f"fila fabrica exportar esquema {'ok ' if not m['esquema_mal'] else 'MAL'} "
        f"{len(m['esquema_mal'])} registros que ajuste rechazaría"
        + (f": {list(m['esquema_mal'].items())[:2]}" if m["esquema_mal"] else ""),
        f"fila fabrica exportar salida ok {salida / 'trayectorias.jsonl'} (sha256 "
        f"{m['salidas']['trayectorias.jsonl'][:12]})",
    ]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("corrida", type=pathlib.Path)
    ap.add_argument("--salida", type=pathlib.Path)
    ap.add_argument("--por-tarea", type=int, default=POR_TAREA)
    ap.add_argument("--ventana", type=int, default=VENTANA,
                    help="tokens estimados por ventana; 0 sin ventanas")
    ap.add_argument("--contexto", type=float, default=CONTEXTO)
    ap.add_argument("--arneses", help="solo estos arneses, separados por comas")
    a = ap.parse_args(argv)
    salida = a.salida or a.corrida / "exportado"
    m = exportar(a.corrida, salida, a.por_tarea, a.ventana, a.contexto,
                 a.arneses.split(",") if a.arneses else None)
    for f in filas(m, salida):
        print(f, flush=True)
    if m["esquema_mal"] or not m["cuentas"]["trayectorias"]:
        raise SystemExit("exportación sin trayectorias o con registros mal")


if __name__ == "__main__":
    main()
