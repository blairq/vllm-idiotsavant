"""El juez de una sesion de opencode_q4.py: llamadas rotas, loops, fugas y tope.

Mira la sesion desde los dos lados:

- el cliente (``events.jsonl`` de ``opencode run --format json``): cada ``tool_use``
  con su estado; un error de llamada (argumentos que no son JSON, que no cumplen el
  esquema, herramienta que no existe) es una llamada **rota**; un ``retry`` o un
  ``error`` de la sesion tambien. Un error de la herramienta con argumentos validos
  (archivo que no esta, ``oldString`` que no aparece, permiso negado) no es una
  llamada rota: va aparte como ``errores_validos``.
- el servidor (``pedidos.jsonl`` del Grabador de opencode_red.py): cada llamada que
  devolvio el analizador, contra las herramientas del pedido (nombre, JSON, esquema);
  una llamada que quedo sin analizar en el contenido es rota ``cliente/sin_analizar``
  (una por llamada: el cliente la recibe como texto); ``<think>``/``</think>`` en el
  contenido es fuga; ``finish_reason`` length. Las llamadas de pedidos con otro
  mensaje de sistema que el primero son de subagentes y se cuentan aparte. Con los
  ids grabados, si cada ``<tool_call>`` fue el token de control o texto
  (``marcas``) y como abrio cada respuesta con llamadas (``aperturas``). Y como
  vuelve el pensamiento en el historial (``historial``).

Loops: la misma llamada (nombre y argumentos iguales) 3 o mas veces seguidas, el
``doom_loop`` de opencode, o texto repetido (pensar_cortadas.loop_literal: un tramo
de 200 caracteres 3 veces en el ultimo tercio) en el contenido o el razonamiento.
"""

from __future__ import annotations

import json
import re

import pensar_cortadas

SEGUIDAS = 3
# Lo que opencode 2.4 escribe cuando no ejecuta una llamada (sacado del binario y de
# las corridas del 27B en ~/.claude/qwen-runs).
ROTAS_CLIENTE = (
    ("json", re.compile(r"could not be parsed as JSON|not valid JSON", re.I)),
    ("esquema", re.compile(r"Invalid arguments for tool|Invalid input for tool|"
                           r"expects at most one input object|"
                           r"InvalidToolInput", re.I)),
    # opencode 2.4.2, observado (test_opencode_q4, escena unknown_tool):
    # 'No tool named "frobnicate" is currently available. Please use a tool from
    # the available tool list.'
    ("inexistente", re.compile(r"No tool named|is currently available|"
                               r"Unknown tool|ToolNotFound|unavailable tool|"
                               r"no such tool", re.I)),
)
DOOM = re.compile(r"doom[_ ]loop", re.I)
# Fuga: el pensamiento en el contenido. Una llamada que quedo en el contenido no es
# fuga: es una llamada rota (cliente/sin_analizar), una por llamada.
FUGAS = ("<think>", "</think>")
CAMPOS_PENSAMIENTO = ("reasoning", "reasoning_content", "reasoning_text")


def sin_analizar(contenido: str) -> int:
    """Llamadas con la sintaxis del Qwen4 que quedaron sin analizar en ``content``:
    una por ``<tool_call>``; si no hay, una por ``<function=``."""
    return contenido.count("<tool_call>") or contenido.count("<function=")


def _nombre_crudo(contenido: str, i: int) -> str:
    nombres = re.findall(r"<function=([^>\s]*)", contenido)
    return nombres[i] if i < len(nombres) else "?"


MARCA = "<tool_call>"


def marcas(resp: dict, control: int | None) -> tuple[list[dict], str | None]:
    """Con los ids grabados (Grabador, ``return_token_ids``): por cada llamada sin
    analizar en ``content``, si su ``<tool_call>`` fue el token de control
    (``control``, el id especial del tokenizer oficial) o texto; y como abrio la
    respuesta sus llamadas: ``control``, ``texto``, ``sin ids`` o None si no tuvo
    llamadas."""
    contenido = resp.get("content") or ""
    n = sin_analizar(contenido)
    con_llamadas = n or resp.get("tool_calls")
    piezas = resp.get("piezas")
    if not piezas or control is None:
        return ([{"marca": "sin ids", "ids": []} for _ in range(n)],
                "sin ids" if con_llamadas else None)
    out = []
    for pz in piezas:
        if pz["campo"] != "content":
            continue
        for _ in range(pz["texto"].count(MARCA)):
            out.append({"marca": "token de control" if control in pz["ids"]
                        else "texto", "ids": pz["ids"][:8]})
    out = out[:n] + [{"marca": "sin ids", "ids": []}] * max(0, n - len(out))
    if not con_llamadas:
        return out, None
    todos = resp.get("token_ids") or []
    apertura = ("control" if control in todos
                else "texto" if MARCA in contenido else "sin marca")
    return out, apertura


def sistema(pedido: dict | None) -> str | None:
    """El primer mensaje de sistema del pedido: el del agente principal es el del
    primer pedido; uno distinto es de un subagente (sesion hija de opencode, cuyas
    llamadas no salen en el ``events.jsonl`` de ``opencode run``)."""
    for m in (pedido or {}).get("messages") or []:
        if m.get("role") == "system":
            return json.dumps(m.get("content"), sort_keys=True)
    return None


def historial(chat: list[dict]) -> dict:
    """Como vuelve el pensamiento en el historial: en el ultimo pedido de cada
    agente (principal o subagente), cuantos mensajes del asistente hay, cuantos
    traen pensamiento no vacio y en que campo; y cuantas respuestas del servidor
    tuvieron pensamiento (las que se podrian reenviar)."""
    ultimo: dict = {}
    for r in chat:
        ultimo[sistema(r.get("pedido"))] = r
    asistente, campos = 0, {}
    for r in ultimo.values():
        for m in (r.get("pedido") or {}).get("messages") or []:
            if m.get("role") != "assistant":
                continue
            asistente += 1
            for c in CAMPOS_PENSAMIENTO:
                if m.get(c):
                    campos[c] = campos.get(c, 0) + 1
    con = sum(1 for r in chat if (r.get("respuesta") or {}).get("reasoning"))
    return {"asistente": asistente, "campos": campos,
            "respuestas_con_pensamiento": con}
TIPOS = {"string": str, "boolean": bool, "object": dict, "array": list,
         "null": type(None)}


def _num(v, entero: bool) -> bool:
    if isinstance(v, bool):
        return False
    if entero:
        return isinstance(v, int) or (isinstance(v, float) and v.is_integer())
    return isinstance(v, (int, float))


def esquema(valor, sch: dict, ruta: str = "$") -> list[str]:
    """Lo que no cumple ``valor`` de ``sch`` (un JSON schema chico: type, required,
    properties, additionalProperties false, items, enum, anyOf/oneOf)."""
    if not isinstance(sch, dict) or not sch:
        return []
    for clave in ("anyOf", "oneOf"):
        if clave in sch:
            if any(not esquema(valor, s, ruta) for s in sch[clave]):
                return []
            return [f"{ruta}: no cumple ninguna de {clave}"]
    malos: list[str] = []
    tipo = sch.get("type")
    if tipo is not None:
        tipos = tipo if isinstance(tipo, list) else [tipo]
        bien = False
        for t in tipos:
            if t in ("integer", "number"):
                bien = bien or _num(valor, t == "integer")
            elif t in TIPOS:
                bien = bien or isinstance(valor, TIPOS[t])
            else:
                bien = True
        if not bien:
            return [f"{ruta}: {type(valor).__name__} y se pide {tipo}"]
    if "enum" in sch and valor not in sch["enum"]:
        malos.append(f"{ruta}: {valor!r} fuera de {sch['enum']}")
    if isinstance(valor, dict):
        props = sch.get("properties") or {}
        for r in sch.get("required") or []:
            if r not in valor:
                malos.append(f"{ruta}.{r}: falta")
        for k, v in valor.items():
            if k in props:
                malos += esquema(v, props[k], f"{ruta}.{k}")
            elif sch.get("additionalProperties") is False:
                malos.append(f"{ruta}.{k}: no esta en el esquema")
    if isinstance(valor, list) and isinstance(sch.get("items"), dict):
        for i, v in enumerate(valor):
            malos += esquema(v, sch["items"], f"{ruta}[{i}]")
    return malos


def herramientas_del_pedido(pedido: dict | None) -> dict[str, dict]:
    out = {}
    for t in (pedido or {}).get("tools") or []:
        f = t.get("function") or t
        if f.get("name"):
            out[f["name"]] = f.get("parameters") or {}
    return out


def juzgar_llamada(nombre: str, argumentos: str, herramientas: dict[str, dict]
                   ) -> tuple[str, str] | None:
    """(tipo, detalle) si la llamada que devolvio el servidor esta rota."""
    if nombre not in herramientas:
        return "inexistente", f"{nombre!r} no esta entre {len(herramientas)}"
    try:
        valor = json.loads(argumentos) if argumentos.strip() else {}
    except ValueError as e:
        return "json", f"{nombre}: {e} en {argumentos[:80]!r}"
    if not isinstance(valor, dict):
        return "esquema", f"{nombre}: argumentos {type(valor).__name__}, no objeto"
    malos = esquema(valor, herramientas[nombre])
    if malos:
        return "esquema", f"{nombre}: {'; '.join(malos[:3])}"
    return None


def _canonica(nombre: str, entrada) -> str:
    return nombre + " " + json.dumps(entrada, sort_keys=True, ensure_ascii=False)


def seguidas(claves: list[str], veces: int = SEGUIDAS) -> list[tuple[str, int]]:
    """Las rachas de ``veces`` o mas claves iguales seguidas: (clave, largo)."""
    out, i = [], 0
    while i < len(claves):
        j = i
        while j + 1 < len(claves) and claves[j + 1] == claves[i]:
            j += 1
        if j - i + 1 >= veces:
            out.append((claves[i][:120], j - i + 1))
        i = j + 1
    return out


def llamadas_cliente(eventos: list[dict]) -> list[dict]:
    """Un ``tool_use`` por parte (el ultimo estado de cada una), en orden."""
    por_id: dict[str, dict] = {}
    for e in eventos:
        if e.get("type") != "tool_use":
            continue
        p = e.get("part") or {}
        clave = p.get("id") or p.get("partID") or str(len(por_id))
        por_id[clave] = p
    return list(por_id.values())


def juzgar(eventos: list[dict], pedidos: list[dict],
           control: int | None = None) -> dict:
    """El veredicto de una sesion (ver el docstring del modulo)."""
    rotas: list[dict] = []
    validos: list[str] = []
    claves: list[str] = []
    partes = llamadas_cliente(eventos)
    # las herramientas que el cliente ofrecio en algun pedido: por estructura, una
    # llamada con error a una que no esta es inexistente, diga lo que diga el texto
    ofrecidas: set[str] = set()
    for r in pedidos:
        ofrecidas |= set(herramientas_del_pedido(r.get("pedido")))
    for p in partes:
        nombre = p.get("tool", "?")
        st = p.get("state") or {}
        claves.append(_canonica(nombre, st.get("input")))
        if st.get("status") != "error":
            continue
        error = str(st.get("error", ""))
        tipo = ("inexistente" if nombre == "invalid"
                or (ofrecidas and nombre not in ofrecidas) else None)
        for t, rx in ROTAS_CLIENTE:
            if tipo is None and rx.search(error):
                tipo = t
        if tipo:
            rotas.append({"lado": "cliente", "tipo": tipo, "herramienta": nombre,
                          "detalle": error[:200]})
        elif DOOM.search(error):
            validos.append(f"{nombre}: doom_loop")
        else:
            validos.append(f"{nombre}: {error[:120]}")
    for e in eventos:
        if e.get("type") in ("retry", "error"):
            err = e.get("error") or {}
            msg = err.get("message") if isinstance(err, dict) else str(err)
            rotas.append({"lado": "cliente", "tipo": e["type"],
                          "herramienta": "-", "detalle": str(msg)[:200]})

    fugas: list[str] = []
    tool_call_en_razonamiento = 0
    cortadas = 0
    tokens = {"prompt": 0, "completion": 0}
    textos: list[str] = []
    llamadas_servidor = 0
    llamadas_subagentes = 0
    chat = [r for r in pedidos
            if str(r.get("ruta", "")).endswith("/chat/completions")]
    principal = sistema(chat[0].get("pedido")) if chat else None
    lista_marcas: list[dict] = []
    aperturas: dict[str, int] = {}
    for r in chat:
        resp = r.get("respuesta") or {}
        herr = herramientas_del_pedido(r.get("pedido"))
        if r.get("estado") and r["estado"] >= 400:
            rotas.append({"lado": "servidor", "tipo": f"http {r['estado']}",
                          "herramienta": "-",
                          "detalle": str(resp.get("error") or "")[:200]})
        sub = sistema(r.get("pedido")) != principal
        for ll in resp.get("tool_calls") or []:
            if sub:
                llamadas_subagentes += 1
            else:
                llamadas_servidor += 1
            malo = juzgar_llamada(ll.get("name", ""), ll.get("arguments", ""), herr)
            if malo:
                rotas.append({"lado": "servidor", "tipo": malo[0],
                              "herramienta": ll.get("name", ""), "detalle": malo[1]})
        contenido = resp.get("content") or ""
        ms, apertura = marcas(resp, control)
        lista_marcas += [{"pedido": r.get("n"), **m} for m in ms]
        if apertura:
            aperturas[apertura] = aperturas.get(apertura, 0) + 1
        for i in range(sin_analizar(contenido)):
            rotas.append({"lado": "cliente", "tipo": "sin_analizar",
                          "herramienta": _nombre_crudo(contenido, i),
                          "detalle": f"llamada en content sin analizar (pedido "
                                     f"{r.get('n')}, fin "
                                     f"{resp.get('finish_reason')})"})
        for f in FUGAS:
            if f in contenido:
                fugas.append(f"{f} en el contenido (pedido {r.get('n')})")
        if "<tool_call>" in (resp.get("reasoning") or ""):
            tool_call_en_razonamiento += 1
        if resp.get("finish_reason") == "length":
            cortadas += 1
        u = resp.get("usage") or {}
        tokens["prompt"] += u.get("prompt_tokens") or 0
        tokens["completion"] += u.get("completion_tokens") or 0
        textos += [contenido, resp.get("reasoning") or ""]

    loops = [{"tipo": "llamada", "clave": c, "veces": n} for c, n in seguidas(claves)]
    if any("doom_loop" in v for v in validos):
        loops.append({"tipo": "doom_loop", "clave": "-", "veces": 0})
    repetidos = sum(pensar_cortadas.loop_literal(t) for t in textos if t)
    if repetidos:
        loops.append({"tipo": "texto", "clave": "-", "veces": repetidos})

    texto_final = ""
    pasos = 0
    for e in eventos:
        if e.get("type") == "text":
            texto_final = ((e.get("part") or {}).get("text") or "").strip() or \
                texto_final
        if e.get("type") == "step_finish":
            pasos += 1
    return {
        "llamadas": len(partes),
        "llamadas_servidor": llamadas_servidor,
        "llamadas_subagentes": llamadas_subagentes,
        "historial": historial(chat),
        "marcas": lista_marcas,
        "aperturas": aperturas,
        "rotas": rotas,
        "errores_validos": validos,
        "loops": loops,
        "fugas": fugas,
        "tool_call_en_razonamiento": tool_call_en_razonamiento,
        "cortadas_tope_tokens": cortadas,
        "tokens": tokens,
        "pasos": pasos,
        "pedidos": len(chat),
        "texto_final": texto_final,
        "herramientas_usadas": sorted({p.get("tool", "?") for p in partes}),
    }


def resumen_rotas(rotas: list[dict]) -> str:
    cuenta: dict[str, int] = {}
    for r in rotas:
        k = f"{r['lado']}/{r['tipo']}"
        cuenta[k] = cuenta.get(k, 0) + 1
    return ", ".join(f"{k} {v}" for k, v in sorted(cuenta.items())) or "ninguna"
