"""El camino del cliente real para pensar_q4.py: ``/v1/chat/completions`` con tools.

``pensar_q4.py medir base --via chat`` levanta el servidor con
``--enable-auto-tool-choice --tool-call-parser PARSER --reasoning-parser qwen3
--chat-template PLANTILLA`` y manda cada tarea con herramientas como un cliente
OpenAI (``messages``, ``tools``, ``chat_template_kwargs`` con ``reasoning_effort`` y
``preserve_thinking``), sin stream y con stream (los deltas se reensamblan). Se juzga
lo que DEVUELVE el servidor:

- ``tool_calls`` con ``arguments`` JSON valido, objeto, y que valida contra el esquema
  (funcion ofrecida, requeridos, ninguno inventado, tipos: pensar_forma.validar);
- ``content`` sin restos de ``<tool_call>``, ``</tool_call>``, ``<function=``,
  ``<parameter=``, ``<think>`` ni ``</think>``;
- ``reasoning_content`` (o ``reasoning``) separado y sin ``<tool_call>`` adentro;
- ``finish_reason`` = ``tool_calls`` si hubo llamadas.

La plantilla: el tokenizer del Qwen4 no trae ``chat_template`` (la codificacion es
Python, ``encoding_qwen4.py``) y vLLM no arranca el chat sin una. Se le pasa la Jinja
oficial de compatibilidad (``q4-bf16/tokenizer-compat/chat_template.jinja``): vLLM la
usa para decidir que kwargs pasar, pero ``Qwen4Tokenizer.apply_chat_template`` la
ignora y codifica con ``encoding_qwen4`` (vllm/renderers/hf.py, safe_apply_chat_template
con tokenize=True).
"""

from __future__ import annotations

import json
import pathlib
import time

import pensar_forma as PF
import pensar_tareas as T

PARSERS = ("qwen3_coder", "qwen3_xml")
PLANTILLA = pathlib.Path("q4-bf16") / "tokenizer-compat" / "chat_template.jinja"
RESTOS = ("<tool_call>", "</tool_call>", "<function=", "<parameter=", "<think>",
          "</think>")


def argumentos_servidor(parser: str, datos: pathlib.Path) -> tuple[str, ...]:
    plantilla = datos / PLANTILLA
    if not plantilla.exists():
        raise SystemExit(f"--via chat: sin {plantilla}")
    return ("--enable-auto-tool-choice", "--tool-call-parser", parser,
            "--reasoning-parser", "qwen3", "--chat-template", str(plantilla))


def cuerpo(tarea: dict, nivel: str, muestreo: dict, max_tokens: int, stream: bool,
           preserve: bool = True) -> dict:
    c = {"model": "q4", "messages": tarea["mensajes"], "tools": tarea["herramientas"],
         "max_tokens": max_tokens, "stream": stream,
         "chat_template_kwargs": {"reasoning_effort": nivel,
                                  "preserve_thinking": preserve},
         **muestreo}
    if stream:
        c["stream_options"] = {"include_usage": True}
    return c


def mensaje(respuesta: dict) -> tuple[dict, str | None, dict]:
    """(message, finish_reason, usage) de una respuesta sin stream."""
    ch = respuesta["choices"][0]
    return ch["message"], ch.get("finish_reason"), respuesta.get("usage") or {}


def juntar(eventos: list[dict]) -> tuple[dict, str | None, dict]:
    """Reensambla los deltas de un stream: content, reasoning, tool_calls por
    ``index`` (id, nombre y argumentos concatenados) y el ultimo finish_reason."""
    contenido, razon, llamadas = [], [], {}
    fin, uso = None, {}
    for ev in eventos:
        uso = ev.get("usage") or uso
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                contenido.append(d["content"])
            r = d.get("reasoning_content") or d.get("reasoning")
            if r:
                razon.append(r)
            for tc in d.get("tool_calls") or []:
                ll = llamadas.setdefault(tc.get("index", 0),
                                         {"id": None, "type": "function",
                                          "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    ll["id"] = tc["id"]
                f = tc.get("function") or {}
                if f.get("name"):
                    ll["function"]["name"] += f["name"]
                if f.get("arguments"):
                    ll["function"]["arguments"] += f["arguments"]
            if ch.get("finish_reason"):
                fin = ch["finish_reason"]
    msg = {"role": "assistant", "content": "".join(contenido) or None,
           "reasoning_content": "".join(razon) or None,
           "tool_calls": [llamadas[i] for i in sorted(llamadas)]}
    return msg, fin, uso


def juzgar(msg: dict, fin: str | None, herramientas) -> dict:
    """Lo que un cliente recibe: las llamadas decodificadas y lo roto."""
    rotas: list[str] = []
    dadas: list[dict] = []
    for tc in msg.get("tool_calls") or []:
        f = tc.get("function") or {}
        nombre, crudo = f.get("name") or "", f.get("arguments")
        try:
            args = json.loads(crudo) if isinstance(crudo, str) else crudo
        except ValueError:
            rotas.append(f"{nombre}: arguments no es JSON: {str(crudo)[:60]!r}")
            continue
        if not tc.get("id"):
            rotas.append(f"{nombre}: tool_call sin id")
        ll = {"nombre": nombre, "args": args}
        rotas += PF.validar(ll, herramientas)
        dadas.append(ll)
    contenido = msg.get("content") or ""
    razon = msg.get("reasoning_content") or msg.get("reasoning") or ""
    for resto in RESTOS:
        if resto in contenido:
            rotas.append(f"content con {resto}: {contenido.strip()[:60]!r}")
    if "<tool_call>" in razon:
        rotas.append("<tool_call> en reasoning_content (no llega como llamada)")
    if msg.get("tool_calls") and fin != "tool_calls":
        rotas.append(f"finish_reason {fin}, con tool_calls")
    if not msg.get("tool_calls") and fin == "tool_calls":
        rotas.append("finish_reason tool_calls sin tool_calls")
    return {"dadas": dadas, "rotas": rotas, "content": contenido,
            "reasoning": razon, "fin": fin}


def pedir(s, c: dict, limite: float) -> tuple[dict, str | None, dict, float]:
    """Un pedido de chat (con o sin stream); (message, finish_reason, usage, s)."""
    t0 = time.perf_counter()
    if not c["stream"]:
        r = s._post("/v1/chat/completions", c, max(1.0, limite - t0))
        msg, fin, uso = mensaje(r)
        return msg, fin, uso, time.perf_counter() - t0
    eventos = []
    r = s._post("/v1/chat/completions", c, max(1.0, limite - t0), stream=True)
    with r:
        for linea in r:
            linea = linea.decode().strip()
            if not linea.startswith("data: ") or linea == "data: [DONE]":
                continue
            eventos.append(json.loads(linea[6:]))
            if time.perf_counter() > limite:
                break
    msg, fin, uso = juntar(eventos)
    return msg, fin, uso, time.perf_counter() - t0


def tarea_chat(s, tarea: dict, nivel: str, muestreo: dict, max_tokens: int,
               seg: float, stream: bool, adjuntos: pathlib.Path) -> dict:
    c = cuerpo(tarea, nivel, muestreo, max_tokens, stream)
    try:
        msg, fin, uso, dur = pedir(s, c, time.perf_counter() + seg)
    except Exception as e:  # un pedido rechazado es una rota, no corta la corrida
        msg, fin, uso, dur = {}, None, {}, 0.0
        juicio = {"dadas": [], "rotas": [f"el servidor rechaza el pedido: "
                                         f"{type(e).__name__}: {str(e)[:100]}"],
                  "content": "", "reasoning": "", "fin": None}
    else:
        juicio = juzgar(msg, fin, tarea["herramientas"])
    cortada = fin == "length"
    v = tarea["verif"]
    if cortada:
        elegida, detalle = "", "cortada"
    elif v["tipo"] == "llamadas":
        elegida, detalle = PF.eleccion(tarea, "", juicio["dadas"])
    else:
        ok, detalle = T.corregir_plan(juicio["content"], v)
        elegida = "ok" if ok else "fallo"
    modo = "stream" if stream else "chat"
    (adjuntos / modo / nivel).mkdir(parents=True, exist_ok=True)
    (adjuntos / modo / nivel / (tarea["id"].replace("/", "_") + ".json")).write_text(
        json.dumps({"pedido": {k: v for k, v in c.items() if k != "tools"},
                    "message": msg, "finish_reason": fin, "usage": uso},
                   ensure_ascii=False, indent=1))
    return {"id": tarea["id"], "grupo": tarea["grupo"], "nivel": nivel,
            "modo": modo, "cortada": cortada, "seg": dur,
            "llamadas": [(d["nombre"], d["args"]) for d in juicio["dadas"]],
            "rotas": juicio["rotas"], "eleccion": elegida, "detalle": detalle,
            "completion_tokens": uso.get("completion_tokens"),
            "reasoning_tokens": (uso.get("completion_tokens_details") or {}).get(
                "reasoning_tokens")}


def filas(nivel: str, modo: str, rs: list[dict]) -> list[str]:
    """``herramientas por chat`` (o ``por chat stream``) NIVEL ok|MAL, una fila por
    rota, eleccion por grupo."""
    n = sum(len(r["llamadas"]) for r in rs)
    rotas = [(r["id"], m) for r in rs for m in r["rotas"]]
    nombre = "herramientas por chat" + (" stream" if modo == "stream" else "")
    out = [f"{nombre} {nivel:<6} {'ok ' if not rotas else 'MAL'} {n} llamadas en "
           f"{len(rs)} pedidos, {len({i for i, _ in rotas})} rotas para el cliente "
           f"({len(rotas)} motivos; cortadas {sum(r['cortada'] for r in rs)})"]
    out += [f"  rota {modo} {nivel} {i}: {m}" for i, m in rotas]
    for g in sorted({r["grupo"] for r in rs}):
        de = [r for r in rs if r["grupo"] == g and not r["cortada"]]
        cuenta = {c: sum(r["eleccion"] == c for r in de)
                  for c in ("ok", PF.RAZONABLE, "fallo")}
        out.append(f"  eleccion {modo} {nivel}/{g} ok {cuenta['ok']}, "
                   f"{PF.RAZONABLE} {cuenta[PF.RAZONABLE]}, fallo {cuenta['fallo']} "
                   f"de {len(de)}")
    return out


def iguales(a: list[dict], b: list[dict]) -> list[str]:
    """Tareas cuyas llamadas difieren entre sin stream y con stream."""
    pb = {r["id"]: r for r in b}
    return [r["id"] for r in a if r["id"] in pb and r["llamadas"] != pb[r["id"]][
        "llamadas"]]
