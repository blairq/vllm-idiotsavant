"""Forma de las llamadas a herramientas y eleccion de la llamada, en pensar_q4.py.

    lanzar_q4.py herramienta pensar_forma --fondo -- datos/t/pensar/CONFIG \\
        [--tareas datos/t/pensar/tareas.jsonl] [--sin-servidor]

Forma (independiente del acierto, en todas las respuestas):

- ninguna ``<tool_call>`` dentro del pensamiento;
- cada ``<tool_call>`` cerrado con ``</tool_call>`` (si no: cortada o sin cerrar);
- el bloque con la forma exacta del formato del Qwen4 (``<function=N>``, parametros
  ``<parameter=K>\\nV\\n</parameter>``, ``</function>``), sin nada mas adentro;
- la funcion esta entre las herramientas ofrecidas (y hay herramientas ofrecidas);
- los parametros requeridos estan, ninguno inventado ni repetido, y cada valor se
  decodifica con el tipo de su esquema (``_schema_type`` y ``_decode_value``, copiados
  del detector oficial ``datos/q4-tok-oficial/qwen4_detector.py``, el de
  ``--tool-call-parser qwen4`` de sglang: si el valor no es del tipo, el detector lo
  deja como texto, y aca es una mala);
- nada despues de la ultima llamada (ni entre llamadas) salvo espacios y
  ``<|im_end|>``;
- y, salvo ``--sin-servidor``, el parser del servidor de este fork
  (``--tool-call-parser qwen4``: ``vllm/tool_parsers/qwen4_engine_tool_parser.py``
  de vLLM main) saca las mismas llamadas (nombre y argumentos).

Eleccion (tareas de llamadas: agente, espanol, bfcl): ``ok``, ``otra primera llamada
razonable`` (en modo primera: la esperada aparece despues en la misma respuesta, o la
primera solo explora: read_file, list_dir, search_code o un bash de lectura) o
``fallo``, con el detalle real (``argumento X = V, esperado ...``).

Loops: respuesta con un tramo literal repetido (pensar_cortadas.loop_literal) y
llamadas identicas repetidas en una misma respuesta.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
# el vllm de este arbol (como servir_q4.sh con PYTHONPATH), no el editable del .venv
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parents[3]))

import pensar_cortadas  # noqa: E402
import pensar_tareas as T  # noqa: E402

ABRE, CIERRA = "<tool_call>", "</tool_call>"
FIN_TURNO = ("<|im_end|>", "<|endoftext|>")
BLOQUE = re.compile(r"\r?\n<function=(?P<nombre>[^>\n]*)>\r?\n(?P<cuerpo>.*)"
                    r"</function>\r?\n", re.S)
PARAM = re.compile(r"<parameter=(?P<k>[^>\n]*)>\r?\n(?P<v>.*?)\r?\n</parameter>\r?\n",
                   re.S)
EXPLORAR = ("read_file", "list_dir", "search_code")
BASH_LECTURA = re.compile(r"^\s*(git\s+(status|diff|log|show)|ls|cat|head|grep|rg|"
                          r"find|wc|pwd)\b")
RAZONABLE = "otra primera llamada razonable"


# ---- copiado de datos/q4-tok-oficial/qwen4_detector.py (sin la dependencia sglang)

def _schema_type(schema: Any) -> str | None:
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(choice) for choice in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return "null"
        if all(isinstance(item, str) for item in values):
            return "string"
        if all(isinstance(item, bool) for item in values):
            return "boolean"
        if all(isinstance(item, int) and not isinstance(item, bool)
               for item in values):
            return "integer"
        if all(isinstance(item, (int, float)) and not isinstance(item, bool)
               for item in values):
            return "number"
    return None


def _decode_value(raw: str, schema: Any = None) -> Any:
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(
            value, bool) else raw
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return value

# ---- fin de lo copiado


def esquemas(herramientas) -> dict[str, dict]:
    """nombre -> parameters (JSON Schema) de las herramientas ofrecidas."""
    out = {}
    for h in herramientas or []:
        f = h.get("function", h)
        out[f["name"]] = f.get("parameters") or {}
    return out


def _sin_fin(texto: str) -> str:
    t = texto.rstrip()
    cambio = True
    while cambio:
        cambio = False
        for marca in FIN_TURNO:
            if t.endswith(marca):
                t = t[: -len(marca)].rstrip()
                cambio = True
    return t


def forma(pensamiento: str, respuesta: str, herramientas) -> dict:
    """Las llamadas de la respuesta, decodificadas, y los motivos de las mal
    formadas (vacio si todas estan bien)."""
    malas: list[str] = []
    llamadas: list[dict] = []
    crudas: list[str] = []
    if ABRE in pensamiento:
        malas.append(f"{pensamiento.count(ABRE)} <tool_call> dentro del pensamiento")
    tabla = esquemas(herramientas)
    texto = _sin_fin(respuesta)
    pos = 0
    primera = texto.find(ABRE)
    while (i := texto.find(ABRE, pos)) != -1:
        if pos and texto[pos:i].strip():
            malas.append(f"texto entre llamadas: {texto[pos:i].strip()[:60]!r}")
        j = texto.find(CIERRA, i)
        siguiente = texto.find(ABRE, i + len(ABRE))
        if j == -1 or (siguiente != -1 and siguiente < j):
            malas.append("llamada sin cerrar (cortada)")
            pos = len(texto) if siguiente == -1 else siguiente
            if siguiente == -1:
                break
            continue
        bloque = texto[i + len(ABRE): j]
        pos = j + len(CIERRA)
        crudas.append(bloque)
        m = BLOQUE.fullmatch(bloque)
        if m is None:
            malas.append(f"bloque mal formado: {bloque.strip()[:60]!r}")
            continue
        nombre, cuerpo = m.group("nombre").strip(), m.group("cuerpo")
        crudos: dict[str, str] = {}
        p = 0
        while p < len(cuerpo):
            mp = PARAM.match(cuerpo, p)
            if mp is None:
                malas.append(f"{nombre}: cuerpo mal formado en "
                             f"{cuerpo[p:].strip()[:50]!r}")
                break
            k = mp.group("k").strip()
            if k in crudos:
                malas.append(f"{nombre}: parametro {k} repetido")
            crudos[k] = mp.group("v")
            p = mp.end()
        if not tabla:
            malas.append(f"{nombre}: llamada sin herramientas ofrecidas")
            llamadas.append({"nombre": nombre, "args": dict(crudos)})
            continue
        if nombre not in tabla:
            malas.append(f"funcion {nombre} no ofrecida")
            llamadas.append({"nombre": nombre, "args": dict(crudos)})
            continue
        props = tabla[nombre].get("properties") or {}
        for k in tabla[nombre].get("required") or []:
            if k not in crudos:
                malas.append(f"{nombre}: falta el requerido {k}")
        args = {}
        for k, crudo in crudos.items():
            if k not in props:
                malas.append(f"{nombre}: parametro {k} inventado")
                args[k] = crudo
                continue
            tipo = _schema_type(props[k])
            valor = _decode_value(crudo, props[k])
            if tipo not in (None, "string") and isinstance(valor, str):
                malas.append(f"{nombre}: {k} = {crudo[:40]!r} no es {tipo}")
            args[k] = valor
        llamadas.append({"nombre": nombre, "args": args})
    if crudas and texto[pos:].strip():
        resto = texto[pos:].strip()[:60]
        malas.append(f"texto despues de la ultima llamada: {resto!r}")
    vistas: dict[str, int] = {}
    for c in crudas:
        vistas[c] = vistas.get(c, 0) + 1
    return {"llamadas": llamadas, "malas": malas,
            "repetidas": sum(n - 1 for n in vistas.values()),
            "texto_antes": texto[:primera].strip()[:80] if primera > 0 else ""}


def servidor(respuesta: str, herramientas, tk) -> list[dict]:
    """Las llamadas que saca el parser del servidor (qwen4 de vLLM main)."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.tool_parsers.qwen4_engine_tool_parser import Qwen4EngineToolParser

    pedido = ChatCompletionRequest(model="q4",
                                   messages=[{"role": "user", "content": "x"}],
                                   tools=herramientas)
    # solo la respuesta (sin el pensamiento): el analizador arranca en contenido
    parser = Qwen4EngineToolParser(tk, pedido.tools,
                                   chat_template_kwargs={"reasoning_effort": "off"})
    info = parser.extract_tool_calls(_sin_fin(respuesta), pedido)
    return [{"nombre": c.function.name, "args": json.loads(c.function.arguments)}
            for c in info.tool_calls]


TIPOS = {
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "string": lambda v: isinstance(v, str),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def validar(llamada: dict, herramientas) -> list[str]:
    """Lo que un cliente recibe roto en una llamada ya entregada (argumentos
    decodificados): funcion no ofrecida, requerido que falta, parametro inventado o
    valor de otro tipo que el del esquema."""
    tabla = esquemas(herramientas)
    nombre, args = llamada["nombre"], llamada["args"]
    if nombre not in tabla:
        return [f"funcion {nombre} no ofrecida"]
    if not isinstance(args, dict):
        return [f"{nombre}: argumentos que no son un objeto JSON"]
    props = tabla[nombre].get("properties") or {}
    rotas = [f"{nombre}: falta el requerido {k}"
             for k in tabla[nombre].get("required") or [] if k not in args]
    for k, v in args.items():
        if k not in props:
            rotas.append(f"{nombre}: parametro {k} inventado")
            continue
        tipo = _schema_type(props[k])
        if tipo in TIPOS and not TIPOS[tipo](v):
            rotas.append(f"{nombre}: {k} = {json.dumps(v)[:40]} no es {tipo}")
    return rotas


def iguales_llamadas(a: list[dict], b: list[dict]) -> bool:
    return len(a) == len(b) and all(
        x["nombre"] == y["nombre"] and x["args"].keys() == y["args"].keys()
        and all(T._igual(x["args"][k], y["args"][k]) for k in x["args"])
        for x, y in zip(a, b, strict=True))


def exploratoria(llamada: dict) -> bool:
    if llamada["nombre"] in EXPLORAR:
        return True
    comando = llamada["args"].get("command")
    return (llamada["nombre"] == "bash" and isinstance(comando, str)
            and BASH_LECTURA.match(comando) is not None)


def eleccion(tarea: dict, respuesta: str, dadas: list[dict] | None = None
             ) -> tuple[str, str]:
    """(ok | otra primera llamada razonable | fallo, detalle) de una tarea de
    llamadas; ("", "") si la tarea no es de llamadas. ``dadas``: las llamadas ya
    sacadas (las que entrega el servidor); si no, las del texto."""
    v = tarea["verif"]
    if v["tipo"] != "llamadas":
        return "", ""
    if dadas is None:
        dadas = T.llamadas(respuesta)
    ok, detalle = T.corregir_dadas(dadas, v)
    if ok:
        return "ok", detalle
    if v["modo"] == "primera" and dadas:
        esperada = v["esperadas"][0]
        if any(T.cumple(d, esperada) for d in dadas[1:]):
            return RAZONABLE, (f"la esperada {esperada['nombre']} despues de "
                               f"{dadas[0]['nombre']}")
        if dadas[0]["nombre"] != esperada["nombre"] and exploratoria(dadas[0]):
            return RAZONABLE, (f"explora primero con {dadas[0]['nombre']} "
                               f"({json.dumps(dadas[0]['args'])[:60]}), esperada "
                               f"{esperada['nombre']}")
    return "fallo", detalle



def analizar(tarea: dict, pensamiento: str, respuesta: str, tk=None) -> dict:
    """Forma, eleccion y loops de una respuesta.

    ``rotas`` (MAL): lo que le llega roto a un cliente. Con ``tk``, segun lo que
    entrega el parser del servidor tras su conversion de tipos (``servidor``): no
    saca una llamada que esta en el texto, o la entrega con funcion no ofrecida,
    requerido que falta, parametro inventado o tipo distinto del esquema; ademas
    toda ``<tool_call>`` dentro del pensamiento (no llega al cliente). Sin ``tk``,
    las mismas reglas sobre la decodificacion del detector oficial.
    ``no_estricto`` (AVISO): lo que el formato estricto y el detector oficial no
    aceptan (``True``, comillas simples, bloque sin la forma exacta), aunque el
    parser del servidor lo arregle."""
    herramientas = tarea.get("herramientas")
    f = forma(pensamiento, respuesta, herramientas)
    rotas: list[str] = []
    if ABRE in pensamiento:
        rotas.append(f"{pensamiento.count(ABRE)} <tool_call> dentro del pensamiento")
    dadas, via = f["llamadas"], "detector"
    bloques = _sin_fin(respuesta).count(ABRE)
    if tk is not None and herramientas and bloques:
        via = "qwen4"
        try:
            dadas = servidor(respuesta, herramientas, tk)
        except Exception as e:
            dadas = []
            rotas.append(f"el parser del servidor falla: {type(e).__name__}: "
                         f"{str(e)[:80]}")
        if len(dadas) != bloques:
            rotas.append(f"el parser del servidor entrega {len(dadas)} llamadas de "
                         f"{bloques} <tool_call> en el texto")
    elif bloques and not herramientas:
        rotas.append("llamada sin herramientas ofrecidas")
    elif bloques and len(dadas) != bloques:
        rotas.append(f"se decodifican {len(dadas)} llamadas de {bloques} "
                     "<tool_call> en el texto")
    if herramientas:
        for d in dadas:
            rotas += validar(d, herramientas)
    elegida, detalle = eleccion(tarea, respuesta, dadas if via != "detector"
                                else None)
    return {"llamadas": len(dadas), "rotas": rotas, "no_estricto": f["malas"],
            "via": via, "repetidas": f["repetidas"],
            "loop_resp": pensar_cortadas.loop_literal(respuesta),
            "eleccion": elegida, "detalle_eleccion": detalle}


def filas(nivel: str, resultados: list[dict]) -> list[str]:
    """Filas del panel de un nivel: ``rota para el cliente`` (MAL, una fila por
    rota), ``no es JSON estricto`` (AVISO, una por motivo), eleccion por grupo (una
    por fallo y razonable) y loops. ``resultados``: dicts con id, grupo, cortada y
    ``forma`` (la salida de ``analizar``)."""
    out = []
    con = [r for r in resultados if r.get("forma")]
    n = sum(r["forma"]["llamadas"] for r in con)
    vias = sorted({r["forma"]["via"] for r in con if r["forma"]["llamadas"]})
    rotas = [(r["id"], m) for r in con for m in r["forma"]["rotas"]]
    out.append(f"rota para el cliente {nivel:<6} {'ok ' if not rotas else 'MAL'} "
               f"{n} llamadas, {len({i for i, _ in rotas})} respuestas rotas "
               f"({len(rotas)} motivos; segun {'+'.join(vias) or '-'})")
    out += [f"  rota {nivel} {i}: {m}" for i, m in rotas]
    flojas = [(r["id"], m) for r in con for m in r["forma"]["no_estricto"]]
    out.append(f"no es JSON estricto {nivel:<6} {'AVISO' if flojas else 'ok '} "
               f"{len(flojas)} motivos en {len({i for i, _ in flojas})} respuestas "
               "(el detector oficial no lo acepta; no cuenta como MAL)")
    out += [f"  no estricto {nivel} {i}: {m}" for i, m in flojas]
    for g in sorted({r["grupo"] for r in con if r["forma"]["eleccion"]}):
        grupo = [r for r in con if r["grupo"] == g]
        de = [r for r in grupo if r["forma"]["eleccion"]]
        sin_cortar = [r for r in de if not r["cortada"]]
        cuenta = {c: sum(r["forma"]["eleccion"] == c for r in sin_cortar)
                  for c in ("ok", RAZONABLE, "fallo")}
        out.append(f"eleccion {nivel}/{g:<8} ok {cuenta['ok']}, {RAZONABLE} "
                   f"{cuenta[RAZONABLE]}, fallo {cuenta['fallo']} de "
                   f"{len(sin_cortar)} de llamadas ({len(grupo)} del grupo: "
                   f"{len(grupo) - len(de)} de plan aparte, "
                   f"{len(de) - len(sin_cortar)} cortadas aparte)")
        out += [f"  eleccion {nivel} {r['id']} {r['forma']['eleccion']}: "
                f"{r['forma']['detalle_eleccion']}"
                for r in sin_cortar if r["forma"]["eleccion"] != "ok"]
    lazo = [r["id"] for r in con if r["forma"]["loop_resp"]]
    rep = [f"{r['id']} ({r['forma']['repetidas']})" for r in con
           if r["forma"]["repetidas"]]
    out.append(f"loops {nivel:<6} respuestas con loop literal {len(lazo)}"
               f"{': ' + ', '.join(lazo) if lazo else ''}; con llamadas identicas "
               f"repetidas {len(rep)}{': ' + ', '.join(rep) if rep else ''}")
    return out



def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("carpeta", type=pathlib.Path)
    ap.add_argument("--tareas", type=pathlib.Path,
                    help="tareas.jsonl (por defecto, el de la carpeta de arriba)")
    ap.add_argument("--sin-servidor", action="store_true",
                    help="sin el cruce con el parser del servidor")
    a = ap.parse_args(argv)
    carpeta = a.carpeta.resolve()
    tareas = {t["id"]: t for t in T.leer(a.tareas or carpeta.parent / "tareas.jsonl")}
    tk = None
    if not a.sin_servidor:
        from transformers import AutoTokenizer

        tk = AutoTokenizer.from_pretrained(carpeta.parent.parent.parent
                                           / "q4-tok-oficial",
                                           trust_remote_code=True)
    por_nivel: dict[str, list[dict]] = {}
    for linea in (carpeta / "resultados.jsonl").read_text().splitlines():
        if not linea.strip():
            continue
        r = json.loads(linea)
        adjunto = (carpeta / "adjuntos" / r["nivel"]
                   / pensar_cortadas.nombre_adjunto(r["id"]))
        pens, resp = pensar_cortadas.leer_adjunto(adjunto)
        r["forma"] = analizar(tareas[r["id"]], pens, resp, tk)
        por_nivel.setdefault(r["nivel"], []).append(r)
    with (carpeta / "forma.jsonl").open("w") as f:
        for rs in por_nivel.values():
            for r in rs:
                f.write(json.dumps({"id": r["id"], "nivel": r["nivel"],
                                    "cortada": r["cortada"], **r["forma"]}) + "\n")
    print(f"fila forma de {carpeta.name[-40:]}: {sum(map(len, por_nivel.values()))} "
          f"respuestas, cruce con el parser del servidor: "
          f"{'no' if tk is None else 'qwen4'}", flush=True)
    for nivel, rs in por_nivel.items():
        for fila in filas(nivel, rs):
            print(f"fila {fila}", flush=True)
    print(f"fila detalle en {carpeta / 'forma.jsonl'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
