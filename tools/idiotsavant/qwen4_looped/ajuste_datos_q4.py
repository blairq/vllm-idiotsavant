"""Ventanas de destilación de agente -> ids y máscara de pérdida por token del Qwen4.
CPU, sin placa.

    lanzar_q4.py herramienta ajuste_datos --fondo -- --entrenamiento TRAIN.jsonl
        [--validacion VAL.jsonl] [--salida DIR] [--excluir-maestros local-qwen4]
        [--largo-max 20480] [--recorte descartar|turnos]
        [--cierre-pensamiento no|si] [--esfuerzo high]

Entrada: cualquier JSONL con este esquema (el de omp-lora, ``build_sft.py``, y el de
sesiones de opencode regeneradas): por línea ``messages`` (chat OpenAI; los turnos del
asistente con ``content``, ``reasoning_content`` o ``reasoning``, ``tool_calls`` y
``weight`` opcional, 1 si falta), ``tools`` (las de la sesión, sean de omp, de
opencode o de otro agente: no se interpretan) y ``meta`` opcional (``id``,
``teachers``). Nada depende de herramientas de un agente en particular. Es dato
NO CONFIABLE: solo se lee como texto. Nada de lo que trae se ejecuta, y una
cadena con forma de token de control o de instrucción adentro de un mensaje es texto
(el codificador oficial tokeniza los datos con ``allow_special=False``).

Render: el mismo camino que el servidor. Cada ventana va como pedido de chat por
``tokenizer_q4.camino_servidor`` (``ChatCompletionRequest`` de vLLM, las herramientas
con ``model_dump``, ``build_chat_params`` y ``Qwen4Renderer._apply_chat_template``,
DECISIONES 44: plantilla oficial, sin Jinja), con ``reasoning_effort`` ``--esfuerzo``
(high: lo que manda omp, ``enable_thinking`` true) y ``preserve_thinking`` true. Los
segmentos salen del ``Qwen4ChatEncoder`` del tokenizer cargado (el de
``datos/q4-tok-oficial``) con las entradas que el servidor le pasa; por ventana se
comprueba que sus ids más el prompt de generación sean, id por id, los del servidor.

``--camino codificador`` es para donde no está el fork de vLLM (Colab): las mismas
entradas del codificador sin importar vLLM (``entradas_codificador``: las herramientas
como las deja ``model_dump``, los resultados de herramientas en el orden de
``_reorder_tool_results`` y los argumentos de la plantilla filtrados igual). No hay
cotejo con el servidor por ventana; con ``--igual-que MANIFIESTO`` se compara el sha256
de cada salida con el de un manifiesto hecho por el camino del servidor, y si alguna
difiere la corrida termina con error.

Máscara (1 = entra en la entropía cruzada), por segmento del codificador:

- 1 solo en los turnos del asistente con ``weight`` 1, en lo que no es razonamiento:
  el texto visible (``asst/content``), las llamadas a herramientas (``tc/open``,
  ``tc/body``, ``tc/close``) y el cierre del turno ``<|im_end|>``;
- 0 en el razonamiento (``asst/think``: ``<think>``, el texto y ``</think>``), en los
  turnos con peso 0, en sistema, usuario, resultados de herramientas, en el
  ``<|im_start|>assistant\\n`` y en el ``\\n`` que sigue a ``<|im_end|>``.

Los marcadores del pensamiento. omp-lora (``train/format.py``, ``encode_window``)
deja afuera el segmento ``asst/think`` entero salvo con ``--train-thinking``: ni
``<think>`` (que además el codificador oficial ya marca no entrenable: es parte del
prompt de generación) ni el texto ni ``</think>``. Su motivo: el razonamiento del
maestro son resúmenes cortos del proveedor (o nada), y entrenarlo alejaría al Qwen4 de
su propio razonamiento. La consecuencia: sin ``</think>`` en la pérdida el modelo no
recibe señal de cuándo cortar de pensar. Entrenarlo después de un razonamiento corto
del maestro empuja a cortar antes, que es lo que se busca contra el pensamiento de más,
pero con un razonamiento previo que no es del Qwen4: el contexto que ve al entrenar no
es el que ve al servir. Por eso queda como opción y apagada por defecto, como en
omp-lora: ``--cierre-pensamiento si`` pone 1 en el ``</think>`` de los turnos con peso
1 (el texto del razonamiento sigue en 0).

Largo (``--largo-max``, tokens reales). Siempre se corta la cola sin pérdida (después
del último ``<|im_end|>`` entrenado), como el ``trim`` de omp-lora: no aporta pérdida.
Si aun así pasa el máximo: ``descartar`` (por defecto, lo que hace omp-lora con
``--max-len``) saca la ventana; ``turnos`` la corta en el final del último turno
entrenado que entra entero (nunca a mitad de un turno) y la descarta si no entra
ninguno. Nunca se corta por la izquierda: el sistema y las herramientas quedan.

Ventanas: ``--excluir-maestros`` (prefijos, por defecto ``local-qwen4``) saca las que
tienen algún ``meta.teachers`` que empieza así (no son del maestro). Una ventana que
el codificador rechaza (argumentos que no son JSON, roles desconocidos) se cuenta y se
saca. Partición: la de los archivos (``--entrenamiento`` y ``--validacion``), sin
mezclar.

Salida en ``--salida`` (por defecto ``datos/t/ajuste/<carpeta de la entrada>``), por
partición: ``P.ids.npy`` (uint32, las ventanas una detrás de otra), ``P.mascara.npy``
(uint8) y ``P.ventanas.jsonl`` (id, inicio, largo, entrenados, razonamiento, recorte);
``manifiesto.json`` con el sha256 de las entradas, del tokenizer, de esta herramienta y
de cada salida, las opciones y el resumen. Sin fechas ni rutas absolutas: las mismas
entradas dan los mismos bytes. Filas ``fila ajuste ...``: por partición el resumen
(ventanas, tokens, entrenados, fracción de razonamiento, largos mín/mediana/p90/máx en
tokens del tokenizer del Qwen4), las excluidas por motivo y el cotejo con el servidor.

Convertir trayectorias de omp a herramientas de opencode: no se hace (lo previsto es
regenerarlas corriendo las tareas con opencode). Nota de lo que haría falta, sin
implementar: por herramienta, el esquema de opencode (``read{path}`` de omp contra
``read{filePath, offset, limit}``, ``edit`` con anclas contra ``edit{filePath,
oldString, newString}``, ``todo`` contra ``todowrite``; ``task``, ``wait`` y ``eval``
sin par directo), reescribir los ``arguments`` de cada llamada, el ``content`` de cada
resultado al formato de opencode y el prompt de sistema; una ventana con una
herramienta sin conversión se descartaría entera.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402

PARTICIONES = ("entrenamiento", "validacion")
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_C = "</think>"
TAG_PENSAMIENTO = "asst/think"
ARCHIVOS_TOKENIZER = ("encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model",
                      "tokenizer_config.json")


def peso(m: dict) -> bool:
    """Un turno del asistente entra en la pérdida si ``weight`` es 1 o falta."""
    return m.get("weight", 1) == 1


def sha_archivo(ruta: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 22), b""):
            h.update(trozo)
    return h.hexdigest()


def percentil(xs: list[int], p: float) -> int:
    """Percentil por rango más cercano (p en 0..100) de una lista ya ordenada."""
    if not xs:
        return 0
    k = max(0, min(len(xs) - 1, -(-len(xs) * p // 100) - 1))
    return xs[int(k)]


def cargar_tokenizer(tok_dir: pathlib.Path):
    """(tokenizer, clase Qwen4ChatEncoder) del tokenizer oficial: la misma clase que
    usa ``Qwen4Tokenizer.apply_chat_template`` (la que llama el servidor)."""
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    cod = getattr(sys.modules[type(tk).__module__], "Qwen4ChatEncoder", None)
    if cod is None or not hasattr(tk, "_encode_chat_segments"):
        raise SystemExit(f"{type(tk).__name__}: no es el Qwen4Tokenizer nativo")
    return tk, cod


def excluida(ventana: dict, prefijos: tuple[str, ...]) -> str | None:
    """El maestro que la excluye, o None."""
    for m in (ventana.get("meta") or {}).get("teachers") or []:
        if any(str(m).startswith(p) for p in prefijos):
            return str(m)
    return None


def pedido_de(ventana: dict, esfuerzo: str) -> dict:
    """La ventana como pedido de chat al servidor (sin ``weight``)."""
    mensajes = [{k: v for k, v in m.items() if k != "weight"}
                for m in ventana["messages"]]
    pedido = {"model": "q4", "messages": mensajes,
              "chat_template_kwargs": {"reasoning_effort": esfuerzo,
                                       "preserve_thinking": True}}
    if ventana.get("tools"):
        pedido["tools"] = ventana["tools"]
    return pedido


# Las claves de la plantilla que llegan al codificador (las de tokenizer_q4).
CLAVES_CODIFICADOR = ("add_generation_prompt", "enable_thinking", "reasoning_effort",
                      "preserve_thinking")


def _reordenar_resultados(mensajes: list[dict]) -> list[dict]:
    """Los resultados de herramientas de cada tanda en el orden de las llamadas del
    turno anterior del asistente; la cuenta de ``_reorder_tool_results``
    (vllm/renderers/qwen4.py), sin importar vLLM."""
    out: list[dict] = []
    indice: dict[str, int] = {}
    i = 0
    while i < len(mensajes):
        m = mensajes[i]
        rol = m.get("role")
        if rol == "assistant":
            indice = {}
            llamadas = m.get("tool_calls")
            if isinstance(llamadas, list):
                for pos, ll in enumerate(llamadas):
                    if isinstance(ll, dict) and ll.get("id") is not None:
                        indice.setdefault(str(ll["id"]), pos)
        if rol != "tool":
            out.append(m)
            i += 1
            continue
        tanda, suelto = [], False
        while i < len(mensajes) and mensajes[i].get("role") == "tool":
            r = mensajes[i]
            cid = r.get("tool_call_id", r.get("id"))
            pos = indice.get(str(cid), -1) if cid is not None else -1
            suelto |= pos < 0
            tanda.append((pos, r))
            i += 1
        if not suelto:
            tanda.sort(key=lambda x: x[0])
        out.extend(r for _, r in tanda)
    return out


def _herramienta_dump(t: dict) -> dict:
    """Una herramienta como ``ChatCompletionToolsParam.model_dump()``: type, function
    (name, description, parameters; strict y defer_loading solo si vienen)."""
    if not isinstance(t, dict) or not isinstance(t.get("function"), dict):
        raise ValueError("herramienta sin function")
    if t.get("type", "function") != "function":
        raise ValueError(f"herramienta de tipo {t.get('type')!r}")
    f = t["function"]
    if not isinstance(f.get("name"), str):
        raise ValueError("herramienta sin nombre")
    fn = {"name": f["name"], "description": f.get("description"),
          "parameters": f.get("parameters")}
    defer = t.get("defer_loading")
    for k in ("strict", "defer_loading"):
        v = f.get(k)
        if k == "defer_loading" and v is None:
            v = defer
        if v is not None:
            fn[k] = v
    out = {"type": "function", "function": fn}
    if defer is not None:
        out["defer_loading"] = defer
    return out


def entradas_codificador(pedido: dict) -> tuple[None, list, list | None, dict]:
    """Lo que ``tokenizer_q4.camino_servidor`` le pasa al codificador, sin vLLM (sin
    los ids del servidor: None)."""
    mensajes = _reordenar_resultados([dict(m) for m in pedido["messages"]])
    tools = pedido.get("tools")
    tools = None if tools is None else [_herramienta_dump(t) for t in tools]
    kw = {k: v for k, v in (pedido.get("chat_template_kwargs") or {}).items()
          if k in CLAVES_CODIFICADOR}
    if kw.get("reasoning_effort") == "none":
        kw["reasoning_effort"] = "off"
    return None, mensajes, tools, kw


def codificar(tk, cod, ventana: dict, esfuerzo: str = "high",
              cierre_pensamiento: bool = False, camino: str = "servidor") -> dict:
    """ids, máscara y cuentas de una ventana. ``cortes``: posición siguiente a cada
    ``<|im_end|>`` de un turno entrenado (donde se puede cortar entero). Con
    ``camino`` codificador, ``servidor`` es None (no se coteja)."""
    pesos = [peso(m) for m in ventana["messages"] if m.get("role") == "assistant"]
    if camino == "servidor":
        import tokenizer_q4 as tq

        ids_serv, mensajes, tools, kw = tq.camino_servidor(
            tk, pedido_de(ventana, esfuerzo))
    else:
        ids_serv, mensajes, tools, kw = entradas_codificador(
            pedido_de(ventana, esfuerzo))
    kw = dict(kw)
    kw.pop("add_generation_prompt", None)
    segs = cod(tk).encode(mensajes, tools=tools, add_generation_prompt=False, **kw)
    ids: list[int] = []
    mascara: list[int] = []
    cortes: list[int] = []
    # por token: 0 no es razonamiento; 1 razonamiento de un turno con peso 0; 2 con 1
    pensamiento: list[int] = []
    turno = -1
    for s in segs:
        if s.tag == "asst/role" and s.text.startswith(IM_START):
            turno += 1
        toks = tk.tokenize_segment(s.text, allow_special=s.allow_special) \
            if s.text else []
        entrena = s.trainable and turno >= 0 and turno < len(pesos) and pesos[turno]
        marca = 0
        if s.tag == TAG_PENSAMIENTO:
            if not s.allow_special:
                marca = 2 if entrena else 1
            entrena = entrena and cierre_pensamiento and s.text == THINK_C
        ids.extend(toks)
        mascara.extend([1 if entrena else 0] * len(toks))
        pensamiento.extend([marca] * len(toks))
        if entrena and s.tag == "asst/role" and s.text == IM_END:
            cortes.append(len(ids))
    if turno + 1 != len(pesos):
        raise ValueError(f"el render tiene {turno + 1} turnos del asistente, la "
                         f"ventana {len(pesos)}")
    gen = cod(tk).encode([], add_generation_prompt=True, **kw)
    gen_ids = [t for s in gen if s.tag == "gen"
               for t in tk.tokenize_segment(s.text, allow_special=s.allow_special)]
    return {"ids": ids, "mascara": mascara, "cortes": cortes,
            "pensamiento": pensamiento,
            "servidor": None if ids_serv is None else ids + gen_ids == list(ids_serv)}


def recortar(r: dict, largo_max: int, politica: str) -> tuple[int, str]:
    """Hasta dónde queda la ventana (0 = se descarta) y cómo."""
    if not r["cortes"]:
        return 0, "sin entrenados"
    fin = r["cortes"][-1]
    if not largo_max or fin <= largo_max:
        return fin, "entera" if fin == len(r["ids"]) else "cola"
    if politica == "descartar":
        return 0, "largo"
    entran = [c for c in r["cortes"] if c <= largo_max]
    return (entran[-1], "turnos") if entran else (0, "largo")


class Particion:
    def __init__(self, nombre: str) -> None:
        self.nombre = nombre
        self.ids = array.array("I")
        self.mascara = array.array("B")
        self.ventanas: list[dict] = []
        self.excluidas: dict[str, int] = {}
        self.ejemplos: dict[str, str] = {}
        self.razon = self.razon_p1 = self.asistente_p1 = 0
        self.servidor = 0

    def excluir(self, motivo: str, ident: str) -> None:
        self.excluidas[motivo] = self.excluidas.get(motivo, 0) + 1
        self.ejemplos.setdefault(motivo, ident)

    def agregar(self, ident: str, r: dict, fin: int, como: str) -> None:
        ids, mascara = r["ids"][:fin], r["mascara"][:fin]
        pens = r["pensamiento"][:fin]
        entrenados = sum(mascara)
        razon_p1 = pens.count(2)
        self.ventanas.append({"id": ident, "inicio": len(self.ids), "largo": fin,
                              "entrenados": entrenados, "razonamiento": razon_p1,
                              "recorte": como})
        self.ids.extend(ids)
        self.mascara.extend(mascara)
        self.razon += razon_p1 + pens.count(1)
        self.razon_p1 += razon_p1
        self.asistente_p1 += razon_p1 + entrenados

    def resumen(self) -> dict:
        largos = sorted(v["largo"] for v in self.ventanas)
        tokens = len(self.ids)
        entrenados = sum(v["entrenados"] for v in self.ventanas)
        return {
            "ventanas": len(self.ventanas),
            "excluidas": dict(sorted(self.excluidas.items())),
            "tokens": tokens,
            "entrenados": entrenados,
            "fraccion_entrenada": round(entrenados / tokens, 6) if tokens else 0.0,
            "razonamiento_tokens": self.razon,
            "fraccion_razonamiento_total": round(self.razon / tokens, 6)
            if tokens else 0.0,
            "fraccion_razonamiento_peso1": round(self.razon_p1 / self.asistente_p1, 6)
            if self.asistente_p1 else 0.0,
            "largo": {"min": largos[0] if largos else 0,
                      "mediana": percentil(largos, 50), "p90": percentil(largos, 90),
                      "max": largos[-1] if largos else 0},
            "servidor_iguales": self.servidor,
        }


def procesar(tk, cod, ruta: pathlib.Path, parte: Particion, a) -> None:
    rechazos: tuple[type[BaseException], ...] = (ValueError, TypeError, KeyError)
    if a.camino == "servidor":
        from vllm.exceptions import VLLMError

        rechazos += (VLLMError,)
    prefijos = tuple(p for p in a.excluir_maestros.split(",") if p)
    with open(ruta, encoding="utf-8") as f:
        for n, linea in enumerate(f, 1):
            if not linea.strip():
                continue
            ventana = json.loads(linea)
            ident = str((ventana.get("meta") or {}).get("id") or f"{ruta.name}:{n}")
            if excluida(ventana, prefijos):
                parte.excluir("maestro", ident)
                continue
            try:
                r = codificar(tk, cod, ventana, a.esfuerzo,
                              a.cierre_pensamiento == "si", a.camino)
            except rechazos as e:
                parte.excluir("render", f"{ident}: {type(e).__name__}")
                continue
            if r["servidor"] is False:
                raise SystemExit(f"{ident}: los ids no son los del camino del servidor")
            parte.servidor += r["servidor"] is True
            fin, como = recortar(r, a.largo_max, a.recorte)
            if not fin:
                parte.excluir(como, ident)
                continue
            parte.agregar(ident, r, fin, como)


def escribir(salida: pathlib.Path, partes: list[Particion]) -> dict[str, str]:
    import numpy as np

    salida.mkdir(parents=True, exist_ok=True)
    out = {}
    for p in partes:
        for nombre, arr, dtype in ((f"{p.nombre}.ids.npy", p.ids, np.uint32),
                                   (f"{p.nombre}.mascara.npy", p.mascara, np.uint8)):
            np.save(salida / nombre, np.frombuffer(arr.tobytes(), dtype=dtype),
                    allow_pickle=False)
            out[nombre] = sha_archivo(salida / nombre)
        nombre = f"{p.nombre}.ventanas.jsonl"
        (salida / nombre).write_text("".join(
            json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n"
            for v in p.ventanas), encoding="utf-8")
        out[nombre] = sha_archivo(salida / nombre)
    return out


def filas(p: Particion, r: dict, camino: str = "servidor") -> list[str]:
    bien = r["ventanas"] > 0 and r["entrenados"] > 0
    lg = r["largo"]
    if camino == "servidor":
        cotejo = (f"fila ajuste {p.nombre} servidor ok {r['servidor_iguales']} "
                  "ventanas con los ids del camino del servidor")
    else:
        cotejo = (f"fila ajuste {p.nombre} servidor --- camino codificador (sin vLLM):"
                  " sin cotejo por ventana; ver la fila igual-que")
    out = [
        f"fila ajuste {p.nombre} {'ok ' if bien else 'MAL'} {r['ventanas']} ventanas, "
        f"{r['tokens']:,} tokens, entrenados {r['entrenados']:,} "
        f"({100 * r['fraccion_entrenada']:.1f} %)",
        f"fila ajuste {p.nombre} razonamiento "
        f"{100 * r['fraccion_razonamiento_peso1']:.1f} % del asistente con peso 1, "
        f"{100 * r['fraccion_razonamiento_total']:.1f} % del total (en la entrada, "
        "con máscara 0)",
        f"fila ajuste {p.nombre} largo min {lg['min']:,} mediana {lg['mediana']:,} "
        f"p90 {lg['p90']:,} max {lg['max']:,} tokens del Qwen4",
        cotejo,
    ]
    if p.excluidas:
        out.append(f"fila ajuste {p.nombre} excluidas " + ", ".join(
            f"{k} {v} (p. ej. {p.ejemplos[k][:40]})" for k, v in sorted(
                p.excluidas.items())))
    return out


def argumentos() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--entrenamiento", type=pathlib.Path, required=True)
    ap.add_argument("--validacion", type=pathlib.Path, default=None)
    ap.add_argument("--salida", type=pathlib.Path, default=None)
    ap.add_argument("--tokenizer", type=pathlib.Path, default=None,
                    help="carpeta del tokenizer oficial [datos/q4-tok-oficial]")
    ap.add_argument("--excluir-maestros", default="local-qwen4",
                    help="prefijos de meta.teachers que sacan la ventana, con comas "
                    "('' no saca ninguna)")
    ap.add_argument("--largo-max", type=int, default=20480,
                    help="tokens; 0 sin máximo")
    ap.add_argument("--recorte", choices=("descartar", "turnos"), default="descartar")
    ap.add_argument("--cierre-pensamiento", choices=("no", "si"), default="no",
                    help="si: </think> de los turnos con peso 1 entra en la pérdida")
    ap.add_argument("--esfuerzo", choices=("high", "low", "xhigh", "off"),
                    default="high", help="reasoning_effort del render")
    ap.add_argument("--camino", choices=("servidor", "codificador"),
                    default="servidor",
                    help="codificador: sin vLLM (Colab), sin cotejo por ventana")
    ap.add_argument("--igual-que", type=pathlib.Path, default=None,
                    help="manifiesto.json de referencia: cada salida con su sha256")
    return ap


def cotejar_manifiesto(salidas: dict[str, str], ruta: pathlib.Path) -> list[str]:
    """Las salidas cuyo sha256 no es el del manifiesto ``ruta`` (o que faltan)."""
    ref = json.loads(ruta.read_text(encoding="utf-8"))["salidas"]
    return sorted(k for k in set(ref) | set(salidas) if ref.get(k) != salidas.get(k))


def main(argv: list[str] | None = None) -> None:
    a = argumentos().parse_args(argv)
    if a.largo_max < 0:
        raise SystemExit("--largo-max >= 0")
    if a.igual_que is not None and not a.igual_que.is_file():
        raise SystemExit(f"no existe {a.igual_que}")
    tok_dir = a.tokenizer or candado_gpu.datos() / "q4-tok-oficial"
    entradas = {"entrenamiento": a.entrenamiento, "validacion": a.validacion}
    for ruta in (p for p in entradas.values() if p is not None):
        if not ruta.is_file():
            raise SystemExit(f"no existe {ruta}")
    for nombre in ARCHIVOS_TOKENIZER:
        if not (tok_dir / nombre).is_file():
            raise SystemExit(f"no hay {nombre} en {tok_dir}")
    salida = a.salida or (candado_gpu.datos() / "t" / "ajuste"
                          / a.entrenamiento.resolve().parent.name)
    tk, cod = cargar_tokenizer(tok_dir)
    print(f"fila ajuste entrada ok {type(tk).__name__}; maestros fuera "
          f"{a.excluir_maestros or '(ninguno)'}; largo max {a.largo_max} "
          f"({a.recorte}); cierre del pensamiento {a.cierre_pensamiento}; "
          f"esfuerzo {a.esfuerzo}; camino {a.camino}", flush=True)
    partes = []
    for nombre, ruta in entradas.items():
        if ruta is None:
            continue
        p = Particion(nombre)
        procesar(tk, cod, ruta, p, a)
        partes.append(p)
    resumenes = {p.nombre: p.resumen() for p in partes}
    salidas = escribir(salida, partes)
    opciones = {k: (str(v) if isinstance(v, pathlib.Path) else v)
                for k, v in vars(a).items()
                if k not in ("entrenamiento", "validacion", "salida", "tokenizer",
                             "camino", "igual_que")}
    manifiesto = {
        "herramienta": {"nombre": pathlib.Path(__file__).name,
                        "sha256": sha_archivo(pathlib.Path(__file__))},
        "entradas": {k: {"archivo": v.name, "sha256": sha_archivo(v)}
                     for k, v in entradas.items() if v is not None},
        "tokenizer": {n: sha_archivo(tok_dir / n) for n in ARCHIVOS_TOKENIZER},
        "opciones": opciones,
        "mascara": "1 en contenido, llamadas y <|im_end|> de los turnos con peso 1"
                   + ("; y su </think>" if a.cierre_pensamiento == "si" else ""),
        "salidas": salidas,
        "resumen": resumenes,
    }
    (salida / "manifiesto.json").write_text(
        json.dumps(manifiesto, ensure_ascii=False, sort_keys=True, indent=1) + "\n",
        encoding="utf-8")
    malos = []
    for p in partes:
        for f in filas(p, resumenes[p.nombre], a.camino):
            print(f, flush=True)
            if " MAL " in f:
                malos.append(p.nombre)
    if a.igual_que is not None:
        distintas = cotejar_manifiesto(salidas, a.igual_que)
        print(f"fila ajuste igual-que {'MAL' if distintas else 'ok '} "
              f"{len(salidas) - len(distintas)} de {len(salidas)} salidas con el sha256"
              f" de {a.igual_que.name}" + (f"; distintas: {', '.join(distintas)}"
                                           if distintas else ""), flush=True)
        if distintas:
            malos.append("igual-que")
    print(f"fila ajuste salida {'ok ' if not malos else 'MAL'} {salida} "
          f"(manifiesto {sha_archivo(salida / 'manifiesto.json')[:12]})", flush=True)
    if malos:
        raise SystemExit(f"mal: {', '.join(malos)}")


if __name__ == "__main__":
    main()
