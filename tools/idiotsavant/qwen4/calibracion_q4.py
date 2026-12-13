"""Arma la calibracion de Qwen4 (.npy int32 [N, L]) y aparta secuencias para evaluar.

Hija de reproducir/calibracion.py del 27B. Lo que cambia con Qwen4:

- El vocabulario BPE, los merges y los tokens agregados son los del 27B (comparado
  archivo contra archivo), pero la plantilla de chat es otra: abre con una linea de
  sistema con el esfuerzo de razonamiento y conserva el razonamiento de los turnos
  anteriores. Los ids de la calibracion del 27B son validos, el encuadre no.
- El tokenizer oficial (Qwen4Tokenizer, tiktoken) pide trust_remote_code. Aca se usa
  por defecto el de tokenizer-compat/ del repo del modelo, que es tokenizer.json mas
  plantilla jinja. --remoto usa el oficial: ejecuta codigo del repo del modelo.
- Se apartan secuencias para evaluar (PLAN, fase 0): salen de conversaciones distintas
  a las de calibracion, no de un recorte de las mismas.

Fuentes, de la mas propia a la mas barata:

    --conversaciones charlas.jsonl   una conversacion por linea, formato de OpenAI
                                     {"messages": [...], "tools": [...]}
    --desde-hf                       trayectorias publicas de agentes de codigo
                                     (nebius/SWE-rebench-openhands-trajectories, ~2 GB)
    --desde-npy calib_256x4096.npy   los ids del 27B tal cual: mismo vocabulario y
                                     encuadre de la plantilla vieja. Para una primera
                                     pasada, no para la receta final.

Uso:
    python calibracion_q4.py --tokenizer /datos/q4/tokenizer-compat --desde-hf \
        --salida calib_q4.npy --n 256 --largo 4096 --apartar 16

Deja calib_q4.npy, calib_q4.eval.npy y calib_q4.json con lo que se uso para armarlas.
"""

import argparse
import contextlib
import hashlib
import json
import pathlib
import random
import re
import sys

import numpy as np

DATASET = "nebius/SWE-rebench-openhands-trajectories"
REVISION = "35455389ab51bf5e2306bfd436ef72d0f98bf882"  # la de datos/calib.npy


def normalizar(mensajes: list[dict]) -> list[dict]:
    """Argumentos de las tool calls de texto JSON a diccionario, como al servir."""
    for m in mensajes:
        for tc in m.get("tool_calls") or []:
            f = tc.get("function", tc)
            if isinstance(f.get("arguments"), str):
                with contextlib.suppress(ValueError):
                    f["arguments"] = json.loads(f["arguments"])
    return mensajes


def tokenizar(tok, mensajes: list[dict], tools, extra: dict) -> list[int]:
    ids = tok.apply_chat_template(
        normalizar(mensajes),
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
        **extra,
    )
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def desde_jsonl(ruta: str):
    with open(ruta) as f:
        for linea in f:
            if linea.strip():
                c = json.loads(linea)
                yield c["messages"], c.get("tools")


def _sin_nulos(o):
    return {k: v for k, v in o.items() if v is not None}


def parquet_nebius(revision: str = REVISION, cache_dir: str | None = None) -> str:
    """El parquet del dataset en esa revision (commit de HF), sin telemetria."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(DATASET, "trajectories.parquet", repo_type="dataset",
                           revision=revision, cache_dir=cache_dir)


def desde_hf(largo: int, semilla: int, ruta: str | None = None,
             ids: list | None = None):
    """Una trayectoria por repo, cortada despues de un turno del asistente.

    `ids`, si se pasa, junta (grupo de filas, fila dentro del grupo, repo) de cada
    trayectoria entregada, en orden."""
    import pyarrow.parquet as pq
    ruta = ruta or parquet_nebius()
    rng = random.Random(semilla)
    pf = pq.ParquetFile(ruta)
    grupos = list(range(pf.metadata.num_row_groups))
    rng.shuffle(grupos)
    vistos = set()
    columnas = ["repo", "trajectory", "tools"]
    for g in grupos:
        base = 0
        for lote in pf.iter_batches(batch_size=32, row_groups=[g], columns=columnas):
            filas = list(enumerate(lote.to_pylist(), base))
            base += len(filas)
            rng.shuffle(filas)
            for fila, f in filas:
                if f["repo"] in vistos:
                    continue
                recorte = recortar(f["trajectory"], 3 * largo, rng)
                if recorte is None:
                    continue
                tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": x["function"]["name"],
                            "description": x["function"]["description"],
                            "parameters": json.loads(
                                json.dumps(x["function"]["parameters"]),
                                object_hook=_sin_nulos,
                            ),
                        },
                    }
                    for x in (f["tools"] or [])
                ]
                vistos.add(f["repo"])
                if ids is not None:
                    ids.append((g, fila, f["repo"]))
                yield recorte, tools


def recortar(msgs: list[dict], min_caracteres: int, rng) -> list[dict] | None:
    """Prefijo que termina en un turno del asistente y junta min_caracteres; None si
    la trayectoria no llega."""
    acum, cortes = 0, []
    for i, m in enumerate(msgs):
        acum += len(m.get("content") or "") + sum(
            len((tc.get("function") or {}).get("arguments") or "")
            for tc in (m.get("tool_calls") or [])
        )
        if m["role"] == "assistant" and i > 1 and acum >= min_caracteres:
            cortes.append(i)
    if not cortes:
        return None
    limpios = []
    for m in msgs[: rng.choice(cortes) + 1]:
        d = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            d["tool_calls"] = [
                {
                    "id": t["id"],
                    "type": "function",
                    "function": {
                        "name": t["function"]["name"],
                        "arguments": t["function"]["arguments"],
                    },
                }
                for t in m["tool_calls"]
            ]
        if m["role"] == "tool":
            d["tool_call_id"] = m.get("tool_call_id") or ""
        limpios.append(d)
    return limpios


IM_START, IM_END = "<|im_start|>", "<|im_end|>"
_TC = re.compile(r"<tool_call>\n<function=(.*?)>\n(.*?)</function>\n</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=(.*?)>\n(.*?)\n</parameter>\n", re.S)
_RESP = re.compile(r"<tool_response>\n(.*?)\n</tool_response>", re.S)


def sha256(ruta) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def turnos_27b(texto: str) -> tuple[list[dict], bool]:
    """Los turnos completos de una ventana del 27B (plantilla de Qwen3.x) como mensajes.

    Se descarta el pedazo cortado del principio. Las respuestas de herramientas, que
    alla van en un turno user con <tool_response>, pasan a mensajes tool; el
    razonamiento y las tool calls (el mismo XML que Qwen4) a reasoning_content y
    tool_calls. Devuelve tambien si el ultimo turno del asistente quedo abierto (la
    ventana termina antes de su <|im_end|>).
    """
    msgs, abierto, k = [], False, 0
    for s in texto.split(IM_START)[1:]:
        rol, _, cuerpo = s.partition("\n")
        cerrado = IM_END in cuerpo
        cuerpo = cuerpo.split(IM_END)[0]
        if rol == "user" and cuerpo.startswith("<tool_response>"):
            for r in _RESP.findall(cuerpo):
                msgs.append({"role": "tool", "tool_call_id": f"c{k}", "content": r})
                k += 1
            continue
        if rol != "assistant":
            msgs.append({"role": rol, "content": cuerpo})
            continue
        m = {"role": "assistant"}
        if cuerpo.startswith("<think>"):
            razon, sep, cuerpo = cuerpo[len("<think>") :].partition("</think>")
            if not sep:
                raise ValueError("ventana cortada dentro del razonamiento")
            m["reasoning_content"] = razon
        m["content"] = cuerpo.split("<tool_call>")[0]
        llamadas = [
            {"id": f"c{k + j}", "type": "function",
             "function": {"name": nombre, "arguments": dict(_PARAM.findall(params))}}
            for j, (nombre, params) in enumerate(_TC.findall(cuerpo))
        ]
        if llamadas:
            m["tool_calls"] = llamadas
        msgs.append(m)
        if not cerrado:
            abierto = True
            break
    return msgs, abierto


def _cabeza_27b(cabeza: str, siguiente: str) -> list[tuple[str, bool]]:
    """El pedazo cortado del principio de una ventana del 27B, en segmentos (texto,
    especial) como los arma la plantilla de Qwen4: datos sin especiales, andamiaje
    con. `siguiente` es el rol del primer turno completo: antes de un user (el primer
    mensaje de la trayectoria) va el sistema; antes de un tool, el asistente; antes
    de un assistant, una respuesta de herramienta o el texto del usuario."""
    segs: list[tuple[str, bool]] = []
    if not cabeza:
        return segs
    resto, _, _ = cabeza.rpartition(IM_END)
    if "</tool_response>" in cabeza:  # cola de un turno de herramientas
        primera, _, cola = resto.partition("\n</tool_response>")
        segs += [(primera, False), (f"\n{IM_END}\n", True)]
        for r in _RESP.findall(cola):
            segs += [(f"{IM_START}tool\n", True), (r, False), (f"\n{IM_END}\n", True)]
        return segs
    if siguiente == "user":  # cola del sistema (con las tools de Qwen3.x), tal cual
        return [(resto, False), (f"{IM_END}\n", True)]
    if siguiente == "assistant" and "<tool_call>" not in cabeza and "</think>" not in (
        cabeza
    ):  # cola del texto de un usuario
        return [(resto, False), (f"{IM_END}\n", True)]
    # cola de un turno del asistente: razonamiento, contenido, tool calls
    if "</think>" in resto:
        razon, _, resto = resto.partition("</think>")
        segs += [(razon.strip(), False), ("</think>", True)]
    primera, cierre = resto.find("<tool_call>"), resto.find("</tool_call>")
    if cierre >= 0 and (primera < 0 or cierre < primera):  # cortada en una tool call
        cuerpo, _, resto = resto.partition("</tool_call>")
        segs += [(cuerpo, False), ("</tool_call>", True)]
    contenido = resto.split("<tool_call>")[0].strip()
    segs.append((contenido, False))
    for nombre, params in _TC.findall(resto):
        cuerpo = f"<function={nombre}>\n{params}</function>\n"
        segs += [("<tool_call>\n", True), (cuerpo, False), ("</tool_call>", True)]
    return segs + [(IM_END, True), ("\n", True)]


def de_27b(tok, ventana, extra: dict) -> list[int]:
    """Una ventana del 27B re-renderizada con la plantilla de Qwen4.

    Los turnos completos pasan por el codificador de la plantilla (sin la linea de
    sistema: la ventana empieza cortada, como en el 27B); el pedazo cortado del
    principio se rearma con las mismas reglas. Cada segmento se tokeniza aparte, con
    especiales solo en el andamiaje, como `apply_chat_template(tokenize=True)`.
    """
    texto = tok.decode(list(map(int, ventana)))
    cabeza, _, _ = texto.partition(IM_START)
    msgs, abierto = turnos_27b(texto)
    siguiente = msgs[0]["role"] if msgs else ""
    segs = _cabeza_27b(cabeza, siguiente)
    if msgs:
        import importlib

        cod = importlib.import_module(type(tok).__module__).Qwen4ChatEncoder(tok)
        turnos = [
            (x.text, x.allow_special)
            for x in cod.encode(msgs, add_generation_prompt=False, **extra)
            if not x.tag.startswith("sys/")
        ]
        if abierto:
            if [t for t, _ in turnos[-2:]] != [IM_END, "\n"]:
                raise ValueError("turno abierto que no termina en </think>")
            turnos = turnos[:-2]
        segs += turnos
    return [i for t, e in segs if t for i in tok.tokenize_segment(t, allow_special=e)]


def juntar(fuente, tok, extra: dict, n: int, largo: int) -> tuple[np.ndarray, dict]:
    """Los ultimos `largo` tokens de las primeras n conversaciones que llegan; en
    `usadas`, el orden (desde 0) de cada una entre las que entrego la fuente."""
    out, cortas, malas, usadas = [], 0, 0, []
    for k, (mensajes, tools) in enumerate(fuente):
        if len(out) >= n:
            break
        try:
            ids = tokenizar(tok, mensajes, tools, extra)
        except Exception as e:  # noqa: BLE001
            malas += 1
            print(f"se saltea ({type(e).__name__}: {e})", file=sys.stderr)
            continue
        if len(ids) < largo:
            cortas += 1
            continue
        out.append(np.asarray(ids[-largo:], np.int32))
        usadas.append(k)
    forma = (0, largo)
    return (np.stack(out) if out else np.zeros(forma, np.int32)), dict(
        cortas=cortas, con_error=malas, usadas=usadas
    )


def partir(arr: np.ndarray, apartar: int) -> tuple[np.ndarray, np.ndarray]:
    """Las ultimas `apartar` filas son de evaluacion; nunca quedan en la calibracion."""
    if apartar <= 0:
        return arr, arr[:0]
    if len(arr) <= apartar:
        raise SystemExit(f"hay {len(arr)} secuencias y se pidio apartar {apartar}")
    return arr[:-apartar], arr[-apartar:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", default="", help="tokenizer-compat/ del modelo")
    ap.add_argument(
        "--remoto",
        action="store_true",
        help="tokenizer oficial del repo del modelo: ejecuta su codigo",
    )
    fuente = ap.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--conversaciones", help="JSONL propio")
    fuente.add_argument("--desde-hf", action="store_true", help=f"desde {DATASET}")
    fuente.add_argument("--desde-npy", help="ids del 27B, sin volver a tokenizar")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--n", type=int, default=256, help="secuencias de calibracion")
    ap.add_argument("--largo", type=int, default=4096, help="tokens por secuencia")
    ap.add_argument("--apartar", type=int, default=16, help="secuencias de evaluacion")
    ap.add_argument("--semilla", type=int, default=1234)
    ap.add_argument("--revision", default=REVISION,
                    help=f"commit de {DATASET} en HF (fijo: reproducible)")
    ap.add_argument(
        "--esfuerzo",
        default="",
        choices=["", "xhigh", "high", "low", "off"],
        help="reasoning_effort de la plantilla; vacio es el que trae (high)",
    )
    ap.add_argument(
        "--sin-razonamiento-previo",
        action="store_true",
        help="preserve_thinking=false, si asi se va a servir",
    )
    a = ap.parse_args()

    extra = {}
    if a.esfuerzo:
        extra["reasoning_effort"] = a.esfuerzo
    if a.sin_razonamiento_previo:
        extra["preserve_thinking"] = False

    if a.desde_npy:
        arr, descartes = np.load(a.desde_npy).astype(np.int32), {}
        if arr.ndim != 2:
            raise SystemExit(f"{a.desde_npy}: se esperaba [N, L], hay {arr.shape}")
        arr = arr[: a.n + a.apartar, -a.largo :]
    else:
        if not a.tokenizer:
            ap.error("--tokenizer hace falta salvo con --desde-npy")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=a.remoto)
        filas: list = []
        if a.desde_hf:
            parquet = parquet_nebius(a.revision)
            fuente_it = desde_hf(a.largo, a.semilla, parquet, filas)
        else:
            fuente_it = desde_jsonl(a.conversaciones)
        arr, descartes = juntar(fuente_it, tok, extra, a.n + a.apartar, a.largo)
        if a.desde_hf:
            descartes["parquet_sha256"] = sha256(parquet)
            descartes["filas"] = [filas[k] for k in descartes.pop("usadas")]

    calib, evalua = partir(arr, a.apartar)
    if not len(calib):
        raise SystemExit(f"ninguna conversacion llega a {a.largo} tokens: {descartes}")
    salida = pathlib.Path(a.salida)
    np.save(salida, calib)
    np.save(salida.with_suffix(".eval.npy"), evalua)
    ficha = dict(
        vars(a), calibracion=len(calib), evaluacion=len(evalua), plantilla=extra,
        sha256={p.name: sha256(p) for p in (salida, salida.with_suffix(".eval.npy"))},
    )
    salida.with_suffix(".json").write_text(json.dumps(ficha | descartes, indent=1))
    print(
        f"{len(calib)} de calibracion y {len(evalua)} de evaluacion, "
        f"{calib.shape[1]} tokens -> {salida} ({descartes})"
    )
    if len(calib) < a.n:
        print(f"AVISO: se pidieron {a.n} de calibracion y hay {len(calib)}")


if __name__ == "__main__":
    main()
