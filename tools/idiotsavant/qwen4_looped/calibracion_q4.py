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
import json
import pathlib
import random
import sys

import numpy as np

DATASET = "nebius/SWE-rebench-openhands-trajectories"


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


def desde_hf(largo: int, semilla: int):
    """Una trayectoria por repo, cortada despues de un turno del asistente."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    ruta = hf_hub_download(DATASET, "trajectories.parquet", repo_type="dataset")
    rng = random.Random(semilla)
    pf = pq.ParquetFile(ruta)
    grupos = list(range(pf.metadata.num_row_groups))
    rng.shuffle(grupos)
    vistos = set()
    columnas = ["repo", "trajectory", "tools"]
    for g in grupos:
        for lote in pf.iter_batches(batch_size=32, row_groups=[g], columns=columnas):
            filas = lote.to_pylist()
            rng.shuffle(filas)
            for f in filas:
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


def juntar(fuente, tok, extra: dict, n: int, largo: int) -> tuple[np.ndarray, dict]:
    """Los ultimos `largo` tokens de las primeras n conversaciones que llegan."""
    out, cortas, malas = [], 0, 0
    for mensajes, tools in fuente:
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
    forma = (0, largo)
    return (np.stack(out) if out else np.zeros(forma, np.int32)), dict(
        cortas=cortas, con_error=malas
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
        fuente_it = (
            desde_hf(a.largo, a.semilla)
            if a.desde_hf
            else desde_jsonl(a.conversaciones)
        )
        arr, descartes = juntar(fuente_it, tok, extra, a.n + a.apartar, a.largo)

    calib, evalua = partir(arr, a.apartar)
    if not len(calib):
        raise SystemExit(f"ninguna conversacion llega a {a.largo} tokens: {descartes}")
    salida = pathlib.Path(a.salida)
    np.save(salida, calib)
    np.save(salida.with_suffix(".eval.npy"), evalua)
    ficha = dict(
        vars(a), calibracion=len(calib), evaluacion=len(evalua), plantilla=extra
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
