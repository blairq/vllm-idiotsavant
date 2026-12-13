"""Tiempo de la plantilla de chat y del tokenizer del Qwen4 en CPU, sin placa.

    lanzar_q4.py herramienta tokenizer --fondo -- [--rep 15] [--hilos 4]
        [--opencode DIR] [--prefill-tok-s 8900]

El servidor (``tokenizer_mode`` qwen4, ``vllm/renderers/qwen4.py``) arma cada pedido de
chat con el codificador nativo del checkpoint (``Qwen4ChatEncoder`` de
``datos/q4-tok-oficial/encoding_qwen4.py``, Python, sin Jinja) y tokeniza cada segmento
con tiktoken (``Qwen4Tokenizer._encode_chat_segments``). Cada pedido pasa por el mismo
camino que en el servidor: ``ChatCompletionRequest`` de vLLM (pydantic), las
herramientas con ``model_dump`` (``online_renderer.py`` ``render_chat``), los
argumentos de plantilla de ``build_chat_params`` y
``Qwen4Renderer._apply_chat_template`` (el código del servidor, con un renderer mínimo
que solo da el tokenizer). Los pedidos grabados traen los ``prompt_token_ids`` que
devolvió el servidor (el Grabador pide ``return_token_ids``): se comparan id por id y,
si difieren, la fila dice desde dónde y el texto de cada lado va a
``datos/t/adj/tokenizer_CASO.txt``. Se mide:

- ``servidor``: ese camino entero (validar el pedido, armar los argumentos, render y
  tokenizado), que es lo que paga el servidor por pedido;
- ``render`` y ``tokenizar`` por separado, con las mismas entradas que le llegan al
  tokenizer (la fila sale MAL si los ids no son los del camino del servidor);
- ``BPE de una llamada``: tiktoken sobre el texto entero de una vez.

Casos:

1. Tres prompts sintéticos de la batería (``pruebas_q4.py``: el documento y el pedido de
   prosa; 1, 7 y 22 copias del documento, ~1,5k, ~10k y ~31k tokens).
2. Tres pedidos reales grabados de opencode (``datos/t/opencode/*/sesiones/*/
   pedidos.jsonl``, solo lectura: el de prompt más corto, el del medio y el más largo
   de ``/v1/chat/completions``). Cuenta contra el ``usage.prompt_tokens`` que devolvió
   el servidor (MAL si no coincide) y, con el pedido anterior de la misma sesión,
   cuántos tokens del principio comparten (lo que una caché por prefijo se ahorraría).
3. ``--hilos`` llamadas a la vez sobre el prompt de ~31k: cuánto escala con hilos.

Por caso: mediana y p90 de ``--rep`` repeticiones (ms), tokens por segundo y el camino
del servidor como porcentaje del tiempo de lectura de prompt de esos tokens a
``--prefill-tok-s``. Filas ``fila tok ...`` (las toma el panel), ``fila tok rss`` (MAL
sobre 2 GB) y ``fila tokenizer ok|MAL``. Resultados en
``datos/t/tokenizer/tokenizer_q4.json``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import pathlib
import re
import resource
import sys
import time
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402

PREFILL_TOK_S = 8900.0
RSS_MAX_MB = 2048
RUTA_CHAT = "/v1/chat/completions"
# lo que el middleware P68/P69 (long_ctx_tool_adherence.py) le pegaba al ultimo mensaje
# de los pedidos con tools del Qwen4 hasta DECISIONES 46: los pedidos grabados antes
# traen esos tokens en los ids del servidor y el camino de hoy no
MARCA_P69 = "[SYSTEM REMINDER — FORMAT REQUIREMENT]"
CLAVES_CODIFICADOR = ("add_generation_prompt", "enable_thinking", "reasoning_effort",
                      "preserve_thinking")
# nombre, copias del documento, minimo y maximo de tokens
SINTETICOS = (("1,5k", 1, 1000, 2500), ("10k", 7, 9500, 12000),
              ("31k", 22, 28000, 34000))


def percentil(xs: list[float], p: float) -> float:
    """Percentil por rango más cercano (p en 0..100)."""
    if not xs:
        raise ValueError("sin datos")
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(-(-p * len(s) // 100)) - 1))
    return s[k]


def mediana(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def prefijo_comun(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def leer_pedidos(raiz: pathlib.Path) -> list[dict]:
    """Por cada pedido de chat grabado y respondido: archivo, linea y tokens de
    prompt del ``usage`` (sin guardar los mensajes: RSS bajo)."""
    out = []
    for f in sorted(raiz.glob("*/sesiones/*/pedidos.jsonl")):
        with f.open() as fh:
            for i, linea in enumerate(fh):
                try:
                    r = json.loads(linea)
                except json.JSONDecodeError:
                    continue
                uso = (r.get("respuesta") or {}).get("usage") or {}
                if (r.get("ruta") == RUTA_CHAT and r.get("estado") == 200
                        and isinstance(uso.get("prompt_tokens"), int)
                        and isinstance(r.get("pedido"), dict)):
                    out.append({"archivo": str(f), "linea": i,
                                "tokens": uso["prompt_tokens"]})
    return out


def elegir(pedidos: list[dict]) -> list[dict]:
    """El de prompt más corto, el del medio y el más largo."""
    if len(pedidos) < 3:
        raise SystemExit(f"hay {len(pedidos)} pedidos de opencode grabados, hacen "
                         "falta 3")
    s = sorted(pedidos, key=lambda p: (p["tokens"], p["archivo"], p["linea"]))
    return [s[0], s[len(s) // 2], s[-1]]


def linea_de(archivo: str, n: int) -> dict:
    with open(archivo) as fh:
        for i, linea in enumerate(fh):
            if i == n:
                return json.loads(linea)
    raise SystemExit(f"{archivo}: no hay linea {n}")


def ids_grabados(registro: dict) -> list[int] | None:
    """Los ``prompt_token_ids`` que devolvió el servidor (el Grabador pide
    ``return_token_ids``), del primer trozo del SSE grabado que los trae."""

    def buscar(x):
        if isinstance(x, dict):
            if isinstance(x.get("prompt_token_ids"), list):
                return x["prompt_token_ids"]
            x = list(x.values())
        if isinstance(x, list):
            for v in x:
                if isinstance(v, (dict, list)):
                    r = buscar(v)
                    if r is not None:
                        return r
        return None

    for linea in (registro.get("sse") or "").splitlines():
        if linea.startswith("data: ") and "prompt_token_ids" in linea:
            try:
                r = buscar(json.loads(linea[6:]))
            except json.JSONDecodeError:
                continue
            if r is not None:
                return r
    return None


def donde_difieren(tk, nuestros: list[int], servidor: list[int],
                   contexto: int = 40) -> tuple[int, str, str]:
    """Primera posición distinta y el texto de cada lado desde un poco antes."""
    i = prefijo_comun(nuestros, servidor)
    a = max(0, i - 5)
    return (i, tk.decode(nuestros[a:i + contexto]),
            tk.decode(servidor[a:i + contexto]))


def camino_servidor(tk, pedido: dict) -> tuple[list[int], list, list | None, dict]:
    """Los ids que arma el servidor para ``pedido`` (su código) y las entradas que le
    llegan a ``Qwen4Tokenizer.apply_chat_template``: mensajes, herramientas y
    argumentos (los cambios de ``Qwen4Renderer._apply_chat_template``)."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.qwen4 import Qwen4Renderer, _reorder_tool_results

    req = ChatCompletionRequest.model_validate(pedido)
    herramientas = (None if req.tools is None
                    else [t.model_dump() for t in req.tools])
    params = req.build_chat_params(None, "auto").with_defaults(
        {"tools": herramientas, "tokenize": False})
    mensajes = _reorder_tool_results(req.messages)
    renderer = types.SimpleNamespace(get_tokenizer=lambda: tk)
    ids = Qwen4Renderer._apply_chat_template(renderer, mensajes, params)
    kw = params.get_apply_chat_template_kwargs()
    if "thinking" in kw:
        kw["enable_thinking"] = kw.pop("thinking")
    if kw.get("reasoning_effort") == "none":
        kw["reasoning_effort"] = "off"
    tools = kw.pop("tools", None)
    kw = {k: v for k, v in kw.items() if k in CLAVES_CODIFICADOR}
    return list(ids), [dict(m) for m in mensajes], tools, kw


class Caso:
    def __init__(self, nombre: str, pedido: dict,
                 esperado: int | None = None) -> None:
        self.nombre, self.pedido, self.esperado = nombre, pedido, esperado


def medir(tk, codificador, caso: Caso, rep: int) -> dict:
    """``rep`` veces: el camino del servidor entero, el render y el tokenizado por
    segmentos con sus mismas entradas, y el BPE de una sola llamada."""
    serv, rend, tokz, bpe = [], [], [], []
    ids_serv = ids = None
    for _ in range(rep):
        pedido = copy.deepcopy(caso.pedido)
        t0 = time.perf_counter()
        ids_serv, mensajes, tools, kw = camino_servidor(tk, pedido)
        serv.append((time.perf_counter() - t0) * 1e3)
        mensajes = copy.deepcopy(mensajes)
        gen = kw.pop("add_generation_prompt", True)
        t0 = time.perf_counter()
        segs = codificador(tk).encode(mensajes, tools=tools,
                                      add_generation_prompt=gen, **kw)
        t1 = time.perf_counter()
        ids = tk._encode_chat_segments(segs)
        t2 = time.perf_counter()
        rend.append((t1 - t0) * 1e3)
        tokz.append((t2 - t1) * 1e3)
        texto = "".join(s.text for s in segs)
        t0 = time.perf_counter()
        tk.model.encode(texto, allowed_special="all")
        bpe.append((time.perf_counter() - t0) * 1e3)
    return {"tokens": len(ids_serv), "igual": ids == ids_serv, "ids": ids_serv,
            "servidor": serv, "render": rend, "tokenizar": tokz, "bpe": bpe}


def fila_caso(nombre: str, r: dict, prefill: float,
              extra: str = "") -> tuple[bool, str]:
    n = r["tokens"]
    claves = ("servidor", "render", "tokenizar", "bpe")
    med = {k: mediana(r[k]) for k in claves}
    p90 = {k: percentil(r[k], 90) for k in claves}
    pct = 100 * (med["servidor"] / 1e3) / (n / prefill)
    tps = n / (med["servidor"] / 1e3)
    aviso = r["igual"] and "aviso" in r
    bien = r["igual"] and (r.get("cuenta_ok", True) or aviso)
    etiqueta = "MAL" if not bien else "AVISO" if aviso else "ok "
    r.update(mediana=med, p90=p90, pct_prefill=pct, tok_s=tps)
    return bien, (
        f"fila tok {nombre} {etiqueta} {n} tokens{extra}; camino "
        f"del servidor med {med['servidor']:.2f} p90 {p90['servidor']:.2f} ms "
        f"({tps:,.0f} tok/s; {pct:.2f} % del prefill a {prefill:,.0f} tok/s); "
        f"render med {med['render']:.2f} p90 {p90['render']:.2f} ms; tokenizar med "
        f"{med['tokenizar']:.2f} p90 {p90['tokenizar']:.2f} ms; BPE de una llamada "
        f"{med['bpe']:.2f} ms"
        + ("" if r["igual"] else "; segmentos != camino del servidor"))


def hilos(tk, caso: Caso, n: int, rep: int) -> tuple[float, float]:
    """Mediana de una llamada sola y de ``n`` a la vez (tiempo de pared)."""
    solo, juntos = [], []

    def una(_=None) -> None:
        camino_servidor(tk, copy.deepcopy(caso.pedido))

    with concurrent.futures.ThreadPoolExecutor(n) as ex:
        for _ in range(rep):
            t0 = time.perf_counter()
            una()
            solo.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            list(ex.map(una, range(n)))
            juntos.append(time.perf_counter() - t0)
    return mediana(solo) * 1e3, mediana(juntos) * 1e3


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def sinteticos() -> list[Caso]:
    import pruebas_q4 as pq

    out = []
    for nombre, copias, _, _ in SINTETICOS:
        texto = ("\n\n".join([pq.DOCUMENTO] * copias) + "\n---\n\n"
                 + pq.PEDIDOS["prosa"])
        pedido = {"model": "q4", "messages": [{"role": "user", "content": texto}],
                  "chat_template_kwargs": {"reasoning_effort": pq.ESFUERZO}}
        out.append(Caso(f"sintetico {nombre}", pedido))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rep", type=int, default=15)
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--opencode", type=pathlib.Path, default=None)
    ap.add_argument("--prefill-tok-s", type=float, default=PREFILL_TOK_S)
    ap.add_argument("--tokenizer", type=pathlib.Path, default=None)
    ap.add_argument("--salida", type=pathlib.Path, default=None)
    a = ap.parse_args(argv)
    datos = candado_gpu.datos()
    tok_dir = a.tokenizer or datos / "q4-tok-oficial"
    raiz = a.opencode or datos / "t" / "opencode"
    salida = a.salida or datos / "t" / "tokenizer" / "tokenizer_q4.json"
    if a.rep < 3 or a.hilos < 2:
        raise SystemExit("--rep >= 3 y --hilos >= 2")
    if not (tok_dir / "tiktoken.model").is_file():
        raise SystemExit(f"no hay tokenizer en {tok_dir}")

    t0 = time.perf_counter()
    import tiktoken
    import transformers
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    carga = time.perf_counter() - t0
    codificador = getattr(sys.modules[type(tk).__module__], "Qwen4ChatEncoder", None)
    if codificador is None or not hasattr(tk, "_encode_chat_segments"):
        raise SystemExit(f"{type(tk).__name__}: no es el Qwen4Tokenizer nativo")
    print(f"fila tok entorno ok {type(tk).__name__} (lento de transformers sobre "
          f"tiktoken {tiktoken.__version__}, transformers {transformers.__version__}); "
          f"carga {carga:.1f} s; {a.rep} repeticiones", flush=True)

    malos: list[str] = []
    resultados: dict = {"prefill_tok_s": a.prefill_tok_s, "rep": a.rep, "casos": {}}

    def anotar(nombre: str, r: dict, extra: str = "") -> None:
        bien, fila = fila_caso(nombre, r, a.prefill_tok_s, extra)
        print(fila, flush=True)
        if not bien:
            malos.append(nombre)
        resultados["casos"][nombre] = {k: v for k, v in r.items() if k != "ids"}

    casos = sinteticos()
    for caso, (_, _, minimo, maximo) in zip(casos, SINTETICOS):
        r = medir(tk, codificador, caso, a.rep)
        if not minimo <= r["tokens"] <= maximo:
            raise SystemExit(f"{caso.nombre}: {r['tokens']} tokens, fuera de "
                             f"{minimo}..{maximo}")
        anotar(caso.nombre, r)
    largo = casos[-1]

    pedidos = leer_pedidos(raiz)
    elegidos = elegir(pedidos)
    print(f"fila tok opencode ok {len(pedidos)} pedidos grabados en {raiz}; elegidos "
          f"{', '.join(str(p['tokens']) for p in elegidos)} tokens de prompt",
          flush=True)
    for cual, p in zip(("corto", "medio", "largo"), elegidos):
        archivo = pathlib.Path(p["archivo"])
        nombre = f"opencode {cual} {archivo.parent.name}/{p['linea'] + 1}"
        registro = linea_de(p["archivo"], p["linea"])
        caso = Caso(nombre, registro["pedido"], p["tokens"])
        r = medir(tk, codificador, caso, a.rep)
        r["archivo"] = str(archivo.relative_to(raiz))
        grabados = ids_grabados(registro)
        if grabados is None:
            r["cuenta_ok"] = r["tokens"] == p["tokens"]
            extra = (" (= usage del servidor)" if r["cuenta_ok"] else
                     f" (el servidor conto {p['tokens']}; {r['archivo']})")
        else:
            r["cuenta_ok"] = r["ids"] == grabados
            extra = (" (= ids y usage del servidor)" if r["cuenta_ok"] else
                     f" (el servidor dio {len(grabados)} ids, usage {p['tokens']}; "
                     f"{r['archivo']})")
        if not r["cuenta_ok"] and grabados is not None:
            i, nuestro, suyo = donde_difieren(tk, r["ids"], grabados)
            adj = candado_gpu.datos() / "t" / "adj" / (
                "tokenizer_" + re.sub(r"[^A-Za-z0-9_.-]", "_", nombre) + ".txt")
            adj.parent.mkdir(parents=True, exist_ok=True)
            adj.write_text(
                f"{r['archivo']} linea {p['linea'] + 1}\nprimer id distinto en la "
                f"posicion {i} (nuestros {len(r['ids'])}, servidor {len(grabados)})"
                f"\n\n--- nuestro desde {max(0, i - 5)}:\n{nuestro}\n\n--- servidor "
                f"desde {max(0, i - 5)}:\n{suyo}\n")
            r["difieren_desde"] = i
            if (MARCA_P69 in tk.decode(grabados)
                    and MARCA_P69 not in tk.decode(r["ids"])):
                r["aviso"] = ("grabado con el recordatorio P69 que el servidor le "
                              "pegaba al ultimo mensaje antes de DECISIONES 46 "
                              "(2c8efcd7c0); hoy no se pega")
                extra = f" AVISO {r['aviso']}" + extra
            extra += (f"; primer id distinto en {i}: nuestro {nuestro[:60]!r}, "
                      f"servidor {suyo[:60]!r} (adjunto {adj})")
        if p["linea"] > 0:
            ant = linea_de(p["archivo"], p["linea"] - 1)
            if ant.get("ruta") == RUTA_CHAT and isinstance(ant.get("pedido"), dict):
                previo = camino_servidor(tk, ant["pedido"])[0]
                comun = prefijo_comun(previo, r["ids"])
                r["prefijo_comun"] = comun
                extra += (f"; comparte {comun} tokens ({100 * comun / r['tokens']:.1f}"
                          f" %) con el pedido anterior de la sesion")
        anotar(nombre, r, extra)

    solo, juntos = hilos(tk, largo, a.hilos, max(3, a.rep // 3))
    escala = a.hilos * solo / juntos
    resultados["hilos"] = {"n": a.hilos, "solo_ms": solo, "juntos_ms": juntos,
                           "aceleracion": escala}
    print(f"fila tok hilos ok {a.hilos} a la vez sobre {largo.nombre} (camino del "
          f"servidor): una sola {solo:.1f} ms, {a.hilos} juntas {juntos:.1f} ms de "
          f"pared (rinden {escala:.2f}x lo de un hilo)", flush=True)

    rss = rss_mb()
    resultados["rss_mb"] = rss
    print(f"fila tok rss {'ok ' if rss <= RSS_MAX_MB else 'MAL'} pico {rss:.0f} MB "
          f"(tope {RSS_MAX_MB})", flush=True)
    if rss > RSS_MAX_MB:
        malos.append("rss")
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(resultados, indent=1, ensure_ascii=False))
    print(f"fila tokenizer {'ok ' if not malos else 'MAL'} "
          f"{len(resultados['casos'])} casos; resultados en {salida}"
          + (f"; mal: {', '.join(malos)}" if malos else ""), flush=True)
    if malos:
        raise SystemExit(f"mal: {', '.join(malos)}")


if __name__ == "__main__":
    main()
