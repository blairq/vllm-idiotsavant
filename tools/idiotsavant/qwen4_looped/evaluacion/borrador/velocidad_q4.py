"""DFlash2 draft acceptance and throughput with 1 to 6 concurrent requests, on a
servable folder with the engine configuration (evaluacion/servicio.py).

    velocidad_q4.py --modelo FOLDER [--hasta 6] [--max-tokens 1024] --fondo

Takes the GPU (lock queue), starts vLLM like the engine (MAX_LEN 450,000, 6 seqs,
draft k=5, prefix cache), checks it serves FOLDER, then for N = 1..``--hasta`` sends N
concurrent English coding requests with the opencode ``primary`` profile
(perfiles_q4.py: effort high, T 0.35, top_k 20, min_p 0.08, presence 1.5, repetition
1.05; fixed per-request seed; never greedy). One row per N: aggregate tok/s, mean
per-request tok/s, tokens per step and acceptance per position from the /metrics
delta (pruebas_q4.especulacion). A request that stops before 128 tokens makes the row
MAL (a short answer would make the speed meaningless). vLLM goes down in a
``finally``. Results: ``datos/t/velocidad/<name>/resultado.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import threading
import time

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))

import candado_gpu  # noqa: E402
from panel_q4 import Panel, al_fondo  # noqa: E402

MINIMO = 128
PROMPTS = (
    "Write a Python function that parses an ISO-8601 duration like 'P3DT4H5M' "
    "into seconds, with unit tests using unittest.",
    "Implement an LRU cache class in TypeScript with get/put in O(1), and explain "
    "the data structures you chose.",
    "Write a Rust function that merges overlapping intervals in a Vec<(i64, i64)> "
    "and returns them sorted, with tests.",
    "Write a Bash script that finds the 10 largest files under a directory, "
    "skipping .git folders, and prints human-readable sizes.",
    "Write a Go HTTP handler that accepts JSON {\"a\": int, \"b\": int} and returns "
    "their sum, with input validation and a table-driven test.",
    "Write a SQL query that returns, for each customer, their three most recent "
    "orders, and explain how the window function works.",
)


def pedido(url: str, i: int, max_tokens: int, out: list, tope: float) -> None:
    import perfiles_q4
    from evaluacion import servicio

    p = perfiles_q4.PERFILES_OPENCODE["primary"]
    t0 = time.perf_counter()
    r = servicio.pedir(url, "/v1/chat/completions", {
        "model": servicio.SERVIDO,
        "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
        "max_tokens": max_tokens, "seed": 1000 + i, **p["muestreo"],
        "chat_template_kwargs": {"enable_thinking": True,
                                 "reasoning_effort": p["esfuerzo"]}}, tope)
    out[i] = {"tokens": (r.get("usage") or {}).get("completion_tokens", 0),
              "fin": r["choices"][0].get("finish_reason"),
              "segundos": time.perf_counter() - t0}


def ronda(s, url: str, n: int, max_tokens: int, tope: float) -> dict:
    import pruebas_q4

    antes = s.metricas()
    out: list = [None] * n
    hilos = [threading.Thread(target=pedido, args=(url, i, max_tokens, out, tope))
             for i in range(n)]
    t0 = time.perf_counter()
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    pared = time.perf_counter() - t0
    if any(x is None for x in out):
        raise SystemExit(f"N={n}: a request failed (see the server log)")
    esp = pruebas_q4.especulacion(antes, s.metricas())
    total = sum(x["tokens"] for x in out)
    return {"n": n, "total_tok_s": total / pared,
            "por_pedido_tok_s": sum(x["tokens"] / x["segundos"] for x in out) / n,
            "tokens": [x["tokens"] for x in out], "fin": [x["fin"] for x in out],
            "tokens_por_paso": esp[0] if esp else None,
            "aceptacion": esp[1] if esp else None, "segundos": pared}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modelo", required=True, help="servable folder")
    ap.add_argument("--nombre")
    ap.add_argument("--hasta", type=int, default=6, choices=range(1, 7))
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--carga", type=float, default=900)
    ap.add_argument("--tope-ronda", type=float, default=900)
    ap.add_argument("--exigir-limpio", action="store_true")
    ap.add_argument("--fondo", action="store_true")
    a = ap.parse_args()
    datos = candado_gpu.datos()
    modelo = pathlib.Path(a.modelo).resolve()
    nombre = a.nombre or modelo.name
    carpeta = datos / "t" / "velocidad" / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    registro = carpeta / "avance.log"
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    al_fondo(registro)
    panel = Panel(f"velocidad-{nombre}", registro)
    proc = None
    log = carpeta / "servidor.log"
    try:
        import llaves_q4
        import pruebas_q4
        from evaluacion import servicio
        from pruebas_q4 import Servidor, bajar, levantar, ultimo_error

        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        llaves_q4.revisar_vllm(panel)
        espera = candado_gpu.espera_de_cola()
        if candado_gpu.tomar_en_panel(panel, f"velocidad_q4 {nombre}", espera):
            llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        candado_gpu.revisar_placas(panel, espera=min(espera, 120))
        e = servicio.ENGINE
        llaves, extra = servicio.preparar(modelo, datos, e["max_len"], e["seqs"])
        llaves_q4.revisar_ram(panel)
        s = Servidor(servicio.URL, panel)
        if s.arriba():
            raise SystemExit(f"a server is already up at {servicio.URL}")
        proc = levantar("dflash", log, s, a.carga, extra)
        llaves_q4.revisar(llaves, vars(pruebas_q4), log, panel, datos)
        servicio.revisar_servicio(servicio.URL, log, modelo, e["max_len"], e["seqs"],
                                  e["k"], panel)
        rondas, mal = [], 0
        for n in range(1, a.hasta + 1):
            panel.etapa(f"N={n}", a.tope_ronda)
            r = ronda(s, servicio.URL, n, a.max_tokens, a.tope_ronda)
            cortos = [t for t in r["tokens"] if t < MINIMO]
            mal += bool(cortos) or r["aceptacion"] is None
            acc = ("no drafts" if r["aceptacion"] is None else
                   " ".join(f"{x:.2f}" for x in r["aceptacion"]))
            tpp = ("-" if r["tokens_por_paso"] is None
                   else f"{r['tokens_por_paso']:.2f}")
            panel.anotar(
                f"speed N={n}   {'MAL' if cortos or r['aceptacion'] is None else 'ok '}"
                f" {r['total_tok_s']:.1f} tok/s total, {r['por_pedido_tok_s']:.1f} "
                f"per request; tokens/step {tpp}; acceptance per position {acc}; "
                f"generated {r['tokens']} (finish {sorted(set(r['fin']))})"
                + (f"; {len(cortos)} under {MINIMO} tokens" if cortos else ""))
            rondas.append(r)
        (carpeta / "resultado.json").write_text(json.dumps(
            {"modelo": str(modelo), "max_tokens": a.max_tokens, "perfil": "primary",
             "rondas": rondas}, indent=2))
        if mal:
            raise SystemExit(f"{mal} rounds MAL")
    except BaseException as ex:
        motivo = (str(ex).strip().splitlines() or [type(ex).__name__])[0]
        panel.anotar(f"fallo        MAL {motivo[:120]}"
                     + (f" | server: {ultimo_error(log)}" if proc else ""))
        raise
    finally:
        if proc is not None:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)
        panel.cerrar()


if __name__ == "__main__":
    if os.environ.get("Q4_LANZAR_FONDO") == "1":
        raise SystemExit("velocidad_q4 goes with its own --fondo")
    import panel_q4

    panel_q4.principal(main)
