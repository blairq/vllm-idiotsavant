"""Preguntas cortas y benchmarks del card (ifbench, gpqa, livecodebench) sobre una
carpeta servible, con la configuracion del engine.

    card_q4.py preguntas --modelo CARPETA --fondo
    card_q4.py correr --modelo CARPETA [--bench ...] [--max-tokens 200000] --fondo
    lanzar_q4.py herramienta card_analizar --fondo -- DIR_BENCH... --max-tokens N

``preguntas`` y ``correr`` toman la placa (cola del candado), levantan vLLM como el
engine (``evaluacion/servicio.py``: MAX_LEN 450.000, 6 pedidos, borrador k=5, cache de
prefijos), comprueban que sirve esa carpeta y ese largo, que ``reasoning_effort``
llega a la plantilla, hacen las 6 preguntas cortas (cortan si falla una) y, con
``correr``, cada benchmark con el harness de Genesis
(``benchmarks.qwen38_card.run_suite``, python del sistema: el .venv no tiene pandas)
en ``datos/t/card/<nombre>/<bench>/`` (reanudable: se vuelve a lanzar igual y completa
lo que falta). vLLM se baja en un ``finally``.

Topes de pensamiento: el del pedido es ``--max-tokens`` (por defecto 200.000, sin
presupuesto de pensamiento aparte) y queda registrado en cada fila y en
``resultado_card.json``. Una respuesta cortada por el tope (``finish_reason``
length) o con el pensamiento sin cerrar (sin contenido) se marca: la fila del
benchmark va AVISO con cuantas, el puntaje sobre las no cortadas al lado, y el
detalle va al adjunto ``datos/t/adj/card_<nombre>_<bench>_cortados.txt``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))

import candado_gpu  # noqa: E402
from panel_q4 import Panel, al_fondo, correr_paso  # noqa: E402

# El checkout del harness de benchmarks (Q4_GENESIS; por defecto
# ~/Proyectos/genesis-vllm-patches).
GENESIS = pathlib.Path(os.environ.get(
    "Q4_GENESIS", pathlib.Path.home() / "Proyectos" / "genesis-vllm-patches"))
PYTHON_SISTEMA = "/usr/bin/python3"
BENCHS = ("ifbench", "gpqa", "livecodebench")  # nombres de run_suite.TEXT
MARGEN_PROMPT = 16_384
TOPE_BENCH = 6 * 3600
COLUMNAS = ["fecha", "nombre", "modelo", "bench", "n", "puntaje",
            "puntaje_no_cortadas", "cortadas", "cortadas_bien", "sin_cerrar",
            "errores", "tokens_media", "tokens_mediana", "tokens_p90", "tokens_max",
            "max_tokens", "esfuerzo", "concurrencia"]


def leer_jsonl(ruta: pathlib.Path) -> list[dict]:
    if not ruta.is_file():
        return []
    return [json.loads(x) for x in ruta.read_text().splitlines() if x.strip()]


def percentil(xs: list[int], p: float) -> int:
    if not xs:
        return 0
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def analizar(dir_bench: pathlib.Path, max_tokens: int, adjuntos: pathlib.Path,
             nombre: str) -> tuple[str, dict]:
    """(fila, resumen) de un benchmark ya corrido en ``dir_bench``."""
    cfg = json.loads((dir_bench / "config.json").read_text())
    cfg = cfg.get("args", cfg)  # run_suite guarda los argumentos bajo "args"
    bench = cfg.get("bench", dir_bench.name)
    malos = [f"{k} {cfg.get(k)!r} (se pidio {v!r})" for k, v in
             (("effort", "xhigh"), ("mode", "thinking"), ("max_tokens", max_tokens))
             if cfg.get(k) != v]
    # run_suite nombra los archivos por la tarea (gpqa_diamond, livecodebench_v6)
    resp_f = sorted(dir_bench.glob("*.responses.jsonl"))
    if len(resp_f) != 1:
        raise SystemExit(f"{dir_bench}: se espera un *.responses.jsonl, hay {resp_f}")
    tarea = resp_f[0].name.removesuffix(".responses.jsonl")
    resp = {r["id"]: r for r in leer_jsonl(resp_f[0])}
    nota = {r["id"]: r for r in leer_jsonl(dir_bench / f"{tarea}.graded.jsonl")}
    errores = [i for i, r in resp.items() if r.get("finish_reason") == "error"
               or r.get("error")]
    cortadas = [i for i, r in resp.items() if r.get("finish_reason") == "length"]
    sin_cerrar = [i for i, r in resp.items() if r.get("finish_reason") == "stop"
                  and not (r.get("content") or "").strip()
                  and (r.get("reasoning") or "").strip()]
    marcadas = set(cortadas) | set(sin_cerrar)
    tok = [int(r.get("completion_tokens") or 0) for r in resp.values()
           if i_ok(r)]
    puntajes = {i: float(n.get("score") or 0) for i, n in nota.items()}
    sin_nota = sorted(set(resp) - set(nota) - set(errores))
    n = len(puntajes)
    puntaje = sum(puntajes.values()) / n if n else 0.0
    limpias = [v for i, v in puntajes.items() if i not in marcadas]
    puntaje_limpio = sum(limpias) / len(limpias) if limpias else 0.0
    cortadas_bien = sum(1 for i in marcadas if puntajes.get(i, 0) > 0)
    resumen = {
        "bench": bench, "n": n, "puntaje": round(puntaje, 4),
        "puntaje_no_cortadas": round(puntaje_limpio, 4),
        "cortadas": len(cortadas), "sin_cerrar": len(sin_cerrar),
        "cortadas_bien": cortadas_bien, "errores": len(errores),
        "sin_nota": len(sin_nota),
        "tokens_media": round(statistics.mean(tok)) if tok else 0,
        "tokens_mediana": round(statistics.median(tok)) if tok else 0,
        "tokens_p90": percentil(tok, 0.9), "tokens_max": max(tok, default=0),
        "max_tokens": cfg.get("max_tokens"), "esfuerzo": cfg.get("effort"),
        "concurrencia": cfg.get("concurrency"), "config_mal": malos}
    adj = adjuntos / f"card_{nombre}_{bench}_cortados.txt"
    if marcadas:
        adjuntos.mkdir(parents=True, exist_ok=True)
        with adj.open("w") as f:
            for i in sorted(marcadas, key=str):
                r = resp[i]
                f.write(f"{i}\t{'tope' if i in cortadas else 'sin cerrar'}\t"
                        f"tokens {r.get('completion_tokens')}\tpuntaje "
                        f"{puntajes.get(i)}\tfin del pensamiento: "
                        f"{(r.get('reasoning') or '')[-300:]!r}\n")
    marca = ("MAL" if malos or errores or sin_nota or not n else
             "AVISO" if marcadas else "ok ")
    fila = (f"card {bench:<12} {marca} puntaje {puntaje:.4f} (n {n}); sin las "
            f"cortadas {puntaje_limpio:.4f} (n {len(limpias)}); CORTADAS por el "
            f"tope {len(cortadas)} y pensamiento sin cerrar {len(sin_cerrar)} "
            f"({cortadas_bien} igual bien); errores {len(errores)}, sin nota "
            f"{len(sin_nota)}; tokens media {resumen['tokens_media']} mediana "
            f"{resumen['tokens_mediana']} p90 {resumen['tokens_p90']} max "
            f"{resumen['tokens_max']}; topes max_tokens {cfg.get('max_tokens')}, "
            f"esfuerzo {cfg.get('effort')}, concurrencia {cfg.get('concurrency')}"
            + (f"; detalle {adj}" if marcadas else "")
            + (f"; CONFIG MAL {'; '.join(malos)}" if malos else ""))
    return fila, resumen


def i_ok(r: dict) -> bool:
    return r.get("finish_reason") != "error" and not r.get("error")


def comando_bench(bench: str, dir_bench: pathlib.Path, url: str, a) -> list[str]:
    cmd = ["/usr/bin/env", "-C", str(GENESIS), PYTHON_SISTEMA, "-m",
           "benchmarks.qwen38_card.run_suite", "--endpoint", f"{url}/v1",
           "--api-key", "", "--model", "q4", "--bench", bench,
           "--max-tokens", str(a.max_tokens), "--concurrency", str(a.concurrencia),
           "--effort", "xhigh", "--mode", "thinking", "--resume", str(dir_bench)]
    if a.limite:
        cmd += ["--limit", str(a.limite)]
    return cmd


def servir_y_medir(a, datos: pathlib.Path, panel, carpeta: pathlib.Path) -> None:
    import llaves_q4
    import pruebas_q4
    from evaluacion import servicio
    from pruebas_q4 import Servidor, bajar, levantar, ultimo_error

    modelo = pathlib.Path(a.modelo).resolve()
    max_len = servicio.ENGINE["max_len"]
    if a.max_tokens + MARGEN_PROMPT > max_len:
        raise SystemExit(f"--max-tokens {a.max_tokens} + {MARGEN_PROMPT} de prompt "
                         f"no entra en MAX_LEN {max_len}")
    llaves, extra = servicio.preparar(modelo, datos, max_len,
                                      servicio.ENGINE["seqs"])
    panel.anotar(f"engine       ok  {modelo}: {llaves_q4.configuracion(llaves)}; "
                 f"quitadas {llaves.quitadas}; MAX_LEN {max_len}; {' '.join(extra)}")
    llaves_q4.revisar_ram(panel)
    s = Servidor(servicio.URL, panel)
    if s.arriba():
        raise SystemExit(f"ya hay un servidor en {servicio.URL}: bajarlo antes")
    log = carpeta / "servidor.log"
    proc = None
    try:
        proc = levantar("dflash", log, s, a.carga, extra)
        llaves_q4.revisar(llaves, vars(pruebas_q4), log, panel, datos)
        servicio.revisar_servicio(servicio.URL, log, modelo, max_len,
                                  servicio.ENGINE["seqs"], servicio.ENGINE["k"],
                                  panel)
        servicio.revisar_esfuerzo(servicio.URL, "xhigh", panel)
        pregs = servicio.preguntas(servicio.URL, panel)
        (carpeta / "preguntas.json").write_text(json.dumps(pregs, indent=2,
                                                           ensure_ascii=False))
        if a.que == "preguntas":
            return
        resultados = []
        for b in a.bench.split(","):
            dir_b = carpeta / b
            dir_b.mkdir(parents=True, exist_ok=True)
            correr_paso(panel, f"card {b}", comando_bench(b, dir_b, servicio.URL, a),
                        carpeta / f"{b}.log", a.tope_bench)
            fila, res = analizar(dir_b, a.max_tokens, datos / "t" / "adj", a.nombre)
            panel.anotar(fila)
            resultados.append(res)
            llaves_q4.agregar_fila(datos / "t" / "card.tsv", COLUMNAS, {
                "fecha": time.strftime("%F %T"), "nombre": a.nombre,
                "modelo": str(modelo), **{k: res[k] for k in COLUMNAS[3:]}})
        (carpeta / "resultado_card.json").write_text(json.dumps(
            {"modelo": str(modelo), "max_tokens": a.max_tokens, "esfuerzo": "xhigh",
             "concurrencia": a.concurrencia, "max_len": max_len,
             "benchs": resultados}, indent=2, ensure_ascii=False))
        if any(r["config_mal"] or r["errores"] or r["sin_nota"] for r in resultados):
            raise SystemExit("algun benchmark con errores o con la config mal")
    except BaseException as e:
        motivo = (str(e).strip().splitlines() or [type(e).__name__])[0]
        panel.anotar(f"fallo        MAL {motivo[:120]}"
                     + (f" | servidor: {ultimo_error(log)}" if proc else ""))
        raise
    finally:
        if proc is not None:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("que", choices=("preguntas", "correr", "analizar"))
    ap.add_argument("dirs", nargs="*", type=pathlib.Path,
                    help="analizar: carpetas de benchmark ya corridas")
    ap.add_argument("--modelo", help="carpeta servible (con cabeza/ y dflash2/)")
    ap.add_argument("--nombre", help="carpeta en datos/t/card (por defecto el "
                    "nombre de la carpeta del modelo)")
    ap.add_argument("--bench", default=",".join(BENCHS))
    ap.add_argument("--max-tokens", type=int, default=200_000)
    ap.add_argument("--concurrencia", type=int, default=6)
    ap.add_argument("--limite", type=int, default=0,
                    help="N items por benchmark (0: todos; solo para humo)")
    ap.add_argument("--tope-bench", type=float, default=TOPE_BENCH)
    ap.add_argument("--carga", type=float, default=900, help="tope para levantar")
    ap.add_argument("--exigir-limpio", action="store_true")
    ap.add_argument("--fondo", action="store_true")
    a = ap.parse_args()
    datos = candado_gpu.datos()
    if a.que == "analizar":
        if not a.dirs:
            raise SystemExit("analizar pide las carpetas de benchmark")
        malas = 0
        for d in a.dirs:
            fila, res = analizar(d.resolve(), a.max_tokens, datos / "t" / "adj",
                                 a.nombre or d.resolve().parent.name)
            print(f"fila {fila}", flush=True)
            malas += bool(res["config_mal"] or res["errores"] or res["sin_nota"])
        if malas:
            raise SystemExit(f"{malas} benchmarks con errores o config mal")
        return
    if not a.modelo:
        raise SystemExit(f"{a.que} pide --modelo")
    a.nombre = a.nombre or pathlib.Path(a.modelo).resolve().name
    if a.que == "correr" and a.limite:
        a.nombre += f"+limite{a.limite}"
    carpeta = datos / "t" / "card" / a.nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    registro = carpeta / f"avance_{a.que}.log"
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    al_fondo(registro)
    panel = Panel(f"card-{a.que}-{a.nombre}", registro)
    try:
        import llaves_q4

        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        llaves_q4.revisar_vllm(panel)
        espera = candado_gpu.espera_de_cola()
        if candado_gpu.tomar_en_panel(panel, f"card_q4 {a.nombre}", espera):
            llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        candado_gpu.revisar_placas(panel, espera=min(espera, 120))
        servir_y_medir(a, datos, panel, carpeta)
    finally:
        panel.cerrar()


if __name__ == "__main__":
    if os.environ.get("Q4_LANZAR_FONDO") == "1" and "analizar" not in sys.argv:
        raise SystemExit("preguntas y correr van con su propio --fondo")
    import panel_q4

    panel_q4.principal(main)
