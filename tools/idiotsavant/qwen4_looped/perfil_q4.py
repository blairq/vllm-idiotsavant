"""Perfil de kernels del Qwen4 servido: un prefill y un tramo de decode.

    perfil_q4.py [base | mtpN | dflash] [--fondo]

Levanta vLLM con el profiler de torch (servir_q4.sh, tope de 5 min), hace un pedido
de calentamiento y graba dos trazas: un prefill de ~1.500 tokens (el prompt de la
batería, max_tokens 1) y un decode de 64 tokens con un prompt corto. Suma el tiempo
de GPU de cada kernel por rango y deja ``datos/t/perfil/perfil_MODO.json``: por
traza, los kernels con su nombre, llamadas y microsegundos. Las trazas crudas quedan
en ``datos/t/perfil/trazas_MODO/``. Se sigue con /testspane.
"""

import argparse
import gzip
import json
import pathlib
import shutil
import time
import urllib.request
from collections import defaultdict

from panel_q4 import Panel, al_fondo, bajar
from pruebas_q4 import DOCUMENTO, PEDIDOS, Servidor, levantar, prompt_ids

TOKENS_DECODE = 64
# El prefill se mide con el prompt de la batería; menos que esto no es la medición.
MINIMO_PREFILL = 1400


def leer_traza(ruta: pathlib.Path) -> dict:
    abrir = gzip.open if ruta.suffix == ".gz" else open
    with abrir(ruta, "rt") as f:
        return json.load(f)


def kernels(traza: dict) -> dict[str, dict]:
    """Suma por nombre los eventos de GPU (categoría kernel) de una traza."""
    tot: dict[str, dict] = defaultdict(lambda: {"llamadas": 0, "us": 0.0})
    for ev in traza.get("traceEvents", []):
        if ev.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in ev:
            k = tot[ev["name"]]
            k["llamadas"] += 1
            k["us"] += float(ev["dur"])
    return dict(sorted(tot.items(), key=lambda kv: -kv[1]["us"]))


def ordenar(s: Servidor, ruta: str, timeout: float) -> None:
    """POST sin cuerpo a /start_profile o /stop_profile (responden vacío)."""
    pedido = urllib.request.Request(s.url + ruta, data=b"", method="POST")
    urllib.request.urlopen(pedido, timeout=timeout).read()


def grabar(s: Servidor, panel: Panel, dir_trazas: pathlib.Path, nombre: str,
           ids: list[int], max_tokens: int) -> dict:
    """Graba una traza alrededor de un pedido y la resume por rango."""
    antes = {p for p in dir_trazas.rglob("*") if p.is_file()}
    panel.etapa(f"perfil {nombre}", 120)
    ordenar(s, "/start_profile", 60)
    r = s.generar(nombre, ids, max_tokens, time.perf_counter() + 90)
    ordenar(s, "/stop_profile", 300)
    panel.etapa(f"esperando las trazas de {nombre}", 180)
    t0 = time.time()
    nuevas: list[pathlib.Path] = []
    while time.time() - t0 < 180:
        nuevas = sorted(p for p in dir_trazas.rglob("*rank*.json*")
                        if p.is_file() and p not in antes)
        if len(nuevas) >= 2:
            time.sleep(3)
            break
        time.sleep(1)
    if not nuevas:
        raise SystemExit(f"no aparecieron trazas de {nombre} en {dir_trazas}")
    rangos = {}
    for p in nuevas:
        destino = p.with_name(f"{nombre}__{p.name}")
        p.rename(destino)
        rangos[destino.name] = kernels(leer_traza(destino))
    total = {k: sum(v["us"] for v in ks.values()) for k, ks in rangos.items()}
    esperado = r["generados"] >= max_tokens and len(rangos) == 2
    panel.anotar(f"{nombre}: {'ok ' if esperado else 'MAL'} {r['prompt']} de prompt, "
                 f"{r['generados']} de {max_tokens} generados, {len(rangos)} rangos, "
                 f"GPU {', '.join(f'{v / 1000:.1f} ms' for v in total.values())}")
    return {"prompt": r["prompt"], "generados": r["generados"], "pp": r["pp"],
            "tg": r["tg"], "rangos": rangos}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", nargs="?", default="base")
    ap.add_argument("--url", default="http://localhost:8010")
    ap.add_argument("--carga", type=float, default=300, help="tope para levantar (s)")
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    a = ap.parse_args()

    datos = pathlib.Path(__file__).resolve().parents[4] / "datos"
    trabajo = datos / "t" / "perfil"
    trabajo.mkdir(parents=True, exist_ok=True)
    al_fondo(trabajo / f"avance_{a.modo}.log")
    panel = Panel(f"perfil-{a.modo}", trabajo / f"avance_{a.modo}.log")
    dir_trazas = trabajo / f"trazas_{a.modo}"
    shutil.rmtree(dir_trazas, ignore_errors=True)
    dir_trazas.mkdir()
    panel.etapa("cargando el tokenizer", None)
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(datos / "q4-tok-oficial", trust_remote_code=True)
    s = Servidor(a.url, panel)
    if s.arriba():
        raise SystemExit(f"ya hay un servidor en {a.url}: bajarlo antes de perfilar")
    perfil = json.dumps({"profiler": "torch", "torch_profiler_dir": str(dir_trazas),
                         "torch_profiler_with_stack": False})
    proc = levantar(a.modo, trabajo / f"servidor_{a.modo}.log", s, a.carga,
                    ("--profiler-config", perfil))
    salida: dict = {"fecha": time.strftime("%F %T"), "modo": a.modo}
    try:
        largo = prompt_ids(tk, DOCUMENTO + "\n---\n\n" + PEDIDOS["prosa"])
        if len(largo) < MINIMO_PREFILL:
            raise SystemExit(f"prompt de prefill de {len(largo)} tokens: "
                             f"se pide al menos {MINIMO_PREFILL}")
        panel.anotar(f"prompt de prefill: {len(largo)} tokens (ok)")
        corto = prompt_ids(tk, "Contá en una frase qué es un tren.")
        panel.etapa("calentando", 60)
        s.generar("calentamiento", corto, 16, time.perf_counter() + 60)
        salida["prefill"] = grabar(s, panel, dir_trazas, "prefill", largo, 1)
        salida["decode"] = grabar(s, panel, dir_trazas, "decode", corto,
                                  TOKENS_DECODE)
    finally:
        panel.etapa("bajando vLLM", 60)
        bajar(proc)
        destino = trabajo / f"perfil_{a.modo}.json"
        destino.write_text(json.dumps(salida, ensure_ascii=False, indent=1))
        panel.anotar(f"resumen en {destino}")
        panel.cerrar()


if __name__ == "__main__":
    main()
