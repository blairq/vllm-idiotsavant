"""Perfil de kernels del Qwen4 servido: prefill largo, decode con y sin contexto.

    perfil_q4.py [base | mtpN | dflash] [--fondo]

Levanta vLLM con el profiler de torch (servir_q4.sh, tope de 5 min) y graba dos trazas,
cada una de un solo pedido:

- largo: ~32 mil tokens de prompt y 64 de decode. Da el prefill por trozos
  (--max-num-batched-tokens 2048) y el decode con contexto largo.
- corto: 64 tokens de decode con un prompt corto (decode sin contexto).

De cada traza deja, por paso del motor y por capa, qué kernel corrió (nombre entero,
grid, block, registros, memoria compartida, ocupación, si fue dentro de un grafo CUDA),
quién lo lanzó, con qué formas y cuántos bytes de entrada (fuera de los grafos), la
memoria que reservó cada op, y la configuración de los kernels Triton (warps, etapas,
tipos de argumentos y bucles internos de su IR) leída de su caché. Cuenta las capas
que recorre cada paso: con el loop en T=1 son 40. Anota la memoria de cada placa
(registro del servidor y nvidia-smi).
Resultado: ``datos/t/perfil/perfil_MODO.json``; las trazas crudas en
``datos/t/perfil/trazas_MODO/``. Se sigue con /testspane.
"""

import argparse
import gzip
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import time
import urllib.request
from collections import defaultdict

from panel_q4 import Panel, al_fondo, bajar
from pruebas_q4 import DOCUMENTO, PEDIDOS, Servidor, levantar, prompt_ids

TOKENS_DECODE = 64
COPIAS_DOCUMENTO = 22
MINIMO_LARGO = 28_000
CAPAS = 40
FASE_GDN = {"chunk_gated_delta": "prefill", "fused_recurrent_gated_delta": "decode"}
MEMORIA = re.compile(
    r"Model loading took .*|Available KV cache memory.*|GPU KV cache size.*"
)
BYTES = {"c10::BFloat16": 2, "c10::Half": 2, "float": 4, "double": 8, "int": 4,
         "long int": 8, "unsigned char": 1, "signed char": 1, "bool": 1,
         "c10::Float8_e4m3fn": 1, "short int": 2}


def ordenar(s: Servidor, ruta: str, timeout: float) -> None:
    """POST sin cuerpo a /start_profile o /stop_profile (responden vacío)."""
    pedido = urllib.request.Request(s.url + ruta, data=b"", method="POST")
    urllib.request.urlopen(pedido, timeout=timeout).read()


def leer_traza(ruta: pathlib.Path) -> list[dict]:
    with gzip.open(ruta, "rt") as f:
        return json.load(f).get("traceEvents", [])


def es_gpu(ev: dict) -> bool:
    return ev.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in ev


def bytes_entradas(formas, tipos) -> int | None:
    if not formas or not tipos:
        return None
    total = 0
    for forma, tipo in zip(formas, tipos):
        if isinstance(forma, list) and forma and tipo in BYTES:
            total += math.prod(forma) * BYTES[tipo]
    return total


def lanzadores(eventos: list[dict]) -> dict[int, dict]:
    """correlation de un kernel -> op de CPU que lo lanzó, con formas y bytes."""
    ops = {e["args"]["External id"]: e for e in eventos
           if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    out = {}
    for e in eventos:
        a = e.get("args", {})
        if e.get("cat") == "cuda_runtime" and "correlation" in a:
            op = ops.get(a.get("External id"))
            if op is not None:
                formas = op["args"].get("Input Dims")
                tipos = op["args"].get("Input type")
                out[a["correlation"]] = {"op": op["name"], "formas": formas,
                                         "tipos": tipos,
                                         "bytes": bytes_entradas(formas, tipos)}
    return out


def memoria_ops(eventos: list[dict]) -> dict:
    """Reservas de memoria de GPU durante la traza (eventos [memory])."""
    mem = [e for e in eventos if e.get("name") == "[memory]"
           and e.get("args", {}).get("Device Type") == 1]
    if not mem:
        return {}
    reservas = [e["args"].get("Bytes", 0) for e in mem]
    return {"eventos": len(mem),
            "reservado_bytes": sum(b for b in reservas if b > 0),
            "pico_total_bytes": max(e["args"].get("Total Allocated", 0) for e in mem)}


def ficha_kernel(ev: dict, lanza: dict[int, dict]) -> dict:
    a = ev.get("args", {})
    occ = a.get("occupancy", {})
    return {
        "grid": a.get("grid"), "block": a.get("block"),
        "registros": a.get("registers per thread"),
        "memoria_compartida": a.get("shared memory"),
        "ocupacion_estimada": a.get("est. achieved occupancy %"),
        "limita": occ.get("limitingFactors"),
        "grafo": bool(a.get("graph id")),
        "lanzado_por": lanza.get(a.get("correlation")),
    }


def pasos_y_capas(gpu: list[dict]):
    """Corta la secuencia en capas (fin del MoE) y las agrupa de a 40 en pasos."""
    capas, actual = [], []
    for e in gpu:
        actual.append(e)
        if "moe_sum" in e["name"]:
            capas.append(actual)
            actual = []
    pasos = []
    for j in range(0, len(capas) - len(capas) % CAPAS, CAPAS):
        bloque = capas[j:j + CAPAS]
        fase = "?"
        for seg in bloque:
            for e in seg:
                for clave, f in FASE_GDN.items():
                    if clave in e["name"]:
                        fase = f
        pasos.append({"fase": fase, "capas": bloque})
    return pasos, len(capas)


def tipo_capa(seg: list[dict]) -> str:
    nombres = " ".join(e["name"] for e in seg)
    if "_qsa_sparse" in nombres:
        return "QSA"
    if "gated_delta" in nombres:
        return "GDN"
    return "?"


def resumir(eventos: list[dict], tokens: int) -> dict:
    gpu = sorted((e for e in eventos if es_gpu(e)), key=lambda e: e["ts"])
    lanza = lanzadores(eventos)
    pasos, n_capas = pasos_y_capas(gpu)
    kernels: dict[str, dict] = {}
    for e in gpu:
        k = kernels.setdefault(e["name"], {"llamadas": 0, "us": 0.0, "variantes": {}})
        k["llamadas"] += 1
        k["us"] += float(e["dur"])
        f = ficha_kernel(e, lanza)
        clave = json.dumps([f["grid"], f["block"], f["grafo"]])
        v = k["variantes"].setdefault(clave, {**f, "llamadas": 0, "us": 0.0})
        v["llamadas"] += 1
        v["us"] += float(e["dur"])
    por_fase: dict[str, dict] = defaultdict(lambda: {"pasos": 0, "us": 0.0,
                                                     "capas": [0.0] * CAPAS})
    secuencias: dict[str, list] = {}
    for p in pasos:
        f = por_fase[p["fase"]]
        f["pasos"] += 1
        for i, seg in enumerate(p["capas"]):
            us = sum(float(e["dur"]) for e in seg)
            f["us"] += us
            f["capas"][i] += us
            clave = f"{p['fase']} {tipo_capa(seg)}"
            if clave not in secuencias:
                secuencias[clave] = [{"kernel": e["name"], "us": e["dur"],
                                      **ficha_kernel(e, lanza)} for e in seg]
    for f in por_fase.values():
        f["capas"] = [c / max(1, f["pasos"]) for c in f["capas"]]
    return {
        "tokens": tokens,
        "us_gpu": sum(float(e["dur"]) for e in gpu),
        "capas_cortadas": n_capas,
        "pasos": len(pasos),
        "capas_por_paso_ok": n_capas % CAPAS == 0,
        "tipos": [tipo_capa(s) for s in pasos[0]["capas"]] if pasos else [],
        "por_fase": dict(por_fase),
        "secuencias": secuencias,
        "memoria_ops": memoria_ops(eventos),
        "kernels": dict(sorted(kernels.items(), key=lambda kv: -kv[1]["us"])),
    }


def config_triton(nombres: set[str]) -> dict[str, list]:
    """warps, etapas y constantes de los kernels Triton que aparecen en la traza."""
    raiz = pathlib.Path(os.environ.get("TRITON_CACHE_DIR",
                                       pathlib.Path.home() / ".triton" / "cache"))
    out: dict[str, list] = defaultdict(list)
    for meta in raiz.glob("*/*.json"):
        if meta.name.startswith("__grp__"):
            continue
        try:
            m = json.loads(meta.read_text())
        except (OSError, ValueError):
            continue
        if m.get("name") in nombres:
            ficha = {k: m.get(k) for k in ("num_warps", "num_stages", "shared")}
            ficha.update(ir_triton(meta.with_suffix(".ttir")))
            out[m["name"]].append(ficha)
    return dict(out)


def ir_triton(ttir: pathlib.Path) -> dict:
    """Tipos de los argumentos y bucles (scf.for) del IR de un kernel Triton."""
    try:
        ir = ttir.read_text()
    except OSError:
        return {}
    firma = re.search(r"tt\.func public @\w+\((.*?)\) attributes", ir, re.S)
    patron = r"%(\w+): (!tt\.ptr<\w+>|[if]\d+)"
    args = re.findall(patron, firma.group(1)) if firma else []
    bucles = [re.sub(r"\s+", " ", b).strip()[:120]
              for b in re.findall(r"scf\.for [^{]*", ir)]
    return {"argumentos": [f"{n}: {t}" for n, t in args], "bucles": bucles}


def grabar(s: Servidor, panel: Panel, dir_trazas: pathlib.Path, nombre: str,
           ids: list[int]) -> dict:
    """Un solo pedido con el profiler prendido; resume la traza de cada rango."""
    antes = {p for p in dir_trazas.rglob("*") if p.is_file()}
    panel.etapa(f"perfil {nombre}", 180)
    ordenar(s, "/start_profile", 60)
    r = s.generar(nombre, ids, TOKENS_DECODE, time.perf_counter() + 150)
    ordenar(s, "/stop_profile", 300)
    panel.etapa(f"esperando las trazas de {nombre}", 300)
    t0 = time.time()
    nuevas: list[pathlib.Path] = []
    while time.time() - t0 < 300:
        nuevas = sorted(p for p in dir_trazas.rglob("*rank*.json*")
                        if p.is_file() and p not in antes)
        if len(nuevas) >= 2:
            time.sleep(5)
            break
        time.sleep(1)
    if not nuevas:
        raise SystemExit(f"no aparecieron trazas de {nombre} en {dir_trazas}")
    panel.etapa(f"analizando {nombre}", 300)
    rangos = {}
    for p in nuevas:
        destino = p.with_name(f"{nombre}__{p.name}")
        p.rename(destino)
        rangos[destino.name] = resumir(leer_traza(destino), r["generados"])
    for rango, res in rangos.items():
        fases = ", ".join(f"{f} {v['pasos']} pasos {v['us'] / 1000:.0f} ms"
                          for f, v in res["por_fase"].items())
        bien = (res["capas_por_paso_ok"] and r["generados"] >= TOKENS_DECODE
                and len(rangos) == 2)
        por_paso = res["capas_cortadas"] / max(1, res["pasos"])
        panel.anotar(f"{nombre} {rango.split('__')[1][:22]}: {'ok ' if bien else 'MAL'}"
                     f" {res['capas_cortadas']} capas en {res['pasos']} pasos"
                     f" ({por_paso:.0f} por paso), {fases}")
    panel.anotar(f"{nombre}: {r['prompt']} de prompt, {r['generados']} generados, "
                 f"pp {r['pp'] or 0:.0f} tok/s, tg {r['tg'] or 0:.1f} tok/s")
    return {"prompt": r["prompt"], "generados": r["generados"], "pp": r["pp"],
            "tg": r["tg"], "rangos": rangos}


def memoria(registro: pathlib.Path) -> dict:
    lineas = sorted({m.group(0) for m in MEMORIA.finditer(registro.read_text())})
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
         "--format=csv,noheader"], capture_output=True, text=True).stdout
    return {"registro": lineas, "nvidia_smi": smi.strip().splitlines()}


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
    texto = "\n\n".join([DOCUMENTO] * COPIAS_DOCUMENTO)
    largo = prompt_ids(tk, texto + "\n---\n\n" + PEDIDOS["prosa"])
    corto = prompt_ids(tk, "Contá en una frase qué es un tren.")
    if len(largo) < MINIMO_LARGO:
        raise SystemExit(f"prompt largo de {len(largo)} tokens: "
                         f"se pide al menos {MINIMO_LARGO}")
    panel.anotar(f"prompts: largo {len(largo)} tokens (ok), corto {len(corto)}")

    s = Servidor(a.url, panel)
    if s.arriba():
        raise SystemExit(f"ya hay un servidor en {a.url}: bajarlo antes de perfilar")
    perfil = json.dumps({"profiler": "torch", "torch_profiler_dir": str(dir_trazas),
                         "torch_profiler_with_stack": False,
                         "torch_profiler_record_shapes": True,
                         "torch_profiler_with_memory": True})
    registro = trabajo / f"servidor_{a.modo}.log"
    proc = levantar(a.modo, registro, s, a.carga, ("--profiler-config", perfil))
    salida: dict = {"fecha": time.strftime("%F %T"), "modo": a.modo}
    try:
        salida["memoria"] = memoria(registro)
        panel.anotar("memoria: " + " | ".join(salida["memoria"]["nvidia_smi"]))
        panel.etapa("calentando", 60)
        s.generar("calentamiento", corto, 16, time.perf_counter() + 60)
        salida["largo"] = grabar(s, panel, dir_trazas, "largo", largo)
        salida["corto"] = grabar(s, panel, dir_trazas, "corto", corto)
        nombres = {k for t in ("largo", "corto")
                   for r in salida[t]["rangos"].values() for k in r["kernels"]}
        salida["triton"] = config_triton(nombres)
        panel.anotar(f"configuración Triton de {len(salida['triton'])} kernels")
    finally:
        panel.etapa("bajando vLLM", 60)
        bajar(proc)
        destino = trabajo / f"perfil_{a.modo}.json"
        destino.write_text(json.dumps(salida, ensure_ascii=False, indent=1))
        panel.anotar(f"resumen en {destino}")
        panel.cerrar()


if __name__ == "__main__":
    main()
