"""Captura para reentrenar el borrador DFlash2 contra el Qwen4 servido SIN DFlash2
(DECISIONES filas 29 y 48).

    captura_dflash2_q4.py planear [--fuentes opencode,pensar,textos] [--rep-pensar 2]
        [--rep-textos 3] [--salida DIR]       (CPU: por lanzar_q4.py herramienta)
    captura_dflash2_q4.py capturar --candidata [--salida DIR] [--tope-gb 40] --fondo

``planear`` (CPU, sin placa) junta las secuencias (dflash2_datos): las sesiones de
opencode grabadas (prompt y respuesta en ids, ya generadas por la candidata), y los
prompts a generar (tareas de pensar_q4 y dflash2_textos, reasoning_effort high);
aparta las de comparacion, ordena (apartadas primero, el resto mezclado con semilla
fija, para que cortar por disco deje las proporciones) y escribe ``plan.jsonl``.
Filas por grupo (secuencias, apartadas, tokens de prompt y de respuesta, posiciones a
guardar y GB) y la cuenta contra el disco (estimada para las que faltan generar).

``capturar`` (placa, candado): levanta la candidata en modo base (sin especular) con
``VLLM_Q4_CAPTURA_TAPS=SALIDA/crudo``. Por secuencia: si no tiene respuesta, la
genera (muestreo de la ficha, semilla fija por secuencia, ``generadas.jsonl``); arma
``crudo/armado`` con la primera posicion a guardar, pide prompt + respuesta con
``max_tokens`` 1 y ``prompt_logprobs`` 16, desarma, junta los archivos del paso
(ids y posiciones contra la secuencia: si no coinciden, MAL y corta) y escribe la
muestra ``m_<id>.safetensors`` (dflash2_datos). Se puede retomar: salta las
muestras hechas. Para si el disco baja de ``--min-libre`` GB (60) o si lo escrito
pasa ``--tope-gb``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import shutil
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import candado_gpu  # noqa: E402
import dflash2_datos as D  # noqa: E402
import llaves_q4  # noqa: E402
from panel_q4 import Panel, al_fondo, bajar  # noqa: E402

K = D.K_TOP
MIN_LIBRE = 60.0
SEMILLA = 20261208
RESP_ESTIMADA = 2500   # tokens por respuesta a generar: estimacion para el plan


def salida_por_defecto() -> pathlib.Path:
    return candado_gpu.datos() / "t" / "dflash2_captura"


def libre_gb(ruta: pathlib.Path) -> float:
    ruta.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(ruta).free / 1e9


def fila(texto: str) -> None:
    """Una fila para el panel de lanzar_q4.py (las lineas ``fila ...``)."""
    print(f"fila {texto}", flush=True)


# ----------------------------------------------------------------- plan


def tokenizer(datos: pathlib.Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(datos / "q4-tok-oficial",
                                         trust_remote_code=True)


def prompt_de(tk):
    import pensar_q4

    def f(mensajes, herramientas):
        return pensar_q4.prompt(tk, mensajes, herramientas, "high")

    return f


def ordenar(items: list[D.Item], semilla: int = SEMILLA) -> list[D.Item]:
    """Apartadas primero; el resto mezclado con semilla fija."""
    apartadas = [x for x in items if x.apartado]
    resto = [x for x in items if not x.apartado]
    random.Random(semilla).shuffle(resto)
    return apartadas + resto


def guardadas(item: D.Item, resp_estimada: int = RESP_ESTIMADA) -> int:
    """Posiciones que va a guardar la muestra (con la respuesta estimada si falta)."""
    resp = len(item.resp) if item.resp is not None else resp_estimada
    P = len(item.prompt)
    ini, fin = D.tramo(P, P + resp)
    return fin - ini


def resumen_plan(items: list[D.Item], resp_estimada: int = RESP_ESTIMADA) -> dict:
    """Por grupo: secuencias, apartadas, tokens y posiciones a guardar."""
    por: dict[str, dict] = {}
    for x in items:
        g = por.setdefault(x.grupo, {"seq": 0, "apartadas": 0, "prompt": 0,
                                     "resp": 0, "resp_estimada": 0, "pos": 0,
                                     "perdida": 0})
        g["seq"] += 1
        g["apartadas"] += x.apartado
        g["prompt"] += len(x.prompt)
        if x.resp is None:
            g["resp_estimada"] += resp_estimada
        else:
            g["resp"] += len(x.resp)
        g["pos"] += guardadas(x, resp_estimada)
        g["perdida"] += len(x.resp) if x.resp is not None else resp_estimada
    return por


def planear(a, datos: pathlib.Path) -> None:
    salida = pathlib.Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    fuentes = a.fuentes.split(",")
    items: list[D.Item] = []
    if "opencode" in fuentes:
        oc, cuenta = D.de_opencode(datos / "t" / "opencode")
        fila(f"opencode     ok  {cuenta['archivos']} sesiones, {cuenta['filas']} "
             f"pedidos de chat, {len(oc)} con ids de prompt y respuesta; sin ids "
             f"{cuenta['sin_ids']}, repetidos {cuenta['repetidos']}")
        items += oc
    if "pensar" in fuentes or "textos" in fuentes:
        f = prompt_de(tokenizer(datos))
        if "pensar" in fuentes:
            ruta = datos / "t" / "pensar" / "tareas.jsonl"
            if not ruta.is_file():
                raise SystemExit(f"falta {ruta}: pensar_q4.py preparar --fondo")
            items += D.de_pensar(ruta, f, a.rep_pensar)
        if "textos" in fuentes:
            items += D.de_textos(f, a.rep_textos)
    largos = [x for x in items if x.largo() > a.max_largo]
    items = [x for x in items if x.largo() <= a.max_largo and (x.resp is None
                                                                or x.resp)]
    if largos:
        fila(f"largo        {len(largos)} secuencias de mas de {a.max_largo} tokens "
             "afuera")
    items = ordenar(items)
    por = resumen_plan(items, a.resp_estimada)
    b = D.bytes_por_posicion()
    total_pos = 0
    for g, r in sorted(por.items()):
        total_pos += r["pos"]
        est = f" (+{r['resp_estimada']:,} estimados)" if r["resp_estimada"] else ""
        fila(f"grupo {g:<16} {r['seq']} secuencias ({r['apartadas']} apartadas), "
             f"prompt {r['prompt']:,}, respuesta {r['resp']:,}{est}; guarda "
             f"{r['pos']:,} pos, {r['pos'] * b / 1e9:.1f} GB")
    gb = total_pos * b / 1e9
    libre = libre_gb(salida)
    queda = libre - gb
    bien = queda >= a.min_libre
    fila(f"disco        {'ok ' if bien else 'MAL'} el plan escribe ~{gb:.1f} GB "
         f"({b:,} B por posicion; respuestas a generar estimadas en "
         f"{a.resp_estimada} tokens); libre {libre:.0f} GB, quedarian {queda:.0f} "
         f"(minimo {a.min_libre:g}); --tope-gb lo corta igual")
    with open(salida / "plan.jsonl.tmp", "w") as f:
        for x in items:
            f.write(json.dumps(x.__dict__) + "\n")
    os.replace(salida / "plan.jsonl.tmp", salida / "plan.jsonl")
    fila(f"plan         ok  {len(items)} secuencias en {salida / 'plan.jsonl'}")


# ----------------------------------------------------------------- captura


def leer_plan(salida: pathlib.Path) -> list[D.Item]:
    ruta = salida / "plan.jsonl"
    if not ruta.is_file():
        raise SystemExit(f"falta {ruta}: primero planear")
    with open(ruta) as f:
        return [D.Item(**json.loads(x)) for x in f if x.strip()]


def leer_generadas(salida: pathlib.Path) -> dict[str, list[int]]:
    ruta = salida / "generadas.jsonl"
    out: dict[str, list[int]] = {}
    if ruta.is_file():
        with open(ruta) as f:
            for linea in f:
                if linea.strip():
                    d = json.loads(linea)
                    out[d["id"]] = d["resp"]
    return out


def juntar_crudo(crudo: pathlib.Path, seq: list[int], ini: int):
    """Los taps [L - ini, capas, oculto] de los archivos del pedido, validados contra
    la secuencia (ids y posiciones ini .. L-1, en orden y sin huecos)."""
    import torch
    from safetensors.torch import load_file

    archivos = sorted(crudo.glob("c_*.safetensors"))
    if not archivos:
        raise ValueError("el servidor no escribio ningun paso")
    partes = [load_file(str(p)) for p in archivos]
    taps = torch.cat([p["taps"] for p in partes])
    ids = torch.cat([p["ids"] for p in partes])
    pos = torch.cat([p["pos"] for p in partes])
    L = len(seq)
    esperadas = torch.arange(ini, L)
    if pos.shape != esperadas.shape or not torch.equal(pos, esperadas):
        raise ValueError(f"posiciones {pos[:3].tolist()}..{pos[-3:].tolist()} "
                         f"({pos.numel()}), se esperaban {ini}..{L - 1}")
    if not torch.equal(ids, torch.tensor(seq[ini:], dtype=torch.int64)):
        malas = int((ids != torch.tensor(seq[ini:])).sum())
        raise ValueError(f"{malas} ids del paso distintos de la secuencia")
    for p in archivos:
        p.unlink()
    return taps


def capturar_uno(s, item: D.Item, crudo: pathlib.Path, k: int, tope: float):
    import kl_servido_q4

    seq = item.prompt + item.resp
    ini, _ = D.tramo(len(item.prompt), len(seq))
    for p in crudo.glob("c_*.safetensors"):
        p.unlink()
    (crudo / "armado").write_text(str(ini))
    try:
        r = s._post("/v1/completions", {
            "model": "q4", "prompt": seq, "max_tokens": 1, "temperature": 0,
            "prompt_logprobs": k, "return_token_ids": True,
        }, tope)
    finally:
        (crudo / "armado").unlink(missing_ok=True)
    c = r["choices"][0]
    eco = c.get("prompt_token_ids") or []
    if list(eco) != seq:
        raise ValueError(f"eco del prompt distinto ({len(eco)} de {len(seq)} ids)")
    tops = kl_servido_q4.de_respuesta(c.get("prompt_logprobs") or [], seq, k)
    taps = juntar_crudo(crudo, seq, ini)
    return D.armar_muestra(item, ini, taps, tops)


def generar(s, item: D.Item, a) -> dict:
    import pruebas_q4

    muestreo = {**pruebas_q4.FICHA, "seed": SEMILLA + item.semilla}
    limite = time.perf_counter() + a.tope_generar
    r = s.generar(item.id, item.prompt, a.max_tokens, limite, muestreo=muestreo)
    return {"id": item.id, "resp": r["ids"], "cortado": r["cortado"],
            "tg": r["tg"]}


def revisar_captura(log: pathlib.Path, panel) -> None:
    """Fila ``captura``: los dos rangos armaron la captura en las capas pedidas."""
    import re

    import registro_servidor

    texto = registro_servidor.leer(log)
    vistos = dict(re.findall(r"Worker_TP(\d+).*\[Q4 captura taps\] (.*)", texto))
    ok = sorted(vistos) == ["0", "1"] and all(
        "[20, 24, 28, 32, 36]" in v and "attn_in_next" in v for v in vistos.values())
    panel.anotar(f"captura      {'ok ' if ok else 'MAL'} por rango "
                 f"{ {r: v[:70] for r, v in vistos.items()} or '-'}")
    if not ok:
        raise SystemExit(f"la captura no se armo en los dos rangos: ver {log}")


def capturar(a, datos: pathlib.Path) -> None:
    import pruebas_q4

    salida = pathlib.Path(a.salida)
    crudo = salida / "crudo"
    crudo.mkdir(parents=True, exist_ok=True)
    (crudo / "armado").unlink(missing_ok=True)
    items = leer_plan(salida)
    if a.fondo:
        candado_gpu.antes_del_fondo()
    registro = datos / "t" / "avance_captura_dflash2.log"
    al_fondo(registro)
    panel = Panel("captura dflash2", registro)
    proc = None
    try:
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        llaves_q4.revisar_vllm(panel)
        candado_gpu.tomar_en_panel(panel, "captura_dflash2_q4")
        candado_gpu.revisar_placas(panel)
        hechas = {p.name for p in D.listar_muestras(salida)}
        generadas = leer_generadas(salida)
        faltan = [x for x in items if D.nombre_muestra(x.id) not in hechas]
        panel.anotar(f"plan         {len(items)} secuencias, {len(hechas)} ya "
                     f"capturadas, {len(faltan)} por hacer; {len(generadas)} "
                     f"respuestas ya generadas; libre {libre_gb(salida):.0f} GB")
        llaves_q4.prender(a, False, datos)
        os.environ["VLLM_Q4_CAPTURA_TAPS"] = str(crudo)
        os.environ["VLLM_Q4_CAPTURA_TAPS_MIN_GB"] = str(a.min_libre)
        s = pruebas_q4.Servidor(a.url, panel)
        if s.arriba():
            raise SystemExit(f"ya hay un servidor en {a.url}: bajarlo")
        llaves_q4.revisar_ram(panel)
        sello = time.strftime("%Y%m%d-%H%M%S")
        log = datos / "t" / f"servidor_captura_dflash2_{sello}.log"
        proc = pruebas_q4.levantar("base", log, s, a.carga)
        pruebas_q4.soltar_checkpoint(log, panel)
        llaves_q4.revisar(a, vars(pruebas_q4), log, panel, datos)
        revisar_captura(log, panel)
        b = D.bytes_por_posicion()
        escrito = sum(p.stat().st_size for p in D.listar_muestras(salida)) / 1e9
        total = {"pos": 0, "perdida": 0, "muestras": 0, "gen": 0}
        panel.etapa("captura", None)
        with open(salida / "generadas.jsonl", "a") as fg:
            for i, item in enumerate(faltan, 1):
                if item.resp is None:
                    if item.id not in generadas:
                        g = generar(s, item, a)
                        fg.write(json.dumps(g) + "\n")
                        fg.flush()
                        generadas[item.id] = g["resp"]
                        total["gen"] += len(g["resp"])
                        tg = f"{g['tg']:.0f} tok/s" if g["tg"] else "-"
                        panel.anotar(f"generada     {i}/{len(faltan)} {item.id}: "
                                     f"{len(g['resp']):,} tokens ({tg})"
                                     f"{', cortada' if g['cortado'] else ''}")
                    item.resp = generadas[item.id]
                if not item.resp:
                    panel.anotar(f"muestra      AVISO {item.id}: respuesta vacia, "
                                 "salteada")
                    continue
                pos = guardadas(item)
                libre = libre_gb(salida)
                if libre - pos * b / 1e9 < a.min_libre or escrito >= a.tope_gb:
                    panel.anotar(f"disco        parado: libre {libre:.0f} GB (minimo "
                                 f"{a.min_libre:g}), escrito {escrito:.1f} GB (tope "
                                 f"{a.tope_gb:g})")
                    break
                t0 = time.time()
                try:
                    m = capturar_uno(s, item, crudo, K, a.tope_pedido)
                except ValueError as e:
                    panel.anotar(f"muestra      MAL {item.id}: {e}")
                    raise SystemExit(f"captura de {item.id}: {e}") from None
                ruta = D.escribir_muestra(salida, m)
                n = m["tensores"]["tokens"].numel()
                perd = int(m["tensores"]["perdida"].sum())
                escrito += ruta.stat().st_size / 1e9
                total["pos"] += n
                total["perdida"] += perd
                total["muestras"] += 1
                panel.anotar(f"muestra      {i}/{len(faltan)} ok  {item.id} "
                             f"({item.grupo}{', apartada' if item.apartado else ''}): "
                             f"{item.largo():,} tokens, guarda {n:,} pos ({perd:,} "
                             f"con perdida) en {time.time() - t0:.1f} s; escrito "
                             f"{escrito:.1f} GB, libre {libre_gb(salida):.0f} GB")
        panel.anotar(f"captura      ok  {total['muestras']} muestras nuevas, "
                     f"{total['pos']:,} posiciones ({total['perdida']:,} con perdida),"
                     f" {total['gen']:,} tokens generados; escrito {escrito:.1f} GB, "
                     f"libre {libre_gb(salida):.0f} GB")
    finally:
        (crudo / "armado").unlink(missing_ok=True)
        if proc is not None:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)
        panel.cerrar()


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("que", choices=("planear", "capturar"))
    ap.add_argument("--salida", default=None,
                    help="por defecto datos/t/dflash2_captura")
    ap.add_argument("--fuentes", default="opencode,pensar,textos")
    ap.add_argument("--rep-pensar", type=int, default=2,
                    help="respuestas por tarea de pensar_q4 (semillas distintas)")
    ap.add_argument("--rep-textos", type=int, default=3)
    ap.add_argument("--max-largo", type=int, default=65536)
    ap.add_argument("--resp-estimada", type=int, default=RESP_ESTIMADA)
    ap.add_argument("--min-libre", type=float, default=MIN_LIBRE)
    ap.add_argument("--tope-gb", type=float, default=40.0)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--tope-generar", type=float, default=600)
    ap.add_argument("--tope-pedido", type=float, default=600)
    ap.add_argument("--url", default="http://localhost:8010")
    ap.add_argument("--carga", type=float, default=300)
    ap.add_argument("--fondo", action="store_true")
    llaves_q4.agregar(ap)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = parser()
    a = ap.parse_args(argv)
    datos = candado_gpu.datos()
    a.salida = a.salida or str(salida_por_defecto())
    a.modo = "base"
    if a.que == "planear":
        if a.candidata or a.fondo:
            ap.error("planear va sin --candidata ni --fondo: por lanzar_q4.py "
                     "herramienta captura_dflash2 --fondo -- planear")
        planear(a, datos)
        return
    if not a.candidata:
        ap.error("capturar va con --candidata (el modelo servido, sin DFlash2)")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        ap.error("capturar usa la placa: con su propio --fondo, no por lanzar_q4 --cpu")
    llaves_q4.aplicar_candidata(a, datos)
    llaves_q4.validar(a, False, datos)
    capturar(a, datos)


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
