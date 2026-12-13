"""Captura para reentrenar el borrador DFlash2 contra el Qwen4 servido SIN DFlash2
(DECISIONES filas 29 y 49).

    captura_dflash2_q4.py planear [--fuentes opencode,pensar,textos] [--rep-pensar 2]
        [--rep-textos 3] [--salida DIR]       (CPU: por lanzar_q4.py herramienta)
    captura_dflash2_q4.py capturar --candidata [--salida DIR] [--tope-gb 40] --fondo

Fuente ``swe`` (``--swe-entreno`` / ``--swe-eval``): los bancos de pedidos de agente de
SWE-rebench de ``armar_banco_codigo.py`` (la receta del borrador del 27B), con el
perfil ``--perfil-swe`` declarado; ``--opencode-corridas`` filtra las corridas
grabadas. Fuente ``genericos`` (``--genericos BANCO --genericos-vuelta N``): los
pedidos de codigo suelto, prosa y documento largo de ``dflash2_genericos.py armar``
de esa vuelta, cada uno con su perfil declarado (coder o primary) y
``--esfuerzo-genericos``; ``--genericos-apartados`` suma los apartados, que nunca se
entrenan. ``capturar --llaves-candidata --modelo DIR`` captura contra otro checkpoint
(p. ej. el rdsm) con las llaves de la candidata (dflash2_rdsm_q4.py).

``planear`` (CPU, sin placa) junta las secuencias (dflash2_datos): las sesiones de
opencode grabadas (el prompt en ids; la respuesta grabada solo da el largo para el
plan: se regenera), y los prompts de pensar_q4 y dflash2_textos (reasoning_effort
high);
aparta las de comparacion, ordena (apartadas primero, el resto mezclado con semilla
fija, para que cortar por disco deje las proporciones) y escribe ``plan.jsonl``.
Filas por grupo (secuencias, apartadas, tokens de prompt y de respuesta, posiciones a
guardar y GB) y la cuenta contra el disco (estimada para las que faltan generar).

``capturar`` (placa, candado): levanta la candidata en modo base (sin especular) con
``VLLM_Q4_CAPTURA_TAPS=SALIDA/crudo``. Todo sale del camino que se sirve: por
secuencia arma ``crudo/armado`` (desde P - 2048), GENERA la respuesta por decode
(by default with the real opencode sampling, DECISIONES 67: each request with its
profile from ``perfiles_q4``, the recorded one or the declared coder/primary split,
fixed seed per request; ``--muestreo-captura ficha`` goes back to Qwen's card, with
``--temperatura-agente`` 0,35 for opencode) con ``logprobs`` 16 y desarma. El
runner escribe los taps del prefill del prompt y de cada paso de decode; los objetivos son el top-16 crudo de cada paso. Junta los
archivos (ids y posiciones contra la secuencia: si no coinciden, MAL y corta) y
escribe la muestra ``m_<id>.safetensors`` (dflash2_datos). No hay segundo pase por
prefill: en la candidata prefill y decode difieren (KL media 2,9e-2 fila a fila).
Se puede retomar: salta las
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


def de_swe(a, tk) -> list[D.Item]:
    """Los bancos de SWE-rebench (``--swe-entreno`` y ``--swe-eval``, de
    armar_banco_codigo.py): el de evaluacion queda apartado entero. Los ids con el
    esfuerzo del perfil ``--perfil-swe`` (el de opencode: coder va con low), con los
    argumentos de las tool calls como diccionario (calibracion_q4.normalizar)."""
    import calibracion_q4
    import pensar_q4
    import perfiles_q4

    esfuerzo = (getattr(a, "esfuerzo_swe", None)
                or perfiles_q4.PERFILES_OPENCODE[a.perfil_swe]["esfuerzo"])

    def f(mensajes, herramientas):
        return pensar_q4.prompt(tk, calibracion_q4.normalizar(mensajes), herramientas,
                                esfuerzo)

    items: list[D.Item] = []
    for ruta, aparte in ((a.swe_entreno, False), (a.swe_eval, True)):
        if not ruta or not pathlib.Path(ruta).is_file():
            raise SystemExit(f"--fuentes swe pide --swe-entreno y --swe-eval: {ruta}")
        de = D.de_swe(pathlib.Path(ruta), f, aparte, a.perfil_swe)
        repos = {x.tarea for x in de}
        fila(f"swe          {'ok ' if de else 'MAL'} {len(de)} pedidos de "
             f"{len(repos)} repos de {pathlib.Path(ruta).name}"
             f"{' (apartados)' if aparte else ''}; perfil {a.perfil_swe}, esfuerzo "
             f"{esfuerzo}")
        if not de:
            raise SystemExit(f"{ruta}: sin pedidos")
        items += de
    return items


def de_genericos(a, tk) -> list[D.Item]:
    """El banco de ``dflash2_genericos.py armar`` (``--genericos``): los pedidos de
    ``--genericos-vuelta`` (0: solo los apartados) y, con ``--genericos-apartados``,
    tambien los apartados. Ids con ``--esfuerzo-genericos``."""
    import pensar_q4

    if not a.genericos or not pathlib.Path(a.genericos).is_file():
        raise SystemExit(f"--fuentes genericos pide --genericos BANCO: {a.genericos}")

    def f(mensajes, perfil):
        return pensar_q4.prompt(tk, mensajes, None, a.esfuerzo_genericos)

    de = D.de_genericos(pathlib.Path(a.genericos), f, a.genericos_vuelta,
                        a.genericos_apartados)
    from collections import Counter

    por = Counter((x.grupo, x.apartado) for x in de)
    fila(f"genericos    {'ok ' if de else 'MAL'} {len(de)} pedidos de la vuelta "
         f"{a.genericos_vuelta}"
         f"{' y los apartados' if a.genericos_apartados else ''}: "
         + ", ".join(f"{g}{' apartados' if ap else ''} {n}"
                     for (g, ap), n in sorted(por.items()))
         + f"; esfuerzo {a.esfuerzo_genericos}")
    if not de:
        raise SystemExit(f"{a.genericos}: sin pedidos para la vuelta "
                         f"{a.genericos_vuelta}")
    return de


def ordenar(items: list[D.Item], semilla: int = SEMILLA) -> list[D.Item]:
    """Todo mezclado con semilla fija (origenes y apartadas): un corte por tope de
    disco o de tiempo deja las proporciones."""
    out = list(items)
    random.Random(semilla).shuffle(out)
    return out


def estimadas(texto: str) -> dict[str, int]:
    """``pensar=1000,textos=3700`` -> tokens de respuesta estimados por origen para
    las que faltan generar (los de la piloto del 08-12 con tope 4096)."""
    return {k.strip(): int(v) for k, v in (p.split("=") for p in texto.split(","))}


def largo_resp(item: D.Item, estimada: dict[str, int], tope: int) -> int:
    """La respuesta grabada (opencode, se regenera: su largo es la estimacion) o la
    estimada del origen, con el tope de ``--max-tokens``."""
    resp = len(item.resp) if item.resp is not None else estimada.get(origen(item),
                                                                      RESP_ESTIMADA)
    return min(resp, tope)


def guardadas(item: D.Item, estimada: dict[str, int], tope: int) -> int:
    """Posiciones que va a guardar la muestra."""
    P = len(item.prompt)
    ini, fin = D.tramo(P, P + largo_resp(item, estimada, tope))
    return fin - ini


def resumen_plan(items: list[D.Item], estimada: dict[str, int], tope: int) -> dict:
    """Por grupo: secuencias, apartadas, tokens y posiciones a guardar."""
    por: dict[str, dict] = {}
    for x in items:
        g = por.setdefault(x.grupo, {"seq": 0, "apartadas": 0, "prompt": 0,
                                     "resp": 0, "estimada": 0, "pos": 0})
        g["seq"] += 1
        g["apartadas"] += x.apartado
        g["prompt"] += len(x.prompt)
        g["resp" if x.resp is not None else "estimada"] += largo_resp(x, estimada,
                                                                       tope)
        g["pos"] += guardadas(x, estimada, tope)
    return por


def planear(a, datos: pathlib.Path) -> None:
    salida = pathlib.Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    fuentes = a.fuentes.split(",")
    items: list[D.Item] = []
    if "opencode" in fuentes:
        oc, cuenta = D.de_opencode(datos / "t" / "opencode", a.opencode_corridas)
        fila(f"opencode     {'ok ' if oc else 'MAL'} {cuenta['archivos']} sesiones "
             f"(corridas {a.opencode_corridas}), {cuenta['filas']} "
             f"pedidos de chat, {len(oc)} con ids de prompt y respuesta; sin ids "
             f"{cuenta['sin_ids']}, repetidos {cuenta['repetidos']}")
        if not oc:
            raise SystemExit(f"ninguna sesion de opencode en {a.opencode_corridas}")
        items += oc
    if "swe" in fuentes:
        items += de_swe(a, tokenizer(datos))
    if "genericos" in fuentes:
        items += de_genericos(a, tokenizer(datos))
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
    est = estimadas(a.resp_estimada)
    por = resumen_plan(items, est, a.max_tokens)
    b = D.bytes_por_posicion()
    tot = {"pos": 0, "gen": 0, "prompt": 0}
    for g, r in sorted(por.items()):
        tot["pos"] += r["pos"]
        tot["gen"] += r["resp"] + r["estimada"]
        tot["prompt"] += r["prompt"]
        fila(f"grupo {g:<16} {r['seq']} secuencias ({r['apartadas']} apartadas), "
             f"prompt {r['prompt']:,}, respuesta grabada {r['resp']:,} + estimada "
             f"{r['estimada']:,} (tope {a.max_tokens}); guarda {r['pos']:,} pos, "
             f"{r['pos'] * b / 1e9:.1f} GB")
    horas = (tot["gen"] / a.tg + tot["prompt"] / a.pp) / 3600
    fila(f"tiempo       estimado {horas:.1f} h: {tot['gen']:,} tokens por decode a "
         f"{a.tg:g} tok/s + {tot['prompt']:,} de prefill a {a.pp:g} tok/s")
    gb = tot["pos"] * b / 1e9
    libre = libre_gb(salida)
    queda = libre - gb
    bien = queda >= a.min_libre
    fila(f"disco        {'ok ' if bien else 'MAL'} el plan escribe ~{gb:.1f} GB "
         f"({b:,} B por posicion; estimadas {a.resp_estimada}); libre {libre:.0f} "
         f"GB, quedarian {queda:.0f} (minimo {a.min_libre:g}); --tope-gb lo corta")
    from collections import Counter

    perfiles = Counter("{} {}".format(*perfil_de(x, a)) for x in items)
    fila(f"sampling     {a.muestreo_captura}: "
         + ", ".join(f"{k} {v}" for k, v in sorted(perfiles.items())))
    with open(salida / "plan.jsonl.tmp", "w") as f:
        for x in items:
            f.write(json.dumps(x.__dict__) + "\n")
    os.replace(salida / "plan.jsonl.tmp", salida / "plan.jsonl")
    fila(f"plan         ok  {len(items)} secuencias en {salida / 'plan.jsonl'}")


def leer_plan(ruta: pathlib.Path) -> list[D.Item]:
    if not ruta.is_file():
        raise SystemExit(f"falta {ruta}: primero planear")
    with open(ruta) as f:
        return [D.Item(**json.loads(x)) for x in f if x.strip()]


def origen(item: D.Item) -> str:
    if item.grupo == "agente":
        return "agente"
    return "pensar" if item.grupo.startswith("pensar") else "textos"


def elegir_piloto(items: list[D.Item], n: int) -> list[D.Item]:
    """N secuencias repartidas entre los tres origenes, en el orden del plan, con la
    primera apartada de cada origen (la piloto tiene con que evaluar)."""
    origenes = ("agente", "pensar", "textos")
    out: list[D.Item] = []
    for k, o in enumerate(origenes):
        cupo = n // 3 + (k < n % 3)
        de = [x for x in items if origen(x) == o]
        aparte = [x for x in de if x.apartado][:1]
        out += aparte + [x for x in de if not x.apartado][: max(0, cupo - len(aparte))]
    return out


def revisar_logprobs(log: pathlib.Path, panel) -> None:
    """Fila ``logprobs``: el servidor no cambio ``logprobs_mode`` (el defecto de vLLM
    es ``raw_logprobs``: los objetivos son la distribucion cruda, antes de temperatura
    y top_p)."""
    import re

    import registro_servidor

    texto = registro_servidor.leer(log)
    args = re.search(r"non-default args: (.*)", texto)
    ok = args is not None and "logprobs_mode" not in args.group(1)
    panel.anotar(f"logprobs     {'ok ' if ok else 'MAL'} raw_logprobs (el defecto de "
                 f"vLLM; logprobs_mode "
                 f"{'no se pasa' if ok else 'pasado o sin la linea de argumentos'})")
    if not ok:
        raise SystemExit(f"los logprobs no son los crudos: ver {log}")


def alineacion(gen: list[int], tops: dict, P: int) -> tuple[float, float]:
    """En la fila P - 1 + i (la que predice el token generado i): la tasa con que ese
    token esta en el top-16 guardado y con que es su argmax. Con la ficha (top_k 20)
    casi siempre esta; un corrimiento de una fila lo bajaria a casi nada."""
    import numpy as np

    filas = tops["top_ids"][P - 1: P - 1 + len(gen)]
    g = np.asarray(gen)[:, None]
    return float((filas == g).any(1).mean()), float((filas[:, 0] == g[:, 0]).mean())


def juntar_crudo(crudo: pathlib.Path, seq: list[int], desde: int, ini: int):
    """Los taps [L - ini, capas, oculto] de los pasos del pedido (prefill del prompt y
    un paso de decode por token generado), validados contra la secuencia: posiciones
    ``desde`` .. L-2 en orden y sin huecos, y sus ids. El ultimo token generado no se
    procesa (no hay paso despues): su fila va en cero y no es ancla ni contexto de
    ninguna. Lo de despues de L-2 (un pedido cortado) se descarta."""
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
    dentro = pos <= L - 2
    taps, ids, pos = taps[dentro], ids[dentro], pos[dentro]
    esperadas = torch.arange(desde, L - 1)
    if pos.shape != esperadas.shape or not torch.equal(pos, esperadas):
        raise ValueError(f"posiciones {pos[:3].tolist()}..{pos[-3:].tolist()} "
                         f"({pos.numel()}), se esperaban {desde}..{L - 2}")
    if not torch.equal(ids, torch.tensor(seq[desde: L - 1], dtype=torch.int64)):
        malas = int((ids != torch.tensor(seq[desde: L - 1])).sum())
        raise ValueError(f"{malas} ids del paso distintos de la secuencia")
    for p in archivos:
        p.unlink()
    return torch.cat([taps[ini - desde:], taps.new_zeros(1, *taps.shape[1:])])


def perfil_de(item: D.Item, a) -> tuple[str, str]:
    """(profile, where it came from) of a request. Default (``--muestreo-captura
    opencode``, DECISIONES 67): the profile the item declares (``{"perfil": ...}``,
    the SWE-rebench banks of the 27B recipe), else the opencode profile its recording
    carried
    (``perfiles_q4.perfil_grabado``); without one, the declared coder/primary split
    (``perfiles_q4.perfil_repartido``). ``ficha``: the sampling before 67."""
    import perfiles_q4

    if getattr(a, "muestreo_captura", "opencode") == "ficha":
        return "ficha", "--muestreo-captura ficha"
    declarado = (item.muestreo or {}).get("perfil")
    if declarado in perfiles_q4.PERFILES_CAPTURA:
        return declarado, "declared"
    p = perfiles_q4.perfil_grabado(item.muestreo)
    if p is not None:
        return p, "recorded"
    return perfiles_q4.perfil_repartido(item.id), "split"


def muestreo_de(item: D.Item, a) -> dict:
    """The sampling of one request, with a fixed seed per request. Default: the
    opencode profile of ``perfil_de`` (``perfiles_q4.PERFILES_OPENCODE``, the table
    the battery uses). ``--muestreo-captura ficha`` (before DECISIONES 67): Qwen's
    card (T 1, top_p 0.95, top_k 20), opencode requests with
    ``--temperatura-agente``."""
    import perfiles_q4
    import pruebas_q4

    perfil, _ = perfil_de(item, a)
    if perfil == "ficha":
        m = {**pruebas_q4.FICHA, "seed": SEMILLA + item.semilla}
        if item.grupo == "agente":
            m["temperature"] = a.temperatura_agente
        return m
    return {**perfiles_q4.PERFILES_OPENCODE[perfil]["muestreo"],
            "seed": perfiles_q4.semilla_de(item.id, SEMILLA)}


def tops_de(top: list[dict[int, float]], P: int, L: int, k: int) -> dict:
    """El top-k de cada paso de decode (el que genero el token P + i) a la fila
    P - 1 + i; las filas del prompt van en cero (no tienen perdida)."""
    import numpy as np

    if len(top) != L - P:
        raise ValueError(f"{len(top)} pasos con logprobs para {L - P} tokens")
    top_ids = np.zeros((L - 1, k), np.int32)
    top_lp = np.full((L - 1, k), -30.0, np.float32)
    for i, d in enumerate(top):
        filas = sorted(((float(v), int(t)) for t, v in d.items()), reverse=True)[:k]
        if len(filas) < k:
            raise ValueError(f"paso {i}: {len(filas)} de {k} en el top")
        top_ids[P - 1 + i] = [t for _, t in filas]
        top_lp[P - 1 + i] = [v for v, _ in filas]
    return {"top_ids": top_ids, "top_lp": top_lp}


def capturar_uno(s, item: D.Item, crudo: pathlib.Path, a):
    """Genera la respuesta por decode (sin especular) con la captura armada desde el
    contexto que puede hacer falta, y arma la muestra: taps del prefill del prompt y
    de cada paso de decode, objetivos = el top-16 crudo de cada paso (logprobs)."""
    P = len(item.prompt)
    desde = max(0, P - D.CONTEXTO)
    for p in crudo.glob("c_*.safetensors"):
        p.unlink()
    (crudo / "armado").write_text(str(desde))
    try:
        limite = time.perf_counter() + a.tope_generar
        r = s.generar(item.id, item.prompt, a.max_tokens, limite, logprobs=K,
                      muestreo=muestreo_de(item, a))
    finally:
        (crudo / "armado").unlink(missing_ok=True)
    gen = list(r["ids"])
    if len(gen) < 2:
        return None, r
    seq = item.prompt + gen
    tops = tops_de(r["top"], P, len(seq), K)
    ini, _ = D.tramo(P, len(seq))
    r["archivos"] = len(list(crudo.glob("c_*.safetensors")))
    r["en_top"], r["top1"] = alineacion(gen, tops, P)
    taps = juntar_crudo(crudo, seq, desde, ini)
    item.resp = gen
    m = D.armar_muestra(item, ini, taps, tops)
    r["perfil"], r["perfil_de"] = perfil_de(item, a)
    m["meta"]["perfil"] = r["perfil"]
    return m, r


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
    items = leer_plan(pathlib.Path(a.plan) if a.plan else salida / "plan.jsonl")
    if a.max_secuencias:
        items = elegir_piloto(items, a.max_secuencias)
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    registro = datos / "t" / "avance_captura_dflash2.log"
    al_fondo(registro)
    panel = Panel("captura dflash2", registro)
    proc = None
    try:
        from collections import Counter

        perfiles = Counter("{} {}".format(*perfil_de(x, a)) for x in items)
        panel.anotar(f"sampling     {a.muestreo_captura}: " + ", ".join(
            f"{k} {v}" for k, v in sorted(perfiles.items())))
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        llaves_q4.revisar_vllm(panel)
        espera = candado_gpu.espera_de_cola()
        if candado_gpu.tomar_en_panel(panel, "captura_dflash2_q4", espera):
            llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        candado_gpu.revisar_placas(panel, espera=min(espera, 120))
        hechas = {p.name for p in D.listar_muestras(salida)}
        faltan = [x for x in items if D.nombre_muestra(x.id) not in hechas]
        panel.anotar(f"plan         {len(items)} secuencias, {len(hechas)} ya "
                     f"capturadas, {len(faltan)} por hacer; libre "
                     f"{libre_gb(salida):.0f} GB")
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
        revisar_logprobs(log, panel)
        b = D.bytes_por_posicion()
        escrito = sum(p.stat().st_size for p in D.listar_muestras(salida)) / 1e9
        total = {"pos": 0, "perdida": 0, "muestras": 0, "gen": 0, "archivos": 0,
                 "bytes": 0, "en_top": 0.0, "top1": 0.0, "s_gen": 0.0}
        malas = 0
        panel.etapa("captura", None)
        for i, item in enumerate(faltan, 1):
            pos = guardadas(item, estimadas(a.resp_estimada), a.max_tokens)
            libre = libre_gb(salida)
            if libre - pos * b / 1e9 < a.min_libre or escrito >= a.tope_gb:
                panel.anotar(f"disco        parado: libre {libre:.0f} GB (minimo "
                             f"{a.min_libre:g}), escrito {escrito:.1f} GB (tope "
                             f"{a.tope_gb:g})")
                break
            t0 = time.time()
            try:
                m, r = capturar_uno(s, item, crudo, a)
            except ValueError as e:
                panel.anotar(f"muestra      MAL {item.id}: {e}")
                raise SystemExit(f"captura de {item.id}: {e}") from None
            total["gen"] += r["generados"]
            if m is None:
                panel.anotar(f"muestra      AVISO {item.id}: {r['generados']} tokens "
                             "generados, salteada")
                continue
            ruta = D.escribir_muestra(salida, m)
            n = m["tensores"]["tokens"].numel()
            perd = int(m["tensores"]["perdida"].sum())
            tam = ruta.stat().st_size
            escrito += tam / 1e9
            g = r["generados"]
            for k, v in (("pos", n), ("perdida", perd), ("muestras", 1),
                         ("archivos", r["archivos"]), ("bytes", tam),
                         ("en_top", r["en_top"] * g), ("top1", r["top1"] * g),
                         ("s_gen", (g - 1) / r["tg"] if r["tg"] else 0.0)):
                total[k] += v
            bien = r["en_top"] >= a.min_en_top
            malas += not bien
            tg = f"{r['tg']:.0f} tok/s" if r["tg"] else "-"
            panel.anotar(f"muestra      {i}/{len(faltan)} {'ok ' if bien else 'MAL'} "
                         f"{item.id} ({item.grupo}"
                         f"{', apartada' if item.apartado else ''}; {r['perfil']} "
                         f"{r['perfil_de']}): prompt "
                         f"{len(item.prompt):,}, generados {g:,} por decode ({tg}"
                         f"{', cortada' if r['cortado'] else ''}); muestreado en el "
                         f"top-16 {r['en_top']:.1%}, argmax {r['top1']:.1%}; "
                         f"{r['archivos']:,} archivos de paso; guarda {n:,} pos "
                         f"({perd:,} con perdida), {tam / 1e6:.0f} MB, "
                         f"{tam / n:,.0f} B/pos, en {time.time() - t0:.0f} s; "
                         f"escrito {escrito:.2f} GB, libre {libre_gb(salida):.0f} GB")
        g = max(total["gen"], 1)
        tg = (f"{total['gen'] / total['s_gen']:.0f} tok/s" if total["s_gen"]
              else "-")
        bien = malas == 0 and total["muestras"] > 0
        panel.anotar(f"captura      {'ok ' if bien else 'MAL'} {total['muestras']} "
                     f"muestras nuevas, {total['pos']:,} posiciones "
                     f"({total['perdida']:,} con perdida), {total['gen']:,} tokens "
                     f"generados a {tg} (sin el gancho: 168); muestreado en el "
                     f"top-16 {total['en_top'] / g:.1%}, argmax {total['top1'] / g:.1%}"
                     f"; {total['archivos']:,} archivos de paso (solo rango 0: las "
                     f"posiciones sin repetir), {total['bytes'] / 1e9:.2f} GB, "
                     f"{total['bytes'] / max(total['pos'], 1):,.0f} B/pos; libre "
                     f"{libre_gb(salida):.0f} GB")
        if not bien:
            raise SystemExit("captura: alguna muestra con los objetivos corridos")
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
    ap.add_argument("--plan", default=None,
                    help="plan.jsonl a capturar (por defecto SALIDA/plan.jsonl)")
    ap.add_argument("--max-secuencias", type=int, default=0,
                    help="piloto: N secuencias repartidas entre agente, pensar y "
                    "textos, con una apartada de cada origen (0: todas)")
    ap.add_argument("--fuentes", default="opencode,pensar,textos",
                    help="opencode, pensar, textos, swe (bancos de SWE-rebench) y "
                    "genericos (banco de dflash2_genericos.py)")
    ap.add_argument("--opencode-corridas", default="*",
                    help="patron glob de las corridas de datos/t/opencode")
    ap.add_argument("--swe-entreno", help="banco de armar_banco_codigo.py a entrenar")
    ap.add_argument("--swe-eval", help="banco de evaluacion (queda apartado)")
    ap.add_argument("--perfil-swe", default="coder",
                    choices=("coder", "primary"),
                    help="perfil de opencode de los pedidos de swe (muestreo y "
                    "esfuerzo; el 27B: coder)")
    ap.add_argument("--esfuerzo-swe", choices=("off", "low", "high", "xhigh"),
                    help="reasoning_effort de los pedidos de swe; por defecto el "
                    "del perfil")
    ap.add_argument("--genericos",
                    help="banco de dflash2_genericos.py armar (fuente genericos)")
    ap.add_argument("--genericos-vuelta", type=int, default=1,
                    help="vuelta de los pedidos genericos a planear (0: solo los "
                    "apartados)")
    ap.add_argument("--genericos-apartados", action="store_true",
                    help="sumar los genericos apartados (se capturan para la "
                    "evaluacion fuera de linea; nunca se entrenan)")
    ap.add_argument("--esfuerzo-genericos", default="high",
                    choices=("off", "low", "high", "xhigh"),
                    help="reasoning_effort de los pedidos genericos (high, como "
                    "--esfuerzo-swe de dflash2_rdsm_q4)")
    ap.add_argument("--rep-pensar", type=int, default=2,
                    help="respuestas por tarea de pensar_q4 (semillas distintas)")
    ap.add_argument("--rep-textos", type=int, default=3)
    ap.add_argument("--max-largo", type=int, default=65536)
    ap.add_argument("--resp-estimada", default="pensar=1000,textos=3700",
                    help="tokens de respuesta por origen para el plan (piloto 08-12)")
    ap.add_argument("--tg", type=float, default=138.0,
                    help="tok/s de decode con el gancho (piloto 08-12), para el plan")
    ap.add_argument("--pp", type=float, default=5800.0,
                    help="tok/s de prefill para el plan (estimado)")
    ap.add_argument("--min-libre", type=float, default=MIN_LIBRE)
    ap.add_argument("--tope-gb", type=float, default=40.0)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--tope-generar", type=float, default=900)
    ap.add_argument("--muestreo-captura", choices=("opencode", "ficha"),
                    default="opencode",
                    help="opencode (default, DECISIONES 67): each request with its "
                    "opencode profile (perfiles_q4; recorded, else the declared "
                    "coder/primary split) and a fixed seed per request; ficha: the "
                    "sampling before 67 (Qwen card, agent with --temperatura-agente)")
    ap.add_argument("--temperatura-agente", type=float, default=0.35,
                    help="with --muestreo-captura ficha: temperature of the opencode "
                    "requests (the rest, the card)")
    ap.add_argument("--min-en-top", type=float, default=0.95,
                    help="tasa minima del token muestreado en el top-16 guardado")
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
    if not (a.candidata or a.llaves_candidata):
        ap.error("capturar va con --candidata o --llaves-candidata --modelo DIR (el "
                 "modelo servido, sin DFlash2)")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        ap.error("capturar usa la placa: con su propio --fondo, no por lanzar_q4 --cpu")
    llaves_q4.aplicar_candidata(a, datos)
    llaves_q4.validar(a, False, datos)
    capturar(a, datos)


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
