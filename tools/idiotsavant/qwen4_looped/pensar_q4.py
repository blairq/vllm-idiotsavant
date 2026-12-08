"""Cuanto piensa y cuanto acierta el Qwen4 servido por ``reasoning_effort``, en codigo.

    .venv/bin/python tools/idiotsavant/qwen4_looped/pensar_q4.py preparar --fondo
    .venv/bin/python tools/idiotsavant/qwen4_looped/pensar_q4.py medir base \\
        --candidata [--niveles off,low,high] [--max-tokens 16384] --fondo

``preparar`` (CPU, sin placa): arma ``datos/t/pensar/tareas.jsonl`` (pensar_tareas.py:
HumanEval+, arreglos con bug inyectado, LiveCodeBench lite, agente, espanol, BFCL) y
comprueba cada correccion con su respuesta buena; baja BFCL una vez (commit fijo) a
``datos/t/pensar/fuentes``. Deja ``tareas.json`` con la huella y el conteo.

``medir`` (placa): levanta vLLM como pruebas_q4.py (mismas llaves, ``--candidata``) y,
por nivel, corre cada tarea de a una (``--muestreo greedy|modelo|ficha``, ``--semilla``,
``--repetition-penalty``, ``--presence-penalty``; fila ``muestreo`` con lo enviado y
``preserve_thinking``), con el mismo tope de tokens. Las cortadas se clasifican en loop
literal o largo sin repetir (pensar_cortadas.py). Niveles de
la plantilla del Qwen4 (``encoding_qwen4.py``): ``off`` (prellena ``<think></think>``),
``low``, ``high`` y ``xhigh`` (un system "Reasoning effort is set to X." y ``<think>``
abierto); sin ``reasoning_effort`` la plantilla usa ``high``. No hay ``medium``.

El pensamiento y la respuesta se separan por ids: lo generado hasta el primer
``</think>`` (el id que la plantilla pone en ``off``) es pensamiento; lo de despues,
respuesta. La respuesta se corrige en la caja (pensar_caja.py: proceso aparte, sin red,
solo lectura salvo su carpeta, tope de memoria y de tiempo); el tiempo de las pruebas
no cuenta en los segundos de la tarea.

Filas del panel: ``tareas`` (huella y conteo contra el manifiesto), ``caja`` (la sonda
de aislamiento), ``prompts`` (cada nivel lleva su instruccion: MAL si no), una fila
``nivel X`` por nivel (acierto sobre las no cortadas, cortadas aparte, tokens de
pensamiento media/mediana/p90, respuesta, total, s/tarea, tok/s, vueltas del
pensamiento), una ``  X/grupo`` por grupo y una ``apareado A-B`` por par de niveles
(mismas tareas sin cortar en ninguno de los dos: gana, pierde, empata y la diferencia
de acierto con su intervalo del 95 %). Por tarea, ``resultados.jsonl`` y la respuesta
entera en ``adjuntos/NIVEL/``; una fila por nivel en ``datos/t/pensar/pensar.tsv``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import shutil
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import candado_gpu  # noqa: E402
import pensar_caja  # noqa: E402
import pensar_cortadas  # noqa: E402
import pensar_chat  # noqa: E402
import pensar_forma  # noqa: E402
import pensar_tareas as T  # noqa: E402
from panel_q4 import Panel, al_fondo, bajar, para_archivo  # noqa: E402

# Los que se pueden pedir. La plantilla (encoding_qwen4.py) admite off, low, high y
# xhigh; medium y max los rechaza con ValueError (fila prompts MAL, no se mide).
NIVELES = ("off", "low", "medium", "high", "xhigh", "max")
POR_DEFECTO = "off,low,high"
MAX_TOKENS = 16384
SEG_TAREA = 1800.0
SEG_PYTHON = 30.0
VUELTAS = {
    "wait": r"\bwait\b", "but": r"\bbut\b", "alternatively": r"\balternatively\b",
    "hmm": r"\bhmm+\b", "actually": r"\bactually\b", "espera": r"\bespera\b",
    "sin embargo": r"\bsin embargo\b",
}
COLUMNAS_TSV = ("fecha", "config", "commit", "huella", "nivel", "tareas", "ok",
                "evaluadas", "cortadas", "acierto", "pens_media", "pens_mediana",
                "pens_p90", "resp_media", "total_media", "seg_tarea", "tok_s",
                "vueltas_media", "cortadas_loop", "muestreo", "temperature", "top_p",
                "top_k", "min_p", "presence_penalty", "repetition_penalty", "seed",
                "preserve_thinking")
MUESTREOS = ("greedy", "modelo", "ficha", "opencode")
# El perfil de codigo del cliente real (~/.config/opencode/opencode.jsonc, extraBody
# del canal perfil_principal; ahi va con max_tokens 32768 y reasoning_effort
# "medium", que el Qwen4 rechaza: aca va con --niveles high).
OPENCODE = {"temperature": 0.35, "top_p": 0.95, "top_k": 20, "min_p": 0.08,
            "presence_penalty": 0.0, "repetition_penalty": 1.05}
SEMILLA = 20261207
PRESERVE_THINKING = True
# La ficha del modelo (huggingface.co/Qwen/Qwen4-35B-A3B): con pensamiento y sin el.
FICHA = {
    "pensando": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "off": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 1.5, "repetition_penalty": 1.0},
}
DEL_MODELO = ("temperature", "top_k", "top_p")
MODELO_SERVIR = "q4-w4"  # el de servir_q4.sh sin --modelo
# Cruce de cada respuesta con el parser de llamadas del servidor (pensar_forma).
CRUCE_SERVIDOR = True


def carpeta(datos: pathlib.Path) -> pathlib.Path:
    return datos / "t" / "pensar"


# ---------------------------------------------------------------- muestreo

def config_generacion(modelo: pathlib.Path) -> dict:
    """``temperature``, ``top_k`` y ``top_p`` del ``generation_config.json`` del
    modelo servido; corta si falta alguno o si ``do_sample`` no es true."""
    ruta = modelo / "generation_config.json"
    if not ruta.exists():
        raise SystemExit(f"--muestreo modelo: sin {ruta}")
    g = json.loads(ruta.read_text())
    faltan = [k for k in DEL_MODELO if k not in g]
    if faltan or g.get("do_sample") is not True:
        raise SystemExit(f"--muestreo modelo: {ruta} sin {faltan or 'do_sample true'}")
    return {k: g[k] for k in DEL_MODELO}


def muestreo(modo: str, nivel: str, semilla: int, generacion: dict | None = None,
             repeticion: float | None = None, presencia: float | None = None
             ) -> dict:
    """Los parametros de muestreo que van en cada pedido de ``nivel``: ``greedy``
    (temperatura 0), ``modelo`` (los del generation_config del servido) o ``ficha``
    (``FICHA``, distinto con y sin pensamiento) u ``opencode`` (``OPENCODE``, el del
    cliente real, igual en todo nivel). ``seed`` siempre; las penalizaciones
    pedidas pisan las del modo."""
    if modo == "greedy":
        p = {"temperature": 0.0}
    elif modo == "modelo":
        if generacion is None:
            raise ValueError("muestreo modelo sin generation_config")
        p = dict(generacion)
    elif modo == "ficha":
        p = dict(FICHA["off" if nivel == "off" else "pensando"])
    elif modo == "opencode":
        p = dict(OPENCODE)
    else:
        raise ValueError(f"muestreo {modo}")
    p["seed"] = semilla
    if repeticion is not None:
        p["repetition_penalty"] = repeticion
    if presencia is not None:
        p["presence_penalty"] = presencia
    return p


def cuerpo_con(ruta: str, cuerpo: dict, extra: dict) -> dict:
    """El cuerpo de un pedido con el muestreo encima (solo /v1/completions)."""
    return {**cuerpo, **extra} if ruta == "/v1/completions" else cuerpo


def fila_muestreo(modo: str, por_nivel: dict[str, dict], previos: int) -> str:
    valores = "; ".join(
        f"{n}: " + ", ".join(f"{k}={v}" for k, v in sorted(p.items()))
        for n, p in por_nivel.items())
    return (f"muestreo     ok  {modo} | {valores} | preserve_thinking="
            f"{PRESERVE_THINKING} (tareas con turnos previos del asistente: "
            f"{previos})")


# ---------------------------------------------------------------- lectura

def marcas(tk) -> tuple[int, int]:
    """(id de ``<think>``, id de ``</think>``): los dos ultimos del prompt ``off``."""
    ids = prompt(tk, [{"role": "user", "content": "x"}], None, "off")
    return ids[-2], ids[-1]


def prompt(tk, mensajes: list[dict], herramientas, nivel: str) -> list[int]:
    ids = tk.apply_chat_template(mensajes, tools=herramientas,
                                 add_generation_prompt=True, tokenize=True,
                                 reasoning_effort=nivel,
                                 preserve_thinking=PRESERVE_THINKING)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


EFECTIVO = re.compile(r"Reasoning effort is set to (\w+)\.")


def ramas(tk, niveles: list[str]) -> dict[str, tuple[str | None, str]]:
    """Por nivel pedido, la rama de la plantilla en que cae (el nivel que escribe en
    "Reasoning effort is set to X." y si prellena ``<think></think>``), o None y el
    error si la plantilla lo rechaza."""
    mensajes = [{"role": "user", "content": "x"}]
    out = {}
    for n in niveles:
        try:
            texto = tk.apply_chat_template(mensajes, add_generation_prompt=True,
                                           tokenize=False, reasoning_effort=n)
        except ValueError as e:
            out[n] = (None, str(e).strip().splitlines()[0])
            continue
        m = EFECTIVO.search(texto)
        efectivo = m.group(1) if m else "sin instruccion"
        cerrado = texto.endswith("<think></think>")
        out[n] = (efectivo + (" con <think></think>" if cerrado else ""), "")
    return out


def iguales(prompts: dict, niveles: list[str], ids: list[str]) -> list[str]:
    """Pares de niveles con el mismo prompt en todas las tareas."""
    return [f"{x}={y}" for i, x in enumerate(niveles) for y in niveles[i + 1:]
            if all(prompts[x, t] == prompts[y, t] for t in ids)]


def revisar_prompt(tk, mensajes, herramientas, nivel: str, ids: list[int],
                   apertura: int, cierre: int) -> str | None:
    """None si el prompt es el del nivel; si no, por que."""
    texto = tk.apply_chat_template(mensajes, tools=herramientas,
                                   add_generation_prompt=True, tokenize=False,
                                   reasoning_effort=nivel,
                                   preserve_thinking=PRESERVE_THINKING)
    if nivel == "off":
        if ids[-2:] != [apertura, cierre]:
            return "off sin <think></think> al final"
        return None
    if ids[-1] != apertura:
        return f"{nivel} no termina en <think>"
    if f"Reasoning effort is set to {nivel}." not in texto:
        return f"{nivel} sin su instruccion"
    return None


def separar(gen: list[int], cierre: int, nivel: str) -> tuple[list[int], list[int],
                                                            bool]:
    """(pensamiento, respuesta, cerro): por ids. En ``off`` todo es respuesta."""
    if nivel == "off":
        return [], list(gen), True
    if cierre in gen:
        i = gen.index(cierre)
        return list(gen[:i]), list(gen[i + 1:]), True
    return list(gen), [], False


def vueltas(texto: str) -> dict[str, int]:
    bajo = texto.lower()
    return {k: len(re.findall(p, bajo)) for k, p in VUELTAS.items()}


# ---------------------------------------------------------------- correccion

def corregir(tarea: dict, respuesta: str, datos: pathlib.Path | None
             ) -> tuple[str, str, float]:
    """(resultado, detalle, segundos de la prueba). resultado: ok, fallo, tiempo o
    sin_codigo."""
    v = tarea["verif"]
    if v["tipo"] == "llamadas":
        ok, detalle = T.corregir_llamadas(respuesta, v)
        return ("ok" if ok else "fallo"), detalle, 0.0
    if v["tipo"] == "plan":
        ok, detalle = T.corregir_plan(respuesta, v)
        return ("ok" if ok else "fallo"), detalle, 0.0
    codigo = T.extraer_codigo(respuesta)
    if codigo is None:
        return "sin_codigo", "sin bloque de codigo", 0.0
    if v["tipo"] == "python":
        c = pensar_caja.correr({"prueba.py": T.programa_python(codigo, v)},
                               "prueba.py", SEG_PYTHON, datos)
    elif v["tipo"] == "stdin":
        c = pensar_caja.correr(
            {"sol.py": codigo, "casos.json": json.dumps(v["casos"]),
             "corredor.py": T.CORREDOR_STDIN, "tope.txt": str(T.SEG_CASO)},
            "corredor.py", T.tope_stdin(v), datos)
        if c.resultado == "fallo" and "tiempo" in c.salida:
            return "tiempo", c.salida.strip()[-200:], c.segundos
    else:
        raise ValueError(f"verif {v['tipo']}")
    return c.resultado, c.salida.strip()[-200:], c.segundos


# ---------------------------------------------------------------- cuentas

def percentil(xs: list[float], p: float) -> float:
    """Rango mas cercano (sin interpolar)."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    return float(s[max(0, math.ceil(p / 100 * len(s)) - 1)])


def mediana(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    s, n = sorted(xs), len(xs)
    return float(s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)


def media(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def resumen(filas: list[dict]) -> dict:
    """Las cifras de un nivel (o de un grupo de un nivel). El acierto es sobre las
    tareas que no se cortaron; las cortadas van aparte."""
    cortadas = [f for f in filas if f["cortada"]]
    evaluadas = [f for f in filas if not f["cortada"]]
    ok = sum(f["resultado"] == "ok" for f in evaluadas)
    seg = sum(f["seg"] for f in filas)
    gen = sum(f["generados"] for f in filas)
    return {
        "tareas": len(filas), "ok": ok, "evaluadas": len(evaluadas),
        "cortadas": len(cortadas),
        "cortadas_loop": sum(f.get("corte") == pensar_cortadas.LOOP for f in cortadas),
        "acierto": ok / len(evaluadas) if evaluadas else float("nan"),
        "pens_media": media([f["pens"] for f in filas]),
        "pens_mediana": mediana([f["pens"] for f in filas]),
        "pens_p90": percentil([f["pens"] for f in filas], 90),
        "resp_media": media([f["resp"] for f in filas]),
        "total_media": media([f["generados"] for f in filas]),
        "seg_tarea": seg / len(filas) if filas else float("nan"),
        "tok_s": gen / seg if seg else float("nan"),
        "vueltas_media": media([sum(f["vueltas"].values()) for f in filas]),
        "con_vueltas": sum(any(f["vueltas"].values()) for f in filas),
    }


def apareado(a: list[dict], b: list[dict]) -> dict:
    """A contra B en las mismas tareas, sin las cortadas en alguno de los dos: gana
    (A ok, B no), pierde, empata y la diferencia de acierto A - B con su intervalo
    del 95 % (normal sobre las diferencias por tarea)."""
    pb = {f["id"]: f for f in b}
    comunes = [(f, pb[f["id"]]) for f in a if f["id"] in pb]
    fuera = sum(x["cortada"] or y["cortada"] for x, y in comunes)
    pares = [(x["resultado"] == "ok", y["resultado"] == "ok") for x, y in comunes
             if not (x["cortada"] or y["cortada"])]
    d = [int(x) - int(y) for x, y in pares]
    n = len(d)
    m = media(d) if n else float("nan")
    if n > 1:
        var = sum((x - m) ** 2 for x in d) / (n - 1)
        medio = 1.96 * math.sqrt(var / n)
    else:
        medio = float("nan")
    return {"n": n, "fuera": fuera, "gana": d.count(1), "pierde": d.count(-1),
            "empata": d.count(0), "dif": m, "ic": (m - medio, m + medio)}


def fila_nivel(nivel: str, r: dict, valido: bool, motivo: str = "") -> str:
    return (f"nivel {nivel:<6} {'ok ' if valido else 'MAL'} acierto "
            f"{r['ok']}/{r['evaluadas']} ({r['acierto']:.3f}), cortadas {r['cortadas']}"
            f" | pens media {r['pens_media']:.0f} mediana {r['pens_mediana']:.0f} p90 "
            f"{r['pens_p90']:.0f} | resp {r['resp_media']:.0f} | total "
            f"{r['total_media']:.0f} | {r['seg_tarea']:.1f} s/tarea | "
            f"{r['tok_s']:.1f} tok/s | vueltas {r['vueltas_media']:.1f} "
            f"({r['con_vueltas']} con alguna)" + (f" | {motivo}" if motivo else ""))


def fila_apareado(a: str, b: str, c: dict) -> str:
    return (f"apareado {a}-{b}: gana {c['gana']} pierde {c['pierde']} empata "
            f"{c['empata']} de {c['n']} (fuera por cortadas {c['fuera']}); acierto "
            f"{a} - {b} = {c['dif']:+.3f} [{c['ic'][0]:+.3f}, {c['ic'][1]:+.3f}]")


# ---------------------------------------------------------------- medir

def medir_tarea(s, tk, tarea: dict, nivel: str, ids: list[int], cierre: int,
                max_tokens: int, seg_tarea: float, datos, adjuntos: pathlib.Path
                ) -> dict:
    """Una tarea en un nivel: generar (de a una, con el muestreo de ``s``), separar,
    corregir; una cortada se clasifica (pensar_cortadas.clase)."""
    t0 = time.perf_counter()
    r = s.generar(f"{nivel} {tarea['id']}", ids, max_tokens, t0 + seg_tarea)
    seg = time.perf_counter() - t0
    gen = r["ids"]
    pens, resp, cerro = separar(gen, cierre, nivel)
    texto_pens, texto_resp = tk.decode(pens), tk.decode(resp)
    cortada = len(gen) >= max_tokens or r["cortado"]
    if cortada or not cerro:
        resultado, detalle, seg_prueba = "cortada", "sin terminar", 0.0
        if not cortada:
            resultado, detalle = "fallo", "termino sin cerrar el pensamiento"
    else:
        resultado, detalle, seg_prueba = corregir(tarea, texto_resp, datos)
    nombre = tarea["id"].replace("/", "_") + ".txt"
    (adjuntos / nivel).mkdir(parents=True, exist_ok=True)
    (adjuntos / nivel / nombre).write_text(
        f"# {tarea['id']} nivel {nivel}: {resultado} ({detalle})\n"
        f"# pensamiento {len(pens)} tokens, respuesta {len(resp)} tokens\n\n"
        f"=== pensamiento\n{texto_pens}\n\n=== respuesta\n{texto_resp}\n")
    return {
        "id": tarea["id"], "grupo": tarea["grupo"], "nivel": nivel,
        "resultado": resultado, "detalle": detalle, "cortada": cortada,
        "prompt": len(ids), "generados": len(gen), "pens": len(pens),
        "resp": len(resp), "seg": seg, "seg_prueba": seg_prueba, "tg": r["tg"],
        "vueltas": vueltas(texto_pens),
        "corte": pensar_cortadas.clase(texto_pens, texto_resp) if cortada else "",
        "forma": pensar_forma.analizar(tarea, texto_pens, texto_resp,
                                       tk if CRUCE_SERVIDOR else None),
    }


def medir_nivel(s, tk, tareas: list[dict], prompts: dict, nivel: str, cierre: int,
                max_tokens: int, seg_tarea: float, datos, salida: pathlib.Path,
                panel) -> list[dict]:
    filas = []
    with (salida / "resultados.jsonl").open("a") as f:
        for i, t in enumerate(tareas):
            panel.prueba = f"{nivel}: tarea {i + 1}/{len(tareas)} {t['id']}"
            fila = medir_tarea(s, tk, t, nivel, prompts[nivel, t["id"]], cierre,
                               max_tokens, seg_tarea, datos, salida / "adjuntos")
            f.write(json.dumps(fila) + "\n")
            f.flush()
            filas.append(fila)
    return filas


def anotar_nivel(panel, nivel: str, filas: list[dict]) -> bool:
    r = resumen(filas)
    vacias = [f["id"] for f in filas if f["generados"] == 0]
    valido = not vacias and r["evaluadas"] > 0
    motivo = f"sin tokens en {vacias[:3]}" if vacias else ""
    if nivel == "high":
        motivo = (motivo + "; " if motivo else "") + "high = sin reasoning_effort"
    panel.anotar(fila_nivel(nivel, r, valido, motivo))
    for g in sorted({f["grupo"] for f in filas}):
        rg = resumen([f for f in filas if f["grupo"] == g])
        panel.anotar(f"  {nivel}/{g:<8} acierto {rg['ok']}/{rg['evaluadas']} "
                     f"cortadas {rg['cortadas']} | pens mediana "
                     f"{rg['pens_mediana']:.0f} media {rg['pens_media']:.0f} | "
                     f"{rg['seg_tarea']:.1f} s/tarea")
    for fila in pensar_cortadas.filas([f for f in filas if f["cortada"]]):
        panel.anotar(fila)
    for fila in pensar_forma.filas(nivel, filas):
        panel.anotar(fila)
    return valido


def escribir_tsv(ruta: pathlib.Path, base: dict, nivel: str, r: dict) -> None:
    """Agrega una fila; si el archivo tiene otras columnas (de una version anterior),
    lo reescribe con las de ahora y deja vacias las que no tenia."""
    if ruta.exists():
        lineas = ruta.read_text().splitlines()
        if lineas and lineas[0].split("\t") != list(COLUMNAS_TSV):
            viejas = lineas[0].split("\t")
            filas = [dict(zip(viejas, x.split("\t"), strict=False))
                     for x in lineas[1:] if x]
            ruta.write_text("\t".join(COLUMNAS_TSV) + "\n" + "".join(
                "\t".join(f.get(c, "") for c in COLUMNAS_TSV) + "\n" for f in filas))
    nueva = not ruta.exists()
    with ruta.open("a") as f:
        if nueva:
            f.write("\t".join(COLUMNAS_TSV) + "\n")
        valores = {**base, **r, "nivel": nivel}
        f.write("\t".join(
            f"{valores.get(c, ''):.4f}" if isinstance(valores.get(c), float)
            else str(valores.get(c, "")) for c in COLUMNAS_TSV) + "\n")


# ---------------------------------------------------------------- preparar

def bajar_bfcl(fuentes: pathlib.Path, panel) -> dict[str, str]:
    """Baja los 6 archivos de BFCL una vez (commit fijo); devuelve sha256 por
    archivo. Si ya estan, no baja y compara contra el manifiesto de la carpeta."""
    import hashlib

    dir_bfcl = fuentes / "bfcl"
    manifiesto = dir_bfcl / "sha256.json"
    previo = json.loads(manifiesto.read_text()) if manifiesto.exists() else {}
    shas = {}
    for rel, url in T.urls_bfcl().items():
        destino = dir_bfcl / rel
        if not destino.exists():
            destino.parent.mkdir(parents=True, exist_ok=True)
            panel.prueba = f"bajando {url}"
            with urllib.request.urlopen(url, timeout=60) as r:
                datos = r.read()
            tmp = destino.with_suffix(".tmp")
            tmp.write_bytes(datos)
            os.replace(tmp, destino)
        shas[rel] = hashlib.sha256(destino.read_bytes()).hexdigest()
        if rel in previo and previo[rel] != shas[rel]:
            raise SystemExit(f"BFCL {rel}: sha256 distinto del bajado antes")
    panel.prueba = "-"
    manifiesto.write_text(json.dumps(shas, indent=1) + "\n")
    tam = sum((dir_bfcl / r).stat().st_size for r in shas)
    panel.anotar(f"bfcl         ok  {len(shas)} archivos, {tam / 1e6:.2f} MB, commit "
                 f"{T.BFCL_COMMIT[:10]} en {dir_bfcl}")
    return shas


def comprobar(panel, grupo: str, tareas: list[dict], datos) -> list[dict]:
    """Cada tarea con su respuesta buena tiene que dar ok; con una vacia, no."""
    malas = []
    for i, t in enumerate(tareas):
        panel.prueba = f"{grupo}: comprobando {i + 1}/{len(tareas)} {t['id']}"
        if t.get("ejemplo") is None:
            continue
        r, detalle, _ = corregir(t, t["ejemplo"], datos)
        vacia, _, _ = corregir(t, "", datos)
        ninguna = t["verif"].get("modo") == "ninguna"
        if r != "ok" or (vacia == "ok" and not ninguna):
            malas.append(f"{t['id']}: buena {r} ({detalle[:60]}), vacia {vacia}")
    con_ejemplo = sum(t.get("ejemplo") is not None for t in tareas)
    panel.anotar(f"{grupo:<12} {'ok ' if not malas else 'MAL'} {len(tareas)} tareas; "
                 f"la respuesta buena pasa en {con_ejemplo - len(malas)} de "
                 f"{con_ejemplo}" + (f": {malas[:2]}" if malas else ""))
    if malas:
        raise SystemExit(f"{grupo}: {len(malas)} tareas no se corrigen bien")
    return tareas


def preparar(a, datos: pathlib.Path, panel) -> None:
    salida = carpeta(datos)
    fuentes = salida / "fuentes"
    panel.etapa("caja", 120)
    ok, detalle = pensar_caja.sondear(datos)
    panel.anotar(f"caja         {'ok ' if ok else 'MAL'} {detalle}")
    if not ok:
        raise SystemExit("la caja no aisla")
    panel.etapa("fuentes", 300)
    problemas = T.leer_humaneval()
    if len(problemas) != 164:
        raise SystemExit(f"HumanEval+ con {len(problemas)} problemas, no 164")
    panel.anotar(f"humaneval+   ok  {len(problemas)} problemas de {T.HUMANEVAL}")
    lcb = T.leer_lcb()
    panel.anotar(f"lcb          ok  {len(lcb)} problemas (test6.jsonl)")
    shas = bajar_bfcl(fuentes, panel)

    panel.etapa("funcion", 600)
    funciones, candidatos = T.elegir_humaneval(problemas)
    tareas = comprobar(panel, "funcion", [T.de_funcion(p) for p in funciones], datos)

    panel.etapa("arreglo", 1200)
    arreglos = []
    for p in candidatos:
        if len(arreglos) == T.CUANTAS["arreglo"]:
            break
        base = T.de_funcion(p)
        for bug, codigo in T.mutantes(p["canonical_solution"]):
            con_bug = f"```python\n{p['prompt']}{codigo}```"
            r, _, _ = corregir(base, con_bug, datos)
            if r in ("fallo", "tiempo"):
                arreglos.append(T.de_arreglo(p, bug, codigo))
                break
    if len(arreglos) != T.CUANTAS["arreglo"]:
        raise SystemExit(f"solo {len(arreglos)} arreglos con un bug que rompe")
    tareas += comprobar(panel, "arreglo", arreglos, datos)
    panel.anotar(f"arreglo      ok  bugs: {sorted({t['bug'] for t in arreglos})}")

    panel.etapa("lcb", 600)
    de_lcb, salteadas = [], []
    for p in T.elegir_lcb(lcb):
        if len(de_lcb) == T.CUANTAS["lcb"]:
            break
        privadas = []
        crudo = T.privadas_crudas(p)
        if crudo:
            c = pensar_caja.correr({"privadas.txt": crudo,
                                    "des.py": T.DESEMPAQUETAR_LCB}, "des.py", 120,
                                   datos, leer=("privadas.json",))
            if c.resultado != "ok" or "privadas.json" not in c.archivos:
                raise SystemExit(f"lcb {p['question_id']}: no se desempaqueta: "
                                 f"{c.salida[-200:]}")
            privadas = json.loads(c.archivos["privadas.json"])
        casos = T.casos_lcb(p, privadas)
        if len(casos) < T.MIN_CASOS_LCB:
            salteadas.append(f"{p['question_id']} ({len(casos)} casos)")
            continue
        de_lcb.append(T.de_lcb(p, casos))
    # Sin solucion de referencia: al menos un programa vacio tiene que fallar.
    vacias = [t["id"] for t in de_lcb
              if corregir(t, "```python\n```", datos)[0] == "ok"]
    casos = [len(t["verif"]["casos"]) for t in de_lcb]
    bien = not vacias and len(de_lcb) == T.CUANTAS["lcb"]
    panel.anotar(f"lcb          {'ok ' if bien else 'MAL'} {len(de_lcb)} tareas, casos "
                 f"{casos}, fechas {de_lcb[-1]['fecha'][:10] if de_lcb else '-'} a "
                 f"{de_lcb[0]['fecha'][:10] if de_lcb else '-'}; salteadas por menos "
                 f"de {T.MIN_CASOS_LCB} casos: {salteadas or 'ninguna'}; un programa "
                 f"vacio falla en {len(de_lcb) - len(vacias)} de {len(de_lcb)}"
                 + (f" (pasa en {vacias})" if vacias else ""))
    panel.anotar("lcb          AVISO sin solucion de referencia: la respuesta buena no "
                 "se comprueba (solo que un programa vacio falla)")
    if not bien:
        raise SystemExit(f"lcb: {vacias or len(de_lcb)}")
    tareas += de_lcb

    panel.etapa("agente", 300)
    tareas += comprobar(panel, "agente", T.de_agente("agente", T.AGENTE, T.SISTEMA),
                        datos)
    tareas += comprobar(panel, "espanol",
                        T.de_agente("espanol", T.ESPANOL, T.SISTEMA_ES), datos)
    tareas += comprobar(panel, "bfcl", T.elegir_bfcl(fuentes / "bfcl"), datos)

    conteo = T.conteo(tareas)
    if conteo != T.CUANTAS:
        raise SystemExit(f"conteo {conteo} distinto de {T.CUANTAS}")
    ruta = salida / "tareas.jsonl"
    huella = T.escribir(tareas, ruta)
    (salida / "tareas.json").write_text(json.dumps(
        {"huella": huella, "conteo": conteo, "semilla": T.SEMILLA,
         "bfcl_commit": T.BFCL_COMMIT, "bfcl_sha256": shas,
         "fecha": time.strftime("%F %T")}, indent=1) + "\n")
    panel.anotar(f"tareas       ok  {len(tareas)} {conteo} huella {huella} en {ruta}")


# ---------------------------------------------------------------- main

def leer_tareas(salida: pathlib.Path, panel) -> tuple[list[dict], str]:
    ruta, manif = salida / "tareas.jsonl", salida / "tareas.json"
    if not ruta.exists() or not manif.exists():
        raise SystemExit(f"falta {ruta}: correr antes pensar_q4.py preparar --fondo")
    m = json.loads(manif.read_text())
    tareas = T.leer(ruta)
    huella, conteo = T.huella(ruta), T.conteo(tareas)
    ok = huella == m["huella"] and conteo == T.CUANTAS
    panel.anotar(f"tareas       {'ok ' if ok else 'MAL'} {len(tareas)} {conteo} huella "
                 f"{huella} (manifiesto {m['huella']})")
    if not ok:
        raise SystemExit("el conjunto de tareas no es el del manifiesto")
    return tareas, huella


def medir(a, datos: pathlib.Path, panel, config: str, codigo: dict) -> None:
    import llaves_q4
    from pruebas_q4 import Servidor, levantar, ultimo_error
    from transformers import AutoTokenizer

    salida = carpeta(datos)
    tareas, huella = leer_tareas(salida, panel)
    niveles = a.niveles.split(",")
    if not niveles or any(n not in NIVELES for n in niveles):
        raise SystemExit(f"--niveles {a.niveles}: de {NIVELES}")
    panel.etapa("caja", 120)
    ok, detalle = pensar_caja.sondear(datos)
    panel.anotar(f"caja         {'ok ' if ok else 'MAL'} {detalle}")
    if not ok:
        raise SystemExit("la caja no aisla")
    panel.etapa("prompts", 300)
    tk = AutoTokenizer.from_pretrained(datos / "q4-tok-oficial", trust_remote_code=True)
    apertura, cierre = marcas(tk)
    por_nivel = ramas(tk, niveles)
    fila_ramas = "; ".join(
        f"{n} -> {r}" if r else f"{n} -> rechazado ({e[:70]})"
        for n, (r, e) in por_nivel.items())
    rechazados = [n for n, (r, _) in por_nivel.items() if r is None]
    if rechazados:
        panel.anotar(f"prompts      MAL ramas de la plantilla: {fila_ramas}")
        raise SystemExit(f"niveles que la plantilla no admite: {rechazados}")
    prompts, malos = {}, []
    for n in niveles:
        for t in tareas:
            ids = prompt(tk, t["mensajes"], t["herramientas"], n)
            motivo = revisar_prompt(tk, t["mensajes"], t["herramientas"], n, ids,
                                    apertura, cierre)
            if motivo:
                malos.append(f"{t['id']}: {motivo}")
            prompts[n, t["id"]] = ids
    largos = [len(v) for v in prompts.values()]
    dobles = iguales(prompts, niveles, [t["id"] for t in tareas])
    bien = not malos and not dobles
    panel.anotar(f"prompts      {'ok ' if bien else 'MAL'} ramas de la plantilla: "
                 f"{fila_ramas} (sin reasoning_effort: high); mismo prompt en todas "
                 f"las tareas: {dobles or 'ningun par'}; {len(prompts)} prompts de "
                 f"{min(largos)} a {max(largos)} tokens; </think> = {cierre}"
                 + (f": {malos[:2]}" if malos else ""))
    if malos:
        raise SystemExit("prompts que no son los del nivel")
    if dobles:
        raise SystemExit(f"niveles con el mismo prompt (se mide dos veces): {dobles}")

    modelo = llaves_q4.modelo_pedido(a, datos) or datos / MODELO_SERVIR
    generacion = config_generacion(modelo) if a.muestreo == "modelo" else None
    params = {n: muestreo(a.muestreo, n, a.semilla, generacion,
                          a.repetition_penalty, a.presence_penalty) for n in niveles}
    previos = sum(any(m.get("role") == "assistant" for m in t["mensajes"])
                  for t in tareas)
    panel.anotar(fila_muestreo(a.muestreo, params, previos)
                 + (f" | de {modelo / 'generation_config.json'}" if generacion
                    else ""))

    class ServidorMuestreo(Servidor):
        extra: dict = {}

        def _post(self, ruta, cuerpo, timeout, stream=False):
            return super()._post(ruta, cuerpo_con(ruta, cuerpo, self.extra), timeout,
                                 stream)

    trabajo = salida / para_archivo(config)
    shutil.rmtree(trabajo, ignore_errors=True)
    trabajo.mkdir(parents=True)
    s = ServidorMuestreo(a.url, panel)
    if s.arriba():
        raise SystemExit(f"ya hay un servidor en {a.url}: bajarlo antes")
    llaves_q4.revisar_ram(panel)
    registro = salida / f"servidor_{para_archivo(config)}.log"
    proc = None
    try:
        extra = (pensar_chat.argumentos_servidor(a.parser)
                 if a.via == "chat" else ())
        proc = levantar(a.modo, registro, s, a.carga, extra)
        import pruebas_q4

        llaves_q4.revisar(a, vars(pruebas_q4), registro, panel, datos)
        if a.via == "chat":
            medir_chat(a, s, tareas, niveles, params, trabajo, panel, extra)
            return
        por_nivel = {}
        base = {"fecha": time.strftime("%F %T"), "config": config,
                "commit": codigo.get("commit", ""), "huella": huella}
        validos = True
        for n in niveles:
            panel.etapa(f"nivel {n}", a.seg_tarea * len(tareas))
            s.extra = params[n]
            filas = medir_nivel(s, tk, tareas, prompts, n, cierre, a.max_tokens,
                                a.seg_tarea, datos, trabajo, panel)
            por_nivel[n] = filas
            validos = anotar_nivel(panel, n, filas) and validos
            escribir_tsv(salida / "pensar.tsv",
                         {**base, **{k: "" for k in FICHA["off"]}, **params[n],
                          "muestreo": a.muestreo,
                          "preserve_thinking": PRESERVE_THINKING},
                         n, resumen(filas))
        for i, x in enumerate(niveles):
            for y in niveles[i + 1:]:
                panel.anotar(fila_apareado(x, y, apareado(por_nivel[x], por_nivel[y])))
        panel.anotar(f"resultados   {trabajo / 'resultados.jsonl'}; respuestas en "
                     f"{trabajo / 'adjuntos'}; resumen en {salida / 'pensar.tsv'}")
        if not validos:
            raise SystemExit("algun nivel MAL")
    except BaseException as e:
        motivo = (str(e).strip().splitlines() or [type(e).__name__])[0]
        panel.anotar(f"fallo        MAL {motivo[:120]} | servidor: "
                     f"{ultimo_error(registro)}")
        raise
    finally:
        if proc is not None:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)


def medir_chat(a, s, tareas: list[dict], niveles: list[str], params: dict,
               trabajo: pathlib.Path, panel, extra: tuple[str, ...]) -> None:
    """``--via chat``: las tareas con herramientas por /v1/chat/completions, sin
    stream y con stream, juzgando lo que devuelve el servidor (pensar_chat)."""
    con = [t for t in tareas if t["herramientas"]]
    panel.anotar(f"via chat     ok  {len(con)} tareas con herramientas "
                 f"{T.conteo(con)}; servidor con {' '.join(extra)}")
    malos = False
    with (trabajo / "resultados_chat.jsonl").open("a") as f:
        for n in niveles:
            s.extra = {}
            por_modo = {}
            for stream in (False, True):
                modo = "stream" if stream else "chat"
                panel.etapa(f"{modo} {n}", a.seg_tarea * len(con))
                rs = []
                for i, t in enumerate(con):
                    panel.prueba = f"{modo} {n}: {i + 1}/{len(con)} {t['id']}"
                    r = pensar_chat.tarea_chat(s, t, n, params[n], a.max_tokens,
                                               a.seg_tarea, stream,
                                               trabajo / "adjuntos")
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    rs.append(r)
                por_modo[modo] = rs
                for fila in pensar_chat.filas(n, modo, rs):
                    panel.anotar(fila)
                malos = malos or any(r["rotas"] for r in rs)
            distintas = pensar_chat.iguales(por_modo["chat"], por_modo["stream"])
            panel.anotar(f"chat = stream {n:<6} {'ok ' if not distintas else 'MAL'} "
                         f"llamadas distintas en {len(distintas)} de {len(con)}"
                         + (f": {distintas[:6]}" if distintas else ""))
    panel.anotar(f"resultados   {trabajo / 'resultados_chat.jsonl'}; respuestas en "
                 f"{trabajo / 'adjuntos'}/chat y /stream")
    if malos:
        raise SystemExit("llamadas rotas para el cliente por chat")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    p = sub.add_parser("preparar", help="arma y comprueba las tareas (CPU)")
    p.add_argument("--fondo", action="store_true")
    m = sub.add_parser("medir", help="mide por nivel en el servidor (placa)")
    m.add_argument("modo", help="base o dflash, como pruebas_q4.py")
    m.add_argument("--niveles", default=POR_DEFECTO, help=f"de {NIVELES}, con coma")
    m.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    m.add_argument("--seg-tarea", type=float, default=SEG_TAREA,
                   help="tope por tarea (s); se corta y cuenta como cortada")
    m.add_argument("--url", default="http://localhost:8010")
    m.add_argument("--carga", type=float, default=420, help="tope para levantar (s)")
    m.add_argument("--muestreo", choices=MUESTREOS, default="greedy",
                   help="greedy (temperatura 0), modelo (temperature/top_k/top_p del "
                   "generation_config.json del servido) o ficha (la de Qwen, distinta "
                   "con y sin pensamiento) u opencode (perfil de codigo del cliente: "
                   "0.35/0.95/20/min_p 0.08/rep 1.05; con --niveles high y "
                   "--max-tokens 32768 para copiarlo)")
    m.add_argument("--via", choices=("completions", "chat"), default="completions",
                   help="chat: solo las tareas con herramientas, por "
                   "/v1/chat/completions con tools, sin stream y con stream")
    m.add_argument("--parser", choices=pensar_chat.PARSERS, default="qwen4",
                   help="--tool-call-parser del servidor con --via chat")
    m.add_argument("--semilla", type=int, default=SEMILLA,
                   help="seed de cada pedido (repetible)")
    m.add_argument("--repetition-penalty", type=float)
    m.add_argument("--presence-penalty", type=float)
    m.add_argument("--fondo", action="store_true")
    import llaves_q4

    llaves_q4.agregar(m)
    a = ap.parse_args()
    datos = candado_gpu.datos()
    salida = carpeta(datos)
    if a.que == "preparar":
        registro = salida / "avance_preparar.log"
        al_fondo(registro)
        panel = Panel("pensar-preparar", registro)
        try:
            preparar(a, datos, panel)
        finally:
            panel.cerrar()
        return
    if a.modo not in ("base", "dflash"):
        raise SystemExit("medir: el modo es base o dflash")
    llaves_q4.aplicar_candidata(a, datos)
    config = llaves_q4.configuracion(a) + f"+{a.niveles.replace(',', '_')}"
    if a.muestreo != "greedy" or a.repetition_penalty or a.presence_penalty:
        config += (f"+{a.muestreo}"
                   + (f"_rp{a.repetition_penalty}" if a.repetition_penalty else "")
                   + (f"_pp{a.presence_penalty}" if a.presence_penalty else ""))
    if a.via == "chat":
        config += f"+chat_{a.parser}"
    registro = salida / f"avance_{para_archivo(config)}.log"
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    al_fondo(registro)
    panel = Panel(f"pensar-{config}", registro)
    try:
        codigo = llaves_q4.revisar_codigo(panel, a.exigir_limpio) or {}
        llaves_q4.revisar_vllm(panel)
        espera = candado_gpu.espera_de_cola()
        if candado_gpu.tomar_en_panel(panel, f"pensar_q4 {config}", espera):
            codigo = llaves_q4.revisar_codigo(panel, a.exigir_limpio) or {}
        candado_gpu.revisar_placas(panel, espera=min(espera, 120))
        llaves_q4.prender(a, ya_arriba=False, datos=datos)
        medir(a, datos, panel, config, codigo)
    finally:
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
