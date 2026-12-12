"""Reentrena el borrador DFlash2 del Qwen4 contra el modelo rdsm (Qwen4 + LoRA rdsm,
``datos/q4-rdsm-w4r368-ple4``), de punta a punta y sin vigilancia, con la receta de
datos del borrador del 27B (pedidos de agente de SWE-rebench con herramientas,
regenerados por el modelo servido con el perfil coder; los repos del banco de
evaluacion fuera del de entrenamiento).

    dflash2_rdsm_q4.py --fondo            la corrida (~24 h de tope; reanudable)
    dflash2_rdsm_q4.py --seco --fondo     el andamiaje, en segundos (sin placa)

Etapas, en orden; cada una deja su fila ``ok``/``MAL`` y una marca en
``SALIDA/marcas/ETAPA.json``; al relanzar se saltean las marcadas (``pendientes``):

1. ``entradas``: el modelo rdsm servible (checkpoint, cabeza int8rg), exp2 con el tap
   ``attn_in_next``, el tokenizer, el parquet de SWE-rebench, ``armar_banco_codigo.py``
   (copia de la herramienta del 27B) y pyarrow, las sesiones de opencode del rdsm, el
   disco, y la placa y el candado (mirados, sin tomarlos).
2. ``preparar``: ``armar_banco_codigo.py`` arma el banco de evaluacion (``--n-eval``,
   semilla 1234 como el ``codigo40`` del 27B) y el de entrenamiento (``--n-entreno``,
   ``EXCLUIR`` = el de evaluacion: ningun repo en comun, comprobado).
3. ``planear``: ``captura_dflash2_q4.py planear`` con las fuentes ``swe`` (los dos
   bancos; el de evaluacion apartado; perfil coder), ``opencode`` (solo las corridas
   del rdsm) y ``textos`` (una repeticion: poca proporcion, para no perder la prosa).
4. ``capturar``: ``captura_dflash2_q4.py capturar --llaves-candidata --modelo rdsm``
   (levanta el servidor y lo baja en su ``finally``; muestreo real de opencode,
   DECISIONES 67; objetivos: top-16 crudo, la opcion b del TODO no esta hecha).
   Corta por ``--tope-gb``/``--min-libre``; el plan va mezclado, el corte deja las
   proporciones.
5. ``entrenar``: ``lanzar_q4.py herramienta entrenar_dflash2`` desde exp2 con la receta
   del 27B (LoRA 64, lr 1e-4, 1 epoca, 0,9 TV + 0,1 CE, AUF), embedding y cabeza del
   rdsm; ``--retomar`` si quedo un punto de control.
6. ``medir_exp2`` y ``medir_nuevo``: ``pruebas_q4.py dflash`` en ingles contra el rdsm
   con cada borrador, el mismo muestreo (greedy y ``--muestreo opencode``) y el mismo
   K 5 (el del engine; Q4_NUM_SPEC_TOKENS), con los pedidos de agente apartados del plan.
7. ``resumen``: tokens por paso de cada borrador, por tipo de texto, y la ruta del
   nuevo. No reemplaza ningun borrador (ni el del repo HF ni el del engine).

Salida: ``datos/t/q4-dflash2-rdsm/`` (el borrador nuevo en ``q4-dflash2-v2-rdsm/``).

``--seco`` (``datos/t/q4-dflash2-rdsm-seco/``, borrada al empezar): sin placa, sin
servidor, sin modelo; arma bancos de 2 tareas y el plan, construye los comandos exactos
de captura, entrenamiento y medicion (con las rutas de seco) y los pasa por los parsers
y validaciones de cada herramienta, muestra cada comando en su fila, y prueba la logica
de reanudar con marcas falsas. No corta en el primer ``MAL``: al final da la lista.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import signal
import sys
import time

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import candado_gpu  # noqa: E402
from panel_q4 import Panel, al_fondo, correr_paso, mmss  # noqa: E402

MODELO = "q4-rdsm-w4r368-ple4"
EXP2 = "t/q4-dflash2-v2-exp2"
PARQUET = ("hf-cache/datasets--nebius--SWE-rebench-openhands-trajectories/snapshots/"
           "35455389ab51bf5e2306bfd436ef72d0f98bf882/trajectories.parquet")
CORRIDAS_RDSM = "*q4-rdsm-*"
ESFUERZO_SWE = "high"   # dueño 12-12: el «med» de su opencode cae en high
K_BORRADOR = "5"        # dueño 12-12: el K que sirve el engine
TAP = "attn_in_next"
SEMILLA_EVAL, SEMILLA_ENTRENO = "1234", "4321"
MIN_CHARS, MAX_CHARS = "12000", "140000"   # los de armar_banco_codigo.py
RESP_ESTIMADA = "agente=1200,pensar=1000,textos=3700"
H = 3600
# (etapa, tope en s, etapas de las que depende)
ETAPAS = (
    ("entradas", 300, ()),
    ("preparar", 2 * H, ("entradas",)),
    ("planear", 1 * H, ("preparar",)),
    ("capturar", 14 * H, ("planear",)),
    ("entrenar", 6 * H, ("capturar",)),
    ("medir_exp2", 1.5 * H, ("planear",)),
    ("medir_nuevo", 1.5 * H, ("entrenar",)),
    ("resumen", 60, ("medir_exp2", "medir_nuevo")),
)
NOMBRES = tuple(e[0] for e in ETAPAS)
SIEMPRE = ("entradas", "resumen")
TOPE_TOTAL, TOPE_SECO = 24 * H, 300
SECO_BANCO = 2
MAL_HIJO = r"(?:» |^fila )(?P<fila>.*\bMAL\b.*)"
FILAS_PLAN = r"^fila (?P<fila>.*)"
FILAS_MEDIR = (r"» (?P<fila>(?:opencode\s|agente\s+promedio|textos\s).*"
               r"|.*\bMAL\b.*)")
TIPOS = ("prosa", "codigo", "funcion", "10k", "agente")


class Corrida:
    def __init__(self, a: argparse.Namespace, datos: pathlib.Path,
                 salida: pathlib.Path | None = None) -> None:
        self.a, self.datos, self.seco = a, datos, a.seco
        self.salida = salida or datos / "t" / ("q4-dflash2-rdsm-seco" if a.seco
                                               else "q4-dflash2-rdsm")
        self.modelo = datos / MODELO
        self.cabeza = self.modelo / "cabeza"
        self.exp2 = datos / EXP2
        self.parquet = datos / PARQUET
        self.banco = self.salida / "banco"
        self.eval_ = self.banco / "eval.jsonl"
        self.entreno = self.banco / "entreno.jsonl"
        self.captura = self.salida / "captura"
        self.plan = self.captura / "plan.jsonl"
        self.nuevo = self.salida / "q4-dflash2-v2-rdsm"
        self.marcas = self.salida / "marcas"
        self.panel: Panel | None = None
        self.py = sys.executable

    def marca(self, etapa: str) -> pathlib.Path:
        return self.marcas / f"{etapa}.json"

    def hecha(self, etapa: str) -> dict | None:
        m = self.marca(etapa)
        return json.loads(m.read_text()) if m.is_file() else None

    def marcar(self, etapa: str, datos: dict) -> None:
        self.marcas.mkdir(parents=True, exist_ok=True)
        tmp = self.marca(etapa).with_suffix(".tmp")
        tmp.write_text(json.dumps({"etapa": etapa, "fecha": time.strftime("%F %T"),
                                   **datos}, indent=1, ensure_ascii=False))
        os.replace(tmp, self.marca(etapa))

    def anotar(self, texto: str) -> None:
        self.panel.anotar(texto)

    def paso(self, fase: str, cmd: list[str], tope: float, env: dict | None = None,
             filas: str = MAL_HIJO) -> pathlib.Path:
        log = self.salida / "registros" / f"{fase.replace(' ', '_')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        self.anotar(f"comando      {fase}: {mostrar(cmd)}")
        correr_paso(self.panel, fase, cmd, log, tope, env=env, filas=filas)
        return log


def mostrar(cmd: list[str]) -> str:
    return " ".join(pathlib.Path(x).name if x.startswith(str(AQUI)) else x
                    for x in cmd[1:])


def pendientes(c: Corrida) -> list[str]:
    """Las etapas que corren al (re)lanzar: las sin marca; ``entradas`` (disco y
    placa de nuevo) y ``resumen``, siempre."""
    return [n for n in NOMBRES if n in SIEMPRE or c.hecha(n) is None]


# ----------------------------------------------------------------- etapas


def libre_gb(ruta: pathlib.Path) -> float:
    return shutil.disk_usage(ruta).free / 1e9


def leer_jsonl(ruta: pathlib.Path) -> list[dict]:
    with open(ruta) as f:
        return [json.loads(x) for x in f if x.strip()]


def faltan_modelo(modelo: pathlib.Path) -> list[str]:
    return [r for r in ("config.json", "model.safetensors.index.json",
                        "tokenizer_config.json", "cabeza/lm_head_int8rg.safetensors",
                        "cabeza/lm_head_int8rg.json", "cabeza/hess_lm_head.pt.json")
            if not (modelo / r).exists()]


def tap_de(borrador: pathlib.Path) -> str | None:
    cfg = json.loads((borrador / "config.json").read_text())
    return (cfg.get("dflash_config") or {}).get("tap_hc")


def disco_necesario(a: argparse.Namespace) -> float:
    """GB libres al empezar: lo que puede escribir la captura (``--tope-gb``), lo que
    deja libre (``--min-libre``) y ~2 GB del borrador nuevo y su punto de control."""
    return a.tope_gb + a.min_libre + 2.0


def entradas(c: Corrida, tope: float) -> tuple[str, dict]:
    import glob

    malos: list[str] = []
    f = faltan_modelo(c.modelo)
    if f:
        malos.append(f"{c.modelo.name}: faltan {f}")
    for r in ("config.json", "model.safetensors"):
        if not (c.exp2 / r).is_file():
            malos.append(f"exp2: falta {r}")
    if not malos and tap_de(c.exp2) != TAP:
        malos.append(f"exp2: tap_hc {tap_de(c.exp2)!r}, se espera {TAP}")
    if not (c.datos / "q4-tok-oficial" / "tokenizer_config.json").is_file():
        malos.append("falta datos/q4-tok-oficial")
    if not c.parquet.is_file():
        malos.append(f"falta el parquet de SWE-rebench {c.parquet}")
    if not (AQUI / "armar_banco_codigo.py").is_file():
        malos.append("falta armar_banco_codigo.py")
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError as e:
        malos.append(f"pyarrow: {e}")
    sesiones = glob.glob(str(c.datos / "t" / "opencode" / CORRIDAS_RDSM / "sesiones"
                             / "*" / "pedidos.jsonl"))
    if not sesiones:
        malos.append(f"sin sesiones de opencode en {CORRIDAS_RDSM}")
    for prohibido in (c.datos / "q4-dflash2", c.exp2):
        if c.nuevo.resolve() == prohibido.resolve():
            malos.append(f"la salida pisaria {prohibido}")
    escrito = sum(p.stat().st_size for p in c.captura.glob("m_*.safetensors")) / 1e9
    libre = libre_gb(c.salida)
    hace_falta = disco_necesario(c.a) - (c.a.tope_gb if c.hecha("capturar")
                                         else min(escrito, c.a.tope_gb))
    if libre < hace_falta:
        malos.append(f"disco: {libre:.0f} GB libres, hacen falta {hace_falta:.0f} "
                     f"(--tope-gb {c.a.tope_gb:g} menos lo ya capturado "
                     f"{escrito:.1f} + --min-libre {c.a.min_libre:g} + 2)")
    # mirados sin tomarlos: quien() prueba el candado con flock LOCK_NB y lo suelta
    dueno = candado_gpu.quien()
    try:
        ocupadas = candado_gpu.placas_ocupadas()
    except Exception as e:
        ocupadas = []
        malos.append(f"NVML: {e}")
    placa = (f"candado {'libre' if dueno is None else 'de ' + dueno}, procesos de "
             f"computo por placa {ocupadas}")
    libre_placa = dueno is None and not any(ocupadas)
    if c.seco and not libre_placa:
        malos.append(f"placa o candado ocupados: {placa}")
    c.anotar(f"placa        {'ok ' if libre_placa else '···'} {placa}"
             + ("" if libre_placa or c.seco else
                "; las etapas de placa hacen cola (Q4_GPU_COLA)"))
    if malos:
        raise SystemExit("; ".join(malos))
    return (f"{c.modelo.name} servible (cabeza int8rg en cabeza/), exp2 con tap {TAP}, "
            f"parquet, armar_banco_codigo.py y pyarrow, {len(sesiones)} sesiones de "
            f"opencode del rdsm; disco {libre:.0f} GB libres (hacen falta "
            f"{hace_falta:.0f})"), {"sesiones": len(sesiones),
                                    "libre_gb": round(libre, 1)}


def preparar(c: Corrida, tope: float) -> tuple[str, dict]:
    c.banco.mkdir(parents=True, exist_ok=True)
    n_eval = SECO_BANCO if c.seco else c.a.n_eval
    n_ent = SECO_BANCO if c.seco else c.a.n_entreno
    armar = str(AQUI / "armar_banco_codigo.py")
    t0 = time.time()
    tmp = c.eval_.with_suffix(".tmp")
    c.paso("banco eval", [c.py, armar, str(c.parquet), str(tmp), str(n_eval),
                          MIN_CHARS, MAX_CHARS, SEMILLA_EVAL], tope / 2)
    os.replace(tmp, c.eval_)
    tmp = c.entreno.with_suffix(".tmp")
    c.paso("banco entreno", [c.py, armar, str(c.parquet), str(tmp), str(n_ent),
                             MIN_CHARS, MAX_CHARS, SEMILLA_ENTRENO],
           max(60.0, tope - (time.time() - t0)),
           env={"EXCLUIR": str(c.eval_), "POR_REPO": str(c.a.por_repo)})
    os.replace(tmp, c.entreno)
    ev, en = leer_jsonl(c.eval_), leer_jsonl(c.entreno)
    malos = []
    for nombre, b, n in (("eval", ev, n_eval), ("entreno", en, n_ent)):
        if len(b) < (n if c.seco else 0.9 * n):
            malos.append(f"{nombre}: {len(b)} pedidos de {n}")
        for x in b:
            if not x.get("messages") or not x.get("tools") or not x.get("repo"):
                malos.append(f"{nombre} {x.get('id')}: sin mensajes, tools o repo")
                break
            if x["messages"][-1]["role"] == "assistant":
                malos.append(f"{nombre} {x['id']}: termina en el asistente")
                break
    r_ev, r_en = {x["repo"] for x in ev}, {x["repo"] for x in en}
    comunes = r_ev & r_en
    if comunes:
        malos.append(f"repos en los dos bancos: {sorted(comunes)[:5]}")
    ids = [x["id"] for x in ev + en]
    if len(set(ids)) != len(ids):
        malos.append("ids repetidos entre bancos")
    if malos:
        raise SystemExit("; ".join(malos))
    return (f"armar_banco_codigo.py (27B): eval {len(ev)} pedidos de {len(r_ev)} repos "
            f"(excluidos del entrenamiento), entreno {len(en)} de {len(r_en)} repos "
            f"(hasta {c.a.por_repo} por repo), 0 repos en comun"), {
        "eval": len(ev), "entreno": len(en), "repos_excluidos": sorted(r_ev)}


def planear(c: Corrida, tope: float) -> tuple[str, dict]:
    cmd = [c.py, str(AQUI / "captura_dflash2_q4.py"), "planear", "--salida",
           str(c.captura), "--fuentes", "swe,opencode,textos", "--swe-entreno",
           str(c.entreno), "--swe-eval", str(c.eval_), "--opencode-corridas",
           CORRIDAS_RDSM, "--esfuerzo-swe", ESFUERZO_SWE, "--rep-textos", "1", "--max-tokens", str(c.a.max_tokens),
           "--resp-estimada", RESP_ESTIMADA, "--min-libre", str(c.a.min_libre)]
    log = c.paso("planear", cmd, tope, env={"CUDA_VISIBLE_DEVICES": ""},
                 filas=FILAS_PLAN)
    malas = [x for x in log.read_text(errors="replace").splitlines()
             if x.startswith("fila ") and " MAL" in x]
    items = leer_jsonl(c.plan)
    por = {"swe": 0, "oc": 0, "tx": 0}
    for x in items:
        k = x["id"].split("-", 1)[0]
        por[k] = por.get(k, 0) + 1
    apart = sum(1 for x in items if x["grupo"] == "agente" and x["apartado"])
    n_bancos = len(leer_jsonl(c.eval_)) + len(leer_jsonl(c.entreno))
    if malas:
        raise SystemExit("planear: " + " | ".join(x[5:] for x in malas)[:300])
    minimo = SECO_BANCO if c.seco else 3
    if not (por["swe"] and por["oc"] and por["tx"]) or apart < minimo:
        raise SystemExit(f"plan: {por}, {apart} de agente apartados (minimo {minimo})")
    if len({x["id"] for x in items}) != len(items):
        raise SystemExit("plan: ids repetidos")
    return (f"plan {len(items)} pedidos: swe {por['swe']} (de {n_bancos} en los "
            f"bancos), opencode rdsm {por['oc']}, textos {por['tx']}; {apart} de "
            f"agente apartados"), {"pedidos": len(items), **por, "apartados": apart}


# ----------------------------------------------------------------- comandos


def cmd_captura(c: Corrida) -> list[str]:
    return [c.py, str(AQUI / "captura_dflash2_q4.py"), "capturar",
            "--llaves-candidata", "--modelo", str(c.modelo), "--salida",
            str(c.captura), "--max-tokens", str(c.a.max_tokens), "--tope-gb",
            str(c.a.tope_gb), "--min-libre", str(c.a.min_libre), "--carga", "600"]


def resto_entrenar(c: Corrida) -> list[str]:
    resto = ["--borrador", str(c.exp2), "--captura", str(c.captura), "--modelo",
             str(c.modelo), "--cabeza", str(c.cabeza), "--salida", str(c.nuevo),
             "--tap", TAP, "--min-libre", "5"]
    if (c.nuevo / "punto.pt").is_file():
        resto.append("--retomar")
    return resto


def cmd_entrenar(c: Corrida, tope: float) -> list[str]:
    return [c.py, str(AQUI / "lanzar_q4.py"), "herramienta", "entrenar_dflash2",
            "--tope", str(int(max(60, tope - 120))), "--", *resto_entrenar(c)]


def cmd_medir(c: Corrida, borrador: pathlib.Path) -> list[str]:
    return [c.py, str(AQUI / "pruebas_q4.py"), "dflash", "--llaves-candidata",
            "--modelo", str(c.modelo), "--borrador", str(borrador), "--plan-agente",
            str(c.plan), "--muestreo", "opencode", "--carga", "600"]


def validar_captura(c: Corrida, cmd: list[str]) -> str:
    """Lo que hace ``captura_dflash2_q4.main`` antes del panel y de la placa."""
    import captura_dflash2_q4 as C
    import llaves_q4

    a = C.parser().parse_args(cmd[2:])
    a.modo = "base"
    if not (a.candidata or a.llaves_candidata):
        raise SystemExit("capturar sin --candidata ni --llaves-candidata")
    llaves_q4.aplicar_candidata(a, c.datos)
    llaves_q4.validar(a, False, c.datos)
    return f"{len(llaves_q4.prendidas(a))} llaves de la candidata en modo base"


def validar_entrenar(c: Corrida, cmd: list[str]) -> str:
    import entrenar_dflash2_q4 as E
    import lanzar_q4

    i = cmd.index("--")
    la = lanzar_q4.parser().parse_args(cmd[2:i])
    h = lanzar_q4.HERRAMIENTAS.get(la.nombre)
    if h is None or not h.placa:
        raise SystemExit(f"lanzar_q4: {la.nombre} no es herramienta de placa")
    a = E.parser().parse_args(cmd[i + 1:])
    E.revisar_salida(pathlib.Path(a.salida), pathlib.Path(a.borrador), c.datos)
    if not (pathlib.Path(a.cabeza) / "lm_head_int8rg.json").is_file():
        raise SystemExit(f"--cabeza {a.cabeza}: sin lm_head_int8rg.json")
    return (f"lanzar_q4 {la.nombre} (placa, tope {mmss(la.tope)}), lr {a.lr}, rango "
            f"{a.rango}, epocas {a.epocas}, auf {a.auf}")


def validar_medir(c: Corrida, cmd: list[str], borrador: pathlib.Path) -> str:
    """``pruebas_q4.revisar_args``: llaves, modelo y borrador (el nuevo no existe en
    seco: se valida el mismo comando con exp2)."""
    import pruebas_q4

    args = list(cmd[2:])
    nota = ""
    if not (borrador / "model.safetensors").exists():
        args[args.index("--borrador") + 1] = str(c.exp2)
        nota = f"; validado con exp2 ({borrador.name} no existe todavia)"
    ap = pruebas_q4.parser()
    a = ap.parse_args(args)
    pruebas_q4.revisar_args(ap, a, c.datos)
    return f"modo {a.modo}, muestreo {a.muestreo}{nota}"


def capturar(c: Corrida, tope: float) -> tuple[str, dict]:
    import dflash2_datos as D

    cmd = cmd_captura(c)
    if c.seco:
        return (f"no se lanza en seco; {validar_captura(c, cmd)}; comando: "
                f"{mostrar(cmd)}"), {}
    c.paso("captura", cmd, tope)
    rutas = D.listar_muestras(c.captura)
    por: dict[str, list[int]] = {}
    for r in rutas:
        m = D.leer_meta(r)
        g = por.setdefault(m["grupo"], [0, 0])
        g[m["apartado"] == "1"] += 1
    apart = sum(v[1] for v in por.values())
    if len(rutas) < c.a.min_muestras or not por.get("agente", [0, 0])[1]:
        raise SystemExit(f"captura: {len(rutas)} muestras (minimo "
                         f"{c.a.min_muestras}), por grupo {por}")
    gb = sum(r.stat().st_size for r in rutas) / 1e9
    return (f"{len(rutas)} muestras ({apart} apartadas), {gb:.1f} GB; por grupo "
            + ", ".join(f"{g} {v[0]}+{v[1]}" for g, v in sorted(por.items()))
            + f"; libre {libre_gb(c.salida):.0f} GB"), {
        "muestras": len(rutas), "apartadas": apart, "gb": round(gb, 2),
        "por_grupo": por}


def entrenar(c: Corrida, tope: float) -> tuple[str, dict]:
    cmd = cmd_entrenar(c, ETAPAS[NOMBRES.index("entrenar")][1] if c.seco else tope)
    if c.seco:
        return (f"no se lanza en seco; {validar_entrenar(c, cmd)}; comando: "
                f"{mostrar(cmd)}"), {}
    c.paso("entrenar", cmd, tope, env={"Q4_LANZAR_FONDO": "1"})
    malos = [r for r in ("model.safetensors", "config.json", "entrenamiento.json")
             if not (c.nuevo / r).is_file()]
    if malos:
        raise SystemExit(f"{c.nuevo}: faltan {malos}")
    if tap_de(c.nuevo) != TAP:
        raise SystemExit(f"{c.nuevo}: tap_hc {tap_de(c.nuevo)!r}")
    e = json.loads((c.nuevo / "entrenamiento.json").read_text())
    tot = e["eval_final"]["total"]
    return (f"{c.nuevo} desde exp2: {e['pasos']} pasos, {e['muestras']} muestras + "
            f"{e['apartadas']} apartadas; AL greedy fuera de linea (apartadas) "
            f"{tot['al_greedy']:.3f}, coder {tot.get('al_coder', 0):.3f}"), {
        "pasos": e["pasos"], "al_greedy": tot["al_greedy"],
        "al_coder": tot.get("al_coder"), "borrador": str(c.nuevo)}


def fila_de_medicion(f: dict, borrador: pathlib.Path) -> tuple[str, dict]:
    tpp = {t: f.get(f"tpp_{t}", "") for t in TIPOS}
    tpp["total"] = f.get("tokens_por_paso", "")
    if not tpp["total"]:
        raise SystemExit("la fila no trae tokens_por_paso")
    return (f"{borrador.name}: tok/paso total {tpp['total']}; "
            + ", ".join(f"{t} {tpp[t] or '-'}" for t in TIPOS)
            + f" (greedy; fila de {f.get('fecha')})"), {
        "borrador": str(borrador), "tpp": tpp, "fecha": f.get("fecha")}


def medir(c: Corrida, borrador: pathlib.Path, tope: float, fase: str
          ) -> tuple[str, dict]:
    import llaves_q4

    cmd = cmd_medir(c, borrador)
    if c.seco:
        return (f"no se lanza en seco; {validar_medir(c, cmd, borrador)}; comando: "
                f"{mostrar(cmd)}"), {}
    tsv = c.datos / "t" / "pruebas.tsv"
    antes = len(llaves_q4.leer_filas(tsv)) if tsv.is_file() else 0
    c.paso(fase, cmd, tope, filas=FILAS_MEDIR)
    filas = llaves_q4.leer_filas(tsv) if tsv.is_file() else []
    if len(filas) != antes + 1:
        raise SystemExit(f"{tsv}: {len(filas) - antes} filas nuevas, se esperaba 1")
    if "borr_" + borrador.name not in filas[-1].get("modo", ""):
        raise SystemExit(f"la fila nueva es de {filas[-1].get('modo', '')[-80:]}")
    return fila_de_medicion(filas[-1], borrador)


def medir_exp2(c: Corrida, tope: float) -> tuple[str, dict]:
    return medir(c, c.exp2, tope, "medir exp2")


def medir_nuevo(c: Corrida, tope: float) -> tuple[str, dict]:
    return medir(c, c.nuevo, tope, "medir nuevo")


def texto_resumen(c: Corrida, ex: dict, nu: dict, en: dict) -> tuple[str, dict]:
    def linea(m: dict) -> str:
        t = m["tpp"]
        return f"total {t['total']} (" + ", ".join(f"{k} {t[k] or '-'}"
                                                   for k in TIPOS) + ")"

    datos = {"exp2": ex["tpp"], "nuevo": nu["tpp"], "borrador_nuevo": str(c.nuevo),
             "al_greedy_fuera_de_linea": en.get("al_greedy")}
    return (f"tok/paso greedy contra {MODELO}: exp2 {linea(ex)}; nuevo {linea(nu)}; "
            f"borrador nuevo en {c.nuevo} (no reemplaza a ninguno: lo decide el "
            f"dueno); las filas con muestreo opencode estan arriba"), datos


def resumen(c: Corrida, tope: float) -> tuple[str, dict]:
    if c.seco:
        return reanudar_en_seco(c)
    ex, nu = c.hecha("medir_exp2"), c.hecha("medir_nuevo")
    if not ex or not nu:
        raise SystemExit(f"faltan mediciones: exp2 {bool(ex)}, nuevo {bool(nu)}")
    texto, datos = texto_resumen(c, ex, nu, c.hecha("entrenar") or {})
    (c.salida / "resumen.json").write_text(json.dumps(datos, indent=1))
    return texto, datos


def reanudar_en_seco(c: Corrida) -> tuple[str, dict]:
    """Con marcas falsas en ``SALIDA/reanudar``: con las tres primeras, relanzar sigue
    desde ``capturar``; con todas, solo ``resumen``, que arma su fila de las marcas
    de medicion (falsas) sin tocar nada mas."""
    falsa = Corrida(c.a, c.datos, c.salida / "reanudar")
    for n in NOMBRES[:3]:
        falsa.marcar(n, {"texto": "marca falsa"})
    p1 = pendientes(falsa)
    if p1 != ["entradas", *NOMBRES[3:]]:
        raise SystemExit(f"con 3 marcas quedan {p1}")
    tpp = {t: "1.0" for t in (*TIPOS, "total")}
    for n in NOMBRES[3:-1]:
        falsa.marcar(n, {"texto": "marca falsa", "tpp": tpp, "al_greedy": 1.0})
    p2 = pendientes(falsa)
    if p2 != list(SIEMPRE):
        raise SystemExit(f"con todas las marcas quedan {p2}")
    texto, _ = texto_resumen(falsa, falsa.hecha("medir_exp2"),
                             falsa.hecha("medir_nuevo"), falsa.hecha("entrenar"))
    return (f"reanudar con marcas falsas: con 3 sigue desde {p1[1]}, con todas solo "
            f"{' y '.join(SIEMPRE)}; fila de resumen armada ({len(texto)} "
            f"caracteres)"), {}


FUNCIONES = {"entradas": entradas, "preparar": preparar, "planear": planear,
             "capturar": capturar, "entrenar": entrenar, "medir_exp2": medir_exp2,
             "medir_nuevo": medir_nuevo, "resumen": resumen}


def motivo(e: BaseException) -> str:
    texto = e.code if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
    return (str(texto).strip().splitlines() or ["?"])[0][:300]


def correr(c: Corrida) -> list[str]:
    """Las etapas pendientes en orden. Corrida: la primera MAL corta. Seco: sigue
    con las que no dependen de una fallada y devuelve las falladas."""
    t0 = time.time()
    total = TOPE_SECO if c.seco else c.a.tope_total
    falladas: list[str] = []
    quedan = list(NOMBRES) if c.seco else pendientes(c)
    for nombre, tope, depende in ETAPAS:
        if nombre not in quedan:
            c.anotar(f"{nombre:<12} ok  ya hecha (marca de "
                     f"{c.hecha(nombre)['fecha']}): saltada")
            continue
        caidas = [d for d in depende if d in falladas]
        if caidas and not (c.seco and nombre == "resumen"):
            c.anotar(f"{nombre:<12} MAL no se prueba: fallo {', '.join(caidas)}")
            falladas.append(nombre)
            continue
        t = min(tope, total - (time.time() - t0))
        if t < 10:
            c.anotar(f"{nombre:<12} MAL sin tiempo: tope total {mmss(total)}")
            falladas.append(nombre)
            if not c.seco:
                raise SystemExit("tope total")
            continue
        c.panel.etapa(nombre, t)
        t1 = time.time()
        try:
            texto, datos = FUNCIONES[nombre](c, t)
        except (SystemExit, Exception) as e:
            if isinstance(e, SystemExit) and e.code in (None, 0):
                raise
            c.anotar(f"{nombre:<12} MAL {motivo(e)}")
            if not c.seco:
                raise SystemExit(f"{nombre}: {motivo(e)}") from None
            falladas.append(nombre)
            continue
        if not c.seco or nombre in ("entradas", "preparar", "planear"):
            c.marcar(nombre, {"texto": texto, **datos})
        c.anotar(f"{nombre:<12} ok  {texto} ({mmss(time.time() - t1)})")
    return falladas


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seco", action="store_true",
                    help="el andamiaje sin placa, en datos/t/q4-dflash2-rdsm-seco "
                    "(borrada al empezar)")
    ap.add_argument("--n-entreno", type=int, default=800)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--por-repo", type=int, default=2,
                    help="trayectorias por repo en el banco de entrenamiento")
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="tope de la respuesta regenerada en la captura")
    ap.add_argument("--tope-gb", type=float, default=110.0,
                    help="lo que puede escribir la captura")
    ap.add_argument("--min-libre", type=float, default=15.0,
                    help="GB que la captura deja libres")
    ap.add_argument("--min-muestras", type=int, default=200,
                    help="minimo de muestras capturadas para entrenar (el 27B: 200)")
    ap.add_argument("--tope-total", type=float, default=TOPE_TOTAL)
    ap.add_argument("--fondo", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = parser().parse_args(argv)
    datos = candado_gpu.datos()
    nombre = "dflash2_rdsm" + ("_seco" if a.seco else "")
    registro = datos / "t" / f"avance_{nombre}.log"
    al_fondo(registro)
    c = Corrida(a, datos)
    if a.seco and c.salida.exists():
        if c.salida.name != "q4-dflash2-rdsm-seco" or c.salida.parent != datos / "t":
            raise SystemExit(f"no se borra {c.salida}")
        shutil.rmtree(c.salida)
    c.salida.mkdir(parents=True, exist_ok=True)
    os.environ["VLLM_Q4_LM_HEAD_INT8_DIR"] = str(c.cabeza)
    os.environ["Q4_NUM_SPEC_TOKENS"] = K_BORRADOR
    if not a.seco:
        os.environ[candado_gpu.COLA] = "1"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("SIGTERM"))
    c.panel = Panel("dflash2 rdsm" + (" seco" if a.seco else ""), registro)
    try:
        c.anotar(f"salida       {c.salida}; modelo {c.modelo}; desde {c.exp2}; "
                 f"{'seco' if a.seco else 'corrida'}, tope total "
                 f"{mmss(TOPE_SECO if a.seco else a.tope_total)}")
        falladas = correr(c)
        if a.seco:
            c.anotar(f"seco         {'ok ' if not falladas else 'MAL'} "
                     + ("todas las etapas probadas" if not falladas else
                        "fallaron: " + ", ".join(falladas)))
            if falladas:
                raise SystemExit("seco: fallaron " + ", ".join(falladas))
    finally:
        c.panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
