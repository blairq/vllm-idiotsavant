"""Mejora el borrador DFlash2 del Qwen4 servido contra el rdsm (Qwen4 + LoRA rdsm,
``datos/q4-rdsm-w4r368-ple4``) por VUELTAS, con las tecnicas del RSI del repo del
modelo (``rsi/README.md``; no se usa su codigo): banco apartado fijo, medicion antes y
despues con las mismas tareas, regla escrita de adoptar o descartar, topes de disco y
RAM por etapa, informe por vuelta. Sin vigilancia y reanudable.

    dflash2_rdsm_q4.py [--vueltas 2] [--prosa nemotron_v2] --fondo
    dflash2_rdsm_q4.py --seco [--prosa perfectblend] --fondo  (segundos, sin placa)

Parte del borrador vigente (``datos/t/q4-dflash2-rdsm/q4-dflash2-v2-rdsm``, el de la
corrida del 12-12, commit 685d95731c, que capturo 950 pedidos casi todos de agente) y
suma datos genericos en ingles (``dflash2_genericos.py``: codigo suelto de
OpenCodeInstruct, prosa del chat de Nemotron v2 o del ultrachat de open-perfectblend
con ``--prosa perfectblend``, documentos largos de 8 a 12k tokens de
``docs/``), regenerados por el rdsm sin borrador con el muestreo de opencode.

Etapas de la corrida (una vez), cada una con su fila ``ok``/``MAL`` y su marca en
``SALIDA/marcas/``:

1. ``entradas``: rdsm servible, borrador vigente con tap ``attn_in_next``, la captura
   y el plan de la corrida base, tokenizer, ``docs/``, pyarrow, disco y RAM; placa y
   candado mirados sin tomarlos.
2. ``genericos``: ``dflash2_genericos.py bajar`` (en seco ``bajar --seco``: no baja,
   dice si esta en la cache y el comando).
3. ``armar``: el banco generico (semilla fija): por tipo, los apartados (vuelta 0) y el
   resto repartido en rueda entre las vueltas.
4. ``medicion``: el BANCO APARTADO, fijo para toda la corrida y nunca entrenado:
   ``--n-agente`` pedidos de agente apartados del plan base (de distinto largo) y los
   genericos apartados (codigo, prosa, 10k), con sus ids.

Por vuelta N (``marcas/vN/``):

5. ``planear``: los genericos de la vuelta N (la 1 suma los apartados: se capturan
   para la evaluacion fuera de linea del entrenador, que nunca los entrena).
6. ``capturar``: ``captura_dflash2_q4.py capturar --llaves-candidata --modelo rdsm``
   (sin borrador; perfil coder para codigo, primary para prosa y largo).
7. ``acumular``: ``vN/acumulado/`` con enlaces a TODAS las muestras: las de la corrida
   base (el agente, para no olvidarlo) y las de las vueltas 1..N. Corta si una
   muestra del banco apartado no esta marcada como apartada.
8. ``entrenar``: desde el borrador vigente (el de la ultima vuelta adoptada; en la 1,
   el de la corrida base), sobre lo acumulado, receta del 27B.
9. ``medir_vigente`` y ``medir_candidato``: ``pruebas_q4.py dflash --banco-apartado``
   contra el rdsm con K 5, el mismo banco y el mismo muestreo (greedy y opencode con
   semilla fija por pedido). Desde la vuelta 2 la del vigente se reusa (es la del
   candidato adoptado en la vuelta anterior, con el mismo banco).
10. ``decidir``: la regla de ``dflash2_vueltas.decidir`` con ``--tol-agente`` y
    ``--margen-generico`` (en la fila y en ``vuelta_N.md``). Si no adopta, el
    candidato se descarta y la corrida termina; ante la duda (un tipo sin
    ``--min-por-tipo`` pedidos, pedidos MAL) para con el motivo escrito.

``resumen`` (siempre): ``resumen.md`` (una fila por vuelta) y ``estado.json`` (vigente,
parada y linaje). Nunca reemplaza el borrador del repo HF ni el del engine.

Topes por etapa: tiempo, disco (lo que la etapa puede escribir mas ``--min-libre``) y
RAM (``MemAvailable`` antes de empezar; los hijos de CPU van en un scope con ese
``MemoryMax``). Salida: ``datos/t/q4-dflash2-rdsm-vueltas/``.

``--seco`` (``datos/t/q4-dflash2-rdsm-vueltas-seco/``, borrada al empezar): sin placa
ni servidor ni modelo; descargas solo mirando la cache, banco generico chico, plan de
cada vuelta con las fuentes nuevas, acumulado, los comandos de captura,
entrenamiento y medicion pasados por los parsers de cada herramienta, la regla con
cifras falsas (adopta en la vuelta 1 y descarta en la 2, y para sin datos) y reanudar
con marcas falsas. No corta en el primer ``MAL``: al final da la lista.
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
import dflash2_vueltas as V  # noqa: E402
from panel_q4 import Panel, al_fondo, correr_paso, mmss  # noqa: E402

MODELO = "q4-rdsm-w4r368-ple4"
BASE = "t/q4-dflash2-rdsm"                 # la corrida del 12-12 (solo lectura)
VIGENTE0 = BASE + "/q4-dflash2-v2-rdsm"
SALIDA, SALIDA_SECO = "q4-dflash2-rdsm-vueltas", "q4-dflash2-rdsm-vueltas-seco"
ESFUERZO = "high"       # dueño 12-12: el «med» de su opencode cae en high
K_BORRADOR = "5"        # dueño 12-12: el K que sirve el engine
TAP = "attn_in_next"
RESP_ESTIMADA = "agente=1200,pensar=1000,textos=3700"
H = 3600
GLOBALES = ("entradas", "genericos", "armar", "medicion")
POR_VUELTA = ("planear", "capturar", "acumular", "entrenar", "medir_vigente",
              "medir_candidato", "decidir")
# etapa: (tope s, disco GB que puede escribir, RAM GB que declara)
TOPES = {"entradas": (300, 0, 0), "genericos": (1800, 1, 4), "armar": (1800, 1, 8),
         "medicion": (1800, 1, 8), "planear": (H, 1, 8), "capturar": (8 * H, None, 0),
         "acumular": (600, 1, 2), "entrenar": (6 * H, 2, 12),
         "medir_vigente": (1.5 * H, 1, 0), "medir_candidato": (1.5 * H, 1, 0),
         "decidir": (60, 0, 0), "resumen": (60, 0, 0)}
SIEMPRE = ("entradas", "resumen")
TOPE_TOTAL, TOPE_SECO = 30 * H, 300
SECO = {"n_codigo": 4, "n_prosa": 4, "n_largo": 4, "apartados": 2}
MAL_HIJO = r"(?:» |^fila )(?P<fila>.*\bMAL\b.*)"
FILAS_HIJO = r"^fila (?P<fila>.*)"
FILAS_MEDIR = (r"» (?P<fila>(?:apartado prom|agente\s+promedio).*"
               r"|apartado\s+(?:ok|MAL)\s+\d+ med.*|.*\bMAL\b.*)")


def clave(nombre: str, vuelta: int) -> str:
    return f"v{vuelta}/{nombre}" if vuelta else nombre


def etapas(vueltas: int) -> list[tuple[str, str, int, tuple[str, ...]]]:
    """(clave, nombre, vuelta, dependencias) en orden."""
    out = [("entradas", "entradas", 0, ()), ("genericos", "genericos", 0,
                                              ("entradas",)),
           ("armar", "armar", 0, ("genericos",)), ("medicion", "medicion", 0,
                                                   ("armar",))]
    for k in range(1, vueltas + 1):
        antes = (clave("decidir", k - 1),) if k > 1 else ()
        dep = {"planear": ("armar", "medicion", *antes),
               "capturar": (clave("planear", k),),
               "acumular": (clave("capturar", k),),
               "entrenar": (clave("acumular", k),),
               "medir_vigente": ("medicion", *antes),
               "medir_candidato": ("medicion", clave("entrenar", k)),
               "decidir": (clave("medir_vigente", k), clave("medir_candidato", k))}
        out += [(clave(n, k), n, k, dep[n]) for n in POR_VUELTA]
    return out + [("resumen", "resumen", 0, ())]


class Corrida:
    def __init__(self, a: argparse.Namespace, datos: pathlib.Path,
                 salida: pathlib.Path | None = None) -> None:
        self.a, self.datos, self.seco = a, datos, a.seco
        self.salida = salida or datos / "t" / (SALIDA_SECO if a.seco else SALIDA)
        self.modelo = datos / MODELO
        self.cabeza = self.modelo / "cabeza"
        self.base = datos / BASE
        self.base_captura = self.base / "captura"
        self.base_plan = self.base_captura / "plan.jsonl"
        self.vigente0 = datos / VIGENTE0
        self.banco_gen = self.salida / "genericos" / "banco.jsonl"
        self.medicion = self.salida / "medicion"
        self.banco_med = self.medicion / "banco.jsonl"
        self.marcas = self.salida / "marcas"
        self.panel: Panel | None = None
        self.py = sys.executable

    # rutas de una vuelta
    def dir_v(self, k: int) -> pathlib.Path:
        return self.salida / f"v{k}"

    def captura(self, k: int) -> pathlib.Path:
        return self.dir_v(k) / "captura"

    def acumulado(self, k: int) -> pathlib.Path:
        return self.dir_v(k) / "acumulado"

    def candidato(self, k: int) -> pathlib.Path:
        return self.dir_v(k) / f"q4-dflash2-v2-rdsm-v{k}"

    def json_medir(self, k: int, quien: str) -> pathlib.Path:
        return self.dir_v(k) / f"medir_{quien}.json"

    def marca(self, c: str) -> pathlib.Path:
        return self.marcas / f"{c}.json"

    def hecha(self, c: str) -> dict | None:
        m = self.marca(c)
        return json.loads(m.read_text()) if m.is_file() else None

    def marcar(self, c: str, datos: dict) -> None:
        m = self.marca(c)
        m.parent.mkdir(parents=True, exist_ok=True)
        tmp = m.with_suffix(".tmp")
        tmp.write_text(json.dumps({"etapa": c, "fecha": time.strftime("%F %T"),
                                   **datos}, indent=1, ensure_ascii=False))
        os.replace(tmp, m)

    def vigente(self, k: int) -> pathlib.Path:
        """El borrador del que parte la vuelta ``k``: el candidato de la ultima vuelta
        adoptada antes de ``k``; si ninguna, el de la corrida base."""
        for j in range(k - 1, 0, -1):
            d = self.hecha(clave("decidir", j))
            if d and d.get("decision") == "adoptar":
                return self.candidato(j)
        return self.vigente0

    def anotar(self, texto: str) -> None:
        self.panel.anotar(texto)

    def paso(self, fase: str, cmd: list[str], tope: float, env: dict | None = None,
             filas: str = MAL_HIJO, ram: float = 0) -> pathlib.Path:
        """Un hijo con su registro; ``ram`` > 0: en un scope con ese MemoryMax."""
        import lanzar_q4

        log = self.salida / "registros" / f"{fase.replace(' ', '_')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        self.anotar(f"comando      {fase}: {mostrar(cmd)}")
        if ram:
            cmd = lanzar_q4.con_tope(cmd, f"{ram:g}G", f"dflash2-{fase}")
        correr_paso(self.panel, fase, cmd, log, tope, env=env, filas=filas)
        return log


def regla(a: argparse.Namespace) -> str:
    return V.texto_regla({"tol_agente": a.tol_agente,
                          "margen_generico": a.margen_generico,
                          "min_por_tipo": a.min_por_tipo})


def mostrar(cmd: list[str]) -> str:
    return " ".join(pathlib.Path(x).name if x.startswith(str(AQUI)) else x
                    for x in cmd[1:])


def parada(c: Corrida) -> tuple[int, str] | None:
    """(vuelta, decision) de la primera vuelta que no adopto, o None."""
    for k in range(1, c.a.vueltas + 1):
        d = c.hecha(clave("decidir", k))
        if d and d.get("decision") != "adoptar":
            return k, d["decision"]
    return None


def pendientes(c: Corrida) -> list[str]:
    """Las etapas que corren al (re)lanzar: las sin marca, salvo las de vueltas
    despues de una que no adopto; ``entradas`` y ``resumen``, siempre."""
    p = parada(c)
    return [cl for cl, _, k, _ in etapas(c.a.vueltas)
            if cl in SIEMPRE or (c.hecha(cl) is None and not (p and k > p[0]))]


# ----------------------------------------------------------------- utilidades


def libre_gb(ruta: pathlib.Path) -> float:
    ruta.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(ruta).free / 1e9


def ram_disponible_gb() -> float:
    with open("/proc/meminfo") as f:
        for linea in f:
            if linea.startswith("MemAvailable:"):
                return int(linea.split()[1]) / 1e6 * 1.024
    return 0.0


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
    """GB libres al empezar: lo que puede escribir la captura de cada vuelta
    (``--tope-gb``), ~2 GB por borrador candidato y ``--min-libre``."""
    return a.vueltas * (a.tope_gb + 2.0) + a.min_libre


def topes_de(c: Corrida, nombre: str, k: int) -> tuple[float, float]:
    """(disco GB, RAM GB) que declara la etapa; la captura, lo que estimo el plan de
    su vuelta (con ``--tope-gb`` de techo)."""
    _, disco, ram = TOPES[nombre]
    if disco is None:
        plan = c.hecha(clave("planear", k)) or {}
        disco = min(c.a.tope_gb, plan.get("gb_estimado", c.a.tope_gb))
    return float(disco), float(ram)


def revisar_topes(c: Corrida, nombre: str, k: int) -> str:
    """Corta si el disco libre no cubre lo que la etapa puede escribir mas
    ``--min-libre``, o si ``MemAvailable`` no llega a la RAM que declara."""
    disco, ram = topes_de(c, nombre, k)
    libre, disp = libre_gb(c.salida), ram_disponible_gb()
    malos = []
    if libre < disco + c.a.min_libre:
        malos.append(f"disco {libre:.0f} GB libres, la etapa puede escribir "
                     f"{disco:g} y deja {c.a.min_libre:g}")
    if disp < ram:
        malos.append(f"RAM {disp:.0f} GB disponibles, la etapa declara {ram:g}")
    if malos:
        raise SystemExit("topes: " + "; ".join(malos))
    return f"disco {libre:.0f} GB libres (escribe hasta {disco:g}), RAM {disp:.0f} GB"


CPU = {"CUDA_VISIBLE_DEVICES": ""}


# ----------------------------------------------------------------- etapas globales


def entradas(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    import dflash2_datos as D

    malos: list[str] = []
    f = faltan_modelo(c.modelo)
    if f:
        malos.append(f"{c.modelo.name}: faltan {f}")
    for r in ("config.json", "model.safetensors"):
        if not (c.vigente0 / r).is_file():
            malos.append(f"vigente: falta {r}")
    if not malos and tap_de(c.vigente0) != TAP:
        malos.append(f"vigente: tap_hc {tap_de(c.vigente0)!r}, se espera {TAP}")
    if not (c.datos / "q4-tok-oficial" / "tokenizer_config.json").is_file():
        malos.append("falta datos/q4-tok-oficial")
    base = D.listar_muestras(c.base_captura)
    if len(base) < c.a.min_muestras:
        malos.append(f"captura base: {len(base)} muestras en {c.base_captura} "
                     f"(minimo {c.a.min_muestras})")
    if not c.base_plan.is_file():
        malos.append(f"falta el plan base {c.base_plan}")
    docs = pathlib.Path(c.a.docs)
    if not docs.is_dir():
        malos.append(f"falta {docs}")
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError as e:
        malos.append(f"pyarrow: {e}")
    escrito = sum(p.stat().st_size for k in range(1, c.a.vueltas + 1)
                  for p in c.captura(k).glob("m_*.safetensors")) / 1e9
    libre = libre_gb(c.salida)
    hace_falta = disco_necesario(c.a) - escrito
    if libre < hace_falta:
        malos.append(f"disco: {libre:.0f} GB libres, hacen falta {hace_falta:.0f} "
                     f"({c.a.vueltas} vueltas x (--tope-gb {c.a.tope_gb:g} + 2) + "
                     f"--min-libre {c.a.min_libre:g} - {escrito:.1f} ya capturados)")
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
    return (f"{c.modelo.name} servible, vigente {c.vigente0.name} con tap {TAP}, "
            f"captura base {len(base)} muestras, plan base, docs, pyarrow; disco "
            f"{libre:.0f} GB libres (hacen falta {hace_falta:.0f}), RAM "
            f"{ram_disponible_gb():.0f} GB"), {"base": len(base),
                                               "libre_gb": round(libre, 1)}


def cmd_genericos(c: Corrida, *resto: str) -> list[str]:
    return [c.py, str(AQUI / "dflash2_genericos.py"), *resto, "--prosa", c.a.prosa]


def genericos(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    import dflash2_genericos as G

    cmd = cmd_genericos(c, "bajar", *(["--seco"] if c.seco else []))
    c.paso("genericos", cmd, tope, env=CPU, filas=FILAS_HIJO,
           ram=TOPES["genericos"][2])
    faltan = [t for t, r in G.bajar(argparse.Namespace(seco=True, prosa=c.a.prosa),
                                    c.datos).items() if r is None]
    if faltan:
        raise SystemExit(f"no estan en la cache: {', '.join(faltan)}; comando: "
                         f"{G.comando_bajar(c.a.prosa)}")
    total = sum(G.FUENTES[n].bytes for n in G.fuentes_de(c.a.prosa).values())
    return (f"{c.a.prosa} y OpenCodeInstruct en la cache ({total / 1e6:.1f} MB); "
            f"comando de descarga: {G.comando_bajar(c.a.prosa)}"), {
        "prosa": c.a.prosa, "mb": round(total / 1e6, 1)}


def armar(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    import dflash2_genericos as G

    if c.seco:
        n = (SECO["n_codigo"], SECO["n_prosa"], SECO["n_largo"]) + (
            SECO["apartados"],) * 3
    else:
        n = (c.a.n_codigo, c.a.n_prosa, c.a.n_largo, c.a.apartados_codigo,
             c.a.apartados_prosa, c.a.apartados_largo)
    cmd = cmd_genericos(c, "armar", "--salida", str(c.banco_gen), "--vueltas",
                        str(c.a.vueltas), "--n-codigo", str(n[0]), "--n-prosa",
                        str(n[1]), "--n-largo", str(n[2]), "--apartados-codigo",
                        str(n[3]), "--apartados-prosa", str(n[4]),
                        "--apartados-largo", str(n[5]), "--docs", c.a.docs,
                        *(["--exacto"] if c.seco else []))
    c.paso("armar", cmd, tope, env=CPU, filas=FILAS_HIJO, ram=TOPES["armar"][2])
    banco = leer_jsonl(c.banco_gen)
    malos = []
    for tipo, apart in zip(G.TIPOS, n[3:]):
        de = [x for x in banco if x["tipo"] == tipo]
        if sum(x["apartado"] for x in de) != apart or apart < c.a.min_por_tipo:
            malos.append(f"{tipo}: {sum(x['apartado'] for x in de)} apartados (se "
                         f"piden {apart}, minimo {c.a.min_por_tipo})")
        for v in range(1, c.a.vueltas + 1):
            if not any(x["vuelta"] == v for x in de):
                malos.append(f"{tipo}: nada para la vuelta {v}")
    if malos:
        raise SystemExit("banco generico: " + "; ".join(malos))
    por = {t: sum(1 for x in banco if x["tipo"] == t) for t in G.TIPOS}
    return (f"banco generico {len(banco)} pedidos ({por}), apartados {n[3:]}, "
            f"repartidos en {c.a.vueltas} vueltas (prosa {c.a.prosa})"), {
        "pedidos": len(banco), "por_tipo": por, "vueltas": c.a.vueltas,
        "prosa": c.a.prosa}


def cmd_planear(c: Corrida, salida: pathlib.Path, vuelta: int,
                con_apartados: bool) -> list[str]:
    return [c.py, str(AQUI / "captura_dflash2_q4.py"), "planear", "--salida",
            str(salida), "--fuentes", "genericos", "--genericos", str(c.banco_gen),
            "--genericos-vuelta", str(vuelta), "--esfuerzo-genericos", ESFUERZO,
            "--max-tokens", str(c.a.max_tokens), "--resp-estimada", RESP_ESTIMADA,
            "--min-libre", str(c.a.min_libre),
            *(["--genericos-apartados"] if con_apartados else [])]


def malas_del(log: pathlib.Path) -> list[str]:
    return [x for x in log.read_text(errors="replace").splitlines()
            if x.startswith("fila ") and " MAL" in x]


def medicion(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    log = c.paso("planear medicion", cmd_planear(c, c.medicion, 0, False), tope,
                 env=CPU, filas=FILAS_HIJO, ram=TOPES["medicion"][2])
    if malas_del(log):
        raise SystemExit("planear medicion: " + " | ".join(malas_del(log))[:300])
    gen = leer_jsonl(c.medicion / "plan.jsonl")
    banco = V.banco_medicion(leer_jsonl(c.base_plan), gen, c.a.n_agente)
    por = {t: sum(1 for x in banco if x["tipo"] == t) for t in V.TIPOS}
    if any(por[t] < c.a.min_por_tipo for t in V.TIPOS):
        raise SystemExit(f"banco apartado: {por} (minimo {c.a.min_por_tipo} por tipo)")
    if not all(x["apartado"] for x in gen):
        raise SystemExit("banco apartado: un pedido generico no apartado")
    tmp = c.banco_med.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in banco))
    os.replace(tmp, c.banco_med)
    largos = {t: [len(x["prompt"]) for x in banco if x["tipo"] == t] for t in V.TIPOS}
    return ("banco apartado fijo " + ", ".join(
        f"{t} {por[t]} (prompt {min(largos[t])}..{max(largos[t])})" for t in V.TIPOS)
        + f" en {c.banco_med}"), {"por_tipo": por,
                                  "ids": [x["id"] for x in banco]}


# ----------------------------------------------------------------- etapas de vuelta


def planear(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    import captura_dflash2_q4 as C
    import dflash2_datos as D

    cap = c.captura(k)
    log = c.paso(f"planear v{k}", cmd_planear(c, cap, k, k == 1), tope, env=CPU,
                 filas=FILAS_HIJO, ram=TOPES["planear"][2])
    if malas_del(log):
        raise SystemExit(f"planear v{k}: " + " | ".join(malas_del(log))[:300])
    items = [D.Item(**x) for x in leer_jsonl(cap / "plan.jsonl")]
    apartados = {x["id"] for x in leer_jsonl(c.medicion / "plan.jsonl")}
    malos = [x.id for x in items if (x.id in apartados) != x.apartado]
    if malos:
        raise SystemExit(f"plan v{k}: apartado mal marcado en {malos[:3]}")
    if k > 1 and any(x.apartado for x in items):
        raise SystemExit(f"plan v{k}: trae apartados (solo la vuelta 1)")
    est = C.estimadas(RESP_ESTIMADA)
    gb = sum(C.guardadas(x, est, c.a.max_tokens) for x in items) \
        * D.bytes_por_posicion() / 1e9
    por: dict[str, int] = {}
    for x in items:
        por[x.grupo] = por.get(x.grupo, 0) + 1
    apart = sum(x.apartado for x in items)
    return (f"plan v{k}: {len(items)} pedidos {por} ({apart} apartados, solo para "
            f"evaluar fuera de linea); escribe ~{gb:.1f} GB (tope "
            f"{c.a.tope_gb:g})"), {"pedidos": len(items), "por_grupo": por,
                                   "gb_estimado": round(gb, 2)}


def cmd_captura(c: Corrida, k: int) -> list[str]:
    return [c.py, str(AQUI / "captura_dflash2_q4.py"), "capturar",
            "--llaves-candidata", "--modelo", str(c.modelo), "--salida",
            str(c.captura(k)), "--max-tokens", str(c.a.max_tokens), "--tope-gb",
            str(c.a.tope_gb), "--min-libre", str(c.a.min_libre), "--carga", "600"]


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


def capturar(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    import dflash2_datos as D

    cmd = cmd_captura(c, k)
    if c.seco:
        return (f"no se lanza en seco; {validar_captura(c, cmd)}; comando: "
                f"{mostrar(cmd)}"), {}
    c.paso(f"captura v{k}", cmd, tope)
    rutas = D.listar_muestras(c.captura(k))
    por: dict[str, list[int]] = {}
    for r in rutas:
        m = D.leer_meta(r)
        g = por.setdefault(m["grupo"], [0, 0])
        g[m["apartado"] == "1"] += 1
    if len(rutas) < c.a.min_muestras:
        raise SystemExit(f"captura v{k}: {len(rutas)} muestras (minimo "
                         f"{c.a.min_muestras}), por grupo {por}")
    gb = sum(r.stat().st_size for r in rutas) / 1e9
    return (f"v{k}: {len(rutas)} muestras, {gb:.1f} GB; por grupo "
            + ", ".join(f"{g} {v[0]}+{v[1]}" for g, v in sorted(por.items()))
            + f"; libre {libre_gb(c.salida):.0f} GB"), {
        "muestras": len(rutas), "gb": round(gb, 2), "por_grupo": por}


def acumular(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    """``vK/acumulado``: enlaces a las muestras de la corrida base y de las vueltas
    1..K (rehecho entero). Corta con nombres repetidos o si una muestra del banco
    apartado no esta marcada como apartada (nunca se entrenaria con ella)."""
    import dflash2_datos as D

    ac = c.acumulado(k)
    if ac.exists():
        if ac.parent != c.dir_v(k) or any(not p.is_symlink() for p in ac.iterdir()):
            raise SystemExit(f"{ac}: tiene archivos que no son enlaces; no se toca")
        shutil.rmtree(ac)
    ac.mkdir(parents=True)
    medir = set((c.hecha("medicion") or {}).get("ids") or
                [x["id"] for x in leer_jsonl(c.banco_med)])
    fuentes = [("base", c.base_captura)] + [(f"v{j}", c.captura(j))
                                            for j in range(1, k + 1)]
    cuenta: dict[str, int] = {}
    por: dict[str, list[int]] = {}
    malos = []
    for nombre, carpeta in fuentes:
        rutas = D.listar_muestras(carpeta)
        cuenta[nombre] = len(rutas)
        for r in rutas:
            destino = ac / r.name
            if destino.exists() or destino.is_symlink():
                raise SystemExit(f"acumulado: {r.name} repetida ({nombre})")
            m = D.leer_meta(r)
            if m["id"] in medir and m["apartado"] != "1":
                malos.append(m["id"])
            g = por.setdefault(m["grupo"], [0, 0])
            g[m["apartado"] == "1"] += 1
            destino.symlink_to(r.resolve())
    if malos:
        raise SystemExit(f"acumulado: {len(malos)} muestras del banco apartado sin "
                         f"marcar como apartadas: {malos[:3]}")
    total = sum(cuenta.values())
    return (f"v{k}: {total} muestras enlazadas ({cuenta}); por grupo "
            + ", ".join(f"{g} {v[0]}+{v[1]}" for g, v in sorted(por.items()))
            + "; ninguna del banco apartado para entrenar"), {
        "muestras": total, "por_fuente": cuenta, "por_grupo": por}


def resto_entrenar(c: Corrida, k: int) -> list[str]:
    resto = ["--borrador", str(c.vigente(k)), "--captura", str(c.acumulado(k)),
             "--modelo", str(c.modelo), "--cabeza", str(c.cabeza), "--salida",
             str(c.candidato(k)), "--tap", TAP, "--min-libre", "5"]
    if c.a.repetir:
        resto += ["--repetir", c.a.repetir]
    if (c.candidato(k) / "punto.pt").is_file():
        resto.append("--retomar")
    return resto


def cmd_entrenar(c: Corrida, k: int, tope: float) -> list[str]:
    return [c.py, str(AQUI / "lanzar_q4.py"), "herramienta", "entrenar_dflash2",
            "--tope", str(int(max(60, tope - 120))), "--memoria",
            f"{TOPES['entrenar'][2]}G", "--", *resto_entrenar(c, k)]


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
    return (f"lanzar_q4 {la.nombre} (placa, tope {mmss(la.tope)}, memoria "
            f"{la.memoria}), desde {pathlib.Path(a.borrador).name}, lr {a.lr}, rango "
            f"{a.rango}, epocas {a.epocas}")


def entrenar(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    cmd = cmd_entrenar(c, k, TOPES["entrenar"][0] if c.seco else tope)
    if c.seco:
        return (f"no se lanza en seco; {validar_entrenar(c, cmd)}; comando: "
                f"{mostrar(cmd)}"), {"borrador": str(c.candidato(k))}
    c.paso(f"entrenar v{k}", cmd, tope, env={"Q4_LANZAR_FONDO": "1"})
    nuevo = c.candidato(k)
    malos = [r for r in ("model.safetensors", "config.json", "entrenamiento.json")
             if not (nuevo / r).is_file()]
    if malos:
        raise SystemExit(f"{nuevo}: faltan {malos}")
    if tap_de(nuevo) != TAP:
        raise SystemExit(f"{nuevo}: tap_hc {tap_de(nuevo)!r}")
    e = json.loads((nuevo / "entrenamiento.json").read_text())
    tot = e["eval_final"]["total"]
    return (f"{nuevo.name} desde {c.vigente(k).name}: {e['pasos']} pasos, "
            f"{e['muestras']} muestras + {e['apartadas']} apartadas; AL greedy fuera "
            f"de linea {tot['al_greedy']:.3f}, coder {tot.get('al_coder', 0):.3f}"), {
        "pasos": e["pasos"], "al_greedy": tot["al_greedy"],
        "al_coder": tot.get("al_coder"), "borrador": str(nuevo),
        "desde": str(c.vigente(k))}


def cmd_medir(c: Corrida, borrador: pathlib.Path, salida: pathlib.Path) -> list[str]:
    return [c.py, str(AQUI / "pruebas_q4.py"), "dflash", "--llaves-candidata",
            "--modelo", str(c.modelo), "--borrador", str(borrador), "--plan-agente",
            str(c.base_plan), "--banco-apartado", str(c.banco_med),
            "--json-apartado", str(salida), "--carga", "600"]


def validar_medir(c: Corrida, cmd: list[str], borrador: pathlib.Path) -> str:
    """``pruebas_q4.revisar_args`` (llaves, modelo, borrador, banco); un candidato que
    no existe todavia se valida con el vigente inicial."""
    import pruebas_q4

    args = list(cmd[2:])
    nota = ""
    if not (borrador / "model.safetensors").exists():
        args[args.index("--borrador") + 1] = str(c.vigente0)
        nota = f"; validado con {c.vigente0.name} ({borrador.name} no existe todavia)"
    ap = pruebas_q4.parser()
    a = ap.parse_args(args)
    pruebas_q4.revisar_args(ap, a, c.datos)
    return f"modo {a.modo}, banco {pathlib.Path(a.banco_apartado).name}{nota}"


def leer_medicion(c: Corrida, ruta: pathlib.Path, borrador: pathlib.Path,
                  desde: float) -> dict:
    if not ruta.is_file() or ruta.stat().st_mtime < desde:
        raise SystemExit(f"{ruta}: no la escribio esta medicion")
    m = json.loads(ruta.read_text())
    if m.get("borrador") != str(borrador):
        raise SystemExit(f"{ruta}: borrador {m.get('borrador')}, se esperaba "
                         f"{borrador}")
    if m.get("k") != K_BORRADOR:
        raise SystemExit(f"{ruta}: K {m.get('k')!r}, se esperaba {K_BORRADOR}")
    return m


def texto_medicion(m: dict) -> str:
    return "; ".join(f"{mu} " + ", ".join(
        f"{t} {m['promedios'][mu].get(t, 0):.2f}" for t in V.TIPOS)
        + f", generico {V.generico(m['promedios'][mu]) or 0:.2f}"
        for mu in V.MUESTREOS)


def medir(c: Corrida, k: int, tope: float, quien: str) -> tuple[str, dict]:
    borrador = c.vigente(k) if quien == "vigente" else c.candidato(k)
    salida = c.json_medir(k, quien)
    if quien == "vigente" and k > 1 and borrador == c.candidato(k - 1):
        previa = c.json_medir(k - 1, "candidato")
        m = json.loads(previa.read_text()) if previa.is_file() else None
        if m and m.get("borrador") == str(borrador) and m.get("banco") == str(
                c.banco_med):
            shutil.copyfile(previa, salida)
            return (f"{borrador.name}: reusada la medicion de la vuelta {k - 1} "
                    f"(mismo borrador, banco y muestreo): {texto_medicion(m)}"), {
                "borrador": str(borrador), "reusada": str(previa), **_res(m)}
    cmd = cmd_medir(c, borrador, salida)
    if c.seco:
        return (f"no se lanza en seco; {validar_medir(c, cmd, borrador)}; comando: "
                f"{mostrar(cmd)}"), {"borrador": str(borrador)}
    t0 = time.time()
    c.paso(f"medir {quien} v{k}", cmd, tope, filas=FILAS_MEDIR)
    m = leer_medicion(c, salida, borrador, t0)
    return f"{borrador.name}: {texto_medicion(m)}", {"borrador": str(borrador),
                                                     **_res(m)}


def _res(m: dict) -> dict:
    return {"promedios": m["promedios"], "n": m["n"], "malos": m["malos"]}


def medir_vigente(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    return medir(c, k, tope, "vigente")


def medir_candidato(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    return medir(c, k, tope, "candidato")


def falsa(agente: float, gen: float, n: int = 3) -> dict:
    """Una medicion falsa (seco): opencode y greedy con esas cifras."""
    p = {"agente": agente, "codigo": gen, "prosa": gen, "10k": gen}
    return {"promedios": {m: dict(p) for m in V.MUESTREOS},
            "n": {m: {t: n for t in V.TIPOS} for m in V.MUESTREOS}, "malos": 0}


def cifras_seco(k: int) -> tuple[dict, dict, str]:
    """Vuelta 1: el candidato pierde 0,05 de agente y gana 0,10 de generico (adopta);
    vuelta 2 y siguientes: pierde 0,20 de agente (descarta)."""
    if k == 1:
        return falsa(4.00, 2.40), falsa(3.95, 2.50), "adoptar"
    return falsa(3.95, 2.50), falsa(3.75, 2.70), "descartar"


def decidir(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    vig, can = c.hecha(clave("medir_vigente", k)), c.hecha(clave("medir_candidato", k))
    esperada = None
    if c.seco:
        vig, can, esperada = cifras_seco(k)
        sin = V.decidir(falsa(4, 2.5, n=1), falsa(4, 2.6), c.a.tol_agente,
                        c.a.margen_generico, c.a.min_por_tipo)
        if sin["decision"] != "parar":
            raise SystemExit(f"seco: con 1 pedido por tipo decidio {sin['decision']}")
        c.anotar(f"regla        ok  seco, cifras falsas sin datos suficientes: parar "
                 f"({sin['motivo'][:80]})")
    if not vig or not can:
        raise SystemExit(f"faltan mediciones: vigente {bool(vig)}, candidato "
                         f"{bool(can)}")
    d = V.decidir(vig, can, c.a.tol_agente, c.a.margen_generico, c.a.min_por_tipo)
    if esperada and d["decision"] != esperada:
        raise SystemExit(f"seco: cifras falsas para {esperada}, decidio "
                         f"{d['decision']} ({d['motivo']})")
    ent = c.hecha(clave("entrenar", k)) or {}
    acu = c.hecha(clave("acumular", k)) or {}
    cap = c.hecha(clave("capturar", k)) or {}
    datos = {"Captura de la vuelta": cap.get("texto", "-"),
             "Acumulado": acu.get("texto", "-"),
             "Entrenamiento": ent.get("texto", "-"),
             "Banco apartado": (c.hecha("medicion") or {}).get("texto", "-")}
    if c.seco:
        datos["Cifras"] = "FALSAS (seco)"
    texto = V.informe(k, c.vigente(k).name, c.candidato(k).name, vig, can, d, datos)
    (c.salida / f"vuelta_{k}.md").write_text(texto)
    fila = (f"v{k}: {d['decision']}: {d['motivo']} [{V.texto_regla(d['parametros'])}]"
            f"; informe vuelta_{k}.md")
    if d["decision"] == "parar":
        raise SystemExit(fila)
    return fila, {"decision": d["decision"], "motivo": d["motivo"],
                  "cifras": d.get("cifras"), "parametros": d["parametros"],
                  "vigente": str(c.vigente(k)), "candidato": str(c.candidato(k))}


def resumen(c: Corrida, k: int, tope: float) -> tuple[str, dict]:
    if c.seco:
        texto, _ = reanudar_en_seco(c)
        c.anotar(f"reanudar     ok  {texto}")
    filas, linaje = [], []
    for j in range(1, c.a.vueltas + 1):
        d = c.hecha(clave("decidir", j))
        if not d:
            continue
        ci = d.get("cifras") or {}
        filas.append(f"| {j} | `{pathlib.Path(d['vigente']).name}` | "
                     f"`{pathlib.Path(d['candidato']).name}` | "
                     f"{ci.get('agente_vigente', '-')} -> "
                     f"{ci.get('agente_candidato', '-')} | "
                     f"{ci.get('generico_vigente', '-')} -> "
                     f"{ci.get('generico_candidato', '-')} | {d['decision']} |")
        linaje.append({"vuelta": j, "padre": d["vigente"], "candidato": d["candidato"],
                       "decision": d["decision"]})
    p = parada(c)
    hechas = len(filas)
    motivo = ("NO_MEJORA" if p and p[1] == "descartar" else "DUDA" if p else
              "TOPE_VUELTAS" if hechas == c.a.vueltas else "EN_CURSO")
    vig = c.vigente(c.a.vueltas + 1)
    md = ["# Vueltas de DFlash2 contra el rdsm", "", f"Regla: {regla(c.a)}.",
          "", "| vuelta | vigente | candidato | agente opencode | generico opencode "
          "| decision |", "|---|---|---|---|---|---|", *filas, "",
          f"Parada: {motivo}. Vigente al final: `{vig}` (no reemplaza el borrador del "
          "repo HF ni el del engine: lo decide el dueno).", ""]
    (c.salida / "resumen.md").write_text("\n".join(md))
    estado = {"vigente": str(vig), "parada": motivo, "linaje": linaje,
              "fecha": time.strftime("%F %T")}
    (c.salida / "estado.json").write_text(json.dumps(estado, indent=1))
    return (f"{hechas} vueltas decididas, parada {motivo}; vigente al final {vig.name}"
            f"; resumen.md y estado.json en {c.salida}"), estado


def reanudar_en_seco(c: Corrida) -> tuple[str, dict]:
    """Con marcas falsas en ``SALIDA/reanudar``: con las globales y la vuelta 1
    adoptada y la captura de la 2, relanzar sigue en ``v2/acumular`` y entrena la 2
    desde el candidato de la 1; con la 2 descartada no queda nada salvo ``entradas``
    y ``resumen``."""
    f = Corrida(c.a, c.datos, c.salida / "reanudar")
    for n in GLOBALES:
        f.marcar(n, {"texto": "marca falsa"})
    for n in POR_VUELTA:
        f.marcar(clave(n, 1), {"texto": "marca falsa", "decision": "adoptar",
                               "vigente": str(f.vigente0),
                               "candidato": str(f.candidato(1))})
    for n in ("planear", "capturar"):
        f.marcar(clave(n, 2), {"texto": "marca falsa"})
    p1 = pendientes(f)
    esperado = ["entradas", *[clave(n, 2) for n in POR_VUELTA[2:]]]
    esperado += [clave(n, k) for k in range(3, c.a.vueltas + 1) for n in POR_VUELTA]
    esperado.append("resumen")
    if p1 != esperado:
        raise SystemExit(f"reanudar: quedan {p1}, se esperaba {esperado}")
    if f.vigente(2) != f.candidato(1):
        raise SystemExit(f"reanudar: la vuelta 2 parte de {f.vigente(2)}")
    for n in POR_VUELTA[2:]:
        f.marcar(clave(n, 2), {"texto": "marca falsa", "decision": "descartar",
                               "vigente": str(f.candidato(1)),
                               "candidato": str(f.candidato(2))})
    p2 = pendientes(f)
    if p2 != list(SIEMPRE):
        raise SystemExit(f"reanudar: con la 2 descartada quedan {p2}")
    if f.vigente(c.a.vueltas + 1) != f.candidato(1):
        raise SystemExit("reanudar: el vigente final no es el adoptado en la 1")
    return (f"marcas falsas: sigue en {p1[1]} y la vuelta 2 parte de "
            f"{f.candidato(1).name}; con la 2 descartada solo "
            f"{' y '.join(SIEMPRE)} (ninguna de vueltas siguientes) y el vigente "
            f"queda en {f.candidato(1).name}"), {}


FUNCIONES = {"entradas": entradas, "genericos": genericos, "armar": armar,
             "medicion": medicion, "planear": planear, "capturar": capturar,
             "acumular": acumular, "entrenar": entrenar,
             "medir_vigente": medir_vigente, "medir_candidato": medir_candidato,
             "decidir": decidir, "resumen": resumen}


def motivo(e: BaseException) -> str:
    texto = e.code if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
    return (str(texto).strip().splitlines() or ["?"])[0][:400]


def correr(c: Corrida) -> list[str]:
    """Las etapas pendientes en orden. Corrida: la primera MAL corta. Seco: sigue con
    las que no dependen de una fallada y devuelve las falladas. Despues de una vuelta
    que no adopto no corre ninguna etapa de vuelta."""
    t0 = time.time()
    total = TOPE_SECO if c.seco else c.a.tope_total
    falladas: list[str] = []
    quedan = None if c.seco else pendientes(c)
    for cl, nombre, k, depende in etapas(c.a.vueltas):
        p = parada(c)
        if k and p and k > p[0]:
            c.anotar(f"{cl:<18} ··· no se corre: la vuelta {p[0]} decidio {p[1]}")
            continue
        if quedan is not None and cl not in quedan:
            c.anotar(f"{cl:<18} ok  ya hecha (marca de {c.hecha(cl)['fecha']}): "
                     "saltada")
            continue
        caidas = [d for d in depende if d in falladas]
        if caidas:
            c.anotar(f"{cl:<18} MAL no se prueba: fallo {', '.join(caidas)}")
            falladas.append(cl)
            continue
        t = min(TOPES[nombre][0], total - (time.time() - t0))
        if t < 10:
            c.anotar(f"{cl:<18} MAL sin tiempo: tope total {mmss(total)}")
            falladas.append(cl)
            if not c.seco:
                raise SystemExit("tope total")
            continue
        c.panel.etapa(cl, t)
        t1 = time.time()
        try:
            topes = revisar_topes(c, nombre, k) if nombre != "resumen" else ""
            texto, datos = FUNCIONES[nombre](c, k, t)
        except (SystemExit, Exception) as e:
            if isinstance(e, SystemExit) and e.code in (None, 0):
                raise
            c.anotar(f"{cl:<18} MAL {motivo(e)}")
            if not c.seco:
                raise SystemExit(f"{cl}: {motivo(e)}") from None
            falladas.append(cl)
            continue
        c.marcar(cl, {"texto": texto, **datos})
        c.anotar(f"{cl:<18} ok  {texto} ({mmss(time.time() - t1)}"
                 + (f"; {topes}" if topes else "") + ")")
    return falladas


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seco", action="store_true",
                    help=f"el andamiaje sin placa, en datos/t/{SALIDA_SECO} (borrada "
                    "al empezar)")
    ap.add_argument("--vueltas", type=int, default=2)
    ap.add_argument("--tol-agente", type=float, default=V.TOL_AGENTE,
                    help="regla: cuanto puede bajar el promedio de agente con "
                    "opencode (tok/paso)")
    ap.add_argument("--margen-generico", type=float, default=V.MARGEN_GENERICO,
                    help="regla: cuanto tiene que subir lo generico con opencode")
    ap.add_argument("--min-por-tipo", type=int, default=V.MIN_POR_TIPO,
                    help="regla: pedidos medidos por tipo para decidir (si no, para)")
    ap.add_argument("--n-agente", type=int, default=6,
                    help="pedidos de agente apartados en el banco de medicion")
    ap.add_argument("--prosa", default="nemotron_v2",
                    choices=("nemotron_v2", "perfectblend"),
                    help="fuente de la prosa (dflash2_genericos.py); v2 tiene acceso "
                    "restringido en HF")
    ap.add_argument("--n-codigo", type=int, default=300)
    ap.add_argument("--n-prosa", type=int, default=150)
    ap.add_argument("--n-largo", type=int, default=50)
    ap.add_argument("--apartados-codigo", type=int, default=6)
    ap.add_argument("--apartados-prosa", type=int, default=6)
    ap.add_argument("--apartados-largo", type=int, default=4)
    ap.add_argument("--docs", default=str(AQUI.parents[2] / "docs"))
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="tope de la respuesta regenerada en la captura")
    ap.add_argument("--tope-gb", type=float, default=40.0,
                    help="lo que puede escribir la captura de cada vuelta")
    ap.add_argument("--min-libre", type=float, default=15.0,
                    help="GB que ninguna etapa deja de tener libres")
    ap.add_argument("--min-muestras", type=int, default=100,
                    help="minimo de muestras capturadas por vuelta (y en la base)")
    ap.add_argument("--repetir", default=None,
                    help="--repetir del entrenador (p. ej. agente=2); por defecto "
                    "nada")
    ap.add_argument("--tope-total", type=float, default=TOPE_TOTAL)
    ap.add_argument("--fondo", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = parser().parse_args(argv)
    if a.vueltas < 1:
        raise SystemExit("--vueltas va de 1 en adelante")
    datos = candado_gpu.datos()
    nombre = "dflash2_rdsm" + ("_seco" if a.seco else "")
    registro = datos / "t" / f"avance_{nombre}.log"
    al_fondo(registro)
    c = Corrida(a, datos)
    if a.seco and c.salida.exists():
        if c.salida.name != SALIDA_SECO or c.salida.parent != datos / "t":
            raise SystemExit(f"no se borra {c.salida}")
        shutil.rmtree(c.salida)
    c.salida.mkdir(parents=True, exist_ok=True)
    hecho = c.hecha("armar")
    if hecho and (hecho.get("vueltas"), hecho.get("prosa")) != (a.vueltas, a.prosa):
        raise SystemExit(f"{c.salida}: el banco generico es de {hecho.get('vueltas')} "
                         f"vueltas y prosa {hecho.get('prosa')}; seguir con esos o "
                         "empezar en otra carpeta")
    os.environ["VLLM_Q4_LM_HEAD_INT8_DIR"] = str(c.cabeza)
    os.environ["Q4_NUM_SPEC_TOKENS"] = K_BORRADOR
    if not a.seco:
        os.environ[candado_gpu.COLA] = "1"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("SIGTERM"))
    c.panel = Panel("dflash2 rdsm vueltas" + (" seco" if a.seco else ""), registro)
    try:
        c.anotar(f"salida       {c.salida}; modelo {c.modelo}; vigente inicial "
                 f"{c.vigente0}; {a.vueltas} vueltas; regla: {regla(a)}; "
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
