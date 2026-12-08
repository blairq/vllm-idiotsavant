"""Perfil del Qwen4 servido: tiempos por categoria, VRAM, uso de la GPU y host.

    perfil_q4.py [base | mtpN | dflash] [llaves de pruebas_q4] [--fondo]
    perfil_q4.py analizar --nombre NOMBRE [--trazas DIR] [--servidor LOG] [--pisar]
    perfil_q4.py esperas --nombre NOMBRE [--trazas DIR] [--fondo]
    perfil_q4.py kernels --nombre NOMBRE [--traza T] [--rango R] [--fase F]
                         [--lado tronco|fuera|borrador] [--top N]

Una configuracion por corrida: el modo y las mismas llaves que pruebas_q4.py
(``--hc-sk --gemm-juntas --router-sk --ar-moe-i8 --kv-int8``, ``--tap-hc`` con
dflash; ver llaves_q4.py). Todo queda en ``datos/t/perfil/CONFIG/`` (CONFIG = modo y
llaves, como la columna ``modo`` de pruebas.tsv): ``perfil.json``, ``tablas.md``, las
trazas crudas en ``trazas/``, el registro del servidor y el avance.

Con el servidor arriba (profiler de torch, tope ``--carga``):

1. VRAM tras la carga y tras el calentamiento (NVML por placa) y lo que dice el
   registro: pesos, KV reservada (GiB, tokens, bloque de atencion, pagina por capa),
   grafos CUDA, memoria fuera de torch, pico de activaciones; de /metrics los bloques.
2. Uso de la GPU sin profiler: un pedido de ~31 mil tokens de prompt y ``TOKENS_USO``
   de decode, con NVML muestreado cada ``PERIODO_NVML`` s por un hilo del script (uso
   de SM, uso del controlador de memoria como proxy del ancho de banda, potencia,
   reloj y memoria) en ventanas de reposo, prefill y decode.
3. Dos trazas del profiler, de un pedido cada una: largo (~31 mil de prompt, 64 de
   decode: trozos de prefill de 2048 y decode con contexto) y corto (64 de decode).
   Por paso del motor: kernels, us por categoria, lanzamientos desde el host, periodo,
   GPU ocupada y hueco (tiempo del host sin kernels); por capa; con especulacion el
   paso de verificacion y lo de afuera del forward (borrador). Memoria del asignador
   de torch durante cada traza. Analisis en perfil_analisis_q4.py.

``analizar`` rehace las tablas de trazas ya grabadas (solo lee archivos), p. ej. las
del perfil base del 06-12 en ``datos/t/perfil/trazas_base``; sobre una carpeta de
perfil ya hecha (``--pisar``) conserva el commit de la medida y anota el del analisis
en ``analisis``. ``kernels`` lista por kernel (lado, nombre, grid, llamadas y us por
paso) de un perfil ya analizado; la lista entera queda en ``kernels.tsv``.
"""

import argparse
import json
import os
import pathlib
import re
import shutil
import sys
import threading
import time
import urllib.request
from collections import defaultdict

# El vllm es el del arbol desde el que se lanza (el .venv instala el principal):
# llaves_q4.revisar_vllm lo comprueba en la fila vllm.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import candado_gpu  # noqa: E402
import llaves_q4  # noqa: E402
import perfil_analisis_q4 as an  # noqa: E402
from panel_q4 import Panel, al_fondo, bajar, para_archivo  # noqa: E402
from pruebas_q4 import (DOCUMENTO, PEDIDOS, Servidor, levantar,  # noqa: E402
                        prompt_ids, ultimo_error)

TOKENS_DECODE = 64
TOKENS_USO = 512
MINIMO_USO = 256
COPIAS_DOCUMENTO = 22
MINIMO_LARGO = 28_000
PERIODO_NVML = 0.1
MINIMO_MUESTRAS = 5
REPOSO = 3.0
RESTO_MAXIMO_PCT = 2.0
RANGOS = 2


def ordenar(s: Servidor, ruta: str, timeout: float) -> None:
    """POST sin cuerpo a /start_profile o /stop_profile (responden vacio)."""
    pedido = urllib.request.Request(s.url + ruta, data=b"", method="POST")
    urllib.request.urlopen(pedido, timeout=timeout).read()


class Muestreo:
    """Hilo que lee NVML de cada placa cada ``periodo`` s (reloj perf_counter)."""

    def __init__(self, periodo: float = PERIODO_NVML) -> None:
        import pynvml

        self.nv = pynvml
        pynvml.nvmlInit()
        self.placas = [pynvml.nvmlDeviceGetHandleByIndex(i)
                       for i in range(pynvml.nvmlDeviceGetCount())]
        self.periodo = periodo
        self.muestras: list[dict] = []
        self._fin = threading.Event()
        self._hilo = threading.Thread(target=self._correr, daemon=True)

    def _potencia(self, h) -> float | None:
        try:
            return self.nv.nvmlDeviceGetPowerUsage(h) / 1000
        except self.nv.NVMLError:
            return None

    def leer(self) -> list[dict]:
        nv, out = self.nv, []
        t = time.perf_counter()
        for i, h in enumerate(self.placas):
            u = nv.nvmlDeviceGetUtilizationRates(h)
            m = nv.nvmlDeviceGetMemoryInfo(h)
            out.append({"t": t, "placa": i, "uso": u.gpu, "uso_mem": u.memory,
                        "potencia_w": self._potencia(h),
                        "reloj_sm": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                        "usada_mib": m.used // 2**20, "total_mib": m.total // 2**20})
        return out

    def procesos(self) -> list[int]:
        return [len(self.nv.nvmlDeviceGetComputeRunningProcesses(h))
                for h in self.placas]

    def punto(self) -> list[dict]:
        return [{"placa": m["placa"], "usada_mib": m["usada_mib"],
                 "total_mib": m["total_mib"]} for m in self.leer()]

    def _correr(self) -> None:
        while not self._fin.is_set():
            try:
                self.muestras.extend(self.leer())
            except self.nv.NVMLError:
                pass
            self._fin.wait(self.periodo)

    def empezar(self) -> None:
        self._hilo.start()

    def parar(self) -> None:
        self._fin.set()
        self._hilo.join(timeout=5)


def esperar_trazas(dir_trazas: pathlib.Path, antes: set, nombre: str) -> list:
    t0 = time.time()
    nuevas: list[pathlib.Path] = []
    while time.time() - t0 < 300:
        nuevas = sorted(p for p in dir_trazas.rglob("*rank*.json*")
                        if p.is_file() and p not in antes)
        if len(nuevas) >= RANGOS:
            time.sleep(5)
            break
        time.sleep(1)
    if not nuevas:
        raise SystemExit(f"no aparecieron trazas de {nombre} en {dir_trazas}")
    destinos = []
    for p in nuevas:
        destino = p.with_name(f"{nombre}__{p.name}")
        p.rename(destino)
        destinos.append(destino)
    return destinos


def rango_de(ruta: pathlib.Path) -> str:
    m = re.search(r"rank(\d+)", ruta.name)
    return f"rango{m.group(1)}" if m else ruta.name


def kernels_de(ruta: pathlib.Path) -> dict:
    """Por kernel: llamadas, us y la ficha de la primera llamada (grid, block,
    registros, memoria compartida, ocupacion)."""
    out: dict[str, dict] = {}
    for e in an.leer_traza(ruta).get("traceEvents", []):
        if not an.es_gpu(e):
            continue
        k = out.get(e["name"])
        if k is None:
            a = e.get("args", {})
            k = out[e["name"]] = {
                "categoria": an.categoria(e["name"]), "llamadas": 0, "us": 0.0,
                "grid": a.get("grid"), "block": a.get("block"),
                "registros": a.get("registers per thread"),
                "memoria_compartida": a.get("shared memory"),
                "ocupacion_estimada": a.get("est. achieved occupancy %")}
        k["llamadas"] += 1
        k["us"] += float(e["dur"])
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["us"]))


def config_triton(nombres: set[str]) -> dict[str, list]:
    """warps, etapas y memoria compartida de los kernels Triton de la traza."""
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
            out[m["name"]].append({k: m.get(k)
                                   for k in ("num_warps", "num_stages", "shared")})
    return dict(out)


def analizar_trazas(dir_trazas: pathlib.Path, config_modelo: dict | None,
                    panel: Panel | None = None, especulativo: bool = False) -> dict:
    """Analiza las trazas ``largo__*`` y ``corto__*`` de cada rango y valida."""
    salida: dict = {}
    for nombre in ("largo", "corto"):
        archivos = sorted(dir_trazas.glob(f"{nombre}__*rank*.json*"))
        if not archivos:
            continue
        salida[nombre] = {}
        for ruta in archivos:
            r = an.analizar_traza(ruta, config_modelo, especulativo)
            r["kernels"] = kernels_de(ruta)
            salida[nombre][rango_de(ruta)] = r
            if panel is not None:
                panel.anotar(fila_traza(nombre, rango_de(ruta), r, len(archivos)))
    return salida


def fila_traza(nombre: str, rango: str, r: dict, rangos: int) -> str:
    """Fila del panel de una traza: pasos por fase, 40 capas por paso, resto."""
    partes, bien = [], rangos == RANGOS and r["control"]["pasos"] > 0
    for f, v in r["fases"].items():
        con40 = v["pasos_con_40_capas"]
        resto = v["categorias"].get(an.RESTO, {}).get("pct", 0.0)
        bien = bien and con40 == v["pasos"] and resto <= RESTO_MAXIMO_PCT
        partes.append(f"{f} {v['pasos']} pasos de {v['tokens_por_paso']:.0f} tok, "
                      f"40 capas en {con40}/{v['pasos']}, "
                      f"{v['us_kernels_por_paso'] / 1000:.2f} ms, resto {resto:.1f}%")
    return (f"{nombre} {rango}: {'ok ' if bien else 'MAL'} " + "; ".join(partes)
            + f" ({rangos} rangos)")


def tablas(salida: dict) -> str:
    """tablas.md: decode/verificacion, prefill, VRAM, uso de la GPU."""
    analisis = salida.get("analisis", {})
    partes = [f"# Perfil {salida.get('configuracion', '?')} ({salida.get('fecha')})\n",
              f"Medido con el commit {salida.get('commit') or '?'}, sucio "
              f"{salida.get('sucio', '?')} (1 = arbol con cambios sin commitear: no "
              "cuenta como medido). Analizado con el commit "
              f"{analisis.get('commit') or '?'} (sucio {analisis.get('sucio', '?')}) "
              f"el {analisis.get('fecha', '?')}.\n"]
    trazas = salida.get("trazas", {})
    titulos = (("corto", "sin contexto"), ("largo", "con ~31 mil de contexto"))
    for nombre, titulo in titulos:
        rangos = trazas.get(nombre, {})
        if not rangos:
            continue
        r0 = rangos[sorted(rangos)[0]]
        for fase in ("decode", "verificacion", "mixto", "prefill"):
            if fase not in r0["fases"] or (fase == "prefill" and nombre == "corto"):
                continue
            otros = {k: v["fases"][fase] for k, v in sorted(rangos.items())[1:]
                     if fase in v["fases"]}
            etiqueta = "trozo de prefill" if fase == "prefill" else f"paso de {fase}"
            partes.append(an.tabla_fase(f"{etiqueta.capitalize()} {titulo} "
                                        f"({sorted(rangos)[0]})", r0["fases"][fase],
                                        otros))
            if fase == "prefill":
                partes.append(an.tabla_trozos(
                    f"Prefill {titulo}, trozo por trozo ({sorted(rangos)[0]})",
                    r0["fases"][fase].get("trozos", [])))
    if "memoria" in salida:
        partes.append(an.tabla_memoria(salida["memoria"]))
    if salida.get("uso"):
        partes.append(an.tabla_uso(salida["uso"]))
    return "\n".join(partes)


def estado_analisis() -> dict:
    """Commit con el que se analiza (el de la medida queda en ``commit``)."""
    c = llaves_q4.estado_codigo()
    return {"fecha": time.strftime("%F %T"), "commit": c["commit"],
            "sucio": c["sucio"], "script": "perfil_analisis_q4.py"}


def escribir(destino: pathlib.Path, salida: dict) -> None:
    (destino / "perfil.json").write_text(json.dumps(salida, ensure_ascii=False,
                                                    indent=1))
    (destino / "tablas.md").write_text(tablas(salida))
    n = an.escribir_kernels(destino / "kernels.tsv", salida.get("trazas", {}))
    print(f"tablas en {destino / 'tablas.md'}, {n} filas en kernels.tsv")


def analizar(a: argparse.Namespace, datos: pathlib.Path) -> None:
    """Rehace perfil.json, tablas.md y kernels.tsv de trazas ya grabadas (sin GPU).

    Si la carpeta ya tiene un perfil.json (``--pisar``), se conserva lo de la corrida
    (commit y sucio de la medida, pedidos, uso de la GPU, VRAM, /metrics) y se rehace
    lo que sale de las trazas y del registro; el commit del analisis va aparte."""
    destino = datos / "t" / "perfil" / para_archivo(a.nombre)
    dir_trazas = pathlib.Path(a.trazas) if a.trazas else destino / "trazas"
    servidor = pathlib.Path(a.servidor) if a.servidor else destino / "servidor.log"
    previo = destino / "perfil.json"
    if previo.exists() and not a.pisar:
        raise SystemExit(f"{previo} ya existe: --pisar para rehacerlo")
    destino.mkdir(parents=True, exist_ok=True)
    cfg = llaves_q4.config_servido(datos, llaves_q4.modelo_pedido(a, datos))
    salida: dict = json.loads(previo.read_text()) if previo.exists() else {
        "fecha": time.strftime("%F %T"), "configuracion": a.nombre,
        "modo": a.nombre.split("+")[0]}
    salida["trazas_de"] = str(dir_trazas)
    salida["analisis"] = estado_analisis()
    especulativo = salida.get("modo", a.nombre.split("+")[0]) != "base"
    salida["trazas"] = analizar_trazas(dir_trazas, cfg, especulativo=especulativo)
    for nombre, rangos in salida["trazas"].items():
        for rango, r in rangos.items():
            print(fila_traza(nombre, rango, r, len(rangos)))
    if servidor.exists():
        reg = an.memoria_del_registro(servidor.read_text(errors="replace"))
        mem = salida.setdefault("memoria", {})
        if "borrador_gib" in mem.get("registro", {}):
            reg["borrador_gib"] = mem["registro"]["borrador_gib"]
        mem["registro"] = reg
        mem["bytes_por_token"] = an.bytes_por_token(reg, mem.get("cache", {}))
        mem["torch"] = {f"{n} {k}": v["memoria_torch"]
                        for n, rs in salida["trazas"].items() for k, v in rs.items()}
    escribir(destino, salida)


def fila_esperas(nombre: str, rango: str, fase: str, r: dict, con_pilas: bool) -> str:
    """Fila del panel de las esperas del host de una fase."""
    bien = r["pasos"] > 0 and r["host_mediana_us"] is not None
    g = r["grupos"][0] if r["grupos"] else None
    mayor = (f"; mayor {g['lado']} {g['llamada']} {g['llamadas_por_paso']:.1f} por "
             f"paso, {g['us_por_paso']:.0f} us, en {g['donde']}") if g else ""
    return (f"esperas {nombre} {rango} {fase}: {'ok ' if bien else 'MAL'} "
            f"{r['pasos']} pasos, host {an._n(r['host_mediana_us'])} us de "
            f"{an._n(r['periodo_mediana_us'])}; esperas adentro "
            f"{an._n(r['espera_adentro_mediana_us'])} us, entre pasos "
            f"{an._n(r['espera_entre_mediana_us'])} us"
            f"{'' if con_pilas else ' (sin pilas)'}{mayor}")


def esperas(a: argparse.Namespace, datos: pathlib.Path) -> None:
    """Esperas del host por paso (solo lee las trazas): ``esperas.md`` en el perfil.

    Con un perfil grabado con ``--pilas`` cada espera trae el archivo:linea de vLLM
    que la hace; sin pilas, solo la llamada y cuanto dura."""
    destino = datos / "t" / "perfil" / para_archivo(a.nombre)
    dir_trazas = pathlib.Path(a.trazas) if a.trazas else destino / "trazas"
    avance = destino / f"avance_esperas_{para_archivo(a.nombre)}.log"
    if a.fondo:
        al_fondo(avance)
    panel = Panel(f"esperas-{a.nombre}", avance)
    partes = [f"# Esperas del host: {a.nombre}\n",
              f"Trazas de {dir_trazas}; analizado con el commit "
              f"{estado_analisis()['commit']} el {time.strftime('%F %T')}.\n"]
    hechas = 0
    for nombre in ("corto", "largo"):
        for ruta in sorted(dir_trazas.glob(f"{nombre}__*rank*.json*")):
            panel.etapa(f"esperas {nombre} {rango_de(ruta)}", 600)
            e = an.esperas_de_traza(an.leer_traza(ruta))
            for fase, r in an.resumir_esperas(e["pasos"]).items():
                if fase == "prefill" and nombre == "corto":
                    continue
                panel.anotar(fila_esperas(nombre, rango_de(ruta), fase, r,
                                          e["con_pilas"]))
                partes.append(an.tabla_esperas(
                    f"{fase} {nombre} {rango_de(ruta)}", r))
                hechas += 1
    if not hechas:
        panel.anotar(f"esperas      MAL sin trazas en {dir_trazas}")
    (destino / "esperas.md").write_text("\n".join(partes))
    panel.anotar(f"esperas en {destino / 'esperas.md'}")
    panel.cerrar()


def kernels(a: argparse.Namespace, datos: pathlib.Path) -> None:
    """Kernels por paso de un perfil ya analizado (de perfil.json), filtrados."""
    carpeta = datos / "t" / "perfil" / para_archivo(a.nombre)
    perfil = json.loads((carpeta / "perfil.json").read_text())
    filas = [f for f in an.filas_kernels(perfil.get("trazas", {}))
             if (a.traza in (None, f["traza"])) and (a.rango in (None, f["rango"]))
             and (a.fase in (None, f["fase"])) and (a.lado in (None, f["lado"]))]
    filas.sort(key=lambda f: -f["us_por_paso"])
    print("\t".join(an.COLUMNAS_KERNELS))
    for f in filas[:a.top]:
        print("\t".join(f"{f[c]:.2f}" if isinstance(f[c], float) else str(f[c])
                        for c in an.COLUMNAS_KERNELS))


def revisar_memoria(panel: Panel, reg: dict, cache: dict, puntos: list) -> None:
    claves = ("pesos_gib", "kv_gib", "kv_tokens", "bloque_atencion")
    faltan = [k for k in claves if k not in reg]
    bien = not faltan and len(puntos) == RANGOS
    placas = " | ".join(f"{p['placa']}: {p['usada_mib']}/{p['total_mib']} MiB"
                        for p in puntos)
    panel.anotar(f"memoria      {'ok ' if bien else 'MAL'} tras la carga {placas}; "
                 f"pesos {reg.get('pesos_gib', '?')} GiB, KV {reg.get('kv_gib', '?')}"
                 f" GiB = {reg.get('kv_tokens', '?')} tokens, bloque "
                 f"{reg.get('bloque_atencion', '?')}, grafos "
                 f"{reg.get('grafos_real_gib', '?')} GiB, fuera de torch "
                 f"{reg.get('no_torch_gib', '?')} GiB"
                 + (f"; faltan {faltan}" if faltan else ""))
    b = an.bytes_por_token(reg, cache)
    panel.anotar(f"cache        {'ok ' if cache.get('num_gpu_blocks') else 'MAL'} "
                 f"/metrics: {cache.get('num_gpu_blocks', '?')} bloques; bloque de "
                 f"atencion de los workers {reg.get('bloque_atencion', '?')} tokens; "
                 f"pagina por capa {b.get('pagina_bytes', '?')} B "
                 f"({b.get('pagina_fuente', 'sin dato')}); KV "
                 f"{cache.get('cache_dtype', '?')}")


def medir_uso(s: Servidor, panel: Panel, ids: list[int]) -> tuple:
    """Pedido largo sin profiler; ventanas de prefill y decode para NVML."""
    panel.etapa("uso de la GPU: reposo", 30)
    t_reposo = time.perf_counter()
    time.sleep(REPOSO)
    ventanas = {"reposo": (t_reposo, time.perf_counter())}
    panel.etapa("uso de la GPU: pedido largo", 120)
    t0 = time.perf_counter()
    r = s.generar("uso", ids, TOKENS_USO, t0 + 110)
    t1 = time.perf_counter()
    if not r["pp"] or not r["tg"]:
        raise SystemExit("el pedido de uso no dio pp ni tg")
    t_primero = t0 + r["prompt"] / r["pp"]
    ventanas["prefill"] = (t0, t_primero)
    ventanas["decode"] = (t_primero, t1)
    return r, ventanas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", nargs="?", default="base",
                    help="base | mtpN | dflash; analizar (trazas ya grabadas) o "
                         "kernels (lista por kernel de un perfil ya analizado) o "
                         "esperas (esperas del host por paso, de las trazas)")
    ap.add_argument("--url", default="http://localhost:8010")
    ap.add_argument("--carga", type=float, default=420, help="tope para levantar (s)")
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    ap.add_argument("--trazas", help="analizar: carpeta con largo__* y corto__* "
                                     "(por defecto NOMBRE/trazas)")
    ap.add_argument("--servidor", help="analizar: registro del servidor de esas trazas "
                                       "(por defecto NOMBRE/servidor.log)")
    ap.add_argument("--nombre", help="analizar, kernels: carpeta en datos/t/perfil")
    ap.add_argument("--pisar", action="store_true", help="analizar: rehacer")
    ap.add_argument("--traza", help="kernels: largo | corto")
    ap.add_argument("--rango", help="kernels: rango0 | rango1")
    ap.add_argument("--fase", help="kernels: decode | verificacion | prefill | mixto")
    ap.add_argument("--lado", help="kernels: tronco | fuera | borrador")
    ap.add_argument("--top", type=int, default=40, help="kernels: cuantos")
    ap.add_argument("--pilas", action="store_true",
                    help="grabar las pilas de Python en las trazas (para "
                         "'esperas'; el host va mas lento: sus tiempos no valen "
                         "como medida; la carpeta suma +pilas)")
    llaves_q4.agregar(ap, con_borrador=True)
    a = ap.parse_args()
    llaves_q4.aplicar_candidata(a)
    datos = candado_gpu.datos()
    if a.modo in ("analizar", "kernels", "esperas"):
        if not a.nombre:
            raise SystemExit(f"{a.modo} pide --nombre")
        {"analizar": analizar, "kernels": kernels,
         "esperas": esperas}[a.modo](a, datos)
        return

    config = llaves_q4.configuracion(a) + ("+pilas" if a.pilas else "")
    trabajo = datos / "t" / "perfil" / para_archivo(config)
    trabajo.mkdir(parents=True, exist_ok=True)
    avance = trabajo / f"avance_{para_archivo(config)}.log"
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    al_fondo(avance)
    panel = Panel(f"perfil-{config}", avance)
    codigo = llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    llaves_q4.revisar_vllm(panel)
    if candado_gpu.tomar_en_panel(panel, f"perfil_q4 {config}",
                                  candado_gpu.espera_de_cola()):
        codigo = llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    llaves_q4.prender(a, ya_arriba=False, datos=datos)
    dir_trazas = trabajo / "trazas"
    shutil.rmtree(dir_trazas, ignore_errors=True)
    dir_trazas.mkdir()
    panel.etapa("cargando el tokenizer", None)
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(datos / "q4-tok-oficial", trust_remote_code=True)
    texto = "\n\n".join([DOCUMENTO] * COPIAS_DOCUMENTO)
    largo = prompt_ids(tk, texto + "\n---\n\n" + PEDIDOS["prosa"])
    uso = prompt_ids(tk, texto + "\n---\n\n" + PEDIDOS["codigo"])
    corto = prompt_ids(tk, "Contá en una frase qué es un tren.")
    if min(len(largo), len(uso)) < MINIMO_LARGO:
        panel.anotar(f"prompts      MAL largo {len(largo)}, uso {len(uso)} tokens "
                     f"(min {MINIMO_LARGO})")
        panel.cerrar()
        raise SystemExit("prompt largo corto: ver COPIAS_DOCUMENTO")
    panel.anotar(f"prompts      ok  largo {len(largo)}, uso {len(uso)} tokens "
                 f"(min {MINIMO_LARGO}), corto {len(corto)}")
    from pruebas_q4 import borrador_pedido

    borrador = borrador_pedido(a, datos)
    if borrador is not None:
        os.environ["BORRADOR"] = str(borrador)
        panel.anotar(f"borrador     {borrador} (tap_hc={a.tap_hc or 'el del config'})")

    s = Servidor(a.url, panel)
    if s.arriba():
        raise SystemExit(f"ya hay un servidor en {a.url}: bajarlo antes de perfilar")
    mu = Muestreo()
    ocupadas = mu.procesos()
    panel.anotar(f"placas       {'ok ' if not any(ocupadas) else 'MAL'} procesos de "
                 f"computo por placa {ocupadas}")
    if any(ocupadas):
        panel.cerrar()
        raise SystemExit(f"placas ocupadas {ocupadas}: no se arranca")
    llaves_q4.revisar_ram(panel)
    perfil = json.dumps({"profiler": "torch", "torch_profiler_dir": str(dir_trazas),
                         "torch_profiler_with_stack": a.pilas,
                         "torch_profiler_record_shapes": True,
                         "torch_profiler_with_memory": True})
    registro = trabajo / "servidor.log"
    salida: dict = {"fecha": time.strftime("%F %T"), "configuracion": config,
                    "commit": codigo["commit"], "sucio": codigo["sucio"],
                    "cambios_sin_commitear": codigo["cambios"],
                    "modo": a.modo, "llaves": [ll.variable for ll in
                                               llaves_q4.prendidas(a)],
                    "tap_hc": a.tap_hc}
    cfg = llaves_q4.config_servido(datos, llaves_q4.modelo_pedido(a, datos))
    mu.empezar()
    t_arranque = time.perf_counter()
    proc = None
    try:
        proc = levantar(a.modo, registro, s, a.carga, ("--profiler-config", perfil))
        ventanas = {"arranque": (t_arranque, time.perf_counter())}
        import pruebas_q4

        llaves_q4.revisar(a, vars(pruebas_q4), registro, panel, datos)
        texto_reg = registro.read_text(errors="replace")
        reg = an.memoria_del_registro(texto_reg)
        base = datos / "t" / "perfil" / para_archivo(config.replace(
            a.modo, "base", 1).split("+tap_")[0]) / "perfil.json"
        if a.modo != "base" and base.exists() and "pesos_gib" in reg:
            pesos_base = json.loads(base.read_text()).get("memoria", {}).get(
                "registro", {}).get("pesos_gib")
            if pesos_base:
                reg["borrador_gib"] = round(reg["pesos_gib"] - pesos_base, 2)
        metricas = urllib.request.urlopen(s.url + "/metrics", timeout=10)
        cache = an.info_cache(metricas.read().decode())
        puntos = {"tras la carga": mu.punto()}
        revisar_memoria(panel, reg, cache, puntos["tras la carga"])
        panel.etapa("calentando", 120)
        s.generar("calentamiento", corto, 16, time.perf_counter() + 60)
        s.generar("calentamiento largo", largo, 8, time.perf_counter() + 100)
        puntos["tras el calentamiento"] = mu.punto()
        r_uso, v_uso = medir_uso(s, panel, uso)
        ventanas.update(v_uso)
        resumen_uso = an.resumir_muestras(mu.muestras, ventanas)
        n_min = min((v["muestras"] for w in ("prefill", "decode")
                     for v in resumen_uso.get(w, {}).values()), default=0)
        placas_uso = min(len(resumen_uso.get(w, {})) for w in ("prefill", "decode"))
        bien = (r_uso["generados"] >= MINIMO_USO and n_min >= MINIMO_MUESTRAS
                and placas_uso == RANGOS)
        dec = resumen_uso.get("decode", {})
        panel.anotar(
            f"uso GPU      {'ok ' if bien else 'MAL'} {r_uso['prompt']} de prompt, "
            f"{r_uso['generados']} generados (min {MINIMO_USO}), pp "
            f"{r_uso['pp']:.0f} tok/s, tg {r_uso['tg']:.1f} tok/s; min {n_min} "
            f"muestras por ventana; decode uso "
            + " / ".join(f"{v['uso_gpu_medio']:.0f}% mem {v['uso_memoria_medio']:.0f}%"
                         f" {v['potencia_media_w'] or 0:.0f} W"
                         for v in dec.values()))
        salida["pedido_uso"] = {k: r_uso[k] for k in ("prompt", "generados", "pp",
                                                      "tg")}
        for nombre, ids in (("largo", largo), ("corto", corto)):
            antes = {p for p in dir_trazas.rglob("*") if p.is_file()}
            panel.etapa(f"perfil {nombre}", 180)
            t0 = time.perf_counter()
            ordenar(s, "/start_profile", 60)
            r = s.generar(nombre, ids, TOKENS_DECODE, time.perf_counter() + 150)
            ordenar(s, "/stop_profile", 300)
            ventanas[f"traza {nombre}"] = (t0, time.perf_counter())
            panel.anotar(f"{nombre}: {r['prompt']} de prompt, {r['generados']} "
                         f"generados (min {TOKENS_DECODE}), pp {r['pp'] or 0:.0f} "
                         f"tok/s, tg {r['tg'] or 0:.1f} tok/s (con profiler)")
            if r["generados"] < TOKENS_DECODE:
                panel.anotar(f"{nombre}       MAL generados {r['generados']} de "
                             f"{TOKENS_DECODE}")
            panel.etapa(f"esperando las trazas de {nombre}", 300)
            esperar_trazas(dir_trazas, antes, nombre)
            salida[f"pedido_{nombre}"] = {k: r[k] for k in ("prompt", "generados",
                                                            "pp", "tg")}
        puntos["al terminar"] = mu.punto()
        mu.parar()
        salida["uso"] = an.resumir_muestras(mu.muestras, ventanas)
        for w in ("prefill", "decode"):
            for placa, v in salida["uso"].get(w, {}).items():
                puntos.setdefault(f"max en {w}", []).append(
                    {"placa": int(placa), "usada_mib": v["memoria_usada_max_mib"],
                     "total_mib": puntos["tras la carga"][int(placa)]["total_mib"]})
        panel.etapa("analizando las trazas", 600)
        salida["analisis"] = estado_analisis()
        salida["trazas"] = analizar_trazas(dir_trazas, cfg, panel,
                                           especulativo=a.modo != "base")
        salida["memoria"] = {
            "puntos": puntos, "registro": reg, "cache": cache,
            "bytes_por_token": an.bytes_por_token(reg, cache),
            "torch": {f"{n} {k}": v["memoria_torch"]
                      for n, rs in salida["trazas"].items() for k, v in rs.items()}}
        nombres = {k for rs in salida["trazas"].values() for r in rs.values()
                   for k in r["kernels"]}
        salida["triton"] = config_triton(nombres)
    except BaseException as e:
        motivo = (str(e).strip().splitlines() or [type(e).__name__])[0]
        panel.anotar(f"fallo        MAL {motivo[:120]} | servidor: "
                     f"{ultimo_error(registro)}")
        raise
    finally:
        mu.parar()
        if proc is not None:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)
        if "trazas" in salida:
            escribir(trabajo, salida)
        else:
            (trabajo / "perfil.json").write_text(json.dumps(
                salida, ensure_ascii=False, indent=1))
        panel.anotar(f"resumen en {trabajo / 'perfil.json'}, tablas.md y kernels.tsv")
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
