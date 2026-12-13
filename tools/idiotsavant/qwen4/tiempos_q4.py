"""Tiempos aislados de los kernels del Qwen4, con el commit con que se midieron.

    tiempos_q4.py [--solo FUENTE ...] [--exigir-limpio] [--fondo]

Corre, uno por vez y con su tope, las mediciones que ya existen (pruebas de la placa
con ``-s`` y benchmarks), lee de su salida los numeros y deja una fila por kernel y
configuracion en ``datos/t/tiempos/tiempos.tsv`` (columnas ``commit`` y ``sucio``).
Fuentes (``FUENTES``):

- hc: ``test_hc_q4.py::test_umbral_de_filas`` (SK-41bf, SK-41bfm y SK-40bbf contra el
  fork, 1 a 2048 filas, en frio y en tibio) y ``test_prefetch_l2`` (experimento de pedir
  a la L2 los pesos del kernel siguiente)
- hc_i8: ``test_sk53.py::test_tiempos`` (lectura de la HC int8, SK-53 + SK-54, 1 a 4
  filas, en frio y en tibio, contra el camino de hoy y contra SK-52bf + SK-41bfm)
- hc_a8: ``test_sk81.py::test_sk81_tiempos`` (lectura con entrada entera, SK-81, con
  1, 2, 4, 8 y 16 filas contra SK-55 con 1 y el camino bf16 con mas, frio y tibio)
- moe: ``test_moe_q4.py::test_lanzamientos_y_us`` (router y capa MoE, T = 1)
- gemm: ``test_gemm_juntas_q4.py::test_tiempos_una_fila`` (GDN y QSA juntas, 1 fila)
- sk43bf: ``test_sk43bf.py::test_tiempo_por_fase`` (M = 1, 9 y 36)
- ar: ``benchmarks/kernels/benchmark_ar_q4.py`` (suma entre placas, dos GPU)
- ple: ``benchmarks/kernels/benchmark_ple_q4.py --gib 1`` (SK-51 contra el fork)
- sk45: ``sk45_tiempo.py`` (sk44, sk45, sk46 y sk47; lee su ``tiempo.json``)
- a8: ``test_a8_q4.py::test_tiempos_una_fila`` (SK-42bf, SK-42bfr, SK-23bf, Marlin
  W4A8 en tres formas y el MoE A8, T = 1, cada uno contra lo que reemplaza)
- sk60: ``test_sk60.py::test_tiempos`` (SK-60 de VLLM_Q4_GEMV contra SK-42bf + Marlin
  W4A8, 1, 2, 4, 8 y 16 filas, tres formas por placa)
- sk61: ``test_sk61bf.py::test_tiempos`` (SK-61bf de VLLM_Q4_QSA_SIG contra
  Inductor ``a * sigmoid(g)`` + SK-42bf, 1, 2, 4 y 8 filas)

Cada proceso corre dentro de ``systemd-run --scope`` con 16 GB de
tope de memoria. Antes de empezar: fila ``codigo`` (``--exigir-limpio``: arbol sucio
es MAL y no corre) y ningun proceso de computo en las placas (si hay, MAL y no corre).
Cada fila: ``ok`` si la fuente termino bien y el numero es positivo; ``MAL`` si la
fuente fallo (por ejemplo una asercion de la prueba) o dio menos filas de las
esperadas. Las salidas crudas quedan en ``datos/t/tiempos/salida_FUENTE.log``.
"""

import argparse
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time

# El vllm es el del arbol desde el que se lanza (el .venv instala el principal):
# llaves_q4.revisar_vllm lo comprueba en la fila vllm.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import candado_gpu  # noqa: E402
import llaves_q4  # noqa: E402
from panel_q4 import Panel, al_fondo, bajar, mmss, ultima_linea  # noqa: E402

AQUI = pathlib.Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
SALIDA = candado_gpu.datos() / "t" / "tiempos"
TOPE = 600
CAJA = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G",
        "-p", "MemorySwapMax=0"]
COLUMNAS = ["fecha", "commit", "sucio", "fuente", "kernel", "config", "us",
            "referencia", "us_referencia", "estado", "nota"]
NUM = r"([\d.]+)"


def _pytest(*nodos: str) -> list[str]:
    return [sys.executable, "-m", "pytest", "-q", "-s",
            "--confcutdir=tests/idiotsavant",
            "-p", "no:cacheprovider", *(f"tests/idiotsavant/{n}" for n in nodos)]


def leer_hc(texto: str) -> list[dict]:
    """test_umbral_de_filas: una fila por kernel, filas y frio/tibio contra el fork
    (``filas N KERNEL frio X us tibio Y us | REF frio X us tibio Y us``); y
    test_prefetch_l2: una fila por caso del experimento
    (``prefetch_l2 CASO frio X us por lectura``)."""
    filas = []
    for m in re.finditer(rf"^filas\s+(\d+)\s+(\S+)\s+frio\s+{NUM} us\s+tibio\s+{NUM} "
                         rf"us\s+\|\s+(\S+)\s+frio\s+{NUM} us\s+tibio\s+{NUM} us",
                         texto, re.M):
        n, kernel, ref = m.group(1), m.group(2), m.group(5)
        for estado, us, us_ref in (("frio", m.group(3), m.group(6)),
                                   ("tibio", m.group(4), m.group(7))):
            filas.append({"kernel": kernel, "config": f"{n} filas {estado}", "us": us,
                          "referencia": f"fork {ref}", "us_referencia": us_ref})
    for m in re.finditer(rf"^prefetch_l2\s+(.+?)\s+frio\s+{NUM} us por lectura",
                         texto, re.M):
        filas.append({"kernel": "lectura HC 1 fila (lab prefetch L2)",
                      "config": f"{m.group(1)} frio", "us": m.group(2),
                      "nota": "experimento, no se sirve"})
    return filas


def leer_hc_i8(texto: str) -> list[dict]:
    """test_sk53.py::test_tiempos: la lectura int8 (SK-53 + SK-54) en frio y en tibio
    contra el camino de hoy y contra SK-52bf + SK-41bfm, por filas
    (``lectura_i8 filas N SK-53+SK-54 frio X us tibio Y us | REF frio X us tibio Y us``),
    y cada kernel solo (``lectura_i8 filas N SK-5x solo frio X us tibio Y us``)."""
    filas = []
    for m in re.finditer(rf"^lectura_i8 filas (\d+) (\S+) frio {NUM} us tibio {NUM} us"
                         rf" \| (\S+) frio {NUM} us tibio {NUM} us", texto, re.M):
        n, kernel, ref = m.group(1), m.group(2), m.group(5)
        for estado, us, us_ref in (("frio", m.group(3), m.group(6)),
                                   ("tibio", m.group(4), m.group(7))):
            filas.append({"kernel": f"lectura HC int8 {kernel}",
                          "config": f"{n} filas {estado}", "us": us,
                          "referencia": ref, "us_referencia": us_ref})
    for m in re.finditer(rf"^lectura_i8 filas (\d+) (\S+) solo frio {NUM} us tibio "
                         rf"{NUM} us", texto, re.M):
        for estado, us in (("frio", m.group(3)), ("tibio", m.group(4))):
            filas.append({"kernel": f"{m.group(2)} solo",
                          "config": f"{m.group(1)} filas {estado}", "us": us})
    # test_sk55_tiempos: ``lectura_i8 filas 1 KERNEL frio X us tibio Y us`` (SK-55 y sus
    # builds de medida, y los dos caminos de referencia)
    for m in re.finditer(rf"^lectura_i8 filas (\d+) (\S+) frio {NUM} us tibio {NUM} us$",
                         texto, re.M):
        for estado, us in (("frio", m.group(3)), ("tibio", m.group(4))):
            filas.append({"kernel": f"lectura HC int8 {m.group(2)}",
                          "config": f"{m.group(1)} filas {estado}", "us": us})
    return filas


def leer_moe(texto: str) -> list[dict]:
    return [{"kernel": f"moe_q4 {m.group(1).strip()}", "config": "T=1",
             "us": m.group(5), "referencia": "fork", "us_referencia": m.group(3),
             "nota": f"lanzamientos {m.group(4)} (fork {m.group(2)})"}
            for m in re.finditer(rf"^(\S.*?)\s+fork\s+(\d+) lanzamientos\s+{NUM} us \| "
                                 rf"moe_q4\s+(\d+) lanzamientos\s+{NUM} us", texto,
                                 re.M)]


def leer_gemm(texto: str) -> list[dict]:
    return [{"kernel": f"gemm juntas {m.group(1)}", "config": "1 fila",
             "us": m.group(5), "referencia": "las dos separadas",
             "us_referencia": m.group(4),
             "nota": f"grande {m.group(2)}, chica {m.group(3)}, juntar "
                     f"{m.group(6)} ms por capa"}
            for m in re.finditer(rf"^(\w+), 1 fila, us por paso: grande {NUM}, chica "
                                 rf"{NUM}, las dos {NUM}, juntas {NUM}; juntar: {NUM} "
                                 r"ms por capa", texto, re.M)]


def leer_sk43bf(texto: str) -> list[dict]:
    return [{"kernel": "sk43bf", "config": f"M={m.group(1)}", "us": m.group(4),
             "nota": f"fase 1 {m.group(2)} us, hasta 2 {m.group(3)} us"}
            for m in re.finditer(rf"M\s+(\d+): fase 1\s+{NUM} us, hasta 2\s+{NUM}, "
                                 rf"completo\s+{NUM}", texto)]


def leer_ar(texto: str) -> list[dict]:
    lineas = texto.splitlines()
    cab = next((ln.split() for ln in lineas if ln.split()[:2] == ["filas", "modo"]),
               None)
    if cab is None:
        return []
    cols = cab[2:cab.index("(us")] if "(us" in cab else cab[2:]
    filas = []
    for ln in lineas:
        p = ln.split()
        if len(p) != 2 + len(cols) or not p[0].isdigit() or p[1] not in ("grafo",
                                                                          "eager"):
            continue
        valores = dict(zip(cols, p[2:]))
        for c, v in valores.items():
            if v == "-":
                continue
            filas.append({"kernel": c, "config": f"{p[0]} filas x 2048 {p[1]}",
                          "us": v, "referencia": "nccl_ar" if c != "nccl_ar" else "",
                          "us_referencia": valores.get("nccl_ar", "")
                          if c != "nccl_ar" else ""})
    return filas


def leer_ple(texto: str) -> list[dict]:
    if not re.search(r"filas\s+fork µs\s+sk51 µs", texto):
        return []
    return [{"kernel": "sk51", "config": f"{m.group(1)} filas", "us": m.group(3),
             "referencia": "fork", "us_referencia": m.group(2)}
            for m in re.finditer(rf"^\s*(\d+)\s+{NUM}\s+{NUM}\s*$", texto, re.M)]


def leer_sk45(texto: str) -> list[dict]:
    try:
        res = json.loads(texto)
    except ValueError:
        return []
    filas = []
    for clave, v in res.items():
        if not isinstance(v, dict) or "us_mediana" not in v:
            continue
        nombre, _, regimen = clave.rpartition(" ")
        filas.append({"kernel": nombre, "config": f"KV {regimen}",
                      "us": f"{v['us_mediana']:.2f}",
                      "nota": f"minimo {v['us_min']:.2f} us, mediana por lanzamiento"})
    return filas


def leer_a8(texto: str) -> list[dict]:
    return [{"kernel": m.group(1), "config": m.group(2), "us": m.group(3),
             "referencia": m.group(4), "us_referencia": m.group(5)}
            for m in re.finditer(rf"^A8 tiempo T=1: (.+?) \| (.+?) \| us {NUM} \| "
                                 rf"(.+?) us {NUM}$", texto, re.M)]


def leer_sk60(texto: str) -> list[dict]:
    return [{"kernel": f"sk60 T={m.group(1)}", "config": m.group(2), "us": m.group(3),
             "referencia": "sk42bf + marlin", "us_referencia": m.group(4)}
            for m in re.finditer(rf"^SK60 tiempo T=(\d+): (.+?) \| us {NUM} \| "
                                 rf"sk42bf \+ marlin us {NUM}$", texto, re.M)]


def leer_sk61(texto: str) -> list[dict]:
    return [{"kernel": f"sk61bf T={m.group(1)}", "config": "compuerta + int8 2048",
             "us": m.group(2), "referencia": "inductor sigmoide + sk42bf",
             "us_referencia": m.group(3), "nota": f"sk42bf solo {m.group(4)} us"}
            for m in re.finditer(rf"^sk61 T=(\d+): SK-61bf {NUM} us \| Inductor \+ "
                                 rf"SK-42bf {NUM} us \| SK-42bf solo {NUM} us$",
                                 texto, re.M)]


def leer_moe8(texto: str) -> list[dict]:
    return [{"kernel": f"moe8 T={m.group(1)}",
             "config": f"2 marlin moe w4a8 + sk23bf, {m.group(4)} expertos",
             "us": m.group(3), "referencia": "moe a8 entero",
             "us_referencia": m.group(2),
             "nota": f"filas iguales {m.group(5)} us ({m.group(6)} expertos)"}
            for m in re.finditer(rf"^moe8 T=(\d+): nucleo {NUM} us \| marlin {NUM} us "
                                 rf"\((\d+) expertos\) \| marlin filas iguales {NUM} us "
                                 rf"\((\d+) expertos\)$", texto, re.M)]


# nombre: (comando, lector, filas esperadas, archivo con el resultado si no es la
# salida, tope en s)
FUENTES = {
    # 8 cantidades de filas x (sk41bf, sk41bfm, sk40bbf) x (frio, tibio) + 7 casos del
    # experimento de prefetch a la L2.
    "hc": (_pytest("test_hc_q4.py::test_umbral_de_filas",
                   "test_hc_q4.py::test_prefetch_l2"),
           leer_hc, 8 * 3 * 2 + 7, None, 300),
    # 4 filas x 2 referencias x (frio, tibio) + 4 filas x 2 kernels x (frio, tibio)
    # + SK-55 (1 fila): 11 caminos x (frio, tibio)
    "hc_i8": (_pytest("test_sk53.py::test_tiempos", "test_sk53.py::test_sk55_tiempos"),
              leer_hc_i8, 4 * 2 * 2 + 4 * 2 * 2 + 11 * 2, None, 300),
    # SK-81 y su referencia (SK-55 con 1 fila, el camino bf16 con 2, 4, 8 y 16) x (frio,
    # tibio)
    "hc_a8": (_pytest("test_sk81.py::test_sk81_tiempos"), leer_hc_i8, 5 * 2 * 2, None,
              300),
    "moe": (_pytest("test_moe_q4.py::test_lanzamientos_y_us"), leer_moe, 2, None,
            300),
    "gemm": (_pytest("test_gemm_juntas_q4.py::test_tiempos_una_fila"), leer_gemm, 2,
             None, 300),
    "sk43bf": (_pytest("test_sk43bf.py::test_tiempo_por_fase"), leer_sk43bf, 3, None,
               300),
    "ar": ([sys.executable, "benchmarks/kernels/benchmark_ar_q4.py"], leer_ar, 7 * 3,
           None, 600),
    "ple": ([sys.executable, "benchmarks/kernels/benchmark_ple_q4.py", "--gib", "1"],
            leer_ple, 3, None, 600),
    "sk45": ([sys.executable, str(AQUI / "sk45_tiempo.py")], leer_sk45, 20,
             candado_gpu.datos() / "t" / "sk45" / "tiempo.json", 300),
    "a8": (_pytest("test_a8_q4.py::test_tiempos_una_fila"), leer_a8, 7, None, 300),
    # SK-60 (VLLM_Q4_GEMV) contra SK-42bf + Marlin: 1, 2, 4, 8 y 16 filas x 3 formas
    "sk60": (_pytest("test_sk60.py::test_tiempos"), leer_sk60, 15, None, 300),
    # SK-61bf (VLLM_Q4_QSA_SIG) contra Inductor + SK-42bf: 1, 2, 4 y 8 filas
    "sk61": (_pytest("test_sk61bf.py::test_tiempos"), leer_sk61, 4, None, 300),
    # Expertos del MoE A8 (2 Marlin + SK-23bf) con 1, 2, 4 y 8 filas, pesos frios
    "moe8": (_pytest("test_moe_a8_filas.py::test_tiempos"), leer_moe8, 4, None, 300),
}


def validar(filas: list[dict], esperadas: int, codigo_salida: int) -> list[dict]:
    """estado ok/MAL por fila: la fuente salio bien, hay al menos ``esperadas`` filas
    y el numero es finito y positivo."""
    for f in filas:
        try:
            us = float(f["us"])
        except (TypeError, ValueError):
            us = math.nan
        bien = codigo_salida == 0 and len(filas) >= esperadas and 0 < us < math.inf
        f["estado"] = "ok" if bien else "MAL"
    return filas


def correr(panel: Panel, nombre: str, comando: list[str], tope: float,
           log: pathlib.Path) -> int:
    """Corre una fuente con su tope (desde la raiz del fork, PATH con nvcc); devuelve
    el codigo de salida (124 si paso el tope)."""
    panel.etapa(f"{nombre}", tope)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1" if nombre == "ar" else "0",
           "PATH": "/usr/local/cuda/bin:" + os.environ["PATH"],
           # las fuentes `python archivo.py` tienen su carpeta en sys.path[0], no la
           # raiz: sin esto importan el vllm del arbol principal
           "PYTHONPATH": os.pathsep.join(
               [str(RAIZ), *filter(None, [os.environ.get("PYTHONPATH")])])}
    with log.open("w") as f:
        proc = subprocess.Popen([*CAJA, *comando], cwd=RAIZ, stdout=f,
                                stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
    t0 = time.time()
    try:
        while proc.poll() is None:
            panel.vllm = ultima_linea(log)
            if time.time() - t0 > tope:
                bajar(proc)
                return 124
            time.sleep(1)
    except BaseException:
        bajar(proc)
        raise
    return proc.returncode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--solo", nargs="+", choices=sorted(FUENTES),
                    help="correr solo estas fuentes")
    ap.add_argument("--exigir-limpio", action="store_true",
                    help="con cambios sin commitear en el fork: MAL y no se corre")
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    a = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    if a.fondo:
        candado_gpu.antes_del_fondo()
    al_fondo(SALIDA / "avance.log")
    panel = Panel("tiempos", SALIDA / "avance.log")
    codigo = llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    llaves_q4.revisar_vllm(panel)
    candado_gpu.tomar_en_panel(panel, "tiempos_q4")
    candado_gpu.revisar_placas(panel, "no se mide")
    fecha = time.strftime("%F %T")
    t0 = time.time()
    try:
        for nombre in a.solo or FUENTES:
            comando, lector, esperadas, archivo, tope = FUENTES[nombre]
            log = SALIDA / f"salida_{nombre}.log"
            if archivo is not None and archivo.exists():
                archivo.unlink()
            salida = correr(panel, nombre, comando, tope, log)
            texto = (archivo if archivo is not None else log)
            texto = texto.read_text(errors="replace") if texto.exists() else ""
            filas = validar(lector(texto), esperadas, salida)
            bien = salida == 0 and len(filas) >= esperadas
            motivo = ("" if salida == 0 else
                      " (paso el tope)" if salida == 124 else f" (salida {salida})")
            panel.anotar(f"{nombre:12s} {'ok ' if bien else 'MAL'} {len(filas)} filas "
                         f"(min {esperadas}){motivo}: " + ", ".join(
                             f"{f['kernel']} {f['config']} {f['us']} us"
                             for f in filas[:4]) + (" ..." if len(filas) > 4 else ""))
            if not filas:
                filas = [{"kernel": "-", "config": "-", "us": "", "estado": "MAL",
                          "nota": f"sin numeros{motivo}: ver {log}"}]
            for f in filas:
                llaves_q4.agregar_fila(SALIDA / "tiempos.tsv", COLUMNAS, {
                    "fecha": fecha, "commit": codigo["commit"],
                    "sucio": codigo["sucio"], "fuente": nombre, **f})
        panel.anotar(f"tiempos en {SALIDA / 'tiempos.tsv'} ({mmss(time.time() - t0)})")
    finally:
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
