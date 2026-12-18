"""Lanzador por el panel de toda prueba y todo proceso largo (regla del dueno: "todo
todo todo test va siempre por el panel"; "y todo proceso largo tambien siempre por el
panel"). Solo con ``--fondo``: se desprende en su scope de systemd y deja filas.

    lanzar_q4.py pruebas ARCHIVO... [--tanda NOMBRE...] [--cpu] [-k F] --fondo
    lanzar_q4.py herramienta NOMBRE --fondo -- ARGUMENTOS...
    lanzar_q4.py lista

``pruebas`` corre cada archivo de ``tests/idiotsavant`` (y los de cada tanda) con su
propio pytest. Sin ``--cpu`` toma el candado de la placa (lo que antes era
``kernel_q4.py``, que queda como alias). Con ``--cpu``: esconde las placas
(``CUDA_VISIBLE_DEVICES=""``), no toma el candado y, si lo tiene otro (una corrida del
modelo, una prueba de kernel), espera a que se suelte antes de empezar: nada de CPU
pesado mientras arranca o mide el servidor. Sin ``--cpu`` hace cola igual: espera el
candado y, ya tomado, que terminen los trabajos pesados de CPU (filas ``espera``; tope
``--espera``).

``herramienta`` corre una herramienta nuestra NOMBRADA en ``HERRAMIENTAS`` (no un shell
libre) con sus argumentos, con el candado solo si usa la placa.

Cada pytest o herramienta va en su scope con tope de memoria (``--memoria``, 12G);
el proceso que espera el candado no lleva tope, asi no frena el arranque del modelo.
Tope de tiempo: ``--tope``. Filas: ``codigo``, ``candado``/``espera``, las lineas que
la prueba imprime con ``fila `` (desde ``fila``), una por archivo
``pytest ARCHIVO ok|MAL N passed, M failed, K skipped`` y una ``MAL falla
ARCHIVO::PRUEBA`` por cada prueba que falla; al final ``pruebas ok|MAL``. Registros en
``datos/t/lanzar/NOMBRE/``.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import pathlib
import re
import shutil
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402
import llaves_q4  # noqa: E402
import panel_q4  # noqa: E402
from panel_q4 import Panel, al_fondo, correr_paso, mmss  # noqa: E402

AQUI = pathlib.Path(__file__).resolve().parent
RAIZ = pathlib.Path(__file__).resolve().parents[3]
PRUEBAS = RAIZ / "tests" / "idiotsavant"
# El RSI vive en el repo del modelo (rsi/), no en el fork: sus pruebas y
# herramientas se nombran "modelo:RUTA" y se buscan en Q4_REPO_MODELO. Corren con
# este checkout como su fork (RSI_FORK).
REPO_MODELO = pathlib.Path(os.environ.get(
    "Q4_REPO_MODELO", "~/Proyectos/hf/qwen4-35b-a3b-idiotsavant")).expanduser()
MODELO = "modelo:"


def ruta_prueba(n: str) -> pathlib.Path:
    if n.startswith(MODELO):
        return REPO_MODELO / n[len(MODELO):]
    return PRUEBAS / pathlib.Path(n).name


def ruta_script(s: str) -> pathlib.Path:
    return (REPO_MODELO / s[len(MODELO):] if s.startswith(MODELO) else AQUI / s
            ).resolve()


def entorno_rsi() -> dict:
    return {"RSI_FORK": str(RAIZ)}


SALIDA = candado_gpu.datos() / "t" / "lanzar"
FONDO = "Q4_LANZAR_FONDO"
GRACIA_PLACAS = 120
# "fila ..." al principio o pegada a los puntos de pytest; no "1 fila por ..."
FILAS = r"(?:^|(?<=[.sFExX]))(?P<fila>fila .*)"

# Tandas de CPU: las que se venian corriendo a mano.
TANDAS: dict[str, tuple[str, ...]] = {
    "determinismo": ("test_determinismo_q4_cpu.py",),
    "decisiones": ("test_decisiones_q4.py",),
    "pruebas": ("test_pruebas_q4.py", "test_panel_q4.py", "test_candado_gpu.py",
                "test_lanzar_q4.py", "test_perfil_q4.py"),
    "llaves": ("test_todas_las_llaves_q4_cpu.py",),
    "huella27b": ("test_huella_27b.py",),
    "vllm_vs_hf": ("test_q4_vllm_vs_hf.py",),
    "moe": ("test_moe_q4_aplica.py", "test_moe_q4.py", "test_moe_a8_filas.py"),
    "moe_entero": ("test_moe_entero_q4_cpu.py", "test_ptx_sin_fp.py",
                   "test_volcado_decode_q4_cpu.py"),
    "cruces": ("test_cruces_q4_cpu.py", "test_rapidas_q4_cpu.py",
               "test_todas_las_llaves_q4_cpu.py", "test_ptx_sin_fp.py",
               "test_decisiones_q4.py", "test_huella_27b.py"),
    "a8": ("test_a8_q4_cpu.py", "test_llave_a8_q4.py", "test_a8_q4_carga.py"),
    "lanzador": ("test_lanzar_q4.py",),
    "chat_q4": ("test_qwen4_upstream_parser.py", "test_plantilla_oficial_q4.py",
                "test_chat_ids_q4.py", "test_pensar_q4.py", "test_huella_27b.py"),
    "opencode": ("test_opencode_q4.py",),
    "evaluacion": ("test_evaluacion_q4.py", "test_opencode_q4.py"),
    "dflash2_entrenar": ("test_dflash2_entrenar_cpu.py",),
    "dflash2_rdsm": ("test_dflash2_rdsm_q4_cpu.py", "test_dflash2_entrenar_cpu.py",
                     "test_pruebas_q4.py", "test_candado_gpu.py", "test_lanzar_q4.py",
                     "test_decisiones_q4.py", "test_huella_27b.py"),
    "fabrica": ("modelo:rsi/pruebas/test_fabrica.py",),
    "rsi": ("modelo:rsi/pruebas/test_rsi.py",),
    "ajuste": ("modelo:rsi/pruebas/test_ajuste_datos.py",
               "modelo:rsi/pruebas/test_entrenar.py",
               "modelo:rsi/pruebas/test_ajuste_repartido.py"),
    "ple_lugar": ("test_ple_lugar_q4_cpu.py", "test_ple_int4_q4.py",
                  "test_decisiones_q4.py", "test_huella_27b.py"),
    "borrador_muestreo": ("test_borrador_muestreo_q4_cpu.py", "test_rapidas_q4_cpu.py",
                          "test_todas_las_llaves_q4_cpu.py", "test_pruebas_q4.py",
                          "test_lanzar_q4.py", "test_decisiones_q4.py",
                          "test_huella_27b.py"),
    "revision_gemini": ("test_revision_gemini_cpu.py", "test_decisiones_q4.py",
                        "test_huella_27b.py", "test_todas_las_llaves_q4_cpu.py"),
    "vivo": ("test_vivo_cpu.py", "test_vivo_exactos_cpu.py"),
    "vivo_estadistico": ("test_vivo_estadisticos_cpu.py",),
    "vivo_corrector": ("test_vivo_corrector.py", "test_vivo_corrector_vivo.py"),
}


@dataclass(frozen=True)
class Herramienta:
    script: str          # en tools/idiotsavant/qwen4, o "modelo:RUTA"
    placa: bool          # toma el candado de la GPU
    ayuda: str
    modelo: bool = False  # carga el modelo: un proceso grande ajeno la frena
    # maneja el candado ella misma (vivo_engine: su guardia lo tiene mientras el
    # engine de prueba esta arriba): ni se toma ni se espera aca
    candado_propio: bool = False


# Las herramientas largas sin --fondo propio. Las que ya lo tienen (pruebas_q4,
# capas_q4, perfil_q4, tiempos_q4, cuantizar_q4, referencia, cabeza_q4, largo_capa_q4,
# estudio_ple, estudio_a8, estudio_hc_int8, sk45_tiempo, sk45_estudio, verif_exacta_q4,
# simular_w4a8) se lanzan con el suyo.
HERRAMIENTAS: dict[str, Herramienta] = {
    "calibracion": Herramienta("calibracion_q4.py", False, "arma la calibracion"),
    "mezcla_calib": Herramienta("mezcla_calib_q4.py", False,
                                "calibracion mezclada y sets de evaluacion"),
    "convertir_ple": Herramienta("convertir_ple_q4.py", False,
                                 "tabla PLE FP8 -> int4g32m"),
    "ple_int4": Herramienta("ple_int4_q4.py", False, "PLE int4: medir y armar"),
    "ple_filas": Herramienta("ple_filas.py", False, "costo y filas calientes de PLE"),
    "medir_cresta": Herramienta("medir_cresta.py", False, "cresta por subcapa"),
    "ruteo": Herramienta("ruteo.py", False, "conteo de ruteo del MoE"),
    "taps": Herramienta("taps.py", False, "candidatos de tap del borrador"),
    "evaluar_taps": Herramienta("evaluar_taps.py", True, "puerta G4 de los taps",
                                modelo=True),
    "capa_expertos": Herramienta("capa_expertos_q4.py", False,
                                 "error int4 de los expertos de una capa"),
    "capas_pares": Herramienta("capas_pares_q4.py", False,
                               "vLLM contra bf16 sobre capas_q4"),
    "capas_hc_residuo": Herramienta("capas_hc_residuo.py", False,
                                    "residuo capa por capa de dos simulaciones"),
    "error_ar_moe": Herramienta("error_ar_moe.py", False,
                                "error de la suma int8 entre placas"),
    "estudio_a8_sint": Herramienta("estudio_a8_sint.py", False, "A8 sintetico"),
    "informes": Herramienta("informes_q4.py", False, "error W4 por familia"),
    "kl_servido": Herramienta("kl_servido_q4.py", False, "KL del servido (CPU)"),
    "verif_analisis": Herramienta("verif_analisis_q4.py", False,
                                  "lectura de verif_exacta por fila y por paso"),
    "analizar_hc_kl": Herramienta("analizar_hc_kl.py", False, "puerta G-HC"),
    "mascara_respuesta": Herramienta("mascara_respuesta_q4.py", False,
                                     "mascara de respuesta"),
    "presupuesto": Herramienta("presupuesto_q4.py", False, "bytes por familia"),
    "union_qsa": Herramienta("union_qsa.py", False, "union de grupos de la QSA"),
    "loop": Herramienta("loop.py", False, "loop sobre la referencia"),
    "pensar_cortadas": Herramienta("pensar_cortadas.py", False,
                                   "cortadas de pensar_q4: loop literal o largo"),
    "pensar_forma": Herramienta("pensar_forma.py", False,
                                "forma y eleccion de las llamadas de pensar_q4"),
    "verificar_rotacion": Herramienta("verificar_rotacion.py", False,
                                      "rotacion en el modelo de juguete"),
    "opencode": Herramienta("opencode_q4.py", False,
                            "opencode_q4: config derivada o juzgar sesiones "
                            "(correr va con su --fondo)"),
    "captura_dflash2": Herramienta("captura_dflash2_q4.py", False,
                                   "plan de la captura de DFlash2 (planear; "
                                   "capturar va con su --fondo)"),
    "dflash2_genericos": Herramienta("dflash2_genericos.py", False,
                                     "datos genericos de DFlash2: bajar (o --seco) "
                                     "y armar el banco por vueltas"),
    "entrenar_dflash2": Herramienta("entrenar_dflash2_q4.py", True,
                                    "reentrena o evalua el borrador DFlash2",
                                    modelo=True),
    "ptx_recursos": Herramienta("../ptx_recursos.py", False,
                                "registros y shared de los kernels"),
    "ptx_sin_fp": Herramienta("../ptx_sin_fp.py", False, "FP en PTX y SASS"),
    "comparar_huellas": Herramienta("comparar_huellas_q4.py", False,
                                    "primer paso y punto donde se separan dos "
                                    "arranques"),
    "ptx_triton": Herramienta("ptx_triton_q4.py", False,
                              "PTX de los kernels Triton del borrador "
                              "(borrador_muestreo_q4) a docs/.../ptx"),
    "ptx_marlin_moe": Herramienta("ptx_marlin_moe.py", False,
                                  "PTX y SASS del Marlin MoE de vLLM (Qwen4)"),
    "ptx_kernel": Herramienta("ptx_kernel_q4.py", False,
                              "PTX de un kernel propio a docs/.../ptx, recursos y FP"),
    "comparar_decode": Herramienta("volcado_decode_q4.py", False,
                                   "diferencia por capa y a la salida, en decode, "
                                   "entre dos arranques con los tokens forzados"),
    "comparar_ids": Herramienta("comparar_ids_q4.py", False,
                                "primer token generado distinto por caso entre dos "
                                "corridas de pruebas_q4 (adjuntos de ids)"),
    "tokenizer": Herramienta("tokenizer_q4.py", False,
                             "tiempo de plantilla de chat y tokenizer en CPU"),
    "servir_candidata": Herramienta("servir_candidata_q4.py", False,
                                    "variables y comando de la candidata que sirve el "
                                    "engine del orquestador (solo --imprimir)"),
    "repo_hf": Herramienta("repo_hf_q4.py", False,
                           "carpeta servible del repo HF con enlaces duros a la "
                           "candidata: armar o verificar"),
    "lora": Herramienta("evaluacion/lora/lora_q4.py", False,
                        "LoRA: mezclar sobre q4-base, armar la carpeta servible "
                        "-ple4 y verificarla (evaluacion/README.md)"),
    "card_analizar": Herramienta("evaluacion/card/card_q4.py", False,
                                 "card: vuelve a sacar las filas de benchmarks ya "
                                 "corridos (analizar DIR...)"),
    "fabrica_tareas": Herramienta("modelo:rsi/fabrica/tareas.py", False,
                                  "fabrica: tareas de juguete o de SWE-smith ya "
                                  "bajadas al formato propio"),
    "fabrica_juez": Herramienta("modelo:rsi/fabrica/juez.py", False,
                                "fabrica: validar tareas o juzgar intentos, en caja"),
    "fabrica_exportar": Herramienta("modelo:rsi/fabrica/exportar.py", False,
                                    "fabrica: intentos que pasan a JSONL de ajuste"),
    "fabrica_imagen": Herramienta("modelo:rsi/fabrica/correr.py", False,
                                  "fabrica: exporta la raiz de una imagen ya bajada "
                                  "(exportar-imagen; correr va con su --fondo)"),
    "fabrica_rsr": Herramienta("modelo:rsi/fabrica/rsr.py", False,
                               "fabrica RSR: descubrir, exportar y estimar en CPU "
                               "(planificar, revisar y reejecutar van con su "
                               "--fondo)"),
    "ajuste_datos": Herramienta("modelo:rsi/ajuste/datos.py", False,
                                "ventanas de agente -> ids y mascara de perdida"),
    "entrenar_ajuste": Herramienta("modelo:rsi/ajuste/entrenar.py", True,
                                   "LoRA del ajuste (--modo una-placa o repartido)",
                                   modelo=True),
    "rsi": Herramienta("modelo:rsi/rsi.py", False,
                       "RSI: chequear, estimar, estado, resumen, op y correr "
                       "--simular (correr con el modelo va con su --fondo)"),
    "contenedor": Herramienta("contenedor_q4.py", True,
                              "imagen de la rama (imagen) o un compose tal cual: "
                              "healthy, chat con herramienta y tok/paso (probar)"),
    "fusionar_ajuste": Herramienta("modelo:rsi/ajuste/fusionar.py", False,
                                   "adaptador LoRA -> base bf16 fusionada"),
    "vivo_engine": Herramienta("vivo_engine.py", False,
                               "borrador vivo: engine de prueba subir, seguir, "
                               "bajar, comprobar y carga (su panel y su candado)",
                               candado_propio=True),
    "dashboard_q4": Herramienta("dashboard_q4.py", False,
                                "dashboard (spark-dashboard): cargo fmt, clippy y "
                                "test, build y pruebas del frontend, sin instalar"),
    "vivo_revisar_corrida": Herramienta("vivo_revisar_corrida.py", False,
                                        "borrador vivo: formas, union y coherencia "
                                        "de una corrida capturada"),
    "vivo_leer": Herramienta("vivo/leer.py", False,
                             "borrador vivo: resumen de una corrida (fragmentos, "
                             "filas, aceptados registrados)"),
    "vivo_reproducir": Herramienta("vivo/reproducir.py", False,
                                   "borrador vivo: autocontrol y variantes (tau, "
                                   "capa) reproducidas sobre una corrida"),
    "vivo_controlador": Herramienta("vivo/controlador.py", False,
                                    "borrador vivo: algoritmos contra el servidor "
                                    "(o --simular CORRIDA)"),
    "vivo_informe": Herramienta("vivo/informe.py", False,
                                "borrador vivo: tabla, eventos, comparar y limpiar"),
    "vivo_fuera_de_linea": Herramienta("vivo/fuera_de_linea.py", False,
                                       "borrador vivo: rejilla de tau y adaptador "
                                       "70/30 fuera de linea sobre una corrida"),
    "vivo_sintetica": Herramienta("vivo/sintetica.py", False,
                                  "borrador vivo: corrida sintetica con el formato "
                                  "real"),
    "vivo_corrector_datos": Herramienta("vivo/corrector_datos.py", False,
                                        "borrador vivo: conjunto del corrector de "
                                        "candidatos desde capturas de nivel 1"),
    "vivo_corrector_entrenar": Herramienta("vivo/corrector_entrenar.py", False,
                                           "borrador vivo: entrena y evalua el "
                                           "corrector de candidatos (CPU)"),
    "vivo_corrector_largos": Herramienta("vivo/corrector_largos.py", False,
                                         "borrador vivo: conteo de coincidencias "
                                         "por largo sobre las capturas (CPU)"),
    "vivo_arbol_diag": Herramienta("vivo/arbol_diag.py", False,
                                   "borrador vivo: forma, corte y rescate de la "
                                   "hoja por version y tramo de una captura (CPU)"),
    "vivo_corrector_vivo": Herramienta("vivo/corrector_vivo.py", False,
                                       "borrador vivo: entrenador en vivo de la "
                                       "capa correctora (CPU; carga por HTTP)"),
    "vivo_corrector_ablacion": Herramienta("vivo/corrector_ablacion.py", False,
                                           "borrador vivo: ablacion por senal de la "
                                           "capa correctora sobre una captura (CPU)"),
    "vivo_cabeza_i8": Herramienta("vivo/cabeza_i8_entrenar.py", False,
                                  "borrador vivo: entrenador de la capa int8 de la "
                                  "cabeza del borrador sobre una captura con xq "
                                  "(CPU; exporta enteros)"),
    "vivo_cabeza_i8_vivo": Herramienta("vivo/cabeza_i8_vivo.py", False,
                                       "borrador vivo: entrenador en vivo de la capa "
                                       "int8 de la cabeza del borrador (CPU; vueltas "
                                       "acotadas, carga por /vivo/cabeza sin cortar "
                                       "la generacion)"),
    "vivo_tabla_vivo": Herramienta("vivo/tabla_r2_vivo.py", False,
                                   "borrador vivo: entrenador en vivo de la tabla R2 "
                                   "(CPU; vueltas cortas, carga por /vivo/tabla sin "
                                   "cortar la generacion)"),
}


def resumen(texto: str) -> dict:
    """Los contadores de la ultima linea de resumen de pytest."""
    cuenta = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for linea in reversed(texto.splitlines()):
        if re.search(r"\d+ (passed|failed|skipped|error)", linea):
            for n, que in re.findall(r"(\d+) (passed|failed|skipped|errors?)", linea):
                cuenta["error" if que.startswith("error") else que] = int(n)
            break
    return cuenta


def fallas(texto: str) -> list[str]:
    """``ARCHIVO::PRUEBA`` de cada FAILED/ERROR del resumen corto de pytest (-rfE)."""
    out = []
    # solo nodos de pytest (archivo.py o archivo.py::prueba): no las lineas
    # "ERROR 12-07 ..." del logger de vLLM que la prueba imprime
    for m in re.finditer(r"^(FAILED|ERROR) (\S+\.py(?:::\S+)?)", texto, re.M):
        nombre = m.group(2).rsplit("/", 1)[-1]
        if nombre not in out:
            out.append(nombre)
    return out


def veredicto(nombre: str, cuenta: dict, salida: int,
              prefijo: str = "pytest", cpu: bool = False) -> tuple[bool, str]:
    """En CPU un archivo con todo saltado (pide la placa) es ok; en la placa no."""
    paso = cuenta["passed"] > 0 or (cpu and cuenta["skipped"] > 0)
    bien = salida == 0 and paso and not cuenta["failed"] and not cuenta["error"]
    motivo = ("" if salida in (0, 1) else
              " (paso el tope)" if salida == 124 else f" (salida {salida})")
    return bien, (f"{prefijo} {nombre} {'ok ' if bien else 'MAL'} {cuenta['passed']} "
                  f"passed, {cuenta['failed']} failed, {cuenta['skipped']} skipped"
                  + (f", {cuenta['error']} error" if cuenta["error"] else "") + motivo)


def archivos(nombres: list[str], tandas: list[str]) -> list[pathlib.Path]:
    lista: list[str] = list(nombres)
    for t in tandas:
        if t not in TANDAS:
            raise SystemExit(f"tanda {t}: no existe (hay {', '.join(TANDAS)})")
        lista += TANDAS[t]
    if not lista:
        raise SystemExit("ningun archivo ni tanda")
    out: list[pathlib.Path] = []
    for n in lista:
        p = ruta_prueba(n)
        if not p.is_file():
            raise SystemExit(f"no existe {p}")
        if p not in out:
            out.append(p)
    return out


def _cpu_puede(dueno: str | None) -> tuple[bool, str]:
    """``--cpu`` arranca con la placa libre o con el engine de prueba del borrador
    vivo en reposo (su guardia tiene el candado pero nadie le mide nada:
    ``vivo_engine.MIDIENDO``). Con una medicion en curso o cualquier otro dueno
    (modelo cargando, prueba de placa), espera."""
    if dueno is None:
        return True, "la placa esta libre"
    if dueno.startswith("vivo_engine guardia"):
        import vivo_engine

        m = vivo_engine.midiendo_ahora()
        if m is None:
            return True, (f"la placa la tiene {dueno}, en reposo (sin medicion en "
                          "curso): la CPU no ensucia nada")
        return False, (f"la placa la tiene {dueno} y esta midiendo "
                       f"({m.get('modo')} desde {m.get('desde')}, pid {m.get('pid')})")
    return False, f"la placa la tiene {dueno}"


def vivo_conviven() -> tuple[str, ...]:
    """Herramientas que conviven con una medicion del engine de prueba."""
    import vivo_engine

    return vivo_engine.CONVIVEN


def esperar_candado(panel: Panel, espera: float) -> None:
    """``--cpu``: espera mientras ``_cpu_puede`` diga que no."""
    t0 = time.time()
    puede, por_que = _cpu_puede(candado_gpu.quien())
    if puede:
        panel.anotar(f"espera       ok  {por_que}: arranca ya")
        return
    panel.anotar(f"espera       ··· {por_que}: se espera")
    panel.etapa("esperando la placa", espera)
    while not puede:
        if time.time() - t0 > espera:
            raise SystemExit(f"no se corre: {por_que} ({mmss(espera)})")
        time.sleep(15)
        puede, por_que = _cpu_puede(candado_gpu.quien())
    panel.anotar(f"espera       ok  {por_que}: arranca despues de "
                 f"{mmss(time.time() - t0)}")


def _guardia(a: argparse.Namespace) -> None:
    # el proceso de fondo se relanza sin --fondo: lo marca la variable que hereda
    if not a.fondo and os.environ.get(FONDO) != "1":
        raise SystemExit("va con --fondo: toda prueba y todo proceso largo por el "
                         "panel (COMO_PROBAR.md)")


def _desprender(a: argparse.Namespace, avance: pathlib.Path, placa: bool) -> None:
    """El proceso de fondo va en su scope SIN tope de memoria: mientras espera el
    candado no cuenta como trabajo pesado (la fila ``memoria`` del arranque del modelo
    no lo ve). El tope va en el scope de cada hijo (``con_tope``), que si cuenta."""
    if a.fondo:
        if placa:
            candado_gpu.antes_del_fondo(cola=True)
        os.environ[FONDO] = "1"
        os.environ.pop("Q4_MEMORIA", None)
    al_fondo(avance)


def con_tope(cmd: list[str], memoria: str, nombre: str) -> list[str]:
    """``cmd`` dentro de un scope de usuario con MemoryMax (sin swap)."""
    if os.environ.get("Q4_SIN_SCOPE") == "1" or shutil.which("systemd-run") is None:
        return cmd
    unidad = re.sub(r"[^A-Za-z0-9_.-]", "_", f"q4-{nombre}")[:80]
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect",
            f"--unit={unidad}-{time.strftime('%H%M%S')}.scope",
            "-p", f"MemoryMax={memoria}", "-p", "MemorySwapMax=0", *cmd]


def correr_pruebas(a: argparse.Namespace) -> None:
    lista = archivos(a.archivos, a.tanda)
    _guardia(a)
    nombre = "+".join(a.tanda) if a.tanda else lista[0].stem + (
        f"+{len(lista) - 1}" if len(lista) > 1 else "")
    nombre = ("cpu_" if a.cpu else "placa_") + nombre
    carpeta = SALIDA / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    avance = carpeta / f"avance_{nombre}.log"
    _desprender(a, avance, placa=not a.cpu)
    panel = Panel(f"pruebas {nombre}", avance)
    malos: list[str] = []
    try:
        # dos pasadas de la misma tanda pisan los mismos registros (la salida de
        # pytest de una se trunca con la otra y la fila de la falla se pierde)
        corriendo = open(carpeta / ".corriendo", "w")  # noqa: SIM115
        try:
            fcntl.flock(corriendo, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{nombre}: ya corre otra pasada de esta tanda; "
                             "esperar su aviso") from None
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        if a.cpu:
            esperar_candado(panel, a.espera)
            env = {"CUDA_VISIBLE_DEVICES": ""}
        else:
            candado_gpu.revisar_extensiones(panel, RAIZ)
            if candado_gpu.tomar_en_panel(panel, f"lanzar_q4 {nombre}", a.espera,
                                          liviano=True):
                llaves_q4.revisar_codigo(panel, a.exigir_limpio)
            candado_gpu.revisar_placas(panel, "no se prueba", GRACIA_PLACAS)
            env = {"PATH": "/usr/local/cuda/bin:" + os.environ.get("PATH", "")}
        for prueba in lista:
            afuera = not prueba.is_relative_to(PRUEBAS)
            corte = prueba.parent if afuera else PRUEBAS
            log = carpeta / f"salida_{prueba.stem}.log"
            log.write_text("")
            cmd = [sys.executable, "-m", "pytest", "-q", "-s", "-rfE",
                   "-p", "no:cacheprovider", f"--confcutdir={corte}", str(prueba)]
            cmd += ["-k", a.k] if a.k else []
            cmd = con_tope(cmd, a.memoria, f"pytest-{prueba.stem}")
            t0, salida = time.time(), 0
            try:
                correr_paso(panel, f"pytest {prueba.name}", cmd, log, a.tope,
                            env={**env, **(entorno_rsi() if afuera else {})},
                            filas=FILAS)
            except SystemExit as e:
                salida = 124 if "paso el tope" in str(e.code) else 1
            texto = log.read_text(errors="replace")
            bien, fila = veredicto(prueba.name, resumen(texto), salida, cpu=a.cpu)
            panel.anotar(f"{fila} ({mmss(time.time() - t0)}; salida en {log})")
            for f in fallas(texto):
                panel.anotar(f"MAL falla {f}")
            if not bien:
                malos.append(prueba.name)
        total = f"{len(lista) - len(malos)}/{len(lista)} archivos bien"
        panel.anotar(f"pruebas {nombre} {'ok ' if not malos else 'MAL'} {total}"
                     + (f"; mal: {', '.join(malos)}" if malos else ""))
        if malos:
            raise SystemExit(f"{nombre}: mal {', '.join(malos)}")
    finally:
        panel.cerrar()


def correr_herramienta(a: argparse.Namespace) -> None:
    if a.nombre not in HERRAMIENTAS:
        raise SystemExit(f"herramienta {a.nombre}: no esta en HERRAMIENTAS "
                         f"(hay {', '.join(HERRAMIENTAS)})")
    h = HERRAMIENTAS[a.nombre]
    script = ruta_script(h.script)
    if not script.is_file():
        raise SystemExit(f"no existe {script}")
    _guardia(a)
    carpeta = SALIDA / f"herramienta_{a.nombre}"
    carpeta.mkdir(parents=True, exist_ok=True)
    avance = carpeta / f"avance_{a.nombre}.log"
    _desprender(a, avance, placa=h.placa)
    panel = Panel(f"herramienta {a.nombre}", avance)
    try:
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        if h.placa:
            candado_gpu.revisar_extensiones(panel, RAIZ)
            if candado_gpu.tomar_en_panel(panel, f"lanzar_q4 {a.nombre}", a.espera,
                                          liviano=not h.modelo):
                llaves_q4.revisar_codigo(panel, a.exigir_limpio)
            candado_gpu.revisar_placas(panel, "no se corre", GRACIA_PLACAS)
            env = {}
        elif h.candado_propio:
            panel.anotar(f"candado      lo maneja {a.nombre} (candado ahora: "
                         f"{candado_gpu.quien() or 'libre'})")
            env = {"CUDA_VISIBLE_DEVICES": ""}
        elif a.nombre in vivo_conviven():
            # el controlador del borrador vivo es parte de la medicion: no espera
            # a que termine (ni la medicion lo espera a el, vivo_engine.CONVIVEN)
            panel.anotar(f"espera       ok  {a.nombre} convive con las mediciones del "
                         f"engine de prueba: arranca ya (candado: "
                         f"{candado_gpu.quien() or 'libre'})")
            env = {"CUDA_VISIBLE_DEVICES": ""}
        else:
            esperar_candado(panel, a.espera)
            env = {"CUDA_VISIBLE_DEVICES": ""}
        log = carpeta / "salida.log"
        log.write_text("")
        resto = a.resto
        panel.anotar(f"comando      {script.name} {' '.join(resto)}")
        t0 = time.time()
        try:
            cmd = con_tope([sys.executable, str(script), *resto], a.memoria, a.nombre)
            correr_paso(panel, a.nombre, cmd, log,
                        a.tope, env={**(env or {}), **entorno_rsi()}, filas=FILAS)
        except SystemExit as e:
            panel.anotar(f"herramienta {a.nombre} MAL ({mmss(time.time() - t0)}; "
                         f"salida en {log})")
            raise SystemExit(f"{a.nombre}: {str(e.code).splitlines()[0]}") from None
        panel.anotar(f"herramienta {a.nombre} ok  ({mmss(time.time() - t0)}; salida "
                     f"en {log})")
    finally:
        panel.cerrar()


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    comunes = argparse.ArgumentParser(add_help=False)
    comunes.add_argument("--tope", type=float, default=1800, help="tope (s)")
    comunes.add_argument("--memoria", default="12G", help="MemoryMax del scope")
    comunes.add_argument("--espera", type=float, default=candado_gpu.ESPERA,
                         help="cuanto esperar el candado y, con placa, los trabajos "
                         "pesados (s)")
    comunes.add_argument("--exigir-limpio", action="store_true")
    comunes.add_argument("--fondo", action="store_true",
                         help="correr desprendido y volver (obligatorio)")
    p = sub.add_parser("pruebas", parents=[comunes])
    p.add_argument("archivos", nargs="*", help="archivos de tests/idiotsavant")
    p.add_argument("--tanda", action="append", default=[], choices=sorted(TANDAS))
    p.add_argument("--cpu", action="store_true", help="sin placa ni candado")
    p.add_argument("-k", default=None, help="filtro de pytest")
    h = sub.add_parser("herramienta", parents=[comunes])
    h.add_argument("nombre")
    sub.add_parser("lista")
    return ap


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    resto: list[str] = []
    if "--" in argv:   # lo de despues de -- es de la herramienta
        i = argv.index("--")
        argv, resto = argv[:i], argv[i + 1:]
    a = parser().parse_args(argv)
    a.resto = resto
    if resto and a.que != "herramienta":
        raise SystemExit("los argumentos despues de -- son solo de herramienta")
    if a.que == "lista":
        for t, fs in TANDAS.items():
            print(f"tanda {t}: {' '.join(fs)}")
        for n, h in HERRAMIENTAS.items():
            print(f"herramienta {n}: {h.script}{' (placa)' if h.placa else ''}: "
                  f"{h.ayuda}")
        return
    if a.que == "pruebas":
        correr_pruebas(a)
    else:
        correr_herramienta(a)


if __name__ == "__main__":
    panel_q4.principal(main)
