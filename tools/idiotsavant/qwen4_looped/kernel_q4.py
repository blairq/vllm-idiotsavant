"""Prueba de kernel en la placa por el panel: corre UN archivo de pytest de
``tests/idiotsavant`` con el candado de la GPU, en segundo plano (``--fondo``), y deja
filas validadas. Ninguna prueba que toque la placa se lanza con pytest suelto.

    .venv/bin/python tools/idiotsavant/qwen4_looped/kernel_q4.py test_sk91.py --fondo

Filas: ``candado``, ``placas``, ``codigo``, una por cada linea que la prueba imprime con
``fila `` adelante (tiempos y numeros que el panel debe mostrar), y al final
``kernel ARCHIVO ok|MAL N passed, M failed, K skipped``: MAL si algo fallo, si no paso
ninguna o si se paso el tope. Registro ``datos/t/kernel/avance_ARCHIVO.log`` y la salida
de pytest entera en ``datos/t/kernel/salida_ARCHIVO.log``. Sin ``--fondo`` no corre (la
sesion no se bloquea con la placa).
"""

import argparse
import os
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402
import llaves_q4  # noqa: E402
from panel_q4 import Panel, al_fondo, correr_paso, mmss, principal  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[3]
PRUEBAS = RAIZ / "tests" / "idiotsavant"
SALIDA = candado_gpu.datos() / "t" / "kernel"


def resumen(texto: str) -> dict:
    """Los contadores de la ultima linea de resumen de pytest."""
    cuenta = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for linea in reversed(texto.splitlines()):
        if re.search(r"\d+ (passed|failed|skipped|error)", linea):
            for n, que in re.findall(r"(\d+) (passed|failed|skipped|errors?)", linea):
                cuenta["error" if que.startswith("error") else que] = int(n)
            break
    return cuenta


def veredicto(nombre: str, cuenta: dict, salida: int) -> tuple[bool, str]:
    bien = (salida == 0 and cuenta["passed"] > 0 and not cuenta["failed"]
            and not cuenta["error"])
    motivo = ("" if salida in (0, 1) else
              " (paso el tope)" if salida == 124 else f" (salida {salida})")
    return bien, (f"kernel {nombre} {'ok ' if bien else 'MAL'} {cuenta['passed']} "
                  f"passed, {cuenta['failed']} failed, {cuenta['skipped']} skipped"
                  + (f", {cuenta['error']} error" if cuenta["error"] else "") + motivo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("archivo", help="archivo de tests/idiotsavant (test_skNN.py)")
    ap.add_argument("-k", default=None, help="filtro de pytest")
    ap.add_argument("--tope", type=float, default=600, help="tope (s)")
    ap.add_argument("--exigir-limpio", action="store_true")
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    a = ap.parse_args()
    prueba = PRUEBAS / pathlib.Path(a.archivo).name
    if not prueba.is_file():
        raise SystemExit(f"no existe {prueba}")
    # el proceso de fondo se relanza sin --fondo: lo marca la variable que hereda
    if not a.fondo and os.environ.get("Q4_KERNEL_FONDO") != "1":
        raise SystemExit("las pruebas de kernel van con --fondo (COMO_PROBAR.md)")
    SALIDA.mkdir(parents=True, exist_ok=True)
    avance = SALIDA / f"avance_{prueba.stem}.log"
    if a.fondo:
        candado_gpu.antes_del_fondo()
        os.environ["Q4_KERNEL_FONDO"] = "1"
    al_fondo(avance)
    panel = Panel(f"kernel {prueba.stem}", avance)
    try:
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        candado_gpu.tomar_en_panel(panel, f"kernel_q4 {prueba.name}")
        candado_gpu.revisar_placas(panel, "no se prueba")
        log = SALIDA / f"salida_{prueba.stem}.log"
        log.write_text("")
        cmd = [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",
               f"--confcutdir={PRUEBAS}", str(prueba)] + (["-k", a.k] if a.k else [])
        env = {"PATH": "/usr/local/cuda/bin:" + os.environ.get("PATH", "")}
        t0 = time.time()
        salida = 0
        try:
            correr_paso(panel, f"pytest {prueba.name}", cmd, log, a.tope, env=env,
                        filas=r"^fila ")
        except SystemExit as e:
            salida = 124 if "paso el tope" in str(e.code) else 1
        bien, fila = veredicto(prueba.name, resumen(log.read_text(errors="replace")),
                               salida)
        panel.anotar(f"{fila} ({mmss(time.time() - t0)}; salida en {log})")
        if not bien:
            raise SystemExit(f"{prueba.name}: {fila}")
    finally:
        panel.cerrar()


if __name__ == "__main__":
    principal(main)
