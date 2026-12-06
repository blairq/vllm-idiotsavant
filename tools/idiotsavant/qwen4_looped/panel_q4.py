"""Panel de avance comun a las pruebas del Qwen4 (PLAN: "Como se prueba").

Tres lineas que se redibujan: arriba el estado (tiempo total, fase, tope de la fase y
cuanto queda), despues lo que esta escribiendo el proceso de fondo (arranque de vLLM,
referencia) y abajo la prueba en curso. Los resultados quedan escritos arriba del
panel. Fuera de una terminal imprime el estado cada 15 s.

``correr_paso`` corre un comando como paso del panel: su salida va a un registro, la
ultima linea se ve en el panel y, si pasa el tope, se corta.
"""

import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import json
import time

# Lo lee la extension del CLI (`avance-q4`): la linea de estado y el registro actual.
ESTADO = pathlib.Path(__file__).resolve().parents[3] / "datos" / "t" / "estado_q4.json"


def _publicar(linea: str, registro: str, activo: bool) -> None:
    tmp = ESTADO.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps({
            "linea": linea, "registro": registro, "activo": activo,
            "t": time.time(), "pid": os.getpid(),
        }))
        os.replace(tmp, ESTADO)
    except OSError:
        pass


def mmss(seg: float) -> str:
    seg = int(max(0, seg))
    return f"{seg // 60}:{seg % 60:02d}"


class Panel:
    """Una linea de estado que se reescribe, y un registro con la tabla entera.

    En una terminal muestra una sola linea que se va pisando: tiempo total, fase,
    tiempo en la fase contra su tope y lo ultimo que paso (lo que escribe vLLM al
    arrancar, el texto que se genera, el ultimo resultado). Al terminar deja el resumen.

    Siempre escribe en ``registro`` la tabla completa: una fila por resultado (») y una
    de estado (·) cada 20 s. Fuera de una terminal (un agente) imprime solo los
    resultados, sin las filas de estado.
    """

    def __init__(self, modo: str, registro: pathlib.Path | None = None) -> None:
        self.modo = modo
        self.tty = sys.stdout.isatty()
        self.t0 = self.fase_t0 = time.time()
        self.fase, self.tope = "preparando", None
        self.vllm = "-"
        self.prueba = "-"
        self.ultimo = ""
        self.resultados: list[str] = []
        self._ultimo_estado = 0.0
        self._lock = threading.Lock()
        self._fin = threading.Event()
        self._log = None
        if registro is not None:
            registro.parent.mkdir(parents=True, exist_ok=True)
            self._log = registro.open("a")
            self._escribir(f"=== {modo} {time.strftime('%F %T')}")
            self._escribir(
                f"{'total':>6} | {'fase':<24} | {'en fase / tope':>14} |   detalle"
            )
        threading.Thread(target=self._latir, daemon=True).start()

    def _escribir(self, linea: str) -> None:
        if self._log is not None:
            self._log.write(linea + "\n")
            self._log.flush()

    def _latir(self) -> None:
        while not self._fin.wait(0.5):
            self.dibujar()

    def etapa(self, fase: str, tope: float | None) -> None:
        with self._lock:
            self.fase, self.fase_t0, self.tope = fase, time.time(), tope
        self.dibujar(forzar=True)

    def _detalle(self) -> str:
        if self.fase == "bateria" or self.vllm == "-":
            return self.prueba
        return self.vllm

    def _fila(self, marca: str, detalle: str) -> str:
        ahora = time.time()
        en = mmss(ahora - self.fase_t0)
        tope = mmss(self.tope) if self.tope else "-"
        return (
            f"{mmss(ahora - self.t0):>6} | {self.fase[:24]:<24} | {en:>6} / {tope:>5} "
            f"| {marca} {plano(detalle)[:140]}"
        )

    def dibujar(self, forzar: bool = False) -> None:
        with self._lock:
            if self.tty:
                ancho = shutil.get_terminal_size().columns - 1
                fila = self._fila("»" if self.ultimo else "·", self.ultimo or "")
                fila = fila[: fila.rindex("|") + 1] + " " + plano(self._detalle())
                if self.ultimo:
                    fila += f"  (ultimo: {plano(self.ultimo)})"
                sys.stdout.write("\r\x1b[2K" + fila[:ancho])
                sys.stdout.flush()
            linea = f"[{self.modo}] " + self._fila("·", self._detalle())
            if self.ultimo:
                linea += f"  (ultimo: {plano(self.ultimo)[:80]})"
            _publicar(linea, self._log.name if self._log else "", True)
            if forzar or time.time() - self._ultimo_estado >= 20:
                self._escribir(self._fila("·", self._detalle()))
                self._ultimo_estado = time.time()

    def anotar(self, mensaje: str) -> None:
        """Un resultado: va al registro, a la linea de estado y al resumen final."""
        with self._lock:
            fila = self._fila("»", mensaje)
            self._escribir(fila)
            self.ultimo = mensaje
            self.resultados.append(mensaje)
            if not self.tty:
                print(fila, flush=True)
        self.dibujar()

    def cerrar(self) -> None:
        self._fin.set()
        with self._lock:
            self.fase, self.fase_t0, self.tope = "fin", time.time(), None
            fin = self._fila("·", f"total {mmss(time.time() - self.t0)}")
            self._escribir(fin)
            _publicar(f"[{self.modo}] terminado{fin[6:]}", self._log.name if self._log
                      else "", False)
            if self.tty:
                sys.stdout.write("\r\x1b[2K")
                print("\n".join(self.resultados), flush=True)
            if self._log is not None:
                print(f"registro: {self._log.name}", flush=True)
                self._log.close()
                self._log = None


def plano(texto: str) -> str:
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", texto).split())


def ultima_linea(log: pathlib.Path) -> str:
    try:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 8192))
            lineas = f.read().decode(errors="replace").splitlines()
    except OSError:
        return ""
    for linea in reversed(lineas):
        linea = plano(linea)
        if linea:
            return linea.split("] ", 1)[-1] if "] " in linea else linea
    return ""


def bajar(proc) -> None:
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)



def correr_paso(
    panel: Panel,
    fase: str,
    comando: list[str],
    log: pathlib.Path,
    tope: float,
    env: dict | None = None,
    filas: str | None = None,
) -> None:
    """Corre ``comando`` con tope; muestra su ultima linea; corta si se pasa o falla.

    Las lineas del registro que cumplen la expresion ``filas`` pasan a la tabla.
    """
    panel.etapa(fase, tope)
    with log.open("a") as f:
        proc = subprocess.Popen(
            comando,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, **(env or {})},
        )
    t0 = time.time()
    leido = log.stat().st_size

    def promover() -> None:
        nonlocal leido
        if filas is None:
            return
        with log.open("rb") as f:
            f.seek(leido)
            nuevo = f.read()
        corte = nuevo.rfind(b"\n") + 1
        leido += corte
        for linea in nuevo[:corte].decode(errors="replace").splitlines():
            if re.search(filas, linea):
                panel.anotar(plano(linea))

    try:
        while proc.poll() is None:
            panel.vllm = ultima_linea(log)
            promover()
            if time.time() - t0 > tope:
                raise SystemExit(f"{fase}: paso el tope de {mmss(tope)}; ver {log}")
            time.sleep(1)
    except BaseException:
        bajar(proc)
        raise
    promover()
    if proc.returncode != 0:
        cola = log.read_text(errors="replace").splitlines()[-20:]
        cola = "\n".join(cola)
        raise SystemExit(f"{fase}: fallo (salida {proc.returncode})\n{cola}")
    panel.anotar(f"{fase}: listo en {mmss(time.time() - t0)}")
