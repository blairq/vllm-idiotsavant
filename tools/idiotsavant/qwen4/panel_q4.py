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

# Lo lee la extension del CLI (`testspane`): un archivo por prueba, con su linea de
# estado y sus ultimos resultados; el panel muestra una pestana por archivo.
import candado_gpu  # noqa: E402
ESTADOS = candado_gpu.datos() / "t" / "estado"
# Los paneles de este proceso, para que `principal` anote la excepcion en todos.
_PANELES: list["Panel"] = []


# Lo que entra de la etiqueta en un nombre de 255 bytes con el prefijo y el sufijo mas
# largos que se le ponen: ``servidor_`` + ``_AAAAMMDD-HHMMSS.log`` (pruebas_q4.py).
PREFIJO_SUFIJO_MAX = len("servidor_") + len("_20261208-062230.log")
MAX_ETIQUETA = 255 - PREFIJO_SUFIJO_MAX


def para_archivo(etiqueta: str, tope: int = MAX_ETIQUETA) -> str:
    """La etiqueta de una corrida (``base+hc_sk+...``) como parte de un nombre de
    archivo o carpeta. Si entra en ``tope`` bytes queda igual (los registros de hoy
    siguen donde estaban); si no, el principio y el final con un hash corto de la
    etiqueta entera en el medio: determinista y por debajo de los 255 bytes de un
    nombre con su prefijo y sufijo. La etiqueta entera va en el panel."""
    import hashlib

    b = etiqueta.encode()
    if len(b) <= tope:
        return etiqueta
    h = hashlib.sha1(b).hexdigest()[:10]
    lado = (tope - len(h) - 2) // 2
    ini = b[:lado].decode(errors="ignore")
    fin = b[-lado:].decode(errors="ignore")
    return f"{ini}~{h}~{fin}"


def unidad_de(registro: pathlib.Path) -> str:
    """Nombre del scope de systemd de una prueba: ``q4-<registro>-<hora>``, con lo que
    systemd no acepta en un nombre de unidad cambiado por ``_``."""
    nombre = re.sub(r"[^A-Za-z0-9_.-]", "_", registro.stem)[:80]
    return f"q4-{nombre}-{time.strftime('%H%M%S')}.scope"


def comando_de_fondo(args: list[str], registro: pathlib.Path) -> list[str]:
    """El comando del proceso de fondo: dentro de su propio scope de usuario de
    systemd (``systemd-run --user --scope``, que hace exec: el pid es el mismo), asi
    systemd-oomd, si hay presion de memoria, mata la prueba y no la sesion que la
    lanzo (todo lo de una terminal comparte el scope de tmux). Sin systemd-run, o con
    ``Q4_SIN_SCOPE=1``, como antes. ``Q4_MEMORIA=16G`` le pone ese tope de memoria
    (sin swap)."""
    cmd = [sys.executable, *args]
    if os.environ.get("Q4_SIN_SCOPE") == "1" or shutil.which("systemd-run") is None:
        return cmd
    tope = []
    if os.environ.get("Q4_MEMORIA"):
        tope = ["-p", f"MemoryMax={os.environ['Q4_MEMORIA']}", "-p", "MemorySwapMax=0"]
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect",
            f"--unit={unidad_de(registro)}", *tope, *cmd]


def al_fondo(registro: pathlib.Path) -> None:
    """Con ``--fondo`` en la linea de comandos: se relanza desprendido, en su propio
    scope de systemd (``comando_de_fondo``), y sale.

    La salida del proceso va a ``registro`` con ``.salida``; el avance se ve en el
    registro y en la extension del CLI (``/testspane``).
    """
    if "--fondo" not in sys.argv:
        return
    args = [x for x in sys.argv if x != "--fondo"]
    salida = registro.with_suffix(".salida")
    salida.parent.mkdir(parents=True, exist_ok=True)
    cmd = comando_de_fondo(args, registro)
    with salida.open("w") as f:
        proc = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    scope = f", scope {cmd[5][7:]}" if cmd[0] == "systemd-run" else ""
    print(f"en segundo plano: pid {proc.pid}{scope}, salida {salida}, registro "
          f"{registro}")
    sys.exit(0)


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
        self.avisos: list[str] = []
        self._res: list[dict] = []
        self._ultimo_estado = 0.0
        self._lock = threading.Lock()
        self._fin = threading.Event()
        self._log = None
        self._id = f"{modo}-{os.getpid()}"
        # El nombre del archivo de estado (".ID.tmp" entra en 255 bytes): una etiqueta
        # con muchas llaves daba ENAMETOOLONG y la corrida quedaba sin aviso.
        self._archivo = para_archivo(self._id, 255 - len(".") - len(".tmp"))
        self._inicio = time.time()
        self._ruta = str(registro) if registro is not None else ""
        # La carpeta queda fija al construir: el latido de un Panel de prueba que no
        # se cerro publicaba en datos/t/estado cuando el fixture ya habia restaurado
        # ESTADOS (avisos falsos "receta dejo de publicar").
        self._estados = ESTADOS
        _PANELES.append(self)
        if registro is not None:
            registro.parent.mkdir(parents=True, exist_ok=True)
            self._log = registro.open("a")
            self._escribir(f"=== {modo} {time.strftime('%F %T')}")
            self._escribir(
                f"{'total':>6} | {'fase':<24} | {'en fase / tope':>14} |   detalle"
            )
        threading.Thread(target=self._latir, daemon=True).start()

    def _publicar(self, linea: str, activo: bool) -> None:
        ahora = time.time()
        estado = {
            "id": self._id,
            "modo": self.modo,
            "linea": linea,
            "activo": activo,
            "inicio": self._inicio,
            "t": ahora,
            "fase": self.fase,
            "en_fase": ahora - self.fase_t0,
            "tope": self.tope or 0,
            "detalle": plano(self._detalle())[:300],
            "registro": self._ruta,
            "resultados": self._res[-60:],
        }
        try:
            self._estados.mkdir(parents=True, exist_ok=True)
            tmp = self._estados / f".{self._archivo}.tmp"
            tmp.write_text(json.dumps(estado))
            os.replace(tmp, self._estados / f"{self._archivo}.json")
        except OSError as e:
            print(f"no pude publicar el estado: {e}", file=sys.stderr)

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
            f"| {marca} {plano(detalle)[:ANCHO_FILA]}"
        )

    def dibujar(self, forzar: bool = False) -> None:
        with self._lock:
            # Cerrado: no pisar el estado final. El latido pudo pasar su espera justo
            # antes de cerrar() y quedar esperando el candado; si publicaba, el estado
            # quedaba "activo" con el proceso ya terminado.
            if self._fin.is_set():
                return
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
            self._publicar(linea, True)
            if forzar or time.time() - self._ultimo_estado >= 20:
                self._escribir(self._fila("·", self._detalle()))
                self._ultimo_estado = time.time()

    def anotar(self, mensaje: str) -> None:
        """Un resultado: va al registro, a la linea de estado y al resumen final. Una
        fila larga no se corta: sigue en renglones ``↳`` (uno por rango, ver
        ``partir``), en el registro y en testspane."""
        with self._lock:
            piezas = partir(mensaje)
            for i, pieza in enumerate(piezas):
                fila = self._fila("»" if i == 0 else "↳", pieza)
                self._escribir(fila)
                self._res.append({
                    "t": round(time.time() - self.t0),
                    "fase": self.fase,
                    "texto": pieza if i == 0 else f"↳ {pieza}",
                })
                if not self.tty:
                    print(fila, flush=True)
            self.ultimo = mensaje
            self.resultados.append(mensaje)
        self.dibujar()

    def cerrar(self) -> None:
        # Lo que se sirve distinto de lo decidido a sabiendas (receta_q4): se repite al
        # final para que no quede perdido entre las filas.
        for aviso in self.avisos:
            self.anotar(f"al cierre    {aviso}")
        self.avisos = []
        self._fin.set()
        with self._lock:
            self.fase, self.fase_t0, self.tope = "fin", time.time(), None
            fin = self._fila("·", f"total {mmss(time.time() - self.t0)}")
            self._escribir(fin)
            self._publicar(f"[{self.modo}] terminado{fin[6:]}", False)
            if self.tty:
                sys.stdout.write("\r\x1b[2K")
                print("\n".join(self.resultados), flush=True)
            if self._log is not None:
                print(f"registro: {self._log.name}", flush=True)
                self._log.close()
                self._log = None


    def excepcion(self, mensaje: str) -> None:
        """Una fila MAL por una excepcion, este o no cerrado el panel (muchas
        herramientas cierran en un ``finally`` y la excepcion sigue despues): cerrado,
        la fila se agrega al registro y al estado publicado, que queda terminado."""
        if not self._fin.is_set():
            self.anotar(mensaje)
            self.cerrar()
            return
        with self._lock:
            fila = self._fila("»", mensaje)
            if self._ruta:
                with open(self._ruta, "a") as f:
                    f.write(fila + "\n")
            self.resultados.append(mensaje)
            self._res.append({"t": round(time.time() - self.t0), "fase": self.fase,
                              "texto": plano(mensaje)[:300]})
            self._publicar(f"[{self.modo}] terminado con {plano(mensaje)[:120]}", False)
            print(fila, flush=True)


def motivo_excepcion(e: BaseException) -> str | None:
    """``MAL excepcion <Tipo>: <primera linea>``; None si es una salida buena
    (SystemExit con codigo 0 o None)."""
    if isinstance(e, SystemExit):
        if e.code in (None, 0):
            return None
        texto = e.code if isinstance(e.code, str) else f"codigo {e.code}"
    else:
        texto = str(e)
    primera = (str(texto).strip().splitlines() or [""])[0][:160]
    return f"MAL excepcion {type(e).__name__}: {primera}"


def principal(main) -> None:
    """Corre ``main`` de una herramienta con panel: si termina por una excepcion,
    cada panel del proceso anota ``MAL excepcion <Tipo>: <primera linea>`` (el aviso
    de testspane no queda igual al de una corrida buena) y la excepcion sigue."""
    try:
        main()
    except BaseException as e:
        motivo = motivo_excepcion(e)
        if motivo is not None:
            for p in _PANELES:
                try:
                    p.excepcion(motivo)
                except Exception as otra:  # el panel no tapa la excepcion original
                    print(f"panel: no pude anotar la excepcion: {otra}",
                          file=sys.stderr)
        raise


def plano(texto: str) -> str:
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", texto).split())


ANCHO_FILA = 140
_RANGO = re.compile(r"r\d+: ")


def partir(texto: str, ancho: int = ANCHO_FILA) -> list[str]:
    """``texto`` en piezas de a lo sumo ``ancho``: corta en ``; ``; si la fila no entra
    entera, cada tramo que empieza con ``rN: `` (el dato de un rango) va en su propio
    renglon; un tramo mas largo que ``ancho`` se parte donde caiga. Nada se pierde:
    juntas, con ``; `` donde se corto en un tramo, dan el texto plano."""
    texto = plano(texto)
    if len(texto) <= ancho:
        return [texto]
    piezas: list[str] = []
    actual = ""
    for tramo in texto.split("; "):
        nuevo = f"{actual}; {tramo}" if actual else tramo
        if actual and (len(nuevo) > ancho or _RANGO.match(tramo)):
            piezas.append(actual)
            actual = tramo
        else:
            actual = nuevo
    piezas.append(actual)
    out: list[str] = []
    for pieza in piezas:
        while len(pieza) > ancho:
            out.append(pieza[:ancho])
            pieza = pieza[ancho:]
        out.append(pieza)
    return out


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
            m = re.search(filas, linea)
            if m:  # con un grupo ``fila``, solo eso (pytest -s la pega a sus puntos)
                texto = m.group("fila") if "fila" in m.groupdict() else linea
                panel.anotar(plano(texto))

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
