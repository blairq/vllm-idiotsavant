"""RSI por vueltas con el Qwen4 local: mide, descubre, planifica, reejecuta, entrena,
cuantiza, vuelve a medir y decide, sin supervisión.

    rsi_q4.py chequear NOMBRE                 (no cambia nada: qué falta y cómo)
    rsi_q4.py estimar NOMBRE
    rsi_q4.py correr NOMBRE [--vueltas N] [--hasta ETAPA] [--desde ETAPA] \\
        [--permitir-limpiar] [--tareas ARCHIVO] [--config rsi.toml] --fondo
    rsi_q4.py estado NOMBRE
    rsi_q4.py resumen NOMBRE
    rsi_q4.py op NOMBRE ORDEN [ARG]           (las órdenes del operador, a mano)
    rsi_q4.py correr NOMBRE --simular ESCENARIO.json --raiz DIR   (CPU, sin placa)

Estado en ``datos/t/rsi/NOMBRE/``: ``rsi.json`` (parámetros, partición, huellas),
``estado.json`` (vuelta, modelo vigente, parada), ``creados.jsonl`` (lo que escribió
la corrida, con lo regenerable marcado), ``operador.jsonl``, ``resumen.md`` y
``resumen.json``; por vuelta ``vuelta_NN/`` con un registro por etapa cerrada
(``etapas/NN_ETAPA.json``) e ``informe_q4.md``.

Etapas de cada vuelta (``ETAPAS``):

1. ``medir``: las tareas apartadas, arnés normal, S semillas, con el modelo vigente
   (desde la vuelta 2 es la medición ``medir_nuevo`` de la vuelta adoptada).
2. ``descubrir``: las de entrenamiento con el arnés normal y con reintento.
3. ``planificar``: planes y revisión (fabrica_rsr_q4.py).
4. ``reejecutar``: arnés guiado por cada plan aceptado.
5. ``exportar``: trayectorias (sin la guía) y ``ajuste_datos_q4.py``.
6. ``entrenar``: LoRA (``--modo repartido``) con el servidor ABAJO.
7. ``cuantizar``: fusión por índice, calibrar ‖ cuantizar con
   ``--reusar-expertos`` (los W4 enrutados no cambian), servible armado con enlaces
   al vigente y verificación de cada capa, con el servidor ABAJO.
8. ``medir_nuevo``: las mismas apartadas con el candidato.
9. ``decidir``: se adopta si mejora al menos ``margen`` sobre ``pares`` pares
   (tarea, semilla) y empiezan a resolverse más tareas de las que dejan de
   resolverse; si no, se descarta y la corrida para.

Cada regla tiene su parámetro (``Parametros``) y su parada con motivo escrito
(``QUE_HACER``). El Qwen4 también opera el proceso: ante una falta (filas,
imágenes, disco) o una etapa que falla con el servidor arriba, el script le abre una
sesión (``Operador``, prompt ``rsi/operador_v1.md``) y el modelo elige órdenes de
``Ordenes``, que son las únicas con efecto y llevan sus barandas en el código. Con
el servidor abajo (entrenar, cuantizar) no hay operador: las reglas fijas deciden.
Al cerrar cada vuelta el Qwen4 escribe ``informe_q4.md`` (opinión, sin efecto).

La única red del proceso: el servidor local (``ClienteLocal`` solo acepta
127.0.0.1/localhost) y las descargas de la lista cerrada (``bajar``: Hugging Face
por ``huggingface.co`` e imágenes del registro de Docker), que ejecuta el script.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fnmatch
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

PROMPT_OPERADOR = AQUI / "rsi" / "operador_v1.md"
PROMPT_INFORME = AQUI / "rsi" / "informe_v1.md"

ETAPAS = ("medir", "descubrir", "planificar", "reejecutar", "exportar", "entrenar",
          "cuantizar", "medir_nuevo", "decidir")
NUM = {e: i + 1 for i, e in enumerate(ETAPAS)}
# Qué modelo sirve en cada etapa; None: servidor abajo (sin operador).
SERVIDO_EN = {"medir": "vigente", "descubrir": "vigente", "planificar": "vigente",
              "reejecutar": "vigente", "exportar": "vigente", "entrenar": None,
              "cuantizar": None, "medir_nuevo": "candidato", "decidir": "candidato"}
# GB que escribe cada etapa (camino real; README de la receta y fusionar_ajuste).
ESCRIBE_GB = {"medir": 1.0, "descubrir": 2.0, "planificar": 0.2, "reejecutar": 2.0,
              "exportar": 2.0, "entrenar": 1.0, "cuantizar": 2.8 + 32.6 + 20.0,
              "medir_nuevo": 1.0, "decidir": 0.0}
HOSTS_DESCARGA = ("huggingface.co",)
REGISTRO_DOCKER = "docker.io"

QUE_HACER = {
    "FILAS": "Faltan las filas del dataset de tareas. Bajarlas con "
             "`rsi_q4.py op NOMBRE bajar filas:...` (la lista sale en `chequear`) o "
             "pasar `--tareas ARCHIVO`, y volver a lanzar `correr`.",
    "IMAGENES": "Faltan imágenes exportadas de las tareas. `rsi_q4.py op NOMBRE "
                "bajar imagen:X` y `op NOMBRE exportar-imagen imagen:X` (la lista "
                "sale en `chequear`), y volver a lanzar `correr`.",
    "DISCO": "No hay disco para la etapa sin bajar del piso. Liberar espacio fuera "
             "de la corrida, o volver a lanzar con `--permitir-limpiar` para que se "
             "borre lo regenerable de vueltas ya superadas, y volver a lanzar.",
    "RAM": "No hay memoria libre para la etapa. Cerrar procesos propios que "
           "ocupen RAM (no el java) y volver a lanzar `correr`.",
    "ETAPA_FALLO": "Una etapa falló. Leer el motivo y el registro de la etapa; "
                   "corregir la causa y volver a lanzar `correr`: retoma en esa "
                   "etapa.",
    "POCAS_DESCUBIERTAS": "Se resolvieron muy pocas tareas de entrenamiento: no hay "
                          "de dónde sacar trayectorias. Usar más tareas (`--tareas` "
                          "o `piloto_tareas` en `--parametros`) en una corrida nueva.",
    "POCAS_TRAYECTORIAS": "Quedaron menos trayectorias que el mínimo. Subir k o m o "
                          "las tareas en una corrida nueva.",
    "PERDIDA": "La pérdida de validación no bajó o dio NaN: el candidato no se "
               "usa. Revisar `vuelta_NN/entrenar/metricas.jsonl`; bajar la tasa en "
               "una corrida nueva.",
    "VERIFICACION": "El modelo cuantizado no pasó la verificación: no se sirve. "
                    "Ver `vuelta_NN/etapas/07_cuantizar.json` y el registro.",
    "NO_MEJORA": "La medición del candidato no superó el margen: se descartó y la "
                 "corrida terminó. El modelo vigente es el de la última vuelta "
                 "adoptada (ver `resumen.md`).",
    "TOPE_TIEMPO": "Una etapa o la vuelta pasó su tope de tiempo. Volver a lanzar "
                   "`correr` retoma donde quedó; subir el tope en `--parametros` "
                   "si hace falta.",
    "TOPE_VUELTAS": "Se hicieron todas las vueltas pedidas. Para seguir: `correr` "
                    "con `--vueltas` mayor.",
    "OPERADOR_PARO": "El operador pidió parar (motivo en la fila). Leer "
                     "`operador.jsonl`, corregir y volver a lanzar `correr`.",
    "OPERADOR_TOPE": "La sesión del operador pasó su tope de órdenes o de tiempo. "
                     "Leer `operador.jsonl`, resolver a mano y volver a lanzar.",
    "SIN_OPERADOR": "Hacía falta el operador y el servidor no respondió. Ver el "
                    "registro del servidor y volver a lanzar.",
    "HUELLA": "Las tareas o la partición no son las registradas al empezar: no se "
              "mezclan corridas. Usar otro NOMBRE.",
    "APARTADAS": "Una trayectoria es de una tarea apartada: no se entrena con ella. "
                 "Es un error del script; no seguir sin revisarlo.",
    "SERVIDOR": "El servidor no hizo lo pedido (no bajó antes de entrenar, no "
                "volvió a estar sano o falló su comando). Ver el motivo, revisar "
                "el servidor a mano y volver a lanzar `correr`.",
    "BASE_PROTEGIDA": "Algo del RSI quiso escribir o borrar fuera de la carpeta "
                      "de la corrida (el modelo base, datos/q4-*, el engine). "
                      "No se escribió nada. Es un error del script: no seguir "
                      "sin revisarlo.",
    "BASE_CAMBIO": "El modelo base cambió desde que se creó la corrida (el motivo "
                   "dice qué archivos). El puntero quedó en lo último sano. "
                   "Restaurar la base o crear una corrida nueva.",
    "HARDWARE": "El hardware declarado en la configuración no es uno que la "
                "cuenta del entrenador cubra (hoy: 2 placas de 24 GiB), o la "
                "cuenta no entra. No se empieza.",
}
# Las que el operador puede intentar resolver (con el servidor arriba).
OPERABLES = ("FILAS", "IMAGENES", "DISCO", "ETAPA_FALLO")
FINALES = ("NO_MEJORA", "TOPE_VUELTAS")
ORDENES_OPERADOR = ("espacio", "bajar", "exportar-imagen", "limpiar", "reintentar",
                    "seguir", "parar")


@dataclasses.dataclass
class Parametros:
    """Las reglas, con valores por defecto conservadores (``--parametros`` los
    cambia al crear la corrida)."""
    semilla: int = 20261208
    piloto_tareas: int = 40
    max_imagenes: int = 4
    lenguajes: tuple = ("py",)
    frac_apartadas: float = 0.3
    semillas_medida: int = 3
    margen: float = 0.05
    min_pares: int = 30
    min_descubiertas: int = 3
    min_trayectorias: int = 8
    k: int = 2
    m: int = 2
    tope_rondas: int = 3
    piso_gb: float = 60.0
    # GB por proceso; cada proceso pesado corre en un scope con ese MemoryMax.
    # entrenar: la cuenta de ``entrenar_ajuste_q4.py --solo-cuenta`` (12,5 GiB de
    # entradas + 10,7 GiB de tabla PLE por mmap = 24,9 GB) más 3 de margen;
    # ``chequear`` la recalcula. cuantizar: calibrar y cuantizar a la par, cada uno
    # con este tope; *estimado*, sin medición (la receta lo tiene PENDIENTE).
    ram_gb: float = 12.0
    ram_entrenar_gb: float = 28.0
    ram_cuantizar_gb: float = 16.0
    tam_imagen_gb: float = 10.0
    vueltas: int = 3
    tope_vuelta_h: float = 48.0
    topes_h: dict = dataclasses.field(default_factory=lambda: {
        "medir": 8, "descubrir": 12, "planificar": 4, "reejecutar": 12,
        "exportar": 2, "entrenar": 12, "cuantizar": 12, "medir_nuevo": 8,
        "decidir": 1, "preparar": 6})
    operador_ordenes: int = 12
    operador_min: float = 30.0
    reintentos_etapa: int = 1
    pasos_entrenar: int = 0
    epocas: int = 1
    fuentes_filas: list = dataclasses.field(default_factory=lambda: [
        {"id": "filas:SWE-smith", "repo": "SWE-bench/SWE-smith",
         "patron": "data/*.parquet", "revision": "main", "gb": 1.0}])

    @classmethod
    def de(cls, d: dict) -> Parametros:
        campos = {f.name for f in dataclasses.fields(cls)}
        malos = sorted(set(d) - campos)
        if malos:
            raise SystemExit(f"parámetros desconocidos: {malos}")
        p = cls(**d)
        p.lenguajes = tuple(p.lenguajes)
        return p


class Parada(Exception):
    def __init__(self, codigo: str, motivo: str) -> None:
        super().__init__(f"{codigo}: {motivo}")
        self.codigo, self.motivo = codigo, motivo


class CorteSimulado(BaseException):
    """Un corte a mitad de etapa en ``--simular`` (como un kill)."""


# ------------------------------------------------------------ la guarda

# Las únicas carpetas donde el RSI escribe, renombra o borra: la de la corrida y
# los temporales propios (``permitir``). Todo lo demás (el modelo base, el repo
# del modelo, datos/q4-*, la carpeta del engine) es de solo lectura para el RSI.
_PERMITIDAS: list[str] = []


def permitir(raiz: pathlib.Path) -> None:
    r = os.path.realpath(raiz)
    if r not in _PERMITIDAS:
        _PERMITIDAS.append(r)


def _adentro(real: str) -> bool:
    return any(real == r or real.startswith(r + os.sep) for r in _PERMITIDAS)


def seguro(ruta: pathlib.Path, borrar: bool = False) -> pathlib.Path:
    """``ruta`` si se puede escribir (o, con ``borrar``, desenlazar) sin tocar nada
    fuera de la corrida; si no, ``Parada("BASE_PROTEGIDA")``. Resuelve la carpeta
    (enlaces incluidos); para escribir, además, ``ruta`` no puede ser un enlace que
    salga de la corrida ni un archivo con otro nombre (enlace duro): escribirlo
    cambiaría el original. Borrar un enlace o un enlace duro solo quita el nombre."""
    ruta = pathlib.Path(ruta)
    final = os.path.join(os.path.realpath(ruta.parent), ruta.name)
    if not _adentro(final):
        raise Parada("BASE_PROTEGIDA", f"{ruta}: queda en {final}, fuera de la "
                                       f"corrida")
    if borrar:
        return ruta
    if os.path.islink(final) and not _adentro(os.path.realpath(final)):
        raise Parada("BASE_PROTEGIDA", f"{ruta}: es un enlace a "
                                       f"{os.path.realpath(final)}; escribirlo "
                                       f"cambiaría el original")
    if os.path.isfile(final) and os.stat(final).st_nlink > 1:
        raise Parada("BASE_PROTEGIDA", f"{ruta}: comparte el archivo físico con "
                                       f"otro nombre (enlace duro); no se abre para "
                                       f"escribir")
    return ruta


def crear_dir(ruta: pathlib.Path) -> pathlib.Path:
    seguro(ruta).mkdir(parents=True, exist_ok=True)
    return ruta


def borrar(ruta: pathlib.Path) -> None:
    """Desenlaza ``ruta`` (archivo, enlace o carpeta entera): nunca sigue un enlace
    (``rmtree`` quita los enlaces de adentro sin entrar)."""
    seguro(ruta, borrar=True)
    if ruta.is_symlink() or ruta.is_file():
        ruta.unlink()
    elif ruta.is_dir():
        shutil.rmtree(ruta)


def enlazar(ruta: pathlib.Path, destino: pathlib.Path) -> None:
    seguro(ruta).symlink_to(destino)


def revisar_salidas(cmd: list[str]) -> None:
    """Las rutas de salida de una herramienta (``--salida``, ``--trabajo``) quedan
    adentro de la corrida antes de lanzarla."""
    for i, x in enumerate(cmd[:-1]):
        if x in ("--salida", "--trabajo"):
            seguro(pathlib.Path(cmd[i + 1]))


# ------------------------------------------------------------ archivos

def escribir_json(ruta: pathlib.Path, dato) -> None:
    crear_dir(ruta.parent)
    tmp = seguro(ruta.with_name(ruta.name + ".tmp"))
    seguro(ruta)
    tmp.write_text(json.dumps(dato, indent=1, ensure_ascii=False, sort_keys=True)
                   + "\n", encoding="utf-8")
    os.replace(tmp, ruta)


def leer_json(ruta: pathlib.Path, defecto=None):
    if not ruta.is_file():
        return defecto
    return json.loads(ruta.read_text(encoding="utf-8"))


def anexar(ruta: pathlib.Path, dato: dict) -> None:
    crear_dir(ruta.parent)
    with open(seguro(ruta), "a", encoding="utf-8") as f:
        f.write(json.dumps(dato, ensure_ascii=False, sort_keys=True) + "\n")


def leer_jsonl(ruta: pathlib.Path) -> list[dict]:
    if not ruta.is_file():
        return []
    return [json.loads(x) for x in ruta.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rango(semilla: int, tid: str) -> str:
    return sha(f"{semilla}:{tid}".encode())


def partir(ids: list[str], semilla: int, frac: float) -> tuple[list, list]:
    """(entrenamiento, apartadas): por el sha de semilla:id, fija y registrada."""
    orden = sorted(ids, key=lambda t: rango(semilla, t))
    n = max(1, round(frac * len(orden)))
    return sorted(orden[n:]), sorted(orden[:n])


def elegir_piloto(filas: list[dict], p: Parametros) -> list[dict]:
    """Hasta ``piloto_tareas`` filas de a lo sumo ``max_imagenes`` imágenes, en el
    orden fijo del sha de la semilla."""
    import fabrica_tareas_q4 as FT

    ok = [f for f in filas if FT._lenguaje(f) in p.lenguajes and f.get("image_name")]
    imagenes = sorted({f["image_name"] for f in ok},
                      key=lambda i: rango(p.semilla, i))[:p.max_imagenes]
    dentro = [f for f in ok if f["image_name"] in imagenes]
    dentro.sort(key=lambda f: rango(p.semilla, f["instance_id"]))
    return dentro[:p.piloto_tareas]


# ------------------------------------------------------------ guardas

def libre_real(ruta: pathlib.Path) -> float:
    while not ruta.exists():
        ruta = ruta.parent
    return shutil.disk_usage(ruta).free / 1e9


def ram_disponible_real() -> float:
    for linea in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if linea.startswith("MemAvailable:"):
            return int(linea.split()[1]) / 1e6
    return 0.0


def rss_grupo_gb(pgid: int) -> float:
    total = 0
    for d in pathlib.Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if os.getpgid(int(d.name)) != pgid:
                continue
            for linea in (d / "status").read_text().splitlines():
                if linea.startswith("VmRSS:"):
                    total += int(linea.split()[1])
        except (OSError, ProcessLookupError, ValueError):
            continue
    return total / 1e6


def correr_procesos(cmds: list[list[str]], registro: pathlib.Path, tope_s: float,
                    ram_gb: float, entorno: dict | None = None,
                    scope: bool = False) -> None:
    """Corre ``cmds`` a la vez, cada uno en su grupo, con su salida en
    ``registro``; corta todos si uno falla, si el RSS de alguno pasa ``ram_gb`` o si
    pasa ``tope_s``. Levanta ``Parada`` con el motivo. Con ``scope`` cada uno va en
    un scope de usuario con MemoryMax = ``ram_gb`` y sin swap: si se pasa, muere
    él y no la máquina."""
    crear_dir(registro.parent)
    env = {**os.environ, **(entorno or {})}
    for c in cmds:
        revisar_salidas(c)
    log = open(seguro(registro), "a", encoding="utf-8")  # noqa: SIM115
    procs, nombres = [], {}
    try:
        for c in cmds:
            nombre = os.path.basename(c[1])
            if scope:
                c = ["systemd-run", "--user", "--scope", "-q", "-p",
                     f"MemoryMax={int(ram_gb * 1e9)}", "-p", "MemorySwapMax=0", *c]
            log.write(f"$ {' '.join(c)}\n")
            log.flush()
            procs.append(subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT,
                                          env=env, start_new_session=True))
            nombres[procs[-1].pid] = nombre
        t0, motivo = time.time(), None
        while motivo is None and any(p.poll() is None for p in procs):
            for p in procs:
                if p.poll() not in (None, 0):
                    motivo = ("ETAPA_FALLO", f"{nombres[p.pid]} "
                              f"terminó con código {p.returncode} (ver {registro})")
                elif p.poll() is None and rss_grupo_gb(p.pid) > ram_gb:
                    motivo = ("RAM", f"{nombres[p.pid]} pasó "
                              f"{ram_gb:.0f} GB de RSS: cortado")
            if time.time() - t0 > tope_s:
                motivo = ("TOPE_TIEMPO", f"pasó el tope de {tope_s / 3600:.1f} h")
            time.sleep(1)
        if motivo is None:
            for p in procs:
                if p.returncode:
                    motivo = ("ETAPA_FALLO", f"{nombres[p.pid]} "
                              f"terminó con código {p.returncode} (ver {registro})")
        if motivo:
            raise Parada(*motivo)
    finally:
        for p in procs:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        log.close()


class Reloj:
    def __init__(self, tope_s: float) -> None:
        self.t0, self.tope = time.time(), tope_s

    def resta(self) -> float:
        return self.tope - (time.time() - self.t0)

    def revisar(self, etapa: str) -> None:
        if self.resta() < 0:
            raise Parada("TOPE_TIEMPO", f"{etapa} pasó su tope de "
                                        f"{self.tope / 3600:.1f} h")


# ------------------------------------------------------------ servidor local

def es_local(url: str) -> bool:
    return urllib.parse.urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")


class ClienteLocal:
    """Pedidos al servidor local del Qwen4 y a ningún otro lado (sin proxies)."""

    def __init__(self, url: str, servido: str, tope: float = 900.0,
                 clave: str | None = None) -> None:
        if not es_local(url):
            raise ValueError(f"{url} no es el servidor local")
        self.url, self.servido, self.tope = url.rstrip("/"), servido, tope
        self._clave = clave or "fabrica-local"
        self._abrir = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __repr__(self) -> str:
        return f"ClienteLocal({self.url}, {self.servido})"

    def chat(self, mensajes: list[dict], muestreo: dict, semilla: int) -> str:
        cuerpo = {"model": self.servido, "stream": False, "seed": semilla,
                  "messages": mensajes, **muestreo}
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions", json.dumps(cuerpo).encode(),
            {"Content-Type": "application/json",
             "Authorization": f"Bearer {self._clave}"})
        with self._abrir.open(req, timeout=self.tope) as r:
            resp = json.loads(r.read())
        return ((resp.get("choices") or [{}])[0].get("message") or {}).get(
            "content") or ""


MUESTREO_OPERADOR = {"temperature": 0.3, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                     "max_tokens": 2048}
MUESTREO_INFORME = {"temperature": 0.5, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                    "max_tokens": 2048}


def objeto_json(texto: str) -> dict:
    t = texto.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    d = json.loads(t)
    if not isinstance(d, dict):
        raise ValueError("no es un objeto")
    return d


def leer_clave(s: dict) -> str | None:
    """La clave de API del servidor, en tiempo de ejecución: de la variable
    ``clave_env`` o, si no está, de la línea ``CLAVE=...`` de ``clave_archivo`` (solo
    esa línea). Nunca se escribe en ningún lado."""
    nombre = s.get("clave_env") or ""
    if nombre and os.environ.get(nombre):
        return os.environ[nombre]
    archivo = s.get("clave_archivo") or s.get("env_engine") or ""
    if nombre and archivo and pathlib.Path(archivo).is_file():
        for linea in pathlib.Path(archivo).read_text().splitlines():
            if linea.strip().startswith(nombre + "="):
                return linea.split("=", 1)[1].strip().strip("'\"")
    return None


# ------------------------------------------------------------ servidores

class Servidor:
    """subir / bajar / salud / cambiar modelo. ``subir`` deja arriba el modelo del
    último ``cambiar_modelo``."""

    deja_arriba_al_parar = False

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.modelo: dict | None = None

    def cambiar_modelo(self, modelo: dict) -> None:
        self.modelo = modelo

    def subir(self) -> None:
        raise NotImplementedError

    def bajar(self) -> None:
        raise NotImplementedError

    def salud(self) -> tuple[bool, str]:
        raise NotImplementedError


class ServidorFalso(Servidor):
    """``--simular``: el servidor del escenario siempre responde; subir y bajar
    solo se anotan."""

    arriba = False

    def subir(self) -> None:
        self.arriba = True
        self.ctx.motor._anotar("servidor", self.modelo["nombre"])

    def bajar(self) -> None:
        self.arriba = False
        self.ctx.motor._anotar("servidor", "abajo")

    def salud(self) -> tuple[bool, str]:
        return self.arriba, "falso"


class _ConOpencode(Servidor):
    """La config de opencode y la caja probada de fabrica_correr_q4.servidor (que
    con ``ya_arriba`` no levanta nada)."""

    def __init__(self, ctx, motor) -> None:
        super().__init__(ctx)
        self.motor = motor
        self.pila = contextlib.ExitStack()

    def _entrar(self) -> None:
        import fabrica_correr_q4 as FC

        carpeta = self.ctx.corrida.raiz / "servidor" / self.modelo["nombre"]
        crear_dir(carpeta)
        c, m = self.pila.enter_context(FC.servidor(
            self.motor.a, self.motor.datos, self.ctx.panel, carpeta))
        self.motor.config, self.motor.modelo_agente = c, m

    def salud(self) -> tuple[bool, str]:
        req = urllib.request.Request(f"{self.motor.a.url}/v1/models")
        clave = leer_clave(self.ctx.config().get("servidor") or {})
        if clave:
            req.add_header("Authorization", f"Bearer {clave}")
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                    req, timeout=15) as r:
                ids = [x.get("id") for x in json.loads(r.read()).get("data", [])]
        except (OSError, urllib.error.URLError, ValueError) as e:
            return False, f"{type(e).__name__}"
        ok = self.motor.a.servido in ids
        return ok, f"sirve {ids}" if ok else f"no sirve {self.motor.a.servido}"


class ServidorPropio(_ConOpencode):
    """El servidor del fork (``servir_q4.sh`` por fabrica_correr_q4.servidor), con
    el checkpoint en ``MODELO``; lo levanta y lo baja el script."""

    def subir(self) -> None:
        from opencode_red import poner_clave

        poner_clave(None)
        self.motor.a.ya_arriba = False
        os.environ["MODELO"] = self.modelo["servible"]
        self._entrar()

    def bajar(self) -> None:
        self.pila.close()
        self.pila = contextlib.ExitStack()


class ServidorEngine(_ConOpencode):
    """Un servidor de un orquestador, por comandos configurables (``subir``,
    ``bajar``); el modelo se elige con un enlace (``puntero``) que el servidor lee
    al arrancar. Al parar la corrida queda ARRIBA con el modelo vigente."""

    deja_arriba_al_parar = True

    def __init__(self, ctx, motor, conf: dict) -> None:
        super().__init__(ctx, motor)
        self.conf = conf
        motor.a.url = conf.get("url", motor.a.url)
        motor.a.servido = conf.get("nombre_servido", motor.a.servido)
        if not es_local(motor.a.url):
            raise SystemExit(f"{motor.a.url}: el engine se consulta por su "
                             f"dirección local")
        from opencode_red import poner_clave

        poner_clave(leer_clave(conf))

    def puntero(self) -> pathlib.Path:
        return self.ctx.corrida.raiz / self.conf.get("puntero", "actual")

    def cambiar_modelo(self, modelo: dict) -> None:
        """Antes de mover el puntero: el servible nuevo completo. El anterior
        queda anotado para volver si el nuevo no levanta."""
        ok, texto = verificar_servible(pathlib.Path(modelo["servible"]),
                                       self.conf.get("borrador"))
        if not ok:
            raise Parada("SERVIDOR", f"{modelo['nombre']}: servible incompleto, el "
                                     f"puntero no se mueve: {texto}")
        p = self.puntero()
        self.anterior = os.path.realpath(p) if p.is_symlink() else None
        super().cambiar_modelo(modelo)
        apuntar(p, pathlib.Path(modelo["servible"]))

    def _comando(self, clave: str) -> None:
        cmd = list(self.conf.get(clave) or [])
        if not cmd:
            raise Parada("SERVIDOR", f"falta servidor.{clave} en la configuración")
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=60 * float(self.conf.get("tope_comando_min", 10)))
        if r.returncode:
            raise Parada("SERVIDOR", f"{' '.join(cmd)}: código {r.returncode}")

    def subir(self) -> None:
        """Si ya está sano y lo último que subió esta corrida es el mismo modelo,
        lo usa; si no, lo baja y lo sube para que lea el puntero."""
        registro = self.ctx.corrida.raiz / "engine.json"
        ultimo = (leer_json(registro, {}) or {}).get("servible")
        ultimo = os.path.realpath(ultimo) if ultimo else None
        este = os.path.realpath(self.modelo["servible"])
        if (ultimo is None and self.modelo.get("vuelta") == 0
                and self.revisar_puntero()[0]):
            # El modelo de partida: el dueño reinició el engine con el puntero
            # (que ya daba este servible al crear la corrida), como pide chequear.
            ultimo = este
        sano = self.salud()[0]
        if sano and ultimo != este:
            self._base_o_volver()
            self._comando("bajar")
            sano = False
        if not sano:
            self._base_o_volver()
            if not self._reiniciar():
                self._volver(registro)
        escribir_json(registro, {"servible": este,
                                 "nombre": self.modelo["nombre"]})
        self.motor.a.ya_arriba = True
        self._entrar()

    def _base_o_volver(self) -> None:
        """La base intacta antes de reiniciar; si cambió, el puntero vuelve a lo
        último sano y la corrida para (``BASE_CAMBIO``)."""
        try:
            revisar_base(self.ctx)
        except Parada:
            anterior = getattr(self, "anterior", None)
            if anterior:
                apuntar(self.puntero(), pathlib.Path(anterior))
            raise

    def _reiniciar(self) -> bool:
        """``subir`` y esperar salud hasta el tope; False si no quedó sano."""
        try:
            self._comando("subir")
        except Parada:
            return False
        tope = time.time() + 60 * float(self.conf.get("tope_subir_min", 30))
        while not self.salud()[0]:
            if time.time() > tope:
                return False
            time.sleep(10)
        return True

    def _volver(self, registro: pathlib.Path) -> None:
        """El modelo nuevo no levantó: el puntero vuelve al anterior, el engine se
        sube con ese y la corrida para. El dueño no se queda sin servicio."""
        nombre = self.modelo["nombre"]
        anterior = getattr(self, "anterior", None)
        if not anterior or anterior == os.path.realpath(self.modelo["servible"]):
            raise Parada("SERVIDOR", f"el engine no quedó sano con {nombre} y no hay "
                                     f"un modelo anterior al que volver")
        apuntar(self.puntero(), pathlib.Path(anterior))
        with contextlib.suppress(Parada):
            self._comando("bajar")
        ok = self._reiniciar()
        escribir_json(registro, {"servible": anterior, "nombre": "anterior"}
                      if ok else {})
        raise Parada("SERVIDOR", f"el engine no quedó sano con {nombre} en "
                                 f"{self.conf.get('tope_subir_min', 30)} min: el "
                                 f"puntero volvió a {anterior} y el engine "
                                 f"{'está arriba con ese' if ok else
                                    'TAMPOCO levantó con ese'}")

    def bajar(self) -> None:
        self.pila.close()
        self.pila = contextlib.ExitStack()
        self._comando("bajar")
        escribir_json(self.ctx.corrida.raiz / "engine.json", {})

    def memoria_gb(self) -> tuple[float | None, str]:
        """La RAM que ocupa el contenedor del engine (``docker stats``, solo
        lectura; ``servidor.contenedor``): la que libera al bajarlo."""
        nombre = self.conf.get("contenedor") or ""
        if not nombre:
            return None, "sin servidor.contenedor"
        try:
            r = subprocess.run(["docker", "stats", "--no-stream", "--format",
                                "{{.MemUsage}}", nombre], capture_output=True,
                               text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            return None, type(e).__name__
        return memoria_docker(r.stdout) if not r.returncode else (
            None, f"docker stats: código {r.returncode}")

    def revisar_puntero(self) -> tuple[bool, str]:
        """Que el archivo de entorno del engine apunte a ``puntero`` (lee solo la
        línea de esa variable)."""
        env = self.conf.get("env_engine") or ""
        var = self.conf.get("variable_puntero") or ""
        if not env or not var:
            return False, "sin servidor.env_engine o servidor.variable_puntero"
        if not pathlib.Path(env).is_file():
            return False, f"no existe {env}"
        for linea in pathlib.Path(env).read_text().splitlines():
            if linea.strip().startswith(var + "="):
                valor = linea.split("=", 1)[1].strip().strip("'\"")
                ok = valor == str(self.puntero())
                return ok, (f"{var} apunta al puntero" if ok else
                            f"{var}={valor}; tiene que ser {self.puntero()}")
        return False, f"{env} no tiene {var}= (agregar {var}={self.puntero()})"


def comandos_cuantizar(mod: dict, fus: pathlib.Path, trabajo: pathlib.Path,
                       w4: pathlib.Path, expertos: str) -> list[list[str]]:
    """calibrar (cuda:0) ‖ cuantizar (cuda:1) de la receta, con los expertos W4 de
    ``expertos`` reusados."""
    comunes = ["--modelo", str(fus), "--ple", mod["ple_fp8"], "--servida-de",
               mod["servida"], "--calib", mod["calib"], "--muestras", "368",
               "--dtype", "fp16", "--n0", "2048", "--hilos", "8", "--apartar",
               "2", "--trabajo", str(trabajo), "--salida", str(w4)]
    q = str(AQUI / "cuantizar_q4.py")
    return [[sys.executable, q, "calibrar", *comunes, "--dispositivo", "cuda:0"],
            [sys.executable, q, "cuantizar", *comunes, "--dispositivo", "cuda:1",
             "--reusar-expertos", expertos]]


_UNIDADES = {"B": 1e-9, "KiB": 2**10 / 1e9, "MiB": 2**20 / 1e9, "GiB": 2**30 / 1e9,
             "TiB": 2**40 / 1e9, "kB": 1e-6, "MB": 1e-3, "GB": 1.0}


def memoria_docker(texto: str) -> tuple[float | None, str]:
    """``18.5GiB / 32GiB`` (columna MemUsage de ``docker stats``) -> GB usados."""
    m = re.match(r"\s*([\d.]+)\s*([A-Za-z]+)\s*/", texto)
    if not m or m.group(2) not in _UNIDADES:
        return None, f"no se entiende {texto.strip()[:40]!r}"
    return float(m.group(1)) * _UNIDADES[m.group(2)], "docker stats"


# ------------------------------------------------------------ la base intacta

NO_HUELLA = ("README.md", "LICENSE")
DIRS_HUELLA = ("cabeza", "dflash2")
SHA_CHICO = 4 * 2**20


def archivos_base(d: pathlib.Path) -> list[pathlib.Path]:
    """Lo que forma un modelo: los archivos de arriba (sin ocultos ni README) y
    los de ``cabeza/`` y ``dflash2/``; las demás carpetas (código, receta) no."""
    if d.is_file():
        return [d]
    out = []
    for p in sorted(d.iterdir()):
        if p.name.startswith(".") or p.name in NO_HUELLA:
            continue
        if p.is_file():
            out.append(p)
        elif p.is_dir() and p.name in DIRS_HUELLA:
            out += sorted(x for x in p.rglob("*") if x.is_file())
    return out


def _sha_archivo(f: pathlib.Path) -> str | None:
    """sha256 de la cabecera de un .safetensors o del archivo entero si es chico;
    None para los grandes que no son safetensors (se comparan por stat)."""
    with f.open("rb") as fh:
        if f.suffix == ".safetensors":
            n = struct.unpack("<Q", fh.read(8))[0]
            return hashlib.sha256(fh.read(n)).hexdigest()
        if f.stat().st_size <= SHA_CHICO:
            return hashlib.sha256(fh.read()).hexdigest()
    return None


def huella_base(rutas: dict[str, str]) -> dict:
    """Tamaño, inodo, mtime y sha256 (cabeceras y archivos chicos) de cada
    archivo de los modelos de partida, sin leer los pesos."""
    out: dict = {}
    vistas: set[str] = set()
    for nombre, r in sorted(rutas.items()):
        real = os.path.realpath(r)
        if real in vistas:
            continue
        vistas.add(real)
        d = pathlib.Path(r)
        if not d.exists():
            out[nombre] = None
            continue
        for f in archivos_base(d):
            st = f.stat()
            rel = f.relative_to(d) if d.is_dir() else f.name
            out[f"{nombre}:{rel}"] = [st.st_size, st.st_ino, st.st_mtime_ns,
                                      _sha_archivo(f)]
    return out


def rutas_base(conf: dict) -> dict[str, str]:
    if conf.get("base"):
        return conf["base"]
    vig = (conf.get("vigente_inicial") or {}).get("servible")
    return {**(conf.get("modelos") or {}), **({"vigente_inicial": vig} if vig
                                                else {})}


def diferencias_base(antes: dict, ahora: dict) -> list[str]:
    out = []
    for k in sorted(set(antes) | set(ahora)):
        if antes.get(k) != ahora.get(k):
            que = ("falta" if k not in ahora else "nuevo" if k not in antes
                   else "cambió")
            out.append(f"{k}: {que}")
    return out


def revisar_base(ctx) -> int:
    """La base como al crear la corrida; si no, ``Parada("BASE_CAMBIO")``.
    Devuelve cuántos archivos revisó."""
    guardada = leer_json(ctx.corrida.raiz / "base_huella.json")
    if guardada is None:
        return 0
    ahora = huella_base(rutas_base(ctx.corrida.conf))
    dif = diferencias_base(guardada, ahora)
    if dif:
        raise Parada("BASE_CAMBIO", f"{len(dif)} diferencias con la huella de la "
                                    f"base: {dif[:3]}")
    return len(ahora)


def fila_base(ctx) -> str:
    """Fila de ``chequear`` y ``ensayo``: la base igual que al crear."""
    if not (ctx.corrida.raiz / "base_huella.json").is_file():
        n = len(huella_base(rutas_base(ctx.corrida.conf)))
        return (f"ok  base intacta: la corrida no existe todavía; al crearla se "
                f"guarda la huella de {n} archivos")
    try:
        n = revisar_base(ctx)
    except Parada as p:
        return f"MAL base intacta: {p.codigo} {p.motivo}"
    return (f"ok  base intacta: {n} archivos con el mismo tamaño, inodo, mtime y "
            f"sha256 de cabeceras que al crear la corrida")


def verificar_servible(serv: pathlib.Path, borrador: str | None = None
                       ) -> tuple[bool, str]:
    """Completo para servir: sin enlaces rotos, config, índice con todos sus
    archivos, ``cabeza/`` si la trae y el borrador accesible."""
    if not serv.is_dir():
        return False, f"no existe {serv}"
    rotos = [p.name for p in serv.iterdir() if not p.exists()]
    if rotos:
        return False, f"enlaces rotos {rotos[:3]}"
    if not (serv / "config.json").is_file():
        return False, "sin config.json"
    try:
        mapa = json.loads((serv / "model.safetensors.index.json").read_text())[
            "weight_map"]
    except (OSError, ValueError, KeyError) as e:
        return False, f"índice ilegible ({type(e).__name__})"
    faltan = sorted({f for f in mapa.values() if not (serv / f).is_file()})
    if faltan:
        return False, f"el índice nombra archivos que faltan {faltan[:3]}"
    cab = serv / "cabeza"
    if cab.exists() and not any(cab.glob("*.safetensors")):
        return False, "cabeza/ sin pesos"
    if borrador and not (pathlib.Path(borrador) / "config.json").is_file():
        return False, f"borrador sin config.json en {borrador}"
    return True, (f"{len(set(mapa.values()))} archivos del índice, cabeza "
                  f"{'sí' if cab.exists() else 'no'}, borrador "
                  f"{'ok' if borrador else 'no configurado'}")


def cabeza_de(servible: pathlib.Path) -> pathlib.Path | None:
    """La cabeza int8 (``cabeza/``) que el engine toma de ``<modelo>/cabeza``: la
    del servible vigente pasa al nuevo (el ajuste no toca el lm_head)."""
    d = servible / "cabeza"
    return d.resolve() if d.is_dir() else None


def apuntar(enlace: pathlib.Path, destino: pathlib.Path) -> None:
    """``enlace`` -> ``destino`` de una vez (enlace nuevo al lado y rename)."""
    tmp = seguro(enlace.with_name(enlace.name + ".nuevo"))
    seguro(enlace, borrar=True)
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    tmp.symlink_to(destino.resolve())
    os.replace(tmp, enlace)


def placas_libres(tope_mib: int = 1024) -> tuple[bool, str]:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True,
                       text=True, timeout=60)
    if r.returncode:
        return False, "nvidia-smi falló"
    usadas = [int(x) for x in r.stdout.split()]
    return all(u < tope_mib for u in usadas), f"MiB usados por placa {usadas}"


# ------------------------------------------------------------ la corrida en disco

class Corrida:
    def __init__(self, raiz: pathlib.Path) -> None:
        self.raiz = raiz
        permitir(raiz)

    @property
    def conf(self) -> dict:
        return leer_json(self.raiz / "rsi.json", {})

    def estado(self) -> dict:
        return leer_json(self.raiz / "estado.json",
                         {"vuelta": 1, "vigente": None, "parado": None,
                          "vueltas": {}})

    def guardar_estado(self, e: dict) -> None:
        escribir_json(self.raiz / "estado.json", e)

    def vdir(self, n: int) -> pathlib.Path:
        return self.raiz / f"vuelta_{n:02d}"

    def registro(self, n: int, etapa: str) -> pathlib.Path:
        return self.vdir(n) / "etapas" / f"{NUM[etapa]:02d}_{etapa}.json"

    def hecho(self, n: int, etapa: str) -> dict | None:
        return leer_json(self.registro(n, etapa))

    def crear(self, ruta: pathlib.Path, gb: float, regenerable: str | None,
              vuelta: int | None) -> None:
        """Anota algo que escribió la corrida. ``regenerable``: cuándo se puede
        borrar (``superada``: cuando su vuelta deja de ser la vigente, o se
        descarta)."""
        rel = str(ruta.resolve().relative_to(self.raiz.resolve()))
        anexar(self.raiz / "creados.jsonl",
               {"id": rel, "gb": round(gb, 3), "regenerable": regenerable,
                "vuelta": vuelta, "t": time.time()})

    def creados(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for x in leer_jsonl(self.raiz / "creados.jsonl"):
            if x.get("borrado"):
                out.pop(x["id"], None)
            else:
                out[x["id"]] = x
        return out

    def limpiables(self) -> list[dict]:
        """Lo regenerable de vueltas descartadas o superadas por una adoptada más
        nueva (nunca la vigente ni la vuelta en curso)."""
        e = self.estado()
        vig = (e.get("vigente") or {}).get("vuelta")
        out = []
        for x in self.creados().values():
            v = x.get("vuelta")
            estado_v = e["vueltas"].get(str(v))
            if x.get("regenerable") != "superada" or v is None:
                continue
            if estado_v == "descartada" or (estado_v == "adoptada" and vig
                                            and v < vig):
                out.append({"id": x["id"], "gb": x["gb"]})
        return sorted(out, key=lambda x: x["id"])

    def ocupado_gb(self) -> float:
        return sum(x["gb"] for x in self.creados().values())


PESADOS = ("fusion", "servible", "w4", "entrenar")


def enlaces_hacia(raiz: pathlib.Path, ruta: pathlib.Path) -> list[str]:
    """Enlaces de la corrida (puntero y archivos de las carpetas pesadas de cada
    vuelta) que apuntan dentro de ``ruta`` desde fuera de ella: lo que se rompería
    al borrarla (una fusión enlaza los archivos de la vuelta anterior)."""
    dentro = (pathlib.Path(os.path.normpath(ruta.absolute())), ruta.resolve())
    candidatos = [raiz / "actual"]
    for v in raiz.glob("vuelta_*"):
        for p in PESADOS:
            if (v / p).is_dir():
                candidatos += list((v / p).iterdir())
    out = []
    for e in candidatos:
        if not e.is_symlink() or e.absolute().is_relative_to(dentro[0]):
            continue
        paso = pathlib.Path(os.path.normpath(e.absolute()))
        for _ in range(40):  # cada salto de la cadena de enlaces, no solo el final
            if not paso.is_symlink():
                break
            paso = pathlib.Path(os.path.normpath(paso.parent / os.readlink(paso)))
            if any(paso.is_relative_to(d) for d in dentro):
                out.append(str(e.relative_to(raiz)))
                break
    return sorted(out)


# ------------------------------------------------------------ órdenes del operador

class Ordenes:
    """Las órdenes con efecto. Cada una revisa sus barandas antes de hacer nada."""

    def __init__(self, ctx, problema: dict) -> None:
        self.ctx = ctx
        self.problema = problema
        self.reintentos = 0

    def ejecutar(self, orden: str, arg: str) -> dict:
        f = {"espacio": self.espacio, "bajar": self.bajar,
             "exportar-imagen": self.exportar_imagen, "limpiar": self.limpiar,
             "reintentar": self.reintentar, "seguir": self.seguir,
             "parar": self.parar}.get(orden)
        if f is None:
            return {"ok": False, "texto": f"orden desconocida {orden!r}"}
        try:
            return f(arg if isinstance(arg, str) else str(arg))
        except Parada as p:
            return {"ok": False, "texto": f"rechazada: {p.motivo}"}
        except Exception as e:  # la orden falla; el operador ve el error
            return {"ok": False, "texto": f"falló: {type(e).__name__}: {e}"}

    def espacio(self, arg: str) -> dict:
        ctx = self.ctx
        libre = ctx.libre()
        nec = self.problema.get("necesita_gb", 0.0)
        return {"ok": True, "texto": f"libres {libre:.1f} GB; piso "
                f"{ctx.p.piso_gb:.0f} GB; la etapa necesita {nec:.1f} GB; "
                f"limpiables {sum(x['gb'] for x in ctx.corrida.limpiables()):.1f} "
                f"GB"}

    def _item(self, ident: str) -> dict:
        lista = {d["id"]: d for d in self.ctx.motor.descargas()}
        if ident not in lista:
            raise Parada("LISTA", f"{ident!r} no está en la lista de descargas")
        return lista[ident]

    def bajar(self, ident: str) -> dict:
        d = self._item(ident)
        if d.get("hecho"):
            return {"ok": True, "texto": f"{ident} ya estaba"}
        nec = 1.2 * float(d.get("gb") or self.ctx.p.tam_imagen_gb)
        libre = self.ctx.libre()
        if libre - nec < self.ctx.p.piso_gb:
            raise Parada("DISCO", f"bajar {ident} dejaría {libre - nec:.1f} GB "
                                  f"libres, menos que el piso {self.ctx.p.piso_gb:.0f}")
        texto = self.ctx.motor.bajar(d)
        return {"ok": True, "texto": texto + "; descargas ahora: "
                + json.dumps(self.ctx.motor.descargas(), ensure_ascii=False)}

    def exportar_imagen(self, ident: str) -> dict:
        d = self._item(ident)
        if d["tipo"] != "imagen":
            raise Parada("LISTA", f"{ident} no es una imagen")
        return {"ok": True, "texto": self.ctx.motor.exportar_imagen(d)}

    def limpiar(self, ident: str) -> dict:
        ctx = self.ctx
        if not ctx.permitir_limpiar:
            raise Parada("LIMPIAR", "la corrida no tiene --permitir-limpiar")
        lista = {x["id"]: x for x in ctx.corrida.limpiables()}
        if ident not in lista:
            raise Parada("LIMPIAR", f"{ident!r} no es un artefacto regenerable de "
                                    f"esta corrida")
        raiz = ctx.corrida.raiz.resolve()
        ruta = ctx.corrida.raiz / ident
        if not ruta.resolve().is_relative_to(raiz) or ruta.resolve() == raiz:
            raise Parada("LIMPIAR", f"{ident} queda fuera de {raiz}")
        usan = enlaces_hacia(ctx.corrida.raiz, ruta)
        if usan:
            raise Parada("LIMPIAR", f"{ident} lo usan enlaces de la corrida: "
                                    f"{usan[:3]}")
        borrar(ruta)
        anexar(ctx.corrida.raiz / "creados.jsonl",
               {"id": ident, "borrado": True, "gb": lista[ident]["gb"],
                "t": time.time()})
        return {"ok": True, "texto": f"borrado {ident} ({lista[ident]['gb']:.1f} "
                                     f"GB); libres {ctx.libre():.1f} GB"}

    def reintentar(self, etapa: str) -> dict:
        if etapa != self.problema.get("etapa") or not self.problema.get("fallo"):
            raise Parada("REINTENTAR", f"solo se reintenta la etapa que falló "
                                       f"({self.problema.get('etapa')})")
        return {"ok": True, "texto": f"se reintenta {etapa}", "fin": "reintentar"}

    def seguir(self, arg: str) -> dict:
        return {"ok": True, "texto": "fin de la sesión: el script vuelve a revisar",
                "fin": "seguir"}

    def parar(self, motivo: str) -> dict:
        return {"ok": True, "texto": f"parar: {motivo[:300]}", "fin": "parar",
                "motivo": motivo[:300]}


class Operador:
    """Una sesión con el Qwen4 (llamadas directas, historia completa): le da el
    problema y el estado; el modelo contesta una orden por turno."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx

    def prompt(self, problema: dict) -> str:
        ctx = self.ctx
        plantilla = PROMPT_OPERADOR.read_text(encoding="utf-8")
        return (plantilla.replace("{{TOPE_ORDENES}}", str(ctx.p.operador_ordenes))
                .replace("{{PROBLEMA}}", json.dumps(problema, ensure_ascii=False))
                .replace("{{ESTADO}}", json.dumps(ctx.estado_para_modelo(),
                                                  ensure_ascii=False))
                .replace("{{DESCARGAS}}", json.dumps(ctx.motor.descargas(),
                                                     ensure_ascii=False))
                .replace("{{LIMPIABLES}}", json.dumps(
                    ctx.corrida.limpiables() if ctx.permitir_limpiar else [],
                    ensure_ascii=False)))

    def sesion(self, problema: dict) -> tuple[str, str]:
        """(fin, motivo): fin es ``seguir``, ``reintentar``, ``parar`` o ``tope``."""
        ctx = self.ctx
        p = ctx.p
        ordenes = Ordenes(ctx, problema)
        plantilla = PROMPT_OPERADOR.read_text(encoding="utf-8")
        prompt = self.prompt(problema)
        mensajes = [{"role": "user", "content": prompt}]
        sid = f"{time.strftime('%Y%m%d-%H%M%S')}-{problema.get('codigo')}"
        reg = ctx.corrida.raiz / "operador.jsonl"
        anexar(reg, {"sesion": sid, "inicio": True, "problema": problema,
                     "prompt_sha": sha(plantilla.encode())})
        ctx.fila(f"operador     abre la sesión {sid}: {problema.get('codigo')} "
                 f"{problema.get('motivo', '')[:120]}")
        t0 = time.time()
        for i in range(p.operador_ordenes):
            if time.time() - t0 > 60 * p.operador_min:
                break
            try:
                texto = ctx.cliente().chat(mensajes, MUESTREO_OPERADOR,
                                           p.semilla + i)
            except (OSError, urllib.error.URLError, ValueError) as e:
                anexar(reg, {"sesion": sid, "error": f"{type(e).__name__}: {e}"})
                raise Parada("SIN_OPERADOR", f"{type(e).__name__}: {e}") from e
            try:
                o = objeto_json(texto)
                orden, arg = str(o.get("orden", "")), o.get("arg", "")
                if set(o) - {"orden", "arg"}:
                    raise ValueError(f"claves de más {sorted(o)}")
                r = ordenes.ejecutar(orden, arg)
            except (ValueError, json.JSONDecodeError) as e:
                orden, arg = "?", ""
                r = {"ok": False, "texto": f"respuesta inválida: {e}"}
            anexar(reg, {"sesion": sid, "n": i + 1, "orden": orden, "arg": arg,
                         "ok": r["ok"], "resultado": r["texto"][:2000]})
            ctx.fila(f"operador {i + 1:>2}  {'ok ' if r['ok'] else 'NO '} {orden} "
                     f"{str(arg)[:60]}: {r['texto'][:160]}")
            if r.get("fin"):
                anexar(reg, {"sesion": sid, "fin": r["fin"]})
                return r["fin"], r.get("motivo", "")
            mensajes += [{"role": "assistant", "content": texto},
                         {"role": "user", "content": "RESULT: " + json.dumps(
                             {"ok": r["ok"], "result": r["texto"][:4000]},
                             ensure_ascii=False)}]
        anexar(reg, {"sesion": sid, "fin": "tope"})
        return "tope", (f"pasó {p.operador_ordenes} órdenes o "
                        f"{p.operador_min:.0f} min")


# ------------------------------------------------------------ estadísticas

def mediana(xs: list) -> float:
    return float(statistics.median(xs)) if xs else 0.0


def estadisticas_datos(trayectorias: pathlib.Path, ajuste: pathlib.Path) -> dict:
    """Trayectorias, tareas, tokens entrenados (máscara 1), mediana de tokens
    entrenados por tarea y mediana del largo del razonamiento (caracteres por
    trayectoria)."""
    regs = leer_jsonl(trayectorias)
    tareas = sorted({r["meta"]["tarea"] for r in regs})
    razon = [sum(len(m.get("reasoning_content") or m.get("reasoning") or "")
                 for m in r["messages"] if m.get("role") == "assistant")
             for r in regs]
    por_tarea: dict[str, int] = {}
    tokens = 0
    for v in leer_jsonl(ajuste / "entrenamiento.ventanas.jsonl"):
        tid = str(v["id"]).split("/", 1)[0]
        por_tarea[tid] = por_tarea.get(tid, 0) + int(v.get("entrenados", 0))
        tokens += int(v.get("entrenados", 0))
    return {"trayectorias": len(regs), "tareas": tareas, "tokens": tokens,
            "tokens_por_tarea_mediana": mediana(list(por_tarea.values())),
            "razonamiento_mediana": mediana(razon)}


def perdidas(metricas: pathlib.Path) -> dict:
    val = [x for x in leer_jsonl(metricas) if "validacion" in x]
    pasos = [x for x in leer_jsonl(metricas) if "paso" in x]
    return {"validacion": [(x["validacion"], x["perdida"]) for x in val],
            "pasos": len(pasos),
            "nan": any(not math.isfinite(float(x.get("perdida", 0)))
                       for x in val + pasos)}


def huella_dir(d: pathlib.Path) -> str | None:
    try:
        import receta_q4
        return receta_q4.huella_checkpoint(d)
    except Exception:
        return None


def verificar_cabeceras(nuevo: pathlib.Path, viejo: pathlib.Path,
                        patron: str = "*.safetensors") -> dict:
    """Mismos archivos, claves, formas y tipos que ``viejo``, y floats finitos."""
    import torch
    from safetensors import safe_open

    malos, capas = [], 0
    for f in sorted(viejo.glob(patron)):
        g = nuevo / f.name
        if not g.exists():
            malos.append(f"falta {f.name}")
            continue
        capas += 1
        with safe_open(str(f), "pt") as a, safe_open(str(g), "pt") as b:
            if set(a.keys()) != set(b.keys()):
                malos.append(f"{f.name}: claves distintas")
                continue
            for k in a.keys():  # noqa: SIM118
                sa, sb = a.get_slice(k), b.get_slice(k)
                if (sa.get_shape(), sa.get_dtype()) != (sb.get_shape(),
                                                        sb.get_dtype()):
                    malos.append(f"{f.name}:{k} forma o tipo")
                    continue
                t = b.get_tensor(k)
                if t.is_floating_point() and not torch.isfinite(t).all():
                    malos.append(f"{f.name}:{k} no finito")
    return {"ok": not malos and capas > 0, "archivos": capas, "malos": malos[:20]}


# ------------------------------------------------------------ motores

class Motor:
    """Lo que cambia entre el camino real y ``--simular``."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx

    def escribe_gb(self, etapa: str) -> float:
        return ESCRIBE_GB[etapa]

    def ram_gb(self, etapa: str) -> float:
        """Lo que la etapa entera puede ocupar (cuantizar: dos procesos)."""
        return ram_etapa(self.ctx.p, etapa)


def ram_etapa(p: "Parametros", etapa: str) -> float:
    return {"entrenar": p.ram_entrenar_gb,
            "cuantizar": 2 * p.ram_cuantizar_gb}.get(etapa, p.ram_gb)


def ram_mayor(p: "Parametros") -> float:
    return max(ram_etapa(p, e) for e in ETAPAS)


class MotorSimulado(Motor):
    """CPU: tareas de un espejo local, resultados de las etapas del modelo según el
    escenario, entrenamiento y fusión REALES con el modelo chico, cuantización
    simulada (enlaces), servidor del escenario (falso)."""

    def __init__(self, ctx, escenario: dict) -> None:
        super().__init__(ctx)
        self.e = escenario
        self.espejo = pathlib.Path(escenario["espejo"])
        self.log = ctx.corrida.raiz / "sim" / "motor.jsonl"

    def _anotar(self, que: str, item: str) -> None:
        anexar(self.log, {"que": que, "item": item})

    def libre(self) -> float:
        return float(self.e["libre_gb"]) - self.ctx.corrida.ocupado_gb()

    def ram(self) -> float:
        return float(self.e.get("ram_gb", 64))

    def url(self) -> str:
        return self.e["url"]

    def nuevo_servidor(self) -> Servidor:
        return ServidorFalso(self.ctx)

    def filas(self) -> pathlib.Path:
        return self.ctx.corrida.raiz / "descargas" / "filas"

    def descargas(self) -> list[dict]:
        out = [{"id": "filas:sim", "tipo": "filas", "gb": 0.01,
                "hecho": (self.filas() / "filas.jsonl").is_file()}]
        for img in self.ctx.imagenes_de_tareas():
            n = img.replace("/", "__")
            out.append({"id": f"imagen:{img}", "tipo": "imagen",
                        "gb": self.e.get("gb_imagen", self.ctx.p.tam_imagen_gb),
                        "hecho": (self.ctx.corrida.raiz / "sim" / "docker" / n)
                        .is_file()})
        return out

    def bajar(self, d: dict) -> str:
        if d["tipo"] == "filas":
            crear_dir(self.filas())
            shutil.copy(self.espejo / "filas.jsonl",
                        seguro(self.filas() / "filas.jsonl"))
            return "filas bajadas"
        img = d["id"].split(":", 1)[1]
        if img not in self.e.get("imagenes_en_espejo", []):
            raise RuntimeError(f"el registro no tiene {img}")
        f = self.ctx.corrida.raiz / "sim" / "docker" / img.replace("/", "__")
        crear_dir(f.parent)
        seguro(f).write_text(img)
        return f"{img} bajada"

    def exportar_imagen(self, d: dict) -> str:
        img = d["id"].split(":", 1)[1]
        if not d.get("hecho"):
            raise RuntimeError(f"{img} no está bajada")
        import fabrica_tareas_q4 as FT

        destino = self.ctx.imagenes / FT.nombre_imagen(img)
        escribir_json(destino / "imagen.json", {"imagen": img, "simulada": True})
        return f"{img} exportada en {destino}"

    def validar(self, tareas: list[dict]) -> list[dict]:
        malas = set(self.e.get("invalidas", []))
        return [{"id": t["id"], "ok": t["id"] not in malas} for t in tareas]

    def _items(self, n: int, etapa: str, items: list[str], reloj: Reloj) -> None:
        d = self.ctx.corrida.vdir(n) / "sim" / etapa
        corte = self.e.get("cortar")
        for i, it in enumerate(items):
            reloj.revisar(etapa)
            ruta = d / f"{it.replace('/', '__')}.json"
            if ruta.is_file():
                continue
            if corte == [n, etapa] and i == len(items) // 2:
                marca = self.ctx.corrida.raiz / "sim" / "cortado"
                if not marca.exists():
                    crear_dir(marca.parent)
                    seguro(marca).write_text("1")
                    raise CorteSimulado(f"corte simulado en {etapa} item {i}")
            escribir_json(ruta, {"item": it})
            self._anotar(etapa, it)
            self.ctx.avance(i + 1, len(items))

    def medir(self, n: int, etapa: str, modelo: dict, tareas: list[str], s: int,
              reloj: Reloj) -> dict:
        self._items(n, etapa, [f"{t}/s{j}" for t in tareas for j in range(s)], reloj)
        frac = float(self.e["medir"].get(modelo["nombre"], 0.0))
        orden = sorted(tareas, key=lambda t: rango(7, t))
        si = set(orden[:round(frac * len(orden))])
        return {t: [t in si] * s for t in tareas}

    def descubrir(self, n: int, tareas: list[str], reloj: Reloj) -> dict:
        self._items(n, "descubrir", tareas, reloj)
        normal, extra = self.e["descubrir"]
        out = {}
        for i, t in enumerate(sorted(tareas, key=lambda t: rango(9, t))):
            out[t] = {"normal": i < normal, "reintento": i < normal + extra}
        return out

    def planificar(self, n: int, descubiertas: list[str], reloj: Reloj) -> dict:
        p = self.ctx.p
        self._items(n, "planificar", descubiertas, reloj)
        acept = min(len(descubiertas) * p.k, int(self.e.get("aceptados", 99)))
        return {"tareas": len(descubiertas), "generados": len(descubiertas) * p.k,
                "aceptados": acept}

    def reejecutar(self, n: int, aceptados: int, reloj: Reloj) -> dict:
        m = self.ctx.p.m
        self._items(n, "reejecutar", [f"p{i:02d}-r{j}" for i in range(aceptados)
                                      for j in range(m)], reloj)
        corr = aceptados * m
        return {"corridas": corr, "resueltas": min(corr, self.e["trayectorias"])}

    def exportar(self, n: int, entrenamiento: list[str], reloj: Reloj) -> dict:
        import numpy as np

        v = self.ctx.corrida.vdir(n)
        tr = v / "exportado" / "trayectorias.jsonl"
        regs = []
        tareas = entrenamiento + list(self.e.get("filtrar_apartadas", []))
        for i in range(int(self.e["trayectorias"])):
            tid = tareas[i % len(tareas)]
            regs.append({"meta": {"tarea": tid, "id": f"{tid}/{i}"},
                         "messages": [{"role": "assistant", "content": "ok",
                                       "reasoning_content": "x" * (100 + 10 * i)}]})
        crear_dir(tr.parent)
        seguro(tr).write_text("".join(json.dumps(r) + "\n" for r in regs))
        aj = v / "ajuste"
        crear_dir(aj)
        periodo = np.array([11, 23, 37, 41, 53, 67, 79], np.uint32)
        for nombre, cuantas, corr in (("entrenamiento", len(regs), 0),
                                      ("validacion", 2, 3)):
            ids, mas, vent = [], [], []
            for i in range(cuantas):
                largo = 28 + 4 * (i % 3)
                x = np.resize(np.roll(periodo, i + corr), largo).astype(np.uint32)
                mk = np.ones(largo, np.uint8)
                mk[0] = 0
                tid = regs[i % len(regs)]["meta"]["tarea"] if regs else "x"
                vent.append({"id": f"{tid}/{i}", "inicio": sum(map(len, ids)),
                             "largo": largo, "entrenados": int(mk.sum())})
                ids.append(x)
                mas.append(mk)
            np.save(aj / f"{nombre}.ids.npy", np.concatenate(ids))
            np.save(aj / f"{nombre}.mascara.npy", np.concatenate(mas))
            seguro(aj / f"{nombre}.ventanas.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in vent))
        return {"trayectorias": tr, "ajuste": aj}

    def entrenar(self, n: int, datos: pathlib.Path, base: dict, reloj: Reloj
                 ) -> pathlib.Path:
        sal = self.ctx.corrida.vdir(n) / "entrenar"
        correr_procesos([[
            sys.executable, str(AQUI / "entrenar_ajuste_q4.py"), "--base",
            base["bf16"], "--datos", str(datos), "--salida", str(sal),
            "--dispositivo", "cpu", "--dtype", "fp32", "--acumulacion", "1",
            "--pasos", str(self.e.get("pasos", 6)), "--tasa", "5e-3",
            "--calentamiento", "0", "--guardar-cada", "2",
            "--validar-ventanas", "2", "--tanda-perdida", "7", "--hilos", "1"]],
            sal / "entrenar.log", reloj.resta(), self.ctx.p.ram_gb)
        return sal

    def cuantizar(self, n: int, adaptador: pathlib.Path, base: dict,
                  reloj: Reloj) -> dict:
        v = self.ctx.corrida.vdir(n)
        fus = v / "fusion"
        if not (fus / "manifiesto_ajuste.json").is_file():
            borrar(fus)
            correr_procesos([[
                sys.executable, str(AQUI / "fusionar_ajuste_q4.py"), "--base",
                base["bf16"], "--adaptador", str(adaptador), "--salida", str(fus),
                "--completo", "--libre-min-gib", "0"]],
                v / "fusion.log", reloj.resta(), self.ctx.p.ram_gb)
            self.ctx.corrida.crear(fus, self.e.get("gb_fusion", 2.8), "superada", n)
        serv = v / "servible"
        if not (serv / "cuantizacion_simulada.json").is_file():
            borrar(serv)
            crear_dir(serv)
            for f in sorted(fus.iterdir()):
                enlazar(serv / f.name, f.resolve())
            escribir_json(serv / "cuantizacion_simulada.json",
                          {"desde": str(fus), "nota": "sin cuantizar (--simular)"})
            self.ctx.corrida.crear(serv, self.e.get("gb_servible", 18.2),
                                   "superada", n)
        ver = verificar_cabeceras(serv, pathlib.Path(self.e["modelo_chico"]))
        if self.e.get("verificacion_mal") == n:
            ver = {**ver, "ok": False, "malos": ["forzado por el escenario"]}
        return {"servible": str(serv), "bf16": str(fus), "verificacion": ver}

    def fallos(self, n: int, tope: int) -> list[dict]:
        r = self.ctx.corrida.hecho(n, "medir_nuevo") or {}
        return [{"tarea": t, "motivo": "simulado"}
                for t, v in sorted((r.get("por_tarea") or {}).items())
                if not any(v)][:tope]


class MotorReal(Motor):
    """El camino con el modelo: fabrica_correr_q4 y fabrica_rsr_q4 con el servidor
    del fork, y las herramientas de ajuste y cuantización como procesos aparte."""

    def __init__(self, ctx, a, datos: pathlib.Path) -> None:
        super().__init__(ctx)
        self.a, self.datos = a, datos
        self.config = self.modelo_agente = None

    def libre(self) -> float:
        return libre_real(self.ctx.corrida.raiz)

    def ram(self) -> float:
        return ram_disponible_real()

    def url(self) -> str:
        return self.a.url

    def nuevo_servidor(self) -> Servidor:
        s = self.ctx.config().get("servidor") or {}
        if s.get("tipo", "propio") == "engine":
            return ServidorEngine(self.ctx, self, s)
        return ServidorPropio(self.ctx, self)

    # --- descargas (lista cerrada)
    def descargas(self) -> list[dict]:
        out = []
        for f in self.ctx.p.fuentes_filas:
            dest = self.ctx.corrida.raiz / "descargas" / "filas" / f["id"].split(":")[1]
            out.append({"id": f["id"], "tipo": "filas", "gb": f.get("gb"),
                        "hecho": (dest / "hecho.json").is_file()})
        for img in self.ctx.imagenes_de_tareas():
            r = subprocess.run(["docker", "image", "inspect", img],
                               capture_output=True, timeout=120)
            out.append({"id": f"imagen:{img}", "tipo": "imagen",
                        "gb": self.ctx.p.tam_imagen_gb, "hecho": r.returncode == 0})
        return out

    def bajar(self, d: dict) -> str:
        if d["tipo"] == "filas":
            from huggingface_hub import HfApi, constants, hf_hub_download

            host = urllib.parse.urlsplit(constants.ENDPOINT).hostname
            if host not in HOSTS_DESCARGA:
                raise RuntimeError(f"HF_ENDPOINT {host} no está permitido")
            f = next(x for x in self.ctx.p.fuentes_filas if x["id"] == d["id"])
            dest = self.ctx.corrida.raiz / "descargas" / "filas" / f["id"].split(":")[1]
            api = HfApi()
            info = api.dataset_info(f["repo"], revision=f["revision"])
            archivos = [x for x in api.list_repo_files(
                f["repo"], repo_type="dataset", revision=info.sha)
                if fnmatch.fnmatch(x, f["patron"])]
            if not archivos:
                raise RuntimeError(f"{f['repo']}: nada con {f['patron']}")
            hechos = {}
            for x in archivos:
                ruta = pathlib.Path(hf_hub_download(
                    f["repo"], x, repo_type="dataset", revision=info.sha,
                    local_dir=seguro(dest), cache_dir=seguro(dest / ".cache")))
                hechos[x] = sha(ruta.read_bytes())
            escribir_json(dest / "hecho.json", {"repo": f["repo"],
                                                "revision": info.sha,
                                                "sha256": hechos})
            self.ctx.corrida.crear(dest, sum((dest / x).stat().st_size
                                             for x in archivos) / 1e9, None, None)
            return f"{f['repo']}@{info.sha[:12]}: {len(archivos)} archivos"
        img = d["id"].split(":", 1)[1]
        primero = img.split("/", 1)[0]
        if "/" in img and ("." in primero or ":" in primero) and \
                primero != REGISTRO_DOCKER:
            raise RuntimeError(f"{img}: registro {primero} no permitido")
        r = subprocess.run(["docker", "pull", img], capture_output=True, text=True,
                           timeout=6 * 3600)
        if r.returncode:
            raise RuntimeError(f"docker pull {img}: {r.stderr.strip()[-300:]}")
        anexar(self.ctx.corrida.raiz / "imagenes_bajadas.jsonl", {"imagen": img})
        return f"{img} bajada"

    def exportar_imagen(self, d: dict) -> str:
        import fabrica_correr_q4 as FC

        return FC.exportar_imagen(d["id"].split(":", 1)[1], self.ctx.imagenes,
                                  self.ctx.p.piso_gb)

    def validar(self, tareas: list[dict]) -> list[dict]:
        import fabrica_juez_q4 as FJ

        out = []
        for i, t in enumerate(tareas):
            trabajo = self.ctx.corrida.raiz / "validar" / t["id"]
            ya = leer_json(trabajo / "validar.json")
            if ya is None:
                crear_dir(trabajo)
                ya = FJ.validar(t, trabajo, self.ctx.imagenes, self.datos)
                escribir_json(trabajo / "validar.json", ya)
            out.append(ya)
            self.ctx.avance(i + 1, len(tareas))
        return out

    def _params(self, arnes: str, semilla: int):
        import fabrica_correr_q4 as FC

        p = FC.parametros_de(self.a)
        return dataclasses.replace(p, arnes=arnes, semilla=semilla,
                                   tope_rondas=self.ctx.p.tope_rondas
                                   if arnes == "reintento" else 1)

    def _intento(self, t: dict, dest: pathlib.Path, arnes: str, rep: int,
                 semilla: int) -> bool:
        import fabrica_correr_q4 as FC

        if (dest / "intento.json").is_file() and (dest / "juicio.json").is_file():
            return bool(leer_json(dest / "juicio.json").get("resuelta"))
        borrar(dest)
        info = FC.correr_intento(t, dest, self.config, self.a.url,
                                 self._params(arnes, semilla), rep,
                                 self.modelo_agente, self.ctx.imagenes, self.datos,
                                 juzgar=True)
        self.ctx.fila(FC.fila_intento(info)[len("fila "):])
        return bool((info.get("juicio") or {}).get("resuelta"))

    def medir(self, n: int, etapa: str, modelo: dict, tareas: list[str], s: int,
              reloj: Reloj) -> dict:
        defs = self.ctx.definiciones()
        out: dict[str, list] = {t: [] for t in tareas}
        total, hechos = len(tareas) * s, 0
        for j in range(s):
            for t in tareas:
                reloj.revisar(etapa)
                dest = self.ctx.corrida.vdir(n) / etapa / "intentos" / t / f"r{j:02d}"
                out[t].append(self._intento(defs[t], dest, "normal", j,
                                            self.ctx.p.semilla + 7919 * j))
                hechos += 1
                self.ctx.avance(hechos, total)
        return out

    def descubrir(self, n: int, tareas: list[str], reloj: Reloj) -> dict:
        import fabrica_rsr_q4 as RSR
        import fabrica_tareas_q4 as FT

        defs = self.ctx.definiciones()
        v = self.ctx.corrida.vdir(n) / "descubrir"
        for arnes in ("normal", "reintento"):
            FT.escribir([defs[t] for t in tareas], v / arnes / "tareas.json")
        for i, t in enumerate(tareas):
            reloj.revisar("descubrir")
            for arnes in ("normal", "reintento"):
                self._intento(defs[t], v / arnes / "intentos" / t / "r00", arnes, 0,
                              self.ctx.p.semilla + n)
            self.ctx.avance(i + 1, len(tareas))
        estado = RSR.descubrir(self.ctx.corrida.vdir(n) / "rsr",
                               [v / "normal", v / "reintento"])
        return {t: {"normal": bool(e["normal"]), "reintento": bool(e["reintento"])}
                for t, e in estado["tareas"].items()}

    def planificar(self, n: int, descubiertas: list[str], reloj: Reloj) -> dict:
        import fabrica_rsr_q4 as RSR

        base = self.ctx.corrida.vdir(n) / "rsr"
        cliente = RSR.Cliente(self.a.url, self.a.servido, base / "llamadas.jsonl")
        c = RSR.planificar(base, cliente, self.ctx.p.k, self.ctx.p.semilla + n)
        reloj.revisar("planificar")
        r = RSR.revisar(base, cliente, RSR.UMBRAL, self.ctx.imagenes,
                        self.ctx.p.semilla + n)
        return {"tareas": c["tareas"], "generados": c["generados"]
                + c["ya_estaban"], "aceptados": r["aceptados"]}

    def reejecutar(self, n: int, aceptados: int, reloj: Reloj) -> dict:
        import fabrica_rsr_q4 as RSR

        c = RSR.reejecutar(self.ctx.corrida.vdir(n) / "rsr", self.config,
                           self.a.url, self._params("guiado", self.ctx.p.semilla + n),
                           self.ctx.p.m, self.modelo_agente, self.ctx.imagenes,
                           self.datos, self.ctx.panel)
        return {"corridas": c["corridas"], "resueltas": c["resueltas"]}

    def exportar(self, n: int, entrenamiento: list[str], reloj: Reloj) -> dict:
        import fabrica_rsr_q4 as RSR

        base = self.ctx.corrida.vdir(n) / "rsr"
        RSR.exportar(base, self.ctx.p.k, self.ctx.p.m)
        tr = base / "exportado" / "trayectorias.jsonl"
        regs = leer_jsonl(tr)
        tareas = sorted({r["meta"]["tarea"] for r in regs})
        val = set(tareas[i] for i in range(len(tareas))
                  if rango(self.ctx.p.semilla, tareas[i])[0] in "01")
        if len(val) == len(tareas):
            val = set()
        d = self.ctx.corrida.vdir(n) / "datos"
        crear_dir(d)
        for nombre, sel in (("entrenamiento", lambda r: r["meta"]["tarea"] not in val),
                            ("validacion", lambda r: r["meta"]["tarea"] in val)):
            seguro(d / f"{nombre}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in regs
                        if sel(r)), encoding="utf-8")
        aj = self.ctx.corrida.vdir(n) / "ajuste"
        cmd = [sys.executable, str(AQUI / "ajuste_datos_q4.py"), "--entrenamiento",
               str(d / "entrenamiento.jsonl"), "--salida", str(aj)]
        if val:
            cmd += ["--validacion", str(d / "validacion.jsonl")]
        if not (aj / "manifiesto.json").is_file():
            correr_procesos([cmd], self.ctx.corrida.vdir(n) / "ajuste.log",
                            reloj.resta(), self.ctx.p.ram_gb, scope=True)
        return {"trayectorias": tr, "ajuste": aj}

    def entrenar(self, n: int, datos: pathlib.Path, base: dict, reloj: Reloj
                 ) -> pathlib.Path:
        mod = self.ctx.modelos()
        sal = self.ctx.corrida.vdir(n) / "entrenar"
        cmd = [sys.executable, str(AQUI / "entrenar_ajuste_q4.py"), "--modo",
               "repartido", "--base", base["bf16"], "--w4", base["w4"], "--ple4",
               mod["ple4"], "--datos", str(datos), "--salida", str(sal),
               "--placas", "cuda:0,cuda:1", "--epocas", str(self.ctx.p.epocas)]
        if self.ctx.p.pasos_entrenar:
            cmd += ["--pasos", str(self.ctx.p.pasos_entrenar)]
        correr_procesos([cmd], sal / "entrenar.log", reloj.resta(),
                        self.ctx.p.ram_entrenar_gb, scope=True)
        return sal

    def cuantizar(self, n: int, adaptador: pathlib.Path, base: dict,
                  reloj: Reloj) -> dict:
        import cuantizar_q4

        mod = self.ctx.modelos()
        p = self.ctx.p
        v = self.ctx.corrida.vdir(n)
        fus, trabajo, w4, serv = v / "fusion", v / "trabajo", v / "w4", v / "servible"
        if not (fus / "manifiesto_ajuste.json").is_file():
            borrar(fus)
            correr_procesos([[
                sys.executable, str(AQUI / "fusionar_ajuste_q4.py"), "--base",
                base["bf16"], "--adaptador", str(adaptador), "--salida", str(fus),
                "--libre-min-gib", str(p.piso_gb)]],
                v / "fusion.log", reloj.resta(), p.ram_gb, scope=True)
            self.ctx.corrida.crear(fus, 2.8, "superada", n)
        hechas = len(list(w4.glob("capa_*.safetensors")))
        capas = len(list(pathlib.Path(mod["ple4"]).glob("capa_*.safetensors")))
        if hechas < capas:
            correr_procesos(comandos_cuantizar(mod, fus, trabajo, w4, base["w4"]),
                            v / "cuantizar.log", reloj.resta(), p.ram_cuantizar_gb,
                            scope=True)
            self.ctx.corrida.crear(w4, 32.6, "superada", n)
            self.ctx.corrida.crear(trabajo, 1.0, "superada", n)
        if not (serv / "servible.json").is_file():
            borrar(serv)
            crear_dir(serv)
            ple4 = pathlib.Path(mod["ple4"])
            for f in sorted(ple4.iterdir()):
                propio = w4 / f.name
                destino = propio if f.name.startswith("capa_") else f
                enlazar(serv / f.name, destino.resolve())
            cabeza = cabeza_de(pathlib.Path(base["servible"]))
            if cabeza is not None:
                enlazar(serv / "cabeza", cabeza)
            escribir_json(serv / "servible.json", {
                "capas": str(w4), "resto": str(ple4),
                "cabeza": str(cabeza) if cabeza else None})
            self.ctx.corrida.crear(serv, 0.01, "superada", n)
        ver = verificar_cabeceras(serv, pathlib.Path(mod["ple4"]), "capa_*")
        if ver["ok"]:
            iguales = 0
            for i in range(capas):
                a = cuantizar_q4.expertos_de(str(serv), i)
                b = cuantizar_q4.expertos_de(base["w4"], i)
                iguales += cuantizar_q4.sha_tensores(a) == cuantizar_q4.sha_tensores(b)
            ver["expertos_iguales"] = f"{iguales}/{capas}"
            ver["ok"] = iguales == capas
        ver["huella"] = huella_dir(serv)
        return {"servible": str(serv), "bf16": str(fus), "w4": str(w4),
                "verificacion": ver}

    def fallos(self, n: int, tope: int) -> list[dict]:
        out = []
        d = self.ctx.corrida.vdir(n) / "medir_nuevo" / "intentos"
        for j in sorted(d.glob("*/*/juicio.json")):
            x = leer_json(j)
            if not x.get("resuelta"):
                out.append({"tarea": j.parent.parent.name,
                            "motivo": str(x.get("motivo", ""))[:300]})
            if len(out) >= tope:
                break
        return out


# ------------------------------------------------------------ contexto

class Ctx:
    def __init__(self, raiz: pathlib.Path, p: Parametros, panel=None,
                 permitir_limpiar: bool = False) -> None:
        self.corrida = Corrida(raiz)
        self.p = p
        self.panel = panel
        self.permitir_limpiar = permitir_limpiar
        self.imagenes = raiz / "imagenes"
        self.motor: Motor = None  # type: ignore[assignment]
        self.srv: Servidor = None  # type: ignore[assignment]
        self.servido: str | None = None
        self.vuelta, self.etapa = 0, "preparar"
        self._cliente = None
        self.conf_previa: dict = {}

    def config(self) -> dict:
        """La configuración guardada de la corrida o, antes de crearla, la del
        ``--config`` (para ``chequear``)."""
        return self.corrida.conf or self.conf_previa

    # --- salida
    def fila(self, texto: str) -> None:
        if self.panel is not None:
            self.panel.anotar(texto)
        else:
            print(texto, flush=True)

    def avance(self, hechos: int, total: int) -> None:
        if self.panel is None:
            return
        i = NUM.get(self.etapa, 0)
        self.panel.vllm = "-"
        self.panel.prueba = (f"vuelta {self.vuelta} etapa {i}/9 {self.etapa}: "
                             f"{hechos}/{total}; resta "
                             f"{self.resta_texto(hechos, total)}")

    def resta_texto(self, hechos: int = 0, total: int = 0) -> str:
        medidas = self.medidas()
        if self.etapa not in medidas:
            return "sin medida (primera vez de esta etapa)"
        falta = medidas[self.etapa] * (1 - hechos / total if total else 1)
        for e in ETAPAS[NUM.get(self.etapa, 0):]:
            if e not in medidas:
                return f"{falta / 3600:.1f} h de esta etapa; el resto sin medida"
            falta += medidas[e]
        return f"{falta / 3600:.1f} h de la vuelta (medido en esta corrida)"

    def medidas(self) -> dict[str, float]:
        s: dict[str, list] = {}
        for d in sorted(self.corrida.raiz.glob("vuelta_*/etapas/*.json")):
            r = leer_json(d)
            if r and not r.get("reusado_de"):
                s.setdefault(r["etapa"], []).append(r.get("segundos", 0))
        return {k: statistics.mean(v) for k, v in s.items()}

    # --- recursos
    def libre(self) -> float:
        return self.motor.libre()

    def cliente(self) -> ClienteLocal:
        if self._cliente is None:
            self._cliente = ClienteLocal(
                self.motor.url(), getattr(getattr(self.motor, "a", None), "servido",
                                          "qwen4"),
                clave=leer_clave(self.config().get("servidor") or {}))
        return self._cliente

    def estado_para_modelo(self) -> dict:
        r = leer_json(self.corrida.raiz / "resumen.json", {})
        return {"vuelta": self.vuelta, "etapa": self.etapa,
                "libre_gb": round(self.libre(), 1), "piso_gb": self.p.piso_gb,
                "resumen": r.get("vueltas", [])[-3:]}

    # --- tareas
    def definiciones(self) -> dict[str, dict]:
        import fabrica_tareas_q4 as FT

        ruta = self.corrida.raiz / "tareas.json"
        return {t["id"]: t for t in FT.cargar(ruta)} if ruta.is_file() else {}

    def tareas_previas(self) -> list[dict]:
        """Las tareas de la corrida: las validadas, o las de ``--tareas``, o las
        del piloto elegidas de las filas bajadas."""
        import fabrica_tareas_q4 as FT

        for n in ("tareas.json", "tareas_fuente.json"):
            if (self.corrida.raiz / n).is_file():
                return FT.cargar(self.corrida.raiz / n)
        return self.tareas_candidatas()

    def imagenes_de_tareas(self) -> list[str]:
        defs = {t["id"]: t for t in self.tareas_previas()}
        return sorted({t["origen"]["imagen"] for t in defs.values()
                       if t.get("origen", {}).get("tipo") == "imagen"})

    def tareas_candidatas(self) -> list[dict]:
        """Las del piloto, de las filas bajadas (sin escribir nada)."""
        import fabrica_tareas_q4 as FT

        d = self.corrida.raiz / "descargas" / "filas"
        if not d.is_dir() or not any(d.rglob("*.jsonl")) and \
                not any(d.rglob("*.parquet")):
            return []
        filas = elegir_piloto(FT.leer_filas(d), self.p)
        return [FT.de_smith(f, {}) for f in filas]

    def modelos(self) -> dict:
        return self.config()["modelos"]

    # --- servidor
    def modelo(self, cual: str) -> dict:
        e = self.corrida.estado()
        if cual == "vigente":
            return e["vigente"]
        c = self.corrida.hecho(self.vuelta, "cuantizar")
        return {"nombre": f"v{self.vuelta:02d}", "servible": c["servible"],
                "bf16": c["bf16"], "w4": c.get("w4", c["servible"]),
                "vuelta": self.vuelta}

    def asegurar_servidor(self, cual: str | None) -> None:
        """El servidor con el modelo de la etapa (``vigente`` o ``candidato``) o
        abajo (``None``), con la salud comprobada en cada etapa que sirve."""
        nombre = self.modelo(cual)["nombre"] if cual else None
        if nombre is not None and nombre == self.servido:
            ok, texto = self.srv.salud()
            if not ok:
                raise Parada("SERVIDOR", f"el servidor dejó de responder: {texto}")
            return
        if self.servido is not None or (cual is None and self.srv.salud()[0]):
            self.srv.bajar()
            self.servido = None
            self._cliente = None
        if cual is None:
            if self.srv.salud()[0]:
                raise Parada("SERVIDOR", "el servidor sigue respondiendo")
            if isinstance(self.motor, MotorReal):
                ok, texto = placas_libres()
                if not ok:
                    raise Parada("SERVIDOR", f"las placas no quedaron libres: {texto}")
            self.fila("servidor     abajo (verificado): sin operador hasta volver a "
                      "levantarlo")
            return
        self.srv.cambiar_modelo(self.modelo(cual))
        self.srv.subir()
        ok, texto = self.srv.salud()
        if not ok:
            raise Parada("SERVIDOR", f"el servidor no quedó sano: {texto}")
        self.servido = nombre
        self.fila(f"servidor     arriba con {nombre} ({texto})")

    def dejar_servidor(self) -> None:
        """Al terminar o parar: el servidor propio se baja; el de un orquestador
        queda arriba con el modelo vigente."""
        try:
            if self.srv.deja_arriba_al_parar:
                if self.servido != self.corrida.estado()["vigente"]["nombre"]:
                    if self.servido is not None:
                        self.srv.bajar()
                    self.servido = None
                    self.asegurar_servidor("vigente")
                self.srv.pila.close()
            else:
                self.srv.bajar()
                self.servido = None
        except Parada as p:
            self.fila(f"servidor     MAL al dejarlo: {p.motivo}")


# ------------------------------------------------------------ etapas

def _pares(r: dict) -> tuple[int, int]:
    v = list(r["por_tarea"].values())
    return sum(sum(x) for x in v), sum(len(x) for x in v)


def etapa_medir(ctx: Ctx, n: int, etapa: str, reloj: Reloj) -> dict:
    c = ctx.corrida
    cual = "vigente" if etapa == "medir" else "candidato"
    modelo = ctx.modelo(cual)
    if etapa == "medir" and n > 1:
        previa = c.hecho(n - 1, "medir_nuevo")
        if previa and c.estado()["vueltas"].get(str(n - 1)) == "adoptada":
            return {**previa, "etapa": etapa, "reusado_de": n - 1}
    apart = c.conf["particion"]["apartadas"]
    por = ctx.motor.medir(n, etapa, modelo, apart, ctx.p.semillas_medida, reloj)
    r = {"modelo": modelo["nombre"], "por_tarea": por}
    si, de = _pares(r)
    return {**r, "resueltos": si, "pares": de,
            "fila": f"resueltas {si}/{de} pares ({len(apart)} apartadas x "
                    f"{ctx.p.semillas_medida} semillas) con {modelo['nombre']}"}


def etapa_descubrir(ctx: Ctx, n: int, etapa: str, reloj: Reloj) -> dict:
    entr = ctx.corrida.conf["particion"]["entrenamiento"]
    r = ctx.motor.descubrir(n, entr, reloj)
    normal = sorted(t for t, x in r.items() if x["normal"])
    reint = sorted(t for t, x in r.items() if x["reintento"])
    desc = sorted(set(normal) | set(reint))
    dato = {"por_tarea": r, "normal": len(normal), "reintento": len(reint),
            "descubiertas": desc, "total": len(entr),
            "fila": f"descubiertas normal {len(normal)}/{len(entr)}, con reintento "
                    f"{len(reint)}/{len(entr)}, alguna {len(desc)}/{len(entr)}"}
    if len(desc) < ctx.p.min_descubiertas:
        raise Parada("POCAS_DESCUBIERTAS", f"{len(desc)} tareas resueltas, mínimo "
                                           f"{ctx.p.min_descubiertas}")
    return dato


def etapa_planificar(ctx: Ctx, n: int, etapa: str, reloj: Reloj) -> dict:
    desc = ctx.corrida.hecho(n, "descubrir")["descubiertas"]
    r = ctx.motor.planificar(n, desc, reloj)
    return {**r, "fila": f"planes aceptados {r['aceptados']}/{r['generados']} "
                         f"({r['tareas']} tareas, k={ctx.p.k})"}


def etapa_reejecutar(ctx: Ctx, n: int, etapa: str, reloj: Reloj) -> dict:
    acept = ctx.corrida.hecho(n, "planificar")["aceptados"]
    r = ctx.motor.reejecutar(n, acept, reloj)
    return {**r, "fila": f"reejecuciones resueltas {r['resueltas']}/"
                         f"{r['corridas']} ({acept} planes x m={ctx.p.m})"}


def etapa_exportar(ctx: Ctx, n: int, etapa: str, reloj: Reloj) -> dict:
    r = ctx.motor.exportar(n, ctx.corrida.conf["particion"]["entrenamiento"], reloj)
    est = estadisticas_datos(r["trayectorias"], r["ajuste"])
    fuera = sorted(set(est["tareas"]) & set(ctx.corrida.conf["particion"]
                                            ["apartadas"]))
    if fuera:
        raise Parada("APARTADAS", f"trayectorias de tareas apartadas: {fuera[:5]}")
    dato = {**est, "ajuste": str(r["ajuste"]),
            "fila": f"trayectorias {est['trayectorias']} de {len(est['tareas'])} "
                    f"tareas; tokens entrenados {est['tokens']:,}; mediana por "
                    f"tarea {est['tokens_por_tarea_mediana']:,.0f}; razonamiento "
                    f"mediana {est['razonamiento_mediana']:,.0f} caracteres"}
    if est["trayectorias"] < ctx.p.min_trayectorias:
        raise Parada("POCAS_TRAYECTORIAS", f"{est['trayectorias']} trayectorias, "
                                           f"mínimo {ctx.p.min_trayectorias}")
    return dato


def etapa_entrenar(ctx: Ctx, n: int, etapa: str, reloj: Reloj) -> dict:
    datos = pathlib.Path(ctx.corrida.hecho(n, "exportar")["ajuste"])
    base = ctx.modelo("vigente")
    sal = ctx.motor.entrenar(n, datos, base, reloj)
    per = perdidas(sal / "metricas.jsonl")
    val = per["validacion"]
    dato = {"salida": str(sal), "adaptador": str(sal / "adaptador"), **per}
    if per["nan"] or len(val) < 2 or not val[-1][1] < val[0][1]:
        raise Parada("PERDIDA", f"validación {val} (NaN: {per['nan']})")
    ctx.corrida.crear(sal, 0.5, "superada", n)
    dato["fila"] = (f"pérdida de validación {val[0][1]:.4f} -> {val[-1][1]:.4f} "
                    f"en {per['pasos']} pasos")
    return dato


def etapa_cuantizar(ctx: Ctx, n: int, etapa: str, reloj: Reloj) -> dict:
    ad = pathlib.Path(ctx.corrida.hecho(n, "entrenar")["adaptador"])
    r = ctx.motor.cuantizar(n, ad, ctx.modelo("vigente"), reloj)
    v = r["verificacion"]
    if not v["ok"]:
        raise Parada("VERIFICACION", f"{v.get('malos')} "
                                     f"expertos {v.get('expertos_iguales')}")
    return {**r, "fila": f"verificado: {v['archivos']} archivos con las claves, "
                         f"formas y tipos del vigente; expertos iguales "
                         f"{v.get('expertos_iguales', '-')}; huella "
                         f"{v.get('huella')}"}


def etapa_decidir(ctx: Ctx, n: int, etapa: str, reloj: Reloj) -> dict:
    c = ctx.corrida
    return regla_decidir(ctx.p, c.hecho(n, "medir"), c.hecho(n, "medir_nuevo"))


def regla_decidir(p: Parametros, viejo: dict, nuevo: dict) -> dict:
    """Adoptar o no, con las mediciones del vigente y del candidato
    (``por_tarea``: tarea -> lista de resueltas por semilla)."""
    sv, de = _pares(viejo)
    sn, de2 = _pares(nuevo)
    mayoria = (lambda xs: sum(xs) * 2 > len(xs))
    empiezan = sorted(t for t in nuevo["por_tarea"]
                      if mayoria(nuevo["por_tarea"][t])
                      and not mayoria(viejo["por_tarea"][t]))
    dejan = sorted(t for t in nuevo["por_tarea"]
                   if not mayoria(nuevo["por_tarea"][t])
                   and mayoria(viejo["por_tarea"][t]))
    delta = (sn - sv) / de if de else 0.0
    adopta = (de == de2 and de >= p.min_pares and delta >= p.margen
              and len(empiezan) > len(dejan))
    porque = (f"{sn}/{de2} contra {sv}/{de} ({100 * delta:+.1f} puntos; margen "
              f"{100 * p.margen:.1f}, pares mínimos {p.min_pares}); "
              f"empiezan {len(empiezan)}, dejan {len(dejan)}")
    return {"adoptado": adopta, "delta": delta, "empiezan": empiezan,
            "dejan": dejan, "resueltos_viejo": sv, "resueltos_nuevo": sn,
            "pares": de, "fila": ("ADOPTADO " if adopta else "descartado ") + porque}


FUNCIONES = {"medir": etapa_medir, "descubrir": etapa_descubrir,
             "planificar": etapa_planificar, "reejecutar": etapa_reejecutar,
             "exportar": etapa_exportar, "entrenar": etapa_entrenar,
             "cuantizar": etapa_cuantizar, "medir_nuevo": etapa_medir,
             "decidir": etapa_decidir}


# ------------------------------------------------------------ resumen e informe

def resumen(c: Corrida) -> dict:
    e = c.estado()
    filas = []
    for d in sorted(c.raiz.glob("vuelta_*")):
        n = int(d.name.split("_")[1])
        g = {x: c.hecho(n, x) or {} for x in ETAPAS}
        segs = sum(g[x].get("segundos", 0) for x in ETAPAS
                   if not g[x].get("reusado_de"))
        filas.append({
            "vuelta": n,
            "apartadas_resueltas": (f"{g['medir_nuevo'].get('resueltos')}/"
                                    f"{g['medir_nuevo'].get('pares')}"
                                    if g["medir_nuevo"] else "-"),
            "antes": (f"{g['medir'].get('resueltos')}/{g['medir'].get('pares')}"
                      if g["medir"] else "-"),
            "descubiertas": (f"{g['descubrir'].get('normal')}/"
                             f"{g['descubrir'].get('reintento')}"
                             if g["descubrir"] else "-"),
            "planes_aceptados": g["planificar"].get("aceptados", "-"),
            "trayectorias": g["exportar"].get("trayectorias", "-"),
            "tokens": g["exportar"].get("tokens", "-"),
            "tokens_por_tarea_mediana": g["exportar"].get(
                "tokens_por_tarea_mediana", "-"),
            "razonamiento_mediana": g["exportar"].get("razonamiento_mediana", "-"),
            "horas_placa": round(segs / 3600, 2),
            "decision": e["vueltas"].get(str(n), "en curso"),
            "empiezan": g["decidir"].get("empiezan", []),
            "dejan": g["decidir"].get("dejan", []),
        })
    return {"vueltas": filas, "vigente": e.get("vigente"), "parado": e.get("parado")}


def escribir_resumen(c: Corrida) -> dict:
    r = resumen(c)
    escribir_json(c.raiz / "resumen.json", r)
    cab = ("| vuelta | apartadas resueltas (antes -> después) | descubiertas "
           "normal/+reintento | planes aceptados | trayectorias | tokens entrenados "
           "| tokens por tarea (mediana) | razonamiento (mediana, car.) | horas de "
           "placa | decisión |")
    lineas = ["# Resumen RSI", "", cab, "|" + "---|" * 10]
    for f in r["vueltas"]:
        lineas.append(
            f"| {f['vuelta']} | {f['antes']} -> {f['apartadas_resueltas']} | "
            f"{f['descubiertas']} | {f['planes_aceptados']} | {f['trayectorias']} | "
            f"{f['tokens']} | {f['tokens_por_tarea_mediana']} | "
            f"{f['razonamiento_mediana']} | {f['horas_placa']} | {f['decision']} |")
    lineas += ["", "## Por tarea apartada", ""]
    for f in r["vueltas"]:
        lineas.append(f"- vuelta {f['vuelta']}: empezaron a resolverse "
                      f"{f['empiezan'] or 'ninguna'}; dejaron de resolverse "
                      f"{f['dejan'] or 'ninguna'}")
    if r["parado"]:
        p = r["parado"]
        lineas += ["", f"## Parada: {p['codigo']}", "", p["motivo"], "",
                   f"Qué hacer: {p['que_hacer']}"]
    seguro(c.raiz / "resumen.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return r


def informe_q4(ctx: Ctx, n: int) -> None:
    """Opinión del Qwen4 sobre la vuelta: no cambia ninguna decisión."""
    r = leer_json(ctx.corrida.raiz / "resumen.json", {})
    plantilla = PROMPT_INFORME.read_text(encoding="utf-8")
    prompt = (plantilla
              .replace("{{PARAMETROS}}", json.dumps(dataclasses.asdict(ctx.p),
                                                    ensure_ascii=False))
              .replace("{{RESUMEN}}", json.dumps(r, ensure_ascii=False)[:20000])
              .replace("{{FALLOS}}", json.dumps(ctx.motor.fallos(n, 8),
                                                ensure_ascii=False)))
    cab = (f"> OPINIÓN DEL MODELO ({ctx.servido}, prompt `rsi/informe_v1.md` sha "
           f"{sha(plantilla.encode())[:12]}). No cambia ninguna decisión de la "
           f"corrida: las decisiones son las reglas de `rsi.json`.\n\n")
    try:
        texto = ctx.cliente().chat([{"role": "user", "content": prompt}],
                                   MUESTREO_INFORME, ctx.p.semilla + n)
    except (OSError, urllib.error.URLError, ValueError) as e:
        texto = f"(sin informe: {type(e).__name__}: {e})"
    seguro(ctx.corrida.vdir(n) / "informe_q4.md").write_text(cab + texto.strip() + "\n",
                                                       encoding="utf-8")
    ctx.fila(f"v{n:02d} informe  ok  opinión del modelo en "
             f"{ctx.corrida.vdir(n) / 'informe_q4.md'}")


# ------------------------------------------------------------ chequear

def faltantes(ctx: Ctx) -> list[dict]:
    """Lo que falta para empezar o seguir, con el comando para conseguirlo."""
    import fabrica_tareas_q4 as FT

    out = []
    nom = ctx.corrida.raiz.name
    if not ctx.tareas_previas():
        for d in ctx.motor.descargas():
            if d["tipo"] == "filas" and not d["hecho"]:
                out.append({"codigo": "FILAS", "que": d["id"],
                            "comando": f"rsi_q4.py op {nom} bajar {d['id']}"})
        if not out:
            out.append({"codigo": "FILAS", "que": "filas sin tareas del piloto",
                        "comando": "revisar parametros.fuentes_filas en rsi.toml"})
        return out
    for d in ctx.motor.descargas():
        if d["tipo"] != "imagen":
            continue
        img = d["id"].split(":", 1)[1]
        if (ctx.imagenes / FT.nombre_imagen(img) / "imagen.json").is_file():
            continue
        if not d["hecho"]:
            out.append({"codigo": "IMAGENES", "que": d["id"],
                        "comando": f"rsi_q4.py op {nom} bajar {d['id']}",
                        "gb": d.get("gb")})
        out.append({"codigo": "IMAGENES", "que": d["id"] + " (exportar)",
                    "comando": f"rsi_q4.py op {nom} exportar-imagen {d['id']}"})
    return out


def disco_vuelta(ctx: Ctx, desde: str = "medir") -> float:
    return sum(ctx.motor.escribe_gb(e) for e in ETAPAS[NUM[desde] - 1:])


def chequear(ctx: Ctx) -> list[str]:
    filas = []
    falta = faltantes(ctx)
    for f in falta:
        filas.append(f"FALTA {f['codigo']}: {f['que']} -> {f['comando']}")
    libre = ctx.libre()
    nec = disco_vuelta(ctx)
    filas.append(f"{'ok ' if libre - nec >= ctx.p.piso_gb else 'MAL'} disco: libres "
                 f"{libre:.1f} GB; una vuelta escribe hasta {nec:.1f} GB; piso "
                 f"{ctx.p.piso_gb:.0f} GB")
    filas += filas_ram(ctx)
    filas.append(fila_base(ctx))
    if isinstance(ctx.motor, MotorReal):
        import candado_gpu

        q = candado_gpu.quien()
        filas.append(f"{'ok ' if not q else '---'} placa: "
                     f"{'libre' if not q else 'tomada por ' + q} (correr espera "
                     f"su turno)")
        r = subprocess.run(["git", "-C", str(AQUI), "log", "-1", "--format=%h %s"],
                           capture_output=True, text=True)
        b = subprocess.run(["git", "-C", str(AQUI), "branch", "--show-current"],
                           capture_output=True, text=True)
        filas.append(f"ok  rama {b.stdout.strip()} en {r.stdout.strip()}")
        vivas = placas_en_uso()
        filas.append(f"{'---' if vivas else 'ok '} pruebas del panel vivas: "
                     f"{vivas or 'ninguna'}")
        faltan_mod = []
        for k, v in ctx.modelos().items():
            ok = pathlib.Path(v).exists()
            faltan_mod += [] if ok else [k]
            filas.append(f"{'ok ' if ok else 'MAL'} modelo {k}: "
                         f"{'está' if ok else 'no está (no se baja: va en [modelos])'}"
                         f" {v}")
        hw = ctx.config().get("hardware") or HARDWARE_CUBIERTO
        malos = revisar_hardware(hw, ctx.p)
        for m in malos:
            filas.append(f"MAL hardware: {m} (no se promete lo que no se calcula)")
        if "ple_fp8" not in faltan_mod:
            filas.append(fila_ple_fp8(ctx.modelos()["ple_fp8"]))
        if not malos and not faltan_mod:
            ok, cuenta = cuenta_entrenador(ctx)
            filas += [f"{'ok ' if ok else 'MAL'} entrenador: {x}" for x in cuenta]
            filas.append(fila_ram_entrenar(ctx.p, cuenta))
        s = ctx.config().get("servidor") or {}
        filas.append(f"ok  servidor {s.get('tipo', 'propio')}")
        if isinstance(ctx.srv, ServidorEngine):
            filas += filas_engine(ctx, s)
    return filas


def fila_ple_fp8(ruta: str) -> str:
    """La tabla PLE con la que se calibra tiene que ser la FP8 oficial."""
    import receta_q4

    try:
        f = receta_q4.formato_ple(pathlib.Path(ruta))
    except (OSError, ValueError, KeyError) as e:
        f = f"ilegible ({type(e).__name__})"
    if f == "fp8":
        return f"ok  tabla PLE para calibrar: FP8 en {ruta}"
    return (f"MAL tabla PLE para calibrar: {ruta} trae {f or 'ninguna'}, no la FP8 "
            f"oficial; [modelos] ple_fp8 = una carpeta con la FP8 (q4-w4r368 la "
            f"trae en sus resto-*)")


def fila_ram_entrenar(p: Parametros, cuenta: list[str]) -> str:
    """La RAM de entrenar contra la de la cuenta del entrenador (GiB -> GB)."""
    fila = next((x for x in cuenta if x.startswith("ajuste cuenta ram")), "")
    gib = [float(x) for x in re.findall(r"([\d.]+) GiB", fila)]
    if len(gib) < 2:
        return "--- RAM de entrenar: la cuenta no la da"
    gb = sum(gib[:2]) * 2**30 / 1e9
    ok = gb <= p.ram_entrenar_gb
    return (f"{'ok ' if ok else 'MAL'} RAM de entrenar: la cuenta da {gb:.1f} GB "
            f"(estimado); declarado {p.ram_entrenar_gb:.0f} GB (tope del scope)")


def filas_ram(ctx: Ctx) -> list[str]:
    """La RAM para las etapas con el servidor ABAJO: la disponible más la que
    libera el engine si está arriba (las pesadas corren con el engine bajado)."""
    ram = ctx.motor.ram()
    extra, de = 0.0, ""
    if isinstance(ctx.srv, ServidorEngine) and ctx.srv.salud()[0]:
        gb, texto = ctx.srv.memoria_gb()
        if gb is None:
            de = f" (el engine está arriba y no se sabe cuánto libera: {texto})"
        else:
            extra = gb
            de = f" + {gb:.1f} que libera el engine al bajarlo ({texto})"
    p = ctx.p
    nr = ram_mayor(p)
    out = [f"{'ok ' if ram + extra >= nr else 'MAL'} RAM con el servidor abajo: "
           f"disponibles {ram:.1f} GB{de} = {ram + extra:.1f}; la etapa más grande "
           f"declara {nr:.0f} GB"]
    out.append(f"ok  RAM declarada: entrenar {p.ram_entrenar_gb:.0f} GB (cuenta del "
               f"entrenador + margen), cuantizar 2 x {p.ram_cuantizar_gb:.0f} GB "
               f"(calibrar ‖ cuantizar; *estimado*, sin medición), resto "
               f"{p.ram_gb:.0f}; cada proceso con ese MemoryMax")
    return out


def filas_engine(ctx: Ctx, s: dict) -> list[str]:
    """Puntero, clave y salud del engine, y los pasos del dueño si falta algo."""
    out = []
    puntero = ctx.srv.puntero()
    hecho = puntero.is_symlink() and puntero.exists()
    ok, texto = ctx.srv.revisar_puntero()
    reinicio = reinicio_pendiente(s) if ok else None
    if not hecho:
        out.append(f"MAL puntero del engine: falta {puntero} (lo crea `rsi_q4.py "
                   f"crear {ctx.corrida.raiz.name} --config …`)")
    else:
        out.append(f"ok  puntero {puntero} -> {os.path.realpath(puntero)}")
    out.append(f"{'ok ' if ok else 'MAL'} puntero del engine: {texto}")
    if reinicio:
        out.append(f"MAL engine: {reinicio}")
    if not hecho or not ok or reinicio:
        var = s.get("variable_puntero")
        out.append(
            "--- pasos del dueño (una vez; el script no edita el .env): 1) crear la "
            f"corrida: `rsi_q4.py crear {ctx.corrida.raiz.name} --config …` (deja "
            "el puntero en lo que sirve hoy); 2) agregar al .env del engine "
            f"`{var}={puntero}`; 3) reiniciar el engine una vez "
            f"(`{' '.join(s.get('bajar') or [])}` y `{' '.join(s.get('subir') or [])}`"
            ") y esperar que esté sano; 4) `rsi_q4.py chequear` sin MAL; 5) "
            "`rsi_q4.py ensayo`; 6) `rsi_q4.py correr`")
    clave = leer_clave(s)
    out.append(f"{'ok ' if clave else 'MAL'} clave del engine: "
               f"{'se lee' if clave else 'no se encuentra'} (variable "
               f"{s.get('clave_env')})")
    sano, texto = ctx.srv.salud()
    out.append(f"{'ok ' if sano else '---'} engine: "
               f"{'arriba, ' + texto if sano else 'abajo'}")
    return out


def reinicio_pendiente(s: dict) -> str | None:
    """Si el .env del engine cambió después de que arrancó el contenedor, el
    puntero todavía no rige (``docker inspect``, solo lectura)."""
    env, nombre = s.get("env_engine") or "", s.get("contenedor") or ""
    if not env or not nombre or not pathlib.Path(env).is_file():
        return None
    try:
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}}",
                            nombre], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    arranque = desde_rfc3339(r.stdout.strip()) if not r.returncode else None
    if arranque is None:
        return None
    if pathlib.Path(env).stat().st_mtime > arranque:
        return ("el .env cambió después de que arrancó: reiniciarlo una vez para que "
                "tome el puntero")
    return None


def desde_rfc3339(texto: str) -> float | None:
    """``2026-12-08T17:40:01.123456789Z`` -> segundos epoch (None si no se lee)."""
    import datetime

    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?(Z|[+-]\d\d:\d\d)$",
                 texto)
    if not m:
        return None
    frac = (m.group(2) or ".0")[:7]
    zona = "+00:00" if m.group(3) == "Z" else m.group(3)
    try:
        return datetime.datetime.fromisoformat(m.group(1) + frac + zona).timestamp()
    except ValueError:
        return None


# ------------------------------------------------------------ correr

def tope_s(p: Parametros, etapa: str) -> float:
    return 3600 * float(p.topes_h.get(etapa, 12))


def preparar(ctx: Ctx, tareas_archivo: pathlib.Path | None) -> None:
    """Arranque en frío: tareas, imágenes y validación; con el operador para lo que
    falte. Una vez por corrida (``preparado.json``)."""
    import fabrica_tareas_q4 as FT

    c = ctx.corrida
    if (c.raiz / "preparado.json").is_file():
        return
    ctx.etapa = "preparar"
    if tareas_archivo and not (c.raiz / "tareas.json").is_file():
        FT.escribir(FT.cargar(tareas_archivo), c.raiz / "tareas_fuente.json")
    for _ in range(2):
        falta = faltantes(ctx)
        if not falta:
            break
        ctx.asegurar_servidor("vigente")
        cod = falta[0]["codigo"]
        fin, motivo = Operador(ctx).sesion({
            "codigo": cod, "etapa": "preparar", "faltan": falta[:40],
            "motivo": f"faltan {len(falta)} elementos para empezar",
            "necesita_gb": sum(float(f.get("gb") or 0) for f in falta)})
        if fin == "parar":
            raise Parada("OPERADOR_PARO", motivo)
        if fin == "tope":
            raise Parada("OPERADOR_TOPE", motivo)
    falta = faltantes(ctx)
    if falta:
        raise Parada(falta[0]["codigo"], "faltan: " + ", ".join(
            f["que"] for f in falta[:10]))
    tareas = ctx.tareas_previas()
    ctx.fila(f"preparar     ok  {len(tareas)} tareas; validando con el juez")
    vals = ctx.motor.validar(tareas)
    ok = {v["id"] for v in vals if v["ok"]}
    validas = [t for t in tareas if t["id"] in ok]
    sha_t = FT.escribir(validas, c.raiz / "tareas.json")
    ent, apa = partir([t["id"] for t in validas], ctx.p.semilla, ctx.p.frac_apartadas)
    conf = c.conf
    conf.update({"tareas_sha256": sha_t,
                 "particion": {"semilla": ctx.p.semilla,
                               "frac": ctx.p.frac_apartadas,
                               "entrenamiento": ent, "apartadas": apa}})
    escribir_json(c.raiz / "rsi.json", conf)
    escribir_json(c.raiz / "preparado.json", {"validas": len(validas),
                                              "invalidas": sorted(
                                                  {t["id"] for t in tareas} - ok)})
    ctx.fila(f"preparar     ok  válidas {len(validas)}/{len(tareas)}; "
             f"entrenamiento {len(ent)}, apartadas {len(apa)} (semilla "
             f"{ctx.p.semilla}, fija)")


def revisar_huella(ctx: Ctx) -> None:
    c = ctx.corrida
    conf = c.conf
    if "tareas_sha256" not in conf:
        return
    actual = sha((c.raiz / "tareas.json").read_bytes())
    registrado = leer_json(c.raiz / "huellas.json", {}).get("tareas_archivo")
    if registrado is None:
        escribir_json(c.raiz / "huellas.json", {"tareas_archivo": actual})
    elif registrado != actual:
        raise Parada("HUELLA", "tareas.json cambió desde que empezó la corrida")
    ids = sorted(conf["particion"]["entrenamiento"] + conf["particion"]["apartadas"])
    if ids != sorted(ctx.definiciones()):
        raise Parada("HUELLA", "la partición no cubre las tareas registradas")


def guardas_etapa(ctx: Ctx, n: int, etapa: str) -> None:
    nec = ctx.motor.escribe_gb(etapa)
    libre = ctx.libre()
    if libre - nec < ctx.p.piso_gb:
        raise Parada("DISCO", f"{etapa} escribe hasta {nec:.1f} GB y hay {libre:.1f}"
                              f" libres: quedarían menos que el piso "
                              f"{ctx.p.piso_gb:.0f}")
    ram, nr = ctx.motor.ram(), ctx.motor.ram_gb(etapa)
    if ram < nr:
        raise Parada("RAM", f"{etapa} declara {nr:.0f} GB y hay {ram:.1f} "
                            f"disponibles")
    hechas = sum((ctx.corrida.hecho(n, e) or {}).get("segundos", 0) for e in ETAPAS)
    if hechas > 3600 * ctx.p.tope_vuelta_h:
        raise Parada("TOPE_TIEMPO", f"la vuelta {n} lleva {hechas / 3600:.1f} h, "
                                    f"tope {ctx.p.tope_vuelta_h:.0f}")


def ejecutar_etapa(ctx: Ctx, n: int, etapa: str) -> dict:
    c = ctx.corrida
    ya = c.hecho(n, etapa)
    i = NUM[etapa]
    if ya:
        ctx.fila(f"v{n:02d} {i}/9 {etapa:<11} ya estaba: {ya.get('fila', '')}")
        return ya
    ctx.vuelta, ctx.etapa = n, etapa
    reintentos = 0
    sesiones = 0
    while True:
        try:
            ctx.asegurar_servidor(SERVIDO_EN[etapa])
            guardas_etapa(ctx, n, etapa)
            if ctx.panel is not None:
                ctx.panel.etapa(f"v{n:02d} {i}/9 {etapa}", tope_s(ctx.p, etapa))
            ctx.avance(0, 0)
            t0 = time.time()
            reloj = Reloj(tope_s(ctx.p, etapa))
            dato = FUNCIONES[etapa](ctx, n, etapa, reloj)
            reloj.revisar(etapa)
            dato = {**dato, "etapa": etapa, "vuelta": n,
                    "segundos": round(time.time() - t0, 1)}
            escribir_json(c.registro(n, etapa), dato)
            ctx.fila(f"v{n:02d} {i}/9 {etapa:<11} ok  {dato.get('fila', '')} "
                     f"({dato['segundos'] / 60:.1f} min)")
            return dato
        except Parada as p:
            parada = p
        except (CorteSimulado, KeyboardInterrupt):
            raise
        except Exception as e:  # una etapa que falla: motivo textual
            parada = Parada("ETAPA_FALLO", f"{etapa}: {type(e).__name__}: "
                                           f"{str(e).strip()[:400]}")
        ctx.fila(f"v{n:02d} {i}/9 {etapa:<11} MAL {parada.codigo}: "
                 f"{parada.motivo[:200]}")
        if parada.codigo not in OPERABLES or ctx.servido is None or sesiones >= 3:
            raise parada
        sesiones += 1
        fin, motivo = Operador(ctx).sesion({
            "codigo": parada.codigo, "etapa": etapa, "fallo":
            parada.codigo == "ETAPA_FALLO", "motivo": parada.motivo,
            "necesita_gb": ctx.motor.escribe_gb(etapa)})
        if fin == "parar":
            raise Parada("OPERADOR_PARO", motivo)
        if fin == "tope":
            raise Parada("OPERADOR_TOPE", motivo)
        if fin == "reintentar":
            if reintentos >= ctx.p.reintentos_etapa:
                raise parada
            reintentos += 1
        elif parada.codigo == "ETAPA_FALLO":
            raise parada


def cerrar_vuelta(ctx: Ctx, n: int, adoptada: bool) -> None:
    c = ctx.corrida
    e = c.estado()
    e["vueltas"][str(n)] = "adoptada" if adoptada else "descartada"
    padre, hijo = e["vigente"], ctx.modelo("candidato")
    e.setdefault("linaje", []).append({
        "vuelta": n, "padre": padre["nombre"],
        "padre_huella": huella_dir(pathlib.Path(padre["servible"])),
        "candidato": hijo["nombre"], "servible": hijo["servible"],
        "huella": (c.hecho(n, "cuantizar") or {}).get("verificacion", {})
        .get("huella") or huella_dir(pathlib.Path(hijo["servible"])),
        "decision": e["vueltas"][str(n)]})
    if adoptada:
        e["vigente"] = hijo
        e["vuelta"] = n + 1
    c.guardar_estado(e)
    escribir_resumen(c)
    informe_q4(ctx, n)
    revisar_base(ctx)


def correr(ctx: Ctx, vueltas: int, hasta: str | None = None,
           desde: str | None = None,
           tareas_archivo: pathlib.Path | None = None) -> int:
    c = ctx.corrida
    e = c.estado()
    if e.get("parado"):
        p = e["parado"]
        if p["codigo"] == "NO_MEJORA":
            ctx.fila(f"rsi          fin  la corrida terminó: {p['motivo']}")
            return 0
        if p["codigo"] == "TOPE_VUELTAS" and e["vuelta"] > vueltas:
            ctx.fila(f"rsi          fin  ya se hicieron {vueltas} vueltas")
            return 0
        ctx.fila(f"rsi          retoma después de {p['codigo']}: {p['motivo'][:150]}")
        e["parado"] = None
        c.guardar_estado(e)
    if e.get("vigente") is None:
        e["vigente"] = c.conf["vigente_inicial"]
        c.guardar_estado(e)
    try:
        try:
            revisar_hardware_real(ctx)
            preparar(ctx, tareas_archivo)
            revisar_huella(ctx)
            while True:
                n = c.estado()["vuelta"]
                if n > vueltas:
                    raise Parada("TOPE_VUELTAS", f"{vueltas} vueltas hechas")
                if desde:
                    for x in ETAPAS[NUM[desde] - 1:]:
                        r = c.registro(n, x)
                        if r.is_file():
                            os.replace(seguro(r), seguro(r.with_suffix(".anterior")))
                    desde = None
                ctx.vuelta = n
                for etapa in ETAPAS:
                    if etapa == "medir" and not c.hecho(n, "medir"):
                        nec = disco_vuelta(ctx)
                        if ctx.libre() - nec < ctx.p.piso_gb:
                            ctx.etapa = etapa
                            _disco_vuelta(ctx, n, nec)
                    dato = ejecutar_etapa(ctx, n, etapa)
                    if etapa == "decidir":
                        cerrar_vuelta(ctx, n, dato["adoptado"])
                        if not dato["adoptado"]:
                            raise Parada("NO_MEJORA", dato["fila"])
                    if hasta and etapa == hasta:
                        ctx.fila(f"rsi          --hasta {hasta}: queda para retomar")
                        return 0
        finally:
            ctx.dejar_servidor()
    except Parada as p:
        e = c.estado()
        e["parado"] = {"codigo": p.codigo, "motivo": p.motivo,
                       "que_hacer": QUE_HACER.get(p.codigo, ""),
                       "vuelta": ctx.vuelta, "etapa": ctx.etapa, "t": time.time()}
        c.guardar_estado(e)
        escribir_resumen(c)
        final = p.codigo in FINALES
        ctx.fila(f"rsi parada   {'fin' if final else 'MAL'} {p.codigo}: "
                 f"{p.motivo[:300]} | qué hacer: {QUE_HACER.get(p.codigo, '')}")
        return 0 if final else 1


def revisar_hardware_real(ctx: Ctx) -> None:
    """Con el modelo: el hardware declarado tiene que ser uno que la cuenta del
    entrenador cubre, y la cuenta tiene que entrar en la memoria declarada."""
    if not isinstance(ctx.motor, MotorReal):
        return
    malos = revisar_hardware(ctx.config()["hardware"], ctx.p)
    if malos:
        raise Parada("HARDWARE", "; ".join(malos))
    if not (ctx.corrida.raiz / "hardware.json").is_file():
        ok, filas = cuenta_entrenador(ctx)
        for f in filas:
            ctx.fila(f"hardware     {f}")
        if not ok:
            raise Parada("HARDWARE", filas[-1])
        escribir_json(ctx.corrida.raiz / "hardware.json", {"cuenta": filas})


def _disco_vuelta(ctx: Ctx, n: int, nec: float) -> None:
    """Antes de la vuelta: si no entra entera, el operador (servidor arriba) puede
    limpiar lo regenerable; si sigue sin entrar, para."""
    for _ in range(2):
        libre = ctx.libre()
        if libre - nec >= ctx.p.piso_gb:
            return
        motivo = (f"la vuelta {n} escribe hasta {nec:.1f} GB y hay {libre:.1f} "
                  f"libres; piso {ctx.p.piso_gb:.0f}")
        ctx.fila(f"v{n:02d} disco      MAL {motivo}")
        ctx.asegurar_servidor("vigente")
        fin, m = Operador(ctx).sesion({"codigo": "DISCO", "etapa": "medir",
                                       "motivo": motivo, "necesita_gb": nec})
        if fin == "parar":
            raise Parada("OPERADOR_PARO", m)
        if fin == "tope":
            raise Parada("OPERADOR_TOPE", m)
    if ctx.libre() - nec < ctx.p.piso_gb:
        raise Parada("DISCO", f"la vuelta {n} escribe hasta {nec:.1f} GB y hay "
                              f"{ctx.libre():.1f} libres; piso {ctx.p.piso_gb:.0f}")


# ------------------------------------------------------------ configuración

# Relativas a la carpeta de datos del repo (candado_gpu.datos()).
# ple_fp8: la tabla PLE FP8 oficial con la que se calibra. q4-w4r368 la trae tal
# cual en sus resto-* (cuantizar_q4.resto copia los trozos de --ple sin tocarlos),
# así que sirve en lugar de la carpeta q4-fp8. servible_inicial: lo que sirve hoy
# el engine (el puntero apunta ahí al crear la corrida).
DEFECTO_MODELOS = {"base_bf16": "q4-base", "w4": "q4-w4r368",
                   "ple4": "q4-w4r368-ple4", "ple_fp8": "q4-w4r368",
                   "calib": "mezcla/calib.npy", "servida": "q4-w4r368",
                   "servible_inicial": "q4-w4r368-ple4"}
# Lo único que calcula hoy la cuenta del entrenador repartido.
HARDWARE_CUBIERTO = {"placas": 2, "memoria_placa_gib": 24.0}
SECCIONES = ("parametros", "modelos", "hardware", "servidor")


def cargar_config(ruta: pathlib.Path | None, datos: pathlib.Path) -> dict:
    """``rsi.toml`` (ver ``rsi/rsi.toml.ejemplo``): rutas de modelos relativas a la
    carpeta de datos; las de ``servidor`` relativas a la carpeta del archivo."""
    import tomllib

    d = tomllib.loads(ruta.read_text(encoding="utf-8")) if ruta else {}
    malos = sorted(set(d) - set(SECCIONES))
    if malos:
        raise SystemExit(f"{ruta}: secciones desconocidas {malos}")
    Parametros.de(d.get("parametros", {}))
    modelos = {**DEFECTO_MODELOS, **d.get("modelos", {})}
    modelos = {k: str(datos / v) if not os.path.isabs(v) else v
               for k, v in modelos.items()}
    srv = {"tipo": "propio", **d.get("servidor", {})}
    if srv["tipo"] not in ("propio", "engine"):
        raise SystemExit(f"servidor.tipo {srv['tipo']!r}: propio o engine")
    base = ruta.resolve().parent if ruta else pathlib.Path.cwd()
    for k in ("clave_archivo", "env_engine"):
        if srv.get(k) and not os.path.isabs(srv[k]):
            srv[k] = str(base / srv[k])
    hw = {**HARDWARE_CUBIERTO, "ram_gib": 0.0, **d.get("hardware", {})}
    return {"parametros": d.get("parametros", {}), "modelos": modelos,
            "servidor": srv, "hardware": hw}


def revisar_hardware(hw: dict, p: Parametros) -> list[str]:
    """Lo que la configuración declara y la cuenta no cubre (vacío: cubierto)."""
    out = []
    if int(hw["placas"]) != HARDWARE_CUBIERTO["placas"]:
        out.append(f"{hw['placas']} placas: la cuenta del entrenador repartido "
                   f"cubre {HARDWARE_CUBIERTO['placas']}")
    if float(hw["memoria_placa_gib"]) < HARDWARE_CUBIERTO["memoria_placa_gib"]:
        out.append(f"{hw['memoria_placa_gib']} GiB por placa: la cuenta cubre "
                   f"{HARDWARE_CUBIERTO['memoria_placa_gib']:.0f} GiB o más")
    nr = ram_mayor(p)
    if float(hw.get("ram_gib") or 0) < nr:
        out.append(f"RAM declarada {hw.get('ram_gib')} GiB: la etapa más grande "
                   f"declara {nr:.0f}")
    return out


def cuenta_entrenador(ctx: Ctx) -> tuple[bool, list[str]]:
    """``entrenar_ajuste_q4.py --modo repartido --solo-cuenta`` (lee cabeceras, no
    carga pesos): el total estimado de cada placa contra la memoria declarada."""
    mod, hw = ctx.modelos(), ctx.config()["hardware"]
    placas = ",".join(f"cuda:{i}" for i in range(int(hw["placas"])))
    r = subprocess.run([sys.executable, str(AQUI / "entrenar_ajuste_q4.py"),
                        "--modo", "repartido", "--solo-cuenta", "--base",
                        mod["base_bf16"], "--w4", mod["w4"], "--ple4", mod["ple4"],
                        "--placas", placas], capture_output=True, text=True,
                       timeout=1800)
    filas = [x[len("fila "):] for x in r.stdout.splitlines()
             if x.startswith("fila ajuste cuenta")]
    if r.returncode or not filas:
        return False, filas + [f"la cuenta falló (código {r.returncode}): "
                               f"{r.stderr.strip()[-200:]}"]
    tope = float(hw["memoria_placa_gib"]) - 1.0
    totales = [float(x.rsplit("=", 1)[1].split("GiB")[0]) for x in filas
               if " placa " in x and "=" in x]
    ok = bool(totales) and all(t <= tope for t in totales)
    return ok, filas + [f"{'ok ' if ok else 'MAL'} por placa {totales} GiB "
                        f"(estimado) contra {tope:.1f} GiB utilizables"]


def placas_en_uso() -> list[str]:
    """Pruebas del panel vivas (su estado publicado en los últimos 2 min)."""
    from panel_q4 import ESTADOS

    out = []
    for f in sorted(ESTADOS.glob("*.json")):
        e = leer_json(f, {}) or {}
        if e.get("activo") and time.time() - float(e.get("t", 0)) < 120:
            out.append(str(e.get("modo")))
    return out


# ------------------------------------------------------------ CLI

def crear_o_cargar(raiz: pathlib.Path, a, datos: pathlib.Path,
                   sim: dict | None) -> Parametros:
    permitir(raiz)
    conf = leer_json(raiz / "rsi.json")
    if conf is None:
        c = cargar_config(a.config, datos)
        p = Parametros.de(c["parametros"])
        mod = c["modelos"]
        vig = ({"nombre": "m0", "servible": sim["modelo_chico"],
                "bf16": sim["modelo_chico"], "w4": sim["modelo_chico"],
                "vuelta": 0} if sim else
               {"nombre": "m0", "servible": mod["servible_inicial"],
                "bf16": mod["base_bf16"],
                "w4": mod["w4"], "vuelta": 0})
        conf = {**c, "parametros": dataclasses.asdict(p), "vigente_inicial": vig,
                "base": ({"vigente_inicial": vig["servible"]} if sim else None),
                "creada": time.strftime("%F %T"),
                "herramientas": {n: sha((AQUI / n).read_bytes()) for n in (
                    "rsi_q4.py", "rsi/operador_v1.md", "rsi/informe_v1.md")}}
        crear_dir(raiz)
        if a.config:
            shutil.copy(a.config, seguro(raiz / "rsi.toml"))
        escribir_json(raiz / "rsi.json", conf)
        escribir_json(raiz / "base_huella.json", huella_base(rutas_base(conf)))
        if c["servidor"]["tipo"] == "engine":
            # Antes de que nadie reinicie el engine: el puntero ya da lo que sirve.
            apuntar(raiz / c["servidor"].get("puntero", "actual"),
                    pathlib.Path(vig["servible"]))
        return p
    if a.config:
        print(f"fila rsi config --- la corrida ya tiene su configuración "
              f"({raiz / 'rsi.toml'}); --config no la cambia", flush=True)
    return Parametros.de(conf["parametros"])


def armar(a, datos: pathlib.Path, panel=None) -> Ctx:
    raiz = (a.raiz or datos / "t" / "rsi") / a.nombre
    sim = json.loads(a.simular.read_text()) if a.simular else None
    if a.que in ("correr", "crear", "ensayo") or (raiz / "rsi.json").is_file():
        p = crear_o_cargar(raiz, a, datos, sim)
        conf = leer_json(raiz / "rsi.json")
    else:
        conf = cargar_config(a.config, datos)
        p = Parametros.de(conf["parametros"])
    ctx = Ctx(raiz, p, panel, getattr(a, "permitir_limpiar", False))
    ctx.conf_previa = conf
    ctx.motor = MotorSimulado(ctx, sim) if sim else MotorReal(ctx, a, datos)
    ctx.srv = ctx.motor.nuevo_servidor()
    return ctx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    partes = {}
    for nombre in ("crear", "chequear", "ensayo", "estimar", "correr", "estado",
                   "resumen", "op"):
        s = sub.add_parser(nombre)
        s.add_argument("nombre")
        s.add_argument("--raiz", type=pathlib.Path, default=None,
                       help="carpeta de corridas [datos/t/rsi]")
        s.add_argument("--simular", type=pathlib.Path, default=None,
                       help="escenario JSON: CPU, sin placa ni red")
        s.add_argument("--config", type=pathlib.Path, default=None,
                       help="rsi.toml (al crear la corrida; ver "
                            "rsi/rsi.toml.ejemplo)")
        partes[nombre] = s
    r = partes["correr"]
    r.add_argument("--vueltas", type=int, default=None)
    r.add_argument("--hasta", choices=ETAPAS)
    r.add_argument("--desde", choices=ETAPAS)
    r.add_argument("--permitir-limpiar", action="store_true")
    r.add_argument("--tareas", type=pathlib.Path, default=None)
    o = partes["op"]
    o.add_argument("orden", choices=("espacio", "bajar", "exportar-imagen",
                                     "limpiar"))
    o.add_argument("arg", nargs="?", default="")
    o.add_argument("--permitir-limpiar", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    real = "--simular" not in argv
    if real:
        import fabrica_correr_q4 as FC
        import llaves_q4

        for nombre in partes:
            FC.opciones_servidor(partes[nombre], modo_posicional=False)
        llaves_q4.agregar(r)
    a = ap.parse_args(argv)
    import candado_gpu

    datos = candado_gpu.datos()
    if a.que == "correr" and not a.simular:
        return correr_real(a, datos)
    if a.que == "ensayo":
        import rsi_ensayo_q4

        return rsi_ensayo_q4.correr(a, datos)
    raiz = (a.raiz or datos / "t" / "rsi") / a.nombre
    ya = (raiz / "rsi.json").is_file()
    ctx = armar(a, datos)
    if a.que == "crear":
        s = ctx.config().get("servidor") or {}
        puntero = raiz / s.get("puntero", "actual")
        print(f"fila rsi crear {'---' if ya else 'ok '} {raiz} "
              f"{'ya existía (no se cambia)' if ya else 'creada'}", flush=True)
        if s.get("tipo") == "engine":
            print(f"fila rsi crear ok  puntero {puntero} -> "
                  f"{os.path.realpath(puntero)}; ahora: agregar al .env del engine "
                  f"{s.get('variable_puntero')}={puntero} y reiniciarlo una vez",
                  flush=True)
        return 0
    if a.que == "chequear":
        for f in chequear(ctx):
            print(f"fila rsi chequear {f}", flush=True)
        return 0
    if a.que == "estimar":
        for f in estimar(ctx, datos):
            print(f"fila rsi estimar {f}", flush=True)
        return 0
    if a.que == "estado":
        e = ctx.corrida.estado()
        print(f"fila rsi estado vuelta {e['vuelta']}; vigente "
              f"{(e.get('vigente') or {}).get('nombre')}; vueltas {e['vueltas']}; "
              f"parada {e.get('parado')}", flush=True)
        for x in e.get("linaje", []):
            print(f"fila rsi linaje vuelta {x['vuelta']}: {x['padre']} "
                  f"({x['padre_huella']}) -> {x['candidato']} ({x['huella']}) "
                  f"{x['decision']}", flush=True)
        return 0
    if a.que == "resumen":
        escribir_resumen(ctx.corrida)
        print((ctx.corrida.raiz / "resumen.md").read_text(), flush=True)
        return 0
    if a.que == "op":
        r = Ordenes(ctx, {"codigo": "a mano"}).ejecutar(a.orden, a.arg)
        anexar(ctx.corrida.raiz / "operador.jsonl",
               {"sesion": "a mano", "orden": a.orden, "arg": a.arg, "ok": r["ok"],
                "resultado": r["texto"]})
        print(f"fila rsi op {'ok ' if r['ok'] else 'NO '} {a.orden} {a.arg}: "
              f"{r['texto']}", flush=True)
        return 0 if r["ok"] else 1
    from panel_q4 import Panel

    panel = Panel(f"rsi-{a.nombre}", ctx.corrida.raiz / "avance.log")
    ctx.panel = panel
    try:
        return correr(ctx, a.vueltas or ctx.p.vueltas, a.hasta, a.desde, a.tareas)
    finally:
        panel.cerrar()


def correr_real(a, datos: pathlib.Path) -> int:
    import fabrica_correr_q4 as FC
    import llaves_q4

    a.arnes = "normal"
    raiz = (a.raiz or datos / "t" / "rsi") / a.nombre
    conf = leer_json(raiz / "rsi.json") or cargar_config(a.config, datos)
    if conf["servidor"]["tipo"] == "engine":
        # El engine ocupa la placa: la corrida la toma como suya con el candado y
        # no revisa placas libres al empezar (las revisa al bajarlo).
        a.ya_arriba = True
    llaves_q4.aplicar_candidata(a, datos)
    codigo = [1]

    def hacer(panel) -> None:
        ctx = armar(a, datos, panel)
        codigo[0] = correr(ctx, a.vueltas or ctx.p.vueltas, a.hasta, a.desde,
                           a.tareas)

    FC.con_candado(a, datos, f"rsi-{a.nombre}", raiz / "avance.log", hacer)
    return codigo[0]


def estimar(ctx: Ctx, datos: pathlib.Path) -> list[str]:
    import fabrica_rsr_q4 as RSR

    p = ctx.p
    conf = ctx.corrida.conf
    part = conf.get("particion") or {}
    ne = len(part.get("entrenamiento", [])) or round(p.piloto_tareas
                                                     * (1 - p.frac_apartadas))
    na = len(part.get("apartadas", [])) or round(p.piloto_tareas * p.frac_apartadas)
    out = [f"tareas: entrenamiento {ne}, apartadas {na} x {p.semillas_medida} "
           f"semillas = {na * p.semillas_medida} pares por medición"]
    med = ctx.medidas()
    if med:
        out.append("medido en esta corrida (media por etapa): " + ", ".join(
            f"{k} {v / 3600:.2f} h" for k, v in med.items()))
    out += [x[len("fila fabrica rsr estimar "):] for x in RSR.estimar(
        datos / "t" / "opencode", ne, p.k, p.m, p.tope_rondas)]
    out.append(f"medir: {2 * na * p.semillas_medida} sesiones por vuelta (antes y "
               f"después; desde la vuelta 2 el antes se reusa)")
    out.append("entrenar y cuantizar: SIN MEDIR en esta máquina (la receta no "
               "publica tiempos de calibrar ‖ cuantizar del 35B)")
    out.append("disco por vuelta (GB, estimado): " + ", ".join(
        f"{e} {ctx.motor.escribe_gb(e):.1f}" for e in ETAPAS)
        + f"; total {disco_vuelta(ctx):.1f}; piso {p.piso_gb:.0f}")
    return out


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(lambda: sys.exit(main()))
