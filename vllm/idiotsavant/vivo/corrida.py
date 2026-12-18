# SPDX-License-Identifier: Apache-2.0
"""Carpeta de la corrida: ``<VLLM_Q4_VIVO_DIR>/<AAAAMMDD-HHMMSS>/`` (seccion 4).

Una por arranque del engine con ``VLLM_Q4_VIVO=1``. El nombre lo fija el primer
proceso que lo pide (el de la API, desde ``plugins_arranque.cargar``, antes de lanzar
el motor) en ``VLLM_Q4_VIVO_CORRIDA``; el motor y los workers lo heredan, asi todos
escriben en la misma carpeta. La carpeta se crea al escribir lo primero.

Quien escribe que:

* rango 0 del worker: ``ficha.json`` y ``pasos/`` (``captura.py``);
* proceso de la API: ``pedidos.jsonl``, ``serie/AAAAMMDD-HH.jsonl`` y
  ``eventos.jsonl`` (``RegistroApi``).

Formatos:

* ``pedidos.jsonl``, una fila por pedido terminado: ``indice`` (el local de la
  corrida, el mismo que ``meta.npy:pedido``), ``hash`` (16 hexadecimales del hash
  del id externo), ``grupo``, ``agente`` (``session_agent``), ``entrada`` y ``fin``
  (segundos unix), ``motivo`` (stop, length, abort, error, ...), ``tokens_prompt``,
  ``tokens_salida``, ``reasoning_effort`` (o null). Solo los pedidos de
  ``/v1/chat/completions`` tienen indice; los demas van con ``indice`` -1.
* ``serie/AAAAMMDD-HH.jsonl`` (hora UTC), una fila por segundo: ``t`` (segundos unix)
  y ``valores``: {clave: valor} con todas las series de la seccion 3, clave
  ``nombre{etiqueta=valor,...}`` (``metricas.clave``), contadores acumulados.
* ``eventos.jsonl``: ``t``, ``origen``, ``tipo``, ``antes``, ``despues``, ``motivo``
  y lo que la orden devolvio (``resultado``).
"""

from __future__ import annotations

import json
import os
import pathlib
import threading
import time

from vllm.idiotsavant.vivo import opciones
from vllm.logger import init_logger

log = init_logger(__name__)


def _dueno_base() -> tuple[int, int] | None:
    """(uid, gid) de la carpeta base de las corridas si este proceso es root y no
    coincide con ella (el contenedor corre como root: lo que escribe queda del
    usuario del host, que lo puede borrar sin sudo). None si no hay que tocar nada."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return None
    try:
        st = opciones.carpeta_base().stat()
    except OSError:
        return None
    if (st.st_uid, st.st_gid) == (0, 0):
        return None
    return st.st_uid, st.st_gid


def ajustar_dueno(ruta: pathlib.Path) -> None:
    """Le pone a ``ruta`` el dueno y grupo de la carpeta base (seccion 9 del
    contrato). Sin efecto fuera de root; un error no rompe nada."""
    d = _dueno_base()
    if d is None:
        return
    try:
        os.chown(ruta, *d)
    except OSError as e:
        log.warning("[Q4 VIVO] dueno de %s: %s", ruta, e)


def crear_carpeta(ruta: pathlib.Path) -> pathlib.Path:
    """``mkdir -p`` con el dueno de la carpeta base en cada carpeta nueva."""
    falta = []
    p = ruta
    while not p.exists() and p != p.parent:
        falta.append(p)
        p = p.parent
    for p in reversed(falta):
        try:
            p.mkdir()
        except FileExistsError:
            continue
        ajustar_dueno(p)
    return ruta


def fijar_nombre() -> pathlib.Path:
    """El nombre de la carpeta de esta corrida (lo pone en el entorno si no estaba)."""
    ya = os.environ.get(opciones.VARIABLE_CORRIDA)
    if ya:
        return pathlib.Path(ya)
    c = opciones.carpeta_base() / time.strftime("%Y%m%d-%H%M%S")
    os.environ[opciones.VARIABLE_CORRIDA] = str(c)
    return c


def carpeta(crear: bool = True) -> pathlib.Path:
    c = fijar_nombre()
    if crear and not c.is_dir():
        crear_carpeta(c)
    return c


def _leer(p: pathlib.Path) -> str | None:
    try:
        return p.read_text().strip()
    except OSError:
        return None


def codigo(raiz: pathlib.Path | None = None) -> tuple[str, str]:
    """(commit corto, rama) del arbol de este ``vllm``, leyendo ``.git`` sin llamar a
    git (en el contenedor no hay git). ``("desconocido", "desconocida")`` si no se
    puede."""
    raiz = raiz or pathlib.Path(__file__).resolve().parents[3]
    git = raiz / ".git"
    if git.is_file():
        texto = _leer(git) or ""
        if not texto.startswith("gitdir:"):
            return "desconocido", "desconocida"
        git = (raiz / texto.split(":", 1)[1].strip()).resolve()
    comun = git
    if (git / "commondir").is_file():
        comun = (git / (_leer(git / "commondir") or ".")).resolve()
    head = _leer(git / "HEAD")
    if head is None:
        return "desconocido", "desconocida"
    if not head.startswith("ref:"):
        return head[:10], "(sin rama)"
    ref = head.split(":", 1)[1].strip()
    rama = ref.removeprefix("refs/heads/")
    for d in (git, comun):
        h = _leer(d / ref)
        if h:
            return h[:10], rama
    for linea in (_leer(comun / "packed-refs") or "").splitlines():
        partes = linea.split()
        if len(partes) == 2 and partes[1] == ref:
            return partes[0][:10], rama
    return "desconocido", rama


def _escribir_json(ruta: pathlib.Path, datos: dict) -> None:
    tmp = ruta.with_name(f".{ruta.name}.tmp")
    tmp.write_text(json.dumps(datos, indent=1, ensure_ascii=False, default=str))
    ajustar_dueno(tmp)
    tmp.replace(ruta)


def escribir_ficha(datos: dict) -> pathlib.Path:
    ruta = carpeta() / "ficha.json"
    _escribir_json(ruta, datos)
    return ruta


def leer_ficha() -> dict | None:
    ruta = carpeta(crear=False) / "ficha.json"
    if not ruta.is_file():
        return None
    return json.loads(ruta.read_text())


def opciones_q4() -> dict[str, str]:
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith("VLLM_Q4_")}


class RegistroApi:
    """Lo que escribe el proceso de la API: pedidos, serie y eventos."""

    # pedidos sin terminar que se guardan como maximo (un aborto que no llega a
    # las estadisticas no deja la tabla creciendo)
    MAX_ABIERTOS = 10_000

    def __init__(self) -> None:
        self._candado = threading.Lock()
        self._siguiente = 0
        self._abiertos: dict[str, dict] = {}
        self._serie: threading.Thread | None = None
        self._parar = threading.Event()
        # por ciento de control vigente (``/vivo/control`` lo cambia en caliente)
        self.por_ciento = opciones.por_ciento_control()

    # --- pedidos ---------------------------------------------------------------
    def entrada(self, req_id: str, agente: str | None,
                reasoning_effort: str | None) -> tuple[int, int]:
        """Un pedido nuevo de la API: su indice local y el por ciento de control
        vigente (van al worker en ``extra_args``)."""
        with self._candado:
            i = self._siguiente
            self._siguiente += 1
            if len(self._abiertos) >= self.MAX_ABIERTOS:
                self._abiertos.pop(next(iter(self._abiertos)))
            pc = self.por_ciento
            self._abiertos[req_id] = {
                "indice": i, "agente": agente, "reasoning_effort": reasoning_effort,
                "entrada": time.time(), "control": pc}
        return i, pc

    def fin(self, req_id: str, motivo: str, tokens_prompt: int,
            tokens_salida: int, duracion: float) -> None:
        with self._candado:
            a = self._abiertos.pop(req_id, None)
        ahora = time.time()
        pc = a["control"] if a else opciones.por_ciento_control()
        fila = {
            "indice": a["indice"] if a else -1,
            "hash": f"{opciones.hash_pedido(req_id):016x}",
            "grupo": opciones.GRUPOS[opciones.grupo(req_id, pc)],
            "control_por_ciento": pc,
            "agente": a["agente"] if a else None,
            "entrada": a["entrada"] if a else ahora - duracion,
            "fin": ahora,
            "motivo": motivo,
            "tokens_prompt": tokens_prompt,
            "tokens_salida": tokens_salida,
            "reasoning_effort": a["reasoning_effort"] if a else None,
        }
        self._agregar("pedidos.jsonl", fila)

    def terminados(self, finished_requests) -> None:
        """``IterationStats.finished_requests`` (``FinishedRequestStats``): el motivo
        de fin sale del planificador, no del worker."""
        for f in finished_requests:
            try:
                self.fin(f.request_id or "", str(f.finish_reason),
                         int(f.num_prompt_tokens), int(f.num_generation_tokens),
                         float(f.e2e_latency))
            except Exception as e:  # noqa: BLE001 - nunca tumba la API
                log.warning("[Q4 VIVO] pedidos.jsonl: %s: %s", type(e).__name__, e)

    # --- eventos ---------------------------------------------------------------
    def evento(self, origen: str, tipo: str, antes, despues, motivo: str = "",
               resultado=None) -> None:
        self._agregar("eventos.jsonl", {
            "t": time.time(), "origen": origen, "tipo": tipo, "antes": antes,
            "despues": despues, "motivo": motivo, "resultado": resultado})

    # --- serie -----------------------------------------------------------------
    def arrancar_serie(self, foto, cada: float = 1.0) -> None:
        if self._serie is not None:
            return

        def bucle() -> None:
            while not self._parar.wait(cada):
                try:
                    self.fila_serie(foto())
                except Exception as e:  # noqa: BLE001 - nunca tumba la API
                    log.warning("[Q4 VIVO] serie: %s: %s", type(e).__name__, e)

        self._serie = threading.Thread(target=bucle, name="q4-vivo-serie",
                                       daemon=True)
        self._serie.start()

    def fila_serie(self, valores: dict, t: float | None = None) -> None:
        t = time.time() if t is None else t
        nombre = time.strftime("%Y%m%d-%H", time.gmtime(t)) + ".jsonl"
        self._agregar(pathlib.Path("serie") / nombre, {"t": t, "valores": valores})

    def parar(self, esperar: float = 5.0) -> None:
        self._parar.set()
        if self._serie is not None:
            self._serie.join(esperar)

    def _agregar(self, relativa, fila: dict) -> None:
        ruta = carpeta() / relativa
        linea = json.dumps(fila, ensure_ascii=False, default=str) + "\n"
        with self._candado:
            crear_carpeta(ruta.parent)
            nuevo = not ruta.exists()
            with ruta.open("a") as f:
                f.write(linea)
            if nuevo:
                ajustar_dueno(ruta)


_registro: RegistroApi | None = None


def registro_api() -> RegistroApi:
    global _registro
    if _registro is None:
        _registro = RegistroApi()
    return _registro


def entrada_chat(request, req_id: str, sampling_params) -> None:
    """``/v1/chat/completions``: anota el pedido (agente de ``session_agent``,
    ``reasoning_effort``) y le pasa al worker su indice local en
    ``sampling_params.extra_args`` (no cambia el muestreo). Nunca rompe el pedido."""
    try:
        from vllm.idiotsavant import sesion

        agente = sesion.de_request(request).get("session_agent")
        i, pc = registro_api().entrada(req_id, agente,
                                       getattr(request, "reasoning_effort", None))
        extra = dict(sampling_params.extra_args or {})
        extra[opciones.CLAVE_PEDIDO] = i
        extra[opciones.CLAVE_CONTROL] = pc
        sampling_params.extra_args = extra
    except Exception as e:  # noqa: BLE001
        log.warning("[Q4 VIVO] entrada del pedido: %s: %s", type(e).__name__, e)
