# SPDX-License-Identifier: Apache-2.0
"""Metricas Prometheus de la lista de tokens (memoria corta, DFlash2-plus etapa 1).

Nada en el camino de cada paso: el proceso de la API pide cada ``INTERVALO_S``
segundos (``arrancar``, una tarea de asyncio) la orden ``memoria_metricas`` por
``collective_rpc``; el worker la contesta en ``del_worker`` (desde
``Worker.vivo_orden``, entre dos pasos). Solo el rango principal (TP 0) llama a
``Memoria.resumen()`` y ``Memoria.foto()``; los demas rangos contestan
``{"rango": r}`` sin tocar la placa. La API usa solo la respuesta del rango 0: las
cuentas no se duplican con TP=2. Con varios procesos de API solo lee el 0.

``resumen()`` sincroniza la placa (copia las cuentas, por cada pedido con ranura sus
listas y, con el registro de pedidos ``lista.pedidos``, una copia por registro): una
lectura cada ``INTERVALO_S`` (10 s, nunca menos de
``INTERVALO_MIN_S``) y el raspado de ``/metrics`` lee lo ultimo guardado, sin
sincronizar nada.

Los contadores del resumen son acumulados desde el arranque; aca se pasan a
``Counter`` sumando la diferencia con la lectura anterior (si un valor baja, se
toma como reinicio y se suma el valor nuevo). Con la memoria apagada
(``VLLM_Q4_VIVO_MEMORIA_N`` = 0) solo sale ``memoria_tope`` en 0.

Tolerante a campos que falten o aparezcan en el resumen (``rechazada_empujada``,
cuentas nuevas o quitadas): las cuentas van con las etiquetas ``clase`` y
``cuenta`` tal como las nombra ``resumen()["cuentas"]``.

La misma lectura trae la capa correctora (``Corrector.capa_metricas``):
``vllm:q4_vivo_capa_version{rol}`` y ``vllm:q4_vivo_capa_aceptacion{rol}``, con
``rol`` actual (en servicio) o anterior, de las mismas cuentas que el bloque
``corrector`` de ``/vivo/estado``. Sin anterior o sin propuestas, la serie no sale.
``vllm:q4_vivo_capa_historia{version, dato}``: las ultimas versiones que entraron en
servicio (``Corrector.historia_servicio``); un dato ausente o no finito no sale y
la version que sale de la lista pierde sus series.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import threading

from vllm.idiotsavant.vivo.opciones import GRUPOS, TRAMOS
from vllm.logger import init_logger

log = init_logger(__name__)

PREFIJO = "vllm:q4_vivo_memoria_"
# la capa correctora va en la misma lectura (la capa pide la memoria)
PREFIJO_CAPA = "vllm:q4_vivo_capa_"
ROLES_CAPA = ("actual", "anterior")
AVANCE_VIGENCIA_S = 60.0
# ``vllm:q4_vivo_capa_historia{version, dato}``: los datos de cada version
DATOS_HISTORIA = ("orden", "contra", "prueba_nueva", "prueba_servida",
                  "prueba_inferior", "prueba_superior", "prueba_pedidos",
                  "prueba_posiciones", "cargada_s", "aceptadas", "propuestas")


class AvanceEntrenador:
    """``vllm:q4_vivo_capa_avance`` (gauge, 0 a 1): filas juntadas para el proximo
    ciclo del entrenador en vivo sobre las que lo disparan, tal como las informa el
    entrenador. Colector propio: sin informe en los ultimos ``AVANCE_VIGENCIA_S``
    no da muestra. Vive solo en el proceso de la API (no va a los rangos).

    Con mas de un entrenador informando a la vez (p. ej. ``cabeza`` y ``tabla``),
    cada uno lleva su ``origen`` y ``valor()`` devuelve el maximo vigente (el
    avance hacia el proximo ciclo que va a dispararse, sin oscilar)."""

    _name = PREFIJO_CAPA + "avance"   # ``unregister_vllm_metrics`` lo reconoce

    def __init__(self, reloj=None) -> None:
        import time

        self._reloj = reloj or time.monotonic
        self._candado = threading.Lock()
        self._por_origen: dict[str, tuple[float, float, int, int]] = {}

    def informar(self, nuevas: int, cada: int, origen: str = "unico") -> float:
        v = min(1.0, max(0.0, nuevas / cada))
        with self._candado:
            self._por_origen[str(origen)] = (self._reloj(), v, int(nuevas),
                                             int(cada))
        return v

    def valor(self) -> float | None:
        ahora = self._reloj()
        with self._candado:
            vigentes = [u[1] for u in self._por_origen.values()
                        if ahora - u[0] <= AVANCE_VIGENCIA_S]
        if not vigentes:
            return None
        return max(vigentes)

    def describe(self):
        from prometheus_client.core import GaugeMetricFamily

        return [GaugeMetricFamily(self._name, self._doc())]

    @staticmethod
    def _doc() -> str:
        return ("Avance del entrenador en vivo hacia su proximo ciclo (filas nuevas "
                "sobre las que lo disparan, 0 a 1); sin entrenador informando en "
                f"{AVANCE_VIGENCIA_S:.0f} s no sale")

    def collect(self):
        from prometheus_client.core import GaugeMetricFamily

        v = self.valor()
        if v is None:
            return []
        return [GaugeMetricFamily(self._name, self._doc(), value=v)]


class CapaCombinada:
    """Seguidor unificado para ``vllm:q4_vivo_capa_*`` cuando coexisten la capa
    int8 de la cabeza y la tabla R2. Cada cambio de ranura en cualquiera de las
    dos cierra el tramo de aceptacion anterior y abre el nuevo con su version y
    ``prueba``, evitando que una capa oculte o contamine las cuentas de la otra."""

    HISTORIA_SERVICIO = 8

    def __init__(self, cab, tab, mem=None) -> None:
        import time

        self.cab = cab
        self.tab = tab
        self.mem = mem
        self.actual = 0
        self.anterior: int | None = None
        self._acum: dict[int, object] = {}
        self.servicio: dict[int, float] = {0: time.time()}
        self._pruebas: dict[int, dict] = {}
        self._base = None
        cur = self._sumas()
        if cur is not None:
            import torch

            self._base = torch.zeros_like(cur)
        cab.al_cambiar = self.registrar
        tab.al_cambiar = self.registrar

    def _sumas(self):
        if self.mem is None:
            return None
        import torch

        from vllm.idiotsavant.vivo import opciones
        from vllm.idiotsavant.vivo.memoria import CUENTAS

        c = self.mem.cuentas[opciones.VIVO]
        r = c[..., :, CUENTAS.index("borrador")].sum(dim=(0, 1))
        if self._base is None:
            self._base = torch.zeros_like(r)
        return r

    def registrar(self, version: int, prueba: dict | None = None) -> None:
        import time

        ver = self.actual
        cur = self._sumas()
        if cur is not None and self._base is not None:
            d = cur - self._base
            self._acum[ver] = self._acum[ver] + d if ver in self._acum else d
        nueva = int(version)
        if nueva == 0:
            vc = int(self.cab.ranuras[self.cab.usar]["version"]) if hasattr(self.cab, "ranuras") else 0
            vt = int(self.tab.ranuras[self.tab.usar]["version"]) if hasattr(self.tab, "ranuras") else 0
            if vc or vt:
                nueva = max(vc, vt)
        if prueba:
            self._pruebas[nueva] = prueba
        if nueva != ver:
            self.anterior = ver
            self.servicio.pop(nueva, None)
            self.servicio[nueva] = time.time()
            while len(self.servicio) > self.HISTORIA_SERVICIO:
                self.servicio.pop(next(iter(self.servicio)))
        self.actual = nueva
        self._base = cur

    def _aceptacion_por_version(self) -> dict[str, dict]:
        ver = self.actual
        acum = dict(self._acum)
        cur = self._sumas()
        if cur is not None and self._base is not None:
            d = cur - self._base
            acum[ver] = acum[ver] + d if ver in acum else d
        out = {}
        for k, t in acum.items():
            a, r = (int(x) for x in t.tolist())
            out[str(k)] = {"aceptadas": a, "verificadas": a + r,
                           "aceptacion": a / (a + r) if a + r else None}
        return out

    def historia_servicio(self, acept: dict | None = None) -> list[dict]:
        if acept is None:
            acept = self._aceptacion_por_version()
        out = []
        for i, (v, t) in enumerate(reversed(list(self.servicio.items()))):
            p = self._pruebas.get(v) or {}
            a = acept.get(str(v)) or {}
            out.append({
                "version": int(v), "orden": i, "cargada_s": float(t),
                "contra": p.get("contra"), "prueba_nueva": p.get("nueva"),
                "prueba_servida": p.get("anterior"),
                "prueba_inferior": p.get("margen"),
                "prueba_superior": p.get("superior"),
                "prueba_pedidos": p.get("pedidos"),
                "prueba_posiciones": p.get("posiciones"),
                "aceptadas": a.get("aceptadas"), "propuestas": a.get("verificadas")})
        return out

    def capa_metricas(self, datos: dict | None = None) -> dict:
        acept = self._aceptacion_por_version()
        ver = self.actual

        def rol(v):
            return {"version": int(v),
                    "aceptacion": (acept.get(str(v)) or {}).get("aceptacion")}
        return {"actual": rol(ver),
                "anterior": None if self.anterior is None else rol(self.anterior),
                "datos": datos, "historia": self.historia_servicio(acept)}
TIPO_ORDEN = "memoria_metricas"
INTERVALO_S = 10.0
INTERVALO_MIN_S = 5.0
CLASES = ("aceptada", "rechazo")
FORMAS = ("plana", "decae", "lista")
LISTAS = ("compartida", "por_tramo")
# campos de ``resumen()["lista"]`` si el resumen no trae ``campos``
CAMPOS_LISTA = ("pedidos", "palabras", "llenas", "caidas", "sembradas")
CAMPOS_LISTA_TRAMO = ("palabras", "llenas", "caidas")
# ``palabras_pedido`` deja afuera los pedidos con menos que esto (``_pedido_largo``)
PEDIDO_MIN = 32


# --- del lado del worker ---------------------------------------------------------


def del_worker(worker) -> dict:
    """La orden ``memoria_metricas``: el resumen y la configuracion de la memoria,
    solo en el rango principal (los demas no sincronizan nada)."""
    from vllm.idiotsavant.vivo import control

    v = control.de(getattr(worker, "model_runner", worker))
    rango = getattr(v, "rango", None)
    if not getattr(v, "principal", rango == 0):
        return {"rango": rango}
    mem = getattr(v, "mem", None)
    corr = getattr(v, "corr", None)
    cab = getattr(v, "cabeza", None)
    tab = getattr(v, "tabla", None)
    if cab is not None and tab is not None:
        fuente = v.capa_combinada() if hasattr(v, "capa_combinada") else None
        if fuente is None:
            fuente = getattr(v, "_combinada", None)
            if fuente is None:
                fuente = CapaCombinada(cab, tab, mem)
                v._combinada = fuente
    else:
        fuente = cab or tab
    detalle = {}
    cap = getattr(corr, "cap", None)
    datos = (None if cap is None else
             dict(zip(TRAMOS, (int(x) for x in cap.datos_tramo))))
    if cab is not None:
        detalle["cabeza"] = cab.capa_metricas(datos)
    if tab is not None:
        detalle["tabla"] = tab.capa_metricas(datos)
    if fuente is not None:
        capa = fuente.capa_metricas(datos)
    else:
        capa = corr.capa_metricas() if corr is not None else None
    if mem is None:
        return {"rango": rango, "N": 0, "memoria": None, "config": None,
                "capa": capa, "capa_detalle": detalle}
    return {"rango": rango, "N": int(getattr(mem, "N", 0)), "config": mem.foto(),
            "memoria": mem.resumen(), "capa": capa, "capa_detalle": detalle}


def del_rango0(resultados) -> dict | None:
    """De las respuestas de los rangos, la del rango 0 (None si no hay)."""
    for r in resultados or ():
        if isinstance(r, dict) and r.get("rango") == 0:
            return r
    return None


# --- del lado de la API ----------------------------------------------------------


def _clase_cuenta(nombre: str) -> tuple[str, str]:
    for c in CLASES:
        if nombre.startswith(c + "_"):
            return c, nombre[len(c) + 1:]
    return "todas", nombre


def _pedido_largo(p: dict, palabras: float) -> bool:
    """Si un pedido de ``lista.pedidos`` entra en ``palabras_pedido``: los cortos
    (chequeos de salud del contenedor, 16 tokens) quedan afuera. Con un campo de
    tokens emitidos (``emitidos``) se usa ese; el resumen de hoy no lo trae, asi que
    se usa ``palabras + caidas`` (palabras distintas que pasaron por la lista, cota
    inferior de lo emitido)."""
    em = _num(p.get("emitidos"))
    if em is None:
        em = palabras + (_num(p.get("caidas")) or 0)
    return em >= PEDIDO_MIN


def _num(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


class PromMemoria:
    """Las metricas de la lista. ``actualizar`` con la respuesta del rango 0."""

    def __init__(self, gauge_cls, counter_cls, tope: int) -> None:
        g = lambda n, doc, et=(): gauge_cls(  # noqa: E731
            name=PREFIJO + n, documentation=doc, labelnames=list(et),
            multiprocess_mode="mostrecent")
        c = lambda n, doc, et=(): counter_cls(  # noqa: E731
            name=PREFIJO + n, documentation=doc, labelnames=list(et))
        self.tope_n = int(tope)
        self._candado = threading.Lock()
        # ultimo acumulado visto por serie (para pasar a Counter)
        self._previo: dict[tuple, float] = {}
        self.lecturas = 0
        self.tope = g("tope", "Tope de palabras por lista del arranque "
                      "(VLLM_Q4_VIVO_MEMORIA_N; 0 apagada)")
        self.tope.set(self.tope_n)
        if not self.tope_n:
            return
        t, gr, gt = ("tramo",), ("grupo",), ("grupo", "tramo")
        self.lectura_ok = g("lectura_ok", "1 si la ultima lectura del resumen "
                            "anduvo, 0 si fallo (engine ocupado o caido)")
        self.n = g("n", "Lugares en uso de la lista, por tramo de entrada", t)
        self.listas = g("listas", "Modo de listas por tramo de entrada "
                        "(0 compartida, 1 por_tramo)", t)
        self.cruce = g("cruce", "Factor de beta de las otras listas (por_tramo)", t)
        self.beta = g("beta", "Beta del empujon: el maximo sobre las posiciones", t)
        self.beta0 = g("beta_pos0", "Beta del empujon en la posicion 0", t)
        self.forma = g("forma", "Forma del peso (0 plana, 1 decae, 2 lista)", t)
        self.vida = g("vida", "Vida media del puntaje por palabra (tokens)", t)
        self.siembra = g("siembra", "Palabras del prompt que siembran la lista", t)
        self.abiertos = g("abiertos", "Pedidos con lista abierta (con ranura)", gr)
        self.palabras = g("palabras", "Palabras en las listas abiertas", gr)
        self.llenas = g("llenas", "Listas abiertas llenas", gr)
        self.palabras_tramo = g("palabras_tramo", "Palabras en las listas "
                                "abiertas, por tramo (listas por tramo)", gt)
        self.llenas_tramo = g("llenas_tramo", "Listas abiertas llenas, por tramo "
                              "(listas por tramo)", gt)
        self.pedidos = c("pedidos", "Pedidos con lista (cerrados y abiertos)", gr)
        self.caidas = c("caidas", "Palabras desalojadas de la lista", gr)
        self.caidas_tramo = c("caidas_tramo", "Palabras desalojadas, por tramo de "
                              "la emision que las desalojo", gt)
        self.sembradas = c("sembradas", "Palabras sembradas del prompt", gr)
        self.cerrados_pedidos = c("cerrados_pedidos", "Pedidos con lista cerrados",
                                  gr)
        self.cerrados_palabras = c("cerrados_palabras", "Palabras en la lista al "
                                   "cerrar el pedido (suma)", gr)
        self.cerrados_llenas = c("cerrados_llenas", "Pedidos cerrados con la lista "
                                 "llena", gr)
        self.palabras_pedido = g(
            "palabras_pedido", "Palabras en la lista por pedido, sobre los ultimos "
            "pedidos que guarda el resumen (lista.pedidos): pedidos, media, p50, p90 "
            "y max", ("grupo", "estadistica"))
        self.tokens = c("tokens", "Tokens emitidos en posiciones con borrador, por "
                        "clase (aceptada, rechazo) y cuenta (emitidas, en_ventana, "
                        "en_16, con_beta, por_beta, ...)",
                        ("grupo", "tramo", "clase", "cuenta"))
        self.lectura_ok.set(0)
        self.capa_version = gauge_cls(
            name=PREFIJO_CAPA + "version", documentation="Version de la capa "
            "correctora: la en servicio (actual) y la anterior; 0 = capa en cero",
            labelnames=["rol"], multiprocess_mode="mostrecent")
        self.capa_aceptacion = gauge_cls(
            name=PREFIJO_CAPA + "aceptacion", documentation="Aceptadas sobre "
            "propuestas (0 a 1) de la version de la capa mientras estuvo en "
            "servicio: la actual y la anterior", labelnames=["rol"],
            multiprocess_mode="mostrecent")
        self._capa_series: set[tuple[str, str]] = set()
        self.capa_datos = gauge_cls(
            name=PREFIJO_CAPA + "datos", documentation="Filas de la captura liviana "
            "guardadas desde el arranque (grupo vivo, con borrador y algo "
            "verificado: las que el entrenador puede usar), por tramo",
            labelnames=["tramo"], multiprocess_mode="mostrecent")
        self.capa_historia = gauge_cls(
            name=PREFIJO_CAPA + "historia", documentation="Ultimas versiones de la "
            "capa que entraron en servicio: orden (0 = en servicio), contra (version "
            "con la que se comparo), prueba_* (aceptacion esperada nueva y servida, "
            "IC95 de la diferencia, pedidos y posiciones apartados), cargada_s "
            "(unix de la ultima entrada), aceptadas y propuestas en servicio",
            labelnames=["version", "dato"], multiprocess_mode="mostrecent")
        self._historia_series: set[tuple[str, str]] = set()
        # detalle separado por capa (cabeza int8 vs tabla R2) cuando coexisten o
        # corren por separado, para tablas lado a lado en el dashboard
        self.capa_detalle_version = gauge_cls(
            name=PREFIJO_CAPA + "detalle_version", documentation="Version por capa "
            "(cabeza, tabla) y rol (actual, anterior)",
            labelnames=["capa", "rol"], multiprocess_mode="mostrecent")
        self.capa_detalle_aceptacion = gauge_cls(
            name=PREFIJO_CAPA + "detalle_aceptacion", documentation="Aceptacion por "
            "capa (cabeza, tabla) y rol (actual, anterior)",
            labelnames=["capa", "rol"], multiprocess_mode="mostrecent")
        self._detalle_series: set[tuple[str, str, str]] = set()
        self.capa_detalle_historia = gauge_cls(
            name=PREFIJO_CAPA + "detalle_historia", documentation="Historia de "
            "versiones por capa (cabeza, tabla)",
            labelnames=["capa", "version", "dato"], multiprocess_mode="mostrecent")
        self._detalle_hist_series: set[tuple[str, str, str]] = set()
        # avance hacia el proximo ciclo del entrenador en vivo: lo informa el
        # entrenador (``POST /vivo/corrector {"entrenador": ...}``) y queda en la API;
        # sin informe en ``AVANCE_VIGENCIA_S``, la serie no sale (gauge sin
        # etiquetas: va por un colector propio, que puede no dar muestra)
        self.avance = AvanceEntrenador()
        registro = getattr(gauge_cls, "keywords", {}).get("registry")
        if registro is None:
            from prometheus_client import REGISTRY as registro
        registro.register(self.avance)

    # --- ayudas ---
    def _acum(self, metrica, nombre: str, valor, **et) -> None:
        """Counter desde un acumulado: suma la diferencia con el anterior."""
        v = _num(valor)
        if v is None:
            return
        k = (nombre, *sorted(et.items()))
        previo = self._previo.get(k)
        d = v if previo is None or v < previo else v - previo
        self._previo[k] = v
        (metrica.labels(**et) if et else metrica).inc(d)

    @staticmethod
    def _fijar(metrica, valor, **et) -> None:
        v = _num(valor)
        if v is not None:
            (metrica.labels(**et) if et else metrica).set(v)

    def fallo(self) -> None:
        if self.tope_n:
            self.lectura_ok.set(0)

    # --- lectura ---
    def actualizar(self, r: dict | None) -> None:
        """Con la respuesta del rango 0 de ``del_worker`` (None: no hubo)."""
        if not self.tope_n:
            return
        if not isinstance(r, dict) or not isinstance(r.get("memoria"), dict):
            self.lectura_ok.set(0)
            return
        with self._candado:
            self._config(r.get("config") or {})
            self._resumen(r["memoria"])
            self._capa(r.get("capa"))
            self._capa_detalle(r.get("capa_detalle"))
            self.lecturas += 1
        self.lectura_ok.set(1)

    def _capa(self, c) -> None:
        """``vllm:q4_vivo_capa_*`` desde ``Corrector.capa_metricas`` (sin capa,
        None: no sale ninguna serie). Una serie sin dato (sin anterior, version sin
        propuestas) se quita."""
        quedan = set()
        datos = c.get("datos") if isinstance(c, dict) else None
        if isinstance(datos, dict):
            for tn in TRAMOS:
                self._fijar(self.capa_datos, datos.get(tn), tramo=tn)
        for rol in ROLES_CAPA:
            x = c.get(rol) if isinstance(c, dict) else None
            if not isinstance(x, dict):
                continue
            for nombre, m in (("version", self.capa_version),
                              ("aceptacion", self.capa_aceptacion)):
                v = _num(x.get(nombre))
                if v is not None:
                    m.labels(rol=rol).set(v)
                    quedan.add((nombre, rol))
        for nombre, rol in self._capa_series - quedan:
            m = self.capa_version if nombre == "version" else self.capa_aceptacion
            with contextlib.suppress(KeyError):
                m.remove(rol)
        self._capa_series = quedan
        hist = c.get("historia") if isinstance(c, dict) else None
        series = set()
        for x in hist if isinstance(hist, list) else ():
            if not isinstance(x, dict) or _num(x.get("version")) is None:
                continue
            ver = str(int(x["version"]))
            for dato in DATOS_HISTORIA:
                v = _num(x.get(dato))
                if v is not None and math.isfinite(v):
                    self.capa_historia.labels(version=ver, dato=dato).set(v)
                    series.add((ver, dato))
        for ver, dato in self._historia_series - series:
            with contextlib.suppress(KeyError):
                self.capa_historia.remove(ver, dato)
        self._historia_series = series

    def _capa_detalle(self, det) -> None:
        """``vllm:q4_vivo_capa_detalle_*`` por capa (``cabeza``, ``tabla``)."""
        quedan: set[tuple[str, str, str]] = set()
        h_series: set[tuple[str, str, str]] = set()
        if isinstance(det, dict):
            for nombre_capa, c in det.items():
                if not isinstance(c, dict):
                    continue
                nc = str(nombre_capa)
                for rol in ROLES_CAPA:
                    x = c.get(rol)
                    if not isinstance(x, dict):
                        continue
                    for nombre, m in (("version", self.capa_detalle_version),
                                      ("aceptacion", self.capa_detalle_aceptacion)):
                        v = _num(x.get(nombre))
                        if v is not None:
                            m.labels(capa=nc, rol=rol).set(v)
                            quedan.add((nombre, nc, rol))
                hist = c.get("historia")
                for x in hist if isinstance(hist, list) else ():
                    if not isinstance(x, dict) or _num(x.get("version")) is None:
                        continue
                    ver = str(int(x["version"]))
                    for dato in DATOS_HISTORIA:
                        v = _num(x.get(dato))
                        if v is not None and math.isfinite(v):
                            self.capa_detalle_historia.labels(
                                capa=nc, version=ver, dato=dato).set(v)
                            h_series.add((nc, ver, dato))
        for nombre, nc, rol in self._detalle_series - quedan:
            m = (self.capa_detalle_version if nombre == "version"
                 else self.capa_detalle_aceptacion)
            with contextlib.suppress(KeyError):
                m.remove(nc, rol)
        self._detalle_series = quedan
        for nc, ver, dato in self._detalle_hist_series - h_series:
            with contextlib.suppress(KeyError):
                self.capa_detalle_historia.remove(nc, ver, dato)
        self._detalle_hist_series = h_series

    def _config(self, f: dict) -> None:
        def por_tramo(clave):
            v = f.get(clave)
            return v if isinstance(v, list) else []

        for i, tn in enumerate(TRAMOS):
            def de(clave, i=i):
                v = por_tramo(clave)
                return v[i] if i < len(v) else None

            self._fijar(self.n, de("n_tramo"), tramo=tn)
            lt = de("listas_tramo")
            if lt in LISTAS:
                self.listas.labels(tramo=tn).set(LISTAS.index(lt))
            self._fijar(self.cruce, de("cruce_tramo"), tramo=tn)
            b = de("beta_tramo")
            if isinstance(b, list) and b:
                vals = [x for x in (_num(y) for y in b) if x is not None]
                if vals:
                    self.beta.labels(tramo=tn).set(max(vals))
                    self.beta0.labels(tramo=tn).set(vals[0])
            fo = de("forma_tramo")
            if fo in FORMAS:
                self.forma.labels(tramo=tn).set(FORMAS.index(fo))
            self._fijar(self.vida, de("vida_tramo"), tramo=tn)
            self._fijar(self.siembra, de("siembra_tramo"), tramo=tn)

    def _por_pedido(self, pedidos) -> None:
        """Distribucion de palabras por pedido de ``lista.pedidos`` (``{id: {grupo,
        palabras, ...}}``), sin etiquetar por pedido."""
        if not isinstance(pedidos, dict):
            return
        por_grupo: dict[str, list[float]] = {gn: [] for gn in GRUPOS}
        excluidos = dict.fromkeys(GRUPOS, 0)
        for p in pedidos.values():
            if not isinstance(p, dict):
                continue
            gn, v = p.get("grupo"), _num(p.get("palabras"))
            if isinstance(gn, int) and 0 <= gn < len(GRUPOS):
                gn = GRUPOS[gn]
            if gn not in por_grupo or v is None:
                continue
            if not _pedido_largo(p, v):
                excluidos[gn] += 1
                continue
            por_grupo[gn].append(v)
        for gn, vals in por_grupo.items():
            vals.sort()
            n = len(vals)

            def q(f, vals=vals, n=n):
                return vals[min(n - 1, int(f * n))]

            est = {"pedidos": n, "excluidos": excluidos[gn]}
            if n:
                est.update(media=sum(vals) / n, p50=q(0.5), p90=q(0.9), max=vals[-1])
            else:
                est.update(media=0, p50=0, p90=0, max=0)
            for k, v in est.items():
                self.palabras_pedido.labels(grupo=gn, estadistica=k).set(v)

    def _resumen(self, m: dict) -> None:
        nombres = m.get("cuentas")
        if isinstance(nombres, list):
            for gn in GRUPOS:
                for tn in TRAMOS:
                    tot = (m.get(f"{gn}/{tn}") or {}).get("total")
                    if not isinstance(tot, list):
                        continue
                    for nombre, v in zip(nombres, tot):
                        clase, cuenta = _clase_cuenta(str(nombre))
                        self._acum(self.tokens, "tokens", v, grupo=gn, tramo=tn,
                                   clase=clase, cuenta=cuenta)
        lista = m.get("lista")
        if not isinstance(lista, dict):
            return
        self._por_pedido(lista.get("pedidos"))
        campos = lista.get("campos") or list(CAMPOS_LISTA)
        campos_t = lista.get("campos_tramo") or list(CAMPOS_LISTA_TRAMO)
        for gn in GRUPOS:
            lg = lista.get(gn)
            if not isinstance(lg, dict):
                continue
            ab = dict(zip(campos, lg.get("abiertos") or ()))
            ce = dict(zip(campos, lg.get("cerrados") or ()))
            self._fijar(self.abiertos, ab.get("pedidos"), grupo=gn)
            self._fijar(self.palabras, ab.get("palabras"), grupo=gn)
            self._fijar(self.llenas, ab.get("llenas"), grupo=gn)

            def suma(k, ab=ab, ce=ce):
                a, c = _num(ab.get(k)), _num(ce.get(k))
                return None if a is None and c is None else (a or 0) + (c or 0)

            self._acum(self.pedidos, "pedidos", suma("pedidos"), grupo=gn)
            self._acum(self.caidas, "caidas", suma("caidas"), grupo=gn)
            self._acum(self.sembradas, "sembradas", suma("sembradas"), grupo=gn)
            self._acum(self.cerrados_pedidos, "cerrados_pedidos", ce.get("pedidos"),
                       grupo=gn)
            self._acum(self.cerrados_palabras, "cerrados_palabras",
                       ce.get("palabras"), grupo=gn)
            self._acum(self.cerrados_llenas, "cerrados_llenas", ce.get("llenas"),
                       grupo=gn)
            pt = lg.get("por_tramo")
            if not isinstance(pt, dict):
                continue
            for tn in TRAMOS:
                x = pt.get(tn)
                if not isinstance(x, dict):
                    continue
                abt = dict(zip(campos_t, x.get("abiertos") or ()))
                cet = dict(zip(campos_t, x.get("cerrados") or ()))
                self._fijar(self.palabras_tramo, abt.get("palabras"), grupo=gn,
                            tramo=tn)
                self._fijar(self.llenas_tramo, abt.get("llenas"), grupo=gn, tramo=tn)
                a, c = _num(abt.get("caidas")), _num(cet.get("caidas"))
                if a is not None or c is not None:
                    self._acum(self.caidas_tramo, "caidas_tramo", (a or 0) + (c or 0),
                               grupo=gn, tramo=tn)


_prom: PromMemoria | None = None
_tarea: asyncio.Task | None = None


def instalar(gauge_cls, counter_cls) -> PromMemoria:
    """Desde ``metricas.instalar_prom`` (proceso de la API)."""
    global _prom
    from vllm.idiotsavant.vivo import opciones

    try:
        tope = opciones.memoria()
    except ValueError:
        tope = 0
    _prom = PromMemoria(gauge_cls, counter_cls, tope)
    return _prom


def prom() -> PromMemoria | None:
    return _prom


def _rango_api(engine_client) -> int:
    pc = getattr(getattr(engine_client, "vllm_config", None), "parallel_config",
                 None)
    return int(getattr(pc, "_api_process_rank", 0) or 0)


async def leer_una_vez(engine_client, p: PromMemoria) -> None:
    try:
        res = await engine_client.collective_rpc(
            "vivo_orden", timeout=60.0, args=({"tipo": TIPO_ORDEN},))
    except Exception as e:  # noqa: BLE001 - la API no se cae por una lectura
        p.fallo()
        log.debug("[Q4 VIVO] memoria: lectura fallida: %s: %s", type(e).__name__, e)
        return
    p.actualizar(del_rango0(res))


async def _bucle(engine_client, p: PromMemoria, intervalo: float) -> None:
    errores = 0
    while True:
        await asyncio.sleep(intervalo)
        try:
            await leer_una_vez(engine_client, p)
            errores = 0
        except Exception as e:  # noqa: BLE001
            errores += 1
            if errores == 1:
                log.warning("[Q4 VIVO] memoria: metricas: %s: %s", type(e).__name__,
                            e)


def arrancar(engine_client, intervalo: float = INTERVALO_S) -> asyncio.Task | None:
    """Desde ``build_and_serve`` (con el bucle de asyncio andando). No hace nada
    con la memoria apagada, sin metricas de Prometheus o fuera de la API 0."""
    global _tarea
    p = _prom
    if p is None or not p.tope_n or _tarea is not None:
        return None
    if _rango_api(engine_client) != 0:
        return None
    intervalo = max(float(intervalo), INTERVALO_MIN_S)
    _tarea = asyncio.get_running_loop().create_task(
        _bucle(engine_client, p, intervalo))
    log.info("[Q4 VIVO] memoria: metricas cada %.0f s (rango 0)", intervalo)
    return _tarea


def validar_entrenador(cuerpo: dict) -> tuple[int, int, str]:
    """``POST /vivo/corrector`` ``{"entrenador": {"nuevas": n, "cada": c,
    "origen"?: nombre}}`` (el informe del entrenador en vivo): enteros, 0 <= n y
    1 <= c <= 10**9; ``origen`` opcional para distinguir entrenadores simultaneos."""
    if set(cuerpo) != {"entrenador"} or not isinstance(cuerpo["entrenador"], dict):
        raise ValueError('va {"entrenador": {"nuevas": n, "cada": c}} y nada mas')
    e = cuerpo["entrenador"]
    if not {"nuevas", "cada"} <= set(e) or not set(e) <= {"nuevas", "cada", "origen"}:
        raise ValueError("entrenador: van nuevas y cada (y opcionalmente origen)")
    n, c = e["nuevas"], e["cada"]
    for k, v, lo in (("nuevas", n, 0), ("cada", c, 1)):
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= 10 ** 9:
            raise ValueError(f"entrenador.{k} {v!r}: entero de {lo} a 10**9")
    origen = e.get("origen", "unico")
    if not isinstance(origen, str) or not 1 <= len(origen) <= 32:
        raise ValueError(f"entrenador.origen {origen!r}: texto de 1 a 32 caracteres")
    return n, c, origen


def informar_entrenador(cuerpo: dict) -> dict:
    """El informe del entrenador, solo en la API (no va a los rangos). Sin
    metricas de la memoria (memoria apagada o sin Prometheus) se acepta y no
    publica nada."""
    n, c, origen = validar_entrenador(cuerpo)
    p = _prom
    info = {"nuevas": n, "cada": c}
    if origen != "unico":
        info["origen"] = origen
    if p is None or not p.tope_n:
        return {"tipo": "corrector", "entrenador": info, "avance": None}
    return {"tipo": "corrector", "entrenador": info,
            "avance": p.avance.informar(n, c, origen)}
