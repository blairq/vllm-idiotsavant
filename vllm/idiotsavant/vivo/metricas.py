# SPDX-License-Identifier: Apache-2.0
"""Metricas del borrador vivo: worker -> planificador -> Prometheus.

El worker no publica: el rango 0 acumula en ``Acumulador`` y entrega un
``VivoStats`` en ``ModelRunnerOutput.vivo_stats``; el planificador lo pasa en
``SchedulerStats.vivo_stats`` (como ``cudagraph_stats``) y ``PrometheusStatLogger``
(proceso de la API) lo vuelca en ``PromVivo``. El ejecutor devuelve la salida de un
solo rango (``MultiprocExecutor.output_rank``, TP 0) y el worker solo llena
``vivo_stats`` en el rango 0: no se cuenta dos veces.

Nombres fijos (seccion 3 del contrato), prefijo ``vllm:q4_vivo_``. Los contadores
salen en ``/metrics`` con el sufijo ``_total`` de prometheus_client
(``vllm:q4_vivo_pasos_total``), como los demas contadores de vLLM.

``VivoStats`` va por msgspec entre procesos: solo enteros, listas y dict[str, int].
Este modulo no importa torch ni prometheus al cargarse (lo importan ``outputs.py`` y
``stats.py``).
"""

import threading
from dataclasses import dataclass, field

from vllm.idiotsavant.vivo.opciones import (
    GRUPOS,
    POSICIONES_MAX,
    RANURAS,
    TRAMOS,
)

# ``aceptados_pos`` va siempre con ``POSICIONES_MAX`` lugares por tramo y grupo (las
# del borrador primero, el resto en cero): ``VivoStats`` no depende de P. Las series
# de Prometheus son solo las P del servidor.
NT, NG, NP = len(TRAMOS), len(GRUPOS), POSICIONES_MAX
PREFIJO = "vllm:q4_vivo_"
TIPOS_ORDEN = ("temperatura", "ranura", "alfa", "captura", "externo")
MOTIVOS_DESCARTE = ("sin_verificacion", "cortado", "vencido", "cola", "disco",
                    "anillo", "error")
ESTADOS_VIGIA = ("ancla", "subiendo", "estable", "vuelta_atras", "detenido")


def _ceros(n: int) -> list[int]:
    return [0] * n


@dataclass
class VivoStats:
    """Deltas de un tramo de pasos (contadores) y el ultimo valor (gauges).

    Indices planos: ``pasos[t * NG + g]``, ``aceptados_pos[(t * NG + g) * NP + j]``,
    ``tokens[t]``.
    """

    pasos: list[int] = field(default_factory=lambda: _ceros(NT * NG))
    propuestos: list[int] = field(default_factory=lambda: _ceros(NT * NG))
    aceptados: list[int] = field(default_factory=lambda: _ceros(NT * NG))
    aceptados_pos: list[int] = field(default_factory=lambda: _ceros(NT * NG * NP))
    tokens: list[int] = field(default_factory=lambda: _ceros(NT))
    captura_filas: int = 0
    captura_bytes: int = 0
    captura_descartes: dict[str, int] = field(default_factory=dict)
    captura_cola: int = 0
    captura_nivel: int = 0

    def vacio(self) -> bool:
        return not (any(self.pasos) or any(self.tokens) or self.captura_filas
                    or self.captura_bytes or any(self.captura_descartes.values()))


class Acumulador:
    """Del lado del worker (rango 0): suma por paso y entrega los deltas."""

    def __init__(self) -> None:
        self._s = VivoStats()
        self._cola = -1
        self._nivel = -1

    def paso(self, tramo: int, grupo: int, n_prop: int, n_acept: int,
             n_emit: int) -> None:
        """Un pedido en un paso verificado: ``n_prop`` propuestas verificadas,
        ``n_acept`` aceptadas (las primeras), ``n_emit`` tokens emitidos."""
        s = self._s
        tg = tramo * NG + grupo
        if n_prop > 0:
            s.pasos[tg] += 1
            s.propuestos[tg] += n_prop
            s.aceptados[tg] += n_acept
            for j in range(min(n_acept, NP)):
                s.aceptados_pos[tg * NP + j] += 1
        s.tokens[tramo] += n_emit

    def captura(self, filas: int = 0, bytes_: int = 0,
                descartes: dict[str, int] | None = None) -> None:
        s = self._s
        s.captura_filas += filas
        s.captura_bytes += bytes_
        for k, v in (descartes or {}).items():
            s.captura_descartes[k] = s.captura_descartes.get(k, 0) + v

    def tomar(self, cola: int, nivel: int) -> VivoStats | None:
        """Los deltas desde la ultima vez (None si no hay nada nuevo)."""
        s = self._s
        s.captura_cola, s.captura_nivel = cola, nivel
        if s.vacio() and cola == self._cola and nivel == self._nivel:
            return None
        self._cola, self._nivel = cola, nivel
        self._s = VivoStats()
        return s


def clave(nombre: str, **etiquetas) -> str:
    """Clave de una serie en el espejo (``serie/`` y ``/vivo/estado``):
    ``pasos{tramo=pensamiento,grupo=vivo}``; sin etiquetas, el nombre solo."""
    if not etiquetas:
        return nombre
    return nombre + "{" + ",".join(f"{k}={v}" for k, v in etiquetas.items()) + "}"


class PromVivo:
    """Del lado de la API: las metricas de la seccion 3 y un espejo en un dict
    (``valores``) con lo mismo, para la serie por segundo y ``/vivo/estado``."""

    def __init__(self, gauge_cls, counter_cls, codigo: str, rama: str,
                 posiciones: int) -> None:
        if not 1 <= posiciones <= NP:
            raise ValueError(f"VLLM_Q4_VIVO: {posiciones} posiciones (1 a {NP})")
        self.posiciones = posiciones
        g = lambda n, doc, et=(): gauge_cls(  # noqa: E731
            name=PREFIJO + n, documentation=doc, labelnames=list(et),
            multiprocess_mode="mostrecent")
        c = lambda n, doc, et=(): counter_cls(  # noqa: E731
            name=PREFIJO + n, documentation=doc, labelnames=list(et))
        # el espejo lo lee el hilo de la serie: se toca bajo el candado
        self._candado = threading.Lock()
        self.valores: dict[str, float] = {}
        self.info = g("info", "Borrador vivo: commit y rama del codigo", ("codigo",
                                                                          "rama"))
        self.info.labels(codigo=codigo, rama=rama).set(1)
        self.valores[clave("info", codigo=codigo, rama=rama)] = 1
        tg = ("tramo", "grupo")
        self.pasos = c("pasos", "Pasos verificados con propuestas del borrador", tg)
        self.propuestos = c("propuestos", "Tokens propuestos y verificados", tg)
        self.aceptados = c("aceptados", "Tokens propuestos aceptados", tg)
        self.aceptados_pos = c("aceptados_pos", "Aceptados por posicion",
                               (*tg, "posicion"))
        self.tokens = c("tokens", "Tokens emitidos", ("tramo",))
        self.temperatura = g("temperatura", "tau por tramo y posicion",
                             ("tramo", "posicion"))
        self.alfa = g("alfa", "alfa del adaptador por tramo", ("tramo",))
        self.ranura_activa = g("ranura_activa", "Ranura del adaptador por tramo",
                               ("tramo",))
        self.ranura_version = g("ranura_version", "Version cargada por ranura",
                                ("ranura",))
        self.ordenes = c("ordenes", "Ordenes recibidas", ("tipo",))
        self.captura_filas = c("captura_filas", "Filas de captura escritas")
        self.captura_bytes = c("captura_bytes", "Bytes de captura escritos")
        self.captura_descartes = c("captura_descartes", "Pasos de captura descartados",
                                   ("motivo",))
        self.captura_cola = g("captura_cola", "Filas en la cola del escritor")
        self.entrenador_perdida = g("entrenador_perdida", "Perdida del entrenador",
                                    ("tramo",))
        self.entrenador_pasos = g("entrenador_pasos", "Pasos del entrenador",
                                  ("tramo",))
        self.vigia_estado = g("vigia_estado", "Estado del vigia (0 ancla, 1 subiendo,"
                              " 2 estable, 3 vuelta atras, 4 detenido)", ("tramo",))
        self.vigia_vueltas_atras = g("vigia_vueltas_atras", "Vueltas atras del vigia",
                                     ("tramo",))
        # Todas las series nacen (en 0, o en 1 la temperatura) para que el tablero
        # las vea antes del primer paso.
        for t in TRAMOS:
            for gr in GRUPOS:
                for m, n in ((self.pasos, "pasos"), (self.propuestos, "propuestos"),
                             (self.aceptados, "aceptados")):
                    self._inc(m, n, 0, tramo=t, grupo=gr)
                for j in range(posiciones):
                    self._inc(self.aceptados_pos, "aceptados_pos", 0, tramo=t,
                              grupo=gr, posicion=str(j))
            self._inc(self.tokens, "tokens", 0, tramo=t)
            for j in range(posiciones):
                self.fijar(self.temperatura, "temperatura", 1.0, tramo=t,
                           posicion=str(j))
            for m, n in ((self.alfa, "alfa"), (self.ranura_activa, "ranura_activa"),
                         (self.entrenador_perdida, "entrenador_perdida"),
                         (self.entrenador_pasos, "entrenador_pasos"),
                         (self.vigia_estado, "vigia_estado"),
                         (self.vigia_vueltas_atras, "vigia_vueltas_atras")):
                self.fijar(m, n, 0, tramo=t)
        for r in range(RANURAS):
            self.fijar(self.ranura_version, "ranura_version", 0, ranura=str(r))
        for tipo in TIPOS_ORDEN:
            self._inc(self.ordenes, "ordenes", 0, tipo=tipo)
        self._inc(self.captura_filas, "captura_filas", 0)
        self._inc(self.captura_bytes, "captura_bytes", 0)
        for m in MOTIVOS_DESCARTE:
            self._inc(self.captura_descartes, "captura_descartes", 0, motivo=m)
        self.fijar(self.captura_cola, "captura_cola", 0)

    def _inc(self, metrica, nombre: str, v: float, **et) -> None:
        (metrica.labels(**et) if et else metrica).inc(v)
        k = clave(nombre, **et)
        with self._candado:
            self.valores[k] = self.valores.get(k, 0) + v

    def fijar(self, metrica, nombre: str, v: float, **et) -> None:
        (metrica.labels(**et) if et else metrica).set(v)
        with self._candado:
            self.valores[clave(nombre, **et)] = v

    def foto(self) -> dict[str, float]:
        with self._candado:
            return dict(self.valores)

    def orden(self, tipo: str) -> None:
        self._inc(self.ordenes, "ordenes", 1, tipo=tipo)

    def observar(self, s: VivoStats) -> None:
        for t, tn in enumerate(TRAMOS):
            for g, gn in enumerate(GRUPOS):
                i = t * NG + g
                if s.pasos[i]:
                    self._inc(self.pasos, "pasos", s.pasos[i], tramo=tn, grupo=gn)
                if s.propuestos[i]:
                    self._inc(self.propuestos, "propuestos", s.propuestos[i],
                              tramo=tn, grupo=gn)
                if s.aceptados[i]:
                    self._inc(self.aceptados, "aceptados", s.aceptados[i], tramo=tn,
                              grupo=gn)
                for j in range(self.posiciones):
                    v = s.aceptados_pos[i * NP + j]
                    if v:
                        self._inc(self.aceptados_pos, "aceptados_pos", v, tramo=tn,
                                  grupo=gn, posicion=str(j))
            if s.tokens[t]:
                self._inc(self.tokens, "tokens", s.tokens[t], tramo=tn)
        if s.captura_filas:
            self._inc(self.captura_filas, "captura_filas", s.captura_filas)
        if s.captura_bytes:
            self._inc(self.captura_bytes, "captura_bytes", s.captura_bytes)
        for m, v in s.captura_descartes.items():
            if v:
                self._inc(self.captura_descartes, "captura_descartes", v, motivo=m)
        self.fijar(self.captura_cola, "captura_cola", s.captura_cola)
        with self._candado:
            self.valores["captura_nivel"] = s.captura_nivel


_prom: PromVivo | None = None


def instalar_prom(gauge_cls, counter_cls, posiciones: int) -> PromVivo:
    """Lo llama ``PrometheusStatLogger.__init__`` (solo con ``VLLM_Q4_VIVO=1``) con
    ``num_speculative_tokens``. Arranca tambien la serie por segundo de la corrida."""
    global _prom
    from vllm.idiotsavant.vivo import corrida

    codigo, rama = corrida.codigo()
    _prom = PromVivo(gauge_cls, counter_cls, codigo, rama, posiciones)
    corrida.registro_api().arrancar_serie(_prom.foto)
    return _prom


def prom() -> PromVivo | None:
    return _prom
