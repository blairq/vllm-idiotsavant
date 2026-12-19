# SPDX-License-Identifier: Apache-2.0
"""Estado del borrador vivo en el worker: tramo, grupo, captura (A1) y los
actuadores (A2): temperatura por tramo y posicion, capa dinamica en ranuras y las
ordenes que los cambian.

Tensores por pedido (``[max_num_reqs + 1]``, indexados por la ranura del pedido,
``req_state``; la ultima ranura es de descarte para las filas sin pedido y va como
grupo de control). Viven en la placa en los dos rangos, son buffers de direccion fija
y se escriben fuera de los grafos, entre pasos:

* ``tramo_req`` int32: tramo del pedido (``tramo.py``), actualizado despues de cada
  verificacion con los tokens aceptados.
* ``grupo_req`` int32: 0 vivo, 1 control (``VLLM_Q4_VIVO_CONTROL`` por ciento, por
  el hash del id externo). Fijo desde que entra el pedido.
* ``ranura_req`` int32, ``alfa_req`` float32, ``tau_req`` ``[.., P]`` float32: los
  arma ``armar`` en cada paso, antes del borrador, desde las tablas por fila
  ``grupo * NT + tramo`` (las del grupo de control, siempre neutras: ranura 0, alfa
  0, tau 1). La captura los lee de aca despues de la propuesta, asi que ``meta.npy``
  registra lo que de verdad se aplico en ese paso.

Tablas (``temperatura.py`` y ``adaptador.py``): se cambian solo por ordenes
(``Worker.vivo_orden``, ``collective_rpc`` a los dos rangos), entre dos pasos, con
copias en la corriente del paso (quedan detras de lo ya encolado y antes de lo que
sigue). Cada orden que cambia algo devuelve ``antes``, ``despues`` y la suma de
verificacion de las tablas de su rango; la API compara las de los dos rangos y, si
no coinciden, manda ``deshacer`` a los dos.

Las cuentas de ``pasos``/``propuestos``/``aceptados`` NO salen de aca: las hace el
planificador en el mismo lugar donde cuenta ``vllm:spec_decode_*``
(``metricas.CuentaPlanificador``). El worker entrega la captura (filas, bytes,
descartes, cola).

Enganches (todos detras de ``ACTIVO``, una constante leida al importar; apagado no
se llama nada):

* ``ModelRunner.add_requests`` -> ``agregar``; ``finish_requests`` -> ``quitar``.
* ``ModelRunner.sample`` despues de ``compute_logits`` -> ``logits`` (16 mayores,
  solo rango 0 y con captura).
* ``ModelRunner.sample_tokens`` despues de ``sample`` -> ``verificado`` (union y
  tramo); antes de ``propose`` -> ``armar``; despues de ``propose`` -> ``propuesto``.
* ``ModelRunnerOutput.vivo_stats`` <- ``estadisticas()`` (rango 0).
* ``Worker.vivo_orden`` -> ``orden``.
* ``DFlash2Speculator`` -> ``preparar_borrador``, ``copiar_estado``, ``adaptar`` y
  ``copiar_puntajes`` (dentro del grafo); ``borrador_muestreo_q4`` lee ``tau_req``.
"""

from __future__ import annotations

import atexit
import threading
import time
from collections import deque

import numpy as np
import torch

from vllm.idiotsavant.vivo import (
    adaptador,
    alternar,
    calibracion,
    captura,
    corrida,
    memoria,
    opciones,
    temperatura,
    tramo,
)
from vllm.idiotsavant.vivo.metricas import MOTIVOS_DESCARTE, Acumulador, VivoStats
from vllm.logger import init_logger

log = init_logger(__name__)

ACTIVO = opciones.activo()

K = opciones.CANDIDATOS
NT = len(opciones.TRAMOS)
# Columnas de ``muestreo_np``.
MUESTREO = ("temp", "top_k", "top_p", "min_p", "rep", "frec", "pres")
# Ranuras de cada anillo de copias.
RANURAS_COPIA = 16
RANURAS_FC = 4
FC_FILAS_MAX = 8192
# Filas unidas que se retienen por pedido hasta saber si el planificador conto su
# salida (el planificador tira a lo sumo las 2 ultimas: ``_retener``).
RETENER = 3
# Cuentas de cada captura (``ficha.json`` ``capturas[i]["cuentas"]`` y
# ``/vivo/estado``): pasos y aceptados contados por el planificador con la captura
# prendida; filas puestas al escritor, perdidas al parar, verificaciones sin
# propuesta, y las de pedidos con la cuenta corrida (anillo).
CUENTAS_CAPTURA = ("pasos", "aceptados", "filas", "acept_filas", "retenida",
                   "sin_propuesta", "acept_sin_propuesta", "desalineadas",
                   "pendientes")
# Ordenes que cambian las tablas (con suma de verificacion y deshacer).
ORDENES_TABLAS = ("temperatura", "minp", "alfa", "ranura", "neutro", "memoria")


class Rechazo(ValueError):
    """Una orden que no se aplica por el estado (ranura en uso, vacia, ...): el
    rango no cambia nada y la API contesta 400."""


# --- dentro del borrador (DFlash2Speculator) -------------------------------------


def preparar_borrador(spec) -> None:
    """Buffers de direccion fija para sacar del grafo el estado final y los
    puntajes, y las tablas de la capa dinamica. Los crea
    ``DFlash2Speculator.__init__`` (antes de grabar grafos)."""
    n, p, k = spec.max_num_reqs, spec.num_speculative_steps, spec.selector_top_k
    if not 1 <= p <= opciones.POSICIONES_MAX or k != K:
        raise RuntimeError(
            f"VLLM_Q4_VIVO: la captura admite de 1 a {opciones.POSICIONES_MAX} "
            f"posiciones y {K} candidatos; el borrador tiene {p} y {k}")
    dev = spec.device
    dt_h = getattr(spec, "dtype", None) or getattr(
        getattr(spec, "model_config", None), "dtype", torch.bfloat16)
    if dt_h not in (torch.bfloat16, torch.float16):
        dt_h = torch.bfloat16
    spec._q4_vivo = {
        "h5": torch.zeros(n, p, spec.hidden_size, dtype=dt_h, device=dev),
        "cand": torch.zeros(n, p, K, dtype=torch.int32, device=dev),
        "unario": torch.zeros(n, p, K, dtype=torch.float16, device=dev),
        "pares": torch.zeros(n, p, K, K, dtype=torch.float16, device=dev),
    }
    adaptador.preparar(spec)
    if opciones.memoria():
        memoria.instalar(spec)


def copiar_estado(spec, h: torch.Tensor, num_reqs: int) -> None:
    """``h`` ``[num_reqs, P, H]``: el estado final ANTES del adaptador."""
    if opciones.nivel_captura() == 0 and (opciones.corrector() or {}).get("estado", 0) == 0:
        return
    spec._q4_vivo["h5"][:num_reqs].copy_(h)


def adaptar(spec, h: torch.Tensor, num_reqs: int) -> torch.Tensor:
    """La capa dinamica sobre ``h`` ``[num_reqs, P, H]`` (dentro del grafo): el
    pedido de cada fila sale de ``sample_idx_mapping[fila * P]``."""
    v = _vivo
    if v is None:
        raise RuntimeError("VLLM_Q4_VIVO: el borrador corre antes de que exista el "
                           "estado del borrador vivo")
    # Si corre cabeza_i8 o tabla_r2 sin adaptador LoRA explicito, evitar los dos
    # bmm fp32 inutiles (~16 MB de temporales en 27B) dentro del grafo CUDA.
    import os
    if ((opciones.cabeza() or opciones.tabla())
            and not os.environ.get("VLLM_Q4_VIVO_ADAPTADOR")):
        return h
    p = h.shape[1]
    pedido = spec.sample_idx_mapping[:num_reqs * p].view(num_reqs, p)[:, 0]
    b = spec._q4_vivo
    return adaptador.aplicar(h, pedido, v.alfa_req, v.ranura_req, b["A"], b["B"],
                             v.max_num_reqs)


def copiar_puntajes(spec, cand: torch.Tensor, unario: torch.Tensor,
                    pares: torch.Tensor, num_reqs: int) -> None:
    """Candidatos, puntajes unarios y por pares (los que lee el recorrido)."""
    b = spec._q4_vivo
    p = b["cand"].shape[1]
    b["cand"][:num_reqs].copy_(cand.reshape(num_reqs, p, K))
    b["unario"][:num_reqs].copy_(unario.reshape(num_reqs, p, K))
    b["pares"][:num_reqs].copy_(pares.reshape(num_reqs, p, K, K))


def penalizaciones(pen, idx: torch.Tensor, cand: torch.Tensor):
    """Lo que leen las penalizaciones de ``_walk_q4_kernel`` para cada candidato
    (``borrador_muestreo_q4.py``, bloque ``PENALTIES``), sacado de la misma memoria
    despues de la propuesta (nada la cambia entre el recorrido y aca):

    * ``pen_prompt`` ``[n, P, K]`` uint8: el bit ``prompt_bin_mask[pedido, id // 32]
      >> (id % 32) & 1`` (``in_prompt``);
    * ``pen_cuenta`` ``[n, P, K]`` int16: ``output_bin_counts[pedido, id]``, ANTES de
      sumarle los tokens que el recorrido ya propuso en posiciones anteriores del
      bloque (eso lo rehace el reproductor con ``borr``); tope 32767.

    El kernel solo los usa si el pedido tiene alguna penalizacion (``use_pen``:
    repeticion != 1, frecuencia o presencia != 0, que van en ``meta``). Sin
    ``PenaltiesState`` (no deberia pasar en el runner V2): 255 y -1."""
    n, p, k = cand.shape
    if pen is None or idx.numel() == 0:
        return (torch.full((n, p, k), 255, dtype=torch.uint8, device=cand.device),
                torch.full((n, p, k), -1, dtype=torch.int16, device=cand.device))
    mask, cuentas = pen.prompt_bin_mask, pen.output_bin_counts
    # las filas sin pedido (-1) leen la fila 0 (sus filas de la captura no se usan)
    r = torch.where(idx >= 0, idx, 0).to(torch.int64)[:, None, None]
    ids = cand.to(torch.int64)
    palabra = mask[r, ids // 32]
    bit = torch.bitwise_and(torch.bitwise_right_shift(palabra, (ids % 32)
                                                      .to(palabra.dtype)), 1)
    return (bit.to(torch.uint8),
            cuentas[r, ids].clamp(max=32767).to(torch.int16))


# --- estado del worker -------------------------------------------------------------


def _rango() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank()
    except Exception:  # noqa: BLE001 - sin grupos (pruebas de CPU): un solo rango
        return 0


def posiciones(speculator=None, vllm_config=None) -> int:
    """P del servidor: los pasos del borrador o, sin el, ``num_speculative_tokens``."""
    p = getattr(speculator, "num_speculative_steps", None)
    if p is None:
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        p = getattr(spec_cfg, "num_speculative_tokens", None)
    if p is None or not 1 <= int(p) <= opciones.POSICIONES_MAX:
        raise RuntimeError(f"VLLM_Q4_VIVO: posiciones del borrador {p} (van de 1 a "
                           f"{opciones.POSICIONES_MAX}; hace falta DFlash2)")
    return int(p)


def _memoria_instalada() -> bool:
    """La cabeza del borrador pasa por ``memoria.top_k``."""
    return memoria.instalada()


def _tau_instalada() -> bool:
    """El recorrido del borrador con tau (``borrador_muestreo_q4``,
    ``_walk_q4_tau_kernel``)."""
    from vllm.idiotsavant import borrador_muestreo_q4

    return borrador_muestreo_q4.tau_installed()


def _minp_instalado() -> bool:
    """El multiplicador de min_p actua: recorrido con tau y filtros compilados."""
    from vllm.idiotsavant import borrador_muestreo_q4

    return borrador_muestreo_q4.minp_installed()


class Vivo:
    def __init__(self, max_num_reqs: int, device: torch.device, rango: int,
                 speculator=None, vllm_config=None) -> None:
        n = max_num_reqs + 1
        self.P = P = posiciones(speculator, vllm_config)
        self.NV = P + 1
        self.max_num_reqs = max_num_reqs
        self.device = device
        self.rango = rango
        self.principal = rango == 0
        self.spec = speculator
        self.vllm_config = vllm_config
        self.por_ciento = opciones.por_ciento_control()
        self.tramo_req = torch.full((n,), opciones.RESPUESTA, dtype=torch.int32,
                                    device=device)
        self.grupo_req = torch.zeros(n, dtype=torch.int32, device=device)
        # la ranura de descarte (filas de relleno) va como control: neutra
        self.grupo_req[max_num_reqs] = opciones.CONTROL
        self.ranura_req = torch.zeros(n, dtype=torch.int32, device=device)
        self.alfa_req = torch.zeros(n, dtype=torch.float32, device=device)
        self.tau_req = torch.ones(n, P, dtype=torch.float32, device=device)
        self.minp_req = torch.ones_like(self.tau_req)
        self._fila = torch.zeros(n, dtype=torch.int32, device=device)
        # actuadores (A2)
        self.temp = temperatura.Temperatura(P, device)
        tablas = getattr(speculator, "_q4_vivo", None) or {}
        self.adap = adaptador.Adaptador(device, tablas.get("A"), tablas.get("B"))
        n_mem = opciones.memoria()
        self.mem = (memoria.Memoria(max_num_reqs, P, n_mem, device,
                                    pares=opciones.pares()) if n_mem else None)
        # copia (VLLM_Q4_VIVO_COPIA): solo contadores, sin relacion con la capa
        # (desde la version 6 de las senales); en todos los rangos; el bloque de
        # lineas del registro solo en el principal, la linea de control (``rango R
        # ...``) y ``copia`` de ``/vivo/estado`` en todos
        self.copia = None
        if opciones.copia():
            from vllm.idiotsavant.vivo import copia

            self.copia = copia.instalar(max_num_reqs, P, device, rango=self.rango)
        # capa correctora (VLLM_Q4_VIVO_CORRECTOR; pide la memoria)
        cfg_corr = opciones.corrector()
        self.corr = None
        if cfg_corr is not None:
            from vllm.idiotsavant.vivo.corrector import Corrector

            self.corr = Corrector(max_num_reqs, P, device, cfg_corr, self.mem,
                                  self.principal,
                                  H=int(getattr(speculator, "hidden_size", 0) or 0),
                                  rango=self.rango)
            self.corr.calentar(self, speculator)
        # tabla R2 (VLLM_Q4_VIVO_TABLA; pide la correctora): en el lugar de su g
        self.tabla = None
        if opciones.tabla():
            from vllm.idiotsavant.vivo import tabla_r2

            self.tabla = tabla_r2.instalar(device, self.mem)
            self.corr.tabla = self.tabla
        self._combinada = None
        self._ranura_copia: dict[str, int] = {}
        self._deshacer: dict | None = None
        self.grupo_np = np.zeros(n, np.int32)
        self.pedido_np = np.full(n, -1, np.int32)
        self.muestreo_np = np.zeros((n, len(MUESTREO)), np.float32)
        self.paso = 0
        self.nivel = 0
        self.acum = Acumulador()
        self.copias = captura.Copias(en_placa=device.type == "cuda")
        self.escritor: captura.Escritor | None = None
        # escritores parados que todavia pueden tener filas en la cola: se cosechan
        # sus cuentas hasta que terminan
        self._viejos: list[captura.Escritor] = []
        self.union = captura.Union(self._descartar)
        self.capturas: list[dict] = []
        self._top: tuple[torch.Tensor, torch.Tensor] | None = None
        # (obj_lse, obj_emit) de cada tramo del muestreo por rechazo de este paso
        self._rechazo: list[dict[str, torch.Tensor]] = []
        # filas verificadas cuyos candidatos en draft_logits no son los ``cand`` de
        # la propuesta unida (su obj_cand_lp va en NaN)
        self.cand_distintos = 0
        self._verif_paso: dict[int, dict] = {}
        self._vivos = None
        sched = getattr(vllm_config, "scheduler_config", None)
        self.asincrono = bool(getattr(sched, "async_scheduling", False))
        # Cierre de la captura (desde el arranque, en filas = propuestas de un
        # pedido): lanzadas = filas + descartes por motivo + esperando + en_cola +
        # en_vuelo (``_cierre``).
        self.lanzadas = 0
        self.filas_total = 0
        self.bytes_total = 0
        self.descartes_total = {m: 0 for m in MOTIVOS_DESCARTE}
        # lo que se pierde y no son filas (no entra en captura_descartes)
        self.fuera_de_filas = {"anillo_verif": 0, "fc_anillo": 0,
                               "fc_sin_verificacion": 0, "verif_sin_propuesta": 0}
        self.cortado_antes = 0
        # Filas retenidas (ver ``_retener``): por pedido, las ultimas RETENER filas
        # unidas, con el numero de su salida verificada (``_k``), hasta saber si el
        # planificador conto esa salida.
        self._k: dict[str, int] = {}
        self._retenidas: dict[str, deque] = {}
        # por pedido, la ultima k que salio al escritor antes del fin (``_retener``)
        self._salio: dict[str, int] = {}
        # filas que salieron como buenas y el planificador tiro: RETENER no alcanzo
        # (``/vivo/estado`` ``retener_corto``; tendria que quedar en 0)
        self.retener_corto = 0
        # Por captura (alineado con ``capturas``): las salidas verificadas lanzadas
        # con ella prendida que el planificador conto, por pedido y exactas (se
        # resuelven con el aviso de fin). ``pasos = filas + retenida +
        # sin_propuesta``, sin contar ``desalineadas``.
        self._caps: list[dict] = []
        self._cap_actual: int | None = None
        self._desalineados: set[str] = set()
        self._terminados: dict[str, int] = {}
        self._por_cerrar: deque = deque()
        self._verif_lanzadas = 0
        self._verif_cosechadas = 0
        # verificaciones que el worker vio y el planificador tiro (pedido ya
        # terminado cuando llego su salida)
        self.tiradas = 0
        # La cosecha corre en el hilo del paso y en el de la salida
        # (``AsyncOutput.get_output``): las dos bajo este candado.
        self._candado = threading.RLock()
        # ranura de cada pedido en curso (para cerrar su lista en ``quitar``)
        self._ranura_de: dict[str, int] = {}
        self.inicio = time.time()
        if self.principal:
            mr = max_num_reqs
            self.copias.anillo("verif", {
                "tramo": ((mr,), torch.int32), "ns": ((mr,), torch.int32),
                "smp": ((mr, self.NV), torch.int32),
                "obj_ids": ((mr * self.NV, K), torch.int32),
                "obj_logits": ((mr * self.NV, K), torch.float32),
                "obj_lse": ((mr * self.NV,), torch.float32),
                "obj_emit": ((mr * self.NV,), torch.float32),
                "obj_cand_lp": ((mr * self.NV, K), torch.float32),
                "obj_cand_ids": ((mr * self.NV, K), torch.int32),
                "bor_lse": ((mr * self.NV,), torch.float32),
                "rch_c": ((mr * self.NV,), torch.float32),
                "rch_r": ((mr * self.NV,), torch.float32),
                "rch_u": ((mr * self.NV,), torch.float32),
            }, RANURAS_COPIA)
            self.escribir_ficha()
            atexit.register(self.cerrar)
        nivel = opciones.nivel_captura()
        if nivel:
            self.captura("iniciar", nivel)
        log.info("[Q4 VIVO] dispositivo %s: instalado; rango %d, control %d %%, "
                 "captura nivel %d, corrida %s, planificacion %s",
                 getattr(device, "index", None), rango, self.por_ciento, self.nivel,
                 corrida.carpeta(crear=False),
                 "asincrona" if self.asincrono else "sincrona")

    # --- descartes y ficha --------------------------------------------------------
    def _descartar(self, motivo: str, n: int) -> None:
        """Filas de la captura perdidas (``captura_descartes{motivo}``)."""
        self.descartes_total[motivo] = self.descartes_total.get(motivo, 0) + n
        self.acum.captura(descartes={motivo: n})

    def oculto(self) -> int:
        return int(self.spec.hidden_size) if self.spec is not None else 0

    @property
    def cabeza(self):
        """La capa int8 de la cabeza del borrador (``VLLM_Q4_VIVO_CABEZA``) o None.
        La instala ``borrador_w8_q4.preparar`` en ``DFlash2Speculator.load_model``,
        DESPUES de construido este objeto (en el ``__init__`` del runner): se busca
        en cada uso, no en el constructor. Con la opcion y sin la capa, None: la fila
        ``cabeza rangos`` de ``vivo_engine`` da MAL y la captura corta en la primera
        propuesta (``CapturaLiviana.propuesto``)."""
        return getattr(self.spec, "_q4_cabeza", None)

    def capa_combinada(self):
        """Cuando coexisten la capa int8 (``cabeza``) y la tabla R2 (``tabla``),
        devuelve el seguidor combinado para ``vllm:q4_vivo_capa_*`` (None si falta
        alguna de las dos)."""
        cab, tab = self.cabeza, self.tabla
        if cab is None or tab is None:
            return None
        if self._combinada is None:
            from vllm.idiotsavant.vivo.metricas_memoria import CapaCombinada

            self._combinada = CapaCombinada(cab, tab, self.mem)
        return self._combinada

    def escribir_ficha(self) -> None:
        cfg = self.vllm_config
        modelo = getattr(getattr(cfg, "model_config", None), "model", None)
        spec_cfg = getattr(cfg, "speculative_config", None)
        borrador = getattr(spec_cfg, "model", None)
        codigo, rama = corrida.codigo()
        corrida.escribir_ficha({
            "formato": opciones.FORMATO,
            "commit": codigo, "rama": rama,
            "opciones": corrida.opciones_q4(),
            "modelo": modelo, "borrador": borrador,
            "tp": getattr(getattr(cfg, "parallel_config", None),
                          "tensor_parallel_size", None),
            "max_num_reqs": self.max_num_reqs,
            "posiciones": self.P, "candidatos": K, "oculto": self.oculto(),
            "tramos": list(opciones.TRAMOS), "grupos": list(opciones.GRUPOS),
            "control_por_ciento": self.por_ciento,
            "arreglos": captura.formas_ficha(self.oculto(), self.P),
            "meta": [list(x) if len(x) == 2 else [x[0], x[1], list(x[2])]
                     for x in captura.meta(self.P).descr],
            "inicio": self.inicio, "fin": time.time(),
            "capturas": self.capturas,
        })

    # --- enganches -----------------------------------------------------------------
    def agregar(self, req_index: int, req_id: str, ids, prompt_len: int,
                sampling_params) -> None:
        t = tramo.al_entrar(ids, prompt_len)
        pc = opciones.por_ciento_del_pedido(
            getattr(sampling_params, "extra_args", None), self.por_ciento)
        g = opciones.grupo(opciones.id_externo(req_id), pc)
        self.tramo_req[req_index] = t
        self.grupo_req[req_index] = g
        self.ranura_req[req_index] = 0
        self.alfa_req[req_index] = 0.0
        self.tau_req[req_index] = 1.0
        self.minp_req[req_index] = 1.0
        if self.mem is not None:
            self.mem.reiniciar(req_index, ids[prompt_len:], prompt=ids[:prompt_len],
                               siembra=self.mem.siembra_de(g, t), grupo=g,
                               n=self.mem.n_de(t, self.mem.listas_de(t)),
                               listas=self.mem.listas_de(t), tramo_=t,
                               pedido=opciones.id_externo(req_id))
            self._ranura_de[req_id] = req_index
        if self.corr is not None:
            # lo ya emitido (vuelta de un desalojo) vuelve a la tabla de n-gramas
            self.corr.reiniciar(req_index, ids[prompt_len:])
        if self.copia is not None:
            self.copia.entrar(req_index, len(ids), prompt_len)
            self._ranura_copia[req_id] = req_index
        self.grupo_np[req_index] = g
        sp = sampling_params
        extra = getattr(sp, "extra_args", None) or {}
        self.pedido_np[req_index] = int(extra.get(opciones.CLAVE_PEDIDO, -1))
        if sp is not None:
            self.muestreo_np[req_index] = (
                sp.temperature, sp.top_k, sp.top_p, sp.min_p,
                sp.repetition_penalty, sp.frequency_penalty, sp.presence_penalty)

    def quitar(self, req_id: str, contados: int | None = None) -> None:
        """El pedido termino (``contados``: salidas con borradores verificados que
        le conto el planificador) o se desalojo (``contados`` None: sigue despues y
        el planificador cuenta tambien la salida que estaba en vuelo)."""
        r = self._ranura_de.pop(req_id, None)
        if self.mem is not None and r is not None:
            # su lista se cierra ya (en la placa, en orden detras de sus anotar),
            # si la ranura sigue siendo suya
            self.mem.cerrar(r, opciones.id_externo(req_id))
        rc = self._ranura_copia.pop(req_id, None)
        if self.copia is not None and rc is not None:
            self.copia.quitar(rc)
        if not self.principal:
            return
        with self._candado:
            # Las verificaciones ya lanzadas de este pedido (la del paso en vuelo
            # incluida) pueden no estar cosechadas: el cierre espera a que lo esten
            # (las copias se cosechan en el orden en que se lanzaron), sin
            # sincronizar la placa. El corte de la union tambien espera: la
            # verificacion en vuelo se une con su propuesta y sale como ``tirado``.
            self._por_cerrar.append((self._verif_lanzadas, req_id, contados))
            self._cerrar_listos()

    def _cerrar_listos(self) -> None:
        while self._por_cerrar and self._por_cerrar[0][0] <= self._verif_cosechadas:
            _, req_id, contados = self._por_cerrar.popleft()
            self.union.cortar(req_id)
            if contados is not None:
                self._cerrar(req_id, contados)

    def _cerrar(self, req_id: str, contados: int) -> None:
        visto = self._k.pop(req_id, 0)
        self.tiradas += max(0, visto - contados)
        salio = self._salio.pop(req_id, 0)
        if salio > contados:
            self.retener_corto += salio - contados
            log.warning("[Q4 VIVO] %s: %d filas ya escritas como buenas eran de "
                        "salidas tiradas (RETENER = %d no alcanzo)", req_id,
                        salio - contados, RETENER)
        desalineado = req_id in self._desalineados
        self._desalineados.discard(req_id)
        salen: list = []
        for e in self._retenidas.pop(req_id, ()):
            if desalineado:
                c = self._caps[e[3]]
                c["pendientes"] -= 1
                c["desalineadas"] += 1
                if e[1] is not None:
                    self._descartar("anillo", 1)
                self._cap_listo(e[3])
            else:
                self._resolver(e, e[0] <= contados, salen)
        self._escribir(salen)
        self._terminados[req_id] = contados
        if len(self._terminados) > 4 * self.max_num_reqs + 64:
            for r in list(self._terminados)[:len(self._terminados) // 2]:
                del self._terminados[r]

    def _resolver(self, e: tuple, contado: bool, salen: list) -> None:
        """Una salida verificada con la captura prendida (``e`` = ``(k, fila o None,
        n_acept, captura)``) ya se sabe si el planificador la conto. Contada: un
        paso de esa captura (``captura_pasos``) que es una fila, una fila perdida por
        parar (``retenida``) o una verificacion sin propuesta (``sin_propuesta``, no
        es fila). No contada: ``tirado`` si tenia fila."""
        k, fila, na, cap = e
        c = self._caps[cap]
        c["pendientes"] -= 1
        if contado:
            c["pasos"] += 1
            c["aceptados"] += na
            if fila is None:
                c["sin_propuesta"] += 1
                c["acept_sin_propuesta"] += na
            elif cap == self._cap_actual and self.escritor is not None:
                salen.append(fila)
                c["filas"] += 1
                c["acept_filas"] += na
            else:
                c["retenida"] += 1
                self._descartar("retenida", 1)
        elif fila is not None:
            self._descartar("tirado", 1)
        self._cap_listo(cap)

    def _cap_listo(self, cap: int) -> None:
        """Una captura parada y sin salidas pendientes: sus cuentas van a
        ``ficha.json`` (``capturas[i]["cuentas"]``)."""
        c = self._caps[cap]
        if (c["pendientes"] == 0 and cap != self._cap_actual
                and "cuentas" not in self.capturas[cap]):
            self.capturas[cap]["cuentas"] = {
                k: v for k, v in c.items() if k != "pendientes"}
            self.escribir_ficha()

    def _retener(self, req_id: str, k: int, fila: dict | None, na: int, cap: int,
                 salen: list) -> None:
        """Una fila unida (la ``k``-esima salida verificada del pedido) queda
        retenida: el planificador tira la salida de los pasos que estaban en vuelo
        cuando el pedido termino (hasta dos con la planificacion asincrona: un
        aborto se procesa justo antes de ``update_from_output``), y eso se sabe
        recien con el aviso de fin (``quitar``). Con mas de ``RETENER`` retenidas,
        la mas vieja ya no deberia ser de esas: sale al escritor. Si al cerrar
        resulta que si lo era, queda en ``retener_corto``."""
        q = self._retenidas.setdefault(req_id, deque())
        q.append((k, fila, na, cap))
        while len(q) > RETENER:
            e = q.popleft()
            self._salio[req_id] = e[0]
            self._resolver(e, True, salen)

    def _escribir(self, filas: list) -> None:
        if not filas:
            return
        if self.escritor is not None:
            self.escritor.poner(captura.juntar(filas), len(filas))
        else:  # no pasa (sin escritor no hay filas); si pasa, se cuenta
            self._descartar("error", len(filas))

    def armar(self) -> None:
        """Antes del borrador (fuera del grafo, sin sincronizar): la fila de tabla
        de cada pedido (``grupo * NT + tramo``) a ``tau_req``, ``minp_req``,
        ``alfa_req`` y ``ranura_req``. Cinco operaciones de la placa sobre
        ``[max_num_reqs + 1]``."""
        torch.add(self.tramo_req, self.grupo_req, alpha=NT, out=self._fila)
        torch.index_select(self.temp.tabla, 0, self._fila, out=self.tau_req)
        torch.index_select(self.temp.minp_tabla, 0, self._fila, out=self.minp_req)
        torch.index_select(self.adap.alfa_tg, 0, self._fila, out=self.alfa_req)
        torch.index_select(self.adap.ranura_tg, 0, self._fila, out=self.ranura_req)
        if self.mem is not None:
            self.mem.armar(self._fila)

    def logits(self, logits: torch.Tensor,
               h_target: torch.Tensor | None = None) -> None:
        if self.principal and h_target is not None:
            corr = getattr(self, "corr", None)
            if corr is not None and corr.cap is not None and corr.cap.cab:
                self._ult_h_target = h_target
        if self.principal and self.nivel:
            vals, ids = torch.topk(logits, K, dim=-1)
            self._top = (ids.to(torch.int32), vals.to(torch.float32))

    def rechazo(self, procesados: torch.Tensor, sampled: torch.Tensor,
                num_sampled: torch.Tensor, cu: torch.Tensor, vocab: int,
                draft_logits: torch.Tensor | None, buffers: dict,
                draft_sampled: torch.Tensor, idx_mapping: torch.Tensor,
                req_state: torch.Tensor, paso: torch.Tensor, pos: torch.Tensor,
                temperatura: torch.Tensor, semillas: torch.Tensor,
                block: bool) -> None:
        """Un tramo de ``RejectionSampler._verify``, con los mismos tensores que
        recibe ``rejection_sample``: ``procesados`` [filas, V] (despues de
        ``apply_sampling_params``), ``sampled``/``num_sampled``/``cu`` del tramo,
        ``vocab`` (las columnas que normaliza el kernel), ``draft_logits``,
        ``buffers`` (los intermedios que entrego ``rejection_sample``),
        ``draft_sampled``, ``idx_mapping``, ``req_state``/``paso``
        (``expanded_idx_mapping``/``expanded_local_pos``), ``pos``, ``temperatura``
        y ``semillas`` por estado de pedido y si es ``block``. Por fila:

        - ``obj_lse``: lse de los procesados; en los pasos del borrador, el que
          reduce el kernel de sus estadisticas (NaN si greedy); en la fila extra,
          ``torch.logsumexp`` de esa fila.
        - ``obj_emit``: logit procesado del token emitido (NaN si no emitio).
        - ``obj_cand_lp`` [16]: log p procesada en los candidatos que el borrador
          dejo en ``draft_logits`` (``_cached_candidate_ids``), y ``obj_cand_ids``
          esos ids (solo para cotejarlos con ``cand`` al cosechar).
        - ``bor_lse``: logsumexp de ``draft_logits / temperatura`` (lo que normaliza
          el kernel para q).
        - ``rch_c``, ``rch_r``, ``rch_u``: c, R y u del paso (``rechazo_kernel``).
        Las filas que no verifican un borrador (la extra) llevan NaN e ids -1 en
        los campos del borrador."""
        if not (self.principal and self.nivel):
            return
        from vllm.idiotsavant.vivo import rechazo_kernel

        nan = float("nan")
        x = procesados[:, :vocab]
        cache = getattr(self.spec, "_cached_candidate_ids", None)
        if (self.corr is not None and draft_logits is not None
                and cache is not None):
            # la cola del Qwen4 de la capa: los otros rangos la calculan en el
            # rechazo liviano (sin la captura completa), con el mismo vocabulario
            v_l = min(procesados.shape[-1], draft_logits.size(-1))
            self.corr.qwp.rechazo(procesados[:, :v_l], cu, req_state, paso, cache,
                                  None, self.corr.kernels)
        filas = x.shape[0]
        m = rechazo_kernel.medir(buffers, procesados, draft_sampled, cu, pos,
                                 idx_mapping, temperatura, semillas, block)
        cu64 = cu.to(torch.int64)
        lse = m["lse_t"]
        extra = cu64[1:] - 1
        lse[extra] = torch.logsumexp(x[extra].float(), dim=-1)
        j = torch.arange(filas, device=x.device)
        req = torch.searchsorted(cu64[1:], j, right=True)
        loc = j - cu64[req]
        tok = sampled[req, loc.clamp(max=sampled.shape[1] - 1)].to(torch.int64)
        vale = (loc < num_sampled[req].to(torch.int64)) & (tok >= 0) & (tok < vocab)
        emit = x.gather(1, tok.clamp(0, vocab - 1).unsqueeze(1)).squeeze(1).float()
        r = {"obj_lse": lse, "obj_emit": torch.where(vale, emit, nan)}
        r["rch_c"], r["rch_r"], r["rch_u"] = m["c"], m["r"], m["u"]
        estado = req_state.to(torch.int64)
        cache = getattr(self.spec, "_cached_candidate_ids", None)
        if draft_logits is not None and cache is not None:
            P = cache.shape[1]
            p = paso.to(torch.int64)
            borr = (p < cu64[req + 1] - cu64[req] - 1) & (p < P) & (estado >= 0)
            e, s = estado.clamp(min=0), p.clamp(0, P - 1)
            ids = cache[e, s].clamp(0, vocab - 1)
            lp = x.gather(1, ids).float() - lse[:, None]
            r["obj_cand_lp"] = torch.where(borr[:, None], lp, nan)
            r["obj_cand_ids"] = torch.where(borr[:, None], ids, -1).to(torch.int32)
            r["bor_lse"] = torch.where(borr, m["lse_q"], nan)
        self._rechazo.append(r)
        if self.corr is not None and self.corr.cap is not None and "obj_cand_lp" in r:
            self.corr.cap.rechazo(r["obj_cand_lp"], estado.clamp(min=0),
                                  paso.to(torch.int64).clamp(0, self.P - 1), borr)

    def _rechazo_corrector(self, x: torch.Tensor, cu: torch.Tensor,
                           req_state: torch.Tensor, paso: torch.Tensor,
                           h_lo: int | None = None,
                           h_hi: int | None = None) -> None:
        """Sin la captura completa: la cola del Qwen4 de la capa (``qwprev``, todos
        los rangos) y, en el rango 0 con la captura liviana, la log p del Qwen4 en
        los 16 de cada fila verificada del borrador (con los tramos del log sum exp
        que ya calculo la cola)."""
        t0 = time.perf_counter_ns()
        cache = getattr(self.spec, "_cached_candidate_ids", None)
        if cache is None:
            return
        from vllm.idiotsavant.vivo import arbol_vivo

        arbol = None
        if arbol_vivo.en_arbol():
            # paso con arbol: las filas de hoja van a ``lp_hoja`` (arbol_vivo) y a
            # la fuente de hoja de la cola
            from vllm.idiotsavant.arbol_runner_q4 import _Tramo

            with _Tramo("vivo_arbol"):
                arbol = arbol_vivo.pasos_rechazo(req_state, paso)
            if arbol is None:
                return
        else:
            # 27B tree_drafting (arbol_runner.py): ``paso`` es el indice preorden
            # DFS del arbol. Solo los nodos del tronco principal (``E.corrida_v``)
            # coinciden 1-a-1 con la profundidad DFlash2 ``0..K-1`` de xq/cand.
            try:
                from vllm.idiotsavant import arbol_runner as _ar27
                _e27 = _ar27.E
                if _e27.uniforme and _e27.corrida_v is not None:
                    _sl = req_state.to(torch.int64).clamp(0, _e27.corrida_v.shape[0] - 1)
                    _pp = paso.to(torch.int64).clamp(0, _e27.corrida_v.shape[1] - 1)
                    en_tronco = _e27.corrida_v[_sl, _pp] & (req_state >= 0) & (paso >= 0)
                    paso = torch.where(en_tronco, paso, torch.full_like(paso, -1))
            except Exception:  # noqa: BLE001
                pass
        part = self.corr.qwp.rechazo(x, cu, req_state, paso, cache, arbol,
                                     self.corr.kernels)
        cap = self.corr.cap
        if cap is None or not cap._este:
            return
        if arbol is not None and cap.arbol is None:
            return
        h_t = getattr(self, "_ult_h_target", None)
        if h_t is not None and cap.cab:
            h_chunk = (h_t[h_lo:h_hi]
                       if (h_lo is not None and h_hi is not None and h_hi <= h_t.shape[0])
                       else h_t)
            if h_chunk.shape[0] == x.shape[0]:
                paso_ht = arbol[1] if arbol is not None else paso
                cap.rechazo_htarget(h_chunk, cu, req_state, paso_ht, self.spec)
        if self.corr.kernels and cap.rechazo_vocab(x, cu, req_state, paso, cache,
                                                   arbol, part=part):
            cap._host("rechazo_lp", t0)
            return
        if arbol is not None:
            paso = arbol[1]  # la referencia: solo las de la cadena
        filas = x.shape[0]
        cu64 = cu.to(torch.int64)
        j = torch.arange(filas, device=x.device)
        req = torch.searchsorted(cu64[1:], j, right=True)
        estado = req_state.to(torch.int64)
        p = paso.to(torch.int64)
        borr = (p < cu64[req + 1] - cu64[req] - 1) & (p < self.P) & (estado >= 0)
        e, s = estado.clamp(min=0), p.clamp(0, self.P - 1)
        ids = cache[e, s].clamp(0, x.shape[1] - 1)
        lse = torch.logsumexp(x.float(), dim=-1)
        lp = x.gather(1, ids).float() - lse[:, None]
        self.corr.cap.rechazo(lp, e, s, borr)
        self.corr.cap._host("rechazo_lp", t0)

    def verificado(self, input_batch, sampled: torch.Tensor,
                   num_sampled: torch.Tensor, vivos,
                   borradores: torch.Tensor | None = None,
                   todos: torch.Tensor | None = None,
                   total: torch.Tensor | None = None) -> None:
        """``borradores``: [ranuras, pasos] la propuesta que se acaba de verificar
        de cada ranura (``req_states.draft_tokens``), para las cuentas de la
        memoria; ``todos`` y ``total``: ``req_states.all_token_ids`` y
        ``total_len``, todavia sin lo de este paso (los contadores de la copia)."""
        n = input_batch.num_reqs
        if n == 0:
            return
        self.paso += 1
        idx = input_batch.idx_mapping[:n]
        cols = min(sampled.shape[1], self.NV)
        smp = sampled[:n, :cols]
        ns = num_sampled[:n]
        if self.principal:
            # siempre (tambien sin captura): cuenta las salidas verificadas de cada
            # pedido, para saber al terminar cuales tiro el planificador
            seguro = torch.where(idx >= 0, idx, self.max_num_reqs).to(torch.int64)
            fuentes = {"tramo": self.tramo_req[seguro], "ns": ns.to(torch.int32),
                       "smp": smp.to(torch.int32)}
            top, self._top = self._top, None
            if top is not None:
                fuentes["obj_ids"], fuentes["obj_logits"] = top
            rech, self._rechazo = self._rechazo, []
            for clave_ in (rech[0].keys() if rech else ()):
                if all(clave_ in r for r in rech):
                    fuentes[clave_] = torch.cat([r[clave_] for r in rech])
            borr = input_batch.num_draft_tokens_per_req
            info = {
                "req_ids": list(input_batch.req_ids[:n]),
                "idx": np.asarray(input_batch.idx_mapping_np[:n]).copy(),
                "draft": (np.zeros(n, np.int32) if borr is None
                          else np.asarray(borr[:n]).copy()),
                "cu": np.asarray(input_batch.cu_num_logits_np[:n + 1]).copy(),
                "qsl": np.asarray(input_batch.query_start_loc_np[:n + 1]).copy(),
                "computados": np.asarray(
                    input_batch.num_computed_tokens_np[:n]).copy(),
                "paso": self.paso,
            }
            with self._candado:
                # la captura de este paso, en la misma seccion critica que la orden
                info["cap"] = self._cap_actual if self.nivel else None
                if self.copias.lanzar("verif", fuentes, info):
                    self._verif_lanzadas += 1
                else:
                    # sin esta verificacion la cuenta por pedido queda corrida: sus
                    # filas retenidas se descartan al terminar (motivo anillo)
                    self.fuera_de_filas["anillo_verif"] += 1
                    self._desalineados.update(
                        r for r, d in zip(info["req_ids"], info["draft"]) if d > 0)
        if self.mem is not None:
            if self.mem.alt.activa:  # antes de anotar, que borra cand_req
                self.mem.alt.contar(idx, ns, self.grupo_req, self.tramo_req,
                                    self.mem.cand_req)
            if self.mem.cal.activa and self.spec is not None:  # idem
                self.mem.cal.contar(self.mem, self.spec, idx, smp, ns,
                                    self.grupo_req, self.tramo_req)
            # con el tramo de antes de este paso (el de cuando se propuso)
            if borradores is not None and borradores.shape[1] < self.P:
                borradores = None
            self.mem.anotar(idx, smp, ns, self.grupo_req, self.tramo_req,
                            borradores)
        if self.corr is not None:
            # la captura liviana antes de correr la tabla de n-gramas (no la usa)
            if self.corr.cap is not None:
                # nb: el largo del borrador verificado de cada pedido en este paso
                # (None: sin borradores en el lote)
                nbs = input_batch.num_draft_tokens_per_req
                self.corr.cap.verificado(
                    idx, np.asarray(input_batch.idx_mapping_np[:n]), smp, ns,
                    self.pedido_np[np.clip(np.asarray(input_batch.idx_mapping_np[:n]),
                                           0, self.max_num_reqs)].astype(np.int64),
                    self.paso,
                    np.zeros(n, np.int64) if nbs is None else np.asarray(nbs[:n]))
            self.corr.anotar(idx, smp, ns)
            # la cola del Qwen4 que leen las senales qw_* del paso que viene
            self.corr.qwp.verificado(idx, ns, self.corr.kernels)
            self.corr.marcar_paso()
        if self.copia is not None and todos is not None and total is not None:
            # con el tramo de antes de este paso; solo lee lo muestreado
            self.copia.verificado(idx, smp, ns, input_batch.num_draft_tokens_per_req,
                                  todos, total, self.tramo_req)
        tramo.actualizar(self.tramo_req, idx, smp, ns)
        if self.principal:
            self.cosechar(vivos)

    def propuesto(self, input_batch, vivos, pen=None,
                  temperatura: torch.Tensor | None = None) -> None:
        """``pen``: ``PenaltiesState`` del muestreador (``prompt_bin_mask`` y
        ``output_bin_counts``), o None; ``temperatura`` [ranuras] del muestreador
        (para la calibracion de la memoria)."""
        n = input_batch.num_reqs
        if (self.mem is not None and self.mem.cal.activa and n
                and self.spec is not None and temperatura is not None):
            # los dos rangos (all-gather adentro), fuera del grafo
            h = adaptar(self.spec, self.spec._q4_vivo["h5"][:n], n)
            self.mem.cal.propuesta(self.mem, self.spec, h.flatten(0, 1), n,
                                   self.tau_req, temperatura)
        if (self.corr is not None and self.corr.cap is not None and n
                and self.spec is not None):
            from vllm.idiotsavant import borrador_muestreo_q4

            self.corr.cap.propuesto(self.spec, self, input_batch.idx_mapping[:n], pen,
                                    borrador_muestreo_q4._state,
                                    idx_np=np.asarray(input_batch.idx_mapping_np[:n]))
        if not (self.principal and self.nivel) or n == 0 or self.spec is None:
            return
        spec = self.spec
        b = spec._q4_vivo
        idx = input_batch.idx_mapping[:n]
        seguro = torch.where(idx >= 0, idx, self.max_num_reqs).to(torch.int64)
        pen_prompt, pen_cuenta = penalizaciones(pen, idx, b["cand"][:n])
        fuentes = {
            "pen_prompt": pen_prompt, "pen_cuenta": pen_cuenta,
            "h5": b["h5"][:n].view(torch.int16), "cand": b["cand"][:n],
            "unario": b["unario"][:n], "pares": b["pares"][:n],
            "punt": spec._selector_scores[:n],
            "borr": spec.draft_tokens[:n].to(torch.int32),
            "tramo": self.tramo_req[seguro], "ranura": self.ranura_req[seguro],
            "alfa": self.alfa_req[seguro], "tau": self.tau_req[seguro],
            "minp_m": self.minp_req[seguro],
        }
        if self.mem is not None:
            fuentes["mem_beta"] = self.mem.pesos_candidatos(seguro, b["cand"][:n])
        info = {"req_ids": list(input_batch.req_ids[:n]),
                "idx": np.asarray(input_batch.idx_mapping_np[:n]).copy(),
                "paso": self.paso, "t_ns": time.time_ns()}
        with self._candado:
            self.lanzadas += n
            if not self.copias.lanzar("prop", fuentes, info):
                self._descartar("anillo", n)
        if self.nivel >= 2:
            m = input_batch.num_tokens
            fc = spec.hidden_states[:m]
            if fc.dtype != torch.bfloat16:
                fc = fc.to(torch.bfloat16)
            with self._candado:
                if not self.copias.lanzar("fc", {"fc": fc.view(torch.int16)},
                                          {"paso": self.paso,
                                           "req_ids": info["req_ids"],
                                           "idx": info["idx"]}):
                    self.fuera_de_filas["fc_anillo"] += 1
        self.cosechar(vivos)

    # --- cosecha ---------------------------------------------------------------------
    def cosechar(self, vivos=None) -> None:
        with self._candado:
            if vivos is not None:
                self._vivos = vivos
            self.copias.cosechar(self._procesar)
            if self.nivel and self.paso % 256 == 0:
                self.union.vencer(self.paso)

    def _procesar(self, clase: str, a: dict, info: dict) -> None:
        if clase == "verif":
            self._cosechar_verif(a, info)
        elif clase == "prop":
            self._cosechar_prop(a, info)
        elif clase == "fc":
            self._cosechar_fc(a, info)

    def _cosechar_verif(self, a: dict, info: dict) -> None:
        salen: list = []
        draft, cu = info["draft"], info["cu"]
        for i, rid in enumerate(info["req_ids"]):
            n_prop = int(draft[i])
            ns = int(a["ns"][i])
            if ns == 0:
                # Sin tokens muestreados (pedido descartado en este paso): no es
                # una verificacion (el planificador tampoco la cuenta).
                n_prop = 0
            if n_prop <= 0:
                continue
            # la k-esima salida verificada del pedido (la misma condicion con la que
            # cuenta el planificador: borradores programados y tokens muestreados)
            if rid in self._terminados:
                # llego despues del aviso de fin: el planificador la tiro (su
                # propuesta ya se corto en la union, no hay fila)
                self.tiradas += 1
                continue
            k = self._k.get(rid, 0) + 1
            self._k[rid] = k
            # la captura en la que se LANZO esta verificacion (no la de la cosecha):
            # define a que captura pertenece el paso
            cap = info.get("cap")
            if cap is None:
                continue
            prop = self.union.verificar(rid) if self.nivel else None
            fila = None
            if prop is None:
                self.fuera_de_filas["verif_sin_propuesta"] += 1
            else:
                if "obj_ids" in a:
                    oi = a["obj_ids"][cu[i]:cu[i + 1]]
                    ol = a["obj_logits"][cu[i]:cu[i + 1]]
                else:
                    oi = np.full((0, K), -1, np.int32)
                    ol = np.full((0, K), -np.inf, np.float32)
                rech = {c: a[c][cu[i]:cu[i + 1]]
                        for c in (*captura.RECHAZO, "obj_cand_ids") if c in a}
                ids = rech.pop("obj_cand_ids", None)
                if "obj_cand_lp" in rech and ids is not None:
                    m = min(n_prop, len(ids), len(prop["cand"]))
                    distintos = (ids[:m] != prop["cand"][:m]).any(axis=1)
                    if distintos.any():
                        self.cand_distintos += 1
                        lp = rech["obj_cand_lp"].copy()
                        lp[:m][distintos] = np.nan
                        rech["obj_cand_lp"] = lp
                fila = captura.unir(prop, n_prop, ns, a["smp"][i], oi, ol, rech)
            self._caps[cap]["pendientes"] += 1
            self._retener(rid, k, fila, min(ns - 1, n_prop), cap, salen)
        if self.nivel >= 2:
            self._verif_paso[info["paso"]] = {
                "draft": draft, "ns": a["ns"].copy(), "qsl": info["qsl"],
                "computados": info["computados"], "req_ids": info["req_ids"]}
            for p in [p for p in self._verif_paso if p < info["paso"] - 8]:
                del self._verif_paso[p]
        self._escribir(salen)
        self._verif_cosechadas += 1
        self._cerrar_listos()

    def _cosechar_prop(self, a: dict, info: dict) -> None:
        vivos = self._vivos
        for i, rid in enumerate(info["req_ids"]):
            if not self.nivel or (vivos is not None and rid not in vivos):
                # el pedido ya termino (o la captura se paro) antes de cosechar
                self.cortado_antes += 1
                self._descartar("cortado", 1)
                continue
            r = int(info["idx"][i])
            m = self.muestreo_np[r]
            fila = {
                "pen_prompt": a["pen_prompt"][i].copy(),
                "pen_cuenta": a["pen_cuenta"][i].copy(),
                "h5": a["h5"][i].copy(), "cand": a["cand"][i].copy(),
                "unario": a["unario"][i].copy(), "pares": a["pares"][i].copy(),
                "punt": a["punt"][i].copy(), "borr": a["borr"][i].copy(),
                "t_ns": info["t_ns"], "paso": info["paso"],
                "pedido": int(self.pedido_np[r]), "tramo": int(a["tramo"][i]),
                "grupo": int(self.grupo_np[r]), "ranura": int(a["ranura"][i]),
                "alfa": float(a["alfa"][i]), "tau": a["tau"][i].copy(),
                "minp_m": a["minp_m"][i].copy(),
                **{k: a[k][i].copy() for k in captura.MEMORIA if k in a},
                **{k: m[j] for j, k in enumerate(MUESTREO)},
            }
            self.union.propuesta(rid, info["paso"], fila)

    def _cosechar_fc(self, a: dict, info: dict) -> None:
        v = self._verif_paso.pop(info["paso"], None)
        if v is None or self.escritor is None:
            self.fuera_de_filas["fc_sin_verificacion"] += 1
            return
        filas, idx_ = [], []
        for i, rid in enumerate(v["req_ids"]):
            ini, fin = int(v["qsl"][i]), int(v["qsl"][i + 1])
            quedan = fin - ini
            if v["draft"][i] > 0:
                quedan = min(quedan, int(v["ns"][i]))
            if quedan <= 0:
                continue
            filas.append(a["fc"][ini:ini + quedan])
            pos = int(v["computados"][i]) + np.arange(quedan, dtype=np.int64)
            ped = np.full(quedan, int(self.pedido_np[info["idx"][i]]), np.int64)
            idx_.append(np.stack([ped, pos], axis=1))
        if filas:
            self.escritor.poner({"fc": np.concatenate(filas),
                                 "fc_idx": np.concatenate(idx_)}, 0)

    def _tomar_escritores(self) -> int:
        """Suma lo que escribieron o descartaron el escritor y los parados (a las
        metricas y a los totales); devuelve las filas en sus colas."""
        en_cola = 0
        quedan = []
        for e in ([self.escritor] if self.escritor is not None else []) + self._viejos:
            f, b, d, c = e.tomar_todo()
            self.filas_total += f
            self.bytes_total += b
            for m, x in d.items():
                self.descartes_total[m] = self.descartes_total.get(m, 0) + x
            self.acum.captura(f, b, d)
            en_cola += c
            if e is not self.escritor and (e.vivo() or c):
                quedan.append(e)
        self._viejos = quedan
        return en_cola

    # --- metricas ----------------------------------------------------------------
    def estadisticas(self) -> VivoStats | None:
        """Lo llama ``AsyncOutput.get_output`` (hilo de la salida) cuando las copias
        del paso ya terminaron: cosecha y entrega las cuentas de la captura."""
        if not self.principal:
            return None
        with self._candado:
            self.cosechar()
            return self.acum.tomar(self._tomar_escritores(), self.nivel)

    # --- captura -------------------------------------------------------------------
    def captura(self, accion: str, nivel: int | None = None) -> dict:
        with self._candado:
            return self._captura(accion, nivel)

    def _captura(self, accion: str, nivel: int | None = None) -> dict:
        antes = {"nivel": self.nivel}
        if not self.principal:
            return {"rango": self.rango, "antes": antes, "despues": antes,
                    "nota": "la captura es del rango 0"}
        if accion == "iniciar":
            nivel = 1 if nivel is None else int(nivel)
            if nivel not in (1, 2):
                raise ValueError(f"nivel {nivel}: va 1 o 2")
            if self.spec is None or not hasattr(self.spec, "_q4_vivo"):
                raise RuntimeError("captura: hace falta el borrador DFlash2 con "
                                   "VLLM_Q4_VIVO=1")
            from vllm.idiotsavant import opciones as _isv_op
            from vllm.idiotsavant.vivo import arbol_vivo

            if arbol_vivo.ACTIVO or _isv_op.actual().tree_drafting:
                raise RuntimeError(
                    "captura: la completa (la union de propuesta y verificacion) "
                    "supone la cadena y no va con VLLM_Q4_ARBOL_FORMA ni tree_drafting; "
                    "con el arbol va solo la captura liviana de la capa")
            o = self.oculto()
            mr, P = self.max_num_reqs, self.P
            self.copias.anillo("prop", {
                "h5": ((mr, P, o), torch.int16), "cand": ((mr, P, K), torch.int32),
                "unario": ((mr, P, K), torch.float16),
                "pares": ((mr, P, K, K), torch.float16),
                "punt": ((mr, P, K), torch.float32), "borr": ((mr, P), torch.int32),
                "tramo": ((mr,), torch.int32), "ranura": ((mr,), torch.int32),
                "alfa": ((mr,), torch.float32), "tau": ((mr, P), torch.float32),
                "minp_m": ((mr, P), torch.float32),
                "pen_prompt": ((mr, P, K), torch.uint8),
                "pen_cuenta": ((mr, P, K), torch.int16),
                **({"mem_beta": ((mr, P, K), torch.float32)}
                   if self.mem is not None else {}),
            }, RANURAS_COPIA)
            if nivel >= 2:
                filas = min(int(self.spec.max_num_tokens), FC_FILAS_MAX)
                self.copias.anillo("fc", {"fc": ((filas, o), torch.int16)},
                                   RANURAS_FC)
            if self.escritor is None:
                self.escritor = captura.Escritor(corrida.carpeta(), o, P)
                self.capturas.append({"inicio": time.time(), "fin": None,
                                      "nivel": nivel})
                self._caps.append(dict.fromkeys(CUENTAS_CAPTURA, 0))
                self._cap_actual = len(self.capturas) - 1
            elif self.capturas:
                self.capturas[-1].setdefault("cambios", []).append(
                    {"t": time.time(), "nivel": nivel})
            self.nivel = nivel
        elif accion == "parar":
            self.nivel = 0
            self.union.vaciar()
            # Las retenidas siguen esperando su aviso de fin: entonces se sabe si el
            # planificador las conto (paso de esta captura, fila perdida
            # ``retenida``) o las tiro. Las cuentas de la captura van a la ficha
            # cuando no queda ninguna pendiente (``_cap_listo``).
            cap, self._cap_actual = self._cap_actual, None
            if self.escritor is not None:
                self.escritor.parar(esperar=0.0)
                # sus ultimas filas se cuentan cuando las escribe
                self._viejos.append(self.escritor)
                self.escritor = None
            if self.capturas and self.capturas[-1]["fin"] is None:
                self.capturas[-1]["fin"] = time.time()
            if cap is not None:
                self._cap_listo(cap)
        elif accion == "rotar":
            if self.escritor is not None:
                self.escritor.rotar()
        else:
            raise ValueError(f"accion {accion!r}: va iniciar, parar o rotar")
        self.escribir_ficha()
        return {"rango": self.rango, "antes": antes, "despues": {"nivel": self.nivel}}

    def _cierre(self) -> dict:
        """Cuentas de la captura desde el arranque, en filas (una propuesta de un
        pedido): ``lanzadas = filas + sum(descartes) + esperando + retenidas +
        en_cola + en_vuelo`` (copiadas = escritas + perdidas por motivo + esperando
        su verificacion + unidas esperando el aviso de fin + en la cola del
        escritor + copias sin cosechar). Los
        descartes son los de ``vllm:q4_vivo_captura_descartes{motivo}``; lo que se
        pierde sin ser una fila va aparte en ``fuera_de_filas``."""
        with self._candado:
            self.cosechar()
            en_cola = self._tomar_escritores()
            c = {"lanzadas": self.lanzadas, "filas": self.filas_total,
                 "descartes": dict(self.descartes_total),
                 "esperando": len(self.union),
                 "retenidas": sum(e[1] is not None for q in self._retenidas.values()
                                  for e in q),
                 "en_cola": en_cola,
                 "en_vuelo": self.copias.pendientes("prop"),
                 "cortado_antes_de_la_union": self.cortado_antes,
                 "union": dict(self.union.cuentas),
                 "fuera_de_filas": dict(self.fuera_de_filas)}
        c["cierra"] = c["lanzadas"] == (c["filas"] + sum(c["descartes"].values())
                                        + c["esperando"] + c["retenidas"]
                                        + c["en_cola"] + c["en_vuelo"])
        return c

    # --- actuadores (A2) -------------------------------------------------------------
    def _foto_tablas(self) -> dict:
        return {"posiciones": self.P, "tau_tramo": self.temp.foto(),
                "minp_tramo": self.temp.foto_minp(),
                **self.adap.foto(),
                **(self.mem.foto() if self.mem is not None else {})}

    def suma(self) -> dict:
        """Suma de verificacion de las tablas de este rango (sincroniza)."""
        ab = self.adap.ranuras()
        cero = (ab is None
                or not (ab[0][0].any().item() or ab[1][0].any().item()))
        mem = self.mem.tablas() if self.mem is not None else ()
        return {
            "tablas": adaptador.suma(self.temp.tabla, self.adap.alfa_tg,
                                     self.adap.ranura_tg, self.temp.minp_tabla,
                                     *mem),
            "ranuras": [self.adap.suma_ranura(s) for s in range(opciones.RANURAS)],
            "espejo": (self.temp.espejo_ok() and self.adap.espejo_ok()
                       and (self.mem is None or self.mem.espejo_ok())),
            "ranura0_cero": cero,
            # capa correctora: ranura en servicio, version, tope, crc32 de las
            # ranuras y el paso en que entro cada cambio (iguales en los rangos)
            "corrector": self.corr.foto() if self.corr is not None else None,
        }

    def _subir(self) -> None:
        self.temp.subir()
        self.adap.subir()
        if self.mem is not None:
            self.mem.subir()

    @staticmethod
    def _tramos(o: dict) -> list[int]:
        ts = o.get("tramos")
        if (not isinstance(ts, list) or not ts
                or any(isinstance(t, bool) or not isinstance(t, int)
                       or not 0 <= t < NT for t in ts)):
            raise Rechazo(f"tramos {ts!r}: lista de 0 a {NT - 1}")
        return ts

    def _preparar(self, o: dict):
        """Valida contra el estado y devuelve (cambio, antes, despues) sin tocar
        nada; ``Rechazo`` si no se puede."""
        tipo = o.get("tipo")
        tau, alfa, ranura = self.temp.tau, self.adap.alfa, self.adap.ranura
        if tipo == "temperatura":
            if not _tau_instalada():
                raise Rechazo("temperatura: el recorrido del borrador con tau no esta "
                              "instalado (Qwen4 con DFlash2 y VLLM_Q4_VIVO=1)")
            ts = self._tramos(o)
            try:
                v = temperatura.validar(o.get("valores"), self.P)
            except ValueError as e:
                raise Rechazo(str(e)) from None
            nuevo, recortados = temperatura.recortar(v)
            antes = {"tau": {opciones.TRAMOS[t]: tau[t].tolist() for t in ts}}
            despues = {"tau": {opciones.TRAMOS[t]: nuevo.tolist() for t in ts},
                       "recortados": recortados}

            def cambio() -> None:
                for t in ts:
                    tau[t] = nuevo

            return cambio, antes, despues
        if tipo == "minp":
            if not _minp_instalado():
                raise Rechazo("minp: el recorrido del borrador con tau y filtros no "
                              "esta instalado (VLLM_Q4_VIVO=1 y "
                              "VLLM_Q4_BORRADOR_FILTROS=1)")
            ts = self._tramos(o)
            try:
                v = temperatura.validar(o.get("valores"), self.P)
            except ValueError as e:
                raise Rechazo(str(e)) from None
            nuevo, recortados = temperatura.recortar(v, temperatura.MINP_MIN,
                                                     temperatura.MINP_MAX)
            mp = self.temp.minp
            antes = {"minp": {opciones.TRAMOS[t]: mp[t].tolist() for t in ts}}
            despues = {"minp": {opciones.TRAMOS[t]: nuevo.tolist() for t in ts},
                       "recortados": recortados}

            def cambio() -> None:
                for t in ts:
                    mp[t] = nuevo

            return cambio, antes, despues
        if tipo == "alfa":
            ts = self._tramos(o)
            a = o.get("alfa")
            if isinstance(a, bool) or not isinstance(a, int | float) or not (
                    0.0 <= float(a) <= 1.0):
                raise Rechazo(f"alfa {a!r}: va de 0 a 1")
            a = float(np.float32(a))
            s = o.get("ranura")
            if s is None:
                ss = {t: int(ranura[t]) for t in ts}
            elif isinstance(s, bool) or not isinstance(s, int) or not (
                    0 <= s < opciones.RANURAS):
                raise Rechazo(f"ranura {s!r}: va de 0 a {opciones.RANURAS - 1}")
            else:
                ss = {t: s for t in ts}
            if a > 0:
                if self.adap.ranuras() is None:
                    raise Rechazo("alfa: sin borrador DFlash2 no hay ranuras")
                for t, s_ in ss.items():
                    if s_ == 0 or self.adap.version[s_] <= 0:
                        raise Rechazo(
                            f"alfa {a} en {opciones.TRAMOS[t]} con la ranura {s_}: "
                            "esta vacia (la 0 es el ancla; cargar antes con "
                            "/vivo/ranura)")
            antes = {"alfa": {opciones.TRAMOS[t]: float(alfa[t]) for t in ts},
                     "ranura": {opciones.TRAMOS[t]: int(ranura[t]) for t in ts}}
            despues = {"alfa": {opciones.TRAMOS[t]: a for t in ts},
                       "ranura": {opciones.TRAMOS[t]: ss[t] for t in ts}}

            def cambio() -> None:
                for t in ts:
                    alfa[t] = a
                    ranura[t] = ss[t]

            return cambio, antes, despues
        if tipo == "neutro":
            mem = self.mem
            antes = {"tau_tramo": self.temp.foto(),
                     "minp_tramo": self.temp.foto_minp(),
                     "alfa_tramo": [float(x) for x in alfa],
                     **(mem.foto() if mem is not None else {})}
            despues = {"tau_tramo": [[1.0] * self.P for _ in range(NT)],
                       "minp_tramo": [[1.0] * self.P for _ in range(NT)],
                       "alfa_tramo": [0.0] * NT}
            if mem is not None:
                despues.update(mem.foto_neutra())

            def cambio() -> None:
                tau[:] = 1.0
                self.temp.minp[:] = 1.0
                alfa[:] = 0.0
                if mem is not None:
                    mem.neutro()

            return cambio, antes, despues
        if tipo == "memoria":
            mem = self.mem
            if mem is None or not _memoria_instalada():
                raise Rechazo("memoria: la memoria corta no esta instalada "
                              "(VLLM_Q4_VIVO_MEMORIA_N=N con el borrador "
                              "DFlash2)")
            try:
                nuevos, recortados = memoria.leer_orden(o, self.P, mem.N)
                alt = {**alternar.leer(o), **calibracion.leer(o)}
            except ValueError as e:
                raise Rechazo(str(e)) from None
            if "beta_pares" in nuevos and not mem.NK:
                raise Rechazo("beta_pares: los pares no estan instalados "
                              "(VLLM_Q4_VIVO_PARES_N)")
            if alt.get("alternar_que") == alternar.QUE.index("pares") and not mem.NK:
                raise Rechazo("alternar_que pares: los pares no estan instalados")
            # ``alternar`` es global: sin otros campos, ``tramos`` no hace falta
            ts = self._tramos(o) if nuevos or o.get("tramos") is not None else []
            host = mem.host()
            antes = {k: {opciones.TRAMOS[t]: host[k][t].tolist() for t in ts}
                     for k in nuevos}
            despues = {k: {opciones.TRAMOS[t]: v.tolist() for t in ts}
                       for k, v in nuevos.items()}
            despues["recortados"] = recortados
            if alt:
                antes.update({k: v for k, v in {**mem.alt.foto(),
                                                **mem.cal.foto()}.items()
                              if k in alt})
                despues.update({k: alternar.QUE[v] if k == "alternar_que" else v
                                for k, v in alt.items()})

            def cambio() -> None:
                for k, v in nuevos.items():
                    for t in ts:
                        host[k][t] = v
                mem.alt.poner(alt)
                mem.cal.poner(alt)

            return cambio, antes, despues
        if tipo == "ranura":
            if self.adap.ranuras() is None:
                raise Rechazo("ranura: sin borrador DFlash2 no hay ranuras")
            s = o.get("ranura")
            if isinstance(s, bool) or not isinstance(s, int) or not (
                    1 <= s < opciones.RANURAS):
                raise Rechazo(f"ranura {s!r}: va de 1 a {opciones.RANURAS - 1}")
            version = o.get("version")
            if isinstance(version, bool) or not isinstance(version, int) or (
                    version < 1):
                raise Rechazo(f"version {version!r}: va un entero >= 1")
            uso = self.adap.en_uso(s)
            if uso:
                raise Rechazo(
                    f"ranura {s}: la usa {', '.join(opciones.TRAMOS[t] for t in uso)}"
                    " con alfa > 0; cargar en una libre y cambiar con /vivo/alfa")
            try:
                capa = adaptador.leer_capa(o.get("archivo"), opciones.tope_norma(),
                                           self.oculto())
            except ValueError as e:
                raise Rechazo(str(e)) from None
            if o.get("sha256") is not None and capa["sha256"] != o["sha256"]:
                raise Rechazo(f"ranura {s}: el archivo cambio entre la API y el "
                              "worker (sha256 distinto)")
            ad = self.adap

            def foto_ranura() -> dict:
                return {"ranura": s, "version": ad.version[s],
                        "archivo": ad.archivo[s], "sha256": ad.sha256[s],
                        "norma": ad.norma[s], "rango": ad.rango[s]}

            antes = foto_ranura()
            despues = {"ranura": s, "version": version, "archivo": o["archivo"],
                       "sha256": capa["sha256"], "norma": capa["norma"],
                       "rango": capa["rango"]}

            def cambio() -> None:
                ad.cargar(s, capa["A"], capa["B"])
                ad.version[s] = version
                ad.archivo[s] = o["archivo"]
                ad.sha256[s] = capa["sha256"]
                ad.norma[s] = capa["norma"]
                ad.rango[s] = capa["rango"]

            return cambio, antes, despues
        raise Rechazo(f"orden {tipo!r}: van {', '.join(ORDENES_TABLAS)}")

    def aplicar(self, o: dict) -> dict:
        """Una orden de ``ORDENES_TABLAS``: valida, guarda para deshacer, cambia el
        host, sube a la placa y devuelve la suma de verificacion."""
        try:
            cambio, antes, despues = self._preparar(o)
        except Rechazo as e:
            return {"rango": self.rango, "rechazo": str(e)}
        ad = self.adap
        guardado = {"id": o.get("id"), "tau": self.temp.tau.copy(),
                    "minp": self.temp.minp.copy(),
                    "alfa": ad.alfa.copy(), "ranura": ad.ranura.copy(),
                    "meta": (list(ad.version), list(ad.archivo), list(ad.sha256),
                             list(ad.norma), list(ad.rango)),
                    "AB": None,
                    "mem": None if self.mem is None else self.mem.guardar()}
        if o.get("tipo") == "ranura":
            s = o["ranura"]
            guardado["AB"] = (s, ad.A[s].cpu().clone(), ad.B[s].cpu().clone())
        self._deshacer = guardado
        cambio()
        self._subir()
        return {"rango": self.rango, "antes": antes, "despues": despues,
                "suma": self.suma(), "tablas": self._foto_tablas()}

    def deshacer(self, ident) -> dict:
        """Vuelve al estado de antes de la orden ``ident`` (si fue la ultima que se
        aplico en este rango)."""
        g = self._deshacer
        if g is None or g["id"] != ident:
            return {"rango": self.rango, "deshecho": False, "suma": self.suma()}
        ad = self.adap
        self.temp.tau[:] = g["tau"]
        self.temp.minp[:] = g["minp"]
        ad.alfa[:] = g["alfa"]
        ad.ranura[:] = g["ranura"]
        (ad.version, ad.archivo, ad.sha256, ad.norma, ad.rango) = (
            list(x) for x in g["meta"])
        if g["AB"] is not None:
            s, A, B = g["AB"]
            ad.A[s].copy_(A)
            ad.B[s].copy_(B)
        if g["mem"] is not None:
            self.mem.restaurar(g["mem"])
        self._subir()
        self._deshacer = None
        return {"rango": self.rango, "deshecho": True, "suma": self.suma(),
                "tablas": self._foto_tablas()}

    def estado(self) -> dict:
        return {
            "rango": self.rango,
            "tramos": list(opciones.TRAMOS),
            "grupos": list(opciones.GRUPOS),
            "control_por_ciento": self.por_ciento,
            **self._foto_tablas(),
            "suma": self.suma(),
            "tau_instalada": _tau_instalada() if self.spec is not None else False,
            "memoria": self.mem.resumen() if self.mem is not None else None,
            "corrector": self.corr.resumen() if self.corr is not None else None,
            # la copia de este rango (None sin VLLM_Q4_VIVO_COPIA): lo que
            # ``vivo_engine`` compara entre rangos (``copia.CAMPOS_CONTROL``)
            "copia": self.copia.control() if self.copia is not None else None,
            # la cola del Qwen4 de este rango (None sin la capa): lo que
            # ``vivo_engine`` compara entre rangos (``qwprev.CAMPOS_CONTROL``)
            "qwprev": self.corr.qwp.control() if self.corr is not None else None,
            # la capa int8 de la cabeza del borrador de este rango (None sin
            # VLLM_Q4_VIVO_CABEZA): ``vivo_engine`` la compara entre rangos
            "cabeza": self.cabeza.control() if self.cabeza is not None else None,
            "tabla": self.tabla.control() if self.tabla is not None else None,
            "tope_norma": opciones.tope_norma(),
            "pasos": self.paso,
            "planificacion": "asincrona" if self.asincrono else "sincrona",
            # salidas verificadas que el worker vio y el planificador tiro (pedido
            # ya terminado): no estan en las metricas ni en la captura
            "salidas_tiradas": self.tiradas,
            # filas escritas como buenas de salidas tiradas (RETENER no alcanzo)
            "retener_corto": self.retener_corto,
            "cand_distintos": self.cand_distintos,
            # cuentas exactas por captura (las pendientes esperan su aviso de fin)
            "capturas_cuentas": [dict(c) for c in self._caps],
            "cierre": self._cierre() if self.principal else None,
            "captura": {
                "nivel": self.nivel,
                "escritor": self.escritor is not None,
                "error": None if self.escritor is None else self.escritor.error,
                "en_cola": 0 if self.escritor is None else self.escritor.en_cola(),
                "esperando_verificacion": len(self.union),
            },
            "carpeta": str(corrida.carpeta(crear=False)),
        }

    def cerrar(self) -> None:
        try:
            # la captura liviana de la capa: el bloque abierto y lo pendiente a disco
            cap = getattr(getattr(self, "corr", None), "cap", None)
            if cap is not None:
                cap.vaciar()
        except Exception as e:  # noqa: BLE001 - al salir no se levanta nada
            log.warning("[Q4 VIVO] al cerrar la captura de la capa: %s: %s",
                        type(e).__name__, e)
        try:
            if self.escritor is not None:
                self.escritor.parar(esperar=10.0)
                self.escritor = None
            if self.capturas and self.capturas[-1]["fin"] is None:
                self.capturas[-1]["fin"] = time.time()
            if self.principal:
                self.escribir_ficha()
        except Exception as e:  # noqa: BLE001 - al salir no se levanta nada
            log.warning("[Q4 VIVO] al cerrar: %s: %s", type(e).__name__, e)


_vivo: Vivo | None = None


def de(runner) -> Vivo:
    """El estado de este proceso (se crea la primera vez, con el runner ya armado)."""
    global _vivo
    if _vivo is None:
        _vivo = Vivo(runner.max_num_reqs, runner.device, _rango(),
                     getattr(runner, "speculator", None),
                     getattr(runner, "vllm_config", None))
    return _vivo


def actual() -> Vivo | None:
    return _vivo


# --- enganches del runner (funciones sueltas: una linea en cada lugar) ------------


def agregar(runner, req_index: int, new_req_data) -> None:
    de(runner).agregar(req_index, new_req_data.req_id,
                       new_req_data.prefill_token_ids, new_req_data.prompt_len,
                       new_req_data.sampling_params)


def quitar(runner, scheduler_output) -> None:
    """``finish_requests``: los terminados (con las salidas que les conto el
    planificador, ``SchedulerOutput.vivo_contados``) y los desalojados."""
    v = de(runner)
    terminados = scheduler_output.finished_req_ids
    contados = scheduler_output.vivo_contados or {}
    for r in sorted(terminados):
        v.quitar(r, contados.get(r, 0))
    for r in sorted((scheduler_output.preempted_req_ids or set()) - terminados):
        v.quitar(r, None)


def logits(runner, logits_: torch.Tensor,
           h_target: torch.Tensor | None = None) -> None:
    de(runner).logits(logits_, h_target)


def capturando() -> bool:
    """Si el rechazo tiene que entregar sus buffers (rango principal, captura)."""
    return _vivo is not None and _vivo.principal and bool(_vivo.nivel)


def rechazo(*args) -> None:
    if _vivo is not None:
        _vivo.rechazo(*args)


def rechazo_liviano() -> bool:
    """Si el rechazo tiene que pasar por ``rechazo_corrector``: con la capa
    correctora, en todos los rangos (la cola del Qwen4 de las senales ``qw_*``) y,
    en el rango principal con la captura liviana, la log p de los 16. Con la
    captura completa (solo el rango principal) todo llega por ``rechazo``."""
    # sin capa (o un ``_vivo`` que no la trae) el rechazo queda como estaba
    v = _vivo
    corr = getattr(v, "corr", None)
    if corr is None:
        return False
    if getattr(corr, "qwp", None) is not None:
        return True
    return (getattr(corr, "cap", None) is not None and corr.cap._este
            and bool(v.principal) and not v.nivel)


def rechazo_corrector(procesados: torch.Tensor, cu: torch.Tensor, vocab: int,
                      req_state: torch.Tensor, paso: torch.Tensor,
                      h_lo: int | None = None, h_hi: int | None = None) -> None:
    if _vivo is not None:
        _vivo._rechazo_corrector(procesados[:, :vocab], cu, req_state, paso,
                                 h_lo=h_lo, h_hi=h_hi)


def limpiar_h_target() -> None:
    if _vivo is not None:
        _vivo._ult_h_target = None


def verificado(runner, input_batch, sampler_output) -> None:
    # antes de ``postprocess_sampled``: sin lo muestreado en este paso
    todos = getattr(runner.req_states, "all_token_ids", None)
    total = getattr(runner.req_states, "total_len", None)
    de(runner).verificado(input_batch, sampler_output.sampled_token_ids,
                          sampler_output.num_sampled,
                          runner.req_states.req_id_to_index,
                          getattr(runner.req_states, "draft_tokens", None),
                          getattr(todos, "gpu", None), getattr(total, "gpu", None))


def armar(runner) -> None:
    de(runner).armar()


def propuesto(runner, input_batch) -> None:
    muestreo = getattr(runner, "sampler", None)
    pen = getattr(muestreo, "penalties_state", None)
    temp = getattr(getattr(muestreo, "sampling_states", None), "temperature", None)
    de(runner).propuesto(input_batch, runner.req_states.req_id_to_index, pen,
                         getattr(temp, "gpu", None))


def estadisticas(runner) -> VivoStats | None:
    return de(runner).estadisticas()


def al_salir(runner):
    """Para ``AsyncOutput.al_salir``: pone ``vivo_stats`` en la salida cuando ya se
    copio (hilo de la salida; nunca rompe la entrega)."""
    v = de(runner)

    def poner(salida) -> None:
        try:
            salida.vivo_stats = v.estadisticas()
        except Exception as e:  # noqa: BLE001
            log.warning("[Q4 VIVO] estadisticas: %s: %s", type(e).__name__, e)

    return poner


def orden(worker, orden_: dict) -> dict:
    """``Worker.vivo_orden``: ``estado``, ``captura``, las de ``ORDENES_TABLAS`` y
    ``deshacer``."""
    runner = getattr(worker, "model_runner", worker)
    v = de(runner)
    tipo = orden_.get("tipo")
    if tipo == "estado":
        return v.estado()
    if tipo == "captura":
        return v.captura(orden_.get("accion", ""), orden_.get("nivel"))
    if tipo in ORDENES_TABLAS:
        return v.aplicar(orden_)
    if tipo == "deshacer":
        return v.deshacer(orden_.get("id"))
    if tipo == "corrector":
        if v.corr is None:
            return {"rango": v.rango, "rechazo": "corrector: la capa no esta "
                    "instalada (VLLM_Q4_VIVO_CORRECTOR)"}
        return {"rango": v.rango, **v.corr.orden(orden_)}
    if tipo == "cabeza":
        if v.cabeza is None:
            return {"rango": v.rango, "rechazo": "cabeza: la capa no esta instalada "
                    "(VLLM_Q4_VIVO_CABEZA)"}
        v.capa_combinada()
        return {"rango": v.rango, **v.cabeza.orden(orden_)}
    if tipo == "tabla":
        if v.tabla is None:
            return {"rango": v.rango, "rechazo": "tabla: no esta instalada "
                    "(VLLM_Q4_VIVO_TABLA)"}
        v.capa_combinada()
        return {"rango": v.rango, **v.tabla.orden(orden_)}
    raise ValueError(f"orden {tipo!r}: van estado, captura, deshacer y "
                     f"{', '.join(ORDENES_TABLAS)}")
