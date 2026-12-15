# SPDX-License-Identifier: Apache-2.0
"""Estado del borrador vivo en el worker y lo que A1 controla: tramo, grupo,
metricas y captura (iniciar, parar, rotar). Las ordenes de A2 (temperatura,
ranura, alfa) se suman aca.

Tensores por pedido (``[max_num_reqs + 1]``, indexados por la ranura del pedido,
``req_state``; la ultima ranura es de descarte para las filas sin pedido). Viven en
la placa en los dos rangos, son buffers de direccion fija y se escriben fuera de los
grafos, entre pasos:

* ``tramo_req`` int32: tramo del pedido (``tramo.py``), actualizado despues de cada
  verificacion con los tokens aceptados.
* ``grupo_req`` int32: 0 vivo, 1 control (``VLLM_Q4_VIVO_CONTROL`` por ciento, por
  el hash del id externo). Fijo desde que entra el pedido. **A2 lo lee** para
  forzar alfa = 0 y tau = 1 en el grupo de control.
* ``ranura_req`` int32, ``alfa_req`` float32, ``tau_req`` ``[.., P]`` float32: los
  llena A2 (en A1 quedan en 0, 0 y 1, y se reponen a eso al entrar cada pedido). La
  captura ya los lee de aca para ``meta.npy`` (``ranura``, ``alfa``, ``tau``).

Enganches (todos detras de ``ACTIVO``, una constante leida al importar; apagado no
se llama nada):

* ``ModelRunner.add_requests`` -> ``agregar`` (tramo inicial, grupo, indice local
  del pedido, parametros de muestreo).
* ``ModelRunner.finish_requests`` -> ``quitar`` (propuestas sin verificar: cortadas).
* ``ModelRunner.sample`` despues de ``compute_logits`` -> ``logits`` (16 mayores,
  solo rango 0 y con captura).
* ``ModelRunner.sample_tokens`` despues de ``sample`` -> ``verificado`` (metricas,
  union y actualizacion del tramo) y despues de ``propose`` -> ``propuesto``
  (copias de la propuesta y, en nivel 2, de la salida del ``fc``).
* ``ModelRunnerOutput.vivo_stats`` <- ``estadisticas()`` (rango 0).
* ``Worker.vivo_orden`` -> ``orden`` (``collective_rpc`` desde las rutas).
* ``DFlash2Speculator`` -> ``preparar_borrador``, ``copiar_estado`` y
  ``copiar_puntajes`` (buffers de direccion fija escritos dentro del grafo).
"""

from __future__ import annotations

import atexit
import threading
import time

import numpy as np
import torch

from vllm.idiotsavant.vivo import captura, corrida, opciones, tramo
from vllm.idiotsavant.vivo.metricas import Acumulador, VivoStats
from vllm.logger import init_logger

log = init_logger(__name__)

ACTIVO = opciones.activo()

K = opciones.CANDIDATOS
# Columnas de ``muestreo_np``.
MUESTREO = ("temp", "top_k", "top_p", "min_p", "rep", "frec", "pres")
# Ranuras de cada anillo de copias.
RANURAS_COPIA = 16
RANURAS_FC = 4
FC_FILAS_MAX = 8192


# --- dentro del borrador (DFlash2Speculator) -------------------------------------


def preparar_borrador(spec) -> None:
    """Buffers de direccion fija para sacar del grafo el estado final y los
    puntajes. Los crea ``DFlash2Speculator.__init__`` (antes de grabar grafos)."""
    n, p, k = spec.max_num_reqs, spec.num_speculative_steps, spec.selector_top_k
    if not 1 <= p <= opciones.POSICIONES_MAX or k != K:
        raise RuntimeError(
            f"VLLM_Q4_VIVO: la captura admite de 1 a {opciones.POSICIONES_MAX} "
            f"posiciones y {K} candidatos; el borrador tiene {p} y {k}")
    dev = spec.device
    spec._q4_vivo = {
        "h5": torch.zeros(n, p, spec.hidden_size, dtype=torch.bfloat16, device=dev),
        "cand": torch.zeros(n, p, K, dtype=torch.int32, device=dev),
        "unario": torch.zeros(n, p, K, dtype=torch.float16, device=dev),
        "pares": torch.zeros(n, p, K, K, dtype=torch.float16, device=dev),
    }


def copiar_estado(spec, h: torch.Tensor, num_reqs: int) -> None:
    """``h`` ``[num_reqs, P, H]``: el estado final ANTES del adaptador de A2."""
    spec._q4_vivo["h5"][:num_reqs].copy_(h)


def copiar_puntajes(spec, cand: torch.Tensor, unario: torch.Tensor,
                    pares: torch.Tensor, num_reqs: int) -> None:
    """Candidatos, puntajes unarios y por pares (los que lee el recorrido)."""
    b = spec._q4_vivo
    p = b["cand"].shape[1]
    b["cand"][:num_reqs].copy_(cand.reshape(num_reqs, p, K))
    b["unario"][:num_reqs].copy_(unario.reshape(num_reqs, p, K))
    b["pares"][:num_reqs].copy_(pares.reshape(num_reqs, p, K, K))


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
        self.ranura_req = torch.zeros(n, dtype=torch.int32, device=device)
        self.alfa_req = torch.zeros(n, dtype=torch.float32, device=device)
        self.tau_req = torch.ones(n, P, dtype=torch.float32, device=device)
        self.grupo_np = np.zeros(n, np.int32)
        self.pedido_np = np.full(n, -1, np.int32)
        self.muestreo_np = np.zeros((n, len(MUESTREO)), np.float32)
        self.paso = 0
        self.nivel = 0
        self.acum = Acumulador()
        self.copias = captura.Copias(en_placa=device.type == "cuda")
        self.escritor: captura.Escritor | None = None
        self.union = captura.Union(self._descartar)
        self.capturas: list[dict] = []
        self._top: tuple[torch.Tensor, torch.Tensor] | None = None
        self._verif_paso: dict[int, dict] = {}
        self._descartes_sin_escritor: dict[str, int] = {}
        # Cuentas por pedido que esperan saber si el planificador las uso: con la
        # planificacion asincrona, el paso que ya estaba en vuelo cuando el pedido
        # termino se verifica aca pero el planificador lo descarta (no entra en
        # vllm:spec_decode_*). Ese paso es el ultimo del pedido antes de que llegue
        # en ``finished_req_ids``: se cuenta recien con el siguiente del mismo pedido
        # y se tira si el pedido termina antes.
        self._pendiente: dict[str, tuple[int, tuple]] = {}
        self._fin: dict[str, int] = {}
        sched = getattr(vllm_config, "scheduler_config", None)
        self.asincrono = bool(getattr(sched, "async_scheduling", False))
        self.tirados = 0
        self.sin_muestra = 0
        # Cierre de la captura (desde el arranque): propuestas copiadas, perdidas
        # antes de la union (anillo, pedido ya terminado) y verificaciones sin su
        # propuesta guardada (la primera despues de iniciar).
        self.cierre = {"lanzadas": 0, "anillo": 0, "cortado_antes": 0,
                       "verif_sin_propuesta": 0}
        # La cosecha corre en el hilo del paso y en el de la salida
        # (``AsyncOutput.get_output``): las dos bajo este candado.
        self._candado = threading.RLock()
        self.inicio = time.time()
        if self.principal:
            mr = max_num_reqs
            self.copias.anillo("verif", {
                "tramo": ((mr,), torch.int32), "ns": ((mr,), torch.int32),
                "smp": ((mr, self.NV), torch.int32),
                "obj_ids": ((mr * self.NV, K), torch.int32),
                "obj_logits": ((mr * self.NV, K), torch.float32),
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
        if self.escritor is not None:
            self.escritor.descartar(motivo, n)
        else:
            d = self._descartes_sin_escritor
            d[motivo] = d.get(motivo, 0) + n

    def oculto(self) -> int:
        return int(self.spec.hidden_size) if self.spec is not None else 0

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
        g = opciones.grupo(opciones.id_externo(req_id), self.por_ciento)
        self.tramo_req[req_index] = t
        self.grupo_req[req_index] = g
        self.ranura_req[req_index] = 0
        self.alfa_req[req_index] = 0.0
        self.tau_req[req_index] = 1.0
        self.grupo_np[req_index] = g
        sp = sampling_params
        extra = getattr(sp, "extra_args", None) or {}
        self.pedido_np[req_index] = int(extra.get(opciones.CLAVE_PEDIDO, -1))
        if sp is not None:
            self.muestreo_np[req_index] = (
                sp.temperature, sp.top_k, sp.top_p, sp.min_p,
                sp.repetition_penalty, sp.frequency_penalty, sp.presence_penalty)

    def quitar(self, req_id: str) -> None:
        if not self.principal:
            return
        with self._candado:
            self.union.cortar(req_id)
            # este aviso llega al empezar el paso self.paso + 1: el paso self.paso
            # del pedido (si lo hubo) estaba en vuelo y el planificador lo tiro
            p = self._pendiente.pop(req_id, None)
            if p is None:
                self._fin[req_id] = self.paso
            else:
                self._resolver(req_id, p, self.paso)
            if len(self._fin) > 4 * self.max_num_reqs + 64:
                for k in list(self._fin)[:len(self._fin) // 2]:
                    del self._fin[k]

    def _resolver(self, req_id: str, p: tuple[int, tuple], ultimo: int) -> None:
        """La cuenta ``p`` (paso, valores) de un pedido que termino cuando el ultimo
        paso ejecutado era ``ultimo``."""
        paso, valores = p
        if self.asincrono and paso >= ultimo:
            self.tirados += 1
            return
        self.acum.paso(*valores)

    def _contar(self, req_id: str, paso: int, valores: tuple) -> None:
        if not self.asincrono:
            self.acum.paso(*valores)
            return
        fin = self._fin.get(req_id)
        if fin is not None:
            self._resolver(req_id, (paso, valores), fin)
            return
        previo = self._pendiente.get(req_id)
        if previo is not None:
            self.acum.paso(*previo[1])
        self._pendiente[req_id] = (paso, valores)

    def logits(self, logits: torch.Tensor) -> None:
        if self.principal and self.nivel:
            vals, ids = torch.topk(logits, K, dim=-1)
            self._top = (ids.to(torch.int32), vals.to(torch.float32))

    def verificado(self, input_batch, sampled: torch.Tensor,
                   num_sampled: torch.Tensor, vivos) -> None:
        n = input_batch.num_reqs
        if n == 0:
            return
        self.paso += 1
        idx = input_batch.idx_mapping[:n]
        cols = min(sampled.shape[1], self.NV)
        smp = sampled[:n, :cols]
        ns = num_sampled[:n]
        if self.principal:
            seguro = torch.where(idx >= 0, idx, self.max_num_reqs).to(torch.int64)
            fuentes = {"tramo": self.tramo_req[seguro], "ns": ns.to(torch.int32),
                       "smp": smp.to(torch.int32)}
            top, self._top = self._top, None
            if top is not None:
                fuentes["obj_ids"], fuentes["obj_logits"] = top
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
                if not self.copias.lanzar("verif", fuentes, info):
                    self._descartar("anillo", 1)
        tramo.actualizar(self.tramo_req, idx, smp, ns)
        if self.principal:
            self.cosechar(vivos)

    def propuesto(self, input_batch, vivos) -> None:
        n = input_batch.num_reqs
        if not (self.principal and self.nivel) or n == 0 or self.spec is None:
            return
        spec = self.spec
        b = spec._q4_vivo
        idx = input_batch.idx_mapping[:n]
        seguro = torch.where(idx >= 0, idx, self.max_num_reqs).to(torch.int64)
        fuentes = {
            "h5": b["h5"][:n].view(torch.int16), "cand": b["cand"][:n],
            "unario": b["unario"][:n], "pares": b["pares"][:n],
            "punt": spec._selector_scores[:n],
            "borr": spec.draft_tokens[:n].to(torch.int32),
            "tramo": self.tramo_req[seguro], "ranura": self.ranura_req[seguro],
            "alfa": self.alfa_req[seguro], "tau": self.tau_req[seguro],
        }
        info = {"req_ids": list(input_batch.req_ids[:n]),
                "idx": np.asarray(input_batch.idx_mapping_np[:n]).copy(),
                "paso": self.paso, "t_ns": time.time_ns()}
        with self._candado:
            self.cierre["lanzadas"] += n
            if not self.copias.lanzar("prop", fuentes, info):
                self.cierre["anillo"] += n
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
                    self._descartar("anillo", 1)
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
        filas = []
        draft, cu = info["draft"], info["cu"]
        for i, rid in enumerate(info["req_ids"]):
            n_prop = int(draft[i])
            ns = int(a["ns"][i])
            g = int(self.grupo_np[info["idx"][i]])
            if ns == 0:
                # Sin tokens muestreados (pedido descartado en este paso): el
                # planificador no cuenta esos borradores (``update_from_output``
                # pide ``generated_token_ids``) y tampoco es una verificacion.
                self.sin_muestra += int(n_prop > 0)
                n_prop = 0
            n_acept = max(0, min(ns - 1, n_prop)) if n_prop > 0 else 0
            self._contar(rid, info["paso"],
                         (int(a["tramo"][i]), g, n_prop, n_acept, ns))
            if self.nivel and n_prop > 0:
                prop = self.union.verificar(rid)
                if prop is None:
                    self.cierre["verif_sin_propuesta"] += 1
                    continue
                if "obj_ids" in a:
                    oi = a["obj_ids"][cu[i]:cu[i + 1]]
                    ol = a["obj_logits"][cu[i]:cu[i + 1]]
                else:
                    oi = np.full((0, K), -1, np.int32)
                    ol = np.full((0, K), -np.inf, np.float32)
                filas.append(captura.unir(prop, n_prop, ns, a["smp"][i], oi, ol))
        if self.nivel >= 2:
            self._verif_paso[info["paso"]] = {
                "draft": draft, "ns": a["ns"].copy(), "qsl": info["qsl"],
                "computados": info["computados"], "req_ids": info["req_ids"]}
            for p in [p for p in self._verif_paso if p < info["paso"] - 8]:
                del self._verif_paso[p]
        if filas and self.escritor is not None:
            self.escritor.poner(captura.juntar(filas), len(filas))

    def _cosechar_prop(self, a: dict, info: dict) -> None:
        vivos = self._vivos
        for i, rid in enumerate(info["req_ids"]):
            if vivos is not None and rid not in vivos:
                self.cierre["cortado_antes"] += 1
                self._descartar("cortado", 1)
                continue
            r = int(info["idx"][i])
            m = self.muestreo_np[r]
            fila = {
                "h5": a["h5"][i].copy(), "cand": a["cand"][i].copy(),
                "unario": a["unario"][i].copy(), "pares": a["pares"][i].copy(),
                "punt": a["punt"][i].copy(), "borr": a["borr"][i].copy(),
                "t_ns": info["t_ns"], "paso": info["paso"],
                "pedido": int(self.pedido_np[r]), "tramo": int(a["tramo"][i]),
                "grupo": int(self.grupo_np[r]), "ranura": int(a["ranura"][i]),
                "alfa": float(a["alfa"][i]), "tau": a["tau"][i].copy(),
                **{k: m[j] for j, k in enumerate(MUESTREO)},
            }
            self.union.propuesta(rid, info["paso"], fila)

    def _cosechar_fc(self, a: dict, info: dict) -> None:
        v = self._verif_paso.pop(info["paso"], None)
        if v is None or self.escritor is None:
            self._descartar("sin_verificacion", 1)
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

    # --- metricas ----------------------------------------------------------------
    def estadisticas(self) -> VivoStats | None:
        """Lo llama ``AsyncOutput.get_output`` (hilo de la salida) cuando las copias
        del paso ya terminaron: cosecha la verificacion de ese mismo paso, asi el
        ultimo paso antes de quedar ocioso tambien llega a /metrics."""
        if not self.principal:
            return None
        with self._candado:
            self.cosechar()
            return self._estadisticas()

    def _estadisticas(self) -> VivoStats | None:
        if self.escritor is not None:
            f, b, d = self.escritor.tomar_cuentas()
            self.acum.captura(f, b, d)
            cola = self.escritor.en_cola()
        else:
            cola = 0
        if self._descartes_sin_escritor:
            self.acum.captura(descartes=self._descartes_sin_escritor)
            self._descartes_sin_escritor = {}
        return self.acum.tomar(cola, self.nivel)

    # --- ordenes ------------------------------------------------------------------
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
            o = self.oculto()
            mr, P = self.max_num_reqs, self.P
            self.copias.anillo("prop", {
                "h5": ((mr, P, o), torch.int16), "cand": ((mr, P, K), torch.int32),
                "unario": ((mr, P, K), torch.float16),
                "pares": ((mr, P, K, K), torch.float16),
                "punt": ((mr, P, K), torch.float32), "borr": ((mr, P), torch.int32),
                "tramo": ((mr,), torch.int32), "ranura": ((mr,), torch.int32),
                "alfa": ((mr,), torch.float32), "tau": ((mr, P), torch.float32),
            }, RANURAS_COPIA)
            if nivel >= 2:
                filas = min(int(self.spec.max_num_tokens), FC_FILAS_MAX)
                self.copias.anillo("fc", {"fc": ((filas, o), torch.int16)},
                                   RANURAS_FC)
            if self.escritor is None:
                self.escritor = captura.Escritor(corrida.carpeta(), o, P)
                self.capturas.append({"inicio": time.time(), "fin": None,
                                      "nivel": nivel})
            elif self.capturas:
                self.capturas[-1].setdefault("cambios", []).append(
                    {"t": time.time(), "nivel": nivel})
            self.nivel = nivel
        elif accion == "parar":
            self.nivel = 0
            self.union.vaciar()
            if self.escritor is not None:
                self.escritor.parar(esperar=0.0)
                self.escritor = None
            if self.capturas and self.capturas[-1]["fin"] is None:
                self.capturas[-1]["fin"] = time.time()
        elif accion == "rotar":
            if self.escritor is not None:
                self.escritor.rotar()
        else:
            raise ValueError(f"accion {accion!r}: va iniciar, parar o rotar")
        self.escribir_ficha()
        return {"rango": self.rango, "antes": antes, "despues": {"nivel": self.nivel}}

    def _cierre(self) -> dict:
        """Las cuentas de la captura desde el arranque y si cierran:
        ``lanzadas = anillo + cortado_antes + recibidas`` (propuestas copiadas: se
        pierden antes de la union o llegan a ella) y ``recibidas = unidas +
        sin_verificacion + cortado + vencido + esperando`` (la union). Las unidas son
        filas que van al escritor (que suma sus descartes cola/disco/error). Con
        copias todavia en vuelo no cierra: leerlo con la captura parada."""
        with self._candado:
            self.cosechar()
            c = {**self.cierre, **self.union.cuentas, "esperando": len(self.union)}
        c["cierra"] = (
            c["lanzadas"] == c["anillo"] + c["cortado_antes"] + c["recibidas"]
            and c["recibidas"] == c["unidas"] + c["sin_verificacion"] + c["cortado"]
            + c["vencido"] + c["esperando"])
        return c

    def estado(self) -> dict:
        nt = len(opciones.TRAMOS)
        return {
            "rango": self.rango,
            "tramos": list(opciones.TRAMOS),
            "grupos": list(opciones.GRUPOS),
            "control_por_ciento": self.por_ciento,
            # A1: sin adaptador ni temperatura (A2 los llena)
            "posiciones": self.P,
            "tau_tramo": [[1.0] * self.P for _ in range(nt)],
            "alfa_tramo": [0.0] * nt,
            "ranura_tramo": [0] * nt,
            "version_ranura": [0] * opciones.RANURAS,
            "pasos": self.paso,
            "planificacion": "asincrona" if self.asincrono else "sincrona",
            # pasos ya en vuelo al terminar el pedido: el planificador los tira y
            # aca tampoco se cuentan
            "pasos_tirados": self.tirados,
            # verificaciones sin tokens muestreados: el planificador no las cuenta
            "pasos_sin_muestra": self.sin_muestra,
            "cierre": self._cierre(),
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


def quitar(runner, req_ids) -> None:
    v = de(runner)
    for r in req_ids:
        v.quitar(r)


def logits(runner, logits_: torch.Tensor) -> None:
    de(runner).logits(logits_)


def verificado(runner, input_batch, sampler_output) -> None:
    de(runner).verificado(input_batch, sampler_output.sampled_token_ids,
                          sampler_output.num_sampled,
                          runner.req_states.req_id_to_index)


def propuesto(runner, input_batch) -> None:
    de(runner).propuesto(input_batch, runner.req_states.req_id_to_index)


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
    """``Worker.vivo_orden``: las ordenes de A1 (``estado`` y ``captura``)."""
    runner = getattr(worker, "model_runner", worker)
    v = de(runner)
    tipo = orden_.get("tipo")
    if tipo == "estado":
        return v.estado()
    if tipo == "captura":
        return v.captura(orden_.get("accion", ""), orden_.get("nivel"))
    raise ValueError(f"orden {tipo!r}: en A1 van estado y captura")
