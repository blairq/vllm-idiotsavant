# SPDX-License-Identifier: Apache-2.0
"""Capa correctora del borrador en vivo (DFlash2-plus; ``VLLM_Q4_VIVO_CORRECTOR``).

Formato (senales, normalizacion, pesos, captura) en ``corrector_formato.py``;
kernels en ``corrector_kernels.py``; aca el estado, la referencia en torch de cada
kernel (la que corre en la CPU), las ranuras de pesos, la orden ``corrector`` y la
captura liviana para entrenar en vivo.

* En el paso (``aplicar``, dentro del grafo, desde el envoltorio del Qwen4
  ``borrador_muestreo_q4._sample_path``): ``out = pares + tau_j T clip(g, -G, G)``
  en float32, que es lo que recorre el recorrido. Con la ranura 0 en servicio (la
  de arranque: ceros) ``out`` es ``pares`` convertido, los mismos valores. Las
  senales y g se calculan igual (tambien con la ranura 0) para la captura.
* Despues de verificar (``anotar``, los dos rangos): la tabla de n-gramas de cada
  pedido (todo lo emitido, especiales incluidos).
* Captura liviana (solo el rango 0): ``propuesto`` escribe lo de la propuesta (la
  fila que recorrio el recorrido en cada j) en la fila siguiente de un bloque en la
  placa, ``rechazo`` la log p del Qwen4 en los 16 de cada posicion verificada y
  ``verificado`` lo emitido, todo placa a placa; al llenarse el bloque se copia
  entero a la memoria fijada (una copia por bloque) y un hilo escribe los
  fragmentos (``corrector_formato.escribir_fragmento``) y rota con el tope de disco.

Orden ``corrector`` (``POST /vivo/corrector``, los dos rangos, en el mismo hueco
entre pasos, como las demas ordenes del vivo): ``{"accion": "cargar", "pesos",
"version", "archivo", "sha256", "usar"?, "prueba"?}``, ``{"accion": "usar",
"ranura"}``, ``{"accion": "tope", "tope"}`` y ``{"accion": "descartado",
"version", "prueba"}``. ``prueba``: ``{"nueva", "anterior", "filas", "margen"}``
(aceptacion esperada sobre filas apartadas).

Cambio sin pausas: tres ranuras de direccion fija (0: ceros; 1 y 2 de trabajo)
que el grafo lee siempre; la carga escribe en la de trabajo que NO esta en
servicio (los pesos, < 4 KB, viajan en la orden ya validados por la API: el worker
no lee disco ni calcula sumas, copia cuatro tensores chicos) y poner en servicio
es cambiar un entero (``uso``). Nada se recaptura ni se recompila, no se espera a
que terminen los pedidos (el rechazo lee la q del paso: exacto a mitad de un
pedido) y volver atras es ``usar`` la otra ranura, sin recargar.
"""

from __future__ import annotations

import collections
import itertools
import queue
import shutil
import zlib
import threading
import time

import numpy as np
import torch

from vllm.idiotsavant.vivo import corrector_formato as F
from vllm.idiotsavant.vivo import opciones
from vllm.logger import init_logger

log = init_logger(__name__)

K, P, D, NT, ENT = F.K, F.P, F.D, F.NT, F.ENTRADA
FA = 4         # filas [K] de senales_pos_kernel a senales_prev_kernel (las de
               # corrector_kernels.FA)
HIST = 8
SONDEO = 8
MUL = 1099511628211
C1 = -7046029254386353131
C2 = -4658895280553007687
C3 = -7723592293110705685
RANURAS = 3          # 0: ceros (g = 0); 1 y 2: de trabajo
BLOQUE = 2048        # filas de cada uno de los dos bloques de la captura en la placa
CIERRE_S = 60.0      # un bloque con filas se cierra a lo sumo a este tiempo
_FIN = object()      # en la cola del escritor: vuelca lo pendiente y termina
_VOLCAR = object()   # en la cola del escritor (con un Event o None): lo pendiente
# ``volcar`` sin espera: sin una propuesta en este tiempo el engine esta quieto y el
# bloque abierto se cierra en la orden (no queda nada por verificar)
QUIETO_S = 1.0
KD_P = 1 << (K * D - 1).bit_length()   # x de una posicion (K * D) en un bloque
NPART = 16           # tramos del vocabulario del log sum exp de la captura
HISTORIA_SERVICIO = 8  # versiones que entraron en servicio en ``capa_historia``
# campos de ``meta`` que vienen de la placa (float32 en ``pend_meta``)
META_PLACA = ("temp", "rep", "frec", "pres", "min_p", "top_k", "top_p", "tope")


# --- referencia en torch del hash (int64 con vuelta) -------------------------------
def _i64(x) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.int64)


def mezcla(h: torch.Tensor, n) -> torch.Tensor:
    z = h + (_i64(n) + 1) * C1
    z = (z ^ (z >> 30)) * C2
    z = (z ^ (z >> 27)) * C3
    z = z ^ (z >> 31)
    return z | 1


def buscar(nkey: torch.Tensor, ncnt: torch.Tensor, clave: torch.Tensor
           ) -> tuple[torch.Tensor, torch.Tensor]:
    """(esta, conteo) de cada clave en la tabla [NL] de un pedido."""
    nl = nkey.shape[0]
    b0 = (clave ^ (clave >> 33)) & (nl - 1)
    esta = torch.zeros_like(clave, dtype=torch.bool)
    cnt = torch.zeros_like(clave, dtype=torch.int32)
    alto = torch.zeros_like(esta)
    for i in range(SONDEO):
        b = (b0 + i) & (nl - 1)
        kk = nkey[b]
        hit = (kk == clave) & ~alto
        cnt = torch.where(hit, ncnt[b], cnt)
        esta |= hit
        alto |= hit | (kk == 0)
    return esta, cnt


class Corrector:
    def __init__(self, max_num_reqs: int, P_: int, device: torch.device,
                 cfg: dict, mem, principal: bool, H: int = 0,
                 rango: int = 0) -> None:
        if P_ != P:
            raise ValueError(f"VLLM_Q4_VIVO_CORRECTOR: el formato es de {P} "
                             f"posiciones; el borrador tiene {P_}")
        filas = max_num_reqs + 1
        dev = torch.device(device)
        # la cola del Qwen4 (qw_prev, qw_prev_hay, qw_top): va con la capa, en
        # todos los rangos
        from vllm.idiotsavant.vivo.qwprev import QwPrev

        self.qwp = QwPrev(max_num_reqs, dev, rango=rango)
        self.mem = mem
        self.max_num_reqs = max_num_reqs
        self.NL = int(cfg["largo_n"])
        # oculta maxima de las ranuras: una capa mas chica va rellenada con ceros
        self.OC = OC = int(cfg.get("oculta", 64))
        # estado del DFlash2 (formato 2): E maximo de r_j; 0 = apagado
        self.DE = DE = int(cfg.get("estado", 0))
        self.H = int(H)
        if DE and self.H <= 0:
            raise ValueError("VLLM_Q4_VIVO_CORRECTOR_ESTADO: sin el tamano del "
                             "estado del borrador")
        self.ENT = ENT + DE
        if principal:
            log.info("[Q4 VIVO] corrector: senales version %d, %d senales por "
                     "candidato, entrada de la capa %d (%d senales + %d tramos + "
                     "%d posiciones + estado %d)", F.SENALES_VERSION, D, self.ENT, D,
                     NT, P, DE)
        self.disco_gb = float(cfg["disco_gb"])
        self.kernels = dev.type == "cuda"
        self.principal = principal
        mem.para_corrector = True
        # tabla de n-gramas y ultimos tokens por pedido
        self.nkey = torch.zeros(filas, self.NL, dtype=torch.int64, device=dev)
        self.ncnt = torch.zeros(filas, self.NL, dtype=torch.int32, device=dev)
        self.hist = torch.zeros(filas, HIST, dtype=torch.int32, device=dev)
        self.nh = torch.zeros(filas, dtype=torch.int32, device=dev)
        self.desbordes = torch.zeros(1, dtype=torch.int64, device=dev)
        # ranuras de pesos (la 0: ceros, g = 0)
        R = RANURAS
        self.W1 = torch.zeros(R, OC, self.ENT, dtype=torch.float32, device=dev)
        # r_j = relu(A h_j + a) (formato 2); con el estado apagado, de relleno
        self.A = torch.zeros(R, max(DE, 1), max(self.H, 1) if DE else 1,
                             dtype=torch.float32, device=dev)
        self.a = torch.zeros(R, max(DE, 1), dtype=torch.float32, device=dev)
        self.b1 = torch.zeros(R, OC, dtype=torch.float32, device=dev)
        self.w2 = torch.zeros(R, OC, dtype=torch.float32, device=dev)
        self.b2 = torch.zeros(R, dtype=torch.float32, device=dev)
        self.uso = torch.zeros(1, dtype=torch.int32, device=dev)
        self.tope_t = torch.tensor([float(cfg["tope"])], dtype=torch.float32,
                                   device=dev)
        self.tope = float(cfg["tope"])
        # orden medir (solo para medir el costo de cada parte; todo prendido por
        # defecto): apag != 0 saltea las senales y la MLP en el grafo
        self.apag = torch.zeros(1, dtype=torch.int32, device=dev)
        self.medir = {"senales": True, "anotar": True, "captura": True, "cada": 1}
        self.usar = 0
        self.ranuras: dict[int, dict] = {0: {"version": 0, "archivo": "",
                                             "sha256": "", "prueba": None,
                                             "ranura": 0}}
        self.cargados = 0
        self.descartados = 0
        self.tabla = None                  # tabla R2 (``control.Vivo``)
        self.historia: list[dict] = []     # cargas y descartes (los ultimos 64)
        # por version: [aceptadas, rechazadas] desde que se uso, en la placa (sin
        # sincronizar al cambiar; ``resumen`` las lee)
        self._acum: dict[int, torch.Tensor] = {}
        self._base: torch.Tensor | None = None
        # versiones que entraron en servicio (la 0 desde el arranque), una entrada
        # por version, de la mas vieja a la de ahora: hora de la ultima entrada
        self.servicio: dict[int, float] = {0: time.time()}
        # la carga pasa por memoria fijada y se copia sin esperar; antes de volver a
        # escribirla se espera la copia anterior
        n_st = OC * self.ENT + 2 * OC + 1 + (DE * self.H + DE if DE else 0)
        self._stage = torch.zeros(n_st, dtype=torch.float32,
                                  pin_memory=dev.type == "cuda")
        self._ev_carga = None
        # tiempos de los pasos (host, al verificar) y los cambios de ranura: para
        # medir que el cambio no frena el paso (``cambios`` de ``resumen``)
        self.pasos_ns: collections.deque = collections.deque(maxlen=8192)
        self.n_pasos = 0
        self.cambios: collections.deque = collections.deque(maxlen=64)
        # salida del paso (por fila del lote; dentro del grafo)
        n = max_num_reqs
        self.out = torch.zeros(n, P, K, K, dtype=torch.float32, device=dev)
        self.x = torch.zeros(n, P, K, K, D, dtype=torch.float16, device=dev)
        self.g = torch.zeros(n, P, K, K, dtype=torch.float16, device=dev)
        self.r = torch.zeros(n, P, max(DE, 1), dtype=torch.float32, device=dev)
        # la matriz de puntajes del paso en float32 sin g (la captura lee de aca la
        # fila recorrida, en la precision que leyo el recorrido)
        self.s_srv = torch.zeros(n, P, K, K, dtype=torch.float32, device=dev)
        # de senales_pos_kernel a senales_prev_kernel (corrector_kernels.FA)
        self.fa = torch.zeros(n, P, FA, K, dtype=torch.float32, device=dev)
        self.ha = torch.zeros(n, P, self.OC, dtype=torch.float32, device=dev)
        self.cap = CapturaLiviana(self, filas, dev) if principal else None
        self._base = self._sumas()     # la version 0 cuenta desde el arranque

    # --- por pedido ------------------------------------------------------------------
    def reiniciar(self, r: int, generados=()) -> None:
        """Ranura ``r`` vacia; ``generados``: lo ya emitido por el pedido (vuelta
        de un desalojo), que se vuelve a anotar en la tabla de n-gramas."""
        self.nkey[r] = 0
        self.ncnt[r] = 0
        self.hist[r] = 0
        self.nh[r] = 0
        self.qwp.entrar(r)
        gen = [int(x) for x in generados]
        if gen:
            dev = self.nkey.device
            self.anotar(torch.tensor([r], dtype=torch.int32, device=dev),
                        torch.tensor([gen], dtype=torch.int32, device=dev),
                        torch.tensor([len(gen)], dtype=torch.int32, device=dev))
        if self.cap is not None:
            self.cap.reiniciar(r)

    def anotar(self, idx: torch.Tensor, smp: torch.Tensor, ns: torch.Tensor) -> None:
        """Lo emitido de cada fila entra a la tabla de n-gramas de su pedido."""
        n = idx.shape[0]
        if n == 0 or not self.medir["anotar"]:
            return
        if not self.kernels:
            self._anotar_ref(idx, smp, ns)
            return
        from vllm.idiotsavant.vivo.corrector_kernels import ngramas_kernel

        smp = smp[:n]
        if smp.stride(1) != 1:
            smp = smp.contiguous()
        ngramas_kernel[(n,)](idx, smp, smp.stride(0), ns, self.nkey, self.ncnt,
                             self.hist, self.nh, self.desbordes, self.NL,
                             smp.shape[1], num_warps=1)

    def _anotar_ref(self, idx, smp, ns) -> None:
        for i, r in enumerate(idx.tolist()):
            if r < 0:
                continue
            hist = self.hist[r].to(torch.int64).tolist()
            nh = int(self.nh[r])
            for j in range(int(ns[i])):
                tok = int(smp[i, j])
                a = _i64(0)
                pw = _i64(1)
                for n_ in range(1, min(nh, HIST) + 1):
                    pw = pw * MUL
                    a = a + _i64(hist[n_ - 1] + 1) * pw
                    clave = mezcla(a + tok + 1, n_)
                    if not self._insertar(r, clave):
                        self.desbordes += 1
                hist = [tok] + hist[:-1]
                nh = min(nh + 1, HIST)
            self.hist[r] = torch.tensor(hist, dtype=torch.int32)
            self.nh[r] = nh

    def _insertar(self, r: int, clave: torch.Tensor) -> bool:
        b0 = int((clave ^ (clave >> 33)) & (self.NL - 1))
        for s in range(SONDEO):
            b = (b0 + s) & (self.NL - 1)
            kk = int(self.nkey[r, b])
            if kk == int(clave):
                self.ncnt[r, b] += 1
                return True
            if kk == 0:
                self.nkey[r, b] = clave
                self.ncnt[r, b] = 1
                return True
        return False

    # --- en el paso (dentro del grafo) ------------------------------------------------
    def aplicar(self, spec, vivo, candidate_ids: torch.Tensor, scores: torch.Tensor,
                num_reqs: int) -> torch.Tensor:
        """La matriz que recorre el recorrido (float32) con g sumada."""
        mem = self.mem
        cand = candidate_ids.reshape(num_reqs, P, K)
        pares = scores.reshape(num_reqs, P, K, K)
        if pares.stride(-1) != 1 or not pares.is_contiguous():
            pares = pares.contiguous()
        ancla = spec.input_buffers.input_ids[spec._anchor_indices[:num_reqs]]
        unario = spec._q4_vivo["unario"][:num_reqs]
        out = self.out[:num_reqs]
        self.s_srv[:num_reqs].copy_(pares)
        if self.DE:
            self._estado(spec._q4_vivo["h5"][:num_reqs], num_reqs)
        args = (pares, out, unario, cand.contiguous(), ancla, spec.sample_idx_mapping,
                spec.temperature, vivo.tau_req, vivo.tramo_req, vivo.grupo_req)
        if not self.kernels:
            self._senales_ref(*args, num_reqs=num_reqs)
            return out
        from vllm.idiotsavant.vivo.corrector_kernels import (senales_pos_kernel,
                                                             senales_prev_kernel)
        from vllm.idiotsavant.vivo.memoria import TOPE

        (pares, out, unario, cand, ancla, req, temp_t, tau_t, tramo_t, grupo_t) = args
        senales_pos_kernel[(num_reqs, P)](
            pares, out, cand, req, temp_t, tau_t, tramo_t, grupo_t,
            mem.ids3, mem.ult3, mem.punt3, mem.beta_req,
            mem.dec_req, mem.forma_req, mem.vida_req, mem.largo, mem.modo_req,
            mem.cruce_req,
            self.W1, self.b1, self.uso, self.apag, self.r,
            self.fa, self.ha, mem.N, opciones.VIVO,
            P=P, K=K, NT=NT, D=D, OC=self.OC, ENT=self.ENT, BLOCK_C=128, TOPE=TOPE,
            DE=max(self.DE, 1), ESTADO=self.DE > 0, num_warps=4)
        senales_prev_kernel[(num_reqs, P, K)](
            pares, out, unario, cand, ancla, req, temp_t, tau_t, grupo_t,
            self.nkey, self.ncnt, self.hist, self.nh, self.NL,
            self.W1, self.w2, self.b2, self.uso, self.tope_t, self.apag,
            self.x, self.g, self.fa, self.ha, self.qwp.tok, self.qwp.lp,
            self.qwp.top, self.qwp.toplp, self.qwp.n, self.qwp.hoja, opciones.VIVO,
            P=P, K=K, D=D, OC=self.OC, ENT=self.ENT, num_warps=4)
        if self.tabla is not None:
            # la tabla R2 (VLLM_Q4_VIVO_TABLA) en el lugar de g: con su ranura > 0
            # reescribe las filas de ``out`` y ``self.g``; con la 0 no toca nada
            self.tabla.aplicar(pares, out, cand, ancla, req, temp_t, tau_t, grupo_t,
                               self.apag, self.tope_t, num_reqs, P, K, opciones.VIVO,
                               hist=self.hist, nh=self.nh, g_out=self.g)
        return out

    def calentar(self, vivo, spec=None) -> dict:
        """Al arrancar: compila los kernels que corren fuera del grafo (tabla de
        n-gramas y, en el rango 0, los de la captura y la log p del rechazo) con los
        tipos del engine (los buffers del borrador ``spec`` si estan; tokens
        muestreados int32 e int64, logits float32 y bf16, todas las combinaciones
        de penalizaciones y parametros del borrador), sin tocar nada del estado:
        la ranura de sobra con ns = 0, la fila de sobra de la captura y una fila
        de logits que no es del borrador. Los de las senales se compilan al grabar
        el grafo. Los enteros de forma no especializan (``do_not_specialize``):
        en servicio no se compila nada mas."""
        if not self.kernels:
            return {}
        t0 = time.monotonic()
        dev = self.nkey.device
        i32 = torch.int32
        nada = torch.zeros(1, dtype=i32, device=dev)
        sobra = torch.tensor([self.max_num_reqs], dtype=i32, device=dev)
        sin = torch.full((1,), -1, dtype=i32, device=dev)
        lanz = 0
        for dt in (torch.int32, torch.int64):
            self.anotar(sobra, torch.zeros(1, P + 1, dtype=dt, device=dev), nada)
            lanz += 1
        cap = self.cap
        if cap is not None:
            q = getattr(spec, "_q4_vivo", None) or {}
            cand = torch.zeros_like(q["cand"][:1]) if "cand" in q else torch.zeros(
                1, P, K, dtype=i32, device=dev)
            dt_b = getattr(getattr(spec, "draft_tokens", None), "dtype", torch.int64)
            borr = torch.zeros(1, P, dtype=dt_b, device=dev)
            temp = getattr(spec, "temperature", None)
            if temp is None:
                temp = torch.ones(self.max_num_reqs + 1, device=dev)
            cero = torch.zeros(1, 1, dtype=i32, device=dev)
            params = torch.zeros(5, self.max_num_reqs + 1, device=dev)
            top_k = torch.zeros(self.max_num_reqs + 1, dtype=i32, device=dev)
            if cap._rv is None:
                cap._rv = torch.zeros(1, 2, dtype=i32, device=dev)
            for pen in (False, True):
                for pens, filt in ((False, False), (True, False), (False, True),
                                   (True, True)):
                    cap._lanzar_propuesta(sin, cand, borr, temp, cero, cero, params,
                                          top_k, vivo, cap.sobra, 1, pen, pens, filt)
                    lanz += 1
            for dt in (torch.int32, torch.int64):
                cap._lanzar_emitido(sin, torch.zeros(1, P + 1, dtype=dt, device=dev),
                                    nada, 1)
                lanz += 1
            cache = getattr(spec, "_cached_candidate_ids", None)
            cache = (torch.zeros(1, P, K, dtype=torch.int64, device=dev)
                     if cache is None else torch.zeros_like(cache[:1]))
            cu = torch.tensor([0, 1], dtype=i32, device=dev)
            # ranura y posicion de las filas (``expanded_idx_mapping``,
            # ``expanded_local_pos``): int32 o int64 segun el camino del engine
            for est, pos, dt in itertools.product(
                    (sin, sin.long()), (nada, nada.long()),
                    (torch.float32, torch.bfloat16, torch.float16)):
                cap.rechazo_vocab(torch.zeros(1, 64, dtype=dt, device=dev), cu, est,
                                  pos, cache)
                lanz += 2
            if cap.arbol is not None:
                lanz += cap.arbol.calentar(self, cap, cand, cache, cu, sin)
        # la cola del Qwen4, en todos los rangos (aparte de ``lanzamientos``)
        cache_q = getattr(spec, "_cached_candidate_ids", None)
        cache_q = (torch.zeros(1, P, K, dtype=torch.int64, device=dev)
                   if cache_q is None else torch.zeros_like(cache_q[:1]))
        lanz_q = self.qwp.calentar(cache_q)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        r = {"lanzamientos": lanz, "qwprev": lanz_q,
             "s": round(time.monotonic() - t0, 2)}
        if cap is not None:
            cap.calentado = r
        log.info("[Q4 VIVO] corrector calentado: %d lanzamientos en %.1f s (%s)",
                 lanz, r["s"], "n-gramas y captura" if cap is not None
                 else "n-gramas")
        return r

    def _estado(self, h5: torch.Tensor, num_reqs: int) -> None:
        """r [num_reqs, P, E] = relu(A h + a) con la ranura en servicio (dentro del
        grafo: la ranura sale del entero ``uso``, sin sincronizar)."""
        u = self.uso.to(torch.int64)
        A = self.A.index_select(0, u)[0]
        a = self.a.index_select(0, u)[0]
        r = torch.relu(h5.float() @ A.T + a)
        self.r[:num_reqs].copy_(r)

    def _lista_ref(self, rs: int, j: int, t: int, cand: torch.Tensor):
        """El peso w [K] de la lista del pedido, como el kernel."""
        from vllm.idiotsavant.vivo.memoria import peso

        mem = self.mem
        modo = int(mem.modo_req[rs])
        cruce = float(mem.cruce_req[rs])
        w = torch.zeros(K)
        largo = int(mem.largo[rs])
        for bb in range(NT):
            f = (1.0 if t == bb else cruce) if modo == 1 else (1.0 if bb == 0 else 0.0)
            if f <= 0:
                continue
            ids = mem.ids3[rs, bb].to(torch.int64)
            hit = (ids[None, :] == cand[:, None]) & (ids[None, :] >= 0)
            hay = hit.any(1)
            u = torch.where(hit, mem.ult3[rs, bb][None, :].to(torch.int64), 0).sum(1)
            p_ = torch.where(hit, mem.punt3[rs, bb][None, :], 0.0).sum(1)
            d = (largo - 1 - u).float()
            wk = peso(mem.beta_req[rs, j], mem.dec_req[rs, j], mem.forma_req[rs],
                      mem.vida_req[rs], p_, d) * f
            w = torch.where(hay, torch.maximum(w, wk.float()), w)
        return w

    def _senales_ref(self, pares, out, unario, cand, ancla, req, temp_t, tau_t,
                     tramo_t, grupo_t, num_reqs: int) -> None:
        mem = self.mem
        for r in range(num_reqs):
            for j in range(P):
                sc = pares[r, j].float()
                out[r, j] = sc
                rs = int(req[r * P])
                if (rs < 0 or int(grupo_t[rs]) != opciones.VIVO
                        or int(self.apag[0])):
                    continue
                self._fila_ref(r, j, rs, pares, out, unario, cand, ancla, temp_t,
                               tau_t, tramo_t, mem)

    def _fila_ref(self, r, j, rs, pares, out, unario, cand_t, ancla, temp_t, tau_t,
                  tramo_t, mem) -> None:
        """La fila (r, j) de la referencia."""
        uso = int(self.uso[0])
        tope = float(self.tope_t[0])
        t = min(max(int(tramo_t[rs]), 0), NT - 1)
        temp = float(temp_t[rs])
        tsafe = temp if temp != 0.0 else 1.0
        tau = float(tau_t[rs, j])
        esc = torch.tensor(tau, dtype=torch.float32) * tsafe
        cand = cand_t[r, j].to(torch.int64)
        w = self._lista_ref(rs, j, t, cand)
        hist = self.hist[rs].to(torch.int64)
        nh = int(self.nh[rs])
        nkey, ncnt = self.nkey[rs], self.ncnt[rs]
        zero = torch.zeros(K)
        s_qmax = s_ent = s_lse = zero
        if j < P - 1:
            tau2 = float(tau_t[rs, j + 1])
            nx = pares[r, j + 1].float() / (torch.tensor(tau2) * tsafe)
            mx = nx.max(1).values
            lse = mx + torch.log(torch.exp(nx - mx[:, None]).sum(1))
            lq2 = nx - lse[:, None]
            q2 = torch.exp(lq2)
            s_qmax = q2.max(1).values
            s_ent = -(q2 * lq2).sum(1) / 2.772588722239781
            s_lse = (lse - lse.sum() / K).clamp(-30.0, 30.0) / 10.0
        unar = unario[r, j].float()
        for p in range(1 if j == 0 else K):
            s = pares[r, j, p].float()
            prev = int(ancla[r]) if j == 0 else int(cand_t[r, j - 1, p])
            xq = (s - w) / esc
            lq = xq - torch.logsumexp(xq, 0)
            x_lq = lq.clamp(min=-30.0) / 10.0
            x_par = (s - unar) / 10.0
            # contexto, el mas nuevo primero: j = 0, lo emitido; j = 1, prev y lo
            # emitido; j >= 2, solo prev (un token: L en {0, 1})
            if j == 0:
                ctx = [int(hist[m]) for m in range(HIST)]
                nc = nh
            elif j == 1:
                ctx = [prev] + [int(hist[m]) for m in range(HIST - 1)]
                nc = min(1 + nh, HIST)
            else:
                ctx = [prev] + [0] * (HIST - 1)
                nc = 1
            a = torch.zeros(K, dtype=torch.int64)
            pw = torch.ones(K, dtype=torch.int64)
            vivo_l = torch.ones(K, dtype=torch.bool)
            largo_k = torch.zeros(K, dtype=torch.int32)
            for n_ in range(1, HIST + 1):
                pw = pw * MUL
                a = a + _i64(ctx[n_ - 1] + 1) * pw
                e_n, _ = buscar(nkey, ncnt, mezcla(a + cand + 1, n_))
                vivo_l &= e_n & (n_ <= nc)
                largo_k += vivo_l.to(torch.int32)
            x_largo = largo_k.float() / 8.0
            x_qw, x_qhay, x_qtop = self._qw_ref(rs, j, cand)
            x = torch.stack([x_lq, x_par, x_largo, s_qmax, s_ent, s_lse, x_qw,
                             x_qhay, x_qtop], -1)
            W1 = self.W1[uso]
            h = (x @ W1[:, :D].T + self.b1[uso] + W1[:, D + t] + W1[:, D + NT + j])
            if self.DE:
                h = h + W1[:, ENT:] @ self.r[r, j]
            gk = torch.relu(h) @ self.w2[uso] + self.b2[uso]
            gk = gk.clamp(-tope, tope)
            if uso > 0:
                tsafe = temp if temp != 0 else 1.0
                out[r, j, p] = s + tau * tsafe * gk
            else:
                gk = torch.zeros_like(gk)
            self.g[r, j, p] = gk.half()
            self.x[r, j, p] = x.half()

    def _qw_ref(self, rs: int, j: int, cand: torch.Tensor):
        """(qw_prev, qw_prev_hay, qw_top) [K] de los candidatos ``cand`` en j
        (``corrector_formato.NORMALIZACION``), de lo guardado por ``qwprev``."""
        q = self.qwp
        fuentes = []
        if j < int(q.n[rs]):
            fuentes.append(j)
        if j == 0 and int(q.hoja[rs]):
            fuentes.append(P)
        mejor = torch.full((K,), float("-inf"))
        hay = torch.zeros(K, dtype=torch.bool)
        top = torch.zeros(K, dtype=torch.bool)
        for f in fuentes:
            tok = q.tok[rs, f].to(torch.int64).cpu()
            lp = q.lp[rs, f].float().cpu()
            hit = cand[:, None] == tok[None, :]
            v = torch.where(hit, lp[None, :], float("-inf")).max(1).values
            t = int(q.top[rs, f])
            en = (cand == t) & (t >= 0)
            v = torch.where(en, torch.maximum(v, q.toplp[rs, f].float().cpu()), v)
            mejor = torch.maximum(mejor, v)
            hay |= hit.any(1) | en
            top |= en
        qw = torch.where(hay, mejor.clamp(min=-30.0) / 10.0, torch.zeros(K))
        return qw, hay.float(), top.float()

    # --- orden ------------------------------------------------------------------------
    def orden(self, o: dict) -> dict:
        """La orden ``corrector`` en este rango; ``{"rechazo": motivo}`` si no se
        puede (sin tocar nada)."""
        accion = o.get("accion")
        antes = self.foto()
        if accion == "cargar":
            # siempre en la ranura de trabajo que no esta en servicio
            s = 2 if self.usar == 1 else 1
            if o.get("ranura") not in (None, s):
                return {"rechazo": f"ranura {o['ranura']}: la libre es {s} (la "
                                   f"{self.usar} esta en servicio)"}
            try:
                pw = F.pesos_de_orden(o["pesos"])
                h = F.validar_pesos(pw, self.OC, max(self.DE, 1))
                e, H = F.estado_de(pw)
                if e and not self.DE:
                    raise ValueError("capa con estado (formato 2) y el engine sin "
                                     "VLLM_Q4_VIVO_CORRECTOR_ESTADO")
                if e and (e > self.DE or H != self.H):
                    raise ValueError(f"estado E={e} H={H}; el engine tiene E <= "
                                     f"{self.DE} y H = {self.H}")
                version = int(o["version"])
                if version < 1:
                    raise ValueError(f"version {version}: va >= 1 (la 0 es la de "
                                     "arranque, g = 0)")
            except (KeyError, TypeError, ValueError) as ex:
                return {"rechazo": f"pesos: {type(ex).__name__}: {ex}"}
            crc = self._copiar(s, pw, h, e)
            self.ranuras[s] = {"version": version, "archivo": o.get("archivo", ""),
                               "sha256": o.get("sha256", ""), "oculta": h,
                               "estado": e, "crc32": crc,
                               "prueba": o.get("prueba"), "ranura": s}
            self.cargados += 1
            self._anotar_historia("cargado", version, o.get("prueba"), s)
            if o.get("usar"):
                self._usar(s)
        elif accion == "usar":
            s = o.get("ranura")
            if isinstance(s, bool) or not isinstance(s, int) or s not in self.ranuras:
                return {"rechazo": f"ranura {s!r}: no esta cargada"}
            self._usar(s)
        elif accion == "tope":
            x = o.get("tope")
            if isinstance(x, bool) or not isinstance(x, int | float) or not 0 < x < 1e6:
                return {"rechazo": f"tope {x!r}: va un numero > 0"}
            self.tope = float(x)
            self.tope_t.fill_(self.tope)
        elif accion == "descartado":
            self.descartados += 1
            self._anotar_historia("descartado", o.get("version"), o.get("prueba"), None)
        elif accion == "medir":
            # partes prendidas o apagadas, solo para medir su costo (la tabla de
            # n-gramas sin anotar queda vieja: no para servir)
            m = dict(self.medir)
            for k in ("senales", "anotar", "captura"):
                if k in o:
                    if not isinstance(o[k], bool):
                        return {"rechazo": f"{k} {o[k]!r}: va true o false"}
                    m[k] = o[k]
            if "cada" in o:
                c = o["cada"]
                if isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 10**6:
                    return {"rechazo": f"cada {c!r}: va un entero >= 1"}
                m["cada"] = c
            self.medir = m
            self.apag.fill_(0 if m["senales"] else 1)
            if self.cap is not None:
                self.cap.activa, self.cap.cada = m["captura"], m["cada"]
        elif accion == "volcar":
            # solo el rango con la captura; en los otros no hay nada que volcar
            if self.cap is not None and o.get("esperar") is False:
                return {"antes": antes, "despues": self.foto(),
                        "volcado": self.cap.volcar_sin_espera()}
            if self.cap is not None and not self.cap.volcar():
                return {"rechazo": "volcar: el escritor no termino a tiempo"}
        else:
            return {"rechazo": f"accion {accion!r}: va cargar, usar, tope, "
                               "descartado, medir o volcar"}
        return {"antes": antes, "despues": self.foto()}

    def _anotar_historia(self, que, version, prueba, ranura) -> None:
        self.historia.append({"que": que, "version": version, "prueba": prueba,
                              "ranura": ranura, "t": time.time()})
        del self.historia[:-64]

    def _copiar(self, s: int, pw: dict, h: int, e: int) -> int:
        """Los pesos a la ranura ``s`` (rellenados con ceros hasta la oculta y el E
        del arranque; una capa de formato 1 en un engine con estado lleva A, a y
        las columnas de r en cero) por la memoria fijada, sin esperar. Devuelve el
        crc32 de lo cargado."""
        if self._ev_carga is not None:
            self._ev_carga.synchronize()
        st = self._stage.numpy()
        st[:] = 0.0
        OC, ENT, o = self.OC, self.ENT, 0
        w1 = st[o:o + OC * ENT].reshape(OC, ENT)
        w1[:h, :pw["W1"].shape[1]] = pw["W1"]
        o += OC * ENT
        st[o:o + h] = pw["b1"]
        st[o + OC:o + OC + h] = pw["w2"]
        o += 2 * OC
        st[o] = pw["b2"][0]
        o += 1
        if self.DE:
            A = st[o:o + self.DE * self.H].reshape(self.DE, self.H)
            if e:
                A[:e] = pw["A"]
                st[o + self.DE * self.H:o + self.DE * self.H + e] = pw["a"]
        crc = zlib.crc32(st.tobytes())
        t, o = self._stage, 0
        nb = self.W1.device.type == "cuda"
        self.W1[s].copy_(t[o:o + OC * ENT].view(OC, ENT), non_blocking=nb)
        o += OC * ENT
        self.b1[s].copy_(t[o:o + OC], non_blocking=nb)
        self.w2[s].copy_(t[o + OC:o + 2 * OC], non_blocking=nb)
        o += 2 * OC
        self.b2[s:s + 1].copy_(t[o:o + 1], non_blocking=nb)
        o += 1
        if self.DE:
            dh = self.DE * self.H
            self.A[s].copy_(t[o:o + dh].view(self.DE, self.H), non_blocking=nb)
            self.a[s].copy_(t[o + dh:o + dh + self.DE], non_blocking=nb)
        if nb:
            self._ev_carga = torch.cuda.Event()
            self._ev_carga.record()
        return crc

    def _sumas(self) -> torch.Tensor:
        """[aceptadas, rechazadas] de las propuestas del borrador del grupo vivo
        (las cuentas de la memoria, sumadas tramos y posiciones), en la placa: no
        sincroniza."""
        from vllm.idiotsavant.vivo.memoria import CUENTAS

        c = self.mem.cuentas[opciones.VIVO]
        i = CUENTAS.index("borrador")
        return c[..., :, i].sum(dim=(0, 1))

    def marcar_paso(self) -> None:
        """Un paso verificado (host): su tiempo, para ``cambios``."""
        self.pasos_ns.append(time.perf_counter_ns())
        self.n_pasos += 1

    def _medir_cambios(self) -> list[dict]:
        """Por cambio de ranura: el hueco entre pasos en el que entro contra la
        mediana de los 20 vecinos (10 antes y 10 despues) y el mayor hueco en +-5
        pasos; los que todavia no tienen los vecinos de despues quedan sin medir."""
        t = np.asarray(self.pasos_ns, np.int64)
        primero = self.n_pasos - len(t)
        out = []
        for c in self.cambios:
            i = c["paso"] - primero          # el primer paso con la ranura nueva
            fila = {k: c[k] for k in ("paso", "de", "a", "version")}
            if i < 11 or i + 11 > len(t):
                out.append(fila | {"medido": False})
                continue
            huecos = np.diff(t[i - 11:i + 11]) / 1e6        # ms
            el = float(huecos[10])            # de i - 1 a i
            vecinos = np.concatenate([huecos[:10], huecos[11:]])
            out.append(fila | {"medido": True, "hueco_ms": el,
                               "mediana_vecinos_ms": float(np.median(vecinos)),
                               "max_5_ms": float(huecos[5:16].max())})
        return out

    def _usar(self, s: int) -> None:
        """Pone en servicio la ranura ``s``. Hacia la que ya esta en servicio no
        mueve nada (ni ``anterior`` ni las cuentas); ``anterior`` cambia solo si
        cambia la version."""
        if s == self.usar:
            return
        cur = self._sumas()
        ver = self.ranuras[self.usar]["version"]
        if self._base is not None:
            d = cur - self._base
            self._acum[ver] = self._acum[ver] + d if ver in self._acum else d
        nueva = self.ranuras[s]["version"]
        if nueva != ver:
            self.anterior = ver
            self.servicio.pop(nueva, None)
            self.servicio[nueva] = time.time()
            while len(self.servicio) > HISTORIA_SERVICIO:
                self.servicio.pop(next(iter(self.servicio)))
        self.cambios.append({"paso": self.n_pasos, "de": self.usar, "a": s,
                             "version": self.ranuras[s]["version"]})
        self.usar = s
        self.uso.fill_(s)
        self._base = cur

    def foto(self) -> dict:
        """Lo que tiene que coincidir entre rangos despues de una orden."""
        return {"usar": self.usar, "version": self.ranuras[self.usar]["version"],
                "tope": self.tope,
                "crc32": {str(k): x.get("crc32", 0) for k, x in self.ranuras.items()},
                "cambios": [c["paso"] for c in self.cambios], "medir": self.medir}

    def _aceptacion_por_version(self) -> dict[str, dict]:
        """Aceptadas y verificadas de cada version mientras estuvo en servicio (las
        cuentas del borrador del grupo vivo; sincroniza)."""
        ver = self.ranuras[self.usar]["version"]
        acum = dict(self._acum)
        if self._base is not None:
            d = self._sumas() - self._base
            acum[ver] = acum[ver] + d if ver in acum else d
        acept = {}
        for k, t in acum.items():
            a, r = (int(x) for x in t.tolist())
            acept[str(k)] = {"aceptadas": a, "verificadas": a + r,
                             "aceptacion": a / (a + r) if a + r else None}
        return acept

    def historia_servicio(self, acept: dict | None = None) -> list[dict]:
        """Las ultimas ``HISTORIA_SERVICIO`` versiones que entraron en servicio
        (``vllm:q4_vivo_capa_historia``), la de ahora primero (``orden`` 0): hora
        de su ultima entrada, cuentas en servicio (sumadas entre estadias) y la
        prueba con la que se cargo (la 0 no tiene). Un dato ausente: None."""
        if acept is None:
            acept = self._aceptacion_por_version()
        pruebas = {int(x["version"]): x.get("prueba") or {} for x in self.historia
                   if x["que"] == "cargado" and x.get("version") is not None}
        for r in self.ranuras.values():
            if r.get("prueba"):
                pruebas[int(r["version"])] = r["prueba"]
        out = []
        for i, (v, t) in enumerate(reversed(list(self.servicio.items()))):
            p = pruebas.get(v) or {}
            a = acept.get(str(v)) or {}
            out.append({
                "version": int(v), "orden": i, "cargada_s": float(t),
                "contra": p.get("contra"), "prueba_nueva": p.get("nueva"),
                "prueba_servida": p.get("anterior"),
                "prueba_inferior": p.get("margen"),
                "prueba_superior": p.get("superior"),
                "prueba_pedidos": p.get("pedidos"),
                "prueba_posiciones": p.get("posiciones", p.get("filas")),
                "aceptadas": a.get("aceptadas"), "propuestas": a.get("verificadas")})
        return out

    def capa_metricas(self) -> dict:
        """Para Prometheus (``vllm:q4_vivo_capa_*``): version y aceptacion de la capa
        en servicio y de la anterior (None: sin anterior; aceptacion None: sin
        propuestas) y las filas guardables de la captura por tramo (``datos``)."""
        acept = self._aceptacion_por_version()
        ver = self.ranuras[self.usar]["version"]
        ant = getattr(self, "anterior", None)

        def rol(v):
            return {"version": int(v),
                    "aceptacion": (acept.get(str(v)) or {}).get("aceptacion")}
        cap = getattr(self, "cap", None)
        datos = (None if cap is None else
                 dict(zip(opciones.TRAMOS, (int(x) for x in cap.datos_tramo))))
        return {"actual": rol(ver), "anterior": None if ant is None else rol(ant),
                "datos": datos, "historia": self.historia_servicio(acept)}

    def resumen(self) -> dict:
        """El bloque ``corrector`` de ``/vivo/estado`` (sincroniza)."""
        ver = self.ranuras[self.usar]["version"]
        acept = self._aceptacion_por_version()
        ant = getattr(self, "anterior", None)
        return {
            "usar": self.usar, "version": ver, "tope": self.tope,
            "ranuras": {str(s): dict(x) for s, x in self.ranuras.items()},
            "cargados": self.cargados, "descartados": self.descartados,
            "historia": list(self.historia),
            "aceptacion_por_version": acept,
            "en_servicio": acept.get(str(ver)),
            "anterior": None if ant is None else {"version": ant,
                                                  **acept.get(str(ant), {})},
            "desbordes_ngramas": int(self.desbordes.item()),
            "largo_n": self.NL, "oculta_max": self.OC, "estado_max": self.DE,
            "captura": None if self.cap is None else self.cap.resumen(),
            "cambios": self._medir_cambios(),
            "servicio": self.historia_servicio(acept),
        }


# filas empaquetadas de la captura: (nombre, forma por fila) en tres buffers por
# tipo (int32, float32, float16); ``verificado`` junta cada uno con un solo gather
_I32 = (("cand", (P, K)), ("idx", (P,)), ("pen_cuenta", (P, K)),
        ("pen_prompt", (P, K)), ("tramo", (P,)), ("grupo", ()), ("ranura", ()),
        ("version", ()))
_F32 = (("s", (P, K)), ("lp", (P, K)), ("tau", (P,)), ("minp_mult", (P,)),
        ("mp", (len(META_PLACA),)))
_F16 = (("x", (P, K, D)), ("g", (P, K)))
# lo de cada fila que esta en el host (``verificado``): nada de eso pasa por la placa
_META_HOST = np.dtype([("verif", "?"), ("pedido", "<i8"), ("paso", "<i8"),
                       ("t_ns", "<i8"), ("nb", "u1")])


def _offsets(campos) -> tuple[dict[str, tuple[int, int, tuple]], int]:
    out, o = {}, 0
    for nombre, forma in campos:
        n = int(np.prod(forma)) if forma else 1
        out[nombre] = (o, n, forma)
        o += n
    return out, o


class CapturaLiviana:
    """Filas para entrenar en vivo (solo el rango 0), sin tocar el host en el paso.

    Dos bloques de ``BLOQUE`` filas en la placa (campos empaquetados en tres buffers
    por tipo, mas ``h``) y una fila de sobra. ``propuesto`` toma las filas
    siguientes del bloque en uso (un contador en el host) y escribe ahi lo de la
    propuesta; un mapa ranura -> fila (en la placa y su copia en el host) dice a
    ``rechazo`` y a ``verificado`` donde completar la log p, lo emitido y ``ns``,
    con escrituras placa a placa. Lo del host (pedido, paso, hora, ``nb``) va a un
    arreglo numpy por fila. Cuando el bloque se llena (o pasan ``CIERRE_S`` con
    filas) ``propuesto`` cambia al otro bloque y recien ahi lanza UNA copia del
    lleno a su memoria fijada (corriente propia y un evento); el hilo escritor
    espera ese evento, se queda con las filas del grupo vivo con algo verificado
    contra una propuesta (``ns`` > 0 y ``nb`` > 0) y libera el bloque. Si el otro
    bloque todavia no se libero, el lleno se descarta y se reescribe
    (``descartadas["bloque"]``). Las filas propuestas y nunca verificadas no se
    guardan.

    El cambio va en ``propuesto``: en el paso, ``verificado`` (las propuestas del
    paso anterior) corre antes que ``propuesto``, asi que al cambiar ya no queda
    nada del bloque lleno por verificar; el mapa vuelve a la sobra."""

    def __init__(self, corr: Corrector, filas: int, dev: torch.device) -> None:
        self.corr = corr
        self.dev = dev
        self.cuda = dev.type == "cuda"
        self.BL = BL = BLOQUE
        if BL < filas:
            raise ValueError(f"captura: bloque de {BL} filas < {filas} ranuras")
        R = 2 * BL + 1
        self.sobra = 2 * BL
        self.o32, n32 = _offsets(_F32)
        self.oi, ni = _offsets(_I32)
        self.o16, n16 = _offsets(_F16)
        self.ni = ni
        # i32: lo de la propuesta, emit [P + 1] y ns (los dos de ``verificado``)
        self.bi = torch.zeros(R, ni + P + 2, dtype=torch.int32, device=dev)
        self.b32 = torch.zeros(R, n32, dtype=torch.float32, device=dev)
        self.b16 = torch.zeros(R, n16, dtype=torch.float16, device=dev)
        for buf, offs in ((self.b32, self.o32), (self.bi, self.oi),
                          (self.b16, self.o16)):
            for nombre, (o, n, forma) in offs.items():
                v = buf[:, o:o + n]
                setattr(self, nombre, v.unflatten(1, forma) if forma else v[:, 0])
        self.lp.fill_(float("nan"))
        # el estado del DFlash2 de cada posicion (formato 2), bits bf16
        self.h = (torch.zeros(R, P, corr.H, dtype=torch.bfloat16, device=dev)
                  if corr.DE else None)
        # con la capa int8 de la cabeza del borrador (VLLM_Q4_VIVO_CABEZA): su
        # entrada (la salida de SK-42bf) de cada posicion y la version en servicio
        # (``corrector_formato.CAMPOS_CABEZA``)
        self.cab = opciones.cabeza()
        hs = int(corr.H) if corr.H > 0 else F.HS_CABEZA
        self.hs_cab = hs
        self.xq = (torch.zeros(R, P, hs, dtype=torch.int8, device=dev)
                   if self.cab else None)
        self.sx = (torch.zeros(R, P, dtype=torch.float32, device=dev)
                   if self.cab else None)
        self.cver = (torch.zeros(R, dtype=torch.int32, device=dev)
                     if self.cab else None)
        # estado oculto del target (cuantizado int8 por token en el mismo espacio
        # que xq/sx) para entrenar cabeza_i8 directo sin emular lm_head
        self.htq = (torch.zeros(R, P, hs, dtype=torch.int8, device=dev)
                    if self.cab else None)
        self.sht = (torch.zeros(R, P, dtype=torch.float32, device=dev)
                    if self.cab else None)
        # con la tabla R2 (VLLM_Q4_VIVO_TABLA): la version en servicio por fila,
        # solo para las cuentas por version de ``arbol_vivo`` (no va al disco)
        self.tver = (torch.zeros(R, dtype=torch.int32, device=dev)
                     if opciones.tabla() else None)
        self.ar = torch.arange(R, dtype=torch.int64, device=dev)
        self._nan = torch.full((filas, P * K), float("nan"), dtype=torch.float32,
                               device=dev)
        self._rv: torch.Tensor | None = None
        self._rv_clave: tuple[int, int] | None = None
        # log sum exp por tramos del vocabulario (rechazo_vocab) y el bloque de
        # los acumulados por pedido (>= ranuras)
        self._part: torch.Tensor | None = None
        self._br = max(16, 1 << (filas - 1).bit_length())
        # ranura -> fila de su ultima propuesta (la sobra: ninguna)
        self.fila_de = torch.full((filas,), self.sobra, dtype=torch.int64,
                                  device=dev)
        self.fila_np = np.full(filas, self.sobra, np.int64)
        self.meta_np = np.zeros(R, _META_HOST)
        # memoria fijada (una por bloque, preasignada), su evento y la corriente
        pin = self.cuda
        self.host = []
        for _ in range(2):
            hb = {"i": torch.empty(BL, ni + P + 2, dtype=torch.int32,
                                   pin_memory=pin),
                  "f32": torch.empty(BL, n32, dtype=torch.float32, pin_memory=pin),
                  "f16": torch.empty(BL, n16, dtype=torch.float16, pin_memory=pin)}
            if self.h is not None:
                hb["h"] = torch.empty(BL, P, corr.H, dtype=torch.int16,
                                      pin_memory=pin)
            if self.cab:
                hb["xq"] = torch.empty(BL, P, hs, dtype=torch.int8, pin_memory=pin)
                hb["sx"] = torch.empty(BL, P, dtype=torch.float32, pin_memory=pin)
                hb["cab_version"] = torch.empty(BL, dtype=torch.int32,
                                                pin_memory=pin)
                hb["htq"] = torch.empty(BL, P, hs, dtype=torch.int8, pin_memory=pin)
                hb["sht"] = torch.empty(BL, P, dtype=torch.float32, pin_memory=pin)
            if self.tver is not None:
                hb["tabla_version"] = torch.empty(BL, dtype=torch.int32,
                                                  pin_memory=pin)
            self.host.append(hb)
        # con el arbol (``arbol_vivo``): sus campos, en las mismas filas
        from vllm.idiotsavant.vivo import arbol_vivo

        self.arbol = (arbol_vivo.CapturaArbol(R, BL, dev)
                      if arbol_vivo.ACTIVO and self.cuda else None)
        self.ev = [torch.cuda.Event() if self.cuda else None for _ in range(2)]
        self.corriente = torch.cuda.Stream(device=dev) if self.cuda else None
        self.libre = [True, True]       # el escritor ya se llevo lo del bloque
        self.b = 0                      # bloque en uso
        self.base = 0                   # filas ya tomadas del bloque en uso
        self.abierto = time.monotonic()
        # ``volcar`` sin espera con el engine andando: el proximo ``propuesto``
        # cierra el bloque (ya verificado lo anterior) y pide la escritura
        self.volcar_pendiente = False
        self.ultimo_propuesto = 0.0
        self.cola: queue.Queue = queue.Queue(maxsize=4)
        self.filas = 0
        self.filas_sin_pedido = 0      # guardadas con pedido -1 (fuera de ``datos``)
        # filas guardables por tramo (las que el entrenador puede usar), en el hilo
        # escritor
        self.datos_tramo = np.zeros(len(opciones.TRAMOS), np.int64)
        self.descartadas = collections.Counter()
        self.no_contiguo = collections.Counter()
        # kernels de la captura compilados al arrancar (``Corrector.calentar``)
        self.calentado: dict | None = None
        self.fragmentos = 0
        self.borrados = collections.Counter()
        # tiempo de host por parte (ns) y llamadas
        self.host_ns = collections.Counter()
        self.host_n = collections.Counter()
        self.llamadas = 0               # bloques copiados
        # captura 1 de cada ``cada`` propuestas (orden medir); lo decidido en la
        # propuesta vale para su rechazo y su verificacion (el paso siguiente)
        self.activa, self.cada, self._n, self._este = True, 1, 0, True
        # al lado de las corridas (datos/t/borrador_vivo/, montada en el engine);
        # la carpeta del arranque existe desde el arranque (la lee el entrenador)
        self.raiz = opciones.raiz_corrector()
        self.carpeta = self.raiz / time.strftime("%Y%m%d-%H%M%S")
        try:
            self.carpeta.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning("[Q4 VIVO] corrector captura: carpeta %s: %s", self.carpeta, e)
        self._hilo = threading.Thread(target=self._escritor, daemon=True,
                                      name="q4-corrector-captura")
        self._hilo.start()

    def reiniciar(self, r: int) -> None:
        self.fila_de[r] = self.sobra
        self.fila_np[r] = self.sobra

    # --- en el paso -------------------------------------------------------------------
    def propuesto(self, spec, vivo, idx: torch.Tensor, pen, st,
                  idx_np: np.ndarray | None = None) -> None:
        """Despues del recorrido (fuera del grafo): lo de la fila recorrida de cada
        pedido del lote, en las filas siguientes del bloque. ``st``: el estado del
        muestreo del borrador (``borrador_muestreo_q4._state``) o None; sin
        penalizaciones o sin filtros compilados en el recorrido, sus parametros van
        neutros (no actuaron). ``idx_np``: ``idx`` en el host (en la CPU, si falta,
        se lee de ``idx``)."""
        self._n += 1
        self._este = self.activa and self._n % self.cada == 0
        if not self._este:
            return
        t0 = time.perf_counter_ns()
        n = idx.shape[0]
        if idx_np is None:
            if self.cuda:
                raise ValueError("captura: propuesto sin idx_np en la placa")
            idx_np = idx.numpy()
        idx_np = np.asarray(idx_np)[:n]
        self.ultimo_propuesto = time.monotonic()
        volcar = self.volcar_pendiente and self.libre[1 - self.b]
        if (self.base + n > self.BL or volcar
                or (self.base and time.monotonic() - self.abierto > CIERRE_S)):
            self._cambiar()
            if volcar:
                self.volcar_pendiente = False
                self._marca_volcar()
        g0 = self.b * self.BL + self.base
        self.base += n
        corr = self.corr
        b = spec._q4_vivo
        clave = (int(corr.usar), int(corr.ranuras[corr.usar]["version"]))
        if self._rv_clave != clave:
            self._rv = torch.tensor([clave], dtype=torch.int32, device=self.dev)
            self._rv_clave = clave
        if not (corr.kernels and self._propuesto_kernel(spec, vivo, idx, pen, st,
                                                        g0, n)):
            self._propuesto_ref(spec, vivo, idx, pen, st, g0, n)
        if self.arbol is not None:
            self.arbol.propuesto(corr, spec, idx, g0, n)
        if self.h is not None:
            self.h[g0:g0 + n] = b["h5"][:n]
        cab = getattr(spec, "_q4_cabeza", None) if self.cab else None
        if self.cab and cab is None:
            raise RuntimeError("VLLM_Q4_VIVO_CABEZA: la capa no quedo instalada en la "
                               "cabeza del borrador (borrador_w8_q4.preparar)")
        if cab is not None:
            # lo que dejo la cabeza del borrador en este paso: [n * P] en el orden
            # de ``compute_candidates`` (pedido, posicion)
            self.xq[g0:g0 + n] = cab.cap_xq[:n * P].view(n, P, self.hs_cab)
            self.sx[g0:g0 + n] = cab.cap_sx[:n * P].view(n, P)
            self.cver[g0:g0 + n] = cab.version_t
        if self.tver is not None and self.corr.tabla is not None:
            self.tver[g0:g0 + n] = self.corr.tabla.version_t
        v = idx_np >= 0
        self.fila_np[idx_np[v]] = g0 + np.nonzero(v)[0]
        self._host("propuesto", t0)

    def _no_contiguo(self, nombre: str) -> bool:
        """Una entrada con la ultima dimension no contigua: el paso va por el
        camino de referencia (contado en ``resumen``)."""
        self.no_contiguo[nombre] += 1
        return False

    def _propuesto_kernel(self, spec, vivo, idx, pen, st, g0: int, n: int) -> bool:
        """False: alguna entrada no contigua (lo hace ``_propuesto_ref``)."""
        cand = spec._q4_vivo["cand"][:n]
        if cand.stride(2) != 1:
            cand = cand.contiguous()
        temp = spec.temperature
        if pen is not None:
            mask, cuentas = pen.prompt_bin_mask, pen.output_bin_counts
            if mask.stride(1) != 1 or cuentas.stride(1) != 1:
                return self._no_contiguo("penalizaciones")
        else:
            mask = cuentas = idx
        if st is not None:
            params, top_k = st.params, st.top_k
            if params.stride(1) != 1:
                return self._no_contiguo("params")
        else:
            params, top_k = temp, idx
        self._lanzar_propuesta(
            idx, cand, spec.draft_tokens[:n], temp, mask, cuentas, params, top_k,
            vivo, g0, n, pen is not None, st is not None and bool(st.penalties),
            st is not None and bool(st.filters))
        return True

    def _lanzar_propuesta(self, idx, cand, borr, temp, mask, cuentas, params, top_k,
                          vivo, g0: int, n: int, pen: bool, pens: bool,
                          filt: bool) -> None:
        from vllm.idiotsavant.vivo.corrector_kernels import captura_propuesta_kernel

        corr = self.corr
        oi, o32, o16 = self.oi, self.o32, self.o16
        captura_propuesta_kernel[(n, P)](
            idx, cand, cand.stride(0), cand.stride(1), borr, borr.stride(0),
            borr.stride(1), corr.s_srv, corr.x, corr.g,
            vivo.tramo_req, vivo.grupo_req, vivo.tau_req, vivo.minp_req, temp,
            temp.shape[0], mask, mask.stride(0), cuentas, cuentas.stride(0),
            params, params.stride(0), params.shape[-1], top_k, self._rv,
            float(corr.tope), self.bi, self.bi.stride(0), self.b32,
            self.b32.stride(0), self.b16, self.b16.stride(0), self.fila_de, g0,
            corr.max_num_reqs, self.sobra,
            O_CAND=oi["cand"][0], O_IDX=oi["idx"][0], O_PC=oi["pen_cuenta"][0],
            O_PP=oi["pen_prompt"][0], O_TRAMO=oi["tramo"][0],
            O_GRUPO=oi["grupo"][0], O_RV=oi["ranura"][0], O_S=o32["s"][0],
            O_LP=o32["lp"][0], O_TAU=o32["tau"][0], O_MINP=o32["minp_mult"][0],
            O_MP=o32["mp"][0], O_X=o16["x"][0], O_G=o16["g"][0],
            P=P, K=K, D=D, KD=KD_P, PEN=pen, PENS=pens, FILT=filt, num_warps=2)

    def _propuesto_ref(self, spec, vivo, idx, pen, st, g0: int, n: int) -> None:
        corr = self.corr
        b = spec._q4_vivo
        cand_i = b["cand"][:n]
        cand = cand_i.to(torch.int64)
        borr = spec.draft_tokens[:n].to(torch.int64)
        pos = (cand == borr[:, :, None]).to(torch.int8).argmax(-1)   # [n, P]
        fila = torch.cat([torch.zeros(n, 1, dtype=torch.int64, device=cand.device),
                          pos[:, :-1].to(torch.int64)], 1)
        ar = torch.arange(n, device=cand.device)[:, None]
        aj = torch.arange(P, device=cand.device)[None, :]
        seguro = torch.where(idx >= 0, idx, corr.max_num_reqs).to(torch.int64)
        from vllm.idiotsavant.vivo.control import penalizaciones

        t1 = time.perf_counter_ns()
        pp, pc = penalizaciones(pen, idx, cand_i)
        self._host("propuesto_pen", t1)
        temp = spec.temperature[seguro.clamp(max=spec.temperature.shape[0] - 1)]
        cero = torch.zeros_like(temp)
        rep, frec, pres = cero + 1, cero, cero
        min_p, top_k, top_p = cero, cero + float(2 ** 24), cero + 1
        if st is not None:
            sg = seguro.clamp(max=st.params.shape[1] - 1)
            pr = st.params[:, sg]
            # REP, FREQ, PRES, TOP_P, MIN_P de borrador_muestreo_q4
            if st.penalties:
                rep, frec, pres = pr[0], pr[1], pr[2]
            if st.filters:
                min_p, top_p = pr[4], pr[3]
                top_k = st.top_k[sg].clamp(max=2 ** 24).float()
        mp = torch.stack([temp, rep, frec, pres, min_p, top_k, top_p,
                          cero + corr.tope], 1)
        filas = slice(g0, g0 + n)
        # tres escrituras empaquetadas, en el orden de _I32, _F32 y _F16
        i32 = torch.int32
        self.bi[filas, :self.ni] = torch.cat([
            cand_i.reshape(n, -1).to(i32), pos.to(i32), pc.reshape(n, -1).to(i32),
            pp.reshape(n, -1).to(i32),
            vivo.tramo_req[seguro].to(i32)[:, None].expand(-1, P),
            vivo.grupo_req[seguro].to(i32)[:, None], self._rv.expand(n, 2)], 1)
        self.b32[filas] = torch.cat([
            corr.s_srv[:n][ar, aj, fila].reshape(n, -1), self._nan[:n],
            vivo.tau_req[seguro].float(), vivo.minp_req[seguro].float(),
            mp.float()], 1)
        self.b16[filas] = torch.cat([
            corr.x[:n][ar, aj, fila].reshape(n, -1),
            corr.g[:n][ar, aj, fila].reshape(n, -1)], 1)
        self.fila_de[seguro] = torch.where(idx >= 0, self.ar[g0:g0 + n],
                                           self.sobra)

    def rechazo(self, lp: torch.Tensor, estado: torch.Tensor, paso: torch.Tensor,
                borr: torch.Tensor) -> None:
        """log p del Qwen4 en los 16 de cada fila verificada del borrador, en la fila
        de la propuesta de su ranura."""
        if not self._este:
            return
        t0 = time.perf_counter_ns()
        # sin mascara booleana (no sincroniza): lo que no es del borrador va a la
        # fila de sobra
        e = torch.where(borr, self.fila_de[estado], self.sobra)
        self.lp[e, paso] = lp.float()
        self._host("rechazo", t0)

    def rechazo_htarget(self, h_t: torch.Tensor, cu: torch.Tensor,
                        estado: torch.Tensor, paso: torch.Tensor, spec) -> None:
        """Captura el estado oculto final del target (cuantizado int8 por token
        en el mismo espacio que xq/sx) en las filas verificadas del borrador."""
        if not self._este or self.htq is None or h_t.ndim != 2:
            return
        if int(h_t.shape[1]) != self.hs_cab or h_t.shape[0] == 0:
            return
        t0 = time.perf_counter_ns()
        filas = h_t.shape[0]
        cu64 = cu.to(torch.int64)
        idx = torch.arange(filas, device=h_t.device)
        req = torch.searchsorted(cu64[1:], idx, right=True)
        est = estado.to(torch.int64)
        pas = paso.to(torch.int64)
        nf = int(self.fila_de.shape[0])
        borr = ((pas >= 0) & (pas < cu64[req + 1] - cu64[req] - 1)
                & (pas < P) & (est >= 0) & (est < nf))
        e = torch.where(borr, self.fila_de[est.clamp(0, nf - 1)], self.sobra)
        j = pas.clamp(0, P - 1)
        # Si el borrador usa lm_head_int8_q4 (Qwen4-35B), proyectar h_t con SK-42bf
        # para que htq/sht viva en el mismo espacio rotado que xq/sx.
        lm = getattr(getattr(spec, "model", None), "lm_head", None)
        base = getattr(lm, "base_q4", lm)
        if getattr(base, "q4_int8", None):
            from vllm.idiotsavant import a8_q4

            htq, sht = a8_q4.q8_cuda(h_t, base.q4i8_signos, base.q4i8_gscale)
            sht = sht.reshape(-1).to(torch.float32)
        else:
            hf = h_t.float()
            sht = (hf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0).to(torch.float32)
            htq = (hf / sht[:, None]).round().clamp(-127, 127).to(torch.int8)
        self.htq[e, j] = htq
        self.sht[e, j] = torch.where(borr, sht, torch.zeros_like(sht))
        self._host("rechazo_ht", t0)

    def rechazo_vocab(self, x: torch.Tensor, cu: torch.Tensor, estado: torch.Tensor,
                      paso: torch.Tensor, cache: torch.Tensor,
                      arbol: tuple | None = None,
                      part: torch.Tensor | None = None) -> bool:
        """Con los kernels: la log p del Qwen4 (``x``: los logits procesados del
        rechazo, [filas, vocabulario], en su tipo) en los K candidatos de cada fila
        del borrador, directo a la fila de la propuesta de su ranura: log sum exp en
        float32 por tramos del vocabulario y la resta, en dos lanzamientos, sin
        copiar los logits. ``estado``, ``paso``: ranura y posicion de cada fila;
        ``cu``: [pedidos + 1] filas acumuladas por pedido. False: logits no
        contiguos en el vocabulario (lo hace la referencia en torch).

        ``arbol``: en un paso con arbol (``arbol_vivo.pasos_rechazo``), los pasos de
        cada fila para el log sum exp, para ``lp`` (las de la cadena) y para
        ``lp_hoja`` (las de hoja, en la posicion siguiente a su nodo); los mismos
        kernels, con el paso de cada fila en lugar de su indice.

        ``part``: los tramos del log sum exp ya calculados en este paso por
        ``qwprev.QwPrev.rechazo`` (mismas filas, mismo kernel): no se vuelve a
        recorrer el vocabulario."""
        from vllm.idiotsavant.vivo.corrector_kernels import (rechazo_lp_kernel,
                                                             rechazo_lse_kernel)

        paso_lp = paso
        if arbol is not None:
            paso, paso_lp, paso_hoja = arbol

        filas, vocab = x.shape
        if filas == 0:
            return True
        if x.stride(1) != 1:
            return self._no_contiguo("logits")
        if cache.stride(2) != 1:
            self.no_contiguo["candidatos"] += 1
            cache = cache.contiguous()
        nreq = cu.shape[0] - 1
        br = self._br
        if part is None:
            if self._part is None or self._part.shape[0] < filas:
                self._part = torch.empty(max(filas, 64), NPART, 2,
                                         dtype=torch.float32, device=x.device)
            part = self._part
            ch = -(-vocab // NPART)
            rechazo_lse_kernel[(filas, NPART)](
                x, x.stride(0), vocab, ch, cu, nreq, estado, paso, part, part,
                P=P, NPART=NPART, BR=br, BV=1024, num_warps=4)
        rechazo_lp_kernel[(filas,)](
            x, x.stride(0), vocab, cu, nreq, estado, paso_lp, part,
            cache, cache.stride(0), cache.stride(1), self.fila_de, self.b32,
            self.b32.stride(0), O_LP=self.o32["lp"][0], P=P, K=K, NPART=NPART,
            BR=br, num_warps=1)
        if arbol is not None:
            from vllm.idiotsavant.vivo import arbol_vivo

            a32 = self.arbol.a32
            rechazo_lp_kernel[(filas,)](
                x, x.stride(0), vocab, cu, nreq, estado, paso_hoja, part,
                cache, cache.stride(0), cache.stride(1), self.fila_de, a32,
                a32.stride(0), O_LP=arbol_vivo.O_LPH, P=P, K=K, NPART=NPART,
                BR=br, num_warps=1)
        return True

    def _lanzar_emitido(self, idx, smp, ns, n: int) -> None:
        from vllm.idiotsavant.vivo.corrector_kernels import captura_emitido_kernel

        captura_emitido_kernel[(n,)](
            idx, smp, smp.stride(0), smp.shape[1], ns, self.fila_de, self.bi,
            self.bi.stride(0), self.corr.max_num_reqs, O_EMIT=self.ni, P=P,
            PB=1 << (P + 1).bit_length(), num_warps=1)

    def verificado(self, idx: torch.Tensor, idx_np: np.ndarray, smp: torch.Tensor,
                   ns: torch.Tensor, pedidos: np.ndarray, paso: int,
                   nb: np.ndarray | None = None) -> None:
        """Lo emitido y ``ns`` a la fila de la propuesta (placa a placa) y lo del
        host (pedido, paso, hora, ``nb``: largo del borrador verificado; None = P)
        al arreglo de la fila."""
        if not self._este:
            return
        t0 = time.perf_counter_ns()
        n = idx.shape[0]
        if self.corr.kernels:
            if smp.stride(1) != 1:
                self.no_contiguo["emitidos"] += 1
                smp = smp.contiguous()
            self._lanzar_emitido(idx, smp, ns, n)
            if self.arbol is not None:
                from vllm.idiotsavant.vivo import arbol_vivo

                if arbol_vivo.en_arbol():
                    self.arbol.verificado(self, idx, n)
        else:
            seguro = torch.where(idx >= 0, idx,
                                 self.corr.max_num_reqs).to(torch.int64)
            ns_ = ns[:n].to(torch.int32)
            emit = torch.full((n, P + 2), -1, dtype=torch.int32, device=smp.device)
            cols = min(smp.shape[1], P + 1)
            ar = torch.arange(cols, device=smp.device)[None, :]
            emit[:, :cols] = torch.where(ar < ns_[:, None],
                                         smp[:n, :cols].to(torch.int32), -1)
            emit[:, P + 1] = ns_
            self.bi[self.fila_de[seguro], self.ni:] = emit
        t1 = time.perf_counter_ns()
        i_np = np.asarray(idx_np)[:n]
        filas = self.fila_np[np.where(i_np >= 0, i_np, self.corr.max_num_reqs)]
        m = self.meta_np
        m["verif"][filas] = (i_np >= 0) & (filas != self.sobra)
        m["pedido"][filas] = pedidos[:n]
        m["paso"][filas] = paso
        m["t_ns"][filas] = time.time_ns()
        m["nb"][filas] = P if nb is None else np.asarray(nb)[:n]
        m["verif"][self.sobra] = False
        self._host("verificado_host", t1)
        self._host("verificado", t0)

    def cerrar(self) -> None:
        """Cierra el bloque en uso ya (lo que ``propuesto`` hace al llenarlo)."""
        self._cambiar()

    def _cerrar_abierto(self, fin: float) -> None:
        if self.base:
            # el otro bloque, libre (el escritor ya se lo llevo) para no descartarlo
            while not self.libre[1 - self.b] and time.monotonic() < fin:
                time.sleep(0.01)
            self._cambiar()

    def volcar(self, espera: float = 30.0) -> bool:
        """La orden ``volcar`` (entre pasos, en el hilo del paso): el bloque abierto
        y lo pendiente del escritor a disco ya, y espera a que esten escritos. La
        pide el panel antes de bajar el engine (el SIGTERM al grupo no pasa por
        ``atexit``). True: escrito."""
        fin = time.monotonic() + espera
        self._cerrar_abierto(fin)
        listo = threading.Event()
        try:
            self.cola.put((_VOLCAR, listo), timeout=max(fin - time.monotonic(), 0.1))
        except queue.Full:
            return False
        return listo.wait(max(fin - time.monotonic(), 0.1))

    def _marca_volcar(self) -> bool:
        try:
            self.cola.put_nowait((_VOLCAR, None))
            return True
        except queue.Full:
            # el escritor tiene trabajo en cola: lo pendiente sale con el proximo
            # fragmento lleno o la proxima orden
            return False

    def volcar_sin_espera(self) -> dict:
        """La orden ``volcar`` con ``esperar`` false (el entrenador en vivo, cada
        vuelta): sin frenar el paso ni esperar al escritor. Sin bloque abierto, solo la
        marca (el escritor escribe lo pendiente si hay; sin filas no escribe nada); con
        el engine quieto (``QUIETO_S`` sin propuestas), cierra el bloque ya; andando,
        el proximo ``propuesto`` lo cierra (lo propuesto en este paso todavia no se
        verifico) y pone la marca."""
        t0 = time.perf_counter_ns()
        abiertas = int(self.base)
        self.volcar_pendiente = False
        if not abiertas:
            modo, marca = "sin filas abiertas", self._marca_volcar()
        elif time.monotonic() - self.ultimo_propuesto > QUIETO_S:
            if self.libre[1 - self.b]:
                self._cambiar()
                modo = "cerrado"
            else:
                modo = "otro bloque en escritura"
            marca = self._marca_volcar()
        else:
            self.volcar_pendiente = True
            modo, marca = "al proximo paso", False
        self._host("volcar", t0)
        return {"modo": modo, "filas_abiertas": abiertas, "marca": marca,
                "us": (time.perf_counter_ns() - t0) / 1e3}

    def vaciar(self, espera: float = 10.0) -> None:
        """Al bajar el engine (``Vivo.cerrar``, sin pasos en curso): el bloque abierto
        al escritor y lo que el escritor tiene pendiente a disco, sin esperar a que
        se llene ni a ``CIERRE_S``. Con trafico continuo no se llama."""
        fin = time.monotonic() + espera
        self._cerrar_abierto(fin)
        try:
            self.cola.put(_FIN, timeout=max(fin - time.monotonic(), 0.1))
        except queue.Full:
            log.warning("[Q4 VIVO] corrector captura: al cerrar, cola llena")
            return
        self._hilo.join(max(fin - time.monotonic(), 0.1))
        if self._hilo.is_alive():
            log.warning("[Q4 VIVO] corrector captura: al cerrar, el escritor no "
                        "termino en %.0f s", espera)

    def _cambiar(self) -> None:
        t0 = time.perf_counter_ns()
        b, nfil, otro = self.b, self.base, 1 - self.b
        # todo lo propuesto en este bloque ya paso por ``verificado``
        self.fila_de.fill_(self.sobra)
        self.fila_np.fill(self.sobra)
        lo = b * self.BL
        if self.libre[otro]:
            if nfil:
                self._copiar(b, nfil)
            self.b = otro
        else:
            self.descartadas["bloque"] += int(self.meta_np["verif"][lo:lo + nfil].sum())
        lo = self.b * self.BL
        self.meta_np[lo:lo + self.BL] = np.zeros(self.BL, _META_HOST)
        if self.sht is not None:
            self.sht[lo:lo + self.BL].zero_()
        self.base = 0
        self.abierto = time.monotonic()
        self._host("cambiar", t0)

    def _copiar(self, b: int, nfil: int) -> None:
        lo = b * self.BL
        src = {"i": self.bi[lo:lo + nfil], "f32": self.b32[lo:lo + nfil],
               "f16": self.b16[lo:lo + nfil]}
        if self.h is not None:
            src["h"] = self.h[lo:lo + nfil].view(torch.int16)
        if self.xq is not None:
            src["xq"] = self.xq[lo:lo + nfil]
            src["sx"] = self.sx[lo:lo + nfil]
            src["cab_version"] = self.cver[lo:lo + nfil]
            src["htq"] = self.htq[lo:lo + nfil]
            src["sht"] = self.sht[lo:lo + nfil]
        if self.tver is not None:
            src["tabla_version"] = self.tver[lo:lo + nfil]
        dst = self.host[b]
        if self.arbol is not None:
            src.update(self.arbol.fuentes(lo, nfil))
            dst = {**dst, **self.arbol.host[b]}
        if self.cuda:
            cs = self.corriente
            cs.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(cs):
                for k, v in src.items():
                    dst[k][:nfil].copy_(v, non_blocking=True)
                self.ev[b].record(cs)
        else:
            for k, v in src.items():
                dst[k][:nfil].copy_(v)
        self.libre[b] = False
        try:
            self.cola.put_nowait((b, nfil))
            self.llamadas += 1
        except queue.Full:
            self.libre[b] = True
            self.descartadas["cola"] += int(
                self.meta_np["verif"][lo:lo + nfil].sum())

    def _host(self, parte: str, t0: int) -> None:
        self.host_ns[parte] += time.perf_counter_ns() - t0
        self.host_n[parte] += 1

    # --- fuera del paso (hilo escritor) -----------------------------------------------
    @staticmethod
    def _col(a: np.ndarray, offs: dict, nombre: str) -> np.ndarray:
        o, n, forma = offs[nombre]
        x = a[:, o:o + n]
        return x.reshape(len(a), *forma) if forma else x[:, 0]

    def _armar(self, item: tuple[int, int]) -> dict | None:
        """Las filas guardables de un bloque copiado (espera su copia); libera el
        bloque."""
        b, nfil = item
        try:
            if self.ev[b] is not None:
                self.ev[b].synchronize()
            hb = self.host[b]
            lo = b * self.BL
            mh = self.meta_np[lo:lo + nfil]
            ai = hb["i"][:nfil].numpy()
            ni = self.ni
            grupo = self._col(ai, self.oi, "grupo")
            ns = ai[:, ni + P + 1]
            vivas = mh["verif"] & (grupo == opciones.VIVO) & (ns > 0)
            ok = vivas & (mh["nb"] > 0)
            self.descartadas["sin_borrador"] += int((vivas & ~ok).sum())
            if not ok.any():
                return None
            ai = ai[ok]
            a32 = hb["f32"][:nfil].numpy()[ok]
            a16 = hb["f16"][:nfil].numpy()[ok]
            mh = mh[ok]
            m = int(ok.sum())
            meta = np.zeros(m, F.META)
            meta["t_ns"] = mh["t_ns"]
            meta["paso"] = mh["paso"]
            meta["pedido"] = mh["pedido"]
            meta["nb"] = mh["nb"]
            meta["tramo"] = self._col(ai, self.oi, "tramo")
            meta["grupo"] = self._col(ai, self.oi, "grupo")
            meta["ns"] = ai[:, ni + P + 1]
            mp = self._col(a32, self.o32, "mp")
            for i, k in enumerate(META_PLACA):
                meta[k] = mp[:, i]
            meta["tau"] = self._col(a32, self.o32, "tau")
            meta["minp_mult"] = self._col(a32, self.o32, "minp_mult")
            meta["ranura"] = self._col(ai, self.oi, "ranura")
            meta["version"] = self._col(ai, self.oi, "version")
            filas = {"meta": meta,
                     "emit": np.ascontiguousarray(ai[:, ni:ni + P + 1])}
            for k in F.CAMPOS:
                if k == "emit":
                    continue
                src = (ai, self.oi) if k in self.oi else (
                    (a32, self.o32) if k in self.o32 else (a16, self.o16))
                filas[k] = np.ascontiguousarray(self._col(src[0], src[1], k)).astype(
                    F.CAMPOS[k][1])
            if "h" in hb:
                filas[F.CAMPO_H] = np.ascontiguousarray(hb["h"][:nfil].numpy()[ok])
            for k in F.CAMPOS_CABEZA:
                if k in hb:
                    filas[k] = np.ascontiguousarray(hb[k][:nfil].numpy()[ok])
            for k in F.CAMPOS_HTARGET:
                if k in hb:
                    filas[k] = np.ascontiguousarray(hb[k][:nfil].numpy()[ok])
            if self.arbol is not None:
                from vllm.idiotsavant.vivo import arbol_vivo

                filas.update(self.arbol.armar(self.arbol.host[b], nfil, ok))
                acum = arbol_vivo.contar(
                    filas, hb["tabla_version"][:nfil].numpy()[ok]
                    if "tabla_version" in hb else None)
                self.arbol.bloques += 1
                if (self.arbol.bloques - 1) % arbol_vivo.LINEA_CADA == 0:
                    log.info("%s", arbol_vivo.linea(acum))
                    log.info("%s", arbol_vivo.linea_tramo(arbol_vivo.por_tramo()))
                self.arbol.ultimo = acum
            self.filas += m
            # por tramo (el de la primera posicion), para ``vllm:q4_vivo_capa_datos``:
            # solo las filas que el entrenador puede usar (con pedido; las de pedido
            # -1, los chequeos de salud, las descarta)
            con = meta["pedido"] >= 0
            self.filas_sin_pedido += int((~con).sum())
            np.add.at(self.datos_tramo,
                      np.minimum(meta["tramo"][con, 0], len(opciones.TRAMOS) - 1), 1)
            return filas
        finally:
            self.libre[b] = True

    def _escribir(self, pend: list[dict]) -> None:
        todo = {k: np.concatenate([p[k] for p in pend]) for k in pend[0]}
        self.carpeta.mkdir(parents=True, exist_ok=True)
        try:
            F.escribir_fragmento(self.carpeta, self.fragmentos, todo)
        except Exception:
            # sin dejar el .parcial (si no, el mismo numero falla siempre)
            parcial = self.carpeta / f"{self.fragmentos:06d}{F.PARCIAL}"
            shutil.rmtree(parcial, ignore_errors=True)
            raise
        self.fragmentos += 1

    def _escritor(self) -> None:
        pend: list[dict] = []
        n = 0
        ultimo = time.monotonic()
        try:   # al arrancar: .parcial huerfanos y tope de disco
            self.borrados.update(F.rotar(self.raiz, self.corr.disco_gb))
        except OSError as e:
            log.warning("[Q4 VIVO] corrector captura: rotar: %s", e)
        while True:
            try:
                item = self.cola.get(timeout=5.0)
            except queue.Empty:
                item = None
            final = item is _FIN
            volcar = isinstance(item, tuple) and item[0] is _VOLCAR
            listo = item[1] if volcar else None
            if final or volcar:
                item = None
            if item is not None:
                try:
                    f = self._armar(item)
                except Exception as e:  # noqa: BLE001 - la captura no frena el paso
                    log.warning("[Q4 VIVO] corrector captura: %s: %s",
                                type(e).__name__, e)
                    self.descartadas["armar"] += 1
                    f = None
                if f is not None:
                    pend.append(f)
                    n += len(f["meta"])
            if n and (final or volcar or n >= F.FRAGMENTO_FILAS
                      or time.monotonic() - ultimo > 600):
                try:
                    self._escribir(pend)
                except Exception as e:  # noqa: BLE001 - la captura no frena el paso
                    log.warning("[Q4 VIVO] corrector captura: %s: %s",
                                type(e).__name__, e)
                    self.descartadas["escritura"] += n
                try:
                    self.borrados.update(F.rotar(self.raiz, self.corr.disco_gb))
                except OSError as e:
                    log.warning("[Q4 VIVO] corrector captura: rotar: %s", e)
                pend, n = [], 0
                ultimo = time.monotonic()
            if listo is not None:
                listo.set()
            if final:
                return

    def resumen(self) -> dict:
        return {"carpeta": str(self.carpeta), "filas": self.filas,
                "filas_sin_pedido": self.filas_sin_pedido,
                "descartadas": dict(self.descartadas),
                # pasos por el camino de referencia (entrada no contigua)
                "no_contiguo": dict(self.no_contiguo),
                "calentado": self.calentado,
                "fragmentos": self.fragmentos, "borrados": dict(self.borrados),
                "en_vuelo": sum(not x for x in self.libre),
                "bloque": self.BL, "bloques_copiados": self.llamadas,
                # ms de host por llamada de cada parte (sin la placa: si una
                # sincroniza, aca se ve el paso entero)
                "host_ms_por_llamada": {k: self.host_ns[k] / 1e6 / self.host_n[k]
                                        for k in self.host_n},
                "llamadas": dict(self.host_n),
                "bytes_por_fila": F.bytes_por_fila(self.corr.H if self.h is not None
                                                   else 0, cabeza=self.cab),
                "cabeza": self.cab}
