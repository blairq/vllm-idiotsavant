# SPDX-License-Identifier: Apache-2.0
"""Contadores de la copia (``VLLM_Q4_VIVO_COPIA``, desactivada por defecto).

Mide, sin cambiar la propuesta ni la salida, cuanto habria aceptado en cada paso
una propuesta que copia la continuacion de la ultima aparicion de los ultimos 8
tokens (en el prompt o en lo emitido), contra lo que acepto el borrador. En todos
los rangos (las lineas del registro, solo en el principal), fuera de los grafos y
sin sincronizar (los kernels en ``copia_kernels.py``; la referencia en torch, aca,
la usan las pruebas). Ademas deja en ``cont``/``lc`` la copia del paso que viene
(la ultima aparicion (< ancla) de los 8 tokens que terminan en el ancla nueva y
c[o] = token e + 1 + o, o < lc = min(P, ancla - e)), con su suma de control
``capa``; la leian las senales ``copia`` y ``copia_hay`` de la version 5 de la
capa. Desde la version 6 (18-12, orden del dueno) la capa no las lee: queda
calculada y sin lector, solo con esta opcion prendida.

Por ranura de pedido:

* ``tabla`` ``[ranuras, 2**BITS]`` int32: lugar = mezcla de los 8 tokens que
  terminan en la posicion e, valor = la e mas grande (la aparicion mas nueva), -1
  vacio. Se carga con todo lo que entra (``prefill``) en la primera verificacion
  despues de ``entrar`` (cuando ``all_token_ids`` ya lo tiene) y, en cada
  verificacion, con las ventanas que terminan en lo conocido; la que termina en el
  ultimo token entra despues de buscarla (es la clave del paso siguiente).
* Al verificar el paso que empieza en ``q``: q es ``req_states.total_len`` de la
  ranura, leido en ``verificado`` (antes de ``post_update``, que escribe lo
  muestreado en ``all_token_ids[q ..]`` y suma ``ns``), asi que q y ``todos``
  vienen del mismo lugar. Si ``todos[q - 1]`` no es el ultimo token muestreado en
  el paso anterior de la ranura, suma ``desfases`` (tiene que quedar en 0). La
  clave son los tokens q-8 .. q-1. Si la tabla da e y los 8 tokens que terminan
  en e son los mismos (si no, ``colisiones``), la copia es ``todos[e+1 ..
  e+lc]``, ``lc = min(P, q-1-e)``; su origen es el prompt si e + 1 <
  ``prompt_len`` y lo emitido si no.
* m = tokens seguidos de la copia iguales a lo emitido desde q; a = aceptados del
  borrador en ese paso (``ns - 1``). La copia se cierra cuando lo emitido llega a
  q + lc o aparece un token distinto antes (``ANILLO`` copias abiertas por ranura;
  una abierta pisada suma ``pisadas``, que tiene que quedar en 0) o al quitar el
  pedido, con lo emitido hasta ahi (``cortadas``).

Cuentas (int64, desde el arranque): ``pasos[tramo] = (pasos con borrador
verificado, suma de a)``; ``cel[tramo, origen] = (copias, suma de m, suma de a,
pasos con m > a, suma de max(m, a) - a)``; ``glob = (colisiones, pisadas,
cortadas, desfases)``. La carga del prompt se mide en la placa (eventos) por
pedido. No se guarda texto ni ids en disco: solo las lineas ``[Q4 VIVO COPIA]``
del registro.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from vllm.idiotsavant.vivo import opciones
from vllm.logger import init_logger

log = init_logger(__name__)

VENTANA = 8
ANILLO = 8
CAMPOS = 6
LMAX = 16  # tope de lc (POSICIONES_MAX)
BITS = 20
BLOQUE = 1024
INFORME = 1000  # verificaciones entre bloques de lineas [Q4 VIVO COPIA]
FNV_0, FNV_P, MEZ, M31 = 0x2545F491, 16777619, 0x2C1B3C6D, 0x7FFFFFFF
ORIGENES = ("prompt", "emitido")
CEL = ("copias", "m", "a", "m_mayor", "ganancia")
GLOB = ("colisiones", "pisadas", "cortadas", "desfases")
CAPA = ("filas", "con_copia", "suma_lc")
NT = len(opciones.TRAMOS)


def plegar(ventana) -> int:
    h = FNV_0
    for t in ventana:
        h = ((h ^ int(t)) * FNV_P) & M31
    return h


def lugar(h: int, tab: int) -> int:
    h ^= h >> 15
    h = (h * MEZ) & M31
    h ^= h >> 12
    return h & (tab - 1)


def evaluar(tok_en, q: int, p: int, lc: int, disp: int) -> tuple[int, bool]:
    """(m, cerrada): ``tok_en(t)`` da el token de la posicion t (< ``disp``)."""
    primero = lc
    for o in range(lc):
        if q + o >= disp or tok_en(p + 1 + o) != tok_en(q + o):
            primero = o
            break
    cerrada = q + lc <= disp or (primero < lc and q + primero < disp)
    return primero, cerrada


class Copia:
    def __init__(self, max_num_reqs: int, P: int, device: torch.device,
                 bits: int = BITS, kernels: bool | None = None,
                 rango: int = 0) -> None:
        if not 1 <= P <= LMAX:
            raise ValueError(f"VLLM_Q4_VIVO_COPIA: posiciones {P} (van de 1 a {LMAX})")
        self.P = P
        # el bloque entero de lineas, solo el principal; la de control, todos
        self.rango = int(rango)
        self.informar = self.rango == 0
        self.device = torch.device(device)
        self.tab = 1 << bits
        self.kernels = (self.device.type == "cuda") if kernels is None else kernels
        n = max_num_reqs
        i32 = dict(dtype=torch.int32, device=self.device)
        i64 = dict(dtype=torch.int64, device=self.device)
        self.tabla = torch.full((n, self.tab), -1, **i32)
        # ultimo token muestreado por ranura (-1: ninguno desde que entro)
        self.ultimo = torch.full((n,), -1, **i32)
        self.prompt = torch.zeros(n, **i32)
        self.anillo = torch.zeros(n, ANILLO, CAMPOS, **i32)
        self.cuenta = torch.zeros(n, **i32)
        self.pasos = torch.zeros(NT, 2, **i64)
        self.cel = torch.zeros(NT, 2, len(CEL), **i64)
        self.glob = torch.zeros(len(GLOB), **i64)
        # la copia del paso que viene (la leian las senales de la version 5; desde
        # la 6, sin lector): c[0 .. lc) desde el ancla nueva; lc 0 sin copia (una
        # fila de sobra: siempre sin copia)
        self.cont = torch.full((n + 1, P), -1, **i32)
        self.lc = torch.zeros(n + 1, **i32)
        # suma de control de lo que queda para la capa (CAPA): filas que pasaron
        # por el paso 4, cuantas con copia y la suma de lc; igual en los rangos
        self.capa = torch.zeros(len(CAPA), **i64)
        self._nb_cero = torch.zeros(n, **i32)
        self._nb_pool = None
        if self.device.type == "cuda":
            from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool

            self._nb_pool = UvaBufferPool(n, torch.int32)
        self.pendientes: dict[int, tuple[int, int]] = {}
        self.tok: torch.Tensor | None = None
        self.total: torch.Tensor | None = None
        self.cargas = 0
        self.tokens_cargados = 0
        self.ms_placa: list[float] = []
        self._eventos: deque = deque()
        self.llamadas = 0

    # --- enganches ---------------------------------------------------------------
    def entrar(self, r: int, largo: int, prompt_len: int) -> None:
        """El pedido entra en la ranura ``r`` con ``largo`` tokens (prompt y, en la
        vuelta de un desalojo, lo ya emitido): se carga en la verificacion que viene,
        cuando ``all_token_ids`` ya los tiene."""
        self.pendientes[r] = (int(largo), int(prompt_len))

    def verificado(self, idx: torch.Tensor, smp: torch.Tensor, ns: torch.Tensor,
                   nb: np.ndarray | None, tok: torch.Tensor, total: torch.Tensor,
                   tramo_req: torch.Tensor) -> None:
        """``idx`` [n] ranuras (negativas: sin pedido), ``smp`` [n, C] y ``ns`` [n]
        lo muestreado, ``nb`` [n] (numpy) el largo del borrador verificado (None: sin
        borradores), ``tok`` ``all_token_ids`` y ``total`` ``total_len`` (los dos
        sin lo de este paso: antes de ``post_update``)."""
        self.tok, self.total = tok, total
        self._cargar()
        n = int(idx.shape[0])
        if n == 0:
            return
        nb_t = self._nb(nb, n)
        if self.kernels:
            from vllm.idiotsavant.vivo.copia_kernels import copia_paso_kernel

            copia_paso_kernel[(n,)](
                idx, smp, smp.stride(0), ns, nb_t, tok, tok.stride(0), self.tabla,
                total, self.ultimo, self.prompt, tramo_req, self.anillo,
                self.cuenta, self.pasos, self.cel, self.glob, self.cont, self.lc,
                self.capa, self.P, int(smp.shape[1]), TAB=self.tab, LMAX=LMAX)
        else:
            self._paso_ref(idx, smp, ns, nb_t, tok, total, tramo_req)
        self.llamadas += 1
        if self.llamadas % INFORME == 0:
            if self.informar:
                for x in self.lineas():
                    log.warning("[Q4 VIVO COPIA] %s", x)
            log.warning("[Q4 VIVO COPIA] %s", linea_control(self.control()))

    def quitar(self, r: int) -> None:
        """El pedido de la ranura ``r`` termino o se desalojo: cierra lo abierto con
        lo emitido hasta ahi."""
        self.pendientes.pop(r, None)
        self.lc[r] = 0
        if self.tok is None or self.total is None:
            return
        if self.kernels:
            from vllm.idiotsavant.vivo.copia_kernels import copia_cerrar_kernel

            copia_cerrar_kernel[(1,)](self.tok, self.tok.stride(0), r, self.total,
                                      self.anillo, self.cel, self.glob, LMAX=LMAX)
        else:
            self._cerrar_ref(r)

    # --- carga del prompt -----------------------------------------------------------
    def _cargar(self) -> None:
        if not self.pendientes:
            return
        tok = self.tok
        en_placa = self.device.type == "cuda"
        for r, (largo, prompt_len) in sorted(self.pendientes.items()):
            ev = None
            if en_placa and self.informar:
                ev = (torch.cuda.Event(enable_timing=True),
                      torch.cuda.Event(enable_timing=True))
                ev[0].record()
            self.tabla[r].fill_(-1)
            self.anillo[r].zero_()
            self.cuenta[r] = 0
            self.ultimo[r] = -1
            self.cont[r].fill_(-1)
            self.lc[r] = 0
            self.prompt[r] = prompt_len
            n = largo - 1
            if n > 7:
                if self.kernels:
                    from vllm.idiotsavant.vivo import copia_kernels

                    rejilla = ((n - 7 + BLOQUE - 1) // BLOQUE,)
                    copia_kernels.copia_cargar_kernel[rejilla](
                        tok, tok.stride(0), self.tabla, r, n, TAB=self.tab,
                        BLOQUE=BLOQUE)
                else:
                    self._cargar_ref(r, n)
            if ev is not None:
                ev[1].record()
                self._eventos.append(ev)
            self.cargas += 1
            self.tokens_cargados += largo
        self.pendientes.clear()

    def _medir(self) -> None:
        while self._eventos and self._eventos[0][1].query():
            a, b = self._eventos.popleft()
            self.ms_placa.append(a.elapsed_time(b))
        if len(self.ms_placa) > 1024:
            del self.ms_placa[:-1024]

    def _nb(self, nb: np.ndarray | None, n: int) -> torch.Tensor:
        if nb is None:
            return self._nb_cero[:n]
        x = np.ascontiguousarray(np.asarray(nb[:n], dtype=np.int32))
        if self._nb_pool is not None:
            return self._nb_pool.copy_to_uva(x)
        return torch.from_numpy(x.copy()).to(self.device)

    # --- referencia en torch (las pruebas) ------------------------------------------
    def _cargar_ref(self, r: int, n: int) -> None:
        fila = self.tok[r].tolist()
        tabla = self.tabla[r]
        for e in range(7, n):
            b = lugar(plegar(fila[e - 7:e + 1]), self.tab)
            if e > int(tabla[b]):
                tabla[b] = e

    def _paso_ref(self, idx, smp, ns, nb, tok, total, tramo_req) -> None:
        idx_l, ns_l, nb_l = idx.tolist(), ns.tolist(), nb.tolist()
        smp_l = smp.tolist()
        for i, r in enumerate(idx_l):
            n_s = int(ns_l[i])
            if r < 0 or n_s <= 0:
                continue
            L0 = int(total[r])
            disp = L0 + n_s
            fila = tok[r].tolist()
            emit = smp_l[i]
            u = int(self.ultimo[r])
            if u >= 0 and int(fila[L0 - 1]) != u:
                self.glob[3] += 1
            self.ultimo[r] = int(emit[n_s - 1])

            def tok_en(t: int, fila=fila, emit=emit, L0=L0) -> int:
                return int(fila[t]) if t < L0 else int(emit[t - L0])

            cu = int(self.cuenta[r])
            nuevo = cu % ANILLO
            pisada = False
            for e in range(ANILLO):
                q, p, lc, a, celda, abierta = self.anillo[r, e].tolist()
                if not abierta:
                    continue
                m, cerrada = evaluar(tok_en, q, p, lc, disp)
                if cerrada:
                    self._contar_ref(celda, m, a)
                    self.anillo[r, e, 5] = 0
                elif e == nuevo:
                    pisada = True
            tr = int(tramo_req[r])
            a = n_s - 1
            if nb_l[i] > 0:
                self.pasos[tr, 0] += 1
                self.pasos[tr, 1] += a
            if nb_l[i] > 0 and L0 > VENTANA:
                clave = fila[L0 - VENTANA:L0]
                pe = int(self.tabla[r, lugar(plegar(clave), self.tab)])
                if pe >= 0:
                    if fila[pe - 7:pe + 1] == clave:
                        lc = min(self.P, L0 - 1 - pe)
                        celda = tr * 2 + int(pe + 1 >= int(self.prompt[r]))
                        m, cerrada = evaluar(tok_en, L0, pe, lc, disp)
                        if cerrada:
                            self._contar_ref(celda, m, a)
                        else:
                            if pisada:
                                self.glob[1] += 1
                            self.anillo[r, nuevo] = torch.tensor(
                                [L0, pe, lc, a, celda, 1], dtype=torch.int32)
                            self.cuenta[r] = cu + 1
                    else:
                        self.glob[0] += 1
            for j in range(n_s):
                fin = L0 - 1 + j
                if fin < 7:
                    continue
                b = lugar(plegar([tok_en(t) for t in range(fin - 7, fin + 1)]),
                          self.tab)
                if fin > int(self.tabla[r, b]):
                    self.tabla[r, b] = fin
            # la copia del paso que viene (ver el docstring del modulo)
            ancla = disp - 1
            self.cont[r] = -1
            self.lc[r] = 0
            if ancla >= 7:
                clave = [tok_en(t) for t in range(ancla - 7, ancla + 1)]
                pe = int(self.tabla[r, lugar(plegar(clave), self.tab)])
                if pe >= 0 and [tok_en(t) for t in range(pe - 7, pe + 1)] == clave:
                    lc = min(self.P, ancla - pe)
                    self.cont[r, :lc] = torch.tensor(
                        [tok_en(pe + 1 + o) for o in range(lc)], dtype=torch.int32)
                    self.lc[r] = lc
            self.capa[0] += 1
            self.capa[1] += int(self.lc[r]) > 0
            self.capa[2] += int(self.lc[r])

    def _cerrar_ref(self, r: int) -> None:
        L = int(self.total[r])
        fila = self.tok[r].tolist()
        for e in range(ANILLO):
            q, p, lc, a, celda, abierta = self.anillo[r, e].tolist()
            if not abierta:
                continue
            m, cerrada = evaluar(lambda t: int(fila[t]), q, p, lc, L)
            self._contar_ref(celda, m, a)
            self.glob[2] += int(not cerrada)
            self.anillo[r, e, 5] = 0

    def _contar_ref(self, celda: int, m: int, a: int) -> None:
        c = self.cel.view(-1, len(CEL))[celda]
        c[0] += 1
        c[1] += m
        c[2] += a
        c[3] += int(m > a)
        c[4] += max(m - a, 0)

    # --- lineas del registro -----------------------------------------------------
    def cuentas(self) -> dict:
        """Las cuentas en el host (sincroniza: solo cada ``INFORME`` pasos)."""
        self._medir()
        ms = self.ms_placa
        return {
            "pasos": self.pasos.tolist(), "cel": self.cel.tolist(),
            "glob": dict(zip(GLOB, self.glob.tolist())),
            "cargas": self.cargas, "tokens_cargados": self.tokens_cargados,
            "ms_medidos": len(ms), "ms_medio": (sum(ms) / len(ms)) if ms else None,
            "ms_max": max(ms) if ms else None,
        }

    def control(self) -> dict:
        """Lo que tiene que ser igual en todos los rangos (sincroniza): llamadas,
        pasos con borrador, desfases y la suma de control de lo que queda para la
        capa (``CAPA``). Va en ``/vivo/estado`` (``copia`` de cada rango) y en la
        linea ``rango R ...``."""
        capa = dict(zip(CAPA, self.capa.tolist()))
        return {"rango": self.rango, "llamadas": self.llamadas,
                "pasos": int(self.pasos[:, 0].sum().item()),
                "desfases": int(self.glob[GLOB.index("desfases")].item()), **capa}

    def lineas(self) -> list[str]:
        c = self.cuentas()
        g = c["glob"]
        ms = (f"{c['ms_medio']:.3f} ms por pedido en la placa (max "
              f"{c['ms_max']:.3f}, {c['ms_medidos']} medidos)"
              if c["ms_medio"] is not None else "sin medir")
        tokens = c["tokens_cargados"] // max(c["cargas"], 1)
        copias = sum(x[0] for t in c["cel"] for x in t)
        buscadas = copias + g["colisiones"]
        pct = f"{100 * g['colisiones'] / buscadas:.2f} %" if buscadas else "-"
        out = [f"pasos {sum(x[0] for x in c['pasos'])}; perdidas por colision "
               f"{g['colisiones']} de {buscadas} ({pct}); pisadas {g['pisadas']}, "
               f"cortadas {g['cortadas']}, desfases {g['desfases']}",
               f"carga del prompt: {c['cargas']} pedidos, {tokens} tokens por pedido, "
               f"{ms}"]
        for t, nombre in enumerate(opciones.TRAMOS):
            pasos, suma_a = c["pasos"][t]
            for o, org in enumerate(ORIGENES):
                n, m, a, mayor, gan = c["cel"][t][o]
                out.append(f"{nombre} {org}: copias {n} m {m} a {a} m>a {mayor} "
                           f"ganancia {gan}; tramo: pasos {pasos} a {suma_a}")
        return out


CAMPOS_CONTROL = ("llamadas", "pasos", "desfases", *CAPA)


def linea_control(c: dict) -> str:
    """La linea de control de un rango (``vivo_engine`` la compara entre rangos)."""
    return (f"rango {c['rango']} llamadas {c['llamadas']}: pasos {c['pasos']}, "
            f"desfases {c['desfases']}, para la capa filas {c['filas']} con copia "
            f"{c['con_copia']} suma lc {c['suma_lc']}")


def instalar(max_num_reqs: int, P: int, device: torch.device,
             rango: int = 0) -> Copia:
    c = Copia(max_num_reqs, P, device, rango=rango)
    log.warning("[Q4 VIVO COPIA] rango %d: instalada", c.rango)
    if c.informar:
        log.warning("[Q4 VIVO COPIA] instalada: tabla de %d lugares por ranura "
                    "(%d ranuras, %.1f MiB), ventana %d, %d posiciones; cuenta y "
                    "deja la copia del paso que viene (sin relacion con la capa)",
                    c.tab, max_num_reqs, c.tabla.numel() * 4 / 2**20, VENTANA, P)
    return c
