# SPDX-License-Identifier: Apache-2.0
"""La cola del Qwen4 del paso anterior para las senales ``qw_prev``, ``qw_prev_hay``
y ``qw_top`` de la capa correctora (version 6; ``corrector_formato.CONTEXTO_QWPREV``).

Va con la capa (``corrector.Corrector`` la instala, sin opcion propia): sin la capa
no se instala nada ni se lanza ningun kernel. En todos los rangos (las senales
tienen que ser las mismas; los logits verificados son los completos en todos: el
``LogitsProcessor`` del Qwen4 los junta con all-gather), fuera de los grafos y sin
sincronizar (kernels en ``qwprev_kernels.py``; la referencia en torch, aca).

* ``rechazo`` (gancho del rechazo, ``control.Vivo._rechazo_corrector`` y, con la
  captura completa, ``Vivo.rechazo``): ``rechazo_lse_kernel`` con ``ARG`` (el log
  sum exp por tramos del vocabulario y el indice del maximo, en una pasada) y
  ``qwprev_fila_kernel`` (lse, log p de los 16 de la posicion de cada fila del
  borrador y el mas probable) a lo provisorio de la ranura. Devuelve los tramos,
  que la captura liviana del rango 0 usa sin volver a recorrer el vocabulario.
* ``verificado`` (``qwprev_paso_kernel``): lo provisorio de la fila i = ns + j a
  lo guardado de la ranura en j (ver el modulo de los kernels).
* ``entrar``: el pedido nuevo en la ranura empieza sin nada (``n`` = 0).

Control (igual en todos los rangos): ``ctl`` = (filas guardadas, suma de los tokens
guardados, suma de sus log p cuantizadas ``trunc(max(lp, -1000) * 1024)``, suma de
los mas probables), con las de la hoja; ``control()`` en ``/vivo/estado``
(``qwprev``) y la linea ``[Q4 VIVO QWPREV] rango R ...`` cada ``INFORME``
verificaciones.
"""

from __future__ import annotations

import itertools

import torch

from vllm.idiotsavant.vivo import corrector_formato as F
from vllm.logger import init_logger

log = init_logger(__name__)

P, K = F.P, F.K
NPART = 16           # los tramos del log sum exp (los de corrector.NPART)
INFORME = 1000       # verificaciones entre lineas de control
CTL = ("filas", "suma_tokens", "suma_lp", "suma_top")
PISO, ESCALA = -1000.0, 1024.0


def cuantizar(lp: torch.Tensor) -> int:
    """La suma de log p del control: ``trunc(max(lp, -1000) * 1024)`` por valor."""
    x = (lp.float().clamp(min=PISO) * ESCALA).to(torch.int64)
    return int(x.sum())


class QwPrev:
    def __init__(self, max_num_reqs: int, device: torch.device,
                 rango: int = 0) -> None:
        n = max_num_reqs + 1          # y la ranura de sobra (nunca guarda nada)
        dev = torch.device(device)
        self.dev = dev
        self.rango = int(rango)
        self.max_num_reqs = max_num_reqs
        i32 = dict(dtype=torch.int32, device=dev)
        f32 = dict(dtype=torch.float32, device=dev)
        # lo provisorio del paso: [ranura, fuente (0 cadena, 1 hoja), paso]
        self.s_tok = torch.zeros(n, 2, P, K, **i32)
        self.s_lp = torch.zeros(n, 2, P, K, **f32)
        self.s_top = torch.zeros(n, 2, P, **i32)
        self.s_toplp = torch.zeros(n, 2, P, **f32)
        self.s_ok = torch.zeros(n, 2, P, **i32)
        # lo guardado para el paso que viene: [ranura, j (P: la hoja de j = 0)]
        self.tok = torch.full((n, P + 1, K), -1, **i32)
        self.lp = torch.zeros(n, P + 1, K, **f32)
        self.top = torch.full((n, P + 1), -1, **i32)
        self.toplp = torch.zeros(n, P + 1, **f32)
        self.n = torch.zeros(n, **i32)
        self.hoja = torch.zeros(n, **i32)
        self.ctl = torch.zeros(len(CTL), dtype=torch.int64, device=dev)
        self._part: torch.Tensor | None = None
        self._arg: torch.Tensor | None = None
        self._br = max(16, 1 << (n - 1).bit_length())
        self.llamadas = 0
        self.calentado: dict | None = None
        log.warning("[Q4 VIVO QWPREV] rango %d: instalada (%d ranuras, %d posiciones)",
                    self.rango, max_num_reqs, P)

    # --- enganches -------------------------------------------------------------
    def entrar(self, r: int) -> None:
        """Pedido nuevo (o de vuelta de un desalojo) en la ranura ``r``: nada
        guardado ni provisorio."""
        self.n[r] = 0
        self.hoja[r] = 0
        self.s_ok[r] = 0

    def rechazo(self, x: torch.Tensor, cu: torch.Tensor, estado: torch.Tensor,
                paso: torch.Tensor, cache: torch.Tensor, arbol: tuple | None,
                kernels: bool) -> torch.Tensor | None:
        """``x`` los logits procesados del rechazo [filas, vocabulario] (en su
        tipo), ``cu`` las filas acumuladas por pedido, ``estado``/``paso`` ranura y
        posicion de cada fila, ``cache`` los candidatos del borrador [ranuras, P,
        16], ``arbol`` los tres pasos de ``arbol_vivo.pasos_rechazo`` (None sin
        arbol). Devuelve los tramos del log sum exp (None por la referencia o con
        logits no contiguos)."""
        filas = x.shape[0]
        if filas == 0:
            return None
        pasos = (paso, paso, None) if arbol is None else arbol
        if not kernels or x.stride(1) != 1:
            self._rechazo_ref(x, cu, estado, pasos, cache)
            return None
        from vllm.idiotsavant.vivo.corrector_kernels import rechazo_lse_kernel
        from vllm.idiotsavant.vivo.qwprev_kernels import qwprev_fila_kernel

        if cache.stride(2) != 1:
            cache = cache.contiguous()
        if self._part is None or self._part.shape[0] < filas:
            m = max(filas, 64)
            self._part = torch.empty(m, NPART, 2, dtype=torch.float32,
                                     device=x.device)
            self._arg = torch.empty(m, NPART, dtype=torch.int32, device=x.device)
        nreq = cu.shape[0] - 1
        vocab = x.shape[1]
        rechazo_lse_kernel[(filas, NPART)](
            x, x.stride(0), vocab, -(-vocab // NPART), cu, nreq, estado, pasos[0],
            self._part, self._arg, P=P, NPART=NPART, BR=self._br, BV=1024,
            ARG=True, num_warps=4)
        for fuente, p_ in ((0, pasos[1]), (1, pasos[2])):
            if p_ is None:
                continue
            qwprev_fila_kernel[(filas,)](
                x, x.stride(0), vocab, cu, nreq, estado, p_, self._part, self._arg,
                cache, cache.stride(0), cache.stride(1), self.s_tok, self.s_lp,
                self.s_top, self.s_toplp, self.s_ok, FUENTE=fuente, P=P, K=K,
                NPART=NPART, BR=self._br, num_warps=1)
        return self._part

    def verificado(self, idx: torch.Tensor, ns: torch.Tensor, kernels: bool) -> None:
        """``idx`` [n] ranuras del lote (negativas: sin pedido) y ``ns`` [n] lo
        muestreado de cada una en este paso."""
        n = int(idx.shape[0])
        if n == 0:
            return
        from vllm.idiotsavant.vivo import arbol_vivo

        st = None
        if arbol_vivo.en_arbol():
            st = arbol_vivo._estados.get(idx.device)
        if kernels:
            self._paso_kernel(idx, ns, st, n)
        else:
            self._paso_ref(idx, ns, st)
        self.llamadas += 1
        if self.llamadas % INFORME == 0:
            log.warning("[Q4 VIVO QWPREV] %s", linea_control(self.control()))

    def _paso_kernel(self, idx, ns, st, n: int) -> None:
        from vllm.idiotsavant.vivo.qwprev_kernels import qwprev_paso_kernel

        if st is None:
            padre, tau, acepta, T = self.n, self.n, self.n, 1
        else:
            padre, tau, acepta, T = st.padre, st.tau, st.acepta, st.T
        qwprev_paso_kernel[(n,)](
            idx, ns, self.s_tok, self.s_lp, self.s_top, self.s_toplp, self.s_ok,
            self.tok, self.lp, self.top, self.toplp, self.n, self.hoja, self.ctl,
            padre, tau, acepta, P=P, K=K, PB=_pot2(P), ARBOL=st is not None, T=T,
            TB=_pot2(T), num_warps=1)

    # --- referencia en torch (la CPU y las pruebas) -------------------------------
    def _rechazo_ref(self, x, cu, estado, pasos, cache) -> None:
        filas = x.shape[0]
        cu64 = cu.to(torch.int64).cpu()
        e_l = estado.to(torch.int64).cpu().tolist()
        xf = x.float()
        lse = torch.logsumexp(xf, -1)
        mx, top = xf.max(-1)
        for fuente, p_ in ((0, pasos[1]), (1, pasos[2])):
            if p_ is None:
                continue
            p_l = p_.to(torch.int64).cpu().tolist()
            for j in range(filas):
                req = int(torch.searchsorted(cu64[1:], torch.tensor(j), right=True))
                nfil = int(cu64[req + 1] - cu64[req])
                e, p = e_l[j], p_l[j]
                if not (p < nfil - 1 and p < P and e >= 0):
                    continue
                ids = cache[e, p].to(torch.int64).clamp(0, x.shape[1] - 1)
                self.s_tok[e, fuente, p] = ids.to(torch.int32)
                self.s_lp[e, fuente, p] = xf[j, ids] - lse[j]
                finito = bool(mx[j] > float("-inf"))
                self.s_top[e, fuente, p] = int(top[j]) if finito else -1
                self.s_toplp[e, fuente, p] = mx[j] - lse[j]
                self.s_ok[e, fuente, p] = 1

    def _paso_ref(self, idx, ns, st) -> None:
        for i, r in enumerate(idx.tolist()):
            if r < 0:
                continue
            nsi = int(ns[i])
            lim = P
            if st is not None:
                pad = st.padre[r].to(torch.int64)
                f = torch.arange(st.T, device=pad.device)
                cad = (pad == f - 1) | (f == 0)
                lim = min(lim, int(cad.sum()) - 1)
            n = 0
            while (n < P and nsi + n < lim
                   and int(self.s_ok[r, 0, nsi + n]) != 0):
                n += 1
            filas, tops, toplps, lps, toks = [], [], [], [], []
            for j in range(n):
                i_ = nsi + j
                self.tok[r, j] = self.s_tok[r, 0, i_]
                self.lp[r, j] = self.s_lp[r, 0, i_]
                self.top[r, j] = self.s_top[r, 0, i_]
                self.toplp[r, j] = self.s_toplp[r, 0, i_]
                filas.append(j)
            self.n[r] = n
            hoja = 0
            if st is not None:
                tau = int(st.tau[r])
                hay = bool(((~cad) & (pad == tau)).any())
                q = tau + 1
                if (int(st.acepta[r]) == 0 and hay and 0 <= q < P
                        and int(self.s_ok[r, 1, q]) != 0):
                    hoja = 1
                    self.tok[r, P] = self.s_tok[r, 1, q]
                    self.lp[r, P] = self.s_lp[r, 1, q]
                    self.top[r, P] = self.s_top[r, 1, q]
                    self.toplp[r, P] = self.s_toplp[r, 1, q]
                    filas.append(P)
            self.hoja[r] = hoja
            for j in filas:
                toks.append(self.tok[r, j].to(torch.int64).sum())
                lps.append(cuantizar(self.lp[r, j])
                           + cuantizar(self.toplp[r, j:j + 1]))
                tops.append(int(self.top[r, j]))
            self.ctl[0] += len(filas)
            self.ctl[1] += int(sum(int(t) for t in toks))
            self.ctl[2] += sum(lps)
            self.ctl[3] += sum(tops)
            self.s_ok[r] = 0

    # --- arranque y control --------------------------------------------------------
    def calentar(self, cache: torch.Tensor) -> int:
        """Compila los kernels con los tipos del engine (ranura y posicion int32 e
        int64, logits float32 y bf16, las dos fuentes; el paso con y sin arbol) sin
        tocar nada: filas con ranura -1 y la ranura de sobra con ns = 0."""
        if self.dev.type != "cuda":
            return 0
        from vllm.idiotsavant.vivo import arbol_vivo

        dev = self.dev
        sin = torch.full((1,), -1, dtype=torch.int32, device=dev)
        nada = torch.zeros(1, dtype=torch.int32, device=dev)
        cu = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        lanz = 0
        for est, pos, dt in itertools.product(
                (sin, sin.long()), (nada, nada.long()),
                (torch.float32, torch.bfloat16, torch.float16)):
            x = torch.zeros(1, 64, dtype=dt, device=dev)
            self.rechazo(x, cu, est, pos, cache, (pos, pos, pos), True)
            lanz += 3
        sobra = torch.tensor([self.max_num_reqs], dtype=torch.int32, device=dev)
        antes = self.ctl.clone()
        st = None
        if arbol_vivo.ACTIVO:
            from vllm.idiotsavant import arbol_q4

            st = arbol_vivo._Estado(self.max_num_reqs + 1, arbol_q4.T, dev)
        for di, dn in itertools.product((torch.int32, torch.int64), repeat=2):
            for s_ in (None, st) if st is not None else (None,):
                self._paso_kernel(sobra.to(di), nada.to(dn), s_, 1)
                lanz += 1
        self.ctl.copy_(antes)
        # la ranura de sobra queda como estaba: sin nada guardado
        self.n[self.max_num_reqs] = 0
        self.hoja[self.max_num_reqs] = 0
        self.calentado = {"lanzamientos": lanz}
        return lanz

    def control(self) -> dict:
        """Lo que tiene que ser igual en todos los rangos (sincroniza)."""
        return {"rango": self.rango, "llamadas": self.llamadas,
                **dict(zip(CTL, self.ctl.tolist()))}


CAMPOS_CONTROL = ("llamadas", *CTL)


def linea_control(c: dict) -> str:
    """La linea de control de un rango (``vivo_engine`` compara los rangos)."""
    return (f"rango {c['rango']} llamadas {c['llamadas']}: filas guardadas "
            f"{c['filas']}, suma de tokens {c['suma_tokens']}, suma de log p (en "
            f"entero, cuantizada) {c['suma_lp']}, top {c['suma_top']}")


def _pot2(n: int) -> int:
    return 1 << max(int(n) - 1, 0).bit_length()
