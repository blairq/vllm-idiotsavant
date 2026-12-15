# SPDX-License-Identifier: Apache-2.0
"""Memoria corta del borrador (DFlash2-plus etapa 1, ``VLLM_Q4_VIVO_MEMORIA``).

Ventana por pedido con los ultimos N tokens EMITIDOS (sin el prompt), en la placa, en
los dos rangos, indexada por la ranura del pedido (``[max_num_reqs + 1, N]``; la
ultima ranura es de descarte):

* ``ids`` int32: el token (-1 vacio);
* ``pos`` int32: su indice dentro de lo generado (0 = primer token emitido; -1 vacio).
  El token de indice g vive en la columna ``g % N``;
* ``largo`` int64: tokens emitidos hasta ahora.

La actualiza ``anotar`` desde ``Vivo.verificado`` con los mismos tensores del muestreo
que ``tramo.actualizar`` (``sampled``/``num_sampled``, iguales en los dos rangos), sin
sincronizar, antes de ``armar``/``propose`` del mismo paso. ``reiniciar`` la vacia al
entrar el pedido (si vuelve de un desalojo, la llena con lo ya generado).

Empujon en la cabeza del borrador (``top_k``, en lugar de
``LogitsProcessor.get_top_k_tokens`` desde ``vocab_borrador.top_k``): en la fila de
la posicion j de un pedido, a cada palabra de su ventana se le suma, sobre el logit
de la cabeza y ANTES de elegir los 16 candidatos,

    w = beta[pedido, j] * 2 ** (-d / decaimiento[pedido, j])   (decaimiento 0: beta)

con d la distancia al ultimo emitido (0 el ultimo). Una palabra repetida toma el w
mayor (``scatter_reduce`` amax: no depende del orden). Cada rango suma sobre su parte
del vocabulario y elige sus 16; el all-gather y el top-16 final son los de siempre,
asi que los dos rangos eligen los mismos 16 (la ventana y las tablas son iguales en
los dos). Los valores que salen traen w: son los ``unary_logits`` de los que salen los
puntajes del selector, el recorrido sortea de ellos y ``_cache_draft_logits`` los
escribe en ``draft_logits``, que lee el rechazo: la q del rechazo incluye w. Con
beta 0 la suma no se hace (``torch.where``): los mismos bits. La suma es sobre el
logit bf16 de la cabeza: w queda redondeado al paso de bf16 de ese logit (0,0625 entre
8 y 16, 0,125 entre 16 y 32).

Tablas por tramo y posicion como la de tau: ``tabla_beta``/``tabla_dec`` ``[2 * NT,
P]`` float32 (filas de control en 0: sin empujon), espejo en el host, copiadas a
``beta_req``/``dec_req`` por pedido en ``armar``.

Registro por pedido y posicion (lo escribe ``top_k``, dentro del grafo): candidatos,
sus valores, el w de cada candidato y ``umbral`` (el 16.o valor SIN empujon, del
mismo top-16 de los dos rangos). ``anotar`` cuenta, por grupo, tramo y posicion, en
las posiciones con borrador y token emitido: ``emitidas``, emitida ``en_ventana``,
``en_16``, ``con_beta`` (en los 16 con w > 0) y ``por_beta`` (ademas, su valor sin w
queda por debajo del umbral: sin el empujon no entraba; con el redondeo bf16 de w).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from vllm.idiotsavant.vivo import opciones
from vllm.logger import init_logger

log = init_logger(__name__)

NT = len(opciones.TRAMOS)
NG = len(opciones.GRUPOS)
K = opciones.CANDIDATOS
CUENTAS = ("emitidas", "en_ventana", "en_16", "con_beta", "por_beta")
BETA_MIN, BETA_MAX = opciones.BETA_MIN, opciones.BETA_MAX
DEC_MIN, DEC_MAX = 0.0, float(opciones.MEMORIA_N_MAX)
# campos de la orden ``memoria``: (rango, que significa)
CAMPOS = {"beta": (BETA_MIN, BETA_MAX), "decaimiento": (DEC_MIN, DEC_MAX)}

_instalada = False
_primera = True


def validar(valores, posiciones: int, nombre: str = "beta") -> list[float]:
    """Lista de P floats finitos y >= 0 (``ValueError`` si no)."""
    if not isinstance(valores, list | tuple):
        raise ValueError(f"{nombre}: va una lista de numeros, uno por posicion")
    if len(valores) != posiciones:
        raise ValueError(f"{nombre}: van {posiciones} (posiciones del borrador), "
                         f"vinieron {len(valores)}")
    lo, hi = CAMPOS[nombre]
    out = []
    for x in valores:
        if isinstance(x, bool) or not isinstance(x, int | float):
            raise ValueError(f"{nombre}: {x!r} no es un numero")
        x = float(x)
        if not math.isfinite(x) or x < 0:
            raise ValueError(f"{nombre}: {x!r} (van finitos y >= 0; se recorta a "
                             f"[{lo:g}, {hi:g}])")
        out.append(x)
    return out


def recortar(valores: list[float], nombre: str = "beta"
             ) -> tuple[np.ndarray, list[int]]:
    lo, hi = CAMPOS[nombre]
    v = np.asarray(valores, np.float32)
    r = np.clip(v, np.float32(lo), np.float32(hi)).astype(np.float32)
    return r, [j for j in range(len(v)) if r[j] != v[j]]


class Memoria:
    def __init__(self, max_num_reqs: int, posiciones: int, n: int,
                 device: torch.device) -> None:
        if not opciones.MEMORIA_N_MIN <= n <= opciones.MEMORIA_N_MAX:
            raise ValueError(f"memoria: N={n} va de {opciones.MEMORIA_N_MIN} a "
                             f"{opciones.MEMORIA_N_MAX}")
        filas = max_num_reqs + 1
        self.N = n
        self.P = P = posiciones
        self.descarte = max_num_reqs
        dev = device
        self.ids = torch.full((filas, n), -1, dtype=torch.int32, device=dev)
        self.pos = torch.full_like(self.ids, -1)
        self.largo = torch.zeros(filas, dtype=torch.int64, device=dev)
        self.tabla_beta = torch.zeros(2 * NT, P, dtype=torch.float32, device=dev)
        self.tabla_dec = torch.zeros_like(self.tabla_beta)
        self.beta = np.zeros((NT, P), np.float32)
        self.dec = np.zeros((NT, P), np.float32)
        self.beta_req = torch.zeros(filas, P, dtype=torch.float32, device=dev)
        self.dec_req = torch.zeros_like(self.beta_req)
        # lo que eligio la cabeza en la ultima propuesta de cada pedido
        self.cand_req = torch.full((filas, P, K), -1, dtype=torch.int32, device=dev)
        self.val_req = torch.zeros(filas, P, K, dtype=torch.float32, device=dev)
        self.wc_req = torch.zeros_like(self.val_req)
        self.umbral_req = torch.zeros(filas, P, dtype=torch.float32, device=dev)
        self.cuentas = torch.zeros((NG, NT, P, len(CUENTAS)), dtype=torch.int64,
                                   device=dev)
        self._col = torch.arange(P + 1, dtype=torch.int64, device=dev)
        self._cuenta = torch.arange(len(CUENTAS), dtype=torch.int64, device=dev)
        # posicion de cada fila de la cabeza (filas = pedidos x P, por pedido)
        self._j = torch.arange(max_num_reqs * P, dtype=torch.int64, device=dev) % P

    # --- ventana ---------------------------------------------------------------------
    def reiniciar(self, r: int, generados: Sequence[int] = ()) -> None:
        """Ranura ``r`` vacia; ``generados``: lo ya emitido si vuelve de un desalojo
        (quedan los ultimos N)."""
        self.ids[r] = -1
        self.pos[r] = -1
        self.cand_req[r] = -1
        g = len(generados)
        self.largo[r] = g
        if g:
            ultimos = list(generados)[-self.N:]
            idx = torch.arange(g - len(ultimos), g, dtype=torch.int64)
            col = (idx % self.N).to(self.ids.device)
            self.ids[r, col] = torch.tensor(ultimos, dtype=torch.int32).to(
                self.ids.device)
            self.pos[r, col] = idx.to(torch.int32).to(self.ids.device)

    def anotar(self, idx_mapping: torch.Tensor, muestreados: torch.Tensor,
               num_muestreados: torch.Tensor, grupo_req: torch.Tensor,
               tramo_req: torch.Tensor) -> None:
        """Despues de verificar (los dos rangos, sin sincronizar): cuenta lo que
        eligio la cabeza en la propuesta anterior contra lo emitido y agrega lo
        emitido a la ventana. ``tramo_req`` es el de ANTES de este paso. Las filas sin
        pedido van a la ranura de descarte."""
        n = idx_mapping.shape[0]
        if n == 0:
            return
        tok = muestreados[:n].to(torch.int32)
        c = tok.shape[1]
        ns = num_muestreados[:n].to(torch.int64)
        vale = self._col[None, :c] < ns[:, None]
        idx = idx_mapping[:n].to(torch.int64)
        real = idx >= 0
        fila = torch.where(real, idx, self.descarte)

        k = min(c, self.P)
        e = tok[:, :k]
        cand = self.cand_req[fila, :k]
        emitida = vale[:, :k] & real[:, None] & (cand[:, :, 0] >= 0)
        ventana = self.ids[fila]
        en_ven = (e[:, :, None] == ventana[:, None, :]).any(-1) & emitida
        igual = cand == e[:, :, None]
        en16 = igual.any(-1) & emitida
        cero = torch.zeros((), dtype=torch.float32, device=tok.device)
        wce = torch.where(igual, self.wc_req[fila, :k], cero).amax(-1)
        ve = torch.where(igual, self.val_req[fila, :k], cero).sum(-1)
        con_beta = en16 & (wce > 0)
        por_beta = con_beta & (ve - wce < self.umbral_req[fila, :k])
        cols = torch.stack([emitida, en_ven, en16, con_beta, por_beta], -1)
        g = grupo_req[fila].to(torch.int64).clamp(0, NG - 1)
        t = tramo_req[fila].to(torch.int64).clamp(0, NT - 1)
        celda = (((g * NT + t)[:, None] * self.P + self._j[None, :k])[:, :, None]
                 * len(CUENTAS) + self._cuenta[None, None, :])
        self.cuentas.view(-1).index_add_(0, celda.flatten(),
                                         cols.flatten().to(torch.int64))
        self.cand_req.index_fill_(0, fila, -1)

        largo = self.largo[fila]
        gen = largo[:, None] + self._col[None, :c]
        destino = torch.where(vale & real[:, None], fila[:, None], self.descarte)
        col = gen % self.N
        self.ids.index_put_((destino, col), tok)
        self.pos.index_put_((destino, col), gen.to(torch.int32))
        self.largo.index_put_((fila,), largo + torch.where(real, ns, 0))

    def ventana(self, r: int) -> tuple[list[int], list[int]]:
        """(ids, posiciones) de la ranura ``r`` en orden de emision (sincroniza)."""
        ids, pos = self.ids[r].cpu().numpy(), self.pos[r].cpu().numpy()
        orden = np.argsort(np.where(pos >= 0, pos, np.iinfo(np.int32).max),
                           kind="stable")
        orden = orden[pos[orden] >= 0]
        return ids[orden].tolist(), pos[orden].tolist()

    # --- empujon en la cabeza --------------------------------------------------------
    def pesos(self, req_state: torch.Tensor):
        """Por fila de la cabeza (``req_state`` [M], -1 relleno): (fila de pedido,
        posicion, ids de la ventana [M, N] int64, w [M, N] float32; 0 en vacias,
        relleno y control)."""
        m = req_state.shape[0]
        real = req_state >= 0
        fila = torch.where(real, req_state.to(torch.int64), self.descarte)
        j = self._j[:m]
        ids = self.ids[fila].to(torch.int64)
        d = (self.largo[fila][:, None] - 1 - self.pos[fila].to(torch.int64)).float()
        beta = self.beta_req[fila, j]
        dec = self.dec_req[fila, j]
        caida = torch.where(dec[:, None] > 0,
                            torch.exp2(-d / dec.clamp(min=1e-6)[:, None]), 1.0)
        w = torch.where((ids >= 0) & real[:, None], beta[:, None] * caida, 0.0)
        return fila, j, ids, w

    @staticmethod
    def empujar(logits: torch.Tensor, ids: torch.Tensor, w: torch.Tensor,
                ini: int, fin: int) -> None:
        """``logits`` [M, columnas de este rango] += w en las palabras de la ventana
        de esta parte del vocabulario (en el lugar; w 0: los mismos bits)."""
        loc = ids - ini
        ok = (w > 0) & (loc >= 0) & (loc < fin - ini)
        loc = torch.where(ok, loc, 0)
        orig = logits.gather(1, loc)
        nuevo = (orig.float() + w).to(logits.dtype)
        logits.scatter_reduce_(1, loc, torch.where(ok, nuevo, orig), "amax",
                               include_self=True)

    def registrar(self, fila, j, cand, valores, ids, w, umbral) -> None:
        wc = torch.where(cand[:, :, None] == ids[:, None, :], w[:, None, :],
                         0.0).amax(-1)
        self.cand_req.index_put_((fila, j), cand.to(torch.int32))
        self.val_req.index_put_((fila, j), valores.float())
        self.wc_req.index_put_((fila, j), wc)
        self.umbral_req.index_put_((fila, j), umbral.float())

    # --- tablas ----------------------------------------------------------------------
    def armar(self, fila: torch.Tensor) -> None:
        torch.index_select(self.tabla_beta, 0, fila, out=self.beta_req)
        torch.index_select(self.tabla_dec, 0, fila, out=self.dec_req)

    def host(self) -> dict[str, np.ndarray]:
        return {"beta": self.beta, "decaimiento": self.dec}

    def subir(self) -> None:
        self.tabla_beta[:NT].copy_(torch.from_numpy(self.beta))
        self.tabla_dec[:NT].copy_(torch.from_numpy(self.dec))

    def espejo_ok(self) -> bool:
        ok = True
        for tabla, host in ((self.tabla_beta, self.beta), (self.tabla_dec, self.dec)):
            t = tabla.cpu()
            ok = ok and torch.equal(t[:NT], torch.from_numpy(host)) and torch.equal(
                t[NT:], torch.zeros_like(t[NT:]))
        return bool(ok)

    def foto(self) -> dict:
        return {"beta_tramo": [[float(x) for x in f] for f in self.beta],
                "decaimiento_tramo": [[float(x) for x in f] for f in self.dec]}

    def tablas(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.tabla_beta, self.tabla_dec

    def resumen(self) -> dict:
        """Cuentas por grupo y tramo (sumadas las posiciones) y por posicion
        (sincroniza)."""
        c = self.cuentas.cpu().numpy()
        out: dict = {"N": self.N, "cuentas": list(CUENTAS)}
        for gi, gn in enumerate(opciones.GRUPOS):
            for ti, tn in enumerate(opciones.TRAMOS):
                out[f"{gn}/{tn}"] = {
                    "total": [int(x) for x in c[gi, ti].sum(0)],
                    "por_posicion": [[int(x) for x in f] for f in c[gi, ti]]}
        return out


# --- la cabeza del borrador ----------------------------------------------------------


def instalada() -> bool:
    return _instalada


def instalar(spec) -> None:
    """Desde ``control.preparar_borrador`` (antes de grabar grafos): la cabeza del
    borrador pasa por ``top_k``."""
    global _instalada
    from vllm.idiotsavant import vocab_borrador

    def empuje(proc, lm_head, h, k):
        return top_k(spec, proc, lm_head, h, k)

    vocab_borrador.EMPUJE = empuje
    _instalada = True
    log.info("[Q4 VIVO] memoria corta: N=%d, empujon en la cabeza del borrador antes "
             "de los %d candidatos; se suma sobre el logit bf16 (paso efectivo de beta "
             "0,0625 con logits entre 8 y 16, 0,125 entre 16 y 32)",
             opciones.memoria(), K)


def _memoria() -> Memoria:
    from vllm.idiotsavant.vivo import control

    v = control.actual()
    if v is None or v.mem is None:
        raise RuntimeError("VLLM_Q4_VIVO_MEMORIA: la cabeza del borrador corre antes "
                           "de que exista la memoria corta")
    return v.mem


def parte_local(mem: Memoria, req_state: torch.Tensor, proc, lm_head,
                h: torch.Tensor, k: int) -> dict:
    """Lo de este rango: logits de su parte, empujon, su top-k con y sin empujon."""
    from vllm.model_executor.layers.logits_processor import _topk

    logits = proc._apply_head(lm_head, h, None)
    si = lm_head.shard_indices
    if si.num_org_vocab_padding > 0:
        logits[..., -si.num_org_vocab_padding:] = -float("inf")
    fila, j, ids, w = mem.pesos(req_state[:logits.shape[0]])
    sin, _ = _topk(logits, k)
    Memoria.empujar(logits, ids, w, si.org_vocab_start_index, si.org_vocab_end_index)
    valores, idx = _topk(logits, k)
    return {"valores": valores, "ids": idx.to(torch.int64) + si.org_vocab_start_index,
            "sin": sin, "fila": fila, "j": j, "ventana": ids, "w": w}


def fusionar(mem: Memoria, local: dict, valores: torch.Tensor, ids: torch.Tensor,
             sin: torch.Tensor, proc, k: int):
    """``valores``/``ids``/``sin``: lo de todos los rangos juntado en la ultima
    dimension (o lo de este rango si hay uno). Top-k final como
    ``get_top_k_tokens``, escala y tope suave; registra lo elegido."""
    from vllm.model_executor.layers.logits_processor import _topk

    if valores.shape[-1] > k:
        valores, sel = _topk(valores, k)
        ids = ids.gather(-1, sel)
        sin, _ = _topk(sin, k)
    valores = valores.float()
    if proc.scale != 1.0:
        valores = valores * proc.scale
    if proc.soft_cap is not None:
        valores = torch.tanh(valores / proc.soft_cap) * proc.soft_cap
    umbral = sin[:, k - 1].float()
    if proc.scale != 1.0:
        umbral = umbral * proc.scale
    if proc.soft_cap is not None:
        umbral = torch.tanh(umbral / proc.soft_cap) * proc.soft_cap
    mem.registrar(local["fila"], local["j"], ids, valores, local["ventana"],
                  local["w"], umbral)
    return ids, valores


def top_k(spec, proc, lm_head, h: torch.Tensor, k: int):
    """Mismo contrato que ``proc.get_top_k_tokens(lm_head, h, k)`` (ids globales
    int64 y valores fp32), con el empujon de la memoria."""
    global _primera
    if k != K:
        raise RuntimeError(f"VLLM_Q4_VIVO_MEMORIA: {k} candidatos (van {K})")
    mem = _memoria()
    if _primera:
        _primera = False
        si = lm_head.shard_indices
        log.info("[Q4 VIVO] memoria corta: cabeza del borrador %s (%s), vocabulario "
                 "%d-%d de este rango, tp %d", type(lm_head).__name__,
                 type(lm_head.quant_method).__name__, si.org_vocab_start_index,
                 si.org_vocab_end_index, lm_head.tp_size)
    loc = parte_local(mem, spec.sample_idx_mapping, proc, lm_head, h, k)
    valores, ids, sin = loc["valores"], loc["ids"], loc["sin"]
    if lm_head.tp_size > 1:
        from vllm.distributed import tensor_model_parallel_all_gather as juntar

        valores, ids, sin = juntar(valores, dim=-1), juntar(ids, dim=-1), juntar(
            sin, dim=-1)
    return fusionar(mem, loc, valores, ids, sin, proc, k)
