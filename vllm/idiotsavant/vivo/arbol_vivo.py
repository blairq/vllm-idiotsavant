# SPDX-License-Identifier: Apache-2.0
"""La capa correctora en vivo con el arbol del Qwen4 (``VLLM_Q4_VIVO`` junto con
``VLLM_Q4_ARBOL_FORMA``, con o sin ``VLLM_Q4_ARBOL_RESIDUO``; DECISIONES 84).

Sin el arbol nada de esto corre: ``ACTIVO`` pide las dos opciones y cada gancho
mira ``ACTIVO`` antes de hacer algo.

Lo que el arbol sabe y la cadena no, en la captura liviana:
- la hoja colgada del nodo j es la alternativa del token de la cadena en la
  posicion j;
- su fila de logits da la p del Qwen4 en la posicion j + 1 con anterior = la hoja.
  Los puntajes del borrador en j + 1 dependen del anterior: la fila de ``pares`` que
  vale ahi es la de la hoja, no la de la cadena.
Campos en ``corrector_formato.CAMPOS_ARBOL``.

Por paso, todo en la placa, sin lecturas al host:
- ``anotar_paso`` (el gancho del rechazo del arbol, ``arbol_runner_q4``): por ranura,
  la forma del paso (padre), los tokens de las filas, tau, si se acepto la hoja y en
  que nodo se evaluo una hoja (corte en ese nodo, sin cierre de grupo; con el residuo,
  solo con temperatura > 0, como ``residuo_sk104_q4``).
- ``pasos_rechazo``: para el rechazo liviano, la profundidad de cada fila en lugar de
  su indice. Las filas de la cadena van a su posicion; las de hoja, a la posicion
  siguiente a su nodo, con destino ``lp_hoja``. Con los mismos kernels del rechazo
  liviano (no se tocan): una fila fuera del borrador lleva el paso ``P``.
- ``CapturaArbol.propuesto`` (``_propuesta_kernel``): al proponer, por pedido, las
  hojas que eligio SK-101 para el paso siguiente (``E.forma``, ``E.alt``), su indice
  entre los 16 de su nodo y la fila de ``pares`` / ``x`` / ``g`` de la posicion
  siguiente con anterior = la hoja.
- ``CapturaArbol.verificado`` (``_verif_kernel``): despues del rechazo, el origen de
  cada hoja verificada:
  - BONO: hoja aceptada. Su fila reemplaza la de la cadena en j + 1 (``idx[j]``,
    ``s``, ``x``, ``g``, ``lp``), y el camino de la fila de captura es el emitido;
  - FUERA: padre aceptado, hoja no;
  - SIN_PADRE: el padre no se acepto;
  - CIERRE: la posicion real de la hoja (base + nodo + 1) cierra un grupo de 4 de
    QSA (``aceptar`` nunca la acepta; antes que BONO/FUERA/SIN_PADRE);
  - SIN_CORRESPONDENCIA: la fila de hoja del paso no es la capturada al proponer
    (otro token, o no esta entre los 16 de su nodo): no se usa y se cuenta.
  Tambien marca si el paso la evaluo.

``contar`` (hilo escritor de la captura, con las filas ya en el host) lleva los
contadores por version de la capa y deja la linea ``[Q4 VIVO ARBOL]``:
- pasos, emitidos (tok/paso) y primer token aceptado;
- hojas evaluadas y aceptadas, separadas por si la capa cambio el orden de los dos
  primeros de la fila del nodo respecto de los puntajes crudos;
- posiciones por origen;
- puesto del emitido entre los 16 con los puntajes corregidos y con los crudos.
Y, por version y tramo (el de la primera posicion de la fila), la linea
``[Q4 VIVO TRAMO]``: pasos, tok/paso, aceptacion por posicion (j aceptado si
ns >= j + 2) y hojas evaluadas/aceptadas cambiando el orden y sin cambiarlo. Todo en
el hilo escritor: nada nuevo en el paso.
"""

from __future__ import annotations

import collections
import os
import threading

import numpy as np
import torch

from vllm.idiotsavant.vivo import corrector_formato as F
from vllm.idiotsavant.vivo import opciones
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

log = init_logger(__name__)

P, K, D = F.P, F.K, F.D
ACTIVO = (opciones.activo() and os.environ.get("VLLM_Q4_ARBOL", "0") == "1"
          and os.environ.get("VLLM_Q4_ARBOL_FORMA", "0") == "1")
HOJA_UNICA = (ACTIVO and os.environ.get("VLLM_Q4_ARBOL_HOJA_UNICA", "0") == "1")
SIN = P  # paso de una fila que no es del borrador (el rechazo liviano la saltea)
LINEA_CADA = 1  # la linea [Q4 VIVO ARBOL] cada tantos bloques de la captura
# columnas de los buffers de la captura del arbol
O_HIDX, O_HTOK, O_HORIG, O_HEVAL, O_ORIG = 0, P, 2 * P, 3 * P, 4 * P
O_ICAD = 5 * P  # indice de la cadena en j con la hoja de j aceptada (idx_cadena)
NI = 6 * P
# a32: lp_hoja y la fila de ``pares`` de la hoja; a16: su x y su g. Las de la hoja
# (s, x, g) solo quedan en la placa, para reemplazar la fila de la cadena con la
# hoja aceptada (BONO); a disco va ``lp_hoja``
O_LPH = 0
N32 = 2 * P * K
N16 = P * K * D + P * K


class _Estado:
    """Por ranura, lo del ultimo paso con arbol (``anotar_paso``)."""

    def __init__(self, ranuras: int, T: int, dev: torch.device) -> None:
        self.T = T
        self.padre = torch.full((ranuras, T), -1, dtype=torch.int32, device=dev)
        self.tok = torch.full((ranuras, T), -1, dtype=torch.int64, device=dev)
        self.tau = torch.zeros(ranuras, dtype=torch.int32, device=dev)
        self.acepta = torch.zeros(ranuras, dtype=torch.int8, device=dev)
        self.evalua = torch.full((ranuras,), -1, dtype=torch.int32, device=dev)
        self.base = torch.zeros(ranuras, dtype=torch.int64, device=dev)  # real


_estados: dict = {}


def en_arbol() -> bool:
    """El paso en curso va con filas de arbol (``arbol_runner_q4.E.en_arbol``)."""
    if not ACTIVO:
        return False
    from vllm.idiotsavant import arbol_runner_q4

    return bool(arbol_runner_q4.E.en_arbol)


def anotar_paso(idx_mapping: torch.Tensor, pos: torch.Tensor, padre: torch.Tensor,
                draft_sampled: torch.Tensor, num: torch.Tensor, acepta: torch.Tensor,
                temperature: torch.Tensor, residuo: bool, T: int,
                draft_logits: torch.Tensor | None = None) -> None:
    """Despues de la aceptacion de un paso con arbol (en la placa): un lanzamiento
    (``_anotar_kernel``); en la CPU, ``_anotar_paso_torch``. ``draft_logits``
    (solo con ``VLLM_Q4_ARBOL_HOJA_UNICA``): una hoja evaluada cuyo token tiene logit
    -inf en la fila del borrador de su nodo es la determinista (``hoja_unica_q4``) y
    se anota con ``UNICA_EV`` sumado a ``evalua`` (``hoja_eval`` = 2 en la captura)."""
    from vllm.idiotsavant import arbol_q4

    R = num.shape[0]
    if R == 0:
        return
    dev = num.device
    st = _estados.get(dev)
    if st is None:
        st = _estados[dev] = _Estado(temperature.shape[0], T, dev)
    if dev.type != "cuda":
        _anotar_paso_torch(st, idx_mapping, pos, padre, draft_sampled, num, acepta,
                           temperature, residuo, T, draft_logits)
        return
    # los tipos del kernel (compilado al arrancar): sin copia si ya lo son
    def c(x, dt):
        return x.to(dt).contiguous()

    idx = c(idx_mapping[:R], torch.int64)
    _anotar_kernel[(R,)](
        idx, c(pos, torch.int64), c(padre[:R], torch.int32),
        c(draft_sampled, torch.int64), c(num, torch.int32), c(acepta, torch.int32),
        c(temperature, torch.float32), st.padre, st.tok, st.tau, st.acepta,
        st.evalua, st.base, T=T, TB=triton.next_power_of_2(T),
        RATIO=arbol_q4.RATIO, RESIDUO=bool(residuo), num_warps=1)
    if draft_logits is not None:
        _unica_ev_kernel[(R,)](idx, st.padre, st.tok, st.evalua, draft_logits,
                               draft_logits.stride(0), draft_logits.stride(1),
                               T=T, TB=triton.next_power_of_2(T),
                               K=draft_logits.shape[1], EV=UNICA_EV, num_warps=1)


# ``evalua`` + UNICA_EV: la hoja evaluada es la determinista (``hoja_unica_q4``)
UNICA_EV = 16
_UNICA_EV_C = tl.constexpr(UNICA_EV)


@triton.jit
def _unica_ev_kernel(idx_ptr, st_padre, st_tok, st_evalua, dl_ptr, dl_s0, dl_s1,
                     T: tl.constexpr, TB: tl.constexpr, K: tl.constexpr,
                     EV: tl.constexpr):
    """Con ``VLLM_Q4_ARBOL_HOJA_UNICA``, despues de ``_anotar_kernel``: suma ``EV``
    a ``evalua`` si la hoja del nodo del corte tiene logit -inf en la fila del
    borrador de ese nodo (la hoja determinista; la misma condicion que SK-104)."""
    i = tl.program_id(0).to(tl.int64)
    sl = tl.load(idx_ptr + i)
    ev = tl.load(st_evalua + sl)
    if ev >= 0:
        f = tl.arange(0, TB)
        mf = f < T
        pad = tl.load(st_padre + sl * T + f, mask=mf, other=-2)
        tok = tl.load(st_tok + sl * T + f, mask=mf, other=-1)
        cad = ((pad == f - 1) | (f == 0)) & mf
        hoja = (~cad) & mf & (pad == ev)
        L = tl.min(tl.where(hoja, f, TB), 0)
        x2 = tl.sum(tl.where(f == L, tok, 0), 0)
        x1 = tl.sum(tl.where(f == ev + 1, tok, 0), 0)
        fila = tl.minimum(ev, K - 1).to(tl.int64)
        lx2 = tl.load(dl_ptr + sl * dl_s0 + fila * dl_s1 + x2).to(tl.float32)
        if (x2 != x1) & (lx2 == float("-inf")):
            tl.store(st_evalua + sl, ev + EV)


@triton.jit
def _anotar_kernel(idx_ptr, pos_ptr, padre_ptr, draft_ptr, num_ptr, acepta_ptr,
                   temp_ptr, st_padre, st_tok, st_tau, st_acepta, st_evalua, st_base,
                   T: tl.constexpr, TB: tl.constexpr, RATIO: tl.constexpr,
                   RESIDUO: tl.constexpr):
    """Por pedido del paso, lo mismo que ``_anotar_paso_torch``."""
    i = tl.program_id(0).to(tl.int64)
    f = tl.arange(0, TB)
    mf = f < T
    sl = tl.load(idx_ptr + i)
    pad = tl.load(padre_ptr + i * T + f, mask=mf, other=-2)
    tok = tl.load(draft_ptr + i * T + f, mask=mf, other=-1)
    num = tl.load(num_ptr + i).to(tl.int64)
    ac = tl.load(acepta_ptr + i).to(tl.int64)
    cad = ((pad == f - 1) | (f == 0)) & mf
    tau = num - 1 - ac
    hay = tl.sum(((~cad) & mf & (pad == tau)).to(tl.int32), 0) > 0
    base = tl.load(pos_ptr + i * T)
    cierra = (base + tau + 2) % RATIO == 0
    ev = (tau < tl.sum(cad.to(tl.int64), 0) - 1) & hay & (~cierra)
    if RESIDUO:
        ev = ev & (tl.load(temp_ptr + sl) > 0)
    tl.store(st_padre + sl * T + f, pad, mask=mf)
    tl.store(st_tok + sl * T + f, tok, mask=mf)
    tl.store(st_tau + sl, tau.to(tl.int32))
    tl.store(st_acepta + sl, ac.to(tl.int8))
    tl.store(st_evalua + sl, tl.where(ev, tau, -1).to(tl.int32))
    tl.store(st_base + sl, base)


def _anotar_paso_torch(st, idx_mapping, pos, padre, draft_sampled, num, acepta,
                       temperature, residuo: bool, T: int,
                       draft_logits: torch.Tensor | None = None) -> None:
    """La referencia (y el camino de la CPU) de ``_anotar_kernel`` y, con
    ``draft_logits``, de ``_unica_ev_kernel``."""
    from vllm.idiotsavant import arbol_q4

    R = num.shape[0]
    dev = num.device
    sl = idx_mapping[:R].long()
    pl = padre[:R].long()
    f = torch.arange(T, device=dev)
    cad = (pl == f - 1) | (f == 0)
    tau = num.long() - 1 - acepta.long()
    hay = ((~cad) & (pl == tau[:, None])).any(1)
    base = pos.view(R, T)[:, 0].long()
    cierra = (base + tau + 2) % arbol_q4.RATIO == 0
    ev = (tau < cad.sum(1) - 1) & hay & ~cierra
    if residuo:
        ev &= temperature[sl] > 0
    st.padre[sl] = padre[:R].to(torch.int32)
    st.tok[sl] = draft_sampled.view(R, T).long()
    st.tau[sl] = tau.to(torch.int32)
    st.acepta[sl] = acepta.to(torch.int8)
    evalua = torch.where(ev, tau, torch.full_like(tau, -1))
    if draft_logits is not None:
        t_c = tau.clamp(0, T - 1)
        hoja = (~cad) & (pl == t_c[:, None])
        L = hoja.int().argmax(1)
        tok = draft_sampled.view(R, T).long()
        x2 = tok.gather(1, L[:, None]).squeeze(1).clamp_min(0)
        x1 = tok.gather(1, (t_c + 1).clamp(max=T - 1)[:, None]).squeeze(1)
        fila = t_c.clamp(max=draft_logits.shape[1] - 1)
        lx2 = draft_logits[sl, fila, x2].float()
        det = ev & (x2 != x1) & (lx2 == float("-inf"))
        evalua = torch.where(det, evalua + UNICA_EV, evalua)
    st.evalua[sl] = evalua.to(torch.int32)
    st.base[sl] = base


def pasos_rechazo(req_state: torch.Tensor, paso: torch.Tensor):
    """(paso del log sum exp, paso de ``lp``, paso de ``lp_hoja``) de cada fila de
    los logits del rechazo de un paso con arbol; ``SIN`` donde no va. None: el
    paso no paso por ``anotar_paso``."""
    st = _estados.get(req_state.device)
    if st is None:
        return None
    if req_state.device.type != "cuda":
        return _pasos_rechazo_torch(st, req_state, paso)
    n = req_state.shape[0]
    # filas de a pares: cada uno de los tres empieza alineado a 16 bytes (la misma
    # especializacion de los kernels del rechazo que el calentamiento)
    out = torch.empty(3, n + (n & 1), dtype=torch.int64, device=req_state.device)
    if n:
        _pasos_kernel[(triton.cdiv(n, 256),)](
            req_state.to(torch.int64).contiguous(),
            paso.to(torch.int64).contiguous(), st.padre, out,
            out.stride(0), n, T=st.T, SIN_=SIN, BLOCK=256, num_warps=4)
    return out[0, :n], out[1, :n], out[2, :n]


@triton.jit(do_not_specialize=["os0", "n"])
def _pasos_kernel(est_ptr, paso_ptr, st_padre, out_ptr, os0, n, T: tl.constexpr,
                  SIN_: tl.constexpr, BLOCK: tl.constexpr):
    """Lo mismo que ``_pasos_rechazo_torch``, por fila de los logits."""
    q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = q < n
    e = tl.maximum(tl.load(est_ptr + q, mask=m, other=0), 0)
    p = tl.load(paso_ptr + q, mask=m, other=0)
    pc = tl.minimum(tl.maximum(p, 0), T - 1)
    pr = tl.load(st_padre + e * T + pc, mask=m, other=-1).to(tl.int64)
    cad = (pr == p - 1) | (p == 0)
    hoja = tl.minimum(pr + 1, SIN_)
    tl.store(out_ptr + q, tl.where(cad, p, hoja), mask=m)
    tl.store(out_ptr + os0 + q, tl.where(cad, p, SIN_), mask=m)
    tl.store(out_ptr + 2 * os0 + q, tl.where(cad, SIN_, hoja), mask=m)


def _pasos_rechazo_torch(st, req_state: torch.Tensor, paso: torch.Tensor):
    """La referencia (y el camino de la CPU) de ``_pasos_kernel``."""
    T = st.T
    e = req_state.long().clamp(min=0)
    p = paso.long()
    pr = st.padre[e, p.clamp(0, T - 1)].long()
    cad = (pr == p - 1) | (p == 0)
    sin = torch.full_like(p, SIN)
    hoja = (pr + 1).clamp(max=SIN)
    return (torch.where(cad, p, hoja), torch.where(cad, p, sin),
            torch.where(cad, sin, hoja))


@triton.jit(do_not_specialize=["alt_s0", "cs0", "cs1", "ai_s0", "a32_s0", "a16_s0",
                                "g0"])
def _propuesta_kernel(idx_ptr, forma_ptr, hojas_ptr, alt_ptr, alt_s0, cand_ptr, cs0,
                      cs1, s_ptr, x_ptr, g_ptr, ai_ptr, ai_s0, a32_ptr, a32_s0, a16_ptr,
                      a16_s0, g0, CON_FORMA: tl.constexpr, P_: tl.constexpr,
                      K_: tl.constexpr, D_: tl.constexpr, PB: tl.constexpr,
                      PKB: tl.constexpr, KDB: tl.constexpr):
    """Por pedido del lote: las hojas del paso siguiente en la fila ``g0 + i`` (los
    desplazamientos de los campos, los de ``O_*``)."""
    i = tl.program_id(0)
    fila = (g0 + i).to(tl.int64)
    pp = tl.arange(0, PB)
    mp = pp < P_
    fi = ai_ptr + fila * ai_s0
    tl.store(fi + pp, -1, mask=mp)
    tl.store(fi + P_ + pp, -1, mask=mp)
    tl.store(fi + 2 * P_ + pp, 0, mask=mp)
    tl.store(fi + 3 * P_ + pp, 0, mask=mp)
    tl.store(fi + 4 * P_ + pp, 0, mask=mp)
    q = tl.arange(0, PKB)
    tl.store(a32_ptr + fila * a32_s0 + q, float("nan"), mask=q < P_ * K_)
    if CON_FORMA:
        sl = tl.load(idx_ptr + i).to(tl.int64)
        if sl >= 0:
            fo = tl.load(forma_ptr + sl).to(tl.int64)
            kk = tl.arange(0, K_)
            r = tl.arange(0, KDB)
            for h in tl.static_range(2):
                j = tl.load(hojas_ptr + fo * 2 + h)
                if (j >= 0) & (j + 1 < P_):
                    tok = tl.load(alt_ptr + sl * alt_s0 + j)
                    c = tl.load(cand_ptr + i * cs0 + j * cs1 + kk).to(tl.int64)
                    k = tl.min(tl.where(c == tok, kk, K_), axis=0)
                    tl.store(fi + j, tl.where(k < K_, k, -1))
                    tl.store(fi + P_ + j, tok.to(tl.int32))
                    if k < K_:
                        b = ((i * P_ + j + 1) * K_ + k).to(tl.int64)
                        f32 = a32_ptr + fila * a32_s0 + P_ * K_
                        f16 = a16_ptr + fila * a16_s0
                        tl.store(f32 + (j + 1) * K_ + kk, tl.load(s_ptr + b * K_ + kk))
                        tl.store(f16 + P_ * K_ * D_ + (j + 1) * K_ + kk,
                                 tl.load(g_ptr + b * K_ + kk))
                        mr = r < K_ * D_
                        tl.store(f16 + (j + 1) * K_ * D_ + r,
                                 tl.load(x_ptr + b * K_ * D_ + r, mask=mr), mask=mr)


@triton.jit(do_not_specialize=["sobra", "bi_s0", "b32_s0", "b16_s0", "ai_s0",
                                "a32_s0", "a16_s0", "O_IDX", "O_S", "O_LP", "O_X",
                                "O_G"])
def _verif_kernel(idx_ptr, fila_de_ptr, sobra, padre_ptr, tok_ptr, tau_ptr, acepta_ptr,
                  evalua_ptr, base_ptr, bi_ptr, bi_s0, b32_ptr, b32_s0, b16_ptr, b16_s0,
                  ai_ptr, ai_s0, a32_ptr, a32_s0, a16_ptr, a16_s0, O_IDX, O_S, O_LP,
                  O_X, O_G, T: tl.constexpr, P_: tl.constexpr, K_: tl.constexpr,
                  D_: tl.constexpr, KDB: tl.constexpr, RATIO: tl.constexpr,
                  BONO: tl.constexpr, FUERA: tl.constexpr, SIN_PADRE: tl.constexpr,
                  CIERRE: tl.constexpr, SIN_CORR: tl.constexpr,
                  ORIGEN_BONO: tl.constexpr, UNICA: tl.constexpr = False):
    """Por pedido del lote verificado: el origen de cada hoja del paso y, con la
    hoja aceptada, su fila en j + 1 de la fila de captura (ver el modulo)."""
    i = tl.program_id(0)
    sl0 = tl.load(idx_ptr + i).to(tl.int64)
    sl = tl.maximum(sl0, 0)
    f = tl.load(fila_de_ptr + sl)
    vale = (sl0 >= 0) & (f != sobra)
    tau = tl.load(tau_ptr + sl)
    ac = tl.load(acepta_ptr + sl) != 0
    ev = tl.load(evalua_ptr + sl)
    base = tl.load(base_ptr + sl)
    fi = ai_ptr + f * ai_s0
    kk = tl.arange(0, K_)
    r = tl.arange(0, KDB)
    for t in tl.static_range(1, T):
        j = tl.load(padre_ptr + sl * T + t)
        if vale & (j != t - 1) & (j >= 0) & (j + 1 < P_):
            htok = tl.load(fi + P_ + j)
            hidx = tl.load(fi + j)
            tok = tl.load(tok_ptr + sl * T + t)
            if (htok.to(tl.int64) != tok) | (hidx < 0):
                tl.store(fi + 2 * P_ + j, SIN_CORR)
            else:
                # la posicion real de la hoja cierra un grupo de QSA: no se acepta
                # ni se entrena (la misma regla que ``aceptar``)
                cierra = (base + j + 2) % RATIO == 0
                bono = ac & (j == tau) & (cierra == 0)
                orig = tl.where(cierra, CIERRE, tl.where(
                    bono, BONO, tl.where(j <= tau, FUERA, SIN_PADRE)))
                tl.store(fi + 2 * P_ + j, orig)
                if UNICA:
                    # 2: la hoja determinista (``_unica_ev_kernel``)
                    unica = ev >= _UNICA_EV_C
                    evj = tl.where(unica, ev - _UNICA_EV_C, ev)
                    tl.store(fi + 3 * P_ + j,
                             tl.where(evj == j, 1 + unica.to(tl.int32), 0))
                else:
                    tl.store(fi + 3 * P_ + j, (ev == j).to(tl.int32))
                if bono:
                    q = j + 1
                    h32 = a32_ptr + f * a32_s0
                    h16 = a16_ptr + f * a16_s0
                    tl.store(b32_ptr + f * b32_s0 + O_LP + q * K_ + kk,
                             tl.load(h32 + q * K_ + kk))
                    tl.store(b32_ptr + f * b32_s0 + O_S + q * K_ + kk,
                             tl.load(h32 + P_ * K_ + q * K_ + kk))
                    tl.store(b16_ptr + f * b16_s0 + O_G + q * K_ + kk,
                             tl.load(h16 + P_ * K_ * D_ + q * K_ + kk))
                    m = r < K_ * D_
                    tl.store(b16_ptr + f * b16_s0 + O_X + q * K_ * D_ + r,
                             tl.load(h16 + q * K_ * D_ + r, mask=m), mask=m)
                    # el de la cadena queda aparte (la regla del residuo lo pide)
                    tl.store(fi + 5 * P_ + j, tl.load(bi_ptr + f * bi_s0 + O_IDX + j))
                    tl.store(bi_ptr + f * bi_s0 + O_IDX + j, hidx)
                    tl.store(fi + 4 * P_ + q, ORIGEN_BONO)


class CapturaArbol:
    """Los campos del arbol de la captura liviana (mismas filas que
    ``CapturaLiviana``; se copian con su bloque)."""

    def __init__(self, filas: int, bloque: int, dev: torch.device) -> None:
        self.ai = torch.zeros(filas, NI, dtype=torch.int32, device=dev)
        self.a32 = torch.zeros(filas, N32, dtype=torch.float32, device=dev)
        self.a16 = torch.zeros(filas, N16, dtype=torch.float16, device=dev)
        self.ai[:, :2 * P] = -1
        self.a32[:, :P * K] = float("nan")
        reiniciar()               # contadores solo de este arranque
        self.bloques = 0          # bloques armados (hilo escritor)
        self.ultimo: dict = {}    # los contadores acumulados del ultimo
        # al host: los indices y ``lp_hoja`` (la mitad de a32)
        self.host = [{"ai": torch.empty(bloque, NI, dtype=torch.int32, pin_memory=True),
                      "a32": torch.empty(bloque, P * K, dtype=torch.float32,
                                         pin_memory=True)} for _ in range(2)]

    def propuesto(self, corr, spec, idx: torch.Tensor, g0: int, n: int) -> None:
        from vllm.idiotsavant import arbol_runner_q4 as ar

        E = ar.E
        cand = spec._q4_vivo["cand"][:n]
        if cand.stride(2) != 1:
            cand = cand.contiguous()
        con = E.forma is not None and E.alt is not None and E.tab is not None
        forma = E.forma if con else idx
        hojas = E.tab["hojas"] if con else idx
        alt = E.alt if con else idx
        _propuesta_kernel[(n,)](
            idx, forma, hojas, alt, alt.stride(0) if con else 0, cand,
            cand.stride(0), cand.stride(1), corr.s_srv, corr.x, corr.g, self.ai,
            self.ai.stride(0), self.a32, self.a32.stride(0), self.a16,
            self.a16.stride(0), g0, CON_FORMA=con, P_=P, K_=K, D_=D,
            PB=triton.next_power_of_2(P), PKB=triton.next_power_of_2(P * K),
            KDB=triton.next_power_of_2(K * D), num_warps=2)

    def verificado(self, cap, idx: torch.Tensor, n: int) -> None:
        st = _estados.get(idx.device)
        if st is None or n == 0:
            return
        from vllm.idiotsavant import arbol_q4

        _verif_kernel[(n,)](
            idx, cap.fila_de, cap.sobra, st.padre, st.tok, st.tau, st.acepta,
            st.evalua, st.base, cap.bi, cap.bi.stride(0), cap.b32, cap.b32.stride(0),
            cap.b16, cap.b16.stride(0), self.ai, self.ai.stride(0), self.a32,
            self.a32.stride(0), self.a16, self.a16.stride(0), cap.oi["idx"][0],
            cap.o32["s"][0], cap.o32["lp"][0], cap.o16["x"][0], cap.o16["g"][0],
            T=st.T, P_=P, K_=K, D_=D, KDB=triton.next_power_of_2(K * D),
            RATIO=arbol_q4.RATIO, BONO=F.HOJA_BONO, FUERA=F.HOJA_FUERA,
            SIN_PADRE=F.HOJA_SIN_PADRE, CIERRE=F.HOJA_CIERRE,
            SIN_CORR=F.HOJA_SIN_CORRESPONDENCIA, ORIGEN_BONO=F.ORIGEN_BONO,
            UNICA=HOJA_UNICA, num_warps=2)

    def calentar(self, corr, cap, cand, cache, cu, sin) -> int:
        """Compila al arrancar (``Corrector.calentar``) los kernels del arbol y las
        variantes del rechazo liviano que usa (pasos int64, ``lp_hoja``), sin
        tocar nada del estado (ranura -1, una fila que no es del borrador)."""
        dev = cand.device
        i32 = torch.int32
        n = corr.max_num_reqs + 1
        forma = torch.zeros(n, dtype=i32, device=dev)
        hojas = torch.full((1, 2), -1, dtype=i32, device=dev)
        alt = torch.zeros(n, P, dtype=torch.int64, device=dev)
        lanz = 0
        for con in (False, True):
            # sin forma, ``propuesto`` pasa ``idx`` en su lugar (los mismos tipos)
            f_, h_, a_ = (forma, hojas, alt) if con else (sin, sin, sin)
            _propuesta_kernel[(1,)](
                sin, f_, h_, a_, a_.stride(0) if con else 0, cand, cand.stride(0),
                cand.stride(1), corr.s_srv, corr.x, corr.g, self.ai, self.ai.stride(0),
                self.a32, self.a32.stride(0), self.a16, self.a16.stride(0), cap.sobra,
                CON_FORMA=con, P_=P, K_=K, D_=D, PB=triton.next_power_of_2(P),
                PKB=triton.next_power_of_2(P * K), KDB=triton.next_power_of_2(K * D),
                num_warps=2)
            lanz += 1
        from vllm.idiotsavant import arbol_q4

        if _estados.get(dev) is None:
            _estados[dev] = _Estado(n, arbol_q4.T, dev)
        # ``idx_mapping`` y ``expanded_idx_mapping``: int32 o int64 segun el camino
        # del engine (con el arbol llegan en int64)
        for s_ in (sin, sin.long()):
            self.verificado(cap, s_, 1)
            lanz += 1
        # ``anotar_paso`` (con y sin residuo) en la ranura de sobra (la ultima, que
        # ningun pedido usa) y ``pasos_rechazo``: los tipos fijos de sus kernels
        T_ = arbol_q4.T
        i64 = torch.int64
        for res in (False, True):
            anotar_paso(torch.full((1,), n - 1, dtype=i64, device=dev),
                        torch.zeros(T_, dtype=i64, device=dev),
                        torch.arange(-1, T_ - 1, dtype=i32, device=dev)[None],
                        torch.zeros(T_, dtype=i64, device=dev),
                        torch.ones(1, dtype=i32, device=dev),
                        torch.zeros(1, dtype=i32, device=dev),
                        torch.ones(n, dtype=torch.float32, device=dev), res, T_,
                        # la cadena sola: evalua = -1, ``_unica_ev_kernel`` no lee
                        draft_logits=(torch.zeros(1, P, 64, device=dev)
                                      if res and HOJA_UNICA else None))
            lanz += 1
        pasos_rechazo(sin.long(), torch.zeros(1, dtype=i64, device=dev))
        lanz += 1
        p64 = torch.zeros(1, dtype=torch.int64, device=dev)
        for s_ in (sin, sin.long()):
            for dt in (torch.float32, torch.bfloat16):
                cap.rechazo_vocab(torch.zeros(1, 64, dtype=dt, device=dev), cu, s_,
                                  p64, cache, (p64, p64, p64))
                lanz += 3
        return lanz

    def fuentes(self, lo: int, nfil: int) -> dict:
        return {"ai": self.ai[lo:lo + nfil],
                "a32": self.a32[lo:lo + nfil, O_LPH:O_LPH + P * K]}

    @staticmethod
    def armar(hb: dict, nfil: int, ok: np.ndarray) -> dict:
        """Los ``CAMPOS_ARBOL`` de las filas guardables de un bloque copiado."""
        ai = hb["ai"][:nfil].numpy()[ok]
        a32 = hb["a32"][:nfil].numpy()[ok]
        m = len(ai)
        c = {"hoja_idx": ai[:, O_HIDX:O_HIDX + P], "hoja_tok": ai[:, O_HTOK:O_HTOK + P],
             "hoja_origen": ai[:, O_HORIG:O_HORIG + P],
             "hoja_eval": ai[:, O_HEVAL:O_HEVAL + P],
             "origen": ai[:, O_ORIG:O_ORIG + P],
             "lp_hoja": a32[:, :P * K].reshape(m, P, K)}
        out = {k: np.ascontiguousarray(v).astype(F.CAMPOS_ARBOL[k][1])
               for k, v in c.items()}
        out[F.CAMPO_IDX_CADENA] = np.ascontiguousarray(
            ai[:, O_ICAD:O_ICAD + P]).astype(F.IDX_CADENA[1])
        return out


# --- contadores (hilo escritor) ---------------------------------------------------
CLAVES = ("pasos", "emitidos", "primer", "hojas_eval_cambio", "hojas_acept_cambio",
          "hojas_eval_igual", "hojas_acept_igual", "pos_cadena", "pos_bono",
          "hojas_fuera", "hojas_sin_padre", "hojas_cierre", "hojas_sin_corr",
          "pasos_arbol_t", "corr_1", "corr_2", "corr_otro",
          "crudo_1", "crudo_2", "crudo_otro")
_cuentas: dict = collections.defaultdict(collections.Counter)
# por (version, tramo): pasos, emitidos, acept_0 .. acept_{P-1}, hojas_*
_por_tramo: dict = collections.defaultdict(collections.Counter)
_candado = threading.Lock()


def reiniciar() -> None:
    """Los contadores en cero: son solo del arranque en curso (``CapturaArbol``)."""
    with _candado:
        _cuentas.clear()
        _por_tramo.clear()


def por_tramo() -> dict:
    """Copia de los contadores por (version, tramo)."""
    with _candado:
        return {k: dict(c) for k, c in _por_tramo.items()}


def _puesto(punt: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Puesto (0 = primero) del candidato k en cada fila de ``punt`` [M, K]: cuantos
    tienen un puntaje mayor (los empates no lo bajan)."""
    v = np.take_along_axis(punt, k[:, None], 1)
    return (punt > v).sum(1)


def contar(filas: dict, tabla_version: np.ndarray | None = None) -> dict:
    """Suma a los contadores por version de la capa las filas guardables de un
    bloque (con ``CAMPOS_ARBOL``) y devuelve los acumulados."""
    m = filas["meta"]
    ns = m["ns"].astype(np.int64)
    lim = np.minimum(np.minimum(ns, m["nb"].astype(np.int64)), P)
    jj = np.arange(P)[None, :]
    camino = jj < lim[:, None]
    temp = m["temp"].astype(np.float32)
    T_ = np.where(temp != 0, temp, 1.0).astype(np.float32)   # tsafe del servidor
    tope = m["tope"].astype(np.float32)
    G = np.where(np.isfinite(tope) & (tope > 0), tope, np.inf)[:, None, None]
    s = filas["s"].astype(np.float32)
    g = np.clip(filas["g"].astype(np.float32), -G, G)
    corr = s + (m["tau"].astype(np.float32) * T_[:, None])[..., None] * g
    cand = filas["cand"].astype(np.int64)
    emit = filas["emit"][:, :P].astype(np.int64)
    origen = filas["origen"]
    horig = filas["hoja_origen"]
    heval = filas["hoja_eval"].astype(bool)
    tramo = np.minimum(m["tramo"][:, 0].astype(np.int64), len(opciones.TRAMOS) - 1)
    # hojas evaluadas: cambio el orden de los dos primeros de la fila del nodo
    rh, jh = np.nonzero(heval)
    cambio_h = (np.argsort(-corr[rh, jh], 1, kind="stable")[:, :2]
                != np.argsort(-s[rh, jh], 1, kind="stable")[:, :2]).any(1)
    acept_h = horig[rh, jh] == F.HOJA_BONO
    # 2: la hoja determinista con un solo candidato vivo (VLLM_Q4_ARBOL_HOJA_UNICA)
    unica_h = filas["hoja_eval"][rh, jh] == 2
    # la version de cada fila: la de la correctora y, si estan, la de la capa int8
    # de la cabeza (``cab_version``) y la de la tabla R2 (``tabla_version``, solo
    # para contar: no va al disco); -1 sin esa capa
    n_f = len(ns)
    ver = np.stack([m["version"].astype(np.int64),
                    np.asarray(filas.get("cab_version", np.full(n_f, -1)), np.int64),
                    np.asarray(tabla_version if tabla_version is not None
                               else np.full(n_f, -1), np.int64)], 1)
    with _candado:
        for v0, v1, v2, t in {(int(a[0]), int(a[1]), int(a[2]), int(b))
                              for a, b in zip(ver, tramo, strict=True)}:
            st = ((ver[:, 0] == v0) & (ver[:, 1] == v1) & (ver[:, 2] == v2)
                  & (tramo == t))
            ct = _por_tramo[((v0, v1, v2), t)]
            ct["pasos"] += int(st.sum())
            ct["emitidos"] += int(ns[st].sum())
            for j in range(P):
                ct[f"acept_{j}"] += int((ns[st] >= j + 2).sum())
            sh = st[rh]
            ct["hojas_eval_cambio"] += int((sh & cambio_h).sum())
            ct["hojas_acept_cambio"] += int((sh & cambio_h & acept_h).sum())
            ct["hojas_eval_igual"] += int((sh & ~cambio_h).sum())
            ct["hojas_acept_igual"] += int((sh & ~cambio_h & acept_h).sum())
            if HOJA_UNICA:
                ct["hojas_eval_unica"] += int((sh & unica_h).sum())
                ct["hojas_acept_unica"] += int((sh & unica_h & acept_h).sum())
        for v in np.unique(m["version"]):
            sel = m["version"] == v
            c = _cuentas[int(v)]
            c["pasos"] += int(sel.sum())
            c["emitidos"] += int(ns[sel].sum())
            c["primer"] += int((ns[sel] >= 2).sum())
            cam = camino & sel[:, None]
            c["pos_cadena"] += int((cam & (origen == F.ORIGEN_CADENA)).sum())
            c["pos_bono"] += int((cam & (origen == F.ORIGEN_BONO)).sum())
            c["hojas_fuera"] += int(((horig == F.HOJA_FUERA) & sel[:, None]).sum())
            c["hojas_sin_padre"] += int(((horig == F.HOJA_SIN_PADRE)
                                         & sel[:, None]).sum())
            c["hojas_cierre"] += int(((horig == F.HOJA_CIERRE) & sel[:, None]).sum())
            c["hojas_sin_corr"] += int(((horig == F.HOJA_SIN_CORRESPONDENCIA)
                                        & sel[:, None]).sum())
            # pasos con alguna hoja verificada y temperatura > 0
            c["pasos_arbol_t"] += int((sel & (temp > 0)
                                       & (horig != F.HOJA_SIN).any(1)).sum())
            # puesto del emitido en el camino (fila recorrida de cada posicion)
            r, j = np.nonzero(cam)
            if len(r):
                eq = cand[r, j] == emit[r, j][:, None]
                hay = eq.any(1)
                k = eq.argmax(1)
                for nombre, pu in (("corr", corr[r, j]), ("crudo", s[r, j])):
                    pz = _puesto(pu, k)
                    c[f"{nombre}_1"] += int((hay & (pz == 0)).sum())
                    c[f"{nombre}_2"] += int((hay & (pz == 1)).sum())
                    c[f"{nombre}_otro"] += int((~hay | (pz > 1)).sum())
            sv = sel[rh]
            c["hojas_eval_cambio"] += int((sv & cambio_h).sum())
            c["hojas_acept_cambio"] += int((sv & cambio_h & acept_h).sum())
            c["hojas_eval_igual"] += int((sv & ~cambio_h).sum())
            c["hojas_acept_igual"] += int((sv & ~cambio_h & acept_h).sum())
        return {v: dict(c) for v, c in _cuentas.items()}


def linea(acum: dict) -> str:
    partes = []
    for v, c in sorted(acum.items()):
        p = max(c.get("pasos", 0), 1)
        partes.append(
            f"version {v}: pasos {c.get('pasos', 0)}, tok/paso "
            f"{c.get('emitidos', 0) / p:.3f}, primer token {c.get('primer', 0) / p:.3f}"
            f"; hojas evaluadas/aceptadas con la capa cambiando el orden "
            f"{c.get('hojas_eval_cambio', 0)}/{c.get('hojas_acept_cambio', 0)}, sin "
            f"cambiarlo {c.get('hojas_eval_igual', 0)}/{c.get('hojas_acept_igual', 0)}"
            f"; posiciones cadena {c.get('pos_cadena', 0)}, bono de hoja "
            f"{c.get('pos_bono', 0)}, fuera de camino con padre "
            f"{c.get('hojas_fuera', 0)}, sin padre {c.get('hojas_sin_padre', 0)}, "
            f"cierre {c.get('hojas_cierre', 0)}, sin correspondencia "
            f"{c.get('hojas_sin_corr', 0)}; pasos con arbol y T > 0 "
            f"{c.get('pasos_arbol_t', 0)}; "
            f"puesto del emitido corregido 1/2/otro {c.get('corr_1', 0)}/"
            f"{c.get('corr_2', 0)}/{c.get('corr_otro', 0)}, crudo "
            f"{c.get('crudo_1', 0)}/{c.get('crudo_2', 0)}/{c.get('crudo_otro', 0)}")
    return "[Q4 VIVO ARBOL] " + " | ".join(partes)


def linea_tramo(pt: dict) -> str:
    """``[Q4 VIVO TRAMO]``: por version y tramo, pasos, tok/paso, aceptacion por
    posicion (aceptados en j / pasos) y hojas evaluadas/aceptadas."""
    partes = []
    for (v, t), c in sorted(pt.items()):
        p = max(c.get("pasos", 0), 1)
        if isinstance(v, tuple):
            # (correctora, capa int8 de la cabeza, tabla R2); -1 sin esa capa
            v = (f"{v[0]}" + (f" int8 {v[1]}" if v[1] >= 0 else "")
                 + (f" tabla {v[2]}" if v[2] >= 0 else ""))
        partes.append(
            f"version {v} {opciones.TRAMOS[t]}: pasos {c.get('pasos', 0)}, tok/paso "
            f"{c.get('emitidos', 0) / p:.3f}, aceptacion por posicion "
            + "/".join(f"{c.get(f'acept_{j}', 0) / p:.3f}" for j in range(P))
            + f"; hojas evaluadas/aceptadas cambiando el orden "
            f"{c.get('hojas_eval_cambio', 0)}/{c.get('hojas_acept_cambio', 0)}, sin "
            f"cambiarlo {c.get('hojas_eval_igual', 0)}/{c.get('hojas_acept_igual', 0)}"
            + (f"; de ellas con un solo candidato vivo (hoja determinista) "
               f"{c.get('hojas_eval_unica', 0)}/{c.get('hojas_acept_unica', 0)}"
               if HOJA_UNICA else ""))
    return "[Q4 VIVO TRAMO] " + " | ".join(partes)
