# SPDX-License-Identifier: Apache-2.0
"""El arbol reducido del Qwen4 en el model runner v2 (``VLLM_Q4_ARBOL``, desactivada por
defecto). No toca ``arbol_runner.py`` (el del 27B) ni ``opciones.py``: lo instala
``gdn_sk70_q4.al_cargar`` al cargar el modelo, solo con la opcion, envolviendo
``MambaHybridModelState`` (``prepare_attn`` y ``prepare_inputs``).

Cada paso, antes de armar los metadatos de atencion (``prepare_attn``, donde
``arbol_q4.ajustar_qsa`` lee ``retro``):

- paso de verificacion uniforme (todos los pedidos con 8 filas, sin prefill): la forma
  de cada pedido sale de ``arbol_q4.forma(base, HOJAS)`` (``VLLM_Q4_ARBOL_HOJAS``: los
  nodos de la cadena de los que cuelga una hoja, en orden; vacia = la cadena) y se
  escriben ``padre`` (SK-97), ``salto`` (SK-98/SK-99) y ``retro`` (QSA y RoPE) de sus
  filas;
- cualquier otro paso: si el anterior escribio un arbol, se reponen esas filas a la
  cadena. Asi toda fila que un kernel lee en el paso tiene el contenido del paso.

Despues de ``prepare_inputs``: posiciones de RoPE (``rope_state``, mrope de la
candidata) = base + profundidad. Las ranuras de la KV siguen por fila
(``input_batch.positions`` no se toca).

Lo que falta (etapas siguientes): ``camino`` y ``ventana`` tras aceptar una hoja (la
compactacion), la aceptacion por recorrido y la eleccion de las hojas (etapa B). Hasta
entonces una forma con hojas solo sirve para mirar el forward; la aceptacion de la
cadena trata las hojas como filas siguientes.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from vllm.idiotsavant import arbol_q4
from vllm.logger import init_logger

log = init_logger(__name__)

HOJAS = tuple(int(x) for x in os.environ.get("VLLM_Q4_ARBOL_HOJAS", "").split(",")
              if x.strip())
T = arbol_q4.T


class _E:
    instalado = False
    pasos = 0
    pasos_arbol = 0
    sucias = 0          # filas [0, sucias) con contenido de arbol del paso anterior
    pedidos_sucios = 0
    en_arbol = False    # el paso en curso es de arbol (para RoPE)
    filas = 0
    h_salto = None      # copias fijadas en CPU de lo que se sube por paso
    h_retro = None
    h_padre = None
    subida = None       # evento tras las copias del paso: antes de reescribir las
    #                     copias fijadas se espera (si la placa va atrasada)


E = _E()


def _uniforme(ib) -> bool:
    R = int(ib.num_reqs)
    if R == 0 or bool(ib.is_prefilling_np[:R].any()):
        return False
    return bool((ib.num_scheduled_tokens[:R] == T).all())


def _staging(a) -> None:
    if E.h_salto is None:
        n, p = a.salto.shape[0], a.padre.shape[0]
        E.h_salto = torch.ones(n, dtype=torch.int32, pin_memory=True)
        E.h_retro = torch.zeros(n, dtype=torch.int64, pin_memory=True)
        E.h_padre = torch.zeros(p, T, dtype=torch.int32, pin_memory=True)


def armar(ib, a) -> None:
    """Escribe los buffers del paso en ``a`` (arbol_q4._Placa). Sin sincronizar: lo
    de la CPU sale de arreglos que el runner ya tiene en numpy."""
    _staging(a)
    if E.subida is not None:
        E.subida.synchronize()
        E.subida = None
    R = int(ib.num_reqs)
    E.pasos += 1
    E.en_arbol = False
    if _uniforme(ib) and a.padre.shape[0] >= R:
        n = R * T
        salto, retro, padre = E.h_salto[:n].numpy(), E.h_retro[:n].numpy(), \
            E.h_padre[:R].numpy()
        hay_hojas = False
        for r in range(R):
            base = int(ib.num_computed_tokens_np[r])
            pr = arbol_q4.forma(base, list(HOJAS))
            prof = arbol_q4.profundidades(pr)
            f = np.arange(T)
            padre[r] = pr
            salto[r * T:(r + 1) * T] = f - np.asarray(pr)
            retro[r * T:(r + 1) * T] = f - np.asarray(prof)
            hay_hojas |= pr != list(range(-1, T - 1))
        if hay_hojas or E.sucias:
            m = max(n, E.sucias)
            if m > n:  # filas del paso anterior que este no cubre: a la cadena
                E.h_salto[n:m].fill_(1)
                E.h_retro[n:m].zero_()
            a.salto[:m].copy_(E.h_salto[:m], non_blocking=True)
            a.retro[:m].copy_(E.h_retro[:m], non_blocking=True)
            mp = max(R, E.pedidos_sucios)
            if mp > R:
                E.h_padre[R:mp] = torch.arange(-1, T - 1, dtype=torch.int32)
            a.padre[:mp].copy_(E.h_padre[:mp], non_blocking=True)
            E.subida = torch.cuda.Event()
            E.subida.record()
        E.sucias, E.pedidos_sucios = (n, R) if hay_hojas else (0, 0)
        E.en_arbol, E.filas = hay_hojas, n
        if hay_hojas:
            E.pasos_arbol += 1
    elif E.sucias:  # paso sin arbol despues de uno con arbol: a la cadena
        E.h_salto[:E.sucias].fill_(1)
        E.h_retro[:E.sucias].zero_()
        E.h_padre[:E.pedidos_sucios] = torch.arange(-1, T - 1, dtype=torch.int32)
        a.salto[:E.sucias].copy_(E.h_salto[:E.sucias], non_blocking=True)
        a.retro[:E.sucias].copy_(E.h_retro[:E.sucias], non_blocking=True)
        a.padre[:E.pedidos_sucios].copy_(E.h_padre[:E.pedidos_sucios],
                                         non_blocking=True)
        E.subida = torch.cuda.Event()
        E.subida.record()
        E.sucias = E.pedidos_sucios = 0
    if E.pasos % 2000 == 0:
        log.warning("[Q4 ARBOL] %d pasos, %d con hojas (forma %s)", E.pasos,
                    E.pasos_arbol, list(HOJAS))


def rope(out: dict, a) -> None:
    """Posiciones de RoPE de las filas del arbol = base + profundidad."""
    if not E.en_arbol:
        return
    pos = out.get("positions")
    if pos is None:
        raise RuntimeError("VLLM_Q4_ARBOL=1: el modelo no usa rope_state (mrope); "
                           "las posiciones 1D tambien dan las ranuras de la KV y no "
                           "se pueden mover sin separarlas")
    pos[..., :E.filas] -= a.retro[:E.filas].to(pos.dtype)


def instalar() -> None:
    if not arbol_q4.ACTIVO or E.instalado:
        return
    from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh

    msc = mh.MambaHybridModelState
    attn0, inp0 = msc.prepare_attn, msc.prepare_inputs

    def prepare_attn(self, input_batch, *args, **kw):
        if not kw.get("for_capture", False):
            armar(input_batch, arbol_q4.placa(input_batch.idx_mapping.device))
        return attn0(self, input_batch, *args, **kw)

    def prepare_inputs(self, input_batch, req_states):
        out = inp0(self, input_batch, req_states)
        rope(out, arbol_q4.placa(input_batch.idx_mapping.device))
        return out

    msc.prepare_attn, msc.prepare_inputs = prepare_attn, prepare_inputs
    E.instalado = True
    log.info("[Q4 ARBOL] instalado en el runner v2: forma con hojas de %s",
             list(HOJAS) or "ninguna (la cadena)")
