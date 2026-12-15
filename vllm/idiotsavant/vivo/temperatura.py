# SPDX-License-Identifier: Apache-2.0
"""Temperatura del borrador vivo (A2): un factor tau por tramo y posicion.

Tabla ``tabla`` ``[2 * NT, P]`` float32 en la placa (fila ``grupo * NT + tramo``; las
del grupo de control quedan siempre en 1), igual en los dos rangos, escrita EN EL
LUGAR entre pasos. Cada paso, antes del borrador, ``control.Vivo.armar`` copia la
fila de cada pedido a ``tau_req`` ``[max_num_reqs + 1, P]``.

Donde se aplica: en ``_walk_q4_tau_kernel`` (``borrador_muestreo_q4.py``, copia de
``_walk_q4_kernel``, que queda como estaba), en cada posicion j, DESPUES de las
penalizaciones y de los filtros (min_p,
top_k, top_p, que se deciden sobre ``s / T`` sin tau) y ANTES del sorteo y del
``store`` de ``realized_scores``::

    s_j <- s_j / tau_req[pedido, j]        (division en float32; -inf queda -inf)

El sorteo es ``argmax(s_j / T + gumbel)`` y el rechazo lee ``draft_logits =
realized_scores = s_j`` (los mismos, ya divididos), asi que la q del rechazo es
``softmax(s_j / T)``: la distribucion de la que salio el token. Con tau = 1 la
division da los mismos bits (``x / 1 == x``, tambien para -inf). Es el orden
``despues`` de ``tools/idiotsavant/qwen4/vivo/reproducir.py`` (``--tau-orden``).

Valores: se rechazan los no finitos y los que no son positivos; los demas se recortan
a ``[TAU_MIN, TAU_MAX]`` (0,5 - 2,0, contrato) y la orden dice cuales se recortaron.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from vllm.idiotsavant.vivo import opciones

NT = len(opciones.TRAMOS)
TAU_MIN, TAU_MAX = opciones.TAU_MIN, opciones.TAU_MAX


def validar(valores, posiciones: int | None = None) -> list[float]:
    """Lista de P floats finitos y positivos (``ValueError`` si no)."""
    if not isinstance(valores, (list, tuple)):
        raise ValueError("valores: va una lista de numeros, uno por posicion")
    if posiciones is not None and len(valores) != posiciones:
        raise ValueError(f"valores: van {posiciones} (posiciones del borrador), "
                         f"vinieron {len(valores)}")
    if not 1 <= len(valores) <= opciones.POSICIONES_MAX:
        raise ValueError(f"valores: de 1 a {opciones.POSICIONES_MAX}")
    out = []
    for x in valores:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"valores: {x!r} no es un numero")
        x = float(x)
        if not math.isfinite(x) or x <= 0:
            raise ValueError(f"valores: {x!r} (van finitos y positivos; se recortan "
                             f"a [{TAU_MIN}, {TAU_MAX}])")
        out.append(x)
    return out


def recortar(valores: list[float]) -> tuple[np.ndarray, list[int]]:
    v = np.asarray(valores, np.float32)
    r = np.clip(v, np.float32(TAU_MIN), np.float32(TAU_MAX)).astype(np.float32)
    return r, [j for j in range(len(v)) if r[j] != v[j]]


class Temperatura:
    def __init__(self, posiciones: int, device: torch.device) -> None:
        self.P = posiciones
        self.tabla = torch.ones(2 * NT, posiciones, dtype=torch.float32,
                                device=device)
        self.tau = np.ones((NT, posiciones), np.float32)

    def subir(self) -> None:
        self.tabla[:NT].copy_(torch.from_numpy(self.tau))

    def espejo_ok(self) -> bool:
        t = self.tabla.cpu()
        return bool(torch.equal(t[:NT], torch.from_numpy(self.tau))
                    and torch.equal(t[NT:], torch.ones_like(t[NT:])))

    def foto(self) -> list[list[float]]:
        return [[float(x) for x in fila] for fila in self.tau]
