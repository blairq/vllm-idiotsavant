# SPDX-License-Identifier: Apache-2.0
"""Memoria corta del borrador (DFlash2-plus etapa 1, ``VLLM_Q4_VIVO_MEMORIA``).

Ventana por pedido con los ultimos N tokens EMITIDOS (sin el prompt), en la placa, en
los dos rangos, indexada por la ranura del pedido (``[max_num_reqs + 1, N]``; la
ultima ranura es de descarte):

* ``ids`` int32: el token (-1 vacio);
* ``pos`` int32: su indice dentro de lo generado (0 = primer token emitido; -1 vacio).
  El token de indice g vive en la columna ``g % N``;
* ``largo`` int64: tokens emitidos hasta ahora (la cabeza de la cola es ``largo % N``).

La actualiza ``anotar`` desde ``Vivo.verificado`` con los mismos tensores del muestreo
que ``tramo.actualizar`` (``sampled``/``num_sampled``, iguales en los dos rangos), sin
sincronizar, antes de ``armar``/``propose`` del mismo paso: el borrador del paso t ve
lo aceptado hasta el paso t mas el token extra. ``reiniciar`` la vacia al entrar el
pedido (si vuelve de un desalojo, la llena con lo ya generado).

Lo que propuso el recorrido por posicion (lo escribe el kernel del recorrido):
``prop`` int32 (id o -1), ``tipo`` int8 (0 nada, 1 par, 2 palabra sola) y ``beta``
float32 (el empujon aplicado). ``anotar`` cuenta, antes de escribir la ventana, las
propuestas de las posiciones con token emitido y cuantas coincidieron con el emitido
(``cuentas`` ``[grupo, tramo, posicion, tipo, (propuestas, aciertos)]`` int64) y
vuelve ``prop`` a -1 en los pedidos verificados.

Empujon beta por tramo y posicion, dos tablas (par / palabra sola) como la de tau:
``tabla_par``/``tabla_uno`` ``[2 * NT, P]`` float32 (filas de control siempre en 0),
espejo en el host (``par``/``uno``), copiadas a ``par_req``/``uno_req`` por pedido en
``armar``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from vllm.idiotsavant.vivo import opciones

NT = len(opciones.TRAMOS)
NG = len(opciones.GRUPOS)
TIPOS = ("par", "uno")
BETA_MIN, BETA_MAX = opciones.BETA_MIN, opciones.BETA_MAX


def validar(valores, posiciones: int) -> list[float]:
    """Lista de P floats finitos y >= 0 (``ValueError`` si no)."""
    if not isinstance(valores, list | tuple):
        raise ValueError("beta: va una lista de numeros, uno por posicion")
    if len(valores) != posiciones:
        raise ValueError(f"beta: van {posiciones} (posiciones del borrador), "
                         f"vinieron {len(valores)}")
    out = []
    for x in valores:
        if isinstance(x, bool) or not isinstance(x, int | float):
            raise ValueError(f"beta: {x!r} no es un numero")
        x = float(x)
        if not math.isfinite(x) or x < 0:
            raise ValueError(f"beta: {x!r} (van finitos y >= 0; se recorta a "
                             f"[{BETA_MIN}, {BETA_MAX}])")
        out.append(x)
    return out


def recortar(valores: list[float]) -> tuple[np.ndarray, list[int]]:
    v = np.asarray(valores, np.float32)
    r = np.clip(v, np.float32(BETA_MIN), np.float32(BETA_MAX)).astype(np.float32)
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
        self.ids = torch.full((filas, n), -1, dtype=torch.int32, device=device)
        self.pos = torch.full_like(self.ids, -1)
        self.largo = torch.zeros(filas, dtype=torch.int64, device=device)
        self.prop = torch.full((filas, P), -1, dtype=torch.int32, device=device)
        self.tipo = torch.zeros((filas, P), dtype=torch.int8, device=device)
        self.beta = torch.zeros((filas, P), dtype=torch.float32, device=device)
        self.cuentas = torch.zeros((NG, NT, P, len(TIPOS), 2), dtype=torch.int64,
                                   device=device)
        self.tabla_par = torch.zeros(2 * NT, P, dtype=torch.float32, device=device)
        self.tabla_uno = torch.zeros_like(self.tabla_par)
        self.par = np.zeros((NT, P), np.float32)
        self.uno = np.zeros((NT, P), np.float32)
        self.par_req = torch.zeros(filas, P, dtype=torch.float32, device=device)
        self.uno_req = torch.zeros_like(self.par_req)
        # columnas de ``sampled`` (P + 1 a lo sumo) y posiciones, de una vez
        self._col = torch.arange(P + 1, dtype=torch.int64, device=device)
        self._j = torch.arange(P, dtype=torch.int64, device=device)

    # --- ventana ---------------------------------------------------------------------
    def reiniciar(self, r: int, generados: Sequence[int] = ()) -> None:
        """Ranura ``r`` vacia; ``generados``: lo ya emitido si vuelve de un desalojo
        (quedan los ultimos N)."""
        self.ids[r] = -1
        self.pos[r] = -1
        self.prop[r] = -1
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
        """Despues de verificar (los dos rangos, sin sincronizar): cuenta las
        propuestas del paso anterior contra lo emitido y agrega lo emitido a la
        ventana. ``tramo_req`` es el de ANTES de este paso (el que tenia el pedido
        cuando se propuso). Las filas sin pedido van a la ranura de descarte."""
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
        prop = self.prop[fila, :k]
        tipo = self.tipo[fila, :k].to(torch.int64)
        cuenta = vale[:, :k] & (prop >= 0) & (tipo > 0) & real[:, None]
        acierto = cuenta & (prop == tok[:, :k])
        g = grupo_req[fila].to(torch.int64).clamp(0, NG - 1)
        t = tramo_req[fila].to(torch.int64).clamp(0, NT - 1)
        celda = (((g * NT + t)[:, None] * self.P + self._j[None, :k])
                 * len(TIPOS) + (tipo - 1).clamp(min=0)) * 2
        plano = self.cuentas.view(-1)
        plano.index_add_(0, celda.flatten(), cuenta.flatten().to(torch.int64))
        plano.index_add_(0, (celda + 1).flatten(), acierto.flatten().to(torch.int64))
        self.prop.index_fill_(0, fila, -1)

        largo = self.largo[fila]
        gen = largo[:, None] + self._col[None, :c]
        destino = torch.where(vale & real[:, None], fila[:, None], self.descarte)
        col = gen % self.N
        self.ids.index_put_((destino, col), tok)
        self.pos.index_put_((destino, col), gen.to(torch.int32))
        self.largo.index_put_((fila,), largo + torch.where(real, ns, 0))

    def ventana(self, r: int) -> tuple[list[int], list[int]]:
        """(ids, posiciones) de la ranura ``r`` en orden de emision (sincroniza;
        para pruebas y ``/vivo/estado``)."""
        ids, pos = self.ids[r].cpu().numpy(), self.pos[r].cpu().numpy()
        orden = np.argsort(np.where(pos >= 0, pos, np.iinfo(np.int32).max),
                           kind="stable")
        orden = orden[pos[orden] >= 0]
        return ids[orden].tolist(), pos[orden].tolist()

    # --- tablas ----------------------------------------------------------------------
    def armar(self, fila: torch.Tensor) -> None:
        torch.index_select(self.tabla_par, 0, fila, out=self.par_req)
        torch.index_select(self.tabla_uno, 0, fila, out=self.uno_req)

    def subir(self) -> None:
        self.tabla_par[:NT].copy_(torch.from_numpy(self.par))
        self.tabla_uno[:NT].copy_(torch.from_numpy(self.uno))

    def espejo_ok(self) -> bool:
        ok = True
        for tabla, host in ((self.tabla_par, self.par), (self.tabla_uno, self.uno)):
            t = tabla.cpu()
            ok = ok and torch.equal(t[:NT], torch.from_numpy(host)) and torch.equal(
                t[NT:], torch.zeros_like(t[NT:]))
        return bool(ok)

    def foto(self) -> dict:
        return {"beta_par_tramo": [[float(x) for x in f] for f in self.par],
                "beta_uno_tramo": [[float(x) for x in f] for f in self.uno]}

    def tablas(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.tabla_par, self.tabla_uno

    def resumen(self) -> dict:
        """Cuentas por grupo, tramo y tipo (sumadas las posiciones) y por posicion
        (sincroniza)."""
        c = self.cuentas.cpu().numpy()
        out: dict = {"N": self.N}
        for gi, gn in enumerate(opciones.GRUPOS):
            for ti, tn in enumerate(opciones.TRAMOS):
                d = {}
                for k, kn in enumerate(TIPOS):
                    pr, ac = c[gi, ti, :, k, 0], c[gi, ti, :, k, 1]
                    d[kn] = {"propuestas": int(pr.sum()), "aciertos": int(ac.sum()),
                             "por_posicion": [[int(a), int(b)]
                                              for a, b in zip(pr, ac)]}
                out[f"{gn}/{tn}"] = d
        return out
