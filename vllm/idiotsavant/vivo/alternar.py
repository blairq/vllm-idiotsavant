# SPDX-License-Identifier: Apache-2.0
"""Medicion del empujon de la memoria corta alternandolo dentro del mismo pedido.

Opcion de la orden ``memoria`` (``POST /vivo/memoria``): ``alternar`` K (pasos por
bloque; 0, por defecto, desactivada) y ``alternar_semilla`` (entero >= 0). Global, no
por tramo.

``alternar_que`` elige lo que se apaga en los bloques «sin» (``QUE``): ``beta`` (el
empujon de la lista entero: beta 0), ``corr`` (solo el extra de las correcciones: g 0
con el mismo beta) o ``pares`` (solo el empujon de pares: beta_pares 0 con la lista
igual). Todo lo demas queda identico, incluida la anotacion de la lista, de las
marcas y de los pares.

Activada, los pasos con propuesta de cada pedido se parten en bloques de K y los
bloques en pares (2j, 2j + 1); en cada par uno lleva el empujon («con») y el otro no
(«sin»), en el orden que da el bit ``orden[pedido, j]``: una sucesion de bits al azar
fija por (semilla, crc32 del id externo del pedido), la misma en los dos rangos.
En un paso «sin» ``armar`` deja ``beta_req`` del pedido en 0: la cabeza no toca la
fila (la salida temprana de ``empujar``, la misma que con beta 0), asi que ese paso
es bit a bit el de beta 0. La lista se anota igual en los dos brazos (``anotar`` no
mira el brazo). Solo cuenta el grupo vivo; en el control beta ya es 0.

Desactivada: ``armar`` y ``Vivo.verificado`` no hacen nada mas (una comparacion en
el host); los mismos bits y ninguna operacion de la placa de mas.

Cuentas (en la placa, sin sincronizar; las lee ``resumen``), por tramo de la
propuesta (el de antes del paso, como ``anotar``) y el total, y por brazo
(0 sin, 1 con): ``pasos`` (con propuesta), ``aceptados`` (emitidos - 1 del paso),
``propuestos`` (P por paso) y ``aceptados2`` (suma de cuadrados de los aceptados por
paso). Por par de bloques completo, por tramo, la diferencia apareada
d = media de aceptados por paso del bloque «con» - la del «sin» (solo los pasos del
tramo; el tramo cuenta si los dos bloques tienen pasos en el) y se suman
``pares``, ``suma_d``, ``suma_d2``. Lo mismo por pedido (cerrado al dejar la
ranura). Un par incompleto (el pedido termino o se desalojo) no cuenta; un pedido que
vuelve de un desalojo empieza los bloques de nuevo.

Cambiar ``alternar`` o la semilla (incluido ``neutro``, que la desactiva) pone en
cero todas las cuentas y los bloques: cada medicion empieza limpia.
"""

from __future__ import annotations

import time
import zlib

import numpy as np
import torch

from vllm.idiotsavant.vivo import opciones

NT = len(opciones.TRAMOS)
CAMPOS = ("pasos", "aceptados", "propuestos", "aceptados2")
CAMPOS_PARES = ("pares", "suma_d", "suma_d2")
BRAZOS = ("sin", "con")
QUE = ("beta", "corr", "pares")
# pares de bloques con orden propio por pedido (despues se repite)
PARES = 4096
K_MAX = 1 << 20
SEMILLA_MAX = 2 ** 63 - 1


def leer(o: dict) -> dict:
    """``alternar`` / ``alternar_semilla`` de la orden ``memoria`` (``ValueError``
    si estan mal); {} si no vienen."""
    out = {}
    if o.get("alternar") is not None:
        x = o["alternar"]
        if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x <= K_MAX:
            raise ValueError(f"alternar {x!r}: va un entero de 0 (desactivada) a "
                             f"{K_MAX} (pasos por bloque)")
        out["alternar"] = int(x)
    if o.get("alternar_que") is not None:
        x = o["alternar_que"]
        if x not in QUE:
            raise ValueError(f"alternar_que {x!r}: va una de {list(QUE)}")
        out["alternar_que"] = QUE.index(x)
    if o.get("alternar_semilla") is not None:
        x = o["alternar_semilla"]
        if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x <= SEMILLA_MAX:
            raise ValueError(f"alternar_semilla {x!r}: va un entero >= 0")
        out["alternar_semilla"] = int(x)
    return out


def clave(pedido: str | None, r: int) -> int:
    return zlib.crc32(pedido.encode()) if pedido is not None else 1 << 32 | r


def orden_de(semilla: int, clave_: int) -> np.ndarray:
    """Bit por par de bloques (1: el primer bloque del par es «con»)."""
    g = np.random.default_rng([int(semilla), int(clave_)])
    return g.integers(0, 2, PARES, dtype=np.int8)


class Alternar:
    def __init__(self, filas: int, posiciones: int, device: torch.device) -> None:
        dev = device
        self.P = posiciones
        self.descarte = filas - 1
        # lo pedido (host; ``guardar``/``restaurar`` de la memoria) y lo vigente
        self.host = np.zeros(3, np.int64)          # [k, semilla, que]
        self.k = 0
        self.desde = 0.0
        self.pedidos_desde = 0
        self.semilla = 0
        self.que = 0
        self.pasos_req = torch.zeros(filas, dtype=torch.int64, device=dev)
        self.brazo_req = torch.ones(filas, dtype=torch.int64, device=dev)
        self.orden_req = torch.zeros(filas, PARES, dtype=torch.int64, device=dev)
        # par en curso por ranura: [tramo + total, brazo, (pasos, aceptados)]
        self.par_req = torch.zeros(filas, NT + 1, 2, 2, dtype=torch.int64,
                                   device=dev)
        self.ped = torch.zeros(filas, NT + 1, 2, len(CAMPOS), dtype=torch.int64,
                               device=dev)
        self.ped_pares = torch.zeros(filas, NT + 1, len(CAMPOS_PARES),
                                     dtype=torch.float64, device=dev)
        self.cuentas = torch.zeros(NT + 1, 2, len(CAMPOS), dtype=torch.int64,
                                   device=dev)
        self.pares = torch.zeros(NT + 1, len(CAMPOS_PARES), dtype=torch.float64,
                                 device=dev)
        self._claves = np.zeros(filas, np.int64)
        self._fila = torch.arange(filas, device=dev)
        self._tramos = torch.arange(NT + 1, device=dev)

    @property
    def activa(self) -> bool:
        return self.k > 0

    # --- orden y tablas (host) -----------------------------------------------------
    def poner(self, nuevos: dict) -> None:
        if "alternar" in nuevos:
            self.host[0] = nuevos["alternar"]
        if "alternar_semilla" in nuevos:
            self.host[1] = nuevos["alternar_semilla"]
        if "alternar_que" in nuevos:
            self.host[2] = nuevos["alternar_que"]

    def neutro(self) -> None:
        self.host[:] = 0

    def foto(self) -> dict:
        return {"alternar": int(self.host[0]), "alternar_semilla": int(self.host[1]),
                "alternar_que": QUE[int(self.host[2])]}

    @staticmethod
    def foto_neutra() -> dict:
        return {"alternar": 0, "alternar_semilla": 0, "alternar_que": QUE[0]}

    def subir(self, pedidos: list[str | None]) -> bool:
        """Despues de cada orden: si cambio lo vigente, todo a cero y el orden de los
        pedidos que ya ocupan ranura (True)."""
        k, s, q = int(self.host[0]), int(self.host[1]), int(self.host[2])
        if (k, s, q) == (self.k, self.semilla, self.que):
            return False
        self.k, self.semilla, self.que = k, s, q
        # el acumulado global (``cuentas``, ``pares``) va desde aca
        self.desde = time.time() if k else 0.0
        self.pedidos_desde = 0
        for t in (self.pasos_req, self.par_req, self.ped, self.ped_pares,
                  self.cuentas, self.pares):
            t.zero_()
        self.brazo_req.fill_(1)
        if k:
            for r, p in enumerate(pedidos):
                if p is not None:
                    self._claves[r] = clave(p, r)
                    self.orden_req[r].copy_(torch.from_numpy(
                        orden_de(s, self._claves[r]).astype(np.int64)))
        return True

    def reiniciar(self, r: int, pedido: str | None) -> None:
        """Pedido nuevo en la ranura ``r`` (host, una vez por pedido)."""
        if not self.activa:
            return
        self.pedidos_desde += 1
        self.pasos_req[r] = 0
        self.par_req[r] = 0
        self.ped[r] = 0
        self.ped_pares[r] = 0
        self._claves[r] = clave(pedido, r)
        self.orden_req[r].copy_(torch.from_numpy(
            orden_de(self.semilla, self._claves[r]).astype(np.int64)))

    def cerrar(self, r: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Lo del pedido que deja la ranura (en la placa) o None si esta
        desactivada."""
        if not self.activa:
            return None
        return self.ped[r].clone(), self.ped_pares[r].clone()

    # --- en el paso (placa, sin sincronizar) ---------------------------------------
    def armar(self, mem) -> None:
        """Despues de copiar las tablas de la memoria (``Memoria.armar``): el brazo
        de la propuesta que viene y, en los pasos «sin», 0 en lo que se alterna
        (``beta_req`` entero, ``corr_req`` o ``bp_req``)."""
        blq = torch.div(self.pasos_req, self.k, rounding_mode="floor")
        par = torch.div(blq, 2, rounding_mode="floor").remainder_(PARES)
        o = self.orden_req.gather(1, par[:, None]).squeeze(1)
        # 1: con (el primero del par si o == 1, el segundo si o == 0)
        torch.bitwise_xor(blq.remainder(2), o, out=self.brazo_req)
        b = self.brazo_req.to(torch.float32)
        if self.que == 0:
            mem.beta_req.mul_(b[:, None])
        elif self.que == 1:
            mem.corr_req.mul_(b)
        else:
            mem.bp_req.mul_(b)

    def contar(self, idx: torch.Tensor, ns: torch.Tensor, grupo_req: torch.Tensor,
               tramo_req: torch.Tensor, cand_req: torch.Tensor) -> None:
        """Desde ``Vivo.verificado``, ANTES de ``anotar`` (que borra ``cand_req``):
        ``idx`` ranuras del paso (-1 relleno), ``ns`` emitidos por fila, el grupo y
        el tramo de la propuesta, ``cand_req`` [ranuras, P, K] de la cabeza (>= 0:
        hubo propuesta)."""
        n = idx.shape[0]
        seguro = torch.where(idx >= 0, idx, self.descarte).to(torch.int64)
        prop = ((idx >= 0) & (cand_req[seguro, 0, 0] >= 0)
                & (grupo_req[seguro] == opciones.VIVO))
        acc = (ns[:n].to(torch.int64) - 1).clamp(min=0) * prop
        uno = prop.to(torch.int64)
        t = tramo_req[seguro].to(torch.int64).clamp(0, NT - 1)
        b = self.brazo_req[seguro]
        val = torch.stack([uno, acc, uno * self.P, acc * acc], dim=1)   # [n, 4]
        # [n, NT + 1, 2]: la celda del tramo y la del total, en el brazo del paso
        sel = ((self._tramos[None, :] == t[:, None])
               | (self._tramos[None, :] == NT))[:, :, None] & (
            torch.arange(2, device=idx.device)[None, None, :] == b[:, None, None])
        sel = sel & prop[:, None, None]
        aporte = sel[..., None].to(torch.int64) * val[:, None, None, :]
        self.cuentas += aporte.sum(0)
        self.ped.index_add_(0, seguro, aporte)
        self.par_req.index_add_(0, seguro, aporte[..., :2])
        self.pasos_req.index_add_(0, seguro, uno)
        # pares completos: diferencia de medias por tramo con los dos brazos
        fin = prop & (self.pasos_req[seguro].remainder(2 * self.k) == 0)
        m = self.par_req[seguro].to(torch.float64)                    # [n, NT+1, 2, 2]
        ok = fin[:, None] & (m[..., 0] > 0).all(-1)                    # [n, NT+1]
        media = m[..., 1] / m[..., 0].clamp(min=1)
        d = torch.where(ok, media[..., 1] - media[..., 0], 0.0)
        pp = torch.stack([ok.to(torch.float64), d, d * d], dim=-1)     # [n, NT+1, 3]
        self.pares += pp.sum(0)
        self.ped_pares.index_add_(0, seguro, pp)
        borrar = (fin & (idx >= 0)).to(torch.int64)
        self.par_req.index_copy_(
            0, seguro, self.par_req[seguro] * (1 - borrar)[:, None, None, None])

    # --- lectura -------------------------------------------------------------------
    @staticmethod
    def bloque(c: np.ndarray, p: np.ndarray) -> dict:
        """``c`` [NT+1, 2, 4], ``p`` [NT+1, 3] -> por tramo y total."""
        out = {}
        for ti, tn in enumerate((*opciones.TRAMOS, "total")):
            out[tn] = {bn: [int(x) for x in c[ti, bi]]
                       for bi, bn in enumerate(BRAZOS)}
            out[tn]["pares"] = [float(x) for x in p[ti]]
        return out

    def resumen(self, pedidos: dict, ranura: dict) -> dict:
        """Cuentas totales y por pedido (sincroniza). ``pedidos``: los registros de
        ``Memoria.pedidos``; ``ranura``: pedido -> ranura de los abiertos."""
        out = {"alternar": self.k, "alternar_semilla": self.semilla,
               "alternar_que": QUE[self.que],
               "desde": self.desde, "pedidos_desde": self.pedidos_desde,
               "activa": self.activa, "campos": list(CAMPOS),
               "campos_pares": list(CAMPOS_PARES), "brazos": list(BRAZOS),
               **self.bloque(self.cuentas.cpu().numpy(), self.pares.cpu().numpy())}
        por = {}
        for pedido, reg in pedidos.items():
            segs = [(c.cpu().numpy(), p.cpu().numpy()) for c, p in reg.get("alt", ())]
            if pedido in ranura and self.activa:
                r = ranura[pedido]
                segs.append((self.ped[r].cpu().numpy(),
                             self.ped_pares[r].cpu().numpy()))
            if not segs:
                continue
            c = sum(x[0] for x in segs)
            p = sum(x[1] for x in segs)
            if not c[NT, :, 0].any():
                continue
            por[pedido] = self.bloque(c, p)
        out["pedidos"] = por
        return out
