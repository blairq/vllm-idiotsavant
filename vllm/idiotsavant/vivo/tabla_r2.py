# SPDX-License-Identifier: Apache-2.0
"""Tabla R2 del borrador del Qwen4 en el engine (``VLLM_Q4_VIVO_TABLA``,
desactivada por defecto; pide la capa correctora, ``VLLM_Q4_VIVO_CORRECTOR``).

Va en el lugar de g de la capa correctora (``tabla_r2_formato``: la cuenta, el
hash y el archivo; ``tabla_r2_kernels``: el kernel). Tres ranuras de tablas en la
placa (la 0 en cero: ``out = pares``, los mismos bits que sin tabla) y la ranura en
servicio en un int32 de la placa que el grafo lee en cada paso: cargar en la ranura
libre y ponerla en servicio es una orden entre pasos, sin regrabar ni cortar la
generacion. Con la tabla en servicio la fila que recorre el recorrido es la de la
tabla (la correctora se deja en su ranura 0: solo captura). Las ordenes, la foto
entre rangos, las cuentas de aceptacion por version y las metricas
(``vllm:q4_vivo_capa_*`` cuando va sola) son las de ``cabeza_i8.CabezaI8``.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from vllm.idiotsavant.vivo import tabla_r2_formato as TF
from vllm.idiotsavant.vivo.cabeza_i8 import CabezaI8
from vllm.logger import init_logger

logger = init_logger(__name__)

PREFIJO = "[Q4 VIVO TABLA]"


class TablaR2(CabezaI8):
    """Ranuras de tablas, la ranura en servicio y las ordenes. Hereda de
    ``CabezaI8`` solo lo de servicio y metricas (``_usar``, ``_anotar``,
    ``_sumas``, ``historia_servicio``, ``capa_metricas``, ``foto``)."""

    def __init__(self, device: torch.device, mem=None,
                 d: TF.Disposicion = TF.DEFECTO) -> None:
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("VLLM_Q4_VIVO_TABLA: solo en la placa (kernel Triton)")
        self.dev = dev
        self.d = d
        self.kernels = True
        z = dict(dtype=torch.int32, device=dev)
        self.w = torch.zeros(TF.RANURAS, d.ntot, dtype=torch.float32, device=dev)
        self.uso = torch.zeros(1, **z)
        self.version_t = torch.zeros(1, **z)
        self.usar = 0
        self.ranuras: dict[int, dict] = {0: {
            "version": 0, "archivo": "", "sha256": "",
            "crc32": TF.crc32(np.zeros(d.ntot, np.float32)), "prueba": None,
            "ranura": 0}}
        self.historia: list[dict] = []
        self.cargados = 0
        self.descartados = 0
        self._ev: torch.cuda.Event | None = None
        self.mem = mem
        self.buscar_mem = True
        self.anterior: int | None = None
        self._acum: dict[int, torch.Tensor] = {}
        self.servicio: dict[int, float] = {0: time.time()}
        self._base: torch.Tensor | None = None
        self._base = self._sumas()
        self.al_cambiar = None
        self._sin_hist = torch.zeros(8, dtype=torch.int32, device=dev)
        self._sin_nh = torch.zeros(1, dtype=torch.int32, device=dev)

    # --- la cuenta (dentro del grafo) --------------------------------------------
    def aplicar(self, pares, out, cand, ancla, req, temp_t, tau_t, grupo_t, apag,
                tope_t, num_reqs: int, P: int, K: int, vivo_grupo: int,
                hist=None, nh=None, g_out=None) -> None:
        from vllm.idiotsavant.vivo.tabla_r2_kernels import tabla_r2_kernel

        has_hist = 1 if (hist is not None and nh is not None) else 0
        has_g = 1 if g_out is not None else 0
        tabla_r2_kernel[(num_reqs, P, K)](
            pares, out, cand, ancla, req, temp_t, tau_t, grupo_t, apag, self.uso,
            tope_t, self.w, hist if has_hist else self._sin_hist,
            nh if has_hist else self._sin_nh, has_hist,
            g_out if has_g else self._sin_nh, has_g, vivo_grupo,
            P=P, K=K, NTOT=self.d.ntot,
            OFF_A=self.d.offset["A"], OFF_B=self.d.offset["B"],
            BC=self.d.bits["C"], BA=self.d.bits["A"], BB=self.d.bits["B"],
            NO_HAY=TF.NO_HAY, num_warps=4)

    def tabla(self, s: int) -> np.ndarray:
        """El vector de la ranura ``s`` (sincroniza)."""
        return self.w[s].cpu().numpy()

    # --- ordenes (entre pasos, los dos rangos) ---------------------------------------
    def orden(self, o: dict) -> dict:
        """``{"accion": "cargar", "tabla", "version", "archivo", "sha256",
        "crc32", "usar"?, "prueba"?}``, ``{"accion": "usar", "ranura"}`` o
        ``{"accion": "descartado", "version", "prueba"}``; ``{"rechazo": motivo}``
        sin tocar nada si no se puede."""
        accion = o.get("accion")
        antes = self.foto()
        if accion == "cargar":
            s = 2 if self.usar == 1 else 1
            try:
                w = TF.de_orden(o["tabla"], self.d)
                version = o["version"]
                if isinstance(version, bool) or not isinstance(version, int) or (
                        version < 1):
                    raise ValueError(f"version {version!r}: va >= 1")
                crc = TF.crc32(w)
                if o.get("crc32") not in (None, crc):
                    raise ValueError(f"crc32 {o.get('crc32')}: la tabla da {crc}")
            except (KeyError, TypeError, ValueError) as ex:
                return {"rechazo": f"tabla: {type(ex).__name__}: {ex}"}
            self._copiar(s, w)
            self.ranuras[s] = {"version": version, "archivo": o.get("archivo", ""),
                               "sha256": o.get("sha256", ""), "crc32": crc,
                               "prueba": o.get("prueba"), "ranura": s}
            self.cargados += 1
            self._anotar("cargado", version, s, o.get("prueba"))
            if o.get("usar"):
                self._usar(s)
        elif accion == "usar":
            s = o.get("ranura")
            if isinstance(s, bool) or not isinstance(s, int) or s not in self.ranuras:
                return {"rechazo": f"ranura {s!r}: no esta cargada"}
            self._usar(s)
        elif accion == "descartado":
            self.descartados += 1
            self._anotar("descartado", o.get("version"), None, o.get("prueba"))
        else:
            return {"rechazo": f"accion {accion!r}: va cargar, usar o descartado"}
        return {"antes": antes, "despues": self.foto()}

    def _copiar(self, s: int, w: np.ndarray) -> None:
        if self._ev is not None:
            self._ev.synchronize()
        t = torch.from_numpy(np.ascontiguousarray(w, np.float32)).pin_memory()
        self.w[s].copy_(t, non_blocking=True)
        self._ev = torch.cuda.Event()
        self._ev.record()

    def control(self) -> dict:
        """Lo de ``/vivo/estado`` de este rango (sincroniza): la foto, la ranura en
        la placa y una suma de verificacion de los bits de cada ranura."""
        return {
            **self.foto(),
            "uso_placa": int(self.uso.item()),
            "suma_pesos": [int(self.w[s].view(torch.int32).to(torch.int64).sum())
                           for s in range(TF.RANURAS)],
            "archivo": self.ranuras[self.usar]["archivo"],
            "disposicion": self.d.texto(),
            "cargados": self.cargados, "descartados": self.descartados,
            "anterior": self.anterior, "historia": self.historia[-8:],
        }


def instalar(device, mem) -> TablaR2:
    from vllm.idiotsavant.vivo import opciones

    d = opciones.tabla_disposicion()
    t = TablaR2(device, mem, d)
    logger.info("%s instalada en el lugar de g de la capa correctora: 3 ranuras de "
                "%d casillas (%s); la ranura 0 deja la fila de siempre", PREFIJO,
                d.ntot, d.texto())
    return t
