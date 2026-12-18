# SPDX-License-Identifier: Apache-2.0
"""Capa int8 de la cabeza del borrador del Qwen4 (``VLLM_Q4_VIVO_CABEZA``,
desactivada por defecto; apagada no se instala nada).

Va entre SK-42bf y SK-56 de la cabeza int8rg (``lm_head_int8_q4``) SOLO en el
camino del borrador: ``instalar`` (desde ``borrador_w8_q4.preparar``, el gancho del
Qwen4 en ``DFlash2Speculator.load_model``) cambia el ``lm_head`` del modelo del
borrador por ``CabezaBorradorQ4``, un envoltorio que comparte los buffers de la
cabeza del Qwen4 (``q4i8_q``, ``q4i8_s``, ``q4i8_signos``, ``q4i8_gscale``) y
delega el resto de sus atributos; el ``lm_head`` del Qwen4 (el de la verificacion)
no cambia. Su ``quant_method`` llama al op ``idiotsavant::q4_cabeza_borrador_i8``:

    xq, sx = SK-42bf(x)              (a8_q4.q8_cuda, sin cambios)
    xq'    = capa(xq)                (cabeza_i8_kernels.capa_i8_kernel, enteros)
    y      = SK-56(xq', sx, q, s)    (lm_head_int8_q4.sk56, sin cambios)

``sx`` pasa sin tocar: la capa toma y devuelve int8 con la misma escala por token.
La cuenta entera esta en ``cabeza_i8_formato``. Tres ranuras de direccion fija
(0: ceros, la cabeza de siempre bit a bit; 1 y 2: de trabajo) y la ranura en
servicio en un int32 de la placa (``uso``), como la capa correctora: cargar
escribe la ranura libre (los pesos viajan en la orden, ya validados por la API) y
poner en servicio es cambiar ese entero, sin recapturar grafos. El borrador esta
replicado en los dos rangos (misma ``x``, mismos pesos por la orden a los dos), asi
que ``xq'`` es la misma en los dos; ``control`` da la suma de verificacion de cada
rango para comparar.

Para la captura (``corrector.CapturaLiviana``): el op deja en ``cap_xq``/``cap_sx``
la entrada de la capa de las filas de la ultima llamada (``[num_reqs * P]``, en el
orden de ``compute_candidates``) y en ``cap_sal`` su salida.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from vllm.idiotsavant.vivo import cabeza_i8_formato as CF
from vllm.logger import init_logger

log = init_logger(__name__)

PREFIJO = "[Q4 VIVO CABEZA]"
HS, R, RANURAS = CF.HS, CF.R, CF.RANURAS
BK, BC = 256, 256
HISTORIA = 64


def _suma_control(t: torch.Tensor) -> int:
    """Suma de verificacion entera de un tensor (sus bytes como enteros, pesados
    por la posicion modulo 65521): sincroniza."""
    v = t.contiguous().view(-1)
    if v.dtype == torch.float32:
        v = v.view(torch.int32)
    v = v.to(torch.int64)
    w = torch.arange(v.numel(), dtype=torch.int64, device=v.device) % 65521 + 1
    return int((v * w).sum().item())


class CabezaI8:
    """Ranuras de pesos, la ranura en servicio, las ordenes y lo capturado."""

    def __init__(self, filas: int, device: torch.device) -> None:
        dev = torch.device(device)
        self.dev = dev
        self.kernels = dev.type == "cuda"
        z = dict(dtype=torch.int32, device=dev)
        self.V = torch.zeros(RANURAS, R, HS, dtype=torch.int8, device=dev)
        self.b = torch.zeros(RANURAS, R, **z)
        self.mv = torch.zeros(RANURAS, R, **z)
        self.sv = torch.zeros(RANURAS, R, **z)
        self.U = torch.zeros(RANURAS, HS, R, dtype=torch.int8, device=dev)
        self.mu = torch.zeros(RANURAS, HS, **z)
        self.su = torch.zeros(RANURAS, HS, **z)
        self.uso = torch.zeros(1, **z)
        # version en servicio (la lee la captura, en la placa)
        self.version_t = torch.zeros(1, **z)
        self.filas = int(filas)
        self.cap_xq = torch.zeros(self.filas, HS, dtype=torch.int8, device=dev)
        self.cap_sx = torch.zeros(self.filas, dtype=torch.float32, device=dev)
        self.cap_sal = torch.zeros(self.filas, HS, dtype=torch.int8, device=dev)
        self.cap_n = torch.zeros(1, **z)
        self.usar = 0
        self.ranuras: dict[int, dict] = {0: {"version": 0, "archivo": "",
                                             "sha256": "", "crc32": CF.crc32(CF.cero()),
                                             "ranura": 0}}
        self.historia: list[dict] = []
        self.cargados = 0
        self._ev: torch.cuda.Event | None = None

    def tensores(self) -> tuple[torch.Tensor, ...]:
        return (self.V, self.b, self.mv, self.sv, self.U, self.mu, self.su, self.uso)

    # --- la cuenta ----------------------------------------------------------------
    def aplicar(self, xq: torch.Tensor) -> torch.Tensor:
        """xq' int8 [T, HS] de ``xq`` int8 [T, HS] con la ranura en servicio."""
        T = xq.shape[0]
        if not self.kernels:
            return self.aplicar_ref(xq)
        y = torch.empty_like(xq)
        if T:
            from vllm.idiotsavant.vivo.cabeza_i8_kernels import capa_i8_kernel

            capa_i8_kernel[(T,)](xq, y, *self.tensores(), HS=HS, R=R, BK=BK, BC=BC,
                                 num_warps=4)
        return y

    def aplicar_ref(self, xq: torch.Tensor) -> torch.Tensor:
        """La de ``cabeza_i8_formato.emular`` con los pesos de la ranura en
        servicio (sincroniza; para la CPU y las pruebas)."""
        s = int(self.uso.item())
        p = self.pesos(s)
        y = CF.emular(xq.cpu().numpy(), p)
        return torch.from_numpy(y).to(xq.device)

    def pesos(self, s: int) -> dict[str, np.ndarray]:
        """Los pesos de la ranura ``s`` (sincroniza)."""
        return {k: getattr(self, k)[s].cpu().numpy().astype(dt)
                for k, (_, dt) in CF.PESOS.items()}

    # --- ordenes (entre pasos, los dos rangos) ---------------------------------------
    def orden(self, o: dict) -> dict:
        """``{"accion": "cargar", "pesos", "version", "archivo", "sha256", "crc32",
        "usar"?}`` o ``{"accion": "usar", "ranura"}``; ``{"rechazo": motivo}`` sin
        tocar nada si no se puede."""
        accion = o.get("accion")
        antes = self.foto()
        if accion == "cargar":
            s = 2 if self.usar == 1 else 1
            if o.get("ranura") not in (None, s):
                return {"rechazo": f"ranura {o['ranura']}: la libre es {s} (la "
                                   f"{self.usar} esta en servicio)"}
            try:
                p = CF.pesos_de_orden(o["pesos"])
                version = o["version"]
                if isinstance(version, bool) or not isinstance(version, int) or (
                        version < 1):
                    raise ValueError(f"version {version!r}: va >= 1 (la 0 es la de "
                                     "arranque, la cabeza de siempre)")
                crc = CF.crc32(p)
                if o.get("crc32") not in (None, crc):
                    raise ValueError(f"crc32 {o.get('crc32')}: los pesos dan {crc}")
            except (KeyError, TypeError, ValueError) as ex:
                return {"rechazo": f"pesos: {type(ex).__name__}: {ex}"}
            self._copiar(s, p)
            self.ranuras[s] = {"version": version, "archivo": o.get("archivo", ""),
                               "sha256": o.get("sha256", ""), "crc32": crc,
                               "ranura": s}
            self.cargados += 1
            self._anotar("cargado", version, s)
            if o.get("usar"):
                self._usar(s)
        elif accion == "usar":
            s = o.get("ranura")
            if isinstance(s, bool) or not isinstance(s, int) or s not in self.ranuras:
                return {"rechazo": f"ranura {s!r}: no esta cargada"}
            self._usar(s)
        else:
            return {"rechazo": f"accion {accion!r}: va cargar o usar"}
        return {"antes": antes, "despues": self.foto()}

    def _copiar(self, s: int, p: dict[str, np.ndarray]) -> None:
        if self._ev is not None:
            self._ev.synchronize()
        nb = self.dev.type == "cuda"
        for k in CF.PESOS:
            t = torch.from_numpy(np.ascontiguousarray(p[k]))
            if nb:
                t = t.pin_memory()
            getattr(self, k)[s].copy_(t.view(getattr(self, k)[s].shape),
                                      non_blocking=nb)
        if nb:
            self._ev = torch.cuda.Event()
            self._ev.record()

    def _usar(self, s: int) -> None:
        if s == self.usar:
            return
        self._anotar("usar", self.ranuras[s]["version"], s)
        self.usar = s
        self.uso.fill_(s)
        self.version_t.fill_(int(self.ranuras[s]["version"]))

    def _anotar(self, que: str, version, ranura) -> None:
        self.historia.append({"que": que, "version": version, "ranura": ranura,
                              "t": time.time()})
        del self.historia[:-HISTORIA]

    def foto(self) -> dict:
        """Lo que tiene que coincidir entre rangos despues de una orden (host)."""
        return {"usar": self.usar, "version": self.ranuras[self.usar]["version"],
                "crc32": {str(k): x["crc32"] for k, x in self.ranuras.items()}}

    def control(self) -> dict:
        """Lo de ``/vivo/estado`` de este rango (sincroniza): la foto, la suma de
        verificacion de los pesos de las tres ranuras y de la ranura en uso en la
        placa, y la de lo que entro y salio de la capa en la ultima llamada."""
        n = int(self.cap_n.item())
        return {
            **self.foto(),
            "uso_placa": int(self.uso.item()),
            "suma_pesos": [_suma_control(torch.cat([
                getattr(self, k)[s].reshape(-1).to(torch.int32) for k in CF.PESOS]))
                for s in range(RANURAS)],
            "filas": n,
            "suma_entrada": _suma_control(self.cap_xq[:n]) if n else 0,
            "suma_escala": _suma_control(self.cap_sx[:n]) if n else 0,
            "suma_salida": _suma_control(self.cap_sal[:n]) if n else 0,
            "distintas": (int((self.cap_xq[:n] != self.cap_sal[:n]).sum().item())
                          if n else 0),
            "cargados": self.cargados,
            "historia": self.historia[-8:],
        }


# --- el camino del borrador ----------------------------------------------------------


def adelante_cuda(x, q, s, sg, gscale, V, b, mv, sv, U, mu, su, uso, cap_xq, cap_sx,
                  cap_sal, cap_n) -> torch.Tensor:
    from vllm.idiotsavant import a8_q4, huellas_q4, lm_head_int8_q4
    from vllm.idiotsavant.vivo.cabeza_i8_kernels import capa_i8_kernel

    xq, sx = a8_q4.q8_cuda(x, sg, gscale)
    T = xq.shape[0]
    y8 = torch.empty_like(xq)
    if T:
        capa_i8_kernel[(T,)](xq, y8, V, b, mv, sv, U, mu, su, uso, HS=HS, R=R, BK=BK,
                             BC=BC, num_warps=4)
    n = min(T, cap_xq.shape[0])
    if n:
        cap_xq[:n].copy_(xq[:n])
        cap_sx[:n].copy_(sx.reshape(-1)[:n])
        cap_sal[:n].copy_(y8[:n])
    cap_n.fill_(n)
    y = lm_head_int8_q4.sk56(y8, sx, q, s)
    lm_head_int8_q4._diag_espera()
    huellas_q4.lm_head(y8, sx, y)
    return y


@torch.library.custom_op("idiotsavant::q4_cabeza_borrador_i8",
                         mutates_args=("cap_xq", "cap_sx", "cap_sal", "cap_n"))
def adelante(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, sg: torch.Tensor,
             gscale: torch.Tensor, V: torch.Tensor, b: torch.Tensor,
             mv: torch.Tensor, sv: torch.Tensor, U: torch.Tensor, mu: torch.Tensor,
             su: torch.Tensor, uso: torch.Tensor, cap_xq: torch.Tensor,
             cap_sx: torch.Tensor, cap_sal: torch.Tensor,
             cap_n: torch.Tensor) -> torch.Tensor:
    """bf16 [T, N]: SK-42bf, la capa int8 y SK-56 (cabeza del borrador)."""
    return adelante_cuda(x, q, s, sg, gscale, V, b, mv, sv, U, mu, su, uso, cap_xq,
                         cap_sx, cap_sal, cap_n)


@adelante.register_fake
def _adelante_fake(x, q, s, sg, gscale, V, b, mv, sv, U, mu, su, uso, cap_xq,
                   cap_sx, cap_sal, cap_n):
    return x.new_empty((x.shape[0], q.shape[0]), dtype=torch.bfloat16)


class MetodoCabezaBorrador:
    """``quant_method`` del envoltorio: solo ``apply`` (LogitsProcessor)."""

    def apply(self, layer, x: torch.Tensor, bias=None) -> torch.Tensor:
        assert bias is None, "cabeza del borrador int8 sin bias"
        base = layer.base_q4
        c = layer.capa_q4
        forma = x.shape
        y = torch.ops.idiotsavant.q4_cabeza_borrador_i8(
            x.reshape(-1, forma[-1]), base.q4i8_q, base.q4i8_s, base.q4i8_signos,
            base.q4i8_gscale, *c.tensores(), c.cap_xq, c.cap_sx, c.cap_sal, c.cap_n)
        return y.reshape(*forma[:-1], -1)

    def process_weights_after_loading(self, layer) -> None:
        pass


class CabezaBorradorQ4(torch.nn.Module):
    """El ``lm_head`` del borrador con la capa: comparte los buffers de la cabeza
    del Qwen4 (no los registra: no son parametros del borrador) y delega en ella
    todo atributo que no tenga (``shard_indices``, ``tp_size``,
    ``org_vocab_size``, ...)."""

    def __init__(self, base: torch.nn.Module, capa: CabezaI8) -> None:
        super().__init__()
        object.__setattr__(self, "base_q4", base)
        object.__setattr__(self, "capa_q4", capa)
        object.__setattr__(self, "quant_method", MetodoCabezaBorrador())

    def __getattr__(self, nombre: str):
        try:
            return super().__getattr__(nombre)
        except AttributeError:
            return getattr(object.__getattribute__(self, "base_q4"), nombre)

    def forward(self, *args, **kwargs):  # noqa: D401 - como ParallelLMHead
        raise RuntimeError("la cabeza del borrador se usa por quant_method.apply")


def instalar(spec) -> CabezaI8:
    """Desde ``borrador_w8_q4.preparar`` (solo el Qwen4, con la opcion): el
    envoltorio en el ``lm_head`` del modelo del borrador y ``spec._q4_cabeza``."""
    modelo = getattr(spec, "model", None)
    base = getattr(modelo, "lm_head", None)
    if base is None:
        raise RuntimeError(f"{PREFIJO} el borrador no tiene lm_head")
    if isinstance(base, CabezaBorradorQ4):
        return base.capa_q4
    if not getattr(base, "q4_int8", None):
        raise RuntimeError(f"{PREFIJO} VLLM_Q4_VIVO_CABEZA pide la cabeza int8rg "
                           "(VLLM_Q4_LM_HEAD_INT8=1): la capa va entre SK-42bf y SK-56")
    if getattr(base, "pn159_w", None) is not None:
        raise RuntimeError(f"{PREFIJO} VLLM_Q4_VIVO_CABEZA no va con el vocabulario "
                           "recortado del borrador (PN159)")
    if int(base.embedding_dim) != HS:
        raise RuntimeError(f"{PREFIJO} hidden {base.embedding_dim}: la capa es de {HS}")
    p = int(spec.num_speculative_steps)
    filas = int(spec.max_num_reqs) * p
    capa = CabezaI8(filas, base.q4i8_q.device)
    modelo.lm_head = CabezaBorradorQ4(base, capa)
    spec._q4_cabeza = capa
    if capa.kernels:
        # compila el kernel antes de grabar grafos (ranura 0: ceros)
        x = torch.zeros(1, HS, dtype=torch.int8, device=capa.dev)
        capa.aplicar(x)
        torch.cuda.synchronize(capa.dev)
    log.info("%s instalada en la cabeza del borrador (entre SK-42bf y SK-56): "
             "oculta %d, %d ranuras, captura de %d filas; la cabeza del Qwen4 sin "
             "cambio", PREFIJO, R, RANURAS, filas)
    return capa
