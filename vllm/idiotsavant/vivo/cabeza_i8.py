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
P_POS, N_ANC, BITS_ANC, NO_HAY = CF.P_POS, CF.N_ANC, CF.BITS_ANC, CF.NO_HAY
BK, BC = 64, 64
HISTORIA = 64
# versiones que entraron en servicio en ``vllm:q4_vivo_capa_historia`` (las mismas
# que la capa correctora, ``corrector.HISTORIA_SERVICIO``)
HISTORIA_SERVICIO = 8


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

    def __init__(self, filas: int, device: torch.device, mem=None,
                 p_pos: int = P_POS, hs: int = HS) -> None:
        dev = torch.device(device)
        self.dev = dev
        self.kernels = dev.type == "cuda"
        self.P = max(1, int(p_pos))
        self.HS = int(hs)
        z = dict(dtype=torch.int32, device=dev)
        self.V = torch.zeros(RANURAS, R, self.HS, dtype=torch.int8, device=dev)
        self.b = torch.zeros(RANURAS, R, **z)
        self.Ep = torch.zeros(RANURAS, P_POS, R, **z)
        self.Ea = torch.zeros(RANURAS, N_ANC, R, **z)
        self.mv = torch.zeros(RANURAS, R, **z)
        self.sv = torch.zeros(RANURAS, R, **z)
        self.U = torch.zeros(RANURAS, self.HS, R, dtype=torch.int8, device=dev)
        self.mu = torch.zeros(RANURAS, self.HS, **z)
        self.su = torch.zeros(RANURAS, self.HS, **z)
        self.uso = torch.zeros(1, **z)
        # version en servicio (la lee la captura, en la placa)
        self.version_t = torch.zeros(1, **z)
        self.filas = int(filas)
        self.max_r = max(1, (self.filas + self.P - 1) // self.P)
        # ancla (ultimo token verificado de Qwen4) por pedido del paso actual
        self.ctx_ancla = torch.full((self.max_r,), -1, dtype=torch.int64,
                                    device=dev)
        self.cap_xq = torch.zeros(self.filas, self.HS, dtype=torch.int8, device=dev)
        self.cap_sx = torch.zeros(self.filas, dtype=torch.float32, device=dev)
        self.cap_sal = torch.zeros(self.filas, self.HS, dtype=torch.int8, device=dev)
        self.cap_n = torch.zeros(1, **z)
        self.usar = 0
        self.ranuras: dict[int, dict] = {0: {"version": 0, "archivo": "",
                                             "sha256": "", "crc32": CF.crc32(CF.cero(self.HS)),
                                             "prueba": None, "ranura": 0}}
        self.historia: list[dict] = []
        self.cargados = 0
        self.descartados = 0
        self._ev: torch.cuda.Event | None = None
        # para ``vllm:q4_vivo_capa_*`` (como la capa correctora): la version
        # anterior, por version [aceptadas, rechazadas] del borrador del grupo vivo
        # mientras estuvo en servicio (las cuentas de la memoria corta, en la placa,
        # sin sincronizar al cambiar) y las versiones que entraron en servicio
        self.mem = mem
        # en el engine (``instalar``) la memoria se busca en el estado del proceso si
        # todavia no estaba; en las pruebas sueltas, no
        self.buscar_mem = False
        self.anterior: int | None = None
        self._acum: dict[int, torch.Tensor] = {}
        self.servicio: dict[int, float] = {0: time.time()}
        # la version 0 cuenta desde el arranque (con la memoria hallada despues, su
        # base es cero: las cuentas de la memoria tambien empiezan al arrancar)
        self._base: torch.Tensor | None = None
        self._base = self._sumas()
        self.al_cambiar = None

    def fijar_contexto(self, ancla: torch.Tensor) -> None:
        """Copia el token ancla por pedido del paso actual al buffer fijo de la
        placa (dentro del grafo, sin sincronizar)."""
        n = min(int(ancla.shape[0]), self.max_r)
        if n:
            self.ctx_ancla[:n].copy_(ancla[:n])

    def tensores(self) -> tuple[torch.Tensor, ...]:
        return (self.ctx_ancla, self.V, self.b, self.Ep, self.Ea, self.mv,
                self.sv, self.U, self.mu, self.su, self.uso)

    # --- la cuenta ----------------------------------------------------------------
    def aplicar(self, xq: torch.Tensor,
                ancla: torch.Tensor | None = None) -> torch.Tensor:
        """xq' int8 [T, HS] de ``xq`` int8 [T, HS] con la ranura en servicio."""
        if ancla is not None:
            self.fijar_contexto(ancla)
        T = xq.shape[0]
        if not self.kernels:
            return self.aplicar_ref(xq)
        y = torch.empty_like(xq)
        if T:
            from vllm.idiotsavant.vivo.cabeza_i8_kernels import capa_i8_kernel

            capa_i8_kernel[(T,)](
                xq, y, *self.tensores(), self.P, self.max_r,
                HS=self.HS, R=R, P_POS=P_POS, N_ANC=N_ANC, BITS_ANC=BITS_ANC,
                NO_HAY=NO_HAY, BK=BK, BC=BC, num_warps=4)
        return y

    def aplicar_ref(self, xq: torch.Tensor) -> torch.Tensor:
        """La de ``cabeza_i8_formato.emular`` con los pesos de la ranura en
        servicio (sincroniza; para la CPU y las pruebas)."""
        s = int(self.uso.item())
        p = self.pesos(s)
        T = xq.shape[0]
        t_idx = np.arange(T, dtype=np.int64)
        r_req = t_idx // self.P
        pos_j = np.minimum(t_idx - r_req * self.P, P_POS - 1)
        anc_buf = self.ctx_ancla.cpu().numpy()
        ancla = np.where(r_req < self.max_r,
                         anc_buf[np.minimum(r_req, self.max_r - 1)], -1)
        y = CF.emular(xq.cpu().numpy(), p, pos_j=pos_j, ancla=ancla)
        return torch.from_numpy(y).to(xq.device)

    def pesos(self, s: int) -> dict[str, np.ndarray]:
        """Los pesos de la ranura ``s`` (sincroniza)."""
        return {k: getattr(self, k)[s].cpu().numpy().astype(dt)
                for k, (_, dt) in CF.PESOS.items()}

    # --- ordenes (entre pasos, los dos rangos) ---------------------------------------
    def orden(self, o: dict) -> dict:
        """``{"accion": "cargar", "pesos", "version", "archivo", "sha256", "crc32",
        "usar"?, "prueba"?}``, ``{"accion": "usar", "ranura"}`` o ``{"accion":
        "descartado", "version", "prueba"}`` (una candidata del entrenador que no
        mejoro: solo se cuenta); ``{"rechazo": motivo}`` sin tocar nada si no se
        puede. ``prueba``: lo que midio el entrenador al decidir (``historia``)."""
        accion = o.get("accion")
        antes = self.foto()
        if accion == "cargar":
            s = 2 if self.usar == 1 else 1
            if o.get("ranura") not in (None, s):
                return {"rechazo": f"ranura {o['ranura']}: la libre es {s} (la "
                                   f"{self.usar} esta en servicio)"}
            try:
                p = CF.pesos_de_orden(o["pesos"])
                CF.validar_pesos(p, self.HS)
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
        """Pone en servicio la ranura ``s`` (un entero en la placa que el grafo lee
        en el paso siguiente). Las cuentas de aceptacion pasan a la version nueva
        como en ``Corrector._usar``; ``anterior`` cambia solo si cambia la version."""
        if s == self.usar:
            return
        ver = self.ranuras[self.usar]["version"]
        cur = self._sumas()
        if cur is not None and self._base is not None:
            d = cur - self._base
            self._acum[ver] = self._acum[ver] + d if ver in self._acum else d
        nueva = self.ranuras[s]["version"]
        if nueva != ver:
            self.anterior = ver
            self.servicio.pop(nueva, None)
            self.servicio[nueva] = time.time()
            while len(self.servicio) > HISTORIA_SERVICIO:
                self.servicio.pop(next(iter(self.servicio)))
        self._anotar("usar", nueva, s)
        self.usar = s
        self.uso.fill_(s)
        self.version_t.fill_(int(nueva))
        self._base = cur
        if self.al_cambiar is not None:
            self.al_cambiar(int(nueva), self.ranuras[s].get("prueba"))

    def _anotar(self, que: str, version, ranura, prueba=None) -> None:
        self.historia.append({"que": que, "version": version, "ranura": ranura,
                              "prueba": prueba, "t": time.time()})
        del self.historia[:-HISTORIA]

    # --- metricas (las de la capa correctora: ``vllm:q4_vivo_capa_*``) -------------
    def _sumas(self) -> torch.Tensor | None:
        """[aceptadas, rechazadas] del borrador del grupo vivo (las cuentas de la
        memoria corta, sumadas tramos y posiciones; como ``Corrector._sumas``), en
        la placa: no sincroniza. None sin la memoria."""
        if self.mem is None and self.buscar_mem:
            from vllm.idiotsavant.vivo import control

            self.mem = getattr(control.actual(), "mem", None)
        if self.mem is None:
            return None
        from vllm.idiotsavant.vivo import opciones
        from vllm.idiotsavant.vivo.memoria import CUENTAS

        c = self.mem.cuentas[opciones.VIVO]
        r = c[..., :, CUENTAS.index("borrador")].sum(dim=(0, 1))
        if self._base is None:
            self._base = torch.zeros_like(r)
        return r

    def _aceptacion_por_version(self) -> dict[str, dict]:
        """Aceptadas y verificadas de cada version mientras estuvo en servicio
        (sincroniza)."""
        ver = self.ranuras[self.usar]["version"]
        acum = dict(self._acum)
        cur = self._sumas()
        if cur is not None and self._base is not None:
            d = cur - self._base
            acum[ver] = acum[ver] + d if ver in acum else d
        out = {}
        for k, t in acum.items():
            a, r = (int(x) for x in t.tolist())
            out[str(k)] = {"aceptadas": a, "verificadas": a + r,
                           "aceptacion": a / (a + r) if a + r else None}
        return out

    def historia_servicio(self, acept: dict | None = None) -> list[dict]:
        """Las ultimas versiones que entraron en servicio, la de ahora primero
        (``orden`` 0), con los mismos datos que ``Corrector.historia_servicio``. La
        ``prueba`` es la del entrenador de la capa int8 (``cabeza_i8_vivo.py``):
        ``nueva``/``anterior`` son «el token real queda primero» de la candidata y
        de la servida en los pedidos apartados (no la aceptacion esperada de la
        correctora), ``margen``/``superior`` el IC95 de la diferencia."""
        if acept is None:
            acept = self._aceptacion_por_version()
        pruebas = {int(x["version"]): x.get("prueba") or {} for x in self.historia
                   if x["que"] == "cargado" and x.get("version") is not None}
        for r in self.ranuras.values():
            if r.get("prueba"):
                pruebas[int(r["version"])] = r["prueba"]
        out = []
        for i, (v, t) in enumerate(reversed(list(self.servicio.items()))):
            p = pruebas.get(v) or {}
            a = acept.get(str(v)) or {}
            out.append({
                "version": int(v), "orden": i, "cargada_s": float(t),
                "contra": p.get("contra"), "prueba_nueva": p.get("nueva"),
                "prueba_servida": p.get("anterior"),
                "prueba_inferior": p.get("margen"),
                "prueba_superior": p.get("superior"),
                "prueba_pedidos": p.get("pedidos"),
                "prueba_posiciones": p.get("posiciones"),
                "aceptadas": a.get("aceptadas"), "propuestas": a.get("verificadas")})
        return out

    def capa_metricas(self, datos: dict | None = None) -> dict:
        """Lo mismo que ``Corrector.capa_metricas`` (los nombres y etiquetas de
        ``vllm:q4_vivo_capa_*`` no cambian): version y aceptacion de la version en
        servicio y de la anterior, ``datos`` (las filas de la captura liviana por
        tramo, de la captura que la aloja) e historia."""
        acept = self._aceptacion_por_version()
        ver = self.ranuras[self.usar]["version"]

        def rol(v):
            return {"version": int(v),
                    "aceptacion": (acept.get(str(v)) or {}).get("aceptacion")}
        return {"actual": rol(ver),
                "anterior": None if self.anterior is None else rol(self.anterior),
                "datos": datos, "historia": self.historia_servicio(acept)}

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
            "archivo": self.ranuras[self.usar]["archivo"],
            "cargados": self.cargados,
            "descartados": self.descartados,
            "anterior": self.anterior,
            "historia": self.historia[-8:],
        }


# --- el camino del borrador ----------------------------------------------------------


def adelante_cuda(x, q, s, sg, gscale, ctx_ancla, V, b, Ep, Ea, mv, sv, U, mu,
                  su, uso, cap_xq, cap_sx, cap_sal, cap_n,
                  p_run: int) -> torch.Tensor:
    from vllm.idiotsavant import a8_q4, huellas_q4, lm_head_int8_q4
    from vllm.idiotsavant.vivo.cabeza_i8_kernels import capa_i8_kernel

    xq, sx = a8_q4.q8_cuda(x, sg, gscale)
    T = xq.shape[0]
    y8 = torch.empty_like(xq)
    if T:
        capa_i8_kernel[(T,)](
            xq, y8, ctx_ancla, V, b, Ep, Ea, mv, sv, U, mu, su, uso,
            p_run, int(ctx_ancla.shape[0]),
            HS=int(xq.shape[-1]), R=R, P_POS=P_POS, N_ANC=N_ANC, BITS_ANC=BITS_ANC,
            NO_HAY=NO_HAY, BK=BK, BC=BC, num_warps=4)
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
             gscale: torch.Tensor, ctx_ancla: torch.Tensor, V: torch.Tensor,
             b: torch.Tensor, Ep: torch.Tensor, Ea: torch.Tensor,
             mv: torch.Tensor, sv: torch.Tensor, U: torch.Tensor, mu: torch.Tensor,
             su: torch.Tensor, uso: torch.Tensor, cap_xq: torch.Tensor,
             cap_sx: torch.Tensor, cap_sal: torch.Tensor,
             cap_n: torch.Tensor, p_run: int) -> torch.Tensor:
    """bf16 [T, N]: SK-42bf, la capa int8 y SK-56 (cabeza del borrador)."""
    return adelante_cuda(x, q, s, sg, gscale, ctx_ancla, V, b, Ep, Ea, mv, sv, U,
                         mu, su, uso, cap_xq, cap_sx, cap_sal, cap_n, p_run)


@adelante.register_fake
def _adelante_fake(x, q, s, sg, gscale, ctx_ancla, V, b, Ep, Ea, mv, sv, U, mu,
                   su, uso, cap_xq, cap_sx, cap_sal, cap_n, p_run):
    return x.new_empty((x.shape[0], q.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("idiotsavant::q4_cabeza_borrador_generica",
                         mutates_args=("cap_xq", "cap_sx", "cap_sal", "cap_n"))
def adelante_generica(x: torch.Tensor, ctx_ancla: torch.Tensor, V: torch.Tensor,
                      b: torch.Tensor, Ep: torch.Tensor, Ea: torch.Tensor,
                      mv: torch.Tensor, sv: torch.Tensor, U: torch.Tensor,
                      mu: torch.Tensor, su: torch.Tensor, uso: torch.Tensor,
                      cap_xq: torch.Tensor, cap_sx: torch.Tensor,
                      cap_sal: torch.Tensor, cap_n: torch.Tensor,
                      p_run: int) -> torch.Tensor:
    """Camino generico (27B / lm_head PN139 o bf16/fp16): cuantiza x por token,
    aplica la capa int8, captura (xq, sx, y8) y suma el residuo entero * sx a x
    (con ranura 0: y8 == xq -> x sin cambio bit a bit)."""
    T, hs = int(x.shape[0]), int(x.shape[-1])
    xf = x.float()
    sx = (xf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0).to(torch.float32)
    xq = (xf / sx[:, None]).round().clamp(-127, 127).to(torch.int8)
    y8 = torch.empty_like(xq)
    if T:
        from vllm.idiotsavant.vivo.cabeza_i8_kernels import capa_i8_kernel

        capa_i8_kernel[(T,)](
            xq, y8, ctx_ancla, V, b, Ep, Ea, mv, sv, U, mu, su, uso,
            p_run, int(ctx_ancla.shape[0]),
            HS=hs, R=R, P_POS=P_POS, N_ANC=N_ANC, BITS_ANC=BITS_ANC,
            NO_HAY=NO_HAY, BK=BK, BC=BC, num_warps=4)
    n = min(T, cap_xq.shape[0])
    if n:
        cap_xq[:n].copy_(xq[:n])
        cap_sx[:n].copy_(sx[:n])
        cap_sal[:n].copy_(y8[:n])
    cap_n.fill_(n)
    delta = (y8.to(torch.int16) - xq.to(torch.int16)).float() * sx[:, None]
    return x + delta.to(x.dtype)


@adelante_generica.register_fake
def _adelante_generica_fake(x, ctx_ancla, V, b, Ep, Ea, mv, sv, U, mu, su, uso,
                            cap_xq, cap_sx, cap_sal, cap_n, p_run):
    return torch.empty_like(x)


class MetodoCabezaBorrador:
    """``quant_method`` del envoltorio: solo ``apply`` (LogitsProcessor)."""

    def apply(self, layer, x: torch.Tensor, bias=None) -> torch.Tensor:
        base = layer.base_q4
        c = layer.capa_q4
        forma = x.shape
        if getattr(base, "q4_int8", None):
            assert bias is None, "cabeza del borrador int8 sin bias"
            sub_q = getattr(base, "q4i8_sub_q", None)
            q_uso = sub_q if sub_q is not None else base.q4i8_q
            s_uso = base.q4i8_sub_s if sub_q is not None else base.q4i8_s
            y = torch.ops.idiotsavant.q4_cabeza_borrador_i8(
                x.reshape(-1, forma[-1]), q_uso, s_uso, base.q4i8_signos,
                base.q4i8_gscale, *c.tensores(), c.cap_xq, c.cap_sx, c.cap_sal,
                c.cap_n, c.P)
            return y.reshape(*forma[:-1], -1)
        x_mod = torch.ops.idiotsavant.q4_cabeza_borrador_generica(
            x.reshape(-1, forma[-1]), *c.tensores(), c.cap_xq, c.cap_sx,
            c.cap_sal, c.cap_n, c.P).reshape(forma)
        return base.quant_method.apply(base, x_mod, bias)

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


def _dev_de_base(base: torch.nn.Module) -> torch.device:
    if getattr(base, "q4i8_q", None) is not None:
        return base.q4i8_q.device
    for t in (*base.parameters(), *base.buffers()):
        return t.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def instalar(spec) -> CabezaI8:
    """Desde ``borrador_w8_q4.preparar`` (Qwen4 o 27B, con ``VLLM_Q4_VIVO_CABEZA``):
    el envoltorio en el ``lm_head`` del modelo del borrador y ``spec._q4_cabeza``."""
    modelo = getattr(spec, "model", None)
    base = getattr(modelo, "lm_head", None)
    if base is None:
        raise RuntimeError(f"{PREFIJO} el borrador no tiene lm_head")
    if isinstance(base, CabezaBorradorQ4):
        return base.capa_q4
    if getattr(base, "pn159_w", None) is not None:
        raise RuntimeError(f"{PREFIJO} VLLM_Q4_VIVO_CABEZA no va con el vocabulario "
                           "recortado del borrador (PN159)")
    hs = int(base.embedding_dim)
    if hs <= 0 or hs % 64 != 0:
        raise RuntimeError(f"{PREFIJO} hidden {hs}: debe ser multiplo de 64")
    p = int(spec.num_speculative_steps)
    filas = int(spec.max_num_reqs) * p
    # las cuentas de aceptacion por version salen de la memoria corta (el estado del
    # borrador vivo ya existe: se arma en el ``__init__`` del runner, antes que esto)
    from vllm.idiotsavant.vivo import control

    v = control.actual()
    dev = _dev_de_base(base)
    capa = CabezaI8(filas, dev, getattr(v, "mem", None), p_pos=p, hs=hs)
    capa.buscar_mem = True
    modelo.lm_head = CabezaBorradorQ4(base, capa)
    spec._q4_cabeza = capa
    if capa.kernels:
        # compila el kernel antes de grabar grafos (ranura 0: ceros)
        x = torch.zeros(1, hs, dtype=torch.int8, device=capa.dev)
        capa.aplicar(x)
        torch.cuda.synchronize(capa.dev)
    modo = "entre SK-42bf y SK-56" if getattr(base, "q4_int8", None) else "antes de lm_head (generica)"
    log.info("%s instalada en la cabeza del borrador (%s): HS=%d, "
             "oculta %d, %d ranuras, captura de %d filas; la cabeza del target sin "
             "cambio", PREFIJO, modo, hs, R, RANURAS, filas)
    return capa
