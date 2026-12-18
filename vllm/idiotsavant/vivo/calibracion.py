# SPDX-License-Identifier: Apache-2.0
"""Calibracion del empujon de la memoria corta: cuanta masa pone el borrador en las
palabras de la lista contra la frecuencia real con que lo emitido esta en la lista.

Opcion de la orden ``memoria`` (``POST /vivo/memoria``): ``calibrar`` 1 (0, por
defecto, desactivada; global, sin ``tramo`` si va sola). Desactivada: ``propuesto`` y
``verificado`` no hacen nada mas (una comparacion en el host): los mismos bits y
ninguna operacion de mas en la placa. Prenderla o apagarla (y ``neutro``, que la
apaga) pone las cuentas en cero.

Activada, en los dos rangos y fuera de los grafos:

* despues de cada propuesta (``propuesta``), por pedido y posicion j del borrador,
  sobre el VOCABULARIO COMPLETO de la cabeza del borrador: se rehacen los logits de
  la cabeza desde el estado final copiado (``h5``, con la capa dinamica y la
  rotacion, como la cabeza servida; un GEMM del lm_head por paso), con escala y tope
  suave y divididos por tau_j * T (T la temperatura del pedido); ``m_sin`` es la
  masa del softmax en las palabras de la lista (las listas que empujan a ese pedido:
  la compartida, o la del tramo y, con cruce > 0, las otras) SIN el empujon y
  ``m_con_vocab`` la misma masa CON el empujon (el mismo ``empujar`` de la cabeza,
  sobre una copia de los logits). Cada rango suma su parte; un all-gather de cuatro
  numeros por fila. Quedan por ranura hasta el rechazo del paso siguiente;
* en el rechazo (``contar``, desde ``Vivo.verificado`` antes de ``anotar``), por cada
  token EMITIDO en una posicion j < P de un paso con propuesta (los aceptados y la
  correccion del rechazo; no la bonificacion despues de P, ni los especiales):
  ``m_con`` = la masa de la lista en la distribucion con la que el borrador SORTEO
  (``draft_logits`` / T sobre sus 16 candidatos: tau, min_p, penalizaciones y pares
  incluidos) y ``f`` = 1 si el emitido estaba en la lista (la de antes de anotarlo).

Base de ``m_sin``: el vocabulario completo, no los 16 candidatos sin empujon (eso
pediria una segunda eleccion de candidatos y un segundo recorrido dentro del grafo);
no ve los pares del selector, las penalizaciones ni los filtros. Su error se ve en la
misma corrida: ``m_con_vocab`` (misma base, con empujon) contra ``m_con`` (la real).

Cuentas por grupo, tramo de la propuesta y posicion (``CAMPOS``): n, sumas de
``m_sin``, ``m_sin``^2, ``m_con_vocab``, ``m_con``, ``m_con``^2, ``f``, ``c`` (escala /
(tau_j T): cuanto mueve el logit de la lista un beta de 1, sin tope suave) y ``beta``
(el beta aplicado en esa fila). Y por grupo, tramo y cubeta de ``m_sin`` (10 de 0 a
1): n, ``m_sin``, ``m_con_vocab``, ``m_con``, ``f``.
"""

from __future__ import annotations

import numpy as np
import torch

from vllm.idiotsavant.vivo import opciones

NT = len(opciones.TRAMOS)
NG = len(opciones.GRUPOS)
CAMPOS = ("n", "m_sin", "m_sin2", "m_con_vocab", "m_con", "m_con2", "f", "c", "beta")
CAMPOS_CUBETA = ("n", "m_sin", "m_con_vocab", "m_con", "f")
CUBETAS = 10


def leer(o: dict) -> dict:
    if o.get("calibrar") is None:
        return {}
    x = o["calibrar"]
    if isinstance(x, bool):
        x = int(x)
    if not isinstance(x, int) or x not in (0, 1):
        raise ValueError(f"calibrar {x!r}: va 0 (desactivada) o 1")
    return {"calibrar": x}


class Calibracion:
    def __init__(self, filas: int, posiciones: int, device: torch.device) -> None:
        dev = device
        self.P = posiciones
        self.descarte = filas - 1
        self.host = np.zeros(1, np.int64)
        self.on = 0
        self.msin_req = torch.full((filas, posiciones), float("nan"),
                                   dtype=torch.float32, device=dev)
        self.mvoc_req = torch.full_like(self.msin_req, float("nan"))
        self.c_req = torch.zeros_like(self.msin_req)
        self.cuentas = torch.zeros(NG, NT, posiciones, len(CAMPOS),
                                   dtype=torch.float64, device=dev)
        self.cubetas = torch.zeros(NG, NT, CUBETAS, len(CAMPOS_CUBETA),
                                   dtype=torch.float64, device=dev)
        # la temperatura del muestreador (referencia; la pone ``propuesta``)
        self._temp: torch.Tensor | None = None

    @property
    def activa(self) -> bool:
        return self.on > 0

    def poner(self, nuevos: dict) -> None:
        if "calibrar" in nuevos:
            self.host[0] = nuevos["calibrar"]

    def neutro(self) -> None:
        self.host[:] = 0

    def foto(self) -> dict:
        return {"calibrar": int(self.host[0])}

    def subir(self) -> None:
        on = int(self.host[0])
        if on == self.on:
            return
        self.on = on
        self.cuentas.zero_()
        self.cubetas.zero_()
        self.msin_req.fill_(float("nan"))
        self.mvoc_req.fill_(float("nan"))

    # --- despues de la propuesta (los dos rangos, fuera del grafo) ------------------
    @torch.inference_mode()
    def propuesta(self, mem, spec, h: torch.Tensor, n: int,
                  tau_req: torch.Tensor, temperatura: torch.Tensor) -> None:
        """``h`` [n * P, H]: el estado final de la propuesta ya con la capa dinamica
        (lo que entra a la cabeza, sin rotar); ``tau_req`` [ranuras, P];
        ``temperatura`` [ranuras] del muestreador."""
        from vllm.distributed import tensor_model_parallel_all_gather as juntar
        from vllm.idiotsavant import rot_borrador

        self._temp = temperatura
        P = self.P
        m = n * P
        if m == 0:
            return
        lm = spec.model
        proc, lm_head = lm.candidate_logits_processor, lm.lm_head
        rs = spec.sample_idx_mapping[:m].to(torch.int64)
        real = rs >= 0
        fila = torch.where(real, rs, self.descarte)
        j = mem._j[:m]
        hr = rot_borrador.rotar(lm.model, h)
        sin = proc._apply_head(lm_head, hr, None)
        si = lm_head.shard_indices
        if si.num_org_vocab_padding > 0:
            sin[..., -si.num_org_vocab_padding:] = -float("inf")
        ini, fin = si.org_vocab_start_index, si.org_vocab_end_index
        con = sin.clone()
        # el mismo empujon que la cabeza (mismo kernel y mismos ``req_state``)
        mem.empujar(con, spec.sample_idx_mapping[:m], ini, fin)
        # palabras de las listas que empujan a cada fila, en esta parte
        _, _, ids, _ = mem.pesos(rs)
        fac = mem._factor_bloques(fila).repeat_interleave(mem.N, dim=1)
        loc = ids - ini
        ok = (ids >= 0) & (fac > 0) & (loc >= 0) & (loc < fin - ini) & real[:, None]
        v = sin.shape[1]
        en = torch.zeros(m, v + 1, dtype=torch.bool, device=sin.device)
        en.scatter_(1, torch.where(ok, loc, v), True)
        en = en[:, :v]
        # la ranura de descarte no esta en el muestreador: su fila no vale
        t = temperatura[fila.clamp(max=temperatura.shape[0] - 1)].float()
        t = torch.where(real, t, 0.0)
        c = proc.scale / (tau_req[fila, j].float() * t.clamp(min=1e-6))

        def escala(x):
            x = x.float()
            if proc.scale != 1.0:
                x = x * proc.scale
            if proc.soft_cap is not None:
                x = torch.tanh(x / proc.soft_cap) * proc.soft_cap
            return x * (c / proc.scale)[:, None]

        xs, xc = escala(sin), escala(con)
        mx = torch.maximum(xs.amax(1), xc.amax(1))
        es, ec = torch.exp(xs - mx[:, None]), torch.exp(xc - mx[:, None])
        parte = torch.stack([mx, es.sum(1), (es * en).sum(1), (ec * en).sum(1)], 1)
        if lm_head.tp_size > 1:
            todo = juntar(parte, dim=-1).view(m, lm_head.tp_size, 4)
        else:
            todo = parte.view(m, 1, 4)
        g = todo[..., 0].amax(1, keepdim=True)
        s = todo[..., 1:] * torch.exp(todo[..., :1] - g[..., None])
        s = s.sum(1).double()
        s_all, s_ls, s_lc = s[:, 0], s[:, 1], s[:, 2]
        msin = (s_ls / s_all).float()
        mvoc = (s_lc / (s_all - s_ls + s_lc)).float()
        vale = real & (t > 0)
        nan = torch.full_like(msin, float("nan"))
        self.msin_req.index_put_((fila, j), torch.where(vale, msin, nan))
        self.mvoc_req.index_put_((fila, j), torch.where(vale, mvoc, nan))
        self.c_req.index_put_((fila, j), torch.where(vale, c, 0.0))

    # --- en el rechazo (los dos rangos; antes de ``anotar``) -------------------------
    def contar(self, mem, spec, idx: torch.Tensor, smp: torch.Tensor,
               ns: torch.Tensor, grupo_req: torch.Tensor,
               tramo_req: torch.Tensor) -> None:
        dl = getattr(spec, "draft_logits", None)
        cache = getattr(spec, "_cached_candidate_ids", None)
        if dl is None or cache is None or self._temp is None:
            return
        n = idx.shape[0]
        P = self.P
        seguro = torch.where(idx >= 0, idx, self.descarte).to(torch.int64)
        e = seguro.clamp(max=cache.shape[0] - 1)
        prop = (idx >= 0) & (mem.cand_req[seguro, 0, 0] >= 0)
        cols = min(smp.shape[1], P)
        tok = torch.full((n, P), -1, dtype=torch.int64, device=idx.device)
        tok[:, :cols] = smp[:n, :cols].to(torch.int64)
        jj = torch.arange(P, device=idx.device)
        emit = (prop[:, None] & (jj[None, :] < ns[:n].to(torch.int64)[:, None])
                & (tok >= 0) & (tok < opciones.ESPECIALES))
        # palabras de las listas que empujaron cada propuesta
        ids = mem.ids3[seguro].reshape(n, -1).to(torch.int64)
        fac = mem._factor_bloques(seguro).repeat_interleave(mem.N, dim=1)
        lista = torch.where((ids >= 0) & (fac > 0), ids, -2)        # [n, L]
        f = (tok[:, :, None] == lista[:, None, :]).any(-1)          # [n, P]
        # m_con: la distribucion con la que se sorteo (16 candidatos, / T)
        cand = cache[e].to(torch.int64)                             # [n, P, 16]
        x = dl[e[:, None, None], jj[None, :, None],
               cand.clamp(0, dl.shape[2] - 1)].float()
        tt = self._temp[seguro.clamp(max=self._temp.shape[0] - 1)].float()
        t = tt.clamp(min=1e-6)
        q = torch.softmax(x / t[:, None, None], dim=-1)
        q = torch.nan_to_num(q, nan=0.0)
        en16 = (cand[..., None] == lista[:, None, None, :]).any(-1)
        mcon = (q * en16).sum(-1)                                   # [n, P]
        msin = self.msin_req[seguro]
        mvoc = self.mvoc_req[seguro]
        vale = emit & torch.isfinite(msin) & torch.isfinite(mvoc) & (
            tt > 0)[:, None]
        beta = mem.beta_req[seguro]
        c = self.c_req[seguro]
        w = vale.double()
        msin0 = torch.where(vale, msin, 0.0).double()
        mvoc0 = torch.where(vale, mvoc, 0.0).double()
        mcon0 = mcon.double() * w
        val = torch.stack([w, msin0, msin0 * msin0, mvoc0, mcon0, mcon0 * mcon0,
                           f.double() * w, c.double() * w, beta.double() * w], -1)
        g = grupo_req[seguro].to(torch.int64).clamp(0, NG - 1)
        tr = tramo_req[seguro].to(torch.int64).clamp(0, NT - 1)
        celda = (g * NT + tr)[:, None] * P + jj[None, :]            # [n, P]
        self.cuentas.view(-1, len(CAMPOS)).index_add_(
            0, celda.reshape(-1), val.reshape(-1, len(CAMPOS)))
        cub = (msin0 * CUBETAS).long().clamp(0, CUBETAS - 1)
        celda_c = (g * NT + tr)[:, None] * CUBETAS + cub
        vc = torch.stack([w, msin0, mvoc0, mcon0, f.double() * w], -1)
        self.cubetas.view(-1, len(CAMPOS_CUBETA)).index_add_(
            0, celda_c.reshape(-1), vc.reshape(-1, len(CAMPOS_CUBETA)))

    def resumen(self) -> dict:
        c = self.cuentas.cpu().numpy()
        b = self.cubetas.cpu().numpy()
        out = {"calibrar": self.on, "activa": self.activa, "campos": list(CAMPOS),
               "campos_cubeta": list(CAMPOS_CUBETA), "cubetas": CUBETAS}
        for gi, gn in enumerate(opciones.GRUPOS):
            for ti, tn in enumerate(opciones.TRAMOS):
                out[f"{gn}/{tn}"] = {
                    "por_posicion": [[float(x) for x in fila] for fila in c[gi, ti]],
                    "cubetas": [[float(x) for x in fila] for fila in b[gi, ti]]}
        return out
