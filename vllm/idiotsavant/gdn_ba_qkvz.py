# SPDX-License-Identifier: Apache-2.0
"""PN155 — in_proj_b / in_proj_a (compuertas del GDN) dentro del Marlin de in_proj_qkvz.

Hasta el 25-09 las compuertas de idiotSavant iban en fp16: cada capa GDN corria un cutlass fp16 + split-K (~7 us) para
48 salidas. Desde el 28-09 van en W4 como el resto, pero Marlin no puede con ellas solas: con TP=2 son 24 filas
por rango (Marlin pide N >= 64). Por eso se suman a in_proj_qkvz como un quinto trozo:

    por rango: [q | k | v | z | b (24) + relleno (40) | a (24) + relleno (40)]  = 8192 + 128 = 65 x 128

(dos trozos de 64 por rango, los shards 4 y 5 del MergedColumnParallelLinear: vLLM solo acepta ids de
trozo enteros) y el forward separa b y a de la salida. El relleno son pesos cero (nibble 8) con escala 0:
Marlin W4A8 guarda las escalas en int16 relativas a la maxima del tensor, y un relleno con escala 1 (las
reales son ~0,002-0,016) las dejaba con 8-66 niveles en vez de hasta 4096.

Solo con checkpoints que traen in_proj_a/b cuantizadas y lo declaran en su rotacion (ver
opciones.rotacion). El mapeo de pesos lo fija el __init__ del modelo; si el checkpoint no coincide,
falla al cargar con un mensaje claro.
"""
from __future__ import annotations

import logging

import torch

log = logging.getLogger("idiotsavant.pn155")
TROZO = 64                       # filas por rango de cada trozo (b y a), con su relleno
RELLENO_POR_RANGO = 2 * TROZO
ESCALA_RELLENO = 0.0             # no debe superar a las reales (ver arriba); con 1.0, el comportamiento viejo
_CERO_PACK = -2004318072         # int32 0x88888888: ocho nibbles "8" = ocho pesos cero en uint4b8


def activo() -> bool:
    from vllm.idiotsavant import opciones

    return opciones.actual().gdn_gates_in_qkvz


def mapeo_ba() -> dict:
    """``orig_to_new_stacked`` de in_proj_b / in_proj_a: los trozos 4 y 5 de in_proj_qkvz."""
    return {".in_proj_b": (".in_proj_qkvz", 4), ".in_proj_a": (".in_proj_qkvz", 5)}


def tamanos_qkvz(key_dim: int, value_dim: int, tp: int) -> list:
    base = [key_dim, key_dim, value_dim, value_dim]
    return base + [TROZO * tp, TROZO * tp] if activo() else base


def preparar(gdn) -> None:
    """Desde el __init__ del GDN, despues de crear in_proj_qkvz: engancha el cargador de los trozos b/a
    y escribe el relleno (los parametros de compressed-tensors nacen con torch.empty)."""
    if not activo():
        return
    lin = gdn.in_proj_qkvz
    nv = gdn.num_v_heads // gdn.tp_size
    base = (gdn.key_dim * 2 + gdn.value_dim * 2) // gdn.tp_size
    gdn._g155 = (base, nv)
    rango = gdn.tp_rank
    for nombre, p in lin.named_parameters():
        if nombre == "weight_packed":
            p.data[base:base + RELLENO_POR_RANGO].fill_(_CERO_PACK)
        elif nombre == "weight_scale":
            p.data[base:base + RELLENO_POR_RANGO].fill_(ESCALA_RELLENO)
        elif nombre == "weight":
            raise RuntimeError("[PN155] in_proj_qkvz no esta cuantizada: este parche es para el idiotSavant actualizado el 28-09")
        cargar0 = p.weight_loader

        def cargar(param, w, sid=None, _c0=cargar0, _n=nombre):
            if sid not in (4, 5):
                return _c0(param, w, sid) if sid is not None else _c0(param, w)
            if _n == "weight_shape":
                return                                   # la forma la fija el trozo principal
            if w.shape[0] != nv * gdn.tp_size:
                raise RuntimeError(f"[PN155] {_n} de in_proj_{'b' if sid == 4 else 'a'}: {tuple(w.shape)}, se esperaban "
                                   f"{nv * gdn.tp_size} filas")
            ini = base + (0 if sid == 4 else TROZO)
            param.data[ini:ini + nv].copy_(w[rango * nv:(rango + 1) * nv])
        p.weight_loader = cargar
    if not getattr(preparar, "_avisado", False):
        preparar._avisado = True
        log.warning("[PN155] in_proj_b/a dentro de in_proj_qkvz: %d + %d filas por rango (b y a de %d)",
                    base, RELLENO_POR_RANGO, nv)


def separar(gdn, mixed: torch.Tensor):
    """Salida de in_proj_qkvz -> (qkvz, ba) con ba = [b | a] como la daria in_proj_ba."""
    base, nv = gdn._g155
    return mixed[..., :base], torch.cat([mixed[..., base:base + nv], mixed[..., base + TROZO:base + TROZO + nv]], -1)
