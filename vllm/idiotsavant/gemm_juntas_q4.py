# SPDX-License-Identifier: Apache-2.0
"""PLAN 4.3 del Qwen4: los GEMM chicos dentro del Marlin del vecino grande.

En el decode de un token los Marlin chicos son pura latencia de lanzamiento: por capa,
in_proj_ba del GDN (32 columnas por rango, 64 con el relleno de Marlin) tarda 13,6 us
y index_qk_proj del indexador QSA (640 columnas) 9 us, mientras que el vecino con la
MISMA entrada (in_proj_qkvz, 6144 columnas; qkv_proj, 4608) lee megabytes en el mismo
tiempo. Con ``VLLM_Q4_GEMM_JUNTAS=1`` cada par queda en un solo Marlin:

    GDN   in_proj_qkvz | in_proj_ba (b, a, relleno)    6144 + 64 (+ 64 ceros) = 6272
    QSA   qkv_proj     | index_qk_proj                 4608 + 640             = 5248

La union se hace una vez, al terminar la carga (``process_weights_after_loading`` del
modelo, despues del repack de Marlin de cada lineal): es un torch.cat de los tensores
ya en formato Marlin a lo largo de las columnas. Vale porque el repack escribe los
pesos por mosaicos (k de 16, n de 64) con los n contiguos dentro de cada fila de k, y
las escalas se permutan de a 64 columnas dentro de cada grupo: con anchos multiplos de
64 la concatenacion de los formatos Marlin es el formato Marlin de la concatenacion
(tests/idiotsavant/test_gemm_juntas_q4.py lo comprueba contra los dos GEMM
separados). Son ~0,04 ms de GPU por capa: no hace falta cache en disco.

Con 1 y 2 filas (el decode) la salida es bit a bit la de los dos GEMM separados. Con
mas filas Marlin reparte distinto el trabajo para el ancho nuevo y algunos elementos
cambian en un ulp de bf16 (orden de la suma en fp32; cifras en el test).

En grafo CUDA con 1 fila (RTX 3090, test_tiempos_una_fila): GDN 12,5 + 14,5 = 27,4 us
separados contra 12,8 juntos; QSA 10,4 + 9,2 = 20,2 contra 11,1. El ancho se redondea
a multiplo de 128 con columnas de peso y escala cero (GDN: 6208 -> 6272): con 6208
el GEMM juntado tardaba 13,2 us. La lineal chica queda cargada como estaba (65 KB y
640 KB por capa) y no se llama. El GDN lee la salida juntada en su propia subclase,
vllm/models/qwen4_exp/nvidia/gdn_juntas.py: el archivo del GDN que usa la 27B no se
toca.

Solo para lineales Marlin WNA16 simetricas, sin act-order, sin bias y sin relleno de
K ni de N en la grande; si algo no da, la capa sigue por el camino de siempre y queda
en el registro.
"""

from __future__ import annotations

import dataclasses

import torch
from torch import nn

from vllm.logger import init_logger

log = init_logger(__name__)

ALINEAR = 128


def _marlin(lin: nn.Module):
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
        MarlinLinearKernel,
    )

    kernel = getattr(getattr(lin, "scheme", None), "kernel", None)
    # Con VLLM_Q4_A8 es MarlinA8Q4Kernel (a8_q4.py): la misma GEMM con otra entrada.
    if type(kernel) is MarlinLinearKernel or (
        isinstance(kernel, MarlinLinearKernel)
        and type(kernel).__name__ == "MarlinA8Q4Kernel"
    ):
        return kernel
    return None


def _motivo(grande: nn.Module, chica: nn.Module) -> str | None:
    """Por que no se pueden juntar (None si se puede)."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_repacked_nk,
    )

    kg, kc = _marlin(grande), _marlin(chica)
    if kg is None or kc is None:
        return "alguna no es MarlinLinearKernel"
    cg, cc = kg.config, kc.config
    if not hasattr(kg, "workspace") or not hasattr(kc, "workspace"):
        return "alguna no paso por process_weights_after_loading"
    for campo in ("weight_type", "act_type", "group_size", "out_type"):
        if getattr(cg, campo) != getattr(cc, campo):
            return f"{campo} distinto"
    if cg.zero_points or cc.zero_points or cg.has_g_idx or cc.has_g_idx:
        return "puntos cero o act-order"
    if cg.partition_weight_shape[0] != cc.partition_weight_shape[0]:
        return "K distinto"
    if kg.is_k_full != kc.is_k_full:
        return "is_k_full distinto"
    for lin in (grande, chica):
        if getattr(lin, "bias", None) is not None:
            return "tiene bias"
    # Marlin W4A8 (VLLM_Q4_A8): la escala global va en la del int8 de la entrada,
    # que es una para las dos; a8_q4.unificar_escalas las deja iguales.
    gg, gc = (getattr(lin, "input_global_scale", None) for lin in (grande, chica))
    if (gg is None) != (gc is None) or (gg is not None and not torch.equal(gg, gc)):
        return "input_global_scale distinto"
    if type(kg) is not type(kc):
        return "kernels de clase distinta"
    bits = cg.weight_type.size_bits
    ng, kpg = marlin_repacked_nk(getattr(grande, kg.w_q_name), bits)
    nc, kpc = marlin_repacked_nk(getattr(chica, kc.w_q_name), bits)
    if (ng, kpg) != (cg.partition_weight_shape[1], cg.partition_weight_shape[0]):
        return f"la grande tiene relleno de Marlin ({ng}, {kpg})"
    if kpc != kpg or nc % 64:
        return f"la chica no encaja ({nc}, {kpc})"
    return None


def pegar_columnas(wq: list[torch.Tensor], a8: bool) -> torch.Tensor:
    """torch.cat por columnas de pesos Marlin ya empaquetados.

    Con entrada int8 (``is_a_8bit``) el tile de Marlin es de 32 filas de K y ocupa dos
    filas empaquetadas: la fila 2i lleva la primera mitad de los tiles de N del bloque
    i y la 2i+1 la segunda. Se pega por bloque de 32 (vista de la mitad de filas).
    """
    if not a8:
        return torch.cat(wq, dim=1)
    filas = wq[0].shape[0]
    return torch.cat([w.reshape(filas // 2, -1) for w in wq], dim=1).reshape(filas, -1)


def juntar(grande: nn.Module, chica: nn.Module) -> tuple[int, int] | None:
    """Pega las columnas Marlin de ``chica`` a la derecha de las de ``grande``.

    Despues de esto ``grande(x)`` devuelve ``[salida de grande | salida de chica |
    ceros]``. Devuelve (columnas de grande, columnas logicas de chica), o None si no
    se pudo (y no toca nada).
    """
    motivo = _motivo(grande, chica)
    if motivo is not None:
        log.warning("[PLAN 4.3] GEMM juntas: no se juntan (%s)", motivo)
        return None
    kg, kc = _marlin(grande), _marlin(chica)
    wq_g, ws_g = getattr(grande, kg.w_q_name), getattr(grande, kg.w_s_name)
    wq_c, ws_c = getattr(chica, kc.w_q_name), getattr(chica, kc.w_s_name)
    n0 = kg.config.partition_weight_shape[1]
    n_chica = kc.config.partition_weight_shape[1]
    n_marlin_chica = ws_c.shape[1]
    total = n0 + n_marlin_chica
    extra = -total % ALINEAR
    por_col = wq_c.shape[1] // n_marlin_chica
    wq = [wq_g.data, wq_c.data]
    ws = [ws_g.data, ws_c.data]
    if extra:
        wq.append(wq_c.data.new_zeros(wq_c.shape[0], extra * por_col))
        ws.append(ws_c.data.new_zeros(ws_c.shape[0], extra))
    wq_g.data = pegar_columnas(wq, type(kg).__name__ == "MarlinA8Q4Kernel")
    ws_g.data = torch.cat(ws, dim=1)
    k = kg.config.partition_weight_shape[0]
    kg.config = dataclasses.replace(
        kg.config, partition_weight_shape=(k, total + extra)
    )
    return n0, n_chica


def juntar_modelo(modelo: nn.Module) -> None:
    """Desde el process_weights_after_loading del Qwen4: GDN y QSA de cada capa."""
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.models.qwen4_exp.nvidia.gdn_juntas import Qwen4GDNJuntas
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    gdn = qsa = 0
    for m in modelo.modules():
        if getattr(m, "_q4_juntas", None) is not None:
            raise RuntimeError(f"[PLAN 4.3] {type(m).__name__} ya estaba juntada")
        if isinstance(m, QwenGatedDeltaNetAttention):
            # Solo la subclase del Qwen4 sabe leer la salida juntada.
            if (
                not isinstance(m, Qwen4GDNJuntas)
                or m.in_proj_ba is None
                or m.gqa_interleaved_layout
                or m.disable_tp_for_ba_proj
            ):
                log.warning("[PLAN 4.3] GEMM juntas: no se juntan (GDN %s)", m.prefix)
                continue
            r = juntar(m.in_proj_qkvz, m.in_proj_ba)
            if r is not None:
                m._q4_juntas = r
                gdn += 1
        elif isinstance(m, Qwen4ExpQSAAttention):
            r = juntar(m.qkv_proj, m.indexer.index_qk_proj)
            if r is not None:
                m._q4_juntas = r
                m.indexer.qk_proyectado = True
                qsa += 1
    log.info(
        "[PLAN 4.3] GEMM juntas (VLLM_Q4_GEMM_JUNTAS=1): GDN %d capas, QSA %d capas",
        gdn,
        qsa,
    )
