# SPDX-License-Identifier: Apache-2.0
"""La conv corta de la PLE de Qwen4 por sk59_ple_conv (VLLM_Q4_PLE_CONV_SK).

``conv`` la llama ``qwen4_exp_ple_short_conv`` (ple_layer.py) en lugar de
``layer._short_conv`` y escribe la salida directo en ``output`` (que ``forward`` ya pone
en cero): un lanzamiento en vez de los ~15 de torch en decode (index_select, cat,
conv1d, silu, where, index_copy_) y de los del camino especulativo.

Que lotes: los de decode puro (una fila por pedido, sin especulacion) y los de
verificacion pura (``spec_query_len`` <= 8 filas por pedido). Los lotes con prefill
siguen por torch: esa es la forma del kernel (cabecera de sk59), no un repliegue, y se
anota al cargar. Con la llave prendida, lo que el kernel no puede hacer es error:

- ``num_speculative_tokens + 1 > 8`` (al primer forward, que es el de perfilado al
  arrancar: error al cargar);
- un lote que mezcla decode sin especulacion y verificacion;
- metadatos con otro dtype que int32.

El arbol (``padre`` por fila y ``ventana`` del camino aceptado) va, con VLLM_Q4_ARBOL
(desactivada por defecto), por SK-98, la copia de SK-59: ``_arbol``.
"""

from __future__ import annotations

import ctypes

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

FMAX = 8
VEN = 9
_kernel = None
_anotadas: set[str] = set()


def _k():
    global _kernel
    if _kernel is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        _kernel = Kernel("sk59_ple_conv.cu", "sk59_ple_conv", warps=4)
    return _kernel


_kernel98 = None


def _arbol(spec: bool, R: int, dev: torch.device):
    """(kernel, ventana, padre) de la verificacion: SK-98 (copia de SK-59) solo con
    VLLM_Q4_ARBOL; con los padres y la ventana si el armado del paso los lleno, si no
    NULL (la cadena). Sin la opcion o en decode, SK-59 con NULL."""
    global _kernel98
    from vllm.idiotsavant import arbol_q4

    a = arbol_q4.placa(dev) if spec else None
    if a is None:
        return _k(), ctypes.c_uint64(0), ctypes.c_uint64(0)
    if _kernel98 is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        _kernel98 = Kernel("sk98_ple_conv.cu", "sk98_ple_conv", warps=4)
    if not a.lleno:
        return _kernel98, ctypes.c_uint64(0), ctypes.c_uint64(0)
    return _kernel98, a.ventana[:R], a.padre_fila


def comprobar(layer) -> None:
    """Lo que sk59 pide de la capa; error si no."""
    if layer.conv_kernel_size != 4 or layer.short_conv_dilation != 3:
        raise NotImplementedError(
            "VLLM_Q4_PLE_CONV_SK=1: sk59 es para 4 tomas con dilatacion 3; hay "
            f"{layer.conv_kernel_size} y {layer.short_conv_dilation}")
    if layer.num_spec_tokens + 1 > FMAX:
        raise NotImplementedError(
            f"VLLM_Q4_PLE_CONV_SK=1: sk59 verifica hasta {FMAX} filas por pedido; "
            f"con {layer.num_spec_tokens} borradores son {layer.num_spec_tokens + 1}")
    if layer.prefix not in _anotadas:
        _anotadas.add(layer.prefix)
        logger.info("[Q4 PLE conv] %s: sk59 en decode y verificacion (hasta %d filas "
                    "por pedido, %d borradores); prefill por torch", layer.prefix, FMAX,
                    layer.num_spec_tokens)


def _i32(t: torch.Tensor | None, nombre: str):
    if t is None:
        return ctypes.c_uint64(0)
    if t.dtype != torch.int32:
        raise NotImplementedError(
            f"VLLM_Q4_PLE_CONV_SK=1: {nombre} {t.dtype}, no int32")
    return t


def conv(layer, inputs: torch.Tensor, output: torch.Tensor) -> bool:
    """sk59 sobre el lote si es de decode o de verificacion; False si es de prefill
    (o de perfilado: sin metadatos), y entonces sigue upstream."""
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    comprobar(layer)
    md = get_forward_context().attn_metadata
    if not isinstance(md, dict) or md.get(layer.prefix) is None:
        return False
    md = md[layer.prefix]
    if md.num_prefills > 0:
        return False
    spec = md.spec_sequence_masks is not None
    if spec and md.num_decodes > 0:
        return False
    if inputs.dtype != torch.bfloat16 or not inputs.is_contiguous():
        raise NotImplementedError("VLLM_Q4_PLE_CONV_SK=1: entrada bf16 contigua")
    estado = layer.kv_cache[0]
    if not is_conv_state_dim_first():
        estado = estado.transpose(-1, -2)
    cap = layer.conv_state_len + layer.num_spec_tokens
    if estado.size(-1) < cap:
        raise RuntimeError(f"PLE: estado de {estado.size(-1)} columnas, hacen {cap}")
    estado = estado[..., -cap:]
    if estado.dtype != torch.bfloat16:
        raise NotImplementedError("VLLM_Q4_PLE_CONV_SK=1: estado bf16")
    w = layer.conv1d.weight.squeeze(1)
    if w.dtype != torch.bfloat16 or not w.is_contiguous():
        w = w.to(torch.bfloat16).contiguous()
    D = inputs.size(-1)
    if (output.dtype != torch.bfloat16 or output.stride(-1) != 1
            or output.shape != inputs.shape or w.shape != (D, 4)
            or estado.size(1) != D):
        raise NotImplementedError(
            f"VLLM_Q4_PLE_CONV_SK=1: salida {output.dtype} {tuple(output.shape)}, "
            f"pesos {tuple(w.shape)} y estado {tuple(estado.shape)} para D = {D}")
    if spec:
        R = md.num_spec_decodes
        sidx = md.spec_state_indices_tensor[:R]
        qsl, nacc = md.spec_query_start_loc, md.num_accepted_tokens
        inicial, maxl = None, md.spec_query_len
        if maxl > FMAX:
            raise NotImplementedError(f"VLLM_Q4_PLE_CONV_SK=1: {maxl} filas > {FMAX}")
    else:
        R = md.num_decode_tokens
        sidx = md.state_indices_tensor[:R]
        qsl = nacc = None
        maxl = 1
        inicial = md.has_initial_states_d
        if inicial is not None:
            inicial = inicial[:R].view(torch.uint8)
    if R == 0:
        return True
    k, ventana, padre = _arbol(spec, R, inputs.device)
    k.lanzar(
        (-(-D // 128), R),
        [inputs, ctypes.c_int64(inputs.stride(0)), output,
         ctypes.c_int64(output.stride(0)), estado, ctypes.c_int64(estado.stride(0)),
         ctypes.c_int64(estado.stride(1)), ctypes.c_int64(estado.stride(2)), w,
         _i32(qsl, "query_start_loc"), _i32(sidx, "indices de estado"),
         sidx.stride(0), _i32(nacc, "num_accepted_tokens"), ventana, padre,
         inicial if inicial is not None else ctypes.c_uint64(0),
         R, D, maxl])
    return True
