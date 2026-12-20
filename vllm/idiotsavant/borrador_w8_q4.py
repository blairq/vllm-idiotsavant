# SPDX-License-Identifier: Apache-2.0
"""Borrador DFlash2 del Qwen4: lineales grandes en Marlin W8A16 y suma propia.

Solo con el Qwen4 como objetivo (el 27B sigue por ``borrador_marlin.py``). Lo
llama ``DFlash2Speculator.load_model`` despues de cargar el borrador, antes de la
compilacion y de los grafos. Prendido por defecto con el Qwen4; se apaga con
``VLLM_Q4_BORRADOR_W8=0``.

* ``fc``, ``gate_up_proj`` y ``down_proj`` del borrador (bf16 en el checkpoint) con
  N*K >= 4M, N multiplo de 64 y K multiplo de 128: RTN simetrico int8 por canal.
  La escala se redondea a bf16 ANTES de calcular q (Marlin la lee en bf16): el
  error por elemento es a lo sumo escala/2 con la escala que se usa.
* ``o_proj`` y ``down_proj`` (RowParallelLinear, TP=2, sin bias): con menos de 64
  filas la suma entre placas bf16 exacta de ``ar_q4`` (SK-24bf); desde 64, NCCL.
  Solo si la suma propia del MoE esta pedida (``VLLM_Q4_AR_MOE_I8``: el P2P se
  arma con ella).

Cambia los valores del borrador (W8): la aceptacion se mide contra la corrida con
``--sin-borrador-w8`` (COMO_PROBAR).
"""
from __future__ import annotations

from vllm.logger import init_logger
import os

import torch
import torch.nn.functional as F

from vllm.idiotsavant.es_qwen4 import es_qwen4

log = init_logger(__name__)

VARIABLE = "VLLM_Q4_BORRADOR_W8"
MIN_ELEMS_W8 = 2_000_000
FILAS_P2P = 64


def pedido() -> bool:
    """Con el Qwen4, prendido salvo ``VLLM_Q4_BORRADOR_W8=0``."""
    val = os.environ.get(VARIABLE)
    return val is None or val.strip().lower() not in ("0", "false", "no", "off")


def cuantizar_w8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Peso [N, K] -> (q int8 [N, K] en [-127, 127], escala bf16 [N, 1]).

    La escala se redondea a bf16 antes de dividir: ``q * escala`` (la cuenta de
    Marlin con la escala en bf16) queda a lo sumo escala/2 de cada peso."""
    wf = w.detach().float()
    escala = (wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0)
    escala = escala.to(torch.bfloat16)
    ef = escala.float()
    # Redondeada a bf16 (error relativo <= 2^-9), max|w|/ef <= 127 * (1 + 2^-8):
    # el recorte a 127 deja ese peso a menos de ef/2.
    q = (wf / ef).round().clamp_(-127, 127).to(torch.int8)
    return q, escala


def _suma_impl(x: torch.Tensor) -> torch.Tensor:
    from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
    from vllm.idiotsavant import ar_q4

    plano = x.reshape(-1, x.shape[-1])
    m, h = plano.shape
    if (m < FILAS_P2P and ar_q4.asegurar_inicializado(h) and ar_q4.sirve(plano)
            and m * h * 2 <= ar_q4._estado["maxbytes"]):
        return ar_q4.all_reduce_exacto(plano).view(x.shape)
    return tensor_model_parallel_all_reduce(x)


def _suma_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


try:
    from vllm.utils.torch_utils import direct_register_custom_op as _reg

    _reg(op_name="idiotsavant_q4_borrador_ar", op_func=_suma_impl,
         mutates_args=[], fake_impl=_suma_fake)
except Exception as e:  # sin el op no se pide la suma propia (ver preparar)
    log.warning("[Q4 BORRADOR W8] no se registro la suma propia: %s", e)


_k_conv: dict = {}


def _kernel_conv(dtype: torch.dtype):
    clave = (torch.cuda.current_device(), dtype)
    k = _k_conv.get(clave)
    if k is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        entrada = ("sk105_dflash_conv_bf16" if dtype == torch.bfloat16
                   else "sk105_dflash_conv_fp16")
        k = _k_conv[clave] = Kernel("sk105_dflash_conv.cu", entrada, warps=8)
        k.cargar()
    return k


def _conv_impl(h: torch.Tensor, delta: torch.Tensor, base: torch.Tensor,
               block_size: int, group_size: int, taps: int) -> torch.Tensor:
    T, H = h.shape
    out = torch.empty_like(h)
    if T == 0:
        return out
    hc = h if h.is_contiguous() else h.contiguous()
    bc = base if base.is_contiguous() else base.contiguous()
    dc = delta if delta.stride(2) == 1 else delta.contiguous()
    gy = (H // 8 + 255) // 256
    _kernel_conv(hc.dtype).lanzar(
        (T, gy),
        [hc, dc, bc, out, T, H, block_size, group_size, taps,
         dc.stride(0), dc.stride(1)],
    )
    return out


def _conv_fake(h: torch.Tensor, delta: torch.Tensor, base: torch.Tensor,
               block_size: int, group_size: int, taps: int) -> torch.Tensor:
    return torch.empty_like(h)


try:
    from vllm.utils.torch_utils import direct_register_custom_op as _reg_conv

    _reg_conv(op_name="idiotsavant_dflash_conv", op_func=_conv_impl,
              mutates_args=[], fake_impl=_conv_fake)
except Exception as e:
    log.warning("[Q4 BORRADOR W8] no se registro sk105_dflash_conv: %s", e)


class _MetodoBorrador:
    """``quant_method`` de una lineal del borrador: Marlin W8A16 o bf16, y la suma
    entre placas propia si la lineal la dejo de hacer (``reduce_results=False``)."""

    def __init__(self, marlin, suma: bool):
        self._marlin = marlin
        self._suma = suma

    def apply(self, layer: torch.nn.Module, x: torch.Tensor,
              bias: torch.Tensor | None = None) -> torch.Tensor:
        if self._marlin is not None:
            forma = x.shape[:-1]
            y = self._marlin(x.reshape(-1, x.shape[-1])).reshape(*forma, -1)
            if bias is not None:
                y = y + bias
        else:
            y = F.linear(x, layer.weight, bias)
        if self._suma:
            y = torch.ops.vllm.idiotsavant_q4_borrador_ar(y)
        return y


def _preparar_lineal(lin: torch.nn.Module, permitir_suma: bool) -> tuple[bool, bool]:
    from vllm.idiotsavant.borrador_marlin import _Marlin

    w = getattr(lin, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2 or not w.is_cuda:
        return False, False
    if w.dtype != torch.bfloat16:
        return False, False
    n, k = int(w.shape[0]), int(w.shape[1])
    marlin = None
    if n * k >= MIN_ELEMS_W8 and n % 64 == 0 and k % 128 == 0:
        q, escala = cuantizar_w8(w.data)
        marlin = _Marlin(q, escala, bits=8, grupo=-1)
    suma = (permitir_suma and getattr(lin, "reduce_results", False)
            and getattr(lin, "tp_size", 1) == 2
            and getattr(lin, "bias", None) is None and n % 64 == 0
            and hasattr(torch.ops.vllm, "idiotsavant_q4_borrador_ar"))
    if marlin is None and not suma:
        return False, False
    if suma:
        lin.reduce_results = False
    lin.quant_method = _MetodoBorrador(marlin, suma)
    if marlin is not None:
        lin.weight.data = w.data.new_empty(0)
    return marlin is not None, suma


def preparar(speculator) -> None:
    """Desde ``DFlash2Speculator.load_model``. Con ``VLLM_Q4_VIVO_CABEZA`` instala
    la capa int8 de la cabeza del borrador (``vivo/cabeza_i8.py``) tanto en Qwen4
    como en 27B; el paso W8A16 Marlin solo aplica a Qwen4."""
    from vllm.idiotsavant.vivo import opciones as _vivo_op

    if _vivo_op.cabeza():  # [Q4 vivo] capa int8 de la cabeza del borrador
        from vllm.idiotsavant.vivo import cabeza_i8

        cabeza_i8.instalar(speculator)
    vllm_config = getattr(speculator, "vllm_config", None)
    if not es_qwen4(getattr(vllm_config, "model_config", None)):
        return
    dev = torch.cuda.current_device() if torch.cuda.is_available() else -1
    if not pedido():
        log.info("[Q4 BORRADOR W8] dispositivo %s: apagado (%s=0)", dev, VARIABLE)
        return
    from vllm.idiotsavant import ar_q4

    modelo = getattr(getattr(speculator, "model", None), "model", None)
    if modelo is None:
        raise RuntimeError("[Q4 BORRADOR W8] el borrador no tiene .model")
    permitir_suma = ar_q4.pedido()
    candidatas = [modelo.fc] if hasattr(modelo, "fc") else []
    for capa in getattr(modelo, "layers", []):
        sa = getattr(capa, "self_attn", None)
        if sa is not None:
            for nombre in ("qkv_proj", "o_proj"):
                if hasattr(sa, nombre):
                    candidatas.append(getattr(sa, nombre))
        mlp = getattr(capa, "mlp", None)
        for nombre in ("gate_up_proj", "down_proj"):
            if mlp is not None and hasattr(mlp, nombre):
                candidatas.append(getattr(mlp, nombre))
    n_w8 = n_suma = 0
    for lin in candidatas:
        w8, suma = _preparar_lineal(lin, permitir_suma)
        n_w8 += int(w8)
        n_suma += int(suma)
    # K/V de contexto fusionado ([L*2*kv, HS], bf16): pasarlo tambien a Marlin W8A16
    fkv = getattr(modelo, "_fused_kv_weight", None)
    if (isinstance(fkv, torch.Tensor) and fkv.dim() == 2 and fkv.is_cuda
            and fkv.dtype == torch.bfloat16
            and getattr(modelo, "_g157_kv", None) is None
            and getattr(modelo, "_fused_kv_bias", None) is None):
        n, k = int(fkv.shape[0]), int(fkv.shape[1])
        if n * k >= MIN_ELEMS_W8 and n % 64 == 0 and k % 128 == 0:
            from vllm.idiotsavant.borrador_marlin import _Marlin

            q, escala = cuantizar_w8(fkv.data)
            modelo._g157_kv = _Marlin(q, escala, bits=8, grupo=-1)
            modelo._fused_kv_weight = fkv[:0]
            n_w8 += 1
    log.info("[Q4 BORRADOR W8] dispositivo %s: %d lineales en Marlin W8A16, "
             "%d sumas propias (menos de %d filas; suma del MoE %s)", dev, n_w8,
             n_suma, FILAS_P2P, "pedida" if permitir_suma else "no pedida")
