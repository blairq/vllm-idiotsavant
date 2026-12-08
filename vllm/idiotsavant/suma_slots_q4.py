# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE A8: la suma de los 9 slots y la suma entre placas en un lanzamiento
(VLLM_Q4_SUMA_SLOTS, "D").

Con ``VLLM_Q4_A8=1`` y ``VLLM_Q4_AR_MOE_I8=1`` el MoE termina con ``moe_sum`` (los 9
slots del top-k + el compartido, [T, 9, 2048] -> [T, 2048]) y el decoder suma entre
placas con SK-24bf. Con la llave y menos de 64 filas, SK-24bfs
(kernels/cuda/sk24bfs_ar_slots.cu) hace las dos cosas en un lanzamiento: un
lanzamiento menos por capa MoE. Con 64 filas o mas sigue ``moe_sum`` + SK-24bf/i8
(el camino int8 de ar_q4), igual que sin la llave.

Bits: los mismos que hoy (la suma fp32 de moe_sum en el mismo orden y sin FTZ, y la
suma bf16 de SK-24bf); emulacion tools/idiotsavant/qwen4_looped/sk24bfs_emu.py.

Apagada no se arma nada: ``_q4_suma_slots`` no existe y el decoder sigue con
``q4_ar_moe``. Prendida, una capa MoE del tronco que no va por A8 con la suma afuera
es ERROR de carga, y si el P2P de ar_q4 no se arma en la primera llamada, error (no
hay repliegue a NCCL).
"""

from __future__ import annotations

import ctypes

import torch
from torch import nn

from vllm import envs
from vllm.logger import init_logger

log = init_logger(__name__)

HS, SLOTS = 2048, 9
CLASE_CAPA = "Qwen4ExpDecoderLayer"
_visto: list = []


def _rango() -> int:
    from vllm.distributed import parallel_state as ps

    if not ps.model_parallel_is_initialized():
        return -1
    return ps.get_tensor_model_parallel_rank()


def motivo_no(capa: nn.Module) -> str | None:
    """Por que esta capa no puede sumar sus slots en SK-24bfs (None si puede)."""
    if not getattr(capa, "q4_ar_moe", False):
        return "la suma entre placas del MoE no va por ar_q4 (VLLM_Q4_AR_MOE_I8)"
    if not getattr(capa.mlp, "q4_a8", False):
        return "el MoE no va por A8 (a8_q4.moe_adelante)"
    return None


def al_cargar(modelo: nn.Module) -> int:
    """Desde process_weights_after_loading del Qwen4, despues de A8: marca cada capa
    MoE del tronco (las que tienen ``q4_ar_moe``; el MTP no) para SK-24bfs y le saca
    la suma del decoder (la hace la op del MoE).

    Raises:
        ValueError: sin VLLM_Q4_A8 o sin VLLM_Q4_AR_MOE_I8, sin capas, o con una
            capa MoE del tronco que no puede (con todas las que fallan).
    """
    if not envs.VLLM_Q4_A8 or not envs.VLLM_Q4_AR_MOE_I8:
        raise ValueError(
            "[Q4 SUMA SLOTS] VLLM_Q4_SUMA_SLOTS=1 pide VLLM_Q4_A8=1 y "
            "VLLM_Q4_AR_MOE_I8=1"
        )
    marcadas, fallas = 0, []
    for nombre, m in modelo.named_modules():
        if (CLASE_CAPA not in {c.__name__ for c in type(m).__mro__}
                or not hasattr(m.mlp, "experts")):
            continue
        if "mtp" in nombre:
            continue
        motivo = motivo_no(m)
        if motivo is not None:
            fallas.append(f"{nombre}: {motivo}")
            continue
        m.mlp._q4_suma_slots = True
        m.q4_ar_moe = False
        marcadas += 1
    rango = _rango()
    if fallas:
        log.error(
            "[Q4 SUMA SLOTS] rango %d: SK-24bfs NO SIRVE %d capas MoE: %s",
            rango,
            len(fallas),
            "; ".join(fallas[:8]),
        )
        raise ValueError(
            f"[Q4 SUMA SLOTS] {len(fallas)} capas MoE sin SK-24bfs "
            f"(VLLM_Q4_SUMA_SLOTS=1): {fallas[0]}"
        )
    if not marcadas:
        raise ValueError("[Q4 SUMA SLOTS] VLLM_Q4_SUMA_SLOTS=1 sin capas MoE")
    log.info(
        "[Q4 SUMA SLOTS] rango %d: SK-24bfs en %d capas MoE (menos de %d filas)",
        rango,
        marcadas,
        _filas_i8(),
    )
    return marcadas


def _filas_i8() -> int:
    from vllm.idiotsavant import ar_q4

    return ar_q4._FILAS_I8


# ------------------------------------------------------------------ kernel


def _kernel():
    from vllm.idiotsavant import ar_q4

    e = ar_q4._estado
    k = e.get("kern_slots")
    if k is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = e["kern_slots"] = Kernel(
            "sk24bfs_ar_slots.cu",
            "sk24bfs_ar_slots",
            defs=ar_q4._defs(),
            warps=ar_q4._HILOS // 32,
        )
    return k


def suma_cuda(c3: torch.Tensor) -> torch.Tensor:
    """SK-24bfs: [T, 9, 2048] bf16 -> [T, 2048] bf16 sumado en slots y placas."""
    from vllm.idiotsavant import ar_ll_q4, ar_q4

    if ar_ll_q4.pedido():
        return ar_ll_q4.suma_slots(c3)

    assert c3.dtype == torch.bfloat16 and c3.is_contiguous(), (c3.dtype, c3.stride())
    T = c3.shape[0]
    assert c3.shape == (T, SLOTS, HS), c3.shape
    out = c3.new_empty((T, HS))
    e = ar_q4._estado
    P = ctypes.c_uint64
    _kernel().lanzar(
        (ar_q4._BLOQUES_EXACTO, 1),
        [
            c3,
            out,
            T * HS * 2 // 16,
            P(e["rx_local"]),
            P(e["rx_peer"]),
            e["maxbytes"] // 16,
            P(e["flag_local"]),
            P(e["flag_peer"]),
            P(e["ctl"]),
        ],
    )
    return out


def moe_ar_cuda(x: torch.Tensor, capa: str) -> torch.Tensor:
    """La salida del MoE A8 de ``capa`` ya sumada entre placas."""
    from vllm.idiotsavant import a8_q4, ar_q4

    T = x.shape[0]
    if T >= ar_q4._FILAS_I8:
        return ar_q4._impl(a8_q4.moe_cuda(x, capa))
    if T == 0:
        return x.new_empty((0, HS))
    if not ar_q4.asegurar_inicializado(HS):
        raise RuntimeError(
            "[Q4 SUMA SLOTS] el P2P de ar_q4 no esta armado "
            f"({ar_q4._estado.get('fallo')}): VLLM_Q4_SUMA_SLOTS=1 no tiene repliegue"
        )
    if ar_q4._estado["maxbytes"] < T * HS * 2:
        raise RuntimeError(f"[Q4 SUMA SLOTS] {T} filas no entran en la ranura P2P")
    if not _visto:
        _visto.append(T)
        log.info(
            "[Q4 SUMA SLOTS] rango %d: primera suma de slots y placas por SK-24bfs "
            "(%d filas)",
            ar_q4._estado["rank"],
            T,
        )
    return suma_cuda(a8_q4.moe_cuda(x, capa, sumar=False))


@torch.library.custom_op("idiotsavant::q4_a8_moe_ar", mutates_args=())
def moe_ar(x: torch.Tensor, capa: str) -> torch.Tensor:
    """Salida del MoE A8 de la capa ``capa`` [T, 2048] bf16, sumada entre placas."""
    return moe_ar_cuda(x, capa)


@moe_ar.register_fake
def _moe_ar_fake(x, capa):
    return x.new_empty((x.shape[0], HS))
