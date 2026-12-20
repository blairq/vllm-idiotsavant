# SPDX-License-Identifier: Apache-2.0
"""Qwen4 W4A8: la compuerta de la QSA y la entrada int8 de o_proj en un lanzamiento
(VLLM_Q4_QSA_SIG).

Con ``VLLM_Q4_A8=1`` la salida de la QSA hace ``attn * sigmoid(gate)`` (un Triton de
Inductor) y despues o_proj corre SK-42bf (rotacion H2048 e int8 por token) y Marlin
W4A8. Con la llave, SK-61bf (kernels/cuda/sk61bf_sig_had_q8.cu) hace la compuerta y
SK-42bf juntos (un lanzamiento menos por capa QSA, con cualquier cantidad de filas) y
o_proj sigue con el mismo Marlin W4A8 y la misma suma entre placas que
RowParallelLinear.

Apagada no se arma nada: ``Qwen4ExpQSAAttention._q4_sig`` queda en False y el forward
es el de siempre. Prendida, una capa QSA del tronco cuyo o_proj no es W4A8 de
``MarlinA8Q4Kernel`` (o va por SK-60) es ERROR al cargar: no hay repliegue.

Numeros: el int8 y la escala son los de SK-42bf sobre ``bf16(a * sig(gate))`` con la
sigmoide de exp_det/rec_det (operaciones IEEE, bit a bit con
tools/idiotsavant/qwen4/sk61bf_emu.py). Contra el Triton de hoy la entrada de
SK-42bf difiere a lo sumo en 1 ulp de bf16 en los elementos donde la sigmoide cae en
el borde de un redondeo (con gate >= -80; debajo, sig queda en sig(-80) ~ 1,8e-35).
"""

from __future__ import annotations

import torch
from torch import nn

from vllm import envs
from vllm.logger import init_logger

log = init_logger(__name__)

HS = 2048
CLASE_QSA = "Qwen4ExpQSAAttention"


def _rango() -> int:
    from vllm.distributed import parallel_state as ps

    if not ps.model_parallel_is_initialized():
        return -1
    return ps.get_tensor_model_parallel_rank()


def _marlin_a8(lin: nn.Module):
    k = getattr(getattr(lin, "scheme", None), "kernel", None)
    return k if type(k).__name__ == "MarlinA8Q4Kernel" else None


def motivo_no(attn: nn.Module) -> str | None:
    """Por que SK-61bf no puede servir la salida de esta capa QSA (None si puede)."""
    if not getattr(attn, "attn_output_gate", False):
        return "sin compuerta de salida"
    o = attn.o_proj
    if _marlin_a8(o) is None:
        return "o_proj no es W4A8 (MarlinA8Q4Kernel)"
    if not hasattr(o, "_q4a8_signos"):
        return "o_proj sin signos de la rotacion"
    if getattr(o, "_q4_gemv", None) is not None:
        return "o_proj va por SK-60 (VLLM_Q4_GEMV): elegir una de las dos"
    if getattr(o, "bias", None) is not None:
        return "o_proj con sesgo"
    if o.input_size_per_partition != HS:
        return f"o_proj con entrada {o.input_size_per_partition} por placa (no {HS})"
    return None


def al_cargar(modelo: nn.Module) -> int:
    """Desde process_weights_after_loading del Qwen4, despues de VLLM_Q4_GEMV: marca
    cada capa QSA del tronco para SK-61bf.

    Raises:
        ValueError: sin VLLM_Q4_A8, sin ninguna capa QSA o con una que SK-61bf no
            puede servir (con todas las que fallan y su motivo).
    """
    if not envs.VLLM_Q4_A8:
        raise ValueError("[Q4 SIG] VLLM_Q4_QSA_SIG=1 pide VLLM_Q4_A8=1")
    marcadas, fallas, mtp = 0, [], 0
    for nombre, m in modelo.named_modules():
        # Por la jerarquia, no por la clase exacta: con VLLM_Q4_KV_INT8 la capa es
        # Qwen4QSAKVInt8, subclase de Qwen4ExpQSAAttention (corrida del 07-12).
        if CLASE_QSA not in {c.__name__ for c in type(m).__mro__}:
            continue
        if "mtp" in nombre:
            mtp += 1
            continue
        motivo = motivo_no(m)
        if motivo is not None:
            fallas.append(f"{nombre}: {motivo}")
            continue
        m._q4_sig = True
        marcadas += 1
    rango = _rango()
    if fallas:
        log.error(
            "[Q4 SIG] rango %d: SK-61bf NO SIRVE %d capas QSA: %s",
            rango,
            len(fallas),
            "; ".join(fallas[:8]),
        )
        raise ValueError(
            f"[Q4 SIG] {len(fallas)} capas QSA que SK-61bf no puede "
            f"servir (VLLM_Q4_QSA_SIG=1): {fallas[0]}"
        )
    if not marcadas:
        raise ValueError("[Q4 SIG] VLLM_Q4_QSA_SIG=1 sin capas QSA en el tronco")
    fusionadas = sum(
        1 for _, m in modelo.named_modules()
        if getattr(m, "_q4_sig", False) and hasattr(m, "_run_qsa_sig")
    )
    if fusionadas:
        from vllm.idiotsavant import qsa_kv_int8_q4

        qsa_kv_int8_q4._kernel("lector_sig").cargar()
        qsa_kv_int8_q4._kernel("prefill_sig").cargar()
    log.info(
        "[Q4 SIG] rango %d: SK-61bf en %d capas QSA (o_proj; %d fusionadas SK-46+SK-61bf); MTP sin tocar: %d",
        rango,
        marcadas,
        fusionadas,
        mtp,
    )
    return marcadas


# ------------------------------------------------------------------ kernel

_primera: set = set()


def sig_q8_cuda(
    a: torch.Tensor, gate: torch.Tensor, signos: torch.Tensor, gscale: torch.Tensor
):
    """SK-61bf: (int8 [T, 2048], escala [T, 1] ya por gscale) de H(s bf16(a sig(g)))."""
    from vllm.idiotsavant import a8_q4

    a, gate = a8_q4._fila_lista(a), a8_q4._fila_lista(gate)
    assert a.dtype == gate.dtype == torch.bfloat16, (a.dtype, gate.dtype)
    assert a.shape == gate.shape and a.shape[1] == HS, (a.shape, gate.shape)
    T = a.shape[0]
    q = torch.empty((T, HS), dtype=torch.int8, device=a.device)
    esc = torch.empty((T, 1), dtype=torch.float32, device=a.device)
    if T:
        if not _primera:
            log.info(
                "[Q4 SIG] rango %d: primera compuerta + int8 por SK-61bf (%d filas)",
                _rango(),
                T,
            )
        _primera.add(T)
        sg_b = a8_q4.empaquetar_signos_bits(signos)
        a8_q4._kernel("sk61bf_sig_had_q8.cu", "sk61bf_sig_had_q8", 8, defs=("-DSIGNOS_BITS=1",)).lanzar(
            (T, 1), [a, gate, sg_b, q, esc, gscale, a.stride(0), gate.stride(0)]
        )
    return q, esc


@torch.library.custom_op("idiotsavant::q4_sig_q8", mutates_args=())
def sig_q8(
    a: torch.Tensor, gate: torch.Tensor, signos: torch.Tensor, gscale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """SK-61bf: compuerta sigmoide, rotacion H2048 e int8 de la entrada de o_proj."""
    return sig_q8_cuda(a, gate, signos, gscale)


@sig_q8.register_fake
def _sig_q8_fake(a, gate, signos, gscale):
    T = a.shape[0]
    return (
        a.new_empty((T, HS), dtype=torch.int8),
        a.new_empty((T, 1), dtype=torch.float32),
    )


def o_proj_q8(lin: nn.Module, q: torch.Tensor, esc: torch.Tensor) -> torch.Tensor:
    """``lin`` sobre (q, esc) ya fusionados por sk46_qsa_partes_sig: mismo Marlin W4A8
    y misma suma entre placas (``placas_q4.sumar``)."""
    from vllm.idiotsavant import a8_q4, placas_q4

    out = a8_q4.gemm_int8(lin.scheme.kernel, lin, q, esc)
    return placas_q4.sumar(lin, out)


def o_proj(lin: nn.Module, a: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``lin(a * sigmoid(gate))`` de RowParallelLinear con la entrada de SK-61bf: el
    mismo Marlin W4A8 y la misma suma entre placas (``placas_q4.sumar``)."""
    q, esc = torch.ops.idiotsavant.q4_sig_q8(
        a, gate, lin._q4a8_signos, lin.input_global_scale
    )
    return o_proj_q8(lin, q, esc)
