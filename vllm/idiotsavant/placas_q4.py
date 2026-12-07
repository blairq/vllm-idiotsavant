# SPDX-License-Identifier: Apache-2.0
"""Qwen4: la suma entre placas de o_proj / out_proj, del lado del Qwen4.

Una sola funcion para quien reemplaza el forward de una RowParallelLinear del Qwen4 y
tiene que sumar como ella (``sig_q4.o_proj``; ``gdn_sk70_q4.out_proj_q8`` de
``wt/micro`` al unirse): ``sumar(lin, y)``, la misma cuenta que el final de
``RowParallelLinear.forward`` (PN120 si esta activo, si no NCCL), y nada si
``lin.reduce_results`` esta en False.

``VLLM_Q4_AR_ATT`` (la suma de la atencion por P2P): al cargar, ``al_cargar`` pone
``reduce_results = False`` en el o_proj / out_proj de cada capa del tronco, arma el P2P
de ar_q4 (si no se arma, ERROR de carga: no hay repliegue a NCCL) y marca el decoder
(``q4_ar_att``); el decoder suma la salida de la atencion con ``suma_att``: el op
``vllm::idiotsavant_q4_ar_att``, que con menos de 64 filas bf16 usa la suma exacta de
SK-24bf (los mismos bits que NCCL con 2 placas) y si no, la de RowParallelLinear.
Apagada no se toca nada: ni las lineales, ni ar_int8 (el codigo que usa el 27B), ni
la lista de ops del decoder (``q4_ar_att`` queda en False y la rama no se traza).
"""

from __future__ import annotations

import torch
from torch import nn

from vllm.logger import init_logger

log = init_logger(__name__)

HS = 2048
CLASE_CAPA = "Qwen4ExpDecoderLayer"
_visto: list = []


def _rango() -> int:
    from vllm.distributed import parallel_state as ps

    if not ps.model_parallel_is_initialized():
        return -1
    return ps.get_tensor_model_parallel_rank()


def sumar(lin: nn.Module, y: torch.Tensor) -> torch.Tensor:
    """El final de ``RowParallelLinear.forward`` sobre la salida parcial ``y``."""
    if not (lin.reduce_results and lin.tp_size > 1):
        return y
    from vllm.model_executor.layers import linear as _lin

    if _lin._g120.activo():
        return _lin._g120.all_reduce_int8(y)
    return _lin.tensor_model_parallel_all_reduce(y)


def _linea(capa: nn.Module) -> nn.Module | None:
    att = getattr(capa, "linear_attn", None) or getattr(capa, "self_attn", None)
    if att is None:
        return None
    return getattr(att, "out_proj", None) or getattr(att, "o_proj", None)


def al_cargar(modelo: nn.Module) -> int:
    """Desde process_weights_after_loading del Qwen4, con VLLM_Q4_AR_ATT=1.

    Raises:
        ValueError: sin 2 placas, sin capas, con una capa sin o_proj / out_proj que
            sume, o si el P2P de ar_q4 no se arma.
    """
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.idiotsavant import ar_q4

    tp = get_tensor_model_parallel_world_size()
    if tp != 2:
        raise ValueError(f"[Q4 AR att] VLLM_Q4_AR_ATT=1 pide TP=2 (TP={tp})")
    capas, fallas = [], []
    for nombre, m in modelo.named_modules():
        if (CLASE_CAPA not in {c.__name__ for c in type(m).__mro__}
                or "mtp" in nombre):
            continue
        lin = _linea(m)
        if lin is None or not getattr(lin, "reduce_results", False):
            fallas.append(f"{nombre}: sin o_proj / out_proj que sume entre placas")
            continue
        capas.append((m, lin))
    rango = _rango()
    if fallas or not capas:
        log.error(
            "[Q4 AR att] rango %d: NO SIRVE: %s",
            rango,
            "; ".join(fallas[:8]) or "sin capas",
        )
        raise ValueError(f"[Q4 AR att] {fallas[0] if fallas else 'sin capas'}")
    if not ar_q4.asegurar_inicializado(HS):
        log.error(
            "[Q4 AR att] rango %d: P2P NO SE ARMA (%s)",
            rango,
            ar_q4._estado.get("fallo"),
        )
        raise ValueError(
            "[Q4 AR att] VLLM_Q4_AR_ATT=1 y el P2P de ar_q4 no se arma: "
            f"{ar_q4._estado.get('fallo')}"
        )
    for capa, lin in capas:
        lin.reduce_results = False
        capa.q4_ar_att = True
    log.info(
        "[Q4 AR att] rango %d: suma de la atencion en el decoder en %d capas "
        "(SK-24bf exacta con menos de %d filas)",
        rango,
        len(capas),
        ar_q4._FILAS_I8,
    )
    return len(capas)


def _impl_att(x: torch.Tensor) -> torch.Tensor:
    """Cuerpo del op: corre en cada forward (dynamo no lo traza)."""
    from vllm.idiotsavant import ar_q4

    plano = x.reshape(-1, x.shape[-1])
    m, h = plano.shape
    if (
        m < ar_q4._FILAS_I8
        and ar_q4.sirve(plano)
        and m * h * 2 <= ar_q4._estado["maxbytes"]
    ):
        if not _visto:
            _visto.append(m)
            log.info(
                "[Q4 AR att] primera suma exacta por P2P (rank %d, %d filas, "
                "ancho %d)",
                ar_q4._estado["rank"],
                m,
                h,
            )
        return ar_q4.all_reduce_exacto(plano).view(x.shape)
    from vllm.model_executor.layers import linear as _lin

    if _lin._g120.activo():
        return _lin._g120._impl(x)
    return _lin.tensor_model_parallel_all_reduce(x)


def _fake_att(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def suma_att(y: torch.Tensor) -> torch.Tensor:
    """La suma entre placas de la salida de la atencion, en el decoder."""
    return torch.ops.vllm.idiotsavant_q4_ar_att(y)


from vllm.utils.torch_utils import direct_register_custom_op  # noqa: E402

direct_register_custom_op(
    op_name="idiotsavant_q4_ar_att",
    op_func=_impl_att,
    mutates_args=[],
    fake_impl=_fake_att,
)
