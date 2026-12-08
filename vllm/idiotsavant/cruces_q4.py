# SPDX-License-Identifier: Apache-2.0
"""Qwen4: los dos cruces entre placas de la entrada del modelo por P2P propio.

Con TP=2 la entrada del Qwen4 cruza dos veces de una placa a la otra, y las dos iban por
la funcion generica de vLLM (``tensor_model_parallel_all_reduce``: NCCL dentro de un
grafo capturado):

* el embedding (``VocabParallelEmbedding.forward`` termina en
  ``ar_int8.all_reduce_exacto``, que solo va por P2P con fp16: ``ar_p2p.sirve``; el
  Qwen4 es bf16);
* la tabla de n-gramas (``ple_i4_q4.buscar``: all-reduce int8 de los bytes de la salida
  de SK-90 y su escala).

En los dos cada fila tiene un solo dueno y la otra placa pone ceros.

``VLLM_Q4_EMB_P2P``: con menos de 64 filas la suma del embedding es
``ar_q4.all_reduce_exacto`` (SK-24bf, o SK-24ll con ``VLLM_Q4_AR_LL`` hasta 4 filas), la
misma suma bf16 de un redondeo que hace NCCL (x + 0, y -0 + 0 = +0 en los dos). Ningun
kernel nuevo. Con 64 o mas, el camino de hoy.

``VLLM_Q4_PLE_P2P``: con menos de 64 filas la suma de bytes es SK-96
(``kernels/cuda/sk96_suma_u8.cu``), la suma byte a byte con vuelta del all-reduce int8,
en un viaje con el protocolo y el estado de SK-24ll (``ar_ll_q4``). Con 64 o mas, el
camino de hoy.

Las dos decisiones por cantidad de filas van en un custom op (corre en cada forward;
dynamo no lo traza). Si el P2P no se pudo armar es error: sin repliegue.
"""

from __future__ import annotations

import ctypes

import torch

from vllm.logger import init_logger

log = init_logger(__name__)

# Tope del camino por P2P: las ranuras de ar_q4 exacto y de ar_ll_q4.
FILAS = 63
FILA_PLE = 16 * (128 + 2)   # bytes por fila del buffer de ple_i4_q4.salida_y_escala
_visto: dict = {"emb": False, "ple": False, "kern": None}


def pedido_emb() -> bool:
    import vllm.envs as envs

    return bool(envs.VLLM_Q4_EMB_P2P)


def pedido_ple() -> bool:
    import vllm.envs as envs

    return bool(envs.VLLM_Q4_PLE_P2P)


def motivo_emb(emb) -> str | None:
    """None si el embedding puede sumar por P2P; si no, por que no."""
    if emb.tp_size != 2:
        return f"TP={emb.tp_size} (solo TP=2)"
    if not emb.use_fused_embedding:
        return "el embedding no va por el kernel fundido (tabla cuantizada o sin CUDA)"
    if emb.weight.dtype != torch.bfloat16:
        return f"la tabla es {emb.weight.dtype}, no bf16"
    if emb.embedding_dim % 64:
        return f"ancho {emb.embedding_dim}, no multiplo de 64"
    return None


def exigir_emb(emb) -> bool:
    """Con VLLM_Q4_EMB_P2P=1, al armar el modelo: True, o ValueError con el motivo.
    Con una sola placa no hay cruce: False."""
    if emb.tp_size == 1:
        return False
    motivo = motivo_emb(emb)
    if motivo is not None:
        raise ValueError(f"VLLM_Q4_EMB_P2P=1 y el embedding no puede: {motivo}")
    return True


def exigir_ple(emb) -> bool:
    """Con VLLM_Q4_PLE_P2P=1, al armar la capa PLE: True, o ValueError con el motivo.
    Con una sola placa no hay cruce: False."""
    tp = emb.ngram_embedding.tp_size
    if tp == 1:
        return False
    if not emb.sk90:
        raise ValueError("VLLM_Q4_PLE_P2P=1 pide la tabla por SK-90 "
                         "(VLLM_Q4_PLE_INT4=1)")
    if tp != 2:
        raise ValueError(f"VLLM_Q4_PLE_P2P=1 con TP={tp} (solo TP=2)")
    return True


def embedding(emb, input_: torch.Tensor) -> torch.Tensor:
    """``VocabParallelEmbedding.forward`` con TP=2 y el kernel fundido, y la suma
    entre placas por ``idiotsavant_q4_emb_p2p``."""
    from vllm import _custom_ops as ops

    si = emb.shard_indices
    parte = ops.vocab_parallel_embedding(
        input_ if input_.ndim == 1 else input_.reshape(-1),
        emb.weight,
        si.org_vocab_start_index,
        si.org_vocab_end_index,
        si.num_org_vocab_padding,
        si.added_vocab_start_index,
        si.added_vocab_end_index,
    )
    if input_.ndim != 1:
        parte = parte.view(*input_.shape, emb.embedding_dim)
    return torch.ops.vllm.idiotsavant_q4_emb_p2p(parte)


def _impl_emb(x: torch.Tensor) -> torch.Tensor:
    """Cuerpo del custom op del embedding: corre en cada forward."""
    from vllm.idiotsavant import ar_int8, ar_ll_q4, ar_q4

    plano = x.reshape(-1, x.shape[-1])
    m, h = plano.shape
    if not ar_q4.asegurar_inicializado(h):
        raise RuntimeError(
            "[Q4 EMB P2P] el P2P de ar_q4 no esta armado (la primera llamada fue "
            f"dentro de un grafo, o fallo: {ar_q4._estado['fallo']})")
    if ar_ll_q4.pedido():
        ar_ll_q4.asegurar_inicializado()
    if not 0 < m <= FILAS:
        return ar_int8._impl_exacto(x)
    if not ar_q4.sirve(plano) or m * h * 2 > ar_q4._estado["maxbytes"]:
        raise RuntimeError(f"[Q4 EMB P2P] {tuple(x.shape)} {x.dtype} no entra en "
                           "SK-24bf")
    if not _visto["emb"]:
        _visto["emb"] = True
        log.info("[Q4 EMB P2P] rango %d: primera suma del embedding por P2P (%d "
                 "filas)", ar_q4._estado["rank"], m)
    return ar_q4.all_reduce_exacto(plano).view(x.shape)


def suma_bytes(buf: torch.Tensor) -> torch.Tensor:
    """SK-96: ``buf`` (bytes, multiplo de 16, alineado) sumado byte a byte con la otra
    placa. Estado y grilla de ar_ll_q4."""
    from vllm.idiotsavant import ar_ll_q4, ar_q4

    n = buf.numel()
    assert buf.element_size() == 1 and buf.is_contiguous(), (buf.dtype, buf.stride())
    assert n > 0 and n % 16 == 0 and buf.data_ptr() % 16 == 0, n
    assert n // 16 <= ar_ll_q4._maxn16(), n
    ar_ll_q4.asegurar_inicializado()
    k = _visto["kern"]
    if k is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = _visto["kern"] = Kernel("sk96_suma_u8.cu", "sk96_suma_u8",
                                    defs=ar_q4._defs(), warps=ar_q4._HILOS // 32)
    out = torch.empty_like(buf)
    e = ar_ll_q4._estado
    P = ctypes.c_uint64
    k.lanzar((ar_ll_q4.BLOQUES, 1),
             [buf, out, n // 16, P(e["ll_local"]), P(e["ll_peer"]),
              ar_ll_q4._maxn16(), P(e["ctl"])])
    return out


def _impl_ple(buf: torch.Tensor) -> torch.Tensor:
    """Cuerpo del custom op de la tabla de n-gramas: corre en cada forward."""
    from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
    from vllm.idiotsavant import ar_ll_q4

    ar_ll_q4.asegurar_inicializado()
    filas, resto = divmod(buf.numel(), FILA_PLE)
    assert resto == 0, buf.shape
    if not 0 < filas <= FILAS:
        return tensor_model_parallel_all_reduce(buf)
    if not _visto["ple"]:
        _visto["ple"] = True
        log.info("[Q4 PLE P2P] rango %d: primera suma de la tabla por SK-96 (%d "
                 "filas)", ar_ll_q4._estado["rank"], filas)
    return suma_bytes(buf)


def _fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


try:
    from vllm.utils.torch_utils import direct_register_custom_op as _reg

    _reg(op_name="idiotsavant_q4_emb_p2p", op_func=_impl_emb, mutates_args=[],
         fake_impl=_fake)
    _reg(op_name="idiotsavant_q4_ple_p2p", op_func=_impl_ple, mutates_args=[],
         fake_impl=_fake)
except Exception as _e:  # pragma: no cover
    log.error("[Q4 cruces] no se pudo registrar el custom op: %s", _e)
