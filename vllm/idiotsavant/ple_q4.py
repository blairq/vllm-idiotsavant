# SPDX-License-Identifier: Apache-2.0
"""La búsqueda de la tabla PLE del Qwen4 por SK-51 (``VLLM_Q4_PLE_SK=1``).

En el fork, la capa PLE (``layers.1.ple``) busca 16 filas por token en una tabla de
160 M x 128 F8_E4M3 con: ``qwen4_exp_compute_ple_ngram_ids`` (53 kernels elementales de
torch: 70 µs por paso de decode, 125 por trozo de 2048), la máscara del rango, el
``F.embedding`` y el ``masked_fill`` (ANALISIS §15.12). SK-51 hace todo eso en un kernel
entero (``kernels/cuda/sk51_ple_ids.cu``): ids de 2 y 3-gramas con el corte por EOS,
fila propia o ceros, y los 128 bytes de la fila. El all-reduce int8 entre placas queda
igual, así que la salida es la misma, bit a bit, que la del fork.

Va por la misma op que corta el grafo en el fork,
``vllm::qwen4_exp_compute_ple_ngram_ids`` (``compilation.py``, ``_attention_ops``): con
la llave, su ``output`` es la salida [T, 16, 128] int8 en vez de los ids [T, 16]. La
lista de ops que cortan el grafo no cambia (tampoco para el 27B) y los cortes quedan
donde estaban: la cantidad de peticiones (``qsl``) cambia sin que cambie la cantidad de
tokens, y los grafos por partes se eligen solo por tokens. En los grafos completos
(decode) queda capturada, como la del fork.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger

log = init_logger(__name__)

NH, BYTES_FILA = 16, 128
_k: dict = {}


def constantes(emb) -> tuple[list[int], list[int], list[int], int]:
    """(multiplicadores, primos, desplazamientos, eos) de la capa, de sus buffers."""
    return (
        [int(x) for x in emb.layer_multipliers.tolist()],
        [int(x) for x in emb.ngram_heads_vocab_sizes.tolist()],
        [int(x) for x in emb.ngram_heads_offsets.tolist()],
        int(emb.eos_token_id),
    )


def defines(
    mult, primos, desp, eos, ids64: bool, ctx64: bool, escribir_ids: bool = True
) -> list[str]:
    d = [f"-DIDS64={int(ids64)}", f"-DCTX64={int(ctx64)}", f"-DEOS={eos}LL"]
    d += [f"-DESCRIBIR_IDS={int(escribir_ids)}"]
    d += [f"-DM{i}={m}ULL" for i, m in enumerate(mult)]
    d += [f"-DP{i}={p}ULL" for i, p in enumerate(primos)]
    d += [f"-DO{i}={o}ULL" for i, o in enumerate(desp)]
    return d


def _kernel(defs: list[str]):
    clave = (torch.cuda.current_device(), tuple(defs))
    if clave not in _k:
        assert (
            not torch.cuda.is_current_stream_capturing()
        ), "ple_q4: SK-51 se compila dentro de una captura de grafo"
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk51_ple_ids.cu", "sk51_ple_ids", defs=defs, warps=4)
        k.cargar()
        _k[clave] = k
    return _k[clave]


def sk51_cuda(
    input_ids: torch.Tensor,
    qsl: torch.Tensor,
    ctx: torch.Tensor,
    tabla: torch.Tensor,
    ids: torch.Tensor | None,
    salida: torch.Tensor,
    consts: tuple[list[int], list[int], list[int], int],
    inicio: int,
    fin: int,
) -> None:
    """Llena ``salida`` [T, 16, 128] int8 (bytes F8 o ceros) y, si se da, ``ids``
    [T, 16] int64."""
    x = input_ids.reshape(-1)
    T, R = x.shape[0], qsl.shape[0] - 1
    assert x.dtype in (torch.int32, torch.int64) and x.is_contiguous()
    assert qsl.dtype == torch.int32 and qsl.is_contiguous() and R >= 1
    assert ctx.dtype in (torch.int32, torch.int64) and ctx.is_contiguous()
    assert ctx.dim() == 2 and ctx.shape[1] == 2 and ctx.shape[0] >= R
    assert tabla.element_size() == 1 and tabla.shape[1] == BYTES_FILA
    assert tabla.stride() == (BYTES_FILA, 1) and tabla.data_ptr() % 16 == 0
    assert tabla.shape[0] >= fin - inicio
    if ids is not None:
        assert ids.shape == (T, NH) and ids.dtype == torch.int64 and ids.is_contiguous()
    assert salida.shape == (T, NH, BYTES_FILA) and salida.element_size() == 1
    assert salida.is_contiguous() and salida.data_ptr() % 16 == 0
    assert 0 <= inicio <= fin < 2**31
    if T == 0:
        return
    mult, primos, desp, eos = consts
    d = defines(
        mult,
        primos,
        desp,
        eos,
        x.dtype == torch.int64,
        ctx.dtype == torch.int64,
        ids is not None,
    )
    k = _kernel(d)
    k.lanzar(
        (T, 1),
        [x, qsl, ctx, tabla, salida if ids is None else ids, salida, R, inicio, fin],
    )


def acepta(emb) -> str | None:
    """None si la capa va por SK-51; si no, por qué no."""
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLEFp8EmbeddingMethod

    e = emb.ngram_embedding
    if emb.ngram_size != 3 or emb.heads_per_ngram != 8 or emb.head_dim != BYTES_FILA:
        return (
            f"ngram_size={emb.ngram_size}, heads_per_ngram={emb.heads_per_ngram}, "
            f"head_dim={emb.head_dim} (SK-51 es para 3, 8 y 128)"
        )
    if not isinstance(e.quant_method, Qwen4ExpPLEFp8EmbeddingMethod):
        return f"la tabla no es FP8 con escala global ({type(e.quant_method).__name__})"
    si = e.shard_indices
    if si.added_vocab_end_index != si.added_vocab_start_index:
        return "la tabla tiene vocabulario agregado"
    if si.org_vocab_end_index >= 2**31:
        return f"el rango termina en {si.org_vocab_end_index} (>= 2^31)"
    return None


def sk51_capa(emb, input_ids, query_start_loc, ngram_context, salida) -> None:
    """Cuerpo de ``qwen4_exp_compute_ple_ngram_ids`` con la llave (fuera del grafo
    compilado, o capturado en el grafo completo)."""
    if emb.sk51_consts is None:
        assert (
            not torch.cuda.is_current_stream_capturing()
        ), "ple_q4: las constantes de SK-51 se leen dentro de una captura de grafo"
        emb.sk51_consts = constantes(emb)
    si = emb.ngram_embedding.shard_indices
    sk51_cuda(
        input_ids,
        query_start_loc,
        ngram_context,
        emb.ngram_embedding.weight.view(torch.uint8),
        None,
        salida,
        emb.sk51_consts,
        si.org_vocab_start_index,
        si.org_vocab_end_index,
    )


def buscar(emb, input_ids, query_start_loc, ngram_context) -> torch.Tensor:
    """Reemplaza ``Qwen4ExpNGramEmbedding.forward``: [T, 16*128] F8, ya sumado entre
    placas."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    x = input_ids.reshape(-1)
    salida = x.new_empty((x.shape[0], NH, BYTES_FILA), dtype=torch.int8)
    torch.ops.vllm.qwen4_exp_compute_ple_ngram_ids(
        x, query_start_loc, ngram_context, salida, emb.layer_name
    )
    if emb.ngram_embedding.tp_size > 1:
        # Cada fila tiene un solo dueño: la suma int8 de los bytes es exacta, como en
        # el fork.
        salida = tensor_model_parallel_all_reduce(salida)
    return salida.view(torch.float8_e4m3fn).flatten(-2)
