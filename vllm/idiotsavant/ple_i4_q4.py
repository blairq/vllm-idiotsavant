# SPDX-License-Identifier: Apache-2.0
"""La busqueda de la tabla PLE en int4g32 por SK-90 (``VLLM_Q4_PLE_I4``, apagada).

SK-90 (``kernels/cuda/sk90_ple_i4.cu``) es la copia de SK-51 que lee filas de 72 B
(DECISIONES fila 32) y entrega int8 [T, 16, 128] mas S' [T, 16] (bits fp16, una escala
por cabeza y token). ``sk90_cuda`` es el lanzamiento con sus comprobaciones.

Todavia no esta conectado al modelo: la tabla int4g32 la escribe el conversor y la carga
la receta (otro trabajo), y la proyeccion que lee int8 con escala por cabeza es la
variante de SK-56 de ``--ple-proy-int8``. Con la llave prendida, ``exigir`` da error al
armar la capa (no sigue callado por FP8) hasta que la capa traiga la tabla int4g32.

La suma entre placas: cada fila tiene un solo dueno y el otro rango deja int8 0 y S' 0,
asi que un all-reduce int8 de los bytes (salida y S' vistos como bytes de un mismo
buffer) es exacto. ``salida_y_escala`` arma ese buffer.
"""

from __future__ import annotations

import ctypes

import torch

NH, FILA_I4, FILA_SALIDA = 16, 72, 128
INT4G32M = 0
CODIGOS = {"int4g32m": INT4G32M}
_k: dict = {}


def formatos(por_cabeza: list[str]) -> int:
    """Los 2 bits por cabeza del lanzamiento; error con un formato sin kernel."""
    if len(por_cabeza) != NH:
        raise ValueError(f"SK-90: {len(por_cabeza)} cabezas, son {NH}")
    out = 0
    for h, f in enumerate(por_cabeza):
        if f not in CODIGOS:
            raise NotImplementedError(
                f"SK-90: la cabeza {h} en {f!r}; hay {list(CODIGOS)}")
        out |= CODIGOS[f] << (2 * h)
    return out


def exigir(emb) -> None:
    """Con VLLM_Q4_PLE_I4=1: la capa tiene que traer la tabla int4g32 (72 B)."""
    w = emb.ngram_embedding.weight
    if getattr(emb, "ple_formatos", None) is None or w.shape[-1] != FILA_I4:
        raise NotImplementedError(
            "VLLM_Q4_PLE_I4=1: la tabla PLE no es int4g32 de 72 B por fila (la escribe "
            "el conversor y la carga la receta; falta la conexion con la proyeccion "
            f"int8 por cabeza). Hay {tuple(w.shape)} {w.dtype}")


def salida_y_escala(T: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(buffer int8 para el all-reduce, salida [T, 16, 128] int8, S' [T, 16] int16)."""
    buf = torch.empty(T * NH * (FILA_SALIDA + 2), dtype=torch.int8, device=device)
    salida = buf[: T * NH * FILA_SALIDA].view(T, NH, FILA_SALIDA)
    esc = buf[T * NH * FILA_SALIDA:].view(torch.int16).view(T, NH)
    return buf, salida, esc


def _kernel(defs: tuple[str, ...]):
    clave = (torch.cuda.current_device(), defs)
    if clave not in _k:
        assert not torch.cuda.is_current_stream_capturing(), \
            "ple_i4_q4: SK-90 se compila dentro de una captura de grafo"
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk90_ple_i4.cu", "sk90_ple_i4", defs=list(defs), warps=4)
        k.cargar()
        _k[clave] = k
    return _k[clave]


def sk90_cuda(input_ids, qsl, ctx, tabla, salida, esc, consts, inicio: int, fin: int,
              fmt: int = 0, padre: torch.Tensor | None = None) -> None:
    """Llena ``salida`` [T, 16, 128] int8 y ``esc`` [T, 16] (bits fp16 de S')."""
    from vllm.idiotsavant.ple_q4 import defines

    x = input_ids.reshape(-1)
    T, R = x.shape[0], qsl.shape[0] - 1
    assert x.dtype in (torch.int32, torch.int64) and x.is_contiguous()
    assert qsl.dtype == torch.int32 and qsl.is_contiguous() and R >= 1
    assert ctx.dtype in (torch.int32, torch.int64) and ctx.is_contiguous()
    assert ctx.dim() == 2 and ctx.shape[1] == 2 and ctx.shape[0] >= R
    assert tabla.element_size() == 1 and tabla.shape[1] == FILA_I4
    assert tabla.stride() == (FILA_I4, 1) and tabla.data_ptr() % 8 == 0
    assert tabla.shape[0] >= fin - inicio and 0 <= inicio <= fin < 2**31
    assert salida.shape == (T, NH, FILA_SALIDA) and salida.element_size() == 1
    assert salida.is_contiguous() and salida.data_ptr() % 16 == 0
    assert esc.shape == (T, NH) and esc.element_size() == 2 and esc.is_contiguous()
    if padre is not None:
        assert padre.dtype == torch.int32 and padre.shape == (T,)
    if T == 0:
        return
    mult, primos, desp, eos = consts
    d = defines(mult, primos, desp, eos, x.dtype == torch.int64,
                ctx.dtype == torch.int64, False)
    d = tuple(s for s in d if not s.startswith("-DESCRIBIR_IDS"))
    _kernel(d).lanzar(
        (T, 1),
        [x, qsl, ctx, padre if padre is not None else ctypes.c_uint64(0), tabla,
         ctypes.c_uint32(fmt), salida, esc, R, inicio, fin])
