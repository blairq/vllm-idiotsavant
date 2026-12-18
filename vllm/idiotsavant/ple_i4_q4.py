# SPDX-License-Identifier: Apache-2.0
"""La busqueda de la tabla PLE int4g32m por SK-90 (``VLLM_Q4_PLE_INT4``, apagada;
DECISIONES filas 32 y 37).

SK-90 (``kernels/cuda/sk90_ple_i4.cu``) es la copia de SK-51 que lee filas de 72 B
(DECISIONES fila 32) y entrega int8 [T, 16, 128] mas S' [T, 16] (bits fp16, una escala
por cabeza y token). ``sk90_cuda`` es el lanzamiento con sus comprobaciones.

Con ``VLLM_Q4_PLE_INT4=1`` la tabla la carga ``ple_int4g32m.py`` y la busqueda es SK-90
(con o sin ``VLLM_Q4_PLE_SK``): ``exigir`` al armar la capa, ``buscar`` en el forward,
que devuelve int8 x S' en fp32 (lo mismo que la busqueda de referencia en torch,
``Qwen4ExpPLEInt4g32mMethod.embedding``). Si SK-90 no sirve a la capa es error al
armarla, sin repliegue (fila 25). La referencia en torch queda solo como oraculo de
las pruebas: ``ORACULO = True`` (lo pone la prueba de CPU) la deja en lugar de SK-90.
La proyeccion sigue leyendo bf16; la que lee int8 con escala por cabeza (variante de
SK-56, ``--ple-proy-int8``) es otro paso.

La suma entre placas: cada fila tiene un solo dueno y el otro rango deja int8 0 y S' 0,
asi que un all-reduce int8 de los bytes (salida y S' vistos como bytes de un mismo
buffer) es exacto. ``salida_y_escala`` arma ese buffer.
"""

from __future__ import annotations

import ctypes

import torch

from vllm.idiotsavant import arbol_q4

NH, FILA_I4, FILA_SALIDA = 16, 72, 128
# Solo pruebas: la busqueda de referencia en torch en lugar de SK-90.
ORACULO = False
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


def acepta(emb) -> str | None:
    """None si SK-90 sirve a la capa; si no, por que no."""
    e = emb.ngram_embedding
    if not getattr(e.quant_method, "int4g32m", False):
        return f"la tabla no es int4g32m ({type(e.quant_method).__name__})"
    if emb.ngram_size != 3 or emb.heads_per_ngram != 8 or emb.head_dim != FILA_SALIDA:
        return (f"ngram_size={emb.ngram_size}, heads_per_ngram={emb.heads_per_ngram}, "
                f"head_dim={emb.head_dim} (SK-90 es para 3, 8 y 128)")
    w = e.weight
    if w.dtype != torch.uint8 or w.dim() != 2 or w.shape[-1] != FILA_I4:
        return f"la tabla es {tuple(w.shape)} {w.dtype}, no u8 de {FILA_I4} B por fila"
    si = e.shard_indices
    if si.added_vocab_end_index != si.added_vocab_start_index:
        return "la tabla tiene vocabulario agregado"
    if si.org_vocab_end_index >= 2**31:
        return f"el rango termina en {si.org_vocab_end_index} (>= 2^31)"
    if getattr(e.quant_method, "lugar", "") == "disco":
        # [qwen4 PLE disco] la tabla es el archivo mapeado (ple_lugar_q4): la placa
        # la lee por HMM.
        from vllm.idiotsavant import ple_lugar_q4

        if not torch.cuda.is_available():
            return "VLLM_Q4_PLE_DISCO sin placa"
        dev = torch.cuda.current_device()
        if not ple_lugar_q4.hmm(dev):
            return (f"VLLM_Q4_PLE_DISCO: la placa {dev} no lee memoria paginable "
                    "(sin HMM)")
        return None
    if not w.is_cuda:
        return f"la tabla esta en {w.device}, SK-90 corre en la placa"
    return None


def exigir(emb) -> bool:
    """Con VLLM_Q4_PLE_INT4=1, al armar la capa: True (la busqueda es SK-90) o
    ValueError con el motivo. False solo con ``ORACULO``."""
    if ORACULO:
        return False
    motivo = acepta(emb)
    if motivo is not None:
        raise ValueError(
            f"VLLM_Q4_PLE_INT4=1 y SK-90 no sirve a la tabla PLE: {motivo}")
    return True


def salida_y_escala(T: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(buffer int8 para el all-reduce, salida [T, 16, 128] int8, S' [T, 16] int16)."""
    buf = torch.empty(T * NH * (FILA_SALIDA + 2), dtype=torch.int8, device=device)
    salida = buf[: T * NH * FILA_SALIDA].view(T, NH, FILA_SALIDA)
    esc = buf[T * NH * FILA_SALIDA:].view(torch.int16).view(T, NH)
    return buf, salida, esc


def sk90_capa(emb, input_ids, query_start_loc, ngram_context, buf) -> None:
    """Cuerpo de ``qwen4_exp_compute_ple_ngram_ids`` con SK-90: llena ``buf`` (el de
    ``salida_y_escala``) fuera del grafo compilado o capturado en el grafo completo."""
    from vllm.idiotsavant import ple_q4

    if getattr(emb, "sk90_consts", None) is None:
        assert not torch.cuda.is_current_stream_capturing(), \
            "ple_i4_q4: las constantes de SK-90 se leen dentro de una captura de grafo"
        emb.sk90_consts = ple_q4.constantes(emb)
    T = input_ids.reshape(-1).shape[0]
    salida = buf[: T * NH * FILA_SALIDA].view(T, NH, FILA_SALIDA)
    esc = buf[T * NH * FILA_SALIDA:].view(torch.int16).view(T, NH)
    si = emb.ngram_embedding.shard_indices
    tabla = getattr(emb.ngram_embedding, "ple_disco", None)
    if tabla is None:
        tabla = emb.ngram_embedding.weight
    sk90_cuda(input_ids, query_start_loc, ngram_context,
              tabla, salida, esc, emb.sk90_consts,
              si.org_vocab_start_index, si.org_vocab_end_index,
              formatos(["int4g32m"] * NH),
              **(_arbol(T, input_ids.device) if arbol_q4.ACTIVO else {}))
    if not getattr(emb, "sk90_buscada", False):
        # La fila ``llave PLE4`` del panel pide esta linea en los dos rangos.
        emb.sk90_buscada = True
        from vllm.logger import init_logger

        init_logger(__name__).info("[SK-90] PLE %s primera busqueda: %d filas",
                                   emb.layer_name, T)


def buscar(emb, input_ids, query_start_loc, ngram_context) -> torch.Tensor:
    """Reemplaza ``Qwen4ExpNGramEmbedding.forward`` con la tabla int4g32m: [T, 16*128]
    fp32 = int8 x S' (los bits de la busqueda de referencia), ya sumado entre placas."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    x = input_ids.reshape(-1)
    T = x.shape[0]
    buf, _, _ = salida_y_escala(T, x.device)
    torch.ops.vllm.qwen4_exp_compute_ple_ngram_ids(
        x, query_start_loc, ngram_context, buf, emb.layer_name)
    if getattr(emb, "ple_p2p", False):
        # [Q4 PLE P2P] VLLM_Q4_PLE_P2P: la misma suma de bytes por SK-96 (cruces_q4).
        buf = torch.ops.vllm.idiotsavant_q4_ple_p2p(buf)
    elif emb.ngram_embedding.tp_size > 1:
        # Cada fila tiene un solo dueno y el otro rango deja 0: la suma de bytes es
        # exacta.
        buf = tensor_model_parallel_all_reduce(buf)
    salida = buf[: T * NH * FILA_SALIDA].view(T, NH, FILA_SALIDA)
    esc = buf[T * NH * FILA_SALIDA:].view(torch.float16).view(T, NH)
    return (salida.float() * esc.float()[..., None]).flatten(-2)


def _arbol(T: int, dev: torch.device) -> dict:
    """Con VLLM_Q4_ARBOL: SK-99 (copia de SK-90) con el salto de cada fila del lote,
    siempre (por defecto 1, la cadena, en cualquier lote). Sin la opcion, nada: SK-90
    con NULL, como siempre."""
    a = arbol_q4.placa(dev)
    if a is None:
        return {}
    if a.salto.shape[0] < T:
        raise RuntimeError(f"VLLM_Q4_ARBOL=1: {T} filas > {a.salto.shape[0]} del salto")
    return {"padre": a.salto[:T], "entrada": "sk99_ple_i4"}


def _kernel(defs: tuple[str, ...], entrada: str = "sk90_ple_i4"):
    clave = (torch.cuda.current_device(), defs, entrada)
    if clave not in _k:
        assert not torch.cuda.is_current_stream_capturing(), \
            "ple_i4_q4: SK-90 se compila dentro de una captura de grafo"
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel(f"{entrada}.cu", entrada, defs=list(defs), warps=4)
        k.cargar()
        _k[clave] = k
    return _k[clave]


def sk90_cuda(input_ids, qsl, ctx, tabla, salida, esc, consts, inicio: int, fin: int,
              fmt: int = 0, padre: torch.Tensor | None = None,
              entrada: str = "sk90_ple_i4") -> None:
    """Llena ``salida`` [T, 16, 128] int8 y ``esc`` [T, 16] (bits fp16 de S').
    ``entrada``: sk90_ple_i4 o su copia de arbol sk99_ple_i4 (VLLM_Q4_ARBOL), que
    toma en ``padre`` el salto de cada fila (fila - padre)."""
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
    assert entrada in ("sk90_ple_i4", "sk99_ple_i4")
    _kernel(d, entrada).lanzar(
        (T, 1),
        [x, qsl, ctx, padre if padre is not None else ctypes.c_uint64(0), tabla,
         ctypes.c_uint32(fmt), salida, esc, R, inicio, fin])
