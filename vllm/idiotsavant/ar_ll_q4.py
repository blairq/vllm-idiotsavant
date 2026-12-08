# SPDX-License-Identifier: Apache-2.0
"""Qwen4: la suma exacta entre placas en un solo viaje por P2P (VLLM_Q4_AR_LL, SK-24ll).

Con la llave, las dos sumas exactas de menos de ``ar_q4._FILAS_I8`` filas (decode,
verificacion de DFlash2, borrador) van por kernels/cuda/sk24ll_ar_ll.cu en vez de
SK-24bf / SK-24bfs: ``ar_q4.all_reduce_exacto`` (la de la atencion y la del MoE sin
slots) y ``suma_slots_q4.suma_cuda`` (slots + placas). Mismos bits (ver el .cu).

Estado propio (no comparte nada con ar_q4): dos ranuras de lineas de 16 bytes en
``cudaMalloc`` compartido por IPC, y una epoca por bloque en la GPU. Se arma en la
primera llamada en eager (la corrida de perfilado de memoria de vLLM), nunca dentro de
una captura. Si no se arma, error: la llave no tiene repliegue.
"""

from __future__ import annotations

import ctypes

import torch

from vllm.logger import init_logger

log = init_logger(__name__)

HS = 2048
SLOTS = 9
BLOQUES = 8      # fijo: la epoca es por bloque y las dos entradas comparten el estado
_FILAS = 64      # ar_q4._FILAS_I8: las ranuras alcanzan para 63 filas
# La suma sola por SK-24ll hasta 4 filas: con 8 pierde contra SK-24bf (11,46 contra
# 9,81 us en grafo, test_ar_ll_q4 del 08-12). La de slots gana hasta 8 (9,55 contra
# 10,53) y va con 1 a 63.
FILAS_SUMA = 4

_estado: dict = {"listo": False, "visto": [], "kern": {}}


def pedido() -> bool:
    import vllm.envs as envs

    return bool(envs.VLLM_Q4_AR_LL)


def _maxn16() -> int:
    return _FILAS * HS * 2 // 16


def inicializar(rank: int, w: int, grupo_cpu) -> None:
    """[ranura0 | ranura1] de lineas por IPC y las epocas locales (ceros)."""
    import torch.distributed as dist

    from vllm.idiotsavant import ar_q4
    from vllm.idiotsavant.p2p_buzon import IpcHandle, habilitar_p2p

    if w != 2:
        raise RuntimeError(f"[Q4 AR LL] solo TP=2 (w={w})")
    otro = 1 - rank
    bytes_ranura = _maxn16() * 2 * 16
    ok, err, crudo = 1, "", bytes(64)
    try:
        rt = ar_q4._rt()
        habilitar_p2p([otro] if torch.cuda.device_count() > 1 else [])
        base = ar_q4._malloc(rt, 2 * bytes_ranura)
        ctl = ar_q4._malloc(rt, 4 * BLOQUES)
        h = IpcHandle()
        r = rt.cudaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(base))
        if r != 0:
            raise RuntimeError(f"cudaIpcGetMemHandle -> {r}")
        crudo = ctypes.string_at(ctypes.byref(h), 64)
    except Exception as e:
        ok, err = 0, repr(e)
    mi = torch.frombuffer(bytearray(bytes([ok]) + crudo), dtype=torch.uint8).clone()
    todos = [torch.zeros(65, dtype=torch.uint8) for _ in range(w)]
    dist.all_gather(todos, mi, group=grupo_cpu)
    if not all(int(t[0]) for t in todos):
        raise RuntimeError(
            f"[Q4 AR LL] algun rango no pudo reservar: {err or 'el otro'}")
    po = ctypes.c_void_p()
    try:
        ho = IpcHandle()
        ctypes.memmove(ctypes.byref(ho), bytes(todos[otro][1:].numpy()), 64)
        r = rt.cudaIpcOpenMemHandle(ctypes.byref(po), ho, ctypes.c_uint(1))
        ok = int(r == 0)
        err = "" if ok else f"cudaIpcOpenMemHandle -> {r}"
    except Exception as e:
        ok, err = 0, repr(e)
    oks = [torch.zeros(1, dtype=torch.uint8) for _ in range(w)]
    dist.all_gather(oks, torch.tensor([ok], dtype=torch.uint8), group=grupo_cpu)
    if not all(int(t[0]) for t in oks):
        raise RuntimeError(f"[Q4 AR LL] algun rango no pudo abrir el handle: "
                           f"{err or 'el otro'}")
    torch.cuda.synchronize()
    dist.barrier(group=grupo_cpu)
    _estado.update(listo=True, ll_local=base, ll_peer=po.value, ctl=ctl, rank=rank)
    log.info("[Q4 AR LL] rango %d: P2P listo (%d KB por ranura, %d bloques, menos de "
             "%d filas)", rank, bytes_ranura >> 10, BLOQUES, _FILAS)


def asegurar_inicializado() -> None:
    if _estado["listo"]:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("[Q4 AR LL] la primera suma no puede ser dentro de un grafo")
    from vllm.distributed.parallel_state import get_tp_group

    g = get_tp_group()
    inicializar(g.rank_in_group, g.world_size, g.cpu_group)


def _kernel(entrada: str):
    k = _estado["kern"].get(entrada)
    if k is None:
        from vllm.idiotsavant import ar_q4
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = _estado["kern"][entrada] = Kernel(
            "sk24ll_ar_ll.cu", entrada, defs=ar_q4._defs(), warps=ar_q4._HILOS // 32)
    return k


def _lanzar(entrada: str, x: torch.Tensor, out: torch.Tensor, T: int) -> None:
    if not 0 < T < _FILAS:
        raise RuntimeError(f"[Q4 AR LL] {T} filas (va de 1 a {_FILAS - 1})")
    asegurar_inicializado()
    e = _estado
    if not e["visto"]:
        e["visto"].append(T)
        log.info("[Q4 AR LL] rango %d: primera suma por SK-24ll (%s, %d filas)",
                 e["rank"], entrada, T)
    P = ctypes.c_uint64
    _kernel(entrada).lanzar(
        (BLOQUES, 1),
        [x, out, T * HS * 2 // 16, P(e["ll_local"]), P(e["ll_peer"]), _maxn16(),
         P(e["ctl"])])


def suma(x: torch.Tensor) -> torch.Tensor:
    """SK-24ll: x [T, 2048] bf16 sumado entre placas (los bits de SK-24bf)."""
    assert x.dtype == torch.bfloat16 and x.is_contiguous(), (x.dtype, x.stride())
    assert x.dim() == 2 and x.shape[1] == HS, x.shape
    out = torch.empty_like(x)
    _lanzar("sk24ll_ar", x, out, x.shape[0])
    return out


def suma_slots(c3: torch.Tensor) -> torch.Tensor:
    """SK-24ll slots: [T, 9, 2048] bf16 -> [T, 2048] (los bits de SK-24bfs)."""
    assert c3.dtype == torch.bfloat16 and c3.is_contiguous(), (c3.dtype, c3.stride())
    T = c3.shape[0]
    assert c3.shape == (T, SLOTS, HS), c3.shape
    out = c3.new_empty((T, HS))
    _lanzar("sk24ll_ar_slots", c3, out, T)
    return out
