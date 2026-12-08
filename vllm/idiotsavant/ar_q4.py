# SPDX-License-Identifier: Apache-2.0
"""Qwen4: suma entre placas de la salida del MoE por P2P, en int8 (VLLM_Q4_AR_MOE_I8).

Por que
-------
Con TP=2 cada capa del Qwen4 suma entre placas dos veces: la salida de la atencion
(o_proj / out_proj, RowParallelLinear) y la del MoE. La de la atencion ya va por PN120
(vllm/idiotsavant/ar_int8.py, enganchado en linear.py): en el prefill, int8 por grupo
de 64 + AllGather de NCCL. La del MoE no: la hace el runner del FusedMoE
(moe_runner.py, ``_maybe_reduce_final_output``) con
``tensor_model_parallel_all_reduce``, que en el prefill sale como
``cross_device_reduce_1stage<bf16>`` (~700 us por capa con 2048 filas, perfil del
06-12) y en el decode como NCCL RING_LL bf16 (el parche B3 no graba el custom AR).

Que hace
--------
Con la llave, el decoder del Qwen4 apaga la suma del runner
(``moe_config.skip_final_all_reduce``, lo mismo que hace deepseek_v32/amd) y suma la
salida del MoE con el custom op ``vllm::idiotsavant_q4_ar_moe``:

  * filas >= ``_FILAS_I8``: SK-24bf/i8 (kernels/cuda/sk24bf_ar_p2p.cu). Cada placa
    cuantiza su parte a int8 por grupo de 64 (escala fp32), la ESCRIBE en la memoria de
    la otra por P2P y suma las dos partes cuantizadas en orden de rango: el residuo
    queda bit a bit igual en las dos placas. Un lanzamiento: el cuantizado, el envio y
    la suma van en el mismo kernel.
  * filas < ``_FILAS_I8`` (decode): SK-24bf, la suma bf16 exacta por P2P.
  * lo que no entra en el buffer, o si el P2P no se pudo armar: el all-reduce de
    siempre (``tensor_model_parallel_all_reduce``).

Nada de esto toca la 27B: es un archivo y un kernel aparte (SK-24 y PN120/PN152 quedan
como estan), y solo lo llama el modelo qwen4_exp con la llave puesta.

La memoria es ``cudaMalloc`` crudo compartido por IPC, como en PN152 (ar_p2p.py), con
su propio estado (epoca, banderas): no comparte nada con el de la 27B. Se arma en la
primera llamada en eager (la corrida de perfilado de memoria de vLLM, que ademas
cuenta esta memoria), nunca dentro de una captura. El tamano sale de
``max_num_batched_tokens``.
"""

from __future__ import annotations

import ctypes

import torch

from vllm.logger import init_logger

log = init_logger(__name__)

_G = 64
_HILOS = 256
_FILAS_I8 = 64       # desde aca int8; abajo la suma bf16 exacta (ver test_ar_q4.py)
_BLOQUES_EXACTO = 4
_BLOQUES_I8 = 32     # tope; con pocas filas, un bloque cada 32 grupos

_estado: dict = {"listo": False, "fallo": None, "filas_max": 0, "visto_i8": False}


def pedido() -> bool:
    import vllm.envs as envs

    return bool(envs.VLLM_Q4_AR_MOE_I8)


def motivo_no(mlp, tp_size: int) -> str | None:
    """Por que la capa no puede llevar la suma del MoE afuera del runner.

    Con VLLM_Q4_ROUTER_SK el MoE va por moe_q4.adelante, que tambien mira
    ``skip_final_all_reduce`` y entonces devuelve la parte sin sumar."""
    if tp_size != 2:
        return f"TP={tp_size} (solo TP=2)"
    experts = getattr(mlp, "experts", None)
    cfg = getattr(experts, "moe_config", None)
    if cfg is None or not hasattr(cfg, "skip_final_all_reduce"):
        return "sin experts.moe_config"
    if getattr(mlp, "replicate_shared_expert", False):
        return "compartido replicado (se suma despues del runner)"
    if cfg.is_sequence_parallel or cfg.dp_size > 1 or cfg.ep_size > 1:
        return "SP, DP o EP"
    return None


def es_mtp(prefix: str, num_hidden_layers: int) -> bool:
    """La capa del MTP es un Qwen4ExpDecoderLayer con indice num_hidden_layers + i
    (mtp.py, ``mtp_start_layer_idx``)."""
    from vllm.model_executor.models.utils import extract_layer_index

    return extract_layer_index(prefix) >= num_hidden_layers


def preparar(mlp, vllm_config, prefix: str) -> bool:
    """Saca la suma del runner del MoE de esta capa si se puede. True si la saco.

    La capa del MTP queda afuera a proposito: corre en los pasos del borrador (grafos
    PIECEWISE propios, una pasada de 1+K filas y K-1 de 1), que la bateria no ejercita
    con la llave; su suma sigue en el runner como sin la llave."""
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    if es_mtp(prefix, vllm_config.model_config.hf_text_config.num_hidden_layers):
        log.info("[Q4 AR MoE] %s: capa del MTP excluida (rank %d), sigue la suma "
                 "del runner", prefix, get_tensor_model_parallel_rank())
        return False
    motivo = motivo_no(mlp, get_tensor_model_parallel_world_size())
    if motivo is not None:
        log.warning("[Q4 AR MoE] %s: no se puede (%s), sigue la suma del runner",
                    prefix, motivo)
        return False
    mlp.experts.moe_config.skip_final_all_reduce = True
    n = vllm_config.scheduler_config.max_num_batched_tokens
    _estado["filas_max"] = max(_estado["filas_max"], int(n))
    _estado["capas"] = _estado.get("capas", 0) + 1
    return True


def _bytes_ranura(filas: int, ancho: int) -> int:
    """int8 + escalas fp32 de ``filas``, o el bf16 de las filas del camino exacto."""
    ng = filas * ancho // _G
    return max(ng * _G + ng * 4, _FILAS_I8 * ancho * 2)


def _rt():
    from vllm.idiotsavant.p2p_buzon import _libs, _preparar_firmas

    _preparar_firmas()
    rt, _ = _libs()
    rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    rt.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    return rt


def _malloc(rt, n: int) -> int:
    p = ctypes.c_void_p()
    r = rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n))
    if r != 0:
        raise RuntimeError(f"cudaMalloc({n}) -> {r}")
    rt.cudaMemset(p, 0, ctypes.c_size_t(n))
    return p.value


def inicializar(rank: int, w: int, grupo_cpu, maxbytes: int) -> None:
    """[ranura0 | ranura1 | banderas] por IPC, "mio" y el control local.

    Los dos rangos pasan siempre por los dos intercambios (handle + ok, y ok de la
    apertura), asi que si a uno le falla algo los dos quedan sin P2P y ninguno se cuelga
    esperando al otro.
    """
    import torch.distributed as dist

    from vllm.idiotsavant.p2p_buzon import IpcHandle, habilitar_p2p

    if w != 2:
        raise RuntimeError(f"solo TP=2 (w={w})")
    maxbytes = (maxbytes + 255) & ~255
    otro = 1 - rank
    ok, err, crudo = 1, "", bytes(64)
    try:
        rt = _rt()
        habilitar_p2p([otro] if torch.cuda.device_count() > 1 else [])
        base = _malloc(rt, 2 * maxbytes + 256)
        mio = _malloc(rt, maxbytes)
        ctl = _malloc(rt, 64)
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
        raise RuntimeError(f"algun rango no pudo reservar: {err or 'el otro'}")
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
        raise RuntimeError(f"algun rango no pudo abrir el handle: {err or 'el otro'}")
    torch.cuda.synchronize()
    dist.barrier(group=grupo_cpu)
    _estado.update(listo=True, rx_local=base, rx_peer=po.value,
                   flag_local=base + 2 * maxbytes, flag_peer=po.value + 2 * maxbytes,
                   ctl=ctl, mio=mio, rank=rank, maxbytes=maxbytes, kern=None,
                   kern8=None)
    log.info("[Q4 AR MoE] P2P listo (rank %d, %d capas, %d KB por ranura, int8 desde "
             "%d filas)", rank, _estado.get("capas", 0), maxbytes >> 10, _FILAS_I8)


def asegurar_inicializado(ancho: int) -> bool:
    if _estado["fallo"] is not None:
        return False
    if _estado["listo"]:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        from vllm.distributed.parallel_state import get_tp_group

        g = get_tp_group()
        filas = _estado["filas_max"] or 2048
        inicializar(g.rank_in_group, g.world_size, g.cpu_group,
                    _bytes_ranura(filas, ancho))
        return True
    except Exception as e:
        _estado["fallo"] = repr(e)
        log.warning("[Q4 AR MoE] P2P desactivado, sigue el all-reduce de siempre: %s",
                    e)
        return False


# Tope de la espera de la bandera, en segundos (0 = sin tope, el kernel validado). Con
# tope, el kernel hace __trap() si la otra placa no llega: el proceso cae con un error
# de CUDA en vez de colgarse. Sin probar en GPU todavia: queda en 0.
_TOPE_ESPERA_S = 0


def _defs() -> list[str]:
    d = [f"-DHILOS={_HILOS}"]
    if _TOPE_ESPERA_S > 0:
        d.append(f"-DTOPE_ESPERA_NS={int(_TOPE_ESPERA_S * 1e9)}ULL")
    return d


def _kernel(clave: str, entrada: str):
    k = _estado[clave]
    if k is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = _estado[clave] = Kernel("sk24bf_ar_p2p.cu", entrada,
                                    defs=_defs(), warps=_HILOS // 32)
    return k


def sirve(x: torch.Tensor) -> bool:
    return (_estado["listo"] and x.dtype == torch.bfloat16 and x.is_contiguous()
            and x.dim() == 2 and x.shape[-1] % _G == 0 and x.data_ptr() % 16 == 0
            and x.numel() > 0)


def all_reduce_exacto(x: torch.Tensor) -> torch.Tensor:
    """Suma bf16 de las dos partes por P2P (SK-24bf). x [filas, ancho] bf16."""
    from vllm.idiotsavant import ar_ll_q4

    if (ar_ll_q4.pedido() and x.shape[-1] == ar_ll_q4.HS
            and x.shape[0] <= ar_ll_q4.FILAS_SUMA):
        return ar_ll_q4.suma(x)
    out = torch.empty_like(x)
    n16 = x.numel() * 2 // 16
    P = ctypes.c_uint64
    e = _estado
    _kernel("kern", "sk24bf_ar").lanzar(
        (_BLOQUES_EXACTO, 1),
        [x, out, n16, P(e["rx_local"]), P(e["rx_peer"]), e["maxbytes"] // 16,
         P(e["flag_local"]), P(e["flag_peer"]), P(e["ctl"])])
    return out


def all_reduce_i8(x: torch.Tensor) -> torch.Tensor:
    """Suma de las dos partes cuantizadas a int8 por grupo de 64 (SK-24bf/i8)."""
    out = torch.empty_like(x)
    ng = x.numel() // _G
    bloques = max(1, min(_BLOQUES_I8, (ng + _HILOS // 8 - 1) // (_HILOS // 8)))
    P = ctypes.c_uint64
    e = _estado
    _kernel("kern8", "sk24bf_ar_i8").lanzar(
        (bloques, 1),
        [x, out, ng, e["rank"], P(e["rx_local"]), P(e["rx_peer"]), e["maxbytes"],
         P(e["mio"]), P(e["flag_local"]), P(e["flag_peer"]), P(e["ctl"])])
    return out


def _impl(x: torch.Tensor) -> torch.Tensor:
    """Cuerpo del custom op: corre en cada forward (dynamo no lo traza)."""
    from vllm.distributed.communication_op import tensor_model_parallel_all_reduce

    plano = x.reshape(-1, x.shape[-1])
    if asegurar_inicializado(plano.shape[-1]) and sirve(plano):
        m, h = plano.shape
        mb = _estado["maxbytes"]
        if m >= _FILAS_I8 and m * h + (m * h // _G) * 4 <= mb:
            if not _estado["visto_i8"]:
                _estado["visto_i8"] = True
                log.info("[Q4 AR MoE] primera suma int8 por P2P (rank %d, %d filas)",
                         _estado["rank"], m)
            return all_reduce_i8(plano).view(x.shape)
        if m < _FILAS_I8 and m * h * 2 <= mb:
            return all_reduce_exacto(plano).view(x.shape)
    return tensor_model_parallel_all_reduce(x)


def _fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def all_reduce_moe(x: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.idiotsavant_q4_ar_moe(x)


try:
    from vllm.utils.torch_utils import direct_register_custom_op as _reg

    _reg(op_name="idiotsavant_q4_ar_moe", op_func=_impl, mutates_args=[],
         fake_impl=_fake)
except Exception as _e:  # pragma: no cover
    log.error("[Q4 AR MoE] no se pudo registrar el custom op: %s", _e)
