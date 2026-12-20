# SPDX-License-Identifier: Apache-2.0
"""PLAN 4.2 del Qwen4: el MoE con el router SK-43bf y el compartido como experto 256.

En el fork cada capa MoE de decode son estos lanzamientos (perfil del 06-12, ver
docs/idiotsavant/qwen4/PLAN.md 4.2): la GEMV bf16 del router, topkGating,
moe_align_block_size + count_and_sort, el relleno del workspace de Marlin, los dos
moe_wna16_marlin_gemm, act_and_mul y moe_sum de los ruteados; y aparte el experto
compartido: Marlin denso gate_up, SiLU·mul, Marlin denso down, la GEMV de su
compuerta (dot + reduce de cuBLAS), sigmoide, el producto y la suma con los
ruteados. Con ``VLLM_Q4_ROUTER_SK=1``:

    sk43bf_router        router + compuerta + top-8 + pesos + indices de Marlin
    moe_wna16_marlin     gate_up de los 8 ruteados y del compartido (9 filas)
    act_and_mul
    moe_wna16_marlin     down, ya multiplicado por el peso (y por la compuerta)
    moe_sum              los 9

El compartido entra como experto 256 del mismo MoE: el FusedMoE se construye con
257 expertos y el cargador de vLLM pone ``mlp.shared_expert.*`` del checkpoint en
``mlp.experts.256.*`` (``maybe_fuse_shared_experts``, que ya existe para AITER; se
activa con ``is_fused_shared_expert_enabled``). El reempaquetado a Marlin es el de
vLLM, al cargar, como el de los otros 256: nada se arma en cada paso ni se cachea
aparte. No se duplica memoria: el MLP denso del compartido no se construye.

Medido con T = 1 en grafo CUDA, 8 capas de pesos distintos (tests/idiotsavant/
test_moe_q4.py::test_lanzamientos_y_us, sin modelo; varia ~10 % entre corridas): el
router pasa de 7 lanzamientos y 17,6 us a 1 y 9,5 us; la capa MoE entera de 17
lanzamientos y 61,1 us a 5 y 32,7 us (el compartido como noveno slot le suma menos
de 1 us al primer Marlin MoE y ahorra el MLP denso, su compuerta y la suma).

Con mas de ``FILAS_SK43BF`` filas el router va por cuBLAS + topk_softmax y el orden
por experto por SK-91 (sk91_orden.cu: determinista, indices crecientes en cada
experto) sobre los mismos 257 expertos. El Qwen4 no usa moe_align_block_size de vLLM
(atomicAdd: el orden cambia de una pasada a otra y Marlin MoE depende de la posicion,
vllm#46639; DECISIONES fila 41): un MoE que no va por aca es error al cargar, salvo
con VLLM_Q4_MOE_GENERICO=1.

Lo que cambia en los numeros contra el fork: el router elige sobre el logit bf16
bien redondeado (el de cuBLAS erra hasta ~7 ulp de bf16 y cambia con el numero de
filas, tests/idiotsavant/test_sk43bf.py); la compuerta del compartido queda en fp32
y se aplica dentro de Marlin sobre el acumulador fp32 (el fork: sigmoide bf16 por la
salida bf16), y el compartido se suma a los ruteados en fp32 dentro de moe_sum.
"""

from __future__ import annotations

import ctypes

import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs
from vllm.logger import init_logger

log = init_logger(__name__)

HS, EXPERTOS, TOPK, SLOTS = 2048, 256, 8, 9
FILAS_MAX, ANCHO_LG, CAP_ORDEN, CAP_EID = 36, 264, 4192, 272
# Con mas filas el router va por cuBLAS + topk_softmax + SK-91 (router_fork).
# Medido en grafo CUDA (tests/idiotsavant/test_moe_q4.py::test_umbral_de_filas),
# SK-43bf contra cuBLAS + topk + align: 8,9 / 19,6 us con 1 fila, 24,1 / 53,4 con 9,
# 31,0 / 55,2 con 16, 40,6 / 29,1 con 24, 51,8 / 29,5 con 36.
FILAS_SK43BF = 16
# Con VLLM_Q4_ROUTER_M=1, de 1 a este numero de filas va SK-43bfm (un grupo, top-8
# por warp, fase 3 en el mismo bloque; mismas salidas bit a bit que SK-43bf).
FILAS_SK43BFM = 8

_capas: dict[str, nn.Module] = {}
_trabajo: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_k: dict = {}


def pedido() -> bool:
    return envs.VLLM_Q4_ROUTER_SK


def aplica(vllm_config, config, prefix: str) -> bool:
    """Si el MoE ``prefix`` va por el MoE propio del Qwen4 (SK-43bf / SK-91 + Marlin).
    Estatico al construir. Si no va, es error al cargar: el camino de vLLM usa
    moe_align_block_size (atomicAdd, no determinista) y el Qwen4 no lo usa (DECISIONES
    fila 41). Solo con VLLM_Q4_MOE_GENERICO=1 (``--moe-generico``) va por vLLM, con
    aviso."""
    motivo = None if pedido() else "VLLM_Q4_ROUTER_SK apagado"
    if motivo is None:
        motivo = no_cabe(vllm_config, config, prefix)
    if motivo is None:
        return True
    if envs.VLLM_Q4_MOE_GENERICO:
        log.warning(
            "[Q4 MoE generico] %s va por el MoE de vLLM (%s): orden por atomicAdd, "
            "no determinista (VLLM_Q4_MOE_GENERICO=1)",
            prefix,
            motivo,
        )
        return False
    raise ValueError(
        f"[Q4 MoE] {prefix} no va por el MoE propio del Qwen4 ({motivo}). El camino "
        "de vLLM (moe_align_block_size: orden por atomicAdd, no determinista) no se "
        "usa para el Qwen4. Para pedirlo a sabiendas: --moe-generico "
        "(VLLM_Q4_MOE_GENERICO=1)"
    )


def sin_marlin_int4(quant_config, prefix: str) -> str | None:
    """Por que los expertos de ``prefix`` no van a quedar en Marlin int4, o None.

    Lo mismo que decide CompressedTensorsMoEMethod.get_moe_method para
    ``{prefix}.experts``: si el ``ignore`` del checkpoint los saca (el MTP de
    q4-w4-mtp: ``re:.*mtp.*``) quedan en bf16 con UnquantizedFusedMoEMethod.
    """
    if quant_config is None:
        return "expertos sin cuantizar"
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )

    if not isinstance(quant_config, CompressedTensorsConfig):
        return f"cuantizacion {quant_config.get_name()}, no compressed-tensors"
    nombres = [f"{prefix}.experts.0.{n}" for n in ("gate_proj", "up_proj", "down_proj")]
    if any(
        should_ignore_layer(
            n,
            ignore=quant_config.ignore,
            fused_mapping=quant_config.packed_modules_mapping,
        )
        for n in nombres
    ):
        return "expertos en el ignore de la cuantizacion (bf16)"
    pesos = [e.get("weights") for e in quant_config.target_scheme_map.values()]
    if not pesos or any(
        w is None or w.num_bits != 4 or getattr(w.type, "value", w.type) != "int"
        for w in pesos
    ):
        return "expertos no int4"
    return None


def no_cabe(vllm_config, config, prefix: str) -> str | None:
    """Por que este MoE no va por SK-43bf, o None si va."""
    from vllm.idiotsavant import rot_down

    par = vllm_config.parallel_config
    motivos = {
        "hidden_size != 2048": config.hidden_size != HS,
        "num_experts != 256": config.num_experts != EXPERTOS,
        "num_experts_per_tok != 8": config.num_experts_per_tok != TOPK,
        "norm_topk_prob apagado": not getattr(config, "norm_topk_prob", True),
        "hidden_act != silu": config.hidden_act != "silu",
        "el compartido no tiene la forma de un experto": (
            config.shared_expert_intermediate_size != config.moe_intermediate_size
        ),
        "paralelismo de expertos": par.enable_expert_parallel,
        "EPLB": par.enable_eplb,
        "paralelismo de datos": par.data_parallel_size > 1,
        "MoE secuencia-paralelo": par.use_sequence_parallel_moe,
        "LoRA": vllm_config.lora_config is not None,
        "PN148 rota el down del compartido": rot_down.activo(),
    }
    malos = [k for k, v in motivos.items() if v]
    cuant = sin_marlin_int4(vllm_config.quant_config, prefix)
    if cuant is not None:
        malos.append(cuant)
    return ", ".join(malos) if malos else None


def construir(blk: nn.Module, vllm_config, prefix: str) -> None:
    """Lo que hace Qwen3NextSparseMoeBlock.__init__, con el compartido como experto
    256 del FusedMoE en vez de un MLP aparte."""
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
    from vllm.model_executor.layers.linear import ReplicatedLinear

    config = vllm_config.model_config.hf_text_config
    blk.tp_size = get_tensor_model_parallel_world_size()
    blk.n_routed_experts = config.num_experts
    blk.is_sequence_parallel = False
    blk.enable_eplb = False
    blk.n_logical_experts = blk.n_routed_experts
    blk.n_redundant_experts = 0
    blk.n_physical_experts = blk.n_logical_experts
    blk.n_local_physical_experts = blk.n_physical_experts
    blk.replicate_shared_expert = False
    blk.gate = ReplicatedLinear(
        config.hidden_size,
        config.num_experts,
        bias=False,
        quant_config=None,
        prefix=f"{prefix}.gate",
    )
    blk.shared_expert_gate = ReplicatedLinear(
        config.hidden_size,
        1,
        bias=False,
        quant_config=None,
        prefix=f"{prefix}.shared_expert_gate",
    )
    blk.shared_expert = None
    # Lo lee el modelo (is_model_fused_shared_expert_compatible) para pasar los pesos
    # del compartido al experto 256 al cargar.
    blk.is_fused_shared_expert_enabled = True
    blk.experts = FusedMoEFactory(
        gate=blk.gate,
        num_experts=EXPERTOS + 1,
        top_k=TOPK,
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        renormalize=True,
        quant_config=vllm_config.quant_config,
        prefix=f"{prefix}.experts",
    )
    blk._q4_capa = prefix
    blk._q4 = None
    _capas[prefix] = blk
    log.info_once(
        "[PLAN 4.2] MoE por SK-43bf con el compartido como experto 256 "
        "(VLLM_Q4_ROUTER_SK=1)"
    )


def _kernel():
    clave = torch.cuda.current_device()
    if clave not in _k:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk43bf_router.cu", "sk43bf_router", warps=8)
        k.cargar()
        _k[clave] = k
    return _k[clave]


_km: dict = {}
_kf: dict = {}
FILAS_SK43BFR = 1  # fusion sk42bfr+sk43bfm en grafo CUDA: M=1 +9.8% (10.2 vs 11.3 us); M>=2 gana 2 lanzamientos
_ROUTER_M: list = []
_visto_m: list = []


def _router_m() -> bool:
    if not _ROUTER_M:
        _ROUTER_M.append(bool(envs.VLLM_Q4_ROUTER_M))
    return _ROUTER_M[0]


def _kernel_m():
    clave = torch.cuda.current_device()
    if clave not in _km:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk43bfm_router.cu", "sk43bfm_router", warps=8)
        k.cargar()
        _km[clave] = k
    return _km[clave]


def _kernel_f():
    clave = torch.cuda.current_device()
    if clave not in _kf:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk43bfr_had_router.cu", "sk43bfr_had_router", warps=8)
        k.cargar()
        _kf[clave] = k
    return _kf[clave]


def al_cargar_m() -> None:
    """VLLM_Q4_ROUTER_M: pide VLLM_Q4_ROUTER_SK y carga SK-43bfm y SK-43bfr (fusion)
    al cargar el modelo (si no compila, la carga falla: no hay repliegue a SK-43bf)."""
    if not envs.VLLM_Q4_ROUTER_SK:
        raise ValueError("[Q4 ROUTER M] VLLM_Q4_ROUTER_M=1 pide VLLM_Q4_ROUTER_SK=1")
    _kernel_m()
    _kernel_f()
    log.info("[Q4 ROUTER M] rango %d: SK-43bfr fusion (1..%d filas), SK-43bfm (..%d)",
             _rango(), FILAS_SK43BFR, FILAS_SK43BFM)


def _rango() -> int:
    from vllm.distributed import parallel_state as ps

    if not ps.model_parallel_is_initialized():
        return -1
    return ps.get_tensor_model_parallel_rank()


class _Preparado:
    """Lo que la op necesita de la capa, armado una vez (la primera llamada, que es
    en vivo: perfilado y calentamiento corren antes de capturar los grafos)."""

    def __init__(self, blk: nn.Module):
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinExperts,
        )
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_make_workspace_new,
        )
        from vllm.scalar_type import ScalarType

        assert (
            not torch.cuda.is_current_stream_capturing()
        ), "moe_q4: la capa se prepara dentro de una captura de grafo"
        re = blk.experts.routed_experts
        kern = getattr(re.quant_method, "moe_kernel", None)
        ex = getattr(getattr(kern, "impl", None), "fused_experts", None)
        if not isinstance(ex, MarlinExperts) or getattr(ex, "_lora_context", None):
            raise NotImplementedError(
                f"VLLM_Q4_ROUTER_SK=1 pide los expertos en Marlin MoE; "
                f"{blk._q4_capa} tiene {type(ex).__name__}"
            )
        w13, w2 = re.w13_weight, re.w2_weight
        assert w13.shape[0] == EXPERTOS + 1 and w2.shape[0] == EXPERTOS + 1
        ocho = ex.input_dtype is not None and ex.input_dtype.itemsize == 1
        self.lb = 4 if ocho else 3
        dev = w13.device
        workspace = getattr(re, "workspace", None)
        if workspace is None:
            workspace = marlin_make_workspace_new(dev, 4)
        # Los argumentos de _fused_marlin_moe que no dependen del paso, los mismos que
        # pasa MarlinExperts.apply.
        self.marlin = dict(
            w1=w13,
            w2=w2,
            bias1=ex.w1_bias,
            bias2=ex.w2_bias,
            w1_scale=ex.w1_scale,
            w2_scale=ex.w2_scale,
            quant_type=ScalarType.from_id(ex.quant_type_id),
            activation=blk.experts.activation,
            activation_func=ex.activation,
            input_global_scale1=ex.a1_gscale,
            input_global_scale2=ex.a2_gscale,
            global_scale1=ex.g1_alphas,
            global_scale2=ex.g2_alphas,
            g_idx1=ex.w13_g_idx,
            g_idx2=ex.w2_g_idx,
            sort_indices1=ex.w13_g_idx_sort_indices,
            sort_indices2=ex.w2_g_idx_sort_indices,
            w1_zeros=ex.w1_zp,
            w2_zeros=ex.w2_zp,
            workspace=workspace,
            input_dtype=ex.input_dtype,
            is_k_full=ex.is_k_full,
        )
        # Router y compuerta en una matriz [257, 2048]; gate y shared_expert_gate pasan
        # a ser vistas de ella (no se duplica).
        g, sg = blk.gate.weight, blk.shared_expert_gate.weight
        assert g.dtype == torch.bfloat16 and tuple(g.shape) == (EXPERTOS, HS)
        assert sg.dtype == torch.bfloat16 and tuple(sg.shape) == (1, HS)
        self.wr = torch.cat([g.data, sg.data]).contiguous()
        g.data = self.wr[:EXPERTOS]
        sg.data = self.wr[EXPERTOS:]
        trabajo(dev)


def trabajo(dev: torch.device) -> None:
    """lg y los contadores de SK-43bf por placa, en cero; y el kernel cargado."""
    if dev.index is None:  # "cuda" a secas: la placa actual (router_sk usa el indice)
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev.index not in _trabajo:
        _trabajo[dev.index] = (
            torch.zeros(FILAS_MAX * ANCHO_LG, dtype=torch.int32, device=dev),
            torch.zeros(FILAS_MAX + 1, dtype=torch.int32, device=dev),
        )
    _kernel()


def bloque_marlin(filas: int, lb: int) -> int:
    """El bloque que elegiria fused_marlin_moe con 9 slots y 257 expertos."""
    for b in (8, 16, 32, 48, 64):
        if filas * SLOTS / (EXPERTOS + 1) / b < 0.9:
            break
    return max(b, 16) if lb == 4 else b


def router_sk(x: torch.Tensor, wr: torch.Tensor, lb: int):
    """SK-43bf: (topk_ids [T, 9], topk_w [T, 9], sorted_ids, expert_ids, npp)."""
    T = x.shape[0]
    assert 1 <= T <= FILAS_MAX
    assert x.dtype == torch.bfloat16 and x.shape[1] == HS and x.stride(1) == 1
    assert x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
    assert wr.is_contiguous() and wr.data_ptr() % 16 == 0
    lg, cuenta = _trabajo[x.device.index]
    ids = torch.empty((T, SLOTS), dtype=torch.int32, device=x.device)
    pesos = torch.empty((T, SLOTS), dtype=torch.float32, device=x.device)
    orden = torch.empty(CAP_ORDEN, dtype=torch.int32, device=x.device)
    eids = torch.empty(CAP_EID, dtype=torch.int32, device=x.device)
    npp = torch.empty(1, dtype=torch.int32, device=x.device)
    args = [x, x.stride(0), wr, lg, cuenta, ids, pesos, orden, eids, npp, lb, T]
    if T <= FILAS_SK43BFM and _router_m():  # [Q4 ROUTER M]
        _kernel_m().lanzar((33, 1), args)
        if not _visto_m:
            _visto_m.append(T)
            log.info("[Q4 ROUTER M] rango %d: primer router por SK-43bfm (%d filas)",
                     _rango(), T)
        return ids, pesos, orden, eids, npp
    _kernel().lanzar((33, (T + 3) // 4), args)
    return ids, pesos, orden, eids, npp


def router_had_sk(
    x: torch.Tensor,
    signos_bits: torch.Tensor,
    gscale: torch.Tensor,
    wr: torch.Tensor,
    lb: int,
):
    """SK-43bfr fusionado (1..6 filas): FWHT+Q8 (SK-42bfr) + router (SK-43bfm) en 1 lanzamiento.
    Devuelve (q [T, 2048] i8, esc [T, 1] f32, topk_ids, topk_w, sorted_ids, expert_ids, npp)."""
    T = x.shape[0]
    assert 1 <= T <= FILAS_SK43BFR
    assert x.dtype == torch.bfloat16 and x.shape[1] == HS and x.stride(1) == 1
    assert x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
    assert wr.is_contiguous() and wr.data_ptr() % 16 == 0
    lg, cuenta = _trabajo[x.device.index]
    q = torch.empty((T, HS), dtype=torch.int8, device=x.device)
    esc = torch.empty((T, 1), dtype=torch.float32, device=x.device)
    ids = torch.empty((T, SLOTS), dtype=torch.int32, device=x.device)
    pesos = torch.empty((T, SLOTS), dtype=torch.float32, device=x.device)
    orden = torch.empty(CAP_ORDEN, dtype=torch.int32, device=x.device)
    eids = torch.empty(CAP_EID, dtype=torch.int32, device=x.device)
    npp = torch.empty(1, dtype=torch.int32, device=x.device)
    _kernel_f().lanzar(
        (33, 1),
        [x, x.stride(0), signos_bits, q, esc, gscale, wr, lg, cuenta,
         ids, pesos, orden, eids, npp, lb, T],
    )
    if not _visto_m:
        _visto_m.append(True)
        log.info("[Q4 ROUTER M] rango %d: primer paso SK-43bfr fusionado (T=%d)", _rango(), T)
    return q, esc, ids, pesos, orden, eids, npp


_k91: dict = {}


def _kernel_91():
    clave = torch.cuda.current_device()
    if clave not in _k91:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk91_orden.cu", "sk91_orden", warps=32)
        k.cargar()
        _k91[clave] = k
    return _k91[clave]


def capacidad_sk91(T: int, bloque: int) -> tuple[int, int]:
    """(largo de sorted_ids, de expert_ids) para cualquier ruteo (como sk91_emu)."""
    orden = T * SLOTS + (EXPERTOS + 1) * (bloque - 1)
    return orden, -(-orden // bloque)


# SK-91 probado en la placa hasta este largo (test_sk91.py); la carga corta si
# max_num_batched_tokens lo pasa.
FILAS_MAX_SK91 = 8192
BLOQUES_SK91 = (8, 16, 32, 48, 64)


def forma_sk91(i8: torch.Tensor, bloque: int) -> str | None:
    """Por que SK-91 no puede ordenar ``i8`` con ``bloque``, o None (solo forma, sin
    sincronizar: los ids fuera de 0..255 los saltea el kernel)."""
    if i8.dim() != 2 or i8.shape[1] != TOPK:
        return f"ids de forma {tuple(i8.shape)}, se esperaba [T, {TOPK}]"
    if i8.dtype != torch.int32 or not i8.is_contiguous() or not i8.is_cuda:
        return f"ids {i8.dtype}, contiguos={i8.is_contiguous()}, en {i8.device}"
    if not 1 <= i8.shape[0] <= FILAS_MAX_SK91:
        return f"T={i8.shape[0]} fuera de 1..{FILAS_MAX_SK91} (lo probado)"
    if bloque not in BLOQUES_SK91:
        return f"bloque {bloque} no es uno de {BLOQUES_SK91}"
    return None


def orden_sk91(i8: torch.Tensor, bloque: int):
    """SK-91: (sorted_ids, expert_ids, npp) de los 8 expertos de
    cada fila (el compartido lo pone el kernel), cada experto en orden creciente de
    indice plano. Lo que lee Marlin es [0, npp) y [0, npp / bloque)."""
    motivo = forma_sk91(i8, bloque)
    if motivo is not None:
        raise ValueError(f"[SK-91] {motivo}")
    T = i8.shape[0]
    n_orden, n_eids = capacidad_sk91(T, bloque)
    orden = torch.empty(n_orden, dtype=torch.int32, device=i8.device)
    eids = torch.empty(n_eids, dtype=torch.int32, device=i8.device)
    npp = torch.empty(1, dtype=torch.int32, device=i8.device)
    inv = -(-(1 << 32) // bloque)
    _kernel_91().lanzar((1, 1), [i8, orden, eids, npp, T, bloque, -(-T // bloque),
                                 ctypes.c_uint32(inv)])
    return orden, eids, npp


def al_cargar_91() -> None:
    """Con el MoE propio del Qwen4 (VLLM_Q4_ROUTER_SK): carga SK-91 al cargar el modelo.
    Si no compila o la tanda pasa lo probado, la carga falla: no hay repliegue a
    moe_align_block_size."""
    from vllm.config import get_current_vllm_config

    tanda = get_current_vllm_config().scheduler_config.max_num_batched_tokens
    if tanda > FILAS_MAX_SK91:
        raise ValueError(f"[Q4 MoE orden] max_num_batched_tokens={tanda} pasa el "
                         f"largo probado de SK-91 ({FILAS_MAX_SK91}, test_sk91.py)")
    _kernel_91()
    log.info("[Q4 MoE orden] rango %d: SK-91 para el orden por experto con mas de "
             "%d filas", _rango(), FILAS_SK43BF)


def router_fork(x: torch.Tensor, wr: torch.Tensor, bloque: int):
    """Con mas de 16 filas: cuBLAS + topk_softmax y el orden por experto de SK-91
    (determinista). El Qwen4 no usa moe_align_block_size de vLLM (atomicAdd: el orden
    dentro de cada experto cambia de una pasada a otra; DECISIONES fila 41)."""
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        fused_topk,
    )

    lg = F.linear(x, wr)
    p8, i8, _ = fused_topk(x, lg[:, :EXPERTOS].contiguous(), TOPK, True)
    ids = torch.cat([i8, torch.full_like(i8[:, :1], EXPERTOS)], dim=1)
    pesos = torch.cat([p8, torch.sigmoid(lg[:, EXPERTOS:].float())], dim=1)
    orden, eids, npp = orden_sk91(i8, bloque)
    return ids, pesos, orden, eids, npp


def moe_nucleo(x: torch.Tensor, wr: torch.Tensor, marlin: dict, lb: int):
    """Router (SK-43bf o router_fork segun T), los dos Marlin MoE con 9 slots y la suma.
    ``marlin``: los argumentos fijos de _fused_marlin_moe (ver _Preparado)."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        _fused_marlin_moe,
    )

    T = x.shape[0]
    y = x.new_empty((T, HS))
    if T == 0:
        return y
    bloque = bloque_marlin(T, lb)
    if T <= FILAS_SK43BF:
        assert bloque == 1 << lb, (T, bloque)
        ids, pesos, orden, eids, npp = router_sk(x, wr, lb)
    else:
        ids, pesos, orden, eids, npp = router_fork(x, wr, bloque)
    salida = _fused_marlin_moe(
        hidden_states=x,
        topk_weights=pesos,
        num_topk=SLOTS,
        apply_router_weight_on_input=False,
        expert_map=None,
        block_size_m=bloque,
        sorted_token_ids=orden,
        expert_ids=eids,
        num_tokens_post_padded=npp,
        topk_ids=ids,
        **marlin,
    )
    ops.moe_sum(salida.view(T, SLOTS, HS), y)
    return y


def moe_cuda(x: torch.Tensor, capa: str) -> torch.Tensor:
    blk = _capas[capa]
    if blk._q4 is None:
        blk._q4 = _Preparado(blk)
    p = blk._q4
    return moe_nucleo(x, p.wr, p.marlin, p.lb)


@torch.library.custom_op("idiotsavant::q4_moe", mutates_args=())
def moe_op(x: torch.Tensor, capa: str) -> torch.Tensor:
    """Salida del MoE de la capa ``capa`` (ruteados + compartido) [T, 2048] bf16, sin
    el all-reduce de TP."""
    return moe_cuda(x, capa)


@moe_op.register_fake
def _moe_fake(x, capa):
    return x.new_empty((x.shape[0], HS))


def suma_afuera(blk: nn.Module) -> bool:
    """True si la suma entre placas la hace el decoder (VLLM_Q4_AR_MOE_I8:
    ar_q4.preparar puso ``skip_final_all_reduce`` y el decoder pasa la salida por
    ``vllm::idiotsavant_q4_ar_moe``); entonces adelante devuelve la parte sin sumar."""
    cfg = getattr(blk.experts, "moe_config", None)
    return bool(getattr(cfg, "skip_final_all_reduce", False))


def adelante(blk: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import tensor_model_parallel_all_reduce

    forma = hidden_states.shape
    y = torch.ops.idiotsavant.q4_moe(hidden_states.view(-1, HS), blk._q4_capa)
    if blk.tp_size > 1 and not suma_afuera(blk):
        y = tensor_model_parallel_all_reduce(y)
    return y.view(forma)
