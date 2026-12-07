# SPDX-License-Identifier: Apache-2.0
"""El GDN del Qwen4 en decode sin rellenos (``VLLM_Q4_GDN_SIN_CEROS=1``) y en un solo
kernel (``VLLM_Q4_GDN_SK70=1``, SK-70). Los dos piden ``VLLM_Q4_GEMM_JUNTAS=1``: viven
en ``Qwen4GDNJuntas`` (gdn_juntas.py), que es solo del Qwen4.

Por capa GDN y paso de decode (un token, sin especular), entre el Marlin de in_proj y el
de out_proj corrian cinco lanzamientos:

    triton_poi_fused_zeros   torch.zeros de core_attn_out en el forward compilado
    FillFunctor              el zero_ de PN163 (gdn_salida.preparar_salida)
    _causal_conv1d_update_kernel, fused_recurrent_..._packed_decode_kernel,
    layer_norm_fwd_kernel    conv, recurrencia y norma con compuerta (Triton)

Ninguno de los dos rellenos hace falta: la recurrencia y la norma escriben todas las
filas reales, y las de relleno del grafo salen de un buffer persistente que nace en cero
y solo escriben kernels (el argumento de PN163).

- ``SIN_CEROS``: los mismos tres kernels Triton, llamados con los mismos argumentos;
  sin los dos rellenos. Bit a bit igual (5 -> 3 lanzamientos).
- ``SK70`` (implica el anterior): conv + recurrencia + norma en sk70_gdn_decode1.cu
  (5 -> 1). No es bit a bit: otras funciones de exp y 1/sqrt, otro orden de sumas y la
  conv con productos en fp32; la emulacion y la cota contra la cuenta en fp64 estan en
  tests/idiotsavant/test_sk70_emu.py y la placa en test_sk70.py.

Fuera de decode (prefill, mezcla, especulativo, sin metadatos) se va por el camino de
siempre, con su relleno. Lo que se prepara al cargar: -exp(A_log), dt_bias y el peso de
la norma en fp32, el kernel cargado, el buffer de salida y el intermedio y el contador
de SK-70 (que nace en cero y el kernel deja en cero).
"""

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import (
    LayerNameType,
    _resolve_layer_name,
    direct_register_custom_op,
)

log = init_logger(__name__)

NMAX = 16  # tokens por lanzamiento de SK-70 (decode con --max-num-seqs chico)
H, NV, KD, VD, ANCHO = 8, 16, 128, 128, 4
DIM = 2 * H * KD + NV * VD
EPS = 1e-6

_por_placa: dict = {}


def _placa(dev: torch.device, sk70: bool, filas: int) -> dict:
    """Buffers por placa (los comparten las 30 capas: se usan una tras otra)."""
    clave = dev.index
    if clave not in _por_placa:
        d = {"sal": torch.zeros(filas, NV, VD, dtype=torch.bfloat16, device=dev)}
        if sk70:
            from vllm.idiotsavant.kernels.ptx_lab import Kernel

            k = Kernel("sk70_gdn_decode1.cu", "sk70_gdn_decode1", warps=8)
            k.cargar()
            d["k"] = k
            d["o32"] = torch.zeros(NMAX, NV, VD, dtype=torch.float32, device=dev)
            d["cnt"] = torch.zeros(NMAX, H, dtype=torch.int32, device=dev)
        _por_placa[clave] = d
    return _por_placa[clave]


OP = "vllm::qwen4_gdn_decode"


def sumar_op_de_corte(cc) -> None:
    """Con VLLM_Q4_GDN_SIN_CEROS o VLLM_Q4_GDN_SK70, ``OP`` entra en los ops de
    atencion de ESTA CompilationConfig (atributo de la instancia que tapa el de la
    clase; set_splitting_ops_for_v1 lo copia a splitting_ops). El op decide en Python
    por los metadatos del paso: no puede quedar dentro de un grafo por tramos.
    Apagadas, no toca nada: ni la lista de la clase ni la huella."""
    from vllm import envs

    if not (envs.VLLM_Q4_GDN_SIN_CEROS or envs.VLLM_Q4_GDN_SK70):
        return
    if OP not in cc._attention_ops:
        cc._attention_ops = [*cc._attention_ops, OP]
    if cc.splitting_ops and OP not in cc.splitting_ops:  # [] = sin cortes: se respeta
        cc.splitting_ops.append(OP)


def motivo_geometria(capa) -> str | None:
    """Por que SK-70 no sirve para esta capa (None si sirve)."""
    tp = capa.tp_size
    if (capa.num_k_heads // tp, capa.num_v_heads // tp) != (H, NV):
        return f"cabezas por placa {capa.num_k_heads // tp}/{capa.num_v_heads // tp}"
    if (capa.head_k_dim, capa.head_v_dim) != (KD, VD):
        return f"dimensiones de cabeza {capa.head_k_dim}/{capa.head_v_dim}"
    w = capa.conv1d.weight
    if tuple(w.shape) != (DIM, 1, ANCHO) or w.dtype != torch.bfloat16:
        return f"peso de la conv {tuple(w.shape)} {w.dtype}"
    if capa.conv1d.bias is not None or capa.activation != "silu":
        return "conv con sesgo o sin silu"
    n = capa.norm
    if (n.activation, n.norm_before_gate, n.group_size, n.bias) != (
            "sigmoid", True, None, None):
        return f"norma {n.activation} {n.norm_before_gate} {n.group_size}"
    if abs(float(capa.layer_norm_epsilon) - EPS) > 0 or abs(float(n.eps) - EPS) > 0:
        return f"eps {capa.layer_norm_epsilon}"
    if capa._q4_juntas != (2 * H * KD + 2 * NV * VD, 2 * NV):
        return f"columnas juntas {capa._q4_juntas}"
    return None


def al_cargar(modelo: torch.nn.Module) -> None:
    from vllm import envs
    from vllm.models.qwen4_exp.nvidia.gdn_juntas import Qwen4GDNJuntas

    sk70 = envs.VLLM_Q4_GDN_SK70
    if not (sk70 or envs.VLLM_Q4_GDN_SIN_CEROS):
        return
    if not envs.VLLM_Q4_GEMM_JUNTAS:
        raise ValueError("VLLM_Q4_GDN_SIN_CEROS / VLLM_Q4_GDN_SK70 piden "
                         "VLLM_Q4_GEMM_JUNTAS=1 (viven en Qwen4GDNJuntas)")
    capas = [m for m in modelo.modules() if isinstance(m, Qwen4GDNJuntas)]
    vc = modelo.vllm_config
    filas = vc.scheduler_config.max_num_batched_tokens
    # Regla: con la llave prendida, lo que el kernel no cubre es error al cargar, no
    # un repliegue en silencio. SK-70 es de 1 fila por pedido y sin especular.
    if sk70 and getattr(vc, "speculative_config", None) is not None:
        raise ValueError("VLLM_Q4_GDN_SK70=1 es de 1 fila por pedido: con "
                         "decodificacion especulativa hace falta SK-71 (sin cablear)")
    if sk70 and vc.scheduler_config.max_num_seqs > NMAX:
        raise ValueError(f"VLLM_Q4_GDN_SK70=1 admite hasta {NMAX} pedidos por paso "
                         f"(--max-num-seqs {vc.scheduler_config.max_num_seqs})")
    n70 = 0
    sueltas = [c for c in capas if c._q4_juntas is None]
    capas = [c for c in capas if c._q4_juntas is not None]
    if sueltas:  # sin juntar (pesos sin Marlin): siguen por el camino de siempre
        log.warning("VLLM_Q4_GDN_SIN_CEROS/SK70 pero %d capas GDN sin juntar van por "
                    "el camino de siempre (la primera: %s)", len(sueltas),
                    sueltas[0].prefix)
    for c in capas:
        if sk70:
            motivo = motivo_geometria(c)
            if motivo is not None:
                raise ValueError(f"VLLM_Q4_GDN_SK70=1 y {c.prefix} no sirve: {motivo}")
            # preparacion al cargar: nada de esto se hace por token
            c._q4_sk70_par = (
                (-torch.exp(c.A_log.detach().double())).float().contiguous(),
                c.dt_bias.detach().float().contiguous(),
                c.norm.weight.detach().float().contiguous(),
                c.conv1d.weight.detach().view(DIM, ANCHO).contiguous(),
            )
            n70 += 1
        d = _placa(c.A_log.device, sk70, filas)
        c._q4_gdn_sal = d["sal"]
        c._q4_gdn_placa = d
    log.info("[SK-70] GDN decode: %d capas sin rellenos, %d por sk70_gdn_decode1, %d "
             "sin juntar por el camino de siempre (buffer de salida de %d filas)",
             len(capas), n70, len(sueltas), filas)


def _decode_simple(md) -> bool:
    return (md.spec_sequence_masks is None and md.num_prefills == 0
            and md.num_decodes > 0)


def lanzar_sk70(capa, juntas, md, core_attn_out) -> bool:
    """SK-70 sobre las filas reales; error si el paso de decode no le sirve."""
    n = md.num_actual_tokens
    if n > NMAX:
        raise RuntimeError(f"VLLM_Q4_GDN_SK70=1 pero {capa.prefix}: {n} tokens en un "
                           f"paso de decode (> {NMAX})")
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    cs = capa.kv_cache[0] if is_conv_state_dim_first() else capa.kv_cache[0].transpose(
        -1, -2)
    st = capa.kv_cache[1]
    sidx = md.non_spec_state_indices_tensor
    if (tuple(cs.shape[1:]) != (DIM, ANCHO - 1) or cs.dtype != torch.bfloat16
            or st.dtype != torch.float32 or tuple(st.shape[1:]) != (NV, VD, KD)
            or st.stride()[1:] != (VD * KD, KD, 1) or sidx.dtype != torch.int32
            or juntas.stride(-1) != 1):
        raise RuntimeError(f"VLLM_Q4_GDN_SK70=1 pero {capa.prefix}: formas del estado "
                           f"{tuple(cs.shape)} {cs.dtype} {tuple(st.shape)} {st.dtype} "
                           f"{sidx.dtype}")
    nega, dtb, nw, cw = capa._q4_sk70_par
    d = capa._q4_gdn_placa
    n0 = capa._q4_juntas[0]
    d["k"].lanzar((H, 8, n), [
        juntas, juntas[:, n0:], juntas.stride(0), cw, cs, cs.stride(0), cs.stride(1),
        cs.stride(2), st, st.stride(0), sidx, nega, dtb, nw, d["o32"], d["cnt"],
        core_attn_out,
    ])
    return True


def gdn_decode_q4(juntas: torch.Tensor, core_attn_out: torch.Tensor, capa) -> None:
    """Cuerpo del op: conv + recurrencia + norma de una capa, escribe core_attn_out."""
    from vllm.forward_context import get_forward_context

    n0, nba = capa._q4_juntas
    mixed_qkvz, ba = juntas[..., :n0], juntas[..., n0:n0 + nba]
    md_raw = get_forward_context().attn_metadata
    md = md_raw.get(capa.prefix) if isinstance(md_raw, dict) else None
    if md is not None and _decode_simple(md):
        if getattr(capa, "_q4_sk70_par", None) is not None and lanzar_sk70(
                capa, juntas, md, core_attn_out):
            return
        if capa.enable_packed_recurrent_decode:
            # Lo mismo que _forward_core_fused_norm en este paso, sin el zero_ de PN163
            qkv_size = (capa.key_dim * 2 + capa.value_dim) // capa.tp_size
            mixed_qkv, gate = mixed_qkvz.split(
                [qkv_size, capa.value_dim // capa.tp_size], dim=-1)
            gate = gate.reshape(gate.size(0), -1, capa.head_v_dim)
            b, a = capa.split_ba(ba)
            capa._forward_core_decode_non_spec(
                mixed_qkv=mixed_qkv, b=b.contiguous(), a=a.contiguous(),
                core_attn_out=core_attn_out, attn_metadata=md)
            m = md.num_actual_tokens
            capa._rms_norm_gated_cuda(core_attn_out[:m], gate[:m], core_attn_out[:m])
            return
    core_attn_out.zero_()
    capa._forward_core_fused_norm_packed(
        mixed_qkvz=mixed_qkvz, ba=ba, core_attn_out=core_attn_out)


def _op(juntas: torch.Tensor, core_attn_out: torch.Tensor,
        layer_name: LayerNameType) -> None:
    from vllm.forward_context import get_forward_context

    capa = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    gdn_decode_q4(juntas, core_attn_out, capa)


def _op_fake(juntas: torch.Tensor, core_attn_out: torch.Tensor,
             layer_name: LayerNameType) -> None:
    return


direct_register_custom_op(
    op_name="qwen4_gdn_decode",
    op_func=_op,
    mutates_args=["core_attn_out"],
    fake_impl=_op_fake,
)
