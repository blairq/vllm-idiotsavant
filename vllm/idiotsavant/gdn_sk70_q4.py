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

- ``SK71`` (implica SIN_CEROS, excluye SK70): sk71_gdn_verif.cu con 1 a 8 filas por
  pedido: el decode (T = 1) y la verificacion de los K borradores de DFlash2 en cadena
  (T = K + 1), con el rollback por cinta adentro. La cinta es el buffer de PN122 de la
  capa (``_g122_cinta``, misma forma) con la fila de SK-71 (k~ | v | e | beta): con la
  llave, los pasos especulativos de las capas juntadas van todos por SK-71 y PN122 no
  escribe ni lee esa cinta. Lo que SK-71 no cubre es error (al cargar si se sabe: mas
  de 8 filas, arbol, cache de prefijos en modo align, mas de un pedido especulando,
  PN122 apagado; en el paso: mezcla de prefill y especulativo, L != K + 3, varios
  pedidos con T distinto de K + 1). Un pedido solo puede traer de 1 a K + 1 filas: el
  decode sin borradores que PN122 manda por el camino especulativo y los borradores
  recortados.

  Con ``VLLM_Q4_GDN_SK71_Q8=1`` (apagada: medido, con T = 8 el paso [5] en un
  solo bloque cuesta 30 us contra 4,7 de SK-42bf) y out_proj W4A8, SK-71 escribe
  ademas su entrada int8 rotada
  (la cuenta de SK-42bf, bit a bit, paso [5] del kernel) y out_proj la consume sin
  lanzar SK-42bf (op ``qwen4_gdn_decode_q8``, ``out_proj_q8``); el decode de 1 fila
  va entonces por SK-71 (SK-70 no lo hace). Los numeros no cambian: misma salida bf16,
  misma rotacion. En prefill el op corre SK-42bf sobre la salida de siempre.

Con ``VLLM_Q4_GDN_SUELTA_SK71=1`` (la piden las hojas del arbol, DECISIONES 82) la capa
GDN que no se junta (con A8, la 0 de un rango: su in_proj_ba tiene otra escala global)
va igual que las juntadas: su forward arma [qkvz | ba] con las salidas de sus dos
proyecciones (los mismos bits de cada una) y entra al mismo op. Apagada, esa capa sigue
por el camino de siempre (Triton y la cinta de PN122), que no sabe del arbol.

Fuera de decode (prefill, mezcla sin especular, sin metadatos) se va por el camino de
siempre, con su relleno. Lo que se prepara al cargar: -exp(A_log), dt_bias y el peso de
la norma en fp32, el kernel cargado, el buffer de salida y el intermedio y el contador
de SK-70 (que nace en cero y el kernel deja en cero).
"""

import ctypes
import os

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import (
    LayerNameType,
    _resolve_layer_name,
    direct_register_custom_op,
)

log = init_logger(__name__)

NMAX = 16  # tokens por lanzamiento de SK-70 (decode con --max-num-seqs chico)
TMAX = 8  # filas por pedido de SK-71
H, NV, KD, VD, ANCHO = 8, 16, 128, 128, 4
DIM = 2 * H * KD + NV * VD
EPS = 1e-6

_por_placa: dict = {}


def _placa(dev: torch.device, sk70: bool, filas: int, pedidos: int = 0) -> dict:
    """Buffers por placa (los comparten las 30 capas: se usan una tras otra).
    ``pedidos`` > 0: los de SK-71 para ese maximo de pedidos por paso."""
    clave = dev.index
    if clave not in _por_placa:
        d = {"sal": torch.zeros(filas, NV, VD, dtype=torch.bfloat16, device=dev)}
        if pedidos:
            from vllm.idiotsavant.kernels.ptx_lab import Kernel

            k = Kernel("sk71_gdn_verif.cu", "sk71_gdn_verif", warps=8)
            k.cargar()
            d["k"], d["pedidos"] = k, pedidos
            # [SK-103, VLLM_Q4_TOPK_SK] antes del arbol: sus tiempos lo envuelven
            from vllm.idiotsavant import topk_sk103_q4

            topk_sk103_q4.instalar()
            # [arbol del Qwen4, VLLM_Q4_ARBOL] SK-97 (copia de SK-71) con padres y
            # camino por fila del lote; sin la opcion no se carga
            from vllm.idiotsavant import arbol_q4

            d["arbol"] = arbol_q4.reservar(pedidos, dev, filas)
            if d["arbol"] is not None:
                k97 = Kernel("sk97_gdn_arbol.cu", "sk97_gdn_arbol", warps=8)
                k97.cargar()
                d["k97"] = k97
                from vllm.idiotsavant import arbol_runner_q4

                arbol_runner_q4.instalar()
            # T = 1 va por el cuerpo de SK-70 (mas rapido; misma cuenta, mismos bits)
            k70 = Kernel("sk70_gdn_decode1.cu", "sk70_gdn_decode1", warps=8)
            k70.cargar()
            d["k70"] = k70
            d["o32_70"] = torch.zeros(NMAX, NV, VD, dtype=torch.float32, device=dev)
            d["cnt70"] = torch.zeros(NMAX, H, dtype=torch.int32, device=dev)
            # [5] entrada int8 rotada de out_proj (solo las capas con out_proj A8)
            d["q8"] = torch.zeros(filas, NV * VD, dtype=torch.int8, device=dev)
            d["esc8"] = torch.zeros(filas, 1, dtype=torch.float32, device=dev)
            d["cnt2"] = torch.zeros(pedidos, dtype=torch.int32, device=dev)
            d["o32"] = torch.zeros(pedidos * TMAX, NV, VD, dtype=torch.float32,
                                   device=dev)
            d["cnt"] = torch.zeros(pedidos, H, dtype=torch.int32, device=dev)
            # sin especular: nacc = 1 y el slot no se lee (cinta sin filas)
            d["unos"] = torch.ones(pedidos, dtype=torch.int32, device=dev)
            # Buffers reutilizables por placa para pasos mixtos (_mixto_sk71): evita
            # allocations temporales por cada una de las 29 capas.
            d["mix_juntas"] = torch.empty(
                filas, 2 * H * KD + 2 * NV * VD + 2 * NV, dtype=torch.bfloat16, device=dev
            )
            d["mix_out_spec"] = torch.empty(
                pedidos * TMAX, NV, VD, dtype=torch.bfloat16, device=dev
            )
            d["mix_out_ns"] = torch.empty(
                filas, NV, VD, dtype=torch.bfloat16, device=dev
            )
        elif sk70:
            from vllm.idiotsavant.kernels.ptx_lab import Kernel

            k = Kernel("sk70_gdn_decode1.cu", "sk70_gdn_decode1", warps=8)
            k.cargar()
            d["k"] = k
            d["o32"] = torch.zeros(NMAX, NV, VD, dtype=torch.float32, device=dev)
            d["cnt"] = torch.zeros(NMAX, H, dtype=torch.int32, device=dev)
        _por_placa[clave] = d
    return _por_placa[clave]


OP = "vllm::qwen4_gdn_decode"
OP_Q8 = "vllm::qwen4_gdn_decode_q8"


def sumar_op_de_corte(cc) -> None:
    """Con VLLM_Q4_GDN_SIN_CEROS o VLLM_Q4_GDN_SK70, ``OP`` entra en los ops de
    atencion de ESTA CompilationConfig (atributo de la instancia que tapa el de la
    clase; set_splitting_ops_for_v1 lo copia a splitting_ops). El op decide en Python
    por los metadatos del paso: no puede quedar dentro de un grafo por tramos.
    Apagadas, no toca nada: ni la lista de la clase ni la huella."""
    from vllm import envs

    if not (envs.VLLM_Q4_GDN_SIN_CEROS or envs.VLLM_Q4_GDN_SK70
            or envs.VLLM_Q4_GDN_SK71):
        return
    q8 = envs.VLLM_Q4_GDN_SK71 and envs.VLLM_Q4_GDN_SK71_Q8
    ops = [OP, OP_Q8] if q8 else [OP]
    nuevos = [o for o in ops if o not in cc._attention_ops]
    if nuevos:
        cc._attention_ops = [*cc._attention_ops, *nuevos]
    for o in ops:
        if cc.splitting_ops and o not in cc.splitting_ops:  # [] = sin cortes
            cc.splitting_ops.append(o)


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

    sk70, sk71 = envs.VLLM_Q4_GDN_SK70, envs.VLLM_Q4_GDN_SK71
    if not (sk70 or sk71 or envs.VLLM_Q4_GDN_SIN_CEROS):
        return
    if sk70 and sk71:
        raise ValueError("VLLM_Q4_GDN_SK70=1 y VLLM_Q4_GDN_SK71=1: una sola (SK-71 "
                         "cubre tambien el decode de 1 fila)")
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
    t71 = motivo71 = None
    if sk71:
        t71, motivo71 = filas_sk71(vc)
        if motivo71 is not None:
            raise ValueError(f"VLLM_Q4_GDN_SK71=1 no se puede usar: {motivo71}")
    n70 = n71 = nq8 = 0
    sueltas = [c for c in capas if c._q4_juntas is None]
    por71 = preparar_sueltas(modelo, capas, sueltas, sk71)
    if por71:
        sueltas = []
    capas = [c for c in capas if c._q4_juntas is not None]
    if sueltas:  # sin juntar (pesos sin Marlin): siguen por el camino de siempre
        log.warning("VLLM_Q4_GDN_SIN_CEROS/SK70 pero %d capas GDN sin juntar van por "
                    "el camino de siempre (la primera: %s)", len(sueltas),
                    sueltas[0].prefix)
    for c in capas:
        if sk70 or sk71:
            motivo = motivo_geometria(c)
            if motivo is None and not c.enable_fused_gdn_decode:
                motivo = "gdn_decode_kernel no es cuda: el forward no pasa por el op"
            if motivo is not None:
                nombre = "VLLM_Q4_GDN_SK70" if sk70 else "VLLM_Q4_GDN_SK71"
                raise ValueError(f"{nombre}=1 y {c.prefix} no sirve: {motivo}")
            # preparacion al cargar: nada de esto se hace por token
            c._q4_sk70_par = (
                (-torch.exp(c.A_log.detach().double())).float().contiguous(),
                c.dt_bias.detach().float().contiguous(),
                c.norm.weight.detach().float().contiguous(),
                c.conv1d.weight.detach().view(DIM, ANCHO).contiguous(),
            )
            if sk71:
                c._q4_sk71 = t71
                n71 += 1
            else:
                n70 += 1
        d = _placa(c.A_log.device, sk70, filas,
                   vc.scheduler_config.max_num_seqs if sk71 else 0)
        c._q4_gdn_sal = d["sal"]
        c._q4_gdn_placa = d
        if (sk71 and envs.VLLM_Q4_GDN_SK71_Q8
                and getattr(c.out_proj, "_q4a8_signos", None) is not None):
            if not getattr(c.out_proj, "reduce_results", True) or getattr(
                    c.out_proj, "bias", None) is not None:
                raise ValueError(f"VLLM_Q4_GDN_SK71=1 y {c.prefix}.out_proj A8 con "
                                 "sesgo o sin reduccion: out_proj_q8 no lo cubre")
            c._q4_gdn_q8, c._q4_gdn_esc8 = d["q8"], d["esc8"]
            nq8 += 1
    log.info("[SK-70] GDN decode: %d capas sin rellenos, %d por sk70_gdn_decode1, %d "
             "sin juntar por el camino de siempre (buffer de salida de %d filas)",
             len(capas), n70, len(sueltas), filas)
    if sk71:
        log.info("[SK-71] GDN: %d capas por sk71_gdn_verif con %d filas por pedido, %d "
                 "sin juntar por el camino de siempre, %d con la entrada int8 de "
                 "out_proj",
                 n71, t71, len(sueltas), nq8)
        if envs.VLLM_Q4_GDN_SUELTA_SK71:
            log.info("[SK-71] GDN sin juntar por SK-71/97: %d capas, [qkvz | ba] de "
                     "sus dos proyecciones (VLLM_Q4_GDN_SUELTA_SK71)", por71)


def hojas_pedidas() -> bool:
    """El arbol del Qwen4 con hojas (``VLLM_Q4_ARBOL_HOJAS``, arbol_runner_q4.HOJAS, o
    la forma elegida en la placa, ``VLLM_Q4_ARBOL_FORMA``)."""
    return (bool(os.environ.get("VLLM_Q4_ARBOL_HOJAS", "").strip(", "))
            or os.environ.get("VLLM_Q4_ARBOL_FORMA", "0") == "1")


def motivo_suelta(capa) -> str | None:
    """Por que una capa GDN sin juntar no puede armar [qkvz | ba] (None si puede)."""
    if capa.in_proj_ba is None:
        return "sin in_proj_ba (PN155)"
    if capa.gqa_interleaved_layout:
        return "layout de Qwen3-Next (gqa intercalado)"
    if capa.disable_tp_for_ba_proj and capa.tp_size > 1:
        return "in_proj_ba replicado (disable_tp_for_ba_proj)"
    n = (capa.in_proj_qkvz.output_size_per_partition,
         capa.in_proj_ba.output_size_per_partition)
    if n != (2 * H * KD + 2 * NV * VD, 2 * NV):
        return f"columnas {n}"
    return None


def preparar_sueltas(modelo, capas: list, sueltas: list, sk71: bool) -> int:
    """``VLLM_Q4_GDN_SUELTA_SK71``: cada capa GDN sin juntar queda con ``_q4_juntas``
    (columnas de qkvz y de ba) y ``_q4_suelta``; su forward arma [qkvz | ba] con
    ``juntas_suelta`` y sigue como las juntadas (SK-71/97 en decode y verificacion,
    el camino de siempre en prefill). Las hojas del arbol la piden: con hojas, una
    capa GDN fuera de SK-71/97 calcula sus hojas como continuacion de la cadena.
    Devuelve cuantas capas prepara; lo que no se puede es error al cargar."""
    from vllm import envs
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    suelta = envs.VLLM_Q4_GDN_SUELTA_SK71
    if hojas_pedidas() and not suelta:
        raise ValueError("VLLM_Q4_ARBOL_HOJAS pide VLLM_Q4_GDN_SUELTA_SK71=1: con "
                         "hojas toda capa GDN va por SK-71/97 (DECISIONES 82)")
    if not suelta:
        return 0
    if not sk71:
        raise ValueError("VLLM_Q4_GDN_SUELTA_SK71=1 pide VLLM_Q4_GDN_SK71=1")
    gdn = [m for m in modelo.modules() if isinstance(m, QwenGatedDeltaNetAttention)]
    if len(gdn) != len(capas):
        raise ValueError(f"VLLM_Q4_GDN_SUELTA_SK71=1 pero {len(gdn) - len(capas)} "
                         "capas GDN no son Qwen4GDNJuntas: quedarian fuera de SK-71/97")
    for c in sueltas:
        motivo = motivo_suelta(c)
        if motivo is not None:
            raise ValueError(f"VLLM_Q4_GDN_SUELTA_SK71=1 y {c.prefix} (sin juntar) no "
                             f"puede ir por SK-71/97: {motivo}")
        c._q4_juntas = (2 * H * KD + 2 * NV * VD, 2 * NV)
        c._q4_suelta = True
    return len(sueltas)


def juntas_suelta(qkvz: torch.Tensor, ba: torch.Tensor) -> torch.Tensor:
    """[qkvz | ba] de una capa sin juntar: las salidas de sus dos proyecciones, tal
    cual, en una fila contigua (sin las columnas de ceros del Marlin juntado, que
    ningun kernel lee: SK-71/97 reciben el paso de fila y el puntero de ba)."""
    if qkvz.shape[-1] != 2 * H * KD + 2 * NV * VD or ba.shape[-1] != 2 * NV:
        raise RuntimeError(f"VLLM_Q4_GDN_SUELTA_SK71: columnas {qkvz.shape[-1]} y "
                           f"{ba.shape[-1]}")
    return torch.cat((qkvz, ba), dim=-1)


def filas_sk71(vc) -> tuple[int, str | None]:
    """Filas por pedido de SK-71 en este servidor y, si no se puede usar, por que."""
    spec = getattr(vc, "speculative_config", None)
    k = spec.num_speculative_tokens if spec is not None else 0
    t = k + 1
    if t > TMAX:
        return t, f"{t} filas por pedido (num_speculative_tokens {k}; tope {TMAX})"
    seqs = vc.scheduler_config.max_num_seqs
    if seqs * t > 64 * 1024:
        return t, f"--max-num-seqs {seqs}"
    if spec is None:
        return t, None
    from vllm.idiotsavant import gdn_cinta as _g122

    if not _g122.activo() or _g122.sync_bits() & 512:
        return t, "PN122 apagado (SK-71 usa sus slots y su buffer de cinta)"
    if _g122.arbol():
        return t, "borrador en arbol (etapa 2, sin cablear)"
    return t, None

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


_vistos71: set = set()


def _spec_puro(md) -> bool:
    return (md.num_spec_decodes > 0 and md.num_prefills == 0 and md.num_decodes == 0)


def _mal71(capa, motivo: str) -> RuntimeError:
    return RuntimeError(f"VLLM_Q4_GDN_SK71=1 pero {capa.prefix}: {motivo}")


def _kernel_verif(d: dict, spec: bool) -> tuple:
    """(kernel, camino, padre) de la verificacion: SK-97 con los buffers del arbol
    solo con VLLM_Q4_ARBOL y en verificacion; si no, SK-71 con NULL (la cadena)."""
    a = d.get("arbol")
    if a is None or not spec:
        return d["k"], ctypes.c_uint64(0), ctypes.c_uint64(0)
    return d["k97"], a.camino, a.padre


def lanzar_sk71(capa, juntas, md, core_attn_out, spec: bool, q8=None) -> None:
    """La familia SK-71 sobre los pedidos del paso: decode (T = 1, por el cuerpo de
    SK-70 si son a lo sumo NMAX pedidos) o verificacion (T = K + 1, sk71_gdn_verif).
    Con T = 1 las dos dejan lo mismo: el estado tras la fila, la conv en las columnas
    0..2 ([ventana 1, ventana 2, x]) y la cinta sin tocar, que es lo que lee la
    verificacion siguiente con nacc = 1 (test_sk71_emu.py, alternar)."""
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    t = capa._q4_sk71
    d = capa._q4_gdn_placa
    cs = capa.kv_cache[0] if is_conv_state_dim_first() else capa.kv_cache[0].transpose(
        -1, -2)
    st = capa.kv_cache[1]
    if spec:
        n, filas = md.num_spec_decodes, md.num_spec_decode_tokens
        cu = md.spec_query_start_loc[:n + 1]
        sidx = md.spec_state_indices_tensor
        nacc, slots = md.num_accepted_tokens, md.g122_slots
        cinta = getattr(capa, "_g122_cinta", None)
        if cinta is None or slots is None or nacc is None:
            raise _mal71(capa, "paso especulativo sin cinta, slots o aceptados")
        cin_slot = cinta.stride(0)
        if tuple(cinta.shape[1:]) != (t - 1, 8 * KD + NV * VD + 2 * NV):
            raise _mal71(capa, f"cinta {tuple(cinta.shape)}")
    else:
        n, filas = md.num_decodes, md.num_decode_tokens
        cu = md.non_spec_query_start_loc
        cu = None if cu is None else cu[:n + 1]
        sidx = md.non_spec_state_indices_tensor
        nacc = slots = d["unos"]
        cinta, cin_slot = d["o32"], 0  # no se lee: nacc = 1 y T = 1
    if spec:
        # verificacion, L = t + 2: 1 a t filas por pedido (borradores completos,
        # recortados o decode sin borradores que PN122 manda por aca). El kernel
        # toma las filas de cada pedido de cu y la ventana de las columnas del
        # camino aceptado, que no pasan de nacc + 1 <= t + 1 (test_sk71_variable_rows).
        tt = filas // n if n else 0
        if cs.shape[2] != t + 2 or not (1 <= filas <= n * t):
            raise _mal71(capa, f"{n} pedidos con {filas} filas y estado de la conv de "
                               f"{cs.shape[2]} columnas: SK-71 pide L = {t + 2} y "
                               f"de 1 a {t} filas por pedido")
    else:
        # decode: 1 fila por pedido y al menos las 3 columnas de la ventana
        tt = 1
        if filas != n or cs.shape[2] < 3:
            raise _mal71(capa, f"{n} pedidos con {filas} filas y estado de la conv de "
                               f"{cs.shape[2]} columnas: SK-71 pide T = 1 y L >= 3")
    if n > d["pedidos"]:
        raise _mal71(capa, f"{n} pedidos en un paso (> {d['pedidos']})")
    if (cu is None or tuple(cs.shape[1:2]) != (DIM,) or cs.dtype != torch.bfloat16
            or st.dtype != torch.float32 or tuple(st.shape[1:]) != (NV, VD, KD)
            or st.stride()[1:] != (VD * KD, KD, 1) or sidx.dtype != torch.int32
            or cu.dtype != torch.int32 or nacc.dtype != torch.int32
            or slots.dtype != torch.int32 or juntas.stride(-1) != 1):
        raise _mal71(capa, f"formas {tuple(cs.shape)} {cs.dtype} {tuple(st.shape)} "
                           f"{st.dtype} {sidx.dtype}")
    por70 = not spec and n <= NMAX and "k70" in d and q8 is None
    if (tt, n) not in _vistos71:
        _vistos71.add((tt, n))
        log.info("[SK-71] paso de %d pedidos con T=%d filas (%s)", n, tt,
                 "verificacion" if spec else
                 "decode por sk70_gdn_decode1" if por70 else "decode")
    nega, dtb, nw, cw = capa._q4_sk70_par
    n0 = capa._q4_juntas[0]
    if por70:
        d["k70"].lanzar((H, 8, n), [
            juntas, juntas[:, n0:], juntas.stride(0), cw, cs, cs.stride(0),
            cs.stride(1), cs.stride(2), st, st.stride(0), sidx, nega, dtb, nw,
            d["o32_70"], d["cnt70"], core_attn_out,
        ])
        return
    k, camino, padre = (_kernel_verif(d, spec) if d["arbol"] is not None
                        else (d["k"], ctypes.c_uint64(0), ctypes.c_uint64(0)))
    k.lanzar((H, 8, n), [
        juntas, juntas[:, n0:], juntas.stride(0), cu, cw, cs, cs.stride(0),
        cs.stride(1), cs.stride(2), st, st.stride(0), sidx, sidx.stride(0), nacc,
        camino, padre, slots, cinta, cin_slot, nega, dtb, nw,
        d["o32"], d["cnt"], core_attn_out,
        *((ctypes.c_uint64(0),) * 5 if q8 is None else (
            capa.out_proj._q4a8_signos, q8[0], q8[1],
            capa.out_proj.input_global_scale, d["cnt2"])),
    ])


def _mixto_sk71(capa, juntas: torch.Tensor, md, core_attn_out: torch.Tensor,
                q8=None) -> None:
    """Paso mixto con SK-71: los pedidos especulativos van por sk71_gdn_verif
    (manteniendo su cinta) y la parte no especulativa (prefill y/o decode) va por
    su propio camino sobre ``non_spec_token_indx``."""
    m = md.num_actual_tokens
    spec_idx = getattr(md, "spec_token_indx", None)
    non_spec_idx = getattr(md, "non_spec_token_indx", None)
    if spec_idx is None or non_spec_idx is None:
        raise _mal71(capa, "paso mixto sin spec_token_indx o non_spec_token_indx")

    # 1. Parte especulativa -> SK-71 (incluye conv + recurrencia + cinta + norma)
    d = capa._q4_gdn_placa
    n_spec = md.num_spec_decode_tokens
    mix_j = d.get("mix_juntas")
    if mix_j is not None and n_spec <= mix_j.shape[0] and juntas.shape[1] == mix_j.shape[1]:
        juntas_spec = mix_j[:n_spec]
        torch.index_select(juntas, 0, spec_idx, out=juntas_spec)
    else:
        juntas_spec = juntas.index_select(0, spec_idx)
    mix_os = d.get("mix_out_spec")
    if mix_os is not None and n_spec <= mix_os.shape[0] and core_attn_out.dtype == mix_os.dtype:
        out_spec = mix_os[:n_spec]
    else:
        out_spec = torch.empty(
            (n_spec, NV, VD),
            dtype=core_attn_out.dtype,
            device=core_attn_out.device,
        )
    lanzar_sk71(capa, juntas_spec, md, out_spec, spec=True, q8=None)

    # 2. Parte no especulativa -> SK-71 T=1 (si solo decode) o prefill chunked
    n_ns = int(non_spec_idx.shape[0])
    if mix_j is not None and n_ns <= mix_j.shape[0] and juntas.shape[1] == mix_j.shape[1]:
        juntas_ns = mix_j[:n_ns]
        torch.index_select(juntas, 0, non_spec_idx, out=juntas_ns)
    else:
        juntas_ns = juntas.index_select(0, non_spec_idx)
    if md.num_prefills == 0 and md.num_decodes > 0:
        n_dec = md.num_decode_tokens
        mix_on = d.get("mix_out_ns")
        if mix_on is not None and n_dec <= mix_on.shape[0] and core_attn_out.dtype == mix_on.dtype:
            out_ns = mix_on[:n_dec]
        else:
            out_ns = torch.empty(
                (n_dec, NV, VD),
                dtype=core_attn_out.dtype,
                device=core_attn_out.device,
            )
        lanzar_sk71(capa, juntas_ns, md, out_ns, spec=False, q8=None)
    elif md.num_prefills > 0:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            causal_conv1d_fn,
            fused_post_conv_prep,
            fused_sigmoid_gating_delta_rule_update,
        )
        from vllm.model_executor.layers.mamba.mamba_utils import (
            is_conv_state_dim_first,
        )

        n0, nba = capa._q4_juntas
        mixed_qkvz_ns = juntas_ns[..., :n0]
        ba_ns = juntas_ns[..., n0 : n0 + nba]
        qkv_size = (capa.key_dim * 2 + capa.value_dim) // capa.tp_size
        mixed_qkv_ns, gate_flat_ns = mixed_qkvz_ns.split(
            [qkv_size, capa.value_dim // capa.tp_size], dim=-1
        )
        gate_ns = gate_flat_ns.reshape(gate_flat_ns.size(0), -1, capa.head_v_dim)
        b_ns, a_ns = capa.split_ba(ba_ns)
        conv_state = (
            capa.kv_cache[0]
            if is_conv_state_dim_first()
            else capa.kv_cache[0].transpose(-1, -2)
        )
        ssm_state = capa.kv_cache[1]
        conv_weights = capa.conv1d.weight.view(
            capa.conv1d.weight.size(0), capa.conv1d.weight.size(2)
        )
        mixed_qkv_ns = causal_conv1d_fn(
            mixed_qkv_ns.transpose(0, 1),
            conv_weights,
            capa.conv1d.bias,
            activation=capa.activation,
            conv_states=conv_state,
            has_initial_state=md.has_initial_state,
            cache_indices=md.non_spec_state_indices_tensor,
            query_start_loc=md.non_spec_query_start_loc,
            metadata=md,
        ).transpose(0, 1)
        num_dec_tok = md.num_decode_tokens
        split_ns = md.num_decodes > 0 and num_dec_tok > 0
        if split_ns:
            q_dec, k_dec, v_dec = capa.rearrange_mixed_qkv(mixed_qkv_ns[:num_dec_tok])
            out_dec, _ = fused_sigmoid_gating_delta_rule_update(
                A_log=capa.A_log,
                a=a_ns[:num_dec_tok].contiguous(),
                b=b_ns[:num_dec_tok].contiguous(),
                dt_bias=capa.dt_bias,
                q=q_dec,
                k=k_dec,
                v=v_dec,
                initial_state=ssm_state,
                inplace_final_state=True,
                cu_seqlens=md.non_spec_query_start_loc[: md.num_decodes + 1],
                ssm_state_indices=md.non_spec_state_indices_tensor,
                use_qk_l2norm_in_kernel=True,
            )
            conv_prefill = mixed_qkv_ns[num_dec_tok:]
            a_prefill = a_ns[num_dec_tok:]
            b_prefill = b_ns[num_dec_tok:]
        else:
            out_dec = None
            conv_prefill = mixed_qkv_ns
            a_prefill = a_ns
            b_prefill = b_ns
        q_ns, k_ns, v_ns, g_ns, beta_ns = fused_post_conv_prep(
            conv_output=conv_prefill,
            a=a_prefill,
            b=b_prefill,
            A_log=capa.A_log,
            dt_bias=capa.dt_bias,
            num_k_heads=capa.num_k_heads // capa.tp_size,
            head_k_dim=capa.head_k_dim,
            head_v_dim=capa.head_v_dim,
            apply_l2norm=True,
            output_g_exp=False,
        )
        prefill_state_indices = md.prefill_state_indices
        prefill_has_initial_state = md.prefill_has_initial_state
        initial_state = ssm_state[prefill_state_indices]
        initial_state[~prefill_has_initial_state, ...] = 0
        out_ns, last_recurrent_state = capa.chunk_gated_delta_rule(
            q=q_ns.unsqueeze(0),
            k=k_ns.unsqueeze(0),
            v=v_ns.unsqueeze(0),
            g=g_ns.unsqueeze(0),
            beta=beta_ns.unsqueeze(0),
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=md.prefill_query_start_loc,
            chunk_indices=md.chunk_indices,
            chunk_offsets=md.chunk_offsets,
            use_qk_l2norm_in_kernel=False,
        )
        ssm_state[prefill_state_indices] = last_recurrent_state.to(ssm_state.dtype)
        if out_dec is not None:
            out_ns = torch.cat([out_dec, out_ns], dim=1)
        out_ns = out_ns.squeeze(0).to(core_attn_out.dtype).contiguous()
        capa._rms_norm_gated_cuda(out_ns, gate_ns, out_ns)
    else:
        raise _mal71(capa, "paso mixto sin prefills ni decodes no especulativos")

    # 3. Combinar salidas en core_attn_out
    if core_attn_out.shape[0] > m:
        core_attn_out[m:].zero_()
    core_attn_out[:m].index_copy_(0, spec_idx, out_spec)
    core_attn_out[:m].index_copy_(0, non_spec_idx, out_ns)
    if q8 is not None:
        _q8_siempre(capa, core_attn_out, q8)


def gdn_decode_q4(juntas: torch.Tensor, core_attn_out: torch.Tensor, capa,
                  q8=None) -> None:
    """Cuerpo del op: conv + recurrencia + norma de una capa, escribe core_attn_out
    (y con ``q8 = (q, esc)``, la entrada int8 rotada de out_proj)."""
    from vllm.forward_context import get_forward_context

    n0, nba = capa._q4_juntas
    mixed_qkvz, ba = juntas[..., :n0], juntas[..., n0:n0 + nba]
    md_raw = get_forward_context().attn_metadata
    md = md_raw.get(capa.prefix) if isinstance(md_raw, dict) else None
    if md is not None and getattr(capa, "_q4_sk71", None) is not None:
        if _decode_simple(md) or _spec_puro(md):
            lanzar_sk71(capa, juntas, md, core_attn_out, _spec_puro(md), q8)
            return
        if md.num_spec_decodes > 0:
            _mixto_sk71(capa, juntas, md, core_attn_out, q8)
            return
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
    if q8 is not None:  # fuera de SK-71: SK-42bf sobre la salida, como haria out_proj
        _q8_siempre(capa, core_attn_out, q8)


def _q8_siempre(capa, core_attn_out, q8) -> None:
    from vllm.idiotsavant import a8_q4

    n = core_attn_out.shape[0]
    if n:
        x = core_attn_out.reshape(n, NV * VD)
        sg_b = a8_q4.empaquetar_signos_bits(capa.out_proj._q4a8_signos)
        a8_q4._kernel("sk42bf_had_q8.cu", "sk42bf_had_q8", 8, defs=("-DSIGNOS_BITS=1",)).lanzar(
            (n, 1), [x, sg_b, q8[0], q8[1],
                     capa.out_proj.input_global_scale, x.stride(0)])


def out_proj_q8(lin, q: torch.Tensor, esc: torch.Tensor) -> torch.Tensor:
    """out_proj (RowParallelLinear W4A8) sobre su entrada int8 ya rotada: lo que hace
    MarlinA8Q4Kernel.apply_weights sin SK-42bf, y la reduccion de RowParallelLinear
    (``placas_q4.sumar``, la misma que usan ``sig_q4.o_proj`` y ``--ar-att``)."""
    from vllm.idiotsavant import a8_q4, placas_q4

    out = a8_q4.gemm_int8(a8_q4._kernel_de(lin), lin, q, esc)
    return placas_q4.sumar(lin, out)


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


def _op_q8(juntas: torch.Tensor, core_attn_out: torch.Tensor, q8: torch.Tensor,
           esc8: torch.Tensor, layer_name: LayerNameType) -> None:
    from vllm.forward_context import get_forward_context

    capa = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    gdn_decode_q4(juntas, core_attn_out, capa, (q8, esc8))


def _op_q8_fake(juntas: torch.Tensor, core_attn_out: torch.Tensor, q8: torch.Tensor,
                esc8: torch.Tensor, layer_name: LayerNameType) -> None:
    return


direct_register_custom_op(
    op_name="qwen4_gdn_decode_q8",
    op_func=_op_q8,
    mutates_args=["core_attn_out", "q8", "esc8"],
    fake_impl=_op_q8_fake,
)
