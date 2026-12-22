# SPDX-License-Identifier: Apache-2.0
"""Qwen4 W4A8: el checkpoint rotado (datos/q4-w4r) con activaciones int8 en las int4.

Con ``VLLM_Q4_A8=1`` y un checkpoint cuyo ``residual_rotation`` es ``entrada_q4``
(tools/idiotsavant/qwen4/cuantizar_q4.py), cada lineal int4 del tronco recibe
su entrada rotada e int8 por token y corre en Marlin W4A8. Apagado, o con un
checkpoint sin rotar, nada de esto se arma: el camino de siempre, byte a byte. Un
checkpoint ``entrada_q4`` con la llave apagada se rechaza al cargar (sus pesos son
W.R: sin rotar la entrada, la salida es basura).

Diseno (la aritmetica es la de ``Simulador.transformar`` de simular_w4a8.py:868 con
``Plan.entrada``:324 y la receta por defecto, ``cuant.rotar`` + ``cuant.q8(...,
nucleo=True)``; la convencion de signos es la de ``bloque_rotacion``:1126):

    familia        lineales del fork                bloque  signos  escala int8
    in_proj_qkvz   in_proj_qkvz, in_proj_ba         2048    si      por token
    qkv_proj       qkv_proj                         2048    si      por token
    indexer        indexer.index_qk_proj            2048    si      por token
    o_proj         o_proj (2048 por placa, TP=2)    2048    si      por token y placa
    out_proj       out_proj (2048 por placa)        2048    si      por token y placa
    moe            257 expertos gate_up (Marlin MoE) 2048   si      por token
                   router y su compuerta: bf16 rotado (gate.R guardado en bf16)
    down_proj      257 expertos down (256 por placa) 256    no      por fila y placa

Kernels (vllm/idiotsavant/kernels/cuda, emulacion bit a bit en
tools/idiotsavant/qwen4):

* SK-42bf (copia bf16 de SK-42): x -> H(s x) -> int8 + escala ya por la escala global
  de la lineal. Un lanzamiento que reemplaza el ``per_token_quant_int8`` y el producto
  de escalas de Marlin W4A8 de vLLM (dos). Lo lanza la lineal misma
  (``MarlinA8Q4Kernel``): no toca a quien la llama (GDN del fork, QSA, decoder).
* SK-42bfr: SK-42bf que ademas escribe la entrada rotada en bf16 para el router
  SK-43bf (VLLM_Q4_ROUTER_SK). Uno para router y expertos.
* SK-23bf: SiLU*mul + H256 + int8 por fila entre los dos Marlin MoE: reemplaza al
  act_and_mul (y al int8 de vLLM, dos lanzamientos mas).

Las lineales que leen la misma entrada (in_proj_qkvz e in_proj_ba; qkv_proj e
index_qk_proj) quedan con la MISMA escala global (la mayor; la otra se reescala en
int16, ``unificar_escalas``) para que ``VLLM_Q4_GEMM_JUNTAS`` las junte en un Marlin
con un solo SK-42bf. Una fila no depende de las otras (escala por fila, sin
calibrar): la verificacion especulativa da lo mismo con 1 o con k filas.

Lanzamientos por capa en decode (con HC_SK, ROUTER_SK y GEMM_JUNTAS; sin contar
la atencion ni la HC, que no cambian):

    GDN  antes: Marlin qkvz|ba, Marlin out_proj                         2
         ahora: SK-42bf, Marlin, SK-42bf, Marlin                        4
    QSA  antes: Marlin qkv|idx, Marlin o_proj                           2
         ahora: SK-42bf, Marlin, SK-42bf, Marlin                        4
    MoE  antes: SK-43bf, Marlin, act_and_mul, Marlin, moe_sum           5
         ahora: SK-42bfr, SK-43bf, Marlin, SK-23bf, Marlin, moe_sum     6

Es decir 7 -> 10 por capa (+120 por paso). Con la llave de vLLM
(VLLM_MARLIN_INPUT_DTYPE=int8, sin rotar) serian +2 por cada Marlin (+8 por capa).
Lo que sigue para bajarlo (ver ESTADO.md, "W4A8"): la rotacion de la entrada de cada
subcapa dentro de SK-41bf (-2), la de o_proj y out_proj dentro de la norma con
compuerta / el sigmoide de la QSA (-2), y el router leyendo el int8 (-0, pero un bf16
menos).

No hace falta cache en disco: la rotacion ya esta plegada en los pesos (offline,
cuantizar_q4.py) y lo que se arma al arrancar (signos desde el hex del config,
escalas int16 de Marlin) son operaciones de milisegundos sobre lo que vLLM ya
reempaqueta. La clave que se valida es el bloque ``residual_rotation`` entero: modo,
version, tp, bloques por familia y signos iguales a los de la semilla declarada.

Marlin con escalas int16 con signo (marlin_s16, el de la 27B) no hace falta: las
escalas GPTQ simetricas del checkpoint son positivas y el Marlin de vLLM las lee como
uint16 sin perder nada (tools/idiotsavant/qwen4/cuantizar_q4.py mide el error
de pasarlas a int16: <= 6,94e-04).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from vllm import envs
from vllm.logger import init_logger

log = init_logger(__name__)

HS, TP, BLOQUE, BLOQUE_DOWN, VERSION = 2048, 2, 2048, 256, 2
SLOTS = 9
LB_INT8 = 4  # bloque minimo de Marlin MoE con activacion int8: 16 filas
FAMILIAS_2048 = ("in_proj_qkvz", "qkv_proj", "indexer", "moe")
FAMILIAS_PLACA = ("o_proj", "out_proj")
# hoja del prefijo de vLLM -> familia del checkpoint
FAMILIA = {
    "in_proj_qkvz": "in_proj_qkvz",
    "in_proj_ba": "in_proj_qkvz",
    "qkv_proj": "qkv_proj",
    "index_qk_proj": "indexer",
    "o_proj": "o_proj",
    "out_proj": "out_proj",
}
_LINEAL = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:linear_attn\.(in_proj_qkvz|in_proj_ba|out_proj)"
    r"|self_attn\.(qkv_proj|o_proj)|self_attn\.indexer\.(index_qk_proj))$"
)
_MOE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")
JUNTAS = (("in_proj_qkvz", "in_proj_ba"), ("qkv_proj", "indexer.index_qk_proj"))
TOPE_UNIFICAR = 2.0**-6


@dataclass(frozen=True)
class Rotacion:
    """Lo que los kernels necesitan del bloque residual_rotation: signos por familia
    (int32 +-1 de 2048; los de o_proj y out_proj, los de UNA placa)."""

    signos: dict
    semilla: int


def pedido() -> bool:
    return envs.VLLM_Q4_A8


def es_entrada_q4(hf_config) -> bool:
    from vllm.idiotsavant import opciones

    return opciones.rotacion(hf_config).get("modo") == "entrada_q4"


def signos_semilla(n: int, semilla: int) -> np.ndarray:
    """Los de cuant.signos (tools/idiotsavant/qwen4/cuant.py)."""
    g = torch.Generator(device="cpu").manual_seed(int(semilla))
    s = torch.randint(0, 2, (n,), generator=g, device="cpu")  # vLLM carga en cuda
    return (s * 2 - 1).numpy().astype(np.int32)


def signos_de_hex(texto: str, n: int) -> np.ndarray:
    b = np.frombuffer(bytes.fromhex(texto), np.uint8)
    bits = np.unpackbits(b, bitorder="little")
    if bits.size < n:
        raise ValueError(f"signos: {bits.size} bits para {n}")
    return bits[:n].astype(np.int32) * 2 - 1


def validar(rc: dict, tp: int) -> Rotacion:
    """La rotacion del config, comprobada contra lo que implementan los kernels.

    Raises:
        ValueError: con el motivo, si algo no es lo que este camino sabe servir.
    """
    if rc.get("modo") != "entrada_q4":
        raise ValueError(f"modo {rc.get('modo')!r}, no entrada_q4")
    if rc.get("version") != VERSION:
        raise ValueError(f"version {rc.get('version')!r}, se sabe servir {VERSION}")
    if rc.get("tp") != TP or tp not in (1, TP):
        raise ValueError(
            f"el checkpoint parte o_proj/out_proj/down_proj para tp={rc.get('tp')} y "
            f"se sirve con TP={tp}: este camino soporta TP=1 (emulado en 2 mitades) o TP={TP}"
        )
    if rc.get("hc") != "bf16":
        raise ValueError(f"hc={rc.get('hc')!r}: la HC int8 rotada no esta servida")
    if "gate.R" not in str(rc.get("router", "")):
        raise ValueError(f"router={rc.get('router')!r}: se espera gate.R en bf16")
    fam = rc.get("familias") or {}
    semilla = rc.get("semilla")
    if semilla is None:
        raise ValueError("falta la semilla de los signos")
    ref = signos_semilla(BLOQUE, semilla)
    signos = {}
    for nombre in FAMILIAS_2048 + FAMILIAS_PLACA:
        f = fam.get(nombre)
        if f is None:
            raise ValueError(f"falta la familia {nombre}")
        placa = nombre in FAMILIAS_PLACA
        ancho = BLOQUE * TP if placa else BLOQUE
        if (f.get("bloque"), f.get("ancho"), bool(f.get("por_placa"))) != (
            BLOQUE,
            ancho,
            placa,
        ):
            raise ValueError(
                f"{nombre}: bloque {f.get('bloque')}, ancho {f.get('ancho')}, "
                f"por_placa {f.get('por_placa')}; se espera {BLOQUE}, {ancho}, {placa}"
            )
        sg = signos_de_hex(f["signos"] or "", ancho)
        for p in range(ancho // BLOQUE):
            if not np.array_equal(sg[p * BLOQUE : (p + 1) * BLOQUE], ref):
                raise ValueError(
                    f"{nombre}: los signos no son los de la semilla {semilla}"
                )
        signos[nombre] = ref.copy()
    d = fam.get("down_proj") or {}
    if (d.get("bloque"), d.get("signos")) != (BLOQUE_DOWN, None):
        raise ValueError(
            f"down_proj: bloque {d.get('bloque')} con signos {d.get('signos')!r}; "
            f"se espera H{BLOQUE_DOWN} sin signos"
        )
    return Rotacion(signos=signos, semilla=int(semilla))


_est: dict = {}


def _estado() -> Rotacion | None:
    """La rotacion del modelo que se esta construyendo (una vez por proceso), o None
    si el checkpoint no es entrada_q4. Lanza si lo es y no se puede servir."""
    if "r" not in _est:
        from vllm.config import get_current_vllm_config

        cfg = get_current_vllm_config()
        from vllm.idiotsavant import opciones

        rc = opciones.rotacion(cfg.model_config.hf_config)
        if rc.get("modo") != "entrada_q4":
            log.warning(
                "[Q4 A8] VLLM_Q4_A8=1 pero el checkpoint no es entrada_q4: "
                "camino de siempre"
            )
            _est["r"] = None
        else:
            if not envs.VLLM_Q4_ROUTER_SK:
                raise ValueError(
                    "[Q4 A8] VLLM_Q4_A8=1 pide VLLM_Q4_ROUTER_SK=1: el compartido va "
                    "como experto 256 para que su down_proj lleve la H256 de SK-23bf"
                )
            _est["r"] = validar(rc, cfg.parallel_config.tensor_parallel_size)
    return _est["r"]


def tipo_entrada(prefix: str | None) -> torch.dtype | None:
    """Gancho de ``get_marlin_input_dtype``: int8 para las lineales y los expertos
    del tronco del checkpoint rotado; None (lo de siempre) para todo lo demas."""
    if not envs.VLLM_Q4_A8 or not prefix or "mtp" in prefix:
        return None
    if not (_LINEAL.search(prefix) or _MOE.search(prefix)):
        return None
    return torch.int8 if _estado() is not None else None


def preparar_moe(blk: nn.Module, prefix: str) -> None:
    """Desde el __init__ del MoE del Qwen4, con los expertos ya creados y antes de la
    carga. vLLM arma CompressedTensorsWNA16MoEMethod sin layer_name, asi que su
    get_marlin_input_dtype no ve el prefijo y deja input_dtype en None: el repack
    seria para entrada bf16 y sin escala global int8. Aca se lo pone en int8 para
    los expertos del tronco del checkpoint rotado (el MTP queda como esta)."""
    if tipo_entrada(f"{prefix}.experts") is None:
        return
    qm = blk.experts.routed_experts.quant_method
    if not getattr(qm, "is_marlin", False) or not hasattr(qm, "input_dtype"):
        raise RuntimeError(
            f"[Q4 A8] {prefix}: los expertos no van en Marlin MoE "
            f"({type(qm).__name__}); no se pueden pasar a entrada int8"
        )
    qm.input_dtype = torch.int8


# ------------------------------------------------------------------ kernels

_k: dict = {}


_sg_bits_cache: dict = {}


def empaquetar_signos_bits(signos: torch.Tensor) -> torch.Tensor:
    """Empaqueta signos int32 +-1 [D] en bitmask uint8 [D // 8] (bit r = s[8*i+r] < 0).

    Se cachea por (data_ptr, device, numel): costo 0 en decode (1 byte por hilo en vez de 32).
    """
    if signos.dtype == torch.uint8:
        return signos
    clave = (signos.data_ptr(), signos.device, signos.numel())
    b = _sg_bits_cache.get(clave)
    if b is None:
        shifts = torch.arange(8, dtype=torch.uint8, device=signos.device)
        b = (((signos.reshape(-1, 8) < 0).to(torch.uint8) << shifts).sum(dim=1, dtype=torch.uint8)).contiguous()
        _sg_bits_cache[clave] = b
    return b


def _kernel(archivo: str, entrada: str, warps: int, defs=()):
    clave = (torch.cuda.current_device(), entrada, tuple(defs))
    if clave not in _k:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel(archivo, entrada, defs=list(defs), warps=warps)
        k.cargar()
        _k[clave] = k
    return _k[clave]


def _fila_lista(x: torch.Tensor) -> torch.Tensor:
    ok = (
        x.dim() == 2
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
    )
    return x if ok else x.contiguous()


_primera: set = set()


def _avisar(que: str, filas: int) -> None:
    if que not in _primera:
        _primera.add(que)
        from vllm.distributed import parallel_state as ps

        log.info(
            "[Q4 A8] rango %d: %s (%d filas)",
            ps.get_tensor_model_parallel_rank()
            if ps.model_parallel_is_initialized()
            else -1,
            que,
            filas,
        )


def q8_cuda(x: torch.Tensor, signos: torch.Tensor, gscale: torch.Tensor):
    x = _fila_lista(x)
    assert x.dtype == torch.bfloat16 and x.shape[1] == HS, (x.dtype, x.shape)
    T = x.shape[0]
    q = torch.empty((T, HS), dtype=torch.int8, device=x.device)
    esc = torch.empty((T, 1), dtype=torch.float32, device=x.device)
    if T:
        _avisar("primera entrada int8 rotada (SK-42bf)", T)
        sg_b = empaquetar_signos_bits(signos)
        _kernel("sk42bf_had_q8.cu", "sk42bf_had_q8", 8, defs=("-DSIGNOS_BITS=1",)).lanzar(
            (T, 1), [x, sg_b, q, esc, gscale, x.stride(0)]
        )
    return q, esc


@torch.library.custom_op("idiotsavant::q4_a8_q8", mutates_args=())
def q8(
    x: torch.Tensor, signos: torch.Tensor, gscale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """SK-42bf: (int8 [T, 2048], escala [T, 1] ya por gscale) de H(s x)."""
    return q8_cuda(x, signos, gscale)


@q8.register_fake
def _q8_fake(x, signos, gscale):
    T = x.shape[0]
    return (
        x.new_empty((T, HS), dtype=torch.int8),
        x.new_empty((T, 1), dtype=torch.float32),
    )


def q8r_cuda(x: torch.Tensor, signos: torch.Tensor, gscale: torch.Tensor):
    """SK-42bfr: (bf16 rotado [T, 2048], int8 [T, 2048], escala [T, 1])."""
    x = _fila_lista(x)
    assert x.dtype == torch.bfloat16 and x.shape[1] == HS, (x.dtype, x.shape)
    T = x.shape[0]
    q = torch.empty((T, HS), dtype=torch.int8, device=x.device)
    esc = torch.empty((T, 1), dtype=torch.float32, device=x.device)
    yb = torch.empty((T, HS), dtype=torch.bfloat16, device=x.device)
    if T:
        sg_b = empaquetar_signos_bits(signos)
        _kernel("sk42bfr_had_q8.cu", "sk42bfr_had_q8", 8, defs=("-DSIGNOS_BITS=1",)).lanzar(
            (T, 1), [x, sg_b, q, esc, gscale, yb, x.stride(0)]
        )
    return yb, q, esc


def silu_q8_cuda(gu: torch.Tensor, gscale: torch.Tensor):
    """SK-23bf: (int8 [R, 256], escala [R, 1]) de H256(silu(g) * u)."""
    assert gu.dtype == torch.bfloat16 and gu.shape[1] == 2 * BLOQUE_DOWN
    gu = gu.contiguous()
    R = gu.shape[0]
    q = torch.empty((R, BLOQUE_DOWN), dtype=torch.int8, device=gu.device)
    esc = torch.empty((R, 1), dtype=torch.float32, device=gu.device)
    if R > 2048:
        _kernel("sk23bf_silu_had_q8.cu", "sk23bf", 4, defs=("-DNW_BLK=4",)).lanzar(
            ((R + 3) // 4, 1), [gu, q, esc, gscale, R]
        )
    elif R:
        _kernel("sk23bf_silu_had_q8.cu", "sk23bf", 1).lanzar(
            (R, 1), [gu, q, esc, gscale]
        )
    return q, esc


# ------------------------------------------------------------ lineales densas

_FP32_REDUCE: list = []


def gemm_int8_raw(
    k,
    layer: nn.Module,
    q: torch.Tensor,
    esc: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor,
    w_gidx: torch.Tensor,
):
    """apply_gptq_marlin_linear con input_dtype=int8 usando tensores de peso dados."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as mu

    if not _FP32_REDUCE:
        import inspect

        sig = inspect.signature(mu.apply_gptq_marlin_linear)
        _FP32_REDUCE.append(sig.parameters["use_fp32_reduce"].default)
    c = k.config
    padded_n, padded_k = mu.marlin_repacked_nk(w_q, c.weight_type.size_bits)
    m = q.shape[0]
    atom = mu.should_use_atomic_add_reduce(
        m=m, n=padded_n, k=padded_k, device=q.device, dtype=torch.bfloat16
    )
    out = ops.marlin_gemm(
        q,
        None,
        w_q,
        None,
        w_s,
        esc,
        None,
        w_zp,
        w_gidx,
        layer.g_idx_sort_indices,
        k.workspace,
        c.weight_type,
        size_m=m,
        size_n=padded_n,
        size_k=padded_k,
        is_k_full=k.is_k_full,
        use_atomic_add=atom,
        use_fp32_reduce=_FP32_REDUCE[0],
        is_zp_float=False,
    )
    return mu.marlin_unpad_output(out, c.partition_weight_shape[1], padded_n)


def gemm_int8(k, layer: nn.Module, q: torch.Tensor, esc: torch.Tensor):
    """apply_gptq_marlin_linear con input_dtype=int8 sin su paso de cuantizar."""
    w_q, w_s, w_zp, w_gidx = k._get_weight_params(layer)
    return gemm_int8_raw(k, layer, q, esc, w_q, w_s, w_zp, w_gidx)


def _clase_a8():
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
        MarlinLinearKernel,
    )

    class MarlinA8Q4Kernel(MarlinLinearKernel):
        """Marlin W4A8 que rota y cuantiza su entrada con SK-42bf."""

        def apply_weights(self, layer, x, bias=None):
            assert bias is None
            forma = x.shape
            clave = getattr(layer, "_q4_gemv", None)
            if clave is not None:
                from vllm.idiotsavant import gemv_q4  # noqa: F401 (registra la op)

                out = torch.ops.idiotsavant.q4_gemv_lineal(
                    x.reshape(-1, forma[-1]), clave
                )
                return out.reshape(*forma[:-1], out.shape[-1])
            mitades = getattr(layer, "_q4a8_mitades", None)
            if mitades is not None:
                # TP=1 sobre checkpoint TP=2: emula los 2 shards K=2048 bit-a-bit.
                (w_q0, w_s0, w_zp0), (w_q1, w_s1, w_zp1), w_gidx = mitades
                x2 = x.reshape(-1, 2 * HS)
                q0, e0 = torch.ops.idiotsavant.q4_a8_q8(
                    x2[:, :HS].contiguous(), layer._q4a8_signos, layer.input_global_scale
                )
                q1, e1 = torch.ops.idiotsavant.q4_a8_q8(
                    x2[:, HS:].contiguous(), layer._q4a8_signos, layer.input_global_scale
                )
                out = gemm_int8_raw(self, layer, q0, e0, w_q0, w_s0, w_zp0, w_gidx) + gemm_int8_raw(
                    self, layer, q1, e1, w_q1, w_s1, w_zp1, w_gidx
                )
                return out.reshape(*forma[:-1], out.shape[-1])
            q, esc = torch.ops.idiotsavant.q4_a8_q8(
                x.reshape(-1, forma[-1]), layer._q4a8_signos, layer.input_global_scale
            )
            out = gemm_int8(self, layer, q, esc)
            return out.reshape(*forma[:-1], out.shape[-1])

    return MarlinA8Q4Kernel


_CLASE: list = []


def clase_a8():
    if not _CLASE:
        _CLASE.append(_clase_a8())
    return _CLASE[0]


def _kernel_de(lin: nn.Module):
    return getattr(getattr(lin, "scheme", None), "kernel", None)


def escalas_int16(lin: nn.Module) -> torch.Tensor:
    k = _kernel_de(lin)
    return getattr(lin, k.w_s_name).data.view(torch.int16)


def unificar_escalas(lins: list[nn.Module]) -> tuple[bool, float]:
    """Misma escala global para lineales que leen la misma entrada: la mayor. Las
    otras se reescalan en int16 (s16 * g / gmax, redondeado).

    Solo si no cuesta: ninguna escala distinta de cero pasa a cero y ninguna cambia
    mas de ``TOPE_UNIFICAR`` relativo. Si no, no toca nada (las GEMM juntas no las
    juntan y cada una lanza su SK-42bf). En q4-w4r eso pasa solo en la capa 0
    (in_proj_ba con 0,26 de la escala de qkvz: 16 grupos irian a cero).

    Returns:
        (se unifico, mayor cambio relativo de una escala distinta de cero).
    """
    gs = [float(lin.input_global_scale) for lin in lins]
    gmax = max(gs)
    peor, cero, nuevos = 0.0, False, []
    for lin, g in zip(lins, gs):
        s16 = escalas_int16(lin)
        exacto = s16.float() * (g / gmax)
        nuevo = exacto.round()
        nz = s16 != 0
        if bool(nz.any()):
            rel = ((nuevo - exacto).abs() / exacto.clamp_min(1e-30))[nz]
            peor = max(peor, float(rel.max()))
            cero = cero or bool((nuevo[nz] == 0).any())
        nuevos.append((s16, nuevo))
    if cero or peor > TOPE_UNIFICAR:
        return False, peor
    for (s16, nuevo), lin in zip(nuevos, lins):
        s16.copy_(nuevo.to(torch.int16))
        lin.input_global_scale.data.fill_(gmax)
    return True, peor


def _hoja(prefix: str) -> str | None:
    m = _LINEAL.search(prefix)
    if m is None:
        return None
    return next(g for g in m.groups()[1:] if g)


def al_cargar(modelo: nn.Module, hf_config, tp: int) -> None:
    """Desde Qwen4ExpForCausalLM.process_weights_after_loading, antes de las GEMM
    juntas. Con la llave apagada: rechaza un checkpoint entrada_q4 y nada mas."""
    if not envs.VLLM_Q4_A8:
        if es_entrada_q4(hf_config):
            raise ValueError(
                "[Q4 A8] el checkpoint es entrada_q4 (pesos W.R): se sirve solo con "
                "VLLM_Q4_A8=1 (y VLLM_Q4_ROUTER_SK=1)"
            )
        return
    from vllm.idiotsavant import opciones

    rc = opciones.rotacion(hf_config)
    if rc.get("modo") != "entrada_q4":
        return
    rot = validar(rc, tp)
    instalar(modelo, rot)


def instalar(modelo: nn.Module, rot: Rotacion) -> dict:
    """Cambia el kernel de cada lineal int8 por MarlinA8Q4Kernel, unifica escalas de
    las que se juntan y marca los MoE. Lanza si una lineal int8 o una capa MoE del
    tronco quedan sin su camino (darian basura en silencio)."""
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
        MarlinLinearKernel,
    )
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock

    cuenta = {h: 0 for h in FAMILIA}
    cuenta["moe"] = 0
    clase = clase_a8()
    dev = None
    for nombre, m in modelo.named_modules():
        k = _kernel_de(m)
        if isinstance(k, MarlinLinearKernel) and k.config.act_type == torch.int8:
            hoja = _hoja(getattr(m, "prefix", "") or nombre)
            if hoja is None or "mtp" in nombre:
                raise RuntimeError(f"[Q4 A8] {nombre}: Marlin int8 sin familia")
            if getattr(m, "bias", None) is not None:
                raise RuntimeError(f"[Q4 A8] {nombre}: tiene bias")
            if getattr(m, "input_global_scale", None) is None:
                raise RuntimeError(f"[Q4 A8] {nombre}: sin input_global_scale")
            k_in = k.config.partition_weight_shape[0]
            es_mitades = k_in == 2 * HS and FAMILIA[hoja] in FAMILIAS_PLACA
            if k_in != HS and not es_mitades:
                raise RuntimeError(
                    f"[Q4 A8] {nombre}: entrada {k_in}"
                )
            dev = getattr(m, k.w_q_name).device
            sg = torch.from_numpy(rot.signos[FAMILIA[hoja]]).to(dev)
            m.register_buffer("_q4a8_signos", sg, persistent=False)
            if es_mitades:
                w_q, w_s, w_zp, w_gidx = k._get_weight_params(m)
                hq = w_q.shape[0] // 2
                hs = w_s.shape[0] // 2
                if w_zp is not None and w_zp.numel() > 0:
                    hz = w_zp.shape[0] // 2
                    zp0, zp1 = w_zp[:hz].contiguous(), w_zp[hz:].contiguous()
                else:
                    zp0 = zp1 = w_zp
                m._q4a8_mitades = (
                    (w_q[:hq].contiguous(), w_s[:hs].contiguous(), zp0),
                    (w_q[hq:].contiguous(), w_s[hs:].contiguous(), zp1),
                    w_gidx,
                )
            k.__class__ = clase
            cuenta[hoja] += 1
        elif isinstance(m, Qwen4ExpSparseMoeBlock) and "mtp" not in nombre:
            if not m.q4_moe:
                raise RuntimeError(f"[Q4 A8] {nombre}: el MoE no va por SK-43bf")
            re_ = m.experts.routed_experts
            for p in ("w13_input_global_scale", "w2_input_global_scale"):
                if getattr(re_, p, None) is None:
                    raise RuntimeError(f"[Q4 A8] {nombre}: sin {p} (no es int8)")
            dev = re_.w13_weight.device
            sg = torch.from_numpy(rot.signos["moe"]).to(dev)
            m.register_buffer("_q4a8_signos", sg, persistent=False)
            m.q4_a8 = True
            cuenta["moe"] += 1
    peor, sueltas = 0.0, []
    for nombre, m in modelo.named_modules():
        for a, b in JUNTAS:
            if all(hasattr(m, n.split(".")[0]) for n in (a, b)):
                lins = [m.get_submodule(a), m.get_submodule(b)]
                if all(hasattr(lin, "_q4a8_signos") for lin in lins):
                    hecho, p = unificar_escalas(lins)
                    if hecho:
                        peor = max(peor, p)
                    else:
                        sueltas.append(f"{nombre} ({p:.1e})")
    from vllm.distributed import get_tensor_model_parallel_rank

    log.info(
        "[Q4 A8] rango %d: checkpoint entrada_q4 v%d validado (signos de la semilla "
        "%d); int8 rotado en %s; escalas unificadas, cambio maximo %.2e; sin "
        "unificar: %d %s",
        get_tensor_model_parallel_rank(),
        VERSION,
        rot.semilla,
        " ".join(f"{k}={v}" for k, v in cuenta.items()),
        peor,
        len(sueltas),
        " ".join(sueltas),
    )
    return cuenta


# ---------------------------------------------------------------------- MoE


def moe_nucleo(x, wr, marlin: dict, signos, g1, g2, sumar: bool = True) -> torch.Tensor:
    """SK-42bfr, router (SK-43bf o el de vLLM segun T), Marlin MoE W4A8, SK-23bf,
    Marlin MoE W4A8 y la suma de los 9 slots. Con ``sumar=False`` (VLLM_Q4_SUMA_SLOTS,
    suma_slots_q4.py) devuelve los 9 slots [T, 9, 2048] sin sumar."""
    from vllm import _custom_ops as ops
    from vllm.idiotsavant import moe_q4
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_moe_intermediate_size,
    )

    T = x.shape[0]
    y = x.new_empty((T, HS))
    if T == 0:
        return y
    _avisar("primer MoE A8 (SK-42bfr + SK-23bf)", T)
    bloque = moe_q4.bloque_marlin(T, LB_INT8)
    if T <= moe_q4.FILAS_SK43BFR and moe_q4._router_m():
        sg_b = empaquetar_signos_bits(signos)
        q1, e1, ids, pesos, orden, eids, npp = moe_q4.router_had_sk(
            _fila_lista(x), sg_b, g1, wr, LB_INT8
        )
    else:
        xr, q1, e1 = q8r_cuda(x, signos, g1)
        if T <= moe_q4.FILAS_SK43BF:
            ids, pesos, orden, eids, npp = moe_q4.router_sk(xr, wr, LB_INT8)
        else:
            ids, pesos, orden, eids, npp = moe_q4.router_fork(xr, wr, bloque)
    from vllm.idiotsavant import volcado_capas_q4 as _volcado

    volcar = _volcado.ACTIVO and _volcado.vivo()  # [Q4 volcado] no en captura
    vcapa = _volcado.capa_moe() if volcar else -1
    if volcar:  # dentro del op opaco del MoE
        _volcado.registrar(vcapa, "router_ids", ids)
        _volcado.registrar(vcapa, "router_pesos", pesos)
        _volcado.registrar(vcapa, "moe_q1", q1)
        _volcado.registrar(vcapa, "moe_e1", e1)
        # el orden por experto y el experto de cada bloque: una sola "fila"
        _volcado.registrar(vcapa, "moe_orden", orden[: int(npp.item())].view(1, -1))
        _volcado.registrar(vcapa, "moe_eids", eids.view(1, -1))
    m = marlin
    w1, w2 = m["w1"], m["w2"]
    N = marlin_moe_intermediate_size(w1, w2)
    tp1_mitades = N == 2 * BLOQUE_DOWN
    assert N == BLOQUE_DOWN or tp1_mitades, N
    comun = dict(
        workspace=m["workspace"],
        sorted_token_ids=orden,
        expert_ids=eids,
        num_tokens_past_padded=npp,
        topk_weights=pesos,
        moe_block_size=bloque,
        b_q_type=m["quant_type"],
        is_k_full=m["is_k_full"],
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    # [Q4 MOE ENTERO] 1 a 16 filas por SK-94 (suma entera, una conversion por salida)
    from vllm.idiotsavant import moe_entero_q4

    entero = (not tp1_mitades) and T <= moe_entero_q4.FILAS_MAX and moe_entero_q4.activo()
    c1 = torch.empty((T * SLOTS, 2 * N), dtype=x.dtype, device=x.device)
    if entero:
        moe_entero_q4.expertos_cuda(
            "gu", q1, e1, w1, m["w1_scale"], orden, eids, npp, c1,
            fino=T <= moe_entero_q4.FILAS_GU8,
        )
    else:
        c1 = ops.moe_wna16_marlin_gemm(
            q1,
            c1,
            w1,
            m["bias1"],
            m["w1_scale"],
            e1,
            m["global_scale1"],
            m["w1_zeros"],
            m["g_idx1"],
            m["sort_indices1"],
            top_k=SLOTS,
            mul_topk_weights=False,
            size_m=T,
            size_n=2 * N,
            size_k=HS,
            **comun,
        )
    if volcar:  # filas = token * 9 + slot: por token, los 9 slots juntos
        _volcado.registrar(vcapa, "moe_c1", c1.view(T, -1))
    if tp1_mitades:
        # TP=1 sobre checkpoint TP=2: gate0+up0 y gate1+up1 en 2 mitades de BLOQUE_DOWN=256.
        if "_tp1_w2" not in m:
            hw = w2.shape[1] // 2
            ws2 = m["w2_scale"]
            hs2 = ws2.shape[1] // 2
            m["_tp1_w2"] = (
                w2[:, :hw, :].contiguous(),
                ws2[:, :hs2, :].contiguous(),
                w2[:, hw:, :].contiguous(),
                ws2[:, hs2:, :].contiguous(),
            )
        w2_0, ws2_0, w2_1, ws2_1 = m["_tp1_w2"]
        gu0 = torch.cat([c1[:, :BLOQUE_DOWN], c1[:, N : N + BLOQUE_DOWN]], dim=1)
        gu1 = torch.cat([c1[:, BLOQUE_DOWN:N], c1[:, N + BLOQUE_DOWN :]], dim=1)
        q2_0, e2_0 = silu_q8_cuda(gu0, g2)
        q2_1, e2_1 = silu_q8_cuda(gu1, g2)
        c3_0 = torch.empty((T * SLOTS, HS), dtype=x.dtype, device=x.device)
        c3_1 = torch.empty((T * SLOTS, HS), dtype=x.dtype, device=x.device)
        c3_0 = ops.moe_wna16_marlin_gemm(
            q2_0, c3_0, w2_0, m["bias2"], ws2_0, e2_0, m["global_scale2"],
            m["w2_zeros"], m["g_idx2"], m["sort_indices2"],
            top_k=1, mul_topk_weights=True, size_m=T * SLOTS, size_n=HS, size_k=BLOQUE_DOWN, **comun,
        )
        c3_1 = ops.moe_wna16_marlin_gemm(
            q2_1, c3_1, w2_1, m["bias2"], ws2_1, e2_1, m["global_scale2"],
            m["w2_zeros"], m["g_idx2"], m["sort_indices2"],
            top_k=1, mul_topk_weights=True, size_m=T * SLOTS, size_n=HS, size_k=BLOQUE_DOWN, **comun,
        )
        c3 = c3_0 + c3_1
    else:
        q2, e2 = silu_q8_cuda(c1, g2)
        if volcar:
            _volcado.registrar(vcapa, "moe_q2", q2.view(T, -1))
            _volcado.registrar(vcapa, "moe_e2", e2.view(T, -1))
        c3 = torch.empty((T * SLOTS, HS), dtype=x.dtype, device=x.device)
        if entero:
            moe_entero_q4.expertos_cuda(
                "down", q2, e2, w2, m["w2_scale"], orden, eids, npp, c3, pesos
            )
        else:
            c3 = ops.moe_wna16_marlin_gemm(
                q2,
                c3,
                w2,
                m["bias2"],
                m["w2_scale"],
                e2,
                m["global_scale2"],
                m["w2_zeros"],
                m["g_idx2"],
                m["sort_indices2"],
                top_k=1,
                mul_topk_weights=True,
                size_m=T * SLOTS,
                size_n=HS,
                size_k=N,
                **comun,
            )
    if volcar:
        _volcado.registrar(vcapa, "moe_c3", c3.view(T, -1))
    if not sumar:
        return c3.view(T, SLOTS, HS)
    ops.moe_sum(c3.view(T, SLOTS, HS), y)
    return y


def moe_cuda(x: torch.Tensor, capa: str, sumar: bool = True) -> torch.Tensor:
    from vllm.idiotsavant import moe_q4

    blk = moe_q4._capas[capa]
    from vllm.idiotsavant import volcado_capas_q4 as _volcado

    _volcado.fijar_capa_moe(capa)
    if blk._q4 is None:
        blk._q4 = moe_q4._Preparado(blk)
    re_ = blk.experts.routed_experts
    return moe_nucleo(
        x,
        blk._q4.wr,
        blk._q4.marlin,
        blk._q4a8_signos,
        re_.w13_input_global_scale,
        re_.w2_input_global_scale,
        sumar,
    )


@torch.library.custom_op("idiotsavant::q4_a8_moe", mutates_args=())
def moe_op(x: torch.Tensor, capa: str) -> torch.Tensor:
    """Salida del MoE A8 de la capa ``capa`` [T, 2048] bf16, sin el all-reduce."""
    return moe_cuda(x, capa)


@moe_op.register_fake
def _moe_fake(x, capa):
    return x.new_empty((x.shape[0], HS))


def moe_adelante(blk: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """moe_q4.adelante con la op A8."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.idiotsavant import moe_q4

    forma = hidden_states.shape
    if getattr(blk, "_q4_suma_slots", False):  # [Q4 SUMA SLOTS] slots y placas juntos
        from vllm.idiotsavant import suma_slots_q4  # noqa: F401 (registra la op)

        y = torch.ops.idiotsavant.q4_a8_moe_ar(hidden_states.view(-1, HS), blk._q4_capa)
        return y.view(forma)
    y = torch.ops.idiotsavant.q4_a8_moe(hidden_states.view(-1, HS), blk._q4_capa)
    if blk.tp_size > 1 and not moe_q4.suma_afuera(blk):
        y = tensor_model_parallel_all_reduce(y)
    return y.view(forma)
