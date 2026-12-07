# SPDX-License-Identifier: Apache-2.0
"""PLAN 4.1 del Qwen4: la hyper-connection por los kernels propios SK-40bbf y SK-41bfm.

Cada lectura de la HC (``GatedResidual.mix`` / ``combine_and_mix`` del fork) son hoy
cinco kernels: hc_combine_norm (o grouped_gemma_rmsnorm), el GEMM down+inject, hc_silu,
el GEMM de up y hc_gate_mix. Con ``VLLM_Q4_HC_SK=1`` quedan tres:

    sk40bbf_hc_norma_at   combine pendiente + norma por stream    (combine_norm / norma)
    GEMM down+inject      el de siempre (la lineal de vLLM)
    sk41bfm_hc_compuerta  silu + GEMV de up + compuerta + promedio (silu, up, gate_mix)

Los dos son custom ops funcionales (salidas nuevas, nada mutado), como PN156
(norma_q8.py): pasan por torch.compile y por los grafos CUDA. La forma se comprueba
con assert en cada llamada (en los grafos, al capturar), no se supone.

SK-41bfm lee up (4 MB) una vez por bloque de 16 filas, pero su costo crece con las filas
(el SiLU se repite en cada bloque y la GEMV lee las activaciones de shared). Medido en
grafo CUDA y en frio (cada llamada con otra up, como en el modelo;
tests/idiotsavant/test_hc_q4.py::test_umbral_de_filas), SK-41bfm contra hc_silu + GEMM
+ hc_gate_mix: ver ``FILAS_SK41M``. Con mas filas la compuerta va por el camino del fork
dentro de la misma op (la cuenta de filas ahi es concreta, no simbolica como al trazar):
el prefill y la verificacion de DFlash (8 filas) siguen en cuBLAS. SK-41bfm da, fila por
fila, los mismos bits que SK-41bf (que lo precedio con 1 y 2 filas). SK-40bbf va con
toda T.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.logger import init_logger

log = init_logger(__name__)

HS, HC, RANGO = 2048, 4, 256
# Hasta cuantas filas va SK-41bfm. En frio, tres corridas de test_umbral_de_filas
# (us, SK-41bfm / fork): 1 fila 7,1-7,2 / 10,1; 3 filas 8,2-8,5 / 9,4-10,1; 4 filas
# 8,4-9,4 / 9,4 (en la ultima, empate); 8 filas 12,3-13,1 / 9,7-9,9 (pierde).
FILAS_SK41M = 4
FILAS_BLOQUE = 16  # filas de token por bloque de SK-41bfm (literal del fuente)

_k: dict = {}
_ceros: dict = {}


def _kernel(cu: str, entrada: str, warps: int):
    clave = (torch.cuda.current_device(), entrada)
    if clave not in _k:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel(cu, entrada, warps=warps)
        k.cargar()
        _k[clave] = k
    return _k[clave]


def _cero(dev: torch.device) -> torch.Tensor:
    """Fila de ceros bf16 [2048] por placa: la salida pendiente de una lectura sin
    nada pendiente. Se crea en la primera llamada, que es en vivo (perfilado y
    calentamiento de vLLM corren antes de capturar los grafos)."""
    clave = dev.index
    if clave not in _ceros:
        assert not torch.cuda.is_current_stream_capturing(), (
            "hc_q4: la fila de ceros se crea dentro de una captura de grafo"
        )
        _ceros[clave] = torch.zeros(HS, dtype=torch.bfloat16, device=dev)
    return _ceros[clave]


def _alineado(t: torch.Tensor) -> bool:
    return t.data_ptr() % 16 == 0


def norma_cuda(
    h: torch.Tensor,
    y: torch.Tensor | None,
    iny: torch.Tensor | None,
    w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = h.shape[0]
    assert h.dtype == torch.bfloat16 and h.shape[1] == HC * HS and h.is_contiguous()
    assert _alineado(h)
    assert w.dtype == torch.bfloat16 and w.numel() == HC * HS and w.is_contiguous()
    assert _alineado(w)
    ho = torch.empty_like(h)
    xn = torch.empty_like(h)
    if y is None:
        assert iny is None
        y = iny = _cero(h.device)
        sy = si = 0
    else:
        assert iny is not None
        assert y.dtype == torch.bfloat16 and y.shape == (T, HS) and y.stride(1) == 1
        assert y.stride(0) % 8 == 0 and _alineado(y)
        assert iny.dtype == torch.bfloat16 and iny.shape == (T, HC)
        assert iny.stride(1) == 1
        sy, si = y.stride(0), iny.stride(0)
    if T:
        k = _kernel("sk40bbf_hc_norma_at.cu", "sk40bbf_hc_norma_at", 8)
        k.lanzar((T, HC), [h, ho, xn, y, iny, w, sy, si, float(eps)])
    return ho, xn


@torch.library.custom_op("idiotsavant::q4_hc_norma", mutates_args=())
def norma_op(
    h: torch.Tensor,
    y: torch.Tensor | None,
    iny: torch.Tensor | None,
    w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(residuo con la escritura pendiente aplicada, entrada normada), ambos
    [T, 8192] bf16. Sin escritura pendiente, y = iny = None."""
    return norma_cuda(h, y, iny, w, eps)


@norma_op.register_fake
def _norma_fake(h, y, iny, w, eps):
    return torch.empty_like(h), torch.empty_like(h)


def compuerta_sk41bfm(
    z: torch.Tensor, xn: torch.Tensor, up: torch.Tensor, ent: torch.Tensor
) -> None:
    """SK-41bfm sobre T filas: up se lee una vez por bloque de 16 filas."""
    T = z.shape[0]
    k = _kernel("sk41bfm_hc_compuerta.cu", "sk41bfm_hc_compuerta", 4)
    grilla = ((T + FILAS_BLOQUE - 1) // FILAS_BLOQUE, HS // 8)
    k.lanzar(grilla, [z, xn, up, ent, z.stride(0), T])


COLUMNAS_DOWN = 260  # 256 de down y 4 de inject: las que escribe SK-52bf


# Hasta cuantas filas va SK-52bf. En frio (us, SK-52bf / SK-40bbf + cuBLAS):
# 9,5 / 12,7 con 1 fila; 13,8 / 13,9 con 2; 15,5 / 13,1 con 3 (test_tiempos_lectura).
FILAS_SK52 = 1


def norma_down_sk52bf(
    h: torch.Tensor,
    y: torch.Tensor,
    iny: torch.Tensor,
    sy: int,
    si: int,
    w: torch.Tensor,
    wd: torch.Tensor,
    ho: torch.Tensor,
    xn: torch.Tensor,
    z: torch.Tensor,
    eps: float,
) -> None:
    """SK-52bf: norma de la HC + GEMV down/inject, T filas, en un lanzamiento. Escribe
    las columnas 0..259 de z (0..255 si wd tiene 256 filas: mezclador final)."""
    T = h.shape[0]
    columnas = COLUMNAS_DOWN if wd.shape[0] >= COLUMNAS_DOWN else RANGO
    k = _kernel("sk52bf_hc_norma_down.cu", "sk52bf_hc_norma_down", 8)
    k.lanzar(
        (columnas // 4, 1),
        [h, ho, xn, y, iny, w, wd, z, sy, si, z.stride(0), float(eps), T],
    )


def norma_down_cuda(
    h: torch.Tensor,
    y: torch.Tensor | None,
    iny: torch.Tensor | None,
    w: torch.Tensor,
    wd: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = h.shape[0]
    assert wd.dtype == torch.bfloat16 and wd.is_contiguous() and _alineado(wd)
    assert wd.shape[1] == HC * HS and wd.shape[0] in (RANGO, 272)
    if T > FILAS_SK52:
        ho, xn = norma_cuda(h, y, iny, w, eps)
        return ho, xn, F.linear(xn, wd)
    assert h.dtype == torch.bfloat16 and h.shape[1] == HC * HS and h.is_contiguous()
    assert _alineado(h)
    assert w.dtype == torch.bfloat16 and w.numel() == HC * HS and w.is_contiguous()
    assert _alineado(w)
    if y is None:
        assert iny is None
        y = iny = _cero(h.device)
        sy = si = 0
    else:
        assert iny is not None
        assert y.dtype == torch.bfloat16 and y.shape == (T, HS) and y.stride(1) == 1
        assert y.stride(0) % 8 == 0 and _alineado(y)
        assert iny.dtype == torch.bfloat16 and iny.shape == (T, HC)
        assert iny.stride(1) == 1
        sy, si = y.stride(0), iny.stride(0)
    ho = torch.empty_like(h)
    xn = torch.empty_like(h)
    z = h.new_empty((T, wd.shape[0]))
    if T:
        norma_down_sk52bf(h, y, iny, sy, si, w, wd, ho, xn, z, eps)
    return ho, xn, z


@torch.library.custom_op("idiotsavant::q4_hc_norma_down", mutates_args=())
def norma_down_op(
    h: torch.Tensor,
    y: torch.Tensor | None,
    iny: torch.Tensor | None,
    w: torch.Tensor,
    wd: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(residuo, entrada normada, z = xn @ wd.T) en bf16; z [T, filas de wd]."""
    return norma_down_cuda(h, y, iny, w, wd, eps)


@norma_down_op.register_fake
def _norma_down_fake(h, y, iny, w, wd, eps):
    z = h.new_empty((h.shape[0], wd.shape[0]))
    return torch.empty_like(h), torch.empty_like(h), z


def aplica_fusion(hc) -> bool:
    """Si este GatedResidual puede ir por SK-52bf (pesos down/inject bf16 [272 o 256,
    8192]). Solo lee atributos."""
    lin = (
        hc.input_mix_weight_down_block_inject if hc.use_combine
        else hc.input_mix_weight_down
    )
    wd = lin.weight
    si = (
        getattr(lin, "bias", None) is None
        and wd.dtype == torch.bfloat16
        and tuple(wd.shape) in ((272, HC * HS), (RANGO, HC * HS))
    )
    if si:
        log.info_once(
            "[PLAN 4.1] HC: norma + down/inject por SK-52bf (VLLM_Q4_HC_FUSION=1)"
        )
    else:
        log.warning("[PLAN 4.1] VLLM_Q4_HC_FUSION=1 pero los pesos down/inject no son "
                    "bf16 [272|256, 8192]: camino de VLLM_Q4_HC_SK")
    return si


def compuerta_cuda(
    z: torch.Tensor, xn: torch.Tensor, up: torch.Tensor
) -> torch.Tensor:
    T = z.shape[0]
    assert z.dtype == torch.bfloat16 and z.shape[1] >= RANGO and z.stride(1) == 1
    assert z.stride(0) % 8 == 0 and _alineado(z)
    assert xn.dtype == torch.bfloat16 and xn.shape == (T, HC * HS)
    assert xn.is_contiguous() and _alineado(xn)
    assert up.dtype == torch.bfloat16 and up.shape == (HC * HS, RANGO)
    assert up.is_contiguous() and _alineado(up)
    if T > FILAS_SK41M:
        from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_silu

        lora = hc_silu(z[:, :RANGO], HC)
        return hc_gate_mix(xn, F.linear(lora, up), HC)
    ent = xn.new_empty((T, HS))
    if T:
        compuerta_sk41bfm(z, xn, up, ent)
    return ent


@torch.library.custom_op("idiotsavant::q4_hc_compuerta", mutates_args=())
def compuerta_op(z: torch.Tensor, xn: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Entrada de la subcapa [T, 2048] bf16: promedio de los streams de xn por la
    compuerta sigmoide(up @ silu(z[:, :256] / 4))."""
    return compuerta_cuda(z, xn, up)


@compuerta_op.register_fake
def _compuerta_fake(z, xn, up):
    return xn.new_empty((xn.shape[0], HS))


def aplica(hc) -> bool:
    """Si la forma de este GatedResidual es la de los kernels. Solo lee atributos:
    estatico al trazar."""
    up = hc.input_mix_weight_up.weight
    si = (
        hc.hc_count == HC
        and hc.hidden_size == HS
        and hc.lora_rank == RANGO
        and hc.hc_norm.weight.numel() == HC * HS
        and hc.hc_norm.weight.dtype == torch.bfloat16
        and up.dtype == torch.bfloat16
        and tuple(up.shape) == (HC * HS, RANGO)
    )
    if si:
        log.info_once("[PLAN 4.1] HC por SK-40bbf + SK-41bfm (VLLM_Q4_HC_SK=1)")
    else:
        log.warning(
            "[PLAN 4.1] VLLM_Q4_HC_SK=1 pero %s no tiene la forma de los kernels: "
            "camino del fork",
            type(hc).__name__,
        )
    return si


def lectura(
    hc,
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor | None,
    prev_injection: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``mix`` (sin pendiente) y ``combine_and_mix`` de GatedResidual por SK-40bbf y
    SK-41bfm. Devuelve lo mismo que ellos: (residuo, entrada de la subcapa, logits de
    inject o None)."""
    eps = float(hc.config.rms_norm_eps)
    if getattr(hc, "hc_fusion", False):
        lin = (
            hc.input_mix_weight_down_block_inject if hc.use_combine
            else hc.input_mix_weight_down
        )
        ho, xn, z = torch.ops.idiotsavant.q4_hc_norma_down(
            hidden_states, prev_block_output, prev_injection, hc.hc_norm.weight,
            lin.weight, eps,
        )
    else:
        ho, xn = torch.ops.idiotsavant.q4_hc_norma(
            hidden_states, prev_block_output, prev_injection, hc.hc_norm.weight, eps
        )
        lin = (
            hc.input_mix_weight_down_block_inject if hc.use_combine
            else hc.input_mix_weight_down
        )
        z = lin(xn)
    if prev_block_output is None:
        # Sin pendiente el residuo es el mismo: se devuelve el de entrada, como mix().
        ho = hidden_states
    injection = z[:, RANGO : RANGO + HC] if hc.use_combine else None
    up = hc.input_mix_weight_up.weight
    entrada = torch.ops.idiotsavant.q4_hc_compuerta(z, xn, up)
    return ho, entrada, injection
