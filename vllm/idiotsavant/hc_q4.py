# SPDX-License-Identifier: Apache-2.0
"""PLAN 4.1 del Qwen4: la hyper-connection por los kernels propios SK-40bbf y SK-41bf.

Cada lectura de la HC (``GatedResidual.mix`` / ``combine_and_mix`` del fork) son hoy
cinco kernels: hc_combine_norm (o grouped_gemma_rmsnorm), el GEMM down+inject, hc_silu,
el GEMM de up y hc_gate_mix. Con ``VLLM_Q4_HC_SK=1`` quedan tres:

    sk40bbf_hc_norma_at   combine pendiente + norma por stream    (combine_norm / norma)
    GEMM down+inject      el de siempre (la lineal de vLLM)
    sk41bf_hc_compuerta   silu + GEMV de up + compuerta + promedio (silu, up, gate_mix)

Los dos son custom ops funcionales (salidas nuevas, nada mutado), como PN156
(norma_q8.py): pasan por torch.compile y por los grafos CUDA. La forma se comprueba
con assert en cada llamada (en los grafos, al capturar), no se supone.

SK-41bf lee la matriz up entera (4 MB) por cada fila de token: con mas filas pierde
contra el GEMM de cuBLAS, que la lee una vez. Medido en grafo CUDA
(tests/idiotsavant/test_hc_q4.py::test_umbral_de_filas), SK-41bf contra hc_silu + GEMM
+ hc_gate_mix: 5,8 / 7,7 us con 1 fila, 6,9 / 8,0 con 2, 8,3 / 7,9 con 3, 2069 / 276
con 2048. Con mas de ``FILAS_SK41`` filas la compuerta va por el camino del fork dentro
de la misma op (la cuenta de filas ahi es concreta, no simbolica como al trazar): el
prefill y la verificacion de 3 o mas tokens siguen en cuBLAS. SK-40bbf va con toda T
(1,8 / 2,0 us con 1 fila, 164 / 164 con 2048).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.logger import init_logger

log = init_logger(__name__)

HS, HC, RANGO = 2048, 4, 256
# Ver la cabecera: con 3 filas SK-41bf ya pierde.
FILAS_SK41 = 2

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
    if T > FILAS_SK41:
        from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_silu

        lora = hc_silu(z[:, :RANGO], HC)
        return hc_gate_mix(xn, F.linear(lora, up), HC)
    ent = xn.new_empty((T, HS))
    if T:
        k = _kernel("sk41bf_hc_compuerta.cu", "sk41bf_hc_compuerta", 4)
        k.lanzar((T, HS // 32), [z, xn, up, ent, z.stride(0)])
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
        log.info_once("[PLAN 4.1] HC por SK-40bbf + SK-41bf (VLLM_Q4_HC_SK=1)")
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
    SK-41bf. Devuelve lo mismo que ellos: (residuo, entrada de la subcapa, logits de
    inject o None)."""
    ho, xn = torch.ops.idiotsavant.q4_hc_norma(
        hidden_states,
        prev_block_output,
        prev_injection,
        hc.hc_norm.weight,
        float(hc.config.rms_norm_eps),
    )
    if prev_block_output is None:
        # Sin pendiente el residuo es el mismo: se devuelve el de entrada, como mix().
        ho = hidden_states
    if hc.use_combine:
        z = hc.input_mix_weight_down_block_inject(xn)
        injection = z[:, RANGO : RANGO + HC]
    else:
        z = hc.input_mix_weight_down(xn)
        injection = None
    up = hc.input_mix_weight_up.weight
    entrada = torch.ops.idiotsavant.q4_hc_compuerta(z, xn, up)
    return ho, entrada, injection
