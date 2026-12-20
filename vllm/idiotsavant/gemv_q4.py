# SPDX-License-Identifier: Apache-2.0
"""Qwen4 W4A8: las lineales densas con 1 a 16 filas por SK-60 (VLLM_Q4_GEMV).

Con ``VLLM_Q4_A8=1`` cada lineal int4 del tronco corre SK-42bf (rotacion H2048 e int8
por token, un lanzamiento) y despues Marlin W4A8 (otro). SK-60
(kernels/cuda/sk60_gemv_w4a8.cu) lee los MISMOS pesos empaquetados de Marlin
(``gptq_marlin_repack`` con ``is_a_8bit``) y sus escalas int16, una vez para todas las
filas, y suma en entero (int32 por grupo, int64 entre grupos, warps y bloques, con
atomicAdd en un espacio de trabajo que el kernel deja en cero); convierte una vez por
salida.

* 1 o 2 filas (decode sin borrador): m1/m2, la rotacion de SK-42bf adentro de cada
  bloque (bit a bit) mientras ya vienen los pesos: un lanzamiento en vez de dos.
* 3 a 16 filas (verificacion de DFlash2, hasta 8): SK-42bf una vez y q8/q16, que
  copian el int8 a shared (rotar adentro costaria ~0,6-0,9 us de SM por fila en cada
  bloque, estimado). Las filas son el lado M de una mma.sync entera m16n8k32: el
  formato de Marlin W4A8 es su fragmento B, cada palabra de pesos sirve a todas las
  filas y el costo por unidad no crece con T.
* Mas de 16 filas (prefill): SK-42bf + Marlin, igual que sin la llave.

Apagada la llave no se arma nada: ``MarlinA8Q4Kernel`` no ve ``_q4_gemv`` y sigue su
camino de siempre. Prendida, una lineal del tronco que se llama y que SK-60 no puede
servir es ERROR al cargar (no hay repliegue): forma (K = 2048, N multiplo de 32 sin
relleno de Marlin), tipo (uint4b8, grupo 128, sin act-order ni ceros) y escalas int16
>= 0 (Marlin las lee sin signo).
Las chicas que las GEMM juntas metieron en su vecina (in_proj_ba, index_qk_proj) no
se llaman y no se miran.

Numeros: el int8 y la escala de la entrada son los de SK-42bf bit a bit. La salida
difiere de Marlin solo en el redondeo de la suma fp32 de los parciales de Marlin entre
bloques (aca la suma es entera): a lo sumo 1 ulp de bf16 (tests/idiotsavant/
test_sk60.py lo mide). La emulacion bit a bit es tools/idiotsavant/qwen4/
sk60_emu.py.
"""

from __future__ import annotations

import re

import torch
from torch import nn

from vllm import envs
from vllm.logger import init_logger

log = init_logger(__name__)

HS, GRUPO, NMAX = 2048, 128, 8192
GRUPOS = HS // GRUPO
FILAS_MAX = 16
# variante por filas: (entrada, filas que lleva, bloques por SM)
# Medido en grafo CUDA con L2 fria en RTX 3090 (82 SMs): 1 bloque/SM gana +8% a +25%
# en todas las variantes (-178 us/paso en Qwen4-35B T=8) por mitad de cargas q8 y atomicAdd.
VARIANTES = {1: ("m1", 1, 1), 2: ("m2", 2, 1), 8: ("q8", 8, 1), 16: ("q16", 16, 1)}
BLOQUES_POR_SM = 1
# |sum q (w4 - 8)| de un grupo en el int32 de la mma, y por la escala (producto ancho)
COTA_GRUPO = 128 * 127 * 8
COTA_MARLIN = 128 * 127 * 8

_lineales: dict[str, nn.Module] = {}
_ws: dict = {}
_k: dict = {}
_visto: set = set()


def pedido() -> bool:
    return envs.VLLM_Q4_GEMV


def _rango() -> int:
    from vllm.distributed import parallel_state as ps

    if not ps.model_parallel_is_initialized():
        return -1
    return ps.get_tensor_model_parallel_rank()


def variante(T: int) -> tuple[str, int, int]:
    """(entrada, filas, bloques por SM) de SK-60 para T filas (1..16)."""
    assert 1 <= T <= FILAS_MAX
    return VARIANTES[next(m for m in sorted(VARIANTES) if m >= T)]


def _kernel(entrada: str):
    clave = (torch.cuda.current_device(), entrada)
    if clave not in _k:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk60_gemv_w4a8.cu", f"sk60_gemv_w4a8_{entrada}", warps=8)
        k.cargar()
        _k[clave] = k
    return _k[clave]


def espacio(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(sumas int64 [2, NMAX], cuenta int32 [NMAX / 32]) en cero, uno por placa. Se
    reserva al cargar (fuera de la captura); el kernel lo deja en cero."""
    clave = torch.device(dev).index
    if clave not in _ws:
        _ws[clave] = (
            torch.zeros((FILAS_MAX, NMAX), dtype=torch.int64, device=dev),
            torch.zeros(NMAX // 32, dtype=torch.int32, device=dev),
        )
    return _ws[clave]


def reparto(n: int, sms: int, por_sm: int = BLOQUES_POR_SM) -> tuple[int, int, int]:
    """(bloques, base, resto): U = n/32 * 16 unidades, el bloque b toma base unidades
    y una mas si b < resto."""
    u = (n // 32) * GRUPOS
    g = max(1, min(u, por_sm * sms))
    return g, u // g, u % g


_SMS: dict = {}


def _sms(dev: torch.device) -> int:
    i = torch.device(dev).index
    if i not in _SMS:
        _SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SMS[i]


def gemv_cuda(
    x: torch.Tensor,
    signos: torch.Tensor,
    gscale: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    por_sm: int | None = None,
) -> torch.Tensor:
    """SK-60: y [T, N] bf16 de x [T, 2048] bf16 (T = 1..16) con los pesos Marlin W4A8
    ``wq`` [128, 2N] int32 y las escalas ``ws`` [16, N] int16 (o su vista bf16). Con
    T >= 3, SK-42bf antes (otro lanzamiento)."""
    from vllm.idiotsavant.a8_q4 import _fila_lista, q8_cuda

    x = _fila_lista(x)
    T, n = x.shape[0], ws.shape[1]
    assert x.dtype == torch.bfloat16 and x.shape[1] == HS and 1 <= T <= FILAS_MAX
    assert wq.dtype == torch.int32 and tuple(wq.shape) == (HS // 16, 2 * n)
    assert ws.shape[0] == GRUPOS and n % 32 == 0 and n <= NMAX
    entrada, _, bps = variante(T)
    sumas, cuenta = espacio(x.device)
    y = torch.empty((T, n), dtype=torch.bfloat16, device=x.device)
    g, base, resto = reparto(n, _sms(x.device), bps if por_sm is None else por_sm)
    comunes = [wq, ws, y, n, sumas, cuenta, n, base, resto]
    if T <= 2:
        _kernel(entrada).lanzar((g, 1), [x, x.stride(0), signos, gscale, *comunes])
    else:
        q, esc = q8_cuda(x, signos, gscale)
        _kernel(entrada).lanzar((g, 1), [q, esc, T, *comunes])
    return y


# ------------------------------------------------------------------ la lineal

def _marlin_a8(lin: nn.Module):
    k = getattr(getattr(lin, "scheme", None), "kernel", None)
    return k if type(k).__name__ == "MarlinA8Q4Kernel" else None


def revisar_escalas(s16: torch.Tensor) -> dict:
    """Las escalas int16 [16, N] de una lineal: error si alguna es negativa (Marlin
    las lee sin signo) o si la forma no es la de K = 2048 en grupos de 128. Devuelve
    el maximo y las columnas en que el peor caso del int32 de Marlin pasaria 2^31.

    Raises:
        ValueError: con el motivo.
    """
    if s16.dim() != 2 or s16.shape[0] != GRUPOS:
        raise ValueError(f"escalas {tuple(s16.shape)}: se esperan [{GRUPOS}, N]")
    s = s16.view(torch.int16).to(torch.int64)
    if bool((s < 0).any()):
        raise ValueError(
            f"{int((s < 0).sum())} escalas int16 negativas: Marlin las lee sin signo"
        )
    mx = int(s.max())
    assert COTA_GRUPO < 2**31 and COTA_GRUPO * 32768 < 2**63
    peor = COTA_MARLIN * s.sum(0)
    return {"max": mx, "marlin_riesgo": int((peor >= 2**31).sum()),
            "columnas": int(s.shape[1])}


def motivo_no(lin: nn.Module) -> str | None:
    """Por que la lineal no puede ir por SK-60 (None si puede)."""
    from vllm.scalar_type import scalar_types

    k = _marlin_a8(lin)
    if k is None:
        return "no es MarlinA8Q4Kernel"
    c = k.config
    if c.act_type != torch.int8 or c.weight_type != scalar_types.uint4b8:
        return f"tipos {c.act_type} x {c.weight_type}"
    if c.group_size != GRUPO or c.zero_points or c.has_g_idx:
        return f"grupo {c.group_size}, ceros {c.zero_points}, act-order {c.has_g_idx}"
    if getattr(lin, "bias", None) is not None:
        return "tiene bias"
    if not hasattr(lin, "_q4a8_signos"):
        return "sin los signos del A8"
    w_q, w_s, _, _ = k._get_weight_params(lin)
    kk, n = c.partition_weight_shape
    if kk != HS or n % 32 or n > NMAX:
        return f"forma {kk} x {n}"
    if tuple(w_q.shape) != (HS // 16, 2 * n) or tuple(w_s.shape) != (GRUPOS, n):
        return f"pesos {tuple(w_q.shape)} / escalas {tuple(w_s.shape)} para N={n}"
    return None


_HOJA = re.compile(r"(in_proj_qkvz|in_proj_ba|out_proj|qkv_proj|o_proj|index_qk_proj)$")


def _juntadas(modelo: nn.Module) -> set[int]:
    """ids de las lineales chicas que las GEMM juntas pegaron en su vecina (ya no se
    llaman)."""
    ids = set()
    for m in modelo.modules():
        if getattr(m, "_q4_juntas", None) is None or getattr(m, "_q4_suelta", False):
            continue
        for chica in (getattr(m, "in_proj_ba", None),
                      getattr(getattr(m, "indexer", None), "index_qk_proj", None)):
            if chica is not None:
                ids.add(id(chica))
    return ids


def al_cargar(modelo: nn.Module) -> dict:
    """Desde process_weights_after_loading del Qwen4, despues de las GEMM juntas:
    valida cada lineal W4A8 del tronco que se llama y la marca para SK-60.

    Raises:
        ValueError: sin VLLM_Q4_A8 o sin VLLM_Q4_GEMM_JUNTAS, o con una lineal que SK-60 no puede servir (con
            todas las que fallan y su motivo).
    """
    if not envs.VLLM_Q4_A8:
        raise ValueError("[Q4 GEMV] VLLM_Q4_GEMV=1 pide VLLM_Q4_A8=1")
    if not envs.VLLM_Q4_GEMM_JUNTAS:
        raise ValueError(
            "[Q4 GEMV] VLLM_Q4_GEMV=1 pide VLLM_Q4_GEMM_JUNTAS=1 (sin juntar, in_proj_ba "
            "e index_qk_proj se llaman solas y pueden traer relleno de Marlin)"
        )
    juntadas = _juntadas(modelo)
    cuenta: dict[str, int] = {}
    fallas: list[str] = []
    smax, riesgo, columnas, dev, fuera = 0, 0, 0, None, 0
    for nombre, m in modelo.named_modules():
        if _marlin_a8(m) is None or "mtp" in nombre:
            continue
        if id(m) in juntadas:
            fuera += 1
            continue
        h = _HOJA.search(nombre)
        hoja = h.group(1) if h else "otra"
        motivo = motivo_no(m)
        r = None
        if motivo is None:
            _, w_s, _, _ = _marlin_a8(m)._get_weight_params(m)
            try:
                r = revisar_escalas(w_s.data)
            except ValueError as e:
                motivo = str(e)
        if motivo is not None:
            fallas.append(f"{nombre}: {motivo}")
            continue
        smax = max(smax, r["max"])
        riesgo += r["marlin_riesgo"]
        columnas += r["columnas"]
        _lineales[nombre] = m
        m._q4_gemv = nombre
        dev = w_s.device
        cuenta[hoja] = cuenta.get(hoja, 0) + 1
    rango = _rango()
    if fallas:
        log.error("[Q4 GEMV] rango %d: SK-60 NO SIRVE %d lineales: %s", rango,
                  len(fallas), "; ".join(fallas[:8]))
        raise ValueError(f"[Q4 GEMV] {len(fallas)} lineales que SK-60 no puede "
                         f"servir (VLLM_Q4_GEMV=1): {fallas[0]}")
    if dev is not None:
        espacio(dev)
    log.info(
        "[Q4 GEMV] rango %d: SK-60 en %d lineales (T <= %d; %s); escalas int16 max %d, "
        "columnas con peor caso int32 de Marlin >= 2^31: %d de %d; juntadas sin "
        "llamar: %d",
        rango,
        len(_lineales),
        FILAS_MAX,
        " ".join(f"{h}={v}" for h, v in sorted(cuenta.items())),
        smax,
        riesgo,
        columnas,
        fuera,
    )
    return cuenta


def lineal_cuda(x: torch.Tensor, clave: str) -> torch.Tensor:
    from vllm.idiotsavant import a8_q4

    lin = _lineales[clave]
    k = lin.scheme.kernel
    T = x.shape[0]
    if 1 <= T <= FILAS_MAX:
        w_q, w_s, _, _ = k._get_weight_params(lin)
        if T not in _visto:
            _visto.add(T)
            log.info(
                "[Q4 GEMV] rango %d: primer SK-60 (%d filas, %s)", _rango(), T, clave
            )
        return gemv_cuda(x, lin._q4a8_signos, lin.input_global_scale, w_q, w_s)
    q, esc = a8_q4.q8_cuda(x, lin._q4a8_signos, lin.input_global_scale)
    return a8_q4.gemm_int8(k, lin, q, esc)


def columnas(clave: str) -> int:
    lin = _lineales[clave]
    return lin.scheme.kernel.config.partition_weight_shape[1]


@torch.library.custom_op("idiotsavant::q4_gemv_lineal", mutates_args=())
def lineal(x: torch.Tensor, clave: str) -> torch.Tensor:
    """La lineal W4A8 ``clave`` sobre x [T, 2048] bf16: SK-60 con T <= 2, si no
    SK-42bf + Marlin W4A8 (el camino de MarlinA8Q4Kernel)."""
    return lineal_cuda(x, clave)


@lineal.register_fake
def _lineal_fake(x, clave):
    return x.new_empty((x.shape[0], columnas(clave)))
