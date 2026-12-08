# SPDX-License-Identifier: Apache-2.0
"""Qwen4 W4A8: los expertos del MoE con 1 a 16 filas por SK-94 (VLLM_Q4_MOE_ENTERO).

Con ``VLLM_Q4_A8=1`` los expertos son dos ``moe_wna16_marlin_gemm`` (gate_up y down).
Marlin corta K entre bloques de CUDA, pasa cada parcial a fp32 y los suma en fp32: el
valor de una fila depende de cuantos bloques del MoE hay en el lote y de la grilla
(docs/idiotsavant/qwen4_looped/ptx/marlin_moe_wna16.md). SK-94
(kernels/cuda/sk94_moe_entero.cu) hace la misma cuenta con la suma entera (int32 por
grupo, int64 entre grupos) y UNA conversion por salida: la fila da los mismos bits sola,
en un lote y en cualquier posicion. Lee los mismos pesos y escalas (sin reempaquetar) y
los indices del router (SK-43bf / SK-43bfm).

* 1 a 16 filas (decode y verificacion de DFlash2): SK-94, dos lanzamientos.
* Mas de 16 filas (prefill): Marlin, igual que sin la llave. Ahi el router es otro
  (cuBLAS + SK-91) y el bloque del MoE pasa de 16 (hasta 64 posiciones por experto);
  SK-94 es de un mosaico de 16 filas por bloque. Una fila del prefill y la misma fila
  en decode ya pasan por routers distintos.

Apagada la llave no se arma nada. Prendida, una capa MoE del tronco que SK-94 no puede
servir es ERROR al cargar (no hay repliegue): forma, tipo (uint4b8 con entrada int8,
sin ceros, act-order ni bias) y alineacion. Los dos kernels se cargan al cargar el
modelo. ``al_cargar`` informa ademas, con los pesos y las escalas reales, el mayor
|acc| posible por (experto, columna): si queda bajo 2^31 en todas, el int32 de Marlin
no envuelve con ninguna entrada y SK-94 (int64) hace la misma suma entera.

La emulacion bit a bit es tools/idiotsavant/qwen4_looped/sk94_emu.py.
"""

from __future__ import annotations

import torch
from torch import nn

from vllm import envs
from vllm.logger import init_logger

log = init_logger(__name__)

EXPERTOS, GRUPO, FILAS_MAX, SLOTS = 257, 128, 16, 9
# hasta estas filas, gate_up va con K partida entre los 8 warps (mismos bits; en la
# placa el 08-12: 8,77 contra 11,38 us con 1 fila, 14,12 contra 16,23 con 2; con 4, no)
FILAS_GU8 = 2
BLOQUES_MAX, BLOQUES_POR_SM = 262, 2
# entrada -> (K, N, posiciones por fila de la entrada)
FORMAS = {"gu": (2048, 512, SLOTS), "down": (256, 2048, 1)}

_k: dict = {}
_ACTIVO: list = []
_visto: set = set()
_SMS: dict = {}


def pedido() -> bool:
    return envs.VLLM_Q4_MOE_ENTERO


def activo() -> bool:
    """True despues de un ``al_cargar`` sin errores: las capas MoE A8 van por SK-94."""
    return bool(_ACTIVO)


def _rango() -> int:
    from vllm.distributed import parallel_state as ps

    if not ps.model_parallel_is_initialized():
        return -1
    return ps.get_tensor_model_parallel_rank()


def _kernel(entrada: str):
    clave = (torch.cuda.current_device(), entrada)
    if clave not in _k:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk94_moe_entero.cu", f"sk94_moe_entero_{entrada}", warps=8)
        k.cargar()
        _k[clave] = k
    return _k[clave]


def _sms(dev: torch.device) -> int:
    i = torch.device(dev).index
    if i is None:
        i = torch.cuda.current_device()
    if i not in _SMS:
        _SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SMS[i]


def _vacio(t) -> bool:
    return t is None or t.numel() == 0


def motivo_no(m: dict) -> str | None:
    """Por que SK-94 no puede servir los expertos de ``m`` (el dict ``marlin`` de
    moe_q4._Preparado), o None si puede."""
    from vllm.scalar_type import scalar_types

    if m.get("quant_type") != scalar_types.uint4b8:
        return f"pesos {m.get('quant_type')}, no uint4b8"
    if m.get("input_dtype") != torch.int8:
        return f"entrada {m.get('input_dtype')}, no int8"
    for nombre in ("bias1", "bias2", "w1_zeros", "w2_zeros", "g_idx1", "g_idx2"):
        if not _vacio(m.get(nombre)):
            return f"tiene {nombre}"
    for entrada, pw, ps in (("gu", "w1", "w1_scale"), ("down", "w2", "w2_scale")):
        k, n, _ = FORMAS[entrada]
        w, s = m[pw], m[ps]
        if w.dtype != torch.int32 or tuple(w.shape) != (EXPERTOS, k // 16, 2 * n):
            return f"{pw} {w.dtype} {tuple(w.shape)}, se espera int32 " \
                   f"{(EXPERTOS, k // 16, 2 * n)}"
        if s.dtype.itemsize != 2 or tuple(s.shape) != (EXPERTOS, k // GRUPO, n):
            return f"{ps} {s.dtype} {tuple(s.shape)}, se espera 16 bits " \
                   f"{(EXPERTOS, k // GRUPO, n)}"
        for nombre, t in ((pw, w), (ps, s)):
            if not t.is_contiguous() or t.data_ptr() % 16:
                return f"{nombre} no contiguo o sin alinear a 16 bytes"
    return None


def _permutacion(dev) -> torch.Tensor:
    """perm[8b + c] = 8*(c >> 1) + (c & 1) + 2b: donde esta, en el tramo de 32 de las
    escalas de Marlin, la de la columna 8b + c."""
    b = torch.arange(4, device=dev).view(4, 1)
    c = torch.arange(8, device=dev).view(1, 8)
    return (8 * (c >> 1) + (c & 1) + 2 * b).reshape(-1)


def cota_int32(w: torch.Tensor, s: torch.Tensor, trozo: int = 16) -> dict:
    """Con los pesos [E, K/16, 2N] int32 y las escalas [E, K/128, N] de 16 bits (formato
    Marlin W4A8): el mayor |acc| posible por (experto, columna) con cualquier entrada
    int8, 128 * sum_g s16[g, n] * sum_{k en g} |w4[k, n] - 8|.

    Returns:
        {"max": la mayor cota, "riesgo": cuantas (experto, columna) llegan a 2^31,
        "columnas": cuantas hay, "smax": la mayor escala}.
    """
    e_tot, k16, n2 = w.shape
    k, n = k16 * 16, n2 // 2
    grupos = k // GRUPO
    perm = _permutacion(w.device)
    mayor, riesgo, smax = 0, 0, 0
    for e0 in range(0, e_tot, trozo):
        wt = w[e0:e0 + trozo].reshape(-1, grupos, 4, n // 32, 8, 4, 4)
        l1 = torch.zeros(wt.shape, dtype=torch.int32, device=w.device)
        for j in range(8):
            l1 += (((wt >> (4 * j)) & 15) - 8).abs()
        # [E, grupo, kb, cc, g, t, b] -> suma en kb y t -> [E, grupo, cc, b, g]
        l1 = l1.sum((2, 5)).permute(0, 1, 2, 4, 3).reshape(-1, grupos, n).long()
        st = s[e0:e0 + trozo].contiguous().view(torch.int16).long() & 0xFFFF
        st = st.reshape(-1, grupos, n // 32, 32)[..., perm].reshape(-1, grupos, n)
        cota = 128 * (l1 * st).sum(1)
        mayor = max(mayor, int(cota.max()))
        riesgo += int((cota >= 2**31).sum())
        smax = max(smax, int(st.max()))
    return {"max": mayor, "riesgo": riesgo, "columnas": e_tot * n, "smax": smax}


def entrada_reempaquetada(blk: nn.Module) -> torch.dtype | None:
    """El tipo de entrada con que se reempaquetaron los expertos de ``blk``: el del
    metodo de cuantizacion, que ``a8_q4.preparar_moe`` pone en int8 y usa el repack.
    No el de ``MarlinExperts`` (``marlin["input_dtype"]``): ese sale de
    ``get_marlin_input_dtype()`` sin prefijo y en el modelo real queda en None."""
    re_ = getattr(getattr(blk, "experts", None), "routed_experts", None)
    return getattr(getattr(re_, "quant_method", None), "input_dtype", None)


def al_cargar(modelo: nn.Module) -> dict:
    """Desde process_weights_after_loading del Qwen4, despues de A8: prepara y valida
    cada capa MoE A8 del tronco, carga los dos kernels de SK-94 y activa el camino.

    Returns:
        {"capas": n, "gu": cota_int32 de la peor capa, "down": idem}.

    Raises:
        ValueError: sin VLLM_Q4_A8 o sin VLLM_Q4_ROUTER_SK, sin capas MoE A8, o con
            una capa que SK-94 no puede servir (con todas las que fallan).
    """
    if not envs.VLLM_Q4_A8 or not envs.VLLM_Q4_ROUTER_SK:
        raise ValueError(
            "[Q4 MOE ENTERO] VLLM_Q4_MOE_ENTERO=1 pide VLLM_Q4_A8=1 y "
            "VLLM_Q4_ROUTER_SK=1"
        )
    from vllm.idiotsavant import moe_q4

    capas = [(nombre, m) for nombre, m in modelo.named_modules()
             if getattr(m, "q4_a8", False) and hasattr(m, "_q4_capa")]
    if not capas:
        raise ValueError(
            "[Q4 MOE ENTERO] ninguna capa MoE A8 (VLLM_Q4_MOE_ENTERO=1 es para el "
            "checkpoint entrada_q4 con el MoE propio)"
        )
    fallas: list[str] = []
    peor = {e: {"max": 0, "riesgo": 0, "columnas": 0, "smax": 0} for e in FORMAS}
    for nombre, blk in capas:
        if blk._q4 is None:
            blk._q4 = moe_q4._Preparado(blk)
        m = blk._q4.marlin
        motivo = motivo_no({**m, "input_dtype": entrada_reempaquetada(blk)})
        if motivo is not None:
            fallas.append(f"{nombre}: {motivo}")
            continue
        for entrada, pw, ps in (("gu", "w1", "w1_scale"), ("down", "w2", "w2_scale")):
            c = cota_int32(m[pw], m[ps])
            p = peor[entrada]
            p["max"] = max(p["max"], c["max"])
            p["smax"] = max(p["smax"], c["smax"])
            p["riesgo"] += c["riesgo"]
            p["columnas"] += c["columnas"]
    rango = _rango()
    if fallas:
        log.error("[Q4 MOE ENTERO] rango %d: SK-94 NO SIRVE %d capas MoE: %s", rango,
                  len(fallas), "; ".join(fallas[:8]))
        raise ValueError(f"[Q4 MOE ENTERO] {len(fallas)} capas MoE que SK-94 no puede "
                         f"servir (VLLM_Q4_MOE_ENTERO=1): {fallas[0]}")
    for entrada in (*FORMAS, "gu8"):
        _kernel(entrada)
    _ACTIVO.append(True)
    log.info(
        "[Q4 MOE ENTERO] rango %d: SK-94 en %d capas MoE (1 a %d filas; con mas, "
        "Marlin); cota int32 gate_up max %d, (experto, columna) >= 2^31: %d de %d, "
        "escala max %d; down max %d, >= 2^31: %d de %d, escala max %d",
        rango,
        len(capas),
        FILAS_MAX,
        peor["gu"]["max"],
        peor["gu"]["riesgo"],
        peor["gu"]["columnas"],
        peor["gu"]["smax"],
        peor["down"]["max"],
        peor["down"]["riesgo"],
        peor["down"]["columnas"],
        peor["down"]["smax"],
    )
    return {"capas": len(capas), **peor}


def expertos_cuda(
    entrada: str,
    q: torch.Tensor,
    esc: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    orden: torch.Tensor,
    eids: torch.Tensor,
    npp: torch.Tensor,
    y: torch.Tensor,
    pesos: torch.Tensor | None = None,
    bloques: int | None = None,
    fino: bool = False,
) -> torch.Tensor:
    """SK-94 ``entrada`` ("gu" o "down"): escribe en ``y`` [M * TOPK, N] bf16 las filas
    de las posiciones validas de ``orden``. q int8 [M, K]; esc fp32 [M] o [M, 1]; w y
    ws de los 257 expertos; orden, eids, npp del router; pesos fp32 [M] (solo down).
    ``bloques``: otra grilla (da los mismos bits; para las pruebas). ``fino`` (solo
    "gu"; el modelo lo pide hasta ``FILAS_GU8`` filas): la entrada con K partida entre
    los 8 warps del bloque, que da los mismos bits."""
    k, n, topk = FORMAS[entrada]
    m = q.shape[0]
    assert q.dtype == torch.int8 and q.shape[1] == k and q.is_contiguous()
    assert 1 <= m <= FILAS_MAX * SLOTS // topk, m
    assert esc.dtype == torch.float32 and esc.numel() == m and esc.is_contiguous()
    assert w.dtype == torch.int32 and tuple(w.shape) == (EXPERTOS, k // 16, 2 * n)
    assert ws.dtype.itemsize == 2 and tuple(ws.shape) == (EXPERTOS, k // GRUPO, n)
    assert orden.dtype == torch.int32 and orden.numel() >= 16 * BLOQUES_MAX
    assert eids.dtype == torch.int32 and eids.numel() >= BLOQUES_MAX
    assert npp.dtype == torch.int32 and npp.numel() == 1
    assert y.dtype == torch.bfloat16 and tuple(y.shape) == (m * topk, n)
    assert y.is_contiguous()
    g = BLOQUES_POR_SM * _sms(q.device) if bloques is None else bloques
    args = [q, esc, w, ws, orden, eids, npp]
    if entrada == "down":
        assert pesos is not None and pesos.dtype == torch.float32
        assert pesos.numel() == m and pesos.is_contiguous()
        args.append(pesos)
    assert not fino or entrada == "gu", entrada
    _kernel("gu8" if fino else entrada).lanzar((g, 1), [*args, y, m])
    if entrada not in _visto:
        _visto.add(entrada)
        log.info("[Q4 MOE ENTERO] rango %d: primer SK-94 %s (%d filas de entrada)",
                 _rango(), entrada, m)
    return y
