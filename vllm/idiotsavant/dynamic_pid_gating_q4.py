# SPDX-License-Identifier: Apache-2.0
"""PN115 del Qwen4: el control de admisión con los bloques de KV bien contados.

Copia y parte de ``dynamic_pid_gating.PIDAdmissionController`` (la del 27B queda
igual). Con grupos de KV de distinto tipo (atención y GDN), el ``block_size`` de
``cache_config`` no es el de ningún grupo y el de los grupos ``MambaSpec`` es
``max_model_len``: un pedido con ``pending`` tokens pide, por cada grupo que
crece con el pedido, ``ceil(pending / block_size)`` bloques.

``planificador_q4.instalar`` pone esta clase como la instancia única cuando el
modelo servido es el Qwen4.
"""
from __future__ import annotations

from typing import Any

from vllm.idiotsavant import dynamic_pid_gating as _base


def bloques_de_grupos(kv_cache_config: Any) -> list[int]:
    """Tamaños de bloque de los grupos de KV que crecen con el pedido.

    Los grupos ``MambaSpec`` (GDN) tienen un bloque fijo por pedido: no cuentan.
    """
    from vllm.v1.kv_cache_interface import MambaSpec

    out: list[int] = []
    for g in getattr(kv_cache_config, "kv_cache_groups", None) or []:
        spec = getattr(g, "kv_cache_spec", None)
        if spec is None or isinstance(spec, MambaSpec):
            continue
        bs = int(getattr(spec, "block_size", 0) or 0)
        if bs > 0:
            out.append(bs)
    return out


def bloques_pedidos(pending: int, group_block_sizes: list[int],
                    block_size: int) -> int:
    """Bloques que piden ``pending`` tokens: suma por grupo de ceil(pending/bs).

    Sin grupos, un solo grupo de ``block_size`` (lo de ``cache_config``)."""
    tamanos = group_block_sizes or [block_size]
    return sum((pending + bs - 1) // bs for bs in tamanos)


class PIDAdmissionControllerQ4(_base.PIDAdmissionController):
    """Admisión por headroom de KV con los bloques por grupo (Qwen4)."""

    def __init__(self) -> None:
        super().__init__()
        self.group_block_sizes: list[int] = []

    def init_from_scheduler(self, scheduler: Any) -> None:
        if self.is_initialized_from_vllm:
            return
        kv_mgr = getattr(scheduler, "kv_cache_manager", None)
        self.group_block_sizes = bloques_de_grupos(
            getattr(kv_mgr, "kv_cache_config", None))
        super().init_from_scheduler(scheduler)
        if self.group_block_sizes:
            self.block_size = max(self.group_block_sizes)
            _base.log.info("[PN115] Qwen4: bloques por grupo de KV %s "
                           "(sin los MambaSpec)", self.group_block_sizes)

    def should_gate_waiting(self, request: Any, scheduler: Any) -> bool:
        """``PIDAdmissionController.should_gate_waiting`` con los bloques por
        grupo; el resto, la misma lógica (copiada: la del 27B no se toca)."""
        if not self.enabled:
            return False
        self.init_from_scheduler(scheduler)

        running = getattr(scheduler, "running", []) or []
        num_running = len(running) + getattr(
            scheduler, "num_waiting_for_streaming_input", 0)

        if self.is_high_priority(request):
            self.bypass_count += 1
            if _base.PROM_PID_BYPASS_TOTAL:
                _base.PROM_PID_BYPASS_TOTAL.inc()
            return False

        if num_running == 0:
            return False

        if self.max_concurrent_prefills > 0:
            prefilling = sum(1 for r in running if _base._is_prefilling(r))
            if prefilling >= self.max_concurrent_prefills:
                npt = getattr(request, "num_prompt_tokens", None)
                corto = (self.short_prompt_tokens > 0 and npt is not None
                         and npt <= self.short_prompt_tokens)
                if not corto and self._faltan_pocos(request, scheduler):
                    corto = True
                    self.faltan_bypass += 1
                if not corto:
                    self.gated_by_prefill += 1
                    if _base.PROM_PID_GATED_PREFILL:
                        _base.PROM_PID_GATED_PREFILL.inc()
                    return self._gate()
                self.short_bypass += 1
                if _base.PROM_PID_SHORT_BYPASS:
                    _base.PROM_PID_SHORT_BYPASS.inc()

        if num_running < max(1, self.min_concurrency):
            return False

        if self.latency_pid_enabled and self.current_concurrency_limit > 0:
            limit = min(
                self.current_concurrency_limit,
                getattr(scheduler, "max_num_running_reqs",
                        self.current_concurrency_limit),
            )
            if num_running >= limit:
                return self._gate()

        if not self.kv_gating_enabled:
            return False

        kv_mgr = getattr(scheduler, "kv_cache_manager", None)
        block_pool = (getattr(kv_mgr, "block_pool", None)
                      if kv_mgr is not None else None)
        if block_pool is None:
            return False
        try:
            free_blocks = int(block_pool.get_num_free_blocks())
        except Exception:
            return False
        total_blocks = self.total_gpu_blocks or int(
            getattr(block_pool, "num_gpu_blocks", 0) or 0)
        if total_blocks <= 0:
            return False

        safety_blocks = max(
            int(getattr(kv_mgr, "watermark_blocks", 0) or 0),
            int(total_blocks * self.safety_headroom_ratio),
        )
        pending = max(0, getattr(request, "num_tokens", 0)
                      - getattr(request, "num_computed_tokens", 0))
        if self.max_batched_tokens > 0:
            pending = min(pending, self.max_batched_tokens)
        req_blocks = bloques_pedidos(pending, self.group_block_sizes,
                                     self.block_size or 16)
        if (free_blocks - req_blocks) < safety_blocks:
            return self._gate()
        return False


def instalar() -> PIDAdmissionControllerQ4:
    """Pone la instancia única del control de admisión en la clase del Qwen4."""
    actual = _base.PIDAdmissionController._instance
    if isinstance(actual, PIDAdmissionControllerQ4):
        return actual
    nueva = PIDAdmissionControllerQ4()
    _base.PIDAdmissionController._instance = nueva
    if actual is not None:
        _base.log.warning("[PN115] Qwen4: la instancia del 27B ya existia; "
                          "se reemplaza antes de su primer uso por el planificador")
    return nueva
