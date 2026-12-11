# SPDX-License-Identifier: Apache-2.0
"""Lo del Qwen4 en el planificador, elegido una vez al iniciarlo.

``Scheduler.__init__`` llama a ``instalar(self)`` (una línea). Con el 27B no hace
nada. Con el Qwen4:

* PN115: el control de admisión pasa a ``PIDAdmissionControllerQ4`` (bloques por
  grupo de KV, sin los ``MambaSpec``).
* PN172: si ``VLLM_ISV_PN172_DESALOJO_SESION`` no es 0, la cola libre y el gestor de
  KV pasan a sus subclases, que avisan a ``desalojo_sesion`` quién pide y quién
  libera, y toman salteando los bloques protegidos del hilo principal.
"""
from __future__ import annotations

import logging
from typing import Any

from vllm.idiotsavant import desalojo_sesion as _g172
from vllm.idiotsavant.es_qwen4 import es_qwen4
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

log = logging.getLogger("idiotsavant.planificador_q4")


class FreeKVCacheBlockQueueQ4(FreeKVCacheBlockQueue):
    """PN172: toma salteando protegidos; marca los cacheados que vuelven."""

    def popleft_n(self, n: int):
        return _g172.tomar(self, n, super().popleft_n)

    def append_n(self, blocks) -> None:
        # En BlockPool.free_blocks, append_n recibe solo los bloques cacheados.
        for b in blocks:
            _g172.al_liberar(b)
        super().append_n(blocks)


class KVCacheManagerQ4(KVCacheManager):
    """PN172: el rol del pedido que pide o libera bloques."""

    def allocate_slots(self, request, *args, **kwargs):
        _g172.pidiendo(request)
        return super().allocate_slots(request, *args, **kwargs)

    def free(self, request) -> None:
        _g172.liberando(request)
        try:
            super().free(request)
        finally:
            _g172.liberando(None)


def instalar(scheduler: Any) -> bool:
    """Devuelve True si el modelo es el Qwen4 (y se instaló lo suyo)."""
    vllm_config = getattr(scheduler, "vllm_config", None)
    if not es_qwen4(getattr(vllm_config, "model_config", None)):
        return False
    from vllm.idiotsavant import dynamic_pid_gating_q4

    dynamic_pid_gating_q4.instalar()
    prendido = _g172.pedido_por_entorno()
    _g172.activar(prendido)
    kv_mgr = getattr(scheduler, "kv_cache_manager", None)
    if prendido and kv_mgr is not None:
        if type(kv_mgr) is KVCacheManager:
            kv_mgr.__class__ = KVCacheManagerQ4
        cola = kv_mgr.block_pool.free_block_queue
        if type(cola) is FreeKVCacheBlockQueue:
            cola.__class__ = FreeKVCacheBlockQueueQ4
        log.info("[PN172] Qwen4: gestor %s, cola %s", type(kv_mgr).__name__,
                 type(cola).__name__)
    return True
