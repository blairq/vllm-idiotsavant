# SPDX-License-Identifier: Apache-2.0
"""PLAN 4.3 del Qwen4: la QSA con la KV int8 de FORMATO_KV.md (``VLLM_Q4_KV_INT8=1``).

Solo el modelo qwen4_exp la instancia (model.py, tambien para la capa del MTP), y solo
con la llave prendida; apagada se construye ``Qwen4ExpQSAAttention`` como siempre. Lo
del 27B (sk18h_*, kv_formato.py, sk18_attn.py, model_executor/) no se toca.

Cambia, contra la clase base:

- ``get_kv_cache_spec``: la KV principal es int8, 516 B por token y cabeza KV (K y V
  rotadas int8 y dos escalas uint16), en bloques K [BS][256] | V [BS][256] |
  esc [BS][2].
  El tamano de bloque de la hibrida sale de esos 516 B: el backend de los caches del
  indexador (``QSAStateBackend.customize_spec``) y el de esta capa convierten el spec
  de un token con ``spec_int8``.
- ``bind_kv_cache``: comprueba el bloque, calcula los multiplicadores de BS y, la
  primera vez, el ``ek`` de la capa desde ``k_norm`` (con su caché en disco); deja una
  linea en el registro por capa y rango (la lee ``pruebas_q4.py --kv-int8``).
- ``_run_qsa``: el indexador igual; la escritura es sk47 (K, V y la q rotada en un
  lanzamiento) y la atencion sk46 (sk45 partido). La salida sale bf16 ya des-rotada: la
  compuerta y ``o_proj`` no cambian.
- Con ``VLLM_Q4_QSA_PREFILL_SK=1`` (apagada por defecto), solo en el prefill (donde sk46
  iria con P = 1): sk57 atiende las filas con pos <= 2050 con la lista causal entera y
  sk58 las otras con la lista del indexador (``atender_prefill``); si ninguna fila pasa
  2050 (``max_seq_len`` <= 2051) el indexador escribe sus caches pero no elige. En la
  capa del MTP siempre elige (sus pasos siguientes reusan la seleccion). Mismos bits.

El indexador y sus caches siguen en bf16.
"""

from __future__ import annotations

from typing import cast

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context
from vllm.idiotsavant import qsa_kv_int8_q4 as _q4
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.kv_cache_interface import KVCacheSpec

from ..common.qsa_cache import QSAForwardMetadata
from .qsa import Qwen4ExpQSAAttention, Qwen4ExpQSAFlashAttentionBackend

logger = init_logger(__name__)


class Qwen4QSAKVInt8Backend(Qwen4ExpQSAFlashAttentionBackend):
    @classmethod
    def customize_spec(cls, spec):
        return _q4.spec_int8(spec)


class Qwen4QSAKVInt8(Qwen4ExpQSAAttention):
    def __init__(self, *, vllm_config: VllmConfig, **kwargs) -> None:
        super().__init__(vllm_config=vllm_config, **kwargs)
        forma = (self.num_heads, self.num_kv_heads, self.head_dim)
        if forma != (_q4.G, 1, _q4.QD):
            raise NotImplementedError(
                f"VLLM_Q4_KV_INT8=1 es para 8 cabezas Q, 1 KV y 256 por placa (TP=2); "
                f"hay {forma}"
            )
        if self.indexer.output_width != _q4.NIDX:
            raise NotImplementedError(
                f"VLLM_Q4_KV_INT8=1 espera {_q4.NIDX} indices por token, "
                f"no {self.indexer.output_width}"
            )
        if vllm_config.model_config.max_model_len > _q4.POS_MAX:
            raise NotImplementedError(
                f"VLLM_Q4_KV_INT8=1 direcciona hasta {_q4.POS_MAX} posiciones"
            )
        self.attn_backend = Qwen4QSAKVInt8Backend
        self._q4_max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self._q4_ek: int | None = None
        self._q4_magias: tuple[int, int] | None = None
        from vllm import envs

        self._q4_prefill_sk = envs.VLLM_Q4_QSA_PREFILL_SK
        self._q4_es_mtp = "mtp" in self.layer_name.split(".")

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return _q4.spec_int8(super().get_kv_cache_spec(vllm_config))

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        super().bind_kv_cache(kv_cache)
        if kv_cache.numel() == 0:
            return
        bs, blk, nb = _q4.bloque(kv_cache)
        rank = get_tensor_model_parallel_rank()
        if self._q4_ek is None:
            self._q4_ek, origen = _q4.ek_capa(self.k_norm.weight)
            logger.info(
                "[Q4 KV int8] %s rank %d: ek=%d (%s, formato %s)",
                self.layer_name, rank, self._q4_ek, origen, _q4.FORMATO_QSA_KV,
            )
        self._q4_magias = _q4.magias(bs)
        logger.info(
            "[Q4 KV int8] %s rank %d: KV int8 %d B por token "
            "(BS %d, BLK %d, %d bloques)",
            self.layer_name, rank, _q4.BYTES_TOKEN, bs, blk, nb,
        )
        if self._q4_prefill_sk:
            if bs > _q4.BS_MAX_PREFILL or nb >= _q4.NB_MAX_PREFILL:
                raise NotImplementedError(
                    f"VLLM_Q4_QSA_PREFILL_SK=1: sk58 pide BS <= {_q4.BS_MAX_PREFILL} y "
                    f"menos de {_q4.NB_MAX_PREFILL} bloques; hay BS {bs}, {nb} bloques"
                )
            logger.info(
                "[Q4 QSA prefill] %s rank %d: prefill por sk57 (causal, %d tokens por "
                "bloque) y sk58 (lista)%s",
                self.layer_name, rank, _q4.NTB_CAUSAL,
                "; el MTP siempre elige" if self._q4_es_mtp else "",
            )

    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            return
        main_metadata = cast(FlashAttentionMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0 or self._q4_ek is None or self._q4_magias is None:
            raise RuntimeError("QSA int8: el caché no esta ligado")

        num_tokens = main_metadata.num_actual_tokens
        side_metadata = cast(
            QSAForwardMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")
        esp = _q4.espacio(query.device, self._q4_max_tokens)
        # Un paso del MTP que reusa la seleccion del paso 0 (skip_topk) no es causal:
        # sigue por sk46 aunque sea largo.
        prefill = (self._q4_prefill_sk and _q4.usa_prefill(num_tokens, esp)
                   and not (self._q4_es_mtp and self.indexer.skip_topk))
        # max_seq_len es una cota de arriba (exacta en prefill): <= NIDX, ninguna fila
        # pasa CAUSAL_MAX y la seleccion no se usa.
        lista = not (prefill and not self._q4_es_mtp
                     and main_metadata.max_seq_len <= _q4.NIDX)
        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            seleccionar=lista,
        )
        if selected.shape != (num_tokens, self.indexer.output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")

        slot = main_metadata.slot_mapping
        t_w = slot.shape[0]
        if t_w < num_tokens or t_w > query.shape[0]:
            raise RuntimeError(f"QSA int8: {t_w} slots para {num_tokens} tokens")
        mbs, m64 = self._q4_magias
        _q4.escribir(
            query[:t_w], key[:t_w], value[:t_w], slot, self.kv_cache, self._q4_ek,
            esp, m64,
        )
        if prefill:
            _q4.atender_prefill(
                num_tokens,
                self.kv_cache,
                self.topk_indices_buffer[:num_tokens],
                side_metadata.token_to_req[:num_tokens],
                main_metadata.block_table,
                side_metadata.logical_positions[:num_tokens],
                output,
                esp,
                mbs,
                lista=lista,
                causales=_q4.causales_al_menos(num_tokens,
                                               main_metadata.max_seq_len),
            )
        else:
            _q4.atender(
                num_tokens,
                self.kv_cache,
                self.topk_indices_buffer[:num_tokens],
                side_metadata.token_to_req[:num_tokens],
                main_metadata.block_table,
                output,
                esp,
                mbs,
            )
        if output.shape[0] > num_tokens:
            output[num_tokens:].zero_()

    def _run_qsa_sig(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate: torch.Tensor,
        signos: torch.Tensor,
        gscale: torch.Tensor,
        q_out: torch.Tensor,
        esc_out: torch.Tensor,
    ) -> None:
        """Camino fusionado sk46_qsa_partes_sig (Fusión #3): escribe directo (q_out, esc_out)
        para o_proj sin buffer attn_output ni lanzamiento sk61bf en decode/verificacion."""
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            q_out.zero_()
            esc_out.zero_()
            return
        main_metadata = cast(FlashAttentionMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0 or self._q4_ek is None or self._q4_magias is None:
            raise RuntimeError("QSA int8: el caché no esta ligado")

        num_tokens = main_metadata.num_actual_tokens
        side_metadata = cast(
            QSAForwardMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")
        esp = _q4.espacio(query.device, self._q4_max_tokens)
        prefill = (self._q4_prefill_sk and _q4.usa_prefill(num_tokens, esp)
                   and not (self._q4_es_mtp and self.indexer.skip_topk))
        lista = not (prefill and not self._q4_es_mtp
                     and main_metadata.max_seq_len <= _q4.NIDX)
        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            seleccionar=lista,
        )
        if selected.shape != (num_tokens, self.indexer.output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")

        slot = main_metadata.slot_mapping
        t_w = slot.shape[0]
        if t_w < num_tokens or t_w > query.shape[0]:
            raise RuntimeError(f"QSA int8: {t_w} slots para {num_tokens} tokens")
        mbs, m64 = self._q4_magias
        _q4.escribir(
            query[:t_w], key[:t_w], value[:t_w], slot, self.kv_cache, self._q4_ek,
            esp, m64,
        )
        from vllm.idiotsavant import a8_q4, sig_q4

        if prefill:
            tmp_out = torch.empty(
                (num_tokens, self.num_heads, self.head_dim),
                dtype=query.dtype,
                device=query.device,
            )
            _q4.atender_prefill(
                num_tokens,
                self.kv_cache,
                self.topk_indices_buffer[:num_tokens],
                side_metadata.token_to_req[:num_tokens],
                main_metadata.block_table,
                side_metadata.logical_positions[:num_tokens],
                tmp_out,
                esp,
                mbs,
                lista=lista,
                causales=_q4.causales_al_menos(num_tokens,
                                               main_metadata.max_seq_len),
            )
            qp, ep = sig_q4.sig_q8_cuda(
                tmp_out.view(num_tokens, -1), gate[:num_tokens], signos, gscale
            )
            q_out[:num_tokens].copy_(qp)
            esc_out[:num_tokens].copy_(ep)
        else:
            sg_b = a8_q4.empaquetar_signos_bits(signos)
            g_fila = a8_q4._fila_lista(gate[:num_tokens])
            _q4.atender_sig(
                num_tokens,
                self.kv_cache,
                self.topk_indices_buffer[:num_tokens],
                side_metadata.token_to_req[:num_tokens],
                main_metadata.block_table,
                g_fila,
                sg_b,
                q_out[:num_tokens],
                esc_out[:num_tokens],
                gscale,
                esp,
                mbs,
            )
        if q_out.shape[0] > num_tokens:
            q_out[num_tokens:].zero_()
            esc_out[num_tokens:].zero_()
