# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp model."""

import os
from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.idiotsavant import captura_taps_q4 as _captura  # [Q4 captura taps]
from vllm.idiotsavant import opciones as _g179  # [PN179: taps del borrador]
from vllm.idiotsavant import volcado_capas_q4 as _volcado  # [Q4 volcado]
from vllm.model_executor.layers.fused_moe.utils import (
    is_model_fused_shared_expert_compatible,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,  # [PN179: taps del borrador]
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,  # [PN179: taps del borrador]
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from ..config import Qwen4ExpConfig
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
from .ple_layer import Qwen4ExpPLELayer
from .qsa import Qwen4ExpQSAAttention


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return ``None`` for weights excluded from Qwen4Exp ModelOpt-FP4."""

    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its ``attn`` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's persistent ``_k_scale``/``_v_scale`` buffers.
    """

    scale_suffixes = {
        "k_proj.k_scale": "_k_scale",
        "k_proj.output_scale": "_k_scale",
        "attn.k_scale": "_k_scale",
        "attn._k_scale": "_k_scale",
        "k_scale": "_k_scale",
        "_k_scale": "_k_scale",
        "v_proj.v_scale": "_v_scale",
        "v_proj.output_scale": "_v_scale",
        "attn.v_scale": "_v_scale",
        "attn._v_scale": "_v_scale",
        "v_scale": "_v_scale",
        "_v_scale": "_v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# The checkpoint keeps down and injection projections separate; runtime packs
# them into adjacent logical shards of one MergedColumnParallelLinear.
_HC_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
    }
)


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen4Exp HC validation."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        parallel_config = vllm_config.parallel_config
        if parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError(
                "Qwen4Exp HC does not support sequence-parallel MoE"
            )
        config = vllm_config.model_config.hf_text_config
        # [PLAN 4.2 qwen4] Con VLLM_Q4_ROUTER_SK=1 y la forma del kernel: router
        # SK-43bf y el compartido como experto 256 (vllm/idiotsavant/moe_q4.py).
        from vllm.idiotsavant import moe_q4

        q4_moe = moe_q4.aplica(vllm_config, config, prefix)
        if q4_moe:
            nn.Module.__init__(self)
            moe_q4.construir(self, vllm_config, prefix)
            # [Q4 A8] los expertos del tronco se reempaquetan para entrada int8
            from vllm.idiotsavant import a8_q4

            a8_q4.preparar_moe(self, prefix)
        else:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.q4_moe = q4_moe
        self.q4_a8 = False  # [Q4 A8] lo prende a8_q4.instalar al cargar
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        if self.q4_a8:  # [Q4 A8] entrada int8 rotada (vllm/idiotsavant/a8_q4.py)
            from vllm.idiotsavant import a8_q4

            return a8_q4.moe_adelante(self, hidden_states)
        if self.q4_moe:
            from vllm.idiotsavant import moe_q4

            return moe_q4.adelante(self, hidden_states)
        return super().forward(hidden_states, already_sequence_parallel)


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)
        if vllm_config.parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError(
                "Qwen4Exp HC does not support sequence-parallel MoE"
            )
        self.ple: Qwen4ExpPLELayer | None = None
        ple_layer_ids = config.ple_layer_ids
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
            )

        if layer_type == "linear_attention":
            # [PLAN 4.3 qwen4] Con VLLM_Q4_GEMM_JUNTAS=1, la subclase que lee
            # in_proj_ba dentro del Marlin de in_proj_qkvz (gdn_juntas.py).
            from vllm import envs

            from .gdn_q4 import Qwen4GDN

            gdn_cls = Qwen4GDN
            if envs.VLLM_Q4_GEMM_JUNTAS:
                from .gdn_juntas import Qwen4GDNJuntas

                gdn_cls = Qwen4GDNJuntas
            self.linear_attn = gdn_cls(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
            )
        elif layer_type == "full_attention":
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=model_config,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                )
            else:
                # [PLAN 4.3 qwen4] Con VLLM_Q4_KV_INT8=1, la subclase con la KV int8
                # (qsa_kv_int8.py); tambien en la capa del MTP, que usa este decoder.
                from vllm import envs

                qsa_cls = Qwen4ExpQSAAttention
                if envs.VLLM_Q4_QSA_PREFILL_SK and not envs.VLLM_Q4_KV_INT8:
                    # sk57/sk58 leen la KV int8: sin ella la llave no haria nada.
                    raise NotImplementedError(
                        "VLLM_Q4_QSA_PREFILL_SK=1 pide VLLM_Q4_KV_INT8=1"
                    )
                if envs.VLLM_Q4_KV_INT8:
                    from .qsa_kv_int8 import Qwen4QSAKVInt8

                    qsa_cls = Qwen4QSAKVInt8
                self.self_attn = qsa_cls(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        mlp_only_layers = getattr(config, "mlp_only_layers", [])
        num_experts = getattr(config, "num_experts", 0) or 0
        absolute_layer_id = self.layer_idx + 1
        is_moe_layer = self.layer_idx not in mlp_only_layers and (
            num_experts > 0 and absolute_layer_id % config.decoder_sparse_step == 0
        )
        if is_moe_layer:
            self.mlp = Qwen4ExpSparseMoeBlock(
                vllm_config=vllm_config, prefix=f"{prefix}.mlp"
            )
        else:
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        # [Q4 AR MoE] Con VLLM_Q4_AR_MOE_I8=1 la suma entre placas del MoE sale del
        # runner y va por SK-24bf (vllm/idiotsavant/ar_q4.py).
        from vllm import envs as _envs

        # [Q4 AR att] lo prende placas_q4.al_cargar: la atencion se suma aca.
        self.q4_ar_att = False
        self.q4_ar_moe = False
        if is_moe_layer and _envs.VLLM_Q4_AR_MOE_I8:
            from vllm.idiotsavant import ar_q4

            self.q4_ar_moe = ar_q4.preparar(self.mlp, vllm_config, prefix)

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )
        _volcado.preparar(self)  # [Q4 volcado]

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        tap: list[torch.Tensor] | None = None,  # [PN179: taps del borrador]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_hc = self.attn_hyper_connection
        if self.layer_idx == 0 and _volcado.HUELLAS:  # [diag huellas] la entrada
            torch.ops.vllm.q4_huella(hidden_states, 0, "entrada", self.q4_testigo)
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            if tap is not None:  # [PN179: el residuo de antes de sumarle el PLE]
                tap.append(hidden_states)
            ple_out = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
            )
            _volcado.marcar(self, self.layer_idx, "ple", ple_out)
            hidden_states = hidden_states + ple_out

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)
        if tap is not None:  # [PN179: el residuo que llega, lo que lee y lo leido]
            if not tap:
                tap.append(hidden_states)
            tap += (block_input, hidden_states)
        _volcado.marcar(self, self.layer_idx, "lect_att", block_input)

        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type == "full_attention":
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")
        if self.q4_ar_att:  # [Q4 AR att] o_proj / out_proj con reduce_results=False
            from vllm.idiotsavant import placas_q4

            if _volcado.HUELLAS:  # [diag huellas] la parte de este rango, sin sumar
                torch.ops.vllm.q4_huella(attn_out, self.layer_idx, "att_pre",
                                         self.q4_testigo)
            attn_out = placas_q4.suma_att(attn_out)
        _volcado.marcar(self, self.layer_idx, "att", attn_out)

        mlp_hc = self.mlp_hyper_connection
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        _volcado.marcar(self, self.layer_idx, "lect_moe", block_input)
        mlp_out = self.mlp(block_input)
        if self.q4_ar_moe:
            _volcado.marcar(self, self.layer_idx, "moe_pre", mlp_out)
            mlp_out = torch.ops.vllm.idiotsavant_q4_ar_moe(mlp_out)
        _volcado.marcar(self, self.layer_idx, "moe", mlp_out)
        return hidden_states, mlp_out, injection


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, Qwen4ExpSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "query_start_loc": 0,
        "ngram_context": 0,
        "deepstack_input_embeds": 0,
    }
)
class Qwen4ExpModel(nn.Module, EagleModelMixin):  # [PN179: taps del borrador]
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _HC_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        # [Q4 volcado] diagnostico (VLLM_Q4_VOLCADO_CAPAS, volcado_capas_q4.py)
        if _volcado.ACTIVO:
            from vllm.logger import init_logger

            _volcado.preparar(self)
            if _volcado.PREFILL:
                init_logger(__name__).info(
                    "[Q4 volcado] por capa y etapa, cada prefill, en %s",
                    os.environ.get("VLLM_Q4_VOLCADO_CAPAS"))
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.vocab_size = config.vocab_size
        # [PN179: taps del borrador] Cual de los candidatos es el tap lo decide el
        # gate G4 de qwen4; hasta entonces vale el primero, "media".
        self.tap_hc = _g179.actual().tap_hc
        if self.tap_hc.startswith("stream") and (
            int(self.tap_hc[6:]) >= config.hc_count
        ):
            raise ValueError(f"tap_hc={self.tap_hc!r} con hc_count={config.hc_count}")
        from vllm.logger import init_logger

        # [PN179] Una linea por rango: la fila "llave tap" de pruebas_q4.py la lee.
        init_logger(__name__).info("[PN179] tap_hc=%s", self.tap_hc)
        # [Q4 captura taps] VLLM_Q4_CAPTURA_TAPS: los taps del borrador sin especular
        self._captura_capas: dict[int, int] = {}
        self._captura_buf: torch.Tensor | None = None
        if _captura.ACTIVO:
            self._captura_capas, self._captura_buf = _captura.preparar(
                config.num_hidden_layers,
                config.hidden_size,
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.model_config.dtype,
            )
            init_logger(__name__).info(
                "[Q4 captura taps] %s en las capas %s, en %s",
                _captura.TOMA,
                sorted(self._captura_capas),
                _captura.carpeta(),
            )
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type == "full_attention"
            and getattr(config, "indexer_n_heads", None) is not None
        )
        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)
        # [Q4 EMB P2P] VLLM_Q4_EMB_P2P: la suma del embedding entre placas por P2P
        # propio con menos de 64 filas (vllm/idiotsavant/cruces_q4.py).
        self.q4_emb_p2p = False
        from vllm import envs as _envs

        if _envs.VLLM_Q4_EMB_P2P:
            from vllm.idiotsavant import cruces_q4

            self.q4_emb_p2p = cruces_q4.exigir_emb(self.embed_tokens)

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.is_fused_shared_expert_enabled = is_model_fused_shared_expert_compatible(
            self.layers,
            Qwen4ExpSparseMoeBlock,
            "mlp",
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=torch.bfloat16,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.q4_emb_p2p:
            from vllm.idiotsavant import cruces_q4

            return cruces_q4.embedding(self.embed_tokens, input_ids)
        return self.embed_tokens(input_ids)

    def describir_attn_in_next(self) -> str:
        """[PN179] La linea del registro que lee pruebas_q4.py (fila ``llave tap``)."""
        lecturas = [
            layer.attn_hyper_connection
            for layer in self.layers[self.start_layer : self.end_layer]
        ]
        int8 = sum(hc.hc_int8 for hc in lecturas)
        como = "releida en bf16" if int8 else "la servida (bf16)"
        return (
            f"[PN179] attn_in_next: HC int8 en {int8} de {len(lecturas)} lecturas de "
            f"atencion; la toma es {como}"
        )

    def _tap_hc(  # [PN179: taps del borrador]
        self,
        residuo: torch.Tensor,
        entrada: torch.Tensor,
        bloque: torch.Tensor | None,
        mezcla: torch.Tensor | None = None,
        leido: torch.Tensor | None = None,
        lectura: GatedResidual | None = None,
        toma: str | None = None,
    ) -> torch.Tensor:
        """El tap de un id: de las senales de esa frontera, la que pide ``tap_hc``.

        Args:
            residuo: residuo de ``hc_count`` streams que deja la capa ``id - 1``
                (para el id 0, los embeddings repetidos).
            entrada: lo que lee la subcapa siguiente (la lectura de la HC de atencion
                de la capa ``id``; despues de la ultima capa, el mezclador final).
            bloque: salida del bloque MoE de la capa ``id - 1``; ``None`` en el id 0.
            mezcla: el mezclador final sobre ``residuo``, si ya esta calculado.
            leido: el residuo que leyo ``lectura`` (con la PLE de la capa sumada).
            lectura: la HC que dio ``entrada``.
            toma: otra senal que ``tap_hc`` (la captura de VLLM_Q4_CAPTURA_TAPS).
        """
        hidden_size = self.config.hidden_size
        tap_hc = toma or self.tap_hc
        if tap_hc == "attn_in_next":
            # La de SGLang (qwen4_exp.py _prepare_attn_stage, ids + 1): ``entrada``
            # en bf16. Con la HC int8 se relee en bf16 en toda T, asi el prefill y la
            # verificacion salen de la misma cuenta.
            if lectura is not None and lectura.hc_int8:
                assert leido is not None
                return lectura.lectura_bf16(leido)
            return entrada
        if tap_hc == "media":
            streams = residuo.float().unflatten(-1, (-1, hidden_size))
            return streams.mean(-2).to(residuo.dtype)
        if tap_hc == "entrada":
            return entrada
        if tap_hc == "bloque":
            return residuo[:, :hidden_size].clone() if bloque is None else bloque
        if tap_hc == "mezclador":
            if mezcla is None:
                assert self.hyper_connection_mixer is not None
                _, mezcla, _ = self.hyper_connection_mixer.mix(residuo)
            return mezcla
        stream = int(tap_hc[6:])
        return residuo[:, stream * hidden_size : (stream + 1) * hidden_size].clone()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            # [HC a8] con VLLM_Q4_HC_A8=1 el repeat lo hace la primera lectura (SK-81)
            if not getattr(self, "hc_rep", False):
                hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        block_output = None
        injection = None
        last_layer = None
        # [PN179: taps del borrador] El id i es la salida de la capa i - 1 (el 0, los
        # embeddings). El residuo no se materializa de mas: lo muestra la capa i, que
        # lo lee igual. Sin taps pedidos no se hace nada.
        aux_hidden_states: list[torch.Tensor] = []
        bloque = None
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            tap = [] if layer_idx in self.aux_hidden_state_layers else None  # [PN179]
            captura = self._captura_capas.get(layer_idx)  # [Q4 captura taps]
            if captura is not None:
                tap = []
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                tap=tap,  # [PN179]
            )
            if tap is not None and layer_idx in self.aux_hidden_state_layers:  # [PN179]
                aux_hidden_states.append(
                    self._tap_hc(
                        tap[0],
                        tap[1],
                        bloque,
                        None,
                        tap[2],
                        layer.attn_hyper_connection,
                    )
                )
            if captura is not None:  # [Q4 captura taps]
                assert tap is not None and self._captura_buf is not None
                _captura.guardar(
                    self._captura_buf,
                    captura,
                    self._tap_hc(
                        tap[0],
                        tap[1],
                        bloque,
                        None,
                        tap[2],
                        layer.attn_hyper_connection,
                        toma=_captura.TOMA,
                    ),
                )
            _volcado.marcar(self, layer_idx, "salida_h", hidden_states)
            _volcado.marcar(self, layer_idx, "salida_b", block_output)
            bloque = block_output  # [PN179]
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        # [PN179: taps del borrador] Despues de la ultima capa la subcapa siguiente es
        # el mezclador final, que ya esta calculado.
        if len(self.layers) in self.aux_hidden_state_layers:
            aux_hidden_states.append(
                self._tap_hc(
                    multi_hidden,
                    sample_hidden_states,
                    bloque,
                    sample_hidden_states,
                    multi_hidden,
                    final_mixer,
                )
            )
        if aux_hidden_states:
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            enabled=self.is_fused_shared_expert_enabled,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={substr: None for substr in skip_substrs}
        )
        # The final HC mixer only exists on the last PP rank; earlier ranks
        # must drop its checkpoint weights instead of failing to place them.
        ignore_prefixes = (
            None
            if self.hyper_connection_mixer is not None
            else ["hyper_connection_mixer."]
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=ignore_prefixes,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=mapper,
        )
        return loaded


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsEagle3,  # [PN179: taps del borrador]
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        if vllm_config.cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen4Exp currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # [Q4 lm_head] VLLM_Q4_LM_HEAD_BF16: una clase que PN139/PN77 no tocan.
        from vllm.idiotsavant import lm_head_q4

        self.lm_head = lm_head_q4.clase()(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)

    def process_weights_after_loading(self) -> None:
        # [PLAN 4.3 qwen4] GEMM juntas, una vez, despues del repack de Marlin.
        from vllm import envs

        # [Q4 A8] checkpoint entrada_q4: kernels y escalas, antes de juntar.
        from vllm.idiotsavant import a8_q4

        a8_q4.al_cargar(
            self,
            self.vllm_config.model_config.hf_config,
            self.vllm_config.parallel_config.tensor_parallel_size,
        )
        if envs.VLLM_Q4_GEMM_JUNTAS:
            from vllm.idiotsavant import gemm_juntas_q4

            gemm_juntas_q4.juntar_modelo(self)
        # [SK-70] el GDN en decode sin rellenos o en un kernel (despues de juntar).
        if (envs.VLLM_Q4_GDN_SIN_CEROS or envs.VLLM_Q4_GDN_SK70
                or envs.VLLM_Q4_GDN_SK71):
            from vllm.idiotsavant import gdn_sk70_q4

            gdn_sk70_q4.al_cargar(self)
        # [HC int8] pesos de la HC en int8 w8fh (cache en disco), 1 fila por SK-55.
        if envs.VLLM_Q4_HC_INT8:
            from vllm.idiotsavant import hc_int8_q4

            hc_int8_q4.al_cargar(self)
        # [Q4 GEMV] lineales W4A8 de 1 o 2 filas por SK-60 (despues de juntar).
        if envs.VLLM_Q4_GEMV:
            from vllm.idiotsavant import gemv_q4

            gemv_q4.al_cargar(self)
        # [Q4 AR att] la suma de la atencion en el decoder (SK-24bf con pocas filas).
        if envs.VLLM_Q4_AR_ATT:
            from vllm.idiotsavant import placas_q4

            placas_q4.al_cargar(self)
        # [Q4 SIG] compuerta de la QSA + entrada int8 de o_proj por SK-61bf.
        if envs.VLLM_Q4_QSA_SIG:
            from vllm.idiotsavant import sig_q4

            sig_q4.al_cargar(self)
        # [Q4 SUMA SLOTS] suma de los 9 slots del MoE y entre placas por SK-24bfs.
        if envs.VLLM_Q4_SUMA_SLOTS:
            from vllm.idiotsavant import suma_slots_q4

            suma_slots_q4.al_cargar(self)
        # [Q4 ROUTER M] router de 1 a 8 filas por SK-43bfm.
        if envs.VLLM_Q4_ROUTER_M:
            from vllm.idiotsavant import moe_q4

            moe_q4.al_cargar_m()
        # [Q4 MOE ENTERO] expertos del MoE A8 de 1 a 16 filas por SK-94.
        if envs.VLLM_Q4_MOE_ENTERO:
            from vllm.idiotsavant import moe_entero_q4

            moe_entero_q4.al_cargar(self)
        # [Q4 QSA topk] la seleccion estable va por SK-95: el kernel se carga aca, antes
        # de grabar los grafos (DECISIONES 61).
        if envs.VLLM_Q4_QSA_TOPK_ESTABLE and next(self.parameters()).is_cuda:
            from vllm.idiotsavant import qsa_topk_q4

            qsa_topk_q4.cargar()
        # [Q4 volcado decode] diagnostico: anillos por capa de los pasos de 1 fila.
        if _volcado.DECODE:
            from vllm.logger import init_logger

            cfg = self.model.config
            pedido = _volcado.preparar_decode(
                next(self.parameters()).device, cfg.num_hidden_layers,
                cfg.hidden_size, torch.bfloat16)
            init_logger(__name__).info(
                "[Q4 volcado decode] %d capas x %s, %d pasos de 1 fila en la placa "
                "(%d MB), en %s", cfg.num_hidden_layers, "/".join(_volcado.ETAPAS_DEC),
                _volcado.PASOS_DEC, pedido >> 20, _volcado.DECODE)
        # [SK-91] orden por experto determinista con mas de 16 filas: el unico del
        # MoE propio (DECISIONES fila 41).
        if any(getattr(m, "q4_moe", False) for m in self.modules()):
            from vllm.idiotsavant import moe_q4

            moe_q4.al_cargar_91()
        # [Q4 lm_head int8] int8rg con entrada rotada e int8 (SK-42bf + SK-56).
        if envs.VLLM_Q4_LM_HEAD_INT8:
            from vllm.idiotsavant import lm_head_int8_q4
            from vllm.logger import init_logger

            init_logger(__name__).info(lm_head_int8_q4.al_cargar(
                self.lm_head, self.vllm_config.model_config.model))
        # [Q4 PLE proy int8] key_proj + value_proj en int8 (SK-42bf + SK-56).
        if envs.VLLM_Q4_PLE_PROY_INT8:
            from vllm.idiotsavant import ple_proy_int8_q4
            from vllm.logger import init_logger

            linea = ple_proy_int8_q4.al_cargar(self)
            if linea:
                init_logger(__name__).info(linea)
        # [Q4 lm_head] lo que dejo el recorrido del cargador (PN139/PN77), mirado en
        # el objeto: pruebas_q4.py lo lee del registro (fila lm_head).
        if hasattr(self.lm_head, "quant_method"):
            from vllm.idiotsavant import lm_head_q4
            from vllm.logger import init_logger

            init_logger(__name__).info(lm_head_q4.describir(self.lm_head))
        # [Q4 marlin_s16] si la extension de PN130 (Marlin W4A8 con escalas int16 con
        # signo) cargo en este proceso: su "cargada" va por un logger sin salida a INFO
        # y solo la falta se veia. pruebas_q4.py lo lee del registro (fila marlin_s16).
        from vllm.idiotsavant import lm_head_q4, marlin_s16
        from vllm.logger import init_logger

        init_logger(__name__).info(lm_head_q4.describir_marlin_s16(marlin_s16))
        # [PN179] con la toma attn_in_next, de donde sale (fila "llave tap").
        if self.model.tap_hc == "attn_in_next":
            init_logger(__name__).info(self.model.describir_attn_in_next())

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        # Forward kwargs unchanged so the runner's _maybe_add_ngram_kwargs
        # path (query_start_loc / ngram_context) reaches Qwen4ExpModel.
        if _volcado.ACTIVO:  # [Q4 volcado] fuera del tronco compilado
            _volcado.abrir(kwargs.get("query_start_loc"), positions.shape[-1])
        salida = self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )
        if _volcado.ACTIVO:
            _volcado.cerrar()
        return salida

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        return (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),
            MambaSpec(
                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
                tp_replicated=True,
            ),
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        # [Q4 soltar carga] VLLM_Q4_SOLTAR_CARGA (DECISIONES 62); apagada, nada.
        from vllm.idiotsavant import carga_q4

        with carga_q4.soltando(self.model_config.model):
            return loader.load_weights(weights, mapper=mapper)


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    Qwen4ExpMixtureOfExperts,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ]
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def process_weights_after_loading(self) -> None:
        # [PLAN 4.3 qwen4] El cargador llama el hook solo en el modelo de arriba
        # (model_loader/utils.py): se lo pasa al Qwen4ExpForCausalLM de adentro.
        language_model = getattr(self, "language_model", None)
        if isinstance(language_model, Qwen4ExpForCausalLM):
            language_model.process_weights_after_loading()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "visual"),
                )
            from vllm.idiotsavant import visual_exacta_q4

            visual_exacta_q4.exactas(self.visual)

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        if not get_pp_group().is_first_rank and self.use_deepstack:
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        if _volcado.ACTIVO:  # [Q4 volcado] fuera del tronco compilado
            _volcado.abrir(kwargs.get("query_start_loc"), positions.shape[-1])
        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if _volcado.ACTIVO:
            _volcado.cerrar()
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        # [Q4 soltar carga] VLLM_Q4_SOLTAR_CARGA (DECISIONES 62); apagada, nada.
        from vllm.idiotsavant import carga_q4

        with carga_q4.soltando(self.model_config.model):
            return loader.load_weights(weights, mapper=mapper)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]
