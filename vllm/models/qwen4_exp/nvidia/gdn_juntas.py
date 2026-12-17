# SPDX-License-Identifier: Apache-2.0
"""PLAN 4.3 del Qwen4: el GDN con in_proj_ba dentro del Marlin de in_proj_qkvz.

Solo el modelo qwen4_exp la instancia, y solo con ``VLLM_Q4_GEMM_JUNTAS=1``; apagada
construye ``Qwen4GDN`` (gdn_q4.py) como siempre. Lo que usa la 27B
(qwen_gdn_linear_attn.py) no se toca.

Hasta que ``gemm_juntas_q4.juntar_modelo`` une los pesos (al terminar la carga),
``_q4_juntas`` es None y el forward es el de la clase base. Despues, la proyeccion de
entrada es un solo Marlin y qkvz y ba son vistas de su salida; el resto es una copia
del ``forward_cuda`` base en las condiciones que juntar_modelo exige (in_proj_ba
local, sin PN155, layout de Qwen3.5 sin interleave, sin disable_tp de ba).
"""

from __future__ import annotations

import torch

from vllm.idiotsavant import gdn_salida as _g163
from vllm.idiotsavant import gdn_sk70_q4  # noqa: F401  registra qwen4_gdn_decode
from vllm.idiotsavant import gdn_vistas as _g164
from vllm.idiotsavant import norma_q8 as _g156
from vllm.idiotsavant import volcado_capas_q4 as _volcado
from vllm.utils.torch_utils import _encode_layer_name

from .gdn_q4 import Qwen4GDN


class Qwen4GDNJuntas(Qwen4GDN):
    # (columnas de qkvz, columnas de ba) en la salida del Marlin juntado.
    _q4_juntas: tuple[int, int] | None = None
    # [SK-70] buffer de salida persistente (nace en cero); None con las dos llaves
    # apagadas (VLLM_Q4_GDN_SIN_CEROS, VLLM_Q4_GDN_SK70; gdn_sk70_q4.al_cargar).
    _q4_gdn_sal: torch.Tensor | None = None
    # [SK-71] entrada int8 rotada de out_proj W4A8 (None salvo VLLM_Q4_GDN_SK71 con A8).
    _q4_gdn_q8: torch.Tensor | None = None
    _q4_gdn_esc8: torch.Tensor | None = None
    # [SK-71] capa sin juntar que igual va por SK-71/97 (VLLM_Q4_GDN_SUELTA_SK71):
    # [qkvz | ba] sale de sus dos proyecciones (gdn_sk70_q4.preparar_sueltas).
    _q4_suelta: bool = False

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        _q156=None,
    ) -> torch.Tensor:
        if self._q4_juntas is None:
            return super().forward_cuda(hidden_states, _q156)
        num_tokens = hidden_states.size(0)
        if self._q4_suelta:
            # [SK-71] las dos proyecciones como en la base, una junto a la otra
            qkvz = _g156.lineal(self.in_proj_qkvz, hidden_states, _q156)
            ba, _ = self.in_proj_ba(hidden_states)
            juntas = gdn_sk70_q4.juntas_suelta(qkvz, ba)
        else:
            # Part 1: un Marlin para [qkvz | ba | ceros]
            juntas = _g156.lineal(self.in_proj_qkvz, hidden_states, _q156)
        n0, nba = self._q4_juntas
        mixed_qkvz, ba = juntas[..., :n0], juntas[..., n0 : n0 + nba]

        use_fused_gdn_decode = (
            self.enable_fused_gdn_decode
            and hidden_states.dtype == torch.bfloat16
            and self.norm.weight.dtype in (torch.bfloat16, torch.float32)
        )
        if use_fused_gdn_decode and self._q4_gdn_q8 is not None:
            # [SK-71] la norma y la rotacion + int8 de out_proj en el mismo kernel
            core_attn_out = self._q4_gdn_sal[:num_tokens]
            q8 = self._q4_gdn_q8[:num_tokens]
            esc8 = self._q4_gdn_esc8[:num_tokens]
            torch.ops.vllm.qwen4_gdn_decode_q8(
                juntas, core_attn_out, q8, esc8,
                layer_name=_encode_layer_name(self.prefix),
            )
            salida = gdn_sk70_q4.out_proj_q8(self.out_proj, q8, esc8)
            if _volcado.HUELLAS and self._q4_capa == 0:  # [diag huellas] dentro de GDN 0
                for etapa, x in (("gdn_juntas", juntas), ("gdn_nucleo", core_attn_out),
                                 ("gdn_q8", q8), ("gdn_esc8", esc8),
                                 ("gdn_sal", salida)):
                    torch.ops.vllm.q4_huella(x, 0, etapa, self.q4_testigo)
            return salida
        if use_fused_gdn_decode and self._q4_gdn_sal is not None:
            # [SK-70] sin rellenos; en decode, sk70 o los tres Triton de siempre
            core_attn_out = self._q4_gdn_sal[:num_tokens]
            torch.ops.vllm.qwen4_gdn_decode(
                juntas, core_attn_out, layer_name=_encode_layer_name(self.prefix)
            )
            output, _ = self.out_proj(core_attn_out.flatten(-2))
            if _volcado.HUELLAS and self._q4_capa == 0:  # [diag huellas] dentro de GDN 0
                for etapa, x in (("gdn_juntas", juntas), ("gdn_nucleo", core_attn_out),
                                 ("gdn_sal", output)):
                    torch.ops.vllm.q4_huella(x, 0, etapa, self.q4_testigo)
            return output
        if use_fused_gdn_decode:
            core_attn_out = torch.zeros(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
                mixed_qkvz,
                ba,
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
            )
            _volcado.marcar(self, self._q4_capa, "att_ent", core_attn_out)
            output, _ = self.out_proj(core_attn_out.flatten(-2))
            return output

        # Qwen3.5: [q, k, v, z] y [b, a]
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        z_size = self.value_dim // self.tp_size
        mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        from vllm.idiotsavant.kernels.pn50_gdn_fused_proj import (
            fused_qkvzba_split_reshape_cat_contiguous as _pn50_fused,
        )

        mixed_qkv, z, b, a = _pn50_fused(
            mixed_qkvz,
            ba,
            num_heads_qk=(self.key_dim // self.head_k_dim) // self.tp_size,
            num_heads_v=(self.value_dim // self.head_v_dim) // self.tp_size,
            head_qk=self.head_k_dim,
            head_v=self.head_v_dim,
        )

        # Part 2: Core Attention (custom op), como en la base
        core_attn_out = (
            (
                self._isv_gdn_core_attn_buf[:num_tokens]
                if _g163.ACTIVO
                else self._isv_gdn_core_attn_buf[:num_tokens].zero_()
            )
            if getattr(self, "_isv_gdn_core_attn_buf", None) is not None
            else torch.zeros(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        )
        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b if _g164.ACTIVO else b.contiguous(),
            a if _g164.ACTIVO else a.contiguous(),
            core_attn_out,
            layer_name=_encode_layer_name(self.prefix),
        )

        # Part 3: Output Projection (att_ent: la salida del nucleo antes de la norma)
        _volcado.marcar(self, self._q4_capa, "att_ent", core_attn_out)
        return self._output_projection(core_attn_out, z)
