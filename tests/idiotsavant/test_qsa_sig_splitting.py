# SPDX-License-Identifier: Apache-2.0
"""Regression test: vllm::qwen4_exp_qsa_with_sig must be in CompilationConfig._attention_ops
so piecewise torch.compile / CUDA Graphs splits on it instead of capturing it."""

from vllm.config.compilation import CompilationConfig


def test_qwen4_qsa_with_sig_in_attention_ops():
    assert "vllm::qwen4_exp_qsa_with_output" in CompilationConfig._attention_ops
    assert "vllm::qwen4_exp_qsa_with_sig" in CompilationConfig._attention_ops
