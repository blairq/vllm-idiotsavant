# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copied verbatim from vllm-project/vllm main 3d9b063e66ec3663435b3258ddfde93e073eec85.

from vllm.parser.engine.registered_adapters import Qwen4ParserToolAdapter


class Qwen4EngineToolParser(Qwen4ParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "qwen_3_coder"
