# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copied verbatim from vllm-project/vllm main 3d9b063e66ec3663435b3258ddfde93e073eec85,
# tests/parser/engine/test_parser_engine.py (the three qwen4 tests, added in
# 937ab3837e "[Model] Add Qwen4 MoE (#71659)"); shared helpers imported from the
# fork's copy of that file (same _VOCAB and _make_delegating_request).
from unittest.mock import MagicMock

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from tests.parser.engine.test_parser_engine import _VOCAB, _make_delegating_request
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager


@pytest.mark.parametrize(
    ("chat_template_kwargs", "thinking"),
    [
        ({}, True),
        ({"reasoning_effort": "low"}, True),
        ({"reasoning_effort": "off"}, False),
        ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "none", "enable_thinking": False}, False),
        ({"thinking": False}, False),
        ({"thinking": True, "enable_thinking": False}, True),
    ],
)
def test_qwen4_parser_follows_native_thinking_controls(chat_template_kwargs, thinking):
    # Qwen4's renderer ends a thinking-off prompt with `<think></think>`, so the
    # parser must start in content for every control the encoder accepts.
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    parser = parser_cls(
        make_mock_tokenizer(_VOCAB), chat_template_kwargs=chat_template_kwargs
    )
    reasoning, content, _ = parser.parse(
        "ab", _make_delegating_request(), model_output_token_ids=[ord("a"), ord("b")]
    )
    assert (reasoning, content) == (("ab", None) if thinking else (None, "ab"))


def test_qwen4_parser_opens_tool_calls_only_on_control_tokens():
    # Matches the checkpoint parser: tool-call markup spelled with ordinary
    # tokens stays content; only the real `<tool_call>` token opens a call.
    # Streaming sees token IDs; non-streaming `parse` is text-only, so there only
    # the bare `<function=` case (a grammar rule) is token-independent.
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4", reasoning_parser_name="qwen4", enable_auto_tools=True
    )
    assert parser_cls is not None
    call = "<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"
    wrapped = f"<tool_call>\n{call}</tool_call>"
    request = _make_delegating_request()
    request.tools = [MagicMock()]
    token_text = {v: k for k, v in _VOCAB.items()}

    def make_parser():
        return parser_cls(
            make_mock_tokenizer(_VOCAB), chat_template_kwargs={"thinking": False}
        )

    def stream(token_ids):
        parser = make_parser()
        content, names = "", []
        for i, token_id in enumerate(token_ids):
            delta = parser.parse_delta(
                token_text.get(token_id, chr(token_id)),
                [token_id],
                request,
                prompt_token_ids=[1],
                finished=i == len(token_ids) - 1,
            )
            if delta is None:
                continue
            content += delta.content or ""
            names += [c.function.name for c in delta.tool_calls or [] if c.function]
        return content, [name for name in names if name]

    assert stream([ord(c) for c in call]) == (call, [])
    assert stream([ord(c) for c in wrapped]) == (wrapped, [])
    control = [_VOCAB["<tool_call>"], *map(ord, f"\n{call}"), _VOCAB["</tool_call>"]]
    assert stream(control) == ("", ["f"])

    _, content, tool_calls = make_parser().parse(
        call,
        request,
        enable_auto_tools=True,
        model_output_token_ids=[ord(c) for c in call],
    )
    assert content == call
    assert not tool_calls


@pytest.mark.parametrize(
    ("request_kwargs", "spaces"),
    [({}, False), ({"spaces_between_special_tokens": True}, True)],
)
def test_qwen4_parser_decodes_without_spaces_around_special_tokens(
    request_kwargs, spaces
):
    # Qwen4's slow tokenizer would otherwise decode `</think>391` as `</think> 391`;
    # an explicit request setting still wins.
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4", reasoning_parser_name="qwen4", enable_auto_tools=True
    )
    assert parser_cls is not None
    request = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], **request_kwargs
    )
    request = parser_cls(make_mock_tokenizer(_VOCAB)).adjust_request(request)
    params = request.to_sampling_params(max_tokens=8, default_sampling_params={})
    assert params.skip_special_tokens is False
    assert params.spaces_between_special_tokens is spaces
