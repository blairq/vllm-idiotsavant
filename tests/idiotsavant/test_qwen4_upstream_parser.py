"""Las pruebas de upstream de los analizadores qwen4 (tests/parser/engine/
test_qwen4_upstream.py, copiadas de vLLM main 3d9b063e66), para que el panel las
corra desde tests/idiotsavant (lanzar_q4.py pruebas --tanda analizador_qwen4)."""

from tests.parser.engine.test_qwen4_upstream import (  # noqa: F401
    test_qwen4_parser_decodes_without_spaces_around_special_tokens,
    test_qwen4_parser_follows_native_thinking_controls,
    test_qwen4_parser_opens_tool_calls_only_on_control_tokens,
)
