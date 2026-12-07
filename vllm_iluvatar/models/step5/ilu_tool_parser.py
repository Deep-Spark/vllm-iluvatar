# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 tool grammar for vLLM 0.31, preserving content adjacent to tools."""

from dataclasses import replace

from vllm.parser.qwen3 import qwen3_config
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
from vllm.tool_parsers.utils import Tool


class IluStep5ToolParser(Qwen3EngineToolParser):
    def __init__(
        self, tokenizer: TokenizerLike, tools: list[Tool] | None = None, **kwargs
    ) -> None:
        super().__init__(
            tokenizer,
            tools,
            parser_engine_config=replace(
                qwen3_config(thinking=False, name="step5"),
                drop_whitespace_only_content_before_tools=False,
                strip_content_whitespace_with_tools=False,
            ),
            **kwargs,
        )
