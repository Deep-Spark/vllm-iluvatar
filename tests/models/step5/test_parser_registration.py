# SPDX-License-Identifier: Apache-2.0
"""Exercise the public vLLM registries used by both chat API roles."""

from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser
from vllm.tool_parsers import ToolParserManager

from vllm_iluvatar.ilu_register.reasoning import register_step5_parsers
from vllm_iluvatar.models.step5.ilu_tool_parser import IluStep5ToolParser


def test_step5_uses_lazy_parsers_and_preserves_existing_registrations(monkeypatch):
    for registry, entries in (
        (ToolParserManager, "tool_parsers"),
        (ReasoningParserManager, "reasoning_parsers"),
    ):
        monkeypatch.setattr(registry, entries, {})
        monkeypatch.setattr(registry, "lazy_parsers", {})

    register_step5_parsers()
    assert ToolParserManager.get_tool_parser("step5") is IluStep5ToolParser
    assert (
        ReasoningParserManager.get_reasoning_parser("step5")
        is DeepSeekR1ReasoningParser
    )
    ToolParserManager.tool_parsers["step5"] = object
    register_step5_parsers()
    assert ToolParserManager.get_tool_parser("step5") is object
