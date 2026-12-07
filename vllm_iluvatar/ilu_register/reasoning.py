# SPDX-License-Identifier: Apache-2.0
"""Register reasoning parsers through the official vLLM registry."""


def register_reasoning_parsers() -> None:
    from vllm.reasoning import ReasoningParserManager

    from vllm_iluvatar.reasoning.minimax_m3_reasoning_parser import (
        IluMiniMaxM3ReasoningParser,
    )

    ReasoningParserManager.register_module(
        "minimax_m3",
        module=IluMiniMaxM3ReasoningParser,
        force=True,
    )


def register_step5_parsers() -> None:
    """Expose the Step5 chat grammar on vLLM versions without native entries."""
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    if "step5" not in ToolParserManager.list_registered():
        ToolParserManager.register_lazy_module(
            "step5", "vllm_iluvatar.models.step5.ilu_tool_parser", "IluStep5ToolParser"
        )
    if "step5" not in ReasoningParserManager.list_registered():
        ReasoningParserManager.register_lazy_module(
            "step5",
            "vllm.reasoning.deepseek_r1_reasoning_parser",
            "DeepSeekR1ReasoningParser",
        )
