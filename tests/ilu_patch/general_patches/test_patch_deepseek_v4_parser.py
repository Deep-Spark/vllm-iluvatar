# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the DeepSeek-V4/V4.1 parser general patch."""

from __future__ import annotations

import json

import pytest
import vllm.parser.deepseek_v41 as deepseek_v41_mod
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.parser.deepseek_v4 import DeepSeekV4Parser
from vllm.parser.deepseek_v41 import DeepSeekV41Parser
from vllm.parser.engine.registered_adapters import (
    DeepSeekV4ParserToolAdapter,
    DeepSeekV41ParserToolAdapter,
)
from vllm.parser.parser_manager import ParserManager

from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v4 import (
    patch_deepseek_v4_parser as patch,
)

CALLS = (
    '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
    '<｜DSML｜ parameter name="city" string="true">杭州</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="count" string="false">42</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)

DUMMY_TOOLS = [
    {
        "type": "function",
        "function": {"name": "stub", "parameters": {"type": "object"}},
    },
]


class _MockTokenizer:
    def __init__(self, vocab: dict[str, int], tokens: list[tuple[int, str]]) -> None:
        self._vocab = vocab
        self._token_ids = [tid for tid, _ in tokens]
        self._token_decode_map = dict(tokens)
        self._special_ids = set(vocab.values())
        self._all_special_tokens = list(vocab.keys())
        self.eos_token_id = None
        self.bos_token_id = None
        self.pad_token_id = None

    def get_vocab(self) -> dict[str, int]:
        return self._vocab

    @property
    def all_special_tokens(self) -> list[str]:
        return self._all_special_tokens

    @property
    def all_special_ids(self) -> list[int]:
        return [self._vocab[t] for t in self._all_special_tokens if t in self._vocab]

    def encode(self, text: str, **kwargs) -> list[int]:
        return self._token_ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in self._special_ids:
                continue
            parts.append(self._token_decode_map.get(tid, f"?{tid}?"))
        return "".join(parts)


def _tokenizer_for(text: str) -> tuple[_MockTokenizer, list[tuple[int, str]]]:
    vocab = {"<think>": 50, "</think>": 51}
    tokens: list[tuple[int, str]] = []
    while text:
        special = next((marker for marker in vocab if text.startswith(marker)), None)
        piece = special or text[0]
        tokens.append((vocab[piece] if special else 100 + len(tokens), piece))
        text = text[len(piece) :]
    return _MockTokenizer(vocab, tokens), tokens


@pytest.fixture
def patched_deepseek_parsers(monkeypatch):
    for parser_cls in (DeepSeekV4Parser, DeepSeekV41Parser):
        monkeypatch.setattr(
            parser_cls,
            "parser_config",
            staticmethod(parser_cls.parser_config),
        )
        if patch._CONFIG_PATCH_MARKER in parser_cls.__dict__:
            monkeypatch.delattr(parser_cls, patch._CONFIG_PATCH_MARKER)
        else:
            monkeypatch.setattr(
                parser_cls,
                patch._CONFIG_PATCH_MARKER,
                False,
                raising=False,
            )

    monkeypatch.setattr(
        deepseek_v41_mod,
        "deepseek_v41_config",
        deepseek_v41_mod.deepseek_v41_config,
    )

    for adapter_cls in (DeepSeekV4ParserToolAdapter, DeepSeekV41ParserToolAdapter):
        for attr in (
            "adjust_request",
            "extract_tool_calls",
            "extract_tool_calls_streaming",
        ):
            monkeypatch.setattr(adapter_cls, attr, getattr(adapter_cls, attr))
        if patch._PATCH_MARKER in adapter_cls.__dict__:
            monkeypatch.delattr(adapter_cls, patch._PATCH_MARKER)
        else:
            monkeypatch.setattr(
                adapter_cls,
                patch._PATCH_MARKER,
                False,
                raising=False,
            )

    patch._apply()
    # Applying twice must remain idempotent.
    patch._apply()
    yield


def test_deepseek_v41_config_disables_arg_structural_chars(patched_deepseek_parsers):
    for thinking in (False, True):
        v41_cfg = DeepSeekV41Parser.parser_config(thinking=thinking)
        assert v41_cfg.arg_structural_chars is None
        assert deepseek_v41_mod.deepseek_v41_config(thinking=thinking) is v41_cfg
        assert "DSML_PREFIX" in v41_cfg.terminals
        assert "<｜DSML｜ toolcalls>" in v41_cfg.terminals["TOOL_START"]

        v4_cfg = DeepSeekV4Parser.parser_config(thinking=thinking)
        assert v4_cfg.arg_structural_chars == frozenset(">")


def test_streaming_argument_deltas_are_incremental_without_buffering(
    patched_deepseek_parsers,
):
    tokenizer, tokens = _tokenizer_for(CALLS)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="deepseek_v41",
        reasoning_parser_name="deepseek_v41",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    parser = parser_cls(tokenizer, chat_template_kwargs={"thinking": False})
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "test"}],
        tools=DUMMY_TOOLS,
    )

    deltas = []
    for idx, (tid, piece) in enumerate(tokens):
        delta = parser.parse_delta(
            piece,
            [tid],
            request,
            prompt_token_ids=[] if idx == 0 else None,
            finished=(idx == len(tokens) - 1),
        )
        deltas.append(delta)

    hang_idx = next(i for i, (_, t) in enumerate(tokens) if t == "杭")
    zhou_idx = next(i for i, (_, t) in enumerate(tokens) if t == "州")

    hang_delta = deltas[hang_idx]
    assert hang_delta is not None and hang_delta.tool_calls
    assert hang_delta.tool_calls[0].function.arguments == "杭"

    zhou_delta = deltas[zhou_idx]
    assert zhou_delta is not None and zhou_delta.tool_calls
    assert zhou_delta.tool_calls[0].function.arguments == "州"

    full_args = "".join(
        tc.function.arguments or ""
        for delta in deltas
        if delta is not None and delta.tool_calls
        for tc in delta.tool_calls
        if tc.function is not None
    )
    assert json.loads(full_args) == {"city": "杭州", "count": 42}
