# SPDX-License-Identifier: Apache-2.0
"""Verify pickle round-trip and lossless chunk-cached encoding for DeepSeek-V4.1 tokenizer."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys

import pytest

TOKENIZER_PATHS = (
    "/data/models/DeepSeek-V4.1-Flash-1017@v1",
    "/data/acb-offline-20261022/tokenizers/DeepSeek-V4.1-Flash",
)

_BOS_TOK = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
_EOS_TOK = "<\uff5cend\u2581of\u2581sentence\uff5c>"
_USER_TOK = "<\uff5cUser\uff5c>"
_ASST_TOK = "<\uff5cAssistant\uff5c>"


def _find_v41_tokenizer_path() -> str | None:
    for p in TOKENIZER_PATHS:
        if os.path.isdir(p):
            return p
    return None


@pytest.mark.skipif(
    _find_v41_tokenizer_path() is None,
    reason="DeepSeek-V4.1 tokenizer directory not present on this machine",
)
def test_v41_tokenizer_pickle_roundtrip_and_encoding_equivalence():
    from transformers import TokenizersBackend
    from vllm.tokenizers.deepseek_v41 import (
        DeepseekV41Tokenizer,
        get_deepseek_v41_tokenizer,
    )

    from vllm_iluvatar.ilu_patch.general_patches import patch_dsv4_tokenizer_cache

    tok_path = _find_v41_tokenizer_path()
    assert tok_path is not None

    patch_dsv4_tokenizer_cache.register()

    raw_hf = TokenizersBackend.from_pretrained(tok_path)
    tok_direct = get_deepseek_v41_tokenizer(raw_hf)
    tok_cached = DeepseekV41Tokenizer.from_pretrained(tok_path)

    long_turn = "The quick brown fox jumps over the lazy dog. 1234567890! " * 30
    prompts = [
        "Hello DeepSeek V4.1!",
        (
            f"{_BOS_TOK}You are a helpful coding assistant."
            f"{_USER_TOK}{long_turn}{_ASST_TOK}Sure, let me check."
            f"{_EOS_TOK}{_USER_TOK}Follow-up: {long_turn[:600]}{_ASST_TOK}"
        ),
    ]

    for label, tok in (("direct", tok_direct), ("cached", tok_cached)):
        payload = pickle.dumps(tok)
        restored = pickle.loads(payload)
        for text in prompts:
            ids_orig = tok.encode(text, add_special_tokens=False)
            ids_orig_hit = tok.encode(text, add_special_tokens=False)
            ids_restored = restored.encode(text, add_special_tokens=False)
            ids_restored_hit = restored.encode(text, add_special_tokens=False)
            ids_raw = raw_hf.encode(text, add_special_tokens=False)
            assert ids_orig == ids_raw, f"{label}: orig != raw"
            assert ids_orig_hit == ids_raw, f"{label}: orig_hit != raw"
            assert ids_restored == ids_raw, f"{label}: restored != raw"
            assert ids_restored_hit == ids_raw, f"{label}: restored_hit != raw"

    # Also verify unpickling in a brand-new subprocess where register() has not yet run.
    payload_direct = pickle.dumps(tok_direct)
    expected_ids = tok_direct.encode(prompts[1], add_special_tokens=False)
    child_code = (
        "import json, pickle, sys; "
        "data = sys.stdin.buffer.read(); "
        "tok = pickle.loads(data); "
        f"ids = tok.encode({prompts[1]!r}, add_special_tokens=False); "
        "print(json.dumps(ids))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        input=payload_direct,
        capture_output=True,
        check=True,
    )
    assert json.loads(proc.stdout.decode("utf-8")) == expected_ids
