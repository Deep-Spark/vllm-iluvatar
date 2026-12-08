# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm_iluvatar.models.qwen4_exp.model import _mtp_spec_allowed


@pytest.mark.parametrize(
    ("layers", "drafts", "allowed"),
    [(1, 3, True), (2, 4, True), (2, 3, False), (1, 0, False)],
)
def test_mtp_depth(layers, drafts, allowed):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(mtp_num_hidden_layers=layers)
        ),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=drafts),
    )
    assert _mtp_spec_allowed(config) is allowed
