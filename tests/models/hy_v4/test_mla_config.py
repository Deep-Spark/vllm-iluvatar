# SPDX-License-Identifier: Apache-2.0
"""Check HYV4 MLA detection against the installed vLLM converter."""

from types import SimpleNamespace

import pytest
from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)

from vllm_iluvatar.models.hy_v4.config import HYV4Config


def test_hyv4_mla_head_size():
    config = HYV4Config()
    converter = ModelArchConfigConvertorBase(config, config)
    assert converter.is_deepseek_mla()
    assert converter.get_head_size() == config.kv_lora_rank + config.qk_rope_head_dim


@pytest.mark.parametrize("head_dim", [None, 64])
def test_hyv4_compress_ratios_uses_head_dim(head_dim):
    config = SimpleNamespace(
        model_type="hy_v4", compress_ratios=None, kv_lora_rank=512, head_dim=head_dim
    )
    converter = ModelArchConfigConvertorBase(config, config)
    assert converter.is_deepseek_mla() is (head_dim is not None)
