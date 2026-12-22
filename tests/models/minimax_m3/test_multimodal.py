# SPDX-License-Identifier: Apache-2.0
"""Exercise original and quantized weights without loading a checkpoint."""

import importlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from tests.conftest import requires_corex30


@pytest.fixture(
    params=["bf16", "compressed-tensors", pytest.param("mxfp8", marks=requires_corex30)]
)
def wrapper(request, monkeypatch):
    mode = request.param
    module = importlib.import_module("vllm_iluvatar.models.minimax_m3.model")
    cls = module.MiniMaxM3SparseForConditionalGeneration
    impl = importlib.import_module(cls.__init__.__module__)
    tower = Mock(dtype=torch.bfloat16, spatial_merge_size=2)
    text = Mock(model=nn.Identity(), lm_head=nn.Identity())
    create_text = Mock(return_value=text)
    create_tower = Mock(return_value=tower)
    monkeypatch.setattr(cls, "_mark_tower_model", lambda *args: nullcontext())
    monkeypatch.setattr(impl, "MiniMaxVLVisionModel", create_tower)
    monkeypatch.setattr(impl, "initialize_model", create_text)
    hf = SimpleNamespace(text_config=SimpleNamespace(hidden_size=32), vision_config={})
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf,
            multimodal_config=SimpleNamespace(mm_encoder_tp_mode="weights"),
        ),
        quant_config=Mock(),
        with_hf_config=Mock(),
    )
    cfg.quant_config.get_name.return_value = mode
    if mode == "bf16":
        cfg.quant_config = None
    model = cls(vllm_config=cfg, prefix="root")
    assert create_tower.call_args.kwargs["prefix"] == "root.vision_tower"
    assert create_tower.call_args.kwargs["quant_config"] is cfg.quant_config
    cfg.with_hf_config.assert_called_once_with(
        hf.text_config, architectures=["MiniMaxM3SparseForCausalLM"]
    )
    create_text.assert_called_once_with(
        vllm_config=cfg.with_hf_config.return_value,
        model_class=module._MiniMaxM3CausalLM,
        prefix="root.language_model",
    )
    if cfg.quant_config is not None:
        cfg.quant_config.apply_vllm_mapper.assert_called_once()
    return model


def test_text_only_and_pipeline_forward(wrapper):
    assert wrapper.embed_multimodal(pixel_values=None) == []
    wrapper.vision_tower.assert_not_called()
    text = wrapper.language_model
    assert wrapper.model is text.model
    assert wrapper.lm_head is text.lm_head
    assert (
        wrapper.make_empty_intermediate_tensors is text.make_empty_intermediate_tensors
    )
    positions = torch.arange(2)
    intermediate = object()
    result = wrapper(None, positions, intermediate_tensors=intermediate)
    text.assert_called_once_with(None, positions, intermediate, None)
    assert wrapper.compute_logits(result) is text.compute_logits.return_value
    text.compute_logits.assert_called_once_with(result)
    with pytest.raises(ValueError, match="Unsupported modality"):
        wrapper.get_placeholder_str("audio", 0)


@pytest.mark.parametrize("dp", [False, True])
def test_mixed_vision_preserves_order_and_item_boundaries(wrapper, dp, monkeypatch):
    wrapper.use_data_parallel = dp
    video = torch.arange(4).reshape(2, 2)
    images = torch.arange(6).reshape(3, 2) + 10
    expected = (video, images[:1], images[1:])
    tower = wrapper.vision_tower
    if dp:
        sharded = Mock(side_effect=[(video,), expected[1:]])
        impl = importlib.import_module(type(wrapper).__init__.__module__)
        monkeypatch.setattr(impl, "run_dp_sharded_mrope_vision_model", sharded)
    else:
        tower.side_effect = [video, images]
    output = wrapper.embed_multimodal(
        pixel_values_videos=torch.ones(8, 3),
        video_grid_thw=torch.tensor([[2, 2, 2]]),
        pixel_values=torch.zeros(12, 3),
        image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 4]]),
    )
    assert isinstance(output, tuple)
    torch.testing.assert_close(output, expected)
    if dp:
        tower.assert_not_called()
        assert sharded.call_count == 2
        for call in sharded.call_args_list:
            assert call.args[0] is tower
            assert call.args[1].dtype == torch.bfloat16
            assert call.kwargs == {"rope_type": "rope_3d"}
    else:
        assert tower.call_count == 2
        assert all(
            c.kwargs["pixel_values"].dtype == torch.bfloat16
            for c in tower.call_args_list
        )
