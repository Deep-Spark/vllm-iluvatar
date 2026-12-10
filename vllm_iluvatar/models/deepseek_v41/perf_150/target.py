# SPDX-License-Identifier: Apache-2.0
"""Use the main Vision implementation with the BI150 text backbone."""

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner, DeepseekV4ViT

from vllm_iluvatar.models.deepseek_v41.vl_model import (
    IluDeepseekV41VLForCausalLM,
    _make_vl_weights_mapper,
)

from .config import log_role_backend_summary, register_compile_factor, validate_target
from .model import IluDeepseekV41ForCausalLM


class DeepseekV41Target(IluDeepseekV41VLForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        validate_target(vllm_config)
        register_compile_factor(vllm_config)
        log_role_backend_summary(
            vllm_config,
            vllm_config.model_config.hf_config,
            prefix=maybe_prefix(prefix, "language_model"),
        )
        init_logger(__name__).info_once(
            "DeepSeek V4.1 perf_150 target loaded for %s, TP=%d, PP=%d, DP=%d",
            vllm_config.kv_transfer_config.kv_role,
            vllm_config.parallel_config.tensor_parallel_size,
            vllm_config.parallel_config.pipeline_parallel_size,
            vllm_config.parallel_config.data_parallel_size,
        )
        model_config = vllm_config.model_config
        config = model_config.hf_config
        self.config = config
        self.multimodal_config = model_config.multimodal_config
        assert self.multimodal_config is not None

        # The tower is always built; _mark_tower_model stubs it out
        # (StageMissingLayer, weights skipped) when the image limit is 0.
        with (
            self._mark_tower_model(vllm_config, {"image"}),
            self._tower_on_first_pp_stage_only(vllm_config),
        ):
            self.use_data_parallel = is_vit_use_data_parallel(config.vision_n_heads)
            self.vision = DeepseekV4ViT(config)
            self.aligner = DeepseekV4Aligner(config)
            self.image_start = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.image_end = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.image_newline = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.vision.to(dtype=model_config.dtype)
            self.aligner.to(dtype=model_config.dtype)

        with self._mark_language_model(vllm_config):
            self.language_model = IluDeepseekV41ForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        # ``load_weights`` resolves HF names into this wrapper's namespace up
        # front, so the text model's own mapper must be a no-op: its suffix
        # rules are not idempotent ("lm_head.weight".endswith("head.weight")
        # would re-fire and produce "lm_lm_head.weight").
        self.language_model.hf_to_vllm_mapper = WeightsMapper()
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )
        self.hf_to_vllm_mapper = _make_vl_weights_mapper()

    @staticmethod
    def get_model_state_cls():
        return IluDeepseekV41ForCausalLM.get_model_state_cls()
