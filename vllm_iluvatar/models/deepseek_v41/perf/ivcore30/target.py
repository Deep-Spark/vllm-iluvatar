# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.policy import (
    is_tg300_dp8_offload_producer,
)
from vllm_iluvatar.models.deepseek_v41.vl_model import (
    DeepseekV4Aligner,
    DeepseekV4ViT,
    IluDeepseekV41VLForCausalLM,
    VllmConfig,
    WeightsMapper,
    _make_vl_weights_mapper,
    is_vit_use_data_parallel,
    maybe_prefix,
    nn,
    torch,
)


class CQForCausalLM(IluDeepseekV41VLForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        from vllm_iluvatar.model_executor.layers.quantization.configs.deepseek.quant_extensions import (
            register_grouped_int8_exclusion,
        )

        # Archived DP8/EP8 Offload prefill keeps its FP8 wo_a.
        register_grouped_int8_exclusion(is_tg300_dp8_offload_producer)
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
            from .prefill import producer_enabled

            if producer_enabled(vllm_config):
                from .producer.model import ProducerTextModel as text_cls

                self.get_model_state_cls = text_cls.get_model_state_cls
            elif is_tg300_dp8_offload_producer(vllm_config):
                # Archived DP8/EP8 Offload prefill keeps the model implementation
                # that produced its certified throughput and accuracy.
                from vllm_iluvatar.models.deepseek_v41.model import (
                    IluDeepseekV41ForCausalLM as text_cls,
                )

                self.get_model_state_cls = text_cls.get_model_state_cls
            else:
                from .model import CQTextModel as text_cls

            self.language_model = text_cls(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        if getattr(
            getattr(vllm_config, "engram_config", None), "dp_shared_memory", False
        ):
            from .engram import bind_shared_load

            bind_shared_load(self.language_model)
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
        from .model_state import CQModelState

        return CQModelState
