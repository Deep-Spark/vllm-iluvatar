# SPDX-License-Identifier: Apache-2.0
"""Use the main Vision implementation with the ivcore11 text backbone."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.utils import (
    StageMissingLayer,
    WeightsMapper,
    maybe_prefix,
)
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner, DeepseekV4ViT
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
)

from vllm_iluvatar.models.deepseek_v41.vl_model import (
    IluDeepseekV41VLForCausalLM,
    _make_vl_weights_mapper,
)

from .config import (
    log_role_backend_summary,
    register_compile_factor,
    should_offload_decode_vision,
    validate_target,
)
from .model import IluDeepseekV41ForCausalLM

logger = init_logger(__name__)


def _wrap_cpu_offload_module(module: nn.Module) -> None:
    """Execute a CPU-resident vision submodule on the input CUDA device on demand.

    Parameters remain in host RAM (0 bytes resident GPU HBM during text decode).
    Whenever an image request (or startup encoder profiling) invokes this
    submodule with CUDA activations, its parameters and buffers are temporarily
    staged to the active CUDA device for that submodule's forward call and moved
    right back to CPU RAM in ``finally``.
    """
    orig_forward = module.forward

    def _on_demand_forward(*args, **kwargs):
        target_device = None
        for arg in args:
            if isinstance(arg, torch.Tensor):
                target_device = arg.device
                break
        if target_device is None:
            for val in kwargs.values():
                if isinstance(val, torch.Tensor):
                    target_device = val.device
                    break
        if target_device is None or target_device.type == "cpu":
            return orig_forward(*args, **kwargs)

        with torch.inference_mode(False), torch.no_grad():
            module.to(device=target_device)
        try:
            return orig_forward(*args, **kwargs)
        finally:
            with torch.inference_mode(False), torch.no_grad():
                module.to(device="cpu")

    module.forward = _on_demand_forward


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
        logger.info_once(
            "DeepSeek V4.1 ivcore11 target loaded for %s, TP=%d, PP=%d, DP=%d",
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
        self._decode_offload_vision = should_offload_decode_vision(vllm_config)

        # The tower is always built; _mark_tower_model stubs it out
        # (StageMissingLayer, weights skipped) when the image limit is 0.
        # On kv_consumer with mm_encoder_on_prefill_only=true, build the tower
        # directly on CPU RAM so text decode pays 0 MiB GPU HBM while multimodal
        # SWA replay (e.g. hato.jpg) still executes bit-exact on-demand on GPU.
        with (
            self._mark_tower_model(vllm_config, {"image"}),
            self._tower_on_first_pp_stage_only(vllm_config),
            self._tower_offload_on_kv_consumer(vllm_config),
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

        if self._decode_offload_vision and not isinstance(
            self.vision, StageMissingLayer
        ):
            self._install_cpu_vision_wrappers()
            logger.info_once(
                "DeepSeek V4.1 ivcore11 Decode vision tower offloaded to CPU RAM "
                "(VLLM_ILU_DSV41_DECODE_STUB_VISION=1, mm_encoder_on_prefill_only=True); "
                "multimodal requests stream layer-by-layer on demand."
            )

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

    @contextmanager
    def _tower_offload_on_kv_consumer(self, vllm_config: VllmConfig) -> Iterator[None]:
        if not self._decode_offload_vision:
            yield
            return
        with torch.device("cpu"):
            yield

    def _install_cpu_vision_wrappers(self) -> None:
        _wrap_cpu_offload_module(self.vision.patch_embed)
        for block in self.vision.blocks:
            _wrap_cpu_offload_module(block)
        _wrap_cpu_offload_module(self.vision.norm)
        _wrap_cpu_offload_module(self.aligner.w1)
        _wrap_cpu_offload_module(self.aligner.w2)

    def _build_image_span(
        self, image_embeds: torch.Tensor, types: torch.Tensor
    ) -> torch.Tensor:
        if not self._decode_offload_vision:
            return super()._build_image_span(image_embeds, types)
        types = types.to(image_embeds.device)
        span = image_embeds.new_empty(types.numel(), image_embeds.shape[-1])
        device = image_embeds.device
        dtype = image_embeds.dtype
        span[types == IMAGE_START] = self.image_start.to(device=device, dtype=dtype)
        span[types == IMAGE_END] = self.image_end.to(device=device, dtype=dtype)
        span[types == IMAGE_NEW_LINE] = self.image_newline.to(
            device=device, dtype=dtype
        )
        span[types == IMAGE] = image_embeds
        return span

    def embed_multimodal(self, **kwargs: object):
        embeds = super().embed_multimodal(**kwargs)
        if self._decode_offload_vision and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return embeds

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits_local(hidden_states)

    def _ilu_on_ixmm_ll_prepared(self, layers, ep_group, get_state_fn) -> None:
        cb = getattr(self.language_model, "_ilu_on_ixmm_ll_prepared", None)
        if callable(cb):
            cb(layers, ep_group, get_state_fn)

    def _ilu_on_weight_reload(self) -> None:
        cb = getattr(self.language_model, "_ilu_on_weight_reload", None)
        if callable(cb):
            cb()

    @staticmethod
    def get_model_state_cls():
        return IluDeepseekV41ForCausalLM.get_model_state_cls()
