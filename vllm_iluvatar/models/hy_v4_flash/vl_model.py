# SPDX-License-Identifier: Apache-2.0
"""Flash text backbone with the HY V4 image/video tower."""

from vllm.model_executor.models.utils import maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_iluvatar.models.hy_v4.mm_preprocess import (
    HYV4VLDummyInputsBuilder,
    HYV4VLMultiModalProcessor,
    HYV4VLProcessingInfo,
)
from vllm_iluvatar.models.hy_v4.processor import HYV4VLProcessor
from vllm_iluvatar.models.hy_v4.vl_model import HYV4VLForConditionalGeneration

from .config import HYV4FlashVLConfig
from .model import HYV4FlashForCausalLM
from .quantization import PACKED_LINEAR_PROJECTIONS


class HYV4FlashProcessor(HYV4VLProcessor):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        if kwargs.get("config") is None:
            options = {
                k: kwargs[k]
                for k in ("revision", "cache_dir", "local_files_only", "token")
                if k in kwargs
            }
            config_dict, _ = HYV4FlashVLConfig.get_config_dict(
                pretrained_model_name_or_path, **options
            )
            kwargs["config"] = HYV4FlashVLConfig.from_dict(config_dict)
        return super().from_pretrained(pretrained_model_name_or_path, **kwargs)


class FlashProcessingInfo(HYV4VLProcessingInfo):
    def get_hf_processor(self, **kwargs):
        return self.ctx.get_hf_processor(HYV4FlashProcessor, **kwargs)


@MULTIMODAL_REGISTRY.register_processor(
    HYV4VLMultiModalProcessor,
    info=FlashProcessingInfo,
    dummy_inputs=HYV4VLDummyInputsBuilder,
)
class HYV4FlashForConditionalGeneration(HYV4VLForConditionalGeneration):
    # Engram still needs token history when the runner supplies merged embeddings.
    requires_raw_input_tokens = True
    packed_modules_mapping = {
        **PACKED_LINEAR_PROJECTIONS,
        "qkv": ["q_proj", "k_proj", "v_proj"],
    }

    def _build_language_model(self, vllm_config, prefix):
        return HYV4FlashForCausalLM(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
        )

    def bind_checkpoint_source(self, directory, index_file):
        self.language_model.bind_checkpoint_source(directory, index_file)

    def load_weights(self, weights):
        loaded = set()

        def text_weights():
            for key, value in weights:
                if not key.startswith("vit."):
                    yield key, value
                elif self.visual is not None:
                    name = key.removeprefix("vit.").removeprefix("vit.")
                    loaded.update(
                        "visual." + k for k in self.visual.load_weights([(name, value)])
                    )

        loaded.update(
            "language_model." + k
            for k in self.language_model.load_weights(text_weights())
        )
        return loaded
