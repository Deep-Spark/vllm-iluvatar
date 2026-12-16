# SPDX-License-Identifier: Apache-2.0
"""Guard packed Pixtral images without replacing the upstream model."""

from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig

from vllm_iluvatar import envs

_ARCH = "PixtralForConditionalGeneration"
# vLLM 0.31 has no Pixtral-specific hook. Preserve both hooks if one is present.
_BaseConfig = MODELS_CONFIG_MAP.get(_ARCH, VerifyAndUpdateConfig)


class PixtralConfig(_BaseConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config) -> None:
        super().verify_and_update_config(vllm_config)
        if envs.VLLM_ILU_VIT_ATTN_OPT_LEVEL in (1, 2):
            raise ValueError(
                "Pixtral INT8 vision attention can mix information across packed "
                "images. Set VLLM_ILU_VIT_ATTN_OPT_LEVEL=0."
            )


def register_model() -> None:
    MODELS_CONFIG_MAP[_ARCH] = PixtralConfig
