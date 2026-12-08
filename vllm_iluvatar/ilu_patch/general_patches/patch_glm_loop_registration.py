# SPDX-License-Identifier: Apache-2.0
"""Register GLM-5.4 configs before vLLM constructs ModelConfig."""

from vllm_iluvatar.ilu_patch.general_patch import register_once


def register() -> None:
    register_once(__name__, _apply, detail="GLM-5.4 model and architecture config")


def _apply() -> None:
    from vllm_iluvatar.models.glm_loop.config import register_configs

    register_configs()
