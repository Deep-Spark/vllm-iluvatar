# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 target and DSpark draft for the ivcore11 PD deployment."""


def register_model() -> None:
    from vllm import ModelRegistry

    for arch in (
        "DeepseekV41ForCausalLM",
        "IluDeepseekV41ForCausalLM",
        "IluDeepseekV41VLForCausalLM",
    ):
        ModelRegistry.register_model(arch, __name__ + ".target:DeepseekV41Target")
    for arch in ("DSparkV41DraftModel", "IluDSparkV41DraftModel"):
        ModelRegistry.register_model(arch, __name__ + ".dspark:IluDSparkV41DraftModel")
