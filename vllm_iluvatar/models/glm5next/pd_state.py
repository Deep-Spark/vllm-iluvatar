# SPDX-License-Identifier: Apache-2.0
"""Shared PD state storage sizing; speculative execution stays role-local."""

from vllm.config import VllmConfig


def state_storage_speculative_tokens(
    config: VllmConfig, key: str, local_tokens: int
) -> int:
    transfer = config.kv_transfer_config
    shared = None if transfer is None else transfer.get_from_extra_config(key, None)
    if shared is None:
        return local_tokens
    if transfer.kv_connector != "OptNixlConnector":
        raise ValueError(f"{key} requires OptNixlConnector")
    if type(shared) is not int or shared < local_tokens:
        raise ValueError(
            f"{key} must be an integer >= the local speculative token count"
        )
    return shared


def mamba_state_shape_from_config(
    config: VllmConfig,
) -> tuple[tuple[int, int], tuple[int, int, int]]:
    """Use the same history size in hybrid planning and in each KDA layer."""
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

    hf_config = config.model_config.hf_config
    storage_tokens = state_storage_speculative_tokens(
        config, "mamba_conv_speculative_tokens", config.num_speculative_tokens
    )
    return MambaStateShapeCalculator.kda_state_shape(
        config.parallel_config.tensor_parallel_size,
        hf_config.linear_num_heads,
        hf_config.linear_head_dim,
        conv_kernel_size=hf_config.linear_conv_kernel_dim,
        num_spec=storage_tokens,
    )
