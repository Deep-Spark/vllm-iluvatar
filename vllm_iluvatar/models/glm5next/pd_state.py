# SPDX-License-Identifier: Apache-2.0
"""GLM state storage shared by P and D when their speculative widths differ."""

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

from vllm_iluvatar.distributed.kv_transfer import iter_configured_kv_connectors


def state_storage_speculative_tokens(
    config: VllmConfig, key: str, local_tokens: int
) -> int:
    """Read the storage width from the transport, including a MultiConnector child."""
    shared = None
    for name, extra, _ in iter_configured_kv_connectors(config.kv_transfer_config):
        if key not in extra:
            continue
        if name not in ("IluNixlPushConnector", "OptNixlConnector"):
            raise ValueError(f"{key} requires IluNixlPushConnector or OptNixlConnector")
        value = extra[key]
        if type(value) is not int or value < local_tokens:
            raise ValueError(f"{key} must be an integer >= {local_tokens}")
        if shared is not None and shared != value:
            raise ValueError(f"Conflicting {key} values across KV connectors")
        shared = value
    return local_tokens if shared is None else shared


def mamba_state_shape_from_config(config: VllmConfig):
    """The hybrid-cache planner must reserve the same shape as each KDA layer."""
    hf_config = config.model_config.hf_config
    return MambaStateShapeCalculator.kda_state_shape(
        config.parallel_config.tensor_parallel_size,
        hf_config.linear_num_heads,
        hf_config.linear_head_dim,
        conv_kernel_size=hf_config.linear_conv_kernel_dim,
        num_spec=state_storage_speculative_tokens(
            config, "mamba_conv_speculative_tokens", config.num_speculative_tokens
        ),
    )
