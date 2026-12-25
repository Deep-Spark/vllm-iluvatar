# SPDX-License-Identifier: Apache-2.0
"""PD decode resumes with prefix caching off; QSA carry must still reset."""

from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.pd_handoff import (
    check_pd_connector_support,
    pd_endpoint_satisfies_requirements,
    pd_handoff_alignment,
    pd_keep_tokens,
    pd_required_connectors,
)
from vllm_iluvatar.ilu_util import is_pd_endpoint
from vllm_iluvatar.models.qwen4_exp.model import _verify_prefix_caching_support
from vllm_iluvatar.models.qwen4_exp.model_state import Qwen4ExpModelState


def _state(*, apc: bool, pd: bool, compress_ratio: int = 4) -> Qwen4ExpModelState:
    state = Qwen4ExpModelState.__new__(Qwen4ExpModelState)
    state.rope_state = None
    state.prompt_embeds_state = None
    state._align_mode = False
    state._apc = apc
    state._pd_kv = pd
    state._compress_ratio = compress_ratio
    state.num_accepted_tokens_gpu = torch.ones(2, dtype=torch.int32)
    state.qsa_carry = SimpleNamespace(
        acc=torch.ones((1, 2, 4), dtype=torch.float32),
        raw_history=torch.ones((1, 2, 4, 4), dtype=torch.bfloat16),
    )
    return state


def test_pd_resume_without_prefix_caching_resets_carry() -> None:
    state = _state(apc=False, pd=True)
    state.add_request(1, SimpleNamespace(num_computed_tokens=24))

    assert torch.count_nonzero(state.qsa_carry.acc[:, 1]) == 0
    assert torch.count_nonzero(state.qsa_carry.raw_history[:, 1]) == 0
    # The untouched slot keeps the previous request's carry.
    assert torch.count_nonzero(state.qsa_carry.acc[:, 0]) > 0


def test_nonzero_resume_without_apc_or_pd_is_rejected() -> None:
    state = _state(apc=False, pd=False)
    with pytest.raises(RuntimeError, match="prefix caching or a PD KV connector"):
        state.add_request(0, SimpleNamespace(num_computed_tokens=24))


def test_pd_resume_off_compression_boundary_is_rejected() -> None:
    state = _state(apc=False, pd=True)
    with pytest.raises(RuntimeError, match="compression-group boundary"):
        state.add_request(0, SimpleNamespace(num_computed_tokens=23))


def test_pd_keep_tokens_rounds_down_to_declared_alignment() -> None:
    assert pd_keep_tokens(25, backoff=1, alignment=4) == 24
    assert pd_keep_tokens(26, backoff=1, alignment=4) == 24
    assert pd_keep_tokens(28, backoff=1, alignment=4) == 24
    assert pd_keep_tokens(29, backoff=1, alignment=4) == 28
    assert pd_keep_tokens(25, backoff=1, alignment=0) == 24


def test_pd_handoff_defaults_leave_ordinary_models_alone() -> None:
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace())
    )
    assert pd_handoff_alignment(cfg) == 1
    assert pd_required_connectors(cfg) == frozenset()
    check_pd_connector_support(
        cfg, connector_name="IluNixlPushConnector", supports_keep_alignment=False
    )


def test_pd_connector_check_rejects_push_for_declared_requirements() -> None:
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                pd_handoff_alignment=4,
                pd_required_connectors=(
                    "IluNixlConnector",
                    "IluNixlPullConnector",
                ),
            )
        )
    )
    with pytest.raises(ValueError, match="PD handoff alignment"):
        check_pd_connector_support(
            cfg,
            connector_name="IluNixlPushConnector",
            supports_keep_alignment=False,
        )

    cfg.model_config.hf_text_config.pd_handoff_alignment = 1
    with pytest.raises(ValueError, match="PD transport requirements"):
        check_pd_connector_support(
            cfg,
            connector_name="IluNixlPushConnector",
            supports_keep_alignment=False,
        )


def test_short_prompt_keep_zero_leaves_request_intact() -> None:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.base_scheduler import (
        IluNixlBaseConnectorScheduler,
    )

    assert pd_keep_tokens(3, backoff=1, alignment=4) == 0
    sched = object.__new__(IluNixlBaseConnectorScheduler)
    sched._pd_handoff_alignment = 4
    sched._prefill_backoff = lambda: 1
    request = SimpleNamespace(
        prompt_token_ids=[11, 12, 13],
        prompt_embeds=None,
        _all_token_ids=[11, 12, 13],
        num_prompt_tokens=3,
        max_tokens=16,
        kv_transfer_params={"do_remote_decode": True},
    )
    sched._truncate_request_for_prefill(request)
    assert request.prompt_token_ids == [11, 12, 13]
    assert request.num_prompt_tokens == 3
    assert request.max_tokens == 1
    assert request.kv_transfer_params["_p_side_truncated"] is True
    assert sched._get_remote_prefill_token_count(3) == 0


def _kv_config(*, connector, role, caching=False):
    kv_cfg = None
    if connector is not None or role is not None:
        kv_cfg = SimpleNamespace(kv_connector=connector, kv_role=role)
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=caching,
            prefix_match_unit=None,
        ),
        kv_transfer_config=kv_cfg,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                pd_handoff_alignment=4,
                pd_required_connectors=(
                    "IluNixlConnector",
                    "IluNixlPullConnector",
                ),
            )
        ),
    )


def test_is_pd_endpoint_requires_connector_and_role() -> None:
    assert not is_pd_endpoint(_kv_config(connector=None, role="kv_consumer"))
    assert not is_pd_endpoint(_kv_config(connector="IluNixlConnector", role=None))
    assert is_pd_endpoint(_kv_config(connector="IluNixlConnector", role="kv_consumer"))


def test_qwen4_pd_resume_requires_ple_pull_connector() -> None:
    _verify_prefix_caching_support(
        _kv_config(connector="IluNixlConnector", role="kv_consumer")
    )
    _verify_prefix_caching_support(
        _kv_config(connector="IluNixlPullConnector", role="kv_producer")
    )
    assert pd_endpoint_satisfies_requirements(
        _kv_config(connector="IluNixlConnector", role="kv_both")
    )

    with pytest.raises(NotImplementedError, match="IluNixlConnector"):
        _verify_prefix_caching_support(
            _kv_config(connector="NixlConnector", role="kv_consumer")
        )
    with pytest.raises(NotImplementedError, match="IluNixlConnector"):
        _verify_prefix_caching_support(
            _kv_config(connector="IluNixlPushConnector", role="kv_consumer")
        )
    with pytest.raises(NotImplementedError, match="IluNixlConnector"):
        _verify_prefix_caching_support(_kv_config(connector=None, role="kv_consumer"))


def test_pd_keep_positive_truncates_to_declared_alignment() -> None:
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.base_scheduler import (
        IluNixlBaseConnectorScheduler,
    )

    sched = object.__new__(IluNixlBaseConnectorScheduler)
    sched._pd_handoff_alignment = 4
    sched._prefill_backoff = lambda: 1
    request = SimpleNamespace(
        prompt_token_ids=list(range(25)),
        prompt_embeds=None,
        _all_token_ids=list(range(25)),
        num_prompt_tokens=25,
        max_tokens=16,
        kv_transfer_params={"do_remote_decode": True},
    )
    sched._truncate_request_for_prefill(request)
    assert request.num_prompt_tokens == 24
    assert request.prompt_token_ids == list(range(24))
    assert request.max_tokens == 1
    assert request.kv_transfer_params["_p_side_truncated"] is True
    assert sched._get_remote_prefill_token_count(25) == 24
