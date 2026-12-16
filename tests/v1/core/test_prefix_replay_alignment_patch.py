# SPDX-License-Identifier: Apache-2.0
"""CPU tests for connector-validated even remote-prefix replay alignment."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
    patch_prefix_replay_alignment as replay,
)
from vllm_iluvatar.ilu_patch.general_patches.scheduler import (
    patch_schedule as patch,
)


def _request(**params):
    return SimpleNamespace(num_prompt_tokens=130, kv_transfer_params=params or None)


def _connector(alignment=2):
    return SimpleNamespace(prefix_replay_alignment=alignment)


def _scheduler(model_type="deepseek_v41", **overrides):
    hf = SimpleNamespace(model_type=model_type)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf))
    values = {
        "prefix_replay_tokens": 128,
        "block_size": 64,
        "connector": _connector(),
    }
    values.update(overrides)
    scheduler = SimpleNamespace(vllm_config=config, **values)
    replay.configure_prefix_replay_alignment(scheduler)
    return scheduler


def test_patch_schedule_source_replaces_block_rounding():
    source = (
        "def schedule(self):\n"
        + replay._REPLAY_OLD_BLOCK
        + "                    pass\n"
    )
    patched = patch._compose(source, (replay.SCHEDULE_TRANSFORM,))
    assert replay._REPLAY_OLD_BLOCK not in patched
    assert replay._REPLAY_NEW_CALL in patched
    assert "ext_tokens % self.block_size" not in patched
    assert patched.endswith("                    pass\n")
    assert replay.SCHEDULE_TRANSFORM.plan(patched) == ()


def test_patch_schedule_source_leaves_unrelated_snippets():
    source = "def schedule(self):\n    if num_new_tokens == 0:\n        return\n"
    assert replay.SCHEDULE_TRANSFORM.plan(source) == ()


def test_no_replay_window_is_unchanged():
    ext, async_load = replay.align_prefix_replay_ext_tokens(
        _scheduler(prefix_replay_tokens=0),
        _request(do_remote_prefill=True, transfer_id="t"),
        130,
        True,
        0,
    )
    assert (ext, async_load) == (130, True)


def test_even_alignment_keeps_complete_remote_prompt():
    ext, async_load = replay.align_prefix_replay_ext_tokens(
        _scheduler(),
        _request(do_remote_prefill=True, remote_request_id="r"),
        130,
        True,
        0,
    )
    assert (ext, async_load) == (130, True)


@pytest.mark.parametrize(
    "connector, window",
    [
        (None, 128),
        (SimpleNamespace(), 128),
        (_connector(None), 128),
        (_connector(64), 128),
        (_connector(), 64),
    ],
)
def test_block_alignment_without_connector_validation(connector, window):
    assert replay.align_prefix_replay_ext_tokens(
        _scheduler(connector=connector, prefix_replay_tokens=window),
        _request(do_remote_prefill=True, transfer_id="t"),
        130,
        True,
        0,
    ) == (128, True)


@pytest.mark.parametrize(
    "params", [{}, {"do_remote_prefill": True}, {"transfer_id": "t"}]
)
def test_missing_remote_transfer_identity(params):
    assert replay.align_prefix_replay_ext_tokens(
        _scheduler(),
        _request(**params),
        130,
        True,
        0,
    ) == (128, True)


@pytest.mark.parametrize(
    "local, remote, expected",
    [(0, 130, 130), (1, 129, 128), (2, 128, 128), (2, 130, 128), (0, 120, 64)],
)
def test_local_and_remote_hit_boundaries(local, remote, expected):
    assert replay.align_prefix_replay_ext_tokens(
        _scheduler(),
        _request(do_remote_prefill=True, transfer_id="t"),
        remote,
        True,
        local,
    ) == (expected, True)


def test_non_target_scheduler_ignores_even_alignment():
    request = _request(do_remote_prefill=True, transfer_id="t")
    for model_type, expected in (
        ("deepseek_v41", 130),
        ("glm5_next_text", 128),
        ("deepseek_v41_text", 130),
    ):
        scheduler = _scheduler(model_type)
        assert replay.align_prefix_replay_ext_tokens(
            scheduler, request, 130, True, 0
        ) == (expected, True)


def test_zero_tokens_after_rounding_clears_async_load():
    ext, async_load = replay.align_prefix_replay_ext_tokens(
        _scheduler(connector=SimpleNamespace()),
        _request(),
        32,
        True,
        0,
    )
    assert (ext, async_load) == (0, False)


def test_sync_hit_still_uses_block_alignment():
    ext, async_load = replay.align_prefix_replay_ext_tokens(
        _scheduler(),
        _request(do_remote_prefill=True, transfer_id="t"),
        130,
        False,
        0,
    )
    assert (ext, async_load) == (128, False)


@pytest.mark.parametrize("calls", [0, 2])
def test_replay_rewrite_rejects_missing_or_duplicate_calls(calls):
    with pytest.raises(RuntimeError, match="exactly one"):
        replay._check_prefix_replay_source(replay._REPLAY_NEW_CALL * calls)
