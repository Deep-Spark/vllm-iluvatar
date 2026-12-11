# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the FP8 KV calibration eager gate.

The gate keeps V1 dispatch eager until every online FP8 KV layer has frozen
its scale, so no KV is written at the initial scale and dequantized with a
later calibrated one.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_iluvatar.v1.worker import fp8_kv_calibration as calib


def make_layer(enabled=True, frozen=False):
    return SimpleNamespace(
        _fp8_kv_scale_calibration_enabled=enabled,
        _fp8_kv_scale_frozen=frozen,
    )


@pytest.fixture(autouse=True)
def _reset():
    calib.reset()
    yield
    calib.reset()


def test_unarmed_deployment_never_gates():
    assert calib.calibration_pending() is False


def test_already_frozen_and_disabled_layers_do_not_arm():
    calib.arm([make_layer(frozen=True), make_layer(enabled=False)])
    assert calib.calibration_pending() is False


def test_gate_releases_only_after_every_layer_freezes():
    first, second = make_layer(), make_layer()
    calib.arm([first, second])
    assert calib.calibration_pending() is True
    first._fp8_kv_scale_frozen = True
    assert calib.calibration_pending() is True
    second._fp8_kv_scale_frozen = True
    assert calib.calibration_pending() is False


def test_a_slotless_step_does_not_release_the_gate():
    # An all-padding or all-zero first batch calibrates nothing, so running
    # one step is not evidence that the scale is usable.
    layer = make_layer()
    calib.arm([layer])
    for _ in range(3):
        assert calib.calibration_pending() is True


def test_released_gate_stays_released_for_a_relocked_layer():
    # Freezing is one-way in the impl; a layer that somehow clears the bit
    # afterwards must not re-gate dispatch for the whole engine.
    layer = make_layer()
    calib.arm([layer])
    layer._fp8_kv_scale_frozen = True
    assert calib.calibration_pending() is False
    layer._fp8_kv_scale_frozen = False
    assert calib.calibration_pending() is False


class _Runner:
    def _determine_batch_execution_and_padding(
        self,
        num_tokens,
        num_reqs,
        num_scheduled_tokens_np,
        max_num_scheduled_tokens,
        use_cascade_attn,
        allow_microbatching=True,
        force_eager=False,
        force_uniform_decode=None,
        force_has_lora=None,
        force_num_active_loras=None,
        num_encoder_reqs=0,
    ):
        return force_eager, allow_microbatching


def dispatch(**kwargs):
    from vllm_iluvatar.ilu_patch.general_patches import patch_fp8_kv_calibration

    runner_cls = type("Runner", (_Runner,), {})
    patch_fp8_kv_calibration._patch_v1_dispatch(runner_cls)
    return runner_cls()._determine_batch_execution_and_padding(
        num_tokens=4,
        num_reqs=1,
        num_scheduled_tokens_np=None,
        max_num_scheduled_tokens=4,
        use_cascade_attn=False,
        **kwargs,
    )


def test_pending_calibration_forces_eager_and_drops_microbatching():
    calib.arm([make_layer()])
    assert dispatch() == (True, False)


def test_dispatch_is_untouched_once_calibration_is_done():
    layer = make_layer()
    calib.arm([layer])
    layer._fp8_kv_scale_frozen = True
    assert dispatch() == (False, True)


def test_dispatch_is_untouched_without_the_gate():
    assert dispatch() == (False, True)


def test_graph_capture_is_not_forced_eager():
    # force_uniform_decode is only set by capture, which must stay capturable.
    calib.arm([make_layer()])
    assert dispatch(force_uniform_decode=True) == (False, True)


def test_caller_requested_eager_is_preserved():
    assert dispatch(force_eager=True, allow_microbatching=False) == (True, False)
