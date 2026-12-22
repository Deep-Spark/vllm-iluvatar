# SPDX-License-Identifier: Apache-2.0
"""Worker dummy-reload guards skip missing upstream methods."""

from vllm_iluvatar.ilu_patch.general_patches.patch_dummy_reload_guard import (
    wrap_worker_reload_guards,
)


class _Worker:
    def reload_weights(self, *args, **kwargs):
        return "reloaded"


def test_missing_start_weight_update_skips_and_keeps_reload(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.common import load_mode

    warned = []
    monkeypatch.setattr(
        "vllm_iluvatar.ilu_patch.general_patches.patch_dummy_reload_guard.logger.warning_once",
        lambda msg, *a: warned.append(msg % a if a else msg),
    )
    worker_cls = type("Worker", (), {"reload_weights": _Worker.reload_weights})

    wrap_worker_reload_guards(worker_cls)

    load_mode.bind_load_mode(object())
    assert worker_cls().reload_weights() == "reloaded"
    assert not hasattr(worker_cls, "_start_weight_update")
    assert warned and "_start_weight_update missing" in warned[0]


def test_start_weight_update_raises_under_dummy():
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

    from vllm_iluvatar.model_executor.layers.quantization.common import load_mode

    class Worker:
        def reload_weights(self, *args, **kwargs):
            return "reloaded"

        def _start_weight_update(self, is_draft: bool = False):
            return is_draft

    wrap_worker_reload_guards(Worker)
    load_mode.reset_load_mode()
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    worker = Worker()
    try:
        worker.reload_weights()
        raise AssertionError("reload_weights should reject dummy")
    except RuntimeError as exc:
        assert "one-shot" in str(exc)
    try:
        worker._start_weight_update()
        raise AssertionError("update_weights should reject dummy")
    except RuntimeError as exc:
        assert "one-shot" in str(exc)
    load_mode.reset_load_mode()
    load_mode.bind_load_mode(object())
    assert worker.reload_weights() == "reloaded"
    assert worker._start_weight_update() is False
