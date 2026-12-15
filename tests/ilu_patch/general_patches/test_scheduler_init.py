# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest


@pytest.mark.parametrize("mode", ["enabled", "disabled", "drift"])
def test_scheduler_init(monkeypatch, mode):
    from vllm.v1.core.sched import scheduler

    from vllm_iluvatar import envs, ilu_patch
    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.scheduler import patch_scheduler_init
    from vllm_iluvatar.models.deepseek_v41 import indexer_prefix_cache as ds
    from vllm_iluvatar.models.glm5next import eagle_proof_lru as glm

    calls = []

    class Scheduler:
        def __init__(self, config, *, fail=False):
            calls.append("init")
            if fail:
                raise ValueError("init failed")
            self.vllm_config = config

    original = Scheduler.__init__
    monkeypatch.setattr(scheduler, "Scheduler", Scheduler)
    monkeypatch.setattr(
        envs, "VLLM_ILU_GLM5NEXT_REFRESH_EAGLE_PROOF", mode != "disabled"
    )
    if mode == "drift":
        monkeypatch.setattr(glm, "FINDER_SHA", "mismatch")
    monkeypatch.setattr(glm, "eligible", lambda cfg, connectors: cfg.glm)
    monkeypatch.setattr(
        glm, "install_on_scheduler", lambda s, *_: calls.append(("glm", s))
    )
    monkeypatch.setattr(
        ds, "configure_indexer_prefix_hits", lambda s: calls.append(("ds", s))
    )

    package = patch_scheduler_init.__package__
    assert package.rpartition(".")[0] in ilu_patch._PATCH_PACKAGES
    assert package not in ilu_patch._PATCH_PACKAGES
    # Isolate this test from unrelated patches in the root package.
    monkeypatch.setattr(ilu_patch, "_PATCH_PACKAGES", [package])
    monkeypatch.setattr(ilu_patch, "_applied", False)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    ilu_patch.apply_general_patches()
    wrapped = Scheduler.__init__
    assert wrapped.__wrapped__ is original
    patch_scheduler_init.register()
    assert Scheduler.__init__ is wrapped

    first = Scheduler(NS(glm=True, kv_transfer_config=None))
    second = Scheduler(NS(glm=False, kv_transfer_config=None))
    expected = ["init"]
    if mode == "enabled":
        expected.append(("glm", first))
    assert calls == expected + [("ds", first), "init", ("ds", second)]
    calls.clear()
    with pytest.raises(ValueError, match="init failed"):
        Scheduler(None, fail=True)
    assert calls == ["init"]


def test_recursive_patch_discovery(tmp_path, monkeypatch):
    from vllm_iluvatar import ilu_patch

    root = tmp_path / "sample_ilu_patches"
    nested = root / "scheduler" / "cache"
    nested.mkdir(parents=True)
    for package in (root, nested.parent, nested):
        (package / "__init__.py").write_text(
            "def register(): raise AssertionError('registered a package')\n"
        )
    for directory in (root, nested.parent, nested):
        (directory / "patch.py").write_text(
            "from sample_ilu_patches import calls\n"
            "def register(): calls.append(__name__)\n"
        )
    (root / "helper.py").write_text("register = None\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    package = ilu_patch.importlib.import_module(root.name)
    package.calls = []
    monkeypatch.setattr(ilu_patch, "_PATCH_PACKAGES", [root.name])
    monkeypatch.setattr(ilu_patch, "_applied", False)
    ilu_patch.apply_general_patches()
    ilu_patch.apply_general_patches()
    assert sorted(package.calls) == [
        "sample_ilu_patches.patch",
        "sample_ilu_patches.scheduler.cache.patch",
        "sample_ilu_patches.scheduler.patch",
    ]
