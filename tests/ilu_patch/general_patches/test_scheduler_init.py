# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest


@pytest.mark.parametrize("mode", ["enabled", "disabled", "drift"])
def test_scheduler_init(monkeypatch, mode):
    from vllm.v1.core.sched import scheduler

    from vllm_iluvatar import envs, ilu_patch
    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.models import patch_scheduler_init
    from vllm_iluvatar.models.deepseek_v41 import indexer_prefix_cache as ds
    from vllm_iluvatar.models.glm5next import eagle_proof_lru as glm

    calls = []

    class Scheduler:
        def __init__(self, config, *, fail=False):
            calls.append("init")
            if fail:
                raise ValueError("init failed")
            self.vllm_config = config
            self.block_size = 64
            self.prefix_replay_tokens = 128
            self.connector = NS(prefix_replay_alignment=2)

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
    # Avoid registering unrelated model patches in this unit test.
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    patch_scheduler_init.register()
    wrapped = Scheduler.__init__
    assert wrapped.__wrapped__ is original
    patch_scheduler_init.register()
    assert Scheduler.__init__ is wrapped

    first = Scheduler(NS(glm=True, kv_transfer_config=None))
    text = NS(model_type="deepseek_v41_text")
    model = NS(hf_config=NS(text_config=text))
    second = Scheduler(NS(glm=False, kv_transfer_config=None, model_config=model))
    assert not hasattr(first, "_ilu_prefix_replay_alignment")
    request = NS(
        num_prompt_tokens=130,
        kv_transfer_params={"do_remote_prefill": True, "transfer_id": "t"},
    )
    assert second._ilu_prefix_replay_alignment(request, 130, True, 0) == (130, True)
    expected = ["init"]
    if mode == "enabled":
        expected.append(("glm", first))
    assert calls == expected + [("ds", first), "init", ("ds", second)]
    calls.clear()
    with pytest.raises(ValueError, match="init failed"):
        Scheduler(None, fail=True)
    assert calls == ["init"]


def test_prefill_budget_is_bound_only_to_dsv41_producer(monkeypatch):
    from vllm.v1.core.sched import scheduler

    from vllm_iluvatar.ilu_patch.general_patches.models import patch_scheduler_init
    from vllm_iluvatar.models.deepseek_v41 import indexer_prefix_cache, prefill_supply
    from vllm_iluvatar.models.glm5next import eagle_proof_lru

    class Scheduler:
        def __init__(self, model_type):
            self.vllm_config = NS(
                model_config=NS(hf_text_config=NS(model_type=model_type)),
                kv_transfer_config=NS(is_kv_producer=True, is_kv_consumer=False),
            )
            self.hash_block_size = 64

        def _free_request(self, request, *, delay_free_blocks):
            return delay_free_blocks

    monkeypatch.setattr(scheduler, "Scheduler", Scheduler)
    monkeypatch.setitem(vars(prefill_supply.envs), "VLLM_PP_LAYER_PARTITION", "1,1")
    monkeypatch.setattr(
        indexer_prefix_cache, "configure_indexer_prefix_hits", lambda s: None
    )
    monkeypatch.setattr(eagle_proof_lru, "make_eagle_proof_configurator", lambda: None)
    patch_scheduler_init._apply()
    target = Scheduler("deepseek_v41_text")
    other = Scheduler("glm5_next_text")
    request = NS(
        is_finished=lambda: True,
        num_computed_tokens=64,
        num_prompt_tokens=64,
        status=NS(name="FINISHED_STOPPED"),
        block_hashes=[b"prefix"],
    )
    for instance in (target, other):
        assert instance._free_request(request, delay_free_blocks=True) is True
    assert list(target._p_supply_state.seen) == [b"prefix"]
    assert "_free_request" not in vars(other)
    assert not hasattr(other, "_p_supply_state")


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


def test_schedule_discovery_retries_with_fresh_rules(monkeypatch):
    from vllm_iluvatar import ilu_patch

    installed = []
    modules = {
        "z": NS(SCHEDULE_TRANSFORM="last"),
        "a": NS(SCHEDULE_TRANSFORM="first"),
        "installer": NS(register_schedule=installed.append),
    }
    entries = [NS(name=name, ispkg=False) for name in ("z", "a", "z")]

    def load(name):
        return NS(__name__=name, __path__=[]) if name == "root" else modules[name]

    monkeypatch.setattr(ilu_patch, "_applied", False)
    monkeypatch.setattr(ilu_patch, "_PATCH_PACKAGES", ["root"])
    monkeypatch.setattr(ilu_patch, "importlib", NS(import_module=load))
    monkeypatch.setattr(
        ilu_patch, "pkgutil", NS(walk_packages=lambda *a, **kw: entries)
    )
    with pytest.raises(RuntimeError, match="without an installer"):
        ilu_patch.apply_general_patches()
    assert not installed
    modules["a"].SCHEDULE_TRANSFORM = "updated"
    entries.append(NS(name="installer", ispkg=False))
    ilu_patch.apply_general_patches()
    ilu_patch.apply_general_patches()
    assert installed == [("updated", "last")]
