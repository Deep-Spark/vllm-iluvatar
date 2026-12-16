# SPDX-License-Identifier: Apache-2.0
"""CPU tests for direct-context capability dispatch and proposal fallback."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark.speculator import (
    load_draft_model,
    propose,
)


def test_direct_propose_passes_shared_buffer_and_fallback_preserves_inputs():
    hidden = torch.empty(8, 16)
    original = torch.ones(3, 16)
    aux = [original]

    def community(*args, **kwargs):
        return args[3], args[4]

    owner = SimpleNamespace(hidden_states=hidden, _ilu_community_propose=community)
    batch = SimpleNamespace(num_tokens=3)
    got, got_aux = propose(owner, batch, None, None, original, aux)
    assert got is original and got_aux is aux
    owner._ilu_target_context_direct = True
    got, got_aux = propose(owner, batch, None, None, original, [])
    assert got.data_ptr() == hidden.data_ptr() and got.shape[0] == 3 and got_aux is None
    with pytest.raises(ValueError, match="unexpectedly exported"):
        propose(owner, batch, None, None, original, aux)


@pytest.mark.parametrize(
    "unsupported",
    [
        None,
        "pipeline_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
        "use_ubatching",
        "lora",
    ],
)
@pytest.mark.parametrize("capability", [None, False, True])
def test_load_dispatches_optional_capability_without_model_types(
    unsupported, capability
):
    parallel = SimpleNamespace(
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        use_ubatching=False,
    )
    config = SimpleNamespace(parallel_config=parallel, lora_config=None)
    if unsupported == "lora":
        config.lora_config = object()
    elif unsupported:
        setattr(parallel, unsupported, True if unsupported == "use_ubatching" else 2)
    calls = []
    model = SimpleNamespace()
    if capability is not None:

        def bind(target, output):
            calls.append((target, output))
            return capability

        model.try_bind_target_context = bind
    owner = SimpleNamespace(
        _ilu_community_load_draft_model=lambda *args: model,
        vllm_config=config,
        hidden_states=object(),
        _ilu_target_context_direct=True,
    )
    target = object()
    assert load_draft_model(owner, target, []) is model
    expected = unsupported is None and capability is not None
    assert bool(calls) is expected
    assert owner._ilu_target_context_direct is (expected and capability is True)
    if expected:
        assert calls == [(target, owner.hidden_states)]


def test_registration_twice_preserves_community_methods(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator as community

    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.spec_decode import (
        patch_dspark_speculator as wiring,
    )
    from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark import speculator as impl

    originals = {
        name: object() for name in ("_sample_sequential", "load_draft_model", "propose")
    }
    target = SimpleNamespace(**originals)
    monkeypatch.setattr(community, "DSparkSpeculator", target)
    monkeypatch.setattr(
        general_patch, "_APPLIED", general_patch._APPLIED - {wiring.__name__}
    )
    wiring.register()
    wiring.register()
    for name, original in originals.items():
        saved = "_ilu_community_" + name.lstrip("_")
        assert getattr(target, saved) is original
        assert getattr(target, name) is getattr(impl, name.lstrip("_"))


@pytest.mark.parametrize("reverse", [False, True])
def test_dflash_and_dspark_registration_order(monkeypatch, reverse):
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as flash
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator as spark

    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.spec_decode import (
        patch_dflash_speculator,
        patch_dspark_speculator,
    )
    from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark import speculator as impl

    class Base:
        _speculator_name = "test"

        def init_cudagraph_manager(self, mode):
            self.query_cudagraph_manager = SimpleNamespace(cudagraph_mode=mode)

        def capture(self):
            events.append("capture")

    class Draft(Base):
        _sample_sequential = load_draft_model = propose = object()

    events = []
    monkeypatch.setattr(flash, "DFlashSpeculator", Base)
    monkeypatch.setattr(spark, "DSparkSpeculator", Draft)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(general_patch, "_enabled", lambda name: False)
    monkeypatch.setenv("VLLM_ILU_DSPARK_BACKBONE_CG", "1")
    monkeypatch.setattr(impl, "get_pp_group", lambda: SimpleNamespace(world_size=2))
    modules = (patch_dflash_speculator, patch_dspark_speculator)
    for module in modules[::-1] if reverse else modules:
        module.register()
    installed = Base.init_cudagraph_manager, Base.capture
    for module in modules:
        module.register()
    assert installed == (Base.init_cudagraph_manager, Base.capture)
    assert Draft.init_cudagraph_manager is Base.init_cudagraph_manager
    assert not hasattr(Base, "_ilu_try_init_eager_graph")
    assert Draft._ilu_try_init_eager_graph is impl.try_init_backbone_graph
    for owner in (Base(), Draft()):
        owner.speculative_config = SimpleNamespace(enforce_eager=True)
        owner.init_cudagraph_manager(CUDAGraphMode.FULL)
        assert owner.query_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE
        owner.capture()
        assert not events
        owner.speculative_config.enforce_eager = False
        owner.init_cudagraph_manager(CUDAGraphMode.FULL)
        assert owner.query_cudagraph_manager.cudagraph_mode == CUDAGraphMode.FULL
        owner.capture()
        assert events.pop() == "capture"

    monkeypatch.setenv("VLLM_ILU_DSPARK_BACKBONE_CG", "0")
    monkeypatch.setattr(impl, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    disabled = Draft()
    disabled.speculative_config = SimpleNamespace(enforce_eager=True)
    disabled.init_cudagraph_manager(CUDAGraphMode.FULL)
    assert disabled.query_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE

    def warmup(capture):
        events.append("warmup")
        capture(owner)

    owner._ilu_capture_with_vocab_warmup = warmup
    owner.capture()
    assert events == ["warmup", "capture"]


def test_dflash_drift_prevents_partial_install(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as flash

    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.spec_decode import (
        patch_dflash_speculator as wiring,
    )

    class Base:
        def init_cudagraph_manager(self, mode):
            pass

        def capture(self):
            pass

    before = Base.init_cudagraph_manager, Base.capture
    monkeypatch.setattr(flash, "DFlashSpeculator", Base)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(general_patch, "_enabled", lambda name: True)
    monkeypatch.setitem(
        wiring._COMMUNITY_SOURCE_SHAS,
        wiring._COMMUNITY_INIT_CG,
        general_patch.source_sha(inspect.getsource(before[0])),
    )
    with pytest.raises(RuntimeError, match="capture"):
        wiring.register()
    assert before == (Base.init_cudagraph_manager, Base.capture)
    assert wiring.__name__ not in general_patch._APPLIED
