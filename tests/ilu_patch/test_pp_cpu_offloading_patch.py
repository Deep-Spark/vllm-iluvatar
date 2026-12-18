from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

import vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.offloading.config as config_impl
import vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.offloading.worker as reg_impl
import vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.offloading_connector as connector_impl
import vllm_iluvatar.models.deepseek_v41.indexer_kv as model_indexer
import vllm_iluvatar.models.deepseek_v41.offloading as model_offloading
import vllm_iluvatar.v1.core.kv_cache_utils as kv_impl
import vllm_iluvatar.v1.kv_offload.cpu.gpu_worker as gpu_impl
import vllm_iluvatar.v1.kv_offload.cpu.spec as spec_impl
from vllm_iluvatar.ilu_patch.general_patches.kv_cache import (
    patch_kv_cache_utils as planner_patch,
)
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
    patch_kv_cache_utils as indexer_patch,
)
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
    patch_offload_bindings,
    patch_pp_cpu_offloading,
)


@pytest.fixture(autouse=True)
def enable_pp_cpu_offload(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", "1")


def _make_planner(original):
    return kv_impl.make_get_kv_cache_configs(
        original,
        plan=indexer_patch._reserve,
        finalize=model_offloading.attach_offload_geometry_if_needed,
    )


def _config(
    *,
    pp_size: int = 2,
    tp_size: int = 1,
    world_size: int = 2,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["IluDeepseekV41ForCausalLM"],
            hf_config=SimpleNamespace(model_type="deepseek_v41"),
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=tp_size,
            world_size=world_size,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "IluNixlPushConnector",
                        "kv_role": "kv_producer",
                    },
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 30},
                    },
                ]
            },
        ),
    )


def _kv_config(num_blocks: int, total_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_tensors=[SimpleNamespace(size=total_size)],
    )


@pytest.mark.parametrize(
    "connector,extra,expected",
    [
        ("OffloadingConnector", {}, True),
        ("OffloadingConnector", None, True),
        (
            "MultiConnector",
            {"connectors": [{"kv_connector": "OffloadingConnector"}]},
            True,
        ),
        ("IluNixlPushConnector", {}, False),
        (None, None, False),
    ],
)
def test_native_offloading_detection(connector, extra, expected):
    cfg = _config()
    cfg.kv_transfer_config = (
        SimpleNamespace(kv_connector=connector, kv_connector_extra_config=extra)
        if connector
        else None
    )
    assert model_offloading._has_native_offloading(cfg) is expected


@pytest.mark.parametrize("empty_stage", [False, True])
def test_nonuniform_pp_geometry_is_attached_to_every_worker(
    monkeypatch,
    empty_stage,
) -> None:
    configs = [_kv_config(10, 1000), _kv_config(10, 3000)]
    if empty_stage:
        configs[0].kv_cache_groups = [SimpleNamespace(layer_names=[])]
        configs[0].hisparse_host_num_blocks = None
        configs[0].prefix_cacheable_group_ids = ()
    plan = _make_planner(lambda *_args: configs)

    result = plan(
        _config(),
        [{}, {}],
        [1, 1],
    )

    expected = (0, 300) if empty_stage else (100, 300)
    assert result is configs
    assert all(
        config._ilu_offload_worker_bytes_by_rank == expected for config in configs
    )


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize(
    "partition",
    [
        "3,3,3,3,2,3,2,21",
        "2,3,3,3,3,2,3,21",
        # The 1M prefill cut includes 19 unexecuted suffix layers on the last stage.
        pytest.param("3,3,3,3,3,2,2,21", id="1m-prefill"),
    ],
)
def test_dsv41_pp8_partition_is_accepted(monkeypatch, tp_size, partition) -> None:
    per_stage = (100, 200, 300, 400, 500, 600, 700, 800)
    geometry = tuple(value for value in per_stage for _ in range(tp_size))
    configs = [_kv_config(10, value * 10) for value in geometry]
    plan = _make_planner(lambda *_args: configs)
    monkeypatch.setenv(
        "VLLM_PP_LAYER_PARTITION",
        partition,
    )

    result = plan(
        _config(pp_size=8, tp_size=tp_size, world_size=8 * tp_size),
        [{}] * (8 * tp_size),
        [1] * (8 * tp_size),
    )

    assert result is configs
    assert all(
        config._ilu_offload_worker_bytes_by_rank == geometry for config in configs
    )


@pytest.mark.parametrize("tp_size", [1, 2])
def test_baseline_partition_keeps_geometry_validation(monkeypatch, tp_size) -> None:
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,3,3,3,3,2,3,21")
    config = _config(pp_size=8, tp_size=tp_size, world_size=8 * tp_size)
    geometry = tuple(value for value in range(8) for _ in range(tp_size))
    model_offloading._validate_target_geometry(config, geometry)
    with pytest.raises(ValueError, match="one KV geometry per worker"):
        model_offloading._validate_target_geometry(config, geometry[:-1])
    with pytest.raises(ValueError, match="byte"):
        model_offloading._validate_target_geometry(config, (-1,) * (8 * tp_size))
    with pytest.raises(ValueError, match="byte"):
        model_offloading._validate_target_geometry(config, (0,) * (8 * tp_size))
    if tp_size > 1:
        with pytest.raises(ValueError, match="TP ranks within one PP stage"):
            model_offloading._validate_target_geometry(config, (99,) + geometry[1:])
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "5,5,5,5,5,5,5,5")
    with pytest.raises(ValueError, match="expected the reviewed"):
        model_offloading._validate_target_geometry(config, geometry)


def test_dsv41_pp8_rejects_wrong_partition(monkeypatch) -> None:
    configs = [_kv_config(10, 1000) for _ in range(16)]
    plan = _make_planner(lambda *_args: configs)
    monkeypatch.setenv(
        "VLLM_PP_LAYER_PARTITION",
        "5,5,5,5,5,5,5,5",
    )

    with pytest.raises(
        ValueError,
        match="expected the reviewed 3,3,3,3,2,3,2,21 or 3,3,3,3,3,2,2,21",
    ):
        plan(
            _config(pp_size=8, tp_size=2, world_size=16),
            [{}] * 16,
            [1] * 16,
        )


def test_dsv41_rejects_tp_peer_geometry_mismatch(monkeypatch) -> None:
    configs = [_kv_config(10, 1000) for _ in range(16)]
    configs[5] = _kv_config(10, 2000)
    plan = _make_planner(lambda *_args: configs)
    monkeypatch.setenv(
        "VLLM_PP_LAYER_PARTITION",
        "3,3,3,3,2,3,2,21",
    )

    with pytest.raises(ValueError, match="TP ranks within one PP stage"):
        plan(
            _config(pp_size=8, tp_size=2, world_size=16),
            [{}] * 16,
            [1] * 16,
        )


def test_cpu_capacity_uses_sum_of_rank_geometry(monkeypatch) -> None:
    cpu_bytes = 10 * 4096

    def original_init(spec, _config):
        spec.extra_config = {"cpu_bytes_to_use": cpu_bytes}
        spec.blocks_per_chunk = 2
        spec.BLOCK_SIZE_ALIGNMENT = 4096
        spec.replicated_layout = False

    monkeypatch.setattr(
        spec_impl,
        "_ORIGINAL_SPEC_INIT",
        original_init,
    )
    spec = SimpleNamespace()
    config = SimpleNamespace(
        canonical_layout=False,
        parallel=SimpleNamespace(world_size=2, rank=1),
        _ilu_offload_worker_bytes_by_rank=(512, 1536),
        _ilu_rank_safe_offload_required=True,
    )

    spec_impl._ilu_cpu_offloading_spec_init(spec, config)

    assert spec.num_chunks == 10
    assert spec.kv_bytes_per_chunk == 4096
    assert spec.cpu_page_size_per_worker == 3072
    assert spec._ilu_nonuniform_pp_private


def test_geometry_propagates_into_offloading_config(monkeypatch) -> None:
    result_config = SimpleNamespace(extra_config={})
    monkeypatch.setattr(
        config_impl,
        "_ORIGINAL_BUILD_CONFIG",
        lambda *_args: result_config,
    )
    kv_config = SimpleNamespace(
        _ilu_offload_worker_bytes_by_rank=(100, 300),
    )

    result = config_impl._ilu_build_offloading_config(
        _config(),
        kv_config,
    )

    assert result is result_config
    assert result._ilu_offload_worker_bytes_by_rank == (100, 300)
    assert result._ilu_rank_safe_offload_required is True


def test_target_build_fails_closed_when_geometry_is_missing(
    monkeypatch,
) -> None:
    original = MagicMock()
    monkeypatch.setattr(
        config_impl,
        "_ORIGINAL_BUILD_CONFIG",
        original,
    )

    with pytest.raises(RuntimeError, match="geometry was not propagated"):
        config_impl._ilu_build_offloading_config(
            _config(),
            SimpleNamespace(),
        )

    original.assert_not_called()


def test_nonuniform_pp_worker_uses_private_rank_local_cpu_storage(
    monkeypatch,
) -> None:
    worker = SimpleNamespace(_mmap_region=None)
    create_worker = MagicMock(return_value=worker)
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.gpu_worker.CPUOffloadingWorker",
        create_worker,
    )
    spec = SimpleNamespace(
        _ilu_nonuniform_pp_private=True,
        blocks_per_chunk=1,
        num_chunks=17,
        cpu_page_size_per_worker=3072,
        kv_bytes_per_chunk=4096,
        config=SimpleNamespace(
            parallel=SimpleNamespace(rank=1),
            _ilu_offload_worker_bytes_by_rank=(512, 1536),
        ),
    )
    caches = SimpleNamespace(
        tensors=[
            SimpleNamespace(page_size_bytes=512),
            SimpleNamespace(page_size_bytes=1024),
        ]
    )

    result = spec_impl._ilu_create_cpu_offloading_worker(
        spec,
        caches,
    )

    assert result is worker
    create_worker.assert_called_once_with(
        kv_caches=caches,
        blocks_per_chunk=1,
        num_cpu_chunks=17,
        mmap_region=None,
    )


def test_zero_byte_rank_acknowledges_offload_jobs() -> None:
    from vllm_iluvatar.v1.worker.empty_offloading import EmptyOffloadingWorker

    spec = SimpleNamespace(
        _ilu_nonuniform_pp_private=True,
        num_chunks=17,
        cpu_page_size_per_worker=0,
        kv_bytes_per_chunk=4096,
        config=SimpleNamespace(
            parallel=SimpleNamespace(rank=0),
            _ilu_offload_worker_bytes_by_rank=(0, 1536),
        ),
    )
    caches = SimpleNamespace(tensors=[], group_data_refs=[[]])

    worker = spec_impl._ilu_create_cpu_offloading_worker(spec, caches)

    assert isinstance(worker, EmptyOffloadingWorker)
    assert worker.submit_store(7, MagicMock(), MagicMock())
    worker.wait({7})
    (result,) = worker.get_finished()
    assert result.job_id == 7 and result.success


def test_local_offloading_ignores_pp_handshake_without_state() -> None:
    connector = object.__new__(OffloadingConnector)
    connector.sentinel = object()
    state_before = vars(connector).copy()

    connector_impl._ilu_offloading_set_xfer_handshake_metadata_pp_aware(
        connector,
        {(0, 0): object(), (3, 1): object()},
    )

    assert vars(connector) == state_before


def test_multi_connector_fanout_preserves_nixl_pp_metadata() -> None:
    class PPAwareFake:
        received = None

        def set_xfer_handshake_metadata_pp_aware(self, metadata) -> None:
            self.received = metadata

    class LocalOffloadingFake:
        set_xfer_handshake_metadata_pp_aware = (
            connector_impl._ilu_offloading_set_xfer_handshake_metadata_pp_aware
        )

    remote = PPAwareFake()
    local = LocalOffloadingFake()
    multi = object.__new__(MultiConnector)
    multi._connectors = [remote, local]
    metadata = {(0, 0): object(), (3, 1): object()}

    multi.set_xfer_handshake_metadata_pp_aware(metadata)

    assert remote.received is metadata
    assert vars(local) == {}


def test_unadapted_base_connector_still_rejects_pp_metadata() -> None:
    with pytest.raises(
        ValueError,
        match="does not support PP-disaggregated KV transfer",
    ):
        KVConnectorBase_V1.set_xfer_handshake_metadata_pp_aware(
            SimpleNamespace(),
            {(0, 0): object(), (1, 0): object()},
        )


def test_runtime_offloading_class_can_bind_local_noop(monkeypatch) -> None:
    monkeypatch.setattr(
        OffloadingConnector,
        "set_xfer_handshake_metadata_pp_aware",
        KVConnectorBase_V1.set_xfer_handshake_metadata_pp_aware,
    )

    patch_pp_cpu_offloading._bind_offloading_handshake_noop()

    expected = connector_impl._ilu_offloading_set_xfer_handshake_metadata_pp_aware
    assert OffloadingConnector.set_xfer_handshake_metadata_pp_aware is expected


def test_required_spec_rejects_missing_geometry_or_marker(
    monkeypatch,
) -> None:
    original = MagicMock()
    monkeypatch.setattr(
        spec_impl,
        "_ORIGINAL_SPEC_INIT",
        original,
    )
    monkeypatch.setenv("VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", "1")

    with pytest.raises(RuntimeError, match="geometry/marker is missing"):
        spec_impl._ilu_cpu_offloading_spec_init(
            SimpleNamespace(),
            SimpleNamespace(
                _ilu_offload_worker_bytes_by_rank=(512, 1536),
            ),
        )

    original.assert_not_called()


def test_non_target_model_does_not_need_rank_safe_geometry() -> None:
    config = _config()
    config.model_config.architectures = ["OtherArchitecture"]
    config.model_config.hf_config.model_type = "other"

    assert not model_offloading._needs_rank_safe_geometry(config)


@pytest.mark.parametrize("pp_size", [1, 2])
def test_dsv41_reserves_indexer_scales_without_pp_offload(monkeypatch, pp_size):
    from vllm_iluvatar import envs

    monkeypatch.setitem(envs.__dict__, "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", False)
    cfg = _config(pp_size=pp_size, world_size=pp_size)
    if pp_size > 1:
        cfg.kv_transfer_config = None
    monkeypatch.setattr(kv_impl, "use_fp8_ds_mla_wire_staging", lambda _: False)
    monkeypatch.setattr(kv_impl, "use_host_staging_wire", lambda _: False)
    configs = [_kv_config(10, 100) for _ in range(pp_size)]
    reserve = MagicMock(return_value=configs)
    monkeypatch.setattr(model_indexer, "reserve_indexer_scale_memory", reserve)
    monkeypatch.setattr(
        model_offloading,
        "_worker_bytes_per_block",
        MagicMock(side_effect=AssertionError),
    )
    original = MagicMock()
    specs, budgets = [{} for _ in configs], [1000] * pp_size
    assert _make_planner(original)(cfg, specs, budgets) is configs
    reserve.assert_called_once_with(original, cfg, specs, budgets)
    assert all(not hasattr(c, "_ilu_offload_worker_bytes_by_rank") for c in configs)


@pytest.mark.parametrize("raw", [None, "0"])
def test_disabled_pp_with_native_connector_preserves_indexer(monkeypatch, raw):
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    from vllm_iluvatar.ilu_patch import general_patch

    key = "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED"
    if raw is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, raw)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    engine, worker = EngineCore._initialize_kv_caches, WorkerWrapperBase.init_device
    patch_offload_bindings.register()
    assert EngineCore._initialize_kv_caches is engine
    assert WorkerWrapperBase.init_device is worker
    cfg = _config()
    assert model_offloading.uses_pp_offloading(cfg)
    plans = [_kv_config(10, 100), _kv_config(10, 200)]
    reserve = MagicMock(return_value=plans)
    monkeypatch.setattr(model_indexer, "reserve_indexer_scale_memory", reserve)
    assert _make_planner(MagicMock())(cfg, [{}, {}], [100, 200]) is plans
    reserve.assert_called_once()
    assert all(not hasattr(c, "_ilu_offload_worker_bytes_by_rank") for c in plans)
    build = MagicMock()
    monkeypatch.setattr(config_impl, "_ORIGINAL_BUILD_CONFIG", build)
    assert config_impl._ilu_build_offloading_config(cfg, plans[0]) is build.return_value
    build.assert_called_once_with(cfg, plans[0])


def test_dsv41_failed_replan_restores_wire_context(monkeypatch):
    before = kv_impl._ordered_worker_specs.get()
    monkeypatch.setattr(kv_impl, "use_fp8_ds_mla_wire_staging", lambda _: True)

    def reserve(original, *args):
        assert kv_impl._ordered_worker_specs.get() is not before
        original(*args)
        raise ValueError("insufficient scale budget")

    def unexpected(*args):
        pytest.fail("failed planning must skip post-processing")

    monkeypatch.setattr(model_indexer, "reserve_indexer_scale_memory", reserve)
    monkeypatch.setattr(kv_impl, "_resize_wire_config", unexpected)
    monkeypatch.setattr(kv_impl, "_attach_group_pp_owners", unexpected)
    monkeypatch.setattr(
        model_offloading, "attach_offload_geometry_if_needed", unexpected
    )
    with pytest.raises(ValueError, match="insufficient scale budget"):
        _make_planner(lambda *_: [object()])(_config(), [{}], [100])
    assert kv_impl._ordered_worker_specs.get() is before


def test_dsv41_wire_context_and_finalization_order(monkeypatch):
    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_kv_cache_utils as model,
    )

    monkeypatch.setattr(planner_patch, "_budget", None)
    monkeypatch.setattr(planner_patch, "_after_plan", None)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    events = []
    configs = [object()]
    before = kv_impl._ordered_worker_specs.get()
    contexts = []

    def allocate(*args):
        events.append("allocate")
        contexts.append(kv_impl._ordered_worker_specs.get())
        return configs

    def reserve(original, *args):
        events.append("reserve")
        original(*args)
        return original(*args)

    def validate(_):
        assert kv_impl._ordered_worker_specs.get() is before
        events.append("validate")

    def resize(_):
        assert kv_impl._ordered_worker_specs.get() is before
        events.append("resize")

    monkeypatch.setattr(model_offloading, "validate_offload_target", validate)
    monkeypatch.setattr(kv_impl, "use_fp8_ds_mla_wire_staging", lambda _: True)
    monkeypatch.setattr(model_indexer, "reserve_indexer_scale_memory", reserve)
    monkeypatch.setattr(kv_impl, "_resize_wire_config", resize)
    monkeypatch.setattr(
        kv_impl, "_attach_group_pp_owners", lambda *_: events.append("owners")
    )
    monkeypatch.setattr(
        model_offloading,
        "attach_offload_geometry_if_needed",
        lambda cfg, *_: events.append("geometry")
        if model_offloading._needs_rank_safe_geometry(cfg)
        else None,
    )

    cfg = _config()
    planner = kv_impl.make_get_kv_cache_configs(
        allocate, plan=planner_patch._plan, finalize=planner_patch._finalize
    )
    assert planner(cfg, [{}], [100]) is configs
    assert len(contexts) == 1
    assert events == ["allocate", "resize", "owners"]
    events.clear()
    contexts.clear()
    # CPU offload can finalize plans even without the split indexer.
    planner_patch.register_finalizer(model_offloading.attach_offload_geometry_if_needed)
    assert planner(cfg, [{}], [100]) is configs
    assert events == ["allocate", "resize", "owners", "geometry"]
    events.clear()
    contexts.clear()
    model.register()
    model.register()
    assert planner(cfg, [{}], [100]) is configs
    assert len(contexts) == 2
    assert contexts[0] is contexts[1] and contexts[0] is not None
    assert kv_impl._ordered_worker_specs.get() is before
    assert events == [
        "reserve",
        "allocate",
        "allocate",
        "resize",
        "owners",
        "geometry",
    ]
    events.clear()
    cfg.model_config = None
    assert planner(cfg, [{}], [100]) is configs
    assert events == ["allocate", "resize", "owners"]


def test_pp1_does_not_need_rank_safe_geometry() -> None:
    config = _config(pp_size=1, tp_size=2, world_size=2)

    assert not model_offloading._needs_rank_safe_geometry(config)


def test_invalid_world_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="world_size == pp_size"):
        model_offloading._validate_target_geometry(
            _config(pp_size=8, tp_size=2, world_size=15),
            (100,) * 15,
        )


def test_cpu_capacity_rejects_less_than_one_aggregate_chunk(
    monkeypatch,
) -> None:
    def original_init(spec, _config):
        spec.extra_config = {"cpu_bytes_to_use": 4095}
        spec.blocks_per_chunk = 2
        spec.BLOCK_SIZE_ALIGNMENT = 4096
        spec.replicated_layout = False

    monkeypatch.setattr(
        spec_impl,
        "_ORIGINAL_SPEC_INIT",
        original_init,
    )

    with pytest.raises(ValueError, match="smaller than one aggregate"):
        spec_impl._ilu_cpu_offloading_spec_init(
            SimpleNamespace(),
            SimpleNamespace(
                canonical_layout=False,
                parallel=SimpleNamespace(world_size=2, rank=0),
                _ilu_offload_worker_bytes_by_rank=(512, 1536),
                _ilu_rank_safe_offload_required=True,
            ),
        )


def test_canonical_layout_is_rejected(monkeypatch) -> None:
    def original_init(spec, _config):
        spec.extra_config = {"cpu_bytes_to_use": 1 << 20}
        spec.blocks_per_chunk = 1
        spec.BLOCK_SIZE_ALIGNMENT = 4096
        spec.replicated_layout = False

    monkeypatch.setattr(
        spec_impl,
        "_ORIGINAL_SPEC_INIT",
        original_init,
    )

    with pytest.raises(ValueError, match="canonical_layout is not supported"):
        spec_impl._ilu_cpu_offloading_spec_init(
            SimpleNamespace(),
            SimpleNamespace(
                canonical_layout=True,
                parallel=SimpleNamespace(world_size=2, rank=0),
                _ilu_offload_worker_bytes_by_rank=(512, 1536),
                _ilu_rank_safe_offload_required=True,
            ),
        )


def test_private_worker_rejects_geometry_mismatch(monkeypatch) -> None:
    create_worker = MagicMock()
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.gpu_worker.CPUOffloadingWorker",
        create_worker,
    )
    spec = SimpleNamespace(
        _ilu_nonuniform_pp_private=True,
        blocks_per_chunk=1,
        num_chunks=17,
        cpu_page_size_per_worker=1536,
        kv_bytes_per_chunk=4096,
        config=SimpleNamespace(
            parallel=SimpleNamespace(rank=1),
            _ilu_offload_worker_bytes_by_rank=(512, 1536),
        ),
    )
    caches = SimpleNamespace(tensors=[SimpleNamespace(page_size_bytes=1024)])

    with pytest.raises(RuntimeError, match="do not match propagated geometry"):
        spec_impl._ilu_create_cpu_offloading_worker(
            spec,
            caches,
        )

    create_worker.assert_not_called()


def test_generic_worker_path_is_preserved_when_not_required(
    monkeypatch,
) -> None:
    original = MagicMock(return_value="generic-worker")
    monkeypatch.setattr(
        spec_impl,
        "_ORIGINAL_CREATE_WORKER",
        original,
    )
    monkeypatch.delenv("VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", raising=False)
    spec = SimpleNamespace(_ilu_nonuniform_pp_private=False)
    caches = object()

    result = spec_impl._ilu_create_cpu_offloading_worker(
        spec,
        caches,
    )

    assert result == "generic-worker"
    original.assert_called_once_with(spec, caches)


@pytest.mark.parametrize(
    "raw, required", [("1", True), ("true", True), ("0", False), ("false", False)]
)
def test_required_flag_uses_registered_boolean_reader(monkeypatch, raw, required):
    monkeypatch.setenv("VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", raw)
    original = MagicMock()
    monkeypatch.setattr(spec_impl, "_ORIGINAL_CREATE_WORKER", original)
    spec = SimpleNamespace(
        config=SimpleNamespace(_ilu_rank_safe_offload_required=True),
        _ilu_nonuniform_pp_private=False,
    )
    caches = object()
    if required:
        with pytest.raises(RuntimeError, match="cannot use generic worker path"):
            spec_impl._ilu_create_cpu_offloading_worker(spec, caches)
        original.assert_not_called()
    else:
        assert (
            spec_impl._ilu_create_cpu_offloading_worker(spec, caches)
            is original.return_value
        )
        original.assert_called_once_with(spec, caches)


def test_required_flag_respects_explicit_registered_disable(monkeypatch):
    from vllm_iluvatar import envs

    monkeypatch.setenv("VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", "true")
    monkeypatch.setitem(envs.__dict__, "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", False)
    sentinel = object()
    monkeypatch.setattr(spec_impl, "_ORIGINAL_CREATE_WORKER", lambda *_: sentinel)
    assert (
        spec_impl._ilu_create_cpu_offloading_worker(
            SimpleNamespace(
                config=SimpleNamespace(_ilu_rank_safe_offload_required=True)
            ),
            None,
        )
        is sentinel
    )


def test_general_registration_defers_model_checks(monkeypatch):
    import sys

    import vllm_iluvatar
    from vllm_iluvatar import envs, ilu_patch, ilu_register
    from vllm_iluvatar.distributed import kv_transfer

    monkeypatch.setitem(sys.modules, "ixformer", MagicMock())
    stages = []
    for module, name in (
        (envs, "apply"),
        (ilu_patch, "apply_general_patches"),
        (ilu_register, "apply_oot_registrations"),
        (kv_transfer, "apply_kv_transfer_registrations"),
    ):
        monkeypatch.setattr(module, name, lambda name=name: stages.append(name))

    attest = MagicMock(side_effect=AssertionError("no model selected yet"))
    monkeypatch.setattr(patch_pp_cpu_offloading, "attest_required_bindings", attest)
    vllm_iluvatar.register_general()
    attest.assert_not_called()
    assert stages == [
        "apply",
        "apply_general_patches",
        "apply_oot_registrations",
        "apply_kv_transfer_registrations",
    ]


@pytest.mark.parametrize("target", ["text", "vl", "other", "missing"])
def test_offload_checks_follow_model_in_each_process(monkeypatch, target):
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_offload_bindings,
    )

    config = _config()
    if target == "vl":
        config.model_config = SimpleNamespace(
            architectures=["IluDeepseekV41VLForCausalLM"]
        )
    elif target == "other":
        config.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_moe")
        )
    elif target == "missing":
        config.model_config = None

    events = []

    def initialize(self, vllm_config):
        events.append("engine")
        return vllm_config

    def init_device(self):
        events.append("worker")
        return self.vllm_config

    monkeypatch.setattr(EngineCore, "_initialize_kv_caches", initialize)
    monkeypatch.setattr(WorkerWrapperBase, "init_device", init_device)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(
        patch_pp_cpu_offloading,
        "attest_required_bindings",
        lambda: events.append("check"),
    )
    patch_offload_bindings.register()
    patch_offload_bindings.register()
    obj = SimpleNamespace(vllm_config=config)
    assert WorkerWrapperBase.init_device(obj) is config
    assert EngineCore._initialize_kv_caches(obj, vllm_config=config) is config
    if target in ("text", "vl"):
        assert events == ["check", "worker", "check", "engine"]
    else:
        assert events == ["worker", "engine"]


def test_wiring_preserves_aliases_idempotence_and_provenance():
    # Isolate process-wide rebind propagation from other tests' imports.
    import os
    import subprocess
    import sys

    code = r"""
import sys
from types import ModuleType
from vllm.v1.core import kv_cache_utils
from vllm.v1.kv_offload.cpu.gpu_worker import CPUOffloadingWorker
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import patch_pp_cpu_offloading as patch
from vllm_iluvatar.v1.kv_offload.cpu import gpu_worker as impl

from vllm_iluvatar.ilu_patch.general_patches.kv_cache import patch_kv_cache_utils as planner
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import patch_kv_cache_utils as model_planner
from vllm_iluvatar import envs
envs.apply()
alias = ModuleType('vllm._ilu_offload_alias_test')
alias.get_kv_cache_configs = kv_cache_utils.get_kv_cache_configs
sys.modules[alias.__name__] = alias
patch.register()
assert kv_cache_utils.get_kv_cache_configs is alias.get_kv_cache_configs
planner.register()
model_planner.register()
installed = kv_cache_utils.get_kv_cache_configs
planner.register()
model_planner.register()
patch.register()
assert kv_cache_utils.get_kv_cache_configs is installed
original = impl._ORIGINAL_WORKER_INIT
patch._apply()
assert impl._ORIGINAL_WORKER_INIT is original
assert CPUOffloadingWorker.__init__ is impl._ilu_cpu_offloading_worker_init
assert CPUOffloadingWorker.__init__.__module__ == impl.__name__
assert alias.get_kv_cache_configs is kv_cache_utils.get_kv_cache_configs is installed
from unittest.mock import patch as replace

def check_bindings(failed=None):
    with replace.object(patch.logger, "warning") as warn:
        with replace.dict(vars(envs), VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED=False):
            patch.attest_required_bindings()
        if failed is None:
            warn.assert_not_called()
            patch.attest_required_bindings()
            return
        warn.assert_called_once()
        assert failed in warn.call_args.args[0]
        try:
            patch.attest_required_bindings()
        except RuntimeError as exc:
            assert failed in str(exc)
        else:
            raise AssertionError(f"required binding {failed} was not checked")
        warn.assert_called_once()

check_bindings()
with replace.object(planner, "_after_plan", None):
    check_bindings("planner_finalizer")
with replace.object(CPUOffloadingWorker, "__init__", lambda self: None):
    check_bindings("worker_init")
with replace.object(kv_cache_utils, "get_kv_cache_configs"):
    del kv_cache_utils.get_kv_cache_configs
    check_bindings("planner")
check_bindings()
# Exercise the real startup methods, without starting devices or allocating KV.
from types import SimpleNamespace as NS
from unittest.mock import Mock
from vllm.v1.engine import core
from vllm.v1.worker.worker_base import WorkerWrapperBase
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import patch_offload_bindings
patch_offload_bindings.register()
target = NS(model_config=NS(hf_config=NS(model_type="deepseek_v41")),parallel_config=NS(pipeline_parallel_size=2,tensor_parallel_size=1,world_size=2),kv_transfer_config=NS(kv_connector="OffloadingConnector"))
other = NS(model_config=NS(hf_config=NS(model_type="llama")))
assert core.get_kv_cache_configs is installed

class ReachedOriginal(Exception):
    pass

def expect_failure(function, expected):
    try:
        function()
    except RuntimeError as exc:
        assert expected in str(exc), str(exc)
    else:
        raise AssertionError(f"missing failure for {expected}")

def start(config):
    return core.EngineCore._initialize_kv_caches(NS(), config)

with replace.object(core, "register_all_kvcache_specs", side_effect=ReachedOriginal) as first:
    for module, attr, failure in (
        (kv_cache_utils, "get_kv_cache_configs", "planner"),
        (core, "get_kv_cache_configs", "engine_planner"),
        (planner, "_after_plan", "planner_finalizer"),
    ):
        with replace.object(module, attr, Mock(side_effect=AssertionError)) as broken:
            first.reset_mock()
            expect_failure(lambda: start(target), failure)
            first.assert_not_called()
            broken.assert_not_called()
            for cfg, enabled in ((other, True), (target, False)):
                first.reset_mock()
                with replace.dict(vars(envs), VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED=enabled):
                    try:
                        start(cfg)
                    except ReachedOriginal:
                        pass
                first.assert_called_once_with(cfg)
    check_bindings()
    with replace.object(CPUOffloadingWorker, "__init__", lambda self: None):
        first.reset_mock()
        expect_failure(lambda: start(target), "worker_init")
        first.assert_not_called()

with replace.object(CPUOffloadingWorker, "__init__", lambda self: None):
    expect_failure(lambda: WorkerWrapperBase.init_device(NS(vllm_config=target)), "worker_init")

# A replacement that drops geometry must fail at the offload boundary.
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import config as offload_config
with replace.object(core, "get_kv_cache_configs", return_value=[NS(), NS()]):
    check_bindings("engine_planner")
    plans = core.get_kv_cache_configs(target, [{}, {}], [100, 200])
    expect_failure(lambda: offload_config.build_offloading_config(target, plans[0]),
                   "geometry was not propagated")
"""
    env = os.environ.copy()
    env.update(
        VLLM_ILUVATAR_ENABLE_STARTUP_PATCH="0",
        VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED="true",
        VLLM_ILU_PATCH_CHECK_FINGERPRINT="1",
        VLLM_ILU_PATCH_CHECK_SIGNATURE="1",
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("method", ["__init__", "shutdown"])
def test_worker_source_drift_only_blocks_private_allocation(monkeypatch, method):
    from tests.kv_cache_patch_utils import isolated_cpu_worker

    monkeypatch.setenv("VLLM_ILU_PATCH_CHECK_FINGERPRINT", "1")
    snapshot = "WORKER_INIT" if method == "__init__" else "WORKER_SHUTDOWN"
    monkeypatch.setattr(patch_pp_cpu_offloading, snapshot, "def changed(): pass")
    patch_pp_cpu_offloading.validate_private_worker_baseline.cache_clear()
    worker_cls = isolated_cpu_worker(monkeypatch)

    original_init = MagicMock()
    with monkeypatch.context() as shared:
        shared.setattr(gpu_impl, "_ORIGINAL_WORKER_INIT", original_init)
        worker_cls(object(), 1, 1, mmap_region=object())
    original_init.assert_called_once()

    with pytest.raises(RuntimeError, match=f"{method} source changed"):
        worker_cls(object(), 1, 1)


@pytest.mark.parametrize("paired", [False, True])
def test_registration_selects_paired_pages_or_community(monkeypatch, paired):
    from vllm_iluvatar.models.deepseek_v41 import offloading

    pages, caches, context, config = object(), object(), object(), object()
    calls = []
    worker = SimpleNamespace(
        kv_cache_config=config,
        vllm_config=SimpleNamespace(
            model_config=_config().model_config,
            compilation_config=SimpleNamespace(static_forward_context=context),
        ),
        _init_worker=lambda value: calls.append(value),
    )
    monkeypatch.setattr(
        offloading, "has_paired_pages", lambda value: value is config and paired
    )

    def canonical(actual_config, actual_caches, actual_context):
        assert (actual_config, actual_caches, actual_context) == (
            config,
            caches,
            context,
        )
        return pages

    monkeypatch.setattr(offloading, "canonical_paired_pages", canonical)
    monkeypatch.setattr(
        reg_impl,
        "_ORIGINAL_REGISTER_KV",
        lambda self, value: calls.append((self, value)),
    )
    reg_impl._ilu_register_kv_caches(worker, caches)
    assert calls == ([pages] if paired else [(worker, caches)])


@pytest.mark.parametrize("required", [False, True])
def test_non_dsv41_skips_model_offload_even_with_matching_pages(monkeypatch, required):
    from vllm_iluvatar import envs

    monkeypatch.setitem(envs.__dict__, "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", required)
    cfg = _config()
    cfg.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="other"))
    # Reusing a dtype or an old geometry attribute must not select DSV4.1.
    page = SimpleNamespace(cache_dtype_str="int8_indexer_split")
    kv = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=["layer"], kv_cache_spec=page)],
        _ilu_offload_worker_bytes_by_rank=(100, 200),
    )
    assert model_offloading.has_paired_pages(kv)
    monkeypatch.setattr(kv_impl, "use_fp8_ds_mla_wire_staging", lambda _: False)
    monkeypatch.setattr(kv_impl, "use_host_staging_wire", lambda _: False)
    monkeypatch.setattr(
        model_indexer,
        "reserve_indexer_scale_memory",
        MagicMock(side_effect=AssertionError),
    )
    configs = [_kv_config(10, 100)]
    original = MagicMock(return_value=configs)
    specs, budget = [{"layer": page}], [1000]
    assert _make_planner(original)(cfg, specs, budget) is configs
    original.assert_called_once_with(cfg, specs, budget)
    assert not hasattr(configs[0], "_ilu_offload_worker_bytes_by_rank")

    normalized = SimpleNamespace()
    build = MagicMock(return_value=normalized)
    monkeypatch.setattr(config_impl, "_ORIGINAL_BUILD_CONFIG", build)
    assert config_impl._ilu_build_offloading_config(cfg, kv) is normalized
    build.assert_called_once_with(cfg, kv)
    assert not vars(normalized)
    spec = SimpleNamespace(config=normalized)
    init = MagicMock(return_value=None)
    create, register = MagicMock(), MagicMock()
    monkeypatch.setattr(spec_impl, "_ORIGINAL_SPEC_INIT", init)
    monkeypatch.setattr(spec_impl, "_ORIGINAL_CREATE_WORKER", create)
    monkeypatch.setattr(reg_impl, "_ORIGINAL_REGISTER_KV", register)
    spec_impl._ilu_cpu_offloading_spec_init(spec, normalized)
    init.assert_called_once_with(spec, normalized)
    assert spec_impl._ilu_create_cpu_offloading_worker(spec, kv) is create.return_value
    create.assert_called_once_with(spec, kv)
    worker = SimpleNamespace(vllm_config=cfg, kv_cache_config=kv)
    assert reg_impl._ilu_register_kv_caches(worker, kv) is register.return_value
    register.assert_called_once_with(worker, kv)


@pytest.mark.parametrize("invalid", ["pp1", "missing", "no_native_child"])
def test_required_dsv41_rejects_invalid_target_before_planning(monkeypatch, invalid):
    from vllm_iluvatar import envs

    monkeypatch.setitem(envs.__dict__, "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", True)
    cfg = _config()
    if invalid == "pp1":
        cfg.parallel_config.pipeline_parallel_size = 1
    elif invalid == "missing":
        cfg.kv_transfer_config = None
    else:
        cfg.kv_transfer_config.kv_connector_extra_config = {"connectors": []}
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    from vllm_iluvatar.ilu_patch import general_patch

    monkeypatch.setattr(general_patch, "_APPLIED", set())
    original = MagicMock(side_effect=AssertionError)
    monkeypatch.setattr(EngineCore, "_initialize_kv_caches", original)
    monkeypatch.setattr(WorkerWrapperBase, "init_device", MagicMock())
    patch_offload_bindings.register()
    with pytest.raises(RuntimeError, match="target predicate is false"):
        EngineCore._initialize_kv_caches(SimpleNamespace(), cfg)
    original.assert_not_called()


@pytest.mark.parametrize("connector", ["MultiConnector", "OffloadingConnector"])
def test_required_valid_target_plans_without_worker_attestation(monkeypatch, connector):
    from vllm_iluvatar import envs

    monkeypatch.setitem(envs.__dict__, "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", True)
    monkeypatch.setattr(
        patch_pp_cpu_offloading,
        "attest_required_bindings",
        MagicMock(side_effect=AssertionError),
    )
    cfg = _config()
    cfg.kv_transfer_config.kv_connector = connector
    configs = [_kv_config(10, 100), _kv_config(10, 200)]
    original = MagicMock(return_value=configs)
    assert _make_planner(original)(cfg, [{}, {}], [100, 200]) is configs
    original.assert_called_once()
    assert all(c._ilu_offload_worker_bytes_by_rank == (10, 20) for c in configs)


def test_required_offload_survives_normalized_config_copy(monkeypatch):
    from dataclasses import dataclass, replace

    from vllm_iluvatar import envs

    @dataclass(frozen=True)
    class Normalized:
        extra_config: dict

    monkeypatch.setitem(envs.__dict__, "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", True)
    original_extra = {"cpu_bytes_to_use": 4096}
    monkeypatch.setattr(
        config_impl, "_ORIGINAL_BUILD_CONFIG", lambda *_: Normalized(original_extra)
    )
    kv = SimpleNamespace(_ilu_offload_worker_bytes_by_rank=(512, 1536))
    normalized = config_impl._ilu_build_offloading_config(_config(), kv)
    assert original_extra == {"cpu_bytes_to_use": 4096}
    copied = replace(normalized)
    assert not hasattr(copied, "_ilu_offload_worker_bytes_by_rank")
    assert not hasattr(copied, "_ilu_rank_safe_offload_required")
    init, create = MagicMock(), MagicMock()
    monkeypatch.setattr(spec_impl, "_ORIGINAL_SPEC_INIT", init)
    monkeypatch.setattr(spec_impl, "_ORIGINAL_CREATE_WORKER", create)
    spec = SimpleNamespace(config=copied)
    with pytest.raises(RuntimeError, match="geometry/marker"):
        spec_impl._ilu_cpu_offloading_spec_init(spec, copied)
    with pytest.raises(RuntimeError, match="generic worker"):
        spec_impl._ilu_create_cpu_offloading_worker(spec, None)
    init.assert_not_called()
    create.assert_not_called()
