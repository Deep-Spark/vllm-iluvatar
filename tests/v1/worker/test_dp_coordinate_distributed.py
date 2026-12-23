# SPDX-License-Identifier: Apache-2.0
"""Two real DP processes: coordination -> forward metadata -> GLM dispatch.

Uses the supported CPU/Gloo DP synchronization path. Only downstream MoE
compute is substituted: endpoint collectives verify that both ranks selected
runner, naive, or LL together; this does not exercise the DeepEP LL kernels.
"""

import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_OVERRIDES = ("naive", None, "deepep_low_latency")
_COORDINATOR_APIS = ("legacy", "v2")


def _result_key(override, coordinator_api):
    return f"{'default' if override is None else override}__{coordinator_api}"


def _coordinate_and_dispatch_override(rank, rendezvous, results_dir, override):
    # None means unset — match env default at import time with zero mutation.
    if override is None:
        os.environ.pop("VLLM_ILU_DECODE_EP_BACKEND", None)
    else:
        os.environ["VLLM_ILU_DECODE_EP_BACKEND"] = override
    torch.set_num_threads(1)

    import vllm.forward_context as fc
    import vllm.v1.worker.dp_utils as coordinator
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu import dp_utils as v2_coordinator

    from vllm_iluvatar.ilu_patch.general_patches.distributed import (
        patch_dp_utils,
        patch_gpu_dp_utils,
    )
    from vllm_iluvatar.v1.worker.gpu import dp_utils as gpu_dp_utils
    from vllm_iluvatar.v1.worker.gpu import merged_dp_sync

    original = gpu_dp_utils._ORIGINAL_DISPATCH or v2_coordinator.dispatch_cg_and_sync_dp
    patch_dp_utils.register()
    patch_gpu_dp_utils.register()
    patch_gpu_dp_utils.register()
    assert gpu_dp_utils._ORIGINAL_DISPATCH is original
    assert (
        v2_coordinator.dispatch_cg_and_sync_dp is gpu_dp_utils.dispatch_cg_and_sync_dp
    )

    from vllm_iluvatar.model_executor.layers.fused_moe import ilu_fused_moe_ep as ep
    from vllm_iluvatar.models.glm_moe_dsa.model import IluGlmMoeDsaMoE
    from vllm_iluvatar.v1.worker import dp_utils

    assert override == ep._DECODE_EP_BACKEND
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=25),
    )
    out_dir = Path(results_dir)
    try:
        # Supply group handles, while leaving the production all-reduce and
        # coordinator/metadata wiring intact.
        dp_utils.get_dp_group = lambda: SimpleNamespace(
            device="cpu", device_group=dist.group.WORLD, cpu_group=dist.group.WORLD
        )
        v2_coordinator.get_dp_group = lambda: SimpleNamespace(
            cpu_group=dist.group.WORLD
        )
        gpu_dp_utils.get_dp_group = v2_coordinator.get_dp_group
        merged_dp_sync.get_dp_group = v2_coordinator.get_dp_group
        parallel = SimpleNamespace(
            data_parallel_size=2,
            data_parallel_rank=rank,
            all2all_backend="allgather_reducescatter",
            disable_nccl_for_dp_synchronization=True,
            num_ubatches=1,
            is_moe_model=True,
            use_sequence_parallel_moe=False,
        )
        config = SimpleNamespace(
            parallel_config=parallel,
            compilation_config=SimpleNamespace(
                fast_moe_cold_start=False,
                static_forward_context={},
            ),
        )
        moe = IluGlmMoeDsaMoE.__new__(IluGlmMoeDsaMoE)
        moe.experts = MagicMock()
        moe.experts.is_internal_router = True
        moe.gate = MagicMock()

        # Repeated transitions expose stale cached phase bits. Reverse the
        # mixed ranks and include an empty shard to avoid a rank-0-only check.
        steps = [
            ((True, True), (3, 5)),
            ((True, False), (3, 5)),
            ((True, True), (3, 5)),
            ((False, True), (3, 5)),
            ((False, False), (3, 5)),
            ((True, False), (0, 5)),
            ((True, True), (3, 5)),
        ]
        for coordinator_api in _COORDINATOR_APIS:
            dp_utils.set_last_all_ranks_decode_only(False)
            err = None
            try:
                for phases, rows in steps:
                    decode = all(phases)
                    if coordinator_api == "legacy":
                        should_ubatch, sizes, graph_mode = (
                            coordinator.coordinate_batch_across_dp(
                                num_tokens_unpadded=rows[rank],
                                num_tokens_padded=8,
                                num_tokens_pre_cudagraph_padding=rows[rank],
                                allow_microbatching=False,
                                parallel_config=parallel,
                                uniform_decode=phases[rank],
                                cudagraph_mode=2,
                            )
                        )
                        assert not should_ubatch
                        assert graph_mode == (2 if decode else 0)
                        assert sizes.tolist() == ([8, 8] if decode else list(rows))
                    else:
                        batch_desc, synced = v2_coordinator.dispatch_cg_and_sync_dp(
                            cudagraph_manager=None,
                            num_reqs=int(rows[rank] > 0),
                            num_tokens=rows[rank],
                            uniform_token_count=1 if phases[rank] else None,
                            dp_size=2,
                            dp_rank=rank,
                            need_eager=True,
                            uniform_decode=phases[rank],
                        )
                        assert synced is not None
                        sizes = synced.num_tokens_across_dp
                        graph_mode = batch_desc.cg_mode.value
                        assert graph_mode == CUDAGraphMode.NONE.value
                        assert sizes.tolist() == list(rows)
                    assert dp_utils.get_last_all_ranks_decode_only() is decode
                    # None is the env unset sentinel; map it to the experts path (0).
                    selected = override if decode and override else None
                    expected = {None: 0, "naive": 1, "deepep_low_latency": 2}[selected]
                    calls = []

                    def endpoint(path, x, expected=expected, calls=calls):
                        choices = [torch.empty(1, dtype=torch.int32) for _ in range(2)]
                        dist.all_gather(
                            choices, torch.tensor([path], dtype=torch.int32)
                        )
                        assert [choice.item() for choice in choices] == [
                            expected,
                            expected,
                        ]
                        calls.append(path)
                        return x + path

                    moe.experts.side_effect = (
                        lambda *, hidden_states, router_logits: endpoint(
                            0, hidden_states
                        )
                    )
                    moe.forward_dp_ep_naive = lambda x, *a, **kw: endpoint(1, x)
                    moe.forward_dp_ep_deep_ep = lambda x, *a, **kw: endpoint(2, x)
                    x = torch.zeros(int(sizes[rank]), 4, dtype=torch.bfloat16)
                    # Neither all_ranks_decode_only nor get_forward_context is mocked.
                    # Both DPMetadata.make and set_forward_context use the production
                    # patch to propagate the last coordinated bit into this invocation.
                    with fc.set_forward_context(
                        None,
                        config,
                        num_tokens=x.shape[0],
                        num_tokens_across_dp=sizes,
                        cudagraph_runtime_mode=CUDAGraphMode(graph_mode),
                    ):
                        metadata = fc.get_forward_context().dp_metadata
                        assert metadata.all_ranks_decode_only is decode
                        torch.testing.assert_close(
                            metadata.num_tokens_across_dp_cpu, sizes
                        )
                        output = moe.forward(x)
                    assert calls == [expected]
                    torch.testing.assert_close(output, x + expected)
            except BaseException:
                err = traceback.format_exc()
            key = _result_key(override, coordinator_api)
            (out_dir / f"{key}__rank{rank}.json").write_text(
                json.dumps({"error": err}), encoding="utf-8"
            )
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _run_override_pair(tmp_path: Path, results_dir: Path, override) -> None:
    tag = "default" if override is None else override
    context = mp.spawn(
        _coordinate_and_dispatch_override,
        args=((tmp_path / f"rendezvous_{tag}").as_uri(), str(results_dir), override),
        nprocs=2,
        join=False,
    )
    try:
        deadline = time.monotonic() + 90
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                raise AssertionError(
                    f"DP coordination workers for {tag} exceeded 90 seconds"
                )
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


@pytest.fixture(scope="module")
def _dp_coord_results(tmp_path_factory):
    if not dist.is_gloo_available():
        pytest.skip("Gloo required")
    tmp_path = tmp_path_factory.mktemp("dp_coord")
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    with ThreadPoolExecutor(max_workers=len(_OVERRIDES)) as pool:
        futures = [
            pool.submit(_run_override_pair, tmp_path, results_dir, override)
            for override in _OVERRIDES
        ]
        for fut in futures:
            fut.result()
    parsed = {}
    for override in _OVERRIDES:
        for coordinator_api in _COORDINATOR_APIS:
            key = _result_key(override, coordinator_api)
            parsed[key] = [
                json.loads((results_dir / f"{key}__rank{r}.json").read_text())["error"]
                for r in (0, 1)
            ]
    return parsed


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo required")
@pytest.mark.parametrize("override", [None, "naive", "deepep_low_latency"])
@pytest.mark.parametrize("coordinator_api", ["legacy", "v2"])
def test_real_dp_coordination_and_glm_dispatch(
    _dp_coord_results, override, coordinator_api
):
    key = _result_key(override, coordinator_api)
    for rank, err in enumerate(_dp_coord_results[key]):
        assert err is None, f"rank {rank} failed for {key}:\n{err}"
