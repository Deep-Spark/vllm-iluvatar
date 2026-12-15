# SPDX-License-Identifier: Apache-2.0
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch.distributed as dist
import torch.multiprocessing as mp


def _run_failure_cases(rank, store):
    from vllm import distributed
    from vllm.distributed import parallel_state

    from vllm_iluvatar.distributed import dsv41_p2p

    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=25),
    )
    try:
        group = SimpleNamespace(
            ranks=[0, 1], rank_in_group=rank, world_size=2, cpu_group=dist.group.WORLD
        )
        for failure in ("allocate", "import", "table"):
            ops = Mock()
            ops.sparse_p2p_alloc_cumem_slab.return_value = (100, 64, 11, 42)
            ops.sparse_p2p_import_cumem_slab.return_value = (200, 12)
            ops.sparse_p2p_peer_table_bytes.return_value = 8
            if rank == 1:
                failing_op = {
                    "allocate": ops.sparse_p2p_alloc_cumem_slab,
                    "import": ops.sparse_p2p_import_cumem_slab,
                    "table": ops.sparse_p2p_init_peer_table,
                }[failure]
                failing_op.side_effect = RuntimeError("injected failure")

            with (
                patch.object(distributed, "get_ep_group", return_value=group),
                patch.object(distributed, "get_tp_group", return_value=group),
                patch.object(
                    parallel_state, "in_the_same_node_as", return_value=[True, True]
                ),
                patch.dict(dsv41_p2p._P2P_CTX_CACHE, clear=True),
                patch.dict("os.environ", ILU_DSV41_P2P_SPARSE_COMBINE="1"),
                patch.object(dsv41_p2p, "torch") as mock_torch,
                patch.dict(
                    "sys.modules",
                    {"dsv41_kernels.ivcore30": SimpleNamespace(ep_comm=ops)},
                ),
            ):
                mock_torch.cuda.is_current_stream_capturing.return_value = False
                for _ in range(2):
                    assert dsv41_p2p.get_dsv41_p2p_table(allow_init=True) is None
                ops.sparse_p2p_alloc_cumem_slab.assert_called_once()
            released = [
                call.args for call in ops.sparse_p2p_release_cumem_slab.call_args_list
            ]
            expected = []
            if failure == "table" or (failure == "import" and rank == 0):
                expected.append((200, 64, 12, -1))
            if failure != "allocate" or rank == 0:
                expected.append((100, 64, 11, 42))
            assert released == expected
    finally:
        dist.destroy_process_group()


def test_single_rank_init_failure_falls_back_on_all_ranks(tmp_path):
    mp.spawn(_run_failure_cases, args=((tmp_path / "store").as_uri(),), nprocs=2)
