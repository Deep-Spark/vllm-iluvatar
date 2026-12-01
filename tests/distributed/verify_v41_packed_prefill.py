# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun on 16 BI-V150 devices to verify the serving dispatch."""

import argparse
import os
from contextlib import contextmanager
from datetime import timedelta

import ixformer.distributed as ixfd
import ixformer.inference.functions as ops
import torch
import torch.distributed as dist

from vllm_iluvatar.model_executor.layers.fused_moe.ilu_int8_packed_prefill_dispatch import (
    _packed_gate_logits,
    aligned_packet_gather,
    pack_routed_rows,
    unpack_routed_metadata,
)


@contextmanager
def audit_transport(group_size: int):
    gather, broadcast = ixfd.all_gather_into_tensor, ixfd.broadcast
    stats = {"all_gather": 0, "broadcast": 0}

    def check_gather(out, local, **kwargs):
        assert local.numel() > 0 and local.numel() % 512 == 0
        assert out.numel() == group_size * local.numel()
        assert local.data_ptr() % 512 == out.data_ptr() % 512 == 0
        stats["all_gather"] += 1
        return gather(out, local, **kwargs)

    def check_broadcast(buf, root, **kwargs):
        assert buf.numel() > 0 and buf.numel() % 512 == 0
        assert buf.data_ptr() % 512 == 0
        stats["broadcast"] += 1
        return broadcast(buf, root, **kwargs)

    ixfd.all_gather_into_tensor = check_gather
    ixfd.broadcast = check_broadcast
    try:
        yield stats
    finally:
        ixfd.all_gather_into_tensor = gather
        ixfd.broadcast = broadcast


def pattern(rows: int, row_bytes: int, rank: int) -> torch.Tensor:
    grid = torch.arange(rows * row_bytes, dtype=torch.int32, device="cuda")
    return (
        ((grid % 251) ^ ((grid // 251) % 239) ^ rank)
        .to(torch.uint8)
        .view(rows, row_bytes)
    )


def verify_transport(rank, group_global_ranks, ixfd_group, ep, rounds, stats):
    cases = [
        ((2584,) * 4, 5172, "all_gather"),
        ((2584,) * 4, 5184, "all_gather"),
        ((4088,) * 4, 5184, "all_gather"),
        ((4088, 4088, 4088, 4080), 5184, "all_gather"),
        ((4088, 4088, 4088, 17), 5184, "all_gather"),
        ((0, 4088, 4088, 4088), 5184, "all_gather"),
        ((1152, 2304, 2304, 3456), 5184, "broadcast"),
        ((0, 19, 2583, 4095), 5184, "broadcast"),
        ((1, 2, 3, 4), 17, "all_gather"),
        ((0, 0, 513, 0), 1, "broadcast"),
        ((0, 0, 0, 0), 5184, "none"),
    ]
    rank_in_group = group_global_ranks.index(rank)
    for rows_per_rank, row_bytes, expected_mode in cases:
        inputs = [
            pattern(count, row_bytes, peer)
            for count, peer in zip(rows_per_rank, group_global_ranks, strict=True)
        ]
        local = torch.empty_like(inputs[rank_in_group])
        reference = torch.cat(inputs)
        expect = torch.empty_like(reference)
        # Match the EP16 collective that exposed the packed-tail corruption.
        ar = torch.zeros(
            (max(1, sum(rows_per_rank)), 5120), device="cuda", dtype=torch.bfloat16
        )
        before_gather = stats["all_gather"]
        before_broadcast = stats["broadcast"]
        for i in range(rounds):
            torch.add(inputs[rank_in_group], i % 256, out=local)
            torch.add(reference, i % 256, out=expect)
            torch.cuda.synchronize()
            dist.barrier()
            out = aligned_packet_gather(
                local, rows_per_rank, group_global_ranks, rank_in_group, ixfd_group
            )
            ixfd.all_reduce(ar, group=ep, async_op=True)
            assert torch.equal(out, expect), (rank, rows_per_rank, row_bytes, i)
        gather_calls = stats["all_gather"] - before_gather
        broadcast_calls = stats["broadcast"] - before_broadcast
        if expected_mode == "all_gather":
            assert gather_calls == rounds and broadcast_calls == 0, (
                rows_per_rank,
                row_bytes,
                gather_calls,
                broadcast_calls,
            )
        elif expected_mode == "broadcast":
            nonempty = sum(1 for count in rows_per_rank if count > 0)
            assert gather_calls == 0 and broadcast_calls == rounds * nonempty, (
                rows_per_rank,
                row_bytes,
                gather_calls,
                broadcast_calls,
            )
        else:
            assert gather_calls == 0 and broadcast_calls == 0, (
                rows_per_rank,
                row_bytes,
                gather_calls,
                broadcast_calls,
            )
        if rank == 0:
            print(
                f"transport rows={rows_per_rank} row_bytes={row_bytes} "
                f"mode={expected_mode}: {rounds} rounds pass",
                flush=True,
            )


def verify_expansion(rank, group_global_ranks, ixfd_group, ep, stats):
    rank_in_group = group_global_ranks.index(rank)
    for rows_per_rank, hidden, top_k, expected_mode in (
        ((257, 257, 257, 257), 5120, 6, "all_gather"),
        ((257, 258, 259, 261), 5120, 6, "all_gather"),
        ((17, 0, 31, 4), 5120, 6, "broadcast"),
        ((1, 5, 9, 11), 256, 3, "broadcast"),
    ):
        count = sum(rows_per_rank)
        gen = torch.Generator(device="cuda").manual_seed(100)
        x = torch.randn(
            (count, hidden), dtype=torch.bfloat16, device="cuda", generator=gen
        )
        x[::11].zero_()
        ids = (torch.arange(count * top_k, device="cuda", dtype=torch.int32) % 64).view(
            count, top_k
        )
        weights = torch.rand((count, top_k), device="cuda", generator=gen)
        x_local, weights_local, ids_local = (
            tensor.split(rows_per_rank)[rank_in_group] for tensor in (x, weights, ids)
        )
        packed_local = pack_routed_rows(x_local, weights_local, ids_local)
        before_gather = stats["all_gather"]
        before_broadcast = stats["broadcast"]
        all_rows = aligned_packet_gather(
            packed_local, rows_per_rank, group_global_ranks, rank_in_group, ixfd_group
        )
        gather_calls = stats["all_gather"] - before_gather
        broadcast_calls = stats["broadcast"] - before_broadcast
        if expected_mode == "all_gather":
            assert gather_calls == 1 and broadcast_calls == 0, (
                rows_per_rank,
                gather_calls,
                broadcast_calls,
            )
        else:
            nonempty = sum(1 for row_count in rows_per_rank if row_count > 0)
            assert gather_calls == 0 and broadcast_calls == nonempty, (
                rows_per_rank,
                gather_calls,
                broadcast_calls,
            )
        check_ar = torch.zeros((count, hidden), device="cuda", dtype=torch.bfloat16)
        ixfd.all_reduce(check_ar, group=ep, async_op=True)
        recovered_weights, recovered_ids = unpack_routed_metadata(
            all_rows, hidden, top_k
        )
        assert torch.equal(recovered_weights, weights)
        assert torch.equal(recovered_ids, ids)
        start = (rank % 4) * 16
        inverse, order, _, _, n = ops.moe_compute_token_index_ep(
            ids, num_experts=64, start_expert_id=start, end_expert_id=start + 16
        )[:5]
        q, scale = ops.moe_expand_input_dynamic_scaled_int8(
            x, dst_to_src=order, dst_tokens=n, topk=top_k, src_to_dst=inverse
        )
        packed_q = torch.empty_like(q)
        packed_scale = torch.empty_like(scale)
        ops.moe_expand_input_ep(
            all_rows,
            inverse,
            n,
            top_k,
            output=packed_q,
            output_scale=packed_scale,
            packed_scale_offset=packed_local.layout.scale_offset,
        )
        assert torch.equal(packed_scale, scale), (rank, rows_per_rank, hidden, "scale")
        assert torch.equal(packed_q, q), (
            rank,
            rows_per_rank,
            hidden,
            "quantized activations",
        )
        if rank == 0:
            print(
                f"pack, metadata and expert expansion rows={rows_per_rank} H={hidden} "
                f"K={top_k} mode={expected_mode}: bitwise match",
                flush=True,
            )


def verify_gate(rank, group_global_ranks):
    rank_in_group = group_global_ranks.index(rank)
    gen = torch.Generator(device="cuda").manual_seed(103)
    weight = torch.randn(
        (384, 5120), device="cuda", dtype=torch.bfloat16, generator=gen
    )

    def gate(x):
        return ops.router_gate_gemm(x, weight), None

    for rows_per_rank in (
        (8, 0, 11, 1),
        (278, 240, 250, 288),
        (512, 512, 512, 512),
        (513, 513, 513, 513),
        (514, 820, 520, 913),
        (4088, 4088, 4088, 17),
        (4088, 4088, 4088, 6),
    ):
        x = torch.randn(
            (sum(rows_per_rank), 5120),
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        local = x.split(rows_per_rank)[rank_in_group]
        if local.shape[0]:
            baseline = gate(x)[0].split(rows_per_rank)[rank_in_group]
            packed = _packed_gate_logits(gate, local, rows_per_rank, rank_in_group)
            assert torch.equal(packed, baseline), (rank, rows_per_rank, "router logits")
        if rank == 0:
            print(f"gate rows={rows_per_rank}: bitwise match", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(minutes=5))
    assert dist.get_world_size() == 16 and rank == dist.get_rank()
    ep = ixfd.init_comm_with_store()
    group_global_ranks = None
    ixfd_group = None
    for members in [list(range(tp, 16, 4)) for tp in range(4)]:
        store = dist.new_group(members, backend="gloo")
        if rank in members:
            group_global_ranks = members
            ixfd_group = ixfd.init_comm_with_store(store)
    assert group_global_ranks is not None and ixfd_group is not None
    dist.barrier()
    with audit_transport(len(group_global_ranks)) as stats:
        verify_transport(rank, group_global_ranks, ixfd_group, ep, args.rounds, stats)
        verify_expansion(rank, group_global_ranks, ixfd_group, ep, stats)
    verify_gate(rank, group_global_ranks)
    dist.barrier()
    ixfd.destroy_process_group(ixfd_group)
    ixfd.destroy_process_group(ep)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
