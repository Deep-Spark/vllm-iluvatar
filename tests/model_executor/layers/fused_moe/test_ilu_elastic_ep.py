# SPDX-License-Identifier: Apache-2.0
"""Tests for ilu_elastic_ep helper functions and patch installers.

Most tests are CPU-only (pure Python / mock logic). The
``ilu_eplb_map_and_record`` numerical test uses CPU tensors (the function
is pure-torch and works on any device).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import torch

from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_elastic_ep import (
    ilu_eplb_map_and_record,
    ilu_is_monolithic,
    ilu_kernel_handles_own_dispatch,
    install_ilu_elastic_ep_patches,
)

# ---------------------------------------------------------------------------
# ilu_kernel_handles_own_dispatch
# ---------------------------------------------------------------------------


class TestKernelHandlesOwnDispatch:
    def test_non_modular_method_returns_false(self):
        """A quant_method that is NOT FusedMoEModularMethod -> False."""
        quant = MagicMock(spec=[])
        result = ilu_kernel_handles_own_dispatch(quant)
        assert result is False

    def test_modular_monolithic_returns_false(self):
        """A FusedMoEModularMethod wrapping a monolithic W16A16 -> False."""
        from vllm.model_executor.layers.fused_moe.fused_moe_modular_method import (
            FusedMoEModularMethod,
        )

        quant = MagicMock(spec=FusedMoEModularMethod)
        quant.__class__ = FusedMoEModularMethod
        # Make ilu_is_monolithic return True
        with patch(
            "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_elastic_ep"
            ".ilu_is_monolithic",
            return_value=True,
        ):
            result = ilu_kernel_handles_own_dispatch(quant)
        assert result is False

    def test_modular_non_monolithic_returns_true(self):
        """A non-monolithic FusedMoEModularMethod -> True (kernel handles dispatch)."""
        from vllm.model_executor.layers.fused_moe.fused_moe_modular_method import (
            FusedMoEModularMethod,
        )

        quant = MagicMock(spec=FusedMoEModularMethod)
        quant.__class__ = FusedMoEModularMethod
        with patch(
            "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_elastic_ep"
            ".ilu_is_monolithic",
            return_value=False,
        ):
            result = ilu_kernel_handles_own_dispatch(quant)
        assert result is True


# ---------------------------------------------------------------------------
# ilu_is_monolithic
# ---------------------------------------------------------------------------


class TestIluIsMonolithic:
    def test_detects_wrapped_unquantized_method(self):
        """FusedMoEModularMethod stores the original method on old_quant_method."""
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )

        class IluUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
            pass

        quant = MagicMock()
        quant._ilu_is_monolithic = None
        quant.old_quant_method = IluUnquantizedFusedMoEMethod.__new__(
            IluUnquantizedFusedMoEMethod
        )

        result = ilu_is_monolithic(quant)

        assert result is True
        assert quant._ilu_is_monolithic is True

    def test_caches_result(self):
        """ilu_is_monolithic must cache its result on the modular_method."""
        quant = MagicMock()
        quant._ilu_is_monolithic = None
        quant.moe_kernel.fused_experts = MagicMock()

        with patch(
            "vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_elastic_ep"
            ".IluMOEW16A16",
            create=True,
        ):
            result = ilu_is_monolithic(quant)

        assert result is False
        assert quant._ilu_is_monolithic is False

    def test_returns_cached(self):
        """When _ilu_is_monolithic is already set, skip recomputation."""
        quant = MagicMock()
        quant._ilu_is_monolithic = True
        assert ilu_is_monolithic(quant) is True


# ---------------------------------------------------------------------------
# install_ilu_elastic_ep_patches (idempotency)
# ---------------------------------------------------------------------------


class TestInstallPatches:
    def test_idempotent(self):
        """Calling install_ilu_elastic_ep_patches multiple times must not raise."""
        import vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_elastic_ep as ep_mod

        # Save and restore the global flag
        saved = ep_mod._PATCHES_INSTALLED
        try:
            ep_mod._PATCHES_INSTALLED = False

            with (
                patch.object(ep_mod, "_install_rebalance_patches"),
                patch.object(ep_mod, "_install_eplb_map_patches"),
                patch.object(ep_mod, "_install_modular_method_patches"),
            ):
                install_ilu_elastic_ep_patches()
                install_ilu_elastic_ep_patches()
                install_ilu_elastic_ep_patches()

            assert ep_mod._PATCHES_INSTALLED is True
        finally:
            ep_mod._PATCHES_INSTALLED = saved


# ---------------------------------------------------------------------------
# ilu_eplb_map_and_record (numerical correctness, CPU tensors)
# ---------------------------------------------------------------------------


class TestEplbMapAndRecord:
    def test_empty_topk(self):
        """Empty topk_ids should return immediately."""
        topk_ids = torch.empty((0, 2), dtype=torch.int32)
        expert_load = torch.zeros(8, dtype=torch.float32)
        logical_map = torch.zeros((4, 2), dtype=torch.int32)
        replica_count = torch.ones(4, dtype=torch.int32)
        record_enabled = torch.tensor([1], dtype=torch.int32)

        result = ilu_eplb_map_and_record(
            topk_ids, expert_load, logical_map, replica_count, record_enabled
        )
        assert result.shape == topk_ids.shape
        assert result.numel() == 0

    def test_identity_mapping(self):
        """With a 1:1 logical-to-physical map, output ids should match input."""
        num_experts = 4
        topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        expert_load = torch.zeros(num_experts, dtype=torch.float32)
        logical_map = torch.arange(num_experts, dtype=torch.int32).unsqueeze(1)
        replica_count = torch.ones(num_experts, dtype=torch.int32)
        record_enabled = torch.tensor([1], dtype=torch.int32)

        result = ilu_eplb_map_and_record(
            topk_ids, expert_load, logical_map, replica_count, record_enabled
        )
        torch.testing.assert_close(result, topk_ids)

    def test_negative_ids_preserved(self):
        """Negative expert ids (padding) must map to -1 in the output."""
        num_experts = 4
        topk_ids = torch.tensor([[0, -1]], dtype=torch.int32)
        expert_load = torch.zeros(num_experts, dtype=torch.float32)
        logical_map = torch.arange(num_experts, dtype=torch.int32).unsqueeze(1)
        replica_count = torch.ones(num_experts, dtype=torch.int32)
        record_enabled = torch.tensor([1], dtype=torch.int32)

        result = ilu_eplb_map_and_record(
            topk_ids, expert_load, logical_map, replica_count, record_enabled
        )
        assert result[0, 0].item() == 0
        assert result[0, 1].item() == -1

    def test_expert_load_recording(self):
        """With record_enabled=1, expert_load should be incremented for
        valid physical ids."""
        num_experts = 4
        topk_ids = torch.tensor([[0, 1], [0, 2]], dtype=torch.int32)
        expert_load = torch.zeros(num_experts, dtype=torch.float32)
        logical_map = torch.arange(num_experts, dtype=torch.int32).unsqueeze(1)
        replica_count = torch.ones(num_experts, dtype=torch.int32)
        record_enabled = torch.tensor([1], dtype=torch.int32)

        ilu_eplb_map_and_record(
            topk_ids, expert_load, logical_map, replica_count, record_enabled
        )
        # Expert 0 selected twice, expert 1 once, expert 2 once
        assert expert_load[0].item() == 2.0
        assert expert_load[1].item() == 1.0
        assert expert_load[2].item() == 1.0
        assert expert_load[3].item() == 0.0

    def test_record_disabled(self):
        """With record_enabled=0, expert_load should NOT be modified."""
        num_experts = 4
        topk_ids = torch.tensor([[0, 1]], dtype=torch.int32)
        expert_load = torch.zeros(num_experts, dtype=torch.float32)
        logical_map = torch.arange(num_experts, dtype=torch.int32).unsqueeze(1)
        replica_count = torch.ones(num_experts, dtype=torch.int32)
        record_enabled = torch.tensor([0], dtype=torch.int32)

        ilu_eplb_map_and_record(
            topk_ids, expert_load, logical_map, replica_count, record_enabled
        )
        torch.testing.assert_close(
            expert_load, torch.zeros(num_experts, dtype=torch.float32)
        )

    def test_replica_mapping(self):
        """With 2 replicas per expert, physical ids should depend on
        the Knuth hash of the token index."""
        num_experts = 2
        topk_ids = torch.tensor([[0], [0], [1]], dtype=torch.int32)
        expert_load = torch.zeros(4, dtype=torch.float32)
        # Expert 0 -> physical {0, 1}, Expert 1 -> physical {2, 3}
        logical_map = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        replica_count = torch.full((num_experts,), 2, dtype=torch.int32)
        record_enabled = torch.tensor([1], dtype=torch.int32)

        result = ilu_eplb_map_and_record(
            topk_ids, expert_load, logical_map, replica_count, record_enabled
        )
        # All outputs must be valid physical ids
        assert (result >= 0).all()
        assert (result < 4).all()
        # Token 0 selects expert 0 -> physical 0 or 1
        assert result[0, 0].item() in (0, 1)
        # Token 2 selects expert 1 -> physical 2 or 3
        assert result[2, 0].item() in (2, 3)


# ---------------------------------------------------------------------------
# DP-sliced load recording, chunked uint8 all_gather reshuffle, W4A8 supports_eplb
# ---------------------------------------------------------------------------


class TestEplbDpSliceAndChunkedAllgather:
    def test_dp_sliced_load_recording_counts_only_local_rank_tokens(self, monkeypatch):
        from types import SimpleNamespace

        import vllm.distributed as vllm_dist
        import vllm.forward_context as fwd_ctx_mod

        # 5 gathered tokens across 2 DP ranks: rank 0 owns [0..2), rank 1 owns [2..5).
        dp_md = SimpleNamespace(
            local_sizes=[2, 3],
            get_chunk_sizes_across_dp_rank=lambda: [2, 3],
        )
        monkeypatch.setattr(fwd_ctx_mod, "is_forward_context_available", lambda: True)
        monkeypatch.setattr(
            fwd_ctx_mod,
            "get_forward_context",
            lambda: SimpleNamespace(dp_metadata=dp_md),
        )
        monkeypatch.setattr(
            vllm_dist,
            "get_dp_group",
            lambda: SimpleNamespace(rank_in_group=1),
        )

        topk_ids = torch.tensor([[0], [0], [1], [2], [2]], dtype=torch.int32)
        expert_load = torch.zeros(4, dtype=torch.float32)
        logical_map = torch.arange(4, dtype=torch.int32).unsqueeze(1)
        replica_count = torch.ones(4, dtype=torch.int32)
        record_enabled = torch.tensor([1], dtype=torch.int32)

        out = ilu_eplb_map_and_record(
            topk_ids, expert_load, logical_map, replica_count, record_enabled
        )
        torch.testing.assert_close(out, topk_ids)
        # Only tokens [2..5) belong to DP rank 1 -> experts {1: 1, 2: 2}, expert 0 = 0.
        torch.testing.assert_close(
            expert_load, torch.tensor([0.0, 1.0, 2.0, 0.0], dtype=torch.float32)
        )

    def test_chunked_uint8_allgather_reshuffle_and_profile(self, monkeypatch):
        import numpy as np

        from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
            ilu_elastic_ep as ep_mod,
        )

        # 2 ranks, 3 local physical experts per rank -> 6 global physical slots.
        # Layer 0 changes mapping (with a redundant copy); Layer 1 is unchanged (skipped).
        ep_size = 2
        local_e = 3
        old_map = np.array(
            [
                [0, 1, 2, 3, 4, 0],
                [0, 1, 2, 3, 4, 5],
            ],
            dtype=np.int64,
        )
        new_map = np.array(
            [
                [4, 0, 3, 2, 1, 4],
                [0, 1, 2, 3, 4, 5],
            ],
            dtype=np.int64,
        )

        # Non-constant per-element payloads so any within-tensor offset bug fails.
        def _w_pat(eid: int) -> torch.Tensor:
            return (int(eid) * 20 + torch.arange(32, dtype=torch.int8)).reshape(4, 8)

        def _s_pat(eid: int) -> torch.Tensor:
            return float(eid) * 10.0 + torch.tensor(
                [0.25, 0.5, 0.75, 1.0], dtype=torch.float32
            )

        rank_w = [
            [
                torch.stack([_w_pat(int(e)) for e in old_map[0, :3]]),
                torch.stack([_s_pat(int(e)) for e in old_map[0, :3]]),
            ],
            [
                torch.stack([_w_pat(int(e)) for e in old_map[0, 3:]]),
                torch.stack([_s_pat(int(e)) for e in old_map[0, 3:]]),
            ],
        ]
        unchanged_w = [
            torch.zeros((local_e, 4, 8), dtype=torch.int8),
            torch.zeros((local_e, 4), dtype=torch.float32),
        ]

        # Force chunk_e == 1 by capping transient gather bytes to 2 * 32 = 64 bytes.
        monkeypatch.setattr(ep_mod, "_ILU_EPLB_MAX_GATHER_BYTES", 64)

        calls: list[tuple[int, int, int]] = []
        active_w_idx = 0

        def fake_all_gather(output_tensor, input_tensor, group=None):
            calls.append(tuple(output_tensor.shape))
            cur = input_tensor.shape[0]
            # Locate which slice [c0:c1] of rank 0 matches input_tensor.
            src0 = rank_w[0][active_w_idx]
            src1 = rank_w[1][active_w_idx]
            nbytes = input_tensor.shape[1]
            s0_u8 = src0.contiguous().view(torch.uint8).reshape(local_e, nbytes)
            s1_u8 = src1.contiguous().view(torch.uint8).reshape(local_e, nbytes)
            for c0 in range(0, local_e - cur + 1):
                if torch.equal(s0_u8[c0 : c0 + cur], input_tensor):
                    output_tensor[0].copy_(s0_u8[c0 : c0 + cur])
                    output_tensor[1].copy_(s1_u8[c0 : c0 + cur])
                    return
            raise AssertionError("Unexpected chunk input")

        monkeypatch.setattr(ep_mod, "all_gather_into_tensor", fake_all_gather)

        # Profile mode: single chunked gather on largest tensor only, leaves weights intact.
        w0_before = [t.clone() for t in rank_w[0]]
        ep_mod.ilu_rearrange_expert_weights_allgather(
            num_moe_layers=2,
            num_local_physical_experts=local_e,
            ep_rank=0,
            ep_size=ep_size,
            expert_weights=[rank_w[0], unchanged_w],
            old_global_expert_indices_cpu=old_map,
            new_global_expert_indices_cpu=new_map,
            ep_group=MagicMock(),
            is_profile=True,
        )
        assert len(calls) == 1
        assert calls[0] == (ep_size, 1, 32)
        for a, b in zip(rank_w[0], w0_before):
            assert torch.equal(a, b)

        # Real reshuffle on rank 0 with pre-allocated expert_buffer; layer 1 must be skipped.
        calls.clear()
        orig_copy = [t.clone() for t in rank_w[0]]
        # Keep immutable snapshots for fake_all_gather lookup as rank_w[0] mutates in-place.
        snap_rank0 = [t.clone() for t in rank_w[0]]
        snap_rank1 = [t.clone() for t in rank_w[1]]

        def fake_all_gather_real(output_tensor, input_tensor, group=None):
            calls.append(tuple(output_tensor.shape))
            cur, nbytes = input_tensor.shape
            w_idx = 0 if nbytes == 32 else 1
            s0_u8 = (
                snap_rank0[w_idx]
                .contiguous()
                .view(torch.uint8)
                .reshape(local_e, nbytes)
            )
            s1_u8 = (
                snap_rank1[w_idx]
                .contiguous()
                .view(torch.uint8)
                .reshape(local_e, nbytes)
            )
            for c0 in range(0, local_e - cur + 1):
                if torch.equal(s0_u8[c0 : c0 + cur], input_tensor):
                    output_tensor[0].copy_(s0_u8[c0 : c0 + cur])
                    output_tensor[1].copy_(s1_u8[c0 : c0 + cur])
                    return
            raise AssertionError("Unexpected chunk input")

        monkeypatch.setattr(ep_mod, "all_gather_into_tensor", fake_all_gather_real)
        expert_buffer = [torch.empty_like(t) for t in orig_copy]

        ep_mod.ilu_rearrange_expert_weights_allgather(
            num_moe_layers=2,
            num_local_physical_experts=local_e,
            ep_rank=0,
            ep_size=ep_size,
            expert_weights=[rank_w[0], unchanged_w],
            old_global_expert_indices_cpu=old_map,
            new_global_expert_indices_cpu=new_map,
            ep_group=MagicMock(),
            expert_buffer=expert_buffer,
        )
        # w_idx=0: 3 chunks of 1 expert (32B); w_idx=1: 2 chunks (16B * 2 = 32B -> chunk_e=2)
        # Layer 1 unchanged -> skipped (no extra calls).
        assert calls == [(2, 1, 32), (2, 1, 32), (2, 1, 32), (2, 2, 16), (2, 1, 16)]
        expected_ids = [4, 0, 3]
        for j, eid in enumerate(expected_ids):
            assert torch.equal(rank_w[0][0][j], _w_pat(eid))
            assert torch.equal(rank_w[0][1][j], _s_pat(eid))

    def test_glm_loop_load_decoder_weights_redundant_experts_and_packed_gate_up(
        self, monkeypatch
    ):
        import torch.nn as nn

        from vllm_iluvatar.models.glm_loop import model as glm_model

        class _DummyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.w13 = nn.Parameter(torch.zeros((3, 4, 2)))
                self.w2 = nn.Parameter(torch.zeros((3, 2, 2)))
                self.calls: list[tuple[str, int, str]] = []
                self.payloads: dict[tuple[str, int, str], torch.Tensor] = {}

                def _loader(
                    param, tensor, name, *, shard_id, expert_id, return_success
                ):
                    self.calls.append((name, expert_id, shard_id))
                    self.payloads[(name, expert_id, shard_id)] = tensor.clone()
                    return True

                self.w13.weight_loader = _loader
                self.w2.weight_loader = _loader
                self.w13.shard_dim = 0

            def named_parameters(self, *args, **kwargs):
                yield "layers.0.mlp.experts.w13_weight", self.w13
                yield "layers.0.mlp.experts.w2_weight", self.w2

        def fake_mapping(
            module,
            gate_proj,
            down_proj,
            up_proj,
            num_experts,
            *,
            num_redundant_experts=0,
        ):
            assert num_experts == 2 and num_redundant_experts == 1
            # Logical expert 0 maps to physical slots 0 and 2 (redundant); expert 1 -> slot 1.
            return [
                ("experts.w13_", "experts.0.gate_proj.", 0, "w1"),
                ("experts.w13_", "experts.0.gate_proj.", 2, "w1"),
                ("experts.w13_", "experts.0.up_proj.", 0, "w3"),
                ("experts.w13_", "experts.0.up_proj.", 2, "w3"),
                ("experts.w13_", "experts.1.gate_proj.", 1, "w1"),
                ("experts.w13_", "experts.1.up_proj.", 1, "w3"),
                ("experts.w2_", "experts.0.down_proj.", 0, "w2"),
                ("experts.w2_", "experts.0.down_proj.", 2, "w2"),
                ("experts.w2_", "experts.1.down_proj.", 1, "w2"),
            ]

        monkeypatch.setattr(
            glm_model, "fused_moe_make_expert_params_mapping", fake_mapping
        )
        mod = _DummyModule()
        gate_up = torch.stack(
            [
                torch.cat([torch.full((2, 2), 11.0), torch.full((2, 2), 13.0)], dim=0),
                torch.cat([torch.full((2, 2), 21.0), torch.full((2, 2), 23.0)], dim=0),
            ]
        )
        down = torch.stack([torch.full((2, 2), 12.0), torch.full((2, 2), 22.0)])
        packed_weights = [
            ("layers.0.mlp.experts.gate_up_proj", gate_up),
            ("layers.0.mlp.experts.down_proj", down),
        ]
        loaded = glm_model.load_decoder_weights(
            mod, packed_weights, num_experts=2, num_redundant_experts=1
        )
        assert loaded == {
            "layers.0.mlp.experts.w13_weight",
            "layers.0.mlp.experts.w2_weight",
        }
        assert torch.equal(
            mod.payloads[("layers.0.mlp.experts.w13_weight", 0, "w1")],
            torch.full((2, 2), 11.0),
        )
        assert torch.equal(
            mod.payloads[("layers.0.mlp.experts.w13_weight", 2, "w1")],
            torch.full((2, 2), 11.0),
        )
        assert torch.equal(
            mod.payloads[("layers.0.mlp.experts.w13_weight", 2, "w3")],
            torch.full((2, 2), 13.0),
        )
        assert torch.equal(
            mod.payloads[("layers.0.mlp.experts.w2_weight", 2, "w2")],
            torch.full((2, 2), 12.0),
        )
        assert torch.equal(
            mod.payloads[("layers.0.mlp.experts.w2_weight", 1, "w2")],
            torch.full((2, 2), 22.0),
        )

    def test_dp_slice_respects_unpadded_tokens_and_sp_ep_group(self, monkeypatch):
        from types import SimpleNamespace

        import vllm.distributed as vllm_dist
        import vllm.forward_context as fwd_ctx_mod

        dp_md = SimpleNamespace(
            local_sizes=[1, 2, 3, 1],
            get_chunk_sizes_across_dp_rank=lambda: [1, 2, 3, 1],
        )
        monkeypatch.setattr(fwd_ctx_mod, "is_forward_context_available", lambda: True)
        monkeypatch.setattr(
            fwd_ctx_mod,
            "get_forward_context",
            lambda: SimpleNamespace(dp_metadata=dp_md),
        )
        monkeypatch.setattr(
            vllm_dist,
            "get_ep_group",
            lambda: SimpleNamespace(world_size=4, rank_in_group=2),
        )
        monkeypatch.setattr(
            vllm_dist,
            "get_dp_group",
            lambda: SimpleNamespace(world_size=2, rank_in_group=0),
        )

        topk_ids = torch.tensor([[0], [0], [0], [1], [2], [3], [0]], dtype=torch.int32)
        expert_load = torch.zeros(4, dtype=torch.int32)
        logical_map = torch.arange(4, dtype=torch.int32).unsqueeze(1)
        replica_count = torch.ones(4, dtype=torch.int32)
        record_enabled = torch.tensor([1], dtype=torch.int32)
        unpadded = torch.tensor([2], dtype=torch.int32)

        ilu_eplb_map_and_record(
            topk_ids,
            expert_load,
            logical_map,
            replica_count,
            record_enabled,
            num_unpadded_tokens=unpadded,
        )
        assert expert_load.tolist() == [0, 1, 1, 0]

    def test_fp8_to_w4a8_nn_supports_eplb_and_rejects_non_linear_placement(self):
        from types import SimpleNamespace

        import pytest

        from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp8_to_w4a8_nn import (
            IluFp8ToW4A8NNOnlineMoEMethod,
        )

        method = object.__new__(IluFp8ToW4A8NNOnlineMoEMethod)
        assert method.supports_eplb is True
        bad_layer = SimpleNamespace(
            expert_map=torch.tensor([0, 1]),
            expert_placement_strategy="round_robin",
        )
        with pytest.raises(ValueError, match="linear expert placement"):
            method.create_weights(
                bad_layer,
                num_experts=2,
                hidden_size=128,
                intermediate_size_per_partition=64,
                params_dtype=torch.bfloat16,
            )

    def test_fp8_moe_method_supports_eplb_only_ivcore30_ixmm_w4a8(self):
        from types import SimpleNamespace

        from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
            IluFp8MoEMethod,
        )

        for name, arch, expected in (
            ("ixmm_w4a8", "ivcore30", True),
            ("ixmm_w4a8", "ivcore11", False),
            ("fp8_block", "ivcore30", False),
        ):
            method = object.__new__(IluFp8MoEMethod)
            method._select_compute = lambda n=name, a=arch: SimpleNamespace(
                name=n, arch=a
            )
            assert method.supports_eplb is expected

    def test_profile_picks_largest_chunked_gather_peak(self, monkeypatch):
        """Profile selects tensor with max (ep_size * chunk_e * expert_nbytes), not max full size."""
        import numpy as np

        from vllm_iluvatar.model_executor.layers.fused_moe.runner import (
            ilu_elastic_ep as ep_mod,
        )

        # Budget = 64 bytes, ep_size = 4, num_local = 4:
        # w_big: 12B/expert -> chunk_e = 64 // (4*12) = 1 -> peak = 48B
        # w_small: 8B/expert -> chunk_e = 64 // (4*8) = 2 -> peak = 64B (larger chunked peak!)
        monkeypatch.setattr(ep_mod, "_ILU_EPLB_MAX_GATHER_BYTES", 64)
        w_big = torch.zeros((4, 12), dtype=torch.uint8)
        w_small = torch.zeros((4, 8), dtype=torch.uint8)
        seen_nbytes: list[int] = []

        def fake_ag(out, inp, group=None):
            seen_nbytes.append(out.numel() * out.element_size())

        monkeypatch.setattr(ep_mod, "all_gather_into_tensor", fake_ag)
        ep_mod.ilu_rearrange_expert_weights_allgather(
            num_moe_layers=1,
            num_local_physical_experts=4,
            ep_rank=0,
            ep_size=4,
            expert_weights=[[w_big, w_small]],
            old_global_expert_indices_cpu=np.zeros((1, 16), dtype=np.int64),
            new_global_expert_indices_cpu=np.zeros((1, 16), dtype=np.int64),
            ep_group=None,
            is_profile=True,
        )
        assert seen_nbytes == [64]
