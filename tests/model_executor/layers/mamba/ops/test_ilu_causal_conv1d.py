# SPDX-License-Identifier: Apache-2.0
"""Tests for Iluvatar causal conv1d wrapper metadata and kernel behavior."""

from __future__ import annotations

import torch
from conftest import requires_cuda

from vllm_iluvatar.model_executor.layers.mamba.ops import ilu_causal_conv1d


class _FakeKernel:
    def __init__(self) -> None:
        self.grid = None
        self.args = None
        self.meta = None

    def __getitem__(self, grid):
        self.grid = grid

        def launch(*args, **meta):
            self.args = args
            self.meta = meta

        return launch


def test_causal_conv1d_update_normalizes_activation_and_reuses_input(monkeypatch):
    fake_kernel = _FakeKernel()
    monkeypatch.setattr(ilu_causal_conv1d, "_causal_conv1d_update_kernel", fake_kernel)
    x = torch.ones(3, 4, device="cpu")
    conv_state = torch.zeros(3, 4, 2, device="cpu")
    weight = torch.ones(4, 3, device="cpu")

    out = ilu_causal_conv1d.causal_conv1d_update(
        x,
        conv_state,
        weight,
        activation=True,
    )

    assert out is x
    assert fake_kernel.meta["SILU_ACTIVATION"] is True
    assert fake_kernel.meta["IS_VARLEN"] is False
    assert fake_kernel.meta["IS_SPEC_DECODING"] is False
    assert fake_kernel.meta["USE_INPUT_INDEX"] is False
    assert fake_kernel.meta["KERNEL_WIDTH"] == 3


def test_causal_conv1d_update_allocates_indexed_output(monkeypatch):
    fake_kernel = _FakeKernel()
    monkeypatch.setattr(ilu_causal_conv1d, "_causal_conv1d_update_kernel", fake_kernel)
    x = torch.ones(3, 4, device="cpu")
    conv_state = torch.zeros(3, 4, 2, device="cpu")
    weight = torch.ones(4, 3, device="cpu")
    input_index = torch.tensor([2, 0], dtype=torch.int32, device="cpu")

    out = ilu_causal_conv1d.causal_conv1d_update(
        x,
        conv_state,
        weight,
        input_index=input_index,
    )

    assert out is not x
    assert out.shape == (2, 4)
    assert fake_kernel.meta["USE_INPUT_INDEX"] is True


def test_causal_conv1d_fn_sets_indexed_launch_metadata(monkeypatch):
    fake_kernel = _FakeKernel()
    monkeypatch.setattr(ilu_causal_conv1d, "_causal_conv1d_fwd_kernel", fake_kernel)
    x = torch.ones(4, 5, device="cpu")
    weight = torch.ones(4, 3, device="cpu")
    conv_states = torch.zeros(2, 2, 4, device="cpu").transpose(1, 2)
    query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int32, device="cpu")
    input_index = torch.tensor([4, 3, 2], dtype=torch.int32, device="cpu")

    out = ilu_causal_conv1d.causal_conv1d_fn(
        x,
        weight,
        bias=None,
        conv_states=conv_states,
        query_start_loc=query_start_loc,
        input_index=input_index,
        activation="swish",
    )

    assert out.shape == (4, 3)
    assert fake_kernel.meta["USE_INPUT_INDEX"] is True
    assert fake_kernel.meta["HAS_BIAS"] is False
    assert fake_kernel.meta["SILU_ACTIVATION"] is True
    assert fake_kernel.meta["KERNEL_WIDTH"] == 3


def _causal_conv1d_update_reference(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = weight.shape[1]
    state_len = width - 1
    conv_window = torch.cat([conv_state[:, :, :state_len], x.unsqueeze(-1)], dim=-1)
    out = (conv_window * weight.unsqueeze(0)).sum(dim=-1)
    if bias is not None:
        out = out + bias
    if activation in ("silu", "swish"):
        out = out * torch.sigmoid(out)

    next_state = conv_state.clone()
    next_state[:, :, :state_len] = conv_window[:, :, 1:]
    return out, next_state


@requires_cuda
def test_causal_conv1d_update_matches_torch_reference(cuda_device):
    torch.manual_seed(0)
    batch = 3
    dim = 8
    width = 4
    dtype = torch.float32
    x = torch.randn(batch, dim, device=cuda_device, dtype=dtype)
    conv_state = torch.randn(batch, width - 1, dim, device=cuda_device, dtype=dtype)
    conv_state = conv_state.transpose(1, 2)
    weight = torch.randn(dim, width, device=cuda_device, dtype=dtype)
    bias = torch.randn(dim, device=cuda_device, dtype=dtype)
    conv_state_indices = torch.arange(batch, device=cuda_device, dtype=torch.int32)
    expected_out, expected_state = _causal_conv1d_update_reference(
        x,
        conv_state,
        weight,
        bias,
        activation="silu",
    )

    out = ilu_causal_conv1d.causal_conv1d_update(
        x.clone(),
        conv_state,
        weight,
        bias=bias,
        activation="silu",
        conv_state_indices=conv_state_indices,
        validate_data=True,
    )

    torch.testing.assert_close(out, expected_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(conv_state, expected_state, atol=1e-4, rtol=1e-4)


def test_gdn_prefill_warmup_compiles_without_executing(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.model_executor.layers.mamba.gdn import (
        ilu_qwen_gdn_linear_attn as gdn,
    )

    calls = []

    class CompileOnly:
        def warmup(self, *args, grid, **meta):
            assert grid == (1, 1)
            calls.append((args, meta))

    monkeypatch.setattr(ilu_causal_conv1d, "_causal_conv1d_fwd_kernel", CompileOnly())
    monkeypatch.setattr(gdn, "HAS_TRITON", True)
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(gdn, "is_ivcore11", lambda: True)
    state = torch.zeros(3, 4, 32)
    layer = SimpleNamespace(
        conv1d=SimpleNamespace(weight=torch.empty(32, 1, 4), bias=None),
        kv_cache=(state,),
        num_spec=1,
        gqa_interleaved_layout=False,
        value_dim=32,
        tp_size=2,
        activation="silu",
    )
    warmup = gdn.IluQwenGatedDeltaNetAttention._ilu_warmup_prefill_conv1d
    warmup(layer)
    assert len(calls) == 4
    assert {(meta["USE_INPUT_INDEX"], args[16] % 16 == 0) for args, meta in calls} == {
        (False, True),
        (True, True),
        (False, False),
        (True, False),
    }
    for args, meta in calls:
        assert args[0].stride() == (1, 48)
        assert args[3].stride() == (128, 1, 32)
        assert args[25] == 1  # stride_cache_indices
        assert meta["KERNEL_WIDTH"] == 4
    assert torch.count_nonzero(state) == 0

    calls.clear()
    layer.num_spec = 0
    warmup(layer)
    layer.num_spec = 1
    monkeypatch.setattr(gdn, "is_ivcore11", lambda: False)
    warmup(layer)
    monkeypatch.setattr(gdn, "is_ivcore11", lambda: True)
    layer.kv_cache = ()
    warmup(layer)
    assert calls == []


def test_prefill_cache_stride_specialization(monkeypatch):
    from vllm_iluvatar.v1.attention.backends.ilu_gdn_attn import _pack_int32_1d

    kernel = _FakeKernel()
    monkeypatch.setattr(ilu_causal_conv1d, "_causal_conv1d_fwd_kernel", kernel)
    table = torch.arange(16, dtype=torch.int32).reshape(8, 2)
    buf = torch.empty(8, dtype=torch.int32)

    def launch_stride(indices):
        n = indices.numel()
        ilu_causal_conv1d.causal_conv1d_fn(
            torch.empty(n * 16, 32).T,
            torch.empty(32, 4),
            None,
            torch.zeros(16, 4, 32).transpose(1, 2),
            torch.arange(n + 1, dtype=torch.int32) * 16,
            cache_indices=indices,
            has_initial_state=torch.zeros(n, dtype=torch.int32),
        )
        assert kernel.args[4] is indices
        assert not kernel.meta["USE_INPUT_INDEX"]
        return kernel.args[25]  # stride_cache_indices

    for n in (1, 2, 8):
        col = table[:n, 0]
        packed = _pack_int32_1d(col, buf)
        assert packed is not None
        assert packed.stride(0) == (2 if n == 1 else 1)
        assert launch_stride(packed) == 1
    # A real strided vector must still address all its rows correctly.
    assert launch_stride(table[:, 0]) == 2
