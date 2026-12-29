# SPDX-License-Identifier: Apache-2.0
"""Regression tests for FULL-graph subsequent draft attention metadata reuse."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_iluvatar.models.glm_moe_dsa.mtp import IluGlmMoeDsaMTP
from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import (
    speculator as spec_mod,
)


def _make_group(backend_name: str, builder=None, *, use_method: bool = True):
    backend = SimpleNamespace(get_name=lambda: backend_name)
    if use_method:
        return SimpleNamespace(
            backend=backend,
            metadata_builders=[builder] if builder is not None else [],
            get_metadata_builder=lambda: builder,
        )
    return SimpleNamespace(
        backend=backend,
        metadata_builders=[builder] if builder is not None else [],
    )


def _make_speculator(
    *,
    model_opt_in: bool = True,
    skip_topk: bool = True,
    builder=None,
    use_method: bool = True,
    extra_backend: str | None = None,
):
    mtp_layer = torch.nn.Module()
    mtp_layer.mtp_block = SimpleNamespace(
        self_attn=SimpleNamespace(skip_topk=skip_topk)
    )
    inner = SimpleNamespace(layers=torch.nn.ModuleDict({"78": mtp_layer}))
    model = SimpleNamespace(model=inner)
    if model_opt_in:
        model.can_reuse_draft_attn_metadata = (
            lambda: IluGlmMoeDsaMTP.can_reuse_draft_attn_metadata(model)
        )
    groups = [
        _make_group("DEEPSEEK_V32_INDEXER", builder=None),
        _make_group("FLASHMLA_SPARSE", builder=builder, use_method=use_method),
    ]
    if extra_backend is not None:
        groups.append(_make_group(extra_backend, builder=builder))
    return SimpleNamespace(model=model, attn_groups=[groups])


@pytest.fixture(autouse=True)
def _glm_perf(monkeypatch):
    from vllm_iluvatar.models.glm_moe_dsa.perf import config

    monkeypatch.setattr(config, "is_ivcore30", lambda: True)
    monkeypatch.setenv("VLLM_ILU_GLM_DSA_PERF", "1")


def test_glm_mtp_reuse_requires_explicit_opt_in(monkeypatch):
    model = _make_speculator().model
    assert model.can_reuse_draft_attn_metadata()
    monkeypatch.delenv("VLLM_ILU_GLM_DSA_PERF")
    assert not model.can_reuse_draft_attn_metadata()


@pytest.mark.parametrize("use_method", [True, False])
def test_can_skip_rejects_v4_and_compressed_builders_in_metadata_builders_list(
    use_method,
):
    v4_builder = SimpleNamespace(
        is_deepseek_v4=True, compress_ratio=4, pcp_world_size=1
    )
    assert (
        spec_mod._can_skip_subsequent_draft_attn_metadata(
            _make_speculator(builder=v4_builder, use_method=use_method)
        )
        is False
    )

    compressed_builder = SimpleNamespace(
        is_deepseek_v4=False, compress_ratio=4, pcp_world_size=1
    )
    assert (
        spec_mod._can_skip_subsequent_draft_attn_metadata(
            _make_speculator(builder=compressed_builder, use_method=use_method)
        )
        is False
    )

    pcp_builder = SimpleNamespace(
        is_deepseek_v4=False, compress_ratio=1, pcp_world_size=2
    )
    assert (
        spec_mod._can_skip_subsequent_draft_attn_metadata(
            _make_speculator(builder=pcp_builder, use_method=use_method)
        )
        is False
    )

    # Missing builder must fail closed rather than assume non-V4 / compress_ratio=1.
    assert (
        spec_mod._can_skip_subsequent_draft_attn_metadata(
            _make_speculator(builder=None, use_method=use_method)
        )
        is False
    )


def test_can_skip_requires_model_opt_in_and_accepts_valid_glm_builder():
    valid_builder = SimpleNamespace(
        is_deepseek_v4=False, compress_ratio=1, pcp_world_size=1
    )
    assert (
        spec_mod._can_skip_subsequent_draft_attn_metadata(
            _make_speculator(model_opt_in=False, builder=valid_builder)
        )
        is False
    )
    assert (
        spec_mod._can_skip_subsequent_draft_attn_metadata(
            _make_speculator(skip_topk=False, builder=valid_builder)
        )
        is False
    )
    assert (
        spec_mod._can_skip_subsequent_draft_attn_metadata(
            _make_speculator(builder=valid_builder, extra_backend="FLASH_ATTN")
        )
        is False
    )
    assert (
        spec_mod._can_skip_subsequent_draft_attn_metadata(
            _make_speculator(builder=valid_builder)
        )
        is True
    )


def test_multi_step_decode_rebuilds_step1_and_updates_slots_across_batches(
    monkeypatch,
):
    valid_builder = SimpleNamespace(
        is_deepseek_v4=False, compress_ratio=1, pcp_world_size=1
    )
    spec = _make_speculator(builder=valid_builder)
    spec.num_speculative_steps = 3
    spec.advance_draft_positions = True
    spec.current_draft_step = torch.zeros(1, dtype=torch.int32)
    spec.idx_mapping = torch.arange(8, dtype=torch.int32)
    spec.input_buffers = SimpleNamespace(
        positions=torch.zeros(8, dtype=torch.int32),
        query_start_loc=torch.arange(9, dtype=torch.int32),
    )

    events: list[tuple] = []
    spec.block_tables = SimpleNamespace(
        compute_slot_mappings=lambda idx, qsl, pos, num_tokens: events.append(
            ("slots", num_tokens, int(spec.current_draft_step.item()))
        )
    )
    spec._build_uniform_attn_metadata = lambda **kw: events.append(
        ("meta", kw["num_reqs"], kw["step"])
    )
    spec.decode_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda bd: events.append(
            ("replay", bd.num_tokens, int(spec.current_draft_step.item()))
        )
    )
    spec._generate_draft_tail = lambda n: events.append(("tail", n))

    monkeypatch.setattr(spec_mod, "_use_tp1_full_draft_graph", lambda _s: False)
    wrapped = spec_mod.make_multi_step_decode(lambda *a, **kw: events.append(("orig",)))

    # Batch 1 (4 reqs), then Batch 2 after rejection/compaction (2 reqs)
    for num_reqs in (4, 2):
        spec.current_draft_step.zero_()
        batch_desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, num_tokens=num_reqs)
        wrapped(spec, num_reqs, False, batch_desc, None, 128)

    assert events == [
        # Batch 1: step 1 builds metadata + slots; step 2 skips metadata but refreshes slots
        ("slots", 4, 0),
        ("meta", 4, 1),
        ("replay", 4, 1),
        ("tail", 4),
        ("slots", 4, 1),
        ("replay", 4, 2),
        ("tail", 4),
        # Batch 2 (post-rejection): step 1 rebuilds metadata for new num_reqs=2
        ("slots", 2, 0),
        ("meta", 2, 1),
        ("replay", 2, 1),
        ("tail", 2),
        ("slots", 2, 1),
        ("replay", 2, 2),
        ("tail", 2),
    ]
