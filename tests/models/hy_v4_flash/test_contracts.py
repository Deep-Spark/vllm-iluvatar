# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from tests.conftest import requires_cuda
from vllm_iluvatar.models.hy_v4_flash.attention import FlashPageStorage
from vllm_iluvatar.models.hy_v4_flash.config import HYV4FlashConfig


def test_dfly_capture_warms_blas_on_capture_stream():
    from vllm_iluvatar.models.hy_v4_flash.speculator import FlashDFlySpeculator

    device = torch.device("cuda")
    linear = torch.nn.Linear(
        6144, 3072, bias=False, device=device, dtype=torch.bfloat16
    )
    with torch.no_grad():
        linear.weight.fill_(1 / 1024)
    inputs = torch.full((8, 6144), 0.125, device=device, dtype=torch.bfloat16)
    output = torch.zeros((8, 3072), device=device, dtype=torch.bfloat16)

    def step(rows):
        output[:rows].copy_(linear(inputs[:rows]))

    owner = SimpleNamespace(
        use_graph=True,
        device=device,
        max_num_reqs=8,
        active=torch.zeros(8, device=device, dtype=torch.bool),
        graphs={},
        _capture_stream=None,
        _step=step,
    )
    FlashDFlySpeculator.capture(owner)
    capture_stream = owner._capture_stream
    FlashDFlySpeculator.capture(owner)
    assert owner._capture_stream is capture_stream
    assert set(owner.graphs) == {1, 2, 4, 8}
    for rows, graph in owner.graphs.items():
        for value in (0.125, 0.25):
            inputs.fill_(value)
            output.zero_()
            graph.replay()
            torch.cuda.synchronize()
            # Exact binary inputs give the analytic dot product 6144*x/1024.
            assert torch.all(output[:rows] == value * 6)
            assert torch.all(output[rows:] == 0)


def test_reject_unimplemented_index_layout():
    with pytest.raises(ValueError, match="compress_ratio=4"):
        HYV4FlashConfig(
            compressed_indexer_compress_ratio=2,
            compressed_indexer_candidate_topk=1024,
            index_topk=1024,
        )


@pytest.mark.parametrize(
    "width,dtype", [(128, torch.bfloat16), (32, torch.bfloat16), (1, torch.int32)]
)
def test_auxiliary_page_budget_matches_storage(width, dtype):
    owner = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=64), head_dim=width, dtype=dtype
    )
    spec = FlashPageStorage.get_kv_cache_spec(owner, None)
    cache = torch.empty(3, 1, 64, width, dtype=dtype)
    FlashPageStorage.bind_kv_cache(owner, cache)
    assert spec.page_size_bytes * 3 == owner.kv_cache.nbytes
    assert owner.kv_cache.data_ptr() == cache.data_ptr()


def test_parallel_config_is_checked_before_allocating_model():
    from vllm_iluvatar.models.hy_v4_flash.model import HYV4FlashForCausalLM

    config = HYV4FlashConfig()
    parallel = SimpleNamespace(
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_eplb=False,
        enable_dbo=False,
        tensor_parallel_size=1,
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_elastic_ep=False,
        enable_fault_tolerance=False,
        use_ubatching=False,
        nnodes=1,
        expert_placement_strategy="linear",
        all2all_backend="deepep_low_latency",
    )
    vc = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=config), parallel_config=parallel
    )
    with pytest.raises(ValueError, match="allgather_reducescatter"):
        HYV4FlashForCausalLM(vllm_config=vc)


def test_ihc_3072_old_width_guard(monkeypatch):
    import ixformer.inference.functions.models.hy4.ihc.float.ihc as ops

    from vllm_iluvatar.models.hy_v4.hc import _native_supports_3072

    def rejected(*args, **kwargs):
        raise RuntimeError("hidden dim must be 6144 (HYV4 production) or 4096")

    monkeypatch.setattr(ops, "fuse_ihc_post", rejected)
    assert not _native_supports_3072.__wrapped__(torch.device("cpu"))

    def failed(*args, **kwargs):
        raise RuntimeError("operator launch failed")

    monkeypatch.setattr(ops, "fuse_ihc_post", failed)
    with pytest.raises(RuntimeError, match="operator launch failed"):
        _native_supports_3072.__wrapped__(torch.device("cpu"))


@pytest.mark.parametrize(
    "starts,capacity", [([0, 1, 4, 7], 9), ([0, 0, 2, 3], 8), ([0], 0)]
)
def test_sparse_request_mapping_matches_default(starts, capacity):
    import numpy as np

    from vllm_iluvatar.models.hy_v4_flash.attention import FlashMetadataBuilder
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseMetadataBuilder,
    )

    offsets = torch.tensor(starts, dtype=torch.int32)
    metadata = SimpleNamespace(
        query_start_loc_cpu=offsets,
        query_start_loc=offsets.cuda(),
        num_actual_tokens=capacity,
    )
    host = torch.empty(max(capacity, 1), dtype=torch.int32, pin_memory=True)
    default = SimpleNamespace(
        req_id_per_token_buffer=torch.empty(
            max(capacity, 1), dtype=torch.int32, device="cuda"
        ),
        _req_id_per_token_slot=-1,
        _req_id_per_token_depth=1,
        _req_id_per_token_hosts=[host],
        _req_id_per_token_nps=[host.numpy()],
    )
    flash = SimpleNamespace(
        req_id_per_token_buffer=torch.empty_like(default.req_id_per_token_buffer)
    )
    expected = IluFlashMLASparseMetadataBuilder._stage_req_id_per_token(
        default, metadata
    )
    actual = FlashMetadataBuilder._stage_req_id_per_token(flash, metadata)
    assert torch.equal(actual, expected)
    oracle = np.repeat(np.arange(len(starts) - 1), np.diff(starts)).tolist() + [0] * (
        capacity - starts[-1]
    )
    assert actual.cpu().tolist() == oracle


def test_sparse_request_mapping_replay_uses_changed_offsets():
    from vllm_iluvatar.models.hy_v4_flash.attention import FlashMetadataBuilder

    offsets = torch.tensor([0, 1, 4, 7], dtype=torch.int32, device="cuda")
    metadata = SimpleNamespace(query_start_loc=offsets, num_actual_tokens=8)
    builder = SimpleNamespace(
        req_id_per_token_buffer=torch.empty(8, dtype=torch.int32, device="cuda")
    )
    FlashMetadataBuilder._stage_req_id_per_token(builder, metadata)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = FlashMetadataBuilder._stage_req_id_per_token(builder, metadata)
    for starts, expected in [
        ([0, 3, 3, 5], [0, 0, 0, 2, 2, 0, 0, 0]),
        ([0, 0, 2, 8], [1, 1, 2, 2, 2, 2, 2, 2]),
    ]:
        offsets.copy_(torch.tensor(starts, dtype=torch.int32, device="cuda"))
        graph.replay()
        assert result.cpu().tolist() == expected


def test_flash_native_dispatch():
    from vllm_iluvatar.model_executor.layers.quantization.configs.native import (
        IluNativeQuantConfig,
    )
    from vllm_iluvatar.models.hy_v4_flash.quantization import (
        draft_quant_configs,
        flash_quant_config,
    )

    text = HYV4FlashConfig()
    native = IluNativeQuantConfig()
    assert flash_quant_config(text, native) is native
    assert flash_quant_config(text, None) is None
    layer, correction = draft_quant_configs(native, from_anchor=True)
    assert layer is native
    assert correction is native
    assert draft_quant_configs(native, from_anchor=False) == (None, None)
    assert draft_quant_configs(None, from_anchor=True) == (None, None)


def test_flash_expert_scales_require_their_source_weight():
    from vllm_iluvatar.models.hy_v4_flash.model import HYV4FlashForCausalLM

    key = "layers.0.mlp.experts.routed_experts.w13_weight"
    weight = torch.nn.Parameter(torch.empty(1, 4, 2))
    scale = torch.nn.Parameter(torch.empty(1, 4))
    scale.ilu_derived_at_load = True
    shards = []

    def load(param, view, name, shard, expert):
        shards.append((shard, expert))

    weight.weight_loader = load
    params = {key: weight, key + "_scale": scale}
    model = SimpleNamespace(
        named_parameters=params.items,
        start=0,
        end=1,
        layers=[SimpleNamespace(engram_layer=None)],
        config=SimpleNamespace(n_routed_experts=1),
    )
    source = [("layers.0.mlp.experts.gate_up_proj", torch.ones(1, 4, 2))]
    assert HYV4FlashForCausalLM.load_weights(model, source) == set(params)
    assert shards == [("w1", 0), ("w3", 0)]
    with pytest.raises(ValueError, match="Missing Flash parameters"):
        HYV4FlashForCausalLM.load_weights(model, [])
    scale.ilu_derived_at_load = False
    with pytest.raises(ValueError, match="w13_weight_scale"):
        HYV4FlashForCausalLM.load_weights(model, source)


def test_flash_block_fp8_checkpoint_validation():
    from vllm_iluvatar.model_executor.layers.quantization.configs.native import (
        IluNativeQuantConfig,
    )
    from vllm_iluvatar.models.hy_v4_flash.quantization import (
        draft_quant_configs,
        flash_quant_config,
    )

    native = IluNativeQuantConfig()
    config = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        "ignored_layers": ["language_model.model.lm_head"],
    }
    text = SimpleNamespace(quantization_config=config)
    fp8 = flash_quant_config(text, native)
    assert fp8.ignored_layers == ["lm_head"]
    for from_anchor in (True, False):
        layer, correction = draft_quant_configs(fp8, from_anchor=from_anchor)
        assert layer is fp8 and correction is fp8
    config["fmt"] = "e5m2"
    with pytest.raises(ValueError, match="Flash requires serialized"):
        flash_quant_config(text, native)


def test_dfly_query_width():
    from vllm_iluvatar.models.hy_v4_flash.dfly import (
        draft_query_width,
        resolve_draft_steps,
    )

    old = SimpleNamespace(dfly_mtp_fusion="slot0", dfly_enable_hidden_correction=True)
    new = SimpleNamespace(
        dfly_mtp_fusion="fuse012",
        dfly_enable_hidden_correction=False,
        dfly_enable_logit_correction=True,
        dfly_sample_from_anchor=True,
        dfly_logit_correction_num_slots=7,
        dfly_block_size=8,
    )
    assert resolve_draft_steps(old, None) == 5
    assert resolve_draft_steps(new, None) == 7
    assert resolve_draft_steps(new, 3) == 3
    with pytest.raises(ValueError, match="exceeds"):
        resolve_draft_steps(new, 8)
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="num_speculative_tokens"):
            resolve_draft_steps(new, invalid)
    assert draft_query_width(old, 5) == 6
    assert draft_query_width(new, 7) == 7
    assert draft_query_width(new, 2) == 2
    with pytest.raises(ValueError):
        draft_query_width(new, 8)
    with pytest.raises(ValueError):
        draft_query_width(old, 7)
    new.dfly_has_own_lm_head = True
    with pytest.raises(ValueError, match="shared LM head"):
        resolve_draft_steps(new, None)


@requires_cuda
@pytest.mark.parametrize("width", [2, 6, 7])
@pytest.mark.parametrize("direct", [True, False])
def test_dfly_causal_slots(width, direct):
    from vllm_iluvatar.models.hy_v4_flash.dfly import _draft_indices

    # Reverse request order, with an inactive padded request between live rows.
    history = torch.tensor([2048, 3], device="cuda", dtype=torch.int32)
    source = torch.tensor([1, 0, 0], device="cuda")
    active = torch.tensor([True, False, True], device="cuda")
    snap = torch.arange(4096, device="cuda", dtype=torch.int32) + 64
    ids = torch.empty((3 * width, 2112), device="cuda", dtype=torch.int32)
    lens = torch.empty(3 * width, device="cuda", dtype=torch.int32)
    _draft_indices[(3 * width,)](
        history,
        source,
        active,
        ids,
        lens,
        None,
        2048 + width,
        2112,
        False,
        width,
        snap if direct else None,
    )
    ids, lens = ids.cpu(), lens.cpu()
    for batch, count in enumerate([3, 0, 2048]):
        for slot in range(width):
            row = batch * width + slot
            length = count + slot + 1 if count else 0
            expected = torch.full((2112,), -1, dtype=torch.int32)
            if length and direct:
                start = 64 + (2048 if batch == 0 else 0)
                expected[:count] = torch.arange(start, start + count)
                expected[count:length] = batch * width + torch.arange(slot + 1)
            elif length:
                expected[:length] = batch * (2048 + width) + torch.arange(length)
            assert lens[row] == length
            torch.testing.assert_close(ids[row], expected)


@requires_cuda
@pytest.mark.parametrize("width", [6, 7])
def test_dfly_pack_respects_inactive_rows(width):
    from vllm_iluvatar.models.hy_v4_flash.attention import FlashAttention

    # The scratch page is shared across requests. A padded request must not
    # write into it, including the row at the old six-query boundary.
    active = torch.tensor([True, False, True], device="cuda")
    n = active.numel() * width
    q = torch.ones(n, 1, 512, device="cuda", dtype=torch.bfloat16)
    rope = torch.ones_like(q[:, :, :64])
    cache = q.new_full((n, 576), -1)
    FlashAttention.pack_bf16(q, rope, q[:, 0], rope[:, 0], cache, active=active)
    expected = torch.ones_like(cache)
    expected[width : 2 * width] = -1
    torch.testing.assert_close(cache, expected)
