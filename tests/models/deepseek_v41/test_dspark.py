"""Guard draft weight ownership and non-causal SWA replay semantics."""

from types import SimpleNamespace

import pytest
import torch

from tests.conftest import requires_corex30
from vllm_iluvatar.models.deepseek_v41.attention import IluDeepseekV41Attention
from vllm_iluvatar.models.deepseek_v41.dspark import (
    IluDSparkV41DraftModel,
    remap_dspark_name,
)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("layers.0.attn.wkv.weight", None),
        ("mtp.3.attn.wkv.weight", None),
        ("mtp.2.confidence_head.weight", None),
        ("mtp.0.ffn.gate.bias_vl", None),
        ("mtp.0.main_proj.weight", "model.main_proj.weight"),
        ("mtp.2.norm.weight", "model.norm.weight"),
        ("mtp.2.markov_head.embed.weight", "model.markov_head.markov_w1.weight"),
        ("mtp.2.markov_head.head.weight", "model.markov_head.markov_w2.weight"),
        ("mtp.1.attn.wkv.scale", "model.layers.1.attn.wkv.scale"),
    ],
)
def test_draft_weight_ownership(name, expected):
    assert remap_dspark_name(name) == expected


def test_noncausal_block_includes_future_queries_and_replays_live_lengths():
    a = object.__new__(IluDeepseekV41Attention)
    a.window_size = 128
    a._window_idx = torch.full((10, 256), -1, dtype=torch.int32, device="cuda")
    a._window_lens = torch.zeros(10, dtype=torch.int32, device="cuda")
    a._window_offsets = torch.arange(128, device="cuda")
    a._draft_window_offsets = torch.arange(256, device="cuda")
    pos = torch.arange(10, device="cuda") + 65536
    table = torch.arange(1, 2053, device="cuda", dtype=torch.int32).view(2, 1026)
    valid = torch.ones(10, device="cuda", dtype=torch.bool)
    valid[-1] = False
    md = SimpleNamespace(
        causal=False,
        seq_lens=torch.tensor([65541, 65541], device="cuda", dtype=torch.int32),
        query_start_loc=torch.tensor([0, 5, 10], device="cuda", dtype=torch.int32),
        token_to_req_indices=torch.arange(10, device="cuda", dtype=torch.int32) // 5,
        is_valid_token=valid,
        block_table=table,
        block_size=64,
    )

    def run():
        return a._window_indices(md, 0, 10, pos)

    out, lens = run()
    assert torch.equal(out[0], out[4])
    assert lens[0] == 133
    assert lens[-1] == 0
    logical = torch.arange(65536 - 128, 65541, device="cuda")
    expected = table[0, logical // 64] * 64 + logical % 64
    assert torch.equal(out[0, :133], expected)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out, lens = run()
    md.seq_lens.add_(64)
    g.replay()
    torch.cuda.synchronize()
    logical.add_(64)
    expected = table[0, logical // 64] * 64 + logical % 64
    assert torch.equal(out[0, :133], expected)
    assert torch.all(out[-1] == -1)


def test_dp_padding_insert_slots_are_invalid_and_replay_live_values():
    a = object.__new__(IluDeepseekV41Attention)
    a._insert_slots = torch.full((10,), -1, dtype=torch.int64, device="cuda")
    slots = torch.arange(64, 69, dtype=torch.int64, device="cuda")
    out = a._padded_insert_slots(slots, 10)
    assert torch.equal(out[:5], slots)
    assert torch.all(out[5:] == -1)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = a._padded_insert_slots(slots, 10)
    slots.add_(64)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out[:5], slots)
    assert torch.all(out[5:] == -1)


def test_draft_decode_dispatches_noncausal_indices(monkeypatch):
    a = object.__new__(IluDeepseekV41Attention)
    indices, lens = object(), object()
    seen = []
    monkeypatch.setattr(
        IluDeepseekV41Attention, "_window_indices", lambda *args: (indices, lens)
    )
    monkeypatch.setattr(
        IluDeepseekV41Attention,
        "_sparse_mla",
        lambda self, q, idx, ln, *args, **kwargs: seen.append((idx, ln)),
    )
    md = SimpleNamespace(causal=False, num_decodes=1, num_decode_tokens=5)
    a._forward_decode(None, None, None, md, None, True, None)
    assert seen == [(indices, lens)]


@requires_corex30
@pytest.mark.parametrize(
    "dp,tp,mode,expected_rows",
    [
        (8, 1, "FULL", [40, 80]),
        (16, 1, "FULL", [80, 160]),
        (4, 2, "FULL", []),
        (16, 1, "NONE", []),
    ],
)
def test_cq_vocab_projection_warmup(monkeypatch, dp, tp, mode, expected_rows):
    from contextlib import nullcontext

    pytest.importorskip("dsv41_kernels.ivcore30")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dspark
    from vllm_iluvatar.v1.worker.gpu.spec_decode.dflash.speculator import make_capture

    parallel = SimpleNamespace(
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        use_ubatching=False,
        enable_expert_parallel=True,
        tensor_parallel_size=tp,
        data_parallel_size=dp,
    )
    stream = SimpleNamespace(cuda_stream=42, synchronize=lambda: None)

    def select_stream(desc):
        return stream

    manager = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode[mode],
        max_num_reqs=80,
        _capture_stream=select_stream,
    )
    weight = torch.arange(64 * 4).reshape(64, 4).to(torch.bfloat16)
    spec = SimpleNamespace(
        num_speculative_steps=5,
        vllm_config=SimpleNamespace(parallel_config=parallel, lora_config=None),
        model=SimpleNamespace(
            model=SimpleNamespace(prepare_greedy_draft=lambda *_: True),
            get_draft_vocab_shard=lambda: (0, 0),
            lm_head=SimpleNamespace(weight=weight),
        ),
        query_cudagraph_manager=manager,
        _sample_sequential=None,
        _speculator_name="dspark",
    )
    monkeypatch.setattr(
        dspark, "get_dp_group", lambda: SimpleNamespace(world_size=dp, rank_in_group=2)
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda selected: nullcontext())
    rows = []

    def project(x, shard):
        assert x.dtype == weight.dtype and x.shape[1] == weight.shape[1]
        assert torch.equal(shard, weight.chunk(dp)[2])
        rows.append(x.shape[0])

    monkeypatch.setattr(torch.nn.functional, "linear", project)

    def capture(_):
        for n in (1, 1, 2, 65):
            assert manager._capture_stream(SimpleNamespace(num_reqs=n)) is stream
        assert rows == expected_rows

    dspark.install_draft_sampling(spec)
    make_capture(capture)(spec)
    assert rows == expected_rows
    assert manager._capture_stream is select_stream


@pytest.mark.parametrize("mode,expected", [("FULL", 1), ("NONE", 0)])
def test_capture_without_vocab_warmup_delegates_once(mode, expected):
    from unittest.mock import Mock

    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.v1.worker.gpu.spec_decode.dflash.speculator import make_capture

    spec = SimpleNamespace(
        query_cudagraph_manager=SimpleNamespace(cudagraph_mode=CUDAGraphMode[mode]),
        _speculator_name="dspark",
    )
    original = Mock()
    make_capture(original)(spec)
    assert original.call_count == expected
    if expected:
        original.assert_called_once_with(spec)


@pytest.mark.parametrize(
    "enabled,steps,packed,kernel",
    [
        (False, 5, True, True),
        (True, 4, True, True),
        (True, 5, False, True),
        (True, 5, True, False),
    ],
)
def test_markov_bounds_skip_unsupported_drafts(
    monkeypatch, enabled, steps, packed, kernel
):
    monkeypatch.setenv("VLLM_ILU_V41_DRAFT_MARKOV_BOUNDS", str(int(enabled)))
    ops = SimpleNamespace()
    if kernel:
        ops.bounded_markov_bf16 = object()
    monkeypatch.setattr(torch.ops, "_ixformer_C", ops)
    draft = SimpleNamespace(
        _draft_steps=steps,
        _greedy_markov_weight=object() if packed else None,
        _greedy_bounds=object(),
    )
    IluDSparkV41DraftModel.prepare_greedy_bounds(draft)
    assert draft._greedy_bounds is None


@pytest.mark.parametrize(
    "rows,steps,expected",
    [(0, 5, False), (1, 5, True), (16, 5, True), (17, 5, False), (1, 4, False)],
)
def test_markov_bounds_batch_limits(rows, steps, expected):
    draft = SimpleNamespace(_greedy_bounds=object())
    scores = torch.empty(rows, steps, 8)
    eligible = IluDSparkV41DraftModel.can_use_greedy_bounds
    assert eligible(draft, scores) is expected
    assert not eligible(draft, scores[..., ::2])
    draft._greedy_bounds = None
    assert not eligible(draft, scores)


def test_markov_bounds_prepared_for_five_step_draft(monkeypatch):
    import sys
    from unittest.mock import Mock

    monkeypatch.setenv("VLLM_ILU_V41_DRAFT_MARKOV_BOUNDS", "1")
    monkeypatch.setattr(
        torch.ops, "_ixformer_C", SimpleNamespace(bounded_markov_bf16=object())
    )
    prepare = Mock()
    monkeypatch.setitem(
        sys.modules,
        "ixformer.inference.functions.models.deepseek_v41.dspark.float.markov",
        SimpleNamespace(prepare_markov_bounds=prepare),
    )
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=object()),
        markov_w2=SimpleNamespace(weight=object()),
    )
    draft = SimpleNamespace(
        _draft_steps=5,
        _greedy_markov_weight=object(),
        model=SimpleNamespace(markov_head=head),
    )
    IluDSparkV41DraftModel.prepare_greedy_bounds(draft)
    prepare.assert_called_once_with(head.markov_w1.weight, head.markov_w2.weight)
    assert draft._greedy_bounds is prepare.return_value


def test_cq_draft_model_init_sets_draft_steps(monkeypatch):
    import importlib
    import sys
    from unittest.mock import Mock

    import vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep as ep_mod

    added_modules: list[str] = []
    used_stubs = False
    target_mod = "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dspark"
    if target_mod in sys.modules:
        cq_dspark = sys.modules[target_mod]
    else:
        before = set(sys.modules)
        try:
            importlib.import_module("dsv41_kernels.ivcore30")
        except ModuleNotFoundError:
            used_stubs = True
            ivcore30_stubs = SimpleNamespace(
                attention_writer=SimpleNamespace(),
                dspark=SimpleNamespace(),
                ep_comm=SimpleNamespace(),
                routed_expert=SimpleNamespace(),
            )
            monkeypatch.setitem(
                sys.modules, "dsv41_kernels", SimpleNamespace(ivcore30=ivcore30_stubs)
            )
            monkeypatch.setitem(sys.modules, "dsv41_kernels.ivcore30", ivcore30_stubs)
            for name in ("attention_writer", "dspark", "ep_comm", "routed_expert"):
                monkeypatch.setitem(
                    sys.modules,
                    f"dsv41_kernels.ivcore30.{name}",
                    getattr(ivcore30_stubs, name),
                )
        cq_dspark = importlib.import_module(target_mod)
        if used_stubs:
            added_modules = [
                k
                for k in sys.modules
                if k not in before
                and k.startswith("vllm_iluvatar.models.deepseek_v41.perf.ivcore30")
            ]

    try:
        monkeypatch.setattr(
            ep_mod, "_decode_max_tokens_per_rank_from_config", lambda cfg: 64
        )
        monkeypatch.setattr(ep_mod, "set_max_num_seqs", lambda n: None)
        monkeypatch.setattr(
            cq_dspark, "get_pp_group", lambda: SimpleNamespace(world_size=1)
        )
        monkeypatch.setattr(
            cq_dspark, "CQDSparkModel", lambda **kw: torch.nn.Identity()
        )
        monkeypatch.setattr(
            cq_dspark, "_make_vocab_layer", lambda *a, **kw: torch.nn.Identity()
        )
        monkeypatch.setattr(cq_dspark, "LogitsProcessor", lambda v: SimpleNamespace())

        cfg = SimpleNamespace(
            speculative_config=SimpleNamespace(
                num_speculative_tokens=5,
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(vocab_size=128, hidden_size=16)
                ),
            ),
            quant_config=None,
            parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        )
        draft = cq_dspark.CQDraftModel(vllm_config=cfg, prefix="draft")
        assert draft._draft_steps == 5

        monkeypatch.setenv("VLLM_ILU_V41_DRAFT_MARKOV_BOUNDS", "1")
        monkeypatch.setattr(
            torch.ops, "_ixformer_C", SimpleNamespace(bounded_markov_bf16=object())
        )
        prepare = Mock()
        monkeypatch.setitem(
            sys.modules,
            "ixformer.inference.functions.models.deepseek_v41.dspark.float.markov",
            SimpleNamespace(prepare_markov_bounds=prepare),
        )
        draft._greedy_markov_weight = object()
        draft.model.markov_head = SimpleNamespace(
            markov_w1=SimpleNamespace(weight=object()),
            markov_w2=SimpleNamespace(weight=object()),
        )
        draft.prepare_greedy_bounds()
        prepare.assert_called_once()
        assert draft._greedy_bounds is prepare.return_value
    finally:
        for mod_name in added_modules:
            sys.modules.pop(mod_name, None)
