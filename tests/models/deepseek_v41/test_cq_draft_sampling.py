from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import COREX30_AVAILABLE, requires_corex30

if not COREX30_AVAILABLE:
    pytest.skip("requires a CoreX30 device", allow_module_level=True)
pytest.importorskip("dsv41_kernels.ivcore30")
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dspark


def speculator():
    return SimpleNamespace(
        draft_logits=None,
        _draft_topk=None,
        use_confidence_head=False,
        use_acceptance_estimator=False,
        num_speculative_steps=5,
        model=Mock(),
    )


@pytest.mark.parametrize(
    "rows,change",
    [
        (0, {}),
        (65, {}),
        (4, {"draft_logits": torch.empty(1)}),
        (4, {"_draft_topk": 8}),
        (4, {"use_confidence_head": True}),
        (4, {"use_acceptance_estimator": True}),
    ],
)
def test_ineligible_requests_keep_existing_sampler(monkeypatch, rows, change):
    spec = speculator()
    vars(spec).update(change)
    shard = Mock()
    monkeypatch.setattr(dspark, "sample_sharded_vocab", shard)
    sampler = Mock()
    assert not dspark._sample_small_greedy(sampler, spec, None, rows)
    shard.assert_not_called()
    sampler.sample.assert_not_called()
    spec.model.compute_draft_logits_local.assert_not_called()


@pytest.mark.parametrize("sharded", [True, False])
def test_sharded_capture_and_replicated_fallback(monkeypatch, sharded):
    spec = speculator()
    sampler = Mock()
    sampler.sample.return_value = True
    hidden = torch.zeros((15, 2))
    logits = torch.arange(15 * 7).view(15, 7)
    spec.model.compute_draft_logits_local.return_value = logits
    shard = Mock(return_value=sharded)
    monkeypatch.setattr(dspark, "sample_sharded_vocab", shard)
    assert dspark._sample_small_greedy(sampler, spec, hidden, 3)
    shard.assert_called_once_with(spec, hidden, 3, sampler=sampler)
    if sharded:
        spec.model.compute_draft_logits_local.assert_not_called()
        sampler.sample.assert_not_called()
    else:
        spec.model.compute_draft_logits_local.assert_called_once_with(hidden)
        actual, reshaped_logits, rows = sampler.sample.call_args.args
        assert actual is spec and rows == 3
        torch.testing.assert_close(reshaped_logits, logits.view(3, 5, 7))


def test_sharded_vocab_accepts_oot_ilu_logits_processor_and_rejects_subclass(
    default_vllm_config,
    monkeypatch,
):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.model_executor.layers.logits_processor import (
        IluLogitsProcessor,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import sharded_vocab

    assert type(LogitsProcessor(128)) is IluLogitsProcessor

    head = ParallelLMHead.__new__(ParallelLMHead)
    nn_mod = torch.nn.Module
    nn_mod.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.weight = torch.empty((129280, 5120), dtype=torch.bfloat16)

    group = SimpleNamespace(world_size=8, rank_in_group=0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)
    reached_preflight = []

    def fake_preflight(*args, **kwargs):
        reached_preflight.append(True)
        return False

    monkeypatch.setattr(sharded_vocab, "preflight", fake_preflight)

    class FakeCUDA(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    hidden = torch.empty((10, 5120), dtype=torch.bfloat16).as_subclass(FakeCUDA)
    head.weight = head.weight.as_subclass(FakeCUDA)

    spec = SimpleNamespace(
        num_speculative_steps=5,
        _d2t_scatter_index=None,
        _draft_vocab=None,
        draft_tokens=torch.empty((4, 5), dtype=torch.int64),
        input_buffers=SimpleNamespace(input_ids=torch.zeros(8, dtype=torch.int32)),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(enable_expert_parallel=True)
        ),
        model=SimpleNamespace(
            lm_head=head,
            logits_processor=LogitsProcessor(129280),
            get_draft_vocab_shard=lambda: (0, 0),
            model=SimpleNamespace(
                markov_head=SimpleNamespace(
                    markov_w1=SimpleNamespace(
                        weight=torch.empty((129280, 256), dtype=torch.bfloat16)
                    )
                )
            ),
        ),
    )

    sharded_vocab.sample(spec, hidden, 2, sampler=SimpleNamespace())
    assert len(reached_preflight) == 1

    reached_preflight.clear()
    head.bias = torch.ones(1)
    assert not sharded_vocab.sample(spec, hidden, 2, sampler=SimpleNamespace())
    head.bias = None
    spec.model.logits_processor.logits_as_input = True
    assert not sharded_vocab.sample(spec, hidden, 2, sampler=SimpleNamespace())
    assert not reached_preflight

    class CustomLogitsProcessor(IluLogitsProcessor):
        pass

    reached_preflight.clear()
    spec.model.logits_processor = CustomLogitsProcessor(129280)
    assert not sharded_vocab.sample(spec, hidden, 2, sampler=SimpleNamespace())
    assert len(reached_preflight) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CQ GPU")
def test_draft_reload_refreshes_context_without_local_argmax(
    default_vllm_config, monkeypatch
):
    from vllm.config import set_current_vllm_config

    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    model = dspark.CQDraftModel.__new__(dspark.CQDraftModel)
    torch.nn.Module.__init__(model)
    backbone = dspark.CQDSparkModel.__new__(dspark.CQDSparkModel)
    torch.nn.Module.__init__(backbone)
    model.model = backbone
    backbone.hidden_size = 8
    layer = torch.nn.Module()
    layer.attn = torch.nn.Module()
    layer.attn.q_lora_rank = 8
    layer.attn.head_dim = 512
    layer.attn.kv_cache_dtype = "fp8_e4m3"
    linear = layer.attn.fused_wqa_wkv = torch.nn.Module()
    linear.register_buffer(
        "weight", torch.zeros(8, 520, dtype=torch.int8, device="cuda")
    )
    linear.register_buffer("weight_scale", torch.zeros(520, device="cuda"))
    backbone.layers = torch.nn.ModuleList([layer])
    backbone.prepare_context_projection()
    weight, scale = backbone._joined_weight, backbone._joined_scale
    spec = speculator()
    spec.model = model
    spec.vllm_config = default_vllm_config
    spec.use_local_argmax_reduction = False
    monkeypatch.setattr(
        "vllm.distributed.get_tensor_model_parallel_world_size", lambda: 1
    )
    dspark.install_draft_sampling(spec)
    assert getattr(spec, "_cq_markov_sampler", None) is None

    worker = object.__new__(IluWorker)
    worker.vllm_config = default_vllm_config
    worker._weight_update_active = False
    worker._cq_worker_state = SimpleNamespace(check_weight_reload=lambda **kw: None)
    worker._check_weight_transfer_engine = lambda: None
    worker._set_draft_weight_update_target = lambda: None
    worker.get_draft_model = lambda: model
    worker.model_runner = SimpleNamespace(_draft_workspace_lane=1, speculator=spec)

    def load(weights):
        for name, value in weights.items():
            getattr(linear, name).copy_(value)

    worker.weight_transfer_engine = SimpleNamespace(
        supports_draft_weight_update=True,
        start_weight_update=lambda: None,
        update_weights=load,
        finish_weight_update=lambda: None,
        reset_weight_update_target=lambda: None,
    )
    next_weight = torch.arange(520, device="cuda").to(torch.int8).expand(8, -1)
    next_scale = torch.arange(520, dtype=torch.float32, device="cuda")
    with set_current_vllm_config(default_vllm_config), torch.inference_mode():
        worker.start_draft_weight_update()
        worker.update_weights({"weight": next_weight, "weight_scale": next_scale})
        worker.finish_weight_update()

    assert backbone._joined_weight.data_ptr() == weight.data_ptr()
    assert backbone._joined_scale.data_ptr() == scale.data_ptr()
    assert torch.equal(weight, next_weight[:, 8:])
    assert torch.equal(scale, next_scale[8:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CQ GPU")
def test_draft_weight_update_keeps_markov_graph_and_exact_shard_current(
    default_vllm_config, monkeypatch
):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.reload import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.markov import (
        BoundedGreedyMarkov,
        GreedyMarkov,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.sharded_vocab import ExactShard
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    vocab, depth = 129280, 256
    device = torch.device("cuda", torch.cuda.current_device())
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.markov_head = torch.nn.Module()
    head = model.model.markov_head
    for name in ("markov_w1", "markov_w2"):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.zeros((vocab, depth), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        setattr(head, name, layer)

    embed, weight = head.markov_w1.weight, head.markov_w2.weight

    def project(e):
        # All rows in the fixture have at most two nonzero coefficients.
        return torch.nn.functional.linear(
            e[:, :2].contiguous(), head.markov_w2.weight[:, :2].contiguous()
        )

    model.markov_bias_local = project
    embed[:, 0].fill_(1)
    weight[37, 0] = 8
    dense = GreedyMarkov(weight, embed)
    dense.ids = torch.zeros(256, dtype=torch.long, device=device)
    sampler = BoundedGreedyMarkov(dense, weight, project)
    shard = ExactShard(dense, 0, total_rows=1, width=128)
    logits = torch.zeros((1, 5, vocab), dtype=torch.bfloat16, device=device)
    draft = torch.empty((1, 5), dtype=torch.int64, device=device)
    input_ids = torch.tensor([0], dtype=torch.int32, device=device)
    anchors = torch.tensor([0], dtype=torch.int64, device=device)

    def sample_graph():
        sampler.run(
            logits, dense.ids[:1], draft, input_ids=input_ids, anchor_idx=anchors
        )
        shard.run(input_ids.long(), logits[:, 0, :128].contiguous())

    sample_graph()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sample_graph()
    graph.replay()
    assert draft.tolist() == [[37] * 5]
    assert shard.pairs[0, 1].item() == 37
    stable = [
        tensor.data_ptr()
        for tensor in (
            embed,
            weight,
            dense.weight,
            sampler.entries,
            sampler.upper,
            sampler.omitted,
        )
    ]

    next_embed, next_weight = torch.zeros_like(embed), torch.zeros_like(weight)
    next_embed[:, 1].fill_(1)
    next_weight[89, 1] = 16
    next_weight[1024:1090, 1] = 1
    cfg = default_vllm_config
    worker = object.__new__(IluWorker)
    worker.vllm_config = cfg
    worker._weight_update_active = False
    worker._cq_worker_state = SimpleNamespace(check_weight_reload=lambda **kw: None)
    worker._check_weight_transfer_engine = lambda: None
    worker._set_draft_weight_update_target = lambda: None
    worker.get_draft_model = lambda: model
    worker.model_runner = SimpleNamespace(
        _draft_workspace_lane=1,
        speculator=SimpleNamespace(model=model, _cq_markov_sampler=sampler),
    )
    record_metadata_for_reloading(model)

    def update_weights(_):
        for parameter, next_weight_value in (
            (head.markov_w1.weight, next_embed),
            (head.markov_w2.weight, next_weight),
        ):
            parameter.weight_loader(parameter, next_weight_value)

    worker.weight_transfer_engine = SimpleNamespace(
        supports_draft_weight_update=True,
        start_weight_update=lambda: initialize_layerwise_reload(model),
        update_weights=update_weights,
        finish_weight_update=lambda: finalize_layerwise_reload(model, cfg.model_config),
        reset_weight_update_target=lambda: None,
    )
    with set_current_vllm_config(cfg), torch.inference_mode():
        worker.start_draft_weight_update()
        worker.update_weights({})
        worker.finish_weight_update()

    graph.replay()
    expected = int((next_embed[0].float() @ next_weight.float().T).argmax())
    assert expected == 89
    assert draft.tolist() == [[expected] * 5]
    assert shard.pairs[0, 1].item() == expected
    assert sampler.entries[0, 0].item() == expected
    assert sampler.upper[0, 1].item() == 8
    assert sampler.omitted[0].item() == 1
    assert [
        tensor.data_ptr()
        for tensor in (
            head.markov_w1.weight,
            head.markov_w2.weight,
            dense.weight,
            sampler.entries,
            sampler.upper,
            sampler.omitted,
        )
    ] == stable


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CQ GPU")
def test_out_of_bound_draft_weight_update_recaptures_on_draft_workspace(
    default_vllm_config, monkeypatch, tmp_path
):
    from vllm import distributed as dist
    from vllm.config import CUDAGraphMode
    from vllm.model_executor.model_loader.reload import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.worker import workspace
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import (
        DFlashCudaGraphManager,
    )
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.markov import (
        BoundedGreedyMarkov,
        GreedyMarkov,
    )
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    cfg = default_vllm_config
    device = torch.device("cuda", torch.cuda.current_device())
    vocab, depth, steps = 129280, 256, 5
    cfg.scheduler_config.max_num_seqs = 1
    cfg.compilation_config.cudagraph_capture_sizes = [steps]
    cfg.compilation_config.max_cudagraph_capture_size = steps

    workspace_manager = workspace.WorkspaceManager(device, num_lanes=2)
    monkeypatch.setattr(workspace, "_manager", workspace_manager)

    def lane_logits():
        return workspace.current_workspace_manager().get_persistent(
            "fixture_logits", (vocab,), torch.bfloat16
        )

    # An incorrect recapture can succeed on the locked target lane but replay
    # against its logits. Give both lanes valid, deliberately distinct inputs.
    target_logits = lane_logits().zero_()
    target_logits[53] = 32
    with workspace.use_workspace_lane(1):
        draft_logits = lane_logits().zero_()
    workspace.lock_workspace()

    class DraftModel(torch.nn.Module):
        lm_head = None
        logits_processor = None

        def forward(self, input_ids, positions, inputs_embeds):
            return lane_logits().expand(input_ids.numel(), -1)

        def compute_draft_logits_local(self, hidden):
            return hidden

        def markov_bias_local(self, embed):
            weight = self.model.markov_head.markov_w2.weight
            # Only the first three columns contribute for this fixture.
            return torch.nn.functional.linear(
                embed[:, :3].contiguous(), weight[:, :3].contiguous()
            )

        def precompute_and_store_context_kv(self, hidden, positions, slots):
            pass

    model = DraftModel()
    model.model = torch.nn.Module()
    head = model.model.markov_head = torch.nn.Module()
    for name in ("markov_w1", "markov_w2"):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.zeros((vocab, depth), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        setattr(head, name, layer)
    embed, weight = head.markov_w1.weight, head.markov_w2.weight
    embed[:, 0].fill_(1)
    weight[37, 0] = 8
    dense = GreedyMarkov(weight, embed)
    bounded = BoundedGreedyMarkov(dense, weight, model.markov_bias_local)
    model.model.prepare_greedy_draft = lambda spec, model: bounded

    next_embed, next_weight = torch.zeros_like(embed), torch.zeros_like(weight)
    next_embed[:, 1] = 1
    next_embed[89, 1] = 0
    next_embed[89, 2] = 1
    next_weight[89, 1] = 16
    next_weight[113, 2] = 12
    # These disjoint outliers exceed the conservative BF16 bound while the
    # actual bias for each previous token stays finite and small.
    next_embed[-1, -1] = 2.0**70
    next_weight[-2, -2] = 2.0**70
    assert BoundedGreedyMarkov._can_bound(weight, embed)
    assert not BoundedGreedyMarkov._can_bound(next_weight, next_embed)

    dist.init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        backend="gloo",
        distributed_init_method=(tmp_path / "dist").as_uri(),
    )
    try:
        dist.initialize_model_parallel()
        # Exercise the real speculator method bodies and graph manager with a
        # small draft backbone and KV store fixture.
        spec = object.__new__(DSparkSpeculator)
        spec.model = model
        spec.vllm_config = cfg
        spec.max_num_tokens = spec.num_query_per_req = steps
        spec.num_speculative_steps = steps
        spec.draft_logits = spec._draft_topk = None
        spec.use_confidence_head = False
        spec.input_buffers = InputBuffers(1, steps, device)
        spec.sample_indices = torch.zeros(steps, dtype=torch.long, device=device)
        spec.sample_pos = torch.zeros_like(spec.sample_indices)
        spec.sample_idx_mapping = spec.sample_indices.to(torch.int32)
        spec._anchor_idx = torch.zeros(1, dtype=torch.long, device=device)
        spec.draft_tokens = torch.empty((1, steps), dtype=torch.long, device=device)
        spec.hidden_states = torch.zeros((steps, 1), device=device)
        spec.context_positions = torch.zeros_like(spec.sample_pos)
        spec._context_slot_mappings = torch.empty(
            (1, steps), dtype=torch.long, device=device
        )
        spec._layer_group_idx = None
        spec._group_causal = {0: False}
        spec.max_model_len = 16
        spec.block_tables = BlockTables([16], 1, steps, [1], device, [16])
        spec.attn_groups = [[]]
        spec.kv_cache_config = KVCacheConfig(
            1,
            [],
            [
                KVCacheGroupSpec(
                    ["draft"],
                    FullAttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.bfloat16,
                    ),
                )
            ],
        )
        graphs = spec.query_cudagraph_manager = DFlashCudaGraphManager(
            cfg, device, CUDAGraphMode.FULL_DECODE_ONLY, decode_query_len=steps
        )
        dspark.install_draft_sampling(spec)

        runner = object.__new__(GPUModelRunner)
        runner._draft_workspace_lane = 1
        runner.speculator = spec
        with workspace.use_workspace_lane(runner._draft_workspace_lane):
            spec.capture()
            desc = graphs.dispatch(1, steps, steps, 0)
            assert desc.cg_mode == CUDAGraphMode.FULL
            old_graph = graphs.graphs[desc]
            graphs.run_fullgraph(desc)
        assert spec.draft_tokens.tolist() == [[37] * steps]

        worker = object.__new__(IluWorker)
        worker.model_runner = runner
        worker.vllm_config = cfg
        draft_config = SimpleNamespace(dtype=torch.bfloat16)
        worker.speculative_config = SimpleNamespace(draft_model_config=draft_config)
        worker._weight_update_active = False
        worker._cq_worker_state = SimpleNamespace(check_weight_reload=lambda **kw: None)
        with torch.device(device):
            record_metadata_for_reloading(model)

        def set_target(target, target_config):
            assert target is model and target_config is draft_config

        def update_weights(weights):
            for name, source in weights.items():
                param = getattr(head, name).weight
                param.weight_loader(param, source)

        worker.weight_transfer_engine = SimpleNamespace(
            supports_draft_weight_update=True,
            set_weight_update_target=set_target,
            start_weight_update=lambda: initialize_layerwise_reload(model),
            update_weights=update_weights,
            finish_weight_update=lambda: finalize_layerwise_reload(model, draft_config),
            reset_weight_update_target=lambda: None,
        )
        worker.start_draft_weight_update()
        worker.update_weights({"markov_w1": next_embed, "markov_w2": next_weight})
        worker.finish_weight_update()
        assert spec._cq_markov_sampler is dense
        assert graphs.dispatch(1, steps, steps, 0) == desc
        assert graphs.graphs[desc] is not old_graph
        assert lane_logits() is target_logits

        embed_fp32 = next_embed[:, :3].cpu().float()
        weight_fp32 = next_weight[:, :3].cpu().float()
        for boost, oracle in (
            (0, [89, 113, 89, 113, 89]),
            (32, [121] * steps),
        ):
            draft_logits[121] = boost
            logits = draft_logits.cpu().float()
            prev, expected = 0, []
            for _ in range(steps):
                prev = (logits + weight_fp32 @ embed_fp32[prev]).argmax().item()
                expected.append(prev)
            assert expected == oracle

            # Change live inputs and clear the output after capture, so only
            # replay can produce these tokens from the replacement graph.
            spec.input_buffers.input_ids[0] = 0
            spec.draft_tokens.fill_(-1)
            with workspace.use_workspace_lane(runner._draft_workspace_lane):
                graphs.run_fullgraph(desc)
            assert spec.draft_tokens.tolist() == [expected]
    finally:
        dist.destroy_model_parallel()
        dist.destroy_distributed_environment()


@pytest.mark.parametrize("refresh_fails", [False, True])
def test_markov_out_of_bound_update_cannot_replay_old_graphs(
    monkeypatch, refresh_fails
):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.markov import (
        BoundedGreedyMarkov,
    )

    manager = SimpleNamespace(_graphs_captured=True, graphs={"old": object()})
    weight = torch.full((4, 2), 1e20, dtype=torch.bfloat16)
    embed = torch.full_like(weight, 1e20)
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=embed),
        markov_w2=SimpleNamespace(weight=weight),
    )
    sampler = BoundedGreedyMarkov.__new__(BoundedGreedyMarkov)
    sampler.dense = Mock()
    spec = SimpleNamespace(
        _cq_markov_sampler=sampler,
        query_cudagraph_manager=manager,
        model=SimpleNamespace(
            model=SimpleNamespace(markov_head=head), markov_bias_local=Mock()
        ),
    )

    def capture():
        assert not manager._graphs_captured and manager.graphs == {}
        assert spec._cq_markov_sampler is sampler.dense
        manager.graphs["new"] = object()
        manager._graphs_captured = True

    spec.capture = Mock(side_effect=capture)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Mock())
    if refresh_fails:
        sampler.dense.refresh.side_effect = RuntimeError("pack failure")
        with pytest.raises(RuntimeError, match="pack failure"):
            dspark.refresh_draft_sampling(spec)
        assert not manager._graphs_captured and manager.graphs == {}
        assert spec._cq_markov_sampler is None
        spec.capture.assert_not_called()
    else:
        dspark.refresh_draft_sampling(spec)
        sampler.dense.refresh.assert_called_once_with(weight, embed)
        spec.model.markov_bias_local.assert_not_called()
        spec.capture.assert_called_once()
        assert manager._graphs_captured and list(manager.graphs) == ["new"]


def test_bounded_markov_requires_5_steps_and_fast_gather_guards():
    """Verify C5: BoundedGreedyMarkov rejects steps != 5 and _can_fast_gather checks device & length."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.markov import (
        BoundedGreedyMarkov,
    )

    dense = SimpleNamespace(ids=torch.zeros(4, dtype=torch.int64))
    w = torch.zeros((64, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="steps == 5"):
        BoundedGreedyMarkov(dense, w, lambda x: x @ w.T, steps=3)

    cpu_ids = torch.zeros(8, dtype=torch.int32)
    cpu_anchors = torch.zeros(4, dtype=torch.int64)
    assert not BoundedGreedyMarkov._can_fast_gather(cpu_ids, cpu_anchors, rows=4)

    if torch.cuda.is_available():
        dev = torch.device("cuda", 0)
        g_ids = torch.zeros(8, dtype=torch.int32, device=dev)
        gpu_anchors = torch.zeros(3, dtype=torch.int64, device=dev)
        assert BoundedGreedyMarkov._can_fast_gather(
            g_ids, gpu_anchors, rows=3, device=dev
        )
        assert not BoundedGreedyMarkov._can_fast_gather(
            g_ids, gpu_anchors, rows=4, device=dev
        )
        assert not BoundedGreedyMarkov._can_fast_gather(
            cpu_ids, gpu_anchors, rows=2, device=dev
        )


def test_steady_draft_default_on_and_opt_out(monkeypatch):
    """Verify VLLM_ILU_DSV41_STEADY_DRAFT defaults ON and disables cleanly."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
        settings,
        sharded_vocab,
    )

    monkeypatch.delenv("VLLM_ILU_DSV41_STEADY_DRAFT", raising=False)
    assert settings.VLLM_ILU_DSV41_STEADY_DRAFT is True
    assert sharded_vocab._steady_draft_enabled() is True

    monkeypatch.setenv("VLLM_ILU_DSV41_STEADY_DRAFT", "0")
    assert settings.VLLM_ILU_DSV41_STEADY_DRAFT is False
    assert sharded_vocab._steady_draft_enabled() is False
    # steady_step C++ contract supports rows <= 160; C256 must only use paired draft_pair_step.
    assert 256 not in sharded_vocab._STEADY_STEP_REQS
    assert 256 in sharded_vocab._DRAFT_PAIR_REQS_5


@requires_corex30
@pytest.mark.parametrize("total_reqs", [64, 80, 128, 160, 192, 256])
def test_steady_draft_project_and_fallback_parity(monkeypatch, total_reqs):
    """Verify sharded_vocab._project dispatches draft_vocab_pair and matches F.linear."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import sharded_vocab

    if not hasattr(torch.ops.dsv41_ivcore30, "draft_vocab_pair"):
        pytest.skip("draft_vocab_pair not available in loaded dsv41_ivcore30")
    monkeypatch.delenv("VLLM_ILU_DSV41_STEADY_DRAFT", raising=False)
    monkeypatch.setattr(sharded_vocab, "_UNSUPPORTED_PAIR_REQS_5", set())
    monkeypatch.setattr(sharded_vocab, "_UNSUPPORTED_DRAFT_VOCAB_ROWS", set())
    monkeypatch.setattr(sharded_vocab, "_UNSUPPORTED_DRAFT_VOCAB_SHAPES", set())

    steps = 5
    rows = total_reqs * steps
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(8100 + total_reqs)
    query = (torch.randn((rows, 5120), generator=g) * 0.25).bfloat16().to(dev)
    shard = (torch.randn((16160, 5120), generator=g) * 0.25).bfloat16().to(dev)
    spec = SimpleNamespace(
        draft_tokens=torch.empty(
            (total_reqs // 8, steps), dtype=torch.int64, device=dev
        )
    )
    dense = SimpleNamespace(
        weight=torch.empty((16, 16), dtype=torch.bfloat16, device=dev)
    )

    out_pair, paired = sharded_vocab._project(
        query, shard, total_reqs, steps, 8, spec, dense
    )
    if total_reqs in sharded_vocab._OPTIONAL_DRAFT_PAIR_REQS_5 and not paired:
        # Older dsv41_kernels build without C80/C192 pair kernels fell back cleanly.
        unpaired = out_pair
    else:
        assert paired is True
        unpaired = out_pair.view(rows, -1, 16, 2).transpose(-2, -1).reshape(rows, 16160)

    monkeypatch.setenv("VLLM_ILU_DSV41_STEADY_DRAFT", "0")
    out_ref, paired_off = sharded_vocab._project(
        query, shard, total_reqs, steps, 8, spec, dense
    )
    assert paired_off is False
    assert torch.equal(unpaired, out_ref)


def test_ep16_draft_vocab_legacy_fallback_no_ep8_poison(monkeypatch):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import sharded_vocab

    monkeypatch.setenv("VLLM_ILU_DSV41_EP16_DRAFT_VOCAB", "1")
    monkeypatch.setattr(sharded_vocab, "_UNSUPPORTED_DRAFT_VOCAB_ROWS", set())
    monkeypatch.setattr(sharded_vocab, "_UNSUPPORTED_DRAFT_VOCAB_SHAPES", set())
    monkeypatch.setattr(sharded_vocab, "_eligible", lambda q, w: True)
    seen = []

    def fake_vocab(q, w):
        seen.append((q.shape[0], w.shape[0]))
        if w.shape[0] == 8080:
            raise RuntimeError("draft_vocab: expected aligned BF16 EP8 shard and query")
        return torch.full((q.shape[0], w.shape[0]), 2.0, dtype=torch.bfloat16)

    def fake_linear(q, w):
        return torch.full((q.shape[0], w.shape[0]), 3.0, dtype=torch.bfloat16)

    monkeypatch.setattr(
        torch.ops.dsv41_ivcore30, "draft_vocab", fake_vocab, raising=False
    )
    monkeypatch.setattr(sharded_vocab.F, "linear", fake_linear)

    q = SimpleNamespace(shape=(160, 5120))
    w16 = SimpleNamespace(shape=(8080, 5120))
    w8 = SimpleNamespace(shape=(16160, 5120))
    assert float(sharded_vocab.draft_shard_linear(q, w16)[0, 0]) == 3.0
    # Second EP16 call hits cache and does not re-invoke draft_vocab
    assert float(sharded_vocab.draft_shard_linear(q, w16)[0, 0]) == 3.0
    # EP8 (16160) at the same row count (160) is NOT poisoned
    assert float(sharded_vocab.draft_shard_linear(q, w8)[0, 0]) == 2.0
    assert seen == [(160, 8080), (160, 16160)]


@pytest.mark.parametrize("total_reqs", [80, 192])
def test_steady_draft_c80_c192_legacy_kernel_fallback(monkeypatch, total_reqs):
    """Verify C80/C192 fall back cleanly when paired with legacy dsv41_kernels (e.g. 194e89d7)."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import sharded_vocab

    monkeypatch.delenv("VLLM_ILU_DSV41_STEADY_DRAFT", raising=False)
    monkeypatch.setattr(sharded_vocab, "_UNSUPPORTED_PAIR_REQS_5", set())
    monkeypatch.setattr(sharded_vocab, "_UNSUPPORTED_DRAFT_VOCAB_ROWS", set())
    monkeypatch.setattr(sharded_vocab, "_UNSUPPORTED_DRAFT_VOCAB_SHAPES", set())

    steps = 5
    rows = total_reqs * steps
    pair_calls = []
    vocab_calls = []
    linear_calls = []

    def fake_pair(q, w):
        pair_calls.append(q.shape[0])
        raise RuntimeError("draft_vocab_pair: unsupported query rows")

    def fake_vocab(q, w):
        vocab_calls.append(q.shape[0])
        if q.shape[0] == 960:
            raise RuntimeError("draft_vocab: unsupported query rows")
        return torch.full((q.shape[0], 16160), 2.0, dtype=torch.bfloat16)

    def fake_linear(q, w):
        linear_calls.append(q.shape[0])
        return torch.full((q.shape[0], 16160), 3.0, dtype=torch.bfloat16)

    monkeypatch.setattr(sharded_vocab, "_eligible", lambda q, w: True)
    monkeypatch.setattr(
        torch.ops.dsv41_ivcore30, "draft_vocab_pair", fake_pair, raising=False
    )
    monkeypatch.setattr(
        torch.ops.dsv41_ivcore30, "draft_pair_step", Mock(), raising=False
    )
    monkeypatch.setattr(
        torch.ops.dsv41_ivcore30, "draft_vocab", fake_vocab, raising=False
    )
    monkeypatch.setattr(sharded_vocab.F, "linear", fake_linear)

    query = SimpleNamespace(shape=(rows, 5120))
    shard = SimpleNamespace(shape=(16160, 5120))
    spec = SimpleNamespace(
        draft_tokens=torch.empty((total_reqs // 8, steps), dtype=torch.int64)
    )
    dense = SimpleNamespace(weight=SimpleNamespace(data_ptr=lambda: 64))

    out1, paired1 = sharded_vocab._project(
        query, shard, total_reqs, steps, 8, spec, dense
    )
    out2, paired2 = sharded_vocab._project(
        query, shard, total_reqs, steps, 8, spec, dense
    )
    assert paired1 is False and paired2 is False
    # Unsupported pair shape is cached after first miss; second call skips draft_vocab_pair.
    assert pair_calls == [rows]
    if total_reqs == 80:
        assert vocab_calls == [400, 400] and linear_calls == []
        assert float(out1[0, 0]) == 2.0 and float(out2[0, 0]) == 2.0
    else:
        assert vocab_calls == [960] and linear_calls == [960, 960]
        assert float(out1[0, 0]) == 3.0 and float(out2[0, 0]) == 3.0


@pytest.mark.parametrize("steps", [3, 5])
def test_sharded_vocab_sample_c256_unpaired_falls_back_from_steady_step(
    default_vllm_config, monkeypatch, steps
):
    """Verify sample() never dispatches steady_step for total_reqs=256 when paired=False."""
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import sharded_vocab

    num_reqs, world_size = 32, 8
    total_reqs = num_reqs * world_size
    width = 129280 // world_size

    head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.weight = torch.empty((129280, 5120), dtype=torch.bfloat16)

    class FakeCUDA(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    hidden = torch.empty((num_reqs * steps, 5120), dtype=torch.bfloat16).as_subclass(
        FakeCUDA
    )
    head.weight = head.weight.as_subclass(FakeCUDA)

    group = SimpleNamespace(
        world_size=world_size,
        rank_in_group=0,
        all_gather=lambda t, dim=0: torch.cat([t] * world_size, dim=dim),
    )
    monkeypatch.delenv("VLLM_ILU_DSV41_STEADY_DRAFT", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)
    monkeypatch.setattr(sharded_vocab, "preflight", lambda *a, **kw: True)
    monkeypatch.setattr(
        sharded_vocab,
        "_project",
        lambda q, w, tot, st, ws, sp, d: (
            torch.zeros((tot * st, width), dtype=torch.bfloat16),
            False,
        ),
    )

    exact_calls = []

    class FakeExactShard:
        def __init__(self, dense, start, total_rows, width):
            self.packed = torch.zeros(64, dtype=torch.bfloat16)
            self.fragments = torch.zeros(1, dtype=torch.int32)
            self.partial = torch.zeros(1, dtype=torch.int32)
            self.pairs = torch.zeros((total_rows, 2), dtype=torch.float32)

        def run(self, prev, base_step):
            exact_calls.append(tuple(base_step.shape))
            return self.pairs

    select_calls = []
    steady_calls = []
    monkeypatch.setattr(sharded_vocab, "ExactShard", FakeExactShard)
    monkeypatch.setattr(
        sharded_vocab,
        "select",
        lambda *a, **kw: select_calls.append(kw["total_rows"]),
    )
    monkeypatch.setattr(
        torch.ops.dsv41_ivcore30,
        "steady_step",
        lambda *a, **kw: steady_calls.append(a),
        raising=False,
    )

    spec = SimpleNamespace(
        num_speculative_steps=steps,
        _d2t_scatter_index=None,
        _draft_vocab=None,
        _anchor_idx=torch.arange(num_reqs, dtype=torch.int64),
        draft_tokens=torch.empty((num_reqs, steps), dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros(num_reqs, dtype=torch.int32)
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(enable_expert_parallel=True)
        ),
        model=SimpleNamespace(
            lm_head=head,
            logits_processor=LogitsProcessor(129280),
            get_draft_vocab_shard=lambda: (0, 0),
            model=SimpleNamespace(
                norm=lambda x: torch.zeros_like(torch.Tensor(x)),
                markov_head=SimpleNamespace(
                    markov_w1=SimpleNamespace(
                        weight=torch.empty((129280, 256), dtype=torch.bfloat16)
                    )
                ),
            ),
        ),
    )

    assert (
        sharded_vocab.sample(spec, hidden, num_reqs, sampler=SimpleNamespace()) is True
    )
    assert steady_calls == []
    assert exact_calls == [(total_reqs, width)] * steps
    assert select_calls == [total_reqs] * steps
