# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
from vllm.model_executor.warmup import flashinfer_sparse_mla_warmup as warmup

from vllm_iluvatar.ilu_patch.general_patches import patch_sparse_mla_pp_warmup as patch


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ILU_DEEPSEEK_SPARSE_SWA", True),
        ("ILU_DEEPSEEK_SPARSE_SWA_FP8", True),
        ("FLASHMLA_SPARSE_DSV4_FP8", True),
        ("FLASHMLA_SPARSE_DSV41", True),
        ("DEEPSEEK_SPARSE_SWA", True),
        ("UNRELATED_BACKEND", False),
    ],
)
def test_local_stage_selects_sparse_warmup(monkeypatch, name, expected):
    monkeypatch.setattr(
        warmup, "_DEEPSEEK_V4_SPARSE_MLA_BACKENDS", frozenset({"DEEPSEEK_SPARSE_SWA"})
    )
    patch._apply()
    group = SimpleNamespace(backend=SimpleNamespace(get_name=lambda: name))
    runner = SimpleNamespace(attn_groups=[[group]])
    assert warmup._has_deepseek_v4_sparse_mla_backend(runner) is expected


def _worker(role: str, *, use_v2: bool = False):
    transfer = SimpleNamespace(kv_role=role)
    vllm_config = SimpleNamespace(
        kv_transfer_config=transfer,
        use_v2_model_runner=use_v2,
        num_lookahead_tokens=0,
    )
    runner = SimpleNamespace(
        model=SimpleNamespace(modules=lambda: []),
        is_pooling_model=False,
        attn_groups=[],
        vllm_config=vllm_config,
        max_num_reqs=32,
        uniform_decode_query_len=1,
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        decode_query_len=1,
        max_model_len=1048576,
        model_state=SimpleNamespace(max_encoder_len=0),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[], num_blocks=1000),
        kv_connector=SimpleNamespace(set_disabled=lambda v: None),
        _dummy_run=lambda **kwargs: None,
    )
    worker = SimpleNamespace(
        model_runner=runner,
        vllm_config=vllm_config,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        execute_model=lambda out: None,
        sample_tokens=lambda g: None,
    )
    return worker, runner


def test_pd_producer_uses_prefill_only_warmup(monkeypatch):
    calls: list[dict] = []
    original_calls: list[object] = []

    def fake_original(worker):
        original_calls.append(worker)

    monkeypatch.setattr(
        warmup, "_DEEPSEEK_V4_SPARSE_MLA_BACKENDS", frozenset({"FLASHMLA_SPARSE_DSV41"})
    )
    monkeypatch.setattr(
        warmup, "deepseek_v4_sparse_mla_attention_warmup", fake_original
    )
    monkeypatch.setattr(
        warmup, "_has_deepseek_v4_sparse_mla_backend", lambda runner: True
    )
    guarded = warmup.deepseek_v4_sparse_mla_attention_warmup
    if hasattr(guarded, "_ilu_pd_prefill_only_guard"):
        delattr(guarded, "_ilu_pd_prefill_only_guard")
    patch._apply()

    producer, runner = _worker("kv_producer", use_v2=False)

    def capture_dummy_run(**kwargs):
        calls.append(kwargs)

    runner._dummy_run = capture_dummy_run
    group = SimpleNamespace(
        backend=SimpleNamespace(get_name=lambda: "FLASHMLA_SPARSE_DSV41")
    )
    runner.attn_groups = [[group]]

    warmup.deepseek_v4_sparse_mla_attention_warmup(producer)
    assert original_calls == []
    assert len(calls) == 1
    assert calls[0]["create_mixed_batch"] is False
    assert calls[0]["force_attention"] is True

    # MRV2 producer must execute a real prefill SchedulerOutput + cleanup, never _dummy_run or decode
    v2_producer, v2_runner = _worker("kv_producer", use_v2=True)
    v2_runner.attn_groups = [[group]]
    v2_dummy_calls: list[dict] = []
    v2_exec_outputs: list[object] = []
    v2_sample_calls: list[object] = []
    v2_runner._dummy_run = lambda **kw: v2_dummy_calls.append(kw)
    v2_producer.execute_model = lambda out: v2_exec_outputs.append(out)
    v2_producer.sample_tokens = lambda g: v2_sample_calls.append(g)

    warmup.deepseek_v4_sparse_mla_attention_warmup(v2_producer)
    assert v2_dummy_calls == []
    assert len(v2_exec_outputs) == 2
    assert len(v2_exec_outputs[0].scheduled_new_reqs) == 1
    assert len(v2_exec_outputs[0].scheduled_cached_reqs.req_ids) == 0
    assert v2_exec_outputs[0].total_num_scheduled_tokens == 16
    assert len(v2_exec_outputs[1].finished_req_ids) == 1
    assert v2_sample_calls == [None]

    consumer, _ = _worker("kv_consumer")
    warmup.deepseek_v4_sparse_mla_attention_warmup(consumer)
    assert original_calls == [consumer]


def test_v1_warmup_builds_one_real_prefill_and_restores_config(monkeypatch):
    from functools import partial

    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    worker, runner = _worker("kv_producer")
    saved = runner.scheduler_config
    runner.vllm_config.model_config = SimpleNamespace(multimodal_config=None)
    runner.max_num_tokens = worker.scheduler_config.max_num_batched_tokens
    runner._dummy_run = partial(GPUModelRunner._dummy_run, runner)
    monkeypatch.setattr(warmup, "_has_deepseek_v4_sparse_mla_backend", lambda _: True)

    class BatchBuilt(Exception):
        pass

    def check_batch(**batch):
        assert batch["num_scheduled_tokens_np"].tolist() == [16]
        assert batch["num_reqs"] == 1
        raise BatchBuilt

    runner._determine_batch_execution_and_padding = check_batch
    with pytest.raises(BatchBuilt):
        patch._run_prefill_only_sparse_mla_warmup(worker)
    assert runner.scheduler_config is saved and saved.max_num_seqs == 32
