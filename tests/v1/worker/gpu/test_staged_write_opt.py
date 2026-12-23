# SPDX-License-Identifier: Apache-2.0
"""Unit tests for persistent UVA StagedWriteTensor/FusedStagedWriter and
prefix-cached NewRequestData token slicing."""

from __future__ import annotations

import hashlib
import pickle
import tempfile
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config import set_current_vllm_config

from tests.conftest import requires_cuda
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
    patch_staged_write_opt,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime import (
    staged_write_opt as staged_write_opt_mod,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.staged_write_opt import (
    SlicedPrefillTokens,
    bind_staged_write_opt_model,
    slice_scheduler_output_new_reqs,
)
from vllm_iluvatar.v1.worker.prefill_state.runtime import PrefixRuntime


@pytest.fixture(autouse=True)
def enable_staged_write(monkeypatch):
    from vllm.v1.core.sched import output as sched_output
    from vllm.v1.worker.gpu import buffer_utils

    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_util import arch

    # CI unit tests run on the ivcore11 image. The TG300 subswitches stay off
    # unless the process reports ivcore30.
    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(arch, "is_ivcore11", lambda: False)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")

    sentinel = object()
    saved_copy = getattr(buffer_utils.UvaBufferPool, "copy_to_uva_chunks", sentinel)
    saved_swt = dict(buffer_utils.StagedWriteTensor.__dict__)
    saved_fsw = dict(buffer_utils.FusedStagedWriter.__dict__)
    saved_prompt_len = getattr(sched_output.NewRequestData, "prompt_len", sentinel)
    saved_applied = set(general_patch._APPLIED)
    saved_ep_cached = staged_write_opt_mod._LOGITS_PROC_EP_CACHED

    try:
        yield
    finally:
        if saved_copy is sentinel:
            if hasattr(buffer_utils.UvaBufferPool, "copy_to_uva_chunks"):
                delattr(buffer_utils.UvaBufferPool, "copy_to_uva_chunks")
        else:
            buffer_utils.UvaBufferPool.copy_to_uva_chunks = saved_copy

        for cls, saved in (
            (buffer_utils.StagedWriteTensor, saved_swt),
            (buffer_utils.FusedStagedWriter, saved_fsw),
        ):
            for name in list(cls.__dict__.keys()):
                if name not in saved:
                    delattr(cls, name)
            for name, val in saved.items():
                if name.startswith("__") and name.endswith("__"):
                    continue
                if cls.__dict__.get(name) is not val:
                    setattr(cls, name, val)

        if saved_prompt_len is sentinel:
            if hasattr(sched_output.NewRequestData, "prompt_len"):
                delattr(sched_output.NewRequestData, "prompt_len")
        else:
            sched_output.NewRequestData.prompt_len = saved_prompt_len

        general_patch._APPLIED.clear()
        general_patch._APPLIED.update(saved_applied)
        staged_write_opt_mod._LOGITS_PROC_EP_CACHED = saved_ep_cached


def _make_fake_request(
    prompt_len: int = 131072,
    num_computed_tokens: int = 126976,
    replay_start: int = 126464,
    sampling_params=None,
    pooling_params=None,
    mm_features=None,
    prompt_embeds=None,
):
    if sampling_params is None:
        sampling_params = SimpleNamespace(
            prompt_logprobs=None,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            bad_words=None,
            thinking_token_budget=None,
            extra_args=None,
            max_tokens=16,
        )
    return SimpleNamespace(
        request_id="req-0",
        prompt_token_ids=list(range(prompt_len)),
        mm_features=mm_features or [],
        sampling_params=sampling_params,
        pooling_params=pooling_params,
        num_computed_tokens=num_computed_tokens,
        lora_request=None,
        prompt_embeds=prompt_embeds,
        prompt_is_token_ids=None,
        replay_start=replay_start,
    )


def _make_fake_vllm_config(
    *,
    prefix_state_reuse: bool = False,
    watermark_config=None,
    logits_processors=None,
    model_type: str = "deepseek_v41",
    architecture: str | None = None,
):
    kv_transfer_config = None
    if prefix_state_reuse:
        extra = {"enable_prefix_state_reuse": True}
        kv_transfer_config = SimpleNamespace(
            kv_connector="IluNixlPushConnector",
            kv_role="kv_producer",
            engine_id="eng-p0",
            kv_connector_extra_config=extra,
            get_from_extra_config=lambda k, d=None: extra.get(k, d),
        )
    hf_cfg = SimpleNamespace(
        model_type=model_type,
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        sliding_window=128,
        index_head_dim=128,
        candidate_topk_blocks=16,
    )
    return SimpleNamespace(
        use_v2_model_runner=True,
        kv_transfer_config=kv_transfer_config,
        watermark_config=watermark_config,
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        model_config=SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            logits_processors=logits_processors,
            architecture=architecture,
            architectures=[architecture] if architecture else [],
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            data_parallel_size=1,
            tensor_parallel_size=1,
        ),
    )


def _make_fake_scheduler(req, *, vllm_config=None, model_uses_mrope: bool = False):
    return SimpleNamespace(
        vllm_config=vllm_config or _make_fake_vllm_config(),
        requests={req.request_id: req},
        model_uses_mrope=model_uses_mrope,
    )


@requires_cuda
def test_staged_write_tensor_and_fused_writer_on_gpu(monkeypatch, cuda_device):
    patch_staged_write_opt.register()
    from vllm.v1.worker.gpu.buffer_utils import FusedStagedWriter, StagedWriteTensor

    device = torch.device(cuda_device)
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")

    # 1. StagedWriteTensor with uva_instead_of_gpu=False -> persistent UVA pool.
    with set_current_vllm_config(_make_fake_vllm_config()):
        swt = StagedWriteTensor((4, 256), dtype=torch.int32, device=device)
    assert swt._staged_write_opt is True
    assert swt.write_contents is not None

    swt.stage_write(0, 10, [101, 102, 103])
    swt.stage_write(1, 0, np.arange(5, 10, dtype=np.int32))
    swt.stage_write_elem(2, 777)
    swt.stage_write(
        3,
        0,
        SlicedPrefillTokens(
            tokens=np.array([20, 21, 22, 23], dtype=np.int32),
            offset=200,
            total_len=204,
        ),
    )
    swt.apply_write()
    torch.cuda.synchronize()

    out = swt.gpu.cpu()
    assert out[0, 10:13].tolist() == [101, 102, 103]
    assert out[1, 0:5].tolist() == [5, 6, 7, 8, 9]
    assert int(out[2, 0].item()) == 777
    assert out[3, 200:204].tolist() == [20, 21, 22, 23]
    assert int(out[3, 199].item()) == 0

    # 2. FusedStagedWriter across 2 groups with chunked UVA pool.
    with set_current_vllm_config(_make_fake_vllm_config()):
        t0 = StagedWriteTensor((2, 64), dtype=torch.int32, device=device)
        t1 = StagedWriteTensor((2, 64), dtype=torch.int32, device=device)
        writer = FusedStagedWriter(device=device, max_writes=16)
    t0.stage_write(0, 4, [11, 12, 13, 14])
    t1.stage_write(1, 8, np.array([21, 22, 23], dtype=np.int32))
    ptrs = torch.tensor(
        [t0.gpu.data_ptr(), t1.gpu.data_ptr()], dtype=torch.int64, device=device
    )
    strides = torch.tensor(
        [t0.gpu.stride(0), t1.gpu.stride(0)], dtype=torch.int64, device=device
    )
    assert writer.contents_pool is not None
    writer.apply([t0, t1], ptrs, strides)
    torch.cuda.synchronize()

    assert t0.gpu.cpu()[0, 4:8].tolist() == [11, 12, 13, 14]
    assert t1.gpu.cpu()[1, 8:11].tolist() == [21, 22, 23]


@requires_cuda
def test_stage_write_snapshots_mutable_inputs(monkeypatch, cuda_device):
    """stage_write must keep the values and lengths observed at staging time."""
    patch_staged_write_opt.register()
    from vllm.v1.worker.gpu.buffer_utils import FusedStagedWriter, StagedWriteTensor

    device = torch.device(cuda_device)
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")

    with set_current_vllm_config(_make_fake_vllm_config()):
        swt = StagedWriteTensor((4, 16), dtype=torch.int32, device=device)
    first = [10, 11, 12]
    second = [20, 21]
    mutated = np.array([30, 31, 32], dtype=np.int32)
    cleared = [40, 41]
    swt.stage_write(0, 0, first)
    swt.stage_write(1, 0, second)
    swt.stage_write(2, 0, mutated)
    swt.stage_write(3, 0, cleared)
    first.pop()
    first[0] = 99
    second.clear()
    mutated[0] = 77
    mutated.resize(1, refcheck=False)
    cleared.clear()
    swt.apply_write()
    torch.cuda.synchronize()
    out = swt.gpu.cpu()
    assert out[0, 0:3].tolist() == [10, 11, 12]
    assert out[1, 0:2].tolist() == [20, 21]
    assert out[2, 0:3].tolist() == [30, 31, 32]
    assert out[3, 0:2].tolist() == [40, 41]

    with set_current_vllm_config(_make_fake_vllm_config()):
        t0 = StagedWriteTensor((2, 16), dtype=torch.int32, device=device)
        t1 = StagedWriteTensor((2, 16), dtype=torch.int32, device=device)
        writer = FusedStagedWriter(device=device, max_writes=16)
    row0 = [11, 12, 13]
    row1 = np.array([21, 22], dtype=np.int32)
    t0.stage_write(0, 1, row0)
    t1.stage_write(1, 2, row1)
    row0[0] = 1
    row0.pop()
    row1[1] = 9
    ptrs = torch.tensor(
        [t0.gpu.data_ptr(), t1.gpu.data_ptr()], dtype=torch.int64, device=device
    )
    strides = torch.tensor(
        [t0.gpu.stride(0), t1.gpu.stride(0)], dtype=torch.int64, device=device
    )
    writer.apply([t0, t1], ptrs, strides)
    torch.cuda.synchronize()
    assert t0.gpu.cpu()[0, 1:4].tolist() == [11, 12, 13]
    assert t1.gpu.cpu()[1, 2:4].tolist() == [21, 22]


@requires_cuda
def test_stage_write_fallback_handles_sliced_prefill_tokens(monkeypatch, cuda_device):
    """Disabled-opt fallback must not pass raw np.ndarray to orig_stage_write."""
    patch_staged_write_opt.register()
    from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor

    device = torch.device(cuda_device)
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "0")
    swt = StagedWriteTensor((2, 32), dtype=torch.int32, device=device)
    assert swt._staged_write_opt is False

    # Multi-element ndarray (would raise ValueError on `if not x:`).
    swt.stage_write(
        0,
        0,
        SlicedPrefillTokens(
            tokens=np.array([11, 12, 13], dtype=np.int32), offset=10, total_len=13
        ),
    )
    # Single-element [0] ndarray (would be silently dropped by `if not np.array([0]):`).
    swt.gpu[1, 5] = 99
    swt.stage_write(
        1,
        0,
        SlicedPrefillTokens(
            tokens=np.array([0], dtype=np.int32), offset=5, total_len=6
        ),
    )
    swt.apply_write()
    torch.cuda.synchronize()
    out = swt.gpu.cpu()
    assert out[0, 10:13].tolist() == [11, 12, 13]
    assert int(out[1, 5].item()) == 0


@requires_cuda
def test_staged_write_opt_follows_bound_worker_model(monkeypatch, cuda_device):
    """Worker init binds the model before RequestState constructs staged writers."""
    patch_staged_write_opt.register()
    from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor

    device = torch.device(cuda_device)
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")
    previous = staged_write_opt_mod._staged_write_model_is_v41
    try:
        bind_staged_write_opt_model(_make_fake_vllm_config())
        enabled = StagedWriteTensor((2, 32), dtype=torch.int32, device=device)
        bind_staged_write_opt_model(_make_fake_vllm_config(model_type="qwen3"))
        disabled = StagedWriteTensor((2, 32), dtype=torch.int32, device=device)
    finally:
        staged_write_opt_mod._staged_write_model_is_v41 = previous
    assert enabled._staged_write_opt is True
    assert disabled._staged_write_opt is False


@requires_cuda
def test_staged_write_opt_stays_off_for_non_v41_model(monkeypatch, cuda_device):
    patch_staged_write_opt.register()
    from vllm.v1.worker.gpu.buffer_utils import FusedStagedWriter, StagedWriteTensor

    device = torch.device(cuda_device)
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")
    with set_current_vllm_config(_make_fake_vllm_config(model_type="qwen3")):
        swt = StagedWriteTensor((2, 32), dtype=torch.int32, device=device)
        writer = FusedStagedWriter(device=device, max_writes=8)
    assert swt._staged_write_opt is False
    assert writer._staged_write_opt is False
    assert writer.contents_pool is None


@requires_cuda
def test_new_request_data_prefix_slicing_pickle_and_request_state(
    monkeypatch, cuda_device
):
    patch_staged_write_opt.register()
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.states import RequestState

    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")
    req = _make_fake_request(
        prompt_len=4096, num_computed_tokens=3072, replay_start=2560
    )
    nrd = NewRequestData.from_request(
        req, block_ids=([0, 1],), prefill_token_ids=req.prompt_token_ids
    )
    # Before post-connector slicing, NewRequestData keeps full lists so
    # scheduler-side KV connectors (Mooncake / LMCache) can inspect them.
    assert isinstance(nrd.prefill_token_ids, list)
    assert nrd.prompt_token_ids is not None

    sched_out = SimpleNamespace(scheduled_new_reqs=[nrd])
    slice_scheduler_output_new_reqs(_make_fake_scheduler(req), sched_out)

    assert nrd.prompt_token_ids is None
    assert nrd.prompt_len == 4096
    assert isinstance(nrd.prefill_token_ids, SlicedPrefillTokens)
    assert len(nrd.prefill_token_ids) == 4096
    assert nrd.prefill_token_ids.offset == 2560 - 64
    assert nrd.prefill_token_ids.tokens.dtype == np.int32
    assert len(nrd.prefill_token_ids.tokens) == 4096 - (2560 - 64)

    # Verify pickle roundtrip (MultiprocExecutor path).
    nrd_rt = pickle.loads(pickle.dumps(nrd))
    assert nrd_rt.prompt_len == 4096
    assert isinstance(nrd_rt.prefill_token_ids, SlicedPrefillTokens)
    assert nrd_rt.prefill_token_ids.offset == 2560 - 64

    # Feed unmodified RequestState.add_request -> GPU all_token_ids matches tail!
    device = torch.device(cuda_device)
    with set_current_vllm_config(_make_fake_vllm_config()):
        rs = RequestState(
            max_num_reqs=4,
            max_model_len=4096,
            max_num_batched_tokens=4096,
            num_speculative_steps=0,
            vocab_size=32000,
            device=device,
        )
    rs.add_request(
        req_id=nrd_rt.req_id,
        prompt_len=nrd_rt.prompt_len,
        all_token_ids=nrd_rt.prefill_token_ids,
        num_computed_tokens=nrd_rt.num_computed_tokens,
        max_tokens=16,
    )
    rs.apply_staged_writes()
    torch.cuda.synchronize()

    idx = rs.req_id_to_index[nrd_rt.req_id]
    assert int(rs.prompt_len.np[idx]) == 4096
    assert int(rs.prefill_len.np[idx]) == 4096
    assert int(rs.total_len.gpu.cpu()[idx].item()) == 4096
    assert int(rs.num_computed_tokens.gpu.cpu()[idx].item()) == 3072
    off = nrd_rt.prefill_token_ids.offset
    assert rs.all_token_ids.gpu.cpu()[idx, off:4096].tolist() == list(range(off, 4096))


def test_new_request_data_skips_slicing_when_unsafe_or_disabled(monkeypatch):
    patch_staged_write_opt.register()
    from vllm.v1.core.sched.output import NewRequestData

    def _run(req, *, vllm_config=None):
        nrd = NewRequestData.from_request(
            req, block_ids=([0],), prefill_token_ids=req.prompt_token_ids
        )
        slice_scheduler_output_new_reqs(
            _make_fake_scheduler(req, vllm_config=vllm_config),
            SimpleNamespace(scheduled_new_reqs=[nrd]),
        )
        return nrd

    # Disabled via env toggle.
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "0")
    req = _make_fake_request(prompt_len=512, num_computed_tokens=256, replay_start=0)
    nrd = _run(req)
    assert isinstance(nrd.prefill_token_ids, list)
    assert nrd.prompt_token_ids is not None

    # Enabled, but repetition_penalty != 1.0 -> must NOT slice.
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")
    sp_pen = SimpleNamespace(
        prompt_logprobs=None,
        repetition_penalty=1.1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        bad_words=None,
        thinking_token_budget=None,
        extra_args=None,
        max_tokens=16,
    )
    nrd_pen = _run(
        _make_fake_request(
            prompt_len=512,
            num_computed_tokens=256,
            replay_start=0,
            sampling_params=sp_pen,
        )
    )
    assert isinstance(nrd_pen.prefill_token_ids, list)
    assert nrd_pen.prompt_token_ids is not None

    # ThinkingBudgetState (SamplingParams.thinking_token_budget) -> must NOT slice.
    sp_think = SimpleNamespace(
        prompt_logprobs=None,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        bad_words=None,
        thinking_token_budget=128,
        extra_args=None,
        max_tokens=16,
    )
    nrd_think = _run(
        _make_fake_request(
            prompt_len=512,
            num_computed_tokens=256,
            replay_start=0,
            sampling_params=sp_think,
        )
    )
    assert isinstance(nrd_think.prefill_token_ids, list)

    # Injected bad_words_token_ids with empty bad_words must keep full tokens.
    sp_bad_ids = SimpleNamespace(
        prompt_logprobs=None,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        bad_words=[],
        bad_words_token_ids=[[1, 2]],
        thinking_token_budget=None,
        extra_args=None,
        max_tokens=16,
    )
    nrd_bad_ids = _run(
        _make_fake_request(
            prompt_len=512,
            num_computed_tokens=256,
            replay_start=0,
            sampling_params=sp_bad_ids,
        )
    )
    assert isinstance(nrd_bad_ids.prefill_token_ids, list)
    assert nrd_bad_ids.prompt_token_ids is not None

    # GPUWatermarkSampler (vllm_config.watermark_config) -> must NOT slice.
    nrd_wm = _run(
        _make_fake_request(prompt_len=512, num_computed_tokens=256, replay_start=0),
        vllm_config=_make_fake_vllm_config(watermark_config=SimpleNamespace(seed=1)),
    )
    assert isinstance(nrd_wm.prefill_token_ids, list)

    # Global custom V2 LogitsProcessor -> must NOT slice.
    nrd_lp = _run(
        _make_fake_request(prompt_len=512, num_computed_tokens=256, replay_start=0),
        vllm_config=_make_fake_vllm_config(logits_processors=["my.pkg:Proc"]),
    )
    assert isinstance(nrd_lp.prefill_token_ids, list)

    # Cold prompt (num_computed_tokens=0) -> offset=0 -> must NOT slice.
    nrd_cold = _run(
        _make_fake_request(prompt_len=512, num_computed_tokens=0, replay_start=0)
    )
    assert isinstance(nrd_cold.prefill_token_ids, list)
    assert nrd_cold.prompt_token_ids is not None


def test_sliced_prefill_tokens_not_subscriptable():
    """Prefix-state reuse hashes tokens[:prompt_len]; the wrapper cannot do that."""
    sliced = SlicedPrefillTokens(
        tokens=np.arange(8, dtype=np.int32),
        offset=100,
        total_len=108,
    )
    with pytest.raises(TypeError, match="not subscriptable"):
        _ = sliced[:108]


def test_prefix_hit_skips_slicing_for_prefix_state_add_request(monkeypatch):
    """Prefix hit → Scheduler.schedule → prefix_state.add_request keeps full hash.

    Uses real ``scheduler.vllm_config`` (no monkeypatch on prefix-state detection)
    to confirm the scheduler path disables token-tail slicing when PD prefix-state
    reuse is enabled.
    """
    patch_staged_write_opt.register()
    from vllm.v1.core.sched.output import NewRequestData

    from vllm_iluvatar.v1.worker.prefill_state.consumer import ConsumerPrefixState
    from vllm_iluvatar.v1.worker.prefill_state.producer import ProducerPrefixState

    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")

    prompt_len = 131072
    req = _make_fake_request(
        prompt_len=prompt_len,
        num_computed_tokens=126976,
        replay_start=126464,
    )
    full_prompt = list(req.prompt_token_ids)
    expected_hash = hashlib.sha256(
        np.asarray(full_prompt, dtype=np.int32).tobytes()
    ).hexdigest()

    nrd = NewRequestData.from_request(
        req, block_ids=([0, 1],), prefill_token_ids=full_prompt
    )
    sched = _make_fake_scheduler(
        req, vllm_config=_make_fake_vllm_config(prefix_state_reuse=True)
    )
    slice_scheduler_output_new_reqs(sched, SimpleNamespace(scheduled_new_reqs=[nrd]))

    assert isinstance(nrd.prefill_token_ids, list)
    assert nrd.prompt_token_ids == full_prompt
    assert nrd.prompt_len == prompt_len
    assert nrd.prefill_token_ids == full_prompt

    with tempfile.TemporaryDirectory() as tmp:
        src = _StubProducerPrefixState(Path(tmp))
        ProducerPrefixState.add_request(src, 0, nrd)
        assert nrd.req_id in src._src_active
        assert src._src_active[nrd.req_id]["token_sha256"] == expected_hash
        assert src._src_counts["admitted"] == 1

        dst = _StubConsumerPrefixState()
        ConsumerPrefixState.add_request(dst, 0, nrd)
        assert nrd.req_id in dst._p21_states
        assert dst._p21_states[nrd.req_id]["token_sha256"] == expected_hash
        assert dst._p21_states[nrd.req_id]["eligible"] is True


def test_schedule_transform_preserves_signature_and_connector_input():
    from vllm_iluvatar.ilu_patch.general_patches.scheduler.patch_schedule import (
        _compose,
    )

    source = (
        "def schedule(self, throttle_prefills=False):\n"
        "    scheduler_output = self.output(throttle_prefills)\n"
        "    self.build_connector_meta(scheduler_output)\n"
        "    return scheduler_output\n"
    )
    rule = patch_staged_write_opt.SCHEDULE_TRANSFORM
    compiled = _compose(source, (rule,))
    assert _compose(compiled, (rule,)) == compiled
    namespace = {rule.helper_name: rule.helper}
    exec(compiled, namespace)  # noqa: S102
    patch_staged_write_opt.register()
    from vllm.v1.core.sched.output import NewRequestData

    req = _make_fake_request(prompt_len=256, num_computed_tokens=192, replay_start=160)
    sched = _make_fake_scheduler(req, vllm_config=_make_fake_vllm_config())
    seen = []

    def output(throttle):
        seen.append(throttle)
        data = NewRequestData.from_request(
            req, block_ids=([0, 1],), prefill_token_ids=list(req.prompt_token_ids)
        )
        return SimpleNamespace(scheduled_new_reqs=[data])

    def observe(result):
        assert result.scheduled_new_reqs[0].prefill_token_ids == req.prompt_token_ids

    sched.output = output
    sched.build_connector_meta = observe
    schedule = namespace["schedule"]
    for result in (
        schedule(sched),
        schedule(sched, True),
        schedule(sched, throttle_prefills=True),
    ):
        data = result.scheduled_new_reqs[0]
        assert isinstance(data.prefill_token_ids, SlicedPrefillTokens)
        assert data.prompt_token_ids is None
        assert data.prompt_len == 256
    assert seen == [False, True, True]


def test_engram_history_survives_slot_reuse():
    from vllm.v1.core.sched.output import NewRequestData

    req = _make_fake_request(prompt_len=320, num_computed_tokens=240, replay_start=200)
    cfg = _make_fake_vllm_config()
    cfg.model_config.hf_text_config.engram_max_ngram_size = 97
    data = NewRequestData.from_request(
        req, block_ids=([0],), prefill_token_ids=list(req.prompt_token_ids)
    )
    slice_scheduler_output_new_reqs(
        _make_fake_scheduler(req, vllm_config=cfg),
        SimpleNamespace(scheduled_new_reqs=[data]),
    )
    tail = data.prefill_token_ids
    assert isinstance(tail, SlicedPrefillTokens)
    slot = np.full(len(tail), -1, dtype=np.int32)
    slot[tail.offset :] = tail.tokens
    assert slot[200 - 96 : 240].tolist() == req.prompt_token_ids[104:240]


def test_longcat_prefix_hit_keeps_full_tokens_for_ngram_context(monkeypatch):
    """LongCat-Flash-Lite restores N-gram context via prefill_token_ids[lo:ncomp]."""
    from vllm.v1.core.sched.output import NewRequestData

    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")
    req = _make_fake_request(prompt_len=160, num_computed_tokens=128, replay_start=0)
    full_tokens = list(req.prompt_token_ids)
    nrd = NewRequestData.from_request(
        req, block_ids=([0, 1],), prefill_token_ids=full_tokens
    )
    slice_scheduler_output_new_reqs(
        _make_fake_scheduler(
            req,
            vllm_config=_make_fake_vllm_config(
                model_type="longcat_flash",
                architecture="LongcatFlashNgramForCausalLM",
            ),
        ),
        SimpleNamespace(scheduled_new_reqs=[nrd]),
    )

    assert isinstance(nrd.prefill_token_ids, list)
    assert nrd.prefill_token_ids == full_tokens
    assert nrd.prompt_token_ids == full_tokens

    ctx_len = 3
    ncomp = nrd.num_computed_tokens
    toks_src = nrd.prefill_token_ids or nrd.prompt_token_ids
    lo = max(0, ncomp - ctx_len)
    assert list(toks_src[lo:ncomp]) == [125, 126, 127]


def test_non_dsv41_prefix_hit_does_not_slice_tokens(monkeypatch):
    from vllm.v1.core.sched.output import NewRequestData

    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")
    req = _make_fake_request(prompt_len=512, num_computed_tokens=256, replay_start=0)
    nrd = NewRequestData.from_request(
        req, block_ids=([0],), prefill_token_ids=list(req.prompt_token_ids)
    )
    slice_scheduler_output_new_reqs(
        _make_fake_scheduler(
            req, vllm_config=_make_fake_vllm_config(model_type="qwen3")
        ),
        SimpleNamespace(scheduled_new_reqs=[nrd]),
    )
    assert isinstance(nrd.prefill_token_ids, list)
    assert nrd.prompt_token_ids is not None


def test_mrope_text_prefix_hit_does_not_slice_tokens(monkeypatch):
    """M-RoPE models keep full tokens even for text-only prefix hits."""
    from vllm.v1.core.sched.output import NewRequestData

    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")
    req = _make_fake_request(
        prompt_len=160, num_computed_tokens=128, replay_start=0, mm_features=[]
    )
    full_tokens = list(req.prompt_token_ids)
    nrd = NewRequestData.from_request(
        req, block_ids=([0, 1],), prefill_token_ids=full_tokens
    )
    slice_scheduler_output_new_reqs(
        _make_fake_scheduler(req, model_uses_mrope=True),
        SimpleNamespace(scheduled_new_reqs=[nrd]),
    )
    assert isinstance(nrd.prefill_token_ids, list)
    assert nrd.prefill_token_ids == full_tokens
    assert nrd.prompt_token_ids == full_tokens
    converted = torch.tensor(nrd.prefill_token_ids)
    assert tuple(converted.shape) == (160,)


class _StubProducerPrefixState:
    """Minimal stand-in so ProducerPrefixState.add_request can run without NCCL."""

    _src_ready = True

    def __init__(self, result_dir: Path):
        self._admission = 0
        self._src_generations = {}
        self._src_lock = threading.Lock()
        self._src_free = deque()
        self._src_nonce = "test-nonce"
        self._src_engine = "test-engine"
        self._src_active = {}
        self._src_counts = dict(admitted=0, full=0, partial=0, capacity=0, aborted=0)
        self._src_result = result_dir
        self._src_rank = 0

    request_eligible = staticmethod(PrefixRuntime.request_eligible)

    def initial_blocks(self, request):
        return []

    def _scalar(self, state):
        return {
            "id": state["id"],
            "N": state["N"],
            "token_sha256": state["token_sha256"],
        }


class _StubConsumerPrefixState:
    """Minimal stand-in so ConsumerPrefixState.add_request can hash tokens."""

    def __init__(self):
        self._p21_generation = {}
        self._p21_lock = threading.Lock()
        self._p21_states = {}
        self._p21_packets = {}
        self._p21_wake = threading.Event()

    request_eligible = staticmethod(PrefixRuntime.request_eligible)

    def initial_blocks(self, request):
        return []
