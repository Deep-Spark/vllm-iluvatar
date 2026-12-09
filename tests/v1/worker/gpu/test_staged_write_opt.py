# SPDX-License-Identifier: Apache-2.0
"""Unit tests for persistent UVA StagedWriteTensor/FusedStagedWriter and
prefix-cached NewRequestData token slicing."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_iluvatar.ilu_patch.general_patches import patch_staged_write_opt
from vllm_iluvatar.v1.worker.gpu.staged_write_opt import SlicedPrefillTokens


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
            logits_processors=None,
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA / Corex GPU")
def test_staged_write_tensor_and_fused_writer_on_gpu(monkeypatch):
    patch_staged_write_opt.register()
    from vllm.v1.worker.gpu.buffer_utils import FusedStagedWriter, StagedWriteTensor

    device = torch.device("cuda:0")
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "1")

    # 1. StagedWriteTensor with uva_instead_of_gpu=False -> persistent UVA pool.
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
    t0 = StagedWriteTensor((2, 64), dtype=torch.int32, device=device)
    t1 = StagedWriteTensor((2, 64), dtype=torch.int32, device=device)
    t0.stage_write(0, 4, [11, 12, 13, 14])
    t1.stage_write(1, 8, np.array([21, 22, 23], dtype=np.int32))
    ptrs = torch.tensor(
        [t0.gpu.data_ptr(), t1.gpu.data_ptr()], dtype=torch.int64, device=device
    )
    strides = torch.tensor(
        [t0.gpu.stride(0), t1.gpu.stride(0)], dtype=torch.int64, device=device
    )
    writer = FusedStagedWriter(device=device, max_writes=16)
    assert writer.contents_pool is not None
    writer.apply([t0, t1], ptrs, strides)
    torch.cuda.synchronize()

    assert t0.gpu.cpu()[0, 4:8].tolist() == [11, 12, 13, 14]
    assert t1.gpu.cpu()[1, 8:11].tolist() == [21, 22, 23]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA / Corex GPU")
def test_new_request_data_prefix_slicing_pickle_and_request_state(monkeypatch):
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
    device = torch.device("cuda:0")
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

    # Disabled via env toggle.
    monkeypatch.setenv("VLLM_ILU_V41_STAGED_WRITE_OPT", "0")
    req = _make_fake_request(prompt_len=512, num_computed_tokens=256, replay_start=0)
    nrd = NewRequestData.from_request(
        req, block_ids=([0],), prefill_token_ids=req.prompt_token_ids
    )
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
        logits_processors=None,
        extra_args=None,
        max_tokens=16,
    )
    req_pen = _make_fake_request(
        prompt_len=512, num_computed_tokens=256, replay_start=0, sampling_params=sp_pen
    )
    nrd_pen = NewRequestData.from_request(
        req_pen, block_ids=([0],), prefill_token_ids=req_pen.prompt_token_ids
    )
    assert isinstance(nrd_pen.prefill_token_ids, list)
    assert nrd_pen.prompt_token_ids is not None

    # Cold prompt (num_computed_tokens=0) -> offset=0 -> must NOT slice.
    req_cold = _make_fake_request(prompt_len=512, num_computed_tokens=0, replay_start=0)
    nrd_cold = NewRequestData.from_request(
        req_cold, block_ids=([0],), prefill_token_ids=req_cold.prompt_token_ids
    )
    assert isinstance(nrd_cold.prefill_token_ids, list)
    assert nrd_cold.prompt_token_ids is not None
