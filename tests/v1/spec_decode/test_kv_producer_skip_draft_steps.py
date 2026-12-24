# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for pure kv_producer draft-step skipping in AutoRegressiveSpeculator."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import (
    speculator as sp_mod,
)


def _kv_vllm_config(*, is_producer: bool, is_consumer: bool):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=is_producer,
            is_kv_consumer=is_consumer,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )


@pytest.mark.parametrize(
    "kv_cfg,env_val,expected",
    [
        (SimpleNamespace(is_kv_producer=True, is_kv_consumer=False), "1", True),
        (SimpleNamespace(is_kv_producer=True, is_kv_consumer=False), "0", False),
        (SimpleNamespace(is_kv_producer=False, is_kv_consumer=True), "1", False),
        (SimpleNamespace(is_kv_producer=True, is_kv_consumer=True), "1", False),
        (SimpleNamespace(is_kv_producer=False, is_kv_consumer=False), "1", False),
        (None, "1", False),
    ],
)
def test_should_skip_kv_producer_draft_steps_predicate(
    monkeypatch, kv_cfg, env_val, expected
):
    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", env_val)
    sp = SimpleNamespace(vllm_config=SimpleNamespace(kv_transfer_config=kv_cfg))
    assert sp_mod._should_skip_kv_producer_draft_steps(sp) is expected


def test_make_init_allocates_producer_dummy_draft_token():
    def orig_init(self, vllm_config, device):
        self.max_num_reqs = 8
        self.hidden_size = 16
        self.dtype = torch.bfloat16
        self.draft_model_config = SimpleNamespace(get_hidden_size=lambda: 16)
        self.draft_tokens = torch.empty((8, 5), dtype=torch.int64, device=device)

    sp = SimpleNamespace()
    sp_mod.make_init(orig_init)(sp, None, torch.device("cpu"))
    assert sp._producer_dummy_draft_token.shape == (8,)
    assert sp._producer_dummy_draft_token.dtype == torch.int64
    assert torch.count_nonzero(sp._producer_dummy_draft_token) == 0


def test_pure_kv_producer_runs_step0_prefill_and_skips_draft_sampling_and_decode(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", "1")
    monkeypatch.setattr(sp_mod, "is_ivcore11", lambda: True)

    events: list[str] = []

    class FakeSpeculator:
        def __init__(self):
            self.vllm_config = _kv_vllm_config(is_producer=True, is_consumer=False)
            self.max_num_reqs = 6
            self.num_speculative_steps = 5
            self.draft_tokens = torch.full((6, 5), 99, dtype=torch.int32)
            self._producer_dummy_draft_token = torch.zeros(6, dtype=torch.int32)
            self.prefill_cudagraph_manager = SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.NONE
            )

        def sample_draft(self, hidden, *args, **kwargs):
            events.append("real_sample_draft")
            return torch.full((hidden.shape[0],), 7, dtype=torch.int32)

        def on_prefill_end(self, num_reqs):
            events.append(f"on_prefill_end:steps={self.num_speculative_steps}")

        def _multi_step_decode(self, num_reqs):
            events.append(f"multi_step_decode:{num_reqs}")

        def propose(self, input_batch):
            n = input_batch.num_reqs
            events.append(f"run_model_step0:{n}")
            hidden = torch.zeros((n, 4))
            self.draft_tokens[:n, 0] = self.sample_draft(hidden)
            self.on_prefill_end(n)
            if self.num_speculative_steps == 1:
                return self.draft_tokens[:n, :1]
            self._multi_step_decode(n)
            return self.draft_tokens[:n]

    sp = FakeSpeculator()
    wrapped = sp_mod.make_propose(FakeSpeculator.propose)
    out = wrapped(sp, SimpleNamespace(num_reqs=3))

    assert events == ["run_model_step0:3", "on_prefill_end:steps=1"]
    assert sp.num_speculative_steps == 5
    assert "sample_draft" not in sp.__dict__
    assert out.shape == (3, 5)
    assert out.tolist() == [[0, 0, 0, 0, 0]] * 3
    # Untouched rows beyond num_reqs remain intact.
    assert sp.draft_tokens[3:].tolist() == [[99, 99, 99, 99, 99]] * 3


def test_pure_kv_producer_restores_state_on_exception(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", "1")

    orig_sample = lambda hidden, *a, **kw: torch.ones(
        hidden.shape[0], dtype=torch.int32
    )
    sp = SimpleNamespace(
        vllm_config=_kv_vllm_config(is_producer=True, is_consumer=False),
        max_num_reqs=4,
        num_speculative_steps=5,
        draft_tokens=torch.zeros((4, 5), dtype=torch.int32),
        prefill_cudagraph_manager=None,
        sample_draft=orig_sample,
    )

    def failing_propose(self, input_batch):
        assert self.num_speculative_steps == 1
        assert self.sample_draft is not orig_sample
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        sp_mod.make_propose(failing_propose)(sp, SimpleNamespace(num_reqs=2))

    assert sp.num_speculative_steps == 5
    assert sp.sample_draft is orig_sample


def test_pure_kv_producer_fullgraph_option_b_skips_real_sample_draft(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", "1")
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "0")
    monkeypatch.setattr(sp_mod, "is_ivcore11", lambda: True)

    calls: list[str] = []

    def replay(desc):
        calls.append(f"replay:{desc.num_reqs}")

    def real_sample(*args, **kwargs):
        calls.append("real_sample_draft")
        return torch.tensor([5, 6], dtype=torch.int32)

    mgr = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL, run_fullgraph=replay)
    sp = SimpleNamespace(
        vllm_config=_kv_vllm_config(is_producer=True, is_consumer=False),
        max_num_reqs=4,
        num_speculative_steps=5,
        draft_tokens=torch.full((4, 5), 42, dtype=torch.int32),
        _cg_out_last_hidden=torch.zeros((4, 2)),
        sample_src_positions=torch.zeros(4, dtype=torch.long),
        idx_mapping=torch.arange(4),
        temperature=None,
        seeds=None,
        current_draft_step=None,
        draft_logits=None,
        prefill_cudagraph_manager=mgr,
        sample_draft=real_sample,
    )

    def orig_propose(self, input_batch):
        self.prefill_cudagraph_manager.run_fullgraph(SimpleNamespace(num_reqs=4))
        if self.num_speculative_steps == 1:
            return self.draft_tokens[: input_batch.num_reqs, :1]
        calls.append("multi_step_decode")
        return self.draft_tokens[: input_batch.num_reqs]

    out = sp_mod.make_propose(orig_propose)(sp, SimpleNamespace(num_reqs=2))
    assert calls == ["replay:4"]
    assert mgr.run_fullgraph is replay
    assert sp.sample_draft is real_sample
    assert sp.num_speculative_steps == 5
    assert out.shape == (2, 5)
    assert out.tolist() == [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]


@pytest.mark.parametrize(
    "is_producer,is_consumer,env_val",
    [
        (False, True, "1"),
        (True, True, "1"),
        (True, False, "0"),
    ],
)
def test_non_producer_or_env_disabled_runs_full_draft_steps(
    monkeypatch, is_producer, is_consumer, env_val
):
    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", env_val)

    calls: list[str] = []
    sp = SimpleNamespace(
        vllm_config=_kv_vllm_config(is_producer=is_producer, is_consumer=is_consumer),
        max_num_reqs=4,
        num_speculative_steps=5,
        draft_tokens=torch.zeros((4, 5), dtype=torch.int32),
        prefill_cudagraph_manager=None,
        sample_draft=lambda h, *a, **kw: (
            calls.append("sample_draft")
            or torch.full((h.shape[0],), 11, dtype=torch.int32)
        ),
    )

    def orig_propose(self, input_batch):
        n = input_batch.num_reqs
        self.draft_tokens[:n, 0] = self.sample_draft(torch.zeros((n, 2)))
        if self.num_speculative_steps == 1:
            return self.draft_tokens[:n, :1]
        calls.append(f"multi_step:{self.num_speculative_steps}")
        self.draft_tokens[:n, 1:] = 22
        return self.draft_tokens[:n]

    out = sp_mod.make_propose(orig_propose)(sp, SimpleNamespace(num_reqs=2))
    assert calls == ["sample_draft", "multi_step:5"]
    assert out.tolist() == [[11, 22, 22, 22, 22], [11, 22, 22, 22, 22]]


def test_patch_autoregressive_speculator_signatures_remain_strictly_valid():
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        AutoRegressiveSpeculator,
    )

    from vllm_iluvatar.ilu_util.signature import validate_patch_signatures

    orig_init = AutoRegressiveSpeculator.__init__
    orig_capture = AutoRegressiveSpeculator.capture
    orig_propose = AutoRegressiveSpeculator.propose
    orig_msd = AutoRegressiveSpeculator._multi_step_decode
    orig_init_cg = AutoRegressiveSpeculator.init_cudagraph_manager

    validate_patch_signatures(
        AutoRegressiveSpeculator,
        SimpleNamespace(
            __init__=sp_mod.make_init(orig_init),
            capture=sp_mod.make_capture_eager(sp_mod.make_capture(orig_capture)),
            propose=sp_mod.make_propose(orig_propose),
            _multi_step_decode=sp_mod.make_multi_step_decode(orig_msd),
            init_cudagraph_manager=sp_mod.make_init_cudagraph_manager(orig_init_cg),
        ),
        [
            "__init__",
            "capture",
            "propose",
            "_multi_step_decode",
            "init_cudagraph_manager",
        ],
        strict=True,
    )
