# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for pure kv_producer draft-step skipping in AutoRegressiveSpeculator."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.remote_decode import (
    compute_batch_all_remote_decode,
    discard_request_remote_decode,
    extract_all_remote_decode_from_metadata,
    record_request_remote_decode,
    request_skips_local_decode,
)
from vllm_iluvatar.v1.worker.gpu.spec_decode.autoregressive import (
    speculator as sp_mod,
)


def _kv_vllm_config(
    *,
    is_producer: bool,
    is_consumer: bool,
    dp_size: int = 1,
    kv_connector: str | None = "IluNixlPushConnector",
    kv_connector_extra_config: dict | None = None,
):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=is_producer,
            is_kv_consumer=is_consumer,
            kv_connector=kv_connector,
            kv_connector_extra_config=kv_connector_extra_config or {},
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=dp_size,
        ),
    )


def _bind_remote_meta(monkeypatch, meta):
    monkeypatch.setattr(sp_mod, "_current_kv_connector_metadata", lambda: meta)


@pytest.mark.parametrize(
    "kv_cfg,env_val,expected",
    [
        (
            SimpleNamespace(
                is_kv_producer=True,
                is_kv_consumer=False,
                kv_connector="IluNixlPushConnector",
            ),
            "1",
            True,
        ),
        (
            SimpleNamespace(
                is_kv_producer=True,
                is_kv_consumer=False,
                kv_connector="IluNixlConnector",
            ),
            "1",
            True,
        ),
        (
            SimpleNamespace(
                is_kv_producer=True,
                is_kv_consumer=False,
                kv_connector="MultiConnector",
                kv_connector_extra_config={
                    "connectors": [
                        {"kv_connector": "IluMooncakeStoreConnector"},
                        {"kv_connector": "IluNixlPushConnector"},
                    ]
                },
            ),
            "1",
            True,
        ),
        (
            SimpleNamespace(
                is_kv_producer=True,
                is_kv_consumer=False,
                kv_connector="NixlConnector",
            ),
            "1",
            False,
        ),
        (
            SimpleNamespace(
                is_kv_producer=True,
                is_kv_consumer=False,
                kv_connector="IluMooncakeStoreConnector",
            ),
            "1",
            False,
        ),
        (
            SimpleNamespace(
                is_kv_producer=True,
                is_kv_consumer=False,
                kv_connector=None,
            ),
            "1",
            False,
        ),
        (
            SimpleNamespace(
                is_kv_producer=True,
                is_kv_consumer=False,
                kv_connector="IluNixlPushConnector",
            ),
            "0",
            False,
        ),
        (
            SimpleNamespace(
                is_kv_producer=False,
                is_kv_consumer=True,
                kv_connector="IluNixlPushConnector",
            ),
            "1",
            False,
        ),
        (
            SimpleNamespace(
                is_kv_producer=True,
                is_kv_consumer=True,
                kv_connector="IluNixlPushConnector",
            ),
            "1",
            False,
        ),
        (
            SimpleNamespace(
                is_kv_producer=False,
                is_kv_consumer=False,
                kv_connector="IluNixlPushConnector",
            ),
            "1",
            False,
        ),
        (None, "1", False),
    ],
)
def test_should_skip_kv_producer_draft_steps_predicate(
    monkeypatch, kv_cfg, env_val, expected
):
    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", env_val)
    monkeypatch.setattr(sp_mod, "_get_active_kv_connector", lambda: None)
    sp = SimpleNamespace(vllm_config=SimpleNamespace(kv_transfer_config=kv_cfg))
    assert sp_mod._should_skip_kv_producer_draft_steps(sp) is expected


def test_connector_capability_live_object_and_class_declarations(monkeypatch):
    """Verify IluNixlPush / IluNixl declare static capability and MultiConnector unwraps it."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.connector import (
        IluNixlConnector,
        IluNixlPullConnector,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.connector import (
        IluNixlPushConnector,
    )

    assert IluNixlPushConnector.supports_batch_remote_decode_metadata is True
    assert IluNixlConnector.supports_batch_remote_decode_metadata is True
    assert IluNixlPullConnector.supports_batch_remote_decode_metadata is True

    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", "1")
    sp = SimpleNamespace(
        vllm_config=_kv_vllm_config(
            is_producer=True, is_consumer=False, kv_connector="NixlConnector"
        )
    )
    # Live MultiConnector wrapping an integrated child -> True.
    live_multi = SimpleNamespace(
        _connectors=[
            SimpleNamespace(),
            object.__new__(IluNixlPushConnector),
        ]
    )
    monkeypatch.setattr(sp_mod, "_get_active_kv_connector", lambda: live_multi)
    assert sp_mod._should_skip_kv_producer_draft_steps(sp) is True

    # Live un-integrated connector overrides config -> False.
    sp_push_cfg = SimpleNamespace(
        vllm_config=_kv_vllm_config(
            is_producer=True, is_consumer=False, kv_connector="IluNixlPushConnector"
        )
    )
    monkeypatch.setattr(sp_mod, "_get_active_kv_connector", lambda: SimpleNamespace())
    assert sp_mod._should_skip_kv_producer_draft_steps(sp_push_cfg) is False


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
    _bind_remote_meta(monkeypatch, SimpleNamespace(all_remote_decode=True))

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
    _bind_remote_meta(monkeypatch, SimpleNamespace(all_remote_decode=True))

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
    _bind_remote_meta(monkeypatch, SimpleNamespace(all_remote_decode=True))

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
    _bind_remote_meta(monkeypatch, SimpleNamespace(all_remote_decode=True))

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


def test_remote_decode_batch_gating_pure_remote_chunked_local_and_mixed(monkeypatch):
    """Verify #106969: pure remote (incl. chunked + draft_logits), pure local, mixed, and unknown metadata."""
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorMetadata,
    )

    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", "1")
    tracker: set[str] = set()
    req_remote = SimpleNamespace(
        request_id="req-remote",
        max_tokens=1,
        kv_transfer_params={"do_remote_decode": True},
    )
    req_local = SimpleNamespace(
        request_id="req-local",
        max_tokens=16,
        kv_transfer_params=None,
    )
    req_local_false = SimpleNamespace(
        request_id="req-local-false",
        max_tokens=16,
        kv_transfer_params={"do_remote_decode": False},
    )
    record_request_remote_decode(tracker, req_remote)
    record_request_remote_decode(tracker, req_local)
    record_request_remote_decode(tracker, req_local_false)

    def _make_probabilistic_spec():
        events: list[str] = []

        class ProbSpec:
            def __init__(self):
                self.vllm_config = _kv_vllm_config(is_producer=True, is_consumer=False)
                self.max_num_reqs = 4
                self.num_speculative_steps = 3
                self.draft_tokens = torch.zeros((4, 3), dtype=torch.int32)
                self.draft_logits = torch.zeros((4, 3, 2), dtype=torch.float32)
                self.prefill_cudagraph_manager = SimpleNamespace(
                    cudagraph_mode=CUDAGraphMode.NONE
                )

            def sample_draft(self, hidden, step=0):
                events.append(f"sample_draft:{step}")
                n = hidden.shape[0]
                self.draft_logits[:n, step] = torch.tensor([-2.0, 2.0])
                return torch.full((n,), 1, dtype=torch.int32)

            def propose(self, input_batch):
                n = input_batch.num_reqs
                events.append(f"step0_model:{n}")
                self.draft_tokens[:n, 0] = self.sample_draft(torch.zeros((n, 2)), 0)
                for step in range(1, self.num_speculative_steps):
                    self.draft_tokens[:n, step] = self.sample_draft(
                        torch.zeros((n, 2)), step
                    )
                return self.draft_tokens[:n]

        return ProbSpec(), events

    # 1. Pure remote chunked prefill (Chunk 1 new + Chunk 2 cached) wrapped in
    #    MultiKVConnectorMetadata alongside a cache connector with no flag.
    #    Even with probabilistic draft_logits allocated, skipping is safe.
    chunk1_out = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req-remote")],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"req-remote": 4096},
        finished_req_ids=set(),
    )
    assert compute_batch_all_remote_decode(tracker, chunk1_out) is True
    chunk2_out = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["req-remote"]),
        num_scheduled_tokens={"req-remote": 1024},
        finished_req_ids=set(),
    )
    chunk2_all_remote = compute_batch_all_remote_decode(tracker, chunk2_out)
    assert chunk2_all_remote is True
    multi_meta = MultiKVConnectorMetadata(
        metadata=(
            SimpleNamespace(),
            SimpleNamespace(all_remote_decode=chunk2_all_remote),
        )
    )
    assert extract_all_remote_decode_from_metadata(multi_meta) is True
    _bind_remote_meta(monkeypatch, multi_meta)

    sp_remote, ev_remote = _make_probabilistic_spec()
    out_remote = sp_mod.make_propose(type(sp_remote).propose)(
        sp_remote, SimpleNamespace(num_reqs=1)
    )
    assert ev_remote == ["step0_model:1"]
    assert out_remote.tolist() == [[0, 0, 0]]
    assert sp_remote.draft_logits[0].tolist() == [[0.0, 0.0]] * 3

    # 2. Pure local request: MUST execute full sample_draft and write draft_logits
    #    so next-step rejection sampling sees consistent (token=1, logits=[-2, 2]).
    local_out = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req-local")],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"req-local": 16},
        finished_req_ids=set(),
    )
    local_flag = compute_batch_all_remote_decode(tracker, local_out)
    assert local_flag is False
    _bind_remote_meta(monkeypatch, SimpleNamespace(all_remote_decode=local_flag))

    sp_local, ev_local = _make_probabilistic_spec()
    out_local = sp_mod.make_propose(type(sp_local).propose)(
        sp_local, SimpleNamespace(num_reqs=1)
    )
    assert ev_local == [
        "step0_model:1",
        "sample_draft:0",
        "sample_draft:1",
        "sample_draft:2",
    ]
    assert out_local.tolist() == [[1, 1, 1]]
    assert sp_local.draft_logits[0].tolist() == [[-2.0, 2.0]] * 3

    # 3. Mixed batch (remote + local): MUST run full path so local req gets real
    #    draft_tokens and matching draft_logits.
    mixed_out = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req-local-false")],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["req-remote"]),
        num_scheduled_tokens={"req-remote": 1024, "req-local-false": 32},
        finished_req_ids=set(),
    )
    mixed_flag = compute_batch_all_remote_decode(tracker, mixed_out)
    assert mixed_flag is False
    _bind_remote_meta(
        monkeypatch,
        MultiKVConnectorMetadata(
            metadata=(SimpleNamespace(), SimpleNamespace(all_remote_decode=mixed_flag))
        ),
    )

    sp_mixed, ev_mixed = _make_probabilistic_spec()
    out_mixed = sp_mod.make_propose(type(sp_mixed).propose)(
        sp_mixed, SimpleNamespace(num_reqs=2)
    )
    assert ev_mixed == [
        "step0_model:2",
        "sample_draft:0",
        "sample_draft:1",
        "sample_draft:2",
    ]
    assert out_mixed.tolist() == [[1, 1, 1], [1, 1, 1]]
    assert sp_mixed.draft_logits[:2].tolist() == [[[-2.0, 2.0]] * 3] * 2

    # 4. Unknown connector metadata (no all_remote_decode field) or None -> fail closed.
    for unknown_meta in (
        None,
        SimpleNamespace(),
        MultiKVConnectorMetadata(metadata=(SimpleNamespace(),)),
    ):
        _bind_remote_meta(monkeypatch, unknown_meta)
        sp_unk, ev_unk = _make_probabilistic_spec()
        out_unk = sp_mod.make_propose(type(sp_unk).propose)(
            sp_unk, SimpleNamespace(num_reqs=1)
        )
        assert ev_unk == [
            "step0_model:1",
            "sample_draft:0",
            "sample_draft:1",
            "sample_draft:2",
        ]
        assert out_unk.tolist() == [[1, 1, 1]]

    # 5. Tracker cleanup on finished_req_ids / discard_request_remote_decode.
    empty_finish = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={},
        finished_req_ids={"req-remote"},
    )
    assert compute_batch_all_remote_decode(tracker, empty_finish) is False
    assert "req-remote" not in tracker
    record_request_remote_decode(tracker, req_remote)
    discard_request_remote_decode(tracker, req_remote)
    assert "req-remote" not in tracker


def test_real_request_max_tokens_and_truncation_guard_with_check_stop(monkeypatch):
    """Verify #107567 (P1): do_remote_decode=True only skips drafts when effective max_tokens <= 1.

    Uses real vLLM Request, SamplingParams, NixlBaseConnectorScheduler._truncate_request_for_prefill,
    IluNixlPushBaseConnectorScheduler, and check_stop with a probabilistic draft sampler.
    """
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.utils import check_stop
    from vllm.v1.request import Request

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_scheduler import (
        IluNixlPushBaseConnectorScheduler,
    )

    def _make_push_base_sched(*, has_mamba: bool, lookahead: int):
        sched = object.__new__(IluNixlPushBaseConnectorScheduler)
        sched._has_mamba = has_mamba
        sched._spec_lookahead = lookahead
        sched._reqs_need_recv = {}
        sched._remote_block_starts = {}
        sched._reqs_in_batch = set()
        sched._reqs_not_processed = set()
        sched._reqs_need_send = {}
        sched._heartbeat_by_engine = {}
        sched._last_heartbeat_time = 0.0
        sched._heartbeat_interval = 60.0
        sched.use_host_buffer = False
        sched.prefix_state = None
        sched._prefill_backoff = lambda: 1 if has_mamba else 0
        return sched

    def _make_real_req(req_id: str, prompt_len: int, max_tokens: int) -> Request:
        req = Request(
            request_id=req_id,
            prompt_token_ids=list(range(10, 10 + prompt_len)),
            sampling_params=SamplingParams(
                temperature=1.0,
                max_tokens=max_tokens,
                extra_args={"kv_transfer_params": {"do_remote_decode": True}},
            ),
            pooling_params=None,
        )
        req.kv_transfer_params = {"do_remote_decode": True}
        return req

    def _run_prob_propose(meta, env_val: str):
        monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", env_val)
        monkeypatch.setattr(sp_mod, "_get_active_kv_connector", lambda: None)
        _bind_remote_meta(monkeypatch, meta)

        class ProbSpec:
            def __init__(self):
                self.vllm_config = _kv_vllm_config(is_producer=True, is_consumer=False)
                self.max_num_reqs = 4
                self.num_speculative_steps = 3
                self.draft_tokens = torch.zeros((4, 3), dtype=torch.int32)
                self.draft_logits = torch.zeros((4, 3, 2), dtype=torch.float32)
                self.prefill_cudagraph_manager = SimpleNamespace(
                    cudagraph_mode=CUDAGraphMode.NONE
                )

            def sample_draft(self, hidden, step=0):
                n = hidden.shape[0]
                self.draft_logits[:n, step] = torch.tensor([-2.0, 2.0])
                return torch.full((n,), 1, dtype=torch.int32)

            def propose(self, input_batch):
                n = input_batch.num_reqs
                self.draft_tokens[:n, 0] = self.sample_draft(torch.zeros((n, 2)), 0)
                for step in range(1, self.num_speculative_steps):
                    self.draft_tokens[:n, step] = self.sample_draft(
                        torch.zeros((n, 2)), step
                    )
                return self.draft_tokens[:n]

        sp = ProbSpec()
        out = sp_mod.make_propose(ProbSpec.propose)(sp, SimpleNamespace(num_reqs=1))
        return out[0].tolist(), sp.draft_logits[0, 0].tolist()

    # Counterexample 1: non-Mamba single-module MTP (backoff=0), 6 prompt tokens,
    # do_remote_decode=True + max_tokens=3 -> truncation is a no-op, check_stop=False
    # after token 1, so P continues locally and MUST retain real drafts & draft_logits.
    sched_non_mamba = _make_push_base_sched(has_mamba=False, lookahead=1)
    req_ce1 = _make_real_req("ce-non-mamba", prompt_len=6, max_tokens=3)
    sched_non_mamba.on_new_request(req_ce1)
    assert req_ce1.max_tokens == 3
    step_out_ce1 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="ce-non-mamba")],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"ce-non-mamba": 6},
        finished_req_ids=set(),
    )
    meta_ce1 = sched_non_mamba.build_connector_meta(step_out_ce1)
    assert meta_ce1.all_remote_decode is False
    # Allocation & cached continuation must also keep all_remote_decode=False.
    sched_non_mamba._record_remote_decode(req_ce1)
    meta_ce1_cont = sched_non_mamba.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=["ce-non-mamba"]),
            num_scheduled_tokens={"ce-non-mamba": 1},
            finished_req_ids=set(),
        )
    )
    assert meta_ce1_cont.all_remote_decode is False
    assert _run_prob_propose(meta_ce1, "1") == _run_prob_propose(meta_ce1, "0")
    assert _run_prob_propose(meta_ce1, "1") == ([1, 1, 1], [-2.0, 2.0])
    req_ce1.append_output_token_ids(42)
    assert check_stop(req_ce1, max_model_len=1024) is False

    # Counterexample 2: Mamba (backoff=1) with prompt_len == backoff == 1,
    # do_remote_decode=True + max_tokens=3 -> truncation does not clamp max_tokens.
    sched_mamba = _make_push_base_sched(has_mamba=True, lookahead=1)
    req_ce2 = _make_real_req("ce-mamba-len1", prompt_len=1, max_tokens=3)
    sched_mamba.on_new_request(req_ce2)
    assert req_ce2.max_tokens == 3
    meta_ce2 = sched_mamba.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="ce-mamba-len1")],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            num_scheduled_tokens={"ce-mamba-len1": 1},
            finished_req_ids=set(),
        )
    )
    assert meta_ce2.all_remote_decode is False
    assert _run_prob_propose(meta_ce2, "1") == ([1, 1, 1], [-2.0, 2.0])
    req_ce2.append_output_token_ids(42)
    assert check_stop(req_ce2, max_model_len=1024) is False

    # Counterexample 3: missing/unclear max_tokens fails closed.
    assert (
        request_skips_local_decode(
            SimpleNamespace(
                request_id="unclear",
                max_tokens=None,
                kv_transfer_params={"do_remote_decode": True},
            )
        )
        is False
    )

    # Positive case 1: proxy-clamped max_tokens=1 on non-Mamba -> safe to skip
    # and check_stop is strictly True after the first token.
    req_pos1 = _make_real_req("pos-max1", prompt_len=6, max_tokens=1)
    sched_non_mamba.on_new_request(req_pos1)
    meta_pos1 = sched_non_mamba.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="pos-max1")],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            num_scheduled_tokens={"pos-max1": 6},
            finished_req_ids=set(),
        )
    )
    assert meta_pos1.all_remote_decode is True
    assert _run_prob_propose(meta_pos1, "1") == ([0, 0, 0], [0.0, 0.0])
    req_pos1.append_output_token_ids(42)
    assert check_stop(req_pos1, max_model_len=1024) is True

    # Positive case 2: Mamba (backoff=1) with prompt_len=6 > backoff, initial
    # max_tokens=3 -> _truncate_request_for_prefill clamps req.max_tokens = 1
    # BEFORE _record_remote_decode runs, so skipping is enabled and check_stop=True.
    req_pos2 = _make_real_req("pos-mamba-trunc", prompt_len=6, max_tokens=3)
    sched_mamba.on_new_request(req_pos2)
    assert req_pos2.num_prompt_tokens == 5
    assert req_pos2.max_tokens == 1
    meta_pos2 = sched_mamba.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="pos-mamba-trunc")],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            num_scheduled_tokens={"pos-mamba-trunc": 5},
            finished_req_ids=set(),
        )
    )
    assert meta_pos2.all_remote_decode is True
    assert _run_prob_propose(meta_pos2, "1") == ([0, 0, 0], [0.0, 0.0])
    req_pos2.append_output_token_ids(42)
    assert check_stop(req_pos2, max_model_len=1024) is True


def test_cross_dp_rank_branch_consistency_for_producer_skip(monkeypatch):
    """When dp_size > 1, integrated producers sync via CPU all_reduce; un-integrated do 0 comms."""
    import torch.distributed as dist
    from vllm.distributed import parallel_state
    from vllm.v1.worker import dp_utils

    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", "1")
    monkeypatch.setattr(sp_mod, "_get_active_kv_connector", lambda: None)
    sp = SimpleNamespace(
        vllm_config=_kv_vllm_config(
            is_producer=True,
            is_consumer=False,
            dp_size=2,
            kv_connector="IluNixlPushConnector",
        )
    )

    def _run_two_ranks(rank0_meta, rank0_dummy, rank1_meta, rank1_dummy):
        votes: list[torch.Tensor] = []

        def collect_vote(meta, dummy):
            _bind_remote_meta(monkeypatch, meta)
            # Capture local vote before sum reduction.
            captured: dict[str, torch.Tensor] = {}

            def fake_all_reduce(tensor, op=None, group=None):
                captured["v"] = tensor.clone()

            monkeypatch.setattr(dist, "is_initialized", lambda: True)
            monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
            monkeypatch.setattr(dp_utils, "should_skip_dp_coordination", lambda: False)
            monkeypatch.setattr(
                parallel_state,
                "get_dp_group",
                lambda: SimpleNamespace(cpu_group=object()),
            )
            sp_mod._batch_all_remote_decode(sp, dummy_run=dummy, is_profile=False)
            votes.append(captured["v"])

        collect_vote(rank0_meta, rank0_dummy)
        collect_vote(rank1_meta, rank1_dummy)
        reduced = votes[0] + votes[1]

        results = []
        for meta, dummy in ((rank0_meta, rank0_dummy), (rank1_meta, rank1_dummy)):
            _bind_remote_meta(monkeypatch, meta)

            def apply_reduced(tensor, op=None, group=None):
                tensor.copy_(reduced)

            monkeypatch.setattr(dist, "all_reduce", apply_reduced)
            results.append(
                sp_mod._should_skip_kv_producer_draft_steps_for_batch(
                    sp, dummy_run=dummy, is_profile=False
                )
            )
        return results

    remote_meta = SimpleNamespace(all_remote_decode=True)
    local_meta = SimpleNamespace(all_remote_decode=False)

    # DP0 remote + DP1 local -> BOTH fall back to full path (False, False).
    assert _run_two_ranks(remote_meta, False, local_meta, False) == [False, False]
    # DP0 remote + DP1 idle dummy -> BOTH skip cleanly (True, True).
    assert _run_two_ranks(remote_meta, False, None, True) == [True, True]
    # Both idle dummy (warmup) -> BOTH run full path (False, False).
    assert _run_two_ranks(None, True, None, True) == [False, False]
    # DP coordination unavailable -> fail closed (False).
    _bind_remote_meta(monkeypatch, remote_meta)
    monkeypatch.setattr(dp_utils, "should_skip_dp_coordination", lambda: True)
    assert (
        sp_mod._should_skip_kv_producer_draft_steps_for_batch(
            sp, dummy_run=False, is_profile=False
        )
        is False
    )

    # #107569 (P2): Un-integrated connector (e.g. NixlConnector / Mooncake / None)
    # on DP>1 pure producer MUST incur ZERO dist.all_reduce calls.
    all_reduce_calls = 0

    def counting_all_reduce(tensor, op=None, group=None):
        nonlocal all_reduce_calls
        all_reduce_calls += 1

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", counting_all_reduce)
    monkeypatch.setattr(dp_utils, "should_skip_dp_coordination", lambda: False)
    monkeypatch.setattr(
        parallel_state,
        "get_dp_group",
        lambda: SimpleNamespace(cpu_group=object()),
    )
    _bind_remote_meta(monkeypatch, None)
    for unintegrated in ("NixlConnector", "IluMooncakeStoreConnector", None):
        sp_unint = SimpleNamespace(
            vllm_config=_kv_vllm_config(
                is_producer=True,
                is_consumer=False,
                dp_size=2,
                kv_connector=unintegrated,
            )
        )
        assert (
            sp_mod._should_skip_kv_producer_draft_steps_for_batch(
                sp_unint, dummy_run=False, is_profile=False
            )
            is False
        )
        assert (
            sp_mod._should_skip_kv_producer_draft_steps_for_batch(
                sp_unint, dummy_run=True, is_profile=False
            )
            is False
        )
    assert all_reduce_calls == 0


def test_make_capture_keeps_step0_decoupled_for_local_fallback_and_remote_skip(
    monkeypatch,
):
    """Verify #107568 (P2): fused all-step graph positive control + connector gating."""
    monkeypatch.setenv("VLLM_ILU_TP1_FULL_DRAFT_GRAPH", "1")
    monkeypatch.setenv("VLLM_ILU_FUSED_ALL_STEP_DRAFT_GRAPH", "1")
    monkeypatch.setattr(sp_mod, "is_ivcore11", lambda: True)
    monkeypatch.setattr(sp_mod, "_get_active_kv_connector", lambda: None)

    def _make_full_fused_eligible_spec(kv_connector: str | None):
        return SimpleNamespace(
            vllm_config=_kv_vllm_config(
                is_producer=True,
                is_consumer=False,
                dp_size=1,
                kv_connector=kv_connector,
            ),
            dp_size=1,
            num_speculative_steps=5,
            use_fused_multi_step_decode=True,
            use_local_argmax_reduction=False,
            draft_logits=None,
            speculative_config=SimpleNamespace(draft_sample_method="greedy"),
            model=SimpleNamespace(
                supports_draft_local_argmax=True,
                supports_fused_all_step_draft_graph=True,
                get_top_tokens=lambda hidden: hidden,
            ),
            prefill_cudagraph_manager=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL
            ),
            decode_cudagraph_manager=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
            attn_groups=[[SimpleNamespace()]],
            target_attn_groups=[[SimpleNamespace()]],
            block_tables=SimpleNamespace(),
            input_buffers=SimpleNamespace(),
            pcp_manager=None,
        )

    # 1. Positive control: with skip switch OFF, integrated producer enters fused all-step graph.
    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", "0")
    sp_integrated = _make_full_fused_eligible_spec("IluNixlPushConnector")
    assert sp_mod._use_fused_all_steps_draft_graph(sp_integrated) is True

    # 2. With skip switch ON, integrated producer decouples Step 0 (2-graph fallback stays intact).
    monkeypatch.setenv("VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS", "1")
    assert sp_mod._use_fused_all_steps_draft_graph(sp_integrated) is False

    captured_orig: list[bool] = []

    def orig_capture(self):
        captured_orig.append(True)

    sp_mod.make_capture(orig_capture)(sp_integrated)
    assert captured_orig == [True]
    assert sp_integrated._fused_all_steps_active is False
    assert sp_integrated.use_local_argmax_reduction is True

    # 3. Un-integrated connectors keep fused all-step draft graph even with skip switch ON.
    for unintegrated in ("NixlConnector", "IluMooncakeStoreConnector", None):
        sp_unint = _make_full_fused_eligible_spec(unintegrated)
        assert sp_mod._use_fused_all_steps_draft_graph(sp_unint) is True


def test_push_and_pull_schedulers_propagate_all_remote_decode_metadata():
    """Verify IluNixlPush and IluNixl schedulers set meta.all_remote_decode across steps."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.base_scheduler import (
        IluNixlBaseConnectorScheduler,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_scheduler import (
        IluNixlPushBaseConnectorScheduler,
    )

    for sched_cls in (IluNixlPushBaseConnectorScheduler, IluNixlBaseConnectorScheduler):
        sched = object.__new__(sched_cls)
        sched._truncate_request_for_prefill = lambda _req: None
        sched._reqs_need_recv = {}
        sched._remote_block_starts = {}
        sched._reqs_in_batch = set()
        sched._reqs_not_processed = set()
        sched._reqs_need_send = {}
        sched._heartbeat_by_engine = {}
        sched._last_heartbeat_time = 0.0
        sched._heartbeat_interval = 60.0
        sched.use_host_buffer = False
        sched.fp8_wire_staging_enabled = False
        sched.prefix_state = None

        req_r = SimpleNamespace(
            request_id="r1",
            max_tokens=1,
            kv_transfer_params={"do_remote_decode": True},
        )
        req_l = SimpleNamespace(
            request_id="l1",
            max_tokens=16,
            kv_transfer_params=None,
        )
        sched.on_new_request(req_r)
        sched.on_new_request(req_l)

        meta_remote = sched.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="r1")],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
                num_scheduled_tokens={"r1": 512},
                finished_req_ids=set(),
            )
        )
        assert meta_remote.all_remote_decode is True

        meta_chunked = sched.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["r1"]),
                num_scheduled_tokens={"r1": 256},
                finished_req_ids=set(),
            )
        )
        assert meta_chunked.all_remote_decode is True

        meta_mixed = sched.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="l1")],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["r1"]),
                num_scheduled_tokens={"r1": 128, "l1": 32},
                finished_req_ids=set(),
            )
        )
        assert meta_mixed.all_remote_decode is False

        meta_local = sched.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=["l1"]),
                num_scheduled_tokens={"l1": 1},
                finished_req_ids={"r1"},
            )
        )
        assert meta_local.all_remote_decode is False
        assert "r1" not in sched._remote_decode_tracker()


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
