# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for opt-in PP queue depth and async prefill coalescing."""

from __future__ import annotations

import queue
from collections import deque
from types import SimpleNamespace


def test_scaled_mq_limits_tracks_pp_batches():
    from vllm_iluvatar.ilu_patch.general_patches.distributed.patch_message_queue import (
        _scaled_mq_limits,
    )

    chunks, _ = _scaled_mq_limits(8, 10, 8 << 20, None, min_chunks=0)
    assert chunks == 24
    chunks_deep, _ = _scaled_mq_limits(8, 10, 8 << 20, None, min_chunks=32)
    assert chunks_deep == 32


def test_pp_prefill_coalesce_async_and_early_done():
    from vllm_iluvatar.v1.engine.core import _make_pp_prefill_coalesce

    calls = []

    class FakeReq:
        def __init__(self, rid, prompt, computed):
            self.request_id = rid
            self.num_tokens = prompt
            self.num_prompt_tokens = prompt
            self.num_computed_tokens = computed
            self.num_output_placeholders = 0
            self.resumable = False

    class FakeExec:
        def __init__(self, is_done):
            self._done = is_done

        def done(self):
            return self._done

    def orig(engine):
        calls.append("orig")
        return (None, True)

    wrapped = _make_pp_prefill_coalesce(orig, 0.05)

    # 1. Async + kv producer + 1 in-flight batch stops early once uncomputed >= budget.
    engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=1),
            scheduler_config=SimpleNamespace(async_scheduling=True),
            speculative_config=None,
            kv_transfer_config=SimpleNamespace(is_kv_producer=True),
        ),
        is_pooling_model=False,
        batch_queue=deque([(None, None, FakeExec(False))]),
        batch_queue_size=14,
        scheduler=SimpleNamespace(
            running=[FakeReq("r1", 10000, 9000)],
            waiting=[],
            max_num_scheduled_tokens=2560,
        ),
        input_queue=queue.Queue(),
        is_running=lambda: True,
        _process_input_queue=lambda: None,
        _ilu_pp_initial_fill=True,
        _ilu_pp_coalesce_remaining_s=0.05,
        _ilu_pp_coalesce_last=None,
    )
    engine.input_queue.put(("add", FakeReq("r2", 10000, 0)))

    def handle(_op, req):
        engine.scheduler.waiting.append(req)

    engine._handle_client_request = handle
    wrapped(engine)
    assert len(engine.scheduler.waiting) == 1
    assert calls == ["orig"]

    # 2. If oldest batch is already done, coalesce exits immediately without draining queue.
    engine2 = SimpleNamespace(
        vllm_config=engine.vllm_config,
        is_pooling_model=False,
        batch_queue=deque([(None, None, FakeExec(True))]),
        batch_queue_size=14,
        scheduler=SimpleNamespace(
            running=[FakeReq("r1", 10000, 9000)],
            waiting=[],
            max_num_scheduled_tokens=2560,
        ),
        input_queue=queue.Queue(),
        is_running=lambda: True,
        _process_input_queue=lambda: None,
        _ilu_pp_initial_fill=True,
        _ilu_pp_coalesce_remaining_s=0.05,
        _ilu_pp_coalesce_last=None,
        _handle_client_request=lambda *_a: None,
    )
    wrapped(engine2)
    assert engine2._ilu_pp_coalesce_remaining_s == 0.05


def test_pp_decode_microbatch_helpers():
    from vllm_iluvatar.v1.core.sched.async_scheduler import (
        make_async_scheduler_single_microbatch_init,
    )
    from vllm_iluvatar.v1.worker.gpu.pp_utils import (
        make_pphandler_single_microbatch_init,
    )

    class FakeAsyncScheduler:
        def __init__(self, pp_size: int) -> None:
            self.pp_size = pp_size
            self.decode_stagger = pp_size

    wrapped_sched = make_async_scheduler_single_microbatch_init(
        FakeAsyncScheduler.__init__
    )
    s_pp2 = FakeAsyncScheduler.__new__(FakeAsyncScheduler)
    wrapped_sched(s_pp2, 2)
    assert s_pp2.decode_stagger == 1

    s_pp1 = FakeAsyncScheduler.__new__(FakeAsyncScheduler)
    wrapped_sched(s_pp1, 1)
    assert s_pp1.decode_stagger == 1

    class FakePPHandler:
        def __init__(
            self,
            max_num_reqs: int,
            num_speculative_steps: int,
            device,
        ) -> None:
            self.is_last_rank = device == "last"
            self.queue = deque() if self.is_last_rank else deque([None, None])

    wrapped_pp = make_pphandler_single_microbatch_init(FakePPHandler.__init__)
    h_first = FakePPHandler.__new__(FakePPHandler)
    wrapped_pp(h_first, 32, 3, "first")
    assert list(h_first.queue) == [None]

    h_last = FakePPHandler.__new__(FakePPHandler)
    wrapped_pp(h_last, 32, 3, "last")
    assert list(h_last.queue) == []


def test_pp_decode_microbatch_patch_fingerprints_and_queue(monkeypatch):
    import inspect

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.worker.gpu.pp_utils import PPHandler

    from vllm_iluvatar.ilu_patch.general_patches.distributed import patch_pp_utils
    from vllm_iluvatar.ilu_patch.general_patches.scheduler import (
        patch_pp_decode_microbatch,
        patch_pp_queue,
    )

    pp_methods = (
        "__init__",
        "receive",
        "get_prev_sampled_outputs",
        "broadcast",
        "broadcast_drafts",
    )
    orig_mcb = VllmConfig.max_concurrent_batches
    orig_sched_init = AsyncScheduler.__init__
    orig_pp = {name: getattr(PPHandler, name) for name in pp_methods}
    try:
        AsyncScheduler.__init__ = inspect.unwrap(orig_sched_init)  # type: ignore[method-assign]
        for name, fn in orig_pp.items():
            setattr(PPHandler, name, inspect.unwrap(fn))

        monkeypatch.setenv("VLLM_ILU_PP_DECODE_MICROBATCH", "0")
        monkeypatch.setenv("VLLM_ILU_PP_MAX_CONCURRENT_BATCHES", "0")
        monkeypatch.setenv("VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P", "0")

        patch_pp_queue._apply()
        patch_pp_decode_microbatch._apply()
        patch_pp_utils._apply()

        fake_cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=2),
            scheduler_config=SimpleNamespace(async_scheduling=True),
            use_v2_model_runner=True,
        )
        assert VllmConfig.max_concurrent_batches.fget(fake_cfg) == 2

        fake_cfg_pp4 = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=4),
            scheduler_config=SimpleNamespace(async_scheduling=True),
            use_v2_model_runner=True,
        )
        assert VllmConfig.max_concurrent_batches.fget(fake_cfg_pp4) == 2

        fake_cfg_sync = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=2),
            scheduler_config=SimpleNamespace(async_scheduling=False),
            use_v2_model_runner=True,
        )
        assert VllmConfig.max_concurrent_batches.fget(fake_cfg_sync) == 2

        fake_cfg_sync_dp8 = SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2, data_parallel_size=8
            ),
            scheduler_config=SimpleNamespace(async_scheduling=False),
            use_v2_model_runner=True,
        )
        assert VllmConfig.max_concurrent_batches.fget(fake_cfg_sync_dp8) == 1
        assert AsyncScheduler.__init__ is not inspect.unwrap(orig_sched_init)
        assert PPHandler.__init__ is not inspect.unwrap(orig_pp["__init__"])
    finally:
        VllmConfig.max_concurrent_batches = orig_mcb  # type: ignore[method-assign]
        AsyncScheduler.__init__ = orig_sched_init  # type: ignore[method-assign]
        for name, fn in orig_pp.items():
            setattr(PPHandler, name, fn)


def test_pphandler_single_microbatch_stream_ordering():
    from collections import deque
    from types import SimpleNamespace

    from vllm_iluvatar.v1.worker.gpu.pp_utils import (
        make_pphandler_single_microbatch_broadcast,
        make_pphandler_single_microbatch_broadcast_drafts,
        make_pphandler_single_microbatch_get_prev,
    )

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name
            self.waited_streams: list[str] = []
            self.waited_events: list[object] = []

        def wait_stream(self, other):
            self.waited_streams.append(other.name)

        def wait_event(self, event):
            self.waited_events.append(event)

    # 1. broadcast_drafts always orders main_stream after broadcast_stream.
    called = []

    def _orig_bd(self, draft_tokens, input_batch):
        called.append(("bd", draft_tokens, input_batch))

    wrapped_bd = make_pphandler_single_microbatch_broadcast_drafts(_orig_bd)
    h_spec = SimpleNamespace(
        num_speculative_steps=3,
        main_stream=_FakeStream("main"),
        broadcast_stream=_FakeStream("bcast"),
    )
    wrapped_bd(h_spec, "drafts", "batch")
    assert called == [("bd", "drafts", "batch")]
    assert h_spec.main_stream.waited_streams == ["bcast"]

    # 2. broadcast only waits on main_stream when num_speculative_steps == 0.
    def _orig_b(self, sampled_token_ids, num_sampled, num_rejected, input_batch):
        called.append(("b", input_batch))

    wrapped_b = make_pphandler_single_microbatch_broadcast(_orig_b)
    wrapped_b(h_spec, None, None, None, "b1")
    assert h_spec.main_stream.waited_streams == ["bcast"]

    h_nospec = SimpleNamespace(
        num_speculative_steps=0,
        main_stream=_FakeStream("main"),
        broadcast_stream=_FakeStream("bcast"),
    )
    wrapped_b(h_nospec, None, None, None, "b2")
    assert h_nospec.main_stream.waited_streams == ["bcast"]

    # 3. get_prev_sampled_outputs waits on popped event even on exclude_mask.all().
    ev1 = object()
    ev2 = object()

    def _orig_get_prev_all_excluded(self, draft_tokens_to_update=None):
        self.queue.popleft()
        self.queue.append(None)
        return None

    wrapped_gp = make_pphandler_single_microbatch_get_prev(_orig_get_prev_all_excluded)
    h_pp0 = SimpleNamespace(
        queue=deque([SimpleNamespace(event=ev1)]),
        main_stream=_FakeStream("main"),
    )
    assert wrapped_gp(h_pp0) is None
    assert h_pp0.main_stream.waited_events == [ev1]

    # When head slot is None, no event wait is issued.
    assert wrapped_gp(h_pp0) is None
    assert h_pp0.main_stream.waited_events == [ev1]

    # When original returns outputs (it already waited), wrapper does not double-wait.
    def _orig_get_prev_active(self, draft_tokens_to_update=None):
        slot = self.queue.popleft()
        self.queue.append(None)
        self.main_stream.wait_event(slot.event)
        return {"sampled_tokens": None}

    wrapped_gp_active = make_pphandler_single_microbatch_get_prev(_orig_get_prev_active)
    h_pp0.queue = deque([SimpleNamespace(event=ev2)])
    assert wrapped_gp_active(h_pp0) is not None
    assert h_pp0.main_stream.waited_events == [ev1, ev2]


def test_pphandler_single_microbatch_fingerprints_match_upstream():
    import inspect

    from vllm.v1.worker.gpu.pp_utils import PPHandler

    from vllm_iluvatar.ilu_patch import general_patch as gp
    from vllm_iluvatar.ilu_patch.general_patches.distributed import (
        patch_pp_utils as mod,
    )

    for name, expected in (
        ("__init__", mod.PPHANDLER_INIT_SHA),
        ("get_prev_sampled_outputs", mod.PPHANDLER_GET_PREV_SHA),
        ("broadcast", mod.PPHANDLER_BROADCAST_SHA),
        ("broadcast_drafts", mod.PPHANDLER_BROADCAST_DRAFTS_SHA),
    ):
        gp.check_fingerprint(
            f"PPHandler.{name}",
            inspect.getsource(inspect.unwrap(getattr(PPHandler, name))),
            expected,
            baseline_is_hash=True,
            resync_hint="test",
        )


def test_ilu_worker_sample_tokens_drains_pp_send_work(monkeypatch):
    from types import SimpleNamespace

    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    events: list[str] = []

    class _FakeWork:
        def __init__(self, tag: str):
            self.tag = tag

        def wait(self):
            events.append(f"wait:{self.tag}")

    monkeypatch.setattr(
        Worker,
        "sample_tokens",
        lambda self, grammar_output: (events.append("super"), "ok")[1],
    )

    worker = IluWorker.__new__(IluWorker)
    worker._cq_replay = None
    worker.model_runner = SimpleNamespace(_ilu_dp_vocab_projection=None)

    # Deferred eager PP send mode: keep _pp_send_work intact for pp_exchange.
    worker._pp_defer_send_wait = True
    worker._pp_send_work = [_FakeWork("h1")]
    assert worker.sample_tokens(None) == "ok"
    assert events == ["super"]
    assert len(worker._pp_send_work) == 1

    # Normal PP mode (both PP_DECODE_MICROBATCH=0 and 1): drain _pp_send_work before super().
    events.clear()
    worker._pp_defer_send_wait = False
    worker._pp_send_work = [_FakeWork("h1"), _FakeWork("h2")]
    assert worker.sample_tokens(None) == "ok"
    assert events == ["wait:h1", "wait:h2", "super"]
    assert worker._pp_send_work == []
