# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of logical PP1 -> PP8 decode writeback. No Mooncake daemon required."""

import ctypes
import hashlib
import threading
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorWorkerMetadata,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec
from vllm.v1.request import RequestStatus

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    layout,
    logical,
    scheduler,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    transfer_threads as threads,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
    ConnectorRolePolicy,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.connector import (
    IluMooncakeStoreConnector,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.worker import (
    IluMooncakeStoreWorker,
)
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41.patch_prefix_replay_alignment import (
    _align_remote_hit,
)

SOURCES = (2, 8, 14, 20)
P_LAYERS = (2, 5, 8, 11, 14, 16, 19, 20)
P_RANKS = (1, 2, 3, 4, 5, 6, 7, 7)
WIDTH, HBS = 1024, 256


def _config(**overrides):
    extra = dict(
        logical_store_id="revision",
        enable_lookup=False,
        save_decode_cache=True,
        contribute_memory=False,
    )
    extra.update(overrides)
    return NS(
        kv_events_config=None,
        model_config=NS(
            hf_text_config=NS(model_type="deepseek_v41", kv_source_layer_ids=SOURCES)
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            world_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        kv_transfer_config=NS(kv_role="kv_consumer", kv_connector_extra_config=extra),
        cache_config=NS(prefix_caching_hash_algo="sha256"),
    )


def _hashes(salt=b"test", edit=-1):
    hashes = []
    h = salt
    for i in range(17):
        h = hashlib.sha256(h + bytes([i, int(i == edit)])).digest()
        hashes.append(h)
    return hashes


class _Store:
    def __init__(self):
        self.values = {}
        self.puts = []
        self.gets = []
        self.eviction = {}
        self.fail_key = None

    def batch_is_exist(self, keys):
        assert len(keys) == len(set(keys))
        return [int(k in self.values) for k in keys]

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
        result = []
        for k, row, lens, gid in zip(keys, addrs, sizes, config.group_ids, strict=True):
            if k == self.fail_key:
                result.append(-1)
                continue
            assert k not in self.values
            self.values[k] = [
                ctypes.string_at(a, n) for a, n in zip(row, lens, strict=True)
            ]
            self.puts.append(k)
            self.eviction[k] = gid
            result.append(0)
        return result

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        rc = []
        for k, row, lens in zip(keys, addrs, sizes, strict=True):
            if k not in self.values:
                rc.append(-704)
                continue
            self.gets.append(k)
            for a, n, buf in zip(row, lens, self.values[k], strict=True):
                assert len(buf) == n
                ctypes.memmove(a, buf, n)
            rc.append(sum(lens))
        return rc


def _stage(monkeypatch, store, rank=None, *, fill=False, revision="revision"):
    # The PP planner gives every rank the same group list, including empty groups.
    # Scale and payload have independent offsets/strides on each worker.
    pp = 1 if rank is None else 8
    layers = SOURCES if pp == 1 else P_LAYERS
    cfg = _config()
    cfg.parallel_config.pipeline_parallel_size = pp
    local = 0 if rank is None else rank
    groups, dbs, planes, buffers, expected, skipped = [], [], [], [], [], set()
    stages = [[] for _ in range(pp)]
    for idx, layer in enumerate(layers):
        source = max(i for i in SOURCES if i <= layer)
        owner = 0 if pp == 1 else P_RANKS[idx]
        for indexer in (False, True):
            name = f"model.layers.{layer}.attn" + (
                ".indexer.k_cache" if indexer else ""
            )
            tps = 1 if source == 20 else 2
            bs = (512 if indexer else 256) * tps
            fmt = "int8_indexer_split" if indexer else "i4g32"
            spec = MLAAttentionSpec(
                block_size=bs,
                num_kv_heads=1,
                head_size=128 if indexer else 512,
                dtype=torch.uint8,
                tokens_per_state=tps,
                cache_dtype_str=fmt,
            )
            groups.append(
                NS(
                    layer_names=[name] if owner == local else [],
                    kv_cache_spec=spec,
                    is_eagle_group=False,
                )
            )
            dbs.append(
                layout.ChunkedTokenDatabase(
                    layout.KeyMetadata("model", 0, 0, 0, local, len(dbs)), bs, HBS
                )
            )
            if layer != source:
                skipped.add(name)
            sizes = {"payload": 13, "index_scale" if indexer else "main_scale": 7}
            item = logical.member(
                name, SOURCES, layer != source, bs, tps, str(spec.dtype), fmt, sizes
            )
            for stage, projection in enumerate(stages):
                projection.append((item,) if stage == owner else ())
            row = []
            if owner == local:
                for number, (kind, size) in enumerate(sizes.items()):
                    stride = size + pp + local + number
                    buf = ctypes.create_string_buffer(20 * stride)
                    buffers.append(buf)
                    addr = ctypes.addressof(buf)
                    row.append(
                        layout.StoreRegion(
                            kind, name, addr, len(buf), addr + 1, stride, size
                        )
                    )
                    expected_buf = bytearray(len(buf))
                    for b in range(1, 4096 // bs + 1):
                        pattern = (
                            bytes([source + 50 * indexer + 100 * number + b]) * size
                        )
                        expected_buf[b * stride + 1 : b * stride + 1 + size] = pattern
                    expected.append(bytes(expected_buf))
                    if fill:
                        buf.raw = bytes(expected_buf)
            planes.append(row)

    # Follow the 1017 serving log: ratio-2 mains, ratio-2 indexers, then
    # layer 20's ratio-1 main and indexer. PP0 owns no Store groups.
    count = len(groups)
    order = [*range(0, count - 2, 2), *range(1, count - 2, 2), count - 2, count - 1]
    groups = [groups[i] for i in order]
    dbs = [dbs[i] for i in order]
    planes = [planes[i] for i in order]
    stages = [[s[i] for i in order] for s in stages]
    for gid, db in enumerate(dbs):
        db.metadata.group_id = gid

    def gather(target, value, group):
        assert value == tuple(stages[local])
        target[:] = [tuple(s) for s in stages]

    monkeypatch.setattr(layout, "get_skip_layers", lambda: frozenset(skipped))
    monkeypatch.setattr(layout, "get_pp_group", lambda: NS(cpu_group=None))
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    layout.bind_logical_layouts(cfg, groups, dbs, planes, revision)
    worker = object.__new__(IluMooncakeStoreWorker)
    worker._capacity_only = worker._decode_writer = False
    worker._logical_store_id = revision
    worker.store, worker.token_dbs, worker._kv_cache_groups = store, dbs, groups
    worker.hash_block_size = HBS
    worker._lookup_key_prefixes = tuple(
        d.store_layout.lookup_key_prefixes(()) for d in dbs
    )
    worker.lookup_probe_without_lease = True
    worker._record_kv_connector_operation = lambda *a, **kw: None
    coord = worker.coord = MooncakeStoreCoordinator(groups, WIDTH, HBS)
    active = [d.store_layout.has_regions for d in dbs]
    send = threads.KVCacheStoreSendingThread(
        store,
        coord,
        dbs,
        WIDTH,
        0,
        [1] * len(groups),
        "kv_consumer" if pp == 1 else "kv_both",
        threading.Event(),
        group_participates=active,
        enable_group_semantics=True,
        supports_group_ids=True,
        replicate_config=NS(),
    )
    recv = threads.KVCacheStoreRecvingThread(
        store,
        coord,
        dbs,
        WIDTH,
        0,
        threading.Event(),
        group_participates=active,
        is_hma_required=True,
    )
    return NS(
        dbs=dbs,
        groups=groups,
        buffers=buffers,
        expected=expected,
        send=send,
        recv=recv,
        worker=worker,
        ids=tuple(list(range(1, 1 + 4096 // db.block_size)) for db in dbs),
    )


def _put(stage, job):
    stage.send.add_request(job)
    stage.send._handle_request(stage.send.request_queue.get_nowait())
    assert stage.send.take_completed_saves() == {job.store_job_id: 1}


def _load(stage, end=4096):
    spec = layout.LoadSpec(0, end, True, token_len=end)
    job = layout.ReqMeta(
        "next", end, stage.ids, _hashes(), can_save=False, load_spec=spec
    )
    stage.recv._handle_request(job)
    return stage.recv.get_and_clear_finished_and_failed_requests()


def _scheduler(monkeypatch, d, **opts):
    monkeypatch.setattr(
        scheduler, "resolve_kv_cache_block_sizes", lambda *_: (WIDTH, HBS)
    )
    cfg = NS(
        kv_cache_groups=[None, *d.groups],
        prefix_cacheable_group_ids=tuple(range(1, len(d.groups) + 1)),
        prefix_cacheable_groups=d.groups,
    )
    sched = scheduler.IluMooncakeStoreScheduler(_config(**opts), cfg)
    pinned = []
    sched.bind_gpu_block_pool(
        NS(
            blocks=list(range(1000)),
            touch=pinned.extend,
            free_blocks=lambda ids: [pinned.remove(i) for i in ids],
        )
    )
    req = NS(
        request_id="turn",
        sampling_params=NS(extra_args=None),
        max_tokens=2000,
        resumable=False,
        num_prompt_tokens=2501,
        num_tokens=4501,
        block_hashes=_hashes(),
        num_computed_tokens=4500,
        num_in_flight_tokens=0,
        num_output_placeholders=0,
        drop_stale_output=False,
        num_stale_output_tokens=0,
        status=RequestStatus.FINISHED_STOPPED,
    )
    sched.update_state_after_alloc(req, None, 0)
    out = NS(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        num_scheduled_tokens={"turn": 6},
        kv_connector_block_state=NS(get_block_ids=lambda _: ([999], *d.ids)),
    )
    return sched, req, out, pinned


def _ack(sched, job):
    sched.update_connector_output(
        NS(
            invalid_block_ids=set(),
            failed_recving=set(),
            finished_recving=set(),
            kv_connector_worker_meta=layout.MooncakeStoreWorkerMetadata(
                {job.store_job_id: 1}
            ),
        )
    )


@pytest.mark.parametrize(
    "hint,resumable,skip",
    [
        ("skip", False, True),
        ("skip", True, False),
        (None, False, False),
        ("off", False, False),
        (1, False, False),
        (["skip"], False, False),
    ],
)
def test_request_writeback_opt_out(monkeypatch, hint, resumable, skip):
    d = _stage(monkeypatch, _Store())
    sched, req, step, pinned = _scheduler(monkeypatch, d)
    params = {
        "kv_transfer_params": {"do_remote_prefill": True},
        "ilu_mooncake_decode_writeback": hint,
    }
    other = NS(**vars(req))
    other.request_id = "other"
    other.sampling_params = NS(extra_args=params.copy())
    other.resumable = resumable
    sched.update_state_after_alloc(other, None, 0)
    step.num_scheduled_tokens["other"] = 1
    jobs = sched.build_connector_meta(step).requests
    expected = {"turn"} if skip else {"turn", "other"}
    assert {job.req_id for job in jobs} == expected
    assert other.sampling_params.extra_args == params
    assert other.sampling_params.extra_args["kv_transfer_params"] == {
        "do_remote_prefill": True
    }
    sched.finish_writeback(other, ([999], *d.ids))
    assert bool(sched._writeback_final) == (not skip)
    assert "other" not in sched._unfinished_requests
    for job in [*jobs, *sched._writeback_final]:
        _ack(sched, job)
    assert not pinned


@pytest.mark.parametrize(
    "budget,resumable,track",
    [(570, False, False), (571, False, True), (572, False, True), (570, True, True)],
)
def test_writeback_budget_at_allocation(monkeypatch, budget, resumable, track):
    d = _stage(monkeypatch, _Store())
    sched, req, step, pinned = _scheduler(monkeypatch, d)
    # 2501 + 571 reaches the 3072 boundary. An exact fit must still pass
    # through the check for actually confirmed, materialized tokens.
    req.max_tokens = budget
    req.resumable = resumable
    req.num_tokens = 2501 + budget
    req.num_computed_tokens = req.num_tokens - 1
    sched.update_state_after_alloc(req, None, 0)
    assert (req.request_id in sched._unfinished_requests) is track
    jobs = sched.build_connector_meta(step).requests
    assert len(jobs) == int(budget == 572)
    for job in jobs:
        _ack(sched, job)
    assert not pinned


def test_writeback_opt_out_reused_id_keeps_old_pin(monkeypatch):
    d = _stage(monkeypatch, _Store())
    sched, req, step, pinned = _scheduler(monkeypatch, d)
    sched.finish_writeback(req, ([999], *d.ids))
    new = NS(**vars(req))
    new.sampling_params = NS(extra_args={"ilu_mooncake_decode_writeback": "skip"})
    sched.update_state_after_alloc(new, None, 0)
    step.finished_req_ids.add("turn")
    (old,) = sched.build_connector_meta(step).requests
    assert pinned and not sched._unfinished_requests
    sched.finish_writeback(new, ([999], *d.ids))
    assert not sched.build_connector_meta(step).requests
    _ack(sched, old)
    assert not pinned
    sched.update_state_after_alloc(req, None, 0)
    (again,) = sched.build_connector_meta(step).requests
    assert again.store_job_id != old.store_job_id
    _ack(sched, again)
    assert not pinned


def test_pp1_write_pp8_read(monkeypatch):
    store = _Store()
    p = [_stage(monkeypatch, store, i) for i in range(8)]
    d = _stage(monkeypatch, store, fill=True)
    assert not p[0].buffers
    for i in range(8):
        src = _stage(monkeypatch, store, i, fill=True)
        _put(
            src,
            layout.ReqMeta(
                "p", 2048, src.ids, _hashes(), can_save=True, store_job_id=1
            ),
        )
    assert len(store.puts) == 30
    assert p[0].worker.lookup(4582, _hashes()).hit_length == 2048
    sched, req, out, pinned = _scheduler(monkeypatch, d)
    for start in (2048, 3072):
        (job,) = sched.build_connector_meta(out).requests
        assert job.writeback_start == start
        assert (
            job.block_hashes == req.block_hashes[start // HBS : (start + WIDTH) // HBS]
        )
        assert 999 not in pinned
        _put(d, job)
        _ack(sched, job)
        assert not pinned
    assert len(store.puts) == 60
    assert len(set(store.eviction.values())) == 16
    assert p[0].worker.lookup(4582, _hashes()).hit_length == 4096
    assert p[0].worker.lookup(4582, _hashes(b"other")).hit_length == 0
    assert p[0].worker.lookup(4582, _hashes(edit=11)).hit_length == 2048
    assert (
        _stage(monkeypatch, store, 0, revision="other")
        .worker.lookup(4582, _hashes())
        .hit_length
        == 0
    )
    for dst in p:
        assert _load(dst) == ({"next"}, set())
        assert [b.raw for b in dst.buffers] == dst.expected
    assert set(store.gets) == set(store.puts)
    assert sum(".14.attn@" in k for k in store.gets) == 3 * 8
    missing = next(k for k in store.puts[30:45] if ".14.attn.indexer." in k)
    del store.values[missing]
    assert p[0].worker.lookup(4582, _hashes()).hit_length == 2048
    assert _load(p[7])[1] == {"next"}


def test_partial_put_retry_and_event_fence(monkeypatch):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    sched, req, out, pinned = _scheduler(monkeypatch, d)
    (job,) = sched.build_connector_meta(out).requests
    keys = d.send._collect_store_keys(job, WIDTH, 0)[2]
    assert len(keys) == 15
    store.fail_key = keys[5]
    fences = []
    job.current_event = NS(synchronize=lambda: fences.append(len(store.values)))
    _put(d, job)
    assert len(store.values) == 14 and fences == [0]
    _ack(sched, job)
    assert not pinned
    # A new turn with the same id can repair the missing key. It does not
    # inherit the old cursor or release its pages on receipt of an old ack.
    store.fail_key = None
    sched.update_state_after_alloc(NS(**vars(req)), None, 0)
    (retry,) = sched.build_connector_meta(out).requests
    retry.current_event = job.current_event
    _ack(sched, job)
    assert pinned
    _put(d, retry)
    assert store.puts[-1] == keys[5] and len(store.puts) == 15 and fences == [0, 14]
    _ack(sched, retry)
    assert not pinned


def test_preempt_abort_and_no_budget(monkeypatch):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    limited, req, out, pinned = _scheduler(monkeypatch, d, max_writeback_pages=14)
    assert not limited.build_connector_meta(out).requests and not pinned
    sched, req, out, pinned = _scheduler(monkeypatch, d)
    req.status = RequestStatus.FINISHED_ABORTED
    sched.finish_writeback(req, ([999], *d.ids))
    assert not sched.build_connector_meta(out).requests and not pinned
    sched.update_state_after_alloc(req, None, 0)
    (job,) = sched.build_connector_meta(out).requests
    d.send.add_request(job)
    out.preempted_req_ids.add(req.request_id)
    meta = sched.build_connector_meta(out)
    assert not meta.requests and pinned
    for req_id in meta.preempted_req_ids:
        d.send.delete_finished_stored_request(req_id)
    d.send._handle_request(d.send.request_queue.get_nowait())
    assert d.send.take_completed_saves() == {job.store_job_id: 1} and not store.puts
    _ack(sched, job)
    assert not pinned


def test_same_id_final_and_new_request_in_one_step(monkeypatch):
    d = _stage(monkeypatch, _Store())
    sched, req, out, pinned = _scheduler(monkeypatch, d)
    sched.finish_writeback(req, ([999], *d.ids))
    new = NS(**vars(req))
    new.block_hashes = _hashes(b"new")
    sched.update_state_after_alloc(new, None, 0)
    out.finished_req_ids.add(req.request_id)
    old_job, new_job = sched.build_connector_meta(out).requests
    assert old_job.store_job_id != new_job.store_job_id
    assert old_job.block_hashes != new_job.block_hashes
    _ack(sched, new_job)
    assert pinned
    _ack(sched, old_job)
    assert not pinned


def test_writeback_disabled_uses_original_rank_key_and_pp_isolation():
    meta = layout.KeyMetadata(
        "model", 0, 0, 0, 2, 3, cache_prefix="test", store_namespace="@legacy"
    )
    db = layout.ChunkedTokenDatabase(meta, 512, HBS)
    assert db.store_layout.put_shard_ids == db.store_layout.local_shard_ids == (0,)
    key = db.key_for(b"\xab")
    assert key == "test@model@legacy@tp_rank:0@pcp0@dcp0@pp_rank:2@group:3@ab"
    assert key != layout.ChunkedTokenDatabase(
        replace(meta, pp_rank=1), 512, HBS
    ).key_for(b"\xab")


def test_short_probe_or_timeout_keeps_pages_safe(monkeypatch):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    sched, _, out, pinned = _scheduler(monkeypatch, d)

    def timeout(_):
        raise TimeoutError

    for probe in (lambda keys: [1], timeout):
        store.batch_is_exist = probe
        (job,) = sched.build_connector_meta(out).requests
        d.send.add_request(job)
        if probe is timeout:
            with pytest.raises(TimeoutError):
                d.send._handle_request(d.send.request_queue.get_nowait())
        else:
            d.send._handle_request(d.send.request_queue.get_nowait())
        assert d.send.take_completed_saves() == {job.store_job_id: 1}
        assert not store.values and not d.send._saved_offset
        _ack(sched, job)
        assert not pinned
        assert (
            _stage(monkeypatch, store, 0).worker.lookup(4582, _hashes()).hit_length == 0
        )


def test_shutdown_between_writeback_submission_and_registration(monkeypatch):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    sched, _, step, pinned = _scheduler(monkeypatch, d)
    (job,) = sched.build_connector_meta(step).requests
    reached, proceed = threading.Event(), threading.Event()
    lock = d.send.done_task_lock

    class PauseBeforeRegistration:
        """Give shutdown the lock first, before this job can be published."""

        def __enter__(self):
            if threading.current_thread() is publisher:
                reached.set()
                assert proceed.wait(5)
            return lock.__enter__()

        def __exit__(self, *exc):
            return lock.__exit__(*exc)

    monkeypatch.setattr(d.send, "done_task_lock", PauseBeforeRegistration())
    publisher = threading.Thread(target=d.send.add_request, args=(job,), daemon=True)
    d.send.start()
    publisher.start()
    try:
        assert reached.wait(5)
        assert pinned and not d.send.take_completed_saves()
    finally:
        d.send.enqueue_stop()
        proceed.set()
        publisher.join(5)
        d.send.join(5)
    assert not d.send.is_alive() and not publisher.is_alive()
    assert not store.puts and not d.send.request_queue.unfinished_tasks
    assert d.send.take_completed_saves() == {job.store_job_id: 1}
    assert not d.send.take_completed_saves() and not d.send.stored_requests
    _ack(sched, job)
    assert not pinned and not sched.has_pending_push_work()


@pytest.mark.parametrize("after_stop", [False, True])
def test_writeback_replay_after_ack_does_not_resubmit_or_complete(
    monkeypatch, after_stop
):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    sched, req, step, pinned = _scheduler(monkeypatch, d)
    (job,) = sched.build_connector_meta(step).requests
    _put(d, job)
    _ack(sched, job)
    assert not pinned
    d.send.delete_finished_stored_request(req.request_id)
    if after_stop:
        d.send.enqueue_stop()
    d.send.add_request(job)
    assert not d.send.take_completed_saves()
    assert not d.send.stored_requests
    assert d.send.request_queue.qsize() == int(after_stop)


@pytest.mark.parametrize(
    ("decode", "preempt"), [(False, False), (True, False), (True, True)]
)
def test_shutdown_drains_accepted_jobs_without_releasing_inflight(
    monkeypatch, decode, preempt
):
    store = _Store()
    stage = _stage(monkeypatch, store, None if decode else 7, fill=True)
    entered, release = threading.Event(), threading.Event()
    send = stage.send
    original = store.batch_put_from_multi_buffers

    def delayed(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(store, "batch_put_from_multi_buffers", delayed)

    def job(key):
        return layout.ReqMeta(
            f"req-{key}",
            WIDTH,
            stage.ids,
            _hashes(bytes([key])),
            can_save=True,
            store_job_id=key,
            writeback_start=0 if decode else None,
        )

    send.start()
    try:
        first = job(1)
        send.add_request(first)
        assert entered.wait(5)
        send.add_request(job(2))
        if preempt:
            send.delete_finished_stored_request(first.req_id)
        send.enqueue_stop()
        # Repeated control calls must not acknowledge the reader still in PUT.
        send.enqueue_stop()
        send.add_request(first)
        send.add_request(job(3))
        assert send.take_completed_saves() == ({3: 1} if decode else {})
        assert not store.puts and not send.take_completed_saves()
    finally:
        release.set()
        if not send._stopping.is_set():
            send.enqueue_stop()
        send.join(5)
    assert not send.is_alive() and not send.request_queue.unfinished_tasks
    assert send.take_completed_saves() == {1: 1, 2: 1}
    assert not send.take_completed_saves()
    assert len(store.puts) == (30 if decode else 12)
    assert all(not jobs for jobs in send.stored_requests.values())


def test_worker_thread_holds_pages_until_put_returns(monkeypatch):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    sched, _, out, pinned = _scheduler(monkeypatch, d)
    (job,) = sched.build_connector_meta(out).requests
    started, release = threading.Event(), threading.Event()

    def slow_put(*_):
        started.set()
        if not release.wait(5):
            raise TimeoutError
        raise OSError("injected Store failure")

    store.batch_put_from_multi_buffers = slow_put
    d.send.start()
    try:
        d.send.add_request(job)
        assert started.wait(5)
        assert pinned and not d.send.take_completed_saves()
    finally:
        release.set()
        d.send.enqueue_stop()
        d.send.join(5)
    assert not d.send.is_alive()
    assert not store.values and d.send.take_completed_saves() == {job.store_job_id: 1}
    _ack(sched, job)
    assert not pinned


@pytest.mark.parametrize("retire", ["abort", "preempt", "readmit"])
@pytest.mark.parametrize(
    "budget", [{"max_writeback_jobs": 1}, {"max_writeback_pages": 15}]
)
def test_late_timeout_and_id_reuse_under_backpressure(monkeypatch, retire, budget):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    sched, req, step, pinned = _scheduler(monkeypatch, d, **budget)
    worker = d.worker
    worker.can_put = True
    worker.kv_send_thread = d.send
    worker.kv_recv_threads = []
    worker.load_async = True
    worker.finished_store_req = set()
    worker._has_device_regions = False
    meta = sched.build_connector_meta(step)
    (old,) = meta.requests
    refs = pinned.copy()
    entered, release, completed = (threading.Event() for _ in range(3))
    original_put = store.batch_put_from_multi_buffers
    original_finish = d.send.finish_store_job

    def stall_once(*args):
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
            raise TimeoutError("timed out during first PUT")
        return original_put(*args)

    def signal_completion(job):
        original_finish(job)
        if job.store_job_id == old.store_job_id:
            completed.set()

    monkeypatch.setattr(store, "batch_put_from_multi_buffers", stall_once)
    monkeypatch.setattr(d.send, "finish_store_job", signal_completion)
    d.send.start()
    try:
        worker.wait_for_save(meta)
        assert entered.wait(5)
        if retire == "preempt":
            step.preempted_req_ids.add(req.request_id)
        elif retire == "readmit":
            sched.release_streaming_turn(req.request_id)
        else:
            req.status = RequestStatus.FINISHED_ABORTED
            sched.finish_writeback(req, ([999], *d.ids))
            step.finished_req_ids.add(req.request_id)
        reset = sched.build_connector_meta(step)
        assert not reset.requests
        worker.handle_preemptions(reset)
        assert worker.get_finished(step.finished_req_ids, reset) == (set(), set())
        step.preempted_req_ids.clear()
        step.finished_req_ids.clear()
        new = NS(**vars(req))
        new.status = RequestStatus.FINISHED_STOPPED
        new.block_hashes = _hashes(b"new")
        sched.update_state_after_alloc(new, None, 0)
        # The previous generation is detached but still owns its page refs.
        assert not sched.build_connector_meta(step).requests
        assert refs and pinned == refs and worker.build_connector_worker_meta() is None
        assert not sched.reset_store() and sched.has_pending_push_work()
        release.set()
        assert completed.wait(5)
        ack = worker.build_connector_worker_meta()
        assert ack.completed_saves == {old.store_job_id: 1}
        assert pinned == refs and not store.puts
        output = NS(
            invalid_block_ids=set(),
            failed_recving=set(),
            finished_recving=set(),
            kv_connector_worker_meta=ack,
        )
        sched.update_connector_output(output)
        assert not pinned

        fresh = sched.build_connector_meta(step)
        (job,) = fresh.requests
        assert job.store_job_id > old.store_job_id
        assert job.writeback_start == old.writeback_start == 2048
        assert job.block_hashes != old.block_hashes
        sched.update_connector_output(output)
        assert pinned == refs
        worker.wait_for_save(fresh)
    finally:
        release.set()
        d.send.enqueue_stop()
        d.send.join(5)
    assert not d.send.is_alive()
    output.kv_connector_worker_meta = worker.build_connector_worker_meta()
    assert output.kv_connector_worker_meta.completed_saves == {job.store_job_id: 1}
    assert len(store.puts) == 15 and pinned == refs
    hashes = {h.hex() for h in job.block_hashes}
    assert all(k.rsplit("@", 1)[1] in hashes for k in store.puts)
    sched.update_connector_output(output)
    new.status = RequestStatus.FINISHED_ABORTED
    sched.finish_writeback(new, ([999], *d.ids))
    step.finished_req_ids.add(new.request_id)
    worker.get_finished(step.finished_req_ids, sched.build_connector_meta(step))
    assert not worker.finished_store_req and not d.send.stored_requests
    assert not pinned and not sched.has_pending_push_work()
    assert sched.reset_store() is None


def test_logical_lookup_keeps_every_source_and_physical_destination(monkeypatch):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    _put(
        d, layout.ReqMeta("seed", 4096, d.ids, _hashes(), can_save=True, store_job_id=0)
    )
    ranks = [_stage(monkeypatch, store, i) for i in range(8)]
    worker = ranks[0].worker
    seen = []

    def probe(keys, lease):
        assert lease == "none"
        seen.append(set(keys))
        return store.batch_is_exist(keys)

    monkeypatch.setattr(store, "batch_probe_key", probe, raising=False)
    find = worker.coord.find_longest_cache_hit_with_junction
    monkeypatch.setattr(
        worker.coord,
        "find_longest_cache_hit_with_junction",
        lambda *_: pytest.fail("unexpected fallback"),
    )
    assert worker.lookup(4097, _hashes()).hit_length == 4096
    assert len(store.values) == 60 and seen == [set(store.values)]
    assert worker.lookup(4096, _hashes()).hit_length == 3072
    assert worker.lookup(4582, _hashes(edit=9)).hit_length == 2048
    assert worker.lookup(4582, _hashes(salt=b"new")).hit_length == 0
    assert seen[-1].isdisjoint(store.values)
    assert not store.gets
    monkeypatch.setattr(worker.coord, "find_longest_cache_hit_with_junction", find)
    for p in ranks:
        assert _load(p) == ({"next"}, set())
        assert [b.raw for b in p.buffers] == p.expected
    assert len(store.gets) == 108 and set(store.gets) == set(store.values)

    # A malformed response cannot certify even an earlier candidate block.
    monkeypatch.setattr(store, "batch_probe_key", lambda keys, _: [1] * (len(keys) - 1))
    assert worker.lookup(4097, _hashes()).hit_length == 0


@pytest.mark.parametrize(
    "case", ["masked", "partial", "eagle", "manager", "legacy", "digest"]
)
def test_nonstandard_lookup_keeps_group_coordinator(monkeypatch, case):
    store = _Store()
    worker = _stage(monkeypatch, store, 0).worker
    coord = worker.coord
    hashes = _hashes()
    if case == "masked":
        masks = list(coord.lookup_mask(4096))
        masks[0] = [False, *([True] * 7)]
        monkeypatch.setattr(coord, "lookup_mask", lambda _: masks)
    elif case == "partial":
        coord.enable_partial_hash_hits = True
    elif case == "eagle":
        coord.eagle_group_ids.add(0)
    elif case == "manager":
        coord.attention_groups[0] = coord.attention_groups[0]._replace(
            manager_cls=object
        )
    elif case == "legacy":
        worker._logical_store_id = None
        monkeypatch.setattr(store, "batch_is_exist", lambda keys: [0] * len(keys))
    else:
        hashes[3] = hashes[7]
    calls = []

    def miss(*_):
        calls.append(True)
        return (), 0, 0

    monkeypatch.setattr(coord, "find_longest_cache_hit_with_junction", miss)
    assert worker.lookup(4097, hashes).hit_length == 0
    assert calls == [True]


@pytest.mark.parametrize("missing_page", range(15))
def test_partial_block_stops_lookup_before_later_complete_block(
    monkeypatch, missing_page
):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    p = _stage(monkeypatch, store, 0)
    for rank in range(8):
        src = _stage(monkeypatch, store, rank, fill=True)
        _put(
            src,
            layout.ReqMeta(
                "prompt", 2048, src.ids, _hashes(), can_save=True, store_job_id=0
            ),
        )
    assert p.worker.lookup(4582, _hashes()).hit_length == 2048
    sched, req, step, pinned = _scheduler(monkeypatch, d)
    (partial,) = sched.build_connector_meta(step).requests
    keys = d.send._collect_store_keys(partial, WIDTH, 0)[2]
    failed = store.fail_key = keys[missing_page]
    _put(d, partial)
    _ack(sched, partial)
    assert len(store.puts) == 44 and failed not in store.values

    (later,) = sched.build_connector_meta(step).requests
    assert later.writeback_start == 3072
    _put(d, later)
    _ack(sched, later)
    assert len(store.puts) == 59 and not pinned
    assert p.worker.lookup(4582, _hashes()).hit_length == 2048

    store.fail_key = None
    sched.update_state_after_alloc(NS(**vars(req)), None, 0)
    (repair,) = sched.build_connector_meta(step).requests
    _put(d, repair)
    _ack(sched, repair)
    assert len(store.puts) == 60 and store.puts[-1] == failed
    assert p.worker.lookup(4582, _hashes()).hit_length == 4096
    assert not pinned and not sched.has_pending_push_work()


@pytest.mark.parametrize("index", [0, -1], ids=["main", "indexer"])
@pytest.mark.parametrize("length", [0, 13, 19, 21])
def test_logical_get_requires_whole_payload_and_scale(monkeypatch, index, length):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    _put(
        d, layout.ReqMeta("seed", 4096, d.ids, _hashes(), can_save=True, store_job_id=0)
    )
    p = _stage(monkeypatch, store, 7)
    complete = store.batch_get_into_multi_buffers

    def wrong_length(keys, addrs, sizes):
        # A short object fits the registered buffers but can leave a stale scale.
        result = complete(keys, addrs, sizes)
        assert sizes[index] == [13, 7]
        ctypes.memset(addrs[index][1], 0, 7)
        result[index] = length
        return result

    monkeypatch.setattr(store, "batch_get_into_multi_buffers", wrong_length)
    assert _load(p) == ({"next"}, {"next"})
    assert [b.raw for b in p.buffers] != p.expected
    monkeypatch.setattr(store, "batch_get_into_multi_buffers", complete)
    assert _load(p) == ({"next"}, set())
    assert [b.raw for b in p.buffers] == p.expected


def test_logical_get_rejects_null_target_before_transfer(monkeypatch):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    _put(
        d, layout.ReqMeta("seed", 4096, d.ids, _hashes(), can_save=True, store_job_id=0)
    )
    p = _stage(monkeypatch, store, 7)
    before = [b.raw for b in p.buffers]
    p.ids[-1][-1] = 0
    assert _load(p) == ({"next"}, {"next"})
    assert not store.gets and [b.raw for b in p.buffers] == before


def test_nonlogical_get_accepts_nonnegative_status(monkeypatch):
    db = layout.ChunkedTokenDatabase(
        layout.KeyMetadata("other", 0, 0, 0, 0, 0), WIDTH, HBS
    )
    recv = threads.KVCacheStoreRecvingThread(
        _Store(), NS(), [db], WIDTH, 0, threading.Event(), is_hma_required=True
    )
    monkeypatch.setattr(
        recv, "_collect_load_keys", lambda *_: (["legacy"], [[0]], [[64]], [7])
    )
    monkeypatch.setattr(recv, "_batch_get", lambda *_: [0])
    assert _load(NS(recv=recv, ids=([7],)), WIDTH) == ({"next"}, set())


@pytest.mark.parametrize("new_hit", [0, 4096])
def test_logical_load_fallback_is_request_local(monkeypatch, new_hit):
    p = _stage(monkeypatch, _Store(), 7)
    monkeypatch.setattr(
        scheduler, "resolve_kv_cache_block_sizes", lambda *_: (WIDTH, HBS)
    )
    client = NS(
        lookup=lambda *a, **kw: NS(hit_length=4096, tail_key_boundaries=()),
        discard=lambda _: None,
        close=lambda: None,
    )
    monkeypatch.setattr(scheduler, "LookupKeyClient", lambda _: client)
    cfg = _config(enable_lookup=True, load_async=False)
    cfg.kv_transfer_config.kv_role = "kv_both"
    cfg.parallel_config.pipeline_parallel_size = cfg.parallel_config.world_size = 8
    sched = scheduler.IluMooncakeStoreScheduler(
        cfg,
        NS(
            kv_cache_groups=p.groups,
            prefix_cacheable_group_ids=tuple(range(len(p.groups))),
            prefix_cacheable_groups=p.groups,
        ),
    )
    req = NS(
        request_id="next",
        num_tokens=4501,
        prompt_token_ids=[1] * 4501,
        block_hashes=_hashes(),
    )
    child = NS(
        get_num_new_matched_tokens=sched.get_num_new_matched_tokens,
        update_state_after_alloc=sched.update_state_after_alloc,
        update_connector_output=sched.update_connector_output,
    )
    push = NS(
        get_num_new_matched_tokens=lambda *_: (0, False),
        update_state_after_alloc=lambda *_: None,
        update_connector_output=lambda *_: None,
    )
    multi = object.__new__(MultiConnector)
    multi._connectors = [push, child]
    multi._requests_to_connector = {}
    assert multi.get_num_new_matched_tokens(req, 1024) == (3072, True)
    multi.update_state_after_alloc(req, NS(get_block_ids=lambda **_: p.ids), 3072)
    step = NS(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(req_ids=[]),
        num_scheduled_tokens={},
    )
    (job,) = sched.build_connector_meta(step).requests
    assert job.load_spec.can_load and not job.can_save
    failure = NS(
        invalid_block_ids=set(),
        failed_recving={"next"},
        finished_recving=set(),
        kv_connector_worker_meta=None,
    )
    multi.update_connector_output(failure)
    tracker = sched._request_trackers["next"]
    assert not tracker.allocated_block_ids and not tracker.num_saved_tokens
    # vLLM resets num_computed_tokens to zero on HMA failure. Probe may
    # still report the same corrupt object, even after an allocation stall.
    for local in (0, 1024):
        assert multi.get_num_new_matched_tokens(req, local) == (0, False)
        assert "next" not in sched.load_specs
    # The old id retires in the same scheduler step as a new read or cold
    # prefill. Only the retired tracker's state may be dropped.
    step.finished_req_ids.add(req.request_id)
    req = NS(**vars(req))
    client.lookup = lambda *a, **kw: NS(hit_length=new_hit, tail_key_boundaries=())
    assert multi.get_num_new_matched_tokens(req, 0) == (new_hit, bool(new_hit))
    multi.update_state_after_alloc(req, NS(get_block_ids=lambda **_: p.ids), new_hit)
    if not new_hit:
        step.scheduled_new_reqs = [
            NS(
                req_id="next",
                num_computed_tokens=0,
                block_ids=p.ids,
                prefill_token_ids=None,
                prompt_token_ids=req.prompt_token_ids,
            )
        ]
        step.num_scheduled_tokens["next"] = 4096
    meta = sched.build_connector_meta(step)
    assert meta.preempted_req_ids == {"next"}
    (new_job,) = meta.requests
    assert new_job.can_save == (new_hit == 0)
    assert (new_job.load_spec is not None) == bool(new_hit)
    assert sched._unfinished_requests["next"][0] is req
    assert sched._request_trackers["next"] is not tracker
    client.lookup = lambda *a, **kw: NS(hit_length=4096, tail_key_boundaries=())
    sched.release_streaming_turn(req.request_id)
    assert sched.get_num_new_matched_tokens(req, 0) == (4096, True)

    # The other child wins this time. Its failure must not suppress Store.
    push.get_num_new_matched_tokens = lambda *_: (2048, True)
    assert multi.get_num_new_matched_tokens(req, 0) == (2048, True)
    multi.update_state_after_alloc(req, None, 2048)
    multi.update_connector_output(failure)
    assert sched.get_num_new_matched_tokens(req, 0) == (4096, True)
    step.scheduled_new_reqs.clear()
    step.num_scheduled_tokens.clear()
    step.finished_req_ids.clear()
    sched.build_connector_meta(step)
    step.finished_req_ids.add("next")
    assert not sched.build_connector_meta(step).requests
    assert "next" not in sched._unfinished_requests
    assert "next" not in sched._request_trackers

    # A cancelled async lookup may never have called update_state_after_alloc.
    discarded = []
    client.discard = discarded.append
    sched.lookup_async = True
    reader = object.__new__(IluMooncakeStoreConnector)
    reader._decode_writer = False
    reader.connector_scheduler = sched
    assert reader.request_finished_all_groups(req, ()) == (False, None)
    assert discarded == ["next"]

    cfg.kv_transfer_config.kv_connector_extra_config["logical_store_id"] = None
    assert not ConnectorRolePolicy.from_vllm_config(cfg).load_async
    assert not ConnectorRolePolicy.from_vllm_config(
        _config(load_async=False)
    ).load_async


def test_invalid_or_missing_page_and_worker_quorum(monkeypatch):
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    sched, _, out, pinned = _scheduler(monkeypatch, d)
    sched._num_workers = 2
    good = out.kv_connector_block_state.get_block_ids
    for page in ([], [0] * 8):
        out.kv_connector_block_state.get_block_ids = lambda _, p=page: (
            [999],
            p,
            *d.ids[1:],
        )
        assert not sched.build_connector_meta(out).requests and not pinned
    out.kv_connector_block_state.get_block_ids = good
    (job,) = sched.build_connector_meta(out).requests
    _ack(sched, job)
    assert pinned
    _ack(sched, job)
    assert not pinned
    with pytest.raises(ValueError, match="outside"):
        d.dbs[0].store_layout.prepare_values([(0, 512)], [1000], [0])
    with pytest.raises(ValueError, match="complete"):
        d.dbs[0].store_layout.prepare_values([(0, 511)], [1], [0])


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_in_flight_tokens", 1),
        ("num_output_placeholders", 1),
        ("num_tokens", 3071),
        ("num_stale_output_tokens", 1),
        ("drop_stale_output", True),
        ("block_hashes", _hashes()[:11]),
    ],
)
def test_only_confirmed_blocks(monkeypatch, field, value):
    d = _stage(monkeypatch, _Store())
    sched, req, out, pinned = _scheduler(monkeypatch, d)
    req.num_computed_tokens = 3072
    setattr(req, field, value)
    assert not sched.build_connector_meta(out).requests and not pinned


def test_budget_final_and_release(monkeypatch):
    d = _stage(monkeypatch, _Store())
    sched, req, out, pinned = _scheduler(monkeypatch, d, max_writeback_jobs=1)
    req.num_computed_tokens = 2501
    assert not sched.build_connector_meta(out).requests
    req.num_computed_tokens = 3072
    (job,) = sched.build_connector_meta(out).requests
    req.num_computed_tokens = 4096
    assert not sched.build_connector_meta(out).requests
    _ack(sched, job)
    sched.finish_writeback(req, ([999], *d.ids))
    assert pinned
    out.finished_req_ids.add("turn")
    (final,) = sched.build_connector_meta(out).requests
    assert final.writeback_start == 3072 and final.store_job_id != job.store_job_id
    _ack(sched, job)
    assert pinned
    _ack(sched, final)
    assert not pinned and not sched.has_pending_push_work()


def test_writeback_policy_and_multi_replay():
    cfg = _config()
    policy = ConnectorRolePolicy.from_vllm_config(cfg)
    assert policy.decode_writer and policy.can_put and not policy.enable_lookup
    assert not ConnectorRolePolicy.from_vllm_config(
        _config(logical_store_id=None)
    ).decode_writer
    for opts in (
        {"enable_lookup": True},
        {"consumer_is_to_put": True},
        {"contribute_memory": True},
        {"save_decode_cache": False},
        {"logical_store_id": " "},
    ):
        with pytest.raises(ValueError):
            ConnectorRolePolicy.from_vllm_config(_config(**opts))
    calls = []

    def child(hit, writer):
        return NS(
            prefix_replay_alignment=2 if hit else None,
            _decode_writer=writer,
            get_num_new_matched_tokens=lambda *_: (hit, bool(hit)),
            update_state_after_alloc=lambda r, b, n: calls.append((b, n)),
        )

    multi = object.__new__(MultiConnector)
    multi._connectors = [child(2501, False), child(0, True)]
    multi._requests_to_connector = {}
    req = NS(
        request_id="1",
        num_prompt_tokens=2501,
        kv_transfer_params=dict(do_remote_prefill=True, transfer_id="p"),
    )
    sched = NS(connector=multi, block_size=1024)
    assert multi.get_num_new_matched_tokens(req, 0) == (2501, True)
    assert _align_remote_hit(sched, req, 2501, True, 0) == (2500, True)
    multi.update_state_after_alloc(req, "blocks", 2500)
    assert calls == [("blocks", 2500), ("blocks", 0)]
    multi._connectors[1]._decode_writer = False
    assert _align_remote_hit(sched, req, 2501, True, 0) == (2048, True)


def test_multi_keeps_push_finish_and_routes_only_store_ack(monkeypatch):
    d = _stage(monkeypatch, _Store(), fill=True)
    sched, req, step, pinned = _scheduler(monkeypatch, d)
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    writer = object.__new__(IluMooncakeStoreConnector)
    writer._decode_writer = True
    writer.connector_scheduler = sched
    seen = []
    push = NS(
        request_finished_all_groups=lambda *_: (True, {"transfer_id": "push"}),
        build_connector_meta=lambda _: "send",
        update_connector_output=lambda out: seen.append(out.kv_connector_worker_meta),
        has_pending_push_work=lambda: False,
    )
    multi = object.__new__(MultiConnector)
    multi._connectors = [push, writer]
    multi._all_support_hma = True
    multi._requests_to_connector = {"turn": 0}
    multi._extra_async_saves = {}
    assert multi.request_finished_all_groups(req, ([999], *d.ids)) == (
        True,
        {"transfer_id": "push"},
    )
    assert not multi._requests_to_connector and not multi._extra_async_saves
    assert multi.has_pending_push_work() and pinned
    step.finished_req_ids.add("turn")
    first, second = multi.build_connector_meta(step).metadata
    assert first == "send"
    (job,) = second.requests
    _put(d, job)
    ack = layout.MooncakeStoreWorkerMetadata({job.store_job_id: 1})
    combined = MultiKVConnectorWorkerMetadata(metadata=(None, ack))
    output = NS(
        kv_connector_worker_meta=combined,
        kv_cache_events=None,
        failed_recving=set(),
        finished_recving=set(),
        invalid_block_ids=set(),
    )
    multi.update_connector_output(output)
    assert seen == [None] and output.kv_connector_worker_meta is combined
    assert not pinned and not multi.has_pending_push_work()


@pytest.mark.parametrize("prompt,end", [(2048, 2049), (3071, 3071), (3072, 3072)])
def test_short_eos_does_not_publish_prompt_only_or_unmaterialized_pages(
    monkeypatch, prompt, end
):
    d = _stage(monkeypatch, _Store())
    sched, req, step, pinned = _scheduler(monkeypatch, d)
    req.num_prompt_tokens = prompt
    req.num_computed_tokens = end
    req.num_tokens = end + 1
    sched.finish_writeback(req, ([999], *d.ids))
    assert not sched.build_connector_meta(step).requests and not pinned


def test_reject_missing_or_inconsistent_scale():
    with pytest.raises(ValueError):
        logical.member(
            "model.layers.2.attn",
            SOURCES,
            False,
            512,
            2,
            "u8",
            "i4g32",
            {"payload": 10},
        )
    p = logical.member(
        "model.layers.2.attn",
        SOURCES,
        False,
        512,
        2,
        "u8",
        "i4g32",
        {"payload": 10, "main_scale": 5},
    )
    alias = logical.Member(replace(p.page, scale=4), True)
    with pytest.raises(ValueError, match="incompatible"):
        logical.build_manifest(
            [((p,),), ((alias,),)],
            (2,),
            model="m",
            revision="r",
            cache_prefix="",
            hash_size=256,
            hash_algo="sha256",
        )


def _tp_page(*, total_kv, cache_dtype_str, **kwargs):
    if total_kv is None:
        return MLAAttentionSpec(cache_dtype_str=cache_dtype_str, **kwargs)
    # Exercise the full-attention registry and sharding branch with the
    # same synthetic payload/scale format. MLA specs are always replicas.
    spec = FullAttentionSpec(**kwargs)
    object.__setattr__(spec, "cache_dtype_str", cache_dtype_str)
    return spec


def _tp_inputs(tp_size, total_kv=None):
    cfg = _config()
    cfg.parallel_config.tensor_parallel_size = tp_size
    if total_kv is not None:
        cfg.model_config.use_mla = False
        cfg.model_config.get_total_num_kv_heads = lambda: total_kv
    groups, dbs, planes = [], [], []
    for layer in SOURCES:
        for indexer in (False, True):
            name = f"model.layers.{layer}.attn" + (
                ".indexer.k_cache" if indexer else ""
            )
            tps = 1 if layer == 20 else 2
            bs = (512 if indexer else 256) * tps
            spec = _tp_page(
                total_kv=total_kv,
                block_size=bs,
                num_kv_heads=1,
                head_size=128 if indexer else 512,
                dtype=torch.uint8,
                tokens_per_state=tps,
                cache_dtype_str="int8_indexer_split" if indexer else "i4g32",
            )
            groups.append(
                NS(layer_names=[name], kv_cache_spec=spec, is_eagle_group=False)
            )
            dbs.append(
                layout.ChunkedTokenDatabase(
                    layout.KeyMetadata("model", 0, 0, 0, 0, len(dbs)), bs, HBS
                )
            )
            row = []
            for kind, size in (
                ("payload", 13),
                ("index_scale" if indexer else "main_scale", 7),
            ):
                buf = ctypes.create_string_buffer(4 * size)
                addr = ctypes.addressof(buf)
                row.append(
                    layout.StoreRegion(kind, name, addr, len(buf), addr, size, size)
                )
            planes.append(row)
    return cfg, groups, dbs, planes


def _bind_tp_rank(monkeypatch, tp_rank, tp_size, total_kv=None, revision="revision"):
    cfg, groups, dbs, planes = _tp_inputs(tp_size, total_kv)

    def gather(target, value, group):
        assert group == "tp"
        for r in range(tp_size):
            if r == tp_rank:
                target[r] = value
            elif total_kv is not None and total_kv <= tp_size:
                target[r] = tuple(
                    tuple(replace(m, shard=r) for m in members) for members in value
                )
            else:
                target[r] = tuple(
                    tuple(replace(m, replica=(r != 0)) for m in members)
                    for members in value
                )

    monkeypatch.setattr(layout, "get_skip_layers", lambda: frozenset())
    monkeypatch.setattr(
        layout,
        "get_tp_group",
        lambda: NS(world_size=tp_size, rank_in_group=tp_rank, cpu_group="tp"),
    )
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    layout.bind_logical_layouts(cfg, groups, dbs, planes, revision)
    return dbs


def test_logical_tp_replicas_share_one_writer_and_namespace(monkeypatch):
    rank0 = _bind_tp_rank(monkeypatch, 0, 2)[0]
    rank1 = _bind_tp_rank(monkeypatch, 1, 2)[0]
    tp1 = _bind_tp_rank(monkeypatch, 0, 1)[0]
    r0, r1, single = (
        rank0.store_layout,
        rank1.store_layout,
        tp1.store_layout,
    )
    namespace = rank0.metadata.store_namespace
    assert namespace.startswith("@ilu_mc_dsv41_v2:")
    assert rank1.metadata.store_namespace == tp1.metadata.store_namespace == namespace
    assert r0.put_shard_ids
    assert r1.put_shard_ids == ()
    chunk_hash = bytes(range(32))
    keys = [r0.key_for(0, chunk_hash), r1.key_for(0, chunk_hash)]
    assert keys[0] == keys[1] == single.key_for(0, chunk_hash)
    assert "@tp0" not in keys[0] and "@tp_rank:" not in keys[0]
    assert r0.lookup_key_prefixes(()) == r1.lookup_key_prefixes(())
    assert len(r0.lookup_key_prefixes(())) == len(r0._ids)


def test_logical_tp_shards_isolate_keys_and_require_every_shard(monkeypatch):
    rank0 = _bind_tp_rank(monkeypatch, 0, 2, total_kv=2)[0]
    rank1 = _bind_tp_rank(monkeypatch, 1, 2, total_kv=2)[0]
    tp1 = _bind_tp_rank(monkeypatch, 0, 1, total_kv=2)[0]
    s0, s1 = rank0.store_layout, rank1.store_layout
    assert rank0.metadata.store_namespace == rank1.metadata.store_namespace
    assert rank0.metadata.store_namespace != tp1.metadata.store_namespace
    chunk_hash = bytes(range(32))
    k0, k1 = s0.key_for(0, chunk_hash), s1.key_for(0, chunk_hash)
    assert k0 != k1
    assert "@s0of2@" in k0 and "@s1of2@" in k1
    assert s0.put_shard_ids == s1.put_shard_ids == (0,)
    required0 = set(s0.lookup_key_prefixes(()))
    required1 = set(s1.lookup_key_prefixes(()))
    assert required0 == required1
    assert any("@s0of2@" in prefix for prefix in required0)
    assert any("@s1of2@" in prefix for prefix in required0)
    assert len(required0) == 2 * len(rank0.store_layout._ids)


def test_logical_tp_exchange_rejects_inconsistent_peer(monkeypatch):
    cfg, groups, dbs, planes = _tp_inputs(2)

    def gather(target, value, group):
        assert group == "tp"
        peer = tuple(
            tuple(
                replace(m, page=replace(m.page, scale=m.page.scale + 1))
                for m in members
            )
            for members in value
        )
        target[:] = [value, peer]

    monkeypatch.setattr(layout, "get_skip_layers", lambda: frozenset())
    monkeypatch.setattr(
        layout,
        "get_tp_group",
        lambda: NS(world_size=2, rank_in_group=0, cpu_group="tp"),
    )
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="incompatible"):
        layout.bind_logical_layouts(cfg, groups, dbs, planes, "revision")


def _output(meta):
    return NS(
        invalid_block_ids=set(),
        failed_recving=set(),
        finished_recving=set(),
        kv_connector_worker_meta=meta,
    )


@pytest.mark.parametrize("legacy_first", [True, False])
def test_named_and_anonymous_completion_cannot_mix(monkeypatch, legacy_first):
    d = _stage(monkeypatch, _Store(), fill=True)
    sched, _, out, pinned = _scheduler(monkeypatch, d)
    sched._num_workers = 2
    (job,) = sched.build_connector_meta(out).requests
    i = job.store_job_id
    named = layout.MooncakeStoreWorkerMetadata(
        {i: 2}, {i: ("engine:dp0:r0", "engine:dp0:r0")}
    )
    anonymous = layout.MooncakeStoreWorkerMetadata({i: 1})
    a, b = (anonymous, named) if legacy_first else (named, anonymous)
    sched.update_connector_output(_output(a))
    assert pinned and sched.has_pending_push_work()
    with pytest.raises(RuntimeError, match="mixed"):
        sched.update_connector_output(_output(b))
    assert pinned and sched.has_pending_push_work()
    with pytest.raises(RuntimeError, match="mixed"):
        a.aggregate(b)


def test_duplicate_worker_completion_cannot_release_pinned_pages(monkeypatch):
    d = _stage(monkeypatch, _Store(), fill=True)
    sched, _, out, pinned = _scheduler(monkeypatch, d)
    sched._num_workers = 2
    (job,) = sched.build_connector_meta(out).requests
    d.send.worker_id = "engine:dp0:r0"
    d.worker.kv_send_thread = d.send
    d.send.add_request(job)
    d.send._handle_request(d.send.request_queue.get_nowait())
    ack = d.worker.build_connector_worker_meta()
    assert ack.completed_saves == {job.store_job_id: 1}
    assert ack.completed_by == {job.store_job_id: ("engine:dp0:r0",)}
    sched.update_connector_output(_output(ack))
    assert pinned and sched.has_pending_push_work()
    sched.update_connector_output(_output(ack))
    assert pinned and sched.has_pending_push_work()
    dup = layout.MooncakeStoreWorkerMetadata(
        {job.store_job_id: 1}, {job.store_job_id: ("engine:dp0:r0",)}
    )
    merged = layout.MooncakeStoreWorkerMetadata().aggregate(dup).aggregate(dup)
    assert merged.completed_by[job.store_job_id] == ("engine:dp0:r0",)
    assert merged.completed_saves[job.store_job_id] == 1
    second = layout.MooncakeStoreWorkerMetadata(
        {}, {job.store_job_id: ("engine:dp0:r1",)}
    )
    sched.update_connector_output(_output(second))
    assert not pinned and not sched.has_pending_push_work()
    sched.update_connector_output(_output(second))
    assert not pinned


def test_sender_reports_worker_identity_once(monkeypatch):
    d = _stage(monkeypatch, _Store(), fill=True)
    d.send.worker_id = "engine:dp0:r0"
    job = layout.ReqMeta(
        "dup",
        2048,
        d.ids,
        _hashes(),
        can_save=True,
        store_job_id=9,
        writeback_start=2048,
    )
    d.send.add_request(job)
    d.send.request_queue.get_nowait()
    d.send.finish_store_job(job)
    d.send.finish_store_job(job)
    assert d.send.take_completed_reports() == (
        {9: 1},
        {9: ("engine:dp0:r0",)},
    )
    stopped = _stage(monkeypatch, _Store(), fill=True)
    stopped.send.worker_id = "engine:dp0:r1"
    stopped.send.enqueue_stop()
    rejected = layout.ReqMeta(
        "late",
        2048,
        stopped.ids,
        _hashes(),
        can_save=True,
        store_job_id=10,
        writeback_start=2048,
    )
    stopped.send.add_request(rejected)
    assert stopped.send.take_completed_reports() == (
        {10: 1},
        {10: ("engine:dp0:r1",)},
    )


def _mesh_pattern(seed, layer, indexer, plane, bid, size):
    tag = f"{seed}:{layer}:{int(indexer)}:{plane}:{bid}".encode()
    return hashlib.shake_128(tag).digest(size)


def _mesh_stage(
    monkeypatch,
    store,
    *,
    tp_rank=0,
    tp_size=1,
    total_kv=None,
    local_seed=0,
    expect_seed=0,
    revision="revision",
    cache_prefix="",
):
    cfg = _config()
    cfg.parallel_config.tensor_parallel_size = tp_size
    if total_kv is not None:
        cfg.model_config.use_mla = False
        cfg.model_config.get_total_num_kv_heads = lambda: total_kv
    groups, dbs, planes, buffers, expected = [], [], [], [], []
    for layer in SOURCES:
        for indexer in (False, True):
            name = f"model.layers.{layer}.attn" + (
                ".indexer.k_cache" if indexer else ""
            )
            tps = 1 if layer == 20 else 2
            bs = (512 if indexer else 256) * tps
            spec = _tp_page(
                total_kv=total_kv,
                block_size=bs,
                num_kv_heads=1,
                head_size=128 if indexer else 512,
                dtype=torch.uint8,
                tokens_per_state=tps,
                cache_dtype_str="int8_indexer_split" if indexer else "i4g32",
            )
            groups.append(
                NS(layer_names=[name], kv_cache_spec=spec, is_eagle_group=False)
            )
            dbs.append(
                layout.ChunkedTokenDatabase(
                    layout.KeyMetadata(
                        "model",
                        0,
                        0,
                        0,
                        0,
                        len(dbs),
                        cache_prefix=cache_prefix,
                    ),
                    bs,
                    HBS,
                )
            )
            nblocks = 4096 // bs
            row = []
            for number, (kind, size) in enumerate(
                (
                    ("payload", 13),
                    ("index_scale" if indexer else "main_scale", 7),
                )
            ):
                stride = size + 4 + tp_rank + number
                buf = ctypes.create_string_buffer((nblocks + 1) * stride)
                addr = ctypes.addressof(buf)
                buffers.append(buf)
                row.append(
                    layout.StoreRegion(
                        kind, name, addr, len(buf), addr + 1, stride, size
                    )
                )
                want = bytearray(b"\xa5") * len(buf)
                have = bytearray(b"\xa5") * len(buf)
                for bid in range(1, nblocks + 1):
                    start = bid * stride + 1
                    want[start : start + size] = _mesh_pattern(
                        expect_seed, layer, indexer, kind, bid, size
                    )
                    have[start : start + size] = _mesh_pattern(
                        local_seed, layer, indexer, kind, bid, size
                    )
                expected.append(bytes(want))
                buf.raw = bytes(have)
            planes.append(row)
    if tp_size > 1:

        def gather(target, value, group):
            assert group == "tp"
            for r in range(tp_size):
                if r == tp_rank:
                    target[r] = value
                elif total_kv is not None and total_kv <= tp_size:
                    target[r] = tuple(
                        tuple(replace(m, shard=r) for m in members) for members in value
                    )
                else:
                    target[r] = tuple(
                        tuple(replace(m, replica=(r != 0)) for m in members)
                        for members in value
                    )

        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
        monkeypatch.setattr(
            layout,
            "get_tp_group",
            lambda: NS(world_size=tp_size, rank_in_group=tp_rank, cpu_group="tp"),
        )
    monkeypatch.setattr(layout, "get_skip_layers", lambda: frozenset())
    layout.bind_logical_layouts(cfg, groups, dbs, planes, revision)
    coord = MooncakeStoreCoordinator(groups, WIDTH, HBS)
    active = [d.store_layout.has_regions for d in dbs]
    send = threads.KVCacheStoreSendingThread(
        store,
        coord,
        dbs,
        WIDTH,
        tp_rank,
        [1] * len(groups),
        "kv_both",
        threading.Event(),
        group_participates=active,
        enable_group_semantics=True,
        supports_group_ids=True,
        replicate_config=NS(),
    )
    recv = threads.KVCacheStoreRecvingThread(
        store,
        coord,
        dbs,
        WIDTH,
        tp_rank,
        threading.Event(),
        group_participates=active,
        is_hma_required=True,
    )
    worker = object.__new__(IluMooncakeStoreWorker)
    worker._capacity_only = worker._decode_writer = False
    worker._logical_store_id = revision
    worker.store, worker.token_dbs, worker._kv_cache_groups = store, dbs, groups
    worker.hash_block_size = HBS
    worker._lookup_key_prefixes = tuple(
        d.store_layout.lookup_key_prefixes(()) for d in dbs
    )
    worker.lookup_probe_without_lease = True
    worker._record_kv_connector_operation = lambda *a, **kw: None
    worker.coord = coord
    return NS(
        dbs=dbs,
        groups=groups,
        buffers=buffers,
        expected=expected,
        send=send,
        recv=recv,
        worker=worker,
        ids=tuple(list(range(1, 1 + 4096 // db.block_size)) for db in dbs),
    )


def test_logical_tp_replica_roundtrip_both_directions(monkeypatch):
    for writer_tp, reader_tp in ((2, 1), (1, 2)):
        store = _Store()
        writers = [
            _mesh_stage(
                monkeypatch,
                store,
                tp_rank=rank,
                tp_size=writer_tp,
                local_seed=rank,
                expect_seed=0,
            )
            for rank in range(writer_tp)
        ]
        for rank, stage in enumerate(writers):
            _put(
                stage,
                layout.ReqMeta(
                    f"w{rank}",
                    4096,
                    stage.ids,
                    _hashes(),
                    can_save=True,
                    store_job_id=1,
                ),
            )
        keys = sum(len(range(1, 1 + 4096 // db.block_size)) for db in writers[0].dbs)
        assert len(store.puts) == keys == len(set(store.puts)) == len(store.values)
        assert not any("@tp0" in key for key in store.values)
        # Replaying the same pages is a zero-write reentry.
        _put(
            writers[0],
            layout.ReqMeta(
                "again",
                4096,
                writers[0].ids,
                _hashes(),
                can_save=True,
                store_job_id=2,
            ),
        )
        assert len(store.puts) == keys
        for rank in range(reader_tp):
            reader = _mesh_stage(
                monkeypatch,
                store,
                tp_rank=rank,
                tp_size=reader_tp,
                local_seed=5 + rank,
                expect_seed=0,
            )
            assert reader.worker.lookup(4582, _hashes()).hit_length == 4096
            assert _load(reader) == ({"next"}, set())
            assert [b.raw for b in reader.buffers] == reader.expected
            assert (
                _stage(monkeypatch, store, revision="other")
                .worker.lookup(4582, _hashes())
                .hit_length
                == 0
            )


def test_logical_sharded_tp_roundtrip_requires_every_shard(monkeypatch):
    store = _Store()
    shards = [
        _mesh_stage(
            monkeypatch,
            store,
            tp_rank=rank,
            tp_size=2,
            total_kv=2,
            local_seed=rank,
            expect_seed=rank,
        )
        for rank in range(2)
    ]
    for rank, stage in enumerate(shards):
        _put(
            stage,
            layout.ReqMeta(
                f"s{rank}",
                4096,
                stage.ids,
                _hashes(),
                can_save=True,
                store_job_id=1,
            ),
        )
    keys = sum(len(range(1, 1 + 4096 // db.block_size)) for db in shards[0].dbs)
    assert len(store.puts) == 2 * keys == len(set(store.puts))
    assert any("@s0of2@" in key for key in store.values)
    assert any("@s1of2@" in key for key in store.values)
    assert shards[0].expected[0] != shards[1].expected[0]
    readers = [
        _mesh_stage(
            monkeypatch,
            store,
            tp_rank=rank,
            tp_size=2,
            total_kv=2,
            local_seed=9,
            expect_seed=rank,
        )
        for rank in range(2)
    ]
    for reader in readers:
        assert reader.worker.lookup(4582, _hashes()).hit_length == 4096
        assert _load(reader) == ({"next"}, set())
        assert [b.raw for b in reader.buffers] == reader.expected
    missing = next(
        key
        for key in store.values
        if "@s1of2@" in key and ".2.attn@" in key and key.endswith(_hashes()[5].hex())
    )
    saved = store.values.pop(missing)
    hit = readers[0].worker.lookup(4582, _hashes()).hit_length
    assert 0 < hit < 4096 and hit % WIDTH == 0
    assert _load(readers[1]) == ({"next"}, {"next"})
    store.values[missing] = saved
    assert readers[0].worker.lookup(4582, _hashes()).hit_length == 4096
    assert _load(readers[1]) == ({"next"}, set())
    assert [b.raw for b in readers[1].buffers] == readers[1].expected


_PP_ENTRIES = (
    (2, False, 0),
    (2, True, 0),
    (8, False, 0),
    (8, True, 0),
    (14, False, 0),
    (14, True, 0),
    (16, False, 1),
    (16, True, 1),
    (20, False, 1),
    (20, True, 1),
)


def _mesh_pp_stage(
    monkeypatch,
    store,
    *,
    pp_rank,
    tp_rank,
    pp_size=2,
    tp_size=2,
    local_seed=0,
    expect_seed=0,
    revision="revision",
):
    cfg = _config()
    cfg.parallel_config.pipeline_parallel_size = pp_size
    cfg.parallel_config.tensor_parallel_size = tp_size
    skipped = set()
    info = []
    for layer, indexer, owner_pp in _PP_ENTRIES:
        canonical = max(s for s in SOURCES if s <= layer)
        name = f"model.layers.{layer}.attn" + (".indexer.k_cache" if indexer else "")
        if layer != canonical:
            skipped.add(name)
        tps = 1 if canonical == 20 else 2
        bs = (512 if indexer else 256) * tps
        fmt = "int8_indexer_split" if indexer else "i4g32"
        spec = MLAAttentionSpec(
            block_size=bs,
            num_kv_heads=1,
            head_size=128 if indexer else 512,
            dtype=torch.uint8,
            tokens_per_state=tps,
            cache_dtype_str=fmt,
        )
        info.append((layer, indexer, owner_pp, canonical, name, bs, tps, fmt, spec))
    projections = {}
    for p in range(pp_size):
        for r in range(tp_size):
            members = []
            for layer, indexer, owner_pp, canonical, name, bs, tps, fmt, _ in info:
                if owner_pp != p:
                    members.append(())
                    continue
                forwarder = layer != canonical
                replica = forwarder or r != 0
                scale = "index_scale" if indexer else "main_scale"
                members.append(
                    (
                        logical.member(
                            name,
                            SOURCES,
                            replica,
                            bs,
                            tps,
                            str(torch.uint8),
                            fmt,
                            {"payload": 13, scale: 7},
                            forwarder=forwarder,
                        ),
                    )
                )
            projections[(p, r)] = tuple(members)

    def gather(target, value, group):
        if group == "tp":
            assert value == projections[(pp_rank, tp_rank)]
            target[:] = [projections[(pp_rank, r)] for r in range(tp_size)]
            return
        assert group == "pp"
        merged = tuple(
            tuple(m for r in range(tp_size) for m in projections[(pp_rank, r)][g])
            for g in range(len(info))
        )
        assert value == merged
        target[:] = [
            tuple(
                tuple(m for r in range(tp_size) for m in projections[(p, r)][g])
                for g in range(len(info))
            )
            for p in range(pp_size)
        ]

    groups, dbs, planes, buffers, expected = [], [], [], [], []
    for gid, (
        layer,
        indexer,
        owner_pp,
        canonical,
        name,
        bs,
        tps,
        fmt,
        spec,
    ) in enumerate(info):
        groups.append(
            NS(
                layer_names=[name] if owner_pp == pp_rank else [],
                kv_cache_spec=spec,
                is_eagle_group=False,
            )
        )
        dbs.append(
            layout.ChunkedTokenDatabase(
                layout.KeyMetadata("model", 0, 0, 0, 0, gid), bs, HBS
            )
        )
        row = []
        if owner_pp == pp_rank:
            nblocks = 4096 // bs
            for number, (kind, size) in enumerate(
                (
                    ("payload", 13),
                    ("index_scale" if indexer else "main_scale", 7),
                )
            ):
                stride = size + 4 + pp_rank + tp_rank + number
                buf = ctypes.create_string_buffer((nblocks + 1) * stride)
                addr = ctypes.addressof(buf)
                buffers.append(buf)
                row.append(
                    layout.StoreRegion(
                        kind, name, addr, len(buf), addr + 1, stride, size
                    )
                )
                want = bytearray(b"\xa5") * len(buf)
                have = bytearray(b"\xa5") * len(buf)
                for bid in range(1, nblocks + 1):
                    start = bid * stride + 1
                    want[start : start + size] = _mesh_pattern(
                        expect_seed, canonical, indexer, kind, bid, size
                    )
                    have[start : start + size] = _mesh_pattern(
                        local_seed, canonical, indexer, kind, bid, size
                    )
                expected.append(bytes(want))
                buf.raw = bytes(have)
        planes.append(row)
    monkeypatch.setattr(layout, "get_skip_layers", lambda: frozenset(skipped))
    monkeypatch.setattr(
        layout,
        "get_tp_group",
        lambda: NS(world_size=tp_size, rank_in_group=tp_rank, cpu_group="tp"),
    )
    monkeypatch.setattr(
        layout,
        "get_pp_group",
        lambda: NS(world_size=pp_size, rank_in_group=pp_rank, cpu_group="pp"),
    )
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    layout.bind_logical_layouts(cfg, groups, dbs, planes, revision)
    coord = MooncakeStoreCoordinator(groups, WIDTH, HBS)
    active = [d.store_layout.has_regions for d in dbs]
    send = threads.KVCacheStoreSendingThread(
        store,
        coord,
        dbs,
        WIDTH,
        tp_rank,
        [1] * len(groups),
        "kv_both",
        threading.Event(),
        group_participates=active,
        enable_group_semantics=True,
        supports_group_ids=True,
        replicate_config=NS(),
    )
    recv = threads.KVCacheStoreRecvingThread(
        store,
        coord,
        dbs,
        WIDTH,
        tp_rank,
        threading.Event(),
        group_participates=active,
        is_hma_required=True,
    )
    worker = object.__new__(IluMooncakeStoreWorker)
    worker._capacity_only = worker._decode_writer = False
    worker._logical_store_id = revision
    worker.store, worker.token_dbs, worker._kv_cache_groups = store, dbs, groups
    worker.hash_block_size = HBS
    worker._lookup_key_prefixes = tuple(
        d.store_layout.lookup_key_prefixes(()) for d in dbs
    )
    worker.lookup_probe_without_lease = True
    worker._record_kv_connector_operation = lambda *a, **kw: None
    worker.coord = coord
    return NS(
        dbs=dbs,
        groups=groups,
        buffers=buffers,
        expected=expected,
        send=send,
        recv=recv,
        worker=worker,
        ids=tuple(list(range(1, 1 + 4096 // db.block_size)) for db in dbs),
    )


def test_logical_pp_tp_combined_forwarder_roundtrip(monkeypatch):
    store = _Store()
    ranks = [
        _mesh_pp_stage(
            monkeypatch,
            store,
            pp_rank=pp_rank,
            tp_rank=tp_rank,
            local_seed=0 if tp_rank == 0 else 9 + pp_rank,
            expect_seed=0,
        )
        for pp_rank in range(2)
        for tp_rank in range(2)
    ]
    for stage in ranks:
        _put(
            stage,
            layout.ReqMeta(
                "prompt",
                4096,
                stage.ids,
                _hashes(),
                can_save=True,
                store_job_id=1,
            ),
        )
    assert len(store.puts) == 60 == len(set(store.puts)) == len(store.values)
    assert not any(".16." in key for key in store.values)
    assert not any("@tp0" in key for key in store.values)
    for stage in ranks:
        assert stage.worker.lookup(4582, _hashes()).hit_length == 4096
    for stage in ranks:
        assert _load(stage) == ({"next"}, set())
        assert [b.raw for b in stage.buffers] == stage.expected
    assert len(store.gets) == 4 * 36
    assert (
        _mesh_pp_stage(
            monkeypatch,
            store,
            pp_rank=0,
            tp_rank=0,
            revision="other",
        )
        .worker.lookup(4582, _hashes())
        .hit_length
        == 0
    )


def test_logical_reader_same_step_req_id_reuse_clears_stale_failure_state(monkeypatch):
    """#109303/#109317: per-Request failure tracking lets reused req_id query Store on first lookup."""
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    sched, req, out, _pinned = _scheduler(monkeypatch, d)
    sched._logical_reader = True
    sched.decode_writer = False
    sched.enable_lookup = True
    req.prompt_token_ids = list(range(WIDTH))
    req.num_tokens = WIDTH + 1
    rid = req.request_id
    lookup_calls: list[str] = []
    sched.client = NS(
        discard=lambda _rid: None,
        lookup=lambda r_id, _t, _h, non_block=False: (
            lookup_calls.append(r_id) or NS(hit_length=WIDTH, tail_key_boundaries=())
        ),
    )

    # 0. (#109317) R1 fails external hit; before finished_req_ids is processed:
    #    (a) Same Request object R1 is STILL suppressed from re-querying Store.
    #    (b) New Request object R2 reusing the same req_id queries Store on its
    #        VERY FIRST lookup (before build_connector_meta runs).
    sched.mark_failed_external_hit(rid)
    sched.discard_pending_lookup(rid)
    assert sched.suppress_or_short_circuit(rid, request=req) is True
    assert sched.get_num_new_matched_tokens(req, 0) == (0, False)
    assert lookup_calls == []

    req2 = NS(
        request_id=rid,
        prompt_token_ids=list(range(WIDTH)),
        num_tokens=WIDTH + 1,
        block_hashes=req.block_hashes,
    )
    assert sched.suppress_or_short_circuit(rid, request=req2) is False
    matched, _async = sched.get_num_new_matched_tokens(req2, 0)
    assert matched == WIDTH
    assert lookup_calls == [rid]

    stale_load = object()
    # 1. Reused req_id with real LoadSpec(can_load=True): old stale async load
    #    and failed-hit state are cleared before the new async load is emitted.
    sched._pending_async_loads = {rid: stale_load}
    sched._failed_external_hit_reqs = {rid}
    sched._reader_allocations.add(rid)
    sched.load_specs[rid] = layout.LoadSpec(
        vllm_cached_tokens=0, kvpool_cached_tokens=WIDTH, can_load=True
    )
    out.finished_req_ids.add(rid)
    out.scheduled_new_reqs = []
    out.scheduled_cached_reqs = NS(
        req_ids=[],
        new_block_ids=[],
        num_computed_tokens=[],
        resumed_from_preemption=[],
    )

    meta = sched.build_connector_meta(out)
    assert rid not in sched._failed_external_hit_reqs
    assert sched._pending_async_loads.get(rid) is not stale_load
    assert any(r.req_id == rid and r.load_spec is not None for r in meta.requests)
    assert rid in getattr(meta, "preempted_req_ids", set())

    # 2. Reused req_id with can_load=False: old _pending_async_loads entry is
    #    removed rather than leaked onto the newly admitted request.
    sched._pending_async_loads = {rid: stale_load}
    sched._failed_external_hit_reqs = {rid}
    sched._reader_allocations.add(rid)
    sched.load_specs[rid] = layout.LoadSpec(
        vllm_cached_tokens=0, kvpool_cached_tokens=0, can_load=False
    )
    sched.build_connector_meta(out)
    assert rid not in sched._pending_async_loads
    assert rid not in sched._failed_external_hit_reqs

    # 3. (R2-M1) enable_lookup=False writes zero entries to _seen_lookup_requests.
    sched._seen_lookup_requests.clear()
    sched.enable_lookup = False
    r_disabled = NS(
        request_id="req-disabled-lookup",
        prompt_token_ids=list(range(WIDTH)),
        num_tokens=WIDTH + 1,
        block_hashes=req.block_hashes,
    )
    assert sched.get_num_new_matched_tokens(r_disabled, 0) == (0, False)
    assert not sched._seen_lookup_requests

    # 4. (R2-M1) Weakrefable Request objects are GC-collected even if aborted
    #    before finished_req_ids; discard_pending_lookup clears seen without
    #    breaking mark_failed_external_hit suppression; close() clears all maps.
    import gc
    import weakref

    class _WeakReq:
        def __init__(self, request_id: str) -> None:
            self.request_id = request_id
            self.prompt_token_ids = list(range(WIDTH))
            self.num_tokens = WIDTH + 1
            self.block_hashes = req.block_hashes

    sched.enable_lookup = True
    weak_r = _WeakReq("req-weak-gc")
    weak_probe = weakref.ref(weak_r)
    assert sched.get_num_new_matched_tokens(weak_r, 0)[0] == WIDTH
    assert "req-weak-gc" in sched._seen_lookup_requests
    del weak_r
    gc.collect()
    assert weak_probe() is None

    # Weakrefable Request marked failed: discard_pending_lookup clears seen
    # while keeping same-Request suppression intact, and request=None degrades safely.
    weak_fail = _WeakReq("req-weak-fail")
    assert sched.get_num_new_matched_tokens(weak_fail, 0)[0] == WIDTH
    sched.mark_failed_external_hit("req-weak-fail")
    sched.discard_pending_lookup("req-weak-fail")
    assert "req-weak-fail" not in sched._seen_lookup_requests
    assert sched.suppress_or_short_circuit("req-weak-fail", request=weak_fail) is True
    assert sched.suppress_or_short_circuit("req-weak-fail") is True
    weak_fail_new = _WeakReq("req-weak-fail")
    assert (
        sched.suppress_or_short_circuit("req-weak-fail", request=weak_fail_new) is False
    )

    # 5. (R2-M1) Non-weakrefable objects (SimpleNamespace) stay strictly bounded.
    monkeypatch.setattr(scheduler, "_MAX_TRACKED_REQUEST_REFS", 8)
    sched._seen_lookup_requests.clear()
    for idx in range(20):
        ns_r = NS(
            request_id=f"req-ns-{idx}",
            prompt_token_ids=list(range(WIDTH)),
            num_tokens=WIDTH + 1,
            block_hashes=req.block_hashes,
        )
        sched.get_num_new_matched_tokens(ns_r, 0)
    assert len(sched._seen_lookup_requests) <= 8

    # 6. (R2-M1) close() clears all tracking tables.
    sched.mark_failed_external_hit("req-close-check")
    sched.client = NS(close=lambda: None)
    sched.close()
    assert not sched._seen_lookup_requests
    assert not sched._failed_external_hit_requests
    assert not sched._failed_external_hit_reqs


def test_logical_lookup_probes_once_on_miss_and_partial_hit(monkeypatch):
    """P2 #107429/#107446: logical Store never fires a second legacy v1 probe or GET."""
    store = _Store()
    writer = _mesh_stage(
        monkeypatch, store, tp_rank=0, tp_size=1, local_seed=0, expect_seed=0
    )
    hashes = _hashes()
    probe_batches: list[list[str]] = []
    get_batches: list[list[str]] = []
    orig_probe = store.batch_is_exist
    orig_get = store.batch_get_into_multi_buffers

    def counting_probe(keys):
        probe_batches.append(list(keys))
        return orig_probe(keys)

    def counting_get(keys, addrs, sizes):
        get_batches.append(list(keys))
        return orig_get(keys, addrs, sizes)

    store.batch_is_exist = counting_probe
    store.batch_get_into_multi_buffers = counting_get

    # 1. Full miss: both fast path and generic path probe exactly ONCE (v2 only).
    reader = _mesh_stage(
        monkeypatch, store, tp_rank=0, tp_size=1, local_seed=5, expect_seed=0
    )
    assert reader.worker.lookup(4582, hashes).hit_length == 0
    assert len(probe_batches) == 1
    assert all("@ilu_mc_dsv41_v2:" in k for k in probe_batches[0])
    assert not any("@ilu_mc_dsv41_v1:" in k for k in probe_batches[0])

    probe_batches.clear()
    reader.worker.coord.eagle_group_ids.add(0)
    assert reader.worker.lookup(4582, hashes).hit_length == 0
    reader.worker.coord.eagle_group_ids.clear()
    assert len(probe_batches) == 1
    assert all("@ilu_mc_dsv41_v2:" in k for k in probe_batches[0])

    # 2. Full hit & partial/alternating hit: still probe ONCE (no v1 fallback).
    _put(
        writer,
        layout.ReqMeta("seed", 4096, writer.ids, hashes, can_save=True, store_job_id=1),
    )
    probe_batches.clear()
    assert reader.worker.lookup(4582, hashes).hit_length == 4096
    assert len(probe_batches) == 1

    # Remove keys for the second half of blocks -> partial hit, still 1 probe.
    second_half = {h.hex() for h in hashes[8:]}
    removed = {
        k: store.values.pop(k)
        for k in list(store.values)
        if k.rsplit("@", 1)[-1] in second_half
    }
    assert removed
    probe_batches.clear()
    assert reader.worker.lookup(4582, hashes).hit_length == 2 * WIDTH
    assert len(probe_batches) == 1
    assert all("@ilu_mc_dsv41_v2:" in k for k in probe_batches[0])

    probe_batches.clear()
    reader.worker.coord.eagle_group_ids.add(0)
    assert reader.worker.lookup(4582, hashes).hit_length == 2 * WIDTH
    reader.worker.coord.eagle_group_ids.clear()
    assert len(probe_batches) == 1

    # 3. GET failure/short read does NOT issue a second legacy v1 GET batch.
    store.values.update(removed)
    target = next(iter(store.values))
    saved = store.values.pop(target)
    get_batches.clear()
    assert _load(reader) == ({"next"}, {"next"})
    assert len(get_batches) == 1
    assert all("@ilu_mc_dsv41_v2:" in k for k in get_batches[0])
    store.values[target] = saved


def test_logical_page_requires_paired_scale_regions(monkeypatch):
    cfg, groups, dbs, planes = _tp_inputs(1)
    planes[0] = planes[0][:1]
    monkeypatch.setattr(layout, "get_skip_layers", lambda: frozenset())
    with pytest.raises(ValueError, match="payload and its scale"):
        layout.bind_logical_layouts(cfg, groups, dbs, planes, "revision")


def test_decode_writer_replica_rank_skips_buffer_registration_and_uses_blocking_event(
    monkeypatch,
):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        worker as worker_mod,
    )

    registered_by_rank: dict[int, list[tuple[int, int]]] = {}
    has_device_by_rank: dict[int, bool] = {}

    def _run_rank(tp_rank: int) -> tuple[list[tuple[int, int]], bool]:
        cfg, groups, dbs, planes = _tp_inputs(2)
        regs = [(1024 * (i + 1), 4096) for i in range(2)]
        reg_calls: list[tuple[int, int]] = []

        class _RegStore:
            def register_buffer(self, addr, length):
                reg_calls.append((addr, length))
                return 0

        w = object.__new__(IluMooncakeStoreWorker)
        w._capacity_only = False
        w._decode_writer = True
        w._logical_store_id = "revision"
        w._kv_cache_config = NS(num_blocks=4)
        w._kv_cache_groups = groups
        w._store_group_ids = tuple(range(len(groups)))
        w._extra_config = {}
        w.vllm_config = cfg
        w.token_dbs = dbs
        w.store = _RegStore()
        w._registered_buffer_addrs = []
        w._has_device_regions = False
        w.rank = tp_rank
        w.dp_rank = 0
        w.pp_rank = 0
        w.tp_rank = tp_rank
        w.tp_size = 2
        w.pp_size = 1
        w.pcp_size = 1
        w.dcp_size = 1
        w._group_pp_owners = tuple((0,) for _ in groups)
        w._group_tp_replication_factors = tuple(2 for _ in groups)
        w.can_put = False
        w.kv_send_thread = None
        w.kv_recv_threads = []

        def _fake_plan(*_a, **_kw):
            return planes, regs

        def _fake_gather(target, value, group):
            for r in range(2):
                target[r] = tuple(
                    tuple(replace(m, replica=(r != 0)) for m in members)
                    for members in value
                )

        monkeypatch.setattr(worker_mod, "plan_group_store_regions", _fake_plan)
        monkeypatch.setattr(layout, "get_skip_layers", lambda: frozenset())
        monkeypatch.setattr(
            layout,
            "get_tp_group",
            lambda: NS(world_size=2, rank_in_group=tp_rank, cpu_group="tp"),
        )
        monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_gather)
        w.register_kv_caches({"l0": torch.empty(1)})
        return reg_calls, w._has_device_regions

    for tp_rank in (0, 1):
        registered_by_rank[tp_rank], has_device_by_rank[tp_rank] = _run_rank(tp_rank)

    assert len(registered_by_rank[0]) == 2
    assert registered_by_rank[1] == []
    assert has_device_by_rank[1] is False

    # Verify wait_for_save constructs torch.cuda.Event(blocking=True).
    recorded: list[dict] = []

    class _FakeEvent:
        def __init__(self, **kwargs):
            recorded.append(kwargs)
            self.recorded = False

        def record(self):
            self.recorded = True

    w0 = object.__new__(IluMooncakeStoreWorker)
    w0._capacity_only = False
    w0.can_put = True
    w0._has_device_regions = True
    enqueued = []
    w0.kv_send_thread = NS(add_request=enqueued.append)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    req = layout.ReqMeta("r1", 1024, ((),), _hashes(), can_save=True, store_job_id=1)
    meta = layout.MooncakeStoreConnectorMetadata(set(), set())
    meta.requests.append(req)
    w0.wait_for_save(meta)
    assert recorded == [{"blocking": True}]
    assert enqueued == [req] and req.current_event.recorded is True


def test_prefix_replay_alignment_unwraps_any_child_order():
    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_prefix_replay_alignment as pra,
    )

    push = NS(prefix_replay_alignment=2, _decode_writer=False)
    writer = NS(_decode_writer=True)
    req = NS(
        request_id="r1",
        num_prompt_tokens=300,
        kv_transfer_params={"do_remote_prefill": True, "transfer_id": "t1"},
    )
    for order, chosen, expect in (
        ((push, writer), 0, 300),
        ((writer, push), 1, 300),
        ((writer, push, writer), 1, 300),
        ((push, NS(_decode_writer=False)), 0, 0),
    ):
        multi = NS(
            sub_connectors=order,
            _requests_to_connector={"r1": chosen},
        )
        sched = NS(block_size=1024, connector=multi)
        ext, async_flag = pra._align_remote_hit(sched, req, 300, True, 0)
        assert ext == expect
        assert async_flag is (expect > 0)


def test_preemption_clears_unfinished_id_and_preserves_failed_logical_load(monkeypatch):
    d = _stage(monkeypatch, _Store(), fill=True)
    sched, _, _, _ = _scheduler(monkeypatch, d)
    sched._decode_writer = False
    sched.decode_writer = False
    sched._logical_reader = True
    req_id = "req-preempt"
    tracker = layout.RequestTracker(
        req_id=req_id,
        token_len=2048,
        allocated_block_ids=d.ids,
        num_saved_tokens=1024,
        prefill_end_tokens=2048,
    )
    preempted_req = NS(
        request_id=req_id,
        num_tokens=2048,
        block_hashes=_hashes(),
    )
    tracker.failed_logical_load = True
    tracker.failed_logical_request = preempted_req
    sched._request_trackers[req_id] = tracker
    sched._unfinished_requests[req_id] = (preempted_req, d.ids)
    sched._unfinished_request_ids.add(req_id)
    probed: list[str] = []
    sched.enable_lookup = True
    sched.client = NS(
        discard=lambda _id: None,
        lookup=lambda r, *_a, **_kw: probed.append(r)
        or NS(hit_length=0, tail_key_boundaries=()),
    )

    sched_out = NS(
        finished_req_ids=set(),
        preempted_req_ids={req_id},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(
            req_ids=[], new_block_ids=[], num_computed_tokens=[], resumed_req_ids=set()
        ),
        num_scheduled_tokens={},
        kv_connector_block_state=None,
    )
    meta = sched.build_connector_meta(sched_out)
    assert req_id not in sched._unfinished_request_ids
    assert req_id not in meta.unfinished_request_ids
    assert tracker.failed_logical_load is True
    assert tracker.failed_logical_request is preempted_req
    # Preempted request re-entering lookup must still short-circuit (0, False)
    # even though `_unfinished_requests` was popped on preemption.
    assert sched.get_num_new_matched_tokens(preempted_req, 0) == (0, False)
    assert probed == []
    # A new Request object reusing the same req_id must NOT be blocked.
    fresh_req = NS(request_id=req_id, num_tokens=2048, block_hashes=_hashes())
    sched.get_num_new_matched_tokens(fresh_req, 0)
    assert probed == [req_id]


def test_lookup_logical_pages_short_limit_and_single_v2_probe(monkeypatch):
    store = _Store()
    reader = _mesh_stage(monkeypatch, store, tp_rank=0, tp_size=1)
    probed: list[list[str]] = []

    def _record_probe(keys):
        probed.append(list(keys))
        return [1 if i % 2 == 0 else 0 for i in range(len(keys))]

    reader.worker._probe_lookup_keys = _record_probe
    # num_tokens == WIDTH -> limit = align_lookup_length(WIDTH - 1) == 0 -> no probe
    assert reader.worker.lookup(WIDTH, _hashes()).hit_length == 0
    assert probed == []

    # Alternating hit/miss: only a single v2 probe batch is issued (no v1 fallback).
    res = reader.worker.lookup(4582, _hashes())
    assert res.hit_length == 0
    assert len(probed) == 1
    assert all("@ilu_mc_dsv41_v2:" in k for k in probed[0])


def test_get_checked_rejects_mismatched_result_length(monkeypatch):
    store = _Store()
    reader = _mesh_stage(monkeypatch, store, tp_rank=0, tp_size=1)
    reader.recv._get_and_trace = lambda *a, **kw: []
    req = layout.ReqMeta("r-short", 1024, reader.ids, _hashes(), can_save=False)
    with pytest.raises(ValueError, match="length mismatch"):
        reader.recv._get_checked(["k1", "k2"], [[1], [2]], [[8], [8]], req)


def test_model_declared_logical_kv_capability_shared_by_store_and_push():
    """R1: common Store and Push share model-registered logical KV capability."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_scheduler import (
        IluNixlPushConnectorScheduler,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.logical_kv_capability import (
        LogicalKvCapability,
        register_logical_kv_capability_provider,
        unregister_logical_kv_capability_provider,
    )

    custom_cfg = _config(ilu_enable_heterogeneous_store=True)
    custom_cfg.model_config.hf_text_config.model_type = "custom_logical_test_model"
    custom_cfg.parallel_config.pipeline_parallel_size = 2
    # Without a registered capability, explicit logical_store_id is rejected...
    with pytest.raises(ValueError, match="logical KV capability"):
        ConnectorRolePolicy.from_vllm_config(custom_cfg, decode_pp_split="20,20")
    # ...while non-logical Store preserves the original path cleanly.
    plain_cfg = _config(
        logical_store_id=None,
        save_decode_cache=False,
    )
    plain_cfg.model_config.hf_text_config.model_type = "custom_logical_test_model"
    plain_policy = ConnectorRolePolicy.from_vllm_config(plain_cfg)
    assert plain_policy.logical_store_id is None and plain_policy.decode_writer is False

    split_calls: list[str | None] = []
    fake_layout = NS(
        num_hidden_layers=40,
        kv_source_layers=(2, 8, 14, 20),
        swa_bounded_replay=True,
    )

    def _custom_provider(vllm_config):
        hf = getattr(vllm_config.model_config, "hf_text_config", None)
        if getattr(hf, "model_type", None) != "custom_logical_test_model":
            return None
        return LogicalKvCapability(
            model_family="custom_logical_test_model",
            layout=fake_layout,
            supports_logical_store=True,
            has_valid_compression_shape=True,
            validate_decode_pp_split_fn=lambda _cfg, pp_split: split_calls.append(
                pp_split
            ),
        )

    register_logical_kv_capability_provider("custom_logical_test", _custom_provider)
    try:
        # 1. Common Mooncake Store ConnectorRolePolicy consumes the model capability
        policy = ConnectorRolePolicy.from_vllm_config(
            custom_cfg, decode_pp_split="20,20"
        )
        assert policy.decode_writer is True
        assert split_calls == ["20,20"]

        # 2. Common NIXL Push scheduler shares the exact same model capability
        sched = IluNixlPushConnectorScheduler.__new__(IluNixlPushConnectorScheduler)
        sched.vllm_config = custom_cfg
        sched._pp_split = "20,20"
        assert sched._sequenced_pp_layout is fake_layout
        assert split_calls == ["20,20", "20,20"]
    finally:
        unregister_logical_kv_capability_provider("custom_logical_test")


def test_logical_d_rejects_save_decode_cache_false_alone():
    """Confirm disabling save_decode_cache alone on logical D fails fast."""
    bad_cfg = _config(save_decode_cache=False)
    with pytest.raises(ValueError, match="save decode only"):
        ConnectorRolePolicy.from_vllm_config(bad_cfg)


def test_custom_model_capability_binds_logical_layouts_without_dsv41_hf_fields(
    monkeypatch,
):
    """P2 #107430/#107447: bind_logical_layouts uses model capability, not hf.kv_source_layer_ids."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.logical_kv_capability import (
        LogicalKvCapability,
        register_logical_kv_capability_provider,
        unregister_logical_kv_capability_provider,
    )

    cfg, groups, dbs, planes = _tp_inputs(1)
    # Strip kv_source_layer_ids completely: HF config ONLY carries model_type.
    cfg.model_config.hf_text_config = NS(model_type="custom_worker_bind_model")
    cfg.model_config.hf_config = cfg.model_config.hf_text_config
    assert not hasattr(cfg.model_config.hf_text_config, "kv_source_layer_ids")

    fake_layout = NS(
        num_hidden_layers=40,
        kv_source_layers=SOURCES,
        swa_bounded_replay=True,
    )

    def _provider(vllm_config):
        hf = getattr(vllm_config.model_config, "hf_text_config", None)
        if getattr(hf, "model_type", None) != "custom_worker_bind_model":
            return None
        return LogicalKvCapability(
            model_family="custom_worker_bind_model",
            layout=fake_layout,
            supports_logical_store=True,
            has_valid_compression_shape=True,
        )

    monkeypatch.setattr(layout, "get_skip_layers", lambda: frozenset())
    # Without provider, bind_logical_layouts fails cleanly with ValueError (not AttributeError).
    with pytest.raises(ValueError, match="logical KV capability"):
        layout.bind_logical_layouts(cfg, groups, dbs, planes, "revision")

    register_logical_kv_capability_provider("custom_worker_bind_test", _provider)
    try:
        policy = ConnectorRolePolicy.from_vllm_config(cfg)
        assert policy.decode_writer is True
        layout.bind_logical_layouts(cfg, groups, dbs, planes, "revision")
        assert all(isinstance(db.store_layout, layout.LogicalStoreLayout) for db in dbs)
    finally:
        unregister_logical_kv_capability_provider("custom_worker_bind_test")


def test_logical_store_p_side_auto_kv_events_guard_end_to_end(monkeypatch):
    """P-side logical Store skips auto KV events while still rejecting explicit KV events."""
    import copy
    import json
    import re
    from pathlib import Path

    from vllm.config.kv_events import KVEventsConfig
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.distributed.kv_transfer import (
        apply_kv_transfer_registrations,
        configure_kv_transfer,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.connector import (
        IluMooncakeStoreConnector,
    )

    apply_kv_transfer_registrations()
    monkeypatch.setattr(ilu_envs, "VLLM_ILU_MOONCAKE_AUTO_KV_EVENTS", True)

    doc_path = (
        Path(__file__).resolve().parents[5]
        / "docs"
        / "design"
        / "mooncake-decode-writeback.md"
    )
    json_blocks = [
        json.loads(match.group(1))
        for match in re.finditer(
            r"```json\s*(\{.*?\})\s*```", doc_path.read_text(encoding="utf-8"), re.S
        )
    ]
    p_doc_cfg = next(
        block
        for block in json_blocks
        if block.get("kv_connector") == "MultiConnector"
        and block.get("kv_role") == "kv_producer"
    )

    def _build_p_vllm_config(kt_dict: dict, kv_events_cfg: KVEventsConfig | None):
        base = _config()
        base.parallel_config.tensor_parallel_size = 2
        base.parallel_config.pipeline_parallel_size = 8
        base.kv_transfer_config = KVTransferConfig(**kt_dict)
        base.kv_events_config = kv_events_cfg
        return base

    def _mooncake_child_config(vllm_cfg):
        pairs = MultiConnector._get_connector_classes_and_configs(vllm_cfg)
        return next(
            child_cfg for cls, child_cfg in pairs if cls is IluMooncakeStoreConnector
        )

    # 1. Documented P-side logical Store JSON with AUTO_KV_EVENTS=1 must NOT auto-enable
    # KV events, so MultiConnector child config passes ConnectorRolePolicy cleanly.
    cfg_default = _build_p_vllm_config(copy.deepcopy(p_doc_cfg), KVEventsConfig())
    configure_kv_transfer(cfg_default)
    assert cfg_default.kv_events_config is not None
    assert cfg_default.kv_events_config.enable_kv_cache_events is False
    child_default = _mooncake_child_config(cfg_default)
    policy = ConnectorRolePolicy.from_vllm_config(child_default)
    assert policy.logical_store_id == "dsv41-v1"
    assert policy.enable_lookup is True
    assert policy.can_put is True

    # 2. Explicit user --kv-events-config with enable_kv_cache_events=True must STILL
    # be preserved through configure_kv_transfer and rejected by ConnectorRolePolicy.
    cfg_explicit = _build_p_vllm_config(
        copy.deepcopy(p_doc_cfg),
        KVEventsConfig(
            enable_kv_cache_events=True,
            publisher="zmq",
            endpoint="tcp://*:5557",
        ),
    )
    configure_kv_transfer(cfg_explicit)
    assert cfg_explicit.kv_events_config.enable_kv_cache_events is True
    child_explicit = _mooncake_child_config(cfg_explicit)
    with pytest.raises(ValueError, match="no KV events"):
        ConnectorRolePolicy.from_vllm_config(child_explicit)

    # 3. Non-logical Store (without logical_store_id) STILL auto-enables ephemeral KV events.
    non_logical_dict = copy.deepcopy(p_doc_cfg)
    for sub in non_logical_dict["kv_connector_extra_config"]["connectors"]:
        if sub["kv_connector"] == "IluMooncakeStoreConnector":
            sub["kv_connector_extra_config"].pop("logical_store_id", None)
    cfg_non_logical = _build_p_vllm_config(non_logical_dict, KVEventsConfig())
    configure_kv_transfer(cfg_non_logical)
    assert cfg_non_logical.kv_events_config.enable_kv_cache_events is True
    assert cfg_non_logical.kv_events_config.publisher == "zmq"
    assert cfg_non_logical.kv_events_config.endpoint == "tcp://0.0.0.0:0"


def test_decode_writer_reset_cache_and_pause_lifecycle(monkeypatch):
    """Idle decode writer returns None (no-op) so MultiConnector reset/pause succeeds,
    while busy pinned saves, queued final writebacks, closed scheduler, non-writer
    missing client, and real RPC failures still fail closed with False.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )
    from vllm.v1.core.sched.scheduler import Scheduler as VllmScheduler
    from vllm.v1.engine.core import EngineCore

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.connector import (  # noqa: E501
        IluMooncakeStoreConnector,
    )

    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    sched, req, out, pinned = _scheduler(monkeypatch, d)
    assert sched.decode_writer is True and sched.client is None

    mc_conn = object.__new__(IluMooncakeStoreConnector)
    mc_conn._role = KVConnectorRole.SCHEDULER
    mc_conn.connector_scheduler = sched
    mc_conn._kv_cache_events = None

    push_noop = NS(reset_cache=lambda: None)
    multi = object.__new__(MultiConnector)
    multi._connectors = [push_noop, mc_conn]

    # Bind real vLLM Scheduler.reset_connector_cache and EngineCore._finish_pause
    # / _reset_caches against this exact MultiConnector instance.
    vllm_sched = object.__new__(VllmScheduler)
    vllm_sched.connector = multi
    vllm_sched.log_stats = False
    vllm_sched.connector_prefix_cache_stats = None

    calls: list[str] = []
    fake_core = object.__new__(EngineCore)
    fake_core.model_executor = NS(
        collective_rpc=lambda name: calls.append(f"rpc:{name}")
    )
    fake_core.reset_prefix_cache = (
        lambda reset_running_requests=False, reset_connector=False: (
            calls.append(f"prefix:{reset_connector}")
            or (vllm_sched.reset_connector_cache() if reset_connector else True)
        )
    )
    fake_core.reset_mm_cache = lambda: calls.append("mm")
    fake_core.reset_encoder_cache = lambda: calls.append("encoder")

    # 1. Busy writeback holds pinned blocks -> reset and pause(clear_cache=True) refuse.
    meta = sched.build_connector_meta(out)
    (job,) = meta.requests
    assert pinned and sched.has_pending_push_work()
    assert mc_conn.reset_cache() is False
    assert multi.reset_cache() is False
    assert vllm_sched.reset_connector_cache() is False
    with pytest.raises(RuntimeError, match="Failed to reset the KV connector cache"):
        EngineCore._finish_pause(fake_core, clear_cache=True)
    assert calls == ["rpc:synchronize_device", "prefix:True"]

    # 2. ACK first job, then finish request: queued final writeback also refuses reset,
    #    both when pinned and when _writeback_final is non-empty on its own.
    _ack(sched, job)
    sched._writeback_final.append(job)
    assert not pinned and mc_conn.reset_cache() is False
    assert multi.reset_cache() is False
    sched._writeback_final.clear()

    sched.finish_writeback(req, ([999], *d.ids))
    out.finished_req_ids.add(req.request_id)
    final_meta = sched.build_connector_meta(out)
    for final_job in final_meta.requests:
        assert mc_conn.reset_cache() is False
        _ack(sched, final_job)

    # 3. After all ACKs release pinned blocks -> idle writer is no-op (None),
    #    MultiConnector returns True, and pause clears all caches.
    sched._writeback_cursor["stale-req"] = 64
    assert not pinned and not sched.has_pending_push_work()
    assert mc_conn.reset_cache() is None
    assert "stale-req" not in sched._writeback_cursor
    assert multi.reset_cache() is True
    assert vllm_sched.reset_connector_cache() is True

    calls.clear()
    EngineCore._finish_pause(fake_core, clear_cache=True)
    assert calls == ["rpc:synchronize_device", "prefix:True", "mm", "encoder"]

    # 4. Closed decode writer still fails closed (False).
    sched.close()
    assert mc_conn.reset_cache() is False
    assert multi.reset_cache() is False
    assert vllm_sched.reset_connector_cache() is False

    # 5. Non-decode-writer with missing client or failing RPC still returns False.
    sched_non_writer = object.__new__(scheduler.IluMooncakeStoreScheduler)
    sched_non_writer._pinned_saves = {}
    sched_non_writer._writeback_final = []
    sched_non_writer._closed = False
    sched_non_writer.decode_writer = False
    sched_non_writer.client = None
    assert sched_non_writer.reset_store() is False

    sched_non_writer.client = NS(reset=lambda: False)
    assert sched_non_writer.reset_store() is False

    def _boom():
        raise RuntimeError("rpc failed")

    sched_non_writer.client = NS(reset=_boom)
    assert sched_non_writer.reset_store() is False

    sched_non_writer.client = NS(reset=lambda: True)
    assert sched_non_writer.reset_store() is True


def test_logical_lookup_skips_local_prefix_and_exact_boundary(monkeypatch):
    """Logical lookup trims unreachable exact-multiple tail blocks and skips
    already GPU-cached prefixes [0, start_tokens) even when Block 0 is evicted."""
    store = _Store()
    d = _stage(monkeypatch, store, fill=True)
    hashes = _hashes()
    _put(d, layout.ReqMeta("seed", 4096, d.ids, hashes, can_save=True, store_job_id=0))
    assert len(store.values) == 60  # 4 blocks x 15 keys

    reader = _stage(monkeypatch, store, 0)
    worker = reader.worker
    probed: list[list[str]] = []

    def _probe(keys, lease):
        assert lease == "none"
        probed.append(list(keys))
        return store.batch_is_exist(keys)

    monkeypatch.setattr(store, "batch_probe_key", _probe, raising=False)

    # Exact alignment multiple 4096 only probes 3 usable blocks (45 keys, not 60).
    assert worker.lookup(4096, hashes).hit_length == 3072
    assert len(probed[-1]) == 45
    assert worker.lookup(4097, hashes).hit_length == 4096
    assert len(probed[-1]) == 60
    # Combined exact-multiple boundary + local prefix skip: only block 2 (15 keys).
    assert worker.lookup(4096, hashes, start_tokens=2048).hit_length == 3072
    assert len(probed[-1]) == 15
    probed.clear()
    assert worker.lookup(WIDTH, hashes).hit_length == 0
    assert probed == []

    # With local GPU hit 2048, only suffix blocks [2048, 4096) (30 keys) are probed.
    assert worker.lookup(4582, hashes, start_tokens=2048).hit_length == 4096
    assert len(probed[-1]) == 30
    # Non-aligned start_tokens floors to WIDTH (2048).
    assert worker.lookup(4582, hashes, start_tokens=2560).hit_length == 4096
    assert len(probed[-1]) == 30
    # When local GPU hit already covers all usable blocks, zero Mooncake probes occur.
    probed.clear()
    assert worker.lookup(2500, hashes, start_tokens=2048).hit_length == 0
    assert probed == []

    # Evict blocks 0..1 (hashes[0..7]) from Mooncake while keeping blocks 2..3 alive.
    prefix_hexes = {h.hex() for h in hashes[:8]}
    for k in [k for k in store.values if k.rsplit("@", 1)[-1] in prefix_hexes]:
        del store.values[k]
    assert len(store.values) == 30

    # Probing from Block 0 misses because Block 0 was evicted.
    assert worker.lookup(4582, hashes, start_tokens=0).hit_length == 0
    # Probing from start_tokens=2048 skips evicted blocks 0..1 and hits blocks 2..3!
    probed.clear()
    assert worker.lookup(4582, hashes, start_tokens=2048).hit_length == 4096
    assert len(probed) == 1 and len(probed[0]) == 30
    assert set(probed[0]) == set(store.values)

    # If block 2 (hashes[8..11]) is also missing, return 0 (never falsely return start).
    block2_hexes = {h.hex() for h in hashes[8:12]}
    for k in [k for k in store.values if k.rsplit("@", 1)[-1] in block2_hexes]:
        del store.values[k]
    assert worker.lookup(4582, hashes, start_tokens=2048).hit_length == 0


def test_scheduler_lookup_short_circuits_unaligned_keyed_tokens(monkeypatch):
    """When hash_block_size < align (e.g. 256 < 1024) and num_computed < keyed_tokens
    < num_computed + align, Scheduler short-circuits without sending a ZMQ RPC."""
    p = _stage(monkeypatch, _Store(), 0)
    monkeypatch.setattr(
        scheduler, "resolve_kv_cache_block_sizes", lambda *_: (WIDTH, HBS)
    )
    calls = []
    discarded = []
    client = NS(
        lookup=lambda *a, **kw: (
            calls.append((a, kw)) or NS(hit_length=3072, tail_key_boundaries=())
        ),
        discard=discarded.append,
        close=lambda: None,
    )
    monkeypatch.setattr(scheduler, "LookupKeyClient", lambda _: client)
    cfg = _config(enable_lookup=True, load_async=False)
    cfg.kv_transfer_config.kv_role = "kv_both"
    cfg.parallel_config.pipeline_parallel_size = cfg.parallel_config.world_size = 8
    sched = scheduler.IluMooncakeStoreScheduler(
        cfg,
        NS(
            kv_cache_groups=p.groups,
            prefix_cacheable_group_ids=tuple(range(len(p.groups))),
            prefix_cacheable_groups=p.groups,
        ),
    )

    hashes = _hashes()
    # 9 hashes * 256 = 2304 keyed tokens: 2048 < 2304 < 3072, so keyed_tokens
    # aligned down to 1024 is 2048 <= num_computed_tokens (2048) -> 0 RPCs.
    req_short = NS(
        request_id="unaligned-keyed",
        num_tokens=3200,
        prompt_token_ids=[1] * 3200,
        block_hashes=hashes[:9],
    )
    assert sched.get_num_new_matched_tokens(req_short, 2048) == (0, False)
    assert calls == []
    assert discarded == ["unaligned-keyed"]

    # 12 hashes * 256 = 3072 keyed tokens: 3072 > 2048 -> issues RPC with start=2048.
    req_ok = NS(
        request_id="aligned-keyed",
        num_tokens=3200,
        prompt_token_ids=[1] * 3200,
        block_hashes=hashes[:12],
    )
    assert sched.get_num_new_matched_tokens(req_ok, 2048) == (1024, True)
    assert len(calls) == 1
    assert calls[0][1] == {"non_block": False, "start_tokens": 2048}
