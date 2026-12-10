"""Import current producer states and execute the remaining mixed batch."""

import contextlib
import copy
import hashlib
import json
import math
import threading
import time

import numpy as np
import torch

from vllm_iluvatar.v1.worker.prefill_state.cache_rows import (
    indexer_row_views,
    main_boundary_sources,
    restore_indexer_row,
)
from vllm_iluvatar.v1.worker.prefill_state.configuration import (
    PrefixGeometry,
    prefix_transfer_config,
    session_paths,
)
from vllm_iluvatar.v1.worker.prefill_state.decode_prefix import PrefixBuffers
from vllm_iluvatar.v1.worker.prefill_state.runtime import PrefixRuntime
from vllm_iluvatar.v1.worker.prefill_state.source_state import (
    DTYPES,
    fetch_state,
    replay_layout,
)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value) + "\n")
    tmp.replace(path)


class ConsumerPrefixState(PrefixRuntime):
    def __init__(self, runner, model):
        super().__init__(runner, model)
        self.geometry = PrefixGeometry.from_config(self.vllm_config)
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group

        ep = get_ep_group()
        self._p21_rank = ep.rank_in_group
        self._p21_dp = get_dp_group().rank_in_group
        self._p21_tp = get_tp_group().rank_in_group
        self._p21_engine = prefix_transfer_config(self.vllm_config).engine_id
        self._p21_wire, self._p21_nonce = session_paths(self.vllm_config)
        self._p21_result = self._p21_wire / "decode"
        self._p21_lock = threading.Lock()
        self._p21_obs_lock = threading.Lock()
        self._p21_stop = threading.Event()
        self._p21_wake = threading.Event()
        self._p21_thread = None
        self._p21_ready = False
        self._p21_states = {}
        self._p21_generation = {}
        self._p21_packets = {}
        self._p21_host_inflight = []
        self._p21_unavailable = set()
        self._p21_remote_runs = {}
        self._p21_recv = {}
        self._p21_recv_metadata = {}
        self._p21_full_ready = {}
        self._p21_reasons = {}
        self._p21_batch = None
        self._p21_builder_scope = False
        self._p21_dummy = False
        self._p21_eager_warmed = False
        self._p21_raw_tables = self._p21_raw_slots = None
        from ..config import (
            dsv41_p21_cache_reclaim_enabled,
            dsv41_p21_early_veto_enabled,
            dsv41_p21_first_free_mib,
            dsv41_p21_reclaim_cooldown,
            dsv41_p21_wait_ms,
            dsv41_p21_warmed_free_mib,
        )

        self._p21_first_free_mib = dsv41_p21_first_free_mib()
        self._p21_warmed_free_mib = dsv41_p21_warmed_free_mib()
        self._p21_wait_s = dsv41_p21_wait_ms() / 1000.0
        self._p21_early_veto = dsv41_p21_early_veto_enabled()
        self._p21_reclaim_enabled = dsv41_p21_cache_reclaim_enabled()
        self._p21_reclaim_cooldown = dsv41_p21_reclaim_cooldown()
        self._p21_last_reclaim_step = -self._p21_reclaim_cooldown
        self._p21_wait_samples_ms = []
        self._p21_step_veto_reasons = {}
        self._p21_min_free_mib = None
        self._p21_last_free_mib = None
        self._p21_counters = {
            "NONE": 0,
            "GO": 0,
            "fallback": 0,
            "skipped_tail_rows": 0,
            "tail128_requests": 0,
            "tail129_requests": 0,
            "ready_packets": 0,
            "source_unavailable": 0,
            "early_skip_wait": 0,
            "cache_reclaim_attempts": 0,
            "cache_reclaim_success": 0,
        }
        self._p21_target = model
        assert (model.start_layer, model.end_layer) == (
            0,
            model.config.num_hidden_layers,
        )
        self._p21_max_reqs = self.vllm_config.scheduler_config.max_num_seqs
        spec = self.vllm_config.speculative_config
        self._p21_query_len = 1 + (
            int(getattr(spec, "num_speculative_tokens", 0) or 0) if spec else 0
        )
        self._p21_max_decode = self._p21_max_reqs * self._p21_query_len
        tp_size = get_tp_group().world_size
        max_tokens = (self._p21_max_decode + tp_size - 1) // tp_size * tp_size
        before_alloc = (
            torch.cuda.memory_allocated(self.device),
            torch.cuda.memory_reserved(self.device),
        )
        self._p21_prefix = PrefixBuffers(
            max_tokens,
            self._p21_target.config.hidden_size,
            self._p21_target.hc_mult,
            self.device,
        )
        self._p21_prefix_memory = dict(
            owner_bytes=self._p21_prefix.owner.numel(),
            allocated_bytes=torch.cuda.memory_allocated(self.device) - before_alloc[0],
            reserved_bytes=torch.cuda.memory_reserved(self.device) - before_alloc[1],
        )

    @property
    def states(self):
        return self._p21_states

    @property
    def lock(self):
        return self._p21_lock

    def add_request(self, idx, request):
        rid = request.req_id
        gen = self._p21_generation.get(idx, 0) + 1
        self._p21_generation[idx] = gen
        tokens = request.prefill_token_ids
        with self._p21_lock:
            self._p21_states[rid] = dict(
                id=rid,
                idx=idx,
                generation=gen,
                N=request.prompt_len,
                eligible=self.request_eligible(request),
                token_sha256=hashlib.sha256(
                    np.asarray(tokens[: request.prompt_len], dtype=np.int32).tobytes()
                ).hexdigest(),
                blocks=self.initial_blocks(request),
            )
            pkt = self._p21_packets.get(rid)
            if pkt is not None and pkt.get("idx") is None:
                pkt["idx"] = idx
                pkt["generation"] = gen
        self._p21_wake.set()

    def remove_request(self, rid):
        with self._p21_lock:
            had_state = self._p21_states.pop(rid, None) is not None
            self._p21_packets.pop(rid, None)
            self._p21_unavailable.discard(rid)
            if not had_state:
                return  # KV may have arrived before first runner admission.
            self._p21_recv.pop(rid, None)
            self._p21_recv_metadata.pop(rid, None)
            self._p21_full_ready.pop(rid, None)

    def prepare_inputs(self, batch):
        # Runner-level profiling/warmup bypasses the worker's end_step hook.
        # Do not retain its temporary batch across cache planning/capture.
        if self._p21_ready:
            self._p21_batch = batch

    def prepare_attn(self, batch, tables, slots):
        if self._p21_ready and not self._p21_builder_scope:
            self._p21_batch = batch
            self._p21_raw_tables = tables
            self._p21_raw_slots = slots

    def end_step(self):
        self._p21_dummy = False
        self._p21_batch = None
        self._p21_raw_tables = self._p21_raw_slots = None

    def bind_metadata(self, metadata):
        if self._p21_ready:
            new_ready = getattr(metadata, "source_full_ready_receipts", {})
            self._p21_full_ready.update(new_ready)
            if (
                new_ready
                and not (
                    self._p21_result / f"full_ready_{self._p21_rank}.json"
                ).exists()
            ):
                save(self._p21_result / f"full_ready_{self._p21_rank}.json", new_ready)
            for rid, meta in getattr(metadata, "reqs_to_recv", {}).items():
                self._p21_recv_metadata[rid] = {
                    "prompt_token_len": meta.prompt_token_len,
                    "local_block_ids": copy.deepcopy(meta.local_block_ids),
                    "engine_id": meta.engine_id,
                    "source_endpoint": getattr(
                        metadata, "source_state_endpoints", {}
                    ).get(rid),
                }
            if getattr(metadata, "reqs_to_recv", None) or new_ready:
                self._p21_wake.set()

    def receive_results(self, value):
        for rid in value.failed_recving or set():
            self._p21_recv.pop(rid, None)
            self._p21_full_ready.pop(rid, None)
        for rid in (value.finished_recving or set()) - (value.failed_recving or set()):
            event = torch.cuda.Event()
            event.record()
            self._p21_recv[rid] = {
                "event": event,
                "metadata": self._p21_recv_metadata.get(rid),
                "post_layout_original_completion": True,
            }

    def initialize_cache(self):
        runner = self.model_runner
        self._p21_cache_sources = []
        static = self.vllm_config.compilation_config.static_forward_context
        for g, group in enumerate(runner.kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                cache = getattr(static.get(name), "kv_cache", None)
                if (
                    not isinstance(cache, torch.Tensor)
                    or not cache.numel()
                    or ".layers." not in name
                ):
                    continue
                layer = int(name.split(".layers.")[1].split(".")[0])
                kind = (
                    "SWA"
                    if name.endswith(".attn.swa_cache")
                    else "ring"
                    if name.endswith(".attn.compressor.state_cache")
                    and layer in self.geometry.ring_layers
                    else None
                )
                if layer == self.geometry.prefix_depth - 1 and name.endswith(".attn"):
                    self._p21_cache_sources.extend(
                        main_boundary_sources(static[name], name, g, self.geometry)
                    )
                    continue
                if kind is None and layer == self.geometry.prefix_depth - 1:
                    kind = (
                        "main_tail"
                        if name.endswith(".attn")
                        else "indexer_tail"
                        if name.endswith(".attn.indexer.k_cache")
                        else None
                    )
                if kind and layer < self.geometry.prefix_depth:
                    self._p21_cache_sources.append(
                        {
                            "name": name,
                            "group": g,
                            "layer": layer,
                            "kind": kind,
                            "cache": cache,
                            "scales": getattr(static[name], "kv_cache_scales", None),
                        }
                    )
        assert (
            len(self._p21_cache_sources)
            == self.geometry.prefix_depth
            + len(self.geometry.ring_layers)
            + len(self.geometry.main_tail_fields())
            + 1
        )
        self._p21_ring_rows = {
            s["layer"]: s["cache"].shape[1]
            for s in self._p21_cache_sources
            if s["kind"] == "ring"
        }
        from vllm_iluvatar.v1.worker.prefill_state.scheduler_state import (
            selected_groups,
        )

        self._p21_selected = selected_groups(runner.kv_cache_config, self.geometry)
        prefix_groups, suffix_groups = [], []
        for groups in runner.attn_groups:
            p_list, s_list = [], []
            for g in groups:
                has_p = False
                has_s = False
                for name in g.layer_names:
                    if ".layers." in name:
                        lidx = int(name.split(".layers.")[1].split(".")[0])
                        if lidx < self.geometry.prefix_depth:
                            has_p = True
                        elif lidx < self._p21_target.end_layer:
                            has_s = True
                if has_p:
                    p_list.append(g)
                if has_s:
                    s_list.append(g)
            prefix_groups.append(p_list)
            suffix_groups.append(s_list)
        self._p21_prefix_attn_groups = prefix_groups
        self._p21_suffix_attn_groups = suffix_groups

    def start(self):
        self._p21_ready = True
        save(
            self._p21_result / f"installed_{self._p21_rank}.json",
            {
                "rank": self._p21_rank,
                "dp": self._p21_dp,
                "tp": self._p21_tp,
                "actual_aux": list(self._p21_target.aux_hidden_state_layers),
                "new_graphs": 0,
                "prefix_memory": self._p21_prefix_memory,
                "GPU_packet_bytes": 0,
                "max_num_seqs": self._p21_max_reqs,
                "max_model_len": self.vllm_config.model_config.max_model_len,
                "compact_engram": True,
            },
        )

        def receive():
            try:
                self._p21_receiver()
            except Exception as error:
                save(
                    self._p21_result / f"error_receiver_{self._p21_rank}.json",
                    {"error": repr(error)},
                )
                raise

        self._p21_thread = threading.Thread(
            target=receive, daemon=True, name="P21-receiver"
        )
        self._p21_thread.start()

    def _p21_receiver(self):
        import zmq

        torch.cuda.set_device(self.device)
        report_time = 0
        sockets = {}
        context = zmq.Context()
        try:
            while not self._p21_stop.is_set():
                with self._p21_lock:
                    self._p21_host_inflight[:] = [
                        hold
                        for hold in self._p21_host_inflight
                        if hold["event"] is None or not hold["event"].query()
                    ]
                    pending = [
                        {
                            "id": rid,
                            "idx": s["idx"],
                            "generation": s["generation"],
                            "N": s["N"],
                            "token_sha256": s["token_sha256"],
                            "endpoint": self._p21_recv_metadata.get(rid, {}).get(
                                "source_endpoint"
                            ),
                        }
                        for rid, s in self._p21_states.items()
                        if rid not in self._p21_packets
                        and rid not in self._p21_unavailable
                        and s["eligible"]
                        and not s.get("imported")
                        and s["N"] >= 128
                    ]
                    for rid, rmeta in self._p21_recv_metadata.items():
                        ep = rmeta.get("source_endpoint")
                        if (
                            ep is not None
                            and rid not in self._p21_states
                            and rid not in self._p21_packets
                            and rid not in self._p21_unavailable
                            and ep.get("N", 0) >= 128
                            and ep.get("token_sha256")
                        ):
                            pending.append(
                                {
                                    "id": rid,
                                    "idx": None,
                                    "generation": None,
                                    "N": ep["N"],
                                    "token_sha256": ep["token_sha256"],
                                    "endpoint": ep,
                                }
                            )
                for state in pending:
                    if self._p21_stop.is_set():
                        break
                    endpoint = state["endpoint"]
                    rid = state["id"]
                    if endpoint is None:
                        continue
                    key = (endpoint["engine_id"], endpoint["addr"])
                    try:
                        if key not in sockets:
                            sock = context.socket(zmq.REQ)
                            sock.setsockopt(zmq.LINGER, 0)
                            sock.setsockopt(zmq.SNDTIMEO, 500)
                            sock.setsockopt(zmq.RCVTIMEO, 500)
                            sock.connect("tcp://" + endpoint["addr"])
                            sockets[key] = sock
                        reply, raw = fetch_state(
                            sockets[key],
                            key[0],
                            rid,
                            self._p21_tp,
                            state["N"],
                            state["token_sha256"],
                            geometry=self.geometry,
                            ring_rows=self._p21_ring_rows,
                        )
                        if reply["status"] != "READY":
                            if reply["status"] != "PENDING":
                                with self._p21_lock:
                                    self._p21_unavailable.add(rid)
                                self._p21_counters["source_unavailable"] += 1
                            continue
                        metadata = reply["metadata"]
                        source = reply["source"]
                        previous = self._p21_remote_runs.setdefault(
                            key[0], metadata["run_uuid"]
                        )
                        if previous != metadata["run_uuid"]:
                            raise ValueError("Producer service lifetime changed")
                        host = torch.frombuffer(
                            bytearray(raw), dtype=torch.uint8
                        ).pin_memory()
                        receipt = {
                            "metadata": metadata,
                            "source": source,
                            "host": host,
                            "generation": state["generation"],
                            "idx": state["idx"],
                            "local_nonce": self._p21_nonce,
                            "remote_engine_id": key[0],
                        }
                        with self._p21_lock:
                            current = self._p21_states.get(rid)
                            if (
                                self._p21_recv_metadata.get(rid, {}).get(
                                    "source_endpoint"
                                )
                                == endpoint
                            ):
                                if current is not None and (
                                    state["generation"] is None
                                    or current["generation"] == state["generation"]
                                ):
                                    receipt["idx"] = current["idx"]
                                    receipt["generation"] = current["generation"]
                                    self._p21_packets[rid] = receipt
                                    self._p21_counters["ready_packets"] += 1
                                elif current is None and state["generation"] is None:
                                    self._p21_packets[rid] = receipt
                                    self._p21_counters["ready_packets"] += 1
                    except zmq.ZMQError:
                        sock = sockets.pop(key, None)
                        if sock is not None:
                            sock.close()
                    except (ValueError, KeyError, TypeError, AttributeError) as error:
                        with self._p21_lock:
                            self._p21_unavailable.add(rid)
                        self._p21_counters["source_unavailable"] += 1
                        save(
                            self._p21_result / f"invalid_source_{self._p21_rank}.json",
                            dict(request_id=rid, error=repr(error)),
                        )
                if time.monotonic() - report_time >= 1:
                    self._p21_save_observability()
                    report_time = time.monotonic()
                self._p21_wake.wait(0.001)
                self._p21_wake.clear()
        finally:
            for sock in sockets.values():
                sock.close()
            context.term()

    def _p21_build_summary(self):
        with self._p21_obs_lock:
            counters = dict(self._p21_counters)
            step_vetos = dict(self._p21_step_veto_reasons)
            tail_reasons = dict(self._p21_reasons)
            waits = list(self._p21_wait_samples_ms)
            min_free = self._p21_min_free_mib
            last_free = self._p21_last_free_mib
        none_steps = int(counters.get("NONE", 0))
        go_steps = int(counters.get("GO", 0))
        if waits:
            arr = np.asarray(waits, dtype=np.float64)
            wait_stats = {
                "count": int(arr.size),
                "mean_ms": round(float(arr.mean()), 3),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "max_ms": round(float(arr.max()), 3),
            }
        else:
            wait_stats = {
                "count": 0,
                "mean_ms": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
                "max_ms": 0.0,
            }
        return {
            "rank": self._p21_rank,
            "dp": self._p21_dp,
            "tp": self._p21_tp,
            "go_steps": go_steps,
            "none_steps": none_steps,
            "fallback_steps": int(counters.get("fallback", 0)),
            "go_rate": round(go_steps / none_steps, 4) if none_steps else 0.0,
            "early_skip_wait": int(counters.get("early_skip_wait", 0)),
            "cache_reclaim_attempts": int(counters.get("cache_reclaim_attempts", 0)),
            "cache_reclaim_success": int(counters.get("cache_reclaim_success", 0)),
            "step_veto_reasons": step_vetos,
            "tail_reasons": tail_reasons,
            "wait_ms": wait_stats,
            "min_free_mib_seen": min_free,
            "last_free_mib": last_free,
            "config": {
                "first_free_mib": self._p21_first_free_mib,
                "warmed_free_mib": self._p21_warmed_free_mib,
                "wait_ms": round(self._p21_wait_s * 1000.0, 1),
                "early_veto": self._p21_early_veto,
                "cache_reclaim": self._p21_reclaim_enabled,
                "reclaim_cooldown": self._p21_reclaim_cooldown,
            },
        }

    def _p21_save_observability(self):
        summary = self._p21_build_summary()
        with self._p21_obs_lock:
            counters = dict(self._p21_counters)
            reasons = dict(self._p21_reasons)
            save(self._p21_result / f"counters_{self._p21_rank}.json", counters)
            save(self._p21_result / f"reasons_{self._p21_rank}.json", reasons)
            save(self._p21_result / f"summary_{self._p21_rank}.json", summary)

    def _p21_can_reclaim_now(self):
        return self._p21_reclaim_enabled and (
            self._p21_counters["NONE"] - self._p21_last_reclaim_step
            >= self._p21_reclaim_cooldown
        )

    def _p21_record_step_veto(self, key):
        with self._p21_obs_lock:
            self._p21_step_veto_reasons[key] = (
                self._p21_step_veto_reasons.get(key, 0) + 1
            )

    def shutdown(self):
        self._p21_ready = False
        if hasattr(self, "_p21_stop"):
            self._p21_stop.set()
        if getattr(self, "_p21_thread", None) is not None:
            self._p21_thread.join()
        if hasattr(self, "_p21_obs_lock") and getattr(self, "_p21_result", None):
            with contextlib.suppress(Exception):
                self._p21_save_observability()

    def forward(
        self,
        original,
        input_ids,
        positions,
        intermediate_tensors,
        inputs_embeds=None,
        lookback_token_ids=None,
    ):
        from vllm.config.compilation import CUDAGraphMode
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
        from vllm.forward_context import (
            DPMetadata,
            get_forward_context,
            override_forward_context,
        )
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer

        from .. import mhc

        ctx = get_forward_context()
        batch = self._p21_batch
        if (
            not self._p21_ready
            or ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE
            or batch is None
        ):
            return original(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids,
            )
        self._p21_counters["NONE"] += 1
        q = batch.query_start_loc_np[: batch.num_reqs + 1]
        prefill = np.asarray(batch.is_prefilling_np[: batch.num_reqs], dtype=bool)
        dummy = self._p21_dummy or not any(
            rid in self._p21_states for rid in batch.req_ids
        )
        ndecode = 0 if dummy else int((~prefill).sum())
        decode = int(q[ndecode]) if ndecode else 0
        tail_indices = [] if dummy else list(range(ndecode, batch.num_reqs))
        runner = self.model_runner
        model = self._p21_target
        tp_size = get_tp_group().world_size
        capacity = min(self._p21_prefix.max_tokens, 32 * tp_size)
        adaptive = bool(
            getattr(
                self.vllm_config.speculative_config,
                "enable_adaptive_verification",
                False,
            )
        )
        tails = []
        eligible = (
            ndecode <= self._p21_max_reqs
            and decode <= capacity
            and isinstance(ctx.attn_metadata, dict)
            and np.all(~prefill[:ndecode])
            and (dummy or np.all(prefill[ndecode:]))
            and self._p21_raw_tables is not None
            and self._p21_raw_slots is not None
            and not adaptive
            and all(
                layer > self.geometry.prefix_depth
                for layer in model.aux_hidden_state_layers
            )
            and not torch.cuda.is_current_stream_capturing()
        )
        required_free_mib = (
            self._p21_warmed_free_mib
            if self._p21_eager_warmed
            else self._p21_first_free_mib
        )
        should_wait_zmq = bool(tail_indices)
        early_veto_reason = None
        if should_wait_zmq and self._p21_early_veto:
            if not eligible:
                should_wait_zmq = False
                early_veto_reason = "static_ineligible"
            else:
                static_tails_ok = True
                with self._p21_lock:
                    for i in tail_indices:
                        rid = batch.req_ids[i]
                        state = self._p21_states.get(rid)
                        N = int(batch.prefill_len_np[i])
                        c = int(batch.num_computed_tokens_np[i])
                        _, S, rows = replay_layout(N) if N >= 128 else (N, 0, 0)
                        if (
                            state is None
                            or not state["eligible"]
                            or N < 128
                            or c != S
                            or int(q[i + 1] - q[i]) != rows
                        ):
                            static_tails_ok = False
                            break
                if not static_tails_ok:
                    should_wait_zmq = False
                    early_veto_reason = "tail_ineligible"
                else:
                    free_pre, _ = torch.cuda.mem_get_info()
                    free_pre_mib = free_pre / 2**20
                    if free_pre_mib < required_free_mib:
                        reclaimable_pre_mib = (
                            max(
                                0,
                                torch.cuda.memory_reserved(self.device)
                                - torch.cuda.memory_allocated(self.device),
                            )
                            / 2**20
                        )
                        if not (
                            self._p21_can_reclaim_now()
                            and free_pre_mib + reclaimable_pre_mib
                            >= required_free_mib + 64.0
                        ):
                            should_wait_zmq = False
                            early_veto_reason = "mem_veto_early"
            if not should_wait_zmq:
                self._p21_counters["early_skip_wait"] += 1

        # Bounded source wait happens only on the selected local tail owner.
        # Other ranks wait at the same fixed CPU gate; P never waits for D.
        if should_wait_zmq:
            for i in tail_indices:
                rid = batch.req_ids[i]
                if (
                    self._p21_recv_metadata.get(rid, {}).get("source_endpoint")
                    is not None
                ):
                    t_wait0 = time.monotonic()
                    deadline = t_wait0 + self._p21_wait_s
                    while time.monotonic() < deadline:
                        with self._p21_lock:
                            pending = self._p21_packets.get(rid)
                            ready = pending is not None or rid in self._p21_unavailable
                        if ready:
                            break
                        time.sleep(0.0005)
                    waited_ms = (time.monotonic() - t_wait0) * 1000.0
                    with self._p21_obs_lock:
                        if len(self._p21_wait_samples_ms) < 4096:
                            self._p21_wait_samples_ms.append(waited_ms)
        diagnosis = []
        tail_step_reasons = []
        with self._p21_lock:
            for i in tail_indices:
                rid = batch.req_ids[i]
                state = self._p21_states.get(rid)
                packet = self._p21_packets.get(rid)
                recv = self._p21_recv.get(rid)
                full_ready = self._p21_full_ready.get(rid)
                N = int(batch.prefill_len_np[i])
                c = int(batch.num_computed_tokens_np[i])
                H, S, rows = replay_layout(N) if N >= 128 else (N, 0, 0)
                good = (
                    state is not None
                    and packet is not None
                    and recv is not None
                    and full_ready is not None
                )
                detail = {
                    "id": rid,
                    "N": N,
                    "c": c,
                    "q": int(q[i + 1] - q[i]),
                    "state": state is not None,
                    "packet": packet is not None,
                    "recv": recv is not None,
                    "full_ready": full_ready is not None,
                    "packet_published_ns": packet["metadata"]["published_mono_ns"]
                    if packet
                    else None,
                    "now_ns": time.monotonic_ns(),
                }
                if good:
                    meta = packet["metadata"]
                    receipt = recv["metadata"]
                    detail["initial_conditions"] = {
                        "source_lengths": N == state["N"] == meta["N"]
                        and meta["H"] == H
                        and meta["S"] == S,
                        "tail_computed": c == S,
                        "tail_query": int(q[i + 1] - q[i]) == rows,
                        "request_slot": state["idx"]
                        == int(batch.idx_mapping_np[i])
                        == packet["idx"],
                        "generation": state["generation"]
                        == packet["generation"]
                        == self._p21_generation[state["idx"]],
                        "CPU_state_ready": packet["local_nonce"] == self._p21_nonce,
                        "original_receive_metadata": receipt is not None,
                    }
                    good = (
                        state["eligible"]
                        and N >= 128
                        and N == state["N"] == meta["N"]
                        and meta["H"] == H
                        and meta["S"] == S
                        and c == S
                        and int(q[i + 1] - q[i]) == rows
                        and state["idx"]
                        == int(batch.idx_mapping_np[i])
                        == packet["idx"]
                        and state["generation"]
                        == packet["generation"]
                        == self._p21_generation[state["idx"]]
                        and packet["local_nonce"] == self._p21_nonce
                        and receipt is not None
                        and recv["post_layout_original_completion"]
                        and full_ready["request_id"] == rid
                        and full_ready["run_uuid"] == self._p21_nonce
                        and full_ready["N"] == N
                        and full_ready["H"]
                        == full_ready["fullkv_valid_before_replay"]
                        == H
                        and full_ready["S"] == S
                        and full_ready["query_rows"] == rows
                        and full_ready["original_receive_success"]
                        and full_ready["external"] > 0
                        and full_ready["alloc_serial"] > 0
                        and full_ready["token_sha256"]
                        == meta["token_sha256"]
                        == state["token_sha256"]
                        and full_ready["remote_engine_id"]
                        == receipt["engine_id"]
                        == packet["remote_engine_id"]
                        == meta["engine_id"]
                    )
                    # Full current scheduler pages include the cached local prefix.
                    # Compact receive IDs retain their absolute logical positions.
                    if good:
                        coverage = []
                        groups = {
                            int(g): ids for g, ids in full_ready["groups"].items()
                        }
                        mappings = {
                            int(g): ids
                            for g, ids in full_ready["received_positions"].items()
                        }
                        specs = {
                            int(g): value
                            for g, value in full_ready["group_specs"].items()
                        }
                        good &= (
                            set(groups)
                            == set(self._p21_selected)
                            == set(mappings)
                            == set(specs)
                        )
                        from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
                            cache_group_geometry,
                        )

                        for g, ids in groups.items():
                            group = self.model_runner.kv_cache_config.kv_cache_groups[g]
                            geometry = cache_group_geometry(group)
                            expected = math.ceil(
                                N / self.model_runner.block_tables.block_sizes[g]
                            )
                            bpk = self.model_runner.block_tables.blocks_per_kv_block[g]
                            expanded = [
                                b * bpk + k for b in ids[:expected] for k in range(bpk)
                            ]
                            full_match = (
                                len(ids) >= expected
                                and all(int(b) > 0 for b in ids[:expected])
                                and state["blocks"][g][: len(expanded)] == expanded
                                and specs[g] == geometry
                            )
                            compact = list(receipt["local_block_ids"][g])
                            receive_positions = mappings[g]
                            map_match = len(compact) == len(receive_positions) and len(
                                {rec["logical"] for rec in receive_positions}
                            ) == len(receive_positions)
                            for b, rec in zip(compact, receive_positions):
                                j = rec["logical"]
                                map_match &= (
                                    0 <= j < len(ids)
                                    and ids[j] == b == rec["block_id"]
                                    and state["blocks"][g][j * bpk : (j + 1) * bpk]
                                    == [b * bpk + k for k in range(bpk)]
                                )
                            good &= full_match and map_match
                            coverage.append(
                                {
                                    "g": g,
                                    "expected": expected,
                                    "received": len(compact),
                                    "IDs_match": full_match,
                                    "compact_position_match": map_match,
                                    "first_received_logical": receive_positions[0][
                                        "logical"
                                    ]
                                    if receive_positions
                                    else None,
                                }
                            )
                        detail["coverage"] = coverage
                        good &= receipt["prompt_token_len"] in (-1, N)
                    if good:
                        tails.append((i, state, packet, recv))
                eligible &= good
                detail["good"] = bool(good)
                diagnosis.append(detail)
                reason = (
                    "eligible"
                    if good
                    else "no_state"
                    if state is None
                    else (
                        "mem_veto_early"
                        if early_veto_reason == "mem_veto_early"
                        else "no_packet"
                    )
                    if packet is None
                    else "no_original_recv"
                    if recv is None
                    else "no_full_ready"
                    if full_ready is None
                    else "identity_shape_ready_or_current_pages"
                )
                with self._p21_obs_lock:
                    self._p21_reasons[reason] = self._p21_reasons.get(reason, 0) + 1
                if reason != "eligible":
                    tail_step_reasons.append(reason)
            # Validate every live SWA/ring destination before any common GO/cache write.
            cache_dest_ok = True
            for _, state, packet, _ in tails:
                for source in self._p21_cache_sources:
                    blocks = state["blocks"][source["group"]]
                    cache = source["cache"]
                    if source["kind"] == "SWA":
                        lo = packet["metadata"]["S"] // cache.shape[1]
                        hi = (state["N"] - 1) // cache.shape[1]
                        cache_dest_ok &= len(blocks) > hi and all(
                            0 < int(blocks[j]) < cache.shape[0]
                            for j in range(lo, min(hi + 1, len(blocks)))
                        )
                    elif source["kind"] == "ring":
                        cache_dest_ok &= (
                            len(blocks) == 1 and 0 < int(blocks[0]) < cache.shape[0]
                        )
                    elif state["N"] % 2:
                        logical, row = divmod(state["N"] - 1, cache.shape[1])
                        valid = (
                            len(blocks) > logical
                            and 0 < int(blocks[logical]) < cache.shape[0]
                        )
                        cache_dest_ok &= valid
                        if valid and source["kind"] == "indexer_tail":
                            field = next(
                                f
                                for f in packet["metadata"]["fields"]
                                if f["kind"] == "indexer_tail"
                            )
                            cache_dest_ok &= (
                                sum(
                                    v.numel()
                                    for v in indexer_row_views(
                                        cache,
                                        int(blocks[logical]),
                                        row,
                                        source.get("scales"),
                                    )
                                )
                                == field["byte_count"]
                            )
                        elif valid:
                            field = next(
                                f
                                for f in packet["metadata"]["fields"]
                                if f["kind"] == source["kind"]
                            )
                            cache_dest_ok &= (
                                str(cache.dtype) in DTYPES
                                and DTYPES[str(cache.dtype)][0]
                                == DTYPES[field["dtype"]][0]
                                and tuple(field["shape"]) == (1, cache.shape[-1])
                            )
            eligible &= cache_dest_ok
        static_and_packet_ok = bool(eligible)
        free, _ = torch.cuda.mem_get_info()
        free_mib = free / 2**20
        free_mib_rounded = round(free_mib, 2)
        self._p21_last_free_mib = free_mib_rounded
        if self._p21_min_free_mib is None or free_mib_rounded < self._p21_min_free_mib:
            self._p21_min_free_mib = free_mib_rounded
        mem_ok = free_mib >= required_free_mib
        reclaimable_mib = (
            max(
                0,
                torch.cuda.memory_reserved(self.device)
                - torch.cuda.memory_allocated(self.device),
            )
            / 2**20
        )
        can_reclaim = (
            (not mem_ok)
            and self._p21_can_reclaim_now()
            and (free_mib + reclaimable_mib >= required_free_mib + 64.0)
        )
        eligible = static_and_packet_ok and mem_ok
        decision = torch.tensor(
            [
                int(eligible),
                decode,
                len(tails),
                capacity,
                ndecode,
                int(static_and_packet_ok),
                int(mem_ok),
                int(can_reclaim),
            ],
            dtype=torch.int64,
        )
        votes = [torch.empty_like(decision) for _ in range(get_ep_group().world_size)]
        torch.distributed.all_gather(votes, decision, group=get_ep_group().cpu_group)
        prefix_tokens = (
            (max(int(v[1]) for v in votes) + tp_size - 1) // tp_size * tp_size
        )
        has_any_tail = any(int(v[2]) for v in votes)
        cap_ok = prefix_tokens <= min(int(v[3]) for v in votes)
        go = all(int(v[0]) == 1 for v in votes) and has_any_tail and cap_ok
        reclaim_attempted = False
        if (
            not go
            and has_any_tail
            and cap_ok
            and all(int(v[5]) == 1 for v in votes)
            and any(int(v[6]) == 0 for v in votes)
            and all(int(v[6]) == 1 or int(v[7]) == 1 for v in votes)
        ):
            reclaim_attempted = True
            self._p21_counters["cache_reclaim_attempts"] += 1
            self._p21_last_reclaim_step = self._p21_counters["NONE"]
            if not mem_ok or reclaimable_mib >= 256.0:
                torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info()
            free_mib = free / 2**20
            self._p21_last_free_mib = round(free_mib, 2)
            mem_ok = free_mib >= required_free_mib
            eligible = static_and_packet_ok and mem_ok
            decision[0] = int(eligible)
            decision[6] = int(mem_ok)
            decision[7] = 0
            torch.distributed.all_gather(
                votes, decision, group=get_ep_group().cpu_group
            )
            go = all(int(v[0]) == 1 for v in votes) and has_any_tail and cap_ok
            if go:
                self._p21_counters["cache_reclaim_success"] += 1
        if self._p21_counters["NONE"] <= 12:
            save(
                self._p21_result
                / f"gate_{self._p21_rank}_{self._p21_counters['NONE']}.json",
                {
                    "rank": self._p21_rank,
                    "dummy": dummy,
                    "ndecode": ndecode,
                    "decode": decode,
                    "eligible": bool(eligible),
                    "static_and_packet_ok": static_and_packet_ok,
                    "mem_ok": bool(mem_ok),
                    "reclaim_attempted": reclaim_attempted,
                    "reclaimable_MiB": round(reclaimable_mib, 2),
                    "go": go,
                    "details": diagnosis,
                    "votes": [v.tolist() for v in votes],
                    "prefix_tokens": prefix_tokens,
                    "free_MiB": free_mib,
                    "eager_warmed": self._p21_eager_warmed,
                    "required_free_MiB": required_free_mib,
                    "ctx_metadata_type": type(ctx.attn_metadata).__name__,
                },
            )
        if not go:
            if not static_and_packet_ok:
                if ndecode > self._p21_max_reqs or decode > capacity:
                    self._p21_record_step_veto("capacity")
                elif tail_step_reasons:
                    first_r = tail_step_reasons[0]
                    mapped = (
                        "page_mismatch"
                        if first_r == "identity_shape_ready_or_current_pages"
                        else first_r
                    )
                    self._p21_record_step_veto(mapped)
                elif not cache_dest_ok:
                    self._p21_record_step_veto("page_mismatch")
                else:
                    self._p21_record_step_veto("static_ineligible")
            elif not mem_ok:
                self._p21_record_step_veto("mem_veto")
                with self._p21_obs_lock:
                    self._p21_reasons["mem_veto"] = (
                        self._p21_reasons.get("mem_veto", 0) + 1
                    )
            elif not has_any_tail:
                self._p21_record_step_veto("no_tail_any_rank")
            elif not cap_ok:
                self._p21_record_step_veto("capacity")
            else:
                self._p21_record_step_veto("peer_veto")
                with self._p21_obs_lock:
                    self._p21_reasons["peer_veto"] = (
                        self._p21_reasons.get("peer_veto", 0) + 1
                    )
            self._p21_counters["fallback"] += 1
            if self._p21_counters["NONE"] in (1, 10, 50) or (
                self._p21_counters["NONE"] % 50 == 0
            ):
                self._p21_save_observability()
            result = original(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids,
            )
            # Every EP rank executes the same eager collective, including
            # locally idle DPs. A successful fallback has warmed its scratch
            # allocations even when this rank has no live request. Do not
            # mark an all-dummy step or an exceptional forward as warm.
            self._p21_eager_warmed |= any(int(v[1]) or int(v[2]) for v in votes)
            return result
        h = (
            inputs_embeds
            if inputs_embeds is not None
            else model.embed_input_ids(input_ids)
        )
        h = h.unsqueeze(-2).repeat(1, model.hc_mult, 1)
        pre = h.new_zeros((h.shape[0], model.hc_mult), dtype=torch.float32)
        pre[:, 0] = 1
        from ..engram import prepare_prefix_engram

        used = prepare_prefix_engram(
            model,
            input_ids,
            positions,
            lookback_token_ids,
            decode,
            prefix_tokens,
            self.geometry.prefix_depth,
        )
        if used:
            self._p21_counters["compact_engram_steps"] = (
                self._p21_counters.get("compact_engram_steps", 0) + 1
            )
        # Import only current, still-live destination pages. All CPU views are generation checked.
        for i, state, packet, recv in tails:
            # Retain before the first async copy, including partial-copy errors.
            hold = {"event": None, "packet": packet}
            with self._p21_lock:
                self._p21_host_inflight.append(hold)
            torch.cuda.current_stream().wait_event(recv["event"])
            fields = {f["name"]: f for f in packet["metadata"]["fields"]}

            def view(field, host=packet["host"]):
                dtype = {
                    "BF16": torch.bfloat16,
                    "FP32": torch.float32,
                    "I32": torch.int32,
                    "U8": torch.uint8,
                    "FP16": torch.float16,
                }[DTYPES[field["dtype"]][0]]
                off = field["offset_bytes"]
                end = off + field["byte_count"]
                return host[off:end].view(dtype).reshape(field["shape"])

            for source in self._p21_cache_sources:
                if (
                    source["kind"] in ("main_tail", "main_tail_scale", "indexer_tail")
                    and state["N"] % 2 == 0
                ):
                    continue
                field = next(
                    f
                    for f in fields.values()
                    if f.get("kind") == source["kind"]
                    and f.get("layer") == source["layer"]
                )
                data = view(field)
                cache = source["cache"]
                blocks = state["blocks"][source["group"]]
                if source["kind"] == "SWA":
                    p = packet["metadata"]["S"]
                    off = 0
                    while p < state["N"]:
                        logical, lo = divmod(p, cache.shape[1])
                        count = min(state["N"] - p, cache.shape[1] - lo)
                        block = int(blocks[logical])
                        assert 0 < block < cache.shape[0]
                        cache[block, lo : lo + count].copy_(
                            data[off : off + count], non_blocking=True
                        )
                        p += count
                        off += count
                elif source["kind"] == "ring":
                    assert len(blocks) == 1 and 0 < int(blocks[0]) < cache.shape[0]
                    cache[int(blocks[0])].copy_(data, non_blocking=True)
                else:
                    logical, row = divmod(state["N"] - 1, cache.shape[1])
                    block = int(blocks[logical])
                    if source["kind"] in ("main_tail", "main_tail_scale"):
                        cache[block, row].copy_(data[0], non_blocking=True)
                    else:
                        restore_indexer_row(
                            cache, block, row, data, source.get("scales")
                        )
            region = slice(int(q[i]), int(q[i + 1]))
            h[region].copy_(view(fields["HC"]), non_blocking=True)
            pre[region].copy_(view(fields["pre_mix"]), non_blocking=True)
            model.topk_indices_buffer[region].copy_(
                view(fields["topk20"]), non_blocking=True
            )
            model.candidate_idxs_buffer[region].copy_(
                view(fields["candidates20"]), non_blocking=True
            )
            consumed = torch.cuda.Event()
            consumed.record()
            with self._p21_lock:
                hold["event"] = consumed
                state["imported"] = True
                self._p21_packets.pop(state["id"], None)
        original_metadata = ctx.attn_metadata
        saved_engram = [
            (layer.engram, layer.engram._rows, getattr(layer.engram, "_hash_ids", None))
            for layer in model.layers[: self.geometry.prefix_depth]
            if layer.engram is not None
        ]
        residual = post = res = None
        if any(int(v[1]) for v in votes):
            try:
                lease = self._p21_prefix.for_tokens(prefix_tokens)
                ph, pp = lease.hidden, lease.pre_mix
                ph.zero_()
                ph[:decode].copy_(h[:decode])
                pp.zero_()
                pp[:, 0] = 1
                pp[:decode].copy_(pre[:decode])
                pos, ids = lease.positions, lease.input_ids
                pos.zero_()
                pos[:decode].copy_(positions[:decode])
                ids.zero_()
                ids[:decode].copy_(input_ids[:decode])
                mask = lease.is_padding
                mask.fill_(True)
                mask[:decode].fill_(False)
                if decode:
                    sub = copy.copy(batch)
                    sub.req_ids = batch.req_ids[:ndecode]
                    sub.num_reqs = sub.num_reqs_after_padding = ndecode
                    sub.num_tokens = sub.num_tokens_after_padding = decode
                    for field in (
                        "idx_mapping_np",
                        "num_scheduled_tokens",
                        "num_computed_tokens_np",
                        "prefill_len_np",
                        "num_computed_prefill_tokens_np",
                        "is_prefilling_np",
                    ):
                        setattr(sub, field, getattr(batch, field)[:ndecode].copy())
                    sub.idx_mapping = batch.idx_mapping[:ndecode]
                    sub.seq_lens = batch.seq_lens[:ndecode]
                    sub.seq_lens_cpu_upper_bound = batch.seq_lens_cpu_upper_bound[
                        :ndecode
                    ]
                    sub.query_start_loc_np = q[: ndecode + 1].copy()
                    sub.query_start_loc = batch.query_start_loc[: ndecode + 1]
                    sub.input_ids = input_ids[:decode]
                    sub.positions = positions[:decode]
                    sub.is_padding = mask[:decode]
                    sub.max_query_len = int(sub.num_scheduled_tokens.max())
                    sub.has_prefill = False
                    if sub.prompt_lens is not None:
                        sub.prompt_lens = batch.prompt_lens[:ndecode]
                    subtables = tuple(t[:ndecode] for t in self._p21_raw_tables)
                    subslots = self._p21_raw_slots[:, :decode]
                    sub.fast_prefill = None
                    self._p21_builder_scope = True
                    try:
                        md = runner.model_state.prepare_attn(
                            sub,
                            CUDAGraphMode.NONE,
                            subtables,
                            subslots,
                            getattr(
                                self, "_p21_prefix_attn_groups", runner.attn_groups
                            ),
                            runner.kv_cache_config,
                            for_capture=False,
                        )
                    finally:
                        self._p21_builder_scope = False
                else:
                    # No local decode attention or cache writes. All idle ranks
                    # still enter exactly the same masked prefix MoE collectives.
                    md = ctx.attn_metadata
                    subslots = self._p21_raw_slots
                prefixctx = copy.copy(ctx)
                prefixctx.additional_kwargs = dict(ctx.additional_kwargs)
                prefixctx.attn_metadata = md
                prefixctx.slot_mapping = build_slot_mappings_by_layer(
                    subslots, runner.kv_cache_config
                )
                prefixctx.dp_metadata = DPMetadata(
                    torch.full(
                        (get_dp_group().world_size,), prefix_tokens, dtype=torch.int32
                    )
                )
                prefixctx.dp_metadata.all_ranks_decode_only = True
                prefixctx.all_moe_layers = None
                prefixctx.moe_layer_index = 0
                prefixctx.ubatch_slices = None
                prefixctx.is_padding = mask
                if hasattr(prefixctx, "_ilu_gathered_router_padding"):
                    del prefixctx._ilu_gathered_router_padding
                for engram, rows, hashes in saved_engram:
                    if not decode:
                        engram._rows = None
                        continue
                    engram._rows = rows[:decode]
                    engram._hash_ids = hashes[:decode]
                prefixctx.additional_kwargs["prefix_decode_tokens"] = decode
                model_mhc = getattr(model, "_mhc", mhc)
                with override_forward_context(prefixctx):
                    for layer in model.layers[: self.geometry.prefix_depth]:
                        ph, residual, post, res, pp = layer(
                            ph, pos, ids, pp, post, res, residual
                        )
                    ph = model_mhc.hc_post(ph, residual, post, res)
                h[:decode].copy_(ph[:decode])
                pre[:decode].copy_(pp[:decode])
            finally:
                for engram, rows, hashes in saved_engram:
                    engram._rows = None
                    engram._hash_ids = hashes
                if decode:
                    # Only rebuild if any group spans both prefix (<21) and suffix (>=21)
                    overlap_groups = [
                        [g for g in p_g if g in s_g]
                        for p_g, s_g in zip(
                            getattr(
                                self, "_p21_prefix_attn_groups", runner.attn_groups
                            ),
                            getattr(
                                self, "_p21_suffix_attn_groups", runner.attn_groups
                            ),
                        )
                    ]
                    if any(overlap_groups):
                        rebuilt = runner.model_state.prepare_attn(
                            batch,
                            CUDAGraphMode.NONE,
                            self._p21_raw_tables,
                            self._p21_raw_slots,
                            overlap_groups,
                            runner.kv_cache_config,
                            for_capture=False,
                        )
                        original_metadata.update(rebuilt)
                    ctx.attn_metadata = original_metadata
        # Suffix resumes at a folded HC state, so no second hc_post at layer21.
        residual = post = res = None
        aux = []
        suffixctx = copy.copy(ctx)
        suffixctx.additional_kwargs = dict(ctx.additional_kwargs)
        suffixctx.all_moe_layers = None
        suffixctx.moe_layer_index = 0
        if hasattr(suffixctx, "_ilu_gathered_router_padding"):
            del suffixctx._ilu_gathered_router_padding
        model_mhc = getattr(model, "_mhc", mhc)
        with override_forward_context(suffixctx):
            for index in range(self.geometry.prefix_depth, model.end_layer):
                h, residual, post, res, pre = model.layers[index](
                    h, positions, input_ids, pre, post, res, residual
                )
                if index + 1 in model.aux_hidden_state_layers:
                    aux.append(model_mhc.hc_post(h, residual, post, res).mean(dim=1))
        h = model_mhc.hc_post(h, residual, post, res)
        h = model.norm(model_mhc.hc_pre(h, pre))
        self._p21_counters["GO"] += 1
        self._p21_eager_warmed |= any(int(v[1]) for v in votes)
        replay_rows = [
            state["N"] - packet["metadata"]["S"] for _, state, packet, _ in tails
        ]
        self._p21_counters["skipped_tail_rows"] += sum(replay_rows)
        for rows in replay_rows:
            self._p21_counters[f"tail{rows}_requests"] += 1
        if self._p21_counters["NONE"] in (1, 10, 50) or (
            self._p21_counters["NONE"] % 50 == 0
        ):
            self._p21_save_observability()
        save(
            self._p21_result / f"go_{self._p21_rank}.json",
            {
                "rank": self._p21_rank,
                "request_ids": [state["id"] for _, state, _, _ in tails],
                "request_replay_rows": replay_rows,
                "decode_rows": decode,
                "global_votes": [v.tolist() for v in votes],
                "prefix_tokens": prefix_tokens,
                "max_num_seqs": self._p21_max_reqs,
                "counters": self._p21_counters,
                "GPU_packet_bytes": 0,
                "new_graphs": 0,
                "max_model_len": self.vllm_config.model_config.max_model_len,
            },
        )
        return (h, aux) if aux else h
