# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stage 1 TPOT<20ms optimizations on the ivcore11 performance path:
- 1A: kv_consumer vision tower CPU offload & rollback (VLLM_ILU_DSV41_DECODE_STUB_VISION)
- 1B: auto KV calibration P21 headroom reservation & safety floor (VLLM_ILU_DSV41_P21_HEADROOM_MIB)
- 1C: ConsumerPrefixState early-veto, parameterized thresholds, collective cache-pool reclaim, and full observability.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from tests.models.deepseek_v41.test_decode_moe_501_isolation import _make_stub_config


class TestStage1VisionOffloadAndP21Headroom(unittest.TestCase):
    def test_should_offload_decode_vision_role_and_rollback(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
            should_offload_decode_vision,
        )

        def _cfg(role="kv_consumer", mm_prefill_only=True, image_limit=100):
            return SimpleNamespace(
                kv_transfer_config=SimpleNamespace(
                    kv_role=role,
                    kv_connector_extra_config={
                        "mm_encoder_on_prefill_only": mm_prefill_only
                    },
                ),
                model_config=SimpleNamespace(
                    multimodal_config=SimpleNamespace(
                        get_limit_per_prompt=lambda m: (
                            image_limit if m == "image" else 0
                        )
                    )
                ),
            )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_ILU_DSV41_DECODE_STUB_VISION", None)
            self.assertTrue(
                should_offload_decode_vision(_cfg("kv_consumer", True, 100))
            )
            self.assertFalse(
                should_offload_decode_vision(_cfg("kv_producer", True, 100))
            )
            self.assertFalse(
                should_offload_decode_vision(_cfg("kv_consumer", False, 100))
            )
            self.assertFalse(should_offload_decode_vision(_cfg("kv_consumer", True, 0)))

            with patch.dict(
                os.environ, {"VLLM_ILU_DSV41_DECODE_STUB_VISION": "0"}, clear=False
            ):
                self.assertFalse(
                    should_offload_decode_vision(_cfg("kv_consumer", True, 100))
                )

    def test_should_offload_decode_vision_multi_connector(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
            should_offload_decode_vision,
        )

        def _multi_cfg(
            extra: dict,
            *,
            connector: str = "MultiConnector",
            role: str = "kv_consumer",
            image_limit: int = 100,
        ):
            return SimpleNamespace(
                kv_transfer_config=SimpleNamespace(
                    kv_role=role,
                    kv_connector=connector,
                    kv_connector_extra_config=extra,
                ),
                model_config=SimpleNamespace(
                    multimodal_config=SimpleNamespace(
                        get_limit_per_prompt=lambda m: (
                            image_limit if m == "image" else 0
                        )
                    )
                ),
            )

        child_enabled = {
            "connectors": [
                {
                    "kv_connector": "IluNixlPushConnector",
                    "kv_connector_extra_config": {
                        "mm_encoder_on_prefill_only": True,
                    },
                },
                {
                    "kv_connector": "IluMooncakeStoreConnector",
                    "kv_connector_extra_config": {"save_decode_cache": True},
                },
            ]
        }

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_ILU_DSV41_DECODE_STUB_VISION", None)
            # MultiConnector child extra enables decode vision offload.
            self.assertTrue(should_offload_decode_vision(_multi_cfg(child_enabled)))
            # Explicit top-level False overrides child True.
            self.assertFalse(
                should_offload_decode_vision(
                    _multi_cfg(
                        {
                            "mm_encoder_on_prefill_only": False,
                            **child_enabled,
                        }
                    )
                )
            )
            # Nested MultiConnector child extra is also discovered.
            nested = {
                "connectors": [
                    {
                        "kv_connector": "MultiConnector",
                        "kv_connector_extra_config": child_enabled,
                    }
                ]
            }
            self.assertTrue(should_offload_decode_vision(_multi_cfg(nested)))
            # Non-MultiConnector does not walk an arbitrary "connectors" key.
            self.assertFalse(
                should_offload_decode_vision(
                    _multi_cfg(child_enabled, connector="IluNixlPushConnector")
                )
            )
            # MultiConnector without the flag anywhere stays False.
            self.assertFalse(
                should_offload_decode_vision(
                    _multi_cfg(
                        {
                            "connectors": [
                                {
                                    "kv_connector": "IluNixlPushConnector",
                                    "kv_connector_extra_config": {},
                                }
                            ]
                        }
                    )
                )
            )

    def test_wrap_cpu_offload_module_runs_cpu_weights_bit_exact(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.target import (
            _wrap_cpu_offload_module,
        )

        class _ToyBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin1 = nn.Linear(16, 32, bias=True)
                self.lin2 = nn.Linear(32, 16, bias=True)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.lin2(torch.relu(self.lin1(x)))

        torch.manual_seed(0)
        ref = _ToyBlock().to(dtype=torch.bfloat16)
        offloaded = _ToyBlock().to(dtype=torch.bfloat16)
        offloaded.load_state_dict(ref.state_dict())
        _wrap_cpu_offload_module(offloaded)

        # CPU input still works cleanly
        x_cpu = torch.randn(4, 16, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(offloaded(x_cpu), ref(x_cpu)))

        if torch.cuda.is_available():
            ref_gpu = _ToyBlock().to(device="cuda", dtype=torch.bfloat16)
            ref_gpu.load_state_dict(ref.state_dict())
            x_gpu = x_cpu.to("cuda")
            out = offloaded(x_gpu)
            expected = ref_gpu(x_gpu)
            self.assertEqual(out.device.type, "cuda")
            self.assertTrue(torch.equal(out, expected))
            # Offloaded parameters must remain strictly on CPU after forward
            for p in offloaded.parameters():
                self.assertEqual(p.device.type, "cpu")

    def test_apply_calibration_p21_headroom_floor_and_rollback(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration import (
            apply_decode_kvmem_calibration,
        )

        mib = 1024 * 1024
        fake_ep = SimpleNamespace(rank_in_group=0, world_size=16, cpu_group="ep_cpu")

        def _fake_all_gather(out_list, local_val, group=None):
            for i in range(16):
                out_list[i] = local_val

        vllm_cfg = _make_stub_config(kv_role="kv_consumer", tp=1, dp=16)

        def _run_cal(raw_mib: int, env_override: dict[str, str], p21_on: bool = True):
            worker = SimpleNamespace(
                vllm_config=vllm_cfg,
                cudagraph_memory_estimate=194 * mib,
                peak_activation_memory=(750 + 194) * mib,
                model_runner=SimpleNamespace(_ilu_uncaptured_cg_init_bytes=0),
            )
            with (
                patch("vllm.distributed.get_ep_group", return_value=fake_ep),
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration.dist.all_gather_object",
                    side_effect=_fake_all_gather,
                ),
                patch("vllm.envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", True),
                patch(
                    "vllm_iluvatar.v1.worker.prefill_state.configuration.enabled",
                    return_value=p21_on,
                ),
                patch.dict(os.environ, env_override, clear=False),
            ):
                cal = apply_decode_kvmem_calibration(worker, raw_mib * mib)
            return cal, worker._ilu_kvmem_calibration_info

        # Default TP1 reserves 896 MiB (preserving >baseline KV while leaving >1.8 GiB free)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_ILU_DSV41_P21_HEADROOM_MIB", None)
            cal_tp1_def, info_tp1_def = _run_cal(2700, {})
            self.assertEqual(cal_tp1_def, (2700 - 896) * mib)
            self.assertEqual(info_tp1_def["p21_headroom_bytes"], 896 * mib)

        # Default TP2 reserves 1024 MiB
        vllm_cfg_tp2 = _make_stub_config(kv_role="kv_consumer", tp=2, dp=8)
        worker_tp2 = SimpleNamespace(
            vllm_config=vllm_cfg_tp2,
            cudagraph_memory_estimate=194 * mib,
            peak_activation_memory=(750 + 194) * mib,
            model_runner=SimpleNamespace(_ilu_uncaptured_cg_init_bytes=0),
        )
        with (
            patch("vllm.distributed.get_ep_group", return_value=fake_ep),
            patch(
                "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration.dist.all_gather_object",
                side_effect=_fake_all_gather,
            ),
            patch("vllm.envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", True),
            patch(
                "vllm_iluvatar.v1.worker.prefill_state.configuration.enabled",
                return_value=True,
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("VLLM_ILU_DSV41_P21_HEADROOM_MIB", None)
            cal_tp2 = apply_decode_kvmem_calibration(worker_tp2, 8200 * mib)
        self.assertEqual(cal_tp2, (8200 - 1024) * mib)
        self.assertEqual(
            worker_tp2._ilu_kvmem_calibration_info["p21_headroom_bytes"], 1024 * mib
        )

        # Explicit env override works cleanly on TP1
        cal, info = _run_cal(2700, {"VLLM_ILU_DSV41_P21_HEADROOM_MIB": "1024"})
        self.assertEqual(cal, (2700 - 1024) * mib)
        self.assertEqual(info["p21_headroom_bytes"], 1024 * mib)

        # Safety floor protects minimum KV (default 1640 MiB -> >1.35M tokens on TP1)
        cal_floor, info_floor = _run_cal(
            2000,
            {
                "VLLM_ILU_DSV41_P21_HEADROOM_MIB": "1024",
                "VLLM_ILU_DSV41_P21_MIN_KV_MIB": "1640",
            },
        )
        self.assertEqual(cal_floor, 1640 * mib)
        self.assertEqual(info_floor["p21_headroom_bytes"], (2000 - 1640) * mib)

        # Rollback: VLLM_ILU_DSV41_P21_HEADROOM_MIB=0 disables deduction
        cal_off, info_off = _run_cal(2700, {"VLLM_ILU_DSV41_P21_HEADROOM_MIB": "0"})
        self.assertEqual(cal_off, 2700 * mib)
        self.assertEqual(info_off["p21_headroom_bytes"], 0)

        # When P21 prefix state is disabled, no headroom is deducted
        cal_nop21, info_nop21 = _run_cal(
            2700, {"VLLM_ILU_DSV41_P21_HEADROOM_MIB": "1024"}, p21_on=False
        )
        self.assertEqual(cal_nop21, 2700 * mib)
        self.assertEqual(info_nop21["p21_headroom_bytes"], 0)


class TestStage1ConsumerP21Hardening(unittest.TestCase):
    def _make_consumer(self, tmp_dir):
        import threading

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.pd.consumer import (
            ConsumerPrefixState,
        )

        obj = object.__new__(ConsumerPrefixState)
        obj._p21_obs_lock = threading.Lock()
        obj._p21_rank = 0
        obj._p21_dp = 0
        obj._p21_tp = 0
        obj._p21_result = tmp_dir
        obj._p21_ready = True
        obj._p21_dummy = False
        obj._p21_eager_warmed = False
        obj._p21_first_free_mib = 1536
        obj._p21_warmed_free_mib = 1024
        obj._p21_wait_s = 0.05
        obj._p21_early_veto = True
        obj._p21_reclaim_enabled = True
        obj._p21_reclaim_cooldown = 64
        obj._p21_last_reclaim_step = -64
        obj._p21_wait_samples_ms = []
        obj._p21_step_veto_reasons = {}
        obj._p21_reasons = {}
        obj._p21_min_free_mib = None
        obj._p21_last_free_mib = None
        obj._p21_counters = {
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
        return obj

    def test_summary_and_reclaim_cooldown_accounting(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            c = self._make_consumer(Path(td))
            c._p21_counters["NONE"] = 100
            c._p21_counters["GO"] = 95
            c._p21_counters["fallback"] = 5
            c._p21_counters["early_skip_wait"] = 3
            c._p21_wait_samples_ms.extend([1.0, 2.0, 5.0, 20.0, 50.0])
            c._p21_record_step_veto("mem_veto")
            c._p21_record_step_veto("no_packet")
            self.assertTrue(c._p21_can_reclaim_now())
            c._p21_last_reclaim_step = 80
            self.assertFalse(c._p21_can_reclaim_now())
            c._p21_counters["NONE"] = 144
            self.assertTrue(c._p21_can_reclaim_now())

            c._p21_save_observability()
            summary = c._p21_build_summary()
            self.assertEqual(summary["go_steps"], 95)
            self.assertEqual(summary["wait_ms"]["count"], 5)
            self.assertGreaterEqual(summary["wait_ms"]["p95_ms"], 20.0)
            self.assertEqual(summary["step_veto_reasons"]["mem_veto"], 1)
            self.assertTrue((Path(td) / "summary_0.json").exists())
            self.assertTrue((Path(td) / "counters_0.json").exists())
            self.assertTrue((Path(td) / "reasons_0.json").exists())

    def test_forward_early_veto_skips_zmq_wait_when_memory_insufficient(self):
        import tempfile
        import threading
        import time
        from pathlib import Path

        from vllm.config.compilation import CUDAGraphMode

        with tempfile.TemporaryDirectory() as td:
            c = self._make_consumer(Path(td))
            c._p21_lock = threading.Lock()
            c._p21_max_reqs = 4
            c._p21_wait_s = 0.25  # would noticeably block if waited
            c._p21_prefix = SimpleNamespace(max_tokens=24)
            c._p21_raw_tables = (torch.zeros((1, 4), dtype=torch.int32),)
            c._p21_raw_slots = torch.zeros((1, 128), dtype=torch.int64)
            c.geometry = SimpleNamespace(prefix_depth=21)
            c.device = torch.device("cpu")
            c._p21_target = SimpleNamespace(aux_hidden_state_layers=(37, 38, 39))
            c.vllm_config = SimpleNamespace(
                speculative_config=SimpleNamespace(enable_adaptive_verification=False)
            )
            c.model_runner = SimpleNamespace()
            c._p21_states = {
                "r1": {
                    "id": "r1",
                    "idx": 0,
                    "generation": 1,
                    "N": 256,
                    "eligible": True,
                    "token_sha256": "abc",
                    "blocks": [],
                }
            }
            c._p21_packets = {}
            c._p21_unavailable = set()
            c._p21_recv = {}
            c._p21_recv_metadata = {
                "r1": {"source_endpoint": {"addr": "127.0.0.1:9999"}}
            }
            c._p21_full_ready = {}
            c._p21_cache_sources = []
            c._p21_batch = SimpleNamespace(
                num_reqs=1,
                req_ids=["r1"],
                query_start_loc_np=np.array([0, 128], dtype=np.int32),
                is_prefilling_np=np.array([True]),
                prefill_len_np=np.array([256], dtype=np.int32),
                num_computed_tokens_np=np.array([128], dtype=np.int32),
                idx_mapping_np=np.array([0], dtype=np.int32),
            )

            ctx = SimpleNamespace(
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                attn_metadata={},
            )
            fake_ep = SimpleNamespace(world_size=1, cpu_group="cpu")
            fake_tp = SimpleNamespace(world_size=1)

            def _fake_gather(out_list, tensor, group=None):
                out_list[0].copy_(tensor)

            mib = 1024 * 1024
            with (
                patch("vllm.forward_context.get_forward_context", return_value=ctx),
                patch("vllm.distributed.get_ep_group", return_value=fake_ep),
                patch("vllm.distributed.get_tp_group", return_value=fake_tp),
                patch("vllm.distributed.get_dp_group", return_value=fake_ep),
                patch("torch.cuda.is_current_stream_capturing", return_value=False),
                patch("torch.cuda.mem_get_info", return_value=(600 * mib, 32768 * mib)),
                patch("torch.cuda.memory_reserved", return_value=1000 * mib),
                patch("torch.cuda.memory_allocated", return_value=950 * mib),
                patch("torch.distributed.all_gather", side_effect=_fake_gather),
            ):
                t0 = time.monotonic()
                out = c.forward(lambda *a, **kw: "fallback_ok", None, None, None)
                elapsed = time.monotonic() - t0

            self.assertEqual(out, "fallback_ok")
            self.assertLess(elapsed, 0.1)
            self.assertEqual(c._p21_counters["early_skip_wait"], 1)
            self.assertEqual(c._p21_counters["fallback"], 1)
            self.assertEqual(c._p21_counters["GO"], 0)
            self.assertEqual(len(c._p21_wait_samples_ms), 0)
            self.assertEqual(c._p21_step_veto_reasons.get("mem_veto_early"), 1)
            self.assertEqual(c._p21_reasons.get("no_packet", 0), 0)

    def test_forward_collective_cache_reclaim_recovers_memory_veto(self):
        import tempfile
        import threading
        from pathlib import Path

        from vllm.config.compilation import CUDAGraphMode

        with tempfile.TemporaryDirectory() as td:
            c = self._make_consumer(Path(td))
            c._p21_lock = threading.Lock()
            c._p21_max_reqs = 4
            c._p21_eager_warmed = True
            c._p21_prefix = SimpleNamespace(max_tokens=24)
            c._p21_raw_tables = (torch.zeros((1, 4), dtype=torch.int32),)
            c._p21_raw_slots = torch.zeros((1, 6), dtype=torch.int64)
            c.geometry = SimpleNamespace(prefix_depth=21)
            c.device = torch.device("cpu")
            c._p21_target = SimpleNamespace(aux_hidden_state_layers=(37, 38, 39))
            c.vllm_config = SimpleNamespace(
                speculative_config=SimpleNamespace(enable_adaptive_verification=False)
            )
            c.model_runner = SimpleNamespace()
            c._p21_states = {}
            c._p21_packets = {}
            c._p21_unavailable = set()
            c._p21_recv = {}
            c._p21_recv_metadata = {}
            c._p21_full_ready = {}
            c._p21_cache_sources = []
            # Idle peer rank (dummy=True, no tails) whose memory is below 1024 MiB
            # before empty_cache() and 1400 MiB after empty_cache(), while rank 1 has a tail.
            c._p21_batch = SimpleNamespace(
                num_reqs=1,
                req_ids=["dummy_req"],
                query_start_loc_np=np.array([0, 6], dtype=np.int32),
                is_prefilling_np=np.array([False]),
                prefill_len_np=np.array([0], dtype=np.int32),
                num_computed_tokens_np=np.array([10], dtype=np.int32),
                idx_mapping_np=np.array([0], dtype=np.int32),
            )
            ctx = SimpleNamespace(
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                attn_metadata={},
            )
            fake_ep = SimpleNamespace(world_size=2, cpu_group="cpu")
            fake_tp = SimpleNamespace(world_size=1)
            mib = 1024 * 1024
            empty_calls = []

            def _fake_gather(out_list, tensor, group=None):
                out_list[0].copy_(tensor)
                # Peer rank 1: statically & mem eligible with 1 tail
                out_list[1].copy_(
                    torch.tensor([1, 0, 1, 24, 0, 1, 1, 0], dtype=torch.int64)
                )

            # Trigger reclaim and stop right after the second vote (simulate post-reclaim mem still failing to keep unit test self-contained,
            # or verify empty_cache + reclaim_attempts + mem_ok flip!)
            mem_calls_fail_after = iter(
                [(900 * mib, 32768 * mib), (950 * mib, 32768 * mib)]
            )
            with (
                patch("vllm.forward_context.get_forward_context", return_value=ctx),
                patch("vllm.distributed.get_ep_group", return_value=fake_ep),
                patch("vllm.distributed.get_tp_group", return_value=fake_tp),
                patch("vllm.distributed.get_dp_group", return_value=fake_ep),
                patch("torch.cuda.is_current_stream_capturing", return_value=False),
                patch(
                    "torch.cuda.mem_get_info",
                    side_effect=lambda: next(mem_calls_fail_after),
                ),
                patch("torch.cuda.memory_reserved", return_value=2000 * mib),
                patch("torch.cuda.memory_allocated", return_value=1400 * mib),
                patch(
                    "torch.cuda.empty_cache", side_effect=lambda: empty_calls.append(1)
                ),
                patch("torch.distributed.all_gather", side_effect=_fake_gather),
            ):
                out = c.forward(
                    lambda *a, **kw: "fallback_after_reclaim", None, None, None
                )

            self.assertEqual(out, "fallback_after_reclaim")
            self.assertEqual(len(empty_calls), 1)
            self.assertEqual(c._p21_counters["cache_reclaim_attempts"], 1)
            self.assertEqual(c._p21_counters["cache_reclaim_success"], 0)
            self.assertEqual(c._p21_step_veto_reasons.get("mem_veto"), 1)
            # Cooldown prevents immediate second reclaim
            self.assertFalse(c._p21_can_reclaim_now())


class TestProducerP21TerminalLayerFix(unittest.TestCase):
    def test_p21_step_kv_only_on_non_tail_chunks_and_rollback(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model import (
            IluDeepseekV41DecoderLayer,
        )

        layer = object.__new__(IluDeepseekV41DecoderLayer)
        nn.Module.__init__(layer)
        layer.layer_id = 20
        layer.producer_kv_only = False
        layer._fuse_attn_allreduce_post = False
        layer.engram = None
        layer.attn_norm = nn.Identity()
        layer.ffn_norm = nn.Identity()
        layer.hc_attn_fn = None
        layer.hc_attn_scale = None
        layer.hc_attn_base = None
        layer.hc_ffn_fn = None
        layer.hc_ffn_scale = None
        layer.hc_ffn_base = None

        attn_calls = []
        ffn_calls = []

        def _fake_pre(x, name, *args, **kwargs):
            return (
                torch.ones(x.shape[0], 1),
                torch.ones(x.shape[0], 1),
                x[:, 0, :],
                torch.ones(x.shape[0], 1),
                None,
                None,
            )

        def _fake_attn(positions, h, llama_4_scaling=None, *, cache_only=False):
            attn_calls.append(cache_only)
            return h + 1.0

        def _fake_ffn(h, input_ids):
            ffn_calls.append(h.shape[0])
            return h * 2.0

        layer._hc_pre_mixes = _fake_pre
        layer.attn = _fake_attn
        layer.ffn = _fake_ffn
        layer._mhc = SimpleNamespace(
            hc_post_sqrsum=lambda h, res, post, comb: (res, None)
        )

        x = torch.zeros(4, 2, 8)
        positions = torch.arange(4, dtype=torch.int64)
        input_ids = torch.arange(4, dtype=torch.int32)
        pre_mix = torch.ones(4, 2)
        ctx = SimpleNamespace(additional_kwargs={})

        with (
            patch(
                "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model.get_forward_context",
                return_value=ctx,
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("VLLM_ILU_DSV41_P21_STEP_KV_ONLY", None)
            # 1) Non-tail chunk (ffn_rows == ()) -> dynamic cache_only=True, FFN skipped
            attn_calls.clear()
            ffn_calls.clear()
            layer.forward(x, positions, input_ids, pre_mix, ffn_rows=())
            self.assertEqual(attn_calls, [True])
            self.assertEqual(ffn_calls, [])

            # 2) Tail chunk (ffn_rows == (2, 3)) -> full attn (cache_only=False) + 2-row FFN
            attn_calls.clear()
            ffn_calls.clear()
            layer.forward(x, positions, input_ids, pre_mix, ffn_rows=(2, 3))
            self.assertEqual(attn_calls, [False])
            self.assertEqual(ffn_calls, [2])

            # 3) Rollback: VLLM_ILU_DSV41_P21_STEP_KV_ONLY=0 disables dynamic cache_only
            with patch.dict(
                os.environ, {"VLLM_ILU_DSV41_P21_STEP_KV_ONLY": "0"}, clear=False
            ):
                attn_calls.clear()
                ffn_calls.clear()
                layer.forward(x, positions, input_ids, pre_mix, ffn_rows=())
                self.assertEqual(attn_calls, [False])
                self.assertEqual(ffn_calls, [])

    def test_short_context_bypass_populates_candidate_blocks_and_rollback(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.attention import (
            IluDeepseekV41Indexer,
        )

        idx = object.__new__(IluDeepseekV41Indexer)
        nn.Module.__init__(idx)
        idx.owns_k = False
        idx.compress_ratio = 1
        idx.topk_tokens = 512
        idx.k_cache = SimpleNamespace(prefix="layers.20.attn.indexer.k_cache")
        idx.topk_indices_buffer = torch.full((8, 512), -1, dtype=torch.int32)
        idx.topk_lens_buffer = torch.zeros(8, dtype=torch.int32)
        # Seed with stale non-zero garbage to verify overwrite + -1 padding
        cand = torch.full((8, 2048), 999, dtype=torch.int32)
        idx.indexer_op = SimpleNamespace(
            candidate_blocks=cand,
            candidate_block_size=8,
            candidate_write=True,
        )

        md = SimpleNamespace(
            max_seq_len=32,
            num_decode_tokens=0,
            num_prefill_tokens=4,
        )
        ctx = SimpleNamespace(attn_metadata={idx.k_cache.prefix: md})
        positions = torch.tensor([0, 7, 8, 25], dtype=torch.int64)

        with (
            patch(
                "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.attention.get_forward_context",
                return_value=ctx,
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch(
                "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.attention.ixfops.fill_short_context_topk"
            ),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("VLLM_ILU_DSV41_P21_PRODUCER_FULL_L20", None)
            out = idx.forward(None, None, None, positions, None)
            self.assertEqual(out, (None, None, None))
            # pos=0 -> 1 block [0], pos=7 -> 1 block [0], pos=8 -> 2 blocks [0,1], pos=25 -> 4 blocks [0,1,2,3]
            self.assertEqual(cand[0, :4].tolist(), [0, -1, -1, -1])
            self.assertEqual(cand[1, :4].tolist(), [0, -1, -1, -1])
            self.assertEqual(cand[2, :4].tolist(), [0, 1, -1, -1])
            self.assertEqual(cand[3, :5].tolist(), [0, 1, 2, 3, -1])
            self.assertTrue(torch.all(cand[:4, 64:] == -1))
            # Uncovered rows [4:] untouched
            self.assertTrue(torch.all(cand[4:] == 999))

            # Rollback switch skips short-context candidate write
            cand.fill_(777)
            with patch.dict(
                os.environ, {"VLLM_ILU_DSV41_P21_PRODUCER_FULL_L20": "0"}, clear=False
            ):
                out = idx.forward(None, None, None, positions, None)
                self.assertEqual(out, (None, None, None))
                self.assertTrue(torch.all(cand == 777))

    def test_p21_producer_full_l20_switch_disables_static_kv_only(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
            dsv41_p21_producer_full_l20_enabled,
        )
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model import (
            IluDeepseekV41DecoderLayer,
        )

        # Verify init-time producer_kv_only decision with P21 on/off and rollback
        vllm_cfg = _make_stub_config(kv_role="kv_producer", tp=1, dp=1)
        vllm_cfg.model_config.hf_config.hidden_size = 64
        vllm_cfg.model_config.hf_config.rms_norm_eps = 1e-6
        vllm_cfg.model_config.hf_config.hc_mult = 4
        vllm_cfg.model_config.hf_config.hc_sinkhorn_iters = 1
        vllm_cfg.model_config.hf_config.hc_eps = 1e-6

        def _build_l20(p21_on: bool, env_override: dict[str, str]):
            with (
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model.producer_kv_only_layer",
                    return_value=20,
                ),
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model.prefix_state_enabled",
                    return_value=p21_on,
                ),
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model.get_tensor_model_parallel_world_size",
                    return_value=1,
                ),
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model.IluDeepseekV41Attention",
                    return_value=nn.Identity(),
                ),
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model.IluDeepseekV41MoE",
                    return_value=nn.Linear(4, 4),
                ),
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model.RMSNorm",
                    return_value=nn.Identity(),
                ),
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model.resolve_mhc_role_backend",
                    return_value="stock",
                ),
                patch.dict(os.environ, env_override, clear=False),
            ):
                return IluDeepseekV41DecoderLayer(vllm_cfg, prefix="model.layers.20")

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_ILU_DSV41_P21_PRODUCER_FULL_L20", None)
            self.assertTrue(dsv41_p21_producer_full_l20_enabled())
            # P21 on -> Layer 20 keeps real MoE FFN and producer_kv_only=False
            l_p21 = _build_l20(True, {})
            self.assertFalse(l_p21.producer_kv_only)
            self.assertIsInstance(l_p21.ffn, nn.Linear)
            # P21 off -> Layer 20 keeps static producer_kv_only=True (PPMissingLayer)
            l_nop21 = _build_l20(False, {})
            self.assertTrue(l_nop21.producer_kv_only)
            self.assertNotIsInstance(l_nop21.ffn, nn.Linear)
            # Rollback env=0 -> reverts to static producer_kv_only=True
            l_rb = _build_l20(True, {"VLLM_ILU_DSV41_P21_PRODUCER_FULL_L20": "0"})
            self.assertTrue(l_rb.producer_kv_only)
            self.assertNotIsInstance(l_rb.ffn, nn.Linear)


class TestP02ConsumerC1ConcurrencyAndHardening(unittest.TestCase):
    def _make_c1_consumer(self, tmp_dir):
        import threading
        from collections import deque

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.pd.consumer import (
            ConsumerPrefixState,
        )

        obj = object.__new__(ConsumerPrefixState)
        obj._p21_lock = threading.Lock()
        obj._p21_obs_lock = threading.Lock()
        obj._p21_stop = threading.Event()
        obj._p21_wake = threading.Event()
        obj._p21_packet_arrived = threading.Event()
        obj._p21_thread = None
        obj._p21_endpoint_workers = {}
        obj._p21_receiver_alive = False
        obj._p21_receiver_error = None
        obj._p21_rank = 0
        obj._p21_dp = 0
        obj._p21_tp = 0
        obj._p21_nonce = "nonce-local"
        obj._p21_result = tmp_dir
        obj._p21_ready = True
        obj._p21_dummy = False
        obj._p21_eager_warmed = True
        obj._p21_first_free_mib = 1536
        obj._p21_warmed_free_mib = 1024
        obj._p21_wait_s = 0.06
        obj._p21_early_veto = True
        obj._p21_reclaim_enabled = True
        obj._p21_reclaim_cooldown = 64
        obj._p21_debug_go_json = False
        obj._p21_shared_deadline = True
        obj._p21_per_endpoint_receiver = True
        obj._p21_endpoint_cooldown_s = 0.05
        obj._p21_allow_run_uuid_rotation = True
        obj._p21_wait_window_size = 64
        obj._p21_last_reclaim_step = -64
        obj._p21_wait_samples_ms = deque(maxlen=64)
        obj._p21_wait_total_count = 0
        obj._p21_wait_total_sum_ms = 0.0
        obj._p21_wait_global_max_ms = 0.0
        obj._p21_wait_window_seq = 0
        obj._p21_wait_window_start_ts = __import__("time").time()
        obj._p21_wait_window_buf = []
        obj._p21_wait_closed_windows = deque(maxlen=64)
        obj._p21_states = {}
        obj._p21_generation = {}
        obj._p21_packets = {}
        obj._p21_host_inflight = []
        obj._p21_unavailable = {}
        obj._p21_next_poll_ts = {}
        obj._p21_prefetch_poll_s = 0.020
        obj._p21_endpoint_idle_s = 300.0
        obj._p21_unavailable_max = 4096
        obj._p21_remote_runs = {}
        obj._p21_retired_runs = {}
        obj._p21_recv = {}
        obj._p21_recv_metadata = {}
        obj._p21_full_ready = {}
        obj._p21_reasons = {}
        obj._p21_step_veto_reasons = {}
        obj._p21_min_free_mib = None
        obj._p21_last_free_mib = None
        obj._p21_ring_rows = {}
        obj.geometry = SimpleNamespace(prefix_depth=21)
        obj.device = torch.device("cpu")
        obj._p21_target = SimpleNamespace(aux_hidden_state_layers=(37, 38, 39))
        obj.vllm_config = SimpleNamespace(
            speculative_config=SimpleNamespace(enable_adaptive_verification=False)
        )
        obj.model_runner = SimpleNamespace()
        obj._p21_max_reqs = 4
        obj._p21_prefix = SimpleNamespace(max_tokens=24)
        obj._p21_raw_tables = (torch.zeros((4, 4), dtype=torch.int32),)
        obj._p21_raw_slots = torch.zeros((4, 512), dtype=torch.int64)
        obj._p21_cache_sources = []
        obj._p21_counters = {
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
            "steps_with_tail": 0,
            "eligible_fresh_tail_steps": 0,
            "shared_deadline_timeouts": 0,
            "zmq_errors": 0,
            "receiver_errors": 0,
            "receiver_dead_skips": 0,
            "run_uuid_rotations": 0,
            "stale_run_uuid_rejects": 0,
        }
        return obj

    def test_bind_metadata_lock_race_with_collect_pending(self):
        import tempfile
        import threading
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            c = self._make_c1_consumer(Path(td))
            errors = []

            def writer():
                try:
                    for i in range(400):
                        rid = f"req-{i}"
                        meta = SimpleNamespace(
                            source_full_ready_receipts={},
                            reqs_to_recv={
                                rid: SimpleNamespace(
                                    prompt_token_len=256,
                                    local_block_ids=[[1, 2]],
                                    engine_id="p1",
                                )
                            },
                            source_state_endpoints={
                                rid: {
                                    "engine_id": "p1",
                                    "addr": "127.0.0.1:6600",
                                    "N": 256,
                                    "token_sha256": f"sha-{i}",
                                }
                            },
                        )
                        c.bind_metadata(meta)
                except Exception as exc:
                    errors.append(exc)

            def reader():
                try:
                    for _ in range(400):
                        c._p21_collect_pending()
                except Exception as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=writer)
            t2 = threading.Thread(target=reader)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)
            self.assertEqual(errors, [])
            self.assertEqual(len(c._p21_recv_metadata), 400)

    def test_shared_single_step_deadline_across_multiple_tails(self):
        import tempfile
        import time
        from pathlib import Path

        from vllm.config.compilation import CUDAGraphMode

        with tempfile.TemporaryDirectory() as td:
            c = self._make_c1_consumer(Path(td))
            c._p21_wait_s = 0.06
            c._p21_shared_deadline = True
            for i, rid in enumerate(("r1", "r2", "r3")):
                c._p21_states[rid] = {
                    "id": rid,
                    "idx": i,
                    "generation": 1,
                    "N": 256,
                    "eligible": True,
                    "token_sha256": f"sha-{i}",
                    "blocks": [],
                }
                c._p21_recv_metadata[rid] = {
                    "source_endpoint": {"engine_id": "p1", "addr": "127.0.0.1:6600"}
                }
            # Put one packet already ready; two still missing -> should wait only 1x 0.06s, not 2x/3x
            c._p21_packets["r1"] = {"metadata": {"published_mono_ns": 1}}
            c._p21_batch = SimpleNamespace(
                num_reqs=3,
                req_ids=["r1", "r2", "r3"],
                query_start_loc_np=np.array([0, 128, 256, 384], dtype=np.int32),
                is_prefilling_np=np.array([True, True, True]),
                prefill_len_np=np.array([256, 256, 256], dtype=np.int32),
                num_computed_tokens_np=np.array([128, 128, 128], dtype=np.int32),
                idx_mapping_np=np.array([0, 1, 2], dtype=np.int32),
            )
            ctx = SimpleNamespace(
                cudagraph_runtime_mode=CUDAGraphMode.NONE, attn_metadata={}
            )
            fake_ep = SimpleNamespace(world_size=1, cpu_group="cpu")
            fake_tp = SimpleNamespace(world_size=1)
            mib = 1024 * 1024
            with (
                patch("vllm.forward_context.get_forward_context", return_value=ctx),
                patch("vllm.distributed.get_ep_group", return_value=fake_ep),
                patch("vllm.distributed.get_tp_group", return_value=fake_tp),
                patch("vllm.distributed.get_dp_group", return_value=fake_ep),
                patch("torch.cuda.is_current_stream_capturing", return_value=False),
                patch(
                    "torch.cuda.mem_get_info", return_value=(4000 * mib, 32768 * mib)
                ),
                patch("torch.cuda.memory_reserved", return_value=1000 * mib),
                patch("torch.cuda.memory_allocated", return_value=950 * mib),
                patch(
                    "torch.distributed.all_gather",
                    side_effect=lambda o, t, group=None: o[0].copy_(t),
                ),
            ):
                t0 = time.monotonic()
                out = c.forward(lambda *a, **kw: "fallback_shared", None, None, None)
                elapsed = time.monotonic() - t0

            self.assertEqual(out, "fallback_shared")
            # Shared deadline should be ~0.06s, strictly under 2x 0.06s (0.11s)
            self.assertGreaterEqual(elapsed, 0.05)
            self.assertLess(elapsed, 0.11)
            self.assertEqual(c._p21_counters["shared_deadline_timeouts"], 1)
            # Arrived packet r1 is still retained (not discarded on deadline)
            self.assertIn("r1", c._p21_packets)

    def test_receiver_crash_observable_and_fast_skip_wait(self):
        import tempfile
        import time
        from pathlib import Path

        from vllm.config.compilation import CUDAGraphMode

        with tempfile.TemporaryDirectory() as td:
            c = self._make_c1_consumer(Path(td))
            c._p21_wait_s = 0.25
            c._p21_prefix_memory = {}
            c.vllm_config = SimpleNamespace(
                model_config=SimpleNamespace(max_model_len=1048576),
                speculative_config=SimpleNamespace(enable_adaptive_verification=False),
            )
            with patch.object(
                c, "_p21_receiver", side_effect=RuntimeError("boom-receiver")
            ):
                c.start()
                c._p21_thread.join(timeout=5)

            self.assertFalse(c._p21_receiver_alive)
            self.assertIn("boom-receiver", c._p21_receiver_error or "")
            self.assertEqual(c._p21_counters["receiver_errors"], 1)
            self.assertTrue((Path(td) / "error_receiver_0.json").exists())

            # forward() must skip waiting 250ms when receiver is dead
            c._p21_states["r1"] = {
                "id": "r1",
                "idx": 0,
                "generation": 1,
                "N": 256,
                "eligible": True,
                "token_sha256": "sha",
                "blocks": [],
            }
            c._p21_recv_metadata["r1"] = {
                "source_endpoint": {"engine_id": "p1", "addr": "127.0.0.1:6600"}
            }
            c._p21_batch = SimpleNamespace(
                num_reqs=1,
                req_ids=["r1"],
                query_start_loc_np=np.array([0, 128], dtype=np.int32),
                is_prefilling_np=np.array([True]),
                prefill_len_np=np.array([256], dtype=np.int32),
                num_computed_tokens_np=np.array([128], dtype=np.int32),
                idx_mapping_np=np.array([0], dtype=np.int32),
            )
            ctx = SimpleNamespace(
                cudagraph_runtime_mode=CUDAGraphMode.NONE, attn_metadata={}
            )
            fake_ep = SimpleNamespace(world_size=1, cpu_group="cpu")
            fake_tp = SimpleNamespace(world_size=1)
            mib = 1024 * 1024
            from vllm.v1.worker.gpu.attn_utils import (
                build_slot_mappings_by_layer,  # noqa: F401
            )

            with (
                patch("vllm.forward_context.get_forward_context", return_value=ctx),
                patch("vllm.distributed.get_ep_group", return_value=fake_ep),
                patch("vllm.distributed.get_tp_group", return_value=fake_tp),
                patch("vllm.distributed.get_dp_group", return_value=fake_ep),
                patch("torch.cuda.is_current_stream_capturing", return_value=False),
                patch(
                    "torch.cuda.mem_get_info", return_value=(4000 * mib, 32768 * mib)
                ),
                patch("torch.cuda.memory_reserved", return_value=1000 * mib),
                patch("torch.cuda.memory_allocated", return_value=950 * mib),
                patch(
                    "torch.distributed.all_gather",
                    side_effect=lambda o, t, group=None: o[0].copy_(t),
                ),
            ):
                t0 = time.monotonic()
                c.forward(lambda *a, **kw: "fallback_dead", None, None, None)
                elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.08)
            self.assertEqual(len(c._p21_wait_samples_ms), 0)
            self.assertEqual(c._p21_counters["receiver_dead_skips"], 1)
            self.assertEqual(c._p21_reasons.get("receiver_dead"), 1)

    def test_per_endpoint_receiver_hol_isolation_and_cooldown_recovery(self):
        import tempfile
        import time
        from pathlib import Path

        import zmq

        with tempfile.TemporaryDirectory() as td:
            c = self._make_c1_consumer(Path(td))
            c._p21_endpoint_cooldown_s = 0.04
            c._p21_prefix_memory = {}
            c.vllm_config = SimpleNamespace(
                model_config=SimpleNamespace(max_model_len=1048576),
                speculative_config=SimpleNamespace(enable_adaptive_verification=False),
            )
            bad_ep = {
                "engine_id": "p_bad",
                "addr": "127.0.0.1:19991",
                "N": 256,
                "token_sha256": "s_bad",
            }
            good_ep = {
                "engine_id": "p_good",
                "addr": "127.0.0.1:19992",
                "N": 256,
                "token_sha256": "s_good",
            }
            c._p21_recv_metadata["req_bad"] = {"source_endpoint": bad_ep}
            c._p21_recv_metadata["req_good"] = {"source_endpoint": good_ep}

            bad_attempts = {"n": 0}
            good_ready_at = {}

            class _FakeTensor:
                def pin_memory(self):
                    return b"pinned"

            def fake_fetch(
                sock, engine_id, rid, tp, N, sha, geometry=None, ring_rows=None
            ):
                if engine_id == "p_bad":
                    bad_attempts["n"] += 1
                    if bad_attempts["n"] == 1:
                        time.sleep(0.18)
                        raise zmq.Again("simulated timeout")
                    return (
                        {
                            "status": "READY",
                            "metadata": {"run_uuid": "u_bad"},
                            "source": {},
                        },
                        b"\x00" * 16,
                    )
                good_ready_at["t"] = time.monotonic()
                return (
                    {
                        "status": "READY",
                        "metadata": {"run_uuid": "u_good"},
                        "source": {},
                    },
                    b"\x00" * 16,
                )

            t0 = time.monotonic()
            with (
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.pd.consumer.fetch_state",
                    side_effect=fake_fetch,
                ),
                patch("torch.frombuffer", return_value=_FakeTensor()),
            ):
                c.start()
                try:
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        with c._p21_lock:
                            if (
                                "req_good" in c._p21_packets
                                and "req_bad" in c._p21_packets
                            ):
                                break
                        time.sleep(0.005)
                finally:
                    c.shutdown()

            self.assertIn("req_good", c._p21_packets)
            # Healthy endpoint completed well before bad endpoint's 180ms timeout finished!
            self.assertLess(good_ready_at["t"] - t0, 0.14)
            # Bad endpoint automatically recovered after cooldown
            self.assertIn("req_bad", c._p21_packets)
            self.assertGreaterEqual(bad_attempts["n"], 2)
            self.assertGreaterEqual(c._p21_counters["zmq_errors"], 1)

    def test_run_uuid_rotation_and_stale_reversion_rejection(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            c = self._make_c1_consumer(Path(td))
            with c._p21_lock:
                c._p21_validate_and_update_run_uuid_locked("p1", "uuid-1")
                c._p21_packets["old_req"] = {
                    "remote_engine_id": "p1",
                    "metadata": {"run_uuid": "uuid-1"},
                }
                # Same generation passes
                c._p21_validate_and_update_run_uuid_locked("p1", "uuid-1")
                # New registration generation rotates cleanly & evicts stale packets
                c._p21_validate_and_update_run_uuid_locked("p1", "uuid-2")
                self.assertEqual(c._p21_remote_runs["p1"], "uuid-2")
                self.assertNotIn("old_req", c._p21_packets)
                self.assertEqual(c._p21_counters["run_uuid_rotations"], 1)
                # Stale reply trying to revert back to uuid-1 MUST be rejected
                with self.assertRaisesRegex(ValueError, "Stale producer run_uuid"):
                    c._p21_validate_and_update_run_uuid_locked("p1", "uuid-1")
                self.assertEqual(c._p21_remote_runs["p1"], "uuid-2")
                self.assertEqual(c._p21_counters["stale_run_uuid_rejects"], 1)
                # Rollback switch forbids rotation
                c._p21_allow_run_uuid_rotation = False
                with self.assertRaisesRegex(
                    ValueError, "Producer service lifetime changed"
                ):
                    c._p21_validate_and_update_run_uuid_locked("p1", "uuid-3")

    def test_windowed_wait_samples_past_4096_and_debug_go_json_switch(self):
        import tempfile
        from pathlib import Path

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
            dsv41_p21_debug_go_json_enabled,
        )

        with tempfile.TemporaryDirectory() as td:
            c = self._make_c1_consumer(Path(td))
            c._p21_wait_window_size = 64
            c._p21_wait_samples_ms = __import__("collections").deque(maxlen=64)
            # Feed 150 samples: first 64 are 1.0ms, next 64 are 10.0ms, last 22 are 50.0ms
            for _ in range(64):
                c._p21_record_wait_sample(1.0)
            for _ in range(64):
                c._p21_record_wait_sample(10.0)
            for _ in range(22):
                c._p21_record_wait_sample(50.0)
            summary = c._p21_build_summary()
            self.assertEqual(summary["wait_ms"]["count"], 150)
            self.assertEqual(summary["wait_ms"]["window_count"], 64)
            self.assertEqual(summary["wait_ms"]["max_ms"], 50.0)
            self.assertEqual(summary["wait_ms"]["all_time_max_ms"], 50.0)
            # 2 closed windows + 1 open window
            self.assertEqual(len(summary["wait_windows"]), 3)
            self.assertEqual(summary["wait_windows"][0]["p50_ms"], 1.0)
            self.assertEqual(summary["wait_windows"][1]["p50_ms"], 10.0)
            self.assertEqual(summary["wait_windows"][2]["p50_ms"], 50.0)
            self.assertTrue(summary["wait_windows"][2].get("open"))
            # Default debug_go_json is False
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("VLLM_ILU_DSV41_P21_DEBUG_GO_JSON", None)
                self.assertFalse(dsv41_p21_debug_go_json_enabled())
                with patch.dict(
                    os.environ, {"VLLM_ILU_DSV41_P21_DEBUG_GO_JSON": "1"}, clear=False
                ):
                    self.assertTrue(dsv41_p21_debug_go_json_enabled())

    def test_cr_ilu_1_per_rid_prefetch_backoff_and_admitted_priority(self):
        import tempfile
        from pathlib import Path

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
            dsv41_p21_prefetch_poll_ms,
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_ILU_DSV41_P21_PREFETCH_POLL_MS", None)
            self.assertEqual(dsv41_p21_prefetch_poll_ms(), 20)
            with patch.dict(os.environ, {"VLLM_ILU_DSV41_P21_PREFETCH_POLL_MS": "0"}):
                self.assertEqual(dsv41_p21_prefetch_poll_ms(), 0)

        with tempfile.TemporaryDirectory() as td:
            c = self._make_c1_consumer(Path(td))
            c._p21_prefetch_poll_s = 0.050
            ep = {
                "engine_id": "p1",
                "addr": "127.0.0.1:6600",
                "N": 256,
                "token_sha256": "s1",
            }
            c._p21_recv_metadata["r_pre"] = {"source_endpoint": ep}
            c._p21_recv_metadata["r_adm"] = {"source_endpoint": ep}
            c._p21_states["r_adm"] = {
                "id": "r_adm",
                "idx": 0,
                "generation": 1,
                "N": 256,
                "eligible": True,
                "token_sha256": "s1",
                "blocks": [],
            }
            fake_ctx = SimpleNamespace(
                socket=lambda *a, **kw: SimpleNamespace(
                    setsockopt=lambda *a, **kw: None,
                    connect=lambda *a, **kw: None,
                    close=lambda: None,
                )
            )
            with patch(
                "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.pd.consumer.fetch_state",
                return_value=({"status": "PENDING"}, b""),
            ):
                # Pending prefetch sets next_poll_ts backoff; admitted stays immediate
                pending0, _ = c._p21_collect_pending_with_wait()
                self.assertEqual([s["id"] for s in pending0], ["r_adm", "r_pre"])
                out_adm = c._p21_fetch_one(pending0[0], fake_ctx, {})
                out_pre = c._p21_fetch_one(pending0[1], fake_ctx, {})
                self.assertEqual(out_adm, "pending_admitted")
                self.assertEqual(out_pre, "pending_prefetch")
                self.assertNotIn("r_adm", c._p21_next_poll_ts)
                self.assertIn("r_pre", c._p21_next_poll_ts)

                # Immediately after PENDING: r_adm is still eligible, r_pre is skipped by backoff
                pending1, wait_s = c._p21_collect_pending_with_wait()
                self.assertEqual([s["id"] for s in pending1], ["r_adm"])
                self.assertIsNotNone(wait_s)
                self.assertGreater(c._p21_counters.get("prefetch_backoff_skips", 0), 0)

                # Admitting r_pre via add_request immediately clears backoff and wakes endpoint worker
                wake_ev = __import__("threading").Event()
                c._p21_endpoint_workers[("p1", "127.0.0.1:6600")] = {"wake": wake_ev}
                c.request_eligible = lambda req: True
                c.initial_blocks = lambda req: []
                c.add_request(
                    1,
                    SimpleNamespace(
                        req_id="r_pre", prompt_len=256, prefill_token_ids=[1] * 256
                    ),
                )
                self.assertNotIn("r_pre", c._p21_next_poll_ts)
                self.assertTrue(wake_ev.is_set())
                pending2, _ = c._p21_collect_pending_with_wait()
                self.assertEqual(sorted(s["id"] for s in pending2), ["r_adm", "r_pre"])

    def test_cr_ilu_2_reap_host_inflight_outside_lock(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            c = self._make_c1_consumer(Path(td))
            query_saw_locked = []
            del_saw_locked = []

            class _FakeEvent:
                def __init__(self, done):
                    self.done = done

                def query(self):
                    query_saw_locked.append(c._p21_lock.locked())
                    return self.done

            class _TrackedPacket:
                def __del__(self):
                    del_saw_locked.append(c._p21_lock.locked())

            c._p21_host_inflight = [
                {"event": None, "packet": "recording"},
                {"event": _FakeEvent(False), "packet": "inflight"},
                {"event": _FakeEvent(True), "packet": _TrackedPacket()},
            ]
            reaped = c._p21_reap_host_inflight()
            self.assertEqual(reaped, 1)
            self.assertEqual(len(c._p21_host_inflight), 2)
            self.assertEqual(query_saw_locked, [False, False])
            self.assertEqual(del_saw_locked, [False])

    def test_cr_ilu_3_terminal_cleanup_late_reply_cap_obs_io_and_idle_reap(self):
        import tempfile
        import threading
        import time
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            c = self._make_c1_consumer(Path(td))
            c._p21_unavailable_max = 4
            ep = {
                "engine_id": "p1",
                "addr": "127.0.0.1:6600",
                "N": 256,
                "token_sha256": "s1",
            }

            # 1) failed_recving cleans recv_metadata, packets, recv, full_ready, next_poll_ts
            c._p21_recv_metadata["r_fail"] = {"source_endpoint": ep}
            c._p21_packets["r_fail"] = {"dummy": 1}
            c._p21_recv["r_fail"] = {"dummy": 1}
            c._p21_full_ready["r_fail"] = {"dummy": 1}
            c._p21_next_poll_ts["r_fail"] = time.monotonic() + 10.0
            c.receive_results(
                SimpleNamespace(failed_recving={"r_fail"}, finished_recving=set())
            )
            self.assertNotIn("r_fail", c._p21_recv_metadata)
            self.assertNotIn("r_fail", c._p21_packets)
            self.assertNotIn("r_fail", c._p21_recv)
            self.assertNotIn("r_fail", c._p21_full_ready)
            self.assertNotIn("r_fail", c._p21_next_poll_ts)

            # 2) Pre-admission legitimate prefetch is preserved by remove_request(rid) when not admitted,
            #    but definitively cleaned by observe_scheduler_output(finished_req_ids={rid}).
            c._p21_recv_metadata["r_pref"] = {"source_endpoint": ep}
            c.remove_request("r_pref")
            self.assertIn("r_pref", c._p21_recv_metadata)
            sched_out = SimpleNamespace(
                block_table_updates={},
                finished_req_ids={"r_pref"},
                preempted_req_ids=set(),
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
            )
            c.observe_scheduler_output(sched_out)
            self.assertNotIn("r_pref", c._p21_recv_metadata)

            # 3) Late fetch_state READY reply for already-cleaned rid must NOT be stored
            fake_ctx = SimpleNamespace(
                socket=lambda *a, **kw: SimpleNamespace(
                    setsockopt=lambda *a, **kw: None,
                    connect=lambda *a, **kw: None,
                    close=lambda: None,
                )
            )

            class _FakeTensor:
                def pin_memory(self):
                    return b"pinned"

            with (
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.pd.consumer.fetch_state",
                    return_value=(
                        {
                            "status": "READY",
                            "metadata": {"run_uuid": "u1"},
                            "source": {},
                        },
                        b"\x00" * 8,
                    ),
                ),
                patch("torch.frombuffer", return_value=_FakeTensor()),
            ):
                c._p21_fetch_one(
                    {
                        "id": "r_pref",
                        "idx": None,
                        "generation": None,
                        "N": 256,
                        "token_sha256": "s1",
                        "endpoint": ep,
                    },
                    fake_ctx,
                    {},
                )
            self.assertNotIn("r_pref", c._p21_packets)

            # 4) _p21_unavailable bounded capacity & terminal cleanup (no aux deque leak)
            with c._p21_lock:
                for i in range(10):
                    c._p21_mark_unavailable_locked(f"u-{i}")
            self.assertEqual(len(c._p21_unavailable), 4)
            self.assertEqual(
                list(c._p21_unavailable.keys()), ["u-6", "u-7", "u-8", "u-9"]
            )
            self.assertFalse(hasattr(c, "_p21_unavailable_order"))
            with c._p21_lock:
                self.assertTrue(c._p21_cleanup_terminal_locked("u-6"))
                self.assertFalse(c._p21_cleanup_terminal_locked("u-6"))
            c.remove_request("u-7")
            self.assertEqual(list(c._p21_unavailable.keys()), ["u-8", "u-9"])
            with c._p21_lock:
                for i in range(10, 14):
                    c._p21_mark_unavailable_locked(f"u-{i}")
            self.assertEqual(
                list(c._p21_unavailable.keys()), ["u-10", "u-11", "u-12", "u-13"]
            )

            # 5) _p21_save_observability performs save() strictly outside _p21_obs_lock
            save_saw_obs_locked = []
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.pd import (
                consumer as consumer_mod,
            )

            orig_save = consumer_mod.save

            def _checked_save(path, val):
                save_saw_obs_locked.append(c._p21_obs_lock.locked())
                return orig_save(path, val)

            with patch.object(consumer_mod, "save", side_effect=_checked_save):
                c._p21_save_observability()
            self.assertEqual(save_saw_obs_locked, [False, False, False])

            # 6) Idle old endpoint worker reclamation
            c._p21_endpoint_idle_s = 0.05
            stop_ev = threading.Event()
            wake_ev = threading.Event()
            t = threading.Thread(target=lambda: stop_ev.wait(2.0), daemon=True)
            t.start()
            c._p21_endpoint_workers[("old_p", "127.0.0.1:6600")] = {
                "wake": wake_ev,
                "stop": stop_ev,
                "alive": True,
                "last_active_ts": time.monotonic() - 1.0,
                "thread": t,
            }
            reaped = c._p21_reap_idle_endpoint_workers()
            self.assertEqual(reaped, 1)
            self.assertEqual(len(c._p21_endpoint_workers), 0)
            self.assertEqual(c._p21_counters.get("endpoint_workers_reaped"), 1)
            self.assertFalse(t.is_alive())

            # 7) Concurrent multi-thread save() to the same path must never collide on .tmp
            import json

            target = Path(td) / "counters_0.json"
            errors = []

            def _writer(tid):
                try:
                    for i in range(100):
                        orig_save(target, {"tid": tid, "i": i})
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_writer, args=(k,)) for k in range(16)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            self.assertEqual(errors, [])
            self.assertTrue(target.is_file())
            parsed = json.loads(target.read_text())
            self.assertIn("tid", parsed)


if __name__ == "__main__":
    unittest.main()
