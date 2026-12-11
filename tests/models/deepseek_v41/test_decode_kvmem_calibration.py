# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DeepSeek V4.1 ivcore11 Decode per-card KV & CUDAGraph calibration."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tests.models.deepseek_v41.test_decode_moe_501_isolation import _make_stub_config


class TestDecodeKvmemCalibration(unittest.TestCase):
    def test_exact_full_cudagraph_sampling_restores_and_stops_extrapolation(self):
        import vllm.v1.worker.gpu.cudagraph_utils as cgu

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration import (
            _exact_full_cudagraph_sampling,
        )

        orig_samples = cgu._FULL_GRAPH_PROFILING_SAMPLES
        orig_fn = cgu._extrapolate_full_graph_memory

        mib = 1024 * 1024
        tp2_samples = [48 * mib, 64 * mib, 0, 0]
        tp1_samples = [48 * mib, 0, 64 * mib, 0]
        self.assertEqual(orig_fn(tp2_samples, 4), (48 + 3 * 64) * mib)
        self.assertEqual(orig_fn(tp1_samples[:2], 4), (48 + 3 * 1) * mib)

        with _exact_full_cudagraph_sampling(True):
            self.assertGreaterEqual(cgu._FULL_GRAPH_PROFILING_SAMPLES, 32)
            self.assertEqual(
                cgu._extrapolate_full_graph_memory(tp2_samples, 4), 112 * mib
            )
            self.assertEqual(
                cgu._extrapolate_full_graph_memory(tp1_samples, 4), 112 * mib
            )
            self.assertEqual(
                cgu._extrapolate_full_graph_memory([48 * mib, 64 * mib], 40),
                orig_fn([48 * mib, 64 * mib], 40),
            )

        self.assertEqual(cgu._FULL_GRAPH_PROFILING_SAMPLES, orig_samples)
        self.assertIs(cgu._extrapolate_full_graph_memory, orig_fn)

    def test_should_calibrate_scope_and_fallback_switch(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration import (
            should_calibrate_decode_kvmem,
        )

        worker = SimpleNamespace()
        worker.vllm_config = _make_stub_config(kv_role="kv_consumer", tp=1, dp=16)
        worker.vllm_config.cache_config.kv_cache_memory_bytes = None
        worker.cache_config = worker.vllm_config.cache_config

        with (
            patch("vllm_iluvatar.ilu_util.arch.is_ivcore11", return_value=True),
            patch.dict(
                os.environ,
                {"VLLM_ILU_DSV41_PERF": "1"},
                clear=False,
            ),
        ):
            os.environ.pop("VLLM_ILU_DSV41_DECODE_KVMEM_CAL", None)
            self.assertTrue(should_calibrate_decode_kvmem(worker))

            # TP2xDP8 target consumer is also enabled
            worker.vllm_config = _make_stub_config(kv_role="kv_consumer", tp=2, dp=8)
            worker.vllm_config.cache_config.kv_cache_memory_bytes = None
            worker.cache_config = worker.vllm_config.cache_config
            self.assertTrue(should_calibrate_decode_kvmem(worker))

            # Explicit =0 fallback disables calibration
            with patch.dict(
                os.environ, {"VLLM_ILU_DSV41_DECODE_KVMEM_CAL": "0"}, clear=False
            ):
                self.assertFalse(should_calibrate_decode_kvmem(worker))

            # Prefill producer is untouched
            worker.vllm_config = _make_stub_config(
                kv_role="kv_producer", tp=1, pp=8, dp=1
            )
            worker.vllm_config.cache_config.kv_cache_memory_bytes = None
            worker.cache_config = worker.vllm_config.cache_config
            self.assertFalse(should_calibrate_decode_kvmem(worker))

            # Manual kv_cache_memory_bytes is untouched
            worker.vllm_config = _make_stub_config(kv_role="kv_consumer", tp=1, dp=16)
            worker.vllm_config.cache_config.kv_cache_memory_bytes = 1500 * 1024 * 1024
            worker.cache_config = worker.vllm_config.cache_config
            self.assertFalse(should_calibrate_decode_kvmem(worker))

    def test_apply_calibration_no_double_count_of_cudagraph_estimate(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration import (
            apply_decode_kvmem_calibration,
        )

        mib = 1024 * 1024
        worker = SimpleNamespace(
            cudagraph_memory_estimate=112 * mib,
            peak_activation_memory=(380 + 112) * mib,
            model_runner=SimpleNamespace(_ilu_uncaptured_cg_init_bytes=70 * mib),
        )

        fake_ep = SimpleNamespace(rank_in_group=5, world_size=16, cpu_group="ep_cpu")

        def _fake_all_gather(out_list, local_val, group=None):
            self.assertEqual(local_val, 380 * mib)
            for i in range(16):
                out_list[i] = (740 if i == 0 else 380) * mib

        with (
            patch("vllm.distributed.get_ep_group", return_value=fake_ep),
            patch(
                "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration.dist.all_gather_object",
                side_effect=_fake_all_gather,
            ),
            patch("vllm.envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", True),
        ):
            cal = apply_decode_kvmem_calibration(worker, 2000 * mib)

        # Expected deduction = (740 - 380) + 70 = 430 MiB (112 MiB cg_est NOT deducted again!)
        self.assertEqual(cal, (2000 - 430) * mib)
        self.assertEqual(
            worker._ilu_kvmem_calibration_info["ep_peak_deficit_bytes"], 360 * mib
        )
        self.assertEqual(
            worker._ilu_kvmem_calibration_info["uncaptured_cg_init_bytes"], 70 * mib
        )

    def test_profile_run_scope_forces_zero_then_random_under_randomize_env(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration import (
            decode_profile_run_scope,
        )

        worker = SimpleNamespace(device=SimpleNamespace(type="cpu"))

        calls: list[tuple[str, bool]] = []

        def _orig_profile_run(randomize_inputs: bool = False):
            calls.append(("profile_run", bool(randomize_inputs)))
            return "ok"

        def _fake_dummy_run(
            num_tokens, *, skip_attn=False, is_profile=False, randomize_inputs=False
        ):
            self.assertEqual(num_tokens, 6400)
            self.assertTrue(skip_attn)
            self.assertTrue(is_profile)
            calls.append(("dummy_run", bool(randomize_inputs)))
            return None, None

        class _Runner:
            max_num_tokens = 6400
            execute_model_state = "dirty"
            profile_run = staticmethod(_orig_profile_run)
            _dummy_run = staticmethod(_fake_dummy_run)

        runner = _Runner()
        worker.model_runner = runner

        for invoke in (
            lambda r: r.profile_run(randomize_inputs=False),
            lambda r: r.profile_run(randomize_inputs=True),
            lambda r: r.profile_run(True),
            lambda r: r.profile_run(),
        ):
            calls.clear()
            with decode_profile_run_scope(worker, True):
                res = invoke(runner)
            self.assertEqual(res, "ok")
            self.assertEqual(
                calls,
                [("profile_run", False), ("dummy_run", True)],
            )
            self.assertNotIn("profile_run", vars(runner))

    def test_align_decode_profiling_kv_config_expands_past_affine_threshold(self):
        from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
            I8G64,
        )
        from vllm.v1.core.kv_cache_utils import (
            get_kv_cache_config_from_groups,
            get_kv_cache_groups,
        )

        from tests.models.deepseek_v41.test_compressed_kv_profiling import (
            ProfilingRunner,
        )
        from vllm_iluvatar.models.deepseek_v41.compressed_kv import plan_scale_layout
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration import (
            _align_decode_profiling_kv_config,
        )

        for max_reqs, max_cg in ((4, 24), (8, 48)):
            runner = ProfilingRunner(I8G64)
            runner.max_num_reqs = max_reqs
            runner.decode_query_len = 6
            runner.compilation_config.max_cudagraph_capture_size = max_cg
            runner.compilation_config.cudagraph_capture_sizes = [6, 12, max_cg]
            runner.vllm_config.model_config.hf_text_config = SimpleNamespace(
                index_topk=512
            )

            runner.cache_config.num_gpu_blocks_override = max_reqs
            cfg = get_kv_cache_config_from_groups(
                runner.vllm_config,
                get_kv_cache_groups(runner.vllm_config, runner.specs),
                0,
            )
            runner.cache_config.num_gpu_blocks_override = None
            self.assertEqual(cfg.num_blocks, max_reqs)

            _align_decode_profiling_kv_config(
                runner, cfg, I8G64, free_entry=2 * 1024**3
            )
            layout = plan_scale_layout(cfg, I8G64)
            for p in layout.placements.values():
                compressed_capacity = cfg.num_blocks * p.blocks_per_page * p.rows
                self.assertGreater(compressed_capacity, max_cg * 512)
            self.assertIsNone(runner.cache_config.num_gpu_blocks_override)

    def test_measured_capture_model_unmasks_driver_cached_pool_delta_via_nested_scope(
        self,
    ):
        import torch

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.kvmem_calibration import (
            decode_cudagraph_calibration_scope,
        )
        from vllm_iluvatar.v1.worker.gpu.compressed_kv_profiling import (
            compressed_kv_profiling,
        )

        mib = 1024 * 1024
        tot = 32768 * mib

        mem_seq = [
            (2962 * mib, tot),  # free_entry
            (2962 * mib, tot),  # f_s
            (2914 * mib, tot),  # f_e (-48 MiB visible free drop)
            (2962 * mib, tot),  # free_exit
        ]
        res_seq = [
            28360 * mib,  # r_s
            28554 * mib,  # r_e (+194 MiB peak reserved)
            28500 * mib,  # r_ret (+140 MiB retained in live graph pool)
        ]
        alloc_seq = [28224 * mib, 28262 * mib]

        class _StubRunner:
            device = torch.device("cuda", 0)
            compilation_config = SimpleNamespace(static_forward_context={})

            @staticmethod
            def initialize_kv_cache(
                config, is_profiling=False, kv_cache_allocation_context=None
            ):
                return None

            @staticmethod
            def capture_model(*args, **kwargs):
                return 48 * mib

            def profile_cudagraph_memory(self):
                return self.capture_model(profile_only=True)

        runner = _StubRunner()
        with (
            patch("torch.cuda.device", return_value=MagicMock()),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.mem_get_info", side_effect=mem_seq),
            patch("torch.cuda.memory_reserved", side_effect=res_seq),
            patch("torch.cuda.memory_allocated", side_effect=alloc_seq),
            compressed_kv_profiling(
                runner,
                None,
                workspace_bytes=0,
                prefill_producer=False,
            ),
            decode_cudagraph_calibration_scope(
                runner,
                None,
                prefill_producer=False,
                enabled=True,
            ),
        ):
            est = runner.profile_cudagraph_memory()

        self.assertEqual(est, 140 * mib)
        self.assertEqual(runner._ilu_uncaptured_cg_init_bytes, 0)
        self.assertEqual(runner._ilu_cg_profile_detail["raw_free_drop_bytes"], 48 * mib)
        self.assertEqual(
            runner._ilu_cg_profile_detail["torch_retained_reserved_delta_bytes"],
            140 * mib,
        )
        self.assertEqual(
            runner._ilu_cg_profile_detail["non_torch_delta_bytes"], -146 * mib
        )

    def test_model_state_protocol_hook_only_on_ivcore11_perf(self):
        from vllm_iluvatar.models.deepseek_v41.model_state import (
            IluDeepseekV41ModelState as StockModelState,
        )
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model_state import (
            IluDeepseekV41ModelState as Ivcore11ModelState,
        )

        self.assertIsNone(getattr(StockModelState, "calibrate_available_memory", None))
        self.assertTrue(
            callable(getattr(Ivcore11ModelState, "calibrate_available_memory", None))
        )


if __name__ == "__main__":
    unittest.main()
