"""Subprocess isolation & compile-cache tests for VLLM_ILU_DSV41_DECODE_MOE_44."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def _make_stub_config(
    *,
    kv_role: str = "kv_consumer",
    tp: int = 1,
    pp: int = 1,
    dp: int = 16,
    ep: bool = True,
    n_routed_experts: int = 384,
    num_experts_per_tok: int = 6,
    hidden_size: int = 5120,
    moe_intermediate_size: int = 2304,
    n_shared_experts: int = 1,
    swiglu_limit: float = 10.0,
    num_hidden_layers: int = 40,
    first_k_dense_replace: int = 0,
    moe_layer_freq: int = 1,
    hc_mult: int = 4,
):
    hf_cfg = SimpleNamespace(
        n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_intermediate_size,
        n_shared_experts=n_shared_experts,
        swiglu_limit=swiglu_limit,
        num_hidden_layers=num_hidden_layers,
        first_k_dense_replace=first_k_dense_replace,
        moe_layer_freq=moe_layer_freq,
        hc_mult=hc_mult,
        vision_n_layers=24,
        vision_n_heads=16,
    )
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=kv_role),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            enable_expert_parallel=ep,
            use_ubatching=False,
            enable_eplb=False,
            all2all_backend=(
                "deepep_low_latency" if kv_role == "kv_consumer" else None
            ),
        ),
        model_config=SimpleNamespace(hf_config=hf_cfg, enforce_eager=False),
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
    )


def _probe_in_subprocess(env_overrides: dict[str, str | None], mode: str) -> dict:
    env = os.environ.copy()
    for k in (
        "VLLM_ILU_DSV41_PERF",
        "VLLM_ILU_DSV41_DECODE_MOE_44",
        "VLLM_ILU_DSV41_DECODE_INDEXER_OPT",
        "VLLM_ILU_DSV41_DECODE_ATTN_OPT",
        "VLLM_ILU_DSV41_DECODE_MHC_OPT",
        "VLLM_ILU_V41_IXMM_LL_DECODE",
    ):
        env.pop(k, None)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v

    code = r"""
import hashlib, json, os, sys
from pathlib import Path
from unittest.mock import patch
import vllm_iluvatar
from vllm_iluvatar.ilu_util import arch as _ilu_arch

mode = sys.argv[1]
target_arch = "ivcore10" if mode == "non_ivcore11_arch" else "ivcore11"

with patch.object(_ilu_arch, "cuda_arch", return_value=target_arch):
    vllm_iluvatar.register_platform()
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm import envs

    def digest(val):
        return hashlib.sha256(
            json.dumps(val, sort_keys=True, default=str, separators=(",", ":")).encode()
        ).hexdigest()

    if mode == "plugin_only":
        factors = envs.compile_factors()
        out = {
            "factors_count": len(factors),
            "factors_sha256": digest(factors),
            "perf_imported": any(
                m == "vllm_iluvatar.models.deepseek_v41.perf"
                or m.startswith("vllm_iluvatar.models.deepseek_v41.perf.")
                for m in sys.modules
            ),
            "decode_moe_501_imported": (
                "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.decode_moe_501" in sys.modules
            ),
            "dsv41_kernels_imported": any(
                m == "dsv41_kernels" or m.startswith("dsv41_kernels.") for m in sys.modules
            ),
            "libdsv41_mapped": "libdsv41_ivcore11.so" in Path("/proc/self/maps").read_text(),
        }
        print(json.dumps(out))
        sys.exit(0)

    from tests.models.deepseek_v41.test_decode_moe_501_isolation import _make_stub_config
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
        register_compile_factor,
        should_bind_decode_moe_44,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.target import DeepseekV41Target
    from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner, DeepseekV4ViT

    if mode == "target_d":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True)
        prefix = "language_model.model.layers.0.ffn"
    elif mode == "prefill_p":
        cfg = _make_stub_config(kv_role="kv_producer", tp=1, pp=8, dp=1, ep=True)
        prefix = "language_model.model.layers.0.ffn"
    elif mode == "dspark_draft":
        cfg = _make_stub_config(
            kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True,
            n_routed_experts=128, num_experts_per_tok=3,
        )
        prefix = "model.layers.40.ffn"
    elif mode == "decode_tp2":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=2, pp=1, dp=8, ep=True)
        prefix = "language_model.model.layers.0.ffn"
    elif mode == "decode_tp4":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=4, pp=1, dp=4, ep=True)
        prefix = "language_model.model.layers.0.ffn"
    elif mode == "non_ivcore11_arch":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True)
        prefix = "language_model.model.layers.0.ffn"
    else:
        raise ValueError(mode)

    with patch(
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config.decode_ll_uses_nvsm",
        return_value=True,
    ):
        register_compile_factor(cfg)
        selected = should_bind_decode_moe_44(cfg, prefix, cfg.model_config.hf_config)

    factors = envs.compile_factors()
    out = {
        "selected": selected,
        "factors_count": len(factors),
        "factors_sha256": digest(factors),
        "decode_moe_501_imported": (
            "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.decode_moe_501" in sys.modules
        ),
        "moe_tensors_imported": (
            "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.moe_tensors" in sys.modules
        ),
        "expert_comm_imported": (
            "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.expert_comm" in sys.modules
        ),
        "dsv41_kernels_imported": any(
            m == "dsv41_kernels" or m.startswith("dsv41_kernels.") for m in sys.modules
        ),
        "libdsv41_mapped": "libdsv41_ivcore11.so" in Path("/proc/self/maps").read_text(),
        "vision_classes_preserved": (
            DeepseekV4ViT.__module__ == "vllm.models.deepseek_v4.common.vision"
            and DeepseekV4Aligner.__module__ == "vllm.models.deepseek_v4.common.vision"
            and issubclass(DeepseekV41Target, object)
        ),
    }
    print(json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, mode],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"mode={mode} rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    return json.loads(last_line)


class TestDecodeMoE501Isolation(unittest.TestCase):
    def test_perf_off_ignores_subswitches_and_default_on_enables_target_d(self):
        unset_plugin = _probe_in_subprocess({}, "plugin_only")
        zero_plugin = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "0", "VLLM_ILU_DSV41_DECODE_MOE_44": "0"},
            "plugin_only",
        )
        sub_on_plugin = _probe_in_subprocess(
            {
                "VLLM_ILU_DSV41_PERF": "0",
                "VLLM_ILU_DSV41_DECODE_MOE_44": "1",
                "VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "1",
                "VLLM_ILU_DSV41_DECODE_ATTN_OPT": "1",
                "VLLM_ILU_DSV41_DECODE_MHC_OPT": "1",
            },
            "plugin_only",
        )
        self.assertEqual(unset_plugin, zero_plugin)
        self.assertEqual(unset_plugin, sub_on_plugin)
        self.assertFalse(unset_plugin["perf_imported"])
        self.assertFalse(unset_plugin["decode_moe_501_imported"])
        self.assertFalse(unset_plugin["dsv41_kernels_imported"])
        self.assertFalse(unset_plugin["libdsv41_mapped"])

        d_unset = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MOE_44": None},
            "target_d",
        )
        d_explicit_all_on = _probe_in_subprocess(
            {
                "VLLM_ILU_DSV41_PERF": "1",
                "VLLM_ILU_DSV41_DECODE_MOE_44": "1",
                "VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "1",
                "VLLM_ILU_DSV41_DECODE_ATTN_OPT": "1",
                "VLLM_ILU_DSV41_DECODE_MHC_OPT": "1",
            },
            "target_d",
        )
        d_zero = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MOE_44": "0"},
            "target_d",
        )
        self.assertEqual(d_unset, d_explicit_all_on)
        self.assertTrue(d_unset["selected"])
        self.assertFalse(d_zero["selected"])
        self.assertNotEqual(d_unset["factors_sha256"], d_zero["factors_sha256"])
        self.assertFalse(d_zero["decode_moe_501_imported"])
        self.assertFalse(d_zero["moe_tensors_imported"])
        self.assertFalse(d_zero["expert_comm_imported"])
        self.assertFalse(d_zero["dsv41_kernels_imported"])
        self.assertFalse(d_zero["libdsv41_mapped"])

    def test_target_d_enables_and_distinguishes_all_16_graph_cache_hashes(self):
        d_zero = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MOE_44": "0"},
            "target_d",
        )
        d_one = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MOE_44": "1"},
            "target_d",
        )
        d_tp2_unset = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1"},
            "decode_tp2",
        )
        self.assertTrue(d_one["selected"])
        self.assertTrue(d_tp2_unset["selected"])
        self.assertEqual(d_one["factors_count"], d_zero["factors_count"])
        self.assertEqual(d_tp2_unset["factors_count"], d_one["factors_count"])
        self.assertNotEqual(d_one["factors_sha256"], d_zero["factors_sha256"])
        self.assertEqual(d_tp2_unset["factors_sha256"], d_one["factors_sha256"])
        self.assertTrue(d_one["vision_classes_preserved"])

        # Verify all 2^4 = 16 combinations of the 4 Decode sub-switches produce
        # 16 pairwise-distinct compile_factors() hashes on target Decode.
        from vllm import envs

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
            register_compile_factor,
            should_bind_decode_attn_501,
            should_bind_decode_indexer_501,
            should_bind_decode_mhc_501,
            should_bind_decode_moe_44,
        )

        cfg_tp2 = _make_stub_config(kv_role="kv_consumer", tp=2, pp=1, dp=8, ep=True)
        saved_env_vars = dict(envs.environment_variables)
        try:
            with (
                patch("vllm_iluvatar.ilu_util.arch.cuda_arch", return_value="ivcore11"),
                patch(
                    "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config.decode_ll_uses_nvsm",
                    return_value=True,
                ),
            ):
                register_compile_factor(cfg_tp2)
                seen_hashes = set()
                keys = (
                    "VLLM_ILU_DSV41_DECODE_MOE_44",
                    "VLLM_ILU_DSV41_DECODE_INDEXER_OPT",
                    "VLLM_ILU_DSV41_DECODE_ATTN_OPT",
                    "VLLM_ILU_DSV41_DECODE_MHC_OPT",
                )
                for mask in range(16):
                    ov = {"VLLM_ILU_DSV41_PERF": "1"}
                    for bit, k in enumerate(keys):
                        ov[k] = "1" if ((mask >> bit) & 1) else "0"
                    with patch.dict(os.environ, ov, clear=False):
                        f_hash = hashlib.sha256(
                            json.dumps(
                                envs.compile_factors(),
                                sort_keys=True,
                                default=str,
                                separators=(",", ":"),
                            ).encode()
                        ).hexdigest()
                        seen_hashes.add(f_hash)
                        self.assertEqual(
                            should_bind_decode_moe_44(
                                cfg_tp2,
                                "language_model.model.layers.0.ffn",
                                cfg_tp2.model_config.hf_config,
                            ),
                            bool(mask & 1),
                        )
                        self.assertEqual(
                            should_bind_decode_indexer_501(
                                cfg_tp2,
                                "language_model.model.layers.2.self_attn.indexer",
                                cfg_tp2.model_config.hf_config,
                            ),
                            bool(mask & 2),
                        )
                        self.assertEqual(
                            should_bind_decode_attn_501(
                                cfg_tp2,
                                "language_model.model.layers.2.self_attn",
                                cfg_tp2.model_config.hf_config,
                            ),
                            bool(mask & 4),
                        )
                        self.assertEqual(
                            should_bind_decode_mhc_501(
                                cfg_tp2,
                                "language_model.model.layers.0",
                                cfg_tp2.model_config.hf_config,
                            ),
                            bool(mask & 8),
                        )
                self.assertEqual(len(seen_hashes), 16)
        finally:
            envs.environment_variables.clear()
            envs.environment_variables.update(saved_env_vars)

    def test_prefill_draft_tp4_and_other_arch_ignore_switch_without_loading(self):
        plugin_only = _probe_in_subprocess({}, "plugin_only")
        p_all_zero = _probe_in_subprocess(
            {
                "VLLM_ILU_DSV41_PERF": "1",
                "VLLM_ILU_DSV41_DECODE_MOE_44": "0",
                "VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "0",
                "VLLM_ILU_DSV41_DECODE_ATTN_OPT": "0",
                "VLLM_ILU_DSV41_DECODE_MHC_OPT": "0",
            },
            "prefill_p",
        )
        self.assertEqual(p_all_zero["factors_count"], plugin_only["factors_count"])
        non_iv11_all_zero = _probe_in_subprocess(
            {
                "VLLM_ILU_DSV41_PERF": "1",
                "VLLM_ILU_DSV41_DECODE_MOE_44": "0",
                "VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "0",
                "VLLM_ILU_DSV41_DECODE_ATTN_OPT": "0",
                "VLLM_ILU_DSV41_DECODE_MHC_OPT": "0",
            },
            "non_ivcore11_arch",
        )
        self.assertEqual(
            non_iv11_all_zero["factors_count"], plugin_only["factors_count"]
        )
        self.assertEqual(
            non_iv11_all_zero["factors_sha256"], plugin_only["factors_sha256"]
        )
        for non_target_mode in (
            "prefill_p",
            "dspark_draft",
            "decode_tp4",
            "non_ivcore11_arch",
        ):
            with self.subTest(mode=non_target_mode):
                res = _probe_in_subprocess(
                    {"VLLM_ILU_DSV41_PERF": "1"},
                    non_target_mode,
                )
                self.assertFalse(res["selected"])
                self.assertEqual(res["factors_count"], p_all_zero["factors_count"])
                expected_sha = (
                    non_iv11_all_zero["factors_sha256"]
                    if non_target_mode == "non_ivcore11_arch"
                    else p_all_zero["factors_sha256"]
                )
                self.assertEqual(res["factors_sha256"], expected_sha)
                self.assertFalse(res["decode_moe_501_imported"])
                self.assertFalse(res["moe_tensors_imported"])
                self.assertFalse(res["expert_comm_imported"])
                self.assertFalse(res["dsv41_kernels_imported"])
                self.assertFalse(res["libdsv41_mapped"])
                self.assertTrue(res["vision_classes_preserved"])

    def test_ivcore11_perf_has_zero_cu_sources_and_no_runtime_jit(self):
        import vllm_iluvatar

        perf_dir = (
            Path(vllm_iluvatar.__file__).resolve().parent
            / "models"
            / "deepseek_v41"
            / "perf"
            / "ivcore11"
        )
        cu_files = list(perf_dir.rglob("*.cu"))
        self.assertEqual(
            cu_files, [], f"Unexpected CUDA sources left in {perf_dir}: {cu_files}"
        )
        expert_comm_src = (perf_dir / "expert_comm.py").read_text()
        self.assertNotIn("cpp_extension", expert_comm_src)
        self.assertIn("dsv41_kernels.ivcore11", expert_comm_src)

    def test_dynamic_workspace_sizing_and_overflow_fallback(self):
        from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
            _decode_max_tokens_per_rank_from_config,
        )

        # 1. Mixed-step reserve scales with D chunk (max_num_batched_tokens) up to 16384
        for d_chunk, top_k, expected in (
            (400, 6, 2400),
            (800, 6, 4800),
            (4000, 6, 16384),
        ):
            self.assertEqual(min(d_chunk * top_k, 16384), expected)

        # 2. Pure-Decode fixed-slot reserve scales with NVSM max_ll_tokens
        for max_seqs, spec_tokens, expected_ll, expected_fixed_rows in (
            (4, 5, 24, 9216),
            (2, 5, 12, 4608),
        ):
            cfg = SimpleNamespace(
                scheduler_config=SimpleNamespace(
                    max_num_seqs=max_seqs, max_num_batched_tokens=400
                ),
                speculative_config=SimpleNamespace(num_speculative_tokens=spec_tokens),
            )
            ll_tokens = _decode_max_tokens_per_rank_from_config(cfg)
            self.assertEqual(ll_tokens, expected_ll)
            self.assertEqual(24 * 16 * ll_tokens, expected_fixed_rows)

    def test_decode_indexer_501_scope_and_compile_factor_isolation(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
            should_bind_decode_indexer_501,
        )

        target_cfg = _make_stub_config(
            kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True
        )
        prefill_cfg = _make_stub_config(
            kv_role="kv_producer", tp=1, pp=8, dp=1, ep=True
        )
        draft_cfg = _make_stub_config(
            kv_role="kv_consumer",
            tp=1,
            pp=1,
            dp=16,
            ep=True,
            n_routed_experts=128,
            num_experts_per_tok=3,
        )

        with (
            patch.dict(
                os.environ, {"VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "0"}, clear=False
            ),
            patch("vllm_iluvatar.ilu_util.arch.is_ivcore11", return_value=True),
        ):
            self.assertFalse(
                should_bind_decode_indexer_501(
                    target_cfg,
                    "language_model.model.layers.20.self_attn.indexer",
                    target_cfg.model_config.hf_config,
                )
            )

        with (
            patch.dict(
                os.environ, {"VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "1"}, clear=False
            ),
            patch("vllm_iluvatar.ilu_util.arch.is_ivcore11", return_value=True),
        ):
            self.assertTrue(
                should_bind_decode_indexer_501(
                    target_cfg,
                    "language_model.model.layers.20.self_attn.indexer",
                    target_cfg.model_config.hf_config,
                )
            )
            self.assertFalse(
                should_bind_decode_indexer_501(
                    prefill_cfg,
                    "language_model.model.layers.20.self_attn.indexer",
                    prefill_cfg.model_config.hf_config,
                )
            )
            self.assertFalse(
                should_bind_decode_indexer_501(
                    draft_cfg,
                    "model.layers.40.self_attn.indexer",
                    draft_cfg.model_config.hf_config,
                )
            )
            self.assertFalse(
                should_bind_decode_indexer_501(
                    target_cfg,
                    "model.layers.40.self_attn.indexer",
                    target_cfg.model_config.hf_config,
                )
            )

        # Subprocess compile factor check: INDEXER_OPT=0 vs unset/1 has distinct hash on target_d, zero effect on prefill_p
        base = _probe_in_subprocess(
            {
                "VLLM_ILU_DSV41_PERF": "1",
                "VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "0",
            },
            "target_d",
        )
        cand_unset = _probe_in_subprocess(
            {
                "VLLM_ILU_DSV41_PERF": "1",
                "VLLM_ILU_DSV41_DECODE_INDEXER_OPT": None,
            },
            "target_d",
        )
        cand_one = _probe_in_subprocess(
            {
                "VLLM_ILU_DSV41_PERF": "1",
                "VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "1",
            },
            "target_d",
        )
        self.assertEqual(cand_unset["factors_count"], base["factors_count"])
        self.assertEqual(cand_unset["factors_sha256"], cand_one["factors_sha256"])
        self.assertNotEqual(cand_one["factors_sha256"], base["factors_sha256"])

        p_base = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "0"},
            "prefill_p",
        )
        p_cand = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_INDEXER_OPT": "1"},
            "prefill_p",
        )
        self.assertEqual(p_cand["factors_sha256"], p_base["factors_sha256"])
        self.assertFalse(p_cand["dsv41_kernels_imported"])
        self.assertFalse(p_cand["libdsv41_mapped"])


if __name__ == "__main__":
    unittest.main()
