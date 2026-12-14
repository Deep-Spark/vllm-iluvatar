"""Subprocess isolation, compile-cache, and dispatch tests for VLLM_ILU_DSV41_DECODE_MHC_OPT."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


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
        ),
        model_config=SimpleNamespace(hf_config=hf_cfg),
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
        "VLLM_ILU_DSV41_DECODE_MHC_ATTEST_DIR",
        "VLLM_ILU_V41_IXMM_LL_DECODE",
    ):
        env.pop(k, None)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v

    code = r"""
import hashlib, json, sys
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

    from tests.models.deepseek_v41.test_decode_mhc_501_isolation import _make_stub_config
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.config import (
        register_compile_factor,
        should_bind_decode_mhc_501,
        should_bind_decode_mhc_501_model,
    )

    if mode == "target_d":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True)
        prefix = "language_model.model.layers.0"
    elif mode == "target_d_layer39":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True)
        prefix = "language_model.model.layers.39"
    elif mode == "target_d_layer40_oob":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True)
        prefix = "model.layers.40"
    elif mode == "prefill_p":
        cfg = _make_stub_config(kv_role="kv_producer", tp=1, pp=8, dp=1, ep=True)
        prefix = "language_model.model.layers.0"
    elif mode == "dspark_draft":
        cfg = _make_stub_config(
            kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True,
            n_routed_experts=128, num_experts_per_tok=3,
        )
        prefix = "model.layers.40"
    elif mode == "decode_tp2":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=2, pp=1, dp=8, ep=True)
        prefix = "language_model.model.layers.0"
    elif mode == "decode_tp4":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=4, pp=1, dp=4, ep=True)
        prefix = "language_model.model.layers.0"
    elif mode == "non_ivcore11_arch":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True)
        prefix = "language_model.model.layers.0"
    elif mode == "hc_mult_2":
        cfg = _make_stub_config(kv_role="kv_consumer", tp=1, pp=1, dp=16, ep=True, hc_mult=2)
        prefix = "language_model.model.layers.0"
    else:
        raise ValueError(mode)

    register_compile_factor(cfg)
    layer_sel = should_bind_decode_mhc_501(cfg, prefix, cfg.model_config.hf_config)
    model_sel = should_bind_decode_mhc_501_model(cfg, cfg.model_config.hf_config, prefix="language_model.model")

    factors = envs.compile_factors()
    out = {
        "layer_selected": layer_sel,
        "model_selected": model_sel,
        "factors_count": len(factors),
        "factors_sha256": digest(factors),
        "decode_mhc_501_imported": (
            "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.decode_mhc_501" in sys.modules
        ),
        "dsv41_kernels_imported": any(
            m == "dsv41_kernels" or m.startswith("dsv41_kernels.") for m in sys.modules
        ),
        "libdsv41_mapped": "libdsv41_ivcore11.so" in Path("/proc/self/maps").read_text(),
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


class TestDecodeMhc501Isolation(unittest.TestCase):
    def test_default_on_matches_explicit_one_and_zero_disables_only_mhc(self):
        unset = _probe_in_subprocess({"VLLM_ILU_DSV41_PERF": "1"}, "target_d")
        explicit_one = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MHC_OPT": "1"},
            "target_d",
        )
        zero = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MHC_OPT": "0"},
            "target_d",
        )
        self.assertEqual(unset, explicit_one)
        self.assertTrue(unset["layer_selected"])
        self.assertTrue(unset["model_selected"])
        self.assertFalse(zero["layer_selected"])
        self.assertFalse(zero["model_selected"])
        self.assertNotEqual(unset["factors_sha256"], zero["factors_sha256"])
        self.assertFalse(zero["decode_mhc_501_imported"])
        self.assertFalse(zero["dsv41_kernels_imported"])
        self.assertFalse(zero["libdsv41_mapped"])

    def test_target_decode_enables_and_separates_compile_factor(self):
        base = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MHC_OPT": "0"},
            "target_d",
        )
        cand0 = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1"},
            "target_d",
        )
        cand39 = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1"},
            "target_d_layer39",
        )
        cand40 = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1"},
            "target_d_layer40_oob",
        )
        cand_tp2 = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1"},
            "decode_tp2",
        )
        self.assertTrue(cand0["layer_selected"])
        self.assertTrue(cand0["model_selected"])
        self.assertTrue(cand_tp2["layer_selected"])
        self.assertTrue(cand_tp2["model_selected"])
        self.assertEqual(cand0["factors_count"], base["factors_count"])
        self.assertEqual(cand_tp2["factors_count"], base["factors_count"])
        self.assertNotEqual(cand0["factors_sha256"], base["factors_sha256"])
        self.assertEqual(cand_tp2["factors_sha256"], cand0["factors_sha256"])
        self.assertTrue(cand39["layer_selected"])
        self.assertFalse(cand40["layer_selected"])
        self.assertFalse(cand0["decode_mhc_501_imported"])
        self.assertFalse(cand0["dsv41_kernels_imported"])

    def test_non_target_scopes_never_enable_or_import(self):
        p_zero = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MHC_OPT": "0"},
            "prefill_p",
        )
        non_iv11_zero = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MHC_OPT": "0"},
            "non_ivcore11_arch",
        )
        for non_target in (
            "prefill_p",
            "dspark_draft",
            "decode_tp4",
            "non_ivcore11_arch",
        ):
            with self.subTest(mode=non_target):
                res = _probe_in_subprocess(
                    {"VLLM_ILU_DSV41_PERF": "1"},
                    non_target,
                )
                self.assertFalse(res["layer_selected"])
                self.assertFalse(res["model_selected"])
                self.assertEqual(res["factors_count"], p_zero["factors_count"])
                expected_sha = (
                    non_iv11_zero["factors_sha256"]
                    if non_target == "non_ivcore11_arch"
                    else p_zero["factors_sha256"]
                )
                self.assertEqual(res["factors_sha256"], expected_sha)
                self.assertFalse(res["decode_mhc_501_imported"])
                self.assertFalse(res["dsv41_kernels_imported"])
                self.assertFalse(res["libdsv41_mapped"])

        hc2_zero = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1", "VLLM_ILU_DSV41_DECODE_MHC_OPT": "0"},
            "hc_mult_2",
        )
        hc2_unset = _probe_in_subprocess(
            {"VLLM_ILU_DSV41_PERF": "1"},
            "hc_mult_2",
        )
        self.assertFalse(hc2_unset["layer_selected"])
        self.assertFalse(hc2_unset["model_selected"])
        self.assertEqual(hc2_unset["factors_sha256"], hc2_zero["factors_sha256"])

    def test_cuda_dispatch_parity_fallback_and_attest(self):
        import torch

        from vllm_iluvatar.ilu_util.arch import is_ivcore11

        if not torch.cuda.is_available() or not is_ivcore11():
            self.skipTest(
                "ivcore11 CUDA device required for dsv41_kernels.ivcore11.mhc parity check"
            )
        try:
            from dsv41_kernels.ivcore11 import mhc as _  # noqa: F401
        except (ImportError, OSError) as exc:
            self.skipTest(
                f"dsv41_kernels.ivcore11.mhc required for parity check: {exc}"
            )
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import mhc as baseline_mhc
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.decode_mhc_501 import (
            DecodeMhc501Ops,
            _MhcAttestRecorder,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_stub_config()
            recorder = _MhcAttestRecorder(Path(tmp), cfg)
            recorder.register_scope("language_model.model.layers.0", 0)
            ops = DecodeMhc501Ops(attest=recorder)

            for T in (1, 6, 18, 129):
                H = 5120
                x = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.25
                res = torch.randn((T, 4, H), device="cuda", dtype=torch.bfloat16) * 0.25
                post = torch.rand((T, 4), device="cuda", dtype=torch.float32)
                comb = (
                    torch.eye(4, device="cuda").unsqueeze(0).expand(T, 4, 4) * 0.7
                    + 0.075
                ).contiguous()
                pre_mix = torch.full((T, 4), 0.25, device="cuda", dtype=torch.float32)
                fn_io = (
                    torch.randn((24, 4 * H), device="cuda", dtype=torch.bfloat16) * 0.01
                )
                scale = torch.tensor(
                    [0.8, 0.5, 0.7], device="cuda", dtype=torch.float32
                )
                base = torch.randn((24,), device="cuda", dtype=torch.float32) * 0.1
                nw = torch.ones((H,), device="cuda", dtype=torch.bfloat16)

                out_c, sq_c = ops.hc_post_sqrsum(x, res, post, comb)
                out_b, sq_b = baseline_mhc.hc_post_sqrsum(x, res, post, comb)
                self.assertLess(
                    (out_c.float() - out_b.float()).abs().max().item(), 0.02
                )

                p_c, c_c, h_c, pr_c = ops.hc_pre_mixes(
                    out_c,
                    fn_io,
                    scale,
                    base,
                    pre_mix,
                    1e-20,
                    4,
                    20,
                    1e-6,
                    hc_fn_io=fn_io,
                    sqrsum=sq_c,
                    layer_norm_weight=nw,
                    layer_norm_eps=1e-20,
                )
                p_b, c_b, h_b, pr_b = baseline_mhc.hc_pre_mixes(
                    out_b,
                    fn_io,
                    scale,
                    base,
                    pre_mix,
                    1e-20,
                    4,
                    20,
                    1e-6,
                    hc_fn_io=fn_io,
                    sqrsum=sq_b,
                    layer_norm_weight=nw,
                    layer_norm_eps=1e-20,
                )
                self.assertEqual(p_c.shape, (T, 4))
                self.assertLess((h_c.float() - h_b.float()).abs().max().item(), 0.05)
                self.assertLess((p_c.float() - p_b.float()).abs().max().item(), 0.01)
                self.assertLess((c_c.float() - c_b.float()).abs().max().item(), 0.01)
                self.assertLess((pr_c.float() - pr_b.float()).abs().max().item(), 0.01)

                col_c = ops.hc_pre(out_c, pr_c)
                col_b = baseline_mhc.hc_pre(out_b, pr_b)
                self.assertLess(
                    (col_c.float() - col_b.float()).abs().max().item(), 0.02
                )

            # Non-target hidden size falls back to baseline_mhc without error
            x_small = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
            r_small = torch.randn((4, 4, 256), device="cuda", dtype=torch.bfloat16)
            p_small = torch.rand((4, 4), device="cuda", dtype=torch.float32)
            c_small = (
                torch.eye(4, device="cuda").unsqueeze(0).expand(4, 4, 4).contiguous()
            )
            out_fb = ops.hc_post(x_small, r_small, p_small, c_small)
            self.assertEqual(out_fb.shape, r_small.shape)

            recorder.flush()
            files = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(files), 1)
            data = json.loads(files[0].read_text())
            self.assertEqual(data["bound_layers"], [0])
            self.assertGreater(data["counts"]["hc_post_partials"], 0)
            self.assertGreater(data["counts"]["hc_post_with_sqrsum"], 0)
            self.assertGreater(data["counts"]["hc_pre_mixes_sqrsum"], 0)
            self.assertGreater(data["counts"]["fallback"], 0)
            self.assertIsNotNone(data["libdsv41_ivcore11_sha256"])


if __name__ == "__main__":
    unittest.main()
