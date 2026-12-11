# SPDX-License-Identifier: Apache-2.0
"""Regression tests for TG300 prefill_ops_300 lifecycle, isolation, slim wheel
degradation, Indexer fallback budget safety, and zero public-layer reverse deps.
"""

from __future__ import annotations

import ast
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import vllm_iluvatar.models.deepseek_v41.prefill_ops_300 as p300
from vllm_iluvatar.model_executor.layers.fused_moe.expand_hook import (
    get_moe_expand_fp8_hook,
)
from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
    _indexer_logits_and_topk,
    _indexer_mqa_topk_fp8_budget_safe,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    get_prefill_indexer_hook,
    prefill_indexer_opt_512m_active,
    split_indexer_prefill_chunks,
)
from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


class _FakeFunc:
    def __init__(self, name: str):
        self.name = name
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return 0


class _FakeCDLL:
    def __init__(self, path: str):
        self.path = path

    def __getattr__(self, name: str):
        return _FakeFunc(name)


def _make_cfg(
    *,
    model_type: str = "deepseek_v41",
    kv_connector: str | None = "MultiConnector",
    kv_role: str = "kv_producer",
    kv_extra: dict | None = None,
):
    if kv_extra is None and kv_connector == "MultiConnector":
        kv_extra = {
            "connectors": [
                {"kv_connector": "IluNixlPushConnector", "kv_role": kv_role},
                {"kv_connector": "IluMooncakeStoreConnector", "kv_role": "kv_both"},
            ]
        }
    archs = (
        ("IluDeepseekV41VLForCausalLM",)
        if model_type in ("deepseek_v41", "deepseek_v41_text")
        else ("Qwen3ForCausalLM",)
    )
    hf_cfg = SimpleNamespace(model_type=model_type)
    model_cfg = SimpleNamespace(
        hf_config=hf_cfg, hf_text_config=hf_cfg, architectures=archs
    )
    kv_cfg = (
        None
        if kv_connector is None
        else SimpleNamespace(
            kv_connector=kv_connector,
            kv_role=kv_role,
            kv_connector_extra_config=kv_extra or {},
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        )
    )
    return SimpleNamespace(model_config=model_cfg, kv_transfer_config=kv_cfg)


def _touch_libs(lib_dir: pathlib.Path, names: tuple[str, ...]) -> None:
    for name in names:
        (lib_dir / name).write_bytes(b"fake-so")


_ALL_SIX = (
    "prefill_fmha.so",
    "prefill_indexer.so",
    "prefill_moe_b1.so",
    "prefill_qwrite.so",
    "prefill_mhc.so",
    "prefill_engram.so",
)

_SLIM_THREE = (
    "prefill_fmha.so",
    "prefill_mhc.so",
    "prefill_engram.so",
)


@pytest.fixture(autouse=True)
def _reset_prefill_ops_state():
    p300.deactivate_for_worker()
    yield
    p300.deactivate_for_worker()


def test_p_to_d_switch_resets_flags_hooks_and_caches(tmp_path, monkeypatch) -> None:
    _touch_libs(tmp_path, _ALL_SIX)
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_MHC_FUSE_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_ENGRAM_OPT_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_LIB_DIR", str(tmp_path))

    cfg_p = _make_cfg(kv_role="kv_producer")
    cfg_d = _make_cfg(kv_connector="IluNixlPushConnector", kv_role="kv_consumer")

    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch.object(p300.ct, "CDLL", _FakeCDLL),
    ):
        p300.activate_for_worker(cfg_p, device=None)
        # Seed synthetic caches to verify reset clears them.
        p300._INDEXER_SCRATCH_CACHE[0] = (torch.empty(1), torch.empty(1))
        p300._KV_SCALE_DEV_CACHE[(0, 1.0)] = torch.empty(1)

        assert p300.layer1_active() is True
        assert p300.indexer_active() is True
        assert p300.mhc_active() is True
        assert p300.engram_active() is True
        assert get_moe_expand_fp8_hook() is p300.maybe_prefill_moe_expand_fp8
        assert get_prefill_indexer_hook() is p300.maybe_prefill_indexer
        assert prefill_indexer_opt_512m_active() is True

        # Switch same process to D worker -> everything must be cleared.
        p300.activate_for_worker(cfg_d, device=None)
        assert p300.layer1_active() is False
        assert p300.fmha_active() is False
        assert p300.indexer_active() is False
        assert p300.moe_b1_active() is False
        assert p300.qwrite_active() is False
        assert p300.mhc_active() is False
        assert p300.engram_active() is False
        assert get_moe_expand_fp8_hook() is None
        assert get_prefill_indexer_hook() is None
        assert prefill_indexer_opt_512m_active() is False
        assert p300._INDEXER_SCRATCH_CACHE == {}
        assert p300._KV_SCALE_DEV_CACHE == {}


def test_p_to_other_model_via_worker_shutdown_cleans_up_and_skips_import(
    tmp_path, monkeypatch
) -> None:
    _touch_libs(tmp_path, _ALL_SIX)
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_MHC_FUSE_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_ENGRAM_OPT_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_LIB_DIR", str(tmp_path))

    cfg_p = _make_cfg(kv_role="kv_producer")
    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch.object(p300.ct, "CDLL", _FakeCDLL),
    ):
        p300.activate_for_worker(cfg_p, device=None)
        p300._INDEXER_SCRATCH_CACHE[0] = (torch.empty(1), torch.empty(1))
        p300._KV_SCALE_DEV_CACHE[(0, 1.0)] = torch.empty(1)
        assert p300.layer1_active() is True

    class _DummyRunner:
        pass

    # Build a minimal stub IluWorker and run shutdown() to emulate P -> other model.
    worker = object.__new__(IluWorker)
    worker._cq_worker_state = None
    worker._cq_replay = None
    worker._projection_backend_scope = None
    worker._pp_send_schema = ("dummy",)
    worker._pp_recv_schema = ("dummy",)
    worker._pp_defer_send_wait = True
    worker.prefix_state = None
    worker.model_runner = _DummyRunner()
    worker._try_replace_model_runner_class = lambda: _DummyRunner

    with patch("vllm.v1.worker.gpu_worker.Worker.shutdown", return_value=None):
        worker.shutdown()

    assert p300.layer1_active() is False
    assert p300.mhc_active() is False
    assert p300.engram_active() is False
    assert get_moe_expand_fp8_hook() is None
    assert get_prefill_indexer_hook() is None
    assert prefill_indexer_opt_512m_active() is False
    assert p300._INDEXER_SCRATCH_CACHE == {}
    assert p300._KV_SCALE_DEV_CACHE == {}
    assert worker._pp_send_schema is None
    assert worker._pp_recv_schema is None
    assert worker._pp_defer_send_wait is False

    # Verify non-DeepSeek-V4.1 model does NOT import prefill_ops_300 in load_model.
    other_worker = object.__new__(IluWorker)
    other_worker.device = torch.device("cpu")
    other_worker.vllm_config = SimpleNamespace(
        model_config=_make_cfg(model_type="qwen3", kv_connector=None).model_config,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=False, data_parallel_size=1
        ),
        use_v2_model_runner=True,
    )
    other_worker.model_runner = SimpleNamespace(model_state=None)
    saved_mod = sys.modules.pop(
        "vllm_iluvatar.models.deepseek_v41.prefill_ops_300", None
    )
    try:
        with (
            patch("vllm.v1.worker.gpu_worker.Worker.load_model", return_value="ok"),
            patch("vllm_iluvatar.v1.worker.gpu_worker.is_ivcore30", return_value=True),
            patch("vllm.envs.VLLM_ILU_DSV41_PERF", False, create=True),
            patch("vllm.envs.VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0, create=True),
        ):
            assert other_worker._load_model_with_ilu_config() == "ok"
        assert "vllm_iluvatar.models.deepseek_v41.prefill_ops_300" not in sys.modules
    finally:
        if saved_mod is not None:
            sys.modules["vllm_iluvatar.models.deepseek_v41.prefill_ops_300"] = saved_mod


def test_slim_wheel_graceful_degradation_and_strict_mode(tmp_path, monkeypatch) -> None:
    _touch_libs(tmp_path, _SLIM_THREE)
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_MHC_FUSE_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_ENGRAM_OPT_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_LIB_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_STRICT", "0")

    cfg_p = _make_cfg(kv_role="kv_producer")
    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch.object(p300.ct, "CDLL", _FakeCDLL),
    ):
        # Slim wheel: 3 self-contained ops activate; missing 3 degrade cleanly.
        p300.activate_for_worker(cfg_p, device=None)
        assert p300.fmha_active() is True
        assert p300.mhc_active() is True
        assert p300.engram_active() is True
        assert p300.indexer_active() is False
        assert p300.moe_b1_active() is False
        assert p300.qwrite_active() is False
        assert get_moe_expand_fp8_hook() is None
        assert get_prefill_indexer_hook() is None
        assert prefill_indexer_opt_512m_active() is False

        # Strict mode: missing any requested library fails fast and leaves state clean.
        monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_STRICT", "1")
        with pytest.raises(FileNotFoundError, match="prefill_indexer.so"):
            p300.activate_for_worker(cfg_p, device=None)
        assert p300.layer1_active() is False
        assert p300.mhc_active() is False
        assert p300.engram_active() is False


@pytest.mark.parametrize("failure", ["bad_dso", "missing_symbol"])
def test_activation_with_unusable_library(tmp_path, monkeypatch, failure):
    _touch_libs(tmp_path, _ALL_SIX)
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_MHC_FUSE_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_ENGRAM_OPT_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_LIB_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_STRICT", "0")

    real_cdll = p300.ct.CDLL

    class MissingSinkhorn(_FakeCDLL):
        def __getattr__(self, name):
            if name == "prefill_mhc_sinkhorn_run":
                raise AttributeError(name)
            return super().__getattr__(name)

    def load(path):
        if pathlib.Path(path).name == "prefill_mhc.so":
            if failure == "bad_dso":
                return real_cdll(path)  # The fixture file is not a shared object.
            return MissingSinkhorn(path)
        return _FakeCDLL(path)

    monkeypatch.setattr(p300.ct, "CDLL", load)
    with patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True):
        cfg = _make_cfg()
        p300.activate_for_worker(cfg)
        assert not p300.mhc_active()
        assert p300._FN_MHC_K1 is None
        assert p300.engram_active()
        assert get_prefill_indexer_hook() is p300.maybe_prefill_indexer
        assert get_moe_expand_fp8_hook() is p300.maybe_prefill_moe_expand_fp8

        monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_STRICT", "1")
        error = OSError if failure == "bad_dso" else AttributeError
        with pytest.raises(error):
            p300.activate_for_worker(cfg)
        assert not p300.layer1_active()
        assert not p300.mhc_active()
        assert not p300.engram_active()
        assert get_prefill_indexer_hook() is None
        assert get_moe_expand_fp8_hook() is None
        assert not prefill_indexer_opt_512m_active()
        assert not p300._INDEXER_SCRATCH_CACHE


@pytest.mark.parametrize("page,metadata_rows", [(32, 256), (64, 255)])
def test_indexer_declines_unsupported_metadata(monkeypatch, page, metadata_rows):
    monkeypatch.setattr(p300, "_FN_INDEXER", lambda *args: pytest.fail("native call"))
    rows = 256
    span = torch.zeros(metadata_rows, dtype=torch.int32)
    offsets = torch.tensor([0, rows], dtype=torch.int32)
    assert not p300.maybe_prefill_indexer(
        torch.empty((rows, 32, 128), dtype=torch.float8_e4m3fn),
        offsets,
        offsets,
        torch.empty((8, page, 132), dtype=torch.uint8),
        torch.zeros((1, 8), dtype=torch.int32),
        torch.empty((rows, 32)),
        span,
        span,
        512,
        torch.empty((rows, 512), dtype=torch.int32),
        rows,
        rows,
        rows,
        span,
        None,
        True,
    )


def test_indexer_budget_fallback_clears_empty_kv_and_keeps_local_indices():
    # Three requests share an output buffer. The middle one has no compressed KV.
    lens = torch.tensor([2, 0, 2], dtype=torch.int32)
    ks = torch.tensor([0, 2, 2], dtype=torch.int32)
    cu_q = torch.arange(4, dtype=torch.int32)
    cu_kv = torch.tensor([0, 2, 2, 4], dtype=torch.int32)
    output = torch.full((3, 2), 99, dtype=torch.int32)
    q = torch.zeros((3, 1, 1))

    def score(q, cu_q, cu_kv, cache, table, weights, ks, ke, topk, out, **kwargs):
        assert ks.tolist() == [0] and ke.tolist() == [2]
        out[0] = torch.tensor([1, 0])

    _indexer_mqa_topk_fp8_budget_safe(
        score,
        q,
        cu_q,
        cu_kv,
        torch.empty(0),
        torch.zeros((3, 1)),
        torch.zeros((3, 1)),
        ks,
        ks + lens,
        2,
        output,
        max_q_len=1,
        max_kv_len=2,
        max_context_len=2,
        valid_lens=lens,
        logits=None,
        backend="ixformer_native",
        previous_extent=None,
        max_logits_bytes=8,
    )
    assert output.tolist() == [[1, 0], [-1, -1], [1, 0]]


def test_rejects_non_push_multiconnector(tmp_path, monkeypatch) -> None:
    _touch_libs(tmp_path, _ALL_SIX)
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_LIB_DIR", str(tmp_path))

    cfg_non_push = _make_cfg(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        kv_extra={
            "connectors": [
                {"kv_connector": "OptNixlConnector", "kv_role": "kv_producer"},
                {"kv_connector": "IluMooncakeStoreConnector", "kv_role": "kv_both"},
            ]
        },
    )
    with (
        patch("vllm_iluvatar.ilu_util.arch.is_ivcore30", return_value=True),
        patch.object(p300.ct, "CDLL", _FakeCDLL),
    ):
        p300.activate_for_worker(cfg_non_push, device=None)
        assert p300.layer1_active() is False
        assert get_moe_expand_fp8_hook() is None
        assert get_prefill_indexer_hook() is None


def test_indexer_fallback_enforces_max_logits_bytes_subchunking(monkeypatch) -> None:
    # 1) Verify split_indexer_prefill_chunks obeys explicit use_opt_512m flag.
    seq_lens = torch.tensor([65536], dtype=torch.int32)
    q_lens = torch.tensor([2048], dtype=torch.int32)
    budget_bytes = 64 * 1024 * 1024  # 64 MiB -> 16M FP32 elems -> max_q = 256

    chunks_default = split_indexer_prefill_chunks(
        seq_lens, q_lens, workspace_size=131072, max_logits_bytes=budget_bytes
    )
    assert len(chunks_default) == 8  # 2048 / 256

    chunks_opt = split_indexer_prefill_chunks(
        seq_lens,
        q_lens,
        workspace_size=131072,
        max_logits_bytes=budget_bytes,
        use_opt_512m=True,
    )
    assert len(chunks_opt) == 1  # unsplit single request for Opt-512MiB

    # 2) Simulate runtime fallback on that unsplit 2048 x 65536 chunk -> must sub-chunk
    #    under VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = 64 so no call exceeds 64 MiB!
    recorded_calls: list[tuple[int, int, int, int]] = []

    def fake_indexer_mqa_topk_fp8(
        q,
        cu_seqlens_q,
        cu_seqlens_kv,
        kv_cache,
        block_table,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        topk_tokens,
        topk_indices_buffer,
        *,
        max_q_len,
        max_kv_len,
        max_context_len,
        valid_lens,
        logits,
        backend,
        previous_extent,
    ):
        assert q.shape[0] * max_context_len * 4 <= budget_bytes
        recorded_calls.append(
            (q.shape[0], max_q_len, max_context_len, int(cu_seqlen_ks[0].item()))
        )
        topk_indices_buffer.fill_(q.shape[0])

    T = 2048
    ctx = 65536
    q = torch.empty((T, 32, 128), dtype=torch.float8_e4m3fn)
    kv_cache = torch.empty((1, 64, 132), dtype=torch.uint8)
    cu_q = torch.tensor([0, T], dtype=torch.int32)
    cu_kv = torch.tensor([0, ctx], dtype=torch.int32)
    bt = torch.zeros((1, 1024), dtype=torch.int32)
    weights = torch.ones((T, 32), dtype=torch.float32)
    ks = torch.zeros((T,), dtype=torch.int32)
    ke = torch.arange(1, T + 1, dtype=torch.int32)
    vlen = ke - ks
    topk_buf = torch.full((T, 512), -1, dtype=torch.int32)

    with (
        patch(
            "vllm_iluvatar.model_executor.layers.sparse_attn_indexer.indexer_kv_dtype",
            return_value="fp8",
        ),
        patch(
            "vllm_iluvatar.model_executor.layers.sparse_attn_indexer.get_prefill_indexer_hook",
            return_value=lambda *a, **kw: False,
        ),
        patch(
            "vllm_iluvatar.model_executor.layers.sparse_attn_indexer.indexer_mqa_topk_fp8",
            side_effect=fake_indexer_mqa_topk_fp8,
        ),
        patch("vllm.envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 64, create=True),
        patch(
            "vllm.envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND",
            "ixformer_native",
            create=True,
        ),
    ):
        _indexer_logits_and_topk(
            candidate_blocks=None,
            candidate_block_size=0,
            candidate_write=False,
            q=q,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            kv_cache=kv_cache,
            block_table=bt,
            weights=weights,
            cu_seqlen_ks=ks,
            cu_seqlen_ke=ke,
            topk_tokens=512,
            topk_indices_buffer=topk_buf,
            max_q_len=T,
            max_kv_len=ctx,
            max_context_len=ctx,
            valid_lens=vlen,
            token_start=0,
            token_end=T,
            is_prefill=True,
        )

    assert len(recorded_calls) == 8
    assert sum(c[0] for c in recorded_calls) == T
    assert (topk_buf == 256).all()


def test_public_moe_and_indexer_layers_have_zero_reverse_model_imports() -> None:
    moe_files = [
        _REPO_ROOT
        / "vllm_iluvatar/model_executor/layers/fused_moe/experts/ilu_ixmm_fp4fp8.py",
        _REPO_ROOT
        / "vllm_iluvatar/model_executor/layers/fused_moe/ilu_mxfp4_fused_moe.py",
        _REPO_ROOT / "vllm_iluvatar/model_executor/layers/fused_moe/expand_hook.py",
    ]
    indexer_files = [
        _REPO_ROOT / "vllm_iluvatar/model_executor/layers/sparse_attn_indexer.py",
        _REPO_ROOT / "vllm_iluvatar/v1/attention/backends/mla/ilu_indexer.py",
    ]
    for path in moe_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("vllm_iluvatar.models"), (
                    f"Reverse dependency in {path}: from {node.module} import ..."
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("vllm_iluvatar.models"), (
                        f"Reverse dependency in {path}: import {alias.name}"
                    )
    for path in indexer_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    "vllm_iluvatar.models.deepseek_v41"
                ), f"Reverse dependency in {path}: from {node.module} import ..."
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        "vllm_iluvatar.models.deepseek_v41"
                    ), f"Reverse dependency in {path}: import {alias.name}"


@pytest.mark.parametrize("present,strict", [(True, 1), (False, 0), (False, 1)])
def test_standalone_dependency_in_new_process(tmp_path, present, strict):
    """Use the ELF loader in a fresh address space with no preloaded IxFormer."""
    import os
    import subprocess
    import textwrap

    package = tmp_path / "ixformer"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "inference").mkdir()
    (package / "inference" / "__init__.py").touch()
    (package / "inference" / "functions.py").touch()
    dep = package / "libixformer_kernels.so"

    def build(path, source, *extra):
        subprocess.run(
            ["cc", "-fPIC", "-shared", "-x", "c", "-", "-o", str(path), *extra],
            input=source,
            text=True,
            check=True,
        )

    build(
        dep, "int pr7_fixture(void){return 37;}", "-Wl,-soname,libixformer_kernels.so"
    )
    libs = tmp_path / "lib"
    libs.mkdir()
    for name, sym in [
        ("fmha", "fmhadsa_run"),
        ("indexer", "indexer_fused_run"),
        ("moe_b1", "moe_reuse_run"),
        ("qwrite", "qwrite_run"),
    ]:
        build(
            libs / f"prefill_{name}.so",
            f"extern int pr7_fixture(void); int {sym}(void){{return pr7_fixture();}}",
            "-L" + str(package),
            "-lixformer_kernels",
        )
    if not present:
        dep.unlink()
    # -S excludes plugin startup hooks. Stub framework wiring only; activation,
    # symbol binding, dependency discovery and every dlopen below are real.
    script = textwrap.dedent("""
        import ctypes, importlib.util, logging, pathlib, sys, types
        root, path, strict, present = sys.argv[1:]
        sys.path.insert(0, root)
        hooks = {}
        def module(name, **attrs):
            mod = types.ModuleType(name)
            mod.__dict__.update(attrs)
            sys.modules[name] = mod
            return mod
        module("torch")
        module("vllm.logger", init_logger=logging.getLogger)
        env = types.SimpleNamespace(VLLM_ILU_PREFILL_OPS_300=True,
            VLLM_ILU_PREFILL_MHC_FUSE_300=False,VLLM_ILU_PREFILL_ENGRAM_OPT_300=False,
            VLLM_ILU_PREFILL_OPS_300_STRICT=int(strict),
            VLLM_ILU_PREFILL_OPS_300_LIB_DIR=root+"/lib")
        module("vllm_iluvatar",envs=env)
        module("vllm_iluvatar.models.deepseek_v41.perf",is_tg300_push_pd_role=lambda *a,**kw:True)
        module("vllm_iluvatar.model_executor.layers.fused_moe.expand_hook",
            register_moe_expand_fp8_hook=lambda f:hooks.update(moe=f))
        module("vllm_iluvatar.v1.attention.backends.mla.ilu_indexer",
            register_prefill_indexer_hook=lambda f,**kw:hooks.update(indexer=f))
        spec = importlib.util.spec_from_file_location("p300", path)
        p = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(p)
        try:
            ctypes.CDLL(root+"/lib/prefill_fmha.so")
        except OSError as e:
            assert "libixformer_kernels.so" in str(e)
        else:
            raise AssertionError("dependency unexpectedly resolved before activation")
        try:
            p.activate_for_worker(None)
        except OSError as e:
            assert present=="0" and strict=="1" and "libixformer_kernels.so" in str(e)
        else:
            assert present=="1" or strict=="0"
        enabled = present=="1"
        assert p.fmha_active()==p.moe_b1_active()==p.indexer_active()==p.qwrite_active()==enabled
        assert bool(hooks["indexer"]) == bool(hooks["moe"]) == enabled
        assert not p._INDEXER_SCRATCH_CACHE and not p._KV_SCALE_DEV_CACHE
        maps = pathlib.Path("/proc/self/maps").read_text()
        assert ("libixformer_kernels.so" in maps)==enabled
        assert "libdsv41_ivcore30.so" not in maps
        assert "dsv41_kernels.ivcore30" not in sys.modules
    """)
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["LD_LIBRARY_PATH"] = ":".join(
        p
        for p in env.get("LD_LIBRARY_PATH", "").split(":")
        if p
        and "ixformer" not in p
        and not (pathlib.Path(p) / "libixformer_kernels.so").exists()
    )
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            script,
            str(tmp_path),
            p300.__file__,
            str(strict),
            str(int(present)),
        ],
        check=True,
        env=env,
    )


@pytest.mark.parametrize("long", [False, True])
def test_real_prefill_gpu_chain(monkeypatch, long):
    import os

    from dsv41_kernels.ivcore30 import prefill

    directory = pathlib.Path(
        os.getenv("DSV41_TEST_PREFILL_DIR", prefill.PREFILL_LIB_DIR)
    )
    if not (directory / "prefill_indexer.so").exists():
        pytest.skip("full TG300 prefill build required")
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_LIB_DIR", str(directory))
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_OPS_300_STRICT", "1")
    device = torch.device("cuda", 0)
    p300.activate_for_worker(_make_cfg(), device)
    t = 1536 if long else 512
    ctx = 65536 if long else 256
    q = torch.zeros((t, 32, 128), dtype=torch.float8_e4m3fn, device=device)
    q.view(torch.uint8)[:, :, 0] = 0x38
    w = torch.ones((t, 32), device=device)
    pages = ctx // 64
    cache = torch.zeros((pages, 64, 132), dtype=torch.uint8, device=device)
    storage = cache.view(pages, -1)
    keys = storage[:, : 64 * 128].view(pages, 64, 128)
    keys[-8:, :, 0] = 0x38
    storage[:, 64 * 128 :] = torch.ones((pages, 64), device=device).view(torch.uint8)

    def ints(data):
        return torch.tensor(data, dtype=torch.int32, device=device)

    if long:
        cuq, cuk = ints([0, t]), ints([0, ctx])
        valid = ints([ctx] * t)
        ks = torch.zeros_like(valid)
        tab = ints([list(range(pages))])
    else:
        cuq, cuk = ints([0, 256, t]), ints([0, 128, 384])
        valid = ints([128] * 256 + [256] * 256)
        ks = ints([0] * 256 + [128] * 256)
        tab = ints([[1, 0, 2, 3], [3, 2, 1, 0]])
    out = torch.empty((t, 512), device=device, dtype=torch.int32)
    assert p300.maybe_prefill_indexer(
        q,
        cuq,
        cuk,
        cache,
        tab,
        w,
        ks,
        ks + valid,
        512,
        out,
        t if long else 256,
        ctx,
        ctx,
        valid,
        None,
        True,
    )
    if long:
        torch.testing.assert_close(
            out.sort(1).values,
            torch.arange(ctx - 512, ctx, device=device, dtype=torch.int32).expand_as(
                out
            ),
        )
    else:
        for row, n in [(0, 128), (256, 256)]:
            ids = out[row]
            local = ids[ids >= 0].sort().values
            torch.testing.assert_close(
                local, torch.arange(n, device=device, dtype=torch.int32)
            )
            assert (ids == -1).sum() == 512 - n
            physical = tab[row // 256, local.long() // 64] * 64 + local % 64
            expected = [
                int(b) * 64 + i
                for b in tab[row // 256, : n // 64].tolist()
                for i in range(64)
            ]
            torch.testing.assert_close(physical, ints(expected))
    query = torch.zeros((512, 64, 512), device=device, dtype=torch.float8_e4m3fn)
    kv = torch.ones((2, 64, 512), device=device, dtype=torch.bfloat16).to(query.dtype)
    kv.view(torch.uint8)[0, 0] = 0x50
    idx = ints([[-1] * 64 + [3] * 64]).repeat(512, 1)
    result = torch.empty_like(query, dtype=torch.bfloat16)
    assert p300.maybe_prefill_fmha(
        query,
        torch.ones(512, device=device),
        kv,
        idx,
        result,
        512**-0.5,
        1.0,
        ints([128] * 512),
        None,
        None,
        None,
        None,
    )
    torch.testing.assert_close(result, torch.ones_like(result), atol=0, rtol=0)
