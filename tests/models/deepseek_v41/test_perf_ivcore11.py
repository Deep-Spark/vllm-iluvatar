# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the ivcore11 DeepSeek-V4.1 performance path and arch dispatch."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize(
    "rows,noncontiguous,rope,backend",
    [
        (32, None, None, "dsv41_swa_prefill_v2"),
        (65535, None, None, "dsv41_swa_prefill_v2"),
        (65536, None, None, "ixformer_swa_window_kept"),
        (32, "query", None, "ixformer_swa_window_kept"),
        (32, "output", None, "ixformer_swa_window_kept"),
        (32, None, "fused", "dsv41_swa_prefill_v2"),
        (32, None, "wide", "dsv41_swa_prefill_v2"),
        (32, None, "strided", "dsv41_swa_prefill_v2"),
        (32, None, "bf16", "dsv41_swa_prefill_v2"),
    ],
)
def test_pure_swa_prefill_selects_supported_backend(
    monkeypatch, rows, noncontiguous, rope, backend
):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import attention

    device = "cpu" if noncontiguous else "meta"

    def tensor(name):
        if name == noncontiguous:
            return torch.empty(
                (rows, 512, 64), dtype=torch.bfloat16, device=device
            ).transpose(1, 2)
        return torch.empty((rows, 64, 512), dtype=torch.bfloat16, device=device)

    def read_fallback(*, q, output, **kwargs):
        assert q.is_contiguous()
        assert output.is_contiguous()
        output.fill_(1)

    dsv41 = ModuleType("dsv41_kernels.ivcore11.attention_reader")
    dsv41.ds4_flash_mla_sparse_fwd = Mock()
    dsv41.ds4_inv_rope = Mock()
    monkeypatch.setitem(sys.modules, dsv41.__name__, dsv41)
    ixformer = Mock(side_effect=read_fallback)
    attest = Mock()
    monkeypatch.setattr(attention, "flash_mla_sparse_with_kvcache", ixformer)
    monkeypatch.setattr(attention, "_ATTN_ATTEST_DIR", "enabled")
    monkeypatch.setattr(attention, "_record_attn_hit", attest)

    layer = SimpleNamespace(
        compressed_kv_format=None,
        _use_dsv41_prefill_attn_opt=True,
        _use_dsv41_decode_wqb_opt=True,
        swa_cache_layer=SimpleNamespace(
            kv_cache=torch.empty((1, 64, 512), dtype=torch.bfloat16, device=device)
        ),
        scale=512**-0.5,
        attn_sink=None,
        _mark_inverse_rope_applied=Mock(),
    )
    positions, table = None, None
    if rope is not None:
        positions = torch.empty((rows,), dtype=torch.int64, device=device)
        if rope == "strided":
            positions = torch.empty((rows, 2), dtype=torch.int64, device=device)[:, 0]
        width = 128 if rope == "wide" else 64
        dtype = torch.bfloat16 if rope == "bf16" else torch.float32
        table = torch.empty((rows, width), dtype=dtype, device=device)
    out = tensor("output")
    attention.IluDeepseekV41Attention._sparse_mla(
        layer,
        tensor("query"),
        torch.empty((rows, 1, 64), dtype=torch.int32, device=device),
        torch.empty(rows, dtype=torch.int32, device=device),
        None,
        None,
        None,
        out,
        prefill=True,
        positions=positions,
        cos_sin_cache=table,
    )
    assert dsv41.ds4_flash_mla_sparse_fwd.call_count == (
        backend == "dsv41_swa_prefill_v2"
    )
    assert ixformer.call_count == (backend == "ixformer_swa_window_kept")
    attest.assert_called_once_with(backend)
    if backend == "dsv41_swa_prefill_v2":
        actual = dsv41.ds4_flash_mla_sparse_fwd.call_args.kwargs
        fused = rope == "fused"
        if fused:
            assert actual["positions"] is positions
            assert actual["cos_sin_cache"] is table
            dsv41.ds4_inv_rope.assert_not_called()
        else:
            assert "positions" not in actual
            assert "cos_sin_cache" not in actual
            if rope is not None:
                dsv41.ds4_inv_rope.assert_called_once_with(out, positions, table, True)
            else:
                dsv41.ds4_inv_rope.assert_not_called()
        if rope is not None:
            layer._mark_inverse_rope_applied.assert_called_once_with(True)
    if noncontiguous:
        assert (out == 1).all()


@pytest.mark.parametrize("with_rope", [False, True])
def test_pure_swa_prefill_legacy_kernel_omits_inv_rope_kwargs(monkeypatch, with_rope):
    """Older dsv41_kernels without positions/cos_sin_cache must not TypeError."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import attention

    rows = 32
    calls: list[dict] = []

    def legacy_ds4_flash_mla_sparse_fwd(
        q,
        kv,
        indices,
        sm_scale,
        d_v=512,
        attn_sink=None,
        topk_length=None,
        output=None,
        version=1,
        return_lse=False,
    ):
        calls.append({"version": version, "return_lse": return_lse, "d_v": d_v})
        return output

    dsv41 = ModuleType("dsv41_kernels.ivcore11.attention_reader")
    dsv41.ds4_flash_mla_sparse_fwd = legacy_ds4_flash_mla_sparse_fwd
    dsv41.ds4_inv_rope = Mock()
    monkeypatch.setitem(sys.modules, dsv41.__name__, dsv41)
    monkeypatch.setattr(attention, "_SWA_V2_FUSED_INV_ROPE_CACHE", None)

    layer = SimpleNamespace(
        compressed_kv_format=None,
        _use_dsv41_prefill_attn_opt=True,
        _use_dsv41_decode_wqb_opt=True,
        swa_cache_layer=SimpleNamespace(
            kv_cache=torch.empty((1, 64, 512), dtype=torch.bfloat16, device="meta")
        ),
        scale=512**-0.5,
        attn_sink=None,
        _mark_inverse_rope_applied=Mock(),
    )
    positions = (
        torch.empty((rows,), dtype=torch.int64, device="meta") if with_rope else None
    )
    table = (
        torch.empty((rows, 64), dtype=torch.float32, device="meta")
        if with_rope
        else None
    )
    out = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device="meta")
    attention.IluDeepseekV41Attention._sparse_mla(
        layer,
        torch.empty((rows, 64, 512), dtype=torch.bfloat16, device="meta"),
        torch.empty((rows, 1, 64), dtype=torch.int32, device="meta"),
        torch.empty(rows, dtype=torch.int32, device="meta"),
        None,
        None,
        None,
        out,
        prefill=True,
        positions=positions,
        cos_sin_cache=table,
    )
    assert calls == [{"version": 2, "return_lse": False, "d_v": 512}]
    if with_rope:
        dsv41.ds4_inv_rope.assert_called_once_with(out, positions, table, True)
        layer._mark_inverse_rope_applied.assert_called_once_with(True)
    else:
        dsv41.ds4_inv_rope.assert_not_called()
        layer._mark_inverse_rope_applied.assert_not_called()


def test_pure_swa_prefill_respects_role_backend_dispatch(monkeypatch):
    """Non-target roles (_use_dsv41_prefill_attn_opt=False) must stay on ixformer."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import attention

    rows = 32
    dsv41 = ModuleType("dsv41_kernels.ivcore11.attention_reader")
    dsv41.ds4_flash_mla_sparse_fwd = Mock()
    dsv41.ds4_inv_rope = Mock()
    monkeypatch.setitem(sys.modules, dsv41.__name__, dsv41)
    ixformer = Mock()
    attest = Mock()
    monkeypatch.setenv("VLLM_ILU_DSV41_PREFILL_ATTN_OPT", "1")
    monkeypatch.setattr(attention, "flash_mla_sparse_with_kvcache", ixformer)
    monkeypatch.setattr(attention, "_ATTN_ATTEST_DIR", "enabled")
    monkeypatch.setattr(attention, "_record_attn_hit", attest)

    layer = SimpleNamespace(
        compressed_kv_format=None,
        _use_dsv41_prefill_attn_opt=False,
        _use_dsv41_decode_wqb_opt=True,
        swa_cache_layer=SimpleNamespace(
            kv_cache=torch.empty((1, 64, 512), dtype=torch.bfloat16, device="meta")
        ),
        scale=512**-0.5,
        attn_sink=None,
        _mark_inverse_rope_applied=Mock(),
    )
    out = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device="meta")
    attention.IluDeepseekV41Attention._sparse_mla(
        layer,
        torch.empty((rows, 64, 512), dtype=torch.bfloat16, device="meta"),
        torch.empty((rows, 1, 64), dtype=torch.int32, device="meta"),
        torch.empty(rows, dtype=torch.int32, device="meta"),
        None,
        None,
        None,
        out,
        prefill=True,
    )
    dsv41.ds4_flash_mla_sparse_fwd.assert_not_called()
    ixformer.assert_called_once()
    attest.assert_called_once_with("ixformer_swa_window_kept")


@pytest.mark.parametrize("m", [1, 17])
def test_w8a8_perf_table_matches_loaded_layout(monkeypatch, m):
    from compressed_tensors.quantization import QuantizationStrategy

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes import (
        IluCompressedTensorsW8A8Int8,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    scheme = IluCompressedTensorsW8A8Int8(
        strategy=QuantizationStrategy.CHANNEL,
        is_static_input_scheme=False,
        input_symmetric=True,
        ilu_params={
            "mixed_strategy": "CHANNEL",
            "gemm_format": "NN",
            "gemm_mode": "PERF",
        },
    )
    n, k = 1152, 5120
    scheme.gemm_info = SimpleNamespace(format_str=scheme._choose_format(n, k))
    assert scheme._get_perf_func(n, k, m) is not None

    scheme.format_override = "TN"
    scheme.gemm_info.format_str = scheme._choose_format(n, k)
    assert scheme._get_perf_func(n, k, m) is None


def test_w8a8_forced_nn_falls_back_to_tn_for_unaligned_shapes(monkeypatch):
    from compressed_tensors.quantization import QuantizationStrategy

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes import (
        IluCompressedTensorsW8A8Int8,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    scheme = IluCompressedTensorsW8A8Int8(
        strategy=QuantizationStrategy.CHANNEL,
        is_static_input_scheme=False,
        input_symmetric=True,
        ilu_params={
            "mixed_strategy": "CHANNEL",
            "gemm_format": "TN",
            "gemm_mode": "PERF",
        },
    )
    scheme.format_override = "NN"
    assert scheme._choose_format(4096, 160) == "TN"
    assert scheme._choose_format(12, 4096) == "TN"
    assert scheme._choose_format(5120, 288) == "TN"
    assert scheme._choose_format(4096, 4096) == "NN"
    assert scheme._choose_format(32768, 1024) == "NN"


def _isolate_registration_globals(monkeypatch):
    from vllm import config as vllm_config_mod
    from vllm import envs as community_envs

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.ilu_patch import general_patch

    monkeypatch.setattr(
        community_envs,
        "environment_variables",
        dict(community_envs.environment_variables),
    )
    monkeypatch.setattr(ilu_envs, "_applied", ilu_envs._applied)
    monkeypatch.setattr(
        ilu_envs,
        "_DYNAMIC_SCOPED_ENV_VARS",
        set(ilu_envs._DYNAMIC_SCOPED_ENV_VARS),
    )
    monkeypatch.setattr(general_patch, "_APPLIED", set(general_patch._APPLIED))
    monkeypatch.setattr(
        vllm_config_mod.VllmConfig,
        "_resolve_mm_embedding_inputs",
        vllm_config_mod.VllmConfig._resolve_mm_embedding_inputs,
    )


@pytest.mark.parametrize(
    "enabled,architecture",
    [
        (None, "ivcore30"),
        (False, "ivcore30"),
        (False, "ivcore11"),
        (True, "ivcore10"),
        (True, None),
        (True, "ivcore11"),
    ],
)
def test_model_override_is_scoped(monkeypatch, enabled, architecture):
    from vllm import ModelRegistry

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar import ilu_register
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41 import dspark, vl_model

    _isolate_registration_globals(monkeypatch)

    # A non-target model registered by ordinary discovery must survive both paths.
    models = {}
    monkeypatch.setattr(ilu_register, "_OOT_MODEL_PACKAGES", ["ordinary"])
    ordinary = SimpleNamespace(register_model=lambda: models.update(OtherModel="main"))
    monkeypatch.setattr(
        ilu_register, "_iter_package_modules", lambda pkg: [ordinary, dspark, vl_model]
    )
    if enabled is None:
        monkeypatch.delenv("VLLM_ILU_DSV41_PERF", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1" if enabled else "0")
    if architecture == "ivcore30":
        import sys

        # An attempted import here fails even if another test cached the package.
        monkeypatch.setitem(sys.modules, "vllm_iluvatar.models.deepseek_v41.perf", None)
        monkeypatch.setenv("VLLM_ILU_W4A8_PREFILL_W2_V2", "1")
        monkeypatch.setenv("DSV41_SERIAL_ENGRAM", "1")
        monkeypatch.setenv("VLLM_ILU_DSV41_EXTENDED_INDEXER", "1")
        monkeypatch.setenv("DSV41_FORCE_COLLECTIVE_EP", "1")
        monkeypatch.setenv("VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS", "2")
    monkeypatch.setattr(arch, "cuda_arch", lambda: architecture)
    ilu_envs.disable_envs_cache()
    ilu_envs.apply()
    monkeypatch.setattr(ModelRegistry, "register_model", models.__setitem__)
    ilu_register._register_models()
    assert models.pop("OtherModel") == "main"
    assert set(models) == {
        "DeepseekV41ForCausalLM",
        "IluDeepseekV41ForCausalLM",
        "IluDeepseekV41VLForCausalLM",
        "DSparkV41DraftModel",
        "IluDSparkV41DraftModel",
    }
    main_archs = (
        "DeepseekV41ForCausalLM",
        "IluDeepseekV41ForCausalLM",
        "IluDeepseekV41VLForCausalLM",
    )
    draft_archs = ("DSparkV41DraftModel", "IluDSparkV41DraftModel")
    if enabled and architecture == "ivcore11":
        exp_main = (
            "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.target:DeepseekV41Target"
        )
        exp_draft = (
            "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.dspark:"
            "IluDSparkV41DraftModel"
        )
    else:
        exp_main = (
            "vllm_iluvatar.models.deepseek_v41.vl_model:IluDeepseekV41VLForCausalLM"
        )
        exp_draft = "vllm_iluvatar.models.deepseek_v41.dspark:IluDSparkV41DraftModel"
    for arch_name in main_archs:
        assert models[arch_name] == exp_main
    for arch_name in draft_archs:
        assert models[arch_name] == exp_draft


def test_registration_three_state_contract_and_gpu_worker_decoupling(monkeypatch):
    """Explicitly assert unified VLLM_ILU_DSV41_PERF arch dispatch and gpu_worker decoupling."""
    from pathlib import Path

    from vllm import ModelRegistry

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar import ilu_register
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41 import dspark, vl_model

    _isolate_registration_globals(monkeypatch)

    main_archs = (
        "DeepseekV41ForCausalLM",
        "IluDeepseekV41ForCausalLM",
        "IluDeepseekV41VLForCausalLM",
    )
    draft_archs = ("DSparkV41DraftModel", "IluDSparkV41DraftModel")

    def run_register(*, perf: bool, architecture: str | None) -> dict[str, str]:
        registered: dict[str, str] = {}
        monkeypatch.setattr(ilu_register, "_OOT_MODEL_PACKAGES", ["ordinary"])
        monkeypatch.setattr(
            ilu_register, "_iter_package_modules", lambda pkg: [dspark, vl_model]
        )
        monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1" if perf else "0")
        monkeypatch.setattr(arch, "cuda_arch", lambda: architecture)
        ilu_envs.disable_envs_cache()
        ilu_envs.apply()
        monkeypatch.setattr(ModelRegistry, "register_model", registered.__setitem__)
        ilu_register._register_models()
        return registered

    # State 1: VLLM_ILU_DSV41_PERF=1 on ivcore11 -> perf.ivcore11.*
    s1 = run_register(perf=True, architecture="ivcore11")
    for a in main_archs:
        assert (
            s1[a]
            == "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.target:DeepseekV41Target"
        )
    for a in draft_archs:
        assert (
            s1[a]
            == "vllm_iluvatar.models.deepseek_v41.perf.ivcore11.dspark:IluDSparkV41DraftModel"
        )

    # State 2: VLLM_ILU_DSV41_PERF=0 -> base vl_model / dspark
    s2 = run_register(perf=False, architecture="ivcore11")
    for a in main_archs:
        assert (
            s2[a]
            == "vllm_iluvatar.models.deepseek_v41.vl_model:IluDeepseekV41VLForCausalLM"
        )
    for a in draft_archs:
        assert (
            s2[a] == "vllm_iluvatar.models.deepseek_v41.dspark:IluDSparkV41DraftModel"
        )

    # State 3: VLLM_ILU_DSV41_PERF=1 on ivcore30 -> perf.ivcore30.*
    s3 = run_register(perf=True, architecture="ivcore30")
    for a in main_archs:
        assert (
            s3[a]
            == "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.target:CQForCausalLM"
        )
    for a in draft_archs:
        assert (
            s3[a]
            == "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dspark:CQDraftModel"
        )

    # Decoupling check: gpu_worker.py must remain pure duck-typed with zero ivcore11 perf references.
    import vllm_iluvatar

    gpu_worker_src = (
        Path(vllm_iluvatar.__file__).resolve().parent
        / "v1"
        / "worker"
        / "gpu_worker.py"
    ).read_text(encoding="utf-8")
    assert "perf.ivcore11" not in gpu_worker_src
    assert "VLLM_ILU_DSV41_DECODE_" not in gpu_worker_src
    assert "VLLM_ILU_DSV41_PREFILL_" not in gpu_worker_src
    assert "VLLM_ILU_DSV41_P21_" not in gpu_worker_src


def test_vision_and_model_state_binding():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model_state import (
        IluDeepseekV41ModelState,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.target import DeepseekV41Target
    from vllm_iluvatar.models.deepseek_v41.vl_model import IluDeepseekV41VLForCausalLM

    assert DeepseekV41Target.forward is IluDeepseekV41VLForCausalLM.forward
    assert DeepseekV41Target.load_weights is IluDeepseekV41VLForCausalLM.load_weights
    assert (
        DeepseekV41Target._processor_factory
        is IluDeepseekV41VLForCausalLM._processor_factory
    )
    assert DeepseekV41Target.get_model_state_cls() is IluDeepseekV41ModelState


def test_index_selection_invalidates_restored_kv_before_attention():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.attention import (
        IluDeepseekV41Attention,
    )

    calls = Mock()
    layer = SimpleNamespace(
        indexer=SimpleNamespace(indexer_op=calls.select),
        compressed_kv_workspace=SimpleNamespace(
            restore=SimpleNamespace(invalidate=calls.invalidate)
        ),
        forward_mqa=calls.attend,
    )
    IluDeepseekV41Attention._sparse_indexer_and_attn(layer, 1, 2, 3, 4, 5, 6, 7)
    assert [event[0] for event in calls.mock_calls] == [
        "select",
        "invalidate",
        "attend",
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an Iluvatar GPU")
def test_compressed_slots_keep_replayed_and_padded_rows():
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_compressed_slot_mapping as main_slots,
    )

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import indexer, sparse_mla

    assert sparse_mla.get_compressed_slot_mapping is main_slots
    assert indexer.get_compressed_slot_mapping is main_slots

    slots = torch.tensor([0, 1, 2, -1, 20, 21], device="cuda")
    starts = torch.tensor([0, 4, 6], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([4, 6], dtype=torch.int32, device="cuda")
    table = torch.tensor([[1], [2]], dtype=torch.int32, device="cuda")
    args = (6, slots, starts, lengths, table, 64, 2)
    result = torch.zeros(10, dtype=torch.int64, device="cuda")
    returned = sparse_mla.get_compressed_slot_mapping(*args, out=result)
    assert returned.data_ptr() == result.data_ptr()
    assert result.tolist() == [-1, 64, -1, -1, -1, 130, -1, -1, -1, -1]


@pytest.mark.parametrize("prepared_swa_slots", [False, True])
def test_ivcore11_sparse_mla_populates_prefill_swa_as_decode_by_default(
    monkeypatch, prepared_swa_slots
):
    from vllm import envs

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.sparse_mla import (
        IluDeepseekSparseSWAFlashMLAMetadataBuilder,
    )
    from vllm_iluvatar.v1.attention.backends.mla import ilu_sparse_swa

    monkeypatch.setenv("VLLM_ILU_DS4_PREFILL_AS_DECODE", "0")
    assert not envs.VLLM_ILU_DS4_PREFILL_AS_DECODE

    populated = []
    meta = SimpleNamespace(causal=True, num_prefills=1)
    builder = object.__new__(IluDeepseekSparseSWAFlashMLAMetadataBuilder)
    builder._valid_slots = torch.zeros(8, dtype=torch.int64)
    builder.is_valid_token = torch.ones(8, dtype=torch.bool)
    builder.block_size = 64
    builder._populate_prefill_swa_as_decode = lambda m: populated.append(m)
    builder._build_with_prepared_valid_tokens = lambda *a, **kw: meta
    monkeypatch.setattr(
        ilu_sparse_swa.IluDeepseekSparseSWAMetadataBuilder,
        "build",
        lambda self, *a, **kw: meta,
    )

    cm = SimpleNamespace(
        slot_mapping=torch.arange(64, 68, dtype=torch.int64),
        causal=True,
    )
    out = builder.build(0, cm, prepared_swa_slots=prepared_swa_slots)
    assert out is meta
    assert populated == [meta]


def test_wq_b_proj_skips_dynamic_quant_when_w8a8_unsupported(monkeypatch):
    import sys
    import types

    from vllm import _custom_ops as vllm_ops

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.attention import (
        IluDeepseekV41Attention,
    )

    quant_calls = []
    monkeypatch.setattr(
        vllm_ops,
        "scaled_int8_quant",
        lambda *a, **kw: quant_calls.append((a, kw)),
    )
    supports_calls = []
    fake_shared = types.ModuleType("dsv41_kernels.ivcore11.shared_expert")
    fake_shared.supports_attention_w8a8 = (
        lambda n, k, m, fmt: supports_calls.append((n, k, m, fmt)) or False
    )
    fake_shared.w8a8_attention_linear = Mock(
        side_effect=AssertionError("must not call w8a8_attention_linear")
    )
    fake_ivcore = types.ModuleType("dsv41_kernels.ivcore11")
    fake_ivcore.shared_expert = fake_shared
    fake_pkg = types.ModuleType("dsv41_kernels")
    fake_pkg.ivcore11 = fake_ivcore
    monkeypatch.setitem(sys.modules, "dsv41_kernels", fake_pkg)
    monkeypatch.setitem(sys.modules, "dsv41_kernels.ivcore11", fake_ivcore)
    monkeypatch.setitem(
        sys.modules, "dsv41_kernels.ivcore11.shared_expert", fake_shared
    )

    fallback_out = torch.zeros((32, 4 * 8), dtype=torch.bfloat16)
    wq_b = SimpleNamespace(
        weight=torch.zeros((32, 16), dtype=torch.int8),
        weight_scale=torch.ones((32, 1), dtype=torch.float32),
        bias=None,
        scheme=SimpleNamespace(
            gemm_info=SimpleNamespace(
                format_str="NN", n=32, pad_k=16, get_pad_n=lambda: 32
            )
        ),
    )
    attn = object.__new__(IluDeepseekV41Attention)
    attn._use_dsv41_decode_wqb_opt = True
    attn.layer_id = 1
    attn.n_local_heads = 4
    attn.head_dim = 8
    attn.wq_b = Mock(return_value=fallback_out)
    attn.wq_b.weight = wq_b.weight
    attn.wq_b.weight_scale = wq_b.weight_scale
    attn.wq_b.bias = None
    attn.wq_b.scheme = wq_b.scheme

    qr = torch.zeros((32, 16), dtype=torch.bfloat16)
    res = attn._wq_b_proj(qr)
    assert tuple(res.shape) == (32, 4, 8)
    assert supports_calls == [(32, 16, 32, "NN")]
    assert quant_calls == []
    attn.wq_b.assert_called_once_with(qr)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an Iluvatar GPU")
@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_fly_sampler_matches_frozen_seed_and_position(temperature):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.ops.fly_rejection import (
        rejection_sample,
    )
    from vllm_iluvatar.v1.worker.gpu.spec_decode.fly_rejection import (
        rejection_sample as main_sample,
    )

    # Two sequences, different seeds and absolute positions, full draft logits.
    vocab = 67
    shape = (2, 3, vocab)
    draft = (
        (torch.arange(2 * 3 * vocab, device="cuda").float() * 0.13).sin().reshape(shape)
    )
    target = (
        (torch.arange(8 * vocab, device="cuda").float() * 0.09).cos().reshape(8, vocab)
    )
    ids = torch.tensor([0, 2, 4, 1, 0, 12, 41, 6], device="cuda")
    starts = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
    rows = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    local = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32, device="cuda")
    pos = local + torch.tensor([13] * 4 + [419] * 4, dtype=torch.int32, device="cuda")
    args = (
        target,
        draft,
        ids,
        starts,
        pos,
        rows,
        rows.repeat_interleave(4),
        local,
        torch.full((2,), temperature, device="cuda"),
        torch.tensor([7, 137], device="cuda"),
        3,
    )
    options = dict(
        fly_window_size=2,
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
        fly_min_target_probability=0.01,
    )
    old, lengths = main_sample(*args, **options)
    new, new_lengths = rejection_sample(*args, **options)
    assert torch.equal(lengths, new_lengths)
    for i, length in enumerate(lengths.tolist()):
        assert torch.equal(old[i, :length], new[i, :length])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an Iluvatar GPU")
def test_model_state_fly_sampler_matches_frozen_runner_boundary():
    import numpy as np
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.model_state import (
        IluDeepseekV41ModelState,
    )

    device = torch.device("cuda")
    local_pos = torch.tensor([0, 1, 2, 3] * 2, dtype=torch.int32, device=device)
    rows = torch.arange(2, dtype=torch.int32, device=device)
    cu = np.array([0, 4, 8], dtype=np.int32)
    batch = SimpleNamespace(
        num_reqs=2,
        input_ids=torch.tensor([3, 2, 4, 1, 0, 12, 41, 6], device=device),
        positions=local_pos + torch.tensor([3] * 4 + [10] * 4, device=device),
        logits_indices=torch.arange(8, device=device),
        idx_mapping=rows,
        idx_mapping_np=np.arange(2, dtype=np.int32),
        expanded_idx_mapping=rows.repeat_interleave(4),
        expanded_local_pos=local_pos,
        seq_lens=torch.tensor([7, 14], dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.tensor([7, 14]),
        cu_num_logits=torch.tensor(cu, device=device),
        cu_num_logits_np=cu,
    )
    sampler = SimpleNamespace(
        compute_nans=False,
        req_states=SimpleNamespace(
            prefill_len=SimpleNamespace(gpu=torch.tensor([8, 8], device=device))
        ),
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=torch.tensor([0.0, 0.7], device=device)),
            seeds=SimpleNamespace(gpu=torch.tensor([7, 137], device=device)),
            max_num_logprobs=lambda idx: NO_LOGPROBS,
        ),
        apply_sampling_params=lambda logits, *args: logits,
        use_fp64_gumbel=False,
        logprobs_mode="raw_logprobs",
    )
    spec = SimpleNamespace(
        fly_window_size=2,
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
        fly_min_target_probability=0.01,
        num_speculative_tokens=3,
        enable_adaptive_verification=False,
        rejection_sample_method="fly",
    )
    state = SimpleNamespace(
        device=device, vllm_config=SimpleNamespace(speculative_config=spec)
    )
    selected, candidate = IluDeepseekV41ModelState.custom_sampler(state, sampler)
    from vllm_iluvatar.v1.worker.gpu.spec_decode.fly_sampler import RejectionSampler

    assert selected is sampler and ".perf.ivcore11." in type(candidate).__module__
    vocab = 67
    logits = (torch.arange(8 * vocab, device=device) * 0.09).cos().reshape(8, vocab)
    draft = (torch.arange(6 * vocab, device=device) * 0.13).sin().reshape(2, 3, vocab)
    expected = RejectionSampler(sampler, spec, device)(logits, batch, draft)
    actual = candidate(logits, batch, draft)
    assert torch.equal(actual.num_sampled, expected.num_sampled)
    assert torch.equal(actual.num_rejected, expected.num_rejected)
    for i, length in enumerate(expected.num_sampled.tolist()):
        assert torch.equal(
            actual.sampled_token_ids[i, :length], expected.sampled_token_ids[i, :length]
        )


@pytest.mark.parametrize("partition", ["2,3,3,3,3,2,3,21", "3,3,3,3,2,3,2,21"])
def test_model_plan_uses_connector_layer_boundaries(monkeypatch, partition):
    from dataclasses import asdict

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11.pd.pp_plan import (
        build_rank_plan,
    )
    from vllm_iluvatar.models.deepseek_v41.pp_plan import build_rank_plan as main_plan
    from vllm_iluvatar.v1.worker.prefill_state.configuration import (
        config_pipeline_bounds,
    )

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
    monkeypatch.delenv("VLLM_ILU_PD_PREFILL_FULL_DEPTH", raising=False)
    kv = (2, 8, 14, 20)
    index = (*kv, 24, 28, 32, 36)
    ratios = tuple([0, 0] + [2] * 18 + [1] * 20)
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        parallel_config=SimpleNamespace(pipeline_parallel_size=8),
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=40, kv_source_layer_ids=kv)
        ),
    )
    bounds = config_pipeline_bounds(config)
    for rank in range(8):
        expected = main_plan(40, kv, index, ratios, rank, 8, last_layer=20)
        actual = build_rank_plan(40, kv, index, ratios, rank, bounds, last_layer=20)
        assert asdict(actual) == asdict(expected)


@pytest.mark.parametrize("kind", ["target", "draft"])
def test_compile_factor_is_added_on_model_construction(monkeypatch, kind):
    from vllm import envs

    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import dspark, target

    class BeforeWeights(Exception):
        pass

    class Config:
        kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
        parallel_config = SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=16
        )

        @property
        def model_config(self):
            raise BeforeWeights

    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setattr(arch, "is_ivcore11", lambda: True)
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    envs.environment_variables.pop("VLLM_ILU_DSV41_PERF", None)
    if kind == "target":
        monkeypatch.setattr(target, "validate_target", lambda config: None)
        cls = target.DeepseekV41Target
    else:
        from vllm_iluvatar.model_executor.layers.fused_moe import ilu_fused_moe_ep

        monkeypatch.setattr(
            ilu_fused_moe_ep,
            "_decode_max_tokens_per_rank_from_config",
            Mock(side_effect=BeforeWeights),
        )
        cls = dspark.IluDSparkV41DraftModel
    assert "VLLM_ILU_DSV41_PERF" not in envs.environment_variables
    with pytest.raises(BeforeWeights):
        cls(vllm_config=Config())
    assert envs.environment_variables["VLLM_ILU_DSV41_PERF"]() is True


def test_ivcore11_env_vars_use_vllm_ilu_prefix_and_pass_validate_environ(monkeypatch):
    import re
    from pathlib import Path

    from vllm import ModelRegistry
    from vllm import envs as community_envs

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar import ilu_register
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import config as iv11_config
    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    _isolate_registration_globals(monkeypatch)
    monkeypatch.setattr(ilu_envs, "_DYNAMIC_SCOPED_ENV_VARS", set())
    ilu_envs.apply()

    # Model-specific switches declared by perf/ivcore11 must stay out of the
    # static public whitelist and fail strict validation until plugin model
    # registration runs.
    for key in iv11_config._DYNAMIC_SCOPED_ENV_VARS:
        assert key not in ilu_envs._ILU_SCOPED_ENV_VARS, key
        assert not ilu_envs.is_scoped_env(key), key
        monkeypatch.setenv(key, "1")
        with pytest.raises(ValueError, match=key):
            IluPlatform.validate_environ(hard_fail=True)
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ValueError, match="VLLM_"):
        ilu_envs.register_scoped_envs("NOT_VLLM_SCOPED_KEY")

    # Simulate load_general_plugins() -> _register_models() before validate_environ().
    models: dict[str, str] = {}
    monkeypatch.setattr(ilu_register, "_OOT_MODEL_PACKAGES", [])
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    ilu_envs.disable_envs_cache()
    monkeypatch.setattr(ModelRegistry, "register_model", models.__setitem__)
    ilu_register._register_models()

    # Dynamic scoped registration must not pollute global compile_factors().
    for key in iv11_config._DYNAMIC_SCOPED_ENV_VARS:
        assert key not in community_envs.environment_variables, key

    perf_dir = Path(iv11_config.__file__).resolve().parent
    env_constants = {
        value
        for name, value in vars(iv11_config).items()
        if name.endswith("_ENV") and isinstance(value, str)
    }
    assert env_constants
    for key in env_constants:
        assert key.startswith("VLLM_ILU_"), key
        assert ilu_envs.is_scoped_env(key), key

    # Every VLLM_ILU_DSV41_* / VLLM_ILU_DS41_* literal under perf/ivcore11 must
    # be registered so IluPlatform.validate_environ never warns or fails on it.
    known = (
        set(community_envs.environment_variables)
        | set(ilu_envs._ILU_SCOPED_ENV_VARS)
        | set(ilu_envs._DYNAMIC_SCOPED_ENV_VARS)
    )
    referenced: set[str] = set()
    for py_file in perf_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "ILUVATAR_DSV41_" not in text, py_file
        referenced.update(re.findall(r"VLLM_ILU_DSV?41_[A-Z0-9_]+", text))
    assert referenced <= known, sorted(referenced - known)

    for key in sorted(referenced):
        monkeypatch.setenv(key, "1")
    IluPlatform.validate_environ(hard_fail=True)

    monkeypatch.setenv("VLLM_ILU_DSV41_UNKNOWN_TEST_KEY", "1")
    with pytest.raises(ValueError, match="VLLM_ILU_DSV41_UNKNOWN_TEST_KEY"):
        IluPlatform.validate_environ(hard_fail=True)
