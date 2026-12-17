"""Check opt-in WKV backend selection and ivcore11 W8A8 INT8 path."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_iluvatar.models.deepseek_v41 import engram
from vllm_iluvatar.models.deepseek_v41.perf.ivcore11 import (
    engram as ivcore11_engram,
)


@pytest.mark.parametrize(
    "enabled,m,dtype,use_ixinfer",
    [
        (None, 16, torch.bfloat16, False),
        ("0", 16, torch.bfloat16, False),
        ("1", 0, torch.bfloat16, False),
        ("1", 1, torch.bfloat16, True),
        ("1", 16, torch.bfloat16, True),
        ("1", 32, torch.bfloat16, True),
        ("1", 33, torch.bfloat16, False),
        ("1", 16, torch.float32, False),
    ],
)
def test_wkv_backend(monkeypatch, enabled, m, dtype, use_ixinfer):
    if enabled is None:
        monkeypatch.delenv("VLLM_ILU_ENGRAM_LINEAR", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_ENGRAM_LINEAR", enabled)
    rows = torch.arange(m * 8, dtype=torch.float32).reshape(m, 2, 4).to(dtype)
    weight = torch.arange(24, dtype=torch.float32).reshape(3, 8).to(dtype)
    calls = []

    def linear(x, w, *, backend):
        calls.append(backend)
        assert w is weight
        return x @ w.t()

    monkeypatch.setattr(engram.ixfshared, "linear", linear)
    layer = SimpleNamespace(
        wkv_scale=None, wkv_weight=weight, _gate=lambda hidden, kv: kv
    )
    result = engram.IluEngram.apply(layer, torch.empty(m, 3), rows)
    assert calls == (["ixinfer"] if use_ixinfer else [])
    torch.testing.assert_close(result, rows.flatten(-2) @ weight.t())


def _write_fake_engram_ckpt(
    tmp_path, layer_id: int, n: int, k: int, *, block_fp8: bool
) -> str:
    prefix = f"layers.{layer_id}.engram"
    tensors = {
        f"{prefix}.q_weight": torch.ones(4, 32, dtype=torch.bfloat16),
        f"{prefix}.k_weight": torch.ones(4, 32, dtype=torch.bfloat16),
    }
    if block_fp8:
        torch.manual_seed(7)
        tensors[f"{prefix}.wkv.weight"] = (
            torch.randn(n, k, dtype=torch.float32) * 0.5
        ).to(torch.float8_e4m3fn)
        tensors[f"{prefix}.wkv.scale"] = torch.full(
            (n // 32, k // 32), 127, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)
    else:
        tensors[f"{prefix}.wkv.weight"] = torch.randn(n, k, dtype=torch.bfloat16)
    shard = "model-00001.safetensors"
    save_file(tensors, str(tmp_path / shard))
    weight_map = {name: shard for name in tensors}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    return str(tmp_path)


def _make_stub_ivcore11_engram(layer_id: int = 1, device="cpu"):
    layer = object.__new__(ivcore11_engram.IluEngram)
    layer.layer_id = layer_id
    layer.use_decode_linear = True
    layer._shard_keys = False
    layer.primes = torch.zeros(1, dtype=torch.int64, device=device)
    layer.embed = SimpleNamespace(
        start_idx=0,
        end_idx=16,
        load_from_checkpoint=lambda path, prefix: (0, 0),
        ensure_device_view=lambda: False,
    )
    return layer


@pytest.mark.parametrize(
    "block_fp8,n,k,backend,wkv_int8_env,layout,expect_dtype,expect_format",
    [
        (True, 128, 64, "w8a8_int8", None, "auto", torch.int8, "TN"),
        (True, 128, 64, "w8a8_int8", "1", "NN", torch.int8, "NN"),
        (True, 32, 64, "w8a8_int8", "1", "NN", torch.int8, "TN"),
        (True, 128, 64, "w8a8_int8", "0", "auto", torch.bfloat16, None),
        (True, 128, 64, "w8a8_int8", "0", "TN", torch.bfloat16, None),
        (True, 64, 64, "bf16", None, "auto", torch.bfloat16, None),
        (True, 32, 32, "w8a8_int8", None, "auto", torch.bfloat16, None),
        (False, 64, 64, "w8a8_int8", None, "auto", torch.bfloat16, None),
    ],
)
def test_ivcore11_engram_load_wkv_int8_policy(
    tmp_path,
    monkeypatch,
    block_fp8,
    n,
    k,
    backend,
    wkv_int8_env,
    layout,
    expect_dtype,
    expect_format,
):
    ckpt = _write_fake_engram_ckpt(tmp_path, 1, n, k, block_fp8=block_fp8)
    monkeypatch.setenv("VLLM_ILU_DSV41_W8A8_GEMM_FORMAT", layout)
    if wkv_int8_env is None:
        monkeypatch.delenv("VLLM_ILU_DSV41_ENGRAM_WKV_INT8", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DSV41_ENGRAM_WKV_INT8", wkv_int8_env)
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore11", lambda: True)
    monkeypatch.setattr(
        "vllm_iluvatar.config.ilu_compute.fp8_linear_backend", lambda: backend
    )
    layer = _make_stub_ivcore11_engram(layer_id=1, device="cpu")
    layer.load_from_checkpoint(ckpt)
    assert layer.wkv_weight.dtype == expect_dtype
    assert layer.wkv_weight.shape == ((k, n) if expect_format == "NN" else (n, k))
    assert layer.wkv_weight.is_contiguous()
    assert layer._kv is None
    if expect_dtype == torch.int8:
        assert layer.wkv_int8_format == expect_format
        assert layer.wkv_scale is not None
        assert layer.wkv_scale.shape == (n,)
        assert layer.wkv_scale.dtype == torch.float32
    else:
        assert layer.wkv_scale is None


@pytest.mark.parametrize("m", [0, 1, 16, 64])
@pytest.mark.parametrize("layout", ["TN", "NN"])
def test_ivcore11_engram_apply_w8a8_int8_dispatch(monkeypatch, m, layout):
    n, k = 128, 64
    rows = torch.randn(m, 4, 16, dtype=torch.bfloat16)
    weight_shape = (n, k) if layout == "TN" else (k, n)
    w_i8 = torch.randint(-64, 64, weight_shape, dtype=torch.int8)
    w_scale = torch.full((n,), 0.02, dtype=torch.float32)
    calls = []

    def fake_quant(x):
        calls.append(("quant", tuple(x.shape)))
        scale = x.float().abs().amax(dim=1).clamp(min=1e-6) / 127.0
        q = torch.round(x.float() / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        return q, scale

    def fake_gemm(qx, w, xs, ws, *, format, out_dtype):
        calls.append(("gemm", format, out_dtype))
        assert w is w_i8
        assert ws is w_scale
        logical_weight = w.t() if format == "TN" else w
        return (
            (qx.float() @ logical_weight.float()) * xs.unsqueeze(1) * ws.unsqueeze(0)
        ).to(out_dtype)

    monkeypatch.setattr(ivcore11_engram.ixfshared, "scaled_int8_quant", fake_quant)
    monkeypatch.setattr(ivcore11_engram.ixfshared, "w8a8_gemm", fake_gemm)

    layer = SimpleNamespace(
        wkv_weight=w_i8,
        wkv_scale=w_scale,
        wkv_int8_format=layout,
        _kv=None,
        _gate=lambda hidden, kv: (kv, None),
    )
    out, _ = ivcore11_engram.IluEngram.apply(layer, torch.empty(m, n), rows)
    assert out.shape == (m, n)
    assert out.dtype == torch.bfloat16
    if m == 0:
        assert calls == []
    else:
        assert calls == [("quant", (m, k)), ("gemm", layout, torch.bfloat16)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("layout", ["TN", "NN"])
def test_ivcore11_engram_w8a8_int8_gpu_accuracy_and_cudagraph(
    tmp_path, monkeypatch, layout
):
    from vllm_iluvatar.ilu_util.arch import is_ivcore11
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.deepseek_v41_linear import (
        dequantize_block_fp8,
    )

    if not is_ivcore11():
        pytest.skip("requires ivcore11 GPU")

    n, k = 256, 256
    ckpt = _write_fake_engram_ckpt(tmp_path, 1, n, k, block_fp8=True)
    monkeypatch.setenv("VLLM_ILU_DSV41_W8A8_GEMM_FORMAT", layout)
    monkeypatch.setattr(
        "vllm_iluvatar.config.ilu_compute.fp8_linear_backend", lambda: "w8a8_int8"
    )
    layer = _make_stub_ivcore11_engram(layer_id=1, device=torch.device("cuda:0"))
    layer._gate = lambda hidden, kv: (kv, None)
    layer.load_from_checkpoint(ckpt)
    assert layer.wkv_weight.dtype == torch.int8
    assert layer._kv is None

    # Build BF16 reference from the same checkpoint shard.
    from safetensors import safe_open

    with safe_open(
        str(tmp_path / "model-00001.safetensors"), framework="pt", device="cpu"
    ) as f:
        w_ref = dequantize_block_fp8(
            f.get_tensor("layers.1.engram.wkv.weight"),
            f.get_tensor("layers.1.engram.wkv.scale"),
            (32, 32),
        ).cuda()

    torch.manual_seed(0)
    for m in (1, 16, 256, 4096):
        rows = torch.randn(m, 4, 64, dtype=torch.bfloat16, device="cuda") * 0.5
        out, _ = layer.apply(torch.empty(m, n, device="cuda"), rows)
        ref = torch.matmul(rows.flatten(-2), w_ref.t())
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos >= 0.999, f"M={m} cos_sim={cos}"

    # Verify CUDA Graph capture + replay tracks mutated inputs exactly.
    rows_g = torch.randn(8, 4, 64, dtype=torch.bfloat16, device="cuda") * 0.5
    hidden_g = torch.empty(8, n, device="cuda")
    eager_1, _ = layer.apply(hidden_g, rows_g)
    eager_1 = eager_1.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out, _ = layer.apply(hidden_g, rows_g)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, eager_1)

    rows_new = torch.randn(8, 4, 64, dtype=torch.bfloat16, device="cuda") * 0.5
    eager_2, _ = layer.apply(hidden_g, rows_new)
    eager_2 = eager_2.clone()
    rows_g.copy_(rows_new)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, eager_2)


@pytest.mark.parametrize(
    "fp8,masked_quant", [(False, False), (True, False), (True, True)]
)
def test_wkv_mask_reaches_projection(monkeypatch, fp8, masked_quant):
    rows = torch.arange(48, dtype=torch.bfloat16).reshape(6, 2, 4)
    keep = torch.tensor([True, False, True, False, True, False])
    weight = torch.ones(3, 8, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        wkv_scale=torch.ones(3) if fp8 else None,
        wkv_weight=weight,
        _kv=torch.empty(6, 3, dtype=torch.bfloat16),
        _gate=lambda hidden, kv: kv,
    )
    monkeypatch.delenv("VLLM_ILU_ENGRAM_LINEAR", raising=False)

    def quant(x, *, row_mask):
        assert x.data_ptr() == rows.data_ptr()
        assert torch.equal(row_mask, keep)
        return x.masked_fill(~row_mask[:, None], 0), torch.ones(6)

    def mm(x, w, sx, sw, out, bias, *, backend):
        out.copy_(x @ w.t())

    def legacy_quant(x):
        torch.testing.assert_close(x, rows.flatten(1).masked_fill(~keep[:, None], 0))
        return x, torch.ones(6)

    monkeypatch.setattr(
        engram.ixfshared,
        "fp8_per_token_dynamic_scaled",
        quant if masked_quant else legacy_quant,
    )
    monkeypatch.setattr(engram.ixfshared, "fp8_per_channel_mm", mm)
    out = engram.IluEngram.apply(layer, None, rows, keep)
    expected = rows.flatten(1).masked_fill(~keep[:, None], 0) @ weight.t()
    torch.testing.assert_close(out, expected)
