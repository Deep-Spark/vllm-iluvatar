# SPDX-License-Identifier: Apache-2.0
"""Verify online quantization decoupling from offline ``compressed_tensors``.

Covers:
1. Static AST audit (including relative imports and ``alias.name``) ensuring
   shared backends and online quantization entrypoints do not import
   ``vllm_iluvatar.model_executor.layers.quantization.compressed_tensors`` (with
   a self-tightening ratchet for the sole remaining legacy TN runtime bridge),
   and ensuring ``quantization/common/`` and ``quantization/backends/`` have
   zero third-party ``compressed_tensors`` imports.
2. Clean-subprocess isolation with
   ``vllm_iluvatar.model_executor.layers.quantization.compressed_tensors``
   blocked via ``sys.meta_path`` across:
   - Online Native/FP8/MXFP8->W8A8 Linear (and ``common/w8a8_linear.py``)
   - Online FP8/MXFP4->W4A8 MoE quantizers, TN->NN repacking, and
     ``IxInferW4A8Backend`` NN/TN execution with independent FP32 verification
   - GLM-5.4 MTP ``eh_proj`` / draft ``lm_head`` online W8A8 conversion and
     fused prequant input path
3. Dual-path equivalence between shared online backends and offline
   ``IluCompressedTensorsW8A8Int8`` / ``compressed_tensors`` layout utilities.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import requires_cuda

REPO_ROOT = Path(__file__).resolve().parents[4]
_BLOCKED_PREFIX = "vllm_iluvatar.model_executor.layers.quantization.compressed_tensors"

# Directories/files automatically audited for zero imports from
# vllm_iluvatar's offline compressed_tensors package.
_DECOUPLED_SCAN_ROOTS = (
    "vllm_iluvatar/model_executor/layers/quantization/common",
    "vllm_iluvatar/model_executor/layers/quantization/backends",
    "vllm_iluvatar/model_executor/layers/quantization/ilu_runtime",
    "vllm_iluvatar/model_executor/layers/fused_moe",
    "vllm_iluvatar/v1/attention/backends/mla/ilu_mla.py",
    "vllm_iluvatar/model_executor/models/step3p5.py",
    "vllm_iluvatar/models/glm_loop",
    "vllm_iluvatar/models/glm5next",
    "vllm_iluvatar/models/glm_moe_dsa",
    "vllm_iluvatar/models/hy_v4",
    "vllm_iluvatar/models/deepseek_v4",
    "vllm_iluvatar/models/deepseek_v41",
)

# Sole tracked legacy runtime bridge still inheriting offline
# IluCompressedTensorsW4A8Int8MoEMethod; ratchet test ensures no new
# dependency creeps in and forces cleanup once migrated.
_KNOWN_LEGACY_OFFLINE_BRIDGES = frozenset(
    {
        "vllm_iluvatar/model_executor/layers/quantization/ilu_runtime/moe/mxfp4_to_w4a8_tn.py",
    }
)


def _iter_python_files(roots: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for rel in roots:
        target = REPO_ROOT / rel
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            files.extend(sorted(target.rglob("*.py")))
        else:
            raise AssertionError(f"Expected path does not exist: {rel}")
    return files


def _resolve_import_targets(rel_posix: str, node: ast.AST) -> list[str]:
    """Return fully-resolved imported module/symbol paths for an AST import node."""
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            targets.append(alias.name)
    elif isinstance(node, ast.ImportFrom):
        parts = rel_posix.removesuffix(".py").split("/")
        pkg_parts = parts[:-1]
        if node.level > 0:
            up = node.level - 1
            base_parts = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
            if node.module:
                base_parts.extend(node.module.split("."))
            base = ".".join(base_parts)
        else:
            base = node.module or ""
        if base:
            targets.append(base)
        for alias in node.names:
            if alias.name == "*":
                continue
            targets.append(f"{base}.{alias.name}" if base else alias.name)
    return targets


_BLOCKER_PROLOGUE = f"""
import sys

BLOCKED = {_BLOCKED_PREFIX!r}

class _BlockCompressedTensors:
    def find_spec(self, fullname, path, target=None):
        if fullname == BLOCKED or fullname.startswith(BLOCKED + "."):
            raise ModuleNotFoundError(f"Blocked offline package: {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockCompressedTensors())
"""


def _run_with_blocked_compressed_tensors(script: str, *, timeout: int = 120) -> None:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    )
    # Prevent implicit auto-import of offline registrars during isolated import.
    proc = subprocess.run(
        [sys.executable, "-c", _BLOCKER_PROLOGUE + "\n" + script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            "Subprocess failed with offline compressed_tensors blocked.\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_shared_and_online_modules_do_not_import_compressed_tensors():
    """Directory-level AST audit: decoupled trees must not import offline compressed_tensors."""
    found_files: set[str] = set()
    offenders: list[str] = []
    for path in _iter_python_files(_DECOUPLED_SCAN_ROOTS):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for target in _resolve_import_targets(rel, node):
                if target == _BLOCKED_PREFIX or target.startswith(
                    _BLOCKED_PREFIX + "."
                ):
                    found_files.add(rel)
                    if rel not in _KNOWN_LEGACY_OFFLINE_BRIDGES:
                        offenders.append(f"{rel}:{node.lineno}: {target}")
                    break
    assert not offenders, "Unexpected compressed_tensors imports:\n" + "\n".join(
        offenders
    )
    stale = _KNOWN_LEGACY_OFFLINE_BRIDGES - found_files
    assert not stale, (
        f"Remove migrated files from _KNOWN_LEGACY_OFFLINE_BRIDGES: {stale}"
    )


def test_shared_backend_modules_have_no_third_party_compressed_tensors_import():
    """All quantization/common and quantization/backends modules must be free of compressed_tensors."""
    scan_roots = (
        "vllm_iluvatar/model_executor/layers/quantization/common",
        "vllm_iluvatar/model_executor/layers/quantization/backends",
        "vllm_iluvatar/model_executor/layers/quantization/ilu_runtime/moe/_mxfp4_w4a8.py",
        "vllm_iluvatar/model_executor/layers/quantization/ilu_runtime/moe/fp8_to_w4a8_nn.py",
        "vllm_iluvatar/model_executor/layers/quantization/ilu_runtime/moe/mxfp4_to_w4a8_nn.py",
    )
    offenders: list[str] = []
    for path in _iter_python_files(scan_roots):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for target in _resolve_import_targets(rel, node):
                if "compressed_tensors" in target:
                    offenders.append(f"{rel}:{node.lineno}: {target}")
                    break
    assert not offenders, "Unexpected compressed_tensors dependency:\n" + "\n".join(
        offenders
    )


_BLOCKED_SCRIPTS = {
    "layout": """
import sys
import torch
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeConfig,
    MoEComputeSelection,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixinfer_w4a8 import (
    IxInferW4A8Backend,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.layout import (
    compute_w4a8_moe_layout,
    pack_int4,
    repack_w4a8_tn_to_nn,
    validate_nn_pack_version,
    validate_w4a8_pack_version,
)
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    pad_online_w4a8_config,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp8_to_w4a8_nn import (
    quantize_fp8_to_w4a8_nn,
)


def _unpack_int4_last_dim(packed: torch.Tensor) -> torch.Tensor:
    u = packed.to(torch.int16) & 0xFF
    low = u & 0x0F
    high = (u >> 4) & 0x0F
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    *lead, half = packed.shape
    low = low.reshape(*lead, half // 16, 16)
    high = high.reshape(*lead, half // 16, 16)
    return torch.cat([low, high], dim=-1).reshape(*lead, half * 2).to(torch.int8)


def _unpack_nn_to_nk(packed_nn: torch.Tensor) -> torch.Tensor:
    # packed_nn: [..., K, N // 2] -> [..., N, K]
    unswiz = _unpack_int4_last_dim(packed_nn)
    *lead, k, n = unswiz.shape
    t = unswiz.reshape(*lead, k // 32, 2, 16, n // 32, 2, 16)
    t = t.permute(*range(len(lead)), len(lead), len(lead) + 4, len(lead) + 2, len(lead) + 3, len(lead) + 1, len(lead) + 5)
    return t.reshape(*lead, k, n).transpose(-2, -1).contiguous()


for layout in ("TN", "NN"):
    cfg = MoEComputeConfig(
        hidden=6144,
        intermediate=256,
        local_num_experts=4,
        global_num_experts=4,
        ep_rank=0,
        activation="silu",
    )
    sel = MoEComputeSelection("ixinfer_w4a8", layout, "ivcore11")
    padded = pad_online_w4a8_config(cfg, 128, sel)
    w13, w2 = compute_w4a8_moe_layout(layout, 6144, 128, group_size=-1)
    assert padded.intermediate == w13.pad_n // 2
    assert padded.w13_k == w13.pad_k
    assert padded.w2_k == w2.pad_k
    assert padded.w2_n == w2.pad_n
    assert IxInferW4A8Backend.dimension_error(padded, layout) is None

assert validate_w4a8_pack_version(1) == 1
assert validate_w4a8_pack_version(2) == 2
validate_nn_pack_version(1)

# Exercise FP8->W4A8 NN online quantizer with non-uniform 2x2 per-block scales
torch.manual_seed(7)
w_fp8 = torch.randn(256, 256).to(torch.float8_e4m3fn)
scales = torch.tensor([[0.09, 0.31], [0.23, 0.57]], dtype=torch.float32)
packed_nn, ch_scale = quantize_fp8_to_w4a8_nn(w_fp8, scales, (128, 128))
assert packed_nn.shape == (256, 128) and packed_nn.dtype == torch.int8
assert ch_scale.shape == (1, 256) and ch_scale.dtype == torch.float32

ref_deq = (
    w_fp8.float()
    * scales.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
)
ref_s8 = ref_deq.abs().amax(dim=-1, keepdim=True) / 127.0
ref_ch_scale = (ref_s8 * 18.0).T
assert torch.allclose(ch_scale, ref_ch_scale, rtol=1e-5, atol=1e-6)
ref_q8 = torch.round(ref_deq / ref_s8).clamp(-127, 127).to(torch.int8)
ref_q4 = torch.round(ref_q8 / 18.0).clamp(-8, 7).to(torch.int8)
unpacked_q4 = _unpack_nn_to_nk(packed_nn)
assert torch.equal(unpacked_q4, ref_q4)
recon = unpacked_q4.float() * ch_scale.T
rel_err = ((recon - ref_deq).norm() / ref_deq.norm()).item()
assert rel_err < 0.20, f"quantize_fp8_to_w4a8_nn dequant rel_err too high: {rel_err}"

# Verify TN->NN bit-exact repacking for both aligned and non-aligned padded logical dims
for logical_n, logical_k in ((128, 256), (96, 200)):
    raw_q4 = torch.randint(-8, 8, (2, 128, 256), dtype=torch.int8)
    tn = pack_int4(raw_q4)
    nn_repacked = repack_w4a8_tn_to_nn(
        tn, logical_n=logical_n, logical_k=logical_k, nn_n=128, nn_k=256
    )
    assert nn_repacked.shape == (2, 256, 64) and nn_repacked.dtype == torch.int8
    unpacked_nn = _unpack_nn_to_nk(nn_repacked)
    assert torch.equal(
        unpacked_nn[:, :logical_n, :logical_k], raw_q4[:, :logical_n, :logical_k]
    )
    if logical_n < 128:
        assert torch.all(unpacked_nn[:, logical_n:, :] == 0)
    if logical_k < 256:
        assert torch.all(unpacked_nn[:, :, logical_k:] == 0)

assert not any(
    m == BLOCKED or m.startswith(BLOCKED + ".") for m in sys.modules
), "offline compressed_tensors was imported!"
""",
    "linear": """
import sys
from types import SimpleNamespace
import torch
from vllm import _custom_ops as ops
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm_iluvatar.model_executor.layers.quantization.common.load_mode import (
    bind_load_mode,
)

# Subprocess skips pytest conftest; MXFP8 Linear process_weights queries is_dummy().
bind_load_mode(object())

from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.linear import (
    IluFp8LinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.mxfp8.linear import (
    IluMxFp8ToW8A8Int8LinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.native.linear import (
    IluNativeW8A8Int8LinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
    IluW8A8Int8LinearBackend,
    is_ilu_w8a8_int8_scheme,
    supports_dynamic_int8_input,
)
from vllm_iluvatar.model_executor.layers.quantization.common.w8a8_linear import (
    IluW8A8OnlineLinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import IluFp8Config
from vllm_iluvatar.models.glm5next.mtp import _make_draft_head_w8a8
from vllm_iluvatar.models.glm_loop.attention import unquantized_linear
from vllm_iluvatar.models.glm_loop.mtp import _convert_draft_eh_proj_w8a8
from vllm_iluvatar.models.hy_v4.attention import _configure_prefill_projection

dev = torch.device("cuda")
torch.manual_seed(123)
vcfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16), additional_config={})

# 1) Online Native->W8A8 via common/w8a8_linear.py (IluW8A8Int8LinearMethod)
native_layer = torch.nn.Module()
native_method = IluNativeW8A8Int8LinearMethod()
native_layer.scheme = native_method.scheme
native_layer.input_size_per_partition = 256
native_layer.output_size_per_partition = 128
native_layer.orig_dtype = torch.bfloat16
native_layer.logical_widths = [128]
w_bf16 = torch.randn(128, 256, device=dev, dtype=torch.bfloat16) * 0.05
native_layer.weight = torch.nn.Parameter(w_bf16.clone(), requires_grad=False)
with set_current_vllm_config(vcfg):
    native_method.process_weights_after_loading(native_layer)
assert isinstance(native_layer.scheme, IluW8A8Int8LinearBackend)
assert is_ilu_w8a8_int8_scheme(native_layer.scheme)
assert supports_dynamic_int8_input(native_layer)

x = torch.randn(8, 256, device=dev, dtype=torch.bfloat16)
with set_current_vllm_config(vcfg):
    out_native = native_method.apply(native_layer, x)
ref_native = torch.nn.functional.linear(x, w_bf16)
assert out_native.shape == (8, 128) and torch.isfinite(out_native).all()
rel_err = ((out_native.float() - ref_native.float()).norm() / ref_native.float().norm()).item()
assert rel_err < 0.02, f"native W8A8 rel_err too high: {rel_err}"

# 2) Online FP8->W8A8 Linear with asymmetric 2x2 block scales + MXFP8->W8A8 Linear
if not is_ivcore30():
    fp8_cfg = IluFp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    with set_current_vllm_config(vcfg):
        fp8_method = IluFp8LinearMethod(fp8_cfg)
    assert isinstance(fp8_method.int8_scheme, IluW8A8Int8LinearBackend)
    fp8_layer = torch.nn.Module()
    fp8_layer.scheme = fp8_method.int8_scheme
    fp8_layer.input_size_per_partition = 256
    fp8_layer.output_size_per_partition = 256
    fp8_layer.orig_dtype = torch.bfloat16
    fp8_layer.logical_widths = [256]
    fp8_layer.weight_block_size = [128, 128]
    src_w = (torch.randn(256, 256, device=dev) * 0.5).to(torch.float8_e4m3fn)
    src_s = torch.tensor([[0.08, 0.32], [0.21, 0.55]], device=dev, dtype=torch.float32)
    fp8_layer.weight = torch.nn.Parameter(src_w, requires_grad=False)
    fp8_layer.weight_scale_inv = torch.nn.Parameter(src_s, requires_grad=False)
    with set_current_vllm_config(vcfg):
        fp8_method.process_weights_after_loading(fp8_layer)
        out_fp8 = fp8_method.apply(fp8_layer, x)
    ref_fp8_w = (
        src_w.float()
        * src_s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    ).to(torch.bfloat16)
    ref_fp8 = torch.nn.functional.linear(x, ref_fp8_w)
    assert out_fp8.shape == (8, 256) and torch.isfinite(out_fp8).all()
    rel_err_fp8 = ((out_fp8.float() - ref_fp8.float()).norm() / ref_fp8.float().norm()).item()
    assert rel_err_fp8 < 0.02, f"fp8->w8a8 rel_err too high: {rel_err_fp8}"

    # 2b) Online MXFP8->W8A8 Linear with varying UE8M0 block scales
    mxfp8_method = IluMxFp8ToW8A8Int8LinearMethod(quant_config=None)
    assert isinstance(mxfp8_method.scheme, IluW8A8Int8LinearBackend)
    mx_layer = torch.nn.Module()
    mx_layer.scheme = mxfp8_method.scheme
    mx_layer.input_size_per_partition = 256
    mx_layer.output_size_per_partition = 128
    mx_layer.orig_dtype = torch.bfloat16
    mx_layer.logical_widths = [128]
    mx_w = (torch.randn(128, 256, device=dev) * 0.5).to(torch.float8_e4m3fn)
    mx_e8m0 = torch.randint(124, 129, (128, 8), device=dev, dtype=torch.uint8)
    mx_layer.weight = torch.nn.Parameter(mx_w, requires_grad=False)
    mx_layer.weight_scale = torch.nn.Parameter(mx_e8m0, requires_grad=False)
    with set_current_vllm_config(vcfg):
        mxfp8_method.process_weights_after_loading(mx_layer)
        out_mx = mxfp8_method.apply(mx_layer, x)
    mx_scale_f32 = torch.pow(2.0, mx_e8m0.to(torch.float32) - 127.0)
    ref_mx_w = (mx_w.float() * mx_scale_f32.repeat_interleave(32, dim=1)).to(torch.bfloat16)
    ref_mx = torch.nn.functional.linear(x, ref_mx_w)
    assert out_mx.shape == (8, 128) and torch.isfinite(out_mx).all()
    rel_err_mx = ((out_mx.float() - ref_mx.float()).norm() / ref_mx.float().norm()).item()
    assert rel_err_mx < 0.02, f"mxfp8->w8a8 rel_err too high: {rel_err_mx}"

    # HY4 must initialize BF16 and online projections without the offline package.
    shape = (6144, 16384)
    proj = SimpleNamespace(
        tp_size=1, weight=torch.empty(shape, dtype=torch.bfloat16, device="meta"),
        quant_method=UnquantizedLinearMethod(),
    )
    _configure_prefill_projection(None, shape)
    _configure_prefill_projection(proj, shape)
    proj.quant_method = IluNativeW8A8Int8LinearMethod()
    proj.scheme = proj.quant_method.scheme
    _configure_prefill_projection(proj, shape)
    assert proj.scheme._choose_format(*shape) == "TN"

    # The outer Linear method must forward the prequantized tuple unchanged.
    q, scale, _ = ops.scaled_int8_quant(x, None, None, symmetric=True)
    for method, layer, expected in (
        (native_method, native_layer, out_native),
        (fp8_method, fp8_layer, out_fp8),
        (mxfp8_method, mx_layer, out_mx),
    ):
        with set_current_vllm_config(vcfg):
            actual = method.apply(layer, (q, scale, x.dtype))
        assert torch.equal(actual, expected)

# 3) GLM-5.4 MTP eh_proj online W8A8 conversion + fused prequant tuple path
class _FakeEhProj(torch.nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn((hidden, 2 * hidden), device=dev, dtype=torch.bfloat16) * 0.02,
            requires_grad=False,
        )
        self.bias = None
        self.return_bias = False
        self.quant_method = UnquantizedLinearMethod()

    def forward(self, inp):
        return self.quant_method.apply(self, inp, self.bias)

hidden = 256
eh_proj = _FakeEhProj(hidden)
ref_eh_w = eh_proj.weight.detach().clone()
with set_current_vllm_config(vcfg):
    assert _convert_draft_eh_proj_w8a8(eh_proj) is True
assert _convert_draft_eh_proj_w8a8(eh_proj) is False
assert eh_proj.weight.dtype == torch.int8
assert supports_dynamic_int8_input(eh_proj)

eh_bf16 = torch.randn(6, 2 * hidden, device=dev, dtype=torch.bfloat16)
eh_q, eh_s, _ = ops.scaled_int8_quant(eh_bf16.contiguous(), None, None, symmetric=True)
with set_current_vllm_config(vcfg):
    out_eh_bf16 = unquantized_linear(eh_proj, eh_bf16)
    out_eh_preq = unquantized_linear(eh_proj, (eh_q, eh_s, torch.bfloat16))
ref_eh = torch.nn.functional.linear(eh_bf16, ref_eh_w)
assert torch.equal(out_eh_bf16, out_eh_preq)
rel_err_eh = ((out_eh_preq.float() - ref_eh.float()).norm() / ref_eh.float().norm()).item()
assert rel_err_eh < 0.02, f"eh_proj W8A8 rel_err too high: {rel_err_eh}"

# 4) Draft lm_head online W8A8 conversion (IluW8A8OnlineLinearMethod) + FP32 ref check
head_src = torch.nn.Module()
head_src.weight = torch.nn.Parameter(
    torch.randn(512, 256, device=dev, dtype=torch.bfloat16) * 0.02,
    requires_grad=False,
)
head_src.quant_method = UnquantizedLinearMethod()
with set_current_vllm_config(vcfg):
    draft_head = _make_draft_head_w8a8(head_src)
assert isinstance(draft_head.quant_method, IluW8A8OnlineLinearMethod)
assert head_src.weight.dtype == torch.bfloat16
assert draft_head.weight.dtype == torch.int8
with set_current_vllm_config(vcfg):
    out_head = draft_head.quant_method.apply(draft_head, x)
ref_head = torch.nn.functional.linear(x, head_src.weight)
assert out_head.shape == (8, 512) and torch.isfinite(out_head).all()
rel_err_head = ((out_head.float() - ref_head.float()).norm() / ref_head.float().norm()).item()
assert rel_err_head < 0.02, f"draft lm_head W8A8 rel_err too high: {rel_err_head}"

assert not any(
    m == BLOCKED or m.startswith(BLOCKED + ".") for m in sys.modules
), "offline compressed_tensors was imported!"
""",
    "compute": """
import sys
import torch
import torch.nn.functional as F
from vllm_iluvatar.ilu_util.arch import cuda_arch
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeConfig,
    MoEComputeSelection,
    MoEWeights,
    make_moe_compute,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.layout import (
    pack_int4,
)
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    pad_online_w4a8_config,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.fp8_to_w4a8_nn import (
    quantize_fp8_to_w4a8_nn,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.mxfp4_to_w4a8_nn import (
    quantize_mxfp4_to_w4a8_nn,
)


def _unpack_int4_last_dim(packed: torch.Tensor) -> torch.Tensor:
    u = packed.to(torch.int16) & 0xFF
    low = u & 0x0F
    high = (u >> 4) & 0x0F
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    *lead, half = packed.shape
    low = low.reshape(*lead, half // 16, 16)
    high = high.reshape(*lead, half // 16, 16)
    return torch.cat([low, high], dim=-1).reshape(*lead, half * 2).to(torch.int8)


def _unpack_nn_to_nk(packed_nn: torch.Tensor) -> torch.Tensor:
    unswiz = _unpack_int4_last_dim(packed_nn)
    *lead, k, n = unswiz.shape
    t = unswiz.reshape(*lead, k // 32, 2, 16, n // 32, 2, 16)
    t = t.permute(*range(len(lead)), len(lead), len(lead) + 4, len(lead) + 2, len(lead) + 3, len(lead) + 1, len(lead) + 5)
    return t.reshape(*lead, k, n).transpose(-2, -1).contiguous()


def _quantize_fp8_to_w4a8_v2(
    w_fp8: torch.Tensor, b_scale: torch.Tensor, layout: str
) -> tuple[torch.Tensor, torch.Tensor]:
    # Returns (packed_weight, v2_scale) where v2 kernel applies code_multiplier=18.
    experts, n, k = w_fp8.shape
    if layout == "NN":
        ws, ss = [], []
        for e in range(experts):
            q_nn, ch_s = quantize_fp8_to_w4a8_nn(w_fp8[e], b_scale[e], (128, 128))
            ws.append(q_nn)
            ss.append(ch_s / 18.0)
        return torch.stack(ws, dim=0), torch.stack(ss, dim=0)
    # TN layout: same FP8->INT8->INT4 math packed along K with scale shape [E, N, 1]
    deq = w_fp8.float() * b_scale.repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
    scale = deq.abs().amax(dim=-1, keepdim=True) / 127.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q8 = torch.round(deq / scale).clamp(-127, 127).to(torch.int8)
    q4 = torch.round(q8 / 18.0).clamp(-8, 7).to(torch.int8)
    return pack_int4(q4), scale.transpose(-2, -1).contiguous()


arch = cuda_arch()
dev = torch.device("cuda")
layouts = ("NN", "TN") if arch == "ivcore11" else ("TN",)
torch.manual_seed(42)

# Non-uniform block-FP8 weights feeding IxInferW4A8Backend
num_experts, hidden, inter = 4, 512, 512
fp8_w13 = (torch.randn(num_experts, 2 * inter, hidden, device=dev) * 0.5).to(torch.float8_e4m3fn)
fp8_s13 = torch.rand(num_experts, (2 * inter) // 128, hidden // 128, device=dev, dtype=torch.float32) * 0.25 + 0.05
fp8_w2 = (torch.randn(num_experts, hidden, inter, device=dev) * 0.5).to(torch.float8_e4m3fn)
fp8_s2 = torch.rand(num_experts, hidden // 128, inter // 128, device=dev, dtype=torch.float32) * 0.25 + 0.05

# Varying per-token INT8 activations & mixed counts (full, empty, partial, full)
x_q = torch.randint(-64, 65, (num_experts, 2, hidden), device=dev, dtype=torch.int8)
x_s = torch.rand((num_experts, 2), device=dev, dtype=torch.float32) * 0.03 + 0.005
counts_list = [2, 0, 1, 2]
counts = torch.tensor(counts_list, device=dev, dtype=torch.int32)

for layout in layouts:
    sel = MoEComputeSelection("ixinfer_w4a8", layout, arch)
    base_cfg = MoEComputeConfig(
        hidden=hidden,
        intermediate=inter,
        local_num_experts=num_experts,
        global_num_experts=num_experts,
        ep_rank=0,
        activation="silu",
    )
    cfg = pad_online_w4a8_config(base_cfg, inter, sel)
    compute = make_moe_compute(cfg, sel)
    spec = compute.weight_spec
    w13_w, w13_s = _quantize_fp8_to_w4a8_v2(fp8_w13, fp8_s13, layout)
    w2_w, w2_s = _quantize_fp8_to_w4a8_v2(fp8_w2, fp8_s2, layout)
    weights = MoEWeights(spec, w13_w, w13_s, w2_w, w2_s)
    compute.validate_weights(weights)

    out = torch.zeros((num_experts, 2, hidden), device=dev, dtype=torch.bfloat16)
    ws = compute.workspace_spec(num_experts * 2, torch.bfloat16, batched=True).allocate(dev)
    compute.run_batched(x_q, weights, x_s, counts, output=out, workspace=ws)
    assert out.shape == (num_experts, 2, hidden) and out.dtype == torch.bfloat16

    # Independent FP32 reference from unpacked INT4 weights and per-token INT8 inputs
    if layout == "NN":
        q13 = _unpack_nn_to_nk(w13_w).float()
        s13 = w13_s.transpose(-2, -1)
        q2 = _unpack_nn_to_nk(w2_w).float()
        s2 = w2_s.transpose(-2, -1)
    else:
        q13 = _unpack_int4_last_dim(w13_w).float()
        s13 = w13_s.transpose(-2, -1)
        q2 = _unpack_int4_last_dim(w2_w).float()
        s2 = w2_s.transpose(-2, -1)

    w13_deq = q13 * float(spec.code_multiplier) * s13
    w2_deq = q2 * float(spec.code_multiplier) * s2
    x_fp32 = x_q.float() * x_s.unsqueeze(-1)
    for e, c in enumerate(counts_list):
        if c == 0:
            continue
        fc1 = F.linear(x_fp32[e, :c], w13_deq[e])
        mid = F.silu(fc1[:, :inter]) * fc1[:, inter:]
        ref_e = F.linear(mid, w2_deq[e])
        act_e = out[e, :c].float()
        assert torch.isfinite(act_e).all()
        assert act_e.norm().item() > 0
        rel_err = ((act_e - ref_e).norm() / ref_e.norm()).item()
        assert rel_err < 0.05, (
            f"layout={layout} expert={e} count={c} rel_err too high: {rel_err}"
        )

# Verify online MXFP4->W4A8 NN quantizer on GPU with varying UE8M0 block scales
mx_w = torch.randint(0, 256, (128, 128), device=dev, dtype=torch.uint8)
mx_s = torch.randint(124, 130, (128, 8), device=dev, dtype=torch.uint8)
q_mx, s_mx = quantize_mxfp4_to_w4a8_nn(mx_w, mx_s)
assert q_mx.shape == (256, 64) and q_mx.dtype == torch.int8
assert s_mx.shape == (1, 128) and torch.isfinite(s_mx).all()

# Independent FP32 MXFP4 E2M1 + UE8M0 dequantization reference
lut = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    device=dev,
    dtype=torch.float32,
)
lo = lut[(mx_w & 0x0F).to(torch.long)]
hi = lut[((mx_w >> 4) & 0x0F).to(torch.long)]
fp4_vals = torch.stack([lo, hi], dim=-1).reshape(128, 256)
ue8m0_scales = torch.pow(2.0, mx_s.to(torch.float32) - 127.0).repeat_interleave(32, dim=1)
mx_deq_ref = fp4_vals * ue8m0_scales
ref_mx_s8 = mx_deq_ref.abs().amax(dim=-1, keepdim=True) / 127.0
ref_mx_ch_scale = (ref_mx_s8 * 18.0).T
assert torch.allclose(s_mx, ref_mx_ch_scale, rtol=1e-5, atol=1e-6)
ref_mx_q8 = torch.round(mx_deq_ref / ref_mx_s8).clamp(-127, 127).to(torch.int8)
ref_mx_q4 = torch.round(ref_mx_q8 / 18.0).clamp(-8, 7).to(torch.int8)
unpacked_mx_q4 = _unpack_nn_to_nk(q_mx)
assert torch.equal(unpacked_mx_q4, ref_mx_q4)
unpacked_mx = unpacked_mx_q4.float() * s_mx.T
rel_err_mx_w4 = ((unpacked_mx - mx_deq_ref).norm() / mx_deq_ref.norm()).item()
assert rel_err_mx_w4 < 0.20, f"quantize_mxfp4_to_w4a8_nn rel_err too high: {rel_err_mx_w4}"

assert not any(
    m == BLOCKED or m.startswith(BLOCKED + ".") for m in sys.modules
), "offline compressed_tensors was imported!"
""",
}


_CUDA_BLOCKED_SCRIPTS = frozenset({"linear", "compute"})
_BLOCKED_SCRIPT_BY_TEST = {
    "test_online_w4a8_moe_layout_without_compressed_tensors": "layout",
    "test_online_linear_and_glm_loop_mtp_without_compressed_tensors": "linear",
    "test_online_w4a8_moe_compute_and_quantizers_without_compressed_tensors": "compute",
}


@pytest.fixture(scope="module")
def _blocked_subprocess_results(request):
    """Run selected applicable blocked-import subprocess checks concurrently."""
    selected = {
        _BLOCKED_SCRIPT_BY_TEST[name]
        for item in request.session.items
        if getattr(item, "module", None) is request.module
        and (name := getattr(item, "originalname", None)) in _BLOCKED_SCRIPT_BY_TEST
    }
    cuda_available = torch.cuda.is_available()
    scripts = {
        name: script
        for name, script in _BLOCKED_SCRIPTS.items()
        if name in selected and (cuda_available or name not in _CUDA_BLOCKED_SCRIPTS)
    }
    if not scripts:
        yield {}
        return
    with ThreadPoolExecutor(max_workers=len(scripts)) as pool:
        futs = {
            name: pool.submit(_run_with_blocked_compressed_tensors, script)
            for name, script in scripts.items()
        }
        yield futs


def test_online_w4a8_moe_layout_without_compressed_tensors(
    _blocked_subprocess_results,
):
    """Online W4A8 layout, quantizer, and TN->NN repacker work with offline compressed_tensors blocked."""
    _blocked_subprocess_results["layout"].result()


@requires_cuda
def test_online_linear_and_glm_loop_mtp_without_compressed_tensors(
    _blocked_subprocess_results,
):
    """Online W8A8 Linear and GLM-5.4 MTP work with offline compressed_tensors blocked."""
    _blocked_subprocess_results["linear"].result()


@requires_cuda
def test_online_w4a8_moe_compute_and_quantizers_without_compressed_tensors(
    _blocked_subprocess_results,
):
    """Online W4A8 MoE quantizers and backend compute work with offline compressed_tensors blocked."""
    _blocked_subprocess_results["compute"].result()


@requires_cuda
@pytest.mark.parametrize(
    "n,k,gemm_mode,with_bias,input_rank",
    [
        # Auto NN (aligned 64x64)
        (128, 256, "NORMAL", False, 2),
        # Auto TN with padding (non-64 aligned N and K) + bias
        (100, 160, "NORMAL", True, 2),
        # PERF-table entry on ivcore11 (GLM-5.4 shape: (256, 6144))
        (256, 6144, "PERF", False, 2),
        # 3D rank input fallback/reshape parity
        (128, 256, "PERF", True, 3),
    ],
)
def test_w8a8_linear_online_offline_dual_path_equivalence(
    cuda_device, n, k, gemm_mode, with_bias, input_rank
):
    """Online shared ``IluW8A8Int8LinearBackend`` and offline ``IluCompressedTensorsW8A8Int8``
    must produce bit-identical layout, repacked weights, kernel dispatch, and outputs."""
    from vllm import _custom_ops as ops

    from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
        IluW8A8Int8LinearBackend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes.ilu_compressed_tensors_w8a8_int8 import (  # noqa: E501
        IluCompressedTensorsW8A8Int8,
    )

    params = {
        "gemm_format": "TN",
        "mixed_strategy": "CHANNEL",
        "gemm_mode": gemm_mode,
    }
    online = IluW8A8Int8LinearBackend(
        strategy="channel",
        is_static_input_scheme=False,
        input_symmetric=True,
        ilu_params=params,
    )
    offline = IluCompressedTensorsW8A8Int8(
        strategy="channel",
        is_static_input_scheme=False,
        input_symmetric=True,
        ilu_params=params,
    )
    assert isinstance(offline, IluW8A8Int8LinearBackend)

    torch.manual_seed(99)
    qweight = torch.randint(-127, 128, (n, k), device=cuda_device, dtype=torch.int8)
    w_scale = (
        torch.rand((n, 1), device=cuda_device, dtype=torch.float32) * 0.05
    ) + 1e-3
    bias = (
        torch.randn(n, device=cuda_device, dtype=torch.bfloat16) * 0.1
        if with_bias
        else None
    )

    def _make_layer():
        layer = torch.nn.Module()
        layer.logical_widths = [n]
        layer.register_parameter(
            "weight", torch.nn.Parameter(qweight.clone(), requires_grad=False)
        )
        layer.register_parameter(
            "weight_scale", torch.nn.Parameter(w_scale.clone(), requires_grad=False)
        )
        layer.input_scale = None
        layer.input_zero_point = None
        layer.azp_adj = None
        if bias is not None:
            layer.register_parameter(
                "bias", torch.nn.Parameter(bias.clone(), requires_grad=False)
            )
        else:
            layer.bias = None
        return layer

    layer_on = _make_layer()
    layer_off = _make_layer()
    online.process_weights_after_loading(layer_on)
    offline.process_weights_after_loading(layer_off)

    # Identical layout, padding, PERF dispatch, and repacked tensors
    assert online.format == offline.format
    assert online.gemm_info.pad_k == offline.gemm_info.pad_k
    assert online.gemm_info.pad_n == offline.gemm_info.pad_n
    for m in (1, 4, 16, 32, 65):
        assert online._get_perf_func(n, k, m) is offline._get_perf_func(n, k, m)
    assert torch.equal(layer_on.weight, layer_off.weight)
    assert torch.equal(layer_on.weight_scale, layer_off.weight_scale)

    # Identical forward outputs on BF16 tensor input
    x_shape = (2, 3, k) if input_rank == 3 else (6, k)
    x = torch.randn(x_shape, device=cuda_device, dtype=torch.bfloat16)
    out_on = online.apply_weights(layer_on, x, layer_on.bias)
    out_off = offline.apply_weights(layer_off, x, layer_off.bias)
    assert torch.equal(out_on, out_off)

    # Identical forward outputs on prequantized (x_q, x_s, dtype) tuple input
    x_q, x_s, _ = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
    out_on_pq = online.apply_weights(layer_on, (x_q, x_s, x.dtype), layer_on.bias)
    out_off_pq = offline.apply_weights(layer_off, (x_q, x_s, x.dtype), layer_off.bias)
    assert torch.equal(out_on_pq, out_off_pq)
    assert torch.equal(out_on, out_on_pq)


def test_w8a8_linear_error_and_capability_parity(monkeypatch):
    """Online and offline schemes share identical validation errors and capability checks."""
    from vllm_iluvatar.ilu_util import arch
    from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner import (
        IluMoERunner,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
        IluW8A8Int8LinearBackend,
        is_ilu_w8a8_int8_scheme,
        supports_dynamic_int8_input,
    )
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes.ilu_compressed_tensors_w8a8_int8 import (  # noqa: E501
        IluCompressedTensorsW8A8Int8,
    )
    from vllm_iluvatar.models.deepseek_v41.query_quant import can_fuse_query_quant
    from vllm_iluvatar.models.glm_moe_dsa.fp8_model import _consumes_int8_tuple

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")

    for cls in (IluW8A8Int8LinearBackend, IluCompressedTensorsW8A8Int8):
        with pytest.raises(ValueError, match="channel-wise"):
            cls(
                strategy="tensor",
                is_static_input_scheme=False,
                input_symmetric=True,
                ilu_params={
                    "gemm_format": "TN",
                    "mixed_strategy": "TENSOR",
                    "gemm_mode": "PERF",
                },
            )
        with pytest.raises(AssertionError, match="Invalid format"):
            cls(
                strategy="channel",
                is_static_input_scheme=False,
                input_symmetric=True,
                ilu_params={
                    "gemm_format": "NT",
                    "mixed_strategy": "CHANNEL",
                    "gemm_mode": "PERF",
                },
            )

    params = {
        "gemm_format": "TN",
        "mixed_strategy": "CHANNEL",
        "gemm_mode": "PERF",
    }
    for static, sym, expected in (
        (False, True, True),
        (True, True, False),
        (False, False, False),
    ):
        on = IluW8A8Int8LinearBackend("channel", static, sym, params)
        off = IluCompressedTensorsW8A8Int8("channel", static, sym, params)
        assert is_ilu_w8a8_int8_scheme(on) is True
        assert is_ilu_w8a8_int8_scheme(off) is True
        assert supports_dynamic_int8_input(on) is expected
        assert supports_dynamic_int8_input(off) is expected

        lin_on = SimpleNamespace(scheme=on)
        lin_off = SimpleNamespace(scheme=off)
        assert can_fuse_query_quant([lin_on], 1024, 512) is expected
        assert can_fuse_query_quant([lin_off], 1024, 512) is expected
        assert _consumes_int8_tuple(lin_on) is True
        assert _consumes_int8_tuple(lin_off) is True

        for lin in (lin_on, lin_off):
            runner = object.__new__(IluMoERunner)
            runner.routed_input_transform = None
            runner._shared_experts = SimpleNamespace(
                _layer=SimpleNamespace(gate_up_proj=lin)
            )
            assert runner._shared_can_reuse_routed_quant() is expected
            runner._shared_experts = SimpleNamespace(
                _layer=SimpleNamespace(gate_up_proj=lin, expert_gate=object())
            )
            assert runner._shared_can_reuse_routed_quant() is False


def test_w4a8_layout_single_source_of_truth():
    """Offline compressed_tensors re-exports must alias the independent shared backend."""
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8 import (
        layout as shared_layout,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import (
        gemm_info as shared_gemm_info,
    )
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors import (
        ilu_utils as offline_utils,
    )
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        ilu_w4a8_layout as offline_w4a8_layout,
    )

    assert offline_utils.W4A8GroupGemmInfo is shared_gemm_info.W4A8GroupGemmInfo
    assert shared_layout.W4A8GroupGemmInfo is shared_gemm_info.W4A8GroupGemmInfo
    assert offline_utils.W8A8GemmInfo is shared_gemm_info.W8A8GemmInfo
    assert (
        offline_w4a8_layout.repack_w4a8_tn_to_nn is shared_layout.repack_w4a8_tn_to_nn
    )


def test_w4a8_shared_base_single_source_of_truth():
    """Online and offline W4A8 MoE methods/experts must share canonical base methods."""
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.base import (
        IluMoEStandardExpertsW4A8Base,
        IluW4A8MoEBaseMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_experts import (
        IluMoEStandardExpertsW4A8NN,
    )
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.ilu_compressed_tensors_moe_w4a8_int8 import (  # noqa: E501
        IluCompressedTensorsW4A8Int8MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.ilu_moe_standard_experts_w4a8 import (  # noqa: E501
        IluMoEStandardExpertsW4A8,
    )

    for method_name in (
        "get_fused_moe_quant_config",
        "_valid_extra_residual",
        "_halves_to_interleaved",
        "_activation_and_quant",
    ):
        assert getattr(IluCompressedTensorsW4A8Int8MoEMethod, method_name) is getattr(
            IluW4A8MoEBaseMethod, method_name
        )

    for cls in (IluMoEStandardExpertsW4A8NN, IluMoEStandardExpertsW4A8):
        assert issubclass(cls, IluMoEStandardExpertsW4A8Base)
        assert cls.moe_problem_size is IluMoEStandardExpertsW4A8Base.moe_problem_size
        assert (
            cls._activation_and_quant
            is IluMoEStandardExpertsW4A8Base._activation_and_quant
        )


@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize("decode", [False, True])
def test_ixinfer_w4a8_plain_swiglu_dispatch(monkeypatch, limit, decode):
    """Unclamped SwiGLU (limit=None) must use activation_dynamic_scaled_int8;
    explicit limit must preserve swiglu_limit_dynamic_scaled_int8."""
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixinfer_w4a8 as mod,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEComputeSelection,
    )

    called: dict[str, object] = {}

    def _record(name):
        def _fn(**kw):
            called["op"] = name
            called["kw"] = kw
            return kw

        return _fn

    monkeypatch.setattr(
        mod.ops, "activation_dynamic_scaled_int8", _record("activation")
    )
    monkeypatch.setattr(
        mod.ops, "swiglu_limit_dynamic_scaled_int8", _record("swiglu_limit")
    )
    cfg = MoEComputeConfig(
        hidden=256,
        intermediate=256,
        local_num_experts=2,
        global_num_experts=2,
        activation="silu",
        limit=limit,
    )
    backend = mod.IxInferW4A8Backend(
        cfg, MoEComputeSelection("ixinfer_w4a8", "TN", "ivcore11")
    )
    inter, order = object(), object()
    backend._activation_quant(inter, order, decode, None)
    if limit is None:
        assert called["op"] == "activation"
        assert called["kw"]["act_type"] == "swiglu"
    else:
        assert called["op"] == "swiglu_limit"
        assert called["kw"]["limit"] == 10.0


@requires_cuda
@pytest.mark.parametrize("layout", ["TN", "NN"])
@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize(
    "mode,num_tokens", [("prefill", 17), ("decode", 1), ("decode", 4)]
)
def test_w4a8_moe_online_offline_prefill_decode_bit_exact_parity(
    monkeypatch, cuda_device, layout, limit, mode, num_tokens
):
    """Same-weight online IxInferW4A8Backend and offline IluCompressedTensorsW4A8Int8MoEMethod
    must produce bit-identical Prefill and Decode outputs for both limit=None and explicit limit."""
    from vllm.model_executor.layers.fused_moe import MoEActivation

    from vllm_iluvatar.ilu_util.arch import cuda_arch
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixinfer_w4a8 as ixinfer_mod,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeConfig,
        MoEComputeSelection,
        MoEWeights,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.layout import (
        compute_w4a8_moe_layout,
    )
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        ilu_compressed_tensors_moe_w4a8_int8 as offline_mod,
    )

    arch = cuda_arch()
    if layout not in ixinfer_mod.IxInferW4A8Backend.supported_layouts.get(arch, ()):
        pytest.skip(f"IxInferW4A8Backend does not support layout={layout} on {arch}")

    hidden, inter, num_experts, top_k = 256, 256, 2, 2
    torch.manual_seed(2026)
    x = torch.randn(num_tokens, hidden, device=cuda_device, dtype=torch.bfloat16) * 0.5
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, top_k), device=cuda_device, dtype=torch.int32
    )
    topk_w = torch.softmax(
        torch.randn(num_tokens, top_k, device=cuda_device, dtype=torch.float32), dim=-1
    )

    cfg = MoEComputeConfig(
        hidden=hidden,
        intermediate=inter,
        local_num_experts=num_experts,
        global_num_experts=num_experts,
        ep_rank=0,
        activation="silu",
        limit=limit,
    )
    sel = MoEComputeSelection("ixinfer_w4a8", layout, arch)
    online = ixinfer_mod.IxInferW4A8Backend(cfg, sel)
    spec = online.weight_spec
    w13_shape, w13_s_shape = spec.shapes(num_experts, 2 * inter, hidden)
    w2_shape, w2_s_shape = spec.shapes(num_experts, hidden, inter)

    w13 = torch.randint(-128, 128, w13_shape, device=cuda_device, dtype=torch.int8)
    w13_s = (
        torch.rand(w13_s_shape, device=cuda_device, dtype=torch.float32) * 0.01 + 0.002
    )
    w2 = torch.randint(-128, 128, w2_shape, device=cuda_device, dtype=torch.int8)
    w2_s = (
        torch.rand(w2_s_shape, device=cuda_device, dtype=torch.float32) * 0.01 + 0.002
    )
    weights = MoEWeights(spec, w13, w13_s, w2, w2_s)

    if mode == "decode":
        ctx = SimpleNamespace(
            dp_metadata=SimpleNamespace(all_ranks_decode_only=True),
            attn_metadata={
                "layer0": SimpleNamespace(
                    num_prefills=0,
                    num_decodes=num_tokens,
                    num_prefill_tokens=0,
                    num_decode_tokens=num_tokens,
                )
            },
        )
    else:
        ctx = SimpleNamespace(
            dp_metadata=SimpleNamespace(all_ranks_decode_only=False),
            attn_metadata={
                "layer0": SimpleNamespace(
                    num_prefills=1,
                    num_decodes=0,
                    num_prefill_tokens=num_tokens,
                    num_decode_tokens=0,
                )
            },
        )
    monkeypatch.setattr(ixinfer_mod, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(offline_mod, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(
        offline_mod.envs, "VLLM_ILU_MOE_W4A8_FUSE_W13_SWIGLU", False, raising=False
    )

    ws = online.workspace_spec(topk_ids.numel(), torch.bfloat16).allocate(cuda_device)
    out_online = online.run_standard(x, weights, topk_w, topk_ids, None, workspace=ws)

    offline = object.__new__(offline_mod.IluCompressedTensorsW4A8Int8MoEMethod)
    offline.gemm_format = layout
    offline.version = 2
    offline.group_size = -1
    offline.decode_group_gemm = False
    offline._interleave_buf = None
    offline.gemm1_info, offline.gemm2_info = compute_w4a8_moe_layout(
        layout, hidden, inter, group_size=-1
    )
    layer = SimpleNamespace(
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        top_k=top_k,
        expert_map=None,
        activation=MoEActivation.SILU,
        swiglu_limit=limit,
        w13_weight=w13,
        w13_weight_scale=w13_s,
        w2_weight=w2,
        w2_weight_scale=w2_s,
        w13_i8_weight_scale=None,
        w2_i8_weight_scale=None,
        w13_i8_weight_zero=None,
        w2_i8_weight_zero=None,
        w13_bias=None,
        w2_bias=None,
        w13_input_scale=None,
        w2_input_scale=None,
        moe_config=SimpleNamespace(ep_rank=0, ep_size=1, output_scale=1.0),
    )
    out_offline = offline.apply(layer, x, topk_w, topk_ids, None, None)

    assert torch.equal(out_online, out_offline), (
        f"Online vs offline W4A8 MoE mismatch for layout={layout}, limit={limit}, "
        f"mode={mode}, M={num_tokens}: max_abs="
        f"{(out_online.float() - out_offline.float()).abs().max().item()}"
    )
