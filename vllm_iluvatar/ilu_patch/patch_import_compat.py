# SPDX-License-Identifier: Apache-2.0
"""
Iluvatar early compat shims.

These are corex/torch-environment compat shims (NOT vLLM logic) that must run
before any deep ``import vllm`` touches them.  They are applied via two paths:

  1. Main process: ``vllm_iluvatar.register_platform()`` calls ``apply()``
     directly (at ``current_platform`` first access, before parallel_state is
     imported) and sets ``VLLM_ILUVATAR_ENABLE_STARTUP_PATCH=1`` so children
     inherit it.
  2. Spawned worker subprocess: the installed ``vllm_iluvatar.pth`` runs at
     interpreter startup; it is inert unless the env above is set, so it only
     fires for vLLM worker processes (never for unrelated ``python`` calls).

Shims (no-ops on stock CUDA torch):
  1. ``_patch_torch`` — **WILL REMOVE** (already empty). Older CoreX drops
     needed attribute stand-ins (``torch.accelerator``, GraphPickler.Options,
     inductor ``alignment_asserts``, functorch autograd-cache keys). Latest
     Torch 2.13.0+corex ships them natively; keep the empty hook only until
     we delete the call site. Re-fill only if a CoreX drop regresses.
  1b. ``_patch_stream_tls`` — **latest** CoreX: ``StreamContext`` calls
     ``torch_iluvatar.set_stream`` and skips vLLM's ``torch.cuda.set_stream``
     TLS patch, so CUDAGraph capture can see the default stream. Lives here
     with the other Torch/CoreX shims (not a separate general_plugins file).
  2. ``_ensure_symm_mem_ops_registered`` — CoreX can leave ``torch.ops.symm_mem``
     half-loaded (e.g. ``one_shot_all_reduce`` present, ``_low_contention_*``
     missing). Early-import ``torch.distributed._symmetric_memory`` so Inductor
     ``register_symm_mem_lowerings`` does not AttributeError.
  3. symmetric-memory guard — if the real module is still missing ``empty``,
     pre-inject a stub and force-disable via ``VLLM_ALLREDUCE_USE_SYMM_MEM=0``.
  4. torch.ops._C compile-only quant schemas — compilation fusion modules bind
     several FP8 quant op overloads at import time. Register missing schemas as
     real dispatcher ops so FX matchers can import even when CoreX does not ship
     these CUDA kernels.
  5. MiniMax-M3 NVIDIA model entry points — importing
     ``vllm.models.minimax_m3.common`` first executes the parent package, whose
     CUDA branch imports the NVIDIA model and MTP implementations. Provide
     import-only stand-ins for those entry points so Iluvatar code can import
     the hardware-neutral ``common`` package directly.

**WILL REMOVE** (already dropped on Triton 3.6.0+corex; native APIs present):
Gluon (``triton.experimental.gluon`` / ``language.core._aggregate``) and
``tl.mul`` / ``make_tensor_descriptor`` / ``reduce_or`` stand-ins. Do not
reintroduce; delete leftover comments/call sites when cleaning old Torch
compat.

Then installs module *stand-in* shims (``_install_import_shims`` ->
``import_shims.install_all``): whole community modules that would otherwise be
imported at *import time* and fail on corex are replaced in ``sys.modules`` with
ixformer-backed equivalents (e.g. ``vllm.vllm_flash_attn``, imported by the
community fa_utils ``is_cuda()`` branch since IluPlatform is cuda-like).  Each
stand-in mirrors the upstream module name under ``import_shims/``.

Finally registers post-import splat hooks (``_register_import_hooks`` ->
``patch_custom_ops``): ILU overrides for community modules whose functions
are called at *import time* (e.g. ``vllm._custom_ops`` used by ``w8a8_utils``
while it is imported in a spawned worker).  Registration is cheap — the target
modules are not imported here.

Env injection (``ilu_envs.apply()``) is intentionally NOT done here; it needs
``vllm.envs`` and is handled by ``register_platform()`` instead.
"""

import logging
import os
import sys
import types

_applied = False
_torch_c_schema_libraries: list[object] = []

_TORCH_C_COMPILE_SCHEMA_OPS = {
    "static_scaled_fp8_quant": (
        "static_scaled_fp8_quant(Tensor! result, Tensor input, Tensor scale, "
        "int[]? group_shape=None) -> ()"
    ),
    "dynamic_scaled_fp8_quant": (
        "dynamic_scaled_fp8_quant(Tensor! result, Tensor input, Tensor! scale) -> ()"
    ),
    "dynamic_per_token_scaled_fp8_quant": (
        "dynamic_per_token_scaled_fp8_quant(Tensor! result, Tensor input, "
        "Tensor! scale, Tensor? scale_ub) -> ()"
    ),
    "rms_norm_static_fp8_quant": (
        "rms_norm_static_fp8_quant(Tensor! result, Tensor input, Tensor weight, "
        "Tensor scale, float epsilon) -> ()"
    ),
    "fused_add_rms_norm": (
        "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, "
        "float epsilon) -> ()"
    ),
    "fused_add_rms_norm_static_fp8_quant": (
        "fused_add_rms_norm_static_fp8_quant(Tensor! result, Tensor input, "
        "Tensor! residual, Tensor weight, Tensor scale, float epsilon) -> ()"
    ),
    "rms_norm_dynamic_per_token_quant": (
        "rms_norm_dynamic_per_token_quant(Tensor! result, Tensor input, "
        "Tensor weight, Tensor! scale, float epsilon, Tensor? scale_ub, "
        "Tensor!? residual) -> ()"
    ),
    "rms_norm_per_block_quant": (
        "rms_norm_per_block_quant(Tensor! result, Tensor input, Tensor weight, "
        "Tensor! scale, float epsilon, Tensor? scale_ub, Tensor!? residual, "
        "int group_size, bool is_scale_transposed) -> ()"
    ),
    "fused_qk_norm_rope": (
        "fused_qk_norm_rope(Tensor! qkv, int num_heads_q, int num_heads_k, "
        "int num_heads_v, int head_dim, float eps, Tensor q_weight, "
        "Tensor k_weight, Tensor cos_sin_cache, bool is_neox, "
        "Tensor position_ids, int forced_token_heads_per_warp=-1) -> ()"
    ),
    "scaled_fp4_quant": (
        "scaled_fp4_quant(Tensor input, Tensor input_scale, "
        "bool is_sf_swizzled_layout) -> (Tensor, Tensor)"
    ),
    "scaled_fp4_quant.out": (
        "scaled_fp4_quant.out(Tensor input, Tensor input_scale, "
        "bool is_sf_swizzled_layout, *, Tensor(a!) output, "
        "Tensor(b!) output_scale) -> ()"
    ),
    "silu_and_mul_quant": (
        "silu_and_mul_quant(Tensor! result, Tensor input, Tensor scale) -> ()"
    ),
    "silu_and_mul": "silu_and_mul(Tensor! result, Tensor input) -> ()",
    "silu_and_mul_nvfp4_quant": (
        "silu_and_mul_nvfp4_quant(Tensor! result, Tensor! result_block_scale, "
        "Tensor input, Tensor input_global_scale) -> ()"
    ),
    "silu_and_mul_per_block_quant": (
        "silu_and_mul_per_block_quant(Tensor! out, Tensor input, Tensor! scales, "
        "int group_size, Tensor? scale_ub=None, "
        "bool is_scale_transposed=False) -> ()"
    ),
}


def _has_torch_c_op(torch_ops_c: object, name: str) -> bool:
    base_name, sep, overload_name = name.partition(".")
    if not hasattr(torch_ops_c, base_name):
        return False
    if not sep:
        return True
    return hasattr(getattr(torch_ops_c, base_name), overload_name)


def _patch_torch() -> None:
    """WILL REMOVE: old CoreX Torch attribute shims (empty on latest 2.13+corex).

    Previously filled stand-ins for missing ``torch.accelerator`` /
    GraphPickler.Options / inductor ``alignment_asserts`` / functorch
    autograd-cache keys. Latest CoreX Torch ships them; this hook is a no-op.
    Delete the function and its ``apply()`` call once cleanup lands. Re-fill
    only if a future CoreX drop regresses.
    """
    return


def _patch_stream_tls() -> None:
    """Latest CoreX: keep vLLM stream TLS in sync for CUDAGraph capture.

    Root cause (dual entry): CoreX initially aliases
    ``torch.cuda.set_stream is torch_iluvatar.set_stream``. vLLM then replaces
    only ``torch.cuda.set_stream`` with a TLS-updating wrapper.
    ``StreamContext`` / ``torch.cuda.graph`` still call
    ``torch_iluvatar.set_stream`` (and ``torch.iluvatar.stream``), so TLS
    drifts and post-KV capture can fail with ``non-default stream``.

    This wraps the **Iluvatar** symbol (the one StreamContext actually calls).
    Defense-in-depth on ``current_stream`` / ``_capture_stream`` is applied
    when ``cudagraph_utils`` finishes importing (torch_utils is complete by
    then — avoid hooking torch_utils itself, which can fire on a partial
    circular import).

    Remove when CoreX ``StreamContext`` uses ``torch.cuda.set_stream`` again.
    """
    from functools import wraps

    import torch

    try:
        import torch_iluvatar
    except ModuleNotFoundError as exc:
        if exc.name != "torch_iluvatar":
            raise
        return

    from vllm_iluvatar.ilu_patch import import_hook

    prev_ilu_set = getattr(torch_iluvatar, "set_stream", None)
    if not callable(prev_ilu_set):
        return

    def _patched_iluvatar_set_stream(stream):
        if stream is not None:
            tu = sys.modules.get("vllm.utils.torch_utils")
            tls = getattr(tu, "_current_stream_tls", None) if tu is not None else None
            if tls is not None:
                tls.value = stream
        return prev_ilu_set(stream)

    torch_iluvatar.set_stream = _patched_iluvatar_set_stream

    def _heal_current_stream() -> None:
        tu = sys.modules.get("vllm.utils.torch_utils")
        if tu is None or not hasattr(tu, "current_stream"):
            return
        prev_current = tu.current_stream
        if getattr(prev_current, "_ilu_default_stream_healed", False):
            return

        @wraps(prev_current)
        def _patched_current_stream():
            stream = prev_current()
            if getattr(stream, "cuda_stream", None) == 0:
                new_stream = torch.cuda.Stream()
                new_stream.wait_stream(torch.cuda.current_stream())
                torch.cuda.set_stream(new_stream)
                return new_stream
            return stream

        _patched_current_stream._ilu_default_stream_healed = True  # type: ignore[attr-defined]
        tu.current_stream = _patched_current_stream
        cg = sys.modules.get("vllm.v1.worker.gpu.cudagraph_utils")
        if cg is not None and getattr(cg, "current_stream", None) is prev_current:
            cg.current_stream = _patched_current_stream

    def _on_cudagraph_utils(module: object) -> None:
        _heal_current_stream()
        mgr_cls = module.CudaGraphManager
        prev_capture_stream = mgr_cls._capture_stream

        @wraps(prev_capture_stream)
        def _patched_capture_stream(self, desc):
            stream = prev_capture_stream(self, desc)
            if getattr(stream, "cuda_stream", None) == 0:
                stream = torch.cuda.Stream(device=self.device)
                torch.cuda.set_stream(stream)
            return stream

        mgr_cls._capture_stream = _patched_capture_stream

    import_hook.register("vllm.v1.worker.gpu.cudagraph_utils", _on_cudagraph_utils)


def _define_missing_torch_c_compile_schema_ops() -> list[str]:
    """Register missing compile-time ``torch.ops._C`` schemas.

    These ops are used as FX pattern/replacement targets by upstream compilation
    passes. They must be real dispatcher overloads, not Python stand-ins, because
    matcher tables type them as ``OpOverload``. This intentionally defines only
    schemas for ops still missing after ``vllm_iluvatar._C`` has loaded; if a
    future native implementation registers an op, this shim skips it.
    """
    try:
        import torch
        from torch.library import Library
    except Exception:
        return []

    missing = [
        (name, schema)
        for name, schema in _TORCH_C_COMPILE_SCHEMA_OPS.items()
        if not _has_torch_c_op(torch.ops._C, name)
    ]
    if not missing:
        return []

    try:
        lib = Library("_C", "FRAGMENT")
    except Exception:
        return []

    registered: list[str] = []
    for name, schema in missing:
        try:
            lib.define(schema)
        except Exception:
            continue
        registered.append(name)

    if registered:
        _torch_c_schema_libraries.append(lib)
    return registered


def _ensure_symm_mem_ops_registered() -> None:
    """Finish CoreX half-loaded ``torch.ops.symm_mem`` registration.

    CoreX can expose ``symm_mem.one_shot_all_reduce`` while still missing
    ``_low_contention_all_gather`` / ``_low_contention_reduce_scatter``.
    Community ``register_symm_mem_lowerings`` only probes ``one_shot_all_reduce``
    before decorating the rest, so ``import vllm`` → ``env_override`` →
    ``import torch._inductor.lowering`` raises AttributeError.

    Importing the real ``torch.distributed._symmetric_memory`` registers the
    full op set. Must run before ``_stub_symmetric_memory`` (which uses
    ``sys.modules.setdefault`` and would otherwise hide the real module).
    """
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except Exception:
        return


def _stub_symmetric_memory() -> None:
    """Pre-inject a stub for ``torch.distributed._symmetric_memory``.

    On corex torch this module is either missing or incomplete (importable
    but lacks ``empty``).  Community ``parallel_state.py`` has a bare
    ``import torch.distributed._symmetric_memory`` at module scope that would
    fail with ``ImportError`` on corex.  By inserting a lightweight stub into
    ``sys.modules`` early, the import succeeds harmlessly and
    ``_disable_unsupported_symmetric_memory`` (below) ensures the actual usage
    is gated off via ``VLLM_ALLREDUCE_USE_SYMM_MEM=0``.

    Call after ``_ensure_symm_mem_ops_registered`` so a successful real import
    is not overwritten (``setdefault`` keeps the already-loaded module).
    """

    key = "torch.distributed._symmetric_memory"
    module = sys.modules.setdefault(key, types.ModuleType(key))
    if not hasattr(module, "enable_symm_mem_for_group"):
        module.enable_symm_mem_for_group = lambda *args, **kwargs: None


def _disable_unsupported_symmetric_memory() -> None:
    try:
        import torch.distributed._symmetric_memory as torch_symm_mem
    except Exception:
        torch_symm_mem = None
    if torch_symm_mem is None or not hasattr(torch_symm_mem, "empty"):
        os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] = "0"


def _install_import_shims() -> None:
    # Inject module *stand-in* shims into sys.modules BEFORE any deep
    # ``import vllm``.  Unlike the attribute-level shims above, these replace a
    # whole community module that would otherwise be imported at import-time and
    # fail / pull NV-specific code on corex (e.g. vllm.vllm_flash_attn, imported
    # by the community fa_utils ``is_cuda()`` branch — IluPlatform is cuda-like,
    # so that branch runs).  Each stand-in lives in import_shims/ mirroring the
    # upstream module name; install_all() auto-discovers and injects them.
    from vllm_iluvatar.ilu_patch.import_shims import install_all

    install_all()


def _register_import_hooks() -> None:
    # Register post-import splat hooks (e.g. vllm._custom_ops) so ILU overrides
    # apply the moment the target community module finishes importing — early
    # enough for import-time uses in spawned subprocesses, where general_plugins
    # would run too late.  This only REGISTERS the hooks; the target modules are
    # NOT imported here, so no heavy deps / platform resolution / ixformer are
    # forced.  Each patch_<target>.py calls import_hook.register(...) at import.
    import vllm_iluvatar.ilu_patch.patch_custom_ops  # noqa: F401
    import vllm_iluvatar.ilu_patch.patch_pynvml  # noqa: F401


def _load_native_torch_ops() -> None:
    # Import the native ``vllm_iluvatar._C`` extension so its TORCH_LIBRARY static
    # registrations populate ``torch.ops._C.{rms_norm, weak_ref_tensor,
    # get_cuda_view_from_cpu_tensor}`` BEFORE unmodified community code
    # (vllm/kernels/vllm_c.py, vllm/utils/torch_utils.py) first calls them.
    # Non-fatal in non-strict mode: a missing build degrades gracefully (the
    # community call would then raise with a clear torch error), and dev hosts
    # without the compiled extension still import the plugin.
    from vllm_iluvatar.ilu_util.torch_ops_c import load_native_ops

    load_native_ops(strict=False)


class _IluMiniMaxM3NvidiaPlaceholder:
    """Import-only placeholder for unavailable MiniMax-M3 NVIDIA symbols."""

    def __getattr__(self, _name: str):
        return self

    def __call__(self, *args, **kwargs):
        del kwargs
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return self


def _patch_minimax_m3_nvidia_entrypoints() -> None:
    """Provide import-only MiniMax-M3 NV entry points when NV imports fail.

    Python executes ``vllm.models.minimax_m3.__init__`` before importing a
    child such as ``common.mm_preprocess``. On CUDA-like Iluvatar platforms
    that initializer selects ``nvidia.model`` and ``nvidia.mtp``. Their real
    implementations are not used by the OOT Iluvatar model and may fail while
    importing NVIDIA-only dependencies, so expose only the names required by
    the parent initializer.

    Follow the same pattern as other early shims in this file: use the upstream
    modules when they import successfully, otherwise install minimal stand-ins
    in ``sys.modules``.
    """

    try:
        from vllm.models.minimax_m3.nvidia import model as _nv_model  # noqa: F401
        from vllm.models.minimax_m3.nvidia import mtp as _nv_mtp  # noqa: F401

        return
    except Exception:
        # A failed parent-package import can leave partially initialized modules.
        # Remove only the NV leaves we replace; the package itself is retried
        # normally when ``vllm.models.minimax_m3.common`` is imported.
        sys.modules.pop("vllm.models.minimax_m3.nvidia.model", None)
        sys.modules.pop("vllm.models.minimax_m3.nvidia.mtp", None)
        sys.modules.pop("vllm.models.minimax_m3", None)

    model_module = sys.modules.setdefault(
        "vllm.models.minimax_m3.nvidia.model",
        types.ModuleType("vllm.models.minimax_m3.nvidia.model"),
    )
    mtp_module = sys.modules.setdefault(
        "vllm.models.minimax_m3.nvidia.mtp",
        types.ModuleType("vllm.models.minimax_m3.nvidia.mtp"),
    )
    for module in (model_module, mtp_module):
        module.__file__ = "<vllm_iluvatar.minimax_m3_nvidia_entrypoint_shim>"

    # Export the placeholder *class* (not an instance): community warmup does
    # ``isinstance(module, MiniMaxM3SparseAttention)``; an instance would raise.
    placeholder = _IluMiniMaxM3NvidiaPlaceholder
    for name in (
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
        "MiniMaxM3SparseAttention",
    ):
        # Always (re)bind: a prior empty/partial shim in sys.modules must not
        # leave required warmup symbols missing.
        setattr(model_module, name, placeholder)
    mtp_module.MiniMaxM3MTP = placeholder

    def _model_getattr(_name: str):
        if _name.startswith("__"):
            raise AttributeError(_name)
        return placeholder

    model_module.__getattr__ = _model_getattr
    mtp_module.__getattr__ = _model_getattr


def apply() -> None:
    """Apply all early compat shims.  Idempotent and defensive."""
    global _applied
    if _applied:
        return
    _applied = True
    try:
        from vllm_iluvatar import envs as ilu_envs

        # Readable via envs.__getattr__ before vllm.envs.apply().
        if ilu_envs.VLLM_ILU_ENABLE_FLY_REJECTION:
            from vllm_iluvatar.ilu_patch.patch_fly import register

            register()
        _patch_torch()
        # Real symm_mem import before stub so half-loaded ops get completed.
        _ensure_symm_mem_ops_registered()
        _stub_symmetric_memory()
        _disable_unsupported_symmetric_memory()
        _patch_minimax_m3_nvidia_entrypoints()
        _install_import_shims()
        _register_import_hooks()
        _load_native_torch_ops()
        _define_missing_torch_c_compile_schema_ops()
        try:
            _patch_stream_tls()
        except Exception:
            logging.getLogger(__name__).exception("CoreX stream TLS patch failed")
    except Exception:
        # Compat shims must never break interpreter / vLLM startup.
        pass


# Apply on import. This module is loaded exactly once via
# ``vllm_iluvatar._load_import_compat_patch()`` (main process at
# register_platform time, and spawned workers via the installed .pth), so the
# early shims + import-hook registration run before any deep ``import vllm``.
apply()
