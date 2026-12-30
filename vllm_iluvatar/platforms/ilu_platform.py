# SPDX-License-Identifier: Apache-2.0
"""
IluPlatform — Iluvatar GPU platform for vLLM.

Inherits from the concrete CudaPlatform (NvmlCudaPlatform or
NonNvmlCudaPlatform, resolved at import time in cuda.py) so that all
NVML-based device queries and helper methods work out of the box.

The platform class path is returned by ``vllm_iluvatar.register_platform``
(the ``vllm.platform_plugins`` entry point).

All Iluvatar-specific platform overrides (formerly scattered in cuda.py /
interface.py) are centralised in the IluPlatform class below, so the
community platform files stay byte-identical to upstream.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import types
from typing import TYPE_CHECKING

from vllm_iluvatar import envs

if TYPE_CHECKING:
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

logger = logging.getLogger(__name__)

_ATTN_BACKENDS_REGISTERED = False
_ILU_BACKEND_MODULES_SMOKED = False
_ILU_MLA_PREFILL_FLASH_ATTN_BACKEND = (
    "vllm_iluvatar.v1.attention.backends.mla.prefill.flash_attn.FlashAttnPrefillBackend"
)
_DSV41_ARCHS = (
    "DeepseekV41ForCausalLM",
    "IluDeepseekV41ForCausalLM",
    "IluDeepseekV41VLForCausalLM",
)

# ILU override backend modules to smoke-import at registration time so that
# import-time name drift (e.g. a community symbol rename consumed at module
# scope, such as ``FA4_MLA_PREFILL_KERNEL`` -> ``_FA4_MLA_PREFILL_KERNEL``) is
# surfaced at startup instead of deep inside model loading. Only the module is
# imported — no backend class is instantiated — so this stays cheap and side
# effect free relative to a normal model run, which would import these anyway.
_ILU_BACKEND_MODULE_PATHS = (
    "vllm_iluvatar.v1.attention.backends.mla.prefill.flash_attn",
    "vllm_iluvatar.v1.attention.backends.ilu_flash_attn",
    "vllm_iluvatar.v1.attention.backends.mla.ilu_mla",
    "vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse",
)
# GDN is env-gated; only smoke-import when the gate is on (checked at call time).
_ILU_GDN_BACKEND_MODULE_PATH = "vllm_iluvatar.v1.attention.backends.ilu_gdn_attn"


def _configure_model_processor(model_config) -> None:
    """Keep HunyuanOCR image patches in the raster order used by its weights.

    Transformers 5.14.1's fast HunyuanVL processor groups patches by merge-size
    blocks; its PIL processor (also used by the official example) emits raster
    order. Matching tensor shapes hide the resulting OCR corruption. Default to
    PIL until the upstream fast processor has equivalent ordering and resizing.
    Explicit processor choices remain available for upstream compatibility tests.
    """
    hf_config = getattr(model_config, "hf_config", None)
    mm_config = getattr(model_config, "multimodal_config", None)
    if getattr(hf_config, "model_type", None) != "hunyuan_vl" or mm_config is None:
        return
    kwargs = dict(mm_config.mm_processor_kwargs or {})
    if kwargs.get("use_fast") is None:
        kwargs["use_fast"] = False
        mm_config.mm_processor_kwargs = kwargs
        logger.info("ILU: select HunyuanOCR PIL processor for raster patch order")


def _smoke_import_ilu_backend_modules() -> None:
    """Import every ILU override backend module to fail fast on import drift.

    The fingerprint guard inside each backend class only runs when an instance
    is created, so a renamed community symbol imported at module scope fails
    much later (during model load) as an opaque ``ImportError``. Importing the
    module here — right after registration, before any model loads — turns that
    into an immediate, located startup error. Disable with
    ``VLLM_ILU_BACKEND_IMPORT_GUARD=0`` for debugging.
    """
    global _ILU_BACKEND_MODULES_SMOKED
    if _ILU_BACKEND_MODULES_SMOKED:
        return
    if not envs.VLLM_ILU_BACKEND_IMPORT_GUARD:
        _ILU_BACKEND_MODULES_SMOKED = True
        return

    paths = list(_ILU_BACKEND_MODULE_PATHS)
    if envs.VLLM_ILU_GDN_ATTN_BACKEND:
        paths.append(_ILU_GDN_BACKEND_MODULE_PATH)

    _ILU_BACKEND_MODULES_SMOKED = True
    for module_path in paths:
        try:
            importlib.import_module(module_path)
        except Exception as exc:  # noqa: BLE001 - surface as a located guard error
            raise RuntimeError(
                f"ILU backend import guard: failed to import override module "
                f"{module_path!r} at startup. This usually means a community "
                f"symbol consumed at module scope was renamed/removed upstream; "
                f"re-derive the ILU override against the current community "
                f"source. Underlying error: {exc!r}"
            ) from exc


def register_attention_backends() -> None:
    """Override community AttentionBackendEnum paths with Iluvatar backends.

    Backend classes report community enum names via ``get_name()`` so
    ``AttentionBackendEnum[backend.get_name()]`` in attention.py keeps working
    without custom ILU_* enum members in the community registry.

    GDN is env-gated because the Iluvatar implementation requires plugin-owned
    metadata. When the gate is disabled, ``GDN_ATTN`` keeps the community path.
    """
    global _ATTN_BACKENDS_REGISTERED
    if _ATTN_BACKENDS_REGISTERED:
        return

    import vllm.envs as envs
    from vllm.v1.attention.backends.mla.prefill.registry import (
        MLAPrefillBackendEnum,
        register_mla_prefill_backend,
    )
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        MambaAttentionBackendEnum,
        register_backend,
    )

    register_mla_prefill_backend(
        MLAPrefillBackendEnum.FLASH_ATTN,
        _ILU_MLA_PREFILL_FLASH_ATTN_BACKEND,
    )

    register_backend(
        AttentionBackendEnum.FLASH_ATTN,
        "vllm_iluvatar.v1.attention.backends.ilu_flash_attn.IluFlashAttentionBackend",
    )
    register_backend(
        AttentionBackendEnum.FLASHMLA,
        "vllm_iluvatar.v1.attention.backends.mla.ilu_mla.IluMLABackend",
    )
    register_backend(
        AttentionBackendEnum.FLASHMLA_SPARSE,
        "vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse.IluFlashMLASparseBackend",
    )
    register_backend(
        AttentionBackendEnum.FLASHMLA_SPARSE_DSV4,
        "vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse."
        "IluDeepseekV4FlashMLASparseBackend",
    )
    # Reuse the official GDN_ATTN enum member; do not introduce an ILU_* enum.
    if envs.VLLM_ILU_GDN_ATTN_BACKEND:
        register_backend(
            MambaAttentionBackendEnum.GDN_ATTN,
            "vllm_iluvatar.v1.attention.backends.ilu_gdn_attn.IluGDNAttentionBackend",
            is_mamba=True,
        )
    _ATTN_BACKENDS_REGISTERED = True


def _make_iluvatar_platform():
    """Build IluPlatform at first import of this module."""

    # Pre-stub NVIDIA compiled extensions that may not exist on Iluvatar.
    # Community cuda.py imports these at module level; without them the import
    # would fail with ImportError before we can define our class.
    for _ext in ("vllm._C", "vllm._C_stable_libtorch"):
        if _ext not in sys.modules:
            try:
                __import__(_ext)
            except ImportError:
                sys.modules[_ext] = types.ModuleType(_ext.split(".")[-1])
                logger.debug("ILU: stubbed missing extension %s", _ext)

    from vllm.platforms.cuda import CudaPlatform
    from vllm.platforms.interface import DeviceCapability

    # Undo the cudnn sdp disable that community cuda.py applies at module level.
    try:
        import torch

        torch.backends.cuda.enable_cudnn_sdp(True)
        logger.debug("ILU: re-enabled cudnn sdp (undoing cuda.py disable)")
    except Exception:
        pass

    class IluPlatform(CudaPlatform):
        """Iluvatar GPU platform.

        Inherits device enumeration and NVML helpers from CudaPlatform.
        Every override below maps 1:1 to a hunk the fork made in
        vllm/platforms/cuda.py or interface.py.
        """

        device_name: str = "iluvatar"

        @classmethod
        def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
            # fork cuda.py: Nvml/NonNvml get_device_capability hardcode (9, 0).
            return DeviceCapability(major=9, minor=0)

        @classmethod
        def has_device_capability(
            cls,
            capability: tuple[int, int] | int,
            device_id: int = 0,
        ) -> bool:
            # fork interface.py: Platform.has_device_capability -> return True.
            return True

        @classmethod
        def import_kernels(cls) -> None:
            # fork interface.py: Platform.import_kernels -> pass.
            pass

        @classmethod
        def import_ir_kernels(cls) -> None:
            # fork interface.py: keep the community providers (vllm_c backs the
            # rms_norm fallback via torch.ops._C) AND register the Iluvatar
            # provider. This is the official hook that makes "iluvatar" visible
            # before KernelConfig.ir_op_priority is validated/applied.
            import vllm.kernels  # noqa: F401

            import vllm_iluvatar.kernels  # noqa: F401  registers "iluvatar"

        @classmethod
        def get_default_ir_op_priority(cls, vllm_config):
            # fork cuda.py get_default_ir_op_priority: prepend the "iluvatar"
            # provider so ir.ops.{rms_norm,fused_add_rms_norm} dispatch to
            # ixformer first. Under inductor compilation, defer to native (let
            # inductor fuse), mirroring the community CUDA default.
            from vllm.config.compilation import CompilationMode
            from vllm.config.kernel import IrOpPriorityConfig

            cc = vllm_config.compilation_config
            using_inductor = (
                cc.backend == "inductor" and cc.mode != CompilationMode.NONE
            )
            if using_inductor:
                return IrOpPriorityConfig.with_default(["native"])
            # rms_norm keeps vllm_c as a fallback (its torch.ops._C.rms_norm is
            # provided by vllm_iluvatar._C); fused_add_rms_norm drops vllm_c
            # because community vllm_c.fused_add_rms_norm calls
            # torch.ops._C.fused_add_rms_norm, which the plugin _C does not
            # register.
            return IrOpPriorityConfig.with_default(
                ["iluvatar", "native"],
                rms_norm=["iluvatar", "vllm_c", "native"],
                fused_add_rms_norm=["iluvatar", "native"],
                # gelu_and_mul_sparse has no "iluvatar" impl; mirror the
                # community CUDA default (triton + native fallback).
                gelu_and_mul_sparse=["triton", "native"],
            )

        @classmethod
        def opaque_attention_op(cls) -> bool:
            # fork cuda.py: True -> False.
            return False

        @classmethod
        def use_custom_op_collectives(cls) -> bool:
            # fork cuda.py: True -> False.
            return False

        @classmethod
        def get_device_communicator_cls(cls) -> str:
            return (
                "vllm_iluvatar.distributed.device_communicators"
                ".ilu_communicator.IluCommunicator"
            )

        @classmethod
        def _get_indexer_block_alignment(cls, vllm_config) -> int | None:
            from math import lcm

            from vllm_iluvatar.ilu_util.arch import is_ivcore30

            index_kpool = getattr(
                vllm_config.model_config.hf_text_config, "index_kpool", None
            )
            alignment = None
            if index_kpool and index_kpool > 1:
                from vllm_iluvatar.models.glm5next.attention import (
                    resolve_glm5next_indexer_kv_dtype,
                )

                if (
                    resolve_glm5next_indexer_kv_dtype(vllm_config.quant_config)
                    != "bf16"
                ):
                    from vllm.utils.deep_gemm import PAGED_MQA_PAGE_SIZES

                    alignment = index_kpool * max(PAGED_MQA_PAGE_SIZES)
            if alignment is None:
                alignment = super()._get_indexer_block_alignment(vllm_config)

            cache = getattr(vllm_config, "cache_config", None)
            model = getattr(vllm_config, "model_config", None)
            unit = getattr(cache, "prefix_match_unit", None)
            if (
                unit
                and getattr(cache, "enable_mamba_shared_prefix_checkpoint", False)
                and getattr(cache, "enable_prefix_caching", False)
                and getattr(cache, "mamba_cache_mode", None) == "align"
                and getattr(model, "is_hybrid", False)
                and is_ivcore30()
            ):
                return lcm(alignment or 1, unit)
            return alignment

        @classmethod
        def update_block_size_for_backend(cls, vllm_config) -> None:
            """Size ``block_size`` for the cache the model will actually write.

            The GLM-5.3 NoPE MLA layers trade the 1024-byte BF16 latent for a
            512-byte E4M3 one, which halves the MLA page and requires a wider
            ``block_size`` so each attention page still covers the KDA mamba
            state. Quote ``fp8_e4m3`` during the hybrid sizing pass and also
            enforce ``_get_indexer_block_alignment`` when prefix caching takes
            the ``mamba_cache_mode == "all"`` branch.
            """
            from math import lcm

            from vllm.utils.math_utils import cdiv

            from vllm_iluvatar.models.glm5next.attention import (
                glm5next_fp8_attn_enabled_for_config,
                is_glm5next_config,
            )
            from vllm_iluvatar.models.glm5next.compressed_kv import (
                compute_glm5next_compressed_hybrid_sizing,
                glm5next_compressed_mla_enabled_for_config,
            )

            cache_config = getattr(vllm_config, "cache_config", None)
            if cache_config is None or not is_glm5next_config(vllm_config):
                super().update_block_size_for_backend(vllm_config)
                return

            compressed_mla = glm5next_compressed_mla_enabled_for_config(
                vllm_config, strict=True
            )
            if glm5next_fp8_attn_enabled_for_config(vllm_config):
                requested = cache_config.cache_dtype
                cache_config.cache_dtype = "fp8_e4m3"
                try:
                    super().update_block_size_for_backend(vllm_config)
                finally:
                    cache_config.cache_dtype = requested
            else:
                super().update_block_size_for_backend(vllm_config)

            indexer_align = cls._get_indexer_block_alignment(vllm_config) or 1
            match_unit = getattr(cache_config, "prefix_match_unit", None) or 1
            align_unit = lcm(indexer_align, match_unit)

            compressed_payload_bytes: int | None = None
            if compressed_mla:
                from vllm.logger import init_logger

                from vllm_iluvatar.models.glm5next.compressed_kv import (
                    glm5next_main_kv_format,
                )

                fmt = glm5next_main_kv_format()
                assert fmt is not None
                hf = getattr(
                    vllm_config.model_config, "hf_text_config", None
                ) or getattr(vllm_config.model_config, "hf_config", None)
                hf = getattr(hf, "text_config", hf)
                head_dim = int(getattr(hf, "kv_lora_rank", 512) or 512)
                compressed_payload_bytes = int(fmt.payload_bytes(head_dim))
                align_unit = lcm(align_unit, fmt.rows_per_page(head_dim))
                sizing = compute_glm5next_compressed_hybrid_sizing(
                    vllm_config,
                    fmt,
                    indexer_align=align_unit,
                )
                if (
                    sizing is not None
                    and cache_config.block_size < sizing.min_block_size
                ):
                    prev_block_size = cache_config.block_size
                    target_bs = sizing.min_block_size
                    if cache_config.mamba_cache_mode == "all":
                        mamba_chunk = (
                            cache_config.mamba_block_size
                            if cache_config.user_specified_mamba_block_size
                            else vllm_config.model_config.get_mamba_chunk_size()
                        )
                        if mamba_chunk:
                            step = lcm(align_unit, mamba_chunk)
                            target_bs = step * cdiv(target_bs, step)
                    if (
                        cache_config.mamba_cache_mode == "align"
                        or (
                            cache_config.mamba_cache_mode == "all"
                            and not cache_config.user_specified_mamba_block_size
                        )
                        or cache_config.mamba_block_size == prev_block_size
                    ):
                        cache_config.mamba_block_size = target_bs
                    cache_config.block_size = target_bs
                    init_logger(__name__).info(
                        "GLM5Next compressed MLA (%s, %d B/tok): adjusting "
                        "block_size %d -> %d so MLA page (%d B) >= KDA state "
                        "page (%d B, pad=%.2f%%).",
                        fmt.name,
                        compressed_payload_bytes,
                        prev_block_size,
                        target_bs,
                        target_bs * compressed_payload_bytes,
                        sizing.single_kda_bytes,
                        sizing.mamba_padding_ratio(target_bs) * 100.0,
                    )

            if align_unit > 1 and cache_config.block_size % align_unit != 0:
                prev_block_size = cache_config.block_size
                step = align_unit
                if cache_config.mamba_cache_mode == "all":
                    mamba_chunk = (
                        cache_config.mamba_block_size
                        if cache_config.user_specified_mamba_block_size
                        else vllm_config.model_config.get_mamba_chunk_size()
                    )
                    if mamba_chunk:
                        step = lcm(step, mamba_chunk)
                aligned = step * cdiv(prev_block_size, step)
                if (
                    cache_config.mamba_cache_mode == "align"
                    or (
                        cache_config.mamba_cache_mode == "all"
                        and not cache_config.user_specified_mamba_block_size
                    )
                    or cache_config.mamba_block_size == prev_block_size
                ):
                    cache_config.mamba_block_size = aligned
                if (
                    compressed_payload_bytes is None
                    and getattr(cache_config, "mamba_page_size_padded", None)
                    is not None
                ):
                    cache_config.mamba_page_size_padded = (
                        cache_config.mamba_page_size_padded // prev_block_size
                    ) * aligned
                cache_config.block_size = aligned

            if compressed_payload_bytes is not None:
                # Recompute mamba_page_size_padded against the compressed MLA
                # page size rather than the BF16 1024 B/tok figure quoted in
                # super().update_block_size_for_backend().
                mla_page_bytes = cache_config.block_size * compressed_payload_bytes
                if getattr(cache_config, "mamba_page_size_padded", None) is not None:
                    cache_config.mamba_page_size_padded = mla_page_bytes

        @classmethod
        def check_and_update_config(cls, vllm_config) -> None:
            from vllm_iluvatar.ilu_util.malloc_tail_pad import (
                configure_malloc_tail_pad_preload,
            )

            configure_malloc_tail_pad_preload()
            spec = getattr(vllm_config, "speculative_config", None)
            if (
                getattr(spec, "rejection_sample_method", None) == "fly"
                and not vllm_config.use_v2_model_runner
            ):
                raise ValueError("FLy verification requires Model Runner V2")
            model_config = getattr(vllm_config, "model_config", None)
            _configure_model_processor(model_config)
            cache_config = getattr(vllm_config, "cache_config", None)
            compilation_config = getattr(vllm_config, "compilation_config", None)
            scheduler_config = getattr(vllm_config, "scheduler_config", None)
            if (
                compilation_config is not None
                and scheduler_config is not None
                and compilation_config.cudagraph_capture_sizes
            ):
                decode_query_len = getattr(vllm_config, "uniform_decode_query_len", 1)
                max_num_seqs = getattr(scheduler_config, "max_num_seqs", 0)
                max_tokens = getattr(scheduler_config, "max_num_batched_tokens", 0)
                existing_cap = getattr(
                    compilation_config, "max_cudagraph_capture_size", None
                )
                upper = (
                    min(max_tokens, int(existing_cap))
                    if existing_cap is not None
                    else max_tokens
                )
                parallel_config = getattr(vllm_config, "parallel_config", None)
                tp_size = (
                    int(getattr(parallel_config, "tensor_parallel_size", 1))
                    if parallel_config is not None
                    else 1
                )
                sp_enabled = tp_size > 1 and bool(
                    getattr(
                        getattr(compilation_config, "pass_config", None),
                        "enable_sp",
                        False,
                    )
                )
                current_sizes = set(compilation_config.cudagraph_capture_sizes)
                # Only augment vLLM's default auto-generated capture ladder;
                # leave explicit sparse user lists (e.g. [4, 8, 16, 32, 64]) untouched.
                expected_default = [
                    s
                    for s in (1, 2, 4)
                    if s <= upper and (not sp_enabled or s % tp_size == 0)
                ] + [
                    s
                    for s in range(8, min(upper + 1, 256), 8)
                    if not sp_enabled or s % tp_size == 0
                ]
                is_default_ladder = (
                    upper > 0
                    and bool(expected_default)
                    and all(s in current_sizes for s in expected_default)
                )
                if decode_query_len > 1 and max_num_seqs >= 1 and is_default_ladder:
                    # Ensure uniform decode batch sizes (1..min(max_num_seqs, 16))
                    # are captured so e.g. MTP=5 1-req (M=6) or 3-req (M=18)
                    # does not pad up to M=8 or M=24 even when max_num_seqs=64.
                    extra_sizes = [
                        n * decode_query_len
                        for n in range(1, min(max_num_seqs, 16) + 1)
                        if n * decode_query_len <= upper
                        and (not sp_enabled or (n * decode_query_len) % tp_size == 0)
                    ]
                    new_sizes = sorted(current_sizes | set(extra_sizes))
                    compile_sizes = getattr(compilation_config, "compile_sizes", None)
                    if (
                        isinstance(compile_sizes, list)
                        and compile_sizes
                        and set(compile_sizes) == current_sizes
                    ):
                        compilation_config.compile_sizes = list(new_sizes)
                    compilation_config.cudagraph_capture_sizes = new_sizes

                # Native 128x128 block-FP8 MoE 3D graphable path caps batch size
                # by local expert count; filter oversized capture sizes upfront so
                # large batches run cleanly in eager mode instead of failing capture.
                from vllm_iluvatar import envs as ilu_envs

                additional_config = getattr(vllm_config, "additional_config", None)
                ilu_compute_cfg = (
                    additional_config.get("ilu_compute")
                    if isinstance(additional_config, dict)
                    else None
                )
                moe_compute_cfg = (
                    ilu_compute_cfg.get("moe")
                    if isinstance(ilu_compute_cfg, dict)
                    else None
                )
                explicit_moe_mode = (
                    moe_compute_cfg.get("mode", "auto")
                    if isinstance(moe_compute_cfg, dict)
                    else "auto"
                )
                if (
                    ilu_envs.VLLM_ILU_FP8_MOE_NATIVE
                    and explicit_moe_mode == "auto"
                    and model_config is not None
                ):
                    hf_config = getattr(model_config, "hf_config", None)
                    hf_text = getattr(model_config, "hf_text_config", None) or hf_config
                    quant_cfg = getattr(
                        hf_config, "quantization_config", None
                    ) or getattr(hf_text, "quantization_config", None)
                    quant_config = getattr(vllm_config, "quant_config", None)
                    if quant_cfg is not None:
                        if isinstance(quant_cfg, dict):
                            qmethod = str(quant_cfg.get("quant_method", "")).lower()
                            wbs = quant_cfg.get("weight_block_size")
                            store_dtype = str(
                                quant_cfg.get("store_dtype")
                                or quant_cfg.get("expert_dtype")
                                or ""
                            ).lower()
                        else:
                            qmethod = str(
                                getattr(quant_cfg, "quant_method", "")
                            ).lower()
                            wbs = getattr(quant_cfg, "weight_block_size", None)
                            store_dtype = str(
                                getattr(quant_cfg, "store_dtype", None)
                                or getattr(quant_cfg, "expert_dtype", None)
                                or ""
                            ).lower()
                        is_block_fp8 = (
                            "fp8" in qmethod and store_dtype != "mxfp4" and bool(wbs)
                        )
                    elif quant_config is not None:
                        is_block_fp8 = "fp8" in type(
                            quant_config
                        ).__name__.lower() and bool(
                            getattr(quant_config, "weight_block_size", None)
                        )
                    else:
                        q_name = getattr(model_config, "quantization", None)
                        is_block_fp8 = (
                            isinstance(q_name, str) and "fp8" in q_name.lower()
                        )

                    n_routed = int(
                        getattr(hf_text, "n_routed_experts", None)
                        or getattr(hf_text, "num_experts", None)
                        or getattr(hf_text, "num_local_experts", None)
                        or 0
                    )
                    if is_block_fp8 and n_routed > 0:
                        import torch

                        from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.block_scaled_moe import (
                            max_batched_graph_tokens,
                        )

                        use_ep = bool(
                            getattr(parallel_config, "enable_expert_parallel", False)
                        )
                        dp_size = (
                            int(getattr(parallel_config, "data_parallel_size", 1))
                            if parallel_config is not None
                            else 1
                        )
                        pcp_size = (
                            int(
                                getattr(
                                    parallel_config,
                                    "prefill_context_parallel_size",
                                    1,
                                )
                            )
                            if parallel_config is not None
                            else 1
                        )
                        ep_world = tp_size * dp_size * pcp_size if use_ep else 1
                        n_local = max(1, (n_routed + ep_world - 1) // ep_world)
                        moe_cap = max_batched_graph_tokens(n_local)
                        # cudagraph_capture_sizes are per-DP/PCP-rank token counts;
                        # MoE sees tokens after AllGather across DP x PCP ranks.
                        model_dtype = getattr(model_config, "dtype", None)
                        unsupported_native_dtype = (
                            isinstance(model_dtype, torch.dtype)
                            and model_dtype != torch.bfloat16
                        )
                        per_rank_moe_cap = (
                            0
                            if unsupported_native_dtype
                            else moe_cap // max(1, dp_size * pcp_size)
                        )
                        old_sizes = compilation_config.cudagraph_capture_sizes
                        filtered = [s for s in old_sizes if s <= per_rank_moe_cap]
                        if len(filtered) != len(old_sizes):
                            from vllm.config import CUDAGraphMode

                            if unsupported_native_dtype:
                                logger.info(
                                    "IluPlatform: disabling CUDA graphs for "
                                    "VLLM_ILU_FP8_MOE_NATIVE with dtype=%s "
                                    "(3D graphable path requires bfloat16)",
                                    model_dtype,
                                )
                            else:
                                logger.info(
                                    "IluPlatform: clamping cudagraph_capture_sizes to <= %d "
                                    "for VLLM_ILU_FP8_MOE_NATIVE "
                                    "(moe_cap=%d, n_local_experts=%d, dp_size=%d, pcp_size=%d)",
                                    per_rank_moe_cap,
                                    moe_cap,
                                    n_local,
                                    dp_size,
                                    pcp_size,
                                )

                            cg_mode = getattr(
                                compilation_config, "cudagraph_mode", None
                            )
                            use_v2_runner = bool(
                                getattr(vllm_config, "use_v2_model_runner", True)
                            )
                            mrv1_multiple_of = (
                                max(decode_query_len, tp_size)
                                if sp_enabled
                                else decode_query_len
                            )
                            mrv1_valid_multiple = (
                                mrv1_multiple_of > 1
                                and mrv1_multiple_of % decode_query_len == 0
                                and (not sp_enabled or mrv1_multiple_of % tp_size == 0)
                            )
                            if (
                                filtered
                                and not use_v2_runner
                                and cg_mode is not None
                                and cg_mode.decode_mode() == CUDAGraphMode.FULL
                                and mrv1_valid_multiple
                                and max(filtered) < mrv1_multiple_of
                            ):
                                # MRV1 adjust_cudagraph_sizes_for_spec_decode() rounds
                                # capture sizes up to a multiple of mrv1_multiple_of
                                # and raises if none fits <= max_cudagraph_capture_size.
                                if cg_mode.has_piecewise_cudagraphs():
                                    logger.info(
                                        "IluPlatform: downgrading cudagraph_mode %s -> "
                                        "PIECEWISE for VLLM_ILU_FP8_MOE_NATIVE "
                                        "(MRV1 max clamped size %d < decode multiple %d)",
                                        cg_mode.name,
                                        max(filtered),
                                        mrv1_multiple_of,
                                    )
                                    compilation_config.cudagraph_mode = (
                                        CUDAGraphMode.PIECEWISE
                                    )
                                else:
                                    logger.info(
                                        "IluPlatform: disabling CUDA graphs (%s -> NONE) "
                                        "for VLLM_ILU_FP8_MOE_NATIVE "
                                        "(MRV1 max clamped size %d < decode multiple %d)",
                                        cg_mode.name,
                                        max(filtered),
                                        mrv1_multiple_of,
                                    )
                                    filtered = []
                                    compilation_config.cudagraph_mode = (
                                        CUDAGraphMode.NONE
                                    )

                            dropped = set(old_sizes) - set(filtered)
                            compilation_config.cudagraph_capture_sizes = filtered
                            compilation_config.max_cudagraph_capture_size = (
                                max(filtered) if filtered else 0
                            )
                            if not filtered:
                                compilation_config.cudagraph_mode = CUDAGraphMode.NONE
                            compile_sizes = getattr(
                                compilation_config, "compile_sizes", None
                            )
                            if isinstance(compile_sizes, list) and compile_sizes:
                                compilation_config.compile_sizes = [
                                    s for s in compile_sizes if s not in dropped
                                ]
            is_glm5next = False
            if model_config is not None and cache_config is not None:
                try:
                    archs = model_config.architectures or []
                except Exception:
                    archs = []
                is_glm5next = any(
                    a in archs
                    for a in (
                        "Glm5NextForConditionalGeneration",
                        "Glm5NextForCausalLM",
                    )
                )
                if is_glm5next and cache_config.cache_dtype not in (
                    "auto",
                    "bfloat16",
                ):
                    if cache_config.cache_dtype in ("fp8", "fp8_e4m3"):
                        cache_config._ilu_glm5next_fp8_kv = True
                    else:
                        from vllm.logger import init_logger

                        init_logger(__name__).warning_once(
                            "GLM5Next does not support kv_cache_dtype=%r; "
                            "falling back to BF16 MLA.",
                            cache_config.cache_dtype,
                        )
                    cache_config.cache_dtype = "auto"

            super().check_and_update_config(vllm_config)
            if is_glm5next and cache_config is not None:
                from math import lcm

                from vllm_iluvatar.ilu_util.arch import is_ivcore30
                from vllm_iluvatar.models.glm5next.attention import (
                    glm5next_fp8_attn_enabled_for_config,
                )

                glm5next_fp8_attn_enabled_for_config(vllm_config)
                if (
                    is_ivcore30()
                    and getattr(model_config, "is_hybrid", False)
                    and getattr(cache_config, "enable_prefix_caching", False)
                    and getattr(cache_config, "mamba_cache_mode", None) == "align"
                    and getattr(cache_config, "prefix_match_unit", None) is None
                ):
                    unit = lcm(256, cls._get_indexer_block_alignment(vllm_config) or 1)
                    if (
                        not getattr(cache_config, "user_specified_block_size", False)
                        or cache_config.block_size % unit == 0
                    ):
                        cache_config.prefix_match_unit = unit
                        cache_config.enable_mamba_shared_prefix_checkpoint = True

            from vllm_iluvatar.model_executor.layers.quantization.configs.native import (
                native_quant_config,
            )

            # vLLM resolves checkpoint quantization before this hook, so an
            # unquantized checkpoint is still without a Config to dispatch from.
            native = native_quant_config(vllm_config)
            if native is not None:
                vllm_config.quant_config = native

            from vllm_iluvatar.v1.worker.prefill_state.configuration import (
                initialize_config,
            )

            initialize_config(vllm_config)

            from vllm_iluvatar.distributed.kv_transfer import configure_kv_transfer

            configure_kv_transfer(vllm_config)

            pc = getattr(vllm_config, "parallel_config", None)
            if pc is not None and pc.worker_cls == "vllm.v1.worker.gpu_worker.Worker":
                pc.worker_cls = "vllm_iluvatar.v1.worker.gpu_worker.IluWorker"

            # Community ModelConfig auto-selects the deepseek_v4 tokenizer for
            # the upstream "DeepseekV4ForCausalLM" arch, which the ilu V4 model
            # keeps, so V4 needs nothing here. V4.1 does: its upstream name is
            # "DeepseekV41ForCausalLM" (mode deepseek_v41) and the W4A8 arch is
            # "IluDeepseekV41ForCausalLM", so set tokenizer_mode here (runs in
            # VllmConfig.__post_init__, before the tokenizer is built).
            model_config = getattr(vllm_config, "model_config", None)
            if model_config is None:
                return

            from vllm_iluvatar.models.deepseek_v41.engram_storage import (
                validate_engram_config,
            )

            validate_engram_config(vllm_config)

            try:
                archs = model_config.architectures or []
            except Exception:
                archs = []
            if model_config.tokenizer_mode == "auto" and any(
                a in archs for a in _DSV41_ARCHS
            ):
                model_config.tokenizer_mode = "deepseek_v41"
                logger.info(
                    "ILU: set tokenizer_mode='deepseek_v41' for %s",
                    archs,
                )
            mm_config = getattr(model_config, "multimodal_config", None)
            if (
                mm_config is not None
                and not mm_config.language_model_only
                and any(a in archs for a in _DSV41_ARCHS)
                and not getattr(model_config.hf_config, "vision_n_layers", 0)
            ):
                mm_config.language_model_only = True
                logger.info(
                    "ILU: %s has no vision tower; set language_model_only=True",
                    archs,
                )

        @classmethod
        def get_attn_backend_cls(
            cls,
            selected_backend: AttentionBackendEnum | None,
            attn_selector_config: AttentionSelectorConfig,
            num_heads: int | None = None,
        ) -> str:
            from vllm.v1.attention.backends.registry import AttentionBackendEnum

            register_attention_backends()
            _smoke_import_ilu_backend_modules()

            if selected_backend is not None:
                logger.info("Using %s backend (user-selected).", selected_backend)
                return selected_backend.get_path()

            use_mla = attn_selector_config.use_mla
            use_sparse = getattr(attn_selector_config, "use_sparse", False)

            if use_mla:
                backend = (
                    AttentionBackendEnum.FLASHMLA_SPARSE
                    if use_sparse
                    else AttentionBackendEnum.FLASHMLA
                )
            else:
                backend = AttentionBackendEnum.FLASH_ATTN

            logger.info_once("Using %s attention backend.", backend.name)
            return backend.get_path()

        @classmethod
        def validate_environ(cls, hard_fail: bool) -> None:
            from vllm import envs as community_envs

            known = community_envs.environment_variables
            for env in os.environ:
                if (
                    env.startswith("VLLM_")
                    and env not in known
                    and not envs.is_scoped_env(env)
                ):
                    if hard_fail:
                        raise ValueError(
                            f"Unknown vLLM environment variable detected: {env}"
                        )
                    logger.warning(
                        "Unknown vLLM environment variable detected: %s", env
                    )

    IluPlatform.__name__ = "IluPlatform"
    IluPlatform.__qualname__ = "IluPlatform"
    return IluPlatform


IluPlatform = _make_iluvatar_platform()
