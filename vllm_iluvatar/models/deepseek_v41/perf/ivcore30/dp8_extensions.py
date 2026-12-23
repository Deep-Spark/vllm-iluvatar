# SPDX-License-Identifier: Apache-2.0
"""Register DeepSeek-V4.1 DP8 prefill implementations with generic extension points."""

from __future__ import annotations

import os

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import (
    dp8_getenv,
    dp8_perf_enabled,
)

_registered = False


class _LazyMoEExtension:
    def __init__(self, mx: bool = False) -> None:
        self._mx = mx
        self._implementation = None

    def _load(self):
        if self._implementation is None:
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_moe_backend

            self._implementation = (
                dp8_moe_backend.DP8MXMoEExtension
                if self._mx
                else dp8_moe_backend.DP8MoEExtension
            )
        return self._implementation

    def __getattr__(self, name):
        return getattr(self._load(), name)


_EXPLICIT_DP8_OPTIONS = (
    "DP8_FAST_OPS",
    "DP8_PREFILL_PACKED",
    "DP8_MIXED_PREFILL_PACKED",
    "DP8_T3_CE_AG",
    "DP8_T3_CE_RS2",
    "DP8_T3_MULTISIZE",
    "DP8_INDEXER_SHORTLIST",
    "DP8_P1_NSPLIT_W2",
    "P1_NSPLIT_W2",
    "DP8_LARGE_TWO_STRIPS",
    "DP8_SMALL_W2_MODE",
    "DP8_COMPACT_MOE",
    "DP8_RS2_MIXED",
)


def _dp8_requested() -> bool:
    if not dp8_perf_enabled():
        return False
    return any(
        os.environ.get(name, "").strip().lower() not in ("", "0", "false", "no", "off")
        for name in _EXPLICIT_DP8_OPTIONS
    )


def unregister_dp8_extensions() -> None:
    """Remove DP8 prefill extensions registered by ``register_dp8_extensions``."""
    global _registered
    if not _registered:
        return
    _registered = False

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.linear_extensions import (
        unregister_linear_extension,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        unregister_compute_extension,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.router.router_extensions import (
        unregister_router_extension,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        unregister_weight_finalize_hook,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common.fp8_input import (
        unregister_clamped_swiglu_quantizer,
    )
    from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
        unregister_indexer_topk,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_w2_strips import (
        prepare_w2_strips,
    )

    unregister_compute_extension("ixmm_fp4fp8")
    unregister_compute_extension("ixmm_mxfp4fp8")
    unregister_linear_extension()
    unregister_router_extension()
    unregister_weight_finalize_hook(prepare_w2_strips)
    unregister_indexer_topk()
    unregister_clamped_swiglu_quantizer()


def register_dp8_extensions() -> None:
    """Install model-side implementations when a DP8 prefill option is requested."""
    global _registered
    if _registered or not _dp8_requested():
        return
    _registered = True

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.linear_extensions import (
        register_linear_extension,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        register_compute_extension,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.router.router_extensions import (
        register_router_extension,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
        register_weight_finalize_hook,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_linear_ops import (
        DP8LinearExtension,
        DP8RouterExtension,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_w2_strips import (
        prepare_w2_strips,
    )

    register_compute_extension("ixmm_fp4fp8", _LazyMoEExtension())
    register_compute_extension("ixmm_mxfp4fp8", _LazyMoEExtension(mx=True))
    register_linear_extension(DP8LinearExtension)
    register_router_extension(DP8RouterExtension)
    register_weight_finalize_hook(prepare_w2_strips)

    if dp8_getenv("DP8_INDEXER_SHORTLIST", "0") == "1":
        from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
            register_indexer_topk,
        )
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_indexer_shortlist import (
            indexer_mqa_topk_fp8,
        )

        register_indexer_topk(indexer_mqa_topk_fp8)

    if dp8_getenv("DP8_FAST_OPS", "0") == "1":
        from vllm_iluvatar.ilu_util.arch import is_ivcore30

        if is_ivcore30():
            from vllm_iluvatar.model_executor.layers.quantization.common.fp8_input import (
                register_clamped_swiglu_quantizer,
            )
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_fast_ops import (
                try_silu_clamp_fp8_fast,
            )

            register_clamped_swiglu_quantizer(try_silu_clamp_fp8_fast)
