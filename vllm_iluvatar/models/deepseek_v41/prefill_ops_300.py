# SPDX-License-Identifier: Apache-2.0
"""TG300 (ivcore30) Prefill-only (kv_producer) operator dispatch for DeepSeek-V4.1.

Strictly isolated to TG300 DeepSeek-V4.1 Push-PD ``kv_producer`` workers
(verified via ``is_tg300_push_pd_role(..., role="producer")`` which expands
``MultiConnector`` trees with ``iter_configured_kv_connectors``).

Decode (``kv_consumer``), draft, standalone mixed-mode, other models, and
``ivcore11`` paths never activate or dlopen any shared library from this
module. ``IluWorker.shutdown()`` calls :func:`deactivate_for_worker` so
same-process role/model switches always reset activation flags, unregister
hooks, and release the 512 MiB indexer scratch and KV scale caches.
"""

from __future__ import annotations

import ctypes as ct
from pathlib import Path

import ixformer.inference.functions as ixfshared
import torch
from vllm.logger import init_logger

from vllm_iluvatar.model_executor.layers.fused_moe.expand_hook import (
    register_moe_expand_fp8_hook,
)
from vllm_iluvatar.models.deepseek_v41.perf import is_tg300_push_pd_role
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    register_prefill_indexer_hook,
)

logger = init_logger(__name__)

_I = ct.c_int
_U = ct.c_uint
_P = ct.c_void_p
_I64 = ct.c_int64
_F32 = ct.c_float

_INDEXER_BUDGET_BYTES = 512 * (1 << 20)
_INDEXER_MAX_CONTEXT = 131072
_INDEXER_MAX_PREFILL_M = 8192

_LAYER1_ACTIVE: bool = False
_FMHA_ACTIVE: bool = False
_INDEXER_ACTIVE: bool = False
_MOE_B1_ACTIVE: bool = False
_QWRITE_ACTIVE: bool = False
_MHC_ACTIVE: bool = False
_ENGRAM_ACTIVE: bool = False
_ENGRAM_CTAS: int = 48

_LIB_FMHA = None
_FN_FMHA = None
_LIB_INDEXER = None
_FN_INDEXER = None
_LIB_MOE_B1 = None
_FN_MOE_B1 = None
_LIB_QWRITE = None
_FN_QWRITE = None
_LIB_MHC = None
_FN_MHC_K1 = None
_FN_MHC_K2 = None
_LIB_ENGRAM = None
_FN_ENGRAM = None

_KV_SCALE_DEV_CACHE: dict[tuple[int, float], torch.Tensor] = {}
_INDEXER_SCRATCH_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def layer1_active() -> bool:
    return _LAYER1_ACTIVE


def fmha_active() -> bool:
    return _FMHA_ACTIVE


def indexer_active() -> bool:
    return _INDEXER_ACTIVE


def moe_b1_active() -> bool:
    return _MOE_B1_ACTIVE


def qwrite_active() -> bool:
    return _QWRITE_ACTIVE


def mhc_active() -> bool:
    return _MHC_ACTIVE


def engram_active() -> bool:
    return _ENGRAM_ACTIVE


def deactivate_for_worker() -> None:
    """Reset all worker-scoped activation flags, hooks, and GPU scratch caches."""
    global _LAYER1_ACTIVE, _FMHA_ACTIVE, _INDEXER_ACTIVE, _MOE_B1_ACTIVE, _QWRITE_ACTIVE
    global _MHC_ACTIVE, _ENGRAM_ACTIVE, _ENGRAM_CTAS
    global _LIB_FMHA, _FN_FMHA, _LIB_INDEXER, _FN_INDEXER
    global _LIB_MOE_B1, _FN_MOE_B1, _LIB_QWRITE, _FN_QWRITE
    global _LIB_MHC, _FN_MHC_K1, _FN_MHC_K2, _LIB_ENGRAM, _FN_ENGRAM

    _LAYER1_ACTIVE = False
    _FMHA_ACTIVE = False
    _INDEXER_ACTIVE = False
    _MOE_B1_ACTIVE = False
    _QWRITE_ACTIVE = False
    _MHC_ACTIVE = False
    _ENGRAM_ACTIVE = False
    _ENGRAM_CTAS = 48

    _LIB_FMHA = None
    _FN_FMHA = None
    _LIB_INDEXER = None
    _FN_INDEXER = None
    _LIB_MOE_B1 = None
    _FN_MOE_B1 = None
    _LIB_QWRITE = None
    _FN_QWRITE = None
    _LIB_MHC = None
    _FN_MHC_K1 = None
    _FN_MHC_K2 = None
    _LIB_ENGRAM = None
    _FN_ENGRAM = None

    _KV_SCALE_DEV_CACHE.clear()
    _INDEXER_SCRATCH_CACHE.clear()
    register_moe_expand_fp8_hook(None)
    register_prefill_indexer_hook(None, opt_512m=False)


def _resolve_prefill_lib_dir(override: str) -> Path | None:
    """Discover the directory containing ``prefill_*.so`` libraries."""
    if override:
        return Path(override)
    try:
        from dsv41_kernels.ivcore30 import prefill as prefill_pkg

        return Path(prefill_pkg.PREFILL_LIB_DIR)
    except Exception:
        return None


def _get_kv_scale_dev(
    device: torch.device, kv_scale: float | torch.Tensor
) -> torch.Tensor:
    if isinstance(kv_scale, torch.Tensor):
        if (
            kv_scale.is_cuda
            and kv_scale.dtype == torch.float32
            and kv_scale.numel() == 1
        ):
            return kv_scale
        val = float(kv_scale.item())
    else:
        val = float(kv_scale)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, val)
    t = _KV_SCALE_DEV_CACHE.get(key)
    if t is None:
        t = torch.tensor([val], dtype=torch.float32, device=device)
        _KV_SCALE_DEV_CACHE[key] = t
    return t


def _get_indexer_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    pair = _INDEXER_SCRATCH_CACHE.get(dev_idx)
    if pair is None:
        logits_buf = torch.empty(
            (_INDEXER_BUDGET_BYTES,), dtype=torch.uint8, device=device
        )
        int_buf = torch.empty((1 << 19,), dtype=torch.int32, device=device)  # 2 MiB
        pair = (logits_buf, int_buf)
        _INDEXER_SCRATCH_CACHE[dev_idx] = pair
    return pair


def activate_for_worker(vllm_config, device: torch.device | None = None) -> None:
    """Activate TG300 prefill-only custom ops for Push-PD ``kv_producer`` workers.

    Always resets prior state first so same-process role transitions (e.g.,
    ``P -> D``) never leak active flags or hooks. When running against a slim
    ``dsv41_kernels`` wheel that omits IxFormer-coupled ``.so`` files, missing
    libraries degrade cleanly to the default path unless
    ``VLLM_ILU_PREFILL_OPS_300_STRICT=1`` is set.
    """
    global _LAYER1_ACTIVE, _FMHA_ACTIVE, _INDEXER_ACTIVE, _MOE_B1_ACTIVE, _QWRITE_ACTIVE
    global _MHC_ACTIVE, _ENGRAM_ACTIVE, _ENGRAM_CTAS
    global _LIB_FMHA, _FN_FMHA, _LIB_INDEXER, _FN_INDEXER
    global _LIB_MOE_B1, _FN_MOE_B1, _LIB_QWRITE, _FN_QWRITE
    global _LIB_MHC, _FN_MHC_K1, _FN_MHC_K2, _LIB_ENGRAM, _FN_ENGRAM

    deactivate_for_worker()

    if not is_tg300_push_pd_role(vllm_config, role="producer"):
        return

    from vllm_iluvatar import envs as ilu_envs

    want_l1 = bool(ilu_envs.VLLM_ILU_PREFILL_OPS_300)
    want_mhc = bool(ilu_envs.VLLM_ILU_PREFILL_MHC_FUSE_300)
    want_engram = bool(ilu_envs.VLLM_ILU_PREFILL_ENGRAM_OPT_300)
    if not want_l1 and not want_mhc and not want_engram:
        return

    strict = bool(ilu_envs.VLLM_ILU_PREFILL_OPS_300_STRICT)
    lib_dir = _resolve_prefill_lib_dir(ilu_envs.VLLM_ILU_PREFILL_OPS_300_LIB_DIR)
    if lib_dir is None or not lib_dir.is_dir():
        msg = (
            "TG300 prefill ops requested but dsv41_kernels.ivcore30.prefill "
            f"library directory was not found (lib_dir={lib_dir})"
        )
        if strict:
            raise FileNotFoundError(msg)
        logger.info("%s; falling back to default prefill operators", msg)
        return

    missing: list[str] = []
    activated: list[str] = []

    if want_l1:
        fmha_so = lib_dir / "prefill_fmha.so"
        if fmha_so.is_file():
            _LIB_FMHA = ct.CDLL(str(fmha_so))
            _FN_FMHA = _LIB_FMHA.fmhadsa_run
            _FN_FMHA.argtypes = (
                [_I, _I, _I, _P, _P, _I, _I, _P, _P, _P]
                + [_P, _U, _I, _I, _I, _P, _I, _P, _U, _P] * 2
                + [_P, _P, _I, _P]
            )
            _FN_FMHA.restype = _I
            _FMHA_ACTIVE = True
            activated.append("prefill_fmha.so")
        else:
            missing.append(str(fmha_so))

        idx_so = lib_dir / "prefill_indexer.so"
        if idx_so.is_file():
            _LIB_INDEXER = ct.CDLL(str(idx_so))
            _FN_INDEXER = _LIB_INDEXER.indexer_fused_run
            _FN_INDEXER.argtypes = (
                [_I] + [_P] * 12 + [_I] * 5 + [_I64] + [_I] * 7 + [_P]
            )
            _FN_INDEXER.restype = _I
            if device is not None and getattr(device, "type", None) == "cuda":
                _get_indexer_scratch(device)
            _INDEXER_ACTIVE = True
            register_prefill_indexer_hook(maybe_prefill_indexer, opt_512m=True)
            activated.append("prefill_indexer.so")
        else:
            missing.append(str(idx_so))

        moe_so = lib_dir / "prefill_moe_b1.so"
        if moe_so.is_file():
            _LIB_MOE_B1 = ct.CDLL(str(moe_so))
            _FN_MOE_B1 = _LIB_MOE_B1.moe_reuse_run
            _FN_MOE_B1.argtypes = [_I] + [_P] * 7 + [_I] * 4 + [_P]
            _FN_MOE_B1.restype = _I
            _MOE_B1_ACTIVE = True
            register_moe_expand_fp8_hook(maybe_prefill_moe_expand_fp8)
            activated.append("prefill_moe_b1.so")
        else:
            missing.append(str(moe_so))

        qw_so = lib_dir / "prefill_qwrite.so"
        if qw_so.is_file():
            _LIB_QWRITE = ct.CDLL(str(qw_so))
            _FN_QWRITE = _LIB_QWRITE.qwrite_run
            _FN_QWRITE.argtypes = (
                [_I]
                + [_P] * 3
                + [_I64] * 2
                + [_I, _F32, _P, _I, _P, _I, _P]
                + [_I64] * 2
                + [_I, _P, _P, _I, _P]
            )
            _FN_QWRITE.restype = _I
            _QWRITE_ACTIVE = True
            activated.append("prefill_qwrite.so")
        else:
            missing.append(str(qw_so))

        _LAYER1_ACTIVE = (
            _FMHA_ACTIVE or _INDEXER_ACTIVE or _MOE_B1_ACTIVE or _QWRITE_ACTIVE
        )

    if want_mhc:
        mhc_so = lib_dir / "prefill_mhc.so"
        if mhc_so.is_file():
            _LIB_MHC = ct.CDLL(str(mhc_so))
            _FN_MHC_K1 = _LIB_MHC.prefill_mhc_post_collapse_norm_run
            _FN_MHC_K1.argtypes = [_P] * 11 + [_I, _I, _F32, _P]
            _FN_MHC_K1.restype = _I

            _FN_MHC_K2 = _LIB_MHC.prefill_mhc_sinkhorn_run
            _FN_MHC_K2.argtypes = [_P] * 7 + [_I, _F32, _F32, _F32, _F32, _I, _P]
            _FN_MHC_K2.restype = _I

            _MHC_ACTIVE = True
            activated.append("prefill_mhc.so")
        else:
            missing.append(str(mhc_so))

    if want_engram:
        eng_so = lib_dir / "prefill_engram.so"
        if eng_so.is_file():
            _LIB_ENGRAM = ct.CDLL(str(eng_so))
            _FN_ENGRAM = _LIB_ENGRAM.prefill_engram_lookup_run
            _FN_ENGRAM.argtypes = [_P] * 4 + [_I64, _I64] + [_I] * 5 + [_P]
            _FN_ENGRAM.restype = _I
            _ENGRAM_CTAS = int(ilu_envs.VLLM_ILU_PREFILL_ENGRAM_CTAS)
            _ENGRAM_ACTIVE = True
            activated.append("prefill_engram.so")
        else:
            missing.append(str(eng_so))

    if missing:
        if strict:
            deactivate_for_worker()
            raise FileNotFoundError(
                f"VLLM_ILU_PREFILL_OPS_300_STRICT=1 but missing prefill libraries: {missing}"
            )
        logger.info(
            "TG300 Prefill ops missing optional libraries in %s (graceful fallback): %s",
            lib_dir,
            [Path(p).name for p in missing],
        )

    if activated:
        logger.info(
            "TG300 Prefill ops ACTIVE (kv_producer only, lib_dir=%s, engram_ctas=%d): %s",
            lib_dir,
            _ENGRAM_CTAS,
            activated,
        )


def maybe_prefill_fmha(
    q_fp8: torch.Tensor,
    q_scale: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_idx: torch.Tensor,
    output: torch.Tensor,
    scale: float,
    kv_scale: float | torch.Tensor,
    swa_lens: torch.Tensor,
    attn_sink: torch.Tensor | None,
    extra_cache: torch.Tensor | None,
    extra_idx: torch.Tensor | None,
    extra_lens: torch.Tensor | None,
) -> bool:
    if not _FMHA_ACTIVE or _FN_FMHA is None:
        return False
    if (
        q_fp8.ndim != 3
        or q_fp8.shape[0] < 512
        or q_fp8.shape[1] != 64
        or q_fp8.shape[2] != 512
        or q_fp8.dtype != torch.float8_e4m3fn
        or not q_fp8.is_contiguous()
    ):
        return False
    if (
        q_scale.dtype != torch.float32
        or not q_scale.is_contiguous()
        or q_scale.numel() != q_fp8.shape[0]
    ):
        return False
    if (
        output.dtype != torch.bfloat16
        or output.shape != q_fp8.shape
        or not output.is_contiguous()
    ):
        return False
    if abs(float(scale) - (512.0**-0.5)) > 1e-7:
        return False
    T = q_fp8.shape[0]
    if (
        swa_cache.ndim != 3
        or swa_cache.dtype != torch.float8_e4m3fn
        or swa_cache.shape[2] != 512
        or swa_cache.stride(2) != 1
        or swa_cache.stride(1) != 512
        or swa_cache.stride(0) != swa_cache.shape[1] * 512
    ):
        return False
    slots = swa_cache.shape[0] * swa_cache.shape[1]
    if slots > (1 << 31) - 1:
        return False
    if (
        swa_idx.ndim != 2
        or swa_idx.dtype != torch.int32
        or swa_idx.shape != (T, 128)
        or swa_idx.stride(1) != 1
        or swa_lens.dtype != torch.int32
        or not swa_lens.is_contiguous()
        or swa_lens.numel() != T
    ):
        return False
    if attn_sink is not None and (
        attn_sink.dtype != torch.float32
        or not attn_sink.is_contiguous()
        or attn_sink.numel() != 64
    ):
        return False

    has_extra = extra_cache is not None
    if has_extra:
        if (
            extra_idx is None
            or extra_lens is None
            or extra_cache.ndim != 3
            or extra_cache.dtype != torch.float8_e4m3fn
            or extra_cache.shape[2] != 512
            or extra_cache.stride(2) != 1
            or extra_cache.stride(1) != 512
            or extra_cache.stride(0) != extra_cache.shape[1] * 512
            or extra_idx.ndim != 2
            or extra_idx.dtype != torch.int32
            or extra_idx.shape != (T, 512)
            or extra_idx.stride(1) != 1
            or extra_lens.dtype != torch.int32
            or not extra_lens.is_contiguous()
            or extra_lens.numel() != T
        ):
            return False
        extra_slots = extra_cache.shape[0] * extra_cache.shape[1]
        if extra_slots > (1 << 31) - 1:
            return False
        e_args = (
            extra_cache.data_ptr(),
            extra_slots,
            extra_cache.shape[1],
            extra_cache.shape[1],
            extra_cache.shape[0],
            extra_idx.data_ptr(),
            extra_idx.stride(0),
            None,
            512,
            extra_lens.data_ptr(),
        )
        mode = 5
    else:
        e_args = (None, 0, 0, 0, 0, None, 0, None, 0, None)
        mode = 4

    kv_dev = _get_kv_scale_dev(q_fp8.device, kv_scale)
    stream = torch.cuda.current_stream(q_fp8.device).cuda_stream
    rc = _FN_FMHA(
        mode,
        T,
        64,
        q_fp8.data_ptr(),
        q_scale.data_ptr(),
        1,
        1,
        kv_dev.data_ptr(),
        attn_sink.data_ptr() if attn_sink is not None else None,
        output.data_ptr(),
        swa_cache.data_ptr(),
        slots,
        swa_cache.shape[1],
        swa_cache.shape[1],
        swa_cache.shape[0],
        swa_idx.data_ptr(),
        swa_idx.stride(0),
        None,
        128,
        swa_lens.data_ptr(),
        *e_args,
        None,
        None,
        1,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"prefill_fmha.so fmhadsa_run failed with cuda error {rc}")
    logger.info_once(
        "TG300 Prefill FMHA active (mode=%d, T=%d, dual=%s)", mode, T, has_extra
    )
    return True


def maybe_prefill_indexer(
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    max_context_len: int,
    valid_lens: torch.Tensor | None,
    previous_extent: torch.Tensor | None,
    is_prefill: bool,
) -> bool:
    if not _INDEXER_ACTIVE or _FN_INDEXER is None:
        return False
    if not is_prefill or previous_extent is not None or valid_lens is None:
        return False
    if (
        topk_tokens != 512
        or max_context_len <= 0
        or max_context_len > _INDEXER_MAX_CONTEXT
    ):
        return False
    if (
        q.ndim != 3
        or q.dtype != torch.float8_e4m3fn
        or not q.is_contiguous()
        or q.shape[0] < 256
        or q.shape[1] != 32
        or q.shape[2] != 128
    ):
        return False
    T = q.shape[0]
    batch = int(cu_seqlens_q.numel()) - 1
    if batch <= 0 or int(cu_seqlens_kv.numel()) != batch + 1:
        return False
    if (
        kv_cache.ndim != 3
        or kv_cache.dtype != torch.uint8
        or kv_cache.shape[2] != 132
        or kv_cache.stride(2) != 1
        or kv_cache.stride(1) != 132
    ):
        return False
    if (
        weights.dtype != torch.float32
        or not weights.is_contiguous()
        or weights.shape != (T, 32)
        or topk_indices_buffer.dtype != torch.int32
        or not topk_indices_buffer.is_contiguous()
        or topk_indices_buffer.shape != (T, 512)
    ):
        return False
    if (
        cu_seqlens_q.dtype != torch.int32
        or cu_seqlens_kv.dtype != torch.int32
        or block_table.dtype != torch.int32
        or valid_lens.dtype != torch.int32
        or cu_seqlen_ks.dtype != torch.int32
        or cu_seqlen_ke.dtype != torch.int32
        or not cu_seqlens_q.is_contiguous()
        or not cu_seqlens_kv.is_contiguous()
        or block_table.ndim != 2
        or block_table.stride(1) != 1
        or not valid_lens.is_contiguous()
        or not cu_seqlen_ks.is_contiguous()
        or not cu_seqlen_ke.is_contiguous()
    ):
        return False

    logits_row_stride = ((max_context_len + 31) // 32) * 32
    row_bytes = logits_row_stride * 2
    full_bytes = T * row_bytes
    if full_bytes > _INDEXER_BUDGET_BYTES and batch != 1:
        return False
    if batch == 1 and full_bytes > _INDEXER_BUDGET_BYTES:
        sub_m_cap = max(256, min(4096, ((_INDEXER_BUDGET_BYTES // row_bytes) // 8) * 8))
        if sub_m_cap * row_bytes > _INDEXER_BUDGET_BYTES:
            return False

    logits_buf, int_buf = _get_indexer_scratch(q.device)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    rc = _FN_INDEXER(
        1,
        q.data_ptr(),
        kv_cache.data_ptr(),
        weights.data_ptr(),
        cu_seqlens_q.data_ptr(),
        cu_seqlens_kv.data_ptr(),
        block_table.data_ptr(),
        valid_lens.data_ptr(),
        cu_seqlen_ks.data_ptr(),
        cu_seqlen_ke.data_ptr(),
        topk_indices_buffer.data_ptr(),
        logits_buf.data_ptr(),
        int_buf.data_ptr(),
        batch,
        T,
        32,
        128,
        kv_cache.shape[1],
        kv_cache.stride(0),
        block_table.stride(0),
        logits_row_stride,
        int(max_q_len),
        int(max_kv_len),
        int(max_context_len),
        512,
        1,
        stream,
    )
    if rc != 0:
        raise RuntimeError(
            f"prefill_indexer.so indexer_fused_run failed with cuda error {rc}"
        )
    logger.info_once(
        "TG300 Prefill Indexer Opt-512MiB active (T=%d, batch=%d, ctx=%d)",
        T,
        batch,
        max_context_len,
    )
    return True


def maybe_prefill_moe_expand_fp8(
    x: torch.Tensor,
    src_to_dst: torch.Tensor,
    dst_to_src: torch.Tensor,
    top_k: int,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _MOE_B1_ACTIVE or _FN_MOE_B1 is None:
        return None
    if expert_map is not None or top_k != 6:
        return None
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape[0] < 512
        or x.shape[1] != 5120
    ):
        return None
    T = x.shape[0]
    M = T * top_k
    if (
        src_to_dst.dtype != torch.int32
        or dst_to_src.dtype != torch.int32
        or not src_to_dst.is_contiguous()
        or not dst_to_src.is_contiguous()
        or src_to_dst.numel() != M
        or dst_to_src.numel() != M
    ):
        return None

    out_q = torch.empty((M, 5120), dtype=torch.float8_e4m3fn, device=x.device)
    out_s = torch.empty((M,), dtype=torch.float32, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = _FN_MOE_B1(
        2,
        x.data_ptr(),
        dst_to_src.data_ptr(),
        src_to_dst.data_ptr(),
        out_q.data_ptr(),
        out_s.data_ptr(),
        0,
        0,
        T,
        5120,
        6,
        1,
        stream,
    )
    if rc != 0:
        raise RuntimeError(
            f"prefill_moe_b1.so moe_reuse_run failed with cuda error {rc}"
        )
    logger.info_once("TG300 Prefill MoE B1 mode2 active (T=%d, H=5120, K=6)", T)
    return out_q, out_s


def maybe_prefill_qwrite(
    q: torch.Tensor,
    kv: torch.Tensor,
    cache: torch.Tensor,
    kv_scale: float,
    slots: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_fp8: torch.Tensor,
    q_scale: torch.Tensor,
) -> bool:
    if not _QWRITE_ACTIVE or _FN_QWRITE is None:
        return False
    n = q.shape[0]
    if (
        n < 512
        or q.ndim != 3
        or q.shape != (n, 64, 512)
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or kv.ndim != 2
        or kv.shape != (n, 512)
        or kv.dtype != torch.bfloat16
        or not kv.is_contiguous()
    ):
        return False
    if (
        cache.ndim != 3
        or cache.dtype != torch.float8_e4m3fn
        or cache.shape[2] != 512
        or cache.stride(2) != 1
        or cache.stride(1) != 512
    ):
        return False
    if (
        not slots.is_contiguous()
        or slots.numel() < n
        or slots.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
        or positions.numel() < n
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        cos_sin.ndim != 2
        or cos_sin.dtype != torch.float32
        or cos_sin.shape[1] != 64
        or not cos_sin.is_contiguous()
        or q_fp8.dtype != torch.float8_e4m3fn
        or q_fp8.shape != (n, 64, 512)
        or not q_fp8.is_contiguous()
        or q_scale.dtype != torch.float32
        or q_scale.numel() != n
        or not q_scale.is_contiguous()
    ):
        return False

    s64 = 1 if slots.dtype == torch.int64 else 0
    p64 = 1 if positions.dtype == torch.int64 else 0
    stream = torch.cuda.current_stream(q.device).cuda_stream
    rc = _FN_QWRITE(
        1,
        q.data_ptr(),
        kv.data_ptr(),
        cache.data_ptr(),
        cache.shape[0],
        cache.stride(0) * cache.element_size(),
        cache.shape[1],
        float(kv_scale),
        slots.data_ptr(),
        s64,
        positions.data_ptr(),
        p64,
        cos_sin.data_ptr(),
        cos_sin.stride(0),
        cos_sin.shape[0],
        n,
        q_fp8.data_ptr(),
        q_scale.data_ptr(),
        1,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"prefill_qwrite.so qwrite_run failed with cuda error {rc}")
    logger.info_once(
        "TG300 Prefill QWrite D mode1 active (T=%d, skip BF16 Q writeback)", n
    )
    return True


def maybe_prefill_mhc_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_in: torch.Tensor,
    comb_in: torch.Tensor,
    pre_in: torch.Tensor,
    hc_fn_io: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    post_mult: float,
    sinkhorn_iters: int,
    want_fp8: bool,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]
    | None
):
    if not _MHC_ACTIVE or _FN_MHC_K1 is None or _FN_MHC_K2 is None:
        return None
    T = x.shape[0]
    if (
        T < 256
        or x.ndim != 2
        or x.shape[1] != 5120
        or x.dtype != torch.bfloat16
        or residual.ndim != 3
        or residual.shape != (T, 4, 5120)
        or residual.dtype != torch.bfloat16
        or hc_fn_io.shape != (24, 20480)
        or hc_fn_io.dtype != torch.bfloat16
        or hc_scale.dtype != torch.float32
        or hc_base.dtype != torch.float32
        or norm_weight.dtype != torch.bfloat16
        or norm_weight.shape != (5120,)
    ):
        return None

    x = x.contiguous()
    residual = residual.contiguous()
    post_in = post_in.contiguous()
    comb_in = comb_in.contiguous()
    pre_in = pre_in.contiguous()
    hc_fn_io = hc_fn_io.contiguous()
    hc_scale = hc_scale.contiguous()
    hc_base = hc_base.contiguous()
    norm_weight = norm_weight.contiguous()

    dev = x.device
    res_out = torch.empty_like(residual)
    sqr_out = torch.empty((T,), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, 5120), dtype=torch.bfloat16, device=dev)
    if want_fp8:
        fp8_out = torch.empty((T, 5120), dtype=torch.float8_e4m3fn, device=dev)
        sc_out = torch.empty((T,), dtype=torch.float32, device=dev)
        fp8_ptr = fp8_out.data_ptr()
        sc_ptr = sc_out.data_ptr()
    else:
        fp8_out = None
        sc_out = None
        fp8_ptr = 0
        sc_ptr = 0

    stream = torch.cuda.current_stream(dev).cuda_stream
    rc1 = _FN_MHC_K1(
        x.data_ptr(),
        residual.data_ptr(),
        post_in.data_ptr(),
        comb_in.data_ptr(),
        pre_in.data_ptr(),
        norm_weight.data_ptr(),
        res_out.data_ptr(),
        sqr_out.data_ptr(),
        h_out.data_ptr(),
        fp8_ptr,
        sc_ptr,
        T,
        1 if want_fp8 else 0,
        float(norm_eps),
        stream,
    )
    if rc1 != 0:
        raise RuntimeError(
            f"prefill_mhc.so post_collapse_norm_run failed with cuda error {rc1}"
        )

    mixes = ixfshared.linear(res_out.view(T, 20480), hc_fn_io)
    next_pre = torch.empty((T, 4), dtype=torch.float32, device=dev)
    next_post = torch.empty((T, 4), dtype=torch.float32, device=dev)
    next_comb = torch.empty((T, 4, 4), dtype=torch.float32, device=dev)
    rc2 = _FN_MHC_K2(
        mixes.data_ptr(),
        sqr_out.data_ptr(),
        hc_scale.data_ptr(),
        hc_base.data_ptr(),
        next_pre.data_ptr(),
        next_post.data_ptr(),
        next_comb.data_ptr(),
        T,
        float(norm_eps),
        float(hc_eps),
        float(hc_eps),
        float(post_mult),
        int(sinkhorn_iters),
        stream,
    )
    if rc2 != 0:
        raise RuntimeError(f"prefill_mhc.so sinkhorn_run failed with cuda error {rc2}")
    logger.info_once(
        "TG300 Prefill mHC fused post+collapse+norm active (T=%d, want_fp8=%s)",
        T,
        want_fp8,
    )
    return res_out, next_post, next_comb, h_out, next_pre, fp8_out, sc_out


def maybe_prefill_engram_lookup(
    hashes: torch.Tensor,
    dev_weight: torch.Tensor,
    dev_scale: torch.Tensor,
    rows: torch.Tensor,
    start_idx: int,
    end_idx: int,
    head_start: int,
    local_cols: int,
) -> bool:
    if not _ENGRAM_ACTIVE or _FN_ENGRAM is None:
        return False
    if hashes.ndim != 2 or hashes.shape[0] < 256:
        return False
    T, n_hash_cols = int(hashes.shape[0]), int(hashes.shape[1])
    if (
        hashes.dtype != torch.int32
        or not hashes.is_contiguous()
        or head_start < 0
        or local_cols <= 0
        or head_start + local_cols > n_hash_cols
        or end_idx <= start_idx
    ):
        return False
    if (
        dev_weight.ndim != 2
        or dev_weight.shape[1] != 256
        or dev_weight.dtype != torch.float8_e4m3fn
        or not dev_weight.is_contiguous()
        or (dev_weight.data_ptr() & 3) != 0
        or dev_scale.ndim != 2
        or dev_scale.shape[1] != 8
        or dev_scale.dtype != torch.uint8
        or not dev_scale.is_contiguous()
        or rows.ndim != 3
        or rows.shape != (T, local_cols, 256)
        or rows.dtype != torch.bfloat16
        or not rows.is_contiguous()
        or (rows.data_ptr() & 7) != 0
    ):
        return False
    stream = torch.cuda.current_stream(rows.device).cuda_stream
    rc = _FN_ENGRAM(
        hashes.data_ptr(),
        dev_weight.data_ptr(),
        dev_scale.data_ptr(),
        rows.data_ptr(),
        int(start_idx),
        int(end_idx),
        T,
        n_hash_cols,
        int(head_start),
        int(local_cols),
        _ENGRAM_CTAS,
        stream,
    )
    if rc != 0:
        raise RuntimeError(
            f"prefill_engram.so prefill_engram_lookup_run failed with cuda error {rc}"
        )
    logger.info_once(
        "TG300 Prefill Engram capped-persistent active (T=%d, local_cols=%d, ctas=%d)",
        T,
        local_cols,
        _ENGRAM_CTAS,
    )
    return True
