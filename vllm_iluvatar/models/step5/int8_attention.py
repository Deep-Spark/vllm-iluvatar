# SPDX-License-Identifier: Apache-2.0
"""Step-5 INT8 paged GQA attention backend, companion-plane binding, and V scales.

Isolates all Step-5 MR INT8 D192 GQA behavior inside ``models/step5/`` so
``IluFlashAttentionBackend`` and ``IluFlashAttentionImpl`` remain completely
untouched for non-Step-5 models and legacy env-gated KV quantization.
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType
from typing import Any, ClassVar

import torch
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backend import AttentionImpl, MultipleOf
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_iluvatar.config.ilu_kv import KvPlan
from vllm_iluvatar.ilu_util.arch import is_ivcore11
from vllm_iluvatar.v1.attention.backends.ilu_flash_attn import (
    IluFlashAttentionBackend,
    IluFlashAttentionDecodeMetadata,
    IluFlashAttentionMetadata,
    IluFlashAttentionMetadataBuilder,
)
from vllm_iluvatar.v1.attention.paged_int8 import (
    borrow_workspace_tensors,
    has_ixattn_capability,
)
from vllm_iluvatar.v1.core.companion_kv_specs import (
    CompanionFullAttentionSpec,
    CompanionSlidingWindowSpec,
)

from .kv_descriptor import (
    MR_INT8_GQA_TOKENWISE_V,
    STEP5_INT8_HEAD_DIM,
)
from .v_scale import Step5FirstVScale, load_static_v_scale

logger = init_logger(__name__)


def _layer_scale_id(prefix: str, *, is_draft: bool) -> str:
    layer_idx = extract_layer_index(prefix)
    return f"mtp.{layer_idx}" if is_draft else str(layer_idx)


class Step5Int8GqaImpl(AttentionImpl):
    """Step-5 D192 MR INT8 paged GQA implementation using companion planes."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | tuple[int, int] | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: str = "decoder",
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        *,
        plan: KvPlan,
        prefix: str = "",
        is_draft: bool = False,
    ) -> None:
        if head_size != STEP5_INT8_HEAD_DIM:
            raise ValueError(
                f"Step-5 INT8 GQA requires head_size == {STEP5_INT8_HEAD_DIM}, "
                f"got {head_size}"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.alibi_slopes = alibi_slopes
        if isinstance(sliding_window, int):
            self.sliding_window: tuple[int, int] | None = (sliding_window - 1, 0)
        else:
            self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = logits_soft_cap or 0.0
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.sinks = sinks
        self.plan = plan
        self.prefix = prefix
        self.is_draft = is_draft
        self.scale_mode = plan.scale_mode
        self.scale_path = plan.scale_path
        self.use_tokenwise_v = plan.cache_dtype_tag == MR_INT8_GQA_TOKENWISE_V
        self._static_v_scale: torch.Tensor | None = None
        self._first_v_scale_state: Step5FirstVScale | None = None

    def _bind_v_scale(self, device: torch.device) -> None:
        if self.use_tokenwise_v:
            return
        assert self.scale_path is not None
        shape = (self.num_kv_heads, self.head_size)
        tp_rank = get_tensor_model_parallel_rank()
        if self.scale_mode == "static":
            self._static_v_scale = load_static_v_scale(
                self.scale_path,
                tp_rank=tp_rank,
                layer_id=_layer_scale_id(self.prefix, is_draft=self.is_draft),
                shape=shape,
            ).to(device=device)
        elif self.scale_mode == "first":
            self._first_v_scale_state = Step5FirstVScale(
                Path(self.scale_path),
                tp_rank,
                _layer_scale_id(self.prefix, is_draft=self.is_draft),
            )
            self._static_v_scale = torch.ones(shape, dtype=torch.float32, device=device)
        else:
            raise RuntimeError(f"Unexpected Step-5 V scale mode {self.scale_mode!r}")

    def _get_static_v_scale(self, device: torch.device) -> torch.Tensor:
        scale = self._static_v_scale
        if scale is None or scale.device != device:
            raise RuntimeError("Step-5 static V scale was not bound with its KV cache")
        return scale

    @staticmethod
    def _write_int8_rows(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        slots: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        key_scale_cache: torch.Tensor,
        value_scales: torch.Tensor,
        *,
        prefill: bool = False,
        write_kv: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from ixformer.inference.functions.ops.kv_cache.int8.paged_writers import (
            quantize_and_cache_qkv_int8,
        )

        q_codes = torch.empty_like(
            query, dtype=torch.int8, memory_format=torch.contiguous_format
        )
        q_scales = torch.empty(
            query.shape[:-1], dtype=torch.float32, device=query.device
        )
        prefill_scales = (
            torch.empty_like(q_scales.T, memory_format=torch.contiguous_format)
            if prefill
            else None
        )
        quantize_and_cache_qkv_int8(
            query,
            key,
            value,
            slots if write_kv else slots[:0],
            key_cache,
            value_cache,
            key_scale_cache,
            value_scale=value_scales if value_scales.ndim == 2 else None,
            value_scale_cache=value_scales if value_scales.ndim == 3 else None,
            q_codes=q_codes,
            q_scales=q_scales,
            prefill_q_scales=prefill_scales,
        )
        return q_codes, q_scales, prefill_scales if prefill else q_scales

    def _run_paged_gqa_int8(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        query_scale: torch.Tensor,
        key_scale_cache: torch.Tensor,
        value_scale_cache: torch.Tensor,
        *,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        q_token_lens: torch.Tensor,
        max_context_len: int,
        max_query_len: int,
        enable_cuda_graph: bool,
    ) -> None:
        if (
            not is_ivcore11()
            or key_cache.shape[-2] not in (16, 32)
            or self.alibi_slopes is not None
            or self.sinks is not None
            or self.logits_soft_cap
            or self.sliding_window not in (None, (-1, -1), (511, 0))
        ):
            raise ValueError(
                "Step-5 MR INT8 GQA requires ivcore11, page 16/32, and causal GQA"
            )
        from ixformer.inference.functions.ops.attn.paged.int8.paged_gqa_int8 import (
            paged_gqa_int8,
            paged_gqa_int8_workspace_size,
        )

        inputs = (
            query,
            key_cache,
            value_cache,
            block_table.contiguous(),
            context_lens.contiguous(),
            output,
        )
        options = dict(
            scale=self.scale,
            q_scales=query_scale.contiguous(),
            k_scales=key_scale_cache,
            v_scales=value_scale_cache,
            window=511 if self.sliding_window == (511, 0) else -1,
            max_context_len=max_context_len,
            q_token_offsets=q_token_lens.contiguous(),
            max_query_len=max_query_len,
            enable_cuda_graph=enable_cuda_graph,
        )
        workspace_size = paged_gqa_int8_workspace_size(*inputs, **options)
        if workspace_size:
            (workspace,) = borrow_workspace_tensors(
                ((workspace_size,), torch.uint8), device=query.device
            )
        else:
            workspace = None
        paged_gqa_int8(*inputs, workspace=workspace, **options)

    def _run_paged_fmha_int8(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        query_scale: torch.Tensor,
        key_scale_cache: torch.Tensor,
        value_scales: torch.Tensor,
        *,
        block_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_kv: int,
        is_causal: bool,
        tokenwise_v: bool,
    ) -> None:
        if (
            not is_ivcore11()
            or key_cache.shape[-2] not in (16, 32)
            or self.alibi_slopes is not None
            or self.sinks is not None
            or self.logits_soft_cap
        ):
            raise ValueError(
                "Step-5 MR INT8 paged FMHA requires ivcore11, page 16/32, and "
                "no alibi/sinks/softcap"
            )
        from ixformer.inference.functions.ops.attn.paged.int8.paged_fmha_int8 import (
            paged_fmha_int8,
        )

        if self.sliding_window is not None and self.sliding_window != (-1, -1):
            window_left, window_right = (
                int(self.sliding_window[0]),
                int(self.sliding_window[1]),
            )
        else:
            window_left, window_right = -1, -1

        logger.info_once(
            "Step-5 INT8 Prefill uses native MR paged FMHA (tokenwise_v=%s)",
            tokenwise_v,
        )
        paged_fmha_int8(
            query,
            key_cache,
            value_cache,
            block_table.contiguous(),
            cu_seqlens_q.contiguous(),
            cu_seqlens_kv.contiguous(),
            output,
            q_scales=query_scale.contiguous(),
            k_scales=key_scale_cache,
            v_scales=value_scales,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            softmax_scale=self.scale,
            is_causal=is_causal,
            window_left=window_left,
            window_right=window_right,
            global_window_size=0,
            tokenwise_v=tokenwise_v,
        )

    def _run_decode(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        query_scale: torch.Tensor,
        key_scale_cache: torch.Tensor,
        value_scale_cache: torch.Tensor,
        decode: IluFlashAttentionDecodeMetadata,
    ) -> None:
        logger.info_once("Step-5 INT8 Decode uses native MR GQA at head size 192")
        self._run_paged_gqa_int8(
            query,
            key_cache,
            value_cache,
            output,
            query_scale,
            key_scale_cache,
            value_scale_cache,
            context_lens=decode.seq_lens,
            block_table=decode.block_table,
            q_token_lens=decode.query_start_loc,
            max_context_len=decode.max_decode_seq_len,
            max_query_len=decode.max_query_len,
            enable_cuda_graph=decode.use_graph,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: IluFlashAttentionMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        del backend
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not supported")
        if attn_metadata is None:
            return output.fill_(0)

        planes = getattr(layer, "ilu_kv_companion_planes", None)
        if not isinstance(planes, dict):
            raise RuntimeError(
                f"Step-5 INT8 layer {self.prefix!r} is missing bound companion KV planes"
            )
        i8_key_cache = kv_cache
        i8_value_cache = planes["v_cache"]
        key_scale_cache = planes["k_scale"]
        num_blocks, num_kv_heads, block_size, head_size = i8_key_cache.shape
        if i8_value_cache.shape != i8_key_cache.shape or key_scale_cache.shape != (
            num_blocks,
            num_kv_heads,
            block_size,
        ):
            raise ValueError(
                f"Step-5 INT8 companion plane shape mismatch: K={tuple(i8_key_cache.shape)}, "
                f"V={tuple(i8_value_cache.shape)}, K_scale={tuple(key_scale_cache.shape)}"
            )

        active = attn_metadata.num_actual_tokens
        num_decode = attn_metadata.num_decode_tokens

        if self.use_tokenwise_v:
            if query.dtype != torch.bfloat16:
                raise ValueError(
                    "Step-5 tokenwise INT8 V requires bfloat16 query/output "
                    f"dtype (L2 paged_fmha_int8 only accepts BF16), got {query.dtype}"
                )
            if (
                not attn_metadata.causal
                or self.kv_sharing_target_layer_name is not None
            ):
                raise ValueError("Step-5 tokenwise V requires causal, per-layer KV")
            value_scale_cache = planes["v_scale"]
            has_prefill = attn_metadata.prefill is not None and active > num_decode
            int8_query, decode_q_scales, prefill_q_scales = self._write_int8_rows(
                query,
                key,
                value,
                attn_metadata.slot_mapping[:active],
                i8_key_cache,
                i8_value_cache,
                key_scale_cache,
                value_scale_cache,
                prefill=has_prefill,
            )
            if has_prefill:
                prefill = attn_metadata.prefill
                assert prefill is not None
                prefill_slice = slice(num_decode, active)
                self._run_paged_fmha_int8(
                    int8_query[prefill_slice],
                    i8_key_cache,
                    i8_value_cache,
                    output[prefill_slice],
                    prefill_q_scales[:, prefill_slice],
                    key_scale_cache,
                    value_scale_cache,
                    block_table=prefill.block_table,
                    cu_seqlens_q=prefill.query_start_loc,
                    cu_seqlens_kv=prefill.key_start_loc,
                    max_seqlen_q=prefill.max_query_len,
                    max_seqlen_kv=prefill.max_seq_len or attn_metadata.max_seq_len,
                    is_causal=attn_metadata.causal,
                    tokenwise_v=True,
                )
            if attn_metadata.decode is not None and num_decode > 0:
                self._run_decode(
                    int8_query[:num_decode],
                    i8_key_cache,
                    i8_value_cache,
                    output[:num_decode],
                    decode_q_scales[:num_decode],
                    key_scale_cache,
                    value_scale_cache,
                    attn_metadata.decode,
                )
            return output

        value_scale = self._get_static_v_scale(i8_key_cache.device)
        if self._first_v_scale_state is not None:
            self._first_v_scale_state.prepare(
                value[:active],
                attn_metadata.slot_mapping[:active],
                value_scale,
                slot_limit=num_blocks * block_size,
                num_prefills=attn_metadata.num_prefills,
                num_decode_tokens=num_decode,
            )

        decode_only = attn_metadata.num_decodes > 0 and attn_metadata.num_prefills == 0
        int8_query, decode_q_scales, prefill_q_scales = self._write_int8_rows(
            query,
            key,
            value,
            attn_metadata.slot_mapping[:active],
            i8_key_cache,
            i8_value_cache,
            key_scale_cache,
            value_scale,
            prefill=not decode_only,
            write_kv=self.kv_sharing_target_layer_name is None,
        )

        if attn_metadata.num_prefills > 0 and attn_metadata.prefill is not None:
            prefill = attn_metadata.prefill
            prefill_slice = slice(num_decode, active)
            if (
                is_ivcore11()
                and block_size in (16, 32)
                and self.alibi_slopes is None
                and self.sinks is None
                and not self.logits_soft_cap
                and query.dtype == torch.bfloat16
                and has_ixattn_capability("fmha_dense_mr_int8_tokenwise_v")
            ):
                self._run_paged_fmha_int8(
                    int8_query[prefill_slice],
                    i8_key_cache,
                    i8_value_cache,
                    output[prefill_slice],
                    prefill_q_scales[:, prefill_slice],
                    key_scale_cache,
                    value_scale,
                    block_table=prefill.block_table,
                    cu_seqlens_q=prefill.query_start_loc,
                    cu_seqlens_kv=prefill.key_start_loc,
                    max_seqlen_q=prefill.max_query_len,
                    max_seqlen_kv=prefill.max_seq_len or attn_metadata.max_seq_len,
                    is_causal=attn_metadata.causal,
                    tokenwise_v=False,
                )
            else:
                from ixformer.contrib.vllm_flash_attn import (
                    flash_attn_varlen_int8_func,
                )

                prefill_q = query[prefill_slice]
                sliding_window_size = (
                    list(self.sliding_window)
                    if self.sliding_window is not None
                    else (-1, -1)
                )
                flash_attn_varlen_int8_func(
                    q=int8_query[prefill_slice],
                    k=i8_key_cache,
                    v=i8_value_cache,
                    q_scale=prefill_q_scales[:, prefill_slice].contiguous(),
                    k_scale=key_scale_cache,
                    v_scale=value_scale,
                    cu_seqlens_q=prefill.query_start_loc,
                    cu_seqlens_k=prefill.key_start_loc,
                    max_seqlen_q=prefill.max_query_len,
                    max_seqlen_k=prefill.max_seq_len or attn_metadata.max_seq_len,
                    softmax_scale=self.scale,
                    causal=attn_metadata.causal,
                    window_size=sliding_window_size,
                    alibi_slopes=self.alibi_slopes,
                    softcap=self.logits_soft_cap,
                    out=output[num_decode : num_decode + prefill_q.shape[0]],
                    block_table=prefill.block_table,
                    output_dtype=query.dtype,
                )

        if attn_metadata.num_decodes > 0 and attn_metadata.decode is not None:
            self._run_decode(
                int8_query[:num_decode],
                i8_key_cache,
                i8_value_cache,
                output[:num_decode],
                decode_q_scales[:num_decode],
                key_scale_cache,
                value_scale,
                attn_metadata.decode,
            )
        return output


class Step5Int8GqaBackend(IluFlashAttentionBackend):
    """Step-5-only INT8 paged GQA attention backend (keeps FlashAttn clean)."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "int8",
        "auto",
        "bfloat16",
    ]

    @staticmethod
    def get_name() -> str:
        return "STEP5_INT8_GQA"

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...] | None:
        return (KVCacheLayout.LBHNC,)

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        if (
            kv_cache_spec is not None
            and getattr(kv_cache_spec, "cache_dtype_str", None)
            == MR_INT8_GQA_TOKENWISE_V
        ):
            return [16]
        return [16, 32]

    @staticmethod
    def get_impl_cls() -> type[Step5Int8GqaImpl]:
        return Step5Int8GqaImpl

    @staticmethod
    def get_builder_cls() -> type[IluFlashAttentionMetadataBuilder]:
        return IluFlashAttentionMetadataBuilder


def _step5_int8_cache_spec(attention: Any, vllm_config: Any) -> KVCacheSpec:
    plan: KvPlan = attention._step5_int8_plan
    block_size = vllm_config.cache_config.block_size
    if plan.cache_dtype_tag == MR_INT8_GQA_TOKENWISE_V and block_size != 16:
        raise ValueError(
            f"Step-5 tokenwise INT8 V requires block_size=16, got {block_size}"
        )
    if block_size not in (16, 32):
        raise ValueError(
            f"Step-5 INT8 GQA requires block_size in (16, 32), got {block_size}"
        )
    sliding_window = getattr(attention, "sliding_window", None)
    if sliding_window is not None and sliding_window != (-1, -1):
        window_val = (
            sliding_window[0] + 1
            if isinstance(sliding_window, tuple)
            else int(sliding_window)
        )
        return CompanionSlidingWindowSpec(
            block_size=block_size,
            num_kv_heads=attention.num_kv_heads,
            head_size=STEP5_INT8_HEAD_DIM,
            head_size_v=STEP5_INT8_HEAD_DIM,
            dtype=torch.int8,
            sliding_window=window_val,
            state_content_bytes=STEP5_INT8_HEAD_DIM,
            cache_dtype_str=plan.cache_dtype_tag,
        )
    return CompanionFullAttentionSpec(
        block_size=block_size,
        num_kv_heads=attention.num_kv_heads,
        head_size=STEP5_INT8_HEAD_DIM,
        head_size_v=STEP5_INT8_HEAD_DIM,
        dtype=torch.int8,
        state_content_bytes=STEP5_INT8_HEAD_DIM,
        cache_dtype_str=plan.cache_dtype_tag,
    )


def _bind_companion_kv_caches(attention: Any, planes: dict[str, torch.Tensor]) -> None:
    attention.impl._bind_v_scale(planes["v_cache"].device)
    attention.ilu_kv_companion_planes = planes


def _clear_companion_kv_caches(attention: Any) -> None:
    attention.ilu_kv_companion_planes = None
    attention.impl._static_v_scale = None
    attention.impl._first_v_scale_state = None


def configure_step5_int8_attention(
    attention: Any,
    plan: KvPlan,
    *,
    prefix: str,
    is_draft: bool = False,
) -> None:
    """Bind Step-5's INT8 backend, impl, immutable spec, and companion hooks."""
    old_impl = attention.impl
    attention._step5_int8_plan = plan
    attention.kv_cache_dtype = "int8"
    attention.attn_backend = Step5Int8GqaBackend
    attention.impl = Step5Int8GqaImpl(
        num_heads=old_impl.num_heads,
        head_size=old_impl.head_size,
        scale=old_impl.scale,
        num_kv_heads=old_impl.num_kv_heads,
        alibi_slopes=getattr(old_impl, "alibi_slopes", None),
        sliding_window=getattr(old_impl, "sliding_window", None),
        kv_cache_dtype="int8",
        logits_soft_cap=getattr(old_impl, "logits_soft_cap", None),
        attn_type=getattr(old_impl, "attn_type", "decoder"),
        kv_sharing_target_layer_name=getattr(
            old_impl, "kv_sharing_target_layer_name", None
        ),
        sinks=getattr(old_impl, "sinks", None),
        plan=plan,
        prefix=prefix,
        is_draft=is_draft,
    )
    attention.ilu_kv_companion_planes = None
    attention.get_kv_cache_spec = MethodType(_step5_int8_cache_spec, attention)
    attention.bind_companion_kv_caches = MethodType(
        _bind_companion_kv_caches, attention
    )
    attention.clear_companion_kv_caches = MethodType(
        _clear_companion_kv_caches, attention
    )
