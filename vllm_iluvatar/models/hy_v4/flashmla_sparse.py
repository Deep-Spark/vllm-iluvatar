# SPDX-License-Identifier: Apache-2.0
"""Sink-capable Iluvatar sparse-MLA backend for HY V4.

Corresponds to: vllm/models/hy_v4/nvidia/flashmla_sparse.py (upstream #54160)

Target   : ``vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse``
           (``IluFlashMLASparseBackend`` / ``IluFlashMLASparseImpl``).
Baseline : the Iluvatar sparse-MLA backend does not declare ``supports_sink``
           and never forwards ``attn_sink``, so the community selector rejects
           it for a layer that needs a sink.
Why      : HY V4's per-head learnable attention sink is part of the trained
           architecture; a backend that silently drops it changes the model's
           output. ixformer's ``sparse_flash_attn`` already accepts a
           keyword-only fp32 ``attn_sink`` of shape ``[h_q]``, so only the
           wiring is missing.
How      : subclass rather than patch, exactly as
           ``IluDeepseekV4FlashMLASparseBackend`` does in the same file: HY V4
           binds this backend explicitly through ``MLAAttention(attn_backend=)``
           and every other model keeps the unmodified base classes.
Scope    : HY V4 sparse MLA with ``learnable_sink`` and BF16, split-scale INT8,
           or GLM-layout FP8 KV cache. INT8 stores 512 latent + 64 RoPE bytes
           and two FP32 scales per token. HY V4 FP8 packs 512 e4m3 content bytes
           plus a 64-wide BF16 RoPE tail (640 bytes/token).
Remove   : when the base Iluvatar backend forwards sinks for every KV dtype.
"""

from __future__ import annotations

import functools
import inspect
import math
from typing import ClassVar

import torch
from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group, get_pcp_group
from vllm.logger import init_logger
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore11
from vllm_iluvatar.v1.attention.backends.mla.hisparse_helper import (
    IluHiSparseMixin,
    hisparse_attend_segments,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
    IluFlashMLASparseBackend,
    IluFlashMLASparseImpl,
    IluFlashMLASparseMetadata,
)
from vllm_iluvatar.v1.attention.backends.mla.index_group import (
    GLM_DSA_FP8_ROW_BYTES as _HYV4_DSA_FP8_ROW_BYTES,
)
from vllm_iluvatar.v1.attention.backends.mla.index_group import (
    hisparse_register_layout,
    refuse_hisparse_with_pcp,
)

from .mla_remap_count import try_fused_prefill_remap
from .topk_index_cache import HYV4TopkIndexCache

logger = init_logger(__name__)

_HYV4_DSA_FP8_E4M3_MAX = 448.0


def _hyv4_fuse_mla_remap() -> bool:
    return ilu_envs.VLLM_ILU_HYV4_FUSE_MLA_REMAP


@functools.lru_cache(maxsize=1)
def _supports_ixf_mla_remap_valid_counts() -> bool:
    try:
        import ixformer.inference.functions as ixf_ops

        fn = getattr(ixf_ops, "triton_convert_req_index_to_global_index", None)
        if fn is None:
            return False
        return "return_valid_counts" in inspect.signature(fn).parameters
    except Exception:
        return False


def _topk_prefix_lengths(indices: torch.Tensor) -> torch.Tensor:
    rows, width = indices.shape
    if not width:
        return indices.new_zeros(rows)
    columns = torch.arange(1, width + 1, dtype=torch.int32, device=indices.device)
    return torch.where(indices >= 0, columns, 0).amax(dim=1)


class HYV4FlashMLASparseImpl(IluFlashMLASparseImpl, IluHiSparseMixin):
    """Iluvatar sparse MLA that forwards HY V4's per-head learnable sink."""

    # ``IluFlashMLASparseImpl.__init__`` does not chain to
    # ``SparseMLACommonImpl.__init__``, so none of the attributes the community
    # ``MLAAttention`` layer reads off ``self.impl`` exist. Every other model on
    # this backend bypasses that layer with its own attention module; HY V4 is
    # the first to go through it, so declare them here with the values that are
    # true on Iluvatar:
    #   - masked-MHA prefill is FA4 on NV SM100 only;
    #   - the ixformer sparse path is all-MQA (``forward_mqa`` serves prefill
    #     and decode alike), so there is no dense MHA prefill to offer.
    masked_mha_available: ClassVar[bool] = False
    supports_dense_mha_prefill: ClassVar[bool] = False

    def __init__(self, *args, **kwargs) -> None:
        # ``MLAAttention`` passes the sink through the impl kwargs as ``sinks``;
        # pop it so the base ``**mla_args`` stays exactly what it expects. The
        # top-k cache and the "this layer shares another layer's indices" flag
        # ride the same channel. Index-group registration is HYV4-owned (not
        # the shared IluFlashMLASparseImpl base).
        sinks = kwargs.pop("sinks", None)
        self.use_fp8_attn = bool(kwargs.pop("hyv4_use_fp8_attn", False))
        self.use_mr_int8_kv = bool(kwargs.pop("hyv4_use_mr_int8_kv", False))
        self._fp8_kv_scale_frozen = bool(kwargs.pop("hyv4_fp8_kv_scale_frozen", False))
        self.prefix = str(kwargs.pop("hyv4_fp8_prefix", ""))
        self._topk_cache: HYV4TopkIndexCache | None = kwargs.pop(
            "topk_index_cache", None
        )
        self._reuses_topk_indices: bool = bool(kwargs.pop("reuses_topk_indices", False))
        index_group_builder = kwargs.pop("index_group_builder", None)
        super().__init__(*args, **kwargs)
        # Resolved eagerly (the base leaves ``dcp_world_size`` on a -1 sentinel
        # it only fills in during forward) because the community layer reads both
        # before the first forward.
        self.dcp_world_size = get_dcp_group().world_size
        self.pcp_world_size = get_pcp_group().world_size
        if self.use_int8_mla and self.use_fp8_attn:
            raise ValueError("HYV4 INT8 MLA cannot be combined with FP8 KV cache")
        if self.use_mr_int8_kv and self.use_int8_mla:
            raise ValueError(
                "HYV4 MR INT8 KV (--kv-cache-dtype int8) cannot be combined with "
                "VLLM_ILU_MLA_ATTN_QUANT_TYPE=INT8"
            )
        self.hyv4_kv_cache_scale = None
        self._fuse_q_int8 = ilu_envs.VLLM_ILU_HYV4_FUSED_Q_INT8 and is_ivcore11()
        self._fp8_q_heads = self.num_heads
        if self.use_fp8_attn:
            if self.num_heads > 64:
                raise ValueError(
                    f"HY V4 FP8 sparse MLA requires <=64 local heads, got "
                    f"{self.num_heads}"
                )
            self._fp8_q_heads = (
                64 if self.num_heads > 32 else max(16, (self.num_heads + 15) // 16 * 16)
            )
        if sinks is not None:
            if sinks.dtype is not torch.float32:
                raise ValueError(
                    "HY V4 attn_sink must be fp32 (ixformer requirement), got "
                    f"{sinks.dtype}."
                )
            expected_sink_heads = (
                self._fp8_q_heads if self.use_fp8_attn else self.num_heads
            )
            if sinks.numel() != expected_sink_heads:
                raise ValueError(
                    f"HY V4 attn_sink must hold one value per local head "
                    f"after padding ({expected_sink_heads}), got {sinks.numel()}."
                )
        self.attn_sink = sinks
        vllm_config = get_current_vllm_config()
        if self.use_mr_int8_kv:
            if (
                getattr(vllm_config.attention_config, "hisparse_config", None)
                is not None
                or index_group_builder is not None
            ):
                raise ValueError(
                    "HYV4 INT8 KV does not support HiSparse; disable hisparse_config "
                    "or use BF16/FP8 KV cache."
                )
            from ixformer.inference.functions.ops.attn.flash_mla_sparse.int8.flash_mla_sparse_with_int8_kvcache import (
                flash_mla_sparse_with_int8_kvcache,
                flash_mla_sparse_with_int8_kvcache_workspace_size,
            )

            from vllm_iluvatar.v1.attention.paged_int8 import has_ixattn_capability

            if not has_ixattn_capability("decode_sparse_mla_mr_int8"):
                raise RuntimeError(
                    "HYV4 INT8 MLA requires IxFormer capability "
                    "'decode_sparse_mla_mr_int8'"
                )
            self.mr_int8_sparse_mla = flash_mla_sparse_with_int8_kvcache
            self.mr_int8_get_workspace = (
                flash_mla_sparse_with_int8_kvcache_workspace_size
            )
            logger.info_once(
                "HYV4 sparse MLA uses native MR INT8 KV with QK 576 and V 512"
            )
        refuse_hisparse_with_pcp(vllm_config, model_label="HYV4")
        # Register into the shared index group so MLAAttention can attach
        # per-layer hisparse_cache handles. Must finish inside this ctor
        # (before MLAAttention reads impl.index_group). Fail closed: do not
        # invent a per-layer builder. Packed fp8 rows are physical uint8[640]
        # (facade MLAAttention still reports head_size=576 / auto).
        row_head_size, row_kv_dtype = hisparse_register_layout(
            use_fp8_packed=self.use_fp8_attn,
            head_size=self.head_size,
            kv_cache_dtype=self.kv_cache_dtype,
        )
        self.init_hisparse_index_group(
            vllm_config=vllm_config,
            index_group_builder=index_group_builder,
            topk_indices_buffer=self.topk_indices_buffer,
            is_index_producing_layer=self._indexer is not None,
            head_size=row_head_size,
            kv_cache_dtype=row_kv_dtype,
            strict_shared_builder=True,
        )

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        # HYV4MLAAttentionLayer uses the community MLA forward, which owns
        # W_UK_T/W_UV (and the optional FP8 v-up copy). The base backend's
        # full-forward projections are unused here; allocating them as well
        # costs 276.5 MiB/rank for the 78 target layers plus the MTP layer.
        pass

    # [ILU override] IluFlashMLASparseImpl._forward_bf16_kv — delta: a "shared"
    # indexer layer attends with the indices the preceding full layer wrote, so
    # the global-slot conversion and the ``topk_length`` reduction are the same
    # tensors for all 57 of them. Compute them once per step and reuse; see
    # ``topk_index_cache``.
    def _forward_bf16_kv(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        global_indices, topk_length = self._global_topk(
            num_tokens, topk_indices, attn_metadata
        )

        return self._bf16_flash_mla_kernel(
            q, kv_c_and_k_pe_cache, global_indices, topk_length
        )

    def _global_topk(
        self,
        num_tokens: int,
        topk_indices: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
        *,
        int8_kv: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = (
            self._topk_cache.load(num_tokens)
            if self._topk_cache is not None and self._reuses_topk_indices
            else None
        )
        if cached is None:
            remapped = (
                try_fused_prefill_remap(topk_indices[:num_tokens], attn_metadata)
                if int8_kv and _hyv4_fuse_mla_remap()
                else None
            )
            if remapped is not None:
                global_indices, topk_length = remapped
                if self._topk_cache is not None and not self._reuses_topk_indices:
                    self._topk_cache.store(num_tokens, global_indices, topk_length)
            elif (
                not int8_kv
                and not getattr(self, "use_mr_int8_kv", False)
                and _hyv4_fuse_mla_remap()
                and _supports_ixf_mla_remap_valid_counts()
                and not torch.cuda.is_current_stream_capturing()
                and self.dcp_world_size == 1
                and self.pcp_world_size == 1
                and (
                    num_tokens == 0
                    or (
                        attn_metadata.req_id_per_token.shape[0] >= num_tokens
                        and topk_indices.shape[0] >= num_tokens
                    )
                )
            ):
                if num_tokens == 0:
                    global_indices = torch.empty_like(topk_indices)
                    topk_length = torch.empty(
                        (0,), dtype=torch.int32, device=topk_indices.device
                    )
                else:
                    import ixformer.inference.functions as ixf_ops

                    global_indices, topk_length = (
                        ixf_ops.triton_convert_req_index_to_global_index(
                            attn_metadata.req_id_per_token[:num_tokens],
                            attn_metadata.block_table,
                            topk_indices[:num_tokens],
                            attn_metadata.block_size,
                            return_valid_counts=True,
                        )
                    )
                if self._topk_cache is not None:
                    self._topk_cache.store(num_tokens, global_indices, topk_length)
            else:
                # V2 may pad request IDs beyond the active query rows. The
                # community remap requires equal row counts and whole tiles.
                width = topk_indices.shape[1]
                global_indices = triton_convert_req_index_to_global_index(
                    attn_metadata.req_id_per_token[:num_tokens],
                    attn_metadata.block_table,
                    topk_indices[:num_tokens],
                    BLOCK_SIZE=attn_metadata.block_size,
                    NUM_TOPK_TOKENS=width,
                    BLOCK_N=math.gcd(width, 128),
                )
                topk_length = (
                    _topk_prefix_lengths(global_indices.flatten(1))
                    if getattr(self, "use_mr_int8_kv", False)
                    else (global_indices.view(num_tokens, -1) >= 0)
                    .sum(dim=-1)
                    .to(torch.int32)
                )
                if self._topk_cache is not None and not self._reuses_topk_indices:
                    self._topk_cache.store(num_tokens, global_indices, topk_length)
        else:
            global_indices, topk_length = cached
        return global_indices, topk_length

    def _maybe_init_fp8_kv_scale(
        self,
        kv_c: torch.Tensor,
        k_scale: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self._fp8_kv_scale_frozen or kv_c.numel() == 0:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        # Match GLM: padding and warmup rows with no cache slot must not
        # determine the scale, even if their projections are nonzero/NaN.
        abs_kv = kv_c.detach().float().abs()
        abs_kv = abs_kv.masked_fill(slot_mapping.reshape(-1, 1) < 0, 0.0)
        amax = float(abs_kv.amax())
        if not math.isfinite(amax) or amax <= 0.0:
            return
        scale = amax / _HYV4_DSA_FP8_E4M3_MAX
        k_scale.fill_(scale)
        self._fp8_kv_scale_frozen = True
        logger.info(
            "HYV4 DSA fp8 KV scale for %s frozen online = %.8g "
            "(amax/448, amax=%.8g, valid_slots=%d/%d)",
            self.prefix,
            scale,
            amax,
            int((slot_mapping >= 0).sum()),
            slot_mapping.numel(),
        )

    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
    ) -> None:
        if self.use_int8_mla:
            from ixformer.inference.functions.ops.data_quant.int8.scaled_int8_quant_for_attn import (
                scaled_int8_quant_for_attn,
            )
            from ixformer.inference.functions.ops.kv_cache.int8.cache_ops import (
                concat_and_cache_dsa_int8,
            )

            if kv_cache.numel() == 0:
                return
            scales = self.hyv4_kv_cache_scale
            if scales is None:
                raise RuntimeError("HYV4 INT8 MLA scale cache was not bound")
            nope_cache = scales[..., 0:1]
            rope_cache = scales[..., 1:2]
            n = slot_mapping.numel()
            kn, ns = scaled_int8_quant_for_attn(
                kv_c_normed.reshape(-1, 1, 512)[:n].contiguous(),
                2,
                transpose_scale=False,
                backend="ixformer_native",
            )
            kr, rs = scaled_int8_quant_for_attn(
                k_pe.reshape(-1, 1, 64)[:n].contiguous(),
                2,
                transpose_scale=False,
                backend="ixformer_native",
            )
            concat_and_cache_dsa_int8(
                torch.cat((kn, kr), dim=-1).squeeze(1),
                ns,
                rs,
                kv_cache,
                nope_cache,
                rope_cache,
                slot_mapping.flatten(),
                backend="ixformer_perf",
            )
            return
        if getattr(self, "use_mr_int8_kv", False):
            if kv_cache.numel():
                from ixformer.inference.functions.ops.kv_cache.int8.paged_writers import (
                    store_mla_int8_paged_cache,
                )

                store_mla_int8_paged_cache(
                    kv_c_normed, kv_cache, slot_mapping.flatten(), rope=k_pe.squeeze(1)
                )
            return
        if not self.use_fp8_attn:
            return super().do_kv_cache_update(
                kv_c_normed,
                k_pe,
                kv_cache,
                slot_mapping,
                kv_cache_dtype,
                k_scale,
            )
        if kv_cache.numel() == 0:
            return
        if getattr(self, "_skip_fp8_kv_insert", False):
            return
        import ixformer.inference.functions as ixf_ops

        self._maybe_init_fp8_kv_scale(kv_c_normed, k_scale, slot_mapping)
        ixf_ops.glm_dsa_fp8_kv_insert(
            kv_c_normed,
            k_pe,
            kv_cache,
            slot_mapping.flatten(),
            k_scale,
            kv_cache.shape[1],
        )

    def _fp8_flash_mla_kernel(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor,
        k_scale: torch.Tensor,
    ) -> torch.Tensor:
        import ixformer.inference.functions as ixf_ops

        if q_nope.ndim != 3 or q_pe.ndim != 3:
            raise ValueError(
                "HYV4 FP8 sparse MLA requires flat token layout "
                f"[tokens, heads, dim], got {q_nope.shape=} and {q_pe.shape=}"
            )
        num_tokens = q_nope.shape[0]
        if topk_length.shape != (num_tokens,):
            raise ValueError(
                "HYV4 FP8 sparse MLA requires one topk_length per flat token "
                f"(s_q=1); got {tuple(topk_length.shape)} for {num_tokens} tokens"
            )

        q_packed = q_nope.new_empty(
            (num_tokens, self._fp8_q_heads, _HYV4_DSA_FP8_ROW_BYTES),
            dtype=torch.uint8,
        )
        q_scale = torch.empty(
            (num_tokens, self._fp8_q_heads),
            dtype=torch.float32,
            device=q_nope.device,
        )
        ixf_ops.glm_dsa_fp8_q_pack(q_nope, q_pe, q_packed, q_scale)
        out = ixf_ops.dsa_flash_mla_sparse_with_fp8_kvcache_diff_kv(
            q_packed.view(num_tokens, 1, self._fp8_q_heads, _HYV4_DSA_FP8_ROW_BYTES),
            kv_cache.unsqueeze(2),
            topk_indices.view(num_tokens, 1, -1),
            topk_length,
            q_scale,
            k_scale,
            self.softmax_scale,
            attn_sink=self.attn_sink,
        ).squeeze(1)
        return out[:, : self.num_heads, :].contiguous()

    # [ILU override] Use the same 576/512 SparseFlash facade as feat_hy4_dev
    # for both prefill and decode, preserving local heads and the sink.
    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import ixformer.inference.functions as ixf_ops

        num_tokens = q.shape[0]
        if num_tokens == 0:
            return q.new_empty((0, q.shape[1], 512))
        kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
            -1, 1, kv_c_and_k_pe_cache.shape[-1]
        )

        topk_indices = topk_indices.view(num_tokens, 1, -1)
        if topk_length is None:
            topk_length = _topk_prefix_lengths(topk_indices.flatten(1))
        output = ixf_ops.sparse_flash_attn(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            self.softmax_scale,
            v_head_dim=512,
            topk_length=topk_length,
            attn_sink=self.attn_sink,
            backend="ixinfer",
        )
        return output

    def _forward_int8_kv(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
        kv_cache_scale: torch.Tensor | None = None,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        from ixformer.inference.functions.ops.attn.flash.int8.sparse_flash_attn_int8 import (
            sparse_flash_attn_int8,
        )
        from ixformer.inference.functions.ops.data_quant.int8.scaled_int8_quant_for_attn import (
            scaled_int8_quant_for_attn,
        )

        scales = self.hyv4_kv_cache_scale
        if scales is None:
            raise RuntimeError("HYV4 INT8 MLA scale cache was not bound")
        query = q[0] if isinstance(q, tuple) else q
        n = query.shape[0]
        output_dtype = query.dtype
        if n == 0:
            return query.new_empty((0, query.shape[1], 512))
        global_indices, topk_length = self._global_topk(
            n, topk_indices, attn_metadata, int8_kv=True
        )
        if isinstance(q, tuple):
            from ixformer.inference.functions.ops.data_quant.int8.concat_mla_q_int8 import (
                concat_mla_q_int8,
            )

            qi, qs = concat_mla_q_int8(*q, backend="ixformer_native")
        else:
            qi, qs = scaled_int8_quant_for_attn(
                q, 2, transpose_scale=False, backend="ixformer_native"
            )
        kv = kv_cache.view(-1, 1, 576)
        prefix_args = {}
        if ilu_envs.VLLM_ILU_HYV4_INT8_MLA_VALID_PREFIX and qi.shape[1:] == (64, 576):
            # The indexer emits valid entries first and pads the suffix with -1.
            # The matching ixformer/ixinfer API validates the prefix descriptor.
            prefix_args["topk_length"] = topk_length
        return sparse_flash_attn_int8(
            qi,
            kv,
            kv[..., :512],
            qs,
            scales[..., 0:1].view(-1, 1),
            scales[..., 1:2].view(-1, 1),
            global_indices.view(n, 1, -1),
            self.softmax_scale,
            output_dtype=output_dtype,
            attn_sink=self.attn_sink,
            backend="ixinfer",
            **prefix_args,
        )

    def _mr_int8_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        global_indices: torch.Tensor,
        topk_length: torch.Tensor,
    ) -> torch.Tensor:
        from vllm_iluvatar.v1.attention.paged_int8 import borrow_workspace_tensors

        query = q.unsqueeze(1).contiguous()
        output = query.new_empty((*query.shape[:-1], 512))
        if not query.shape[0]:
            return output.squeeze(1)
        indices = (
            global_indices.reshape(query.shape[0], 1, -1).to(torch.int32).contiguous()
        )
        args = (
            query,
            kv_cache,
            indices,
            topk_length.contiguous(),
            output,
            self.softmax_scale,
        )
        workspace_bytes = self.mr_int8_get_workspace(
            *args, sink=self.attn_sink, kpool=1
        )
        workspace = (
            borrow_workspace_tensors(
                ((workspace_bytes,), torch.uint8), device=query.device
            )[0]
            if workspace_bytes
            else None
        )
        self.mr_int8_sparse_mla(
            *args, workspace=workspace, sink=self.attn_sink, kpool=1
        )
        return output.squeeze(1)

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
        layer,
        kv_cache_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.hisparse_read_enabled():
            if getattr(self, "use_mr_int8_kv", False):
                raise ValueError(
                    "HYV4 INT8 KV does not support HiSparse; disable hisparse_config"
                )
            return self._forward_mqa_hisparse(
                q, kv_c_and_k_pe_cache, attn_metadata, layer, kv_cache_scale
            ), None
        if (
            self._fuse_q_int8
            and self.use_int8_mla
            and isinstance(q, tuple)
            and len(q) == 2
            and q[0].shape[:2] == q[1].shape[:2]
            and q[0].device == q[1].device
            and q[0].is_cuda
            and q[0].shape[-1] == 512
            and q[1].shape[-1] == 64
            and all(
                t.dim() == 3
                and t.dtype == torch.bfloat16
                and t.stride(-1) == 1
                and t.stride(0) % 2 == 0
                and t.stride(1) % 2 == 0
                and t.storage_offset() % 2 == 0
                for t in q
            )
        ):
            # Preserve split/strided views until INT8 quantization. Do not pass
            # through the base class's BF16 concat buffer.
            assert self.topk_indices_buffer is not None
            out = self._forward_int8_kv(
                q,
                kv_c_and_k_pe_cache,
                self.topk_indices_buffer[: q[0].shape[0]],
                attn_metadata,
                kv_cache_scale,
            )
            return out, None
        use_mr_int8_kv = getattr(self, "use_mr_int8_kv", False)
        if not self.use_fp8_attn and not use_mr_int8_kv:
            return super().forward_mqa(
                q, kv_c_and_k_pe_cache, attn_metadata, layer, kv_cache_scale
            ), None
        num_tokens = (q[0] if isinstance(q, tuple) else q).shape[0]
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[:num_tokens]
        global_indices, topk_length = self._global_topk(
            num_tokens, topk_indices, attn_metadata
        )
        if use_mr_int8_kv:
            if attn_metadata.block_size != kv_c_and_k_pe_cache.size(1):
                raise ValueError(
                    "HYV4 MR INT8 MLA block table and physical pages disagree"
                )
            query = torch.cat(q, dim=-1) if isinstance(q, tuple) else q
            return self._mr_int8_flash_mla_kernel(
                query,
                kv_c_and_k_pe_cache,
                global_indices,
                topk_length,
            ), None
        if not isinstance(q, tuple):
            raise ValueError("HYV4 FP8 sparse MLA requires separate NoPE and RoPE Q")
        q_nope, q_pe = q
        output = self._fp8_flash_mla_kernel(
            q_nope,
            q_pe,
            kv_c_and_k_pe_cache,
            global_indices,
            topk_length,
            layer._k_scale,
        )
        return output, None

    def _hisparse_prefill(
        self,
        *,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        q_nope: torch.Tensor | None,
        q_pe: torch.Tensor | None,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
        layer,
        topk_indices: torch.Tensor,
        num_decode: int,
    ) -> torch.Tensor:
        """Prefill read: all-resident fast path or host staging gather."""
        prefill_topk = topk_indices[num_decode:]
        kv, physical_topk, topk_length = self._hisparse_prefill_kv_topk(
            attn_metadata,
            topk_offset=num_decode,
            num_tokens=prefill_topk.shape[0],
            num_decode_tokens=attn_metadata.num_decode_tokens,
            host_kv=kv_c_and_k_pe_cache,
            logical_topk=prefill_topk,
        )
        if self.use_fp8_attn:
            assert q_nope is not None and q_pe is not None
            return self._fp8_flash_mla_kernel(
                q_nope[num_decode:],
                q_pe[num_decode:],
                kv,
                physical_topk,
                topk_length,
                layer._k_scale,
            )
        assert not isinstance(q, tuple)
        return self._bf16_flash_mla_kernel(
            q[num_decode:], kv, physical_topk, topk_length
        )

    def _forward_mqa_hisparse(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: IluFlashMLASparseMetadata,
        layer,
        kv_cache_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """HiSparse read: decode → decode; prefill → prefill (fast path inside)."""
        assert isinstance(self.index_group, HiSparseMLAIndexGroup)
        assert self.topk_indices_buffer is not None
        if self.use_fp8_attn:
            if not isinstance(q, tuple):
                raise ValueError(
                    "HYV4 FP8 sparse MLA requires separate NoPE and RoPE Q"
                )
            q_nope, q_pe = q
            num_tokens = q_nope.shape[0]
        else:
            # Reuse workspace buffer (same as IluFlashMLASparseImpl.forward_mqa);
            # avoid allocating a fresh concat every step (Perf-3).
            if isinstance(q, tuple):
                ql_nope, q_pe = q
                q = self.q_concat_buffer[: ql_nope.shape[0]]
                ops.concat_mla_q(ql_nope, q_pe, q)
            num_tokens = q.shape[0]
            q_nope = q_pe = None

        topk_indices = self.topk_indices_buffer[:num_tokens]
        parts: list[torch.Tensor] = []
        for start, end, mode in hisparse_attend_segments(
            num_tokens, attn_metadata.num_decode_tokens, hisparse=True
        ):
            if mode == "decode":
                hot_kv, decode_topk, decode_len = self._hisparse_decode_kv_topk(
                    attn_metadata, topk_offset=start, num_tokens=end - start
                )
                if self.use_fp8_attn:
                    assert q_nope is not None and q_pe is not None
                    parts.append(
                        self._fp8_flash_mla_kernel(
                            q_nope[start:end],
                            q_pe[start:end],
                            hot_kv,
                            decode_topk,
                            decode_len,
                            layer._k_scale,
                        )
                    )
                else:
                    parts.append(
                        self._bf16_flash_mla_kernel(
                            q[start:end], hot_kv, decode_topk, decode_len
                        )
                    )
            else:
                parts.append(
                    self._hisparse_prefill(
                        q=q,
                        q_nope=q_nope,
                        q_pe=q_pe,
                        kv_c_and_k_pe_cache=kv_c_and_k_pe_cache,
                        attn_metadata=attn_metadata,
                        layer=layer,
                        topk_indices=topk_indices,
                        num_decode=start,
                    )
                )

        if not parts:
            if self.use_fp8_attn:
                assert q_nope is not None
                return q_nope.new_empty((0, self.num_heads, 512))
            return q.new_empty((0, q.shape[1], 512))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


class HYV4FlashMLASparseBackend(IluFlashMLASparseBackend):
    """Sparse MLA backend advertising sink support for HY V4."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "int8",
        "fp8",
        "fp8_e4m3",
    ]

    # ``get_name`` is deliberately inherited ("FLASHMLA_SPARSE"). Community keys
    # several behaviour tables off the backend name -- the sparse-MLA Triton
    # warmup allow-list and ``_DSV32_MASKED_MHA_THRESHOLDS`` -- and a fresh name
    # would silently opt out of both. The masked-MHA entry is harmless here
    # because ``_force_sparse_mqa`` pins ``sparse_mla_force_mqa``, which vetoes
    # every MHA path.

    @staticmethod
    def get_impl_cls() -> type[HYV4FlashMLASparseImpl]:
        return HYV4FlashMLASparseImpl

    @classmethod
    def supports_sink(cls) -> bool:
        return True
