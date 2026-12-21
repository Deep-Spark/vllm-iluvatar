# SPDX-License-Identifier: Apache-2.0
"""Iluvatar sliding-window-attention cache + backend for DeepSeek-V4.

Mirrors :class:`DeepseekV4SWACache` / :class:`DeepseekSparseSWABackend` from
[vllm/v1/attention/backends/mla/sparse_swa.py](sparse_swa.py).

Supports both bf16 and fp8_ds_mla KV cache formats:

- **bf16**: ``(num_blocks, block_size, head_dim)`` with ``dtype=bfloat16``.
  Page size = ``64 * 512 * 2 = 65536`` bytes.
- **fp8_ds_mla**: ``(num_blocks, block_size, 584)`` with ``dtype=uint8``.
  Per-token layout: 448B FP8 NoPE + 64*2B bf16 RoPE + 8B UE8M0 scale.
  Page size = ``64 * 584 = 37376`` bytes.

The metadata builder is subclassed as ``IluDeepseekSparseSWAMetadataBuilder``
to support ``VLLM_ILU_DS4_PREFILL_AS_DECODE``: when enabled, the SWA kernel
range is extended from decode-only to decode+prefill tokens so that each
prefill query token gets its own per-token SWA window indices/lens (reusing
the decode kernel ``flash_mla_sparse_with_kvcache`` for prefill).
"""

from __future__ import annotations

from typing import ClassVar

import ixformer.inference.functions as ixfops
import numpy as np
import torch
import vllm.envs as envs
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWABackend,
    DeepseekSparseSWAMetadata,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.flashmla import (
    FlashMLASchedMeta,
    _is_flashmla_available,
    get_mla_metadata,
)
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    SlidingWindowMLASpec,
    get_kv_quant_mode,
)

from vllm_iluvatar import envs as ilu_envs

from .attn_step_cache import get_attn_step_cache, get_replay_start_cpu

_LAYER_TYPE_SWAONLY = "swaonly"
_LAYER_TYPE_C4A = "c4a"
_LAYER_TYPE_C128A = "c128a"


def build_dspark_noncausal_swa_indices(
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_table: torch.Tensor,
    is_valid_token: torch.Tensor,
    block_size: int,
    window_size: int,
    index_width: int,
    num_decode_tokens: int,
    device: torch.device,
    out_indices: torch.Tensor | None = None,
    out_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token SWA key slots for a DSpark draft block (non-causal).

    Every query token in a request's draft block attends to the same key set:
    the trailing ``window_size`` context keys plus *all* block keys, including
    tokens that follow it. Slots beyond a token's length are ``-1``, and
    padding tokens get length 0.

    Reproduces ``_compute_dspark_noncausal_swa_indices_kernel``
    (vllm/v1/attention/backends/mla/sparse_swa.py:816-856, baseline
    v0.31.0 (db9527a468)) in Torch. Correctness first; an ixformer kernel can
    replace it once the numerics are pinned down.
    """
    if out_indices is None:
        indices = torch.full(
            (num_decode_tokens, 1, index_width), -1, dtype=torch.int32, device=device
        )
    else:
        assert out_indices.shape[0] >= num_decode_tokens
        assert out_indices.shape[1:] == (1, index_width)
        indices = out_indices[:num_decode_tokens]
        indices.fill_(-1)

    if out_lens is None:
        lens = torch.zeros(num_decode_tokens, dtype=torch.int32, device=device)
    else:
        assert out_lens.shape[0] >= num_decode_tokens
        lens = out_lens[:num_decode_tokens]
        lens.zero_()

    seq_lens_cpu = seq_lens.tolist()
    qsl_cpu = query_start_loc.tolist()
    block_table_cpu = block_table.tolist()
    is_valid_cpu = is_valid_token.tolist()

    for req_idx in range(len(qsl_cpu) - 1):
        start, end = qsl_cpu[req_idx], qsl_cpu[req_idx + 1]
        if start >= num_decode_tokens:
            break
        end = min(end, num_decode_tokens)
        query_len = sum(is_valid_cpu[start:end])
        if query_len <= 0:
            continue
        seq_len = seq_lens_cpu[req_idx]
        prefix_len = seq_len - query_len
        start_pos = max(prefix_len - window_size, 0)
        positions = list(range(start_pos, seq_len))[:index_width]
        slots = [
            block_table_cpu[req_idx][p // block_size] * block_size + p % block_size
            for p in positions
        ]
        slot_t = torch.tensor(slots, dtype=torch.int32, device=device)
        for token_idx in range(start, end):
            if not is_valid_cpu[token_idx]:
                continue
            indices[token_idx, 0, : slot_t.numel()] = slot_t
            lens[token_idx] = slot_t.numel()

    return indices, lens


class IluDeepseekV4SWACache(torch.nn.Module, AttentionLayerBase):
    """SWA cache layer for DeepSeek-V4 in ilu vllm.

    Supports bf16 (contiguous head_dim) and fp8_ds_mla (584-byte packed)
    layouts, selected via ``cache_config.cache_dtype``.
    """

    def __init__(
        self,
        head_dim: int,
        window_size: int,
        dtype: torch.dtype,
        prefix: str,
        cache_config: CacheConfig,
        backend_cls: type[AttentionBackend] | None = None,
        block_size: int | None = 64,
        packed_bytes_per_token: int = 584,
        packed_page_alignment: int = 576,
        bounded_replay: bool = False,
    ) -> None:
        super().__init__()
        self.backend_cls = backend_cls or IluDeepseekSparseSWABackend
        self.bounded_replay = bounded_replay
        self.kv_cache = torch.tensor([])
        self.head_dim = head_dim
        self.window_size = window_size
        self.prefix = prefix
        self.cache_config = cache_config
        self.dtype = dtype
        self.packed_bytes_per_token = packed_bytes_per_token
        self.packed_page_alignment = packed_page_alignment
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        self._block_size = block_size

    @property
    def block_size(self) -> int:
        return (
            self.cache_config.block_size
            if self._block_size is None
            else self._block_size
        )

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # vLLM v0.31.0 (db9527a468) KV-cache layout: allocate_kv_cache binds a 4D
        # [B, H=1, N, C] tensor; squeeze the singleton head dim -> 3D [B, N, C]
        # as required by the ilu ixformer insert kernels (ndim 2 or 3 only).
        self.kv_cache = kv_cache.squeeze(1)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        cache_dtype = self.cache_config.cache_dtype
        is_fp8 = cache_dtype in ("fp8_ds_mla", "fp8")

        if is_fp8:
            return SlidingWindowMLASpec(
                bounded_replay=self.bounded_replay,
                block_size=self.block_size,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=self.head_dim,
                head_size_v=0,
                dtype=torch.uint8,
                sliding_window=self.window_size,
                cache_dtype_str="fp8_ds_mla",
                model_version="deepseek_v4",
                # 448B NoPE + 128B RoPE + 8B fp8 scale per token; ``head_size``
                # stays semantic (512). v0.30.0 (ced6857afa) takes C from
                # ``state_content_bytes`` instead of deriving it from
                # ``cache_dtype_str``, so without this the per-layer view is
                # 512 wide and ``ds4_sparse_mla_fp8_decode`` rejects it with
                # "k_cache.size(2) must be 584, got 512".
                state_content_bytes=self.packed_bytes_per_token,
                # Ilu fp8 attention kernels require 64B-aligned block bases.
                # The ilu SWA page is the contiguous 584B/token layout with no
                # per-page padding (37376B == 64*584, already 64-aligned).
                alignment=64,
                kv_quant_mode=get_kv_quant_mode(cache_dtype),
            )
        return SlidingWindowMLASpec(
            bounded_replay=self.bounded_replay,
            block_size=self.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            head_size_v=0,
            dtype=self.dtype,
            sliding_window=self.window_size,
            cache_dtype_str=self.cache_config.cache_dtype,
            model_version=None,
        )

    def forward(self): ...

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.backend_cls


class IluDeepseekSparseSWAMetadataBuilder(DeepseekSparseSWAMetadataBuilder):
    """Iluvatar SWA metadata builder using ixformer kernels.

    Community ``DeepseekSparseSWAMetadataBuilder.build`` launches Triton kernels
    for decode/prefill SWA metadata. Ilu Triton currently fails on that decode
    kernel path, so this override keeps the community data layout but delegates
    the affected metadata computation to ixformer.
    """

    # Class-level defaults for unit-test stubs built via ``object.__new__``.
    _swa_ring_size: int = 4
    _swa_ring_idx: int = 0
    _swa_ring_init_cap: int = 512
    _swa_pin_ring: (
        list[tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.cuda.Event | None]]
        | None
    ) = None
    # Fast SWA metadata is enabled only by DeepSeek-V4.1 subclasses.
    _use_v41_swa_fast_meta: bool = False

    # Model subclasses select their formal API without changing the shared
    # metadata layout or the operators used by other DeepSeek models.
    @staticmethod
    def _compute_swa_decode_indices_and_lens(*args, **kwargs):
        return ixfops.ds4_compute_swa_decode_indices_and_lens(*args, **kwargs)

    @staticmethod
    def _compute_swa_prefill_gather_lens(*args, **kwargs):
        return ixfops.ds4_compute_swa_prefill_gather_lens(*args, **kwargs)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        spec_config = get_current_vllm_config().speculative_config
        self.is_dspark = spec_config is not None and spec_config.use_dspark()
        # The kernel pads the q-head count, so the index width must be a
        # multiple of 128 (matches community sparse_swa.py).
        self.noncausal_index_width = (
            cdiv(self.window_size + self.num_speculative_tokens, 128) * 128
            if self.is_dspark
            else 0
        )
        self._replay_start_buffer = torch.zeros_like(self.no_replay_start)
        # Wider than ``decode_swa_indices``. Metadata must point at this
        # buffer: the non-causal helper writes it in place, and the SWA kernel
        # reads whatever ``metadata.decode_swa_indices`` references.
        self.decode_swa_indices_noncausal = (
            torch.empty(
                (
                    self.max_num_batched_tokens,
                    1,
                    self.noncausal_index_width,
                ),
                dtype=torch.int32,
                device=self.device,
            )
            if self.is_dspark
            else None
        )
        # Pinned-CPU + GPU staging ring for zero-sync SWA prefill metadata
        # (depth > max_concurrent_batches, pre-sized to max_num_seqs with
        # per-slot CUDA Event synchronization).
        self._swa_ring_size = max(
            4, getattr(self.vllm_config, "max_concurrent_batches", 4) + 1
        )
        self._swa_ring_idx = 0
        self._swa_ring_init_cap = max(
            512, 3 * self.vllm_config.scheduler_config.max_num_seqs + 2
        )
        self._swa_pin_ring: (
            list[tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.cuda.Event | None]]
            | None
        ) = None

    def _get_swa_ring_slot(
        self, needed: int
    ) -> tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.cuda.Event | None]:
        use_pin = self.device.type == "cuda"
        if self._swa_pin_ring is None:
            init_cap = max(
                self._swa_ring_init_cap, 1 << max(0, needed - 1).bit_length()
            )
            ring: list[
                tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.cuda.Event | None]
            ] = []
            for _ in range(self._swa_ring_size):
                pin_cpu = torch.empty(init_cap, dtype=torch.int32, pin_memory=use_pin)
                gpu_buf = torch.empty(init_cap, dtype=torch.int32, device=self.device)
                ev = torch.cuda.Event() if use_pin else None
                ring.append((pin_cpu, pin_cpu.numpy(), gpu_buf, ev))
            self._swa_pin_ring = ring

        idx = self._swa_ring_idx
        self._swa_ring_idx = (idx + 1) % self._swa_ring_size
        pin_cpu, pin_np, gpu_buf, ev = self._swa_pin_ring[idx]
        if ev is not None and not ev.query():
            ev.synchronize()
        if needed > pin_cpu.numel():
            new_cap = 1 << (needed - 1).bit_length()
            pin_cpu = torch.empty(new_cap, dtype=torch.int32, pin_memory=use_pin)
            pin_np = pin_cpu.numpy()
            gpu_buf = torch.empty(new_cap, dtype=torch.int32, device=self.device)
            self._swa_pin_ring[idx] = (pin_cpu, pin_np, gpu_buf, ev)
        return pin_cpu, pin_np, gpu_buf, ev

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        replay_start: torch.Tensor | None = None,
        _skip_decode_swa_kernel: bool = False,
    ) -> DeepseekSparseSWAMetadata:
        seq_lens = common_attn_metadata.seq_lens
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        query_start_loc = common_attn_metadata.query_start_loc
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        block_table = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping

        (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.decode_threshold,
                treat_short_extends_as_decodes=True,
            )
        )

        token_to_req_indices = common_attn_metadata.token_to_req_indices(
            self.token_to_req_indices
        )

        is_valid_token = self.is_valid_token[: slot_mapping.shape[0]]
        is_valid_token.copy_(slot_mapping >= 0)
        if replay_start is None:
            replay_start = self.no_replay_start
        elif replay_start.shape[0] < seq_lens.shape[0]:
            self._replay_start_buffer.zero_()
            self._replay_start_buffer[: replay_start.shape[0]].copy_(replay_start)
            replay_start = self._replay_start_buffer

        swa_fast_meta = (
            self._use_v41_swa_fast_meta and ilu_envs.VLLM_ILU_V41_SWA_FAST_META
        )
        decode_swa_indices = self.decode_swa_indices
        if num_decode_tokens > 0:
            skip_first_decode = (
                swa_fast_meta
                and (_skip_decode_swa_kernel or envs.VLLM_ILU_DS4_PREFILL_AS_DECODE)
                and common_attn_metadata.causal
                and num_prefill_tokens > 0
            )
            if not skip_first_decode:
                self.decode_swa_lens[num_decode_tokens:] = 0
            if not common_attn_metadata.causal:
                assert self.is_dspark, (
                    "Non-causal DeepseekV4 SWA is only supported for the DSpark "
                    "speculation mode, but causal=False was set without DSpark."
                )
                decode_swa_indices = self.decode_swa_indices_noncausal
                if seq_lens.is_cuda and hasattr(
                    ixfops, "ds4_compute_dspark_noncausal_swa_indices_and_lens"
                ):
                    ixfops.ds4_compute_dspark_noncausal_swa_indices_and_lens(
                        swa_indices=decode_swa_indices,
                        swa_lens=self.decode_swa_lens,
                        window_size=self.window_size,
                        index_width=self.noncausal_index_width,
                        query_start_loc=query_start_loc,
                        seq_lens=seq_lens,
                        token_to_req_indices=token_to_req_indices,
                        is_valid_token=is_valid_token,
                        block_table=block_table,
                        block_size=self.block_size,
                        num_decode_tokens=num_decode_tokens,
                    )
                else:
                    build_dspark_noncausal_swa_indices(
                        seq_lens=seq_lens,
                        query_start_loc=query_start_loc,
                        block_table=block_table,
                        is_valid_token=is_valid_token,
                        block_size=self.block_size,
                        window_size=self.window_size,
                        index_width=self.noncausal_index_width,
                        num_decode_tokens=num_decode_tokens,
                        device=self.device,
                        out_indices=decode_swa_indices,
                        out_lens=self.decode_swa_lens,
                    )
            elif not skip_first_decode:
                self._compute_swa_decode_indices_and_lens(
                    swa_indices=self.decode_swa_indices,
                    swa_lens=self.decode_swa_lens,
                    window_size=self.window_size,
                    query_start_loc=query_start_loc,
                    seq_lens=seq_lens,
                    token_to_req_indices=token_to_req_indices,
                    is_valid_token=is_valid_token,
                    block_table=block_table,
                    block_size=self.block_size,
                    num_decode_tokens=num_decode_tokens,
                    replay_start=replay_start,
                )

        step_cache = get_attn_step_cache()
        swa_shared_opt = None
        if (
            swa_fast_meta
            and num_prefills > 0
            and seq_lens_cpu is not None
            and not (
                envs.VLLM_ILU_DS4_PREFILL_AS_DECODE
                and not envs.VLLM_ILU_DS4_PREFILL_OPT
            )
        ):
            pfx_sl = num_decodes
            pfx_el = num_decodes + num_prefills
            rs_is_zero = replay_start is self.no_replay_start
            rs_cpu = None if rs_is_zero else get_replay_start_cpu()
            if rs_cpu is not None and rs_cpu.shape[0] < pfx_el:
                rs_cpu = None
            if rs_is_zero or rs_cpu is not None:
                ds4_prefill_opt = bool(envs.VLLM_ILU_DS4_PREFILL_OPT)
                cache_key = (
                    "swa_shared",
                    self.window_size,
                    self.block_size,
                    num_decodes,
                    num_prefills,
                    rs_is_zero,
                    0 if rs_is_zero else replay_start.data_ptr(),
                    query_start_loc_cpu.data_ptr(),
                    seq_lens_cpu.data_ptr(),
                    seq_lens.data_ptr(),
                    ds4_prefill_opt,
                )
                swa_shared_opt = (
                    step_cache.get(cache_key) if step_cache is not None else None
                )
                if swa_shared_opt is None:
                    qsl_np = (
                        query_start_loc_cpu[pfx_sl : pfx_el + 1]
                        .numpy()
                        .astype(np.int64, copy=False)
                    )
                    q_lens_np = qsl_np[1:] - qsl_np[:-1]
                    sl_np = (
                        seq_lens_cpu[pfx_sl:pfx_el].numpy().astype(np.int64, copy=False)
                    )
                    prefix_np = sl_np - q_lens_np
                    if rs_cpu is not None:
                        rs_np = (
                            rs_cpu[pfx_sl:pfx_el].numpy().astype(np.int64, copy=False)
                        )
                        vis_np = np.maximum(prefix_np - rs_np, 0)
                    else:
                        vis_np = np.maximum(prefix_np, 0)
                    gather_np = (
                        q_lens_np + np.minimum(vis_np, self.window_size - 1)
                    ).astype(np.int32)

                    if ds4_prefill_opt:
                        cu_k_np = np.empty(num_prefills + 1, dtype=np.int32)
                        cu_k_np[0] = 0
                        np.cumsum(gather_np, out=cu_k_np[1:])
                        cu_q_np = (qsl_np - qsl_np[0]).astype(np.int32)
                        max_q = int(q_lens_np.max())
                        max_k = int(gather_np.max())
                        max_blocks = (max_k + self.block_size - 1) // self.block_size

                        total_i32 = (
                            num_prefills + (num_prefills + 1) + (num_prefills + 1)
                        )
                        pin_cpu, pin_np, gpu_buf, slot_ev = self._get_swa_ring_slot(
                            total_i32
                        )
                        o0 = 0
                        o1 = o0 + num_prefills
                        o2 = o1 + num_prefills + 1
                        o3 = o2 + num_prefills + 1
                        pin_np[o0:o1] = gather_np
                        pin_np[o1:o2] = cu_k_np
                        pin_np[o2:o3] = cu_q_np
                        gpu_slice = gpu_buf[:o3]
                        gpu_slice.copy_(
                            pin_cpu[:o3], non_blocking=(self.device.type == "cuda")
                        )
                        if slot_ev is not None:
                            slot_ev.record()
                        pfx_gather_lens = gpu_slice[o0:o1]
                        cu_seqlens_k = gpu_slice[o1:o2]
                        cu_seqlens_q = gpu_slice[o2:o3]
                    else:
                        max_q = 0
                        max_k = 0
                        max_blocks = 0
                        pin_cpu, pin_np, gpu_buf, slot_ev = self._get_swa_ring_slot(
                            num_prefills
                        )
                        pin_np[:num_prefills] = gather_np
                        gpu_slice = gpu_buf[:num_prefills]
                        gpu_slice.copy_(
                            pin_cpu[:num_prefills],
                            non_blocking=(self.device.type == "cuda"),
                        )
                        if slot_ev is not None:
                            slot_ev.record()
                        pfx_gather_lens = gpu_slice
                        cu_seqlens_k = None
                        cu_seqlens_q = None

                    block_cols = None
                    if ds4_prefill_opt:
                        if max_blocks > 0:
                            replay_blocks_gpu = (
                                replay_start[pfx_sl:pfx_el].to(torch.int64)
                                // self.block_size
                            )
                            block_cols = (
                                replay_blocks_gpu[:, None]
                                + torch.arange(
                                    max_blocks,
                                    device=block_table.device,
                                    dtype=torch.int64,
                                )[None, :]
                            )
                        else:
                            block_cols = torch.empty(
                                (num_prefills, 0),
                                dtype=torch.int64,
                                device=block_table.device,
                            )

                    swa_shared_opt = {
                        "deepseek_v4_fields": {
                            "prefill_seq_lens": seq_lens[num_decodes:],
                            "prefill_seq_lens_cpu": seq_lens_cpu[num_decodes:],
                            "prefill_gather_lens": pfx_gather_lens,
                            "prefill_query_lens_cpu": torch.from_numpy(
                                q_lens_np.astype(np.int32)
                            ),
                            "prefill_window_size": self.window_size,
                            "prefill_max_model_len": self.max_model_len,
                            "prefill_max_num_batched_tokens": (
                                self.max_num_batched_tokens
                            ),
                        },
                        "prefill_cu_seqlens_q": cu_seqlens_q,
                        "prefill_cu_seqlens_k": cu_seqlens_k,
                        "prefill_max_seqlen_q": max_q,
                        "prefill_max_seqlen_k": max_k,
                        "block_cols": block_cols,
                    }
                    if step_cache is not None:
                        step_cache[cache_key] = swa_shared_opt

        if swa_shared_opt is not None:
            deepseek_v4_fields = swa_shared_opt["deepseek_v4_fields"]
        else:
            deepseek_v4_fields = self._build_ilu_deepseek_v4_metadata(
                num_decodes,
                num_prefills,
                seq_lens,
                seq_lens_cpu,
                query_start_loc,
                query_start_loc_cpu,
                block_table,
                replay_start,
            )

        tile_sched = self.build_tile_scheduler(num_decode_tokens)

        metadata = DeepseekSparseSWAMetadata(
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            block_table=block_table,
            slot_mapping=slot_mapping,
            is_valid_token=is_valid_token,
            token_to_req_indices=token_to_req_indices,
            decode_swa_indices=decode_swa_indices[:num_decode_tokens],
            decode_swa_lens=self.decode_swa_lens[:num_decode_tokens],
            prefill_swa_indices=(
                self.prefill_swa_indices[:num_prefill_tokens]
                if num_prefill_tokens > 0
                else None
            ),
            prefill_swa_lens=(
                self.prefill_swa_lens[:num_prefill_tokens]
                if num_prefill_tokens > 0
                else None
            ),
            replay_start=replay_start,
            block_size=self.block_size,
            num_decodes=num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
            tile_sched_swaonly=tile_sched[_LAYER_TYPE_SWAONLY],
            tile_sched_c4a=tile_sched[_LAYER_TYPE_C4A],
            tile_sched_c128a=tile_sched[_LAYER_TYPE_C128A],
            **deepseek_v4_fields,  # type: ignore[arg-type]
        )
        if envs.VLLM_ILU_DS4_PREFILL_OPT:
            if swa_shared_opt is not None:
                metadata.prefill_cu_seqlens_q = swa_shared_opt["prefill_cu_seqlens_q"]
                metadata.prefill_cu_seqlens_k = swa_shared_opt["prefill_cu_seqlens_k"]
                metadata.prefill_max_seqlen_q = swa_shared_opt["prefill_max_seqlen_q"]
                metadata.prefill_max_seqlen_k = swa_shared_opt["prefill_max_seqlen_k"]
                pfx_sl = num_decodes
                pfx_el = num_decodes + num_prefills
                metadata.prefill_swa_block_table = torch.gather(
                    block_table[pfx_sl:pfx_el], 1, swa_shared_opt["block_cols"]
                )
            else:
                self._populate_prefill_opt_fields(
                    metadata,
                    num_decodes,
                    num_prefills,
                    seq_lens,
                    query_start_loc,
                    query_start_loc_cpu,
                    block_table,
                )

        if envs.VLLM_ILU_DS4_PREFILL_AS_DECODE:
            self._populate_prefill_swa_as_decode(metadata)

        # DFlash/DSpark proposers assert ``attn_metadata.causal is False`` when
        # drafting a non-causal block. Community ``DeepseekSparseSWAMetadata``
        # has no ``causal`` field (FA/FlashInfer do); expose it so the assert
        # can verify this builder honored ``CommonAttentionMetadata.causal``.
        metadata.causal = common_attn_metadata.causal
        return metadata

    def build_tile_scheduler(
        self, num_decode_tokens: int
    ) -> dict[str, FlashMLASchedMeta | None]:
        out: dict[str, FlashMLASchedMeta | None] = {
            _LAYER_TYPE_SWAONLY: None,
            _LAYER_TYPE_C4A: None,
            _LAYER_TYPE_C128A: None,
            # The upstream multi-step draft refresh reads all five keys,
            # including layer types absent from this rank.
            "c1a": None,
            "c2a": None,
        }
        if (
            num_decode_tokens == 0
            or current_platform.is_rocm()
            or current_platform.is_xpu()
            or current_platform.is_device_capability_family(120)
        ):
            return out
        # FlashMLA C++ is unavailable on Iluvatar; ilu attention bypasses
        # tile_scheduler_metadata and uses ixformer decode kernels instead.
        if not _is_flashmla_available()[0]:
            return out
        for layer_type in self._layer_types:
            out[layer_type] = get_mla_metadata()[0]
        return out

    def _build_ilu_deepseek_v4_metadata(
        self,
        num_decodes: int,
        num_prefills: int,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor | None,
        query_start_loc: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        block_table: torch.Tensor,
        replay_start: torch.Tensor,
    ) -> dict[str, torch.Tensor | None | int]:
        del block_table
        result: dict[str, torch.Tensor | int | None] = {}

        if num_prefills == 0 or (
            envs.VLLM_ILU_DS4_PREFILL_AS_DECODE and not envs.VLLM_ILU_DS4_PREFILL_OPT
        ):
            return result

        assert seq_lens_cpu is not None
        pfx_gather_lens = torch.empty(
            num_prefills, dtype=torch.int32, device=seq_lens.device
        )
        self._compute_swa_prefill_gather_lens(
            prefill_gather_lens=pfx_gather_lens,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            num_prefills=num_prefills,
            num_decodes=num_decodes,
            window_size=self.window_size,
            replay_start=replay_start,
        )

        result["prefill_seq_lens"] = seq_lens[num_decodes:]
        result["prefill_seq_lens_cpu"] = seq_lens_cpu[num_decodes:]
        result["prefill_gather_lens"] = pfx_gather_lens
        result["prefill_query_lens_cpu"] = (
            query_start_loc_cpu[num_decodes + 1 : num_decodes + num_prefills + 1]
            - query_start_loc_cpu[num_decodes : num_decodes + num_prefills]
        ).to(dtype=torch.int32)
        result["prefill_window_size"] = self.window_size
        result["prefill_max_model_len"] = self.max_model_len
        result["prefill_max_num_batched_tokens"] = self.max_num_batched_tokens

        return result

    def _populate_prefill_opt_fields(
        self,
        metadata: DeepseekSparseSWAMetadata,
        num_decodes: int,
        num_prefills: int,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        block_table: torch.Tensor,
    ) -> None:
        metadata.prefill_cu_seqlens_q = None
        metadata.prefill_cu_seqlens_k = None
        metadata.prefill_max_seqlen_q = 0
        metadata.prefill_max_seqlen_k = 0
        metadata.prefill_swa_block_table = None

        if num_prefills == 0 or not envs.VLLM_ILU_DS4_PREFILL_OPT:
            return

        pfx_sl = num_decodes
        pfx_el = num_decodes + num_prefills

        metadata.prefill_cu_seqlens_q = (
            query_start_loc[pfx_sl : pfx_el + 1] - query_start_loc[pfx_sl]
        ).to(torch.int32)

        assert metadata.prefill_gather_lens is not None
        pfx_gather_lens = metadata.prefill_gather_lens.to(torch.int32)
        cu_seqlens_k = torch.zeros(
            num_prefills + 1, dtype=torch.int32, device=seq_lens.device
        )
        cu_seqlens_k[1:] = pfx_gather_lens.cumsum(0)
        metadata.prefill_cu_seqlens_k = cu_seqlens_k

        qsl_cpu = query_start_loc_cpu[pfx_sl : pfx_el + 1]
        q_lens_cpu = qsl_cpu[1:] - qsl_cpu[:-1]
        metadata.prefill_max_seqlen_q = int(q_lens_cpu.max().item())

        metadata.prefill_max_seqlen_k = int(pfx_gather_lens.max().item())
        replay_blocks = (
            metadata.replay_start[pfx_sl:pfx_el].to(torch.int64) // self.block_size
        )
        max_blocks = (
            metadata.prefill_max_seqlen_k + self.block_size - 1
        ) // self.block_size
        block_cols = (
            replay_blocks[:, None]
            + torch.arange(max_blocks, device=block_table.device, dtype=torch.int64)[
                None, :
            ]
        )
        metadata.prefill_swa_block_table = torch.gather(
            block_table[pfx_sl:pfx_el], 1, block_cols
        )

    def _populate_prefill_swa_as_decode(
        self, metadata: DeepseekSparseSWAMetadata
    ) -> None:
        num_prefill_tokens = metadata.num_prefill_tokens
        if num_prefill_tokens == 0:
            return

        num_decode_tokens = metadata.num_decode_tokens
        num_swa_tokens = num_decode_tokens + num_prefill_tokens

        # Extend SWA computation to cover the prefill token range.
        # ds4_compute_swa_decode_indices_and_lens is purely position-based,
        # so extending the processed range yields correct causal SWA windows
        # for prefill tokens too.  The decode portion (0:num_decode_tokens)
        # is recomputed with identical results; the prefill portion
        # (num_decode_tokens:num_swa_tokens) is newly populated.
        self.decode_swa_lens[num_swa_tokens:] = 0
        # The per-step request ids live on the metadata. The builder's own
        # buffer stays at its initial zeros once CommonAttentionMetadata
        # starts returning a cached mapping, and feeding that buffer makes
        # every prefill token read request 0.
        assert metadata.token_to_req_indices is not None
        assert metadata.is_valid_token is not None
        self._compute_swa_decode_indices_and_lens(
            swa_indices=self.decode_swa_indices,
            swa_lens=self.decode_swa_lens,
            window_size=self.window_size,
            query_start_loc=metadata.query_start_loc,
            seq_lens=metadata.seq_lens,
            token_to_req_indices=metadata.token_to_req_indices,
            is_valid_token=metadata.is_valid_token,
            block_table=metadata.block_table,
            block_size=self.block_size,
            num_decode_tokens=num_swa_tokens,
            replay_start=metadata.replay_start,
        )

        metadata.prefill_swa_indices = self.decode_swa_indices[
            num_decode_tokens:num_swa_tokens
        ]
        metadata.prefill_swa_lens = self.decode_swa_lens[
            num_decode_tokens:num_swa_tokens
        ]


class IluDeepseekSparseSWABackend(DeepseekSparseSWABackend):
    """SWA backend supporting BF16, packed FP8 and per-tensor E4M3 cache."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
        "fp8_e4m3",
        "fp8",
    ]

    @classmethod
    def supports_non_causal(cls) -> bool:
        # DSpark draft blocks attend bidirectionally within the query window;
        # the builder encodes that via non-causal SWA indices.
        return True

    @staticmethod
    def get_name() -> str:
        return "ILU_DEEPSEEK_SPARSE_SWA"

    @staticmethod
    def get_builder_cls() -> type[DeepseekSparseSWAMetadataBuilder]:
        return IluDeepseekSparseSWAMetadataBuilder
