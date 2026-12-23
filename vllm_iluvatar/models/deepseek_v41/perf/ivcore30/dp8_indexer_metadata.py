# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 indexer metadata for DP8 prefill."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import torch
import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata, has_deep_gemm
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.utils import split_decodes_and_prefills

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.attn_step_cache import (
    get_attn_step_cache,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadata,
    IluDeepseekV32IndexerPrefillChunkMetadata,
    IluDeepseekV32IndexerPrefillMetadata,
    IluDeepseekV41IndexerBackend,
    IluDeepseekV41IndexerMetadataBuilder,
    IluDeepseekV41IndexerRatio2Backend,
    _dcp_local_lengths,
    _indexer_page_size,
    _prefill_context_lower_bound,
    indexer_kv_dtype,
)


def split_indexer_prefill_chunks(
    seq_lens_cpu: torch.Tensor,
    query_lens_cpu: torch.Tensor,
    workspace_size: int,
    max_logits_bytes: int,
    request_offset: int = 0,
    bf16_rectangular: bool = False,
) -> list[tuple[slice, slice]]:
    """
    Split prefill requests into chunks for the sparse indexer, respecting:
    - N constraint: total_seq_lens <= workspace_size (existing O(N) workspace)
    - Logits constraint: M * N * 4 <= max_logits_bytes

    When a single request-level chunk still exceeds the logits budget,
    sub-chunks on the query dimension (M) to bound peak memory.

    Returns list of (req_slice, query_slice) tuples.
    """
    chunks: list[tuple[slice, slice]] = []
    n = len(seq_lens_cpu)
    max_logits_elems = max(1, max_logits_bytes // (2 if bf16_rectangular else 4))
    end = 0

    while end < n:
        start, chunk_m, chunk_n = end, 0, 0
        peak_n = 0

        while end < n:
            q, s = query_lens_cpu[end].item(), seq_lens_cpu[end].item()
            new_m, new_n = chunk_m + q, chunk_n + s
            peak = max(peak_n, ((s + 31) // 32) * 32)
            score_cols = peak if bf16_rectangular else new_n
            if new_n <= workspace_size and new_m * score_cols <= max_logits_elems:
                peak_n = peak
                chunk_m, chunk_n = new_m, new_n
                end += 1
            else:
                break

        # A single request can exceed the budget, requiring sub-chunking
        # on the query dimension.
        if end == start:
            chunk_m, chunk_n = query_lens_cpu[end].item(), seq_lens_cpu[end].item()
            peak_n = ((chunk_n + 31) // 32) * 32
            end += 1

        # DualChunkSwap can leave a PCP rank with only empty segments. There
        # are no local logits to compute; do not construct a zero-step range.
        if chunk_m == 0:
            continue
        req_slice = slice(start + request_offset, end + request_offset)
        score_cols = peak_n if bf16_rectangular else chunk_n
        max_q = max(1, max_logits_elems // score_cols) if score_cols > 0 else chunk_m
        for q_off in range(0, chunk_m, max_q):
            sub_m = min(max_q, chunk_m - q_off)
            chunks.append((req_slice, slice(q_off, q_off + sub_m)))

    return chunks


class DP8IndexerMetadataBuilder(IluDeepseekV41IndexerMetadataBuilder):
    """V4.1 indexer builder with the DP8 prefill metadata implementation."""

    _use_v41_indexer_fast_meta: bool = True
    _prefill_ring_size: int = 4
    _prefill_ring_idx: int = 0
    _prefill_pin_ring: (
        list[tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.cuda.Event | None]]
        | None
    ) = None
    _empty_i32: torch.Tensor | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._prefill_ring_size = max(
            4, getattr(self.vllm_config, "max_concurrent_batches", 4) + 1
        )
        self._prefill_ring_idx = 0
        self._prefill_pin_ring = None
        self._empty_i32 = torch.empty(0, dtype=torch.int32, device=self.device)

    def _ensure_prefill_pin_ring(
        self, min_ints: int
    ) -> tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.cuda.Event | None]:
        use_pin = self.device.type == "cuda"
        if self._prefill_pin_ring is None:
            init_cap = max(16384, 1 << max(0, min_ints - 1).bit_length())
            ring: list[
                tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.cuda.Event | None]
            ] = []
            for _ in range(self._prefill_ring_size):
                pin_cpu = torch.empty(init_cap, dtype=torch.int32, pin_memory=use_pin)
                gpu_buf = torch.empty(init_cap, dtype=torch.int32, device=self.device)
                ev = torch.cuda.Event() if use_pin else None
                ring.append((pin_cpu, pin_cpu.numpy(), gpu_buf, ev))
            self._prefill_pin_ring = ring

        slot_idx = self._prefill_ring_idx
        self._prefill_ring_idx = (slot_idx + 1) % self._prefill_ring_size
        pin_cpu, pin_np, gpu_buf, ev = self._prefill_pin_ring[slot_idx]
        if ev is not None and not ev.query():
            ev.synchronize()
        if min_ints > pin_cpu.numel():
            new_cap = 1 << (min_ints - 1).bit_length()
            pin_cpu = torch.empty(new_cap, dtype=torch.int32, pin_memory=use_pin)
            pin_np = pin_cpu.numpy()
            gpu_buf = torch.empty(new_cap, dtype=torch.int32, device=self.device)
            self._prefill_pin_ring[slot_idx] = (pin_cpu, pin_np, gpu_buf, ev)
        return pin_cpu, pin_np, gpu_buf, ev

    def _build_prefill_chunks_fast(
        self,
        chunk_specs: list[tuple[slice, slice]],
        query_start_loc_cpu: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        indexer_block_table: torch.Tensor,
    ) -> list[IluDeepseekV32IndexerPrefillChunkMetadata]:
        """Zero-sync, single-H2D prefill chunk metadata builder.

        Replaces per-chunk ``torch.tensor([0, sub_m], device=device)`` pageable
        blocking H2D transfers, repeated ``.pin_memory()`` allocations,
        redundant per-M-subchunk ``kv_spans_from_batches`` recomputation, and
        per-chunk GPU ``chunk_ke - chunk_ks`` kernels with a single contiguous
        non-blocking H2D transfer from a persistent pinned ring buffer.
        """
        if not chunk_specs:
            return []
        compress_ratio = self.compress_ratio
        qsl_np = query_start_loc_cpu.numpy().astype(np.int64, copy=False)
        sl_np = seq_lens_cpu.numpy().astype(np.int64, copy=False)

        req_info: dict[tuple[int, int], dict[str, Any]] = {}
        total_ints = 0
        chunk_q_plans: list[
            tuple[tuple[int, int], slice, bool, int, np.ndarray | None, list[int], int]
        ] = []

        for req_slice, query_slice in chunk_specs:
            rk = (req_slice.start, req_slice.stop)
            info = req_info.get(rk)
            if info is None:
                rs, re = rk
                num_reqs = re - rs
                q_np = qsl_np[rs : re + 1] - qsl_np[rs]
                L_uncomp_np = sl_np[rs:re]
                L_comp_np = (
                    L_uncomp_np // compress_ratio if compress_ratio > 1 else L_uncomp_np
                )
                total_seq_lens = int(L_comp_np.sum())
                assert total_seq_lens <= self.max_prefill_buffer_size
                cu_seq_lens_np = np.empty(num_reqs + 1, dtype=np.int32)
                cu_seq_lens_np[0] = 0
                np.cumsum(L_comp_np, out=cu_seq_lens_np[1:])
                max_context_len = int(L_comp_np.max())
                seq_lens_comp_cpu = [int(x) for x in L_comp_np.tolist()]
                full_q = int(q_np[-1])
                token_start = int(qsl_np[rs])

                if full_q == 0:
                    ks_np = np.empty(0, dtype=np.int32)
                    ke_np = np.empty(0, dtype=np.int32)
                    valid_np = ke_np
                    ks_all_zero = True
                elif num_reqs == 1:
                    ks_np = np.zeros(full_q, dtype=np.int32)
                    base = int(L_uncomp_np[0]) - full_q + 1
                    pos = base + np.arange(full_q, dtype=np.int64)
                    if compress_ratio > 1:
                        pos //= compress_ratio
                    ke_np = pos.astype(np.int32)
                    valid_np = ke_np  # ks == 0 => valid_lens == ke
                    ks_all_zero = True
                else:
                    counts = q_np[1:] - q_np[:-1]
                    kv_starts = np.cumsum(L_comp_np) - L_comp_np
                    batch_id = np.repeat(np.arange(num_reqs, dtype=np.int64), counts)
                    ks_i64 = kv_starts[batch_id]
                    L_exp = np.repeat(L_uncomp_np, counts)
                    m_exp = np.repeat(counts, counts)
                    q_exp = np.repeat(q_np[:-1], counts)
                    pos_within = np.arange(full_q, dtype=np.int64) - q_exp + 1
                    local_pos = L_exp - m_exp + pos_within
                    if compress_ratio > 1:
                        local_pos //= compress_ratio
                    ks_np = ks_i64.astype(np.int32)
                    ke_np = (ks_i64 + local_pos).astype(np.int32)
                    valid_np = local_pos.astype(np.int32)
                    ks_all_zero = False

                info = {
                    "num_reqs": num_reqs,
                    "q_np": q_np,
                    "full_q": full_q,
                    "token_start": token_start,
                    "total_seq_lens": total_seq_lens,
                    "cu_seq_lens_np": cu_seq_lens_np,
                    "max_context_len": max_context_len,
                    "seq_lens_comp_cpu": seq_lens_comp_cpu,
                    "ks_np": ks_np,
                    "ke_np": ke_np,
                    "valid_np": valid_np,
                    "ks_all_zero": ks_all_zero,
                }
                req_info[rk] = info
                total_ints += len(cu_seq_lens_np) + full_q * (2 if ks_all_zero else 3)

            full_q = info["full_q"]
            sub_m = int(query_slice.stop - query_slice.start)
            is_full = query_slice.start == 0 and query_slice.stop == full_q
            if is_full:
                q_np = info["q_np"]
                cu_q_cpu = [int(x) for x in q_np.tolist()]
                cu_q_np = q_np.astype(np.int32)
                max_q_len = int((q_np[1:] - q_np[:-1]).max())
                total_ints += len(cu_q_np)
            else:
                cu_q_cpu = [0, sub_m]
                cu_q_np = None
                max_q_len = sub_m
                total_ints += 2
            chunk_q_plans.append(
                (rk, query_slice, is_full, sub_m, cu_q_np, cu_q_cpu, max_q_len)
            )

        pin_cpu, pin_np, gpu_buf, slot_ev = self._ensure_prefill_pin_ring(total_ints)

        off = 0
        for info in req_info.values():
            csl = info["cu_seq_lens_np"]
            n_csl = len(csl)
            pin_np[off : off + n_csl] = csl
            info["csl_slice"] = (off, off + n_csl)
            off += n_csl

            fq = info["full_q"]
            if fq > 0:
                pin_np[off : off + fq] = info["ks_np"]
                info["ks_off"] = off
                off += fq
                pin_np[off : off + fq] = info["ke_np"]
                info["ke_off"] = off
                off += fq
                if info["ks_all_zero"]:
                    info["val_off"] = info["ke_off"]
                else:
                    pin_np[off : off + fq] = info["valid_np"]
                    info["val_off"] = off
                    off += fq
            else:
                info["ks_off"] = info["ke_off"] = info["val_off"] = 0

        cu_q_slices: list[tuple[int, int]] = []
        for _, _, is_full, sub_m, cu_q_np, _, _ in chunk_q_plans:
            if is_full:
                assert cu_q_np is not None
                nq = len(cu_q_np)
                pin_np[off : off + nq] = cu_q_np
                cu_q_slices.append((off, off + nq))
                off += nq
            else:
                pin_np[off] = 0
                pin_np[off + 1] = sub_m
                cu_q_slices.append((off, off + 2))
                off += 2

        assert off == total_ints
        gpu_slice = gpu_buf[:total_ints]
        gpu_slice.copy_(pin_cpu[:total_ints], non_blocking=(self.device.type == "cuda"))
        if slot_ev is not None:
            slot_ev.record()

        chunks: list[IluDeepseekV32IndexerPrefillChunkMetadata] = []
        for (
            (req_slice, query_slice),
            (rk, _, _, sub_m, _, cu_q_cpu, max_q_len),
            (q0, q1),
        ) in zip(chunk_specs, chunk_q_plans, cu_q_slices):
            info = req_info[rk]
            c0, c1 = info["csl_slice"]
            cu_seq_lens = gpu_slice[c0:c1]
            cu_seqlens_q = gpu_slice[q0:q1]
            if info["full_q"] > 0:
                qs, qe = query_slice.start, query_slice.stop
                chunk_ks = gpu_slice[info["ks_off"] + qs : info["ks_off"] + qe]
                chunk_ke = gpu_slice[info["ke_off"] + qs : info["ke_off"] + qe]
                valid_lens = gpu_slice[info["val_off"] + qs : info["val_off"] + qe]
            else:
                if self._empty_i32 is None:
                    self._empty_i32 = torch.empty(
                        0, dtype=torch.int32, device=self.device
                    )
                chunk_ks = self._empty_i32
                chunk_ke = self._empty_i32
                valid_lens = self._empty_i32

            num_reqs = info["num_reqs"]
            max_context_len = info["max_context_len"]
            context_lower_bound = 0
            if (
                max_context_len >= 8192
                and max_q_len > 8
                and sub_m == num_reqs * max_q_len
                and cdiv(max_q_len, 8) * num_reqs <= 10
            ):
                prefill_query_start_loc = (
                    query_start_loc_cpu[req_slice.start : req_slice.stop + 1]
                    - query_start_loc_cpu[req_slice.start]
                )
                context_lower_bound = _prefill_context_lower_bound(
                    prefill_query_start_loc,
                    seq_lens_cpu[req_slice],
                    query_slice,
                    compress_ratio,
                )

            chunks.append(
                IluDeepseekV32IndexerPrefillChunkMetadata(
                    cu_seqlen_ks=chunk_ks,
                    cu_seqlen_ke=chunk_ke,
                    valid_lens=valid_lens,
                    cu_seq_lens=cu_seq_lens,
                    token_to_seq=self._empty_i32,
                    total_seq_lens=info["total_seq_lens"],
                    cu_seqlens_q=cu_seqlens_q,
                    block_table=indexer_block_table[req_slice],
                    token_start=info["token_start"] + query_slice.start,
                    token_end=info["token_start"] + query_slice.stop,
                    num_reqs=num_reqs,
                    max_context_len=max_context_len,
                    max_q_len=max_q_len,
                    max_kv_len=max_context_len,
                    skip_kv_gather=query_slice.start > 0,
                    context_lower_bound=context_lower_bound,
                    cu_seqlens_q_cpu=cu_q_cpu,
                    seq_lens_comp_cpu=info["seq_lens_comp_cpu"],
                )
            )
        return chunks

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> IluDeepseekV32IndexerMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_actual_tokens

        # When the indexer cache is compressed (V4 ``compress_ratio > 1``)
        # ``common_attn_metadata.slot_mapping`` is the **uncompressed** slot
        # mapping prepared by the model runner. Override it with a compressed
        # version so the ``DeepseekCompressor`` (and any downstream consumer)
        # writes/reads at compressed-domain offsets matching the K-cache
        # layout.  CUDA-graph stability is preserved by reusing
        # ``self.compressed_slot_mapping_buffer``.
        indexer_block_table = common_attn_metadata.block_table_tensor
        if self.compress_ratio > 1:
            kernel_block_size = self.kernel_block_size
            storage_tokens = _indexer_page_size(self.kv_cache_spec, self.compress_ratio)
            if kernel_block_size is not None and storage_tokens > kernel_block_size:
                if storage_tokens % kernel_block_size:
                    raise ValueError(
                        "Indexer storage pages must contain whole kernel pages"
                    )
                factor = storage_tokens // kernel_block_size
                assert self._storage_block_table_buffer is not None
                assert indexer_block_table.shape[1] == self._kernel_block_table_width
                assert num_reqs <= self._storage_block_table_buffer.shape[0]
                indexer_block_table = self._storage_block_table_buffer[:num_reqs]
                torch.div(
                    common_attn_metadata.block_table_tensor[:num_reqs, ::factor],
                    factor,
                    rounding_mode="floor",
                    out=indexer_block_table,
                )
            padded_num_tokens = common_attn_metadata.slot_mapping.shape[0]
            get_compressed_slot_mapping(
                common_attn_metadata.num_actual_tokens,
                common_attn_metadata.slot_mapping,
                common_attn_metadata.query_start_loc,
                common_attn_metadata.seq_lens,
                indexer_block_table.clamp(min=0),
                self.kv_cache_spec.num_states,
                self.compress_ratio,
                out=self.compressed_slot_mapping_buffer,
            )
            # Expose the full CUDA-graph padded length (padding rows stay -1).
            slot_mapping = self.compressed_slot_mapping_buffer[:padded_num_tokens]
        else:
            slot_mapping = common_attn_metadata.slot_mapping

        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.reorder_batch_threshold,
                require_uniform=not self.use_flattening,
                treat_short_extends_as_decodes=self.pcp_world_size == 1,
            )
        )

        assert num_decodes + num_prefills == num_reqs
        assert num_decode_tokens + num_prefill_tokens == num_tokens

        prefill_metadata = None
        if num_prefills > 0:
            prefill_query_lens_cpu = torch.diff(
                query_start_loc_cpu[num_decodes : num_decodes + num_prefills + 1]
            )
            max_logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024

            rect = (
                dp8_getenv("DP8_INDEXER_BF16_RECT") == "1"
                and self.vllm_config.scheduler_config.max_num_batched_tokens >= 8192
                and isinstance(self, IluDeepseekV41IndexerMetadataBuilder)
                and dp8_getenv("DP8_FAST_OPS") == "1"
            )
            if rect and int(prefill_query_lens_cpu.max()) > 8192:
                rect = False
            if rect and num_prefills > 1:
                max_logits_bytes = (
                    int(dp8_getenv("DP8_INDEXER_MULTI_MB", "384")) * 1024 * 1024
                )
            # Upper bound is exact for prefill rows (the `[num_decodes:]`
            # slice below).
            assert common_attn_metadata.seq_lens_cpu_upper_bound is not None
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            # Logits width is compressed-domain for V4; budget M*N with
            # uncompressed N over-splits and inflates kernel launch count.
            # Under DCP, budget with rank-invariant ceil(N / dcp_world_size)
            # so every DCP rank produces the exact same chunk schedule for
            # collective top-k merge.
            compressed_seq_lens_cpu = (
                seq_lens_cpu // self.compress_ratio
                if self.compress_ratio > 1
                else seq_lens_cpu
            )
            chunk_budget_seq_lens_cpu = compressed_seq_lens_cpu[num_decodes:]
            if self.dcp_world_size > 1:
                chunk_budget_seq_lens_cpu = _dcp_local_lengths(
                    chunk_budget_seq_lens_cpu,
                    self.dcp_world_size,
                    0,
                    self.cp_kv_cache_interleave_size,
                )
            # Fast metadata assumes non-DCP compressed lengths; keep the
            # original builder under DCP so local-length spans stay correct.
            if (
                self._use_v41_indexer_fast_meta
                and ilu_envs.VLLM_ILU_V41_INDEXER_FAST_META
                and self.dcp_world_size == 1
            ):
                step_cache = get_attn_step_cache()
                cache_key = (
                    "idx_prefill",
                    num_decodes,
                    num_prefills,
                    self.compress_ratio,
                    self.max_prefill_buffer_size,
                    max_logits_bytes,
                    rect,
                    query_start_loc_cpu.data_ptr(),
                    seq_lens_cpu.data_ptr(),
                    query_start_loc_cpu.numel(),
                    seq_lens_cpu.numel(),
                )
                cached = step_cache.get(cache_key) if step_cache is not None else None
                if cached is not None:
                    cached_chunks, cached_specs = cached
                    chunks = [
                        replace(c, block_table=indexer_block_table[req_slice])
                        for c, (req_slice, _) in zip(cached_chunks, cached_specs)
                    ]
                else:
                    chunk_specs = split_indexer_prefill_chunks(
                        chunk_budget_seq_lens_cpu,
                        prefill_query_lens_cpu,
                        self.max_prefill_buffer_size,
                        max_logits_bytes,
                        request_offset=num_decodes,
                        bf16_rectangular=rect,
                    )
                    chunks = self._build_prefill_chunks_fast(
                        chunk_specs,
                        query_start_loc_cpu,
                        seq_lens_cpu,
                        indexer_block_table,
                    )
                    if step_cache is not None:
                        step_cache[cache_key] = (chunks, chunk_specs)
            else:
                chunk_specs = split_indexer_prefill_chunks(
                    chunk_budget_seq_lens_cpu,
                    prefill_query_lens_cpu,
                    self.max_prefill_buffer_size,
                    max_logits_bytes,
                    request_offset=num_decodes,
                    bf16_rectangular=rect,
                )
                chunks = [
                    self.build_one_prefill_chunk(
                        req_slice,
                        query_slice,
                        query_start_loc_cpu,
                        seq_lens_cpu,
                        indexer_block_table,
                        skip_kv_gather=query_slice.start > 0,
                    )
                    for req_slice, query_slice in chunk_specs
                ]
            prefill_metadata = IluDeepseekV32IndexerPrefillMetadata(
                chunks=chunks,
            )

        decode_metadata = None
        if num_decodes > 0 and not getattr(
            self, "_fused_glm5next_decode_metadata", False
        ):
            torch.diff(
                common_attn_metadata.query_start_loc[: num_decodes + 1],
                out=self.decode_lens_buffer[:num_decodes],
            )
            decode_lens = self.decode_lens_buffer[:num_decodes]
            self.per_req_decode_lens_buffer[:num_decodes].copy_(
                self.decode_lens_buffer[:num_decodes]
            )
            decode_lens_cpu = torch.diff(
                common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
            )

            seq_lens = common_attn_metadata.seq_lens[:num_decodes]
            block_table = common_attn_metadata.block_table_tensor[:num_decodes, ...]

            max_decode_len = int(decode_lens_cpu.max().item())
            next_n = 1 + self.num_speculative_tokens
            use_native = not self.use_flattening and max_decode_len == next_n

            seq_lens, block_table, decode_lens, batch_size, requires_padding = (
                self._prepare_decode_tensors(
                    seq_lens=seq_lens,
                    block_table=block_table,
                    decode_lens=decode_lens,
                    decode_lens_cpu=decode_lens_cpu,
                    query_start_loc=common_attn_metadata.query_start_loc[:num_decodes],
                    num_decodes=num_decodes,
                    num_decode_tokens=num_decode_tokens,
                    use_native=use_native,
                    next_n=next_n,
                    max_decode_len=max_decode_len,
                )
            )

            # DeepGEMM is required for the paged MQA logits on CUDA devices
            if current_platform.is_cuda() and has_deep_gemm():
                self.scheduler_metadata_buffer[:] = get_paged_mqa_logits_metadata(
                    seq_lens,
                    _indexer_page_size(self.kv_cache_spec, self.compress_ratio),
                    self.num_sms,
                )
            # Leave the runner's kernel-page metadata unchanged for MLA/tail
            # consumers. Indexer decode reads the same table as its writer and
            # prefill, with no second mapping or decode-only allocation.
            indexer_common_metadata = replace(
                common_attn_metadata, block_table_tensor=indexer_block_table
            )
            decode_metadata = self.build_decode_metadata(
                indexer_common_metadata, num_decodes, decode_lens, num_decode_tokens
            )
        elif num_decodes > 0:
            indexer_common_metadata = replace(
                common_attn_metadata, block_table_tensor=indexer_block_table
            )
            decode_metadata = self._build_fused_decode_metadata(
                indexer_common_metadata, num_decodes, num_decode_tokens
            )

        attn_metadata = IluDeepseekV32IndexerMetadata(
            seq_lens=common_attn_metadata.seq_lens,
            num_reqs=common_attn_metadata.num_reqs,
            max_query_len=common_attn_metadata.max_query_len,
            max_seq_len=common_attn_metadata.max_seq_len,
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            query_start_loc=common_attn_metadata.query_start_loc,
            slot_mapping=slot_mapping,
            head_dim=128,
            block_table=indexer_block_table,
            token_to_req_indices=common_attn_metadata.token_to_req_indices(
                self.req_id_per_token_buffer
            ),
            num_states=int(self.kv_cache_spec.num_states),
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            prefill=prefill_metadata,
            decode=decode_metadata,
            pcp_world_size=self.pcp_world_size,
            dcp_world_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=self.cp_kv_cache_interleave_size,
            raw_slot_mapping=common_attn_metadata.slot_mapping,
        )

        return attn_metadata


class DP8IndexerBackend(IluDeepseekV41IndexerBackend):
    @staticmethod
    def get_builder_cls():
        return DP8IndexerMetadataBuilder


class DP8IndexerRatio2Backend(IluDeepseekV41IndexerRatio2Backend):
    @staticmethod
    def get_builder_cls():
        return DP8IndexerMetadataBuilder


def dp8_indexer_backend_cls(compress_ratio: int) -> type:
    if indexer_kv_dtype() == "int8" and compress_ratio == 2:
        return DP8IndexerRatio2Backend
    return DP8IndexerBackend
