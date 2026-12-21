# SPDX-License-Identifier: Apache-2.0
"""INT8 indexer metadata with the same compressed-page view as the shared worker."""

import os
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from vllm import envs
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.utils import split_decodes_and_prefills

from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadata,
    IluDeepseekV32IndexerPrefillChunkMetadata,
    IluDeepseekV32IndexerPrefillMetadata,
    _indexer_page_size,
    _prefill_context_lower_bound,
    split_indexer_prefill_chunks,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV41IndexerBackend as MainIndexerBackend,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV41IndexerMetadataBuilder as MainIndexerMetadataBuilder,
)

from .config import is_producer, resolve_indexer_role_backend

_DEFAULT_UPSTREAM_MAX_LOGITS_MB = 512
_IVCORE11_PRODUCER_DEFAULT_MAX_LOGITS_MB = 32
_IVCORE11_DEFAULT_MAX_LOGITS_MB = 64


def _resolve_prefill_max_logits_bytes(vllm_config: Any) -> int:
    configured = int(envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB)
    explicit_env = bool(os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "").strip())
    if explicit_env or configured != _DEFAULT_UPSTREAM_MAX_LOGITS_MB:
        return configured * 1024 * 1024
    # On 32 GiB BI-V150 PP1/PP3 stages, unconfigured upstream 512 MiB (or
    # 188-192 MiB BF16 logits buffers) exceeds the 44-78 MiB free VRAM headroom
    # and triggers XID 47 OOM during warmup or long C48 prefill.
    cap_mb = (
        _IVCORE11_PRODUCER_DEFAULT_MAX_LOGITS_MB
        if is_producer(vllm_config)
        else _IVCORE11_DEFAULT_MAX_LOGITS_MB
    )
    return cap_mb * 1024 * 1024


class IluDeepseekV41IndexerMetadataBuilder(MainIndexerMetadataBuilder):
    _prefill_ring_size: int = 4
    _prefill_ring_idx: int = 0
    _prefill_pin_ring: (
        list[tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.cuda.Event | None]]
        | None
    ) = None
    _empty_i32: torch.Tensor | None = None

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kwargs):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, **kwargs)
        self._fuse_decode_metadata = bool(layer_names) and (
            resolve_indexer_role_backend(
                vllm_config, layer_names[0], vllm_config.model_config.hf_config
            )
            == "decode_indexer_501"
        )
        pp_size = (
            getattr(
                getattr(vllm_config, "parallel_config", None),
                "pipeline_parallel_size",
                1,
            )
            or 1
        )
        max_conc = int(getattr(vllm_config, "max_concurrent_batches", 0) or 0)
        self._prefill_ring_size = max(4, max_conc + 1, int(pp_size) + 2)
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

        Avoids per-subchunk pageable blocking ``torch.tensor([0, sub_m], device=cuda)``,
        per-chunk transient ``.pin_memory()`` allocations, redundant ``kv_spans_from_batches``
        recomputation across M-subchunks, and per-chunk GPU subtraction kernels.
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
                    valid_np = ke_np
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
                    "req_slice": req_slice,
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
                n_cq = len(cu_q_np)
                pin_np[off : off + n_cq] = cu_q_np
                cu_q_slices.append((off, off + n_cq))
                off += n_cq
            else:
                pin_np[off] = 0
                pin_np[off + 1] = sub_m
                cu_q_slices.append((off, off + 2))
                off += 2

        gpu_slice = gpu_buf[:off]
        gpu_slice.copy_(pin_cpu[:off], non_blocking=True)
        if slot_ev is not None:
            slot_ev.record()

        if self._empty_i32 is None or self._empty_i32.device != self.device:
            self._empty_i32 = torch.empty(0, dtype=torch.int32, device=self.device)
        token_to_seq = self._empty_i32

        chunks: list[IluDeepseekV32IndexerPrefillChunkMetadata] = []
        for (
            rk,
            query_slice,
            _is_full,
            sub_m,
            _cu_q_np,
            cu_q_cpu,
            max_q_len,
        ), (cq_s, cq_e) in zip(chunk_q_plans, cu_q_slices):
            info = req_info[rk]
            req_slice = info["req_slice"]
            qs, qe = query_slice.start, query_slice.stop
            csl_s, csl_e = info["csl_slice"]
            num_reqs = info["num_reqs"]
            max_context_len = info["max_context_len"]

            context_lower_bound = 0
            if (
                max_context_len >= 8192
                and max_q_len > 8
                and sub_m == num_reqs * max_q_len
                and cdiv(max_q_len, 8) * num_reqs <= 10
            ):
                prefill_qsl = (
                    query_start_loc_cpu[req_slice.start : req_slice.stop + 1]
                    - query_start_loc_cpu[req_slice.start]
                )
                context_lower_bound = _prefill_context_lower_bound(
                    prefill_qsl,
                    seq_lens_cpu[req_slice],
                    query_slice,
                    compress_ratio,
                )

            chunks.append(
                IluDeepseekV32IndexerPrefillChunkMetadata(
                    cu_seqlen_ks=gpu_slice[info["ks_off"] + qs : info["ks_off"] + qe],
                    cu_seqlen_ke=gpu_slice[info["ke_off"] + qs : info["ke_off"] + qe],
                    valid_lens=gpu_slice[info["val_off"] + qs : info["val_off"] + qe],
                    cu_seq_lens=gpu_slice[csl_s:csl_e],
                    token_to_seq=token_to_seq,
                    total_seq_lens=info["total_seq_lens"],
                    cu_seqlens_q=gpu_slice[cq_s:cq_e],
                    block_table=indexer_block_table[req_slice],
                    token_start=info["token_start"] + qs,
                    token_end=info["token_start"] + qe,
                    num_reqs=num_reqs,
                    max_context_len=max_context_len,
                    max_q_len=max_q_len,
                    max_kv_len=max_context_len,
                    skip_kv_gather=qs > 0,
                    context_lower_bound=context_lower_bound,
                    cu_seqlens_q_cpu=cu_q_cpu,
                    seq_lens_comp_cpu=info["seq_lens_comp_cpu"],
                )
            )
        return chunks

    def _build_v41_fused_decode_metadata(
        self, common_attn_metadata, num_decodes, num_decode_tokens
    ):
        decode_metadata = self._build_fused_decode_metadata(
            common_attn_metadata, num_decodes, num_decode_tokens
        )
        decode_qsl_cpu = (
            common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
            - common_attn_metadata.query_start_loc_cpu[0]
        )
        decode_lens_cpu = torch.diff(decode_qsl_cpu)
        num_real_decode_tokens = int(decode_qsl_cpu[-1].item())
        max_q_len = int(decode_lens_cpu.max().item())
        nonzero_lens = decode_lens_cpu[decode_lens_cpu > 0]
        next_n = self.num_speculative_tokens + 1
        use_native = not self.use_flattening and max_q_len == next_n
        flatten = not use_native and max_q_len > 1
        if flatten and decode_metadata.decode_is_uniform:
            decode_metadata.decode_lens = decode_metadata.decode_lens[
                :num_real_decode_tokens
            ]
        if self.compress_ratio == 1:
            decode_metadata.seq_lens = common_attn_metadata.seq_lens[:num_decodes]
        decode_metadata.score_q_is_complete = (
            num_real_decode_tokens == num_decode_tokens
        )
        if (
            max_q_len in self.uniform_score_offsets
            and num_decode_tokens == num_decodes * max_q_len
            and not decode_metadata.requires_padding
            and int(decode_qsl_cpu[nonzero_lens.numel()]) == num_real_decode_tokens
        ):
            decode_metadata.uniform_score_q = self.uniform_score_offsets[max_q_len][
                : num_decodes + 1
            ]
        return decode_metadata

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
            max_logits_bytes = _resolve_prefill_max_logits_bytes(self.vllm_config)
            # Upper bound is exact for prefill rows (the `[num_decodes:]`
            # slice below).
            assert common_attn_metadata.seq_lens_cpu_upper_bound is not None
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            # Logits width is compressed-domain for V4; budget M*N with
            # uncompressed N over-splits and inflates kernel launch count.
            compressed_seq_lens_cpu = (
                seq_lens_cpu // self.compress_ratio
                if self.compress_ratio > 1
                else seq_lens_cpu
            )
            # Split-INT8 indexer scores into BF16 logits (2 bytes/elem), with
            # both dsv41_kernels and ixformer padding row stride to 32 columns.
            chunk_specs = split_indexer_prefill_chunks(
                compressed_seq_lens_cpu[num_decodes:],
                prefill_query_lens_cpu,
                self.max_prefill_buffer_size,
                max_logits_bytes,
                request_offset=num_decodes,
                logits_elem_bytes=2,
                logits_width_align=32,
            )
            if self.dcp_world_size == 1:
                chunks = self._build_prefill_chunks_fast(
                    chunk_specs,
                    query_start_loc_cpu,
                    seq_lens_cpu,
                    indexer_block_table,
                )
            else:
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
        if (
            self._fuse_decode_metadata
            and not num_prefills
            and 0 < num_decodes <= 8
            and 0 < num_decode_tokens <= 64
            and self.compress_ratio in (1, 2)
        ):
            decode_metadata = self._build_v41_fused_decode_metadata(
                replace(common_attn_metadata, block_table_tensor=indexer_block_table),
                num_decodes,
                num_decode_tokens,
            )
        elif num_decodes > 0:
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

            # Leave the runner's kernel-page metadata unchanged for MLA/tail
            # consumers. Indexer decode reads the same table as its writer and
            # prefill, with no second mapping or decode-only allocation.
            indexer_common_metadata = replace(
                common_attn_metadata, block_table_tensor=indexer_block_table
            )
            decode_metadata = self.build_decode_metadata(
                indexer_common_metadata, num_decodes, decode_lens, num_decode_tokens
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
        )

        return attn_metadata


class IluDeepseekV41IndexerBackend(MainIndexerBackend):
    @staticmethod
    def get_builder_cls():
        return IluDeepseekV41IndexerMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [64]


class IluDeepseekV41IndexerRatio2Backend(IluDeepseekV41IndexerBackend):
    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [128]


def indexer_backend_cls(compress_ratio):
    return (
        IluDeepseekV41IndexerRatio2Backend
        if compress_ratio == 2
        else IluDeepseekV41IndexerBackend
    )
