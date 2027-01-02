# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 SWA metadata methods for DP8 prefill."""

from __future__ import annotations

import ixformer.inference.functions as ixfops
import numpy as np
import torch
import vllm.envs as envs
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata
from vllm.v1.attention.backends.utils import split_decodes_and_prefills

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.attn_step_cache import (
    get_attn_step_cache,
    get_replay_start_cpu,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_sparse_swa import (
    _LAYER_TYPE_C4A,
    _LAYER_TYPE_C128A,
    _LAYER_TYPE_SWAONLY,
    build_dspark_noncausal_swa_indices,
)


class DP8SWAMetadataMixin:
    """Pinned staging and shared prefill metadata for DeepSeek-V4.1 SWA."""

    _swa_ring_size: int = 4
    _swa_ring_idx: int = 0
    _swa_ring_init_cap: int = 512
    _swa_pin_ring: (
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

    def _build_prefill_metadata(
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
        orig_replay_start_ptr = 0 if replay_start is None else replay_start.data_ptr()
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
            if isinstance(rs_cpu, dict):
                rs_cpu = rs_cpu.get(orig_replay_start_ptr)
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
                    0 if rs_is_zero else orig_replay_start_ptr,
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
                            if block_table.shape[1] > 0:
                                block_cols.clamp_(max=block_table.shape[1] - 1)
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
