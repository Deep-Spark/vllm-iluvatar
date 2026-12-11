# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) Socket-8 L2-resident Markov, G=4 Target LM head, and SWA/compressor hooks.

Uses ``dsv41_kernels.ivcore11.{dspark, attention}`` directly with zero ``ctypes.CDLL``,
zero ``LD_PRELOAD``, and zero filesystem side effects. Installed explicitly from
``gpu_worker.py`` only when ``VLLM_ILU_DSV41_IVCORE11_BS2=1`` on ``ivcore11``.
"""

from __future__ import annotations

from contextlib import contextmanager, suppress
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

from . import ivcore11_bs2_enabled, load_ivcore11_kernels
from .attention import try_swa_page_spans

_INSTALLED = False
_GROUPS_INIT = False
_G4_SIZE = 4
_G4_GROUP: Any = None
_G4_RANK = -1
_SOCKET8_GROUP: Any = None
_SOCKET8_RANK = -1

_IN_TARGET_CG_T = 0
_IN_DSPARK_CG_REQS = 0
_TARGET_LOGITS_VALID_T = 0
_CUR_SORTED_INDICES: torch.Tensor | None = None
_CUR_LOGITS_INDICES: torch.Tensor | None = None

_TARGET_BUFS: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
_ENGRAM_BUFS: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
_S8_DRAFT_BUFS: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
_PREPARED_SWA_BUILDERS: set[int] = set()
_MODEL_RUNNER: Any = None


def ensure_groups(capture_stream: torch.cuda.Stream | None = None) -> None:
    global _G4_GROUP, _G4_RANK, _SOCKET8_GROUP, _SOCKET8_RANK, _GROUPS_INIT
    if _GROUPS_INIT:
        return
    from vllm.distributed import get_dp_group, get_tp_group

    if get_tp_group().world_size != 2 or get_dp_group().world_size != 8:
        return
    rank = dist.get_rank()
    for tp_i in range(2):
        tp_dp_ranks = [d * 2 + tp_i for d in range(8)]
        for begin in range(0, 8, _G4_SIZE):
            members = tp_dp_ranks[begin : begin + _G4_SIZE]
            grp = dist.new_group(members, backend="nccl", timeout=timedelta(seconds=90))
            if rank in members:
                _G4_GROUP = grp
                _G4_RANK = members.index(rank)
    for begin in (0, 8):
        members = list(range(begin, begin + 8))
        grp = dist.new_group(members, backend="nccl", timeout=timedelta(seconds=90))
        if rank in members:
            _SOCKET8_GROUP = grp
            _SOCKET8_RANK = members.index(rank)

    dev = torch.cuda.current_device()
    x4 = torch.zeros((4, 16), dtype=torch.bfloat16, device=dev)
    g4 = torch.zeros((16, 16), dtype=torch.bfloat16, device=dev)
    r4 = torch.zeros((16, 16), dtype=torch.bfloat16, device=dev)
    x8 = torch.zeros((8, 2), dtype=torch.float32, device=dev)
    g8 = torch.zeros((64, 2), dtype=torch.float32, device=dev)
    for st in [None, capture_stream] if capture_stream is not None else [None]:
        ctx = (
            torch.cuda.stream(st)
            if st is not None
            else contextmanager(lambda: (yield))()
        )
        with ctx:
            dist.all_gather_into_tensor(g4, x4, group=_G4_GROUP)
            dist.all_to_all_single(r4, g4, group=_G4_GROUP)
            dist.all_gather_into_tensor(g8, x8, group=_SOCKET8_GROUP)
    torch.cuda.synchronize()
    from .mhc_post import _MHC_SIDE_STREAMS
    from .shared_expert import get_shared_side_stream

    if dev not in _MHC_SIDE_STREAMS:
        _MHC_SIDE_STREAMS[dev] = torch.cuda.Stream(device=dev)
    get_shared_side_stream(torch.device("cuda", dev))
    _GROUPS_INIT = True


def _get_target_bufs(
    t: int, v_local: int, h: int, dtype: torch.dtype, device: torch.device
) -> dict[str, torch.Tensor]:
    key = (t, v_local, h, dtype)
    bufs = _TARGET_BUFS.get(key)
    if bufs is None:
        shard = v_local // _G4_SIZE
        bufs = {
            "g_in": torch.empty((_G4_SIZE * t, h), dtype=dtype, device=device),
            "g_part": torch.empty((_G4_SIZE * t, shard), dtype=dtype, device=device),
            "g_recv": torch.empty((_G4_SIZE * t, shard), dtype=dtype, device=device),
            "local_out": torch.empty((t, v_local), dtype=dtype, device=device),
            "tp_ag": torch.empty((2 * t, v_local), dtype=dtype, device=device),
            "full_out": torch.empty((t, 2 * v_local), dtype=dtype, device=device),
        }
        _TARGET_BUFS[key] = bufs
    return bufs


def run_ingraph_target_lm_head(causal_lm: Any, hs: torch.Tensor) -> None:
    if not ivcore11_bs2_enabled():
        return
    t = hs.shape[0]
    if t != _IN_TARGET_CG_T or not _GROUPS_INIT:
        return
    if hs.ndim != 2 or hs.dtype != torch.bfloat16:
        return
    w = causal_lm.lm_head.weight
    v_local, h = w.shape
    if v_local % _G4_SIZE != 0 or hs.shape[1] != h:
        return
    shard = v_local // _G4_SIZE
    w_shard = w.narrow(0, _G4_RANK * shard, shard)
    bufs = _get_target_bufs(t, v_local, h, hs.dtype, hs.device)
    hs_c = hs if hs.is_contiguous() else hs.contiguous()
    dist.all_gather_into_tensor(bufs["g_in"], hs_c, group=_G4_GROUP)
    torch.mm(bufs["g_in"], w_shard.t(), out=bufs["g_part"])
    dist.all_to_all_single(bufs["g_recv"], bufs["g_part"], group=_G4_GROUP)
    bufs["local_out"].copy_(
        bufs["g_recv"].view(_G4_SIZE, t, shard).transpose(0, 1).reshape(t, v_local)
    )


def consume_precomputed_target_local_logits(
    causal_lm: Any, hidden_states: torch.Tensor, local_only: bool = False
) -> torch.Tensor | None:
    global _TARGET_LOGITS_VALID_T
    t = _TARGET_LOGITS_VALID_T
    idx = (
        _CUR_SORTED_INDICES if _CUR_SORTED_INDICES is not None else _CUR_LOGITS_INDICES
    )
    if t <= 0 or idx is None or hidden_states.shape[0] != idx.shape[0]:
        return None
    v_local, h = causal_lm.lm_head.weight.shape
    bufs = _TARGET_BUFS.get((t, v_local, h, hidden_states.dtype))
    if bufs is None:
        return None
    _TARGET_LOGITS_VALID_T = 0
    if not local_only:
        from vllm.distributed import get_tp_group

        dist.all_gather_into_tensor(
            bufs["tp_ag"], bufs["local_out"], group=get_tp_group().device_group
        )
        bufs["full_out"].copy_(
            bufs["tp_ag"].view(2, t, v_local).transpose(0, 1).reshape(t, 2 * v_local)
        )
    src = bufs["local_out"] if local_only else bufs["full_out"]
    return src.index_select(0, idx)


def _run_socket8_markov(
    speculator: Any, num_reqs: int, head_hidden: torch.Tensor, iv11: Any
) -> None:
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather

    n_spec = speculator.num_speculative_steps
    num_sample = num_reqs * n_spec
    total_reqs = _G4_SIZE * num_reqs
    total_sample = total_reqs * n_spec

    sample_hidden = head_hidden[speculator.sample_indices[:num_sample]]
    normed = speculator.model.model.norm(sample_hidden)
    if not normed.is_contiguous():
        normed = normed.contiguous()
    w = speculator.model.lm_head.weight
    v_tp, h = w.shape
    v_8 = v_tp // _G4_SIZE
    tp_rank = get_tp_group().rank_in_group
    vocab_start = tp_rank * v_tp + _G4_RANK * v_8

    w_8 = w.narrow(0, _G4_RANK * v_8, v_8)
    markov_w2 = speculator.model.model.markov_head.markov_w2.weight
    m_off = vocab_start if markov_w2.shape[0] >= 2 * v_tp else (_G4_RANK * v_8)
    m_8 = markov_w2.narrow(0, m_off, v_8)

    key = (num_reqs, n_spec, v_8, h, normed.dtype)
    bufs = _S8_DRAFT_BUFS.get(key)
    if bufs is None:
        dev = normed.device
        bufs = {
            "g_in": torch.empty((total_sample, h), dtype=normed.dtype, device=dev),
            "base_shard": torch.empty(
                (total_sample, v_8), dtype=normed.dtype, device=dev
            ),
            "draft_shard": torch.empty(
                (total_sample, v_8), dtype=normed.dtype, device=dev
            ),
            "recv_shard": torch.empty(
                (total_sample, v_8), dtype=normed.dtype, device=dev
            ),
            "loc_tp_draft": torch.empty(
                (num_reqs, n_spec, v_tp), dtype=normed.dtype, device=dev
            ),
            "l_pack": torch.empty(
                (num_reqs * (3 + n_spec),), dtype=torch.int64, device=dev
            ),
            "g_pack": torch.empty(
                (total_reqs * (3 + n_spec),), dtype=torch.int64, device=dev
            ),
            "g_temp": torch.empty((total_reqs,), dtype=torch.float32, device=dev),
            "g_seed": torch.empty((total_reqs,), dtype=torch.int64, device=dev),
            "prev_all": torch.empty((total_reqs,), dtype=torch.int64, device=dev),
            "g_pos": torch.empty((total_sample,), dtype=torch.int64, device=dev),
            "me_all": torch.empty((total_reqs, 256), dtype=torch.bfloat16, device=dev),
            "mb_all": torch.empty((total_reqs, v_8), dtype=torch.bfloat16, device=dev),
            "bmax": torch.empty((total_reqs, 16), dtype=torch.float32, device=dev),
            "bidx": torch.empty((total_reqs, 16), dtype=torch.int32, device=dev),
            "pairs_loc": torch.empty((total_reqs, 2), dtype=torch.float32, device=dev),
            "pairs_g8": torch.empty(
                (8, total_reqs, 2), dtype=torch.float32, device=dev
            ),
            "l_rids": torch.empty((num_reqs,), dtype=torch.int32, device=dev),
            "g_rids": torch.empty((total_reqs,), dtype=torch.int32, device=dev),
            "send_s8": torch.empty((total_sample, v_8), dtype=normed.dtype, device=dev),
            "recv_s8": torch.empty((8, n_spec, v_8), dtype=normed.dtype, device=dev),
        }
        _S8_DRAFT_BUFS[key] = bufs

    dist.all_gather_into_tensor(bufs["g_in"], normed, group=_G4_GROUP)
    torch.mm(bufs["g_in"], w_8.t(), out=bufs["base_shard"])

    idx_map_flat = speculator.sample_idx_mapping[:num_sample]
    sample_pos_flat = speculator.sample_pos[:num_sample]
    in_ids = speculator.input_buffers.input_ids
    anc_idx = speculator._anchor_idx[:num_reqs]

    iv11.dspark.dspark_socket8_pack_meta_1buf(
        idx_map_flat,
        sample_pos_flat,
        speculator.temperature,
        speculator.seeds,
        in_ids,
        anc_idx,
        bufs["l_pack"],
        num_reqs,
        n_spec,
    )
    dist.all_gather_into_tensor(bufs["g_pack"], bufs["l_pack"], group=_G4_GROUP)
    iv11.dspark.dspark_socket8_unpack_meta_1buf(
        bufs["g_pack"],
        bufs["g_temp"],
        bufs["g_seed"],
        bufs["prev_all"],
        bufs["g_pos"],
        total_reqs,
        n_spec,
    )

    for i in range(n_spec):
        bufs["me_all"].copy_(speculator.model.markov_embed(bufs["prev_all"]))
        torch.mm(bufs["me_all"], m_8.t(), out=bufs["mb_all"])
        iv11.dspark.dspark_socket8_local_gumbel_step(
            bufs["base_shard"],
            bufs["mb_all"],
            bufs["draft_shard"],
            bufs["g_temp"],
            bufs["g_seed"],
            bufs["g_pos"],
            bufs["bmax"],
            bufs["bidx"],
            bufs["pairs_loc"],
            total_reqs,
            n_spec,
            i,
            v_8,
            vocab_start,
        )
        dist.all_gather_into_tensor(
            bufs["pairs_g8"].view(8 * total_reqs, 2),
            bufs["pairs_loc"],
            group=_SOCKET8_GROUP,
        )
        iv11.dspark.dspark_socket8_pick_winner(
            bufs["pairs_g8"],
            speculator.draft_tokens,
            bufs["prev_all"],
            total_reqs,
            num_reqs,
            _G4_RANK,
            i,
        )

    if num_reqs == 2 and getattr(_MODEL_RUNNER, "batch_sharder", None) is not None:
        iv11.dspark.dspark_socket8_pack_req_ids(
            idx_map_flat, bufs["l_rids"], num_reqs, n_spec
        )
        dist.all_gather_into_tensor(bufs["g_rids"], bufs["l_rids"], group=_G4_GROUP)
        iv11.dspark.dspark_socket8_prep_send_s8(
            bufs["draft_shard"], bufs["g_rids"], bufs["send_s8"], n_spec, v_8
        )
        dist.all_to_all_single(
            bufs["recv_s8"].view(8 * n_spec, v_8),
            bufs["send_s8"],
            group=_SOCKET8_GROUP,
        )
        iv11.dspark.dspark_socket8_scatter_owner_cache_parity(
            bufs["recv_s8"],
            speculator.draft_logits,
            idx_map_flat,
            tp_rank,
            n_spec,
            v_8,
        )
    else:
        dist.all_to_all_single(bufs["recv_shard"], bufs["draft_shard"], group=_G4_GROUP)
        bufs["loc_tp_draft"].copy_(
            bufs["recv_shard"]
            .view(_G4_SIZE, num_reqs, n_spec, v_8)
            .permute(1, 2, 0, 3)
            .reshape(num_reqs, n_spec, v_tp)
        )
        full_draft = tensor_model_parallel_all_gather(bufs["loc_tp_draft"], dim=-1)
        if not full_draft.is_contiguous():
            full_draft = full_draft.contiguous()
        iv11.dspark.dspark_tp2_scatter_cache(
            full_draft,
            speculator.draft_logits,
            idx_map_flat,
            num_reqs,
            n_spec,
            speculator.vocab_size,
        )


def install_ivcore11_runtime(model_runner: Any = None) -> None:
    """Install BI-V150S runtime fastpaths scoped to ``VLLM_ILU_DSV41_IVCORE11_BS2=1``."""
    global _INSTALLED, _MODEL_RUNNER
    if model_runner is not None:
        _MODEL_RUNNER = model_runner
    if _INSTALLED or not ivcore11_bs2_enabled():
        return
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return

    import sys

    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )
    from vllm.v1.worker.gpu.cudagraph_utils import (
        CudaGraphManager,
        ModelCudaGraphManager,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.batch_shard import BatchSharder
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    from vllm_iluvatar.models.deepseek_v41.compressor import (
        IluCompressorMetadata,
        IluCompressorMetadataBuilder,
    )
    from vllm_iluvatar.models.deepseek_v41.engram import IluEngram
    from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark import speculator as ilu_spec

    # 1. Scope CUDAGraph capture for Target (G=4 LM head) and DSpark (Socket-8 Markov)
    orig_capture = CudaGraphManager.capture
    if not getattr(orig_capture, "_iv11_wrapped", False):

        def _iv11_capture(self, create_forward_fn, *args, **kwargs):
            def _wrapped_create(desc, warmup=False):
                if desc.cg_mode == CUDAGraphMode.FULL:
                    cap_st = (
                        self._capture_stream(desc)
                        if hasattr(self, "_capture_stream")
                        else None
                    )
                    ensure_groups(cap_st)
                orig_fn = create_forward_fn(desc, warmup=warmup)
                if desc.cg_mode != CUDAGraphMode.FULL:
                    return orig_fn
                mname = type(self).__name__

                def _run_scoped(cg_mode):
                    global _IN_TARGET_CG_T, _IN_DSPARK_CG_REQS
                    prev_t, prev_d = _IN_TARGET_CG_T, _IN_DSPARK_CG_REQS
                    if mname == "ModelCudaGraphManager" and desc.num_tokens in (
                        6,
                        12,
                        18,
                        24,
                    ):
                        _IN_TARGET_CG_T = desc.num_tokens
                    elif mname == "DFlashCudaGraphManager" and desc.num_reqs in (
                        1,
                        2,
                        3,
                        4,
                    ):
                        _IN_DSPARK_CG_REQS = desc.num_reqs
                    try:
                        return orig_fn(cg_mode)
                    finally:
                        _IN_TARGET_CG_T, _IN_DSPARK_CG_REQS = prev_t, prev_d

                return _run_scoped

            return orig_capture(self, _wrapped_create, *args, **kwargs)

        _iv11_capture._iv11_wrapped = True
        CudaGraphManager.capture = _iv11_capture

    # 2. Target LM head replay & BatchSharder lifecycle (+ same-parity Owner A2A guard)
    orig_shard = BatchSharder.shard_sampler_inputs
    if not getattr(orig_shard, "_iv11_wrapped", False):

        def _iv11_shard(self, input_batch, grammar_output):
            global _CUR_SORTED_INDICES
            res = orig_shard(self, input_batch, grammar_output)
            _CUR_SORTED_INDICES = res[1]
            return res

        _iv11_shard._iv11_wrapped = True
        BatchSharder.shard_sampler_inputs = _iv11_shard

    orig_rfg = ModelCudaGraphManager.run_fullgraph
    if not getattr(orig_rfg, "_iv11_wrapped", False):

        def _iv11_rfg(self, batch_desc):
            global _TARGET_LOGITS_VALID_T
            out = orig_rfg(self, batch_desc)
            if batch_desc.num_tokens in (6, 12, 18, 24) and any(
                k[0] == batch_desc.num_tokens for k in _TARGET_BUFS
            ):
                _TARGET_LOGITS_VALID_T = batch_desc.num_tokens
            else:
                _TARGET_LOGITS_VALID_T = 0
            return out

        _iv11_rfg._iv11_wrapped = True
        ModelCudaGraphManager.run_fullgraph = _iv11_rfg

    orig_exec = GPUModelRunner.execute_model
    if not getattr(orig_exec, "_iv11_wrapped", False):

        def _iv11_exec(self, scheduler_output, *args, **kwargs):
            global _TARGET_LOGITS_VALID_T, _CUR_SORTED_INDICES, _CUR_LOGITS_INDICES
            _TARGET_LOGITS_VALID_T = 0
            _CUR_SORTED_INDICES = None
            _CUR_LOGITS_INDICES = None
            return orig_exec(self, scheduler_output, *args, **kwargs)

        _iv11_exec._iv11_wrapped = True
        GPUModelRunner.execute_model = _iv11_exec

    orig_sample = GPUModelRunner.sample
    if not getattr(orig_sample, "_iv11_wrapped", False):

        def _iv11_sample(self, hidden_states, input_batch, *args, **kwargs):
            global _CUR_LOGITS_INDICES, _TARGET_LOGITS_VALID_T, _CUR_SORTED_INDICES
            _CUR_LOGITS_INDICES = input_batch.logits_indices
            if (
                self.batch_sharder is not None
                and self.speculator is not None
                and getattr(self.speculator, "draft_logits", None) is not None
                and input_batch.num_draft_tokens > 0
            ):
                im = input_batch.idx_mapping_np
                if im.shape[0] == 2 and (int(im[0]) & 1) == (int(im[1]) & 1):
                    from vllm.distributed import get_tp_group

                    tp_grp = get_tp_group()
                    owner_tp = int(im[0]) & 1
                    missing_slot = int(im[1]) if owner_tp == 0 else int(im[0])
                    buf = self.speculator.draft_logits[missing_slot]
                    dist.broadcast(
                        buf, src=tp_grp.ranks[1 - owner_tp], group=tp_grp.device_group
                    )
            try:
                return orig_sample(self, hidden_states, input_batch, *args, **kwargs)
            finally:
                _TARGET_LOGITS_VALID_T = 0
                _CUR_SORTED_INDICES = None
                _CUR_LOGITS_INDICES = None

        _iv11_sample._iv11_wrapped = True
        GPUModelRunner.sample = _iv11_sample

    # 3. Socket-8 L2-resident Markov + TP2 eager Markov via dsv41_kernels.ivcore11.dspark
    orig_seq = ilu_spec.sample_sequential
    if not getattr(orig_seq, "_iv11_wrapped", False):

        def _iv11_sample_sequential(
            self, num_reqs: int, head_hidden: torch.Tensor
        ) -> None:
            if (
                get_tensor_model_parallel_world_size() != 2
                or self._draft_topk is not None
                or not ilu_spec._draft_supports_local_logits(self.model)
                or self.draft_logits is None
                or getattr(self, "use_fp64_gumbel", False)
                or getattr(self, "_d2t_scatter_index", None) is not None
                or getattr(self, "draft_watermarker", None) is not None
                or getattr(self, "use_acceptance_estimator", False)
                or getattr(self, "use_confidence_head", False)
            ):
                return orig_seq(self, num_reqs, head_hidden)

            if num_reqs == _IN_DSPARK_CG_REQS and _GROUPS_INIT:
                return _run_socket8_markov(self, num_reqs, head_hidden, iv11)

            n_spec = self.num_speculative_steps
            num_sample = num_reqs * n_spec
            sample_hidden = head_hidden[self.sample_indices[:num_sample]]
            base_logits = self.model.compute_draft_logits_local(sample_hidden)
            if not base_logits.is_contiguous():
                base_logits = base_logits.contiguous()
            vocab_start, _ = self.model.get_draft_vocab_shard()
            local_v = base_logits.shape[-1]
            valid_local_v = max(0, min(local_v, self.vocab_size - vocab_start))

            buf_cache = getattr(self, "_iv11_tp2_markov_bufs", None)
            if buf_cache is None:
                buf_cache = {}
                self._iv11_tp2_markov_bufs = buf_cache
            key = (num_reqs, n_spec, local_v, base_logits.dtype)
            bufs = buf_cache.get(key)
            if bufs is None:
                dev = base_logits.device
                bufs = {
                    "local_draft": torch.empty(
                        (num_reqs, n_spec, local_v), dtype=base_logits.dtype, device=dev
                    ),
                    "block_max": torch.empty(
                        (num_reqs, 64), dtype=torch.float32, device=dev
                    ),
                    "block_argmax": torch.empty(
                        (num_reqs, 64), dtype=torch.int32, device=dev
                    ),
                    "local_pairs": torch.empty(
                        (num_reqs, 2), dtype=torch.float32, device=dev
                    ),
                    "next_prev": torch.empty(
                        (num_reqs,), dtype=torch.int64, device=dev
                    ),
                }
                buf_cache[key] = bufs

            idx_map_flat = self.sample_idx_mapping[:num_sample]
            sample_pos_flat = self.sample_pos[:num_sample]
            bufs["next_prev"].copy_(
                self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
            )
            for i in range(n_spec):
                me = self.model.markov_embed(bufs["next_prev"])
                bias = self.model.markov_bias_local(me)
                if not bias.is_contiguous():
                    bias = bias.contiguous()
                iv11.dspark.dspark_tp2_local_gumbel_step(
                    base_logits,
                    bias,
                    bufs["local_draft"],
                    idx_map_flat,
                    sample_pos_flat,
                    self.temperature,
                    self.seeds,
                    bufs["block_max"],
                    bufs["block_argmax"],
                    bufs["local_pairs"],
                    num_reqs,
                    n_spec,
                    i,
                    local_v,
                    valid_local_v,
                    vocab_start,
                )
                gathered = tensor_model_parallel_all_gather(bufs["local_pairs"], dim=-1)
                if not gathered.is_contiguous():
                    gathered = gathered.contiguous()
                iv11.dspark.dspark_tp2_pick_winner(
                    gathered, self.draft_tokens, bufs["next_prev"], num_reqs, n_spec, i
                )
            full_draft = tensor_model_parallel_all_gather(bufs["local_draft"], dim=-1)
            if not full_draft.is_contiguous():
                full_draft = full_draft.contiguous()
            iv11.dspark.dspark_tp2_scatter_cache(
                full_draft,
                self.draft_logits,
                idx_map_flat,
                num_reqs,
                n_spec,
                self.vocab_size,
            )

        _iv11_sample_sequential._iv11_wrapped = True
        ilu_spec.sample_sequential = _iv11_sample_sequential
        DSparkSpeculator._sample_sequential = _iv11_sample_sequential

    # 4. Single-kernel fused IluCompressorMetadataBuilder.build
    orig_comp = IluCompressorMetadataBuilder.build
    if not getattr(orig_comp, "_iv11_wrapped", False):

        def _iv11_comp_build(
            self, common_prefix_len, common_attn_metadata, fast_build=False
        ):
            cm = common_attn_metadata
            bt = cm.block_table_tensor
            pos = cm.positions
            qsl = cm.query_start_loc
            num_tokens = cm.slot_mapping.numel()
            num_actual = cm.num_actual_tokens
            num_reqs = cm.num_reqs
            if (
                pos is not None
                and bt.is_cuda
                and pos.is_cuda
                and qsl.is_cuda
                and bt.dtype == torch.int32
                and qsl.dtype == torch.int32
                and pos.dtype in (torch.int64, torch.int32)
                and num_tokens <= self.slot_mapping_buffer.shape[0]
                and num_reqs <= 64
            ):
                t2r = self.token_to_req_indices[:num_tokens]
                sm = self.slot_mapping_buffer[:num_tokens]
                iv11.dspark.compressor_slot_map(
                    qsl,
                    bt,
                    pos,
                    t2r,
                    sm,
                    num_reqs,
                    num_actual,
                    num_tokens,
                    self.capacity,
                )
                return IluCompressorMetadata(
                    slot_mapping=sm,
                    query_start_loc=qsl,
                    token_to_req_indices=t2r,
                    capacity=self.capacity,
                )
            return orig_comp(
                self, common_prefix_len, common_attn_metadata, fast_build=fast_build
            )

        _iv11_comp_build._iv11_wrapped = True
        IluCompressorMetadataBuilder.build = _iv11_comp_build

    # 5. Batched SWA page-span metadata preparation (1 launch for all 43 SWA groups)
    import vllm.v1.worker.gpu.attn_utils as _attn_utils
    from vllm.v1.attention.backend import CommonAttentionMetadata

    _orig_bam = _attn_utils.build_attn_metadata
    if not getattr(_orig_bam, "_iv11_wrapped", False):

        def _iv11_build_attn_metadata(
            attn_groups,
            num_reqs,
            num_tokens,
            query_start_loc_gpu,
            query_start_loc_cpu,
            max_query_len,
            seq_lens,
            max_seq_len,
            block_tables,
            slot_mappings,
            kv_cache_config,
            *args,
            **kwargs,
        ):
            for_cg = kwargs.get("for_cudagraph_capture", False)
            causal = kwargs.get("causal", True)
            ubatch_idx = kwargs.get("ubatch_idx", 0)
            specific = kwargs.get("model_specific_attn_metadata")
            if len(args) > 6 and specific is None:
                specific = args[6]
            if len(args) > 7 and "for_cudagraph_capture" not in kwargs:
                for_cg = args[7]
            if len(args) > 8 and "causal" not in kwargs:
                causal = args[8]
            if len(args) > 10 and "ubatch_idx" not in kwargs:
                ubatch_idx = args[10]

            _PREPARED_SWA_BUILDERS.clear()
            if (
                not for_cg
                and (num_reqs, num_tokens, max_query_len) == (2, 12, 6)
                and attn_groups
                and attn_groups[0]
            ):
                cm_stub = CommonAttentionMetadata(
                    query_start_loc=query_start_loc_gpu,
                    query_start_loc_cpu=query_start_loc_cpu,
                    seq_lens=seq_lens[:num_reqs],
                    max_seq_len=max_seq_len,
                    num_reqs=num_reqs,
                    num_actual_tokens=num_tokens,
                    max_query_len=max_query_len,
                    block_table_tensor=block_tables[0],
                    slot_mapping=slot_mappings[0],
                    causal=(
                        causal
                        if isinstance(causal, (bool, torch.Tensor))
                        else causal.get(0, True)
                    ),
                )
                n_prep = try_swa_page_spans(
                    attn_groups,
                    ubatch_idx,
                    cm_stub,
                    slot_mappings,
                    block_tables,
                    causal,
                    specific,
                )
                for gi in range(n_prep):
                    for ag in attn_groups[gi]:
                        _PREPARED_SWA_BUILDERS.add(
                            id(ag.get_metadata_builder(ubatch_idx))
                        )
            try:
                return _orig_bam(
                    attn_groups,
                    num_reqs,
                    num_tokens,
                    query_start_loc_gpu,
                    query_start_loc_cpu,
                    max_query_len,
                    seq_lens,
                    max_seq_len,
                    block_tables,
                    slot_mappings,
                    kv_cache_config,
                    *args,
                    **kwargs,
                )
            finally:
                _PREPARED_SWA_BUILDERS.clear()

        _iv11_build_attn_metadata._iv11_wrapped = True
        _attn_utils.build_attn_metadata = _iv11_build_attn_metadata
        for mod in list(sys.modules.values()):
            if (
                mod is not None
                and getattr(mod, "build_attn_metadata", None) is _orig_bam
            ):
                with suppress(Exception):
                    mod.build_attn_metadata = _iv11_build_attn_metadata

    # 6. Engram G=4 intra-socket Cross-DP projection
    orig_engram = IluEngram.apply
    if not getattr(orig_engram, "_iv11_wrapped", False):

        def _iv11_engram_apply(self, hidden_states: torch.Tensor, rows: torch.Tensor):
            if (
                self.wkv_scale is None
                and _GROUPS_INIT
                and _IN_TARGET_CG_T > 0
                and rows.shape[0] == _IN_TARGET_CG_T
                and rows.dtype == torch.bfloat16
                and self.wkv_weight is not None
                and self.wkv_weight.dtype == torch.bfloat16
                and self.wkv_weight.shape[0] % _G4_SIZE == 0
            ):
                x = rows.flatten(-2)
                if not x.is_contiguous():
                    x = x.contiguous()
                t, k = x.shape
                n = self.wkv_weight.shape[0]
                shard = n // _G4_SIZE
                w_shard = self.wkv_weight.narrow(0, _G4_RANK * shard, shard)
                ekey = (self.layer_id, t, k, n, x.dtype)
                ebufs = _ENGRAM_BUFS.get(ekey)
                if ebufs is None:
                    ebufs = {
                        "g_in": torch.empty(
                            (_G4_SIZE * t, k), dtype=x.dtype, device=x.device
                        ),
                        "g_part": torch.empty(
                            (_G4_SIZE * t, shard), dtype=x.dtype, device=x.device
                        ),
                        "g_recv": torch.empty(
                            (_G4_SIZE * t, shard), dtype=x.dtype, device=x.device
                        ),
                        "out": torch.empty((t, n), dtype=x.dtype, device=x.device),
                    }
                    _ENGRAM_BUFS[ekey] = ebufs
                dist.all_gather_into_tensor(ebufs["g_in"], x, group=_G4_GROUP)
                torch.mm(ebufs["g_in"], w_shard.t(), out=ebufs["g_part"])
                dist.all_to_all_single(
                    ebufs["g_recv"], ebufs["g_part"], group=_G4_GROUP
                )
                ebufs["out"].copy_(
                    ebufs["g_recv"]
                    .view(_G4_SIZE, t, shard)
                    .transpose(0, 1)
                    .reshape(t, n)
                )
                return self._gate(hidden_states, ebufs["out"])
            return orig_engram(self, hidden_states, rows)

        _iv11_engram_apply._iv11_wrapped = True
        IluEngram.apply = _iv11_engram_apply

    # 7. Candidate Gumbel with pre-computed lane keys for DSpark + FLy recovery
    import vllm.v1.worker.gpu.spec_decode.dspark.speculator as _sp_mod

    from .candidate_gumbel import gumbel_sample as _cand_gumbel

    if not getattr(_sp_mod.gumbel_sample, "_iv11_wrapped", False):
        _lane_cache: dict[torch.device, torch.Tensor] = {}

        def _iv11_gumbel_sample(logits, *args, **kwargs):
            dev = logits.device
            lanes = _lane_cache.get(dev)
            if lanes is None:
                lanes = torch.arange(64, dtype=torch.int32, device=dev)
                _lane_cache[dev] = lanes
            kwargs.setdefault("lane_keys", lanes)
            return _cand_gumbel(logits, *args, **kwargs)

        _iv11_gumbel_sample._iv11_wrapped = True
        _sp_mod.gumbel_sample = _iv11_gumbel_sample

    _INSTALLED = True
