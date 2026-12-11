# SPDX-License-Identifier: Apache-2.0
"""Bind CoreX 5.0.1 target Decode MoE loader views, rank metadata, and NVSM transport."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from dsv41_kernels.ivcore11 import decode_expert
from vllm import envs
from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.runner.moe_runner import get_layer_from_name

from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    _decode_max_tokens_per_rank_from_config,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_moe_padding import (
    _gathered_router_padding,
)

from .config import decode_ll_requested, decode_ll_uses_nvsm
from .expert_comm import NvsmTransport
from .moe_tensors import Weights, forward_dp_ep, mixed_experts, route, shared

logger = init_logger(__name__)

_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_TRANSPORTS: dict[tuple[int, int], NvsmTransport] = {}


def _p21_prefix_padding_active(ctx) -> bool:
    extra = getattr(ctx, "additional_kwargs", None)
    return bool(extra and "prefix_decode_tokens" in extra)


@contextmanager
def _gather_p21_prefix_padding(ctx, dist_group, sizes: list[int]):
    """Gather explicit P21 prefix padding masks when VLLM_MOE_SKIP_PADDING=0."""
    local_padding = ctx.is_padding
    if local_padding is None or getattr(ctx, "_ilu_is_padding_gathered", False):
        yield
        return
    cache = getattr(ctx, "_ilu_gathered_router_padding", None)
    if cache is None:
        cache = {}
        ctx._ilu_gathered_router_padding = cache
    key = (id(dist_group), tuple(sizes), local_padding.data_ptr())
    if key not in cache:
        local_size = sizes[dist_group.rank_in_group]
        mask = local_padding[:local_size].to(torch.int8)
        cache[key] = dist_group.all_gatherv(mask, dim=0, sizes=sizes).bool()
    prev_gathered = getattr(ctx, "_ilu_is_padding_gathered", False)
    ctx.is_padding = cache[key]
    ctx._ilu_is_padding_gathered = True
    try:
        yield
    finally:
        ctx.is_padding = local_padding
        ctx._ilu_is_padding_gathered = prev_gathered


def _linear_weights(layer, *, keep_original: bool) -> tuple:
    scheme = layer.scheme
    weight, scale, static, zero, adjust = scheme._get_layer_params(layer)
    assert (
        static is None
        and zero is None
        and adjust is None
        and getattr(layer, "bias", None) is None
    )
    info = scheme.gemm_info
    assert info.pad_k == info.k and info.get_pad_n() == info.get_n()
    assert info.format_str in ("NN", "TN"), (
        f"Unexpected shared linear format: {info.format_str}"
    )
    if info.format_str == "NN":
        w_nn = weight
    else:
        # Transpose [N, K] TN -> [K, N] NN once so dsv41_kernels.ivcore11.shared_expert.w8a8_gemm
        # hits the native dsv41_shared_tile kernel on ivcore11.
        w_nn = weight.data.t().contiguous()
        if not keep_original:
            # Do not mutate layer.scheme.gemm_info if original path could inspect it,
            # only hold the NN view when keep_original=True; when keep_original=False,
            # original Linear forward is never called.
            layer.weight = torch.nn.Parameter(w_nn, requires_grad=False)
    return w_nn, scale, "NN", info.get_n()


def _prepare_foldq_weights(
    run,
    routed,
    *,
    keep_original: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    quant_method = getattr(routed, "quant_method", getattr(run, "_quant_method", None))
    assert quant_method is not None, "Missing MoE quant_method on routed_experts/runner"
    base_method = getattr(quant_method, "old_quant_method", quant_method)
    rw = getattr(base_method, "_runtime_weights", None)
    if rw is not None:
        fmt_id = rw.spec.format_id
        assert rw.spec.layout == "NN" and fmt_id in (
            "ixinfer_w4a8_nn_v2",
            "ixmm_w4a8_nn",
        ), f"Unsupported 5.0.1 routed weight spec: {rw.spec}"
        w13_src = rw.w13_weight
        w2_src = rw.w2_weight
        mult = float(rw.spec.code_multiplier)
        s13_src = rw.w13_weight_scale
        s2_src = rw.w2_weight_scale
    else:
        fmt_id = "layer_nn_v1"
        w13_src = routed.w13_weight
        w2_src = routed.w2_weight
        mult = 1.0
        s13_src = routed.w13_weight_scale
        s2_src = routed.w2_weight_scale

    assert tuple(w13_src.shape) == (24, 5120, 2304), tuple(w13_src.shape)
    assert tuple(w2_src.shape) == (24, 2304, 2560), tuple(w2_src.shape)

    s13_plain = s13_src.reshape(24, 4608).float() * mult
    s13 = (
        torch.stack(
            [
                s13_plain[:, :2304].reshape(24, 144, 16),
                s13_plain[:, 2304:].reshape(24, 144, 16),
            ],
            dim=2,
        )
        .reshape(24, 4608)
        .contiguous()
    )
    s2 = (s2_src.reshape(24, 5120).float() * mult).contiguous()

    orig_cpu_pair = (
        (w13_src.data.cpu().clone(), w2_src.data.cpu().clone())
        if keep_original
        else None
    )

    # Reorder in-place via a temporary buffer per projection so all 40 target
    # layers (including diagnostic layer 0) add 0 permanent bytes to resident GPU
    # weight memory, preserving full Decode KV cache capacity on every DP rank.
    tmp1 = torch.empty_like(w13_src)
    decode_expert.reorder(w13_src, tmp1, 1, False)
    w13_src.data.copy_(tmp1)
    del tmp1

    tmp2 = torch.empty_like(w2_src)
    decode_expert.reorder(w2_src, tmp2, 2, False)
    w2_src.data.copy_(tmp2)
    del tmp2

    foldq_cpu_pair = (
        (w13_src.data.cpu().clone(), w2_src.data.cpu().clone())
        if keep_original
        else None
    )

    return w13_src, w2_src, s13, s2, fmt_id, orig_cpu_pair, foldq_cpu_pair


class Binding501:
    def __init__(self, ffn, vllm_config, *, layer_id: int, keep_original: bool) -> None:
        self.ffn = ffn
        self.layer_id = layer_id
        run = ffn.experts
        routed = run.routed_experts
        self.ll_enabled = decode_ll_requested(
            run.moe_config.moe_parallel_config.all2all_backend
        )
        if self.ll_enabled:
            from vllm_iluvatar.distributed.device_communicators.all2all import (
                BufferWrapper,
            )

            if not decode_ll_uses_nvsm():
                raise ValueError("Direct-W2 requires the NVSM low-latency backend")
            _, handle = ffn._get_forward_dp_ep_ll_all2all()
            if not isinstance(handle, BufferWrapper) or handle.buffer is None:
                raise ValueError("Direct-W2 requires an initialized NVSM BufferWrapper")
            self._comm = handle.buffer
        routed._ensure_moe_quant_config_init()
        routing = run.router

        assert routed.local_num_experts == 24 and routed.global_num_experts == 384
        assert not routed.apply_router_weight_on_input
        assert (
            getattr(run, "routed_input_transform", None) is None
            and getattr(run, "routed_output_transform", None) is None
        )
        assert (
            getattr(routing, "num_fused_shared_experts", 0) == 0
            and ffn.gate.tid2eid is None
        )
        assert (
            getattr(routing, "scoring_func", "sqrtsoftplus") == "sqrtsoftplus"
            and getattr(
                routed, "swiglu_limit", getattr(run.moe_config, "swiglu_limit", 10.0)
            )
            == 10.0
            and getattr(ffn.shared_experts, "swiglu_limit", 10.0) == 10.0
        )
        assert (os.getenv("VLLM_ILU_DS41_ROUTER_SPLITK") or "0").strip() == "0"

        self.tp = get_tp_group()
        self.dp = get_dp_group()
        self.ep = get_ep_group()
        self.tp_size = int(self.tp.world_size)
        self.tp_rank = int(self.tp.rank_in_group)
        self.dp_rank = int(self.dp.rank_in_group)
        self.ep_rank = int(self.ep.rank_in_group)
        assert self.ep.world_size == 16 and self.tp_size in (1, 2)
        assert self.dp.world_size * self.tp_size == 16
        assert (
            self.ep_rank
            == self.dp_rank * self.tp_size + self.tp_rank
            == int(routed.moe_config.ep_rank)
        )
        self.rank = self.ep_rank

        (
            w13_fq,
            w2_fq,
            s13,
            s2,
            fmt_id,
            self._orig_routed_cpu,
            self._foldq_routed_cpu,
        ) = _prepare_foldq_weights(run, routed, keep_original=keep_original)
        shared_up = _linear_weights(
            ffn.shared_experts.gate_up_proj, keep_original=keep_original
        )
        shared_down = _linear_weights(
            ffn.shared_experts.down_proj, keep_original=keep_original
        )
        act = ffn.shared_experts.act_fn
        fuse_quant = bool(getattr(act, "fuse_quant", False))
        assert not fuse_quant or getattr(act, "fuse_quant_output_padding", 0) == 0

        self.weights = Weights(
            gate=ffn.gate.weight,
            bias=routing.e_score_correction_bias,
            vision_bias=routing.bias_vl,
            sentinel=int(getattr(routing, "image_sentinel_lo", 0) or 0),
            normalize=bool(routing.renormalize),
            route_scale=float(routing.routed_scaling_factor),
            reduce_scale=float(getattr(routed, "_ilu_output_scale", 1.0)),
            w13=w13_fq,
            w2=w2_fq,
            s13=s13,
            s2=s2,
            shared_up=shared_up,
            shared_down=shared_down,
            fuse_activation_quant=fuse_quant,
        )
        self.read_ids = bool(
            getattr(routing, "_hash_indices_table", None) is not None
            or getattr(routing, "bias_vl", None) is not None
        )
        self._transport: NvsmTransport | None = None
        self.d_chunk = int(vllm_config.scheduler_config.max_num_batched_tokens)
        self.max_ll_tokens = _decode_max_tokens_per_rank_from_config(vllm_config)
        # A full, balanced DP/EP step routes chunk * top_k rows to each rank
        # on average. Skew above this reserve uses a temporary buffer. Compact
        # replay splits larger inputs into launches of at most 16384 rows.
        self.mixed_reserve_rows = min(
            self.d_chunk * int(run.moe_config.experts_per_token),
            16384,
        )
        if self.ll_enabled:
            # Eagerly bind the process-wide cached NVSM transport for every
            # layer during init so L1..L39 never invoke dist.barrier lazily
            # inside forward() and always have the true TP-sharded max_ll_tokens.
            _ = self.transport
        self.fixed_reserve_rows = (
            routed.local_num_experts * self.ep.world_size * self.max_ll_tokens
            if self.ll_enabled
            else 0
        )
        self.source_weight_format = fmt_id

        if layer_id == 0:
            self.workspace(self.mixed_reserve_rows)
            fixed_rows = self.fixed_reserve_rows
            if self.ll_enabled:
                # Preallocate fixed-slot workspace & segment buffers during
                # profiling, before KV sizing.
                transport = self.transport
                self.workspace(fixed_rows, fixed=True)
                transport.segment_buffers(w13_fq.device, fixed_rows)

            vote = (
                True,
                fmt_id,
                tuple(w13_fq.shape),
                tuple(w2_fq.shape),
                tuple(shared_up[0].shape),
                tuple(shared_down[0].shape),
                fuse_quant,
                self.ll_enabled,
                fixed_rows,
                self.mixed_reserve_rows,
            )
            votes = [None] * 16
            dist.all_gather_object(votes, vote, group=self.ep.cpu_group)
            if any(v != vote for v in votes):
                raise RuntimeError(
                    f"Inconsistent ILUVATAR_DSV41_DECODE_MOE_44 binding across 16 D ranks: {votes}"
                )
            logger.info_once(
                "Bound CoreX 5.0.1 Decode MoE (4.4 tensor path) on all 16 EP ranks "
                "(tp=%d, dp=%d, source_format=%s, fuse_shared_quant=%s, ll_enabled=%s, "
                "fixed_rows=%d, mixed_reserve_rows=%d).",
                self.tp_size,
                self.dp.world_size,
                fmt_id,
                fuse_quant,
                self.ll_enabled,
                fixed_rows,
                self.mixed_reserve_rows,
            )

    def sizes(self) -> list[int]:
        dp_meta = get_forward_context().dp_metadata
        assert dp_meta is not None
        with dp_meta.sp_local_sizes(self.ffn.experts.moe_config.sp_size):
            sizes = dp_meta.get_chunk_sizes_across_dp_rank()
        assert sizes is not None
        return sizes

    def gather(self, x: torch.Tensor, ids: torch.Tensor | None, sizes: list[int]):
        assert sizes[self.dp_rank] == x.shape[0], (sizes[self.dp_rank], x.shape[0])
        if ids is not None:
            return self.dp.all_gatherv([x, ids], dim=0, sizes=sizes)
        return self.dp.all_gatherv(x, dim=0, sizes=sizes), None

    def gathered_padding(self, sizes: list[int]):
        ctx = get_forward_context()
        if envs.VLLM_MOE_SKIP_PADDING:
            return _gathered_router_padding(ctx, self.dp, sizes)
        if _p21_prefix_padding_active(ctx) and ctx.is_padding is not None:
            return _gather_p21_prefix_padding(ctx, self.dp, sizes)
        return nullcontext()

    def padding(self) -> torch.Tensor | None:
        ctx = get_forward_context()
        # Upstream vLLM leaves input_buffers.is_padding filled with True during
        # CUDA graph capture and only resets it when VLLM_MOE_SKIP_PADDING=1.
        # P21 prefix steps explicitly attach a valid mask with prefix_decode_tokens.
        if not envs.VLLM_MOE_SKIP_PADDING and not _p21_prefix_padding_active(ctx):
            return None
        return ctx.is_padding

    def reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self.ep.all_reduce(x)

    def combine_mixed(
        self, partial: torch.Tensor, sizes: list[int], local: slice
    ) -> torch.Tensor:
        if (
            self.tp_size > 1
            and sizes[self.dp_rank] > 0
            and all(s == sizes[0] for s in sizes)
        ):
            local_out = self.dp.reduce_scatter(partial, dim=0)
            return self.tp.all_reduce(local_out)
        return self.ep.all_reduce(partial)[local]

    @property
    def transport(self) -> NvsmTransport:
        if self._transport is None:
            key = (id(self._comm), self.rank)
            tr = _TRANSPORTS.get(key)
            if tr is None or tr.comm is not self._comm:
                # Serialize JIT load on rank 0 first if uncached so 16 ranks do not race.
                if self.rank == 0:
                    tr = NvsmTransport(self._comm, expected_rank=0)
                    dist.barrier(group=self.ep.cpu_group)
                else:
                    dist.barrier(group=self.ep.cpu_group)
                    tr = NvsmTransport(self._comm, expected_rank=self.rank)
                _TRANSPORTS[key] = tr
            self.max_ll_tokens = int(tr.max_num_tokens)
            self._transport = tr
        return self._transport

    def workspace(self, rows: int, fixed: bool = False):
        device = self.weights.w13.device
        need = decode_expert.workspace_size(rows)
        if not fixed and rows > self.mixed_reserve_rows:
            return (
                torch.zeros(need, dtype=torch.int8, device=device),
                torch.empty((24, 3), dtype=torch.int32, device=device),
            )
        key = (device, bool(fixed))
        entry = _SCRATCH.get(key)
        if entry is None or entry[0].numel() < need:
            entry = (
                torch.zeros(need, dtype=torch.int8, device=device),
                torch.empty((24, 3), dtype=torch.int32, device=device),
            )
            _SCRATCH[key] = entry
        return entry


def _pair_metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    if a.numel() == 0:
        return {
            "shape": list(a.shape),
            "max_abs": 0.0,
            "relative_l2": 0.0,
            "non_finite": 0,
        }
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    return {
        "shape": list(a.shape),
        "max_abs": float(diff.max().item()),
        "relative_l2": float((diff.norm() / bf.norm().clamp_min(1e-10)).item()),
        "non_finite": int((~torch.isfinite(a)).sum().item()),
    }


def _run_diagnostic_verify(
    *,
    diag_dir: Path,
    step_idx: int,
    candidate_fn,
    original_fn,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None,
    ids_flat: torch.Tensor | None,
    bound: Binding501,
    pure: bool,
) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return candidate_fn()

    ctx = get_forward_context()
    saved_pred = getattr(ctx, "ilu_v41_image_token_pred", None)
    saved_has_img = bool(getattr(ctx, "ilu_v41_has_image_tokens", False))
    raw_local_img_flag = (
        bool(saved_pred.item()) if saved_pred is not None else saved_has_img
    )

    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    sizes = bound.sizes()
    pad = bound.padding()
    valid_n = (
        int((~pad[: x.shape[0]].bool()).sum().item())
        if pad is not None and x.shape[0] > 0
        else int(x.shape[0])
    )

    cand_out = candidate_fn()
    sh_c = (
        shared(x, bound.weights)[:valid_n]
        if valid_n > 0
        else x.new_empty((0, x.shape[-1]))
    )
    runner = bound.ffn.experts
    gate_mod = runner.gate if runner.gate is not None else bound.ffn.gate

    if not pure:
        entire, gathered_ids = bound.gather(x, ids_flat, sizes)
        sentinel = bound.weights.sentinel
        gathered_image_rows = (
            int(
                ((gathered_ids >= sentinel) & (gathered_ids < sentinel + 5))
                .sum()
                .item()
            )
            if (
                gathered_ids is not None
                and bound.weights.vision_bias is not None
                and sentinel > 0
            )
            else 0
        )
        with bound.gathered_padding(sizes):
            sc_c_all, sel_c_all = route(
                entire, gathered_ids, bound.padding(), bound.weights
            )
        partial_c = mixed_experts(entire, sc_c_all, sel_c_all, bound.weights, bound)
    else:
        entire = None
        gathered_ids = None
        gathered_image_rows = 0
        partial_c = None
        if valid_n > 0:
            sc_c, sel_c = route(x, ids_flat, pad, bound.weights)

    assert bound._orig_routed_cpu is not None and bound._foldq_routed_cpu is not None
    bound.weights.w13.data.copy_(bound._orig_routed_cpu[0], non_blocking=False)
    bound.weights.w2.data.copy_(bound._orig_routed_cpu[1], non_blocking=False)
    try:
        # 1. Run raw 5.0.1 baseline with unmodified per-rank ctx image flag
        ctx.ilu_v41_image_token_pred = None
        ctx.ilu_v41_has_image_tokens = raw_local_img_flag
        orig_raw_out = original_fn(hidden_states, input_ids)

        if not pure:
            assert entire is not None and partial_c is not None
            logits_o_all, _ = gate_mod(entire)
            ctx.ilu_v41_image_token_pred = None
            ctx.ilu_v41_has_image_tokens = raw_local_img_flag
            with bound.gathered_padding(sizes):
                sc_o_raw, sel_o_raw = runner.router.select_experts(
                    hidden_states=entire,
                    router_logits=logits_o_all,
                    topk_indices_dtype=torch.int32,
                    input_ids=gathered_ids,
                )

            if gathered_image_rows > 0:
                # 2. Run 5.0.1 baseline with cross-DP-consistent image flag so all
                # 16 EP ranks apply bias_vl to gathered image sentinel rows.
                ctx.ilu_v41_image_token_pred = None
                ctx.ilu_v41_has_image_tokens = True
                with bound.gathered_padding(sizes):
                    sc_o_vl, sel_o_vl = runner.router.select_experts(
                        hidden_states=entire,
                        router_logits=logits_o_all,
                        topk_indices_dtype=torch.int32,
                        input_ids=gathered_ids,
                    )
                partial_o_vl = runner.routed_experts.forward_modular(
                    x=entire,
                    topk_weights=sc_o_vl,
                    topk_ids=sel_o_vl.to(runner._quant_method.topk_indices_dtype),
                    shared_experts=None,
                    shared_experts_input=None,
                )
                ctx.ilu_v41_image_token_pred = None
                ctx.ilu_v41_has_image_tokens = True
                orig_vl_out = original_fn(hidden_states, input_ids)
            else:
                sc_o_vl, sel_o_vl = sc_o_raw, sel_o_raw
                partial_o_vl = runner.routed_experts.forward_modular(
                    x=entire,
                    topk_weights=sc_o_vl,
                    topk_ids=sel_o_vl.to(runner._quant_method.topk_indices_dtype),
                    shared_experts=None,
                    shared_experts_input=None,
                )
                orig_vl_out = orig_raw_out
        else:
            orig_vl_out = orig_raw_out
    finally:
        ctx.ilu_v41_image_token_pred = saved_pred
        ctx.ilu_v41_has_image_tokens = saved_has_img
        bound.weights.w13.data.copy_(bound._foldq_routed_cpu[0], non_blocking=False)
        bound.weights.w2.data.copy_(bound._foldq_routed_cpu[1], non_blocking=False)

    c2d = cand_out.reshape(-1, cand_out.shape[-1])[:valid_n]
    o2d_raw = orig_raw_out.reshape(-1, orig_raw_out.shape[-1])[:valid_n]
    o2d_vl = orig_vl_out.reshape(-1, orig_vl_out.shape[-1])[:valid_n]
    sh_o = (
        bound.ffn.shared_experts(x)[:valid_n]
        if valid_n > 0
        else x.new_empty((0, x.shape[-1]))
    )
    sh_m = _pair_metrics(sh_c, sh_o)
    sh_c_red = (
        bound.tp.all_reduce(sh_c.clone()) if bound.tp_size > 1 and valid_n > 0 else sh_c
    )
    sh_o_red = (
        bound.tp.all_reduce(sh_o.clone()) if bound.tp_size > 1 and valid_n > 0 else sh_o
    )
    coll_m = _pair_metrics(c2d - sh_c_red, o2d_vl - sh_o_red)

    if not pure:
        assert partial_c is not None
        topk_eq = bool(torch.equal(sel_c_all, sel_o_vl.to(torch.int32)))
        topk_w_m = _pair_metrics(sc_c_all, sc_o_vl)
        raw_topk_eq = bool(torch.equal(sel_c_all, sel_o_raw.to(torch.int32)))
        raw_mismatch_rows = int(
            (sel_c_all != sel_o_raw.to(torch.int32)).any(dim=-1).sum().item()
        )
        expert_partial_m = _pair_metrics(partial_c, partial_o_vl)
    elif valid_n > 0:
        logits_o, _ = gate_mod(x)
        try:
            ctx.ilu_v41_image_token_pred = None
            ctx.ilu_v41_has_image_tokens = raw_local_img_flag
            sc_o, sel_o = runner.router.select_experts(
                hidden_states=x,
                router_logits=logits_o,
                topk_indices_dtype=torch.int32,
                input_ids=ids_flat,
            )
        finally:
            ctx.ilu_v41_image_token_pred = saved_pred
            ctx.ilu_v41_has_image_tokens = saved_has_img
        topk_eq = bool(torch.equal(sel_c[:valid_n], sel_o[:valid_n].to(torch.int32)))
        topk_w_m = _pair_metrics(sc_c[:valid_n], sc_o[:valid_n])
        raw_topk_eq = topk_eq
        raw_mismatch_rows = int(
            (sel_c[:valid_n] != sel_o[:valid_n].to(torch.int32))
            .any(dim=-1)
            .sum()
            .item()
        )
        expert_partial_m = None
    else:
        topk_eq = True
        topk_w_m = {
            "shape": [0, 6],
            "max_abs": 0.0,
            "relative_l2": 0.0,
            "non_finite": 0,
        }
        raw_topk_eq = True
        raw_mismatch_rows = 0
        expert_partial_m = None

    rec = {
        "step": step_idx,
        "rank": bound.rank,
        "pure_decode": pure,
        "sizes": list(sizes),
        "local_rows": int(x.shape[0]),
        "valid_rows": valid_n,
        "gathered_rows": int(sum(sizes)) if not pure else int(x.shape[0]),
        "gathered_image_rows": gathered_image_rows,
        "raw_501_local_image_flag": raw_local_img_flag,
        "raw_501_gathered_topk_ids_equal": raw_topk_eq,
        "raw_501_gathered_topk_mismatch_rows": raw_mismatch_rows,
        "input_norm": float(x[:valid_n].float().norm().item()) if valid_n > 0 else 0.0,
        "topk_ids_equal": topk_eq,
        "topk_weights": topk_w_m,
        "expert_partial_before_combine": expert_partial_m,
        "shared": sh_m,
        "collective": coll_m,
        "final_vs_501_baseline": _pair_metrics(c2d, o2d_vl),
        "final_vs_501_raw_unpatched_vl": _pair_metrics(c2d, o2d_raw),
    }
    out_file = diag_dir / f"diag-rank-{bound.rank:02d}.jsonl"
    with out_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return cand_out


def bind_decode_moe_501(ffn, vllm_config, *, layer_id: int) -> None:
    role = getattr(vllm_config.kv_transfer_config, "kv_role", None)
    bound: Binding501 | None = None
    original = ffn.forward
    diag_env = os.environ.get("ILUVATAR_DSV41_DECODE_MOE_44_DIAG_DIR", "").strip()
    attest_env = os.environ.get("ILUVATAR_DSV41_DECODE_MOE_44_ATTEST_DIR", "").strip()
    diag_dir = Path(diag_env) if (diag_env and layer_id == 0) else None
    attest_dir = Path(attest_env) if attest_env else diag_dir
    if diag_dir is not None:
        diag_dir.mkdir(parents=True, exist_ok=True)
    if attest_dir is not None and layer_id == 0:
        attest_dir.mkdir(parents=True, exist_ok=True)

    diag_step = 0
    diag_max_steps = int(
        os.environ.get("ILUVATAR_DSV41_DECODE_MOE_44_DIAG_MAX_STEPS", "96")
    )

    def forward(
        hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        nonlocal bound, diag_step
        if bound is None:
            bound = Binding501(
                ffn,
                vllm_config,
                layer_id=layer_id,
                keep_original=(diag_dir is not None),
            )
            if layer_id == 0 and attest_dir is not None:
                info = {
                    "rank": bound.rank,
                    "ep_rank": bound.ep_rank,
                    "dp_rank": bound.dp_rank,
                    "tp_rank": bound.tp_rank,
                    "tp_size": bound.tp_size,
                    "pid": os.getpid(),
                    "role": role,
                    "origin": __file__,
                    "moe_tensors_file": forward_dp_ep.__code__.co_filename,
                    "source_weight_format": bound.source_weight_format,
                    "gate": list(bound.weights.gate.shape),
                    "w13": list(bound.weights.w13.shape),
                    "w2": list(bound.weights.w2.shape),
                    "shared_up": list(bound.weights.shared_up[0].shape),
                    "shared_down": list(bound.weights.shared_down[0].shape),
                    "fuse_activation_quant": bound.weights.fuse_activation_quant,
                    "d_chunk": bound.d_chunk,
                    "max_ll_tokens": bound.max_ll_tokens,
                    "fixed_reserve_rows": bound.fixed_reserve_rows,
                    "fixed_reserve_bytes": (
                        decode_expert.workspace_size(bound.fixed_reserve_rows)
                        if bound.fixed_reserve_rows > 0
                        else 0
                    ),
                    "mixed_reserve_rows": bound.mixed_reserve_rows,
                    "mixed_reserve_bytes": decode_expert.workspace_size(
                        bound.mixed_reserve_rows
                    ),
                }
                (attest_dir / f"rank-{bound.rank:02d}.json").write_text(
                    json.dumps(info, indent=2)
                )

        if bound.read_ids and input_ids is None:
            raise ValueError("DeepSeek V4.1 vision MoE routing requires input_ids.")

        router_input = (
            hidden_states[-1] if isinstance(hidden_states, tuple) else hidden_states
        )
        shape = router_input.shape
        x = router_input.reshape(-1, shape[-1])
        ids = (
            ffn._flatten_input_ids_for_moe(input_ids, shape) if bound.read_ids else None
        )
        # Decide pure vs mixed using the DP-global max row count so all 16 EP
        # ranks always enter the exact same collective path (NVSM vs NCCL).
        ctx = get_forward_context()
        dp_meta = getattr(ctx, "dp_metadata", None)
        counts = (
            getattr(dp_meta, "num_tokens_across_dp_cpu", None)
            if dp_meta is not None
            else None
        )
        max_dp_rows = int(counts.max()) if counts is not None else int(x.shape[0])
        max_shard_rows = (max_dp_rows + bound.tp_size - 1) // bound.tp_size
        pure = bool(
            bound.ll_enabled
            and ffn._is_all_ranks_decode_only()
            and max_shard_rows <= bound.max_ll_tokens
        )

        def candidate() -> torch.Tensor:
            if not pure and ffn.experts._encode_layer_name() == "from_forward_context":
                assert get_layer_from_name("from_forward_context") is ffn.experts
            return forward_dp_ep(x, ids, bound.weights, bound, pure).view(shape)

        if (
            diag_dir is not None
            and diag_step < diag_max_steps
            and not torch.cuda.is_current_stream_capturing()
        ):
            active = [(diag_dir / "ACTIVE").is_file() if bound.rank == 0 else False]
            dist.broadcast_object_list(
                active,
                src=dist.get_global_rank(bound.ep.cpu_group, 0),
                group=bound.ep.cpu_group,
            )
            if active[0]:
                diag_step += 1
                return _run_diagnostic_verify(
                    diag_dir=diag_dir,
                    step_idx=diag_step,
                    candidate_fn=candidate,
                    original_fn=original,
                    hidden_states=hidden_states,
                    input_ids=input_ids,
                    ids_flat=ids,
                    bound=bound,
                    pure=pure,
                )
        return candidate()

    ffn.forward = forward
