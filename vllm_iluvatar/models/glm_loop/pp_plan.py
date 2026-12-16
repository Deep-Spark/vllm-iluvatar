# SPDX-License-Identifier: Apache-2.0
"""Memory-aware Looped-PP planning and validation for GLM-5.4."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vllm.logger import init_logger

from .layout import GlmLoopLayout

logger = init_logger(__name__)

_GIB = 1024**3
_LOGGED_PLAN_KEYS: set[tuple[Any, ...]] = set()


@dataclass(frozen=True)
class HopSpec:
    """Precise per-hop P2P payload contract between two PP stages."""

    src_rank: int
    dst_rank: int
    carries_residual: bool
    carries_topk: bool
    carries_loop_state: bool
    topk_anchor_slot: int | None = None


@dataclass(frozen=True)
class StageWeightEstimate:
    """Estimated parameter weight and runtime load metrics for one PP rank."""

    pp_rank: int
    region_label: str
    start_physical: int
    end_physical: int
    virtual_spans: tuple[tuple[int, int], ...]
    dense_layers: int
    moe_layers: int
    effective_compute_layers: float
    effective_kv_layers: float
    est_weight_bytes: int
    extras: tuple[str, ...]
    recvs_topk: bool
    sends_topk: bool

    @property
    def est_weight_gib(self) -> float:
        return self.est_weight_bytes / _GIB


@dataclass(frozen=True)
class GlmLoopModelMemoryModel:
    """Per-component parameter byte model derived from HF text/vision configs."""

    dense_layer_bytes: int
    moe_layer_bytes: int
    embed_bytes: int
    lm_head_bytes: int
    mtp_bytes: int
    visual_bytes: int
    first_k_dense_replace: int
    has_mtp: bool
    has_visual: bool

    @classmethod
    def from_configs(
        cls,
        text_config: Any,
        *,
        vision_config: Any = None,
        quant_config: Any = None,
        has_mtp: bool = False,
        language_model_only: bool = True,
        tp_size: int = 1,
        dp_size: int = 1,
        enable_expert_parallel: bool = False,
    ) -> GlmLoopModelMemoryModel:
        hidden = int(getattr(text_config, "hidden_size", 6144))
        inter = int(getattr(text_config, "intermediate_size", 12288))
        moe_inter = int(getattr(text_config, "moe_intermediate_size", 2048))
        n_routed = int(getattr(text_config, "n_routed_experts", 256))
        n_shared = int(getattr(text_config, "n_shared_experts", 1) or 0)
        q_lora = int(getattr(text_config, "q_lora_rank", 2048) or 0)
        kv_lora = int(getattr(text_config, "kv_lora_rank", 512))
        n_heads = int(getattr(text_config, "num_attention_heads", 64))
        qk_nope = int(getattr(text_config, "qk_nope_head_dim", 192))
        qk_rope = int(getattr(text_config, "qk_rope_head_dim", 64))
        v_head = int(getattr(text_config, "v_head_dim", 256))
        vocab = int(getattr(text_config, "vocab_size", 154880))
        first_dense = int(getattr(text_config, "first_k_dense_replace", 3))

        tp = max(1, int(tp_size or 1))
        dp = max(1, int(dp_size or 1))
        ep_divisor = tp * dp if enable_expert_parallel else tp

        is_quant = quant_config is not None or bool(
            getattr(text_config, "quantization_config", None)
        )
        # Checkpoint stores dense/MoE linear weights in FP8 (1B + ~1.5% block scale)
        # when quantized, and BF16 (2B) otherwise; embed/lm_head remain BF16.
        lin_bpe = 1.015 if is_quant else 2.0

        # MLA + Indexer attention parameters per physical layer (per-rank sharded).
        q_a_elems = hidden * q_lora if q_lora > 0 else 0
        q_b_elems = (q_lora if q_lora > 0 else hidden) * n_heads * (qk_nope + qk_rope)
        kv_a_elems = hidden * (kv_lora + qk_rope)
        kv_b_elems = kv_lora * n_heads * (qk_nope + v_head)
        o_elems = n_heads * v_head * hidden
        idx_heads = int(getattr(text_config, "index_n_heads", 32))
        idx_dim = int(getattr(text_config, "index_head_dim", 128))
        idx_elems = hidden * (idx_heads * idx_dim + idx_dim + idx_heads)
        attn_elems = (
            q_a_elems + kv_a_elems + idx_elems + (q_b_elems + kv_b_elems + o_elems) / tp
        )
        attn_bytes = int(attn_elems * lin_bpe)

        dense_mlp_bytes = int(3 * hidden * inter * lin_bpe / tp)
        routed_bytes = int(n_routed * 3 * hidden * moe_inter * lin_bpe / ep_divisor)
        shared_bytes = int(n_shared * 3 * hidden * moe_inter * lin_bpe / tp)
        moe_mlp_bytes = routed_bytes + shared_bytes + hidden * n_routed * 4

        dense_layer_bytes = attn_bytes + dense_mlp_bytes
        moe_layer_bytes = attn_bytes + moe_mlp_bytes
        embed_bytes = (vocab * hidden * 2) // tp
        lm_head_bytes = (vocab * hidden * 2) // tp
        n_nextn = max(1, int(getattr(text_config, "num_nextn_predict_layers", 1) or 1))
        # GlmLoopMTPLayer.eh_proj is ReplicatedLinear (not TP-sharded), and
        # GlmLoopMTPModel owns its own embed_tokens + per-layer shared_head.head.
        mtp_layer_bytes = (
            moe_layer_bytes + int((2 * hidden * hidden) * lin_bpe) + lm_head_bytes
        )
        mtp_bytes = embed_bytes + n_nextn * mtp_layer_bytes

        visual_bytes = 0
        if not language_model_only and vision_config is not None:
            v_hidden = int(getattr(vision_config, "hidden_size", 1024))
            v_inter = int(getattr(vision_config, "intermediate_size", 4096))
            v_depth = int(getattr(vision_config, "depth", 24))
            v_proj_inter = int(
                getattr(vision_config, "projection_intermediate_size", 10240)
            )
            v_out = int(getattr(vision_config, "out_hidden_size", hidden))
            per_vblock = 4 * v_hidden * v_hidden + 3 * v_hidden * v_inter
            merger = v_out * v_out + 3 * v_out * v_proj_inter
            visual_bytes = int((v_depth * per_vblock + merger) * 2 / tp)

        return cls(
            dense_layer_bytes=dense_layer_bytes,
            moe_layer_bytes=moe_layer_bytes,
            embed_bytes=embed_bytes,
            lm_head_bytes=lm_head_bytes,
            mtp_bytes=mtp_bytes,
            visual_bytes=visual_bytes,
            first_k_dense_replace=first_dense,
            has_mtp=has_mtp,
            has_visual=not language_model_only and visual_bytes > 0,
        )

    def estimate_stage(
        self, start_p: int, end_p: int, pp_rank: int, pp_size: int
    ) -> tuple[int, int, int, tuple[str, ...]]:
        n_dense = max(0, min(end_p, self.first_k_dense_replace) - start_p)
        n_moe = max(0, end_p - max(start_p, self.first_k_dense_replace))
        weight_bytes = n_dense * self.dense_layer_bytes + n_moe * self.moe_layer_bytes
        extras: list[str] = []
        if pp_rank == 0:
            weight_bytes += self.embed_bytes
            extras.append("embed")
            if self.has_visual:
                weight_bytes += self.visual_bytes
                extras.append("visual")
        if pp_rank == pp_size - 1:
            weight_bytes += self.lm_head_bytes
            extras.append("lm_head")
            if self.has_mtp:
                weight_bytes += self.mtp_bytes
                extras.append("mtp")
        return n_dense, n_moe, weight_bytes, tuple(extras)


def _query_device_total_memory_no_ctx() -> int | None:
    """Query total GPU VRAM without initializing a CUDA context in CPU/parent processes."""
    try:
        import torch

        if torch.cuda.is_initialized() and torch.cuda.device_count() > 0:
            idx = torch.cuda.current_device()
            return int(torch.cuda.get_device_properties(idx).total_memory)
    except Exception:
        pass

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        stripped = visible.strip()
        if stripped in ("", "-1", "NoDevFiles"):
            return None
        first_tok = stripped.split(",")[0].strip()
    else:
        first_tok = "0"

    try:
        try:
            from vllm.third_party import pynvml
        except ImportError:
            import pynvml

        pynvml.nvmlInit()
        try:
            if first_tok.isdigit():
                handle = pynvml.nvmlDeviceGetHandleByIndex(int(first_tok))
            else:
                handle = pynvml.nvmlDeviceGetHandleByUUID(first_tok.encode("utf-8"))
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return int(mem.total)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def resolve_device_vram_budget(
    vllm_config: Any = None,
    *,
    vram_bytes: int | None = None,
    gpu_memory_utilization: float | None = None,
) -> tuple[int | None, int | None]:
    """Return ``(total_vram_bytes, usable_budget_bytes)`` or ``(None, None)`` on CPU."""
    util = gpu_memory_utilization
    if util is None and vllm_config is not None:
        cache_cfg = getattr(vllm_config, "cache_config", None)
        if cache_cfg is not None:
            raw_util = getattr(cache_cfg, "gpu_memory_utilization", None)
            if isinstance(raw_util, (int, float)) and 0 < float(raw_util) <= 1.0:
                util = float(raw_util)
    if util is None:
        util = 0.90

    total = vram_bytes
    if total is None:
        dev_cfg = getattr(vllm_config, "device_config", None)
        dev_type = getattr(dev_cfg, "device_type", None)
        if dev_type == "cpu":
            return None, None
        total = _query_device_total_memory_no_ctx()

    if total is None or total <= 0:
        return None, None
    return int(total), int(total * float(util))


def expand_physical_range_to_virtual_spans(
    layout: GlmLoopLayout, start_physical: int, end_physical: int
) -> tuple[tuple[int, int], ...]:
    """Expand a contiguous physical range ``[start, end)`` into sorted disjoint virtual spans."""
    if start_physical >= end_physical:
        return ()
    slots: list[int] = []
    for physical in range(start_physical, end_physical):
        slots.extend(layout.physical_to_slots(physical))
    slots.sort()
    spans: list[tuple[int, int]] = []
    span_start = slots[0]
    prev = slots[0]
    for slot in slots[1:]:
        if slot == prev + 1:
            prev = slot
        else:
            spans.append((span_start, prev + 1))
            span_start = prev = slot
    spans.append((span_start, prev + 1))
    return tuple(spans)


def _split_even_with_remainder(
    start: int, length: int, num_stages: int, *, reverse_remainder: bool = False
) -> list[tuple[int, int]]:
    base, rem = divmod(length, num_stages)
    ranges: list[tuple[int, int]] = []
    cur = start
    for idx in range(num_stages):
        add = (
            (1 if idx >= num_stages - rem else 0)
            if reverse_remainder
            else (1 if idx < rem else 0)
        )
        cnt = base + add
        ranges.append((cur, cur + cnt))
        cur += cnt
    return ranges


def _region_candidate_splits(
    start: int,
    length: int,
    num_stages: int,
    indexer_types: Sequence[str],
    *,
    is_prelude: bool = False,
    is_loop: bool = False,
    is_coda: bool = False,
) -> list[list[tuple[int, int]]]:
    if num_stages <= 0:
        return []
    if num_stages == 1:
        return [[(start, start + length)]]
    if num_stages > length:
        return []

    candidates: list[list[tuple[int, int]]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()

    def _add(rngs: list[tuple[int, int]]) -> None:
        key = tuple(rngs)
        if key not in seen and all(e > s for s, e in rngs):
            seen.add(key)
            candidates.append(rngs)

    _add(_split_even_with_remainder(start, length, num_stages, reverse_remainder=False))
    _add(_split_even_with_remainder(start, length, num_stages, reverse_remainder=True))

    # For Coda with tail extra (lm_head + MTP), push heavier counts away from last rank.
    # For Prelude with light dense prefix on rank 0, try pushing 1 extra dense layer to rank 0.
    base, rem = divmod(length, num_stages)
    if is_prelude and rem > 0 and num_stages >= 2:
        # e.g. 26 across 4 stages -> 8,6,6,6 to keep MoE layers <= 6 on ranks 1..3
        # when dense prefix lives on rank 0.
        for extra_head in range(1, min(4, length - num_stages + 1)):
            rem_len = length - (base + extra_head)
            if rem_len >= num_stages - 1:
                tail_splits = _split_even_with_remainder(
                    start + base + extra_head,
                    rem_len,
                    num_stages - 1,
                    reverse_remainder=True,
                )
                _add([(start, start + base + extra_head), *tail_splits])

    # Search exact full-indexer aligned cuts for small stage counts (e.g. Loop 28 / 7 = 4x7).
    full_cuts = [
        pos
        for pos in range(start + 1, start + length)
        if pos < len(indexer_types) and indexer_types[pos] == "full"
    ]
    if len(full_cuts) >= num_stages - 1:
        # DP to pick (num_stages - 1) full cuts minimizing (max_chunk_len, spread).
        cuts_all = [start, *full_cuts, start + length]
        n_cuts = len(cuts_all)
        dp: dict[
            tuple[int, int], tuple[tuple[int, int], tuple[tuple[int, int], ...]]
        ] = {}
        for j in range(1, n_cuts):
            chunk = cuts_all[j] - start
            dp[(1, j)] = ((chunk, chunk), ((start, cuts_all[j]),))
        for k in range(2, num_stages + 1):
            lo_j = k
            hi_j = n_cuts if k == num_stages else n_cuts - (num_stages - k)
            for j in range(lo_j, hi_j):
                best = None
                for prev in range(k - 1, j):
                    prev_entry = dp.get((k - 1, prev))
                    if prev_entry is None:
                        continue
                    prev_score, prev_path = prev_entry
                    seg = (cuts_all[prev], cuts_all[j])
                    seg_len = seg[1] - seg[0]
                    # Bias final Coda stage slightly smaller if MTP/lm_head sits on last rank.
                    eff_max = max(
                        prev_score[0],
                        seg_len + (1 if (is_coda and k == num_stages) else 0),
                    )
                    cand_score = (
                        eff_max,
                        seg_len if (is_coda and k == num_stages) else prev_score[1],
                    )
                    if best is None or cand_score < best[0]:
                        best = (cand_score, (*prev_path, seg))
                if best is not None:
                    dp[(k, j)] = best
        final_entry = dp.get((num_stages, n_cuts - 1))
        if final_entry is not None:
            _add(list(final_entry[1]))

    return candidates


def _validate_region_alignment(
    layout: GlmLoopLayout, ranges: Sequence[tuple[int, int]]
) -> None:
    loop_start = layout.prelude_layers
    loop_end = layout.first_loop_end
    touching = [
        rank for rank, (s, e) in enumerate(ranges) if s < loop_end and e > loop_start
    ]
    if len(touching) <= 1:
        return
    first_r, last_r = touching[0], touching[-1]
    if ranges[first_r][0] != loop_start or ranges[last_r][1] != loop_end:
        bad_parts: list[str] = []
        if ranges[first_r][0] != loop_start:
            bad_parts.append(
                f"Rank {first_r} [{ranges[first_r][0]}, {ranges[first_r][1]}) "
                f"crosses Prelude/Loop boundary {loop_start}"
            )
        if ranges[last_r][1] != loop_end:
            bad_parts.append(
                f"Rank {last_r} [{ranges[last_r][0]}, {ranges[last_r][1]}) "
                f"crosses Loop/Coda boundary {loop_end}"
            )
        raise ValueError(
            "When GLM-Loop spans multiple PP stages, loop region boundaries "
            f"[{loop_start}, {loop_end}) must align with stage boundaries: "
            f"{'; '.join(bad_parts)}. Adjust VLLM_PP_LAYER_PARTITION so the "
            f"Prelude stage counts sum to {layout.prelude_layers} and the Loop "
            f"stage counts sum to {layout.loop_layers}."
        )


def _evaluate_partition(
    layout: GlmLoopLayout,
    indexer_types: Sequence[str],
    ranges: Sequence[tuple[int, int]],
    memory_model: GlmLoopModelMemoryModel,
    *,
    loop_kv_cache_swa: bool = False,
) -> tuple[list[StageWeightEstimate], int, int]:
    pp_size = len(ranges)
    loop_start = layout.prelude_layers
    loop_end = layout.first_loop_end
    touching = [r for r, (s, e) in enumerate(ranges) if s < loop_end and e > loop_start]
    first_loop_rank = touching[0]
    last_loop_rank = touching[-1]

    estimates: list[StageWeightEstimate] = []
    loop_topk_crossings = 0
    total_topk_crossings = 0

    for rank, (start_p, end_p) in enumerate(ranges):
        in_loop = start_p < loop_end and end_p > loop_start
        if in_loop and start_p >= loop_start and end_p <= loop_end:
            region_label = "Loop"
        elif end_p <= loop_start:
            region_label = "Prelude"
        elif start_p >= loop_end:
            region_label = "Coda"
        else:
            region_label = "Mixed"

        n_dense, n_moe, weight_bytes, extras_list = memory_model.estimate_stage(
            start_p, end_p, rank, pp_size
        )
        extras = list(extras_list)
        if in_loop and rank == first_loop_rank:
            extras.append("loop_gates")

        eff_compute = 0.0
        eff_kv = 0.0
        for p in range(start_p, end_p):
            if loop_start <= p < loop_end:
                eff_compute += float(layout.cycles)
                eff_kv += (
                    1.0 + 0.1 * (layout.cycles - 1)
                    if loop_kv_cache_swa
                    else float(layout.cycles)
                )
            else:
                eff_compute += 1.0
                eff_kv += 1.0

        recvs_topk = (
            rank > 0
            and start_p < len(indexer_types)
            and indexer_types[start_p] != "full"
        )
        sends_topk = (
            rank + 1 < pp_size
            and end_p < len(indexer_types)
            and indexer_types[end_p] != "full"
        )
        if sends_topk:
            total_topk_crossings += 1
            if first_loop_rank <= rank < last_loop_rank:
                loop_topk_crossings += 1

        estimates.append(
            StageWeightEstimate(
                pp_rank=rank,
                region_label=region_label,
                start_physical=start_p,
                end_physical=end_p,
                virtual_spans=expand_physical_range_to_virtual_spans(
                    layout, start_p, end_p
                ),
                dense_layers=n_dense,
                moe_layers=n_moe,
                effective_compute_layers=eff_compute,
                effective_kv_layers=eff_kv,
                est_weight_bytes=weight_bytes,
                extras=tuple(extras),
                recvs_topk=recvs_topk,
                sends_topk=sends_topk,
            )
        )
    return estimates, loop_topk_crossings, total_topk_crossings


def _find_best_auto_partition(
    layout: GlmLoopLayout,
    indexer_types: Sequence[str],
    pp_size: int,
    memory_model: GlmLoopModelMemoryModel,
    *,
    budget_bytes: int | None,
    total_vram_bytes: int | None,
    loop_kv_cache_swa: bool = False,
) -> tuple[tuple[int, int], ...]:
    if pp_size == 1:
        return ((0, layout.physical_layers),)
    if pp_size == 2:
        cand_2: list[tuple[tuple[int, int], ...]] = []
        if layout.prelude_layers > 0 and layout.coda_layers > 0:
            cand_2.append(
                (
                    (0, layout.prelude_layers),
                    (layout.prelude_layers, layout.physical_layers),
                )
            )
            cand_2.append(
                (
                    (0, layout.first_loop_end),
                    (layout.first_loop_end, layout.physical_layers),
                )
            )
        elif layout.prelude_layers > 0:
            cand_2.append(
                (
                    (0, layout.prelude_layers),
                    (layout.prelude_layers, layout.physical_layers),
                )
            )
        elif layout.coda_layers > 0:
            cand_2.append(
                (
                    (0, layout.first_loop_end),
                    (layout.first_loop_end, layout.physical_layers),
                )
            )
        else:
            cand_2.append(
                tuple(_split_even_with_remainder(0, layout.physical_layers, 2))
            )
        best_r = cand_2[0]
        best_score = None
        for rngs in cand_2:
            ests, loop_cross, tot_cross = _evaluate_partition(
                layout,
                indexer_types,
                rngs,
                memory_model,
                loop_kv_cache_swa=loop_kv_cache_swa,
            )
            max_w = max(e.est_weight_bytes for e in ests)
            max_kv = max(e.effective_kv_layers for e in ests)
            over = 1 if (budget_bytes is not None and max_w > budget_bytes) else 0
            score = (over, max_w if over else 0, max_kv, loop_cross, tot_cross, max_w)
            if best_score is None or score < best_score:
                best_score = score
                best_r = rngs
        return best_r

    region_specs = [
        ("prelude", 0, layout.prelude_layers),
        ("loop", layout.prelude_layers, layout.loop_layers),
        ("coda", layout.first_loop_end, layout.coda_layers),
    ]
    non_empty = [spec for spec in region_specs if spec[2] > 0]
    if pp_size < len(non_empty):
        raise ValueError(
            f"pp_size={pp_size} is smaller than active loop regions ({len(non_empty)})."
        )

    # Reserve comfortable activation + KV headroom when auto-selecting across GPU tiers
    # (e.g. >= 80 GiB picks Prelude=4, Loop=7, Coda=5; 64-72 GiB picks Prelude=5, Loop=6, Coda=5).
    soft_ceiling_bytes: int | None = None
    if budget_bytes is not None and total_vram_bytes is not None:
        reserve = max(
            min(8 * _GIB, int(0.30 * total_vram_bytes)), int(0.15 * total_vram_bytes)
        )
        soft_ceiling_bytes = max(0, budget_bytes - reserve)

    # Enumerate valid (n_prelude, n_loop, n_coda) stage counts.
    p_len = layout.prelude_layers
    l_len = layout.loop_layers
    c_len = layout.coda_layers
    stage_allocs: list[tuple[int, int, int]] = []
    p_choices = [0] if p_len == 0 else list(range(1, min(p_len, pp_size) + 1))
    l_choices = list(range(1, min(l_len, pp_size) + 1))
    for np_s in p_choices:
        for nl_s in l_choices:
            nc_s = pp_size - np_s - nl_s
            if c_len == 0:
                if nc_s == 0:
                    stage_allocs.append((np_s, nl_s, 0))
            elif 1 <= nc_s <= c_len:
                stage_allocs.append((np_s, nl_s, nc_s))

    all_evaluated: list[tuple[tuple[int, int], ...]] = []
    for np_s, nl_s, nc_s in stage_allocs:
        p_cands = (
            _region_candidate_splits(0, p_len, np_s, indexer_types, is_prelude=True)
            if np_s > 0
            else [[]]
        )
        l_cands = _region_candidate_splits(
            p_len, l_len, nl_s, indexer_types, is_loop=True
        )
        c_cands = (
            _region_candidate_splits(
                layout.first_loop_end, c_len, nc_s, indexer_types, is_coda=True
            )
            if nc_s > 0
            else [[]]
        )
        for pc in p_cands:
            for lc in l_cands:
                for cc in c_cands:
                    rngs = tuple([*pc, *lc, *cc])
                    if len(rngs) == pp_size:
                        all_evaluated.append(rngs)

    best_ranges: tuple[tuple[int, int], ...] | None = None
    best_rank_key: tuple[Any, ...] | None = None

    for rngs in all_evaluated:
        ests, loop_cross, tot_cross = _evaluate_partition(
            layout,
            indexer_types,
            rngs,
            memory_model,
            loop_kv_cache_swa=loop_kv_cache_swa,
        )
        max_w = max(e.est_weight_bytes for e in ests)
        max_kv = max(e.effective_kv_layers for e in ests)
        max_comp = max(e.effective_compute_layers for e in ests)

        exceeds_hard = 1 if (budget_bytes is not None and max_w > budget_bytes) else 0
        exceeds_soft = (
            1 if (soft_ceiling_bytes is not None and max_w > soft_ceiling_bytes) else 0
        )
        rank_key = (
            exceeds_hard,
            exceeds_soft,
            max_w if (exceeds_hard or exceeds_soft) else 0,
            loop_cross,
            max_kv,
            max_comp,
            tot_cross,
            max_w,
        )
        if best_rank_key is None or rank_key < best_rank_key:
            best_rank_key = rank_key
            best_ranges = rngs

    assert best_ranges is not None
    return best_ranges


def _parse_explicit_partition(
    layout: GlmLoopLayout,
    pp_size: int,
    partition_str: str,
    *,
    num_mtp_layers: int = 0,
) -> tuple[tuple[int, int], ...]:
    try:
        counts = [int(x.strip()) for x in partition_str.split(",") if x.strip()]
    except ValueError as err:
        raise ValueError(
            f"Invalid VLLM_PP_LAYER_PARTITION={partition_str!r}: "
            "expected comma-separated positive integers."
        ) from err
    if len(counts) != pp_size:
        raise ValueError(
            f"VLLM_PP_LAYER_PARTITION={partition_str!r} has {len(counts)} entries, "
            f"expected pipeline_parallel_size={pp_size}."
        )
    total = sum(counts)
    if any(c <= 0 for c in counts) or total != layout.physical_layers:
        extra_hint = ""
        if total == layout.effective_layers:
            extra_hint = (
                f" Note: specify physical_layers={layout.physical_layers}, NOT "
                f"expanded effective_layers={layout.effective_layers}."
            )
        elif num_mtp_layers > 0 and total == layout.physical_layers + num_mtp_layers:
            extra_hint = (
                f" Note: specify physical_layers={layout.physical_layers} ONLY "
                "(do NOT include the MTP draft layer)."
            )
        raise ValueError(
            f"VLLM_PP_LAYER_PARTITION={partition_str!r} must contain positive "
            f"physical layer counts summing to physical_layers={layout.physical_layers}, "
            f"got sum={total}.{extra_hint}"
        )
    ranges: list[tuple[int, int]] = []
    cur = 0
    for c in counts:
        ranges.append((cur, cur + c))
        cur += c
    _validate_region_alignment(layout, ranges)
    return tuple(ranges)


def _format_plan_table(
    estimates: Sequence[StageWeightEstimate],
    *,
    source: str,
    pp_size: int,
    total_vram_bytes: int | None,
    budget_bytes: int | None,
    has_mtp: bool,
    language_model_only: bool,
) -> str:
    split_str = ",".join(str(e.end_physical - e.start_physical) for e in estimates)
    n_p = sum(1 for e in estimates if e.region_label == "Prelude")
    n_l = sum(1 for e in estimates if e.region_label == "Loop")
    n_c = sum(1 for e in estimates if e.region_label == "Coda")
    vram_s = f"{total_vram_bytes / _GIB:.2f}GiB" if total_vram_bytes else "unknown"
    budget_s = f"{budget_bytes / _GIB:.2f}GiB" if budget_bytes else "unbounded"
    lines = [
        f"[GlmLoopPPPlan] source={source}, pp_size={pp_size}, vram={vram_s}, "
        f"budget={budget_s}, mtp={has_mtp}, language_model_only={language_model_only}",
        f"[GlmLoopPPPlan] partition={split_str} (stages: prelude={n_p}, loop={n_l}, coda={n_c})",
        "Rank | Region  | Phys [s,e) | Virt Slots         | Extra           | Est Weight | Headroom  | TopK In/Out",
    ]
    for e in estimates:
        slots_s = ",".join(f"[{lo}..{hi})" for lo, hi in e.virtual_spans)
        extras_s = ",".join(e.extras) if e.extras else "-"
        headroom_s = (
            f"{(budget_bytes - e.est_weight_bytes) / _GIB:7.2f} GiB"
            if budget_bytes is not None
            else "      N/A"
        )
        topk_s = f"{'Y' if e.recvs_topk else '-'} / {'Y' if e.sends_topk else '-'}"
        lines.append(
            f"{e.pp_rank:4d} | {e.region_label:7s} | [{e.start_physical:2d},{e.end_physical:3d}) | "
            f"{slots_s:18s} | {extras_s:15s} | {e.est_weight_gib:7.2f} GiB | "
            f"{headroom_s:9s} | {topk_s}"
        )
    return "\n".join(lines)


def _validate_partition_diagnostics(
    layout: GlmLoopLayout,
    indexer_types: Sequence[str],
    ranges: Sequence[tuple[int, int]],
    estimates: Sequence[StageWeightEstimate],
    loop_topk_crossings: int,
    memory_model: GlmLoopModelMemoryModel,
    *,
    source: str,
    pp_rank: int,
    total_vram_bytes: int | None,
    budget_bytes: int | None,
    loop_kv_cache_swa: bool,
    enforce_memory_check: bool = True,
) -> None:
    if pp_rank == 0:
        log_key = (
            source,
            len(ranges),
            tuple(ranges),
            total_vram_bytes,
            budget_bytes,
            memory_model.has_mtp,
            not memory_model.has_visual,
        )
        if log_key not in _LOGGED_PLAN_KEYS:
            _LOGGED_PLAN_KEYS.add(log_key)
            logger.info(
                "\n%s",
                _format_plan_table(
                    estimates,
                    source=source,
                    pp_size=len(ranges),
                    total_vram_bytes=total_vram_bytes,
                    budget_bytes=budget_bytes,
                    has_mtp=memory_model.has_mtp,
                    language_model_only=not memory_model.has_visual,
                ),
            )

    # Hard OOM preflight check: fail fast before loading hundreds of GiB of weights.
    skip_mem = os.getenv("VLLM_ILU_PP_SKIP_MEMORY_CHECK", "").strip() == "1"
    if enforce_memory_check and not skip_mem and budget_bytes is not None:
        over = [e for e in estimates if e.est_weight_bytes > budget_bytes]
        if over:
            detail = "; ".join(
                f"Rank {e.pp_rank} [{e.start_physical}, {e.end_physical}) "
                f"({e.moe_layers} MoE + {e.dense_layers} Dense"
                f"{' + ' + ','.join(e.extras) if e.extras else ''}): "
                f"est_weight={e.est_weight_gib:.2f} GiB > budget={budget_bytes / _GIB:.2f} GiB"
                for e in over
            )
            suggestion = ""
            if source != "auto":
                auto_ranges = _find_best_auto_partition(
                    layout,
                    indexer_types,
                    len(ranges),
                    memory_model,
                    budget_bytes=budget_bytes,
                    total_vram_bytes=total_vram_bytes,
                    loop_kv_cache_swa=loop_kv_cache_swa,
                )
                auto_ests, _, _ = _evaluate_partition(
                    layout,
                    indexer_types,
                    auto_ranges,
                    memory_model,
                    loop_kv_cache_swa=loop_kv_cache_swa,
                )
                if all(ae.est_weight_bytes <= budget_bytes for ae in auto_ests):
                    auto_str = ",".join(str(e - s) for s, e in auto_ranges)
                    suggestion = (
                        f" Recommended auto partition for this GPU memory: "
                        f"VLLM_PP_LAYER_PARTITION={auto_str}."
                    )
            if not suggestion:
                suggestion = (
                    " This checkpoint does not fit in the per-GPU memory budget at "
                    f"pp_size={len(ranges)}; increase pipeline_parallel_size/tensor_parallel_size "
                    "or raise --gpu-memory-utilization."
                )
            raise ValueError(
                f"GLM-Loop PP preflight memory check failed: {detail}.{suggestion} "
                "(Set VLLM_ILU_PP_SKIP_MEMORY_CHECK=1 to bypass for debugging.)"
            )

    # Suboptimal performance warning: multi-stage Loop cutting inside shared-indexer groups.
    if pp_rank == 0 and loop_topk_crossings > 0:
        logger.warning(
            "[GlmLoopPPPlan] Multi-stage Loop crosses %d Shared Indexer group boundary(ies), "
            "requiring cross-stage topk_indices transfers during Cycle 0. "
            "On >=80 GiB GPUs, an index-aligned Loop of 7 stages (e.g. 4,4,4,4,4,4,4) "
            "eliminates cross-stage topk_indices communication.",
            loop_topk_crossings,
        )


def compute_glm_loop_pp_partition(
    layout: GlmLoopLayout,
    pp_size: int,
    partition_str: str | None = None,
    *,
    indexer_types: Sequence[str] | None = None,
    memory_model: GlmLoopModelMemoryModel | None = None,
    vllm_config: Any = None,
    vram_bytes: int | None = None,
    gpu_memory_utilization: float | None = None,
    pp_rank: int = 0,
    num_mtp_layers: int = 0,
    loop_kv_cache_swa: bool = False,
    emit_diagnostics: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Compute ``(start_physical, end_physical)`` per PP rank with validation."""
    if pp_size < 1:
        raise ValueError(f"Invalid pipeline_parallel_size={pp_size}")
    if pp_size == 1:
        return ((0, layout.physical_layers),)
    if pp_size > layout.physical_layers:
        raise ValueError(
            f"pipeline_parallel_size={pp_size} exceeds physical_layers={layout.physical_layers}."
        )

    eff_idx_types = (
        list(indexer_types)
        if indexer_types is not None
        else ["full"] * layout.physical_layers
    )
    if memory_model is None:
        text_cfg = getattr(
            getattr(vllm_config, "model_config", None), "hf_text_config", None
        )
        vis_cfg = getattr(
            getattr(getattr(vllm_config, "model_config", None), "hf_config", None),
            "vision_config",
            None,
        )
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        mm_cfg = getattr(
            getattr(vllm_config, "model_config", None), "multimodal_config", None
        )
        lm_only = (
            bool(
                mm_cfg is not None
                and hasattr(mm_cfg, "is_language_model_only")
                and mm_cfg.is_language_model_only()
            )
            if mm_cfg is not None
            else True
        )
        quant_cfg = (
            getattr(vllm_config, "quant_config", None)
            or getattr(getattr(vllm_config, "model_config", None), "quantization", None)
            or getattr(
                getattr(getattr(vllm_config, "model_config", None), "hf_config", None),
                "quantization_config",
                None,
            )
        )
        parallel_cfg = getattr(vllm_config, "parallel_config", None)
        tp_size = int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1)
        dp_size = int(getattr(parallel_cfg, "data_parallel_size", 1) or 1)
        enable_ep = bool(getattr(parallel_cfg, "enable_expert_parallel", False))
        if text_cfg is not None:
            memory_model = GlmLoopModelMemoryModel.from_configs(
                text_cfg,
                vision_config=vis_cfg,
                quant_config=quant_cfg,
                has_mtp=(
                    spec_cfg is not None and getattr(spec_cfg, "method", None) == "mtp"
                ),
                language_model_only=lm_only,
                tp_size=tp_size,
                dp_size=dp_size,
                enable_expert_parallel=enable_ep,
            )
        else:
            from .config import GlmLoopTextConfig

            first_dense = min(3, layout.prelude_layers)
            # Also pass minimal matching mlp/indexer lists when constructing synthetic fallback config
            memory_model = GlmLoopModelMemoryModel.from_configs(
                GlmLoopTextConfig(
                    num_hidden_layers=layout.physical_layers,
                    loop_prelude_layers=layout.prelude_layers,
                    loop_layers=layout.loop_layers,
                    loop_coda_layers=layout.coda_layers,
                    loop_cycles=layout.cycles,
                    first_k_dense_replace=first_dense,
                    mlp_layer_types=["dense"] * first_dense
                    + ["sparse"] * (layout.physical_layers - first_dense),
                    indexer_types=list(eff_idx_types),
                ),
                quant_config=quant_cfg,
                has_mtp=num_mtp_layers > 0,
                language_model_only=True,
                tp_size=tp_size,
                dp_size=dp_size,
                enable_expert_parallel=enable_ep,
            )

    total_vram, budget_bytes = resolve_device_vram_budget(
        vllm_config,
        vram_bytes=vram_bytes,
        gpu_memory_utilization=gpu_memory_utilization,
    )

    pinned_partition: str | None = None
    if not partition_str and vllm_config is not None:
        add_cfg = getattr(vllm_config, "additional_config", None)
        if isinstance(add_cfg, dict):
            raw_pinned = add_cfg.get("glm_loop_pp_partition")
            if isinstance(raw_pinned, str) and raw_pinned.strip():
                pinned_partition = raw_pinned.strip()

    if partition_str:
        ranges = _parse_explicit_partition(
            layout, pp_size, partition_str, num_mtp_layers=num_mtp_layers
        )
        source = "VLLM_PP_LAYER_PARTITION"
    elif pinned_partition:
        ranges = _parse_explicit_partition(
            layout, pp_size, pinned_partition, num_mtp_layers=num_mtp_layers
        )
        source = "pinned_auto"
    else:
        ranges = _find_best_auto_partition(
            layout,
            eff_idx_types,
            pp_size,
            memory_model,
            budget_bytes=budget_bytes,
            total_vram_bytes=total_vram,
            loop_kv_cache_swa=loop_kv_cache_swa,
        )
        source = "auto"

    if emit_diagnostics:
        estimates, loop_cross, _ = _evaluate_partition(
            layout,
            eff_idx_types,
            ranges,
            memory_model,
            loop_kv_cache_swa=loop_kv_cache_swa,
        )
        _validate_partition_diagnostics(
            layout,
            eff_idx_types,
            ranges,
            estimates,
            loop_cross,
            memory_model,
            source=source,
            pp_rank=pp_rank,
            total_vram_bytes=total_vram,
            budget_bytes=budget_bytes,
            loop_kv_cache_swa=loop_kv_cache_swa,
        )

    return ranges


def format_glm_loop_pp_split(
    layout: GlmLoopLayout,
    pp_size: int,
    partition_str: str | None = None,
    *,
    indexer_types: Sequence[str] | None = None,
    vllm_config: Any = None,
    vram_bytes: int | None = None,
    gpu_memory_utilization: float | None = None,
) -> str:
    ranges = compute_glm_loop_pp_partition(
        layout,
        pp_size,
        partition_str,
        indexer_types=indexer_types,
        vllm_config=vllm_config,
        vram_bytes=vram_bytes,
        gpu_memory_utilization=gpu_memory_utilization,
        emit_diagnostics=False,
    )
    return ",".join(str(e - s) for s, e in ranges)


@dataclass(frozen=True)
class GlmLoopPPPlan:
    pp_rank: int
    pp_size: int
    layout: GlmLoopLayout
    stage_ranges: tuple[tuple[int, int], ...]
    stage_virtual_ranges: tuple[tuple[tuple[int, int], ...], ...]
    start_physical: int
    end_physical: int
    first_loop_rank: int
    last_loop_rank: int
    outer_in_hop: HopSpec | None
    outer_out_hop: HopSpec | None
    cycle_out_hops: tuple[HopSpec | None, ...]
    cycle_in_hops: tuple[HopSpec | None, ...]
    entry_anchor: int | None
    exit_anchor: int | None
    cycle0_slots: tuple[int, ...]
    owned_slots: tuple[int, ...]
    retained_anchors: tuple[int, ...]

    @property
    def is_first_rank(self) -> bool:
        return self.pp_rank == 0

    @property
    def is_last_rank(self) -> bool:
        return self.pp_rank == self.pp_size - 1

    @property
    def has_multi_stage_loop(self) -> bool:
        """Global topology flag identical across all PP ranks."""
        return self.first_loop_rank < self.last_loop_rank and self.layout.cycles > 1

    @property
    def in_multi_stage_loop(self) -> bool:
        return (
            self.has_multi_stage_loop
            and self.first_loop_rank <= self.pp_rank <= self.last_loop_rank
        )

    @property
    def is_first_loop_rank(self) -> bool:
        return self.pp_rank == self.first_loop_rank

    @property
    def is_last_loop_rank(self) -> bool:
        return self.pp_rank == self.last_loop_rank

    @property
    def owns_loop_gates(self) -> bool:
        return self.pp_rank == self.first_loop_rank

    @property
    def recvs_topk(self) -> bool:
        return self.outer_in_hop is not None and self.outer_in_hop.carries_topk

    @property
    def sends_topk(self) -> bool:
        return (
            self.outer_out_hop is not None and self.outer_out_hop.carries_topk
        ) or any(hop is not None and hop.carries_topk for hop in self.cycle_out_hops)

    @property
    def prelude_slots(self) -> tuple[int, ...]:
        end_p = min(self.end_physical, self.layout.prelude_layers)
        if self.start_physical >= end_p:
            return ()
        return tuple(range(self.start_physical, end_p))

    def loop_cycle_slots(self, cycle: int) -> tuple[int, ...]:
        assert 0 <= cycle < self.layout.cycles
        start_p = max(self.start_physical, self.layout.prelude_layers)
        end_p = min(self.end_physical, self.layout.first_loop_end)
        if start_p >= end_p:
            return ()
        return tuple(p + cycle * self.layout.loop_layers for p in range(start_p, end_p))

    def later_cycle_slots(self, cycle: int) -> tuple[int, ...]:
        assert 1 <= cycle < self.layout.cycles
        return self.loop_cycle_slots(cycle)

    @property
    def coda_slots(self) -> tuple[int, ...]:
        start_p = max(self.start_physical, self.layout.first_loop_end)
        if start_p >= self.end_physical:
            return ()
        return tuple(
            self.layout.physical_to_slots(p)[0]
            for p in range(start_p, self.end_physical)
        )


def build_glm_loop_pp_plan(
    layout: GlmLoopLayout,
    indexer_types: Sequence[str],
    pp_rank: int,
    pp_size: int,
    partition_str: str | None = None,
    *,
    vllm_config: Any = None,
    vram_bytes: int | None = None,
    gpu_memory_utilization: float | None = None,
    num_mtp_layers: int = 0,
    loop_kv_cache_swa: bool = False,
    emit_diagnostics: bool = True,
) -> GlmLoopPPPlan:
    stage_ranges = compute_glm_loop_pp_partition(
        layout,
        pp_size,
        partition_str,
        indexer_types=indexer_types,
        vllm_config=vllm_config,
        vram_bytes=vram_bytes,
        gpu_memory_utilization=gpu_memory_utilization,
        pp_rank=pp_rank,
        num_mtp_layers=num_mtp_layers,
        loop_kv_cache_swa=loop_kv_cache_swa,
        emit_diagnostics=emit_diagnostics,
    )
    stage_virtual_ranges = tuple(
        expand_physical_range_to_virtual_spans(layout, s, e) for s, e in stage_ranges
    )
    start_p, end_p = stage_ranges[pp_rank]

    loop_start = layout.prelude_layers
    loop_end = layout.first_loop_end
    touching = [
        r for r, (s, e) in enumerate(stage_ranges) if s < loop_end and e > loop_start
    ]
    first_loop_rank = touching[0]
    last_loop_rank = touching[-1]
    multi_stage_loop = first_loop_rank < last_loop_rank and layout.cycles > 1

    anchors = layout.index_anchors(list(indexer_types))

    def _hop(
        src: int,
        dst: int,
        *,
        cycle: int,
        is_loop_exit: bool = False,
        is_loopback: bool = False,
    ) -> HopSpec:
        dst_start_p, _ = stage_ranges[dst]
        # TopK indices only need to be relayed on Cycle 0 (and non-loop regions)
        # when the receiver's first layer uses a shared indexer. Later cycles
        # (including loopback hops into Cycle c+1) read Cycle 0's retained topk
        # buffers locally on the same PP stage.
        needs_topk = (
            (not is_loopback) and (cycle == 0) and indexer_types[dst_start_p] != "full"
        )
        anchor_slot = (
            anchors[layout.physical_to_slots(dst_start_p)[0]] if needs_topk else None
        )
        carries_loop_state = (
            multi_stage_loop
            and not is_loop_exit
            and first_loop_rank <= src < last_loop_rank
            and first_loop_rank < dst <= last_loop_rank
            and cycle == layout.cycles - 1
        )
        # Residual is reset to None right when exiting the loop into Coda.
        carries_residual = not is_loop_exit
        return HopSpec(
            src_rank=src,
            dst_rank=dst,
            carries_residual=carries_residual,
            carries_topk=needs_topk,
            carries_loop_state=carries_loop_state,
            topk_anchor_slot=anchor_slot,
        )

    outer_in_hop: HopSpec | None = None
    if pp_rank > 0:
        prev_is_loop_exit = (
            pp_rank - 1 == last_loop_rank
            and stage_ranges[pp_rank - 1][1] == loop_end
            and layout.coda_layers > 0
        )
        outer_in_hop = _hop(
            pp_rank - 1,
            pp_rank,
            cycle=0,
            is_loop_exit=prev_is_loop_exit,
        )

    outer_out_hop: HopSpec | None = None
    if pp_rank + 1 < pp_size:
        curr_is_loop_exit = (
            pp_rank == last_loop_rank and end_p == loop_end and layout.coda_layers > 0
        )
        # On middle/first loop ranks, the worker outer isend carries Cycle (cycles - 1)
        # forward; on outer Cycle 0 inside the loop, pp_transport sends directly.
        out_cycle = (
            layout.cycles - 1
            if (multi_stage_loop and first_loop_rank <= pp_rank < last_loop_rank)
            else 0
        )
        outer_out_hop = _hop(
            pp_rank,
            pp_rank + 1,
            cycle=out_cycle,
            is_loop_exit=curr_is_loop_exit,
        )

    cycle_out_hops: list[HopSpec | None] = []
    cycle_in_hops: list[HopSpec | None] = []
    if multi_stage_loop and first_loop_rank <= pp_rank <= last_loop_rank:
        for c in range(layout.cycles - 1):
            # Forward hop r -> r + 1 on non-final cycle (or loopback L1 -> L0)
            out_is_loopback = pp_rank == last_loop_rank
            out_dst = first_loop_rank if out_is_loopback else pp_rank + 1
            cycle_out_hops.append(
                _hop(pp_rank, out_dst, cycle=c, is_loopback=out_is_loopback)
            )

            # Next-cycle recv (c + 1): L0 recvs from L1 (cycle c loopback);
            # r > L0 recvs from r - 1 (cycle c + 1).
            in_is_loopback = pp_rank == first_loop_rank
            in_src = last_loop_rank if in_is_loopback else pp_rank - 1
            in_cycle = c if in_is_loopback else c + 1
            cycle_in_hops.append(
                _hop(in_src, pp_rank, cycle=in_cycle, is_loopback=in_is_loopback)
            )

    entry_anchor = outer_in_hop.topk_anchor_slot if outer_in_hop is not None else None
    sends_any_topk = (outer_out_hop is not None and outer_out_hop.carries_topk) or any(
        hop is not None and hop.carries_topk for hop in cycle_out_hops
    )
    exit_anchor = (
        anchors[layout.physical_to_slots(end_p - 1)[0]] if sends_any_topk else None
    )

    cycle0_slots = tuple(layout.physical_to_slots(p)[0] for p in range(start_p, end_p))
    owned_set: set[int] = set()
    for p in range(start_p, end_p):
        owned_set.update(layout.physical_to_slots(p))
    owned_slots = tuple(sorted(owned_set))

    retained_set = {
        anchors[s]
        for s in owned_slots
        if layout.first_loop_end <= s < layout.first_coda_slot
    }

    return GlmLoopPPPlan(
        pp_rank=pp_rank,
        pp_size=pp_size,
        layout=layout,
        stage_ranges=stage_ranges,
        stage_virtual_ranges=stage_virtual_ranges,
        start_physical=start_p,
        end_physical=end_p,
        first_loop_rank=first_loop_rank,
        last_loop_rank=last_loop_rank,
        outer_in_hop=outer_in_hop,
        outer_out_hop=outer_out_hop,
        cycle_out_hops=tuple(cycle_out_hops),
        cycle_in_hops=tuple(cycle_in_hops),
        entry_anchor=entry_anchor,
        exit_anchor=exit_anchor,
        cycle0_slots=cycle0_slots,
        owned_slots=owned_slots,
        retained_anchors=tuple(sorted(retained_set)),
    )
