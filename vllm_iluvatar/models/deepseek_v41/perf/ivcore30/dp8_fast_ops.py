# SPDX-License-Identifier: Apache-2.0
"""Accepted DP8 prefill fusion controls, reusable scratch, and dsv41_kernels shims."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv


class _LazyPrefillOps:
    """Load ``dsv41_kernels.prefill_dp8_ops`` on the first operator call.

    Default model modules import this file, and the kernel package is only
    required when a prefill operator is actually invoked.
    """

    def __init__(self) -> None:
        self._module = None

    def __getattr__(self, name: str) -> Any:
        if self._module is None:
            from dsv41_kernels import prefill_dp8_ops

            self._module = prefill_dp8_ops
        return getattr(self._module, name)


_dp8_ops = _LazyPrefillOps()


def _env_flag(name: str, default: bool) -> bool:
    raw = dp8_getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = dp8_getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw.strip())


FAST_OPS_ENABLED = _env_flag("DP8_FAST_OPS", False)
FAST_MHC = FAST_OPS_ENABLED and _env_flag("DP8_FAST_MHC", True)
FAST_MHC_DEFER = FAST_MHC and _env_flag("DP8_FAST_MHC_DEFER", True)
FAST_MHC_SKIP_BF16 = FAST_MHC and _env_flag("DP8_FAST_MHC_SKIP_BF16", True)
FAST_MHC_STRIPS = FAST_MHC and _env_flag("DP8_FAST_MHC_STRIPS", True)
FAST_TOPK512 = FAST_OPS_ENABLED and _env_flag("DP8_FAST_TOPK512", True)
FAST_QKV = FAST_OPS_ENABLED and _env_flag("DP8_FAST_QKV", True)
FAST_INV_ROPE = FAST_OPS_ENABLED and _env_flag("DP8_FAST_INV_ROPE", True)
FAST_MOE_LAYOUT = FAST_OPS_ENABLED and _env_flag("DP8_FAST_MOE_LAYOUT", True)
FAST_MOE_EXPAND = FAST_OPS_ENABLED and _env_flag("DP8_FAST_MOE_EXPAND", True)
FAST_MOE_ZEROSYNC = FAST_OPS_ENABLED and _env_flag("DP8_FAST_MOE_ZEROSYNC", True)
FAST_MOE_SWIGLU = FAST_OPS_ENABLED and _env_flag("DP8_FAST_MOE_SWIGLU", True)
MOE_ROWS_CAP = _env_int("DP8_MOE_ROWS_CAP", 98304)
FAST_FMHADSA = FAST_OPS_ENABLED
FAST_FMHADSA_FUSED_INV_ROPE = FAST_FMHADSA and _env_flag(
    "DP8_FAST_FMHADSA_FUSED_INV_ROPE", True
)

FAST_ENGRAM_LOOKUP = FAST_OPS_ENABLED and _env_flag("DP8_FAST_ENGRAM_LOOKUP", True)
FAST_ENGRAM_MAX_BLOCKS = _env_int("DP8_FAST_ENGRAM_MAX_BLOCKS", 16)
FAST_SILU_CLAMP_FP8 = FAST_OPS_ENABLED and _env_flag("DP8_FAST_SILU_CLAMP_FP8", True)
FAST_FP8_QUANT = FAST_OPS_ENABLED and _env_flag("DP8_FAST_FP8_QUANT", True)
FAST_SHARED_PREQUANT = FAST_OPS_ENABLED and _env_flag("DP8_FAST_SHARED_PREQUANT", True)
FAST_INDEXER_MQA = FAST_OPS_ENABLED and _env_flag("DP8_FAST_INDEXER_MQA", True)
FAST_RMS_NORM_QK = FAST_OPS_ENABLED and _env_flag("DP8_FAST_RMS_NORM_QK", True)
FAST_ROUTER_GATE = FAST_OPS_ENABLED and _env_flag("DP8_FAST_ROUTER_GATE", True)


def compact_moe_enabled() -> bool:
    return FAST_MOE_LAYOUT and FAST_MOE_SWIGLU and FAST_MOE_ZEROSYNC and FAST_MOE_EXPAND


@dataclass(slots=True)
class FfnStripOutput:
    """Deferred FFN output: N-split RS strips + optional split shared_out."""

    rs_strips: list[torch.Tensor]
    shared0: torch.Tensor | None
    shared1: torch.Tensor | None
    t_split: int
    t_local: int
    hidden: int
    org_shape: torch.Size
    dtype: torch.dtype
    device: torch.device
    pending_h1_events: tuple = ()
    pending_t0: int = 0
    h0_strips: list[torch.Tensor] | None = None
    h1_strips: list[torch.Tensor] | None = None

    def wait_pending(self) -> None:
        if self.pending_h1_events:
            cur = torch.cuda.current_stream(self.device)
            for ev in self.pending_h1_events:
                cur.wait_event(ev)
            self.pending_h1_events = ()

    def select_rows(
        self, rows: torch.Tensor, row_slice: slice | None = None
    ) -> torch.Tensor:
        self.wait_pending()
        if len(self.org_shape) == 2 and row_slice is not None:
            start, stop, step = row_slice.indices(self.t_local)
            if step == 1:
                if (
                    self.h0_strips is not None
                    and self.h1_strips is not None
                    and self.pending_t0 > 0
                ):
                    t0 = self.pending_t0
                    if start >= t0:
                        s0, s1 = start - t0, stop - t0
                        sh_b = (
                            self.shared1
                            if self.shared1 is not None
                            else (None if self.shared0 is None else self.shared0[t0:])
                        )
                        out = torch.empty(
                            (stop - start, self.hidden),
                            device=self.device,
                            dtype=self.dtype,
                        )
                        off = 0
                        for s in self.h1_strips:
                            w = s.shape[-1]
                            if sh_b is not None:
                                torch.add(
                                    s[s0:s1],
                                    sh_b[s0:s1, off : off + w],
                                    out=out[:, off : off + w],
                                )
                            else:
                                out[:, off : off + w].copy_(s[s0:s1])
                            off += w
                        return out
                    if stop <= t0:
                        sh_a = None if self.shared0 is None else self.shared0[:t0]
                        out = torch.empty(
                            (stop - start, self.hidden),
                            device=self.device,
                            dtype=self.dtype,
                        )
                        off = 0
                        for s in self.h0_strips:
                            w = s.shape[-1]
                            if sh_a is not None:
                                torch.add(
                                    s[start:stop],
                                    sh_a[start:stop, off : off + w],
                                    out=out[:, off : off + w],
                                )
                            else:
                                out[:, off : off + w].copy_(s[start:stop])
                            off += w
                        return out
                elif self.shared1 is None:
                    if len(self.rs_strips) == 1 and self.rs_strips[0].shape == (
                        self.t_local,
                        self.hidden,
                    ):
                        r_sel = self.rs_strips[0][start:stop]
                        if self.shared0 is not None:
                            return torch.add(r_sel, self.shared0[start:stop])
                        return r_sel
                    if len(self.rs_strips) > 1 and all(
                        s.shape[0] == self.t_local for s in self.rs_strips
                    ):
                        out = torch.empty(
                            (stop - start, self.hidden),
                            device=self.device,
                            dtype=self.dtype,
                        )
                        off = 0
                        for s in self.rs_strips:
                            w = s.shape[-1]
                            if self.shared0 is not None:
                                torch.add(
                                    s[start:stop],
                                    self.shared0[start:stop, off : off + w],
                                    out=out[:, off : off + w],
                                )
                            else:
                                out[:, off : off + w].copy_(s[start:stop])
                            off += w
                        return out
        if (
            len(self.rs_strips) == 1
            and self.rs_strips[0].shape == (self.t_local, self.hidden)
            and self.shared1 is None
            and len(self.org_shape) == 2
        ):
            r_sel = self.rs_strips[0].index_select(0, rows)
            if self.shared0 is not None:
                return torch.add(r_sel, self.shared0.index_select(0, rows))
            return r_sel
        mat = self.materialize()
        return mat[row_slice] if row_slice is not None else mat.index_select(0, rows)

    def materialize(self) -> torch.Tensor:
        self.wait_pending()
        if (
            len(self.rs_strips) == 1
            and self.rs_strips[0].shape == (self.t_local, self.hidden)
            and self.shared1 is None
            and not torch.is_grad_enabled()
        ):
            r = self.rs_strips[0]
            if self.shared0 is not None:
                r.add_(self.shared0)
                self.shared0 = None
            return r.view(self.org_shape)
        out = torch.empty(
            (self.t_local, self.hidden), device=self.device, dtype=self.dtype
        )
        if (
            self.h0_strips is not None
            and self.h1_strips is not None
            and self.pending_t0 > 0
        ):
            t0 = self.pending_t0
            sh0_a = None if self.shared0 is None else self.shared0[:t0]
            sh0_b = (
                self.shared1
                if self.shared1 is not None
                else (None if self.shared0 is None else self.shared0[t0:])
            )
            off = 0
            for s in self.h0_strips:
                w = s.shape[-1]
                if sh0_a is not None:
                    torch.add(s, sh0_a[:, off : off + w], out=out[:t0, off : off + w])
                else:
                    out[:t0, off : off + w].copy_(s)
                off += w
            off = 0
            for s in self.h1_strips:
                w = s.shape[-1]
                if sh0_b is not None:
                    torch.add(s, sh0_b[:, off : off + w], out=out[t0:, off : off + w])
                else:
                    out[t0:, off : off + w].copy_(s)
                off += w
            return out.view(self.org_shape)
        off = 0
        for strip_rs in self.rs_strips:
            w = strip_rs.shape[-1]
            if self.shared0 is not None and self.shared1 is not None:
                torch.add(
                    strip_rs[: self.t_split],
                    self.shared0[:, off : off + w],
                    out=out[: self.t_split, off : off + w],
                )
                torch.add(
                    strip_rs[self.t_split :],
                    self.shared1[:, off : off + w],
                    out=out[self.t_split :, off : off + w],
                )
            elif self.shared0 is not None:
                torch.add(
                    strip_rs,
                    self.shared0[:, off : off + w],
                    out=out[:, off : off + w],
                )
            elif self.shared1 is not None:
                torch.add(
                    strip_rs,
                    self.shared1[:, off : off + w],
                    out=out[:, off : off + w],
                )
            else:
                out[:, off : off + w].copy_(strip_rs)
            off += w
        return out.view(self.org_shape)

    def materialize_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """Materialize only the indexed rows without allocating a full (t_local, hidden) buffer."""
        self.wait_pending()
        n = int(rows.shape[0])
        if n == 0:
            return torch.empty((0, self.hidden), device=self.device, dtype=self.dtype)
        out = torch.empty((n, self.hidden), device=self.device, dtype=self.dtype)
        if (
            self.h0_strips is not None
            and self.h1_strips is not None
            and self.pending_t0 > 0
            and len(self.h0_strips) == len(self.h1_strips)
            and all(
                s0.shape[-1] == s1.shape[-1]
                for s0, s1 in zip(self.h0_strips, self.h1_strips)
            )
        ):
            t0 = self.pending_t0
            sh0_a = None if self.shared0 is None else self.shared0[:t0]
            sh0_b = (
                self.shared1
                if self.shared1 is not None
                else (None if self.shared0 is None else self.shared0[t0:])
            )
            r0 = rows.clamp(max=t0 - 1)
            r1 = (rows - t0).clamp(min=0)
            m1 = (rows >= t0).unsqueeze(-1)
            off = 0
            for s0, s1 in zip(self.h0_strips, self.h1_strips):
                w = s0.shape[-1]
                v0 = s0.index_select(0, r0)
                if sh0_a is not None:
                    v0 = v0 + sh0_a[:, off : off + w].index_select(0, r0)
                v1 = s1.index_select(0, r1)
                if sh0_b is not None:
                    v1 = v1 + sh0_b[:, off : off + w].index_select(0, r1)
                out[:, off : off + w].copy_(torch.where(m1, v1, v0))
                off += w
            return out
        if (
            self.h0_strips is not None
            and self.h1_strips is not None
            and self.pending_t0 > 0
        ):
            return self.materialize().index_select(0, rows)
        off = 0
        if self.shared0 is not None and self.shared1 is not None:
            r0 = rows.clamp(max=self.t_split - 1)
            r1 = (rows - self.t_split).clamp(min=0)
            m1 = (rows >= self.t_split).unsqueeze(-1)
            for strip_rs in self.rs_strips:
                w = strip_rs.shape[-1]
                sh = torch.where(
                    m1,
                    self.shared1[:, off : off + w].index_select(0, r1),
                    self.shared0[:, off : off + w].index_select(0, r0),
                )
                torch.add(strip_rs.index_select(0, rows), sh, out=out[:, off : off + w])
                off += w
            return out
        sh_all = self.shared0 if self.shared0 is not None else self.shared1
        for strip_rs in self.rs_strips:
            w = strip_rs.shape[-1]
            v = strip_rs.index_select(0, rows)
            if sh_all is not None:
                torch.add(
                    v,
                    sh_all[:, off : off + w].index_select(0, rows),
                    out=out[:, off : off + w],
                )
            else:
                out[:, off : off + w].copy_(v)
            off += w
        return out


_SCRATCH: dict[tuple[Any, ...], torch.Tensor] = {}


def get_scratch(
    device: torch.device, key: str, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    k = (device, key, dtype)
    need = 1
    for d in shape:
        need *= d
    buf = _SCRATCH.get(k)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), device=device, dtype=dtype)
        _SCRATCH[k] = buf
    return buf[:need].view(shape)


# ---- Native TG300 DP8 prefill kernel shims (backed by dsv41_kernels) ----


def _align_opt(t: torch.Tensor | None, align: int = 4) -> torch.Tensor | None:
    if t is None:
        return None
    if not t.is_contiguous() or (t.data_ptr() % align) != 0:
        return t.contiguous().clone()
    return t


def mhc_post_collapse_norm(
    x: torch.Tensor | None,
    rs_strips: list[torch.Tensor],
    shared0: torch.Tensor | None,
    shared1: torch.Tensor | None,
    t_split: int,
    residual_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix_in: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    residual_out: torch.Tensor,
    sqrsum_out: torch.Tensor,
    layer_input_out: torch.Tensor | None,
    fp8_out: torch.Tensor | None,
    fp8_scales: torch.Tensor | None,
    norm_eps: float,
    backend=None,
) -> None:
    t = int(residual_in.shape[0])
    if t == 0:
        return
    strips_meta: list[tuple[torch.Tensor, int, int]] = []
    off = 0
    for s in rs_strips:
        sc = _align_opt(s, 4)
        assert sc is not None
        w = int(sc.shape[1])
        strips_meta.append((sc, off, w))
        off += w
    eff_split = int(t_split) if shared1 is not None else t
    _dp8_ops.mhc_post_collapse_norm(
        _align_opt(x, 4),
        residual_in.contiguous(),
        post_mix.contiguous(),
        comb_mix.contiguous(),
        pre_mix_in.contiguous() if pre_mix_in is not None else None,
        norm_weight.contiguous() if norm_weight is not None else None,
        residual_out,
        sqrsum_out,
        layer_input_out,
        fp8_out,
        fp8_scales,
        norm_eps=float(norm_eps),
        rs_strips=strips_meta if strips_meta else None,
        shared0=_align_opt(shared0, 4),
        shared1=_align_opt(shared1, 4),
        t_split=eff_split,
    )


def mhc_sinkhorn_only(
    mixes: torch.Tensor,
    sqrsum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix_out: torch.Tensor,
    post_mix_out: torch.Tensor,
    comb_mix_out: torch.Tensor,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult: float,
    sinkhorn_repeat: int,
    backend=None,
) -> None:
    _dp8_ops.mhc_sinkhorn_only(
        mixes.contiguous(),
        sqrsum.contiguous(),
        hc_scale.contiguous(),
        hc_base.contiguous(),
        pre_mix_out,
        post_mix_out,
        comb_mix_out,
        int(hidden_size),
        rms_eps=float(rms_eps),
        hc_pre_eps=float(hc_pre_eps),
        hc_sinkhorn_eps=float(hc_sinkhorn_eps),
        hc_post_mult=float(hc_post_mult),
        sinkhorn_repeat=int(sinkhorn_repeat),
    )


def embed_repeat4_norm_fp8_sqrsum(
    embed: torch.Tensor,
    norm_weight: torch.Tensor,
    residual_out: torch.Tensor,
    sqrsum_out: torch.Tensor,
    layer_input_out: torch.Tensor | None,
    fp8_out: torch.Tensor | None,
    fp8_scales: torch.Tensor | None,
    norm_eps: float,
    backend=None,
) -> None:
    _dp8_ops.embed_repeat4_norm_fp8_sqrsum(
        embed.contiguous(),
        norm_weight.contiguous(),
        residual_out,
        sqrsum_out,
        layer_input_out,
        fp8_out,
        fp8_scales,
        norm_eps=float(norm_eps),
    )


def engram_gate_collapse_norm_fp8(
    x: torch.Tensor,
    kv: torch.Tensor,
    qk_weight: torch.Tensor,
    pre_mix_in: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    out: torch.Tensor,
    sqrsum_out: torch.Tensor,
    layer_input_out: torch.Tensor | None,
    fp8_out: torch.Tensor | None,
    fp8_scales: torch.Tensor | None,
    gate_eps: float,
    clamp_value: float,
    norm_eps: float,
    backend=None,
) -> None:
    _dp8_ops.engram_gate_collapse_norm_fp8(
        x.contiguous(),
        kv.contiguous(),
        qk_weight.contiguous(),
        pre_mix_in.contiguous() if pre_mix_in is not None else None,
        norm_weight.contiguous() if norm_weight is not None else None,
        out,
        sqrsum_out,
        layer_input_out,
        fp8_out,
        fp8_scales,
        gate_eps=float(gate_eps),
        clamp_value=float(clamp_value),
        norm_eps=float(norm_eps),
    )


def moe_ep_group_layout_fast(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    src_to_dst: torch.Tensor,
    dst_to_src: torch.Tensor,
    group_layout: torch.Tensor,
    total_rows_dev: torch.Tensor,
    workspace: torch.Tensor,
    e_glob: int,
    e_loc: int,
    fill_tail: bool,
    max_rows: int,
    backend=None,
) -> None:
    _dp8_ops.moe_ep_group_layout_fast(
        topk_ids.contiguous(),
        expert_map.contiguous(),
        src_to_dst,
        dst_to_src,
        group_layout,
        total_rows_dev,
        workspace,
        e_glob=int(e_glob),
        e_loc=int(e_loc),
        fill_tail=bool(fill_tail),
        max_rows=int(max_rows),
    )


def moe_expand_input_fast(
    inputs: torch.Tensor,
    src_to_dst: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor | None,
    hidden_size: int,
    packed_scale_offset: int,
    backend=None,
) -> None:
    _dp8_ops.moe_expand_input_fast(
        inputs,
        src_to_dst.contiguous(),
        output,
        output_scale,
        topk=int(src_to_dst.shape[1]),
        hidden_size=int(hidden_size),
        capacity=min(int(output.shape[0]), 2**31 - 1),
        row_stride=int(inputs.stride(0) * inputs.element_size()),
        packed_scale_offset=int(packed_scale_offset),
    )


def swiglu_fp8_devrows(
    inp: torch.Tensor,
    dst_to_src: torch.Tensor | None,
    total_rows_dev: torch.Tensor,
    fp8_output: torch.Tensor,
    output_scales: torch.Tensor,
    limit: float,
    backend=None,
) -> None:
    _dp8_ops.swiglu_fp8_devrows(
        inp.contiguous(),
        dst_to_src,
        total_rows_dev,
        fp8_output,
        output_scales,
        cap_rows=int(inp.shape[0]),
        limit=float(limit),
    )


def swiglu_limit_dynamic_scaled_fp8_valid_persistent(
    inp: torch.Tensor,
    dst_to_src: torch.Tensor,
    limit: float | None = 7.0,
    fp8_output: torch.Tensor | None = None,
    output_scales: torch.Tensor | None = None,
    backend=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = int(inp.shape[0])
    half = int(inp.shape[1]) // 2
    if fp8_output is None:
        fp8_output = torch.empty(
            (rows, half), device=inp.device, dtype=torch.float8_e4m3fn
        )
    if output_scales is None:
        output_scales = torch.empty((rows,), device=inp.device, dtype=torch.float32)
    apply_clamp = limit is not None and float(limit) > 0.0
    limit_f = float(limit) if apply_clamp else 0.0
    _dp8_ops.swiglu_limit_dynamic_scaled_fp8_valid_persistent(
        inp.contiguous(),
        dst_to_src.contiguous(),
        fp8_output,
        output_scales,
        limit=limit_f,
        apply_clamp=apply_clamp,
    )
    return fp8_output, output_scales


def silu_clamp_fp8_fast(
    inp: torch.Tensor,
    fp8_out: torch.Tensor,
    scales_out: torch.Tensor,
    limit: float,
    backend=None,
) -> None:
    _dp8_ops.silu_clamp_fp8_fast(
        inp.contiguous(),
        fp8_out,
        scales_out,
        limit=float(limit),
    )


def try_silu_clamp_fp8_fast(
    gate_up: torch.Tensor,
    scales_out: torch.Tensor,
    limit: float,
) -> torch.Tensor | None:
    # Dynamo cannot trace data_ptr(). Compiled forwards keep the stock
    # clamped SwiGLU quantize path; the fast kernel stays eager-only.
    if torch.compiler.is_compiling():
        return None
    if gate_up.shape[1] != 4608 or (gate_up.data_ptr() & 15) != 0:
        return None
    values = torch.empty(
        (gate_up.shape[0], 2304), dtype=torch.float8_e4m3fn, device=gate_up.device
    )
    _dp8_ops.silu_clamp_fp8_fast(gate_up, values, scales_out, limit=float(limit))
    return values


def fp8_per_token_quant_fast(
    inp: torch.Tensor,
    fp8_out: torch.Tensor,
    scales_out: torch.Tensor,
    backend=None,
) -> None:
    _dp8_ops.fp8_per_token_quant_fast(
        inp.contiguous(),
        fp8_out,
        scales_out,
    )


def qkv_insert_qquant_fast(
    q: torch.Tensor,
    q_fp8: torch.Tensor,
    q_scale: torch.Tensor,
    kv: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    kv_scale: float,
    backend=None,
) -> None:
    _dp8_ops.qkv_insert_qquant_fast(
        q.contiguous(),
        q_fp8,
        q_scale,
        kv.contiguous(),
        cache,
        slots.contiguous(),
        positions.contiguous(),
        cos_sin_cache.contiguous(),
        kvscale=float(kv_scale),
    )


def fmhadsa_fast(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    idx_remap_buf: torch.Tensor,
    length: torch.Tensor | None,
    sink: torch.Tensor | None,
    kv_scale_dev: torch.Tensor,
    extra_cache: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    extra_idx_remap_buf: torch.Tensor | None,
    extra_length: torch.Tensor | None,
    out: torch.Tensor,
    backend=None,
) -> None:
    idx_c = indices.contiguous()
    qs_stride = 0 if q_scale.numel() == 1 else 1
    page = int(cache.size(1))
    block_rows = int(cache.stride(0) // 512)
    num_blocks = int(cache.size(0))
    topk = int(idx_c.size(1))

    if extra_cache is not None and extra_indices is not None:
        ei_c = extra_indices.contiguous()
        e_page = int(extra_cache.size(1))
        e_block_rows = int(extra_cache.stride(0) // 512)
        e_num_blocks = int(extra_cache.size(0))
        e_topk = int(ei_c.size(1))
    else:
        ei_c = None
        e_page, e_block_rows, e_num_blocks, e_topk = 1, 1, 0, 0

    _dp8_ops.fmhadsa_fast(
        q,
        q_scale,
        qs_stride,
        cache,
        idx_c,
        idx_remap_buf,
        page,
        block_rows,
        num_blocks,
        length,
        topk,
        sink,
        kv_scale_dev,
        out,
        extra_cache=extra_cache,
        extra_indices_in=ei_c,
        extra_indices_remap_buf=extra_idx_remap_buf,
        extra_page=e_page,
        extra_block_rows=e_block_rows,
        extra_num_blocks=e_num_blocks,
        extra_length=extra_length,
        extra_topk=e_topk,
    )


def fmhadsa_fast_inv_rope_fp8(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    idx_remap_buf: torch.Tensor,
    length: torch.Tensor | None,
    sink: torch.Tensor | None,
    kv_scale_dev: torch.Tensor,
    extra_cache: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    extra_idx_remap_buf: torch.Tensor | None,
    extra_length: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    a_out: torch.Tensor,
    as_out: torch.Tensor,
    backend=None,
) -> None:
    idx_c = indices.contiguous()
    qs_stride = 0 if q_scale.numel() == 1 else 1
    page = int(cache.size(1))
    block_rows = int(cache.stride(0) // 512)
    num_blocks = int(cache.size(0))
    topk = int(idx_c.size(1))

    if extra_cache is not None and extra_indices is not None:
        ei_c = extra_indices.contiguous()
        e_page = int(extra_cache.size(1))
        e_block_rows = int(extra_cache.stride(0) // 512)
        e_num_blocks = int(extra_cache.size(0))
        e_topk = int(ei_c.size(1))
    else:
        ei_c = None
        e_page, e_block_rows, e_num_blocks, e_topk = 1, 1, 0, 0

    _dp8_ops.fmhadsa_fast_inv_rope_fp8(
        q,
        q_scale,
        qs_stride,
        cache,
        idx_c,
        idx_remap_buf,
        page,
        block_rows,
        num_blocks,
        length,
        topk,
        sink,
        kv_scale_dev,
        positions,
        cos_sin_cache,
        a_out,
        as_out,
        as_row_stride=int(as_out.stride(0)),
        extra_cache=extra_cache,
        extra_indices_in=ei_c,
        extra_indices_remap_buf=extra_idx_remap_buf,
        extra_page=e_page,
        extra_block_rows=e_block_rows,
        extra_num_blocks=e_num_blocks,
        extra_length=extra_length,
        extra_topk=e_topk,
    )


def inv_rope_fp8_quant_fast(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    a_out: torch.Tensor,
    as_out: torch.Tensor,
    backend=None,
) -> None:
    _dp8_ops.inv_rope_fp8_quant_fast(
        o.contiguous(),
        positions.contiguous(),
        cos_sin_cache.contiguous(),
        a_out,
        as_out,
        as_row_stride=int(as_out.stride(0)),
    )


def inv_rope_fp8_quant_tiles(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    out: torch.Tensor,
    scale: torch.Tensor,
    block: int = 256,
    backend=None,
) -> None:
    _dp8_ops.inv_rope_fp8_quant_tiles(
        x.contiguous(),
        positions.contiguous(),
        cos_sin_cache.contiguous(),
        out,
        scale,
        block=int(block),
        stride=int(scale.stride(0)),
    )


def topk512_onepass(
    data: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk_index: torch.Tensor,
    backend=None,
) -> None:
    _dp8_ops.topk512_onepass(
        data,
        cu_seqlen_ks.contiguous(),
        cu_seqlen_ke.contiguous(),
        topk_index,
    )


def topk512_shortlist(
    logits: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    out: torch.Tensor,
    backend=None,
) -> None:
    _dp8_ops.topk512_shortlist(
        logits,
        ks.contiguous(),
        ke.contiguous(),
        out,
    )


def rms_norm_qk(
    input_q: torch.Tensor,
    input_k: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    eps: float = 1e-6,
    norm_type: str = "general",
) -> tuple[torch.Tensor, torch.Tensor]:
    out_q = torch.empty(input_q.shape, dtype=input_q.dtype, device=input_q.device)
    out_k = torch.empty(input_k.shape, dtype=input_k.dtype, device=input_k.device)
    q_in = input_q.unsqueeze(1) if input_q.ndim == 2 else input_q
    k_in = input_k.unsqueeze(1) if input_k.ndim == 2 else input_k
    q_out = out_q.unsqueeze(1) if out_q.ndim == 2 else out_q
    k_out = out_k.unsqueeze(1) if out_k.ndim == 2 else out_k
    _dp8_ops.rms_norm_qk(
        q_in,
        k_in,
        weight_q.contiguous(),
        weight_k.contiguous(),
        q_out,
        k_out,
        eps=float(eps),
        norm_type=norm_type,
    )
    return out_q, out_k


def router_gate_gemm_prefill(
    inp: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor | None:
    if (
        inp.ndim != 2
        or weight.ndim != 2
        or inp.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not inp.is_cuda
        or not inp.is_contiguous()
        or not weight.is_contiguous()
    ):
        return None
    m, k = int(inp.shape[0]), int(inp.shape[1])
    n = int(weight.shape[0])
    if not (m > 512 and 128 < n <= 384 and k >= 128 and k % 32 == 0):
        return None
    output = torch.empty((m, n), dtype=torch.float32, device=inp.device)
    _dp8_ops.router_gate_gemm_prefill(inp, weight, output, None)
    return output


def dsa_indexer_mqa_logits_fp8_h32(
    q: torch.Tensor,
    cq: torch.Tensor,
    ck: torch.Tensor,
    cache: torch.Tensor,
    table: torch.Tensor,
    weights: torch.Tensor,
    *,
    logits: torch.Tensor | None = None,
    max_q_len: int | None = None,
    max_kv_len: int | None = None,
    max_context_len: int | None = None,
    valid_lens: torch.Tensor | None = None,
    context_lower_bound: int = 0,
) -> torch.Tensor | None:
    if (
        valid_lens is None
        or q.ndim != 3
        or q.shape[1] != 32
        or q.shape[2] != 128
        or q.dtype != torch.float8_e4m3fn
        or not q.is_cuda
        or not q.is_contiguous()
        or cache.ndim != 3
        or cache.dtype != torch.uint8
        or cache.shape[1] not in (64, 128, 256)
        or cache.shape[2] != 132
        or cache.stride(1) != 132
        or cache.stride(2) != 1
        or table.ndim != 2
        or not table.is_contiguous()
        or weights.dtype != torch.float32
        or not weights.is_contiguous()
        or not cq.is_contiguous()
        or not ck.is_contiguous()
        or not valid_lens.is_contiguous()
        or (q.data_ptr() % 16) != 0
        or (cache.data_ptr() % 16) != 0
        or (cache.shape[0] > 1 and (cache.stride(0) % 16) != 0)
        or (weights.data_ptr() % 4) != 0
    ):
        return None
    bs = int(cache.shape[1])
    table_cap = bs * int(table.shape[1])
    ctx_len = table_cap if max_context_len is None else int(max_context_len)
    mq = ctx_len if max_q_len is None else int(max_q_len)
    mk_arg = ctx_len if max_kv_len is None else int(max_kv_len)
    mk = min(mk_arg, ctx_len, table_cap)
    if logits is None or logits.dtype != torch.bfloat16:
        alloc_stride = (ctx_len + 31) & ~31
        logits = torch.empty(
            (q.shape[0], alloc_stride), device=q.device, dtype=torch.bfloat16
        )[:, :ctx_len]
    if (
        logits.stride(1) != 1
        or (logits.stride(0) % 2) != 0
        or (logits.data_ptr() % 4) != 0
    ):
        return None
    batch = int(cq.numel()) - 1
    _dp8_ops.dsa_indexer_mqa_logits_fp8_h32(
        q,
        cache,
        weights,
        logits,
        cq,
        ck,
        table,
        valid_lens,
        batch=batch,
        qt=int(q.shape[0]),
        h=32,
        d=128,
        bs=bs,
        ks=int(cache.stride(0)),
        bts=int(table.stride(0)),
        os_stride=int(logits.stride(0)),
        mq=mq,
        mk=mk,
        context_lower_bound=int(context_lower_bound),
    )
    return logits
