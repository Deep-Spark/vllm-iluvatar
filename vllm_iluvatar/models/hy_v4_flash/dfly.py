# SPDX-License-Identifier: Apache-2.0
"""DFly2 and DFly2.1 parallel proposals with checkpoint-specific correction."""

import torch
import triton
import triton.language as tl
from safetensors import safe_open
from torch import nn
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.model_loader.utils import process_weights_after_loading

from .attention import BF16_KV_WIDTH, FP8_KV_WIDTH, FlashAttention
from .norm import sum_rms_norm
from .quantization import PACKED_LINEAR_PROJECTIONS, draft_quant_configs


@triton.jit
def _pack_kv(
    CACHE,
    SNAP,
    LENGTH,
    ROW,
    LIVE,
    NEW,
    PACKED,
    WIDTH: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    FP8: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    QUERIES: tl.constexpr,
):
    first = tl.program_id(0) * TILE_ROWS
    col = first + tl.arange(0, TILE_ROWS)
    b = tl.program_id(1)
    d = tl.arange(0, 1024)
    live = tl.load(LIVE + b)
    src = tl.load(ROW + b).to(tl.int64)
    length = tl.load(LENGTH + src, live, other=0)
    if live & (first < length):
        kvslot = tl.load(SNAP + src * 2048 + col, col < length, other=-1).to(tl.int64)
        val = tl.load(
            CACHE + kvslot[:, None] * ROW_WIDTH + d[None, :],
            (d[None, :] < ROW_WIDTH) & (kvslot[:, None] >= 0),
            other=0,
        )
        tl.store(
            PACKED + (b.to(tl.int64) * WIDTH + col[:, None]) * ROW_WIDTH + d[None, :],
            val,
            (col[:, None] < length) & (d[None, :] < ROW_WIDTH),
        )
    elif not FP8 and live & (first < length + QUERIES):
        val = tl.load(
            NEW + (b.to(tl.int64) * QUERIES + first - length) * ROW_WIDTH + d,
            d < ROW_WIDTH,
            other=0,
        )
        tl.store(
            PACKED + (b.to(tl.int64) * WIDTH + first) * ROW_WIDTH + d,
            val,
            d < ROW_WIDTH,
        )


@triton.jit
def _draft_indices(
    LENGTH,
    ROW,
    LIVE,
    IDX,
    LENS,
    SLOTS,
    WIDTH: tl.constexpr,
    PADDED: tl.constexpr,
    FP8: tl.constexpr,
    QUERIES: tl.constexpr,
    SNAP=None,
):
    t = tl.program_id(0)
    b = t // QUERIES
    active = tl.load(LIVE + b)
    src = tl.load(ROW + b)
    history = tl.load(LENGTH + src, active, other=0)
    length = history + t % QUERIES + 1
    length = tl.where(active, length, 0)
    j = tl.arange(0, 4096)
    slot = b * WIDTH + j
    if SNAP is not None:
        old = tl.load(
            SNAP + src.to(tl.int64) * 2048 + j, active & (j < history), other=-1
        )
        slot = tl.where(j < history, old, b * QUERIES + j - history)
    tl.store(IDX + t * PADDED + j, tl.where(j < length, slot, -1), j < PADDED)
    tl.store(LENS + t, length)
    if FP8:
        tl.store(SLOTS + t, tl.where(active, b * WIDTH + length - 1, -1))


@triton.jit
def _norm_concat(
    FIRST,
    SECOND,
    FIRST_W,
    SECOND_W,
    OUT,
    D: tl.constexpr,
    FIRST_STRIDE: tl.constexpr,
    SECOND_STRIDE: tl.constexpr,
    FIRST_EPS: tl.constexpr,
    SECOND_EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    if half == 0:
        v = tl.load(FIRST + row * FIRST_STRIDE + col, col < D, other=0.0).to(tl.float32)
        w = tl.load(FIRST_W + col, col < D, other=0.0).to(tl.float32)
        norm = tl.rsqrt(tl.sum(v * v, 0) / D + FIRST_EPS)
    else:
        v = tl.load(SECOND + row * SECOND_STRIDE + col, col < D, other=0.0).to(
            tl.float32
        )
        w = tl.load(SECOND_W + col, col < D, other=0.0).to(tl.float32)
        norm = tl.rsqrt(tl.sum(v * v, 0) / D + SECOND_EPS)
    tl.store(OUT + (row * 2 + half) * D + col, v * norm * w, col < D)


def _normalized_pair(first, second, first_norm, second_norm):
    rows, width = first.shape
    out = first.new_empty((rows, 2 * width))
    _norm_concat[(rows, 2)](
        first,
        second,
        first_norm.weight,
        second_norm.weight,
        out,
        width,
        first.stride(0),
        second.stride(0),
        first_norm.variance_epsilon,
        second_norm.variance_epsilon,
        triton.next_power_of_2(width),
    )
    return out


@triton.jit
def _update_anchor(X, VALUE, GATE, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = col < WIDTH
    offset = row.to(tl.int64) * WIDTH + col
    anchor_offset = row.to(tl.int64) * 6 * WIDTH + col
    value = tl.load(VALUE + offset, valid, other=0).to(tl.float32)
    gate = tl.load(GATE + col, valid, other=0).to(tl.float32)
    anchor = tl.load(X + anchor_offset, valid, other=0).to(tl.float32)
    delta = (gate * value).to(X.dtype.element_ty).to(tl.float32)
    tl.store(X + anchor_offset, anchor + delta, valid)


@triton.jit
def _write_draft_tokens(TOKENS, ACTIVE, OUT, ROWS: tl.constexpr, STRIDE: tl.constexpr):
    row = tl.program_id(0) * 128 + tl.arange(0, 128)
    valid = row < ROWS
    active = tl.load(ACTIVE + row, valid, other=False)
    token = tl.load(TOKENS + row, valid, other=-1)
    tl.store(OUT + row * STRIDE, tl.where(active, token, -1), valid)


class DraftLayer(nn.Module):
    def __init__(self, c, vc, target_layer, index, quant):
        super().__init__()
        prefix = f"model.dfly_layers.{index}"
        self.self_attn = FlashAttention(
            c, target_layer, vc, f"{prefix}.self_attn", draft=True, quant_config=quant
        )
        self.use_target_cache = vc.kv_transfer_config is None
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = MergedColumnParallelLinear(
            3072,
            [9216, 9216],
            bias=False,
            return_bias=False,
            quant_config=quant,
            prefix=f"{prefix}.mlp.gate_up_proj",
        )
        self.mlp.act = SiluAndMul()
        self.mlp.down_proj = ReplicatedLinear(
            9216,
            3072,
            bias=False,
            return_bias=False,
            quant_config=quant,
            prefix=f"{prefix}.mlp.down_proj",
        )

    def forward(self, x, residual, positions, target, source, active):
        batch = source.numel()
        queries = x.shape[0] // batch
        capacity = 2048 + queries
        if residual is None:
            inp, residual = self.input_layernorm(x), x
        else:
            inp, residual = self.input_layernorm(x, residual)
        _, q, qpe, k, kpe = self.self_attn.projections(positions, inp)
        fp8 = self.self_attn.fp8
        direct = (
            not fp8
            and self.use_target_cache
            and batch * queries <= target.cache.kv_cache.shape[1]
        )
        if fp8:
            page = target.cache.kv_cache.shape[1]
            width = triton.cdiv(capacity, page) * page
            row_width = FP8_KV_WIDTH
            kv = x.new_empty(
                (batch * width // page, page, row_width), dtype=torch.uint8
            )
            slots = torch.empty(batch * queries, dtype=torch.int64, device=x.device)
            keys = k
        else:
            width = capacity
            row_width = BF16_KV_WIDTH
            kv = (
                target.cache.kv_cache.view(-1, 1, row_width)
                if direct
                else x.new_empty((batch * width, 1, row_width))
            )
            slots = None
            q, keys = self.self_attn.pack_bf16(
                q, qpe, k, kpe, kv if direct else None, active=active
            )
            qpe = None
        ids = torch.empty(
            (batch * queries, 1, 2112), dtype=torch.int32, device=x.device
        )
        lens = torch.empty((batch * queries,), dtype=torch.int32, device=x.device)
        tile_rows = 4 if fp8 else 1
        staged_rows = 2048 if fp8 else capacity
        if not direct:
            _pack_kv[(triton.cdiv(staged_rows, tile_rows), batch)](
                target.cache.kv_cache,
                target.snapshot,
                target.snapshot_len,
                source,
                active,
                keys,
                kv,
                width,
                row_width,
                fp8,
                tile_rows,
                queries,
            )
        _draft_indices[(queries * batch,)](
            target.snapshot_len,
            source,
            active,
            ids,
            lens,
            slots,
            width,
            2112,
            fp8,
            queries,
            target.snapshot if direct else None,
        )
        if fp8:
            self.self_attn.store_fp8_kv(k, kpe, kv, slots)
        attn = self.self_attn.attend(inp, q, qpe, kv, ids, lens)
        inp, residual = sum_rms_norm(
            attn, residual, self.post_attention_layernorm, keep_sum=True
        )
        return self.mlp.down_proj(self.mlp.act(self.mlp.gate_up_proj(inp))), residual


def resolve_draft_steps(hf, steps):
    if steps is None:
        if hf.dfly_mtp_fusion == "fuse012":
            # HY4.1 samples from the anchor but has only seven trained scales.
            steps = getattr(hf, "dfly_logit_correction_num_slots", None)
        else:
            steps = 5  # Legacy slot0 has a separate anchor and five predictions.
    draft_query_width(hf, steps)
    return steps


def draft_query_width(hf, steps):
    if getattr(hf, "dfly_has_own_lm_head", False) and not (
        hf.dfly_mtp_fusion == "fuse012"
        and (getattr(hf, "quantization_config", None) or {}).get("format")
        == "mixed-precision"
    ):
        raise ValueError(
            "Flash DFly requires a shared LM head (dfly_has_own_lm_head=False)"
        )
    if type(steps) is not int or steps <= 0:
        raise ValueError(f"Invalid DFly num_speculative_tokens={steps!r}")
    if hf.dfly_mtp_fusion == "fuse012":
        slots = getattr(hf, "dfly_logit_correction_num_slots", None)
        if type(slots) is not int or slots <= 0:
            raise ValueError(f"Invalid dfly_logit_correction_num_slots={slots!r}")
        if steps > slots:
            raise ValueError(
                f"num_speculative_tokens={steps} exceeds "
                f"dfly_logit_correction_num_slots={hf.dfly_logit_correction_num_slots}"
            )
        if (
            hf.dfly_sample_from_anchor
            and hf.dfly_enable_logit_correction
            and not hf.dfly_enable_hidden_correction
            and slots == 7
            and hf.dfly_block_size == 8
        ):
            return steps
    elif (
        hf.dfly_mtp_fusion == "slot0"
        and hf.dfly_enable_hidden_correction
        and steps == 5
    ):
        return steps + 1
    raise ValueError(
        f"Unsupported Flash DFly fusion {hf.dfly_mtp_fusion}, steps={steps}"
    )


def _read_draft_tensor(path, index, key):
    """Resolve Tencent's private draft head and correction checkpoint names."""
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.packed_int4_utils import (
        dequantize_group128,
        validate_packed_shape,
    )

    def read(name):
        with safe_open(path / index[name], framework="pt") as f:
            return f.get_tensor(name)

    if key.endswith(".weight_scale_inv"):
        key = key.removesuffix("_inv")
    if ".logit_correction." in key:
        weight = key.removesuffix("_packed")
        if weight.endswith(".weight") and weight + "_packed" in index:
            packed = read(weight + "_packed")
            validate_packed_shape(packed, read(weight + "_shape"))
            if key == weight:
                return dequantize_group128(packed, read(weight + "_scale"))
            return packed
    return read(key)


class DFly(nn.Module):
    def __init__(self, vc, target):
        super().__init__()
        hf = vc.model_config.hf_config
        c = vc.model_config.hf_text_config
        self.steps = vc.speculative_config.num_speculative_tokens
        self.width = draft_query_width(hf, self.steps)
        self.from_anchor = self.width == self.steps
        self.target_layers = tuple(hf.dfly_target_kv_layers)
        if (
            c.hidden_size != 3072
            or self.target_layers != tuple(hf.dfly_target_index_layer)
            or any(c.layer_types[i] == "sliding_attention" for i in self.target_layers)
            or len(self.target_layers) != 5
            or hf.dfly_context_local_window is not None
            or vc.parallel_config.pipeline_parallel_size != 1
        ):
            raise ValueError("Unexpected HY4 Flash DFly weight contract")
        layer_quant, correction_quant = draft_quant_configs(
            target.quant_config, from_anchor=self.from_anchor
        )
        self.layers = nn.ModuleList(
            [
                DraftLayer(c, vc, layer, i, layer_quant)
                for i, layer in enumerate(self.target_layers)
            ]
        )
        self.final_norm = RMSNorm(3072, c.rms_norm_eps)
        self.mtp_fusion = nn.Module()
        self.mtp_fusion.enorm = RMSNorm(3072, c.rms_norm_eps)
        self.mtp_fusion.hnorm = RMSNorm(3072, c.rms_norm_eps)
        self.mtp_fusion.eh_proj = nn.Linear(6144, 3072, bias=False)
        self.mtp_fusion.gate = nn.Parameter(torch.empty(3072))
        if self.from_anchor:
            self.mtp_fusion.gate1 = nn.Parameter(torch.empty(3072))
            self.mtp_fusion.gate2 = nn.Parameter(torch.empty(3072))
            self.logit_correction = nn.Module()
            corr = self.logit_correction
        else:
            self.hidden_correction = nn.Module()
            corr = self.hidden_correction
        corr.hidden_norm = RMSNorm(3072, c.rms_norm_eps)
        corr.embed_norm = RMSNorm(3072, c.rms_norm_eps)
        name = "logit_correction" if self.from_anchor else "hidden_correction"
        corr.gate_up_proj = MergedColumnParallelLinear(
            6144,
            [3072, 3072],
            bias=False,
            return_bias=False,
            quant_config=correction_quant,
            prefix=f"model.dfly_layers.{name}.gate_up_proj",
        )
        corr.act = SiluAndMul()
        rank = hf.dfly_logit_correction_rank if self.from_anchor else 3072

        def correction_linear(in_features, out_features, projection):
            if getattr(correction_quant, "quant_format", None) != "mixed-precision":
                return nn.Linear(in_features, out_features, bias=False)
            return ReplicatedLinear(
                in_features,
                out_features,
                bias=False,
                return_bias=False,
                quant_config=correction_quant,
                prefix=f"model.dfly_layers.{name}.{projection}",
            )

        corr.down_proj = correction_linear(3072, rank, "down_proj")
        if self.from_anchor:
            corr.out_proj = correction_linear(rank, c.vocab_size, "out_proj")
            corr.slot_scale = nn.Parameter(
                torch.empty(hf.dfly_logit_correction_num_slots)
            )
        self.confidence_head = nn.Module()
        with_low = self.from_anchor and hf.dfly_confidence_head_with_lc
        self.confidence_head.proj = nn.Linear(3072 + (rank if with_low else 0), 1)
        self.lm_head = None
        if getattr(hf, "dfly_has_own_lm_head", False):
            if getattr(layer_quant, "quant_format", None) != "mixed-precision":
                raise ValueError("Private DFly head requires Flash INT4")
            self.lm_head = ReplicatedLinear(
                c.hidden_size,
                c.vocab_size,
                bias=False,
                return_bias=False,
                quant_config=layer_quant,
                prefix="model.dfly_layers.lm_head",
            )
        self.load_checkpoint(target.directory, target.weight_map)
        process_weights_after_loading(
            self, vc.model_config, self.final_norm.weight.device
        )
        # The runner owns these modules and storage. Keep direct references
        # without adding target parameters to the draft module's state dict.
        object.__setattr__(self, "target", target)

    @torch.no_grad()
    def load_checkpoint(self, path, index):
        def read(key):
            if self.lm_head is not None:
                return _read_draft_tensor(path, index, key)
            with safe_open(path / index[key], framework="pt") as f:
                return f.get_tensor(key)

        for name, par in self.named_parameters():
            suffix = (
                name.removeprefix("layers.") if name.startswith("layers.") else name
            )
            key = "model.dfly_layers." + suffix
            parent, projection, role = key.rsplit(".", 2)
            if projection in PACKED_LINEAR_PROJECTIONS:
                for shard, leaf in enumerate(PACKED_LINEAR_PROJECTIONS[projection]):
                    source = f"{parent}.{leaf}.{role}"
                    par.weight_loader(par, read(source), shard)
                continue
            value = read(key)
            if hasattr(par, "weight_loader"):
                par.weight_loader(par, value)
            else:
                par.copy_(value.reshape_as(par))

    def forward(self, ids, positions, source, active, hidden, out):
        x = self.target.embed_input_ids(ids)
        anchor = x[:: self.width]
        fusion = self.mtp_fusion
        delta = fusion.eh_proj(
            _normalized_pair(anchor, hidden, fusion.enorm, fusion.hnorm)
        )
        rows, width = delta.shape
        if self.from_anchor:
            gates = (fusion.gate, fusion.gate1, fusion.gate2)
            for slot, gate in enumerate(gates[: self.width]):
                x[slot :: self.width].add_(gate * delta)
        else:
            _update_anchor[(triton.cdiv(width, 256), rows)](
                x, delta, fusion.gate, width, 256, enable_fp_fusion=False
            )
        residual = None
        for layer, idx in zip(self.layers, self.target_layers):
            x, residual = layer(
                x,
                residual,
                positions,
                self.target.layers[idx].self_attn,
                source,
                active,
            )
        x, _ = self.final_norm(x, residual)
        h = x.view(rows, self.width, 3072)
        prev = ids[:: self.width].long()
        if self.from_anchor:
            corr = self.logit_correction
            logits = (
                self.target.compute_logits(x)
                if self.lm_head is None
                else self.lm_head(x)
            )
            base = logits.view(rows, self.steps, -1)
        else:
            corr = self.hidden_correction
        for i in range(self.steps):
            row = h[:, i if self.from_anchor else i + 1]
            combined = _normalized_pair(
                row,
                self.target.embed_input_ids(prev),
                corr.hidden_norm,
                corr.embed_norm,
            )
            correction = corr.down_proj(corr.act(corr.gate_up_proj(combined)))
            if self.from_anchor:
                low = correction * corr.slot_scale[i].to(correction.dtype)
                logits = base[:, i] + corr.out_proj(low).to(base.dtype)
            else:
                logits = self.target.compute_logits(row + correction)
            prev = logits.argmax(-1)
            _write_draft_tokens[(triton.cdiv(rows, 128),)](
                prev, active, out[:, i], rows, out.stride(0)
            )
