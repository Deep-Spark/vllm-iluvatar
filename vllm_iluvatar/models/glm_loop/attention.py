# SPDX-License-Identifier: Apache-2.0
"""GLM interleaved rotary embeddings and absorbed sparse MLA."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from vllm import _custom_ops as ops
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.ops.pcp import maybe_gather_mla_latent_cache_inputs
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec

from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import IluSparseAttnIndexer
from vllm_iluvatar.models.glm_moe_dsa.attention import IluGlmMoeDsaIndexerCache
from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
    IluFlashMLASparseBackend,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    get_max_prefill_buffer_size,
)

from .layout import build_glm_mrope_axis_map


def unquantized_linear(layer, x):
    if x.device.type == "cpu":
        return F.linear(x, layer.weight, layer.bias)
    result = layer(x)
    return result[0] if layer.return_bias else result


class GlmLoopRMSNorm(RMSNorm):
    def forward(self, x, residual=None):
        if x.device.type == "cpu":
            if residual is not None:
                x = residual + x
            normed = F.rms_norm(x, (x.shape[-1],), self.weight, self.variance_epsilon)
            return normed if residual is None else (normed, x)
        return super().forward(x, residual)


class GlmLoopRotaryEmbedding(nn.Module):
    def __init__(self, config, max_position: int):
        super().__init__()
        dim = config.qk_rope_head_dim
        parameters = config.rope_parameters
        axes = build_glm_mrope_axis_map(parameters["mrope_section"])
        self.register_buffer(
            "axes", torch.tensor(axes, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "columns", torch.arange(len(axes), dtype=torch.long), persistent=False
        )
        inv_freq = 1.0 / parameters["rope_theta"] ** (
            torch.arange(0, dim, 2, dtype=torch.float32) / dim
        )
        angles = torch.arange(max_position, dtype=torch.float32)[:, None] * inv_freq
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim == 2:
            positions = positions.index_select(0, self.axes).T
            return self.cos[positions, self.columns], self.sin[positions, self.columns]
        return self.cos.index_select(0, positions), self.sin.index_select(0, positions)


def apply_glm_mrope(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]):
    cos, sin = (value.to(x.dtype).unsqueeze(1) for value in rope)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack(
        (even * cos - odd * sin, odd * cos + even * sin), dim=-1
    ).flatten(-2)


def build_window_indices(positions: torch.Tensor, offsets: torch.Tensor):
    indices = positions[:, None] + offsets
    lengths = (positions + 1).clamp(min=0, max=offsets.numel())
    return indices.clamp(min=-1).int(), lengths.int()


def sequence_positions(md, tokens: int) -> torch.Tensor:
    requests = md.req_id_per_token[:tokens]
    ends = md.query_start_loc[requests + 1]
    rows = torch.arange(tokens, dtype=md.seq_lens.dtype, device=requests.device)
    return md.seq_lens[requests] - ends + rows


def _attend_torch(q, kv, indices, lengths, scale, value_width):
    if kv.shape[0] == 0 or indices.shape[1] == 0:
        return (
            q.new_zeros((*q.shape[:2], value_width)),
            q.new_full((q.shape[1], q.shape[0]), -torch.inf, dtype=torch.float32),
        )
    selected = kv[indices.clamp_min(0).long()].float()
    scores = torch.einsum("thd,tkd->thk", q.float(), selected) * scale
    valid = torch.arange(indices.shape[-1], device=indices.device) < lengths[:, None]
    scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    # Use a finite normalization base on empty rows.
    normalizer = torch.where(lengths[:, None] > 0, lse, 0)
    probability = (scores - normalizer[..., None]).exp()
    output = torch.einsum("thk,tkd->thd", probability, selected[..., :value_width])
    return output.to(q.dtype), (lse.T * math.log2(math.e)).contiguous()


def _attend_ixattn(q, kv_rows, indices, lengths, scale, *, return_lse):
    from ixformer.inference.functions.ops.attn.flash_mla_sparse.common.ixattn_sparse import (
        flash_mla_sparse_fwd_ixattn,
    )

    return flash_mla_sparse_fwd_ixattn(
        "glm_loop",
        q,
        kv_rows.unsqueeze(1),
        indices,
        scale,
        kpool=1,
        return_lse=return_lse,
        topk_length=lengths,
    )


def merge_banks(out_a, lse_a, out_b, lse_b):
    if out_a.is_cuda:
        from ixformer.inference.functions.models.deepseek_v4.mla_sparse.float.merge_attn_outputs import (  # noqa: E501
            merge_attn_outputs,
        )

        output = torch.empty_like(out_a)
        merge_attn_outputs(output, out_a, lse_a, out_b, lse_b)
        return output

    maximum = torch.maximum(lse_a, lse_b)
    base = maximum.masked_fill(maximum == -torch.inf, 0)
    a = (lse_a - base).exp2().T.unsqueeze(-1)
    b = (lse_b - base).exp2().T.unsqueeze(-1)
    denom = (a + b).clamp_min(torch.finfo(torch.float32).tiny)
    return ((out_a.float() * a + out_b.float() * b) / denom).to(out_a.dtype)


def _pad_query_heads(q):
    heads = q.size(1)
    if heads in (16, 32, 64):
        return q
    target = next(size for size in (16, 32, 64) if size >= heads)
    return F.pad(q, (0, 0, 0, target - heads))


class GlmLoopIndexedMLABackend(IluFlashMLASparseBackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True


def _indexer_reference_basis(rotated, remainder):
    # The reference lays out the even and odd rotary channels in separate
    # halves before rounding the orthonormal basis transform back to BF16.
    x = torch.cat((rotated[..., ::2], rotated[..., 1::2], remainder), dim=-1)
    width = x.size(-1)
    values = x.float()
    stride = 1
    while stride < width:
        left, right = values.reshape(*x.shape[:-1], -1, 2, stride).unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return (values * width**-0.5).to(x.dtype)


class GlmLoopIndexer(nn.Module):
    def __init__(self, vllm_config, config, buffer, prefix):
        super().__init__()
        self.width = config.index_head_dim
        self.heads = config.index_n_heads
        self.rope_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.topk_indices = buffer
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank, self.width * self.heads, bias=False
        )
        self.wk = ReplicatedLinear(config.hidden_size, self.width, bias=False)
        self.weights_proj = ReplicatedLinear(config.hidden_size, self.heads, bias=False)
        self.k_norm = nn.LayerNorm(self.width, eps=1e-6)
        self.k_cache = IluGlmMoeDsaIndexerCache(
            self.width, torch.bfloat16, f"{prefix}.k_cache", vllm_config.cache_config
        )
        self.indexer_op = IluSparseAttnIndexer(
            self.k_cache,
            128,
            "ue8m0",
            self.topk,
            self.width,
            vllm_config.model_config.max_model_len,
            get_max_prefill_buffer_size(vllm_config),
            buffer,
        )

    def forward(self, hidden, qr, rope):
        q = unquantized_linear(self.wq_b, qr).view(-1, self.heads, self.width)
        k = unquantized_linear(self.wk, hidden)
        k = F.layer_norm(
            k.float(),
            (self.width,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.k_norm.eps,
        ).to(k.dtype)
        q_pe, q_rest = q.split((self.rope_dim, self.width - self.rope_dim), -1)
        k_pe, k_rest = k.split((self.rope_dim, self.width - self.rope_dim), -1)
        q_rot = apply_glm_mrope(q_pe, rope)
        k_rot = apply_glm_mrope(k_pe[:, None], rope).squeeze(1)
        weights = (
            F.linear(hidden.float(), self.weights_proj.weight.float())
            * self.heads**-0.5
        )

        if hidden.is_cuda:
            # A shared orthonormal basis change preserves Q-K scores.
            q = torch.cat((q_rot, q_rest), -1)
            k = torch.cat((k_rot, k_rest), -1)
            metadata = get_forward_context().attn_metadata
            md = (
                metadata.get(self.k_cache.prefix)
                if isinstance(metadata, dict)
                else None
            )
            # Draft decode can pass an already-replicated slot map even
            # when the target batch uses rank-major PCP slot mappings.
            replicated_slots = (
                md is not None
                and md.pcp_world_size > 1
                and md.slot_mapping.numel() <= k.shape[0]
            )
            if replicated_slots:
                slots = md.slot_mapping.flatten()
                ops.indexer_k_cache(k[: slots.numel()], self.k_cache.kv_cache, slots)
            self.indexer_op(
                hidden,
                q,
                k,
                (weights * self.width**-0.5).to(q.dtype).contiguous(),
                skip_k_cache_insert=replicated_slots,
            )
            return

        q = _indexer_reference_basis(q_rot, q_rest)
        k = _indexer_reference_basis(k_rot, k_rest)
        scores = torch.einsum("thd,kd->thk", q.float(), k.float()) * self.width**-0.5
        scores = (scores.relu() * weights.unsqueeze(-1)).sum(dim=1)
        tokens = hidden.shape[0]
        rows = torch.arange(tokens, device=hidden.device)
        scores = scores.masked_fill(rows[None, :] > rows[:, None], -torch.inf)
        count = min(self.topk, tokens)
        topk = scores.topk(count).indices.int()
        topk.masked_fill_(topk > rows[:, None], -1)
        self.topk_indices[:tokens].fill_(-1)
        self.topk_indices[:tokens, :count].copy_(topk)


class GlmLoopAttentionStep:
    """Forward-scoped rotary and paged-index state."""

    def __init__(self, rope):
        self.rope = rope
        self.cpu_latents = {}
        self.window_indices = {}
        self.indices = {}


def _global_indices(md, indices: torch.Tensor, block_stride_rows: int):
    width = indices.shape[1]
    return triton_convert_req_index_to_global_index(
        md.req_id_per_token[: indices.shape[0]],
        md.block_table,
        indices,
        BLOCK_SIZE=md.block_size,
        BLOCK_STRIDE_ROWS=block_stride_rows,
        NUM_TOPK_TOKENS=width,
        BLOCK_N=math.gcd(128, width),
        return_valid_counts=True,
    )


class GlmLoopSparseMLA(nn.Module, AttentionLayerBase):
    supports_dcp = False

    def __init__(self, vllm_config, config, prefix, topk_indices):
        super().__init__()
        self.prefix = prefix
        self.topk_indices = topk_indices
        self.cache_config = vllm_config.cache_config
        self.rank = config.kv_lora_rank
        self.head_size = self.rank + config.qk_rope_head_dim
        self.scale = (config.qk_nope_head_dim + config.qk_rope_head_dim) ** -0.5
        self.kv_cache = torch.empty(0)
        self.register_buffer(
            "_k_scale", torch.ones(1, dtype=torch.float32), persistent=False
        )
        vllm_config.compilation_config.static_forward_context[prefix] = self

    def get_attn_backend(self):
        return GlmLoopIndexedMLABackend

    def get_kv_cache_spec(self, vllm_config):
        return MLAAttentionSpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_size,
            dtype=torch.bfloat16,
        )

    def bind_kv_cache(self, kv_cache):
        self.kv_cache = kv_cache.squeeze(1) if kv_cache.ndim == 4 else kv_cache

    def _insert(self, c, pe, md):
        slots = md.slot_mapping.flatten()
        local_extent = slots.numel()
        if md.pcp_world_size > 1 and local_extent > c.shape[0]:
            local_extent //= md.pcp_world_size
        c, pe, slots = maybe_gather_mla_latent_cache_inputs(
            c[:local_extent],
            pe[:local_extent],
            slots,
            md.num_decode_tokens,
            md.pcp_world_size > 1,
        )
        if slots.numel():
            ops.concat_and_cache_mla(
                c, pe, self.kv_cache, slots, kv_cache_dtype="auto", scale=self._k_scale
            )

    def _prefix_indices(self, md, tokens, step, block_stride_rows):
        by_metadata = step.indices.setdefault(id(self.topk_indices), {})
        key = (id(md), block_stride_rows)
        if key not in by_metadata:
            by_metadata[key] = _global_indices(
                md, self.topk_indices[:tokens], block_stride_rows
            )
        return by_metadata[key]

    def _forward_cuda(self, q, c, pe, md, metadata, step):
        tokens = md.num_actual_tokens
        self._insert(c, pe, md)
        if tokens == 0:
            return q.new_zeros((*q.shape[:2], self.rank))
        q_padded = _pad_query_heads(q[:tokens])
        kv_rows, stride = flat_kv_row_view(self.kv_cache, md.block_size)
        indices, lengths = self._prefix_indices(md, tokens, step, stride)
        out = _attend_ixattn(
            q_padded, kv_rows, indices, lengths, self.scale, return_lse=False
        )
        return _pad_output(out[:, : q.shape[1]], q.shape[0])

    def _forward_cpu(self, q, latent, step):
        step.cpu_latents[self.prefix] = latent
        indices = self.topk_indices[: q.shape[0]]
        lengths = (indices >= 0).sum(dim=1)
        return _attend_torch(q, latent, indices, lengths, self.scale, self.rank)[0]

    def forward(self, q, c, pe, step):
        if q.device.type == "cpu":
            return self._forward_cpu(q, torch.cat((c, pe.squeeze(1)), dim=-1), step)
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict) or self.prefix not in metadata:
            return q.new_zeros((*q.shape[:2], self.rank))
        return self._forward_cuda(q, c, pe, metadata[self.prefix], metadata, step)


def _pad_output(out, tokens):
    if out.shape[0] == tokens:
        return out
    return F.pad(out, (0, 0, 0, 0, 0, tokens - out.shape[0]))


class GlmLoopLaterCycleSparseMLA(GlmLoopSparseMLA):
    def __init__(self, vllm_config, config, prefix, source):
        super().__init__(vllm_config, config, prefix, source.topk_indices)
        # The source owns its KV registration. Avoid registering it as a child.
        self.source = (source,)
        self.cache_window = config.loop_swa_window if config.loop_kv_cache_swa else None
        self.register_buffer(
            "window_offsets",
            -torch.arange(config.loop_swa_window, dtype=torch.int32),
            persistent=False,
        )

    def get_kv_cache_spec(self, vllm_config):
        if self.cache_window is None:
            return super().get_kv_cache_spec(vllm_config)
        return SlidingWindowMLASpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_size,
            dtype=torch.bfloat16,
            sliding_window=self.cache_window,
        )

    def _forward_cuda(self, q, c, pe, md, metadata, step):
        tokens = md.num_actual_tokens
        self._insert(c, pe, md)
        if tokens == 0:
            return q.new_zeros((*q.shape[:2], self.rank))

        (source,) = self.source
        q_padded = _pad_query_heads(q[:tokens])
        source_md = metadata[source.prefix]
        kv_a, stride_a = flat_kv_row_view(source.kv_cache, source_md.block_size)
        kv_b, stride_b = flat_kv_row_view(self.kv_cache, md.block_size)
        indices_a, lengths_a = source._prefix_indices(source_md, tokens, step, stride_a)
        key = (id(md), stride_b)
        if key not in step.window_indices:
            window, _ = build_window_indices(
                sequence_positions(md, tokens), self.window_offsets
            )
            step.window_indices[key] = _global_indices(md, window, stride_b)
        indices_b, lengths_b = step.window_indices[key]
        out_a, lse_a = _attend_ixattn(
            q_padded, kv_a, indices_a, lengths_a, self.scale, return_lse=True
        )
        out_b, lse_b = _attend_ixattn(
            q_padded, kv_b, indices_b, lengths_b, self.scale, return_lse=True
        )
        out = merge_banks(out_a, lse_a, out_b, lse_b)
        return _pad_output(out[:, : q.shape[1]], q.shape[0])

    def _forward_cpu(self, q, latent, step):
        (source,) = self.source
        indices_a = self.topk_indices[: q.shape[0]]
        lengths_a = (indices_a >= 0).sum(dim=1)
        indices_b, lengths_b = build_window_indices(
            torch.arange(q.shape[0], device=q.device), self.window_offsets
        )
        out_a, lse_a = _attend_torch(
            q,
            step.cpu_latents[source.prefix],
            indices_a,
            lengths_a,
            self.scale,
            self.rank,
        )
        out_b, lse_b = _attend_torch(
            q, latent, indices_b, lengths_b, self.scale, self.rank
        )
        return merge_banks(out_a, lse_a, out_b, lse_b)


class GlmLoopAttention(nn.Module):
    def __init__(
        self, vllm_config, config, prefix, buffer, *, full_indexer, source=None
    ):
        super().__init__()
        self.nope = config.qk_nope_head_dim
        self.rope = config.qk_rope_head_dim
        self.value = config.v_head_dim
        self.q_rank = config.q_lora_rank
        self.kv_rank = config.kv_lora_rank
        self.heads = (
            config.num_attention_heads // get_tensor_model_parallel_world_size()
        )
        if source is not None:
            self.fused_qkv_a_proj = source.fused_qkv_a_proj
            self.q_a_layernorm = source.q_a_layernorm
            self.kv_a_layernorm = source.kv_a_layernorm
            self.q_b_proj = source.q_b_proj
            self.kv_b_proj = source.kv_b_proj
            self.o_proj = source.o_proj
            self.indexer = None
            self.attn = GlmLoopLaterCycleSparseMLA(
                vllm_config, config, f"{prefix}.attn", source.attn
            )
            return

        hidden = config.hidden_size
        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            hidden,
            [self.q_rank, self.kv_rank + self.rope],
            bias=False,
            disable_tp=True,
        )
        self.q_a_layernorm = GlmLoopRMSNorm(self.q_rank, eps=config.rms_norm_eps)
        self.kv_a_layernorm = GlmLoopRMSNorm(self.kv_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_rank,
            config.num_attention_heads * (self.nope + self.rope),
            bias=False,
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_rank,
            config.num_attention_heads * (self.nope + self.value),
            bias=False,
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.value,
            hidden,
            bias=False,
        )
        self.indexer = (
            GlmLoopIndexer(vllm_config, config, buffer, f"{prefix}.indexer")
            if full_indexer
            else None
        )
        self.attn = GlmLoopSparseMLA(vllm_config, config, f"{prefix}.attn", buffer)

    def prepare_absorbed_weights(self):
        proj = self.kv_b_proj
        if hasattr(proj, "W_UK_T"):
            return
        weight = proj.weight.detach().reshape(
            self.heads, self.nope + self.value, self.kv_rank
        )
        key, value = weight.split((self.nope, self.value), dim=1)
        proj.register_buffer(
            "W_UK_T", key.clone(memory_format=torch.contiguous_format), persistent=False
        )
        proj.register_buffer(
            "W_UV",
            value.transpose(1, 2).clone(memory_format=torch.contiguous_format),
            persistent=False,
        )
        del proj.weight

    def forward(self, hidden, step):
        qr, c, pe = unquantized_linear(self.fused_qkv_a_proj, hidden).split(
            (self.q_rank, self.kv_rank, self.rope), -1
        )
        qr = self.q_a_layernorm(qr)
        c = self.kv_a_layernorm(c)
        q = unquantized_linear(self.q_b_proj, qr).reshape(
            -1, self.heads, self.nope + self.rope
        )
        q_nope, q_pe = q.split((self.nope, self.rope), -1)
        if self.indexer is not None:
            self.indexer(hidden, qr, step.rope)
            step.indices.pop(id(self.indexer.topk_indices), None)
        q_nope = torch.bmm(q_nope.transpose(0, 1), self.kv_b_proj.W_UK_T).transpose(
            0, 1
        )
        q_pe = apply_glm_mrope(q_pe, step.rope)
        pe = apply_glm_mrope(pe.unsqueeze(1), step.rope)
        latent = self.attn(torch.cat((q_nope, q_pe), dim=-1), c, pe, step)
        output = torch.bmm(latent.transpose(0, 1), self.kv_b_proj.W_UV).transpose(0, 1)
        return unquantized_linear(
            self.o_proj, output.reshape(hidden.shape[0], self.heads * self.value)
        )
