# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 vision encoder, native processor, and multimodal model."""

from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.glm4_1v import (
    Glm4vDummyInputsBuilder,
    Glm4vForConditionalGeneration,
)
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    maybe_prefix,
)
from vllm.model_executor.models.vision import get_vit_attn_backend
from vllm.models.glm5next.common.multimodal import (
    Glm5NextMultiModalProcessor,
    Glm5NextProcessingInfo,
    Glm5NextVisionAttention,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from .attention import GlmLoopRMSNorm, unquantized_linear
from .model import GlmLoopForCausalLM, GlmLoopMoEModel


class GlmLoopVisionMLP(nn.Module):
    def __init__(self, hidden, intermediate, *, bias, disable_tp):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden,
            [intermediate, intermediate],
            bias=bias,
            disable_tp=disable_tp,
        )
        self.down_proj = RowParallelLinear(
            intermediate,
            hidden,
            bias=bias,
            disable_tp=disable_tp,
        )

        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = unquantized_linear(self.gate_up_proj, x)
        if x.device.type == "cpu":
            gate, up = gate_up.chunk(2, dim=-1)
            activated = F.silu(gate) * up
        else:
            activated = self.act_fn(gate_up)
        return unquantized_linear(self.down_proj, activated)


class GlmLoopPatchMerger(GlmLoopVisionMLP):
    def __init__(self, config, disable_tp):
        hidden = config.out_hidden_size
        super().__init__(
            hidden,
            config.projection_intermediate_size,
            bias=False,
            disable_tp=disable_tp,
        )
        self.proj = ColumnParallelLinear(
            hidden,
            hidden,
            bias=False,
            gather_output=True,
            disable_tp=disable_tp,
        )
        self.post_projection_norm = nn.LayerNorm(hidden, eps=config.rms_norm_eps)

    def forward(self, x):
        return super().forward(
            F.gelu(self.post_projection_norm(unquantized_linear(self.proj, x)))
        )


class GlmLoopVisionAttention(Glm5NextVisionAttention):
    def forward(
        self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen
    ):
        if x.is_cuda:
            return super().forward(
                x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen
            )

        q, k, v = self.split_qkv(unquantized_linear(self.qkv, x))
        cos = rotary_pos_emb_cos.float()[:, None, None, :]
        sin = rotary_pos_emb_sin.float()[:, None, None, :]

        def rotate(value, norm):
            normed = F.rms_norm(
                value, (value.size(-1),), norm.weight, norm.variance_epsilon
            )
            a, b = normed.float().chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(value.dtype)

        q = rotate(q, self.q_norm)
        k = rotate(k, self.k_norm)
        slices = zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist())
        context = [
            F.scaled_dot_product_attention(
                q[start:end, 0].transpose(0, 1),
                k[start:end, 0].transpose(0, 1),
                v[start:end, 0].transpose(0, 1),
            ).transpose(0, 1)
            for start, end in slices
            if start < end
        ]
        result = torch.cat(context, dim=0).flatten(1).unsqueeze(1)
        return unquantized_linear(self.proj, result)


class GlmLoopVisionBlock(nn.Module):
    def __init__(self, config, prefix, disable_tp):
        super().__init__()
        hidden = config.hidden_size
        self.norm1 = GlmLoopRMSNorm(hidden, eps=config.rms_norm_eps)
        self.norm2 = GlmLoopRMSNorm(hidden, eps=config.rms_norm_eps)
        self.attn = GlmLoopVisionAttention(
            hidden, config.num_heads, hidden, prefix=f"{prefix}.attn"
        )
        self.mlp = GlmLoopVisionMLP(
            hidden,
            config.intermediate_size,
            bias=config.attention_bias,
            disable_tp=disable_tp,
        )

    def forward(self, x, cu_seqlens, cos, sin, max_seqlen):
        x = x + self.attn(self.norm1(x), cu_seqlens, cos, sin, max_seqlen)
        return x + self.mlp(self.norm2(x))


class GlmLoopPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(
            config.in_channels, config.hidden_size, self.kernel, stride=self.kernel
        )

    def forward(self, x):
        x = x.reshape(x.shape[0], -1, *self.kernel)
        return self.proj(x).flatten(1)


class GlmLoopVisionTransformer(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".attn.q.": (".attn.qkv.", "q"),
            ".attn.k.": (".attn.qkv.", "k"),
            ".attn.v.": (".attn.qkv.", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        }
    )

    def __init__(self, config, prefix="", *, use_data_parallel=False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.out_hidden_size = config.out_hidden_size
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.tp_size = (
            1 if use_data_parallel else get_tensor_model_parallel_world_size()
        )
        self.patch_embed = GlmLoopPatchEmbed(config)
        self.blocks = nn.ModuleList(
            GlmLoopVisionBlock(config, f"{prefix}.blocks.{i}", use_data_parallel)
            for i in range(config.depth)
        )
        self.post_layernorm = GlmLoopRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.downsample = nn.Conv2d(
            config.hidden_size,
            config.out_hidden_size,
            self.spatial_merge_size,
            stride=self.spatial_merge_size,
        )
        self.merger = GlmLoopPatchMerger(config, use_data_parallel)
        head_dim = config.hidden_size // config.num_heads
        rope_theta = (config.rope_parameters or {}).get("rope_theta", 10000.0)
        inv_freq = 1.0 / rope_theta ** (
            torch.arange(0, head_dim // 2, 2, dtype=torch.float32) / (head_dim // 2)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attn_backend = get_vit_attn_backend(head_size=head_dim, dtype=self.dtype)

    @property
    def device(self):
        return self.patch_embed.proj.weight.device

    @property
    def dtype(self):
        return self.patch_embed.proj.weight.dtype

    def prepare_encoder_metadata(
        self,
        grid_thw_list,
        *,
        max_batch_size=None,
        max_frames_per_batch=None,
        max_seqlen_override=None,
        device=None,
    ):
        device = device or self.device
        merge = self.spatial_merge_size
        positions = []
        for t, h, w in grid_thw_list:
            grid = torch.cartesian_prod(torch.arange(h), torch.arange(w))
            positions.append(
                grid.view(h // merge, merge, w // merge, merge, 2)
                .permute(0, 2, 1, 3, 4)
                .reshape(-1, 2)
                .repeat(t, 1)
            )
        axes = torch.cat(positions).to(device)
        angles = (axes[..., None] * self.inv_freq).flatten(1)
        lengths = [h * w for t, h, w in grid_thw_list for _ in range(t)]
        pad_to = (
            max_frames_per_batch if max_frames_per_batch is not None else max_batch_size
        )
        if pad_to is not None:
            lengths.extend([0] * (pad_to - len(lengths)))
        cu = np.cumsum([0, *lengths], dtype=np.int32)
        return {
            "rotary_pos_emb_cos": angles.cos().to(self.dtype),
            "rotary_pos_emb_sin": angles.sin().to(self.dtype),
            "max_seqlen": torch.tensor(
                max_seqlen_override or max(lengths), dtype=torch.int32, device="cpu"
            ),
            "cu_seqlens": MMEncoderAttention.maybe_recompute_cu_seqlens(
                self.attn_backend,
                cu,
                self.hidden_size,
                self.tp_size,
                device,
            ),
            "sequence_lengths": MMEncoderAttention.maybe_compute_seq_lens(
                self.attn_backend, cu, device
            ),
        }

    def forward(self, x, grid_thw, *, encoder_metadata=None):
        if encoder_metadata is None:
            grid = grid_thw.tolist() if isinstance(grid_thw, torch.Tensor) else grid_thw
            encoder_metadata = self.prepare_encoder_metadata(grid)
        x = self.patch_embed(x.to(device=self.device, dtype=self.dtype)).unsqueeze(1)
        cu = encoder_metadata["cu_seqlens"]
        cos = encoder_metadata["rotary_pos_emb_cos"]
        sin = encoder_metadata["rotary_pos_emb_sin"]
        for block in self.blocks:
            x = block(x, cu, cos, sin, encoder_metadata["max_seqlen"])

        x = self.post_layernorm(x)
        merge = self.spatial_merge_size
        x = x.reshape(-1, merge, merge, self.hidden_size).permute(0, 3, 1, 2)
        return self.merger(self.downsample(x).flatten(1))

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )


class GlmLoopProcessingInfo(Glm5NextProcessingInfo):
    """Uses the vLLM-native Glm5NextProcessor for GLM-5.4 inputs."""


@MULTIMODAL_REGISTRY.register_processor(
    Glm5NextMultiModalProcessor,
    info=GlmLoopProcessingInfo,
    dummy_inputs=Glm4vDummyInputsBuilder,
)
class GlmLoopForConditionalGeneration(
    Glm4vForConditionalGeneration, SupportsPP, GlmLoopMoEModel
):
    supports_pp = True
    supports_mm_device_do_normalize = False
    packed_modules_mapping = GlmLoopForCausalLM.packed_modules_mapping
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "model.language_model.": "language_model.model.",
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
            "loop_region_gate_": "language_model.loop_region_gate_",
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_config
        self.model_config = vllm_config.model_config
        self.multimodal_config = self.model_config.multimodal_config
        self.language_model_only = bool(
            getattr(self.multimodal_config, "language_model_only", False)
        )
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.visual = None
            self._tower_model_names = []
        else:
            self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
            self.is_multimodal_pruning_enabled = (
                self.multimodal_config.is_multimodal_pruning_enabled()
            )
            if get_pp_group().is_first_rank:
                with self._mark_tower_model(vllm_config, {"image", "video"}):
                    self.visual = GlmLoopVisionTransformer(
                        self.config.vision_config,
                        maybe_prefix(prefix, "visual"),
                        use_data_parallel=self.use_data_parallel,
                    )
            else:
                self.visual = PPMissingLayer()
        with self._mark_language_model(vllm_config):
            self.language_model = GlmLoopForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )

        self._set_moe_parameters(
            self.config.text_config, self.language_model.moe_layers
        )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    @property
    def uses_breakable_full_cudagraph(self) -> bool:
        return bool(self.language_model.uses_breakable_full_cudagraph)

    def update_physical_experts_metadata(
        self, num_physical_experts, num_local_physical_experts
    ):
        self.language_model.update_physical_experts_metadata(
            num_physical_experts, num_local_physical_experts
        )
        self.num_physical_experts = self.language_model.num_physical_experts
        self.num_local_physical_experts = self.language_model.num_local_physical_experts
        self.num_redundant_experts = self.language_model.num_redundant_experts

    def get_model_state_cls(self):
        from .model_state import GlmLoopModelState

        return GlmLoopModelState

    def get_multimodal_embeddings(self, **kwargs):
        return self.embed_multimodal(**kwargs)

    def get_encoder_cudagraph_config(self):
        config = super().get_encoder_cudagraph_config()
        config.buffer_keys = [key for key in config.buffer_keys if key != "pos_embeds"]
        return config

    def process_weights_after_loading(self):
        self.language_model.process_weights_after_loading()

    def get_expert_mapping(self):
        return self.language_model.get_expert_mapping()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper
        if self.language_model_only:
            mapper = mapper | WeightsMapper(orig_to_new_prefix={"visual.": None})
        return AutoWeightsLoader(self).load_weights(weights, mapper=mapper)

    def _ilu_post_weight_reload(self) -> None:
        post_reload = getattr(self.language_model, "_ilu_post_weight_reload", None)
        if callable(post_reload):
            post_reload()


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "GlmLoopForConditionalGeneration",
        "vllm_iluvatar.models.glm_loop.multimodal:GlmLoopForConditionalGeneration",
    )
