# SPDX-License-Identifier: Apache-2.0
"""Generate parity data using the reference Transformers checkout."""

import copy
import sys

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.glm_loop.configuration_glm_loop import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    GlmLoopVisionConfig,
)
from transformers.models.glm_loop.modeling_glm_loop import (
    GlmLoopDecoderLayer,
    GlmLoopForConditionalGeneration,
    GlmLoopRotaryEmbedding,
)


def main(output_path):
    torch.manual_seed(4826)
    text = GlmLoopTextConfig(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        vocab_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=12,
        qk_rope_head_dim=8,
        qk_nope_head_dim=4,
        v_head_dim=4,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        index_n_heads=2,
        index_head_dim=16,
        index_topk=3,
        indexer_types=["full", "full", "shared", "full"],
        loop_prelude_layers=1,
        loop_layers=2,
        loop_cycles=2,
        loop_coda_layers=1,
        loop_swa_window=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [1, 2, 1],
        },
        max_position_embeddings=128,
        pad_token_id=0,
    )
    vision = GlmLoopVisionConfig(
        depth=2,
        hidden_size=32,
        num_heads=4,
        intermediate_size=48,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=32,
        projection_intermediate_size=48,
        image_size=8,
    )
    config = GlmLoopConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=50,
        video_token_id=51,
        image_start_token_id=52,
        image_end_token_id=53,
        video_start_token_id=54,
        video_end_token_id=55,
        vocab_size=64,
        pad_token_id=0,
    )
    model = GlmLoopForConditionalGeneration(config).eval()
    ids = torch.tensor([[3, 52, 50, 50, 53, 9, 10, 11]])
    grid = torch.tensor([[1, 2, 4]])
    pixel_values = torch.randn(8, 3 * 2 * 2 * 2)
    mm_ids = torch.where(ids == 50, 1, 0)
    positions, _ = model.model.get_rope_index(
        input_ids=ids,
        mm_token_type_ids=mm_ids,
        image_grid_thw=grid,
    )

    with torch.no_grad():
        inputs = dict(
            input_ids=ids,
            pixel_values=pixel_values,
            image_grid_thw=grid,
            mm_token_type_ids=mm_ids,
            position_ids=positions,
            use_cache=False,
        )
        hidden_states = model.model(**inputs).last_hidden_state
        target_logits = model(**inputs).logits
        vision_embeds = model.model.visual(pixel_values, grid_thw=grid).pooler_output
        vision_bf16 = copy.deepcopy(model.model.visual).bfloat16()
        vision_embeds_bf16 = vision_bf16(
            pixel_values.bfloat16(), grid_thw=grid
        ).pooler_output

        # Independent draft math from the vLLM reference: mask position 0,
        # normalize the two inputs, project, run one indexed decoder, and
        # normalize once before the vocabulary projection.
        draft_config = copy.deepcopy(text)
        draft_config.indexer_types[-1] = "full"
        layer = GlmLoopDecoderLayer(draft_config, layer_idx=3).eval()
        layer.load_state_dict(model.model.language_model.layers[3].state_dict())
        enorm = nn.Parameter(torch.rand(text.hidden_size) + 0.5)
        hnorm = nn.Parameter(torch.rand(text.hidden_size) + 0.5)
        final_norm = nn.Parameter(torch.rand(text.hidden_size) + 0.5)
        eh_proj = torch.randn(text.hidden_size, 2 * text.hidden_size) * 0.03
        draft_ids = ids.roll(-1, dims=-1)
        embed_tokens = model.model.language_model.embed_tokens
        embeddings = embed_tokens(draft_ids).masked_fill(
            positions[0, ..., None] == 0, 0
        )
        projected = F.linear(
            torch.cat(
                (
                    F.rms_norm(
                        embeddings, (text.hidden_size,), enorm, text.rms_norm_eps
                    ),
                    F.rms_norm(
                        hidden_states, (text.hidden_size,), hnorm, text.rms_norm_eps
                    ),
                ),
                dim=-1,
            ),
            eh_proj,
        )
        seq = torch.arange(ids.shape[1])
        mask = torch.zeros_like(seq[:, None] + seq, dtype=projected.dtype)
        mask.masked_fill_(seq[None, :] > seq[:, None], torch.finfo(projected.dtype).min)
        rotary = model.model.language_model.rotary_emb(projected, positions)
        draft_hidden, *_ = layer(
            projected, attention_mask=mask[None, None], position_embeddings=rotary
        )
        draft_hidden = F.rms_norm(
            draft_hidden, (text.hidden_size,), final_norm, text.rms_norm_eps
        )
        draft_logits = model.lm_head(draft_hidden)
        # Keep the BF16 test focused on arithmetic with fixed attention
        # membership. The FP32 fixture exercises sparse Top-K decisions.
        bf16 = copy.deepcopy(model).bfloat16()
        for target_layer in bf16.model.language_model.layers:
            if target_layer.self_attn.indexer is not None:
                target_layer.self_attn.indexer.index_topk = ids.shape[1]
        bf16_inputs = {**inputs, "pixel_values": pixel_values.bfloat16()}
        target_logits_bf16 = bf16(**bf16_inputs).logits
        hidden_bf16 = bf16.model(**bf16_inputs).last_hidden_state
        draft_embeddings = bf16.model.language_model.embed_tokens(
            draft_ids
        ).masked_fill(positions[0, ..., None] == 0, 0)
        draft_input = F.linear(
            torch.cat(
                (
                    F.rms_norm(
                        draft_embeddings,
                        (text.hidden_size,),
                        enorm.bfloat16(),
                        text.rms_norm_eps,
                    ),
                    F.rms_norm(
                        hidden_bf16,
                        (text.hidden_size,),
                        hnorm.bfloat16(),
                        text.rms_norm_eps,
                    ),
                ),
                dim=-1,
            ),
            eh_proj.bfloat16(),
        )
        draft_layer = copy.deepcopy(layer).bfloat16()
        draft_layer.self_attn.indexer.index_topk = ids.shape[1]
        draft_hidden_bf16, *_ = draft_layer(
            draft_input,
            attention_mask=mask.bfloat16()[None, None],
            position_embeddings=bf16.model.language_model.rotary_emb(
                draft_input, positions
            ),
        )
        draft_logits_bf16 = bf16.lm_head(
            F.rms_norm(
                draft_hidden_bf16,
                (text.hidden_size,),
                final_norm.bfloat16(),
                text.rms_norm_eps,
            )
        )
        draft_weights = {
            f"model.language_model.layers.4.{name}": weight
            for name, weight in layer.state_dict().items()
        }
        for name, weight in (
            ("eh_proj.weight", eh_proj),
            ("enorm.weight", enorm),
            ("hnorm.weight", hnorm),
            ("shared_head.norm.weight", final_norm),
        ):
            draft_weights[f"model.language_model.layers.4.{name}"] = weight

        real_text = GlmLoopTextConfig(
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 8_000_000.0,
                "mrope_section": [8, 12, 12],
            }
        )
        real_positions = torch.tensor([[17, 23, 42], [7, 5, 13], [11, 2, 19]])[:, None]
        cos, sin = GlmLoopRotaryEmbedding(real_text)(torch.zeros(1), real_positions)

    torch.save(
        dict(
            config=config.to_dict(),
            weights=model.state_dict(),
            draft_weights=draft_weights,
            ids=ids[0],
            positions=positions[:, 0],
            grid=grid,
            pixel_values=pixel_values,
            target_logits=target_logits[0],
            target_logits_bf16=target_logits_bf16[0],
            hidden_states=hidden_states[0],
            vision_embeds=vision_embeds,
            vision_embeds_bf16=vision_embeds_bf16,
            draft_ids=draft_ids[0],
            draft_logits=draft_logits[0],
            draft_logits_bf16=draft_logits_bf16[0],
            real_positions=real_positions[:, 0],
            cos=cos[0],
            sin=sin[0],
        ),
        output_path,
    )


if __name__ == "__main__":
    main(sys.argv[1])
