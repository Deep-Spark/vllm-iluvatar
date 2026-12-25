# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The HunYuan team.
"""HY V4 VL composition for Iluvatar, ported from the day0 reference.

Corresponds to: vllm/models/hy_v4/nvidia/vl_model.py (upstream #54160)

Target   : ``HYV4VLForConditionalGeneration`` -- the vision tower + ``HYV4ForCausalLM``
           composition named by the ``Hy4-FP4-testing`` checkpoint.
Why      : stage 2 of the HY4-VL bring-up. Stage 1 ran the text path only; this
           adds the vision tower, the multimodal processor and image/video
           embedding merge, reusing the already-validated text ``HYV4ForCausalLM``.
How      : faithful port of the upstream composition with these baseline deltas:

           * **No encoder CUDA graph.** ``SupportsEncoderCudaGraph`` and the
             ``HYV4VLEncoderCudaGraphMixin`` / ``vl_cudagraph.py`` are dropped; the
             vision tower runs eagerly. (Follow-up.)
           * **M-RoPE.** The model implements ``SupportsMRoPE``. Image/video pad
             tokens get ``(t, h, w)`` positions; text keeps three identical rows.
             ``attention.py`` packs the MLA q/k into the 2-D layout
             ``MRotaryEmbedding`` expects. All three-row inputs use this path;
             no device-value equality check selects a branch during capture.
           * **GPU normalisation.** This vLLM has no ``mm_device_do_normalize``
             switch, so the processor leaves pixels in the 0–255 range and
             ``input_norm`` applies the rescale/normalise affine on device
             (see ``mm_input_norm.py``).
           * **Vision tower is unquantized.** The entire ``vit.*`` tree is listed
             in ``modules_to_not_convert``, so the tower is built with
             ``quant_config=None``; and the language model's quant
             ``ignored_layers`` are re-prefixed with ``language_model.`` so the
             BF16 backbone is still skipped under the composite module path.
Scope    : image + video inputs for ``Hy4-FP4-testing``.
Remove   : when the Iluvatar baseline carries the upstream VL model.
"""

from collections.abc import Iterable
from typing import Annotated

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from .mm_input_norm import build_mm_input_norm
from .mm_preprocess import (
    HYV4VLDummyInputsBuilder,
    HYV4VLMultiModalProcessor,
    HYV4VLProcessingInfo,
)
from .model import HYV4ForCausalLM
from .processor import vision_token_count, vision_token_grid
from .vision import HYV4VisionTransformer


class HYV4VLImagePixelInputs(TensorSchema):
    """Flattened image patches and per-image [T, H, W] grids."""

    pixel_values: Annotated[torch.Tensor, TensorShape("np", "cps")]
    image_grid_thw: Annotated[torch.Tensor, TensorShape("ni", 3)]


class HYV4VLVideoPixelInputs(TensorSchema):
    """Flattened video patches and per-video [T, H, W] grids."""

    pixel_values_videos: Annotated[torch.Tensor, TensorShape("np", "cps")]
    video_grid_thw: Annotated[torch.Tensor, TensorShape("nv", 3)]


@MULTIMODAL_REGISTRY.register_processor(
    HYV4VLMultiModalProcessor,
    info=HYV4VLProcessingInfo,
    dummy_inputs=HYV4VLDummyInputsBuilder,
)
class HYV4VLForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsMRoPE,
):
    """Iluvatar HYV4 VL composition over the existing HYV4 text model."""

    packed_modules_mapping = {
        **HYV4ForCausalLM.packed_modules_mapping,
        "qkv": ["q_proj", "k_proj", "v_proj"],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "vit.vit.": "visual.",
            "vit.": "visual.",
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
        },
        orig_to_new_substr={
            "self_attn.query_layernorm": "self_attn.q_norm",
            "self_attn.key_layernorm": "self_attn.k_norm",
            "mlp.gate.wg": "mlp.gate",
        },
    )

    def get_model_state_cls(self):
        from vllm.utils.platform_utils import is_uva_available
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        from vllm_iluvatar.ilu_util.arch import is_ivcore11

        if (
            self.model_config.uses_mrope
            and getattr(self.model_config.hf_text_config, "model_type", None) == "hy_v4"
            and is_ivcore11()
            and is_uva_available()
        ):
            from .model_state import HYV4VLModelState

            return HYV4VLModelState
        return DefaultModelState

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str:
        if modality in ("image", "video"):
            return f"<{modality}>"
        raise ValueError(f"Unsupported HYV4 VL modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.model_config = vllm_config.model_config
        self.config = vllm_config.model_config.hf_config
        self.multimodal_config = vllm_config.model_config.get_multimodal_config()
        enabled = any(
            self.multimodal_config.get_limit_per_prompt(m) for m in ("image", "video")
        )
        # The entire vision tower is BF16 (listed in modules_to_not_convert), so
        # it is built unquantized. The language model's quant config, however,
        # lists the BF16 backbone under its *checkpoint* names (``model.*`` /
        # ``lm_head``). Under this composite module the backbone lives at
        # ``language_model.model.*`` / ``language_model.lm_head``, so re-prefix
        # the quant ``ignored_layers`` (full-match skip) before building it.
        self._reprefix_language_model_ignored_layers(vllm_config.quant_config)
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = None
            if enabled:
                self.visual = HYV4VisionTransformer(
                    self.config.vision_config,
                    quant_config=None,
                    prefix=maybe_prefix(prefix, "visual"),
                    input_norm=build_mm_input_norm(vllm_config.model_config),
                )
        with self._mark_language_model(vllm_config):
            self.language_model = self._build_language_model(vllm_config, prefix)
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _build_language_model(self, vllm_config, prefix):
        return init_vllm_registered_model(
            vllm_config=vllm_config,
            hf_config=self.config.text_config,
            architectures=["HYV4ForCausalLM"],
            prefix=maybe_prefix(prefix, "language_model"),
        )

    @staticmethod
    def _reprefix_language_model_ignored_layers(quant_config) -> None:
        if quant_config is None:
            return
        ignored = getattr(quant_config, "ignored_layers", None)
        if not ignored:
            return
        existing = set(ignored)
        extra = [
            f"language_model.{name}"
            for name in ignored
            if f"language_model.{name}" not in existing
        ]
        if extra:
            quant_config.ignored_layers = list(ignored) + extra

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> HYV4VLImagePixelInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        if pixel_values is None:
            return None
        if isinstance(pixel_values, list):
            pixel_values = torch.cat(
                [item.reshape(-1, item.shape[-1]) for item in pixel_values]
            )
        elif isinstance(pixel_values, torch.Tensor) and pixel_values.ndim > 0:
            pixel_values = pixel_values.reshape(-1, pixel_values.shape[-1])
        grid = kwargs.pop("image_grid_thw", None)
        if isinstance(grid, list):
            grid = torch.stack(grid)
        if isinstance(grid, torch.Tensor) and grid.ndim > 0:
            grid = grid.reshape(-1, grid.shape[-1])
        config = self.config.vision_config
        return HYV4VLImagePixelInputs(
            pixel_values=pixel_values,
            image_grid_thw=grid,
            resolve_bindings={"cps": config.num_channels * config.patch_size**2},
        )

    def _parse_and_validate_video_input(
        self, **kwargs: object
    ) -> HYV4VLVideoPixelInputs | None:
        pixel_values = kwargs.pop("pixel_values_videos", None)
        if pixel_values is None:
            return None
        if isinstance(pixel_values, list):
            pixel_values = torch.cat(
                [item.reshape(-1, item.shape[-1]) for item in pixel_values]
            )
        elif isinstance(pixel_values, torch.Tensor) and pixel_values.ndim > 0:
            pixel_values = pixel_values.reshape(-1, pixel_values.shape[-1])
        grid = kwargs.pop("video_grid_thw", None)
        if isinstance(grid, list):
            grid = torch.stack(grid)
        if isinstance(grid, torch.Tensor) and grid.ndim > 0:
            grid = grid.reshape(-1, grid.shape[-1])
        config = self.config.vision_config
        return HYV4VLVideoPixelInputs(
            pixel_values_videos=pixel_values,
            video_grid_thw=grid,
            resolve_bindings={"cps": config.num_channels * config.patch_size**2},
        )

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        if (
            kwargs.get("image_embeds") is not None
            or kwargs.get("video_embeds") is not None
        ):
            raise ValueError("HYV4 VL does not support precomputed visual embeddings")
        outputs = []
        parsers = {
            "pixel_values": ("image", self._parse_and_validate_image_input),
            "pixel_values_videos": ("video", self._parse_and_validate_video_input),
        }
        for key, value in kwargs.items():
            if key not in parsers or value is None:
                continue
            modality, parse_input = parsers[key]
            if self.visual is None:
                raise ValueError(
                    "HYV4 visual inputs are disabled by limit_mm_per_prompt"
                )
            mm_input = parse_input(**kwargs)
            assert mm_input is not None
            grids = mm_input[f"{modality}_grid_thw"].tolist()
            counts = [
                vision_token_count(g, self.config.vision_config, modality)
                for g in grids
            ]
            embeds = self.visual(mm_input[key], grids)
            for embedding, count in zip(embeds, counts, strict=True):
                if embedding.shape != (count, self.config.text_config.hidden_size):
                    raise ValueError(
                        f"{modality} visual embeddings do not match token grid"
                    )
            outputs.extend(embeds)
        return tuple(outputs)

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(self, hidden_states):
        return self.language_model.compute_logits(hidden_states)

    def get_expert_mapping(self):
        return self.language_model.get_expert_mapping()

    def get_mm_mapping(self):
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="visual.perceive",
            tower_model=["visual.embeddings", "visual.layers"],
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=["visual."] if self.visual is None else None,
        )
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        """Build ``[3, num_tokens]`` T/H/W positions.

        Text tokens (and the image/video start and end markers) share one index
        across the three rows. Each visual pad span is a grid: row 0 stays at
        the temporal index, row 1 walks the row, row 2 walks the column. The
        next text token continues at ``start + max(rows, cols)``.
        """
        positions = torch.arange(len(input_tokens)).repeat(3, 1)
        if not input_tokens or not mm_features:
            return positions, 0
        tokens = torch.tensor(input_tokens, dtype=torch.long)
        data = MultiModalFeatureSpec.gather_kwargs(
            mm_features, {"image_grid_thw", "video_grid_thw"}
        )
        image_grids = [grid.tolist() for grid in data.get("image_grid_thw", [])]
        video_grids = [grid.tolist() for grid in data.get("video_grid_thw", [])]
        config = self.config
        vision = config.vision_config
        extra = int(bool(vision.cat_extra_token))
        starts = torch.where(tokens == config.image_start_token_id)[0].tolist()
        ends = torch.where(tokens == config.image_end_token_id)[0].tolist()
        if len(starts) != len(ends):
            raise ValueError("HYV4 image/frame start and end tokens must be paired")
        start_pos = start_index = mm_index = scan = 0
        image_index = video_index = -1
        inside_video = False
        while mm_index < len(starts):
            marker = starts[mm_index]
            pos = marker + 1 + extra
            while scan < marker:
                if input_tokens[scan] == config.video_start_token_id:
                    inside_video = True
                elif input_tokens[scan] == config.video_end_token_id:
                    inside_video = False
                scan += 1
            is_video = inside_video or (
                image_index + 1 >= len(image_grids)
                and video_index + 1 < len(video_grids)
            )
            if start_pos < pos:
                positions[:, start_pos:pos] = (
                    torch.arange(pos - start_pos) + start_index
                )
                start_index += pos - start_pos
            if is_video:
                video_index += 1
                if video_index >= len(video_grids):
                    raise ValueError("Video placeholders do not match video_grid_thw")
                frames, rows, cols = vision_token_grid(
                    video_grids[video_index], vision, "video"
                )
            else:
                image_index += 1
                if image_index >= len(image_grids):
                    raise ValueError("Image placeholders do not match image_grid_thw")
                frames, rows, cols = vision_token_grid(
                    image_grids[image_index], vision, "image"
                )
            if mm_index + frames > len(starts) or mm_index + frames > len(ends):
                raise ValueError("Missing HYV4 image/frame boundary tokens")
            count = rows * cols
            for frame in range(frames):
                begin = starts[mm_index + frame] + 1 + extra
                end = begin + count
                pad_id = config.video_token_id if is_video else config.image_token_id
                if end + extra != ends[mm_index + frame] or not torch.all(
                    tokens[begin - extra : end + extra] == pad_id
                ):
                    raise ValueError(
                        "HYV4 visual placeholders do not match "
                        "frame boundaries and grid"
                    )
                positions[0, begin:end] = start_index
                positions[1, begin:end] = (
                    torch.arange(rows).repeat_interleave(cols) + start_index
                )
                positions[2, begin:end] = torch.arange(cols).repeat(rows) + start_index
                start_index += max(rows, cols)
                if is_video and frame + 1 < frames:
                    bridge_start = ends[mm_index + frame]
                    bridge_end = starts[mm_index + frame + 1] + 1
                    positions[:, bridge_start:bridge_end] = (
                        torch.arange(bridge_end - bridge_start) + start_index
                    )
                    start_index += bridge_end - bridge_start
            start_pos = ends[mm_index + frames - 1] if is_video else pos + count
            mm_index += frames
        if start_pos < len(input_tokens):
            positions[:, start_pos:] = (
                torch.arange(len(input_tokens) - start_pos) + start_index
            )
        if image_index + 1 != len(image_grids) or video_index + 1 != len(video_grids):
            raise ValueError("Unused HYV4 media grids after position construction")
        return positions, int(positions.max()) + 1 - len(input_tokens)
