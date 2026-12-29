# SPDX-License-Identifier: Apache-2.0
"""MTP draft model for GLM-5.2 on the official ZhipuAI FP8 weights.

Thin subclasses of the W4A8 chain in :mod:`.mtp`, mirroring how
:mod:`.fp8_model` relates to :mod:`.model`. The draft-specific differences are:

* ``mtp_block`` is an :class:`IluGlmMoeDsaFp8DecoderLayer`, so the draft runs
  the same FP8 attention (absorbed up-proj, no INT8 norm+quant fusion) as
  the target. Everything else about the draft -- the standard DeepSeek MTP
  layout, ``index_share_for_mtp_iteration`` via ``set_skip_topk`` /
  ``compact_topk_indices``, the ``lm_head`` / ``embed_tokens`` ties -- is
  inherited unchanged.

* ``indexer.wk`` is block-FP8 in this checkpoint (including the MTP layer's own
  indexer) while its fusion partner ``weights_proj`` is BF16, so the weight
  stream is folded to BF16 before the loader sees it, exactly as the target
  does.

* Optional draft-only per-channel FP8 LM head reduces speculative head weight
  traffic. Conversion runs after loading, and execution reuses the existing
  FP8 Linear method. Target and tied source weights remain unchanged.

Two things that *look* like they need overriding and do not:

* ``eh_proj`` is BF16 here (the W4A8 converter quantised it to INT8). No change
  needed: the checkpoint lists ``model.layers.78.eh_proj`` in
  ``modules_to_not_convert``, so ``IluFp8Config`` hands it an
  ``UnquantizedLinearMethod`` and the ``quant_config``-bound ``ReplicatedLinear``
  loads a plain BF16 weight. Same for ``mlp.gate`` and the norms.

* The MTP layer index (78) is past the end of ``indexer_types`` (78 entries,
  layers 0-77), but ``IluGlmMoeDsaMLAAttention`` already forces
  ``skip_topk=False`` for ``layer_id >= num_hidden_layers``, so the draft builds
  its own ``full`` indexer -- which is what the checkpoint ships for layer 78.

Registered as ``IluGlmMoeDsaFp8MTPModel``. It needs its own arch name rather
than overriding the community one: for ``glm_moe_dsa`` the community router
rewrites the draft to the *generic* ``DeepSeekMTPModel``, which real DeepSeek
checkpoints also use, so overriding it would hijack them. See
``vllm_iluvatar.config.speculative._ILU_MTP_ARCH_MAP``.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable

import ixformer.inference.functions as ixf_ops
import torch
import vllm.envs as envs
from vllm.logger import init_logger

from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import IluFp8Config
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.linear.native_to_fp8 import (
    IluFp8PerChannelOnlineLinearMethod,
)
from vllm_iluvatar.models.glm_moe_dsa.fp8_model import (
    IluGlmMoeDsaFp8DecoderLayer,
    dequant_indexer_wk,
)
from vllm_iluvatar.models.glm_moe_dsa.mtp import (
    IluGlmMoeDsaMTP,
    IluGlmMoeDsaMultiTokenPredictor,
    IluGlmMoeDsaMultiTokenPredictorLayer,
)

logger = init_logger(__name__)


class _Fp8DraftLMHeadProxy:
    """Loaded draft runtime weights; the original tied head is never mutated.

    A plain proxy keeps these derived weights out of the checkpoint/module
    loading pass. LogitsProcessor consumes its TP metadata and Linear method.
    """

    def __init__(self, head: torch.nn.Module, quant_config: IluFp8Config) -> None:
        self.tp_size = head.tp_size
        self.shard_indices = head.shard_indices
        self.output_size_per_partition, self.input_size_per_partition = (
            head.weight.shape
        )
        self.weight, scale = ixf_ops.fp8_per_token_dynamic_scaled(head.weight.detach())
        self.weight_scale = scale.reshape(-1)
        # The unsharded GLM vocabulary favors GEMM at the draft batch size;
        # retain the ordinary Linear selection for smaller TP shards.
        self._can_use_gemm = self.tp_size > 1
        method_config = copy.copy(quant_config)
        method_config.weight_block_size = None
        method_config.gemm_format = "TN"
        self.quant_method = IluFp8PerChannelOnlineLinearMethod(method_config)

    @torch.inference_mode()
    def refresh(self, head: torch.nn.Module) -> None:
        """Keep the controller's head identity and captured tensor addresses."""
        if (
            head.weight.shape != self.weight.shape
            or head.weight.device != self.weight.device
            or head.tp_size != self.tp_size
            or head.shard_indices != self.shard_indices
        ):
            raise ValueError("FP8 MTP head layout changed during weight reload")
        weight, scale = ixf_ops.fp8_per_token_dynamic_scaled(head.weight.detach())
        self.weight.copy_(weight)
        self.weight_scale.copy_(scale.reshape(-1))


_W4A8_LM_HEAD_VALID_GROUP_SIZES = (0, 128, 256, 320, 512)
_W4A8_LM_HEAD_MSE_CLIP_RATIOS = (0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00)
_W4A8_LM_HEAD_MAX_CACHED_M = 4096


def _quantize_draft_lm_head_w4a8(
    weight: torch.Tensor,
    group_size: int,
    chunk_rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16 ``[N, K]`` head weight to ixmm W4A8 NN layout.

    Quantizes and preswizzles in ``chunk_rows``-wide N slices (multiple of 512)
    on GPU so peak temporary VRAM stays under ~250 MiB instead of expanding the
    entire ``[1, K, N]`` matrix to ``int64`` at once.
    """
    from ixmm.gemm.i4_i8_fp16 import preswizzle_w4a8_weight

    n, k = weight.shape
    device = weight.device
    packed_weight = torch.empty((1, k, n // 2), dtype=torch.int8, device=device)
    effective_gs = group_size if group_size > 0 else k
    num_groups = k // effective_gs
    if group_size > 0:
        scales = torch.empty((n, num_groups), dtype=torch.float32, device=device)
    else:
        scales = torch.empty((n,), dtype=torch.float32, device=device)

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        c = end - start
        chunk = weight[start:end].float()
        chunk_g = chunk.view(c, num_groups, effective_gs)
        amax = chunk_g.abs().amax(dim=2, keepdim=True)
        best_err = torch.full((c, num_groups), float("inf"), device=device)
        best_scale = (amax / 7.0).clamp(min=1e-8).squeeze(-1)
        for ratio in _W4A8_LM_HEAD_MSE_CLIP_RATIOS:
            s = (amax * ratio / 7.0).clamp(min=1e-8)
            q = torch.round(chunk_g / s).clamp(-8, 7)
            err = ((q * s - chunk_g) ** 2).mean(dim=2)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, s.squeeze(-1), best_scale)
        scales[start:end] = best_scale if group_size > 0 else best_scale.squeeze(-1)
        q_chunk = (
            torch.round(chunk_g / best_scale.unsqueeze(-1))
            .clamp(-8, 7)
            .to(torch.int8)
            .view(c, k)
        )

        q_kn = q_chunk.transpose(0, 1).unsqueeze(0).contiguous()
        del chunk, q_chunk
        packed_weight[:, :, start // 2 : end // 2] = preswizzle_w4a8_weight(
            q_kn, panel_n=0
        )
        del q_kn

    if group_size > 0:
        weight_scale = scales.transpose(0, 1).unsqueeze(0).contiguous()
    else:
        weight_scale = scales.unsqueeze(0).contiguous()
    return packed_weight, weight_scale


class _W4A8DraftLMHeadLinearMethod:
    """CUDA-graph-safe W4A8 INT4xINT8 linear method for draft-only LM head."""

    def __init__(self) -> None:
        from ixmm.gemm.i4_i8_fp16 import gemm_i4_i8_fp16_graph_group_v3

        self._gemm = gemm_i4_i8_fp16_graph_group_v3

    def apply(
        self,
        layer: _W4A8DraftLMHeadProxy,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        k = x.shape[-1]
        n = layer.output_size_per_partition
        x_2d = x.reshape(-1, k).contiguous()
        m = x_2d.shape[0]
        if m == 0:
            return torch.empty((*orig_shape, n), dtype=x.dtype, device=x.device)

        x_q, x_s = ixf_ops.scaled_int8_quant(x_2d)
        x_s = x_s.reshape(-1)
        if m < layer._group_layout_table.shape[0]:
            group_layout = layer._group_layout_table[m : m + 1]
        else:
            group_layout = torch.tensor([[0, m]], dtype=torch.int32, device=x.device)

        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        bias_2d = bias.unsqueeze(0) if (bias is not None and bias.ndim == 1) else bias
        self._gemm(
            x_q,
            layer.weight,
            x_s,
            layer.weight_scale,
            group_layout,
            out,
            bias=bias_2d,
            group_size=layer.group_size,
        )
        return out.reshape(*orig_shape, n)


class _W4A8DraftLMHeadProxy:
    """Draft-only W4A8 LM head proxy; the original tied head is never mutated."""

    def __init__(self, head: torch.nn.Module, group_size: int) -> None:
        self.tp_size = head.tp_size
        self.shard_indices = head.shard_indices
        self.output_size_per_partition, self.input_size_per_partition = (
            head.weight.shape
        )
        self.group_size = group_size
        self.weight, self.weight_scale = _quantize_draft_lm_head_w4a8(
            head.weight.data, group_size=group_size
        )
        device = head.weight.device
        starts = torch.zeros(
            _W4A8_LM_HEAD_MAX_CACHED_M + 1, dtype=torch.int32, device=device
        )
        ends = torch.arange(
            _W4A8_LM_HEAD_MAX_CACHED_M + 1, dtype=torch.int32, device=device
        )
        self._group_layout_table = torch.stack((starts, ends), dim=1).contiguous()
        self.quant_method = _W4A8DraftLMHeadLinearMethod()

    @torch.inference_mode()
    def refresh(self, head: torch.nn.Module) -> None:
        """Keep the controller's head identity and captured tensor addresses."""
        if (
            head.weight.shape
            != (self.output_size_per_partition, self.input_size_per_partition)
            or head.weight.device != self.weight.device
            or head.tp_size != self.tp_size
            or head.shard_indices != self.shard_indices
        ):
            raise ValueError("W4A8 MTP head layout changed during weight reload")
        weight, weight_scale = _quantize_draft_lm_head_w4a8(
            head.weight.detach(), group_size=self.group_size
        )
        self.weight.copy_(weight)
        self.weight_scale.copy_(weight_scale)


class IluGlmMoeDsaFp8MultiTokenPredictorLayer(IluGlmMoeDsaMultiTokenPredictorLayer):
    decoder_layer_cls = IluGlmMoeDsaFp8DecoderLayer
    _fp8_head_proxy: _Fp8DraftLMHeadProxy | _W4A8DraftLMHeadProxy | None = None
    _fp8_eh_weight: tuple[torch.Tensor, torch.Tensor] | None = None

    def _refresh_eh_weight(
        self, projection: torch.nn.Module, incompatible_keys=None
    ) -> None:
        from vllm_iluvatar.model_executor.layers.utils import _quant_weight_per_channel

        # Keep the checkpoint parameter registered. Graph replay reads both
        # derived tensors by address, including after a state_dict reload.
        if self._fp8_eh_weight is None:
            self._fp8_eh_weight = _quant_weight_per_channel(projection.weight)
            projection.register_load_state_dict_post_hook(self._refresh_eh_weight)
        else:
            fp8, scale = self._fp8_eh_weight
            _quant_weight_per_channel(projection.weight, fp8=fp8, scale=scale)

    def _project_eh(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_eh_weight is None:
            return super()._project_eh(x)
        from vllm_iluvatar.model_executor.layers.utils import _run_fp8_gemm_2d

        return _run_fp8_gemm_2d(x, *self._fp8_eh_weight, None)


class IluGlmMoeDsaFp8MultiTokenPredictor(IluGlmMoeDsaMultiTokenPredictor):
    predictor_layer_cls = IluGlmMoeDsaFp8MultiTokenPredictorLayer

    def get_head_inputs(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> tuple[
        torch.nn.Module | _Fp8DraftLMHeadProxy | _W4A8DraftLMHeadProxy,
        torch.Tensor,
    ]:
        """Use the same head and final normalization for logits and greedy drafts."""
        layer_idx = self.mtp_start_layer_idx + spec_step_idx % self.num_mtp_layers
        layer = self.layers[str(layer_idx)]
        proxy = layer._fp8_head_proxy
        if proxy is not None and self.logits_processor.head_dtype in (
            None,
            hidden_states.dtype,
        ):
            head = proxy
        else:
            head = layer.shared_head.head
        return head, layer.logits_hidden(hidden_states)

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
        return self.logits_processor(
            *self.get_head_inputs(hidden_states, spec_step_idx)
        )


class IluGlmMoeDsaFp8MTP(IluGlmMoeDsaMTP):
    """Top-level GLM-5.2 FP8 MTP draft (``IluGlmMoeDsaFp8MTPModel``)."""

    predictor_cls = IluGlmMoeDsaFp8MultiTokenPredictor

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Opt-in greedy MTP selection via vLLM's use_local_argmax_reduction."""
        return self.model.logits_processor.get_top_tokens(
            *self.model.get_head_inputs(hidden_states)
        )

    def get_dp_vocab_fp8_head(self) -> _Fp8DraftLMHeadProxy | None:
        """Return a single FP8 head used on every autoregressive draft step."""
        if (
            self.model.num_mtp_layers != 1
            or self.model.logits_processor.head_dtype not in (None, torch.bfloat16)
        ):
            return None
        layer = self.model.layers[str(self.model.mtp_start_layer_idx)]
        proxy = layer._fp8_head_proxy
        return proxy if isinstance(proxy, _Fp8DraftLMHeadProxy) else None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # The draft loader is handed the whole checkpoint and filters by spec
        # layer, so this also walks the 78 target-layer ``wk`` tensors it will
        # then discard. They are small and the fold is a couple of CPU ops
        # each; keeping one shared implementation is worth more than skipping
        # them.
        loaded = super().load_weights(dequant_indexer_wk(weights))
        if any(name.endswith(".shared_head.head.weight") for name in loaded):
            self.refresh_fp8_draft_heads(allow_meta=True)
        if envs.VLLM_ILU_GLM_MTP_FP8_EH_PROJ and is_ivcore30():
            from vllm_iluvatar.model_executor.layers.utils import (
                _has_native_fp8_gemm_backends,
            )

            if _has_native_fp8_gemm_backends():
                for layer in self.model.layers.values():
                    eh = getattr(layer, "eh_proj", None)
                    w = getattr(eh, "weight", None)
                    if (
                        w is not None
                        and w.is_cuda
                        and w.dtype in (torch.bfloat16, torch.float16)
                        and w.ndim == 2
                        and w.shape[0] % 32 == 0
                        and w.shape[1] % 64 == 0
                        and getattr(eh, "bias", None) is None
                    ):
                        layer._refresh_eh_weight(eh)
                        logger.info_once(
                            "GLM FP8 MTP: built draft-only FP8 eh_proj %s",
                            tuple(w.shape),
                        )
        return loaded

    @torch.inference_mode()
    def refresh_fp8_draft_heads(self, *, allow_meta: bool = False) -> None:
        """Requantize after a checkpoint load or a finalized weight transfer."""
        use_w4a8 = envs.VLLM_ILU_GLM_MTP_W4A8_LM_HEAD and is_ivcore30()
        use_fp8 = (
            envs.VLLM_ILU_GLM_MTP_FP8_LM_HEAD
            and is_ivcore30()
            and self.quant_config is not None
        )
        enabled = use_w4a8 or use_fp8
        w4a8_gs = envs.VLLM_ILU_GLM_MTP_W4A8_LM_HEAD_GROUP_SIZE
        for layer in self.model.layers.values():
            if not enabled and layer._fp8_head_proxy is None:
                continue
            head = layer.shared_head.head
            weight = getattr(head, "weight", None)
            # Layerwise transfer temporarily holds parameters on meta. The
            # worker refreshes all heads after the final chunk is materialized.
            if weight is not None and weight.device.type == "meta":
                if allow_meta:
                    continue
                raise ValueError("FP8 MTP head was not materialized after transfer")
            supported = (
                enabled
                and weight is not None
                and weight.is_cuda
                and weight.dtype in (torch.bfloat16, torch.float16)
                and weight.ndim == 2
                and weight.shape[0] % 32 == 0
                and weight.shape[1] % 64 == 0
            )
            if layer._fp8_head_proxy is not None:
                proxy_enabled = (
                    use_w4a8
                    if isinstance(layer._fp8_head_proxy, _W4A8DraftLMHeadProxy)
                    else use_fp8
                )
                if not supported or not proxy_enabled:
                    raise ValueError("Cannot disable the active FP8 MTP head on reload")
                layer._fp8_head_proxy.refresh(head)
            elif supported:
                if use_w4a8:
                    if w4a8_gs in _W4A8_LM_HEAD_VALID_GROUP_SIZES and (
                        w4a8_gs == 0 or weight.shape[1] % w4a8_gs == 0
                    ):
                        try:
                            layer._fp8_head_proxy = _W4A8DraftLMHeadProxy(
                                head, group_size=w4a8_gs
                            )
                            logger.info_once(
                                "GLM FP8 MTP: built draft-only W4A8 lm_head %s "
                                "(group_size=%d) using ixmm W4A8 v3",
                                tuple(weight.shape),
                                w4a8_gs,
                            )
                            continue
                        except (
                            ImportError,
                            AttributeError,
                            OSError,
                            RuntimeError,
                            ValueError,
                        ) as exc:
                            logger.warning_once(
                                "GLM FP8 MTP: failed to build W4A8 draft lm_head "
                                "(%s); falling back",
                                exc,
                            )
                    else:
                        logger.warning_once(
                            "GLM FP8 MTP: unsupported W4A8 draft lm_head "
                            "group_size=%d for shape=%s; falling back",
                            w4a8_gs,
                            tuple(weight.shape),
                        )
                if use_fp8:
                    layer._fp8_head_proxy = _Fp8DraftLMHeadProxy(
                        head, self.quant_config
                    )
                    logger.info_once(
                        "GLM FP8 MTP: built draft-only FP8 lm_head %s using FP8 Linear",
                        tuple(weight.shape),
                    )
