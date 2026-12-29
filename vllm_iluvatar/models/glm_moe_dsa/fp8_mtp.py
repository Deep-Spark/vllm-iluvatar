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
from typing import TYPE_CHECKING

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
from vllm_iluvatar.models.glm_moe_dsa.perf import config as perf_config

if TYPE_CHECKING:
    from .perf.projections import W4A8HeadProxy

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


class IluGlmMoeDsaFp8MultiTokenPredictorLayer(IluGlmMoeDsaMultiTokenPredictorLayer):
    decoder_layer_cls = IluGlmMoeDsaFp8DecoderLayer
    _fp8_head_proxy: _Fp8DraftLMHeadProxy | W4A8HeadProxy | None = None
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
    ) -> tuple[torch.nn.Module | _Fp8DraftLMHeadProxy, torch.Tensor]:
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
        enabled = envs.VLLM_ILU_GLM_MTP_FP8_LM_HEAD and is_ivcore30()
        use_w4 = perf_config.enabled() and perf_config.draft_w4()
        for layer in self.model.layers.values():
            if not use_w4 and hasattr(layer, "_w4_head_policy"):
                raise ValueError(
                    "Changing the MTP head configuration requires recapture"
                )
            if not enabled and not use_w4 and layer._fp8_head_proxy is None:
                continue
            head = layer.shared_head.head
            weight = getattr(head, "weight", None)
            # Layerwise transfer temporarily holds parameters on meta. The
            # worker refreshes all heads after the final chunk is materialized.
            if weight is not None and weight.device.type == "meta":
                if allow_meta:
                    continue
                raise ValueError("FP8 MTP head was not materialized after transfer")
            if use_w4 and weight is not None:
                from .perf.projections import refresh_draft

                refresh_draft(layer, head, self.quant_config, enabled)
                continue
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
                if not supported:
                    raise ValueError("Cannot disable the active FP8 MTP head on reload")
                layer._fp8_head_proxy.refresh(head)
            elif supported:
                layer._fp8_head_proxy = _Fp8DraftLMHeadProxy(head, self.quant_config)
                logger.info_once(
                    "GLM FP8 MTP: built draft-only FP8 lm_head %s using FP8 Linear",
                    tuple(weight.shape),
                )
