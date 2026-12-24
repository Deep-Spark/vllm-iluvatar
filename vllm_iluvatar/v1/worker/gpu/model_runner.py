# SPDX-License-Identifier: Apache-2.0
"""Corresponds to: vllm/v1/worker/gpu/model_runner.py

Iluvatar GPU model runner customizations:

* ``IluvatarGPUModelRunner`` allocates and binds ILU int8 KV buffers during
  initialization and clears them at shutdown. Before restoring the original
  V2 runner, the worker registers the per-block views for copy-on-write.

The V2 PP + MTP draft-token relay that previously lived here (runner init /
``update_pp_decode_requests`` / ``sample_tokens`` wrappers wired by
``patch_v2_pp_mtp.py``) has been retired: upstream vLLM now carries equivalent
V2 PP + MTP support (``PPHandler.receive``/``broadcast``/``broadcast_drafts``
and ``GPUModelRunner.update_pp_decode_requests``/``sample_tokens``), so the
Iluvatar plugin no longer overrides those paths.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from functools import wraps
from typing import Any

import torch
import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.aux_output_connector.worker import get_aux_output_connector
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.v1.hisparse.binding import init_hisparse_kv_cache
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayout,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.block_table import get_block_table_width
from vllm.v1.worker.cp_utils import check_attention_cp_compatibility
from vllm.v1.worker.gpu import pcp_manager as pcp
from vllm.v1.worker.gpu.attn_utils import (
    FastPrefillHelper,
    get_shared_kv_cache_layers,
    init_attn_backend,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    ModelCudaGraphManager,
    has_compiled_submodule,
)
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR, get_kv_connector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    maybe_create_adaptive_verification_manager,
    resolve_adaptive_cudagraph_mode,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_max_chunk_logits
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.ubatch_utils import maybe_build_ubatch_runner
from vllm.v1.worker.utils import (
    allocate_kv_cache,
    bind_kv_cache_to_layers,
)

logger = init_logger(__name__)

# Iluvatar GPU model runner customizations.
#
# ``IluvatarGPUModelRunner(GPUModelRunner)`` -- subclass overriding KV init
# (optional int8 scale caches). Swapped in by
# ``IluWorker._try_replace_model_runner_class`` for quant KV runs only.
# See vllm_iluvatar/v1/worker/gpu_worker.py.


def warmup_topp_split_kernels(runner: GPUModelRunner) -> None:
    if (
        not getattr(runner, "is_last_pp_rank", False)
        or getattr(runner, "is_pooling_model", False)
        or getattr(getattr(runner, "device", None), "type", None) != "cuda"
    ):
        return
    from vllm.triton_utils import HAS_TRITON

    if not HAS_TRITON:
        return
    import time

    from vllm.utils.platform_utils import num_compute_units
    from vllm.v1.sample.ops.topk_topp_triton import (
        _SPLIT_MAX_BATCH,
        _apply_topp_split,
        _topp_split_count,
    )

    t0 = time.perf_counter()
    device_index = runner.device.index
    num_sm = (
        num_compute_units(device_index)
        if device_index is not None
        else num_compute_units()
    )
    decode_query_len = getattr(
        runner, "decode_query_len", runner.num_speculative_steps + 1
    )
    max_bs = min(runner.max_num_reqs * decode_query_len, _SPLIT_MAX_BATCH)
    seen_splits: set[int] = set()
    warmup_pairs: list[tuple[int, int]] = []
    for bs in range(1, max_bs + 1):
        splits = _topp_split_count(bs, num_sm)
        if splits not in seen_splits:
            seen_splits.add(splits)
            warmup_pairs.append((bs, splits))
    if not warmup_pairs:
        return

    max_warmup_bs = max(bs for bs, _ in warmup_pairs)
    dummy_logits = torch.zeros(
        (max_warmup_bs, runner.vocab_size),
        dtype=torch.float32,
        device=runner.device,
    )
    dummy_p = torch.full(
        (max_warmup_bs,),
        0.95,
        dtype=torch.float32,
        device=runner.device,
    )
    for bs, _ in warmup_pairs:
        _apply_topp_split(
            dummy_logits[:bs],
            None,
            dummy_p[:bs],
            float("-inf"),
            num_sm,
        )
    torch.cuda.synchronize(runner.device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "Warmed up Triton top-p split kernels (HAS_K=False, vocab=%d, "
        "num_sm=%d, (batch_size, S)=%s) in %.2f ms",
        runner.vocab_size,
        num_sm,
        warmup_pairs,
        elapsed_ms,
    )


def _recover_int8_buf(kv_caches: dict[str, torch.Tensor], device: torch.device):
    """Recover the shared int8 backing buffer from any KV view's storage."""
    first_view = next(iter(kv_caches.values()))
    storage = first_view.untyped_storage()
    buf_int8 = torch.empty(0, dtype=torch.int8, device=device)
    buf_int8.set_(storage, 0, (storage.nbytes(),), (1,))
    return buf_int8


def allocate_kv_cache_scale(
    kv_caches: dict[str, torch.Tensor],
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: KVCacheLayout,
    kernel_block_sizes: list[int] | None = None,
    vllm_config: VllmConfig | None = None,
) -> dict[str, list[torch.Tensor | None]]:
    """Allocate scale buffers using the planner's per-layer ordering.

    Flash KINT8 and KVINT8 keep K in the KV buffer and allocate V and
    per-token K scales separately. Each entry holds [k_scale, v, v_scale].
    Only KVINT8 uses a calibrated static V scale.

    MLA INT8 uses contiguous float32 views into the shared buffer tail.
    Each tensor's scale_size covers all of its layers. Their offsets follow
    from the total tail size and the order of tensors and layers.
    """
    kv_scale_caches: dict[str, list[torch.Tensor | None]] = {}

    tensors = kv_cache_config.kv_cache_tensors
    if not tensors or not kv_caches:
        return kv_scale_caches

    num_blocks = kv_cache_config.num_blocks

    # Flash int8 (KINT8 / KVINT8): the V2 backing buffer holds K ONLY (dense
    # int8); V, K-scale (per-token), and -- for KVINT8 -- V-scale (static) are
    # allocated as SEPARATE dense buffers per layer here. Do NOT touch the
    # shared backing buffer. Non-flash-int8 tensors fall through to the
    # shared-carve logic below.
    flash_int8_tensors = [t for t in tensors if getattr(t, "is_flash_int8", False)]
    if flash_int8_tensors:
        import vllm.envs as _envs

        quant = _envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE
        # KINT8: V keeps the model dtype (bf16/fp16); no V-scale.
        # KVINT8: V is int8; plus a static per-head V-scale (float32).
        if quant == "KINT8":
            v_dtype = (
                vllm_config.model_config.dtype
                if vllm_config is not None
                else torch.bfloat16
            )
        else:  # KVINT8
            v_dtype = torch.int8
        for tensor in flash_int8_tensors:
            v_head_size = getattr(tensor, "v_head_size", 0) or 0
            # KVINT8: load the calibrated per-head V-scale from the file once per
            # tensor group. The file keys are "{layer_idx}" (or "mtp.{layer_idx}");
            # load_static_v_scales already slices per TP rank. Without this the
            # V-scale buffer stays all-zeros and the decode kernel dequantizes V
            # to 0, producing garbage output (layout LBHNC is already correct).
            v_scales_map: dict[str, torch.Tensor] | None = None
            if quant == "KVINT8":
                from vllm_iluvatar.v1.attention.ilu_static_quant import (
                    load_static_v_scales,
                )

                _first_view = kv_caches[next(iter(tensor.layers))]
                v_scales_map = load_static_v_scales(
                    num_kv_heads=_first_view.shape[1],
                    head_size=v_head_size,
                    device=device,
                )
            for layer_name in tensor.layers:
                kv_view = kv_caches[layer_name]
                _nb, _h, _bs = kv_view.shape[0], kv_view.shape[1], kv_view.shape[2]
                # K-scale: [num_blocks, H, block_size] float32 (one scale per
                # (block, head, token)); V: [num_blocks, H, block_size, v_head].
                # Both dense/contiguous -- the ILU int8 kernels require it.
                k_scale = torch.zeros(
                    (_nb, _h, _bs), dtype=torch.float32, device=device
                )
                v_buf = torch.zeros(
                    (_nb, _h, _bs, v_head_size), dtype=v_dtype, device=device
                )
                # KVINT8 static V-scale: [num_kv_heads, v_head_size] float32
                # (one per head, not per token), loaded from the calibration
                # file. None for KINT8.
                v_scale = None
                if quant == "KVINT8":
                    layer_idx = extract_layer_index(layer_name)
                    key = f"mtp.{layer_idx}" if "mtp" in layer_name else f"{layer_idx}"
                    # MTP draft layers are not in the calibrated scale file
                    # (keys are the base layers "0".."N"). Reuse the last base
                    # layer, matching the 0.27 KVINT8 fallback.
                    if key not in v_scales_map:
                        if "mtp" not in layer_name:
                            raise KeyError(
                                f"KVINT8 v_scale file has no entry for layer {key}"
                            )
                        base_layer_keys = [
                            scale_key
                            for scale_key in v_scales_map
                            if str(scale_key).isdecimal()
                        ]
                        if not base_layer_keys:
                            raise RuntimeError(
                                "No numeric base-layer key found in the KVINT8 V scale file"
                            )
                        fallback_idx = max(base_layer_keys, key=int)
                        logger.warning(
                            "[KVINT8] layer_idx=%s not in v_scale file, "
                            "fallback to layer_idx:%s",
                            key,
                            fallback_idx,
                        )
                        key = fallback_idx
                    v_scale = v_scales_map[key]
                    assert v_scale.shape == (_h, v_head_size), (
                        f"KVINT8 v_scale for {key}: shape {tuple(v_scale.shape)} "
                        f"!= ({_h}, {v_head_size})"
                    )
                # slot 0 = K-scale, slot 1 = V, slot 2 = V-scale (KVINT8 only).
                kv_scale_caches[layer_name] = [k_scale, v_buf, v_scale]

    non_flash_int8_tensors = [
        t for t in tensors if not getattr(t, "is_flash_int8", False)
    ]
    if not non_flash_int8_tensors:
        return kv_scale_caches

    tensors = non_flash_int8_tensors
    scale_sizes = [getattr(t, "scale_size", 0) or 0 for t in tensors]
    if sum(scale_sizes) == 0:
        return kv_scale_caches

    buf_int8 = _recover_int8_buf(kv_caches, device)

    if sum(scale_sizes) > 0:
        assert buf_int8.numel() % 4 == 0, (
            "ILU int8 scale: backing buffer size must be 4-byte aligned for "
            f"float32 scale views, got {buf_int8.numel()} bytes."
        )
    buf_f32 = buf_int8.view(torch.float32)

    # The contiguous tail contains one FP32 scale slice per MLA layer.
    sizes_set = {t.size for t in tensors}
    assert len(sizes_set) == 1
    total_size = sizes_set.pop()
    scale_total = sum(scale_sizes)
    scale_off = total_size - scale_total
    for tensor in tensors:
        s = getattr(tensor, "scale_size", 0) or 0
        num_layers = len(tensor.layers)
        scale_page, remainder = divmod(s, num_blocks * num_layers) if s else (0, 0)
        if remainder or scale_page % 4:
            raise ValueError("MLA scale pages must contain whole FP32 elements")
        for li, layer_name in enumerate(tensor.layers):
            sv: torch.Tensor | None = None
            if s:
                layer_off = scale_off + li * scale_page * num_blocks
                assert layer_off % 4 == 0, (
                    "ILU int8 scale: tail scale offset must be 4-byte "
                    f"aligned, got {layer_off}."
                )
                sv = torch.as_strided(
                    buf_f32,
                    (num_blocks, scale_page // 4),
                    (scale_page // 4, 1),
                    storage_offset=layer_off // 4,
                )
                # A manager page can span several kernel blocks. Match the KV
                # view's token count so the two MLA scales stay adjacent even
                # when a 128-token page is split into two 64-token blocks.
                kv_view = kv_caches[layer_name]
                kernel_blocks, block_size = kv_view.shape[0], kv_view.shape[2]
                scales_per_token, remainder = divmod(
                    sv.numel(), kernel_blocks * block_size
                )
                if remainder or not scales_per_token:
                    raise ValueError(
                        f"MLA scales do not cover all tokens in {layer_name}"
                    )
                sv = sv.view(kernel_blocks, block_size, scales_per_token)
            kv_scale_caches[layer_name] = [sv]
        scale_off += s

    return kv_scale_caches


def bind_kv_cache_scale(
    kv_scale_caches: dict[str, list[torch.Tensor | None]],
    forward_context: dict[str, Any],
    runner_kv_scale_caches: list[list[torch.Tensor | None]],
    num_attn_module: int,
) -> None:
    """Keep runner entries in KV layer order and bind the original views.

    Layers sharing KV storage must see the same scale list. Preserve entries
    without scales (e.g. [None] for Mamba) to keep hybrid layers aligned.
    """
    assert len(runner_kv_scale_caches) == 0

    index2name = defaultdict(list)
    for layer_name in kv_scale_caches:
        index2name[extract_layer_index(layer_name, num_attn_module)].append(layer_name)

    for layer_index in sorted(index2name.keys()):
        layer_names = index2name[layer_index]
        if len(layer_names) > 1:
            # Same multi-layer-in-one-block case as community bind_kv_cache
            # (e.g. encoder-decoder cross/self attention sharing an index).
            current_platform.check_runner_kv_caches_multi_layer()
        for layer_name in layer_names:
            runner_kv_scale_caches.append(kv_scale_caches[layer_name])

    for layer_name, kv_scale_cache in kv_scale_caches.items():
        forward_context[layer_name].kv_cache_scale = kv_scale_cache


def init_kv_cache(
    runner_kv_scale_caches: list[list[torch.Tensor | None]],
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    kernel_block_sizes: list[int],
    vllm_config: VllmConfig,
    kv_cache_allocation_context: AbstractContextManager | None = None,
    *,
    block_tables: BlockTables | None = None,
) -> dict[str, Any]:
    allocation_context = kv_cache_allocation_context or nullcontext()
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    with allocation_context:
        if vllm_config.attention_config.hisparse_config is not None:
            assert block_tables is not None
            kv_caches = init_hisparse_kv_cache(
                kv_cache_config,
                device,
                kernel_block_sizes,
                vllm_config,
                forward_context,
                block_tables,
            )
        else:
            kv_caches = allocate_kv_cache(
                kv_cache_config,
                device,
                layout,
                kernel_block_sizes,
            )
        kv_scale_caches = allocate_kv_cache_scale(
            kv_caches,
            kv_cache_config,
            device,
            layout,
            kernel_block_sizes,
            vllm_config=vllm_config,
        )

    for layer_name, target in get_shared_kv_cache_layers(vllm_config).items():
        kv_caches[layer_name] = kv_caches[target]
        if target in kv_scale_caches:
            kv_scale_caches[layer_name] = kv_scale_caches[target]

    num_attn_module = (
        2
        if vllm_config.model_config.hf_config.model_type
        in ("longcat_flash", "longcat_flash_ngram")
        else 1
    )
    bindable_caches = {
        name: cache for name, cache in kv_caches.items() if name in forward_context
    }
    bind_kv_cache_to_layers(
        bindable_caches,
        forward_context,
        num_attn_module,
        kv_cache_groups=kv_cache_config.kv_cache_groups,
    )
    bind_kv_cache_scale(
        kv_scale_caches, forward_context, runner_kv_scale_caches, num_attn_module
    )
    return kv_caches


class IluvatarGPUModelRunner(GPUModelRunner):
    # [ILU override] initialize_kv_cache
    # Delta: correct the upstream two-plane stride for ILU's three-plane KINT8
    # cache after delegating the common hybrid-layout handling to vLLM.
    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
    ) -> None:
        # GPUWorker finalizes the PD interleave before KV cache initialization.
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config

        block_table_max_model_len = self.max_model_len
        if self.is_encoder_decoder:
            # Cross-attention block tables need to index encoder tokens, which
            # can exceed the decoder's max_model_len.
            block_table_max_model_len = max(
                block_table_max_model_len,
                self.scheduler_config.max_num_encoder_input_tokens,
                getattr(self.model_config.hf_config, "max_source_positions", 0),
            )

        block_sizes = []
        max_num_blocks_per_group = []
        slot_mapping_enabled = []
        dcp_sharded = []
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            spec = kv_cache_group.kv_cache_spec
            block_sizes.append(spec.block_size)
            layer_spec = (
                spec.first_spec if isinstance(spec, UniformTypeKVCacheSpecs) else spec
            )
            slot_mapping_enabled.append(layer_spec.uses_slot_mapping)
            dcp_sharded.append(spec.dcp_sharded)
            # Let each cache type account for CP. Attention KV is DCP-sharded,
            # while Mamba/GDN recurrent state is replicated across DCP ranks.
            max_num_blocks = spec.max_num_blocks_per_req(
                self.vllm_config, block_table_max_model_len
            )
            # Preserve each cache type's alignment requirements after applying
            # its topology-aware block-table width.
            max_num_blocks = get_block_table_width(
                max_num_blocks,
                spec.block_size,
                token_alignment=spec.block_table_token_alignment,
            )
            max_num_blocks_per_group.append(max_num_blocks)

        target_attn_layer_names = None
        if isinstance(self.speculator, DraftModelSpeculator):
            # Adaptive verification validates target attention separately.
            target_attn_layer_names = {
                layer_name
                for group in self.kv_cache_config.kv_cache_groups
                for layer_name in group.layer_names
            } - self.speculator.draft_attn_layer_names
        draft_attn_layer_names = None
        if isinstance(self.speculator, DraftModelSpeculator):
            draft_attn_layer_names = self.speculator.draft_attn_layer_names
        # Metadata builders select attention kernels that need JIT warmup.
        with self.jit_warmup_registry.activate():
            (
                self.attn_groups,
                attn_cg_support,
                self.kernel_block_sizes,
            ) = init_attn_backend(
                self.kv_cache_config,
                self.vllm_config,
                self.device,
                draft_layer_names=draft_attn_layer_names,
            )
        additional_attn_cg_support = self.model_state.get_additional_cg_support()
        attn_cg_support = attn_cg_support.narrow(*additional_attn_cg_support)
        # The speculator clears the flag at load time when the checkpoint has
        # no confidence head, so it holds the effective value.
        self.adaptive_verification = maybe_create_adaptive_verification_manager(
            enable_adaptive_verification=getattr(
                self.speculator, "enable_adaptive_verification", False
            ),
            attn_groups=self.attn_groups,
            req_states=self.req_states,
            query_start_loc=self.input_buffers.query_start_loc,
            num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
            max_total_logits=get_max_chunk_logits(self.vocab_size),
            vllm_config=self.vllm_config,
            target_layer_names=target_attn_layer_names,
            additional_attn_cg_support=additional_attn_cg_support,
        )

        self.block_tables = BlockTables(
            block_sizes=block_sizes,
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            kernel_block_sizes=self.kernel_block_sizes,
            slot_mapping_enabled=slot_mapping_enabled,
            dcp_sharded=dcp_sharded,
            cp_size=self.dcp_size,
            cp_rank=self.dcp_rank,
            cp_interleave=self.cp_interleave,
        )
        self.pcp_manager = pcp.maybe_build_pcp_manager(
            self.vllm_config,
            self.device,
            self.supports_mm_inputs,
            self.block_tables,
            cls=self.pcp_manager_cls,
        )
        self.ubatch_runner = maybe_build_ubatch_runner(
            self.vllm_config,
            self.device,
            self.model_state,
            self.attn_groups,
            self.kv_cache_config,
            self.max_num_reqs,
        )
        if self.speculator is not None:
            self.speculator.pcp_manager = self.pcp_manager
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            self.kv_cache_config,
            use_replayssm=self.cache_config.use_replayssm,
        )
        piecewise_capture_available = bool(
            envs.VLLM_USE_BREAKABLE_CUDAGRAPH or has_compiled_submodule(self.model)
        )
        if self.adaptive_verification is not None:
            self.compilation_config.cudagraph_mode = resolve_adaptive_cudagraph_mode(
                self.compilation_config.cudagraph_mode,
                piecewise_capture_available=piecewise_capture_available,
            )
        cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
            attn_cg_support.min_cg_support,
            attn_cg_support.min_cg_attn_backend,
            self.decode_query_len,
            use_v2_model_runner=True,
            tensor_parallel_size=self.parallel_config.tensor_parallel_size,
            kv_cache_config=self.kv_cache_config,
            max_num_reqs=self.max_num_reqs,
            is_profiling=is_profiling,
            piecewise_capture_available=piecewise_capture_available,
        )
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=self.decode_query_len,
            lora_capture_cases=self.lora_capture_cases,
            varlen_decode=self.adaptive_verification is not None,
            ubatch_runner=self.ubatch_runner,
        )
        if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
            self.fast_prefill = FastPrefillHelper(
                self.cudagraph_manager, self.max_num_tokens
            )
        check_attention_cp_compatibility(self.vllm_config, target_attn_layer_names)
        if isinstance(self.speculator, DraftModelSpeculator):
            # HACK(woosuk)
            self.speculator.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
            )
        if self.speculator is not None:
            # After set_attn, so the speculator can size its cudagraph mode
            # to its own attention support.
            self.speculator.init_cudagraph_manager(cudagraph_mode)

        on_cg_managers_ready = getattr(self, "_ilu_on_cudagraph_managers_ready", None)
        if callable(on_cg_managers_ready):
            on_cg_managers_ready(self)

        # Capture warmup providers that depend on allocated KV-cache strides.
        self.kv_scale_caches: list[list[torch.Tensor | None]] = []
        with self.jit_warmup_registry.activate():
            kv_caches_dict = init_kv_cache(
                self.kv_scale_caches,
                self.compilation_config.static_forward_context,
                self.kv_cache_config,
                self.device,
                self.kernel_block_sizes,
                self.vllm_config,
                kv_cache_allocation_context=kv_cache_allocation_context,
                block_tables=self.block_tables,
            )
        self.kv_caches = [
            cache for cache in kv_caches_dict.values() if cache.device == self.device
        ]
        if is_profiling:
            # Warmup needs only the layer views. Keeping the runner's COW
            # references would pin profiling storage past V2 layer teardown.
            self.kv_scale_caches.clear()
            self.kv_connector = NO_OP_KV_CONNECTOR
        else:
            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)

            # AuxOutput connector requires resolved kv_cache_config.
            if self.vllm_config.aux_output_config.enabled:
                self.aux_output_connector = get_aux_output_connector(
                    self.model, self.vllm_config, kv_cache_config
                )

        ilu_int8_quant = (
            envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE in ("KINT8", "KVINT8")
            or envs.VLLM_ILU_MLA_ATTN_QUANT_TYPE == "INT8"
        )
        if ilu_int8_quant and self.kv_connector is not NO_OP_KV_CONNECTOR:
            raise NotImplementedError(
                "ILU int8 KV-cache quantization is not supported with a "
                "kv_connector because scale buffers are not transferred"
            )

    def register_kv_cache_copy_views(self) -> None:
        """Include per-block quantization buffers in V2's single copy pass."""
        # MLA stores [scale] and Flash stores [k_scale, v, static_v_scale].
        # Only the first two slots can be per-block. V2 handles shared views,
        # whole-page aliases and the kernel block ratio of each tensor.
        self.kv_caches.extend(
            view
            for entry in self.kv_scale_caches
            for view in entry[:2]
            if view is not None and view.device == self.device
        )

    def shutdown(self) -> None:
        # super().shutdown() is the community V2 shutdown: it clears
        # self.kv_caches and calls clear_layer_kv_caches(...) (which the ILU
        # patch extends to also detach layer.kv_cache_scale). This override
        # only adds the runner-level scale list clear (parallel to
        # self.kv_caches), created by the ILU scale wiring.
        super().shutdown()
        if hasattr(self, "kv_scale_caches"):
            self.kv_scale_caches.clear()


def make_pcp_pp_sample_tokens(original_sample_tokens):
    """Use request rows, rather than PCP segment rows, for PP state handoff."""

    @wraps(original_sample_tokens)
    def sample_tokens(self, grammar_output):
        state = self.execute_model_state
        manager = self.pcp_manager
        if state is not None and manager is not None and not self.is_last_pp_rank:
            # Forward and PP p2p have already consumed the local, padded token
            # slice. The non-last PP branch only receives sampled tokens and
            # advances request state; both must use the same global batch as
            # the last PP stage's sampler. Local DualChunkSwap rows can repeat
            # a request index or omit a request entirely on an empty rank.
            # No hidden-state gather is needed on this stage.
            global_batch = manager._global_batch
            assert global_batch is not None
            self.execute_model_state = state._replace(input_batch=global_batch)
        return original_sample_tokens(self, grammar_output)

    return sample_tokens


def make_recoverssm_initialize_kv_cache(original):
    """Cover both the upstream BF16 runner and the optional ILU quantized runner."""
    from functools import wraps

    @wraps(original)
    def initialize_kv_cache(
        self,
        kv_cache_config,
        is_profiling=False,
        kv_cache_allocation_context=None,
    ):
        from vllm_iluvatar.models.glm5next.recoverssm import (
            begin_recoverssm_cache_binding,
            finish_recoverssm_cache_binding,
            get_recoverssm_resources,
        )

        resources = get_recoverssm_resources(self.model)
        owns_binding = resources is not None and not resources.binding
        if owns_binding:
            begin_recoverssm_cache_binding(self, is_profiling)
        try:
            result = original(
                self,
                kv_cache_config,
                is_profiling=is_profiling,
                kv_cache_allocation_context=kv_cache_allocation_context,
            )
            if owns_binding:
                finish_recoverssm_cache_binding(self)
            return result
        except BaseException:
            if owns_binding:
                resources.release_cache_binding()
            raise

    return initialize_kv_cache


def make_recoverssm_profiling_teardown(original):
    from functools import wraps

    @wraps(original)
    def teardown(runner):
        from vllm_iluvatar.models.glm5next.recoverssm import get_recoverssm_resources

        resources = get_recoverssm_resources(runner.model)
        if resources is not None:
            # Layers and runner.kv_caches retain the original cache tensors until
            # upstream synchronizes and detaches them. Drop only our extra refs
            # before its allocator flush, retaining the persistent record storage.
            resources.release_cache_binding()
            runner.model_state.recoverssm.clear()
        return original(runner)

    return teardown


def make_idle_dummy_short_circuit_execute_model(original_execute_model):
    """Abort ``_dummy_run`` immediately when DP sync agrees all ranks are idle."""
    from vllm_iluvatar.v1.worker.idle_dummy_state import (
        AllRanksIdleDummyShortCircuit,
        was_idle_dummy_short_circuited,
    )

    @wraps(original_execute_model)
    def execute_model(self, scheduler_output, *args, **kwargs):
        pre_exec = getattr(self, "_ilu_pre_execute_model", None)
        if callable(pre_exec):
            pre_exec(self, scheduler_output)
        result = original_execute_model(self, scheduler_output, *args, **kwargs)
        if kwargs.get("dummy_run", False):
            if was_idle_dummy_short_circuited():
                self.execute_model_state = None
                raise AllRanksIdleDummyShortCircuit()
            if not getattr(self, "is_last_pp_rank", True):
                # Upstream _dummy_run returns early on non-last PP ranks without
                # clearing execute_model_state; drop stale state so a subsequent
                # all-idle short-circuit stays symmetric across DP ranks.
                self.execute_model_state = None
        return result

    return execute_model


def make_idle_dummy_short_circuit_dummy_run(original_dummy_run):
    """Catch all-idle DP short-circuit and restore KVConnector state cleanly."""
    from vllm_iluvatar.v1.worker.idle_dummy_state import (
        AllRanksIdleDummyShortCircuit,
    )

    @wraps(original_dummy_run)
    def _dummy_run(self, *args, **kwargs):
        try:
            return original_dummy_run(self, *args, **kwargs)
        except AllRanksIdleDummyShortCircuit:
            self.kv_connector.set_disabled(False)
            return None, None

    return _dummy_run
