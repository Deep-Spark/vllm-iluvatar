# SPDX-License-Identifier: Apache-2.0
"""Persistent UVA staged-write pools and prefix-cached token tail slicing.

Eliminates two host-side bottlenecks observed during long-context prefill
(e.g. 131K prompts with prefix caching) in community vLLM V1 GPU workers:

1. ``StagedWriteTensor`` / ``FusedStagedWriter`` flatten staged chunks via
   ``list.extend()`` and allocate transient pinned host buffers via
   ``async_tensor_h2d()`` on every step when ``uva_instead_of_gpu=False``.
   Using a persistent ``UvaBufferPool`` with chunked direct copy
   (``copy_to_uva_chunks``) avoids both Python list flattening and repeated
   host page pinning.
2. ``NewRequestData.from_request()`` forwards the entire 131K Python
   ``prefill_token_ids`` list (and ``prompt_token_ids``) on every prefix-hit
   request, causing ``RequestState.all_token_ids.stage_write()`` to copy
   ~131K integers into UVA even though tokens strictly below
   ``min(num_computed_tokens, replay_start) - lookback_margin`` are already
   covered by the prefix cache. Wrapping only the active tail in
   ``SlicedPrefillTokens`` reduces per-request token transfer by ~30x while
   preserving ``len(all_token_ids)`` and ``NewRequestData.prompt_len`` without
   modifying ``GPUModelRunner.add_requests`` or ``RequestState.add_request``.

Token tail slicing is limited to DeepSeek-V4.1. Other V2 models keep the
full ``prefill_token_ids`` list because workers may slice that sequence
(for example LongCat-Flash-Lite N-gram context restore). Slicing is also
skipped when DeepSeek-V4.1 PD prefix-state reuse is enabled:
producer/consumer ``add_request()`` hashes
``prefill_token_ids[:prompt_len]``, and a sliced wrapper cannot recover
the omitted prefix (and is not subscriptable). Persistent UVA pools stay
active on those paths.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import torch

from vllm_iluvatar import envs as ilu_envs

# Conservative lookback margin before the first token to compute or replay
# (covers DeepSeek-V4.1 engram n-gram lookback depth with ample headroom).
_PREFIX_SLICE_LOOKBACK_MARGIN = 64


@dataclass(slots=True)
class SlicedPrefillTokens:
    """Tail slice of ``prefill_token_ids`` for prefix-cached V2 requests.

    Exposes ``__len__ == total_len`` so ``RequestState.add_request`` records
    the true full ``prefill_len`` and ``total_len``, while
    ``StagedWriteTensor.stage_write`` unwraps ``offset`` and ``tokens`` to
    stage only the uncached tail at ``start + offset``.
    """

    tokens: np.ndarray
    offset: int
    total_len: int

    def __len__(self) -> int:
        return self.total_len


def copy_to_uva_chunks(
    self: Any, chunks: Sequence[Any], total_len: int
) -> torch.Tensor:
    """Copy a sequence of 1D chunks directly into the next UVA pool slot."""
    self._curr = (self._curr + 1) % self.max_concurrency
    buf = self._uva_bufs[self._curr]
    if total_len > buf.cpu.shape[0]:
        capacity = 1 << (total_len - 1).bit_length()
        buf = self._buffer_cls((capacity, *buf.cpu.shape[1:]), self.dtype)
        self._uva_bufs[self._curr] = buf
    dst = buf.np
    off = 0
    for chunk in chunks:
        k = len(chunk)
        if k:
            dst[off : off + k] = chunk
            off += k
    return buf.uva(total_len)


def make_staged_write_tensor_overrides(buffer_utils: Any) -> dict[str, Any]:
    """Build method overrides for ``vllm.v1.worker.gpu.buffer_utils.StagedWriteTensor``."""
    orig_init = buffer_utils.StagedWriteTensor.__init__
    orig_stage_write = buffer_utils.StagedWriteTensor.stage_write
    orig_stage_write_elem = buffer_utils.StagedWriteTensor.stage_write_elem
    orig_apply_write = buffer_utils.StagedWriteTensor.apply_write
    orig_clear = buffer_utils.StagedWriteTensor.clear_staged_writes
    UvaBufferPool = buffer_utils.UvaBufferPool
    _apply_write_kernel = buffer_utils._apply_write_kernel

    def __init__(
        self: Any,
        size: int | Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
        max_concurrency: int | None = None,
        uva_instead_of_gpu: bool = False,
    ) -> None:
        orig_init(
            self,
            size,
            dtype,
            device,
            max_concurrency=max_concurrency,
            uva_instead_of_gpu=uva_instead_of_gpu,
        )
        self._staged_write_chunks: list[Any] = []
        self._staged_total_len: int = 0
        self._staged_write_opt: bool = _staged_write_opt_enabled_for_current_model()
        if self._staged_write_opt and self.write_contents is None:
            self.write_contents = UvaBufferPool(
                1, dtype=dtype, max_concurrency=self.max_concurrency
            )

    def stage_write(
        self: Any,
        index: int,
        start: int,
        x: Iterable[int] | Iterable[float],
    ) -> None:
        if isinstance(x, SlicedPrefillTokens):
            start += x.offset
            x = x.tokens
        if not getattr(self, "_staged_write_opt", False):
            if isinstance(x, np.ndarray):
                x = x.tolist()
            orig_stage_write(self, index, start, x)
            return
        assert index >= 0
        assert start >= 0
        if isinstance(x, (list, tuple, np.ndarray)):
            k = len(x)
            if k == 0:
                return
            # Upstream extend(x) snapshots contents at stage time. Keep that
            # contract for mutable lists and arrays until apply_write().
            if isinstance(x, list):
                staged: Any = list(x)
            elif isinstance(x, np.ndarray):
                staged = np.array(x, copy=True)
            else:
                staged = x
            self._staged_write_indices.append(index)
            self._staged_write_starts.append(start)
            self._staged_write_chunks.append(staged)
            self._staged_total_len += k
            self._staged_write_cu_lens.append(self._staged_total_len)
            return
        x_list = list(x)
        if not x_list:
            return
        self._staged_write_indices.append(index)
        self._staged_write_starts.append(start)
        self._staged_write_chunks.append(x_list)
        self._staged_total_len += len(x_list)
        self._staged_write_cu_lens.append(self._staged_total_len)

    def stage_write_elem(self: Any, index: int, x: int) -> None:
        if not getattr(self, "_staged_write_opt", False):
            orig_stage_write_elem(self, index, x)
            return
        assert index >= 0
        self._staged_write_indices.append(index)
        self._staged_write_starts.append(0)
        self._staged_write_chunks.append((x,))
        self._staged_total_len += 1
        self._staged_write_cu_lens.append(self._staged_total_len)

    def apply_write(self: Any) -> None:
        if not getattr(self, "_staged_write_opt", False):
            orig_apply_write(self)
            return
        n = len(self._staged_write_indices)
        if n == 0:
            return

        indices_uva = self.write_indices.copy_to_uva(self._staged_write_indices)
        starts_uva = self.write_starts.copy_to_uva(self._staged_write_starts)
        cu_lens_uva = self.write_cu_lens.copy_to_uva(self._staged_write_cu_lens)

        assert self.write_contents is not None
        write_contents = self.write_contents.copy_to_uva_chunks(
            self._staged_write_chunks, self._staged_total_len
        )

        _apply_write_kernel[(n,)](
            self.gpu,
            self.gpu.stride(0),
            indices_uva,
            starts_uva,
            write_contents,
            cu_lens_uva,
            None,
            BLOCK_SIZE=1024,
            MULTI_GROUP=False,
        )
        self.clear_staged_writes()

    def clear_staged_writes(self: Any) -> None:
        orig_clear(self)
        if hasattr(self, "_staged_write_chunks"):
            self._staged_write_chunks.clear()
            self._staged_total_len = 0

    return {
        "__init__": __init__,
        "stage_write": stage_write,
        "stage_write_elem": stage_write_elem,
        "apply_write": apply_write,
        "clear_staged_writes": clear_staged_writes,
    }


def make_fused_staged_writer_overrides(buffer_utils: Any) -> dict[str, Any]:
    """Build method overrides for ``vllm.v1.worker.gpu.buffer_utils.FusedStagedWriter``."""
    orig_init = buffer_utils.FusedStagedWriter.__init__
    orig_apply = buffer_utils.FusedStagedWriter.apply
    UvaBufferPool = buffer_utils.UvaBufferPool
    _apply_write_kernel = buffer_utils._apply_write_kernel

    def __init__(
        self: Any,
        device: torch.device,
        max_writes: int,
        max_concurrency: int | None = None,
    ) -> None:
        orig_init(self, device, max_writes, max_concurrency=max_concurrency)
        self._staged_write_opt: bool = _staged_write_opt_enabled_for_current_model()
        if self._staged_write_opt:
            new_pool = partial(
                UvaBufferPool, dtype=torch.int32, max_concurrency=max_concurrency
            )
            self.contents_pool: Any = new_pool(max(4096, max_writes * 32))
        else:
            self.contents_pool = None

    def apply(
        self: Any,
        tensors: Sequence[Any],
        output_ptrs: torch.Tensor,
        output_strides: torch.Tensor,
    ) -> None:
        if not getattr(self, "_staged_write_opt", False):
            orig_apply(self, tensors, output_ptrs, output_strides)
            return

        group_ids: list[int] = []
        indices: list[int] = []
        starts: list[int] = []
        chunks: list[Any] = []
        total_len = 0
        cu_lens: list[int] = []

        for group_id, t in enumerate(tensors):
            n = len(t._staged_write_indices)
            if n == 0:
                continue
            group_ids.extend([group_id] * n)
            indices.extend(t._staged_write_indices)
            starts.extend(t._staged_write_starts)
            content_base = total_len
            if getattr(t, "_staged_write_opt", False):
                chunks.extend(t._staged_write_chunks)
                total_len += t._staged_total_len
            else:
                chunks.append(t._staged_write_contents)
                total_len += len(t._staged_write_contents)
            cu_lens.extend(content_base + cu_len for cu_len in t._staged_write_cu_lens)

        if not group_ids:
            return

        group_ids_uva = self.group_ids.copy_to_uva(group_ids)
        indices_uva = self.indices.copy_to_uva(indices)
        starts_uva = self.starts.copy_to_uva(starts)
        cu_lens_uva = self.cu_lens.copy_to_uva(cu_lens)
        assert self.contents_pool is not None
        contents_gpu = self.contents_pool.copy_to_uva_chunks(chunks, total_len)

        _apply_write_kernel[(len(group_ids),)](
            output_ptrs,
            output_strides,
            indices_uva,
            starts_uva,
            contents_gpu,
            cu_lens_uva,
            group_ids_uva,
            BLOCK_SIZE=1024,
            MULTI_GROUP=True,
        )
        for t in tensors:
            t.clear_staged_writes()

    return {
        "__init__": __init__,
        "apply": apply,
    }


_LOGITS_PROC_EP_CACHED: bool | None = None


def _has_custom_v2_logits_processors(vllm_config: Any) -> bool:
    """True if global custom V2 LogitsProcessors are configured or installed."""
    global _LOGITS_PROC_EP_CACHED
    model_cfg = getattr(vllm_config, "model_config", None)
    if getattr(model_cfg, "logits_processors", None):
        return True
    if _LOGITS_PROC_EP_CACHED is None:
        from importlib.metadata import entry_points

        _LOGITS_PROC_EP_CACHED = bool(entry_points(group="vllm.logits_processors"))
    return _LOGITS_PROC_EP_CACHED


_DSV41_MODEL_TYPES = frozenset({"deepseek_v41", "deepseek_v41_text"})
_DSV41_ARCHITECTURES = frozenset(
    {
        "DeepseekV41ForCausalLM",
        "IluDeepseekV41ForCausalLM",
        "IluDeepseekV41VLForCausalLM",
    }
)


# Worker init constructs RequestState before load_model() enters the
# current-config context, so the serving model is recorded at startup.
_staged_write_model_is_v41: bool | None = None


def bind_staged_write_opt_model(vllm_config: Any) -> None:
    """Record whether this worker serves DeepSeek-V4.1 for staged-write gating."""
    global _staged_write_model_is_v41
    _staged_write_model_is_v41 = _is_deepseek_v41_model(vllm_config)


def _staged_write_opt_enabled_for_current_model() -> bool:
    """Enable persistent UVA staged writes only for the active DeepSeek-V4.1 model."""
    if not ilu_envs.VLLM_ILU_V41_STAGED_WRITE_OPT:
        return False
    if _staged_write_model_is_v41 is not None:
        return _staged_write_model_is_v41
    from vllm.config import get_current_vllm_config_or_none

    return _is_deepseek_v41_model(get_current_vllm_config_or_none())


def _is_deepseek_v41_model(vllm_config: Any) -> bool:
    """True only for DeepSeek-V4.1, the sole consumer of token tail slicing."""
    if vllm_config is None:
        return False
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None:
        return False
    architecture = getattr(model_cfg, "architecture", None)
    if architecture in _DSV41_ARCHITECTURES:
        return True
    architectures = getattr(model_cfg, "architectures", None) or ()
    if any(arch in _DSV41_ARCHITECTURES for arch in architectures):
        return True
    hf = getattr(model_cfg, "hf_text_config", None) or getattr(
        model_cfg, "hf_config", None
    )
    if hf is None:
        return False
    if getattr(hf, "model_type", None) in _DSV41_MODEL_TYPES:
        return True
    text_cfg = getattr(hf, "text_config", None)
    return getattr(text_cfg, "model_type", None) in _DSV41_MODEL_TYPES


def _vllm_config_allows_prefix_token_slicing(vllm_config: Any) -> bool:
    """Check engine-level features that read all_token_ids[req_idx, 0:total_len]
    or full NewRequestData.prefill_token_ids on the worker."""
    if not _is_deepseek_v41_model(vllm_config):
        return False
    from vllm_iluvatar.v1.worker.prefill_state.configuration import enabled

    if enabled(vllm_config):
        return False
    if getattr(vllm_config, "watermark_config", None) is not None:
        return False
    return not _has_custom_v2_logits_processors(vllm_config)


def _is_safe_for_prefix_token_slicing(
    request: Any, prefill_token_ids: Any, uses_mrope: bool
) -> bool:
    if (
        prefill_token_ids is None
        or isinstance(prefill_token_ids, SlicedPrefillTokens)
        or request.pooling_params is not None
        or request.mm_features
        or request.prompt_embeds is not None
        or uses_mrope
    ):
        return False
    sp = request.sampling_params
    if sp is None:
        return True
    return (
        sp.prompt_logprobs is None
        and sp.repetition_penalty == 1.0
        and sp.frequency_penalty == 0.0
        and sp.presence_penalty == 0.0
        and not getattr(sp, "bad_words", None)
        and not getattr(sp, "bad_words_token_ids", None)
        and getattr(sp, "thinking_token_budget", None) is None
        and not getattr(sp, "extra_args", None)
    )


def slice_scheduler_output_new_reqs(scheduler: Any, scheduler_output: Any) -> None:
    """Apply prefix-cached token tail slicing after connector metadata is built.

    Running here (at the end of ``Scheduler.schedule()``) guarantees:
    1. Scheduler-side KV connectors (e.g. ``IluMooncakeStoreConnector``,
       ``LMCacheConnectorV1``) observe full ``prefill_token_ids`` and
       ``prompt_token_ids`` during ``build_connector_meta()``.
    2. Real ``scheduler.vllm_config`` is available to gate PD prefix-state
       reuse, watermarking, and custom V2 logits processors.
    """
    if not ilu_envs.VLLM_ILU_V41_STAGED_WRITE_OPT:
        return
    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
    if not new_reqs:
        return
    vllm_config = getattr(scheduler, "vllm_config", None)
    if not _vllm_config_allows_prefix_token_slicing(vllm_config):
        return
    requests_map = getattr(scheduler, "requests", None)
    if not isinstance(requests_map, dict):
        return
    uses_mrope = bool(getattr(scheduler, "model_uses_mrope", False))

    for data in new_reqs:
        request = requests_map.get(data.req_id)
        if request is None:
            continue
        prefill_token_ids = data.prefill_token_ids
        if not _is_safe_for_prefix_token_slicing(
            request, prefill_token_ids, uses_mrope
        ):
            continue

        ncomp = data.num_computed_tokens
        rstart = getattr(request, "replay_start", 0)
        anchor = min(ncomp, rstart) if rstart > 0 else ncomp
        offset = max(0, anchor - _PREFIX_SLICE_LOOKBACK_MARGIN)
        if offset <= 0:
            continue

        assert prefill_token_ids is not None
        total_len = len(prefill_token_ids)
        if offset >= total_len:
            continue

        data.prefill_token_ids = SlicedPrefillTokens(
            tokens=np.asarray(prefill_token_ids[offset:], dtype=np.int32),
            offset=offset,
            total_len=total_len,
        )
        if data.prompt_token_ids is not None:
            data._ilu_prompt_len_override = len(data.prompt_token_ids)
            data.prompt_token_ids = None


def make_new_request_data_overrides(sched_output: Any) -> dict[str, Any]:
    """Build overrides for ``vllm.v1.core.sched.output.NewRequestData``."""
    orig_prompt_len = sched_output.NewRequestData.prompt_len

    def _prompt_len(self: Any) -> int:
        override = getattr(self, "_ilu_prompt_len_override", None)
        if override is not None:
            return override
        return orig_prompt_len.fget(self)

    return {
        "prompt_len": property(_prompt_len),
    }


def make_scheduler_schedule_override(orig_schedule: Any) -> Any:
    """Wrap ``Scheduler.schedule`` to slice prefix-cached new_reqs post-connector."""
    import functools

    @functools.wraps(orig_schedule)
    def schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
        scheduler_output = orig_schedule(self, *args, **kwargs)
        slice_scheduler_output_new_reqs(self, scheduler_output)
        return scheduler_output

    return schedule
