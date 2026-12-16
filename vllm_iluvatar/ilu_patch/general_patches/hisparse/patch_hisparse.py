# SPDX-License-Identifier: Apache-2.0
"""Inject Iluvatar HiSparse runtime + explicit FP8 layouts without forking builders.

Why patch (not a parallel builder/factory copy)
-----------------------------------------------
Upstream hard-codes ``HiSparseRuntime`` inside ``create_hisparse_cache_handle``
and only special-cases ``fp8_ds_mla`` row layout in
``HiSparseMLAIndexGroup.register_layer``. There is no ``runtime_cls`` /
``_use_side_copy_stream`` / layout hook. Copying the factory +
``SparseMLAIndexGroupBuilder`` avoids monkeypatch but duplicates large
surfaces that drift on every vLLM bump.

This patch keeps the delta small:
  1. Rebind community ``HiSparseRuntime`` -> ``IluHiSparseRuntime`` (always
     resolve/swap on the compute stream — no HiSparse ``copy_stream`` fork;
     required for CoreX FULL/capture and matches short-context A/B).
  2. Rebind ``HiSparseMLAIndexGroup.register_layer`` -> Iluvatar layout that
     handles packed and native E4M3 rows only when explicitly tagged.
  3. Port community ``_in_step`` guard on ``HiSparseConnectorWorker``
     (vllm-project/vllm #61243) so MTP+HiSparse warmup does not raise
     ``HiSparse layer N mirrored twice`` when the connector is disabled.

Hot-window sizing: this patch does **not** change
``device_buffer_size``. Unset → upstream
``(max_decode_query_len+1)*top_k`` (non-MTP 4096 rows / 64 blocks).
Iluvatar verify serve sets ``DEVICE_BUFFER_SIZE=2048`` (non-MTP) in
``verify/vllm/0005-hisparse/run_serve.sh`` — that script is the only
in-repo default for the smaller hot window.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail=(
            "HiSparseRuntime->IluHiSparseRuntime (compute-stream only); "
            "explicit FP8 register_layer layouts; "
            "HiSparseConnectorWorker _in_step mirror guard (#61243)"
        ),
    )


def _apply() -> None:
    import vllm.v1.hisparse.runtime as hisparse_rt
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
        HiSparseConnectorWorker,
    )
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    from vllm_iluvatar.v1.attention.backends.mla import index_group as impl
    from vllm_iluvatar.v1.hisparse.runtime import (
        IluHiSparseCacheHandle,
        IluHiSparseRuntime,
    )

    # create_hisparse_cache_handle looks up HiSparseRuntime in this module.
    p.rebind_module_func(hisparse_rt, "HiSparseRuntime", IluHiSparseRuntime)
    p.rebind_module_func(hisparse_rt, "HiSparseCacheHandle", IluHiSparseCacheHandle)
    if HiSparseMLAIndexGroup.register_layer is not impl.ilu_hisparse_register_layer:
        impl._ORIGINAL_REGISTER_LAYER = HiSparseMLAIndexGroup.register_layer
    HiSparseMLAIndexGroup.register_layer = impl.ilu_hisparse_register_layer  # type: ignore[method-assign]
    _patch_hisparse_connector_in_step(HiSparseConnectorWorker)


def _patch_hisparse_connector_in_step(worker_cls: type) -> None:
    """Skip per-layer host mirror outside an active connector step.

    Community 0.31 warmup sets ``kv_connector.set_disabled(True)``, so
    ``start_step`` / ``finish_forward`` never run and ``_per_layer_mirrored``
    is never cleared. MTP decode is not a q=1 ``decode_batch``, so
    ``finish_kv_update`` still calls ``_enqueue_layer_mirror`` and the second
    warmup step raises ``mirrored twice``.

    Same guard as upstream ``vllm-project/vllm`` #61243
    (``[HiSparse] GLM-5.3-Flash support``, commit ``df8c0296af``).
    """
    if getattr(worker_cls, "_ilu_in_step_patched", False):
        return

    worker_cls._in_step = False  # type: ignore[attr-defined]
    orig_initialize = worker_cls.initialize
    orig_start_step = worker_cls.start_step
    orig_enqueue = worker_cls._enqueue_layer_mirror
    orig_finish_mirror = worker_cls._finish_mirror_phase

    def initialize(self, *args, **kwargs):
        orig_initialize(self, *args, **kwargs)
        self._in_step = False

    def start_step(self, *args, **kwargs):
        orig_start_step(self, *args, **kwargs)
        self._in_step = True

    def _enqueue_layer_mirror(self, layer_index: int) -> None:
        if not getattr(self, "_in_step", False):
            return
        return orig_enqueue(self, layer_index)

    def _finish_mirror_phase(self, *args, **kwargs):
        try:
            return orig_finish_mirror(self, *args, **kwargs)
        finally:
            self._in_step = False

    worker_cls.initialize = initialize  # type: ignore[method-assign]
    worker_cls.start_step = start_step  # type: ignore[method-assign]
    worker_cls._enqueue_layer_mirror = _enqueue_layer_mirror  # type: ignore[method-assign]
    worker_cls._finish_mirror_phase = _finish_mirror_phase  # type: ignore[method-assign]
    worker_cls._ilu_in_step_patched = True  # type: ignore[attr-defined]
