# SPDX-License-Identifier: Apache-2.0
"""Inject Iluvatar HiSparse runtime + GLM packed-fp8 layout without forking builders.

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
     maps GLM ``fp8`` / ``fp8_glm_dsa`` to ``uint8[640]``.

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
            "GLM uint8[640] register_layer"
        ),
    )


def _apply() -> None:
    import vllm.v1.hisparse.runtime as hisparse_rt
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    from vllm_iluvatar.v1.attention.backends.mla.index_group import (
        ilu_hisparse_register_layer,
    )
    from vllm_iluvatar.v1.hisparse.runtime import IluHiSparseRuntime

    # create_hisparse_cache_handle looks up HiSparseRuntime in this module.
    p.rebind_module_func(hisparse_rt, "HiSparseRuntime", IluHiSparseRuntime)
    HiSparseMLAIndexGroup.register_layer = ilu_hisparse_register_layer  # type: ignore[method-assign]
