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
  1. Rebind community ``HiSparseRuntime`` -> ``IluHiSparseRuntime`` (CoreX
     FULL/capture must not fork ``copy_stream``).
  2. Rebind ``HiSparseMLAIndexGroup.register_layer`` -> Iluvatar layout that
     maps GLM ``fp8`` / ``fp8_glm_dsa`` to ``uint8[640]``.

Drift risk
----------
``IluHiSparseRuntime`` still copies the three resolve/swap control-flow
methods; ``ilu_hisparse_register_layer`` mirrors upstream ``register_layer``.
Fingerprints below fail startup when community sources change
(``VLLM_ILU_PATCH_CHECK_FINGERPRINT``, default ON). Re-sync the Ilu methods
and these baseline hashes together.
"""

from __future__ import annotations

import inspect

from vllm_iluvatar.ilu_patch import general_patch as p

# Baselines: sha256 of normalize_src(inspect.getsource(...)) on vendored vllm
# at the hisparse_support wiring (HiSparseRuntime / HiSparseMLAIndexGroup).
_RESOLVE_AND_STAGE_GROUP_SHA = (
    "4a1c71964b9c333787627f0995e11c7f3a23b59256a216520a3f5e6003b48b29"
)
_STAGE_THIS_LAYER_SHA = (
    "7ad106c705cd28755efa964a1ac673176cd84a3a8a0816fd3d643c23efaf3440"
)
_WAIT_FOR_STAGED_SWAP_SHA = (
    "2c11a4303d5b15d4933b9a3cbd6f70396d66127d99dde60e9d29138edb643be8"
)
_REGISTER_LAYER_SHA = "30898b1108f6bd0ed877ce33be6394a51219dd75d8eab488fe8ee038bd8974a1"


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail=(
            "HiSparseRuntime->IluHiSparseRuntime; "
            "GLM uint8[640] register_layer (no upstream hooks)"
        ),
    )


def _apply() -> None:
    import vllm.v1.hisparse.runtime as hisparse_rt
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
    from vllm.v1.hisparse.runtime import HiSparseRuntime

    from vllm_iluvatar.v1.attention.backends.mla.index_group import (
        ilu_hisparse_register_layer,
    )
    from vllm_iluvatar.v1.hisparse.runtime import IluHiSparseRuntime

    resync_rt = (
        "Re-sync IluHiSparseRuntime overrides in "
        "vllm_iluvatar/v1/hisparse/runtime.py and the SHA baselines in "
        "ilu_patch/general_patches/patch_hisparse.py"
    )
    p.check_fingerprint(
        "HiSparseRuntime._resolve_and_stage_group",
        inspect.getsource(HiSparseRuntime._resolve_and_stage_group),
        _RESOLVE_AND_STAGE_GROUP_SHA,
        resync_hint=resync_rt,
        baseline_is_hash=True,
    )
    p.check_fingerprint(
        "HiSparseRuntime._stage_this_layer",
        inspect.getsource(HiSparseRuntime._stage_this_layer),
        _STAGE_THIS_LAYER_SHA,
        resync_hint=resync_rt,
        baseline_is_hash=True,
    )
    p.check_fingerprint(
        "HiSparseRuntime.wait_for_staged_swap",
        inspect.getsource(HiSparseRuntime.wait_for_staged_swap),
        _WAIT_FOR_STAGED_SWAP_SHA,
        resync_hint=resync_rt,
        baseline_is_hash=True,
    )
    p.check_fingerprint(
        "HiSparseMLAIndexGroup.register_layer",
        inspect.getsource(HiSparseMLAIndexGroup.register_layer),
        _REGISTER_LAYER_SHA,
        resync_hint=(
            "Re-sync ilu_hisparse_register_layer in "
            "vllm_iluvatar/v1/attention/backends/mla/index_group.py and the "
            "SHA baseline in ilu_patch/general_patches/patch_hisparse.py"
        ),
        baseline_is_hash=True,
    )

    # create_hisparse_cache_handle looks up HiSparseRuntime in this module.
    p.rebind_module_func(hisparse_rt, "HiSparseRuntime", IluHiSparseRuntime)
    HiSparseMLAIndexGroup.register_layer = ilu_hisparse_register_layer  # type: ignore[method-assign]
