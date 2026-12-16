# SPDX-License-Identifier: Apache-2.0
"""Honor draft enforce_eager on DFlashSpeculator and its subclasses.

Baseline: vLLM v0.31.0. Check both upstream methods before rebinding either.
"""

from __future__ import annotations

import inspect

from vllm_iluvatar.ilu_patch import general_patch as p

_COMMUNITY_INIT_CG = (
    "vllm.v1.worker.gpu.spec_decode.dflash.speculator."
    "DFlashSpeculator.init_cudagraph_manager"
)
_COMMUNITY_CAPTURE = (
    "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator.capture"
)

_COMMUNITY_SOURCE_SHAS = {
    _COMMUNITY_INIT_CG: (
        "a49ae79913d3471f2c6d0bfd8ac1199e9f92513d9ebb2db3989b8970a69a238a"
    ),
    _COMMUNITY_CAPTURE: (
        "74a18dc20b50e5306ccaa920f2d92c4d4bf941a53ed064fb781409378f5a5265"
    ),
}


def register() -> None:
    p.register_once(__name__, _apply, detail="DFlash draft CUDA graph mode and capture")


def _apply() -> None:
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    from vllm_iluvatar.v1.worker.gpu.spec_decode.dflash import speculator as impl

    init = DFlashSpeculator.init_cudagraph_manager
    capture = DFlashSpeculator.capture
    if p._enabled(p.ENV_CHECK_FINGERPRINT):
        for symbol, method in (
            (_COMMUNITY_INIT_CG, init),
            (_COMMUNITY_CAPTURE, capture),
        ):
            p.check_fingerprint(
                symbol,
                inspect.getsource(inspect.unwrap(method)),
                _COMMUNITY_SOURCE_SHAS[symbol],
                baseline_is_hash=True,
                resync_hint="Re-sync DFlash graph handling and patch_dflash_speculator.py.",
            )
    DFlashSpeculator.init_cudagraph_manager = impl.make_init_cudagraph_manager(init)
    DFlashSpeculator.capture = impl.make_capture(capture)
