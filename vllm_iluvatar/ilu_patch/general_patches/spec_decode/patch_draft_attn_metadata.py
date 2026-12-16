# SPDX-License-Identifier: Apache-2.0
"""Forward device positions to V2 draft attention metadata builders.

Target      : DraftModelSpeculator._build_attn_metadata
Baseline    : vLLM v0.31.0 (341bf7d4)
Why         : GLM5Next Kpool tail slots must wrap within one request block.
How         : pass positions sliced to the upstream token count, including
              FULL graph padding. Keep the signature and source checks.
Scope       : all V2 drafts using the shared metadata builder.
Remove      : when upstream passes the current draft positions itself.
Fingerprint : vllm_iluvatar.v1.worker.gpu.spec_decode.speculator.BASELINE_SHA256;
              checked against inspect.getsource before replacing the method.
"""

import inspect
from types import SimpleNamespace

from vllm_iluvatar.ilu_patch import general_patch as p


def register():
    p.register_once(__name__, _apply, detail="V2 draft attention positions")


def _apply():
    from vllm.v1.worker.gpu.spec_decode import speculator

    from vllm_iluvatar.v1.worker.gpu.spec_decode import speculator as ilu_speculator

    cls = speculator.DraftModelSpeculator
    name = "_build_attn_metadata"
    p.check_fingerprint(
        name,
        inspect.getsource(getattr(cls, name)),
        ilu_speculator.BASELINE_SHA256,
        baseline_is_hash=True,
        resync_hint="Rebase V2 draft metadata override.",
    )
    p.check_signatures(
        cls,
        SimpleNamespace(**{name: getattr(ilu_speculator, name)}),
        [name],
        strict=True,
    )
    setattr(cls, name, getattr(ilu_speculator, name))
