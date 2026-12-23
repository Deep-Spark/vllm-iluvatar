# SPDX-License-Identifier: Apache-2.0
"""Wire nonblocking, exact long-prompt decoding into the async output loop.

Corresponds to: vllm/v1/engine/detokenizer.py, vllm/v1/engine/async_llm.py
Target: detokenizer.FastIncrementalDetokenizer, AsyncLLM._run_output_handler
Baseline: vLLM 0.31.0 at db9527a468
Why: Long-prompt output detokenization can block the asynchronous output loop.
How: Replace the incremental detokenizer class in its defining module and bind
    the copied output loop that prepares detokenizers without blocking.
Scope: AsyncLLM output processing when VLLM_ILU_ASYNC_DETOKENIZER is enabled
    (default false) and tokenizers is in [0.22.0, 0.24.0).
Remove: When upstream vLLM detokenizes long prompts without blocking the output loop.
Fingerprint: AsyncLLM._run_output_handler
    af9f4cc5aa44a56f314dce98d058236ac0dc1438c1875d174e69737371452efc
"""

import inspect

from packaging.version import Version

from vllm_iluvatar.ilu_patch import general_patch as p


def register():
    p.register_once(__name__, _apply, detail="async long-prompt detokenization")


def _apply():
    import tokenizers
    from vllm import envs

    if not envs.VLLM_ILU_ASYNC_DETOKENIZER:
        return
    # The stream state machine is covered against both supported releases.
    # New tokenizers versions and older native-prefill APIs retain upstream.
    if not Version("0.22.0") <= Version(tokenizers.__version__) < Version("0.24.0"):
        return
    from vllm.v1.engine import detokenizer
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_iluvatar.v1.engine import async_llm as impl
    from vllm_iluvatar.v1.engine.detokenizer import AsyncFastIncrementalDetokenizer

    p.check_fingerprint(
        "AsyncLLM._run_output_handler",
        inspect.getsource(AsyncLLM._run_output_handler),
        "af9f4cc5aa44a56f314dce98d058236ac0dc1438c1875d174e69737371452efc",
        baseline_is_hash=True,
        resync_hint="Re-sync the async_llm.py output loop and its fingerprint.",
    )
    p.check_signatures(AsyncLLM, impl, ["_run_output_handler"])
    p.check_signatures(
        detokenizer.FastIncrementalDetokenizer,
        AsyncFastIncrementalDetokenizer,
        ["__init__", "update"],
        strict=True,
    )
    detokenizer.FastIncrementalDetokenizer = AsyncFastIncrementalDetokenizer
    AsyncLLM._run_output_handler = impl._run_output_handler
