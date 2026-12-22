# SPDX-License-Identifier: Apache-2.0
"""Wire per-worker SO_REUSEPORT listeners without changing HTTP semantics.

Corresponds to: vllm/entrypoints/launchers/launcher.py
Target: launcher.serve_http
Baseline: vLLM 0.31.0 at db9527a468
Why: API workers that share one inherited listening socket can receive an
    uneven share of persistent client connections.
How: Bind a private SO_REUSEPORT socket for each worker before serving, and
    propagate the replacement with rebind_module_func.
Scope: Multi-process API servers whose inherited socket has SO_REUSEPORT set,
    when VLLM_ILU_API_REUSEPORT is enabled (default false).
Remove: When upstream uvicorn launchers give each API worker its own
    SO_REUSEPORT listener.
"""

from vllm_iluvatar.ilu_patch import general_patch as p


def register():
    p.register_once(__name__, _apply, detail="per-worker API listeners")


def _apply():
    from vllm import envs

    if not envs.VLLM_ILU_API_REUSEPORT:
        return
    from vllm.entrypoints.launchers import launcher

    from vllm_iluvatar.entrypoints.launchers.launcher import make_serve_http

    wrapper = make_serve_http(launcher.serve_http)
    p.rebind_module_func(launcher, "serve_http", wrapper)
