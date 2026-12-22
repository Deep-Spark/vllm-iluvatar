# SPDX-License-Identifier: Apache-2.0
"""Wire per-worker SO_REUSEPORT listeners without changing HTTP semantics."""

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
