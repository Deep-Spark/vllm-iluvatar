# SPDX-License-Identifier: Apache-2.0
"""Bind the SDC lifecycle to vLLM serving entry points from the plugin."""

from __future__ import annotations

import sys
from functools import wraps
from types import ModuleType

from vllm_iluvatar.ilu_util.sdc import serve_context

_API_ENTRY = "vllm.entrypoints.launchers.api_server.entry"


def _patch_cli(module: ModuleType) -> None:
    command = getattr(module, "ServeSubcommand", None)
    if command is None:
        return

    run = command.cmd
    if getattr(run, "_ilu_sdc_wrapped", False):
        return

    @wraps(run)
    def run_with_sdc(args):
        with serve_context():
            return run(args)

    run_with_sdc._ilu_sdc_wrapped = True
    command.cmd = staticmethod(run_with_sdc)


def _patch_api(module: ModuleType) -> None:
    run = getattr(module, "run_server", None)
    if run is None or getattr(run, "_ilu_sdc_wrapped", False):
        return

    @wraps(run)
    async def run_with_sdc(*args, **kwargs):
        with serve_context():
            return await run(*args, **kwargs)

    run_with_sdc._ilu_sdc_wrapped = True
    module.run_server = run_with_sdc


def register_sdc_serving_entrypoints() -> None:
    """Wrap launchers before argparse captures the serve dispatch callback."""
    cli = sys.modules.get("vllm.entrypoints.cli.serve")
    if cli is not None:
        _patch_cli(cli)

    api = sys.modules.get(_API_ENTRY)
    if api is not None:
        _patch_api(api)

    # Direct python -m execution defines the launcher in __main__.
    main = sys.modules.get("__main__")
    if main is not None and getattr(main.__spec__, "name", None) == _API_ENTRY:
        _patch_api(main)
