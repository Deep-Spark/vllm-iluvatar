# SPDX-License-Identifier: Apache-2.0
"""Exercise cache-planner registration in a fresh interpreter."""

import os
import subprocess
import sys
import textwrap


def test_indexer_layout_can_register_before_other_cache_wrappers():
    script = textwrap.dedent("""
        from vllm_iluvatar.envs import apply
        from vllm_iluvatar.ilu_patch.general_patches import (
            patch_indexer_kv_layout,
            patch_indexer_prefix_cache,
            patch_kv_cache_utils,
        )
        from vllm.v1.core import kv_cache_utils
        from vllm.v1.core.sched.scheduler import Scheduler

        apply()
        patch_indexer_kv_layout.register()
        assert kv_cache_utils.get_kv_cache_configs._ilu_indexer_scales
        patch_indexer_prefix_cache.register()
        patch_kv_cache_utils.register()
        assert hasattr(Scheduler, "kv_cache_manager_cls")
        composed = kv_cache_utils.get_kv_cache_configs
        patch_indexer_kv_layout.register()
        patch_indexer_prefix_cache.register()
        patch_kv_cache_utils.register()
        assert kv_cache_utils.get_kv_cache_configs is composed
        assert composed._ilu_indexer_scales
    """)
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", VLLM_ILUVATAR_ENABLE_STARTUP_PATCH="1"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
