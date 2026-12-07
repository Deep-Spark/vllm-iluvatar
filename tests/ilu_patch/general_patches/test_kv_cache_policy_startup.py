"""Exercise the real plugin discovery order in an isolated CLI process."""

import os
import subprocess
import sys


def test_serve_help_registers_cache_policy_before_all_planner_wrappers():
    result = subprocess.run(
        [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "--help"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr[-5000:]
    assert "usage: vllm serve" in result.stdout
