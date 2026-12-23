"""FLy integrates ixformer verification with vLLM's ordinary recovery stage."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch


@pytest.mark.parametrize(
    "value,enabled", [(None, False), ("0", False), ("1", True), ("true", True)]
)
def test_fly_gate_is_registered(monkeypatch, value, enabled):
    import vllm.envs as community_envs

    from vllm_iluvatar import envs

    key = "VLLM_ILU_ENABLE_FLY_REJECTION"
    if value is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, value)
    envs.apply()
    assert community_envs.environment_variables[key]() is enabled
    assert envs.VLLM_ILU_ENABLE_FLY_REJECTION is enabled


def test_v1_runner_cannot_silently_ignore_fly():
    from types import SimpleNamespace

    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(rejection_sample_method="fly"),
        use_v2_model_runner=False,
    )
    with pytest.raises(ValueError, match="requires Model Runner V2"):
        IluPlatform.check_and_update_config(cfg)


_STANDARD_SAMPLER_IMPORT_CODE = """
import sys
from types import SimpleNamespace
from vllm_iluvatar.ilu_patch.patch_fly import register
register()
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
assert RejectionSampler.__module__.endswith('.fly_sampler')
spec = SimpleNamespace(rejection_sample_method='standard', num_speculative_tokens=3,
                       enable_adaptive_verification=False)
sampler = RejectionSampler(None, spec, 'cpu')
assert sampler.fly_window_size == 0
assert 'vllm_iluvatar.v1.worker.gpu.spec_decode.fly_rejection' not in sys.modules
"""


_SUBPROCESS_TIMEOUT_SECONDS = 120


@pytest.fixture(scope="module")
def _standard_import_check():
    """Run the CPU-only import isolation subprocess concurrently with GPU tests."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(
            subprocess.run,
            [sys.executable, "-c", _STANDARD_SAMPLER_IMPORT_CODE],
            env={**os.environ, "VLLM_ILU_ENABLE_FLY_REJECTION": "1"},
            check=True,
            timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        )
        yield fut


def test_greedy_recovery_after_fly_window(_standard_import_check, cuda_device):
    # vLLM workers install process-wide import hooks on startup. Exercise a fresh
    # worker interpreter across both probability-floor acceptance and rejection.
    subprocess.run(
        [sys.executable, __file__, cuda_device],
        check=True,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
    )


def test_standard_sampler_import_does_not_load_fly_verifier(_standard_import_check):
    _standard_import_check.result()


def run_worker_case(floor, expected, device):
    from vllm.platforms import current_platform

    assert current_platform.device_type == "cuda"
    from vllm_iluvatar.v1.worker.gpu.spec_decode.fly_rejection import rejection_sample

    # Draft 2 is not target argmax. Two following native accepts may confirm it.
    target = torch.full((4, 17), -1.0, device=device)
    target[:, 1] = 1.5
    draft = torch.zeros((1, 3, 17), device=device)
    tokens = torch.tensor([0, 2, 1, 1], device=device)
    idx = torch.zeros(1, device=device, dtype=torch.int32)
    rows = torch.arange(4, device=device, dtype=torch.int32)
    sampled, n = rejection_sample(
        target,
        draft,
        tokens,
        torch.tensor([0, 4], device=device, dtype=torch.int32),
        rows,
        idx,
        torch.zeros_like(rows),
        rows,
        torch.zeros(1, device=device),
        torch.tensor([7], device=device),
        3,
        fly_window_size=2,
        fly_entropy_threshold=0.1,
        fly_min_target_probability=floor,
    )
    # The vLLM recovery stage appends one target/bonus token.
    assert n.item() == expected + 1
    assert sampled[0, : n.item()].tolist() == ([2, 1, 1, 1] if expected == 3 else [1])


if __name__ == "__main__":
    device = sys.argv[1]
    for floor, expected in ((0.01, 3), (0.9, 0)):
        run_worker_case(floor, expected, device)
