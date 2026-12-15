# SPDX-License-Identifier: Apache-2.0
"""Check the V1 sync PP event at the ILU worker boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.worker.gpu_worker import Worker

import vllm_iluvatar.envs as ilu_envs
from vllm_iluvatar.v1.worker.gpu_worker import IluWorker


@pytest.mark.parametrize(
    "v2, pp_size, existing, should_create",
    [
        (False, 8, None, True),
        (False, 1, None, False),
        (False, 8, object(), False),
        (True, 8, None, False),
    ],
)
def test_prepare_inputs_event(monkeypatch, v2, pp_size, existing, should_create):
    ilu_envs.apply()
    monkeypatch.delenv("VLLM_ILU_CUDA_MEM_FRACTION", raising=False)
    event = Mock()
    runner = SimpleNamespace()
    if not v2:
        runner.prepare_inputs_event = existing

    def init_device(self):
        self.model_runner = runner

    monkeypatch.setattr(Worker, "init_device", init_device)
    monkeypatch.setattr(torch.cuda, "Event", event)
    worker = IluWorker.__new__(IluWorker)
    worker.use_v2_model_runner = v2
    worker.parallel_config = SimpleNamespace(pipeline_parallel_size=pp_size)
    worker.init_device()
    if should_create:
        event.assert_called_once_with(blocking=True)
        assert runner.prepare_inputs_event is event.return_value
    else:
        event.assert_not_called()
        if v2:
            assert not hasattr(runner, "prepare_inputs_event")
        else:
            assert runner.prepare_inputs_event is existing
