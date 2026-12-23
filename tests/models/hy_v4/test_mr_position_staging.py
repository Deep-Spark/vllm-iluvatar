# SPDX-License-Identifier: Apache-2.0
"""Packed host positions survive staged writes and clearing between steps."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.mm import rope
from vllm.v1.worker.gpu.model_states import init_model_state, resolve_model_state_cls
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from tests.conftest import requires_cuda
from vllm_iluvatar.models.hy_v4.model_state import (
    HYV4VLModelState,
    PackedPositionWrites,
)
from vllm_iluvatar.models.hy_v4.vl_model import HYV4VLForConditionalGeneration


def _vl_model(config):
    model = HYV4VLForConditionalGeneration.__new__(HYV4VLForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model_config = config
    return model


@requires_cuda
def test_packed_positions_apply_and_clear():
    writes = PackedPositionWrites(
        rope.RopeState(3, 1, 32, 32, torch.device("cuda")).prefill_positions
    )
    writes.stage_write(0, 2, np.array([10, 11, 12], dtype=np.int64))
    writes.stage_write(1, 0, [20, 21])
    writes.stage_write(2, 0, [30])
    writes.apply_write()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        writes.target.gpu[0, 2:5].cpu(), torch.tensor([10, 11, 12], dtype=torch.int32)
    )
    torch.testing.assert_close(
        writes.target.gpu[1, :2].cpu(), torch.tensor([20, 21], dtype=torch.int32)
    )
    assert writes.target.gpu[2, 0].item() == 30
    assert not writes._position_chunks
    writes.stage_write(0, 2, [40])
    writes.apply_write()
    torch.cuda.synchronize()
    assert writes.target.gpu[0, 2].item() == 40
    assert writes.target.gpu[0, 3].item() == 11
    writes.apply_write()  # No stale writes are replayed.


@requires_cuda
def test_packed_positions_overflow_and_empty():
    writes = PackedPositionWrites(
        rope.RopeState(3, 1, 32, 32, torch.device("cuda")).prefill_positions
    )
    with pytest.raises(OverflowError, match="int32"):
        writes.stage_write(0, 0, np.array([2**40], dtype=np.int64))
    writes.stage_write(0, 0, [])
    assert not writes._position_chunks


@pytest.mark.parametrize(
    "model_type,uses_mrope,mr,uva,packed",
    [
        ("hy_v4", True, True, True, True),
        ("hy_v4", True, True, False, False),
        ("hy_v4", True, False, True, False),
        ("hy_v4", False, True, True, False),
        ("hy_v4_flash", True, True, True, False),
    ],
)
def test_v2_position_staging_dispatch(
    monkeypatch, model_type, uses_mrope, mr, uva, packed
):
    from vllm.utils import platform_utils
    from vllm.v1.worker.gpu.model_states import default

    from vllm_iluvatar.ilu_util import arch

    config = SimpleNamespace(
        uses_mrope=uses_mrope,
        hf_text_config=SimpleNamespace(model_type=model_type),
    )
    monkeypatch.setattr(arch, "is_ivcore11", lambda: mr)
    monkeypatch.setattr(platform_utils, "is_uva_available", lambda: uva)
    cls = resolve_model_state_cls(
        SimpleNamespace(model_config=config), _vl_model(config)
    )
    assert cls is (HYV4VLModelState if packed else DefaultModelState)
    assert default.get_rope_state is rope.get_rope_state


def test_other_models_keep_default_state_selection():
    from vllm_iluvatar.models.hy_v4.model import HYV4ForCausalLM
    from vllm_iluvatar.models.hy_v4_flash.model import HYV4FlashForCausalLM

    for cls in (HYV4ForCausalLM, HYV4FlashForCausalLM):
        assert not hasattr(cls, "get_model_state_cls")


@requires_cuda
def test_v2_model_state_staging_matches_default():
    from vllm.utils.platform_utils import is_uva_available

    from vllm_iluvatar.ilu_util.arch import is_ivcore11

    if not is_ivcore11() or not is_uva_available():
        pytest.skip("HY4 packed positions require MR and UVA")

    device = torch.device("cuda")
    config = SimpleNamespace(
        uses_mrope=True,
        mrope_num_dims=3,
        max_model_len=64,
        hf_text_config=SimpleNamespace(model_type="hy_v4"),
        get_inputs_embeds_size=lambda: 16,
        dtype=torch.bfloat16,
        enable_prompt_embeds=True,
    )
    cfg = SimpleNamespace(
        model_config=config,
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=32),
    )
    model = _vl_model(config)
    state = init_model_state(cfg, model, None, device)
    ref = DefaultModelState(cfg, model, None, device)
    assert isinstance(state, HYV4VLModelState)
    assert state._position_writes.target is state.rope_state.prefill_positions

    def positions(tokens, features):
        assert [f.modality for f in features] == ["image"]
        row = torch.arange(len(tokens))
        return torch.stack([row, row + 3, row + 7]), 7

    model.get_mrope_input_positions = positions
    for slots in ((3, 0, 2), (0, 3, 1)):
        for current in (ref, state):
            for slot in slots:
                request = SimpleNamespace(
                    req_id=str(slot),
                    prefill_token_ids=[0] * (11 + slot),
                    mm_features=[
                        SimpleNamespace(modality=m) for m in ("image", "prompt_embeds")
                    ],
                    prompt_embeds=torch.ones(2, 16, dtype=torch.bfloat16),
                    prompt_is_token_ids=None,
                )
                current.add_request(slot, request)
            current.apply_staged_writes()
            current.rope_state.prepare_positions(
                torch.tensor(slots, device=device, dtype=torch.int32),
                torch.tensor([0, 3, 5, 8], device=device, dtype=torch.int32),
                torch.tensor([11, 12, 13, 14], device=device, dtype=torch.int32),
                torch.tensor([11, 3, 1, 13], device=device, dtype=torch.int32),
            )
        torch.cuda.synchronize()
        for slot in slots:
            assert str(slot) in state.prompt_embeds_state.gpu_tensors
            assert torch.equal(
                state.rope_state.read_prefill_positions(slot, 11 + slot),
                ref.rope_state.read_prefill_positions(slot, 11 + slot),
            )
        assert torch.equal(
            state.rope_state.get_positions(8), ref.rope_state.get_positions(8)
        )
