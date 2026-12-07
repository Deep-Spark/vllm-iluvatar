"""Packed FP8 and native BF16 banks preserve expert ownership and pairing."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_iluvatar.models.step5.online_moe_loader import Step5OnlineExpertLoader


def fixture_banks(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    layers, banks, calls = {}, {}, []
    for index, dtype in [(3, torch.float8_e4m3fn), (88, torch.bfloat16)]:
        method = SimpleNamespace(
            _hidden_size=8,
            _intermediate_size=8,
            weight_block_size=(4, 4),
            _num_local_experts=2,
            _staging={},
            _conversions=0,
            _pending_units=lambda: 0,
            checkpoint_weight_dtype=dtype,
        )
        layer = SimpleNamespace(
            quant_method=method,
            moe_config=SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_size=1)),
            _map_global_expert_id_to_local_expert_id=lambda e: {1: 0, 3: 1}.get(e, -1),
        )

        def load(
            param,
            tensor,
            name,
            *,
            shard_id,
            expert_id,
            return_success,
            method=method,
            index=index,
        ):
            calls.append(
                (index, expert_id, shard_id, name.rsplit(".", 1)[-1], tensor.dtype)
            )
            if name.endswith("_weight"):
                method._conversions += 1
            return True

        for name in [
            "w13_weight",
            "w2_weight",
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
        ]:
            setattr(layer, name, SimpleNamespace(weight_loader=load, device="cpu"))
        layers[index] = layer
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            name = f"model.layers.{index}.moe.{proj}"
            banks[name + ".weight"] = torch.ones((4, 8, 8)).to(dtype)
            if dtype == torch.float8_e4m3fn:
                banks[name + ".weight_scale_inv"] = torch.ones(
                    (4, 2, 2), dtype=torch.float32
                )
    save_file(banks, str(tmp_path / "banks.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "banks.safetensors" for k in banks}})
    )
    return Step5OnlineExpertLoader(tmp_path, layers, 4), banks, calls


def test_mixed_banks_load_only_owned_experts_in_bounded_order(tmp_path, monkeypatch):
    loader, banks, calls = fixture_banks(tmp_path, monkeypatch)
    # Reverse the source stream: mates must be read from the safetensors index.
    assert list(loader.remaining_weights(reversed(list(banks.items())))) == []
    assert loader.completed == {3, 88}
    for index in [3, 88]:
        row = [c for c in calls if c[0] == index]
        assert {c[1] for c in row} == {1, 3}
        count = 6 if index == 3 else 3
        assert [c[1] for c in row] == [1] * count + [3] * count
        assert loader.layers[index].quant_method._conversions == 6
    assert all(
        c[4] == torch.bfloat16 and not c[3].endswith("scale_inv")
        for c in calls
        if c[0] == 88
    )
    assert len(loader.loaded_names) == 6


def test_native_bank_rejects_fp8_instead_of_silently_casting(tmp_path, monkeypatch):
    loader, banks, _ = fixture_banks(tmp_path, monkeypatch)
    name = "model.layers.88.moe.gate_proj.weight"
    with pytest.raises(ValueError, match="expected.*bfloat16"):
        list(loader.remaining_weights([(name, banks[name].to(torch.float8_e4m3fn))]))


def test_native_bank_rejects_unexpected_scales(tmp_path, monkeypatch):
    loader, _, _ = fixture_banks(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="unexpected checkpoint bank"):
        list(
            loader.remaining_weights(
                [
                    (
                        "model.layers.88.moe.gate_proj.weight_scale_inv",
                        torch.ones(4, 2, 2),
                    )
                ]
            )
        )


def test_native_bank_requires_all_mates_and_source_records(tmp_path, monkeypatch):
    loader, banks, _ = fixture_banks(tmp_path, monkeypatch)
    key = "model.layers.88.moe.up_proj.weight"
    loader.index.pop(key)
    name = "model.layers.88.moe.down_proj.weight"
    with pytest.raises(ValueError, match="missing checkpoint mates"):
        list(loader.remaining_weights([(name, banks[name])]))
    with pytest.raises(ValueError, match="incomplete source stream"):
        loader.finalize()
