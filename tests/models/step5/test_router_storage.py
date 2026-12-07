"""CPU contracts for opt-in, lossless router storage compaction."""

import ast
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
STEP5 = ROOT / "vllm_iluvatar/models/step5"


class _GateBase(torch.nn.Module):
    def __init__(self, input_size=4096, output_size=32, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros(output_size, input_size, dtype=torch.float32),
            requires_grad=False,
        )
        self.weight.weight_loader = lambda p, w: p.data.copy_(w)
        self.bias = None
        self.is_unquantized = True
        self.out_dtype = torch.float32
        self.return_bias = kwargs.get("return_bias", True)

    def _return(self, output):
        return (output, None) if self.return_bias else output

    def forward(self, x):
        return self._return(torch.nn.functional.linear(x.float(), self.weight))


def _gate_class():
    tree = ast.parse((STEP5 / "native_layers.py").read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Step5GateLinear"
    )
    scope = {"torch": torch, "GateLinear": _GateBase}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
            "native_layers.py",
            "exec",
        ),
        scope,
    )
    return scope["Step5GateLinear"]


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_preserves_fp32_cpu_logits_and_layouts(compact, dtype):
    gate = _gate_class()(compact_weights=compact)
    original = torch.randn(gate.weight.shape).bfloat16().float()
    gate.weight.weight_loader(gate.weight, original)
    gate.prepare_native_weights()
    assert torch.equal(gate.weight.float(), original)
    assert torch.equal(gate._prepared_router_weight, original.bfloat16().t())
    assert torch.equal(gate._prepared_router_weight_nt, original.bfloat16())
    pointers = {
        p.untyped_storage().data_ptr()
        for p in [
            gate.weight,
            gate._prepared_router_weight,
            gate._prepared_router_weight_nt,
        ]
    }
    assert len(pointers) == (2 if compact else 3)
    x = torch.randn(3, 4096).to(dtype)
    output, bias = gate(x)
    assert bias is None
    assert torch.equal(output, torch.nn.functional.linear(x.float(), original))
    nn_pointer = gate._prepared_router_weight.untyped_storage().data_ptr()
    if compact:
        gate.prepare_native_weights()
        assert gate._prepared_router_weight.untyped_storage().data_ptr() == nn_pointer


def test_nonrepresentable_router_keeps_fp32_fallback():
    gate = _gate_class()(compact_weights=True)
    gate.weight.data.fill_(1.0 + 2**-20)
    original = gate.weight.detach().clone()
    gate.prepare_native_weights()
    assert not gate._router_weight_compacted
    assert gate.weight.dtype == torch.float32
    assert gate._prepared_router_weight_nt is None
    assert torch.equal(gate.weight, original)


def test_compact_router_rejects_reload_before_mutating():
    gate = _gate_class()(compact_weights=True)
    gate.prepare_native_weights()
    original = gate.weight.detach().clone()
    with pytest.raises(RuntimeError, match="fresh model"):
        gate.weight.weight_loader(gate.weight, torch.ones_like(original))
    assert torch.equal(gate.weight, original)


def test_compact_option_is_explicit_boolean():
    with pytest.raises(TypeError, match="boolean"):
        _gate_class()(compact_weights="false")
