"""Frozen static replicas: logical routing384 -> per-layer physical storage, no EPLB.

Storage/loader IDs name physical slots; gate/Top6 still operate on 384 logical
experts. No weights move in forward. Each valid route chooses exactly one copy.
"""

import hashlib
import json
import re
from pathlib import Path
from types import MethodType

import torch
import triton
import triton.language as tl

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import (
    dp8_getenv,
    dp8_option_value,
)

_PLAN = None
_EXPERT = re.compile(
    r"(^|\.)layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale|weight_scale)$"
)


@triton.jit(
    do_not_specialize=[
        "NUMEL",
        "WIDTH",
        "LAYER",
        "SOURCE",
        "ROW_OFFSET",
        "S0",
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "S6",
        "S7",
    ]
)
def _map_replicas(
    ids,
    table,
    copies,
    output,
    NUMEL,
    TOPK: tl.constexpr,
    WIDTH,
    LAYER,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    SOURCE,
    ROW_OFFSET,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(ids + offset, offset < NUMEL, other=-1).to(tl.int32)
    valid = (offset < NUMEL) & (logical >= 0) & (logical < 384)
    row = offset // TOPK + ROW_OFFSET
    if SOURCE >= 0:
        key = row.to(tl.int64) + SOURCE * 104729
    else:
        sizes = (S0, S1, S2, S3, S4, S5, S6, S7)
        source = tl.full((BLOCK,), 0, tl.int64)
        local_row = row.to(tl.int64)
        start = 0
        for peer in tl.static_range(8):
            inside = (row >= start) & (row < start + sizes[peer])
            source = tl.where(inside, peer, source)
            local_row = tl.where(inside, row - start, local_row)
            start += sizes[peer]
        key = local_row + source * 104729
    key = (
        key * 1103515245 + (logical.to(tl.int64) + 1) * 12345 + (LAYER + 1) * 12345
    ) & 2147483647
    count = tl.load(copies + logical, valid, other=1)
    choice = key % count
    physical = tl.load(table + logical * WIDTH + choice, valid, other=-1)
    tl.store(output + offset, physical, offset < NUMEL)


def map_routes(ids, table, copies, layer, sizes, source=-1, row_offset=0):
    assert len(sizes) == 8 and all(n >= 0 for n in sizes)
    assert ids.ndim == 2 and ids.shape[1] == 6 and ids.is_contiguous()
    if row_offset == 0 and ids.shape[0] == (
        sum(sizes) if source == -1 else sizes[source]
    ):
        pass
    else:
        assert (
            source >= 0
            and row_offset >= 0
            and row_offset + ids.shape[0] <= sizes[source]
        )
    output = torch.empty_like(ids)
    if ids.numel():
        _map_replicas[(triton.cdiv(ids.numel(), 256),)](
            ids,
            table,
            copies,
            output,
            ids.numel(),
            6,
            table.shape[1],
            layer,
            *sizes,
            source,
            row_offset,
            256,
            num_warps=4,
        )
    return output


class Placement:
    def __init__(self, path, expected_sha256, case):
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        assert self.sha256 == expected_sha256
        document = json.loads(raw)
        assert case == "static_mixed"
        assert document["history_sha256"] != document["holdout_sha256"]
        self.forward = document["physical_to_logical"]
        self.copies = document["logical_copy_counts"]
        self.extra = document["extra_by_layer"]
        assert len(self.extra) == len(self.forward) == len(self.copies) in (20, 40)
        assert all(e in (0, 8, 16, 24, 32) for e in self.extra)
        self.slots = [48 + e // 8 for e in self.extra]
        self.physical_experts = [384 + e for e in self.extra]
        self.inverse = []
        for layer, (forward, copies) in enumerate(zip(self.forward, self.copies)):
            assert len(forward) == self.physical_experts[layer] and set(forward) == set(
                range(384)
            )
            inverse = [
                [i for i, e in enumerate(forward) if e == logical]
                for logical in range(384)
            ]
            assert list(map(len, inverse)) == copies
            self.inverse.append(inverse)
        self.case, self.loaded = case, {}

    def ensure_layer(self, layer: int) -> None:
        """Extend beyond the frozen 20-layer table with identity mappings."""
        assert layer >= 0
        # Target layers occupy 0..39. DSpark draft layers start at 40 and keep
        # their own expert layout.
        if layer >= 40:
            return
        while len(self.forward) <= layer:
            self.extra.append(0)
            self.forward.append(list(range(384)))
            self.copies.append([1] * 384)
            self.slots.append(48)
            self.physical_experts.append(384)
            self.inverse.append([[i] for i in range(384)])

    def physical_names(self, name, rank):
        match = _EXPERT.search(name)
        if match is None or int(match[2]) >= len(self.forward):
            return (name,)
        layer, logical = int(match[2]), int(match[3])
        assert 0 <= logical < 384
        start, end = match.span(3)
        return tuple(
            name[:start] + str(p) + name[end:]
            for p in self.inverse[layer][logical]
            if p // self.slots[layer] == rank
        )

    def record_weight(self, name, tensor, rank):
        match = _EXPERT.search(name)
        if match is None or int(match[2]) >= len(self.forward):
            return
        layer, logical = int(match[2]), int(match[3])
        local = [
            p for p in self.inverse[layer][logical] if p // self.slots[layer] == rank
        ]
        if not local:
            return
        from vllm_iluvatar.model_executor.model_loader.ilu_paired_weights import (
            DeferredCheckpointTensor,
        )

        audit_tensor = (
            tensor.reference.read(tensor.readers)
            if isinstance(tensor, DeferredCheckpointTensor)
            else tensor
        )
        raw = (
            audit_tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        )
        component = f"{match[4]}.{'weight' if match[5] == 'weight' else 'scale'}"
        for physical in local:
            key = f"{layer}:{physical % self.slots[layer]}:{component}"
            assert key not in self.loaded, ("Duplicate physical component", key)
            self.loaded[key] = dict(
                logical_expert=logical,
                physical_expert=physical,
                source_name=name,
                source_dtype=str(tensor.dtype),
                source_shape=list(tensor.shape),
                source_sha256=hashlib.sha256(raw).hexdigest(),
            )

    def save_audit(self, rank):
        expected = {
            f"{layer}:{slot}:{part}.{kind}"
            for layer in range(len(self.forward))
            for slot in range(self.slots[layer])
            for part in ("w1", "w2", "w3")
            for kind in ("weight", "scale")
        }
        assert set(self.loaded) == expected, (
            "Incomplete physical weight load",
            expected - set(self.loaded),
        )
        audit_dir = dp8_getenv("DP8_STATIC_AUDIT_DIR")
        if audit_dir:
            root = Path(audit_dir)
            root.mkdir(parents=True, exist_ok=True)
            (root / f"rank{rank}.json").write_text(
                json.dumps(
                    dict(
                        rank=rank,
                        table_sha256=self.sha256,
                        case=self.case,
                        slots_per_rank=self.slots,
                        logical_experts=384,
                        physical_experts=self.physical_experts,
                        components=self.loaded,
                        audit_scope="Checkpoint payloads assigned to every physical slot; source hashes checked across copies",
                    ),
                    indent=2,
                )
                + "\n"
            )


_DEFAULT_PLACEMENT_JSON = (
    Path(__file__).resolve().with_name("dp8_learned_placement.json")
)
_DEFAULT_PLACEMENT_SHA256 = (
    "0f5300f297a192666c7732b8315cf393eeac3f853a45b01a1d5e6f1d5293ce4d"
)


def get_placement():
    spec = dp8_getenv("DP8_STATIC_PLACEMENT")
    policy = dp8_getenv("DP8_STATIC_POLICY")
    if not spec and not policy:
        return None
    global _PLAN
    if _PLAN is None:
        key = "DP8_STATIC_PLACEMENT"
        if dp8_getenv("DP8_8K_PLACEMENT"):
            from vllm.config import get_current_vllm_config

            budget = get_current_vllm_config().scheduler_config.max_num_batched_tokens
            if budget == 8192:
                key = "DP8_8K_PLACEMENT"
        val = dp8_getenv(key)
        if not val or val in ("1", "default", "builtin"):
            path = str(_DEFAULT_PLACEMENT_JSON)
            sha = dp8_getenv(key + "_SHA256", _DEFAULT_PLACEMENT_SHA256)
        else:
            path = val
            sha = dp8_option_value(key + "_SHA256")
        _PLAN = Placement(path, sha, policy or "static_mixed")
    return _PLAN


def bind_router(owner, prefix):
    plan = get_placement()
    runner = owner.experts
    cfg = runner.moe_config
    assert (
        cfg.tp_size == 1 and cfg.dp_size == 8 and cfg.ep_size == 8 and cfg.pcp_size == 1
    )
    layer = int(re.search(r"layers\.(\d+)\.", prefix + ".").group(1))
    assert 0 <= layer < len(plan.forward)
    assert (
        cfg.num_experts == plan.physical_experts[layer]
        and cfg.num_local_experts == plan.slots[layer]
        and not cfg.is_sequence_parallel
    )
    assert type(runner._quant_method).__name__ == "IluMxfp4MoEMethod"
    assert owner.gate.weight.shape[0] == 384
    router = runner.router
    assert router.eplb_state is None and not runner._ilu_elastic_ep
    # Factory storage IDs are physical. Router input scores remain logical.
    router.global_num_experts = 384
    layer = int(re.search(r"layers\.(\d+)\.", prefix + ".").group(1))
    assert 0 <= layer < len(plan.forward)
    width = max(plan.copies[layer])
    table = [v + [-1] * (width - len(v)) for v in plan.inverse[layer]]
    owner.register_buffer(
        "_dp8_replica_table",
        torch.tensor(table, dtype=torch.int32, device=owner.gate.weight.device),
        persistent=False,
    )
    owner.register_buffer(
        "_dp8_replica_counts",
        torch.tensor(
            plan.copies[layer], dtype=torch.int32, device=owner.gate.weight.device
        ),
        persistent=False,
    )
    owner._dp8_route_sizes = None
    owner._dp8_route_source_rank = -1
    owner._dp8_route_row_offset = 0

    def map_ids(self, ids):
        assert owner._dp8_route_sizes is not None, (
            "Static replica routing requires AG/RS source sizes"
        )
        return map_routes(
            ids.contiguous(),
            owner._dp8_replica_table,
            owner._dp8_replica_counts,
            layer,
            owner._dp8_route_sizes,
            owner._dp8_route_source_rank,
            owner._dp8_route_row_offset,
        )

    router._apply_eplb_mapping = MethodType(map_ids, router)
