# SPDX-License-Identifier: Apache-2.0
import re
from dataclasses import dataclass

_LAYER = re.compile(
    r"^((?:model\.)?(?:language_model\.)?(?:model\.)?layers\.)(\d+)(\..+)$"
)
_GATE = re.compile(
    r"^(?:(?:model|language_model)\.)*loop_region_gate_1_(\d+)\.(weight|bias)$"
)


@dataclass(frozen=True)
class GlmLoopLayout:
    prelude_layers: int
    loop_layers: int
    cycles: int
    coda_layers: int

    @classmethod
    def from_config(cls, config):
        return cls(
            config.loop_prelude_layers,
            config.loop_layers,
            config.loop_cycles,
            config.loop_coda_layers,
        )

    def __post_init__(self):
        if (
            min(self.prelude_layers, self.coda_layers) < 0
            or min(self.loop_layers, self.cycles) < 1
        ):
            raise ValueError(
                "GLM Loop requires valid region lengths and at least one cycle"
            )

    @property
    def physical_layers(self):
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def effective_layers(self):
        return self.first_coda_slot + self.coda_layers

    @property
    def first_loop_end(self):
        return self.prelude_layers + self.loop_layers

    @property
    def first_coda_slot(self):
        return self.prelude_layers + self.loop_layers * self.cycles

    @property
    def region_boundaries(self):
        return tuple(
            range(self.prelude_layers, self.first_coda_slot + 1, self.loop_layers)
        )

    def region_boundary_index(self, slot: int) -> int | None:
        offset = slot - self.prelude_layers
        region, within_region = divmod(offset, self.loop_layers)
        return region if within_region == 0 and 0 <= region <= self.cycles else None

    def slot_to_physical(self, slot: int) -> int:
        if not 0 <= slot < self.effective_layers:
            raise IndexError(slot)
        if slot < self.prelude_layers:
            return slot
        if slot < self.first_coda_slot:
            return self.prelude_layers + (slot - self.prelude_layers) % self.loop_layers
        return slot - (self.first_coda_slot - self.first_loop_end)

    def physical_to_slots(self, physical: int) -> tuple[int, ...]:
        if not 0 <= physical < self.physical_layers:
            raise IndexError(physical)
        if physical < self.prelude_layers:
            return (physical,)
        if physical < self.first_loop_end:
            return tuple(
                physical + cycle * self.loop_layers for cycle in range(self.cycles)
            )
        return (physical + self.first_coda_slot - self.first_loop_end,)

    def index_anchors(self, indexer_types: list[str]) -> tuple[int, ...]:
        """Map every slot to the effective slot that produces its logical Top-K."""
        anchor = None
        anchors = []
        for slot in range(self.effective_layers):
            physical = self.slot_to_physical(slot)
            if self.first_loop_end <= slot < self.first_coda_slot:
                anchors.append(anchors[physical])
                continue
            if indexer_types[physical] == "full":
                anchor = slot
            if anchor is None:
                raise ValueError("The first GLM Loop layer requires a full indexer")
            anchors.append(anchor)
        return tuple(anchors)


def remap_glm_loop_weight_name(name: str, layout: GlmLoopLayout) -> str | None:
    if match := _GATE.fullmatch(name):
        index, parameter = match.groups()
        return f"model.loop_damp_gates.{index}.{parameter}"
    if match := _LAYER.fullmatch(name):
        prefix, physical, suffix = match.groups()
        if int(physical) >= layout.physical_layers:
            return None
        return f"{prefix}{layout.physical_to_slots(int(physical))[0]}{suffix}"
    return name


def build_glm_mrope_axis_map(mrope_section: list[int]) -> tuple[int, ...]:
    remaining = list(mrope_section)
    axes = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return tuple(axes)


def expand_glm_loop_config(config) -> GlmLoopLayout:
    text = config.get_text_config()
    layout = GlmLoopLayout.from_config(text)
    if not hasattr(text, "_glm_loop_physical_num_hidden_layers"):
        if text.num_hidden_layers != layout.physical_layers:
            raise ValueError("GLM Loop region lengths must cover all physical layers")
        text._glm_loop_physical_num_hidden_layers = layout.physical_layers

    anchors = layout.index_anchors(text.indexer_types)
    text.index_topk_pattern = "".join(
        "F" if slot == anchor else "S" for slot, anchor in enumerate(anchors)
    )
    text.num_hidden_layers = layout.effective_layers
    return layout
