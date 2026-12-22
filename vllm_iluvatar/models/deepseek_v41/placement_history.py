"""Owner-only physical Top6 counts in an isolated 16K diagnostic run."""

import json
import re
from collections import Counter
from pathlib import Path

import torch

counter = Counter()


def record(directory, rank, name, sizes, ids):
    if tuple(sizes) != (16384,) * 8:
        return
    mark = Path(directory) / "window"
    if not mark.exists():
        return
    window = int(mark.read_text())
    layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
    assert 0 <= layer < 20 and ids.shape == (16384, 6)
    from .dp8_static_placement import get_placement

    physical = get_placement().physical_experts[layer]
    counts = torch.bincount(ids.reshape(-1).long(), minlength=physical).cpu().tolist()
    if len(counts) != physical or sum(counts) != 16384 * 6:
        raise ValueError((layer, physical, len(counts)))
    key = window, layer
    with (Path(directory) / f"rank{rank}.jsonl").open("a") as f:
        f.write(
            json.dumps([window, counter[key], layer, counts], separators=(",", ":"))
            + "\n"
        )
    counter[key] += 1
