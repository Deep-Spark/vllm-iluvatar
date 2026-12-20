# SPDX-License-Identifier: Apache-2.0
"""Order shared Engram mappings during TG300 checkpoint loading."""

from copy import copy
from functools import partial

import torch
import torch.distributed as dist

from ...engram import EngramEmbedding
from . import settings


def bind_shared_load(model):
    embeddings = [
        layer
        for layer in model.modules()
        if isinstance(layer, EngramEmbedding) and layer.dp_shared_memory
    ]
    if not embeddings:
        return
    group = embeddings[0]._shared_group
    if group.world_size <= 1:
        return
    # Agree once per model before changing the checkpoint collective sequence.
    enabled = torch.tensor([int(settings.DSV41_SERIAL_ENGRAM)], device="cpu")
    dist.all_reduce(enabled, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if enabled.item():
        for layer in embeddings:
            layer.load_from_checkpoint = partial(_load_serial, layer)


def _load_serial(layer, path, prefix):
    group = layer._shared_group
    # Stage both views privately. The ordinary mapper must not enter its own
    # collectives while peers are waiting for their turn.
    local = copy(layer)
    local._shared_group = None
    local._regions = []
    for rank in range(group.world_size):
        error = None
        if rank == group.rank_in_group:
            try:
                torch.cuda.empty_cache()
                sizes = EngramEmbedding.load_from_checkpoint(local, path, prefix)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        errors = [None] * group.world_size
        dist.all_gather_object(errors, error, group=group.cpu_group)
        if errors[rank] is not None:
            # Do not keep registered mappings alive through the traceback.
            del local
            raise RuntimeError(f"Engram {prefix} rank {rank}: {errors[rank]}")
    layer.weight, layer.scale = local.weight, local.scale
    layer._dev_weight, layer._dev_scale = local._dev_weight, local._dev_scale
    layer._regions.extend(local._regions)
    return sizes
