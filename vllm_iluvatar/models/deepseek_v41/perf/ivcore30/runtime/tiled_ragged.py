"""Bound the temporary padding in DP all-gatherv and reduce-scatterv.

Each collective includes all ranks and preserves rank order, including empty
contributions. The destination contains exactly the compact live rows.
"""

import math
from itertools import accumulate

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

tile_mb = int(dp8_getenv("DP8_RAGGED_TILE_MB", "0"))


def rows_per_tile(tensor, sizes, mb):
    if mb <= 0 or len(sizes) != 8 or len(set(sizes)) == 1:
        return 0
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if not is_ivcore30():
        return 0
    try:
        from vllm.config import get_current_vllm_config

        cfg = get_current_vllm_config()
    except Exception:
        cfg = None
    if cfg is not None and not is_ilu_dsv41_config(cfg):
        return 0
    bytes_per_group_row = 8 * math.prod(tensor.shape[1:]) * tensor.element_size()
    rows = max(1, (mb * 1024**2) // max(1, bytes_per_group_row))
    return rows if max(sizes) > rows else 0


def all_gather(tensor, sizes, rank, rows, gather):
    tail = tuple(tensor.shape[1:])
    offsets = list(accumulate([0, *sizes]))
    output = tensor.new_empty((offsets[-1], *tail))
    tmp = tensor.new_empty((len(sizes) * rows, *tail))
    local = tensor.new_empty((rows, *tail))
    for lo in range(0, max(sizes), rows):
        length = min(rows, max(sizes) - lo)
        send = local[:length]
        send.zero_()
        live = max(0, min(sizes[rank] - lo, length))
        if live:
            send[:live].copy_(tensor[lo : lo + live])
        recv = tmp[: len(sizes) * length]
        gather(recv, send)
        for i, size in enumerate(sizes):
            live = max(0, min(size - lo, length))
            if live:
                start = offsets[i] + lo
                output[start : start + live].copy_(recv[i * length : i * length + live])
    return output


def reduce_scatter(tensor, sizes, rank, rows, reduce):
    tail = tuple(tensor.shape[1:])
    offsets = list(accumulate([0, *sizes]))
    output = tensor.new_empty((sizes[rank], *tail))
    tmp = tensor.new_empty((len(sizes) * rows, *tail))
    local = tensor.new_empty((rows, *tail))
    for lo in range(0, max(sizes), rows):
        length = min(rows, max(sizes) - lo)
        send = tmp[: len(sizes) * length]
        send.zero_()
        for i, size in enumerate(sizes):
            live = max(0, min(size - lo, length))
            if live:
                start = offsets[i] + lo
                send[i * length : i * length + live].copy_(tensor[start : start + live])
        recv = local[:length]
        reduce(recv, send)
        live = max(0, min(sizes[rank] - lo, length))
        if live:
            output[lo : lo + live].copy_(recv[:live])
    return output
