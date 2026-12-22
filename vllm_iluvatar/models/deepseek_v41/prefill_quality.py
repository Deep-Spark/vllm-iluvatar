"""Capture P21 activations during the common-prefix warmup, outside timed windows."""

import os
from pathlib import Path

import torch
from vllm.distributed import get_dp_group
from vllm.forward_context import get_forward_context

from .dp8_fast_ops import FfnStripOutput


def sample_prefix(model, positions, input_ids, hidden, residual):
    if getattr(model, "_prefill_sample_done", False):
        return
    directory = os.getenv("DP8_QUALITY_DIR")
    if (
        not directory
        or input_ids is None
        or get_forward_context().attn_metadata is None
    ):
        return
    budget = int(os.environ["DP8_QUALITY_BUDGET"])
    if positions.numel() != budget or int(positions[0]) != 32768:
        return
    if int(positions[-1]) != 32768 + budget - 1:
        return
    rank = get_dp_group().rank_in_group
    if isinstance(hidden, FfnStripOutput):
        hidden = hidden.materialize()
    # Include rows on both sides of every 256-token tile boundary.
    boundary = torch.arange(0, budget, 256, device=positions.device)
    rows = torch.cat((boundary, boundary + 127, boundary + 255)).sort().values
    saved = {
        "input_ids": input_ids.flatten().cpu(),
        "positions": positions.flatten().cpu(),
        "layer19_ffn": hidden[rows, ..., ::16].float().cpu(),
        "layer19_residual": residual[rows, ..., ::16].float().cpu(),
    }
    path = Path(directory) / f"layer19-rank{rank}.pt"
    torch.save(saved, path)
    model._prefill_sample_done = True


def sample_suffix(directory, positions, input_ids, hidden, residual):
    import hashlib

    if positions.numel() != 16384 or input_ids is None:
        return
    dst = Path(directory)
    if not (dst / "capture-suffix").exists():
        return
    p = positions.detach().flatten().cpu()
    ids = input_ids.detach().flatten().cpu()
    # A long-prefill scheduler may split the same suffix between two steps.
    # Identify a stable 32-token span 1024 tokens into a unique suffix.
    for begin in torch.nonzero(p == 128000).flatten().tolist():
        if not torch.equal(
            p[begin : begin + 32], torch.arange(128000, 128032, dtype=p.dtype)
        ):
            continue
        digest = hashlib.sha256(
            ids[begin : begin + 32].contiguous().numpy().tobytes()
        ).hexdigest()
        path = dst / ("suffix-" + digest + ".pt")
        if path.exists():
            continue
        rows = [begin + i for i in (0, 3, 7, 15, 23, 31)]
        if isinstance(hidden, FfnStripOutput):
            # Avoid allocating a full 16K BF16 materialization in calibration.
            pieces = []
            offset = 0
            for strip in hidden.rs_strips:
                piece = strip[rows]
                width = piece.shape[-1]
                if hidden.shared0 is not None and hidden.shared1 is not None:
                    shared_rows = torch.stack(
                        [
                            (
                                hidden.shared0[i]
                                if i < hidden.t_split
                                else hidden.shared1[i - hidden.t_split]
                            )[offset : offset + width]
                            for i in rows
                        ]
                    )
                    piece = piece + shared_rows
                elif hidden.shared0 is not None:
                    piece = piece + hidden.shared0[rows, offset : offset + width]
                elif hidden.shared1 is not None:
                    piece = piece + hidden.shared1[rows, offset : offset + width]
                pieces.append(piece)
                offset += width
            sampled = torch.cat(pieces, dim=-1)
        else:
            sampled = hidden[rows]
        torch.save(
            {
                "layer19_ffn": sampled[..., ::64].float().cpu(),
                "layer19_residual": residual[rows, ..., ::64].float().cpu(),
            },
            path,
        )


def compare_moe(directory, layer, rank, tokens, candidate, reference, repeat):
    import json

    def distances(x, y):
        # Sample all rows and every eighth hidden channel.
        a = x[..., ::8].float().flatten()
        b = y[..., ::8].float().flatten()
        return dict(
            finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
            rel_l2=((a - b).norm() / b.norm()).item(),
            max_abs=(a - b).abs().max().item(),
            cosine=torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
        )

    record = dict(
        layer=layer,
        rank=rank,
        tokens=tokens,
        candidate=distances(candidate, reference),
        aa=distances(repeat, reference),
    )
    (Path(directory) / f"moe-{layer}-rank{rank}.json").write_text(json.dumps(record))
