# SPDX-License-Identifier: Apache-2.0
"""Offline DSv4.1 writeback layout check. Never starts a worker or a Store."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    layout,
    logical,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
    ConnectorRolePolicy,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
    effective_pp_producers,
    tp_sizes_compatible,
    validate_decode_pp_split,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.logical_kv_capability import (
    resolve_logical_kv_capability,
)
from vllm_iluvatar.models.deepseek_v41.pp_plan import _rank_needs

WIDTH = 1024
HASH_BLOCK = 256
P_SPLIT = (2, 3, 3, 3, 3, 2, 3, 21)
# A page on each TP replica, not one fraction of a single-head latent vector.
# This checker intentionally covers only the i4g32 + split indexer recipe.
MAIN = "i4g32"
INDEX = "int8_indexer_split"


@dataclass(frozen=True)
class Side:
    dp: int
    tp: int
    layers: tuple[int, ...]

    def validate(self, depth):
        if (
            not self.layers
            or sum(self.layers) != depth
            or any(
                type(i) is not int or i <= 0 for i in (self.dp, self.tp, *self.layers)
            )
        ):
            raise ValueError("invalid DP, TP or PP layer counts")

    @property
    def split(self):
        return ",".join(map(str, self.layers))


def _extract_text_config(spec):
    if not isinstance(spec, dict):
        raise ValueError("expected JSON object for model config")
    if "text_config" in spec:
        raw_text = spec["text_config"]
        if not isinstance(raw_text, dict):
            raise ValueError("invalid text_config in model config")
        fields = dict(raw_text)
        fields.setdefault("model_type", spec.get("model_type"))
    else:
        fields = dict(spec)
    required = (
        "num_hidden_layers",
        "kv_source_layer_ids",
        "index_source_layer_ids",
        "compress_ratios",
    )
    missing = [key for key in required if key not in fields or fields[key] is None]
    if missing:
        raise ValueError(
            f"missing required DeepSeek V4.1 config keys: {', '.join(missing)}"
        )
    if type(fields["num_hidden_layers"]) is not int or fields["num_hidden_layers"] <= 0:
        raise ValueError("unsupported num_hidden_layers in model config")
    for list_key in (
        "kv_source_layer_ids",
        "index_source_layer_ids",
        "compress_ratios",
    ):
        if not isinstance(fields[list_key], (list, tuple)) or any(
            type(v) is not int for v in fields[list_key]
        ):
            raise ValueError(f"unsupported {list_key} in model config")
    return fields


def _head_dims(spec):
    fields = _extract_text_config(spec)
    head_dim = fields.get("head_dim", 512)
    index_head_dim = fields.get("index_head_dim", 128)
    if (
        type(head_dim) is not int
        or head_dim <= 0
        or head_dim % 32 != 0
        or type(index_head_dim) is not int
        or index_head_dim <= 0
    ):
        raise ValueError("unsupported head_dim or index_head_dim in model config")
    return head_dim, index_head_dim


def model(spec):
    """Resolve DeepSeek V4.1 layout dynamically via ``resolve_logical_kv_capability``."""
    fields = _extract_text_config(spec)
    _head_dims(spec)
    probe_cfg = SimpleNamespace(
        use_v2_model_runner=True,
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_producer",
            kv_connector="IluNixlPushConnector",
            kv_connector_extra_config={},
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(**fields)),
    )
    capability = resolve_logical_kv_capability(probe_cfg)
    if (
        capability is None
        or not capability.supports_logical_store
        or capability.layout is None
    ):
        raise ValueError("expected DeepSeek V4.1 text config")
    info = capability.layout
    depth = info.num_hidden_layers
    sources = info.kv_source_layers
    index_sources = info.index_source_layers
    if (
        not capability.has_valid_compression_shape
        or not sources
        or not set(sources).issubset(index_sources)
        or tuple(sorted(set(index_sources))) != index_sources
        or any(i < 0 or i >= depth for i in index_sources)
        or any(info.compress_ratios[s] not in (1, 2) for s in sources)
    ):
        raise ValueError("unsupported KV compression, source layers or head dimensions")
    return replace(info, main_kv_format=MAIN, indexer_kv_layout="split")


def configuration(side, decode, hf, *, heterogeneous=False):
    fields = _extract_text_config(hf)
    return SimpleNamespace(
        use_v2_model_runner=True,
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(**fields)),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=side.tp,
            pipeline_parallel_size=len(side.layers),
            data_parallel_size=side.dp,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        kv_events_config=None,
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_consumer" if decode else "kv_both",
            kv_connector_extra_config=dict(
                logical_store_id="offline",
                ilu_enable_heterogeneous_store=heterogeneous,
                enable_lookup=not decode,
                save_decode_cache=decode,
                contribute_memory=not decode,
            ),
        ),
    )


def page(info, layer, indexer, replica, *, head_dim=512, index_head_dim=128):
    name = f"language_model.model.layers.{layer}.attn"
    tps = info.compress_ratios[layer]
    if indexer:
        name += ".indexer.k_cache"
        rows = 512
        planes = {"payload": index_head_dim * rows, "index_scale": 4 * rows}
    else:
        codec = layout._resolve_dsv41_quant_format(MAIN)
        rows = codec.rows_per_page(head_dim)
        planes = {
            "payload": codec.payload_bytes(head_dim) * rows,
            "main_scale": codec.scale_page_bytes(head_dim),
        }
    return logical.member(
        name,
        info.kv_source_layers,
        replica,
        rows * tps,
        tps,
        "torch.uint8",
        INDEX if indexer else MAIN,
        planes,
    )


def project(info, side, decode, *, head_dim=512, index_head_dim=128):
    """Use the model PP planner for the first stranded group on each P stage."""
    groups = []
    for pp, end in enumerate(accumulate(side.layers)):
        start = end - side.layers[pp]
        stop = end if decode else min(end, info.kv_layer_end)
        if start >= stop:
            continue
        fwd, _, _ = _rank_needs(
            start,
            stop,
            info.kv_source_layers,
            info.index_source_layers,
            info.compress_ratios,
        )
        if decode and fwd is not None:
            raise ValueError("decode cannot consume a P forwarder")
        layers = [layer for layer in info.kv_source_layers if start <= layer < stop]
        if fwd is not None:
            layers.insert(0, fwd)
        for layer in layers:
            for indexer in (False, True):
                groups.append(
                    (
                        pp,
                        layer,
                        page(
                            info,
                            layer,
                            indexer,
                            layer == fwd,
                            head_dim=head_dim,
                            index_head_dim=index_head_dim,
                        ),
                    )
                )
    # Preserve empty local groups. The namespace must not depend on PP or order.
    stages = [
        tuple((m,) if rank == pp else () for pp, _, m in groups)
        for rank in range(len(side.layers))
    ]
    manifest = logical.build_manifest(
        stages,
        info.kv_source_layers,
        model="dsv41",
        revision="offline",
        cache_prefix="check",
        hash_size=HASH_BLOCK,
        hash_algo="sha256",
    )
    return groups, manifest


def pattern(name, slot, plane, size):
    return hashlib.shake_128(f"{name}/{slot}/{plane}".encode()).digest(size)


def transfer(projection, side, store, *, publish):
    """Read/write strided CPU pages via production Store descriptors and keys.

    Use independent allocation strides and block numbers on P and D. A synthetic
    integer offset is relative to a bytearray, never a host/device pointer.
    """
    groups, manifest = projection
    counts = 0
    for tp in range(side.tp):
        for gid, (pp, layer, member) in enumerate(groups):
            item = member.page
            bs = item.block_size
            chunks = [(i, i + bs) for i in range(0, WIDTH, bs)]
            ids = list(range(1, len(chunks) + 1))
            if not publish:
                ids.reverse()
            regions = []
            arrays = []
            scale = "index_scale" if item.name.endswith(".k_cache") else "main_scale"
            for plane, size in (("payload", item.payload), (scale, item.scale)):
                pad = 3 + tp + pp + (1 if publish else 7)
                stride = size + pad + 1
                buf = bytearray([0xA5]) * ((len(ids) + 1) * stride)
                regions.append(
                    layout.StoreRegion(
                        plane,
                        item.name,
                        0,
                        len(buf),
                        pad,
                        stride,
                        size,
                    )
                )
                arrays.append(buf)
            db = layout.ChunkedTokenDatabase(
                layout.KeyMetadata("dsv41", tp, 0, 0, pp, gid), bs, HASH_BLOCK
            )
            view = layout.LogicalStoreLayout(
                db, [member], {item.name: regions}, manifest, manifest.required[gid]
            )
            shards = view.put_shard_ids if publish else view.local_shard_ids
            if not shards:
                continue
            addrs, sizes, _ = view.prepare_values(chunks, ids, [shards[0]] * len(ids))
            expected = [buf.copy() for buf in arrays]
            for i, bid in enumerate(ids):
                for j, region in enumerate(regions):
                    start = region.base_addr + bid * region.block_stride_bytes
                    expected[j][start : start + region.page_bytes] = pattern(
                        item.name, i, region.plane, region.page_bytes
                    )
            if publish:
                arrays = [buf.copy() for buf in expected]
            for i, (row, lens) in enumerate(zip(addrs, sizes, strict=True)):
                # Same chain for one modeled session. DP selects an endpoint,
                # never an extra shard or a page multiplier in a cache key.
                h = hashlib.sha256(str(chunks[i][1]).encode()).digest()
                key = view.key_for(shards[0], h)
                if publish:
                    parts = tuple(
                        bytes(buf[a : a + n])
                        for buf, a, n in zip(arrays, row, lens, strict=True)
                    )
                    if store.setdefault(key, parts) != parts:
                        raise ValueError("different TP replicas cannot share a key")
                else:
                    if key not in store or tuple(map(len, store[key])) != tuple(lens):
                        raise ValueError(
                            f"missing or short logical page for layer {layer}"
                        )
                    for buf, a, part in zip(arrays, row, store[key], strict=True):
                        buf[a : a + len(part)] = part
                counts += 1
            if arrays != expected:
                raise ValueError(
                    f"payload, scale or padding differs at PP{pp} TP{tp}, layer {layer}"
                )
    return counts


def analyze(hf, p, d, *, heterogeneous=False):
    info = model(hf)
    head_dim, index_head_dim = _head_dims(hf)
    p.validate(info.num_hidden_layers)
    d.validate(info.num_hidden_layers)
    cfg_p = configuration(p, False, hf, heterogeneous=heterogeneous)
    cfg_d = configuration(d, True, hf, heterogeneous=heterogeneous)
    report = dict(
        p=asdict(p),
        d=asdict(d),
        scope="offline_i4g32_split_replicated_mla",
        push_rejections=[],
        store_rejections={},
        round_trip=None,
        heterogeneous_store=heterogeneous,
        # Assumes matching declared partitions and a peer capable of retries.
        retry_topology_eligible=tp_sizes_compatible(p.tp, d.tp),
    )
    for role, cfg in (("P", cfg_p), ("D", cfg_d)):
        try:
            ConnectorRolePolicy.from_vllm_config(cfg, decode_pp_split=d.split)
        except ValueError as exc:
            report["store_rejections"][role] = str(exc)
    if not tp_sizes_compatible(p.tp, d.tp):
        report["push_rejections"].append("non-divisible TP ratio")
    try:
        validate_decode_pp_split(cfg_d, info, pp_split=d.split)
    except ValueError as exc:
        report["push_rejections"].append(str(exc))
    if report["push_rejections"]:
        report["retry_topology_eligible"] = False
        return report
    report["push_producer_counts"] = [
        effective_pp_producers(rank, d.split, p.split, dsv41_layout=info)
        for rank in range(len(d.layers))
    ]
    source = project(info, d, True, head_dim=head_dim, index_head_dim=index_head_dim)
    target = project(info, p, False, head_dim=head_dim, index_head_dim=index_head_dim)
    if source[1].prefixes != target[1].prefixes:
        raise ValueError("different logical namespaces")
    store = {}
    writes = transfer(source, d, store, publish=True)
    reads = transfer(target, p, store, publish=False)
    report["round_trip"] = dict(
        scope="synthetic replicas, not runtime enablement",
        common_tokens=WIDTH,
        distinct_pages=len(store),
        distinct_bytes=sum(sum(map(len, parts)) for parts in store.values()),
        source_pages_compared=writes,
        target_pages_checked=reads,
        d_owner_pp={m.page.name: pp for pp, _, m in source[0]},
        p_layers=[
            dict(
                pp=pp,
                layer=layer,
                canonical=m.page.name,
                replica=m.replica,
                tokens=m.page.block_size,
                payload=m.page.payload,
                scale=m.page.scale,
            )
            for pp, layer, m in target[0]
        ],
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--heterogeneous",
        action="store_true",
        help="Validate explicit ilu_enable_heterogeneous_store admission",
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="DeepSeek V4.1 config.json"
    )
    for name, dp, split in (("p", 1, P_SPLIT), ("d", 16, (40,))):
        parser.add_argument(f"--{name}-dp", type=int, default=dp)
        parser.add_argument(f"--{name}-tp", type=int, default=1)
        parser.add_argument(
            f"--{name}-layers",
            type=lambda s: tuple(map(int, s.split(","))),
            default=split,
        )
    args = parser.parse_args()
    p = Side(args.p_dp, args.p_tp, args.p_layers)
    d = Side(args.d_dp, args.d_tp, args.d_layers)
    out = analyze(
        json.loads(args.config.read_bytes()), p, d, heterogeneous=args.heterogeneous
    )
    print(json.dumps(out, indent=2))
    return 2 if out["push_rejections"] or out["store_rejections"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
