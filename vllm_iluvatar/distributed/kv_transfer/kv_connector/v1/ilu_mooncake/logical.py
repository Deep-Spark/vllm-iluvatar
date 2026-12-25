# SPDX-License-Identifier: Apache-2.0
"""Versioned DeepSeek V4.1 logical Mooncake objects (no runtime dependencies)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

# Forwarders use the same name as the owner except for the layer index.
_LAYER = re.compile(
    r"(?P<path>(?:.*\.)?layers\.)(?P<id>[0-9]+)(?P<kind>\.attn(?:\.indexer\.k_cache)?)"
)


@dataclass(frozen=True)
class Page:
    """One source-layer page. Padding, strides and device addresses stay local."""

    name: str
    block_size: int
    tokens_per_state: int
    dtype: str
    format: str
    payload: int
    scale: int
    shards: int = 1


@dataclass(frozen=True)
class Member:
    page: Page
    replica: bool
    shard: int = 0


def member_key(member: Member) -> str:
    return object_key(member.page.name, member.shard, member.page.shards)


def object_key(name: str, shard: int, shards: int) -> str:
    if shards == 1:
        return name
    return f"{name}#s{shard}of{shards}"


def member(
    name: str,
    sources: tuple[int, ...],
    replica: bool,
    block_size: int,
    tokens_per_state: int,
    dtype: str,
    fmt: str,
    planes: dict[str, int],
    *,
    shards: int = 1,
    shard: int = 0,
    forwarder: bool | None = None,
) -> Member:
    match = _LAYER.fullmatch(name)
    if not match:
        raise ValueError(f"unsupported logical Store layer: {name}")
    layer = int(match["id"])
    owner = max((x for x in sources if x <= layer), default=-1)
    if forwarder is None:
        forwarder = owner != layer
    if owner < 0 or (owner == layer) == forwarder or (forwarder and not replica):
        raise ValueError(f"unconfirmed KV source or forwarder: {name}")
    scale = "main_scale" if match["kind"] == ".attn" else "index_scale"
    if (
        set(planes) != {"payload", scale}
        or min(planes.values()) <= 0
        or tokens_per_state not in (1, 2)
        or block_size <= 0
        or not fmt
        or shards <= 0
        or not 0 <= shard < shards
    ):
        raise ValueError(f"unsupported logical Store geometry for {name}: {planes}")
    canonical = f"{match['path']}{owner}{match['kind']}"
    return Member(
        Page(
            canonical,
            block_size,
            tokens_per_state,
            dtype,
            fmt,
            planes["payload"],
            planes[scale],
            shards,
        ),
        replica,
        shard,
    )


# The outer tuple follows *this engine's* projected group order. It must never
# enter the key: e.g. a PP8 engine can have 16 groups where PP1 has eight.
Projection = tuple[tuple[Member, ...], ...]


@dataclass(frozen=True)
class Manifest:
    namespace: str
    prefixes: dict[str, str]
    required: tuple[tuple[str, ...], ...]


def build_manifest(
    stages: Sequence[Projection],
    sources: tuple[int, ...],
    *,
    model: str,
    revision: str,
    cache_prefix: str,
    hash_size: int,
    hash_algo: str,
) -> Manifest:
    """Validate one engine's projections before it can publish or look up a key."""
    if not stages or not sources or not revision.strip() or hash_size <= 0:
        raise ValueError("missing logical Store identity")
    groups: list[set[str]] = [set() for _ in stages[0]]
    pages: dict[str, Page] = {}
    objects: dict[str, tuple[str, int]] = {}
    owners: set[str] = set()
    name_shards: dict[str, int] = {}
    for stage in stages:
        if len(stage) != len(groups):
            raise ValueError("inconsistent logical Store group count")
        for group, members in zip(groups, stage, strict=True):
            for m in members:
                p = m.page
                if (
                    p.block_size % hash_size
                    or p.shards <= 0
                    or not 0 <= m.shard < p.shards
                    or name_shards.setdefault(p.name, p.shards) != p.shards
                ):
                    raise ValueError(f"incompatible KV page for {p.name}")
                key = object_key(p.name, m.shard, p.shards)
                if pages.setdefault(key, p) != p:
                    raise ValueError(f"incompatible KV page for {p.name}")
                objects[key] = (p.name, m.shard)
                if not m.replica:
                    if key in owners:
                        raise ValueError(f"duplicate KV owner for {p.name}")
                    owners.add(key)
                group.add(key)
    if any(not g for g in groups) or owners != pages.keys():
        raise ValueError("empty logical group or missing KV owner")
    mains = {n for n in name_shards if n.endswith(".attn")}
    expected: set[str] = set()
    for n in mains:
        shards = name_shards[n]
        indexer = n + ".indexer.k_cache"
        if name_shards.get(indexer) != shards:
            raise ValueError("incomplete logical main/indexer source set")
        expected.update(object_key(n, s, shards) for s in range(shards))
        expected.update(object_key(indexer, s, shards) for s in range(shards))
    if (
        {int(n.split(".")[-2]) for n in mains} != set(sources)
        or len(mains) != len(sources)
        or owners != expected
    ):
        raise ValueError("incomplete logical main/indexer source set")

    ordered = [vars(pages[n]) for n in sorted(pages)]
    identity = [
        "dsv41_v2",
        model,
        revision,
        cache_prefix,
        hash_size,
        hash_algo,
        ordered,
    ]
    digest = hashlib.sha256(
        json.dumps(identity, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    ns = f"@ilu_mc_dsv41_v2:{digest}"
    prefixes = {}
    for key in sorted(pages):
        name, shard = objects[key]
        shards = pages[key].shards
        suffixes = f"@s{shard}of{shards}" if shards > 1 else ""
        prefixes[key] = f"{ns}{suffixes}@{name}"
    required = tuple(tuple(prefixes[n] for n in sorted(g)) for g in groups)
    return Manifest(ns, prefixes, required)
