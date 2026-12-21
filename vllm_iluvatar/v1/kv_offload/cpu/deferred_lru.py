# SPDX-License-Identifier: Apache-2.0
"""Optional CPU offload policy for long repeated prefill prefixes."""

import heapq
from collections.abc import Iterable

from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy


class DeferredLRUCachePolicy(LRUCachePolicy):
    """Keep exact recency ranks and materialize a heavily updated heap on eviction."""

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self._heap_dirty = False

    def _push_evictable(self, key: OffloadKey) -> None:
        if not self._heap_dirty:
            super()._push_evictable(key)

    def _update_recency(self, keys: Iterable[OffloadKey]) -> None:
        changed = []
        ranks = self._ranks
        next_rank = self._next_rank
        for key in keys:
            if key in ranks:
                next_rank += 1
                ranks[key] = next_rank
                if not self._heap_dirty and key in self._evictable:
                    changed.append(key)
        self._next_rank = next_rank
        if self._heap_dirty:
            return
        if len(changed) >= max(64, len(self._evictable) // 4):
            self._heap.clear()
            self._heap_dirty = True
        else:
            for key in changed:
                self._push_evictable(key)
            self._maybe_compact_heap()

    def clear(self) -> None:
        super().clear()
        self._heap_dirty = False

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []
        if n > len(self._evictable):
            return None
        if self._heap_dirty:
            self._heap = [(self._ranks[key], key) for key in self._evictable]
            heapq.heapify(self._heap)
            self._heap_dirty = False
        return super().evict(n, protected)
