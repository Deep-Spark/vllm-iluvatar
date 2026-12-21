# SPDX-License-Identifier: Apache-2.0

from vllm.v1.kv_offload.base import ReqContext, make_offload_key
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

from vllm_iluvatar.v1.kv_offload.cpu.deferred_lru import DeferredLRUCachePolicy


def test_external_policy_preserves_eviction_order():
    module = "vllm_iluvatar.v1.kv_offload.cpu.deferred_lru"
    candidate = CPUOffloadingManager(
        num_chunks=256,
        cache_policy="DeferredLRUCachePolicy",
        cache_policy_module_path=module,
    )._policy
    reference = CPUOffloadingManager(num_chunks=256)._policy
    assert type(candidate) is DeferredLRUCachePolicy
    assert type(reference) is LRUCachePolicy
    keys = [make_offload_key(i.to_bytes(2, "big"), i % 3) for i in range(192)]
    context = ReqContext(req_id="test")
    for policy in (reference, candidate):
        for index, key in enumerate(keys):
            chunk = ChunkStatus(index)
            chunk.ref_cnt = 0
            policy.insert(key, chunk)
        policy.touch(iter(keys), context)
        policy.mark_non_evictable(keys[18])
        policy.get(keys[18]).ref_cnt = 1
        policy.remove(keys[13])
        policy.touch(iter(keys[38:]), context)
        policy.touch([keys[8], keys[8], keys[5]], context)
        policy.get(keys[18]).ref_cnt = 0
        policy.mark_evictable(keys[18])
        assert policy.evict(0, set()) == []
        assert policy.evict(193, set()) is None
    assert candidate._heap_dirty
    protected = set(keys[80:])

    def victims(policy, count, exclusions):
        chosen = policy.evict(count, exclusions)
        return (
            None if chosen is None else [(key, chunk.chunk_id) for key, chunk in chosen]
        )

    for count, exclusions in [
        (110, protected),
        (12, protected),
        (15, set()),
        (100, set()),
    ]:
        assert victims(candidate, count, exclusions) == victims(
            reference, count, exclusions
        )
    for policy in (reference, candidate):
        policy.touch(iter(keys), context)
        policy.clear()
        assert policy.evict(1, set()) is None
    assert not candidate._heap_dirty
