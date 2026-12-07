# SPDX-License-Identifier: Apache-2.0
"""Keep SWA checkpoints at boundaries that native MTP lookup can reach."""

from functools import wraps

from vllm.v1.kv_cache_interface import SlidingWindowSpec


def wrap_replay_boundaries(original):
    @wraps(original)
    def get_replay_boundaries(self, request):
        # Other cache types keep their native checkpoint policy. In particular,
        # Mamba can expose partial states, unlike the block-granular SWA lookup.
        eagle_groups = self.eagle_group_ids
        if (
            not eagle_groups
            or getattr(self, "dcp_world_size", 1) != 1
            or getattr(self, "pcp_world_size", 1) != 1
            or any(
                type(self.single_type_managers[i].kv_cache_spec)
                is not SlidingWindowSpec
                for i in eagle_groups
            )
        ):
            return original(self, request)

        prompt = request.num_prompt_tokens
        alignment = self.scheduler_block_size
        boundaries = set()
        # An identical resend excludes the last prompt token; a longer sibling
        # may eventually match every prompt block. Also retain the earlier hit
        # available when prefill ends with an unfinalized MTP tail. These are
        # retention candidates, not publication limits: native cache_blocks uses
        # the current computed-token count to publish only finalized KV.
        request_limits = {
            max(0, prompt - 1),
            max(0, prompt),
            max(0, prompt - self.num_reprefillable_tokens),
        }
        # Apply each SWA group's one-block MTP peek before rounding to the shared
        # hit alignment. Dropping
        # an entire alignment unit first can retain an older checkpoint while
        # lookup serves a newer, transient one that is later evicted.
        for limit in request_limits:
            boundary = limit
            for group_id in eagle_groups:
                block = self.single_type_managers[group_id].block_size
                boundary = min(boundary, max(0, (limit // block - 1) * block))
            boundaries.add(boundary // alignment * alignment)
        return tuple(sorted(boundaries))

    return get_replay_boundaries
