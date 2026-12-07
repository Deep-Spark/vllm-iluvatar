# SPDX-License-Identifier: Apache-2.0
"""Consumer transfer dispatch and replay admission for Step5."""

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.request import Request

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.scheduler import (
    NixlConnectorScheduler,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.worker import (
    NixlConnectorWorker,
)

from .cache import IluStep5PrefixCoordinator
from .policy import can_complete_local_tail, replay_plan


class IluStep5ProducerNixlWorker(NixlConnectorWorker):
    def complete_model_forward(self) -> None:
        super().complete_model_forward()
        # Long sparse prefills leave size-dependent Torch temporaries cached.
        # ixmm also needs scratch outside that allocator and cannot trigger
        # Torch's OOM reclamation. Bound only unused segments, after forward;
        # live model/KV tensors and asynchronous transfer sources stay owned.
        from .memory import release_inactive_producer_cache

        release_inactive_producer_cache()


class IluStep5ProducerNixlScheduler(NixlConnectorScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefer_layer_wise = False


class IluStep5ConsumerNixlScheduler(NixlConnectorScheduler):
    def bind_kv_cache_manager(self, manager: KVCacheManager) -> None:
        if not isinstance(manager.coordinator, IluStep5PrefixCoordinator):
            raise TypeError(
                "Step5 consumer requires its prefix publication coordinator"
            )
        self.replay_coordinator = manager.coordinator
        init_logger(__name__).info(
            "Step5 PD native cache layout: blocks=%s, groups=%s",
            manager.coordinator.kv_cache_config.num_blocks,
            [
                {
                    "group": i,
                    "spec": type(single.kv_cache_spec).__name__,
                    "manager": type(single).__name__,
                    "block_tokens": single.block_size,
                    "eagle": i in manager.coordinator.eagle_group_ids,
                    "layers": len(group.layer_names),
                    "example": group.layer_names[:2],
                }
                for i, (single, group) in enumerate(
                    zip(
                        manager.coordinator.single_type_managers,
                        manager.coordinator.kv_cache_config.kv_cache_groups,
                        strict=True,
                    )
                )
            ],
        )

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        count, asynchronous = super().get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        if (
            count > 0
            and asynchronous
            and can_complete_local_tail(request.num_prompt_tokens, num_computed_tokens)
        ):
            # Native NO_TRANSFER releases P ownership; native local prefill
            # supplies the small suffix from an already certified local hit.
            return 0, False
        if count > 0 and asynchronous:
            plan = replay_plan(request.num_prompt_tokens, num_computed_tokens)
            if self.replay_coordinator.has_pending_matching_prefix(request, plan):
                # Native deferred admission retries prefix lookup after the
                # first receive/replay publishes. Avoid duplicating a full
                # long prefix; unrelated prefixes and active decode stay free
                # to run. No router/session concurrency limit is introduced.
                return None, False
        return count, asynchronous

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        if num_external_tokens > 0:
            plan = replay_plan(
                request.num_prompt_tokens,
                request.num_prompt_tokens - num_external_tokens,
            )
            self.replay_coordinator.begin_receive(
                request.request_id,
                plan,
                prefix_key=self.replay_coordinator.replay_prefix_key(request, plan),
            )
        super().update_state_after_alloc(request, blocks, num_external_tokens)
