# SPDX-License-Identifier: Apache-2.0
"""Step5 scheduling policies selected through SchedulerConfig.scheduler_cls."""

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from .cache import IluStep5ConsumerCacheManager, IluStep5ProducerCacheManager

_NORMAL_FINISHES = (
    RequestStatus.FINISHED_STOPPED,
    RequestStatus.FINISHED_LENGTH_CAPPED,
    RequestStatus.FINISHED_REPETITION,
)


class IluStep5ProducerScheduler(Scheduler):
    kv_cache_manager_cls = IluStep5ProducerCacheManager


class IluStep5ConsumerScheduler(Scheduler):
    kv_cache_manager_cls = IluStep5ConsumerCacheManager

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._consuming_output = False
        self.kv_cache_manager.coordinator.requests = self.requests

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        rid = request.request_id
        coordinator = self.kv_cache_manager.coordinator
        if rid not in coordinator.pending_replays:
            return super()._update_waiting_for_remote_kv(request)
        if rid not in self.finished_recving_kv_req_ids:
            raise RuntimeError("Cannot replay Step5 KV before receive completion")
        if rid in self.failed_recving_kv_req_ids:
            # A terminal failed receive proves that no remote writer retains
            # these destinations. Rebuild all groups through local prefill.
            self._free_request_blocks(request)
            request.num_computed_tokens = 0
            self.failed_recving_kv_req_ids.remove(rid)
        else:
            coordinator.receive_completed(request)
        self.finished_recving_kv_req_ids.remove(rid)

    def update_from_output(self, scheduler_output, model_runner_output):
        self._consuming_output = True
        try:
            result = super().update_from_output(scheduler_output, model_runner_output)
            coordinator = self.kv_cache_manager.coordinator
            for rid in list(coordinator.pending_replays):
                request = self.requests[rid]
                if not request.is_finished() and coordinator.can_publish(request):
                    coordinator.publish_replay(request)
            return result
        finally:
            self._consuming_output = False

    def _free_blocks(self, request: Request):
        coordinator = self.kv_cache_manager.coordinator
        # A one-token warmup can finish in the very output that certifies the
        # replay. Publish while blocks are still owned. Aborts never certify.
        if (
            self._consuming_output
            and request.status in _NORMAL_FINISHES
            and coordinator.can_publish(request)
        ):
            coordinator.publish_replay(request)
        return super()._free_blocks(request)
