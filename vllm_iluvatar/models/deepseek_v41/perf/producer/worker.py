# SPDX-License-Identifier: Apache-2.0
"""PP4 schema negotiation for the TG300 producer selected at config time."""

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_iluvatar.v1.worker.gpu_worker import (
    IluWorker,
    _persistent_runner_storage_ptrs,
)
from vllm_iluvatar.v1.worker.pp_exchange import schema_bytes

from ..prefill import eager_requested

logger = init_logger(__name__)


class ProducerWorker(IluWorker):
    # The base handshake in 4e71d90b is restricted to ivcore11. Keep the
    # transport, wait, memory accounting and normal execution in IluWorker.
    def _configure_eager_pp_exchange(self) -> None:
        self._pp_send_schema = None
        self._pp_recv_schema = None
        self._pp_defer_send_wait = False
        if not self._eager_pp_direct_input_supported() or not eager_requested(
            self.vllm_config
        ):
            return
        if getattr(self.device, "type", None) != "cuda":
            return
        parallel = self.parallel_config
        runner = self.model_runner
        if (
            parallel.tensor_parallel_size != 1
            or getattr(runner, "is_pooling_model", False)
            or getattr(runner, "is_encoder_decoder", False)
            or getattr(runner, "use_aux_hidden_state_outputs", False)
            or getattr(
                getattr(runner, "pp_handler", None), "aux_hidden_state_relay_keys", None
            )
            or not callable(getattr(runner, "model", None))
            or not callable(getattr(runner, "_dummy_run", None))
        ):
            return

        from vllm.distributed import get_pp_group
        from vllm.sequence import IntermediateTensors

        pp = get_pp_group()
        model = runner.model
        if not hasattr(model, "register_forward_hook"):
            return

        probe_tokens = max(
            2,
            getattr(runner, "decode_query_len", 1),
            getattr(runner, "uniform_decode_query_len", 1),
        )
        persistent_ptrs = _persistent_runner_storage_ptrs(runner)
        captured: dict[str, object] = {}

        def _capture_output(_module, _args, out):
            if not pp.is_last_rank and isinstance(out, IntermediateTensors):
                valid = all(
                    t.is_cuda
                    and t.is_contiguous()
                    and t.ndim >= 1
                    and t.shape[0] == probe_tokens
                    for t in out.tensors.values()
                )
                if valid and out.tensors:
                    captured["send_schema"] = tuple(
                        (k, tuple(t.shape[1:]), t.dtype) for k, t in out.tensors.items()
                    )
                    captured["fresh_alloc"] = all(
                        t.untyped_storage().data_ptr() not in persistent_ptrs
                        for t in out.tensors.values()
                    )

        hook_handle = model.register_forward_hook(_capture_output)
        try:
            runner._dummy_run(probe_tokens, skip_attn=True, is_profile=True)
        finally:
            hook_handle.remove()
            runner.execute_model_state = None
            if not pp.is_last_rank and hasattr(runner, "step_timing"):
                runner.step_timing.forward_end()

        # Inspect the original receive allocation before agreeing on a schema.
        recv_schema = None
        if not pp.is_first_rank:
            inter = getattr(runner, "intermediate_tensors", None)
            if (
                isinstance(inter, IntermediateTensors)
                and inter.tensors
                and all(
                    t.is_cuda and t.is_contiguous() and t.ndim >= 1
                    for t in inter.tensors.values()
                )
            ):
                recv_schema = tuple(
                    (k, tuple(t.shape[1:]), t.dtype) for k, t in inter.tensors.items()
                )
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        local_info = {
            "send_schema": captured.get("send_schema"),
            "recv_schema": recv_schema,
            "fresh_alloc": bool(captured.get("fresh_alloc", False)),
            "free_bytes": int(free_bytes),
        }
        gathered: list[dict] = [None] * pp.world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_info, group=pp.cpu_group)

        schemas_match = all(
            gathered[h]["send_schema"] is not None
            and gathered[h]["send_schema"] == gathered[h + 1]["recv_schema"]
            for h in range(pp.world_size - 1)
        )
        if not schemas_match:
            return

        # Shrink only after every hop agreed. The ordinary path still needs
        # the full receive buffer if schema negotiation failed.
        if recv_schema is not None:
            dummy_cap = max(
                16,
                getattr(runner, "decode_query_len", 1),
                getattr(runner, "uniform_decode_query_len", 1),
            )
            cur_rows = next(iter(inter.tensors.values())).shape[0]
            if cur_rows > dummy_cap and hasattr(
                model, "make_empty_intermediate_tensors"
            ):
                runner.intermediate_tensors = model.make_empty_intermediate_tensors(
                    batch_size=dummy_cap,
                    dtype=self.model_config.dtype,
                    device=self.device,
                )
                del inter
                torch.cuda.empty_cache()

        max_tokens = getattr(
            runner, "max_num_tokens", self.scheduler_config.max_num_batched_tokens
        )
        max_hop_bytes = max(
            schema_bytes(gathered[h]["send_schema"], max_tokens)
            for h in range(pp.world_size - 1)
        )
        min_free = min(info["free_bytes"] for info in gathered)
        min_headroom = max(256 << 20, 2 * max_hop_bytes)
        defer_send_wait = (
            all(gathered[h]["fresh_alloc"] for h in range(pp.world_size - 1))
            and min_free >= min_headroom
        )

        if not pp.is_last_rank:
            self._pp_send_schema = gathered[pp.rank_in_group]["send_schema"]
        if not pp.is_first_rank:
            self._pp_recv_schema = gathered[pp.rank_in_group]["recv_schema"]
        self._pp_defer_send_wait = defer_send_wait
        if pp.is_first_rank:
            logger.info(
                "ILU eager PP schema exchange active (defer_send_wait=%s, free_min_mib=%.1f)",
                defer_send_wait,
                min_free / (1024 * 1024),
            )

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            self._pp_send_schema = self._pp_recv_schema = None
            self._pp_defer_send_wait = False
