# SPDX-License-Identifier: Apache-2.0
"""Decoupled Looped-PP transport for multi-stage cyclic hidden/state relay."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
from vllm.distributed import get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors

from vllm_iluvatar.v1.worker.idle_dummy_state import is_idle_dummy_batch

from .pp_plan import GlmLoopPPPlan, HopSpec

logger = init_logger(__name__)
_LOOP_COMM_TLS = threading.local()


@contextmanager
def suppress_loop_comm_scope() -> Generator[None, None, None]:
    """Suppress internal Looped-PP P2P collectives during standalone dummy runs."""
    prev = getattr(_LOOP_COMM_TLS, "suppressed", False)
    _LOOP_COMM_TLS.suppressed = True
    try:
        yield
    finally:
        _LOOP_COMM_TLS.suppressed = prev


def is_loop_comm_suppressed() -> bool:
    """Return True when internal Looped-PP P2P is explicitly suppressed."""
    return bool(getattr(_LOOP_COMM_TLS, "suppressed", False))


@dataclass
class LoopCycleContext:
    """Mutable per-batch cycle relay state (ready for micro-batch slot extension)."""

    cycle_input: torch.Tensor | None = None
    beta: torch.Tensor | None = None
    extra_buffers: dict[int, torch.Tensor] = field(default_factory=dict)


def _resolve_sp_all_gather_tensors(
    vllm_config: Any, num_tokens: int
) -> dict[str, bool]:
    """Match ``vllm/v1/worker/gpu_worker.py`` SP ``all_gather_tensors`` contract."""
    if vllm_config is None:
        return {}
    comp_cfg = getattr(vllm_config, "compilation_config", None)
    pass_cfg = getattr(comp_cfg, "pass_config", None)
    if not getattr(pass_cfg, "enable_sp", False):
        return {}
    from vllm.v1.worker.gpu_model_runner import is_residual_scattered_for_sp

    return {
        "residual": not is_residual_scattered_for_sp(vllm_config, num_tokens),
    }


def _should_skip_loop_comm(tensor: torch.Tensor) -> bool:
    """Skip P2P collective calls during dummy/idle runs or CUDA-graph capture."""
    if is_loop_comm_suppressed() or is_idle_dummy_batch():
        return True
    if is_forward_context_available():
        fc = get_forward_context()
        if getattr(fc, "attn_metadata", None) is None:
            return True
        is_pad = getattr(fc, "is_padding", None)
        if isinstance(is_pad, bool) and is_pad:
            return True
    return bool(tensor.is_cuda and torch.cuda.is_current_stream_capturing())


class LoopedPPTransport:
    """Handles Cycle-0 / Cycle-1 P2P relays across multi-stage Looped-PP ranks.

    Contract with vLLM Worker outer PP channel:
      - Worker ``irecv_tensor_dict`` before ``forward`` always receives Cycle 0
        inputs (using keys declared by ``make_empty_intermediate_tensors``, matching
        ``plan.outer_in_hop``).
      - Worker ``isend_tensor_dict`` after ``forward`` always sends the stage's
        final outgoing tensors (Cycle ``cycles - 1`` inside the loop, matching
        ``plan.outer_out_hop``).
      - Inside the loop:
          * Forward non-final cycle hops ``r -> r + 1`` run over ``pp_group``
            with identical SP ``all_gather_tensors`` settings to Worker.
          * Backward loopback hops ``last_loop_rank -> first_loop_rank`` run
            on an isolated sibling communicator (``glm_loop_back``) with fixed
            schema P2P (no Gloo metadata dependency) when available.
    """

    def __init__(self, plan: GlmLoopPPPlan, vllm_config: Any = None) -> None:
        self.plan = plan
        self.vllm_config = vllm_config
        self._loopback_pg: dist.ProcessGroup | None = None
        self._pending_loopback_isends: deque[tuple[list[Any], list[torch.Tensor]]] = (
            deque()
        )
        # ``make_sibling_device_group`` calls ``dist.new_group`` (a world-wide
        # collective), so every PP rank must participate whenever a multi-stage
        # loop exists — not just the ranks inside the loop.
        if plan.has_multi_stage_loop and dist.is_initialized():
            pp_group = get_pp_group()
            if pp_group.world_size > 1 and hasattr(
                pp_group, "make_sibling_device_group"
            ):
                try:
                    self._loopback_pg = pp_group.make_sibling_device_group(
                        group_desc="glm_loop_back"
                    )
                except Exception as exc:
                    global_rank = getattr(pp_group, "rank", "unknown")
                    raise RuntimeError(
                        "Failed to create sibling loopback ProcessGroup "
                        f"'glm_loop_back' on PP rank {plan.pp_rank}/{plan.pp_size} "
                        f"(global rank {global_rank}): {exc}"
                    ) from exc

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        hidden_size: int,
        index_topk: int,
    ) -> IntermediateTensors:
        """Build exact empty buffers matching Worker outer ``irecv`` (Cycle 0)."""
        in_hop = self.plan.outer_in_hop
        tensors: dict[str, torch.Tensor] = {
            "hidden_states": torch.zeros(
                (batch_size, hidden_size), dtype=dtype, device=device
            )
        }
        if in_hop is None or in_hop.carries_residual:
            tensors["residual"] = torch.zeros(
                (batch_size, hidden_size), dtype=dtype, device=device
            )
        if in_hop is not None and in_hop.carries_topk:
            tensors["topk_indices"] = torch.full(
                (batch_size, index_topk), -1, dtype=torch.int32, device=device
            )
        return IntermediateTensors(tensors)

    @staticmethod
    def build_hop_payload(
        hop: HopSpec,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        *,
        topk: torch.Tensor | None = None,
        cycle_input: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        payload: dict[str, torch.Tensor] = {"hidden_states": hidden}
        if hop.carries_residual and residual is not None:
            payload["residual"] = residual
        if hop.carries_topk and topk is not None:
            payload["topk_indices"] = topk
        if hop.carries_loop_state:
            if cycle_input is not None:
                payload["loop_cycle_input"] = cycle_input
            if beta is not None:
                payload["loop_beta"] = beta
        return payload

    def _reap_completed_loopback_isends(self) -> None:
        """Lazily release retained loopback ``isend`` tensors once completed (FIFO)."""
        pending = self._pending_loopback_isends
        while pending:
            handles, _ = pending[0]
            if handles and not all(
                bool(h.is_completed()) if hasattr(h, "is_completed") else True
                for h in handles
            ):
                break
            pending.popleft()

    def send_hop(
        self,
        hop: HopSpec,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        *,
        topk: torch.Tensor | None = None,
        cycle_input: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        is_loopback: bool = False,
    ) -> None:
        if _should_skip_loop_comm(hidden):
            return
        payload = self.build_hop_payload(
            hop,
            hidden,
            residual,
            topk=topk,
            cycle_input=cycle_input,
            beta=beta,
        )
        pp_group = get_pp_group()
        ag_tensors = _resolve_sp_all_gather_tensors(
            self.vllm_config, int(hidden.shape[0])
        )
        if (
            is_loopback
            and self._loopback_pg is not None
            and hidden.is_cuda
            and not ag_tensors
            and not hop.carries_topk
            and not hop.carries_loop_state
        ):
            if hop.carries_residual and "residual" not in payload:
                raise ValueError(
                    "LoopedPPTransport loopback send missing required 'residual' "
                    f"tensor for hop {hop.src_rank} -> {hop.dst_rank}"
                )
            self._reap_completed_loopback_isends()
            dst_global = pp_group.ranks[hop.dst_rank]
            reqs: list[Any] = []
            sent_tensors: list[torch.Tensor] = []
            for key in ("hidden_states", "residual"):
                if key in payload:
                    t = payload[key].contiguous()
                    reqs.append(dist.isend(t, dst=dst_global, group=self._loopback_pg))
                    if t.is_cuda:
                        t.record_stream(torch.cuda.current_stream(t.device))
                    sent_tensors.append(t)
            for req in reqs:
                req.wait()
            if reqs:
                self._pending_loopback_isends.append((reqs, sent_tensors))
            return

        pp_group.send_tensor_dict(
            payload,
            dst=hop.dst_rank,
            all_gather_group=get_tp_group(),
            all_gather_tensors=ag_tensors,
        )

    def recv_hop(
        self,
        hop: HopSpec,
        template_hidden: torch.Tensor,
        *,
        is_loopback: bool = False,
    ) -> dict[str, torch.Tensor] | None:
        if _should_skip_loop_comm(template_hidden):
            return None
        pp_group = get_pp_group()
        ag_tensors = _resolve_sp_all_gather_tensors(
            self.vllm_config, int(template_hidden.shape[0])
        )
        if (
            is_loopback
            and self._loopback_pg is not None
            and template_hidden.is_cuda
            and not ag_tensors
            and not hop.carries_topk
            and not hop.carries_loop_state
        ):
            src_global = pp_group.ranks[hop.src_rank]
            out: dict[str, torch.Tensor] = {
                "hidden_states": torch.empty(
                    template_hidden.shape,
                    dtype=template_hidden.dtype,
                    device=template_hidden.device,
                )
            }
            if hop.carries_residual:
                out["residual"] = torch.empty(
                    template_hidden.shape,
                    dtype=template_hidden.dtype,
                    device=template_hidden.device,
                )
            reqs = [
                dist.irecv(t, src=src_global, group=self._loopback_pg)
                for t in out.values()
            ]
            for req in reqs:
                req.wait()
            return out

        return pp_group.recv_tensor_dict(
            src=hop.src_rank,
            all_gather_group=get_tp_group(),
            all_gather_tensors=ag_tensors,
        )
