# SPDX-License-Identifier: Apache-2.0
"""Read-only worker extension for Qwen4-MoE deterministic alignment verification.

Does NOT modify any model computation, PLE state, AR collective, or router gate.
Only clones/inspects tensors and scheduler metadata when explicitly enabled.
"""

from __future__ import annotations

import hashlib
import os
from functools import wraps
from typing import Any

import torch


def extract_full_vocab_metrics(
    raw_logits_row: torch.Tensor,
    target_token_id: int,
    temperature: float,
    org_vocab_size: int | None = None,
) -> dict[str, Any]:
    """Compute target logprob and true full-vocab argmax using CPU FP64 and FP32 refs.

    Tie-breaking: smallest token ID wins (matches torch.argmax and min(-lp, id)).
    Padded vocab columns >= org_vocab_size are excluded before reduction.
    """
    logits = raw_logits_row.detach()
    if org_vocab_size is not None and logits.shape[-1] > org_vocab_size:
        logits = logits[..., :org_vocab_size]
    logits_cpu_f32 = logits.to(device="cpu", dtype=torch.float32)
    logits_cpu_f64 = logits.to(device="cpu", dtype=torch.float64)

    scaled_f64 = logits_cpu_f64 / float(temperature)
    log_probs_f64 = torch.log_softmax(scaled_f64, dim=-1)
    max_lp_f64, argmax_id_f64 = torch.max(log_probs_f64, dim=-1)

    scaled_f32 = logits_cpu_f32 / float(temperature)
    log_probs_f32 = torch.log_softmax(scaled_f32, dim=-1)
    max_lp_f32, argmax_id_f32 = torch.max(log_probs_f32, dim=-1)

    # Also compute exact tie set size at max value in FP64 (and FP32).
    tie_count_f64 = int((log_probs_f64 == max_lp_f64).sum().item())
    tie_count_f32 = int((log_probs_f32 == max_lp_f32).sum().item())

    return {
        "vocab_size": int(logits.shape[-1]),
        "target_token": int(target_token_id),
        "target_logprob_f64": float(log_probs_f64[target_token_id].item()),
        "target_logprob_f32": float(log_probs_f32[target_token_id].item()),
        "global_argmax_id": int(argmax_id_f64.item()),
        "global_argmax_id_f32": int(argmax_id_f32.item()),
        "global_argmax_logprob_f64": float(max_lp_f64.item()),
        "global_argmax_logprob_f32": float(max_lp_f32.item()),
        "tie_count_f64": tie_count_f64,
        "tie_count_f32": tie_count_f32,
        "raw_logits_sha256": hashlib.sha256(
            logits_cpu_f32.contiguous().numpy().tobytes()
        ).hexdigest(),
    }


def _physical_gpu_id() -> str:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    local_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    if cvd:
        parts = [p.strip() for p in cvd.split(",") if p.strip() != ""]
        if 0 <= local_idx < len(parts):
            return parts[local_idx]
    return str(local_idx)


def _sha256_file(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class VerifyWorkerExtension:
    def attach_verify(
        self,
        expected_overlay_prefix: str = "",
        expect_det_ar: bool = True,
        expect_fp32_gate: bool = True,
        expect_ple_init_buf: bool = True,
    ) -> dict[str, Any]:
        import ixformer
        import ixformer.version as ixv
        import vllm
        from vllm.distributed import get_tp_group

        import vllm_iluvatar

        runner = self.model_runner
        tp_group = get_tp_group()
        comm = tp_group.device_communicator
        lm = runner.model.language_model
        lm_model = lm.model

        moe_gates = []
        for idx, layer in enumerate(lm_model.layers):
            mlp = getattr(layer, "mlp", None)
            gate = getattr(mlp, "gate", None)
            if gate is not None:
                moe_gates.append(
                    (idx, bool(getattr(gate, "use_fp32_router_gate", False)))
                )

        if expected_overlay_prefix:
            assert vllm_iluvatar.__file__.startswith(expected_overlay_prefix), (
                vllm_iluvatar.__file__
            )

        model_det_ar = getattr(lm_model, "_deterministic_ar", None)
        comm_det_ar = getattr(comm, "_deterministic_ar", None)
        # Idle communicator flag must NOT remain stuck True after init!
        if expect_det_ar and model_det_ar is not None:
            assert model_det_ar is True, (
                f"rank {tp_group.rank_in_group}: model._deterministic_ar={model_det_ar}"
            )
            assert comm_det_ar in (None, False), (
                f"rank {tp_group.rank_in_group}: comm._deterministic_ar leaked at idle: {comm_det_ar}"
            )
        if expect_fp32_gate:
            assert moe_gates and all(flag for _, flag in moe_gates), moe_gates[:8]
        if expect_ple_init_buf:
            assert hasattr(runner.model_state, "_ple_has_initial_state_buf")

        org_vocab_size = int(getattr(lm.lm_head, "org_vocab_size", 0))
        padded_vocab_size = int(getattr(lm.lm_head, "vocab_size", 0))
        ple_buf = getattr(runner.model_state, "_ple_has_initial_state_buf", None)
        ple_buf_info = (
            {
                "shape": list(ple_buf.shape),
                "dtype": str(ple_buf.dtype),
                "data_ptr": hex(int(ple_buf.data_ptr())),
            }
            if ple_buf is not None
            else None
        )

        # Locate native .so files in vllm_iluvatar and ixformer package dirs.
        pkg_dir = os.path.dirname(vllm_iluvatar.__file__)
        so_info = {}
        for name in ("_C.cpython-312-x86_64-linux-gnu.so", "libilu_malloc_tail_pad.so"):
            p = os.path.join(pkg_dir, name)
            real = os.path.realpath(p) if os.path.exists(p) else None
            so_info[name] = {
                "path": p,
                "realpath": real,
                "sha256": _sha256_file(real) if real else None,
            }
        ix_dir = os.path.dirname(ixformer.__file__)
        ix_so_info = {}
        for root, _, files in os.walk(ix_dir):
            for fname in sorted(files):
                if fname.endswith(".so"):
                    p = os.path.join(root, fname)
                    real = os.path.realpath(p)
                    rel = os.path.relpath(p, ix_dir)
                    ix_so_info[rel] = {
                        "realpath": real,
                        "sha256": _sha256_file(real),
                    }

        state: dict[str, Any] = {
            "tp_rank": int(tp_group.rank_in_group),
            "capture_enabled": False,
            "capture_targets": {},  # req_id -> (target_token_id, temperature)
            "capture_rows": {},  # req_id -> extracted metrics dict
            "diag_enabled": False,
            "diag_steps": [],
            "diag_step_idx": 0,
            "eval80_enabled": False,
            "eval80_queue": [],
            "eval80_results": {},
            "org_vocab_size": org_vocab_size,
            "padded_vocab_size": padded_vocab_size,
            "comm": comm,
            "lm_model": lm_model,
            "comm_det_ar_inside_fwd": None,
            "comm_det_ar_after_fwd": None,
            "check_layer_norms": False,
            "layer_hashes": [],
            "layer_hooks": [],
        }
        self._verify_state = state

        # Read-only hook on execute_model (captures scheduler/chunk metadata when diag_enabled).
        orig_exec = runner.execute_model

        @wraps(orig_exec)
        def wrap_exec(scheduler_output, *args, **kwargs):
            step_rec = None
            if state["diag_enabled"] and not kwargs.get("dummy_run", False):
                step_rec = {
                    "step": state["diag_step_idx"],
                    "total_num_scheduled_tokens": int(
                        getattr(scheduler_output, "total_num_scheduled_tokens", -1)
                    ),
                    "num_scheduled_tokens": dict(
                        getattr(scheduler_output, "num_scheduled_tokens", {})
                    ),
                    "scheduled_new_reqs": [
                        {
                            "req_id": r.req_id,
                            "prompt_len": len(r.prompt_token_ids)
                            if r.prompt_token_ids is not None
                            else -1,
                            "num_computed_tokens": int(
                                getattr(r, "num_computed_tokens", -1)
                            ),
                            "block_ids": [list(b) for b in (r.block_ids or [])],
                        }
                        for r in getattr(scheduler_output, "scheduled_new_reqs", [])
                    ],
                    "scheduled_cached_reqs": [],
                }
                cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
                if cached is not None:
                    req_ids = list(getattr(cached, "req_ids", []))
                    n_comp = list(getattr(cached, "num_computed_tokens", []))
                    resumed = getattr(cached, "resumed_req_ids", set()) or set()
                    new_blocks = list(getattr(cached, "new_block_ids", []))
                    for i, rid in enumerate(req_ids):
                        step_rec["scheduled_cached_reqs"].append(
                            {
                                "req_id": rid,
                                "num_computed_tokens": int(n_comp[i])
                                if i < len(n_comp)
                                else -1,
                                "resumed": rid in resumed,
                                "new_block_ids": [
                                    list(b) for b in (new_blocks[i] or [])
                                ]
                                if i < len(new_blocks) and new_blocks[i] is not None
                                else None,
                            }
                        )
                state["diag_steps"].append(step_rec)
                state["diag_step_idx"] += 1
            return orig_exec(scheduler_output, *args, **kwargs)

        runner.execute_model = wrap_exec

        # Read-only hook on model_state.prepare_inputs for PLE / state_indices snapshots.
        orig_prepare = runner.model_state.prepare_inputs

        @wraps(orig_prepare)
        def wrap_prepare(input_batch, req_states):
            out = orig_prepare(input_batch, req_states)
            if state["diag_enabled"] and state["diag_steps"]:
                step_rec = state["diag_steps"][-1]
                n_reqs = int(getattr(input_batch, "num_reqs", 0))
                si = out.get("state_indices")
                qsl = out.get("query_start_loc")
                ps = out.get("ple_starts")
                phi = out.get("ple_has_initial_state")
                psi = out.get("ple_state_indices")
                step_rec["req_ids_order"] = list(
                    getattr(input_batch, "req_ids", [])[:n_reqs]
                )
                step_rec["idx_mapping"] = (
                    input_batch.idx_mapping[:n_reqs].cpu().tolist()
                )
                step_rec["num_computed_gpu"] = (
                    req_states.num_computed_tokens.gpu[
                        input_batch.idx_mapping[:n_reqs].long()
                    ]
                    .cpu()
                    .tolist()
                )
                step_rec["query_start_loc"] = (
                    qsl[: n_reqs + 1].cpu().tolist() if qsl is not None else None
                )
                step_rec["state_indices"] = (
                    si[:n_reqs].cpu().tolist() if si is not None else None
                )
                step_rec["ple_starts"] = (
                    ps[:n_reqs].cpu().tolist() if ps is not None else None
                )
                step_rec["ple_has_initial_state"] = (
                    phi[:n_reqs].cpu().tolist() if phi is not None else None
                )
                step_rec["ple_state_indices"] = (
                    psi[:, :n_reqs].cpu().tolist()
                    if (psi is not None and psi.ndim == 2)
                    else None
                )
                # Inspect conv_state norms for active slots (read-only).
                ple_conv = out.get("ple_conv_state")
                if isinstance(ple_conv, (list, tuple)) and ple_conv and si is not None:
                    first = ple_conv[0]
                    slots = [int(s) for s in si[:n_reqs].cpu().tolist() if s >= 0]
                    if first is not None and slots:
                        step_rec["ple_conv0_slot_l2"] = [
                            float(first[s].float().norm().item()) for s in slots
                        ]
            return out

        runner.model_state.prepare_inputs = wrap_prepare

        # Read-only hook on sampler class __call__ (Python resolves special dunder
        # methods on the type, not the instance __dict__).
        sampler_cls = type(runner.sampler)
        runner.sampler._verify_state_ref = state
        if not getattr(sampler_cls, "_verify_wrapped", False):
            orig_sampler_call = sampler_cls.__call__

            @wraps(orig_sampler_call)
            def wrap_sampler(self_s, logits, input_batch):
                st = getattr(self_s, "_verify_state_ref", None)
                captured = None
                if (
                    st is not None
                    and st["capture_enabled"]
                    and st["capture_targets"]
                    and logits is not None
                ):
                    req_ids = list(getattr(input_batch, "req_ids", []))
                    # Clone BEFORE orig_sampler_call so sampling cannot mutate raw logits.
                    n_rows = int(logits.shape[0])
                    captured = (logits.detach().clone(), req_ids[:n_rows])
                sampler_out = orig_sampler_call(self_s, logits, input_batch)
                if captured is not None and st is not None:
                    raw_logits, req_ids = captured
                    num_sampled = sampler_out.num_sampled.cpu().tolist()
                    sampled_ids = sampler_out.sampled_token_ids.cpu().tolist()
                    org_v = st["org_vocab_size"] or None
                    for i, rid in enumerate(req_ids):
                        ext_id = rid.rsplit("-", 1)[0] if "-" in rid else rid
                        key = rid if rid in st["capture_targets"] else ext_id
                        if key not in st["capture_targets"]:
                            continue
                        if i >= len(num_sampled) or int(num_sampled[i]) <= 0:
                            continue
                        tok, temp = st["capture_targets"][key]
                        rec = extract_full_vocab_metrics(
                            raw_logits[i], tok, temp, org_vocab_size=org_v
                        )
                        rec["internal_req_id"] = rid
                        rec["sampled_token_id"] = int(sampled_ids[i][0])
                        rec["tp_rank"] = st["tp_rank"]
                        rec["logits_shape"] = list(raw_logits.shape)
                        st["capture_rows"][key] = rec
                return sampler_out

            sampler_cls.__call__ = wrap_sampler
            sampler_cls._verify_wrapped = True

        # Read-only hook on lm_model.forward (checks scoped _deterministic_ar + eval80 logits).
        orig_model_fwd = lm_model.forward

        @wraps(orig_model_fwd)
        def wrap_model_fwd(*args, **kwargs):
            state["comm_det_ar_inside_fwd"] = getattr(comm, "_deterministic_ar", None)
            hidden = orig_model_fwd(*args, **kwargs)
            if state["eval80_enabled"] and state["eval80_queue"]:
                req = state["eval80_queue"].pop(0)
                p_len, c_ids = req["p_len"], req["c_ids"]
                c_len = len(c_ids)
                assert hidden.shape[0] == p_len + c_len, (
                    hidden.shape[0],
                    p_len,
                    c_len,
                )
                vals = []
                h_slice = hidden[p_len - 1 : p_len + c_len - 1]
                ids_t = torch.tensor(c_ids, device=hidden.device, dtype=torch.long)
                for i in range(0, c_len, 128):
                    end = min(i + 128, c_len)
                    logits = lm.compute_logits(h_slice[i:end])
                    if state["tp_rank"] == 0 and logits is not None:
                        lp = torch.log_softmax(logits.float() / 0.6, dim=-1)
                        vals.append(lp.gather(1, ids_t[i:end, None]).flatten().cpu())
                if state["tp_rank"] == 0:
                    state["eval80_results"][req["draw"]] = torch.cat(vals)
            return hidden

        lm_model.forward = wrap_model_fwd

        # Also wrap outer model forward to observe idle restoration after forward.
        orig_outer_fwd = runner.model.forward

        @wraps(orig_outer_fwd)
        def wrap_outer_fwd(*args, **kwargs):
            out = orig_outer_fwd(*args, **kwargs)
            state["comm_det_ar_after_fwd"] = getattr(comm, "_deterministic_ar", None)
            return out

        runner.model.forward = wrap_outer_fwd

        return {
            "tp_rank": state["tp_rank"],
            "pid": os.getpid(),
            "local_device": int(torch.cuda.current_device()),
            "physical_gpu_id": _physical_gpu_id(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "device_name": torch.cuda.get_device_name(0),
            "vllm_version": vllm.__version__,
            "vllm_file": vllm.__file__,
            "ixformer_version": ixv.__version__,
            "ixformer_git_commit": ixv.git_commit,
            "ixformer_file": ixformer.__file__,
            "vllm_iluvatar_file": vllm_iluvatar.__file__,
            "native_so": so_info,
            "ixformer_so": ix_so_info,
            "comm_cls": type(comm).__name__,
            "model_deterministic_ar": model_det_ar,
            "comm_deterministic_ar_idle": comm_det_ar,
            "num_moe_gates": len(moe_gates),
            "all_gates_fp32": all(flag for _, flag in moe_gates),
            "num_gates_fp32": sum(1 for _, flag in moe_gates if flag),
            "ple_init_buf": ple_buf_info,
            "org_vocab_size": org_vocab_size,
            "padded_vocab_size": padded_vocab_size,
            "model_cls": type(runner.model).__name__,
            "compute_monkey_patch": False,
        }

    def enable_layer_hashes(self, enabled: bool) -> bool:
        s = self._verify_state
        for h in s["layer_hooks"]:
            h.remove()
        s["layer_hooks"].clear()
        s["layer_hashes"].clear()
        s["check_layer_norms"] = bool(enabled)
        if not enabled:
            return True

        def make_hook(name: str):
            def _hook(_mod, _inp, out):
                if not s["check_layer_norms"] or s["tp_rank"] != 0:
                    return
                t = out[0] if isinstance(out, tuple) else out
                if torch.is_tensor(t):
                    tf = t.detach().float()
                    s["layer_hashes"].append(
                        {
                            "layer": name,
                            "shape": list(tf.shape),
                            "l2": float(tf.norm().item()),
                            "sum": float(tf.sum().item()),
                            "first": float(tf.reshape(-1)[0].item())
                            if tf.numel() > 0
                            else 0.0,
                        }
                    )

            return _hook

        lm_model = s["lm_model"]
        for idx, layer in enumerate(lm_model.layers):
            s["layer_hooks"].append(
                layer.register_forward_hook(make_hook(f"layer_{idx}"))
            )
        return True

    def pop_layer_hashes(self) -> list[dict[str, Any]]:
        s = self._verify_state
        out = list(s["layer_hashes"])
        s["layer_hashes"].clear()
        return out

    def start_capture(self, targets: dict[str, list[Any]]) -> bool:
        s = self._verify_state
        s["capture_enabled"] = True
        s["capture_targets"] = {k: (int(v[0]), float(v[1])) for k, v in targets.items()}
        s["capture_rows"].clear()
        return True

    def pop_capture(self) -> dict[str, Any]:
        s = self._verify_state
        s["capture_enabled"] = False
        out = {
            "tp_rank": s["tp_rank"],
            "comm_det_ar_inside_fwd": s["comm_det_ar_inside_fwd"],
            "comm_det_ar_after_fwd": s["comm_det_ar_after_fwd"],
            "rows": dict(s["capture_rows"]),
        }
        s["capture_rows"].clear()
        s["capture_targets"].clear()
        return out

    def set_diag(self, enabled: bool) -> bool:
        s = self._verify_state
        s["diag_enabled"] = bool(enabled)
        if enabled:
            s["diag_steps"].clear()
            s["diag_step_idx"] = 0
        return True

    def pop_diag(self) -> list[dict[str, Any]]:
        s = self._verify_state
        s["diag_enabled"] = False
        out = list(s["diag_steps"])
        s["diag_steps"].clear()
        return out

    def queue_eval80_req(self, draw: str, p_len: int, c_ids: list[int]) -> bool:
        s = self._verify_state
        s["eval80_enabled"] = True
        s["eval80_queue"].append({"draw": draw, "p_len": int(p_len), "c_ids": c_ids})
        return True

    def pop_eval80_results(self) -> dict[str, list[float]]:
        s = self._verify_state
        s["eval80_enabled"] = False
        if s["tp_rank"] != 0:
            s["eval80_results"].clear()
            return {}
        out = {k: v.tolist() for k, v in s["eval80_results"].items()}
        s["eval80_results"].clear()
        return out

    def get_mem_stats(self) -> dict[str, Any]:
        torch.cuda.synchronize()
        return {
            "physical_gpu_id": _physical_gpu_id(),
            "allocated_mib": round(torch.cuda.memory_allocated() / (1 << 20), 2),
            "reserved_mib": round(torch.cuda.memory_reserved() / (1 << 20), 2),
            "max_allocated_mib": round(
                torch.cuda.max_memory_allocated() / (1 << 20), 2
            ),
            "max_reserved_mib": round(torch.cuda.max_memory_reserved() / (1 << 20), 2),
        }

    def reset_peak_mem(self) -> bool:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return True
