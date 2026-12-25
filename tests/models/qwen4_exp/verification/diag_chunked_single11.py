# SPDX-License-Identifier: Apache-2.0
"""Compare single request case[11] unchunked (620) vs chunked (318+302) submodule by submodule."""

from __future__ import annotations

import argparse
import json
import os
from functools import wraps
from pathlib import Path
from typing import Any

import torch


class SubmoduleDiagWorker:
    def attach_diag(self, expected_overlay: str, split: int) -> dict[str, Any]:
        from vllm.distributed import get_tp_group

        import vllm_iluvatar

        assert vllm_iluvatar.__file__.startswith(expected_overlay)
        runner = self.model_runner
        tp_rank = get_tp_group().rank_in_group
        lm = runner.model.language_model
        lm_model = lm.model
        st: dict[str, Any] = {
            "tp_rank": tp_rank,
            "split": split,
            "active": False,
            "step_idx": 0,
            "events": [],
            "inputs_log": [],
            "final_logits": None,
        }
        self._dstate = st

        def snap(t: Any) -> dict[str, Any] | None:
            if not torch.is_tensor(t) or t.numel() == 0:
                return None
            tf = t.detach().float()
            # Also save token 0 and last token norm (in chunk 2, token 0 is pos=318, last is pos=619!)
            row0 = tf[0] if tf.ndim >= 2 else tf
            row_last = tf[-1] if tf.ndim >= 2 else tf
            return {
                "shape": list(tf.shape),
                "l2_first": float(row0.norm().item()),
                "sum_first": float(row0.sum().item()),
                "l2_last": float(row_last.norm().item()),
                "sum_last": float(row_last.sum().item()),
            }

        def make_hook(name: str, slice_from: bool = False):
            def _h(_m, _inp, out):
                if not st["active"] or st["tp_rank"] != 0:
                    return
                t = out[0] if isinstance(out, tuple) else out
                if not torch.is_tensor(t):
                    return
                if slice_from and st["step_idx"] == 0 and t.shape[0] == 620:
                    t = t[split:]
                st["events"].append(
                    {"step": st["step_idx"], "name": name, "stat": snap(t)}
                )

            return _h

        for idx, layer in enumerate(lm_model.layers):
            for attr in ("ple", "linear_attn", "self_attn", "mlp"):
                sub = getattr(layer, attr, None)
                if sub is not None:
                    sub.register_forward_hook(
                        make_hook(f"L{idx}.{attr}", slice_from=(split > 0))
                    )
            layer.register_forward_hook(
                make_hook(f"L{idx}.out", slice_from=(split > 0))
            )

        orig_prepare = runner.model_state.prepare_inputs

        @wraps(orig_prepare)
        def wrap_prepare(input_batch, req_states):
            out = orig_prepare(input_batch, req_states)
            if st["active"] and st["tp_rank"] == 0:
                n = int(input_batch.num_reqs)
                st["inputs_log"].append(
                    {
                        "step": st["step_idx"],
                        "n_reqs": n,
                        "n_tokens": int(input_batch.num_tokens),
                        "qsl": out["query_start_loc"][: n + 1].cpu().tolist()
                        if out.get("query_start_loc") is not None
                        else None,
                        "si": out["state_indices"][:n].cpu().tolist()
                        if out.get("state_indices") is not None
                        else None,
                        "phi": out["ple_has_initial_state"][:n].cpu().tolist()
                        if out.get("ple_has_initial_state") is not None
                        else None,
                        "ngram_ctx": out["ngram_context"][:n].cpu().tolist()
                        if out.get("ngram_context") is not None
                        else None,
                        "num_comp": req_states.num_computed_tokens.gpu[
                            input_batch.idx_mapping[:n].long()
                        ]
                        .cpu()
                        .tolist(),
                    }
                )
            return out

        runner.model_state.prepare_inputs = wrap_prepare

        orig_fwd = lm_model.forward

        @wraps(orig_fwd)
        def wrap_fwd(*args, **kwargs):
            h = orig_fwd(*args, **kwargs)
            if st["active"]:
                st["step_idx"] += 1
            return h

        lm_model.forward = wrap_fwd
        return {"tp_rank": tp_rank}

    def start(self) -> bool:
        s = self._dstate
        s["active"] = True
        s["step_idx"] = 0
        s["events"].clear()
        s["inputs_log"].clear()
        return True

    def pop(self) -> dict[str, Any]:
        s = self._dstate
        s["active"] = False
        if s["tp_rank"] != 0:
            return {}
        return {"events": list(s["events"]), "inputs_log": list(s["inputs_log"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--max-batched", type=int, required=True)
    ap.add_argument("--split", type=int, default=318)
    ap.add_argument("--out", required=True)
    ap.add_argument("--case-idx", type=int, default=11)
    ap.add_argument(
        "--model",
        default=os.environ.get("QWEN4_MODEL_PATH"),
        help="Path to merged Qwen4 model weights (or set QWEN4_MODEL_PATH).",
    )
    ap.add_argument(
        "--fixture",
        default=os.environ.get("QWEN4_FIXTURE_PATH"),
        help="Path to archived_prefixes.json (or set QWEN4_FIXTURE_PATH).",
    )
    args = ap.parse_args()

    if not args.model or not args.fixture:
        ap.error(
            "--model (or QWEN4_MODEL_PATH) and --fixture (or QWEN4_FIXTURE_PATH) "
            "are required."
        )

    from vllm import LLM, SamplingParams

    cases = json.loads(Path(args.fixture).read_bytes())["cases"]
    item = cases[args.case_idx]

    llm = LLM(
        model=str(Path(args.model).resolve()),
        skip_tokenizer_init=True,
        language_model_only=True,
        tensor_parallel_size=8,
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        worker_extension_cls="tests.models.qwen4_exp.verification.diag_chunked_single11.SubmoduleDiagWorker",
        enforce_eager=True,
        enable_prefix_caching=False,
        seed=42,
        max_model_len=8192,
        max_num_batched_tokens=args.max_batched,
        max_num_seqs=32,
        gpu_memory_utilization=0.72,
        logprobs_mode="processed_logprobs",
        disable_custom_all_reduce=True,
        engram_config={"cpu_offload": True},
        additional_config={
            "ilu_compute": {
                "schema_version": 1,
                "linear": {"native_backend": "original"},
                "moe": {"mode": "original"},
                "ple": {"backend": "original"},
            }
        },
        hf_overrides={
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
        },
    )
    llm.collective_rpc("attach_diag", args=(args.overlay, args.split))
    llm.collective_rpc("start")
    out = llm.generate(
        [dict(prompt_token_ids=item["prefix"])],
        [
            SamplingParams(
                max_tokens=1,
                temperature=0.6,
                top_p=1.0,
                top_k=0,
                seed=42,
                detokenize=False,
                logprobs=1,
            )
        ],
        use_tqdm=False,
    )[0]
    data = llm.collective_rpc("pop")[0]
    data["case_idx"] = args.case_idx
    data["prefix_len"] = len(item["prefix"])
    data["token"] = item["token"]
    data["max_batched"] = args.max_batched
    data["split"] = args.split
    data["sampled_token"] = int(out.outputs[0].token_ids[0])
    lps = out.outputs[0].logprobs[0]
    data["top1"] = {int(k): float(v.logprob) for k, v in lps.items()}
    Path(args.out).write_text(json.dumps(data))
    print("SAVED", args.out, "steps=", len(data["inputs_log"]), flush=True)


if __name__ == "__main__":
    main()
