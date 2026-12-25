# SPDX-License-Identifier: Apache-2.0
"""Unified Qwen4-MoE verification runner (Top-1 corrected, read-only observer).

Supports:
  - 32-prefix determinism matrix with true full-vocab argmax (FP64/FP32 ref)
  - Optional scheduler/chunked-prefill diagnostics (verifiable zero impact)
  - Optional 80-draw cross-engine alignment vs probe03 Megatron old
  - Optional prefill/decode latency & memory benchmark
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch


def _stats(delta: torch.Tensor) -> dict[str, Any]:
    x = delta.abs().double()
    return {
        "tokens": int(x.numel()),
        "mean": round(x.mean().item(), 6),
        "p95": round(x.quantile(0.95).item(), 6),
        "p99": round(x.quantile(0.99).item(), 6),
        "max": round(x.max().item(), 6),
        "out20": round((delta.double().expm1().abs() > 0.2).double().mean().item(), 6),
    }


def _summarize_repeats(
    label: str, repeats: list[list[dict[str, Any]]]
) -> dict[str, Any]:
    cols = list(zip(*repeats, strict=True))
    t_spreads = [
        max(r["target_logprob_f64"] for r in c)
        - min(r["target_logprob_f64"] for r in c)
        for c in cols
    ]
    t_spreads_f32 = [
        max(r["target_logprob_f32"] for r in c)
        - min(r["target_logprob_f32"] for r in c)
        for c in cols
    ]
    arg_spreads = [
        max(r["global_argmax_logprob_f64"] for r in c)
        - min(r["global_argmax_logprob_f64"] for r in c)
        for c in cols
    ]
    vllm_top1_flips = sum(len({r["vllm_top1_id"] for r in c}) > 1 for c in cols)
    global_argmax_flips = sum(len({r["global_argmax_id"] for r in c}) > 1 for c in cols)
    sampled_flips = sum(len({r["sampled_token_id"] for r in c}) > 1 for c in cols)
    raw_logits_hash_changed_positions = [
        i
        for i, c in enumerate(cols)
        if len({r.get("raw_logits_sha256") for r in c}) > 1
    ]
    rank_mismatch = sum(not r["all_ranks_argmax_equal"] for rep in repeats for r in rep)
    vllm_vs_ref_mismatch = sum(
        r["vllm_top1_id"] != r["global_argmax_id_f32"] for rep in repeats for r in rep
    )
    within_batch_diff = 0.0
    if label == "dup7":
        within_batch_diff = max(
            max(r["target_logprob_f64"] for r in rep)
            - min(r["target_logprob_f64"] for r in rep)
            for rep in repeats
        )
    changed_positions = [i for i, s in enumerate(t_spreads) if s > 0.0]
    argmax_flip_positions = [
        i for i, c in enumerate(cols) if len({r["global_argmax_id"] for r in c}) > 1
    ]
    return {
        "positions": len(cols),
        "repeats": len(repeats),
        "target_logprob_changed": len(changed_positions),
        "changed_positions": changed_positions,
        "target_logprob_max_spread": float(max(t_spreads)),
        "target_logprob_max_spread_f32": float(max(t_spreads_f32)),
        "global_argmax_changed": global_argmax_flips,
        "argmax_flip_positions": argmax_flip_positions,
        "global_argmax_logprob_spread": float(max(arg_spreads)),
        "vllm_top1_changed": vllm_top1_flips,
        "sampled_token_changed": sampled_flips,
        "raw_logits_hash_changed": len(raw_logits_hash_changed_positions),
        "raw_logits_hash_changed_positions": raw_logits_hash_changed_positions,
        "within_batch_target_logprob_diff": float(within_batch_diff),
        "rank_argmax_mismatch_count": rank_mismatch,
        "vllm_vs_f32_ref_top1_mismatch_count": vllm_vs_ref_mismatch,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-batched-tokens", type=int, default=32768)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--eval80", action="store_true")
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--skip-det", action="store_true")
    ap.add_argument("--expect-det-ar", action="store_true")
    ap.add_argument("--expect-fp32-gate", action="store_true")
    ap.add_argument("--expect-ple-init-buf", action="store_true")
    ap.add_argument("--layer-hash-all", action="store_true")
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
    ap.add_argument(
        "--probe-dir",
        default=os.environ.get("QWEN4_PROBE_DIR"),
        help="Path to probe03 dir for --eval80 (or set QWEN4_PROBE_DIR).",
    )
    ap.add_argument("--gpu-mem-util", type=float, default=0.72)
    ap.add_argument(
        "--expected-gpus",
        default=None,
        help="Optional comma-separated physical GPU IDs expected (e.g. 8,9,...,15).",
    )
    args = ap.parse_args()

    if not args.model or not args.fixture:
        ap.error(
            "--model (or QWEN4_MODEL_PATH) and --fixture (or QWEN4_FIXTURE_PATH) "
            "are required."
        )
    if args.eval80 and not args.probe_dir:
        ap.error("--eval80 requires --probe-dir (or QWEN4_PROBE_DIR).")

    from vllm import LLM, SamplingParams

    import vllm_iluvatar

    assert vllm_iluvatar.__file__.startswith(args.overlay), (
        f"Expected overlay {args.overlay}, got {vllm_iluvatar.__file__}"
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture_bytes = Path(args.fixture).read_bytes()
    fixture_sha = hashlib.sha256(fixture_bytes).hexdigest()
    expected_sha = "960369ca7a7aa44f26b781e9255336fa03f3c76405aa3018ea9b3ce622f2621b"
    assert fixture_sha == expected_sha, fixture_sha
    cases = json.loads(fixture_bytes)["cases"]

    llm = LLM(
        model=str(Path(args.model).resolve()),
        skip_tokenizer_init=True,
        language_model_only=True,
        tensor_parallel_size=8,
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        worker_extension_cls="tests.models.qwen4_exp.verification.worker_ext.VerifyWorkerExtension",
        enforce_eager=True,
        enable_prefix_caching=False,
        seed=42,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=32,
        gpu_memory_utilization=args.gpu_mem_util,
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

    identities = llm.collective_rpc(
        "attach_verify",
        args=(
            args.overlay,
            args.expect_det_ar,
            args.expect_fp32_gate,
            args.expect_ple_init_buf,
        ),
    )
    assert len(identities) == 8
    phys_ids = sorted(int(w["physical_gpu_id"]) for w in identities)
    assert len(set(phys_ids)) == 8, f"Duplicate physical GPUs: {phys_ids}"
    if args.expected_gpus:
        expected_phys = sorted(
            int(x.strip()) for x in args.expected_gpus.split(",") if x.strip()
        )
        assert phys_ids == expected_phys, (
            f"Unexpected physical GPUs: {phys_ids} != {expected_phys}"
        )
    (out_dir / f"{args.tag}_workers.json").write_text(json.dumps(identities, indent=2))
    print(
        f"[{args.tag}] WORKERS_OK phys={phys_ids} model={identities[0]['model_cls']}",
        flush=True,
    )

    mem_after_load = llm.collective_rpc("get_mem_stats")
    report: dict[str, Any] = {
        "tag": args.tag,
        "overlay": args.overlay,
        "fixture_sha256": fixture_sha,
        "env": {
            "VLLM_ILU_DETERMINISTIC_AR": os.environ.get("VLLM_ILU_DETERMINISTIC_AR"),
            "VLLM_ILU_FP32_ROUTER_GATE": os.environ.get("VLLM_ILU_FP32_ROUTER_GATE"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "config": {
            "max_model_len": args.max_model_len,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "max_num_seqs": 32,
            "repeats": args.repeats,
            "diag": args.diag,
            "temperature": 0.6,
            "top_p": 1.0,
            "top_k": 0,
            "seed": 42,
            "enforce_eager": True,
            "enable_prefix_caching": False,
            "disable_custom_all_reduce": True,
            "logprobs_mode": "processed_logprobs",
        },
        "worker_summary": {
            "count": len(identities),
            "physical_gpus": phys_ids,
            "vllm_version": identities[0]["vllm_version"],
            "ixformer_version": identities[0]["ixformer_version"],
            "ixformer_git_commit": identities[0]["ixformer_git_commit"],
            "ixformer_so": identities[0]["ixformer_so"],
            "native_so": identities[0]["native_so"],
            "comm_cls": identities[0]["comm_cls"],
            "num_moe_gates": identities[0]["num_moe_gates"],
            "num_gates_fp32": identities[0]["num_gates_fp32"],
            "model_deterministic_ar": identities[0]["model_deterministic_ar"],
            "comm_deterministic_ar_idle": identities[0]["comm_deterministic_ar_idle"],
            "org_vocab_size": identities[0]["org_vocab_size"],
            "padded_vocab_size": identities[0]["padded_vocab_size"],
        },
        "mem_after_load": mem_after_load,
    }

    if not args.skip_det:
        det_summary: dict[str, Any] = {}
        det_raw: dict[str, Any] = {}
        det_diag: dict[str, Any] = {}
        scenarios = [("all", list(range(32))), ("dup7", [7, 7, 7])] + [
            (f"single{i}", [i]) for i in [0, 1, 7, 9]
        ]

        llm.collective_rpc("reset_peak_mem")
        for label, indices in scenarios:
            repeats_out: list[list[dict[str, Any]]] = []
            diag_out: list[Any] = []
            for rep in range(args.repeats):
                items = [cases[i] for i in indices]
                # Predict next request IDs? No — capture ALL logits rows via worker wildcard
                # mapped back to exact target token via prompt length / output.request_id!
                start_id = int(llm.request_counter.counter)
                targets = {
                    str(start_id + j): [int(item["token"]), 0.6]
                    for j, item in enumerate(items)
                }
                if args.diag:
                    llm.collective_rpc("set_diag", args=(True,))
                if args.layer_hash_all and label == "all":
                    llm.collective_rpc("enable_layer_hashes", args=(True,))
                llm.collective_rpc("start_capture", args=(targets,))
                options = [
                    SamplingParams(
                        max_tokens=1,
                        temperature=0.6,
                        top_p=1.0,
                        top_k=0,
                        seed=42,
                        detokenize=False,
                        logprobs=1,
                    )
                    for _ in items
                ]
                outputs = llm.generate(
                    [dict(prompt_token_ids=item["prefix"]) for item in items],
                    options,
                    use_tqdm=False,
                )
                captures = llm.collective_rpc("pop_capture")
                d_steps = llm.collective_rpc("pop_diag")[0] if args.diag else None
                l_hashes = (
                    llm.collective_rpc("pop_layer_hashes")[0]
                    if (args.layer_hash_all and label == "all")
                    else None
                )

                # Verify scoping invariant: active inside forward, restored at idle!
                if args.expect_det_ar:
                    for c in captures:
                        assert c["comm_det_ar_inside_fwd"] is True, c
                        assert c["comm_det_ar_after_fwd"] is False, c

                rep_rows: list[dict[str, Any]] = []
                for j, (item, output) in enumerate(zip(items, outputs, strict=True)):
                    assert output.prompt_token_ids == item["prefix"]
                    rid = output.request_id
                    # Gather row across all TP ranks (supports both replicated sampling
                    # and batch_sharder parallel sampling).
                    rank_hits = [c["rows"][rid] for c in captures if rid in c["rows"]]
                    assert rank_hits, (
                        f"Missing {rid} across all 8 ranks; "
                        f"sample keys={[list(c['rows'])[:3] for c in captures]}"
                    )
                    r0 = rank_hits[0]
                    assert r0["target_token"] == int(item["token"])
                    # Check all ranks that received logits agree on global_argmax_id.
                    seen_argmaxes = [h["global_argmax_id"] for h in rank_hits]
                    all_eq = len(set(seen_argmaxes)) == 1
                    lps = output.outputs[0].logprobs[0]
                    vllm_top1_id = int(min(lps, key=lambda t: (-lps[t].logprob, t)))
                    vllm_top1_lp = float(lps[vllm_top1_id].logprob)
                    out_sampled = int(output.outputs[0].token_ids[0])
                    assert math.isfinite(r0["target_logprob_f64"])
                    assert out_sampled == r0["sampled_token_id"], (
                        out_sampled,
                        r0["sampled_token_id"],
                    )
                    rep_rows.append(
                        {
                            "req_id": rid,
                            "case_idx": indices[j],
                            "token": int(item["token"]),
                            "target_logprob_f64": r0["target_logprob_f64"],
                            "target_logprob_f32": r0["target_logprob_f32"],
                            "global_argmax_id": r0["global_argmax_id"],
                            "global_argmax_id_f32": r0["global_argmax_id_f32"],
                            "global_argmax_logprob_f64": r0[
                                "global_argmax_logprob_f64"
                            ],
                            "global_argmax_logprob_f32": r0[
                                "global_argmax_logprob_f32"
                            ],
                            "tie_count_f64": r0["tie_count_f64"],
                            "vllm_top1_id": vllm_top1_id,
                            "vllm_top1_logprob": vllm_top1_lp,
                            "sampled_token_id": out_sampled,
                            "all_ranks_argmax_equal": all_eq,
                            "ranks_with_logits": len(seen_argmaxes),
                            "raw_logits_sha256": r0["raw_logits_sha256"],
                        }
                    )
                repeats_out.append(rep_rows)
                if args.diag or l_hashes is not None:
                    diag_out.append(
                        {"repeat": rep, "steps": d_steps, "layer_hashes": l_hashes}
                    )
            det_raw[label] = repeats_out
            det_summary[label] = _summarize_repeats(label, repeats_out)
            if args.diag or (args.layer_hash_all and label == "all"):
                det_diag[label] = diag_out
            print(
                f"[{args.tag}] DET {label}: "
                f"t_changed={det_summary[label]['target_logprob_changed']}/{det_summary[label]['positions']} "
                f"t_spread={det_summary[label]['target_logprob_max_spread']:.6g} "
                f"arg_flips={det_summary[label]['global_argmax_changed']} "
                f"arg_spread={det_summary[label]['global_argmax_logprob_spread']:.6g} "
                f"vllm_top1_flips={det_summary[label]['vllm_top1_changed']} "
                f"sampled_flips={det_summary[label]['sampled_token_changed']} "
                f"raw_hash_chg={det_summary[label]['raw_logits_hash_changed']} "
                f"within={det_summary[label]['within_batch_target_logprob_diff']:.6g} "
                f"rank_mm={det_summary[label]['rank_argmax_mismatch_count']} "
                f"vllm_ref_mm={det_summary[label]['vllm_vs_f32_ref_top1_mismatch_count']}",
                flush=True,
            )

        single_vs_all: dict[str, Any] = {}
        for idx in (0, 1, 7, 9):
            s_vals = [r[0]["target_logprob_f64"] for r in det_raw[f"single{idx}"]]
            a_vals = [r[idx]["target_logprob_f64"] for r in det_raw["all"]]
            max_diff = max(abs(a - b) for a in s_vals for b in a_vals)
            exact_eq = (len(set(s_vals)) == 1) and (s_vals == a_vals)
            single_vs_all[f"pos{idx}"] = {
                "single_target_logprobs": s_vals,
                "all_target_logprobs": a_vals,
                "single_vs_all_target_diff": float(max_diff),
                "exact_equal": exact_eq,
                "single_argmax_ids": [
                    r[0]["global_argmax_id"] for r in det_raw[f"single{idx}"]
                ],
                "all_argmax_ids": [r[idx]["global_argmax_id"] for r in det_raw["all"]],
            }
            print(
                f"[{args.tag}] SINGLE_VS_ALL[{idx}]: max_diff={max_diff:.6g} eq={exact_eq}",
                flush=True,
            )

        report["determinism"] = det_summary
        report["single_vs_all"] = single_vs_all
        report["mem_peak_det"] = llm.collective_rpc("get_mem_stats")
        (out_dir / f"{args.tag}_det_raw.json").write_text(json.dumps(det_raw))
        if det_diag:
            (out_dir / f"{args.tag}_diag.json").write_text(json.dumps(det_diag))

    if args.eval80:
        probe_dir = Path(args.probe_dir)
        rows = {
            r["draw_id"]: r
            for g in (probe_dir.parent / "verify/grpo_groups.jsonl")
            .read_text()
            .splitlines()
            for r in json.loads(g)["draws"]
        }
        megatron_old = {}
        for i in range(8):
            for r in torch.load(
                probe_dir / f"dp{i}.pt", map_location="cpu", weights_only=True
            ):
                megatron_old[r["draw"]] = r["old"]

        sample_ids = sorted(rows.keys())
        assert len(sample_ids) == 80
        total_tokens = 0
        sp = SamplingParams(
            max_tokens=1,
            temperature=0.6,
            top_p=1.0,
            top_k=0,
            seed=42,
            detokenize=False,
        )
        audit_rows = []
        for k in sample_ids:
            row = rows[k]
            p, c = row["prompt_token_ids"], row["completion_token_ids"]
            assert len(c) == len(megatron_old[k]), (k, len(c), len(megatron_old[k]))
            assert len(c) == len(row["behavior_logprobs"])
            total_tokens += len(c)
            audit_rows.append(
                {
                    "draw_id": k,
                    "prompt_len": len(p),
                    "completion_len": len(c),
                    "prompt_sha256_prefix": hashlib.sha256(
                        json.dumps(p).encode()
                    ).hexdigest()[:16],
                    "completion_sha256_prefix": hashlib.sha256(
                        json.dumps(c).encode()
                    ).hexdigest()[:16],
                }
            )
            llm.collective_rpc("queue_eval80_req", args=(k, len(p), c))
            llm.generate([dict(prompt_token_ids=p + c)], [sp], use_tqdm=False)

        assert total_tokens == 37907, total_tokens
        res = llm.collective_rpc("pop_eval80_results")[0]
        saved = {k: torch.tensor(res[k], dtype=torch.float32) for k in sample_ids}
        torch.save(saved, out_dir / f"{args.tag}_vllm80.pt")
        d_old = torch.cat([megatron_old[k].float() - saved[k] for k in sample_ids])
        d_beh = torch.cat(
            [
                torch.tensor(rows[k]["behavior_logprobs"], dtype=torch.float32)
                - saved[k]
                for k in sample_ids
            ]
        )
        old_stats = _stats(d_old)
        beh_stats = _stats(d_beh)
        gates = {
            "mean<=0.05": old_stats["mean"] <= 0.05,
            "p95<=0.20": old_stats["p95"] <= 0.20,
            "p99<=0.50": old_stats["p99"] <= 0.50,
            "out20<=0.02": old_stats["out20"] <= 0.02,
        }
        report["eval80"] = {
            "draws": len(sample_ids),
            "tokens": total_tokens,
            "vs_mg_old": old_stats,
            "vs_orig_beh": beh_stats,
            "gates": gates,
            "gate_all_pass": all(gates.values()),
            "anchor_idx205_vllm": float(saved["bfb9eb0cdce618f8__05"][205]),
            "anchor_idx205_mg_old": float(megatron_old["bfb9eb0cdce618f8__05"][205]),
            "anchor_idx205_orig_beh": float(
                rows["bfb9eb0cdce618f8__05"]["behavior_logprobs"][205]
            ),
            "audit_sha256": hashlib.sha256(
                json.dumps(audit_rows, sort_keys=True).encode()
            ).hexdigest(),
        }
        print(
            f"[{args.tag}] EVAL80:", json.dumps(report["eval80"], indent=2), flush=True
        )

    if args.perf:
        llm.collective_rpc("reset_peak_mem")
        # Fixed prefill benchmark: 32 archived prefixes (sum 29,027 tokens).
        prefill_prompts = [dict(prompt_token_ids=c["prefix"]) for c in cases]
        prefill_tokens = sum(len(c["prefix"]) for c in cases)
        sp_pf = SamplingParams(
            max_tokens=1, temperature=0.0, detokenize=False, ignore_eos=True
        )
        for _ in range(2):
            llm.generate(prefill_prompts, sp_pf, use_tqdm=False)
        pf_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            llm.generate(prefill_prompts, sp_pf, use_tqdm=False)
            pf_times.append(time.perf_counter() - t0)

        # Fixed decode benchmark: batch of 8 prompts (len=256), generate 64 tokens each.
        decode_prompts = [
            dict(prompt_token_ids=cases[i]["prefix"][:256]) for i in range(8)
        ]
        sp_dec = SamplingParams(
            max_tokens=64, temperature=0.0, detokenize=False, ignore_eos=True
        )
        for _ in range(1):
            llm.generate(decode_prompts, sp_dec, use_tqdm=False)
        dec_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            outs = llm.generate(decode_prompts, sp_dec, use_tqdm=False)
            dec_times.append(time.perf_counter() - t0)
            assert all(len(o.outputs[0].token_ids) == 64 for o in outs)
        dec_gen_tokens = 8 * 64
        # Steady decode estimate: subtract single-step prefill of 8x256 tokens.
        sp_dec_pf = SamplingParams(
            max_tokens=1, temperature=0.0, detokenize=False, ignore_eos=True
        )
        dec_pf_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            llm.generate(decode_prompts, sp_dec_pf, use_tqdm=False)
            dec_pf_times.append(time.perf_counter() - t0)
        dec_pf_mean = statistics.mean(dec_pf_times)
        dec_only_times = [max(1e-6, t - dec_pf_mean) for t in dec_times]
        report["perf"] = {
            "protocol": "warmup_pf=2,rep_pf=5;warmup_dec=1,rep_dec=5;ignore_eos=True;temp=0.0",
            "prefill_batch": 32,
            "prefill_tokens": prefill_tokens,
            "prefill_s_samples": [round(x, 4) for x in pf_times],
            "prefill_s_mean": round(statistics.mean(pf_times), 4),
            "prefill_s_std": round(statistics.stdev(pf_times), 4),
            "prefill_tok_per_s": round(prefill_tokens / statistics.mean(pf_times), 1),
            "decode_batch": 8,
            "decode_prompt_len": 256,
            "decode_gen_len": 64,
            "decode_e2e_s_samples": [round(x, 4) for x in dec_times],
            "decode_e2e_s_mean": round(statistics.mean(dec_times), 4),
            "decode_e2e_s_std": round(statistics.stdev(dec_times), 4),
            "decode_prefill1_s_mean": round(dec_pf_mean, 4),
            "decode_only_63tok_s_mean": round(statistics.mean(dec_only_times), 4),
            "decode_step_ms_est": round(
                (statistics.mean(dec_only_times) / 63.0) * 1000.0, 3
            ),
            "decode_e2e_tok_per_s": round(
                dec_gen_tokens / statistics.mean(dec_times), 1
            ),
            "decode_steady_tok_per_s": round(
                (8 * 63) / statistics.mean(dec_only_times), 1
            ),
            "mem_peak_perf": llm.collective_rpc("get_mem_stats"),
        }
        print(f"[{args.tag}] PERF:", json.dumps(report["perf"], indent=2), flush=True)

    (out_dir / f"{args.tag}_report.json").write_text(json.dumps(report, indent=2))
    print(f"[{args.tag}] SAVED {out_dir / f'{args.tag}_report.json'}", flush=True)


if __name__ == "__main__":
    main()
