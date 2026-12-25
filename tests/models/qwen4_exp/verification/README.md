# Qwen4-MoE Deterministic Alignment Verification

Controlled reproduction scripts for the `Qwen4Exp` PLE initial-state fix,
opt-in deterministic BF16 TP all-reduce (`VLLM_ILU_DETERMINISTIC_AR`, **default off**), and
opt-in FP32 router gate (`VLLM_ILU_FP32_ROUTER_GATE`, **default off**).
The two opt-in switches are intended for precision diagnosis, numeric alignment,
and RL rollout consistency experiments — not as general production serving defaults.

## Files

- `run_matrix.py`: Runs the 32-prefix determinism matrix (`all`, `dup7`, `single0/1/7/9`,
  `single_vs_all`), reporting `target_logprob_changed`, `global_argmax_changed`,
  `sampled_token_changed`, and `raw_logits_hash_changed` (full-vocab raw logits
  SHA-256 stability across repeats), plus optional `--diag` scheduler/chunk inspection,
  optional `--eval80` cross-engine check, and optional `--perf` prefill/decode benchmark.
- `worker_ext.py`: Read-only worker extension capturing full-vocab FP64/FP32 reference
  metrics (`org_vocab_size` truncated, min-ID tie-breaking), verifying scoped
  communicator state (`inside_fwd=True`, `after_fwd=False`), and recording runtime
  package / `.so` SHA-256 metadata.
- `diag_chunked_single11.py`: Submodule-by-submodule diagnostic comparing unchunked vs.
  chunked prefill on a single prefix.
- `test_top1_extraction_counterexample.py`: CPU unit test for full-vocab argmax and
  TP shard offset / padded-vocab handling.

## Script SHA-256 Manifest

- `run_matrix.py`: `fd414aa018de4edcf0ba8cd84bc919c33fe2df4843e04a2d7437904bc719cab3`
- `worker_ext.py`: `a2c146deebb073ba9273e13782ab8362f465b8a67ceb9ee8f56b43be670c3d07`
- `diag_chunked_single11.py`: `7ffa6ddef4f744ea499d837a8a9c62612c9daed18fb7bb24918f506b67c1829a`
- `test_top1_extraction_counterexample.py`: `629fe619cd36808a9b8120b22f02bf46810f8eaa75b53ad4750b5ff30caaaed6`

*(Prior TP=8 runs used the pre-`ruff` equivalents — differing only in import order and line wrapping: `run_matrix.py` `8b921c35...`, `worker_ext.py` `c3028bab...`, `diag_chunked_single11.py` `eccd0227...`, `test_top1_extraction_counterexample.py` `4593027d...`.)*

## Fixed Inputs & Environment

Provide controlled asset paths via CLI flags or environment variables:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_ILUVATAR_ENABLE_STARTUP_PATCH=1
export QWEN4_MODEL_PATH="/path/to/qwen4-35b-a3b-merged-weights"
export QWEN4_FIXTURE_PATH="/path/to/archived_prefixes.json"
# Optional, only needed for --eval80:
export QWEN4_PROBE_DIR="/path/to/probe03"
```

Expected fixture SHA-256 (`archived_prefixes.json`, 32 prompts / 29,027 tokens):

- `960369ca7a7aa44f26b781e9255336fa03f3c76405aa3018ea9b3ce622f2621b`

## Commands

Run from repository root (`REPO=/path/to/vllm-iluvatar`), with `OV=/path/to/overlay`
containing the built `vllm_iluvatar` plugin package and `_C` extensions:

```bash
export PYTHONPATH="$OV:$REPO:${PYTHONPATH:-}"

# 1. Unit tests (CPU, 2-rank Gloo multiprocess consensus, and single-GPU CUDA tests)
python3 -m pytest -q \
  tests/distributed/device_communicators/test_ilu_communicator_all_gather.py \
  tests/model_executor/layers/fused_moe/test_ilu_gate_linear.py \
  tests/model_executor/layers/fused_moe/test_ilu_moe_runner.py \
  tests/model_executor/layers/fused_moe/test_ilu_glm5_gate_precision.py \
  tests/models/qwen4_exp/ \
  tests/test_ilu_envs_cache.py

# 2. Default candidate (PLE initial-state fix only)
VLLM_ILU_DETERMINISTIC_AR=0 VLLM_ILU_FP32_ROUTER_GATE=0 \
  python3 tests/models/qwen4_exp/verification/run_matrix.py \
    --overlay "$OV" --out-dir ./out \
    --tag ablate_ple_only --max-model-len 4096 --max-num-batched-tokens 32768 \
    --repeats 3 --expect-ple-init-buf --perf

# 3. Opt-in deterministic AR + FP32 Router Gate (B: 4096 / 32768)
VLLM_ILU_DETERMINISTIC_AR=1 VLLM_ILU_FP32_ROUTER_GATE=1 \
  python3 tests/models/qwen4_exp/verification/run_matrix.py \
    --overlay "$OV" --out-dir ./out \
    --tag B_4096_32768 --max-model-len 4096 --max-num-batched-tokens 32768 \
    --repeats 5 --expect-det-ar --expect-fp32-gate --expect-ple-init-buf --perf
```

## Verified Baseline & Runtime Disclosure

- **Merge base**: `origin/main` @ `3ef4fc74` (`changelog.md` conflict resolved at `4f5f4849`, preserving both PR #449 and `3ef4fc74` entries; `Dockerfile` pins `IXFORMER_COMMIT=c7494d7fe7c6f08ce75d0a09945930e22a9d1a3a`; `has_initial_state: optional_u8_flag` ABI verified statically, live `c7494d7f` runtime image deferred to target CI).
- **Prior TP=8 sweep scope**: `3ef4fc74` (11 commits ahead of `9a6ff251`) overlaps PR #449's 20 modified paths only in `changelog.md` (zero overlap with `vllm_iluvatar/models/qwen4_exp/*`, `ilu_communicator.py`, `ilu_gate_linear.py`, `ilu_moe_runner.py`, `envs.py`, or any PR #449 test/verification file), so prior TP=8 full-model sweep evidence was retained while full pytest and real TP=8 multi-chunk AR memory/numerical checks were re-run on `4f5f4849`.
- **Live test runtime (`ivcore11`, BI-V150S, TP=8, BF16)**: `vllm 0.31.0`, `torch 2.13.0`,
  `ixformer 0.9.0+corex.5.0.1` (`41029cb23bf8`, `libixformer.so` SHA-256 `c13a30c6536dd5a8141cbbf26201e635d24559812e73a26b67b3214419e994b3`, `libixformer_kernels.so` SHA-256 `4a1d30fe39ec9b429b4e804fb2e8280077dd0b2c7ad5522e983669ab5fac1163`).
- **Unit + Gloo multiprocess + single-GPU mocked-TP8 CUDA suite (re-run on `4f5f4849` overlay)**: **`412 passed, 11 skipped, 14 warnings in 106.94s`** (raw stdout archived in external artifact folder `round4_verify/pytest_round4_full.log`, SHA-256 `1f092b211916bf17196f22634c3f529cbd0514bc338c9475e8edcd9e601fb73d`; includes 3 `test_top1_extraction_counterexample.py` cases, 8 `test_tp_determinism_consensus.py` cases with 6 real 2-rank CPU Gloo cases, 24 `test_ilu_communicator_all_gather.py` cases, and 13 `test_ple_apc.py` cases). Note:
  - The `test_ilu_communicator_all_gather.py` memory test uses a single-GPU `fake_gather` mock simulating `world_size=8` (`<= 160 MiB` bound); **real 8-GPU collective peak memory and numerical verification** are reported immediately below.
- **Real TP=8 multi-chunk deterministic AR peak-memory & numerical check (`4f5f4849`, 8× BI-V150S `0..7`, `IluCommunicator(use_vllm_comm=True, ixfd.all_gather_into_tensor)`, `chunk_elems=8,388,608`; archived in `round4_verify/tp8_multichunk_mem_num.json` SHA-256 `d383a0f4369be426bce3272422d73c6689f734cf0622d2fc3828bd476b07e42f` and `tp8_multichunk_mem_num.log` SHA-256 `62af3f638c6a2dab29948550e4901d104257af43fed1214821136dfbc0367e74`)**:
  - `1_chunk` (`8,388,608` elem / `16.00 MiB`): peak delta **`160.0000 MiB`** on all 8 ranks (bound `160 MiB`), `max_abs_diff=0.0` vs. FP32 rank-order ref, all 8 ranks bit-identical (`20b9a6124c530962`).
  - `2_chunks` (`16,777,216` elem / `32.00 MiB`): peak delta **`160.0000 MiB`** on all 8 ranks (bound `160 MiB`), `max_abs_diff=0.0`, all 8 ranks bit-identical (`7e3de7da8bab30a1`).
  - `2_chunks_plus_tail_12345` (`16,789,561` elem / `32.0235 MiB`): peak delta **`160.0000 MiB`** on all 8 ranks (bound `160 MiB`), `max_abs_diff=0.0`, all 8 ranks bit-identical (`46c508f789a607f9`).
  - `8_chunks` (`67,108,864` elem / `128.00 MiB`): peak delta **`160.0000 MiB`** on all 8 ranks (bound `160 MiB`), `max_abs_diff=0.0`, all 8 ranks bit-identical (`aa87f9bdd1086f01`).
  - `non_contig_2_chunks_transpose` (`16,777,216` elem / `32.00 MiB`, non-contiguous): peak delta **`192.0000 MiB`** on all 8 ranks (bound `192 MiB` = `160 MiB` working buffer + `32 MiB` contiguous copy), `max_abs_diff=0.0`, all 8 ranks bit-identical (`c844bb7a1de842a6`).
  - Note: peak memory holds flat at `160 MiB` (`128 MiB` gathered + single `32 MiB` reused FP32 accumulator) across 1, 2, 2+tail, and 8 chunks.
- **TP=8 `ivcore11` core verification (`max_model_len=4096`, `max_num_batched_tokens=32768`, `config.diag=false`; offline `raw_logits_hash_changed` recomputed via `_summarize_repeats()` from archived `*_det_raw.json`)**:
  - `ablate_ple_only` (3 reps): `dup7 within=6.0315` (`raw_logits_hash_changed=0/3`), `all` full 3 reps `target=8/32`, `argmax=1/32`, `sampled=1/32`, `max_spread=6.9065`, `raw_logits_hash_changed=8/32`, `single0/1/7/9=0/1`; prefill `8.6377 s` (`3360.5 tok/s`), decode e2e `4.8917 s`, steady step `66.433 ms`, peak allocated `23570.63 MiB`.
  - `B_4096_32768` (`AR=1, Gate=1`, 5 reps):
    - **Full 5 repeats (including repeat `0`)**: `all` **`target=31/32`**, **`argmax=4/32`**, **`sampled=1/32`**, `max_spread=4.3708`, **`raw_logits_hash_changed=31/32`**; `dup7` `within=0.0`, `target=0/3`, `argmax=0/3`, `sampled=0/3`, **`raw_logits_hash_changed=2/3`** (positions `1, 2`); `single0/1/7/9=0/1` (`raw_logits_hash_changed=0/1`).
    - **Steady repeats `1..4` (excluding repeat `0`)**: `all` `target=0/32`, `argmax=0/32`, `sampled=0/32`, `max_spread=0.0`, **`raw_logits_hash_changed=1/32`** (`case_idx=1`: hashes alternate `1ce6414b1d4d` / `358d4ccc5fc4` with identical `target_logprob_f64=-5.629279` and `argmax=293`).
    - The first repeat exhibited target-logprob differences at 31/32 positions, consistent with the previously observed asynchronous batch-shape sensitivity. The exact scheduler split was not captured in this run (`config.diag=false`).
    - Because `ablate_ple_only` (3 repeats) and `B_4096_32768` (5 repeats) used different repeat counts and the earlier B run reported `0/32` across all 5 repeats, this run discloses the cold-repeat difference directly without claiming deterministic regression or equivalence across repeat counts.
    - **Combined opt-in performance cost vs. `ablate_ple_only` (AR + Gate not split)**: prefill `29.1007 s` (**`+236.9%`**) / `997.5 tok/s` (**`-70.3%`**), decode e2e `7.1399 s` (**`+46.0%`**), steady step `79.767 ms` (**`+20.1%`**), peak allocated `23575.62 MiB` (`+4.99 MiB`).

## Known Limitations

- Even under steady repeats with `AR=1, Gate=1`, full-vocab raw logits SHA-256 is **not** byte-identical everywhere (`raw_logits_hash_changed`: `1/32` in `all` repeats `1..4` at `case_idx=1`, `2/3` in `dup7`), although target logprob, global argmax, and sampled token IDs remained identical.
- Does **not** guarantee identical logits across async scheduling timing splits or differing batch `M` / chunk boundaries (`L0.linear_attn` and certain BF16 `F.linear` shapes remain batch-shape sensitive).
- Both opt-in flags incur substantial latency overhead (especially prefill `+236.9%`) and remain **default off**, scoped to precision diagnosis, numeric alignment, and RL rollout consistency experiments.
- Does **not** resolve cross-engine Megatron vs. vLLM RL probability alignment gates.
- Not yet tested on `ivcore30` GPU hardware, live `ixformer c7494d7f`, or CUDA Graph replay with `VLLM_ILU_DETERMINISTIC_AR=1`.
