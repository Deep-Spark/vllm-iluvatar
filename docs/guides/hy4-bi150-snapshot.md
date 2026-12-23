# HY4 prefill on BI150

On BI150 (`ivcore11`, MR), HY4 supports INT8 MLA and indexer caches,
packed M-RoPE position writes for HY4 VL, and optional prefill kernels.

This guide uses the official `Hy4-FP8-W4A8-NN` checkpoint with BF16 compute,
TP1/PP16, `--kv-cache-dtype auto` and the standard scheduler. Set
`VLLM_ILU_MLA_ATTN_QUANT_TYPE=INT8` to enable both INT8 caches. The target
model loader skips DFly draft weights. This configuration uses no external
gate calibration files.

## Dependencies

The Dockerfile pins IxFormer `2e88b465`, which includes HY4 support from PR #852.
The original HY4 integration used `10f9c33d`. Both revisions use the same
`third_party/ixinfer` gitlink for ixInfer `c9fce8af`. Use matching Python
and native builds. The INT8 Q path calls the public `concat_mla_q_int8` API.
The prefill iHC option requires the `ihc_split` module at model initialization.
Leaving the option off avoids that dependency on the default path.

## Switches and fallback behavior

Set these variables before starting workers. The four HY4 options in the
first four rows default to off. All four require MR.

| Variable | When enabled | Limits and fallback |
| --- | --- | --- |
| `VLLM_ILU_HYV4_PREFILL_IHC=1` | FP32 prefill projection, fused post/pre, optional split weights and row statistics | Requires `FUSE_IHC=1`. Above 64 tokens, widths 4096 and 6144 use a separate RMSNorm. Width 3072 keeps the existing FP32 path. |
| `VLLM_ILU_HYV4_FUSED_Q_INT8=1` | Pack and quantize NoPE512/RoPE64 Q | Requires INT8 KV. With fusion off, concatenate in BF16 and then quantize. |
| `VLLM_ILU_HYV4_INT8_MLA_VALID_PREFIX=1` | Pass valid-prefix lengths to H64/QK576 sparse MLA | Requires INT8 KV. Other head shapes keep masked attention. Both paths preserve sinks. |
| `VLLM_ILU_HYV4_FUSED_GATE_INT8=1` | Fuse sigmoid, multiply and INT8 quantization before O-projection | Requires dynamic symmetric W8A8, TP1 and contiguous BF16 inputs with more than 64 rows and 16384 columns. The projection must accept prequantized input. LoRA and online wrappers that need the BF16 tensor keep the eager gate. |
| `VLLM_ILU_HYV4_FUSE_GATE_POST_QUANT` | Legacy alias for `FUSED_GATE_INT8` | The canonical setting wins, including explicit `0`. |
| `VLLM_ILU_MLA_ATTN_QUANT_TYPE=INT8` | INT8 MLA and grouped INT8 indexer caches with FP32 scales | Requires MR, PCP=1, DCP=1 and resident sparse MLA with 512 latent and 64 RoPE channels. Leave unset for the existing cache selection. |
| `VLLM_ILU_HYV4_FUSE_IHC=1` | Enable native iHC on supported inputs (default on) | Disable for eager iHC. |
| `VLLM_ILU_HYV4_FUSE_MLA_REMAP=1` | Fused remap and count on supported INT8 prefill shapes (default on) | Other INT8 shapes use community remap and count. |
| `CUINFER_MQA_PREFILL_PARTITION=1` | Enable ixinfer partitioned MQA on supported shapes | Set before the first INT8 call. |

INT8 KV requires the V2 runner (`VLLM_USE_V2_MODEL_RUNNER=1`). Leave the
KV connector disabled because it cannot transfer the separate scale buffers.
INT8 KV and the four MR options are incompatible with FP8 PP transport,
FP8 iHC residuals and first-indexer offload. HiSparse remains available on
the mainline cache paths. INT8 MLA uses the HY4 sparse backend with or
without learnable sinks. It accepts `auto` or `bfloat16` cache dtype and
cannot share the Flash Attention KINT8 or KVINT8 layout.

With prefill iHC disabled, large projections use the mainline FP32 path,
including batches of 1024 and 2048. When enabled, split projection requires
width 6144 and a lossless weight decomposition. It supports 2048 rows for
standalone pre-projection and 4096, 4480 or 6144 rows for both standalone
and combined post/pre. Only adjacent layers in one PP stage share row
statistics. Reloading the weights invalidates the split cache.

## Automatic optimizations

These changes are independent of the four HY4 options.

- The HY4 VL model selects packed host staging through V2's
  `get_model_state_cls` on MR with M-RoPE and UVA. It reuses the standard
  position buffers. The text model and HY4 Flash keep their original model
  states.
- On MR, HY4 MLA also supports native M-RoPE for BF16 batches of 4480 or
  6144 tokens with 64 local query heads. The indexer and HY4 Flash keep
  their existing dispatch rules. Set `VLLM_ILU_HYV4_NATIVE_MROPE=0` to
  disable native M-RoPE independently of position staging.
- Online and offline dynamic symmetric W8A8 PERF paths select TN on the HY4 MR TP1
  Q-B and O projections with (N, K) equal to (16384, 2048) and (6144, 16384).
  Explicit layout overrides and projections with a BF16 tail keep their
  original layouts. The shared table retains NN for other models with the
  same dimensions.
- Local MoE shared output fusion follows the mainline runner's scheduling
  and reduction rules. This integration does not override the runner.

Use sequential shared experts. The reference prefill configuration uses
a 6144-token batch budget and a 2048-token long-prefill threshold. The
local 2048/2048 comparison uses a different budget. Match both settings
and the MQA partition option to the baseline for each experiment.

```sh
export VLLM_ILU_MOE_AG_SHARED_OVERLAP=0
export VLLM_ILU_MOE_SHARED_ROUTED_OVERLAP=0
export VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
```

## Validation scope

Run the HY4 model, cache, environment and MoE runner tests with the matching
dependency build. The switch matrix exercises MR and CQ dispatch in Python.
BI150 results cannot establish BI300 kernel correctness or full-model
throughput. For performance comparisons use the same checkpoint, prompts,
concurrency and scheduler settings on both stacks.

## Restoring the baseline

To disable the optional paths, unset the four switches and the legacy
`VLLM_ILU_HYV4_FUSE_GATE_POST_QUANT` alias, restore the previous MLA and
indexer settings, and restart the workers with fresh KV caches. To undo
automatic staging and layout choices as well, redeploy the preceding
plugin and its matching IxFormer build together.
