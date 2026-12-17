# 支持模型

本文汇总已说明支持或已提供量化配置的模型、精度形态和使用注意事项。

| 厂商 | 模型 | 运行态量化 |
| --- | --- | --- |
| DeepSeek | DeepSeek-R1 | W4A8 |
| DeepSeek | DeepSeek-V3.1 | W4A8 |
| DeepSeek | DeepSeek-V3.2 | W4A8 |
| DeepSeek | DeepSeek-V4 | W4A8 |
| DeepSeek | DeepSeek-V4.1-Flash | W4A8 |
| DeepSeek | DeepSeek-V4.1-Flash-1017 | W4A8 |
| 智谱 GLM | GLM-5.2 | W4A8 |
| 智谱 GLM | GLM-5.3 | W4A8 |
| 智谱 GLM | GLM-5.3-Flash | W4A8 |
| 腾讯 Hunyuan | Hy3 | W4A8 |
| 腾讯 Hunyuan | HY4 | FP4 |
| 腾讯 Hunyuan | Hy4-preview | W4A8 |
| MiniMax | MiniMax-M2.5 | W4A8 |
| MiniMax | MiniMax-M2.7 | W4A8 |
| MoonShot | Kimi-K2.5 | W4A8 |
| 阿里 Qwen | Qwen2 | W8A8 |
| 阿里 Qwen | Qwen3 | W8A8 |
| 阿里 Qwen | Qwen3.5 | W4A8 |
| 阿里 Qwen | Qwen3.6-35B-A3B | W4A8 |
| 阿里 Qwen | Qwen4-35B-A3B | W4A8 |
| 阿里 Qwen | Qwen3.8 | W8A8 |
| 阶跃 StepFun | Step-3.5 | W4A8 |
| 阶跃 StepFun | Step-3.7-Flash | W4A8 |

## BI-V150S (`ivcore11`) DeepSeek-V4.1-Flash BS2 低延迟优化

在 16× BI-V150S（`TP=2, PP=1, DP=8, EP=16`）解码节点上，可通过统一的 `VLLM_ILU_DSV41_PERF=1` 与 `VLLM_ILU_DSV41_IVCORE11_BS2=1`（按需叠加 `VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK=1`）启用 `models/deepseek_v41/perf/ivcore11/bs2` 算子链路。默认配置完全无损；需配套 `ds4.1f-iluvatar` `main`（`>= 479a2ad`，含 `dsv41_kernels.ivcore11`）及支持 V4 / `swiglu_quant` 的 `ixmm`。

