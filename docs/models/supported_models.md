# 支持模型

本文汇总已说明支持或已提供量化配置的模型、精度形态和使用注意事项。

DeepSeek-V4.1-Flash 单服务开启 `--swa-bounded-replay` 时，调度器可复用命中的前缀。
每层为本次调度的新 token 建立自己的滑窗 KV。冷请求零命中时，普通请求与
`prompt_logprobs` 请求都执行完整 prefill。例如输入 256 个 token、窗口为 128 时，
每层位置 128 的 query 都能读取位置 1–128 的 key（位置从 0 开始）。
PD 分离部署使用独立的边界状态交付和回放路径。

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
