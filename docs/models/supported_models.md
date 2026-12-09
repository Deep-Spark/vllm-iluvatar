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
| DeepSeek | DeepSeek-V4.1-Flash-1017 | 路由专家 W4A8（TG300） |
| 智谱 GLM | GLM-5.2 | W4A8 |
| 腾讯 Hunyuan | Hy3 | W4A8 |
| 腾讯 Hunyuan | HY4 | FP4（见下方预填充验证记录） |
| MiniMax | MiniMax-M2.5 | W4A8 |
| MiniMax | MiniMax-M2.7 | W4A8 |
| MoonShot | Kimi-K2.5 | W4A8 |
| 阿里 Qwen | Qwen2 | W8A8 |
| 阿里 Qwen | Qwen3 | W8A8 |
| 阿里 Qwen | Qwen3.5 | W4A8 |
| 阿里 Qwen | Qwen3.6-35B-A3B | W4A8 |
| 阿里 Qwen | Qwen3.8 | W8A8 |
| 阶跃 StepFun | Step-3.5 | W4A8 |
| 阶跃 StepFun | Step-3.7-Flash | W4A8 |

## DeepSeek-V4.1-Flash-1017 配套版本

当前 PR 的配套 dsv41-kernels 0.2.0 提交为 `7775d1aeabb67471fa1f3a6b049980bdda6f6572`（ixmma `390e879`）。

2026-12-07 在 TG300 上完成整模性能及精度验收的组合为 vllm-iluvatar `99f7f0dd526a638eefa03a914d4963fe1a5d774e` 和
dsv41-kernels 0.2.0 `7775d1aeabb67471fa1f3a6b049980bdda6f6572`（ixmma `390e879`）。
TP1、EP8/EP16 均使用 DSpark 5 步。定频 1500 MHz 和 DVFS 的吞吐、客户端 TPOT 及 EP8 GSM8K 见
ModelZoo 验收记录。
对应算子变更见 kernels PR #4。

## HY4 FP4 预填充验证记录

2026-11-27 使用 vllm-iluvatar `0490b046`、IxFormer `27c5be0eb` 和
llm-benchmark `be12a2cf` 复测了 c44 用例。
16 张 TG-V300 设备运行在 1500 MHz，使用 TP1、PP16。每个请求输入 85,909 个 token，
共享前缀 79,040 个 token，输出 1 个 token。每轮并发 44 个请求，门限为每轮首 token 延迟（TTFT）P50 ≤ 10 秒。

| 轮次 | 成功请求 | 整机 QPM | TTFT P50（ms） | TTFT P90（ms） |
| --- | --- | --- | --- | --- |
| 1 | 44/44 | 192.19 | 7857.88 | 12554.58 |
| 2 | 44/44 | 192.43 | 7842.58 | 12538.50 |
| 3 | 44/44 | 192.04 | 7865.70 | 12565.79 |

三轮均通过门限，共完成 132 个请求，抢占次数为 0。停服后 `verify-session` 通过。
