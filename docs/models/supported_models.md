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

## DeepSeek-V4.1-Flash 在 TG300 上的可选优化

`VLLM_ILU_DSV41_PERF` 默认关闭。只有显式设为 `1` 且命中 ivcore30 时才使用下表中的路径。
子开关不能单独启用模型优化。修改配置后请重启所有相关进程，各 rank 使用相同的配置。
将总开关设为 `0` 可恢复基础模型。

| 开关 | 默认值 | 生效条件与回退 |
| --- | --- | --- |
| `VLLM_ILU_V41_PREFILL_FP8_O_PROJ` | `0` | 在 Push-PD 的 P 端与 `VLLM_ILU_PREFILL_MHC_FUSE_300=1` 配合使用。纯 Prefill 超过 128 个 token、8 组且 WO-B 为逐通道 FP8 时可用 Tensor 接口。混合批次、需跨卡归约或缺少接口时保留原投影。 |
| `VLLM_ILU_W4A8_PREFILL_W2_V2` | `0` | 仅 P 端 IxMM W4A8 的 NN 布局，W2 展开后至少 4096 行且已有输出缓冲区。旧版 IxMM 缺少 V2 符号时使用原 GEMM。 |
| `DSV41_SERIAL_ENGRAM` | `0` | 启用 DP 共享内存且所有 rank 都同意时，按 rank 串行加载 Engram 的权重和缩放表。需串行注册的部署请显式设为 `1`。任一 rank 加载失败时整组终止。 |
| `DSV41_FORCE_COLLECTIVE_EP` | `0` | 任一 rank 设为 `1` 时整组放弃 EP P2P，使用集合通信。 |
| `VLLM_ILU_DSV41_ONLINE_EPLB` | `1` | 仅在 CQ 在线负载均衡的条件满足时使用，支持 EP8 和 EP16。设为 `0` 保留静态放置。 |
| `VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS` | EP8 为 4，EP16 为 8 | 每卡每层的额外副本槽数。EP8 限定为 1–15，EP16 限定为 1–39。实际槽数不一致或显存不足时保留静态放置。 |
| `VLLM_ILU_DSV41_EXTENDED_INDEXER` | `0` | 默认保留 64K–128K 候选路径。使用支持扩展宽度的算子库后可设为 `1`，接受 8 到 1048576 且为 8 的倍数的宽度。超过 128K 时按 Top-512 集合验证，索引顺序可能变化。 |

本次适配使用 ds4.1f-iluvatar 31eef25。
Python 包和原生库需要匹配。旧版部署请保持扩展宽度关闭。
CQ 的 CUDA Graph 在纯 Decode 时按补齐后的请求数和 token 数复用 SWA 元数据，混入 Prefill 时走原构建流程。

### 复现与对照

使用 llm-benchmark 的 TG300 单轮任务
和同目录的 GSM8K 任务。按任务说明准备本地配置、权重和数据集，指定匹配的 `TG300_PUSH_PD_BIN` 和 `TG300_VERIFY_MAPS_BIN`，在该仓库执行以下命令。

```bash
jobs=jobs/TencentCloud-TG300/deepseek-v41-flash
for profile in release dual_perf; do
    TG300_PUSH_PROFILE="$profile" llm-bench run "$jobs/push_pd_gsm8k.local.yaml"
    TG300_PUSH_PROFILE="$profile" llm-bench run "$jobs/push_pd_singleturn_c200.local.yaml"
done
```

`dual_perf` 会同时开启多个选项。核对 P、D 实际进程环境，另做单项对照时保持总开关开启，
每次只改变一个子开关，使用独立进程和缓存目录。固定同一组 16 张卡、1017 权重、16K 输入、1K 输出、
并发 200 和 400 个请求。每组预热 1 轮后测 3 轮，记录准确率、吞吐量、TTFT、TPOT、波动及显存峰值。
