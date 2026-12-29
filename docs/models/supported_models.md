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

## BI-V150 上的 GDN Conv1D 预编译

使用 V2 Runner、插件 GDN 和单步投机解码（MTP1）时，Worker 绑定 KV cache 后
会为本 rank 的首个 GDN 层预编译四种 Conv1D 特化，覆盖纯 Prefill 和混合批次
中长度是否为 16 的倍数两种情况。单请求的索引只有第 0 项，Conv1D 将其编译步长按 1 处理，
与打包后的多请求索引共用同一特化，无需额外编译或复制索引。相同布局的后续层复用编译结果。
首次启动需要编译时间，服务收到首批请求时可减少 JIT 等待。此过程不发送请求，
不执行卷积，不写入 KV cache。其他布局仍可按需编译。

## Qwen 稠密模型在 TG300 上的 Prefill

Qwen3.5 和 Qwen3.8 的 FP8 稠密路径可复用融合量化输出。对满足分派条件的
BF16 GQA（头维度 256），插件先将分页 KV 聚集到连续缓冲区。缓冲区按 4096 行
扩容，仅在同一流上复用。缺少聚集算子、捕图、流不匹配、可用显存不足或分配
失败时，沿用分页 Attention。扩容前释放旧缓冲区的引用，分配器仍可能保留显存。

Qwen3.8-27B-FP8 固定版本的部署和评测脚本
使用 8 个 TP2 实例和 MTP3。对比时固定权重、请求集和捕图档位，在相同目录分别运行
`APC=1 bash run_serve.sh` 和 `SCENARIO=S1 bash run_perf.sh`。验证融合路径时使用
本分支构建的插件和镜像依赖，记录实际版本，勿直接套用原脚本的性能结果。

## GLM 在 TG300 上的可选优化

GLM-5.3 与 GLM-5.2 共用 GLM DSA 实现。ivcore30 上的 MTP 将残差相加与
末层归一化合并，草稿头和下一步使用同一个归一化结果。ivcore11 保留原来的
分步计算。以下选项均需在启动前配置，变更后重启所有 worker 并重新捕图。

| 配置 | 生效条件及回退 |
| --- | --- |
| `VLLM_ILU_GLM_MTP_FP8_EH_PROJ=1` | 原生 FP8 后端可用时量化草稿的无偏置输入投影。默认 0，保留原权重。 |
| `VLLM_ILU_INDEXER_KV_DTYPE=fp8` | GLM 默认使用 BF16。FP8 仅在 `ivcore30` 生效（需要 128 维索引头和 64 维 RoPE），切换时重新加载权重并重建 KV 缓存；在 `ivcore11` 上设置 `fp8` 会回退为 BF16（`ivcore11` 支持 `bf16`/`int8`，见下文）。 |
| `VLLM_ILU_GLM_DSA_PERF=1` | 仅在 `ivcore30` 开启 GLM 专属策略。默认 0。Dense 和词表头 W4A8、Target W8A8、HY4、共享 logits、MTP 联合准备及后续草稿步元数据复用均依赖此项，仍需满足各自条件。开启后仅在实际复用索引且注意力后端支持时省略元数据构建，每步仍刷新槽位。 |
| `VLLM_ILU_GLM_IXMM_LL_DECODE=1` | 仅适用于 GLM（`ivcore30`、TP1、DP 多卡、线性 EP 布局及支持的 Decode 捕图档位），通过模型侧 `use_ixmm_ll_decode` 独立决策（不要求额外设置 `VLLM_ILU_V41_IXMM_LL_DECODE=1`，也不会影响显式关闭 `VLLM_ILU_V41_IXMM_LL_DECODE=0` 的 DeepSeek-V4.1），默认只覆盖 Target 主干，另开 `VLLM_ILU_GLM_DSA_PERF=1` 后可联合准备启用 CUDA Graph 的 MTP Draft 层，并仅在启用该项或 `VLLM_ILU_MOE_PACKED_INT8_DECODE=1` 时将 `noaux_tc` 路由偏置设为 FP32。默认 0，不进入选择逻辑。 |
| `VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS` | 限制上项允许的 Target/Draft 每卡捕图档位上限；过滤后为空时不注册该层。默认 0，不增加限制，单独设置不启用低延迟路径。 |
| `VLLM_ILU_IXMM_COMBINE_V2=1` / `VLLM_ILU_IXMM_LL_EAGER=1` | IXMM LL Decode 的可选子开关：V2 依赖支持 SHMEM 的 IXMM、原生 Combine V2 和按源 PE、token、pick 有序的 Dispatch V2。顺序契约或 V2 接口缺失时保留 V1。Eager 使用全组同步的最大 token 数按 TP 分片选同一档位，缺少可靠计数或超过上限时全组退出 LL。默认均为 0；设回 0 并重启即回退 Combine V1 / 仅捕图路径。 |
| `VLLM_ILU_IXMM_LL_FUSED_DISPATCH_SHARED_FC1` / `VLLM_ILU_IXMM_LL_FUSED_RECV_SHARED_FC2` | 两项默认均为 1。启用 IXMM LL Decode、TP=1 且所需算子和 Combine 后处理均可用时，必须同时设为 1 才会融合 Dispatch 与共享专家 FC1、Recv 与共享专家 FC2。将任一项设为 0 并重启，两段都回退到拆分路径。Combine V1 和 V2 遵循同一规则。 |
| `VLLM_ILU_MOE_PACKED_INT8_DECODE=1` | 显式启用 `ivcore30` `ixmm_w4a8`（无 K padding、TP1/PCP1、AG/RS 纯 Decode）及融合 EP Combine 的打包 INT8 分发路径。默认 0，关闭时保留原始 BF16/FP8 分发与量化顺序。 |
| `VLLM_ILU_MOE_RS_SHARED_OVERLAP=1` | 在 TP1 集合通信 MoE 路径上将共享专家与 ReduceScatter 重叠。默认 0，置 0 并重启回退。 |
| `VLLM_ILU_GLM_DSA_FUSED_INDEXER_META=1` | 对兼容的 GLM DSA Decode 合并索引元数据准备。默认 0。 |
| `VLLM_ILU_GLM_DSA_HY4_KV_UP_FP8=1` | 仅针对从块 FP8 在线转换为 W8A16 的 `kv_b_proj`，将权重准备和消费一起切到 HY4 FP8。离线 W8A16 不受影响。默认 0，置 0 并重启回退原 W8A16/BF16 路径。 |
| `VLLM_ILU_GLM_DSA_FP8_SHARED_LOGITS_BUF=1` | 仅在启用 FP8 Indexer 时生效：在模型初始化阶段（KV 预算探测前）按 `max(64, max_cg, max_seqs*(num_spec+2)) × align8(max_model_len)` 预分配各层共享的 BF16 Decode logits 缓冲，并以弱引用随模型/缓存释放。默认 0，避免对已有 FP8 Indexer 配置增加额外常驻显存。 |
| `VLLM_ILU_GLM_TARGET_W8A8_LM_HEAD=1` / `VLLM_ILU_GLM_TARGET_W4A8_LM_HEAD=1` | `ivcore30` 上为 Target `lm_head` 构建 W8A8 或 W4A8 代理（W4A8 优先，配合 `VLLM_ILU_GLM_TARGET_W4A8_LM_HEAD_GROUP_SIZE`，默认 128）。默认均为 0。**组合限制**：不可与 `VLLM_ILU_DP_VOCAB_GROUP_SIZE > 0` 同时启用（初始化阶段显式报 `ValueError`，防止闲忙 rank 词表集合通信次数不一致）。 |
| `VLLM_ILU_GLM_MTP_W4A8_LM_HEAD=1` | `ivcore30` 上为 MTP Draft `lm_head` 构建 W4A8 代理（配合 `VLLM_ILU_GLM_MTP_W4A8_LM_HEAD_GROUP_SIZE`，默认 128）。默认 0，置 0 并重启回退 FP8/BF16 草稿头。 |
| `VLLM_ILU_FAST_ARGMAX=1` | 默认 0。仅在 `ivcore30` 的 MTP Draft 全词表贪婪采样中启用两阶段 Triton Argmax。词表范围为 32768 至 16777216，捕图前按 Draft 词表大小预热。概率采样和局部 Argmax 归约沿用原路径。设为 0 并重启可恢复原生贪婪采样。 |
| `VLLM_ILU_KV_BACKFILL_ENABLE=1` | 启用调度器防队首阻塞的年龄受限 KV 回填（配套参数 `VLLM_ILU_KV_BACKFILL_{MAX_WAIT_S,MAX_SKIPS,MAX_SCAN,MAX_PROMOTE,MARGIN_FRAC}`，默认值 `15.0 / 6 / 16 / 2 / 0.04`）。**生效条件**：仅适用于 FCFS 调度策略（`--scheduling-policy fcfs`）且开启 `scheduler_reserve_full_isl=True`；`--scheduling-policy priority` 或关闭全长预留时自动跳过且不触发异常；开启 APC 前缀缓存时按只读前缀命中（区分复用块与可淘汰块）核算队首实际所需块数，在连接器确认异步加载前，队首按同步容量判断，候选仍扣除异步预留块。无法确认阻塞时保持原顺序，绝不越过 `PREEMPTED` 请求。默认 0，取消设置并重启即可回退。 |
| `VLLM_ILU_SKIP_BF16_INDEXER_EXTERIOR_FILL=1` | 对支持的单 DCP 半精度索引路径省略有效范围外的填充。此项影响共用该算子的模型，默认 0。 |

## DeepSeek-V4.1-Flash 在 TG300 上的可选优化

`VLLM_ILU_DSV41_PERF` 默认关闭。只有显式设为 `1` 且命中 ivcore30 时才使用下表中的路径。
子开关不能单独启用模型优化。修改配置后请重启所有相关进程，各 rank 使用相同的配置。
将总开关设为 `0` 可恢复基础模型。

| 开关 | 默认值 | 生效条件与回退 |
| --- | --- | --- |
| `VLLM_ILU_V41_PREFILL_FP8_O_PROJ` | `0` | 在 Push-PD 的 P 端与 `VLLM_ILU_PREFILL_MHC_FUSE_300=1` 配合使用。纯 Prefill 超过 128 个 token、8 组且 WO-B 为逐通道 FP8 时可用 Tensor 接口。混合批次、需跨卡归约或缺少接口时保留原投影。 |
| `VLLM_ILU_W4A8_PREFILL_W2_V2` | `0` | 仅 P 端 IxMM W4A8 的 NN 布局，W2 展开后至少 4096 行、输入 INT8 且输出 BF16。在线量化使用 NN 方法分配输出，计算后端复用已有输出缓冲区。旧版 IxMM 缺少 V2 符号时使用原 GEMM。 |
| `DSV41_SERIAL_ENGRAM` | `0` | 启用 DP 共享内存且所有 rank 都同意时，按 rank 串行加载 Engram 的权重和缩放表。需串行注册的部署请显式设为 `1`。任一 rank 加载失败时整组终止。 |
| `DSV41_FORCE_COLLECTIVE_EP` | `0` | 单机 EP8 五步 DSpark 满图默认按行数自动启用 P2P，其他配置需各 rank 显式设置 `VLLM_ILU_DSV41_EP_P2P=1`。任一 rank 将 `DSV41_FORCE_COLLECTIVE_EP` 设为 `1` 时整组回退到集合通信。 |
| `VLLM_ILU_DSV41_ONLINE_EPLB` | `0` | EP8 和 EP16 均需所有 rank 显式设为 `1`。任一 rank 关闭则全组保留静态放置（五步 EP8 满图 `max_num_seqs >= 16` 时默认自动启用主槽交换；需保留静态放置或原地更新权重时，须同时设置 `VLLM_ILU_DSV41_EP_SWAP=0` 与 `VLLM_ILU_DSV41_ONLINE_EPLB=0`）。未显式设置 `VLLM_ILU_DSV41_EP_SWAP` 时，EP8 显式开启 `ONLINE_EPLB=1` 会让出自动主槽交换；显式设置 `EP_SWAP=1` 时 Target 走主槽交换、Draft 仍独立选择在线 EPLB。 |
| `VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS` | EP8 为 4，EP16 为 8 | 每卡每层的额外副本槽数。EP8 限定为 1–15，EP16 限定为 1–39。实际槽数不一致或显存不足时保留静态放置。 |
| `VLLM_ILU_DSV41_SWA_REUSE` | `1` | 纯 Decode 图回放复用 SWA 元数据。设为 `0` 时使用原始构建流程。 |
| `VLLM_ILU_DSV41_EXTENDED_INDEXER` | `0` | 默认保留 64K–128K 候选路径。使用支持扩展宽度的算子库后可设为 `1`，接受 8 到 1048576 且为 8 的倍数的宽度。超过 128K 时按 Top-512 集合验证，索引顺序可能变化。 |

原性能对照使用 ds4.1f-iluvatar 31eef25。
镜像默认使用 ds4.1f-iluvatar e367a9c。
该版本包含 Decode 位置区间和压缩槽位映射算子，并支持 EP8 中继 P2P、Paged DSA，以及 TG300 DP8/EP8 prefill 的 `prefill_dp8_ops`、`prefill_comm` 和 `prefill_row_guard`。
Python 包和原生库应使用同一提交构建。回退到 `6da4016d` 时，需要中继的批次会回退到集合通信，Paged DSA 会回退到原 Attention 路径。
按该版算子库说明，在加载 CoreX 环境后、启动 GPU 进程前设置 `UMD_ENABLEINTERRUPTEVENTRING=0`。旧版部署请保持扩展宽度关闭。
CQ 的 CUDA Graph 在纯 Decode 时按补齐后的请求数和 token 数复用 SWA 元数据，混入 Prefill 时走原构建流程。

EP8 在线负载均衡要求 TP1、PP1、DP8、V2、FP8 KV 和 `FULL_DECODE_ONLY`。主模型和草稿模型分别检查
可回放的图。主模型每卡至少需要 48 行（全组 384），草稿模型至少需要 40 行（全组 320）。
只有存在满足门槛且走集合通信（单跳 P2P 上限为 Target 24 / Draft 20 行，中继 P2P 上限为 192 行）的图，
才为对应模型预留副本。若 EP8 草稿图全部走 P2P，则不预留草稿副本。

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

单独评估 EP8 在线 EPLB 开关时，固定同一组 8 张卡、图尺寸、权重和请求，保持 `VLLM_ILU_DSV41_PERF=1` 且两组均固定 `VLLM_ILU_DSV41_EP_SWAP=0`，
分别用 `VLLM_ILU_DSV41_ONLINE_EPLB=0` 和 `1` 重启全部 rank。确认实际启用的副本及重排次数，
记录每卡显存、可用 KV 缓存显存、KV 块数、低并发 TPOT、高并发吞吐、抢占次数和同配置精度。

### DP8/EP8 Offload Prefill 复现

TG300 DP8/EP8 Offload Prefill 的启动脚本、冻结负载和双窗口客户端在
llm-modelzoo PR #409
的 `ivcore30/DeepSeek-V4.1-Flash-1017/dp8-offload-prefill/`。
该目录与同模型的 C160、Push-PD 脚本分开维护。复现需要同时设置
`VLLM_ILU_DSV41_PERF=1`、`VLLM_ILU_ASYNC_DETOKENIZER=1`、`VLLM_ILU_API_REUSEPORT=1` 和 `DP8_FAST_OPS=1`，
其余 `DP8_*`、`P1_*`、`VLLM_ILU_V41_*` 选项以该目录 `run_serve.sh` 为准。
`DP8_*` 和 `P1_*` 只在总开关为 `1` 时生效。

ModelZoo 该提交记录的配套版本是插件 `510a513bbba08c669be0f8d101bad8a4fa69a9c8` 和
`ds4.1f-iluvatar` `e367a9c92ff24684e9614e943e052211116bc605`。
2026-12-24 作业 j-8181 用这组脚本在 CQ23、GPU 0–7、1500 MHz 复验时，
2K/4K/8K/16K 的请求合同均通过，4K 双窗 E2E 为 21566.9 tok/s/物理卡。
L19 FFN cosine 仍以 2026-12-22 作业 j-5215 的认证记录为准，本轮未重测。

## GLM-5.2 的 FP8 投影和共享专家

在 ivcore30 上，吸收式 MLA 的 K、V 投影可在每步 1 至 16 个 token 时使用
BF16 输入的 FP8 einsum。仅当输出投影接受逐行量化输入时，V 投影才直接传递
连续的 FP8 数据和每行一个 FP32 缩放值。Q 投影和 Indexer 共用量化结果时，
两端都必须支持该布局。后端、形状或对齐不满足条件时保留分步路径。

小批量 Decode 只有 Q 消费时，输出宽度 16384 且 M=1，或输出宽度 8192
且 M 为 4 至 16 时，保留 BF16 输入，让后端按原策略选择 GEMV。
当 Indexer 同步参与投影时，两路可复用同一次量化。设置
`VLLM_ILU_FUSE_NORM_QUANT=0` 可关闭归一化量化融合，不影响 V 到输出投影的
量化传递。`VLLM_ILU_GLM_DSA_FP8_ABSORB_UP=0` 可恢复 BF16 吸收投影。
MoE 的 Post Norm 仅为可复用 FP8 输入的共享专家启用融合，路由专家自行量化。
`VLLM_ILU_FUSE_ACT_QUANT` 独立控制 SwiGLU 与量化融合，默认开启。适用于动态
对称 INT8 共享专家和支持预量化输入的 ivcore30 FP8 Dense MLP 与共享专家。
设为 `0` 并重启可恢复分步计算。ivcore11 的 Dense MLP 始终沿用分步 INT8 路径。

### 验证共享专家归并

此项由 TG300 上的 GLM DSA FP8 模型单独启用，其他模型保持原累加顺序。
使用支持 `extra_residual_row_offset` 的 ixformer，打包的 FP8 MoE 可以在
归并时加上本地共享专家输出。行偏移为前序 DP rank 的 token 数之和。
使用下文链接的 ModelZoo 版本，在启动脚本副本中把固定的
`export VLLM_ILU_MOE_AG_SHARED_OVERLAP=0` 改为
`export VLLM_ILU_MOE_AG_SHARED_OVERLAP="${VLLM_ILU_MOE_AG_SHARED_OVERLAP:-0}"`。
该版本的 `dp8` 使用 TP2，验证本路径请使用 TP1、DP8 的 `decode_dp8`。

```bash
TOPOLOGY=decode_dp8 VLLM_ILU_MOE_AG_SHARED_OVERLAP=1 \
  VLLM_ILU_MOE_DECODE_PREQUANT_FP8=1 VLLM_ILU_MOE_PACKED_DEFER_SHARED_JOIN=1 \
  VLLM_ILU_MOE_FUSED_UNPACK_INDEX_EXPAND=1 bash run_serve.sh
```

各 DP rank 都要有 Decode 请求。使用 ixmm FP4FP8 后端，每卡最多 32 个专家，
所有 rank 合计的行数乘以 top-k 不超过 512。GLM-5.2 的 top-k 为 8，
所以含草稿和填充的总行数最多为 64。核对运行日志中是否同时出现
`fused_unpack=True` 和 `fold_shared=True`。只打开
`VLLM_ILU_MOE_SHARED_ROUTED_OVERLAP` 不会启用此路径。对照时将
`VLLM_ILU_MOE_AG_SHARED_OVERLAP` 设为 0，保留分步相加。
该对照同时改变共享专家重叠，单独评估归并开销需另测算子。
切换依赖或配置后需重启所有 worker、重新加载权重并重新捕图。

## GLM-5.2 FP8 的 MTP 贪心选词

在 TG300 上，GLM-5.2 FP8 可通过 vLLM 的 `use_local_argmax_reduction`
启用 MTP 草稿选词。TP1 在本卡归约词表，TP2 每个 rank 只交换候选分数和
全局 token ID。两条路径均复用原草稿头的归一化、权重和精度选择。
此选项只适用于非树形贪心草稿，不改变主模型采样。

用 ModelZoo 的 GLM-5.2 FP8 启动脚本
生成基线命令。以 `TOPOLOGY=dp4 DRY_RUN=1 bash run_serve.sh` 为例，
将输出中的 `--speculative-config` 替换为下列参数，其他参数保持不变。

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_tensor_parallel_size":2,"use_local_argmax_reduction":true}'
```

默认关闭。将该字段设为 `false` 或移除，重启所有 worker 并重新捕图，
即可恢复完整词表 logits 上的 `argmax`。两次对照应使用相同的 TP 配置。

## BI-V150S (`ivcore11`) DeepSeek-V4.1-Flash BS2 低延迟优化

`VLLM_ILU_DSV41_IVCORE11_BS2` 默认关闭（`0`），仅在 `VLLM_ILU_DSV41_PERF=1` 且命中 `ivcore11`（16× BI-V150S、`TP=2, PP=1, DP=8, EP=16`、V2 Runner、BF16 KV）时生效；所有 rank 须保持一致配置。各主要开关默认值与回退方式如下：

| 开关 | 默认值 | 生效条件、语义与回退 |
| --- | --- | --- |
| `VLLM_ILU_DSV41_IVCORE11_BS2` | `0` | 总开关。设为 `0` 并重启即可关闭 BS2 专属路径（注意 `VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK` 可在 `PERF=1` 下独立开启，完整回退至原 `PERF=1` ivcore11 执行链路须同时设 `VLLM_ILU_DSV41_IVCORE11_BS2=0`、`VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK=0` 并清空 `VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN` 后重启；若改为关闭 `VLLM_ILU_DSV41_PERF=0`，须同时清除本节新增的所有 BS2/DSpark/Router 专属环境变量以免触发严格环境校验）。开启且保持其余子开关默认时为无损配置，全关闭态不引入额外集合通信。 |
| `VLLM_ILU_DSV41_IVCORE11_DIRECT_WOB_POST` | `1` | BS2 开启时默认启用的 TP2 CUDA-IPC Direct WOB Post；设为 `0` 并重启可回退标准 AllReduce+Post。 |
| `VLLM_ILU_DSV41_IVCORE11_SMEM_TOPP` | `1` | BS2 开启时默认启用的 BF16 SMEM top-p 采样；设为 `0` 并重启可回退原采样实现。 |
| `VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK` | `0` | 可选无损加速：启用 DSpark 草稿 MoE 层 IXMM LL 解码（需与 `VLLM_ILU_DSV41_PERF=1` 和 `VLLM_ILU_V41_IXMM_LL_DECODE=1` 配合，**可在 `VLLM_ILU_DSV41_IVCORE11_BS2=0` 时独立开启**）；设为 `0` 并重启即回退。 |
| `VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN` | 空 | 可选无损加速：指定 Hot-28 跨卡专家副本 JSON 路径（挂载成功时 rank 0 输出 `Attached BS2 ReplicaController`）；清空该变量并重启即回退静态 24 专家放置。 |
| `VLLM_ILU_DSV41_ROUTER_{CORE,DEEP,MID}_{MIN_K,THRESH,LO,HI}` | `MIN_K=6, THRESH=0.0`（关闭） | 可选有损近似加速：开启三段 Router 剪枝后会改变参与计算的路由专家集合，需按需显式开启并单独评估精度；恢复默认值并重启即回到无损路径。 |

配套依赖：`ds4.1f-iluvatar` `main`（`>= 479a2ad`，提供 `dsv41_kernels.ivcore11`）及支持 V4 / `swiglu_quant` 的 `ixmm`。注意：PR 评审记录中的 16× BI-V150S 满载组合对照对应 `BS2=1` 叠加 `VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK=1` 与 `VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN` 副本计划的组合无损配置，不代表仅开启默认子开关的单项收益。

## GLM-5.3-Flash 压缩 KV 与 PD 优化（BI-V150S）

GLM-5.3-Flash（`glm5next`）在 BI-V150S（`ivcore11`、V2 Runner、BF16 权重 / 在线 Block-FP8 转 W4A8）上支持分组压缩 MLA KV Cache（`i4g32` / `i8g64`）、紧凑混合页规划（KDA + 压缩 MLA 统一对齐）、Active-Block Prefill 反量化、原生 `kpool=4` 压缩 MLA Decode、高并发 `PACKED_INT8_DECODE`（上限 `512 -> 2048`）以及纯 PD `kv_producer` 按批次跳过无效草稿步。变更配置后需重启相关 worker 并重新捕图。

### 环境变量、优先级与回退

| 开关 | 默认值 | 生效条件、优先级与回退 |
| --- | --- | --- |
| `VLLM_ILU_COMPRESSED_KV_FORMAT` | 空（`""`） | 通用压缩 MLA KV 格式开关，支持空值、`none`、`i4g32`、`i8g64`（不区分大小写）。**模型隔离与优先级**：GLM-5.3-Flash **仅读取**本通用变量，绝不回退读取旧 DS4.1 变量 `VLLM_ILU_DS41_COMPRESSED_KV_FORMAT`；DeepSeek-V4.1 在本变量为空时保留对 `VLLM_ILU_DS41_COMPRESSED_KV_FORMAT` 的兼容回退，显式设置本变量（包括 `none`）时以本变量为准。设为 `none` 或清空并重启即回退默认 BF16 KV。不可与 `--kv-cache-dtype fp8`、`VLLM_ILU_GLM5_FP8_ATTN=1`、HiSparse 或旧版 `VLLM_ILU_*_QUANT_TYPE` 同时启用。 |
| `VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT` | `1` | 仅在 GLM-5.3-Flash 启用压缩 KV 时生效。Prefill 阶段仅反量化活跃唯一压缩 KV 块后调用原生 `flash_mla_sparse_fwd(kpool=4)`。设为 `0` 并重启可回退原生压缩 Prefill MLA 路径。 |
| `VLLM_ILU_GLM5_COMPRESSED_DECODE_KPOOL4` | `1` | 仅在 GLM-5.3-Flash 启用压缩 KV 且运行期 `ixformer` 的 `quantized_sparse_mla` 支持 `kpool` 参数时生效；旧版 `ixformer` 自动回退至 `expand=True`。设为 `0` 并重启可强制回退 `expand=True`。 |
| `VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS` | `1` | 仅在纯 PD `kv_producer`（`is_kv_producer=True` 且 `is_kv_consumer=False`）、配置了静态声明支持批次远端解码标记的 connector（`IluNixlPushConnector` / `IluNixlConnector` / `IluNixlPullConnector` 或包含它们的 `MultiConnector`），且调度器通过 `kv_connector_metadata` 确认本步全部在途请求均为 `do_remote_decode=True` 且截断后有效 `max_tokens <= 1`（`dp_size > 1` 时跨 DP rank 一致确认）时生效：保留 Step-0 MTP `_run_model` 写满 MTP KV Cache，跳过无用的草稿 LM-head 采样及 `1..K-1` 步自回归解码。未接入该能力的 connector 保留原有全步融合图且 DP 零新增集合通信；遇到纯本地请求、混合批次、有效 `max_tokens > 1` 或上限不明确的远端请求，均自动走原完整草稿采样与多步解码路径（包含 `draft_logits` 写入）。设为 `0` 并重启可完全关闭。 |

### PD 传输约束与部署参考

- **PD 传输约束**：多物理页压缩 KV（如 GLM-5.3-Flash `i4g32`/`i8g64` 混合页）的 PD 传输请使用 `IluNixlPushConnector`（同步注册并传输 payload 与 FP16 scale 平面）；不支持多物理页 scale 的非打包 `IluNixlConnector` / `IluNixlPullConnector` 普通 Pull 注册路径会在初始化阶段显式报 `NotImplementedError`。
- **配套依赖**：`Dockerfile` 已将 `IXFORMER_COMMIT` 更新至 `70d6cfc839e07de6973f7e4650138e7dab6aa82e`（合入原生 `kpool=4` 压缩 MLA 与 64-CTA wave-cost split-K，保持 `ixinfer` / `ixmm` gitlink 不变）。
- **可执行部署配置**：2P1D Mooncake + `IluNixlPushConnector` 部署脚本与说明见 llm-modelzoo PR #410（分支 `perf/glm53-flash-mooncake-i4g32` -> `vllm_v0.31.0`，目录 `ivcore11/GLM-5.3-Flash/w4a8/Mooncake/deploy`），适用配置为 2×`PP8TP1` Prefill + `TP2DP8EP16` Decode、BI-V150S 32 GiB、`VLLM_ILU_COMPRESSED_KV_FORMAT=i4g32`、`--mamba-ssm-cache-dtype bfloat16`、`MTP=5`。

## GLM-5.3 INT8 KV / Indexer 与异构 PD 传输（BI-V150 / BI-V150S）

GLM-5.3（`GlmMoeDsaForCausalLM`，`model_type="glm_moe_dsa"`）在 BI-V150 / BI-V150S（`ivcore11`）上支持 opt-in 624B 分组 INT8 主 MLA KV Cache、132B 页分组 INT8 Indexer K Cache，以及基于 `IluNixlPushConnector` 的 BI-V150 -> H100/H200 `fp8_ds_mla` 异构 PD 转码（624B INT8 / 640B FP8 / 576B BF16 主 KV -> 656B `fp8_ds_mla`，132B INT8 / 128B BF16 Indexer -> 132B FP8 Indexer）。所有选项均需在启动前配置，变更后需重启所有 worker 并重新捕图。

### 主 KV 与 Indexer 开关及限制

| 开关 / 参数 | 作用范围 | 默认值 | 生效条件、限制与回退 |
| --- | --- | --- | --- |
| `VLLM_ILU_GLM_DSA_INT8_KV` / `--kv-cache-dtype int8_per_token_head` | 主 MLA KV（624B group-64 INT8） | `0` / `auto`（BF16） | 任一方式开启即启用 `ivcore11` 624B INT8 主 KV（要求 `kv_lora_rank=512`、`qk_rope_head_dim=64`、`PCP=1`、`DCP=1`、`ixformer` 具备 `glm_dsa_quant_insert_int8`）。与 `--kv-cache-dtype fp8` / `fp8_e4m3` / `fp8_glm_dsa` 严格互斥；在 `ivcore30` 上显式 fail-closed 报错。回退时将 `VLLM_ILU_GLM_DSA_INT8_KV` 置 `0`（或移除）并去掉 `--kv-cache-dtype int8_per_token_head`，重启全部 worker。 |
| `VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB` | 主 MLA INT8 Prefill 临时反量化缓冲 | `320`（MiB） | 仅在开启 624B INT8 主 KV 且未启用 HiSparse、非 CUDA Graph 捕图且 `num_tokens >= 64` 时生效：按步临时申请 BF16 反量化缓冲调用 `sparse_flash_attn`，用完即释放并与峰值探测保持一致。设为 `0` 可显式关闭临时反量化路径，直接走零缓冲 `sparse_flash_attn_int8_kv`；单步需求超过上限或显存余量不足时亦自动回退至零缓冲路径。Decode 与 CUDA Graph 始终直走 `dsa_flash_mla_sparse_fwd_diff_kv`。 |
| `VLLM_ILU_INDEXER_KV_DTYPE` | DSA Indexer K Cache（独立于主 KV） | 未设置（`bf16`） | 主 KV 与 Indexer 独立选择。`ivcore11` 支持 `bf16` / `int8`（`int8` 启用 132B 页分组 INT8 Indexer，要求 `head_dim=128`、`rope_dim=64`、`PCP=1`、`DCP=1` 及对应 `ixformer` 算子）；在 `ivcore11` 上显式传入 `fp8` 时保持回退 `bf16`（模型、Metadata Builder 与 Mooncake 命名空间三端一致）。`ivcore30` 支持 `bf16` / `fp8`，传入 `int8` 时 fail-closed 报错。 |

### 回退与恢复确认

1. **回退主 KV**：清除或设置 `VLLM_ILU_GLM_DSA_INT8_KV=0`，将 `--kv-cache-dtype` 恢复为 `auto`/`bfloat16`（或原 `fp8`），清除 `VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB`（可选，关闭 INT8 主 KV 后该变量不生效）。
2. **回退 Indexer**：清除或设置 `VLLM_ILU_INDEXER_KV_DTYPE=bf16`（两者独立，可仅回退其中一项）。
3. **重启与确认**：重启所有 P/D worker 并重新捕图；确认启动日志不再出现 `GLM-5.3 ivcore11 624B group-64 INT8 KV cache enabled` 与 `GLM-5.3 INT8 Indexer K-Cache active`，且 Mooncake / NIXL 握手恢复对应默认布局。

### 异构 PD（BI-V150 -> H100/H200）说明

- P 端（BI-V150）在 `IluNixlPushConnector`（支持 `MultiConnector` 包裹）下配置 `kv_buffer_device=cpu`、`hetero_kv_dtype=true`、`decode_cache_dtype=fp8_ds_mla` 与同 `decode_block_size`；D 端（H100/H200）以原生 `fp8_ds_mla` 运行并通过 `PYTHONPATH` 加载连接器（不依赖 `ixformer`）。
- 异构模式下双端握手统一通告 wire 标签 `("none", "legacy")` 且忽略宿主机残留的 `VLLM_ILU_DS41_*` 环境变量；同构模式下 Mooncake 命名空间对主 KV / Indexer 四种 BF16/INT8 组合严格隔离，且不影响非目标模型的命名空间。
- **部署样例与回退**：BI-V150 Prefill + NVIDIA H100/H200 Decode 异构 PD 启动与验证脚本位于配套 `llm-modelzoo` 仓库（`vllm_v0.31.0` 分支，相对路径 `ivcore11/GLM-5.3/w4a8/hetero-pd/`），提供 `--kv-mode int8`（默认开启 624B INT8 主 KV + 132B INT8 Indexer）与 `--kv-mode bf16`（完整回退全 BF16 须同时清除 `VLLM_ILU_INDEXER_KV_DTYPE` 或显式设为 `bf16`）。
