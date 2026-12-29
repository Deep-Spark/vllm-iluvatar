# Changelog

本文件记录 `vllm-iluvatar` 的版本变更。格式参考
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/)。

**版本号与适配的 vLLM 版本保持一致**：`0.26.0` 适配 vLLM 0.26.0;当 vLLM
更新至 0.27.x 时,插件版本号同步更新。同一 vLLM 版本窗口内不再手工修改插件
版本号,其间的日常构建由 CI 追加 `-<git 日期>.<git 短哈希>-<构建版本>`
后缀加以区分。

本文件自 0.26.0 起开始维护，此前的变更请查阅 git 历史。

## [Unreleased]

### Added

- ivcore11 上的 V2 Runner 在绑定 KV cache 后预编译插件 GDN 的 MTP1 Conv1D 内核，
  减少首次纯 Prefill 和混合批次的 JIT 等待。预编译不执行卷积，不发送预热请求。

- GLM-5.3（`glm_moe_dsa`）在 BI-V150 / BI-V150S（`ivcore11`）上新增 opt-in 624B INT8 主 MLA KV Cache、132B 页分组 INT8 Indexer K Cache 与 BI-V150 -> H100/H200 `fp8_ds_mla` 异构 PD wire staging：
  - 主 MLA KV 支持通过 `VLLM_ILU_GLM_DSA_INT8_KV=1` 或 `--kv-cache-dtype int8_per_token_head` 启用（默认关闭，`ivcore30` / FP8 互斥 / `PCP>1` / `DCP>1` 均 fail-closed），新增 `VLLM_ILU_GLM_DSA_INT8_PREFILL_SCRATCH_MB`（默认 `320` MiB，设为 `0` 关闭临时 BF16 反量化并直走零缓冲 `sparse_flash_attn_int8_kv`）。
  - DSA Indexer K Cache 支持在 `ivcore11` 上通过 `VLLM_ILU_INDEXER_KV_DTYPE=int8` 启用 132B 页分组 INT8（默认 `bf16`；`ivcore11` 上设 `fp8` 保持 `bf16` 回退，`ivcore30` 支持 `bf16`/`fp8`），模型、Metadata Builder 与 Mooncake 命名空间统一复用模型侧解析逻辑。
  - `IluNixlPushConnector` / `fp8_hetero` 新增 GLM-5.3 / DeepSeek-V3.2 656B `fp8_ds_mla` 模型声明式 wire 方言（支持 576B BF16、640B FP8、624B INT8 主 KV -> 656B 与 128B BF16 / 132B INT8 Indexer -> 132B FP8 转码），并通过 `compressed_kv_policy` 统一同构握手标签与兼容因子、确保异构与非目标模型隔离残留 `VLLM_ILU_DS41_*` 环境变量且 D 端零 `ixformer` 依赖。
  - 详细开关组合、架构限制、回退确认与异构 PD 配置说明见[支持模型说明](docs/models/supported_models.md#glm-53-int8-kv--indexer-与异构-pd-传输bi-v150--bi-v150s)。
- Hy4.1-Flash BF16 在 ivcore11 上接入 HY4 视觉编码器和多模态位置编码。图文请求保留 Engram 使用的原始 token ID，DFly2.1 根据每条请求的视觉位置偏移生成草稿。

- Hy4.1-Flash 原生 BF16 文本权重在 ivcore11 上接入 Native 默认策略。
  符合条件的 Linear 使用 W8A8 INT8，路由专家使用 IxInfer W4A8 NN v2。
  支持 DFly2.1 从锚点预测、前三槽融合和逐槽 logits 校正，保留旧版 DFly2 五槽路径。
  ivcore11 上 DFly2.1 草稿 Attention 和 MLP 的适用 Linear 跟随主模型 Native 策略，logits 校正的 `gate_up_proj` 也跟随 Native 策略，`down_proj` 和 `out_proj` 保留 BF16。启用 DFly 后默认按校正槽数预测 7 个 token，提前拒绝越界步数和独立草稿 LM Head。
  保留 block-FP8 入口，[原精度回退示例](docs/design/2-moe-compute-and-weight-layout.md#ivcore11-原生-bf16fp16-expert-权重)。
  旧版 Hy4-Flash FP8 使用 `HYV4FlashForConditionalGeneration` 时默认加载视觉塔，TG-V300 DP8 实测每卡模型加载显存从 19.37 GiB 增至 20.29 GiB，可能减少可用 KV Cache 容量。
  纯文本部署可在启动时添加 `--limit-mm-per-prompt '{"image":0,"video":0}'` 关闭图像和视频输入并跳过视觉塔加载。
- GLM-5.3-Flash（`glm5next`）在 BI-V150S（`ivcore11`）上新增压缩 MLA KV Cache（`i4g32` / `i8g64`）及端到端 PD / Decode 优化，并将 `Dockerfile` 的 `IXFORMER_COMMIT` 更新至 `70d6cfc8`（合入原生 `kpool=4` 压缩 MLA 算子）：
  - 新增通用压缩 KV 开关 `VLLM_ILU_COMPRESSED_KV_FORMAT`（默认空值，支持 `none` / `i4g32` / `i8g64`）：GLM-5.3-Flash 仅读取该通用变量、与旧版 `VLLM_ILU_DS41_COMPRESSED_KV_FORMAT` 严格隔离；DeepSeek-V4.1 在通用变量为空时保留旧变量兼容回退，显式设置通用变量（含 `none`）时优先生效。
  - 新增 GLM-5.3-Flash 混合页预算与对齐、Active-Block BF16 Prefill 反量化（`VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT`，默认 `1`）、原生 `kpool=4` 压缩 MLA Decode（`VLLM_ILU_GLM5_COMPRESSED_DECODE_KPOOL4`，默认 `1`，旧版 `ixformer` 自动回退 `expand=True`），以及 Mooncake / `IluNixlPushConnector` 压缩 KV payload + FP16 scale 平面传输（非打包多物理页 `IluNixlConnector` / `IluNixlPullConnector` 初始化时显式拒绝）。
  - 将 `VLLM_ILU_MOE_PACKED_INT8_DECODE` 的高并发 DP Decode token 上限从 `512` 提升至 `2048`（在 `> 512` 时切换 `moe_compute_token_index_ep_packed` 并对齐在线 `ixmm_w4a8_nn`、`ixinfer_w4a8_nn` 与离线 `compressed-tensors` W4A8 后端）。
  - 新增纯 PD `kv_producer` 批次级跳过无效草稿步优化（`VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS`，默认 `1`）：调度器通过 `kv_connector_metadata` 下发 `all_remote_decode`（兼容 `MultiConnector` 与跨 DP 一致性协商），仅在整批确认均为 `do_remote_decode=True` 时保留 Step-0 MTP KV Cache 预填充并跳过无用草稿采样与 `1..K-1` 步，纯本地/混合/未确认批次自动回落完整草稿路径。
  - 全部开关语义、优先级、回退方式与 ModelZoo 部署配置见[支持模型说明](docs/models/supported_models.md#glm-53-flash-压缩-kv-与-pd-优化bi-v150s)。

- `ivcore11` 原生 BF16/FP16 专家权重在线 W4A8 路径（`ixinfer_w4a8_nn_v2` / `ixinfer_w4a8_tn_v2`）开放 `ilu_compute.moe.quant_method` 支持 `humming`（带符号峰值映射至 `-8`）与 `mse`（24 点对数网格 + 8 步交替最小二乘 L2-MSE，设备侧加速搜索、推理零额外开销），保留 `legacy` 为默认行为，显式拒绝 `mse_rescaled` 及 `mode="original"` 下的非 `legacy` 组合；省略该项或设为 `legacy` 并重启即可回退。
- Qwen4Exp（`Qwen4-35B-A3B`）在 `ivcore11` 上支持 Mooncake PD（`IluNixlPushConnector` + `IluMooncakeStoreConnector`，保留原有 `IluNixlConnector` / `IluNixlPullConnector` Pull 路径）与 `PP>1` 流水线并行：
  - 打通多态 Mamba/GDN 与 QSA Indexer 状态的 NIXL Push 路由与恢复、PP 切分下 PLE 跨阶段状态传递与 QSA carry 宿主校验、多组末尾 MTP 草稿层 `_annotate_eagle_groups` 全组标注及 PP 调度配置 `is_eagle_group` 合并（消除多轮/语义前缀缓存回退），并修正 `ixmm_ll` 融合路由门控遵循 `use_fp32_router_gate`（不绕过 `VLLM_ILU_FP32_ROUTER_GATE=1`）。
  - `ivcore11` 专属加速路径（GDN `ixformer` gating / `RMSNormGated` 及 MTP 图内 local argmax，后者支持 `VLLM_ILU_DRAFT_LOCAL_ARGMAX=0` 回退）严格限制在 `ivcore11` 生效；MTP `fc_embedding`/`fc_hidden` 在各架构保持原有 `ColumnParallelLinear(gather_output=True)`，`ivcore30` 保留原有回退路径。
  - **PP 支持范围、切分约束与依赖边界**：
    - 支持 `PP>1` Prefill（`kv_producer`，含 `align`/`none` 与 APC/MTP）、`PP>1` Decode/Agg（`mamba_cache_mode=none` 或 `MTP=0`），以及非 PD（Agg）与 Push/Mooncake PD（`IluNixlPushConnector` / `IluMooncakeStoreConnector`）下的 `PP=1` 全量组合；原 Pull 入口（`IluNixlConnector` / `IluNixlPullConnector`）开启 APC 仍由 `model.py` 显式拒绝。
    - **QSA / PLE 宿主同 rank 切分约束**：启用 QSA carry（Push/Mooncake PD）且 `PP>1` 时，每个 QSA 层与其规范 GDN 宿主层（以及 PLE 层与其 GDN 宿主层）必须位于同一 PP rank；vLLM 默认均匀 `get_pp_indices` 切分在部分 PP 度数下会在 `_init_qsa_carry` 抛出 `ValueError`（例如 40 层 `Qwen4-35B-A3B` 默认 `PP=3` `13,14,13` 将层 `27` 与宿主 `26` 拆开，默认 `PP=8` 每段 5 层将层 `15/14` 与 `35/34` 拆开），需通过 `VLLM_PP_LAYER_PARTITION` 自定义切分规避（如 ModelZoo `#416` `ivcore11/Qwen4-35B-A3B/w4a8/Mooncake` 的 `PP=8` 切分 `5,5,6,4,5,5,6,4`，或 `PP=3` 切分 `12,16,12`）。
    - **依赖边界**：因当前锁定 `ixformer`（`70d6cfc8`）尚未提供 `build_mamba_align_layout(req_indexed_block_table=True)`，`PP>1` 非纯生产者（Decode `kv_consumer` / `kv_both` / Agg）同时开启 `mamba_cache_mode=align` 与 `MTP>0` 时将主动抛出 `NotImplementedError` 保护性拒绝。
- 新增仅针对 Qwen4Exp MoE 的两个显式 opt-in 环境变量（默认均关闭，未设置或空白均回退为 `False`）：
  - `VLLM_ILU_DETERMINISTIC_AR`：仅在 `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` 的前向作用域内临时启用 `IluCommunicator` 的 BF16 确定性 `all_reduce`（分块 `all_gather_into_tensor` + 固定 rank 顺序 FP32 累加，单块上限 `8_388_608` 元素，循环外预分配并复用单份 FP32 累加器），前向结束或抛异常时在 `finally` 中恢复原状态；`TP>1` 时在 `Qwen4ExpModel.__init__` 强制全组完成一致性与接口能力协商，任一不一致或缺失立即 `RuntimeError` fail-fast；非目标模型、`TP=1` 及 FP16/FP32 等其他 dtype 沿用默认路径。
  - `VLLM_ILU_FP32_ROUTER_GATE`：仅在 `Qwen4ExpSparseMoeBlock` 初始化时显式标记 `gate.use_fp32_router_gate`（并纳入 `Qwen4ExpModel.__init__` 的 TP 初始化一致性协商），使 `IluGateLinear` 在 CUDA 未量化路径上以 FP32 `F.linear` 计算路由 logits（优先级位于 MiniMax 与 GLM 小批 BF16 gate 之后），同时在 `IluMoERunner._try_fused_router_gate_topk` 中跳过 `router_gate_topk` 融合。
- `Qwen4ExpModelState` 中 `ple_starts`（MTP 投机路径）与 `ple_has_initial_state`（普通 prefill/decode 路径）保持严格互斥，避免 MTP 路径的冗余掩码计算与拷贝。
- 新增上述环境变量、`IluCommunicator` 确定性归约多 chunk 显存边界、TP 一致性 CPU Gloo 多进程协商、`IluGateLinear` / `IluMoERunner` 模型隔离与契约、`Qwen4ExpModelState` `ple_has_initial_state` / `ple_starts` 互斥及 `qwen_ple_dilated_conv` 脏槽位与纯 PyTorch 续算参考对比测试，并在 `tests/models/qwen4_exp/verification/` 提供受控复现入口。
- HY4 在 BI-V150 上支持 INT8 MLA 和索引缓存、V2 位置暂存及 TP1 的在线和离线 W8A8 布局优化。
  iHC、Q 量化、有效前缀和门控量化四项预填充开关默认关闭。
  开关组合、旧名兼容和恢复步骤见[HY4 使用说明](docs/guides/hy4-bi150-snapshot.md)。
- 新增 DeepSeek-V4.1 TG300 DP8/EP8 prefill 的可选开关，默认关闭：
  `VLLM_ILU_V41_SHARE_FP8_QUERY_SCRATCH`、`VLLM_ILU_V41_OFFLOAD_ENGRAM_300`、
  `VLLM_ILU_V41_OFFLOAD_BULK_KEYS`、`VLLM_ILU_V41_PREFIX_HASH_MEMO`、
  `VLLM_ILU_V41_INDEXER_FAST_META`、`VLLM_ILU_V41_SWA_FAST_META` 和
  `VLLM_ILU_V41_STAGED_WRITE_OPT`。设为 `1` 启用，设为 `0` 或不设置时保持原路径。
  专用融合还使用默认关闭的 `DP8_FAST_OPS`。上述开关以及其余 `DP8_*`、`P1_*`
  选项只在 `VLLM_ILU_DSV41_PERF=1` 时生效；总开关未设置或为 `0` 时，这些选项
  不改变执行路径。TG300 DP8/EP8 Offload prefill 在 `VLLM_ILU_DSV41_PERF=1`
  时沿用归档的模型实现、模型状态和 `wo_a` 量化方式。归档性能复现需要设置
  `VLLM_ILU_DSV41_PERF=1`。
- DeepSeek V4.1 在 TG300（`ivcore30`）CQ 性能模式下新增两项默认开启的解码优化：
  `VLLM_ILU_DSV41_DECODE_DIRECT_TOPK=1`（page=64 单 CTA 直接 Top-K 分派并拓宽
  4-query 解码 indexer 覆盖至 `4 <= rows <= 128`）与
  `VLLM_ILU_DSV41_STEADY_DRAFT=1`（EP8 稳态分块 BF16 `draft_vocab_pair` /
  `draft_vocab` 词表投影与融合 `draft_pair_step` / `steady_step` Markov 步进）。
  依赖 `ds4.1f-iluvatar` 对应算子导出，旧 wheel 自动安全回退；任一项均可通过设
  为 `0` 关闭。
- 新增 `VLLM_ILU_ASYNC_DETOKENIZER` 和 `VLLM_ILU_API_REUSEPORT`，默认关闭，
  分别启用异步长提示词解码和每个 API worker 的 `SO_REUSEPORT` 监听。
  设为 `1` 启用；不设置或设为 `0` 时保持原来的输出解码和监听方式。
  DeepSeek-V4.1 TG300 DP8/EP8 prefill 的归档性能复现需要将这两项设为 `1`。
- Qwen3.5 / Qwen3.8 稠密 FP8 模型在 ivcore30 上支持 GemmaRMSNorm 或
  SwiGLU 与 FP8 激活预量化融合。编译时沿用原路径。镜像更新至 ixformer
  `10f9c33da`，提供 `add_unit_offset` 参数和 `gather_paged_kv`。
  BF16 GQA Prefill 在头维度 256、分组比非 2 的幂且查询行数与查询头数
  乘积至少为 36864 时可聚集分页 KV。缓冲按 4096 行扩容，先释放旧引用，
  再检查新缓冲所需显存。跨流或显存不足时回退至分页 Attention。缺少对应
  接口时保留原分步量化或分页 Attention。
- GLM-5.3 支持变长 `compact_reduce_scatter` 和多网卡 NIXL `ucx_progress`。
  在 ivcore30 上，捕图时 Gate 可使用 `ixformer.linear`，GLM MTP 复用末层归一化结果。
  ivcore11 保留原始 MTP 路径。新增 `VLLM_ILU_GLM_MTP_FP8_EH_PROJ`、
  `VLLM_ILU_GLM_IXMM_LL_DECODE`、`VLLM_ILU_GLM_DSA_FUSED_INDEXER_META`
  和 `VLLM_ILU_SKIP_BF16_INDEXER_EXTERIOR_FILL`，默认均为 0。
  `VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS` 默认 0，不额外限制捕图档位。
  生效条件和回退方式见[GLM 部署说明](docs/models/supported_models.md#glm-在-tg300-上的可选优化)。
- DeepSeek-V4.1-Flash TG300 Push-PD `kv_consumer` 的 DSpark `flex-K` 支持范围扩展至 `(1, 2, 3, 4, 5)`（设置 `VLLM_ILU_DSV41_PD_DSPARK_FLEX_K=0` 可回退至固定 `k=5`）。
- DeepSeek V4.1 在 TG300 上支持异步 PP 打包传输，默认关闭。使用 V2
  eager、TP1、DP1、PP 大于 1 且关闭投机时，设置
  `VLLM_ILU_PP_SYNC_SENDRECV=0` 和 `VLLM_ILU_PP_PACKED_EXCHANGE=1`。
  `VLLM_ILU_V41_PREFILL_PP_QUANT_SENDERS=all` 允许各跳协商预填充 INT8
  传输。收端缺少解码能力时保留 BF16，布局不匹配或显存不足时回退到原通信路径。
  通过启动日志 `packed async PP exchange active` 确认命中。
  设置 `VLLM_ILU_PP_PACKED_EXCHANGE=0` 并重启可关闭打包传输。
- DeepSeek V4.1 支持在 FP4/FP8 MoE 展开前量化，设置
  `IXFORMER_V41_PREFILL_MOE_QUANT_ONCE=1` 后对 4096 至 16384 行、
  隐藏维度 5120、Top-K 为 6 的 BF16 输入生效。取消该变量并重启可回退。
  TP1 的 KV 生产端支持共享专家融合 SwiGLU 和 FP8 量化。
- DeepSeek V4.1 在 TG300 上支持 DP4×TP2 原生 FP8 路由打包。使用
  ixMM FP4/FP8 专家和等长 Decode 批次时，同时设置
  `VLLM_ILU_V41_PACKED_FP8_DISPATCH=1` 和 `VLLM_ILU_V41_PACKED_FP8_FUSED_QUANT=1`，
  主模型 Top-6 和草稿模型 Top-3 可复用 DP8 的原生打包路径。
  日志 `V4.1 native packed FP8 dispatch active` 表示已启用。
  设置 `VLLM_ILU_V41_PACKED_FP8_DISPATCH=0` 并重启可关闭打包。
- GLM-5.2 FP8 的 MTP 草稿支持通过 vLLM 的 `use_local_argmax_reduction`
  显式开启词表分片贪心选词，默认关闭。用法见[支持模型](docs/models/supported_models.md)。
- Mooncake 的逻辑布局 Decode 写回支持按请求跳过。已知下一轮将改写生成前缀时，调用方可通过
  `vllm_xargs` 传入 `ilu_mooncake_decode_writeback="skip"`。省略即恢复原有策略。
  详见[请求级控制](docs/design/mooncake-decode-writeback.md)。
- 新增多阶段 `Dockerfile` 与 `scripts/build_image.sh`:从源码构建整链路(ixinfer/ixformer/vllm 按 pin 克隆编译 + 本仓库插件),产出 CoreX 运行时镜像,并按仓库地址 + 打包日期打 tag。
- 运行镜像按目标架构安装 `dsv41_kernels`，构建阶段检查原生主库加载并记录算子源码版本。
- 新增《如何搭建 vllm-iluvatar 开发环境》开发文档。
- 新增 `LICENSE`(Apache-2.0)与项目 logo;`pyproject.toml` 声明 `license` 字段。
- 新增 DeepSeek-V4 Flash FP8 的 DSpark draft model，以及 KV cache 跨距校验。
- 新增 DeepSeek-V4 Flash 社区 block-outermost KV 布局 CPU 回归测试。
- DeepSeek-V4.1 CQ 性能模式（`VLLM_ILU_DSV41_PERF=1`）下单机 EP8/TP1/PP1 五步 DSpark 解码默认启用 CUMEM P2P、自动拓扑识别中继（`vote6` / `vote6-front`，Draft 共享 Target 的 256 MiB slab 零新增显存，`<= 400 KiB` 词表分片采样与 Target 校验收集走 `relay_allgather`）、48 主槽在线专家交换（每卡 `max_num_seqs >= 16` 且全局 `rows * world >= 768` 的 Target 满图，含 193–512 行紧凑包 AGRS 图）以及相邻共享层 paged DSA 工作区复用；提供 `VLLM_ILU_DSV41_EP_P2P`、`VLLM_ILU_DSV41_EP8_RELAY_PROFILE`、`VLLM_ILU_DSV41_EP_SWAP` 开关控制，拓扑不匹配、中继初始化失败或旧版算子包时自动回退至单跳 P2P / AGRS / IXCCL。
- V2 runner 在 DP 大于 1 且开启合并调度同步时，可设置
  `VLLM_ILU_DP_GATHER_BROADCAST=1`，由根进程收集各 rank 的调度列后广播。
  默认值为 `0`，沿用 AllReduce。同一 DP 组的设置须一致。
  [DP/EP 指南](docs/guides/5-how-to-use-dp-ep.md) 介绍了启动检查和回退方法。
- 将 DeepSeek-V4 / V4.1 插件适配到 vLLM 0.31，并打通 sparse SWA
  bounded replay（`replay_start`）。
- DeepSeek-V4.1-Flash 的 ivcore11（BI-V150S）性能路径新增 BS2 低延迟解码算子链路，默认关闭（`VLLM_ILU_DSV41_IVCORE11_BS2=0`）。在 16× BI-V150S（`TP=2, PP=1, DP=8, EP=16`、V2、BF16 KV、`VLLM_ILU_DSV41_PERF=1`）下设置 `VLLM_ILU_DSV41_IVCORE11_BS2=1` 可启用无损 BS2 路径；可选叠加 `VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK=1`（默认 `0`，DSpark 草稿层 IXMM LL 解码，可在 `BS2=0` 时独立开启）、`VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN=<json>`（默认空，Hot-28 跨卡专家副本计划）以及默认开启的子开关 `VLLM_ILU_DSV41_IVCORE11_DIRECT_WOB_POST=1`、`VLLM_ILU_DSV41_IVCORE11_SMEM_TOPP=1`；另有默认关闭的有损三段 Router 剪枝开关 `VLLM_ILU_DSV41_ROUTER_{CORE,DEEP,MID}_{MIN_K,THRESH,LO,HI}`。完整回退至原 `PERF=1` ivcore11 链路需同时设 `VLLM_ILU_DSV41_IVCORE11_BS2=0` 与 `VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK=0`（并清空 `VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN`）后重启；若关闭 `VLLM_ILU_DSV41_PERF=0` 需同时清除上述新增专属环境变量再重启。详见[模型说明](docs/models/supported_models.md#bi-v150s-ivcore11-deepseek-v41-flash-bs2-低延迟优化)。
- DeepSeek-V4.1-Flash 的 ivcore30 可选路径新增EP8 在线负载均衡（EP8 和 EP16 均默认关闭）、纯 Decode 补齐批次的 SWA 元数据复用、扩展宽度 Indexer、Prefill FP8 输出投影及 W4A8 W2 分派。支持串行加载共享 Engram 和整组回退至集合通信。总开关默认关闭，启用条件及迁移方式见[模型说明](docs/models/supported_models.md#deepseek-v41-flash-在-tg300-上的可选优化)。
- DeepSeek-V4 FP8 原生 MXFP4（f4f8）routed experts 在
  `VLLM_ILU_DECODE_EP_BACKEND=deepep_low_latency` 且配置 backend 不是
  `deepep_low_latency` 时走 batched DP+EP：`IluMxfp4MoEMethod` 返回
  `mxfp4_w4a8` quant config，`select_gemm_impl` 复用
  `IluMoEBatchedExpertsFp8`，并在 `silu`/`swiglu` 缺少正的
  `swiglu_limit` 或权重不是 ixmm 布局时直接报错。把
  `--all2all_backend` 本身配成 `deepep_low_latency` 不会走这条实现。
- `IluDeepseekV4Fp8MoE` 保留 feat 上的 decode-only 低延迟入口：非 W4A8
  且实现了 `select_gemm_impl` 的方法（含原生 MXFP4）在
  `VLLM_ILU_DECODE_EP_BACKEND=deepep_low_latency` 且所有 rank 都是 decode
  时走 `forward_dp_ep_deep_ep`。Prefill 仍走社区 runner。转换后的 W4A8
  仍在整个 DP+EP step 上走 `forward_dp_ep`。纯低延迟 decode 的数值结果
  尚未覆盖。

### Removed

- 移除 `OptNixlConnector`（`vllm_iluvatar/distributed/kv_transfer/kv_connector/v1/opt_nixl/`）及其专属环境变量 `VLLM_ILU_NIXL_SCHEDULER_ADDR`、`VLLM_ILU_NIXL_FORCE_PER_RANK_SEND` 与 `VLLM_ILU_NIXL_UCX_PROVIDER`；PD 场景请改用 `IluNixlPushConnector` / `IluNixlPullConnector` / `IluNixlConnector`。
- 移除已弃用且不再参与推理的环境变量 `VLLM_ILU_MIX_QUANTIZATION_TYPE`
  （含旧名 `VLLM_MIX_QUANTIZATION_TYPE`）、`VLLM_ILU_DS4_MQA_QUANT_TYPE`、
  `VLLM_ILU_NIXL_HOST_DTYPE`、`VLLM_ILU_NIXL_WRITE_USE_HOST_BUFFER` 和
  `VLLM_ILU_NIXL_DS32_QUANT_AFTER_TRANSFER`。请从启动脚本和部署配置中删除这些变量，
  无需替代配置。继续设置会触发未知环境变量告警，开启严格环境校验时会导致启动失败。
- 移除 `third_party/ixformer`、`third_party/vllm` 两个 submodule、`.gitmodules` 及仅用于驱动 submodule 构建的 `scripts/build_third_party.sh`;ixformer / vllm 的锁定 commit 改由根目录 `Dockerfile` 的构建参数(`IXFORMER_COMMIT` / `VLLM_COMMIT`)管理。

### Changed

- `VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P` 在 `ivcore11`（MR）架构上改为默认开启（`ivcore30` 等其他架构仍默认关闭），并将 `PPHandler` 全局补丁统一收口至单一注册入口 `patch_pp_utils`；仅在 `ivcore11` 的 V2 `PP>1` worker 初始化 `PPHandler` 且 PP `ixfd_group` 可用时，若未显式设置 `IXCCL_PRIM_P2P_LEVEL` 或 `NCCL_PRIM_P2P_LEVEL`，自动设置 `IXCCL_PRIM_P2P_LEVEL=1` 以启用 IXCCL 2.28+ Copy-Engine P2P（`ixcclLaunchCeP2p`），规避 MR 256-slot 事件表下 PP 常驻计算核广播/收发互锁（SWDRV-5168），同时不影响 `PP=1` 模型、V1 runner、`VLLM_FORCE_NCCL_COMM=1` 回退、`ivcore30` 显式开启及主进程环境；并移除 `tests/model_smoke/models/glm-5-3-flash.json` 中的 `VLLM_FORCE_NCCL_COMM=1`。**回退/覆盖**：启动前显式设置 `VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P=0` 可完整回退至社区 PP broadcast（不设置 `IXCCL_PRIM_P2P_LEVEL`，需重启 worker）；仅设置 `IXCCL_PRIM_P2P_LEVEL=0` 会关闭 CE-P2P 但仍保持 `ixfd` kernel send/recv（仅用于排障对照）。
- Qwen4 关闭 prefix caching 时支持通过 `IluNixlConnector` 或
  `IluNixlPullConnector` 做 PD 恢复；当前验证条件为 Prefill/Decode 同 TP、
  同 block size，`IluNixlPushConnector` 及其他连接器会在启动时拒绝。
  回退为非 PD 时移除 `--kv-transfer-config` 后按单实例启动。启动命令见
  ModelZoo #399 的配套说明。
- `IluNixlPushConnector` 的 `engine_ttl` 默认值由 `3600.0` 调整为 `0.0`，默认关闭单边空闲 TTL 淘汰（避免单边 `remove_remote_agent` 后重握手导致 UCX 1.21 多分片 `PUSH_REG` AM 静默丢包）。**前提**：依赖 `vllm-router` 对称 `disconnect` teardown 或同 `(host, port)` 替换回收旧 peer；无 router 且动态扩缩容换 IP 的部署中旧 peer 不会靠 TTL 自动回收。**回退/显式开启**：设置 `kv_connector_extra_config["engine_ttl"] > 0`（需重启）；显式开启 `engine_ttl > 0` 仍存在半对称 `ucp_ep` 丢包风险，建议同时配置 `push_registration_max_retries > 0`。
- `patch_pynccl_wrapper` 默认设置 `NCCL_RAS_ENABLE=0`（规避 CoreX NCCL warmup 期间 `ras/peers.cc:549` 段错误；作用于 `ivcore11`/`ivcore30` 公共路径，不改变集合通信 kernel）。**回退/覆盖**：启动前显式设置 `NCCL_RAS_ENABLE=1`（需重启 worker）。
- 镜像默认的 `ds4.1f-iluvatar` 提交由 `18107f59` 更新为 `e367a9c92ff24684e9614e943e052211116bc605`。该提交已合入 `main`，包含 TG300 DP8/EP8 prefill 算子。回退时给 `scripts/build_image.sh` 传入 `--build-arg DSV41_COMMIT=<已验证的完整提交号>` 并重建镜像。
- DSV4.1 的非均匀 PP CPU Offloading 优化改为显式开启。使用该优化时需设置 `VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED=1`，并配置 PP > 1 和 `OffloadingConnector`（可作为 `MultiConnector` 子项）。未设置或设为 `0` 时沿用上游容量规划，不影响 Indexer scale 显存预留。

- GLM-5.2 在 ivcore30 上按投影能力复用 FP8 输入，打包的 FP8 MoE 可在
  归并时按 DP 行偏移加入共享专家结果。该归并要求启用共享专家与 AllGather 重叠。
  仅 Q 投影的小批量 Decode 按形状保留 GEMV 分派，V 投影的量化复用独立于
  `VLLM_ILU_FUSE_NORM_QUANT`。`VLLM_ILU_FUSE_ACT_QUANT=0` 可独立关闭
  SwiGLU 与 INT8 或 FP8 量化融合。ivcore11 Dense MLP 沿用原分步量化。
  适用条件和回退方法见[支持模型](docs/models/supported_models.md)。

- 插件环境变量统一到 typed reader（`is_set` 与 reader 对齐）。
- **(迁移)** `apply()` 之后 `vllm_iluvatar.envs.X` 走社区 `vllm.envs`；服务
  `enable_envs_cache()` 后 **`envs.X` 冻结**（再改 OS env 不生效）。`is_set(name)`
  仍是 live「OS 上有没有非空」，与值缓存无关；冻结后再改 env 可能导致
  `is_set` 与 `envs.X` 不一致，服务起来后不要改这些变量。
- `_bool/_int/_float/_str_reader` 支持 opt-in ``default=None``：未设置或空白时返回
  `None`（三态/可选）。默认值不变；值解析见下条。
- **(迁移)** 空/空白 = 未设置（回默认），不再当 False。旧写法 `export VLLM_ILU_X=`
  对默认开启的开关无效，请改成 `=0` / `=false` / `=off`。布尔接受
  `1/true/yes/on/y` 与 `0/false/no/off/n`；以前 call site 只认字面 `1` 的脚本
  （如 `TOP_P_BF16_SORT=true`）现在会按字面生效。`VLLM_ILU_V41_DISABLE_ENGRAM`
  从「非 `0` 即禁用」改为布尔解析：`=false`/`=off` 不再禁用 Engram。
- **(迁移)** NIXL 去掉内置 lab 默认地址。PD 必须显式设置
  `VLLM_ILU_NIXL_PROXY_ADDR`（或 `IXLLM_ADDR_PD`）；建议同时设
  `VLLM_ILU_NIXL_SERVER_ADDR`。`opt_nixl` 启动时缺 PROXY 直接 `ValueError`，
  缺 SERVER 在 scheduler 打一次 warning（不再拖到首个请求才失败）。
- `VLLM_ILU_V41_REMOTE_REPLAY_ALIGN2` 默认开启；`opt_nixl` 与 push/pull 共用
  `is_dsv41_config` + 同一套 gate：显式 `0` 可关掉。P/D 两侧需同时升级或同时设置。
- **(迁移)** Mooncake 和运行时索引缓存通过 `indexer_kv_dtype_for_config()`
  按模型与目标架构选择精度。GLM DSA 通过 `VLLM_ILU_INDEXER_KV_DTYPE`
  解析索引精度，与 `--kv-cache-dtype` 独立，未设置默认 `bf16`：`ivcore30`
  支持 `bf16`/`fp8`（拒绝 `int8`）；`ivcore11` 支持 `bf16`/`int8`（显式
  传入 `fp8` 自动回退为 `bf16`），详细支持范围与算子条件见[支持模型](docs/models/supported_models.md)。
  Mooncake 缓存键现在使用 GLM DSA 的实际索引精度。即使沿用默认配置，
  升级后也可能无法命中旧缓存，需要重新预热。预填充和解码端须使用相同的索引精度。
  GLM5Next 沿用专用解析规则。V4.1/DS4 仍优先使用专用设置，
  其次使用显式设置的 `VLLM_ILU_INDEXER_KV_DTYPE`，默认使用 `fp8`。
- 新增 `VLLM_ILU_MOE_SPLIT_GEMV_TILES`（默认 `0`，关闭），用于显式开启 `ivcore30`
  公共 `IxMMFP4FP8Backend`（普通与 packed 两个 EP 路由入口）的成对分组 GEMV 专家分块
  （`split_gemv_tiles`）。开启后还需满足 `mode=1`、`w13_gemm_mode in (None, 1)`、
  三列布局及 `ixformer` 算子支持；在锁定版 `ixformer@70d6cfc8` 上遇到多热点拆出
  `>= 8` 槽的偏斜负载存在 `+3.2% ~ +11.9%` 耗时回退风险，取消设置或显式设 `0` 并重启即可回退。
  详见 [DP + EP 使用指南](docs/guides/5-how-to-use-dp-ep.md)。
- **(迁移)** `VLLM_ILU_CUDA_MEM_FRACTION=0` 恢复为非法（须 `(0, 1]`）；未设置仍为不限。
- **(迁移)** `VLLM_ILU_V41_PREFILL_FUSED_Q` 不再代表有效 fused-Q 开关（默认 False）；
  请读 `VLLM_ILU_V41_FUSED_Q_QUANT`（默认 ON，仍 OR 旧 PREFILL 名）。
- **(迁移)** 旧名 `ILU_GLM5_PROFILE` 不再读取；请改用 `VLLM_ILU_GLM5_PROFILE`。
- 注册 Mooncake/KV-event 变量：`VLLM_ILU_MOONCAKE_AUTO_KV_EVENTS`、
  `..._ENDPOINT`、`..._TOPIC`、`VLLM_ILU_KV_POOL_METRICS_URL`、
  `VLLM_ILU_KV_OFFLOAD_SHARED`。
- 量化模块按职责重新组织:`configs/`(checkpoint 配置)、`backends/`(执行
  实现)、`ilu_runtime/`(runtime 配置驱动的加载期量化)、`conversions/`(格式转换)、`common/`。顶层
  `ilu_*.py` 不再逐个自动发现,改由 `_registration.py` 按依赖顺序显式导入。
  对外注册的量化方法名与行为不变。
- **(不兼容)** 四个 online 量化方法改名,`additional_config` 中的
  `iluvatar.method` 需同步更新:`IluFp8ToW4A8NNMoEMethod` →
  `IluFp8ToW4A8NNOnlineMoEMethod`、`IluFp8ToW8A8Int8LinearMethod` →
  `IluFp8ToW8A8Int8OnlineLinearMethod`、`IluMxfp4ToW4A8TNMoEMethod` →
  `IluMxfp4ToW4A8TNOnlineMoEMethod`、`IluNativeToW8A8Int8LinearMethod` →
  `IluNativeToW8A8Int8OnlineLinearMethod`。旧名字不再解析,沿用旧名的配置
  会在启动时报错并列出当前已注册的方法名。
- 面向开源:README 精简为公开版(logo/badge/License 小节);清理 guide 文档中的内部引用(私有数据路径改为 `/path/to/model`、移除内部 bitbucket commit 链接)。
- GLM / DeepSeek-V4 MoE 构造改为社区 `FusedMoEFactory`（0.27 去掉 `FusedMoE` 导出）。
- `IluMultiHeadLatentAttentionWrapper.__init__` 增加
  `non_causal_multi_token_decode` 与
  `allow_short_prefill_indexer_scoring_skip`，满足 OOT 前缀签名检查。
- `IluCommunicator` 接受并转发 `use_all2all`，对齐 0.27 `GroupCoordinator`。
- DeepSeek-V4 Flash FP8 KV spec 显式提供 `state_content_bytes=584`，适配
  vLLM 0.30 的 `AttentionSpec` 页宽计算，并保留社区 KV cache 分组、准入和
  block-outermost 分配。
- `version.json` 版本与依赖窗口改为 0.31；ixformer / vllm 锁定 commit 改由
  `Dockerfile` 的 `IXFORMER_COMMIT` / `VLLM_COMMIT` 管理。ixformer pin 跟随
  `master@573eda3f`（已包含 V4.1 `739abab2`）。

### Fixed

- 修复 DeepSeek-V4.1 `ivcore11` Decode 在 `MultiConnector` 下漏读 `mm_encoder_on_prefill_only` 的问题。顶层未设置时读取子配置，显式顶层值优先。
- 修复混合注意力（含 `SlidingWindowMLASpec` / SWA）开启 EAGLE/MTP 投机解码（`use_eagle_block_drop=True`）时 `IluMooncakeStoreConnector` CPU Offload 前缀缓存命中率退化为 `0%` 的问题：`MooncakeStoreCoordinator` 新增 `replay_boundaries()` 对齐上游 `KVCacheCoordinator.get_replay_boundaries`（写回边界前移 1 个 `lcm_block_size`），跨 PP 阶段通过 `_ilu_kv_cache_eagle_group_ids` 广播全局 `is_eagle_group` 保持 rank 0 查表与各存储 stage 一致，并经向下兼容的 ZMQ lookup 响应扩展帧（`4+8k` 旧帧 / `8+8k` 携带 `shared_prefix_boundary` 帧）将 Mooncake 侧发现的 post-EAGLE-drop Marconi 共享前缀分叉点双向同步到本地 `SlidingWindowManager` 与 Mooncake `store_mask()`（不改变非混合模型、关闭投机或旧线协议行为）。回退时可切回上一版本插件（`6edd0f0`）并重启服务，或在部署端通过 `additional_config` 关闭 `loop_kv_cache_swa`。
- 修复 `IluCommunicator.__init__` 无条件调用父类 `CudaCommunicator.__init__` 导致所有 `world_size > 1` 通信组（`tp` / `pp` / `dp` / `edp` / `ep` 等）冗余创建未使用 `PyNcclCommunicator` 并额外占用启动显存的问题（如 DeepSeek-V4.1 `TP1×DP16` 每卡多占约 240–504 MiB HBM 击穿高 `gpu_memory_utilization` 启动阈值）：改为直接调用 `DeviceCommunicatorBase.__init__` 并保留 `CudaCommunicator` 契约属性与 `all2all_manager` 单次初始化，新增集体按需接口 `ensure_pynccl_comm()`，仅对上游 `eplb` 专用组在构造期自动初始化，以及在 `ivcore30` DeepSeek-V4.1 `_CQWorkerState.__init__` 经全组一致投票后按需为 `ep` 组初始化；不影响直接构造 `PyNcclCommunicator` 的 AFD 与 `weight_transfer` 路径。作用于 `ivcore11` / `ivcore30` 公共通信器路径；回退时切回上一版本插件并重启 worker。
- 修复 Qwen4Exp 非投机推理路径调用 `qwen_ple_dilated_conv` 时未传 `has_initial_state` 导致新请求复用已释放 GDN slot 读入脏 `ple_conv_window` 状态的问题：`Qwen4ExpModelState` 新增持久化 `torch.uint8` 缓冲 `_ple_has_initial_state_buf`（`num_computed_tokens > 0` 置 `1`，新请求、padding 与 dummy 置 `0`），并通过 `Qwen4ExpModel` / `Qwen4ExpDecoderLayer` 透传至 `Qwen4ExpPLELayer._cuda_dilated_conv`。该修复默认生效；若需回退，可切回上一版本插件并重启服务。
- Prefill 显式启用 `kv_load_failure_policy=recompute` 后，Mooncake Store
  异步读取失败且资源状态安全时可在原请求内重算，跳过本次失败的外部 KV。
  支持独立 Store 和直接 GPU buffer 的 NIXL Push。缺少安全证明的受保护请求
  返回错误，已提交部分 chunk 时先排空在途 WRITE。默认 `fail` 保持原行为。
- 修复 DeepSeek-V4.1 在 `DP8_SHARE_PREFILL_SCRATCH=1` 时，模型初始化读取未保存的 `vllm_config` 而失败的问题。
- 修复 DP8 Offload Engram lookup 包装函数不接受 `uva_prefetch`，导致预取路径启动失败的问题。
- DP8 快速 SwiGLU 钩子在 `torch.compile` 的 fullgraph 路径上不再读取张量地址，改为回退到原量化路径。Eager 路径的对齐检查保持不变。
- 修复 P/D 分离 Decode 路径将 Prefill 传输的 KV token 计入 `cached_tokens` 及 `vllm:prompt_tokens_cached` 的问题（`patch_pd_transfer_cached_tokens.py`）：仅在请求携带 `kv_transfer_params.do_remote_prefill=True` 时懒安装实例级统计钩子（对纯非 PD Decode 无额外整批遍历开销），使 API usage 与 `vllm:prompt_tokens_cached` 仅上报本地前缀命中，同时保留 `vllm:request_prefill_kv_computed_tokens`、普通与 Prefill 生产端（`do_remote_decode=True`）的 CPU/Mooncake offload 命中、上游 `remote_prefill_cached_tokens` 覆盖以及 `num_external_cached_tokens`/`num_computed_tokens` 统计。
- 流式量化转换（FP8→W4A8 NN、load-time FP4、MXFP4）只在实际会走多线程
  迭代器时拒绝 `enable_multithread_load`。`auto` / `safetensors` / `pt` /
  `hf` / `mistral` 打开该开关仍会在 `create_weights` 失败；迁移是去掉该键
  或设为 `false` 后重启。`--load-format npcache` 即使打开开关也保持顺序
  numpy 缓存加载。
- 兼容 CoreX Triton 3.2 缺少的 `triton.knobs`、`tl.mul`、Gluon 和
  `core._aggregate` 等接口，并镜像修复 penalties/rejection kernel 不支持的
  Triton 语法。
- DeepSeek-V4 Flash FP8 sparse MLA 使用 ixformer a64 gather，修复单层 KV
  cache 跨距超过 4 GiB 时的 32 位 per-lane 地址截断。
- `VLLM_ILU_DISABLE_DEEPEP=1` 时低延迟 all2all 不再要求安装 `deep_ep`：
  基类断言放行，RDMA size hint 跳过，`deep_ep` 仅在构造真实 Buffer 时
  导入。high-throughput 路径仍依赖该包。

## [0.26.0] - 2026-08-27

首个正式标记的版本，适配 vLLM 0.26.0 / CoreX 5.0.0。

### Added

- `IluPlatform`：CUDA 兼容的 CoreX 平台适配层，经 `vllm.platform_plugins`
  入口点注册。
- `IluCommunicator`：基于 `ixformer.distributed` 集合通信的通信后端。
- `vllm_iluvatar._C`：原生扩展，提供 vLLM 兼容的 `_C` 算子（`rms_norm`、
  `weak_ref_tensor`、`get_cuda_view_from_cpu_tensor`）。
- `vllm_iluvatar.kernels`：面向 vLLM V1 的天数 IR 算子 provider。
- 模型与量化适配，以及 worker 启动期所需的运行时补丁，经
  `vllm.general_plugins` 入口点注册。
- `IluNixlConnector` / `IluNixlPullConnector` / `IluNixlPushConnector`：
  用于 PD 分离部署的 KV 传输连接器。

以上全部通过 vLLM 的 out-of-tree plugin 机制加载，不修改 vLLM 主仓源码。
