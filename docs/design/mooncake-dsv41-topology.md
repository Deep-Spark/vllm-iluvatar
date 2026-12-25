# DeepSeek V4.1 回传布局离线检查

在已安装本仓库和匹配版本 vLLM 的 Python 环境中，从仓库根目录运行。
脚本只读模型配置，只在 CPU 构造合成页。它不会加载权重、启动服务或改变插件准入规则。

```bash
# 默认模式（未开 --heterogeneous，仅放行 TP1 且 D PP1 的逻辑 Store）
python scripts/check_dsv41_writeback.py --config /path/to/config.json \
  --p-dp 1 --p-tp 1 --p-layers 2,3,3,3,3,2,3,21 \
  --d-dp 16 --d-tp 1 --d-layers 40

# 异构 Store 模式（显式启用 --heterogeneous，对应 ilu_enable_heterogeneous_store=true）
python scripts/check_dsv41_writeback.py --config /path/to/config.json \
  --heterogeneous \
  --p-dp 4 --p-tp 2 --p-layers 40 \
  --d-dp 4 --d-tp 4 --d-layers 40
```

每侧只声明一套规格。层数列表直接给出各 PP 阶段的层数，合计必须为 40。
两个独立 P 服务各自 DP1 时，`--p-dp` 仍填 1。DP 选择独立副本，
不会增加单个会话的 KV 分片数。脚本只模拟该会话在一对副本之间的布局。

## 准入条件拆解（Push 注册重试 vs 逻辑 Store）

Push 侧与逻辑 Store 侧的准入条件独立判定，共用模型侧提供的逻辑 KV 能力
（`vllm_iluvatar.models.deepseek_v41.logical_kv`）：

1. **Push 注册重试（`_can_sequence_registration`，无需挂载 Store）**：
   - `push_registration_max_retries` 为 `0`（默认）时不进入 epoch 序列化与重试分支，
     行为与原实现一致。
   - `push_registration_max_retries > 0` 时，要求两端 TP 满足整除兼容关系
     `tp_sizes_compatible(decode_tp_size, remote_tp_size)`（同时支持 `D TP <= P TP`
     与整数倍 `D TP > P TP`，例如 `P TP1 -> D TP2`、`P TP2 -> D TP4`；非整除如
     `P TP3 -> D TP2` 会被拒绝）。
   - `D PP == 1` 时满足上述 TP 与非零重试即放行；`D PP > 1` 时还要求模型声明支持
     SWA 有界重放的共享源层布局、D 的切分通过共享组边界校验且 `decode_pp_split` /
     `remote_pp_split` 与模型总层数或截断源层匹配。实际重试仍取决于对端协议能力。
2. **逻辑 Mooncake Store（`ConnectorRolePolicy`，需配置 `logical_store_id`）**：
   - 公共层要求模型显式提供逻辑 KV 能力，双方 `PCP1 / DCP1`、未开启
     `enable_kv_cache_events` / `store_tp_size` / `enable_store_tp_lcm` /
     `honor_skip_layers`。
   - **默认关闭异构（`ilu_enable_heterogeneous_store=false`）**：要求双方 `TP == 1`
     且 D 为 `PP == 1`；否则拒绝启动（例如 `D TP2` 在未开启该标志时会被拒绝）。
   - **显式开启异构（`ilu_enable_heterogeneous_store=true`，脚本参数 `--heterogeneous`）**：
     放行 `TP >= 1`（含 `D TP > P TP`）与通过共享组边界校验的 `D PP >= 1`。
   - D 侧挂载带 `logical_store_id` 的 Store 时，必须满足 `save_decode_cache=true`、
     `enable_lookup=false`、`consumer_is_to_put=false`、`contribute_memory=false`。

## 判读结果

- `push_rejections` 检查两端 TP 整除关系和 D 的 PP 切分。
  使用模型侧声明的共享组规则，D 不得从跨阶段的共享组中间开始。
  `push_producer_counts` 按 D 的 PP 阶段给出需发送 KV 的 P 阶段数。
  此处未运行 NIXL 握手、连接恢复和设备传输。
- `retry_topology_eligible` 表示满足 Push 注册重试的拓扑前提（两端 TP 整除兼容且
  `push_rejections` 为空），涵盖 `D TP > P TP` 整数倍与合法 `D PP > 1`。实际触发仍需
  `push_registration_max_retries > 0`、一致的切分声明以及对端协议支持。
- `store_rejections` 直接调用 `ConnectorRolePolicy`，按是否传入 `--heterogeneous`
  分别记录 P、D 的拒绝原因。未传 `--heterogeneous` 时仅放行 `TP1` 且 D 为 `PP1`；
  传入 `--heterogeneous` 时对应 `ilu_enable_heterogeneous_store=true`。
- `round_trip` 在 Push 切分检查通过后单独验证复制式 MLA 的合成数据路径。
  使用真实的 PP 转发判定、逻辑 Manifest、对象键与 Store 地址计算。
  D 写一组完整页，P 在不同块号和步长下恢复所有本地页及转发副本。
  比较每个字节，包括前后填充。存在副本差异时拒绝让两个写入者共享同一个键。
  这不能证明不同 TP 的实机计算天然逐位一致，也没有为生产实现选定写入者。
- 返回 0 表示以上有限条件和合成回读通过。返回 2 表示拓扑被拒绝。
  模型形状不匹配或回读失败同样返回非零。部署时仍需验证显存、推理精度、
  运行时布局、异步完成确认和实际读取来源。

## 适用范围

只覆盖 DeepSeek V4.1 1017 的 40 层配置，KV 源层为 2、8、14、20，
启用 SWA 有界重放，P 截止到源层 20。假定主 KV 为 `i4g32`，
Indexer 为分离 INT8 与 FP32 scale，哈希单元 256 个 token。
这些是运行时假设，不能仅从模型权重的量化标签推断。
模板以外的物理格式、分头密集 KV、上下文并行和同侧异构均不在本次检查范围。

| 对象 | 每页状态行 | 载荷字节 | scale 字节 | 每页上下文 token |
| --- | ---: | ---: | ---: | ---: |
| 主 KV | 256 | 65,536 | 8,192 | 256 × 压缩比 |
| Indexer | 512 | 65,536 | 2,048 | 512 × 压缩比 |

上述样例每 1,024 个 token 包含 10 个主 KV 页和 5 个 Indexer 页，
唯一对象共 1,075,200 字节。PP8 的 P 读回 27 页，其中有重复读取的转发副本。
只按源层和 token 区间统计复用，不能把这些重复读取相加。

```bash
python -m pytest -q tests/distributed/kv_transfer/kv_connector/v1/test_mooncake_dsv41_topology.py
```
