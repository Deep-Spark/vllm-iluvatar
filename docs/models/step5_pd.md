# Step5 PD 部署

Step5 PD 通过模型配置、KV-transfer role、MTP 和 prefix caching 选择实例级策略。
生产端使用完整 forward 完成后的 rank fence，消费端在收到 KV 并完成 draft replay 后发布前缀。
插件不修改上游 vLLM 源码或依赖 pin。

## 部署约束

| 配置 | 支持范围 |
| --- | --- |
| Connector | 直接使用 `OptNixlConnector` |
| 生产端 | `kv_producer`，不启用 speculative decoding |
| 消费端 | `kv_consumer`、PP1、Model Runner V2、原生 MTP3 |
| Cache | `fp8`、16-token 内核块、开启 prefix caching |
| 调度 | 关闭 async scheduling，context parallelism 为 1 |
| 模型状态 | 512-token SWA、三个 MTP modules |

这些是当前模型布局和 replay 算法的支持边界，不按 benchmark case 或数据集选择运行路径。
不满足约束时初始化报错；其他 Step5 部署保留原生策略。
不同 MTP 深度或状态布局需要另行实现并做数值验收。

生产端示例（权重、量化配置、地址及 PP 分层由实际部署提供）：

```bash
vllm serve "$MODEL" \
  --tensor-parallel-size 1 --pipeline-parallel-size 8 \
  --block-size 16 --kv-cache-dtype fp8 --enable-prefix-caching \
  --no-async-scheduling --enforce-eager \
  --kv-transfer-config '{"kv_connector":"OptNixlConnector","kv_role":"kv_producer"}'
```

消费端示例：

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "$MODEL" \
  --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel \
  --block-size 16 --kv-cache-dtype fp8 --enable-prefix-caching \
  --no-async-scheduling \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"OptNixlConnector","kv_role":"kv_consumer"}'
```

完整拓扑、graph buckets、容量、负载、预热和 reset 顺序以 benchmark 的冻结 case 为准；
上述示例只说明插件入口，不代替完整启动清单。

## 缓存几何与生命周期

公共物理页为 24KiB；ring 容量为 24 token，summary 管理块为 768 token。
完整历史 attention 的 FP8 K/V 每 head、每 token 共 384 bytes，
管理页容量由本 rank 的 KV heads 计算。TP1 的四-head 页为 16 token，
TP4 的单-head 页为 64 token，均占满物理页；内核仍使用 16-token 块。
双方协商 attention subblocks 后，传输描述符按共同内核块索引，管理页引用计数与 lease 不变。

消费端先进入 `RECEIVING`，接收完成后进入 `REPLAYING`。
scheduler 消费 GPU output 且没有未完成 token 后才发布 prefix。
取消、失败接收和抢占不能发布未认证状态；失败接收通过原生本地 prefill 重建。

replay 额外保留 3,120 个 SWA token，生产端 lookup 回退 3,152 个 token；
生产端还保留一个 scheduler alignment，保证可发布 checkpoint 的 SWA 窗口完整。
最近的有效 aligned prefix 可本地补齐短尾；冷请求和旧前缀从安全边界 replay。
这些边界由统一 policy 计算，不按 prompt fixture 或请求序号切换。

相同前缀的 receive/replay 尚未认证时，后续请求延迟分配，认证后重试原生 lookup。
不同前缀及已运行的 Decode 不受该前缀屏障限制。
生产端 forward 完成后，inactive allocator segments 超过 1GiB 时释放闲置缓存，
为 PyTorch allocator 之外的 ixmm scratch 留出空间；存活 tensor 和 graph capture 不参与释放。

## 协议兼容与升级

OptNixl wire protocol 为 v19。v18 增加接收续租，v19 增加目标块取消回执。
超时或取消后，目标块保持占用，直到所有写入方完成或确认在途写入排空；
无法证明安全时引擎报错退出。

保持 `enforce_handshake_compat=True`。升级前停止新请求并排空旧实例，
成套升级 P/D 后验证并切流；回滚同样按整套执行。
不混用 wire protocol；attention subblocks 必须由双方声明支持。

## 实现与验证

策略位于 `vllm_iluvatar/models/step5/ilu_pd/`，
通用接线位于 `ilu_patch/general_patches/patch_kv_cache_policy.py`。
接线在其他 constructor/planner wrapper 前注册，检查被替换表达式，
保留上游 BlockPool、lookup accounting 和默认模型策略。

在配套 Iluvatar 开发环境运行相关回归：

```bash
python -m pytest -q \
  tests/v1/core/test_kv_cache_policy_patch.py \
  tests/models/step5/test_pd_cache.py \
  tests/models/step5/test_pd_policy.py \
  tests/models/step5/test_pd_memory.py \
  tests/distributed/test_opt_nixl_tp_layout.py \
  tests/distributed/test_opt_nixl_pd_lifecycle.py
```

YD 本轮覆盖三个模型各自的 PD 精度、PD Agentic、prefill only 和 decode only。
实际权重、版本、分数、停止方式与原始证据以
43 机器功能验证记录
为准。DSV4.1 精度异常暂缓处理；没有进行 DeepSWE 或最佳性能对齐。
CPU 机制回归与短时功能验证不能替代完整模型数值或性能验收。
