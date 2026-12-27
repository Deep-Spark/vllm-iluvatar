# Mooncake 的请求级 Decode 写回控制

当服务在 D 侧启用逻辑布局的 `IluMooncakeStoreConnector` 写入端时，
调用方可以为单次请求关闭生成区 KV 写回。适用于调用方已知后续会重写
这段历史，或不会继续此会话的情况。判断依据是下一轮能否保留相同的
token 前缀。Thinking、工具调用和流式输出本身均不足以判断。

在 Chat Completions 或 Completions 的 JSON 请求体中加入以下字段。

```json
{
  "vllm_xargs": {
    "ilu_mooncake_decode_writeback": "skip"
  }
}
```

路由层需将该字段传到 D。调度器从 `SamplingParams.extra_args` 读取它。
无需设置或修改用于 Push 的 `kv_transfer_params`。可在调试日志中核对
`Mooncake decode skip` 和 `reason=request`。该请求仍正常执行本轮
Push 和生成，P 端的缓存查询和保存保持原有配置。

- 仅精确字符串 `"skip"` 有效。删除该字段即可恢复原策略，无需重启。
  此字段不能开启未配置的 D 写回，也不能取消或释放已经提交的异步写回任务所占用的页。
- 对于固定输入，若输入末块已有 token 数加上最大输出预算仍不足一个完整块，
  调度器也会跳过跟踪，并记录 `reason=short_budget`。刚好到边界时仍以实际
  已确认、已物化的 KV 为准。此优化不会改变可写回的完整块。
- 支持追加输入的 `Request.resumable` 请求保留原跟踪逻辑（不受请求级 `"skip"` 跳过），
  因为后续输入和生成预算可以变化。普通 `stream=true` 只控制输出方式。
- 若某一轮需要复用已生成部分，应保持默认配置。错误地跳过可能使后续轮次
  需要重新计算更多 token。逐轮核对实际命中和时延后再评价性能。

## 配套启动配置与服务级回退

请求级控制以 P、D 两侧均使用配对的 `logical_store_id` 挂载逻辑
`IluMooncakeStoreConnector` 为前提。配套四类多轮验证客户端位于
`llm-modelzoo` 仓库的 `pd-tests/decode-writeback-perf-test/`（关联 `AILFP-62`）。

### 配对 P / D `--kv-transfer-config` 示例（异构 2P1D）

插件已自动注册 `IluNixlPushConnector` 与 `IluMooncakeStoreConnector`（无需额外指定
`kv_connector_module_path`）；Mooncake Store 连接参数通过 `MOONCAKE_*` 环境变量或
`mooncake_config`（`master_server_address` / `metadata_server` 等）提供。

P 侧（`MultiConnector`：`IluNixlPushConnector` + 逻辑 Store 读写端）：

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "IluNixlPushConnector",
        "kv_role": "kv_producer"
      },
      {
        "kv_connector": "IluMooncakeStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "logical_store_id": "dsv41-v1",
          "ilu_enable_heterogeneous_store": true,
          "enable_lookup": true,
          "enable_store": true,
          "contribute_memory": true
        }
      }
    ]
  }
}
```

D 侧（`MultiConnector`：`IluNixlPushConnector` + 逻辑 Store 写回端）：

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "IluNixlPushConnector",
        "kv_role": "kv_consumer"
      },
      {
        "kv_connector": "IluMooncakeStoreConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "logical_store_id": "dsv41-v1",
          "ilu_enable_heterogeneous_store": true,
          "enable_lookup": false,
          "consumer_is_to_put": false,
          "save_decode_cache": true,
          "contribute_memory": false
        }
      }
    ]
  }
}
```

DeepSeek-V4.1 的 `ivcore11` 专属路径启用时，D 端可在 `IluNixlPushConnector` 的子配置中保留 `mm_encoder_on_prefill_only` 为 `true`，让视觉塔在 CPU 上构造。若顶层 `kv_connector_extra_config` 显式设置了该键，则以顶层为准。需临时关闭时，可在顶层设为 `false` 后重启 D。

### 缓存重置（reset / pause / sleep）与 P/D 清理顺序

- D 侧 Decode Writer 不创建 `LookupKeyClient`，不负责直接清理共享 Mooncake Store：
  - 当仍有在途写回占用块（`_pinned_saves` 或待下发写回非空）或调度器已关闭时，`reset_cache()` 返回 `False` 拒绝重置，防止在途写回被提前破坏。
  - 当全部写回均已 ACK 释放且调度器未关闭时，`reset_cache()` 返回 `None`（与 `IluNixlPushConnector` 的无操作约定一致），确保 `MultiConnector` 的 `reset_prefix_cache(reset_connector=True)`、`pause_generation(clear_cache=True)` 与 `sleep(1/2)` 不被空闲 Decode Writer 阻断。
- 若需彻底清空共享 Mooncake Store，应按 **先 D 后 P** 顺序执行：先暂停或排空 D 侧并确认无在途写回（避免新写回再次填充 Store），再由持有 `LookupKeyClient` 的 P 侧执行 `reset_prefix_cache(reset_connector=True)` 触发 `remove_all` 清空共享 Store。

### 服务级回退步骤

- **必须从 D 侧配置中移除 `IluMooncakeStoreConnector`（仅保留 `IluNixlPushConnector`）并重启 D 服务**。
- 在 D 侧保留带 `logical_store_id` 的 `IluMooncakeStoreConnector` 时，**仅把 `save_decode_cache` 改为 `false` 会被启动校验主动拒绝**（`ValueError`），以防配置出既不读也不写且不贡献容量的无效逻辑 Store writer。
- 移除 D 侧 Store writer 后，D 回到纯 `IluNixlPushConnector` 路径；P 侧可继续独立保留或关闭其 Store 读取。
