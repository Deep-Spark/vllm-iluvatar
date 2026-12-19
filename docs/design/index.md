# 设计文档

[开发入口](../../AGENTS.md)按改动选择验证范围。本页按要查的技术问题定位章节。

| 设计 | 章节导航 |
| --- | --- |
| [0. 插件设计](0-iluvatar-plugin-design.md) | §2 接入、通信、环境变量与 KV，§3 启动，§4 Patch，§5–8 注册，§9 原生扩展，§10 IR，§11 命名，§12–13 提交与测试，§14 DSpark |
| [1. FP8 Linear](1-fp8-linear-compute-and-weight-layout.md) | §1 加载，§2–3 计算和布局，§4 文件与用例 |
| [2. MoE](2-moe-compute-and-weight-layout.md) | §3–5 加载、后端与通信，§7 测试，§8 支持矩阵 |
| [3. BF16 MoE](3-bf16-moe-design.md) | §3–4 权重和执行，§5 图与同步，§6–7 路由与准入，§8 验证 |
| [4. 运行时契约](4-runtime-contracts-and-validation.md) | 按 R1–R12 选读。新增依赖和接口联调可直接查“跨仓接口与版本” |
| [5. 模型专属 perf](5-model-perf-isolation-and-measurement.md) | §1–2 隔离与目标命中，§3 同条件性能对照 |

安装、接入和提审见[开发与适配](../guides/index.md)。
