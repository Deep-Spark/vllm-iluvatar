# vLLM-Iluvatar v0.31.0 版本说明

vLLM 0.31.0 是 `vllm-iluvatar` 在 out-of-tree plugin 架构上的后续发布版本，当前提供 x86_64 版本。

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 版本号 | vLLM v0.31.0 |
| 适用 CPU 架构 | x86_64 |
| 版本配套 | `vllm-iluvatar` 与 vLLM 版本一一对应，本版锁定 `vllm>=0.31.0,<0.32.0` |
| 运行环境 | CoreX 5.0.1、Ubuntu 24.04、Python 3.12（配套 CoreX 5.0.1 x86_64 驱动） |

## 主要变化（相对 v0.27.1）

- **执行引擎与 KV cache**：默认执行器切换为 Model Runner V2，插件同步适配新版 KV cache 打包布局及投机解码接口。
- **注意力与并行**：同步上游稀疏 MLA / SWA 与 Prefill 上下文并行（PCP）等后端及接口变更，兼容 Mamba / 混合模型更新。
- **量化与运行时**：跟进上游量化体系与接口调整。

## 新增模型

- 本版新增支持 `Hy4-preview`、`DeepSeek-V4.1-Flash` / `DeepSeek-V4.1-Flash-1017`、`GLM-5.3` / `GLM-5.3-Flash`。
- 完整支持列表与运行态量化见[支持模型](../../models/supported_models.md)。

## 问题修复

- 补齐 wheel 中缺失的工具解析扩展，修复 MiniMax-M3 W4A8 运行时的模块导入失败。
- 修复 pytest 导入模块时被 import hook 误判为循环导入的问题。
- 修复 NIXL 路径解析大于 101 的层号时返回空列表的问题。

## 使用注意事项

- `vllm` 与 `vllm-iluvatar` 需严格配套，请按先 `vllm` 后插件的顺序安装；镜像与驱动请从开发者社区获取，见[安装](../../getting_started/installation.md)。
- 快速重启 / 权重缓存（fast-restart）暂未适配，仅影响重启速度，不影响推理结果。
