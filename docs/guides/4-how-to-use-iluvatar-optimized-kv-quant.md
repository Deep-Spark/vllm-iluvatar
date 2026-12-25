<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright (c) 2026 Iluvatar CoreX. All Rights Reserved.
-->
# Iluvatar KV Cache 量化使用指南

## Attention Quant

本节介绍 Iluvatar 在 Attention 中提供的额外 INT8 KV Cache 量化能力，目前支持 FlashAttention 和 FlashMLA 后端。后端通过 platform 自动选择调用，对模型使用无感。由于官方上游目前不支持该类量化，因此需要在运行前对少量上游代码进行 Patch，但该过程对模型开发和使用透明。

| 项目 | 说明 |
| --- | --- |
| **适用对象** | 所有 Iluvatar 或官方支持的、包含**标准 Attention** 或 **MLA（Multi-head Latent Attention）** 的模型 |
| **改动范围** | `vllm-iluvatar` 插件仓库；对少量官方代码进行 Patch，用于创建和管理 KV Cache scale |

---

## 目录

1. [背景：为什么需要 Attention 量化](#1-背景为什么需要-attention-量化)
2. [Full Attention 量化支持](#2-full-attention-的量化支持)
3. [MLA 量化支持](#3-mla-量化支持)
4. [如何量化 Full Attention](#4-如何量化-full-attention)
5. [示例与参考](#5-示例与参考)
6. [附录](#6-附录)
7. [BI150 原生 INT8 KV Cache（--kv-cache-dtype int8）](#7-bi150-原生-int8-kv-cache--kv-cache-dtype-int8)

---

## 1. 背景：为什么需要 Attention 量化

### vLLM 开源社区的量化优化方式

大模型推理中的 Attention 不仅包含 Q/K/V 相关计算，还需要为每个请求持续保存 KV Cache。随着 batch size 和上下文长度增加，KV Cache 会快速增长，并逐渐成为显存容量、访存带宽和服务并发能力的主要瓶颈。因此，Attention 量化的收益同时体现在计算和存储两方面。

vLLM 社区对 KV 量化的实现方式主要通过 FP8 KV Cache，支持 E4M3/E5M2、Per-tensor 或部分后端下的 Per-head scale；scale 可使用默认值、在 warmup 阶段动态计算，或通过 `llm-compressor` 使用校准数据集离线生成。FP8 KV Cache 主要用于降低显存占用和访存带宽，部分后端还会将 Q 一并量化并直接执行 FP8 Attention。

FP8 的实际可用范围和加速效果取决于硬件及 Attention 后端，Iluvatar 在支持社区 Half、BFloat16 以及 FP8 KV Cache 的基础上，补充了面向天数硬件的 INT8 Attention 路径：标准 Attention 支持动态 INT8 Q/K 与可选的静态 INT8 V，MLA 支持动态 INT8 Q 和 Latent KV，从而进一步发挥天数硬件的 INT8 算力与带宽优势。

### Iluvatar KV INT8 量化支持

- 在 prefill 阶段，将 Q/K 等计算转换为 INT8，可以利用更高的 INT8 算力和更低的数据搬运开销，降低首 Token 时延（FTL）。
- 在 decode 阶段，每一步都需要读取历史 KV Cache。使用 INT8 KV Cache 可将其主体数据的显存占用降至 FP16/BF16 的约一半，同时减少显存带宽压力，从而支持更长上下文和更高并发，并提升吞吐。
- KV Cache 占用降低后，同一设备可分配更多 cache block，减少因显存不足造成的请求排队或抢占；该收益通常会随上下文长度和并发数增加而更加明显。

---

## 2. Full Attention 的量化支持

本文所称的标准 Full Attention，是指 vLLM 中常见的 MHA（Multi-Head Attention）和 GQA（Grouped-Query Attention）自注意力：每个 Token 可以关注其可见范围内的全部历史 Token，并分别维护 K Cache 和 V Cache。它区别于 MLA、Sliding Window Attention 和 Cross Attention 等结构。

- 使用量化时，Q/K 采用动态 Per-head 对称 INT8 量化，每个 Head 的 scale 在推理过程中实时计算；V 则可以保持原始精度，也可以采用静态 INT8 量化。
- 采用静态 INT8 V 时，需要额外提供预先生成的 scale，并在推理过程中使用该 scale 完成 V 的量化与反量化。由于当前实现使用固定 scale，推理期间不会对其进行动态更新，而固定 scale 与不同输入下实时计算的最优 scale 可能存在偏差，因此需要通过具有代表性的校准数据集进行离线后训练量化（PTQ）。该过程与 vLLM 社区使用 `llm-compressor` 为 FP8 KV Cache 离线生成 scale 类似：在覆盖充分且贴近实际业务的数据上统计合适的量化范围，以兼顾推理精度，并避免运行时动态计算 V scale 的额外开销和实现复杂度。

### 2.1 量化级别

使用环境变量 `VLLM_ILU_FLASH_ATTN_QUANT_TYPE` 控制量化级别：

| 级别 | 含义 | Q/K | V | 是否需要 Scale 文件 | KV Cache 布局 | 相对 KV Cache 占用 |
|------|------|-----|---|----------------|---------------|-------------------|
| **None**<sup>A</sup> | 无量化（默认） | 原始精度 | 原始精度 | 否 | `[B, 2, H, D]`<sup>B</sup> | 100%<sup>C</sup> |
| **KVINT8** | INT8 Q/K + **INT8 V** | 动态量化 | **静态量化** | **是** | `[B, 2, H, D]` + `[B, H]` + `[H, D]`<sup>D</sup> | 约 50%<sup>E</sup> |
| **KINT8** | INT8 Q/K + 原始精度 V | 动态量化 | 原始精度 | 否 | `[B, H, D]` + `[B, H]` + `[B, H, D]`<sup>F</sup> | 约 75%<sup>G</sup> |

---

**KVINT8** 的显存优化最高，但需要使用校准数据集生成 V 的静态 scale。
**KINT8** 的显存优化低于 `KVINT8`，适用于无法进行数据集校准或对 V 的量化精度存在顾虑的场景。

<small>
<sup>A</sup> None 表示无需设置该环境变量。
<sup>B</sup> 为便于描述，表中布局按数据存入 KV Cache 前的序列形式表示。
<sup>C</sup> 100% 表示原始 KV Cache 的占用基线。
<sup>D</sup> B 为 batch 维度，H 为 num_kv_heads，D 为 head_dim。三部分依次为 INT8 K/V Cache、K 的 float32 scale 和 V 的 float32 scale。
<sup>E</sup> 相对占用约为 (2 × B × H × D × sizeof(int8) + B × H × sizeof(float32)) / (2 × B × H × D × sizeof(原始类型))。V scale 的占用很小，计算中忽略；当原始类型为 fp16，约为 50%。
<sup>F</sup> 三部分依次为 INT8 K Cache、K 的 float32 scale 和原始精度 V Cache。
<sup>G</sup> 忽略 K scale 的较小额外开销时，当原始类型为 fp16 时，INT8 K 与原始精度 V 分别约占基线的 25% 和 50%，合计约为 75%。
</small>

### 2.2 使用限制

Full Attention 的 INT8 KV Cache 量化在使用时有以下约束，将在后续逐步去除：

| 约束 | 说明 |
|------|------|
| 仅支持 Full Attention | Cross Attention 及其它类型 Attention 变体暂不支持 |
| 不支持 Sliding window | 要求 `sliding_window == (-1, -1)` |
| 不支持 ALiBi | 要求 `alibi_slopes is None` |
| 不支持 attention sinks | 要求 `sinks is None` |
| 不支持 PCP/DCP > 1 | 要求 `PCP / DCP == 1` |

---

## 3. MLA 量化支持

对于 MLA（Multi-head Latent Attention，例如 DeepSeek 系列），由于其独特设计，不使用与 Full Attention 完全相同的量化方式。目前，MLA 量化只支持 Per-Channel<sup>A</sup> 量化。

### 3.1 量化级别

使用环境变量 `VLLM_ILU_MLA_ATTN_QUANT_TYPE` 控制量化级别：

| 级别 | 含义 | Q | Latent KV | 是否需要校准文件 | KV Cache 布局 | 相对 KV Cache 占用 |
|------|------|-----|---|----------------|---------------|-------------------|
| **None**<sup>B</sup> | 无量化（默认） | 原始精度 | 原始精度 | 否 | `[B, D]` | 100%<sup>C</sup> |
| **INT8** | INT8 Q + **INT8 Latent KV** | 动态量化 | 动态量化 | 否 | `[B, D]` + `[B, 2]`<sup>D</sup> | 约 50%<sup>E</sup> |

---

<small>
<sup>A</sup> Per-Channel 分别针对 non-RoPE 和 RoPE 部分进行量化。
<sup>B</sup> None 表示无需设置该环境变量。
<sup>C</sup> 100% 表示原始 KV Cache 的占用基线。
<sup>D</sup> B 为 batch 维度，D 为 latent head_dim。两部分依次为 INT8 Latent Cache、Cache 的 float32 scale。
<sup>E</sup> 相对占用约为 (B × D × sizeof(int8) + B × 2 × sizeof(float32)) / (B × D × sizeof(原始类型))。当原始类型为 fp16 时，约为 50%。
</small>

---

## 4. 如何量化 Full Attention

vLLM 社区通常使用 `llm-compressor` 基于校准数据集统计 scale。Iluvatar 则通过环境变量开启 scale 采集逻辑：启动 vLLM 服务后，使用校准数据集发送推理请求，即可完成 V scale 的统计与导出。

### 4.1 原理简介

Iluvatar 的 Attention Backend 中集成了 `StaticQuantManager` 模块。将环境变量 `VLLM_ILU_FLASH_ATTN_V_SCALE_PATH` 设置为有效的输出文件路径后，模型会在推理过程中持续采集并更新 V scale，达到指定步数时将结果写入该文件。

### 4.2 启动 vLLM 服务

```bash
export VLLM_ILU_FLASH_ATTN_V_SCALE_PATH="/path/to/v_cache_scales.pt"
# Set other vLLM-supported options as needed.

vllm serve /Path/to/model \
  -tp 2 \
  --enforce-eager \
  ...
```

`VLLM_ILU_FLASH_ATTN_V_SCALE_PATH` 的父目录必须已存在，且目标文件不能预先存在。
**PP** 需设置为 1；受当前实现限制，暂不支持在 PP > 1 时采集 scale。
必须设置 **`--enforce-eager`**。CUDA Graph 会跳过模型推理中的部分 Python 执行路径，而 `StaticQuantManager` 依赖该路径完成 scale 采集。

### 4.3 发送校准请求

可以使用任意 vLLM 支持的请求格式发送校准数据，推荐使用 OpenAI 兼容接口。简单示例如下，完整示例请参考 5.2 节：

```bash
curl 127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"/Path/to/model",
    "messages":[{"role": "user", "content": "This is an example input"}],
    "max_tokens":1024}'
```

### 4.4 检查校准结果

可通过以下任一方式确认校准过程正常进行：

1. 观察服务端打印日志：

   ```text
   StaticQuantManager save to /path/to/v_cache_scales.pt with 200 step
   ```

2. 检查 `VLLM_ILU_FLASH_ATTN_V_SCALE_PATH` 指定的文件是否已经生成：`ls -l "${VLLM_ILU_FLASH_ATTN_V_SCALE_PATH}"`。

当前实现会在模型前向推理达到一定次数后写入文件，默认每 100 步保存一次。请确保校准数据和请求数量充足；确认结果文件已生成后，即可停止 vLLM 服务。

### 4.5 注意事项

- 该量化仅适用于包含 Full Attention 的模型；DeepSeek 系列模型使用 MLA，设置该参数无效。
- 暂不支持仅对指定层进行量化，后续版本可能调整该行为。
- 使用 draft 模型时，如果 draft 模型包含 Full Attention，默认也会一并进行 scale 采集；后续版本可能调整该行为。

---

## 5. 示例与参考

### 5.1 Full Attention 使用 KINT8

- **本小节使用 Qwen3-8B**

#### 5.1.1 启动 vLLM 服务

```bash
export VLLM_ILU_FLASH_ATTN_QUANT_TYPE="KINT8"
vllm serve Qwen/Qwen3-8B \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0}
```

#### 5.1.2 简单测试请求

```bash
curl 127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"Qwen/Qwen3-8B",
    "messages":[{"role": "user", "content": "who are you?"}],
    "temperature":0.0,
    "max_tokens":256}'
```

#### 5.1.3 精度测试

```bash
# 使用 mmlu 进行简单精度测试，其它测试请自行验证
evalscope eval \
  --model Qwen/Qwen3-8B \
  --api-url http://127.0.0.1:8000/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets mmlu  \
  --stream \
  --timeout 6000 \
  --generation-config '{"do_sample":true,"temperature":0.7,"max_tokens":20480}' \
  --eval-batch-size 32
```

### 5.2 量化并使用 KVINT8

- **本小节使用 Qwen3.6-35B-A3B**，该模型结合 Full Attention、Mamba 和 MTP。

#### 5.2.1 启动 vLLM 服务

```bash
export VLLM_ILU_FLASH_ATTN_V_SCALE_PATH="/path/to/model/v_scales.pt"

vllm serve Qwen/Qwen3.6-35B-A3B \
    -tp 4 \
    --max-num-seqs 64 \
    --enforce-eager \
    --skip-mm-profiling \
    --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":1}' \
    --reasoning-parser qwen3
```

#### 5.2.2 发送请求

- 在 mmlu 的 abstract_algebra 子集上进行校准，其它数据集和类型请自行设计。

```bash
evalscope eval \
  --model Qwen/Qwen3.6-35B-A3B \
  --api-url http://127.0.0.1:8000/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets mmlu  \
  --dataset-args '{"mmlu":{"subset_list":["abstract_algebra"]}}' \
  --stream \
  --timeout 6000 \
  --generation-config '{"do_sample":true,"temperature":0.7,"max_tokens":20480, "extra_body":{"chat_template_kwargs":{"thinking": true}}}' \
  --eval-batch-size 32

# 预期结果示例：
# ┌─────────────────┬───────────┬──────────┬──────────────────┬───────┬─────────┬─────────┐
# │ Model           │ Dataset   │ Metric   │ Subset           │   Num │   Score │ Cat.0   │
# ├─────────────────┼───────────┼──────────┼──────────────────┼───────┼─────────┼─────────┤
# │ Qwen3.6-35B-A3B │ mmlu      │ mean_acc │ abstract_algebra │   100 │    0.97 │ STEM    │
# └─────────────────┴───────────┴──────────┴──────────────────┴───────┴─────────┴─────────┘
```

#### 5.2.3 重启 vLLM 服务

```bash
export VLLM_ILU_FLASH_ATTN_V_SCALE_PATH="/path/to/model/v_scales.pt"
export VLLM_ILU_FLASH_ATTN_QUANT_TYPE="KVINT8"

vllm serve Qwen/Qwen3.6-35B-A3B \
    -tp 4 \
    --max-num-seqs 64 \
    --skip-mm-profiling \
    --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":1}' \
    --reasoning-parser qwen3 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","mode":0}
```

#### 5.2.4 精度测试

```bash
evalscope eval \
  --model Qwen/Qwen3.6-35B-A3B \
  --api-url http://127.0.0.1:8000/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets mmlu  \
  --dataset-args '{"mmlu":{"subset_list":["abstract_algebra"]}}' \
  --stream \
  --timeout 6000 \
  --generation-config '{"do_sample":true,"temperature":0.7,"max_tokens":20480, "extra_body":{"chat_template_kwargs":{"thinking": true}}}' \
  --eval-batch-size 32
# Score 应仍为 0.97
```

### 5.3 MLA 使用 INT8

- **本小节使用 GLM-5.2**

#### 5.3.1 启动 vLLM 服务

```bash
export VLLM_ILU_MLA_ATTN_QUANT_TYPE="INT8"

vllm serve ZhipuAI/GLM-5.2 \
    -tp 4 \
    -pp 4 \
    --max-num-seqs 64 \
    --enforce-eager
```

#### 5.3.2 简单测试请求

```bash
curl 127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"ZhipuAI/GLM-5.2",
    "messages":[{"role": "user", "content": "who are you?"}],
    "temperature":0.0,
    "max_tokens":256}'
```

#### 5.3.3 精度测试

```bash
# 使用 mmlu 进行简单精度测试，其它测试请自行验证
evalscope eval \
  --model ZhipuAI/GLM-5.2 \
  --api-url http://127.0.0.1:8000/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets mmlu \
  --stream \
  --timeout 6000 \
  --generation-config '{"do_sample":true,"temperature":0.7,"max_tokens":20480, "extra_body":{"chat_template_kwargs":{"thinking": true}}}' \
  --eval-batch-size 32
```

### 5.4 故障排查

- **Error**：`The total kv heads(config.json) must > 0, but get *`。当 `Num_kv_heads < TP` 时，部分 TP rank 的 `v_scale` 相同，保存时需要清除冗余 scale。该逻辑需要完整的 `Num_kv_heads` 和 TP 信息，因此会在初始化时尝试获取。由于不同模型在 `config.json` 中定义 `Num_kv_heads` 的字段名可能不同，构建 `StaticQuantManager` 时会先尝试从常见字段中获取；如果获取失败，则从环境变量 `VLLM_ILU_FLASH_ATTN_TOTAL_KV_HEADS` 中获取，该环境变量的默认值为 `-1`。出现此错误时，请从 `config.json` 中获取正确的 `Num_kv_heads` 值，并通过该环境变量提供；否则，保存的 scale 信息可能有误。

## 6. 附录

### 关键文件清单

| 作用 | 文件 |
| --- | --- |
| StaticQuantManager 功能提供 | [`vllm-iluvatar/vllm_iluvatar/v1/attention/ilu_static_quant.py`](../../vllm_iluvatar/v1/attention/ilu_static_quant.py) |
| FlashAttention Backend 实现 | [`vllm-iluvatar/vllm_iluvatar/v1/attention/backends/ilu_flash_attn.py`](../../vllm_iluvatar/v1/attention/backends/ilu_flash_attn.py) |
| MLA Backend 实现 | [`vllm-iluvatar/vllm_iluvatar/v1/attention/backends/mla/ilu_mla.py`](../../vllm_iluvatar/v1/attention/backends/mla/ilu_mla.py) |

---

### 步骤速览

1. **确定量化类型**：包含 `Full Attention` 或 `MLA` 的模型可以使用量化。使用 `KVINT8` 需要进行数据集校准，`KINT8` 或 `INT8` 可直接使用。
2. **KVINT8 校准**：设置 `VLLM_ILU_FLASH_ATTN_V_SCALE_PATH`，启动服务并发送足量请求，完成量化。
3. **KVINT8 使用**：设置 `VLLM_ILU_FLASH_ATTN_QUANT_TYPE` 和 `VLLM_ILU_FLASH_ATTN_V_SCALE_PATH`，切换为量化模式。

---

## 7. BI150 原生 INT8 KV Cache（--kv-cache-dtype int8）

从 BI150 (`ivcore11`) 开始，`vllm-iluvatar` 提供统一的参数入口 `--kv-cache-dtype int8` 和 `--additional-config '{"ilu_kv": {...}}'`，用于在原生 INT8 Attention / Sparse MLA 算子上启用压缩 KV Cache。该入口与前文基于环境变量的量化方案独立维护，不改变默认 BF16 推理行为。

### 7.1 适用范围与旧环境变量互斥

- **硬件限制**：仅支持 BI150 (`ivcore11`) 架构。Worker 启动阶段会自动校验本地架构与 `ixformer` / `ixattn` 算子能力，缺失依赖或架构不匹配时直接报错退出（fail-fast）。
- **与旧环境变量互斥**：启用 `--kv-cache-dtype int8` 时，不能同时设置以下旧版量化环境变量，否则配置解析阶段会抛出 `ValueError`：
  - `VLLM_ILU_FLASH_ATTN_QUANT_TYPE`
  - `VLLM_FLASH_ATTN_QUANT_TYPE`
  - `VLLM_ILU_MLA_ATTN_QUANT_TYPE`
  - `VLLM_MLA_ATTN_QUANT_TYPE`
- **模型级互斥环境变量**：Step-5 不可同时启用 `VLLM_ILU_STEP5_SPARSE_FP8`，DeepSeek-V4.1 不可同时设置 `VLLM_ILU_DS41_MAIN_KV_FORMAT`。
- **当前不支持的并行与传输特性**：所有已注册模型均要求 `prefill_context_parallel_size == 1` 和 `decode_context_parallel_size == 1`，暂不支持 `kv_transfer_config`（KV connector）。

### 7.2 `additional_config.ilu_kv` 字段说明

通过 `--additional-config '{"ilu_kv": {...}}'` 传入配置对象。如果未开启 `--kv-cache-dtype int8` 却传入了 `ilu_kv`，或传入了未定义字段及当前模型不支持的字段，启动时会立即报错。

| 字段名 | 类型 | 可选值 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `schema_version` | `int` | `1` | `1` | 配置版本号，填写时必须为整数 `1` |
| `scale_mode` | `str` | `"dynamic"` / `"static"` / `"first"` | 按模型决定（Step-5 与 MiniMax-M3.1 为 `"static"`，GLM-5.3 为 `"dynamic"`） | 指定 KV scale 获取方式。`"static"` 与 `"first"` 必须提供 `scale_path`，`"dynamic"` 禁止提供 `scale_path` |
| `scale_path` | `str` | 非空目录路径 | `None` | 存放静态或在线标定 scale JSON 文件的根目录 |
| `pool4` | `bool` | `true` / `false` | `true`（仅 GLM-5.3 支持） | 启用 Sparse MLA 的 4-token pooled Prefill 读取路径 |
| `observe` | `bool` | `true` / `false` | `false`（仅 GLM-5.3 支持） | 开启饱和度统计输出。仅允许配合 `scale_mode` 为 `"static"` 或 `"first"`，且要求 `data_parallel_size == 1` |
| `compute_mode` | `str` | `"auto"` / `"mode_a"` / `"s8_mma"` | `"auto"`（仅 GLM-5.3 与 DeepSeek-V4.1 支持） | 控制 Sparse MLA 计算模式。`"auto"` 在检测到 L2 `s8_mma` 能力时自动启用 `s8_mma`，`"s8_mma"` 在启动时强制校验能力，`"mode_a"` 强制走反量化路径 |

### 7.3 模型支持矩阵

| 模型系列 | 已注册架构名 | 允许的 `ilu_kv` 字段 | 默认值 | 关键约束与草稿模型策略 |
| --- | --- | --- | --- | --- |
| **Step-5** | `Step5ForCausalLM`、`Step5ForConditionalGeneration` | `scale_mode`、`scale_path` | `scale_mode="static"` | `static`/`first` 要求 `block_size` 为 `16` 或 `32` 且提供 `scale_path`（`first` 另要求 `DP=1` 且 eager 模式）。`dynamic`（tokenwise V）要求 `block_size=16`、`bfloat16`、`DP=1` 且 Prefill 为 eager（`NONE` 或 `FULL_DECODE_ONLY`）。`sliding_window` 仅支持 full attention（`None` / `(-1, -1)`）或 `512`（`(511, 0)`）。不可关闭 hybrid KV cache manager。共享 MTP 草稿（`Step5MTP`）自动继承 `int8` |
| **GLM-5.3** | `Glm5NextForCausalLM`、`Glm5NextForConditionalGeneration` | `scale_mode`、`scale_path`、`pool4`、`observe`、`compute_mode` | `scale_mode="dynamic"`、`pool4=true`、`observe=false`、`compute_mode="auto"` | `first` 或 `observe=true` 要求 `DP=1`，`DP>1` 仅支持只读 `static`（`observe=false`）或 `dynamic`。不支持 HiSparse。混合 KDA 块大小自动对齐。共享 MTP 草稿自动继承 `int8` |
| **DeepSeek-V4.1** | `DeepseekV41ForCausalLM`、`IluDeepseekV41ForCausalLM`、`IluDeepseekV41VLForCausalLM` | `compute_mode` | `compute_mode="auto"`（固定 `scale_mode="dynamic"`） | 使用 `BLNHC` 布局并支持 PP circular split（`compressor_ring`）。不可与 `VLLM_ILU_DS41_MAIN_KV_FORMAT` 混用。独立草稿模型（如 DSpark）默认隔离为 `auto` |
| **HY-V4** | `HYV4ForCausalLM`、`HYV4VLForConditionalGeneration` | 无（空集） | 固定 `scale_mode="dynamic"`（Mode A） | 要求所有目标层均为 sparse attention，不支持 HiSparse。共享 MTP 草稿自动继承 `int8` |
| **MiniMax-M3.1** | `IluMiniMaxM3SparseForCausalLM`、`IluMiniMaxM3SparseForConditionalGeneration` | `scale_mode`、`scale_path` | `scale_mode="static"` | 仅支持 `scale_mode="static"`，必须提供 `scale_path` 且 `block_size=128`，且模型每层的 `sparse_attention_freq` 均须非零。独立草稿模型（DSpark）自动隔离为 `auto`，显式指定 `int8` 会报错 |

### 7.4 Scale 文件格式与标定/静态服务切换步骤

#### Scale 文件路径与 JSON 格式

- **Step-5（`first` / `static`）**
  - 文件路径：`<scale_path>/tp<rank>/<layer_id>.json`。MTP 层优先读取 `mtp.<layer_idx>.json`，缺失时回退到同目录下编号最大的普通层 JSON。
  - 标定触发文件：`<scale_path>/calibrate`。
  - JSON 结构（`v_scale` 形状为 `[num_kv_heads, 192]`，元素须为有限正 FP32）：
    ```json
    {"mode": "first", "phase": "prefill", "valid_rows": 1024, "v_scale": [[0.12, ...]]}
    ```
- **GLM-5.3（`first` / `static`，可选 `observe=true`）**
  - 文件路径：`<scale_path>/tp<rank>/<layer_name>.json`。
  - 触发文件：标定使用 `<scale_path>/calibrate`，饱和度观测使用 `<scale_path>/observe`。
  - Scale JSON 结构（`scale` 须为有限正 FP32）：
    ```json
    {"scale": 0.085, "peak": 10.795, "rows": 2048}
    ```
  - 观测输出文件：`<scale_path>/tp<rank>/<layer_name>.saturation.json`，结构为 `{"peak": <float>, "elements": <int>, "clipped": <int>}`。
- **MiniMax-M3.1（`static`）**
  - 文件路径：`<scale_path>/layer-<layer_id:03d>.tp-<tp_rank:02d>.json`。
  - JSON 结构（`k` 和 `v` 均为长度 `128` 的有限正 FP32 数组）：
    ```json
    {"format": "minimax_m31_kv_int8_channel_v1", "valid_tokens": 2048, "k": [0.1, ...], "v": [0.2, ...]}
    ```

#### 标定与静态服务切换步骤（以 Step-5 / GLM-5.3 为例）

1. **首次标定（`scale_mode="first"`）**：以 `DP=1` 启动服务（Step-5 必须添加 `--enforce-eager`），指定 `--additional-config '{"ilu_kv":{"scale_mode":"first","scale_path":"/path/to/scales"}}'`。在 `/path/to/scales` 下创建空文件 `calibrate` 后，发送一次代表性的 Prefill 请求，各 TP rank 会原子写出对应层的 scale JSON。
2. **切换静态服务（`scale_mode="static"`）**：停止标定服务并删除 `/path/to/scales/calibrate`（以及不再需要的 `observe` 文件），改用 `scale_mode="static"` 与 `observe=false` 重启服务，此时可正常开启 `FULL_DECODE_ONLY` CUDA Graph（GLM-5.3 在只读静态模式下也可扩展到 `DP>1`）。

#### 启动命令示例

```bash
# 示例 1：动态模式（Step-5 tokenwise-V，block_size=16，开启 FULL_DECODE_ONLY CUDA Graph）
vllm serve /models/Step-5-Preview \
  --dtype bfloat16 \
  --kv-cache-dtype int8 \
  --block-size 16 \
  --additional-config '{"ilu_kv":{"scale_mode":"dynamic"}}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'

# 示例 2：静态模式（MiniMax-M3.1 离线静态 scale 目录，block_size=128）
vllm serve /models/MiniMax-M3.1 \
  --dtype bfloat16 \
  --kv-cache-dtype int8 \
  --block-size 128 \
  --additional-config '{"ilu_kv":{"scale_mode":"static","scale_path":"/path/to/scales/minimax"}}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
```
