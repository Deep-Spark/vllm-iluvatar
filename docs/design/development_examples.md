# 开发与审查示例

配合[开发规范](../../AGENTS.md)和[审查规范](../../CODE_REVIEW.md)阅读。以下模型、接口和测量数据均为示意。每个推荐写法中的 Python 代码块可单独运行（Python 3.10 及以上，仅用标准库）。不推荐写法为局部片段，用于说明问题。

## 1. 模型专属 Attention 优化放在哪里？

假设只有模型 A 验证过融合 Attention，且算子仅支持没有自定义掩码的 Decode 请求。

### 不推荐写法

在公共 Attention 中持续追加模型判断。

```python
class Attention:
    def forward(self, batch):
        if self.model_type == "model_a" and batch.phase == "decode":
            return fused_attention(batch)
        return standard_attention(batch)
```

这段判断还漏掉了掩码限制。即使补上条件，后续更换模型 A 的实现仍要修改公共模块。

### 推荐写法

模型 A 在自己的 Attention 实现中选择算子。不满足条件时调用父类。示例用测试替身代替真实算子，分别检查输出和调用路径。

```python
from typing import NamedTuple
from unittest.mock import Mock


class Batch(NamedTuple):
    phase: str
    custom_mask: bool = False


standard_attention = Mock(return_value="output")
fused_attention = Mock(return_value="output")


class Attention:
    def forward(self, batch):
        return standard_attention(batch)


class ModelAAttention(Attention):
    def forward(self, batch):
        if batch.phase == "decode" and not batch.custom_mask:
            return fused_attention(batch)
        return super().forward(batch)


for layer, batch, use_fused in [
    (ModelAAttention(), Batch("decode"), True),
    (ModelAAttention(), Batch("decode", custom_mask=True), False),
    (ModelAAttention(), Batch("prefill"), False),
    (Attention(), Batch("decode"), False),
]:
    standard_attention.reset_mock()
    fused_attention.reset_mock()
    assert layer.forward(batch) == "output"
    assert fused_attention.call_count == int(use_fused)
    assert standard_attention.call_count == int(not use_fused)
```

### 维护原因

模型侧负责专属条件，公共层保留默认行为。若已有模型扩展点，直接复用即可。两个替身故意返回相同结果，展示为什么只看输出会漏掉错误调度。实际验证还要检查模型确实构造了目标子类，并对照真实算子的数值结果。

## 2. 共享算子能否为所有模型默认开启？

假设当前版本中，模型 A、B、C 都满足某个 Decode 算子的设备、布局和形状要求。

### 不推荐写法

只测模型 A，便在公共路径中用算子支持条件决定是否默认启用。

```python
if kernel.supports(x):
    return kernel.run(x)
```

算子可以执行，并不能说明它在每个模型上都更快。

### 推荐写法

先按实际调用链列出适用模型。对每个模型固定权重、请求负载和设备，确认命中路径并重复测量。

| 模型 | 命中优化 | 正确性 | 原吞吐（token/s） | 新吞吐（token/s） |
| --- | --- | --- | --- | --- |
| A | 是 | 通过 | 100 | 115 |
| B | 是 | 通过 | 100 | 108 |
| C | 是 | 通过 | 100 | 97 |

假设变化均超过测量波动，先由 A、B 在模型侧显式接入共享算子，C 保持原路径。如果 C 未测，也不能直接全局启用。

### 维护原因

代码复用与默认启用是两个决定。只有全部适用模型均验证正确且获益，才能认定为通用优化。不能因为某模型退化就把它从适用范围中剔除。

## 3. Linear 和 MoE 的离线改动如何同步到在线路径？

假设分组计算要求输入宽度对齐。离线入口从文件读取量化权重，在线入口加载浮点权重后自行量化。现在要支持分片后宽度不对齐的输入。

### 不推荐写法

只在离线入口补齐权重和输入，在线路径仍拒绝相同的宽度。

```python
def offline(x, codes, scale):
    x, codes = pad_to_group(x, codes)
    return group_gemm(x, codes, scale)


def online(x, weights):
    if len(x) % GROUP_SIZE:
        raise ValueError("unaligned input")
    codes, scale = quantize(weights)
    return group_gemm(x, codes, scale)
```

### 推荐写法

两种入口分别准备权重，在数据布局和缩放语义一致后共用计算逻辑。下面以一行权重的分组点积演示，组宽取 4 便于手算。

```python
def grouped_dot(x, codes, scale):
    if len(x) != len(codes):
        raise ValueError("input and weight widths differ")
    group_size = 4
    pad = (-len(x)) % group_size
    x = list(x) + [0] * pad
    codes = list(codes) + [0] * pad
    total = 0
    for start in range(0, len(x), group_size):
        for i in range(start, start + group_size):
            total += x[i] * codes[i]
    return total * scale


def online(x, weights):
    peak = max(map(abs, weights), default=0)
    scale = peak / 127 if peak else 1.0
    codes = [round(w / scale) for w in weights]
    return grouped_dot(x, codes, scale)


# 先确认在线计算不依赖离线入口。
x = [2, -1, 3, 4, 1, 2, -1, 3, 2]
weights = [63.5, -1.0, 0.5, 2.0, 1.0, -2.0, 1.5, 0.5, 3.0]
widths = (0, 1, 3, 4, 5, 8, 9)


def reference(width):
    return sum(x[i] * weights[i] for i in range(width))


for width in widths:
    assert online(x[:width], weights[:width]) == reference(width)
assert online([1, 2], [0, 0]) == 0


def offline(x, codes, scale):
    return grouped_dot(x, codes, scale)


codes = [127, -2, 1, 4, 2, -4, 3, 1, 6]
for width in widths:
    assert offline(x[:width], codes[:width], 0.5) == reference(width)

for run in (lambda: online(x, weights[:3]), lambda: offline(x, [127], 0.5)):
    try:
        run()
    except ValueError:
        pass
    else:
        raise AssertionError("width mismatch accepted")
```

### 维护原因

离线后端退出后，在线路径仍须支持非对齐输入。若修复的只是离线文件解析错误，说明在线入口为何不受影响即可。仅在线新增的能力无需移植回离线后端。

组宽为 4 时，只测宽度 3 和 4 无法发现遗漏后续组的问题。宽度 5 和 9 分别进入第二组和第三组，尾项均有非零贡献。两条路径分别与独立的浮点点积比较，防止共同算错。实际测试还要覆盖有量化误差的输入、非法尺寸，以及不加载离线后端的独立进程。涉及性能时分别报告两条路径的前后结果。

## 4. 两个 Patch 都要修改调度器初始化怎么办？

假设上游没有合适的扩展点，通用逻辑需要初始化统计信息，某个模型还要初始化自己的缓存。

### 不推荐写法

两个模块分别基于同一个旧入口构造包装函数，后注册者覆盖先注册者。

```python
original = Scheduler.__init__
Scheduler.__init__ = wrap_stats(original)
Scheduler.__init__ = wrap_model_cache(original)  # 统计逻辑丢失
```

### 推荐写法

通用改动集中安装。模型在自己的初始化入口完成专属工作。下面假设模型可以选择调度器子类，安装发生在插件初始化期间。

```python
from functools import wraps


class Scheduler:
    def __init__(self):
        self.events = ["base"]


def install_stats():
    current = Scheduler.__init__
    if getattr(current, "stats_installed", False):
        return

    @wraps(current)
    def initialize(self, *args, **kwargs):
        current(self, *args, **kwargs)
        self.events.append("stats")

    initialize.stats_installed = True
    Scheduler.__init__ = initialize


class ModelScheduler(Scheduler):
    def __init__(self):
        super().__init__()
        self.events.append("model_cache")


assert Scheduler().events == ["base"]
assert ModelScheduler().events == ["base", "model_cache"]
install_stats()
installed = Scheduler.__init__
install_stats()
assert Scheduler.__init__ is installed
assert Scheduler().events == ["base", "stats"]
assert ModelScheduler().events == ["base", "stats", "model_cache"]
```

### 维护原因

通用初始化只执行一次，模型策略可以独立退出。示例用事件记录顺序，项目中应复用现有注册机制。若模型只能包装同一个上游入口，应保留当前有效调用链，并在隔离进程中交换注册顺序，确认两项逻辑都执行且没有重复调用。

## 5. 压缩通信开启后，哪些请求可以使用？

假设通信组内所有参与方必须使用同一传输格式，部分计算后端只能消费普通输入。

### 不推荐写法

每个参与方只看自己的开关和设备能力，就决定发送格式。

```python
if enabled and local_device.supports_packing:
    return send(pack(x))
return send(x)
```

两个参与方可能选择不同的通信协议。即使传输成功，接收端也可能无法使用压缩后的数据。

### 推荐写法

后端报告当前层和输入的计算能力，调度层结合通信条件做组内一致的选择。以下函数使用已经收集并在各参与方一致可见的信息。

```python
from typing import NamedTuple


class RankSupport(NamedTuple):
    enabled: bool
    transport: bool
    compute: bool


def wire_format(group):
    if not group:
        raise ValueError("missing group capabilities")
    if all(r.enabled and r.transport and r.compute for r in group):
        return "packed"
    return "plain"


ready = RankSupport(True, True, True)
assert wire_format([ready, ready]) == "packed"
for limited in (
    ready._replace(enabled=False),
    ready._replace(transport=False),
    ready._replace(compute=False),
):
    assert wire_format([ready, limited]) == "plain"
    assert wire_format([limited, ready]) == "plain"
```

### 维护原因

通信格式必须在发起操作前一致确定。回退时还要核对加载阶段是否已改变权重布局，确保原计算路径仍能消费现有数据。单进程示例只能验证选择逻辑，真实多卡测试还要检查通信顺序、数据内容和最终输出。

## 6. 缓存扩容后，原来的图还能重放吗？

假设缓存扩容会替换存储，已捕获的图仍引用原地址。

### 不推荐写法

只根据输入行数查找图。即使当前输入形状相同，存储也可能已经改变。

```python
def run(rows):
    cache.reserve(rows)
    if rows in graphs:
        return graphs[rows].replay()
    return capture(rows)
```

### 推荐写法

如果运行时支持重新捕获，可在替换存储时更新版本，并在提交重放前核对版本。下例以执行计划模拟图，返回值用于断言选择的动作。

```python
class GraphRunner:
    def __init__(self):
        self.capacity = 0
        self.version = 0
        self.captured = {}

    def reserve(self, rows):
        if rows > self.capacity:
            self.capacity = rows
            self.version += 1  # 模拟替换底层存储

    def run(self, rows):
        self.reserve(rows)
        if self.captured.get(rows) == self.version:
            return "replay"
        self.captured[rows] = self.version
        return "capture"


runner = GraphRunner()
assert runner.run(4) == "capture"
assert runner.run(4) == "replay"
runner.reserve(8)  # 图外请求导致缓存扩容
assert runner.run(4) == "capture"
assert runner.run(4) == "replay"
```

### 维护原因

固定输入反复重放无法暴露缓存替换问题。实际验证时，先保存基线输出，再触发扩容，最后用原输入执行并比较结果。测试不要额外持有旧缓存引用。若设计保证地址稳定，则应验证原图仍能正确重放。对引用同一存储的其他执行路径也要检查。

## 7. 一个 PR 包含两项性能优化，怎样报告收益？

假设 A 减少输入复制，B 融合后续计算，且 B 依赖 A。

### 不推荐写法

> 开启 A 和 B 后，执行耗时从 20 ms 降到 15 ms，两项优化均有效。

组合结果无法说明 B 是否有额外收益，也无法排除其中一项引入退化。

### 推荐写法

固定设备、模型、批次和输入，只改变待测项。用开关或分步提交分别构造对照。

| 目标 | 对照组 | 实验组 | 耗时变化 | 耗时下降 |
| --- | --- | --- | --- | --- |
| A 的独立收益 | 原始版本 | A | 20 → 18 ms | 10% |
| B 在 A 上的增量 | A | A+B | 18 → 15 ms | 16.7% |
| 整体收益 | 原始版本 | A+B | 20 → 15 ms | 25% |

若 B 可独立运行，补充原始版本与仅启用 B 的对照。实际提交附压测命令、预热和重复次数、波动、正确性及额外资源开销。

### 维护原因

不同对照组的百分比不能相加。分项数据便于判断某个优化是否值得保留，也能在出现退化时缩小排查范围。

## 8. 跨仓功能如何写提交说明和安排合入？

假设新功能需要底层算子支持，部署仓也要增加启动样例。

### 不推荐写法

> 已支持新功能，本地测试通过。底层 PR 已批准，可以合入。

如果本地用了临时安装包，其他开发者用目标镜像仍可能找不到新接口。

### 推荐写法

把依赖、复现入口和结果放在一起。以下是提交正文的填写示意，提交前替换占位内容并附实际命令。

```text
改动：为 <适用场景> 增加 <能力>，未启用时保留原路径。
底层依赖：<仓库与目标分支>、<已合入提交>、<实际测试镜像>。
部署样例：<对应分支>、<配套 PR>、<脚本路径>。
启动与请求：<环境变量和启动命令>、<固定输入与请求命令>。
验证：<预期与实际结果>、<命中依据>、<关闭后的对照>。
回退：<恢复步骤和检查方法>。
```

各仓可以并行审核。底层实现先合入，确认插件实际采用该版本。用对应部署分支的样例联测，插件和部署仓的 PR 互链并通过审核后再联合合入。

### 维护原因

把底层提交、运行镜像和部署样例对应起来，审查者才能复现同一条执行路径，并区分依赖缺失、配置失配和实现错误。
