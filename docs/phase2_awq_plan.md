# 阶段二：AWQ W4A16 权重量化 — 思路梳理文档

> 这份文档的目的是让你在动手之前先想清楚"我在做什么、为什么这样做、怎么做、预期看到什么"。  
> 执行顺序和具体参数可以根据你的判断调整，这份文档是思路地图，不是死板的执行脚本。

---

## 一、这个阶段在整体研究中的位置

回顾 Need.md 的对比矩阵：

| 配置 | 权重 | KV Cache | 目标 |
|------|------|----------|------|
| FP16 基线（阶段一，已完成） | FP16 | FP16 | 参照点 |
| **仅 W4A16（本阶段）** | **INT4** | **FP16** | **权重量化单独收益** |
| 仅 KV2（阶段三） | FP16 | INT2 | KV 量化单独收益 |
| W4A16 + KV2 朴素叠加（阶段四） | INT4 | INT2 | 叠加但无融合 |
| W4A16 + KV2 内核融合（阶段五） | INT4 | INT2 | 你的核心贡献 |

**本阶段的唯一目的：建立"权重量化单独基线"。**

具体而言，你需要回答的问题是：
- 只做 W4A16，PPL 损失多少？（精度代价）
- 只做 W4A16，显存节省多少？（内存收益）
- 只做 W4A16，tokens/s 提升多少？（速度收益）

这三个数字将直接进入论文 Table 1 的"仅 W4A16"行，也是阶段五"融合方案比朴素叠加好多少"这个论点的对照数据。

---

## 二、AWQ 方法原理

### 2.1 核心思想

AWQ（Activation-aware Weight Quantization，Lin et al., MLSys 2024）的出发点是一个观察：  
**对量化误差贡献最大的不是所有权重，而是对应"显著激活通道"（salient activation channels）的那约 1% 的权重。**

普通的 RTN（Round-to-Nearest）量化把所有权重等权对待，而 AWQ 的做法是：
- 先用少量校准数据（128 条）跑一遍模型，统计每个通道激活值的绝对值均值（per-channel activation magnitude）
- 对激活值大的通道，在量化前乘一个放大系数 `s > 1`（放大后量化误差相对变小），量化后再除以 `s`（等效还原）
- 这个 scale `s` 被吸收进前一层的权重里（FP16 乘法），所以**推理时无额外开销**

### 2.2 核心公式

设 `W` 为某线性层权重（FP16），`x` 为对应输入激活（FP16），量化目标是：

$$\hat{W} = \text{Q}(W \cdot \text{diag}(s)) \cdot \text{diag}(s)^{-1}$$

其中量化函数 Q（非对称 INT4）为：

$$\text{Q}(w) = \text{clamp}\!\left(\left\lfloor \frac{w}{\Delta} \right\rceil + z,\ 0,\ 2^b - 1\right)$$

- `Δ`（scale）= `(max(W_group) - min(W_group)) / (2^b - 1)`
- `z`（zero_point）= `-round(min(W_group) / Δ)`
- `b = 4`（INT4，取值范围 0–15）
- group_size = 128（每 128 个权重共享一组 Δ 和 z）

**scale `s` 的选取**：对每个输入通道 `c`，令：

$$s_c \propto \left(\overline{|x_c|}\right)^{\alpha}, \quad \alpha \in [0, 1]$$

其中 `|x̄_c|` 是校准集上通道 `c` 激活绝对值的均值，`α` 通常取 0.5（几何均值）。  
直觉：激活值越大的通道，权重被放大量化后误差越小，收益越显著。

### 2.3 为什么是 W4A16 而不是 W4A4

- **A16（激活保持 FP16）**：激活量化（低比特）对精度损失影响远大于权重量化，尤其是异常值（outlier）问题在 Qwen2 这类模型中很突出
- **W4（INT4 权重）**：理论存储量减少 4×，从 HBM 读取带宽需求减少 4×（decode 阶段瓶颈）
- W4A16 在实践中精度/速度平衡最好，是目前部署领域的主流选择

### 2.4 推理时发生了什么

AWQ 模型推理流程（以一个线性层为例）：
```
INT4 权重（存储）
    ↓ 反量化（dequant to FP16，每 group 用自己的 scale/zero）
FP16 权重（临时，在 SRAM/寄存器里）
    ↓ FP16 矩阵乘法（GEMM）
FP16 输出
```

反量化发生在 GPU kernel 内，**不会额外占用 HBM 带宽**（INT4 从 HBM 读出后在片上解包）。这正是 decode 阶段速度提升的来源：原来每步 decode 需要从 HBM 读取 `14 GB` FP16 权重，现在只需读取 `3.5 GB` INT4 权重。

---

## 三、量化工具与参数

### 3.1 工具选择：AutoAWQ

使用 `casper-hansen/AutoAWQ`（PyPI 包名 `autoawq`）：
- 官方支持 Qwen2（这一点很关键，KIVI 不支持 Qwen2）
- 内置 Triton 和 CUDA 两套 GEMM kernel
- 量化结果可以用 `transformers` 直接加载（重要：兼容 lm_eval）
- 活跃维护，与 transformers 版本跟进快

### 3.2 量化参数

| 参数 | 值 | 为什么 |
|------|---|--------|
| bits | 4 | W4，INT4，4× 存储压缩 |
| group_size | 128 | AWQ/GPTQ 论文标准值；更小（64）精度更好但 scale 开销增大 |
| zero_point | True | 非对称量化，Qwen2 权重分布非中心对称，非对称量化精度更好 |
| version | "GEMM" | GEMM kernel（vs GEMV），batch_size=1 decode 场景两者差不多，GEMM 更通用 |
| quant_type | "awq" | AWQ 算法（相对于直接 RTN） |

### 3.3 校准数据

AWQ 需要少量文本来统计激活分布，推荐选择：

**首选：WikiText-2（128 条，与 PPL 评测数据集一致）**

理由：
- 与 PPL 评测数据同源，避免"校准数据泄露"对 PPL 的影响（虽然 test 集不重叠）
- 保持整个实验的数据一致性，方便审稿人复现
- AWQ 对校准数据不敏感（128 条就够，来源影响通常 < 0.1 PPL）

Need.md 里提到的"Pile 中 512 条"也是合理选择，但这里用 WikiText-2 更统一。

**校准样本数：128**（AutoAWQ 默认值，也是 AWQ 论文中使用的数量，足够稳定）

---

## 四、量化流程

### 4.1 两阶段设计（离线量化 + 在线评测）

```
阶段 A：离线量化（一次性）
    加载 FP16 模型 → 读取校准数据 → 计算 per-channel scale → 量化权重
    → 保存量化模型到 models/qwen2-7b-awq/
    耗时：约 20-60 分钟（取决于 GPU 数量和校准数据量）

阶段 B：在线评测（多次可复用）
    加载量化模型（约 3.5 GB）
    → 运行同 Phase 1 相同的 14 个指标评测
    → 保存结果到 results/awq/
```

两阶段分开的好处：量化只需做一次，之后调整评测参数时不需要重新量化。

### 4.2 量化后的模型格式

AutoAWQ 保存的格式包括：
```
models/qwen2-7b-awq/
├── config.json                  ← 量化配置（bits, group_size 等写入这里）
├── quantization_config.json     ← AutoAWQ 专用配置
├── model.safetensors            ← 打包的 INT4 权重 + scale + zero_point
├── tokenizer_config.json        ← 与原模型相同
└── ...
```

**关键**：量化后的模型可以用以下两种方式加载：
1. `AutoAWQForCausalLM.from_quantized(path)` ——加载并使用 AWQ kernel（速度最优）
2. `AutoModelForCausalLM.from_pretrained(path)` ——transformers 原生加载（兼容性最好，lm_eval 使用这条路）

lm_eval 使用方式 2，所以与 Phase 1 的评测脚本兼容度很高。

---

## 五、评测方案

### 5.1 测什么

与 Phase 1 完全相同的 14 个指标，没有新增：

| # | 指标 | 目的 |
|---|------|------|
| 1 | WikiText-2 PPL | 量化精度损失（核心指标，目标 ≤ 7.14 + 0.5） |
| 2–5 | 零样本准确率 × 4 | 任务能力保留情况 |
| 6–8 | 峰值显存 × 3 档 | 内存压缩实际效果 |
| 9–11 | TTFT × 3 档 | prefill 速度变化 |
| 12–14 | tokens/s × 3 档 | decode 加速（**最关键的速度指标**） |

### 5.2 怎么测

**PPL 和 Profiling**：加载 AWQ 模型，调用已有的 `compute_ppl()` 和 `profile_memory_and_latency()`，代码逻辑不变，只是传入量化模型。

**Zero-shot（lm_eval）**：传入量化模型的路径，lm_eval 用 `AutoModelForCausalLM.from_pretrained` 加载量化模型，走 transformers 原生路径，逻辑和 Phase 1 相同。

### 5.3 一个需要注意的细节：lm_eval 加载 AWQ 模型

lm_eval 0.4.x 调用 `AutoModelForCausalLM.from_pretrained` 时，transformers 会识别 `quantization_config.json` 中的 `quant_type: awq`，自动走 AWQ 加载路径。但这需要：

```python
# model_args 里需要加上：
model_args = (
    f"pretrained={awq_model_path},"
    f"dtype=float16,"          # 激活还是 FP16
    f"trust_remote_code=True,"
    f"device_map=auto"
)
```

这和 Phase 1 的写法几乎相同，只是 `pretrained` 路径换成量化模型路径。已有的 `run_zeroshot.py` 无需修改。

---

## 六、预期结果与分析方向

### 6.1 预期数值范围（基于文献）

| 指标 | FP16 基线 | W4A16 预期 | 说明 |
|------|----------|-----------|------|
| WikiText-2 PPL | 7.14 | **7.3–7.8** | AWQ 在 Qwen2-7B 级别通常 < 0.5 退化 |
| PIQA acc_norm | 0.812 | **~0.800–0.812** | 基本无退化 |
| HellaSwag acc_norm | 0.788 | **~0.775–0.788** | 轻微退化 |
| LAMBADA acc | 0.718 | **~0.700–0.718** | LAMBADA 对量化略敏感 |
| WinoGrande acc | 0.723 | **~0.710–0.723** | 基本无退化 |
| 峰值显存（4096 ctx） | 6,234 MB | **~3,800–4,500 MB** | 权重 14 GB → 3.5 GB，但 KV Cache 和激活不变 |
| tokens/s（512 ctx） | 48.8 | **~80–120** | decode 带宽瓶颈缓解，预期 1.5–2.5× |
| TTFT（2048 ctx） | 242 ms | **~220–280 ms** | prefill 是计算密集，改善有限或持平 |

**需要特别注意的现象**：
- TTFT 可能**不减反增**：prefill 阶段需要反量化 INT4→FP16，这是额外计算，可能抵消带宽收益
- tokens/s 提升幅度与 context length 关系不大（decode 每步只有 1 个 token，权重大小主导）
- 峰值显存降低幅度远小于理论 4×：因为 KV Cache（FP16）和中间激活（FP16）不变，只有权重被压缩

### 6.2 如果结果不符合预期

| 现象 | 可能原因 | 排查方向 |
|------|---------|---------|
| PPL 退化 > 1.0 | 校准数据太少/不合适 | 换成 512 条，或换 C4 数据集 |
| tokens/s 没有提升 | AWQ kernel 未启用 | 确认 `fuse_layers=True`，检查 device 是否正确 |
| OOM | AWQ 量化阶段峰值内存高 | 量化时降低 batch_size 或使用 gradient checkpointing |
| lm_eval 加载失败 | transformers 版本不识别 AWQ config | 改用 `AutoAWQForCausalLM` 加载后传对象给 lm_eval（复杂方案） |

---

## 七、注意事项与陷阱

### 7.1 量化是"破坏性操作"

AWQ 量化后得到的是一个**新模型**，原始 FP16 模型不受影响（只读）。保存路径 `models/qwen2-7b-awq/` 独立于 `models/qwen2-7b/`。

### 7.2 量化耗时评估

| 阶段 | 估算耗时 | 备注 |
|------|---------|------|
| 校准数据统计（forward） | ~5 分钟 | 128 条 × 512 token，14 GB 模型 |
| 逐层量化（搜索 scale） | ~15–40 分钟 | Qwen2-7B 28 层，每层独立优化 |
| 保存模型到磁盘 | ~2 分钟 | 约 3.5 GB |
| **总计** | **~25–50 分钟** | 建议用 nohup 后台运行 |

### 7.3 量化后模型大小

| 内容 | 大小 | 说明 |
|------|------|------|
| INT4 权重 | ~3.5 GB | 原 FP16 的 1/4 |
| Scale + zero_point | ~0.3 GB | 每 128 个权重 1 个 FP16 scale，额外开销 |
| 总计 | **~3.8 GB** | 远小于 FP16 的 15 GB |

### 7.4 AutoAWQ 的 Qwen2 支持

AutoAWQ 明确支持 Qwen2（在 `awq/models/qwen2.py` 有专门的实现），这是选择它而非其他工具的关键原因。GPTQ 系工具（AutoGPTQ、GPTQModel）也支持 Qwen2，但 AWQ 算法本身精度表现通常优于 RTN+GPTQ。

### 7.5 group_size 的权衡

| group_size | 压缩比 | 精度 | Scale 存储开销 |
|-----------|--------|------|--------------|
| 32 | 稍低（scale 更多） | 更好 | 高 |
| 64 | 中等 | 较好 | 中 |
| **128（推荐）** | **较高** | **论文标准值** | **低** |
| 256 | 最高 | 较差 | 最低 |

首先用 group_size=128 跑通流程，若 PPL 退化超过 0.5，可尝试 group_size=64。

---

## 八、本阶段产出清单

代码文件（执行前规划，可调整）：

```
quantization/
├── awq_quantize.py        ← 离线量化脚本（加载 FP16 → 量化 → 保存）
└── README.md              ← AWQ 原理、输入输出、参数说明

experiments/
└── step2_awq_eval.py      ← 评测脚本（加载 AWQ 模型 → 14 指标评测）

configs/
└── awq.yaml               ← 量化参数和评测配置

results/
└── awq/                   ← 评测结果存放目录
    ├── ppl/
    ├── zeroshot/
    └── latency/
```

数据文件：

```
models/
└── qwen2-7b-awq/          ← 量化后模型（约 3.8 GB）
```

文档：

```
docs/
└── phase2_awq_plan.md     ← 本文档（思路梳理）
```

---

## 九、与 Phase 1 的衔接

Phase 1 给出了 14 个基准数字，Phase 2 产出的 14 个对应数字可以直接填入论文表格：

```
Table 1. Qwen2-7B 在不同配置下的评测结果

方案          | PPL  | PIQA | HellaSwag | LAMBADA | WinoGrande | 显存(4k) | tps(512)
FP16 基线     | 7.14 | .812 |   .788    |  .718   |   .723     | 6,234 MB | 48.8
W4A16 (AWQ)  |  ?   |  ?   |    ?      |   ?     |    ?       |    ?     |   ?
...
```

如果 Phase 2 的数字符合预期（PPL ≤ 7.7，tokens/s ≥ 80），说明 AWQ 基线质量良好，可以放心进入 Phase 3（KV2）和 Phase 4/5（联合方案）。  
如果某个数字异常，优先在本阶段修复，避免把问题带入后续阶段。
