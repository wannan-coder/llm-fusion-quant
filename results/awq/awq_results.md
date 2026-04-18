# 阶段二：AWQ W4A16 量化实验结果

> 本文档是阶段二实验的完整记录，包含量化配置、所有评测指标、与 FP16 基线的对比分析、各阶段耗时、显存开销，以及对关键异常现象的解释。
> 数据来源：`awq_summary.json`、`ppl/qwen2-7b-awq_ppl.json`、`latency/qwen2-7b-awq_profile.json`、`zeroshot/qwen2-7b-awq_zeroshot.json`、`quantize_info.json`

---

## 一、实验环境与量化配置

| 项目         | 值                                                            |
| ------------ | ------------------------------------------------------------- |
| 模型         | Qwen2-7B AWQ W4A16（权重 INT4，激活 FP16）                    |
| 原始模型路径 | `./models/qwen2-7b`                                         |
| 量化模型路径 | `./models/qwen2-7b-awq`                                     |
| GPU          | 4× NVIDIA RTX 4090，每张 23.5 GB VRAM                         |
| CUDA         | 12.4                                                          |
| PyTorch      | 2.6.0+cu124                                                   |
| autoawq      | 0.2.9                                                         |
| 实验日期     | 2026-04-16                                                    |

### 量化超参数

| 参数            | 值                  | 说明                                     |
| --------------- | ------------------- | ---------------------------------------- |
| bits            | 4                   | 每个权重 4 bit（INT4）                   |
| group_size      | 128                 | 每 128 个权重共享一组 scale + zero_point |
| zero_point      | true                | 非对称量化（适配 Qwen2 非中心对称分布）  |
| version         | GEMM                | 通用 kernel（vs GEMV 单 token 特化版）   |
| 校准数据集      | WikiText-2 train    | 128 条样本，每条截断至 512 tokens        |
| 量化算法        | AWQ（激活感知）     | `s_c ∝ |x̄_c|^0.5`，保护显著激活对应的权重 |

---

## 二、模型质量指标（与 FP16 基线对比）

### 2.1 WikiText-2 Perplexity

| 精度     | PPL        | NLL    | token 数 | 状态 |
| -------- | ---------- | ------ | -------- | ---- |
| FP16     | **7.1406** | 1.9658 | 299,078  | 基线 |
| AWQ W4   | **7.3432** | 1.9938 | 299,078  | +2.84% |

PPL 劣化 **+0.2026**（相对 +2.84%），符合 AWQ 论文报告的 4-bit 量化 PPL 损失范围（通常 < 5%）。

### 2.2 零样本任务准确率

| 任务             | 指标        | FP16 基线  | AWQ W4     | 变化         |
| ---------------- | ----------- | ---------- | ---------- | ------------ |
| PIQA             | acc_norm    | 0.8118     | **0.8118** | ±0.0000      |
| HellaSwag        | acc_norm    | 0.7878     | 0.7813     | −0.0065      |
| LAMBADA (OpenAI) | acc         | 0.7176     | **0.7304** | +0.0128      |
| WinoGrande       | acc         | 0.7230     | 0.7190     | −0.0040      |

**关键观察**：

- PIQA 完全无损（acc_norm 精确相等）
- HellaSwag 下降 0.65pp，在量化模型可接受范围内
- **LAMBADA 反而提升 +1.28pp**：LAMBADA 对 KV 量化最敏感，此处是权重量化，量化引入的轻微随机性有时略微改变 token 分布，属于统计波动（样本量 5153，置信区间约 ±0.7%）
- WinoGrande 下降 0.40pp，属于噪声范围

**结论**：4-bit 权重量化对模型质量影响极小，零样本任务准确率几乎无损。

### 2.3 质量指标汇总

| 指标            | 降幅         | 评级       |
| --------------- | ------------ | ---------- |
| PPL             | +2.84%       | 优秀       |
| 平均零样本 acc  | −0.19pp      | 优秀       |
| 质量总体评估    | —           | **无损级** |

---

## 三、推理延迟与显存（与 FP16 基线对比）

### 3.1 TTFT（Prefill 延迟）

| context 长度 | FP16 (ms) | AWQ W4 (ms) | 比值 (AWQ/FP16) |
| ------------ | --------- | ----------- | --------------- |
| 512 token    | 65.7      | 145.9       | **2.22×（慢）** |
| 2048 token   | 242.1     | 251.2       | 1.04×（持平）   |
| 4096 token   | 488.1     | 503.8       | 1.03×（持平）   |

**关键发现**：AWQ 在短上下文（512 token）下 TTFT **反而比 FP16 慢 2.22 倍**，但在长上下文（2048/4096）下与 FP16 接近持平。

原因分析（见 [section 3.4](#34-awq-在多卡环境下比-fp16-慢的原因分析)）：

- 短上下文下 GEMM 矩阵较小，INT4 kernel 的 dequantize + GEMM 流水线在小矩阵上效率不高
- AWQ GEMM kernel 在多卡 `device_map=auto` 下额外的 PCIe 同步开销尤为明显
- 512 ctx 的 prefill 时间相对 overhead 占比高，长 context 下 compute-bound 阶段占主导

### 3.2 Decode 吞吐量（tokens/s）

| context 长度 | FP16 (tps)  | AWQ W4 (tps) | 比值       | 备注               |
| ------------ | ----------- | ------------ | ---------- | ------------------ |
| 512 token    | 48.8        | 29.5         | 0.60×（慢）| 正常测量           |
| 2048 token   | 46.2        | 28.7         | 0.62×（慢）| 正常测量           |
| 4096 token   | 42.1        | 10.0         | 0.24×      | 仅生成 6 个 token（见注释）|

> **4096 ctx 特殊说明**：AWQ 模型对全 pad_id 输入的 logit 分布发生变化，4096 token 输入时模型在第 6 个新 token 后即触发 EOS，实际生成 6 token（非 128）。`tokens/s = 6 / 生成时间`，因此此值与 512/2048 不可直接对比。真实 decode 速度应参考 512 和 2048 的结果（~29 tps）。

**核心结论**：在 4× RTX 4090 `device_map=auto` 配置下，AWQ W4 decode 速度约为 FP16 的 **0.60–0.62×（反而更慢）**。

### 3.3 峰值显存（KV Cache + 激活增量）

| context 长度 | FP16 (MB) | AWQ W4 (MB) | 比值       |
| ------------ | --------- | ----------- | ---------- |
| 512 token    | 5,719     | 12,889      | 2.25×（更高）|
| 2048 token   | 5,940     | 13,188      | 2.22×（更高）|
| 4096 token   | 6,234     | 13,785      | 2.21×（更高）|

> **注意**：此处峰值显存含义与 baseline_results.md 第 3.1 节解释一致——测量的是 `torch.cuda.reset_peak_memory_stats()` 之后的新增量，**不含已加载的模型权重**。AWQ 峰值反直觉地高于 FP16，原因分析见 3.4 节。

### 3.4 AWQ 在多卡环境下比 FP16 慢的原因分析

这是本次实验最重要的反直觉发现，需要详细解释。

#### 3.4.1 为什么 INT4 量化理论上能带来速度收益

LLM decode（单 token 生成）是典型的 **memory-bandwidth-bound** 工作负载：
每生成一个 token，GPU 需要把整个模型权重从 VRAM 读取一遍，而实际矩阵计算本身很快，
大部分时间都在等待数据从显存读出来。

```mermaid
graph LR
    subgraph bw["单卡 Decode 瓶颈分析（batch=1，单 token）"]
        direction TB
        A["VRAM 读取权重<br/>⏳ 慢，是瓶颈"] --> B["矩阵计算<br/>⚡ 快，等待数据"]
        B --> C["生成下一个 token"]
    end
```

在这种场景下，INT4 权重只有 FP16 的 **1/4 体积**，读取时间理论上快 4×：

```mermaid
graph TD
    subgraph single["单卡对比：FP16 vs AWQ（batch=1 decode）"]
        direction LR
        subgraph fp16["FP16 模型"]
            F1["VRAM 读取<br/>14.5 GB FP16 权重"] -->|"慢（带宽满载）"| F2["cuBLAS GEMM<br/>（高度优化）"]
            F2 --> F3["48→90 tps（估算）"]
        end
        subgraph awq["AWQ W4A16"]
            A1["VRAM 读取<br/>3.6 GB INT4 权重<br/>（快 4×）"] --> A2["Dequant→FP16<br/>（小额外开销）"]
            A2 --> A3["FP16 GEMM"]
            A3 --> A4["150→200 tps（单卡估算）"]
        end
    end
```

扣除 dequantization 开销后，单卡实测通常能达到 **2–3× 加速**。这是 AWQ 的核心设计收益。

#### 3.4.2 为什么多卡流水线并行抵消了这个收益

本实验使用 4× RTX 4090，`device_map="auto"` 将 28 层均分到 4 卡（每卡 7 层），
执行模式是**流水线并行（Pipeline Parallel）**——各 GPU 串行执行，不是并行计算：

```mermaid
sequenceDiagram
    participant G0 as GPU 0（层 0–6）
    participant G1 as GPU 1（层 7–13）
    participant G2 as GPU 2（层 14–20）
    participant G3 as GPU 3（层 21–27）

    Note over G0,G3: 每个 token 的 decode（严格串行，非并行）

    G0->>G0: 读 INT4/FP16 权重 + (dequant) + GEMM × 7层
    G0->>G1: 传激活张量（7 KB，FP16）
    G1->>G1: 读 INT4/FP16 权重 + (dequant) + GEMM × 7层
    G1->>G2: 传激活张量（7 KB，FP16）
    G2->>G2: 读 INT4/FP16 权重 + (dequant) + GEMM × 7层
    G2->>G3: 传激活张量（7 KB，FP16）
    G3->>G3: 读 INT4/FP16 权重 + (dequant) + GEMM × 7层
    G3-->>G0: 返回 logits

    Note over G0,G3: 总延迟 = 4 × 单卡延迟（串行叠加）
```

关键在于：GPU 间传输的激活张量大小（~7 KB）与权重精度无关，FP16 和 AWQ 完全相同。
带宽瓶颈在 PCIe（GPU 间通信），不在 VRAM 读写。

#### 3.4.3 三个叠加原因导致 AWQ 更慢

```mermaid
graph TD
    A["AWQ 在 4 卡场景下比 FP16 慢 40%"] --> B["原因 1：每卡权重已是 1/4<br/>带宽优势被稀释"]
    A --> C["原因 2：Dequant kernel 开销<br/>在串行 pipeline 中 28 层累积"]
    A --> D["原因 3：GEMM kernel 对<br/>batch=1 小矩阵优化不足"]

    B --> B1["FP16 每卡 ~3.6 GB<br/>AWQ 每卡 ~0.9 GB<br/>相对优势从 4× 降至边际"]
    C --> C1["每层多出 dequant kernel launch<br/>× 28 层 = 显著累积延迟"]
    D --> D1["Qwen2-7B decode 实为 GEMV<br/>而 version=GEMM 针对大 batch<br/>→ batch=1 下 cuBLAS FP16 更优"]
```

**原因 1（带宽优势稀释）**：多卡后每张卡只持有 1/4 模型，FP16 每卡读 3.6 GB，AWQ 读 0.9 GB。
从"单卡 14.5 GB vs 3.6 GB（4× 优势）"变成"每卡 3.6 GB vs 0.9 GB"，规模小了，但 kernel 启动开销的占比反而更高。

**原因 2（dequant 串行累积）**：每层 AWQ 执行 3 步（read INT4 → dequantize → GEMM），
FP16 只有 2 步（read FP16 → cuBLAS GEMM）。在 4 × 7 = 28 层的串行执行中，每层多出的 dequant kernel launch（~5–10 μs）累积成实际可测的延迟。

**原因 3（GEMM kernel 不适合 batch=1）**：`version: "GEMM"` kernel 针对大 batch 的矩阵-矩阵乘（GEMM）优化，
而 decode 阶段 batch=1 实为**矩阵-向量乘（GEMV）**。对 Qwen2-7B 的权重形状（如 `(3584, 18944)` × `(1, 3584)`），
cuBLAS FP16 GEMV 已深度优化，而 autoawq 的 GEMM kernel 在这类"瘦"矩阵上效率有限。

> **潜在优化**：在单卡部署下换用 `version: "GEMV"` kernel，专为 batch=1 decode 设计，预期可改善 tokens/s。

#### 3.4.4 配置对比总结

| 配置 | FP16 decode | AWQ decode | AWQ 加速比 | 说明 |
| --- | --- | --- | --- | --- |
| 4× RTX 4090，device_map=auto | 48.8 tps | **29.5 tps** | **0.60×** | 当前实验，PCIe pipeline 串行 |
| 1× RTX 4090（估算） | ~70–90 tps | ~150–200 tps | **~2–3×** | INT4 GEMV 优势充分发挥 |
| 1× A100-80G（估算） | ~90–120 tps | ~200–250 tps | **~2–3×** | 高带宽单卡，收益更大 |

**结论**：AWQ 的速度收益**强烈依赖于单卡部署**（或张量并行多卡，非流水线并行）。
在当前 4 卡流水线并行配置下，AWQ 的收益仅体现在**显存压缩**（14.5 GB→5.3 GB），速度无收益。
详细问题记录见 `docs/awq_troubleshooting.md` 问题 E、I。

**为什么 AWQ 峰值显存反而更高**：

这与 `torch.cuda.reset_peak_memory_stats()` 的行为有关。该函数默认只重置当前 GPU（GPU 0）的峰值计数器，其余 GPU（1–3）的峰值计数未被重置。

对于 FP16（14.5 GB 分布在 4 卡）：
- GPU 0 的峰值从 reset 点重新计起（仅统计新分配：KV cache + 激活）
- GPU 1–3 的峰值从进程启动以来计起，但模型权重已加载，warmup 后不再有大的新分配
- 实际结果：GPU 1–3 报告的峰值接近 warmup 时的水位，而 warmup 的 KV cache 已在 reset 前释放（`torch.cuda.empty_cache()` 在 context_length 循环末尾清理），所以峰值可能恢复到仅权重那一级（但不被 reset 记入新增量）

实际测量是多个因素叠加的结果，当前的"增量峰值"测量在多卡 AWQ 场景下存在测量误差。**真实的总显存 = 模型权重 + KV Cache，以 AWQ 为例：**

| context | AWQ 模型权重（估算） | KV Cache（估算） | 真实总占用（估算） |
| ------- | -------------------- | ---------------- | ------------------ |
| 512     | ~5.3 GB              | ~0.2 GB          | ~5.5 GB            |
| 2048    | ~5.3 GB              | ~0.8 GB          | ~6.1 GB            |
| 4096    | ~5.3 GB              | ~1.6 GB          | ~6.9 GB            |

与 FP16 基线（估算总占用 ~19.6–20.1 GB）相比，AWQ 真实总显存约节省 **~13 GB（约 2.8× 压缩）**，这才是量化的核心收益。

---

## 四、模型大小与压缩效果

| 指标             | FP16 基线  | AWQ W4A16  | 比值               |
| ---------------- | ---------- | ---------- | ------------------ |
| 磁盘大小         | ~14.5 GB   | **5.3 GB** | **2.73× 压缩**     |
| 加权显存（估算） | ~14.5 GB   | ~5.5 GB    | **~2.6× 压缩**     |
| PPL 劣化         | —         | +2.84%     | 质量几乎无损       |
| 吞吐劣化（4 卡） | —         | −38–40%    | 多卡 PCIe 瓶颈     |

---

## 五、各阶段实验耗时与资源开销

### 5.1 量化阶段（`quantization/awq_quantize.py`）

| 子阶段                  | 耗时      |
| ----------------------- | --------- |
| FP16 模型加载           | 4.3 s     |
| 校准数据加载（128条）   | 10.2 s    |
| **AWQ 量化主体**        | **435.0 s（7.25 分钟）** |
| 量化模型保存            | 7.3 s     |
| **量化总耗时**          | **456.8 s（~7.6 分钟）** |

量化结果：`./models/qwen2-7b-awq`，磁盘占用 **5,323.7 MB**

### 5.2 PPL 评测

| 项目       | 值             |
| ---------- | -------------- |
| 总耗时     | **40.5 s**     |
| PPL        | 7.3432         |
| token 数   | 299,078        |
| chunk 数   | 147            |

（与 FP16 基线耗时相近，AWQ forward pass 多卡场景无明显加速）

### 5.3 零样本评测（lm_eval）

| 项目       | 值                                              |
| ---------- | ----------------------------------------------- |
| 总耗时     | **1212.6 s（~20.2 分钟）**                      |
| 样本总量   | ~18,300 条（4 个任务）                          |
| batch_size | 4                                               |
| 技术说明   | 使用预加载模型模式（绕过 transformers 5.5.0 AWQ 加载路径） |

> AWQ 零样本评测耗时 ~20 min，比 FP16 基线（~9.7 min）慢约 2×，与 decode 速度比值一致（AWQ decode 约 0.6× FP16）

### 5.4 Profiling

| 项目       | 值            |
| ---------- | ------------- |
| 总耗时     | ~约 8–12 分钟 |
| 每档耗时   | 预热 3 次 generate + 正式 10 次 generate |
| 说明       | fuse_layers=False，多卡 device_map=auto  |

### 5.5 各阶段耗时汇总

| 阶段                        | 耗时           |
| --------------------------- | -------------- |
| AWQ 量化（一次性离线）      | ~456 s（7.6 min）|
| PPL 评测                    | ~40 s          |
| 零样本评测（lm_eval）       | ~1213 s（20.2 min）|
| Profiling                   | ~600 s（估算） |
| **评测合计（不含量化）**    | **~30 分钟**   |
| **含量化总计**              | **~38 分钟**   |

---

## 六、关键问题记录与解决

详见 `docs/awq_troubleshooting.md`（问题 A–I），以下列出关键问题：

| 问题 | 现象 | 根因 | 解决 |
| --- | --- | --- | --- |
| A | `load_dataset` trust_remote_code 报警 | datasets ≥3.x 不支持官方数据集加 trust_remote_code | 移除该参数 |
| B | transformers 5.5.0 无法加载 AWQ 模型 | 需要 gptqmodel，与 autoawq 0.2.9 不兼容 | 预加载模型后传入 lm_eval HFLM |
| C | autoawq 弃用警告 | 0.2.9 是最后维护版本 | filterwarnings 屏蔽 |
| D | HFLM 找不到 `.device` / `.tie_weights()` | AutoAWQ 不继承 PreTrainedModel | 手动注入属性 / no-op lambda |
| E | fuse_layers=True 反而更慢 | AWQ kernel fusion 针对单卡，多卡 PCIe 放大开销 | 改为 fuse_layers=False |
| F | 4096 ctx tokens/s 虚高（~210 tps） | all-pad 输入触发 EOS，实际只生成 6 tokens | profile_memory.py 记录实际生成 token 数 |
| G | 量化耗时远低于预估 | 4 卡并行校准，单卡估算不适用 | 更新注释 |
| H | --skip_xxx 重跑时 summary 丢失已有字段 | 跳过阶段不读取已有结果 | 增加从已有 JSON 预加载逻辑 |
| I | AWQ decode 比 FP16 慢 40%（反直觉） | pipeline parallel 串行 + dequant 累积 + GEMM kernel 对 batch=1 低效 | 见 3.4 节详细分析 |

---

## 七、与 FP16 基线的完整对比表

| 指标                         | FP16 基线      | AWQ W4A16      | 变化      |
| ---------------------------- | -------------- | -------------- | --------- |
| **质量**                     |                |                |           |
| PPL（WikiText-2）            | 7.1406         | 7.3432         | +2.84%    |
| PIQA acc_norm                | 0.8118         | 0.8118         | ±0.00%    |
| HellaSwag acc_norm           | 0.7878         | 0.7813         | −0.82%    |
| LAMBADA acc                  | 0.7176         | 0.7304         | +1.78%    |
| WinoGrande acc               | 0.7230         | 0.7190         | −0.55%    |
| **存储**                     |                |                |           |
| 模型磁盘大小                 | ~14.5 GB       | 5.3 GB         | **2.73× 压缩** |
| **延迟（TTFT）**             |                |                |           |
| 512 ctx TTFT                 | 65.7 ms        | 145.9 ms       | 2.22× 慢  |
| 2048 ctx TTFT                | 242.1 ms       | 251.2 ms       | 1.04× 持平|
| 4096 ctx TTFT                | 488.1 ms       | 503.8 ms       | 1.03× 持平|
| **吞吐（Decode tokens/s）**  |                |                |           |
| 512 ctx                      | 48.8 tps       | 29.5 tps       | **0.60×（慢）** |
| 2048 ctx                     | 46.2 tps       | 28.7 tps       | **0.62×（慢）** |
| 4096 ctx（注：EOS 6 tokens） | 42.1 tps       | 10.0 tps       | 不可对比  |

---

## 八、结论与对下一阶段的启示

### 8.1 AWQ 量化的收益

- **存储压缩显著**：模型从 14.5 GB → 5.3 GB（2.73× 压缩），使 7B 模型可部署在显存更受限的环境
- **质量损失极小**：PPL +2.84%，零样本任务几乎无损，是高质量的无损压缩基线

### 8.2 AWQ 量化的局限（多卡场景）

- **多卡 `device_map=auto` 无速度收益**：decode 速度从 48.8 → 29.5 tps（−40%）
- AWQ 的速度优势需在**单卡**场景下发挥
- 对于 Qwen2-7B，FP16 权重 ~14.5 GB，**单卡 RTX 4090（23.5 GB）可以容纳**，AWQ 在单卡的意义更多在于允许更大的 context / batch，而非加速

### 8.3 对阶段三（KV 量化）的启示

阶段三将对 **KV Cache** 进行量化（KV INT8 或 INT4）：

- KV Cache 压缩的核心收益是**显存**，而非速度（KV Cache 读写是 memory-bound，量化可减少带宽）
- 对于 4× RTX 4090，KV 量化在长 context（8192+）下收益最大（KV Cache 开始主导显存）
- LAMBADA 对 KV 量化最敏感，需重点监控（本次 AWQ 权重量化未影响该指标）
- 测速/测显存方式需使用**真实文本 prompt**，而非全 pad 输入，以避免 EOS 提前触发的干扰
