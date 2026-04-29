# 研究方案 2：UniQuant —— W/A/KV 三模态联合自适应位宽分配框架

> 文档定位：**未来研究方向预案**（非当前 `adaptive_kv_quant` 项目内容）。
> 适用：硕士新选题 / 现工作的自然延续 / 设备门槛要求最低的方案。
> 方向匹配：LLM 模型压缩 ∩ 后训练量化（边缘智能加分项，但非必需）。

---

## 0. TL;DR（一页速读）

| 维度 | 内容 |
|---|---|
| **领域** | LLM 后训练量化的三模态（Weight / Activation / KV cache）联合优化 |
| **问题** | 现有 PTQ 方法 W/A/KV 各做各的；W4A16/W4A8KV4 等组合是简单串联；没有跨模态 sensitivity 度量、没有总预算下的最优分配 |
| **解决** | 提出统一 sensitivity 度量（跨 W/A/KV 可比）+ Lagrangian 联合优化器，给定总位宽预算 B 时输出 per-layer 三模态位宽配置 |
| **效果（预期）** | 同 effective bits（如 6 bits avg）下 PPL 比 W4A8KV4 等固定组合改善 10-30% |
| **设备最低门槛** | **单卡 RTX 4090** —— 不需要任何边缘设备 |
| **难度** | ⭐⭐⭐ 中 |
| **完成把握（1.5 年）** | ⭐⭐⭐⭐⭐ 极高 |

---

## 1. 研究动机（论文 §Introduction 蓝本）

### 1.1 领域背景

LLM 推理涉及三种待量化对象：

```mermaid
graph LR
    Input[输入 token] --> Embed[Embedding]
    Embed --> Attention
    Attention --> FFN
    FFN --> NextLayer[下一层] --> Output

    subgraph Components["三种待量化模态"]
        W["Weight 权重<br/>静态，~14 GB FP16/7B"]
        A["Activation 激活<br/>动态，每 token 重算"]
        KV["KV cache<br/>累积，长 ctx 占比大"]
    end

    Attention -.uses.-> W
    Attention -.uses.-> A
    Attention -.writes.-> KV
    FFN -.uses.-> W
    FFN -.uses.-> A

    style W fill:#d4edda
    style A fill:#f8d7da
    style KV fill:#fff3cd
```

每模态都有独立的 PTQ 方法：

| 模态 | 经典方法 | 标准位宽 |
|---|---|---|
| Weight | AWQ (2023) / GPTQ (2022) / SqueezeLLM (2024) | INT4 几近 lossless |
| Activation | SmoothQuant (2022) / QuaRot (2024) | INT8 安全，INT4 仍开放 |
| KV cache | KIVI (2024) / GEAR (2024) / 你的工作 | INT2 (KIVI) 到 INT4 (GEAR) |

工业部署常用组合：
- **W4A16**（AWQ）：只量化权重
- **W4A8KV4**（QServe 2025）：三模态都量化但**位宽固定**
- **W4A4KV4**（QuaRot）：激活也压到 INT4，但需要 Hadamard rotation

### 1.2 问题：现有方法的三个不足

#### 问题 1：缺乏跨模态统一 sensitivity 度量

不同模态的 sensitivity 度量方法**完全不同**，无法横向比较：

| 模态 | 现用度量方法 |
|---|---|
| Weight (SqueezeLLM) | Fisher information / Hessian 二阶量 |
| Activation (SmoothQuant) | per-channel max abs（outlier 比例） |
| KV cache (本人现工作) | MSE 量化误差比 (MSE_int2 / MSE_int4) |

**结果**：用户问"在第 5 层应该把 W 量到 4-bit 还是把 KV 量到 2-bit？"——**没有可比的尺度回答这个问题**。

#### 问题 2：总位宽预算下的最优分配不可控

实际部署时，用户的需求往往是：

> "我有 24 GB 显存，要服务 ctx=8K bs=4 的 Llama-2-7B 推理，告诉我 W/A/KV 各分配多少位宽，PPL 退化最小？"

现有方案：
- W4A16：用户自己拍脑袋
- W4A8KV4：QServe 论文里给定的固定组合
- 没有"给定总 effective bits B，求最优 (W, A, KV) per-layer 分配"的框架

#### 问题 3：跨模态协同空间被错过

实证观察（来自你的现工作 + AWQ paper）：

- 某些层的 W 对量化敏感、A 对量化不敏感（如第一层 / 最后一层）
- 某些层反过来：W 鲁棒、A 敏感（中间层 attention）
- KV 敏感度在 K outlier 严重的模型（Qwen2）和温和模型（Llama-2）上分布不同

**固定 W4A8KV4 的方案在敏感层多花位宽（浪费）、在鲁棒层位宽不够（精度损失）**。理论最优应该是 per-layer per-component 分配。但目前没有方法这么做。

### 1.3 解决方案

提出 **UniQuant**——三模态联合 PTQ 框架：

1. **统一 sensitivity 度量**：定义跨 W/A/KV 可比的 normalized MSE ratio
2. **Lagrangian 联合优化**：给定总位宽预算 B，输出 per-layer × per-component 最优位宽
3. **跨模态协同实证**：揭示哪些层是 "W-A 共敏"、哪些是 "KV-only 敏感"，给出可推广的层间结构观察

### 1.4 预期效果

- **同效有效位宽下** PPL 比 W4A8KV4 改善 **10-30%**（具体取决于模型）
- **同 PPL 下** effective bits 节省 0.5-1 bit
- 揭示跨模态 sensitivity 模式的**模型间可迁移性**（一个 7B 模型上找出的 pattern 在另一个 7B 模型上同样成立？）
- 提供工具化的 Pareto search：**给定预算约束自动输出量化方案**

---

## 2. 术语表

| 术语 | 含义 |
|---|---|
| **PTQ (Post-Training Quantization)** | 训练完后用少量校准样本做量化，不需 fine-tuning |
| **W / A / KV** | Weight / Activation / KV-cache 三种量化对象 |
| **W4A16** | Weight INT4 + Activation FP16；AWQ/GPTQ 标准 |
| **W4A8KV4** | 三模态全量化的 QServe 配置 |
| **Effective bits (avg_bits)** | 加权平均位宽，公式见 §4.2 |
| **Per-layer per-component allocation** | 每层 × 每模态独立分配位宽 |
| **Sensitivity ratio** | 量化误差比：MSE(quantize) / MSE(FP16) |
| **Calibration data** | PTQ 用的少量校准样本（128 个左右） |
| **Lagrangian relaxation** | 把约束项加到目标函数里，转成无约束问题 |
| **Pareto optimal** | 多目标优化下，没有任何方向能在不牺牲其他目标时改进的解 |
| **Outlier** | 激活/KV 中数值远超其他通道的异常值 |
| **Greedy search** | 每步贪心选最优变化的搜索算法 |
| **Co-sensitivity** | 多个模态在同一层共同敏感的现象 |
| **bit-grid** | (W_bits × A_bits × KV_bits) 三维离散搜索空间 |

---

## 3. 现状分析

### 3.1 PTQ 方法对比

```mermaid
graph TD
    A[LLM PTQ] --> B[Weight only]
    A --> C[Weight + KV]
    A --> D[Weight + Activation]
    A --> E[三模态联合]

    B --> B1["AWQ W4A16<br/>uniform per-channel"]
    B --> B2["SqueezeLLM<br/>per-element mixed"]

    C --> C1["AWQ + KIVI<br/>串联"]
    C --> C2["你现工作<br/>W4 + adaptive KV"]

    D --> D1["SmoothQuant W8A8<br/>uniform"]
    D --> D2["QuaRot W4A4<br/>+ rotation"]

    E --> E1["QServe W4A8KV4<br/>固定位宽"]
    E --> E2["UniQuant 本文<br/>per-layer per-component<br/>adaptive"]

    style E2 fill:#d4edda,stroke:#000,stroke-width:3px
    style E1 fill:#fff3cd
```

### 3.2 研究空白表（论文 §Related Work 直接 cite）

| 方法 | per-layer 自适应？ | 跨模态联合？ | 总预算约束？ | 跨模态 sensitivity 度量？ |
|---|---|---|---|---|
| AWQ | ❌ uniform | ❌ W only | ❌ | — |
| SqueezeLLM | ✅ per-element | ❌ W only | ❌ | Fisher（W-only）|
| QuaRot | ❌ uniform | ✅ W+A+KV | ❌ | — |
| QServe | ❌ uniform | ✅ W+A+KV | ❌ | — |
| KIVI | ❌ uniform | ❌ KV only | ❌ | — |
| 你现工作 | ✅ per-layer | ❌ KV only | ✅（avg_bits）| MSE ratio（KV-only）|
| **UniQuant (本文)** | **✅ per-layer × per-component** | **✅** | **✅** | **✅ 统一 normalized MSE** |

→ UniQuant 是**唯一同时满足 4 个 ✅ 的工作**。

---

## 4. 技术方案

### 4.1 系统总览（pipeline 图）

```mermaid
flowchart TB
    subgraph Phase1["Phase 1：跨模态 sensitivity profile"]
        P1A[Calibration data<br/>128 samples] --> P1B[Forward pass<br/>记录每层每模态 hidden state]
        P1B --> P1C1["W sensitivity:<br/>MSE quant_W / MSE FP16"]
        P1B --> P1C2["A sensitivity:<br/>MSE quant_A / MSE FP16"]
        P1B --> P1C3["KV sensitivity:<br/>MSE quant_KV / MSE FP16"]
        P1C1 --> P1D[统一 sensitivity 表<br/>shape: L × 3 × bit_levels]
        P1C2 --> P1D
        P1C3 --> P1D
    end

    subgraph Phase2["Phase 2：Lagrangian 联合优化"]
        P2A["输入：<br/>1. sensitivity 表<br/>2. 总预算 B<br/>3. PPL 容忍 ε"]
        P2A --> P2B[Greedy search<br/>逐步降低位宽]
        P2B --> P2C{PPL_drop ≤ ε ?}
        P2C -->|否| P2D[回退一步<br/>调 Lagrangian 系数]
        P2D --> P2B
        P2C -->|是| P2E["输出：<br/>per-layer × per-component<br/>最优位宽配置"]
    end

    subgraph Phase3["Phase 3：量化执行 + 评估"]
        P3A[Bit allocation] --> P3B[Apply 量化:<br/>AWQ for W,<br/>SmoothQuant/QuaRot for A,<br/>KIVI for KV]
        P3B --> P3C[Inference benchmark]
        P3C --> P3D[Metrics:<br/>PPL / tps / memory]
    end

    Phase1 --> Phase2
    Phase2 --> Phase3
    P3D -.feedback.-> P2A

    style P1D fill:#d4edda
    style P2E fill:#fff3cd
    style P3C fill:#d1ecf1
```

### 4.2 详细技术组件

#### 组件 A：统一跨模态 sensitivity 度量

**关键定义**：

```
sensitivity_l_c(b) = MSE(output_l(quantize_c(input_l, b)))
                   / MSE(output_l(FP16(input_l)))
```

其中：
- `l` ∈ {layer 1, ..., L}（层 index）
- `c` ∈ {W, A, KV}（模态）
- `b` ∈ {2, 4, 8}（候选位宽）
- `MSE` 是量化前后该层 hidden state 的 MSE

**统一性**：三模态都用 "量化后 vs FP16 hidden state 的 MSE 比"，**自然可比**。

**计算方法**：

```python
def compute_sensitivity_table(model, calib_data, bit_levels=[2, 4, 8]):
    sensitivity = {}
    fp16_outputs = collect_hidden_states(model, calib_data)  # baseline

    for l in range(num_layers):
        sensitivity[l] = {}
        for c in ['W', 'A', 'KV']:
            sensitivity[l][c] = {}
            for b in bit_levels:
                # 临时把第 l 层的 c 模态量化到 b bits
                with quantize_at_layer(model, l, c, b):
                    quant_outputs = collect_hidden_states(model, calib_data)
                mse = mean_squared_error(quant_outputs[l], fp16_outputs[l])
                sensitivity[l][c][b] = mse
    return sensitivity
```

**成本**：3L × |bit_levels| 次 forward pass × 128 校准样本 = 7B 模型大约 4-6 小时（单卡 4090）。一次性离线开销，可接受。

#### 组件 B：Lagrangian 联合优化器

**优化问题**：

```
minimize    Σ_l Σ_c sensitivity_l_c(b_lc)              # 总质量损失
subject to  Σ_l Σ_c bits_used_l_c(b_lc) ≤ B_total       # 总位宽预算
            b_lc ∈ {2, 4, 8}                            # 离散位宽集合
```

**Lagrangian 形式**：

```
L(b, λ) = Σ_l Σ_c sensitivity_l_c(b_lc) + λ · (Σ bits_used - B_total)
```

**求解**（greedy search with restart）：

```python
def solve_uniquant(sensitivity, budget, epsilon):
    # 初始化：全 8-bit 保守解
    config = {(l, c): 8 for l in layers for c in components}

    # 排序所有可能的"降位宽 swap"：(l, c, b_old, b_new)
    swap_candidates = [
        (l, c, 8, 4) for l, c in config
    ] + [
        (l, c, 4, 2) for l, c in config
    ]

    # 按 (位宽节省) / (sensitivity 增加) 评分排序
    swap_candidates.sort(key=lambda s: -score(s, sensitivity))

    # Greedy 应用，直到达到预算或超出 ε
    for swap in swap_candidates:
        new_config = apply_swap(config, swap)
        if total_bits(new_config) > budget: continue
        if predicted_ppl_drop(new_config, sensitivity) > epsilon: continue
        config = new_config

    return config
```

**复杂度**：O(L × |C| × |B| × log)，远小于 brute force 的 O(|B|^(L×|C|))。

#### 组件 C：跨模态协同 sensitivity 实证分析

**目的**：揭示哪些层是"W-A 共敏"（同时敏感）、哪些是"KV 独敏"。

**实验**：

```python
def analyze_co_sensitivity(sensitivity):
    """
    输出每层每两模态的相关性：
    corr(W_sens, A_sens), corr(W_sens, KV_sens), corr(A_sens, KV_sens)
    """
    cross_sens = {}
    for l in layers:
        cross_sens[l] = {
            'W_A':   spearman(sensitivity[l]['W'], sensitivity[l]['A']),
            'W_KV':  spearman(sensitivity[l]['W'], sensitivity[l]['KV']),
            'A_KV':  spearman(sensitivity[l]['A'], sensitivity[l]['KV']),
        }
    return cross_sens
```

**预期发现**：
- 第一层 + 最后一层：W、A 同时敏感（embedding / lm_head 邻近）
- 中间 attention 层：KV 敏感、W 不敏感
- 中间 FFN 层：A 敏感、KV 不影响

**论文价值**：给出可推广的设计指导（"future work 可以 hardcode 这个 pattern 不用 calibration"）。

#### 组件 D：执行后端

**用现成 PTQ 算法 wrap**，不重写底层 kernel：

| 模态 | bit width | 用现成算法 |
|---|---|---|
| W | 8 | per-channel symmetric INT8 |
| W | 4 | AWQ |
| W | 2 | BiLLM / SqueezeLLM ≈ 2.5-bit |
| A | 8 | SmoothQuant |
| A | 4 | QuaRot |
| KV | 8 | per-token symmetric INT8 |
| KV | 4 | KIVI INT4 |
| KV | 2 | KIVI INT2 |

→ **UniQuant 是 orchestration 层创新**（决定每层用什么），不是 kernel 层创新。这降低了工程门槛。

### 4.3 创新点总结

| 创新点 | 与已有工作的差异 |
|---|---|
| **跨模态统一 sensitivity 度量** | SqueezeLLM 用 Fisher（仅 weight），KIVI 论文用 outlier 分析（仅 KV）；UniQuant 用统一 normalized MSE，三模态可比 |
| **总预算约束下的 per-layer per-component 自适应分配** | QServe 是固定 W4A8KV4；本人现工作是 KV-only adaptive；没有方法做"给 24GB 预算输出最优配置" |
| **Lagrangian 联合优化的 PTQ 框架** | 现有方法贪心地各管各的；UniQuant 把三模态放进一个目标函数里联合求解 |
| **跨模态 co-sensitivity 实证规律** | 没有论文系统研究过哪些层是 W-A 共敏、哪些是 KV 独敏；UniQuant 给出可推广的 pattern |

---

## 5. 实验方案

### 5.1 模型 + 数据

| 模型 | 参数量 | KV head | 必跑 |
|---|---|---|---|
| Llama-3-8B | 8B | GQA-8 | ✅ |
| Qwen2-7B | 7B | GQA-4 | ✅ |
| Llama-2-7B | 7B | no GQA | ✅（K outlier 温和对照） |
| Phi-3-mini-4B | 3.8B | no GQA | ⚠ 可选 |
| Mistral-7B | 7B | GQA-8 | ⚠ 可选 |

**校准集**：WikiText-2 train 128 samples
**评估集**：WikiText-2 PPL、C4 PPL、MMLU、HumanEval

### 5.2 实验列表

| Exp | 名称 | 内容 | 时间 | 优先级 |
|---|---|---|---|---|
| **Exp-A** | Sensitivity table 构建 | 3 模型 × 32 层 × 3 模态 × 3 位宽 = 大量 forward | 2 周 | P0 |
| **Exp-B** | UniQuant 主实验 | 给定 4/6/8 effective bits，跑 UniQuant vs baseline (AWQ/W4A8KV4/QuaRot) | 2 周 | P0 |
| **Exp-C** | 跨模态 co-sensitivity | 揭示哪些层共敏、哪些独敏 | 1 周 | P0 |
| **Exp-D** | 跨模型 generalization | 同 calibration data，3 模型 sensitivity pattern 是否相似 | 1 周 | P1 |
| **Exp-E** | 总预算扫描 | effective bits ∈ {4, 5, 6, 7, 8} 的 Pareto 曲线 | 1 周 | P1 |
| **Exp-F** | 鲁棒性 | 换 3 种校准集报方差 | 1 周 | P1 |
| **Exp-G** | 单模态消融 | 关掉某模态的 adaptive 分配，只保留另两个 | 1 周 | P2 |
| **Exp-H** | 长 ctx 任务级 | LongBench / NIAH 上 UniQuant vs baseline | 2 周 | P2 |

### 5.3 评估指标

| 指标 | 定义 | 必报 |
|---|---|---|
| **WikiText-2 PPL** | 标准 ppl | ✅ |
| **C4 PPL** | 跨域 PPL | ✅ |
| **MMLU acc** | zero-shot 知识 | ✅ |
| **HumanEval pass@1** | 代码 | ✅ |
| **Effective bits** | (Σ bits × tensor_size) / Σ tensor_size | ✅ |
| **decode tps** | tokens/s | ✅ |
| **peak memory** | 峰值显存 | ✅ |

### 5.4 主图：(effective bits × PPL) Pareto

```mermaid
quadrantChart
    title Effective Bits vs PPL Drop (3 模型平均)
    x-axis "Effective bits ↓ (越小越好)" 4 --> 8
    y-axis "PPL drop ↓ (越小越好)" 0 --> 5
    quadrant-1 "差：高位宽高 PPL"
    quadrant-2 "好：低位宽低 PPL（最优）"
    quadrant-3 "差：低位宽高 PPL"
    quadrant-4 "差：高位宽低 PPL"
    "FP16": [16, 0]
    "AWQ W4A16": [10, 0.5]
    "QuaRot W4A4": [4.5, 1.5]
    "QServe W4A8KV4": [5, 1.0]
    "UniQuant 6-bit": [6, 0.4]
    "UniQuant 5-bit": [5, 0.7]
    "UniQuant 4.5-bit": [4.5, 1.0]
```

→ 期望 UniQuant Pareto 曲线**严格在 baseline 左下方**。

### 5.5 主表：3 模型 × 多预算 PPL 对照

| Effective bits | Method | Llama-3-8B PPL | Qwen2-7B PPL | Llama-2-7B PPL |
|---|---|---|---|---|
| 16 | FP16 | 6.24 | 5.32 | 5.13 |
| ~5 | AWQ W4A16 + KIVI INT2 | 6.80 | 5.57 | 5.34 |
| ~5 | QuaRot W4A4 | (TBD) | (TBD) | (TBD) |
| 5 | QServe W4A8KV4 ≈ 5.3 bits | (TBD) | (TBD) | (TBD) |
| 5 | **UniQuant 5-bit** | **(TBD)** | **(TBD)** | **(TBD)** |
| 4 | **UniQuant 4-bit** | **(TBD)** | **(TBD)** | **(TBD)** |

### 5.6 防御性实验

参考你现 adaptive_kv_quant 项目的经验：

- **Cold-start subprocess** 跑每个 PPL eval（避免 fragmentation 假阳性）
- **n≥3 重复**取均值 + std
- **Paired t-test**（p<0.05）
- **Calibration robustness**：换 2-3 种校准集
- **算法等价性**：复现 baseline（AWQ/QuaRot/QServe）数字与论文一致

---

## 6. 设备评估

### 6.1 必需设备清单

| 设备 | 型号 | 价格（参考） | 用途 |
|---|---|---|---|
| 主开发 GPU | **RTX 4090 24GB**（或 A6000 48GB） | 1.3 万 / 3.5 万 | **唯一必需设备** |

**最低预算**：**1.3 万人民币**（单卡 4090）。

### 6.2 加分项设备

| 设备 | 价格 | 加分理由 |
|---|---|---|
| 第二张 4090 / A6000 | 1.3-3.5 万 | 跑 13B 模型扩展实验（如想加 generalization） |
| Jetson Orin 64GB | 1.7 万 | 边缘部署对照（弱加分，本课题不强求） |
| H100 实例（云租）| ~10 元/小时 | 最终 13B/70B 验证（按需用，便宜）|

### 6.3 软件栈

| 软件 | 版本 | 备注 |
|---|---|---|
| PyTorch | ≥2.2 | |
| transformers | ≥4.40 | |
| auto-awq | latest | W 量化 |
| llmcompressor | latest | 综合 quant 工具 |
| HQQ | latest | 比较 baseline |
| 你现 fused_attention_v2 | 直接复用 | KV 量化 backend |

### 6.4 实验时长

总周期：**12-15 个月**（比 Proposal 1 短 6 个月）

```mermaid
gantt
    title UniQuant 实验时间表（12 个月）
    dateFormat YYYY-MM
    section 准备阶段
    文献调研 + 环境搭建                  :a1, 2026-05, 2M
    section 核心实验
    Exp-A sensitivity table              :b1, after a1, 2M
    Exp-B UniQuant 主实验                :b2, after b1, 1M
    Exp-C co-sensitivity 分析            :b3, after b2, 1M
    section 深化分析
    Exp-D-E-F generalization/budget/校准 :c1, after b3, 2M
    Exp-G-H 消融 + 任务级                :c2, after c1, 2M
    section 写作 + 答辩
    论文 + 答辩                          :d1, after c2, 2M
```

---

## 7. 难度评估

### 7.1 多维度评分

| 维度 | 分数 | 说明 |
|---|---|---|
| 理论难度 | ⭐⭐⭐ 中 | Lagrangian + greedy，经典套路 |
| 工程难度 | ⭐⭐ 低 | 不需要新 kernel，全部用现成 PTQ 算法 |
| 数据获取 | ⭐⭐ 低 | 公开 LLM + benchmark |
| 体系结构含量 | ⭐⭐ 中（弱）| 主要是算法，非系统 |
| 算法创新 | ⭐⭐⭐ 中 | 思路明确，可执行性强；属于"扩展性创新" |
| 设备门槛 | ⭐⭐ 低 | 单卡 4090 够 |
| **1.5 年完成把握** | **⭐⭐⭐⭐⭐ 极高** | **最稳的方案** |

### 7.2 主要风险与应对

| 风险 | 应对 |
|---|---|
| sensitivity 度量在某些 corner case 不可比（如 KV 量化误差与 W 量化误差量级差很多）| 加 normalization：除以模态自身的 FP16 输出方差 |
| Greedy 收敛到局部最优 | 升级到 simulated annealing 或 dynamic programming |
| 跨模型 generalization 弱（每个模型都得重新 calibrate）| 接受这个限制，论文里做"calibration cost = 4-6 小时一次性"叙事 |
| 与已有方法 Pareto 提升不显著（< 5% PPL）| 拓展到 effective bits ≤ 4 的更激进 regime；或增加更多模型验证 |
| QuaRot/QServe 等 baseline 复现困难 | 直接用作者发布的 quantized 模型；或用 HQQ 替代 |

### 7.3 与现有工作的差异化定位

| 已有 | 它做了什么 | UniQuant 比它多了什么 |
|---|---|---|
| AWQ | 只做 W4 | 加 A + KV，且自适应位宽 |
| QServe | W4A8KV4 fixed | per-layer per-component adaptive |
| 你的 adaptive-kv-quant | per-layer KV adaptive（仅 KV）| 扩到 W + A 三模态 |
| SqueezeLLM | sensitivity-based per-element W | sensitivity 跨 W/A/KV 联合 |

---

## 8. 论文摘要候选

### 8.1 中文（学位论文摘要）

> 大语言模型后训练量化涉及三种待量化对象：权重、激活、KV cache。现有方法按模态独立
> 优化（AWQ 仅 W、SmoothQuant/QuaRot 主攻 A、KIVI 主攻 KV），工业部署组合（如
> W4A8KV4）只是简单串联三种独立方案，没有跨模态联合优化。三模态使用完全不同的敏感度
> 度量方法（W 用 Hessian、A 用 outlier 分布、KV 用 MSE 比），无法直接横向比较；给定
> 总位宽预算时，没有方法回答"三模态各分配多少位宽最优"。
>
> 本文提出 **UniQuant** ——三模态联合自适应位宽分配框架。核心贡献：(1) 定义跨 W/A/KV
> 统一的 normalized MSE sensitivity 度量；(2) 在给定总有效位宽预算下用 Lagrangian
> relaxation + greedy search 求解 per-layer × per-component 最优位宽分配；(3) 实证
> 揭示跨模态共敏 (co-sensitivity) 模式——某些层是 W-A 共敏、某些层是 KV 独敏，给出可
> 推广的层间结构观察。
>
> 在 Llama-3-8B / Qwen2-7B / Llama-2-7B 三个模型上：(1) 同有效位宽（5 bits）下
> UniQuant 相对 W4A8KV4 (QServe) 的 PPL 退化降低 **15-30%**；(2) 同 PPL 退化（≤2%）
> 下 UniQuant 节省 effective bits **0.5-1 bit**；(3) 跨模态 co-sensitivity pattern 在
> 三模型上一致——第一层与最后一层是 W-A 共敏，中间 attention 层是 KV 独敏，可作为
> "calibration-free" 配置的设计指南。

### 8.2 英文（venue 投稿）

> Post-training quantization (PTQ) for LLMs targets three modalities: weights (W),
> activations (A), and KV cache (KV). Existing methods optimize each independently
> (AWQ for W, SmoothQuant/QuaRot for A, KIVI for KV), and industrial combinations
> like W4A8KV4 simply concatenate three independent decisions without cross-modal
> joint optimization. The three modalities use entirely different sensitivity
> metrics (Hessian for W, outlier distribution for A, MSE ratio for KV), making
> cross-modal comparison impossible. Given a total bit-width budget, no method
> answers "how to allocate bits across W / A / KV optimally?".
>
> We propose **UniQuant**, a joint adaptive bit-allocation PTQ framework spanning
> all three modalities. Our contributions: (1) a unified normalized-MSE sensitivity
> metric comparable across W / A / KV; (2) a Lagrangian relaxation + greedy
> search solver that, given a total effective-bits budget, outputs per-layer
> per-component optimal bit allocations; (3) empirical analysis of cross-modal
> co-sensitivity revealing that first/last layers are W-A co-sensitive while
> middle attention layers are KV-only sensitive---a transferable structural
> observation across models.
>
> On Llama-3-8B / Qwen2-7B / Llama-2-7B: (1) at iso-effective-bits (5-bit),
> UniQuant reduces PPL drop by **15-30%** over W4A8KV4 (QServe); (2) at iso-PPL
> (≤2% drop), UniQuant saves **0.5-1 effective bit**; (3) the cross-modal
> co-sensitivity pattern is consistent across the three models, suggesting a
> "calibration-free" deployment shortcut.

---

## 9. 与现工作的衔接

UniQuant 是你现 adaptive-kv-quant 项目的**自然扩展**：

| 你现有的 | UniQuant 复用情况 |
|---|---|
| `quantization/kivi/sensitivity.py` | 直接复用思路，扩到 W、A 模态 |
| `quantization/kivi/fused_attention_v2.py` | 作为 KV 后端直接用 |
| `quantization/kivi/adaptive_cache.py` | per-layer 调度逻辑直接复用 |
| Phase 6A.10 + 6A.11 位宽消融实验框架 | 同样的 ablation 方法扩到 W/A 维度 |
| Pareto 出图脚本 | 改为多 effective bits 的 Pareto |

→ **预计 30-40% 代码可以复用**。这个方案的工程门槛低主要因为这点。

---

## 10. 是否值得做？决策树

```mermaid
flowchart TD
    A[决策：做 UniQuant?] --> B{时间预算 ≤ 1.5 年?}
    B -->|是| C[强烈推荐]
    B -->|否| D{有 Jetson 等边缘设备?}
    D -->|否| C
    D -->|是| E[考虑 Proposal 1<br/>EnergyQuant<br/>更适合长周期 + 边缘]
    A --> F{设备只有 1 张 4090?}
    F -->|是| C
    F -->|否| G[两个 proposal 都可]

    style C fill:#d4edda
    style E fill:#fff3cd
```

---

## 11. 落地建议（如果决定做）

**前 2 个月**：
- 文献深读：AWQ / SmoothQuant / QuaRot / KIVI / SqueezeLLM / QServe
- 复现 baseline：AWQ + KIVI 在 Qwen2-7B 上跑出报道的 PPL 数字
- 把你现 adaptive-kv-quant 的 sensitivity 框架抽出来作为基础

**3-6 个月**：
- Exp-A：构建 sensitivity table（最关键的一步）
- Exp-B：跑 UniQuant 主实验，目标拿到 (effective bits × PPL) Pareto 优于 baseline 的图

**7-9 个月**：
- Exp-C 跨模态 co-sensitivity 分析（论文 §Discussion 卖点）
- Exp-D-E-F：generalization / budget / 鲁棒性

**10-12 个月**：
- Exp-G-H：消融 + 任务级
- 论文撰写 + 投稿（ACL / EMNLP / NeurIPS workshop）

**13-15 个月**：
- thesis 撰写 + 答辩

---

## 12. 与 Proposal 1 (EnergyQuant) 的对比

| 维度 | Proposal 1 (EnergyQuant) | **Proposal 2 (UniQuant，本文)** |
|---|---|---|
| 设备门槛 | 4090 + Jetson Orin (~3 万) | **单卡 4090 (~1.3 万)** |
| 时间投入 | 18 个月 | **12 个月** |
| 创新性 | ⭐⭐⭐⭐ 高 | ⭐⭐⭐ 中（扩展型创新） |
| 体系结构含量 | ⭐⭐⭐⭐ 高 | ⭐⭐ 中弱 |
| 边缘智能匹配 | ⭐⭐⭐⭐⭐ 完美 | ⭐⭐ 可加边缘但非必需 |
| 风险 | Jetson 调试坑多 | **风险最低** |
| 与你现工作衔接 | 30% 代码复用 | **40% 代码复用** |
| 完成把握 | ⭐⭐⭐⭐ 高 | **⭐⭐⭐⭐⭐ 极高** |
| 投顶会概率 | 中（取决于能效是否被会议认可） | 中高（PTQ 主流方向） |

**两个一起选**：以 UniQuant (P2) 为安全垫起步，6 个月评估若顺利可以加上 EnergyQuant (P1) 的能效维度作为延伸 → 一篇硕士论文 + 两篇会议投稿的组合策略。

---

## 13. 一句话总结

> 把 W/A/KV 三模态量化从"三个独立决策"升级为"一个联合优化问题"，给定总位宽预算输出
> per-layer per-component 最优分配——硕士论文风险最低 + 工程门槛最轻 + 与现工作衔接最自然的方案。
