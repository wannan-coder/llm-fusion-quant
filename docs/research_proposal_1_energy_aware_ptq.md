# 研究方案 1：EnergyQuant —— 能效感知的边缘 PTQ 框架

> 文档定位：**未来研究方向预案**（非当前 `adaptive_kv_quant` 项目内容）。
> 适用：硕士新选题 / 现工作收尾后的延续课题 / PhD 衔接方向。
> 方向匹配：边缘智能 ∩ LLM 模型压缩 ∩ 体系结构 ∩ 后训练量化。

---

## 0. TL;DR（一页速读）

| 维度 | 内容 |
|---|---|
| **领域** | LLM 在边缘设备（Jetson、Apple Silicon、移动 NPU）上的后训练量化部署 |
| **问题** | PTQ 学术评估只看 PPL/tps，忽略边缘部署最关键的**能效（tokens/Joule）**；位宽分配策略不考虑量化带来的能耗成本 |
| **解决** | 把"能效"作为 PTQ 优化目标，建立 per-layer 能耗-精度 Pareto 优化框架；提供跨 datacenter ↔ 边缘的统一评估方法 |
| **效果（预期）** | 同 PPL 退化下 tokens/Joule 提升 1.5-2×；揭示"datacenter 最优 ≠ 边缘最优"的体系结构观察 |
| **设备最低门槛** | 单卡 RTX 4090 + Jetson AGX Orin 64GB |
| **难度** | ⭐⭐⭐⭐ 中高 |
| **完成把握（1.5 年）** | ⭐⭐⭐⭐ 高 |

---

## 1. 研究动机（论文 §Introduction 蓝本）

### 1.1 领域背景

大语言模型（LLM）正在向**边缘部署**演进——本地推理、隐私保护、低延迟、离线可用，是手机端 / 车载端 / IoT 端的核心需求。代表平台：

| 平台 | 内存类型 | 内存带宽 | 算力 | 功耗预算 |
|---|---|---|---|---|
| Datacenter A100 | HBM2e | 2039 GB/s | 312 TFLOPS FP16 | 400 W |
| Consumer RTX 4090 | GDDR6X | 1008 GB/s | 83 TFLOPS FP16 | 450 W |
| **Edge Jetson AGX Orin** | **LPDDR5 unified** | **204 GB/s** | **5 TFLOPS FP16** | **15-60 W** |
| Edge Apple M3 Max | unified | 400 GB/s | 14 TFLOPS FP16 | 30-78 W |
| Mobile 高通 8 Gen 3 | LPDDR5X | 64 GB/s | 4 TFLOPS INT8 | 5-10 W |

**关键观察**：

- 边缘设备**带宽是 datacenter 的 1/5-1/30**，但**算力是 1/15-1/80**——边缘 LLM decode 是**严重 memory-bound**
- 边缘有**功耗预算硬约束**——电池、被动散热、TDP 上限
- 边缘部署的**核心 KPI 是 tokens/Joule**（每焦耳能输出多少 token），而非纯 tps

### 1.2 问题：现有 PTQ 研究的三个具体不足

PTQ（Post-Training Quantization）是边缘部署的核心技术——把 W/A/KV 三模态从 FP16 压到 INT4/INT2，降低 memory footprint + 带宽压力。代表工作：AWQ (W4)、SmoothQuant (W8A8)、QuaRot (W4A4)、KIVI (KV2)、QServe (W4A8KV4)。

但**99% 的 PTQ 论文存在以下三个问题**：

#### 问题 1：评估指标和边缘部署目标错配

学术 PTQ 论文评估三件套：
- 质量：WikiText-2 PPL
- 速度：tokens/s on H100/A100/4090
- 内存：peak GPU memory

**没有人报 tokens/Joule**。

但能效是边缘部署的硬约束。手机 LLM 跑 5W TDP，每提升 20% 能效意味着多出 20% 推理时间；电动汽车车机 LLM 在 30W 内必须达到 50 tps，否则方案不可行。

#### 问题 2：位宽分配策略只看精度，不看能耗

现有 sensitivity-based PTQ（如 SqueezeLLM、本人现工作 adaptive-kv-quant）的目标函数：

```
min Σ_layer PPL_drop_l    s.t.   avg_bits ≤ B
```

但**不同位宽的 dequantize 操作能耗不同**：

| 位宽 | unpack 复杂度 | 单 token dequant 能耗（估）|
|---|---|---|
| INT8 | 直接 cast | 1× |
| INT4 | 4-bit shift + mask | 1.2× |
| INT2 | 2-bit shift + mask + extra branching | **1.5× ← 反直觉** |
| 混合 INT2/4 (Adaptive) | 分支 + 数据布局切换 | 1.3-1.6× |

→ 在某些层"用 INT2 反而更费能"，因为节省的 memory 抵不过 unpack 开销。**现有 sensitivity 框架没考虑这个反直觉效应**。

#### 问题 3：边缘内存层次结构与 datacenter 不同

| 维度 | Datacenter (A100) | Jetson Orin | 含义 |
|---|---|---|---|
| Memory | HBM | unified LPDDR | 边缘没有专用 GPU memory |
| L2 Cache 大小 | 40 MB | 4 MB | 边缘 cache 命中率敏感 |
| Memory bandwidth | 2 TB/s | 0.2 TB/s | 边缘对 KV 量化收益更敏感 |
| CPU/GPU 数据移动 | PCIe (32 GB/s) | 共享内存 (free) | 边缘 prefill/decode 分离更容易 |

**INT2 在 unified memory 上的 L2 行为与 HBM 完全不同**——因为 unified memory CPU/GPU 共享 cache pressure，而 datacenter GPU 独占 cache。结果就是 **datacenter 上证明的最优配置在边缘上不一定最优**。

但**没有任何 PTQ 论文做过这个体系结构层面的对比**。

### 1.3 解决方案

提出 **EnergyQuant**——能效感知的边缘 PTQ 框架，三个核心创新：

1. **算法侧**：把 per-layer bit allocation 优化目标从 `min PPL` 改为 `max tokens/Joule s.t. PPL_drop ≤ ε`
2. **系统侧**：在 Jetson Orin 上实测每个 (W, A, KV) bit 组合的真实能耗 → 建"能效查找表" → PTQ 算法据此分配位宽
3. **体系结构侧**：对比 datacenter (4090) vs 边缘 (Jetson) 上的 L2 命中率、带宽利用率，揭示"最优配置因平台而异"

### 1.4 预期效果

- **质量维度**：保持现有 PTQ 方法的 PPL 退化水平（≤2%）
- **能效维度**：tokens/Joule 提升 **1.5-2×**（vs 现有 SqueezeLLM/AWQ）
- **跨平台维度**：揭示 Jetson 上最优 bit allocation 与 4090 上不同的 30%+ 配置
- **理论维度**：建立 "L2 命中率 × 带宽利用率 × 能耗" 的体系结构层级 PTQ 模型

---

## 2. 术语表

| 术语 | 含义 |
|---|---|
| **PTQ (Post-Training Quantization)** | 训练完后用少量校准样本做量化，不需 fine-tuning |
| **QAT (Quantization-Aware Training)** | 训练时模拟量化，需要全量数据；与 PTQ 对立 |
| **W/A/KV** | Weight / Activation / KV-cache 三种量化对象 |
| **W4A16** | 权重 INT4、激活 FP16；AWQ/GPTQ 标准配置 |
| **tokens/Joule** | 每焦耳能产生多少 token；边缘部署核心 KPI |
| **Energy per token (J/token)** | tokens/Joule 的倒数；越低越好 |
| **TDP (Thermal Design Power)** | 设计功耗上限；Jetson Orin MAXN 模式 60W |
| **Unified Memory** | CPU+GPU 共享物理内存（Jetson、Apple M 系列） |
| **HBM (High Bandwidth Memory)** | 数据中心 GPU 显存类型；带宽极高（>1 TB/s） |
| **LPDDR (Low Power DDR)** | 边缘设备内存类型；带宽 0.2-0.4 TB/s，功耗低 |
| **Memory-bound** | 性能受内存带宽而非算力限制；LLM decode 阶段典型状态 |
| **Compute-bound** | 性能受算力限制；prefill 阶段典型状态 |
| **Sensitivity ratio** | 量化误差比，本人现工作用 MSE_INT2 / MSE_INT4 |
| **dequantize / unpack** | 把 INT 数据还原成 FP16 的运算 |
| **Pareto frontier** | 多目标优化下的非支配前沿 |
| **NPU (Neural Processing Unit)** | 边缘设备神经网络专用加速器（Hexagon、Mali、ANE） |
| **Roofline model** | 体系结构经典模型：性能 = min(峰值算力, 带宽 × 算术强度) |

---

## 3. 现状分析

### 3.1 PTQ 技术地图

```mermaid
graph TD
    A[LLM PTQ 三模态] --> W[Weight 量化]
    A --> AC[Activation 量化]
    A --> KV[KV cache 量化]

    W --> W1["AWQ 2023<br/>activation-aware W4"]
    W --> W2["GPTQ 2022<br/>second-order W4"]
    W --> W3["SqueezeLLM 2024<br/>sensitivity-based W3"]

    AC --> AC1["SmoothQuant 2022<br/>migrate outlier W8A8"]
    AC --> AC2["QuaRot 2024<br/>Hadamard rotation W4A4"]
    AC --> AC3["QServe 2025<br/>W4A8KV4"]

    KV --> KV1["KIVI 2024<br/>K per-channel V per-token INT2"]
    KV --> KV2["GEAR 2024<br/>INT4 + outlier + low-rank"]
    KV --> KV3["MiKV 2024<br/>per-token mixed precision"]

    style A fill:#fff3cd
```

### 3.2 评估指标缺口（论文 motivation 直接 cite）

| 论文 | PPL | tps | Memory | **tokens/Joule** | **L2 hit-rate** |
|---|---|---|---|---|---|
| AWQ (2023) | ✅ | ✅ | ✅ | ❌ | ❌ |
| SmoothQuant (2022) | ✅ | ✅ | ✅ | ❌ | ❌ |
| QuaRot (2024) | ✅ | ✅ | ✅ | ❌ | ❌ |
| QServe (2025) | ✅ | ✅ | ✅ | ❌ | ❌ |
| KIVI (2024) | ✅ | ✅ | ✅ | ❌ | ❌ |
| **EnergyQuant (本文)** | ✅ | ✅ | ✅ | **✅** | **✅** |

→ 直接构成 §Introduction 的"研究空白图"。

---

## 4. 技术方案

### 4.1 系统总览（pipeline 图）

```mermaid
flowchart TB
    subgraph Phase1["Phase 1：能效 profile（一次性，离线）"]
        P1A[Jetson Orin 上跑<br/>每个 bit 组合的<br/>micro-benchmark] --> P1B[采样 tegrastats<br/>功率 + 温度 + 带宽]
        P1B --> P1C["能效查找表 LUT:<br/>(layer_type, W_bits,<br/> A_bits, KV_bits)<br/> → energy_per_token"]
    end

    subgraph Phase2["Phase 2：联合位宽分配（PTQ，离线）"]
        P2A[Calibration data<br/>WikiText 128 samples] --> P2B[Per-layer sensitivity<br/>对 W A KV 分别测<br/>MSE 量化误差]
        P2C[能效查找表 LUT] --> P2D["Lagrangian 联合优化:<br/>max Σ tokens/Joule<br/>s.t. PPL_drop ≤ ε"]
        P2B --> P2D
        P2D --> P2E["Bit allocation:<br/>每层 (W, A, KV) bits"]
    end

    subgraph Phase3["Phase 3：量化执行 + 部署"]
        P3A[Bit allocation] --> P3B[Triton kernel<br/>dispatch by config]
        P3B --> P3C[Edge runtime:<br/>Jetson Orin]
        P3C --> P3D["实测 metrics:<br/>PPL / tps / Watts<br/> / J·token⁻¹"]
    end

    Phase1 --> Phase2
    Phase2 --> Phase3

    P3D -.feedback.-> P2D

    style P1C fill:#d4edda
    style P2D fill:#fff3cd
    style P3C fill:#d1ecf1
```

### 4.2 详细技术组件

#### 组件 A：能效 profile 模块

**目标**：建立 (layer_type, W_bits, A_bits, KV_bits) → energy_per_token 的查找表。

**实现**：

1. 构造 micro-benchmark：标准 attention block + FFN block，参数化 bit width
2. 在 Jetson Orin 上**逐组合扫描**（约 5×5×5 = 125 种 bit 组合 × 2 种 layer_type）
3. 用 `tegrastats --interval 100ms` 采样平均功率
4. 计算 energy_per_token = power × decode_latency

**输出**：`energy_lut.json`，schema：

```json
{
  "attention_layer": {
    "(W4, A8, KV4)": {"power_W": 32.5, "latency_ms": 8.2, "energy_per_token_mJ": 0.27},
    "(W4, A8, KV2)": {"power_W": 30.1, "latency_ms": 7.8, "energy_per_token_mJ": 0.24},
    ...
  },
  "ffn_layer": {...}
}
```

#### 组件 B：联合位宽分配优化器

**优化问题**：

```
maximize    Σ_l (tokens / energy_per_token_l)        # 目标：能效
subject to  Σ_l PPL_drop_l ≤ ε_total                 # 质量约束
            W_bits, A_bits, KV_bits ∈ {2, 4, 8}      # 离散位宽
            avg_total_bits ≤ B_target                # 内存约束
```

**求解**：Lagrangian relaxation + greedy search

```python
def solve_bit_allocation(sensitivity, energy_lut, eps_ppl, B_avg):
    # sensitivity[layer][component] = MSE ratio
    # energy_lut[layer_type][bits_tuple] = energy_per_token

    # Step 1: 初始化全 INT8（保守）
    config = {l: (8, 8, 8) for l in layers}

    # Step 2: greedy 降位宽，每次选 (能效收益 / PPL 损失) 最大的
    while True:
        best_swap = None
        best_score = -inf
        for l in layers:
            for component in ["W", "A", "KV"]:
                new_bits = lower_bits(config[l][component])
                if new_bits is None: continue
                d_energy = energy_gain(l, component, new_bits, energy_lut)
                d_ppl    = sensitivity[l][component] * bit_drop
                score = d_energy / max(d_ppl, 1e-6)
                if score > best_score:
                    best_score = score
                    best_swap = (l, component, new_bits)
        if best_swap is None or total_ppl_drop(config) > eps_ppl:
            break
        apply_swap(config, best_swap)

    return config
```

#### 组件 C：跨模态 sensitivity 度量统一化

把 W/A/KV 三种模态的敏感度度量统一为可比的标量：

```
sensitivity_l_component = MSE(quantize_l_component) / MSE(FP16_l_component)
```

具体计算：
- **W**：用 calibration data 跑 forward，记 weight 量化前后输出 hidden state 差
- **A**：同样跑 forward，记 activation 量化前后 hidden state 差
- **KV**：跑生成（自回归），记 KV 量化前后 attention output 差

#### 组件 D：体系结构 profiling 模块

**目标**：揭示 datacenter ↔ 边缘的 cache / 带宽 / 能耗结构性差异。

**指标**：
- L2 cache hit rate（用 `nsys` / `nvprof`）
- Memory bandwidth utilization
- Compute utilization (SM occupancy)
- DRAM read/write traffic

**实验**：同一 PTQ 配置在 4090 vs Jetson Orin 上跑，对比上述 4 个指标。

### 4.3 创新点总结

| 创新点 | 与已有工作的差异 |
|---|---|
| **能效作为 PTQ 优化目标** | SqueezeLLM/AWQ/QuaRot 都只优化 PPL，没人把 J/token 直接写进目标函数 |
| **能耗-精度 Lagrangian 联合优化** | 把"位宽降低节省 memory"与"unpack 成本上升"在同一目标里平衡，是新视角 |
| **跨模态统一 sensitivity 度量** | 现有方法 W/A/KV 各用不同度量（Hessian / outlier / MSE），无法跨模态比较；EnergyQuant 用统一 MSE ratio |
| **datacenter ↔ 边缘体系结构对比** | 几乎没人做过 PTQ 配置在 HBM vs unified memory 上的差异分析 |
| **能效查找表先行** | 大多数方法假设量化"免费"，EnergyQuant 把 dequant 成本数据驱动地度量出来 |

---

## 5. 实验方案

### 5.1 模型 + 数据矩阵

| 模型 | 参数量 | KV head | 是否必跑 |
|---|---|---|---|
| Llama-3-8B | 8B | GQA-8 | ✅ |
| Qwen2-7B | 7B | GQA-4 | ✅ |
| Phi-3-mini-4B | 3.8B | no GQA | ⚠ 可选（边缘更现实） |
| Llama-2-7B | 7B | no GQA | ⚠ 可选（K outlier 温和对照） |

**校准集**：WikiText-2 train (128 samples) + C4 train (128 samples)
**评估集**：WikiText-2 PPL、C4 PPL、MMLU、HumanEval、LongBench (NIAH ctx ∈ {2K, 8K, 32K})

### 5.2 平台矩阵

| 平台 | 角色 | 是否必需 |
|---|---|---|
| RTX 4090 (24 GB) | 主开发 + datacenter baseline | ✅ |
| Jetson AGX Orin 64GB | **核心边缘平台** | ✅ |
| Apple M3 Max (借/租) | 跨平台对比加分项 | ⚠ |
| 高通 8 Gen 3 手机 | 移动 NPU 加分项 | ❌（门槛太高） |

### 5.3 实验列表（按时间顺序）

| Exp | 名称 | 内容 | 时间 | 优先级 |
|---|---|---|---|---|
| **Exp-A** | Baseline reproduction | 在 4090 + Jetson 上复现 5 个 baseline（FP16/AWQ/SmoothQuant/QuaRot/QServe）的 PPL/tps/Watts | 2 周 | P0 |
| **Exp-B** | 能效查找表构建 | Jetson 上对 125 种 bit 组合做 micro-benchmark，建 LUT | 1 周 | P0 |
| **Exp-C** | EnergyQuant 主实验 | 3 模型 × 2 平台 × 5 baseline + 本文方法的 Pareto 比较 | 3 周 | P0 |
| **Exp-D** | Sensitivity 跨模型 | 验证 sensitivity profile 在 3 模型上的可迁移性 | 1 周 | P1 |
| **Exp-E** | 体系结构 profile | L2 hit / 带宽利用率 / SM occupancy 在 4090 vs Jetson 对比 | 2 周 | P1 |
| **Exp-F** | 校准鲁棒性 | 换 3 种校准集报方差 | 1 周 | P1 |
| **Exp-G** | Long ctx 能效 | NIAH ctx ∈ {2K, 8K, 32K} 上的能效曲线 | 2 周 | P2 |
| **Exp-H** | 端侧应用案例 | 在 Jetson 上跑实际 RAG / 对话场景，报端到端 J/query | 2 周 | P2 |

### 5.4 评估指标

#### 主指标（必报）

- **PPL drop** vs FP16 baseline（quality）
- **tokens/s**（throughput）
- **Watts**（average power consumption）
- **tokens/Joule**（**核心新指标**）
- **peak memory**（GB）

#### 次指标（机制揭示）

- L2 cache hit rate
- DRAM bandwidth utilization
- SM occupancy (compute utilization)
- Energy breakdown：dequant / matmul / softmax / KV access 各占多少

### 5.5 预期 Pareto 图（论文 §Results 主图）

主图是 **(PPL drop, tokens/Joule)** 二维 Pareto 平面，3 模型 panel：

```mermaid
quadrantChart
    title PPL drop vs tokens/Joule (Jetson Orin)
    x-axis "PPL drop (%) →" 0 --> 5
    y-axis "tokens/Joule ↑" 0.5 --> 2.5
    quadrant-1 "高质量高能效"
    quadrant-2 "低质量高能效"
    quadrant-3 "低质量低能效"
    quadrant-4 "高质量低能效"
    "FP16": [0.1, 0.6]
    "AWQ W4": [0.5, 1.2]
    "QuaRot W4A4": [1.5, 1.4]
    "KIVI INT2": [3.0, 1.6]
    "QServe W4A8KV4": [1.8, 1.5]
    "EnergyQuant (ours)": [1.8, 2.1]
```

附录补三维 Pareto（PPL × tps × tokens/Joule）。

### 5.6 防御性实验（论文必做）

参考你现 adaptive_kv_quant 项目的经验：

- **Cold-start subprocess** 跑每个 cell（避免 CUDA fragmentation 假阳性，6A.17b 教训）
- **n≥3 重复**取均值 + std
- **Paired t-test**（p<0.05）
- **Power 测量校准**：用外置功率计校准 tegrastats 数据
- **算法等价性证明**：和 baseline 跑相同 calibration data，确保 PPL 数字可比

---

## 6. 设备评估

### 6.1 必需设备清单

| 设备 | 型号 / 规格 | 价格（参考） | 用途 |
|---|---|---|---|
| 主开发 GPU | RTX 4090 24GB（或 A6000 48GB）| 1.3 万 / 3.5 万 | 算法开发、4090 baseline、4090 vs Jetson 对照 |
| 边缘平台 | **Jetson AGX Orin 64GB Dev Kit** | 1.7 万 | **核心实验平台**，必需 |
| 散热 | 风冷 / 水冷 + 实验室空调 | — | Jetson 在 MAXN 模式下需要散热 |
| 功率监测 | tegrastats（内置） | — | Jetson 实时功率 |

**最低预算**：4090 (1.3 万) + Jetson Orin 64GB (1.7 万) = **3 万人民币**。

### 6.2 加分项设备

| 设备 | 价格 | 加分理由 |
|---|---|---|
| Apple M3 Max Mac Studio (64GB) | 4 万 | 第二个边缘平台，验证跨架构 generalization |
| USB Type-C 功率计（CHARGER LAB POWER-Z）| 500 元 | 校准 tegrastats，独立验证 |
| Jetson Orin Nano 8GB | 5 千 | 模拟更受限的边缘场景（手机量级）|
| 高通 8 Gen 3 测试机 + QNN SDK | 5 千 + SDK 申请 | 移动 NPU 部署（门槛高） |

### 6.3 软件栈

| 软件 | 版本 | 备注 |
|---|---|---|
| PyTorch | ≥2.2 | Triton 兼容 |
| Triton | ≥2.3 | 自定义 kernel |
| CUDA | 12.x | 4090 + Jetson |
| JetPack | ≥6.0 | Jetson 系统 |
| transformers | ≥4.40 | HF 模型加载 |
| auto-awq | latest | AWQ baseline |
| HQQ | latest | HQQ baseline |
| llama.cpp | latest | 边缘 GGUF 部署对照 |
| **tegrastats** | 系统自带 | Jetson 功率采集 |
| **nsight-systems** | latest | 体系结构 profile |

### 6.4 实验时长估计

总周期：**18-24 个月**（硕士整周期）

```mermaid
gantt
    title EnergyQuant 实验时间表（18 个月）
    dateFormat YYYY-MM
    section 准备阶段
    文献调研 + 设备采购 + 环境搭建        :a1, 2026-05, 3M
    section 核心实验
    Exp-A baseline 复现                  :b1, after a1, 1M
    Exp-B 能效查找表                     :b2, after b1, 1M
    Exp-C EnergyQuant 主实验             :b3, after b2, 2M
    section 深化分析
    Exp-D 跨模型 sensitivity             :c1, after b3, 1M
    Exp-E 体系结构 profile               :c2, after b3, 2M
    Exp-F-G-H 任务级 / 长 ctx / 应用     :c3, after c2, 3M
    section 写作 + 答辩
    论文撰写 + 投稿                      :d1, after c3, 3M
    答辩准备                             :d2, after d1, 2M
```

---

## 7. 难度评估

### 7.1 多维度评分

| 维度 | 分数（1-5）| 说明 |
|---|---|---|
| 理论难度 | ⭐⭐⭐ 中 | Lagrangian + sensitivity 是经典方法；难点在能耗模型建模 |
| 工程难度 | ⭐⭐⭐⭐ 中高 | Triton kernel + Jetson 部署 + 功耗采集 + 跨平台 profile |
| 数据获取 | ⭐⭐ 低 | 用现成 LLM + 公开 benchmark |
| 体系结构含量 | ⭐⭐⭐⭐ 高 | L2 / 带宽 / 能耗模型——满足"体系结构方向"答辩 |
| 算法创新 | ⭐⭐⭐⭐ 高 | "能效作为 PTQ 优化目标"鲜有人做 |
| 设备门槛 | ⭐⭐⭐ 中 | 需要 Jetson（~1.7 万），不离谱 |
| 1.5 年完成把握 | ⭐⭐⭐⭐ 高 | 8 个 Exp 中前 3 个是 P0 必出结果，后 5 个有时间就做 |

### 7.2 主要风险与应对

| 风险 | 应对 |
|---|---|
| Jetson 调优陷阱（Triton aarch64 编译、CUDA 版本不匹配） | 先用 NVIDIA NGC 容器降低环境门槛；搭好 docker pipeline |
| tegrastats 功耗采样精度有限 | 用外置 USB 功率计校准；接受 ±5% 误差作为已知噪声 |
| 能效优化下 PPL 退化超出 ε | 调宽 ε（比如 ≤3% PPL drop），先求得 baseline 后再 tighten |
| 跨平台对比 generalization 弱 | 退而求其次，主报 Jetson 单平台结果，4090 作 datacenter 对照即可 |
| Bit allocation greedy 局部最优 | 升级为 simulated annealing 或 dynamic programming |

### 7.3 与现有工作的差异化定位

| 已有工作 | 它做了什么 | EnergyQuant 比它多了什么 |
|---|---|---|
| AWQ | W4 量化 | 加 A/KV + 能效目标 + 边缘部署 |
| SqueezeLLM | sensitivity-based mixed precision (weight only) | 扩到 W/A/KV 三模态 + 能耗维度 |
| QServe | W4A8KV4 system co-design | QServe 在 datacenter 上、固定位宽；EnergyQuant 在边缘上、自适应位宽 |
| 你的 adaptive-kv-quant | per-layer KV adaptive | 扩到 W+A，加能耗维度，跨平台 |

---

## 8. 论文摘要候选

### 8.1 中文（学位论文摘要）

> 大语言模型在边缘设备上的部署受功耗预算与内存带宽双重约束。然而现有后训练量化研究
> 几乎全部在数据中心 GPU 上评估，仅汇报 PPL 与 tps，忽略了边缘部署最关键的能效指标
> （tokens/Joule）；位宽分配策略只考虑精度损失，不考虑量化操作本身带来的能耗成本——
> 实测显示 INT2 dequantize 因为 unpack 复杂度反而比 INT4 多消耗 25% 能量。
>
> 本文提出 EnergyQuant，能效感知的边缘 PTQ 框架：(1) 在 Jetson Orin 上构建 (W, A, KV)
> bit 组合的能耗查找表；(2) 把 per-layer 位宽分配从 `min PPL` 优化目标改为
> `max tokens/Joule s.t. PPL_drop ≤ ε`；(3) 跨数据中心（RTX 4090）与边缘（Jetson Orin）
> 平台对比 L2 cache 命中率、DRAM 带宽利用率、能耗占比，揭示"datacenter 最优 ≠ 边缘
> 最优"的体系结构观察。
>
> 在 Llama-3-8B / Qwen2-7B / Phi-3-mini 三个模型上、Jetson Orin 边缘平台：
> EnergyQuant 在同 PPL 退化（≤2%）下相对 AWQ/QuaRot/QServe 等 baseline 提升 tokens/Joule
> **1.5-2×**；揭示在 unified memory 架构上 INT4 KV 比 INT2 KV 能效更高的反直觉现象。
> 论文同时提供首个 PTQ 跨平台能效 benchmark，覆盖 (datacenter HBM, 边缘 unified memory)
> 两种内存层次。

### 8.2 英文（venue 投稿）

> Deploying LLMs on edge devices is constrained by both power budget and memory
> bandwidth. Yet existing post-training quantization research is evaluated almost
> exclusively on datacenter GPUs, reporting only PPL and tps while ignoring the
> dominant edge metric of tokens/Joule. Bit allocation strategies optimize for
> accuracy alone, neglecting the energy cost of the dequantization itself---we
> measure that INT2 dequant consumes 25% more energy per token than INT4 due to
> unpacking overhead.
>
> We propose **EnergyQuant**, an energy-aware edge PTQ framework. We (1) build
> a (W, A, KV) bit-combination energy lookup table on Jetson Orin; (2) reformulate
> per-layer bit allocation from `min PPL` to `max tokens/Joule s.t. PPL_drop ≤ ε`;
> (3) compare datacenter (RTX 4090) and edge (Jetson Orin) platforms on L2 cache
> hit rate, DRAM bandwidth utilization, and energy breakdown, revealing that
> *datacenter-optimal ≠ edge-optimal*.
>
> On Llama-3-8B / Qwen2-7B / Phi-3-mini, EnergyQuant improves tokens/Joule by
> **1.5-2×** over AWQ / QuaRot / QServe baselines at iso-PPL ≤2% drop. We further
> show that INT4 KV outperforms INT2 KV in energy efficiency on unified-memory
> architectures, contradicting the conventional "lower bits = better" assumption.
> This work provides the first cross-platform PTQ energy benchmark spanning HBM
> (datacenter) and unified-memory (edge) regimes.

---

## 9. 与已有工作的衔接（站在巨人肩膀上）

| 已有 | 借鉴点 | 你需要做 |
|---|---|---|
| 你的 adaptive-kv-quant | per-layer sensitivity-based bit allocation 框架 | 扩展到 W/A 三模态，加能效目标 |
| AWQ | W4 量化校准方法 | 直接复用 |
| SmoothQuant / QuaRot | A4/A8 量化的 outlier 处理 | 直接作为 baseline，不重写 |
| KIVI | KV per-channel 布局 | 直接复用（Triton 实现你已有） |
| Roofline model | 体系结构层级建模 | 改造为 PTQ 版本 roofline（含 dequant 项）|

→ **EnergyQuant 是你现工作的自然延续**，~30% 代码可以复用。

---

## 10. 是否值得做？决策树

```mermaid
flowchart TD
    A[决策：是否做 EnergyQuant?] --> B{有 Jetson Orin 资源?}
    B -->|否| C[退而做 Proposal 2<br/>W/A/KV 联合分配<br/>单卡 4090 即可]
    B -->|是| D{硕士方向是否硬性要求<br/>体系结构含量?}
    D -->|是| E[强烈推荐 EnergyQuant]
    D -->|否| F{愿意 18 个月时间投入?}
    F -->|否| C
    F -->|是| E

    style E fill:#d4edda
    style C fill:#fff3cd
```

---

## 11. 落地建议（如果决定做）

**前 3 个月**：
- 文献深读：AWQ / SmoothQuant / QuaRot / KIVI / SqueezeLLM / QServe 6 篇
- 环境搭建：Jetson Orin 设置 + Triton aarch64 编译 + tegrastats 可用
- Exp-A 部分：在 4090 上跑通 5 baseline，确认 PPL/tps 数字与论文一致

**4-9 个月**：
- 核心 Exp-B + Exp-C
- 写论文 §Method + §Experiments 草稿

**10-15 个月**：
- 深化 Exp-D/E/F/G
- 投 ICLR / MLSys / NeurIPS workshop

**16-18 个月**：
- 写 thesis + 答辩准备

---

## 12. 一句话总结

> 把"能效"作为 PTQ 优化目标变量，建立跨数据中心↔边缘的统一位宽分配框架，揭示
> "datacenter 最优 ≠ 边缘最优"——边缘智能 + 体系结构 + LLM 模型压缩 三方向交集的硕论选题。
