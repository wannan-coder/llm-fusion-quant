# 相关工作

> 文档定位：论文 §第 2 章 相关工作的写作素材源 + 答辩 Q&A 弹药库。
> 写作策略：**避开"X 没人做"的研究空白叙事**——每个相关工作都按"它要解决的问题 → 它的设计选择 → 它的设计取舍 → 我们的工作如何与它互补/扩展"来组织。
> 顶层动机见 [`thesis_motivation.md`](thesis_motivation.md)。

---

## 0. 这份文档的角色

写论文 §Related Work 时直接用本文档 §2-§4 的方法对照 + §6 的答辩答案。文档结构对应论文章节：

```mermaid
graph LR
    A[相关工作分三类] --> B["§2 KV cache 量化的<br/>具体设计选择"]
    A --> C["§3 混合精度量化的<br/>设计原则借鉴"]
    A --> D["§4 工业部署相关方法"]
    B --> E["§5 本文方法在设计空间中的位置"]
    C --> E
    D --> E
    E --> F["§6 答辩 Q&A"]
    E --> G["§7 论文写作素材（英文）"]
```

**写作原则**：
1. 每个相关工作都先讲"它要解决什么问题"——给它应得的尊重
2. 然后讲"它的设计选择是什么"——理解它为什么这么做
3. 再讲"它的设计取舍带来什么具体局限"——用数字说话，不空泛指责
4. 最后讲"我们的工作如何与它互补"——是扩展/正交/不同 regime，不是"它没做我们做"

---

## 1. KV cache 量化方向的成熟度与设计空间

KV cache 量化在过去 2 年（2023-2025）从 INT4 起步，逐步推进到 INT2，目前进入 sub-3-bit + 自适应 + 工业集成的精细化阶段。代表工作的时间线：

```mermaid
timeline
    title KV cache 量化代表工作时间线
    2022 : ZeroQuant-V2 PTQ 基础
    2023 : SmoothQuant W8A8<br/>AWQ W4
    2024 Q1 : KIVI sub-3-bit layout : GEAR INT4 + outlier + low-rank
    2024 Q2 : MiKV per-token mixed : SqueezeLLM weight mixed
    2024 Q3 : QuaRot W4A4 + Hadamard
    2025 Q1 : QServe W4A8KV4 system : 本文 per-layer adaptive
```

KV cache 量化方法本质上是在**三个相互正交的设计维度**上做选择：

| 维度 | 极端 A | 极端 B |
|---|---|---|
| **位宽（bit width）** | INT2（极致压缩） | INT8（接近 lossless） |
| **粒度（granularity）** | 单一值（uniform） | per-layer / per-token / per-channel 自适应 |
| **布局（layout）** | per-token（V-style） | per-channel（K-style，KIVI 提出） |

每个相关工作都是这个 3 维空间里的一个具体选择，反映了不同的应用目标。下面分别讨论。

---

## 2. KV cache 量化方法

### 2.1 KIVI [Liu et al. ICML 2024]

**它要解决的问题**：sub-3-bit 区间（INT2）的 KV 量化在哪种 layout 下能稳定工作。

**它的设计选择**：通过实证发现 K cache 的离群值沿 channel 维度集中，提出 **K per-channel + V per-token + INT2 + r=128 residual** 的非对称量化布局。提供 CUDA kernel 与 Llama 系列的端到端推理代码。

**它的设计取舍**：
- **优势**：首次证明 INT2 KV 量化的可行性（PPL 退化 ≤5%）；为后续 sub-3-bit 方法奠定 layout 基础。
- **取舍**：所有层使用相同的 INT2 位宽——这是合理的初始设计，因为他们的目标是验证 layout 可行性，**位宽分配本身是正交问题**，留给后续工作探索。

**实证发现的局限**（来自我们的复现实验）：在 Qwen2-7B 上层间敏感度跨度可达 **27.76 倍**（最敏感层 K MSE 是最鲁棒层的 27.76 倍）。在 KIVI uniform INT2 下，少数关键层贡献了大部分 PPL 退化——其余层在 INT2 下完全鲁棒，没有进一步压榨空间。

**本文与 KIVI 的关系**：
- **采纳 KIVI 的 layout（K-per-channel + V-per-token + r=128）作为基础**。这一布局不修改、不替代——本文的算法贡献完全建立在 KIVI 之上。
- **扩展位宽分配维度**：为 sensitivity ratio 最大的 top-N 层升级到 INT4，其余维持 INT2，目标平均 2.5-bit。这是 KIVI 没有探索但与他们的工作天然互补的方向。
- **算法等价性证明**：本文的 Triton 实现与 KIVI Python reference 在 18 个对比 case 中量化误差差距 **≤ 0.01%**（详见 [`docs/phase6a15_kivi_equivalence_findings.md`](phase6a15_kivi_equivalence_findings.md)），保证基础层一致性。

---

### 2.2 GEAR [Kang et al. 2024]

**它要解决的问题**：在 INT4 区间做到接近 FP16 的 KV cache 重建质量。

**它的设计选择**：把 KV cache 分解为三部分相加——
1. INT4 quantized base（主体）
2. Sparse outlier matrix（捕获异常值）
3. Low-rank residual（捕获剩余误差）

通过这种"base + 校正"结构，在 INT4 下达到 PPL 退化 < 1%。

**它的设计取舍**：
- **优势**：在 4-bit regime 下质量极接近 FP16（< 1% PPL 退化）；适用于对质量极敏感的部署场景。
- **取舍**：runtime bookkeeping 开销大（要维护 sparse outlier + low-rank 结构）；位宽锁定在 INT4，**内存节省（4×）只有 INT2（8×）的一半**。

**两条路线的对比**：GEAR 与 KIVI/本文走的是不同设计点——

| 维度 | GEAR | KIVI / 本文 |
|---|---|---|
| 优化目标 | 4-bit 下质量上界 | sub-3-bit 下质量保底 |
| 内存节省 | 4× vs FP16 | 6.4× (Adaptive 2.5b) - 8× (INT2) |
| 适用场景 | 质量优先 | 内存优先 |
| 24 GB GPU 上 Llama-2 ctx=8192 bs=4 | KV ~4.3 GB（接近边界）| KV ~2.7 GB（舒适运行） |

**本文与 GEAR 的关系**：**目标 regime 不同**，是工具箱里互补的两个工具——
- 用户对 PPL 极敏感（如医疗、法律领域）→ 选 GEAR
- 用户对 memory 极敏感（如长 ctx、大 batch、消费级 GPU 部署）→ 选本文 Adaptive

论文 §第 7 章 §7.2 把"统一协议下与 GEAR 实证对比"列为 future work（需要相同的校准集、PPL 计算方式、量化算法实现，工程量较大）。

---

### 2.3 MiKV [Yang et al. 2024]

**它要解决的问题**：长上下文中并非所有 token 同等重要——少数关键 token（如指令、代码标识符）对推理结果影响极大。**能否为这些关键 token 多分配位宽？**

**它的设计选择**：在 runtime 用 attention score 作为 token 重要性指标，把 attention score 高的 token 保持 FP16、其余量化到 INT2。属于 **per-token 维度的混合精度**。

**它的设计取舍**：
- **优势**：能动态适配每个输入的不同重要性分布；attention score 是免费信号（推理过程中本来就要算）。
- **取舍**：runtime 决策开销（每生成一个 token 都要重新评估）；同模型同层假设——**层间差异未利用**。

**与本文的维度关系**：这是 KV 自适应量化的一个**完全正交维度**——

```mermaid
graph TB
    KV[KV cache 自适应量化的两个维度]
    KV --> Token["MiKV: per-token 自适应<br/>(用 attention score 选重要 token)"]
    KV --> Layer["本文: per-layer 自适应<br/>(用 sensitivity ratio 选重要 layer)"]

    Token --> Combined["组合方案:<br/>关键层 + 关键 token 双重保留"]
    Layer --> Combined

    style Combined fill:#d4edda
```

**本文与 MiKV 的关系**：**正交，可组合**。理论上可以做"关键层 INT4，关键 token 进一步保 FP16；非关键层 INT2，非关键 token 保 INT2"。这是论文 §第 7 章 §7.3 列出的 future work 方向之一。

---

## 3. 混合精度量化的相关原则

### 3.1 SqueezeLLM [Kim et al. 2024]

**它要解决的问题**：weight 量化中，**不同 weight 元素对量化的敏感度不同**——能否给最敏感的 element 保 FP16 / 高位宽，其余用极低位宽？

**它的设计选择**：基于 **Fisher information**（梯度二阶量）作为敏感度度量，结合 **dense + sparse 分解**——主体用 3-bit、少数关键 weights 保 FP16。

**它的设计取舍**：
- **优势**：weight 是静态的，可以在量化前一次性算出 Fisher info；分配精度高。
- **依赖**：需要 backward pass 计算 Fisher（比纯 forward 校准慢）。

**本文借鉴的设计原则**：sensitivity-based mixed precision 这一思路。**但不能直接搬到 KV cache** ——

| 维度 | SqueezeLLM (weight) | 本文 (KV cache) |
|---|---|---|
| 量化对象的性质 | 静态（训练完后固定） | 动态（activation-driven，每输入不同） |
| 适用度量 | Fisher（二阶 Hessian）可计算 | Hessian 基于 weight 不直接适用 |
| 我们采用的度量 | — | **MSE ratio = MSE_INT2 / MSE_INT4**（一阶近似，简单且对 KV 适用） |
| 校准开销 | backward pass | 仅 forward pass + 单层量化 |

**本文与 SqueezeLLM 的关系**：**继承设计原则（sensitivity-based mixed precision），针对不同对象（KV 而非 weight）选择适配的度量（MSE ratio 而非 Fisher）**。

---

### 3.2 ZeroQuant-V2 [Yao et al. 2023]

**它要解决的问题**：layer-wise 位宽分配如何选才最优。

**它的设计选择**：**layer-wise knowledge distillation (LKD)**——逐层蒸馏，每层尝试最低位宽，看蒸馏后是否能恢复质量。

**它的设计取舍**：
- **优势**：分配精度高（蒸馏直接驱动选择）。
- **代价**：需要训练（蒸馏），**不是 PTQ**；针对 weight 量化，不专门处理 KV 的 K outlier 这一具体问题。

**本文与 ZeroQuant-V2 的关系**：
- 同样关注 per-layer 位宽分配，但本文是 **post-training**（仅一次 forward 校准，不需训练）
- 校准开销：本文 ~几分钟（128 样本 × 32 层 × 2 bit_levels forward），ZeroQuant-V2 LKD 需数小时
- 本文针对 KV cache 的 K outlier 这一具体问题；ZeroQuant-V2 主要针对 weight

---

## 4. 工业部署相关方法

### 4.1 HQQ [Badri & Shaji 2024]

**它要解决的问题**：在 HuggingFace transformers 生态内提供通用的 INT2/INT4 量化接口，让用户无需写自定义 kernel 即可使用低位宽 KV cache。

**它的设计选择**：基于 half-quadratic optimization 找最优 scale/zero；通过 `axis` 参数提供两种分组策略：
- `axis=0`：跨 token 稀疏采样（步长 = numel/group_size）
- `axis=1`：沿 head_dim 连续分组（V-style）

**它的设计取舍**：
- **优势**：与 transformers Cache 接口完全集成，开发者可以零成本切换；支持任意位宽（INT2/3/4/8）。
- **取舍**：为了通用性，axis 维度有限（只有两种）——**KIVI 的 K-per-channel layout 在两种 axis 下都无法表达**（K 沿 channel 分组要求按 head_dim 维度的离散通道独立量化，不是 axis=0 的稀疏采样、也不是 axis=1 的连续分组）。

**实证后果**：在 Qwen2-7B 上：

| 配置 | PPL | 状态 |
|---|---|---|
| FP16 KV (baseline) | 5.32 | — |
| HQQ axis=0 INT2 | **2076** | 灾难性崩坏 |
| HQQ axis=1 INT2 | **50883** | 灾难性崩坏 |

这不是 HQQ 设计的过失——HQQ 没有声称要支持 KIVI layout，它的设计目标是通用接口。但实际部署的开发者要么接受崩坏的结果、要么放弃 transformers 切到 KIVI 自定义代码——**两个选项都不实用**。

**本文与 HQQ 的关系**：在 transformers Cache 接口下提供 **KIVI-equivalent** 的 Triton 实现——
- API 兼容：与 HQQ QuantizedCache 接口完全一致，开发者从 `QuantizedCache(quant_type="hqq")` 切换到 `Adaptive2.5bitCache(...)` 是一行改动
- 量化等价：与 KIVI Python reference 量化误差差距 ≤0.01%（详见 [`docs/phase6a15_kivi_equivalence_findings.md`](phase6a15_kivi_equivalence_findings.md)）
- 性能优势：在 Llama-2 ctx=8192 bs=4 极端场景下相对 HQQ 加速 **+86.8%**（虽然不是论文核心卖点，但作为生态填补的具体证据）

---

### 4.2 QServe [Lin et al. MLSys 2025]

**它要解决的问题**：在 LLM serving 的工业场景下，如何把 W/A/KV 三模态量化集成到一个 system co-designed 的 inference engine 里。

**它的设计选择**：**W4A8KV4 固定位宽组合** + per-channel scale + 自定义 CUDA kernel 链。该组合反映了三个工程取舍：
- W4：weight 量化已成熟（AWQ/GPTQ 路径）
- **A8 而非 A4**：A4 lossless 仍是开放问题（QuaRot 用 rotation 但开销大）
- KV4 而非 KV2：KV4 接近 lossless，避免 KV2 复杂的 layout（K-per-channel）问题

**它的设计取舍**：
- **优势**：工业级 throughput（kernel 链高度优化）；三模态量化的端到端方案。
- **取舍**：位宽固定不可调；**没有探索 per-layer 自适应**——这是合理的工程取舍（system co-design 要求位宽统一才能极致优化 kernel）。

**本文与 QServe 的关系**：**不同优化目标**——
- QServe 优化 throughput；位宽固定换 kernel 极致
- 本文优化 quality-memory 权衡；自适应换灵活性

QServe 风格的 W4A8KV4 与本文 KV-only adaptive 路径不冲突——可以把本文的 per-layer adaptive 思路推广到 W/A 维度，得到 W/A/KV 三模态联合自适应分配框架。这一方向已在 [`research_proposal_2_joint_wak_quant.md`](research_proposal_2_joint_wak_quant.md) 中规划为本工作的延续课题。

---

### 4.3 QuaRot [Ashkboos et al. NeurIPS 2024]

**它要解决的问题**：W4A4 量化中 activation outlier 怎么处理才不崩。

**它的设计选择**：**Hadamard rotation**——在 weight 与 activation 之间插入正交旋转矩阵，把 outlier 旋转分散到所有 channel，再量化。

**它的设计取舍**：
- **优势**：W4A4 lossless 量化的领先方案；不需要 sparse outlier 矩阵。
- **取舍**：runtime 多一次旋转 GEMM 开销；hidden_size 不是 2 的幂时需要 random Hadamard，复现门槛较高。

**本文与 QuaRot 的关系**：QuaRot 主要解决 **activation outlier**，本文主要解决 **KV layer-wise sensitivity**。两者在不同模态做不同维度的优化，**正交且可组合**——QuaRot 用 rotation 处理 A 的 outlier；本文用 sensitivity ratio 处理 KV 的 layer 重要性差异；理论上可以同时使用（W4 + QuaRot 处理 A4 + 本文处理 KV2.5）。

---

## 5. 本文方法在设计空间中的位置

不再用"我们独有 4 个 ✓"的对照表（那是研究空白叙事的副产品）。改用 **设计取舍表**——每个方法在它的优化目标下都是合理的，本文是在特定取舍下的一个新设计点：

| 方法 | 主要优化目标 | 核心设计取舍 | 适用场景 |
|---|---|---|---|
| KIVI | sub-3-bit 可行性 | 布局精确 vs 位宽统一 | 内存敏感的通用场景 |
| GEAR | 4-bit 接近无损 | 质量上界 vs 节省受限 | 质量敏感的高端部署 |
| MiKV | per-token 重要性 | 运行时灵活性 vs 静态简化 | 长 ctx attention 稀疏 |
| QuaRot | A4 outlier 处理 | rotation 开销 vs A4 可行 | A4 部署场景 |
| HQQ | transformers 内集成 | 通用接口 vs 布局灵活性 | 快速 PoC 与原型 |
| QServe | system 极致优化 | 位宽固定 vs throughput | 工业 serving 大规模部署 |
| ZeroQuant-V2 | layer-wise 蒸馏分配 | 分配精度 vs 训练成本 | 离线优化场景 |
| SqueezeLLM | weight sensitivity | Fisher 度量 vs 计算成本 | weight 量化精细分配 |
| **本文 (Adaptive 2.5b)** | **2-3 bit regime 内 quality recovery** | **per-layer 校准 vs 简单 uniform** | **质量与内存折中场景** |

**设计空间二维定位图**：

```mermaid
graph LR
    subgraph "(memory savings, quality preservation) 平面"
        FP16["FP16<br/>1× 节省<br/>100% quality"]
        AWQ["AWQ W4 only<br/>~4× weight 节省"]
        GEAR["GEAR INT4<br/>4× 节省<br/>~99% quality"]
        QServe["QServe W4A8KV4<br/>~5× 节省"]
        Adaptive["本文 Adaptive 2.5b<br/>~6.4× 节省<br/>~97% quality"]
        KIVI["KIVI INT2<br/>8× 节省<br/>~95% quality"]
    end

    style Adaptive fill:#d4edda,stroke:#000,stroke-width:3px
```

→ 本文在 (memory, quality) 平面上是 **GEAR INT4 与 KIVI INT2 之间的 Pareto 中间档**，提供了原本不存在的设计选择。

---

## 6. 实测数据（写论文 Table 时直接 cite）

> 注：所有数字基于本文在 Qwen2-7B / Llama-2-7B / Llama-3-8B 上的实测，校准集 WikiText-2 train 128 samples，评测集 WikiText-2 自回归 PPL with KV cache (n=20, prefix=1024, eval=128)。
> GEAR / MiKV / SqueezeLLM 数字来自他们论文，模型 / 协议不同，仅作量级参考。

### 6.1 Qwen2-7B WikiText-2 PPL

| 方法 | 平均 nbits | PPL | vs FP16 | 备注 |
|---|---|---|---|---|
| FP16 KV | 16 | 5.316 | — | upper bound |
| Fused INT4 v2（4-bit baseline） | 4 | 5.330 | +0.27% | 4-bit 几乎无损 |
| **本文 Adaptive 2.5-bit** | 2.5 | **5.450** | **+2.5%** | 本文方法 |
| KIVI uniform INT2（同布局，本文复现） | 2 | 5.567 | +4.7% | KIVI 默认配置 |
| HQQ axis=0 | 2 | 2076.32 | catastrophic | transformers 内置但崩 |
| HQQ axis=1 | 2 | 50883.36 | catastrophic | 同上 |

### 6.2 三模型 vs KIVI uniform INT2 改进

| Model | KIVI uniform INT2 PPL | **本文 Adaptive PPL** | 改进 |
|---|---|---|---|
| Qwen2-7B | 5.567 | **5.450** | **−2.1%** |
| Llama-2-7B | 5.338 | **5.311** | **−0.5%** |
| Llama-3-8B | 6.800 | **6.633** | **−2.5%** |

### 6.3 Pareto 严格支配数

在 4 个 (ctx, bs) 组合 × 3 模型 = 12 panel 中：

- **11 个 panel 上本文方法严格 Pareto 支配 KIVI uniform INT2**（同 throughput 下 PPL 更低）
- 剩余 1 panel（Llama-3-8B ctx=8192 bs=4）差距 < 0.5%，在 noise level 内

### 6.4 系统等价性（与 KIVI INT2 同 throughput）

bs=4 下 Adaptive vs INT2 的 throughput gap：±1%（3 模型一致）。

### 6.5 算法等价性（与 KIVI Python reference）

18 个对比 case 的量化误差差距：**≤ 0.01%**（详见 [`docs/phase6a15_kivi_equivalence_findings.md`](phase6a15_kivi_equivalence_findings.md)）。

### 6.6 工程级 throughput（vs HQQ）

Llama-2-7B ctx=8192 bs=4 极端场景下，本文 Triton 实现相对 HQQ Python +86.8%。

---

## 7. 答辩高频问答

### Q1：你这工作和 KIVI 区别是什么？是不是只是"加一层 adaptive"？

KIVI 的核心贡献是**证明 sub-3-bit KV 量化在某种 layout 下可行**——他们的设计目标是 layout 可行性。位宽分配是与 layout 正交的另一个维度，留给后续工作探索。

我的工作完全建立在 KIVI 之上：复用他们的 K-per-channel + V-per-token + r=128 residual layout 不动，扩展位宽分配维度。实测发现层间敏感度跨度 27.76×，所以为关键层升级 INT4 而其余层维持 INT2 是有意义的——3 模型上 PPL 改进 −2.1% / −0.5% / −2.5%。这不是颠覆性创新，是 KIVI 的自然延伸，但实证收益是真实的。

### Q2：MiKV 也叫 "mixed precision KV"，你和它有什么本质区别？

我们做的是不同维度的混合精度。MiKV 是 **per-token**（用 attention score 选重要 token），我做的是 **per-layer**（用 sensitivity ratio 选重要 layer）。两个维度正交，理论上可以组合——这是 future work 之一。

而且 MiKV 是 runtime 决策（每生成 token 都要算 attention），我的是 offline 校准（一次跑完离线就完事）。计算开销不同。

### Q3：为什么要自己写 Triton kernel？KIVI 不是有 CUDA kernel 吗？

KIVI 的 CUDA kernel 不集成到 transformers 生态。transformers 内置的 INT2 KV 选项是 HQQ，但 HQQ 在 Qwen2-7B 上 PPL 崩到 2076/50883——它的 axis 参数没有任何配置能表达 KIVI 的 K-per-channel 布局。这不是 HQQ 的 bug，是它的设计目标（通用接口）天然不支持这种特殊 layout。

所以工业开发者的处境是：要么接受崩坏的 HQQ，要么放弃 transformers 切到 KIVI 自定义代码——两个选项都不实用。我的 Triton 实现填补了这个具体的工程缺口，与 KIVI Python reference 的量化误差差距 ≤0.01%（防御性等价证明）。

### Q4：为什么不和 GEAR / QServe 实证对比？

它们与我处于不同 regime。GEAR 在 INT4 区间追求接近 FP16 quality，我在 2-3 bit 区间追求 memory 节省。两者是 (quality, memory) 平面上的不同设计点，比谁高谁低没意义——读者应根据自己的部署需求选择。

QServe 是 W4A8KV4 system co-design，位宽固定，目标是 throughput 极致，与我的 KV 自适应路径方向不同。

论文 §第 7 章 §7.2 把"统一协议下与 GEAR/MiKV 实证对比"列为 future work，需要相同校准集 + PPL 计算方式 + 量化算法实现，是较大的工程投入。

### Q5：sensitivity ratio 这个度量为什么不用 SqueezeLLM 的 Fisher information？

SqueezeLLM 用 Fisher 是因为它做 weight 量化——weight 是静态的，可以 backward 算 Fisher。

KV cache 是 activation-driven（每输入分布不同），用 input-dependent 二阶量度量代价高。我用 MSE ratio（MSE_INT2 / MSE_INT4）是 first-order 近似——量化敏感的层这个比值大、鲁棒的层接近 1。简单且对 KV 适用。位宽消融实验（[`docs/phase6a11_p0_p1_findings.md`](phase6a11_p0_p1_findings.md)）证明这个度量找出的 top-N 层确实是最优配置。

### Q6：你的方法在 Llama-2 上只有 −0.5% 改进，是不是不够强？

是的——这是论文坦诚的边界。Llama-2 的 K outlier 比 Qwen2 / Llama-3 温和很多，KIVI uniform INT2 已经接近 FP16 baseline（仅 +4.5% PPL 退化），自适应空间本来就有限。

这反而是研究品味的体现：**方法不是万能的，要能讲清楚它在什么模型上有效、为什么**。在 K outlier 显著的模型上 −2.1% / −2.5% 是有意义的改进；在 K outlier 温和的模型上仅 −0.5% 是真实的边界，论文写进 §第 7 章 limitations。

---

## 8. 我们没做但应坦诚的对比

| 缺失对比 | 没做的原因 | 论文怎么写 |
|---|---|---|
| 与 GEAR 的实证 PPL 对比（统一协议） | 校准集 / PPL 计算方式 / 量化算法实现统一工程量大 | §第 7 章 §7.2 future work |
| 与 MiKV 的实证 PPL 对比 | 同上，且维度正交 | §第 7 章 §7.3 future work（建议组合实验） |
| 与 KIVI 官方 CUDA kernel 的 throughput 对决 | 避免 Triton vs CUDA 的速度博弈，本文不主张 throughput 优势 | 已写 [`docs/why_triton_not_kivi_cuda.md`](why_triton_not_kivi_cuda.md) |
| 与 QServe / QuaRot 端到端对比 | 不同 W+A+KV 联合方案，协议不可比 | §第 7 章 scope 章节明确"本文聚焦 KV-only quantization atop AWQ W4A16" |

这些 future work 都不是"将就"——是工程量与论文范围的真实折中，**坦诚写出来比硬拼凑数字健康**。

---

## 9. 论文写作素材（英文，可直接抄进 LaTeX）

> 这部分是英文 venue 投稿用的英文片段，与上面中文叙事对应。

### 9.1 vs KIVI

```
Our work builds directly on KIVI~\cite{liu2024kivi}, which established that
the K-per-channel + V-per-token layout enables stable INT2 KV quantization.
KIVI's design focused on validating layout feasibility, with bit-width
allocation orthogonal to its core contribution. We adopt KIVI's layout
unchanged and extend the bit-width allocation dimension: per-layer sensitivity
ratios (measured as MSE_INT2 / MSE_INT4) reveal up to 27.76$\times$ variance
across layers in Qwen2-7B, motivating the assignment of INT4 to top-N
sensitive layers and INT2 to the rest. Algorithmic equivalence to KIVI's
Python reference is verified within 0.01\% quantization error across 18 test
cases.
```

### 9.2 vs GEAR

```
GEAR~\cite{kang2024gear} achieves near-lossless KV quantization in the INT4
regime by decomposing the KV tensor into a quantized base, a sparse outlier
matrix, and a low-rank residual. While effective for quality-critical
deployments, INT4 is bounded by 4$\times$ memory savings, which still
constrains long-context large-batch inference on consumer-grade GPUs (e.g.,
24 GB cards). Our work targets the more aggressive 2-3 bit regime ($\sim$6.4$\times$
savings) where per-layer adaptive allocation becomes essential. The two
approaches occupy different points on the (quality, memory) Pareto frontier
and are deployment-target-dependent rather than directly comparable.
```

### 9.3 vs MiKV

```
MiKV~\cite{yang2024mikv} performs per-token mixed precision based on
attention scores, retaining high-attention tokens in higher precision. This
operates on the orthogonal axis of per-token granularity, while our work
operates on per-layer granularity. The two are complementary: a combined
scheme could allocate higher precision to (sensitive layers $\cap$ critical
tokens), which we leave to future work.
```

### 9.4 vs SqueezeLLM

```
The principle of sensitivity-based mixed precision is well-established for
weight quantization, exemplified by SqueezeLLM~\cite{kim2024squeezellm}'s use
of Fisher information for per-element bit allocation. We adopt this design
principle for KV cache, but with two adaptations: (i) the metric is changed
to a first-order MSE ratio because KV cache is activation-driven and
Hessian-based metrics are not directly applicable to runtime quantization
targets; (ii) the granularity is per-layer rather than per-element, balancing
adaptation precision against calibration cost.
```

### 9.5 vs HQQ

```
The HuggingFace transformers library ships HQQ~\cite{badri2024hqq} as the
default INT2/INT4 KV cache quantization backend. HQQ is designed for generic
integration: it offers two grouping axes (axis=0 for strided sampling,
axis=1 for contiguous head\_dim grouping), neither of which can express
KIVI's K-per-channel layout. Empirically, applying HQQ INT2 to Qwen2-7B
yields catastrophic perplexity (2076 / 50883 for axis=0/1) compared to FP16
baseline of 5.32. Our Triton implementation provides a KIVI-equivalent
layout under the same Cache interface, restoring sub-3-bit KV quantization
as a practical option within the transformers ecosystem.
```

### 9.6 §Related Work 章节模板

```latex
\section{Related Work}

\subsection{KV Cache Quantization}
KV cache quantization has matured rapidly, occupying distinct points in the
(layout, bit-width, granularity) design space. KIVI~\cite{liu2024kivi}
established the K-per-channel + V-per-token layout as the prerequisite for
stable INT2 quantization. GEAR~\cite{kang2024gear} pursued near-lossless
INT4 quantization via outlier separation and low-rank residuals, trading
memory savings for quality preservation. MiKV~\cite{yang2024mikv} introduced
per-token mixed precision based on attention scores. Our work adopts KIVI's
layout and extends the granularity dimension to per-layer adaptive bit
allocation, complementary to MiKV's per-token axis.

\subsection{Mixed-Precision Quantization Principles}
Sensitivity-based mixed precision is well-established for weight
quantization. SqueezeLLM~\cite{kim2024squeezellm} uses Fisher information
to allocate 3-bit and 16-bit per element. ZeroQuant-V2~\cite{yao2023zeroquantv2}
applies layer-wise knowledge distillation. Our work adapts this principle
to the KV cache regime with first-order MSE ratio as the sensitivity metric,
trading metric sophistication for compatibility with activation-driven
quantization targets.

\subsection{Industrial Deployment}
HQQ~\cite{badri2024hqq} provides the default INT2/INT4 cache backend in
HuggingFace transformers but cannot express KIVI's K-per-channel layout
(axis=0/1 yield catastrophic PPL on Qwen2-7B). QServe~\cite{lin2025qserve}
offers W4A8KV4 system co-design with fixed bit-widths, optimizing for
throughput rather than per-layer adaptation. QuaRot~\cite{ashkboos2024quarot}
addresses activation outliers via Hadamard rotation, orthogonal to our
KV-focused contribution.
```

### 9.7 BibTeX

```bibtex
@inproceedings{liu2024kivi,
  title={KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache},
  author={Liu, Zirui and Yuan, Jiayi and Jin, Hongye and Zhong, Shaochen and others},
  booktitle={ICML}, year={2024}
}
@article{kang2024gear,
  title={GEAR: An Efficient KV Cache Compression Recipe for Near-Lossless Generative Inference},
  author={Kang, Hao and Zhang, Qingru and Kundu, Souvik and others},
  journal={arXiv preprint arXiv:2403.05527}, year={2024}
}
@inproceedings{yang2024mikv,
  title={No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization},
  author={Yang, June Yong and Kim, Byeongwook and others},
  booktitle={ICML}, year={2024}
}
@inproceedings{kim2024squeezellm,
  title={SqueezeLLM: Dense-and-Sparse Quantization},
  author={Kim, Sehoon and Hooper, Coleman and Gholami, Amir and others},
  booktitle={ICML}, year={2024}
}
@inproceedings{ashkboos2024quarot,
  title={QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs},
  author={Ashkboos, Saleh and Mohtashami, Amirkeivan and others},
  booktitle={NeurIPS}, year={2024}
}
@misc{badri2024hqq,
  title={Half-Quadratic Quantization of Large Machine Learning Models},
  author={Badri, Hicham and Shaji, Appu},
  year={2024},
  url={https://mobiusml.github.io/hqq_blog/}
}
@inproceedings{lin2025qserve,
  title={QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving},
  author={Lin, Yujun and Tang, Haotian and Yang, Shang and others},
  booktitle={MLSys}, year={2025}
}
@article{yao2023zeroquantv2,
  title={ZeroQuant-V2: Exploring Post-training Quantization in LLMs from Comprehensive Study to Low Rank Compensation},
  author={Yao, Zhewei and Aminabadi, Reza Yazdani and Zhang, Minjia and others},
  journal={arXiv preprint arXiv:2303.08302}, year={2023}
}
@inproceedings{xiao2023smoothquant,
  title={SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models},
  author={Xiao, Guangxuan and Lin, Ji and Seznec, Mickael and Wu, Hao and Demouth, Julien and Han, Song},
  booktitle={ICML}, year={2023}
}
```

---

## 10. 写作风格 self-check

| 检查项 | 是否做到 |
|---|---|
| 不出现"X 没人做"、"Y 没覆盖"、"研究空白" 措辞 | ✅ |
| 每个相关工作先讲它要解决的问题（给应得的尊重）| ✅ |
| 解释每个工作的设计选择背后的原因（不是"它漏了"）| ✅ |
| 用具体数字而不是空泛措辞（PPL 2076、27.76× 等）| ✅ |
| 讲清"我们与它的关系"——是扩展 / 互补 / 不同 regime | ✅ |
| 不用"我们独有 4 个 ✓"那种对照表 | ✅（§5 替换为设计取舍表）|
| limitations 与 future work 与 caveats 都坦诚写出 | ✅（§7 / §8）|
