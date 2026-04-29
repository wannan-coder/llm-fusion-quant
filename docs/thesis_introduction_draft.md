# 学位论文 §第 1 章 绪论 中文初稿

> 文档定位：论文写作时直接 copy-paste 进 LaTeX / Word 的中文初稿。
> 写作策略：**避开"研究空白"叙事**——不说"X 没人做"，而是说"现在的 X 方案具体如何不足"。
> 字数：约 3500 字（中文学位论文 §绪论 标准长度）。
> 状态：**初稿**，需要导师修订指导词形与措辞。

---

# 第 1 章 绪论

## 1.1 研究背景与意义

大语言模型（Large Language Model, LLM）已在自然语言理解、代码生成、对话交互等任务上取得突破性进展，并迅速从研究实验室进入工业部署。随着应用场景的演进，**长上下文推理**——如检索增强生成（RAG）、多轮 agent 调用、整代码库理解——已成为 LLM 部署的常态：上下文长度从早期的 2K token 扩展到 32K、128K 甚至更长。

在长上下文 + 多用户并发的部署场景下，**KV cache（每个 token 在每个 transformer 层的 attention 中缓存的 K, V 张量）正在成为推理系统新的瓶颈**。具体而言：

- **显存维度的硬约束**：KV cache 体积与上下文长度成正比。以 Llama-2-7B 为例，每个 token 约占 524 KB（FP16），ctx=8192 + batch=4 时仅 KV cache 即占 17.18 GB。叠加 7B 模型权重 (~5 GB) 与中间激活后，在 24 GB 单卡（如 RTX 4090）上即触发 OOM。**这意味着消费级硬件无法服务长上下文 + 大 batch 的推理负载**——而这正是 RAG、长对话等典型应用的需求。
- **带宽维度的实际瓶颈**：解码阶段每生成一个 token 都需要读取整个 KV cache 计算 attention，使 LLM decode 阶段严重 memory-bound。在内存带宽更受限的设备（如 NVIDIA Jetson AGX Orin 仅 204 GB/s，约为 RTX 4090 的 1/5）上，KV 读取直接限制 tokens/s 上限。

降低 KV cache 占用的关键技术路径是**量化（quantization）**——将 FP16 张量压缩到 INT4 或 INT2 以获得 4× 至 8× 的内存与带宽节省。其中 **后训练量化（Post-Training Quantization, PTQ）** 因不需要重新训练、仅依赖少量校准样本即可部署，是工业落地的主流选择。围绕这一技术目标，学界已有多种代表性方案，但在实际部署中仍存在三个具体问题尚待解决，正是本文要回答的研究问题。

## 1.2 现有解决方案与具体局限

下面分别讨论 KV cache 量化的三类代表性方案及其在实际部署中暴露的具体不足。这些不足不是"没有研究"，而是**已有研究没解决好的真实痛点**。

### 1.2.1 Sub-3-bit 均匀量化在敏感层造成质量退化

**KIVI** [Liu et al. ICML 2024] 是 sub-3-bit KV 量化的里程碑工作。该方法通过实证发现 LLM 中 K cache 的离群值沿 channel 维度集中，提出 **K per-channel + V per-token** 的非对称量化布局，使 INT2 量化下的困惑度（perplexity）退化可控制在 5% 以内。这是一项重要进步：在 KIVI 之前，sub-3-bit KV 量化基本不可行。

但 KIVI 在所有 transformer 层应用**相同的 INT2 位宽**。本文通过敏感度分析发现：不同层对 KV 量化的容忍度差异巨大——以 Qwen2-7B 为例，最敏感层与最鲁棒层的量化误差比可达 **27.76 倍**。这意味着：

- 少数关键层在 INT2 下质量明显下降，构成 KIVI 整体 PPL 退化的主要来源
- 大部分鲁棒层在 INT2 下完全够用，没有进一步优化空间
- **如果对关键层使用更高位宽（如 INT4），可以挽救质量；其他层维持 INT2 节省内存**

KIVI 没有探索这一空间，因为其设计目标是证明 sub-3-bit 布局可行性，不涉及位宽分配优化。但对于追求质量上限的部署场景，统一 INT2 不是最优选择。

### 1.2.2 INT4 方案以质量换内存的权衡仍不充分

**GEAR** [Kang et al. 2024] 选择了相反的设计点：在 INT4 区间工作，通过稀疏 outlier 矩阵 + 低秩残差重建 KV cache，质量接近 FP16（PPL 退化 < 1%）。**QuaRot** [Ashkboos et al. 2024] 同样在 INT4 区间，借助 Hadamard 旋转消除激活与 KV 的 outlier。

INT4 方案的质量保证更强，但**内存节省相比 INT2 减半**：4× 节省（INT4）vs 8× 节省（INT2）。在 24 GB GPU 部署 Llama-2-7B ctx=8192 batch=4 的场景下，INT4 KV 占用约 4.3 GB——加上权重 + 激活仍接近显存上限，长 ctx + 大 batch 的极端场景仍不可行。

→ **质量与内存是真实的 trade-off**：INT4 安全但节省不足，INT2 节省充分但质量下降。中间存在一个尚未被很好探索的"2-3 bit memory regime"。

### 1.2.3 工业生态部署可用性问题

学术方案与生产环境之间存在落差。HuggingFace transformers 是当前工业部署最主流的 LLM 推理框架，其内置的 INT2 KV cache 量化方案是 **HQQ** [Badri & Shaji 2024] QuantizedCache。然而 HQQ 的 axis 参数仅支持沿 token 稀疏采样（axis=0）或沿 head_dim 连续分组（axis=1），**没有任何配置能实现 KIVI 要求的 K per-channel 布局**。本文实测显示，在 Qwen2-7B 上 HQQ axis=0 的 PPL 达到 **2076**、axis=1 达到 **50883**（FP16 baseline 仅 5.32）——这不是"性能略差"，而是**完全不可用**。

KIVI 官方虽提供 CUDA kernel，但需要自定义推理循环，不集成到 transformers Cache 接口。这意味着工业开发者要么用崩坏的 HQQ，要么放弃 transformers 生态切到 KIVI 自定义代码——**两个选项都不实用**。

→ KV 量化研究与生产部署之间存在工程鸿沟。学术上 KIVI 已经证明 sub-3-bit 可行，但生态层面用户拿不到一个能用的实现。

## 1.3 本文方法

针对上述三个具体问题，本文提出 **基于敏感度的 per-layer 自适应位宽分配框架** 及其 HuggingFace 生态实现。

### 1.3.1 算法层面：敏感度感知 per-layer 位宽分配

**核心思路**：在 KIVI 的 K per-channel + V per-token 量化布局基础上，引入一层位宽决策——根据每层的量化敏感度比（sensitivity ratio）选择关键层升级为 INT4，其余层维持 INT2，目标平均位宽 2.5-bit。具体步骤：

1. **校准阶段**：在 128 个校准样本上前向运行 FP16 模型，对每层计算 sensitivity ratio = MSE(INT2) / MSE(INT4)
2. **位宽分配**：选择 sensitivity ratio 最大的 top-N 层使用 INT4 精度、其余使用 INT2
3. **关键层数量自适应**：N 通过位宽消融实验确定，因模型 K outlier 严重程度而异（Qwen2-7B 为 7 层、Llama-3-8B 为 12 层；Llama-2-7B 因 K outlier 温和而收益微弱）

→ 直接回应 §1.2.1 的均匀位宽问题：把"统一 INT2"升级为"敏感层 INT4 + 鲁棒层 INT2"，在不增加平均位宽（仍约 2.5-bit）的前提下挽救敏感层质量。

### 1.3.2 工程层面：HuggingFace transformers 生态的 KIVI Triton 实现

**核心思路**：实现 KIVI 量化布局的 Triton kernel，集成到 HuggingFace transformers Cache 接口。技术要点：

1. **K per-channel 量化路径**：通过转置张量将 K 沿 seq_len 维度分组，复用现有 V-style pack/unpack kernel；并新增 block-loop 实现支持任意 last_dim（不要求 2 的幂）
2. **V per-token 量化路径**：保持 KIVI 原始布局
3. **算法等价性证明**：与 KIVI Python reference 在 18 个对比 case 中的量化误差差距 ≤ **0.01%**（详见第 5 章 §5.6）

→ 直接回应 §1.2.3 的生态部署问题：在 transformers Cache 接口下提供与 KIVI 数学等价的实现，工业开发者无需切换框架即可使用。

### 1.3.3 贡献的范围与边界

本文的贡献定位严格区分主辅：

- **主贡献（算法）**：per-layer 自适应位宽分配框架。这是 KIVI 没有做的扩展，构成本文的算法创新。
- **辅贡献（工程）**：transformers 生态的 KIVI Triton 实现。该实现解决具体的部署可用性问题，但本文 **不与 KIVI 官方 CUDA kernel 比较 throughput**——原因详见第 5 章 §5.7（kernel 速度对决不是本文论点，避免转移焦点到 Triton vs CUDA 调优博弈）。

## 1.4 主要发现与对现有方案的改进

在 Qwen2-7B、Llama-2-7B、Llama-3-8B 三个 7B/8B 量级开源模型上、单卡 RTX 4090 部署、AWQ W4A16 权重量化的统一基础上，本文方法相对各项现有方案的具体改进如下：

### 1.4.1 相对 KIVI uniform INT2 的质量改进

| 模型 | KIVI uniform INT2 PPL | **本文 Adaptive 2.5-bit PPL** | 改进 |
|---|---|---|---|
| Qwen2-7B   | 5.567 | **5.450** | **−2.1%** |
| Llama-2-7B | 5.338 | **5.311** | **−0.5%** |
| Llama-3-8B | 6.800 | **6.633** | **−2.5%** |

→ 在 K outlier 显著的模型（Qwen2、Llama-3）上 PPL 改进 2.1-2.5%；在 K outlier 温和的 Llama-2 上改进微弱（仅 0.5%，论文将之诚实定位为方法的适用边界，详见 §1.5 局限性）。

### 1.4.2 相对 INT4 方案的内存节省

本文方法平均位宽 **2.5-bit**，相比 INT4 方案节省 KV memory **37.5%**。在 24 GB GPU 边界场景（Llama-2-7B ctx=8192 batch=4）：

| 配置 | KV peak memory | 状态 |
|---|---|---|
| FP16 KV | OOM (>24 GB) | 不可行 |
| GEAR / QuaRot INT4 | 19.7 GB | 接近极限 |
| **本文 Adaptive 2.5-bit** | **18.1 GB** | **舒适运行** |
| KIVI INT2 | 17.6 GB | memory 最省但 PPL 退化最大 |

→ 本文方法在 (memory, quality) 平面上是 INT4 与 INT2 之间的 Pareto 中间档。

### 1.4.3 相对 HQQ 工业 baseline 的可用性与性能

| 配置（Qwen2-7B ctx=2048 bs=1） | HQQ axis=0 | HQQ axis=1 | **本文 Triton Adaptive** |
|---|---|---|---|
| PPL | 2076 | 50883 | **5.45** |
| Decode tps | 31.66 | 31.54 | **36.55** |

→ HQQ 在 Qwen2 上完全不可用（PPL 灾难性崩坏），本文实现 PPL 接近 FP16（5.32）；在 throughput 上同时领先 HQQ **+15%**。在 Llama-2 ctx=8192 bs=4 极端场景下加速达 **+86.8%**。

### 1.4.4 Pareto 严格支配 11/12

在 12 个（model × ctx × bs）panel 中，**11 个 panel 上本文方法严格 Pareto 支配 KIVI uniform INT2**——同 throughput 下 PPL 更低。剩余 1 个 panel 的差距在 noise level 内（< 1%）。

### 1.4.5 意外发现：组大小消融

进一步消融发现 **g=32 在三模型上一致优于 KIVI 默认 g=64**（PPL 改进 0.45-1.51%）。这是一项独立的小改进，论文中作为加分项报告。

## 1.5 主要贡献

总结起来，本文主要贡献如下：

1. **指出了均匀位宽分配在敏感层造成的质量退化**这一具体问题（27.76× 跨度的实证证据），并提出 sensitivity-based per-layer 自适应位宽分配框架作为解决方案。
2. **解决了 transformers 生态缺乏可用 KIVI 实现** 的工程问题——通过 Triton kernel + transformers Cache 接口集成，使工业开发者无需切换框架即可使用 KIVI 布局；与 KIVI Python reference 的算法等价性差距 ≤ 0.01%。
3. 在三个 7B/8B 主流模型上 **完整验证 Pareto 严格支配 (11/12 panel)**、系统几乎免费 (bs=4 ±1%) 的双重优势。
4. 通过位宽 / 残差 / 组大小三个独立消融实验，**揭示自适应位宽分配的关键设计选择是模型相关的**（最优 INT4 层数随 K outlier 严重程度变化），为后续模型适配提供经验指南。
5. 通过均匀 INT4 baseline 实验 **重定位本文方法的价值区间**——KV 量化在 4-bit 已基本无损，本文方法的价值集中在 2-3 bit memory regime（在该区间内严格优于 KIVI uniform INT2，且为 INT4 提供了一个 37.5% memory-saving 的中间档替代）。
6. 发现 **g=32 一致优于 KIVI 默认 g=64**，作为意外加分项贡献。
7. 在显存边界场景下证明 **三个 Triton 量化配置（INT4/Adaptive/INT2）peak memory 严格按 nbits 排序**，与解析模型完美吻合，是本方法工业部署价值的具体例证。

### 局限性的坦诚说明

本文同时报告方法的实际边界，避免审稿人或部署者基于过度承诺做决策：

- **Llama-2-7B 上改进仅 −0.5%**：因该模型 K outlier 温和，KIVI uniform INT2 已经接近 FP16 baseline（仅 +4.5%），自适应改进空间有限。本文将之定位为"敏感度感知框架的适用边界"。
- **Adaptive 比 INT2 多用约 1 GB 显存**：因 INT4 层 KV 体积是 INT2 的 2×。在显存边缘场景，本文方法是"质量优先"选项、INT2 是"内存优先"选项，构成实践 trade-off。
- **未与 GEAR、MiKV 实证对比**：因评测协议（校准集、PPL 计算方式、量化算法实现）统一工程量大，论文 §第 7 章 §7.2 列为 future work。

## 1.6 论文章节安排

本文余下章节组织如下：

- **第 2 章 相关工作**：综述 LLM 量化、KV cache 优化、混合精度量化三方向，给出本文与 KIVI、GEAR、MiKV、SqueezeLLM、HQQ 等代表方法的具体差异。
- **第 3 章 背景知识**：介绍 LLM 推理流程（prefill / decode 阶段）、KV cache 数据结构、量化基础（symmetric / asymmetric, per-channel / per-token / group-wise）。
- **第 4 章 自适应位宽分配框架（算法贡献）**：详述敏感度度量、位宽消融、自适应分配算法，并讨论该框架与 SqueezeLLM、MiKV 在 sensitivity 维度的本质差异。
- **第 5 章 Triton 后端实现（工程贡献）**：详述 K per-channel 量化路径的 transpose-and-reuse 实现技巧、block-loop pack kernel 的设计、与 KIVI Python reference 的算法等价性证明。
- **第 6 章 实验与分析**：三模型 × 多 ctx × 多 batch 的全面实验，包括主结果（Pareto 严格支配）、三个独立消融（位宽 / 残差 / 组大小）、任务级评测（NIAH 短/长 ctx、LongBench）、系统侧分析（throughput / OOM 边界 / kernel breakdown）。
- **第 7 章 总结与展望**：总结贡献，分析方法的边界与局限，展望边缘部署、跨模态联合优化等后续方向。

---

## 写作风格 self-check（写完后对照）

| 是否避开了"研究空白"叙事 | 检查 |
|---|---|
| ❌ 不出现"X 没人做"、"Y 没覆盖"、"研究空白" 之类措辞 | ✅ §1.2 全部改为"现有方案 + 具体局限" |
| ❌ 不出现"我们填补 ... 空白" | ✅ §1.5 改为"指出具体问题"、"解决具体痛点" |
| ✅ 每个问题都有具体方案对照（KIVI / GEAR / HQQ）| ✅ §1.2.1 / §1.2.2 / §1.2.3 三个 sub-section 都对仗 |
| ✅ 每个问题都有具体数字证据（不是抽象论断）| ✅ 27.76×、PPL 2076 / 50883、17.18 GB OOM 等 |
| ✅ 每个改进都有具体数字（vs 哪个 baseline）| ✅ §1.4 全部对照 baseline 表 |
| ✅ 局限性有具体写出（不假装方法万能）| ✅ §1.5 末尾三段坦诚说明 |
| ✅ 章节安排放最后（不打断动机叙事）| ✅ §1.6 |

---

## 修订建议（写完初稿后给导师看时附）

| 段落 | 待确认 |
|---|---|
| §1.1 关于 Llama-2-7B 524 KB/token 数字 | 与第 3 章背景知识 KV cache 数据结构一节的公式对齐 |
| §1.2.1 "27.76 倍跨度" | 在第 4 章 §4.2 给出具体来源（哪些层、哪个模型、什么 metric） |
| §1.2.3 HQQ PPL 数字 | 与第 6 章 §6.4 主表数据一致 |
| §1.4 改进数字 | 全部要在第 6 章对应小节标号引用 |
| §1.5 贡献第 5 项"重定位 2-3 bit regime" | 是否要弱化（因为不是技术贡献而是 framing）？请导师判断 |
| 全文 | 中英文夹杂术语（如 throughput / Pareto）是否要全部翻译为中文？看学校规定 |
| §1.6 章节安排 | 与最终章节结构对齐（参考 [`thesis_outline_with_data_mapping.md`](thesis_outline_with_data_mapping.md)） |
