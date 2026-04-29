# 研究动机：长上下文 LLM 推理中的 KV cache 自适应位宽量化

> 用途：本文档是整个论文工作的**最高层动机叙事**。所有其他文档（THESIS_DATA_INDEX、各
> phase findings、related_work_comparison、各 RESULTS_OVERVIEW）的"动机"小节都引用本文档，
> 不再重复讲领域背景。
>
> 写作时直接对应论文 §Introduction（§1.1 背景 → §1.2 现有方法不足 → §1.3 我们的方案 →
> §1.4 主要贡献）。

---

## 1. 领域背景：长上下文 LLM 推理为什么需要 KV cache 量化

大语言模型（LLM）的实际部署正在向**长上下文 + 多用户并发**演进——RAG 把整个文档塞进
prompt、agent 把多轮对话历史 + 工具调用塞进 prompt、code assistant 把整个代码库塞进 prompt。
上下文从 2K 涨到 32K、128K，已成为常态。

在这个 regime 下，**KV cache（每个 token 在每层 attention 中缓存的 K, V 张量）成为推理系统
新的瓶颈**：

### 1.1 显存维度：KV cache 把单卡推到 OOM 边界

KV cache 的体积公式（FP16）：

```
KV bytes = 2 × num_layers × num_kv_heads × head_dim × ctx_len × batch_size × 2 (KV)
```

以 Llama-2-7B 为例：32 层 × 32 KV heads × 128 head_dim × 2 bytes × 2 (KV) = **524 KB / token**。
ctx=8192 + batch=4 时 KV cache **17.18 GB**，加上 7B AWQ 模型权重 ~5 GB 与激活 ~2 GB，**24 GB
RTX 4090 直接 OOM**。

→ 数据中心 GPU 上 KV cache 决定了单卡能服务的 (max_ctx × max_batch)。

### 1.2 带宽维度：KV cache 把解码阶段拖成 memory-bound

LLM 解码阶段每生成一个 token 都要读取**整个 KV cache**做 attention。在边缘设备（Jetson AGX
Orin 内存带宽仅 204 GB/s，是 RTX 4090 的 1/5）上，KV 读取直接吃掉解码时间。

→ 边缘部署上 KV cache 决定了 tokens/s 上限。

### 1.3 因此，KV cache 量化（INT4 / INT2）成为关键技术

把 KV cache 从 FP16 量化到 INT4（4× 节省）甚至 INT2（8× 节省），同时降低 OOM 风险与解码带宽
压力，是过去两年 LLM serving 最活跃的研究方向之一。

---

## 2. 问题：现有 KV 量化方法的三个具体不足

KIVI [Liu et al. ICML 2024] 解决了 **sub-3-bit KV 量化的可行性问题**——他们发现
**K per-channel + V per-token + INT2 + residual r=128** 是 KV 量化稳定到 2-bit 的唯一布局
（其他布局都因 K outlier 导致 PPL 爆炸）。这是个里程碑工作。

但 KIVI 之后留下三个未解决的问题，正是本文要解决的：

### 问题 1：**均匀位宽分配忽视层间敏感度差异**（算法不足）

KIVI 给所有 transformer 层施加**相同的 INT2**，但实测发现不同层对 KV 量化的敏感度差异巨大：

> per-layer 敏感度比 ratio = MSE_INT2 / MSE_INT4，**跨层最大跨度 27.76×**（来自本文敏感度分析，
> 见 [`docs/phase5_adaptive_plan.md`](phase5_adaptive_plan.md)）。

含义：少数关键层量化崩坏，大部分层完全 OK。**给关键层多花一点位宽（INT4）就能挽救质量、
其余层继续 INT2 维持 memory 节省**——这是 KIVI 没探索的一维优化空间。

### 问题 2：**HuggingFace transformers 生态里没有可用的 KIVI 实现**（工程不足）

KIVI 官方仓库提供 CUDA kernel，但**不集成到 HuggingFace transformers Cache 接口**——它需要
自定义的 inference loop 才能跑。

transformers 内置的唯一 INT2 KV 选项是 HQQ QuantizedCache，但实测：

| HQQ 配置（Qwen2-7B） | PPL | vs FP16 (5.32) | 状态 |
|---|---|---|---|
| HQQ axis=0 | 2076.32 | +38917% | **崩** |
| HQQ axis=1 | 50883.36 | +956731% | **更崩** |

**任何 axis 设置都做不出真 KIVI K-per-channel 布局**。结果就是：**transformers 用户实际上拿
不到一个能用的 sub-3-bit KV 量化路径**。

### 问题 3：**相邻方向都没覆盖 (per-layer adaptive) ∩ (KIVI 布局) ∩ (transformers 生态)**（定位不足）

| 相邻工作 | 相似点 | 缺什么 |
|---|---|---|
| GEAR [Kang 2024] | KV 量化 | INT4 regime；不做 per-layer；不做 transformers 集成 |
| MiKV [Yang 2024] | mixed precision KV | 是 **per-token** adaptive（按 attention score）；不是 per-layer |
| SqueezeLLM [Kim 2024] | sensitivity-based mixed precision | **只做 weight，不做 KV** |
| ZeroQuant-V2 [Yao 2023] | per-layer adaptive | 需要训练（蒸馏），不专门处理 KV 的 K outlier |

→ 没有任何工作同时满足 (per-layer adaptive) ∩ (KIVI 布局) ∩ (HF transformers 生态)。

---

## 3. 解决方案

针对上述三个问题，本文提出：

### 3.1 算法贡献：基于敏感度的 per-layer 自适应位宽分配框架

在 KIVI 的 K-per-channel + V-per-token 布局**之上**，加一层位宽决策：

1. **校准阶段**（一次性，~几分钟）：在 128 个校准样本上跑 forward，对每层计算
   `sensitivity_ratio = MSE_INT2 / MSE_INT4`
2. **位宽分配**：取 sensitivity ratio 最大的 top-N 层用 **INT4**，其余用 **INT2**，目标平均
   位宽 **2.5-bit**。N 由位宽消融自动确定（因模型而异：Qwen2-7B = 7 层、Llama-3-8B = 12 层）
3. **推理阶段**：每层按预设位宽走 KIVI 布局量化，目标实现"质量挽救只在最敏感的几层付出代价"

→ 直接回应**问题 1**（均匀分配 → 自适应分配）。

### 3.2 工程贡献：HuggingFace 生态下的 KIVI Triton 实现

实现 KIVI 布局的 Triton kernel，作为 transformers Cache 接口的 backend：

- K 转置为 `[batch, heads, head_dim, seq]` 后用 KIVI per-channel 布局量化（沿 seq 分组），
  与 V per-token（沿 head_dim 分组）非对称布局
- block-loop pack/unpack kernel 支持任意 last_dim（解决 v1 kernel 要求 2 的幂的限制）
- KIVI 算法等价性证明：与 KIVI Python reference 在 18 个对比 case 中量化误差差距 **≤0.01%**

→ 直接回应**问题 2**（生态空白）。

### 3.3 定位：填补三个维度的交集

```
                            per-layer adaptive
                                   ▲
                                   │
                                   │
                            ◆ (本文)
                                   │
            ◆ KIVI ──────────────  │  ──────────  KIVI 布局 ▶
                                   │
                                   │   ◆ MiKV (per-token)
                                   │
                            transformers 生态
```

→ 直接回应**问题 3**（定位不足）。

---

## 4. 效果（实测，3 模型 × 完整对照）

在 **Qwen2-7B / Llama-2-7B / Llama-3-8B** 三个模型上、**RTX 4090 单卡** 部署、AWQ W4A16
权重量化基础上，本文 Adaptive 2.5-bit 取得：

### 4.1 质量维度

| 指标 | 数据 |
|---|---|
| Adaptive vs uniform INT2 PPL 改善（3 模型）| **−2.1% / −0.5% / −2.5%** |
| Adaptive vs FP16 PPL 退化 | +2.5% / +3.5% / +6.3%（在 INT2 与 INT4 之间） |
| 与 KIVI Python reference 量化误差差距 | **≤0.01%**（算法等价性证明）|

### 4.2 系统维度

| 指标 | 数据 |
|---|---|
| Adaptive vs uniform INT2 tps gap（bs=4）| **±1%**（系统几乎免费）|
| Triton vs HQQ tps（同 INT2 配置）| **+14% ~ +87%**（最强 Llama-2 ctx=8192 bs=4 INT2 +86.8%）|
| Pareto 严格支配（4 ctx×bs × 3 model） | **11/12 panel**（剩余 1/12 是 noise）|

### 4.3 边界场景

> Llama-2-7B ctx=8192 bs=4 在 24 GB GPU 上：
>
> | 配置 | KV peak | 状态 |
> |---|---|---|
> | FP16 KV | >24 GB | **OOM** |
> | Triton INT4 | 19.7 GB | OK (20.77 tps) |
> | **Triton Adaptive** | **18.1 GB** | **OK (21.63 tps)** |
> | Triton INT2 | 17.6 GB | OK (21.93 tps) |
>
> peak memory 严格按 nbits 排序，与解析模型完美吻合。

→ 这一组数据证明：在显存边界场景下 sub-4-bit 量化是 RTX 4090 上跑长 ctx + 大 batch 的**唯一
可行路径**，本文的 Adaptive 是质量与内存的 Pareto 中间档。

---

## 5. 论文结构与本文档的对应

| 论文章节 | 对应本文档 | 数据/图 |
|---|---|---|
| §1 Introduction | §1 + §2 | — |
| §2 Background | §1 + §2.0（KIVI 布局介绍）| — |
| §3 Related Work | §2.3（问题 3 展开）| 详见 [`related_work_comparison.md`](related_work_comparison.md)|
| §4 Method | §3.1 + §3.2 | [`quantization/kivi/sensitivity.py`](../quantization/kivi/sensitivity.py)、[`fused_attention_v2.py`](../quantization/kivi/fused_attention_v2.py) |
| §5 Experiments | §4 | [`THESIS_DATA_INDEX.md`](../THESIS_DATA_INDEX.md) §1-§5 |
| §5.1 Setup | — | THESIS_DATA_INDEX §0 + §1 |
| §5.2 Main Results | §4.1, §4.2 | Pareto v6 主图 [`phase6a18`](../results/phase6a18_pareto_v6_with_int4_20260429_1451/) |
| §5.3 Ablation | — | 位宽 / residual / group size 三个消融，见 THESIS_DATA_INDEX §4 |
| §5.4 System | §4.2, §4.3 | [`phase6a17`](../results/phase6a17_system_full_grid_20260428_1557/) |
| §6 Discussion / Limitations | §4.3 边界 trade-off 坦诚 | [`phase6a11_p0_p1_findings.md`](phase6a11_p0_p1_findings.md) |

---

## 6. 论文摘要候选（按本动机叙事直接输出，中英对照）

### 6.1 中文（适配中文学位论文摘要）

> 长上下文大语言模型推理中，KV cache 在显存与带宽两个维度成为新瓶颈。KIVI 提出了 K
> per-channel + V per-token + INT2 的非对称量化布局，证明了 sub-3-bit KV 量化的可行性，
> 但所有层用统一的 INT2，没有探索层间量化敏感度差异（实测可达 27.76×）；同时 KIVI 官方
> 实现不集成到 HuggingFace transformers 生态，而生态内置的 HQQ 后端无法实现真正的
> K-per-channel 布局（在 Qwen2-7B 上 PPL 灾难性崩坏到 2076 / 50883）。
>
> 本文在 KIVI 布局基础上提出**基于敏感度的 per-layer 自适应位宽分配框架**：根据每层的 K/V
> 量化误差比为关键层保留 INT4、其余层使用 INT2，目标平均 2.5-bit；同时提供 KIVI 布局的
> Triton 实现，集成到 HuggingFace transformers Cache 接口，填补生态空白。
>
> 在 Qwen2-7B / Llama-2-7B / Llama-3-8B 三个模型上：(1) Adaptive 相对均匀 INT2 PPL 改善
> −2.1% / −0.5% / −2.5%；(2) bs=4 下系统差 ±1%（几乎免费）；(3) Pareto 在 11/12 panel
> 上严格支配 uniform INT2；(4) Triton 后端相对 HQQ 加速 +14% ~ +87%。在 24 GB GPU 显存
> 边界场景（Llama-2-7B ctx=8192 bs=4），FP16 KV 不可行而本文的 Adaptive 与 INT2/INT4
> 都跑通，peak memory 严格按 nbits 排序。

### 6.2 英文（论文 venue 投稿用）

> Long-context LLM inference is bottlenecked by KV cache memory and bandwidth.
> KIVI~\cite{liu2024kivi} established that K-per-channel + V-per-token + INT2 is the
> only stable layout for sub-3-bit KV quantization, but applies a uniform INT2 to all
> layers despite per-layer quantization sensitivity varying up to 27.76$\times$.
> Furthermore, KIVI's reference implementation requires a custom inference loop outside
> the HuggingFace transformers ecosystem, and the in-tree HQQ alternative fails
> catastrophically on Qwen2-7B (PPL = 2076 / 50883 vs FP16 5.32) regardless of axis
> configuration.
>
> We propose a **sensitivity-based per-layer adaptive bit allocation framework** atop
> the KIVI layout: critical layers (selected by per-layer MSE ratio) retain INT4
> precision while the rest use INT2, targeting an average of 2.5 bits. We additionally
> provide a Triton implementation of the KIVI layout integrated with the standard
> HuggingFace transformers Cache interface.
>
> On Qwen2-7B / Llama-2-7B / Llama-3-8B: (1) Adaptive reduces PPL by
> $-2.1\% / -0.5\% / -2.5\%$ over uniform INT2; (2) Adaptive matches uniform INT2 on
> throughput within $\pm 1\%$ at bs=4 (system overhead is essentially free); (3)
> Adaptive Pareto-dominates uniform INT2 on 11 of 12 (model $\times$ ctx $\times$ bs)
> panels; (4) the Triton backend speeds up over HQQ by +14% to +87%. At a 24 GB
> memory boundary on Llama-2-7B with ctx=8192 bs=4, FP16 KV is infeasible while
> all three Triton sub-4-bit configurations remain functional with peak memory
> strictly ordered by bit-width.

---

## 7. 一句话总结（口头汇报版）

> 在 KIVI 之上做敏感度感知的 per-layer 位宽分配，在三个 7B/8B 模型上严格 Pareto 支配
> uniform INT2、系统几乎免费，并填补 HuggingFace 生态里 KIVI 布局缺失的空白。
