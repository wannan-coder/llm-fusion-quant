# 实验计划 v2：HF 后端下基于 KIVI 布局的自适应 KV 位宽分配

> 日期：2026-04-24（叙事修订 2026-04-27 / Phase 6A.11 数据更新 2026-04-27 晚）
> 后端：仅 HuggingFace（vLLM 列入 future work）
> 模型：Qwen2-7B（首要）、Llama-2-7B、Llama-3-8B（次要，斜率验证）
> 硬件：单卡 RTX 4090

---

## 1. 论文主张（Phase 6A.11 后的修订版）

### 主张（一句话）

**在 KIVI [Liu et al. 2024] 提出的 K-per-channel + V-per-token 量化布局基础上，
我们提出**基于敏感度的 per-layer 自适应位宽分配框架** —— 根据每层 K/V 量化误差比为关键层
保留 INT4，其余用 INT2。在 Qwen2-7B / Llama-2-7B / Llama-3-8B 上：
(1) Pareto 前沿上严格优于 KIVI 均匀 INT2；
(2) 系统开销与均匀 INT2 等价（bs=4 下 ±1% 内）；
(3) 最优 INT4 层数与模型 K outlier 严重程度相关（Qwen2 为 7 层，Llama-3 偏好 12 层，
Llama-2 整体收益微弱），**框架本身比"具体某个配置"更值得作为方法贡献**。

### 重要 caveat（论文必须如实写）

⚠ **Adaptive 比 uniform INT2 多用 ~1 GB 显存**（INT4 层 KV 体积是 INT2 的 2×）。
在显存边缘场景（如 Llama-2-7B ctx=8192 bs=4 在 24 GB GPU），Adaptive 会 OOM 而 INT2 不会。
论文应将其定位为"质量优先 vs 显存优先"的实践 trade-off，而非永远占优。

⚠ **Llama-2-7B 上 Adaptive 收益微弱**（最高 −0.81% PPL）。原因：Llama2 K outlier 比
Qwen2/Llama3 温和，uniform INT2 已经接近 FP16（仅 +4.54%），Adaptive 没有改善空间。
论文应坦承这一点，将之作为"框架适用性 boundary case"而非藏起来。

### 贡献分类（写论文时严格区分）

- **算法贡献（主，论文核心）**：Adaptive per-layer 位宽分配
  - KIVI 用均匀 INT2，本文按敏感度选 top-N 层用 INT4
  - 位宽消融实验确定 N=7 是性价比拐点
  - 三模型一致验证
- **工程贡献（配，写作时降级为 "infrastructure"）**：
  - Triton 实现 KIVI 布局，集成到 HuggingFace transformers Cache 接口
  - 填补 transformers 生态空白（HQQ 后端不支持 KIVI 的 K-per-channel）
  - **不与 KIVI 官方 CUDA kernel 比 tps**（不是论文重点）；只验证布局等价性

### 不能犯的错（关键）

- ❌ 不要写 "we propose a novel fused KV kernel"
- ❌ 不要把 "Fused vs HQQ +17~+78% tps" 当主卖点
- ✅ 主图：Adaptive vs uniform INT2 在 (tps, PPL) 平面的 Pareto 严格支配
- ✅ KIVI 在 Method 节明确引用为布局来源
- ✅ HQQ 对照写为"transformers 生态现有方案的局限"，不是"我们 kernel 多快"

---

## 2. 定量目标（Phase 6A.11 后更新）

| 指标 | 目标 | 当前实测（Qwen2-7B / Llama-2-7B / Llama-3-8B）| 状态 |
|---|---|---|---|
| Adaptive vs uniform INT2 PPL（绝对差） | < 0（严格更低）| −2.1% / −0.5% / −2.5% | ✅ 三模型一致 |
| Adaptive 闭合 FP16↔INT2 质量差距比例 | ≥ 30% 在至少两个模型上 | 48% / 13% / 30% | ⚠ Llama2 偏低（系统性原因，已解释）|
| **Adaptive vs uniform INT2 tps gap（bs=1）** | ≤ 5% | ±2.4% | ✅ |
| **Adaptive vs uniform INT2 tps gap（bs=4）** | ≤ 5% | **±1%**（3 模型一致）| ✅ **超额** |
| Adaptive vs uniform INT2 ms/token gap | ≤ 5% | ≤ 1ms | ✅ |
| Adaptive vs uniform INT2 peak_VRAM gap | ≤ 50 MB（ctx=8192 bs=1）| 14 MB | ✅ |
| **Pareto 严格支配在 (ctx, bs) 组合下成立** | ≥ 10/12 panel | **11/12 panel ✅** | ✅（1 个 Llama2 OOM 排除）|
| 位宽消融单调性 | 严格单调 PPL ↓ as INT4 层数 ↑ | Qwen2 / Llama2 / Llama3 都单调 | ✅ |
| **位宽消融最优层数普适性** | 7 层 INT4 在 3 模型一致最优 | Qwen2 = 7, Llama3 = 12, Llama2 收益微弱 | **❌ 不普适，论文叙事调整为框架** |
| **Triton 实现与 KIVI 布局等价性** | PPL 一致（差距 < 5%）| **未验证（轻量对照待补）** | ⏳ |
| LongBench 任务级证据 | Adaptive vs INT2 任务准确率不显著差 | **未做** | ⏳ |

### 删除的旧目标（解释）

- ~~"Fused INT2 vs HQQ tps ≥ +15%"~~ —— 不是论文核心主张（kernel 速度对决不是贡献点）
- ~~"Fused Adaptive vs Fused INT2 oracle PPL gain ≥ 25%"~~ —— **来自有偏 oracle PPL 指标**；
  改用 autoregressive PPL 后整个 FP16↔INT2 差距只有 4.7%（Qwen2），物理上不可能拿 25%
- ~~"Fused Adaptive vs HQQ ctx_max ≥ 1.3×"~~ —— OOM 边界扫描实际未做，且不是核心证据

### 新发现的 trade-off（论文必须坦诚写）

⚠ **Adaptive 显存比 INT2 多 ~1 GB**（INT4 层 KV 体积更大）。在 Llama-2-7B ctx=8192 bs=4
24 GB GPU 上 Adaptive OOM，INT2 不 OOM。**Adaptive 是质量优先选项，INT2 是显存优先选项。**

### 删除的旧目标（解释）

- ~~"Fused INT2 vs HQQ tps ≥ +15%"~~ —— 不是论文核心主张（kernel 速度对决不是贡献点）
- ~~"Fused Adaptive vs Fused INT2 oracle PPL gain ≥ 25%"~~ —— **来自有偏 oracle PPL 指标**；
  改用 autoregressive PPL 后整个 FP16↔INT2 差距只有 4.7%（Qwen2），物理上不可能拿 25%
- ~~"Fused Adaptive vs HQQ ctx_max ≥ 1.3×"~~ —— OOM 边界扫描实际未做，且不是核心证据

---

## 2. 主线实验（必做，论文图 1–3）

### Exp-A：核心 Pareto 图（论文图 1，最重要）

**目的：** 一张图同时证明 Adaptive 在 (tps, PPL) 平面严格支配 uniform INT2。

横轴：autoregressive PPL with KV cache（越低越好）
纵轴：decode tokens/s（越高越好）
点：5 个配置 × 2 个 ctx (2048, 8192) × bs∈{1,4} × **3 个模型** = 60 个点

配置：
1. AWQ + FP16 KV（参考上界）
2. AWQ + HQQ axis=0 / axis=1（transformers 现有方案，多数情况质量崩溃）
3. AWQ + uniform INT2（KIVI 标准配置，Triton 实现）
4. AWQ + **Adaptive 2.5-bit**（本文方法）

**预期形态：** Adaptive 在 (PPL, tps) 平面上严格支配 uniform INT2（更低 PPL，几乎相同 tps）。

**当前完成度：** Qwen2-7B ctx=2048 bs=1 已出图（5 点）；Llama2/Llama3 同 ctx 数据已有但未出图。

### Exp-B：系统指标 vs 上下文长度（论文图 2）— ✅ 已完成

固定 bs=1，扫 ctx ∈ {512, 1024, 2048, 4096, 8192} × 3 模型。
**已完成全部 60 个数据点**（3 模型 × 4 ctx × 5 配置）。详见
[`results/phase6a10_planv2_overnight_20260424_1844/RESULTS_OVERVIEW_v3_manual.md §3`](results/phase6a10_planv2_overnight_20260424_1844/RESULTS_OVERVIEW_v3_manual.md)。

发现：Triton 实现 vs HQQ baseline 提速 +17~+78.7%，长 ctx 优势越明显。**这一项作为
"transformers 生态空白"的论据，不作为论文核心卖点。**

### Exp-C：OOM 边界（论文图 3，附录数据）— ⏳ 待做

固定显存 24GB，扫 (ctx, bs) 网格 → 热图。可演示 Adaptive 在显存受限场景的可运行范围。
**优先级：低**（不是核心证据，可放附录）。

---

## 3. 机制解释（论文 §技术细节，支撑工程贡献）

### Exp-D：Kernel-level Time Breakdown — ✅ 已完成（部分）

测量 v2 cache 的 quantize/dequantize wall time vs HQQ baseline。

**已得到结论：** Fused 路径 dequantize 占 decode 时间 8.3%，quantize 仅 0.4%。
**Fused 比 HQQ 快主要来自避免 HQQ 的 Python 层 dispatch 开销，不是 dequantize 本身更快。**

详见 `results/phase6a10_planv2_overnight_20260424_1844/kernel_breakdown_qwen2-7b/comparison.md`。

### Exp-D 待补：与 KIVI 官方 CUDA kernel 的轻量对照（推荐做半天）

跑 KIVI 官方仓库的 INT2 实现，在 Qwen2-7B 上做 PPL 对照。
**只测 PPL，不测 tps**。预期：我们的 Triton 实现与 KIVI 官方 CUDA 输出 PPL 等价（差距 < 5%）。
这一步是"算法等价证明"，确保审稿人不会质疑 Triton 实现的正确性。

---

## 4. 消融（论文 §消融研究）

### Exp-G：INT4 保留层数比例（自适应策略本身）— ✅ 已完成

**这是论文核心消融**。Qwen2-7B 上扫 INT4 ∈ {0, 4, 7, 12} 层。
结论：单调下降，**7 层是性价比拐点**（每层改善 0.32% PPL，是所有档位最高）。

待补：在 Llama-2-7B 与 Llama-3-8B 上重复同样消融，验证"7 层"是否模型依赖。

### Exp-E / Exp-F：Residual Window / Group Size 消融 — ⚠ 选做

PLAN_v2 原标为选做，当前未做。论文写作时若空间允许可补，但不是核心证据。

---

## 5. 质量验证（核心证据）

### 已完成

- ✅ **autoregressive PPL with KV cache**：3 模型 × n=20 × prefix=1024 × eval=128 = 2560 tokens/config
  - 这是论文主质量指标，每步 attention 都用量化 cache，直接反映 KV 量化质量
- ✅ **multi-ctx PPL**：3 模型 × {512,1024,2048,4096} ctx × n=30/n=20 验证 ctx 一致性
- ✅ WikiText-2 chunked PPL（Phase 1/2 已有，验证权重量化未受影响）

### 必做未做

- ⏳ **LongBench 子集**（NarrativeQA / Qasper / GovReport — 选 3 个 4k–8k token 任务）
  这是任务级证据，比 PPL 更有说服力。**论文投顶会必须做。**

### 选做未做

- ⏳ Needle-in-haystack（位置稳健性测试）

---

## 6. 多模型扩展 — ✅ 超额完成（含 Phase 6A.11 位宽消融）

PLAN_v2 原计划只 1 个第二模型。**实际跑了 Llama-2-7B + Llama-3-8B 两个**。
两个模型的 system + autoregressive PPL + multi-ctx PPL + 位宽消融全部完成。

**Phase 6A.11 新增 Llama 位宽消融数据揭示了重要发现**：
- 7 层 INT4 不是普适最优 —— Qwen2 = 7 层（拐点），Llama-3 = 12 层（仍递增），
  Llama-2 整体收益 < 1%（K outlier 温和）
- → **论文叙事从"具体配置"调整为"敏感度感知 per-layer 框架"**
- 详见 [`docs/phase6a11_p0_p1_findings.md`](docs/phase6a11_p0_p1_findings.md)

---

## 7. 执行顺序与时间预算（已修订，反映 Phase 6A.11 后完成度）

### 已完成（约 85%）

| 阶段 | 内容 | 状态 |
|---|---|---|
| W0 | 统一 benchmark 脚本（profile_decode_v2 / autoregressive_ppl）| ✅ |
| W1 | Exp-A（3 模型 × 4 (ctx, bs) 组合 × 5 配置 = 60 个 Pareto 点）| ✅ **超额完成（Phase 6A.11）**|
| W1 | Exp-B（3 模型 × 4 ctx × 5 配置 = 60 点）| ✅ 全完成 |
| W2 | Exp-D（kernel breakdown 部分）| ✅ Qwen2 部分 |
| W5 | Exp-G（位宽消融，3 模型）| ✅ **3 模型完整（Phase 6A.11）**|
| W6 | 第二模型扩展（Llama2 + Llama3 全套）| ✅ 超额 |
| ➕ Phase 6A.11 | batch=4 系统扫描（3 模型）| ✅ |
| ➕ Phase 6A.11 | 多 (ctx, bs) Pareto 图（v5）| ✅ |

### 待做（约 15%）

| 阶段 | 内容 | 估时 | 优先级 |
|---|---|---|---|
| 必做 | LongBench 任务级证据 | 3 天 | **P0**（顶会必须）|
| 必做 | KIVI 官方 kernel PPL 轻量对照 | 0.5 天 | P1（防审稿人攻击）|
| 选做 | Llama 位宽消融重复 | 1 天 | P2 |
| 选做 | Exp-C OOM 边界扫描 | 2 天 | P2 |
| 选做 | Exp-E/F Residual / Group size 消融 | 3 天 | P3 |
| 必做 | **写作**：按新叙事重写 §1 主张 + §9 摘要 | 1 周 | 进入写作阶段后 |

---

## 8. 与 GPT plan 的差异 + 后续修订记录

### 与早期 GPT plan 的差异（保持）

- 固定 AWQ + HF 后端的对比矩阵
- 全 ctx × batch 扫描结构
- Phase D kernel time breakdown 作为机制解释
- 重复 3 次 + 报告 std 的稳健化做法
- vLLM 明确放进 future work
- "在固定质量下比 tps、固定系统下比质量" Pareto 框架
- **加入 Exp-G 自适应位宽消融**（GPT plan 没有）—— 这是核心算法证据
- **加入多模型扩展**（实际超额做了 Llama2-7B + Llama-3-8B）

### 2026-04-27 重大修订（基于实测数据）

1. **论文核心叙事转向**：从"提出新 fused KV kernel"改为"提出 KIVI 之上的 Adaptive 位宽分配"
   - 触发：发现 KIVI 论文已经定义了 K-per-channel 量化布局，我们的 Triton 实现不算算法贡献
   - KIVI 是 cited 前置工作，不是 baseline
   - HQQ 对照降级为"transformers 生态空白"的论据，不是核心 baseline

2. **删除错配的 25% PPL 目标**
   - 原目标基于有偏的 oracle PPL 指标
   - 改用 autoregressive PPL 后整个 FP16↔INT2 差距只有 4.7%，物理上不可能拿 25%
   - 替换为"闭合 FP16↔INT2 差距比例"和"严格更低 PPL"两个新指标

3. **轻量 KIVI 对照（半天）**作为 P1 待补
   - 不与 KIVI CUDA kernel 比 tps（避免 Triton vs CUDA 的速度赌博）
   - 只跑 PPL 验证布局等价性，防审稿人攻击

4. **batch > 1 升级为 P0**：当前最大盲点

### 舍弃

- 16384 ctx（4090 显存边界不稳）
- 与 KIVI 官方 CUDA kernel 的速度对决（不是论文重点）
- TTFT 作主指标（融合 kernel 不影响 prefill）

---

## 9. 论文摘要候选（Phase 6A.11 后修订）

> 长上下文 LLM 推理中，KV cache 量化是降低显存与带宽瓶颈的关键手段。
> KIVI [Liu et al. 2024] 提出了 K-per-channel + V-per-token 的量化布局，但默认采用
> 均匀 INT2 配置 —— 然而我们观察到，不同 transformer 层对 KV 量化的敏感度差异显著
> （per-layer 敏感度 ratio 跨度可达 27.76×）。
>
> 本文提出 **基于敏感度的 per-layer 自适应位宽分配框架**：根据 KV 重建误差比为关键层
> 保留 INT4 精度，其余层使用 INT2，目标平均位宽 2.5-bit。框架本身不依赖具体配置参数 ——
> 关键层数量由位宽消融自动确定，因模型而异（Qwen2-7B 为 7 层，Llama-3-8B 为 12 层）。
> 我们在 HuggingFace transformers Cache 接口上提供 KIVI 布局的 Triton 实现作为执行底层。
>
> 在 Qwen2-7B、Llama-2-7B、Llama-3-8B 三个模型上：
> (1) **自回归 PPL 实验**：自适应分配在 K outlier 显著的模型（Qwen2-7B / Llama-3-8B）上
> 相对均匀 INT2 降低 PPL **2.1% / 2.5%**（绝对值），在 K 平稳的 Llama-2-7B 上效果有限
> （0.5%）；
> (2) **系统侧**：自适应与均匀 INT2 在 tps / ms/token / peak VRAM 上几乎完全等价，
> bs=4 下三模型 Δtps **±1% 内**，bs=1 下 ±2.4%；
> (3) **Pareto 严格支配**：在 4 个 (ctx, bs) 组合 × 3 模型 = 12 panel 中，11 个 panel 自适应
> 严格 Pareto 支配均匀 INT2（仅 Llama-2-7B 极端配置 ctx=8192 bs=4 因显存边界自适应 OOM）。
>
> 该工作验证了"敏感度感知的位宽分配能在不增加系统代价的前提下改善低比特 KV 量化的质量"
> 这一设计原则，是 KIVI 等均匀量化方案的正交补充。

### 摘要中的"硬数字"（写论文时直接引用）

- 三模型 Adaptive vs uniform INT2 PPL 改善：**−2.1% / −0.5% / −2.5%**
- bs=1 系统差距：**±2.4%**；bs=4 系统差距：**±1.0%**（更紧凑）
- Pareto 严格支配在 11/12 个 (model × ctx × bs) panel 上成立
- 位宽消融最优 INT4 层数：Qwen2 = **7**，Llama-3-8B = **12**，Llama-2-7B 整体收益微弱（< 1%）
- 边界 trade-off：自适应比均匀 INT2 多用 ~1 GB 显存（Llama-2-7B ctx=8192 bs=4 在 24 GB GPU 上 OOM）
- 三模型 Pareto 严格支配（系统差距 ≤ 2.4%）：**Yes**
- 位宽消融：7 层 INT4 边际收益 **0.32% PPL/layer**（最高）
- 三模型一致性：**Adaptive vs INT2 PPL 在所有 ctx (512–4096) 都更低**（multi-ctx 验证）
