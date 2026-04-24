# 实验计划 v2：HF 后端下 W4A16 + 融合自适应 KV 量化

> 日期：2026-04-24
> 后端：仅 HuggingFace（vLLM 列入 future work，因 vLLM 当前不支持自定义融合 kernel）
> 模型：Qwen2-7B（首要），Llama2-7B 或 Mistral-7B（次要，仅做斜率验证）
> 硬件：单卡 RTX 4090

---

## 1. 论文主张（一句话定义全文）

**在 HF 推理后端中，融合 KV kernel 把"位宽差异"从 decode 关键路径中消除，使得 Adaptive 2.5-bit 与均匀 INT2 在系统开销上几乎重合（tps/latency/VRAM 差 <5%），但 Adaptive 在生成质量上显著更优 —— 即在 Pareto 前沿上同时占优。**

定量目标（成功标准）：

| 指标 | 目标 |
|---|---|
| Fused INT2 vs HQQ-Python KV2 decode tps | **≥ +15%**（已有 +10–20%，需稳定化） |
| Fused INT2 vs HQQ-Python KV2 ms/token (avg) | **≥ −12%** |
| Fused Adaptive vs Fused INT2 tps gap | **≤ 5%**（"相近系统开销"的量化定义） |
| Fused Adaptive vs Fused INT2 oracle PPL gain (ctx≥2048) | **≥ 25%** 相对降低（已有 30–42%，需复现+稳健化） |
| Fused Adaptive vs HQQ-Python KV2 ctx_max @ 24GB | **≥ 1.3×** 可运行上下文长度 |

---

## 2. 主线实验（必做，论文图 1–3）

### Exp-A：核心 Pareto 图（论文图 1，最重要）

**目的：** 一张图同时证明系统对等 + 质量占优。

横轴：oracle PPL（越低越好）
纵轴：decode tokens/s（越高越好）
点：5 个配置 × 2 个 ctx (2048, 8192) × bs∈{1,4}

配置：
1. AWQ + FP16 KV（右上参考点）
2. AWQ + HQQ KV2（旧基线）
3. AWQ + HQQ Adaptive 2.5-bit
4. AWQ + **Fused INT2**
5. AWQ + **Fused Adaptive 2.5-bit**（目标点：右上角逼近 FP16）

**预期形态：** Fused Adaptive 在 (PPL, tps) 平面上严格支配 Fused INT2 与 HQQ KV2。

### Exp-B：系统指标 vs 上下文长度（论文图 2）

固定 bs=1，扫 ctx ∈ {512, 1024, 2048, 4096, 8192, 16384*}（*若可运行）
4 条曲线（去掉 FP16 KV，因长 ctx OOM）：HQQ KV2 / HQQ Adaptive / Fused INT2 / Fused Adaptive

记录：tps、avg ms/token、p50/p95 ms/token、peak VRAM

**预期：** Fused 两条曲线随 ctx 增长保持稳定的 +15–20% 优势，且彼此几乎重合。

### Exp-C：OOM 边界（论文图 3，副线 2 支撑）

固定显存 24GB，扫 (ctx, bs) 网格 → 热图，颜色 = 是否可运行 + tps。

**预期：** Fused Adaptive 与 Fused INT2 边界几乎相同，且都比 HQQ KV2 更宽。

---

## 3. 机制解释（必做，论文图 4，支撑副线 1）

### Exp-D：Kernel-level Time Breakdown

每个 decode step 用 CUDA event 分解：t_pack / t_unpack / t_dequant / t_attention / t_other

对比 4 个配置 × ctx ∈ {2048, 8192}。

**预期结论可写：** "HQQ 路径中 unpack+dequant 占 X% decode 时间；融合后降到 Y%，使得 INT2 与 2.5-bit 的位宽差异被吸收 → Adaptive 不再有系统惩罚。" 这是 Exp-A 结论的因果解释，缺它论文站不住。

---

## 4. 消融（选做，论文 §5）

### Exp-E：Residual Window r ∈ {0, 64, 128, 256}
横轴 r，左纵轴 tps，右纵轴 oracle PPL。

### Exp-F：Group Size g ∈ {32, 64, 128}
观察对 Qwen2 outlier（layer0 max_abs=167）的鲁棒性 + 系统开销。

### Exp-G：INT4 保留层数比例（自适应策略本身）
当前 7/28 层 INT4（2.5-bit 等效）。扫 {0, 4, 7, 12} 层 → 平均位宽 vs 质量曲线。
**这条消融直接支持"自适应策略支持更激进的低比特配置"的主张。**

---

## 5. 质量验证（必做，去掉"辅助"标签）

质量是主张的一半，不能只靠 oracle PPL。

- **必做：** LongBench 子集（NarrativeQA, Qasper, GovReport — 选 3 个 4k–8k token 任务）
- **必做：** WikiText-2 PPL（teacher-forcing，对齐 GPTQ/AWQ 论文设置）—— 但需注明它对 KV 量化不敏感，仅证明权重量化未受影响
- **必做：** Oracle PPL（已有方法，复现稳健化，ctx=512/2048/4096）
- **可选：** Needle-in-haystack（如时间允许）

---

## 6. 第二模型扩展（必做，1 个即可）

Need.md 要求两个模型对比斜率。建议 Llama2-7B（KV cache outlier 比 Qwen2 温和，可验证"Qwen2 极端 outlier 不是论文成立的特例条件"）。

只跑 Exp-A + Exp-B 简化版（ctx ∈ {2048, 8192}, bs=1）。

---

## 7. 执行顺序与时间预算

| 阶段 | 内容 | 估时 |
|---|---|---|
| W0 | 统一 benchmark 脚本（固定 seed/warmup/prompt 模板，3 次重复取均值±std） | 2 天 |
| W1 | Exp-A + Exp-B（主结果，先跑 ctx∈{512,2048,8192}, bs∈{1,4}） | 3 天 |
| W2 | Exp-D（机制解释，profiling） | 2 天 |
| W3 | Exp-C（OOM 边界扫描） | 2 天 |
| W4 | LongBench + Oracle PPL 复现 | 3 天 |
| W5 | Exp-E/F/G 消融 | 4 天 |
| W6 | 第二模型扩展 | 3 天 |
| W7 | 出图 + 写作 | 1 周 |

---

## 8. 与 GPT plan 的差异（明确取舍）

**采纳：**
- 固定 AWQ + HF 后端的对比矩阵（5 个配置）
- 全 ctx × batch 扫描结构
- Phase C 的 kernel time breakdown（关键机制证据）
- 重复 3 次 + 报告 std 的稳健化做法
- 把 vLLM 明确放进 future work
- 风险 3 的"在固定质量下比 tps、固定系统下比质量"框架（即 Pareto）

**修改：**
- **质量不再是辅助指标**，是主张的另一半 —— 加入 LongBench 必做
- **主指标改为 Pareto 图**，而不是单一 tps 数字 —— 才能支撑"相近系统开销 + 更优质量"的核心主张
- **去掉 TTFT 作为主指标**（融合 kernel 不影响 prefill；TTFT 仅作 sanity check 在附录）
- 加入 **Exp-G 自适应位宽消融**（GPT plan 没有），直接支撑"支持更激进低比特"的主张
- 加入第二模型（Need.md 要求）

**舍弃：**
- 16384 ctx 列入 stretch goal，不作必做（4090 显存边界不稳）
- "未来 vLLM" 段不在论文实验里展开

---

## 9. 论文摘要候选（写作前的目标定位）

> 长上下文 LLM 推理中，KV cache 量化是降低显存与带宽瓶颈的关键手段，但在通用 HuggingFace 推理后端中，朴素 KV pack/unpack/dequant 的 Python 开销使得低比特带宽收益难以兑现，且均匀 INT2 量化伴随明显质量损失。本文提出在 AWQ W4A16 权重量化主干上，使用 Triton 融合 KV kernel 联合执行 KV pack/unpack/反量化操作，并采用基于敏感度的自适应 2.5-bit KV 量化策略。在 Qwen2-7B 上的实验表明，融合 kernel 相对朴素 HQQ 路径在 8K 上下文下提升 decode 吞吐 19%；更重要地，**融合后 Adaptive 2.5-bit 与均匀 INT2 在系统开销上差距不足 5%，但生成质量（oracle PPL）相对降低 30% 以上**，在系统-质量 Pareto 前沿上同时占优。该结果验证了"在融合执行下，自适应位宽分配可在不付出系统代价的前提下采用更激进的低比特配置"这一设计原则。
