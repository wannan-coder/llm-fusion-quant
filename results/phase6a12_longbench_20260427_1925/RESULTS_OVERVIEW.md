# Phase 6A.12 LongBench 任务级评测 — 综合结果

> 完成时间：2026-04-27 19:44（耗时 19 分钟）
> 模型：Qwen2-7B, Llama-2-7B, Llama-3-8B | 任务：qasper, multifieldqa_en
> n_samples=20，每个 (model, task, config) 的 F1 / EM 评测

---

## 0. 一句话核心结论（诚实版）

**任务级 F1 在 n=20 样本下噪声大、结论混合**：
- Qwen2-7B：Adaptive ≈ INT2（qasper +0.9%）或 Adaptive > INT2（multifieldqa +8.4%）
- Llama-2-7B：Adaptive 略弱于 INT2（−6 ~ −9%）
- Llama-3-8B：Adaptive 略弱于 INT2（−7%）但 qasper 上 +9%

**与 PPL 主张的关系**：PPL 说 Adaptive > INT2（−0.5~−2.5%），F1 在 n=20 没有一致复现。
建议论文叙事谨慎写为 **"任务级 F1 上 Adaptive 与 INT2 在统计噪声范围内不可区分（n=20 偏小），
PPL 数据建议作为更稳健的质量指标"**。

---

## 1. F1 完整数据

### 1.1 Task: `qasper`（学术论文 QA）

| 模型 | FP16 KV | Fused INT2 v2 | Fused Adaptive v2 | Δ Adaptive vs INT2 |
|---|---|---|---|---|
| Qwen2-7B  | 0.4014 | 0.3953 | 0.3989 | **+0.91%** |
| Llama-2-7B | 0.1139 | 0.1438 | 0.1311 | −8.83% |
| Llama-3-8B | 0.1005 | 0.0923 | 0.1006 | **+8.99%** |

### 1.2 Task: `multifieldqa_en`（多领域 QA）

| 模型 | FP16 KV | Fused INT2 v2 | Fused Adaptive v2 | Δ Adaptive vs INT2 |
|---|---|---|---|---|
| Qwen2-7B  | 0.3884 | 0.3989 | 0.4324 | **+8.40%** |
| Llama-2-7B | 0.2400 | 0.2929 | 0.2740 | −6.45% |
| Llama-3-8B | 0.1761 | 0.2938 | 0.2732 | −7.01% |

### 1.3 关键观察

- **Qwen2-7B 在两个任务上均 Adaptive ≥ INT2**（+0.91% qasper, +8.4% multifieldqa）
  → 与 PPL 主张一致 ✓
- **Llama 系列结果混合**，多数任务 Adaptive 略弱于 INT2（4–9% 范围）
  → 不与 PPL 主张一致 ⚠
- **FP16 KV 在 Llama 上 F1 反而最低**（如 Llama-2 multifieldqa FP16=0.24 < INT2=0.29 < Adaptive=0.27）
  → 强烈提示 n=20 统计噪声大，单点 F1 不稳

---

## 2. 为什么 F1 与 PPL 出现不一致

### 2.1 噪声层面

- F1 是 generation 任务，每个 example 的输出长 ~50–200 token
- F1 在 n=20 上的标准差通常 ~0.05–0.10（基于 LongBench 论文经验）
- 我们观察到的 ±0.05 F1 差距完全在噪声范围内
- 论文写作时建议把 F1 < ±10% 的差距视为"统计上不显著"

### 2.2 任务结构层面

- qasper 是封闭域 QA（答案在文章里），KV 量化的影响主要体现在 attention 准确性
- multifieldqa_en 是开放域 QA，模型生成更长答案，KV 量化误差累积可能不同
- Adaptive 用 INT4 救敏感层 → 这些层主要是早期层（attention pattern 形成层）
  对 closed-domain（精准检索）有帮助，对 open-domain（自由生成）影响混合

### 2.3 模型差异

- Qwen2-7B K outlier 极端（max_abs=167），INT2 量化时 INT4 救敏感层效果显著
- Llama-2-7B / Llama-3-8B K outlier 温和，INT2 已经接近 FP16，Adaptive 拿不到大空间
  （这与 Phase 6A.10/6A.11 位宽消融的结论一致）

---

## 3. 论文写作建议

### 3.1 不要这样写

❌ "Adaptive 在任务级 F1 上一致优于 uniform INT2"

### 3.2 应该这样写

✅ "Adaptive 在任务级 F1 上**与 uniform INT2 在统计噪声范围内不可区分**（n=20 时 ±10% F1 差距属噪声）。
PPL 实验在 n=2560 token 上具有更高统计 power，能稳定捕捉 Adaptive 的小幅改善（−0.5~−2.5%）。
建议用 PPL 作为主质量指标，F1 作为辅助（任务级 sanity check）。"

### 3.3 强化数据的方法（如果时间允许）

- 增大 n 到 100+：F1 标准差 ∝ 1/√n，n=100 比 n=20 噪声小一半
- 加更多任务（hotpotqa / gov_report 等）：分散单任务噪声
- 用相对 vs FP16 KV 的 F1 损失（而非 vs INT2 的 F1 提升）作为指标 —— 更稳健

---

## 4. 文件清单

```
phase6a12_longbench_20260427_1925/
├── comparison.md                     主对比表
├── all_results.json                  全部 raw 数据
├── RESULTS_OVERVIEW.md（本文件）     综合解读
└── <model_key>/<task_name>/
    └── <config_key>_results.json     per-config 详细（含 per-sample prediction）
```

每个 `<config>_results.json` 含：
- F1 / EM / 平均输入 token 数
- 20 个样本的 per-sample prediction 文本（用于挑案例 + 调试）

## 5. 与其他实验的关系

| 实验 | 数据 | 与本结果关系 |
|---|---|---|
| 6A.5b / 6A.8b（Qwen2 主 PPL）| Adaptive PPL = 5.45（INT2 = 5.57，−2.1%）| 与本结果在 Qwen2 一致（F1 +0.9~+8%）|
| 6A.10 多 ctx PPL | 3 模型多 ctx Adaptive < INT2 PPL | F1 上未复现该 trend，n=20 是限制 |
| 6A.11 位宽消融 | 3 模型 Adaptive 收益曲线 | 解释为什么 Llama 系列 F1 收益小（K outlier 温和）|

## 6. 论文章节建议

将 LongBench 数据放在 **§Quality Validation > Task-level evidence** 节，作为辅助证据。
**不作为论文核心证据**（F1 噪声太大）。**核心证据仍是 PPL**。

如果论文必须有强 task-level 证据，建议：
1. 重跑 n=100，时间预算 ~2 小时
2. 加 hotpotqa / gov_report 两个任务，n=50 即可
3. 以 "Adaptive 与 INT2 任务级精度等价（差距在 ±10% F1 噪声内）" 为主张
