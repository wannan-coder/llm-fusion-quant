# 结果目录说明：Phase 6A.7 KIVI v2 冒烟（kernel 修复成功，但暴露指标问题）

> ⚠ 这是 `--quick` 冒烟（n_samples=3, ctx=2048）。
> ⚠ 主要发现：**v2 kernel 修复成功（生成可读英文）**；但 oracle PPL 指标在排序 INT2 vs Adaptive 上不可靠。

## 1. 关键观察

### Oracle PPL（同 6A.6 协议）

| 配置 | PPL (6A.7 v2) | PPL (6A.6 v1) | 解读 |
|---|---|---|---|
| AWQ + FP16 KV | 2.64 | 2.73 | 上界，符合预期 |
| AWQ + HQQ KV2 | 22.20 | 30.60 | 同位宽 baseline，仍退化（HQQ Python 路径无变化）|
| **AWQ + Fused INT2 v2** | **1.74** | 1094.90 | **质量塌陷被修复**（630× 改善）|
| **AWQ + Fused Adaptive v2** | **2.29** | 1797.95 | **质量塌陷被修复**（786× 改善）|

### 生成文本比较（同一 wikitext-2 prompt，关于唐代诗人）

```
FP16 KV:             "have studied for 15 years, but this is probably an exaggeration.
                      He was a precocious child, and his father's friend, the poet Wang Wei..."
HQQ KV2:             "have have a that " " " " " " , " great , , he he , , a , a , , a..."  ← 退化
Fused INT2 v2:       "have been 'born in a family of scholars', and his father's family was
                      well known for its literary achievements. His father, Du Junsui, was..."
Fused Adaptive v2:   "have been 'born in the year of the ox, and educated in the year of the
                      tiger', which would make his birth year 712. He was a precocious child,
                      and his father's friend, the poet Wang Wei..."  ← 与 FP16 高度相似
```

→ **Adaptive 最接近 FP16**（连"Wang Wei"这个具体人名都对上），INT2 偏离到另一个合理但不同的故事。HQQ KV2 仍然退化。

## 2. Oracle PPL 指标的问题

**Fused INT2 PPL=1.74 < FP16 PPL=2.64 在物理上不可能（量化只会增加噪声）。**
但 v2 kernel 确实在工作（文本可读）。这说明 oracle PPL 指标本身有缺陷：

- 我们的协议：每个配置生成自己的延续，再用 oracle 给**这条延续**打分
- 问题：INT2 量化后的模型倾向于生成**更通用、更可预测**的延续
  （像"His father was a minor official"，避开高信息量的具体名字）
- FP16 oracle 对这种"安全"延续打高概率 → PPL 低
- 但这并不代表"质量更好"，反而可能是"信息量更低"

**结论：当前 oracle PPL 协议无法可靠区分 Fused INT2 和 Fused Adaptive 的质量。** 需要换指标。

## 3. 文件清单

| 文件 | 内容 |
|---|---|
| `comparison.md` | 自动生成的 4 配置 PPL 对比表 |
| `oracle_scores.json` | 各配置 PPL + per-sample PPL + 耗时 |
| `generations/awq_<config>_ctx2048.json` | 各配置生成的 3 个样本 token id |
| `RESULTS_README.md` | 本文件 |

## 4. 与前序结果的对照

| 实验 | 关键数 | 状态 |
|---|---|---|
| 6A.6 v1 fused | Fused INT2 PPL=1094 | ❌ 质量塌陷 |
| **6A.7 v2 fused（本目录）** | **Fused INT2 PPL=1.74，文本可读** | ✓ kernel 修复成功 |
| 但 6A.7 不能排序 INT2 vs Adaptive | INT2 PPL < FP16 PPL（不合理）| ⚠ 指标失效 |

## 5. 下一步候选指标

- **A. 反向 oracle PPL**：固定 FP16 生成的延续，计算每个量化配置对其的 NLL
  → 测"量化模型多大程度能预测 FP16 的选择"，更直接对应"接近 FP16"语义
- **B. 标准 wikitext-2 自回归 PPL**：v1 时崩溃（INT4 PPL=428），但 v2 K-per-channel
  可能恢复到合理范围。这是论文最常用指标
- **C. LongBench 任务准确率**：任务级证据，最强但工作量大

推荐顺序：**B → C**（A 与 oracle PPL 形态接近，可能仍有偏差）

## 6. 一句话结论

**v2 kernel 修复成功（v1 PPL=1094 乱码 → v2 PPL=1.74 可读英文），但需要换更合适的质量指标
来区分 Adaptive 与 INT2。下一步：用 v2 跑标准 wikitext-2 自回归 PPL（先验证它不再崩溃），
作为论文主指标。**
