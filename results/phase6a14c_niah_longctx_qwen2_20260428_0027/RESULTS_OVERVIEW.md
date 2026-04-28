# Phase 6A.14c Qwen2-7B 长 ctx NIAH 综合结果

> 完成时间：2026-04-28 01:05（耗时 39 分钟，远低于 1.3 hr 预估）
> 模型：Qwen2-7B（max_pos=131072）| ctx={16384, 32768} × 5 depths × 3 needles × 3 configs
> 总 trial：90 个（30 trial / config）

---

## 0. 一句话核心结论

**所有 3 个配置在 ctx=16K 和 ctx=32K 上都达到 100% accuracy** ——
v2 KIVI 风格量化（无论 INT2 还是 Adaptive）在 Qwen2-7B 长 ctx 下**完全保留 NIAH 检索能力**。

但**未在 NIAH 上找到 Adaptive vs INT2 的差距**：原本期望"INT2 在 32K 下掉线、Adaptive 救回"，
但 INT2 在 32K 也是满分。**Qwen2-7B 的单 needle NIAH 太简单，不是 KV 量化的瓶颈**。

---

## 1. 整体 accuracy

| 配置 | overall accuracy | 耗时 |
|---|---|---|
| FP16 KV | **1.0000** (30/30) | 660s |
| Fused INT2 v2 | **1.0000** (30/30) | 897s |
| Fused Adaptive v2 | **1.0000** (30/30) | 747s |

→ **全部满分**。Adaptive vs INT2 平均差距 0.000。

## 2. 按 ctx 拆分

| 配置 | ctx=16384 | ctx=32768 |
|---|---|---|
| FP16 KV | 1.000 | 1.000 |
| Fused INT2 v2 | 1.000 | 1.000 |
| Fused Adaptive v2 | 1.000 | 1.000 |

→ ctx=32K 三配置都满分，**没有看到 INT2 在长 ctx 掉线的现象**。

## 3. Per-cell Adaptive vs INT2 差异

| ctx \ depth | 10% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| ctx=16384 Δ | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ctx=32768 Δ | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

**所有 cell Δ = 0**（INT2 满分，Adaptive 也满分，差不出来）。

---

## 4. 论文叙事调整（honest）

### 4.1 ❌ 不要这样写

> "Adaptive 在长 ctx 下显著优于 INT2"（实测三配置 ctx=32K 都 100% accuracy，没有差距）

### 4.2 ✅ 应该这样写（强证据，正面）

> "We extend NIAH to ctx ∈ {16K, 32K} on Qwen2-7B (max_pos=128K). **All three configurations
> (FP16, uniform INT2, Adaptive 2.5-bit) achieve 100% retrieval accuracy across all
> needle depths up to 32K context**, demonstrating that v2 KIVI-style quantization
> preserves long-context retrieval ability even at the most stressful contexts within
> our memory budget. This validates KV quantization as a deployment-safe optimization
> for long-context applications."

→ 转换叙事：从"Adaptive 优势"转为"**v2 量化对 32K 长 ctx 安全**" —— 这是论文工业部署主张。

### 4.3 为什么 NIAH 仍然分不出 Adaptive 和 INT2

可能的解释（按可能性排序）：
1. **Qwen2-7B 在 NIAH 上特别强**（可能比 LLaMA 系列更擅长长 ctx 检索）
2. **单 needle 任务太简单**：模型只需找到唯一明显的 needle 句子，KV 量化误差不影响
3. **3 needles per cell 噪声粒度太粗**：要看到 1-2% 差距需要 100+ trials/cell
4. v2 KV 量化设计良好，确实在 32K 内不破坏 retrieval

要看到 Adaptive 优势需要：
- Multi-needle / distractor NIAH
- RULER benchmark（更复杂的长 ctx 任务）
- 或者**接受现实**：在 wikitext PPL 上有差距，在 NIAH retrieval 上没差距 —— 两者并不矛盾，
  反映方法对不同任务的影响不同

---

## 5. 文件清单

```
phase6a14c_niah_longctx_qwen2_20260428_0027/
├── comparison.md                  对比表 + per-cell Δ
├── all_results.json               全部 raw 数据
├── RESULTS_OVERVIEW.md（本文件）   综合解读
├── heatmaps/                       热图集合（含 README.md）
└── qwen2-7b/
    ├── awq_fp16kv_results.json
    ├── awq_fused_int2_v2_results.json
    └── awq_fused_adaptive_v2_results.json
```

每个 `<config>_results.json` 含：
- `accuracy_grid[ctx][depth]` — 二维 accuracy 网格（全 1.0）
- `per_trial` — 每次 trial 的输入长度、prediction 文本、是否命中

## 6. 与其他 NIAH 实验的关系

| 实验 | 模型 | ctx 范围 | Adaptive vs INT2 整体差距 |
|---|---|---|---|
| 6A.14（主）| 3 模型 | 1024–8192 | Qwen2 +1.7%；Llama 0% |
| **6A.14c（本）** | Qwen2 only | **16K–32K** | **+0.0%**（三配置都满分）|

→ NIAH 在 Qwen2 上：
- 短 ctx（≤8K）有 1 个 cell 显示 Adaptive > INT2
- 长 ctx（16K-32K）三配置全满分，无差距

**结论：NIAH 不是 Adaptive 优势的"决定性证据"**，PPL 才是。论文里 NIAH 的角色应该是
"safety check"（确认量化不破坏 retrieval），而非"core advantage demonstrator"。
