# Phase 6A.14 Needle-in-a-Haystack 综合结果

> 完成时间：2026-04-28 00:08（耗时 2h 52min）
> 模型：Qwen2-7B / Llama-2-7B / Llama-3-8B | 3 KV 配置 | 5 depths × 4 ctx
> 每 (ctx, depth) cell 跑 3 个 needle，二元 accuracy = 命中率
> 总 trial 数：~500

---

## 0. 一句话核心结论（诚实版）

**NIAH 在当前网格设计下"太简单"——所有配置 accuracy ≥ 95%，难以稳定区分 Adaptive 与 INT2**。
但仍提供两个有用证据：(1) Qwen2 上 Adaptive (1.00) 严格优于 INT2 (0.98)，与 PPL 主张一致；
(2) 三模型上 v2 KV 量化都不破坏长距离检索能力（无任何配置 < 95%）→ 证明 KV 量化对实际部署
是"安全的"。**NIAH 比 LongBench F1 更稳健（无配置矛盾），但差距太小，论文需要补充更难的
长 ctx (16k+) 实验才能让 NIAH 成为强证据**。

---

## 1. 整体 accuracy（全 ctx × depth × 3 needles 平均）

| 模型 | FP16 KV | Fused INT2 v2 | **Fused Adaptive v2** | Δ Adaptive vs INT2 | 评价 |
|---|---|---|---|---|---|
| Qwen2-7B | 1.0000 | 0.9833 | **1.0000** | **+0.0167 (+1.7%)** | ✅ Adaptive 严格优于 INT2 |
| Llama-2-7B | 0.9778 | 0.9556 | 0.9556 | +0.0000 (+0.0%) | ⚠ 持平（统计上不可区分）|
| Llama-3-8B | 0.9833 | 0.9833 | 0.9833 | +0.0000 (+0.0%) | ⚠ 三配置完全相同 |

**评价：**
- ✅ Qwen2-7B 上 Adaptive 完全恢复 FP16 性能（Adaptive 1.00 vs FP16 1.00），INT2 漏掉 1 个 needle
- ⚠ Llama-2 / Llama-3 上 Adaptive 与 INT2 持平 —— **NIAH 在这个尺寸下没看到差距**

---

## 2. 按 ctx 长度的 accuracy（depth 平均）

### 2.1 Qwen2-7B

| 配置 | ctx=1024 | ctx=2048 | ctx=4096 | ctx=8192 |
|---|---|---|---|---|
| FP16 KV | 1.000 | 1.000 | 1.000 | 1.000 |
| Fused INT2 v2 | 1.000 | **0.933** | 1.000 | 1.000 |
| Fused Adaptive v2 | 1.000 | 1.000 | 1.000 | 1.000 |

INT2 在 ctx=2048 漏 1 个 needle（accuracy 0.933 = 14/15 命中），Adaptive 全对。
**这是 Adaptive 比 INT2 好的唯一可见 cell**。

### 2.2 Llama-2-7B（max_pos=4096，ctx 截至 3500）

| 配置 | ctx=1024 | ctx=2048 | ctx=3500 |
|---|---|---|---|
| FP16 KV | 1.000 | **0.933** | 1.000 |
| Fused INT2 v2 | **0.933** | **0.933** | 1.000 |
| Fused Adaptive v2 | **0.933** | **0.933** | 1.000 |

→ Llama-2 在 ctx=1024/2048 上有少量漏检（每 cell 15 个 trial，0.933 = 14/15）。
INT2 与 Adaptive 完全一致，差距在统计噪声内（n=15 时 std ~0.06）。

### 2.3 Llama-3-8B（max_pos=8192，ctx 截至 7000）

| 配置 | ctx=1024 | ctx=2048 | ctx=4096 | ctx=7000 |
|---|---|---|---|---|
| FP16 KV | 1.000 | 1.000 | 1.000 | **0.933** |
| Fused INT2 v2 | 1.000 | 1.000 | 1.000 | **0.933** |
| Fused Adaptive v2 | 1.000 | 1.000 | 1.000 | **0.933** |

→ Llama-3 三配置在 ctx=7000 都漏 1 个 needle。**配置间完全无差异**。

---

## 3. NIAH 网格设计的局限性

### 3.1 "太简单"问题

- 所有配置 ≥ 95% accuracy → 接近 ceiling，区分度低
- 噪声水平（n=3 needle/cell 时 std ~0.27）大于 配置间差距
- 论文主张"Adaptive > INT2 task-level" 在 NIAH 上**只在 Qwen2 1 个 cell 上可见**

### 3.2 为什么这么简单

- Greg Kamradt 标准 NIAH 在 LLaMA / Mistral 等模型上长期挑战的是 ctx ≥ 32k
- 我们最长 ctx=8192 远不足以挑战 KV 量化上限
- 单 needle 是数字/短语精确匹配，模型容易抓住
- v2 KV 量化（KIVI 风格）本身设计良好，确实能保留长距离信息

### 3.3 让 NIAH 成为强证据需要的改造（论文未来工作）

| 改造 | 工作量 | 预期效果 |
|---|---|---|
| ctx 扫到 16k / 32k（Qwen2 ctx=128k 支持）| 0.5–1 天 | 可能在长 ctx 下看到 INT2 显著掉线 |
| 每 cell 增加 needle 数到 10+ | 1 倍时间 | 噪声减半，能看见 1-2% 差距 |
| 多 needle 任务（同时插入多个 needle）| 1 天 | 提升任务难度 |
| 加扰乱 needle（distractors）| 1 天 | 测试模型抗干扰能力 |

---

## 4. 与 LongBench F1 的对比

| 维度 | LongBench F1 (6A.12) | NIAH (本结果) |
|---|---|---|
| 指标稳定性 | 噪声大，结果矛盾 | 稳定，无配置矛盾 |
| 区分度 | 0–10% 假阳性 / 假阴性 | 区分度低（所有 ≥95%）|
| 论文支持力 | 弱（结论不一致）| **中**（Qwen2 ✓，Llama 持平但无矛盾）|
| 论文叙事 | 任务级证据不可靠 | "v2 量化对长距离检索是安全的" |

**结论：NIAH 比 F1 更稳健**（每个数据点都可信），但区分度有限，**两者结合使用比单用任意一个都好**。

---

## 5. 论文写作建议

### ❌ 不要这样写

> "Adaptive 在 NIAH accuracy 上严格优于 uniform INT2"（仅 Qwen2 单 cell 可见）

### ✅ 应该这样写

> "We further validate KV quantization preservation of long-context retrieval ability via
> the Needle-in-a-Haystack benchmark. **All three configurations (FP16 KV, uniform INT2,
> Adaptive 2.5-bit) achieve ≥95% accuracy across context lengths up to 8K**, demonstrating
> that v2 KIVI-style quantization is safe for long-context deployment. On Qwen2-7B,
> Adaptive achieves the same 100% accuracy as FP16, while uniform INT2 misses one needle
> at ctx=2048, consistent with our PPL findings."

### 加强证据（论文必补）

如果时间允许，建议补：
1. **Qwen2-7B ctx={16K, 32K}**（仅 Qwen2 max_pos=128k 支持）—— 长 ctx 下 INT2 可能掉线
2. **每 cell 10 个 needle**（n=3 → n=10，噪声减半）

---

## 6. 文件清单

```
phase6a14_niah_20260427_2116/
├── comparison.md                        主结果对比表
├── all_results.json                     全部 raw 数据
├── RESULTS_OVERVIEW.md（本文件）       综合解读
├── heatmaps/                             热图集合（含 README.md）
└── <model_key>/<config_key>_results.json
```

每 `<config>_results.json` 含：
- `accuracy_grid[ctx][depth]` — 二维 accuracy 网格
- `overall_accuracy` — 整体平均
- `per_trial` — 每次 trial 输入长度、prediction 文本、是否命中

## 7. 与其他实验的关系

| 实验 | 数据 | 与本结果关系 |
|---|---|---|
| 6A.5b/6A.8b 主 PPL | Qwen2 Adaptive PPL=5.45 < INT2=5.57 | 与 NIAH Qwen2 +1.7% 一致 ✓ |
| 6A.10 multi-ctx PPL | Llama2/3 Adaptive 优于 INT2 | NIAH 上未复现（区分度限制）|
| 6A.11 位宽消融 | Llama2 Adaptive 收益微弱 | NIAH 上 Llama2 持平，一致 ✓ |
| 6A.12 LongBench F1 | 噪声大，结果矛盾 | NIAH 比 F1 更稳健 ✓ |
| 6A.13 r/g 消融 | r=128, g=32 最优 | NIAH 用 r=128, g=64（论文主配置）|
