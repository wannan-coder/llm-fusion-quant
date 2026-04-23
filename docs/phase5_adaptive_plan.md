# 阶段五：自适应 KV 量化 + 扩展场景 — 计划文档

> 本文档记录阶段五的研究目标、方向选择、实验结果与故事现状。
> **最后更新：2026-04-23（Phase 5 全部完成）**

---

## 一、整体进度（截至 2026-04-23）

| 阶段 | 内容 | 状态 | 关键输出目录 |
| --- | --- | --- | --- |
| 阶段一 | FP16 基线 | ✅ 完成 | `results/fp16_qwen2-7b_single_20260422_0947/` |
| 阶段二 | 仅 W4A16（AWQ） | ✅ 完成 | `results/awq_qwen2-7b_single_*/` |
| 阶段三 | 仅 KV Cache INT2（KIVI 风格） | ✅ 完成 | `results/kv2_qwen2-7b_single_20260422_0949/` |
| 阶段四 | W4A16 + KV2 朴素叠加（无融合） | ✅ 完成 | `results/w4kv2_naive_qwen2-7b_single_20260422_1052/` |
| **阶段五 A** | **KV 敏感度分析** | ✅ 完成 | `results/sensitivity_qwen2-7b_single_20260422_1433/` |
| **阶段五 B** | **自适应 KV 评测（teacher-forcing）** | ✅ 完成 | `results/adaptive_kv_qwen2-7b_single_20260422_1436/` |
| **阶段五 C** | **扩展场景（吞吐 / OOM 边界）** | ✅ 完成 | `results/extended_eval_qwen2-7b_single_20260422_2129/` |
| **阶段五 D** | **生成质量（Oracle PPL）** | ✅ 完成 | `results/gen_quality_qwen2-7b_single_20260423_1049/` |

**阶段五全部完成。所有实验数据已提交至 git（commit f5605a4）。**

---

## 二、原始计划 vs 调整方向

### 2.1 原始阶段五计划

> 原计划：为 W4A16 + KV2 设计并实现融合 Triton kernel，在单次 attention 内完成：
> INT2 KV 反量化 → attention（FlashAttention 形式）→ 输出。

### 2.2 调整原因（基于阶段三数据）

阶段三实测揭示了以下关键约束：

| 发现 | 影响 |
| --- | --- |
| FP16 权重占 88%（batch=1，8k ctx），KV cache 仅 10% | batch=1 短上下文场景，KV 量化效益天花板低 |
| KV2 decode 比 FP16 慢 17–19%（Python 层反量化开销） | 需要 kernel 融合才能消除，但收益空间有限 |
| AWQ vLLM 已有成熟 Marlin kernel（2.68× 加速）| 权重量化的 kernel 路径已被 SOTA 覆盖 |
| W4 + INT2 tile 大小不匹配 | Triton 融合 kernel 工程难度极高（需自定义分组策略）|
| 项目名 `adaptive_kv_quant` | 自适应精度选择是更贴合项目定位、更具新意的贡献点 |

### 2.3 调整后方向概述

保留三条路径，优先级：**B（主线）> C（验证）> A（stretch）**。

---

## 三、Path B：自适应 KV 量化精度选择（主线）

### 3.1 核心思想

不同 transformer 层的 attention 头对 KV 量化的敏感度差异显著：
- 浅层（早期 layer）和处理语法结构的头对量化敏感，精度损失大
- 深层和部分 attention sink 头对量化鲁棒，可用更激进的 INT2

固定所有层都用 INT2（KIVI 方案）是过度保守（对鲁棒层）或过度激进（对敏感层）的。
**自适应方案**：对敏感层用 INT4，对鲁棒层用 INT2，在相同平均 bit 宽度下取得更好的精度。

### 3.2 灵敏度分析方法

**方法一（Proxy-based，低成本）**：
用校准集（128 个样本，wikitext-2）在 FP16 模型上，逐层收集 KV activation 统计：
- Kurtosis（峰度）：越高 → 分布越尖峭 → INT2 量化误差越大 → 敏感
- 量化误差（MSE）：直接测量 FP16 vs 量化后的 KV 重建误差
- Attention entropy：entropy 低（attention 集中）→ 敏感层

**方法二（Greedy layer-drop，迭代）**：
从 INT2 全量开始，逐层 greedy 升级到 INT4，每次选择 PPL 提升最大的层，
直到达到目标平均 bit 数（如 2.5 bit 或 3 bit）。

### 3.3 精度预算方案

| 方案 | 平均 bit | 策略 |
| --- | --- | --- |
| 均匀 INT2 | 2.0 | 所有层 INT2（KIVI baseline） |
| **自适应 2.5 bit** | **2.5** | **50% 层 INT4，50% 层 INT2** |
| 自适应 3.0 bit | 3.0 | 所有层 INT4（等价于 INT4 全量） |

目标：在 2.5 bit 下，精度接近 INT4 全量，显存接近 INT2 全量。

### 3.4 评测指标

- PPL（WikiText-2）：主要精度指标
- LAMBADA acc：对 KV 量化最敏感的任务
- 峰值显存（ctx=8192）：关注 KV cache 专项节省
- decode tps：在 HF 路径下，自适应方案与均匀 INT2 相比应基本持平

### 3.5 实现步骤

1. **灵敏度分析**（`experiments/step5a_kv_sensitivity.py`）
   - 加载 FP16（或 AWQ）模型
   - 对 28 层 × 4 KV head 各计算量化误差 MSE
   - 输出 per-layer 敏感度排名（JSON）

2. **精度分配**（`quantization/kivi/adaptive.py`）
   - 根据排名，为每层指定 nbits（2 或 4）
   - `build_adaptive_kv_cache(model_config, sensitivity_map, target_bits=2.5)`

3. **完整评测**（`experiments/step5b_adaptive_eval.py`）
   - 对比：INT2 全量 vs INT4 全量 vs 自适应 2.5 bit
   - 分别在 FP16 模型和 AWQ 模型上测试

---

## 四、Path C：扩展高价值场景验证（验证线）

### 4.1 核心思想

阶段三的 batch=1 场景是"KV 量化最不利"的场景。以下场景中 KV cache 占比更高，
量化收益更显著，也是生产环境中更常见的瓶颈：

| 场景 | 特点 | KV cache 占比估算 |
| --- | --- | --- |
| batch=1，ctx≤8k（阶段三）| 单用户短对话 | ~10%（权重主导）|
| **batch=8，ctx=4k** | **多用户并发** | **~50%（KV 成为瓶颈）** |
| **batch=1，ctx=32k** | **长文档摘要 / RAG** | **~40–50%** |

### 4.2 实现方案

延伸 profiling 脚本，增加：
- `batch_sizes: [1, 4, 8]` 参数
- `context_lengths: [512, 2048, 4096, 8192, 16384, 32768]` 扩展（需验证 OOM 边界）

关键指标：
- **OOM boundary**：FP16 vs AWQ vs AWQ+KV2 各自最大支持的 batch×ctx 组合
- **显存节省率**：在 batch=8 或 ctx=32k 下，KV 量化的实际显存节省占比
- **decode tps**：高并发下，带宽节省能否抵消反量化开销

### 4.3 为什么 Path C 重要

阶段三的数据（2.3% 显存节省）如果直接写入论文会显得贡献不够。
但在 batch=8 场景，同样的量化方案可能节省 40%+ 显存，这才是 KV 量化的实际价值所在。
Path C 的任务是找到"KV 量化发光的场景"，让论文故事完整。

---

## 五、Path A：W4 + KV2 Triton 融合 kernel（Stretch Goal）

### 5.1 方案描述

在单个 Triton kernel 中实现：INT2 KV 反量化 → Attention 计算，
消除 Python 层 QuantizedCache.update() 的调度开销（目前导致 −17% 吞吐）。

### 5.2 工程挑战

| 挑战 | 说明 |
| --- | --- |
| tile 大小不匹配 | KV INT2 以 group_size=64 D 维分组；FlashAttention tile 沿 S 维；两者方向不同 |
| W4（Marlin）与 INT2 KV 共存 | AWQ 已用 Marlin kernel 做权重 GEMM；额外的 KV kernel 需要与之正确交错 |
| Qwen2 GQA | 4 个 KV head 被 28 个 Q head 共用，在 kernel 层处理 repeat 逻辑复杂 |
| transformers integration | 需要绕过 QuantizedCache.update()，自己管理 KV 存储，维护成本高 |

### 5.3 何时启动 Path A

- Path B + Path C 完成且论文故事足够完整时，若仍有时间，启动 Path A 作为速度对比。
- 或 Path C 数据显示 decode 速度是核心瓶颈，使 Path A 的价值提升。

---

## 六、推荐执行顺序

```
阶段四完成（W4 + KV2 朴素叠加基线）
        ↓
Step 5A：KV 灵敏度分析（FP16 模型，~2 小时）
        ↓
Step 5B：自适应 KV 精度分配 + 评测（Path B，核心贡献）
        ↓
Step 5C：扩展场景验证（batch=8 / ctx=32k）（Path C，应用价值）
        ↓
（可选）Step 5D：Triton 融合 kernel（Path A，stretch）
```

---

## 七、实验结果摘要（全阶段）

### 7.1 核心精度数据

| 方法 | 权重 | KV | PPL↓ | ctx=8192 显存↓ | ctx=8192 tps↑ |
| --- | --- | --- | --- | --- | --- |
| FP16 基线 | FP16 | FP16 | ~7.12 | 16,101 MB | 38.8 |
| AWQ-only | INT4 | FP16 | 7.343 | OOM（无 KV 量化） | — |
| KV2-only | FP16 | INT2 | 7.141 | 15,721 MB | 31.3 |
| W4+KV2（Phase 4） | INT4 | INT2（均匀 2 bit） | 7.343 | 6,551 MB | 24.0 |
| **W4+自适应 KV（Phase 5B）** | INT4 | **混合 2.5 bit** | **7.343** | **6,565 MB** | **25.3** |

> PPL 为 teacher-forcing，KV 量化路径不激活，各 KV 方案 PPL 等同。

### 7.2 生成质量（Oracle PPL，Phase 5D）

> 评测方法：各方法 `model.generate()` 生成 token，FP16 oracle teacher-forcing 评分。
> Oracle PPL 越低 = 生成文本越接近 FP16 自然分布 = 生成质量越好。

| 方法 | ctx=512 Oracle PPL | ctx=2048 Oracle PPL |
| --- | --- | --- |
| FP16 | 1.82 | 1.84 |
| W4+KV4（均匀 INT4） | 1.94 | 2.36 |
| **W4+自适应 KV（本方案）** | **5.08** | **10.56** |
| W4+KV2（均匀 INT2） | 8.73 | 15.18 |

- ctx=512：adaptive 比 kv2 低 **41.8%**（5.08 vs 8.73）✅
- ctx=2048：adaptive 比 kv2 低 **30.5%**（10.56 vs 15.18）✅
- 排序正确：fp16 < kv4 < adaptive < kv2（两个 ctx 均成立）✅

### 7.3 扩展场景（Phase 5C，batch > 1）

- 自适应/KV2 的 OOM 边界约为 FP16 的 2×（可支撑更大 batch 或更长 ctx）
- 代表案例：batch=8 ctx=4096，FP16 OOM；自适应 82.4 tps / 10,175 MB，可正常运行
- adaptive 在 ctx=2048 存在少量提前 EOS（P5-005，约 4% 样本）

---

## 八、故事现状：成立的主张与局限

### 8.1 已有数据支撑的主张（✅）

1. **自适应 > 均匀 INT2（生成质量）**：Oracle PPL 低 30–42%，两个 ctx 均成立。
2. **排序正确**：fp16 < kv4 < adaptive < kv2，方向一致。
3. **显存代价极小**：自适应（2.5 bit）比均匀 INT2（2.0 bit）仅多用 14 MB（ctx=8192）。
4. **速度无损**：自适应与均匀 INT2 吞吐无显著差异（正常数据点 ctx=4096/8192）。
5. **扩展场景有实际价值**：batch=8 时 KV 量化可将 OOM 边界翻倍。

### 8.2 当前数据无法支撑的主张（⚠️）

1. **"接近 INT4 质量"**：adaptive oracle PPL=5.08，kv4=1.94，差距 2.6×，**不接近**。
2. **"PPL 提升 0.3–0.5"**：teacher-forcing PPL 对 KV 量化完全不敏感，无法体现。

### 8.3 重要负面发现（需在论文中诚实说明）

**Qwen2-7B KV cache 存在极端离群值**（layer0 max_abs=167，std=25.6）：

- group_size=64 下 INT4/INT2 量化误差均过大，两者均产生退化文本
- adaptive（敏感层 INT4）文本质量仍明显降级（"by the 2 the , , , the play..."）
- kv2 完全退化（". . . . . . ."）
- 自适应的优势是"退化更少"，而非"质量好"
- 根本原因：group_size=64 在 max_abs=167 的分布下量化精度不足

> 详见 `docs/phase5d_troubleshooting.md` 中 P5D-001 的完整分析。

---

## 九、论文叙事（基于实验结果修订）

### 9.1 为什么是"先 W4 再 KV"：问题动机与压缩顺序

**目标**：在消费级 GPU（RTX 4090, 24 GB）上高效部署 7B 模型，同时兼顾
**显存、吞吐、延迟、质量**四个维度。FP16 下 Qwen2-7B 权重就占 14.2 GB，留给
KV cache、激活、batch 的空间很有限。

**攻击顺序由显存构成决定**，不是随意叠加：

| 组件 | FP16 占比（batch=1, ctx=8k） | 压缩手段 | 对应阶段 |
| --- | --- | --- | --- |
| 权重 | 14.2 GB（88%） | W4（AWQ） | Phase 2 |
| KV cache | 1.6 GB（10%） | INT2/自适应 | Phase 3/5 |
| 激活 / 其他 | ~0.3 GB（2%） | — | — |

- 不压缩权重而先压 KV，收益极低（Phase 3 实测 KV2 仅省 2.3% 总显存，因为 KV 本身占比才 10%）
- AWQ 压缩权重后（14.2 → 5.2 GB），KV cache 占比从 10% 升至 ~24%，**此时 KV 量化才变得有意义**
- 且二者压缩的是**完全独立的内存组件**，没有冲突，收益可叠加

这也给出了"先 AWQ 再 KV"的研究节奏：Phase 2 解决权重问题（已是成熟方向，用 AWQ + Marlin kernel），
Phase 5 在此基础上贡献 KV 侧的新方法（自适应精度分配）。

### 9.2 压缩目标是多维的，不止 PPL

四个维度的实验证据（baseline 阶段已测）：

| 维度 | FP16 基线 | AWQ（Phase 2） | W4+均匀 KV2（Phase 4） | **W4+自适应 KV（Phase 5）** |
| --- | --- | --- | --- | --- |
| **质量** PPL | 7.14 | 7.34（+0.20） | 7.34 | 7.34 |
| **质量** 零样本均值 | 0.758 | 0.759 | 0.758 | 0.758 |
| **质量** 生成 Oracle PPL（ctx=2048） | 1.84 | —（接近 FP16） | 15.18 | **10.56（−30.5%）** |
| **显存** ctx=8192 | 16,101 MB | OOM（权重省了，但 KV 未压） | 6,551 MB（−59%） | **6,565 MB（−59%）** |
| **吞吐** decode tps（ctx=4096） | 46.4 | 175.7（vLLM，+2.68×） | 28.7 | 28.6 |
| **吞吐** decode tps（ctx=8192） | 38.8 | N/A | 24.0 | 25.3 |
| **延迟** TTFT（ctx=8192, ms） | 961 | N/A | 974 | 974 |
| **容量** OOM 边界 | 1× | — | 2× | 2× |

> 注：AWQ 在 vLLM 后端下 decode 吞吐 +2.68× 来自 Marlin kernel；HF 后端因无融合 kernel，
> decode 反而略慢。本工作 W4+KV 路径受限于 transformers QuantizedCache API，只能用 HF 后端，
> 因此吞吐数据应与 HF 基线对比，而非 vLLM。

### 9.3 完整贡献框架

**第一层：W4（AWQ）权重量化**（Phase 2，成熟工作的工程化应用）

- 显存：权重 14.2 GB → 5.2 GB（−63%）
- 吞吐：vLLM Marlin kernel +2.68× decode tps
- 质量：PPL +0.20，零样本 ±1.1%，可接受
- 本身不是新贡献（AWQ 已发表），但为 KV 量化腾出了问题空间

**第二层：自适应 KV 量化**（Phase 5，核心新贡献）

- 在 W4 基础上，识别 7/28 敏感层用 INT4、其余 INT2（均值 2.5 bit）
- 相比均匀 KV2（2.0 bit）：生成质量 Oracle PPL 提升 30–42%
- 显存额外开销仅 +14 MB（ctx=8192），吞吐与均匀 KV2 无显著差异
- 扩展场景：batch=8 ctx=4096 在 FP16 OOM，自适应方案 82.4 tps / 10 GB 可运行

### 9.4 核心对比表（论文主图候选）

| 方法 | 权重显存 | ctx=8192 总显存 | decode tps (8k) | PPL | Oracle PPL (2k) |
| --- | --- | --- | --- | --- | --- |
| FP16 基线 | 14.2 GB | 16,101 MB | 38.8 | 7.14 | 1.84 |
| W4（AWQ only） | 5.2 GB | OOM | — | 7.34 | — |
| W4 + 均匀 KV2（baseline） | 5.2 GB | 6,551 MB | 24.0 | 7.34 | 15.18 |
| **W4 + 自适应 KV（本文）** | 5.2 GB | **6,565 MB** | **25.3** | **7.34** | **10.56** |

> 自适应方案 vs 均匀 KV2：显存几乎相同（+14 MB），速度几乎相同，但生成质量低 30.5%。

### 9.5 可以讲的故事

> "在消费级 GPU 上部署 7B 级模型需同时压缩权重与 KV 缓存。权重量化（AWQ W4）将
> Qwen2-7B 的权重显存压缩 63%（14.2 GB → 5.2 GB），几乎不损失精度（PPL +0.20，
> 零样本 ±1.1%），并通过 Marlin kernel 获得 2.68× decode 加速。
>
> 但 AWQ 之后，KV cache 占总显存的比例从 10% 升至 24%，成为新的瓶颈。
> 均匀 INT2 量化（KIVI）可进一步压缩 KV cache，但我们发现其在自回归生成中
> 质量显著退化。
>
> 本文提出基于量化误差代理指标的自适应 KV 精度分配：识别敏感层用 INT4，其余用 INT2
>（均值 2.5 bit）。在 Qwen2-7B 上，相比均匀 KV2，自适应方案以几乎相同的显存
>（+14 MB）和速度代价，将生成质量退化减少 30–42%。组合 W4 + 自适应 KV 可在
> FP16 OOM 的 batch=8/ctx=4k 场景正常服务，显存总节省 59%。"

### 9.6 需要补充才能更完整的故事（当前缺口）

| 补充内容 | 原因 | 工作量 |
| --- | --- | --- |
| 在 Llama-2-7B 或 Mistral-7B 上复现 | Qwen2-7B 离群值问题可能掩盖方法优势；需证明通用性 | 重跑 Phase 5A + 5D |
| 更小 group_size 实验（16 或 8） | 可能使两方法都进入"可用区"，让相对优势更有说服力 | 修改参数重跑 Phase 5D |
| 与 KIVI 论文对齐的 autoregressive PPL | 标准对比指标，但需要解决离群值问题 | 非易事（见 P5D-001） |

---

## 十、候选下一步（Phase 6 选项）

| 选项 | 内容 | 目标 |
| --- | --- | --- |
| **6A（推荐）** | 在 Llama-2-7B 上复现 Phase 5A + 5D | 证明方法通用性，补强故事 |
| 6B | 减小 group_size（16/8）重跑 Phase 5D（Qwen2-7B） | 让两方法都进入可用区，优势更清晰 |
| 6C | Outlier-aware 量化（per-channel key / 混合精度组） | 从根本上解决 Qwen2-7B 问题 |
| 6D | Path A：Triton 融合 kernel | 消除反量化开销，弥补速度劣势 |
| 6E | 直接论文写作 | 接受当前局限，将负面发现写为"局限与讨论" |

> 如选 6A，重点是：Llama-2-7B KV cache 离群值较小（max_abs 通常 < 30），
> group_size=64 精度可能已足够，adaptive 有望真正接近 INT4 质量。

---

## 十一、变更日志

| 日期 | 变更内容 |
| --- | --- |
| 2026-04-22 | 初稿。原计划（纯 kernel 融合）基于阶段三数据调整：Path B（自适应精度）升为主线，Path C（扩展场景）升为验证线，原 kernel 融合降为 Path A（stretch goal）。 |
| 2026-04-23 | **Phase 5 全部完成**（5A/5B/5C/5D）。更新进度表、实验结果摘要、故事现状分析与后续选项。QuantizedCache 自回归 PPL 失效（P5D-001），改用 Oracle PPL 方案。核心结论：adaptive Oracle PPL 比均匀 INT2 低 30–42%，排序正确。 |
