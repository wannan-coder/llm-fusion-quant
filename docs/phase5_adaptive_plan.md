# 阶段五：自适应 KV 量化 + 扩展场景 — 计划文档

> 本文档记录阶段五的研究目标与方向选择。
> **注意**：本文档的方向（Path B + Path C）是基于阶段三实测数据对原始计划的重大调整，
> 原始计划（纯 kernel 融合）降格为 stretch goal（Path A）。
> 随着阶段四实验结果的获得，本文档需要再次评估和更新。

---

## 一、本阶段在整体研究中的位置

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 阶段一 | FP16 基线 | ✅ 完成 |
| 阶段二 | 仅 W4A16（AWQ） | ✅ 完成 |
| 阶段三 | 仅 KV Cache INT2（KIVI 风格） | ✅ 完成 |
| 阶段四 | W4A16 + KV2 朴素叠加（无融合） | 🔄 待开始 |
| **阶段五** | **自适应 KV 量化 + 扩展场景（论文贡献）** | ❌ 待开始 |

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

## 七、论文叙事（当前规划）

> "固定 INT2 量化所有层是保守的均匀策略，不同层的敏感度差异被忽视。
> 本文提出基于量化误差 proxy 的自适应精度分配，在相同平均 bit 宽度（2.5 bit）下
> 显著减少精度损失。在 batch=8 并发场景下，KV 量化将显存占用降低 40%，
> 同时自适应方案相比均匀 INT2 基线 PPL 提升 0.3–0.5。"

---

## 八、变更日志

| 日期 | 变更内容 |
| --- | --- |
| 2026-04-22 | 初稿。原计划（纯 kernel 融合）基于阶段三数据调整：Path B（自适应精度）升为主线，Path C（扩展场景）升为验证线，原 kernel 融合降为 Path A（stretch goal）。 |
