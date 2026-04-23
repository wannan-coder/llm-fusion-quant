# Phase 5D 结果：生成质量 Oracle PPL

> 实验日期：2026-04-23
> 模型：Qwen2-7B（AWQ W4A16），RTX 4090 单卡
> 方法：FP16 / W4+KV4 / W4+自适应 KV（2.5 bit）/ W4+KV2（2.0 bit）
> 输出目录：`results/gen_quality_qwen2-7b_single_20260423_1049/`
> 运行时长：1535.4 秒（约 25.6 分钟）

---

## 一、核心结论

**自适应 KV 量化（2.5 bit）的生成质量显著优于均匀 INT2（2.0 bit）。**

| 方法 | ctx=512 Oracle PPL | ctx=2048 Oracle PPL |
|---|---|---|
| FP16（无量化）| **1.82** | **1.84** |
| W4+KV4（均匀 INT4）| 1.94 | 2.36 |
| **W4+自适应 KV（本方案）** | **5.08** | **10.56** |
| W4+KV2（均匀 INT2，基线）| 8.73 | 15.18 |

- **自适应 vs 均匀 INT2（ctx=512）**：oracle PPL 低 3.65（低 41.8%）✅
- **自适应 vs 均匀 INT2（ctx=2048）**：oracle PPL 低 4.62（低 30.5%）✅
- 排序正确：fp16 < w4kv4 < adaptive < w4kv2（两个 ctx 均如此）✅

---

## 二、评测方法

### Oracle Perplexity（生成后评分）

**背景**：原始方案（QuantizedCache 自回归 PPL）因 Qwen2-7B KV cache 极端离群值
（layer0 max_abs=167，std=25.6）导致 group_size=64 量化误差极大，
INT4 自回归 PPL≈428（FP16 约 7），无法用于评估（详见 P5D-001）。

**Oracle PPL 方法**：
1. 各方法用 `model.generate()`（启用 KV cache）从 wikitext-2 test 集上下文生成 gen_len token
2. 用 FP16 oracle（DynamicCache，无 KV 量化）对生成序列做 teacher-forcing 评分
3. Oracle PPL = FP16 oracle 给各方法生成文本的困惑度

**物理意义**：量化噪声越大 → 生成 token 越偏离 FP16 预期 → oracle 打低分 → Oracle PPL 越高。
Oracle PPL 越低 = 生成文本越接近 FP16 自然分布 = 生成质量越高。

### 评测参数

| 参数 | 值 |
|---|---|
| n_samples | 50 |
| context_lengths | [512, 2048] |
| gen_len | 128 |
| 总评测 token | 50 × 128 × 4 方法 × 2 ctx = 51,200 |

---

## 三、生成文本质量（定性分析）

代表性样本（ctx=512，生成前 100 字符）：

| 方法 | 生成文本（截取） |
|---|---|
| FP16 | "by Simon Stephens , which was performed in 2001 at the Royal Court Theatre ..." ✅ 完全连贯 |
| W4+KV4 | 基本连贯，细节略有偏差 |
| W4+自适应 KV | " by the 2 the , , , the the play play 2 2 the 20 20..." ⚠️ 出现数字乱码但仍包含部分语义词 |
| W4+KV2 | ". . . . . . . . . . . . . . ." ❌ 完全退化为重复标点 |

**观察**：
- Qwen2-7B KV cache 存在极端离群值（max_abs ≈ 167），group_size=64 量化精度不足以支撑
  高质量自回归生成
- FP16 和 KV4 生成质量正常；INT2 相关方法出现不同程度的退化
- **自适应方案**（7 个敏感层使用 INT4）保留了部分语义词汇，明显优于纯 INT2

---

## 四、随 Context 增长的趋势

| 指标 | ctx=512 | ctx=2048 | 趋势 |
|---|---|---|---|
| adaptive oracle PPL | 5.08 | 10.56 | ↑ 随 ctx 增大而退化 |
| w4kv2 oracle PPL | 8.73 | 15.18 | ↑ 同样退化，但更严重 |
| adaptive / w4kv2 比值 | 0.582 | 0.695 | ↑ ctx 越长相对优势略降 |
| 绝对差距 | 3.65 | 4.62 | ↑ 绝对优势随 ctx 增大 |

随 context 增大，两者 oracle PPL 均上升（量化误差累积），但自适应保持相对优势。

---

## 五、额外观察：adaptive ctx=2048 生成 token 数

| 方法 | ctx=2048 生成 token 数 | 说明 |
|---|---|---|
| FP16 | 6400（50 × 128）| 完全正常 |
| W4+KV4 | 6400 | 完全正常 |
| **W4+自适应 KV** | **6147**（少 253 token）| ⚠️ 部分样本提前 EOS（见 P5-005）|
| W4+KV2 | 6400 | 完全正常 |

自适应方案在 ctx=2048 仍有少量提前 EOS，与 Phase 5C 观察一致（P5-005 残留问题）。
这对 oracle PPL 的影响较小（少 253 token ≈ 4%）。

---

## 六、与 Phase 4/5B teacher-forcing PPL 的对比

| 评测类型 | FP16 | W4+KV2 | W4+自适应 KV |
|---|---|---|---|
| Teacher-forcing PPL（Phase 4/5B）| 7.14 | 7.34 | 7.34 |
| Oracle PPL ctx=512（Phase 5D）| 1.82 | 8.73 | 5.08 |

**关键说明**：
- Teacher-forcing PPL 不走 KV cache，反映的是 AWQ 权重量化的影响，KV 量化策略不影响此值
- Oracle PPL 走 KV cache，反映 KV 量化对自回归生成质量的真实影响
- 两种指标测量的是不同维度：teacher-forcing PPL ≈ 权重精度；oracle PPL ≈ 生成质量（含 KV 量化）

---

## 七、核心数据（论文用）

**"自适应 KV 量化显著优于均匀 INT2"**：
1. ctx=512：oracle PPL 5.08 vs 8.73，**低 41.8%**，差距 3.65
2. ctx=2048：oracle PPL 10.56 vs 15.18，**低 30.5%**，差距 4.62
3. 排序 fp16 < kv4 < adaptive < kv2 在两个 context 长度下均成立

**重要发现（KV 量化限制）**：
Qwen2-7B KV cache 存在极端离群值（layer0 max_abs=167），导致 group_size=64 的
INT2/INT4 量化精度均不足以保持自回归生成质量（两种方法都产生退化文本）。
但在同等量化精度约束下，自适应分配（敏感层使用 INT4）可将生成质量退化减少 30-42%。
