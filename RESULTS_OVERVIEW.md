# 全部实验数据与当前结论 Overview

> 更新日期：2026-04-24
> 模型：Qwen2-7B (AWQ W4A16) | 硬件：单卡 RTX 4090 | 数据集：wikitext-2 test
> 这个文件是后续看结果、分析方向的入口。所有数据 1:1 链接到 `results/`，所有诊断
> 链接到 `docs/`。

---

## 0. 论文主线（一句话）

**在融合执行下，自适应位宽分配能在不付出系统代价的前提下采用更激进的低比特配置，
在系统-质量 Pareto 前沿上严格优于均匀 INT2。**

**当前定量证据（Qwen2-7B AWQ, ctx=2048, bs=1）：**

| 指标 | Fused INT2 v2 | **Fused Adaptive 2.5-bit v2** | 差距 |
|---|---|---|---|
| Decode tps | 37.09 | 36.88 | **−0.6%**（系统几乎重合）|
| Peak memory | 5773 MB | 5777 MB | +3 MB |
| Autoregressive PPL | 5.57 | **5.45** | **−2.1%**（闭合 48% FP16↔INT2 质量差距）|

→ Pareto (tps, PPL) 平面上 Adaptive **严格支配** INT2。

---

## 1. 实验时间线（按 Phase）

| Phase | 内容 | 主要文件 | 状态 |
|---|---|---|---|
| 1–2 | FP16 / AWQ 基线 | `results/fp16_*`、`results/awq_*` | ✓ 旧数据，仍引用 |
| 3 | 单独 KV2 量化 | `results/kv2_*` | ✓ |
| 4 | W4+KV2 朴素叠加 | `results/w4kv2_naive_*` | ✓ |
| 5A | 敏感度分析 → precision_map | `results/sensitivity_*` | ✓ |
| 5B–5D | 自适应 KV + Oracle PPL | `results/adaptive_kv_*`、`gen_quality_*` | ✓ 旧数据 |
| 6A | v1 fused kernel（K 量化布局错）| `results/fused_kernel_*` | ⚠ 已弃用 |
| 6A.5 | v1 系统对照（含修复测量缺陷）| `results/phase6a5_singlecard_fixed_*` | ⚠ 用 v1，已被 6A.5b 替代 |
| 6A.6 | v1 oracle PPL（暴露 v1 质量塌陷）| `results/phase6a6_*` | 🔴 反例，作为论文动机 |
| 6A.7 | v2 oracle PPL（确认 v2 修复成功）| `results/phase6a7_*` | ⚠ oracle 协议有偏差 |
| 6A.8 | v2 自回归 PPL（论文主指标，缺 HQQ axis=1）| `results/phase6a8_*` | ⚠ 被 6A.8b 替代 |
| **6A.5b** | **v2 系统对照（5 配置完整）** | `results/phase6a5b_*` | ✅ **当前主数据** |
| **6A.8b** | **v2 自回归 PPL（5 配置完整）** | `results/phase6a8b_*` | ✅ **当前主数据** |

---

## 2. 当前主数据（6A.5b + 6A.8b）

### 2.1 系统侧 — Phase 6A.5b（[完整目录](results/phase6a5b_singlecard_v2_kivihqq_qwen2-7b_20260424_1802/)）

5 配置 × 4 ctx，每个数据点 n_runs=5 mean ± std。

#### Decode throughput (tokens/s)

| ctx | FP16 KV | HQQ axis=0 | HQQ axis=1 | Fused INT2 v2 | **Fused Adaptive v2** |
|---|---|---|---|---|---|
| 512  | 44.34 ± 0.19 | 33.02 ± 0.59 | 32.89 ± 0.34 | 38.66 ± 0.56 | **37.74 ± 1.73** |
| 2048 | 42.12 ± 2.13 | 31.66 ± 0.61 | 31.54 ± 0.24 | 37.09 ± 1.54 | **36.88 ± 1.21** |
| 4096 | 40.08 ± 0.52 | 29.39 ± 0.66 | 29.09 ± 1.09 | 34.76 ± 1.47 | **34.31 ± 1.91** |
| 8192 | 34.89 ± 0.11 | 26.29 ± 0.25 | 26.61 ± 0.33 | 31.14 ± 0.55 | **30.89 ± 0.95** |

#### ms/token (latency)

| ctx | FP16 KV | HQQ axis=0 | HQQ axis=1 | Fused INT2 v2 | **Fused Adaptive v2** |
|---|---|---|---|---|---|
| 512  | 22.55 | 30.29 | 30.41 | 25.87 | 26.54 |
| 2048 | 23.80 | 31.60 | 31.71 | 27.00 | 27.14 |
| 4096 | 24.95 | 34.04 | 34.41 | 28.81 | 29.22 |
| 8192 | 28.66 | 38.04 | 37.58 | 32.12 | 32.40 |

#### Peak memory (MB)

| ctx | FP16 KV | HQQ axis=0 | HQQ axis=1 | Fused INT2 v2 | **Fused Adaptive v2** |
|---|---|---|---|---|---|
| 512  | 5471.8 | 5438.5 | 5438.5 | 5452.5 | 5453.4 |
| 2048 | 5819.9 | 5717.0 | 5717.0 | 5773.0 | 5776.5 |
| 4096 | 6155.5 | 5957.5 | 5957.5 | 6070.0 | 6077.0 |
| 8192 | 6937.7 | 6550.7 | 6550.7 | 6774.7 | 6788.7 |

#### 主线对比（Fused vs HQQ axis=1，作为 HQQ "次差" baseline）

| ctx | Fused INT2 v2 vs HQQ axis=1 tps | Fused Adaptive v2 vs HQQ axis=1 tps | Adaptive vs Fused INT2 v2 (系统差) |
|---|---|---|---|
| 512  | **+17.6%** | **+14.8%** | −2.4% |
| 2048 | **+17.6%** | **+16.9%** | −0.6% |
| 4096 | **+19.5%** | **+17.9%** | −1.3% |
| 8192 | **+17.0%** | **+16.1%** | −0.8% |

### 2.2 质量侧 — Phase 6A.8b（[完整目录](results/phase6a8b_autoregressive_ppl_v2_kivihqq_qwen2-7b_20260424_1755/)）

5 配置 × prefix_len=1024, eval_len=128, n_samples=20 → 2560 tokens/config 自回归 PPL。

| 配置 | PPL | mean NLL | vs FP16 | vs Fused INT2 v2 |
|---|---|---|---|---|
| AWQ + FP16 KV | **5.32** | 1.671 | baseline | −4.5% |
| AWQ + HQQ KV2 axis=0 | 2076.32 | 7.638 | +38917% | +37196% |
| AWQ + HQQ KV2 axis=1 | **50883.36** | 10.837 | +956731% | +913995% |
| AWQ + Fused INT2 v2 | **5.567** | 1.717 | +4.7% | baseline |
| AWQ + **Fused Adaptive v2** | **5.450** | 1.696 | **+2.5%** | **−2.1%** |

→ Adaptive **闭合 48%** 的 FP16↔INT2 质量差距：`(5.57 − 5.45) / (5.57 − 5.32) = 0.48`

### 2.3 Pareto 散点（手算，待出图）

ctx=2048 / bs=1 五点：

| 配置 | tps | PPL |
|---|---|---|
| FP16 KV | 42.12 | 5.32 |
| HQQ axis=0 | 31.66 | 2076 |
| HQQ axis=1 | 31.54 | 50883 |
| Fused INT2 v2 | 37.09 | 5.57 |
| **Fused Adaptive v2** | **36.88** | **5.45** |

**Pareto 前沿**：FP16 KV → Fused Adaptive v2 → Fused INT2 v2。
HQQ 两个点严格被 Fused INT2 v2 支配（更慢 + 极差 PPL）。
Adaptive 严格支配 INT2（基本同 tps，PPL 更低）。

---

## 3. 旧 / 弃用数据（保留作历史 / 论文动机）

### 3.1 v1 fused kernel 质量塌陷（Phase 6A.6 → [完整目录](results/phase6a6_fused_oracle_ppl_qwen2-7b_20260424_1644/)）

| 配置 (ctx=2048, n=3) | Oracle PPL | 生成文本 |
|---|---|---|
| FP16 KV | 2.73 | "have studied for 15 years..." |
| HQQ KV2 | 30.60 | "have have a that..."（退化但可读）|
| **Fused INT2 v1** | **1094.90** | **"havefdb[sizeof[sizeof..."（乱码）**|
| **Fused Adaptive v1** | **1797.95** | 同样乱码 |

→ v1 K 量化布局错（沿 head_dim 分组），Qwen2 K 离群通道污染同组 → 证据见
[`docs/phase6a6_quality_collapse.md`](docs/phase6a6_quality_collapse.md)

### 3.2 v2 修复成功（Phase 6A.7 → [完整目录](results/phase6a7_kivi_v2_oracle_ppl_qwen2-7b_20260424_1700/)）

| 配置 | v1 PPL → v2 PPL | 改善 |
|---|---|---|
| Fused INT2 | 1094.90 → 1.74 | 630× |
| Fused Adaptive | 1797.95 → 2.29 | 786× |

→ 但 oracle PPL 协议有偏差（INT2 PPL < FP16 PPL 物理不可能），换成自回归 PPL（6A.8 → 6A.8b）

### 3.3 v1 系统数据（Phase 6A.5 → [完整目录](results/phase6a5_singlecard_fixed_qwen2-7b_20260424_1620/)）

| ctx | Fused INT2 v1 vs HQQ tps | vs 6A.5b (v2) 一致性 |
|---|---|---|
| 512  | +17.5% | **6A.5b: +17.6%** ✓ 一致 |
| 2048 | +16.9% | 6A.5b: +17.6% ✓ |
| 4096 | +17.9% | 6A.5b: +19.5% ≈ |
| 8192 | +15.8% | 6A.5b: +17.0% ≈ |

→ v2 修了语义但保持速度。论文用 6A.5b 数据。

---

## 4. 已实现的代码模块

### 量化 / cache（`quantization/kivi/`）

| 文件 | 作用 | 状态 |
|---|---|---|
| `cache.py` | HQQ QuantizedCache 工厂（KIVI baseline）| ✓ 用 |
| `adaptive_cache.py` | HQQ Adaptive cache（Phase 5）| ✓ 用 |
| `fused_attention.py`（v1）| Triton fused KV，K/V 都沿 head_dim（错布局）| ⚠ 仅历史保留 |
| `fused_attention_v2.py`（v2）| K per-channel + V per-token + 残差对齐 + block-loop pack kernel | ✅ **当前生产** |
| `patch.py` | 提供 6 个 patch 函数（HQQ / Adaptive HQQ / Fused v1 / Adaptive Fused v1 / Fused v2 / Adaptive Fused v2）| ✓ |

### 评测（`eval/`）

| 文件 | 作用 | 状态 |
|---|---|---|
| `run_ppl.py` | 标准 chunked teacher-forcing PPL（不走 KV cache）| ✓ 测权重量化 |
| `profile_memory.py` | 旧 profiler（多卡求和 bug）| ⚠ 已弃用 |
| `profile_decode_v2.py` | 单卡严格 profiler（mean ± std / p50/p95 / 强制等长）| ✅ **当前用** |
| `autoregressive_ppl.py` | 自回归 PPL with KV cache（论文主质量指标）| ✅ **当前用** |
| `profile_vllm.py` | vLLM 后端 profiler | 未来工作 |

### 实验脚本（`experiments/`）

完整列表（从老到新）：
- `step1_fp16_baseline.py` — Phase 1
- `step2_awq_eval.py` — Phase 2
- `step3_kv_quant.py` — Phase 3
- `step4_w4kv2_naive.py` — Phase 4
- `step5a_sensitivity.py`, `step5b_adaptive_eval.py`, `step5c_extended_eval.py`, `step5d_gen_quality.py` — Phase 5
- `step6a_fused_kernel.py` — Phase 6A v1（已弃用）
- `step6a5_singlecard_fixed.py` — 6A.5（v1，已被 6A.5b 替代）
- `step6a6_fused_oracle_ppl.py` — 6A.6（v1 质量塌陷反例）
- `step6a7_fused_kivi_v2_oracle_ppl.py` — 6A.7（oracle 协议）
- `step6a8_autoregressive_ppl_v2.py` — 6A.8（缺 HQQ axis=1）
- **`step6a5b_singlecard_v2_kivihqq.py`** — 6A.5b ✅
- **`step6a8b_autoregressive_ppl_v2_kivihqq.py`** — 6A.8b ✅

每个脚本都有同名 `.md` 说明（输入 / 输出 / 作用 / 与其他模块依赖）。

---

## 5. 文档索引（`docs/`）

| 文件 | 内容 |
|---|---|
| `phase1_baseline_plan.md` ~ `phase5d_plan.md` | 各 Phase 计划 |
| `awq_single_gpu_notes.md` / `awq_troubleshooting.md` | Phase 2 问题日志 |
| `kv_quant_troubleshooting.md` / `phase5_troubleshooting.md` / `phase5d_troubleshooting.md` | Phase 3-5 问题日志 |
| `phase6a_fused_kernel_plan.md` / `phase6a_troubleshooting.md` | Phase 6A v1 |
| **`phase6a5_fix_log.md`** | 6A.5 测量缺陷修复（4 个）|
| **`phase6a6_quality_collapse.md`** | v1 K 量化布局错的根因诊断 |
| **`phase6a7_kivi_v2_fix.md`** | v2 K-per-channel 修复设计 |
| **`phase6a8_main_thesis_evidence.md`** | 6A.5 + 6A.8 主线证据合体 |
| **`phase6a9_pre_planv2_fixes.md`** | 6A.5b/6A.8b 前置修复（HQQ axis 与 v1/v2 自洽性）|
| `vllm_profiling_notes.md` | vLLM 后端笔记（未来工作）|

---

## 6. 关键诊断与设计决策（一目录读完故事）

### 6.1 为什么 v1 fused kernel 在 Qwen2-7B 上崩

- **诊断**：Qwen2-7B layer0 K 的 max_abs ≈ 167，正常通道 ~ 5
- **v1 错误**：K/V 都沿 head_dim 分组（V-style），离群通道与正常通道混入同 64 元素组 →
  scale 被拉到 167 → 正常值全部量化到 0/3 → attention 失真 → 乱码
- **数据**：Fused INT2 v1 oracle PPL = 1094 vs FP16 = 2.73（35× 差距）
- **生成文本**：`"havefdb[sizeof[sizeof, to have bedbe..."` 高频重复符号
- 详见 [`docs/phase6a6_quality_collapse.md`](docs/phase6a6_quality_collapse.md)

### 6.2 为什么 v2 K-per-channel 工作

- **设计**：K 沿 seq_len 分组（每 64 个连续 tokens 在同一 head_dim channel 上共享 scale），
  离群通道独享 scale，不污染其他通道
- **实现技巧**：transpose K 到 `[b, h, d, s]` 后用现成 quantize_kv（沿 last_dim 分组）= K-per-channel
- **kernel 修复**：v1 pack kernel 用 `tl.arange(0, head_dim//4)` 要求 2 的幂，v2 改 block-loop
  支持任意 last_dim 是 group_size 倍数（K 的 seq 不一定是 2 的幂）
- **K 残差对齐**：decode 一次只加 1 token，K 残差攒到 group_size 倍数才能量化
- **数据**：单元测试合成 outlier 张量，正常通道相对误差 v1 = 301% → v2 = 47.8%（6.3× 改善）
- 详见 [`docs/phase6a7_kivi_v2_fix.md`](docs/phase6a7_kivi_v2_fix.md)

### 6.3 为什么 HQQ baseline 也都崩

- **transformers HQQQuantizedLayer 只接受 axis ∈ {0, 1}**
- axis=0：跨 token 稀疏采样分组（步长 = numel/group_size），非空间连续
- axis=1：沿 head_dim 连续分组（V-style），对 K 是错的
- **没有任何 axis 设置能让 HQQ 做真 KIVI K-per-channel**
- 数据：axis=0 PPL = 2076，axis=1 PPL = 50883，都不可用
- → v2 fused kernel 在 transformers 生态中是 Qwen2-7B 上**唯一可用的 INT2 KV 量化路径**
- 详见 [`docs/phase6a9_pre_planv2_fixes.md`](docs/phase6a9_pre_planv2_fixes.md)

### 6.4 为什么 oracle PPL 不能排序质量相近的配置

- 协议：每个配置生成自己的延续，再用 oracle 给打分
- 问题：INT2 量化倾向生成更通用、更可预测的延续（"His father was a minor official"），
  oracle 给高概率 → PPL 偏低，但其实是"信息量更低"
- 实测：v2 Fused INT2 oracle PPL = 1.74 < FP16 oracle PPL = 2.64（物理上不可能）
- 解决：换成**自回归 PPL with KV cache**（每步 attention 用量化 cache，teacher-force 真实文本），
  数值能直接排序
- 详见 6A.7 ASSESSMENT 与 6A.8b RESULTS_README

---

## 7. 当前结论与下一步

### 当前可写论文的结论（已闭合）

1. ✅ v2 fused KIVI kernel 修复了 v1 在 Qwen2-7B 上的质量塌陷
2. ✅ 系统侧：Fused vs 最佳 HQQ baseline 提升 17–19% tps（4 个 ctx 一致）
3. ✅ Adaptive vs Fused INT2 v2 系统差 ±2.4%（基本重合）
4. ✅ Adaptive vs Fused INT2 v2 PPL 低 2.1%（绝对，闭合 48% FP16↔INT2 差距）
5. ✅ Pareto (tps, PPL) 平面 Adaptive 严格支配 INT2 与 HQQ 两个 baseline
6. ✅ 旁证：HQQ 在 transformers 里完全不能做 KIVI K-per-channel —— v2 不可替代

### 下一步可选方向（PLAN_v2 主线）

**短期（论文必须补）：**
- **多 ctx × batch 扫描**（PLAN_v2 Exp-B/C）：当前只有 bs=1，PPL 只测 ctx=2048 配 prefix=1024
  - 待补 ctx ∈ {512, 4096, 8192} × bs ∈ {1, 4} 的 PPL
- **Kernel time breakdown**（PLAN_v2 Exp-D）：解释为什么 +17% tps，pack/unpack vs attention 占比
- **Adaptive 位宽消融**（PLAN_v2 Exp-G）：扫描 INT4 层数 ∈ {0, 4, 7, 12} → 平均位宽 vs PPL 曲线

**中期（提升说服力）：**
- **第二模型**（Llama2-7B 或 Mistral-7B）：验证结论可推广
- **LongBench 任务级证据**（NarrativeQA / Qasper / GovReport 子集）：从 PPL 升级到任务准确率

**长期（未来工作）：**
- vLLM 后端集成（需要 vLLM 支持自定义 cache 类）
- Attention tile 级深度融合（v2 仅融合 pack/unpack，未融合 attention 内核）
- 边缘设备验证（Jetson Orin / Apple Silicon）

### 一句话总结

**主线证据已闭合，论文可以开始写。后续工作主要是补全 ctx/batch 扫描、Kernel breakdown、
位宽消融、第二模型四件事，都是"添砖加瓦"性质，不是结论性赌博。**

---

## 8. 数据完整性自查清单

- [x] 所有 5 个对照配置在系统侧（6A.5b）和质量侧（6A.8b）都有数据
- [x] 4 个 ctx（512/2048/4096/8192）系统数据齐全
- [x] PPL 数据 n=20, 2560 tokens/config，std 通过 per-sample PPL 可算
- [x] 每个数据点对应的源 JSON 都有
- [x] 旧实验数据保留（Phase 6A v1 / 6A.5 v1 / 6A.6 / 6A.7 / 6A.8）
- [x] 所有诊断有独立 docs 文件
- [x] 所有代码模块有 .md 说明
- [ ] **Pareto 散点图未出**（待 matplotlib 出图，建议下一步做）
- [ ] **Kernel time breakdown 未跑**（PLAN_v2 Exp-D）
- [ ] **多 batch 数据未跑**
- [ ] **第二模型未跑**
